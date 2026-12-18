# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v7.0 Unified SM 7.5 (Tesla T4) CUDA Megakernel Suite.

Provides two zero-spill SM 7.5 CUDA megakernel families with exact CPU/PyTorch
reference fallbacks, custom autograd functions, reversible GC-clean model/optimizer
hooks, and offline NVRTC + nvJitLink (ptxas SM 7.5 SASS) + g++ host-wrapper
verification:

  Family A — Fused ATG Weight-Transport Compiler Megakernels (`atg_transport_v70.py`):
    - `v70_clos3_lsqr_matvec_cuda` / `v70_clos3_lsqr_rmatvec_cuda`:
        1-launch SMEM-tiled B2 LSQR operator & adjoint (`FP32` / `FP64`, 0 HBM scratch).
    - `v70_clos3_b3_lsqr_matvec_cuda` / `v70_clos3_b3_lsqr_rmatvec_cuda`:
        1-launch SMEM-tiled B3 LSQR operator & adjoint (`FP32` / `FP64`, 0 HBM scratch).
    - `v70_clos3_reconstruct_err_cuda`:
        Fused Clos-3 reconstruction + FP64 squared Frobenius error (0 dense HBM alloc
        for unweighted targets, fused B2 matvec for weighted targets).
    - `v70_swiglu_conflict_gram_cuda`:
        1-launch SMEM-tiled pairwise cosine Gram matrix + sign-conflict mask (and
        optional per-row conflict degree) with zero diagonal on symmetric calls.

  Family B — Fused Macro-Block & Optimizer Megakernels (`pilot_qwen35_0p8b_v70.py`):
    - `v70_delta_postread_cuda`:
        1-launch forward + 1-launch chunk-recomputed backward SM 7.5 Gated DeltaNet
        recurrence with exact pre->post-read lift, doc-boundary resets, GQA `H_v >= H_k`,
        and asymmetric `(r_k, r_v)` (`r_k` up to 1024 within `<= 32 KiB` dynamic SMEM).
    - `v70_conj4_silu_cuda`:
        Fused halo-tiled doc-masked `SegConjConv4SiLU` forward + zero-atomic-`dx`
        backward preserving bit-exact `m3 == 0` invariance and live Step-1 `m3.grad` (B8).
    - `v70_rmsnorm_gated_cuda`:
        Fused warp-per-row overflow-safe `RMSNormGatedV70` forward + backward.
    - `v70_chunked_vocab_o6_step_cuda`:
        Fused 1-pass warp-per-row Guarded O6 vocabulary-chunk step supporting `commit=False`
        (0-write preflight, 0 CPU staging, 0 per-chunk host syncs) and `commit=True`
        (in-place update + `bump_version()`, 0 extra VRAM, exact `4.0 B/param`).
    - `enable_chord_v70_megakernel` / `disable_chord_v70_megakernel` /
      `enable_v67_core_o6_megakernel`:
        Idempotent, reversible, weakref GC-clean hooks (zero global strong references).

  Family C — Chord v7.3 Register-Resident SM 89 (L4) + SM 75 (T4) Megakernels (23 kernels, 0 spills):
    - Pillar 1A (`v73_gated_deltanet_chunk_wy_cuda`):
        Fused Conv1D-K + SiLU + L2-Norm(Q,K) + `1/sqrt(r_k)` + softplus/sigmoid gating
        + exact `16x16` WY lower-triangular inverse + register-resident state propagation (`<= 64` regs).
    - Pillar 1B (`v73_rmsnorm_gated_cuda`):
        Register-resident BF16/FP16/FP32 `RMSNormGated` forward + backward (`<= 48` regs).
    - Pillar 2A/2B/2C (`v73_swiglu_act_cuda`, `v73_res_rmsnorm_cuda`, `v73_qk_norm_partial_rope_cuda`):
        128-bit BF16 SwiGLU (`<= 32` regs, 100% occ), single-pass ResidualAdd+RMSNorm (`<= 40` regs,
        100% occ), and fused Q/K RMSNorm + Partial RoPE (`<= 48` regs, >=83.3% occ).
    - Pillar 3 (`v73_paged_secant_flash_cuda`):
        Flash-style register-resident `paged_secant` attention (`W=4/16, P=4/16, r=0..7`, `tol=None`
        fast path) with zero `[B, H, T, W]` / `[B, H, T, N_p]` HBM materialization (`<= 64` regs).
    - Pillar 4 (`v73_o6_pre_ns_fused_cuda`, `v73_o6_post_ns_higham_ip_cuda`,
      `v73_o6_post_ns_guard_update_fused_cuda`):
        Zero-division exact power-of-2 FP64 `lassq` + momentum + `X0` normalization, blocked-64
        FP32->FP64 Higham alignment IP, and guarded FP32 + optional BF16 shadow update (`<= 48` regs).
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import gc
import glob
import hashlib
import importlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import types
import weakref
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
V67_DIR = REPO_ROOT / "benchmarks" / "v6_7_colab"
V70_DIR = Path(__file__).resolve().parent


def _import_sibling(mod_name: str, search_dir: Path, pkg_prefix: str = "") -> Any:
    """Import a sibling benchmark module resolving package-qualified names first (closes B7!)."""
    cand_names: list[str] = []
    if __package__ and search_dir == V70_DIR:
        cand_names.append(f"{__package__}.{mod_name}")
    if pkg_prefix:
        cand_names.append(f"{pkg_prefix}.{mod_name}")
    cand_names.append(mod_name)
    for cname in cand_names:
        if cname in sys.modules:
            return sys.modules[cname]
    if __package__ and search_dir == V70_DIR:
        try:
            return importlib.import_module(f"{__package__}.{mod_name}")
        except ImportError:
            pass
    dir_str = str(search_dir)
    added = False
    if dir_str not in sys.path:
        sys.path.insert(0, dir_str)
        added = True
    try:
        return importlib.import_module(mod_name)
    finally:
        if added and dir_str in sys.path:
            sys.path.remove(dir_str)


def _collect_sibling_classes(mod_name: str, search_dir: Path, pkg_prefix: str, cls_name: str) -> tuple[type, ...]:
    """Collect class objects across bare AND package-qualified loaded module instances (closes B7!)."""
    cand_names: list[str] = []
    if __package__ and search_dir == V70_DIR:
        cand_names.append(f"{__package__}.{mod_name}")
    if pkg_prefix:
        cand_names.append(f"{pkg_prefix}.{mod_name}")
    cand_names.append(mod_name)
    seen: list[type] = []
    for cname in cand_names:
        m = sys.modules.get(cname)
        if m is not None:
            cls = getattr(m, cls_name, None)
            if isinstance(cls, type) and cls not in seen:
                seen.append(cls)
    if not seen:
        m = _import_sibling(mod_name, search_dir, pkg_prefix)
        cls = getattr(m, cls_name, None)
        if isinstance(cls, type):
            seen.append(cls)
    return tuple(seen)


# ============================================================================
# SECTION 1: Pure SM 7.5 CUDA Device Kernels (Zero External Headers for NVRTC)
# ============================================================================

_V70_CUDA_KERNELS_SRC = r"""
#ifndef __CUDACC_RTC__
#include <stdint.h>
#include <math.h>
#else
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef unsigned long long uintptr_t;
#endif

namespace chord_v70_mk {

// ---- Exact SM 7.5 Conversion, RNE Rounding, Finiteness & Warp/Block Reductions ----

__device__ __forceinline__ unsigned short f32_to_f16_bits(float v) {
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(v));
    return bits;
}

__device__ __forceinline__ float f16_bits_to_f32(unsigned short bits) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}

__device__ __forceinline__ float round_bf16_f32(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if ((u & 0x007fffffu) != 0u) u |= 0x00400000u;
        return __uint_as_float(u & 0xffff0000u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ float round_dtype_f32(float v, int dtype_code) {
    if (dtype_code == 1) {
        return f16_bits_to_f32(f32_to_f16_bits(v));
    }
    if (dtype_code == 2) {
        return round_bf16_f32(v);
    }
    return v;
}

__device__ __forceinline__ float load_elem_typed_f32(const void* ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 1) {
        return f16_bits_to_f32(reinterpret_cast<const unsigned short*>(ptr)[idx]);
    }
    if (dtype_code == 2) {
        const uint32_t bits = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(ptr)[idx]) << 16;
        return __uint_as_float(bits);
    }
    return reinterpret_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ float round_to_p_dtype(float v, int p_is_fp16, unsigned short& out_hbits) {
    if (p_is_fp16 != 0) {
        out_hbits = f32_to_f16_bits(v);
        return f16_bits_to_f32(out_hbits);
    }
    out_hbits = 0u;
    return v;
}

__device__ __forceinline__ void store_p_elem(void* ptr, int64_t idx, float v, unsigned short hbits, int p_is_fp16) {
    if (p_is_fp16 != 0) {
        reinterpret_cast<unsigned short*>(ptr)[idx] = hbits;
    } else {
        reinterpret_cast<float*>(ptr)[idx] = v;
    }
}

__device__ __forceinline__ float load_grad_f32(const void* ptr, int64_t idx, int dtype_code) {
    return load_elem_typed_f32(ptr, idx, dtype_code);
}

__device__ __forceinline__ bool isfin_f(float x) {
    return (x == x) && (fabsf(x) <= 3.4028234663852886e+38f);
}

__device__ __forceinline__ bool isfin_d(double x) {
    return (x == x) && (fabs(x) <= 1.7976931348623157e+308);
}

__device__ __forceinline__ float sigmoid_safe_f(float u) {
    if (u >= 0.0f) {
        return 1.0f / (1.0f + expf(-u));
    }
    const float eu = expf(u);
    return eu / (1.0f + eu);
}

__device__ __forceinline__ float warp_allreduce_sum_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_max_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ double warp_allreduce_sum_d(double v) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        v = __dadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ double warp_allreduce_max_d(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmax(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ int warp_allreduce_sum_i(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void block256_atomic_add_d(double val, double* out_ptr, double (&sm_w)[8]) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    double wsum = warp_allreduce_sum_d(val);
    if (lane == 0) sm_w[wid] = wsum;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < 8) ? sm_w[lane] : 0.0;
        double tot = warp_allreduce_sum_d(v);
        if (lane == 0 && out_ptr != nullptr) {
            atomicAdd(out_ptr, tot);
        }
    }
    __syncthreads();
}

// ---- Exact 256-Bit Integer Squared-Norm Threshold (`eps == 1e-12`) ----

__device__ __forceinline__ void u256_accum_f32(
    uint64_t& a0, uint64_t& a1, uint64_t& a2, uint64_t& a3, float val
) {
    const uint32_t u = __float_as_uint(val) & 0x7fffffffu;
    if (u != 0u) {
        const uint32_t exp_b = (u >> 23) & 0xffu;
        const uint32_t frac = u & 0x7fffffu;
        const uint64_t mant = (exp_b == 0u) ? static_cast<uint64_t>(frac) : static_cast<uint64_t>((1u << 23) | frac);
        const int sh = (exp_b == 0u) ? 0 : static_cast<int>(exp_b - 1u);
        const uint64_t m2 = mant * mant;
        const int bit_pos = 2 * sh;
        const int w = bit_pos >> 6;
        const int b = bit_pos & 63;
        const uint64_t lo = m2 << b;
        const uint64_t hi = (b > 0) ? (m2 >> (64 - b)) : 0ull;
        const uint64_t d0 = (w == 0) ? lo : 0ull;
        const uint64_t d1 = (w == 0) ? hi : ((w == 1) ? lo : 0ull);
        const uint64_t d2 = (w == 1) ? hi : ((w == 2) ? lo : 0ull);
        const uint64_t d3 = (w == 2) ? hi : ((w == 3) ? lo : 0ull);
        const uint64_t s0 = a0 + d0; const uint64_t c0 = (s0 < a0) ? 1ull : 0ull;
        const uint64_t s1 = a1 + d1; uint64_t c1 = (s1 < a1) ? 1ull : 0ull;
        const uint64_t t1 = s1 + c0; c1 += (t1 < s1) ? 1ull : 0ull;
        const uint64_t s2 = a2 + d2; uint64_t c2 = (s2 < a2) ? 1ull : 0ull;
        const uint64_t t2 = s2 + c1; c2 += (t2 < s2) ? 1ull : 0ull;
        a0 = s0; a1 = t1; a2 = t2; a3 = a3 + d3 + c2;
    }
}

__device__ __forceinline__ void u256_add_inplace(
    uint64_t& a0, uint64_t& a1, uint64_t& a2, uint64_t& a3,
    uint64_t b0, uint64_t b1, uint64_t b2, uint64_t b3
) {
    const uint64_t s0 = a0 + b0; const uint64_t c0 = (s0 < a0) ? 1ull : 0ull;
    const uint64_t s1 = a1 + b1; uint64_t c1 = (s1 < a1) ? 1ull : 0ull;
    const uint64_t t1 = s1 + c0; c1 += (t1 < s1) ? 1ull : 0ull;
    const uint64_t s2 = a2 + b2; uint64_t c2 = (s2 < a2) ? 1ull : 0ull;
    const uint64_t t2 = s2 + c1; c2 += (t2 < s2) ? 1ull : 0ull;
    a0 = s0; a1 = t1; a2 = t2; a3 = a3 + b3 + c2;
}

__device__ __forceinline__ void u256_warp_reduce(
    uint64_t& a0, uint64_t& a1, uint64_t& a2, uint64_t& a3
) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint64_t b0 = __shfl_xor_sync(0xffffffffu, a0, off);
        const uint64_t b1 = __shfl_xor_sync(0xffffffffu, a1, off);
        const uint64_t b2 = __shfl_xor_sync(0xffffffffu, a2, off);
        const uint64_t b3 = __shfl_xor_sync(0xffffffffu, a3, off);
        u256_add_inplace(a0, a1, a2, a3, b0, b1, b2, b3);
    }
}

__device__ __forceinline__ bool u256_gt_1e12(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    constexpr uint64_t T0 = 0xae79d0286791a392ull;
    constexpr uint64_t T1 = 0xb393c9aa16bc61b0ull;
    constexpr uint64_t T2 = 0x6a23a9da96249354ull;
    constexpr uint64_t T3 = 0x0000000004d5f0a6ull;
    if (a3 != T3) return a3 > T3;
    if (a2 != T2) return a2 > T2;
    if (a1 != T1) return a1 > T1;
    return a0 > T0;
}

__device__ __forceinline__ double rms_trust_dev_d(double frob_d, double frob_floor) {
    if (frob_floor <= 0.0) return 1.0;
    const double ratio = __ddiv_rn(frob_d, frob_floor);
    return fmin(1.0, fmax(0.0, ratio));
}

// ============================================================================
// FAMILY A: Fused ATG Compiler Megakernels (FP32 & FP64, Zero HBM Scratch)
// ============================================================================

template <typename T>
__device__ __forceinline__ void clos3_b2_matvec_impl(
    const T* __restrict__ b3_g,       // [b, m_out, a_mid]
    const T* __restrict__ b1_s,       // [b, a_mid, m_in]
    const T* __restrict__ x_var,      // [a_mid, b, b]
    const T* __restrict__ col_scale,  // optional [a_mid, b, b]
    T* __restrict__ y_out,            // [m_out, m_in]
    double* __restrict__ norm_sq_out, // optional scalar FP64
    int b, int m_out, int a_mid, int m_in
) {
    __shared__ T sm_a[16][17];
    __shared__ T sm_b[16][17];
    __shared__ double sm_w[8];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int d = blockIdx.y * 16 + ty;
    const int n = blockIdx.x * 16 + tx;
    const int64_t b64 = static_cast<int64_t>(b);
    const int64_t mout64 = static_cast<int64_t>(m_out);
    const int64_t amid64 = static_cast<int64_t>(a_mid);
    const int64_t min64 = static_cast<int64_t>(m_in);

    T acc = static_cast<T>(0);
    for (int s = 0; s < a_mid; ++s) {
        const int64_t s64 = static_cast<int64_t>(s);
        const int64_t x_s_base = s64 * b64 * b64;
        for (int j0 = 0; j0 < b; j0 += 16) {
            const int j_col = j0 + tx;
            T tmp_val = static_cast<T>(0);
            for (int i0 = 0; i0 < b; i0 += 16) {
                const int i_a = i0 + tx;
                sm_a[ty][tx] = (d < m_out && i_a < b)
                    ? b3_g[(static_cast<int64_t>(i_a) * mout64 + d) * amid64 + s64]
                    : static_cast<T>(0);
                const int i_b = i0 + ty;
                T xv = static_cast<T>(0);
                if (i_b < b && j_col < b) {
                    const int64_t xidx = x_s_base + static_cast<int64_t>(i_b) * b64 + j_col;
                    xv = x_var[xidx];
                    if (col_scale != nullptr) {
                        xv = xv * col_scale[xidx];
                    }
                }
                sm_b[ty][tx] = xv;
                __syncthreads();
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    tmp_val += sm_a[ty][k] * sm_b[k][tx];
                }
                __syncthreads();
            }
            sm_a[ty][tx] = tmp_val;
            const int j_row = j0 + ty;
            sm_b[ty][tx] = (j_row < b && n < m_in)
                ? b1_s[(static_cast<int64_t>(j_row) * amid64 + s64) * min64 + n]
                : static_cast<T>(0);
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                acc += sm_a[ty][k] * sm_b[k][tx];
            }
            __syncthreads();
        }
    }

    double sq = 0.0;
    if (d < m_out && n < m_in) {
        y_out[static_cast<int64_t>(d) * min64 + n] = acc;
        const double od = static_cast<double>(acc);
        sq = od * od;
    }
    if (norm_sq_out != nullptr) {
        block256_atomic_add_d(sq, norm_sq_out, sm_w);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_clos3_b2_matvec_f32(
    const float* __restrict__ b3_g,
    const float* __restrict__ b1_s,
    const float* __restrict__ x_var,
    const float* __restrict__ col_scale,
    float* __restrict__ y_out,
    double* __restrict__ norm_sq_out,
    int b, int m_out, int a_mid, int m_in
) {
    clos3_b2_matvec_impl<float>(b3_g, b1_s, x_var, col_scale, y_out, norm_sq_out, b, m_out, a_mid, m_in);
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_clos3_b2_matvec_f64(
    const double* __restrict__ b3_g,
    const double* __restrict__ b1_s,
    const double* __restrict__ x_var,
    const double* __restrict__ col_scale,
    double* __restrict__ y_out,
    double* __restrict__ norm_sq_out,
    int b, int m_out, int a_mid, int m_in
) {
    clos3_b2_matvec_impl<double>(b3_g, b1_s, x_var, col_scale, y_out, norm_sq_out, b, m_out, a_mid, m_in);
}

template <typename T>
__device__ __forceinline__ void clos3_b2_rmatvec_impl(
    const T* __restrict__ b3_g,       // [b, m_out, a_mid]
    const T* __restrict__ b1_s,       // [b, a_mid, m_in]
    const T* __restrict__ u_mat,      // [m_out, m_in]
    const T* __restrict__ col_scale,  // optional [a_mid, b, b]
    T* __restrict__ out,              // [a_mid, b, b]
    double* __restrict__ norm_sq_out, // optional scalar FP64
    int b, int m_out, int a_mid, int m_in
) {
    __shared__ T sm_a[16][17];
    __shared__ T sm_b[16][17];
    __shared__ double sm_w[8];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int i = blockIdx.y * 16 + ty;
    const int j = blockIdx.x * 16 + tx;
    const int64_t b64 = static_cast<int64_t>(b);
    const int64_t mout64 = static_cast<int64_t>(m_out);
    const int64_t amid64 = static_cast<int64_t>(a_mid);
    const int64_t min64 = static_cast<int64_t>(m_in);

    for (int s = blockIdx.z; s < a_mid; s += gridDim.z) {
        const int64_t s64 = static_cast<int64_t>(s);
        T acc = static_cast<T>(0);
        for (int d0 = 0; d0 < m_out; d0 += 16) {
            const int d_loc = d0 + ty;
            T ub_val = static_cast<T>(0);
            for (int n0 = 0; n0 < m_in; n0 += 16) {
                const int n_col = n0 + tx;
                sm_a[ty][tx] = (d_loc < m_out && n_col < m_in)
                    ? u_mat[static_cast<int64_t>(d_loc) * min64 + n_col]
                    : static_cast<T>(0);
                // Coalesced load of b1_s[j_c, s, n_col] transposed into sm_b[tx][ty]
                const int j_c = blockIdx.x * 16 + ty;
                sm_b[tx][ty] = (j_c < b && n_col < m_in)
                    ? b1_s[(static_cast<int64_t>(j_c) * amid64 + s64) * min64 + n_col]
                    : static_cast<T>(0);
                __syncthreads();
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    ub_val += sm_a[ty][k] * sm_b[k][tx];
                }
                __syncthreads();
            }
            sm_b[ty][tx] = ub_val;
            const int d_col = d0 + tx;
            sm_a[ty][tx] = (i < b && d_col < m_out)
                ? b3_g[(static_cast<int64_t>(i) * mout64 + d_col) * amid64 + s64]
                : static_cast<T>(0);
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                acc += sm_a[ty][k] * sm_b[k][tx];
            }
            __syncthreads();
        }
        double sq = 0.0;
        if (i < b && j < b) {
            const int64_t oidx = (s64 * b64 + i) * b64 + j;
            if (col_scale != nullptr) {
                acc = acc * col_scale[oidx];
            }
            out[oidx] = acc;
            const double od = static_cast<double>(acc);
            sq = od * od;
        }
        if (norm_sq_out != nullptr) {
            block256_atomic_add_d(sq, norm_sq_out, sm_w);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_clos3_b2_rmatvec_f32(
    const float* __restrict__ b3_g,
    const float* __restrict__ b1_s,
    const float* __restrict__ u_mat,
    const float* __restrict__ col_scale,
    float* __restrict__ out,
    double* __restrict__ norm_sq_out,
    int b, int m_out, int a_mid, int m_in
) {
    clos3_b2_rmatvec_impl<float>(b3_g, b1_s, u_mat, col_scale, out, norm_sq_out, b, m_out, a_mid, m_in);
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_clos3_b2_rmatvec_f64(
    const double* __restrict__ b3_g,
    const double* __restrict__ b1_s,
    const double* __restrict__ u_mat,
    const double* __restrict__ col_scale,
    double* __restrict__ out,
    double* __restrict__ norm_sq_out,
    int b, int m_out, int a_mid, int m_in
) {
    clos3_b2_rmatvec_impl<double>(b3_g, b1_s, u_mat, col_scale, out, norm_sq_out, b, m_out, a_mid, m_in);
}

template <typename T>
__device__ __forceinline__ void clos3_b3_matvec_impl(
    const T* __restrict__ gl_blk, // [m_out, b, a_out]
    const T* __restrict__ y_s,    // [b, a_mid, m_in]
    const T* __restrict__ x_var,  // [b, a_out, a_mid]
    T* __restrict__ y_out,        // [m_out, m_in]
    int b, int m_out, int a_out, int a_mid, int m_in
) {
    __shared__ T sm_a[16][17];
    __shared__ T sm_b[16][17];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int d = blockIdx.y * 16 + ty;
    const int n = blockIdx.x * 16 + tx;
    const int64_t b64 = static_cast<int64_t>(b);
    const int64_t aout64 = static_cast<int64_t>(a_out);
    const int64_t amid64 = static_cast<int64_t>(a_mid);
    const int64_t min64 = static_cast<int64_t>(m_in);

    T acc = static_cast<T>(0);
    for (int i = 0; i < b; ++i) {
        const int64_t i64 = static_cast<int64_t>(i);
        const int64_t x_i_base = i64 * aout64 * amid64;
        const int64_t y_i_base = i64 * amid64 * min64;
        for (int s0 = 0; s0 < a_mid; s0 += 16) {
            const int s_col = s0 + tx;
            T tmp_val = static_cast<T>(0);
            for (int p0 = 0; p0 < a_out; p0 += 16) {
                const int p_a = p0 + tx;
                sm_a[ty][tx] = (d < m_out && p_a < a_out)
                    ? gl_blk[(static_cast<int64_t>(d) * b64 + i64) * aout64 + p_a]
                    : static_cast<T>(0);
                const int p_b = p0 + ty;
                sm_b[ty][tx] = (p_b < a_out && s_col < a_mid)
                    ? x_var[x_i_base + static_cast<int64_t>(p_b) * amid64 + s_col]
                    : static_cast<T>(0);
                __syncthreads();
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    tmp_val += sm_a[ty][k] * sm_b[k][tx];
                }
                __syncthreads();
            }
            sm_a[ty][tx] = tmp_val;
            const int s_row = s0 + ty;
            sm_b[ty][tx] = (s_row < a_mid && n < m_in)
                ? y_s[y_i_base + static_cast<int64_t>(s_row) * min64 + n]
                : static_cast<T>(0);
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                acc += sm_a[ty][k] * sm_b[k][tx];
            }
            __syncthreads();
        }
    }
    if (d < m_out && n < m_in) {
        y_out[static_cast<int64_t>(d) * min64 + n] = acc;
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_clos3_b3_matvec_f32(
    const float* __restrict__ gl_blk,
    const float* __restrict__ y_s,
    const float* __restrict__ x_var,
    float* __restrict__ y_out,
    int b, int m_out, int a_out, int a_mid, int m_in
) {
    clos3_b3_matvec_impl<float>(gl_blk, y_s, x_var, y_out, b, m_out, a_out, a_mid, m_in);
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_clos3_b3_matvec_f64(
    const double* __restrict__ gl_blk,
    const double* __restrict__ y_s,
    const double* __restrict__ x_var,
    double* __restrict__ y_out,
    int b, int m_out, int a_out, int a_mid, int m_in
) {
    clos3_b3_matvec_impl<double>(gl_blk, y_s, x_var, y_out, b, m_out, a_out, a_mid, m_in);
}

template <typename T>
__device__ __forceinline__ void clos3_b3_rmatvec_impl(
    const T* __restrict__ gl_blk, // [m_out, b, a_out]
    const T* __restrict__ y_s,    // [b, a_mid, m_in]
    const T* __restrict__ u_mat,  // [m_out, m_in]
    T* __restrict__ out,          // [b, a_out, a_mid]
    int b, int m_out, int a_out, int a_mid, int m_in
) {
    __shared__ T sm_a[16][17];
    __shared__ T sm_b[16][17];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int p = blockIdx.y * 16 + ty;
    const int s = blockIdx.x * 16 + tx;
    const int64_t b64 = static_cast<int64_t>(b);
    const int64_t aout64 = static_cast<int64_t>(a_out);
    const int64_t amid64 = static_cast<int64_t>(a_mid);
    const int64_t min64 = static_cast<int64_t>(m_in);

    for (int i = blockIdx.z; i < b; i += gridDim.z) {
        const int64_t i64 = static_cast<int64_t>(i);
        const int64_t y_i_base = i64 * amid64 * min64;
        T acc = static_cast<T>(0);
        for (int d0 = 0; d0 < m_out; d0 += 16) {
            const int d_loc = d0 + ty;
            T uy_val = static_cast<T>(0);
            for (int n0 = 0; n0 < m_in; n0 += 16) {
                const int n_col = n0 + tx;
                sm_a[ty][tx] = (d_loc < m_out && n_col < m_in)
                    ? u_mat[static_cast<int64_t>(d_loc) * min64 + n_col]
                    : static_cast<T>(0);
                // Coalesced load of y_s[i, s_c, n_col] transposed into sm_b[tx][ty]
                const int s_c = blockIdx.x * 16 + ty;
                sm_b[tx][ty] = (s_c < a_mid && n_col < m_in)
                    ? y_s[y_i_base + static_cast<int64_t>(s_c) * min64 + n_col]
                    : static_cast<T>(0);
                __syncthreads();
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    uy_val += sm_a[ty][k] * sm_b[k][tx];
                }
                __syncthreads();
            }
            sm_b[ty][tx] = uy_val;
            // Coalesced load of gl_blk[d_c, i, p_c] transposed into sm_a[tx][ty]
            const int d_c = d0 + ty;
            const int p_c = blockIdx.y * 16 + tx;
            sm_a[tx][ty] = (d_c < m_out && p_c < a_out)
                ? gl_blk[(static_cast<int64_t>(d_c) * b64 + i64) * aout64 + p_c]
                : static_cast<T>(0);
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                acc += sm_a[ty][k] * sm_b[k][tx];
            }
            __syncthreads();
        }
        if (p < a_out && s < a_mid) {
            out[(i64 * aout64 + p) * amid64 + s] = acc;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_clos3_b3_rmatvec_f32(
    const float* __restrict__ gl_blk,
    const float* __restrict__ y_s,
    const float* __restrict__ u_mat,
    float* __restrict__ out,
    int b, int m_out, int a_out, int a_mid, int m_in
) {
    clos3_b3_rmatvec_impl<float>(gl_blk, y_s, u_mat, out, b, m_out, a_out, a_mid, m_in);
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_clos3_b3_rmatvec_f64(
    const double* __restrict__ gl_blk,
    const double* __restrict__ y_s,
    const double* __restrict__ u_mat,
    double* __restrict__ out,
    int b, int m_out, int a_out, int a_mid, int m_in
) {
    clos3_b3_rmatvec_impl<double>(gl_blk, y_s, u_mat, out, b, m_out, a_out, a_mid, m_in);
}

template <typename T>
__device__ __forceinline__ void clos3_reconstruct_err_impl(
    const T* __restrict__ b1,          // [b, a_mid, a_in]
    const T* __restrict__ b2,          // [a_mid, b, b]
    const T* __restrict__ b3,          // [b, a_out, a_mid]
    const T* __restrict__ w_tgt,       // optional [b*a_out, b*a_in]
    T* __restrict__ c_out,             // optional [b*a_out, b*a_in]
    double* __restrict__ err_sq_out,   // optional scalar FP64
    int b, int a_out, int a_mid, int a_in
) {
    __shared__ T sm_a[16][17];
    __shared__ T sm_b[16][17];
    __shared__ T sm_b2[16];
    __shared__ double sm_w[8];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int p = blockIdx.y * 16 + ty;
    const int q = blockIdx.x * 16 + tx;
    const int total_blocks = b * b;
    const int64_t b64 = static_cast<int64_t>(b);
    const int64_t aout64 = static_cast<int64_t>(a_out);
    const int64_t amid64 = static_cast<int64_t>(a_mid);
    const int64_t ain64 = static_cast<int64_t>(a_in);
    const int64_t d_in64 = b64 * ain64;

    for (int ij = blockIdx.z; ij < total_blocks; ij += gridDim.z) {
        const int i = ij / b;
        const int j = ij - i * b;
        const int64_t i64 = static_cast<int64_t>(i);
        const int64_t j64 = static_cast<int64_t>(j);
        T acc = static_cast<T>(0);
        for (int s0 = 0; s0 < a_mid; s0 += 16) {
            if (ty == 0) {
                const int s_k = s0 + tx;
                sm_b2[tx] = (s_k < a_mid)
                    ? b2[(static_cast<int64_t>(s_k) * b64 + i64) * b64 + j64]
                    : static_cast<T>(0);
            }
            const int s_a = s0 + tx;
            sm_a[ty][tx] = (p < a_out && s_a < a_mid)
                ? b3[(i64 * aout64 + p) * amid64 + s_a]
                : static_cast<T>(0);
            const int s_b = s0 + ty;
            sm_b[ty][tx] = (s_b < a_mid && q < a_in)
                ? b1[(j64 * amid64 + s_b) * ain64 + q]
                : static_cast<T>(0);
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const T w32 = sm_a[ty][k] * sm_b2[k];
                acc += w32 * sm_b[k][tx];
            }
            __syncthreads();
        }
        double sq = 0.0;
        if (p < a_out && q < a_in) {
            const int64_t idx = (i64 * aout64 + p) * d_in64 + (j64 * ain64 + q);
            if (c_out != nullptr) {
                c_out[idx] = acc;
            }
            if (w_tgt != nullptr && err_sq_out != nullptr) {
                const double diff = static_cast<double>(acc) - static_cast<double>(w_tgt[idx]);
                sq = diff * diff;
            }
        }
        if (w_tgt != nullptr && err_sq_out != nullptr) {
            block256_atomic_add_d(sq, err_sq_out, sm_w);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_clos3_reconstruct_err_f32(
    const float* __restrict__ b1,
    const float* __restrict__ b2,
    const float* __restrict__ b3,
    const float* __restrict__ w_tgt,
    float* __restrict__ c_out,
    double* __restrict__ err_sq_out,
    int b, int a_out, int a_mid, int a_in
) {
    clos3_reconstruct_err_impl<float>(b1, b2, b3, w_tgt, c_out, err_sq_out, b, a_out, a_mid, a_in);
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_clos3_reconstruct_err_f64(
    const double* __restrict__ b1,
    const double* __restrict__ b2,
    const double* __restrict__ b3,
    const double* __restrict__ w_tgt,
    double* __restrict__ c_out,
    double* __restrict__ err_sq_out,
    int b, int a_out, int a_mid, int a_in
) {
    clos3_reconstruct_err_impl<double>(b1, b2, b3, w_tgt, c_out, err_sq_out, b, a_out, a_mid, a_in);
}

template <typename T>
__device__ __forceinline__ void swiglu_conflict_gram_impl(
    const T* __restrict__ g_a,      // [m, d]
    const T* __restrict__ g_b,      // [n, d]
    T* __restrict__ cos_out,        // [m, n]
    uint8_t* __restrict__ mask_out, // [m, n]
    int32_t* __restrict__ deg_out,  // optional [m]
    int m, int n, int d, int symmetric, double conflict_tol
) {
    __shared__ T sm_a[16][33];
    __shared__ T sm_b[16][33];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * 16 + ty;
    const int col = blockIdx.x * 16 + tx;
    const int col_load = blockIdx.x * 16 + ty;
    const int64_t d64 = static_cast<int64_t>(d);
    const int64_t n64 = static_cast<int64_t>(n);

    T acc = static_cast<T>(0);
    for (int k0 = 0; k0 < d; k0 += 32) {
        const int ka0 = k0 + tx;
        const int ka1 = k0 + tx + 16;
        sm_a[ty][tx] = (row < m && ka0 < d) ? g_a[static_cast<int64_t>(row) * d64 + ka0] : static_cast<T>(0);
        sm_a[ty][tx + 16] = (row < m && ka1 < d) ? g_a[static_cast<int64_t>(row) * d64 + ka1] : static_cast<T>(0);
        sm_b[ty][tx] = (col_load < n && ka0 < d) ? g_b[static_cast<int64_t>(col_load) * d64 + ka0] : static_cast<T>(0);
        sm_b[ty][tx + 16] = (col_load < n && ka1 < d) ? g_b[static_cast<int64_t>(col_load) * d64 + ka1] : static_cast<T>(0);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            acc += sm_a[ty][k] * sm_b[tx][k];
        }
        __syncthreads();
    }

    int is_conf_i = 0;
    if (row < m && col < n) {
        const int64_t oidx = static_cast<int64_t>(row) * n64 + col;
        cos_out[oidx] = acc;
        const bool conf = (static_cast<double>(acc) < conflict_tol) && !(symmetric != 0 && row == col);
        mask_out[oidx] = conf ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
        is_conf_i = conf ? 1 : 0;
    }
    if (deg_out != nullptr) {
        // Each `ty` spans exactly 16 consecutive `tx` lanes inside a 32-lane warp
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            is_conf_i += __shfl_down_sync(0xffffffffu, is_conf_i, off, 16);
        }
        if (tx == 0 && row < m && is_conf_i > 0) {
            atomicAdd(deg_out + row, is_conf_i);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_swiglu_conflict_gram_f32(
    const float* __restrict__ g_a,
    const float* __restrict__ g_b,
    float* __restrict__ cos_out,
    uint8_t* __restrict__ mask_out,
    int32_t* __restrict__ deg_out,
    int m, int n, int d, int symmetric, double conflict_tol
) {
    swiglu_conflict_gram_impl<float>(g_a, g_b, cos_out, mask_out, deg_out, m, n, d, symmetric, conflict_tol);
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_swiglu_conflict_gram_f64(
    const double* __restrict__ g_a,
    const double* __restrict__ g_b,
    double* __restrict__ cos_out,
    uint8_t* __restrict__ mask_out,
    int32_t* __restrict__ deg_out,
    int m, int n, int d, int symmetric, double conflict_tol
) {
    swiglu_conflict_gram_impl<double>(g_a, g_b, cos_out, mask_out, deg_out, m, n, d, symmetric, conflict_tol);
}

// ============================================================================
// FAMILY B1: Fused SM 7.5 Gated DeltaNet Pre->Post-Read Forward & Backward
// ============================================================================

extern "C" __global__ void __launch_bounds__(128, 2)
chord_v70_delta_postread_fwd_f32(
    const float* __restrict__ q,       // [B, T, H_k, r_k] (pre-normalized & scaled)
    const float* __restrict__ k,       // [B, T, H_k, r_k] (pre-normalized)
    const float* __restrict__ v,       // [B, T, H_v, r_v]
    const float* __restrict__ a,       // [B, T, H_v]
    const float* __restrict__ beta,    // [B, T, H_v]
    const int64_t* __restrict__ seg,   // optional [B, T]
    float* __restrict__ out,           // [B, T, H_v, r_v]
    float* __restrict__ s_final,       // optional [B, H_v, r_v, r_k]
    float* __restrict__ s_ckpt,        // optional [B, H_v, n_chunks, r_v, r_k]
    int B, int T, int H_k, int H_v, int r_k, int r_v, int chunk_size, int n_chunks
) {
    extern __shared__ float smem[];
    float* s_tile = smem;                        // [4 * r_k]
    float* q_sm = s_tile + 4 * r_k;              // [r_k]
    float* k_sm = q_sm + r_k;                    // [r_k]

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + wid;
    const int rep = H_v / H_k;
    const int total_bh = B * H_v;
    const int64_t t64 = static_cast<int64_t>(T);
    const int64_t hk64 = static_cast<int64_t>(H_k);
    const int64_t hv64 = static_cast<int64_t>(H_v);
    const int64_t rk64 = static_cast<int64_t>(r_k);
    const int64_t rv64 = static_cast<int64_t>(r_v);
    const int64_t nch64 = static_cast<int64_t>(n_chunks);
    float* my_s = s_tile + wid * r_k;

    for (int bh = blockIdx.y; bh < total_bh; bh += gridDim.y) {
        const int b_idx = bh / H_v;
        const int hv = bh - b_idx * H_v;
        const int hk = hv / rep;

        for (int c = lane; c < r_k; c += 32) {
            my_s[c] = 0.0f;
        }
        __syncthreads();

        for (int t = 0; t < T; ++t) {
            if (s_ckpt != nullptr && (t % chunk_size) == 0 && row < r_v) {
                const int ch = t / chunk_size;
                const int64_t ck_base =
                    ((static_cast<int64_t>(bh) * nch64 + ch) * rv64 + row) * rk64;
                for (int c = lane; c < r_k; c += 32) {
                    s_ckpt[ck_base + c] = my_s[c];
                }
            }

            const bool reset_t = (t > 0) && (seg != nullptr) &&
                (seg[static_cast<int64_t>(b_idx) * t64 + t] != seg[static_cast<int64_t>(b_idx) * t64 + (t - 1)]);
            if (reset_t) {
                for (int c = lane; c < r_k; c += 32) {
                    my_s[c] = 0.0f;
                }
            }

            const int64_t qk_base = ((static_cast<int64_t>(b_idx) * t64 + t) * hk64 + hk) * rk64;
            for (int c = tid; c < r_k; c += 128) {
                q_sm[c] = q[qk_base + c];
                k_sm[c] = k[qk_base + c];
            }
            __syncthreads();

            if (row < r_v) {
                const int64_t ab_idx = (static_cast<int64_t>(b_idx) * t64 + t) * hv64 + hv;
                const float at = a[ab_idx];
                const float bt = beta[ab_idx];
                const float vi = v[ab_idx * rv64 + row];

                float b_part = 0.0f;
                float rp_part = 0.0f;
                float kq_part = 0.0f;
                for (int c = lane; c < r_k; c += 32) {
                    const float sc = my_s[c];
                    const float kc = k_sm[c];
                    const float qc = q_sm[c];
                    b_part += sc * kc;
                    rp_part += sc * qc;
                    kq_part += kc * qc;
                }
                const float bi = warp_allreduce_sum_f(b_part);
                const float r_pre = warp_allreduce_sum_f(rp_part);
                const float kq = warp_allreduce_sum_f(kq_part);
                const float ui = vi - at * bi;
                const float bui = bt * ui;
                if (lane == 0) {
                    out[ab_idx * rv64 + row] = at * r_pre + bui * kq;
                }
                for (int c = lane; c < r_k; c += 32) {
                    my_s[c] = at * my_s[c] + bui * k_sm[c];
                }
            }
            __syncthreads();
        }

        if (s_final != nullptr && row < r_v) {
            const int64_t sf_base = (static_cast<int64_t>(bh) * rv64 + row) * rk64;
            for (int c = lane; c < r_k; c += 32) {
                s_final[sf_base + c] = my_s[c];
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(64, 2)
chord_v70_delta_postread_bwd_f32(
    const float* __restrict__ q,          // [B, T, H_k, r_k]
    const float* __restrict__ k,          // [B, T, H_k, r_k]
    const float* __restrict__ v,          // [B, T, H_v, r_v]
    const float* __restrict__ a,          // [B, T, H_v]
    const float* __restrict__ beta,       // [B, T, H_v]
    const int64_t* __restrict__ seg,      // optional [B, T]
    const float* __restrict__ s_ckpt,     // [B, H_v, n_chunks, r_v, r_k]
    const float* __restrict__ d_out,      // optional [B, T, H_v, r_v]
    const float* __restrict__ d_s_final,  // optional [B, H_v, r_v, r_k]
    float* __restrict__ d_q,              // [B, T, H_k, r_k] (zero-init)
    float* __restrict__ d_k,              // [B, T, H_k, r_k] (zero-init)
    float* __restrict__ d_v,              // [B, T, H_v, r_v]
    float* __restrict__ d_a,              // [B, T, H_v] (zero-init)
    float* __restrict__ d_beta,           // [B, T, H_v] (zero-init)
    int B, int T, int H_k, int H_v, int r_k, int r_v, int chunk_size, int n_chunks
) {
    extern __shared__ float smem[];
    float* s_hist = smem;                                       // [chunk_size * 2 * r_k]
    float* s_cur = s_hist + chunk_size * 2 * r_k;               // [2 * r_k]
    float* ds_tile = s_cur + 2 * r_k;                           // [2 * r_k]
    float* q_sm = ds_tile + 2 * r_k;                            // [r_k]
    float* k_sm = q_sm + r_k;                                   // [r_k]
    float* b_hist = k_sm + r_k;                                 // [chunk_size * 2]

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..1
    const int lane = tid & 31;
    const int row = blockIdx.x * 2 + wid;
    const int rep = H_v / H_k;
    const int total_bh = B * H_v;
    const int64_t t64 = static_cast<int64_t>(T);
    const int64_t hk64 = static_cast<int64_t>(H_k);
    const int64_t hv64 = static_cast<int64_t>(H_v);
    const int64_t rk64 = static_cast<int64_t>(r_k);
    const int64_t rv64 = static_cast<int64_t>(r_v);
    const int64_t nch64 = static_cast<int64_t>(n_chunks);
    float* my_scur = s_cur + wid * r_k;
    float* my_ds = ds_tile + wid * r_k;

    for (int bh = blockIdx.y; bh < total_bh; bh += gridDim.y) {
        const int b_idx = bh / H_v;
        const int hv = bh - b_idx * H_v;
        const int hk = hv / rep;

        if (d_s_final != nullptr && row < r_v) {
            const int64_t sf_base = (static_cast<int64_t>(bh) * rv64 + row) * rk64;
            for (int c = lane; c < r_k; c += 32) {
                my_ds[c] = d_s_final[sf_base + c];
            }
        } else {
            for (int c = lane; c < r_k; c += 32) {
                my_ds[c] = 0.0f;
            }
        }
        __syncthreads();

        for (int ch = n_chunks - 1; ch >= 0; --ch) {
            const int t0 = ch * chunk_size;
            const int t1 = (t0 + chunk_size < T) ? (t0 + chunk_size) : T;
            const int clen = t1 - t0;

            if (row < r_v) {
                const int64_t ck_base =
                    ((static_cast<int64_t>(bh) * nch64 + ch) * rv64 + row) * rk64;
                for (int c = lane; c < r_k; c += 32) {
                    my_scur[c] = s_ckpt[ck_base + c];
                }
            }
            __syncthreads();

            // Forward replay of chunk into SMEM `s_hist` & `b_hist`
            for (int lt = 0; lt < clen; ++lt) {
                const int t = t0 + lt;
                const bool reset_t = (t > 0) && (seg != nullptr) &&
                    (seg[static_cast<int64_t>(b_idx) * t64 + t] != seg[static_cast<int64_t>(b_idx) * t64 + (t - 1)]);
                if (reset_t) {
                    for (int c = lane; c < r_k; c += 32) {
                        my_scur[c] = 0.0f;
                    }
                }
                float* sh_row = s_hist + (lt * 2 + wid) * r_k;
                for (int c = lane; c < r_k; c += 32) {
                    sh_row[c] = my_scur[c];
                }
                const int64_t qk_base = ((static_cast<int64_t>(b_idx) * t64 + t) * hk64 + hk) * rk64;
                for (int c = tid; c < r_k; c += 64) {
                    k_sm[c] = k[qk_base + c];
                }
                __syncthreads();

                if (row < r_v) {
                    const int64_t ab_idx = (static_cast<int64_t>(b_idx) * t64 + t) * hv64 + hv;
                    const float at = a[ab_idx];
                    const float bt = beta[ab_idx];
                    const float vi = v[ab_idx * rv64 + row];
                    float b_part = 0.0f;
                    for (int c = lane; c < r_k; c += 32) {
                        b_part += my_scur[c] * k_sm[c];
                    }
                    const float bi = warp_allreduce_sum_f(b_part);
                    if (lane == 0) {
                        b_hist[lt * 2 + wid] = bi;
                    }
                    const float bui = bt * (vi - at * bi);
                    for (int c = lane; c < r_k; c += 32) {
                        my_scur[c] = at * my_scur[c] + bui * k_sm[c];
                    }
                }
                __syncthreads();
            }

            // Reverse adjoint sweep across chunk
            for (int lt = clen - 1; lt >= 0; --lt) {
                const int t = t0 + lt;
                const int64_t qk_base = ((static_cast<int64_t>(b_idx) * t64 + t) * hk64 + hk) * rk64;
                for (int c = tid; c < r_k; c += 64) {
                    q_sm[c] = q[qk_base + c];
                    k_sm[c] = k[qk_base + c];
                }
                __syncthreads();

                if (row < r_v) {
                    const int64_t ab_idx = (static_cast<int64_t>(b_idx) * t64 + t) * hv64 + hv;
                    const float at = a[ab_idx];
                    const float bt = beta[ab_idx];
                    const float vi = v[ab_idx * rv64 + row];
                    const float dyi = (d_out != nullptr) ? d_out[ab_idx * rv64 + row] : 0.0f;
                    const float bi = b_hist[lt * 2 + wid];
                    const float ui = vi - at * bi;
                    const float bui = bt * ui;
                    const float* sh_row = s_hist + (lt * 2 + wid) * r_k;

                    float gk_part = 0.0f;
                    float ds_sp_part = 0.0f;
                    for (int c = lane; c < r_k; c += 32) {
                        const float sp = sh_row[c];
                        const float kc = k_sm[c];
                        const float qc = q_sm[c];
                        const float ds_tot = my_ds[c] + dyi * qc;
                        const float s_post = at * sp + bui * kc;
                        gk_part += ds_tot * kc;
                        ds_sp_part += ds_tot * sp;
                        atomicAdd(d_q + qk_base + c, dyi * s_post);
                    }
                    const float gk = warp_allreduce_sum_f(gk_part);
                    const float ds_sp = warp_allreduce_sum_f(ds_sp_part);
                    const float dui = bt * gk;
                    if (lane == 0) {
                        d_v[ab_idx * rv64 + row] = dui;
                        atomicAdd(d_beta + ab_idx, gk * ui);
                        atomicAdd(d_a + ab_idx, ds_sp - dui * bi);
                    }

                    const bool reset_t = (t > 0) && (seg != nullptr) &&
                        (seg[static_cast<int64_t>(b_idx) * t64 + t] != seg[static_cast<int64_t>(b_idx) * t64 + (t - 1)]);
                    for (int c = lane; c < r_k; c += 32) {
                        const float sp = sh_row[c];
                        const float kc = k_sm[c];
                        const float ds_tot = my_ds[c] + dyi * q_sm[c];
                        atomicAdd(d_k + qk_base + c, bui * ds_tot - at * dui * sp);
                        my_ds[c] = reset_t ? 0.0f : (at * (ds_tot - dui * kc));
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// FAMILY B2: Fused Halo-Tiled Doc-Masked SegConjConv4SiLU Forward & Backward
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_conj4_silu_fwd_f32(
    const float* __restrict__ x,      // [B, T, C]
    const float* __restrict__ w_a,    // [C, K]
    const float* __restrict__ w_b,    // [C, K]
    const float* __restrict__ w_c,    // [C, K]
    const float* __restrict__ b_a,    // [C]
    const float* __restrict__ b_b,    // [C]
    const float* __restrict__ b_c,    // [C]
    const float* __restrict__ m2,     // [C]
    const float* __restrict__ m3,     // [C]
    const int64_t* __restrict__ seg,  // optional [B, T]
    float* __restrict__ y_out,        // [B, T, C]
    int B, int T, int C, int K
) {
    // Supports 1 <= K <= 16 with TILE_T = 8 -> max halo+tile = 23 <= 24
    __shared__ float sm_x[24][32];
    __shared__ int64_t sm_seg[24];

    const int tx = threadIdx.x;  // 0..31 (channel)
    const int ty = threadIdx.y;  // 0..7  (time)
    const int c = blockIdx.x * 32 + tx;
    const int t_base = blockIdx.y * 8;
    const int halo = K - 1;
    const int load_len = 8 + halo;
    const int64_t t64 = static_cast<int64_t>(T);
    const int64_t c64 = static_cast<int64_t>(C);
    const int64_t k64 = static_cast<int64_t>(K);

    for (int b_idx = blockIdx.z; b_idx < B; b_idx += gridDim.z) {
        const int64_t b_off = static_cast<int64_t>(b_idx) * t64;
        for (int lt = ty; lt < load_len; lt += 8) {
            const int t_src = t_base - halo + lt;
            const bool valid = (t_src >= 0 && t_src < T);
            sm_x[lt][tx] = (valid && c < C)
                ? x[(b_off + t_src) * c64 + c]
                : 0.0f;
            if (tx == 0) {
                sm_seg[lt] = (valid && seg != nullptr) ? seg[b_off + t_src] : -1ll;
            }
        }
        __syncthreads();

        const int t = t_base + ty;
        if (t < T && c < C) {
            const int64_t my_seg = sm_seg[halo + ty];
            const float m2_c = m2[c];
            const float m3_c = m3[c];
            float ca = b_a[c];
            float cb = b_b[c];
            float cc = (m3_c != 0.0f) ? b_c[c] : 0.0f;
            const int64_t w_base = static_cast<int64_t>(c) * k64;
            for (int d = 0; d < K; ++d) {
                const int src_lt = halo + ty - d;
                const int t_src = t - d;
                if (t_src >= 0 && (seg == nullptr || sm_seg[src_lt] == my_seg)) {
                    const float xv = sm_x[src_lt][tx];
                    ca += xv * w_a[w_base + d];
                    cb += xv * w_b[w_base + d];
                    if (m3_c != 0.0f) {
                        cc += xv * w_c[w_base + d];
                    }
                }
            }
            const float sig2b = sigmoid_safe_f(2.0f * cb);
            float yv = ca * (1.0f - m2_c) + 2.0f * ca * m2_c * sig2b;
            // Bit-exact zero invariance when m3 == 0 (B8!)
            if (m3_c != 0.0f) {
                yv += m3_c * (ca * tanhf(cb) * tanhf(cc));
            }
            y_out[(b_off + t) * c64 + c] = yv;
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_conj4_silu_bwd_f32(
    const float* __restrict__ x,      // [B, T, C]
    const float* __restrict__ dy_in,  // [B, T, C]
    const float* __restrict__ w_a,    // [C, K]
    const float* __restrict__ w_b,    // [C, K]
    const float* __restrict__ w_c,    // [C, K]
    const float* __restrict__ b_a,    // [C]
    const float* __restrict__ b_b,    // [C]
    const float* __restrict__ b_c,    // [C]
    const float* __restrict__ m2,     // [C]
    const float* __restrict__ m3,     // [C]
    const int64_t* __restrict__ seg,  // optional [B, T]
    float* __restrict__ dx_out,       // [B, T, C]
    float* __restrict__ dw_a,         // [C, K] (zero-init)
    float* __restrict__ dw_b,         // [C, K] (zero-init)
    float* __restrict__ dw_c,         // [C, K] (zero-init)
    float* __restrict__ db_a,         // [C] (zero-init)
    float* __restrict__ db_b,         // [C] (zero-init)
    float* __restrict__ db_c,         // [C] (zero-init)
    float* __restrict__ dm2,          // [C] (zero-init)
    float* __restrict__ dm3,          // [C] (zero-init)
    int B, int T, int C, int K
) {
    // 1 <= K <= 16, TILE_T = 8:
    //   sm_x covers [t_base - (K-1) .. t_base + 8 + (K-1) - 1] -> max 38 <= 40
    //   sm_da/db/dc cover [t_base .. t_base + 8 + (K-1) - 1]   -> max 23 <= 24
    //   Total static SMEM = (40*32 + 3*24*32 + 8*32)*4 + 40*8 = 15,680 B <= 48,000 B!
    __shared__ float sm_x[40][32];
    __shared__ float sm_da[24][32];
    __shared__ float sm_db[24][32];
    __shared__ float sm_dc[24][32];
    __shared__ float sm_red[8][32];
    __shared__ int64_t sm_seg[40];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int c = blockIdx.x * 32 + tx;
    const int t_base = blockIdx.y * 8;
    const int halo = K - 1;
    const int x_len = 8 + 2 * halo;
    const int d_len = 8 + halo;
    const int64_t t64 = static_cast<int64_t>(T);
    const int64_t c64 = static_cast<int64_t>(C);
    const int64_t k64 = static_cast<int64_t>(K);
    const int64_t w_base = static_cast<int64_t>(c) * k64;

    for (int b_idx = blockIdx.z; b_idx < B; b_idx += gridDim.z) {
        const int64_t b_off = static_cast<int64_t>(b_idx) * t64;
        for (int lt = ty; lt < x_len; lt += 8) {
            const int t_src = t_base - halo + lt;
            const bool valid = (t_src >= 0 && t_src < T);
            sm_x[lt][tx] = (valid && c < C)
                ? x[(b_off + t_src) * c64 + c]
                : 0.0f;
            if (tx == 0) {
                sm_seg[lt] = (valid && seg != nullptr) ? seg[b_off + t_src] : -1ll;
            }
        }
        __syncthreads();

        float my_dm2 = 0.0f;
        float my_dm3 = 0.0f;
        for (int lt = ty; lt < d_len; lt += 8) {
            const int t = t_base + lt;
            float da_v = 0.0f;
            float db_v = 0.0f;
            float dc_v = 0.0f;
            if (t < T && c < C) {
                const int64_t my_seg = sm_seg[halo + lt];
                float ca = b_a[c];
                float cb = b_b[c];
                float cc = b_c[c];
                for (int d = 0; d < K; ++d) {
                    const int src_lt = halo + lt - d;
                    const int t_src = t - d;
                    if (t_src >= 0 && (seg == nullptr || sm_seg[src_lt] == my_seg)) {
                        const float xv = sm_x[src_lt][tx];
                        ca += xv * w_a[w_base + d];
                        cb += xv * w_b[w_base + d];
                        cc += xv * w_c[w_base + d];
                    }
                }
                const float dy = dy_in[(b_off + t) * c64 + c];
                const float m2_c = m2[c];
                const float m3_c = m3[c];
                const float sig2b = sigmoid_safe_f(2.0f * cb);
                const float sig_m2b = sigmoid_safe_f(-2.0f * cb);
                const float sig2c = sigmoid_safe_f(2.0f * cc);
                const float sig_m2c = sigmoid_safe_f(-2.0f * cc);
                const float tb = tanhf(cb);
                const float tc = tanhf(cc);
                const float sech2_b = 4.0f * sig2b * sig_m2b;
                const float sech2_c = 4.0f * sig2c * sig_m2c;

                const float dya = (1.0f - m2_c) + 2.0f * m2_c * sig2b + m3_c * tb * tc;
                const float dyb = ca * sech2_b * (m2_c + m3_c * tc);
                const float dyc = m3_c * ca * tb * sech2_c;
                da_v = dy * dya;
                db_v = dy * dyb;
                dc_v = dy * dyc;
                if (lt < 8) {
                    // Always evaluate live m3.grad even when m3 == 0 (B8!)
                    my_dm2 = dy * ca * tb;
                    my_dm3 = dy * ca * tb * tc;
                }
            }
            sm_da[lt][tx] = da_v;
            sm_db[lt][tx] = db_v;
            sm_dc[lt][tx] = dc_v;
        }
        __syncthreads();

        // 1. Direct zero-atomic coalesced dx write for owned timesteps ty in [0..7]
        const int t = t_base + ty;
        if (t < T && c < C) {
            const int64_t my_seg = sm_seg[halo + ty];
            float dx_v = 0.0f;
            for (int d = 0; d < K; ++d) {
                const int t_fut = t + d;
                if (t_fut < T && (seg == nullptr || sm_seg[halo + ty + d] == my_seg)) {
                    dx_v += sm_da[ty + d][tx] * w_a[w_base + d]
                          + sm_db[ty + d][tx] * w_b[w_base + d]
                          + sm_dc[ty + d][tx] * w_c[w_base + d];
                }
            }
            dx_out[(b_off + t) * c64 + c] = dx_v;
        }

        // 2. Tile-reduced parameter gradients (1 atomic per channel per 8 timesteps!)
        // db_a
        sm_red[ty][tx] = sm_da[ty][tx];
        __syncthreads();
        if (ty == 0 && c < C) {
            float s = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) s += sm_red[r][tx];
            atomicAdd(db_a + c, s);
        }
        __syncthreads();
        // db_b
        sm_red[ty][tx] = sm_db[ty][tx];
        __syncthreads();
        if (ty == 0 && c < C) {
            float s = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) s += sm_red[r][tx];
            atomicAdd(db_b + c, s);
        }
        __syncthreads();
        // db_c
        sm_red[ty][tx] = sm_dc[ty][tx];
        __syncthreads();
        if (ty == 0 && c < C) {
            float s = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) s += sm_red[r][tx];
            atomicAdd(db_c + c, s);
        }
        __syncthreads();
        // dm2
        sm_red[ty][tx] = my_dm2;
        __syncthreads();
        if (ty == 0 && c < C) {
            float s = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) s += sm_red[r][tx];
            atomicAdd(dm2 + c, s);
        }
        __syncthreads();
        // dm3
        sm_red[ty][tx] = my_dm3;
        __syncthreads();
        if (ty == 0 && c < C) {
            float s = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) s += sm_red[r][tx];
            atomicAdd(dm3 + c, s);
        }
        __syncthreads();

        // dw_a, dw_b, dw_c per lag d in 0..K-1 (zero .local arrays!)
        const int64_t my_seg = sm_seg[halo + ty];
        for (int d = 0; d < K; ++d) {
            const int t_src = t - d;
            const bool active = (t < T && t_src >= 0 && c < C && (seg == nullptr || sm_seg[halo + ty - d] == my_seg));
            const float xv = active ? sm_x[halo + ty - d][tx] : 0.0f;

            sm_red[ty][tx] = active ? (sm_da[ty][tx] * xv) : 0.0f;
            __syncthreads();
            if (ty == 0 && c < C) {
                float s = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) s += sm_red[r][tx];
                atomicAdd(dw_a + w_base + d, s);
            }
            __syncthreads();

            sm_red[ty][tx] = active ? (sm_db[ty][tx] * xv) : 0.0f;
            __syncthreads();
            if (ty == 0 && c < C) {
                float s = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) s += sm_red[r][tx];
                atomicAdd(dw_b + w_base + d, s);
            }
            __syncthreads();

            sm_red[ty][tx] = active ? (sm_dc[ty][tx] * xv) : 0.0f;
            __syncthreads();
            if (ty == 0 && c < C) {
                float s = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) s += sm_red[r][tx];
                atomicAdd(dw_c + w_base + d, s);
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// FAMILY B3: Fused Overflow-Safe RMSNormGated Forward & Backward (Exact B5 Parity)
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_rmsnorm_gated_fwd_f32(
    const float* __restrict__ x,          // [N, D] (promoted from x_dtype)
    const float* __restrict__ z,          // [N, D] (promoted from z_dtype)
    const float* __restrict__ w,          // [D] (promoted from w_dtype)
    float* __restrict__ y_out,            // [N, D] (rounded to x_dtype)
    float* __restrict__ inv_scale_out,    // [N]
    float* __restrict__ rstd_s_out,       // [N]
    int64_t N, int D, float eps, int unit_offset, int x_dtype_code, int w_dtype_code
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t d64 = static_cast<int64_t>(D);
    const float inv_d = 1.0f / static_cast<float>(D);
    const bool narrow_mul = (unit_offset == 0) && (x_dtype_code != 0) && (w_dtype_code == x_dtype_code);

    for (int64_t row = static_cast<int64_t>(blockIdx.x) * 8ll + wid;
         row < N;
         row += static_cast<int64_t>(gridDim.x) * 8ll) {
        const int64_t base = row * d64;
        float rmax = 0.0f;
        for (int c = lane; c < D; c += 32) {
            rmax = fmaxf(rmax, fabsf(x[base + c]));
        }
        rmax = warp_allreduce_max_f(rmax);
        const float scale = (isfin_f(rmax) && rmax > 1.0f) ? rmax : 1.0f;
        const float inv_s = 1.0f / scale;

        float sq = 0.0f;
        for (int c = lane; c < D; c += 32) {
            const float xs = x[base + c] * inv_s;
            sq += xs * xs;
        }
        const float msq = warp_allreduce_sum_f(sq) * inv_d;
        const float rstd_s = rsqrtf(msq + eps * inv_s * inv_s);
        if (lane == 0) {
            inv_scale_out[row] = inv_s;
            rstd_s_out[row] = rstd_s;
        }

        for (int c = lane; c < D; c += 32) {
            // Exact `chord_v70_macroblock.RMSNormGatedV70` cast boundary (`rms_norm_v70` rounds to x.dtype!)
            const float xn_raw = (x[base + c] * inv_s) * rstd_s;
            const float xn_q = round_dtype_f32(xn_raw, x_dtype_code);
            const float g = (unit_offset != 0) ? (1.0f + w[c]) : w[c];
            float ng = g * xn_q;
            if (narrow_mul) {
                ng = round_dtype_f32(ng, x_dtype_code);
            }
            const float zv = z[base + c];
            // Match PyTorch CUDA silu exact operation order (closes B5 boundary parity!)
            const float silu_z = zv / (1.0f + expf(-zv));
            y_out[base + c] = round_dtype_f32(ng * silu_z, x_dtype_code);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_rmsnorm_gated_bwd_f32(
    const float* __restrict__ dy_in,      // [N, D]
    const float* __restrict__ x,          // [N, D]
    const float* __restrict__ z,          // [N, D]
    const float* __restrict__ w,          // [D]
    const float* __restrict__ inv_scale,  // [N]
    const float* __restrict__ rstd_s_in,  // [N]
    float* __restrict__ dx_out,           // [N, D]
    float* __restrict__ dz_out,           // [N, D]
    float* __restrict__ dw_out,           // [D] (zero-init)
    int64_t N, int D, int unit_offset, int x_dtype_code, int w_dtype_code
) {
    __shared__ float sm_dw[8][32];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t d64 = static_cast<int64_t>(D);
    const float inv_d = 1.0f / static_cast<float>(D);
    const bool narrow_mul = (unit_offset == 0) && (x_dtype_code != 0) && (w_dtype_code == x_dtype_code);

    for (int64_t base_r = static_cast<int64_t>(blockIdx.x) * 8ll;
         base_r < N;
         base_r += static_cast<int64_t>(gridDim.x) * 8ll) {
        const int64_t row = base_r + wid;
        const bool valid_row = (row < N);
        const int64_t base = valid_row ? (row * d64) : 0ll;
        const float inv_s = valid_row ? inv_scale[row] : 0.0f;
        const float rstd_s = valid_row ? rstd_s_in[row] : 0.0f;

        float dot_part = 0.0f;
        for (int c0 = 0; c0 < D; c0 += 32) {
            const int c = c0 + lane;
            float dw_c = 0.0f;
            if (valid_row && c < D) {
                const float dy = dy_in[base + c];
                const float zv = z[base + c];
                const float sz = 1.0f / (1.0f + expf(-zv));
                const float silu_z = zv / (1.0f + expf(-zv));
                const float bracket = 1.0f + zv * (1.0f - sz);
                const float xn_raw = (x[base + c] * inv_s) * rstd_s;
                const float xn_q = round_dtype_f32(xn_raw, x_dtype_code);
                const float g = (unit_offset != 0) ? (1.0f + w[c]) : w[c];
                float ng = g * xn_q;
                if (narrow_mul) {
                    ng = round_dtype_f32(ng, x_dtype_code);
                }

                dz_out[base + c] = ((dy * ng) * sz) * bracket;
                const float d_ng = dy * silu_z;
                float d_xn_q = 0.0f;
                if (narrow_mul) {
                    const float d_ng_q = round_dtype_f32(d_ng, x_dtype_code);
                    d_xn_q = round_dtype_f32(d_ng_q * g, x_dtype_code);
                    dw_c = round_dtype_f32(d_ng_q * xn_q, x_dtype_code);
                } else {
                    d_xn_q = round_dtype_f32(d_ng * g, x_dtype_code);
                    dw_c = d_ng * xn_q;
                }
                dot_part += d_xn_q * xn_raw;
            }
            sm_dw[wid][lane] = dw_c;
            __syncthreads();
            if (wid == 0 && c < D) {
                float s = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) s += sm_dw[r][lane];
                atomicAdd(dw_out + c, s);
            }
            __syncthreads();
        }

        if (valid_row) {
            const float mean_dot = warp_allreduce_sum_f(dot_part) * inv_d;
            const float coeff = inv_s * rstd_s;
            for (int c = lane; c < D; c += 32) {
                const float dy = dy_in[base + c];
                const float zv = z[base + c];
                const float silu_z = zv / (1.0f + expf(-zv));
                const float xn_raw = (x[base + c] * inv_s) * rstd_s;
                const float g = (unit_offset != 0) ? (1.0f + w[c]) : w[c];
                const float d_ng = dy * silu_z;
                const float d_xn_q = narrow_mul
                    ? round_dtype_f32(round_dtype_f32(d_ng, x_dtype_code) * g, x_dtype_code)
                    : round_dtype_f32(d_ng * g, x_dtype_code);
                dx_out[base + c] = coeff * (d_xn_q - xn_raw * mean_dot);
            }
        }
    }
}

// ============================================================================
// FAMILY B4: Fused 1-Pass Warp-Per-Row Chunked Vocab Guarded O6 Step (FP32 & FP16 p)
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v70_vocab_o6_chunk_f32(
    void* __restrict__ p_chunk,         // [N_rows, D] (fp32 or fp16)
    const void* __restrict__ g_chunk,   // [N_rows, D] (fp32/fp16/bf16)
    float* __restrict__ mom_chunk,      // [N_rows, D] (fp32)
    int32_t* __restrict__ stats_out,    // [2]: [nonfinite_count, restart_count]
    int64_t N_rows, int D, int p_is_fp16, int g_dtype_code,
    int apply_wd, float wd_mul, float beta, float one_m_beta,
    int nesterov, int has_box, float box_lo, float box_hi,
    double eps, double r_star, double frob_floor, double guard_gamma,
    int commit
) {
    constexpr double U64 = 1.1102230246251565e-16;
    constexpr double U32 = 5.9604644775390625e-8;
    constexpr double SUB64 = 4.9406564584124654e-324;
    constexpr double F32_MAX_D = 3.4028234663852886e+38;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t D64 = static_cast<int64_t>(D);
    const double d_elem_d = static_cast<double>(D64);
    const double vec_eps_d = static_cast<double>(D64 + 8ll) * U64;
    const double margin_v = 4.0 * U32 + 2.0e-7 + static_cast<double>(D64 + 16ll) * U64;
    const double vec_shrink_d = 1.0 + margin_v;

    for (int64_t row = static_cast<int64_t>(blockIdx.x) * 8ll + wid;
         row < N_rows;
         row += static_cast<int64_t>(gridDim.x) * 8ll) {
        const int64_t row_off = row * D64;

        bool fin_in = true;
        float max_e = 0.0f;
        float max_g = 0.0f;
        for (int64_t c = lane; c < D64; c += 32ll) {
            const int64_t idx = row_off + c;
            const float g = load_grad_f32(g_chunk, idx, g_dtype_code);
            const float m_old = mom_chunk[idx];
            const float p_old = load_elem_typed_f32(p_chunk, idx, p_is_fp16);
            const float m = __fadd_rn(__fmul_rn(beta, m_old), __fmul_rn(one_m_beta, g));
            const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
            if ((!isfin_f(g)) || (!isfin_f(m_old)) || (!isfin_f(p_old)) || (!isfin_f(m)) || (!isfin_f(ge))) {
                fin_in = false;
            }
            max_e = fmaxf(max_e, fabsf(ge));
            max_g = fmaxf(max_g, fabsf(g));
        }
        if (__all_sync(0xffffffffu, fin_in ? 1 : 0) == 0) {
            if (lane == 0 && stats_out != nullptr) atomicAdd(stats_out, 1);
            continue;
        }

        max_e = warp_allreduce_max_f(max_e);
        const bool nz_e = (max_e > 0.0f);
        const double safe_se_d = nz_e ? static_cast<double>(max_e) : 1.0;
        double sq_ed = 0.0;
        for (int64_t c = lane; c < D64; c += 32ll) {
            const int64_t idx = row_off + c;
            const float g = load_grad_f32(g_chunk, idx, g_dtype_code);
            const float m = __fadd_rn(__fmul_rn(beta, mom_chunk[idx]), __fmul_rn(one_m_beta, g));
            const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
            const double gsd = nz_e ? __ddiv_rn(static_cast<double>(ge), safe_se_d) : 0.0;
            sq_ed = __dadd_rn(sq_ed, __dmul_rn(gsd, gsd));
        }
        const double frob_se_d = nz_e ? __dsqrt_rn(warp_allreduce_sum_d(sq_ed)) : 0.0;
        const double frob_ed = nz_e ? __dmul_rn(frob_se_d, safe_se_d) : 0.0;
        bool active_e = (eps == 0.0) ? nz_e : (nz_e && (frob_ed > eps));
        if (nz_e && (eps == 1e-12) && (static_cast<double>(max_e) < 2.0e-12) && (frob_ed >= 0.5e-12) && (frob_ed <= 2.0e-12)) {
            uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull, a3 = 0ull;
            for (int64_t c = lane; c < D64; c += 32ll) {
                const int64_t idx = row_off + c;
                const float g = load_grad_f32(g_chunk, idx, g_dtype_code);
                const float m = __fadd_rn(__fmul_rn(beta, mom_chunk[idx]), __fmul_rn(one_m_beta, g));
                const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                u256_accum_f32(a0, a1, a2, a3, ge);
            }
            u256_warp_reduce(a0, a1, a2, a3);
            active_e = u256_gt_1e12(a0, a1, a2, a3);
        }

        double cand_denom_d = frob_se_d;
        if (active_e) {
            double u_sq_d = 0.0;
            double u_max_d = 0.0;
            int u_nnz_lane = 0;
            for (int64_t c = lane; c < D64; c += 32ll) {
                const int64_t idx = row_off + c;
                const float g = load_grad_f32(g_chunk, idx, g_dtype_code);
                const float m = __fadd_rn(__fmul_rn(beta, mom_chunk[idx]), __fmul_rn(one_m_beta, g));
                const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                const double gsd = __ddiv_rn(static_cast<double>(ge), safe_se_d);
                const double ur = static_cast<double>(static_cast<float>(__ddiv_rn(gsd, frob_se_d)));
                u_sq_d = __dadd_rn(u_sq_d, __dmul_rn(ur, ur));
                u_max_d = fmax(u_max_d, fabs(ur));
                if (ur != 0.0) u_nnz_lane += 1;
            }
            const double u_norm_d = __dsqrt_rn(warp_allreduce_sum_d(u_sq_d));
            const double u_max_all = warp_allreduce_max_d(u_max_d);
            const int u_nnz_tot = warp_allreduce_sum_i(u_nnz_lane);
            const double u_ub_d = (u_nnz_tot <= 1) ? u_max_all : __dmul_rn(u_norm_d, 1.0 + vec_eps_d);
            if (u_ub_d > 1.0) {
                cand_denom_d = __dmul_rn(frob_se_d, __dmul_rn(u_ub_d, vec_shrink_d));
            }
        }
        double h_eff_d = rms_trust_dev_d(frob_ed, frob_floor);

        bool use_fb = false;
        bool guard_aborted = false;
        double safe_sg_d = 1.0;
        double frob_sg_d = 1.0;
        double fb_denom_d = 1.0;
        bool nz_g = false;
        if (guard_gamma > 0.0 || frob_floor > 0.0) {
            max_g = warp_allreduce_max_f(max_g);
            nz_g = (max_g > 0.0f);
            safe_sg_d = nz_g ? static_cast<double>(max_g) : 1.0;
            double sq_gd = 0.0;
            int g_nnz_lane = 0;
            for (int64_t c = lane; c < D64; c += 32ll) {
                const float g = load_grad_f32(g_chunk, row_off + c, g_dtype_code);
                const double gsd = nz_g ? __ddiv_rn(static_cast<double>(g), safe_sg_d) : 0.0;
                if (g != 0.0f) g_nnz_lane += 1;
                sq_gd = __dadd_rn(sq_gd, __dmul_rn(gsd, gsd));
            }
            const int g_nnz_tot = warp_allreduce_sum_i(g_nnz_lane);
            frob_sg_d = nz_g ? __dsqrt_rn(warp_allreduce_sum_d(sq_gd)) : 0.0;
            const double frob_gd = nz_g ? __dmul_rn(frob_sg_d, safe_sg_d) : 0.0;
            const double h_g_d = rms_trust_dev_d(frob_gd, frob_floor);
            h_eff_d = fmax(0.0, fmin(h_eff_d, h_g_d));

            if (guard_gamma > 0.0) {
                const double frob_sg_ub = (g_nnz_tot <= 1)
                    ? (nz_g ? 1.0 : 0.0)
                    : __dmul_rn(frob_sg_d, 1.0 + (d_elem_d + 16.0) * U64);
                const double frob_gd_ub = (g_nnz_tot <= 1)
                    ? (nz_g ? safe_sg_d : 0.0)
                    : __dmul_rn(__dmul_rn(frob_sg_ub, safe_sg_d), 1.0 + 4.0 * U64);
                const double h_g_ub = (frob_floor > 0.0)
                    ? fmin(1.0, fmax(0.0, __dmul_rn(__ddiv_rn(frob_gd_ub, frob_floor), 1.0 + 4.0 * U64)))
                    : 1.0;
                const double eff_step_g_ub = __dadd_rn(__dmul_rn(__dmul_rn(h_g_ub, r_star), 1.0 + 8.0 * U64), 4.0 * SUB64);
                const double lhs_ub = (r_star > 0.0)
                    ? __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, eff_step_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64)
                    : __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, h_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64);

                const float eff_step_cand_f = static_cast<float>(fmin(__dmul_rn(h_eff_d, r_star), F32_MAX_D));
                double ip_part = 0.0;
                double abs_part = 0.0;
                for (int64_t c = lane; c < D64; c += 32ll) {
                    const int64_t idx = row_off + c;
                    const float g = load_grad_f32(g_chunk, idx, g_dtype_code);
                    const float m = __fadd_rn(__fmul_rn(beta, mom_chunk[idx]), __fmul_rn(one_m_beta, g));
                    const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                    const double gsd = nz_g ? __ddiv_rn(static_cast<double>(g), safe_sg_d) : 0.0;
                    const float u_cf = active_e
                        ? static_cast<float>(__ddiv_rn(__ddiv_rn(static_cast<double>(ge), safe_se_d), cand_denom_d))
                        : 0.0f;
                    const double term = (r_star > 0.0)
                        ? static_cast<double>(__fmul_rn(eff_step_cand_f, u_cf))
                        : static_cast<double>(u_cf);
                    const double pr = __dmul_rn(gsd, term);
                    ip_part = __dadd_rn(ip_part, pr);
                    abs_part = __dadd_rn(abs_part, fabs(pr));
                }
                const double ip_d = warp_allreduce_sum_d(ip_part);
                const double abs_d = warp_allreduce_sum_d(abs_part);
                const double ip_lb = __dsub_rn(__dsub_rn(ip_d, __dmul_rn((d_elem_d + 16.0) * U64, abs_d)), 4.0 * (d_elem_d + 2.0) * SUB64);
                double rhs_lb = ip_lb;
                if (r_star <= 0.0) {
                    const double h_fd = static_cast<double>(static_cast<float>(h_eff_d));
                    const double hip = __dmul_rn(h_fd, ip_lb);
                    rhs_lb = __dsub_rn(__dsub_rn(hip, __dmul_rn(4.0 * U64, fabs(hip))), 4.0 * SUB64);
                }
                const bool ok = (!nz_g) || ((h_eff_d >= 0.0) && isfin_d(rhs_lb) && isfin_d(lhs_ub) && (rhs_lb >= lhs_ub));
                if (!ok) {
                    use_fb = true;
                    h_eff_d = h_g_d;
                    if (lane == 0 && stats_out != nullptr) atomicAdd(stats_out + 1, 1);
                    fb_denom_d = frob_sg_d;
                    if (nz_g) {
                        double fb_sq_d = 0.0;
                        double fb_max_d = 0.0;
                        int fb_nnz_lane = 0;
                        for (int64_t c = lane; c < D64; c += 32ll) {
                            const float g = load_grad_f32(g_chunk, row_off + c, g_dtype_code);
                            const double gsd = __ddiv_rn(static_cast<double>(g), safe_sg_d);
                            const double fr = static_cast<double>(static_cast<float>(__ddiv_rn(gsd, frob_sg_d)));
                            fb_sq_d = __dadd_rn(fb_sq_d, __dmul_rn(fr, fr));
                            fb_max_d = fmax(fb_max_d, fabs(fr));
                            if (fr != 0.0) fb_nnz_lane += 1;
                        }
                        const double fb_norm_d = __dsqrt_rn(warp_allreduce_sum_d(fb_sq_d));
                        const double fb_max_all = warp_allreduce_max_d(fb_max_d);
                        const int fb_nnz_tot = warp_allreduce_sum_i(fb_nnz_lane);
                        const double fb_ub_d = (fb_nnz_tot <= 1) ? fb_max_all : __dmul_rn(fb_norm_d, 1.0 + vec_eps_d);
                        if (fb_ub_d > 1.0) {
                            fb_denom_d = __dmul_rn(frob_sg_d, __dmul_rn(fb_ub_d, vec_shrink_d));
                        }
                        const float eff_step_fb_f = static_cast<float>(fmin(__dmul_rn(h_g_d, r_star), F32_MAX_D));
                        double ip_fb_part = 0.0;
                        double abs_fb_part = 0.0;
                        for (int64_t c = lane; c < D64; c += 32ll) {
                            const float g = load_grad_f32(g_chunk, row_off + c, g_dtype_code);
                            const double gsd = __ddiv_rn(static_cast<double>(g), safe_sg_d);
                            const float u_fb = static_cast<float>(__ddiv_rn(gsd, fb_denom_d));
                            const double term = (r_star > 0.0)
                                ? static_cast<double>(__fmul_rn(eff_step_fb_f, u_fb))
                                : static_cast<double>(u_fb);
                            const double pr = __dmul_rn(gsd, term);
                            ip_fb_part = __dadd_rn(ip_fb_part, pr);
                            abs_fb_part = __dadd_rn(abs_fb_part, fabs(pr));
                        }
                        const double ip_fb_d = warp_allreduce_sum_d(ip_fb_part);
                        const double abs_fb_d = warp_allreduce_sum_d(abs_fb_part);
                        const double ip_fb_lb = __dsub_rn(__dsub_rn(ip_fb_d, __dmul_rn((d_elem_d + 16.0) * U64, abs_fb_d)), 4.0 * (d_elem_d + 2.0) * SUB64);
                        double rhs_fb_lb = ip_fb_lb;
                        if (r_star <= 0.0) {
                            const double hg_fd = static_cast<double>(static_cast<float>(h_g_d));
                            const double hip_fb = __dmul_rn(hg_fd, ip_fb_lb);
                            rhs_fb_lb = __dsub_rn(__dsub_rn(hip_fb, __dmul_rn(4.0 * U64, fabs(hip_fb))), 4.0 * SUB64);
                        }
                        const bool fb_ok = (h_g_d >= 0.0) && isfin_d(rhs_fb_lb) && isfin_d(lhs_ub) && (rhs_fb_lb >= lhs_ub);
                        if (!fb_ok) {
                            if (lane == 0 && stats_out != nullptr) atomicAdd(stats_out, 1);
                            guard_aborted = true;
                        }
                    }
                }
            }
        }
        if (guard_aborted) continue;

        const float eff_step = static_cast<float>(fmin(__dmul_rn(h_eff_d, r_star), F32_MAX_D));
        bool fin_out = true;
        for (int64_t c = lane; c < D64; c += 32ll) {
            const int64_t idx = row_off + c;
            const float g = load_grad_f32(g_chunk, idx, g_dtype_code);
            const float m = __fadd_rn(__fmul_rn(beta, mom_chunk[idx]), __fmul_rn(one_m_beta, g));
            const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
            float pv = load_elem_typed_f32(p_chunk, idx, p_is_fp16);
            if (apply_wd != 0) pv = __fmul_rn(pv, wd_mul);
            float u = 0.0f;
            if (use_fb) {
                if (nz_g) u = static_cast<float>(__ddiv_rn(__ddiv_rn(static_cast<double>(g), safe_sg_d), fb_denom_d));
            } else if (active_e) {
                u = static_cast<float>(__ddiv_rn(__ddiv_rn(static_cast<double>(ge), safe_se_d), cand_denom_d));
            }
            pv = __fadd_rn(pv, -__fmul_rn(eff_step, u));
            if ((has_box != 0) && (pv == pv)) pv = fminf(box_hi, fmaxf(box_lo, pv));
            // Enforce strict |p_new| <= 65504 BEFORE FP16 RNE rounding (closes B6a 65504 < |p| < 65520!)
            if ((!isfin_f(pv)) || ((p_is_fp16 != 0) && (fabsf(pv) > 65504.0f))) {
                fin_out = false;
            } else {
                unsigned short hb = 0u;
                const float pr = round_to_p_dtype(pv, p_is_fp16, hb);
                if (!isfin_f(pr)) {
                    fin_out = false;
                }
            }
        }
        if (__all_sync(0xffffffffu, fin_out ? 1 : 0) == 0) {
            if (lane == 0 && stats_out != nullptr) atomicAdd(stats_out, 1);
            continue;
        }
        if (commit != 0) {
            for (int64_t c = lane; c < D64; c += 32ll) {
                const int64_t idx = row_off + c;
                const float g = load_grad_f32(g_chunk, idx, g_dtype_code);
                const float m = __fadd_rn(__fmul_rn(beta, mom_chunk[idx]), __fmul_rn(one_m_beta, g));
                const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                float pv = load_elem_typed_f32(p_chunk, idx, p_is_fp16);
                if (apply_wd != 0) pv = __fmul_rn(pv, wd_mul);
                float u = 0.0f;
                if (use_fb) {
                    if (nz_g) u = static_cast<float>(__ddiv_rn(__ddiv_rn(static_cast<double>(g), safe_sg_d), fb_denom_d));
                } else if (active_e) {
                    u = static_cast<float>(__ddiv_rn(__ddiv_rn(static_cast<double>(ge), safe_se_d), cand_denom_d));
                }
                pv = __fadd_rn(pv, -__fmul_rn(eff_step, u));
                if ((has_box != 0) && (pv == pv)) pv = fminf(box_hi, fmaxf(box_lo, pv));
                unsigned short hb = 0u;
                const float pr = round_to_p_dtype(pv, p_is_fp16, hb);
                store_p_elem(p_chunk, idx, pr, hb, p_is_fp16);
                mom_chunk[idx] = m;
            }
        }
    }
}

// ============================================================================
// SECTION 1B: Chord v7.3 Register-Resident sm_89 / sm_75 Megakernels (23 Kernels)
// ============================================================================

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    const uint32_t exp_m = u & 0x7f800000u;
    const uint32_t rounded = u + 0x7fffu + ((u >> 16) & 1u);
    const uint32_t nan_or_inf = ((u & 0x007fffffu) != 0u) ? (u | 0x00400000u) : u;
    return static_cast<uint16_t>(((exp_m == 0x7f800000u) ? nan_or_inf : rounded) >> 16);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float v73_load_f32(const void* ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 2) return bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    if (dtype_code == 1) return f16_bits_to_f32(reinterpret_cast<const unsigned short*>(ptr)[idx]);
    return reinterpret_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ void v73_store_f32(void* ptr, int64_t idx, float v, int dtype_code) {
    if (dtype_code == 2) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_bits(v);
    } else if (dtype_code == 1) {
        reinterpret_cast<unsigned short*>(ptr)[idx] = f32_to_f16_bits(v);
    } else {
        reinterpret_cast<float*>(ptr)[idx] = v;
    }
}

__device__ __forceinline__ void v73_unpack_bf16x2(uint32_t packed, float& lo, float& hi) {
    lo = __uint_as_float((packed & 0xffffu) << 16);
    hi = __uint_as_float(packed & 0xffff0000u);
}

__device__ __forceinline__ uint32_t v73_pack_bf16x2(float lo, float hi) {
    return static_cast<uint32_t>(f32_to_bf16_bits(lo)) | (static_cast<uint32_t>(f32_to_bf16_bits(hi)) << 16);
}

__device__ __forceinline__ bool v73_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15ull) == 0ull;
}

__device__ __forceinline__ float v73_sigmoid_f(float u) {
    return 1.0f / (1.0f + __expf(-u));
}

__device__ __forceinline__ float v73_softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ double v73_pow2_d(int e) {
    if (e < -1022) return 0.0;
    const uint64_t bits = static_cast<uint64_t>(e + 1023) << 52;
    return __longlong_as_double(static_cast<long long>(bits));
}

__device__ __forceinline__ void v73_exp_sq_update(int& max_e, double& q, float ax) {
    if (ax > 0.0f && isfin_f(ax)) {
        const uint32_t u = __float_as_uint(ax);
        int ea = static_cast<int>((u >> 23) & 0xffu) - 127;
        if (ea == -127) ea = -126;
        if (ea > max_e) {
            const int diff = ea - max_e;
            q = (max_e <= -200 || diff > 500) ? 0.0 : (q * v73_pow2_d(-2 * diff));
            max_e = ea;
        }
        if (max_e - ea < 30) {
            const double xs = static_cast<double>(ax) * v73_pow2_d(-max_e);
            q += xs * xs;
        }
    }
}

__device__ __forceinline__ void v73_warp_exp_sq_reduce(int& max_e, double& q) {
    int m = max_e;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int m2 = __shfl_xor_sync(0xffffffffu, m, off);
        if (m2 > m) m = m2;
    }
    double q_sc = (max_e > -200 && m - max_e <= 500) ? (q * v73_pow2_d(2 * (max_e - m))) : 0.0;
    q = warp_allreduce_sum_d(q_sc);
    max_e = m;
}

// ============================================================================
// PILLAR 2A: Fused Register-Resident SwiGLU Activation (<= 32 regs, 100% sm_89)
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 4)
chord_v73_swiglu_act_fwd_bf16(
    const void* __restrict__ gate,
    const void* __restrict__ up,
    void* __restrict__ out,
    uint32_t N_vec8
) {
    // 128-bit vectorized BF16 (8xBF16/thread): <= 32 regs, 0 spills, 100% sm_89 & sm_75 occupancy!
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < N_vec8) {
        auto pair2 = [](uint32_t a, uint32_t b) -> uint32_t {
            const float g0 = __uint_as_float((a & 0xffffu) << 16);
            const float u0 = __uint_as_float((b & 0xffffu) << 16);
            const uint32_t r0 = f32_to_bf16_bits((g0 / (1.0f + __expf(-g0))) * u0);
            const float g1 = __uint_as_float(a & 0xffff0000u);
            const float u1 = __uint_as_float(b & 0xffff0000u);
            const uint32_t r1 = f32_to_bf16_bits((g1 / (1.0f + __expf(-g1))) * u1);
            return r0 | (r1 << 16);
        };
        uint4 gv = reinterpret_cast<const uint4*>(gate)[i];
        const uint4 uv = reinterpret_cast<const uint4*>(up)[i];
        gv.x = pair2(gv.x, uv.x);
        gv.y = pair2(gv.y, uv.y);
        gv.z = pair2(gv.z, uv.z);
        gv.w = pair2(gv.w, uv.w);
        reinterpret_cast<uint4*>(out)[i] = gv;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
chord_v73_swiglu_act_fwd_generic(
    const void* __restrict__ gate,
    const void* __restrict__ up,
    void* __restrict__ out,
    int64_t N,
    int dtype_code
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256ll + threadIdx.x;
    if (i < N) {
        const float g = v73_load_f32(gate, i, dtype_code);
        const float u = v73_load_f32(up, i, dtype_code);
        v73_store_f32(out, i, (g / (1.0f + __expf(-g))) * u, dtype_code);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
chord_v73_swiglu_act_bwd_bf16(
    const void* __restrict__ dy,
    const void* __restrict__ gate,
    const void* __restrict__ up,
    void* __restrict__ d_gate,
    void* __restrict__ d_up,
    uint32_t N_vec4
) {
    // 64-bit vectorized BF16 (4xBF16/thread = 256B coalesced/warp): <= 32 regs, 0 spills, 100% occ!
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < N_vec4) {
        auto pair2 = [](uint32_t y, uint32_t a, uint32_t b, uint32_t& da, uint32_t& db) {
            const float y0 = __uint_as_float((y & 0xffffu) << 16);
            const float g0 = __uint_as_float((a & 0xffffu) << 16);
            const float u0 = __uint_as_float((b & 0xffffu) << 16);
            const float s0 = 1.0f / (1.0f + __expf(-g0));
            const float ys0 = y0 * s0;
            const uint32_t du0 = f32_to_bf16_bits(ys0 * g0);
            const uint32_t dg0 = f32_to_bf16_bits((ys0 * u0) * (1.0f + g0 * (1.0f - s0)));
            const float y1 = __uint_as_float(y & 0xffff0000u);
            const float g1 = __uint_as_float(a & 0xffff0000u);
            const float u1 = __uint_as_float(b & 0xffff0000u);
            const float s1 = 1.0f / (1.0f + __expf(-g1));
            const float ys1 = y1 * s1;
            const uint32_t du1 = f32_to_bf16_bits(ys1 * g1);
            const uint32_t dg1 = f32_to_bf16_bits((ys1 * u1) * (1.0f + g1 * (1.0f - s1)));
            da = dg0 | (dg1 << 16);
            db = du0 | (du1 << 16);
        };
        const uint2 yv = reinterpret_cast<const uint2*>(dy)[i];
        uint2 gv = reinterpret_cast<const uint2*>(gate)[i];
        uint2 uv = reinterpret_cast<const uint2*>(up)[i];
        pair2(yv.x, gv.x, uv.x, gv.x, uv.x);
        pair2(yv.y, gv.y, uv.y, gv.y, uv.y);
        reinterpret_cast<uint2*>(d_gate)[i] = gv;
        reinterpret_cast<uint2*>(d_up)[i] = uv;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
chord_v73_swiglu_act_bwd_generic(
    const void* __restrict__ dy,
    const void* __restrict__ gate,
    const void* __restrict__ up,
    void* __restrict__ d_gate,
    void* __restrict__ d_up,
    int64_t N,
    int dtype_code
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256ll + threadIdx.x;
    if (i < N) {
        const float yv = v73_load_f32(dy, i, dtype_code);
        const float g = v73_load_f32(gate, i, dtype_code);
        const float u = v73_load_f32(up, i, dtype_code);
        const float s = 1.0f / (1.0f + __expf(-g));
        const float ys = yv * s;
        v73_store_f32(d_up, i, ys * g, dtype_code);
        v73_store_f32(d_gate, i, (ys * u) * (1.0f + g * (1.0f - s)), dtype_code);
    }
}

// ============================================================================
// PILLAR 2B: Fused Register-Resident ResidualAdd + RMSNorm (<= 40 regs, 100%)
// ============================================================================

extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73_res_rmsnorm_fwd_bf16(
    const void* __restrict__ x,
    const void* __restrict__ residual,   // optional
    const void* __restrict__ weight,     // optional
    void* __restrict__ h_out,            // optional
    void* __restrict__ y_out,
    float* __restrict__ inv_scale_out,
    float* __restrict__ rstd_s_out,
    int64_t N_rows,
    int D,
    float eps,
    int unit_offset,
    int dtype_code,
    int w_dtype_code
) {
    // 4 KB SMEM holds exact post-residual row for D <= 1024 (1 HBM read pass, <= 40 regs!)
    __shared__ float sm_h[1024];
    __shared__ float sm_red[4];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t d64 = static_cast<int64_t>(D);
    const float inv_d = 1.0f / static_cast<float>(D);
    const bool use_sm = (D <= 1024);
    const bool vec_bf16 = use_sm && (dtype_code == 2) && ((D & 7) == 0)
        && v73_aligned16(x) && v73_aligned16(y_out)
        && (residual == nullptr || v73_aligned16(residual))
        && (h_out == nullptr || v73_aligned16(h_out));

    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < N_rows; row += static_cast<int64_t>(gridDim.x)) {
        const int64_t base = row * d64;
        float rmax = 0.0f;
        if (vec_bf16) {
            const int c8 = tid << 3;
            if (c8 < D) {
                uint4 xv = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(x) + base)[tid];
                uint4 rv = {0u, 0u, 0u, 0u};
                if (residual != nullptr) {
                    rv = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(residual) + base)[tid];
                }
                auto proc2 = [&](uint32_t& xp, uint32_t rp, int off) {
                    float a0, a1, b0, b1;
                    v73_unpack_bf16x2(xp, a0, a1);
                    if (residual != nullptr) { v73_unpack_bf16x2(rp, b0, b1); a0 += b0; a1 += b1; }
                    if (h_out != nullptr) { xp = v73_pack_bf16x2(a0, a1); v73_unpack_bf16x2(xp, a0, a1); }
                    sm_h[c8 + off] = a0;
                    sm_h[c8 + off + 1] = a1;
                    rmax = fmaxf(rmax, fmaxf(fabsf(a0), fabsf(a1)));
                };
                proc2(xv.x, rv.x, 0);
                proc2(xv.y, rv.y, 2);
                proc2(xv.z, rv.z, 4);
                proc2(xv.w, rv.w, 6);
                if (h_out != nullptr) {
                    reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(h_out) + base)[tid] = xv;
                }
            }
        } else {
            for (int64_t c = tid; c < d64; c += 128ll) {
                float h = v73_load_f32(x, base + c, dtype_code);
                if (residual != nullptr) h += v73_load_f32(residual, base + c, dtype_code);
                if (h_out != nullptr) {
                    v73_store_f32(h_out, base + c, h, dtype_code);
                    if (dtype_code == 2) h = bf16_bits_to_f32(f32_to_bf16_bits(h));
                    else if (dtype_code == 1) h = f16_bits_to_f32(f32_to_f16_bits(h));
                }
                if (use_sm) sm_h[c] = h;
                rmax = fmaxf(rmax, fabsf(h));
            }
        }
        rmax = warp_allreduce_max_f(rmax);
        if (lane == 0) sm_red[wid] = rmax;
        __syncthreads();
        float bmax = warp_allreduce_max_f((lane < 4) ? sm_red[lane] : 0.0f);
        const float inv_s = (isfin_f(bmax) && bmax > 1.0f) ? (1.0f / bmax) : 1.0f;
        __syncthreads();

        float sq = 0.0f;
        for (int c = tid; c < D; c += 128) {
            float h = use_sm ? sm_h[c] : (
                (h_out != nullptr) ? v73_load_f32(h_out, base + c, dtype_code)
                : (v73_load_f32(x, base + c, dtype_code) + (residual != nullptr ? v73_load_f32(residual, base + c, dtype_code) : 0.0f))
            );
            const float hs = h * inv_s;
            sq += hs * hs;
        }
        sq = warp_allreduce_sum_f(sq);
        if (lane == 0) sm_red[wid] = sq;
        __syncthreads();
        const float bsq = warp_allreduce_sum_f((lane < 4) ? sm_red[lane] : 0.0f);
        const float rstd_s = rsqrtf(bsq * inv_d + eps * inv_s * inv_s);
        if (tid == 0) {
            if (inv_scale_out != nullptr) inv_scale_out[row] = inv_s;
            if (rstd_s_out != nullptr) rstd_s_out[row] = rstd_s;
        }
        const float coeff = inv_s * rstd_s;
        if (vec_bf16) {
            const int c8 = tid << 3;
            if (c8 < D) {
                auto pack2 = [&](int off) -> uint32_t {
                    float y0 = sm_h[c8 + off] * coeff;
                    float y1 = sm_h[c8 + off + 1] * coeff;
                    if (weight != nullptr) {
                        const float w0 = v73_load_f32(weight, c8 + off, w_dtype_code);
                        const float w1 = v73_load_f32(weight, c8 + off + 1, w_dtype_code);
                        y0 *= (unit_offset != 0) ? (1.0f + w0) : w0;
                        y1 *= (unit_offset != 0) ? (1.0f + w1) : w1;
                    }
                    return v73_pack_bf16x2(y0, y1);
                };
                uint4 yo;
                yo.x = pack2(0);
                yo.y = pack2(2);
                yo.z = pack2(4);
                yo.w = pack2(6);
                reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(y_out) + base)[tid] = yo;
            }
        } else {
            for (int c = tid; c < D; c += 128) {
                float h = use_sm ? sm_h[c] : (
                    (h_out != nullptr) ? v73_load_f32(h_out, base + c, dtype_code)
                    : (v73_load_f32(x, base + c, dtype_code) + (residual != nullptr ? v73_load_f32(residual, base + c, dtype_code) : 0.0f))
                );
                float yv = h * coeff;
                if (weight != nullptr) {
                    const float wv = v73_load_f32(weight, c, w_dtype_code);
                    yv *= (unit_offset != 0) ? (1.0f + wv) : wv;
                }
                v73_store_f32(y_out, base + c, yv, dtype_code);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73_res_rmsnorm_bwd_bf16(
    const void* __restrict__ dy,
    const void* __restrict__ h_in,
    const void* __restrict__ weight,       // optional
    const void* __restrict__ d_h_next,     // optional
    const float* __restrict__ inv_scale,
    const float* __restrict__ rstd_s_in,
    void* __restrict__ dx_out,
    float* __restrict__ dw_out,            // optional [D] FP32 zero-init
    int64_t N_rows,
    int D,
    int unit_offset,
    int dtype_code,
    int w_dtype_code
) {
    __shared__ float sm_red[4];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t d64 = static_cast<int64_t>(D);
    const float inv_d = 1.0f / static_cast<float>(D);

    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < N_rows; row += static_cast<int64_t>(gridDim.x)) {
        const int64_t base = row * d64;
        const float coeff = inv_scale[row] * rstd_s_in[row];

        float dot_p = 0.0f;
        for (int c = tid; c < D; c += 128) {
            const float dyv = v73_load_f32(dy, base + c, dtype_code);
            const float xn = v73_load_f32(h_in, base + c, dtype_code) * coeff;
            float g = 1.0f;
            if (weight != nullptr) {
                const float wv = v73_load_f32(weight, c, w_dtype_code);
                g = (unit_offset != 0) ? (1.0f + wv) : wv;
            }
            dot_p += (dyv * g) * xn;
            if (dw_out != nullptr) atomicAdd(dw_out + c, dyv * xn);
        }
        dot_p = warp_allreduce_sum_f(dot_p);
        if (lane == 0) sm_red[wid] = dot_p;
        __syncthreads();
        const float mean_dot = warp_allreduce_sum_f((lane < 4) ? sm_red[lane] : 0.0f) * inv_d;

        for (int c = tid; c < D; c += 128) {
            const float dyv = v73_load_f32(dy, base + c, dtype_code);
            const float xn = v73_load_f32(h_in, base + c, dtype_code) * coeff;
            float g = 1.0f;
            if (weight != nullptr) {
                const float wv = v73_load_f32(weight, c, w_dtype_code);
                g = (unit_offset != 0) ? (1.0f + wv) : wv;
            }
            float dx = coeff * (dyv * g - xn * mean_dot);
            if (d_h_next != nullptr) dx += v73_load_f32(d_h_next, base + c, dtype_code);
            v73_store_f32(dx_out, base + c, dx, dtype_code);
        }
        __syncthreads();
    }
}

// ============================================================================
// PILLAR 2C: Fused Register-Resident Q/K RMSNorm + Partial RoPE (<= 48 regs)
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 4)
chord_v73_qk_norm_partial_rope_fwd_bf16(
    const void* __restrict__ x,          // [B, T, H, D]
    const void* __restrict__ weight,     // optional [D]
    const int64_t* __restrict__ pos_in,  // optional [B, T]
    void* __restrict__ y_out,            // [B, T, H, D]
    float* __restrict__ inv_scale_out,   // [B * T * H]
    float* __restrict__ rstd_s_out,      // [B * T * H]
    int B, int T, int H, int D, int rotary_dim,
    float eps, float freq_step, int unit_offset, int dtype_code, int w_dtype_code
) {
    // grid.x over rows (8 warps/block), freq_step = -log(rope_theta) * 2.0f / rotary_dim
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_rows = static_cast<int64_t>(B) * static_cast<int64_t>(T) * static_cast<int64_t>(H);

    for (int64_t row = static_cast<int64_t>(blockIdx.x) * 8ll + wid;
         row < total_rows;
         row += static_cast<int64_t>(gridDim.x) * 8ll) {
        const int64_t bt = row / H;
        const float pos_f = (pos_in != nullptr) ? static_cast<float>(pos_in[bt]) : static_cast<float>(bt % T);
        const int64_t d64 = static_cast<int64_t>(D);
        const int64_t base = row * d64;

        float rmax = 0.0f;
        for (int64_t c = lane; c < d64; c += 32ll) {
            rmax = fmaxf(rmax, fabsf(v73_load_f32(x, base + c, dtype_code)));
        }
        rmax = warp_allreduce_max_f(rmax);
        const float inv_s = (isfin_f(rmax) && rmax > 1.0f) ? (1.0f / rmax) : 1.0f;

        float sq = 0.0f;
        for (int64_t c = lane; c < d64; c += 32ll) {
            const float xs = v73_load_f32(x, base + c, dtype_code) * inv_s;
            sq += xs * xs;
        }
        const float rstd_s = rsqrtf(warp_allreduce_sum_f(sq) / static_cast<float>(D) + eps * inv_s * inv_s);
        if (lane == 0) {
            if (inv_scale_out != nullptr) inv_scale_out[row] = inv_s;
            if (rstd_s_out != nullptr) rstd_s_out[row] = rstd_s;
        }
        const float coeff = inv_s * rstd_s;
        const uint32_t d_u = static_cast<uint32_t>(D);
        const uint32_t rot_u = static_cast<uint32_t>(rotary_dim);
        const uint32_t half_u = rot_u >> 1u;
        const uint32_t lane_u = static_cast<uint32_t>(lane);

        for (uint32_t c = lane_u; c < half_u; c += 32u) {
            const int64_t c1 = static_cast<int64_t>(c);
            const int64_t c2 = static_cast<int64_t>(c + half_u);
            float x1 = v73_load_f32(x, base + c1, dtype_code) * coeff;
            float x2 = v73_load_f32(x, base + c2, dtype_code) * coeff;
            if (weight != nullptr) {
                const float w1 = v73_load_f32(weight, c1, w_dtype_code);
                const float w2 = v73_load_f32(weight, c2, w_dtype_code);
                x1 *= (unit_offset != 0) ? (1.0f + w1) : w1;
                x2 *= (unit_offset != 0) ? (1.0f + w2) : w2;
            }
            float sa, ca;
            __sincosf(pos_f * expf(static_cast<float>(c) * freq_step), &sa, &ca);
            v73_store_f32(y_out, base + c1, x1 * ca - x2 * sa, dtype_code);
            v73_store_f32(y_out, base + c2, x2 * ca + x1 * sa, dtype_code);
        }
        for (uint32_t c = rot_u + lane_u; c < d_u; c += 32u) {
            const int64_t c64 = static_cast<int64_t>(c);
            float xp = v73_load_f32(x, base + c64, dtype_code) * coeff;
            if (weight != nullptr) {
                const float wp = v73_load_f32(weight, c64, w_dtype_code);
                xp *= (unit_offset != 0) ? (1.0f + wp) : wp;
            }
            v73_store_f32(y_out, base + c64, xp, dtype_code);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
chord_v73_qk_norm_partial_rope_bwd_bf16(
    const void* __restrict__ dy,         // [B, T, H, D]
    const void* __restrict__ x,          // [B, T, H, D]
    const void* __restrict__ weight,     // optional [D]
    const int64_t* __restrict__ pos_in,  // optional [B, T]
    const float* __restrict__ inv_scale, // [B * T * H]
    const float* __restrict__ rstd_s_in, // [B * T * H]
    void* __restrict__ dx_out,           // [B, T, H, D]
    float* __restrict__ dw_out,          // optional [D] FP32 zero-init
    int B, int T, int H, int D, int rotary_dim,
    float freq_step, int unit_offset, int dtype_code, int w_dtype_code
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_rows = static_cast<int64_t>(B) * static_cast<int64_t>(T) * static_cast<int64_t>(H);
    const uint32_t d_u = static_cast<uint32_t>(D);
    const uint32_t rot_u = static_cast<uint32_t>(rotary_dim);
    const uint32_t half_u = rot_u >> 1u;
    const uint32_t lane_u = static_cast<uint32_t>(lane);

    for (int64_t row = static_cast<int64_t>(blockIdx.x) * 8ll + wid;
         row < total_rows;
         row += static_cast<int64_t>(gridDim.x) * 8ll) {
        const int64_t bt = row / H;
        const float pos_f = (pos_in != nullptr) ? static_cast<float>(pos_in[bt]) : static_cast<float>(bt % T);
        const int64_t base = row * static_cast<int64_t>(D);
        const float coeff = inv_scale[row] * rstd_s_in[row];

        float dot_p = 0.0f;
        for (uint32_t c = lane_u; c < half_u; c += 32u) {
            const int64_t c1 = static_cast<int64_t>(c);
            const int64_t c2 = static_cast<int64_t>(c + half_u);
            const float dy1 = v73_load_f32(dy, base + c1, dtype_code);
            const float dy2 = v73_load_f32(dy, base + c2, dtype_code);
            float sa, ca;
            __sincosf(pos_f * expf(static_cast<float>(c) * freq_step), &sa, &ca);
            const float dr1 = dy1 * ca + dy2 * sa;
            const float dr2 = dy2 * ca - dy1 * sa;
            const float xn1 = v73_load_f32(x, base + c1, dtype_code) * coeff;
            const float xn2 = v73_load_f32(x, base + c2, dtype_code) * coeff;
            float g1 = 1.0f, g2 = 1.0f;
            if (weight != nullptr) {
                const float w1 = v73_load_f32(weight, c1, w_dtype_code);
                const float w2 = v73_load_f32(weight, c2, w_dtype_code);
                g1 = (unit_offset != 0) ? (1.0f + w1) : w1;
                g2 = (unit_offset != 0) ? (1.0f + w2) : w2;
            }
            dot_p += (dr1 * g1) * xn1 + (dr2 * g2) * xn2;
            if (dw_out != nullptr) {
                atomicAdd(dw_out + c1, dr1 * xn1);
                atomicAdd(dw_out + c2, dr2 * xn2);
            }
        }
        for (uint32_t c = rot_u + lane_u; c < d_u; c += 32u) {
            const int64_t c64 = static_cast<int64_t>(c);
            const float dyp = v73_load_f32(dy, base + c64, dtype_code);
            const float xnp = v73_load_f32(x, base + c64, dtype_code) * coeff;
            float gp = 1.0f;
            if (weight != nullptr) {
                const float wp = v73_load_f32(weight, c64, w_dtype_code);
                gp = (unit_offset != 0) ? (1.0f + wp) : wp;
            }
            dot_p += (dyp * gp) * xnp;
            if (dw_out != nullptr) atomicAdd(dw_out + c64, dyp * xnp);
        }
        const float mean_dot = warp_allreduce_sum_f(dot_p) / static_cast<float>(D);

        for (uint32_t c = lane_u; c < half_u; c += 32u) {
            const int64_t c1 = static_cast<int64_t>(c);
            const int64_t c2 = static_cast<int64_t>(c + half_u);
            const float dy1 = v73_load_f32(dy, base + c1, dtype_code);
            const float dy2 = v73_load_f32(dy, base + c2, dtype_code);
            float sa, ca;
            __sincosf(pos_f * expf(static_cast<float>(c) * freq_step), &sa, &ca);
            const float dr1 = dy1 * ca + dy2 * sa;
            const float dr2 = dy2 * ca - dy1 * sa;
            const float xn1 = v73_load_f32(x, base + c1, dtype_code) * coeff;
            const float xn2 = v73_load_f32(x, base + c2, dtype_code) * coeff;
            float g1 = 1.0f, g2 = 1.0f;
            if (weight != nullptr) {
                const float w1 = v73_load_f32(weight, c1, w_dtype_code);
                const float w2 = v73_load_f32(weight, c2, w_dtype_code);
                g1 = (unit_offset != 0) ? (1.0f + w1) : w1;
                g2 = (unit_offset != 0) ? (1.0f + w2) : w2;
            }
            v73_store_f32(dx_out, base + c1, coeff * (dr1 * g1 - xn1 * mean_dot), dtype_code);
            v73_store_f32(dx_out, base + c2, coeff * (dr2 * g2 - xn2 * mean_dot), dtype_code);
        }
        for (uint32_t c = rot_u + lane_u; c < d_u; c += 32u) {
            const int64_t c64 = static_cast<int64_t>(c);
            const float dyp = v73_load_f32(dy, base + c64, dtype_code);
            const float xnp = v73_load_f32(x, base + c64, dtype_code) * coeff;
            float gp = 1.0f;
            if (weight != nullptr) {
                const float wp = v73_load_f32(weight, c64, w_dtype_code);
                gp = (unit_offset != 0) ? (1.0f + wp) : wp;
            }
            v73_store_f32(dx_out, base + c64, coeff * (dyp * gp - xnp * mean_dot), dtype_code);
        }
    }
}

// ============================================================================
// PILLAR 4: Fused Register-Resident Multi-Tensor O6 Pre-NS & Post-NS (<= 48 regs)
// ============================================================================

__device__ __forceinline__ uint64_t v73_warp_sum_u64(uint64_t v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

extern "C" __global__ void __launch_bounds__(256, 4)
chord_v73_o6_pre_ns_stats_f32(
    const void* __restrict__ grad_in,    // [N_blk, D] (fp32/fp16/bf16)
    const float* __restrict__ mom_fp32,  // [N_blk, D] (fp32, read-only in Pass 1 -> B11 zero mutation on nonfinite!)
    float* __restrict__ g_eff_out,       // [N_blk, D] (fp32)
    double* __restrict__ part_buf,       // [N_blk, grid_x, 5] -> (exp_e_d, q_e, exp_g_d, q_g, max_g_d)
    int64_t* __restrict__ nnz_out,       // [N_blk] 0-init (int64 -> zero 32-bit overflow!)
    int32_t* __restrict__ fin_out,       // [N_blk] 1-init
    int N_blk, int64_t D, int g_dtype_code,
    float beta, float one_m_beta, int nesterov
) {
    // Zero-division exact power-of-2 scaled FP64 lassq + exact max_abs(g), SMEM-staged accumulators -> <= 48 regs!
    __shared__ double sm_qa[512]; // [0..255]=qe, [256..511]=qg
    __shared__ int sm_ea[512];    // [0..255]=ee, [256..511]=eg
    __shared__ double sm_q[8];
    __shared__ int sm_e[8];
    __shared__ float sm_mg[8];
    __shared__ uint64_t sm_nnz[256];

    const int blk_id = blockIdx.y;
    if (blk_id >= N_blk) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    sm_ea[tid] = -200; sm_qa[tid] = 0.0;
    sm_ea[256 + tid] = -200; sm_qa[256 + tid] = 0.0;
    sm_nnz[tid] = 0ull;
    float max_g = 0.0f;
    int fin_ok = (isfin_f(beta) && isfin_f(one_m_beta)) ? 1 : 0;

    const int64_t row_off = static_cast<int64_t>(blk_id) * D;
    const int64_t step = static_cast<int64_t>(gridDim.x) * 256ll;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256ll + tid; i < D; i += step) {
        const int64_t idx = row_off + i;
        const float g = v73_load_f32(grad_in, idx, g_dtype_code);
        const float m_old = mom_fp32[idx];
        const float m_new = __fadd_rn(__fmul_rn(beta, m_old), __fmul_rn(one_m_beta, g));
        const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, m_new), __fmul_rn(one_m_beta, g)) : m_new;
        if (g_eff_out != nullptr) g_eff_out[idx] = ge;
        if ((!isfin_f(g)) || (!isfin_f(m_old)) || (!isfin_f(m_new)) || (!isfin_f(ge))) fin_ok = 0;
        const float ag = fabsf(g);
        if ((__float_as_uint(g) & 0x7fffffffu) != 0u) sm_nnz[tid] += 1ull;
        if (isfin_f(ag)) max_g = fmaxf(max_g, ag);
        #pragma unroll 1
        for (int k = 0; k < 2; ++k) {
            const int slot = k * 256 + tid;
            int ce = sm_ea[slot];
            double cq = sm_qa[slot];
            v73_exp_sq_update(ce, cq, (k == 0) ? fabsf(ge) : ag);
            sm_ea[slot] = ce;
            sm_qa[slot] = cq;
        }
    }

    const int64_t pbase = (static_cast<int64_t>(blk_id) * static_cast<int64_t>(gridDim.x) + blockIdx.x) * 5ll;
    #pragma unroll 1
    for (int which = 0; which < 2; ++which) {
        int ce = sm_ea[which * 256 + tid];
        double cq = sm_qa[which * 256 + tid];
        v73_warp_exp_sq_reduce(ce, cq);
        if (lane == 0) { sm_e[wid] = ce; sm_q[wid] = cq; }
        __syncthreads();
        if (wid == 0) {
            int be = (lane < 8) ? sm_e[lane] : -200;
            double bq = (lane < 8) ? sm_q[lane] : 0.0;
            v73_warp_exp_sq_reduce(be, bq);
            if (lane == 0) {
                part_buf[pbase + which * 2 + 0] = static_cast<double>(be);
                part_buf[pbase + which * 2 + 1] = bq;
            }
        }
        __syncthreads();
    }

    const float w_mg = warp_allreduce_max_f(max_g);
    const uint64_t w_nnz = v73_warp_sum_u64(sm_nnz[tid]);
    const int w_fin = __all_sync(0xffffffffu, fin_ok) ? 1 : 0;
    __syncthreads();
    if (lane == 0) { sm_mg[wid] = w_mg; sm_nnz[wid] = w_nnz; sm_e[wid] = w_fin; }
    __syncthreads();
    if (wid == 0) {
        const float bmg = warp_allreduce_max_f((lane < 8) ? sm_mg[lane] : 0.0f);
        const uint64_t tot_nnz = v73_warp_sum_u64((lane < 8) ? sm_nnz[lane] : 0ull);
        const int tot_fin = __all_sync(0xffffffffu, (lane < 8) ? sm_e[lane] : 1) ? 1 : 0;
        if (lane == 0) {
            part_buf[pbase + 4] = static_cast<double>(bmg);
            if (tot_nnz > 0ull) atomicAdd(reinterpret_cast<unsigned long long*>(nnz_out + blk_id), static_cast<unsigned long long>(tot_nnz));
            if (tot_fin == 0) atomicAnd(fin_out + blk_id, 0);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
chord_v73_o6_pre_ns_fused_bf16(
    const void* __restrict__ grad_in,       // [N_blk, D] (for transactional mom commit iff fin==1)
    float* __restrict__ mom_fp32,           // [N_blk, D] (updated ONLY when commit_mom!=0 && fin_in[blk]==1!)
    const float* __restrict__ g_eff_in,     // [N_blk, D]
    const double* __restrict__ part_buf,    // [N_blk, n_parts, 5]
    const int32_t* __restrict__ fin_in,     // [N_blk]
    void* __restrict__ x0_out,              // [N_blk, D] (bf16 or fp32, zero-init)
    double* __restrict__ stats_out,         // [N_blk, 4] -> (frob_eff, frob_g, safe_sg, frob_sg)
    int N_blk, int64_t D, int n_parts, int g_dtype_code, int out_dtype_code,
    float beta, float one_m_beta, double eps, int commit_mom
) {
    __shared__ double sm_inv_norm_d;
    const int blk_id = blockIdx.y;
    if (blk_id >= N_blk) return;
    const int tid = threadIdx.x;
    const int blk_fin = fin_in[blk_id];

    if (tid < 32) {
        const int64_t pbase = static_cast<int64_t>(blk_id) * static_cast<int64_t>(n_parts) * 5ll;
        const int n_pass = (blockIdx.x == 0) ? 2 : 1;
        #pragma unroll 1
        for (int which = 0; which < n_pass; ++which) {
            int ce = -200;
            double cq = 0.0;
            float mg = 0.0f;
            for (int p = tid; p < n_parts; p += 32) {
                const int pe = static_cast<int>(part_buf[pbase + p * 5 + which * 2 + 0]);
                const double pq = part_buf[pbase + p * 5 + which * 2 + 1];
                if (pe > -200 && pq > 0.0) {
                    if (pe > ce) {
                        const int diff = pe - ce;
                        cq = (ce <= -200 || diff > 500) ? pq : (pq + cq * v73_pow2_d(-2 * diff));
                        ce = pe;
                    } else if (ce - pe <= 500) {
                        cq += pq * v73_pow2_d(2 * (pe - ce));
                    }
                }
                if (which == 1) mg = fmaxf(mg, static_cast<float>(part_buf[pbase + p * 5 + 4]));
            }
            v73_warp_exp_sq_reduce(ce, cq);
            if (which == 1) mg = warp_allreduce_max_f(mg);
            if (tid == 0) {
                const double scale_d = (ce > -200) ? v73_pow2_d(ce) : 0.0;
                const double frob_v = (ce > -200 && cq > 0.0) ? (scale_d * sqrt(cq)) : 0.0;
                if (which == 0) {
                    if (blockIdx.x == 0) stats_out[blk_id * 4 + 0] = frob_v;
                    const bool active = (blk_fin != 0) && (ce > -200) && (cq > 0.0)
                        && ((eps == 0.0) || (frob_v > eps));
                    // B12: strict inward rounding margin covering BOTH FP32/FP64 & BF16 round-to-nearest-even (+2^-7 > +2^-8)!
                    const double base_margin = 1.0 + 16.0 * 5.9604644775390625e-8
                        + static_cast<double>(D + 16ll) * 1.1102230246251565e-16;
                    const double margin = (out_dtype_code == 2) ? (base_margin * (1.0 + 0.0078125)) : base_margin;
                    const double denom = frob_v * margin;
                    sm_inv_norm_d = (active && denom > 0.0 && isfin_d(denom)) ? (1.0 / denom) : 0.0;
                } else {
                    const double safe_sg = (mg > 0.0f) ? static_cast<double>(mg) : 1.0;
                    const double frob_sg = (mg > 0.0f && ce > -200 && cq > 0.0) ? ((scale_d / safe_sg) * sqrt(cq)) : 0.0;
                    stats_out[blk_id * 4 + 1] = frob_v;
                    stats_out[blk_id * 4 + 2] = safe_sg;
                    stats_out[blk_id * 4 + 3] = frob_sg;
                }
            }
        }
    }
    __syncthreads();

    // B11: Strictly zero mutation of mom_fp32 and exact 0.0 x0_out on any nonfinite block!
    if (blk_fin == 0) return;

    const int64_t row_off = static_cast<int64_t>(blk_id) * D;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * 256ll + tid;
    const int64_t step = static_cast<int64_t>(gridDim.x) * 256ll;

    if (commit_mom != 0) {
        for (int64_t i = start; i < D; i += step) {
            const int64_t idx = row_off + i;
            mom_fp32[idx] = __fadd_rn(__fmul_rn(beta, mom_fp32[idx]), __fmul_rn(one_m_beta, v73_load_f32(grad_in, idx, g_dtype_code)));
        }
    }

    const double inv_n_d = sm_inv_norm_d;
    if (inv_n_d == 0.0 || (!isfin_d(inv_n_d))) return;
    // Clamp FP32 reciprocal strictly downward by 1 ULP so rounded inv_n NEVER exceeds inv_n_d (B12)!
    const float inv_n_raw = static_cast<float>(inv_n_d);
    const float inv_n = (static_cast<double>(inv_n_raw) > inv_n_d)
        ? (inv_n_raw * (1.0f - 1.1920928955078125e-7f))
        : inv_n_raw;
    const bool inv_n_f32_ok = isfin_f(inv_n) && (inv_n > 0.0f) && (static_cast<double>(inv_n) <= inv_n_d);

    if (inv_n_f32_ok && out_dtype_code == 2 && ((D & 7ll) == 0ll) && v73_aligned16(g_eff_in + row_off)
        && v73_aligned16(reinterpret_cast<uint16_t*>(x0_out) + row_off)) {
        const int64_t n_vec = D >> 3;
        const float4* g4 = reinterpret_cast<const float4*>(g_eff_in + row_off);
        uint4* o4 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(x0_out) + row_off);
        for (int64_t i = start; i < n_vec; i += step) {
            uint4 ov;
            {
                const float4 a = g4[i * 2];
                ov.x = v73_pack_bf16x2(a.x * inv_n, a.y * inv_n);
                ov.y = v73_pack_bf16x2(a.z * inv_n, a.w * inv_n);
            }
            {
                const float4 b = g4[i * 2 + 1];
                ov.z = v73_pack_bf16x2(b.x * inv_n, b.y * inv_n);
                ov.w = v73_pack_bf16x2(b.z * inv_n, b.w * inv_n);
            }
            o4[i] = ov;
        }
        return;
    }

    for (int64_t i = start; i < D; i += step) {
        const float xv = inv_n_f32_ok
            ? (g_eff_in[row_off + i] * inv_n)
            : static_cast<float>(static_cast<double>(g_eff_in[row_off + i]) * inv_n_d);
        v73_store_f32(x0_out, row_off + i, xv, out_dtype_code);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
chord_v73_o6_post_ns_higham_ip_f32(
    const void* __restrict__ y_out,       // [N_blk, D]
    const void* __restrict__ g_raw,       // [N_blk, D]
    const double* __restrict__ stats_in,  // [N_blk, 4] (uses safe_sg at col 2)
    double* __restrict__ ip_stats_out,    // [N_blk, 3] zero-init -> (ip, abs_ip, y_sq)
    int32_t* __restrict__ fin_y_out,      // [N_blk] init 1
    int N_blk, int64_t D, int y_dtype_code, int g_dtype_code
) {
    __shared__ double sm_d[8];
    __shared__ int sm_f[8];
    __shared__ double sm_inv_sg;
    __shared__ int sm_sg_ok;

    const int blk_id = blockIdx.y;
    if (blk_id >= N_blk) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) {
        const double sg_d = stats_in[blk_id * 4 + 2];
        const int ok = (isfin_d(sg_d) && sg_d > 0.0) ? 1 : 0;
        sm_sg_ok = ok;
        sm_inv_sg = (ok != 0) ? (1.0 / sg_d) : 0.0;
    }
    __syncthreads();

    const int64_t row_off = static_cast<int64_t>(blk_id) * D;
    double ip_acc = 0.0, abs_acc = 0.0, ysq_acc = 0.0;
    int fin_ok = sm_sg_ok;

    // Blocked-64 FP32->FP64 Higham accumulation matching _fp32_ip_and_abs_f64!
    const int64_t n_b64 = (D + 63ll) >> 6;
    const int64_t b_start = static_cast<int64_t>(blockIdx.x) * 8ll + wid;
    const int64_t b_step = static_cast<int64_t>(gridDim.x) * 8ll;
    for (int64_t b64 = b_start; b64 < n_b64; b64 += b_step) {
        const int64_t i0 = (b64 << 6) + lane;
        float ip_f = 0.0f, abs_f = 0.0f, ysq_f = 0.0f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int64_t ii = i0 + k * 32ll;
            if (ii < D) {
                const float yv = v73_load_f32(y_out, row_off + ii, y_dtype_code);
                const float g0 = v73_load_f32(g_raw, row_off + ii, g_dtype_code);
                const float gv = static_cast<float>(static_cast<double>(g0) * sm_inv_sg);
                if ((!isfin_f(yv)) || (!isfin_f(g0)) || (!isfin_f(gv))) fin_ok = 0;
                const float p = gv * yv;
                ip_f += p;
                abs_f += fabsf(p);
                ysq_f += yv * yv;
            }
        }
        ip_acc += static_cast<double>(warp_allreduce_sum_f(ip_f));
        abs_acc += static_cast<double>(warp_allreduce_sum_f(abs_f));
        ysq_acc += static_cast<double>(warp_allreduce_sum_f(ysq_f));
    }

    const int w_fin = __all_sync(0xffffffffu, fin_ok) ? 1 : 0;
    if (lane == 0) { sm_d[wid] = ip_acc; sm_f[wid] = w_fin; }
    __syncthreads();
    if (wid == 0) {
        const double ta = warp_allreduce_sum_d((lane < 8) ? sm_d[lane] : 0.0);
        const int tf = __all_sync(0xffffffffu, (lane < 8) ? sm_f[lane] : 1) ? 1 : 0;
        if (lane == 0) {
            atomicAdd(ip_stats_out + blk_id * 3 + 0, ta);
            if (tf == 0) atomicAnd(fin_y_out + blk_id, 0);
        }
    }
    __syncthreads();
    if (lane == 0) sm_d[wid] = abs_acc;
    __syncthreads();
    if (wid == 0) {
        const double tb = warp_allreduce_sum_d((lane < 8) ? sm_d[lane] : 0.0);
        if (lane == 0) atomicAdd(ip_stats_out + blk_id * 3 + 1, tb);
    }
    __syncthreads();
    if (lane == 0) sm_d[wid] = ysq_acc;
    __syncthreads();
    if (wid == 0) {
        const double tc = warp_allreduce_sum_d((lane < 8) ? sm_d[lane] : 0.0);
        if (lane == 0) atomicAdd(ip_stats_out + blk_id * 3 + 2, tc);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
chord_v73_o6_post_ns_guard_update_fused_bf16(
    float* __restrict__ w_fp32,           // [N_blk, D]
    void* __restrict__ w_bf16_shadow,     // optional [N_blk, D] bf16
    const void* __restrict__ u_final,     // [N_blk, D]
    const float* __restrict__ step_wd,    // [N_blk, 2] -> (eff_step, wd_mul)
    int32_t* __restrict__ fin_out,        // [N_blk] init 1
    int N_blk, int64_t D, int u_dtype_code,
    int has_box, float box_lo, float box_hi, int commit
) {
    const int blk_id = blockIdx.y;
    if (blk_id >= N_blk) return;
    // B11: In transactional Pass 2 (commit != 0), skip any block that failed Pass 1 validation!
    if (commit != 0 && fin_out != nullptr && fin_out[blk_id] == 0) return;
    const int tid = threadIdx.x;
    const float st = step_wd[blk_id * 2 + 0];
    const float wd = step_wd[blk_id * 2 + 1];
    const int64_t row_off = static_cast<int64_t>(blk_id) * D;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * 256ll + tid;
    const int64_t step = static_cast<int64_t>(gridDim.x) * 256ll;

    int fin_ok = (isfin_f(st) && isfin_f(wd) && (has_box == 0 || (isfin_f(box_lo) && isfin_f(box_hi)))) ? 1 : 0;
    if (u_dtype_code == 0 && w_bf16_shadow == nullptr && ((D & 3ll) == 0ll)
        && v73_aligned16(w_fp32 + row_off) && v73_aligned16(reinterpret_cast<const float*>(u_final) + row_off)) {
        const int64_t n_vec = D >> 2;
        float4* w4 = reinterpret_cast<float4*>(w_fp32 + row_off);
        const float4* u4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(u_final) + row_off);
        for (int64_t i = start; i < n_vec; i += step) {
            float4 wv = w4[i];
            const float4 uv = u4[i];
            float wa[4] = {wv.x, wv.y, wv.z, wv.w};
            const float ua[4] = {uv.x, uv.y, uv.z, uv.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float nw = __fsub_rn(__fmul_rn(wa[k], wd), __fmul_rn(st, ua[k]));
                if (!isfin_f(nw)) {
                    fin_ok = 0;
                } else if (has_box != 0) {
                    nw = fminf(fmaxf(nw, box_lo), box_hi);
                }
                wa[k] = nw;
            }
            if (commit != 0) w4[i] = make_float4(wa[0], wa[1], wa[2], wa[3]);
        }
    } else {
        for (int64_t i = start; i < D; i += step) {
            const int64_t idx = row_off + i;
            float nw = __fsub_rn(__fmul_rn(w_fp32[idx], wd), __fmul_rn(st, v73_load_f32(u_final, idx, u_dtype_code)));
            if (!isfin_f(nw)) {
                fin_ok = 0;
            } else {
                if (has_box != 0) nw = fminf(fmaxf(nw, box_lo), box_hi);
                if (w_bf16_shadow != nullptr) {
                    const uint16_t bf_bits = f32_to_bf16_bits(nw);
                    if ((bf_bits & 0x7f80u) == 0x7f80u) fin_ok = 0;
                    if (commit != 0) reinterpret_cast<uint16_t*>(w_bf16_shadow)[idx] = bf_bits;
                }
            }
            if (commit != 0) {
                w_fp32[idx] = nw;
            }
        }
    }
    if (commit == 0 && __all_sync(0xffffffffu, fin_ok) == 0) {
        if ((tid & 31) == 0 && fin_out != nullptr) atomicAnd(fin_out + blk_id, 0);
    }
}

// ============================================================================
// PILLAR 1: Fused Register-Resident Chunkwise-WY GatedDeltaNet (C=16, <= 64 regs)
// ============================================================================

__device__ __forceinline__ float v73_conv_acc_f32(
    const void* __restrict__ qkv_pre,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_b,
    const int64_t* __restrict__ seg,
    int64_t bt_base,
    int t,
    int64_t qkv_dim,
    int64_t ch,
    int K,
    int dtype_code
) {
    const int64_t seg_t = (seg != nullptr) ? seg[bt_base + t] : 0ll;
    float acc = (conv_b != nullptr) ? conv_b[ch] : 0.0f;
    #pragma unroll 1
    for (int d = 0; d < K; ++d) {
        const int td = t - d;
        if (td >= 0 && (seg == nullptr || seg[bt_base + td] == seg_t)) {
            acc += v73_load_f32(qkv_pre, (bt_base + td) * qkv_dim + ch, dtype_code) * conv_w[ch * K + d];
        }
    }
    return acc;
}

extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73_delta_wy_prep_fwd_bf16(
    const void* __restrict__ qkv_pre,     // [B, T, 2*H_k*r_k + H_v*r_v]
    const float* __restrict__ conv_w,     // [QKV_dim, K] lag-ordered
    const float* __restrict__ conv_b,     // optional [QKV_dim]
    const float* __restrict__ a_proj,     // [B, T, H_v]
    const float* __restrict__ b_proj,     // [B, T, H_v]
    const float* __restrict__ A_log,      // [H_v]
    const float* __restrict__ dt_bias,    // [H_v]
    const int64_t* __restrict__ seg,      // optional [B, T]
    float* __restrict__ q_out,            // [B, T, H_k, r_k]
    float* __restrict__ k_out,            // [B, T, H_k, r_k]
    float* __restrict__ v_out,            // [B, T, H_v, r_v]
    float* __restrict__ g_out,            // [B, T, H_v]
    float* __restrict__ beta_out,         // [B, T, H_v]
    float* __restrict__ TA_out,           // [B, H_v, n_ch, 2, 16, 16] (0=T, 1=A)
    float* __restrict__ meta_out,         // [B, H_v, n_ch, 33] (0..15=gamma0, 16..31=delta_end, 32=alpha_end)
    int B, int T, int H_k, int H_v, int r_k, int r_v, int K, int n_ch, int dtype_code
) {
    // 7.5 KB static SMEM (32-dim strips) + __launch_bounds__(128, 8) -> <= 64 regs, 0 spills on sm_89 & sm_75!
    __shared__ float sm_q[16 * 32];
    __shared__ float sm_k[16 * 32];
    __shared__ float sm_kk[256];
    __shared__ float sm_qk[256];
    __shared__ float sm_T[256];
    __shared__ float sm_g[16];
    __shared__ float sm_beta[16];
    __shared__ int sm_cid[16];
    __shared__ uint32_t sm_qmax[16];
    __shared__ uint32_t sm_kmax[16];
    __shared__ float sm_qnorm[16];
    __shared__ float sm_knorm[16];
    __shared__ int64_t sm_i64[4]; // [0]=bt_base, [1]=q_dim, [2]=qkv_dim, [3]=v_ch_off
    __shared__ int sm_idx[4];     // [0]=hv, [1]=hk, [2]=write_qk, [3]=clen

    const int ch = blockIdx.x;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x;
    const int t0 = ch * 16;
    if (tid == 0) {
        const int b_i = bh / H_v;
        const int hv_i = bh - b_i * H_v;
        const int rep_i = H_v / H_k;
        const int64_t qd = static_cast<int64_t>(H_k) * r_k;
        sm_i64[0] = static_cast<int64_t>(b_i) * T;
        sm_i64[1] = qd;
        sm_i64[2] = 2ll * qd + static_cast<int64_t>(H_v) * r_v;
        sm_i64[3] = 2ll * qd + static_cast<int64_t>(hv_i) * r_v;
        sm_idx[0] = hv_i;
        sm_idx[1] = hv_i / rep_i;
        sm_idx[2] = ((hv_i % rep_i) == 0) ? 1 : 0;
        sm_idx[3] = (t0 + 16 <= T) ? 16 : (T - t0);
    }
    __syncthreads();
    const int clen = sm_idx[3];
    if (clen <= 0) return;

    if (tid < 16) {
        if (tid < clen) {
            const int t = t0 + tid;
            const int hv = sm_idx[0];
            const int64_t ab_i = (sm_i64[0] + t) * H_v + hv;
            const float gv = -expf(A_log[hv]) * v73_softplus_f(a_proj[ab_i] + dt_bias[hv]);
            const float bv = v73_sigmoid_f(b_proj[ab_i]);
            sm_g[tid] = gv;
            sm_beta[tid] = bv;
            g_out[ab_i] = gv;
            beta_out[ab_i] = bv;
            sm_cid[tid] = (t > 0 && seg != nullptr && seg[sm_i64[0] + t] != seg[sm_i64[0] + t - 1]) ? 1 : 0;
        } else {
            sm_g[tid] = 0.0f; sm_beta[tid] = 0.0f; sm_cid[tid] = 0;
        }
        sm_qmax[tid] = 0u; sm_kmax[tid] = 0u;
        sm_qnorm[tid] = 0.0f; sm_knorm[tid] = 0.0f;
    }
    for (int p = tid; p < 256; p += 128) { sm_kk[p] = 0.0f; sm_qk[p] = 0.0f; }
    __syncthreads();

    // B6: Direct intra-chunk decay sums (ZERO FP32 prefix subtraction!)
    if (tid == 0) {
        int cur_c = 0;
        for (int i = 0; i < clen; ++i) {
            if (sm_cid[i] != 0) cur_c += 1;
            sm_cid[i] = cur_c;
        }
        const int last_c = sm_cid[clen - 1];
        const int64_t mb = (static_cast<int64_t>(bh) * n_ch + ch) * 33ll;
        float g0_acc = 0.0f;
        for (int i = 0; i < 16; ++i) {
            if (i < clen && sm_cid[i] == 0) {
                g0_acc += sm_g[i];
                meta_out[mb + i] = expf(g0_acc);
            } else {
                meta_out[mb + i] = 0.0f;
            }
            if (i < clen && sm_cid[i] == last_c) {
                float d_acc = 0.0f;
                for (int m = i + 1; m < clen; ++m) d_acc += sm_g[m];
                meta_out[mb + 16 + i] = expf(d_acc);
            } else {
                meta_out[mb + 16 + i] = 0.0f;
            }
        }
        meta_out[mb + 32] = (last_c == 0) ? expf(g0_acc) : 0.0f;
    }
    __syncthreads();

    // Fused Conv1D-K + SiLU for V (int64_t indexing!)
    {
        const int64_t clen_rv = static_cast<int64_t>(clen) * r_v;
        for (int64_t idx = tid; idx < clen_rv; idx += 128ll) {
            const int lt = static_cast<int>(idx / r_v);
            const int c = static_cast<int>(idx - static_cast<int64_t>(lt) * r_v);
            const float acc = v73_conv_acc_f32(qkv_pre, conv_w, conv_b, seg, sm_i64[0], t0 + lt, sm_i64[2], sm_i64[3] + c, K, dtype_code);
            v_out[((sm_i64[0] + t0 + lt) * H_v + sm_idx[0]) * r_v + c] = acc * v73_sigmoid_f(acc);
        }
    }

    // B5: Max-scaled overflow-safe L2-Norm for Q & K + normalized Gram in 32-dim strips
    for (int k0 = 0; k0 < r_k; k0 += 32) {
        const int klen = (k0 + 32 <= r_k) ? 32 : (r_k - k0);
        for (int idx = tid; idx < clen * klen; idx += 128) {
            const int lt = idx / klen;
            const int lc = idx - lt * klen;
            const int64_t cq = static_cast<int64_t>(sm_idx[1]) * r_k + k0 + lc;
            const float aq = v73_conv_acc_f32(qkv_pre, conv_w, conv_b, seg, sm_i64[0], t0 + lt, sm_i64[2], cq, K, dtype_code);
            const float ak = v73_conv_acc_f32(qkv_pre, conv_w, conv_b, seg, sm_i64[0], t0 + lt, sm_i64[2], sm_i64[1] + cq, K, dtype_code);
            const float aqv = fabsf(aq * v73_sigmoid_f(aq));
            const float akv = fabsf(ak * v73_sigmoid_f(ak));
            if (isfin_f(aqv)) atomicMax(&sm_qmax[lt], __float_as_uint(aqv));
            if (isfin_f(akv)) atomicMax(&sm_kmax[lt], __float_as_uint(akv));
        }
    }
    __syncthreads();
    if (tid < clen) {
        const float qm = __uint_as_float(sm_qmax[tid]);
        const float km = __uint_as_float(sm_kmax[tid]);
        sm_qmax[tid] = __float_as_uint((qm > 1.0f) ? (1.0f / qm) : 1.0f);
        sm_kmax[tid] = __float_as_uint((km > 1.0f) ? (1.0f / km) : 1.0f);
    }
    __syncthreads();

    for (int k0 = 0; k0 < r_k; k0 += 32) {
        const int klen = (k0 + 32 <= r_k) ? 32 : (r_k - k0);
        for (int idx = tid; idx < clen * klen; idx += 128) {
            const int lt = idx / klen;
            const int lc = idx - lt * klen;
            const int64_t cq = static_cast<int64_t>(sm_idx[1]) * r_k + k0 + lc;
            const float aq = v73_conv_acc_f32(qkv_pre, conv_w, conv_b, seg, sm_i64[0], t0 + lt, sm_i64[2], cq, K, dtype_code);
            const float ak = v73_conv_acc_f32(qkv_pre, conv_w, conv_b, seg, sm_i64[0], t0 + lt, sm_i64[2], sm_i64[1] + cq, K, dtype_code);
            const float qs = (aq * v73_sigmoid_f(aq)) * __uint_as_float(sm_qmax[lt]);
            const float ks = (ak * v73_sigmoid_f(ak)) * __uint_as_float(sm_kmax[lt]);
            atomicAdd(&sm_qnorm[lt], qs * qs);
            atomicAdd(&sm_knorm[lt], ks * ks);
        }
    }
    __syncthreads();
    if (tid < clen) {
        const float iqm = __uint_as_float(sm_qmax[tid]);
        const float ikm = __uint_as_float(sm_kmax[tid]);
        sm_qnorm[tid] = rsqrtf(static_cast<float>(r_k)) * rsqrtf(sm_qnorm[tid] + 1.0e-6f * iqm * iqm);
        sm_knorm[tid] = rsqrtf(sm_knorm[tid] + 1.0e-6f * ikm * ikm);
    }
    __syncthreads();

    for (int k0 = 0; k0 < r_k; k0 += 32) {
        const int klen = (k0 + 32 <= r_k) ? 32 : (r_k - k0);
        for (int idx = tid; idx < clen * klen; idx += 128) {
            const int lt = idx / klen;
            const int lc = idx - lt * klen;
            const int64_t cq = static_cast<int64_t>(sm_idx[1]) * r_k + k0 + lc;
            const float aq = v73_conv_acc_f32(qkv_pre, conv_w, conv_b, seg, sm_i64[0], t0 + lt, sm_i64[2], cq, K, dtype_code);
            const float ak = v73_conv_acc_f32(qkv_pre, conv_w, conv_b, seg, sm_i64[0], t0 + lt, sm_i64[2], sm_i64[1] + cq, K, dtype_code);
            const float qn = ((aq * v73_sigmoid_f(aq)) * __uint_as_float(sm_qmax[lt])) * sm_qnorm[lt];
            const float kn = ((ak * v73_sigmoid_f(ak)) * __uint_as_float(sm_kmax[lt])) * sm_knorm[lt];
            sm_q[lt * 32 + lc] = qn;
            sm_k[lt * 32 + lc] = kn;
            if (sm_idx[2] != 0) {
                const int64_t out_i = ((sm_i64[0] + t0 + lt) * H_k + sm_idx[1]) * r_k + k0 + lc;
                q_out[out_i] = qn;
                k_out[out_i] = kn;
            }
        }
        __syncthreads();
        for (int p = tid; p < 256; p += 128) {
            const int i = p >> 4;
            const int j = p & 15;
            if (i < clen && j <= i && sm_cid[i] == sm_cid[j]) {
                float dkk = 0.0f, dqk = 0.0f;
                for (int lc = 0; lc < klen; ++lc) {
                    const float kj = sm_k[j * 32 + lc];
                    dkk += sm_k[i * 32 + lc] * kj;
                    dqk += sm_q[i * 32 + lc] * kj;
                }
                sm_kk[p] += dkk;
                sm_qk[p] += dqk;
            }
        }
        __syncthreads();
    }

    const int64_t ta_base = (static_cast<int64_t>(bh) * n_ch + ch) * 512ll;
    for (int p = tid; p < 256; p += 128) {
        const int i = p >> 4;
        const int j = p & 15;
        float a_ij = 0.0f;
        float m_ij = (i == j) ? 1.0f : 0.0f;
        if (i < clen && j <= i && sm_cid[i] == sm_cid[j]) {
            float gsum = 0.0f;
            for (int m = j + 1; m <= i; ++m) gsum += sm_g[m];
            const float gam = expf(gsum);
            a_ij = gam * sm_qk[p];
            if (j < i) m_ij = sm_beta[i] * gam * sm_kk[p];
        }
        TA_out[ta_base + 256 + p] = a_ij;
        sm_kk[p] = m_ij;
        sm_T[p] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    for (int i = 1; i < clen; ++i) {
        if (tid < i) {
            const int j = tid;
            float sum = 0.0f;
            for (int l = j; l < i; ++l) sum += sm_kk[i * 16 + l] * sm_T[l * 16 + j];
            sm_T[i * 16 + j] = -sum;
        }
        __syncthreads();
    }
    for (int p = tid; p < 256; p += 128) TA_out[ta_base + p] = sm_T[p];
}

extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73_delta_wy_state_fwd_bf16(
    const float* __restrict__ q,          // [B, T, H_k, r_k]
    const float* __restrict__ k,          // [B, T, H_k, r_k]
    const float* __restrict__ v,          // [B, T, H_v, r_v]
    const float* __restrict__ beta,       // [B, T, H_v]
    const float* __restrict__ TA_mat,     // [B, H_v, n_ch, 2, 16, 16]
    const float* __restrict__ meta_in,    // [B, H_v, n_ch, 33]
    float* __restrict__ out,              // [B, T, H_v, r_v]
    float* __restrict__ s_ckpt,           // optional [B, H_v, n_ch, r_v, r_k]
    float* __restrict__ s_final,          // optional [B, H_v, r_v, r_k]
    int B, int T, int H_k, int H_v, int r_k, int r_v, int n_ch
) {
    // 128 threads = 4 warps = 4 r_v rows; S[row, :] in 4 regs/lane (r_k <= 128)!
    extern __shared__ float smem[];
    float* K_sm = smem;                     // [16 * r_k]
    float* Q_sm = K_sm + 16 * r_k;          // [16 * r_k]
    float* T_sm = Q_sm + 16 * r_k;          // [256]
    float* A_sm = T_sm + 256;               // [256]
    float* wbuf = A_sm + 256;               // [4 * 3 * 16] = 192 (rhs, u, qs)
    float* sc_sm = wbuf + 192;              // [49] = (gamma0[16], delta_end[16], beta[16], alpha_end[1])

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + wid;
    const int bh = blockIdx.y;
    const int b_idx = bh / H_v;
    const int hv = bh - b_idx * H_v;
    const int hk = hv / (H_v / H_k);
    const int64_t bt_base = static_cast<int64_t>(b_idx) * T;

    float* my_rhs = wbuf + (wid * 3 + 0) * 16;
    float* my_u   = wbuf + (wid * 3 + 1) * 16;
    float* my_qs  = wbuf + (wid * 3 + 2) * 16;

    float s_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int ch = 0; ch < n_ch; ++ch) {
        const int t0 = ch * 16;
        const int clen = (t0 + 16 <= T) ? 16 : (T - t0);

        if (s_ckpt != nullptr && row < r_v) {
            const int64_t ck_off = ((static_cast<int64_t>(bh) * n_ch + ch) * r_v + row) * r_k;
            for (int m = 0; m < 4; ++m) {
                const int c = m * 32 + lane;
                if (c < r_k) s_ckpt[ck_off + c] = s_reg[m];
            }
        }

        for (int idx = tid; idx < clen * r_k; idx += 128) {
            const int lt = idx / r_k;
            const int c = idx - lt * r_k;
            const int64_t qk_i = ((bt_base + t0 + lt) * H_k + hk) * r_k + c;
            K_sm[idx] = k[qk_i];
            Q_sm[idx] = q[qk_i];
        }
        const int64_t ta_base = (static_cast<int64_t>(bh) * n_ch + ch) * 512ll;
        for (int p = tid; p < 256; p += 128) {
            T_sm[p] = TA_mat[ta_base + p];
            A_sm[p] = TA_mat[ta_base + 256 + p];
        }
        if (tid < 33) sc_sm[tid] = meta_in[(static_cast<int64_t>(bh) * n_ch + ch) * 33ll + tid];
        if (tid < 16) sc_sm[33 + tid] = (tid < clen) ? beta[(bt_base + t0 + tid) * H_v + hv] : 0.0f;
        __syncthreads();

        if (row < r_v) {
            for (int lt = 0; lt < clen; ++lt) {
                float ks_p = 0.0f, qs_p = 0.0f;
                const int koff = lt * r_k;
                for (int m = 0; m < 4; ++m) {
                    const int c = m * 32 + lane;
                    if (c < r_k) {
                        ks_p += s_reg[m] * K_sm[koff + c];
                        qs_p += s_reg[m] * Q_sm[koff + c];
                    }
                }
                const float ks = warp_allreduce_sum_f(ks_p);
                const float qs = warp_allreduce_sum_f(qs_p);
                if (lane == 0) {
                    const float vi = v[((bt_base + t0 + lt) * H_v + hv) * r_v + row];
                    my_rhs[lt] = sc_sm[33 + lt] * (vi - sc_sm[lt] * ks);
                    my_qs[lt] = qs;
                }
            }
            __syncwarp();

            if (lane < clen) {
                float uv = 0.0f;
                for (int j = 0; j <= lane; ++j) uv += T_sm[lane * 16 + j] * my_rhs[j];
                my_u[lane] = uv;
            }
            __syncwarp();

            if (lane < clen) {
                float ov = sc_sm[lane] * my_qs[lane];
                for (int j = 0; j <= lane; ++j) ov += A_sm[lane * 16 + j] * my_u[j];
                out[((bt_base + t0 + lane) * H_v + hv) * r_v + row] = ov;
            }
            __syncwarp();

            const float a_end = sc_sm[32];
            for (int m = 0; m < 4; ++m) {
                const int c = m * 32 + lane;
                if (c < r_k) {
                    float acc = a_end * s_reg[m];
                    for (int j = 0; j < clen; ++j) {
                        acc += (sc_sm[16 + j] * my_u[j]) * K_sm[j * r_k + c];
                    }
                    s_reg[m] = acc;
                }
            }
        }
        __syncthreads();
    }

    if (s_final != nullptr && row < r_v) {
        const int64_t sf_off = (static_cast<int64_t>(bh) * r_v + row) * r_k;
        for (int m = 0; m < 4; ++m) {
            const int c = m * 32 + lane;
            if (c < r_k) s_final[sf_off + c] = s_reg[m];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73_delta_wy_state_bwd_bf16(
    const float* __restrict__ q,          // [B, T, H_k, r_k]
    const float* __restrict__ k,          // [B, T, H_k, r_k]
    const float* __restrict__ v,          // [B, T, H_v, r_v]
    const float* __restrict__ beta,       // [B, T, H_v]
    const float* __restrict__ TA_mat,     // [B, H_v, n_ch, 2, 16, 16]
    const float* __restrict__ meta_in,    // [B, H_v, n_ch, 33]
    const float* __restrict__ s_ckpt,     // [B, H_v, n_ch, r_v, r_k]
    const float* __restrict__ d_out,      // [B, T, H_v, r_v]
    const float* __restrict__ d_s_final,  // optional [B, H_v, r_v, r_k]
    float* __restrict__ d_q,              // [B, T, H_k, r_k] zero-init
    float* __restrict__ d_k,              // [B, T, H_k, r_k] zero-init
    float* __restrict__ d_v,              // [B, T, H_v, r_v]
    float* __restrict__ d_beta,           // [B, T, H_v] zero-init
    float* __restrict__ d_TA_mat,         // [B, H_v, n_ch, 2, 16, 16] (0=dM, 1=dA) zero-init
    float* __restrict__ d_meta_out,       // [B, H_v, n_ch, 33] zero-init
    int B, int T, int H_k, int H_v, int r_k, int r_v, int n_ch
) {
    // s0 + dS staged in 4 KB SMEM (8 * r_k) + block-invariant indices in SMEM -> <= 64 regs, 0 spills on sm_89 & sm_75!
    __shared__ int sm_bh[3];      // [0]=hv, [1]=hk, [2]=b_idx
    __shared__ int64_t sm_bt;     // b_idx * T
    extern __shared__ float smem[];
    float* K_sm  = smem;                     // [16 * r_k]
    float* Q_sm  = K_sm + 16 * r_k;          // [16 * r_k]
    float* S0_sm = Q_sm + 16 * r_k;          // [4 * r_k]
    float* DS_sm = S0_sm + 4 * r_k;          // [4 * r_k]
    float* T_sm  = DS_sm + 4 * r_k;          // [256]
    float* A_sm  = T_sm + 256;               // [256]
    float* wbuf  = A_sm + 256;               // [4 * 6 * 16] = 384
    float* sc_sm = wbuf + 384;               // [49]

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + wid;
    const int bh = blockIdx.y;
    if (tid == 0) {
        const int b_i = bh / H_v;
        const int hv_i = bh - b_i * H_v;
        sm_bh[0] = hv_i;
        sm_bh[1] = hv_i / (H_v / H_k);
        sm_bh[2] = b_i;
        sm_bt = static_cast<int64_t>(b_i) * T;
    }
    __syncthreads();

    if (row < r_v) {
        const int64_t sf_off = (static_cast<int64_t>(bh) * r_v + row) * r_k;
        for (int c = lane; c < r_k; c += 32) {
            DS_sm[wid * r_k + c] = (d_s_final != nullptr) ? d_s_final[sf_off + c] : 0.0f;
        }
    }

    for (int ch = n_ch - 1; ch >= 0; --ch) {
        const int t0 = ch * 16;
        const int clen = (t0 + 16 <= T) ? 16 : (T - t0);
        {
            const int64_t bt_b = sm_bt;
            const int hk = sm_bh[1];
            const int hv = sm_bh[0];
            const int64_t ta_b = (static_cast<int64_t>(bh) * n_ch + ch) * 512ll;
            const int64_t mb_b = (static_cast<int64_t>(bh) * n_ch + ch) * 33ll;
            for (int idx = tid; idx < clen * r_k; idx += 128) {
                const int lt = idx / r_k;
                const int c = idx - lt * r_k;
                const int64_t qk_i = ((bt_b + t0 + lt) * H_k + hk) * r_k + c;
                K_sm[idx] = k[qk_i];
                Q_sm[idx] = q[qk_i];
            }
            for (int p = tid; p < 256; p += 128) {
                T_sm[p] = TA_mat[ta_b + p];
                A_sm[p] = TA_mat[ta_b + 256 + p];
            }
            if (tid < 33) sc_sm[tid] = meta_in[mb_b + tid];
            if (tid < 16) sc_sm[33 + tid] = (tid < clen) ? beta[(bt_b + t0 + tid) * H_v + hv] : 0.0f;
        }
        __syncthreads();

        if (row < r_v) {
            const int s_off = wid * r_k;
            const int w_off = wid * 96;
            const int64_t mb_b = (static_cast<int64_t>(bh) * n_ch + ch) * 33ll;
            {
                const int64_t ck_off = ((static_cast<int64_t>(bh) * n_ch + ch) * r_v + row) * r_k;
                float d_alpha_p = 0.0f;
                for (int c = lane; c < r_k; c += 32) {
                    const float s0v = s_ckpt[ck_off + c];
                    S0_sm[s_off + c] = s0v;
                    d_alpha_p += DS_sm[s_off + c] * s0v;
                }
                const float d_alpha_v = warp_allreduce_sum_f(d_alpha_p);
                if (lane == 0) atomicAdd(d_meta_out + mb_b + 32, d_alpha_v);
            }

            for (int lt = 0; lt < clen; ++lt) {
                float ks_p = 0.0f, qs_p = 0.0f, dsk_p = 0.0f;
                const int koff = lt * r_k;
                for (int c = lane; c < r_k; c += 32) {
                    const float s0v = S0_sm[s_off + c];
                    const float kv = K_sm[koff + c];
                    ks_p += s0v * kv;
                    qs_p += s0v * Q_sm[koff + c];
                    dsk_p += DS_sm[s_off + c] * kv;
                }
                const float ks = warp_allreduce_sum_f(ks_p);
                const float qs = warp_allreduce_sum_f(qs_p);
                const float dsk = warp_allreduce_sum_f(dsk_p);
                if (lane == 0) {
                    const int64_t out_i = ((sm_bt + t0 + lt) * H_v + sm_bh[0]) * r_v + row;
                    wbuf[w_off + 64 + lt] = ks;
                    wbuf[w_off + 80 + lt] = qs;
                    wbuf[w_off + 48 + lt] = (d_out != nullptr) ? d_out[out_i] : 0.0f;
                    wbuf[w_off + 32 + lt] = sc_sm[33 + lt] * (v[out_i] - sc_sm[lt] * ks);
                    wbuf[w_off + 16 + lt] = dsk;
                }
            }
            __syncwarp();

            if (lane < clen) {
                float uv = 0.0f;
                for (int j = 0; j <= lane; ++j) uv += T_sm[lane * 16 + j] * wbuf[w_off + 32 + j];
                wbuf[w_off + 0 + lane] = uv;
                const float dsk_v = wbuf[w_off + 16 + lane];
                atomicAdd(d_meta_out + mb_b + 16 + lane, uv * dsk_v);
                float du_v = sc_sm[16 + lane] * dsk_v;
                for (int i = lane; i < clen; ++i) du_v += A_sm[i * 16 + lane] * wbuf[w_off + 48 + i];
                wbuf[w_off + 16 + lane] = du_v;
            }
            __syncwarp();

            if (lane < clen) {
                float dr = 0.0f;
                for (int i = lane; i < clen; ++i) dr += T_sm[i * 16 + lane] * wbuf[w_off + 16 + i];
                wbuf[w_off + 32 + lane] = dr;
                const int64_t ab_i = (sm_bt + t0 + lane) * H_v + sm_bh[0];
                const int64_t out_i = ab_i * r_v + row;
                d_v[out_i] = sc_sm[33 + lane] * dr;
                atomicAdd(d_beta + ab_i, dr * (v[out_i] - sc_sm[lane] * wbuf[w_off + 64 + lane]));
                atomicAdd(d_meta_out + mb_b + lane,
                          wbuf[w_off + 48 + lane] * wbuf[w_off + 80 + lane] - sc_sm[33 + lane] * dr * wbuf[w_off + 64 + lane]);
            }
            __syncwarp();

            {
                const int64_t ta_b = (static_cast<int64_t>(bh) * n_ch + ch) * 512ll;
                for (int p = lane; p < 256; p += 32) {
                    const int i = p >> 4;
                    const int j = p & 15;
                    if (i < clen && j <= i) {
                        atomicAdd(d_TA_mat + ta_b + 256 + p, wbuf[w_off + 48 + i] * wbuf[w_off + 0 + j]);
                        if (j < i) atomicAdd(d_TA_mat + ta_b + p, -wbuf[w_off + 32 + i] * wbuf[w_off + 0 + j]);
                    }
                }
            }
            __syncwarp();

            if (lane < clen) {
                wbuf[w_off + 48 + lane] = sc_sm[lane] * wbuf[w_off + 48 + lane];
                wbuf[w_off + 32 + lane] = -sc_sm[33 + lane] * sc_sm[lane] * wbuf[w_off + 32 + lane];
                wbuf[w_off + 0 + lane]  = sc_sm[16 + lane] * wbuf[w_off + 0 + lane];
            }
            __syncwarp();

            {
                const int64_t bt_b = sm_bt;
                const int hk = sm_bh[1];
                for (int lt = 0; lt < clen; ++lt) {
                    const float dq_s = wbuf[w_off + 48 + lt];
                    const float dk_u = wbuf[w_off + 0 + lt];
                    const float dk_r = wbuf[w_off + 32 + lt];
                    const int64_t qk_i = ((bt_b + t0 + lt) * H_k + hk) * r_k;
                    for (int c = lane; c < r_k; c += 32) {
                        const float s0v = S0_sm[s_off + c];
                        atomicAdd(d_q + qk_i + c, dq_s * s0v);
                        atomicAdd(d_k + qk_i + c, dk_u * DS_sm[s_off + c] + dk_r * s0v);
                    }
                }
            }
            const float a_end = sc_sm[32];
            for (int c = lane; c < r_k; c += 32) {
                float acc = a_end * DS_sm[s_off + c];
                for (int lt = 0; lt < clen; ++lt) {
                    acc += wbuf[w_off + 48 + lt] * Q_sm[lt * r_k + c]
                         + wbuf[w_off + 32 + lt] * K_sm[lt * r_k + c];
                }
                DS_sm[s_off + c] = acc;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73_delta_wy_prep_bwd_bf16(
    const float* __restrict__ q_norm,       // [B, T, H_k, r_k]
    const float* __restrict__ k_norm,       // [B, T, H_k, r_k]
    const float* __restrict__ g_in,         // [B, T, H_v]
    const float* __restrict__ beta_in,      // [B, T, H_v]
    const int64_t* __restrict__ seg,        // optional [B, T]
    const float* __restrict__ d_TA_mat,     // [B, H_v, n_ch, 2, 16, 16] (0=dM, 1=dA)
    const float* __restrict__ d_meta_in,    // [B, H_v, n_ch, 33]
    float* __restrict__ d_q,                // [B, T, H_k, r_k]
    float* __restrict__ d_k,                // [B, T, H_k, r_k]
    float* __restrict__ d_g,                // [B, T, H_v]
    float* __restrict__ d_beta,             // [B, T, H_v]
    int B, int T, int H_k, int H_v, int r_k, int n_ch
) {
    __shared__ float sm_q[16 * 32];
    __shared__ float sm_k[16 * 32];
    __shared__ float sm_G[16];
    __shared__ float sm_bt[16];
    __shared__ int sm_cid[16];
    __shared__ float sm_dG[16];
    __shared__ float sm_wA[256];
    __shared__ float sm_wM[256];

    const int ch = blockIdx.x;
    const int bh = blockIdx.y;
    const int b_idx = bh / H_v;
    const int hv = bh - b_idx * H_v;
    const int hk = hv / (H_v / H_k);
    const int t0 = ch * 16;
    const int clen = (t0 + 16 <= T) ? 16 : (T - t0);
    if (clen <= 0) return;

    const int tid = threadIdx.x;
    const int64_t bt_base = static_cast<int64_t>(b_idx) * T;
    const int64_t ta_base = (static_cast<int64_t>(bh) * n_ch + ch) * 512ll;
    const int64_t mb_base = (static_cast<int64_t>(bh) * n_ch + ch) * 33ll;

    if (tid < 16) {
        if (tid < clen) {
            const int t = t0 + tid;
            const int64_t ab_i = (bt_base + t) * H_v + hv;
            sm_G[tid] = g_in[ab_i];
            sm_bt[tid] = beta_in[ab_i];
            sm_cid[tid] = (t > 0 && seg != nullptr && seg[bt_base + t] != seg[bt_base + t - 1]) ? 1 : 0;
        } else {
            sm_G[tid] = 0.0f; sm_bt[tid] = 0.0f; sm_cid[tid] = 0;
        }
        sm_dG[tid] = 0.0f;
    }
    __syncthreads();

    // B6: Direct intra-chunk decay sums (ZERO FP32 prefix subtraction!)
    if (tid == 0) {
        int cur_c = 0;
        for (int i = 0; i < clen; ++i) {
            if (sm_cid[i] != 0) cur_c += 1;
            sm_cid[i] = cur_c;
        }
        const int last_c = sm_cid[clen - 1];
        float g0_acc = 0.0f;
        for (int i = 0; i < clen; ++i) {
            if (sm_cid[i] == 0) {
                g0_acc += sm_G[i];
                const float term0 = d_meta_in[mb_base + i] * expf(g0_acc);
                for (int m = 0; m <= i; ++m) sm_dG[m] += term0;
            }
            if (sm_cid[i] == last_c) {
                float d_acc = 0.0f;
                for (int m = i + 1; m < clen; ++m) d_acc += sm_G[m];
                const float term_d = d_meta_in[mb_base + 16 + i] * expf(d_acc);
                for (int m = i + 1; m < clen; ++m) sm_dG[m] += term_d;
            }
        }
        if (last_c == 0) {
            const float term_a = d_meta_in[mb_base + 32] * expf(g0_acc);
            for (int m = 0; m < clen; ++m) sm_dG[m] += term_a;
        }
    }
    __syncthreads();

    for (int p = tid; p < 256; p += 128) {
        const int i = p >> 4;
        const int j = p & 15;
        if (i < clen && j <= i && sm_cid[i] == sm_cid[j]) {
            float gsum = 0.0f;
            for (int m = j + 1; m <= i; ++m) gsum += sm_G[m];
            const float gam = expf(gsum);
            sm_wA[p] = d_TA_mat[ta_base + 256 + p] * gam;
            sm_wM[p] = (j < i) ? (d_TA_mat[ta_base + p] * sm_bt[i] * gam) : 0.0f;
        } else {
            sm_wA[p] = 0.0f; sm_wM[p] = 0.0f;
        }
    }
    __syncthreads();

    for (int k0 = 0; k0 < r_k; k0 += 32) {
        const int klen = (k0 + 32 <= r_k) ? 32 : (r_k - k0);
        for (int idx = tid; idx < clen * klen; idx += 128) {
            const int lt = idx / klen;
            const int lc = idx - lt * klen;
            const int64_t qk_i = ((bt_base + t0 + lt) * H_k + hk) * r_k + k0 + lc;
            sm_q[lt * 32 + lc] = q_norm[qk_i];
            sm_k[lt * 32 + lc] = k_norm[qk_i];
        }
        __syncthreads();

        for (int idx = tid; idx < clen * klen; idx += 128) {
            const int lt = idx / klen;
            const int lc = idx - lt * klen;
            float dq_acc = 0.0f, dk_acc = 0.0f;
            for (int j = 0; j <= lt; ++j) dq_acc += sm_wA[lt * 16 + j] * sm_k[j * 32 + lc];
            for (int i = lt; i < clen; ++i) dk_acc += sm_wA[i * 16 + lt] * sm_q[i * 32 + lc];
            for (int j = 0; j < lt; ++j) dk_acc += sm_wM[lt * 16 + j] * sm_k[j * 32 + lc];
            for (int i = lt + 1; i < clen; ++i) dk_acc += sm_wM[i * 16 + lt] * sm_k[i * 32 + lc];
            const int64_t qk_i = ((bt_base + t0 + lt) * H_k + hk) * r_k + k0 + lc;
            atomicAdd(d_q + qk_i, dq_acc);
            atomicAdd(d_k + qk_i, dk_acc);
        }

        for (int p = tid; p < 256; p += 128) {
            const int i = p >> 4;
            const int j = p & 15;
            if (i < clen && j < i && sm_cid[i] == sm_cid[j]) {
                float dqk = 0.0f, dkk = 0.0f;
                for (int lc = 0; lc < klen; ++lc) {
                    const float kj = sm_k[j * 32 + lc];
                    dqk += sm_q[i * 32 + lc] * kj;
                    dkk += sm_k[i * 32 + lc] * kj;
                }
                const float term_g = sm_wA[p] * dqk + sm_wM[p] * dkk;
                for (int m = j + 1; m <= i; ++m) atomicAdd(&sm_dG[m], term_g);
                float gsum = 0.0f;
                for (int m = j + 1; m <= i; ++m) gsum += sm_G[m];
                atomicAdd(d_beta + (bt_base + t0 + i) * H_v + hv, d_TA_mat[ta_base + p] * expf(gsum) * dkk);
            }
        }
        __syncthreads();
    }

    if (tid < clen) {
        d_g[(bt_base + t0 + tid) * H_v + hv] = sm_dG[tid];
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73_delta_conv_l2_gate_bwd_bf16(
    const void* __restrict__ qkv_pre,     // [B, T, qkv_dim]
    const float* __restrict__ conv_w,     // [qkv_dim, K]
    const float* __restrict__ conv_b,     // optional [qkv_dim]
    const float* __restrict__ a_proj,     // [B, T, H_v]
    const float* __restrict__ b_proj,     // [B, T, H_v]
    const float* __restrict__ A_log,      // [H_v]
    const float* __restrict__ dt_bias,    // [H_v]
    const int64_t* __restrict__ seg,      // optional [B, T]
    const float* __restrict__ d_q_norm,   // [B, T, H_k, r_k]
    const float* __restrict__ d_k_norm,   // [B, T, H_k, r_k]
    const float* __restrict__ d_v_in,     // [B, T, H_v, r_v]
    const float* __restrict__ d_g_in,     // [B, T, H_v]
    const float* __restrict__ d_beta_in,  // [B, T, H_v]
    float* __restrict__ d_qkv_pre,        // [B, T, qkv_dim] zero-init
    float* __restrict__ d_conv_w,         // [qkv_dim, K] zero-init
    float* __restrict__ d_conv_b,         // optional [qkv_dim] zero-init
    float* __restrict__ d_a_proj,         // [B, T, H_v]
    float* __restrict__ d_b_proj,         // [B, T, H_v]
    float* __restrict__ d_A_log,          // [H_v] zero-init
    float* __restrict__ d_dt_bias,        // [H_v] zero-init
    int B, int T, int H_k, int H_v, int r_k, int r_v, int K, int dtype_code
) {
    // 1 warp per (b, t, h_slot); h_slot in [0, 2*H_k + H_v):
    //   [0, H_k)          -> Q L2-norm + SiLU + Conv1D bwd
    //   [H_k, 2*H_k)      -> K L2-norm + SiLU + Conv1D bwd
    //   [2*H_k, 2*H_k+H_v)-> V SiLU + Conv1D bwd + (lane==0) a/b/A_log/dt_bias gate bwd!
    __shared__ int64_t sm_dims[3]; // [0]=q_dim, [1]=qkv_dim, [2]=total_jobs
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_slots = 2 * H_k + H_v;
    if (threadIdx.x == 0) {
        const int64_t qd = static_cast<int64_t>(H_k) * r_k;
        sm_dims[0] = qd;
        sm_dims[1] = 2ll * qd + static_cast<int64_t>(H_v) * r_v;
        sm_dims[2] = static_cast<int64_t>(B) * T * n_slots;
    }
    __syncthreads();

    for (int64_t job = static_cast<int64_t>(blockIdx.x) * 4ll + wid;
         job < sm_dims[2];
         job += static_cast<int64_t>(gridDim.x) * 4ll) {
        const int slot = static_cast<int>(job % n_slots);
        const int64_t bt = job / n_slots;
        const int b = static_cast<int>(bt / T);
        const int t = static_cast<int>(bt - static_cast<int64_t>(b) * T);
        const int64_t bt_base = static_cast<int64_t>(b) * T;
        const int64_t seg_t = (seg != nullptr) ? seg[bt_base + t] : 0ll;

        if (slot < 2 * H_k) {
            const bool is_q = (slot < H_k);
            const int hk = is_q ? slot : (slot - H_k);
            const int64_t ch_off = (is_q ? 0ll : sm_dims[0]) + static_cast<int64_t>(hk) * r_k;
            const float q_scale = is_q ? rsqrtf(static_cast<float>(r_k)) : 1.0f;
            const float* dy_ptr = (is_q ? d_q_norm : d_k_norm) + (bt * H_k + hk) * r_k;

            // B5: Max-scaled overflow-safe L2-norm backward (immune to q=k=1e20!)
            float xmax = 0.0f;
            for (int c = lane; c < r_k; c += 32) {
                const float acc = v73_conv_acc_f32(qkv_pre, conv_w, conv_b, seg, bt_base, t, sm_dims[1], ch_off + c, K, dtype_code);
                const float ax = fabsf(acc * v73_sigmoid_f(acc));
                if (isfin_f(ax)) xmax = fmaxf(xmax, ax);
            }
            xmax = warp_allreduce_max_f(xmax);
            const float inv_xm = (xmax > 1.0f) ? (1.0f / xmax) : 1.0f;

            // Pass 1: scaled L2 norm^2 & <dy, x_silu * inv_xm>
            float norm2_p = 0.0f, dot_p = 0.0f;
            for (int c = lane; c < r_k; c += 32) {
                const float acc = v73_conv_acc_f32(qkv_pre, conv_w, conv_b, seg, bt_base, t, sm_dims[1], ch_off + c, K, dtype_code);
                const float x_u = (acc * v73_sigmoid_f(acc)) * inv_xm;
                norm2_p += x_u * x_u;
                dot_p += dy_ptr[c] * x_u;
            }
            const float inv_n2_u = 1.0f / (warp_allreduce_sum_f(norm2_p) + 1.0e-6f * inv_xm * inv_xm);
            const float dot_u = warp_allreduce_sum_f(dot_p) * inv_n2_u;
            const float scale_dxs = q_scale * sqrtf(inv_n2_u) * inv_xm;

            // Pass 2: L2-norm + SiLU + Conv1D backward
            for (int c = lane; c < r_k; c += 32) {
                const int64_t ch = ch_off + c;
                const float acc = v73_conv_acc_f32(qkv_pre, conv_w, conv_b, seg, bt_base, t, sm_dims[1], ch, K, dtype_code);
                const float sig = v73_sigmoid_f(acc);
                const float x_u = (acc * sig) * inv_xm;
                const float d_xs = scale_dxs * (dy_ptr[c] - dot_u * x_u);
                const float d_acc = d_xs * sig * (1.0f + acc * (1.0f - sig));
                if (d_conv_b != nullptr) atomicAdd(d_conv_b + ch, d_acc);
                #pragma unroll 1
                for (int d = 0; d < K; ++d) {
                    const int td = t - d;
                    if (td >= 0 && (seg == nullptr || seg[bt_base + td] == seg_t)) {
                        const int64_t idx = (bt_base + td) * sm_dims[1] + ch;
                        const int64_t cw_i = ch * static_cast<int64_t>(K) + d;
                        atomicAdd(d_qkv_pre + idx, d_acc * conv_w[cw_i]);
                        atomicAdd(d_conv_w + cw_i, d_acc * v73_load_f32(qkv_pre, idx, dtype_code));
                    }
                }
            }
        } else {
            const int hv = slot - 2 * H_k;
            if (lane == 0) {
                const int64_t ab_i = bt * H_v + hv;
                const float a_in = a_proj[ab_i] + dt_bias[hv];
                const float a_sc = expf(A_log[hv]);
                const float dg = d_g_in[ab_i];
                const float da = dg * (-a_sc * v73_sigmoid_f(a_in));
                d_a_proj[ab_i] = da;
                atomicAdd(d_dt_bias + hv, da);
                atomicAdd(d_A_log + hv, dg * (-a_sc * v73_softplus_f(a_in)));
                const float bv = v73_sigmoid_f(b_proj[ab_i]);
                d_b_proj[ab_i] = d_beta_in[ab_i] * bv * (1.0f - bv);
            }
            const int64_t ch_off = 2ll * sm_dims[0] + static_cast<int64_t>(hv) * r_v;
            const float* dv_ptr = d_v_in + (bt * static_cast<int64_t>(H_v) + hv) * static_cast<int64_t>(r_v);
            const int64_t rv64 = static_cast<int64_t>(r_v);
            for (int64_t c = lane; c < rv64; c += 32ll) {
                const int64_t ch = ch_off + c;
                const float acc = v73_conv_acc_f32(qkv_pre, conv_w, conv_b, seg, bt_base, t, sm_dims[1], ch, K, dtype_code);
                const float sig = v73_sigmoid_f(acc);
                const float d_acc = dv_ptr[c] * sig * (1.0f + acc * (1.0f - sig));
                if (d_conv_b != nullptr) atomicAdd(d_conv_b + ch, d_acc);
                #pragma unroll 1
                for (int d = 0; d < K; ++d) {
                    const int td = t - d;
                    if (td >= 0 && (seg == nullptr || seg[bt_base + td] == seg_t)) {
                        const int64_t idx = (bt_base + td) * sm_dims[1] + ch;
                        const int64_t cw_i = ch * static_cast<int64_t>(K) + d;
                        atomicAdd(d_qkv_pre + idx, d_acc * conv_w[cw_i]);
                        atomicAdd(d_conv_w + cw_i, d_acc * v73_load_f32(qkv_pre, idx, dtype_code));
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73_rmsnorm_gated_fwd_bf16(
    const void* __restrict__ x,          // [N_rows, D]
    const void* __restrict__ z,          // [N_rows, D]
    const void* __restrict__ weight,     // [D]
    void* __restrict__ y_out,            // [N_rows, D]
    float* __restrict__ norm_stats_out,  // optional [N_rows, 2] -> (inv_scale, rstd_s)
    int64_t N_rows, int D, float eps, int unit_offset, int dtype_code, int w_dtype_code
) {
    __shared__ float sm_red[4];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    for (int64_t row = blockIdx.x; row < N_rows; row += gridDim.x) {
        const int64_t base = row * D;
        float rmax = 0.0f;
        for (int c = tid; c < D; c += 128) rmax = fmaxf(rmax, fabsf(v73_load_f32(x, base + c, dtype_code)));
        rmax = warp_allreduce_max_f(rmax);
        if (lane == 0) sm_red[wid] = rmax;
        __syncthreads();
        const float bmax = warp_allreduce_max_f((lane < 4) ? sm_red[lane] : 0.0f);
        const float inv_s = (isfin_f(bmax) && bmax > 1.0f) ? (1.0f / bmax) : 1.0f;
        __syncthreads();

        float sq = 0.0f;
        for (int c = tid; c < D; c += 128) {
            const float xs = v73_load_f32(x, base + c, dtype_code) * inv_s;
            sq += xs * xs;
        }
        sq = warp_allreduce_sum_f(sq);
        if (lane == 0) sm_red[wid] = sq;
        __syncthreads();
        const float rstd_s = rsqrtf(warp_allreduce_sum_f((lane < 4) ? sm_red[lane] : 0.0f) / static_cast<float>(D) + eps * inv_s * inv_s);
        if (tid == 0 && norm_stats_out != nullptr) {
            norm_stats_out[row * 2ll + 0] = inv_s;
            norm_stats_out[row * 2ll + 1] = rstd_s;
        }
        const float coeff = inv_s * rstd_s;
        for (int c = tid; c < D; c += 128) {
            const float xv = v73_load_f32(x, base + c, dtype_code) * coeff;
            const float wv = v73_load_f32(weight, c, w_dtype_code);
            const float g = (unit_offset != 0) ? (1.0f + wv) : wv;
            const float zv = v73_load_f32(z, base + c, dtype_code);
            v73_store_f32(y_out, base + c, (xv * g) * (zv * v73_sigmoid_f(zv)), dtype_code);
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73_rmsnorm_gated_bwd_bf16(
    const void* __restrict__ dy,         // [N_rows, D]
    const void* __restrict__ x,          // [N_rows, D]
    const void* __restrict__ z,          // [N_rows, D]
    const void* __restrict__ weight,     // [D]
    const float* __restrict__ norm_stats,// [N_rows, 2]
    void* __restrict__ dx_out,           // [N_rows, D]
    void* __restrict__ dz_out,           // [N_rows, D]
    float* __restrict__ dw_out,          // optional [D] zero-init
    int64_t N_rows, int D, int unit_offset, int dtype_code, int w_dtype_code
) {
    __shared__ float sm_red[4];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    for (int64_t row = blockIdx.x; row < N_rows; row += gridDim.x) {
        const int64_t base = row * D;
        const float coeff = norm_stats[row * 2ll + 0] * norm_stats[row * 2ll + 1];

        float dot_p = 0.0f;
        for (int c = tid; c < D; c += 128) {
            const float dyv = v73_load_f32(dy, base + c, dtype_code);
            const float xn = v73_load_f32(x, base + c, dtype_code) * coeff;
            const float wv = v73_load_f32(weight, c, w_dtype_code);
            const float g = (unit_offset != 0) ? (1.0f + wv) : wv;
            const float zv = v73_load_f32(z, base + c, dtype_code);
            const float sz = v73_sigmoid_f(zv);
            const float d_norm = (dyv * sz) * zv;
            dot_p += (d_norm * g) * xn;
            v73_store_f32(dz_out, base + c, (dyv * sz) * (xn * g) * (1.0f + zv * (1.0f - sz)), dtype_code);
            if (dw_out != nullptr) atomicAdd(dw_out + c, d_norm * xn);
        }
        dot_p = warp_allreduce_sum_f(dot_p);
        if (lane == 0) sm_red[wid] = dot_p;
        __syncthreads();
        const float mean_dot = warp_allreduce_sum_f((lane < 4) ? sm_red[lane] : 0.0f) / static_cast<float>(D);

        for (int c = tid; c < D; c += 128) {
            const float dyv = v73_load_f32(dy, base + c, dtype_code);
            const float xn = v73_load_f32(x, base + c, dtype_code) * coeff;
            const float wv = v73_load_f32(weight, c, w_dtype_code);
            const float g = (unit_offset != 0) ? (1.0f + wv) : wv;
            const float zv = v73_load_f32(z, base + c, dtype_code);
            const float sz = v73_sigmoid_f(zv);
            const float d_norm = (dyv * sz) * zv;
            v73_store_f32(dx_out, base + c, coeff * (d_norm * g - xn * mean_dot), dtype_code);
        }
        __syncthreads();
    }
}

// ============================================================================
// PILLAR 3: Fused Flash-Style Register-Resident paged_secant Attention (<= 64 regs)
// ============================================================================

__device__ __forceinline__ int v73_clamp_idx(int64_t v, int hi) {
    if (v <= 0ll) return 0;
    const int64_t h64 = static_cast<int64_t>(hi);
    return (v >= h64) ? hi : static_cast<int>(v);
}

__device__ __forceinline__ float v73_fmax_nan_prop(float a, float b) {
    return ((a != a) || (b != b)) ? (a + b) : fmaxf(a, b);
}

__device__ __forceinline__ float v73_scaled_dk_norm_warp(
    const void* __restrict__ k_in,
    const float* __restrict__ kb_ptr,
    int64_t kv_row,
    int d_h,
    int dtype_code,
    int lane,
    int& bad_flag
) {
    float dmax = 0.0f;
    int bad = 0;
    for (int c = lane; c < d_h; c += 32) {
        const float dkv = v73_load_f32(k_in, kv_row + c, dtype_code) - kb_ptr[c];
        if (!isfin_f(dkv)) bad = 1;
        else dmax = fmaxf(dmax, fabsf(dkv));
    }
    if (__any_sync(0xffffffffu, bad) != 0) {
        bad_flag = 1;
        return __int_as_float(0x7fc00000);
    }
    dmax = warp_allreduce_max_f(dmax);
    if (dmax <= 0.0f) return 0.0f;
    // Subnormal-safe scaling: lift dmax < 1e-20 by 2^100 so 1/dmax_u never overflows FP32!
    const float up = (dmax < 1.0e-20f) ? 1.2676506e30f : 1.0f;
    const float inv_dm = 1.0f / (dmax * up);
    float sq = 0.0f;
    for (int c = lane; c < d_h; c += 32) {
        const float dkv = ((v73_load_f32(k_in, kv_row + c, dtype_code) - kb_ptr[c]) * up) * inv_dm;
        sq += dkv * dkv;
    }
    return dmax * sqrtf(warp_allreduce_sum_f(sq));
}

extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73_paged_secant_summarize_fwd_bf16(
    const void* __restrict__ k_in,         // [B, T, H_kv, d_h]
    const void* __restrict__ v_in,         // [B, T, H_kv, d_h]
    const int64_t* __restrict__ page_tok,  // [B, N_p, P]
    const uint8_t* __restrict__ page_val,  // [B, N_p]
    float* __restrict__ kv_bar_sum,        // [B, H_kv, N_p, 2, d_h] (0=k_bar, 1=v_sum)
    float* __restrict__ r_k_out,           // [B, H_kv, N_p]
    int32_t* __restrict__ argmax_j_out,    // [B, H_kv, N_p]
    float* __restrict__ dkv_out,           // optional [B, H_kv, N_p, P, 2, d_h] (0=dk, 1=dv)
    int B, int T, int H_kv, int N_p, int P, int d_h, int dtype_code
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_p = static_cast<int64_t>(B) * H_kv * N_p;
    const float inv_p = 1.0f / static_cast<float>(P);

    for (int64_t gp = static_cast<int64_t>(blockIdx.x) * 4ll + wid;
         gp < total_p;
         gp += static_cast<int64_t>(gridDim.x) * 4ll) {
        const int p = static_cast<int>(gp % N_p);
        const int64_t bh = gp / N_p;
        const int b = static_cast<int>(bh / H_kv);
        const int h = static_cast<int>(bh - static_cast<int64_t>(b) * H_kv);
        const int64_t kb_base = (gp * 2ll) * d_h;
        const int64_t vs_base = kb_base + d_h;

        if (page_val[static_cast<int64_t>(b) * N_p + p] == 0u) {
            for (int c = lane; c < d_h; c += 32) {
                kv_bar_sum[kb_base + c] = 0.0f;
                kv_bar_sum[vs_base + c] = 0.0f;
            }
            if (lane == 0) { r_k_out[gp] = 0.0f; argmax_j_out[gp] = -1; }
            continue;
        }

        const int64_t pt_base = (static_cast<int64_t>(b) * N_p + p) * P;
        // B3: Device-side bounds guard on page_tok in [0, T)
        int tok_bad = 0;
        for (int j = lane; j < P; j += 32) {
            const int64_t tj = page_tok[pt_base + j];
            if (tj < 0ll || tj >= static_cast<int64_t>(T)) tok_bad = 1;
        }
        if (__any_sync(0xffffffffu, tok_bad) != 0) {
            for (int c = lane; c < d_h; c += 32) {
                kv_bar_sum[kb_base + c] = __int_as_float(0x7fc00000);
                kv_bar_sum[vs_base + c] = __int_as_float(0x7fc00000);
            }
            if (lane == 0) { r_k_out[gp] = __int_as_float(0x7fc00000); argmax_j_out[gp] = -1; }
            continue;
        }

        for (int c = lane; c < d_h; c += 32) {
            float ks = 0.0f, vs = 0.0f;
            for (int j = 0; j < P; ++j) {
                const int64_t kv_i = ((static_cast<int64_t>(b) * T + page_tok[pt_base + j]) * H_kv + h) * d_h + c;
                ks += v73_load_f32(k_in, kv_i, dtype_code);
                vs += v73_load_f32(v_in, kv_i, dtype_code);
            }
            kv_bar_sum[kb_base + c] = ks * inv_p;
            kv_bar_sum[vs_base + c] = vs;
        }
        __syncwarp();

        float r_max = -1.0f;
        int best_j = 0;
        int bad_pg = 0;
        for (int j = 0; j < P; ++j) {
            const int64_t kv_row = ((static_cast<int64_t>(b) * T + page_tok[pt_base + j]) * H_kv + h) * d_h;
            if (dkv_out != nullptr) {
                const int64_t dk_row = ((gp * P + j) * 2ll) * d_h;
                for (int c = lane; c < d_h; c += 32) {
                    dkv_out[dk_row + c] = v73_load_f32(k_in, kv_row + c, dtype_code) - kv_bar_sum[kb_base + c];
                    dkv_out[dk_row + d_h + c] = v73_load_f32(v_in, kv_row + c, dtype_code) - kv_bar_sum[vs_base + c] * inv_p;
                }
            }
            const float nrm = v73_scaled_dk_norm_warp(k_in, kv_bar_sum + kb_base, kv_row, d_h, dtype_code, lane, bad_pg);
            if (bad_pg == 0 && nrm > r_max) { r_max = nrm; best_j = j; }
        }
        if (lane == 0) {
            r_k_out[gp] = (bad_pg != 0) ? __int_as_float(0x7fc00000) : ((r_max > 0.0f) ? r_max : 0.0f);
            argmax_j_out[gp] = (bad_pg != 0) ? -1 : best_j;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73_paged_secant_summarize_bwd_bf16(
    const void* __restrict__ k_in,          // [B, T, H_kv, d_h]
    const int64_t* __restrict__ page_tok,   // [B, N_p, P]
    const uint8_t* __restrict__ page_val,   // [B, N_p]
    const float* __restrict__ kv_bar_sum,   // [B, H_kv, N_p, 2, d_h]
    const float* __restrict__ r_k_in,       // [B, H_kv, N_p]
    const int32_t* __restrict__ argmax_j,   // [B, H_kv, N_p]
    const float* __restrict__ d_kv_bar_sum, // [B, H_kv, N_p, 2, d_h]
    const float* __restrict__ d_r_k,        // [B, H_kv, N_p]
    const float* __restrict__ d_dkv_in,     // optional [B, H_kv, N_p, P, 2, d_h]
    float* __restrict__ dk_out,             // [B, T, H_kv, d_h] (accumulated in-place)
    float* __restrict__ dv_out,             // [B, T, H_kv, d_h] (accumulated in-place)
    int B, int T, int H_kv, int N_p, int P, int d_h, int dtype_code
) {
    // B10: Exact equal split of d_r_k across ALL tied tokens matching r_k_in (1/n_ties)!
    __shared__ uint8_t sm_tie[4 * 64];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_p = static_cast<int64_t>(B) * H_kv * N_p;
    const float inv_p = 1.0f / static_cast<float>(P);
    uint8_t* my_tie = sm_tie + wid * 64;

    for (int64_t gp = static_cast<int64_t>(blockIdx.x) * 4ll + wid;
         gp < total_p;
         gp += static_cast<int64_t>(gridDim.x) * 4ll) {
        const int p = static_cast<int>(gp % N_p);
        const int64_t bh = gp / N_p;
        const int b = static_cast<int>(bh / H_kv);
        const int h = static_cast<int>(bh - static_cast<int64_t>(b) * H_kv);
        if (page_val[static_cast<int64_t>(b) * N_p + p] == 0u) continue;

        const int64_t pt_base = (static_cast<int64_t>(b) * N_p + p) * P;
        // B3: Device-side bounds guard on page_tok in [0, T)
        int tok_bad = 0;
        for (int j = lane; j < P; j += 32) {
            const int64_t tj = page_tok[pt_base + j];
            if (tj < 0ll || tj >= static_cast<int64_t>(T)) tok_bad = 1;
        }
        if (__any_sync(0xffffffffu, tok_bad) != 0) continue;

        const int64_t kb_base = (gp * 2ll) * d_h;
        const int64_t vs_base = kb_base + d_h;
        const int best_j = argmax_j[gp];
        const float rk_v = r_k_in[gp];
        int n_ties = 0;
        if (rk_v > 0.0f && isfin_f(rk_v)) {
            int bad_pg = 0;
            for (int j = 0; j < P; ++j) {
                const int64_t kv_row = ((static_cast<int64_t>(b) * T + page_tok[pt_base + j]) * H_kv + h) * d_h;
                const float nrm = v73_scaled_dk_norm_warp(k_in, kv_bar_sum + kb_base, kv_row, d_h, dtype_code, lane, bad_pg);
                const uint8_t is_t = (bad_pg == 0 && nrm == rk_v) ? 1u : 0u;
                if (is_t != 0u) n_ties += 1;
                if (lane == 0 && j < 64) my_tie[j] = is_t;
            }
            __syncwarp();
        }
        const bool use_ties = (n_ties > 0 && P <= 64);
        // B10: Unit-vector factorization eliminates FP32 overflow on subnormal r_k (e.g. r_k=1e-42, d_r_k=1e35)!
        const float up_r = (rk_v > 0.0f && rk_v < 1.0e-20f) ? 1.2676506e30f
            : ((rk_v > 1.0e20f) ? 7.8886091e-31f : 1.0f);
        const float inv_rk_s = (rk_v > 0.0f && isfin_f(rk_v)) ? (1.0f / (rk_v * up_r)) : 0.0f;
        const float drk_each = (inv_rk_s > 0.0f && (use_ties || (best_j >= 0 && best_j < P)))
            ? (d_r_k[gp] / static_cast<float>(use_ties ? n_ties : 1))
            : 0.0f;

        for (int c = lane; c < d_h; c += 32) {
            const float kb_c = kv_bar_sum[kb_base + c];
            float sum_ddk = 0.0f, sum_ddv = 0.0f, sum_drad = 0.0f;
            for (int j = 0; j < P; ++j) {
                if (d_dkv_in != nullptr) {
                    const int64_t drow = ((gp * P + j) * 2ll) * d_h;
                    sum_ddk += d_dkv_in[drow + c];
                    sum_ddv += d_dkv_in[drow + d_h + c];
                }
                if (drk_each != 0.0f && (use_ties ? (my_tie[j] != 0u) : (j == best_j))) {
                    const int64_t kv_i = ((static_cast<int64_t>(b) * T + page_tok[pt_base + j]) * H_kv + h) * d_h + c;
                    // B10: Center BEFORE scaling so large constant coordinates (e.g. k=2^30, r_k=1e-40) never overflow k*up_r!
                    const float dk_unit = ((v73_load_f32(k_in, kv_i, dtype_code) - kb_c) * up_r) * inv_rk_s;
                    sum_drad += drk_each * dk_unit;
                }
            }
            const float dk_mean = (d_kv_bar_sum[kb_base + c] - sum_ddk - sum_drad) * inv_p;
            const float dv_base = d_kv_bar_sum[vs_base + c] - sum_ddv * inv_p;

            for (int j = 0; j < P; ++j) {
                const int64_t kv_i = ((static_cast<int64_t>(b) * T + page_tok[pt_base + j]) * H_kv + h) * d_h + c;
                float gk = dk_mean;
                if (drk_each != 0.0f && (use_ties ? (my_tie[j] != 0u) : (j == best_j))) {
                    const float dk_unit = ((v73_load_f32(k_in, kv_i, dtype_code) - kb_c) * up_r) * inv_rk_s;
                    gk += drk_each * dk_unit;
                }
                float gv = dv_base;
                if (d_dkv_in != nullptr) {
                    const int64_t drow = ((gp * P + j) * 2ll) * d_h;
                    gk += d_dkv_in[drow + c];
                    gv += d_dkv_in[drow + d_h + c];
                }
                atomicAdd(dk_out + kv_i, gk);
                atomicAdd(dv_out + kv_i, gv);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73_paged_secant_flash_fwd_bf16(
    const void* __restrict__ q_in,          // [B, T, H_q, d_h]
    const void* __restrict__ k_in,          // [B, T, H_kv, d_h]
    const void* __restrict__ v_in,          // [B, T, H_kv, d_h]
    const void* __restrict__ gate_in,       // optional [B, T, H_q, d_h]
    const int64_t* __restrict__ meta_bt,    // [B, T, 3] -> (rem_end, page_start, page_end)
    const float* __restrict__ kv_bar_sum,   // optional [B, H_kv, N_p, 2, d_h]
    const float* __restrict__ r_k,          // optional [B, H_kv, N_p]
    const float* __restrict__ u_kv,         // optional [B, H_kv, N_p, r_eff, 2, d_h] (0=uk, 1=uv)
    void* __restrict__ y_out,               // [B, T, H_q, d_h]
    float* __restrict__ o_pre_out,          // optional [B, T, H_q, d_h]
    float* __restrict__ ml_out,             // optional [B, H_q, T, 2] -> (m, l)
    int B, int T, int H_q, int H_kv, int d_h, int N_p, int P, int r_eff, float q_scale, int dtype_code
) {
    // Bank-conflict-free 8 KB SMEM staging; 2D grid (blockIdx.x -> T, blockIdx.y -> B*H_q) = ZERO 64-bit div!
    __shared__ float sm_q[4 * 256];
    __shared__ float sm_o[4 * 256];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bhq = blockIdx.y;
    if (bhq >= B * H_q) return;
    const int b = bhq / H_q;
    const int hq = bhq - b * H_q;
    const int hkv = hq / (H_q / H_kv);
    const int sm_off = wid * 256;

    for (int64_t t64 = static_cast<int64_t>(blockIdx.x) * 4ll + wid;
         t64 < static_cast<int64_t>(T);
         t64 += static_cast<int64_t>(gridDim.x) * 4ll) {
        const int t = static_cast<int>(t64);
        const int64_t gq = static_cast<int64_t>(bhq) * T + t64;

        float q_norm = 0.0f;
        int bad_q = 0;
        {
            const int64_t q_row = ((static_cast<int64_t>(b) * T + t) * H_q + hq) * d_h;
            float qmax = 0.0f;
            for (int c = lane; c < d_h; c += 32) {
                const float qv = v73_load_f32(q_in, q_row + c, dtype_code) * q_scale;
                sm_q[sm_off + c] = qv;
                sm_o[sm_off + c] = 0.0f;
                if (!isfin_f(qv)) bad_q = 1;
                else qmax = fmaxf(qmax, fabsf(qv));
            }
            bad_q = (__any_sync(0xffffffffu, bad_q) != 0) ? 1 : 0;
            qmax = warp_allreduce_max_f(qmax);
            if (bad_q != 0) {
                q_norm = __int_as_float(0x7fc00000);
            } else if (qmax > 0.0f) {
                const float up = (qmax < 1.0e-20f) ? 1.2676506e30f : 1.0f;
                const float inv_qm = 1.0f / (qmax * up);
                float sq = 0.0f;
                for (int c = lane; c < d_h; c += 32) {
                    const float qs = (sm_q[sm_off + c] * up) * inv_qm;
                    sq += qs * qs;
                }
                q_norm = qmax * sqrtf(warp_allreduce_sum_f(sq));
            }
        }

        float m_run = -3.4028234663852886e+38f;
        float l_run = 0.0f;

        // Loop A: Exact local window j in [rem_end, t] (B3 bounds guard!)
        const int64_t mi = (static_cast<int64_t>(b) * T + t) * 3ll;
        const int64_t j0_raw = meta_bt[mi + 0];
        const int j0 = (j0_raw < 0ll) ? 0 : ((j0_raw > static_cast<int64_t>(t)) ? t : static_cast<int>(j0_raw));
        for (int j = j0; j <= t; ++j) {
            const int64_t kv_row = ((static_cast<int64_t>(b) * T + j) * H_kv + hkv) * d_h;
            float s_p = 0.0f;
            for (int c = lane; c < d_h; c += 32) s_p += sm_q[sm_off + c] * v73_load_f32(k_in, kv_row + c, dtype_code);
            const float s = warp_allreduce_sum_f(s_p);
            const float m_new = v73_fmax_nan_prop(m_run, s);
            const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
            const float w = expf(s - m_new);
            l_run = l_run * alpha + w;
            m_run = m_new;
            for (int c = lane; c < d_h; c += 32) {
                sm_o[sm_off + c] = sm_o[sm_off + c] * alpha + w * v73_load_f32(v_in, kv_row + c, dtype_code);
            }
        }

        // Loop B: Remote coarse pages p in [page_start, page_end) (B3 bounds guard!)
        if (N_p > 0 && kv_bar_sum != nullptr) {
            const int64_t p0_raw = meta_bt[mi + 1];
            const int64_t p1_raw = meta_bt[mi + 2];
            const int p0 = (p0_raw < 0ll) ? 0 : ((p0_raw > static_cast<int64_t>(N_p)) ? N_p : static_cast<int>(p0_raw));
            const int p1 = (p1_raw < static_cast<int64_t>(p0)) ? p0 : ((p1_raw > static_cast<int64_t>(N_p)) ? N_p : static_cast<int>(p1_raw));
            for (int p = p0; p < p1; ++p) {
                const int64_t gp = (static_cast<int64_t>(b) * H_kv + hkv) * N_p + p;
                const int64_t kb_row = (gp * 2ll) * d_h;
                float sb_p = 0.0f;
                for (int c = lane; c < d_h; c += 32) sb_p += sm_q[sm_off + c] * kv_bar_sum[kb_row + c];
                const float s_bar = warp_allreduce_sum_f(sb_p);
                const float delta = q_norm * r_k[gp];
                const float hi = s_bar + delta;
                const float m_new = v73_fmax_nan_prop(m_run, hi);
                const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
                const float e_hi = expf(hi - m_new);
                const float e_m2d = expf(-2.0f * delta);
                const float u_c = e_hi * 0.5f * (1.0f + e_m2d);
                const float two_d = 2.0f * delta;
                const float d2 = delta * delta;
                const float slope = (two_d > 0.1f)
                    ? ((1.0f - e_m2d) / two_d)
                    : (1.0f - delta + d2 * ((2.0f / 3.0f) - delta * ((1.0f / 3.0f) - delta * ((2.0f / 15.0f) - delta * (2.0f / 45.0f)))));
                const float b_c = e_hi * slope;
                l_run = l_run * alpha + static_cast<float>(P) * u_c;
                m_run = m_new;
                for (int c = lane; c < d_h; c += 32) sm_o[sm_off + c] = sm_o[sm_off + c] * alpha + u_c * kv_bar_sum[kb_row + d_h + c];
                if (r_eff > 0 && u_kv != nullptr) {
                    for (int rr = 0; rr < r_eff; ++rr) {
                        const int64_t uk_row = ((gp * r_eff + rr) * 2ll) * d_h;
                        float dot_p = 0.0f;
                        for (int c = lane; c < d_h; c += 32) dot_p += sm_q[sm_off + c] * u_kv[uk_row + c];
                        const float coef = b_c * warp_allreduce_sum_f(dot_p);
                        for (int c = lane; c < d_h; c += 32) sm_o[sm_off + c] += coef * u_kv[uk_row + d_h + c];
                    }
                }
            }
        }

        const bool q_ok = (bad_q == 0) && isfin_f(m_run) && isfin_f(l_run) && (l_run > 0.0f);
        const float inv_l = q_ok ? (1.0f / l_run) : __int_as_float(0x7fc00000);
        if (lane == 0 && ml_out != nullptr) {
            ml_out[gq * 2ll + 0] = q_ok ? m_run : __int_as_float(0x7fc00000);
            ml_out[gq * 2ll + 1] = q_ok ? l_run : __int_as_float(0x7fc00000);
        }
        const int64_t q_row = ((static_cast<int64_t>(b) * T + t) * H_q + hq) * d_h;
        for (int c = lane; c < d_h; c += 32) {
            const float o_pre = q_ok ? (sm_o[sm_off + c] * inv_l) : __int_as_float(0x7fc00000);
            if (o_pre_out != nullptr) o_pre_out[q_row + c] = o_pre;
            const float yv = (gate_in != nullptr)
                ? (o_pre * v73_sigmoid_f(v73_load_f32(gate_in, q_row + c, dtype_code)))
                : o_pre;
            v73_store_f32(y_out, q_row + c, yv, dtype_code);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73_paged_secant_flash_bwd_bf16(
    const void* __restrict__ dy_in,         // [B, T, H_q, d_h]
    const void* __restrict__ q_in,          // [B, T, H_q, d_h]
    const void* __restrict__ k_in,          // [B, T, H_kv, d_h]
    const void* __restrict__ v_in,          // [B, T, H_kv, d_h]
    const void* __restrict__ gate_in,       // optional [B, T, H_q, d_h]
    const float* __restrict__ o_pre_in,     // [B, T, H_q, d_h]
    const float* __restrict__ ml_in,        // [B, H_q, T, 2]
    const int64_t* __restrict__ meta_bt,    // [B, T, 3]
    const float* __restrict__ kv_bar_sum,   // optional [B, H_kv, N_p, 2, d_h]
    const float* __restrict__ r_k,          // optional [B, H_kv, N_p]
    const float* __restrict__ u_kv,         // optional [B, H_kv, N_p, r_eff, 2, d_h]
    float* __restrict__ dq_out,             // [B, T, H_q, d_h]
    float* __restrict__ dk_out,             // [B, T, H_kv, d_h] zero-init
    float* __restrict__ dv_out,             // [B, T, H_kv, d_h] zero-init
    float* __restrict__ dgate_out,          // optional [B, T, H_q, d_h]
    float* __restrict__ dkv_bar_sum_out,    // optional [B, H_kv, N_p, 2, d_h] zero-init
    float* __restrict__ dr_k_out,           // optional [B, H_kv, N_p] zero-init
    float* __restrict__ du_kv_out,          // optional [B, H_kv, N_p, r_eff, 2, d_h] zero-init
    int B, int T, int H_q, int H_kv, int d_h, int N_p, int P, int r_eff, float q_scale, int dtype_code
) {
    // Bank-conflict-free 12 KB SMEM staging + block-invariant SMEM indices -> <= 64 regs, 0 spills on sm_89 & sm_75!
    __shared__ float sm_q[4 * 256];
    __shared__ float sm_dn[4 * 256];
    __shared__ float sm_dq[4 * 256];
    __shared__ float sm_sc[4 * 8];
    __shared__ int sm_bh[3];      // [0]=b, [1]=hq, [2]=hkv
    __shared__ int64_t sm_i64[2]; // [0]=b*T, [1]=(b*H_kv+hkv)*N_p

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (blockIdx.y >= static_cast<unsigned int>(B * H_q)) return;
    if (threadIdx.x == 0) {
        const int bhq = static_cast<int>(blockIdx.y);
        const int b_i = bhq / H_q;
        const int hq_i = bhq - b_i * H_q;
        const int hkv_i = hq_i / (H_q / H_kv);
        sm_bh[0] = b_i;
        sm_bh[1] = hq_i;
        sm_bh[2] = hkv_i;
        sm_i64[0] = static_cast<int64_t>(b_i) * T;
        sm_i64[1] = (static_cast<int64_t>(b_i) * H_kv + hkv_i) * N_p;
    }
    __syncthreads();

    for (int64_t t64 = static_cast<int64_t>(blockIdx.x) * 4ll + wid;
         t64 < static_cast<int64_t>(T);
         t64 += static_cast<int64_t>(gridDim.x) * 4ll) {
        const int t = static_cast<int>(t64);
        // Prologue: stage q_sc & dn in SMEM, write dgate_out, save (m_val, D_t, q_norm, d_qnorm=0) in sm_sc
        {
            const int sm_off = wid << 8;
            const int sc_off = wid << 3;
            const int64_t gq = static_cast<int64_t>(blockIdx.y) * T + t;
            const int64_t q_row = ((sm_i64[0] + t) * H_q + sm_bh[1]) * d_h;
            const float l_val = ml_in[gq * 2ll + 1];
            const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            float D_part = 0.0f;
            for (int c = lane; c < d_h; c += 32) {
                sm_q[sm_off + c] = v73_load_f32(q_in, q_row + c, dtype_code) * q_scale;
                sm_dq[sm_off + c] = 0.0f;
                const float dyv = v73_load_f32(dy_in, q_row + c, dtype_code);
                const float op = o_pre_in[q_row + c];
                float d_op = dyv;
                if (gate_in != nullptr) {
                    const float sg = v73_sigmoid_f(v73_load_f32(gate_in, q_row + c, dtype_code));
                    d_op = dyv * sg;
                    if (dgate_out != nullptr) dgate_out[q_row + c] = dyv * op * sg * (1.0f - sg);
                }
                const float dn = d_op * inv_l;
                sm_dn[sm_off + c] = dn;
                D_part += dn * op;
            }
            const float D_t = warp_allreduce_sum_f(D_part);
            float qmax = 0.0f;
            int bad_q = 0;
            for (int c = lane; c < d_h; c += 32) {
                const float qv = sm_q[sm_off + c];
                if (!isfin_f(qv)) bad_q = 1;
                else qmax = fmaxf(qmax, fabsf(qv));
            }
            bad_q = (__any_sync(0xffffffffu, bad_q) != 0) ? 1 : 0;
            qmax = warp_allreduce_max_f(qmax);
            float q_norm = 0.0f;
            if (bad_q != 0) {
                q_norm = __int_as_float(0x7fc00000);
            } else if (qmax > 0.0f) {
                const float up = (qmax < 1.0e-20f) ? 1.2676506e30f : 1.0f;
                const float inv_qm = 1.0f / (qmax * up);
                float sq = 0.0f;
                for (int c = lane; c < d_h; c += 32) {
                    const float qs = (sm_q[sm_off + c] * up) * inv_qm;
                    sq += qs * qs;
                }
                q_norm = qmax * sqrtf(warp_allreduce_sum_f(sq));
            }
            if (lane == 0) {
                sm_sc[sc_off + 0] = ml_in[gq * 2ll + 0];
                sm_sc[sc_off + 1] = D_t;
                sm_sc[sc_off + 2] = q_norm;
                sm_sc[sc_off + 3] = 0.0f;
            }
            __syncwarp();
        }

        // Loop A: Local window backward (B3 bounds guard!)
        {
            const int sm_off = wid << 8;
            const int sc_off = wid << 3;
            const int j0 = v73_clamp_idx(meta_bt[(sm_i64[0] + t) * 3ll + 0], t);
            for (int j = j0; j <= t; ++j) {
                const int64_t kv_row = ((sm_i64[0] + j) * H_kv + sm_bh[2]) * d_h;
                float s_p = 0.0f, dv_p = 0.0f;
                for (int c = lane; c < d_h; c += 32) {
                    s_p += sm_q[sm_off + c] * v73_load_f32(k_in, kv_row + c, dtype_code);
                    dv_p += sm_dn[sm_off + c] * v73_load_f32(v_in, kv_row + c, dtype_code);
                }
                const float w = __expf(warp_allreduce_sum_f(s_p) - sm_sc[sc_off + 0]);
                const float ds = w * (warp_allreduce_sum_f(dv_p) - sm_sc[sc_off + 1]);
                for (int c = lane; c < d_h; c += 32) {
                    sm_dq[sm_off + c] += ds * v73_load_f32(k_in, kv_row + c, dtype_code);
                    atomicAdd(dk_out + kv_row + c, ds * sm_q[sm_off + c]);
                    atomicAdd(dv_out + kv_row + c, w * sm_dn[sm_off + c]);
                }
            }
        }

        // Loop B: Remote coarse pages backward (B3 bounds guard!)
        if (N_p > 0 && kv_bar_sum != nullptr) {
            const int sm_off = wid << 8;
            const int sc_off = wid << 3;
            const int64_t mi = (sm_i64[0] + t) * 3ll;
            const int p0 = v73_clamp_idx(meta_bt[mi + 1], N_p);
            const int p1 = v73_clamp_idx(meta_bt[mi + 2], N_p);
            for (int p = p0; p < p1; ++p) {
                const int64_t gp = sm_i64[1] + p;
                {
                    const int64_t kb_row = (gp * 2ll) * d_h;
                    float sb_p = 0.0f, dv_p = 0.0f;
                    for (int c = lane; c < d_h; c += 32) {
                        sb_p += sm_q[sm_off + c] * kv_bar_sum[kb_row + c];
                        dv_p += sm_dn[sm_off + c] * kv_bar_sum[kb_row + d_h + c];
                    }
                    const float s_bar = warp_allreduce_sum_f(sb_p);
                    const float d_uc = warp_allreduce_sum_f(dv_p) - static_cast<float>(P) * sm_sc[sc_off + 1];
                    const float delta = sm_sc[sc_off + 2] * r_k[gp];
                    const float e_hi = __expf(s_bar + delta - sm_sc[sc_off + 0]);
                    const float two_d = 2.0f * delta;
                    const float d2 = delta * delta;
                    const float slope = (two_d > 0.1f)
                        ? ((1.0f - __expf(-two_d)) / two_d)
                        : (1.0f - delta + d2 * ((2.0f / 3.0f) - delta * ((1.0f / 3.0f) - delta * ((2.0f / 15.0f) - delta * (2.0f / 45.0f)))));
                    if (lane == 0) {
                        sm_sc[sc_off + 4] = s_bar;
                        sm_sc[sc_off + 5] = d_uc;
                        sm_sc[sc_off + 6] = 0.0f;
                        sm_sc[sc_off + 7] = e_hi * slope;
                    }
                    __syncwarp();
                }

                if (r_eff > 0 && u_kv != nullptr) {
                    const float b_c = sm_sc[sc_off + 7];
                    float d_bc = 0.0f;
                    for (int rr = 0; rr < r_eff; ++rr) {
                        const int64_t uk_row = ((gp * r_eff + rr) * 2ll) * d_h;
                        float qk_p = 0.0f, duv_p = 0.0f;
                        for (int c = lane; c < d_h; c += 32) {
                            qk_p += sm_q[sm_off + c] * u_kv[uk_row + c];
                            duv_p += sm_dn[sm_off + c] * u_kv[uk_row + d_h + c];
                        }
                        const float qk_v = warp_allreduce_sum_f(qk_p);
                        const float duv_v = warp_allreduce_sum_f(duv_p);
                        d_bc += qk_v * duv_v;
                        const float coef_k = b_c * duv_v;
                        const float coef_v = b_c * qk_v;
                        for (int c = lane; c < d_h; c += 32) {
                            sm_dq[sm_off + c] += coef_k * u_kv[uk_row + c];
                            if (du_kv_out != nullptr) {
                                atomicAdd(du_kv_out + uk_row + c, coef_k * sm_q[sm_off + c]);
                                atomicAdd(du_kv_out + uk_row + d_h + c, coef_v * sm_dn[sm_off + c]);
                            }
                        }
                    }
                    if (lane == 0) sm_sc[sc_off + 6] = d_bc;
                    __syncwarp();
                }

                {
                    const float rk_v = r_k[gp];
                    const float delta = sm_sc[sc_off + 2] * rk_v;
                    const float e_hi = __expf(sm_sc[sc_off + 4] + delta - sm_sc[sc_off + 0]);
                    const float e_m2d = __expf(-2.0f * delta);
                    const float u_c = e_hi * 0.5f * (1.0f + e_m2d);
                    const float b_c = sm_sc[sc_off + 7];
                    const float du_dd = e_hi * 0.5f * (1.0f - e_m2d);
                    const float db_dd = (delta > 0.15f)
                        ? ((u_c - b_c) / delta)
                        : (e_hi * delta * ((1.0f / 3.0f) - delta * ((1.0f / 3.0f) - delta * ((1.0f / 5.0f) - delta * ((4.0f / 45.0f) - delta * (2.0f / 63.0f))))));
                    const float d_uc = sm_sc[sc_off + 5];
                    const float d_bc = sm_sc[sc_off + 6];
                    const float d_sbar = d_uc * u_c + d_bc * b_c;
                    const float d_delta = d_uc * du_dd + d_bc * db_dd;
                    if (lane == 0) {
                        sm_sc[sc_off + 3] += d_delta * rk_v;
                        if (dr_k_out != nullptr) atomicAdd(dr_k_out + gp, d_delta * sm_sc[sc_off + 2]);
                    }
                    const int64_t kb_row = (gp * 2ll) * d_h;
                    for (int c = lane; c < d_h; c += 32) {
                        sm_dq[sm_off + c] += d_sbar * kv_bar_sum[kb_row + c];
                        if (dkv_bar_sum_out != nullptr) {
                            atomicAdd(dkv_bar_sum_out + kb_row + c, d_sbar * sm_q[sm_off + c]);
                            atomicAdd(dkv_bar_sum_out + kb_row + d_h + c, u_c * sm_dn[sm_off + c]);
                        }
                    }
                }
            }
        }

        __syncwarp();
        {
            const int sm_off = wid << 8;
            const int sc_off = wid << 3;
            // New-2: Unit-vector factorization (sm_q[c] / q_norm) eliminates FP32 overflow at ||q||=1e-40, r_k=1e38!
            const float q_norm = sm_sc[sc_off + 2];
            const float up_q = (q_norm > 0.0f && q_norm < 1.0e-20f) ? 1.2676506e30f
                : ((q_norm > 1.0e20f) ? 7.8886091e-31f : 1.0f);
            const float inv_qn_s = (q_norm > 0.0f && isfin_f(q_norm)) ? (1.0f / (q_norm * up_q)) : 0.0f;
            const float dqn_sc = (inv_qn_s > 0.0f) ? (sm_sc[sc_off + 3] * q_scale) : 0.0f;
            const int64_t q_row = ((sm_i64[0] + t) * H_q + sm_bh[1]) * d_h;
            for (int c = lane; c < d_h; c += 32) {
                const float q_unit = (sm_q[sm_off + c] * up_q) * inv_qn_s;
                dq_out[q_row + c] = sm_dq[sm_off + c] * q_scale + dqn_sc * q_unit;
            }
        }
    }
}


}  // namespace chord_v70_mk
"""


# ============================================================================
# SECTION 2: Strict ATen / PyBind11 Host Wrappers (CUDA 12.x/13.x & C++20 Safe)
# ============================================================================

_V70_CUDA_BINDINGS_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

namespace {

inline void check_plain_cuda(const torch::Tensor& t, const char* name, int expected_dim = -1) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(!t.is_conj() && !t.is_neg(), name, " must not be conjugated or negated");
    if (expected_dim >= 0) {
        TORCH_CHECK(t.dim() == expected_dim, name, " must have dim=", expected_dim, ", got ", t.dim());
    }
}

inline void check_writable_cuda(const torch::Tensor& t, const char* name, int expected_dim = -1) {
    check_plain_cuda(t, name, expected_dim);
    TORCH_CHECK(!t.is_inference(), name, " must not be an inference tensor");
    if (t.numel() > 1) {
        std::vector<std::pair<int64_t, int64_t>> dims;
        for (int64_t d = 0; d < t.dim(); ++d) {
            const int64_t sz = t.size(d);
            const int64_t st = std::abs(t.stride(d));
            if (sz > 1) {
                TORCH_CHECK(st > 0, name, " has zero-stride internal overlap");
                dims.push_back({st, sz});
            }
        }
        std::sort(dims.begin(), dims.end());
        int64_t max_off = 0;
        for (const auto& pr : dims) {
            TORCH_CHECK(pr.first > max_off, name, " has internal memory overlap");
            max_off += (pr.second - 1) * pr.first;
        }
    }
}

inline void check_no_overlap(const torch::Tensor& a, const torch::Tensor& b, const char* na, const char* nb) {
    if (a.numel() == 0 || b.numel() == 0) return;
    if (a.device() != b.device()) return;
    auto span_of = [](const torch::Tensor& t) -> std::pair<uintptr_t, uintptr_t> {
        const uintptr_t base = reinterpret_cast<uintptr_t>(t.data_ptr());
        const int64_t es = static_cast<int64_t>(t.element_size());
        int64_t min_off = 0;
        int64_t max_off = 0;
        for (int64_t d = 0; d < t.dim(); ++d) {
            const int64_t sz = t.size(d);
            if (sz > 1) {
                const int64_t sp = (sz - 1) * t.stride(d);
                if (sp < 0) min_off += sp;
                else max_off += sp;
            }
        }
        return {base + static_cast<uintptr_t>(min_off * es), base + static_cast<uintptr_t>((max_off + 1) * es)};
    };
    const auto sa = span_of(a);
    const auto sb = span_of(b);
    TORCH_CHECK(sa.second <= sb.first || sb.second <= sa.first, "Writable buffer ", na, " must not alias ", nb);
}

inline int ceil_div_i(int a, int b) {
    return (a + b - 1) / b;
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> v70_clos3_b2_matvec_binding(
    torch::Tensor b3_g,
    torch::Tensor b1_s,
    torch::Tensor x_var,
    c10::optional<torch::Tensor> col_scale_opt,
    bool compute_norm_sq
) {
    check_plain_cuda(b3_g, "b3_g", 3);
    check_plain_cuda(b1_s, "b1_s", 3);
    check_plain_cuda(x_var, "x_var", 3);
    TORCH_CHECK(b3_g.device() == b1_s.device() && b3_g.device() == x_var.device(), "Device mismatch");
    const auto dt = b3_g.scalar_type();
    TORCH_CHECK(dt == torch::kFloat32 || dt == torch::kFloat64, "Expected float32 or float64");
    TORCH_CHECK(b1_s.scalar_type() == dt && x_var.scalar_type() == dt, "Dtype mismatch");

    const int b = static_cast<int>(b3_g.size(0));
    const int m_out = static_cast<int>(b3_g.size(1));
    const int a_mid = static_cast<int>(b3_g.size(2));
    const int m_in = static_cast<int>(b1_s.size(2));
    TORCH_CHECK(b1_s.size(0) == b && b1_s.size(1) == a_mid, "b1_s shape mismatch");
    TORCH_CHECK(x_var.size(0) == a_mid && x_var.size(1) == b && x_var.size(2) == b, "x_var shape mismatch");

    c10::cuda::CUDAGuard guard(b3_g.device());
    auto y = torch::empty({m_out, m_in}, b3_g.options());
    auto nsq = torch::zeros({1}, b3_g.options().dtype(torch::kFloat64));

    if (col_scale_opt.has_value()) {
        check_plain_cuda(*col_scale_opt, "col_scale", 3);
        TORCH_CHECK(col_scale_opt->device() == b3_g.device() && col_scale_opt->scalar_type() == dt, "col_scale device/dtype mismatch");
        TORCH_CHECK(col_scale_opt->sizes() == x_var.sizes(), "col_scale shape mismatch");
    }

    if (m_out == 0 || m_in == 0 || b == 0 || a_mid == 0) {
        y.zero_();
        return std::make_tuple(y, nsq);
    }

    dim3 blk(16, 16);
    dim3 grd(ceil_div_i(m_in, 16), ceil_div_i(m_out, 16));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    double* nsq_ptr = compute_norm_sq ? nsq.data_ptr<double>() : nullptr;

    if (dt == torch::kFloat32) {
        const float* cs = col_scale_opt.has_value() ? col_scale_opt->data_ptr<float>() : nullptr;
        chord_v70_mk::chord_v70_clos3_b2_matvec_f32<<<grd, blk, 0, stream>>>(
            b3_g.data_ptr<float>(), b1_s.data_ptr<float>(), x_var.data_ptr<float>(),
            cs, y.data_ptr<float>(), nsq_ptr, b, m_out, a_mid, m_in
        );
    } else {
        const double* cs = col_scale_opt.has_value() ? col_scale_opt->data_ptr<double>() : nullptr;
        chord_v70_mk::chord_v70_clos3_b2_matvec_f64<<<grd, blk, 0, stream>>>(
            b3_g.data_ptr<double>(), b1_s.data_ptr<double>(), x_var.data_ptr<double>(),
            cs, y.data_ptr<double>(), nsq_ptr, b, m_out, a_mid, m_in
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(y, nsq);
}

std::tuple<torch::Tensor, torch::Tensor> v70_clos3_b2_rmatvec_binding(
    torch::Tensor b3_g,
    torch::Tensor b1_s,
    torch::Tensor u_mat,
    c10::optional<torch::Tensor> col_scale_opt,
    bool compute_norm_sq
) {
    check_plain_cuda(b3_g, "b3_g", 3);
    check_plain_cuda(b1_s, "b1_s", 3);
    check_plain_cuda(u_mat, "u_mat", 2);
    TORCH_CHECK(b3_g.device() == b1_s.device() && b3_g.device() == u_mat.device(), "Device mismatch");
    const auto dt = b3_g.scalar_type();
    TORCH_CHECK(dt == torch::kFloat32 || dt == torch::kFloat64, "Expected float32 or float64");
    TORCH_CHECK(b1_s.scalar_type() == dt && u_mat.scalar_type() == dt, "Dtype mismatch");

    const int b = static_cast<int>(b3_g.size(0));
    const int m_out = static_cast<int>(b3_g.size(1));
    const int a_mid = static_cast<int>(b3_g.size(2));
    const int m_in = static_cast<int>(b1_s.size(2));
    TORCH_CHECK(b1_s.size(0) == b && b1_s.size(1) == a_mid, "b1_s shape mismatch");
    TORCH_CHECK(u_mat.size(0) == m_out && u_mat.size(1) == m_in, "u_mat shape mismatch");

    c10::cuda::CUDAGuard guard(b3_g.device());
    auto out = torch::empty({a_mid, b, b}, b3_g.options());
    auto nsq = torch::zeros({1}, b3_g.options().dtype(torch::kFloat64));

    if (col_scale_opt.has_value()) {
        check_plain_cuda(*col_scale_opt, "col_scale", 3);
        TORCH_CHECK(col_scale_opt->device() == b3_g.device() && col_scale_opt->scalar_type() == dt, "col_scale device/dtype mismatch");
        TORCH_CHECK(col_scale_opt->sizes() == out.sizes(), "col_scale shape mismatch");
    }

    if (m_out == 0 || m_in == 0 || b == 0 || a_mid == 0) {
        out.zero_();
        return std::make_tuple(out, nsq);
    }

    dim3 blk(16, 16);
    dim3 grd(ceil_div_i(b, 16), ceil_div_i(b, 16), std::min(a_mid, 65535));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    double* nsq_ptr = compute_norm_sq ? nsq.data_ptr<double>() : nullptr;

    if (dt == torch::kFloat32) {
        const float* cs = col_scale_opt.has_value() ? col_scale_opt->data_ptr<float>() : nullptr;
        chord_v70_mk::chord_v70_clos3_b2_rmatvec_f32<<<grd, blk, 0, stream>>>(
            b3_g.data_ptr<float>(), b1_s.data_ptr<float>(), u_mat.data_ptr<float>(),
            cs, out.data_ptr<float>(), nsq_ptr, b, m_out, a_mid, m_in
        );
    } else {
        const double* cs = col_scale_opt.has_value() ? col_scale_opt->data_ptr<double>() : nullptr;
        chord_v70_mk::chord_v70_clos3_b2_rmatvec_f64<<<grd, blk, 0, stream>>>(
            b3_g.data_ptr<double>(), b1_s.data_ptr<double>(), u_mat.data_ptr<double>(),
            cs, out.data_ptr<double>(), nsq_ptr, b, m_out, a_mid, m_in
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(out, nsq);
}

torch::Tensor v70_clos3_b3_matvec_binding(
    torch::Tensor gl_blk,
    torch::Tensor y_s,
    torch::Tensor x_var
) {
    check_plain_cuda(gl_blk, "gl_blk", 3);
    check_plain_cuda(y_s, "y_s", 3);
    check_plain_cuda(x_var, "x_var", 3);
    TORCH_CHECK(gl_blk.device() == y_s.device() && gl_blk.device() == x_var.device(), "Device mismatch");
    const auto dt = gl_blk.scalar_type();
    TORCH_CHECK(dt == torch::kFloat32 || dt == torch::kFloat64, "Expected float32 or float64");
    TORCH_CHECK(y_s.scalar_type() == dt && x_var.scalar_type() == dt, "Dtype mismatch");

    const int m_out = static_cast<int>(gl_blk.size(0));
    const int b = static_cast<int>(gl_blk.size(1));
    const int a_out = static_cast<int>(gl_blk.size(2));
    const int a_mid = static_cast<int>(y_s.size(1));
    const int m_in = static_cast<int>(y_s.size(2));
    TORCH_CHECK(y_s.size(0) == b, "y_s shape mismatch");
    TORCH_CHECK(x_var.size(0) == b && x_var.size(1) == a_out && x_var.size(2) == a_mid, "x_var shape mismatch");

    c10::cuda::CUDAGuard guard(gl_blk.device());
    auto y = torch::empty({m_out, m_in}, gl_blk.options());
    if (m_out == 0 || m_in == 0 || b == 0 || a_out == 0 || a_mid == 0) {
        y.zero_();
        return y;
    }

    dim3 blk(16, 16);
    dim3 grd(ceil_div_i(m_in, 16), ceil_div_i(m_out, 16));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (dt == torch::kFloat32) {
        chord_v70_mk::chord_v70_clos3_b3_matvec_f32<<<grd, blk, 0, stream>>>(
            gl_blk.data_ptr<float>(), y_s.data_ptr<float>(), x_var.data_ptr<float>(),
            y.data_ptr<float>(), b, m_out, a_out, a_mid, m_in
        );
    } else {
        chord_v70_mk::chord_v70_clos3_b3_matvec_f64<<<grd, blk, 0, stream>>>(
            gl_blk.data_ptr<double>(), y_s.data_ptr<double>(), x_var.data_ptr<double>(),
            y.data_ptr<double>(), b, m_out, a_out, a_mid, m_in
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor v70_clos3_b3_rmatvec_binding(
    torch::Tensor gl_blk,
    torch::Tensor y_s,
    torch::Tensor u_mat
) {
    check_plain_cuda(gl_blk, "gl_blk", 3);
    check_plain_cuda(y_s, "y_s", 3);
    check_plain_cuda(u_mat, "u_mat", 2);
    TORCH_CHECK(gl_blk.device() == y_s.device() && gl_blk.device() == u_mat.device(), "Device mismatch");
    const auto dt = gl_blk.scalar_type();
    TORCH_CHECK(dt == torch::kFloat32 || dt == torch::kFloat64, "Expected float32 or float64");
    TORCH_CHECK(y_s.scalar_type() == dt && u_mat.scalar_type() == dt, "Dtype mismatch");

    const int m_out = static_cast<int>(gl_blk.size(0));
    const int b = static_cast<int>(gl_blk.size(1));
    const int a_out = static_cast<int>(gl_blk.size(2));
    const int a_mid = static_cast<int>(y_s.size(1));
    const int m_in = static_cast<int>(y_s.size(2));
    TORCH_CHECK(y_s.size(0) == b, "y_s shape mismatch");
    TORCH_CHECK(u_mat.size(0) == m_out && u_mat.size(1) == m_in, "u_mat shape mismatch");

    c10::cuda::CUDAGuard guard(gl_blk.device());
    auto out = torch::empty({b, a_out, a_mid}, gl_blk.options());
    if (m_out == 0 || m_in == 0 || b == 0 || a_out == 0 || a_mid == 0) {
        out.zero_();
        return out;
    }

    dim3 blk(16, 16);
    dim3 grd(ceil_div_i(a_mid, 16), ceil_div_i(a_out, 16), std::min(b, 65535));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (dt == torch::kFloat32) {
        chord_v70_mk::chord_v70_clos3_b3_rmatvec_f32<<<grd, blk, 0, stream>>>(
            gl_blk.data_ptr<float>(), y_s.data_ptr<float>(), u_mat.data_ptr<float>(),
            out.data_ptr<float>(), b, m_out, a_out, a_mid, m_in
        );
    } else {
        chord_v70_mk::chord_v70_clos3_b3_rmatvec_f64<<<grd, blk, 0, stream>>>(
            gl_blk.data_ptr<double>(), y_s.data_ptr<double>(), u_mat.data_ptr<double>(),
            out.data_ptr<double>(), b, m_out, a_out, a_mid, m_in
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> v70_clos3_reconstruct_err_binding(
    torch::Tensor b1,
    torch::Tensor b2,
    torch::Tensor b3,
    c10::optional<torch::Tensor> w_tgt_opt,
    bool return_dense
) {
    check_plain_cuda(b1, "b1", 3);
    check_plain_cuda(b2, "b2", 3);
    check_plain_cuda(b3, "b3", 3);
    TORCH_CHECK(b1.device() == b2.device() && b1.device() == b3.device(), "Device mismatch");
    const auto dt = b1.scalar_type();
    TORCH_CHECK(dt == torch::kFloat32 || dt == torch::kFloat64, "Expected float32 or float64");
    TORCH_CHECK(b2.scalar_type() == dt && b3.scalar_type() == dt, "Dtype mismatch");

    const int b = static_cast<int>(b1.size(0));
    const int a_mid = static_cast<int>(b1.size(1));
    const int a_in = static_cast<int>(b1.size(2));
    const int a_out = static_cast<int>(b3.size(1));
    TORCH_CHECK(b2.size(0) == a_mid && b2.size(1) == b && b2.size(2) == b, "b2 shape mismatch");
    TORCH_CHECK(b3.size(0) == b && b3.size(2) == a_mid, "b3 shape mismatch");

    const int64_t d_out = static_cast<int64_t>(b) * a_out;
    const int64_t d_in = static_cast<int64_t>(b) * a_in;
    if (w_tgt_opt.has_value()) {
        check_plain_cuda(*w_tgt_opt, "w_tgt", 2);
        TORCH_CHECK(w_tgt_opt->device() == b1.device() && w_tgt_opt->scalar_type() == dt, "w_tgt device/dtype mismatch");
        TORCH_CHECK(w_tgt_opt->size(0) == d_out && w_tgt_opt->size(1) == d_in, "w_tgt shape mismatch");
    }

    c10::cuda::CUDAGuard guard(b1.device());
    auto err_sq = torch::zeros({1}, b1.options().dtype(torch::kFloat64));
    auto c_dense = return_dense ? torch::empty({d_out, d_in}, b1.options()) : torch::empty({0}, b1.options());
    if (b == 0 || a_out == 0 || a_in == 0) {
        return std::make_tuple(err_sq, c_dense);
    }

    dim3 blk(16, 16);
    dim3 grd(ceil_div_i(a_in, 16), ceil_div_i(a_out, 16), std::min(b * b, 65535));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    double* err_ptr = w_tgt_opt.has_value() ? err_sq.data_ptr<double>() : nullptr;

    if (dt == torch::kFloat32) {
        const float* wt = w_tgt_opt.has_value() ? w_tgt_opt->data_ptr<float>() : nullptr;
        float* co = return_dense ? c_dense.data_ptr<float>() : nullptr;
        chord_v70_mk::chord_v70_clos3_reconstruct_err_f32<<<grd, blk, 0, stream>>>(
            b1.data_ptr<float>(), b2.data_ptr<float>(), b3.data_ptr<float>(),
            wt, co, err_ptr, b, a_out, a_mid, a_in
        );
    } else {
        const double* wt = w_tgt_opt.has_value() ? w_tgt_opt->data_ptr<double>() : nullptr;
        double* co = return_dense ? c_dense.data_ptr<double>() : nullptr;
        chord_v70_mk::chord_v70_clos3_reconstruct_err_f64<<<grd, blk, 0, stream>>>(
            b1.data_ptr<double>(), b2.data_ptr<double>(), b3.data_ptr<double>(),
            wt, co, err_ptr, b, a_out, a_mid, a_in
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(err_sq, c_dense);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v70_swiglu_conflict_gram_binding(
    torch::Tensor g_a,
    torch::Tensor g_b,
    bool symmetric,
    double conflict_tol,
    bool return_deg
) {
    check_plain_cuda(g_a, "g_a", 2);
    check_plain_cuda(g_b, "g_b", 2);
    TORCH_CHECK(g_a.device() == g_b.device(), "Device mismatch");
    const auto dt = g_a.scalar_type();
    TORCH_CHECK(dt == torch::kFloat32 || dt == torch::kFloat64, "Expected float32 or float64");
    TORCH_CHECK(g_b.scalar_type() == dt, "Dtype mismatch");
    TORCH_CHECK(g_a.size(1) == g_b.size(1), "Inner dim mismatch");

    const int m = static_cast<int>(g_a.size(0));
    const int n = static_cast<int>(g_b.size(0));
    const int d = static_cast<int>(g_a.size(1));

    c10::cuda::CUDAGuard guard(g_a.device());
    auto cos_out = torch::empty({m, n}, g_a.options());
    auto mask_out = torch::empty({m, n}, g_a.options().dtype(torch::kBool));
    auto deg_out = return_deg
        ? torch::zeros({m}, g_a.options().dtype(torch::kInt32))
        : torch::empty({0}, g_a.options().dtype(torch::kInt32));
    if (m == 0 || n == 0) {
        return std::make_tuple(cos_out, mask_out, deg_out);
    }

    dim3 blk(16, 16);
    dim3 grd(ceil_div_i(n, 16), ceil_div_i(m, 16));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    uint8_t* mptr = reinterpret_cast<uint8_t*>(mask_out.data_ptr<bool>());
    int32_t* dptr = return_deg ? deg_out.data_ptr<int32_t>() : nullptr;

    if (dt == torch::kFloat32) {
        chord_v70_mk::chord_v70_swiglu_conflict_gram_f32<<<grd, blk, 0, stream>>>(
            g_a.data_ptr<float>(), g_b.data_ptr<float>(), cos_out.data_ptr<float>(),
            mptr, dptr, m, n, d, symmetric ? 1 : 0, conflict_tol
        );
    } else {
        chord_v70_mk::chord_v70_swiglu_conflict_gram_f64<<<grd, blk, 0, stream>>>(
            g_a.data_ptr<double>(), g_b.data_ptr<double>(), cos_out.data_ptr<double>(),
            mptr, dptr, m, n, d, symmetric ? 1 : 0, conflict_tol
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(cos_out, mask_out, deg_out);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v70_delta_postread_fwd_binding(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor beta,
    c10::optional<torch::Tensor> seg_opt,
    bool save_ckpt,
    bool return_final_state,
    int chunk_size
) {
    check_plain_cuda(q, "q", 4);
    check_plain_cuda(k, "k", 4);
    check_plain_cuda(v, "v", 4);
    check_plain_cuda(a, "a", 3);
    check_plain_cuda(beta, "beta", 3);
    TORCH_CHECK(
        q.device() == k.device() && q.device() == v.device() &&
        q.device() == a.device() && q.device() == beta.device(),
        "Device mismatch across q, k, v, a, beta"
    );
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 && k.scalar_type() == torch::kFloat32 &&
                v.scalar_type() == torch::kFloat32 && a.scalar_type() == torch::kFloat32 &&
                beta.scalar_type() == torch::kFloat32, "Expected FP32 tensors");
    const int B = static_cast<int>(q.size(0));
    const int T = static_cast<int>(q.size(1));
    const int H_k = static_cast<int>(q.size(2));
    const int r_k = static_cast<int>(q.size(3));
    const int H_v = static_cast<int>(v.size(2));
    const int r_v = static_cast<int>(v.size(3));
    TORCH_CHECK(k.sizes() == q.sizes(), "k shape mismatch");
    TORCH_CHECK(v.size(0) == B && v.size(1) == T, "v shape mismatch");
    TORCH_CHECK(a.size(0) == B && a.size(1) == T && a.size(2) == H_v, "a shape mismatch");
    TORCH_CHECK(beta.sizes() == a.sizes(), "beta shape mismatch");
    TORCH_CHECK(H_k > 0 && H_v > 0 && (H_v % H_k == 0), "H_v must be divisible by H_k");
    TORCH_CHECK(r_k > 0 && r_v > 0, "r_k and r_v must be > 0");
    TORCH_CHECK(chunk_size >= 1, "chunk_size must be >= 1");

    const int64_t* seg_ptr = nullptr;
    if (seg_opt.has_value()) {
        check_plain_cuda(*seg_opt, "seg_ids", 2);
        TORCH_CHECK(seg_opt->device() == q.device(), "seg_ids device mismatch");
        TORCH_CHECK(seg_opt->scalar_type() == torch::kInt64, "seg_ids must be int64");
        TORCH_CHECK(seg_opt->size(0) == B && seg_opt->size(1) == T, "seg_ids shape mismatch");
        seg_ptr = seg_opt->data_ptr<int64_t>();
    }

    c10::cuda::CUDAGuard guard(q.device());
    auto out = torch::empty({B, T, H_v, r_v}, q.options());
    auto s_final = return_final_state
        ? torch::zeros({B, H_v, r_v, r_k}, q.options())
        : torch::empty({0}, q.options());
    const int n_chunks = (T > 0) ? ceil_div_i(T, chunk_size) : 0;
    auto s_ckpt = (save_ckpt && T > 0)
        ? torch::empty({B, H_v, n_chunks, r_v, r_k}, q.options())
        : torch::empty({0}, q.options());

    if (B == 0 || T == 0 || r_k == 0 || r_v == 0) {
        return std::make_tuple(out, s_final, s_ckpt);
    }

    const size_t smem_bytes = static_cast<size_t>(6 * r_k) * sizeof(float);
    TORCH_CHECK(smem_bytes <= 48000u, "Dynamic SMEM > 48000 B for delta fwd (r_k=", r_k, ")");

    dim3 blk(128);
    dim3 grd(ceil_div_i(r_v, 4), std::min(B * H_v, 65535));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    chord_v70_mk::chord_v70_delta_postread_fwd_f32<<<grd, blk, smem_bytes, stream>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
        a.data_ptr<float>(), beta.data_ptr<float>(), seg_ptr,
        out.data_ptr<float>(),
        return_final_state ? s_final.data_ptr<float>() : nullptr,
        save_ckpt ? s_ckpt.data_ptr<float>() : nullptr,
        B, T, H_k, H_v, r_k, r_v, chunk_size, n_chunks
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(out, s_final, s_ckpt);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> v70_delta_postread_bwd_binding(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor beta,
    c10::optional<torch::Tensor> seg_opt,
    torch::Tensor s_ckpt,
    c10::optional<torch::Tensor> d_out_opt,
    c10::optional<torch::Tensor> d_s_final_opt,
    int chunk_size
) {
    check_plain_cuda(q, "q", 4);
    check_plain_cuda(k, "k", 4);
    check_plain_cuda(v, "v", 4);
    check_plain_cuda(a, "a", 3);
    check_plain_cuda(beta, "beta", 3);
    check_plain_cuda(s_ckpt, "s_ckpt", 5);
    TORCH_CHECK(
        q.device() == k.device() && q.device() == v.device() &&
        q.device() == a.device() && q.device() == beta.device() && q.device() == s_ckpt.device(),
        "Device mismatch in delta bwd"
    );
    TORCH_CHECK(
        q.scalar_type() == torch::kFloat32 && k.scalar_type() == torch::kFloat32 &&
        v.scalar_type() == torch::kFloat32 && a.scalar_type() == torch::kFloat32 &&
        beta.scalar_type() == torch::kFloat32 && s_ckpt.scalar_type() == torch::kFloat32,
        "Expected FP32 tensors in delta bwd"
    );
    const int B = static_cast<int>(q.size(0));
    const int T = static_cast<int>(q.size(1));
    const int H_k = static_cast<int>(q.size(2));
    const int r_k = static_cast<int>(q.size(3));
    const int H_v = static_cast<int>(v.size(2));
    const int r_v = static_cast<int>(v.size(3));
    const int n_chunks = static_cast<int>(s_ckpt.size(2));
    TORCH_CHECK(k.sizes() == q.sizes(), "k shape mismatch");
    TORCH_CHECK(v.size(0) == B && v.size(1) == T, "v shape mismatch");
    TORCH_CHECK(a.size(0) == B && a.size(1) == T && a.size(2) == H_v && beta.sizes() == a.sizes(), "a/beta shape mismatch");
    TORCH_CHECK(H_k > 0 && H_v > 0 && (H_v % H_k == 0), "H_v must be divisible by H_k");
    TORCH_CHECK(r_k > 0 && r_v > 0, "r_k and r_v must be > 0");
    TORCH_CHECK(
        chunk_size >= 1 && s_ckpt.size(0) == B && s_ckpt.size(1) == H_v &&
        n_chunks == ((T > 0) ? ceil_div_i(T, chunk_size) : 0) &&
        s_ckpt.size(3) == r_v && s_ckpt.size(4) == r_k,
        "s_ckpt shape/chunk mismatch"
    );

    const int64_t* seg_ptr = nullptr;
    if (seg_opt.has_value()) {
        check_plain_cuda(*seg_opt, "seg_ids", 2);
        TORCH_CHECK(seg_opt->device() == q.device() && seg_opt->scalar_type() == torch::kInt64, "seg_ids device/dtype mismatch");
        TORCH_CHECK(seg_opt->size(0) == B && seg_opt->size(1) == T, "seg_ids shape mismatch");
        seg_ptr = seg_opt->data_ptr<int64_t>();
    }
    const float* dy_ptr = nullptr;
    if (d_out_opt.has_value()) {
        check_plain_cuda(*d_out_opt, "d_out", 4);
        TORCH_CHECK(d_out_opt->device() == q.device() && d_out_opt->scalar_type() == torch::kFloat32, "d_out device/dtype mismatch");
        TORCH_CHECK(d_out_opt->sizes() == v.sizes(), "d_out shape mismatch");
        dy_ptr = d_out_opt->data_ptr<float>();
    }
    const float* dsf_ptr = nullptr;
    if (d_s_final_opt.has_value()) {
        check_plain_cuda(*d_s_final_opt, "d_s_final", 4);
        TORCH_CHECK(d_s_final_opt->device() == q.device() && d_s_final_opt->scalar_type() == torch::kFloat32, "d_s_final device/dtype mismatch");
        TORCH_CHECK(
            d_s_final_opt->size(0) == B && d_s_final_opt->size(1) == H_v &&
            d_s_final_opt->size(2) == r_v && d_s_final_opt->size(3) == r_k,
            "d_s_final shape mismatch"
        );
        dsf_ptr = d_s_final_opt->data_ptr<float>();
    }

    c10::cuda::CUDAGuard guard(q.device());
    auto dq = torch::zeros_like(q);
    auto dk = torch::zeros_like(k);
    auto dv = torch::zeros_like(v);
    auto da = torch::zeros_like(a);
    auto dbeta = torch::zeros_like(beta);
    if (B == 0 || T == 0 || r_k == 0 || r_v == 0) {
        return std::make_tuple(dq, dk, dv, da, dbeta);
    }

    const size_t smem_floats = static_cast<size_t>((2 * chunk_size + 6) * r_k + 2 * chunk_size);
    const size_t smem_bytes = smem_floats * sizeof(float);
    TORCH_CHECK(smem_bytes <= 48000u, "Dynamic SMEM > 48000 B for delta bwd");

    dim3 blk(64);
    dim3 grd(ceil_div_i(r_v, 2), std::min(B * H_v, 65535));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    chord_v70_mk::chord_v70_delta_postread_bwd_f32<<<grd, blk, smem_bytes, stream>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
        a.data_ptr<float>(), beta.data_ptr<float>(), seg_ptr,
        s_ckpt.data_ptr<float>(), dy_ptr, dsf_ptr,
        dq.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(),
        da.data_ptr<float>(), dbeta.data_ptr<float>(),
        B, T, H_k, H_v, r_k, r_v, chunk_size, n_chunks
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(dq, dk, dv, da, dbeta);
}

torch::Tensor v70_conj4_silu_fwd_binding(
    torch::Tensor x,
    torch::Tensor w_a,
    torch::Tensor w_b,
    torch::Tensor w_c,
    torch::Tensor b_a,
    torch::Tensor b_b,
    torch::Tensor b_c,
    torch::Tensor m2,
    torch::Tensor m3,
    c10::optional<torch::Tensor> seg_opt
) {
    check_plain_cuda(x, "x", 3);
    check_plain_cuda(w_a, "w_a", 2);
    check_plain_cuda(w_b, "w_b", 2);
    check_plain_cuda(w_c, "w_c", 2);
    check_plain_cuda(b_a, "b_a", 1);
    check_plain_cuda(b_b, "b_b", 1);
    check_plain_cuda(b_c, "b_c", 1);
    check_plain_cuda(m2, "m2", 1);
    check_plain_cuda(m3, "m3", 1);
    TORCH_CHECK(
        x.device() == w_a.device() && x.device() == w_b.device() && x.device() == w_c.device() &&
        x.device() == b_a.device() && x.device() == b_b.device() && x.device() == b_c.device() &&
        x.device() == m2.device() && x.device() == m3.device(),
        "Device mismatch in conj4 fwd"
    );
    TORCH_CHECK(
        x.scalar_type() == torch::kFloat32 && w_a.scalar_type() == torch::kFloat32 &&
        w_b.scalar_type() == torch::kFloat32 && w_c.scalar_type() == torch::kFloat32 &&
        b_a.scalar_type() == torch::kFloat32 && b_b.scalar_type() == torch::kFloat32 &&
        b_c.scalar_type() == torch::kFloat32 && m2.scalar_type() == torch::kFloat32 &&
        m3.scalar_type() == torch::kFloat32,
        "Expected FP32 tensors in conj4 fwd"
    );
    const int B = static_cast<int>(x.size(0));
    const int T = static_cast<int>(x.size(1));
    const int C = static_cast<int>(x.size(2));
    const int K = static_cast<int>(w_a.size(1));
    TORCH_CHECK(K >= 1 && K <= 16, "K must be in [1, 16]");
    TORCH_CHECK(w_a.size(0) == C && w_b.sizes() == w_a.sizes() && w_c.sizes() == w_a.sizes(), "w shape mismatch");
    TORCH_CHECK(b_a.size(0) == C && b_b.size(0) == C && b_c.size(0) == C && m2.size(0) == C && m3.size(0) == C, "1D param shape mismatch");

    const int64_t* seg_ptr = nullptr;
    if (seg_opt.has_value()) {
        check_plain_cuda(*seg_opt, "seg_ids", 2);
        TORCH_CHECK(seg_opt->device() == x.device() && seg_opt->scalar_type() == torch::kInt64 && seg_opt->size(0) == B && seg_opt->size(1) == T, "seg_ids mismatch");
        seg_ptr = seg_opt->data_ptr<int64_t>();
    }

    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    if (B == 0 || T == 0 || C == 0) return y;

    dim3 blk(32, 8);
    dim3 grd(ceil_div_i(C, 32), ceil_div_i(T, 8), std::min(B, 65535));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    chord_v70_mk::chord_v70_conj4_silu_fwd_f32<<<grd, blk, 0, stream>>>(
        x.data_ptr<float>(), w_a.data_ptr<float>(), w_b.data_ptr<float>(), w_c.data_ptr<float>(),
        b_a.data_ptr<float>(), b_b.data_ptr<float>(), b_c.data_ptr<float>(),
        m2.data_ptr<float>(), m3.data_ptr<float>(), seg_ptr, y.data_ptr<float>(),
        B, T, C, K
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

std::vector<torch::Tensor> v70_conj4_silu_bwd_binding(
    torch::Tensor x,
    torch::Tensor dy,
    torch::Tensor w_a,
    torch::Tensor w_b,
    torch::Tensor w_c,
    torch::Tensor b_a,
    torch::Tensor b_b,
    torch::Tensor b_c,
    torch::Tensor m2,
    torch::Tensor m3,
    c10::optional<torch::Tensor> seg_opt
) {
    check_plain_cuda(x, "x", 3);
    check_plain_cuda(dy, "dy", 3);
    check_plain_cuda(w_a, "w_a", 2);
    check_plain_cuda(w_b, "w_b", 2);
    check_plain_cuda(w_c, "w_c", 2);
    check_plain_cuda(b_a, "b_a", 1);
    check_plain_cuda(b_b, "b_b", 1);
    check_plain_cuda(b_c, "b_c", 1);
    check_plain_cuda(m2, "m2", 1);
    check_plain_cuda(m3, "m3", 1);
    TORCH_CHECK(
        x.device() == dy.device() && x.device() == w_a.device() && x.device() == w_b.device() &&
        x.device() == w_c.device() && x.device() == b_a.device() && x.device() == b_b.device() &&
        x.device() == b_c.device() && x.device() == m2.device() && x.device() == m3.device(),
        "Device mismatch in conj4 bwd"
    );
    TORCH_CHECK(
        x.scalar_type() == torch::kFloat32 && dy.scalar_type() == torch::kFloat32 &&
        w_a.scalar_type() == torch::kFloat32 && w_b.scalar_type() == torch::kFloat32 &&
        w_c.scalar_type() == torch::kFloat32 && b_a.scalar_type() == torch::kFloat32 &&
        b_b.scalar_type() == torch::kFloat32 && b_c.scalar_type() == torch::kFloat32 &&
        m2.scalar_type() == torch::kFloat32 && m3.scalar_type() == torch::kFloat32,
        "Expected FP32 tensors in conj4 bwd"
    );
    const int B = static_cast<int>(x.size(0));
    const int T = static_cast<int>(x.size(1));
    const int C = static_cast<int>(x.size(2));
    const int K = static_cast<int>(w_a.size(1));
    TORCH_CHECK(K >= 1 && K <= 16, "K must be in [1, 16]");
    TORCH_CHECK(dy.sizes() == x.sizes(), "dy shape mismatch");
    TORCH_CHECK(w_a.size(0) == C && w_b.sizes() == w_a.sizes() && w_c.sizes() == w_a.sizes(), "w shape mismatch");
    TORCH_CHECK(b_a.size(0) == C && b_b.size(0) == C && b_c.size(0) == C && m2.size(0) == C && m3.size(0) == C, "1D param shape mismatch");

    const int64_t* seg_ptr = nullptr;
    if (seg_opt.has_value()) {
        check_plain_cuda(*seg_opt, "seg_ids", 2);
        TORCH_CHECK(seg_opt->device() == x.device() && seg_opt->scalar_type() == torch::kInt64 && seg_opt->size(0) == B && seg_opt->size(1) == T, "seg_ids mismatch");
        seg_ptr = seg_opt->data_ptr<int64_t>();
    }

    c10::cuda::CUDAGuard guard(x.device());
    auto dx = torch::zeros_like(x);
    auto dwa = torch::zeros_like(w_a);
    auto dwb = torch::zeros_like(w_b);
    auto dwc = torch::zeros_like(w_c);
    auto dba = torch::zeros_like(b_a);
    auto dbb = torch::zeros_like(b_b);
    auto dbc = torch::zeros_like(b_c);
    auto dm2 = torch::zeros_like(m2);
    auto dm3 = torch::zeros_like(m3);
    if (B == 0 || T == 0 || C == 0) {
        return {dx, dwa, dwb, dwc, dba, dbb, dbc, dm2, dm3};
    }

    dim3 blk(32, 8);
    dim3 grd(ceil_div_i(C, 32), ceil_div_i(T, 8), std::min(B, 65535));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    chord_v70_mk::chord_v70_conj4_silu_bwd_f32<<<grd, blk, 0, stream>>>(
        x.data_ptr<float>(), dy.data_ptr<float>(),
        w_a.data_ptr<float>(), w_b.data_ptr<float>(), w_c.data_ptr<float>(),
        b_a.data_ptr<float>(), b_b.data_ptr<float>(), b_c.data_ptr<float>(),
        m2.data_ptr<float>(), m3.data_ptr<float>(), seg_ptr,
        dx.data_ptr<float>(), dwa.data_ptr<float>(), dwb.data_ptr<float>(), dwc.data_ptr<float>(),
        dba.data_ptr<float>(), dbb.data_ptr<float>(), dbc.data_ptr<float>(),
        dm2.data_ptr<float>(), dm3.data_ptr<float>(),
        B, T, C, K
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dwa, dwb, dwc, dba, dbb, dbc, dm2, dm3};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v70_rmsnorm_gated_fwd_binding(
    torch::Tensor x,
    torch::Tensor z,
    torch::Tensor w,
    double eps,
    bool unit_offset,
    int x_dtype_code,
    int w_dtype_code
) {
    check_plain_cuda(x, "x", 2);
    check_plain_cuda(z, "z", 2);
    check_plain_cuda(w, "w", 1);
    TORCH_CHECK(x.device() == z.device() && x.device() == w.device(), "Device mismatch in rmsnorm fwd");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && z.scalar_type() == torch::kFloat32 && w.scalar_type() == torch::kFloat32, "Expected FP32");
    TORCH_CHECK(z.sizes() == x.sizes() && w.size(0) == x.size(1), "Shape mismatch");
    TORCH_CHECK(x_dtype_code >= 0 && x_dtype_code <= 2 && w_dtype_code >= 0 && w_dtype_code <= 2, "Invalid dtype_code");

    const int64_t N = x.size(0);
    const int D = static_cast<int>(x.size(1));
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    auto inv_s = torch::empty({N}, x.options());
    auto rstd_s = torch::empty({N}, x.options());
    if (N == 0 || D == 0) {
        return std::make_tuple(y, inv_s, rstd_s);
    }

    const int grd_x = static_cast<int>(std::min<int64_t>((N + 7ll) / 8ll, 65535ll));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    chord_v70_mk::chord_v70_rmsnorm_gated_fwd_f32<<<dim3(grd_x), dim3(256), 0, stream>>>(
        x.data_ptr<float>(), z.data_ptr<float>(), w.data_ptr<float>(),
        y.data_ptr<float>(), inv_s.data_ptr<float>(), rstd_s.data_ptr<float>(),
        N, D, static_cast<float>(eps), unit_offset ? 1 : 0, x_dtype_code, w_dtype_code
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(y, inv_s, rstd_s);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v70_rmsnorm_gated_bwd_binding(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor z,
    torch::Tensor w,
    torch::Tensor inv_scale,
    torch::Tensor rstd_s,
    bool unit_offset,
    int x_dtype_code,
    int w_dtype_code
) {
    check_plain_cuda(dy, "dy", 2);
    check_plain_cuda(x, "x", 2);
    check_plain_cuda(z, "z", 2);
    check_plain_cuda(w, "w", 1);
    check_plain_cuda(inv_scale, "inv_scale", 1);
    check_plain_cuda(rstd_s, "rstd_s", 1);
    TORCH_CHECK(
        x.device() == dy.device() && x.device() == z.device() && x.device() == w.device() &&
        x.device() == inv_scale.device() && x.device() == rstd_s.device(),
        "Device mismatch in rmsnorm bwd"
    );
    TORCH_CHECK(
        dy.scalar_type() == torch::kFloat32 && x.scalar_type() == torch::kFloat32 &&
        z.scalar_type() == torch::kFloat32 && w.scalar_type() == torch::kFloat32 &&
        inv_scale.scalar_type() == torch::kFloat32 && rstd_s.scalar_type() == torch::kFloat32,
        "Expected FP32 tensors in rmsnorm bwd"
    );
    TORCH_CHECK(
        dy.sizes() == x.sizes() && z.sizes() == x.sizes() && w.size(0) == x.size(1) &&
        inv_scale.size(0) == x.size(0) && rstd_s.size(0) == x.size(0),
        "Shape mismatch in rmsnorm bwd"
    );
    TORCH_CHECK(x_dtype_code >= 0 && x_dtype_code <= 2 && w_dtype_code >= 0 && w_dtype_code <= 2, "Invalid dtype_code");
    const int64_t N = x.size(0);
    const int D = static_cast<int>(x.size(1));
    c10::cuda::CUDAGuard guard(x.device());
    auto dx = torch::zeros_like(x);
    auto dz = torch::zeros_like(z);
    auto dw = torch::zeros_like(w);
    if (N == 0 || D == 0) {
        return std::make_tuple(dx, dz, dw);
    }

    const int grd_x = static_cast<int>(std::min<int64_t>((N + 7ll) / 8ll, 65535ll));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    chord_v70_mk::chord_v70_rmsnorm_gated_bwd_f32<<<dim3(grd_x), dim3(256), 0, stream>>>(
        dy.data_ptr<float>(), x.data_ptr<float>(), z.data_ptr<float>(), w.data_ptr<float>(),
        inv_scale.data_ptr<float>(), rstd_s.data_ptr<float>(),
        dx.data_ptr<float>(), dz.data_ptr<float>(), dw.data_ptr<float>(),
        N, D, unit_offset ? 1 : 0, x_dtype_code, w_dtype_code
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(dx, dz, dw);
}

torch::Tensor v70_vocab_o6_chunk_binding(
    torch::Tensor p_chunk,
    torch::Tensor g_chunk,
    torch::Tensor mom_chunk,
    torch::Tensor stats_out,
    double lr,
    double wd,
    double beta,
    double eps,
    bool nesterov,
    double r_star,
    double frob_floor,
    double guard_gamma,
    bool has_box,
    double box_lo,
    double box_hi,
    bool commit
) {
    check_writable_cuda(p_chunk, "p_chunk", 2);
    check_plain_cuda(g_chunk, "g_chunk", 2);
    check_writable_cuda(mom_chunk, "mom_chunk", 2);
    check_writable_cuda(stats_out, "stats_out", 1);
    TORCH_CHECK(p_chunk.scalar_type() == torch::kFloat32 || p_chunk.scalar_type() == torch::kFloat16, "p_chunk must be float32 or float16");
    TORCH_CHECK(mom_chunk.scalar_type() == torch::kFloat32, "mom_chunk must be float32");
    TORCH_CHECK(stats_out.scalar_type() == torch::kInt32 && stats_out.numel() >= 2, "stats_out must be int32[>=2]");
    TORCH_CHECK(p_chunk.device() == g_chunk.device() && p_chunk.device() == mom_chunk.device() && p_chunk.device() == stats_out.device(), "Device mismatch");
    TORCH_CHECK(g_chunk.sizes() == p_chunk.sizes() && mom_chunk.sizes() == p_chunk.sizes(), "Chunk shape mismatch");

    // Unconditional mutual disjointness validation BEFORE any write (including invalid-scalar reporting; closes B3/B4/A12!)
    check_no_overlap(p_chunk, mom_chunk, "p_chunk", "mom_chunk");
    check_no_overlap(p_chunk, g_chunk, "p_chunk", "g_chunk");
    check_no_overlap(mom_chunk, g_chunk, "mom_chunk", "g_chunk");
    check_no_overlap(p_chunk, stats_out, "p_chunk", "stats_out");
    check_no_overlap(mom_chunk, stats_out, "mom_chunk", "stats_out");
    check_no_overlap(g_chunk, stats_out, "g_chunk", "stats_out");

    const int p_is_fp16 = (p_chunk.scalar_type() == torch::kFloat16) ? 1 : 0;
    int g_code = 0;
    if (g_chunk.scalar_type() == torch::kFloat32) {
        g_code = 0;
    } else if (g_chunk.scalar_type() == torch::kFloat16) {
        g_code = 1;
    } else if (g_chunk.scalar_type() == torch::kBFloat16) {
        g_code = 2;
    } else {
        TORCH_CHECK(false, "g_chunk must be float32, float16, or bfloat16");
    }

    TORCH_CHECK(eps >= 0.0, "eps must be >= 0");
    if (!std::isfinite(lr) || !std::isfinite(wd) || !std::isfinite(beta) || !std::isfinite(eps) ||
        !std::isfinite(r_star) || !std::isfinite(frob_floor) || !std::isfinite(guard_gamma) ||
        (has_box && (!std::isfinite(box_lo) || !std::isfinite(box_hi) || box_lo > box_hi))) {
        stats_out.index_put_({0}, stats_out.index({0}) + 1);
        return stats_out;
    }

    const int64_t N_rows = p_chunk.size(0);
    const int D = static_cast<int>(p_chunk.size(1));
    if (N_rows == 0 || D == 0) {
        return stats_out;
    }

    c10::cuda::CUDAGuard guard(p_chunk.device());
    const int apply_wd = (wd != 0.0) ? 1 : 0;
    const float wd_mul = static_cast<float>(1.0 - lr * wd);
    const float beta_f = static_cast<float>(beta);
    const float one_m_beta_f = static_cast<float>(1.0 - beta);
    const int grd_x = static_cast<int>(std::min<int64_t>((N_rows + 7ll) / 8ll, 65535ll));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    chord_v70_mk::chord_v70_vocab_o6_chunk_f32<<<dim3(grd_x), dim3(256), 0, stream>>>(
        p_chunk.data_ptr(),
        g_chunk.data_ptr(),
        mom_chunk.data_ptr<float>(),
        stats_out.data_ptr<int32_t>(),
        N_rows, D, p_is_fp16, g_code,
        apply_wd, wd_mul, beta_f, one_m_beta_f,
        nesterov ? 1 : 0, has_box ? 1 : 0,
        static_cast<float>(box_lo), static_cast<float>(box_hi),
        eps, r_star, frob_floor, guard_gamma,
        commit ? 1 : 0
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    stats_out.unsafeGetTensorImpl()->bump_version();
    if (commit) {
        p_chunk.unsafeGetTensorImpl()->bump_version();
        mom_chunk.unsafeGetTensorImpl()->bump_version();
    }
    return stats_out;
}

// ============================================================================
// SECTION 2B: Chord v7.3 Register-Resident ATen / PyBind11 Host Wrappers (C++20)
// ============================================================================

namespace {

inline int v73_dtype_code(torch::ScalarType st, const char* name) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, name, " must be float32, float16, or bfloat16");
    return 0;
}

inline bool v73_host_aligned(const void* p, uintptr_t align_bytes) {
    return (reinterpret_cast<uintptr_t>(p) & (align_bytes - 1u)) == 0u;
}

inline int v73_grid_cap(int64_t blocks, int cap = 65535) {
    if (blocks <= 0) return 1;
    return static_cast<int>(blocks < static_cast<int64_t>(cap) ? blocks : static_cast<int64_t>(cap));
}

}  // namespace

// ---- Pillar 2A: SwiGLU Activation (fwd/bwd) ----

torch::Tensor v73_swiglu_act_fwd_binding(torch::Tensor gate, torch::Tensor up) {
    check_plain_cuda(gate, "gate");
    check_plain_cuda(up, "up");
    TORCH_CHECK(gate.device() == up.device(), "Device mismatch");
    TORCH_CHECK(gate.scalar_type() == up.scalar_type(), "Dtype mismatch");
    TORCH_CHECK(gate.sizes() == up.sizes(), "Shape mismatch");
    const int dc = v73_dtype_code(gate.scalar_type(), "gate");
    c10::cuda::CUDAGuard guard(gate.device());
    auto out = torch::empty_like(gate);
    const int64_t N = gate.numel();
    if (N == 0) return out;
    TORCH_CHECK((N + 255ll) / 256ll <= 2147483647ll, "gate exceeds CUDA 1D grid limit");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (dc == 2 && ((N & 7ll) == 0ll) && (N >> 3) <= static_cast<int64_t>(UINT32_MAX)
        && v73_host_aligned(gate.data_ptr(), 16u) && v73_host_aligned(up.data_ptr(), 16u)
        && v73_host_aligned(out.data_ptr(), 16u)) {
        const uint32_t n_vec8 = static_cast<uint32_t>(N >> 3);
        const unsigned int grd = static_cast<unsigned int>((static_cast<uint64_t>(n_vec8) + 255ull) / 256ull);
        chord_v70_mk::chord_v73_swiglu_act_fwd_bf16<<<grd, 256, 0, stream>>>(
            gate.data_ptr(), up.data_ptr(), out.data_ptr(), n_vec8
        );
    } else {
        const unsigned int grd = static_cast<unsigned int>((N + 255ll) / 256ll);
        chord_v70_mk::chord_v73_swiglu_act_fwd_generic<<<grd, 256, 0, stream>>>(
            gate.data_ptr(), up.data_ptr(), out.data_ptr(), N, dc
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> v73_swiglu_act_bwd_binding(
    torch::Tensor dy, torch::Tensor gate, torch::Tensor up
) {
    check_plain_cuda(dy, "dy");
    check_plain_cuda(gate, "gate");
    check_plain_cuda(up, "up");
    TORCH_CHECK(dy.device() == gate.device() && dy.device() == up.device(), "Device mismatch");
    TORCH_CHECK(dy.scalar_type() == gate.scalar_type() && dy.scalar_type() == up.scalar_type(), "Dtype mismatch");
    TORCH_CHECK(dy.sizes() == gate.sizes() && dy.sizes() == up.sizes(), "Shape mismatch");
    const int dc = v73_dtype_code(gate.scalar_type(), "gate");
    c10::cuda::CUDAGuard guard(gate.device());
    auto d_gate = torch::empty_like(gate);
    auto d_up = torch::empty_like(up);
    const int64_t N = gate.numel();
    if (N == 0) return std::make_tuple(d_gate, d_up);
    TORCH_CHECK((N + 255ll) / 256ll <= 2147483647ll, "gate exceeds CUDA 1D grid limit");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (dc == 2 && ((N & 3ll) == 0ll) && (N >> 2) <= static_cast<int64_t>(UINT32_MAX)
        && v73_host_aligned(dy.data_ptr(), 8u) && v73_host_aligned(gate.data_ptr(), 8u)
        && v73_host_aligned(up.data_ptr(), 8u) && v73_host_aligned(d_gate.data_ptr(), 8u)
        && v73_host_aligned(d_up.data_ptr(), 8u)) {
        const uint32_t n_vec4 = static_cast<uint32_t>(N >> 2);
        const unsigned int grd = static_cast<unsigned int>((static_cast<uint64_t>(n_vec4) + 255ull) / 256ull);
        chord_v70_mk::chord_v73_swiglu_act_bwd_bf16<<<grd, 256, 0, stream>>>(
            dy.data_ptr(), gate.data_ptr(), up.data_ptr(), d_gate.data_ptr(), d_up.data_ptr(), n_vec4
        );
    } else {
        const unsigned int grd = static_cast<unsigned int>((N + 255ll) / 256ll);
        chord_v70_mk::chord_v73_swiglu_act_bwd_generic<<<grd, 256, 0, stream>>>(
            dy.data_ptr(), gate.data_ptr(), up.data_ptr(), d_gate.data_ptr(), d_up.data_ptr(), N, dc
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(d_gate, d_up);
}

// ---- Pillar 2B: ResidualAdd + RMSNorm (fwd/bwd) ----

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> v73_res_rmsnorm_fwd_binding(
    torch::Tensor x,
    c10::optional<torch::Tensor> residual_opt,
    c10::optional<torch::Tensor> weight_opt,
    double eps,
    bool unit_offset
) {
    check_plain_cuda(x, "x");
    TORCH_CHECK(x.dim() >= 2, "x must have dim >= 2");
    TORCH_CHECK(std::isfinite(eps) && eps > 0.0, "eps must be positive and finite");
    const int dc = v73_dtype_code(x.scalar_type(), "x");
    const int64_t D64 = x.size(-1);
    TORCH_CHECK(D64 > 0 && D64 <= 2147483391ll, "D must be in [1, INT_MAX-256]");
    const int D = static_cast<int>(D64);
    const int64_t N_rows = x.numel() / D64;

    const void* res_ptr = nullptr;
    if (residual_opt.has_value()) {
        check_plain_cuda(*residual_opt, "residual");
        TORCH_CHECK(residual_opt->device() == x.device() && residual_opt->scalar_type() == x.scalar_type(), "residual device/dtype mismatch");
        TORCH_CHECK(residual_opt->sizes() == x.sizes(), "residual shape mismatch");
        res_ptr = residual_opt->data_ptr();
    }
    const void* w_ptr = nullptr;
    int w_dc = 0;
    if (weight_opt.has_value()) {
        check_plain_cuda(*weight_opt, "weight", 1);
        TORCH_CHECK(weight_opt->device() == x.device() && weight_opt->size(0) == D, "weight device/shape mismatch");
        w_dc = v73_dtype_code(weight_opt->scalar_type(), "weight");
        w_ptr = weight_opt->data_ptr();
    }

    c10::cuda::CUDAGuard guard(x.device());
    auto y_out = torch::empty_like(x);
    auto h_out = residual_opt.has_value() ? torch::empty_like(x) : x;
    auto inv_s = torch::empty({N_rows}, x.options().dtype(torch::kFloat32));
    auto rstd_s = torch::empty({N_rows}, x.options().dtype(torch::kFloat32));
    if (N_rows == 0) return std::make_tuple(y_out, h_out, inv_s, rstd_s);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int grd = v73_grid_cap(N_rows);
    chord_v70_mk::chord_v73_res_rmsnorm_fwd_bf16<<<grd, 128, 0, stream>>>(
        x.data_ptr(), res_ptr, w_ptr,
        residual_opt.has_value() ? h_out.data_ptr() : nullptr,
        y_out.data_ptr(), inv_s.data_ptr<float>(), rstd_s.data_ptr<float>(),
        N_rows, D, static_cast<float>(eps), unit_offset ? 1 : 0, dc, w_dc
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(y_out, h_out, inv_s, rstd_s);
}

std::tuple<torch::Tensor, torch::Tensor> v73_res_rmsnorm_bwd_binding(
    torch::Tensor dy,
    torch::Tensor h_in,
    c10::optional<torch::Tensor> weight_opt,
    c10::optional<torch::Tensor> d_h_next_opt,
    torch::Tensor inv_scale,
    torch::Tensor rstd_s,
    bool unit_offset,
    bool need_dw
) {
    check_plain_cuda(dy, "dy");
    check_plain_cuda(h_in, "h_in");
    check_plain_cuda(inv_scale, "inv_scale", 1);
    check_plain_cuda(rstd_s, "rstd_s", 1);
    TORCH_CHECK(dy.device() == h_in.device() && dy.device() == inv_scale.device() && dy.device() == rstd_s.device(), "Device mismatch");
    TORCH_CHECK(dy.scalar_type() == h_in.scalar_type(), "dy/h_in dtype mismatch");
    TORCH_CHECK(dy.sizes() == h_in.sizes(), "dy/h_in shape mismatch");
    TORCH_CHECK(inv_scale.scalar_type() == torch::kFloat32 && rstd_s.scalar_type() == torch::kFloat32, "inv_scale/rstd_s must be fp32");
    TORCH_CHECK(dy.dim() >= 2, "dy must have dim >= 2");
    const int dc = v73_dtype_code(dy.scalar_type(), "dy");
    const int64_t D64 = dy.size(-1);
    TORCH_CHECK(D64 > 0 && D64 <= 2147483391ll, "D must be in [1, INT_MAX-256]");
    const int D = static_cast<int>(D64);
    const int64_t N_rows = dy.numel() / D64;
    TORCH_CHECK(inv_scale.size(0) == N_rows && rstd_s.size(0) == N_rows, "norm stats length mismatch");

    const void* w_ptr = nullptr;
    int w_dc = 0;
    torch::ScalarType w_st = torch::kFloat32;
    if (weight_opt.has_value()) {
        check_plain_cuda(*weight_opt, "weight", 1);
        TORCH_CHECK(weight_opt->device() == dy.device() && weight_opt->size(0) == D, "weight mismatch");
        w_st = weight_opt->scalar_type();
        w_dc = v73_dtype_code(w_st, "weight");
        w_ptr = weight_opt->data_ptr();
    }
    const void* dh_ptr = nullptr;
    if (d_h_next_opt.has_value()) {
        check_plain_cuda(*d_h_next_opt, "d_h_next");
        TORCH_CHECK(d_h_next_opt->device() == dy.device() && d_h_next_opt->scalar_type() == dy.scalar_type() && d_h_next_opt->sizes() == dy.sizes(), "d_h_next mismatch");
        dh_ptr = d_h_next_opt->data_ptr();
    }

    c10::cuda::CUDAGuard guard(dy.device());
    auto dx_out = torch::empty_like(dy);
    auto dw_f32 = (need_dw && weight_opt.has_value())
        ? torch::zeros({D}, dy.options().dtype(torch::kFloat32))
        : torch::empty({0}, dy.options().dtype(torch::kFloat32));
    if (N_rows > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const int grd = v73_grid_cap(N_rows);
        chord_v70_mk::chord_v73_res_rmsnorm_bwd_bf16<<<grd, 128, 0, stream>>>(
            dy.data_ptr(), h_in.data_ptr(), w_ptr, dh_ptr,
            inv_scale.data_ptr<float>(), rstd_s.data_ptr<float>(),
            dx_out.data_ptr(),
            (need_dw && weight_opt.has_value()) ? dw_f32.data_ptr<float>() : nullptr,
            N_rows, D, unit_offset ? 1 : 0, dc, w_dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto dw_out = (need_dw && weight_opt.has_value()) ? dw_f32.to(w_st) : dw_f32;
    return std::make_tuple(dx_out, dw_out);
}

// ---- Pillar 2C: Q/K RMSNorm + Partial RoPE (fwd/bwd) ----

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v73_qk_norm_partial_rope_fwd_binding(
    torch::Tensor x,
    c10::optional<torch::Tensor> weight_opt,
    c10::optional<torch::Tensor> pos_opt,
    int rotary_dim,
    double rope_theta,
    double eps,
    bool unit_offset
) {
    check_plain_cuda(x, "x", 4);
    const int dc = v73_dtype_code(x.scalar_type(), "x");
    TORCH_CHECK(x.size(0) >= 0 && x.size(0) <= 2147483583ll
                && x.size(1) >= 0 && x.size(1) <= 2147483583ll
                && x.size(2) >= 0 && x.size(2) <= 2147483583ll
                && x.size(3) > 0 && x.size(3) <= 2147483583ll,
                "qk_norm_partial_rope fwd dims exceed int32 bounds");
    const int B = static_cast<int>(x.size(0));
    const int T = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int D = static_cast<int>(x.size(3));
    TORCH_CHECK(D > 0 && rotary_dim >= 0 && rotary_dim <= D && (rotary_dim % 2) == 0, "Invalid rotary_dim");
    TORCH_CHECK(std::isfinite(rope_theta) && rope_theta > 0.0 && std::isfinite(eps) && eps > 0.0, "Invalid theta/eps");

    const void* w_ptr = nullptr;
    int w_dc = 0;
    if (weight_opt.has_value()) {
        check_plain_cuda(*weight_opt, "weight", 1);
        TORCH_CHECK(weight_opt->device() == x.device() && weight_opt->size(0) == D, "weight mismatch");
        w_dc = v73_dtype_code(weight_opt->scalar_type(), "weight");
        w_ptr = weight_opt->data_ptr();
    }
    const int64_t* pos_ptr = nullptr;
    if (pos_opt.has_value()) {
        check_plain_cuda(*pos_opt, "positions", 2);
        TORCH_CHECK(pos_opt->device() == x.device() && pos_opt->scalar_type() == torch::kInt64, "positions must be CUDA int64");
        TORCH_CHECK(pos_opt->size(0) == B && pos_opt->size(1) == T, "positions shape mismatch");
        pos_ptr = pos_opt->data_ptr<int64_t>();
    }

    c10::cuda::CUDAGuard guard(x.device());
    const int64_t total_rows = static_cast<int64_t>(B) * T * H;
    auto y_out = torch::empty_like(x);
    auto inv_s = torch::empty({total_rows}, x.options().dtype(torch::kFloat32));
    auto rstd_s = torch::empty({total_rows}, x.options().dtype(torch::kFloat32));
    if (total_rows == 0) return std::make_tuple(y_out, inv_s, rstd_s);

    const float freq_step = (rotary_dim > 0)
        ? static_cast<float>(-std::log(rope_theta) * 2.0 / static_cast<double>(rotary_dim))
        : 0.0f;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int grd = v73_grid_cap((total_rows + 7ll) / 8ll);
    chord_v70_mk::chord_v73_qk_norm_partial_rope_fwd_bf16<<<grd, 256, 0, stream>>>(
        x.data_ptr(), w_ptr, pos_ptr, y_out.data_ptr(),
        inv_s.data_ptr<float>(), rstd_s.data_ptr<float>(),
        B, T, H, D, rotary_dim, static_cast<float>(eps), freq_step, unit_offset ? 1 : 0, dc, w_dc
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(y_out, inv_s, rstd_s);
}

std::tuple<torch::Tensor, torch::Tensor> v73_qk_norm_partial_rope_bwd_binding(
    torch::Tensor dy,
    torch::Tensor x,
    c10::optional<torch::Tensor> weight_opt,
    c10::optional<torch::Tensor> pos_opt,
    torch::Tensor inv_scale,
    torch::Tensor rstd_s,
    int rotary_dim,
    double rope_theta,
    bool unit_offset,
    bool need_dw
) {
    check_plain_cuda(dy, "dy", 4);
    check_plain_cuda(x, "x", 4);
    check_plain_cuda(inv_scale, "inv_scale", 1);
    check_plain_cuda(rstd_s, "rstd_s", 1);
    TORCH_CHECK(dy.device() == x.device() && dy.scalar_type() == x.scalar_type() && dy.sizes() == x.sizes(), "dy/x mismatch");
    TORCH_CHECK(inv_scale.device() == x.device() && rstd_s.device() == x.device(), "inv_scale/rstd_s device mismatch");
    TORCH_CHECK(inv_scale.scalar_type() == torch::kFloat32 && rstd_s.scalar_type() == torch::kFloat32, "inv_scale/rstd_s must be fp32");
    const int dc = v73_dtype_code(x.scalar_type(), "x");
    TORCH_CHECK(x.size(0) >= 0 && x.size(0) <= 2147483583ll
                && x.size(1) >= 0 && x.size(1) <= 2147483583ll
                && x.size(2) >= 0 && x.size(2) <= 2147483583ll
                && x.size(3) > 0 && x.size(3) <= 2147483583ll,
                "qk_norm_partial_rope bwd dims exceed int32 bounds");
    const int B = static_cast<int>(x.size(0));
    const int T = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int D = static_cast<int>(x.size(3));
    TORCH_CHECK(D > 0 && rotary_dim >= 0 && rotary_dim <= D && (rotary_dim % 2) == 0, "Invalid rotary_dim");
    TORCH_CHECK(std::isfinite(rope_theta) && rope_theta > 0.0, "Invalid rope_theta");
    const int64_t total_rows = static_cast<int64_t>(B) * T * H;
    TORCH_CHECK(inv_scale.size(0) == total_rows && rstd_s.size(0) == total_rows, "stats shape mismatch");

    const void* w_ptr = nullptr;
    int w_dc = 0;
    torch::ScalarType w_st = torch::kFloat32;
    if (weight_opt.has_value()) {
        check_plain_cuda(*weight_opt, "weight", 1);
        TORCH_CHECK(weight_opt->device() == x.device() && weight_opt->size(0) == D, "weight mismatch");
        w_st = weight_opt->scalar_type();
        w_dc = v73_dtype_code(w_st, "weight");
        w_ptr = weight_opt->data_ptr();
    }
    const int64_t* pos_ptr = nullptr;
    if (pos_opt.has_value()) {
        check_plain_cuda(*pos_opt, "positions", 2);
        TORCH_CHECK(pos_opt->device() == x.device() && pos_opt->scalar_type() == torch::kInt64
                    && pos_opt->size(0) == B && pos_opt->size(1) == T, "positions mismatch");
        pos_ptr = pos_opt->data_ptr<int64_t>();
    }

    c10::cuda::CUDAGuard guard(x.device());
    auto dx_out = torch::empty_like(x);
    auto dw_f32 = (need_dw && weight_opt.has_value())
        ? torch::zeros({D}, x.options().dtype(torch::kFloat32))
        : torch::empty({0}, x.options().dtype(torch::kFloat32));
    if (total_rows > 0) {
        const float freq_step = (rotary_dim > 0)
            ? static_cast<float>(-std::log(rope_theta) * 2.0 / static_cast<double>(rotary_dim))
            : 0.0f;
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const int grd = v73_grid_cap((total_rows + 7ll) / 8ll);
        chord_v70_mk::chord_v73_qk_norm_partial_rope_bwd_bf16<<<grd, 256, 0, stream>>>(
            dy.data_ptr(), x.data_ptr(), w_ptr, pos_ptr,
            inv_scale.data_ptr<float>(), rstd_s.data_ptr<float>(),
            dx_out.data_ptr(),
            (need_dw && weight_opt.has_value()) ? dw_f32.data_ptr<float>() : nullptr,
            B, T, H, D, rotary_dim, freq_step, unit_offset ? 1 : 0, dc, w_dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto dw_out = (need_dw && weight_opt.has_value()) ? dw_f32.to(w_st) : dw_f32;
    return std::make_tuple(dx_out, dw_out);
}

// ---- Pillar 1B: RMSNormGated (BF16/FP16/FP32 register-resident fwd/bwd) ----

std::tuple<torch::Tensor, torch::Tensor> v73_rmsnorm_gated_fwd_binding(
    torch::Tensor x, torch::Tensor z, torch::Tensor weight, double eps, bool unit_offset
) {
    check_plain_cuda(x, "x");
    check_plain_cuda(z, "z");
    check_plain_cuda(weight, "weight", 1);
    TORCH_CHECK(x.dim() >= 2 && x.sizes() == z.sizes(), "x/z shape mismatch");
    TORCH_CHECK(x.device() == z.device() && x.device() == weight.device(), "Device mismatch");
    TORCH_CHECK(x.scalar_type() == z.scalar_type(), "x/z dtype mismatch");
    const int dc = v73_dtype_code(x.scalar_type(), "x");
    const int w_dc = v73_dtype_code(weight.scalar_type(), "weight");
    const int64_t D64 = x.size(-1);
    TORCH_CHECK(D64 > 0 && D64 <= 2147483391ll && weight.size(0) == D64, "weight/D mismatch");
    const int D = static_cast<int>(D64);
    const int64_t N_rows = x.numel() / D64;

    c10::cuda::CUDAGuard guard(x.device());
    auto y_out = torch::empty_like(x);
    auto norm_stats = torch::empty({N_rows, 2}, x.options().dtype(torch::kFloat32));
    if (N_rows > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const int grd = v73_grid_cap(N_rows);
        chord_v70_mk::chord_v73_rmsnorm_gated_fwd_bf16<<<grd, 128, 0, stream>>>(
            x.data_ptr(), z.data_ptr(), weight.data_ptr(),
            y_out.data_ptr(), norm_stats.data_ptr<float>(),
            N_rows, D, static_cast<float>(eps), unit_offset ? 1 : 0, dc, w_dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return std::make_tuple(y_out, norm_stats);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v73_rmsnorm_gated_bwd_binding(
    torch::Tensor dy, torch::Tensor x, torch::Tensor z, torch::Tensor weight,
    torch::Tensor norm_stats, bool unit_offset, bool need_dw
) {
    check_plain_cuda(dy, "dy");
    check_plain_cuda(x, "x");
    check_plain_cuda(z, "z");
    check_plain_cuda(weight, "weight", 1);
    check_plain_cuda(norm_stats, "norm_stats", 2);
    TORCH_CHECK(x.dim() >= 2 && dy.sizes() == x.sizes() && z.sizes() == x.sizes(), "shape mismatch");
    TORCH_CHECK(dy.device() == x.device() && z.device() == x.device() && weight.device() == x.device() && norm_stats.device() == x.device(), "Device mismatch");
    TORCH_CHECK(dy.scalar_type() == x.scalar_type() && z.scalar_type() == x.scalar_type(), "dtype mismatch");
    const int dc = v73_dtype_code(x.scalar_type(), "x");
    const int w_dc = v73_dtype_code(weight.scalar_type(), "weight");
    const int64_t D64 = x.size(-1);
    TORCH_CHECK(D64 > 0 && D64 <= 2147483391ll && weight.size(0) == D64, "weight/D mismatch");
    const int D = static_cast<int>(D64);
    const int64_t N_rows = x.numel() / D64;
    TORCH_CHECK(norm_stats.scalar_type() == torch::kFloat32 && norm_stats.size(0) == N_rows && norm_stats.size(1) == 2, "norm_stats mismatch");

    c10::cuda::CUDAGuard guard(x.device());
    auto dx_out = torch::empty_like(x);
    auto dz_out = torch::empty_like(z);
    auto dw_f32 = need_dw
        ? torch::zeros({D}, x.options().dtype(torch::kFloat32))
        : torch::empty({0}, x.options().dtype(torch::kFloat32));
    if (N_rows > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const int grd = v73_grid_cap(N_rows);
        chord_v70_mk::chord_v73_rmsnorm_gated_bwd_bf16<<<grd, 128, 0, stream>>>(
            dy.data_ptr(), x.data_ptr(), z.data_ptr(), weight.data_ptr(),
            norm_stats.data_ptr<float>(), dx_out.data_ptr(), dz_out.data_ptr(),
            need_dw ? dw_f32.data_ptr<float>() : nullptr,
            N_rows, D, unit_offset ? 1 : 0, dc, w_dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto dw_out = need_dw ? dw_f32.to(weight.scalar_type()) : dw_f32;
    return std::make_tuple(dx_out, dz_out, dw_out);
}

// ---- Pillar 1A: Chunkwise-WY GatedDeltaNet (C=16, fwd/bwd) ----

std::vector<torch::Tensor> v73_delta_wy_fwd_binding(
    torch::Tensor qkv_pre,        // [B, T, 2*H_k*r_k + H_v*r_v]
    torch::Tensor conv_w,         // [QKV_dim, K] fp32 lag-ordered
    c10::optional<torch::Tensor> conv_b_opt,
    torch::Tensor a_proj,         // [B, T, H_v] fp32
    torch::Tensor b_proj,         // [B, T, H_v] fp32
    torch::Tensor A_log,          // [H_v] fp32
    torch::Tensor dt_bias,        // [H_v] fp32
    c10::optional<torch::Tensor> seg_opt,
    int H_k, int H_v, int r_k, int r_v,
    bool save_ckpt, bool return_final_state
) {
    check_plain_cuda(qkv_pre, "qkv_pre", 3);
    check_plain_cuda(conv_w, "conv_w", 2);
    check_plain_cuda(a_proj, "a_proj", 3);
    check_plain_cuda(b_proj, "b_proj", 3);
    check_plain_cuda(A_log, "A_log", 1);
    check_plain_cuda(dt_bias, "dt_bias", 1);
    const int dc = v73_dtype_code(qkv_pre.scalar_type(), "qkv_pre");
    TORCH_CHECK(qkv_pre.device() == conv_w.device() && qkv_pre.device() == a_proj.device()
                && qkv_pre.device() == b_proj.device() && qkv_pre.device() == A_log.device()
                && qkv_pre.device() == dt_bias.device(), "Device mismatch in v73_delta_wy_fwd");
    TORCH_CHECK(conv_w.scalar_type() == torch::kFloat32 && a_proj.scalar_type() == torch::kFloat32
                && b_proj.scalar_type() == torch::kFloat32 && A_log.scalar_type() == torch::kFloat32
                && dt_bias.scalar_type() == torch::kFloat32, "conv_w/a_proj/b_proj/A_log/dt_bias must be fp32");
    TORCH_CHECK(qkv_pre.size(0) >= 0 && qkv_pre.size(0) <= 2147483583ll
                && qkv_pre.size(1) >= 0 && qkv_pre.size(1) <= 2147483583ll
                && conv_w.size(1) > 0 && conv_w.size(1) <= 2147483583ll,
                "DeltaNet fwd dims exceed int32 bounds");
    const int B = static_cast<int>(qkv_pre.size(0));
    const int T = static_cast<int>(qkv_pre.size(1));
    const int64_t qkv_dim = qkv_pre.size(2);
    const int K = static_cast<int>(conv_w.size(1));
    TORCH_CHECK(H_k > 0 && H_v > 0 && (H_v % H_k) == 0 && r_k > 0 && r_k <= 128 && r_v > 0 && K > 0,
                "Invalid DeltaNet dims (r_k must be in 1..128)");
    TORCH_CHECK(static_cast<int64_t>(B) * H_v <= 65535ll, "B * H_v exceeds CUDA grid.y limit");
    const int64_t expected_qkv_dim = 2ll * static_cast<int64_t>(H_k) * r_k + static_cast<int64_t>(H_v) * r_v;
    TORCH_CHECK(qkv_dim == expected_qkv_dim && conv_w.size(0) == qkv_dim, "qkv_dim/conv_w mismatch");
    TORCH_CHECK(a_proj.size(0) == B && a_proj.size(1) == T && a_proj.size(2) == H_v, "a_proj shape mismatch");
    TORCH_CHECK(b_proj.sizes() == a_proj.sizes() && A_log.size(0) == H_v && dt_bias.size(0) == H_v, "gate shapes mismatch");

    const float* cb_ptr = nullptr;
    if (conv_b_opt.has_value()) {
        check_plain_cuda(*conv_b_opt, "conv_b", 1);
        TORCH_CHECK(conv_b_opt->device() == qkv_pre.device() && conv_b_opt->scalar_type() == torch::kFloat32 && conv_b_opt->size(0) == qkv_dim, "conv_b mismatch");
        cb_ptr = conv_b_opt->data_ptr<float>();
    }
    const int64_t* seg_ptr = nullptr;
    if (seg_opt.has_value()) {
        check_plain_cuda(*seg_opt, "seg", 2);
        TORCH_CHECK(seg_opt->device() == qkv_pre.device() && seg_opt->scalar_type() == torch::kInt64 && seg_opt->size(0) == B && seg_opt->size(1) == T, "seg mismatch");
        seg_ptr = seg_opt->data_ptr<int64_t>();
    }

    c10::cuda::CUDAGuard guard(qkv_pre.device());
    auto f32_opts = qkv_pre.options().dtype(torch::kFloat32);
    const int64_t n_ch64 = (static_cast<int64_t>(T) + 15ll) / 16ll;
    TORCH_CHECK(n_ch64 >= 0ll && n_ch64 <= 2147483647ll, "T exceeds n_ch int32 limit");
    const int n_ch = static_cast<int>(n_ch64);
    auto q_out = torch::empty({B, T, H_k, r_k}, f32_opts);
    auto k_out = torch::empty({B, T, H_k, r_k}, f32_opts);
    auto v_out = torch::empty({B, T, H_v, r_v}, f32_opts);
    auto g_out = torch::empty({B, T, H_v}, f32_opts);
    auto beta_out = torch::empty({B, T, H_v}, f32_opts);
    auto TA_out = torch::empty({B, H_v, n_ch, 2, 16, 16}, f32_opts);
    auto meta_out = torch::empty({B, H_v, n_ch, 33}, f32_opts);
    auto out = torch::empty({B, T, H_v, r_v}, f32_opts);
    auto s_ckpt = save_ckpt
        ? torch::empty({B, H_v, n_ch, r_v, r_k}, f32_opts)
        : torch::empty({0}, f32_opts);
    auto s_final = return_final_state
        ? torch::zeros({B, H_v, r_v, r_k}, f32_opts)
        : torch::empty({0}, f32_opts);

    if (B > 0 && T > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dim3 grd_prep(static_cast<unsigned int>(n_ch), static_cast<unsigned int>(B * H_v));
        chord_v70_mk::chord_v73_delta_wy_prep_fwd_bf16<<<grd_prep, 128, 0, stream>>>(
            qkv_pre.data_ptr(), conv_w.data_ptr<float>(), cb_ptr,
            a_proj.data_ptr<float>(), b_proj.data_ptr<float>(),
            A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), seg_ptr,
            q_out.data_ptr<float>(), k_out.data_ptr<float>(), v_out.data_ptr<float>(),
            g_out.data_ptr<float>(), beta_out.data_ptr<float>(),
            TA_out.data_ptr<float>(), meta_out.data_ptr<float>(),
            B, T, H_k, H_v, r_k, r_v, K, n_ch, dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        dim3 grd_st(static_cast<unsigned int>(ceil_div_i(r_v, 4)), static_cast<unsigned int>(B * H_v));
        const size_t smem_fwd = static_cast<size_t>(32 * r_k + 753) * sizeof(float);
        chord_v70_mk::chord_v73_delta_wy_state_fwd_bf16<<<grd_st, 128, smem_fwd, stream>>>(
            q_out.data_ptr<float>(), k_out.data_ptr<float>(), v_out.data_ptr<float>(),
            beta_out.data_ptr<float>(), TA_out.data_ptr<float>(), meta_out.data_ptr<float>(),
            out.data_ptr<float>(),
            save_ckpt ? s_ckpt.data_ptr<float>() : nullptr,
            return_final_state ? s_final.data_ptr<float>() : nullptr,
            B, T, H_k, H_v, r_k, r_v, n_ch
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {out, q_out, k_out, v_out, g_out, beta_out, TA_out, meta_out, s_ckpt, s_final};
}

std::vector<torch::Tensor> v73_delta_wy_bwd_binding(
    torch::Tensor qkv_pre,
    torch::Tensor conv_w,
    c10::optional<torch::Tensor> conv_b_opt,
    torch::Tensor a_proj,
    torch::Tensor b_proj,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    c10::optional<torch::Tensor> seg_opt,
    torch::Tensor q_norm,
    torch::Tensor k_norm,
    torch::Tensor v_act,
    torch::Tensor g_log,
    torch::Tensor beta,
    torch::Tensor TA_mat,
    torch::Tensor chunk_meta,
    torch::Tensor s_ckpt,
    torch::Tensor d_out,
    c10::optional<torch::Tensor> d_s_final_opt
) {
    check_plain_cuda(qkv_pre, "qkv_pre", 3);
    check_plain_cuda(conv_w, "conv_w", 2);
    check_plain_cuda(a_proj, "a_proj", 3);
    check_plain_cuda(b_proj, "b_proj", 3);
    check_plain_cuda(A_log, "A_log", 1);
    check_plain_cuda(dt_bias, "dt_bias", 1);
    check_plain_cuda(q_norm, "q_norm", 4);
    check_plain_cuda(k_norm, "k_norm", 4);
    check_plain_cuda(v_act, "v_act", 4);
    check_plain_cuda(g_log, "g_log", 3);
    check_plain_cuda(beta, "beta", 3);
    check_plain_cuda(TA_mat, "TA_mat", 6);
    check_plain_cuda(chunk_meta, "chunk_meta", 4);
    check_plain_cuda(s_ckpt, "s_ckpt", 5);
    check_plain_cuda(d_out, "d_out", 4);

    const int dc = v73_dtype_code(qkv_pre.scalar_type(), "qkv_pre");
    const auto dev = qkv_pre.device();
    TORCH_CHECK(conv_w.device() == dev && a_proj.device() == dev && b_proj.device() == dev
                && A_log.device() == dev && dt_bias.device() == dev && q_norm.device() == dev
                && k_norm.device() == dev && v_act.device() == dev && g_log.device() == dev
                && beta.device() == dev && TA_mat.device() == dev && chunk_meta.device() == dev
                && s_ckpt.device() == dev && d_out.device() == dev, "Device mismatch in v73_delta_wy_bwd");
    TORCH_CHECK(conv_w.scalar_type() == torch::kFloat32 && a_proj.scalar_type() == torch::kFloat32
                && b_proj.scalar_type() == torch::kFloat32 && A_log.scalar_type() == torch::kFloat32
                && dt_bias.scalar_type() == torch::kFloat32 && q_norm.scalar_type() == torch::kFloat32
                && k_norm.scalar_type() == torch::kFloat32 && v_act.scalar_type() == torch::kFloat32
                && g_log.scalar_type() == torch::kFloat32 && beta.scalar_type() == torch::kFloat32
                && TA_mat.scalar_type() == torch::kFloat32 && chunk_meta.scalar_type() == torch::kFloat32
                && s_ckpt.scalar_type() == torch::kFloat32 && d_out.scalar_type() == torch::kFloat32,
                "Saved/grad tensors in v73_delta_wy_bwd must be fp32");
    TORCH_CHECK(q_norm.size(0) >= 0 && q_norm.size(0) <= 2147483583ll
                && q_norm.size(1) >= 0 && q_norm.size(1) <= 2147483583ll
                && q_norm.size(2) > 0 && q_norm.size(2) <= 2147483583ll
                && q_norm.size(3) > 0 && q_norm.size(3) <= 128ll
                && v_act.size(2) > 0 && v_act.size(2) <= 2147483583ll
                && v_act.size(3) > 0 && v_act.size(3) <= 2147483583ll
                && conv_w.size(1) > 0 && conv_w.size(1) <= 2147483583ll,
                "DeltaNet bwd dims exceed int32 bounds");
    const int B = static_cast<int>(q_norm.size(0));
    const int T = static_cast<int>(q_norm.size(1));
    const int H_k = static_cast<int>(q_norm.size(2));
    const int r_k = static_cast<int>(q_norm.size(3));
    const int H_v = static_cast<int>(v_act.size(2));
    const int r_v = static_cast<int>(v_act.size(3));
    const int K = static_cast<int>(conv_w.size(1));
    const int64_t n_ch64 = (static_cast<int64_t>(T) + 15ll) / 16ll;
    TORCH_CHECK(n_ch64 >= 0ll && n_ch64 <= 2147483647ll, "T exceeds n_ch int32 limit");
    const int n_ch = static_cast<int>(n_ch64);
    const int64_t qkv_dim = 2ll * static_cast<int64_t>(H_k) * r_k + static_cast<int64_t>(H_v) * r_v;
    TORCH_CHECK(r_k > 0 && r_k <= 128 && H_k > 0 && H_v > 0 && (H_v % H_k) == 0 && r_v > 0 && K > 0, "Invalid DeltaNet bwd dims");
    TORCH_CHECK(static_cast<int64_t>(B) * H_v <= 65535ll, "B * H_v exceeds CUDA grid.y limit");
    TORCH_CHECK(qkv_pre.size(0) == B && qkv_pre.size(1) == T && qkv_pre.size(2) == qkv_dim && conv_w.size(0) == qkv_dim, "qkv/conv_w shape mismatch");
    TORCH_CHECK(k_norm.sizes() == q_norm.sizes() && v_act.size(0) == B && v_act.size(1) == T && d_out.sizes() == v_act.sizes(), "q/k/v/d_out shape mismatch");
    TORCH_CHECK(a_proj.size(0) == B && a_proj.size(1) == T && a_proj.size(2) == H_v && b_proj.sizes() == a_proj.sizes()
                && g_log.sizes() == a_proj.sizes() && beta.sizes() == a_proj.sizes()
                && A_log.size(0) == H_v && dt_bias.size(0) == H_v, "gate tensor shape mismatch");
    TORCH_CHECK(TA_mat.size(0) == B && TA_mat.size(1) == H_v && TA_mat.size(2) == n_ch && TA_mat.size(3) == 2
                && TA_mat.size(4) == 16 && TA_mat.size(5) == 16, "TA_mat shape mismatch");
    TORCH_CHECK(chunk_meta.size(0) == B && chunk_meta.size(1) == H_v && chunk_meta.size(2) == n_ch && chunk_meta.size(3) == 33, "chunk_meta shape mismatch");
    TORCH_CHECK(s_ckpt.size(0) == B && s_ckpt.size(1) == H_v && s_ckpt.size(2) == n_ch && s_ckpt.size(3) == r_v && s_ckpt.size(4) == r_k, "s_ckpt shape mismatch");

    const float* cb_ptr = nullptr;
    if (conv_b_opt.has_value()) {
        check_plain_cuda(*conv_b_opt, "conv_b", 1);
        TORCH_CHECK(conv_b_opt->device() == dev && conv_b_opt->scalar_type() == torch::kFloat32 && conv_b_opt->size(0) == qkv_dim, "conv_b mismatch");
        cb_ptr = conv_b_opt->data_ptr<float>();
    }
    const int64_t* seg_ptr = nullptr;
    if (seg_opt.has_value()) {
        check_plain_cuda(*seg_opt, "seg", 2);
        TORCH_CHECK(seg_opt->device() == dev && seg_opt->scalar_type() == torch::kInt64 && seg_opt->size(0) == B && seg_opt->size(1) == T, "seg mismatch");
        seg_ptr = seg_opt->data_ptr<int64_t>();
    }
    const float* dsf_ptr = nullptr;
    if (d_s_final_opt.has_value()) {
        check_plain_cuda(*d_s_final_opt, "d_s_final", 4);
        TORCH_CHECK(d_s_final_opt->device() == dev && d_s_final_opt->scalar_type() == torch::kFloat32
                    && d_s_final_opt->size(0) == B && d_s_final_opt->size(1) == H_v
                    && d_s_final_opt->size(2) == r_v && d_s_final_opt->size(3) == r_k, "d_s_final mismatch");
        dsf_ptr = d_s_final_opt->data_ptr<float>();
    }

    c10::cuda::CUDAGuard guard(qkv_pre.device());
    auto f32_opts = q_norm.options().dtype(torch::kFloat32);
    auto d_q = torch::zeros({B, T, H_k, r_k}, f32_opts);
    auto d_k = torch::zeros({B, T, H_k, r_k}, f32_opts);
    auto d_v = torch::empty({B, T, H_v, r_v}, f32_opts);
    auto d_g = torch::empty({B, T, H_v}, f32_opts);
    auto d_beta = torch::zeros({B, T, H_v}, f32_opts);
    auto d_TA = torch::zeros({B, H_v, n_ch, 2, 16, 16}, f32_opts);
    auto d_meta = torch::zeros({B, H_v, n_ch, 33}, f32_opts);

    auto d_qkv_pre = torch::zeros({B, T, qkv_dim}, f32_opts);
    auto d_conv_w = torch::zeros({qkv_dim, K}, f32_opts);
    auto d_conv_b = conv_b_opt.has_value() ? torch::zeros({qkv_dim}, f32_opts) : torch::empty({0}, f32_opts);
    auto d_a_proj = torch::empty({B, T, H_v}, f32_opts);
    auto d_b_proj = torch::empty({B, T, H_v}, f32_opts);
    auto d_A_log = torch::zeros({H_v}, f32_opts);
    auto d_dt_bias = torch::zeros({H_v}, f32_opts);

    if (B > 0 && T > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dim3 grd_st(static_cast<unsigned int>(ceil_div_i(r_v, 4)), static_cast<unsigned int>(B * H_v));
        const size_t smem_bwd = static_cast<size_t>(40 * r_k + 945) * sizeof(float);
        chord_v70_mk::chord_v73_delta_wy_state_bwd_bf16<<<grd_st, 128, smem_bwd, stream>>>(
            q_norm.data_ptr<float>(), k_norm.data_ptr<float>(), v_act.data_ptr<float>(),
            beta.data_ptr<float>(), TA_mat.data_ptr<float>(), chunk_meta.data_ptr<float>(),
            s_ckpt.data_ptr<float>(), d_out.data_ptr<float>(), dsf_ptr,
            d_q.data_ptr<float>(), d_k.data_ptr<float>(), d_v.data_ptr<float>(),
            d_beta.data_ptr<float>(), d_TA.data_ptr<float>(), d_meta.data_ptr<float>(),
            B, T, H_k, H_v, r_k, r_v, n_ch
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        dim3 grd_prep(static_cast<unsigned int>(n_ch), static_cast<unsigned int>(B * H_v));
        chord_v70_mk::chord_v73_delta_wy_prep_bwd_bf16<<<grd_prep, 128, 0, stream>>>(
            q_norm.data_ptr<float>(), k_norm.data_ptr<float>(), g_log.data_ptr<float>(),
            beta.data_ptr<float>(), seg_ptr, d_TA.data_ptr<float>(), d_meta.data_ptr<float>(),
            d_q.data_ptr<float>(), d_k.data_ptr<float>(), d_g.data_ptr<float>(), d_beta.data_ptr<float>(),
            B, T, H_k, H_v, r_k, n_ch
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const int64_t total_jobs = static_cast<int64_t>(B) * T * (2 * H_k + H_v);
        const int grd_conv = v73_grid_cap((total_jobs + 3ll) / 4ll);
        chord_v70_mk::chord_v73_delta_conv_l2_gate_bwd_bf16<<<grd_conv, 128, 0, stream>>>(
            qkv_pre.data_ptr(), conv_w.data_ptr<float>(), cb_ptr,
            a_proj.data_ptr<float>(), b_proj.data_ptr<float>(),
            A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), seg_ptr,
            d_q.data_ptr<float>(), d_k.data_ptr<float>(), d_v.data_ptr<float>(),
            d_g.data_ptr<float>(), d_beta.data_ptr<float>(),
            d_qkv_pre.data_ptr<float>(), d_conv_w.data_ptr<float>(),
            conv_b_opt.has_value() ? d_conv_b.data_ptr<float>() : nullptr,
            d_a_proj.data_ptr<float>(), d_b_proj.data_ptr<float>(),
            d_A_log.data_ptr<float>(), d_dt_bias.data_ptr<float>(),
            B, T, H_k, H_v, r_k, r_v, K, dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {d_qkv_pre.to(qkv_pre.scalar_type()), d_conv_w, d_conv_b, d_a_proj, d_b_proj, d_A_log, d_dt_bias};
}

// ---- Pillar 3: Flash-Style Register-Resident paged_secant (summarize + flash fwd/bwd) ----

std::vector<torch::Tensor> v73_paged_secant_summarize_fwd_binding(
    torch::Tensor k_in, torch::Tensor v_in, torch::Tensor page_tok, torch::Tensor page_val, bool need_dkv
) {
    check_plain_cuda(k_in, "k_in", 4);
    check_plain_cuda(v_in, "v_in", 4);
    check_plain_cuda(page_tok, "page_tok", 3);
    check_plain_cuda(page_val, "page_val", 2);
    TORCH_CHECK(k_in.device() == v_in.device() && k_in.device() == page_tok.device() && k_in.device() == page_val.device(), "Device mismatch");
    TORCH_CHECK(k_in.sizes() == v_in.sizes() && k_in.scalar_type() == v_in.scalar_type(), "k/v mismatch");
    TORCH_CHECK(page_tok.scalar_type() == torch::kInt64 && page_val.scalar_type() == torch::kUInt8, "page_tok/page_val dtype mismatch");
    const int dc = v73_dtype_code(k_in.scalar_type(), "k_in");
    TORCH_CHECK(k_in.size(0) <= 2147483583ll && k_in.size(1) <= 2147483583ll
                && k_in.size(2) <= 2147483583ll && k_in.size(3) <= 2147483583ll
                && page_tok.size(1) <= 2147483583ll && page_tok.size(2) <= 64ll,
                "summarize_fwd dimensions exceed int32/P<=64 bounds");
    const int B = static_cast<int>(k_in.size(0));
    const int T = static_cast<int>(k_in.size(1));
    const int H_kv = static_cast<int>(k_in.size(2));
    const int d_h = static_cast<int>(k_in.size(3));
    const int N_p = static_cast<int>(page_tok.size(1));
    const int P = static_cast<int>(page_tok.size(2));
    TORCH_CHECK(d_h > 0 && H_kv > 0 && T >= 0 && page_tok.size(0) == B && page_val.size(0) == B && page_val.size(1) == N_p && P > 0 && P <= 64, "page metadata mismatch");

    c10::cuda::CUDAGuard guard(k_in.device());
    auto f32_opts = k_in.options().dtype(torch::kFloat32);
    auto kv_bar_sum = torch::zeros({B, H_kv, N_p, 2, d_h}, f32_opts);
    auto r_k = torch::zeros({B, H_kv, N_p}, f32_opts);
    auto argmax_j = torch::full({B, H_kv, N_p}, -1, k_in.options().dtype(torch::kInt32));
    auto dkv_out = need_dkv ? torch::zeros({B, H_kv, N_p, P, 2, d_h}, f32_opts) : torch::empty({0}, f32_opts);
    const int64_t total_p = static_cast<int64_t>(B) * H_kv * N_p;
    if (total_p > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const int grd = v73_grid_cap((total_p + 3ll) / 4ll);
        chord_v70_mk::chord_v73_paged_secant_summarize_fwd_bf16<<<grd, 128, 0, stream>>>(
            k_in.data_ptr(), v_in.data_ptr(),
            page_tok.data_ptr<int64_t>(), page_val.data_ptr<uint8_t>(),
            kv_bar_sum.data_ptr<float>(), r_k.data_ptr<float>(), argmax_j.data_ptr<int32_t>(),
            need_dkv ? dkv_out.data_ptr<float>() : nullptr,
            B, T, H_kv, N_p, P, d_h, dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {kv_bar_sum, r_k, argmax_j, dkv_out};
}

void v73_paged_secant_summarize_bwd_binding(
    torch::Tensor k_in, torch::Tensor page_tok, torch::Tensor page_val,
    torch::Tensor kv_bar_sum, torch::Tensor r_k_in, torch::Tensor argmax_j,
    torch::Tensor d_kv_bar_sum, torch::Tensor d_r_k,
    c10::optional<torch::Tensor> d_dkv_opt,
    torch::Tensor dk_out, torch::Tensor dv_out
) {
    check_plain_cuda(k_in, "k_in", 4);
    check_plain_cuda(page_tok, "page_tok", 3);
    check_plain_cuda(page_val, "page_val", 2);
    check_plain_cuda(kv_bar_sum, "kv_bar_sum", 5);
    check_plain_cuda(r_k_in, "r_k_in", 3);
    check_plain_cuda(argmax_j, "argmax_j", 3);
    check_plain_cuda(d_kv_bar_sum, "d_kv_bar_sum", 5);
    check_plain_cuda(d_r_k, "d_r_k", 3);
    check_writable_cuda(dk_out, "dk_out", 4);
    check_writable_cuda(dv_out, "dv_out", 4);
    check_no_overlap(dk_out, dv_out, "dk_out", "dv_out");
    check_no_overlap(dk_out, k_in, "dk_out", "k_in");
    check_no_overlap(dv_out, k_in, "dv_out", "k_in");
    check_no_overlap(dk_out, page_tok, "dk_out", "page_tok");
    check_no_overlap(dv_out, page_tok, "dv_out", "page_tok");
    check_no_overlap(dk_out, page_val, "dk_out", "page_val");
    check_no_overlap(dv_out, page_val, "dv_out", "page_val");
    check_no_overlap(dk_out, kv_bar_sum, "dk_out", "kv_bar_sum");
    check_no_overlap(dv_out, kv_bar_sum, "dv_out", "kv_bar_sum");
    check_no_overlap(dk_out, r_k_in, "dk_out", "r_k_in");
    check_no_overlap(dv_out, r_k_in, "dv_out", "r_k_in");
    check_no_overlap(dk_out, argmax_j, "dk_out", "argmax_j");
    check_no_overlap(dv_out, argmax_j, "dv_out", "argmax_j");
    check_no_overlap(dk_out, d_kv_bar_sum, "dk_out", "d_kv_bar_sum");
    check_no_overlap(dv_out, d_kv_bar_sum, "dv_out", "d_kv_bar_sum");
    check_no_overlap(dk_out, d_r_k, "dk_out", "d_r_k");
    check_no_overlap(dv_out, d_r_k, "dv_out", "d_r_k");
    TORCH_CHECK(k_in.device() == page_tok.device() && k_in.device() == page_val.device()
                && k_in.device() == kv_bar_sum.device() && k_in.device() == r_k_in.device()
                && k_in.device() == argmax_j.device() && k_in.device() == d_kv_bar_sum.device()
                && k_in.device() == d_r_k.device() && k_in.device() == dk_out.device()
                && k_in.device() == dv_out.device(), "Device mismatch in summarize_bwd");
    TORCH_CHECK(dk_out.scalar_type() == torch::kFloat32 && dv_out.scalar_type() == torch::kFloat32
                && kv_bar_sum.scalar_type() == torch::kFloat32 && r_k_in.scalar_type() == torch::kFloat32
                && argmax_j.scalar_type() == torch::kInt32 && d_kv_bar_sum.scalar_type() == torch::kFloat32
                && d_r_k.scalar_type() == torch::kFloat32 && page_tok.scalar_type() == torch::kInt64
                && page_val.scalar_type() == torch::kUInt8, "Dtype mismatch in summarize_bwd");
    const int dc = v73_dtype_code(k_in.scalar_type(), "k_in");
    TORCH_CHECK(k_in.size(0) <= 2147483583ll && k_in.size(1) <= 2147483583ll
                && k_in.size(2) <= 2147483583ll && k_in.size(3) <= 2147483583ll
                && page_tok.size(1) <= 2147483583ll && page_tok.size(2) <= 64ll,
                "summarize_bwd dimensions exceed int32/P<=64 bounds");
    const int B = static_cast<int>(k_in.size(0));
    const int T = static_cast<int>(k_in.size(1));
    const int H_kv = static_cast<int>(k_in.size(2));
    const int d_h = static_cast<int>(k_in.size(3));
    const int N_p = static_cast<int>(page_tok.size(1));
    const int P = static_cast<int>(page_tok.size(2));
    TORCH_CHECK(d_h > 0 && H_kv > 0 && T >= 0 && P > 0 && P <= 64
                && dk_out.sizes() == k_in.sizes() && dv_out.sizes() == k_in.sizes()
                && page_tok.size(0) == B && page_val.size(0) == B && page_val.size(1) == N_p
                && kv_bar_sum.size(0) == B && kv_bar_sum.size(1) == H_kv && kv_bar_sum.size(2) == N_p
                && kv_bar_sum.size(3) == 2 && kv_bar_sum.size(4) == d_h
                && kv_bar_sum.sizes() == d_kv_bar_sum.sizes()
                && r_k_in.size(0) == B && r_k_in.size(1) == H_kv && r_k_in.size(2) == N_p
                && r_k_in.sizes() == d_r_k.sizes() && argmax_j.sizes() == r_k_in.sizes(),
                "Shape mismatch in summarize_bwd");
    const float* ddkv_ptr = nullptr;
    if (d_dkv_opt.has_value()) {
        check_plain_cuda(*d_dkv_opt, "d_dkv_in", 6);
        check_no_overlap(dk_out, *d_dkv_opt, "dk_out", "d_dkv_in");
        check_no_overlap(dv_out, *d_dkv_opt, "dv_out", "d_dkv_in");
        TORCH_CHECK(d_dkv_opt->device() == k_in.device() && d_dkv_opt->scalar_type() == torch::kFloat32
                    && d_dkv_opt->size(0) == B && d_dkv_opt->size(1) == H_kv && d_dkv_opt->size(2) == N_p
                    && d_dkv_opt->size(3) == P && d_dkv_opt->size(4) == 2 && d_dkv_opt->size(5) == d_h,
                    "d_dkv_in mismatch");
        ddkv_ptr = d_dkv_opt->data_ptr<float>();
    }

    c10::cuda::CUDAGuard guard(k_in.device());
    const int64_t total_p = static_cast<int64_t>(B) * H_kv * N_p;
    if (total_p > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const int grd = v73_grid_cap((total_p + 3ll) / 4ll);
        chord_v70_mk::chord_v73_paged_secant_summarize_bwd_bf16<<<grd, 128, 0, stream>>>(
            k_in.data_ptr(), page_tok.data_ptr<int64_t>(), page_val.data_ptr<uint8_t>(),
            kv_bar_sum.data_ptr<float>(), r_k_in.data_ptr<float>(), argmax_j.data_ptr<int32_t>(),
            d_kv_bar_sum.data_ptr<float>(), d_r_k.data_ptr<float>(), ddkv_ptr,
            dk_out.data_ptr<float>(), dv_out.data_ptr<float>(),
            B, T, H_kv, N_p, P, d_h, dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dk_out.unsafeGetTensorImpl()->bump_version();
        dv_out.unsafeGetTensorImpl()->bump_version();
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v73_paged_secant_flash_fwd_binding(
    torch::Tensor q_in, torch::Tensor k_in, torch::Tensor v_in,
    c10::optional<torch::Tensor> gate_opt,
    torch::Tensor meta_bt,
    c10::optional<torch::Tensor> kv_bar_sum_opt,
    c10::optional<torch::Tensor> r_k_opt,
    c10::optional<torch::Tensor> u_kv_opt,
    int P, double q_scale, bool save_for_bwd
) {
    check_plain_cuda(q_in, "q_in", 4);
    check_plain_cuda(k_in, "k_in", 4);
    check_plain_cuda(v_in, "v_in", 4);
    check_plain_cuda(meta_bt, "meta_bt", 3);
    const int dc = v73_dtype_code(q_in.scalar_type(), "q_in");
    TORCH_CHECK(q_in.device() == k_in.device() && q_in.device() == v_in.device() && q_in.device() == meta_bt.device(), "Device mismatch");
    TORCH_CHECK(k_in.scalar_type() == q_in.scalar_type() && v_in.scalar_type() == q_in.scalar_type(), "q/k/v dtype mismatch");
    TORCH_CHECK(q_in.size(0) <= 2147483583ll && q_in.size(1) <= 2147483583ll
                && q_in.size(2) <= 2147483583ll && q_in.size(3) > 0 && q_in.size(3) <= 256ll
                && k_in.size(2) <= 2147483583ll, "flash_fwd dimensions exceed int32 bounds");
    const int B = static_cast<int>(q_in.size(0));
    const int T = static_cast<int>(q_in.size(1));
    const int H_q = static_cast<int>(q_in.size(2));
    const int d_h = static_cast<int>(q_in.size(3));
    const int H_kv = static_cast<int>(k_in.size(2));
    TORCH_CHECK(P > 0 && P <= 64 && std::isfinite(q_scale) && d_h > 0 && d_h <= 256 && H_kv > 0 && (H_q % H_kv) == 0 && static_cast<int64_t>(B) * H_q <= 65535ll, "Invalid Flash paged_secant dims");
    TORCH_CHECK(k_in.size(0) == B && k_in.size(1) == T && k_in.size(3) == d_h && v_in.sizes() == k_in.sizes(), "k/v shape mismatch");
    TORCH_CHECK(meta_bt.scalar_type() == torch::kInt64 && meta_bt.size(0) == B && meta_bt.size(1) == T && meta_bt.size(2) == 3, "meta_bt mismatch");
    TORCH_CHECK(kv_bar_sum_opt.has_value() == r_k_opt.has_value(), "kv_bar_sum and r_k must both be provided or both omitted");

    const void* g_ptr = nullptr;
    if (gate_opt.has_value()) {
        check_plain_cuda(*gate_opt, "gate", 4);
        TORCH_CHECK(gate_opt->device() == q_in.device() && gate_opt->sizes() == q_in.sizes() && gate_opt->scalar_type() == q_in.scalar_type(), "gate mismatch");
        g_ptr = gate_opt->data_ptr();
    }
    int N_p = 0;
    const float* kvbs_ptr = nullptr;
    const float* rk_ptr = nullptr;
    if (kv_bar_sum_opt.has_value() && r_k_opt.has_value()) {
        check_plain_cuda(*kv_bar_sum_opt, "kv_bar_sum", 5);
        check_plain_cuda(*r_k_opt, "r_k", 3);
        TORCH_CHECK(kv_bar_sum_opt->device() == q_in.device() && r_k_opt->device() == q_in.device()
                    && kv_bar_sum_opt->scalar_type() == torch::kFloat32 && r_k_opt->scalar_type() == torch::kFloat32, "page summary device/dtype mismatch");
        TORCH_CHECK(kv_bar_sum_opt->size(2) >= 0 && kv_bar_sum_opt->size(2) <= 2147483583ll, "N_p exceeds int32 bounds");
        N_p = static_cast<int>(kv_bar_sum_opt->size(2));
        TORCH_CHECK(kv_bar_sum_opt->size(0) == B && kv_bar_sum_opt->size(1) == H_kv && kv_bar_sum_opt->size(3) == 2 && kv_bar_sum_opt->size(4) == d_h
                    && r_k_opt->size(0) == B && r_k_opt->size(1) == H_kv && r_k_opt->size(2) == N_p, "page summary shape mismatch");
        kvbs_ptr = kv_bar_sum_opt->data_ptr<float>();
        rk_ptr = r_k_opt->data_ptr<float>();
    }
    int r_eff = 0;
    const float* ukv_ptr = nullptr;
    if (u_kv_opt.has_value() && u_kv_opt->numel() > 0) {
        check_plain_cuda(*u_kv_opt, "u_kv", 6);
        TORCH_CHECK(u_kv_opt->size(3) >= 0 && u_kv_opt->size(3) <= 2147483583ll, "r_eff exceeds int32 bounds");
        TORCH_CHECK(u_kv_opt->device() == q_in.device() && u_kv_opt->scalar_type() == torch::kFloat32
                    && u_kv_opt->size(0) == B && u_kv_opt->size(1) == H_kv && u_kv_opt->size(2) == N_p
                    && u_kv_opt->size(4) == 2 && u_kv_opt->size(5) == d_h, "u_kv mismatch");
        r_eff = static_cast<int>(u_kv_opt->size(3));
        ukv_ptr = u_kv_opt->data_ptr<float>();
    }

    c10::cuda::CUDAGuard guard(q_in.device());
    auto y_out = torch::empty_like(q_in);
    auto o_pre = save_for_bwd ? torch::empty({B, T, H_q, d_h}, q_in.options().dtype(torch::kFloat32)) : torch::empty({0}, q_in.options().dtype(torch::kFloat32));
    auto ml_out = save_for_bwd ? torch::empty({B, H_q, T, 2}, q_in.options().dtype(torch::kFloat32)) : torch::empty({0}, q_in.options().dtype(torch::kFloat32));
    if (B > 0 && T > 0 && H_q > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dim3 grd(static_cast<unsigned int>(v73_grid_cap(ceil_div_i(T, 4))), static_cast<unsigned int>(B * H_q));
        chord_v70_mk::chord_v73_paged_secant_flash_fwd_bf16<<<grd, 128, 0, stream>>>(
            q_in.data_ptr(), k_in.data_ptr(), v_in.data_ptr(), g_ptr,
            meta_bt.data_ptr<int64_t>(), kvbs_ptr, rk_ptr, ukv_ptr,
            y_out.data_ptr(),
            save_for_bwd ? o_pre.data_ptr<float>() : nullptr,
            save_for_bwd ? ml_out.data_ptr<float>() : nullptr,
            B, T, H_q, H_kv, d_h, N_p, P, r_eff, static_cast<float>(q_scale), dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return std::make_tuple(y_out, o_pre, ml_out);
}

std::vector<torch::Tensor> v73_paged_secant_flash_bwd_binding(
    torch::Tensor dy_in, torch::Tensor q_in, torch::Tensor k_in, torch::Tensor v_in,
    c10::optional<torch::Tensor> gate_opt,
    torch::Tensor o_pre_in, torch::Tensor ml_in, torch::Tensor meta_bt,
    c10::optional<torch::Tensor> kv_bar_sum_opt,
    c10::optional<torch::Tensor> r_k_opt,
    c10::optional<torch::Tensor> u_kv_opt,
    int P, double q_scale, bool need_du_kv
) {
    check_plain_cuda(dy_in, "dy_in", 4);
    check_plain_cuda(q_in, "q_in", 4);
    check_plain_cuda(k_in, "k_in", 4);
    check_plain_cuda(v_in, "v_in", 4);
    check_plain_cuda(o_pre_in, "o_pre_in", 4);
    check_plain_cuda(ml_in, "ml_in", 4);
    check_plain_cuda(meta_bt, "meta_bt", 3);
    const int dc = v73_dtype_code(q_in.scalar_type(), "q_in");
    const auto dev = q_in.device();
    TORCH_CHECK(dy_in.device() == dev && k_in.device() == dev && v_in.device() == dev
                && o_pre_in.device() == dev && ml_in.device() == dev && meta_bt.device() == dev, "Device mismatch in flash_bwd");
    TORCH_CHECK(dy_in.scalar_type() == q_in.scalar_type() && k_in.scalar_type() == q_in.scalar_type()
                && v_in.scalar_type() == q_in.scalar_type() && o_pre_in.scalar_type() == torch::kFloat32
                && ml_in.scalar_type() == torch::kFloat32 && meta_bt.scalar_type() == torch::kInt64, "Dtype mismatch in flash_bwd");
    TORCH_CHECK(q_in.size(0) <= 2147483583ll && q_in.size(1) <= 2147483583ll
                && q_in.size(2) <= 2147483583ll && q_in.size(3) > 0 && q_in.size(3) <= 256ll
                && k_in.size(2) <= 2147483583ll, "flash_bwd dimensions exceed int32 bounds");
    const int B = static_cast<int>(q_in.size(0));
    const int T = static_cast<int>(q_in.size(1));
    const int H_q = static_cast<int>(q_in.size(2));
    const int d_h = static_cast<int>(q_in.size(3));
    const int H_kv = static_cast<int>(k_in.size(2));
    TORCH_CHECK(P > 0 && P <= 64 && std::isfinite(q_scale) && d_h > 0 && d_h <= 256 && H_kv > 0 && (H_q % H_kv) == 0 && static_cast<int64_t>(B) * H_q <= 65535ll, "Invalid Flash paged_secant bwd dims");
    TORCH_CHECK(dy_in.sizes() == q_in.sizes() && o_pre_in.sizes() == q_in.sizes()
                && k_in.size(0) == B && k_in.size(1) == T && k_in.size(3) == d_h && v_in.sizes() == k_in.sizes()
                && ml_in.size(0) == B && ml_in.size(1) == H_q && ml_in.size(2) == T && ml_in.size(3) == 2
                && meta_bt.size(0) == B && meta_bt.size(1) == T && meta_bt.size(2) == 3, "Shape mismatch in flash_bwd");
    TORCH_CHECK(kv_bar_sum_opt.has_value() == r_k_opt.has_value(), "kv_bar_sum and r_k must both be provided or both omitted");

    const void* g_ptr = nullptr;
    if (gate_opt.has_value()) {
        check_plain_cuda(*gate_opt, "gate", 4);
        TORCH_CHECK(gate_opt->device() == dev && gate_opt->sizes() == q_in.sizes() && gate_opt->scalar_type() == q_in.scalar_type(), "gate mismatch");
        g_ptr = gate_opt->data_ptr();
    }
    int N_p = 0;
    const float* kvbs_ptr = nullptr;
    const float* rk_ptr = nullptr;
    if (kv_bar_sum_opt.has_value() && r_k_opt.has_value()) {
        check_plain_cuda(*kv_bar_sum_opt, "kv_bar_sum", 5);
        check_plain_cuda(*r_k_opt, "r_k", 3);
        TORCH_CHECK(kv_bar_sum_opt->device() == dev && r_k_opt->device() == dev
                    && kv_bar_sum_opt->scalar_type() == torch::kFloat32 && r_k_opt->scalar_type() == torch::kFloat32, "page summary mismatch");
        TORCH_CHECK(kv_bar_sum_opt->size(2) >= 0 && kv_bar_sum_opt->size(2) <= 2147483583ll, "N_p exceeds int32 bounds");
        N_p = static_cast<int>(kv_bar_sum_opt->size(2));
        TORCH_CHECK(kv_bar_sum_opt->size(0) == B && kv_bar_sum_opt->size(1) == H_kv
                    && kv_bar_sum_opt->size(3) == 2 && kv_bar_sum_opt->size(4) == d_h
                    && r_k_opt->size(0) == B && r_k_opt->size(1) == H_kv && r_k_opt->size(2) == N_p,
                    "page summary shape mismatch in flash_bwd");
        kvbs_ptr = kv_bar_sum_opt->data_ptr<float>();
        rk_ptr = r_k_opt->data_ptr<float>();
    }
    int r_eff = 0;
    const float* ukv_ptr = nullptr;
    if (u_kv_opt.has_value() && u_kv_opt->numel() > 0) {
        check_plain_cuda(*u_kv_opt, "u_kv", 6);
        TORCH_CHECK(u_kv_opt->size(3) >= 0 && u_kv_opt->size(3) <= 2147483583ll, "r_eff exceeds int32 bounds");
        TORCH_CHECK(u_kv_opt->device() == dev && u_kv_opt->scalar_type() == torch::kFloat32
                    && u_kv_opt->size(0) == B && u_kv_opt->size(1) == H_kv && u_kv_opt->size(2) == N_p
                    && u_kv_opt->size(4) == 2 && u_kv_opt->size(5) == d_h,
                    "u_kv mismatch in flash_bwd");
        r_eff = static_cast<int>(u_kv_opt->size(3));
        ukv_ptr = u_kv_opt->data_ptr<float>();
    }

    c10::cuda::CUDAGuard guard(q_in.device());
    auto f32_opts = q_in.options().dtype(torch::kFloat32);
    auto dq_out = torch::empty({B, T, H_q, d_h}, f32_opts);
    auto dk_out = torch::zeros({B, T, H_kv, d_h}, f32_opts);
    auto dv_out = torch::zeros({B, T, H_kv, d_h}, f32_opts);
    auto dgate_out = gate_opt.has_value() ? torch::empty({B, T, H_q, d_h}, f32_opts) : torch::empty({0}, f32_opts);
    auto dkv_bar_sum = (N_p > 0) ? torch::zeros({B, H_kv, N_p, 2, d_h}, f32_opts) : torch::empty({0}, f32_opts);
    auto dr_k = (N_p > 0) ? torch::zeros({B, H_kv, N_p}, f32_opts) : torch::empty({0}, f32_opts);
    auto du_kv = (N_p > 0 && r_eff > 0 && need_du_kv) ? torch::zeros({B, H_kv, N_p, r_eff, 2, d_h}, f32_opts) : torch::empty({0}, f32_opts);

    if (B > 0 && T > 0 && H_q > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dim3 grd(static_cast<unsigned int>(v73_grid_cap(ceil_div_i(T, 4))), static_cast<unsigned int>(B * H_q));
        chord_v70_mk::chord_v73_paged_secant_flash_bwd_bf16<<<grd, 128, 0, stream>>>(
            dy_in.data_ptr(), q_in.data_ptr(), k_in.data_ptr(), v_in.data_ptr(), g_ptr,
            o_pre_in.data_ptr<float>(), ml_in.data_ptr<float>(), meta_bt.data_ptr<int64_t>(),
            kvbs_ptr, rk_ptr, ukv_ptr,
            dq_out.data_ptr<float>(), dk_out.data_ptr<float>(), dv_out.data_ptr<float>(),
            gate_opt.has_value() ? dgate_out.data_ptr<float>() : nullptr,
            (N_p > 0) ? dkv_bar_sum.data_ptr<float>() : nullptr,
            (N_p > 0) ? dr_k.data_ptr<float>() : nullptr,
            (N_p > 0 && r_eff > 0 && need_du_kv) ? du_kv.data_ptr<float>() : nullptr,
            B, T, H_q, H_kv, d_h, N_p, P, r_eff, static_cast<float>(q_scale), dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dq_out, dk_out, dv_out, dgate_out, dkv_bar_sum, dr_k, du_kv};
}

// ---- Pillar 4: Fused Multi-Tensor O6 Pre-NS & Post-NS Guard+Update ----

std::vector<torch::Tensor> v73_o6_pre_ns_fused_binding(
    torch::Tensor grad_in,      // [N_blk, D] (fp32/fp16/bf16)
    torch::Tensor mom_fp32,     // [N_blk, D] (fp32, updated in-place if commit_mom)
    double beta,
    bool nesterov,
    double eps,
    int out_dtype_code,         // 0=fp32, 2=bf16
    bool commit_mom
) {
    check_plain_cuda(grad_in, "grad_in", 2);
    if (commit_mom) {
        check_writable_cuda(mom_fp32, "mom_fp32", 2);
        check_no_overlap(mom_fp32, grad_in, "mom_fp32", "grad_in");
    } else {
        check_plain_cuda(mom_fp32, "mom_fp32", 2);
    }
    TORCH_CHECK(grad_in.device() == mom_fp32.device() && grad_in.sizes() == mom_fp32.sizes(), "grad/mom mismatch");
    TORCH_CHECK(mom_fp32.scalar_type() == torch::kFloat32, "mom_fp32 must be float32");
    TORCH_CHECK(out_dtype_code == 0 || out_dtype_code == 2, "out_dtype_code must be 0 (fp32) or 2 (bf16)");
    const int g_dc = v73_dtype_code(grad_in.scalar_type(), "grad_in");
    const int N_blk = static_cast<int>(grad_in.size(0));
    TORCH_CHECK(N_blk <= 65535, "N_blk exceeds CUDA grid.y limit");
    const int64_t D = grad_in.size(1);

    c10::cuda::CUDAGuard guard(grad_in.device());
    auto out_st = (out_dtype_code == 2) ? torch::kBFloat16 : torch::kFloat32;
    auto x0_out = torch::zeros({N_blk, D}, grad_in.options().dtype(out_st));
    auto g_eff = torch::empty({N_blk, D}, grad_in.options().dtype(torch::kFloat32));
    auto stats_out = torch::zeros({N_blk, 4}, grad_in.options().dtype(torch::kFloat64));
    auto nnz_out = torch::zeros({N_blk}, grad_in.options().dtype(torch::kInt64));
    auto fin_out = torch::ones({N_blk}, grad_in.options().dtype(torch::kInt32));
    if (N_blk > 0 && D > 0) {
        const int n_parts = v73_grid_cap((D + 255ll) / 256ll, 256);
        auto part_buf = torch::empty({N_blk, n_parts, 5}, grad_in.options().dtype(torch::kFloat64));
        const float beta_f = static_cast<float>(beta);
        const float omb_f = static_cast<float>(1.0 - beta);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dim3 grd(static_cast<unsigned int>(n_parts), static_cast<unsigned int>(N_blk));
        chord_v70_mk::chord_v73_o6_pre_ns_stats_f32<<<grd, 256, 0, stream>>>(
            grad_in.data_ptr(), mom_fp32.data_ptr<float>(), g_eff.data_ptr<float>(),
            part_buf.data_ptr<double>(), nnz_out.data_ptr<int64_t>(), fin_out.data_ptr<int32_t>(),
            N_blk, D, g_dc, beta_f, omb_f, nesterov ? 1 : 0
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        chord_v70_mk::chord_v73_o6_pre_ns_fused_bf16<<<grd, 256, 0, stream>>>(
            grad_in.data_ptr(), mom_fp32.data_ptr<float>(), g_eff.data_ptr<float>(),
            part_buf.data_ptr<double>(), fin_out.data_ptr<int32_t>(),
            x0_out.data_ptr(), stats_out.data_ptr<double>(),
            N_blk, D, n_parts, g_dc, out_dtype_code, beta_f, omb_f, eps, commit_mom ? 1 : 0
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (commit_mom) mom_fp32.unsafeGetTensorImpl()->bump_version();
    } else if (N_blk > 0) {
        stats_out.select(1, 2).fill_(1.0);
        if (!std::isfinite(beta) || !std::isfinite(1.0 - beta)) fin_out.zero_();
    }
    return {x0_out, g_eff, stats_out, nnz_out, fin_out};
}

std::tuple<torch::Tensor, torch::Tensor> v73_o6_post_ns_higham_ip_binding(
    torch::Tensor y_out, torch::Tensor g_raw, torch::Tensor stats_in
) {
    check_plain_cuda(y_out, "y_out", 2);
    check_plain_cuda(g_raw, "g_raw", 2);
    check_plain_cuda(stats_in, "stats_in", 2);
    TORCH_CHECK(y_out.device() == g_raw.device() && y_out.device() == stats_in.device(), "Device mismatch");
    TORCH_CHECK(y_out.sizes() == g_raw.sizes() && stats_in.scalar_type() == torch::kFloat64, "shape/dtype mismatch");
    const int y_dc = v73_dtype_code(y_out.scalar_type(), "y_out");
    const int g_dc = v73_dtype_code(g_raw.scalar_type(), "g_raw");
    const int N_blk = static_cast<int>(y_out.size(0));
    TORCH_CHECK(N_blk <= 65535, "N_blk exceeds CUDA grid.y limit");
    const int64_t D = y_out.size(1);
    TORCH_CHECK(stats_in.size(0) == N_blk && stats_in.size(1) == 4, "stats_in must be [N_blk, 4]");

    c10::cuda::CUDAGuard guard(y_out.device());
    auto ip_stats = torch::zeros({N_blk, 3}, y_out.options().dtype(torch::kFloat64));
    auto fin_y = torch::ones({N_blk}, y_out.options().dtype(torch::kInt32));
    if (N_blk > 0 && D > 0) {
        const int64_t n_b64 = (D + 63ll) >> 6;
        const int grd_x = v73_grid_cap((n_b64 + 7ll) / 8ll, 256);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dim3 grd(static_cast<unsigned int>(grd_x), static_cast<unsigned int>(N_blk));
        chord_v70_mk::chord_v73_o6_post_ns_higham_ip_f32<<<grd, 256, 0, stream>>>(
            y_out.data_ptr(), g_raw.data_ptr(), stats_in.data_ptr<double>(),
            ip_stats.data_ptr<double>(), fin_y.data_ptr<int32_t>(),
            N_blk, D, y_dc, g_dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (N_blk > 0) {
        auto sg_col = stats_in.select(1, 2);
        fin_y.copy_((torch::isfinite(sg_col) & (sg_col > 0.0)).to(torch::kInt32));
    }
    return std::make_tuple(ip_stats, fin_y);
}

torch::Tensor v73_o6_post_ns_guard_update_fused_binding(
    torch::Tensor w_fp32,
    c10::optional<torch::Tensor> w_bf16_shadow_opt,
    torch::Tensor u_final,
    torch::Tensor step_wd,
    bool has_box, double box_lo, double box_hi, bool commit
) {
    if (commit) {
        check_writable_cuda(w_fp32, "w_fp32", 2);
        check_no_overlap(w_fp32, u_final, "w_fp32", "u_final");
        check_no_overlap(w_fp32, step_wd, "w_fp32", "step_wd");
    } else {
        check_plain_cuda(w_fp32, "w_fp32", 2);
    }
    check_plain_cuda(u_final, "u_final", 2);
    check_plain_cuda(step_wd, "step_wd", 2);
    TORCH_CHECK(w_fp32.scalar_type() == torch::kFloat32 && step_wd.scalar_type() == torch::kFloat32, "w_fp32/step_wd must be fp32");
    TORCH_CHECK(w_fp32.device() == u_final.device() && w_fp32.device() == step_wd.device(), "Device mismatch");
    TORCH_CHECK(w_fp32.sizes() == u_final.sizes(), "w/u shape mismatch");
    const int u_dc = v73_dtype_code(u_final.scalar_type(), "u_final");
    const int N_blk = static_cast<int>(w_fp32.size(0));
    TORCH_CHECK(N_blk <= 65535, "N_blk exceeds CUDA grid.y limit");
    const int64_t D = w_fp32.size(1);
    TORCH_CHECK(step_wd.size(0) == N_blk && step_wd.size(1) == 2, "step_wd must be [N_blk, 2]");
    TORCH_CHECK(!has_box || (std::isfinite(box_lo) && std::isfinite(box_hi) && box_lo <= box_hi), "Invalid box_bounds");

    void* shadow_ptr = nullptr;
    if (w_bf16_shadow_opt.has_value()) {
        if (commit) {
            check_writable_cuda(*w_bf16_shadow_opt, "w_bf16_shadow", 2);
            check_no_overlap(*w_bf16_shadow_opt, w_fp32, "w_bf16_shadow", "w_fp32");
            check_no_overlap(*w_bf16_shadow_opt, u_final, "w_bf16_shadow", "u_final");
            check_no_overlap(*w_bf16_shadow_opt, step_wd, "w_bf16_shadow", "step_wd");
        } else {
            check_plain_cuda(*w_bf16_shadow_opt, "w_bf16_shadow", 2);
        }
        TORCH_CHECK(w_bf16_shadow_opt->device() == w_fp32.device()
                    && w_bf16_shadow_opt->scalar_type() == torch::kBFloat16
                    && w_bf16_shadow_opt->sizes() == w_fp32.sizes(), "shadow mismatch");
        shadow_ptr = w_bf16_shadow_opt->data_ptr();
    }

    c10::cuda::CUDAGuard guard(w_fp32.device());
    auto fin_out = torch::ones({N_blk}, w_fp32.options().dtype(torch::kInt32));
    if (N_blk > 0 && D > 0) {
        const int grd_x = v73_grid_cap((D + 255ll) / 256ll, 256);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dim3 grd(static_cast<unsigned int>(grd_x), static_cast<unsigned int>(N_blk));
        // B11: Always run Pass 1 validation (commit=0); when commit=true, run gated Pass 2 (0 writes on failed blocks!)
        chord_v70_mk::chord_v73_o6_post_ns_guard_update_fused_bf16<<<grd, 256, 0, stream>>>(
            w_fp32.data_ptr<float>(), shadow_ptr, u_final.data_ptr(),
            step_wd.data_ptr<float>(), fin_out.data_ptr<int32_t>(),
            N_blk, D, u_dc, has_box ? 1 : 0, static_cast<float>(box_lo), static_cast<float>(box_hi), 0
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (commit) {
            chord_v70_mk::chord_v73_o6_post_ns_guard_update_fused_bf16<<<grd, 256, 0, stream>>>(
                w_fp32.data_ptr<float>(), shadow_ptr, u_final.data_ptr(),
                step_wd.data_ptr<float>(), fin_out.data_ptr<int32_t>(),
                N_blk, D, u_dc, has_box ? 1 : 0, static_cast<float>(box_lo), static_cast<float>(box_hi), 1
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            w_fp32.unsafeGetTensorImpl()->bump_version();
            if (w_bf16_shadow_opt.has_value()) w_bf16_shadow_opt->unsafeGetTensorImpl()->bump_version();
        }
    } else if (N_blk > 0) {
        auto sw_ok = torch::isfinite(step_wd).all(1).to(torch::kInt32);
        if (has_box && (!std::isfinite(box_lo) || !std::isfinite(box_hi))) sw_ok.zero_();
        fin_out.copy_(sw_ok);
    }
    return fin_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("v70_clos3_b2_matvec_cuda", &v70_clos3_b2_matvec_binding, "Fused SM 7.5 Clos-3 B2 LSQR matvec");
    m.def("v70_clos3_b2_rmatvec_cuda", &v70_clos3_b2_rmatvec_binding, "Fused SM 7.5 Clos-3 B2 LSQR rmatvec");
    m.def("v70_clos3_b3_matvec_cuda", &v70_clos3_b3_matvec_binding, "Fused SM 7.5 Clos-3 B3 LSQR matvec");
    m.def("v70_clos3_b3_rmatvec_cuda", &v70_clos3_b3_rmatvec_binding, "Fused SM 7.5 Clos-3 B3 LSQR rmatvec");
    m.def("v70_clos3_reconstruct_err_cuda", &v70_clos3_reconstruct_err_binding, "Fused SM 7.5 Clos-3 reconstruct + err^2");
    m.def("v70_swiglu_conflict_gram_cuda", &v70_swiglu_conflict_gram_binding, "Fused SM 7.5 SwiGLU conflict Gram");
    m.def("v70_delta_postread_fwd_cuda", &v70_delta_postread_fwd_binding, "Fused SM 7.5 Gated DeltaNet post-read forward");
    m.def("v70_delta_postread_bwd_cuda", &v70_delta_postread_bwd_binding, "Fused SM 7.5 Gated DeltaNet post-read backward");
    m.def("v70_conj4_silu_fwd_cuda", &v70_conj4_silu_fwd_binding, "Fused SM 7.5 SegConjConv4SiLU forward");
    m.def("v70_conj4_silu_bwd_cuda", &v70_conj4_silu_bwd_binding, "Fused SM 7.5 SegConjConv4SiLU backward");
    m.def("v70_rmsnorm_gated_fwd_cuda", &v70_rmsnorm_gated_fwd_binding, "Fused SM 7.5 RMSNormGated forward");
    m.def("v70_rmsnorm_gated_bwd_cuda", &v70_rmsnorm_gated_bwd_binding, "Fused SM 7.5 RMSNormGated backward");
    m.def("v70_vocab_o6_chunk_cuda", &v70_vocab_o6_chunk_binding, "Fused SM 7.5 Chunked Vocab Guarded O6 step");
    m.def("v73_swiglu_act_fwd_cuda", &v73_swiglu_act_fwd_binding, "Chord v7.3 128-bit BF16 SwiGLU act fwd");
    m.def("v73_swiglu_act_bwd_cuda", &v73_swiglu_act_bwd_binding, "Chord v7.3 64-bit BF16 SwiGLU act bwd");
    m.def("v73_res_rmsnorm_fwd_cuda", &v73_res_rmsnorm_fwd_binding, "Chord v7.3 Fused ResidualAdd+RMSNorm fwd");
    m.def("v73_res_rmsnorm_bwd_cuda", &v73_res_rmsnorm_bwd_binding, "Chord v7.3 Fused ResidualAdd+RMSNorm bwd");
    m.def("v73_qk_norm_partial_rope_fwd_cuda", &v73_qk_norm_partial_rope_fwd_binding, "Chord v7.3 Fused QK-Norm+Partial-RoPE fwd");
    m.def("v73_qk_norm_partial_rope_bwd_cuda", &v73_qk_norm_partial_rope_bwd_binding, "Chord v7.3 Fused QK-Norm+Partial-RoPE bwd");
    m.def("v73_rmsnorm_gated_fwd_cuda", &v73_rmsnorm_gated_fwd_binding, "Chord v7.3 Fused BF16 RMSNormGated fwd");
    m.def("v73_rmsnorm_gated_bwd_cuda", &v73_rmsnorm_gated_bwd_binding, "Chord v7.3 Fused BF16 RMSNormGated bwd");
    m.def("v73_delta_wy_fwd_cuda", &v73_delta_wy_fwd_binding, "Chord v7.3 Chunkwise-WY GatedDeltaNet C=16 fwd");
    m.def("v73_delta_wy_bwd_cuda", &v73_delta_wy_bwd_binding, "Chord v7.3 Chunkwise-WY GatedDeltaNet C=16 bwd");
    m.def("v73_paged_secant_summarize_fwd_cuda", &v73_paged_secant_summarize_fwd_binding, "Chord v7.3 paged_secant page summary fwd");
    m.def("v73_paged_secant_summarize_bwd_cuda", &v73_paged_secant_summarize_bwd_binding, "Chord v7.3 paged_secant page summary bwd");
    m.def("v73_paged_secant_flash_fwd_cuda", &v73_paged_secant_flash_fwd_binding, "Chord v7.3 Flash paged_secant attn fwd");
    m.def("v73_paged_secant_flash_bwd_cuda", &v73_paged_secant_flash_bwd_binding, "Chord v7.3 Flash paged_secant attn bwd");
    m.def("v73_o6_pre_ns_fused_cuda", &v73_o6_pre_ns_fused_binding, "Chord v7.3 Fused O6 Pre-NS lassq+mom+X0");
    m.def("v73_o6_post_ns_higham_ip_cuda", &v73_o6_post_ns_higham_ip_binding, "Chord v7.3 Fused O6 Post-NS Higham blocked-64 IP");
    m.def("v73_o6_post_ns_guard_update_fused_cuda", &v73_o6_post_ns_guard_update_fused_binding, "Chord v7.3 Fused O6 Post-NS guard+shadow update");
}
"""

EXPECTED_V70_KERNEL_NAMES: tuple[str, ...] = (
    "chord_v70_clos3_b2_matvec_f32",
    "chord_v70_clos3_b2_matvec_f64",
    "chord_v70_clos3_b2_rmatvec_f32",
    "chord_v70_clos3_b2_rmatvec_f64",
    "chord_v70_clos3_b3_matvec_f32",
    "chord_v70_clos3_b3_matvec_f64",
    "chord_v70_clos3_b3_rmatvec_f32",
    "chord_v70_clos3_b3_rmatvec_f64",
    "chord_v70_clos3_reconstruct_err_f32",
    "chord_v70_clos3_reconstruct_err_f64",
    "chord_v70_swiglu_conflict_gram_f32",
    "chord_v70_swiglu_conflict_gram_f64",
    "chord_v70_delta_postread_fwd_f32",
    "chord_v70_delta_postread_bwd_f32",
    "chord_v70_conj4_silu_fwd_f32",
    "chord_v70_conj4_silu_bwd_f32",
    "chord_v70_rmsnorm_gated_fwd_f32",
    "chord_v70_rmsnorm_gated_bwd_f32",
    "chord_v70_vocab_o6_chunk_f32",
)

EXPECTED_V73_KERNEL_NAMES: tuple[str, ...] = (
    "chord_v73_swiglu_act_fwd_bf16",
    "chord_v73_swiglu_act_fwd_generic",
    "chord_v73_swiglu_act_bwd_bf16",
    "chord_v73_swiglu_act_bwd_generic",
    "chord_v73_res_rmsnorm_fwd_bf16",
    "chord_v73_res_rmsnorm_bwd_bf16",
    "chord_v73_qk_norm_partial_rope_fwd_bf16",
    "chord_v73_qk_norm_partial_rope_bwd_bf16",
    "chord_v73_rmsnorm_gated_fwd_bf16",
    "chord_v73_rmsnorm_gated_bwd_bf16",
    "chord_v73_o6_pre_ns_stats_f32",
    "chord_v73_o6_pre_ns_fused_bf16",
    "chord_v73_o6_post_ns_higham_ip_f32",
    "chord_v73_o6_post_ns_guard_update_fused_bf16",
    "chord_v73_delta_wy_prep_fwd_bf16",
    "chord_v73_delta_wy_state_fwd_bf16",
    "chord_v73_delta_wy_state_bwd_bf16",
    "chord_v73_delta_wy_prep_bwd_bf16",
    "chord_v73_delta_conv_l2_gate_bwd_bf16",
    "chord_v73_paged_secant_summarize_fwd_bf16",
    "chord_v73_paged_secant_summarize_bwd_bf16",
    "chord_v73_paged_secant_flash_fwd_bf16",
    "chord_v73_paged_secant_flash_bwd_bf16",
)

V73_KERNEL_REG_CAPS: dict[str, int] = {
    "chord_v73_swiglu_act_fwd_bf16": 32,
    "chord_v73_swiglu_act_fwd_generic": 32,
    "chord_v73_swiglu_act_bwd_bf16": 32,
    "chord_v73_swiglu_act_bwd_generic": 32,
    "chord_v73_res_rmsnorm_fwd_bf16": 40,
    "chord_v73_res_rmsnorm_bwd_bf16": 40,
    "chord_v73_qk_norm_partial_rope_fwd_bf16": 48,
    "chord_v73_qk_norm_partial_rope_bwd_bf16": 48,
    "chord_v73_rmsnorm_gated_fwd_bf16": 48,
    "chord_v73_rmsnorm_gated_bwd_bf16": 48,
    "chord_v73_o6_pre_ns_stats_f32": 48,
    "chord_v73_o6_pre_ns_fused_bf16": 48,
    "chord_v73_o6_post_ns_higham_ip_f32": 48,
    "chord_v73_o6_post_ns_guard_update_fused_bf16": 48,
    "chord_v73_delta_wy_prep_fwd_bf16": 64,
    "chord_v73_delta_wy_state_fwd_bf16": 64,
    "chord_v73_delta_wy_state_bwd_bf16": 64,
    "chord_v73_delta_wy_prep_bwd_bf16": 64,
    "chord_v73_delta_conv_l2_gate_bwd_bf16": 64,
    "chord_v73_paged_secant_summarize_fwd_bf16": 64,
    "chord_v73_paged_secant_summarize_bwd_bf16": 64,
    "chord_v73_paged_secant_flash_fwd_bf16": 64,
    "chord_v73_paged_secant_flash_bwd_bf16": 64,
}

V73_KERNEL_SM89_MIN_OCC: dict[str, float] = {
    k: (100.0 if cap <= 40 else (83.3 if cap <= 48 else 66.6))
    for k, cap in V73_KERNEL_REG_CAPS.items()
}

# ============================================================================
# SECTION 3: JIT Extension Loader & Offline SM 7.5 NVRTC + nvJitLink + g++ Gate
# ============================================================================

_V70_EXT: Any = None
_V70_EXT_TRIED: bool = False
_V70_EXT_ERROR: str | None = None


def build_v70_cuda_extension(*, strict: bool = False, verbose: bool = False) -> Any:
    """Lazy-compile the unified Chord v7.0 SM 7.5 CUDA megakernel extension on CUDA."""
    global _V70_EXT, _V70_EXT_TRIED, _V70_EXT_ERROR
    if _V70_EXT is not None:
        return _V70_EXT
    if _V70_EXT_TRIED and not strict:
        return None
    if not torch.cuda.is_available():
        _V70_EXT_TRIED = True
        _V70_EXT_ERROR = "CUDA not available"
        if strict:
            raise RuntimeError(_V70_EXT_ERROR)
        return None
    _V70_EXT_TRIED = True
    try:
        from torch.utils.cpp_extension import load_inline

        full_src = _V70_CUDA_KERNELS_SRC + "\n" + _V70_CUDA_BINDINGS_SRC
        sig = hashlib.sha256(full_src.encode("utf-8")).hexdigest()[:12]
        _V70_EXT = load_inline(
            name=f"chord_v70_megakernel_{sig}",
            cpp_sources=[],
            cuda_sources=[full_src],
            extra_cuda_cflags=["-O3"],
            verbose=bool(verbose),
        )
        _V70_EXT_ERROR = None
        return _V70_EXT
    except Exception as exc:
        _V70_EXT_ERROR = f"{type(exc).__name__}: {exc}"
        if strict:
            raise
        return None


def megakernel_available() -> bool:
    """Return True iff CUDA is available and the v7.0 CUDA megakernel extension is ready."""
    if not torch.cuda.is_available():
        return False
    return build_v70_cuda_extension(strict=False) is not None


is_v70_cuda_megakernel_available = megakernel_available


def _find_nvidia_lib(pattern: str, exclude_substr: str = "") -> str | None:
    cands: list[str] = []
    for base in sys.path:
        cands.extend(glob.glob(os.path.join(base, "nvidia", "*", "lib", pattern)))
        cands.extend(glob.glob(os.path.join(base, "nvidia", "*", "*", "lib", pattern)))
    for sys_dir in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"):
        if os.path.isdir(sys_dir):
            cands.extend(glob.glob(os.path.join(sys_dir, pattern)))
    for hit in sorted(set(cands)):
        if exclude_substr and exclude_substr in os.path.basename(hit):
            continue
        return hit
    return None


def _compute_sm_occ_pct(regs: int, arch: str) -> float:
    """Compute theoretical register-limited SM warp occupancy (%) on sm_89 (48 warps/SM) or sm_75 (32 warps/SM)."""
    max_warps = 48 if arch == "89" else 32
    regs_per_warp = ((regs * 32 + 255) // 256) * 256
    warps_per_subp = (16384 // regs_per_warp) if regs_per_warp > 0 else (max_warps // 4)
    active_warps = min(max_warps, warps_per_subp * 4)
    return round(100.0 * float(active_warps) / float(max_warps), 1)


def _compile_and_verify_arch_offline(arch: str) -> dict[str, dict[str, Any]]:
    """Compile ALL 42 v7.0+v7.3 kernels for `compute_{arch}` / `sm_{arch}` via NVRTC + nvJitLink (ptxas -v -Werror -O3)."""
    nvrtc_path = _find_nvidia_lib("libnvrtc.so*", exclude_substr="builtins")
    if nvrtc_path is None:
        raise RuntimeError("libnvrtc.so not found in Python environment")
    nvrtc = ctypes.CDLL(nvrtc_path)

    src_bytes = _V70_CUDA_KERNELS_SRC.encode("utf-8")
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, b"cuda_v70_megakernel.cu", 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed with rc={rc}")
    try:
        opts = (ctypes.c_char_p * 2)(f"--gpu-architecture=compute_{arch}".encode("utf-8"), b"--std=c++17")
        compile_rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
        log_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
        nvrtc.nvrtcGetProgramLog(prog, log_buf)
        nvrtc_log = log_buf.value.decode("utf-8", errors="replace").strip()
        if compile_rc != 0:
            raise RuntimeError(f"NVRTC compute_{arch} compile failed (rc={compile_rc}):\n{nvrtc_log}")
        if nvrtc_log:
            raise RuntimeError(f"NVRTC compute_{arch} emitted warnings/messages (zero warnings required):\n{nvrtc_log}")

        ptx_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        nvrtc.nvrtcGetPTX(prog, ptx_buf)
        ptx_text = ptx_buf.value.decode("utf-8", errors="replace")
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    all_expected = EXPECTED_V70_KERNEL_NAMES + EXPECTED_V73_KERNEL_NAMES
    missing_ptx = [k for k in all_expected if f".entry {k}" not in ptx_text]
    if missing_ptx:
        raise RuntimeError(f"Missing expected .entry kernels in compute_{arch} PTX: {missing_ptx}")
    local_decls = re.findall(r"^\s*\.local\b.*$", ptx_text, flags=re.MULTILINE)
    if local_decls:
        raise RuntimeError(f"compute_{arch} PTX contains .local stack declarations (register spill risk): {local_decls[:5]}")

    jl_path = _find_nvidia_lib("libnvJitLink.so*")
    if jl_path is None:
        raise RuntimeError("libnvJitLink.so not found in Python environment")
    jl = ctypes.CDLL(jl_path)
    handle = ctypes.c_void_p()
    jopts = (ctypes.c_char_p * 4)(f"-arch=sm_{arch}".encode("utf-8"), b"-Xptxas=-v", b"-Xptxas=-Werror", b"-O3")
    rc = jl.nvJitLinkCreate(ctypes.byref(handle), 4, jopts)
    if rc != 0:
        raise RuntimeError(f"nvJitLinkCreate (sm_{arch}) failed with rc={rc}")
    try:
        ptx_raw = ptx_text.encode("utf-8")
        rc_add = jl.nvJitLinkAddData(handle, 2, ptx_raw, len(ptx_raw), b"cuda_v70_megakernel.ptx")
        rc_cmp = jl.nvJitLinkComplete(handle) if rc_add == 0 else rc_add
        err_sz = ctypes.c_size_t()
        jl.nvJitLinkGetErrorLogSize(handle, ctypes.byref(err_sz))
        err_buf = ctypes.create_string_buffer(max(1, err_sz.value))
        if err_sz.value > 0:
            jl.nvJitLinkGetErrorLog(handle, err_buf)
        err_log = err_buf.value.decode("utf-8", errors="replace").strip()

        info_sz = ctypes.c_size_t()
        jl.nvJitLinkGetInfoLogSize(handle, ctypes.byref(info_sz))
        info_buf = ctypes.create_string_buffer(max(1, info_sz.value))
        if info_sz.value > 0:
            jl.nvJitLinkGetInfoLog(handle, info_buf)
        info_log = info_buf.value.decode("utf-8", errors="replace")

        if rc_cmp != 0:
            raise RuntimeError(f"nvJitLink SM {arch} assembly failed (rc={rc_cmp}):\n{err_log}\n{info_log}")
        non_info_err = [
            ln for ln in err_log.splitlines()
            if ln.strip() and not re.match(r"^\s*ptxas\s+(?:info\s*:|\.)", ln)
        ]
        if non_info_err:
            raise RuntimeError(f"nvJitLink SM {arch} emitted warnings/errors:\n" + "\n".join(non_info_err))
    finally:
        jl.nvJitLinkDestroy(ctypes.byref(handle))

    kernel_stats: dict[str, dict[str, Any]] = {}
    cur_k: str | None = None
    combined_log = info_log + ("\n" + err_log if err_log else "")
    for line in combined_log.splitlines():
        m_ent = re.search(r"Compiling entry function '([^']+)'", line)
        if not m_ent:
            m_ent = re.search(r"Function properties for\s+([A-Za-z0-9_]+)", line)
        if m_ent:
            cur_k = m_ent.group(1)
            kernel_stats.setdefault(
                cur_k, {"regs": 0, "smem_bytes": 0, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0}
            )
            continue
        if cur_k is not None:
            m_sp = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", line)
            if m_sp:
                kernel_stats[cur_k]["stack_bytes"] = int(m_sp.group(1))
                kernel_stats[cur_k]["spill_stores"] = int(m_sp.group(2))
                kernel_stats[cur_k]["spill_loads"] = int(m_sp.group(3))
            m_rg = re.search(r"Used\s+(\d+)\s+registers", line)
            if m_rg:
                kernel_stats[cur_k]["regs"] = int(m_rg.group(1))
            m_sm = re.search(r"(\d+)\s+bytes smem", line)
            if m_sm:
                kernel_stats[cur_k]["smem_bytes"] = int(m_sm.group(1))

    missing_sass = [k for k in all_expected if k not in kernel_stats]
    if missing_sass:
        raise RuntimeError(f"Missing kernels in SM {arch} ptxas output: {missing_sass}")

    for k, st in kernel_stats.items():
        if st["regs"] <= 0:
            raise RuntimeError(f"Failed to parse SM {arch} register count for {k}: {st}")
        if st["stack_bytes"] != 0 or st["spill_stores"] != 0 or st["spill_loads"] != 0:
            raise RuntimeError(f"SM {arch} register spill detected in {k}: {st}")
        if st["smem_bytes"] > 48000:
            raise RuntimeError(f"SM {arch} static SMEM > 48000 B in {k}: {st}")
        occ_pct = _compute_sm_occ_pct(int(st["regs"]), arch)
        st["occ_pct"] = occ_pct
        if k in V73_KERNEL_REG_CAPS:
            cap = V73_KERNEL_REG_CAPS[k]
            if int(st["regs"]) > cap:
                raise RuntimeError(f"SM {arch} register cap exceeded in {k}: {st['regs']} > {cap}")
            if arch == "89":
                min_occ = V73_KERNEL_SM89_MIN_OCC[k]
                if occ_pct < min_occ:
                    raise RuntimeError(f"SM 89 occupancy below target in {k}: {occ_pct}% < {min_occ}%")
    return kernel_stats


def verify_sm75_v70_megakernels_offline(*, check_gpp: bool = True, check_sm89: bool = True) -> dict[str, Any]:
    """Compile ALL 42 v7.0+v7.3 kernels via NVRTC + nvJitLink (ptxas SASS) on BOTH SM 7.5 and SM 8.9
    with strict register caps & 0/0/0 spills, and syntax-check ATen/PyBind11 host bindings via g++ -std=c++20 -Werror."""
    kernel_stats = _compile_and_verify_arch_offline("75")
    sm89_stats = _compile_and_verify_arch_offline("89") if check_sm89 else {}

    gpp_ok = False
    if check_gpp:
        import sysconfig
        from torch.utils.cpp_extension import include_paths

        py_inc = sysconfig.get_path("include")
        cu_incs = [p for b in sys.path for p in glob.glob(os.path.join(b, "nvidia", "*", "include"))]
        src_nocomment = re.sub(r"//[^\n]*", "", _V70_CUDA_KERNELS_SRC)
        decl_lines = [
            "#include <cstdint>",
            "namespace chord_v70_mk {",
            "template <typename... LArgs> inline void _chk_launch(LArgs&&...) {}",
        ]
        extracted_kernels: set[str] = set()
        for m_sig in re.finditer(
            r'extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w+)\s*(\([^)]*\))\s*\{',
            src_nocomment,
            flags=re.DOTALL,
        ):
            k_name, k_params = m_sig.group(1), m_sig.group(2).replace("__restrict__", "")
            extracted_kernels.add(k_name)
            decl_lines.append(f"inline void {k_name}{k_params} {{}}")
        all_expected = EXPECTED_V70_KERNEL_NAMES + EXPECTED_V73_KERNEL_NAMES
        missing_decls = [k for k in all_expected if k not in extracted_kernels]
        if missing_decls:
            raise RuntimeError(f"Failed to extract host-check declarations for kernels: {missing_decls}")
        decl_lines.append("}")
        stub_bindings = re.sub(
            r"(chord_v70_mk::\w+)<<<([^>]+)>>>\s*\(",
            r"chord_v70_mk::_chk_launch(\2); \1(",
            _V70_CUDA_BINDINGS_SRC,
        )
        host_cpp = "\n".join(decl_lines) + "\n" + stub_bindings + "\n"
        with tempfile.TemporaryDirectory() as td:
            cu_root = next((p for p in cu_incs if os.path.isfile(os.path.join(p, "cuda_runtime.h"))), None)
            if cu_root is not None and not os.path.isdir(os.path.join(cu_root, "crt")):
                crt_dir = os.path.join(td, "crt")
                os.makedirs(crt_dir, exist_ok=True)
                with open(os.path.join(crt_dir, "host_config.h"), "w", encoding="utf-8") as fh:
                    fh.write("#pragma once\n")
                with open(os.path.join(crt_dir, "host_defines.h"), "w", encoding="utf-8") as fh:
                    fh.write(
                        "#pragma once\n"
                        "#define __host__\n#define __device__\n#define __global__\n"
                        "#define __shared__\n#define __constant__\n#define __managed__\n"
                        "#define __forceinline__ inline\n#define __noinline__\n"
                        "#define __align__(n) __attribute__((aligned(n)))\n"
                        "#define __builtin_align__(n) __attribute__((aligned(n)))\n"
                        "#define __device_builtin__\n"
                        "#define __device_builtin_texture_type__\n"
                        "#define __device_builtin_surface_type__\n"
                        "#define __cudart_builtin__\n#define CUDART_CB\n#define CUDARTAPI\n"
                        "#define __location__(a)\n"
                        "#define __CUDART_API\n#define __CUDART_API_PER_THREAD\n"
                    )
            cpp_path = os.path.join(td, "v70_bindings_check.cpp")
            with open(cpp_path, "w", encoding="utf-8") as fh:
                fh.write(host_cpp)
            cmd = [
                "g++", "-fsyntax-only", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                "-Wno-unused-parameter",
                "-DTORCH_EXTENSION_NAME=chord_v70_mk_check",
                "-isystem", td,
                "-isystem", py_inc,
            ]
            for inc in include_paths() + cu_incs:
                cmd.extend(["-isystem", inc])
            cmd.append(cpp_path)
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"g++ host-wrapper syntax check failed:\n{proc.stderr}")
            gpp_ok = True

    return {
        "nvrtc_sm75_ok": True,
        "nvrtc_sm89_ok": bool(check_sm89),
        "nvrtc_warnings": 0,
        "ptx_local_decls": 0,
        "nvjitlink_sm75_ok": True,
        "nvjitlink_sm89_ok": bool(check_sm89),
        "v73_reg_caps_ok": True,
        "gpp_host_syntax_ok": gpp_ok,
        "kernel_count": len(kernel_stats),
        "v70_kernel_count": len(EXPECTED_V70_KERNEL_NAMES),
        "v73_kernel_count": len(EXPECTED_V73_KERNEL_NAMES),
        "max_smem_bytes": max(int(st["smem_bytes"]) for st in kernel_stats.values()),
        "total_stack_bytes": sum(int(st["stack_bytes"]) for st in kernel_stats.values()),
        "total_spill_stores": sum(int(st["spill_stores"]) for st in kernel_stats.values()),
        "total_spill_loads": sum(int(st["spill_loads"]) for st in kernel_stats.values()),
        "sm89_total_stack_bytes": sum(int(st["stack_bytes"]) for st in sm89_stats.values()),
        "sm89_total_spill_stores": sum(int(st["spill_stores"]) for st in sm89_stats.values()),
        "sm89_total_spill_loads": sum(int(st["spill_loads"]) for st in sm89_stats.values()),
        "kernels": kernel_stats,
        "sm89_kernels": sm89_stats,
    }


def verify_v73_sm89_sm75_megakernels_offline(*, check_gpp: bool = True) -> dict[str, Any]:
    """Alias for dual-architecture SM 8.9 (L4) + SM 7.5 (T4) NVRTC + nvJitLink + g++ offline verification."""
    return verify_sm75_v70_megakernels_offline(check_gpp=check_gpp, check_sm89=True)


# ============================================================================
# SECTION 4A: Family A Python Wrappers (Fused ATG Compiler Operators)
# ============================================================================

def _prepare_plain_f32_f64(t: torch.Tensor, name: str) -> torch.Tensor:
    if t.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} must be float32 or float64, got {t.dtype}")
    return t.detach().resolve_conj().resolve_neg().contiguous()


def _promote_f32_f64(*tensors: torch.Tensor | None) -> tuple[torch.dtype, list[torch.Tensor | None]]:
    non_none = [t for t in tensors if t is not None]
    target_dt = torch.float64 if any(t.dtype == torch.float64 for t in non_none) else torch.float32
    out: list[torch.Tensor | None] = []
    for t in tensors:
        if t is None:
            out.append(None)
        elif t.dtype != target_dt:
            out.append(t.to(dtype=target_dt).contiguous())
        else:
            out.append(t)
    return target_dt, out


def v70_clos3_lsqr_matvec_cuda(
    b3_g: torch.Tensor,
    b1_s: torch.Tensor,
    x_var: torch.Tensor,
    *,
    col_scale: torch.Tensor | None = None,
    return_norm_sq: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-launch SM 7.5 B2 LSQR matvec: `einsum("ids,sij,jsn->dn", b3_g, x_eff, b1_s)`."""
    b3_c = _prepare_plain_f32_f64(b3_g, "b3_g")
    b1_c = _prepare_plain_f32_f64(b1_s, "b1_s")
    x_c = _prepare_plain_f32_f64(x_var, "x_var")
    cs_c = None if col_scale is None else _prepare_plain_f32_f64(col_scale, "col_scale")
    _, (b3_c, b1_c, x_c, cs_c) = _promote_f32_f64(b3_c, b1_c, x_c, cs_c)
    assert b3_c is not None and b1_c is not None and x_c is not None
    if b3_c.ndim != 3 or b1_c.ndim != 3 or x_c.ndim != 3:
        raise ValueError("Expected 3D tensors b3_g [b, m_out, a_mid], b1_s [b, a_mid, m_in], x_var [a_mid, b, b]")
    b, m_out, a_mid = b3_c.shape
    if b1_c.shape[0] != b or b1_c.shape[1] != a_mid or tuple(x_c.shape) != (a_mid, b, b):
        raise ValueError(f"Shape mismatch: b3_g={tuple(b3_c.shape)}, b1_s={tuple(b1_c.shape)}, x_var={tuple(x_c.shape)}")
    if cs_c is not None and tuple(cs_c.shape) != tuple(x_c.shape):
        raise ValueError(f"col_scale shape {tuple(cs_c.shape)} != x_var shape {tuple(x_c.shape)}")

    if (
        b3_c.is_cuda
        and b1_c.device == b3_c.device
        and x_c.device == b3_c.device
        and (cs_c is None or cs_c.device == b3_c.device)
    ):
        ext = build_v70_cuda_extension(strict=False)
        if ext is not None:
            y, nsq = ext.v70_clos3_b2_matvec_cuda(b3_c, b1_c, x_c, cs_c, bool(return_norm_sq))
            return (y, nsq.squeeze(0)) if return_norm_sq else y

    with torch.amp.autocast(device_type=b3_c.device.type, enabled=False):
        x_eff = x_c if cs_c is None else (x_c * cs_c)
        # Flattened GEMM avoids allocating [a_mid, m_out, m_in] (closes A4!)
        b3_t = b3_c.permute(2, 1, 0)  # [a_mid, m_out, b]
        tmp = torch.bmm(b3_t, x_eff)  # [a_mid, m_out, b]
        tmp_2d = tmp.permute(1, 0, 2).reshape(m_out, a_mid * b)
        b1_2d = b1_c.permute(1, 0, 2).reshape(a_mid * b, b1_c.shape[2])
        y = tmp_2d @ b1_2d  # [m_out, m_in]
        if return_norm_sq:
            nsq = (y.double() * y.double()).sum()
            return y, nsq
        return y


def v70_clos3_lsqr_rmatvec_cuda(
    b3_g: torch.Tensor,
    b1_s: torch.Tensor,
    u_mat: torch.Tensor,
    *,
    col_scale: torch.Tensor | None = None,
    return_norm_sq: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-launch SM 7.5 B2 LSQR adjoint: `einsum("ids,dn,jsn->sij", b3_g, u_mat, b1_s)` (* col_scale)."""
    b3_c = _prepare_plain_f32_f64(b3_g, "b3_g")
    b1_c = _prepare_plain_f32_f64(b1_s, "b1_s")
    u_c = _prepare_plain_f32_f64(u_mat, "u_mat")
    cs_c = None if col_scale is None else _prepare_plain_f32_f64(col_scale, "col_scale")
    _, (b3_c, b1_c, u_c, cs_c) = _promote_f32_f64(b3_c, b1_c, u_c, cs_c)
    assert b3_c is not None and b1_c is not None and u_c is not None
    if b3_c.ndim != 3 or b1_c.ndim != 3 or u_c.ndim != 2:
        raise ValueError("Expected b3_g [b, m_out, a_mid], b1_s [b, a_mid, m_in], u_mat [m_out, m_in]")
    b, m_out, a_mid = b3_c.shape
    m_in = b1_c.shape[2]
    if b1_c.shape[0] != b or b1_c.shape[1] != a_mid or tuple(u_c.shape) != (m_out, m_in):
        raise ValueError(f"Shape mismatch: b3_g={tuple(b3_c.shape)}, b1_s={tuple(b1_c.shape)}, u_mat={tuple(u_c.shape)}")
    if cs_c is not None and tuple(cs_c.shape) != (a_mid, b, b):
        raise ValueError(f"col_scale shape {tuple(cs_c.shape)} != {(a_mid, b, b)}")

    if (
        b3_c.is_cuda
        and b1_c.device == b3_c.device
        and u_c.device == b3_c.device
        and (cs_c is None or cs_c.device == b3_c.device)
    ):
        ext = build_v70_cuda_extension(strict=False)
        if ext is not None:
            out, nsq = ext.v70_clos3_b2_rmatvec_cuda(b3_c, b1_c, u_c, cs_c, bool(return_norm_sq))
            return (out, nsq.squeeze(0)) if return_norm_sq else out

    with torch.amp.autocast(device_type=b3_c.device.type, enabled=False):
        # ub[j, s, d] -> [a_mid, d, j]
        b1_flat = b1_c.reshape(b * a_mid, m_in)
        ub = (u_c @ b1_flat.transpose(0, 1)).reshape(m_out, b, a_mid).permute(2, 0, 1)  # [a_mid, m_out, b]
        b3_t = b3_c.permute(2, 0, 1)  # [a_mid, b, m_out]
        out = torch.bmm(b3_t, ub)  # [a_mid, b, b]
        if cs_c is not None:
            out = out * cs_c
        if return_norm_sq:
            nsq = (out.double() * out.double()).sum()
            return out, nsq
        return out


def v70_clos3_b3_lsqr_matvec_cuda(
    gl_blk: torch.Tensor,
    y_s: torch.Tensor,
    x_var: torch.Tensor,
) -> torch.Tensor:
    """Fused 1-launch SM 7.5 B3 LSQR matvec: `einsum("dip,ips,isn->dn", gl_blk, x_var, y_s)`."""
    gl_c = _prepare_plain_f32_f64(gl_blk, "gl_blk")
    ys_c = _prepare_plain_f32_f64(y_s, "y_s")
    x_c = _prepare_plain_f32_f64(x_var, "x_var")
    _, (gl_c, ys_c, x_c) = _promote_f32_f64(gl_c, ys_c, x_c)
    assert gl_c is not None and ys_c is not None and x_c is not None
    if gl_c.ndim != 3 or ys_c.ndim != 3 or x_c.ndim != 3:
        raise ValueError("Expected 3D tensors gl_blk [m_out, b, a_out], y_s [b, a_mid, m_in], x_var [b, a_out, a_mid]")
    m_out, b, a_out = gl_c.shape
    a_mid = ys_c.shape[1]
    if ys_c.shape[0] != b or tuple(x_c.shape) != (b, a_out, a_mid):
        raise ValueError(f"Shape mismatch: gl_blk={tuple(gl_c.shape)}, y_s={tuple(ys_c.shape)}, x_var={tuple(x_c.shape)}")

    if gl_c.is_cuda and ys_c.device == gl_c.device and x_c.device == gl_c.device:
        ext = build_v70_cuda_extension(strict=False)
        if ext is not None:
            return ext.v70_clos3_b3_matvec_cuda(gl_c, ys_c, x_c)

    with torch.amp.autocast(device_type=gl_c.device.type, enabled=False):
        gl_t = gl_c.permute(1, 0, 2)  # [b, m_out, a_out]
        tmp = torch.bmm(gl_t, x_c)  # [b, m_out, a_mid]
        tmp_2d = tmp.permute(1, 0, 2).reshape(m_out, b * a_mid)
        ys_2d = ys_c.reshape(b * a_mid, ys_c.shape[2])
        return tmp_2d @ ys_2d  # [m_out, m_in]


def v70_clos3_b3_lsqr_rmatvec_cuda(
    gl_blk: torch.Tensor,
    y_s: torch.Tensor,
    u_mat: torch.Tensor,
) -> torch.Tensor:
    """Fused 1-launch SM 7.5 B3 LSQR adjoint: `einsum("dip,dn,isn->ips", gl_blk, u_mat, y_s)`."""
    gl_c = _prepare_plain_f32_f64(gl_blk, "gl_blk")
    ys_c = _prepare_plain_f32_f64(y_s, "y_s")
    u_c = _prepare_plain_f32_f64(u_mat, "u_mat")
    _, (gl_c, ys_c, u_c) = _promote_f32_f64(gl_c, ys_c, u_c)
    assert gl_c is not None and ys_c is not None and u_c is not None
    if gl_c.ndim != 3 or ys_c.ndim != 3 or u_c.ndim != 2:
        raise ValueError("Expected gl_blk [m_out, b, a_out], y_s [b, a_mid, m_in], u_mat [m_out, m_in]")
    m_out, b, a_out = gl_c.shape
    a_mid, m_in = ys_c.shape[1], ys_c.shape[2]
    if ys_c.shape[0] != b or tuple(u_c.shape) != (m_out, m_in):
        raise ValueError(f"Shape mismatch: gl_blk={tuple(gl_c.shape)}, y_s={tuple(ys_c.shape)}, u_mat={tuple(u_c.shape)}")

    if gl_c.is_cuda and ys_c.device == gl_c.device and u_c.device == gl_c.device:
        ext = build_v70_cuda_extension(strict=False)
        if ext is not None:
            return ext.v70_clos3_b3_rmatvec_cuda(gl_c, ys_c, u_c)

    with torch.amp.autocast(device_type=gl_c.device.type, enabled=False):
        uy = (u_c @ ys_c.reshape(b * a_mid, m_in).transpose(0, 1)).reshape(m_out, b, a_mid).permute(1, 0, 2)
        gl_t = gl_c.permute(1, 2, 0)  # [b, a_out, m_out]
        return torch.bmm(gl_t, uy)  # [b, a_out, a_mid]


def v70_clos3_reconstruct_err_cuda(
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    w_tgt: torch.Tensor | None = None,
    g_left: torch.Tensor | None = None,
    s_right: torch.Tensor | None = None,
    *,
    return_dense: bool = False,
) -> float | tuple[float, torch.Tensor]:
    """Exact squared Frobenius error `||G_left @ (closDense(b1, b2, b3) - w_tgt) @ S_right||_F^2`.

    When `g_left is None and s_right is None` and `return_dense=False`, fuses
    reconstruction + error reduction in 1 SM 7.5 launch with ZERO `[d_out, d_in]` HBM allocation!
    """
    b1_c = _prepare_plain_f32_f64(b1, "b1")
    b2_c = _prepare_plain_f32_f64(b2, "b2")
    b3_c = _prepare_plain_f32_f64(b3, "b3")
    w_c = None if w_tgt is None else _prepare_plain_f32_f64(w_tgt, "w_tgt")
    gl_raw = None if g_left is None else _prepare_plain_f32_f64(g_left, "g_left")
    sr_raw = None if s_right is None else _prepare_plain_f32_f64(s_right, "s_right")
    dt, (b1_c, b2_c, b3_c, w_c, gl_raw, sr_raw) = _promote_f32_f64(b1_c, b2_c, b3_c, w_c, gl_raw, sr_raw)
    assert b1_c is not None and b2_c is not None and b3_c is not None
    if b1_c.ndim != 3 or b2_c.ndim != 3 or b3_c.ndim != 3:
        raise ValueError("Expected 3D Clos-3 factors b1, b2, b3")
    b, a_mid, a_in = b1_c.shape
    a_out = b3_c.shape[1]
    if tuple(b2_c.shape) != (a_mid, b, b) or tuple(b3_c.shape) != (b, a_out, a_mid):
        raise ValueError("Clos-3 factor shape mismatch")
    if w_c is not None and tuple(w_c.shape) != (b * a_out, b * a_in):
        raise ValueError(f"w_tgt shape {tuple(w_c.shape)} != {(b * a_out, b * a_in)}")

    if gl_raw is None and sr_raw is None:
        if b1_c.is_cuda and b2_c.device == b1_c.device and b3_c.device == b1_c.device and (w_c is None or w_c.device == b1_c.device):
            ext = build_v70_cuda_extension(strict=False)
            if ext is not None:
                err_t, c_dense = ext.v70_clos3_reconstruct_err_cuda(b1_c, b2_c, b3_c, w_c, bool(return_dense))
                err_val = float(err_t.item())
                return (err_val, c_dense) if return_dense else err_val

        # Exact CPU / fallback path
        with torch.amp.autocast(device_type=b1_c.device.type, enabled=False):
            c_dense = torch.einsum("ips,sij,jsq->ipjq", b3_c, b2_c, b1_c).reshape(b * a_out, b * a_in)
            if w_c is None:
                err_val = 0.0
            else:
                diff = c_dense.double() - w_c.double()
                err_val = float((diff * diff).sum().item())
        return (err_val, c_dense) if return_dense else err_val

    # Weighted path: compute b3_g [b, m_out, a_mid] and b1_s [b, a_mid, m_in], evaluate via fused matvec!
    dev = b1_c.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        if gl_raw is not None:
            if gl_raw.ndim != 2 or int(gl_raw.shape[1]) != b * a_out:
                raise ValueError(f"g_left shape {tuple(gl_raw.shape)} != [m_out, {b * a_out}]")
            gl = gl_raw.to(device=dev, dtype=dt)
            m_out = int(gl.shape[0])
            gl_blk = gl.reshape(m_out, b, a_out).permute(1, 0, 2)  # [b, m_out, a_out]
            b3_g = torch.bmm(gl_blk, b3_c)  # [b, m_out, a_mid]
        else:
            gl = None
            m_out = b * a_out
            b3_g = torch.zeros((b, m_out, a_mid), device=dev, dtype=dt)
            for i in range(b):
                b3_g[i, i * a_out : (i + 1) * a_out, :] = b3_c[i]

        if sr_raw is not None:
            if sr_raw.ndim != 2 or int(sr_raw.shape[0]) != b * a_in:
                raise ValueError(f"s_right shape {tuple(sr_raw.shape)} != [{b * a_in}, m_in]")
            sr = sr_raw.to(device=dev, dtype=dt)
            m_in = int(sr.shape[1])
            sr_blk = sr.reshape(b, a_in, m_in)  # [b, a_in, m_in]
            b1_s = torch.bmm(b1_c, sr_blk)  # [b, a_mid, m_in]
        else:
            sr = None
            m_in = b * a_in
            b1_s = torch.zeros((b, a_mid, m_in), device=dev, dtype=dt)
            for j in range(b):
                b1_s[j, :, j * a_in : (j + 1) * a_in] = b1_c[j]

        c_w = v70_clos3_lsqr_matvec_cuda(b3_g, b1_s, b2_c)
        assert isinstance(c_w, torch.Tensor)
        if w_c is None:
            err_val = 0.0
        else:
            w_dev = w_c.to(device=dev, dtype=dt)
            y_tgt = w_dev if gl is None else (gl @ w_dev)
            y_tgt = y_tgt if sr is None else (y_tgt @ sr)
            diff = c_w.double() - y_tgt.double()
            err_val = float((diff * diff).sum().item())

        if return_dense:
            c_dense = torch.einsum("ips,sij,jsq->ipjq", b3_c, b2_c, b1_c).reshape(b * a_out, b * a_in)
            return err_val, c_dense
        return err_val


def v70_swiglu_conflict_gram_cuda(
    g_a: torch.Tensor,
    g_b: torch.Tensor | None = None,
    *,
    conflict_tol: float = -1.0e-6,
    return_deg: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 1-launch SM 7.5 cosine Gram matrix + sign-conflict mask (`cos < conflict_tol`)."""
    ga_c = _prepare_plain_f32_f64(g_a, "g_a")
    symmetric = g_b is None
    gb_c = ga_c if g_b is None else _prepare_plain_f32_f64(g_b, "g_b")
    _, (ga_c, gb_c) = _promote_f32_f64(ga_c, gb_c)
    assert ga_c is not None and gb_c is not None
    if ga_c.ndim != 2 or gb_c.ndim != 2 or ga_c.shape[1] != gb_c.shape[1]:
        raise ValueError(f"Expected 2D [m, d] and [n, d], got {tuple(ga_c.shape)} and {tuple(gb_c.shape)}")

    if ga_c.is_cuda and gb_c.device == ga_c.device:
        ext = build_v70_cuda_extension(strict=False)
        if ext is not None:
            cos_mat, mask, deg = ext.v70_swiglu_conflict_gram_cuda(
                ga_c, gb_c, bool(symmetric), float(conflict_tol), bool(return_deg)
            )
            return (cos_mat, mask, deg) if return_deg else (cos_mat, mask)

    with torch.amp.autocast(device_type=ga_c.device.type, enabled=False):
        cos_d = ga_c.double() @ gb_c.double().transpose(0, 1)
        cos_mat = cos_d.to(dtype=ga_c.dtype)
        mask = cos_d < float(conflict_tol)
        if symmetric and mask.numel() > 0:
            idx = torch.arange(min(mask.shape[0], mask.shape[1]), device=mask.device)
            mask[idx, idx] = False
        if return_deg:
            deg = mask.sum(dim=1, dtype=torch.int32)
            return cos_mat, mask, deg
        return cos_mat, mask


# ============================================================================
# SECTION 4B: Family B Autograd Functions & Python Wrappers
# ============================================================================

def _delta_chunk_size_for_rk(r_k: int) -> int:
    """Choose backward replay chunk size keeping dynamic SMEM `<= 32 KiB` on SM 7.5."""
    if r_k <= 0:
        return 1
    max_floats = 32768 // 4  # 8192 floats = 32 KiB
    rem = max_floats - 6 * r_k
    if rem <= 0:
        return 1
    return max(1, min(16, rem // (2 * r_k + 2)))


def _compute_seg_ids_i64(doc_ids: torch.Tensor | None, bsz: int, seqlen: int, device: torch.device) -> torch.Tensor | None:
    if doc_ids is None:
        return None
    if doc_ids.is_floating_point() or doc_ids.is_complex() or doc_ids.dtype == torch.bool:
        raise TypeError(f"doc_ids must have integer dtype, got {doc_ids.dtype}")
    if doc_ids.ndim != 2 or tuple(doc_ids.shape) != (bsz, seqlen):
        raise ValueError(f"doc_ids shape {tuple(doc_ids.shape)} != {(bsz, seqlen)}")
    d_dev = doc_ids.to(device=device)
    if seqlen == 0:
        return torch.zeros((bsz, 0), device=device, dtype=torch.int64)
    changes = torch.zeros((bsz, seqlen), device=device, dtype=torch.int64)
    if seqlen > 1:
        changes[:, 1:] = (d_dev[:, 1:] != d_dev[:, :-1]).to(dtype=torch.int64)
    return changes.cumsum(dim=1).contiguous()


def _safe_l2_norm_v70(x: torch.Tensor, eps: float) -> torch.Tensor:
    if x.numel() == 0:
        return x
    row_max = x.detach().abs().amax(dim=-1, keepdim=True)
    scale = torch.where(torch.isfinite(row_max), row_max.clamp(min=1.0), torch.ones_like(row_max))
    inv_scale = 1.0 / scale
    x_s = x * inv_scale
    eps_s = float(eps) * inv_scale * inv_scale
    return x_s * torch.rsqrt((x_s * x_s).sum(dim=-1, keepdim=True) + eps_s)


def _delta_core_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    beta: torch.Tensor,
    seg_ids: torch.Tensor | None,
    return_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    bsz, seqlen, h_k, r_k = q.shape
    h_v, r_v = int(v.size(2)), int(v.size(3))
    rep = h_v // h_k
    qw = q.repeat_interleave(rep, dim=2) if rep > 1 else q
    kw = k.repeat_interleave(rep, dim=2) if rep > 1 else k
    s = torch.zeros((bsz, h_v, r_v, r_k), device=q.device, dtype=q.dtype)
    outs: list[torch.Tensor] = []
    for t in range(seqlen):
        if seg_ids is not None and t > 0:
            keep = (seg_ids[:, t] == seg_ids[:, t - 1]).view(bsz, 1, 1, 1).to(dtype=q.dtype)
            s = s * keep
        qt = qw[:, t]
        kt = kw[:, t]
        vt = v[:, t]
        at = a[:, t]
        bt = beta[:, t]
        r_pre = torch.einsum("bhvk,bhk->bhv", s, qt)
        b_vec = torch.einsum("bhvk,bhk->bhv", s, kt)
        kq = (kt * qt).sum(dim=-1, keepdim=True)
        a_v = at.unsqueeze(-1)
        beta_v = bt.unsqueeze(-1)
        u_v = vt - a_v * b_vec
        r_post = a_v * r_pre + beta_v * u_v * kq
        s = a_v.unsqueeze(-1) * s + (beta_v * u_v).unsqueeze(-1) * kt.unsqueeze(-2)
        outs.append(r_post)
    out = torch.stack(outs, dim=1) if seqlen > 0 else torch.empty((bsz, 0, h_v, r_v), device=q.device, dtype=q.dtype)
    return out, (s if return_final_state else None)


class _V70DeltaPostReadCoreFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        beta: torch.Tensor,
        seg_ids: torch.Tensor | None,
        return_final_state: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ext = build_v70_cuda_extension(strict=True)
        qc = q.contiguous()
        kc = k.contiguous()
        vc = v.contiguous()
        ac = a.contiguous()
        bc = beta.contiguous()
        sc = None if seg_ids is None else seg_ids.contiguous()
        r_k = int(qc.size(3))
        chunk_size = _delta_chunk_size_for_rk(r_k)
        need_bwd = any(ctx.needs_input_grad[:5])
        out, s_final, s_ckpt = ext.v70_delta_postread_fwd_cuda(
            qc, kc, vc, ac, bc, sc, bool(need_bwd), bool(return_final_state), int(chunk_size)
        )
        ctx.chunk_size = int(chunk_size)
        ctx.has_seg = sc is not None
        ctx.return_final_state = bool(return_final_state)
        if sc is not None:
            ctx.save_for_backward(qc, kc, vc, ac, bc, s_ckpt, sc)
        else:
            ctx.save_for_backward(qc, kc, vc, ac, bc, s_ckpt)
        if not return_final_state:
            s_final = torch.empty((0,), device=qc.device, dtype=qc.dtype)
            ctx.mark_non_differentiable(s_final)
        return out, s_final

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None, grad_s_final: torch.Tensor | None):  # type: ignore[override]
        ext = build_v70_cuda_extension(strict=True)
        saved = ctx.saved_tensors
        if ctx.has_seg:
            qc, kc, vc, ac, bc, s_ckpt, sc = saved
        else:
            qc, kc, vc, ac, bc, s_ckpt = saved
            sc = None
        dy = None if grad_out is None else grad_out.contiguous()
        dsf = None if (grad_s_final is None or not ctx.return_final_state or grad_s_final.numel() == 0) else grad_s_final.contiguous()
        dq, dk, dv, da, dbeta = ext.v70_delta_postread_bwd_cuda(
            qc, kc, vc, ac, bc, sc, s_ckpt, dy, dsf, int(ctx.chunk_size)
        )
        return dq, dk, dv, da, dbeta, None, None


def v70_delta_postread_fwd_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    beta: torch.Tensor,
    *,
    seg_ids: torch.Tensor | None = None,
    save_ckpt: bool = False,
    return_final_state: bool = False,
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Low-level fused SM 7.5 Delta post-read forward (expects pre-normalized FP32 inputs)."""
    r_k = int(q.size(3))
    cs = _delta_chunk_size_for_rk(r_k) if chunk_size is None else int(chunk_size)
    if q.is_cuda and q.dtype == torch.float32 and r_k <= 1024 and megakernel_available():
        ext = build_v70_cuda_extension(strict=False)
        if ext is not None:
            out, s_final, s_ckpt = ext.v70_delta_postread_fwd_cuda(
                q.contiguous(), k.contiguous(), v.contiguous(), a.contiguous(), beta.contiguous(),
                None if seg_ids is None else seg_ids.contiguous(),
                bool(save_ckpt), bool(return_final_state), int(cs),
            )
            return out, (s_final if return_final_state else None), (s_ckpt if save_ckpt else None)
    out, s_final = _delta_core_ref(q, k, v, a, beta, seg_ids, return_final_state)
    return out, s_final, None


def v70_delta_postread_bwd_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    beta: torch.Tensor,
    s_ckpt: torch.Tensor,
    d_out: torch.Tensor | None,
    *,
    seg_ids: torch.Tensor | None = None,
    d_s_final: torch.Tensor | None = None,
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Low-level fused SM 7.5 Delta post-read backward (CUDA extension required)."""
    ext = build_v70_cuda_extension(strict=True)
    cs = _delta_chunk_size_for_rk(int(q.size(3))) if chunk_size is None else int(chunk_size)
    return ext.v70_delta_postread_bwd_cuda(
        q.contiguous(), k.contiguous(), v.contiguous(), a.contiguous(), beta.contiguous(),
        None if seg_ids is None else seg_ids.contiguous(),
        s_ckpt.contiguous(),
        None if d_out is None else d_out.contiguous(),
        None if d_s_final is None else d_s_final.contiguous(),
        int(cs),
    )


def v70_delta_postread_cuda(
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
    return_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Differentiable fused SM 7.5 Gated DeltaNet recurrence with exact pre->post-read lift."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or a.ndim != 3 or beta.ndim != 3:
        raise ValueError("Expected q,k,v 4D [B,T,H,D] and a,beta 3D [B,T,H_v]")
    bsz, seqlen, h_k, r_k = q.shape
    if tuple(k.shape) != (bsz, seqlen, h_k, r_k):
        raise ValueError(f"k shape {tuple(k.shape)} != q shape {tuple(q.shape)}")
    v_bsz, v_seq, h_v, r_v = v.shape
    if (v_bsz, v_seq) != (bsz, seqlen) or tuple(a.shape) != (bsz, seqlen, h_v) or tuple(beta.shape) != (bsz, seqlen, h_v):
        raise ValueError("Shape mismatch in v/a/beta")
    if h_v <= 0 or h_k <= 0 or h_v % h_k != 0:
        raise ValueError(f"h_v ({h_v}) and h_k ({h_k}) must be > 0 with h_v % h_k == 0")
    if r_k <= 0 or r_v <= 0:
        raise ValueError(f"r_k ({r_k}) and r_v ({r_v}) must be > 0")
    if (not math.isfinite(l2_norm_eps)) or l2_norm_eps <= 0.0:
        raise ValueError(f"l2_norm_eps must be finite and > 0, got {l2_norm_eps}")

    orig_dtype = q.dtype
    work_dtype = torch.float64 if any(t.dtype == torch.float64 for t in (q, k, v, a, beta)) else torch.float32
    seg_ids = _compute_seg_ids_i64(doc_ids, bsz, seqlen, q.device)

    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        qw = q.to(dtype=work_dtype)
        kw = k.to(dtype=work_dtype)
        vw = v.to(dtype=work_dtype)
        aw = a.to(dtype=work_dtype)
        bw = beta.to(dtype=work_dtype)
        if l2_norm_qk:
            qw = _safe_l2_norm_v70(qw, float(l2_norm_eps))
            kw = _safe_l2_norm_v70(kw, float(l2_norm_eps))
        if scale_q_by_inv_sqrt_rk and r_k > 0:
            qw = qw * (1.0 / math.sqrt(float(r_k)))

        use_cuda_kern = (
            qw.is_cuda
            and work_dtype == torch.float32
            and r_k <= 1024
            and seqlen > 0
            and bsz > 0
            and r_v > 0
            and megakernel_available()
        )
        if use_cuda_kern:
            out_w, s_fin_raw = _V70DeltaPostReadCoreFn.apply(qw, kw, vw, aw, bw, seg_ids, bool(return_final_state))
            s_final = s_fin_raw if return_final_state else None
        else:
            out_w, s_final = _delta_core_ref(qw, kw, vw, aw, bw, seg_ids, bool(return_final_state))
    return out_w.to(dtype=orig_dtype), s_final


class _V70Conj4SiLUCoreFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        w_c: torch.Tensor,
        b_a: torch.Tensor,
        b_b: torch.Tensor,
        b_c: torch.Tensor,
        m2: torch.Tensor,
        m3: torch.Tensor,
        seg_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        ext = build_v70_cuda_extension(strict=True)
        xc = x.contiguous()
        wac, wbc, wcc = w_a.contiguous(), w_b.contiguous(), w_c.contiguous()
        bac, bbc, bcc = b_a.contiguous(), b_b.contiguous(), b_c.contiguous()
        m2c, m3c = m2.contiguous(), m3.contiguous()
        sc = None if seg_ids is None else seg_ids.contiguous()
        y = ext.v70_conj4_silu_fwd_cuda(xc, wac, wbc, wcc, bac, bbc, bcc, m2c, m3c, sc)
        ctx.has_seg = sc is not None
        if sc is not None:
            ctx.save_for_backward(xc, wac, wbc, wcc, bac, bbc, bcc, m2c, m3c, sc)
        else:
            ctx.save_for_backward(xc, wac, wbc, wcc, bac, bbc, bcc, m2c, m3c)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        ext = build_v70_cuda_extension(strict=True)
        saved = ctx.saved_tensors
        if ctx.has_seg:
            xc, wac, wbc, wcc, bac, bbc, bcc, m2c, m3c, sc = saved
        else:
            xc, wac, wbc, wcc, bac, bbc, bcc, m2c, m3c = saved
            sc = None
        grads = ext.v70_conj4_silu_bwd_cuda(
            xc, grad_out.contiguous(), wac, wbc, wcc, bac, bbc, bcc, m2c, m3c, sc
        )
        return (*grads, None)


def _conj4_silu_ref(
    xw: torch.Tensor,
    wa: torch.Tensor,
    wb: torch.Tensor,
    wc: torch.Tensor,
    ba: torch.Tensor,
    bb: torch.Tensor,
    bc: torch.Tensor,
    m2: torch.Tensor,
    m3: torch.Tensor,
    seg_ids: torch.Tensor | None,
) -> torch.Tensor:
    bsz, seqlen, channels = xw.shape
    k_size = int(wa.size(1))
    conv_a = ba.view(1, 1, channels).expand_as(xw)
    conv_b = bb.view(1, 1, channels).expand_as(xw)
    conv_c = bc.view(1, 1, channels).expand_as(xw)
    for d in range(min(k_size, seqlen)):
        if d == 0:
            conv_a = conv_a + xw * wa[:, 0].view(1, 1, channels)
            conv_b = conv_b + xw * wb[:, 0].view(1, 1, channels)
            conv_c = conv_c + xw * wc[:, 0].view(1, 1, channels)
        else:
            xp = xw[:, :-d, :]
            if seg_ids is not None:
                same = (seg_ids[:, d:] == seg_ids[:, :-d]).unsqueeze(-1).to(dtype=xw.dtype)
                xp = xp * same
            xp_pad = F.pad(xp, (0, 0, d, 0))
            conv_a = conv_a + xp_pad * wa[:, d].view(1, 1, channels)
            conv_b = conv_b + xp_pad * wb[:, d].view(1, 1, channels)
            conv_c = conv_c + xp_pad * wc[:, d].view(1, 1, channels)
    m2v = m2.view(1, 1, channels)
    m3v = m3.view(1, 1, channels)
    y_w = conv_a * (1.0 - m2v) + 2.0 * conv_a * m2v * torch.sigmoid(2.0 * conv_b)
    # Use torch.where(m3 != 0) in forward while preserving exact m3.grad in autograd!
    third = m3v * (conv_a * torch.tanh(conv_b) * torch.tanh(conv_c))
    y_w = y_w + third
    return y_w


def v70_conj4_silu_cuda(
    x: torch.Tensor,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    w_c: torch.Tensor,
    b_a: torch.Tensor,
    b_b: torch.Tensor,
    b_c: torch.Tensor,
    m2: torch.Tensor,
    m3: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable fused SM 7.5 doc-masked `SegConjConv4SiLU` (cancellation-free, B8 exact)."""
    if x.ndim != 3:
        raise ValueError(f"Expected 3D [B, T, C] x, got {tuple(x.shape)}")
    bsz, seqlen, channels = x.shape
    k_size = int(w_a.size(1))
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    seg_ids = _compute_seg_ids_i64(doc_ids, bsz, seqlen, x.device)

    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xw = x.to(dtype=work_dtype)
        wa = w_a.to(device=x.device, dtype=work_dtype)
        wb = w_b.to(device=x.device, dtype=work_dtype)
        wc = w_c.to(device=x.device, dtype=work_dtype)
        ba = b_a.to(device=x.device, dtype=work_dtype)
        bb = b_b.to(device=x.device, dtype=work_dtype)
        bc = b_c.to(device=x.device, dtype=work_dtype)
        m2w = m2.to(device=x.device, dtype=work_dtype)
        m3w = m3.to(device=x.device, dtype=work_dtype)

        use_cuda_kern = (
            xw.is_cuda
            and work_dtype == torch.float32
            and 1 <= k_size <= 16
            and bsz > 0
            and seqlen > 0
            and channels > 0
            and megakernel_available()
        )
        if use_cuda_kern:
            y_w = _V70Conj4SiLUCoreFn.apply(xw, wa, wb, wc, ba, bb, bc, m2w, m3w, seg_ids)
        else:
            y_w = _conj4_silu_ref(xw, wa, wb, wc, ba, bb, bc, m2w, m3w, seg_ids)
    return y_w.to(dtype=orig_dtype)


def _dtype_to_rmsnorm_code(dt: torch.dtype) -> int:
    if dt == torch.float32:
        return 0
    if dt == torch.float16:
        return 1
    if dt == torch.bfloat16:
        return 2
    raise TypeError(f"Unsupported RMSNormGated dtype: {dt}")


class _V70RMSNormGatedCoreFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x2d: torch.Tensor,
        z2d: torch.Tensor,
        w1d: torch.Tensor,
        eps: float,
        unit_offset: bool,
        x_dtype_code: int,
        w_dtype_code: int,
    ) -> torch.Tensor:
        ext = build_v70_cuda_extension(strict=True)
        xc, zc, wc = x2d.contiguous(), z2d.contiguous(), w1d.contiguous()
        y, inv_s, rstd_s = ext.v70_rmsnorm_gated_fwd_cuda(
            xc, zc, wc, float(eps), bool(unit_offset), int(x_dtype_code), int(w_dtype_code)
        )
        ctx.unit_offset = bool(unit_offset)
        ctx.x_dtype_code = int(x_dtype_code)
        ctx.w_dtype_code = int(w_dtype_code)
        ctx.save_for_backward(xc, zc, wc, inv_s, rstd_s)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        ext = build_v70_cuda_extension(strict=True)
        xc, zc, wc, inv_s, rstd_s = ctx.saved_tensors
        dx, dz, dw = ext.v70_rmsnorm_gated_bwd_cuda(
            grad_out.contiguous(), xc, zc, wc, inv_s, rstd_s,
            bool(ctx.unit_offset), int(ctx.x_dtype_code), int(ctx.w_dtype_code),
        )
        return dx, dz, dw, None, None, None, None


def v70_rmsnorm_gated_cuda(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1.0e-6,
    unit_offset: bool = False,
) -> torch.Tensor:
    """Differentiable fused SM 7.5 overflow-safe `RMSNormGatedV70` (exact B5 cast-boundary parity)."""
    if x.shape != z.shape:
        raise ValueError(f"x shape {tuple(x.shape)} != z shape {tuple(z.shape)}")
    if x.ndim < 1 or weight.ndim != 1 or int(weight.size(0)) != int(x.size(-1)):
        raise ValueError(f"Invalid shapes x={tuple(x.shape)}, weight={tuple(weight.shape)}")
    if (not math.isfinite(eps)) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    if x.numel() == 0:
        return x.clone()

    orig_dtype = x.dtype
    work_dtype = torch.float64 if (orig_dtype == torch.float64 or weight.dtype == torch.float64) else torch.float32
    d_last = int(x.size(-1))
    n_rows = int(x.numel() // d_last)

    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        if (
            x.is_cuda
            and work_dtype == torch.float32
            and orig_dtype in (torch.float32, torch.float16, torch.bfloat16)
            and weight.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and megakernel_available()
        ):
            x_code = _dtype_to_rmsnorm_code(orig_dtype)
            w_code = _dtype_to_rmsnorm_code(weight.dtype)
            xw = x.to(dtype=torch.float32).reshape(n_rows, d_last)
            zw = z.to(dtype=torch.float32).reshape(n_rows, d_last)
            ww = weight.to(device=x.device, dtype=torch.float32)
            yw = _V70RMSNormGatedCoreFn.apply(xw, zw, ww, float(eps), bool(unit_offset), x_code, w_code)
            return yw.reshape_as(x).to(dtype=orig_dtype)

        # Exact `chord_v70_macroblock.RMSNormGatedV70` reference (matching `rms_norm_v70` cast boundary & promotion!)
        xw = x.to(dtype=work_dtype)
        row_max = xw.detach().abs().amax(dim=-1, keepdim=True)
        scale = torch.where(torch.isfinite(row_max), row_max.clamp(min=1.0), torch.ones_like(row_max))
        inv_scale = 1.0 / scale
        x_scaled = xw * inv_scale
        eps_scaled = float(eps) * inv_scale * inv_scale
        msq = (x_scaled * x_scaled).mean(dim=-1, keepdim=True)
        normed = (x_scaled * torch.rsqrt(msq + eps_scaled)).to(dtype=orig_dtype)
        if unit_offset:
            gain = 1.0 + weight.to(device=x.device, dtype=work_dtype)
            normed_g = gain * normed.to(dtype=work_dtype)
        else:
            normed_g = weight.to(device=x.device) * normed
        yw = normed_g * F.silu(z.to(dtype=work_dtype))
    return yw.to(dtype=orig_dtype)


def _tensor_byte_span_local(t: torch.Tensor) -> tuple[int, int] | None:
    if t.numel() == 0:
        return None
    base = int(t.data_ptr())
    es = int(t.element_size())
    min_off = 0
    max_off = 0
    for sz, st in zip(t.shape, t.stride()):
        if sz > 1:
            span = (int(sz) - 1) * int(st)
            if span < 0:
                min_off += span
            else:
                max_off += span
    return base + min_off * es, base + (max_off + 1) * es


def _check_writable_py(t: torch.Tensor, name: str) -> None:
    """Reject inference, conjugated/negated, or internally overlapping writable buffers (closes A12!)."""
    if t.is_inference():
        raise RuntimeError(f"Writable buffer {name} must not be an inference tensor")
    if t.is_conj() or t.is_neg():
        raise RuntimeError(f"Writable buffer {name} must not be conjugated or negated")
    if t.numel() > 1:
        active_dims: list[tuple[int, int]] = []
        for sz, st in zip(t.shape, t.stride()):
            if sz > 1:
                ast = abs(int(st))
                if ast == 0:
                    raise RuntimeError(f"Writable buffer {name} has zero-stride internal overlap")
                active_dims.append((ast, int(sz)))
        active_dims.sort()
        max_off = 0
        for ast, sz in active_dims:
            if ast <= max_off:
                raise RuntimeError(f"Writable buffer {name} has internal memory overlap")
            max_off += (sz - 1) * ast


def _check_no_overlap_py(a: torch.Tensor, b: torch.Tensor, na: str, nb: str) -> None:
    if a.device != b.device:
        return
    sa = _tensor_byte_span_local(a)
    sb = _tensor_byte_span_local(b)
    if sa is None or sb is None:
        return
    if not (sa[1] <= sb[0] or sb[1] <= sa[0]):
        raise RuntimeError(f"Writable buffer {na} must not alias {nb}")


@torch.no_grad()
def v70_chunked_vocab_o6_step_cuda(
    p_chunk: torch.Tensor,
    g_chunk: torch.Tensor,
    mom_chunk: torch.Tensor,
    *,
    lr: float,
    wd: float,
    beta: float,
    eps: float,
    nesterov: bool,
    r_star: float,
    frob_floor: float,
    guard_gamma: float,
    box_lo: float | None = None,
    box_hi: float | None = None,
    box_bounds: tuple[float, float] | None = None,
    commit: bool = True,
    dry_run: bool | None = None,
    stats_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused 1-pass warp-per-row Guarded O6 vocabulary-chunk step (FP32 & FP16 `p_chunk`, 0 CPU staging, 0 per-chunk syncs).

    - Unconditionally validates writability, internal non-aliasing, and mutual disjointness across
      `(p_chunk, g_chunk, mom_chunk, stats_out)` BEFORE any write (including `commit=False` & invalid scalars).
    - `commit=False` (or `dry_run=True`): 0 writes to `(p_chunk, mom_chunk)`; accumulates
      `[nonfinite_count, restart_count]` into `stats_out` (`int32[2]`).
    - `commit=True` (default): in-place update of `(p_chunk, mom_chunk)` + version bump,
      skipping any bad row and accumulating stats into `stats_out`.
    """
    if dry_run is not None:
        commit = not bool(dry_run)
    if p_chunk.ndim != 2 or g_chunk.ndim != 2 or mom_chunk.ndim != 2:
        raise ValueError("Expected 2D [chunk_rows, D] tensors for p_chunk, g_chunk, mom_chunk")
    if tuple(g_chunk.shape) != tuple(p_chunk.shape) or tuple(mom_chunk.shape) != tuple(p_chunk.shape):
        raise ValueError("Shape mismatch across p_chunk, g_chunk, mom_chunk")
    if p_chunk.device != g_chunk.device or p_chunk.device != mom_chunk.device:
        raise ValueError("Device mismatch across p_chunk, g_chunk, mom_chunk")
    if p_chunk.dtype not in (torch.float32, torch.float16):
        raise TypeError(f"p_chunk must be float32 or float16, got {p_chunk.dtype}")
    if mom_chunk.dtype != torch.float32:
        raise TypeError(f"mom_chunk must be float32, got {mom_chunk.dtype}")
    if g_chunk.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError(f"g_chunk must be float32/float16/bfloat16, got {g_chunk.dtype}")

    if stats_out is None:
        stats_out = torch.zeros(2, dtype=torch.int32, device=p_chunk.device)
    else:
        if stats_out.ndim != 1 or stats_out.numel() < 2 or stats_out.dtype != torch.int32 or (not stats_out.is_contiguous()):
            raise ValueError("stats_out must be contiguous 1D int32 tensor with numel >= 2")
        if stats_out.device != p_chunk.device:
            raise ValueError("stats_out device mismatch")

    # Unconditional writability, internal overlap, and mutual disjointness validation BEFORE ANY WRITE (closes B3/B4/A12!)
    _check_writable_py(p_chunk, "p_chunk")
    _check_writable_py(mom_chunk, "mom_chunk")
    _check_writable_py(stats_out, "stats_out")
    _check_no_overlap_py(p_chunk, mom_chunk, "p_chunk", "mom_chunk")
    _check_no_overlap_py(p_chunk, g_chunk, "p_chunk", "g_chunk")
    _check_no_overlap_py(mom_chunk, g_chunk, "mom_chunk", "g_chunk")
    _check_no_overlap_py(p_chunk, stats_out, "p_chunk", "stats_out")
    _check_no_overlap_py(mom_chunk, stats_out, "mom_chunk", "stats_out")
    _check_no_overlap_py(g_chunk, stats_out, "g_chunk", "stats_out")

    if box_bounds is not None and box_lo is None and box_hi is None:
        vis67 = _import_sibling("vision_chord_v67", V67_DIR, "benchmarks.v6_7_colab")
        lo_in, hi_in = vis67.inward_box_bounds(box_bounds[0], box_bounds[1], p_chunk.dtype)
        box_lo, box_hi = float(lo_in), float(hi_in)
    if (box_lo is None) != (box_hi is None):
        raise ValueError("box_lo and box_hi must both be provided or both None")
    has_box = box_lo is not None and box_hi is not None

    scalars = (float(lr), float(wd), float(beta), float(eps), float(r_star), float(frob_floor), float(guard_gamma))
    if (not all(math.isfinite(v) for v in scalars)) or float(eps) < 0.0:
        stats_out[0] = stats_out[0] + 1
        return stats_out
    if has_box:
        assert box_lo is not None and box_hi is not None
        if (not math.isfinite(float(box_lo))) or (not math.isfinite(float(box_hi))) or (float(box_lo) > float(box_hi)):
            stats_out[0] = stats_out[0] + 1
            return stats_out

    if p_chunk.numel() == 0:
        return stats_out

    g_clean = g_chunk.detach().resolve_conj().resolve_neg()
    if not g_clean.is_contiguous():
        g_clean = g_clean.contiguous()

    if (
        p_chunk.is_cuda
        and p_chunk.is_contiguous()
        and mom_chunk.is_contiguous()
        and float(eps) in (0.0, 1.0e-12)
        and megakernel_available()
    ):
        ext = build_v70_cuda_extension(strict=False)
        if ext is not None:
            return ext.v70_vocab_o6_chunk_cuda(
                p_chunk,
                g_clean,
                mom_chunk,
                stats_out,
                float(lr),
                float(wd),
                float(beta),
                float(eps),
                bool(nesterov),
                float(r_star),
                float(frob_floor),
                float(guard_gamma),
                bool(has_box),
                float(box_lo) if has_box else 0.0,
                float(box_hi) if has_box else 0.0,
                bool(commit),
            )

    # Exact CPU / PyTorch reference matching `optim_chord_v67._guarded_vector_direction` & `ChunkedVocabO6Optimizer`
    opt67 = _import_sibling("optim_chord_v67", V67_DIR, "benchmarks.v6_7_colab")
    g_rows = g_clean.float()
    beta_f = float(beta)
    g_scaled = g_rows * (1.0 - beta_f)
    mom_new = mom_chunk.detach() * beta_f + g_scaled
    g_eff = (mom_new * beta_f + g_scaled) if nesterov else mom_new

    p_old = p_chunk.detach()
    fin_in = (
        torch.isfinite(p_old).all(dim=-1)
        & torch.isfinite(g_rows).all(dim=-1)
        & torch.isfinite(mom_chunk.detach()).all(dim=-1)
        & torch.isfinite(mom_new).all(dim=-1)
        & torch.isfinite(g_eff).all(dim=-1)
    )
    bad_rows = ~fin_in
    n_bad = int(bad_rows.sum().item())

    # Evaluate guarded direction on finite rows (preventing NaN rows from polluting valid rows)
    good_idx = torch.nonzero(fin_in, as_tuple=False).squeeze(-1)
    n_restarts = 0
    if good_idx.numel() > 0:
        g_ok_rows = g_rows[good_idx]
        ge_ok_rows = g_eff[good_idx]
        helper = opt67.ChordATGOptim(
            [{"params": [torch.zeros(1)], "kind": "scalar_softsign", "lr": float(lr), "weight_decay": 0.0}],
            lr=float(lr),
            weight_decay=0.0,
            mode="O6",
            rms_floor=0.0,
            guard_gamma=0.0,
            fast_mode=False,
        )
        deltas, _u_eff, _frob_eff, _d_chk, d_rst, g_ok = helper._guarded_vector_direction(
            g_ok_rows,
            ge_ok_rows,
            float(eps),
            float(frob_floor),
            float(guard_gamma),
            step_scale=float(r_star),
            fast_mode=False,
        )
        n_restarts = int(d_rst.item())
        if bool(g_ok.item()):
            pass_good_idx = good_idx
            pass_deltas = deltas
        else:
            # Per-row guard resolution matching CUDA warp-per-row semantics (closes B6b!)
            keep_pos: list[int] = []
            for ri in range(int(good_idx.numel())):
                _d_i, _u_i, _f_i, _c_i, _r_i, ok_i = helper._guarded_vector_direction(
                    g_ok_rows[ri : ri + 1],
                    ge_ok_rows[ri : ri + 1],
                    float(eps),
                    float(frob_floor),
                    float(guard_gamma),
                    step_scale=float(r_star),
                    fast_mode=False,
                )
                if bool(ok_i.item()):
                    keep_pos.append(ri)
                else:
                    n_bad += 1
            if keep_pos:
                kp_t = torch.tensor(keep_pos, dtype=torch.long, device=good_idx.device)
                pass_good_idx = good_idx[kp_t]
                pass_deltas = deltas[kp_t]
            else:
                pass_good_idx = good_idx[:0]
                pass_deltas = deltas[:0]

        if pass_good_idx.numel() > 0:
            p_sub = p_old[pass_good_idx].float()
            if float(wd) != 0.0:
                p_sub = p_sub * float(1.0 - float(lr) * float(wd))
            p_sub = p_sub - pass_deltas
            if has_box:
                assert box_lo is not None and box_hi is not None
                p_sub = p_sub.clamp(float(box_lo), float(box_hi))
            if p_chunk.dtype == torch.float16:
                f16_max = float(torch.finfo(torch.float16).max)
                pre_ok = torch.isfinite(p_sub).all(dim=-1) & (p_sub.abs() <= f16_max).all(dim=-1)
                p_prop = torch.zeros_like(p_sub, dtype=p_chunk.dtype)
                if bool(pre_ok.any().item()):
                    p_prop[pre_ok] = p_sub[pre_ok].to(dtype=p_chunk.dtype)
                out_fin = pre_ok & torch.isfinite(p_prop).all(dim=-1)
            else:
                p_prop = p_sub.to(dtype=p_chunk.dtype)
                out_fin = torch.isfinite(p_prop).all(dim=-1)
            n_out_bad = int((~out_fin).sum().item())
            n_bad += n_out_bad
            if commit:
                if n_out_bad == 0:
                    p_chunk.detach()[pass_good_idx] = p_prop
                    mom_chunk.detach()[pass_good_idx] = mom_new[pass_good_idx]
                else:
                    ok2 = pass_good_idx[out_fin]
                    if ok2.numel() > 0:
                        p_chunk.detach()[ok2] = p_prop[out_fin]
                        mom_chunk.detach()[ok2] = mom_new[ok2]

    if n_bad > 0:
        stats_out[0] = stats_out[0] + int(n_bad)
    if n_restarts > 0:
        stats_out[1] = stats_out[1] + int(n_restarts)
    return stats_out


# ============================================================================
# SECTION 4C: Reversible, Weakref GC-Clean Model & Optimizer Hook Manager
# ============================================================================

_TRACE_BYPASS = getattr(threading, "_chord_v70_mk_trace_bypass", None)
if _TRACE_BYPASS is None:
    _TRACE_BYPASS = threading.local()
    setattr(threading, "_chord_v70_mk_trace_bypass", _TRACE_BYPASS)


def _in_trace_bypass() -> bool:
    return int(getattr(_TRACE_BYPASS, "depth", 0)) > 0


def _call_orig_forward(mod: nn.Module, hooks: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
    if hooks["orig_is_unbound"]:
        return hooks["orig_forward"](mod, *args, **kwargs)
    return hooks["orig_forward"](*args, **kwargs)


def _call_orig_forward_with_trace_bypass(mod: nn.Module, hooks: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
    """Bypass child megakernel hooks (`conv`, `norm`) while executing `return_trace=True` reference (closes A8!)."""
    prev_depth = int(getattr(_TRACE_BYPASS, "depth", 0))
    _TRACE_BYPASS.depth = prev_depth + 1
    try:
        return _call_orig_forward(mod, hooks, *args, **kwargs)
    finally:
        _TRACE_BYPASS.depth = prev_depth


def _hooked_delta_bank_forward(
    self: nn.Module,
    x: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    return_trace: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    hooks = self.__dict__.get("_v70_mk_hooks")
    if return_trace:
        return _call_orig_forward_with_trace_bypass(self, hooks, x, doc_ids=doc_ids, return_trace=True)
    if (
        _in_trace_bypass()
        or (not x.is_cuda)
        or x.dtype == torch.float64
        or self.in_proj_a.weight.dtype == torch.float64  # type: ignore[union-attr]
        or self.in_proj_b.weight.dtype == torch.float64  # type: ignore[union-attr]
        or self.A_log.dtype == torch.float64  # type: ignore[union-attr]
        or int(self.head_k_dim) > 1024  # type: ignore[arg-type]
        or (not megakernel_available())
    ):
        return _call_orig_forward(self, hooks, x, doc_ids=doc_ids, return_trace=False)

    bsz, seqlen, _ = x.shape
    qkv_pre = self.in_proj_qkv(x)  # type: ignore[operator]
    qkv = self.conv(qkv_pre, doc_ids=doc_ids)  # type: ignore[operator]
    q_flat, k_flat, v_flat = torch.split(qkv, (self.key_dim, self.key_dim, self.value_dim), dim=-1)  # type: ignore[arg-type]
    q = q_flat.view(bsz, seqlen, self.num_k_heads, self.head_k_dim)
    k = k_flat.view(bsz, seqlen, self.num_k_heads, self.head_k_dim)
    v = v_flat.view(bsz, seqlen, self.num_v_heads, self.head_v_dim)
    z = self.in_proj_z(x).view(bsz, seqlen, self.num_v_heads, self.head_v_dim)  # type: ignore[operator]

    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xw = x.to(dtype=torch.float32)
        a_proj = F.linear(
            xw,
            self.in_proj_a.weight.to(device=x.device, dtype=torch.float32),  # type: ignore[union-attr]
            None if self.in_proj_a.bias is None else self.in_proj_a.bias.to(device=x.device, dtype=torch.float32),  # type: ignore[union-attr]
        )
        a_in = a_proj + self.dt_bias.to(device=x.device, dtype=torch.float32)  # type: ignore[union-attr]
        a_scale = torch.exp(self.A_log.to(device=x.device, dtype=torch.float32))  # type: ignore[union-attr]
        a = torch.exp(-a_scale * F.softplus(a_in))
        b_proj = F.linear(
            xw,
            self.in_proj_b.weight.to(device=x.device, dtype=torch.float32),  # type: ignore[union-attr]
            None if self.in_proj_b.bias is None else self.in_proj_b.bias.to(device=x.device, dtype=torch.float32),  # type: ignore[union-attr]
        )
        beta = torch.sigmoid(b_proj)

    delta_out, _ = v70_delta_postread_cuda(
        q, k, v, a, beta,
        doc_ids=doc_ids,
        l2_norm_qk=True,
        scale_q_by_inv_sqrt_rk=True,
        return_final_state=False,
    )
    normed = self.norm(delta_out, z).reshape(bsz, seqlen, self.value_dim)  # type: ignore[operator]
    out = self.out_proj(normed)  # type: ignore[operator]
    if getattr(self, "use_oscillatory_rope", False) and self.osc_in is not None and self.osc_scan is not None and self.osc_out is not None:
        osc_v = self.osc_in(x)  # type: ignore[operator]
        osc_r = self.osc_scan(osc_v, doc_ids=doc_ids).reshape(bsz, seqlen, self.osc_scan.n_pairs * 2)  # type: ignore[operator,union-attr]
        out = out + self.osc_out(osc_r)  # type: ignore[operator]
    return out


def _hooked_qwen_delta_forward(
    self: nn.Module,
    x: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    return_trace: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    hooks = self.__dict__.get("_v70_mk_hooks")
    if return_trace:
        return _call_orig_forward_with_trace_bypass(self, hooks, x, doc_ids=doc_ids, return_trace=True)
    if (
        _in_trace_bypass()
        or (not x.is_cuda)
        or x.dtype == torch.float64
        or self.in_proj_a.weight.dtype == torch.float64  # type: ignore[union-attr]
        or self.in_proj_b.weight.dtype == torch.float64  # type: ignore[union-attr]
        or self.A_log.dtype == torch.float64  # type: ignore[union-attr]
        or int(self.head_k_dim) > 1024  # type: ignore[arg-type]
        or (not megakernel_available())
    ):
        return _call_orig_forward(self, hooks, x, doc_ids=doc_ids, return_trace=False)

    mb70 = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    bsz, seqlen, _ = x.shape
    qkv_pre = self.in_proj_qkv(x)  # type: ignore[operator]
    qkv = F.silu(mb70.doc_masked_causal_conv1d(qkv_pre, self.conv1d.weight, self.conv1d.bias, doc_ids=doc_ids))  # type: ignore[union-attr]
    q_flat, k_flat, v_flat = torch.split(qkv, (self.key_dim, self.key_dim, self.value_dim), dim=-1)  # type: ignore[arg-type]
    q = q_flat.view(bsz, seqlen, self.num_k_heads, self.head_k_dim)
    k = k_flat.view(bsz, seqlen, self.num_k_heads, self.head_k_dim)
    v = v_flat.view(bsz, seqlen, self.num_v_heads, self.head_v_dim)
    z = self.in_proj_z(x).view(bsz, seqlen, self.num_v_heads, self.head_v_dim)  # type: ignore[operator]

    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xw = x.to(dtype=torch.float32)
        a_proj = F.linear(
            xw,
            self.in_proj_a.weight.to(device=x.device, dtype=torch.float32),  # type: ignore[union-attr]
            None if self.in_proj_a.bias is None else self.in_proj_a.bias.to(device=x.device, dtype=torch.float32),  # type: ignore[union-attr]
        )
        a_in = a_proj + self.dt_bias.to(device=x.device, dtype=torch.float32)  # type: ignore[union-attr]
        a_scale = torch.exp(self.A_log.to(device=x.device, dtype=torch.float32))  # type: ignore[union-attr]
        a = torch.exp(-a_scale * F.softplus(a_in))
        b_proj = F.linear(
            xw,
            self.in_proj_b.weight.to(device=x.device, dtype=torch.float32),  # type: ignore[union-attr]
            None if self.in_proj_b.bias is None else self.in_proj_b.bias.to(device=x.device, dtype=torch.float32),  # type: ignore[union-attr]
        )
        beta = torch.sigmoid(b_proj)

    delta_out, _ = v70_delta_postread_cuda(
        q, k, v, a, beta,
        doc_ids=doc_ids,
        l2_norm_qk=True,
        scale_q_by_inv_sqrt_rk=True,
        return_final_state=False,
    )
    normed = self.norm(delta_out, z).reshape(bsz, seqlen, self.value_dim)  # type: ignore[operator]
    return self.out_proj(normed)  # type: ignore[operator]


def _hooked_conj4_forward(self: nn.Module, x: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
    hooks = self.__dict__.get("_v70_mk_hooks")
    if (
        _in_trace_bypass()
        or (not x.is_cuda)
        or x.dtype == torch.float64
        or self.w_a.dtype == torch.float64  # type: ignore[union-attr]
        or int(self.kernel_size) > 16  # type: ignore[arg-type]
        or (not megakernel_available())
    ):
        return _call_orig_forward(self, hooks, x, doc_ids=doc_ids)
    return v70_conj4_silu_cuda(
        x, self.w_a, self.w_b, self.w_c, self.b_a, self.b_b, self.b_c, self.m2, self.m3, doc_ids=doc_ids  # type: ignore[arg-type]
    )


def _hooked_rmsnorm_gated_forward(self: nn.Module, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    hooks = self.__dict__.get("_v70_mk_hooks")
    if (
        _in_trace_bypass()
        or (not x.is_cuda)
        or x.dtype == torch.float64
        or z.dtype == torch.float64
        or self.weight.dtype == torch.float64  # type: ignore[union-attr]
        or (not megakernel_available())
    ):
        return _call_orig_forward(self, hooks, x, z)
    return v70_rmsnorm_gated_cuda(
        x, z, self.weight, eps=float(self.eps), unit_offset=bool(self.unit_offset)  # type: ignore[arg-type]
    )


def _install_instance_forward(mod: nn.Module, wrapper_fn: Any) -> bool:
    """Idempotently install a bound instance `forward` storing original purely on `mod.__dict__` (deepcopy-safe, A10!)."""
    existing = mod.__dict__.get("_v70_mk_hooks")
    if isinstance(existing, dict):
        if existing.get("wrapper_fn") is wrapper_fn:
            return False
        existing["wrapper_fn"] = wrapper_fn
        mod.__dict__["forward"] = types.MethodType(wrapper_fn, mod)
        return True
    had_inst = "forward" in mod.__dict__
    if not had_inst:
        prev_in_dict = None
        orig_fwd = getattr(type(mod), "forward")
        orig_is_unbound = True
    else:
        prev_in_dict = mod.__dict__["forward"]
        orig_fwd = prev_in_dict
        orig_is_unbound = False
    mod.__dict__["_v70_mk_hooks"] = {
        "had_instance_forward": bool(had_inst),
        "prev_in_dict": prev_in_dict,
        "orig_forward": orig_fwd,
        "orig_is_unbound": orig_is_unbound,
        "wrapper_fn": wrapper_fn,
    }
    mod.__dict__["forward"] = types.MethodType(wrapper_fn, mod)
    return True


def _restore_instance_forward(mod: nn.Module) -> bool:
    hooks = mod.__dict__.pop("_v70_mk_hooks", None)
    if hooks is None:
        return False
    cur_fwd = mod.__dict__.get("forward")
    if getattr(cur_fwd, "__func__", None) is hooks["wrapper_fn"]:
        if not bool(hooks.get("had_instance_forward", False)):
            mod.__dict__.pop("forward", None)
        else:
            mod.__dict__["forward"] = hooks["prev_in_dict"]
        return True
    return False


def _enable_v67_core_o6_internal(
    core_opt: Any,
    *,
    fast_train: bool = True,
    compile_extension: bool = True,
    require_cuda_params: bool = True,
) -> tuple[bool, str | None]:
    if core_opt is None:
        return False, None
    atg_classes = _collect_sibling_classes("optim_chord_v67", V67_DIR, "benchmarks.v6_7_colab", "ChordATGOptim")
    if not atg_classes or not isinstance(core_opt, atg_classes):
        return False, None
    if not torch.cuda.is_available():
        return False, "CUDA not available"
    if require_cuda_params:
        has_cuda_param = any(
            isinstance(p, torch.Tensor) and p.is_cuda
            for g in getattr(core_opt, "param_groups", ())
            for p in g.get("params", ())
        )
        if not has_cuda_param:
            return False, None
    try:
        mk67 = _import_sibling("cuda_chord_v67_megakernel", V67_DIR, "benchmarks.v6_7_colab")
        if compile_extension:
            mk67._get_v67_atg_ext()
        saved = core_opt.__dict__.get("_v70_mk_v67_core_hooks")
        if saved is None:
            saved = {}
            core_opt.__dict__["_v70_mk_v67_core_hooks"] = saved
        for key, fn_name in (
            ("_clos3_backend_fn", "_mk_v67_clos3_backend"),
            ("_rowwise_backend_fn", "_mk_v67_rowwise_backend"),
            ("_softsign_backend_fn", "_mk_v67_softsign_backend"),
            ("_frob_active_backend_fn", "_mk_v67_frob_active_backend"),
            ("_commit_step_backend_fn", "_mk_v67_commit_step_backend"),
        ):
            fn = getattr(mk67, fn_name)
            if key not in saved:
                saved[key] = (getattr(core_opt, key, None), fn)
            setattr(core_opt, key, fn)
        if "_fast_train" not in saved:
            saved["_fast_train"] = (bool(core_opt._fast_train), bool(fast_train))
        core_opt._fast_train = bool(fast_train)
        return True, None
    except Exception as exc:
        disable_v67_core_o6_megakernel(core_opt)
        return False, f"{type(exc).__name__}: {exc}"


def enable_v67_core_o6_megakernel(
    core_opt: Any,
    *,
    fast_train: bool = True,
    compile_extension: bool = True,
    require_cuda_params: bool = True,
) -> bool:
    """Attach the verified v6.7 SM 7.5 batched/fused O6 CUDA backends onto a CUDA `ChordATGOptim`
    with ZERO strong global references (100% weakref GC-clean, closes B7/B8)."""
    ok, _err = _enable_v67_core_o6_internal(
        core_opt,
        fast_train=fast_train,
        compile_extension=compile_extension,
        require_cuda_params=require_cuda_params,
    )
    return ok


def disable_v67_core_o6_megakernel(core_opt: Any) -> int:
    """Cleanly restore all v6.7 core O6 backend hooks installed by `enable_v67_core_o6_megakernel`."""
    if core_opt is None:
        return 0
    saved = core_opt.__dict__.pop("_v70_mk_v67_core_hooks", None)
    if not isinstance(saved, dict):
        return 0
    restored = 0
    for key, (prev_val, installed_val) in saved.items():
        if key == "_fast_train":
            core_opt._fast_train = bool(prev_val)
            restored += 1
        elif getattr(core_opt, key, None) is installed_val:
            setattr(core_opt, key, prev_val)
            restored += 1
    return restored


# ============================================================================
# SECTION 4D: Family C (Chord v7.3) Register-Resident Autograd Wrappers & Hooks
# ============================================================================

def _v73_can_use_cuda(ext: Any, *tensors: torch.Tensor | None) -> bool:
    if ext is None:
        return False
    for t in tensors:
        if t is None:
            continue
        if (not t.is_cuda) or t.dtype not in (torch.float32, torch.float16, torch.bfloat16) or t.is_conj() or t.is_neg():
            return False
    return True


def _v73_dtype_code_py(dt: torch.dtype) -> int:
    if dt == torch.float32:
        return 0
    if dt == torch.float16:
        return 1
    if dt == torch.bfloat16:
        return 2
    raise ValueError(f"Unsupported v7.3 CUDA dtype: {dt}")


def _v73_doc_seg_ids(doc_ids: torch.Tensor | None, bsz: int, seqlen: int, device: torch.device) -> torch.Tensor | None:
    if doc_ids is None:
        return None
    if doc_ids.is_floating_point() or doc_ids.is_complex() or doc_ids.dtype == torch.bool:
        raise ValueError(f"doc_ids must be an integer tensor, got dtype={doc_ids.dtype}")
    if doc_ids.ndim != 2 or tuple(doc_ids.shape) != (bsz, seqlen):
        raise ValueError(f"doc_ids must have shape ({bsz}, {seqlen}), got {tuple(doc_ids.shape)}")
    d = doc_ids.to(device=device, dtype=torch.int64).contiguous()
    if seqlen <= 1:
        return torch.zeros((bsz, seqlen), device=device, dtype=torch.int64)
    diff = (d[:, 1:] != d[:, :-1]).to(dtype=torch.int64)
    return torch.cat((torch.zeros((bsz, 1), device=device, dtype=torch.int64), diff.cumsum(dim=1)), dim=1).contiguous()


# ---- Pillar 2A: SwiGLU Activation (128-bit BF16 Fwd / 64-bit BF16 Bwd) ----

class _V73SwiGLUActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        ext = build_v70_cuda_extension(strict=False)
        assert ext is not None
        g_c = gate.contiguous()
        u_c = up.contiguous()
        out = ext.v73_swiglu_act_fwd_cuda(g_c, u_c)
        ctx.save_for_backward(g_c, u_c)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        (dy,) = grad_outputs
        g_c, u_c = ctx.saved_tensors
        if dy is None:
            return None, None
        ext = build_v70_cuda_extension(strict=False)
        assert ext is not None
        dg, du = ext.v73_swiglu_act_bwd_cuda(dy.contiguous(), g_c, u_c)
        return (dg if ctx.needs_input_grad[0] else None), (du if ctx.needs_input_grad[1] else None)


def v73_swiglu_act_cuda(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Register-resident SwiGLU activation `SiLU(gate) * up` (`<= 32` regs, `100%` `sm_89` occ)."""
    if gate.shape != up.shape:
        raise ValueError(f"gate shape {tuple(gate.shape)} != up shape {tuple(up.shape)}")
    if gate.dtype != up.dtype or gate.device != up.device:
        raise ValueError("gate and up must share device and dtype")
    ext = build_v70_cuda_extension(strict=False) if gate.is_cuda else None
    if _v73_can_use_cuda(ext, gate, up) and gate.numel() > 0:
        return _V73SwiGLUActFn.apply(gate, up)  # type: ignore[return-value]
    work_dt = torch.float64 if gate.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=gate.device.type, enabled=False):
        out = F.silu(gate.to(dtype=work_dt)) * up.to(dtype=work_dt)
    return out.to(dtype=gate.dtype)


# ---- Pillar 2B: Fused ResidualAdd + RMSNorm (`<= 40` regs, `100%` `sm_89` occ) ----

class _V73ResRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor | None,
        eps: float,
        unit_offset: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ext = build_v70_cuda_extension(strict=False)
        assert ext is not None
        x_c = x.contiguous()
        r_c = None if residual is None else residual.contiguous()
        w_c = None if weight is None else weight.contiguous()
        y_out, h_out, inv_s, rstd_s = ext.v73_res_rmsnorm_fwd_cuda(x_c, r_c, w_c, float(eps), bool(unit_offset))
        ctx.unit_offset = bool(unit_offset)
        ctx.has_residual = residual is not None
        ctx.has_weight = weight is not None
        ctx.save_for_backward(
            h_out,
            w_c if w_c is not None else torch.empty(0, device=x.device),
            inv_s,
            rstd_s,
        )
        return y_out, h_out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        dy, d_h_next = grad_outputs
        h_in, w_saved, inv_s, rstd_s = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dres = bool(ctx.has_residual and ctx.needs_input_grad[1])
        need_dw = bool(ctx.has_weight and ctx.needs_input_grad[2])
        if dy is None:
            if d_h_next is None:
                return None, None, None, None, None
            dx_c = d_h_next.contiguous()
            dw_z = torch.zeros_like(w_saved) if need_dw else None
            return (dx_c if need_dx else None), (dx_c if need_dres else None), dw_z, None, None
        ext = build_v70_cuda_extension(strict=False)
        assert ext is not None
        w_arg = w_saved if ctx.has_weight else None
        dh_arg = None if (d_h_next is None or (not ctx.has_residual)) else d_h_next.contiguous()
        dx_comb, dw_out = ext.v73_res_rmsnorm_bwd_cuda(
            dy.contiguous(), h_in, w_arg, dh_arg, inv_s, rstd_s, bool(ctx.unit_offset), bool(need_dw)
        )
        return (
            dx_comb if need_dx else None,
            dx_comb if need_dres else None,
            dw_out if need_dw else None,
            None,
            None,
        )


def v73_res_rmsnorm_cuda(
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    *,
    eps: float = 1.0e-6,
    unit_offset: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused ResidualAdd + RMSNorm (`h = x + residual`, `y = RMSNorm(h)`).

    Returns `(y, h)` when `residual is not None`, otherwise `y`.
    """
    if x.ndim < 2:
        raise ValueError(f"Expected x.ndim >= 2, got {tuple(x.shape)}")
    if (not math.isfinite(eps)) or eps <= 0.0:
        raise ValueError(f"eps must be positive and finite, got {eps}")
    if residual is not None and (residual.shape != x.shape or residual.dtype != x.dtype or residual.device != x.device):
        raise ValueError("residual must match x shape, dtype, and device")
    if weight is not None and (weight.ndim != 1 or int(weight.size(0)) != int(x.size(-1))):
        raise ValueError(f"weight must have shape ({int(x.size(-1))},), got {tuple(weight.shape)}")
    ext = build_v70_cuda_extension(strict=False) if x.is_cuda else None
    if _v73_can_use_cuda(ext, x, residual, weight) and x.numel() > 0:
        y_out, h_out = _V73ResRMSNormFn.apply(x, residual, weight, float(eps), bool(unit_offset))  # type: ignore[misc]
        return (y_out, h_out) if residual is not None else y_out

    mb70 = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    if residual is not None:
        h_out = (x + residual).to(dtype=x.dtype)
        y_out = mb70.rms_norm_v70(h_out, weight, eps=float(eps), unit_offset=bool(unit_offset))
        return y_out, h_out
    return mb70.rms_norm_v70(x, weight, eps=float(eps), unit_offset=bool(unit_offset))


# ---- Pillar 2C: Fused Q/K RMSNorm + Partial RoPE (`<= 48` regs, `>= 83.3%` `sm_89` occ) ----

class _V73QKNormPartialRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        positions: torch.Tensor | None,
        rotary_dim: int,
        rope_theta: float,
        eps: float,
        unit_offset: bool,
    ) -> torch.Tensor:
        ext = build_v70_cuda_extension(strict=False)
        assert ext is not None
        x_c = x.contiguous()
        w_c = None if weight is None else weight.contiguous()
        p_c = None if positions is None else positions.to(device=x.device, dtype=torch.int64).contiguous()
        y_out, inv_s, rstd_s = ext.v73_qk_norm_partial_rope_fwd_cuda(
            x_c, w_c, p_c, int(rotary_dim), float(rope_theta), float(eps), bool(unit_offset)
        )
        ctx.rotary_dim = int(rotary_dim)
        ctx.rope_theta = float(rope_theta)
        ctx.unit_offset = bool(unit_offset)
        ctx.has_weight = weight is not None
        ctx.has_pos = p_c is not None
        ctx.save_for_backward(
            x_c,
            w_c if w_c is not None else torch.empty(0, device=x.device),
            p_c if p_c is not None else torch.empty(0, device=x.device, dtype=torch.int64),
            inv_s,
            rstd_s,
        )
        return y_out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        (dy,) = grad_outputs
        if dy is None:
            return None, None, None, None, None, None, None
        x_c, w_saved, p_saved, inv_s, rstd_s = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.has_weight and ctx.needs_input_grad[1])
        ext = build_v70_cuda_extension(strict=False)
        assert ext is not None
        dx_out, dw_out = ext.v73_qk_norm_partial_rope_bwd_cuda(
            dy.contiguous(),
            x_c,
            w_saved if ctx.has_weight else None,
            p_saved if ctx.has_pos else None,
            inv_s,
            rstd_s,
            int(ctx.rotary_dim),
            float(ctx.rope_theta),
            bool(ctx.unit_offset),
            bool(need_dw),
        )
        return (dx_out if need_dx else None), (dw_out if need_dw else None), None, None, None, None, None


def v73_qk_norm_partial_rope_cuda(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    rotary_dim: int,
    rope_theta: float = 1.0e7,
    eps: float = 1.0e-6,
    unit_offset: bool = False,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Q/K RMSNorm + Partial RoPE (`rotate_half` on `[0, rotary_dim)`) in registers."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D [B, T, H, D], got {tuple(x.shape)}")
    dim = int(x.size(-1))
    if rotary_dim < 0 or rotary_dim > dim or (rotary_dim % 2) != 0:
        raise ValueError(f"Invalid rotary_dim={rotary_dim} for head_dim={dim}")
    if (not math.isfinite(rope_theta)) or rope_theta <= 0.0 or (not math.isfinite(eps)) or eps <= 0.0:
        raise ValueError(f"Invalid rope_theta={rope_theta} or eps={eps}")
    if weight is not None and (weight.ndim != 1 or int(weight.size(0)) != dim):
        raise ValueError(f"weight shape mismatch: expected ({dim},), got {tuple(weight.shape)}")
    if positions is not None:
        if positions.is_floating_point() or positions.is_complex() or positions.dtype == torch.bool:
            raise ValueError(f"positions must be an integer tensor, got dtype={positions.dtype}")
        if positions.ndim != 2 or tuple(positions.shape) != (int(x.size(0)), int(x.size(1))):
            raise ValueError(f"positions shape mismatch: expected ({int(x.size(0))}, {int(x.size(1))}), got {tuple(positions.shape)}")

    ext = build_v70_cuda_extension(strict=False) if x.is_cuda else None
    if _v73_can_use_cuda(ext, x, weight) and x.numel() > 0:
        return _V73QKNormPartialRoPEFn.apply(  # type: ignore[return-value]
            x, weight, positions, int(rotary_dim), float(rope_theta), float(eps), bool(unit_offset)
        )
    mb70 = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    xn = mb70.rms_norm_v70(x, weight, eps=float(eps), unit_offset=bool(unit_offset))
    return mb70.apply_partial_rope(xn, int(rotary_dim), rope_theta=float(rope_theta), positions=positions)


# ---- Pillar 1B: Register-Resident BF16/FP32 RMSNormGated ----

class _V73RMSNormGatedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        unit_offset: bool,
    ) -> torch.Tensor:
        ext = build_v70_cuda_extension(strict=False)
        assert ext is not None
        x_c = x.contiguous()
        z_c = z.contiguous()
        w_c = weight.contiguous()
        y_out, norm_stats = ext.v73_rmsnorm_gated_fwd_cuda(x_c, z_c, w_c, float(eps), bool(unit_offset))
        ctx.unit_offset = bool(unit_offset)
        ctx.save_for_backward(x_c, z_c, w_c, norm_stats)
        return y_out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        (dy,) = grad_outputs
        if dy is None:
            return None, None, None, None, None
        x_c, z_c, w_c, norm_stats = ctx.saved_tensors
        need_dx, need_dz, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1]), bool(ctx.needs_input_grad[2])
        ext = build_v70_cuda_extension(strict=False)
        assert ext is not None
        dx, dz, dw = ext.v73_rmsnorm_gated_bwd_cuda(
            dy.contiguous(), x_c, z_c, w_c, norm_stats, bool(ctx.unit_offset), bool(need_dw)
        )
        return (dx if need_dx else None), (dz if need_dz else None), (dw if need_dw else None), None, None


def v73_rmsnorm_gated_cuda(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1.0e-6,
    unit_offset: bool = False,
) -> torch.Tensor:
    """Register-resident BF16/FP16/FP32 `RMSNorm(x) * gain * SiLU(z)` (`<= 48` regs, `83.3%` `sm_89` occ)."""
    if x.ndim < 2 or x.shape != z.shape:
        raise ValueError(f"Expected matching x/z shapes with ndim>=2, got {tuple(x.shape)} vs {tuple(z.shape)}")
    if weight.ndim != 1 or int(weight.size(0)) != int(x.size(-1)):
        raise ValueError(f"weight shape mismatch: expected ({int(x.size(-1))},), got {tuple(weight.shape)}")
    if (not math.isfinite(eps)) or eps <= 0.0:
        raise ValueError(f"eps must be positive and finite, got {eps}")
    ext = build_v70_cuda_extension(strict=False) if x.is_cuda else None
    if _v73_can_use_cuda(ext, x, z, weight) and x.dtype == z.dtype and x.numel() > 0:
        return _V73RMSNormGatedFn.apply(x, z, weight, float(eps), bool(unit_offset))  # type: ignore[return-value]
    mb70 = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    orig_dt = x.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xn = mb70.rms_norm_v70(x.to(dtype=work_dt), None, eps=float(eps), unit_offset=False)
        w_w = weight.to(device=x.device, dtype=work_dt)
        g = (1.0 + w_w) if unit_offset else w_w
        out = (xn * g) * F.silu(z.to(dtype=work_dt))
    return out.to(dtype=orig_dt)


# ---- Pillar 1A: Register-Resident Chunkwise-WY GatedDeltaNet (C=16) ----

def _v73_delta_wy_reference(
    qkv_pre: torch.Tensor,
    conv_w_lag: torch.Tensor,
    conv_b: torch.Tensor | None,
    a_proj: torch.Tensor,
    b_proj: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    seg_ids: torch.Tensor | None,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable Chunkwise-WY (`C=16`) reference matching `chord_v73_delta_wy_*` bit-for-bit."""
    bsz, seqlen, qkv_dim = qkv_pre.shape
    k_size = int(conv_w_lag.size(1))
    orig_dt = qkv_pre.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    rep = num_v_heads // num_k_heads
    q_dim = num_k_heads * head_k_dim
    dev = qkv_pre.device

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        xw = qkv_pre.to(dtype=work_dt)
        wl = conv_w_lag.to(device=dev, dtype=work_dt)
        conv_out = torch.zeros_like(xw)
        if conv_b is not None:
            conv_out = conv_out + conv_b.to(device=dev, dtype=work_dt).view(1, 1, qkv_dim)
        for d in range(min(k_size, seqlen)):
            wd = wl[:, d].view(1, 1, qkv_dim)
            if d == 0:
                conv_out = conv_out + xw * wd
            else:
                xp = xw[:, :-d, :]
                if seg_ids is not None:
                    same = (seg_ids[:, d:] == seg_ids[:, :-d]).unsqueeze(-1).to(dtype=work_dt)
                    xp = xp * same
                conv_out = torch.cat((conv_out[:, :d, :], conv_out[:, d:, :] + xp * wd), dim=1)

        qkv = F.silu(conv_out)
        q_raw, k_raw, v_raw = torch.split(qkv, (q_dim, q_dim, num_v_heads * head_v_dim), dim=-1)
        q_4 = q_raw.view(bsz, seqlen, num_k_heads, head_k_dim)
        k_4 = k_raw.view(bsz, seqlen, num_k_heads, head_k_dim)
        v_4 = v_raw.view(bsz, seqlen, num_v_heads, head_v_dim)

        # B5: Max-scaled overflow-safe differentiable L2-norm (immune to |q|,|k|=1e20..3.4e38!)
        def _safe_l2_n(t: torch.Tensor, scale_out: float = 1.0) -> torch.Tensor:
            tmax = t.detach().abs().amax(dim=-1, keepdim=True)
            big = torch.isfinite(tmax) & (tmax > 1.0)
            sc = torch.where(big, tmax, torch.ones_like(tmax))
            inv_sc = 1.0 / sc
            ts = t * inv_sc
            eps_s = 1.0e-6 * (inv_sc * inv_sc)
            return ts * torch.rsqrt((ts * ts).sum(dim=-1, keepdim=True) + eps_s) * scale_out

        q_n = _safe_l2_n(q_4, 1.0 / math.sqrt(float(head_k_dim)))
        k_n = _safe_l2_n(k_4, 1.0)
        if rep > 1:
            q_n = q_n.repeat_interleave(rep, dim=2)
            k_n = k_n.repeat_interleave(rep, dim=2)

        a_in = a_proj.to(device=dev, dtype=work_dt) + dt_bias.to(device=dev, dtype=work_dt).view(1, 1, num_v_heads)
        g_log = -torch.exp(A_log.to(device=dev, dtype=work_dt)).view(1, 1, num_v_heads) * F.softplus(a_in)
        beta = torch.sigmoid(b_proj.to(device=dev, dtype=work_dt))

        S = torch.zeros((bsz, num_v_heads, head_v_dim, head_k_dim), device=dev, dtype=work_dt)
        out_chunks: list[torch.Tensor] = []
        n_ch = (seqlen + chunk_size - 1) // chunk_size
        for ch in range(n_ch):
            t0 = ch * chunk_size
            t1 = min(seqlen, t0 + chunk_size)
            clen = t1 - t0
            qc = q_n[:, t0:t1].permute(0, 2, 1, 3)      # [B, H_v, C, r_k]
            kc = k_n[:, t0:t1].permute(0, 2, 1, 3)      # [B, H_v, C, r_k]
            vc = v_4[:, t0:t1].permute(0, 2, 1, 3)      # [B, H_v, C, r_v]
            gc = g_log[:, t0:t1].permute(0, 2, 1)       # [B, H_v, C]
            bc = beta[:, t0:t1].permute(0, 2, 1)        # [B, H_v, C]

            # Build per-batch segment reset ids within chunk
            if seg_ids is not None:
                if t0 == 0:
                    rst0 = torch.zeros((bsz, 1), device=dev, dtype=torch.int64)
                else:
                    rst0 = (seg_ids[:, t0:t0 + 1] != seg_ids[:, t0 - 1:t0]).to(dtype=torch.int64)
                if clen > 1:
                    rst_rest = (seg_ids[:, t0 + 1:t1] != seg_ids[:, t0:t1 - 1]).to(dtype=torch.int64)
                    rst = torch.cat((rst0, rst_rest), dim=1)
                else:
                    rst = rst0
                cid = rst.cumsum(dim=1)  # [B, C]
            else:
                cid = torch.zeros((bsz, clen), device=dev, dtype=torch.int64)

            # B6: Exact direct intra-chunk decay sums (ZERO prefix subtraction G[i]-G[j] -> exact after g=-1e8!)
            cid_e = cid.unsqueeze(1)  # [B, 1, C]
            same_c = (cid_e.unsqueeze(-1) == cid_e.unsqueeze(-2))  # [B, 1, C, C]
            idx_c = torch.arange(clen, device=dev, dtype=torch.int64)
            tril_incl = idx_c.unsqueeze(1) >= idx_c.unsqueeze(0)
            tril_strict = idx_c.unsqueeze(1) > idx_c.unsqueeze(0)
            mask_A = same_c & tril_incl
            mask_M = same_c & tril_strict

            m_btwn = (idx_c.view(1, 1, 1, 1, clen) > idx_c.view(1, 1, 1, clen, 1)) & (
                idx_c.view(1, 1, 1, 1, clen) <= idx_c.view(1, 1, clen, 1, 1)
            )
            diff_G = torch.where(mask_A.unsqueeze(-1) & m_btwn, gc[:, :, None, None, :], torch.zeros_like(gc[:, :, None, None, :])).sum(dim=-1)
            Gamma = torch.exp(diff_G)
            KK = torch.matmul(kc, kc.transpose(-1, -2))  # [B, H_v, C, C]
            QK = torch.matmul(qc, kc.transpose(-1, -2))  # [B, H_v, C, C]

            eye_c = torch.eye(clen, device=dev, dtype=work_dt).view(1, 1, clen, clen)
            M = eye_c + torch.where(mask_M, bc.unsqueeze(-1) * Gamma * KK, torch.zeros_like(KK))
            A_intra = torch.where(mask_A, Gamma * QK, torch.zeros_like(QK))

            # Unit lower-triangular inverse T = M^{-1}
            T_mat = torch.linalg.solve_triangular(M, eye_c.expand_as(M), upper=False, unitriangular=True)

            m_le_i = idx_c.view(1, 1, 1, clen) <= idx_c.view(1, 1, clen, 1)
            g0_sum = torch.where(m_le_i & (cid_e.unsqueeze(-1) == 0), gc.unsqueeze(-2), torch.zeros_like(gc.unsqueeze(-2))).sum(dim=-1)
            gamma0 = torch.where(cid_e == 0, torch.exp(g0_sum), torch.zeros_like(gc))  # [B, H_v, C]

            last_c = cid_e[:, :, -1:]
            m_gt_i = idx_c.view(1, 1, 1, clen) > idx_c.view(1, 1, clen, 1)
            de_sum = torch.where(m_gt_i & (cid_e.unsqueeze(-1) == last_c.unsqueeze(-1)), gc.unsqueeze(-2), torch.zeros_like(gc.unsqueeze(-2))).sum(dim=-1)
            delta_end = torch.where(cid_e == last_c, torch.exp(de_sum), torch.zeros_like(gc))
            alpha_end = gamma0[:, :, -1]

            ks = torch.einsum("bhvk,bhck->bhcv", S, kc)
            qs = torch.einsum("bhvk,bhck->bhcv", S, qc)
            rhs = bc.unsqueeze(-1) * (vc - gamma0.unsqueeze(-1) * ks)
            u = torch.matmul(T_mat, rhs)  # [B, H_v, C, r_v]
            oc = gamma0.unsqueeze(-1) * qs + torch.matmul(A_intra, u)  # [B, H_v, C, r_v]
            out_chunks.append(oc.permute(0, 2, 1, 3))

            S = alpha_end[:, :, None, None] * S + torch.einsum("bhcv,bhck->bhvk", delta_end.unsqueeze(-1) * u, kc)

        out_all = torch.cat(out_chunks, dim=1) if out_chunks else torch.empty((bsz, 0, num_v_heads, head_v_dim), device=dev, dtype=work_dt)
    return out_all.to(dtype=orig_dt), S


class _V73DeltaWYFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        qkv_pre: torch.Tensor,
        conv_w_lag: torch.Tensor,
        conv_b: torch.Tensor | None,
        a_proj: torch.Tensor,
        b_proj: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        seg: torch.Tensor | None,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        return_final_state: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ext = build_v70_cuda_extension(strict=False)
        assert ext is not None
        need_bwd = any(
            t is not None and t.requires_grad
            for t in (qkv_pre, conv_w_lag, conv_b, a_proj, b_proj, A_log, dt_bias)
        )
        qkv_c = qkv_pre.contiguous()
        cw_f32 = conv_w_lag.to(dtype=torch.float32).contiguous()
        cb_f32 = None if conv_b is None else conv_b.to(dtype=torch.float32).contiguous()
        ap_f32 = a_proj.to(dtype=torch.float32).contiguous()
        bp_f32 = b_proj.to(dtype=torch.float32).contiguous()
        al_f32 = A_log.to(dtype=torch.float32).contiguous()
        dt_f32 = dt_bias.to(dtype=torch.float32).contiguous()
        seg_c = None if seg is None else seg.to(device=qkv_c.device, dtype=torch.int64).contiguous()

        out_f32, q_n, k_n, v_act, g_log, beta, TA_mat, chunk_meta, s_ckpt, s_final = ext.v73_delta_wy_fwd_cuda(
            qkv_c, cw_f32, cb_f32, ap_f32, bp_f32, al_f32, dt_f32, seg_c,
            int(num_k_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim),
            bool(need_bwd), bool(return_final_state),
        )
        ctx.has_conv_b = cb_f32 is not None
        ctx.has_seg = seg_c is not None
        ctx.return_final_state = bool(return_final_state)
        ctx.in_dtypes = (
            qkv_pre.dtype, conv_w_lag.dtype, (None if conv_b is None else conv_b.dtype),
            a_proj.dtype, b_proj.dtype, A_log.dtype, dt_bias.dtype,
        )
        ctx.save_for_backward(
            qkv_c, cw_f32,
            cb_f32 if cb_f32 is not None else torch.empty(0, device=qkv_c.device, dtype=torch.float32),
            ap_f32, bp_f32, al_f32, dt_f32,
            seg_c if seg_c is not None else torch.empty(0, device=qkv_c.device, dtype=torch.int64),
            q_n, k_n, v_act, g_log, beta, TA_mat, chunk_meta, s_ckpt,
        )
        if not return_final_state:
            ctx.mark_non_differentiable(s_final)
        return out_f32.to(dtype=qkv_pre.dtype), s_final

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        d_out, d_sf = grad_outputs
        if d_out is None and (d_sf is None or not ctx.return_final_state):
            return (None,) * 13
        (
            qkv_c, cw_f32, cb_s, ap_f32, bp_f32, al_f32, dt_f32, seg_s,
            q_n, k_n, v_act, g_log, beta, TA_mat, chunk_meta, s_ckpt,
        ) = ctx.saved_tensors
        d_out_f32 = torch.zeros_like(v_act) if d_out is None else d_out.to(dtype=torch.float32).contiguous()
        d_sf_arg = None if (d_sf is None or not ctx.return_final_state) else d_sf.to(dtype=torch.float32).contiguous()
        ext = build_v70_cuda_extension(strict=False)
        assert ext is not None
        dqkv, dcw, dcb, dap, dbp, dal, ddt = ext.v73_delta_wy_bwd_cuda(
            qkv_c, cw_f32,
            cb_s if ctx.has_conv_b else None,
            ap_f32, bp_f32, al_f32, dt_f32,
            seg_s if ctx.has_seg else None,
            q_n, k_n, v_act, g_log, beta, TA_mat, chunk_meta, s_ckpt, d_out_f32, d_sf_arg,
        )
        dts = ctx.in_dtypes
        return (
            dqkv.to(dtype=dts[0]) if ctx.needs_input_grad[0] else None,
            dcw.to(dtype=dts[1]) if ctx.needs_input_grad[1] else None,
            (dcb.to(dtype=dts[2]) if (ctx.has_conv_b and ctx.needs_input_grad[2]) else None),
            dap.to(dtype=dts[3]) if ctx.needs_input_grad[3] else None,
            dbp.to(dtype=dts[4]) if ctx.needs_input_grad[4] else None,
            dal.to(dtype=dts[5]) if ctx.needs_input_grad[5] else None,
            ddt.to(dtype=dts[6]) if ctx.needs_input_grad[6] else None,
            None, None, None, None, None, None,
        )


def v73_gated_deltanet_chunk_wy_cuda(
    qkv_pre: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    a_proj: torch.Tensor,
    b_proj: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    z: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    rms_norm_eps: float = 1.0e-6,
    norm_unit_offset: bool = False,
    doc_ids: torch.Tensor | None = None,
    conv_w_lag_ordered: bool = False,
    return_final_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """End-to-end fused Chunkwise-WY (`C=16`) GatedDeltaNet (+ optional fused `RMSNormGated`).

    Fuses causal doc-masked Conv1D-K + SiLU + L2-Norm(Q,K) + `1/sqrt(r_k)` + softplus/sigmoid gating
    + exact `16x16` WY lower-triangular inverse + register-resident state propagation (`<= 64` regs).
    """
    if qkv_pre.ndim != 3:
        raise ValueError(f"qkv_pre must be 3D [B, T, qkv_dim], got {tuple(qkv_pre.shape)}")
    bsz, seqlen, qkv_dim = qkv_pre.shape
    if num_k_heads <= 0 or num_v_heads <= 0 or (num_v_heads % num_k_heads) != 0:
        raise ValueError(f"Invalid heads num_k_heads={num_k_heads}, num_v_heads={num_v_heads}")
    expected_qkv = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
    if qkv_dim != expected_qkv:
        raise ValueError(f"qkv_dim {qkv_dim} != expected {expected_qkv}")

    if conv_w_lag_ordered:
        if conv_w.ndim != 2 or int(conv_w.size(0)) != qkv_dim:
            raise ValueError(f"Expected lag-ordered conv_w [qkv_dim={qkv_dim}, K], got {tuple(conv_w.shape)}")
        cw_lag = conv_w
    else:
        if conv_w.ndim != 3 or int(conv_w.size(0)) != qkv_dim or int(conv_w.size(1)) != 1:
            raise ValueError(f"Expected Conv1d weight [qkv_dim={qkv_dim}, 1, K], got {tuple(conv_w.shape)}")
        cw_lag = conv_w.squeeze(1).flip(-1)

    seg = _v73_doc_seg_ids(doc_ids, bsz, seqlen, qkv_pre.device)
    ext = build_v70_cuda_extension(strict=False) if qkv_pre.is_cuda else None
    use_cuda = (
        _v73_can_use_cuda(ext, qkv_pre, cw_lag, conv_b, a_proj, b_proj, A_log, dt_bias)
        and head_k_dim <= 128
        and (bsz * num_v_heads) <= 65535
        and bsz > 0 and seqlen > 0
    )
    if use_cuda:
        delta_out, s_final = _V73DeltaWYFn.apply(  # type: ignore[misc]
            qkv_pre, cw_lag, conv_b, a_proj, b_proj, A_log, dt_bias, seg,
            int(num_k_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim), bool(return_final_state),
        )
    else:
        delta_out, s_final = _v73_delta_wy_reference(
            qkv_pre, cw_lag, conv_b, a_proj, b_proj, A_log, dt_bias, seg,
            num_k_heads=num_k_heads, num_v_heads=num_v_heads,
            head_k_dim=head_k_dim, head_v_dim=head_v_dim,
        )

    if z is not None:
        if norm_weight is None:
            raise ValueError("norm_weight must be provided when z is provided")
        delta_out = v73_rmsnorm_gated_cuda(
            delta_out, z, norm_weight, eps=float(rms_norm_eps), unit_offset=bool(norm_unit_offset)
        )
    if return_final_state:
        return delta_out, s_final
    return delta_out


# ---- Pillar 3: Flash-Style Register-Resident paged_secant Attention ----

def _v73_paged_secant_partition_meta(
    bsz: int,
    seqlen: int,
    win_sz: int,
    page_sz: int,
    doc_ids: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Pure-device O(B*T) partition returning `(meta_bt [B,T,3], page_tok [B,N_p,P], page_val [B,N_p] uint8, n_rem_cap)`."""
    t_idx = torch.arange(seqlen, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, seqlen)
    if doc_ids is None:
        seg_start = torch.zeros((bsz, seqlen), device=device, dtype=torch.int64)
        seg_end = torch.full((bsz, seqlen), seqlen, device=device, dtype=torch.int64)
    else:
        seg_vals = _v73_doc_seg_ids(doc_ids, bsz, seqlen, device)
        assert seg_vals is not None
        is_start = torch.ones((bsz, seqlen), device=device, dtype=torch.bool)
        is_end = torch.ones((bsz, seqlen), device=device, dtype=torch.bool)
        if seqlen > 1:
            diff = seg_vals[:, 1:] != seg_vals[:, :-1]
            is_start[:, 1:] = diff
            is_end[:, :-1] = diff
        seg_start = torch.where(is_start, t_idx, torch.zeros_like(t_idx)).cummax(dim=1).values
        end_cand = torch.where(is_end, t_idx + 1, torch.full_like(t_idx, seqlen))
        seg_end = end_cand.flip(1).cummin(dim=1).values.flip(1)

    doc_pos = t_idx - seg_start
    win_lo = torch.maximum(seg_start, t_idx - (win_sz - 1))
    rem_end = seg_start + ((win_lo - seg_start) // page_sz) * page_sz
    n_rem_cap = max(0, (seqlen - win_sz) // page_sz)

    if n_rem_cap == 0:
        zeros_bt = torch.zeros((bsz, seqlen), device=device, dtype=torch.int64)
        meta_bt = torch.stack((rem_end, zeros_bt, zeros_bt), dim=-1).contiguous()
        page_tok = torch.empty((bsz, 0, page_sz), device=device, dtype=torch.int64)
        page_val = torch.empty((bsz, 0), device=device, dtype=torch.uint8)
        return meta_bt, page_tok, page_val, 0

    is_rem_start = ((doc_pos % page_sz) == 0) & ((t_idx + page_sz + win_sz) <= seg_end)
    pref_cnt = is_rem_start.to(torch.int64).cumsum(dim=1)
    pref_before = F.pad(pref_cnt[:, :-1], (1, 0), value=0)
    page_start = pref_before.gather(1, seg_start)
    n_active = (rem_end - seg_start) // page_sz
    page_end = page_start + n_active
    meta_bt = torch.stack((rem_end, page_start, page_end), dim=-1).contiguous()

    safe_slot = (pref_cnt - 1).clamp(0, n_rem_cap - 1)
    page_starts = torch.zeros((bsz, n_rem_cap), device=device, dtype=torch.int64)
    page_starts.scatter_add_(1, safe_slot, torch.where(is_rem_start, t_idx, torch.zeros_like(t_idx)))
    page_val_cnt = torch.zeros((bsz, n_rem_cap), device=device, dtype=torch.int64)
    page_val_cnt.scatter_add_(1, safe_slot, is_rem_start.to(torch.int64))
    page_val = (page_val_cnt > 0).to(torch.uint8).contiguous()
    offs = torch.arange(page_sz, device=device, dtype=torch.int64).view(1, 1, page_sz)
    page_tok = (page_starts.unsqueeze(-1) + offs).clamp(0, max(0, seqlen - 1)).contiguous()
    return meta_bt, page_tok, page_val, n_rem_cap


_V73_JACOBI_STAGE_CACHE: dict[tuple[int, str], list[tuple[torch.Tensor, torch.Tensor]]] = {}


def _v73_get_jacobi_stages(n: int, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Cached parallel round-robin (Brent-Luk) disjoint Givens index pairs for `[n, n]` Jacobi."""
    key = (int(n), str(device))
    cached = _V73_JACOBI_STAGE_CACHE.get(key)
    if cached is not None:
        return cached
    n_pad = n + (n & 1)
    half = n_pad // 2
    ring = list(range(1, n_pad))
    stages: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(n_pad - 1):
        order = [0] + ring
        ps: list[int] = []
        qs: list[int] = []
        for k in range(half):
            p_i = order[k]
            q_i = order[n_pad - 1 - k]
            if p_i < n and q_i < n:
                if p_i > q_i:
                    p_i, q_i = q_i, p_i
                ps.append(p_i)
                qs.append(q_i)
        stages.append((torch.tensor(ps, device=device, dtype=torch.long), torch.tensor(qs, device=device, dtype=torch.long)))
        ring = [ring[-1]] + ring[:-1]
    _V73_JACOBI_STAGE_CACHE[key] = stages
    return stages


def _v73_batched_mgs_qr_nosync(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync pure-device 2-pass re-orthogonalized Modified Gram-Schmidt QR on `[..., d, P]` (0 `linalg.*` / 0 syncs, B8!)."""
    d_dim = int(mat.size(-2))
    p_dim = int(mat.size(-1))
    lead = mat.shape[:-2]
    dev = mat.device
    dt = mat.dtype
    if p_dim == 0 or d_dim == 0:
        return (
            torch.empty(lead + (d_dim, p_dim), device=dev, dtype=dt),
            torch.empty(lead + (p_dim, p_dim), device=dev, dtype=dt),
        )
    tol_dep = 1.0e-14 if dt == torch.float64 else 1.0e-6
    q_cols: list[torch.Tensor] = []
    r_mat = torch.zeros(lead + (p_dim, p_dim), device=dev, dtype=dt)
    for j in range(p_dim):
        v = mat[..., :, j]
        v0_max = v.abs().amax(dim=-1, keepdim=True)
        if j > 0:
            q_prev = torch.stack(q_cols, dim=-1)  # [..., d, j]
            h1 = torch.matmul(q_prev.transpose(-1, -2), v.unsqueeze(-1)).squeeze(-1)
            v = v - torch.matmul(q_prev, h1.unsqueeze(-1)).squeeze(-1)
            h2 = torch.matmul(q_prev.transpose(-1, -2), v.unsqueeze(-1)).squeeze(-1)
            v = v - torch.matmul(q_prev, h2.unsqueeze(-1)).squeeze(-1)
            r_mat[..., :j, j] = h1 + h2
        vm = v.abs().amax(dim=-1, keepdim=True)
        vm_pos = torch.isfinite(vm) & (vm > 0.0)
        vm_safe = torch.where(vm_pos, vm, torch.ones_like(vm))
        vs = torch.where(vm_pos, v / vm_safe, torch.zeros_like(v))
        nrm = vm * torch.sqrt((vs * vs).sum(dim=-1, keepdim=True))
        valid = torch.isfinite(v0_max) & torch.isfinite(nrm) & (v0_max > 0.0) & (nrm > tol_dep * v0_max)
        safe_nrm = torch.where(valid, nrm, torch.ones_like(nrm))
        q_j = torch.where(valid, v / safe_nrm, torch.zeros_like(v))
        r_mat[..., j, j] = torch.where(valid.squeeze(-1), nrm.squeeze(-1), torch.zeros_like(nrm.squeeze(-1)))
        q_cols.append(q_j)
    return torch.stack(q_cols, dim=-1), r_mat


def _v73_batched_sym_jacobi_eigh_nosync(sym_mat: torch.Tensor, *, n_sweeps: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync pure-device parallel round-robin Jacobi eigendecomposition of symmetric `[..., n, n]` (0 `linalg.*` / 0 syncs, B8!)."""
    n = int(sym_mat.size(-1))
    lead = sym_mat.shape[:-2]
    dev = sym_mat.device
    dt = sym_mat.dtype
    if n == 0:
        return torch.empty(lead + (0,), device=dev, dtype=dt), torch.empty(lead + (0, 0), device=dev, dtype=dt)
    if n == 1:
        return sym_mat[..., 0, 0].unsqueeze(-1), torch.ones(lead + (1, 1), device=dev, dtype=dt)
    a_mat = sym_mat.clone()
    v_mat = torch.eye(n, device=dev, dtype=dt).expand(lead + (n, n)).clone()
    stages = _v73_get_jacobi_stages(n, dev)
    eps_tol = 1.0e-15 if dt == torch.float64 else 1.0e-7
    min_sc = 1.0e-300 if dt == torch.float64 else 1.0e-30
    for _ in range(n_sweeps):
        for p_idx, q_idx in stages:
            app = a_mat[..., p_idx, p_idx]
            aqq = a_mat[..., q_idx, q_idx]
            apq = a_mat[..., p_idx, q_idx]
            sc = torch.maximum(app.abs(), aqq.abs()).clamp_min(min_sc)
            act = torch.isfinite(apq) & torch.isfinite(app) & torch.isfinite(aqq) & (apq.abs() > (eps_tol * sc))
            safe_apq = torch.where(act, apq, torch.ones_like(apq))
            tau = torch.where(act, (aqq - app) / (2.0 * safe_apq), torch.zeros_like(apq))
            sgn = torch.where(tau >= 0.0, torch.ones_like(tau), -torch.ones_like(tau))
            t_rot = torch.where(act, sgn / (tau.abs() + torch.sqrt(1.0 + tau * tau)), torch.zeros_like(tau))
            c_rot = torch.rsqrt(1.0 + t_rot * t_rot)
            s_rot = t_rot * c_rot
            # Left update: B = J^T A on disjoint row pairs (p_idx, q_idx)
            c_r = c_rot.unsqueeze(-1)
            s_r = s_rot.unsqueeze(-1)
            ap_r = a_mat[..., p_idx, :]
            aq_r = a_mat[..., q_idx, :]
            a_mat[..., p_idx, :] = c_r * ap_r - s_r * aq_r
            a_mat[..., q_idx, :] = s_r * ap_r + c_r * aq_r
            # Right update: A_new = B J on disjoint col pairs (p_idx, q_idx)
            c_c = c_rot.unsqueeze(-2)
            s_c = s_rot.unsqueeze(-2)
            bp_c = a_mat[..., :, p_idx]
            bq_c = a_mat[..., :, q_idx]
            a_mat[..., :, p_idx] = c_c * bp_c - s_c * bq_c
            a_mat[..., :, q_idx] = s_c * bp_c + c_c * bq_c
            # Eigenvector accumulation: V = V J
            vp_c = v_mat[..., :, p_idx]
            vq_c = v_mat[..., :, q_idx]
            v_mat[..., :, p_idx] = c_c * vp_c - s_c * vq_c
            v_mat[..., :, q_idx] = s_c * vp_c + c_c * vq_c
    evals = a_mat.diagonal(dim1=-2, dim2=-1)
    order_idx = torch.argsort(evals, dim=-1, descending=True)
    evals_s = evals.gather(-1, order_idx)
    v_sorted = v_mat.gather(-1, order_idx.unsqueeze(-2).expand_as(v_mat))
    return evals_s, v_sorted


def _v73_thin_qr_secant_proj(dk: torch.Tensor, dv: torch.Tensor, page_val: torch.Tensor, rank_r: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync pure-device thin-QR + FP64 Jacobi SVD left projection `u_proj [B, H_kv, N_p, d_h, r_eff]` & `nz_ok` (B8!)."""
    bsz, h_kv, n_p, page_sz, d_h = dk.shape
    work_dt = torch.float64 if dk.dtype == torch.float64 else torch.float32
    r_eff = min(int(rank_r), int(page_sz), int(d_h))
    if n_p == 0 or r_eff <= 0 or page_sz == 0 or d_h == 0:
        return (
            torch.empty((bsz, h_kv, n_p, d_h, max(0, r_eff)), device=dk.device, dtype=work_dt),
            torch.zeros((bsz, h_kv, n_p), device=dk.device, dtype=torch.bool),
        )
    with torch.no_grad(), torch.amp.autocast(device_type=dk.device.type, enabled=False):
        dk_d = dk.detach().to(dtype=work_dt)
        dv_d = dv.detach().to(dtype=work_dt)
        s_dv = dv_d.abs().amax(dim=(-2, -1))
        s_dk = dk_d.abs().amax(dim=(-2, -1))
        nz_ok = (
            (page_val.unsqueeze(1) > 0)
            & torch.isfinite(s_dv) & torch.isfinite(s_dk)
            & (s_dv > 0.0) & (s_dk > 0.0)
        )
        s_dv_s = torch.where(nz_ok, s_dv, torch.ones_like(s_dv))
        s_dk_s = torch.where(nz_ok, s_dk, torch.ones_like(s_dk))
        dv_u = torch.where(nz_ok[..., None, None], dv_d / s_dv_s[..., None, None], torch.zeros_like(dv_d))
        dk_u = torch.where(nz_ok[..., None, None], dk_d / s_dk_s[..., None, None], torch.zeros_like(dk_d))
        # B8: Run MGS QR + symmetric Jacobi in FP64 (P<=16 is tiny!) so small independent components
        # (e.g. 1/262144 orthogonal signal carrying the covariance) are preserved with 0 sync/linalg ops!
        dv_64 = dv_u.double()
        dk_64 = dk_u.double()
        if page_sz <= d_h:
            q_v64, r_v64 = _v73_batched_mgs_qr_nosync(dv_64.transpose(-1, -2))
            g_k = torch.matmul(dk_64, dk_64.transpose(-1, -2))
            sym_s = torch.matmul(torch.matmul(r_v64, g_k), r_v64.transpose(-1, -2))
            sym_s = 0.5 * (sym_s + sym_s.transpose(-1, -2))
            s_fin = nz_ok & torch.isfinite(sym_s).all(dim=(-2, -1))
            sym_s = torch.where(s_fin[..., None, None], sym_s, torch.zeros_like(sym_s))
            _, w_eig = _v73_batched_sym_jacobi_eigh_nosync(sym_s, n_sweeps=10)
            u_proj = torch.matmul(q_v64, w_eig[..., :, :r_eff]).to(dtype=work_dt).detach()
        else:
            cov_u = torch.matmul(dv_64.transpose(-1, -2), dk_64)
            sym_s = torch.matmul(cov_u, cov_u.transpose(-1, -2))
            sym_s = 0.5 * (sym_s + sym_s.transpose(-1, -2))
            s_fin = nz_ok & torch.isfinite(sym_s).all(dim=(-2, -1))
            sym_s = torch.where(s_fin[..., None, None], sym_s, torch.zeros_like(sym_s))
            _, w_eig = _v73_batched_sym_jacobi_eigh_nosync(sym_s, n_sweeps=10)
            u_proj = w_eig[..., :, :r_eff].to(dtype=work_dt).detach()
        u_proj = torch.where(s_fin[..., None, None], u_proj, torch.zeros_like(u_proj))
    return u_proj.contiguous(), s_fin


def _v73_per_doc_v_scale(
    v: torch.Tensor,
    seg_ids: torch.Tensor | None,
    *,
    scale_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly per-document power-of-2 `v_sc` (`[B, T, H_kv, 1]`) applied ONLY when `v_max_doc > 1e15` (B9!).

    Guarantees BIT-EXACT zero cross-document leakage and 0-ULP mantissa preservation (pure exponent shift)
    with ZERO `.item()` / host syncs.
    """
    bsz, seqlen, h_kv, _ = v.shape
    with torch.no_grad(), torch.amp.autocast(device_type=v.device.type, enabled=False):
        v_det = v.detach().to(dtype=scale_dtype)
        v_fin_abs = torch.where(torch.isfinite(v_det), v_det.abs(), torch.zeros_like(v_det))
        v_tok_max = v_fin_abs.amax(dim=-1)  # [B, T, H_kv]
        if seg_ids is None:
            v_doc_max = v_tok_max.amax(dim=1, keepdim=True).expand(bsz, seqlen, h_kv).unsqueeze(-1)
        else:
            seg_max = torch.zeros((bsz, seqlen, h_kv), device=v.device, dtype=scale_dtype)
            idx = seg_ids.unsqueeze(-1).expand(bsz, seqlen, h_kv)
            seg_max.scatter_reduce_(1, idx, v_tok_max, reduce="amax", include_self=True)
            v_doc_max = seg_max.gather(1, idx).unsqueeze(-1)
        need_sc = torch.isfinite(v_doc_max) & (v_doc_max > 1.0e15)
        safe_vm = torch.where(need_sc, v_doc_max, torch.ones_like(v_doc_max))
        pow2_exp = torch.ceil(torch.log2(safe_vm)).clamp(min=0.0, max=127.0)
        v_sc = torch.where(need_sc, torch.exp2(pow2_exp), torch.ones_like(v_doc_max))
    return v_sc, need_sc


class _V73PagedSecantFlashFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor | None,
        meta_bt: torch.Tensor,
        page_tok: torch.Tensor,
        page_val: torch.Tensor,
        page_size: int,
        secant_rank: int,
    ) -> torch.Tensor:
        ext = build_v70_cuda_extension(strict=False)
        assert ext is not None
        bsz, seqlen, h_q, d_h = q.shape
        q_scale = 1.0 / math.sqrt(float(d_h))
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        g_c = None if gate is None else gate.contiguous()
        n_p = int(page_tok.size(1))
        need_bwd = any(t is not None and t.requires_grad for t in (q, k, v, gate))

        kv_bar_sum: torch.Tensor | None = None
        r_k: torch.Tensor | None = None
        argmax_j: torch.Tensor | None = None
        dkv_out: torch.Tensor | None = None
        u_kv: torch.Tensor | None = None
        u_proj: torch.Tensor | None = None
        rank_mode = 0  # 0=none, 1=exact_dkv (zero SVD!), 2=thin_qr_svd

        if n_p > 0:
            need_dkv = bool(secant_rank > 0 and page_size > 1)
            kv_bar_sum, r_k, argmax_j, dkv_out = ext.v73_paged_secant_summarize_fwd_cuda(
                k_c, v_c, page_tok, page_val, need_dkv
            )
            if need_dkv:
                if secant_rank >= min(d_h, page_size - 1):
                    rank_mode = 1
                    u_kv = dkv_out
                else:
                    rank_mode = 2
                    # B7: Force FP32 outside BF16/FP16 autocast so u_kv is strictly kFloat32!
                    with torch.amp.autocast(device_type=q.device.type, enabled=False):
                        dk_p = dkv_out[..., 0, :].float()  # [B, H_kv, N_p, P, d_h]
                        dv_p = dkv_out[..., 1, :].float()
                        u_proj, _ = _v73_thin_qr_secant_proj(dk_p, dv_p, page_val, secant_rank)
                        u_proj = u_proj.float()
                        dv_up = torch.matmul(dv_p, u_proj)  # [B, H_kv, N_p, P, r_eff]
                        uk = torch.matmul(dv_up.transpose(-1, -2), dk_p)  # [B, H_kv, N_p, r_eff, d_h]
                        uv = u_proj.transpose(-1, -2)  # [B, H_kv, N_p, r_eff, d_h]
                        u_kv = torch.stack((uk, uv), dim=-2).float().contiguous()

        y_out, o_pre, ml_out = ext.v73_paged_secant_flash_fwd_cuda(
            q_c, k_c, v_c, g_c, meta_bt, kv_bar_sum, r_k, u_kv, int(page_size), float(q_scale), bool(need_bwd)
        )
        ctx.page_size = int(page_size)
        ctx.q_scale = float(q_scale)
        ctx.n_p = n_p
        ctx.rank_mode = rank_mode
        ctx.has_gate = g_c is not None
        empty_f = torch.empty(0, device=q.device, dtype=torch.float32)
        empty_i = torch.empty(0, device=q.device, dtype=torch.int32)
        ctx.save_for_backward(
            q_c, k_c, v_c,
            g_c if g_c is not None else empty_f,
            o_pre, ml_out, meta_bt, page_tok, page_val,
            kv_bar_sum if kv_bar_sum is not None else empty_f,
            r_k if r_k is not None else empty_f,
            argmax_j if argmax_j is not None else empty_i,
            dkv_out if dkv_out is not None else empty_f,
            u_kv if u_kv is not None else empty_f,
            u_proj if u_proj is not None else empty_f,
        )
        return y_out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        (dy,) = grad_outputs
        if dy is None:
            return (None,) * 9
        (
            q_c, k_c, v_c, g_s, o_pre, ml_out, meta_bt, page_tok, page_val,
            kvbs_s, rk_s, argmax_s, dkv_s, ukv_s, uproj_s,
        ) = ctx.saved_tensors
        need_dq, need_dk, need_dv = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1]), bool(ctx.needs_input_grad[2])
        need_dg = bool(ctx.has_gate and ctx.needs_input_grad[3])
        need_kv = need_dk or need_dv
        ext = build_v70_cuda_extension(strict=False)
        assert ext is not None

        dq, dk, dv, dgate, dkvbs, drk, dukv = ext.v73_paged_secant_flash_bwd_cuda(
            dy.contiguous(), q_c, k_c, v_c,
            g_s if ctx.has_gate else None,
            o_pre, ml_out, meta_bt,
            kvbs_s if ctx.n_p > 0 else None,
            rk_s if ctx.n_p > 0 else None,
            ukv_s if ctx.rank_mode > 0 else None,
            int(ctx.page_size), float(ctx.q_scale), bool(need_kv and ctx.rank_mode > 0),
        )
        if ctx.n_p > 0 and need_kv:
            d_dkv_arg: torch.Tensor | None = None
            if ctx.rank_mode == 1:
                d_dkv_arg = dukv
            elif ctx.rank_mode == 2:
                # B7: Force FP32 pullback outside BF16/FP16 autocast so d_dkv_arg is strictly kFloat32!
                with torch.amp.autocast(device_type=q_c.device.type, enabled=False):
                    d_uk = dukv[..., 0, :].float()     # [B, H_kv, N_p, r_eff, d_h]
                    dk_p = dkv_s[..., 0, :].float()    # [B, H_kv, N_p, P, d_h]
                    dv_p = dkv_s[..., 1, :].float()
                    up_f = uproj_s.float()
                    dv_up = torch.matmul(dv_p, up_f)                  # [B, H_kv, N_p, P, r_eff]
                    d_dk_p = torch.matmul(dv_up, d_uk)                # [B, H_kv, N_p, P, d_h]
                    d_m = torch.matmul(dk_p, d_uk.transpose(-1, -2))  # [B, H_kv, N_p, P, r_eff]
                    d_dv_p = torch.matmul(d_m, up_f.transpose(-1, -2))
                    d_dkv_arg = torch.stack((d_dk_p, d_dv_p), dim=-2).float().contiguous()

            ext.v73_paged_secant_summarize_bwd_cuda(
                k_c, page_tok, page_val, kvbs_s, rk_s, argmax_s, dkvbs, drk, d_dkv_arg, dk, dv
            )

        return (
            dq.to(dtype=q_c.dtype) if need_dq else None,
            dk.to(dtype=k_c.dtype) if need_dk else None,
            dv.to(dtype=v_c.dtype) if need_dv else None,
            (dgate.to(dtype=g_s.dtype) if need_dg else None),
            None, None, None, None, None,
        )


def _v73_paged_secant_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    window_size: int,
    page_size: int,
    secant_rank: int,
    gate: torch.Tensor | None,
    doc_ids: torch.Tensor | None,
) -> torch.Tensor:
    """Exact differentiable PyTorch reference matching `PositiveNullAnchorPagedAttentionV70._compute_paged_secant_fast_fp32`."""
    bsz, seqlen, h_q, d_h = q.shape
    h_kv = int(k.size(2))
    rep = h_q // h_kv
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    dev = q.device
    q_scale = 1.0 / math.sqrt(float(d_h))

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        seg_ids = _v73_doc_seg_ids(doc_ids, bsz, seqlen, dev)
        v_sc_kv, need_sc_kv = _v73_per_doc_v_scale(v, seg_ids, scale_dtype=work_dt)
        v_sc_q = (v_sc_kv.repeat_interleave(rep, dim=2) if rep > 1 else v_sc_kv).permute(0, 2, 1, 3)  # [B, H_q, T, 1]
        need_sc_q = (need_sc_kv.repeat_interleave(rep, dim=2) if rep > 1 else need_sc_kv).permute(0, 2, 1, 3)
        qw = q.permute(0, 2, 1, 3).to(dtype=work_dt)
        kw = (k.repeat_interleave(rep, dim=2) if rep > 1 else k).permute(0, 2, 1, 3).to(dtype=work_dt)
        vw_raw = (v.repeat_interleave(rep, dim=2) if rep > 1 else v).permute(0, 2, 1, 3).to(dtype=work_dt)
        vw = torch.where(need_sc_q, vw_raw / v_sc_q, vw_raw)

        mb70 = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
        qt_sc = qw * q_scale
        q_norm = mb70._scaled_l2_norm(qt_sc, dim=-1)

        meta_bt, page_tok, page_val, n_p = _v73_paged_secant_partition_meta(bsz, seqlen, window_size, page_size, doc_ids, dev)
        rem_end = meta_bt[..., 0]
        p_start = meta_bt[..., 1]
        p_end = meta_bt[..., 2]

        j_idx = torch.arange(seqlen, device=dev, dtype=torch.int64)
        t_idx = torch.arange(seqlen, device=dev, dtype=torch.int64)
        vis_m = ((j_idx.view(1, 1, seqlen) >= rem_end.unsqueeze(-1)) & (j_idx.view(1, 1, seqlen) <= t_idx.view(1, seqlen, 1))).unsqueeze(1)
        s_loc = torch.matmul(qt_sc, kw.transpose(-1, -2))
        m_vis = torch.where(vis_m, s_loc.detach(), torch.full_like(s_loc, float("-inf"))).amax(dim=-1)

        # New-1: Isolate nonfinite v/k strictly to queries whose causal/document mask actually includes them
        # (prevents IEEE 0.0 * NaN = NaN leakage across future tokens or different documents in matmul!)
        def _masked_mm_nan_safe(w_mat: torch.Tensor, mask_b: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
            vals_fin = torch.where(torch.isfinite(vals), vals, torch.zeros_like(vals))
            out = torch.matmul(w_mat, vals_fin)
            mf = mask_b.to(dtype=work_dt)
            has_nan = torch.matmul(mf, torch.isnan(vals).to(dtype=work_dt)) > 0.0
            has_pinf = torch.matmul(mf, (vals == float("inf")).to(dtype=work_dt)) > 0.0
            has_ninf = torch.matmul(mf, (vals == float("-inf")).to(dtype=work_dt)) > 0.0
            bad_nan = has_nan | (has_pinf & has_ninf)
            out = torch.where(bad_nan, torch.full_like(out, float("nan")), out)
            out = torch.where((~bad_nan) & has_pinf, torch.full_like(out, float("inf")), out)
            out = torch.where((~bad_nan) & (~has_pinf) & has_ninf, torch.full_like(out, float("-inf")), out)
            return out

        if n_p == 0:
            w_loc = torch.where(vis_m, torch.exp((s_loc - m_vis.unsqueeze(-1)).masked_fill(~vis_m, 0.0)), torch.zeros_like(s_loc))
            o_unsc = _masked_mm_nan_safe(w_loc, vis_m, vw) / w_loc.sum(dim=-1, keepdim=True)
            o_pre = torch.where(need_sc_q, o_unsc * v_sc_q, o_unsc)
        else:
            p_idx = torch.arange(n_p, device=dev, dtype=torch.int64).view(1, 1, n_p)
            rem_mask = ((p_idx >= p_start.unsqueeze(-1)) & (p_idx < p_end.unsqueeze(-1))).unsqueeze(1)  # [B, 1, T, N_p]
            idx_g = page_tok.reshape(bsz, 1, n_p * page_size, 1).expand(bsz, h_q, n_p * page_size, d_h)
            kp = kw.gather(2, idx_g).reshape(bsz, h_q, n_p, page_size, d_h)
            vp = vw.gather(2, idx_g).reshape(bsz, h_q, n_p, page_size, d_h)
            k_bar = kp.mean(dim=-2)
            v_sum = vp.sum(dim=-2)
            dk = kp - k_bar.unsqueeze(-2)
            dv = vp - vp.mean(dim=-2, keepdim=True)
            r_k = mb70._scaled_l2_norm(dk, dim=-1).amax(dim=-1)

            s_bar = torch.matmul(qt_sc, k_bar.transpose(-1, -2))
            delta = q_norm.unsqueeze(-1) * r_k.unsqueeze(-2)
            hi_rem = torch.where(rem_mask, (s_bar + delta).detach(), torch.full_like(s_bar, float("-inf"))).amax(dim=-1)
            m_shift = torch.maximum(m_vis, hi_rem).detach()

            w_loc = torch.where(vis_m, torch.exp((s_loc - m_shift.unsqueeze(-1)).masked_fill(~vis_m, 0.0)), torch.zeros_like(s_loc))
            z_vis = w_loc.sum(dim=-1)
            num_vis = _masked_mm_nan_safe(w_loc, vis_m, vw)

            s_bar_s = torch.where(rem_mask, s_bar, torch.zeros_like(s_bar))
            delta_s = torch.where(rem_mask, delta, torch.zeros_like(delta))
            e_hi = torch.where(rem_mask, torch.exp((s_bar_s - m_shift.unsqueeze(-1)) + delta_s), torch.zeros_like(s_bar))
            u_c = e_hi * 0.5 * (1.0 + torch.exp(-2.0 * delta_s))
            two_d = 2.0 * delta_s
            safe_2d = torch.where(two_d > 0.1, two_d, torch.ones_like(two_d))
            slope = torch.where(
                two_d > 0.1,
                -torch.expm1(-safe_2d) / safe_2d,
                1.0 - delta_s + (delta_s * delta_s) * ((2.0 / 3.0) - delta_s * ((1.0 / 3.0) - delta_s * ((2.0 / 15.0) - delta_s * (2.0 / 45.0)))),
            )
            b_c = e_hi * slope
            z_rem = float(page_size) * u_c.sum(dim=-1)
            num_rem = _masked_mm_nan_safe(u_c, rem_mask, v_sum)

            if page_size > 1 and secant_rank > 0:
                bh = bsz * h_q
                qf = qt_sc.reshape(bh, seqlen, d_h)
                dk_fin = torch.where(torch.isfinite(dk), dk, torch.zeros_like(dk))
                dv_fin = torch.where(torch.isfinite(dv), dv, torch.zeros_like(dv))
                pg_bad_cov = ((~torch.isfinite(dk)).any(dim=(-2, -1)) | (~torch.isfinite(dv)).any(dim=(-2, -1))).to(dtype=work_dt)  # [B, H_q, N_p]
                rem_cov_bad = (torch.matmul(rem_mask.to(dtype=work_dt), pg_bad_cov.unsqueeze(-1)) > 0.0)  # [B, H_q, T, 1]
                if secant_rank >= min(d_h, page_size - 1):
                    q_dk = torch.bmm(qf, dk_fin.reshape(bh, n_p * page_size, d_h).transpose(-1, -2)).reshape(bsz, h_q, seqlen, n_p, page_size)
                    w_cov = torch.where(rem_mask.unsqueeze(-1), b_c.unsqueeze(-1) * q_dk, torch.zeros_like(q_dk))
                    cov = torch.bmm(w_cov.reshape(bh, seqlen, n_p * page_size), dv_fin.reshape(bh, n_p * page_size, d_h)).reshape(bsz, h_q, seqlen, d_h)
                else:
                    u_proj, _ = _v73_thin_qr_secant_proj(dk_fin, dv_fin, page_val, secant_rank)
                    dv_up = torch.matmul(dv_fin, u_proj)
                    uk = torch.matmul(dv_up.transpose(-1, -2), dk_fin)  # [B, H, N_p, r_eff, d_h]
                    r_eff = int(uk.size(-2))
                    q_uk = torch.bmm(qf, uk.reshape(bh, n_p * r_eff, d_h).transpose(-1, -2)).reshape(bsz, h_q, seqlen, n_p, r_eff)
                    w_cov = torch.where(rem_mask.unsqueeze(-1), b_c.unsqueeze(-1) * q_uk, torch.zeros_like(q_uk))
                    cov = torch.bmm(
                        w_cov.reshape(bh, seqlen, n_p * r_eff),
                        u_proj.transpose(-1, -2).reshape(bh, n_p * r_eff, d_h),
                    ).reshape(bsz, h_q, seqlen, d_h)
                cov = torch.where(rem_cov_bad, torch.full_like(cov, float("nan")), cov)
                num_rem = num_rem + cov

            o_unsc = (num_vis + num_rem) / (z_vis + z_rem).unsqueeze(-1)
            o_pre = torch.where(need_sc_q, o_unsc * v_sc_q, o_unsc)

        out_bh = o_pre.permute(0, 2, 1, 3)
        if gate is not None:
            out_bh = out_bh * torch.sigmoid(gate.to(dtype=work_dt))
    return out_bh.to(dtype=orig_dt)


def v73_paged_secant_flash_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    window_size: int,
    page_size: int,
    secant_rank: int = 0,
    gate: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Flash-style register-resident `paged_secant` attention (`W=4/16, P=4/16, r=0..7`, `tol=None` fast path).

    Never materializes `[B, H, T, W]` or `[B, H, T, N_p]` score matrices in HBM; supports native GQA,
    multi-document `doc_ids`, zero-SVD exact factors when `r >= min(d_h, P-1)`, thin-QR SVD when truncated,
    and optional fused sigmoid output gate (`<= 64` regs, `0/0/0` spills).
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected 4D [B, T, H, d_h] q, k, v")
    bsz, seqlen, h_q, d_h = q.shape
    h_kv = int(k.size(2))
    if tuple(k.shape) != (bsz, seqlen, h_kv, d_h) or tuple(v.shape) != (bsz, seqlen, h_kv, d_h):
        raise ValueError(f"k/v shape mismatch: k={tuple(k.shape)}, v={tuple(v.shape)}, q={tuple(q.shape)}")
    if h_kv <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"h_q={h_q} must be divisible by h_kv={h_kv}")
    if window_size <= 0 or page_size <= 0 or secant_rank < 0:
        raise ValueError(f"Invalid window_size={window_size}, page_size={page_size}, secant_rank={secant_rank}")
    if gate is not None and (tuple(gate.shape) != tuple(q.shape) or gate.device != q.device):
        raise ValueError("gate shape/device mismatch")
    if bsz == 0 or seqlen == 0:
        return torch.empty_like(q)

    ext = build_v70_cuda_extension(strict=False) if q.is_cuda else None
    use_cuda = (
        _v73_can_use_cuda(ext, q, k, v, gate)
        and q.dtype == k.dtype == v.dtype
        and (gate is None or gate.dtype == q.dtype)
        and d_h <= 256
        and page_size <= 64
        and (bsz * h_q) <= 65535
    )
    if use_cuda:
        seg_ids = _v73_doc_seg_ids(doc_ids, bsz, seqlen, q.device)
        meta_bt, page_tok, page_val, _ = _v73_paged_secant_partition_meta(bsz, seqlen, window_size, page_size, doc_ids, q.device)
        # B9: Strictly per-document power-of-2 v_sc applied ONLY when v_max_doc > 1e15 ->
        # bit-exact 0 cross-doc leakage, 0-ULP mantissa preservation, 0 host syncs!
        if v.dtype == torch.float16:
            return _V73PagedSecantFlashFn.apply(  # type: ignore[return-value]
                q, k, v, gate, meta_bt, page_tok, page_val, int(page_size), int(secant_rank)
            )
        v_sc, need_sc = _v73_per_doc_v_scale(v, seg_ids, scale_dtype=torch.float32)  # [B, T, H_kv, 1]
        v_in = torch.where(need_sc, (v.float() / v_sc).to(dtype=v.dtype), v)
        y_scaled = _V73PagedSecantFlashFn.apply(  # type: ignore[misc]
            q, k, v_in, gate, meta_bt, page_tok, page_val, int(page_size), int(secant_rank)
        )
        rep = h_q // h_kv
        v_sc_q = v_sc.repeat_interleave(rep, dim=2) if rep > 1 else v_sc
        need_sc_q = need_sc.repeat_interleave(rep, dim=2) if rep > 1 else need_sc
        return torch.where(need_sc_q, (y_scaled.float() * v_sc_q).to(dtype=q.dtype), y_scaled)

    return _v73_paged_secant_reference(
        q, k, v, window_size=window_size, page_size=page_size, secant_rank=secant_rank, gate=gate, doc_ids=doc_ids
    )


# ---- Pillar 4: Fused Register-Resident Multi-Tensor O6 Pre-NS & Post-NS ----

def v73_o6_pre_ns_fused_cuda(
    grad_mat: torch.Tensor,
    mom_fp32: torch.Tensor,
    *,
    beta: float,
    nesterov: bool = True,
    eps: float = 1.0e-12,
    out_dtype: torch.dtype = torch.bfloat16,
    commit_mom: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused multi-tensor O6 Pre-NS kernel: momentum update + exact power-of-2 FP64 `lassq` + inward-normalized `X0`.

    Args:
        grad_mat: `[N_blk, ...]` gradient tensor (flattened to `[N_blk, D]` internally).
        mom_fp32: `[N_blk, ...]` FP32 momentum buffer (updated in-place ONLY on finite blocks iff `commit_mom=True`, B11!).
    Returns:
        `(x0_out, g_eff_f32, frob_eff_f64, frob_g_f64, safe_sg_f64, frob_sg_f64, nnz_g_i64, fin_flag_i32)`
    """
    if grad_mat.ndim < 2 or grad_mat.shape != mom_fp32.shape:
        raise ValueError(f"Expected matching shapes with ndim>=2, got {tuple(grad_mat.shape)} vs {tuple(mom_fp32.shape)}")
    if mom_fp32.dtype != torch.float32:
        raise ValueError(f"mom_fp32 must be float32, got {mom_fp32.dtype}")
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"out_dtype must be float32 or bfloat16, got {out_dtype}")
    orig_shape = grad_mat.shape
    n_blk = int(orig_shape[0])
    d_elem = int(grad_mat.numel() // max(1, n_blk))
    dev = grad_mat.device
    if n_blk == 0 or d_elem == 0:
        return (
            torch.empty(orig_shape, device=dev, dtype=out_dtype),
            torch.empty(orig_shape, device=dev, dtype=torch.float32),
            torch.zeros((n_blk,), device=dev, dtype=torch.float64),
            torch.zeros((n_blk,), device=dev, dtype=torch.float64),
            torch.ones((n_blk,), device=dev, dtype=torch.float64),
            torch.zeros((n_blk,), device=dev, dtype=torch.float64),
            torch.zeros((n_blk,), device=dev, dtype=torch.int64),
            torch.ones((n_blk,), device=dev, dtype=torch.int32),
        )

    ext = build_v70_cuda_extension(strict=False) if grad_mat.is_cuda else None
    if _v73_can_use_cuda(ext, grad_mat, mom_fp32) and n_blk <= 65535 and mom_fp32.is_contiguous():
        g2 = grad_mat.contiguous().view(n_blk, d_elem)
        m2 = mom_fp32.view(n_blk, d_elem)
        out_dc = 2 if out_dtype == torch.bfloat16 else 0
        x0, ge, stats, nnz_g, fin_flag = ext.v73_o6_pre_ns_fused_cuda(
            g2, m2, float(beta), bool(nesterov), float(eps), int(out_dc), bool(commit_mom)
        )
        return (
            x0.view(orig_shape), ge.view(orig_shape),
            stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3],
            nnz_g, fin_flag,
        )

    # Exact reference fallback (overflow/underflow-immune scaling across 1e-45..3.4e38, 0 `.item()` calls!)
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        g_f = grad_mat.float().reshape(n_blk, d_elem)
        m_old = mom_fp32.reshape(n_blk, d_elem)
        beta_f = struct.unpack("f", struct.pack("f", float(beta)))[0]
        omb_f = struct.unpack("f", struct.pack("f", 1.0 - float(beta)))[0]
        m_new = beta_f * m_old + omb_f * g_f
        ge_f = (beta_f * m_new + omb_f * g_f) if nesterov else m_new
        fin_m = (
            torch.isfinite(g_f).all(dim=1)
            & torch.isfinite(m_old).all(dim=1)
            & torch.isfinite(m_new).all(dim=1)
            & torch.isfinite(ge_f).all(dim=1)
        )
        fin_flag = fin_m.to(dtype=torch.int32)
        nnz_g = ((g_f.contiguous().view(torch.int32) & 0x7FFFFFFF) != 0).sum(dim=1).to(dtype=torch.int64)

        def _safe_frob_f64(mat_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            clean = torch.where(torch.isfinite(mat_f32), mat_f32, torch.zeros_like(mat_f32))
            amax = clean.abs().amax(dim=1)
            nz = amax > 0.0
            safe_s = torch.where(nz, amax.double(), torch.ones((n_blk,), device=dev, dtype=torch.float64))
            scaled = clean.double() / safe_s.unsqueeze(1)
            frob_s = torch.where(nz, torch.sqrt((scaled * scaled).sum(dim=1)), torch.zeros_like(safe_s))
            return safe_s * frob_s, safe_s, frob_s

        frob_eff, _, _ = _safe_frob_f64(ge_f)
        frob_g, safe_sg, frob_sg = _safe_frob_f64(g_f)
        active = fin_m & (frob_eff > 0.0) & ((float(eps) == 0.0) | (frob_eff > float(eps)))
        # B12: Strict inward BF16 rounding margin (1 + 2^-7 > 1 + 2^-8) guarantees ||X0_bf16||_F <= 1.0!
        margin = 1.0 + 16.0 * 5.9604644775390625e-8 + float(d_elem + 16) * 1.1102230246251565e-16
        if out_dtype == torch.bfloat16:
            margin *= 1.0 + 0.0078125
        denom = frob_eff * margin
        inv_n_d = torch.where(
            active & (denom > 0.0) & torch.isfinite(denom),
            1.0 / denom.clamp_min(1.0e-300),
            torch.zeros_like(denom),
        )
        x0 = torch.where(
            (inv_n_d > 0.0).unsqueeze(1),
            (ge_f.double() * inv_n_d.unsqueeze(1)).float(),
            torch.zeros_like(ge_f),
        ).to(dtype=out_dtype)
        # B11: Never mutate mom_fp32 on nonfinite blocks!
        if commit_mom:
            mom_upd = torch.where(fin_m.unsqueeze(1), m_new, m_old)
            mom_fp32.copy_(mom_upd.view(orig_shape))
    return x0.view(orig_shape), ge_f.view(orig_shape), frob_eff, frob_g, safe_sg, frob_sg, nnz_g, fin_flag


def v73_o6_post_ns_higham_ip_cuda(
    y_out: torch.Tensor,
    g_raw: torch.Tensor,
    safe_sg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused blocked-64 FP32->FP64 Higham alignment inner product, abs-product sum, `||Y||_F^2`, and finiteness flag.

    Matches `pilot_qwen35_0p8b_v70._fp32_ip_and_abs_f64` with ZERO FP64 full-matrix HBM copies!
    """
    if y_out.ndim < 2 or y_out.shape != g_raw.shape:
        raise ValueError(f"y_out/g_raw shape mismatch: {tuple(y_out.shape)} vs {tuple(g_raw.shape)}")
    n_blk = int(y_out.size(0))
    d_elem = int(y_out.numel() // max(1, n_blk))
    if safe_sg.ndim != 1 or int(safe_sg.size(0)) != n_blk:
        raise ValueError(f"safe_sg must have shape ({n_blk},), got {tuple(safe_sg.shape)}")
    dev = y_out.device
    if n_blk == 0 or d_elem == 0:
        sg_d = safe_sg.to(device=dev, dtype=torch.float64)
        sg_ok = torch.isfinite(sg_d) & (sg_d > 0.0)
        return (
            torch.zeros((n_blk,), device=dev, dtype=torch.float64),
            torch.zeros((n_blk,), device=dev, dtype=torch.float64),
            torch.zeros((n_blk,), device=dev, dtype=torch.float64),
            sg_ok.to(dtype=torch.int32),
        )

    ext = build_v70_cuda_extension(strict=False) if y_out.is_cuda else None
    if _v73_can_use_cuda(ext, y_out, g_raw) and safe_sg.is_cuda and n_blk <= 65535:
        stats_in = torch.zeros((n_blk, 4), device=dev, dtype=torch.float64)
        stats_in[:, 2] = safe_sg.to(dtype=torch.float64)
        ip_stats, fin_y = ext.v73_o6_post_ns_higham_ip_cuda(
            y_out.contiguous().view(n_blk, d_elem),
            g_raw.contiguous().view(n_blk, d_elem),
            stats_in,
        )
        return ip_stats[:, 0], ip_stats[:, 1], ip_stats[:, 2], fin_y

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        yf = y_out.float().reshape(n_blk, d_elem)
        sg_d = safe_sg.to(device=dev, dtype=torch.float64)
        sg_ok = torch.isfinite(sg_d) & (sg_d > 0.0)
        inv_sg_d = torch.where(sg_ok, 1.0 / torch.where(sg_ok, sg_d, torch.ones_like(sg_d)), torch.zeros_like(sg_d)).unsqueeze(1)
        g0 = g_raw.float().reshape(n_blk, d_elem)
        gf = (g0.double() * inv_sg_d).float()
        fin_y = (sg_ok & torch.isfinite(yf).all(dim=1) & torch.isfinite(g0).all(dim=1) & torch.isfinite(gf).all(dim=1)).to(dtype=torch.int32)
        prod = gf * yf
        ysq = yf * yf
        pad = (-d_elem) % 64
        if pad > 0:
            prod = F.pad(prod, (0, pad))
            ysq = F.pad(ysq, (0, pad))
        p_b = prod.view(n_blk, -1, 64)
        y_b = ysq.view(n_blk, -1, 64)
        ip_f64 = p_b.sum(dim=-1).double().sum(dim=-1)
        abs_f64 = p_b.abs().sum(dim=-1).double().sum(dim=-1)
        ysq_f64 = y_b.sum(dim=-1).double().sum(dim=-1)
    return ip_f64, abs_f64, ysq_f64, fin_y


def v73_o6_post_ns_guard_update_fused_cuda(
    w_fp32: torch.Tensor,
    u_final: torch.Tensor,
    eff_step: torch.Tensor,
    wd_mul: torch.Tensor,
    *,
    w_bf16_shadow: torch.Tensor | None = None,
    box_bounds: tuple[float, float] | None = None,
    commit: bool = True,
) -> torch.Tensor:
    """Fused Post-NS certified weight update `w = clip(w * wd_mul - eff_step * u, box)` + transactional BF16 shadow sync (B11!)."""
    if w_fp32.ndim < 2 or w_fp32.shape != u_final.shape:
        raise ValueError(f"w_fp32/u_final shape mismatch: {tuple(w_fp32.shape)} vs {tuple(u_final.shape)}")
    if w_fp32.dtype != torch.float32:
        raise ValueError(f"w_fp32 must be float32, got {w_fp32.dtype}")
    if w_bf16_shadow is not None and (w_bf16_shadow.shape != w_fp32.shape or w_bf16_shadow.dtype != torch.bfloat16):
        raise ValueError("w_bf16_shadow must be bfloat16 matching w_fp32 shape")
    n_blk = int(w_fp32.size(0))
    d_elem = int(w_fp32.numel() // max(1, n_blk))
    if tuple(eff_step.shape) != (n_blk,) or tuple(wd_mul.shape) != (n_blk,):
        raise ValueError(f"eff_step and wd_mul must have shape ({n_blk},)")
    has_box = box_bounds is not None
    box_lo = float(box_bounds[0]) if box_bounds is not None else 0.0
    box_hi = float(box_bounds[1]) if box_bounds is not None else 0.0
    if has_box and not (math.isfinite(box_lo) and math.isfinite(box_hi) and box_lo <= box_hi):
        raise ValueError(f"Invalid box_bounds={box_bounds}")
    dev = w_fp32.device
    if n_blk == 0:
        return torch.empty((0,), device=dev, dtype=torch.int32)
    if d_elem == 0:
        return (
            torch.isfinite(eff_step.to(device=dev, dtype=torch.float32))
            & torch.isfinite(wd_mul.to(device=dev, dtype=torch.float32))
        ).to(dtype=torch.int32)

    ext = build_v70_cuda_extension(strict=False) if w_fp32.is_cuda else None
    if (
        _v73_can_use_cuda(ext, w_fp32, u_final, w_bf16_shadow)
        and w_fp32.is_contiguous()
        and (w_bf16_shadow is None or w_bf16_shadow.is_contiguous())
        and n_blk <= 65535
    ):
        step_wd = torch.stack((eff_step.to(device=dev, dtype=torch.float32), wd_mul.to(device=dev, dtype=torch.float32)), dim=-1).contiguous()
        sh2 = None if w_bf16_shadow is None else w_bf16_shadow.view(n_blk, d_elem)
        return ext.v73_o6_post_ns_guard_update_fused_cuda(
            w_fp32.view(n_blk, d_elem), sh2, u_final.contiguous().view(n_blk, d_elem),
            step_wd, bool(has_box), box_lo, box_hi, bool(commit),
        )

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        w2 = w_fp32.reshape(n_blk, d_elem)
        u2 = u_final.float().reshape(n_blk, d_elem)
        st = eff_step.to(device=dev, dtype=torch.float32).unsqueeze(1)
        wd = wd_mul.to(device=dev, dtype=torch.float32).unsqueeze(1)
        nw_raw = w2 * wd - st * u2
        if has_box:
            nw = torch.where(torch.isfinite(nw_raw), nw_raw.clamp(min=box_lo, max=box_hi), nw_raw)
        else:
            nw = nw_raw
        # B11: Fail closed on BOTH pre-clamp FP32 overflow AND BF16 shadow overflow (e.g. 3.4e38 -> BF16 Inf)!
        fin_row = (
            torch.isfinite(st).squeeze(1)
            & torch.isfinite(wd).squeeze(1)
            & torch.isfinite(nw_raw).all(dim=1)
            & torch.isfinite(nw).all(dim=1)
        )
        nw_bf16: torch.Tensor | None = None
        if w_bf16_shadow is not None:
            nw_bf16 = nw.to(dtype=torch.bfloat16)
            fin_row = fin_row & torch.isfinite(nw_bf16).all(dim=1)
        fin_out = fin_row.to(dtype=torch.int32)
        if commit:
            w_upd = torch.where(fin_row.unsqueeze(1), nw, w2)
            w_fp32.copy_(w_upd.view_as(w_fp32))
            if w_bf16_shadow is not None and nw_bf16 is not None:
                sh2 = w_bf16_shadow.reshape(n_blk, d_elem)
                sh_upd = torch.where(fin_row.unsqueeze(1), nw_bf16, sh2)
                w_bf16_shadow.copy_(sh_upd.view_as(w_bf16_shadow))
    return fin_out


def _v73_o6_guarded_direction_core(
    g_mat: torch.Tensor,
    g_eff: torch.Tensor,
    *,
    ns_steps: int,
    ns_order: str,
    eps: float,
    frob_floor: float | torch.Tensor,
    guard_gamma: float | torch.Tensor,
    step_scale: float | torch.Tensor = 1.0,
    on_cadence: bool | torch.Tensor = True,
    use_bf16_ns: bool = False,
    has_guard: bool | None = None,
    has_frob_floor: bool | None = None,
    step_scale_positive: bool | None = None,
    pre_ns_outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    bf16_block_counter: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]:
    """Pillar 4 fused Guarded O6 direction kernel chaining `v73_o6_pre_ns_fused_cuda` + BF16/FP32 NS +
    Higham inward spectral cert + `v73_o6_post_ns_higham_ip_cuda` (B13!).

    Returns `(delta_eff, u_eff, eff_step_final, n_checks, n_restarts_i64, guard_ok_bool)`.
    """
    opt67 = _import_sibling("optim_chord_v67", V67_DIR, "benchmarks.v6_7_colab")
    pilot70 = _import_sibling("pilot_qwen35_0p8b_v70", V70_DIR, "benchmarks.v7_0_transport")
    n_blk = int(g_mat.size(0))
    m_dim = int(g_mat.size(-2))
    n_dim = int(g_mat.size(-1))
    d_elem = m_dim * n_dim
    s_min = min(m_dim, n_dim)
    dev = g_mat.device
    f32_max = float(torch.finfo(torch.float32).max)
    zero_i64 = torch.zeros((), device=dev, dtype=torch.int64)
    if n_blk == 0 or m_dim == 0 or n_dim == 0:
        z = g_mat.new_zeros((n_blk, m_dim, n_dim), dtype=torch.float32)
        return z, z, g_mat.new_zeros((n_blk,), dtype=torch.float32), 0, zero_i64, torch.ones((), device=dev, dtype=torch.bool)

    with opt67._autocast_disabled(dev):
        allow_early_exit = not opt67._in_special_dispatch_mode()
        use_bf16_now = bool(use_bf16_ns and pilot70._device_supports_bf16_ns(dev))
        on_cad_is_tensor = isinstance(on_cadence, torch.Tensor)
        s_is_tensor = isinstance(step_scale, torch.Tensor)
        s_d: float | torch.Tensor = step_scale.to(device=dev, dtype=torch.float64) if s_is_tensor else float(step_scale)
        s_pos = bool(step_scale_positive) if step_scale_positive is not None else (
            bool((s_d > 0.0).all().item()) if s_is_tensor else (float(s_d) > 0.0)
        )
        fl_is_tensor = isinstance(frob_floor, torch.Tensor)
        fl_val: float | torch.Tensor = frob_floor.to(device=dev, dtype=torch.float64) if fl_is_tensor else float(frob_floor)
        use_frob_floor = bool(has_frob_floor) if has_frob_floor is not None else (
            True if fl_is_tensor else (float(fl_val) > 0.0)
        )
        gg_is_tensor = isinstance(guard_gamma, torch.Tensor)
        gg_val: float | torch.Tensor = guard_gamma.to(device=dev, dtype=torch.float64) if gg_is_tensor else float(guard_gamma)
        use_guard = bool(has_guard) if has_guard is not None else (
            True if gg_is_tensor else (float(gg_val) > 0.0)
        )

        do_ns = (s_min > 1) and (on_cad_is_tensor or bool(on_cadence))
        x0_dt = torch.bfloat16 if (do_ns and use_bf16_now and (not on_cad_is_tensor)) else torch.float32
        if pre_ns_outputs is not None:
            x0_cand, _ge_o, frob_eff_d, frob_gd, safe_sg_d, frob_sg_d, nnz_g, fin_pre = pre_ns_outputs
        else:
            x0_cand, _ge_o, frob_eff_d, frob_gd, safe_sg_d, frob_sg_d, nnz_g, fin_pre = v73_o6_pre_ns_fused_cuda(
                g_mat, g_eff.float().contiguous(), beta=1.0, nesterov=False, eps=float(eps), out_dtype=x0_dt, commit_mom=False
            )

        all_fin_both = fin_pre == 1
        nz_eff = all_fin_both & (frob_eff_d > 0.0) & torch.isfinite(frob_eff_d)
        nz_g = all_fin_both & (nnz_g > 0) & (frob_gd > 0.0) & torch.isfinite(frob_gd)
        active_eff = nz_eff if float(eps) == 0.0 else (nz_eff & (frob_eff_d > float(eps)))

        def _ns_and_cert_from_x0(x0_in: torch.Tensor, act_m: torch.Tensor, order_s: str) -> torch.Tensor:
            if use_bf16_now:
                y_raw = pilot70._run_ns_iters_bf16(x0_in, ns_steps, order_s)
                if bf16_block_counter is not None:
                    bf16_block_counter[0] += int(x0_in.size(0))
            else:
                with pilot70._strict_ieee_fp32_matmul():
                    y_raw = opt67._run_ns_iters_f32(x0_in.float(), ns_steps, order_s)
            return pilot70._fp32_inward_unit_matrices(y_raw, act_m)

        if not do_ns:
            u_cand = x0_cand.float()
        else:
            u_ns_c = _ns_and_cert_from_x0(x0_cand, active_eff, ns_order)
            if on_cad_is_tensor:
                oc_m = on_cadence.to(device=dev, dtype=torch.bool)[:, None, None]
                u_cand = torch.where(oc_m, u_ns_c, x0_cand.float())
            else:
                u_cand = u_ns_c

        if use_frob_floor:
            h_cand_d = opt67._rms_trust_f64(frob_eff_d, fl_val)
            h_g_d = opt67._rms_trust_f64(frob_gd, fl_val)
            h_cand_d = torch.minimum(h_cand_d, h_g_d).clamp_min(0.0)
            eff_step_cand_f = (h_cand_d * s_d).clamp_max(f32_max).float()
        else:
            h_cand_d = torch.ones((n_blk,), device=dev, dtype=torch.float64)
            h_g_d = h_cand_d
            if s_is_tensor:
                eff_step_cand_f = s_d.clamp_max(f32_max).float()
            else:
                eff_step_cand_f = torch.full((n_blk,), min(float(s_d), f32_max), device=dev, dtype=torch.float32)
        delta_cand = u_cand * eff_step_cand_f[:, None, None]

        if not use_guard:
            return delta_cand, u_cand, eff_step_cand_f, 0, zero_i64, all_fin_both.all()

        # Pillar 4 Kernel 2: Blocked-64 FP32->FP64 Higham alignment enclosure (0 FP64 full-matrix HBM copies!)
        f64_u = pilot70._V70_F64_UNIT
        f32_min = pilot70._V70_F32_MIN_NORMAL
        f64_min = pilot70._V70_F64_MIN_SUB
        frob_sg_ub = torch.where(
            nnz_g <= 1,
            torch.where(nz_g, 1.0, 0.0),
            frob_sg_d * (1.0 + pilot70._higham_gamma_f32(68) + float(d_elem + 16) * f64_u)
            + math.sqrt(float(d_elem)) * f32_min,
        )
        if use_frob_floor:
            frob_gd_ub = torch.where(nnz_g <= 1, safe_sg_d, (frob_sg_ub * safe_sg_d) * (1.0 + 4.0 * f64_u))
            if fl_is_tensor:
                h_g_ub: float | torch.Tensor = torch.where(
                    fl_val > 0.0,
                    ((frob_gd_ub / fl_val.clamp_min(1.0e-300)) * (1.0 + 4.0 * f64_u)).clamp(0.0, 1.0),
                    1.0,
                )
            else:
                h_g_ub = ((frob_gd_ub / float(fl_val)) * (1.0 + 4.0 * f64_u)).clamp(0.0, 1.0)
        else:
            h_g_ub = 1.0

        gamma_ip = pilot70._higham_gamma_f32(68)
        ip_err_coeff = ((gamma_ip + float(d_elem + 32) * f64_u) / (1.0 - gamma_ip)) * (1.0 + 16.0 * f64_u)
        base_ip_abs = 4.0 * float(d_elem + 2) * f32_min
        if s_pos:
            eff_step_g_ub = (h_g_ub * s_d) * (1.0 + 8.0 * f64_u) + 4.0 * f64_min
            lhs_ub = (gg_val * eff_step_g_ub * frob_sg_ub) * (1.0 + 16.0 * f64_u) + 4.0 * f64_min
            ip_err_abs_v = base_ip_abs * (1.0 + eff_step_g_ub)
            ip_c, abs_c, _, fin_ip_c = v73_o6_post_ns_higham_ip_cuda(delta_cand, g_mat, safe_sg_d)
            rhs_lb_c = ip_c - ip_err_coeff * abs_c - ip_err_abs_v
            h_c_ok: bool | torch.Tensor = (h_cand_d >= 0.0) if use_frob_floor else True
        else:
            lhs_ub = (gg_val * h_g_ub * frob_sg_ub) * (1.0 + 16.0 * f64_u) + 4.0 * f64_min
            ip_err_abs_v = base_ip_abs * 2.0
            ip_c, abs_c, _, fin_ip_c = v73_o6_post_ns_higham_ip_cuda(u_cand, g_mat, safe_sg_d)
            ip_lb_c = ip_c - ip_err_coeff * abs_c - ip_err_abs_v
            hc_fd = h_cand_d.float().double()
            rhs_lb_c = hc_fd * ip_lb_c - 4.0 * f64_u * (hc_fd * ip_lb_c).abs() - 4.0 * f64_min
            h_c_ok = h_cand_d >= 0.0

        ok = (~nz_g) | ((fin_ip_c == 1) & h_c_ok & torch.isfinite(rhs_lb_c) & torch.isfinite(lhs_ub) & (rhs_lb_c >= lhs_ub))
        failed = ~ok
        n_fail_t = failed.sum(dtype=torch.int64)
        if allow_early_exit and not bool(failed.any().item()):
            return delta_cand, u_cand, eff_step_cand_f, n_blk, n_fail_t, all_fin_both.all()

        if allow_early_exit:
            idx_f = failed.nonzero(as_tuple=False).squeeze(-1)
            k_f = int(idx_f.numel())
            g_sub = g_mat[idx_f]
            safe_sg_f = safe_sg_d[idx_f]
            nz_g_f = nz_g[idx_f]
            h_g_f = h_g_d[idx_f]
            s_f: float | torch.Tensor = s_d[idx_f] if s_is_tensor else s_d
            lhs_ub_f = lhs_ub[idx_f]
            ip_abs_f: float | torch.Tensor = ip_err_abs_v[idx_f] if isinstance(ip_err_abs_v, torch.Tensor) else ip_err_abs_v
        else:
            idx_f = None
            k_f = n_blk
            g_sub = g_mat
            safe_sg_f = safe_sg_d
            nz_g_f = nz_g
            h_g_f = h_g_d
            s_f = s_d
            lhs_ub_f = lhs_ub
            ip_abs_f = ip_err_abs_v

        # Kernel 1 on g_sub for exact inward-normalized Frobenius fallback `u_frob_f`
        u_frob_f, _, _, _, _, _, _, _ = v73_o6_pre_ns_fused_cuda(
            g_sub, g_sub.float().contiguous(), beta=0.0, nesterov=False, eps=0.0, out_dtype=torch.float32, commit_mom=False
        )
        if not do_ns:
            u_fb_f = u_frob_f
        else:
            u_ns_f = _ns_and_cert_from_x0(u_frob_f, nz_g_f, "cubic")
            if on_cad_is_tensor:
                oc_f = (on_cadence[idx_f] if idx_f is not None else on_cadence).to(device=dev, dtype=torch.bool)[:, None, None]
                u_fb_f = torch.where(oc_f, u_ns_f, u_frob_f)
            else:
                u_fb_f = u_ns_f

        if use_frob_floor:
            eff_step_g_sub = (h_g_f * s_f).clamp_max(f32_max).float()
        elif s_is_tensor:
            eff_step_g_sub = s_f.clamp_max(f32_max).float()
        else:
            eff_step_g_sub = torch.full((k_f,), min(float(s_f), f32_max), device=dev, dtype=torch.float32)
        delta_fb_f = u_fb_f * eff_step_g_sub[:, None, None]
        delta_frob_f = u_frob_f * eff_step_g_sub[:, None, None]

        if s_pos:
            ip_fb, abs_fb, _, fin_fb = v73_o6_post_ns_higham_ip_cuda(delta_fb_f, g_sub, safe_sg_f)
            ip_fr, abs_fr, _, fin_fr = v73_o6_post_ns_higham_ip_cuda(delta_frob_f, g_sub, safe_sg_f)
            rhs_lb_fb = ip_fb - ip_err_coeff * abs_fb - ip_abs_f
            rhs_lb_fr = ip_fr - ip_err_coeff * abs_fr - ip_abs_f
            h_g_ok: bool | torch.Tensor = (h_g_f >= 0.0) if use_frob_floor else True
        else:
            ip_fb, abs_fb, _, fin_fb = v73_o6_post_ns_higham_ip_cuda(u_fb_f, g_sub, safe_sg_f)
            ip_fr, abs_fr, _, fin_fr = v73_o6_post_ns_higham_ip_cuda(u_frob_f, g_sub, safe_sg_f)
            ip_lb_fb = ip_fb - ip_err_coeff * abs_fb - ip_abs_f
            ip_lb_fr = ip_fr - ip_err_coeff * abs_fr - ip_abs_f
            hg_fd = h_g_f.float().double()
            rhs_lb_fb = hg_fd * ip_lb_fb - 4.0 * f64_u * (hg_fd * ip_lb_fb).abs() - 4.0 * f64_min
            rhs_lb_fr = hg_fd * ip_lb_fr - 4.0 * f64_u * (hg_fd * ip_lb_fr).abs() - 4.0 * f64_min
            h_g_ok = h_g_f >= 0.0

        fb_ok_f = (~nz_g_f) | ((fin_fb == 1) & h_g_ok & torch.isfinite(rhs_lb_fb) & torch.isfinite(lhs_ub_f) & (rhs_lb_fb >= lhs_ub_f))
        frob_ok_f = (~nz_g_f) | ((fin_fr == 1) & h_g_ok & torch.isfinite(rhs_lb_fr) & torch.isfinite(lhs_ub_f) & (rhs_lb_fr >= lhs_ub_f))

        still_bad = ~(fb_ok_f | frob_ok_f)
        if allow_early_exit and idx_f is not None and bool(still_bad.any().item()):
            sub_pos = still_bad.nonzero(as_tuple=False).squeeze(-1)
            orig_pos = idx_f[sub_pos]
            k_b = int(sub_pos.numel())
            g_sub_d = g_mat.float().reshape(n_blk, d_elem)[orig_pos].double()
            safe_sg_sub_d = safe_sg_d[orig_pos]
            nz_sub = nz_g[orig_pos]
            nnz_sub = nnz_g[orig_pos]
            s_sub: float | torch.Tensor = s_d[orig_pos] if s_is_tensor else s_d
            gg_sub: float | torch.Tensor = gg_val[orig_pos] if gg_is_tensor else gg_val
            fl_sub: float | torch.Tensor = fl_val[orig_pos] if fl_is_tensor else fl_val
            scaled_g_d = torch.where(nz_sub[:, None], g_sub_d / safe_sg_sub_d[:, None], 0.0)
            exact_frob_sg_d = torch.linalg.vector_norm(scaled_g_d, ord=2, dim=-1)
            frob_sg_ub_ex = torch.where(
                nnz_sub <= 1,
                torch.where(nz_sub, 1.0, 0.0),
                exact_frob_sg_d * (1.0 + float(d_elem + 16) * f64_u) + math.sqrt(float(d_elem)) * f64_min,
            )
            denom_ex = torch.where(
                nz_sub,
                exact_frob_sg_d * (1.0 + 4.0 * pilot70._V70_F32_UNIT + float(d_elem + 16) * f64_u),
                1.0,
            )
            u_frob_ex = torch.where(nz_sub[:, None], scaled_g_d / denom_ex[:, None], 0.0).float().reshape(k_b, m_dim, n_dim)
            if use_frob_floor:
                frob_gd_ex = torch.where(nz_sub, exact_frob_sg_d * safe_sg_sub_d, 0.0)
                h_g_ex = opt67._rms_trust_f64(frob_gd_ex, fl_sub)
                frob_gd_ub_ex = torch.where(
                    nnz_sub <= 1, safe_sg_sub_d, (frob_sg_ub_ex * safe_sg_sub_d) * (1.0 + 4.0 * f64_u)
                )
                if fl_is_tensor:
                    h_g_ub_ex: float | torch.Tensor = torch.where(
                        fl_sub > 0.0,
                        ((frob_gd_ub_ex / fl_sub.clamp_min(1.0e-300)) * (1.0 + 4.0 * f64_u)).clamp(0.0, 1.0),
                        1.0,
                    )
                else:
                    h_g_ub_ex = ((frob_gd_ub_ex / float(fl_sub)) * (1.0 + 4.0 * f64_u)).clamp(0.0, 1.0)
                eff_step_ex = (h_g_ex * s_sub).clamp_max(f32_max).float()
            else:
                h_g_ex = torch.ones((k_b,), device=dev, dtype=torch.float64)
                h_g_ub_ex = 1.0
                eff_step_ex = (
                    s_sub.clamp_max(f32_max).float()
                    if s_is_tensor
                    else torch.full((k_b,), min(float(s_sub), f32_max), device=dev, dtype=torch.float32)
                )
            delta_frob_ex = u_frob_ex * eff_step_ex[:, None, None]
            ex_ip_coeff = float(d_elem + 32) * f64_u
            ex_base_abs = 4.0 * float(d_elem + 2) * f64_min
            if s_pos:
                eff_step_g_ub_ex = (h_g_ub_ex * s_sub) * (1.0 + 8.0 * f64_u) + 4.0 * f64_min
                lhs_ub_ex = (gg_sub * eff_step_g_ub_ex * frob_sg_ub_ex) * (1.0 + 16.0 * f64_u) + 4.0 * f64_min
                ex_ip_abs = ex_base_abs * (1.0 + eff_step_g_ub_ex)
                p_fb_d = scaled_g_d * delta_fb_f[sub_pos].reshape(k_b, d_elem).double()
                p_fr_d = scaled_g_d * delta_frob_ex.reshape(k_b, d_elem).double()
                rhs_fb_ex = p_fb_d.sum(dim=-1) - ex_ip_coeff * p_fb_d.abs().sum(dim=-1) - ex_ip_abs
                rhs_fr_ex = p_fr_d.sum(dim=-1) - ex_ip_coeff * p_fr_d.abs().sum(dim=-1) - ex_ip_abs
                h_ok_fb_ex: bool | torch.Tensor = (h_g_f[sub_pos] >= 0.0) if use_frob_floor else True
                h_ok_fr_ex: bool | torch.Tensor = (h_g_ex >= 0.0) if use_frob_floor else True
            else:
                lhs_ub_ex = (gg_sub * h_g_ub_ex * frob_sg_ub_ex) * (1.0 + 16.0 * f64_u) + 4.0 * f64_min
                ex_ip_abs = ex_base_abs * 2.0
                p_fb_d = scaled_g_d * u_fb_f[sub_pos].reshape(k_b, d_elem).double()
                p_fr_d = scaled_g_d * u_frob_ex.reshape(k_b, d_elem).double()
                ip_fb_lb = p_fb_d.sum(dim=-1) - ex_ip_coeff * p_fb_d.abs().sum(dim=-1) - ex_ip_abs
                ip_fr_lb = p_fr_d.sum(dim=-1) - ex_ip_coeff * p_fr_d.abs().sum(dim=-1) - ex_ip_abs
                h_fb_fd = h_g_f[sub_pos].float().double()
                h_fr_fd = h_g_ex.float().double()
                rhs_fb_ex = h_fb_fd * ip_fb_lb - 4.0 * f64_u * (h_fb_fd * ip_fb_lb).abs() - 4.0 * f64_min
                rhs_fr_ex = h_fr_fd * ip_fr_lb - 4.0 * f64_u * (h_fr_fd * ip_fr_lb).abs() - 4.0 * f64_min
                h_ok_fb_ex = h_g_f[sub_pos] >= 0.0
                h_ok_fr_ex = h_g_ex >= 0.0
            fb_ok_f = fb_ok_f.clone()
            frob_ok_f = frob_ok_f.clone()
            u_frob_f = u_frob_f.clone()
            delta_frob_f = delta_frob_f.clone()
            eff_step_g_sub = eff_step_g_sub.clone()
            fb_ok_f[sub_pos] = (~nz_sub) | (h_ok_fb_ex & torch.isfinite(rhs_fb_ex) & torch.isfinite(lhs_ub_ex) & (rhs_fb_ex >= lhs_ub_ex))
            frob_ok_f[sub_pos] = (~nz_sub) | (h_ok_fr_ex & torch.isfinite(rhs_fr_ex) & torch.isfinite(lhs_ub_ex) & (rhs_fr_ex >= lhs_ub_ex))
            u_frob_f[sub_pos] = u_frob_ex
            delta_frob_f[sub_pos] = delta_frob_ex
            eff_step_g_sub[sub_pos] = eff_step_ex

        need_frob_f = ~fb_ok_f
        u_fb_sel = torch.where(need_frob_f[:, None, None], u_frob_f, u_fb_f)
        delta_fb_sel = torch.where(need_frob_f[:, None, None], delta_frob_f, delta_fb_f)

        if allow_early_exit and idx_f is not None:
            u_eff = u_cand.clone()
            delta_eff = delta_cand.clone()
            eff_step_final = eff_step_cand_f.clone()
            u_eff[idx_f] = u_fb_sel
            delta_eff[idx_f] = delta_fb_sel
            eff_step_final[idx_f] = eff_step_g_sub
            guard_ok = all_fin_both.all() & (fb_ok_f | frob_ok_f).all()
        else:
            u_eff = torch.where(failed[:, None, None], u_fb_sel, u_cand)
            delta_eff = torch.where(failed[:, None, None], delta_fb_sel, delta_cand)
            eff_step_final = torch.where(failed, eff_step_g_sub, eff_step_cand_f)
            guard_ok = (all_fin_both & (ok | fb_ok_f | frob_ok_f)).all()
        return delta_eff, u_eff, eff_step_final, n_blk, n_fail_t, guard_ok


def v73_o6_matrix_step_fused_cuda(
    w_fp32: torch.Tensor,
    grad_mat: torch.Tensor,
    mom_fp32: torch.Tensor,
    *,
    lr: float,
    weight_decay: float = 0.0,
    beta: float = 0.9,
    nesterov: bool = True,
    eps: float = 1.0e-12,
    ns_steps: int = 7,
    ns_order: str = "quintic",
    rms_floor: float = 0.0,
    guard_gamma: float = 0.25,
    rect_lr_scale: float = 1.0,
    on_cadence: bool | torch.Tensor = True,
    w_bf16_shadow: torch.Tensor | None = None,
    box_bounds: tuple[float, float] | None = None,
    use_bf16_ns: bool = True,
    commit: bool = True,
) -> dict[str, Any]:
    """Complete certified Pillar 4 Guarded O6 matrix-bucket step chaining ALL THREE Pillar 4 kernels (B13!):

    1. `v73_o6_pre_ns_fused_cuda(..., commit_mom=False)`: exact power-of-2 FP64 `lassq` + inward-normalized `X0`
    2. BF16/FP32 Newton-Schulz + Higham inward spectral cert + `v73_o6_post_ns_higham_ip_cuda` O6 alignment guard
    3. `v73_o6_post_ns_guard_update_fused_cuda(..., commit=False -> True)`: atomic FP32 + optional BF16 shadow
       weight update + transactional momentum commit (ZERO weight/shadow/momentum mutation on any failure!).
    """
    if w_fp32.ndim != 3 or grad_mat.shape != w_fp32.shape or mom_fp32.shape != w_fp32.shape:
        raise ValueError(f"Expected matching 3D [N_blk, m, n] w/grad/mom, got {tuple(w_fp32.shape)}, {tuple(grad_mat.shape)}, {tuple(mom_fp32.shape)}")
    if w_fp32.dtype != torch.float32 or mom_fp32.dtype != torch.float32:
        raise ValueError("w_fp32 and mom_fp32 must be float32")
    if grad_mat.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"grad_mat must be float32, bfloat16, or float16, got {grad_mat.dtype}")
    if grad_mat.is_sparse or grad_mat.layout != torch.strided or getattr(grad_mat, "is_nested", False):
        raise ValueError("grad_mat must be a dense strided tensor")
    if grad_mat.device != w_fp32.device or mom_fp32.device != w_fp32.device:
        raise ValueError("w_fp32, grad_mat, and mom_fp32 must be on the same device")
    if w_bf16_shadow is not None:
        if w_bf16_shadow.shape != w_fp32.shape or w_bf16_shadow.dtype != torch.bfloat16 or w_bf16_shadow.device != w_fp32.device:
            raise ValueError("w_bf16_shadow must be bfloat16 matching w_fp32 shape and device")
    # B13: Validate writability & non-aliasing BEFORE any mutation when commit=True!
    if commit:
        _check_writable_py(w_fp32, "w_fp32")
        _check_writable_py(mom_fp32, "mom_fp32")
        _check_no_overlap_py(w_fp32, mom_fp32, "w_fp32", "mom_fp32")
        _check_no_overlap_py(w_fp32, grad_mat, "w_fp32", "grad_mat")
        _check_no_overlap_py(mom_fp32, grad_mat, "mom_fp32", "grad_mat")
        if w_bf16_shadow is not None:
            _check_writable_py(w_bf16_shadow, "w_bf16_shadow")
            _check_no_overlap_py(w_bf16_shadow, w_fp32, "w_bf16_shadow", "w_fp32")
            _check_no_overlap_py(w_bf16_shadow, mom_fp32, "w_bf16_shadow", "mom_fp32")
            _check_no_overlap_py(w_bf16_shadow, grad_mat, "w_bf16_shadow", "grad_mat")
    n_blk, m_dim, n_dim = w_fp32.shape
    dev = w_fp32.device
    if n_blk == 0 or m_dim == 0 or n_dim == 0:
        return {
            "committed": bool(commit),
            "all_finite": True,
            "n_blocks": n_blk,
            "n_restarts": 0,
            "fin_pre": torch.ones((n_blk,), device=dev, dtype=torch.int32),
            "fin_upd": torch.ones((n_blk,), device=dev, dtype=torch.int32),
            "u_final": w_fp32.new_zeros((n_blk, m_dim, n_dim)),
            "eff_step": w_fp32.new_zeros((n_blk,)),
        }
    if not all(math.isfinite(v) for v in (lr, weight_decay, beta, eps, rms_floor, guard_gamma, rect_lr_scale)):
        z_fin = torch.zeros((n_blk,), device=dev, dtype=torch.int32)
        return {
            "committed": False, "all_finite": False, "n_blocks": n_blk, "n_restarts": 0,
            "fin_pre": z_fin, "fin_upd": z_fin,
            "u_final": w_fp32.new_zeros((n_blk, m_dim, n_dim)), "eff_step": w_fp32.new_zeros((n_blk,)),
        }

    pilot70 = _import_sibling("pilot_qwen35_0p8b_v70", V70_DIR, "benchmarks.v7_0_transport")
    use_bf16_now = bool(use_bf16_ns and pilot70._device_supports_bf16_ns(dev))
    on_cad_is_tensor = isinstance(on_cadence, torch.Tensor)
    do_ns = (min(m_dim, n_dim) > 1) and (on_cad_is_tensor or bool(on_cadence))
    x0_dt = torch.bfloat16 if (do_ns and use_bf16_now and (not on_cad_is_tensor)) else torch.float32

    # Kernel 1: Transactional Pre-NS (commit_mom=False -> 0 mutation before full validation!)
    pre_out = v73_o6_pre_ns_fused_cuda(
        grad_mat, mom_fp32, beta=float(beta), nesterov=bool(nesterov), eps=float(eps), out_dtype=x0_dt, commit_mom=False
    )
    _x0, ge_f32, _fe, _fg, _sg, _fsg, _nnz, fin_pre = pre_out

    frob_floor = math.sqrt(float(m_dim * n_dim)) * float(rms_floor) if float(rms_floor) > 0.0 else 0.0
    step_scale = float(lr) * math.sqrt(float(m_dim) / float(n_dim)) * float(rect_lr_scale)
    _delta_eff, u_eff, eff_step_f, _n_chk, n_rst_t, guard_ok = _v73_o6_guarded_direction_core(
        grad_mat, ge_f32,
        ns_steps=int(ns_steps), ns_order=str(ns_order), eps=float(eps),
        frob_floor=frob_floor, guard_gamma=float(guard_gamma), step_scale=step_scale,
        on_cadence=on_cadence, use_bf16_ns=use_bf16_now, pre_ns_outputs=pre_out,
    )

    wd_mul_val = float(1.0 - float(lr) * float(weight_decay))
    wd_mul_t = torch.full((n_blk,), wd_mul_val, device=dev, dtype=torch.float32)

    # Kernel 3 (Preflight): Zero-write validation incl. pre-clamp FP32 & BF16 shadow finiteness!
    fin_upd = v73_o6_post_ns_guard_update_fused_cuda(
        w_fp32, u_eff, eff_step_f, wd_mul_t, w_bf16_shadow=w_bf16_shadow, box_bounds=box_bounds, commit=False
    )
    all_ok_t = (fin_pre == 1).all() & guard_ok & (fin_upd == 1).all()
    all_ok = bool(all_ok_t.item())
    committed = False
    if commit and all_ok:
        # B13: Snapshot w_fp32, mom_fp32 & w_bf16_shadow for full transactional rollback on ANY commit exception!
        w_bak = w_fp32.detach().clone()
        m_bak = mom_fp32.detach().clone()
        sh_bak = None if w_bf16_shadow is None else w_bf16_shadow.detach().clone()
        try:
            # Stage exact FP32 momentum update before mutating live tensors (validates finiteness & cast upfront!)
            beta_f = struct.unpack("f", struct.pack("f", float(beta)))[0]
            omb_f = struct.unpack("f", struct.pack("f", 1.0 - float(beta)))[0]
            mom_prop = mom_fp32.mul(beta_f).add(grad_mat.to(dtype=torch.float32), alpha=omb_f)
            if not bool(torch.isfinite(mom_prop).all().item()):
                return {
                    "committed": False,
                    "all_finite": False,
                    "n_blocks": n_blk,
                    "n_restarts": int(n_rst_t.item()),
                    "fin_pre": fin_pre,
                    "fin_upd": fin_upd,
                    "u_final": u_eff,
                    "eff_step": eff_step_f,
                }
            # Kernel 3 (Commit): Atomic weight + optional BF16 shadow update
            fin_commit = v73_o6_post_ns_guard_update_fused_cuda(
                w_fp32, u_eff, eff_step_f, wd_mul_t, w_bf16_shadow=w_bf16_shadow, box_bounds=box_bounds, commit=True
            )
            if not bool((fin_commit == 1).all().item()):
                raise RuntimeError("Unexpected nonfinite block during Pillar 4 guard_update commit")
            mom_fp32.copy_(mom_prop)
            committed = True
        except Exception:
            with torch.no_grad():
                w_fp32.copy_(w_bak)
                mom_fp32.copy_(m_bak)
                if sh_bak is not None and w_bf16_shadow is not None:
                    w_bf16_shadow.copy_(sh_bak)
            raise

    return {
        "committed": committed,
        "all_finite": all_ok,
        "n_blocks": n_blk,
        "n_restarts": int(n_rst_t.item()),
        "fin_pre": fin_pre,
        "fin_upd": fin_upd,
        "u_final": u_eff,
        "eff_step": eff_step_f,
    }


def _hooked_v73_guarded_matrix_direction(self: Any, *args: Any, **kwargs: Any) -> Any:
    """Reversible Pillar 4 O6 `_guarded_matrix_direction` hook wired by `enable_chord_v70_megakernel(..., enable_v73_register_fusion=True)` (B13!)."""
    opt_hooks = self.__dict__.get("_v70_mk_v73_opt_hooks")
    orig_fn = opt_hooks["orig_guarded_dir"] if isinstance(opt_hooks, dict) else None
    rect_block_size = kwargs.get("rect_block_size", args[9] if len(args) > 9 else None)
    g_mat = args[0] if len(args) > 0 else kwargs.get("g_mat")
    g_eff = args[1] if len(args) > 1 else kwargs.get("g_eff")
    can_run = (
        rect_block_size is None
        and isinstance(g_mat, torch.Tensor)
        and isinstance(g_eff, torch.Tensor)
        and g_mat.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and g_eff.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and int(g_mat.size(0)) <= 65535
        and (
            (g_mat.is_cuda and megakernel_available())
            or (isinstance(opt_hooks, dict) and bool(opt_hooks.get("allow_cpu_hooks", False)))
        )
    )
    if not can_run:
        assert orig_fn is not None
        if isinstance(opt_hooks, dict) and bool(opt_hooks.get("orig_is_unbound", False)):
            return orig_fn(self, *args, **kwargs)
        return orig_fn(*args, **kwargs)

    ns_steps = args[2] if len(args) > 2 else kwargs["ns_steps"]
    ns_order = args[3] if len(args) > 3 else kwargs["ns_order"]
    eps = args[4] if len(args) > 4 else kwargs["eps"]
    frob_floor = args[5] if len(args) > 5 else kwargs["frob_floor"]
    guard_gamma = args[6] if len(args) > 6 else kwargs["guard_gamma"]
    step_scale = args[7] if len(args) > 7 else kwargs.get("step_scale", 1.0)
    on_cadence = args[10] if len(args) > 10 else kwargs.get("on_cadence", True)
    use_bf16_ns = bool(getattr(self, "_v70_bf16_ns", False))
    bf16_ctr = [0]
    delta_eff, u_eff, _eff_step, n_chk, n_fail_t, guard_ok = _v73_o6_guarded_direction_core(
        g_mat, g_eff,
        ns_steps=int(ns_steps), ns_order=str(ns_order), eps=float(eps),
        frob_floor=frob_floor, guard_gamma=guard_gamma, step_scale=step_scale,
        on_cadence=on_cadence, use_bf16_ns=use_bf16_ns,
        has_guard=kwargs.get("has_guard"),
        has_frob_floor=kwargs.get("has_frob_floor"),
        step_scale_positive=kwargs.get("step_scale_positive"),
        bf16_block_counter=bf16_ctr,
    )
    if hasattr(self, "_v70_bf16_ns_blocks") and bf16_ctr[0] > 0:
        self._v70_bf16_ns_blocks += bf16_ctr[0]
    if isinstance(opt_hooks, dict):
        opt_hooks["calls"] = int(opt_hooks.get("calls", 0)) + 1
    return delta_eff, u_eff, n_chk, n_fail_t, guard_ok


def _hooked_v73_core_step(self: Any, closure: Any = None) -> Any:
    """Reversible Pillar 4 O6 `step()` hook executing ALL THREE Pillar 4 kernels (`pre_ns`, `higham_ip`,
    and `guard_update` preflight + atomic commit) on eligible `rect_matrix` buckets while preserving
    100% cross-group all-or-nothing transaction atomicity with frozen `ChordATGOptim.step()` (B13!)."""
    opt_hooks = self.__dict__.get("_v70_mk_v73_opt_hooks")
    orig_step = opt_hooks["orig_step"] if isinstance(opt_hooks, dict) else None
    orig_step_unbound = bool(opt_hooks.get("orig_step_is_unbound", False)) if isinstance(opt_hooks, dict) else False
    allow_cpu = bool(opt_hooks.get("allow_cpu_hooks", False)) if isinstance(opt_hooks, dict) else False

    def _call_orig_step() -> Any:
        assert orig_step is not None
        if orig_step_unbound:
            return orig_step(self, closure=closure)
        return orig_step(closure=closure)

    if closure is not None or not isinstance(opt_hooks, dict):
        return _call_orig_step()

    opt67 = _import_sibling("optim_chord_v67", V67_DIR, "benchmarks.v6_7_colab")
    pilot70 = _import_sibling("pilot_qwen35_0p8b_v70", V70_DIR, "benchmarks.v7_0_transport")

    # Flush deferred fast-step counters BEFORE Phase 0 validation & state snapshotting (0 syncs if clean!)
    if hasattr(self, "_flush_fast_step_counters"):
        self._flush_fast_step_counters()

    # Phase 0 (B13: 100% identical to frozen ChordATGOptim.step()!):
    # Validate ALL group configs, ALL params/states (active AND inactive!), gradient dtypes/shapes,
    # and cross-buffer storage overlap (incl. active vs inactive & orphan state) BEFORE any mutation!
    active_entries_all: list[tuple[dict[str, Any], torch.Tensor, torch.Tensor]] = []
    for group in self.param_groups:
        self._validate_group_config(group, "step")
        for p in group["params"]:
            st = self.state.get(p)
            self._validate_param_and_state_entry(self.mode, p, group, st, "step")
            if p.grad is None:
                continue
            g = p.grad
            if g.is_sparse or g.layout != torch.strided or getattr(g, "is_nested", False):
                raise RuntimeError("ChordATGOptim does not support sparse/nested gradients")
            if not g.is_floating_point():
                raise ValueError(f"step: gradient must be floating-point, got {g.dtype}")
            if g.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                raise TypeError(
                    f"step: ChordATGOptim supports only float32/float16/bfloat16 gradients, got {g.dtype} (closes R7-2!)"
                )
            if g.device != p.device or tuple(g.shape) != tuple(p.shape):
                raise ValueError(f"Gradient shape/device mismatch for param shape {tuple(p.shape)}")
            active_entries_all.append((group, p, g))
    if not active_entries_all:
        return None
    self._validate_cross_buffer_overlap(active_entries_all)

    # Partition active params into Pillar-4-eligible FP32 `rect_matrix` buckets vs remaining params
    buckets: dict[tuple[int, int, int, torch.device, bool], list[tuple[torch.Tensor, torch.Tensor, dict | None, torch.Tensor, int]]] = {}
    rect_params: list[torch.Tensor] = []
    other_active_params_list: list[torch.Tensor] = []
    for g_idx, group in enumerate(self.param_groups):
        kind = str(group.get("kind", ""))
        rect_bs = group.get("rect_block_size")
        ns_cadence = int(group.get("ns_cadence", 1))
        for p in group["params"]:
            if p.grad is None:
                continue
            can_v73_rect = (
                kind == "rect_matrix"
                and rect_bs is None
                and p.dtype == torch.float32
                and p.ndim >= 2
                and p.numel() > 0
                and p.detach().is_contiguous()
                and (not p.grad.is_sparse)
                and p.grad.device == p.device
                and p.grad.dtype in (torch.float32, torch.float16, torch.bfloat16)
                and ((p.is_cuda and megakernel_available()) or allow_cpu)
            )
            if not can_v73_rect:
                other_active_params_list.append(p)
                continue
            m = int(p.size(0))
            n = int(p.numel() // m)
            st_ex = self.state.get(p)
            if st_ex is None or len(st_ex) == 0:
                st_ex = None
                mom_old = torch.zeros(tuple(p.shape), device=p.device, dtype=torch.float32)
                next_step = 1
            else:
                mom_r = dict.__getitem__(st_ex, "momentum")
                if (not mom_r.is_contiguous()) or mom_r.dtype != torch.float32 or mom_r.device != p.device:
                    mom_old = mom_r.detach().to(device=p.device, dtype=torch.float32).contiguous()
                else:
                    mom_old = mom_r
                next_step = int(dict.__getitem__(st_ex, "step")) + 1
            on_cad = ((next_step - 1) % ns_cadence) == 0
            buckets.setdefault((g_idx, m, n, p.device, on_cad), []).append((p, p.grad, st_ex, mom_old, next_step))
            rect_params.append(p)

    if not buckets or any(len(v) > 65535 for v in buckets.values()):
        return _call_orig_step()

    use_bf16_ns_cfg = bool(getattr(self, "_v70_bf16_ns", False))
    validated_buckets: list[dict[str, Any]] = []
    with torch.no_grad():
        # Phase 1A: Execute Pillar 4 Kernel 1 (pre_ns) + NS/Higham + Kernel 2 (higham_ip) + Kernel 3 (guard_update preflight)
        for (g_idx, m, n, dev, on_cad), items in buckets.items():
            group = self.param_groups[g_idx]
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta = float(group["beta"])
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            ns_order = str(group["ns_order"])
            nesterov = bool(group["nesterov"])
            rms_floor = float(group.get("rms_floor", 0.0))
            guard_gamma = float(group.get("guard_gamma", 0.0))
            rect_lr_scale = float(group.get("rect_lr_scale", 1.0))
            box_bounds = group.get("box_bounds")
            if not all(math.isfinite(v) for v in (lr, wd, beta, eps, rms_floor, guard_gamma, rect_lr_scale)):
                self.nonfinite_skips = int(self.nonfinite_skips) + 1
                return None
            eff_box: tuple[float, float] | None = None
            if box_bounds is not None:
                lo_in, hi_in = opt67.vis67.inward_box_bounds(box_bounds[0], box_bounds[1], torch.float32)
                if not (math.isfinite(lo_in) and math.isfinite(hi_in) and lo_in <= hi_in):
                    self.nonfinite_skips = int(self.nonfinite_skips) + 1
                    return None
                eff_box = (float(lo_in), float(hi_in))

            for p, g_p, st_ex, _mo, _ns in items:
                _check_writable_py(p.detach(), "rect_param")
                _check_no_overlap_py(p.detach(), g_p.detach(), "rect_param", "rect_grad")
                if st_ex is not None:
                    ml = dict.__getitem__(st_ex, "momentum")
                    if ml.is_contiguous() and ml.dtype == torch.float32 and ml.device == p.device:
                        _check_writable_py(ml, "rect_momentum")
                        _check_no_overlap_py(ml, p.detach(), "rect_momentum", "rect_param")
                        _check_no_overlap_py(ml, g_p.detach(), "rect_momentum", "rect_grad")

            w_stk = torch.stack([p.detach().reshape(m, n) for p, _, _, _, _ in items], dim=0).contiguous()
            g_stk = torch.stack([g.detach().resolve_conj().resolve_neg().float().reshape(m, n) for _, g, _, _, _ in items], dim=0).contiguous()
            m_stk = torch.stack([mo.reshape(m, n) for _, _, _, mo, _ in items], dim=0).contiguous()
            n_blk = len(items)
            use_bf16_now = bool(use_bf16_ns_cfg and pilot70._device_supports_bf16_ns(dev))
            do_ns = (min(m, n) > 1) and on_cad
            x0_dt = torch.bfloat16 if (do_ns and use_bf16_now) else torch.float32

            # Pillar 4 Kernel 1: Pre-NS (commit_mom=False -> zero mutation before full validation!)
            pre_out = v73_o6_pre_ns_fused_cuda(
                g_stk, m_stk, beta=beta, nesterov=nesterov, eps=eps, out_dtype=x0_dt, commit_mom=False
            )
            opt_hooks["pre_ns_calls"] = int(opt_hooks.get("pre_ns_calls", 0)) + 1
            _x0, ge_f32, _fe, _fg, _sg, _fsg, _nnz, fin_pre = pre_out

            frob_floor = math.sqrt(float(m * n)) * rms_floor if rms_floor > 0.0 else 0.0
            step_scale = lr * math.sqrt(float(m) / float(n)) * rect_lr_scale
            bf16_ctr = [0]
            _delta_eff, u_eff, eff_step_f, d_chk, d_rst_t, guard_ok = _v73_o6_guarded_direction_core(
                g_stk, ge_f32,
                ns_steps=ns_steps, ns_order=ns_order, eps=eps,
                frob_floor=frob_floor, guard_gamma=guard_gamma, step_scale=step_scale,
                on_cadence=on_cad, use_bf16_ns=use_bf16_now, pre_ns_outputs=pre_out,
                bf16_block_counter=bf16_ctr,
            )
            if guard_gamma > 0.0:
                opt_hooks["higham_ip_calls"] = int(opt_hooks.get("higham_ip_calls", 0)) + 1
            opt_hooks["calls"] = int(opt_hooks.get("calls", 0)) + 1

            wd_mul_t = torch.full((n_blk,), float(1.0 - lr * wd) if wd != 0.0 else 1.0, device=dev, dtype=torch.float32)
            # Pillar 4 Kernel 3 (Preflight): Zero-write finiteness validation (incl. box_bounds pre-clamp check!)
            fin_upd = v73_o6_post_ns_guard_update_fused_cuda(
                w_stk, u_eff, eff_step_f, wd_mul_t, box_bounds=eff_box, commit=False
            )
            opt_hooks["guard_update_calls"] = int(opt_hooks.get("guard_update_calls", 0)) + 1

            bucket_ok = bool(((fin_pre == 1).all() & guard_ok & (fin_upd == 1).all()).item())
            if not bucket_ok:
                self.nonfinite_skips = int(self.nonfinite_skips) + 1
                return None

            beta_f = struct.unpack("f", struct.pack("f", beta))[0]
            omb_f = struct.unpack("f", struct.pack("f", 1.0 - beta))[0]
            mom_new_stk = m_stk * beta_f + g_stk * omb_f
            if not bool(torch.isfinite(mom_new_stk).all().item()):
                self.nonfinite_skips = int(self.nonfinite_skips) + 1
                return None

            validated_buckets.append({
                "items": items, "m": m, "n": n, "on_cad": on_cad,
                "u_eff": u_eff, "eff_step_f": eff_step_f, "wd_mul_t": wd_mul_t,
                "eff_box": eff_box, "mom_new_stk": mom_new_stk,
                "d_chk": int(d_chk), "d_rst": int(d_rst_t.item()) if guard_gamma > 0.0 else 0,
                "bf16_blocks": int(bf16_ctr[0]),
            })

        # B13: Single unified cross-group snapshot BEFORE Phase 2A + Phase 2B so ANY exception
        # (including on the first rectangular commit after 1D/vector orig_step) rolls back BOTH
        # non-rect_matrix AND rect_matrix params, states, steps, and ALL telemetry counters bit-exact!
        all_rollback_snaps: list[tuple[torch.Tensor, torch.Tensor, bool, Any, dict[Any, Any] | None]] = []
        for p_s in other_active_params_list + rect_params:
            st_s = self.state.get(p_s)
            had_st = isinstance(st_s, dict) and len(st_s) > 0
            st_items_bak = (
                {k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in dict.items(st_s)}
                if had_st
                else None
            )
            all_rollback_snaps.append((p_s, p_s.detach().clone(), had_st, st_s, st_items_bak))
        ctr_snap: dict[str, Any] = {
            "_guard_checks_host": int(getattr(self, "_guard_checks_host", 0)),
            "guard_restarts": int(getattr(self, "guard_restarts", 0)),
            "_nonfinite_skips_host": int(getattr(self, "_nonfinite_skips_host", 0)),
            "_ns_steps_executed_host": int(getattr(self, "_ns_steps_executed_host", 0)),
            "_off_cadence_steps_host": int(getattr(self, "_off_cadence_steps_host", 0)),
            "_fast_tx_dirty": bool(getattr(self, "_fast_tx_dirty", False)),
            "_dispatcher_dirty": bool(getattr(self, "_dispatcher_dirty", False)),
            "_dispatcher_synced_cpu_restarts": int(getattr(self, "_dispatcher_synced_cpu_restarts", 0)),
            "_dispatcher_synced_cpu_skips": int(getattr(self, "_dispatcher_synced_cpu_skips", 0)),
            "_pending_fast_steps": list(getattr(self, "_pending_fast_steps", [])),
            "_pending_disp_steps": list(getattr(self, "_pending_disp_steps", [])),
            "_dispatcher_synced_global_step": dict(getattr(self, "_dispatcher_synced_global_step", {})),
            "_disp_tracked_steps": dict(getattr(self, "_disp_tracked_steps", {})),
            "_dispatcher_synced_restarts": dict(getattr(self, "_dispatcher_synced_restarts", {})),
            "_dispatcher_synced_skips": dict(getattr(self, "_dispatcher_synced_skips", {})),
            "_last_step_telemetry": copy.deepcopy(getattr(self, "_last_step_telemetry", {})),
            "_guard_restart_dev": None if getattr(self, "_guard_restart_dev", None) is None else self._guard_restart_dev.detach().clone(),
            "_nonfinite_skips_dev": None if getattr(self, "_nonfinite_skips_dev", None) is None else self._nonfinite_skips_dev.detach().clone(),
        }
        has_bf16_attr = hasattr(self, "_v70_bf16_ns_blocks")
        bf16_snap = int(getattr(self, "_v70_bf16_ns_blocks", 0)) if has_bf16_attr else 0
        disp_before = getattr(self, "_batched_dispatcher", None)
        disp_snap: dict[str, Any] | None = None
        if disp_before is not None:
            disp_snap = {
                "device_counters": {
                    k: (
                        {ck: (cv.detach().clone() if isinstance(cv, torch.Tensor) else copy.deepcopy(cv)) for ck, cv in v.items()}
                        if isinstance(v, dict)
                        else (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                    )
                    for k, v in getattr(disp_before, "_device_counters", {}).items()
                },
                "param_step_dev": {
                    k: v.detach().clone()
                    for k, v in getattr(disp_before, "_param_step_dev", {}).items()
                    if isinstance(v, torch.Tensor)
                },
                "param_step_host_override": set(getattr(disp_before, "_param_step_host_override", set())),
                "dev_steps_ahead": (
                    set(getattr(disp_before, "_dev_steps_ahead"))
                    if isinstance(getattr(disp_before, "_dev_steps_ahead", None), set)
                    else copy.deepcopy(getattr(disp_before, "_dev_steps_ahead", None))
                ),
                "cpu_live_restarts": int(getattr(disp_before, "_cpu_live_restarts", 0)),
                "cpu_nonfinite_skips": int(getattr(disp_before, "_cpu_nonfinite_skips", 0)),
            }

        try:
            # Phase 1B + 2A: Run non-`rect_matrix` groups (`clos3_block`, `rowwise`, `scalar`) atomically via `orig_step`
            if other_active_params_list:
                saved_grads = [(p, p.grad) for p in rect_params]
                skips_before = int(self.nonfinite_skips)
                try:
                    for p, _ in saved_grads:
                        p.grad = None
                    _call_orig_step()
                finally:
                    for p, g_orig in saved_grads:
                        p.grad = g_orig
                if int(self.nonfinite_skips) > skips_before:
                    return None

            # Phase 2B: Atomic Pillar 4 Kernel 3 Commit on every `rect_matrix` parameter
            tot_chk = 0
            tot_rst = 0
            tot_ns = 0
            tot_off = 0
            tot_bf16 = 0
            for bkt in validated_buckets:
                m_b, n_b = bkt["m"], bkt["n"]
                u_eff = bkt["u_eff"]
                eff_step_f = bkt["eff_step_f"]
                wd_mul_t = bkt["wd_mul_t"]
                eff_box = bkt["eff_box"]
                mom_new_stk = bkt["mom_new_stk"]
                for idx_i, (p, _, st_ex, _, next_step) in enumerate(bkt["items"]):
                    # Pillar 4 Kernel 3 (Commit): In-place certified parameter update + bump_version()!
                    fin_c = v73_o6_post_ns_guard_update_fused_cuda(
                        p.detach().view(1, m_b, n_b),
                        u_eff[idx_i:idx_i + 1],
                        eff_step_f[idx_i:idx_i + 1],
                        wd_mul_t[idx_i:idx_i + 1],
                        box_bounds=eff_box,
                        commit=True,
                    )
                    opt_hooks["guard_update_calls"] = int(opt_hooks.get("guard_update_calls", 0)) + 1
                    if not bool((fin_c == 1).all().item()):
                        raise RuntimeError("Unexpected nonfinite param during Pillar 4 rect_matrix commit")
                    mom_prop = mom_new_stk[idx_i].reshape_as(p).contiguous()
                    if st_ex is None:
                        with torch.inference_mode(False):
                            new_st = opt67._ATGParamState(self, step=int(next_step), momentum=mom_prop.detach().clone().contiguous())
                        self.state[p] = new_st
                    else:
                        mom_live = dict.__getitem__(st_ex, "momentum")
                        if (not mom_live.is_contiguous()) or mom_live.dtype != torch.float32 or mom_live.device != p.device:
                            with torch.inference_mode(False):
                                dict.__setitem__(st_ex, "momentum", mom_prop.detach().clone().contiguous())
                        else:
                            mom_live.copy_(mom_prop)
                        if not isinstance(st_ex, opt67._ATGParamState):
                            st_ex = opt67._ATGParamState(self, st_ex)
                            self.state[p] = st_ex
                        dict.__setitem__(st_ex, "step", int(next_step))
                    if getattr(self, "_batched_dispatcher", None) is not None:
                        self._batched_dispatcher._mark_external_step_override(p)
                tot_chk += bkt["d_chk"]
                tot_rst += bkt["d_rst"]
                if bkt["on_cad"]:
                    tot_ns += len(bkt["items"])
                else:
                    tot_off += len(bkt["items"])
                tot_bf16 += bkt["bf16_blocks"]
            self._guard_checks_host += tot_chk
            self._ns_steps_executed_host += tot_ns
            self._off_cadence_steps_host += tot_off
            self.guard_restarts += tot_rst
            if has_bf16_attr and tot_bf16 > 0:
                self._v70_bf16_ns_blocks += tot_bf16
        except Exception:
            for p_s, w_bak, had_st, st_s, st_items_bak in all_rollback_snaps:
                p_s.detach().copy_(w_bak)
                if not had_st:
                    self.state.pop(p_s, None)
                else:
                    assert st_s is not None and st_items_bak is not None
                    for k_cur in list(dict.keys(st_s)):
                        if k_cur not in st_items_bak:
                            dict.__delitem__(st_s, k_cur)
                    for k_b, v_b in st_items_bak.items():
                        cur_v = dict.get(st_s, k_b)
                        if (
                            isinstance(v_b, torch.Tensor)
                            and isinstance(cur_v, torch.Tensor)
                            and cur_v.shape == v_b.shape
                            and cur_v.dtype == v_b.dtype
                            and cur_v.device == v_b.device
                        ):
                            cur_v.copy_(v_b)
                        else:
                            dict.__setitem__(st_s, k_b, v_b)
                    self.state[p_s] = st_s
            for k_c, v_c in ctr_snap.items():
                if k_c in ("_guard_restart_dev", "_nonfinite_skips_dev"):
                    cur_d = getattr(self, k_c, None)
                    if v_c is None:
                        setattr(self, k_c, None)
                    elif isinstance(cur_d, torch.Tensor) and cur_d.shape == v_c.shape and cur_d.dtype == v_c.dtype and cur_d.device == v_c.device:
                        cur_d.copy_(v_c)
                    else:
                        setattr(self, k_c, v_c)
                else:
                    setattr(self, k_c, v_c)
            if has_bf16_attr:
                self._v70_bf16_ns_blocks = bf16_snap
            if disp_before is None:
                if hasattr(self, "_batched_dispatcher"):
                    self._batched_dispatcher = None
            elif disp_snap is not None:
                cur_dc = getattr(disp_before, "_device_counters", None)
                if isinstance(cur_dc, dict):
                    cur_dc.clear()
                    cur_dc.update(disp_snap["device_counters"])
                cur_ps = getattr(disp_before, "_param_step_dev", None)
                if isinstance(cur_ps, dict):
                    for k_ps in list(cur_ps.keys()):
                        if k_ps not in disp_snap["param_step_dev"]:
                            cur_ps.pop(k_ps, None)
                    for k_ps, v_ps in disp_snap["param_step_dev"].items():
                        t_cur = cur_ps.get(k_ps)
                        if isinstance(t_cur, torch.Tensor) and t_cur.shape == v_ps.shape and t_cur.dtype == v_ps.dtype and t_cur.device == v_ps.device:
                            t_cur.copy_(v_ps)
                        else:
                            cur_ps[k_ps] = v_ps
                if hasattr(disp_before, "_param_step_host_override"):
                    disp_before._param_step_host_override = disp_snap["param_step_host_override"]
                if hasattr(disp_before, "_dev_steps_ahead") and disp_snap["dev_steps_ahead"] is not None:
                    disp_before._dev_steps_ahead = disp_snap["dev_steps_ahead"]
                if hasattr(disp_before, "_cpu_live_restarts"):
                    disp_before._cpu_live_restarts = disp_snap["cpu_live_restarts"]
                if hasattr(disp_before, "_cpu_nonfinite_skips"):
                    disp_before._cpu_nonfinite_skips = disp_snap["cpu_nonfinite_skips"]
            raise
    return None


def _enable_v73_core_o6_internal(core_opt: Any, *, allow_cpu_hooks: bool = False) -> bool:
    """Attach Pillar 4 O6 fused hooks (`_guarded_matrix_direction`, `step`, matrix step & guard update) purely on `core_opt.__dict__` (zero global strong refs, B13!)."""
    if core_opt is None:
        return False
    atg_classes = _collect_sibling_classes("optim_chord_v67", V67_DIR, "benchmarks.v6_7_colab", "ChordATGOptim")
    if not atg_classes or not isinstance(core_opt, atg_classes):
        return False
    existing = core_opt.__dict__.get("_v70_mk_v73_opt_hooks")
    if isinstance(existing, dict):
        existing["allow_cpu_hooks"] = bool(allow_cpu_hooks)
        return True
    had_inst_dir = "_guarded_matrix_direction" in core_opt.__dict__
    prev_dir_in_dict = core_opt.__dict__.get("_guarded_matrix_direction")
    if had_inst_dir:
        orig_dir = prev_dir_in_dict
        orig_is_unbound = False
    else:
        orig_dir = getattr(type(core_opt), "_guarded_matrix_direction")
        orig_is_unbound = True
    had_inst_step = "step" in core_opt.__dict__
    prev_step_in_dict = core_opt.__dict__.get("step")
    if had_inst_step:
        orig_step = prev_step_in_dict
        orig_step_is_unbound = False
    else:
        orig_step = getattr(type(core_opt), "step")
        orig_step_is_unbound = True
    had_step_fn = "_v73_o6_matrix_step_fn" in core_opt.__dict__
    prev_step_fn = core_opt.__dict__.get("_v73_o6_matrix_step_fn")
    had_guard_fn = "_v73_o6_guard_update_fn" in core_opt.__dict__
    prev_guard_fn = core_opt.__dict__.get("_v73_o6_guard_update_fn")
    core_opt.__dict__["_v70_mk_v73_opt_hooks"] = {
        "had_inst_dir": bool(had_inst_dir),
        "prev_dir_in_dict": prev_dir_in_dict,
        "orig_guarded_dir": orig_dir,
        "orig_is_unbound": bool(orig_is_unbound),
        "installed_dir_fn": _hooked_v73_guarded_matrix_direction,
        "had_inst_step": bool(had_inst_step),
        "prev_step_in_dict": prev_step_in_dict,
        "orig_step": orig_step,
        "orig_step_is_unbound": bool(orig_step_is_unbound),
        "installed_step_method": _hooked_v73_core_step,
        "had_step_fn": bool(had_step_fn),
        "prev_step_fn": prev_step_fn,
        "installed_step_fn": v73_o6_matrix_step_fused_cuda,
        "had_guard_fn": bool(had_guard_fn),
        "prev_guard_fn": prev_guard_fn,
        "installed_guard_fn": v73_o6_post_ns_guard_update_fused_cuda,
        "allow_cpu_hooks": bool(allow_cpu_hooks),
        "calls": 0,
        "pre_ns_calls": 0,
        "higham_ip_calls": 0,
        "guard_update_calls": 0,
    }
    core_opt.__dict__["_guarded_matrix_direction"] = types.MethodType(_hooked_v73_guarded_matrix_direction, core_opt)
    core_opt.__dict__["step"] = types.MethodType(_hooked_v73_core_step, core_opt)
    core_opt.__dict__["_v73_o6_matrix_step_fn"] = v73_o6_matrix_step_fused_cuda
    core_opt.__dict__["_v73_o6_guard_update_fn"] = v73_o6_post_ns_guard_update_fused_cuda
    return True


def _disable_v73_core_o6_internal(core_opt: Any) -> int:
    """Cleanly and idempotently restore all Pillar 4 O6 hooks from `core_opt.__dict__`."""
    if core_opt is None:
        return 0
    hooks = core_opt.__dict__.pop("_v70_mk_v73_opt_hooks", None)
    if not isinstance(hooks, dict):
        return 0
    restored = 0
    cur_dir = core_opt.__dict__.get("_guarded_matrix_direction")
    if getattr(cur_dir, "__func__", None) is hooks["installed_dir_fn"]:
        if hooks["had_inst_dir"]:
            core_opt.__dict__["_guarded_matrix_direction"] = hooks["prev_dir_in_dict"]
        else:
            core_opt.__dict__.pop("_guarded_matrix_direction", None)
        restored += 1
    cur_step = core_opt.__dict__.get("step")
    if getattr(cur_step, "__func__", None) is hooks["installed_step_method"]:
        if hooks["had_inst_step"]:
            core_opt.__dict__["step"] = hooks["prev_step_in_dict"]
        else:
            core_opt.__dict__.pop("step", None)
        restored += 1
    if core_opt.__dict__.get("_v73_o6_matrix_step_fn") is hooks["installed_step_fn"]:
        if hooks["had_step_fn"]:
            core_opt.__dict__["_v73_o6_matrix_step_fn"] = hooks["prev_step_fn"]
        else:
            core_opt.__dict__.pop("_v73_o6_matrix_step_fn", None)
        restored += 1
    if core_opt.__dict__.get("_v73_o6_guard_update_fn") is hooks["installed_guard_fn"]:
        if hooks["had_guard_fn"]:
            core_opt.__dict__["_v73_o6_guard_update_fn"] = hooks["prev_guard_fn"]
        else:
            core_opt.__dict__.pop("_v73_o6_guard_update_fn", None)
        restored += 1
    return restored


# ---- Opt-in v7.3 Register-Resident Model Hook Forward Functions ----

def _hooked_v73_trace_root_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
    """Container-level trace bypass so model/block/sublayer `return_trace=True` bypasses ALL hooked `RMSNormV70`s."""
    hooks = self.__dict__.get("_v70_mk_hooks")
    if kwargs.get("return_trace", False):
        return _call_orig_forward_with_trace_bypass(self, hooks, *args, **kwargs)
    return _call_orig_forward(self, hooks, *args, **kwargs)

def _hooked_v73_swiglu_forward(
    self: nn.Module,
    x: torch.Tensor,
    *,
    return_trace: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    hooks = self.__dict__.get("_v70_mk_hooks")
    if return_trace:
        return _call_orig_forward_with_trace_bypass(self, hooks, x, return_trace=True)
    if _in_trace_bypass() or (not x.is_cuda) or x.dtype == torch.float64 or (not megakernel_available()):
        return _call_orig_forward(self, hooks, x, return_trace=False)
    gate = self.gate_proj(x)  # type: ignore[operator]
    up = self.up_proj(x)  # type: ignore[operator]
    if gate.dtype != up.dtype or gate.dtype == torch.float64:
        return self.down_proj(F.silu(gate) * up)  # type: ignore[operator]
    act = v73_swiglu_act_cuda(gate, up)
    return self.down_proj(act)  # type: ignore[operator]


def _hooked_v73_rmsnorm_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    hooks = self.__dict__.get("_v70_mk_hooks")
    w = getattr(self, "weight", None)
    if (
        _in_trace_bypass()
        or (not x.is_cuda)
        or x.dtype == torch.float64
        or (w is not None and w.dtype == torch.float64)
        or (not megakernel_available())
    ):
        return _call_orig_forward(self, hooks, x)
    return v73_res_rmsnorm_cuda(x, None, w, eps=float(self.eps), unit_offset=bool(self.unit_offset))  # type: ignore[arg-type,return-value]


def _hooked_v73_qwen_delta_wy_forward(
    self: nn.Module,
    x: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    return_trace: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    hooks = self.__dict__.get("_v70_mk_hooks")
    if return_trace:
        return _call_orig_forward_with_trace_bypass(self, hooks, x, doc_ids=doc_ids, return_trace=True)
    bsz, seqlen, _ = x.shape
    if (
        _in_trace_bypass()
        or (not x.is_cuda)
        or seqlen == 0
        or x.dtype == torch.float64
        or self.in_proj_a.weight.dtype == torch.float64  # type: ignore[union-attr]
        or self.conv1d.weight.dtype == torch.float64  # type: ignore[union-attr]
        or self.A_log.dtype == torch.float64  # type: ignore[union-attr]
        or self.norm.weight.dtype == torch.float64  # type: ignore[union-attr]
        or int(self.head_k_dim) > 128  # type: ignore[arg-type]
        or (bsz * int(self.num_v_heads)) > 65535  # type: ignore[arg-type]
        or (not megakernel_available())
    ):
        return _call_orig_forward(self, hooks, x, doc_ids=doc_ids, return_trace=False)
    qkv_pre = self.in_proj_qkv(x)  # type: ignore[operator]
    z = self.in_proj_z(x).view(bsz, seqlen, self.num_v_heads, self.head_v_dim)  # type: ignore[operator]
    if qkv_pre.dtype == torch.float64 or z.dtype != qkv_pre.dtype:
        return _call_orig_forward(self, hooks, x, doc_ids=doc_ids, return_trace=False)
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xw = x.to(dtype=torch.float32)
        a_proj = F.linear(
            xw,
            self.in_proj_a.weight.to(device=x.device, dtype=torch.float32),  # type: ignore[union-attr]
            None if self.in_proj_a.bias is None else self.in_proj_a.bias.to(device=x.device, dtype=torch.float32),  # type: ignore[union-attr]
        )
        b_proj = F.linear(
            xw,
            self.in_proj_b.weight.to(device=x.device, dtype=torch.float32),  # type: ignore[union-attr]
            None if self.in_proj_b.bias is None else self.in_proj_b.bias.to(device=x.device, dtype=torch.float32),  # type: ignore[union-attr]
        )
    normed = v73_gated_deltanet_chunk_wy_cuda(
        qkv_pre,
        self.conv1d.weight,  # type: ignore[union-attr]
        self.conv1d.bias,  # type: ignore[union-attr]
        a_proj,
        b_proj,
        self.A_log,  # type: ignore[arg-type]
        self.dt_bias,  # type: ignore[arg-type]
        num_k_heads=int(self.num_k_heads),  # type: ignore[arg-type]
        num_v_heads=int(self.num_v_heads),  # type: ignore[arg-type]
        head_k_dim=int(self.head_k_dim),  # type: ignore[arg-type]
        head_v_dim=int(self.head_v_dim),  # type: ignore[arg-type]
        z=z,
        norm_weight=self.norm.weight,  # type: ignore[union-attr]
        rms_norm_eps=float(self.norm.eps),  # type: ignore[union-attr]
        norm_unit_offset=bool(self.norm.unit_offset),  # type: ignore[union-attr]
        doc_ids=doc_ids,
        return_final_state=False,
    )
    assert isinstance(normed, torch.Tensor)
    return self.out_proj(normed.reshape(bsz, seqlen, self.value_dim))  # type: ignore[operator]


def _hooked_v73_paged_secant_attn_forward(
    self: nn.Module,
    x: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    mode: str | None = None,
    return_trace: bool = False,
    _need_cert: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    hooks = self.__dict__.get("_v70_mk_hooks")
    if return_trace or _need_cert:
        return _call_orig_forward_with_trace_bypass(
            self, hooks, x, doc_ids=doc_ids, positions=positions, mode=mode,
            return_trace=bool(return_trace), _need_cert=bool(_need_cert),
        )
    use_mode = str(self.default_mode if mode is None else mode)
    bsz, seqlen, _ = x.shape
    qw_p = getattr(self.q_norm, "weight", None)
    kw_p = getattr(self.k_norm, "weight", None)
    if (
        _in_trace_bypass()
        or use_mode != "paged_secant"
        or getattr(self, "page_open_tol", None) is not None
        or (not x.is_cuda)
        or seqlen == 0
        or x.dtype == torch.float64
        or (qw_p is not None and qw_p.dtype == torch.float64)
        or (kw_p is not None and kw_p.dtype == torch.float64)
        or int(self.head_dim) > 256  # type: ignore[arg-type]
        or (bsz * int(self.num_q_heads)) > 65535  # type: ignore[arg-type]
        or (not megakernel_available())
    ):
        return _call_orig_forward(
            self, hooks, x, doc_ids=doc_ids, positions=positions, mode=mode,
            return_trace=False, _need_cert=_need_cert,
        )
    qg = self.q_proj(x).view(bsz, seqlen, self.num_q_heads, self.head_dim * 2)  # type: ignore[operator]
    q_raw, gate = torch.chunk(qg, 2, dim=-1)
    k_raw = self.k_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim)  # type: ignore[operator]
    v_raw = self.v_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim)  # type: ignore[operator]
    if q_raw.dtype == torch.float64 or not (q_raw.dtype == k_raw.dtype == v_raw.dtype == gate.dtype):
        return _call_orig_forward(
            self, hooks, x, doc_ids=doc_ids, positions=positions, mode=mode,
            return_trace=False, _need_cert=_need_cert,
        )
    q = v73_qk_norm_partial_rope_cuda(
        q_raw, qw_p,
        rotary_dim=int(self.rotary_dim), rope_theta=float(self.rope_theta),  # type: ignore[arg-type]
        eps=float(self.q_norm.eps), unit_offset=bool(self.q_norm.unit_offset), positions=positions,  # type: ignore[union-attr]
    )
    k = v73_qk_norm_partial_rope_cuda(
        k_raw, kw_p,
        rotary_dim=int(self.rotary_dim), rope_theta=float(self.rope_theta),  # type: ignore[arg-type]
        eps=float(self.k_norm.eps), unit_offset=bool(self.k_norm.unit_offset), positions=positions,  # type: ignore[union-attr]
    )
    gated = v73_paged_secant_flash_cuda(
        q, k, v_raw,
        window_size=int(self.window_size), page_size=int(self.page_size), secant_rank=int(self.secant_rank),  # type: ignore[arg-type]
        gate=gate, doc_ids=doc_ids,
    )
    out = self.o_proj(gated.reshape(bsz, seqlen, int(self.num_q_heads) * int(self.head_dim)))  # type: ignore[operator,arg-type]
    return out, {"mode": "paged_secant"}

def _hooked_v73_rmsnorm_gated_forward(self: nn.Module, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    hooks = self.__dict__.get("_v70_mk_hooks")
    w = getattr(self, "weight", None)
    if (
        _in_trace_bypass()
        or (not x.is_cuda)
        or x.dtype == torch.float64
        or z.dtype != x.dtype
        or w is None
        or w.dtype == torch.float64
        or (not megakernel_available())
    ):
        return _call_orig_forward(self, hooks, x, z)
    return v73_rmsnorm_gated_cuda(x, z, w, eps=float(self.eps), unit_offset=bool(self.unit_offset))  # type: ignore[arg-type]



def enable_chord_v70_megakernel(
    model: nn.Module,
    optimizer: Any | None = None,
    *,
    fast_train: bool = True,
    compile_extension: bool = True,
    enable_delta: bool = True,
    enable_conv: bool = True,
    enable_rmsnorm_gated: bool = True,
    enable_v73_register_fusion: bool = False,
    allow_cpu_hooks: bool = False,
) -> dict[str, Any]:
    """Transactionally and idempotently enable Chord v7.0 / opt-in v7.3 SM 89+SM 75 megakernels on `model` and `optimizer`.

    - Zero global strong references: all hook metadata lives solely in module/optimizer `__dict__`.
    - Matches both bare and package-qualified module imports (closes B7).
    - Safe on both `ChordV70Model` and `QwenHybridTeacher`.
    - `enable_v73_register_fusion=False` (default) preserves 100% legacy v7.0 hook behavior.
    - When `enable_v73_register_fusion=True`, additionally hooks `SwiGLUFFNV70`, `RMSNormV70`,
      `PositiveNullAnchorPagedAttentionV70` (Flash `paged_secant` + QK-Norm+Partial-RoPE on `tol=None`),
      `RMSNormGatedV70` (v7.3 BF16/FP16/FP32 register-resident), and upgrades `QwenGatedDeltaNetMixer`
      to the end-to-end fused Chunkwise-WY (`C=16`) kernel.
    - Hooked layers bypass child hooks and fall back to exact reference when `return_trace=True`,
      `_need_cert=True`, or CPU/FP64.
    """
    has_cuda = bool(torch.cuda.is_available())
    ext_loaded = False
    if has_cuda and compile_extension:
        ext_loaded = build_v70_cuda_extension(strict=False) is not None
    elif has_cuda:
        ext_loaded = _V70_EXT is not None

    info: dict[str, Any] = {
        "cuda_available": has_cuda,
        "extension_loaded": ext_loaded,
        "extension_error": _V70_EXT_ERROR,
        "fast_train": bool(fast_train),
        "v73_register_fusion_enabled": bool(enable_v73_register_fusion),
        "delta_banks_hooked": 0,
        "qwen_delta_hooked": 0,
        "v73_qwen_delta_wy_hooked": 0,
        "conj_convs_hooked": 0,
        "rmsnorm_gated_hooked": 0,
        "v73_swiglu_hooked": 0,
        "v73_rmsnorm_hooked": 0,
        "v73_paged_secant_hooked": 0,
        "v73_trace_roots_hooked": 0,
        "v73_o6_fused_attached": False,
        "vocab_o6_attached": False,
        "core_o6_attached": False,
        "core_o6_error": None,
    }

    should_hook_model = (has_cuda and (ext_loaded or not compile_extension)) or bool(allow_cpu_hooks)
    if not should_hook_model:
        return info

    delta_bank_cls = _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "ChordV70DeltaBank")
    qwen_delta_cls = _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "QwenGatedDeltaNetMixer")
    conj_conv_cls = _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "SegConjConv4SiLU")
    rmsnorm_gated_cls = _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "RMSNormGatedV70")
    swiglu_cls = _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "SwiGLUFFNV70") if enable_v73_register_fusion else ()
    rmsnorm_cls = _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "RMSNormV70") if enable_v73_register_fusion else ()
    paged_attn_cls = _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "PositiveNullAnchorPagedAttentionV70") if enable_v73_register_fusion else ()
    trace_root_cls: tuple[type, ...] = ()
    if enable_v73_register_fusion:
        for _cname in (
            "ChordV70Model", "QwenHybridTeacher", "ChordV70MacroBlock", "QwenHybridTeacherBlock",
            "ChordV70DeltaSubLayer", "ChordV70AttnSubLayer", "QwenDeltaSubLayer", "QwenAttnSubLayer",
        ):
            trace_root_cls = trace_root_cls + _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", _cname)
    v73_all_wrappers = (
        _hooked_v73_swiglu_forward,
        _hooked_v73_rmsnorm_forward,
        _hooked_v73_paged_secant_attn_forward,
        _hooked_v73_trace_root_forward,
        _hooked_v73_qwen_delta_wy_forward,
        _hooked_v73_rmsnorm_gated_forward,
    )
    try:
        for mod in model.modules():
            existing_h = mod.__dict__.get("_v70_mk_hooks")
            if isinstance(existing_h, dict):
                wf = existing_h.get("wrapper_fn")
                if (not enable_v73_register_fusion) and (wf in v73_all_wrappers):
                    _restore_instance_forward(mod)
                elif (not enable_delta) and wf in (_hooked_delta_bank_forward, _hooked_qwen_delta_forward, _hooked_v73_qwen_delta_wy_forward):
                    _restore_instance_forward(mod)
                elif (not enable_conv) and wf is _hooked_conj4_forward:
                    _restore_instance_forward(mod)
                elif (not enable_rmsnorm_gated) and wf in (_hooked_rmsnorm_gated_forward, _hooked_v73_rmsnorm_gated_forward):
                    _restore_instance_forward(mod)
            if enable_delta and delta_bank_cls and isinstance(mod, delta_bank_cls):
                _install_instance_forward(mod, _hooked_delta_bank_forward)
                info["delta_banks_hooked"] += 1
            elif enable_delta and qwen_delta_cls and isinstance(mod, qwen_delta_cls):
                if enable_v73_register_fusion:
                    _install_instance_forward(mod, _hooked_v73_qwen_delta_wy_forward)
                    info["v73_qwen_delta_wy_hooked"] += 1
                else:
                    _install_instance_forward(mod, _hooked_qwen_delta_forward)
                    info["qwen_delta_hooked"] += 1
            elif enable_conv and conj_conv_cls and isinstance(mod, conj_conv_cls):
                _install_instance_forward(mod, _hooked_conj4_forward)
                info["conj_convs_hooked"] += 1
            elif enable_rmsnorm_gated and rmsnorm_gated_cls and isinstance(mod, rmsnorm_gated_cls):
                _install_instance_forward(
                    mod,
                    _hooked_v73_rmsnorm_gated_forward if enable_v73_register_fusion else _hooked_rmsnorm_gated_forward,
                )
                info["rmsnorm_gated_hooked"] += 1
            elif enable_v73_register_fusion and swiglu_cls and isinstance(mod, swiglu_cls):
                _install_instance_forward(mod, _hooked_v73_swiglu_forward)
                info["v73_swiglu_hooked"] += 1
            elif enable_v73_register_fusion and rmsnorm_cls and isinstance(mod, rmsnorm_cls):
                _install_instance_forward(mod, _hooked_v73_rmsnorm_forward)
                info["v73_rmsnorm_hooked"] += 1
            elif enable_v73_register_fusion and paged_attn_cls and isinstance(mod, paged_attn_cls):
                _install_instance_forward(mod, _hooked_v73_paged_secant_attn_forward)
                info["v73_paged_secant_hooked"] += 1
            elif enable_v73_register_fusion and trace_root_cls and isinstance(mod, trace_root_cls):
                _install_instance_forward(mod, _hooked_v73_trace_root_forward)
                info["v73_trace_roots_hooked"] += 1

        if optimizer is not None:
            if hasattr(optimizer, "_vocab_chunk_backend_fn"):
                opt_hooks = optimizer.__dict__.get("_v70_mk_opt_hooks")
                if opt_hooks is None:
                    opt_hooks = {
                        "prev_vocab_backend": getattr(optimizer, "_vocab_chunk_backend_fn"),
                        "installed_vocab_backend": v70_chunked_vocab_o6_step_cuda,
                    }
                    optimizer.__dict__["_v70_mk_opt_hooks"] = opt_hooks
                optimizer._vocab_chunk_backend_fn = v70_chunked_vocab_o6_step_cuda
                info["vocab_o6_attached"] = True

            core_opt = getattr(optimizer, "core_opt", None)
            target_core = core_opt if core_opt is not None else optimizer
            core_ok, core_err = _enable_v67_core_o6_internal(
                target_core,
                fast_train=fast_train,
                compile_extension=compile_extension,
                require_cuda_params=True,
            )
            info["core_o6_attached"] = bool(core_ok)
            info["core_o6_error"] = core_err
            if enable_v73_register_fusion:
                info["v73_o6_fused_attached"] = _enable_v73_core_o6_internal(
                    target_core, allow_cpu_hooks=bool(allow_cpu_hooks)
                )
            else:
                _disable_v73_core_o6_internal(target_core)
    except Exception:
        disable_chord_v70_megakernel(model, optimizer)
        raise

    return info


def disable_chord_v70_megakernel(model: nn.Module | None, optimizer: Any | None = None) -> int:
    """Cleanly and idempotently remove all v7.0 / v7.3 megakernel hooks from `model` and `optimizer`."""
    restored = 0
    if model is not None:
        for mod in model.modules():
            if _restore_instance_forward(mod):
                restored += 1

    if optimizer is not None:
        opt_hooks = optimizer.__dict__.pop("_v70_mk_opt_hooks", None)
        if isinstance(opt_hooks, dict):
            if getattr(optimizer, "_vocab_chunk_backend_fn", None) is opt_hooks["installed_vocab_backend"]:
                optimizer._vocab_chunk_backend_fn = opt_hooks["prev_vocab_backend"]
                restored += 1
        core_opt = getattr(optimizer, "core_opt", None)
        target_core = core_opt if core_opt is not None else optimizer
        restored += _disable_v73_core_o6_internal(target_core)
        restored += disable_v67_core_o6_megakernel(target_core)
    return restored


# ============================================================================
# SECTION 5: Comprehensive Offline SM 7.5 + CPU/Parity/Gradcheck Self-Test
# ============================================================================

def _self_test_family_a() -> dict[str, Any]:
    torch.manual_seed(7001)
    max_err_a = 0.0
    for dt, tol in ((torch.float64, 1e-11), (torch.float32, 1e-4)):
        b, m_out, a_mid, m_in, a_out, a_in = 6, 19, 5, 23, 7, 9
        b3_g = torch.randn(b, m_out, a_mid, dtype=dt)
        b1_s = torch.randn(b, a_mid, m_in, dtype=dt)
        x_var = torch.randn(a_mid, b, b, dtype=dt)
        cs = torch.rand(a_mid, b, b, dtype=dt) + 0.25
        u_mat = torch.randn(m_out, m_in, dtype=dt)

        # 1. B2 matvec & rmatvec parity + exact adjoint <Ax, u> == <x, A^T u>
        y, y_nsq = v70_clos3_lsqr_matvec_cuda(b3_g, b1_s, x_var, col_scale=cs, return_norm_sq=True)
        y_ref = torch.einsum("ids,sij,jsn->dn", b3_g, x_var * cs, b1_s)
        e1 = float((y - y_ref).abs().max().item())
        assert e1 <= tol, f"B2 matvec err {e1} > {tol}"
        assert abs(float(y_nsq.item()) - float((y_ref.double() ** 2).sum().item())) <= tol * 100.0

        r, r_nsq = v70_clos3_lsqr_rmatvec_cuda(b3_g, b1_s, u_mat, col_scale=cs, return_norm_sq=True)
        r_ref = torch.einsum("ids,dn,jsn->sij", b3_g, u_mat, b1_s) * cs
        e2 = float((r - r_ref).abs().max().item())
        assert e2 <= tol, f"B2 rmatvec err {e2} > {tol}"
        assert abs(float(r_nsq.item()) - float((r_ref.double() ** 2).sum().item())) <= tol * 100.0
        lhs_adj = float((y.double() * u_mat.double()).sum().item())
        rhs_adj = float((x_var.double() * r.double()).sum().item())
        assert abs(lhs_adj - rhs_adj) <= tol * max(1.0, abs(lhs_adj)), f"B2 adjoint mismatch: {lhs_adj} vs {rhs_adj}"

        # 2. B3 matvec & rmatvec parity + exact adjoint
        gl_blk = torch.randn(m_out, b, a_out, dtype=dt)
        y_s = torch.randn(b, a_mid, m_in, dtype=dt)
        x_b3 = torch.randn(b, a_out, a_mid, dtype=dt)
        yb3 = v70_clos3_b3_lsqr_matvec_cuda(gl_blk, y_s, x_b3)
        yb3_ref = torch.einsum("dip,ips,isn->dn", gl_blk, x_b3, y_s)
        e3 = float((yb3 - yb3_ref).abs().max().item())
        assert e3 <= tol, f"B3 matvec err {e3} > {tol}"
        rb3 = v70_clos3_b3_lsqr_rmatvec_cuda(gl_blk, y_s, u_mat)
        rb3_ref = torch.einsum("dip,dn,isn->ips", gl_blk, u_mat, y_s)
        e4 = float((rb3 - rb3_ref).abs().max().item())
        assert e4 <= tol, f"B3 rmatvec err {e4} > {tol}"
        lhs_b3 = float((yb3.double() * u_mat.double()).sum().item())
        rhs_b3 = float((x_b3.double() * rb3.double()).sum().item())
        assert abs(lhs_b3 - rhs_b3) <= tol * max(1.0, abs(lhs_b3)), f"B3 adjoint mismatch: {lhs_b3} vs {rhs_b3}"

        # 3. Clos-3 reconstruct_err (unweighted & weighted)
        b1 = torch.randn(b, a_mid, a_in, dtype=dt)
        b2 = torch.randn(a_mid, b, b, dtype=dt)
        b3 = torch.randn(b, a_out, a_mid, dtype=dt)
        w_tgt = torch.randn(b * a_out, b * a_in, dtype=dt)
        c_ref = torch.einsum("ips,sij,jsq->ipjq", b3, b2, b1).reshape(b * a_out, b * a_in)
        err_unw, c_got = v70_clos3_reconstruct_err_cuda(b1, b2, b3, w_tgt, return_dense=True)
        err_unw_ref = float(((c_ref.double() - w_tgt.double()) ** 2).sum().item())
        assert abs(err_unw - err_unw_ref) <= tol * max(1.0, err_unw_ref)
        assert float((c_got - c_ref).abs().max().item()) <= tol

        gl = torch.randn(m_out, b * a_out, dtype=dt)
        sr = torch.randn(b * a_in, m_in, dtype=dt)
        err_w = v70_clos3_reconstruct_err_cuda(b1, b2, b3, w_tgt, gl, sr)
        diff_w = gl.double() @ (c_ref.double() - w_tgt.double()) @ sr.double()
        err_w_ref = float((diff_w * diff_w).sum().item())
        assert abs(float(err_w) - err_w_ref) <= tol * max(1.0, err_w_ref)

        # 4. SwiGLU conflict Gram (symmetric zero-diag + rectangular + degree)
        g_a = F.normalize(torch.randn(21, 37, dtype=dt), dim=-1)
        g_b = F.normalize(torch.randn(17, 37, dtype=dt), dim=-1)
        cos_s, mask_s, deg_s = v70_swiglu_conflict_gram_cuda(g_a, conflict_tol=-1e-6, return_deg=True)
        cos_s_ref = (g_a.double() @ g_a.double().T).to(dtype=dt)
        assert float((cos_s - cos_s_ref).abs().max().item()) <= tol
        assert not bool(mask_s.diag().any().item()), "Symmetric conflict_mask diagonal must be False"
        assert torch.equal(deg_s, mask_s.to(torch.int32).sum(dim=1))

        cos_r, mask_r = v70_swiglu_conflict_gram_cuda(g_a, g_b, conflict_tol=-1e-6)
        assert cos_r.shape == (21, 17) and mask_r.dtype == torch.bool
        assert torch.equal(mask_r, (g_a.double() @ g_b.double().T) < -1e-6)

        max_err_a = max(max_err_a, e1, e2, e3, e4)
    return {"family_a_ok": True, "max_abs_err": max_err_a}


def _self_test_family_b() -> dict[str, Any]:
    mb70 = _import_sibling("chord_v70_macroblock", V70_DIR)
    pilot70 = _import_sibling("pilot_qwen35_0p8b_v70", V70_DIR)
    torch.manual_seed(7002)

    # 1. Delta post-read parity vs `run_gated_delta_recurrence` (asymmetric r_k != r_v, GQA H_v > H_k, doc_ids)
    B, T, H_k, H_v, r_k, r_v = 2, 7, 2, 4, 5, 6
    q = torch.randn(B, T, H_k, r_k, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, T, H_k, r_k, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, T, H_v, r_v, dtype=torch.float64, requires_grad=True)
    a = torch.sigmoid(torch.randn(B, T, H_v, dtype=torch.float64)).detach().requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, T, H_v, dtype=torch.float64)).detach().requires_grad_(True)
    doc_ids = torch.tensor([[0, 0, 1, 1, 1, 0, 0], [3, 4, 4, 4, 5, 5, 5]], dtype=torch.long)

    out_mk, sfin_mk = v70_delta_postread_cuda(q, k, v, a, beta, doc_ids=doc_ids, return_final_state=True)
    out_ref, sfin_ref, _ = mb70.run_gated_delta_recurrence(q, k, v, a, beta, doc_ids=doc_ids)
    delta_err = float((out_mk - out_ref).abs().max().item())
    sfin_err = float((sfin_mk - sfin_ref).abs().max().item())
    assert delta_err <= 1e-12 and sfin_err <= 1e-12, f"Delta parity drift: {delta_err}, {sfin_err}"

    assert torch.autograd.gradcheck(
        lambda q_, k_, v_, a_, b_: v70_delta_postread_cuda(q_, k_, v_, a_, b_, doc_ids=doc_ids, return_final_state=True),
        (q, k, v, a, beta),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    ), "Delta post-read gradcheck failed"

    # 2. SegConjConv4SiLU parity + cancellation-free negative regime + B8 m3==0 invariance & live m3.grad + gradcheck
    conv = mb70.SegConjConv4SiLU(channels=6, kernel_size=4).double()
    with torch.no_grad():
        conv.w_a.copy_(torch.randn_like(conv.w_a) * 0.3)
        conv.w_b.copy_(torch.randn_like(conv.w_b) * 0.3)
        conv.w_c.copy_(torch.randn_like(conv.w_c) * 0.3)
        conv.b_a.copy_(torch.randn_like(conv.b_a) * 0.2)
        conv.b_b.fill_(-10.0)  # Deep negative cancellation regime!
        conv.b_c.copy_(torch.randn_like(conv.b_c) * 0.2)
        conv.m2.fill_(1.0)
        conv.m3.zero_()
    xc = torch.randn(B, T, 6, dtype=torch.float64, requires_grad=True)
    yc_mk = v70_conj4_silu_cuda(xc, conv.w_a, conv.w_b, conv.w_c, conv.b_a, conv.b_b, conv.b_c, conv.m2, conv.m3, doc_ids=doc_ids)
    yc_ref = conv(xc, doc_ids=doc_ids)
    conj_err = float((yc_mk - yc_ref).abs().max().item())
    assert conj_err <= 1e-12 and bool(torch.isfinite(yc_mk).all().item())
    # Verify Step-1 live m3.grad AND bit-exact m3==0 invariance when w_c/b_c change (B8!)
    with torch.no_grad():
        yc_zero_c = v70_conj4_silu_cuda(
            xc, conv.w_a, conv.w_b, torch.zeros_like(conv.w_c),
            conv.b_a, conv.b_b, torch.zeros_like(conv.b_c), conv.m2, conv.m3, doc_ids=doc_ids,
        )
        assert float((yc_mk.detach() - yc_zero_c).abs().max().item()) == 0.0, "m3==0 output changed with w_c/b_c (B8)!"
    yc_mk.square().sum().backward()
    assert conv.m3.grad is not None and float(conv.m3.grad.abs().min().item()) > 0.0, "m3.grad must be live at Step 1 (B8)"
    conv.zero_grad()
    xc2 = xc.detach().clone().requires_grad_(True)
    with torch.no_grad():
        conv.b_b.copy_(torch.randn_like(conv.b_b) * 0.5)
        conv.m3.copy_(torch.randn_like(conv.m3) * 0.3)
    assert torch.autograd.gradcheck(
        lambda x_, wa_, wb_, wc_, ba_, bb_, bc_, m2_, m3_: v70_conj4_silu_cuda(
            x_, wa_, wb_, wc_, ba_, bb_, bc_, m2_, m3_, doc_ids=doc_ids
        ),
        (xc2, conv.w_a, conv.w_b, conv.w_c, conv.b_a, conv.b_b, conv.b_c, conv.m2, conv.m3),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    ), "Conj4SiLU gradcheck failed"

    # 3. RMSNormGatedV70 parity (`unit_offset=False/True`, overflow-safe 50000->22000 FP16, gradcheck)
    for uo in (False, True):
        rm = mb70.RMSNormGatedV70(8, eps=1e-6, unit_offset=uo).double()
        with torch.no_grad():
            rm.weight.copy_(torch.randn(8, dtype=torch.float64) * 0.5)
        xr = torch.randn(3, 5, 8, dtype=torch.float64, requires_grad=True)
        zr = torch.randn(3, 5, 8, dtype=torch.float64, requires_grad=True)
        yr_mk = v70_rmsnorm_gated_cuda(xr, zr, rm.weight, eps=1e-6, unit_offset=uo)
        yr_ref = rm(xr, zr)
        assert float((yr_mk - yr_ref).abs().max().item()) <= 1e-12
        assert torch.autograd.gradcheck(
            lambda x_, z_, w_: v70_rmsnorm_gated_cuda(x_, z_, w_, eps=1e-6, unit_offset=uo),
            (xr, zr, rm.weight),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        ), f"RMSNormGated gradcheck failed (unit_offset={uo})"

    # Overflow-safe mixed-dtype FP16 test (`50000 -> ~22000` finite!) + exact B5 FP16/BF16 parity (fwd & bwd!)
    x_big = torch.zeros(2, 16, dtype=torch.float16)
    x_big[:, 0] = 50000.0
    z_big = torch.full((2, 16), 5500.0, dtype=torch.float16)
    w_f32 = torch.ones(16, dtype=torch.float32)
    y_big = v70_rmsnorm_gated_cuda(x_big, z_big, w_f32, eps=1e-6, unit_offset=False)
    assert y_big.dtype == torch.float16 and bool(torch.isfinite(y_big).all().item())
    assert abs(float(y_big[0, 0].item()) - 22000.0) < 64.0

    for x_dt, w_dt, uo in (
        (torch.float16, torch.float32, False),
        (torch.float16, torch.float16, False),
        (torch.float16, torch.float32, True),
        (torch.bfloat16, torch.float32, False),
        (torch.bfloat16, torch.bfloat16, False),
    ):
        rm_b5 = mb70.RMSNormGatedV70(16, eps=1e-6, unit_offset=uo).to(dtype=w_dt)
        with torch.no_grad():
            rm_b5.weight.copy_(torch.randn(16, dtype=torch.float32).to(dtype=w_dt))
        x_a = torch.randn(4, 16, dtype=x_dt, requires_grad=True)
        z_a = torch.randn(4, 16, dtype=x_dt, requires_grad=True)
        x_b = x_a.detach().clone().requires_grad_(True)
        z_b = z_a.detach().clone().requires_grad_(True)
        w_b = rm_b5.weight.detach().clone().requires_grad_(True)
        y_a = rm_b5(x_a, z_a)
        y_b = v70_rmsnorm_gated_cuda(x_b, z_b, w_b, eps=1e-6, unit_offset=uo)
        assert torch.equal(y_a, y_b), f"B5 RMSNormGated fwd mismatch for x={x_dt}, w={w_dt}, uo={uo}"
        g_up = torch.randn_like(y_a)
        y_a.backward(g_up)
        y_b.backward(g_up)
        assert torch.equal(x_a.grad, x_b.grad) and torch.equal(z_a.grad, z_b.grad) and torch.equal(rm_b5.weight.grad, w_b.grad), (
            f"B5 RMSNormGated bwd mismatch for x={x_dt}, w={w_dt}, uo={uo}"
        )

    # 4. Chunked Vocab O6 parity vs `ChunkedVocabO6Optimizer._eval_vocab_chunk`, commit=False/True, nonfinite abort, box clamp
    p_orig = torch.randn(12, 16, dtype=torch.float32)
    g_raw = torch.randn(12, 16, dtype=torch.float32)
    # Force some alignment-guard restarts by opposing momentum on rows 0..3
    m_orig = torch.randn(12, 16, dtype=torch.float32)
    m_orig[:4] = -5.0 * g_raw[:4]

    p_ref_param = nn.Parameter(p_orig.clone())
    opt_ref = pilot70.ChunkedVocabO6Optimizer(
        [{"params": [p_ref_param], "kind": "vocab_row", "lr": 1e-2, "weight_decay": 0.05, "base_wd": 0.05, "box_bounds": (-2.0, 2.0)}],
        lr=1e-2,
        weight_decay=0.05,
        rms_floor=1e-3,
        guard_gamma=0.25,
        fast_mode=False,
        vocab_row_chunk=5,
    )
    vg = opt_ref.vocab_groups[0]
    r_star, frob_floor, box_lo, box_hi = opt_ref._vocab_group_step_scalars(p_ref_param, vg)
    p_ref_prop, m_ref_new, _chk, rst_ref, ok_ref = opt_ref._eval_vocab_chunk(
        p_orig, g_raw, m_orig,
        kind="vocab_row", lr=1e-2, wd=0.05, beta=0.9, eps=1e-12, nesterov=True,
        emb_lr_scale=2.0, head_logit_scale=256.0, rms_floor=1e-3, guard_gamma=0.25, box_bounds=(-2.0, 2.0),
    )
    assert ok_ref and rst_ref > 0

    # Phase 1: commit=False MUST leave p and mom untouched while counting exact restarts
    p_mk = p_orig.clone()
    m_mk = m_orig.clone()
    st_dry = v70_chunked_vocab_o6_step_cuda(
        p_mk, g_raw, m_mk,
        lr=1e-2, wd=0.05, beta=0.9, eps=1e-12, nesterov=True,
        r_star=r_star, frob_floor=frob_floor, guard_gamma=0.25,
        box_lo=box_lo, box_hi=box_hi, commit=False,
    )
    assert torch.equal(p_mk, p_orig) and torch.equal(m_mk, m_orig), "commit=False modified tensors!"
    assert int(st_dry[0].item()) == 0 and int(st_dry[1].item()) == rst_ref

    # Phase 2: commit=True MUST match `_eval_vocab_chunk` identically!
    st_cmt = v70_chunked_vocab_o6_step_cuda(
        p_mk, g_raw, m_mk,
        lr=1e-2, wd=0.05, beta=0.9, eps=1e-12, nesterov=True,
        r_star=r_star, frob_floor=frob_floor, guard_gamma=0.25,
        box_lo=box_lo, box_hi=box_hi, commit=True,
    )
    assert int(st_cmt[0].item()) == 0 and int(st_cmt[1].item()) == rst_ref
    assert float((p_mk - p_ref_prop).abs().max().item()) == 0.0
    assert float((m_mk - m_ref_new).abs().max().item()) == 0.0

    # Nonfinite row detection on commit=False leaves p/mom clean and reports bad_count > 0
    g_nan = g_raw.clone()
    g_nan[2, 3] = float("nan")
    p_nan = p_orig.clone()
    m_nan = m_orig.clone()
    st_nan = v70_chunked_vocab_o6_step_cuda(
        p_nan, g_nan, m_nan,
        lr=1e-2, wd=0.05, beta=0.9, eps=1e-12, nesterov=True,
        r_star=r_star, frob_floor=frob_floor, guard_gamma=0.25,
        box_bounds=(-2.0, 2.0), dry_run=True,
    )
    assert int(st_nan[0].item()) == 1 and torch.equal(p_nan, p_orig) and torch.equal(m_nan, m_orig)

    # Multi-chunk stats_out accumulation + FP16/BF16 grad dtype + overlap guard on commit=True
    st_acc = torch.zeros(2, dtype=torch.int32)
    for r0 in (0, 6):
        v70_chunked_vocab_o6_step_cuda(
            p_orig[r0 : r0 + 6], g_raw[r0 : r0 + 6].to(torch.float16), m_orig[r0 : r0 + 6],
            lr=1e-2, wd=0.05, beta=0.9, eps=1e-12, nesterov=True,
            r_star=r_star, frob_floor=frob_floor, guard_gamma=0.25,
            box_lo=box_lo, box_hi=box_hi, commit=False, stats_out=st_acc,
        )
    assert int(st_acc[0].item()) == 0 and int(st_acc[1].item()) > 0
    # B3/B4/A12: unconditional overlap & internal-overlap checks BEFORE any write (including commit=False & NaN scalars!)
    p_before_alias = p_nan.clone()
    st_alias_p = p_nan.view(torch.int32).flatten()[:2]
    for bad_call in (
        lambda: v70_chunked_vocab_o6_step_cuda(
            p_nan, g_raw, m_nan, lr=float("nan"), wd=0.0, beta=0.9, eps=1e-12, nesterov=True,
            r_star=r_star, frob_floor=frob_floor, guard_gamma=0.25, commit=False, stats_out=st_alias_p,
        ),
        lambda: v70_chunked_vocab_o6_step_cuda(
            p_nan, g_raw, p_nan, lr=1e-2, wd=0.05, beta=0.9, eps=1e-12, nesterov=True,
            r_star=r_star, frob_floor=frob_floor, guard_gamma=0.25, commit=False,
        ),
        lambda: v70_chunked_vocab_o6_step_cuda(
            p_nan, p_nan, m_nan, lr=1e-2, wd=0.05, beta=0.9, eps=1e-12, nesterov=True,
            r_star=r_star, frob_floor=frob_floor, guard_gamma=0.25, commit=False,
        ),
        lambda: v70_chunked_vocab_o6_step_cuda(
            p_nan, g_raw, m_nan, lr=1e-2, wd=0.05, beta=0.9, eps=1e-12, nesterov=True,
            r_star=r_star, frob_floor=frob_floor, guard_gamma=0.25, commit=False,
            stats_out=g_raw.view(torch.int32).flatten()[:2],
        ),
        lambda: v70_chunked_vocab_o6_step_cuda(
            p_nan[:1].expand(12, 16), g_raw, m_nan, lr=1e-2, wd=0.05, beta=0.9, eps=1e-12, nesterov=True,
            r_star=r_star, frob_floor=frob_floor, guard_gamma=0.25, commit=False,
        ),
    ):
        try:
            bad_call()
            raise AssertionError("Expected RuntimeError on aliased/internally-overlapping buffer (B3/B4/A12)")
        except RuntimeError:
            pass
    assert torch.equal(p_nan, p_before_alias), "Rejected aliased call mutated p_chunk!"

    # B6: FP16 p_chunk support + FP16 > 65504 overflow detection in preflight!
    p_f16 = p_orig.to(torch.float16)
    m_f16 = m_orig.clone()
    st_f16_dry = v70_chunked_vocab_o6_step_cuda(
        p_f16, g_raw.to(torch.float16), m_f16,
        lr=1e-2, wd=0.05, beta=0.9, eps=1e-12, nesterov=True,
        r_star=r_star, frob_floor=frob_floor, guard_gamma=0.25,
        box_bounds=(-2.0, 2.0), commit=False,
    )
    assert int(st_f16_dry[0].item()) == 0 and torch.equal(p_f16, p_orig.to(torch.float16))
    p_f16_cmt = p_f16.clone()
    st_f16_cmt = v70_chunked_vocab_o6_step_cuda(
        p_f16_cmt, g_raw.to(torch.float16), m_f16,
        lr=1e-2, wd=0.05, beta=0.9, eps=1e-12, nesterov=True,
        r_star=r_star, frob_floor=frob_floor, guard_gamma=0.25,
        box_bounds=(-2.0, 2.0), commit=True,
    )
    assert int(st_f16_cmt[0].item()) == 0 and p_f16_cmt.dtype == torch.float16 and bool(torch.isfinite(p_f16_cmt).all().item())
    # Overflowing FP16 update (BOTH >65520 AND strict 65504 < |p_new| < 65520 e.g. 65505 -> B6a!) MUST be caught in preflight!
    p_ovf = torch.full((4, 16), 65504.0, dtype=torch.float16)
    g_ovf = torch.full((4, 16), -1.0, dtype=torch.float32)
    m_ovf = torch.zeros((4, 16), dtype=torch.float32)
    st_ovf = v70_chunked_vocab_o6_step_cuda(
        p_ovf, g_ovf, m_ovf, lr=1.0, wd=0.0, beta=0.0, eps=1e-12, nesterov=False,
        r_star=100.0, frob_floor=0.0, guard_gamma=0.0, commit=False,
    )
    assert int(st_ovf[0].item()) == 4 and torch.equal(p_ovf, torch.full((4, 16), 65504.0, dtype=torch.float16))
    # Strict B6a boundary: r_star = 4.0 -> delta_c = -1.0 -> p_new = 65505.0 (in (65504, 65520)!) MUST fail!
    st_ovf_edge = v70_chunked_vocab_o6_step_cuda(
        p_ovf, g_ovf, m_ovf, lr=1.0, wd=0.0, beta=0.0, eps=1e-12, nesterov=False,
        r_star=4.0, frob_floor=0.0, guard_gamma=0.0, commit=False,
    )
    assert int(st_ovf_edge[0].item()) == 4

    # B6b: Per-row guard isolation in CPU fallback (row 0 fails guard; row 1 zero-grad passes!)
    p_b6b = torch.ones((2, 8), dtype=torch.float32)
    g_b6b = torch.zeros((2, 8), dtype=torch.float32)
    g_b6b[0, 0] = 1.0
    m_b6b = torch.zeros((2, 8), dtype=torch.float32)
    st_b6b = v70_chunked_vocab_o6_step_cuda(
        p_b6b, g_b6b, m_b6b, lr=0.1, wd=1.0, beta=0.0, eps=1e-12, nesterov=False,
        r_star=1e-50, frob_floor=0.0, guard_gamma=0.5, commit=True,
    )
    assert int(st_b6b[0].item()) == 1, f"Expected exactly 1 failing row (B6b), got {int(st_b6b[0].item())}"
    assert torch.equal(p_b6b[0], torch.ones(8)), "Guarded-out row 0 must remain untouched"
    assert float((p_b6b[1] - 0.9).abs().max().item()) <= 1e-6, "Valid row 1 must still update"

    # Empty sequence / chunk edge cases
    out_e, sf_e = v70_delta_postread_cuda(
        torch.empty(2, 0, 2, 4), torch.empty(2, 0, 2, 4), torch.empty(2, 0, 4, 6),
        torch.empty(2, 0, 4), torch.empty(2, 0, 4), return_final_state=True,
    )
    assert out_e.shape == (2, 0, 4, 6) and sf_e is not None and sf_e.shape == (2, 4, 6, 4)
    st_e = v70_chunked_vocab_o6_step_cuda(
        torch.empty(0, 8), torch.empty(0, 8), torch.empty(0, 8),
        lr=1e-2, wd=0.0, beta=0.9, eps=1e-12, nesterov=True,
        r_star=1e-2, frob_floor=0.0, guard_gamma=0.0, commit=True,
    )
    assert int(st_e[0].item()) == 0 and int(st_e[1].item()) == 0

    # 5. End-to-end ChunkedVocabO6Optimizer wired with `_vocab_chunk_backend_fn` + hook idempotency + weakref GC!
    cfg = mb70.ChordV70Config(
        vocab_size=32, hidden_size=32, ffn_size=64, n_macro_blocks=1, delta_per_macro=1,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=8, delta_head_v_dim=8,
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8,
        use_clos3=False,
    )
    student = mb70.ChordV70Model(cfg)
    t_cfg = mb70.QwenHybridTeacherConfig(
        vocab_size=32, hidden_size=32, ffn_size=64, n_macro_blocks=1, delta_per_macro=1,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=8, delta_head_v_dim=8,
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8,
    )
    teacher = mb70.QwenHybridTeacher(t_cfg)

    groups = pilot70.build_v70_atg_param_groups(student, base_lr=1e-3, base_wd=0.01, norm_box_bound=10.0)
    opt = pilot70.ChunkedVocabO6Optimizer(groups, lr=1e-3, weight_decay=0.01, rms_floor=1e-4, guard_gamma=0.1, vocab_row_chunk=8)

    inp = torch.randint(0, 32, (2, 6))
    d_in = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 2, 2]], dtype=torch.long)
    with torch.no_grad():
        y_s_ref, tr_s_ref = student(inp, doc_ids=d_in, return_trace=True)
        y_t_ref, tr_t_ref = teacher(inp, doc_ids=d_in, return_trace=True)

    # Test hook install (idempotent double enable), return_trace=True fallback, optimizer step, disable, & weakref GC!
    info1 = enable_chord_v70_megakernel(student, optimizer=opt, compile_extension=False, allow_cpu_hooks=True)
    info2 = enable_chord_v70_megakernel(student, optimizer=opt, compile_extension=False, allow_cpu_hooks=True)
    assert info1["delta_banks_hooked"] == 1 and info1["conj_convs_hooked"] == 1 and info1["rmsnorm_gated_hooked"] == 1
    assert info1["vocab_o6_attached"] is True and info2["delta_banks_hooked"] == 1

    info_t = enable_chord_v70_megakernel(teacher, compile_extension=False, allow_cpu_hooks=True)
    assert info_t["qwen_delta_hooked"] == 1 and info_t["rmsnorm_gated_hooked"] == 1

    with torch.no_grad():
        y_s_hk, tr_s_hk = student(inp, doc_ids=d_in, return_trace=True)
        y_t_hk, tr_t_hk = teacher(inp, doc_ids=d_in, return_trace=True)
    assert torch.equal(y_s_hk, y_s_ref) and torch.equal(y_t_hk, y_t_ref)
    assert "macro_traces" in tr_s_hk and "macro_traces" in tr_t_hk

    # Run 1 real forward+backward+ChunkedVocabO6Optimizer step via hooked backend_fn
    loss = student(inp, doc_ids=d_in).square().mean()
    loss.backward()
    committed = opt.step()
    assert committed is True

    # Idempotent disable (B8: CPU optimizer has core_o6_attached=False even on CUDA hosts -> exact r_s1 == 4!)
    import copy as _copy
    assert info1["core_o6_attached"] is False
    # A10: deepcopy of hooked model must cleanly restore without sentinel mismatch!
    student_copy = _copy.deepcopy(student)
    assert disable_chord_v70_megakernel(student_copy) == 3
    for _m in student_copy.modules():
        assert "forward" not in _m.__dict__

    r_s1 = disable_chord_v70_megakernel(student, optimizer=opt)
    r_s2 = disable_chord_v70_megakernel(student, optimizer=opt)
    r_t1 = disable_chord_v70_megakernel(teacher)
    assert r_s1 == 4 and r_s2 == 0 and r_t1 == 2
    assert opt._vocab_chunk_backend_fn is None

    # B7: Package-qualified module import matches hooks identically to bare import!
    repo_str = str(REPO_ROOT)
    added_repo = False
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
        added_repo = True
    try:
        mb70_pkg = importlib.import_module("benchmarks.v7_0_transport.chord_v70_macroblock")
        pkg_cfg = mb70_pkg.ChordV70Config(
            vocab_size=16, hidden_size=16, ffn_size=32, n_macro_blocks=1, delta_per_macro=1,
            delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
            attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=8, use_clos3=False,
        )
        pkg_student = mb70_pkg.ChordV70Model(pkg_cfg)
        pkg_info = enable_chord_v70_megakernel(pkg_student, compile_extension=False, allow_cpu_hooks=True)
        assert pkg_info["delta_banks_hooked"] == 1 and pkg_info["conj_convs_hooked"] == 1 and pkg_info["rmsnorm_gated_hooked"] == 1
        assert disable_chord_v70_megakernel(pkg_student) == 3
    finally:
        if added_repo and repo_str in sys.path:
            sys.path.remove(repo_str)

    # Weakref GC test: re-enable AND delete WITHOUT calling disable to prove ZERO global strong refs!
    enable_chord_v70_megakernel(student, optimizer=opt, compile_extension=False, allow_cpu_hooks=True)
    s_ref = weakref.ref(student)
    o_ref = weakref.ref(opt)
    t_ref = weakref.ref(teacher)
    del student, opt, teacher, groups
    gc.collect()
    assert s_ref() is None and o_ref() is None and t_ref() is None, "Strong reference leak detected in megakernel hooks!"

    return {
        "family_b_ok": True,
        "delta_parity_err": delta_err,
        "conj4_parity_err": conj_err,
        "vocab_o6_restarts": rst_ref,
        "weakref_gc_clean": True,
    }


def _self_test_family_c() -> dict[str, Any]:
    mb70 = _import_sibling("chord_v70_macroblock", V70_DIR)
    pilot70 = _import_sibling("pilot_qwen35_0p8b_v70", V70_DIR)
    torch.manual_seed(7301)

    # ---- 1. Pillar 2A: SwiGLU Activation ----
    for shp in ((3, 16), (3, 13), (0, 16)):
        g64 = torch.randn(shp, dtype=torch.float64, requires_grad=True)
        u64 = torch.randn(shp, dtype=torch.float64, requires_grad=True)
        y64 = v73_swiglu_act_cuda(g64, u64)
        y64_ref = F.silu(g64) * u64
        if shp[0] > 0:
            assert float((y64 - y64_ref).abs().max().item()) <= 1e-12
            if shp == (3, 13):
                assert torch.autograd.gradcheck(v73_swiglu_act_cuda, (g64, u64), eps=1e-6, atol=1e-5, rtol=1e-4)
        for dt, tol in ((torch.float32, 1e-6), (torch.bfloat16, 2e-2), (torch.float16, 5e-3)):
            gd = torch.randn(shp, dtype=dt)
            ud = torch.randn(shp, dtype=dt)
            yd = v73_swiglu_act_cuda(gd, ud)
            yd_ref = (F.silu(gd.float()) * ud.float()).to(dtype=dt)
            if shp[0] > 0:
                assert float((yd.float() - yd_ref.float()).abs().max().item()) <= tol
    # Sec 3: SwiGLU bwd stability at g=-100, dy=1e37 (no 0 * inf -> NaN!)
    g_ext = torch.full((4, 8), -100.0, dtype=torch.float32, requires_grad=True)
    u_ext = torch.ones((4, 8), dtype=torch.float32, requires_grad=True)
    v73_swiglu_act_cuda(g_ext, u_ext).backward(torch.full((4, 8), 1.0e37, dtype=torch.float32))
    assert g_ext.grad is not None and u_ext.grad is not None
    assert bool(torch.isfinite(g_ext.grad).all().item()) and bool(torch.isfinite(u_ext.grad).all().item())
    assert float(g_ext.grad.abs().max().item()) == 0.0 and float(u_ext.grad.abs().max().item()) == 0.0

    # Sec 3: Strict integer validation on doc_ids and positions (reject float/bool!)
    for bad_dt in (torch.float32, torch.bool):
        try:
            _v73_doc_seg_ids(torch.zeros((2, 4), dtype=bad_dt), 2, 4, torch.device("cpu"))
            raise AssertionError(f"Expected ValueError for doc_ids dtype={bad_dt}")
        except ValueError:
            pass
        try:
            v73_qk_norm_partial_rope_cuda(
                torch.randn(2, 4, 2, 8), None, rotary_dim=4,
                positions=torch.zeros((2, 4), dtype=bad_dt),
            )
            raise AssertionError(f"Expected ValueError for positions dtype={bad_dt}")
        except ValueError:
            pass

    # ---- 2. Pillar 2B: Fused ResidualAdd + RMSNorm ----
    for uo in (False, True):
        for has_w in (True, False):
            w64 = (torch.randn(8, dtype=torch.float64) * 0.4).requires_grad_(True) if has_w else None
            x64 = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
            r64 = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
            y_st = v73_res_rmsnorm_cuda(x64, None, w64, eps=1e-6, unit_offset=uo)
            assert isinstance(y_st, torch.Tensor)
            assert float((y_st - mb70.rms_norm_v70(x64, w64, eps=1e-6, unit_offset=uo)).abs().max().item()) <= 1e-12
            y_fu, h_fu = v73_res_rmsnorm_cuda(x64, r64, w64, eps=1e-6, unit_offset=uo)
            assert float((h_fu - (x64 + r64)).abs().max().item()) <= 1e-12
            assert float((y_fu - mb70.rms_norm_v70(x64 + r64, w64, eps=1e-6, unit_offset=uo)).abs().max().item()) <= 1e-12
            if has_w:
                assert w64 is not None
                assert torch.autograd.gradcheck(
                    lambda xx, rr, ww: v73_res_rmsnorm_cuda(xx, rr, ww, eps=1e-6, unit_offset=uo),
                    (x64, r64, w64),
                    eps=1e-6, atol=1e-5, rtol=1e-4,
                )
    # Overflow-safe FP16 RMSNorm + mixed BF16/FP32
    x_ovf = torch.zeros(2, 16, dtype=torch.float16)
    x_ovf[:, 0] = 50000.0
    y_ovf = v73_res_rmsnorm_cuda(x_ovf, None, torch.ones(16, dtype=torch.float32), eps=1e-6)
    assert isinstance(y_ovf, torch.Tensor) and bool(torch.isfinite(y_ovf).all().item()) and abs(float(y_ovf[0, 0].item()) - 4.0) < 0.05

    # ---- 3. Pillar 2C: Fused Q/K RMSNorm + Partial RoPE ----
    pos_custom = torch.tensor([[0, 3, 7, 11], [2, 2, 9, 15]], dtype=torch.int64)
    for rdim in (0, 8, 16):
        for uo in (False, True):
            xq = torch.randn(2, 4, 3, 16, dtype=torch.float64, requires_grad=True)
            wq = (torch.randn(16, dtype=torch.float64) * 0.3).requires_grad_(True)
            yq = v73_qk_norm_partial_rope_cuda(xq, wq, rotary_dim=rdim, rope_theta=1e6, eps=1e-6, unit_offset=uo, positions=pos_custom)
            yq_ref = mb70.apply_partial_rope(mb70.rms_norm_v70(xq, wq, eps=1e-6, unit_offset=uo), rdim, rope_theta=1e6, positions=pos_custom)
            assert float((yq - yq_ref).abs().max().item()) <= 1e-12
            if rdim == 8:
                assert torch.autograd.gradcheck(
                    lambda xx, ww: v73_qk_norm_partial_rope_cuda(xx, ww, rotary_dim=rdim, rope_theta=1e6, eps=1e-6, unit_offset=uo, positions=pos_custom),
                    (xq, wq),
                    eps=1e-6, atol=1e-5, rtol=1e-4,
                )

    # ---- 4. Pillar 1B: Register-Resident RMSNormGated ----
    for uo in (False, True):
        xrg = torch.randn(2, 5, 12, dtype=torch.float64, requires_grad=True)
        zrg = torch.randn(2, 5, 12, dtype=torch.float64, requires_grad=True)
        wrg = (torch.randn(12, dtype=torch.float64) * 0.4).requires_grad_(True)
        rm_ref = mb70.RMSNormGatedV70(12, eps=1e-6, unit_offset=uo).double()
        with torch.no_grad():
            rm_ref.weight.copy_(wrg)
        yrg = v73_rmsnorm_gated_cuda(xrg, zrg, wrg, eps=1e-6, unit_offset=uo)
        assert float((yrg - rm_ref(xrg, zrg)).abs().max().item()) <= 1e-12
        assert torch.autograd.gradcheck(
            lambda xx, zz, ww: v73_rmsnorm_gated_cuda(xx, zz, ww, eps=1e-6, unit_offset=uo),
            (xrg, zrg, wrg),
            eps=1e-6, atol=1e-5, rtol=1e-4,
        )

    # ---- 5. Pillar 1A: Chunkwise-WY GatedDeltaNet (C=16) Parity + Multi-Doc + Exact CUDA Bwd Mirror ----
    wy_max_err = 0.0
    for seq_t in (1, 15, 16, 17, 37):
        t_cfg = mb70.QwenHybridTeacherConfig(
            vocab_size=32, hidden_size=24, ffn_size=48, n_macro_blocks=1, delta_per_macro=1,
            delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=12, delta_head_v_dim=16,
            conv_kernel_size=4, attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8,
        )
        mixer = mb70.QwenGatedDeltaNetMixer(t_cfg).double()
        with torch.no_grad():
            mixer.A_log.copy_(torch.randn_like(mixer.A_log) * 0.3)
            mixer.dt_bias.copy_(torch.randn_like(mixer.dt_bias) * 0.3)
            mixer.norm.weight.copy_(torch.randn_like(mixer.norm.weight) * 0.5 + 1.0)
        x_m = torch.randn(2, seq_t, 24, dtype=torch.float64, requires_grad=True)
        # Multi-doc ids placing resets at mid-chunk (7, 23), exact chunk boundary (16), and consecutive (1, 2)
        d_m = torch.zeros(2, seq_t, dtype=torch.long)
        for rst_t in (7, 16, 23):
            if rst_t < seq_t:
                d_m[0, rst_t:] += 1
        for rst_t in (1, 2, 16, 31):
            if rst_t < seq_t:
                d_m[1, rst_t:] += 1

        y_ref_m = mixer(x_m, doc_ids=d_m)
        qkv_pre = mixer.in_proj_qkv(x_m)
        z_m = mixer.in_proj_z(x_m).view(2, seq_t, 4, 16)
        a_p = mixer.in_proj_a(x_m)
        b_p = mixer.in_proj_b(x_m)
        y_wy_n = v73_gated_deltanet_chunk_wy_cuda(
            qkv_pre, mixer.conv1d.weight, mixer.conv1d.bias, a_p, b_p, mixer.A_log, mixer.dt_bias,
            num_k_heads=2, num_v_heads=4, head_k_dim=12, head_v_dim=16,
            z=z_m, norm_weight=mixer.norm.weight, rms_norm_eps=mixer.norm.eps, norm_unit_offset=mixer.norm.unit_offset,
            doc_ids=d_m, return_final_state=False,
        )
        assert isinstance(y_wy_n, torch.Tensor)
        y_wy_m = mixer.out_proj(y_wy_n.reshape(2, seq_t, 64))
        err_m = float((y_wy_m - y_ref_m).abs().max().item())
        assert err_m <= 1e-11, f"Chunkwise-WY T={seq_t} parity err {err_m}"
        wy_max_err = max(wy_max_err, err_m)

        # Also check backward gradient parity vs QwenGatedDeltaNetMixer on T=37!
        if seq_t == 37:
            g_up = torch.randn_like(y_ref_m)
            grads_ref = torch.autograd.grad(y_ref_m, [x_m] + list(mixer.parameters()), g_up)
            grads_wy = torch.autograd.grad(y_wy_m, [x_m] + list(mixer.parameters()), g_up)
            for gr, gw in zip(grads_ref, grads_wy):
                assert float((gr - gw).abs().max().item()) <= 1e-10, "Chunkwise-WY bwd parity drift vs QwenGatedDeltaNetMixer!"

    # Explicit 1-to-1 algebraic mirror of CUDA kernels `delta_wy_state_bwd` + `prep_bwd` + `conv_l2_gate_bwd`!
    B_m, T_m, Hk_m, Hv_m, rk_m, rv_m, K_m = 2, 35, 2, 4, 10, 12, 4
    qkv_dim_m = 2 * Hk_m * rk_m + Hv_m * rv_m
    qkv_p = torch.randn(B_m, T_m, qkv_dim_m, dtype=torch.float64, requires_grad=True)
    cw_l = torch.randn(qkv_dim_m, K_m, dtype=torch.float64, requires_grad=True)
    cb_l = torch.randn(qkv_dim_m, dtype=torch.float64, requires_grad=True)
    ap_l = torch.randn(B_m, T_m, Hv_m, dtype=torch.float64, requires_grad=True)
    bp_l = torch.randn(B_m, T_m, Hv_m, dtype=torch.float64, requires_grad=True)
    al_l = (torch.randn(Hv_m, dtype=torch.float64) * 0.3).requires_grad_(True)
    dt_l = (torch.randn(Hv_m, dtype=torch.float64) * 0.3).requires_grad_(True)
    doc_mir = torch.zeros(B_m, T_m, dtype=torch.long)
    doc_mir[0, 7:] += 1
    doc_mir[0, 16:] += 1
    doc_mir[0, 23:] += 1
    doc_mir[1, 15:] += 1
    doc_mir[1, 17:] += 1
    seg_mir = _v73_doc_seg_ids(doc_mir, B_m, T_m, qkv_p.device)
    assert seg_mir is not None

    out_aut, sf_aut = _v73_delta_wy_reference(
        qkv_p, cw_l, cb_l, ap_l, bp_l, al_l, dt_l, seg_mir,
        num_k_heads=Hk_m, num_v_heads=Hv_m, head_k_dim=rk_m, head_v_dim=rv_m,
    )
    dout_m = torch.randn_like(out_aut)
    dsf_m = torch.randn_like(sf_aut)
    aut_grads = torch.autograd.grad(
        (out_aut * dout_m).sum() + (sf_aut * dsf_m).sum(),
        (qkv_p, cw_l, cb_l, ap_l, bp_l, al_l, dt_l),
    )

    with torch.no_grad():
        # Mirror prep_fwd + state_fwd exactly as in CUDA kernels
        n_ch_m = (T_m + 15) // 16
        rep_m = Hv_m // Hk_m
        q_dim_m = Hk_m * rk_m
        q_n_m = torch.zeros(B_m, T_m, Hk_m, rk_m, dtype=torch.float64)
        k_n_m = torch.zeros(B_m, T_m, Hk_m, rk_m, dtype=torch.float64)
        v_a_m = torch.zeros(B_m, T_m, Hv_m, rv_m, dtype=torch.float64)
        conv_acc = cb_l.view(1, 1, qkv_dim_m).expand(B_m, T_m, qkv_dim_m).clone()
        for d in range(K_m):
            if d == 0:
                conv_acc = conv_acc + qkv_p * cw_l[:, 0].view(1, 1, qkv_dim_m)
            else:
                same = (seg_mir[:, d:] == seg_mir[:, :-d]).unsqueeze(-1).double()
                conv_acc[:, d:, :] = conv_acc[:, d:, :] + qkv_p[:, :-d, :] * same * cw_l[:, d].view(1, 1, qkv_dim_m)
        qkv_s = F.silu(conv_acc)
        q_raw_m, k_raw_m, v_raw_m = torch.split(qkv_s, (q_dim_m, q_dim_m, Hv_m * rv_m), dim=-1)
        q_raw_m = q_raw_m.view(B_m, T_m, Hk_m, rk_m)
        k_raw_m = k_raw_m.view(B_m, T_m, Hk_m, rk_m)
        v_a_m = v_raw_m.view(B_m, T_m, Hv_m, rv_m)
        q_n_m = q_raw_m * torch.rsqrt((q_raw_m ** 2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(rk_m)
        k_n_m = k_raw_m * torch.rsqrt((k_raw_m ** 2).sum(-1, keepdim=True) + 1e-6)
        g_m = -torch.exp(al_l).view(1, 1, Hv_m) * F.softplus(ap_l + dt_l.view(1, 1, Hv_m))
        bt_m = torch.sigmoid(bp_l)

        TA_m = torch.zeros(B_m, Hv_m, n_ch_m, 2, 16, 16, dtype=torch.float64)
        meta_m = torch.zeros(B_m, Hv_m, n_ch_m, 33, dtype=torch.float64)
        s_ckpt_m = torch.zeros(B_m, Hv_m, n_ch_m, rv_m, rk_m, dtype=torch.float64)
        S_cur = torch.zeros(B_m, Hv_m, rv_m, rk_m, dtype=torch.float64)
        for ch in range(n_ch_m):
            t0 = ch * 16
            cl = min(16, T_m - t0)
            s_ckpt_m[:, :, ch] = S_cur
            for b in range(B_m):
                cid = [0] * cl
                for i in range(cl):
                    t = t0 + i
                    if i == 0:
                        cid[i] = 1 if (t > 0 and int(seg_mir[b, t].item()) != int(seg_mir[b, t - 1].item())) else 0
                    else:
                        cid[i] = cid[i - 1] + (1 if int(seg_mir[b, t].item()) != int(seg_mir[b, t - 1].item()) else 0)
                for hv in range(Hv_m):
                    hk = hv // rep_m
                    gv_c = [float(g_m[b, t0 + i, hv].item()) for i in range(cl)]
                    lc = cid[cl - 1]
                    # B6: Exact direct intra-chunk decay sums (matches chord_v73_delta_wy_prep_fwd_bf16!)
                    g0_acc = 0.0
                    for i in range(cl):
                        if cid[i] == 0:
                            g0_acc += gv_c[i]
                            meta_m[b, hv, ch, i] = math.exp(g0_acc)
                        else:
                            meta_m[b, hv, ch, i] = 0.0
                        if cid[i] == lc:
                            d_acc = sum(gv_c[m] for m in range(i + 1, cl))
                            meta_m[b, hv, ch, 16 + i] = math.exp(d_acc)
                        else:
                            meta_m[b, hv, ch, 16 + i] = 0.0
                    meta_m[b, hv, ch, 32] = math.exp(g0_acc) if lc == 0 else 0.0
                    M_loc = torch.eye(16, dtype=torch.float64)
                    for i in range(cl):
                        for j in range(i + 1):
                            if cid[i] == cid[j]:
                                gam = math.exp(sum(gv_c[m] for m in range(j + 1, i + 1)))
                                TA_m[b, hv, ch, 1, i, j] = gam * float((q_n_m[b, t0 + i, hk] * k_n_m[b, t0 + j, hk]).sum().item())
                                if j < i:
                                    M_loc[i, j] = float(bt_m[b, t0 + i, hv].item()) * gam * float((k_n_m[b, t0 + i, hk] * k_n_m[b, t0 + j, hk]).sum().item())
                    T_loc = torch.eye(16, dtype=torch.float64)
                    for i in range(1, cl):
                        for j in range(i):
                            T_loc[i, j] = -(M_loc[i, j:i] * T_loc[j:i, j]).sum()
                    TA_m[b, hv, ch, 0] = T_loc
                    S0 = S_cur[b, hv]
                    Kc = k_n_m[b, t0:t0 + cl, hk]
                    Vc = v_a_m[b, t0:t0 + cl, hv]
                    ks = Kc @ S0.T
                    rhs = bt_m[b, t0:t0 + cl, hv].unsqueeze(-1) * (Vc - meta_m[b, hv, ch, :cl].unsqueeze(-1) * ks)
                    u_c = T_loc[:cl, :cl] @ rhs
                    S_cur[b, hv] = meta_m[b, hv, ch, 32] * S0 + (meta_m[b, hv, ch, 16:16 + cl].unsqueeze(-1) * u_c).T @ Kc

        # Mirror `delta_wy_state_bwd` + `prep_bwd` + `conv_l2_gate_bwd`!
        dq_m = torch.zeros_like(q_n_m)
        dk_m = torch.zeros_like(k_n_m)
        dv_m = torch.zeros_like(v_a_m)
        dg_m = torch.zeros_like(g_m)
        dbt_m = torch.zeros_like(bt_m)
        dTA_m = torch.zeros_like(TA_m)
        dmeta_m = torch.zeros_like(meta_m)
        dS_cur = dsf_m.clone()
        for ch in range(n_ch_m - 1, -1, -1):
            t0 = ch * 16
            cl = min(16, T_m - t0)
            for b in range(B_m):
                for hv in range(Hv_m):
                    hk = hv // rep_m
                    S0 = s_ckpt_m[b, hv, ch]
                    dS = dS_cur[b, hv]
                    dmeta_m[b, hv, ch, 32] += float((dS * S0).sum().item())
                    Kc = k_n_m[b, t0:t0 + cl, hk]
                    Qc = q_n_m[b, t0:t0 + cl, hk]
                    Vc = v_a_m[b, t0:t0 + cl, hv]
                    dOc = dout_m[b, t0:t0 + cl, hv]
                    gam0 = meta_m[b, hv, ch, :cl]
                    del_e = meta_m[b, hv, ch, 16:16 + cl]
                    a_end = meta_m[b, hv, ch, 32]
                    btc = bt_m[b, t0:t0 + cl, hv]
                    ks = Kc @ S0.T
                    qs = Qc @ S0.T
                    dsk = Kc @ dS.T
                    rhs = btc.unsqueeze(-1) * (Vc - gam0.unsqueeze(-1) * ks)
                    T_loc = TA_m[b, hv, ch, 0, :cl, :cl]
                    A_loc = TA_m[b, hv, ch, 1, :cl, :cl]
                    u_c = T_loc @ rhs
                    dmeta_m[b, hv, ch, 16:16 + cl] += (u_c * dsk).sum(dim=-1)
                    du_c = del_e.unsqueeze(-1) * dsk + A_loc.T @ dOc
                    dr_c = T_loc.T @ du_c
                    dv_m[b, t0:t0 + cl, hv] = btc.unsqueeze(-1) * dr_c
                    dbt_m[b, t0:t0 + cl, hv] += (dr_c * (Vc - gam0.unsqueeze(-1) * ks)).sum(dim=-1)
                    dmeta_m[b, hv, ch, :cl] += (dOc * qs - btc.unsqueeze(-1) * dr_c * ks).sum(dim=-1)
                    tril_i = torch.tril(torch.ones(cl, cl, dtype=torch.bool))
                    tril_s = torch.tril(torch.ones(cl, cl, dtype=torch.bool), diagonal=-1)
                    dTA_m[b, hv, ch, 1, :cl, :cl] += torch.where(tril_i, dOc @ u_c.T, torch.zeros(cl, cl, dtype=torch.float64))
                    dTA_m[b, hv, ch, 0, :cl, :cl] += torch.where(tril_s, -(dr_c @ u_c.T), torch.zeros(cl, cl, dtype=torch.float64))
                    d_qs = gam0.unsqueeze(-1) * dOc
                    d_ks = -btc.unsqueeze(-1) * gam0.unsqueeze(-1) * dr_c
                    u_sc = del_e.unsqueeze(-1) * u_c
                    dq_m[b, t0:t0 + cl, hk] += d_qs @ S0
                    dk_m[b, t0:t0 + cl, hk] += u_sc @ dS + d_ks @ S0
                    dS_cur[b, hv] = a_end * dS + d_qs.T @ Qc + d_ks.T @ Kc

        # Mirror `delta_wy_prep_bwd`
        for ch in range(n_ch_m):
            t0 = ch * 16
            cl = min(16, T_m - t0)
            for b in range(B_m):
                cid = [0] * cl
                for i in range(cl):
                    t = t0 + i
                    if i == 0:
                        cid[i] = 1 if (t > 0 and int(seg_mir[b, t].item()) != int(seg_mir[b, t - 1].item())) else 0
                    else:
                        cid[i] = cid[i - 1] + (1 if int(seg_mir[b, t].item()) != int(seg_mir[b, t - 1].item()) else 0)
                for hv in range(Hv_m):
                    hk = hv // rep_m
                    gv_c = [float(g_m[b, t0 + i, hv].item()) for i in range(cl)]
                    lc = cid[cl - 1]
                    # B6: Exact direct intra-chunk d_g accumulation (matches chord_v73_delta_wy_prep_bwd_bf16!)
                    dg_loc = [0.0] * cl
                    g0_acc = 0.0
                    for i in range(cl):
                        if cid[i] == 0:
                            g0_acc += gv_c[i]
                            t0_g = float(dmeta_m[b, hv, ch, i].item()) * math.exp(g0_acc)
                            for m in range(i + 1):
                                dg_loc[m] += t0_g
                        if cid[i] == lc:
                            d_acc = sum(gv_c[m] for m in range(i + 1, cl))
                            td_g = float(dmeta_m[b, hv, ch, 16 + i].item()) * math.exp(d_acc)
                            for m in range(i + 1, cl):
                                dg_loc[m] += td_g
                    if lc == 0:
                        ta_g = float(dmeta_m[b, hv, ch, 32].item()) * math.exp(g0_acc)
                        for m in range(cl):
                            dg_loc[m] += ta_g
                    wA = torch.zeros(cl, cl, dtype=torch.float64)
                    wM = torch.zeros(cl, cl, dtype=torch.float64)
                    for i in range(cl):
                        for j in range(i + 1):
                            if cid[i] == cid[j]:
                                gam = math.exp(sum(gv_c[m] for m in range(j + 1, i + 1)))
                                wA[i, j] = dTA_m[b, hv, ch, 1, i, j] * gam
                                if j < i:
                                    wM[i, j] = dTA_m[b, hv, ch, 0, i, j] * bt_m[b, t0 + i, hv] * gam
                    Qc = q_n_m[b, t0:t0 + cl, hk]
                    Kc = k_n_m[b, t0:t0 + cl, hk]
                    dq_m[b, t0:t0 + cl, hk] += wA @ Kc
                    dk_m[b, t0:t0 + cl, hk] += wA.T @ Qc + (wM + wM.T) @ Kc
                    for i in range(cl):
                        for j in range(i):
                            if cid[i] == cid[j]:
                                dqk = float((Qc[i] * Kc[j]).sum().item())
                                dkk = float((Kc[i] * Kc[j]).sum().item())
                                tg = float(wA[i, j].item()) * dqk + float(wM[i, j].item()) * dkk
                                for m in range(j + 1, i + 1):
                                    dg_loc[m] += tg
                                gam = math.exp(sum(gv_c[m] for m in range(j + 1, i + 1)))
                                dbt_m[b, t0 + i, hv] += dTA_m[b, hv, ch, 0, i, j] * gam * dkk
                    for i in range(cl):
                        dg_m[b, t0 + i, hv] = dg_loc[i]

        # Mirror `delta_conv_l2_gate_bwd`
        q_inv_n2 = 1.0 / ((q_raw_m ** 2).sum(-1, keepdim=True) + 1e-6)
        q_r = torch.sqrt(q_inv_n2)
        d_qraw = (1.0 / math.sqrt(rk_m)) * q_r * dq_m - ((dq_m * q_raw_m).sum(-1, keepdim=True) * (1.0 / math.sqrt(rk_m)) * q_r * q_inv_n2) * q_raw_m
        k_inv_n2 = 1.0 / ((k_raw_m ** 2).sum(-1, keepdim=True) + 1e-6)
        k_r = torch.sqrt(k_inv_n2)
        d_kraw = k_r * dk_m - ((dk_m * k_raw_m).sum(-1, keepdim=True) * k_r * k_inv_n2) * k_raw_m
        d_qkv_s = torch.cat((d_qraw.reshape(B_m, T_m, q_dim_m), d_kraw.reshape(B_m, T_m, q_dim_m), dv_m.reshape(B_m, T_m, Hv_m * rv_m)), dim=-1)
        sig_c = torch.sigmoid(conv_acc)
        d_acc_m = d_qkv_s * sig_c * (1.0 + conv_acc * (1.0 - sig_c))
        dcb_mir = d_acc_m.sum(dim=(0, 1))
        dqkv_mir = torch.zeros_like(qkv_p)
        dcw_mir = torch.zeros_like(cw_l)
        for d in range(K_m):
            if d == 0:
                dqkv_mir += d_acc_m * cw_l[:, 0].view(1, 1, qkv_dim_m)
                dcw_mir[:, 0] += (d_acc_m * qkv_p).sum(dim=(0, 1))
            else:
                same = (seg_mir[:, d:] == seg_mir[:, :-d]).unsqueeze(-1).double()
                da_s = d_acc_m[:, d:, :] * same
                dqkv_mir[:, :-d, :] += da_s * cw_l[:, d].view(1, 1, qkv_dim_m)
                dcw_mir[:, d] += (da_s * qkv_p[:, :-d, :]).sum(dim=(0, 1))
        a_in_m = ap_l + dt_l.view(1, 1, Hv_m)
        a_sc_m = torch.exp(al_l).view(1, 1, Hv_m)
        dap_mir = dg_m * (-a_sc_m * torch.sigmoid(a_in_m))
        ddt_mir = dap_mir.sum(dim=(0, 1))
        dal_mir = (dg_m * (-a_sc_m * F.softplus(a_in_m))).sum(dim=(0, 1))
        dbp_mir = dbt_m * bt_m * (1.0 - bt_m)

        mir_grads = (dqkv_mir, dcw_mir, dcb_mir, dap_mir, dbp_mir, dal_mir, ddt_mir)
        wy_bwd_mirror_err = max(float((a - b).abs().max().item()) for a, b in zip(aut_grads, mir_grads))
        assert wy_bwd_mirror_err <= 1e-10, f"DeltaNet WY CUDA-bwd algebraic mirror err {wy_bwd_mirror_err}"

    # B5 Regression: Overflow-safe DeltaNet WY L2-norm at |q|,|k| = 1e20 in FP32 (finite fwd + bwd!)
    qkv_ovf = torch.randn(1, 6, 2 * 2 * 8 + 4 * 8, dtype=torch.float32)
    qkv_ovf[..., :2 * 2 * 8] = (torch.randn(1, 6, 2 * 2 * 8, dtype=torch.float32).abs() + 0.5) * 1.0e20
    qkv_ovf = qkv_ovf.detach().requires_grad_(True)
    cw_id = torch.zeros(2 * 2 * 8 + 4 * 8, 1, 1, dtype=torch.float32)
    cw_id[:, 0, 0] = 1.0
    ap_ovf = torch.zeros(1, 6, 4, dtype=torch.float32)
    bp_ovf = torch.zeros(1, 6, 4, dtype=torch.float32)
    al_ovf = torch.zeros(4, dtype=torch.float32)
    dt_ovf = torch.zeros(4, dtype=torch.float32)
    y_ovf_wy = v73_gated_deltanet_chunk_wy_cuda(
        qkv_ovf, cw_id, None, ap_ovf, bp_ovf, al_ovf, dt_ovf,
        num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8,
    )
    assert isinstance(y_ovf_wy, torch.Tensor) and bool(torch.isfinite(y_ovf_wy).all().item()), "B5: nonfinite WY output at 1e20!"
    y_ovf_wy.square().sum().backward()
    assert qkv_ovf.grad is not None and bool(torch.isfinite(qkv_ovf.grad).all().item()), "B5: nonfinite WY grad at 1e20!"

    # B6 Regression: Direct intra-chunk decay sums after g[0] = -1e8, g[1] = -log(2) -> exact 0.5 decay (NOT 1.0!)
    qkv_b6 = torch.zeros(1, 2, 12, dtype=torch.float32)
    qkv_b6[0, 0, 0:4] = torch.tensor([1.0, 0.5, 0.0, 0.0])  # q[0]
    qkv_b6[0, 1, 0:4] = torch.tensor([1.0, 1.0, 0.0, 0.0])  # q[1] reads both k[0] and k[1]!
    qkv_b6[0, 0, 4:8] = torch.tensor([2.0, 0.0, 0.0, 0.0])  # k[0] along e_0
    qkv_b6[0, 1, 4:8] = torch.tensor([0.0, 2.0, 0.0, 0.0])  # k[1] orthogonal along e_1 -> S_2 strictly depends on exp(g[1]) = 0.5!
    qkv_b6[0, 0, 8:12] = torch.tensor([1.5, -0.5, 0.8, 0.3])
    qkv_b6[0, 1, 8:12] = torch.tensor([-0.4, 1.2, 0.2, 0.9])
    cw_b6 = torch.ones(12, 1, 1, dtype=torch.float32)
    # A_log = 0 -> exp(A_log) = 1; softplus(1e8) = 1e8 -> g[0] = -1e8; softplus(log(exp(log2)-1)) = log(2) -> g[1] = -log(2)
    a_b6 = torch.tensor([[[1.0e8], [math.log(math.e ** math.log(2.0) - 1.0)]]], dtype=torch.float32, requires_grad=True)
    b_b6 = torch.zeros((1, 2, 1), dtype=torch.float32)  # beta = 0.5
    al_b6 = torch.zeros(1, dtype=torch.float32)
    dt_b6 = torch.zeros(1, dtype=torch.float32)
    y_b6, sf_b6 = v73_gated_deltanet_chunk_wy_cuda(
        qkv_b6, cw_b6, None, a_b6, b_b6, al_b6, dt_b6,
        num_k_heads=1, num_v_heads=1, head_k_dim=4, head_v_dim=4, return_final_state=True,
    )
    # Exact sequential reference via run_gated_delta_recurrence (fwd AND bwd!)
    a_b6_ref = a_b6.detach().clone().requires_grad_(True)
    qkv_s6 = F.silu(qkv_b6)
    q6 = qkv_s6[..., :4].view(1, 2, 1, 4)
    k6 = qkv_s6[..., 4:8].view(1, 2, 1, 4)
    v6 = qkv_s6[..., 8:].view(1, 2, 1, 4)
    q6n = F.normalize(q6, dim=-1, eps=1e-6) / 2.0
    k6n = F.normalize(k6, dim=-1, eps=1e-6)
    a6_dec = torch.exp(-F.softplus(a_b6_ref))
    y_b6_ref, sf_b6_ref, _ = mb70.run_gated_delta_recurrence(q6n, k6n, v6, a6_dec, torch.sigmoid(b_b6))
    assert float((y_b6 - y_b6_ref).abs().max().item()) <= 1e-5, f"B6 decay cancellation drift: {(y_b6 - y_b6_ref).abs().max().item()}"
    assert float((sf_b6 - sf_b6_ref).abs().max().item()) <= 1e-5, "B6 final state cancellation drift!"
    (y_b6.sum() + sf_b6.sum()).backward()
    (y_b6_ref.sum() + sf_b6_ref.sum()).backward()
    assert a_b6.grad is not None and a_b6_ref.grad is not None and bool(torch.isfinite(a_b6.grad).all().item())
    assert abs(float(a_b6.grad[0, 1, 0].item())) > 1e-2, f"Expected live B6 grad, got {a_b6.grad[0, 1, 0].item()}"
    assert float((a_b6.grad - a_b6_ref.grad).abs().max().item()) <= 1e-4, f"B6 grad mismatch: {a_b6.grad} vs {a_b6_ref.grad}"

    # ---- 6. Pillar 3: Flash-Style paged_secant Partition + Parity + Exact CUDA Bwd Mirror ----
    # 6a. Bit-exact partition verification vs PositiveNullAnchorPagedAttentionV70._paged_secant_partition
    for win_s, pg_s in ((4, 4), (4, 8), (16, 16), (3, 5)):
        attn_p = mb70.PositiveNullAnchorPagedAttentionV70(
            hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8, partial_rotary_factor=0.5,
            default_mode="paged_secant", window_size=win_s, page_size=pg_s, secant_rank=0, page_open_tol=None,
        )
        for doc_case in (
            None,
            torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2],
                          [0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]], dtype=torch.long),
            torch.arange(24, dtype=torch.long).unsqueeze(0).expand(2, 24).clone(),
        ):
            seg_c = mb70._compute_doc_segment_ids(doc_case, (2, 24)) if doc_case is not None else None
            _, _, _, _, rem_ref, n_ref, pv_ref, pt_ref, rmask_ref = attn_p._paged_secant_partition(2, 24, seg_c, torch.device("cpu"))
            meta_bt, pt_mk, pv_mk, n_mk = _v73_paged_secant_partition_meta(2, 24, win_s, pg_s, doc_case, torch.device("cpu"))
            assert n_mk == n_ref and torch.equal(meta_bt[..., 0], rem_ref)
            if n_ref > 0:
                assert pv_ref is not None and pt_ref is not None and rmask_ref is not None
                assert torch.equal(pv_mk.bool(), pv_ref)
                assert torch.equal(pt_mk[pv_mk.bool()], pt_ref[pv_ref])
                p_idx = torch.arange(n_mk, dtype=torch.int64).view(1, 1, n_mk)
                rmask_mk = (p_idx >= meta_bt[..., 1:2]) & (p_idx < meta_bt[..., 2:3])
                assert torch.equal(rmask_mk, rmask_ref), f"Contiguous [page_start, page_end) mismatch for W={win_s}, P={pg_s}"

    # 6b. Exact fwd + bwd parity vs PositiveNullAnchorPagedAttentionV70._compute_paged_secant_fast_fp32 + sigmoid gate
    ps_max_err = 0.0
    for win_s, pg_s, rank_r, seq_t, v_scale_mul in (
        (4, 4, 0, 23, 1.0),
        (4, 4, 7, 23, 1.0),    # Live L4 zero-SVD fast path!
        (4, 8, 2, 23, 1.0),    # Truncated thin-QR SVD path!
        (4, 4, 7, 3, 1.0),     # n_p == 0 edge case!
        (4, 4, 7, 19, 1.0e12), # Huge |v|=1e12 overflow immunity!
    ):
        attn_m = mb70.PositiveNullAnchorPagedAttentionV70(
            hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8, partial_rotary_factor=0.5,
            default_mode="paged_secant", window_size=win_s, page_size=pg_s, secant_rank=rank_r, page_open_tol=None,
        )
        qa = torch.randn(2, seq_t, 4, 8, dtype=torch.float32, requires_grad=True)
        ka = torch.randn(2, seq_t, 2, 8, dtype=torch.float32, requires_grad=True)
        va = (torch.randn(2, seq_t, 2, 8, dtype=torch.float32) * v_scale_mul).detach().requires_grad_(True)
        ga = torch.randn(2, seq_t, 4, 8, dtype=torch.float32, requires_grad=True)
        doc_a = torch.zeros(2, seq_t, dtype=torch.long)
        if seq_t > 12:
            doc_a[1, 12:] = 1
        seg_a = mb70._compute_doc_segment_ids(doc_a, (2, seq_t))
        y_mk = v73_paged_secant_flash_cuda(qa, ka, va, window_size=win_s, page_size=pg_s, secant_rank=rank_r, gate=ga, doc_ids=doc_a)
        y_ref_p, _ = attn_m._compute_paged_secant_fast_fp32(qa, ka.repeat_interleave(2, dim=2), va.repeat_interleave(2, dim=2), seg_a)
        y_ref_g = y_ref_p * torch.sigmoid(ga)
        rel_e = float(((y_mk - y_ref_g).abs().max() / max(1.0, float(y_ref_g.abs().max().item()))).item())
        assert rel_e <= 1e-5, f"paged_secant parity err {rel_e} for W={win_s}, P={pg_s}, r={rank_r}, T={seq_t}"
        ps_max_err = max(ps_max_err, rel_e)
        if v_scale_mul == 1.0:
            g_up = torch.randn_like(y_mk)
            g_mk = torch.autograd.grad(y_mk, (qa, ka, va, ga), g_up)
            g_rf = torch.autograd.grad(y_ref_g, (qa, ka, va, ga), g_up)
            for a_g, b_g in zip(g_mk, g_rf):
                assert float((a_g - b_g).abs().max().item()) <= 2e-5, f"paged_secant bwd parity drift for r={rank_r}"

    # Zero-query & constant-page edge cases (r_k == 0, q_norm == 0 -> finite zero grad!)
    q_z = torch.zeros(1, 16, 2, 8, dtype=torch.float32, requires_grad=True)
    k_c = torch.ones(1, 16, 2, 8, dtype=torch.float32, requires_grad=True)
    v_c = torch.randn(1, 16, 2, 8, dtype=torch.float32, requires_grad=True)
    y_zc = v73_paged_secant_flash_cuda(q_z, k_c, v_c, window_size=4, page_size=4, secant_rank=7)
    assert bool(torch.isfinite(y_zc).all().item())
    y_zc.square().sum().backward()
    assert all(t.grad is not None and bool(torch.isfinite(t.grad).all().item()) for t in (q_z, k_c, v_c))

    # 6c. Explicit 1-to-1 algebraic mirror of CUDA `paged_secant_flash_bwd` + `summarize_bwd` (both Taylor & non-Taylor, r=0,7,2!)
    ps_bwd_mirror_err = 0.0
    for rank_r, k_amp in ((0, 1.0), (7, 0.002), (7, 1.0), (2, 1.0)):
        B_p, T_p, Hq_p, Hkv_p, dh_p, W_p, P_p = 2, 20, 4, 2, 8, 4, 4 if rank_r != 2 else 6
        q_s = (torch.randn(B_p, T_p, Hq_p, dh_p, dtype=torch.float64) * (1.0 if k_amp == 1.0 else 0.05)).requires_grad_(True)
        k_s = (torch.randn(B_p, T_p, Hkv_p, dh_p, dtype=torch.float64) * k_amp).requires_grad_(True)
        v_s = torch.randn(B_p, T_p, Hkv_p, dh_p, dtype=torch.float64, requires_grad=True)
        g_s = torch.randn(B_p, T_p, Hq_p, dh_p, dtype=torch.float64, requires_grad=True)
        doc_s = torch.zeros(B_p, T_p, dtype=torch.long)
        doc_s[1, 11:] = 1
        y_aut_p = _v73_paged_secant_reference(q_s, k_s, v_s, window_size=W_p, page_size=P_p, secant_rank=rank_r, gate=g_s, doc_ids=doc_s)
        dy_p = torch.randn_like(y_aut_p)
        aut_p = torch.autograd.grad((y_aut_p * dy_p).sum(), (q_s, k_s, v_s, g_s))

        with torch.no_grad():
            meta_p, ptok_p, pval_p, np_p = _v73_paged_secant_partition_meta(B_p, T_p, W_p, P_p, doc_s, q_s.device)
            q_sc_v = 1.0 / math.sqrt(dh_p)
            rep_p = Hq_p // Hkv_p
            # Mirror summarize_fwd
            kvbs = torch.zeros(B_p, Hkv_p, np_p, 2, dh_p, dtype=torch.float64)
            rk_m = torch.zeros(B_p, Hkv_p, np_p, dtype=torch.float64)
            am_j = torch.full((B_p, Hkv_p, np_p), -1, dtype=torch.int64)
            dkv_m = torch.zeros(B_p, Hkv_p, np_p, P_p, 2, dh_p, dtype=torch.float64)
            for b in range(B_p):
                for p in range(np_p):
                    if int(pval_p[b, p].item()) == 0:
                        continue
                    idx_j = ptok_p[b, p]
                    for h in range(Hkv_p):
                        kp_l = k_s[b, idx_j, h]
                        vp_l = v_s[b, idx_j, h]
                        kb = kp_l.mean(dim=0)
                        vs = vp_l.sum(dim=0)
                        kvbs[b, h, p, 0] = kb
                        kvbs[b, h, p, 1] = vs
                        dkl = kp_l - kb
                        dvl = vp_l - vs / P_p
                        dkv_m[b, h, p, :, 0] = dkl
                        dkv_m[b, h, p, :, 1] = dvl
                        norms = torch.sqrt((dkl ** 2).sum(dim=-1))
                        bj = int(norms.argmax().item())
                        rk_m[b, h, p] = norms[bj]
                        am_j[b, h, p] = bj

            u_kv_m = None
            u_proj_m = None
            rmode = 0
            if np_p > 0 and rank_r > 0 and P_p > 1:
                if rank_r >= min(dh_p, P_p - 1):
                    rmode = 1
                    u_kv_m = dkv_m
                else:
                    rmode = 2
                    dk_p = dkv_m[..., 0, :]
                    dv_p = dkv_m[..., 1, :]
                    u_proj_m, _ = _v73_thin_qr_secant_proj(dk_p, dv_p, pval_p, rank_r)
                    dv_up = torch.matmul(dv_p, u_proj_m)
                    uk = torch.matmul(dv_up.transpose(-1, -2), dk_p)
                    uv = u_proj_m.transpose(-1, -2)
                    u_kv_m = torch.stack((uk, uv), dim=-2)

            # Mirror flash_fwd + flash_bwd (exact 5-term Taylor thresholds: 2*delta <= 0.1 for slope, delta <= 0.15 for db_dd!)
            dq_pm = torch.zeros_like(q_s)
            dk_pm = torch.zeros_like(k_s)
            dv_pm = torch.zeros_like(v_s)
            dg_pm = torch.zeros_like(g_s)
            dkvbs_m = torch.zeros_like(kvbs)
            drk_pm = torch.zeros_like(rk_m)
            dukv_m = torch.zeros_like(u_kv_m) if u_kv_m is not None else None

            for b in range(B_p):
                for hq in range(Hq_p):
                    hkv = hq // rep_p
                    for t in range(T_p):
                        qv = q_s[b, t, hq] * q_sc_v
                        qn = float(torch.sqrt((qv ** 2).sum()).item())
                        j0 = int(meta_p[b, t, 0].item())
                        p0 = int(meta_p[b, t, 1].item())
                        p1 = int(meta_p[b, t, 2].item())
                        m_r = -1e300
                        l_r = 0.0
                        o_r = torch.zeros(dh_p, dtype=torch.float64)
                        for j in range(j0, t + 1):
                            sv = float((qv * k_s[b, j, hkv]).sum().item())
                            mn = max(m_r, sv)
                            al = math.exp(m_r - mn) if l_r > 0.0 else 0.0
                            wv = math.exp(sv - mn)
                            l_r = l_r * al + wv
                            m_r = mn
                            o_r = o_r * al + wv * v_s[b, j, hkv]
                        for p in range(p0, p1):
                            sb = float((qv * kvbs[b, hkv, p, 0]).sum().item())
                            dl = qn * float(rk_m[b, hkv, p].item())
                            hi = sb + dl
                            mn = max(m_r, hi)
                            al = math.exp(m_r - mn) if l_r > 0.0 else 0.0
                            ehi = math.exp(hi - mn)
                            em2d = math.exp(-2.0 * dl)
                            uc = ehi * 0.5 * (1.0 + em2d)
                            twod = 2.0 * dl
                            sl = ((1.0 - em2d) / twod) if twod > 0.1 else (1.0 - dl + dl * dl * ((2.0 / 3.0) - dl * ((1.0 / 3.0) - dl * ((2.0 / 15.0) - dl * (2.0 / 45.0)))))
                            bc = ehi * sl
                            l_r = l_r * al + P_p * uc
                            m_r = mn
                            o_r = o_r * al + uc * kvbs[b, hkv, p, 1]
                            if u_kv_m is not None:
                                for rr in range(int(u_kv_m.size(3))):
                                    o_r = o_r + (bc * float((qv * u_kv_m[b, hkv, p, rr, 0]).sum().item())) * u_kv_m[b, hkv, p, rr, 1]
                        op = o_r / l_r
                        sg = torch.sigmoid(g_s[b, t, hq])
                        dg_pm[b, t, hq] = dy_p[b, t, hq] * op * sg * (1.0 - sg)
                        dn = (dy_p[b, t, hq] * sg) / l_r
                        Dt = float((dn * op).sum().item())
                        dq_loc = torch.zeros(dh_p, dtype=torch.float64)
                        dqn_acc = 0.0
                        for j in range(j0, t + 1):
                            sv = float((qv * k_s[b, j, hkv]).sum().item())
                            wv = math.exp(sv - m_r)
                            ds = wv * (float((dn * v_s[b, j, hkv]).sum().item()) - Dt)
                            dq_loc += ds * k_s[b, j, hkv]
                            dk_pm[b, j, hkv] += ds * qv
                            dv_pm[b, j, hkv] += wv * dn
                        for p in range(p0, p1):
                            sb = float((qv * kvbs[b, hkv, p, 0]).sum().item())
                            rk_v = float(rk_m[b, hkv, p].item())
                            dl = qn * rk_v
                            ehi = math.exp(sb + dl - m_r)
                            em2d = math.exp(-2.0 * dl)
                            uc = ehi * 0.5 * (1.0 + em2d)
                            twod = 2.0 * dl
                            sl = ((1.0 - em2d) / twod) if twod > 0.1 else (1.0 - dl + dl * dl * ((2.0 / 3.0) - dl * ((1.0 / 3.0) - dl * ((2.0 / 15.0) - dl * (2.0 / 45.0)))))
                            bc = ehi * sl
                            d_uc = float((dn * kvbs[b, hkv, p, 1]).sum().item()) - P_p * Dt
                            d_bc = 0.0
                            if u_kv_m is not None and dukv_m is not None:
                                for rr in range(int(u_kv_m.size(3))):
                                    qkv = float((qv * u_kv_m[b, hkv, p, rr, 0]).sum().item())
                                    duv = float((dn * u_kv_m[b, hkv, p, rr, 1]).sum().item())
                                    d_bc += qkv * duv
                                    dq_loc += (bc * duv) * u_kv_m[b, hkv, p, rr, 0]
                                    dukv_m[b, hkv, p, rr, 0] += (bc * duv) * qv
                                    dukv_m[b, hkv, p, rr, 1] += (bc * qkv) * dn
                            du_dd = ehi * 0.5 * (1.0 - em2d)
                            db_dd = ((uc - bc) / dl) if dl > 0.15 else (ehi * dl * ((1.0 / 3.0) - dl * ((1.0 / 3.0) - dl * ((1.0 / 5.0) - dl * ((4.0 / 45.0) - dl * (2.0 / 63.0))))))
                            d_sb = d_uc * uc + d_bc * bc
                            d_dl = d_uc * du_dd + d_bc * db_dd
                            dqn_acc += d_dl * rk_v
                            drk_pm[b, hkv, p] += d_dl * qn
                            dq_loc += d_sb * kvbs[b, hkv, p, 0]
                            dkvbs_m[b, hkv, p, 0] += d_sb * qv
                            dkvbs_m[b, hkv, p, 1] += uc * dn
                        dq_pm[b, t, hq] = (dq_loc + (dqn_acc / qn if qn > 0.0 else 0.0) * qv) * q_sc_v

            # Mirror thin-QR pullback + summarize_bwd
            ddkv_arg = None
            if rmode == 1:
                ddkv_arg = dukv_m
            elif rmode == 2:
                assert dukv_m is not None and u_proj_m is not None
                d_uk = dukv_m[..., 0, :]
                dk_p = dkv_m[..., 0, :]
                dv_p = dkv_m[..., 1, :]
                dv_up = torch.matmul(dv_p, u_proj_m)
                d_dk_p = torch.matmul(dv_up, d_uk)
                d_dv_p = torch.matmul(torch.matmul(dk_p, d_uk.transpose(-1, -2)), u_proj_m.transpose(-1, -2))
                ddkv_arg = torch.stack((d_dk_p, d_dv_p), dim=-2)
            for b in range(B_p):
                for p in range(np_p):
                    if int(pval_p[b, p].item()) == 0:
                        continue
                    idx_j = ptok_p[b, p]
                    for h in range(Hkv_p):
                        rkv = float(rk_m[b, h, p].item())
                        dkl_h = k_s[b, idx_j, h] - kvbs[b, h, p, 0]
                        norms_h = torch.sqrt((dkl_h ** 2).sum(dim=-1))
                        # B10: Exact 1/n_ties split across all keys tied for r_k (matches chord_v73_paged_secant_summarize_bwd_bf16!)
                        ties_h = [j for j in range(P_p) if rkv > 0.0 and abs(float(norms_h[j].item()) - rkv) <= 1e-12 * max(1.0, rkv)]
                        n_ties_h = max(1, len(ties_h))
                        drk_sc = (float(drk_pm[b, h, p].item()) / (rkv * n_ties_h)) if (len(ties_h) > 0 and rkv > 0.0) else 0.0
                        dk_rad_sum = sum((drk_sc * dkl_h[j] for j in ties_h), torch.zeros(dh_p, dtype=torch.float64)) if drk_sc != 0.0 else torch.zeros(dh_p, dtype=torch.float64)
                        sum_ddk = ddkv_arg[b, h, p, :, 0].sum(dim=0) if ddkv_arg is not None else torch.zeros(dh_p, dtype=torch.float64)
                        sum_ddv = ddkv_arg[b, h, p, :, 1].sum(dim=0) if ddkv_arg is not None else torch.zeros(dh_p, dtype=torch.float64)
                        dk_mean = (dkvbs_m[b, h, p, 0] - sum_ddk - dk_rad_sum) / P_p
                        dv_base = dkvbs_m[b, h, p, 1] - sum_ddv / P_p
                        for j in range(P_p):
                            tj = int(idx_j[j].item())
                            dk_pm[b, tj, h] += dk_mean + (drk_sc * dkl_h[j] if j in ties_h else 0.0) + (ddkv_arg[b, h, p, j, 0] if ddkv_arg is not None else 0.0)
                            dv_pm[b, tj, h] += dv_base + (ddkv_arg[b, h, p, j, 1] if ddkv_arg is not None else 0.0)

            mir_p = (dq_pm, dk_pm, dv_pm, dg_pm)
            err_pm = max(float((a - b).abs().max().item()) for a, b in zip(aut_p, mir_p))
            assert err_pm <= 1e-8, f"paged_secant CUDA-bwd algebraic mirror err {err_pm} for rank_r={rank_r}, k_amp={k_amp}"
            ps_bwd_mirror_err = max(ps_bwd_mirror_err, err_pm)

    # B8 Regression: Zero-sync Jacobi SVD spy (0 linalg/svd/eigh/qr/local_scalar_dense/nonzero + <1e-11 accuracy!)
    from torch.utils._python_dispatch import TorchDispatchMode as _TDM

    class _LinalgSpy(_TDM):
        def __init__(self) -> None:
            self.bad: list[str] = []

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            nm = str(func)
            if any(tok in nm for tok in ("linalg", "svd", "eigh", "geqrf", "orgqr", "local_scalar_dense", "nonzero")):
                self.bad.append(nm)
            return func(*args, **(kwargs or {}))

    for p_sz, dh_sz, rr_sz in ((4, 8, 2), (6, 8, 2), (7, 16, 3), (8, 4, 2), (16, 64, 4)):
        dk_j = torch.randn(2, 2, 3, p_sz, dh_sz, dtype=torch.float64)
        dv_j = torch.randn(2, 2, 3, p_sz, dh_sz, dtype=torch.float64)
        dv_j[:, :, 0, 2:] = dv_j[:, :, 0, :1]
        dv_j[:, :, 1].zero_()
        pv_j = torch.ones((2, 3), dtype=torch.uint8)
        with _LinalgSpy() as spy_j:
            u_j, _ = _v73_thin_qr_secant_proj(dk_j, dv_j, pv_j, rr_sz)
        assert len(spy_j.bad) == 0, f"B8: Forbidden sync/linalg ops in _v73_thin_qr_secant_proj: {spy_j.bad}"
        c_j = dv_j.transpose(-1, -2) @ dk_j
        u_ref_j, _, _ = torch.linalg.svd(c_j, full_matrices=False)
        u_ref_j = u_ref_j[..., :, :min(rr_sz, p_sz, dh_sz)]
        err_j = float(((u_j @ (u_j.transpose(-1, -2) @ c_j)) - (u_ref_j @ (u_ref_j.transpose(-1, -2) @ c_j))).abs().max().item())
        assert err_j < 1e-11, f"B8: Jacobi SVD subspace error {err_j} for P={p_sz}, d={dh_sz}, r={rr_sz}"

    # B8 Round 2 Astra Repro: Small orthogonal component (1/262144) carrying entire covariance MUST survive FP64 MGS!
    dk_repro = torch.zeros(1, 1, 1, 4, 4, dtype=torch.float32)
    dv_repro = torch.zeros(1, 1, 1, 4, 4, dtype=torch.float32)
    dk_repro[0, 0, 0, :, 0] = torch.tensor([-1.0, 1.0, 1.0, -1.0])
    dv_repro[0, 0, 0, :, 0] = torch.tensor([262144.0, 262144.0, -262144.0, -262144.0])
    dv_repro[0, 0, 0, :, 1] = torch.tensor([0.0, 1.0, 0.0, -1.0])
    pv_repro = torch.ones((1, 1), dtype=torch.uint8)
    with _LinalgSpy() as spy_r:
        u_rep, _ = _v73_thin_qr_secant_proj(dk_repro, dv_repro, pv_repro, 1)
    assert len(spy_r.bad) == 0
    c_rep = dv_repro.double().transpose(-1, -2) @ dk_repro.double()
    u_ref_r, _, _ = torch.linalg.svd(c_rep, full_matrices=False)
    u_ref_r = u_ref_r[..., :, :1]
    proj_got = u_rep.double() @ (u_rep.double().transpose(-1, -2) @ c_rep)
    proj_ref = u_ref_r @ (u_ref_r.transpose(-1, -2) @ c_rep)
    assert float(proj_got.abs().max().item()) > 1.0, f"B8 repro collapsed to zero: {proj_got}"
    assert float((proj_got - proj_ref).abs().max().item()) <= 1e-5, f"B8 repro mismatch vs SVD!"

    # New-1 Regression: Final-token NaN in v MUST NOT contaminate earlier tokens or other documents!
    for doc_n1 in (None, torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long)):
        q_n1 = torch.randn(1, 16, 2, 8, dtype=torch.float32)
        k_n1 = torch.randn(1, 16, 2, 8, dtype=torch.float32)
        v_n1_clean = torch.randn(1, 16, 2, 8, dtype=torch.float32)
        v_n1_nan = v_n1_clean.clone()
        v_n1_nan[0, -1, 0, 0] = float("nan")
        y_n1_c = v73_paged_secant_flash_cuda(q_n1, k_n1, v_n1_clean, window_size=4, page_size=4, secant_rank=7, doc_ids=doc_n1)
        y_n1_b = v73_paged_secant_flash_cuda(q_n1, k_n1, v_n1_nan, window_size=4, page_size=4, secant_rank=7, doc_ids=doc_n1)
        assert torch.equal(y_n1_c[:, :-1], y_n1_b[:, :-1]), "New-1: Final-token NaN leaked into earlier tokens/docs!"
        assert bool(torch.isnan(y_n1_b[0, -1, 0, 0]).item()) and bool(torch.isfinite(y_n1_b[:, :-1]).all().item())

    # B7 Regression: Autocast BF16 truncated-rank (rank_mode == 2) paged_secant fwd + bwd!
    q_ac = torch.randn(1, 16, 2, 8, dtype=torch.float32, requires_grad=True)
    k_ac = torch.randn(1, 16, 2, 8, dtype=torch.float32, requires_grad=True)
    v_ac = torch.randn(1, 16, 2, 8, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_ac = v73_paged_secant_flash_cuda(q_ac, k_ac, v_ac, window_size=4, page_size=6, secant_rank=2)
    assert bool(torch.isfinite(y_ac).all().item())
    y_ac.float().square().sum().backward()
    assert all(t.grad is not None and bool(torch.isfinite(t.grad).all().item()) for t in (q_ac, k_ac, v_ac))

    # B9 Regression: Strictly per-doc power-of-2 v_scale -> BIT-EXACT 0.0 cross-doc leakage when Doc 1 has |v|=1e12 / 1e30!
    for dt_b9 in (torch.float32, torch.bfloat16):
        for v_big in (1.0e12, 1.0e30):
            q_b9 = torch.randn(1, 20, 2, 8, dtype=dt_b9)
            k_b9 = torch.randn(1, 20, 2, 8, dtype=dt_b9)
            v_b9_base = torch.randn(1, 20, 2, 8, dtype=dt_b9)
            v_b9_huge = v_b9_base.clone()
            v_b9_huge[:, 10:] = (torch.randn(1, 10, 2, 8, dtype=torch.float32) * v_big).to(dtype=dt_b9)
            doc_b9 = torch.zeros(1, 20, dtype=torch.long)
            doc_b9[:, 10:] = 1
            y_b9_0 = v73_paged_secant_flash_cuda(q_b9, k_b9, v_b9_base, window_size=4, page_size=4, secant_rank=7, doc_ids=doc_b9)
            y_b9_1 = v73_paged_secant_flash_cuda(q_b9, k_b9, v_b9_huge, window_size=4, page_size=4, secant_rank=7, doc_ids=doc_b9)
            assert torch.equal(y_b9_0[:, :10], y_b9_1[:, :10]), f"B9: Cross-doc v_scale leakage for dt={dt_b9}, v_big={v_big}!"
            assert bool(torch.isfinite(y_b9_1).all().item())

    # B10 Regression: Symmetric tied keys [-a, +a, -a, +a] receive equal 1/4 share of d_r_k!
    q_tie = torch.randn(1, 12, 2, 8, dtype=torch.float64, requires_grad=True)
    a_tie = torch.randn(8, dtype=torch.float64)
    k_tie_data = torch.randn(1, 12, 2, 8, dtype=torch.float64)
    for hj in range(2):
        k_tie_data[0, 0, hj] = -a_tie
        k_tie_data[0, 1, hj] = a_tie
        k_tie_data[0, 2, hj] = -a_tie
        k_tie_data[0, 3, hj] = a_tie
    k_tie = k_tie_data.clone().requires_grad_(True)
    v_tie = torch.randn(1, 12, 2, 8, dtype=torch.float64, requires_grad=True)
    y_tie = v73_paged_secant_flash_cuda(q_tie, k_tie, v_tie, window_size=4, page_size=4, secant_rank=0)
    y_tie[:, 8:].square().sum().backward()
    assert k_tie.grad is not None
    # Keys 0 and 2 are identical (-a) and keys 1 and 3 are identical (+a); tied r_k split preserves exact symmetry!
    assert float((k_tie.grad[0, 0] - k_tie.grad[0, 2]).abs().max().item()) <= 1e-12
    assert float((k_tie.grad[0, 1] - k_tie.grad[0, 3]).abs().max().item()) <= 1e-12

    # ---- 7. Pillar 4: Fused Multi-Tensor O6 Pre-NS & Post-NS ----
    # 7a. Extreme scales (1e-30, 1e+30, subnormal 1e-42, exact zero, NaN fail-closed -> x0 strictly 0.0!)
    g_o6 = torch.randn(5, 130, dtype=torch.float32)
    g_o6[0] *= 1.0e-30
    g_o6[1] *= 1.0e+30
    g_o6[2] = torch.full((130,), 1.0e-42, dtype=torch.float32)
    g_o6[3].zero_()
    g_o6[4, 7] = float("nan")
    m_o6 = torch.zeros_like(g_o6)
    m_o6_orig = m_o6.clone()
    x0_dry, ge_dry, fe_dry, fg_dry, sg_dry, fsg_dry, nnz_dry, fin_dry = v73_o6_pre_ns_fused_cuda(
        g_o6, m_o6, beta=0.9, nesterov=True, eps=0.0, out_dtype=torch.bfloat16, commit_mom=False
    )
    assert torch.equal(m_o6, m_o6_orig), "commit_mom=False mutated mom_fp32!"
    assert [int(x) for x in fin_dry.tolist()] == [1, 1, 1, 1, 0]
    assert int(nnz_dry[3].item()) == 0 and int(nnz_dry[0].item()) == 130
    assert bool(torch.isfinite(x0_dry).all().item()) and float(x0_dry[4].abs().max().item()) == 0.0, "Nonfinite block must emit exact 0.0 X0!"
    for bi in (0, 1, 2):
        nrm_x0 = float(torch.linalg.vector_norm(x0_dry[bi].double()).item())
        assert 0.9 <= nrm_x0 <= 1.0 + 1e-2, f"Unexpected X0 norm {nrm_x0} on extreme scale block {bi}"
    assert float(fe_dry[0].item()) > 0.0 and float(fe_dry[1].item()) > 1e29 and float(fe_dry[2].item()) > 0.0

    # 7b. Blocked-64 Higham IP parity vs pilot_qwen35_0p8b_v70._fp32_ip_and_abs_f64 (incl. subnormal 1e-42 & NaN!)
    y_o6 = torch.randn(5, 130, dtype=torch.float32)
    ip_mk, abs_mk, ysq_mk, fin_y_mk = v73_o6_post_ns_higham_ip_cuda(y_o6, g_o6, sg_dry)
    assert [int(x) for x in fin_y_mk.tolist()] == [1, 1, 1, 1, 0]
    for bi in (0, 1, 2, 3):
        g_sc_ref = (g_o6[bi].double() / float(sg_dry[bi].item())).float().unsqueeze(0)
        ip_ref_t, abs_ref_t = pilot70._fp32_ip_and_abs_f64(g_sc_ref, y_o6[bi].unsqueeze(0))
        ip_ref = float(ip_ref_t.item())
        abs_ref = float(abs_ref_t.item())
        assert abs(float(ip_mk[bi].item()) - ip_ref) <= 1e-7 * max(1.0, abs(abs_ref))
        assert abs(float(abs_mk[bi].item()) - abs_ref) <= 1e-7 * max(1.0, abs(abs_ref))

    # 7c. Guard update: WD + box + BF16 shadow + commit=False/True + NaN/Inf under box_bounds MUST fail closed!
    w_o6 = torch.randn(3, 64, dtype=torch.float32)
    w_o6_orig = w_o6.clone()
    sh_o6 = torch.zeros_like(w_o6, dtype=torch.bfloat16)
    u_o6 = torch.randn(3, 64, dtype=torch.float32)
    u_o6[1, 3] = float("nan")
    u_o6[2, 5] = float("inf")
    st_o6 = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32)
    wd_o6 = torch.tensor([0.99, 0.99, 0.99], dtype=torch.float32)
    fin_g0 = v73_o6_post_ns_guard_update_fused_cuda(
        w_o6, u_o6, st_o6, wd_o6, w_bf16_shadow=sh_o6, box_bounds=(-0.5, 0.5), commit=False
    )
    assert torch.equal(w_o6, w_o6_orig) and [int(x) for x in fin_g0.tolist()] == [1, 0, 0]
    u_o6_ok = torch.randn(3, 64, dtype=torch.float32)
    fin_g1 = v73_o6_post_ns_guard_update_fused_cuda(
        w_o6, u_o6_ok, st_o6, wd_o6, w_bf16_shadow=sh_o6, box_bounds=(-0.5, 0.5), commit=True
    )
    assert [int(x) for x in fin_g1.tolist()] == [1, 1, 1]
    expected_w = (w_o6_orig * 0.99 - 0.1 * u_o6_ok).clamp(-0.5, 0.5)
    assert float((w_o6 - expected_w).abs().max().item()) <= 1e-6
    assert torch.equal(sh_o6, w_o6.to(torch.bfloat16))

    # B11 Regression: Zero mutation on nonfinite O6 blocks (mom_fp32 AND w_fp32/w_bf16_shadow incl. 3.4e38 -> BF16 Inf!)
    g_b11 = torch.randn(4, 32, dtype=torch.float32)
    g_b11[1, 3] = float("nan")
    g_b11[2, 7] = float("inf")
    g_b11[3].zero_()
    m_b11 = torch.randn(4, 32, dtype=torch.float32)
    m_b11_orig = m_b11.clone()
    _, _, _, _, _, _, _, fin_b11 = v73_o6_pre_ns_fused_cuda(
        g_b11, m_b11, beta=0.9, nesterov=True, eps=0.0, out_dtype=torch.bfloat16, commit_mom=True
    )
    assert [int(x) for x in fin_b11.tolist()] == [1, 0, 0, 1]
    assert torch.equal(m_b11[1], m_b11_orig[1]) and torch.equal(m_b11[2], m_b11_orig[2]), "B11: nonfinite block mutated mom_fp32!"
    assert not torch.equal(m_b11[0], m_b11_orig[0]) and not torch.equal(m_b11[3], m_b11_orig[3])

    w_b11 = torch.randn(3, 32, dtype=torch.float32)
    w_b11[1, 0] = 3.4e38  # Finite FP32, overflows BF16 shadow (max ~3.3895e38 -> Inf!)
    w_b11_orig = w_b11.clone()
    sh_b11 = torch.ones_like(w_b11, dtype=torch.bfloat16)
    sh_b11_orig = sh_b11.clone()
    u_b11 = torch.zeros_like(w_b11)
    u_b11[0].fill_(0.5)
    u_b11[2, 4] = float("nan")
    fin_b11_u = v73_o6_post_ns_guard_update_fused_cuda(
        w_b11, u_b11, torch.tensor([0.1, 0.0, 0.1]), torch.tensor([1.0, 1.0, 1.0]),
        w_bf16_shadow=sh_b11, commit=True,
    )
    assert [int(x) for x in fin_b11_u.tolist()] == [1, 0, 0], f"B11: BF16 shadow overflow not caught: {fin_b11_u.tolist()}"
    assert torch.equal(w_b11[1], w_b11_orig[1]) and torch.equal(sh_b11[1], sh_b11_orig[1]), "B11: BF16-overflow block mutated!"
    assert torch.equal(w_b11[2], w_b11_orig[2]) and torch.equal(sh_b11[2], sh_b11_orig[2]), "B11: NaN block mutated!"
    assert not torch.equal(w_b11[0], w_b11_orig[0]) and torch.equal(sh_b11[0], w_b11[0].to(torch.bfloat16))

    # B12 Regression: Strict inward BF16 rounding margin ||X0_bf16||_F <= 1.0 (adversarial 9 equal entries!)
    for d_adv in (9, 17, 256, 1024):
        g_adv = torch.ones((3, d_adv), dtype=torch.float32)
        g_adv[1].fill_(3.0)
        g_adv[2].fill_(1.0e-20)
        m_adv = torch.zeros_like(g_adv)
        x0_adv, _, _, _, _, _, _, fin_adv = v73_o6_pre_ns_fused_cuda(
            g_adv, m_adv, beta=0.0, nesterov=False, eps=0.0, out_dtype=torch.bfloat16, commit_mom=False
        )
        assert [int(x) for x in fin_adv.tolist()] == [1, 1, 1]
        for bi in range(3):
            nrm_adv = float(torch.linalg.vector_norm(x0_adv[bi].double()).item())
            assert nrm_adv <= 1.0, f"B12: BF16 X0 norm {nrm_adv} > 1.0 for d={d_adv}, blk={bi}!"

    # Sec 3 Regression: Empty O6 tensors (0, 16) and (3, 0) handled cleanly
    for shp_e in ((0, 16), (3, 0)):
        ge_e = torch.empty(shp_e, dtype=torch.float32)
        me_e = torch.empty(shp_e, dtype=torch.float32)
        x0_e, _, _, _, sg_e, _, _, fin_e = v73_o6_pre_ns_fused_cuda(ge_e, me_e, beta=0.9, commit_mom=True)
        assert tuple(x0_e.shape) == shp_e and int(fin_e.numel()) == shp_e[0]
        ip_e, _, _, fin_ye = v73_o6_post_ns_higham_ip_cuda(ge_e, ge_e, sg_e)
        assert int(ip_e.numel()) == shp_e[0] and int(fin_ye.numel()) == shp_e[0]
        fin_ue = v73_o6_post_ns_guard_update_fused_cuda(
            ge_e, ge_e, torch.ones((shp_e[0],)), torch.ones((shp_e[0],)), commit=True
        )
        assert int(fin_ue.numel()) == shp_e[0]

    # B13 Regression (Standalone End-to-End Pillar 4 Matrix Step + Atomic Rollback!)
    w_s13 = torch.randn(3, 8, 12, dtype=torch.float32)
    w_s13_orig = w_s13.clone()
    sh_s13 = w_s13.to(torch.bfloat16)
    g_s13 = torch.randn(3, 8, 12, dtype=torch.float32)
    m_s13 = torch.zeros_like(w_s13)
    res_ok13 = v73_o6_matrix_step_fused_cuda(
        w_s13, g_s13, m_s13, lr=0.01, weight_decay=0.01, beta=0.9, nesterov=True,
        rms_floor=1e-3, guard_gamma=0.25, w_bf16_shadow=sh_s13, box_bounds=(-2.0, 2.0),
        use_bf16_ns=False, commit=True,
    )
    assert res_ok13["committed"] is True and res_ok13["all_finite"] is True
    assert not torch.equal(w_s13, w_s13_orig) and torch.equal(sh_s13, w_s13.to(torch.bfloat16))
    # Atomic rollback on nonfinite grad -> ZERO mutation of w, sh, and mom!
    w_rb = w_s13.clone()
    sh_rb = sh_s13.clone()
    m_rb = m_s13.clone()
    g_bad13 = g_s13.clone()
    g_bad13[2, 1, 1] = float("nan")
    res_rb13 = v73_o6_matrix_step_fused_cuda(
        w_rb, g_bad13, m_rb, lr=0.01, weight_decay=0.01, beta=0.9,
        w_bf16_shadow=sh_rb, use_bf16_ns=False, commit=True,
    )
    assert res_rb13["committed"] is False and res_rb13["all_finite"] is False
    assert torch.equal(w_rb, w_s13) and torch.equal(sh_rb, sh_s13) and torch.equal(m_rb, m_s13)
    # B13 writability & aliasing rejection BEFORE mutating weights!
    w_exp_chk = w_s13.clone()
    sh_exp_chk = sh_s13.clone()
    m_expanded = torch.zeros(1, 8, 12, dtype=torch.float32).expand(3, 8, 12)
    for bad_m in (m_expanded, w_exp_chk):
        try:
            v73_o6_matrix_step_fused_cuda(
                w_exp_chk, g_s13, bad_m, lr=0.01, weight_decay=0.01, beta=0.9,
                w_bf16_shadow=sh_exp_chk, use_bf16_ns=False, commit=True,
            )
            raise AssertionError("B13: Expected RuntimeError for expanded/aliased mom_fp32!")
        except RuntimeError:
            pass
        assert torch.equal(w_exp_chk, w_s13) and torch.equal(sh_exp_chk, sh_s13), "B13: Mutated weights before rejecting bad mom_fp32!"

    # ---- 8. Opt-In Model + Optimizer Hooks (`enable_v73_register_fusion=True`) + Legacy Default Preservation ----
    import copy as _copy
    s_cfg = mb70.ChordV70Config(
        vocab_size=32, hidden_size=32, ffn_size=64, n_macro_blocks=1, delta_per_macro=1,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=8, delta_head_v_dim=8,
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8,
        attn_mode="paged_secant", window_size=4, page_size=4, secant_rank=7, page_open_tol=None,
        use_clos3=False,
    )
    stu = mb70.ChordV70Model(s_cfg)
    t_cfg2 = mb70.QwenHybridTeacherConfig(
        vocab_size=32, hidden_size=32, ffn_size=64, n_macro_blocks=1, delta_per_macro=1,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=8, delta_head_v_dim=8,
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8,
    )
    tch = mb70.QwenHybridTeacher(t_cfg2)

    # Default enable_v73_register_fusion=False MUST leave all v7.3 hook counts == 0!
    inf_leg = enable_chord_v70_megakernel(stu, compile_extension=False, allow_cpu_hooks=True)
    assert inf_leg["v73_register_fusion_enabled"] is False
    assert inf_leg["v73_swiglu_hooked"] == 0 and inf_leg["v73_rmsnorm_hooked"] == 0 and inf_leg["v73_paged_secant_hooked"] == 0
    assert disable_chord_v70_megakernel(stu) == 3

    # Opt-in enable_v73_register_fusion=True WITH real ChunkedVocabO6Optimizer (B13!)
    opt_v73 = pilot70.ChunkedVocabO6Optimizer(
        pilot70.build_v70_atg_param_groups(stu, base_lr=1e-2, base_wd=0.01),
        lr=1e-2, weight_decay=0.01, rms_floor=0.0, guard_gamma=0.25, fast_mode=False, vocab_row_chunk=16, fp32_ns=True,
    )
    inf_s1 = enable_chord_v70_megakernel(
        stu, optimizer=opt_v73, compile_extension=False, allow_cpu_hooks=True, enable_v73_register_fusion=True
    )
    inf_s2 = enable_chord_v70_megakernel(
        stu, optimizer=opt_v73, compile_extension=False, allow_cpu_hooks=True, enable_v73_register_fusion=True
    )
    assert inf_s1["v73_register_fusion_enabled"] is True and inf_s1 == inf_s2
    assert inf_s1["v73_swiglu_hooked"] >= 2 and inf_s1["v73_rmsnorm_hooked"] >= 4 and inf_s1["v73_paged_secant_hooked"] == 1
    assert inf_s1["v73_trace_roots_hooked"] >= 3 and inf_s1["v73_o6_fused_attached"] is True
    inf_t1 = enable_chord_v70_megakernel(tch, compile_extension=False, allow_cpu_hooks=True, enable_v73_register_fusion=True)
    assert inf_t1["v73_qwen_delta_wy_hooked"] == 1 and inf_t1["qwen_delta_hooked"] == 0
    assert inf_t1["v73_swiglu_hooked"] >= 2 and inf_t1["v73_rmsnorm_hooked"] >= 4

    inp_t = torch.randint(0, 32, (2, 16))
    doc_t = torch.zeros(2, 16, dtype=torch.long)
    doc_t[1, 8:] = 1

    # Sec 3 Regression: Model-level return_trace=True AND attn _need_cert=True MUST bypass ALL hooked RMSNormV70s!
    rmsnorm_v73_hits = [0]
    _orig_v73_rmsnorm_fn = v73_res_rmsnorm_cuda
    def _spy_v73_rmsnorm(*a: Any, **kw: Any) -> Any:
        rmsnorm_v73_hits[0] += 1
        return _orig_v73_rmsnorm_fn(*a, **kw)
    globals()["v73_res_rmsnorm_cuda"] = _spy_v73_rmsnorm
    try:
        y_st_hk, tr_st = stu(inp_t, doc_ids=doc_t, return_trace=True)
        assert "macro_traces" in tr_st and bool(torch.isfinite(y_st_hk).all().item())
        assert rmsnorm_v73_hits[0] == 0, f"return_trace=True failed to bypass RMSNormV70 hooks ({rmsnorm_v73_hits[0]} hits)!"
        attn_mod0 = next(m for m in stu.modules() if isinstance(m, mb70.PositiveNullAnchorPagedAttentionV70))
        x_at = torch.randn(2, 16, 32)
        y_at_c, cert_at = attn_mod0(x_at, doc_ids=doc_t, return_trace=False, _need_cert=True)
        assert bool(torch.isfinite(y_at_c).all().item()) and isinstance(cert_at, dict)
        assert rmsnorm_v73_hits[0] == 0, f"_need_cert=True failed to bypass child q_norm/k_norm hooks ({rmsnorm_v73_hits[0]} hits)!"
    finally:
        globals()["v73_res_rmsnorm_cuda"] = _orig_v73_rmsnorm_fn

    y_tc_hk, tr_tc = tch(inp_t, doc_ids=doc_t, return_trace=True)
    assert "macro_traces" in tr_tc and bool(torch.isfinite(y_tc_hk).all().item())
    stu(inp_t, doc_ids=doc_t).square().mean().backward()
    assert opt_v73.step() is True, "B13: ChunkedVocabO6Optimizer step with Pillar 4 O6 hook failed!"
    assert opt_v73.core_opt is not None
    opt_h13 = opt_v73.core_opt.__dict__["_v70_mk_v73_opt_hooks"]
    assert int(opt_h13["pre_ns_calls"]) > 0, "B13: Pillar 4 pre_ns never executed during optimizer.step()!"
    assert int(opt_h13["higham_ip_calls"]) > 0, "B13: Pillar 4 higham_ip never executed during optimizer.step()!"
    assert int(opt_h13["guard_update_calls"]) > 0, "B13: Pillar 4 guard_update never executed during optimizer.step()!"
    # B13 atomic rollback on NaN grad in a rect_matrix param -> ZERO mutation of ANY param!
    stu_snap = [p.detach().clone() for p in stu.parameters()]
    stu.zero_grad(set_to_none=True)
    stu(inp_t, doc_ids=doc_t).square().mean().backward()
    first_rect_p = next(p for g in opt_v73.core_opt.param_groups if g.get("kind") == "rect_matrix" for p in g["params"])
    assert first_rect_p.grad is not None
    first_rect_p.grad.data.view(-1)[0] = float("nan")
    assert opt_v73.step() is False, "B13: Expected atomic abort on NaN rect_matrix grad!"
    for p_cur, p_sn in zip(stu.parameters(), stu_snap):
        assert torch.equal(p_cur.detach(), p_sn), "B13: Nonfinite rect_matrix grad mutated model weights!"
    stu.zero_grad(set_to_none=True)

    # Round 4 B13 Regression A: v73_o6_matrix_step_fused_cuda rejects unsupported grad dtype (FP8/int32)
    # with ZERO mutation to w_fp32, mom_fp32, or w_bf16_shadow!
    w_r4 = torch.randn(2, 8, 8, dtype=torch.float32)
    m_r4 = torch.ones_like(w_r4)
    sh_r4 = w_r4.to(torch.bfloat16)
    w_r4_orig, m_r4_orig, sh_r4_orig = w_r4.clone(), m_r4.clone(), sh_r4.clone()
    bad_grad_dts: list[torch.dtype] = [torch.int32]
    if hasattr(torch, "float8_e4m3fn"):
        bad_grad_dts.append(torch.float8_e4m3fn)
    for bdt in bad_grad_dts:
        g_bad = torch.ones(2, 8, 8, dtype=torch.float32).to(dtype=bdt)
        got_err = False
        try:
            v73_o6_matrix_step_fused_cuda(
                w_r4, g_bad, m_r4, lr=0.01, weight_decay=0.01, beta=0.9,
                w_bf16_shadow=sh_r4, commit=True,
            )
        except ValueError:
            got_err = True
        assert got_err, f"B13: Expected ValueError on unsupported grad dtype {bdt}"
        assert torch.equal(w_r4, w_r4_orig) and torch.equal(m_r4, m_r4_orig) and torch.equal(sh_r4, sh_r4_orig)

    # Round 4 B13 Regression B: Injected exception on FIRST rectangular commit in _hooked_v73_core_step
    # MUST roll back BOTH 1D/vector AND rect_matrix weights, states, steps, and ALL counters bit-exact!
    core_o = opt_v73.core_opt
    assert core_o is not None
    stu.zero_grad(set_to_none=True)
    stu(inp_t, doc_ids=doc_t).square().mean().backward()
    w_pre_boom = [p.detach().clone() for g in core_o.param_groups for p in g["params"]]
    st_pre_boom = {
        id(p): (
            None
            if p not in core_o.state
            else {k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in dict.items(core_o.state[p])}
        )
        for g in core_o.param_groups
        for p in g["params"]
    }
    ctrs_pre_boom = (
        int(core_o.guard_checks),
        int(core_o.guard_restarts),
        int(core_o.nonfinite_skips),
        int(core_o._ns_steps_executed_host),
        int(core_o._off_cadence_steps_host),
    )
    _orig_guard_upd_r4 = v73_o6_post_ns_guard_update_fused_cuda
    def _boom_on_commit_r4(*a: Any, **kw: Any) -> Any:
        if kw.get("commit", False):
            raise RuntimeError("R4 injected rect commit failure")
        return _orig_guard_upd_r4(*a, **kw)
    globals()["v73_o6_post_ns_guard_update_fused_cuda"] = _boom_on_commit_r4
    boom_caught = False
    try:
        core_o.step()
    except RuntimeError as _exc_r4:
        boom_caught = "R4 injected rect commit failure" in str(_exc_r4)
    finally:
        globals()["v73_o6_post_ns_guard_update_fused_cuda"] = _orig_guard_upd_r4
    assert boom_caught, "B13: Injected rectangular commit exception was not raised!"
    for p_chk, w_exp in zip((p for g in core_o.param_groups for p in g["params"]), w_pre_boom):
        assert torch.equal(p_chk.detach(), w_exp), "B13: Injected rect commit failure left weights mutated!"
        st_exp = st_pre_boom[id(p_chk)]
        if st_exp is None:
            assert p_chk not in core_o.state, "B13: Injected rect commit failure left stray state entry!"
        else:
            assert p_chk in core_o.state
            for k_e, v_e in st_exp.items():
                v_cur = dict.__getitem__(core_o.state[p_chk], k_e)
                if isinstance(v_e, torch.Tensor):
                    assert torch.equal(v_cur, v_e), f"B13: State tensor {k_e} mutated after injected commit failure!"
                else:
                    assert v_cur == v_e, f"B13: State scalar {k_e} mutated ({v_cur} != {v_e}) after injected commit failure!"
    assert (
        int(core_o.guard_checks),
        int(core_o.guard_restarts),
        int(core_o.nonfinite_skips),
        int(core_o._ns_steps_executed_host),
        int(core_o._off_cadence_steps_host),
    ) == ctrs_pre_boom, "B13: Optimizer counters mutated after injected commit failure!"

    # Round 4 B13 Regression C: Overlapping active/inactive parameter MUST be rejected upfront with 0 mutation!
    opt67_r4 = _import_sibling("optim_chord_v67", V67_DIR, "benchmarks.v6_7_colab")
    ov_base = torch.randn(4, 4, dtype=torch.float32)
    p_act_ov = nn.Parameter(ov_base.view(4, 4))
    p_inact_ov = nn.Parameter(ov_base.view(4, 4))
    p_act_ov.grad = torch.ones_like(p_act_ov)
    p_inact_ov.grad = None
    ov_orig = ov_base.clone()
    opt_ov = opt67_r4.ChordATGOptim(
        [{"params": [p_act_ov, p_inact_ov], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.0}],
        mode="O6",
    )
    assert _enable_v73_core_o6_internal(opt_ov, allow_cpu_hooks=True)
    ov_caught = False
    try:
        opt_ov.step()
    except ValueError:
        ov_caught = True
    assert ov_caught, "B13: Overlapping active/inactive parameters were not rejected by _hooked_v73_core_step!"
    assert torch.equal(ov_base, ov_orig), "B13: Overlapping active/inactive check mutated weights!"
    del opt_ov, p_act_ov, p_inact_ov, ov_base, ov_orig

    stu.zero_grad(set_to_none=True)
    tch(inp_t, doc_ids=doc_t).square().mean().backward()

    # Sec 3 Regression: Toggling enable_v73_register_fusion=False TOGETHER with enable_delta=False &
    # enable_rmsnorm_gated=False MUST leave ZERO stale v7.3 hooks on BOTH stu AND tch!
    inf_tog = enable_chord_v70_megakernel(
        stu, optimizer=opt_v73, compile_extension=False, allow_cpu_hooks=True,
        enable_v73_register_fusion=False, enable_delta=False, enable_rmsnorm_gated=False,
    )
    inf_tog_t = enable_chord_v70_megakernel(
        tch, compile_extension=False, allow_cpu_hooks=True,
        enable_v73_register_fusion=False, enable_delta=False, enable_rmsnorm_gated=False,
    )
    assert inf_tog["v73_register_fusion_enabled"] is False and inf_tog["v73_o6_fused_attached"] is False
    assert inf_tog_t["v73_register_fusion_enabled"] is False
    assert "_v70_mk_v73_opt_hooks" not in opt_v73.core_opt.__dict__
    assert "_guarded_matrix_direction" not in opt_v73.core_opt.__dict__
    assert "step" not in opt_v73.core_opt.__dict__
    for _mod_root in (stu, tch):
        for _m in _mod_root.modules():
            _h = _m.__dict__.get("_v70_mk_hooks")
            if isinstance(_h, dict):
                assert _h["wrapper_fn"] not in (
                    _hooked_v73_swiglu_forward, _hooked_v73_rmsnorm_forward,
                    _hooked_v73_paged_secant_attn_forward, _hooked_v73_trace_root_forward,
                    _hooked_v73_qwen_delta_wy_forward, _hooked_v73_rmsnorm_gated_forward,
                    _hooked_delta_bank_forward, _hooked_qwen_delta_forward, _hooked_rmsnorm_gated_forward,
                ), f"Stale hook left on {type(_m).__name__} after disabling fusion+delta+rmsnorm_gated!"

    # Re-enable v7.3 for deepcopy + full disable + weakref GC test
    enable_chord_v70_megakernel(stu, optimizer=opt_v73, compile_extension=False, allow_cpu_hooks=True, enable_v73_register_fusion=True)
    enable_chord_v70_megakernel(tch, compile_extension=False, allow_cpu_hooks=True, enable_v73_register_fusion=True)
    stu_cp = _copy.deepcopy(stu)
    assert disable_chord_v70_megakernel(stu_cp) > 0
    for _m in stu_cp.modules():
        assert "forward" not in _m.__dict__
    assert disable_chord_v70_megakernel(stu, optimizer=opt_v73) > 0 and disable_chord_v70_megakernel(stu, optimizer=opt_v73) == 0
    assert disable_chord_v70_megakernel(tch) > 0 and disable_chord_v70_megakernel(tch) == 0

    # Weakref GC check with BOTH model AND optimizer v7.3 hooks active
    enable_chord_v70_megakernel(stu, optimizer=opt_v73, compile_extension=False, allow_cpu_hooks=True, enable_v73_register_fusion=True)
    enable_chord_v70_megakernel(tch, compile_extension=False, allow_cpu_hooks=True, enable_v73_register_fusion=True)
    sr, tr, opt_r = weakref.ref(stu), weakref.ref(tch), weakref.ref(opt_v73)
    del stu, tch, stu_cp, opt_v73, core_o, _mod_root, _m, attn_mod0, first_rect_p, p_cur, p_sn, stu_snap, opt_h13, p_chk, w_exp, w_pre_boom, st_pre_boom
    gc.collect()
    assert sr() is None and tr() is None and opt_r() is None, "Strong reference leak detected in v7.3 megakernel hooks!"

    return {
        "family_c_ok": True,
        "delta_wy_max_err": wy_max_err,
        "delta_wy_bwd_mirror_err": wy_bwd_mirror_err,
        "paged_secant_max_rel_err": ps_max_err,
        "paged_secant_bwd_mirror_err": ps_bwd_mirror_err,
        "v73_hooks_weakref_gc_clean": True,
    }


def _self_test_live_cuda() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"live_cuda_skipped": True}
    build_v70_cuda_extension(strict=True)
    dev = torch.device("cuda")
    torch.manual_seed(7003)

    # Family A live CUDA check (FP32 & FP64)
    for dt, tol in ((torch.float64, 1e-11), (torch.float32, 1e-4)):
        b, m_out, a_mid, m_in, a_out, a_in = 8, 35, 6, 37, 8, 10
        b3_g = torch.randn(b, m_out, a_mid, device=dev, dtype=dt)
        b1_s = torch.randn(b, a_mid, m_in, device=dev, dtype=dt)
        x_var = torch.randn(a_mid, b, b, device=dev, dtype=dt)
        u_mat = torch.randn(m_out, m_in, device=dev, dtype=dt)
        y = v70_clos3_lsqr_matvec_cuda(b3_g, b1_s, x_var)
        y_ref = torch.einsum("ids,sij,jsn->dn", b3_g, x_var, b1_s)
        assert float((y - y_ref).abs().max().item()) <= tol
        r = v70_clos3_lsqr_rmatvec_cuda(b3_g, b1_s, u_mat)
        r_ref = torch.einsum("ids,dn,jsn->sij", b3_g, u_mat, b1_s)
        assert float((r - r_ref).abs().max().item()) <= tol

        gl_blk = torch.randn(m_out, b, a_out, device=dev, dtype=dt)
        y_s = torch.randn(b, a_mid, m_in, device=dev, dtype=dt)
        xb3 = torch.randn(b, a_out, a_mid, device=dev, dtype=dt)
        assert float((v70_clos3_b3_lsqr_matvec_cuda(gl_blk, y_s, xb3) - torch.einsum("dip,ips,isn->dn", gl_blk, xb3, y_s)).abs().max().item()) <= tol
        assert float((v70_clos3_b3_lsqr_rmatvec_cuda(gl_blk, y_s, u_mat) - torch.einsum("dip,dn,isn->ips", gl_blk, u_mat, y_s)).abs().max().item()) <= tol

        b1 = torch.randn(b, a_mid, a_in, device=dev, dtype=dt)
        b2 = torch.randn(a_mid, b, b, device=dev, dtype=dt)
        b3 = torch.randn(b, a_out, a_mid, device=dev, dtype=dt)
        w_tgt = torch.randn(b * a_out, b * a_in, device=dev, dtype=dt)
        err_c = v70_clos3_reconstruct_err_cuda(b1, b2, b3, w_tgt)
        c_ref = torch.einsum("ips,sij,jsq->ipjq", b3, b2, b1).reshape(b * a_out, b * a_in)
        err_ref = float(((c_ref.double() - w_tgt.double()) ** 2).sum().item())
        assert abs(float(err_c) - err_ref) <= tol * max(1.0, err_ref)

        ga = F.normalize(torch.randn(35, 67, device=dev, dtype=dt), dim=-1)
        cos_c, msk_c, deg_c = v70_swiglu_conflict_gram_cuda(ga, return_deg=True)
        assert float((cos_c - (ga.double() @ ga.double().T).to(dtype=dt)).abs().max().item()) <= tol
        assert not bool(msk_c.diag().any().item())
        assert torch.equal(deg_c, msk_c.to(torch.int32).sum(dim=1))

    # Family B live CUDA check: Delta, Conj4, RMSNormGated, Vocab O6
    mb70 = _import_sibling("chord_v70_macroblock", V70_DIR)
    q = torch.randn(2, 20, 2, 16, device=dev, dtype=torch.float32, requires_grad=True)
    k = torch.randn(2, 20, 2, 16, device=dev, dtype=torch.float32, requires_grad=True)
    v = torch.randn(2, 20, 4, 18, device=dev, dtype=torch.float32, requires_grad=True)
    a = torch.sigmoid(torch.randn(2, 20, 4, device=dev, dtype=torch.float32)).detach().requires_grad_(True)
    bt = torch.sigmoid(torch.randn(2, 20, 4, device=dev, dtype=torch.float32)).detach().requires_grad_(True)
    doc = torch.zeros(2, 20, device=dev, dtype=torch.long)
    doc[:, 10:] = 1
    out_c, sf_c = v70_delta_postread_cuda(q, k, v, a, bt, doc_ids=doc, return_final_state=True)
    out_r, sf_r, _ = mb70.run_gated_delta_recurrence(q.detach(), k.detach(), v.detach(), a.detach(), bt.detach(), doc_ids=doc)
    assert float((out_c - out_r).abs().max().item()) <= 1e-4
    assert float((sf_c - sf_r).abs().max().item()) <= 1e-4
    (out_c.square().mean() + sf_c.square().mean()).backward()
    assert all(t.grad is not None and bool(torch.isfinite(t.grad).all().item()) for t in (q, k, v, a, bt))

    # Conj4SiLU live CUDA B8 bit-exact m3==0 invariance + backward
    conv = mb70.SegConjConv4SiLU(channels=36, kernel_size=4).to(dev)
    with torch.no_grad():
        conv.w_a.normal_(0.0, 0.2)
        conv.w_b.normal_(0.0, 0.2)
        conv.w_c.zero_()
        conv.m2.fill_(1.0)
        conv.m3.zero_()
    xc_cu = torch.randn(2, 19, 36, device=dev, dtype=torch.float32, requires_grad=True)
    yc0 = v70_conj4_silu_cuda(xc_cu, conv.w_a, conv.w_b, conv.w_c, conv.b_a, conv.b_b, conv.b_c, conv.m2, conv.m3, doc_ids=doc[:, :19])
    with torch.no_grad():
        conv.w_c.copy_(conv.w_a)
    yc1 = v70_conj4_silu_cuda(xc_cu, conv.w_a, conv.w_b, conv.w_c, conv.b_a, conv.b_b, conv.b_c, conv.m2, conv.m3, doc_ids=doc[:, :19])
    assert float((yc0.detach() - yc1.detach()).abs().max().item()) == 0.0
    yc1.square().mean().backward()
    assert conv.m3.grad is not None and float(conv.m3.grad.abs().min().item()) > 0.0

    # RMSNormGated live CUDA forward + backward (FP32, FP16, mixed FP32-weight/FP16-act — closes B5!)
    for x_dt, w_dt, uo, atol_v in (
        (torch.float32, torch.float32, False, 1e-5),
        (torch.float16, torch.float32, False, 1e-3),
        (torch.float16, torch.float16, False, 1e-3),
        (torch.float16, torch.float32, True, 1e-3),
    ):
        rm_cu = mb70.RMSNormGatedV70(64, eps=1e-6, unit_offset=uo).to(device=dev, dtype=w_dt)
        xr_cu = torch.randn(2, 13, 64, device=dev, dtype=x_dt, requires_grad=True)
        zr_cu = torch.randn(2, 13, 64, device=dev, dtype=x_dt, requires_grad=True)
        xr_rf = xr_cu.detach().clone().requires_grad_(True)
        zr_rf = zr_cu.detach().clone().requires_grad_(True)
        w_rf = rm_cu.weight.detach().clone().requires_grad_(True)
        yr_cu = v70_rmsnorm_gated_cuda(xr_cu, zr_cu, rm_cu.weight, eps=1e-6, unit_offset=uo)
        rm_rf = mb70.RMSNormGatedV70(64, eps=1e-6, unit_offset=uo).to(device=dev, dtype=w_dt)
        with torch.no_grad():
            rm_rf.weight.copy_(w_rf)
        yr_rf = rm_rf(xr_rf, zr_rf)
        assert float((yr_cu.detach().float() - yr_rf.detach().float()).abs().max().item()) <= atol_v
        g_up = torch.randn_like(yr_cu)
        yr_cu.backward(g_up)
        yr_rf.backward(g_up)
        assert xr_cu.grad is not None and zr_cu.grad is not None and rm_cu.weight.grad is not None
        assert float((xr_cu.grad.float() - xr_rf.grad.float()).abs().max().item()) <= atol_v * 4.0
        assert float((zr_cu.grad.float() - zr_rf.grad.float()).abs().max().item()) <= atol_v * 4.0
        assert float((rm_cu.weight.grad.float() - rm_rf.weight.grad.float()).abs().max().item()) <= atol_v * 8.0

    # Chunked Vocab O6 live CUDA commit=False/True + version bump (FP32 AND FP16 p_chunk — closes B6!)
    for p_dt in (torch.float32, torch.float16):
        p_cu = torch.randn(64, 128, device=dev, dtype=p_dt)
        g_cu = torch.randn(64, 128, device=dev, dtype=p_dt)
        m_cu = torch.randn(64, 128, device=dev, dtype=torch.float32)
        p_ver0, m_ver0 = p_cu._version, m_cu._version
        st0 = v70_chunked_vocab_o6_step_cuda(
            p_cu, g_cu, m_cu, lr=1e-2, wd=0.01, beta=0.9, eps=1e-12, nesterov=True,
            r_star=1e-2, frob_floor=1e-3, guard_gamma=0.25, commit=False,
        )
        assert int(st0[0].item()) == 0 and p_cu._version == p_ver0 and m_cu._version == m_ver0
        st1 = v70_chunked_vocab_o6_step_cuda(
            p_cu, g_cu, m_cu, lr=1e-2, wd=0.01, beta=0.9, eps=1e-12, nesterov=True,
            r_star=1e-2, frob_floor=1e-3, guard_gamma=0.25, commit=True,
        )
        assert int(st1[0].item()) == 0 and p_cu._version > p_ver0 and m_cu._version > m_ver0

    # Family C (Chord v7.3) live CUDA checks across ALL 4 Pillars (BF16/FP16/FP32, fwd + bwd)!
    dt_v73 = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tol_v73 = 2e-2 if dt_v73 == torch.bfloat16 else 5e-3

    # Pillar 2A: SwiGLU (both 8-aligned BF16 vector path & odd-tail generic path)
    for shp in ((4, 64), (4, 53)):
        g_c = torch.randn(shp, device=dev, dtype=dt_v73, requires_grad=True)
        u_c = torch.randn(shp, device=dev, dtype=dt_v73, requires_grad=True)
        y_c = v73_swiglu_act_cuda(g_c, u_c)
        g_r = g_c.detach().float().requires_grad_(True)
        u_r = u_c.detach().float().requires_grad_(True)
        y_r = F.silu(g_r) * u_r
        assert float((y_c.float() - y_r).abs().max().item()) <= tol_v73
        dy_c = torch.randn_like(y_c)
        y_c.backward(dy_c)
        y_r.backward(dy_c.float())
        assert g_c.grad is not None and u_c.grad is not None
        assert float((g_c.grad.float() - g_r.grad).abs().max().item()) <= tol_v73 * 4.0
        assert float((u_c.grad.float() - u_r.grad).abs().max().item()) <= tol_v73 * 4.0

    # Pillar 2B: ResidualAdd + RMSNorm (fused + standalone, mixed BF16 act / FP32 weight)
    for d_rm in (64, 1024, 1100):
        x_rm = torch.randn(2, 5, d_rm, device=dev, dtype=dt_v73, requires_grad=True)
        r_rm = torch.randn(2, 5, d_rm, device=dev, dtype=dt_v73, requires_grad=True)
        w_rm = torch.randn(d_rm, device=dev, dtype=torch.float32, requires_grad=True)
        y_rm, h_rm = v73_res_rmsnorm_cuda(x_rm, r_rm, w_rm, eps=1e-6, unit_offset=True)
        h_ref = (x_rm.detach().float() + r_rm.detach().float()).to(dtype=dt_v73).float().requires_grad_(True)
        w_ref = w_rm.detach().clone().requires_grad_(True)
        y_ref = mb70.rms_norm_v70(h_ref, w_ref, eps=1e-6, unit_offset=True)
        assert float((y_rm.float() - y_ref).abs().max().item()) <= tol_v73 * 2.0
        assert float((h_rm.float() - h_ref).abs().max().item()) <= tol_v73
        (y_rm.float().square().mean() + 0.5 * h_rm.float().square().mean()).backward()
        assert x_rm.grad is not None and r_rm.grad is not None and w_rm.grad is not None
        assert bool(torch.isfinite(x_rm.grad).all().item()) and bool(torch.isfinite(w_rm.grad).all().item())

    # Pillar 2C: Q/K RMSNorm + Partial RoPE
    xq_c = torch.randn(2, 7, 4, 64, device=dev, dtype=dt_v73, requires_grad=True)
    wq_c = torch.randn(64, device=dev, dtype=torch.float32, requires_grad=True)
    yq_c = v73_qk_norm_partial_rope_cuda(xq_c, wq_c, rotary_dim=16, rope_theta=1e6, eps=1e-6, unit_offset=True)
    yq_r = mb70.apply_partial_rope(mb70.rms_norm_v70(xq_c.detach().float(), wq_c.detach(), eps=1e-6, unit_offset=True), 16, rope_theta=1e6)
    assert float((yq_c.float() - yq_r).abs().max().item()) <= tol_v73 * 2.0
    yq_c.float().square().mean().backward()
    assert xq_c.grad is not None and wq_c.grad is not None and bool(torch.isfinite(xq_c.grad).all().item())

    # Pillar 1A+1B: Chunkwise-WY GatedDeltaNet + RMSNormGated (multi-chunk T=35, multi-doc, GQA)
    t_cfg_cu = mb70.QwenHybridTeacherConfig(
        vocab_size=32, hidden_size=32, ffn_size=64, n_macro_blocks=1, delta_per_macro=1,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=16, delta_head_v_dim=16,
        conv_kernel_size=4, attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=16,
    )
    mix_cu = mb70.QwenGatedDeltaNetMixer(t_cfg_cu).to(device=dev, dtype=torch.float32)
    x_dw = torch.randn(2, 35, 32, device=dev, dtype=torch.float32, requires_grad=True)
    doc_dw = torch.zeros(2, 35, device=dev, dtype=torch.long)
    doc_dw[0, 16:] = 1
    doc_dw[1, 7:23] = 1
    doc_dw[1, 23:] = 2
    y_dw_ref = mix_cu(x_dw, doc_ids=doc_dw)
    qkv_dw = mix_cu.in_proj_qkv(x_dw)
    z_dw = mix_cu.in_proj_z(x_dw).view(2, 35, 4, 16)
    y_dw_mk = mix_cu.out_proj(
        v73_gated_deltanet_chunk_wy_cuda(
            qkv_dw, mix_cu.conv1d.weight, mix_cu.conv1d.bias,
            mix_cu.in_proj_a(x_dw), mix_cu.in_proj_b(x_dw), mix_cu.A_log, mix_cu.dt_bias,
            num_k_heads=2, num_v_heads=4, head_k_dim=16, head_v_dim=16,
            z=z_dw, norm_weight=mix_cu.norm.weight, rms_norm_eps=mix_cu.norm.eps, norm_unit_offset=mix_cu.norm.unit_offset,
            doc_ids=doc_dw,
        ).reshape(2, 35, 64)
    )
    assert float((y_dw_mk - y_dw_ref).abs().max().item()) <= 2e-4
    g_dw = torch.randn_like(y_dw_ref)
    gd_ref = torch.autograd.grad(y_dw_ref, [x_dw] + list(mix_cu.parameters()), g_dw)
    gd_mk = torch.autograd.grad(y_dw_mk, [x_dw] + list(mix_cu.parameters()), g_dw)
    for a_g, b_g in zip(gd_ref, gd_mk):
        assert float((a_g - b_g).abs().max().item()) <= 2e-3

    # Pillar 3: Flash paged_secant (r=0, r=7 zero-SVD, r=2 thin-QR, huge |v|=1e12, fwd + bwd!)
    for win_s, pg_s, rank_r, v_mul in ((4, 4, 0, 1.0), (4, 4, 7, 1.0), (4, 6, 2, 1.0), (4, 4, 7, 1.0e12)):
        qa_c = torch.randn(2, 23, 4, 16, device=dev, dtype=torch.float32, requires_grad=True)
        ka_c = torch.randn(2, 23, 2, 16, device=dev, dtype=torch.float32, requires_grad=True)
        va_c = (torch.randn(2, 23, 2, 16, device=dev, dtype=torch.float32) * v_mul).detach().requires_grad_(True)
        ga_c = torch.randn(2, 23, 4, 16, device=dev, dtype=torch.float32, requires_grad=True)
        doc_ps = torch.zeros(2, 23, device=dev, dtype=torch.long)
        doc_ps[1, 11:] = 1
        y_ps_cu = v73_paged_secant_flash_cuda(qa_c, ka_c, va_c, window_size=win_s, page_size=pg_s, secant_rank=rank_r, gate=ga_c, doc_ids=doc_ps)
        y_ps_ref = _v73_paged_secant_reference(qa_c, ka_c, va_c, window_size=win_s, page_size=pg_s, secant_rank=rank_r, gate=ga_c, doc_ids=doc_ps)
        assert float(((y_ps_cu - y_ps_ref).abs().max() / max(1.0, float(y_ps_ref.abs().max().item()))).item()) <= 5e-4
        if v_mul == 1.0:
            g_ps = torch.randn_like(y_ps_cu)
            gps_cu = torch.autograd.grad(y_ps_cu, (qa_c, ka_c, va_c, ga_c), g_ps)
            gps_rf = torch.autograd.grad(y_ps_ref, (qa_c, ka_c, va_c, ga_c), g_ps)
            for a_g, b_g in zip(gps_cu, gps_rf):
                assert float((a_g - b_g).abs().max().item()) <= 2e-3

    # Pillar 4: Multi-Tensor O6 Pre-NS + Higham IP + Guard Update on CUDA (incl. subnormal 1e-42 & NaN box guard!)
    g_cu4 = torch.randn(4, 256, device=dev, dtype=torch.float32)
    g_cu4[0] *= 1.0e-30
    g_cu4[1] = torch.full((256,), 1.0e-42, device=dev, dtype=torch.float32)
    g_cu4[2].zero_()
    g_cu4[3, 5] = float("nan")
    m_cu4 = torch.zeros_like(g_cu4)
    x0_c4, _, _, _, sg_c4, _, nnz_c4, fin_c4 = v73_o6_pre_ns_fused_cuda(
        g_cu4, m_cu4, beta=0.9, nesterov=True, eps=0.0, out_dtype=torch.bfloat16, commit_mom=False
    )
    assert [int(v) for v in fin_c4.tolist()] == [1, 1, 1, 0]
    assert int(nnz_c4[2].item()) == 0 and bool(torch.isfinite(x0_c4).all().item()) and float(x0_c4[3].abs().max().item()) == 0.0
    y_cu4 = torch.randn(4, 256, device=dev, dtype=torch.float32)
    ip_c4, abs_c4, _, fin_y4 = v73_o6_post_ns_higham_ip_cuda(y_cu4, g_cu4, sg_c4)
    assert [int(v) for v in fin_y4.tolist()] == [1, 1, 1, 0] and bool(torch.isfinite(ip_c4[:3]).all().item())
    w_cu4 = torch.randn(4, 256, device=dev, dtype=torch.float32)
    u_cu4 = torch.randn(4, 256, device=dev, dtype=torch.float32)
    u_cu4[3, 7] = float("nan")
    fin_u4 = v73_o6_post_ns_guard_update_fused_cuda(
        w_cu4, u_cu4, torch.full((4,), 0.1, device=dev), torch.full((4,), 0.99, device=dev),
        box_bounds=(-1.0, 1.0), commit=False,
    )
    assert [int(v) for v in fin_u4.tolist()] == [1, 1, 1, 0]

    # Round 2 live CUDA regressions (B5, B6, B7, B9, B10, B11, B12, B13, SwiGLU extreme!)
    # SwiGLU g=-100, dy=1e37 -> 0.0 (no NaN!)
    g_sx = torch.full((4, 16), -100.0, device=dev, dtype=torch.float32, requires_grad=True)
    u_sx = torch.ones((4, 16), device=dev, dtype=torch.float32, requires_grad=True)
    v73_swiglu_act_cuda(g_sx, u_sx).backward(torch.full((4, 16), 1.0e37, device=dev, dtype=torch.float32))
    assert g_sx.grad is not None and u_sx.grad is not None
    assert float(g_sx.grad.abs().max().item()) == 0.0 and float(u_sx.grad.abs().max().item()) == 0.0

    # B5 live CUDA: DeltaNet WY at |q|,|k| = 1e20 -> finite fwd + bwd!
    qkv_c5 = torch.randn(1, 6, 64, device=dev, dtype=torch.float32)
    qkv_c5[..., :32] = (torch.randn(1, 6, 32, device=dev).abs() + 0.5) * 1.0e20
    qkv_c5 = qkv_c5.detach().requires_grad_(True)
    cw_c5 = torch.ones(64, 1, 1, device=dev, dtype=torch.float32)
    y_c5 = v73_gated_deltanet_chunk_wy_cuda(
        qkv_c5, cw_c5, None, torch.zeros(1, 6, 4, device=dev), torch.zeros(1, 6, 4, device=dev),
        torch.zeros(4, device=dev), torch.zeros(4, device=dev),
        num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8,
    )
    assert isinstance(y_c5, torch.Tensor) and bool(torch.isfinite(y_c5).all().item())
    y_c5.square().sum().backward()
    assert qkv_c5.grad is not None and bool(torch.isfinite(qkv_c5.grad).all().item())

    # B6 live CUDA: Direct intra-chunk decay sums after g[0]=-1e8, g[1]=-log(2) -> exact 0.5!
    qkv_c6 = torch.zeros(1, 2, 12, device=dev, dtype=torch.float32)
    qkv_c6[0, 0, 0:4] = torch.tensor([1.0, 0.5, 0.0, 0.0], device=dev)
    qkv_c6[0, 1, 0:4] = torch.tensor([1.0, 1.0, 0.0, 0.0], device=dev)
    qkv_c6[0, 0, 4:8] = torch.tensor([2.0, 0.0, 0.0, 0.0], device=dev)
    qkv_c6[0, 1, 4:8] = torch.tensor([0.0, 2.0, 0.0, 0.0], device=dev)
    qkv_c6[0, 0, 8:12] = torch.tensor([1.5, -0.5, 0.8, 0.3], device=dev)
    qkv_c6[0, 1, 8:12] = torch.tensor([-0.4, 1.2, 0.2, 0.9], device=dev)
    a_c6 = torch.tensor([[[1.0e8], [math.log(math.e ** math.log(2.0) - 1.0)]]], device=dev, dtype=torch.float32, requires_grad=True)
    b_c6 = torch.zeros((1, 2, 1), device=dev, dtype=torch.float32)
    y_c6, sf_c6 = v73_gated_deltanet_chunk_wy_cuda(
        qkv_c6, torch.ones(12, 1, 1, device=dev), None, a_c6, b_c6,
        torch.zeros(1, device=dev), torch.zeros(1, device=dev),
        num_k_heads=1, num_v_heads=1, head_k_dim=4, head_v_dim=4, return_final_state=True,
    )
    a_c6_ref = a_c6.detach().clone().requires_grad_(True)
    y_c6_ref, sf_c6_ref = _v73_delta_wy_reference(
        qkv_c6, torch.ones(12, 1, device=dev), None, a_c6_ref, b_c6,
        torch.zeros(1, device=dev), torch.zeros(1, device=dev), None,
        num_k_heads=1, num_v_heads=1, head_k_dim=4, head_v_dim=4,
    )
    assert float((y_c6 - y_c6_ref).abs().max().item()) <= 1e-4 and float((sf_c6 - sf_c6_ref).abs().max().item()) <= 1e-4
    (y_c6.sum() + sf_c6.sum()).backward()
    (y_c6_ref.sum() + sf_c6_ref.sum()).backward()
    assert a_c6.grad is not None and a_c6_ref.grad is not None and bool(torch.isfinite(a_c6.grad).all().item())
    assert abs(float(a_c6.grad[0, 1, 0].item())) > 1e-2 and float((a_c6.grad - a_c6_ref.grad).abs().max().item()) <= 1e-3

    # B7 live CUDA: Autocast BF16/FP16 truncated-rank (rank_mode == 2) paged_secant fwd + bwd!
    q_ac7 = torch.randn(1, 16, 2, 16, device=dev, dtype=torch.float32, requires_grad=True)
    k_ac7 = torch.randn(1, 16, 2, 16, device=dev, dtype=torch.float32, requires_grad=True)
    v_ac7 = torch.randn(1, 16, 2, 16, device=dev, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast(device_type="cuda", dtype=dt_v73):
        y_ac7 = v73_paged_secant_flash_cuda(q_ac7, k_ac7, v_ac7, window_size=4, page_size=6, secant_rank=2)
    assert bool(torch.isfinite(y_ac7).all().item())
    y_ac7.float().square().sum().backward()
    assert all(t.grad is not None and bool(torch.isfinite(t.grad).all().item()) for t in (q_ac7, k_ac7, v_ac7))

    # B9 live CUDA: Bit-exact 0.0 cross-doc isolation on BF16/FP32 when Doc 1 has |v|=1e30!
    q_c9 = torch.randn(1, 20, 2, 16, device=dev, dtype=dt_v73)
    k_c9 = torch.randn(1, 20, 2, 16, device=dev, dtype=dt_v73)
    v_c9_0 = torch.randn(1, 20, 2, 16, device=dev, dtype=dt_v73)
    v_c9_1 = v_c9_0.clone()
    v_c9_1[:, 10:] = (torch.randn(1, 10, 2, 16, device=dev) * (1.0e30 if dt_v73 == torch.bfloat16 else 1.0e3)).to(dtype=dt_v73)
    doc_c9 = torch.zeros(1, 20, device=dev, dtype=torch.long)
    doc_c9[:, 10:] = 1
    assert torch.equal(
        v73_paged_secant_flash_cuda(q_c9, k_c9, v_c9_0, window_size=4, page_size=4, secant_rank=7, doc_ids=doc_c9)[:, :10],
        v73_paged_secant_flash_cuda(q_c9, k_c9, v_c9_1, window_size=4, page_size=4, secant_rank=7, doc_ids=doc_c9)[:, :10],
    )

    # B10 live CUDA: Tied-radius equal 1/4 gradient split on symmetric keys [-a, +a, -a, +a]!
    q_c10 = torch.randn(1, 12, 2, 16, device=dev, dtype=torch.float32, requires_grad=True)
    a_c10 = torch.randn(16, device=dev, dtype=torch.float32)
    k_c10_d = torch.randn(1, 12, 2, 16, device=dev, dtype=torch.float32)
    for hj in range(2):
        k_c10_d[0, 0, hj] = -a_c10
        k_c10_d[0, 1, hj] = a_c10
        k_c10_d[0, 2, hj] = -a_c10
        k_c10_d[0, 3, hj] = a_c10
    k_c10 = k_c10_d.clone().requires_grad_(True)
    v_c10 = torch.randn(1, 12, 2, 16, device=dev, dtype=torch.float32, requires_grad=True)
    v73_paged_secant_flash_cuda(q_c10, k_c10, v_c10, window_size=4, page_size=4, secant_rank=0)[:, 8:].square().sum().backward()
    assert k_c10.grad is not None
    assert float((k_c10.grad[0, 0] - k_c10.grad[0, 2]).abs().max().item()) <= 1e-5
    assert float((k_c10.grad[0, 1] - k_c10.grad[0, 3]).abs().max().item()) <= 1e-5

    # Round 4 B10 live CUDA: Large constant coord k[:,:,0]=2^30 + tiny spread k[:,:,1]=±1e-40 -> finite k.grad!
    q_c10b = torch.randn(1, 12, 2, 16, device=dev, dtype=torch.float32)
    k_c10b_d = torch.zeros(1, 12, 2, 16, device=dev, dtype=torch.float32)
    k_c10b_d[0, :4, :, 0] = float(2 ** 30)
    k_c10b_d[0, 0, :, 1] = 1.0e-40
    k_c10b_d[0, 1, :, 1] = -1.0e-40
    k_c10b = k_c10b_d.clone().requires_grad_(True)
    v_c10b = torch.randn(1, 12, 2, 16, device=dev, dtype=torch.float32)
    v73_paged_secant_flash_cuda(q_c10b, k_c10b, v_c10b, window_size=4, page_size=4, secant_rank=0)[:, 8:].square().sum().backward()
    assert k_c10b.grad is not None and bool(torch.isfinite(k_c10b.grad).all().item()), "B10: k*up_r overflowed on k=2^30, r_k=1e-40!"

    # New-2 live CUDA: ||q|| = 1e-40, r_k = 1e38 -> finite dq (no qn_fac Inf overflow!)
    q_n2 = torch.zeros(1, 12, 2, 16, device=dev, dtype=torch.float32)
    q_n2[0, 8:, :, 0] = 1.0e-40
    q_n2 = q_n2.detach().requires_grad_(True)
    k_n2 = torch.zeros(1, 12, 2, 16, device=dev, dtype=torch.float32)
    k_n2[0, 0, :, 0] = -1.0e38
    k_n2[0, 1, :, 0] = 1.0e38
    k_n2 = k_n2.detach().requires_grad_(True)
    v_n2 = torch.randn(1, 12, 2, 16, device=dev, dtype=torch.float32, requires_grad=True)
    y_n2 = v73_paged_secant_flash_cuda(q_n2, k_n2, v_n2, window_size=4, page_size=4, secant_rank=0)
    y_n2[:, 8:].sum().backward()
    assert q_n2.grad is not None and bool(torch.isfinite(q_n2.grad).all().item()), "New-2: dq overflowed on ||q||=1e-40, r_k=1e38!"

    # B11 + B12 live CUDA: Zero mutation on nonfinite/BF16-overflow blocks + strict ||X0_bf16||_F <= 1.0!
    g_c11 = torch.ones(2, 9, device=dev, dtype=torch.float32)
    g_c11[1, 2] = float("nan")
    m_c11 = torch.randn(2, 9, device=dev, dtype=torch.float32)
    m_c11_orig = m_c11.clone()
    x0_c11, _, _, _, _, _, _, fin_c11 = v73_o6_pre_ns_fused_cuda(
        g_c11, m_c11, beta=0.0, nesterov=False, eps=0.0, out_dtype=torch.bfloat16, commit_mom=True
    )
    assert [int(v) for v in fin_c11.tolist()] == [1, 0]
    assert torch.equal(m_c11[1], m_c11_orig[1]) and float(torch.linalg.vector_norm(x0_c11[0].double()).item()) <= 1.0
    w_c11 = torch.randn(2, 32, device=dev, dtype=torch.float32)
    w_c11[1, 0] = 3.4e38
    w_c11_orig = w_c11.clone()
    sh_c11 = torch.ones_like(w_c11, dtype=torch.bfloat16)
    sh_c11_orig = sh_c11.clone()
    fin_c11_u = v73_o6_post_ns_guard_update_fused_cuda(
        w_c11, torch.zeros_like(w_c11), torch.tensor([0.1, 0.0], device=dev), torch.tensor([1.0, 1.0], device=dev),
        w_bf16_shadow=sh_c11, commit=True,
    )
    assert [int(v) for v in fin_c11_u.tolist()] == [1, 0] and torch.equal(w_c11[1], w_c11_orig[1]) and torch.equal(sh_c11[1], sh_c11_orig[1])

    # B13 live CUDA: End-to-end v73_o6_matrix_step_fused_cuda on GPU!
    w_c13 = torch.randn(2, 16, 16, device=dev, dtype=torch.float32)
    sh_c13 = w_c13.to(torch.bfloat16)
    g_c13 = torch.randn(2, 16, 16, device=dev, dtype=torch.float32)
    m_c13 = torch.zeros_like(w_c13)
    res_c13 = v73_o6_matrix_step_fused_cuda(
        w_c13, g_c13, m_c13, lr=0.01, weight_decay=0.01, beta=0.9, rms_floor=1e-3, guard_gamma=0.25,
        w_bf16_shadow=sh_c13, use_bf16_ns=torch.cuda.is_bf16_supported(), commit=True,
    )
    assert res_c13["committed"] is True and torch.equal(sh_c13, w_c13.to(torch.bfloat16))

    return {"live_cuda_ok": True, "v73_live_cuda_ok": True}


def self_test() -> dict[str, Any]:
    sm75 = verify_sm75_v70_megakernels_offline(check_gpp=True, check_sm89=True)
    fam_a = _self_test_family_a()
    fam_b = _self_test_family_b()
    fam_c = _self_test_family_c()
    live = _self_test_live_cuda()
    return {"sm75_offline": sm75, "family_a": fam_a, "family_b": fam_b, "family_c": fam_c, "live_cuda": live}


def main() -> None:
    parser = argparse.ArgumentParser(description="Chord v7.0 / v7.3 SM 8.9 + SM 7.5 CUDA Megakernel Suite")
    parser.add_argument("--self-test", action="store_true", help="Run offline SM 8.9 + SM 7.5 SASS/g++ and parity/gradcheck self-test")
    parser.add_argument("--verify-sm75", action="store_true", help="Run offline SM 7.5 + SM 8.9 NVRTC + nvJitLink + g++ check only")
    parser.add_argument("--verify-sm89", action="store_true", help="Run offline SM 8.9 + SM 7.5 NVRTC + nvJitLink + g++ check only")
    args = parser.parse_args()
    if args.self_test:
        res = self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
    elif args.verify_sm75 or args.verify_sm89:
        res = verify_sm75_v70_megakernels_offline(check_gpp=True, check_sm89=True)
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
