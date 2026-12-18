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
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import glob
import hashlib
import importlib
import json
import math
import os
import re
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


def verify_sm75_v70_megakernels_offline(*, check_gpp: bool = True) -> dict[str, Any]:
    """Compile ALL 19 v7.0 SM 7.5 kernels via NVRTC + nvJitLink (ptxas SASS) and
    syntax-check ATen/PyBind11 host bindings via g++ -std=c++20 -Wall -Wextra -Werror."""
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
        opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=compute_75", b"--std=c++17")
        compile_rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
        log_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
        nvrtc.nvrtcGetProgramLog(prog, log_buf)
        nvrtc_log = log_buf.value.decode("utf-8", errors="replace").strip()
        if compile_rc != 0:
            raise RuntimeError(f"NVRTC compute_75 compile failed (rc={compile_rc}):\n{nvrtc_log}")
        if nvrtc_log:
            raise RuntimeError(f"NVRTC emitted warnings/messages (zero warnings required):\n{nvrtc_log}")

        ptx_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        nvrtc.nvrtcGetPTX(prog, ptx_buf)
        ptx_text = ptx_buf.value.decode("utf-8", errors="replace")
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    missing_ptx = [k for k in EXPECTED_V70_KERNEL_NAMES if f".entry {k}" not in ptx_text]
    if missing_ptx:
        raise RuntimeError(f"Missing expected .entry kernels in PTX: {missing_ptx}")
    local_decls = re.findall(r"^\s*\.local\b.*$", ptx_text, flags=re.MULTILINE)
    if local_decls:
        raise RuntimeError(f"PTX contains .local stack declarations (register spill risk): {local_decls[:5]}")

    jl_path = _find_nvidia_lib("libnvJitLink.so*")
    if jl_path is None:
        raise RuntimeError("libnvJitLink.so not found in Python environment")
    jl = ctypes.CDLL(jl_path)
    handle = ctypes.c_void_p()
    jopts = (ctypes.c_char_p * 4)(b"-arch=sm_75", b"-Xptxas=-v", b"-Xptxas=-Werror", b"-O3")
    rc = jl.nvJitLinkCreate(ctypes.byref(handle), 4, jopts)
    if rc != 0:
        raise RuntimeError(f"nvJitLinkCreate failed with rc={rc}")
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
            raise RuntimeError(f"nvJitLink SM 7.5 assembly failed (rc={rc_cmp}):\n{err_log}\n{info_log}")
        non_info_err = [
            ln for ln in err_log.splitlines()
            if ln.strip() and not re.match(r"^\s*ptxas\s+(?:info\s*:|\.)", ln)
        ]
        if non_info_err:
            raise RuntimeError("nvJitLink emitted warnings/errors:\n" + "\n".join(non_info_err))
    finally:
        jl.nvJitLinkDestroy(ctypes.byref(handle))

    kernel_stats: dict[str, dict[str, int]] = {}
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

    missing_sass = [k for k in EXPECTED_V70_KERNEL_NAMES if k not in kernel_stats]
    if missing_sass:
        raise RuntimeError(f"Missing kernels in SM 7.5 ptxas output: {missing_sass}")

    for k, st in kernel_stats.items():
        if st["regs"] <= 0:
            raise RuntimeError(f"Failed to parse SM 7.5 register count for {k}: {st}")
        if st["stack_bytes"] != 0 or st["spill_stores"] != 0 or st["spill_loads"] != 0:
            raise RuntimeError(f"SM 7.5 register spill detected in {k}: {st}")
        if st["smem_bytes"] > 48000:
            raise RuntimeError(f"SM 7.5 static SMEM > 48000 B in {k}: {st}")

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
        missing_decls = [k for k in EXPECTED_V70_KERNEL_NAMES if k not in extracted_kernels]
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
        "nvrtc_warnings": 0,
        "ptx_local_decls": 0,
        "nvjitlink_sm75_ok": True,
        "gpp_host_syntax_ok": gpp_ok,
        "kernel_count": len(kernel_stats),
        "max_smem_bytes": max(st["smem_bytes"] for st in kernel_stats.values()),
        "total_stack_bytes": sum(st["stack_bytes"] for st in kernel_stats.values()),
        "total_spill_stores": sum(st["spill_stores"] for st in kernel_stats.values()),
        "total_spill_loads": sum(st["spill_loads"] for st in kernel_stats.values()),
        "kernels": kernel_stats,
    }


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
    if "_v70_mk_hooks" in mod.__dict__:
        return False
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


def enable_chord_v70_megakernel(
    model: nn.Module,
    optimizer: Any | None = None,
    *,
    fast_train: bool = True,
    compile_extension: bool = True,
    enable_delta: bool = True,
    enable_conv: bool = True,
    enable_rmsnorm_gated: bool = True,
    allow_cpu_hooks: bool = False,
) -> dict[str, Any]:
    """Transactionally and idempotently enable Chord v7.0 SM 7.5 megakernels on `model` and `optimizer`.

    - Zero global strong references: all hook metadata lives solely in module/optimizer `__dict__`.
    - Matches both bare and package-qualified module imports (closes B7).
    - Safe on both `ChordV70Model` and `QwenHybridTeacher`.
    - Hooked Delta layers bypass child hooks and fall back to exact reference when `return_trace=True` or CPU/FP64.
    - Accepts either `ChunkedVocabO6Optimizer` (duck-typed via `core_opt` + `_vocab_chunk_backend_fn`)
      or `ChordATGOptim` directly.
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
        "delta_banks_hooked": 0,
        "qwen_delta_hooked": 0,
        "conj_convs_hooked": 0,
        "rmsnorm_gated_hooked": 0,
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
    try:
        for mod in model.modules():
            if enable_delta and delta_bank_cls and isinstance(mod, delta_bank_cls):
                _install_instance_forward(mod, _hooked_delta_bank_forward)
                info["delta_banks_hooked"] += 1
            elif enable_delta and qwen_delta_cls and isinstance(mod, qwen_delta_cls):
                _install_instance_forward(mod, _hooked_qwen_delta_forward)
                info["qwen_delta_hooked"] += 1
            elif enable_conv and conj_conv_cls and isinstance(mod, conj_conv_cls):
                _install_instance_forward(mod, _hooked_conj4_forward)
                info["conj_convs_hooked"] += 1
            elif enable_rmsnorm_gated and rmsnorm_gated_cls and isinstance(mod, rmsnorm_gated_cls):
                _install_instance_forward(mod, _hooked_rmsnorm_gated_forward)
                info["rmsnorm_gated_hooked"] += 1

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
    except Exception:
        disable_chord_v70_megakernel(model, optimizer)
        raise

    return info


def disable_chord_v70_megakernel(model: nn.Module | None, optimizer: Any | None = None) -> int:
    """Cleanly and idempotently remove all v7.0 megakernel hooks from `model` and `optimizer`."""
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
        if core_opt is not None:
            restored += disable_v67_core_o6_megakernel(core_opt)
        else:
            restored += disable_v67_core_o6_megakernel(optimizer)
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

    return {"live_cuda_ok": True}


def self_test() -> dict[str, Any]:
    sm75 = verify_sm75_v70_megakernels_offline(check_gpp=True)
    fam_a = _self_test_family_a()
    fam_b = _self_test_family_b()
    live = _self_test_live_cuda()
    return {"sm75_offline": sm75, "family_a": fam_a, "family_b": fam_b, "live_cuda": live}


def main() -> None:
    parser = argparse.ArgumentParser(description="Chord v7.0 SM 7.5 CUDA Megakernel Suite")
    parser.add_argument("--self-test", action="store_true", help="Run offline SM 7.5 SASS/g++ and parity/gradcheck self-test")
    parser.add_argument("--verify-sm75", action="store_true", help="Run offline SM 7.5 NVRTC + nvJitLink + g++ check only")
    args = parser.parse_args()
    if args.self_test:
        res = self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
    elif args.verify_sm75:
        res = verify_sm75_v70_megakernels_offline(check_gpp=True)
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
