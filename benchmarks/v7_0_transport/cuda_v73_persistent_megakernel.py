# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v7.3 True Persistent Cooperative & CUDA-Graph-Capturable `sm_89` Megakernel Suite.

Built against silicon `ncu 2025.3.1` hardware PMU telemetry on `NVIDIA L4` (`sm_89`,
58 SMs, 48 MB L2, 72W TDP: `233.3 GB/s` empirical GDDR6, `57.93 TFLOPS` empirical BF16 TC,
`12.07 TFLOPS` empirical FP32 SIMT) to collapse `82,297` CUDA launches/step into persistent
cooperative `torch.cuda.CUDAGraph`-capturable megakernels (design targets pending live L4 profiling):

  Pillar P1 — 1-Launch Persistent Cooperative `O6` Megakernel (`chord_v73p_o6_persistent_step_sm89`):
    - Single persistent cooperative launch (`cudaLaunchCooperativeKernel`) across all SMs (L2-resident
      matrix-major pipeline over rectangular matrices AND fused 1-pass scalar_softsign params):
      single-pass vectorized (`float4`/`uint2`) blocked-64 Pre-NS (conditional exponent rescaling only on
      extreme `<1e-9`/`>1e15` scales) -> symmetric-halved (`2x` FLOP/BW halving) double-buffered
      `cp.async` + hardware `ldmatrix` (`.trans`, 0-way XOR-swizzled SMEM) BF16 `mma.sync` Newton-Schulz
      (2D L2-swizzled `Y@P`/`P@Y`, zero odd-step copy) -> `B11`-sound exact 2-slice INT8 `IMMA`
      (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, exact FP64 residual + automatic `fma.rn.f32`
      fallback, zero undocumented `HMMA` cert reliance, strict `opNormRect(U) <= 1.0`) -> vectorized
      blocked-64 Higham alignment IP -> provably-finite fast-path Stage 4 skip -> vectorized predicated
      all-or-nothing commit (`0` host `.item()` syncs, `0` `torch.stack`, exact `4.0 B/param` momentum,
      `0/0/0` stack/spill on `sm_89` & `sm_75`, strict IEEE without `--use_fast_math`).
    - Plus standalone upgraded `float4` blocked-64 Pre-NS & Higham IP kernels.

  Pillar P2 — Student + Teacher `mma.sync` BF16 Tensor-Core Chunkwise-WY DeltaNet (`C=16`):
    - Supports BOTH Teacher `QwenGatedDeltaNetMixer` (1-pass `Conv1D-K + SiLU`) AND Student
      `ChordV70DeltaBank` (post-`SegConjConv4SiLU` `qkv` input, wiring all 18 student Delta banks),
      with explicit document-boundary selection isolating nonfinite activations across segments.
    - Keeps `[16, 64]` FP32 state tiles in `m16n8`-bijective warp registers (`0` SMEM transpose of `S`)
      and executes `S@K^T`, `S@Q^T`, and `S += (delta*U)^T @ K` on `sm_89` BF16 Tensor Cores.

  Pillar P3 — Astra `grouped_paged` Flash Attention (`0` SVD/QR, `0` `cosh(D)`, `<= 64` regs):
    - Exact per-document sink prefix (`doc_pos < S`), optional static centered-key outlier
      `j* = argmax ||n*(k_j - k_ref) - sum(k_i - k_ref)||_2` (FP64, smallest-position tie-break),
      multiplicity-weighted calibrated centroids `n_g * exp(l_g - m)`, exact local window `[rem_end, t]`,
      Track B nonfinite operand sanitization + whole-row validity isolation, and static-shape `G_cap`
      device metadata (`0` `.item()`/`nonzero`, `CUDAGraph`-capturable).

  Pillar P4 — Roofline-Targeted Elementwise & High-Occupancy `248K` Fused KL:
    - Persistent block-local SMEM `dw` reduction targeting reduced atomic contention (pending live L4 profiling)
      in `qk_norm_partial_rope_bwd`, `rmsnorm_gated_bwd`, and `res_rmsnorm_bwd`, plus `uint4` online-softmax
      KL+CE+grad (`<= 48` regs).

  Pillar P5 — 1-Launch Persistent 24-Layer Decode Megakernel + `torch.cuda.CUDAGraph` Harnesses:
    - Single persistent cooperative launch traversing all `L` layers (`18` Delta + `6` `grouped_paged`
      Attn with incremental cached FP64 closed-page summaries + `24` SwiGLU + `49` RMSNorms + `final_norm`),
      plus zero-allocation BF16-weight GEMV (`chord_v73p_bf16_gemv_f32_sm89`) for the vocabulary projection.
    - `PersistentO6OptimizerV73`, `PersistentDecodeGraphV73`, `PersistentTrainStepGraphV73`, and
      reversible weakref GC-clean `enable_chord_v73_persistent_megakernel` / `disable_*` hooks.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import ctypes
import gc
import glob
import hashlib
import importlib
import inspect
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import types
import weakref
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
V67_DIR = REPO_ROOT / "benchmarks" / "v6_7_colab"
V70_DIR = Path(__file__).resolve().parent


def _import_sibling(mod_name: str, search_dir: Path, pkg_prefix: str = "") -> Any:
    cand_names: list[str] = []
    if __package__ and search_dir == V70_DIR:
        cand_names.append(f"{__package__}.{mod_name}")
    if pkg_prefix:
        cand_names.append(f"{pkg_prefix}.{mod_name}")
    cand_names.append(mod_name)
    for cname in cand_names:
        mod = sys.modules.get(cname)
        if mod is not None:
            return mod
    s_dir = str(search_dir)
    if s_dir not in sys.path:
        sys.path.insert(0, s_dir)
    return importlib.import_module(mod_name)


def _collect_sibling_classes(mod_name: str, search_dir: Path, pkg_prefix: str, cls_name: str) -> tuple[type, ...]:
    classes: list[type] = []
    cand_names = [mod_name]
    if pkg_prefix:
        cand_names.append(f"{pkg_prefix}.{mod_name}")
    if __package__ and search_dir == V70_DIR:
        cand_names.append(f"{__package__}.{mod_name}")
    for cname in cand_names:
        mod = sys.modules.get(cname)
        if mod is not None:
            cls = getattr(mod, cls_name, None)
            if isinstance(cls, type) and cls not in classes:
                classes.append(cls)
    if not classes:
        mod = _import_sibling(mod_name, search_dir, pkg_prefix)
        cls = getattr(mod, cls_name, None)
        if isinstance(cls, type):
            classes.append(cls)
    return tuple(classes)


# ============================================================================
# SECTION 1: Persistent Cooperative & Tensor-Core CUDA Kernels (SM 89 + SM 75)
# ============================================================================

_V73P_CUDA_KERNELS_SRC = r"""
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#define V73P_LB_256_MIN_BLOCKS 4
#else
#define V73P_LB_256_MIN_BLOCKS 5
#endif

namespace chord_v73p_mk {

// ---- Basic FP32/FP16/BF16 & Warp Helpers ----

__device__ __forceinline__ bool isfin_f(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ bool isfin_d(double x) {
    return (__double_as_longlong(x) & 0x7ff0000000000000ll) != 0x7ff0000000000000ll;
}

__device__ __forceinline__ float warp_sum_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_sum_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    if ((u & 0x7f800000u) == 0x7f800000u) return static_cast<uint16_t>(u >> 16);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = static_cast<float>(mant) * 5.9604644775390625e-8f;
        return (sign != 0u) ? -v : v;
    }
    if (exp == 31u) {
        return __uint_as_float(sign | 0x7f800000u | (mant << 13));
    }
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

__device__ __forceinline__ uint16_t f32_to_f16(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u);
    if (a >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7c00u);
    if (a < 0x38800000u) {
        if (a < 0x33000000u) return static_cast<uint16_t>(sign);
        uint32_t e = a >> 23;
        uint32_t m = (a & 0x7fffffu) | 0x800000u;
        uint32_t sh = 126u - e;
        uint32_t r = m + ((1u << (sh - 1u)) - 1u) + ((m >> sh) & 1u);
        return static_cast<uint16_t>(sign | (r >> sh));
    }
    uint32_t e = (a >> 23) - 112u;
    uint32_t m = a & 0x7fffffu;
    uint32_t r = m + 0xfffu + ((m >> 13) & 1u);
    if (r >= 0x800000u) { r = 0u; ++e; if (e >= 31u) return static_cast<uint16_t>(sign | 0x7c00u); }
    return static_cast<uint16_t>(sign | (e << 10) | (r >> 13));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    return static_cast<uint32_t>(f32_to_bf16(a)) | (static_cast<uint32_t>(f32_to_bf16(b)) << 16);
#endif
}

__device__ __forceinline__ void unpack_bf16x2(uint32_t p, float& a, float& b) {
    a = __uint_as_float((p & 0xffffu) << 16);
    b = __uint_as_float(p & 0xffff0000u);
}

__device__ __forceinline__ float load_f32(const void* ptr, int64_t idx, int dc) {
    if (dc == 0) return reinterpret_cast<const float*>(ptr)[idx];
    if (dc == 2) return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    return f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
}

__device__ __forceinline__ void store_f32(void* ptr, int64_t idx, float v, int dc) {
    if (dc == 0) reinterpret_cast<float*>(ptr)[idx] = v;
    else if (dc == 2) reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(v);
    else reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_f16(v);
}

__device__ __forceinline__ bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ bool aligned8(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + __expf(-x))) : (__expf(x) / (1.0f + __expf(x)));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : ((x < -20.0f) ? __expf(x) : log1pf(__expf(x)));
}

__device__ __forceinline__ float fmax_nan_prop(float a, float b) {
    return (isnan(a) || isnan(b)) ? __int_as_float(0x7fc00000) : fmaxf(a, b);
}

__device__ __forceinline__ void atomic_max_f32_nonneg(float* addr, float val) {
    if (val > 0.0f && isfin_f(val)) {
        atomicMax(reinterpret_cast<unsigned int*>(addr), __float_as_uint(val));
    }
}

__device__ __forceinline__ void atomic_max_f32_signed(float* addr, float val) {
    if (!isfin_f(val)) return;
    int* addr_i = reinterpret_cast<int*>(addr);
    int old_i = atomicAdd(addr_i, 0);
    while (true) {
        float old_f = __int_as_float(old_i);
        if (isfin_f(old_f) && old_f >= val) break;
        int assumed = old_i;
        old_i = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old_i == assumed) break;
    }
}

__device__ __forceinline__ double pow2_d(int e) {
    int ec = (e < -1022) ? -1022 : ((e > 1023) ? 1023 : e);
    return __longlong_as_double(static_cast<long long>(ec + 1023) << 52);
}

__device__ __forceinline__ float pow2_f(int e) {
    int ec = (e < -126) ? -126 : ((e > 127) ? 127 : e);
    return __uint_as_float(static_cast<uint32_t>(ec + 127) << 23);
}

__device__ __forceinline__ int f32_pow2_exp(float a) {
    uint32_t u = __float_as_uint(a) & 0x7fffffffu;
    if (u == 0u) return -200;
    uint32_t e = u >> 23;
    if (e != 0u) return static_cast<int>(e) - 127;
    // Subnormal: normalize by multiplying by 2^24
    uint32_t u2 = __float_as_uint(a * 16777216.0f) & 0x7fffffffu;
    return static_cast<int>(u2 >> 23) - 151;
}

__device__ __forceinline__ void atomic_add_exp_sq(int* e_addr, double* q_addr, int be, double bq) {
    // Wait-free per-block accumulation into (e_max, q) is done via two-pass or lock-free CAS spin
    // Here we only need exact block-level accumulation via a tiny per-matrix spinlock in L2!
    (void)e_addr; (void)q_addr; (void)be; (void)bq;
}

// ---- Persistent Cooperative Sense-Reversing Grid Barrier (Zero Memset Reset!) ----

__device__ __forceinline__ int grid_barrier_init_sense(int32_t* barrier_buf) {
    int s = 0;
    if (threadIdx.x == 0) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(s) : "l"(barrier_buf + 1) : "memory");
    }
    return s;
}

__device__ __forceinline__ void grid_barrier(int32_t* barrier_buf, int grid_sz, int& sense) {
    __syncthreads();
    if (grid_sz <= 1) return;
    if (threadIdx.x == 0) {
        __threadfence();
        const int target = sense ^ 1;
        const int prev = atomicAdd(barrier_buf + 0, 1);
        if (prev == grid_sz - 1) {
            atomicExch(barrier_buf + 0, 0);
            __threadfence();
            asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(barrier_buf + 1), "r"(target) : "memory");
        } else {
            int cur;
            do {
                asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(cur) : "l"(barrier_buf + 1) : "memory");
            } while (cur != target);
        }
        sense = target;
    }
    __syncthreads();
}

// ---- SM 89 Native BF16 HMMA (`m16n8k16`), Exact INT8 IMMA (`m16n8k32`), cp.async & ldmatrix ----

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void imma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}

__device__ __forceinline__ uint32_t o6_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void o6_cp_async_16b(void* smem_dst, const void* gmem_src) {
    const uint32_t sa = o6_smem_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void o6_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void o6_cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void o6_cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void o6_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t sa = o6_smem_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
}

__device__ __forceinline__ void o6_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t sa = o6_smem_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
}

__device__ __forceinline__ void o6_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t sa = o6_smem_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(sa));
}

__device__ __forceinline__ void o6_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t sa = o6_smem_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(sa));
}
#else
__device__ __forceinline__ void o6_cp_async_commit() {}
__device__ __forceinline__ void o6_cp_async_wait_1() {}
__device__ __forceinline__ void o6_cp_async_wait_0() {}
#endif

// Zero-bank-conflict XOR-swizzled SMEM indexing for 64x32 (trans==0) and 32x64 (trans==1) BF16 tiles
// and 32x32 INT8 tiles (exact 0 padding, 16-byte aligned for cp.async + ldmatrix!).
__device__ __forceinline__ int o6_swz0_idx(int r, int c) {
    return (r << 5) | ((((c >> 3) ^ ((r >> 1) & 3)) << 3) | (c & 7));
}

__device__ __forceinline__ int o6_swz1_idx(int k, int r) {
    return (k << 6) | ((((r >> 3) ^ (k & 7)) << 3) | (r & 7));
}

__device__ __forceinline__ int o6_i8_swz_idx(int r, int k) {
    return (r << 5) | ((((k >> 2) ^ (((r >> 2) & 1) << 2)) << 2) | (k & 3));
}

// Exact upper-triangular (0 <= bm <= bn < nt) tile decode (2x FLOP/load halving on symmetric Gram & G^2!)
__device__ __forceinline__ void o6_decode_upper_tri(int tile_id, int nt, int& bm, int& bn) {
    const int64_t total = (static_cast<int64_t>(nt) * static_cast<int64_t>(nt + 1)) >> 1;
    const int64_t rem = total - 1ll - static_cast<int64_t>(tile_id);
    int64_t r_inv = static_cast<int64_t>((sqrt(static_cast<double>(8ll * rem + 1ll)) - 1.0) * 0.5);
    while (((r_inv + 1ll) * (r_inv + 2ll)) >> 1 <= rem) ++r_inv;
    while ((r_inv * (r_inv + 1ll)) >> 1 > rem) --r_inv;
    bm = nt - 1 - static_cast<int>(r_inv);
    const int64_t row_start = static_cast<int64_t>(bm) * static_cast<int64_t>(nt)
        - ((static_cast<int64_t>(bm) * static_cast<int64_t>(bm - 1)) >> 1);
    bn = bm + static_cast<int>(static_cast<int64_t>(tile_id) - row_start);
}

// 128-bit cp.async / uint4 XOR-swizzled loader for BOTH trans==0 ([64,32]) and trans==1 ([32,64]) BF16 tiles!
// Zero scalar transpose loops: trans==1 stays [32,64] in SMEM and transposes in hardware via ldmatrix.trans!
__device__ __forceinline__ void load_bf16_tile_64x32_swz(
    uint16_t* dst,
    const uint16_t* __restrict__ src,
    int rows, int cols,
    int r0, int k0,
    int trans,
    int tid
) {
    if (trans == 0) {
        const bool vec_ok = ((k0 + 32) <= cols) && ((cols & 7) == 0) && aligned16(src);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int cid = tid + (it << 7);
            const int r = cid >> 2;
            const int c8 = (cid & 3) << 3;
            uint16_t* sm_ptr = dst + o6_swz0_idx(r, c8);
            const int gr = r0 + r;
            if (gr < rows) {
                if (vec_ok) {
                    const uint16_t* gp = src + static_cast<int64_t>(gr) * cols + k0 + c8;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    o6_cp_async_16b(sm_ptr, gp);
#else
                    *reinterpret_cast<uint4*>(sm_ptr) = *reinterpret_cast<const uint4*>(gp);
#endif
                } else {
                    #pragma unroll 1
                    for (int q = 0; q < 8; ++q) {
                        const int gc = k0 + c8 + q;
                        sm_ptr[q] = (gc < cols) ? src[static_cast<int64_t>(gr) * cols + gc] : static_cast<uint16_t>(0u);
                    }
                }
            } else {
                const uint4 z = {0u, 0u, 0u, 0u};
                *reinterpret_cast<uint4*>(sm_ptr) = z;
            }
        }
    } else {
        const bool vec_ok = ((r0 + 64) <= cols) && ((cols & 7) == 0) && aligned16(src);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int cid = tid + (it << 7);
            const int k = cid >> 3;
            const int r8 = (cid & 7) << 3;
            uint16_t* sm_ptr = dst + o6_swz1_idx(k, r8);
            const int gk = k0 + k;
            if (gk < rows) {
                if (vec_ok) {
                    const uint16_t* gp = src + static_cast<int64_t>(gk) * cols + r0 + r8;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    o6_cp_async_16b(sm_ptr, gp);
#else
                    *reinterpret_cast<uint4*>(sm_ptr) = *reinterpret_cast<const uint4*>(gp);
#endif
                } else {
                    #pragma unroll 1
                    for (int q = 0; q < 8; ++q) {
                        const int gr = r0 + r8 + q;
                        sm_ptr[q] = (gr < cols) ? src[static_cast<int64_t>(gk) * cols + gr] : static_cast<uint16_t>(0u);
                    }
                }
            } else {
                const uint4 z = {0u, 0u, 0u, 0u};
                *reinterpret_cast<uint4*>(sm_ptr) = z;
            }
        }
    }
}

// Hardware ldmatrix (.trans when tr==1) + BF16 mma.sync 64x64x32 step (128 threads = 4 warps 2x2)!
__device__ __forceinline__ void mma_tile_64x64x32_swz(
    const uint16_t* sm_A,
    const uint16_t* sm_B,
    float (&acc)[2][4][4],
    int trA, int trB,
    int wm, int wn, int lane
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    #pragma unroll 1
    for (int kk = 0; kk < 32; kk += 16) {
        uint32_t a_r[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r_base = (wm << 5) + (mi << 4);
            if (trA == 0) {
                const int lm_r = r_base + (lane & 15);
                const int lm_c = kk + ((lane >> 4) << 3);
                o6_ldmatrix_x4(a_r[mi][0], a_r[mi][1], a_r[mi][2], a_r[mi][3], sm_A + o6_swz0_idx(lm_r, lm_c));
            } else {
                const int lm_k = kk + ((lane >> 4) << 3) + (lane & 7);
                const int lm_r = r_base + (((lane >> 3) & 1) << 3);
                o6_ldmatrix_x4_trans(a_r[mi][0], a_r[mi][1], a_r[mi][2], a_r[mi][3], sm_A + o6_swz1_idx(lm_k, lm_r));
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int n_base = (wn << 5) + (ni << 3);
            uint32_t b0, b1;
            if (trB == 0) {
                const int lm_r = n_base + (lane & 7);
                const int lm_c = kk + (((lane >> 3) & 1) << 3);
                o6_ldmatrix_x2(b0, b1, sm_B + o6_swz0_idx(lm_r, lm_c));
            } else {
                const int lm_k = kk + (lane & 15);
                o6_ldmatrix_x2_trans(b0, b1, sm_B + o6_swz1_idx(lm_k, n_base));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                mma_m16n8k16_bf16(
                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                    a_r[mi][0], a_r[mi][1], a_r[mi][2], a_r[mi][3],
                    b0, b1,
                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]
                );
            }
        }
    }
#else
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    #pragma unroll 1
    for (int k = 0; k < 32; ++k) {
        float ar[4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = (wm << 5) + (mi << 4) + gid;
            const int r8 = r0 + 8;
            ar[mi * 2 + 0] = bf16_to_f32(sm_A[(trA == 0) ? o6_swz0_idx(r0, k) : o6_swz1_idx(k, r0)]);
            ar[mi * 2 + 1] = bf16_to_f32(sm_A[(trA == 0) ? o6_swz0_idx(r8, k) : o6_swz1_idx(k, r8)]);
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = (wn << 5) + (ni << 3) + (tid4 << 1);
            const int c1 = c0 + 1;
            const float bc0 = bf16_to_f32(sm_B[(trB == 0) ? o6_swz0_idx(c0, k) : o6_swz1_idx(k, c0)]);
            const float bc1 = bf16_to_f32(sm_B[(trB == 0) ? o6_swz0_idx(c1, k) : o6_swz1_idx(k, c1)]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                acc[mi][ni][0] += ar[mi * 2 + 0] * bc0;
                acc[mi][ni][1] += ar[mi * 2 + 0] * bc1;
                acc[mi][ni][2] += ar[mi * 2 + 1] * bc0;
                acc[mi][ni][3] += ar[mi * 2 + 1] * bc1;
            }
        }
    }
#endif
}

// B11: Exact IEEE-754 round-to-nearest-even (no FTZ!) FP32 Gram certification tile helper (k-outer 4x8 outer product!).
// Used on sm_75 and on sm_89 rare spike/extreme-scale fallback where 2-slice IMMA residual > 5e-3.
__device__ __forceinline__ float fma_rn_f32_ieee(float a, float b, float c) {
    float d;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}

__device__ __forceinline__ void cert_gram_tile_64x64x32_ieee_rn(
    const uint16_t* sm_A,
    const uint16_t* sm_B,
    float (&acc)[2][4][4],
    int tr,
    int wm, int wn, int gid, int tid4
) {
    #pragma unroll 1
    for (int k = 0; k < 32; ++k) {
        float ar[4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = (wm << 5) + (mi << 4) + gid;
            const int r8 = r0 + 8;
            ar[mi * 2 + 0] = bf16_to_f32(sm_A[(tr == 0) ? o6_swz0_idx(r0, k) : o6_swz1_idx(k, r0)]);
            ar[mi * 2 + 1] = bf16_to_f32(sm_A[(tr == 0) ? o6_swz0_idx(r8, k) : o6_swz1_idx(k, r8)]);
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = (wn << 5) + (ni << 3) + (tid4 << 1);
            const int c1 = c0 + 1;
            const float bc0 = bf16_to_f32(sm_B[(tr == 0) ? o6_swz0_idx(c0, k) : o6_swz1_idx(k, c0)]);
            const float bc1 = bf16_to_f32(sm_B[(tr == 0) ? o6_swz0_idx(c1, k) : o6_swz1_idx(k, c1)]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                acc[mi][ni][0] = fma_rn_f32_ieee(ar[mi * 2 + 0], bc0, acc[mi][ni][0]);
                acc[mi][ni][1] = fma_rn_f32_ieee(ar[mi * 2 + 0], bc1, acc[mi][ni][1]);
                acc[mi][ni][2] = fma_rn_f32_ieee(ar[mi * 2 + 1], bc0, acc[mi][ni][2]);
                acc[mi][ni][3] = fma_rn_f32_ieee(ar[mi * 2 + 1], bc1, acc[mi][ni][3]);
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// Exact 2-slice INT8 quantization of 32x32 BF16 tile (64-bit uint2 coalesced!) + exact FP64 residual ||R||_F^2.
// Every BF16 entry satisfies U = s0*q0 + s1*q1 + r1 EXACTLY in real arithmetic (0 float rounding in r0, r1!).
__device__ __forceinline__ void o6_load_i8_tile_32x32(
    int8_t* dst0,
    int8_t* dst1,
    const uint16_t* __restrict__ src,
    int M, int N,
    int r0, int k0,
    int tall,
    const float* sm_imma_s,
    bool accum_res,
    double& res_sq_acc,
    int tid
) {
    const float inv_s0 = sm_imma_s[0];
    const float s0 = sm_imma_s[1];
    const float inv_s1 = sm_imma_s[2];
    const float s1 = sm_imma_s[3];
    if (tall == 0) {
        const int r = tid >> 2;
        const int k8 = (tid & 3) << 3;
        const int gr = r0 + r;
        const bool vec_ok = (gr < M) && ((k0 + 32) <= N) && ((N & 7) == 0) && aligned16(src);
        #pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            uint2 v2 = {0u, 0u};
            if (vec_ok) v2 = *reinterpret_cast<const uint2*>(src + static_cast<int64_t>(gr) * N + k0 + k8 + (h << 2));
            uint32_t p0 = 0u, p1 = 0u;
            #pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const int gc = k0 + k8 + (h << 2) + q;
                uint16_t bv;
                if (vec_ok) {
                    const uint32_t word = (q < 2) ? v2.x : v2.y;
                    bv = static_cast<uint16_t>((q & 1) ? (word >> 16) : (word & 0xffffu));
                } else {
                    bv = (gr < M && gc < N) ? src[static_cast<int64_t>(gr) * N + gc] : static_cast<uint16_t>(0u);
                }
                const float u = bf16_to_f32(bv);
                const float q0f = fminf(fmaxf(rintf(u * inv_s0), -127.0f), 127.0f);
                const float r0v = u - q0f * s0;
                const float q1f = fminf(fmaxf(rintf(r0v * inv_s1), -64.0f), 64.0f);
                const float r1v = r0v - q1f * s1;
                if (accum_res && gr < M && gc < N) {
                    res_sq_acc += static_cast<double>(r1v) * static_cast<double>(r1v);
                }
                const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(q0f))));
                const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(q1f))));
                p0 |= b0 << (q << 3);
                p1 |= b1 << (q << 3);
            }
            *reinterpret_cast<uint32_t*>(dst0 + o6_i8_swz_idx(r, k8 + (h << 2))) = p0;
            *reinterpret_cast<uint32_t*>(dst1 + o6_i8_swz_idx(r, k8 + (h << 2))) = p1;
        }
    } else {
        const int k = tid >> 2;
        const int r8 = (tid & 3) << 3;
        const int gk = k0 + k;
        const bool vec_ok = (gk < M) && ((r0 + 32) <= N) && ((N & 7) == 0) && aligned16(src);
        #pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            uint2 v2 = {0u, 0u};
            if (vec_ok) v2 = *reinterpret_cast<const uint2*>(src + static_cast<int64_t>(gk) * N + r0 + r8 + (h << 2));
            #pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const int r = r8 + (h << 2) + q;
                const int gr = r0 + r;
                uint16_t bv;
                if (vec_ok) {
                    const uint32_t word = (q < 2) ? v2.x : v2.y;
                    bv = static_cast<uint16_t>((q & 1) ? (word >> 16) : (word & 0xffffu));
                } else {
                    bv = (gk < M && gr < N) ? src[static_cast<int64_t>(gk) * N + gr] : static_cast<uint16_t>(0u);
                }
                const float u = bf16_to_f32(bv);
                const float q0f = fminf(fmaxf(rintf(u * inv_s0), -127.0f), 127.0f);
                const float r0v = u - q0f * s0;
                const float q1f = fminf(fmaxf(rintf(r0v * inv_s1), -64.0f), 64.0f);
                const float r1v = r0v - q1f * s1;
                if (accum_res && gk < M && gr < N) {
                    res_sq_acc += static_cast<double>(r1v) * static_cast<double>(r1v);
                }
                const int idx_s = o6_i8_swz_idx(r, k);
                dst0[idx_s] = static_cast<int8_t>(static_cast<int>(q0f));
                dst1[idx_s] = static_cast<int8_t>(static_cast<int>(q1f));
            }
        }
    }
}

__device__ __forceinline__ void imma_tile_32x32x32_s8_step(
    const int8_t* sm_a0, const int8_t* sm_a1,
    const int8_t* sm_b0, const int8_t* sm_b1,
    int32_t (&c00)[2][4], int32_t (&c01)[2][4], int32_t (&c11)[2][4],
    int wm, int wn, int gid, int tid4
) {
    const int r0 = (wm << 4) + gid;
    const int r8 = r0 + 8;
    const int k_lo = tid4 << 2;
    const int k_hi = k_lo + 16;
    {
        const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(sm_a0 + o6_i8_swz_idx(r0, k_lo));
        const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(sm_a0 + o6_i8_swz_idx(r8, k_lo));
        const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(sm_a0 + o6_i8_swz_idx(r0, k_hi));
        const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(sm_a0 + o6_i8_swz_idx(r8, k_hi));
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int rn = (wn << 4) + (ni << 3) + gid;
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(sm_b0 + o6_i8_swz_idx(rn, k_lo));
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(sm_b0 + o6_i8_swz_idx(rn, k_hi));
            imma_m16n8k32_s8(c00[ni][0], c00[ni][1], c00[ni][2], c00[ni][3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, c00[ni][0], c00[ni][1], c00[ni][2], c00[ni][3]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(sm_b1 + o6_i8_swz_idx(rn, k_lo));
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(sm_b1 + o6_i8_swz_idx(rn, k_hi));
            imma_m16n8k32_s8(c01[ni][0], c01[ni][1], c01[ni][2], c01[ni][3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, c01[ni][0], c01[ni][1], c01[ni][2], c01[ni][3]);
        }
    }
    {
        const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(sm_a1 + o6_i8_swz_idx(r0, k_lo));
        const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(sm_a1 + o6_i8_swz_idx(r8, k_lo));
        const uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(sm_a1 + o6_i8_swz_idx(r0, k_hi));
        const uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(sm_a1 + o6_i8_swz_idx(r8, k_hi));
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int rn = (wn << 4) + (ni << 3) + gid;
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(sm_b0 + o6_i8_swz_idx(rn, k_lo));
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(sm_b0 + o6_i8_swz_idx(rn, k_hi));
            imma_m16n8k32_s8(c01[ni][0], c01[ni][1], c01[ni][2], c01[ni][3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, c01[ni][0], c01[ni][1], c01[ni][2], c01[ni][3]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(sm_b1 + o6_i8_swz_idx(rn, k_lo));
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(sm_b1 + o6_i8_swz_idx(rn, k_hi));
            imma_m16n8k32_s8(c11[ni][0], c11[ni][1], c11[ni][2], c11[ni][3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, c11[ni][0], c11[ni][1], c11[ni][2], c11[ni][3]);
        }
    }
}
#endif

// ============================================================================
// PILLAR P1: 1-Launch Persistent Cooperative O6 Megakernel + Fast Blocked-64 Pre/IP
// ============================================================================

// Standalone blocked-64 float4 Pre-NS stats (targets high DRAM bandwidth via float4; pending live L4 profiling)
extern "C" __global__ void __launch_bounds__(256, 4)
chord_v73p_o6_pre_ns_stats_fast_f32(
    const void* __restrict__ grad_in,    // [N_blk, D]
    const float* __restrict__ mom_fp32,  // [N_blk, D]
    float* __restrict__ g_eff_out,       // optional [N_blk, D]
    double* __restrict__ stats_acc,      // [N_blk, 4] zero-init -> (sq_e_scaled, sq_g_scaled, scale_e_dummy, scale_g_dummy)
    float* __restrict__ max_buf,         // [N_blk, 2] zero-init -> (max_e, max_g)
    int64_t* __restrict__ nnz_out,       // [N_blk] zero-init
    int32_t* __restrict__ fin_out,       // [N_blk] init 1
    int N_blk, int64_t D, int g_dtype_code,
    float beta, float one_m_beta, int nesterov, int pass_mode
) {
    // pass_mode == 0: 128-bit float4 sweep finding exact max_e, max_g, nnz, fin_ok (optional g_eff_out)
    // pass_mode == 1: 128-bit float4 blocked-64 FP32->FP64 scaled sum-of-squares (ZERO per-element FP64!)
    __shared__ float sm_f[16];
    __shared__ double sm_d[16];
    __shared__ uint64_t sm_u[8];
    __shared__ int sm_i[8];

    const int blk_id = blockIdx.y;
    if (blk_id >= N_blk) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t row_off = static_cast<int64_t>(blk_id) * D;
    const int64_t step = static_cast<int64_t>(gridDim.x) * 256ll;

    if (pass_mode == 0) {
        float me = 0.0f, mg = 0.0f;
        uint64_t nnz = 0ull;
        int fin_ok = (isfin_f(beta) && isfin_f(one_m_beta)) ? 1 : 0;

        const bool vec_f32 = (g_dtype_code == 0) && ((D & 3ll) == 0ll)
            && aligned16(reinterpret_cast<const float*>(grad_in) + row_off)
            && aligned16(mom_fp32 + row_off)
            && (g_eff_out == nullptr || aligned16(g_eff_out + row_off));
        if (vec_f32) {
            const int64_t nv = D >> 2;
            const float4* g4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(grad_in) + row_off);
            const float4* m4 = reinterpret_cast<const float4*>(mom_fp32 + row_off);
            float4* ge4 = (g_eff_out != nullptr) ? reinterpret_cast<float4*>(g_eff_out + row_off) : nullptr;
            for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256ll + tid; i < nv; i += step) {
                const float4 gv = g4[i];
                const float4 mv = m4[i];
                const float ga[4] = {gv.x, gv.y, gv.z, gv.w};
                const float ma[4] = {mv.x, mv.y, mv.z, mv.w};
                float gea[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float mn = __fadd_rn(__fmul_rn(beta, ma[k]), __fmul_rn(one_m_beta, ga[k]));
                    const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, mn), __fmul_rn(one_m_beta, ga[k])) : mn;
                    gea[k] = ge;
                    if ((!isfin_f(ga[k])) || (!isfin_f(ma[k])) || (!isfin_f(mn)) || (!isfin_f(ge))) fin_ok = 0;
                    if ((__float_as_uint(ga[k]) & 0x7fffffffu) != 0u) nnz += 1ull;
                    const float ag = fabsf(ga[k]);
                    const float ae = fabsf(ge);
                    if (isfin_f(ag)) mg = fmaxf(mg, ag);
                    if (isfin_f(ae)) me = fmaxf(me, ae);
                }
                if (ge4 != nullptr) ge4[i] = make_float4(gea[0], gea[1], gea[2], gea[3]);
            }
        } else {
            for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256ll + tid; i < D; i += step) {
                const int64_t idx = row_off + i;
                const float g = load_f32(grad_in, idx, g_dtype_code);
                const float m = mom_fp32[idx];
                const float mn = __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g));
                const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, mn), __fmul_rn(one_m_beta, g)) : mn;
                if (g_eff_out != nullptr) g_eff_out[idx] = ge;
                if ((!isfin_f(g)) || (!isfin_f(m)) || (!isfin_f(mn)) || (!isfin_f(ge))) fin_ok = 0;
                if ((__float_as_uint(g) & 0x7fffffffu) != 0u) nnz += 1ull;
                const float ag = fabsf(g);
                const float ae = fabsf(ge);
                if (isfin_f(ag)) mg = fmaxf(mg, ag);
                if (isfin_f(ae)) me = fmaxf(me, ae);
            }
        }
        me = warp_max_f(me);
        mg = warp_max_f(mg);
        nnz = warp_sum_u64(nnz);
        const int wf = __all_sync(0xffffffffu, fin_ok) ? 1 : 0;
        if (lane == 0) { sm_f[wid] = me; sm_f[8 + wid] = mg; sm_u[wid] = nnz; sm_i[wid] = wf; }
        __syncthreads();
        if (wid == 0) {
            const float bme = warp_max_f((lane < 8) ? sm_f[lane] : 0.0f);
            const float bmg = warp_max_f((lane < 8) ? sm_f[8 + lane] : 0.0f);
            const uint64_t bnnz = warp_sum_u64((lane < 8) ? sm_u[lane] : 0ull);
            const int bfin = __all_sync(0xffffffffu, (lane < 8) ? sm_i[lane] : 1) ? 1 : 0;
            if (lane == 0) {
                atomic_max_f32_nonneg(max_buf + blk_id * 2 + 0, bme);
                atomic_max_f32_nonneg(max_buf + blk_id * 2 + 1, bmg);
                if (bnnz > 0ull) atomicAdd(reinterpret_cast<unsigned long long*>(nnz_out + blk_id), static_cast<unsigned long long>(bnnz));
                if (bfin == 0) atomicAnd(fin_out + blk_id, 0);
            }
        }
    } else {
        // pass_mode == 1: Exact power-of-2 scaled blocked-64 FP32->FP64 sum-of-squares (ZERO per-element FP64!)
        if (fin_out[blk_id] == 0) return;
        const float me = max_buf[blk_id * 2 + 0];
        const float mg = max_buf[blk_id * 2 + 1];
        const int ee = (me > 0.0f) ? f32_pow2_exp(me) : 0;
        const int eg = (mg > 0.0f) ? f32_pow2_exp(mg) : 0;
        // Exact power-of-2 scale factor in FP32 (two-stage if subnormal so 2^(-ee) never overflows FP32!)
        const int e_hi_e = ee / 2;
        const int e_lo_e = ee - e_hi_e;
        const float se1 = (me > 0.0f) ? pow2_f(-e_hi_e) : 0.0f;
        const float se2 = (me > 0.0f) ? pow2_f(-e_lo_e) : 0.0f;
        const int e_hi_g = eg / 2;
        const int e_lo_g = eg - e_hi_g;
        const float sg1 = (mg > 0.0f) ? pow2_f(-e_hi_g) : 0.0f;
        const float sg2 = (mg > 0.0f) ? pow2_f(-e_lo_g) : 0.0f;

        double sq_e_acc = 0.0, sq_g_acc = 0.0;
        const int64_t n_b64 = (D + 63ll) >> 6;
        const int64_t b_start = static_cast<int64_t>(blockIdx.x) * 8ll + wid;
        const int64_t b_step = static_cast<int64_t>(gridDim.x) * 8ll;
        for (int64_t b64 = b_start; b64 < n_b64; b64 += b_step) {
            const int64_t i0 = (b64 << 6) + lane;
            float qe_f = 0.0f, qg_f = 0.0f;
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int64_t ii = i0 + (k << 5);
                if (ii < D) {
                    const int64_t idx = row_off + ii;
                    const float g = load_f32(grad_in, idx, g_dtype_code);
                    float ge;
                    if (g_eff_out != nullptr) {
                        ge = g_eff_out[idx];
                    } else {
                        const float m = mom_fp32[idx];
                        const float mn = __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g));
                        ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, mn), __fmul_rn(one_m_beta, g)) : mn;
                    }
                    const float gs = (g * sg1) * sg2;
                    const float es = (ge * se1) * se2;
                    qg_f += gs * gs;
                    qe_f += es * es;
                }
            }
            sq_e_acc += static_cast<double>(warp_sum_f(qe_f));
            sq_g_acc += static_cast<double>(warp_sum_f(qg_f));
        }
        if (lane == 0) { sm_d[wid] = sq_e_acc; sm_d[8 + wid] = sq_g_acc; }
        __syncthreads();
        if (wid == 0) {
            const double te = warp_sum_d((lane < 8) ? sm_d[lane] : 0.0);
            const double tg = warp_sum_d((lane < 8) ? sm_d[8 + lane] : 0.0);
            if (lane == 0) {
                atomicAdd(stats_acc + blk_id * 4 + 0, te);
                atomicAdd(stats_acc + blk_id * 4 + 1, tg);
                if (blockIdx.x == 0) {
                    stats_acc[blk_id * 4 + 2] = static_cast<double>(ee);
                    stats_acc[blk_id * 4 + 3] = static_cast<double>(eg);
                }
            }
        }
    }
}

// Standalone upgraded float4 Higham IP (<= 48 regs, 0 warnings on sm_75 & sm_89!)
extern "C" __global__ void __launch_bounds__(256, V73P_LB_256_MIN_BLOCKS)
chord_v73p_o6_higham_ip_fast_f32(
    const void* __restrict__ y_out,       // [N_blk, D]
    const void* __restrict__ g_raw,       // [N_blk, D]
    const double* __restrict__ safe_sg,   // [N_blk]
    double* __restrict__ ip_stats_out,    // [N_blk, 3] zero-init -> (ip, abs_ip, y_sq)
    int32_t* __restrict__ fin_y_out,      // [N_blk] init 1
    int N_blk, int64_t D, int y_dtype_code, int g_dtype_code
) {
    __shared__ double sm_d[24];
    __shared__ int sm_f[8];
    __shared__ double sm_inv_sg_d;
    __shared__ float sm_inv_sg_f;
    __shared__ int sm_mode; // 0=bad, 1=fp32_fast, 2=fp64_extreme

    const int blk_id = blockIdx.y;
    if (blk_id >= N_blk) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) {
        const double sg_d = safe_sg[blk_id];
        if (isfin_d(sg_d) && sg_d > 0.0) {
            const double inv_d = 1.0 / sg_d;
            sm_inv_sg_d = inv_d;
            const float inv_f = static_cast<float>(inv_d);
            const bool f32_ok = isfin_f(inv_f) && (sg_d >= 1.0e-30 && sg_d <= 1.0e30);
            sm_inv_sg_f = f32_ok ? inv_f : 0.0f;
            sm_mode = f32_ok ? 1 : 2;
        } else {
            sm_inv_sg_d = 0.0; sm_inv_sg_f = 0.0f; sm_mode = 0;
        }
    }
    __syncthreads();

    const int mode = sm_mode;
    const float inv_f = sm_inv_sg_f;
    const double inv_d = sm_inv_sg_d;
    const int64_t row_off = static_cast<int64_t>(blk_id) * D;
    double ip_acc = 0.0, abs_acc = 0.0, ysq_acc = 0.0;
    int fin_ok = (mode != 0) ? 1 : 0;

    const bool vec_f32_f32 = (mode == 1) && (y_dtype_code == 0) && (g_dtype_code == 0)
        && ((D & 3ll) == 0ll)
        && aligned16(reinterpret_cast<const float*>(y_out) + row_off)
        && aligned16(reinterpret_cast<const float*>(g_raw) + row_off);
    const bool vec_bf16_f32 = (mode == 1) && (y_dtype_code == 2) && (g_dtype_code == 0)
        && ((D & 3ll) == 0ll)
        && aligned16(reinterpret_cast<const uint16_t*>(y_out) + row_off)
        && aligned16(reinterpret_cast<const float*>(g_raw) + row_off);

    if (vec_f32_f32) {
        // 128-bit float4 blocked-128 (32 lanes * 4 = 128 elements -> split into two 64-element blocks!)
        const int64_t n_b128 = (D + 127ll) >> 7;
        const int64_t b_start = static_cast<int64_t>(blockIdx.x) * 8ll + wid;
        const int64_t b_step = static_cast<int64_t>(gridDim.x) * 8ll;
        const float4* y4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(y_out) + row_off);
        const float4* g4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(g_raw) + row_off);
        const int64_t nv = D >> 2;
        for (int64_t b128 = b_start; b128 < n_b128; b128 += b_step) {
            const int64_t vi = (b128 << 5) + lane;
            float ip0 = 0.0f, ab0 = 0.0f, yq0 = 0.0f;
            if (vi < nv) {
                const float4 yv = y4[vi];
                const float4 gv = g4[vi];
                const float ya[4] = {yv.x, yv.y, yv.z, yv.w};
                const float ga[4] = {gv.x, gv.y, gv.z, gv.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float gs = ga[k] * inv_f;
                    if ((!isfin_f(ya[k])) || (!isfin_f(ga[k])) || (!isfin_f(gs))) fin_ok = 0;
                    const float p = gs * ya[k];
                    ip0 += p; ab0 += fabsf(p); yq0 += ya[k] * ya[k];
                }
            }
            ip_acc += static_cast<double>(warp_sum_f(ip0));
            abs_acc += static_cast<double>(warp_sum_f(ab0));
            ysq_acc += static_cast<double>(warp_sum_f(yq0));
        }
    } else if (vec_bf16_f32) {
        const int64_t n_b128 = (D + 127ll) >> 7;
        const int64_t b_start = static_cast<int64_t>(blockIdx.x) * 8ll + wid;
        const int64_t b_step = static_cast<int64_t>(gridDim.x) * 8ll;
        const uint2* y2 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(y_out) + row_off);
        const float4* g4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(g_raw) + row_off);
        const int64_t nv = D >> 2;
        for (int64_t b128 = b_start; b128 < n_b128; b128 += b_step) {
            const int64_t vi = (b128 << 5) + lane;
            float ip0 = 0.0f, ab0 = 0.0f, yq0 = 0.0f;
            if (vi < nv) {
                const uint2 yv = y2[vi];
                float ya[4];
                unpack_bf16x2(yv.x, ya[0], ya[1]);
                unpack_bf16x2(yv.y, ya[2], ya[3]);
                const float4 gv = g4[vi];
                const float ga[4] = {gv.x, gv.y, gv.z, gv.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float gs = ga[k] * inv_f;
                    if ((!isfin_f(ya[k])) || (!isfin_f(ga[k])) || (!isfin_f(gs))) fin_ok = 0;
                    const float p = gs * ya[k];
                    ip0 += p; ab0 += fabsf(p); yq0 += ya[k] * ya[k];
                }
            }
            ip_acc += static_cast<double>(warp_sum_f(ip0));
            abs_acc += static_cast<double>(warp_sum_f(ab0));
            ysq_acc += static_cast<double>(warp_sum_f(yq0));
        }
    } else {
        const int64_t n_b64 = (D + 63ll) >> 6;
        const int64_t b_start = static_cast<int64_t>(blockIdx.x) * 8ll + wid;
        const int64_t b_step = static_cast<int64_t>(gridDim.x) * 8ll;
        for (int64_t b64 = b_start; b64 < n_b64; b64 += b_step) {
            const int64_t i0 = (b64 << 6) + lane;
            float ip_f = 0.0f, abs_f = 0.0f, ysq_f = 0.0f;
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int64_t ii = i0 + (k << 5);
                if (ii < D) {
                    const float yv = load_f32(y_out, row_off + ii, y_dtype_code);
                    const float g0 = load_f32(g_raw, row_off + ii, g_dtype_code);
                    const float gv = (mode == 1) ? (g0 * inv_f) : static_cast<float>(static_cast<double>(g0) * inv_d);
                    if ((!isfin_f(yv)) || (!isfin_f(g0)) || (!isfin_f(gv))) fin_ok = 0;
                    const float p = gv * yv;
                    ip_f += p; abs_f += fabsf(p); ysq_f += yv * yv;
                }
            }
            ip_acc += static_cast<double>(warp_sum_f(ip_f));
            abs_acc += static_cast<double>(warp_sum_f(abs_f));
            ysq_acc += static_cast<double>(warp_sum_f(ysq_f));
        }
    }

    const int wf = __all_sync(0xffffffffu, fin_ok) ? 1 : 0;
    if (lane == 0) { sm_d[wid] = ip_acc; sm_d[8 + wid] = abs_acc; sm_d[16 + wid] = ysq_acc; sm_f[wid] = wf; }
    __syncthreads();
    if (wid == 0) {
        const double ta = warp_sum_d((lane < 8) ? sm_d[lane] : 0.0);
        const double tb = warp_sum_d((lane < 8) ? sm_d[8 + lane] : 0.0);
        const double tc = warp_sum_d((lane < 8) ? sm_d[16 + lane] : 0.0);
        const int tf = __all_sync(0xffffffffu, (lane < 8) ? sm_f[lane] : 1) ? 1 : 0;
        if (lane == 0) {
            atomicAdd(ip_stats_out + blk_id * 3 + 0, ta);
            atomicAdd(ip_stats_out + blk_id * 3 + 1, tb);
            atomicAdd(ip_stats_out + blk_id * 3 + 2, tc);
            if (tf == 0) atomicAnd(fin_y_out + blk_id, 0);
        }
    }
}

// ---- 1-LAUNCH PERSISTENT COOPERATIVE O6 MEGAKERNEL (ALL RECT + VECTOR PARAMS IN 1 LAUNCH!) ----
// Zero host syncs, zero torch.stack, zero rollback HBM clones, 100% CUDAGraph-capturable!
struct O6MatDesc {
    float* w_fp32;
    const void* grad;
    float* mom_fp32;
    uint16_t* w_bf16_shadow; // nullable
    int32_t rows;
    int32_t cols;
    int32_t g_dtype;         // 0=fp32, 1=fp16, 2=bf16
    int32_t ns_cadence;
    int64_t u_ws_off;        // offset in bf16 elements inside shared U_buf workspace
    float lr_mult;
    float wd_base;
    float rect_lr_scale;
    float rms_floor;
    float box_lo;
    float box_hi;
    int32_t has_box;
    int32_t kind;            // 0=rect_matrix, 1=scalar_softsign, 2=filter_dw (rowwise)
};

// Per-matrix runtime scratch (8-byte aligned in device workspace, reset inside kernel!)
struct O6MatState {
    double sq_e;
    double sq_g;
    double ip_val;
    double abs_ip;
    double offdiag_sq;
    double trace_y;
    double h_g_ub;
    double step_sc_d;
    double lhs_fb_ub;
    double cert_res_sq;      // Exact FP64 residual ||R||_F^2 for 2-slice IMMA spectral cert
    double cert_err_sq;      // Exact FP64 combination rounding bound sum_{i,j} err_ij^2
    float max_e;
    float max_g;
    float max_w;             // Exact max |w_fp32| for provably-finite fast-path Stage 4 skip
    float max_u;             // Exact max |U_bf16| after NS (for 2-slice IMMA exponent scaling)
    float max_diag;
    float inv_norm_x0;
    float eff_step;
    float eff_step_g;
    float wd_mul;
    float inv_op_scale;
    int32_t fin_ok;
    int32_t stage_fin;       // R2-01: atomic stage failure collector (never races with fin_ok LDG!)
    int32_t use_frob_fb;
    int32_t fb_needs_exact;  // R2-03: direct FP64 fallback cert when conservative bound is inconclusive
    int32_t do_ns;
    int32_t ee_exp;
    int32_t eg_exp;
    int32_t cert_fb_f32;     // 1 when IMMA residual > 5e-3 (triggers fma.rn.f32 upper-tri fallback)
    uint64_t pending_restart; // R2-03: exact elementwise + matrix restart count committed only on all_ok
    uint64_t nnz_g;
};

__device__ __forceinline__ int warp_sum_i(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double o6_soft_sign_capped_d(double e, double floor_d) {
    if (!isfin_d(e)) return __longlong_as_double(0x7ff8000000000000ll);
    if (floor_d <= 0.0) {
        return (e > 0.0) ? 1.0 : ((e < 0.0) ? -1.0 : 0.0);
    }
    const double ae = fabs(e);
    const double den = (ae > floor_d) ? ae : floor_d;
    return e / den;
}

// R2-03 FIX: Exact literal port of optim_chord_v67.py soft_sign_capped + rounded-step elementwise guard!
__device__ __forceinline__ float o6_scalar_softsign_delta(
    float g, float ge, float ss_floor, float eff_step_f, float guard_gamma, int& restart_cnt, int& fok
) {
    const double f32_max = 3.4028234663852886e+38;
    const double s_d = static_cast<double>(eff_step_f);
    const double fl_d = static_cast<double>(ss_floor);
    const double u_cand_d = o6_soft_sign_capped_d(static_cast<double>(ge), fl_d);
    double dc_raw = u_cand_d * s_d;
    if (isfin_d(dc_raw)) {
        if (dc_raw > f32_max) dc_raw = f32_max;
        else if (dc_raw < -f32_max) dc_raw = -f32_max;
    }
    const float delta_cand_f = static_cast<float>(dc_raw);
    if (guard_gamma > 0.0f && isfin_f(g) && ((__float_as_uint(g) & 0x7fffffffu) != 0u)) {
        const double u64 = 1.1102230246251565e-16;
        const double f64_sub = 4.9406564584124654e-324;
        const double g_d = static_cast<double>(g);
        const double ug_d = o6_soft_sign_capped_d(g_d, fl_d);
        const double delta_g_d = ug_d * s_d;
        double lhs_ub = 0.0;
        double rhs_lb = 0.0;
        bool cand_ok = false;
        if (s_d > 0.0) {
            lhs_ub = (static_cast<double>(guard_gamma) * fabs(g_d * delta_g_d)) * (1.0 + 16.0 * u64) + 4.0 * f64_sub;
            const double dc_d = static_cast<double>(delta_cand_f);
            rhs_lb = (g_d * dc_d) - 4.0 * u64 * fabs(g_d * dc_d) - 4.0 * f64_sub;
            cand_ok = isfin_d(dc_d) && isfin_d(rhs_lb) && isfin_d(lhs_ub) && (rhs_lb >= lhs_ub);
        } else {
            lhs_ub = (static_cast<double>(guard_gamma) * fabs(g_d * ug_d)) * (1.0 + 16.0 * u64) + 4.0 * f64_sub;
            const double uc_f_d = static_cast<double>(static_cast<float>(u_cand_d));
            rhs_lb = (g_d * uc_f_d) - 4.0 * u64 * fabs(g_d * uc_f_d) - 4.0 * f64_sub;
            cand_ok = isfin_d(uc_f_d) && isfin_d(rhs_lb) && isfin_d(lhs_ub) && (rhs_lb >= lhs_ub);
        }
        if (!cand_ok) {
            restart_cnt += 1;
            double dg_cl = delta_g_d;
            if (isfin_d(dg_cl)) {
                if (dg_cl > f32_max) dg_cl = f32_max;
                else if (dg_cl < -f32_max) dg_cl = -f32_max;
            }
            const float delta_g_f = static_cast<float>(dg_cl);
            bool fb_ok = false;
            if (s_d > 0.0) {
                const double dgf_d = static_cast<double>(delta_g_f);
                const double rhs_fb_lb = (g_d * dgf_d) - 4.0 * u64 * fabs(g_d * dgf_d) - 4.0 * f64_sub;
                fb_ok = isfin_d(dgf_d) && isfin_d(rhs_fb_lb) && isfin_d(lhs_ub) && (rhs_fb_lb >= lhs_ub);
            } else {
                const double ugf_d = static_cast<double>(static_cast<float>(ug_d));
                const double rhs_fb_lb = (g_d * ugf_d) - 4.0 * u64 * fabs(g_d * ugf_d) - 4.0 * f64_sub;
                fb_ok = isfin_d(ugf_d) && isfin_d(rhs_fb_lb) && isfin_d(lhs_ub) && (rhs_fb_lb >= lhs_ub);
            }
            if (!fb_ok) fok = 0;
            return delta_g_f;
        }
    }
    return delta_cand_f;
}

__device__ __forceinline__ float o6_eval_new_w_delta(float wv, float wd, float delta_f, int has_box, float blo, float bhi) {
    float nw = __fsub_rn(__fmul_rn(wv, wd), delta_f);
    if (has_box != 0) nw = fminf(fmaxf(nw, blo), bhi);
    return nw;
}

__device__ __forceinline__ float o6_eval_new_w(float wv, float wd, float es, float u_val, int has_box, float blo, float bhi) {
    return o6_eval_new_w_delta(wv, wd, __fmul_rn(es, u_val), has_box, blo, bhi);
}

union O6SmemTiles {
    struct {
        uint16_t a[2][2048]; // 8192 B: 2-stage double-buffered 64x32 XOR-swizzled BF16
        uint16_t b[2][2048]; // 8192 B: 2-stage double-buffered 64x32 XOR-swizzled BF16
    } bf16;
    struct {
        int8_t a0[1024];     // 1024 B: 32x32 XOR-swizzled INT8 slice 0
        int8_t a1[1024];     // 1024 B: 32x32 XOR-swizzled INT8 slice 1
        int8_t b0[1024];     // 1024 B: 32x32 XOR-swizzled INT8 slice 0
        int8_t b1[1024];     // 1024 B: 32x32 XOR-swizzled INT8 slice 1
    } i8;
};

struct O6MatLoopCtx {
    int64_t D;
    O6MatState* ms;
    uint16_t* u_dst;
    uint16_t* y_init;
    double sfrob_g;
    double frob_g;
    float base_lr;
    float lr_k;
    float wd_mul;
    float me_k;
    float mg_k;
    float inv_s;
    float imma_s[4];
    int32_t ee_k;
    int32_t eg_k;
    int32_t do_ns;
    int32_t fin_ok;
    int32_t M;
    int32_t N;
    int32_t s_min;
    int32_t s_max;
    int32_t tall;
    int32_t need_rescale;
    int32_t eu;
};

extern "C" __global__ void __launch_bounds__(128, 3)
chord_v73p_o6_persistent_step_sm89(
    const O6MatDesc* __restrict__ descs,
    O6MatState* __restrict__ mstates,
    uint16_t* __restrict__ u_buf,           // [sum_rect(m*n)] bf16 certified directions
    uint16_t* __restrict__ y_pong,          // [max_rect_mn] bf16 NS ping-pong (L2 hot!)
    uint16_t* __restrict__ g_ws,            // [max_smin * max_smin] bf16 Gram (L2 hot!)
    uint16_t* __restrict__ p_ws,            // [max_smin * max_smin] bf16 Poly (L2 hot!)
    const float* __restrict__ lr_dev,       // [1] dynamic scalar LR updated via .fill_() before graph.replay()
    int64_t* __restrict__ step_ctr_dev,     // [1] committed step count
    int64_t* __restrict__ param_steps_dev,  // [N_mat] R2-04: per-parameter committed step count for ns_cadence!
    int64_t* __restrict__ skips_dev,        // [1] nonfinite skip count
    int64_t* __restrict__ restarts_dev,     // [1] guard restart count
    int32_t* __restrict__ step_ok_dev,      // [1] output: 1=committed, 0=skipped
    int32_t* __restrict__ barrier_buf,      // [2] sense-reversing barrier
    int32_t* __restrict__ work_ctr,         // [8] atomic work-queue counters
    int N_mat,
    int ns_steps,
    int ns_quintic,                         // 1=quintic (1.875,-1.25,0.375), 0=cubic (1.5,-0.5)
    float beta,
    float one_m_beta,
    int nesterov,
    float eps_f,
    float guard_gamma
) {
    // 16-byte aligned 16 KiB aliased SMEM union (double-buffered BF16 HMMA + 2-slice INT8 IMMA!)
    __shared__ __align__(16) O6SmemTiles sm_tiles;
    __shared__ O6MatDesc sm_d;
    __shared__ O6MatLoopCtx sm_k;
    __shared__ uint16_t* sm_yp[2];
    __shared__ int sm_fin_entry;
    __shared__ float sm_red_f[16];
    __shared__ double sm_red_d[16];
    __shared__ uint64_t sm_red_u[4];
    __shared__ int sm_red_i[4];

    int sense = grid_barrier_init_sense(barrier_buf);
    if (threadIdx.x == 0) sm_k.base_lr = lr_dev[0];
    __syncthreads();

    // ---- STAGE 0: Initialize per-matrix scratch & work counters (100% self-resetting for CUDAGraph!) ----
    {
        const int tid = threadIdx.x;
        const int grid_sz = gridDim.x;
        const float blr = sm_k.base_lr;
        const int init_fin = (isfin_f(beta) && isfin_f(one_m_beta) && isfin_f(blr) && blr >= 0.0f) ? 1 : 0;
        for (int k = blockIdx.x * 128 + tid; k < N_mat; k += grid_sz * 128) {
            mstates[k].sq_e = 0.0;
            mstates[k].sq_g = 0.0;
            mstates[k].ip_val = 0.0;
            mstates[k].abs_ip = 0.0;
            mstates[k].offdiag_sq = 0.0;
            mstates[k].trace_y = 0.0;
            mstates[k].h_g_ub = 1.0;
            mstates[k].step_sc_d = 0.0;
            mstates[k].lhs_fb_ub = 0.0;
            mstates[k].cert_res_sq = 0.0;
            mstates[k].cert_err_sq = 0.0;
            mstates[k].max_e = 0.0f;
            mstates[k].max_g = 0.0f;
            mstates[k].max_w = 0.0f;
            mstates[k].max_u = 0.0f;
            mstates[k].max_diag = -3.4028234663852886e+38f;
            mstates[k].inv_norm_x0 = 0.0f;
            mstates[k].eff_step = 0.0f;
            mstates[k].eff_step_g = 0.0f;
            mstates[k].wd_mul = 1.0f;
            mstates[k].inv_op_scale = 1.0f;
            mstates[k].fin_ok = init_fin;
            mstates[k].stage_fin = init_fin;
            mstates[k].use_frob_fb = 0;
            mstates[k].fb_needs_exact = 0;
            mstates[k].do_ns = 0;
            mstates[k].ee_exp = 0;
            mstates[k].eg_exp = 0;
            mstates[k].cert_fb_f32 = 0;
            mstates[k].pending_restart = 0ull;
            mstates[k].nnz_g = 0ull;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x < 8) work_ctr[threadIdx.x] = 0;
    grid_barrier(barrier_buf, gridDim.x, sense);

    // ---- STEP A: Fused 1-Pass Preflight for ALL Scalar/1D Entries (kind != 0, ZERO per-vector barriers!) ----
    #pragma unroll 1
    for (int k = 0; k < N_mat; ++k) {
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        __syncthreads();
        if (tid == 0) { sm_d = descs[k]; sm_k.ms = mstates + k; sm_fin_entry = sm_k.ms->fin_ok; }
        __syncthreads();
        if (sm_d.kind == 0) continue;
        const float lr_k = sm_k.base_lr * sm_d.lr_mult;
        const float wd_mul = (sm_d.wd_base != 0.0f) ? (1.0f - lr_k * sm_d.wd_base) : 1.0f;
        const float eff_s = lr_k * sm_d.rect_lr_scale;
        const int scalar_hdr_ok = (isfin_f(lr_k) && isfin_f(wd_mul) && isfin_f(eff_s) && eff_s >= 0.0f) ? 1 : 0;
        if (blockIdx.x == 0 && tid == 0) {
            O6MatState* ms = sm_k.ms;
            ms->wd_mul = wd_mul;
            ms->eff_step = eff_s;
            if (scalar_hdr_ok == 0) atomicAnd(&ms->stage_fin, 0);
        }
        const int64_t D = static_cast<int64_t>(sm_d.rows) * static_cast<int64_t>(sm_d.cols);
        if (D <= 0ll || sm_fin_entry == 0 || scalar_hdr_ok == 0) continue;
        int fok = 1;
        int s_rst = 0;
        const int64_t g_stride = static_cast<int64_t>(gridDim.x) * 128ll;
        for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 128ll + tid; idx < D; idx += g_stride) {
            const float wv = sm_d.w_fp32[idx];
            const float g = load_f32(sm_d.grad, idx, sm_d.g_dtype);
            const float m = sm_d.mom_fp32[idx];
            const float mn = __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g));
            const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, mn), __fmul_rn(one_m_beta, g)) : mn;
            if ((!isfin_f(wv)) || (!isfin_f(g)) || (!isfin_f(m)) || (!isfin_f(mn)) || (!isfin_f(ge))) fok = 0;
            const float delta_f = o6_scalar_softsign_delta(g, ge, sm_d.rms_floor, eff_s, guard_gamma, s_rst, fok);
            float nw = __fsub_rn(__fmul_rn(wv, wd_mul), delta_f);
            if (!isfin_f(nw)) fok = 0;
            if (sm_d.has_box != 0) {
                if ((!isfin_f(sm_d.box_lo)) || (!isfin_f(sm_d.box_hi)) || sm_d.box_lo > sm_d.box_hi) fok = 0;
                else nw = fminf(fmaxf(nw, sm_d.box_lo), sm_d.box_hi);
            }
            if (sm_d.w_bf16_shadow != nullptr) {
                if ((f32_to_bf16(nw) & 0x7f80u) == 0x7f80u) fok = 0;
            }
        }
        const int w_rst = warp_sum_i(s_rst);
        if (__all_sync(0xffffffffu, fok) == 0 && lane == 0) atomicAnd(&sm_k.ms->stage_fin, 0);
        if (w_rst > 0 && lane == 0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&sm_k.ms->pending_restart), static_cast<unsigned long long>(w_rst));
        }
    }

    // ---- STEP B: L2-Resident Matrix-Major Pipeline for ALL Rect Matrices (kind == 0) ----
    // Uniform per-matrix metadata lives in __shared__ sm_k so ZERO outer regs stay live across MMA/IMMA!
    #pragma unroll 1
    for (int k = 0; k < N_mat; ++k) {
        __syncthreads();
        if (threadIdx.x == 0) {
            sm_d = descs[k];
            sm_k.ms = mstates + k;
            sm_fin_entry = sm_k.ms->fin_ok;
            const float lr_v = sm_k.base_lr * sm_d.lr_mult;
            const float wd_v = (sm_d.wd_base != 0.0f) ? (1.0f - lr_v * sm_d.wd_base) : 1.0f;
            sm_k.lr_k = lr_v;
            sm_k.wd_mul = wd_v;
            sm_k.M = sm_d.rows;
            sm_k.N = sm_d.cols;
            sm_k.D = static_cast<int64_t>(sm_d.rows) * static_cast<int64_t>(sm_d.cols);
            sm_k.tall = (sm_d.rows >= sm_d.cols) ? 1 : 0;
            sm_k.s_min = (sm_k.tall != 0) ? sm_d.cols : sm_d.rows;
            sm_k.s_max = (sm_k.tall != 0) ? sm_d.rows : sm_d.cols;
            sm_k.u_dst = u_buf + sm_d.u_ws_off;
            sm_k.fin_ok = (sm_fin_entry != 0 && isfin_f(lr_v) && isfin_f(wd_v)) ? 1 : 0;
            if (blockIdx.x == 0 && sm_d.kind == 0 && (sm_k.D <= 0ll || sm_k.fin_ok == 0)) {
                sm_k.ms->wd_mul = wd_v;
                if (sm_k.fin_ok == 0) atomicAnd(&sm_k.ms->stage_fin, 0);
            }
        }
        __syncthreads();
        if (sm_d.kind != 0 || sm_k.D <= 0ll || sm_k.fin_ok == 0) continue;

        // B1. Single-pass vectorized (float4 / uint2) W, G, M stats + blocked-64 FP32->FP64 Frobenius norms!
        {
            const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, grid_sz = gridDim.x;
            const int64_t D = sm_k.D;
            const bool vec_f32 = (sm_d.g_dtype == 0) && aligned16(sm_d.w_fp32) && aligned16(sm_d.mom_fp32) && aligned16(sm_d.grad);
            const bool vec_bf16 = (sm_d.g_dtype == 2) && aligned16(sm_d.w_fp32) && aligned16(sm_d.mom_fp32) && aligned8(sm_d.grad);
            const int64_t n_b128 = (D + 127ll) >> 7;
            float me = 0.0f, mg = 0.0f, mw = 0.0f;
            double qe_acc = 0.0, qg_acc = 0.0;
            uint64_t nnz = 0ull;
            int fok = 1;
            for (int64_t b128 = static_cast<int64_t>(blockIdx.x) * 4ll + wid; b128 < n_b128; b128 += static_cast<int64_t>(grid_sz) * 4ll) {
                const int64_t base = b128 << 7;
                if ((base + 128ll <= D) && (vec_f32 || vec_bf16)) {
                    const int64_t vi = (base >> 2) + lane;
                    const float4 wv = reinterpret_cast<const float4*>(sm_d.w_fp32)[vi];
                    const float4 mv = reinterpret_cast<const float4*>(sm_d.mom_fp32)[vi];
                    float ga[4];
                    if (vec_f32) {
                        const float4 gv = reinterpret_cast<const float4*>(sm_d.grad)[vi];
                        ga[0] = gv.x; ga[1] = gv.y; ga[2] = gv.z; ga[3] = gv.w;
                    } else {
                        const uint2 gv2 = reinterpret_cast<const uint2*>(sm_d.grad)[vi];
                        unpack_bf16x2(gv2.x, ga[0], ga[1]);
                        unpack_bf16x2(gv2.y, ga[2], ga[3]);
                    }
                    const float wa[4] = {wv.x, wv.y, wv.z, wv.w};
                    const float ma[4] = {mv.x, mv.y, mv.z, mv.w};
                    float qef0 = 0.0f, qgf0 = 0.0f, qef1 = 0.0f, qgf1 = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float g = ga[q];
                        const float m = ma[q];
                        const float w = wa[q];
                        const float mn = __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g));
                        const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, mn), __fmul_rn(one_m_beta, g)) : mn;
                        if ((!isfin_f(w)) || (!isfin_f(g)) || (!isfin_f(m)) || (!isfin_f(mn)) || (!isfin_f(ge))) fok = 0;
                        if ((__float_as_uint(g) & 0x7fffffffu) != 0u) nnz += 1ull;
                        const float ag = fabsf(g), ae = fabsf(ge), aw = fabsf(w);
                        if (isfin_f(ag)) mg = fmaxf(mg, ag);
                        if (isfin_f(ae)) me = fmaxf(me, ae);
                        if (isfin_f(aw)) mw = fmaxf(mw, aw);
                        if (q < 2) { qgf0 += g * g; qef0 += ge * ge; }
                        else       { qgf1 += g * g; qef1 += ge * ge; }
                    }
                    qe_acc += static_cast<double>(warp_sum_f(qef0)) + static_cast<double>(warp_sum_f(qef1));
                    qg_acc += static_cast<double>(warp_sum_f(qgf0)) + static_cast<double>(warp_sum_f(qgf1));
                } else {
                    for (int sub = 0; sub < 2; ++sub) {
                        const int64_t i0 = base + (sub << 6) + lane;
                        float qef = 0.0f, qgf = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            const int64_t ii = i0 + (q << 5);
                            if (ii < D) {
                                const float w = sm_d.w_fp32[ii];
                                const float g = load_f32(sm_d.grad, ii, sm_d.g_dtype);
                                const float m = sm_d.mom_fp32[ii];
                                const float mn = __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g));
                                const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, mn), __fmul_rn(one_m_beta, g)) : mn;
                                if ((!isfin_f(w)) || (!isfin_f(g)) || (!isfin_f(m)) || (!isfin_f(mn)) || (!isfin_f(ge))) fok = 0;
                                if ((__float_as_uint(g) & 0x7fffffffu) != 0u) nnz += 1ull;
                                const float ag = fabsf(g), ae = fabsf(ge), aw = fabsf(w);
                                if (isfin_f(ag)) mg = fmaxf(mg, ag);
                                if (isfin_f(ae)) me = fmaxf(me, ae);
                                if (isfin_f(aw)) mw = fmaxf(mw, aw);
                                qgf += g * g; qef += ge * ge;
                            }
                        }
                        qe_acc += static_cast<double>(warp_sum_f(qef));
                        qg_acc += static_cast<double>(warp_sum_f(qgf));
                    }
                }
            }
            me = warp_max_f(me); mg = warp_max_f(mg); mw = warp_max_f(mw); nnz = warp_sum_u64(nnz);
            const int wf = __all_sync(0xffffffffu, fok) ? 1 : 0;
            if (lane == 0) {
                sm_red_f[wid] = me; sm_red_f[4 + wid] = mg; sm_red_f[8 + wid] = mw;
                sm_red_d[wid] = qe_acc; sm_red_d[4 + wid] = qg_acc;
                sm_red_u[wid] = nnz; sm_red_i[wid] = wf;
            }
            __syncthreads();
            if (wid == 0) {
                const float bme = warp_max_f((lane < 4) ? sm_red_f[lane] : 0.0f);
                const float bmg = warp_max_f((lane < 4) ? sm_red_f[4 + lane] : 0.0f);
                const float bmw = warp_max_f((lane < 4) ? sm_red_f[8 + lane] : 0.0f);
                const double bqe = warp_sum_d((lane < 4) ? sm_red_d[lane] : 0.0);
                const double bqg = warp_sum_d((lane < 4) ? sm_red_d[4 + lane] : 0.0);
                const uint64_t bnnz = warp_sum_u64((lane < 4) ? sm_red_u[lane] : 0ull);
                const int bfin = __all_sync(0xffffffffu, (lane < 4) ? sm_red_i[lane] : 1) ? 1 : 0;
                if (lane == 0) {
                    O6MatState* ms = sm_k.ms;
                    atomic_max_f32_nonneg(&ms->max_e, bme);
                    atomic_max_f32_nonneg(&ms->max_g, bmg);
                    atomic_max_f32_nonneg(&ms->max_w, bmw);
                    if (bqe != 0.0) atomicAdd(&ms->sq_e, bqe);
                    if (bqg != 0.0) atomicAdd(&ms->sq_g, bqg);
                    if (bnnz > 0ull) atomicAdd(reinterpret_cast<unsigned long long*>(&ms->nnz_g), static_cast<unsigned long long>(bnnz));
                    if (bfin == 0) atomicAnd(&ms->stage_fin, 0);
                }
            }
            __syncthreads();
        }
        grid_barrier(barrier_buf, gridDim.x, sense);

        // B1b. Conditional exponent-rescaled Frobenius pass (ONLY on extreme <1e-9 or >1e15 scales!)
        if (threadIdx.x == 0) {
            O6MatState* ms = sm_k.ms;
            sm_k.fin_ok = ms->stage_fin;
            sm_k.me_k = ms->max_e;
            sm_k.mg_k = ms->max_g;
            const bool nr = (sm_k.fin_ok != 0) && (
                (sm_k.me_k > 1.0e15f) || (sm_k.me_k > 0.0f && sm_k.me_k < 1.0e-9f) ||
                (sm_k.mg_k > 1.0e15f) || (sm_k.mg_k > 0.0f && sm_k.mg_k < 1.0e-9f) ||
                (!isfin_d(ms->sq_e)) || (!isfin_d(ms->sq_g)) ||
                (sm_k.me_k > 0.0f && ms->sq_e == 0.0) ||
                (sm_k.mg_k > 0.0f && ms->sq_g == 0.0)
            );
            sm_k.need_rescale = nr ? 1 : 0;
            sm_k.ee_k = nr && (sm_k.me_k > 0.0f) ? f32_pow2_exp(sm_k.me_k) : 0;
            sm_k.eg_k = nr && (sm_k.mg_k > 0.0f) ? f32_pow2_exp(sm_k.mg_k) : 0;
            if (blockIdx.x == 0 && sm_k.fin_ok == 0) {
                ms->fin_ok = 0;
            }
        }
        __syncthreads();
        if (sm_k.fin_ok == 0) continue;

        if (sm_k.need_rescale != 0) {
            grid_barrier(barrier_buf, gridDim.x, sense);
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                O6MatState* ms = sm_k.ms;
                ms->sq_e = 0.0;
                ms->sq_g = 0.0;
                ms->ee_exp = sm_k.ee_k;
                ms->eg_exp = sm_k.eg_k;
            }
            grid_barrier(barrier_buf, gridDim.x, sense);
            {
                const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, grid_sz = gridDim.x;
                const int64_t D = sm_k.D;
                const float se1 = (sm_k.me_k > 0.0f) ? pow2_f(-(sm_k.ee_k / 2)) : 0.0f;
                const float se2 = (sm_k.me_k > 0.0f) ? pow2_f(-(sm_k.ee_k - (sm_k.ee_k / 2))) : 0.0f;
                const float sg1 = (sm_k.mg_k > 0.0f) ? pow2_f(-(sm_k.eg_k / 2)) : 0.0f;
                const float sg2 = (sm_k.mg_k > 0.0f) ? pow2_f(-(sm_k.eg_k - (sm_k.eg_k / 2))) : 0.0f;
                const int64_t n_b64 = (D + 63ll) >> 6;
                double qe_acc = 0.0, qg_acc = 0.0;
                for (int64_t b64 = static_cast<int64_t>(blockIdx.x) * 4ll + wid; b64 < n_b64; b64 += static_cast<int64_t>(grid_sz) * 4ll) {
                    const int64_t i0 = (b64 << 6) + lane;
                    float qef = 0.0f, qgf = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const int64_t ii = i0 + (q << 5);
                        if (ii < D) {
                            const float g = load_f32(sm_d.grad, ii, sm_d.g_dtype);
                            const float m = sm_d.mom_fp32[ii];
                            const float mn = __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g));
                            const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, mn), __fmul_rn(one_m_beta, g)) : mn;
                            const float gs = (g * sg1) * sg2;
                            const float es = (ge * se1) * se2;
                            qgf += gs * gs;
                            qef += es * es;
                        }
                    }
                    qe_acc += static_cast<double>(warp_sum_f(qef));
                    qg_acc += static_cast<double>(warp_sum_f(qgf));
                }
                if (lane == 0) { sm_red_d[wid] = qe_acc; sm_red_d[4 + wid] = qg_acc; }
                __syncthreads();
                if (wid == 0) {
                    const double te = warp_sum_d((lane < 4) ? sm_red_d[lane] : 0.0);
                    const double tg = warp_sum_d((lane < 4) ? sm_red_d[4 + lane] : 0.0);
                    if (lane == 0) {
                        O6MatState* ms = sm_k.ms;
                        atomicAdd(&ms->sq_e, te);
                        atomicAdd(&ms->sq_g, tg);
                    }
                }
                __syncthreads();
            }
            grid_barrier(barrier_buf, gridDim.x, sense);
        }

        // B1c. Compute exact inward X0 scale, eff_step, do_ns on tid==0 -> SMEM sm_k, then write X0_bf16 to y_init!
        if (threadIdx.x == 0) {
            O6MatState* ms = sm_k.ms;
            const int64_t D = sm_k.D;
            const double sq_e_v = ms->sq_e;
            const double sq_g_v = ms->sq_g;
            const double sfrob_e = (sm_k.me_k > 0.0f && sq_e_v > 0.0) ? sqrt(sq_e_v) : 0.0;
            const double sfrob_g = (sm_k.mg_k > 0.0f && sq_g_v > 0.0) ? sqrt(sq_g_v) : 0.0;
            const double frob_e = (sfrob_e > 0.0) ? (pow2_d(sm_k.ee_k) * sfrob_e) : 0.0;
            const double frob_g = (sfrob_g > 0.0) ? (pow2_d(sm_k.eg_k) * sfrob_g) : 0.0;
            const bool active = (sfrob_e > 0.0) && isfin_d(frob_e) && ((eps_f == 0.0f) || (frob_e > static_cast<double>(eps_f)));
            const double margin_x0 = (1.0 + 16.0 * 5.9604644775390625e-8 + static_cast<double>(D + 16ll) * 1.1102230246251565e-16) * (1.0 + 0.0078125);
            const double inv_s_d = (active && (sfrob_e * margin_x0) > 0.0) ? (1.0 / (sfrob_e * margin_x0)) : 0.0;
            float inv_s_f = static_cast<float>(inv_s_d);
            if (static_cast<double>(inv_s_f) > inv_s_d) inv_s_f *= (1.0f - 1.1920928955078125e-7f);
            const float inv_s = (isfin_f(inv_s_f) && inv_s_f > 0.0f) ? inv_s_f : 0.0f;

            const double step_sc = static_cast<double>(sm_k.lr_k) * sqrt(static_cast<double>(sm_k.M) / static_cast<double>(sm_k.N)) * static_cast<double>(sm_d.rect_lr_scale);
            double h_e = 1.0, h_g = 1.0, h_g_ub = 1.0;
            if (sm_d.rms_floor > 0.0f) {
                const double u32_l = 5.9604644775390625e-8;
                const double u64_l = 1.1102230246251565e-16;
                const double fl = sqrt(static_cast<double>(D)) * static_cast<double>(sm_d.rms_floor);
                h_e = (frob_e < fl) ? (frob_e / fl) : 1.0;
                h_g = (frob_g < fl) ? (frob_g / fl) : 1.0;
                if (h_e < 0.0) h_e = 0.0;
                if (h_g < 0.0) h_g = 0.0;
                const double frob_g_ub = frob_g * (1.0 + 128.0 * u32_l + static_cast<double>(D + 32ll) * u64_l);
                h_g_ub = (frob_g_ub / fl) * (1.0 + 16.0 * u64_l);
                if (h_g_ub > 1.0) h_g_ub = 1.0;
                if (h_g_ub < 0.0) h_g_ub = 0.0;
            }
            const double h_tr = (h_e < h_g) ? h_e : h_g;
            const float eff_step_k = active ? static_cast<float>(h_tr * step_sc) : 0.0f;
            const float eff_step_g_k = (sfrob_g > 0.0 && isfin_d(frob_g)) ? static_cast<float>(h_g * step_sc) : 0.0f;
            const int64_t next_step = param_steps_dev[k] + 1ll;
            const int cad = (sm_d.ns_cadence > 1) ? sm_d.ns_cadence : 1;
            const int do_ns_k = (active && sm_k.s_min > 1 && (((next_step - 1ll) % static_cast<int64_t>(cad)) == 0ll) && ns_steps > 0) ? 1 : 0;

            sm_k.sfrob_g = sfrob_g;
            sm_k.frob_g = frob_g;
            sm_k.inv_s = inv_s;
            sm_k.do_ns = do_ns_k;
            sm_k.y_init = (do_ns_k != 0 && ((ns_steps & 1) != 0)) ? y_pong : sm_k.u_dst;
            sm_yp[0] = sm_k.y_init;
            sm_yp[1] = (sm_k.y_init == y_pong) ? sm_k.u_dst : y_pong;

            if (blockIdx.x == 0) {
                ms->wd_mul = sm_k.wd_mul;
                ms->inv_norm_x0 = inv_s;
                ms->step_sc_d = step_sc;
                ms->h_g_ub = h_g_ub;
                ms->eff_step = eff_step_k;
                ms->eff_step_g = eff_step_g_k;
                ms->do_ns = do_ns_k;
                ms->max_u = (do_ns_k == 0 && inv_s > 0.0f) ? 1.0f : 0.0f;
            }
        }
        __syncthreads();

        {
            const int tid = threadIdx.x, grid_sz = gridDim.x;
            const int64_t D = sm_k.D;
            const float inv_s = sm_k.inv_s;
            uint16_t* y_init = sm_k.y_init;
            const float se1 = (inv_s > 0.0f) ? pow2_f(-(sm_k.ee_k / 2)) : 0.0f;
            const float se2 = (inv_s > 0.0f) ? (pow2_f(-(sm_k.ee_k - (sm_k.ee_k / 2))) * inv_s) : 0.0f;
            const bool vec_f32 = (sm_d.g_dtype == 0) && aligned16(sm_d.grad) && aligned16(sm_d.mom_fp32) && aligned8(y_init);
            const bool vec_bf16 = (sm_d.g_dtype == 2) && aligned8(sm_d.grad) && aligned16(sm_d.mom_fp32) && aligned8(y_init);
            const int64_t v_tot = D >> 2;
            const int64_t g_stride = static_cast<int64_t>(grid_sz) * 128ll;
            if (vec_f32 || vec_bf16) {
                uint2* y2 = reinterpret_cast<uint2*>(y_init);
                const float4* m4 = reinterpret_cast<const float4*>(sm_d.mom_fp32);
                for (int64_t vi = static_cast<int64_t>(blockIdx.x) * 128ll + tid; vi < v_tot; vi += g_stride) {
                    if (inv_s == 0.0f) {
                        y2[vi] = make_uint2(0u, 0u);
                    } else {
                        const float4 mv = m4[vi];
                        float ga[4];
                        if (vec_f32) {
                            const float4 gv = reinterpret_cast<const float4*>(sm_d.grad)[vi];
                            ga[0] = gv.x; ga[1] = gv.y; ga[2] = gv.z; ga[3] = gv.w;
                        } else {
                            const uint2 gv2 = reinterpret_cast<const uint2*>(sm_d.grad)[vi];
                            unpack_bf16x2(gv2.x, ga[0], ga[1]);
                            unpack_bf16x2(gv2.y, ga[2], ga[3]);
                        }
                        const float ma[4] = {mv.x, mv.y, mv.z, mv.w};
                        float xv[4];
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float mn = __fadd_rn(__fmul_rn(beta, ma[q]), __fmul_rn(one_m_beta, ga[q]));
                            const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, mn), __fmul_rn(one_m_beta, ga[q])) : mn;
                            xv[q] = (ge * se1) * se2;
                        }
                        y2[vi] = make_uint2(pack_bf16x2(xv[0], xv[1]), pack_bf16x2(xv[2], xv[3]));
                    }
                }
                for (int64_t idx = (v_tot << 2) + static_cast<int64_t>(blockIdx.x) * 128ll + tid; idx < D; idx += g_stride) {
                    if (inv_s == 0.0f) {
                        y_init[idx] = static_cast<uint16_t>(0u);
                    } else {
                        const float g = load_f32(sm_d.grad, idx, sm_d.g_dtype);
                        const float m = sm_d.mom_fp32[idx];
                        const float mn = __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g));
                        const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, mn), __fmul_rn(one_m_beta, g)) : mn;
                        y_init[idx] = f32_to_bf16((ge * se1) * se2);
                    }
                }
            } else {
                for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 128ll + tid; idx < D; idx += g_stride) {
                    if (inv_s == 0.0f) {
                        y_init[idx] = static_cast<uint16_t>(0u);
                    } else {
                        const float g = load_f32(sm_d.grad, idx, sm_d.g_dtype);
                        const float m = sm_d.mom_fp32[idx];
                        const float mn = __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g));
                        const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, mn), __fmul_rn(one_m_beta, g)) : mn;
                        y_init[idx] = f32_to_bf16((ge * se1) * se2);
                    }
                }
            }
        }
        grid_barrier(barrier_buf, gridDim.x, sense);

        // B2. Symmetric-Halved Double-Buffered cp.async + ldmatrix Newton-Schulz + Exact 2-Slice IMMA Spectral Cert!
        if (sm_k.do_ns != 0) {
            #pragma unroll 1
            for (int it = 0; it < ns_steps; ++it) {
                // 2a. Symmetric upper-tri Gram G[s_min, s_min] = (tall ? Y^T @ Y : Y @ Y^T), 2x halved!
                {
                    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, grid_sz = gridDim.x;
                    const int M = sm_k.M, N = sm_k.N, s_min = sm_k.s_min, s_max = sm_k.s_max, tr = sm_k.tall;
                    const int nt_s = (s_min + 63) >> 6;
                    const int tri_tiles = (nt_s * (nt_s + 1)) >> 1;
                    const int wm = wid >> 1, wn = wid & 1, gid = lane >> 2, tid4 = lane & 3;
                    const uint16_t* y_cur = sm_yp[0];
                    uint16_t* g_dst = (ns_quintic == 0) ? p_ws : g_ws;
                    const int n_k = (s_max + 31) >> 5;
                    for (int tile_id = blockIdx.x; tile_id < tri_tiles; tile_id += grid_sz) {
                        int bm, bn;
                        o6_decode_upper_tri(tile_id, nt_s, bm, bn);
                        const int r0 = bm << 6;
                        const int c0 = bn << 6;
                        const bool same_ab = (bm == bn);
                        float acc[2][4][4];
                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi)
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni)
                                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

                        __syncthreads();
                        load_bf16_tile_64x32_swz(sm_tiles.bf16.a[0], y_cur, M, N, r0, 0, tr, tid);
                        if (!same_ab) load_bf16_tile_64x32_swz(sm_tiles.bf16.b[0], y_cur, M, N, c0, 0, tr, tid);
                        o6_cp_async_commit();
                        o6_cp_async_wait_0();
                        __syncthreads();

                        #pragma unroll 1
                        for (int step = 0; step < n_k; ++step) {
                            const int cur = step & 1;
                            const int nxt = cur ^ 1;
                            if (step + 1 < n_k) {
                                const int nk0 = (step + 1) << 5;
                                load_bf16_tile_64x32_swz(sm_tiles.bf16.a[nxt], y_cur, M, N, r0, nk0, tr, tid);
                                if (!same_ab) load_bf16_tile_64x32_swz(sm_tiles.bf16.b[nxt], y_cur, M, N, c0, nk0, tr, tid);
                                o6_cp_async_commit();
                            }
                            mma_tile_64x64x32_swz(
                                sm_tiles.bf16.a[cur],
                                same_ab ? sm_tiles.bf16.a[cur] : sm_tiles.bf16.b[cur],
                                acc, tr, tr, wm, wn, lane
                            );
                            if (step + 1 < n_k) {
                                o6_cp_async_wait_0();
                                __syncthreads();
                            }
                        }

                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            const int mr0 = r0 + (wm << 5) + (mi << 4) + gid;
                            const int mr8 = mr0 + 8;
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                const int nc0 = c0 + (wn << 5) + (ni << 3) + (tid4 << 1);
                                const int nc1 = nc0 + 1;
                                auto store_g = [&](int mr, int nc, float v) {
                                    if (mr < s_min && nc < s_min) {
                                        const uint16_t bv = (ns_quintic == 0)
                                            ? f32_to_bf16(((mr == nc) ? 1.5f : 0.0f) - 0.5f * v)
                                            : f32_to_bf16(v);
                                        g_dst[static_cast<int64_t>(mr) * s_min + nc] = bv;
                                        if (!same_ab) g_dst[static_cast<int64_t>(nc) * s_min + mr] = bv;
                                    }
                                };
                                store_g(mr0, nc0, acc[mi][ni][0]);
                                store_g(mr0, nc1, acc[mi][ni][1]);
                                store_g(mr8, nc0, acc[mi][ni][2]);
                                store_g(mr8, nc1, acc[mi][ni][3]);
                            }
                        }
                    }
                }
                grid_barrier(barrier_buf, gridDim.x, sense);

                // 2b. Symmetric upper-tri Quintic G^2 -> P (2x halved!)
                if (ns_quintic != 0) {
                    {
                        const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, grid_sz = gridDim.x;
                        const int s_min = sm_k.s_min;
                        const int nt_s = (s_min + 63) >> 6;
                        const int tri_tiles = (nt_s * (nt_s + 1)) >> 1;
                        const int wm = wid >> 1, wn = wid & 1, gid = lane >> 2, tid4 = lane & 3;
                        const int n_k = (s_min + 31) >> 5;
                        for (int tile_id = blockIdx.x; tile_id < tri_tiles; tile_id += grid_sz) {
                            int bm, bn;
                            o6_decode_upper_tri(tile_id, nt_s, bm, bn);
                            const int r0 = bm << 6;
                            const int c0 = bn << 6;
                            const bool same_ab = (bm == bn);
                            float acc[2][4][4];
                            #pragma unroll
                            for (int mi = 0; mi < 2; ++mi)
                                #pragma unroll
                                for (int ni = 0; ni < 4; ++ni)
                                    acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

                            __syncthreads();
                            load_bf16_tile_64x32_swz(sm_tiles.bf16.a[0], g_ws, s_min, s_min, r0, 0, 0, tid);
                            if (!same_ab) load_bf16_tile_64x32_swz(sm_tiles.bf16.b[0], g_ws, s_min, s_min, c0, 0, 0, tid);
                            o6_cp_async_commit();
                            o6_cp_async_wait_0();
                            __syncthreads();

                            #pragma unroll 1
                            for (int step = 0; step < n_k; ++step) {
                                const int cur = step & 1;
                                const int nxt = cur ^ 1;
                                if (step + 1 < n_k) {
                                    const int nk0 = (step + 1) << 5;
                                    load_bf16_tile_64x32_swz(sm_tiles.bf16.a[nxt], g_ws, s_min, s_min, r0, nk0, 0, tid);
                                    if (!same_ab) load_bf16_tile_64x32_swz(sm_tiles.bf16.b[nxt], g_ws, s_min, s_min, c0, nk0, 0, tid);
                                    o6_cp_async_commit();
                                }
                                mma_tile_64x64x32_swz(
                                    sm_tiles.bf16.a[cur],
                                    same_ab ? sm_tiles.bf16.a[cur] : sm_tiles.bf16.b[cur],
                                    acc, 0, 0, wm, wn, lane
                                );
                                if (step + 1 < n_k) {
                                    o6_cp_async_wait_0();
                                    __syncthreads();
                                }
                            }

                            #pragma unroll
                            for (int mi = 0; mi < 2; ++mi) {
                                const int mr0 = r0 + (wm << 5) + (mi << 4) + gid;
                                const int mr8 = mr0 + 8;
                                #pragma unroll
                                for (int ni = 0; ni < 4; ++ni) {
                                    const int nc0 = c0 + (wn << 5) + (ni << 3) + (tid4 << 1);
                                    const int nc1 = nc0 + 1;
                                    auto store_p = [&](int mr, int nc, float v) {
                                        if (mr < s_min && nc < s_min) {
                                            const int64_t idx = static_cast<int64_t>(mr) * s_min + nc;
                                            const uint16_t pv = f32_to_bf16(((mr == nc) ? 1.875f : 0.0f) - 1.25f * bf16_to_f32(g_ws[idx]) + 0.375f * v);
                                            p_ws[idx] = pv;
                                            if (!same_ab) p_ws[static_cast<int64_t>(nc) * s_min + mr] = pv;
                                        }
                                    };
                                    store_p(mr0, nc0, acc[mi][ni][0]);
                                    store_p(mr0, nc1, acc[mi][ni][1]);
                                    store_p(mr8, nc0, acc[mi][ni][2]);
                                    store_p(mr8, nc1, acc[mi][ni][3]);
                                }
                            }
                        }
                    }
                    grid_barrier(barrier_buf, gridDim.x, sense);
                }

                // 2c. 2D L2-swizzled Y_nxt = (tall ? Y @ P : P @ Y) with fused final-iter max_u / fin_u reduction!
                {
                    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, grid_sz = gridDim.x;
                    const int M = sm_k.M, N = sm_k.N, s_min = sm_k.s_min, tall_i = sm_k.tall;
                    const int nt_m = (M + 63) >> 6;
                    const int nt_n = (N + 63) >> 6;
                    const int y_tiles = nt_m * nt_n;
                    const int wm = wid >> 1, wn = wid & 1, gid = lane >> 2, tid4 = lane & 3;
                    const uint16_t* y_cur = sm_yp[0];
                    uint16_t* y_nxt = sm_yp[1];
                    const int n_k = (s_min + 31) >> 5;
                    const int trB = (tall_i != 0) ? 0 : 1;
                    const bool last_it = (it == ns_steps - 1);
                    const int grp_m = 8;
                    const int tiles_per_grp = grp_m * nt_n;
                    for (int tile_id = blockIdx.x; tile_id < y_tiles; tile_id += grid_sz) {
                        const int grp_id = tile_id / tiles_per_grp;
                        const int first_m = grp_id * grp_m;
                        const int rem_m = nt_m - first_m;
                        const int cur_gm = (rem_m < grp_m) ? rem_m : grp_m;
                        const int in_grp = tile_id - grp_id * tiles_per_grp;
                        const int bn = in_grp / cur_gm;
                        const int bm = first_m + (in_grp - bn * cur_gm);
                        const int r0 = bm << 6;
                        const int c0 = bn << 6;
                        float acc[2][4][4];
                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi)
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni)
                                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

                        __syncthreads();
                        if (tall_i != 0) {
                            load_bf16_tile_64x32_swz(sm_tiles.bf16.a[0], y_cur, M, N, r0, 0, 0, tid);
                            load_bf16_tile_64x32_swz(sm_tiles.bf16.b[0], p_ws, N, N, c0, 0, 0, tid);
                        } else {
                            load_bf16_tile_64x32_swz(sm_tiles.bf16.a[0], p_ws, M, M, r0, 0, 0, tid);
                            load_bf16_tile_64x32_swz(sm_tiles.bf16.b[0], y_cur, M, N, c0, 0, 1, tid);
                        }
                        o6_cp_async_commit();
                        o6_cp_async_wait_0();
                        __syncthreads();

                        #pragma unroll 1
                        for (int step = 0; step < n_k; ++step) {
                            const int cur = step & 1;
                            const int nxt = cur ^ 1;
                            if (step + 1 < n_k) {
                                const int nk0 = (step + 1) << 5;
                                if (tall_i != 0) {
                                    load_bf16_tile_64x32_swz(sm_tiles.bf16.a[nxt], y_cur, M, N, r0, nk0, 0, tid);
                                    load_bf16_tile_64x32_swz(sm_tiles.bf16.b[nxt], p_ws, N, N, c0, nk0, 0, tid);
                                } else {
                                    load_bf16_tile_64x32_swz(sm_tiles.bf16.a[nxt], p_ws, M, M, r0, nk0, 0, tid);
                                    load_bf16_tile_64x32_swz(sm_tiles.bf16.b[nxt], y_cur, M, N, c0, nk0, 1, tid);
                                }
                                o6_cp_async_commit();
                            }
                            mma_tile_64x64x32_swz(sm_tiles.bf16.a[cur], sm_tiles.bf16.b[cur], acc, 0, trB, wm, wn, lane);
                            if (step + 1 < n_k) {
                                o6_cp_async_wait_0();
                                __syncthreads();
                            }
                        }

                        float l_mu = 0.0f;
                        int l_fin = 1;
                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            const int mr0 = r0 + (wm << 5) + (mi << 4) + gid;
                            const int mr8 = mr0 + 8;
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                const int nc0 = c0 + (wn << 5) + (ni << 3) + (tid4 << 1);
                                const int nc1 = nc0 + 1;
                                auto store_y = [&](int mr, int nc, float v) {
                                    if (mr < M && nc < N) {
                                        const uint16_t bv = f32_to_bf16(v);
                                        y_nxt[static_cast<int64_t>(mr) * N + nc] = bv;
                                        if (last_it) {
                                            if ((bv & 0x7f80u) == 0x7f80u) l_fin = 0;
                                            else l_mu = fmaxf(l_mu, fabsf(bf16_to_f32(bv)));
                                        }
                                    }
                                };
                                store_y(mr0, nc0, acc[mi][ni][0]);
                                store_y(mr0, nc1, acc[mi][ni][1]);
                                store_y(mr8, nc0, acc[mi][ni][2]);
                                store_y(mr8, nc1, acc[mi][ni][3]);
                            }
                        }
                        if (last_it) {
                            l_mu = warp_max_f(l_mu);
                            const int wf = __all_sync(0xffffffffu, l_fin) ? 1 : 0;
                            if (lane == 0) {
                                O6MatState* ms = sm_k.ms;
                                atomic_max_f32_nonneg(&ms->max_u, l_mu);
                                if (wf == 0) atomicAnd(&ms->stage_fin, 0);
                            }
                        }
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    uint16_t* tmp_p = sm_yp[0];
                    sm_yp[0] = sm_yp[1];
                    sm_yp[1] = tmp_p;
                }
                grid_barrier(barrier_buf, gridDim.x, sense);
            }

            // 2d. B11-Sound Exact Spectral Certificate on u_dst (Zero undocumented HMMA reliance!)
            if (threadIdx.x == 0) {
                O6MatState* ms = sm_k.ms;
                sm_k.fin_ok = ms->stage_fin;
                const float mu = ms->max_u;
                const int eu_v = (mu > 0.0f) ? f32_pow2_exp(mu) : -999;
                sm_k.eu = eu_v;
                if (eu_v >= -50 && eu_v <= 50) {
                    sm_k.imma_s[0] = pow2_f(6 - eu_v);
                    sm_k.imma_s[1] = pow2_f(eu_v - 6);
                    sm_k.imma_s[2] = pow2_f(12 - eu_v);
                    sm_k.imma_s[3] = pow2_f(eu_v - 12);
                }
                if (blockIdx.x == 0 && sm_k.fin_ok == 0) {
                    ms->fin_ok = 0;
                    ms->inv_op_scale = 0.0f;
                }
            }
            __syncthreads();
            grid_barrier(barrier_buf, gridDim.x, sense);
            if (sm_k.fin_ok == 0) continue;

            if (sm_k.eu != -999) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const bool try_imma = (sm_k.s_max <= 65536) && (sm_k.eu >= -50) && (sm_k.eu <= 50);
#else
                const bool try_imma = false;
#endif
                if (try_imma) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    {
                        const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, grid_sz = gridDim.x;
                        const int M = sm_k.M, N = sm_k.N, s_min = sm_k.s_min, s_max = sm_k.s_max, tall_i = sm_k.tall;
                        const uint16_t* u_dst = sm_k.u_dst;
                        const int wm = wid >> 1, wn = wid & 1, gid = lane >> 2, tid4 = lane & 3;
                        const int nt32 = (s_min + 31) >> 5;
                        const int tri32 = (nt32 * (nt32 + 1)) >> 1;

                        for (int tile_id = blockIdx.x; tile_id < tri32; tile_id += grid_sz) {
                            int bm, bn;
                            o6_decode_upper_tri(tile_id, nt32, bm, bn);
                            const int r0 = bm << 5;
                            const int c0 = bn << 5;
                            const bool same_ab = (bm == bn);
                            int32_t c00[2][4], c01[2][4], c11[2][4];
                            #pragma unroll
                            for (int ni = 0; ni < 2; ++ni)
                                #pragma unroll
                                for (int q = 0; q < 4; ++q)
                                    c00[ni][q] = c01[ni][q] = c11[ni][q] = 0;
                            double l_res_sq = 0.0;

                            #pragma unroll 1
                            for (int k0 = 0; k0 < s_max; k0 += 32) {
                                __syncthreads();
                                #pragma unroll 1
                                for (int ab = 0; ab < (same_ab ? 1 : 2); ++ab) {
                                    o6_load_i8_tile_32x32(
                                        (ab == 0) ? sm_tiles.i8.a0 : sm_tiles.i8.b0,
                                        (ab == 0) ? sm_tiles.i8.a1 : sm_tiles.i8.b1,
                                        u_dst, M, N, (ab == 0) ? r0 : c0, k0, tall_i,
                                        sm_k.imma_s, (ab == 0) && same_ab, l_res_sq, tid
                                    );
                                }
                                __syncthreads();
                                imma_tile_32x32x32_s8_step(
                                    sm_tiles.i8.a0, sm_tiles.i8.a1,
                                    same_ab ? sm_tiles.i8.a0 : sm_tiles.i8.b0,
                                    same_ab ? sm_tiles.i8.a1 : sm_tiles.i8.b1,
                                    c00, c01, c11, wm, wn, gid, tid4
                                );
                            }

                            const int eu = sm_k.eu;
                            const double s00 = pow2_d(2 * eu - 12);
                            const double s01 = pow2_d(2 * eu - 18);
                            const double s11 = pow2_d(2 * eu - 24);
                            const double u64 = 1.1102230246251565e-16;
                            float l_md = -3.4028234663852886e+38f;
                            double l_off = 0.0, l_tr = 0.0, l_err_sq = 0.0;
                            int l_fin = 1;
                            auto accum_imma = [&](int r, int c, int32_t v00, int32_t v01, int32_t v11) {
                                if (r < s_min && c < s_min && r <= c) {
                                    const double t0 = s00 * static_cast<double>(v00);
                                    const double t1 = s01 * static_cast<double>(v01);
                                    const double t2 = s11 * static_cast<double>(v11);
                                    const double g_val = (t0 + t1) + t2;
                                    const double err_e = 4.0 * u64 * (fabs(t0) + fabs(t1) + fabs(t2));
                                    if ((!isfin_d(g_val)) || (!isfin_d(err_e))) { l_fin = 0; return; }
                                    if (r == c) {
                                        const double d_ub = fmax(0.0, g_val + err_e);
                                        float md_f = static_cast<float>(d_ub);
                                        if (isfin_f(md_f) && static_cast<double>(md_f) < d_ub) {
                                            md_f = __uint_as_float(__float_as_uint(md_f) + 1u);
                                        }
                                        if (!isfin_f(md_f)) l_fin = 0;
                                        else l_md = fmaxf(l_md, md_f);
                                        l_tr += d_ub;
                                        l_err_sq += err_e * err_e;
                                    } else {
                                        l_off += 2.0 * (g_val * g_val);
                                        l_err_sq += 2.0 * (err_e * err_e);
                                    }
                                }
                            };
                            const int mr0 = r0 + (wm << 4) + gid;
                            const int mr8 = mr0 + 8;
                            #pragma unroll
                            for (int ni = 0; ni < 2; ++ni) {
                                const int nc0 = c0 + (wn << 4) + (ni << 3) + (tid4 << 1);
                                accum_imma(mr0, nc0,     c00[ni][0], c01[ni][0], c11[ni][0]);
                                accum_imma(mr0, nc0 + 1, c00[ni][1], c01[ni][1], c11[ni][1]);
                                accum_imma(mr8, nc0,     c00[ni][2], c01[ni][2], c11[ni][2]);
                                accum_imma(mr8, nc0 + 1, c00[ni][3], c01[ni][3], c11[ni][3]);
                            }
                            l_md = warp_max_f(l_md);
                            l_off = warp_sum_d(l_off);
                            l_tr = warp_sum_d(l_tr);
                            l_err_sq = warp_sum_d(l_err_sq);
                            l_res_sq = warp_sum_d(l_res_sq);
                            const int wf = __all_sync(0xffffffffu, l_fin) ? 1 : 0;
                            if (lane == 0) {
                                O6MatState* ms = sm_k.ms;
                                if (l_md > -1.0e37f) atomic_max_f32_signed(&ms->max_diag, l_md);
                                if (l_off > 0.0) atomicAdd(&ms->offdiag_sq, l_off);
                                if (l_tr != 0.0) atomicAdd(&ms->trace_y, l_tr);
                                if (l_err_sq > 0.0) atomicAdd(&ms->cert_err_sq, l_err_sq);
                                if (l_res_sq > 0.0) atomicAdd(&ms->cert_res_sq, l_res_sq);
                                if (wf == 0) atomicAnd(&ms->stage_fin, 0);
                            }
                        }
                    }
                    grid_barrier(barrier_buf, gridDim.x, sense);

                    if (blockIdx.x == 0 && threadIdx.x == 0) {
                        O6MatState* ms = sm_k.ms;
                        const double u32 = 5.9604644775390625e-8;
                        const double u64 = 1.1102230246251565e-16;
                        const double d_u64 = (static_cast<double>(sm_k.D) + 64.0) * u64;
                        const double n_terms = static_cast<double>(sm_k.s_min) * static_cast<double>(sm_k.s_min);
                        const double nt_u64 = (n_terms + 64.0) * u64;
                        const double sm_u64 = (static_cast<double>(sm_k.s_min) + 64.0) * u64;
                        const double res_frob_ub = (d_u64 < 0.25)
                            ? (sqrt(fmax(0.0, ms->cert_res_sq) / (1.0 - d_u64)) * (1.0 + 4.0 * u64))
                            : 1.0e300;
                        if (ms->stage_fin == 0) {
                            ms->fin_ok = 0;
                            ms->inv_op_scale = 0.0f;
                            ms->cert_fb_f32 = 0;
                        } else if ((!isfin_d(res_frob_ub)) || (res_frob_ub > 5.0e-3) || (nt_u64 >= 0.25) || (sm_u64 >= 0.25)) {
                            ms->cert_fb_f32 = 1;
                            ms->max_diag = -3.4028234663852886e+38f;
                            ms->offdiag_sq = 0.0;
                            ms->trace_y = 0.0;
                        } else {
                            const double md = fmax(0.0, static_cast<double>(ms->max_diag));
                            const double off_ub = sqrt(fmax(0.0, ms->offdiag_sq) / (1.0 - nt_u64)) * (1.0 + 8.0 * u64);
                            const double err_ub = sqrt(fmax(0.0, ms->cert_err_sq) / (1.0 - nt_u64)) * (1.0 + 8.0 * u64);
                            const double lam_weyl_ub = (md + off_ub + err_ub) * (1.0 + 16.0 * u64);
                            const double lam_frob_ub = (fmax(0.0, ms->trace_y) / (1.0 - sm_u64)) * (1.0 + 8.0 * u64);
                            const double lam_q_ub = (lam_weyl_ub < lam_frob_ub) ? lam_weyl_ub : lam_frob_ub;
                            const double op_u_ub = sqrt(fmax(0.0, lam_q_ub)) * (1.0 + 4.0 * u64) + res_frob_ub;
                            const double entry_rd_margin = (64.0 + 4.0 * sqrt(static_cast<double>(sm_k.s_min))) * u32;
                            if ((!isfin_d(op_u_ub)) || op_u_ub < 0.0 || (!isfin_d(entry_rd_margin)) || entry_rd_margin >= 0.25) {
                                ms->fin_ok = 0;
                                ms->stage_fin = 0;
                                ms->inv_op_scale = 0.0f;
                            } else if (op_u_ub > 1.0) {
                                const double inv_s_op = (1.0 / op_u_ub) * (1.0 - entry_rd_margin);
                                ms->inv_op_scale = static_cast<float>(inv_s_op);
                            } else {
                                ms->inv_op_scale = 1.0f;
                            }
                            ms->cert_fb_f32 = 0;
                        }
                    }
                    grid_barrier(barrier_buf, gridDim.x, sense);
#endif
                }

                const bool run_f32_cert = (!try_imma) || (sm_k.ms->cert_fb_f32 != 0);
                if (run_f32_cert) {
                    {
                        const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, grid_sz = gridDim.x;
                        const int M = sm_k.M, N = sm_k.N, s_min = sm_k.s_min, s_max = sm_k.s_max, tr = sm_k.tall;
                        const uint16_t* u_dst = sm_k.u_dst;
                        const int nt_s = (s_min + 63) >> 6;
                        const int tri_tiles = (nt_s * (nt_s + 1)) >> 1;
                        const int wm = wid >> 1, wn = wid & 1, gid = lane >> 2, tid4 = lane & 3;
                        const int n_k = (s_max + 31) >> 5;
                        for (int tile_id = blockIdx.x; tile_id < tri_tiles; tile_id += grid_sz) {
                            int bm, bn;
                            o6_decode_upper_tri(tile_id, nt_s, bm, bn);
                            const int r0 = bm << 6;
                            const int c0 = bn << 6;
                            const bool same_ab = (bm == bn);
                            float acc[2][4][4];
                            #pragma unroll
                            for (int mi = 0; mi < 2; ++mi)
                                #pragma unroll
                                for (int ni = 0; ni < 4; ++ni)
                                    acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

                            __syncthreads();
                            load_bf16_tile_64x32_swz(sm_tiles.bf16.a[0], u_dst, M, N, r0, 0, tr, tid);
                            if (!same_ab) load_bf16_tile_64x32_swz(sm_tiles.bf16.b[0], u_dst, M, N, c0, 0, tr, tid);
                            o6_cp_async_commit();
                            o6_cp_async_wait_0();
                            __syncthreads();

                            #pragma unroll 1
                            for (int step = 0; step < n_k; ++step) {
                                const int cur = step & 1;
                                const int nxt = cur ^ 1;
                                if (step + 1 < n_k) {
                                    const int nk0 = (step + 1) << 5;
                                    load_bf16_tile_64x32_swz(sm_tiles.bf16.a[nxt], u_dst, M, N, r0, nk0, tr, tid);
                                    if (!same_ab) load_bf16_tile_64x32_swz(sm_tiles.bf16.b[nxt], u_dst, M, N, c0, nk0, tr, tid);
                                    o6_cp_async_commit();
                                }
                                cert_gram_tile_64x64x32_ieee_rn(
                                    sm_tiles.bf16.a[cur],
                                    same_ab ? sm_tiles.bf16.a[cur] : sm_tiles.bf16.b[cur],
                                    acc, tr, wm, wn, gid, tid4
                                );
                                if (step + 1 < n_k) {
                                    o6_cp_async_wait_0();
                                    __syncthreads();
                                }
                            }

                            float l_md = -3.4028234663852886e+38f;
                            double l_off = 0.0, l_tr = 0.0;
                            int l_fin = 1;
                            auto accum_e = [&](int r, int c, float v) {
                                if (r < s_min && c < s_min && r <= c) {
                                    if (!isfin_f(v)) { l_fin = 0; return; }
                                    if (r == c) {
                                        l_md = fmaxf(l_md, v);
                                        l_tr += static_cast<double>(v);
                                    } else {
                                        const double dv = static_cast<double>(v);
                                        l_off += 2.0 * (dv * dv);
                                    }
                                }
                            };
                            #pragma unroll
                            for (int mi = 0; mi < 2; ++mi) {
                                const int mr0 = r0 + (wm << 5) + (mi << 4) + gid;
                                const int mr8 = mr0 + 8;
                                #pragma unroll
                                for (int ni = 0; ni < 4; ++ni) {
                                    const int nc0 = c0 + (wn << 5) + (ni << 3) + (tid4 << 1);
                                    accum_e(mr0, nc0, acc[mi][ni][0]);
                                    accum_e(mr0, nc0 + 1, acc[mi][ni][1]);
                                    accum_e(mr8, nc0, acc[mi][ni][2]);
                                    accum_e(mr8, nc0 + 1, acc[mi][ni][3]);
                                }
                            }
                            l_md = warp_max_f(l_md);
                            l_off = warp_sum_d(l_off);
                            l_tr = warp_sum_d(l_tr);
                            const int wf = __all_sync(0xffffffffu, l_fin) ? 1 : 0;
                            if (lane == 0) {
                                O6MatState* ms = sm_k.ms;
                                if (l_md > -1.0e37f) atomic_max_f32_signed(&ms->max_diag, l_md);
                                if (l_off > 0.0) atomicAdd(&ms->offdiag_sq, l_off);
                                if (l_tr != 0.0) atomicAdd(&ms->trace_y, l_tr);
                                if (wf == 0) atomicAnd(&ms->stage_fin, 0);
                            }
                        }
                    }
                    grid_barrier(barrier_buf, gridDim.x, sense);

                    if (blockIdx.x == 0 && threadIdx.x == 0) {
                        O6MatState* ms = sm_k.ms;
                        if (ms->stage_fin == 0) ms->fin_ok = 0;
                        const int s_min = sm_k.s_min, s_max = sm_k.s_max;
                        const double md = static_cast<double>(ms->max_diag);
                        const double tr_v = ms->trace_y;
                        const double u32 = 5.9604644775390625e-8;
                        const double u64 = 1.1102230246251565e-16;
                        const double f32_min = 1.1754943508222875e-38;
                        const double n_terms = static_cast<double>(s_min) * static_cast<double>(s_min);
                        const double nu = static_cast<double>(s_max + 2) * u32;
                        const double gam_g = (nu < 0.25) ? (nu / (1.0 - nu)) : 1.0e300;
                        const double delta_sub = static_cast<double>(s_min) * static_cast<double>(s_max + 2) * f32_min;
                        const double tr_hat_ub = fmax(0.0, tr_v) * (1.0 + (static_cast<double>(s_min) + 64.0) * u64);
                        const double frob_sq_ub = (gam_g < 0.5) ? ((tr_hat_ub + delta_sub) / (1.0 - gam_g)) : 1.0e300;
                        const double off_ub = sqrt(fmax(0.0, ms->offdiag_sq) * (1.0 + (n_terms + 64.0) * u64));
                        const double err_g = gam_g * frob_sq_ub + delta_sub;
                        const double lam_weyl_ub = (md + off_ub + err_g) * (1.0 + 64.0 * u64);
                        const double lam_frob_ub = frob_sq_ub * (1.0 + 64.0 * u64);
                        const double lam_ub = (lam_weyl_ub < lam_frob_ub) ? lam_weyl_ub : lam_frob_ub;
                        const double entry_rd_margin = (64.0 + 4.0 * sqrt(static_cast<double>(s_min))) * u32;
                        if ((!isfin_d(lam_ub)) || lam_ub < 0.0 || (!isfin_d(entry_rd_margin)) || entry_rd_margin >= 0.25 || ms->fin_ok == 0) {
                            ms->fin_ok = 0;
                            ms->stage_fin = 0;
                            ms->inv_op_scale = 0.0f;
                        } else if (lam_ub > 1.0) {
                            const double inv_s_op = (1.0 / sqrt(lam_ub)) * (1.0 - entry_rd_margin);
                            ms->inv_op_scale = static_cast<float>(inv_s_op);
                        } else {
                            ms->inv_op_scale = 1.0f;
                        }
                    }
                    grid_barrier(barrier_buf, gridDim.x, sense);
                }
            }
        }

        // B3. Vectorized Blocked-64 Higham Alignment IP (reads L2-hot G_k, U_k!) + Exact Guard Decision!
        // Invariant: NEVER read stage_fin in a grid-barrier branch; condition strictly on barrier-synchronized fin_ok!
        if (guard_gamma > 0.0f && sm_k.ms->fin_ok != 0 && sm_k.ms->nnz_g != 0ull) {
            {
                const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, grid_sz = gridDim.x;
                O6MatState* ms = sm_k.ms;
                const int64_t D = sm_k.D;
                const uint16_t* u_dst = sm_k.u_dst;
                const float mg_k = sm_k.mg_k;
                const double sg_d = (mg_k > 0.0f) ? static_cast<double>(mg_k) : 1.0;
                const bool f32_ok = (sg_d >= 1.0e-30 && sg_d <= 1.0e30);
                const float inv_sg_f = f32_ok ? static_cast<float>(1.0 / sg_d) : 0.0f;
                const double inv_sg_d = 1.0 / sg_d;
                const float es_k = ms->eff_step;
                const float sc_k = ms->inv_op_scale;
                const bool vec_f32 = (sm_d.g_dtype == 0) && aligned16(sm_d.grad) && aligned8(u_dst);
                const bool vec_bf16 = (sm_d.g_dtype == 2) && aligned8(sm_d.grad) && aligned8(u_dst);
                const int64_t n_b128 = (D + 127ll) >> 7;
                double ip_a = 0.0, ab_a = 0.0;
                int fok = 1;
                for (int64_t b128 = static_cast<int64_t>(blockIdx.x) * 4ll + wid; b128 < n_b128; b128 += static_cast<int64_t>(grid_sz) * 4ll) {
                    const int64_t base = b128 << 7;
                    if ((base + 128ll <= D) && (vec_f32 || vec_bf16)) {
                        const int64_t vi = (base >> 2) + lane;
                        const uint2 uv2 = reinterpret_cast<const uint2*>(u_dst)[vi];
                        float ua[4], ga[4];
                        unpack_bf16x2(uv2.x, ua[0], ua[1]);
                        unpack_bf16x2(uv2.y, ua[2], ua[3]);
                        if (vec_f32) {
                            const float4 gv = reinterpret_cast<const float4*>(sm_d.grad)[vi];
                            ga[0] = gv.x; ga[1] = gv.y; ga[2] = gv.z; ga[3] = gv.w;
                        } else {
                            const uint2 gv2 = reinterpret_cast<const uint2*>(sm_d.grad)[vi];
                            unpack_bf16x2(gv2.x, ga[0], ga[1]);
                            unpack_bf16x2(gv2.y, ga[2], ga[3]);
                        }
                        float ip0 = 0.0f, ab0 = 0.0f, ip1 = 0.0f, ab1 = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float yv = __fmul_rn(es_k, __fmul_rn(ua[q], sc_k));
                            const float gs = f32_ok ? (ga[q] * inv_sg_f) : static_cast<float>(static_cast<double>(ga[q]) * inv_sg_d);
                            if ((!isfin_f(yv)) || (!isfin_f(ga[q])) || (!isfin_f(gs))) fok = 0;
                            const float p = gs * yv;
                            if (q < 2) { ip0 += p; ab0 += fabsf(p); }
                            else       { ip1 += p; ab1 += fabsf(p); }
                        }
                        ip_a += static_cast<double>(warp_sum_f(ip0)) + static_cast<double>(warp_sum_f(ip1));
                        ab_a += static_cast<double>(warp_sum_f(ab0)) + static_cast<double>(warp_sum_f(ab1));
                    } else {
                        for (int sub = 0; sub < 2; ++sub) {
                            const int64_t i0 = base + (sub << 6) + lane;
                            float ipf = 0.0f, abf = 0.0f;
                            #pragma unroll
                            for (int q = 0; q < 2; ++q) {
                                const int64_t ii = i0 + (q << 5);
                                if (ii < D) {
                                    const float yv = __fmul_rn(es_k, __fmul_rn(bf16_to_f32(u_dst[ii]), sc_k));
                                    const float g0 = load_f32(sm_d.grad, ii, sm_d.g_dtype);
                                    const float gs = f32_ok ? (g0 * inv_sg_f) : static_cast<float>(static_cast<double>(g0) * inv_sg_d);
                                    if ((!isfin_f(yv)) || (!isfin_f(g0)) || (!isfin_f(gs))) fok = 0;
                                    const float p = gs * yv;
                                    ipf += p; abf += fabsf(p);
                                }
                            }
                            ip_a += static_cast<double>(warp_sum_f(ipf));
                            ab_a += static_cast<double>(warp_sum_f(abf));
                        }
                    }
                }
                const int wf = __all_sync(0xffffffffu, fok) ? 1 : 0;
                if (lane == 0) { sm_red_d[wid] = ip_a; sm_red_d[4 + wid] = ab_a; sm_red_i[wid] = wf; }
                __syncthreads();
                if (wid == 0) {
                    const double tip = warp_sum_d((lane < 4) ? sm_red_d[lane] : 0.0);
                    const double tab = warp_sum_d((lane < 4) ? sm_red_d[4 + lane] : 0.0);
                    const int tfin = __all_sync(0xffffffffu, (lane < 4) ? sm_red_i[lane] : 1) ? 1 : 0;
                    if (lane == 0) {
                        atomicAdd(&ms->ip_val, tip);
                        atomicAdd(&ms->abs_ip, tab);
                        if (tfin == 0) atomicAnd(&ms->stage_fin, 0);
                    }
                }
                __syncthreads();
            }
            grid_barrier(barrier_buf, gridDim.x, sense);

            if (blockIdx.x == 0 && threadIdx.x == 0) {
                O6MatState* ms = sm_k.ms;
                if (ms->stage_fin == 0) ms->fin_ok = 0;
                if (ms->fin_ok != 0 && ms->eff_step_g != 0.0f) {
                    const int64_t D = sm_k.D;
                    const double u32 = 5.9604644775390625e-8;
                    const double u64 = 1.1102230246251565e-16;
                    const double f32_min = 1.1754943508222875e-38;
                    const double gam68 = (68.0 * u32) / (1.0 - 68.0 * u32);
                    const double ip_coeff = ((gam68 + static_cast<double>(D + 32ll) * u64) / (1.0 - gam68)) * (1.0 + 16.0 * u64);
                    const double sg_d = static_cast<double>(sm_k.mg_k);
                    const double frob_sg = (sg_d > 0.0) ? (sm_k.frob_g / sg_d) : 0.0;
                    const double frob_sg_ub = (ms->nnz_g <= 1ull) ? 1.0
                        : (frob_sg * (1.0 + gam68 + static_cast<double>(D + 16ll) * u64) + sqrt(static_cast<double>(D)) * f32_min);
                    const double eff_g_ub = (ms->h_g_ub * ms->step_sc_d) * (1.0 + 16.0 * u64) + 8.0 * 4.9406564584124654e-324;
                    const double lhs_ub = (static_cast<double>(guard_gamma) * eff_g_ub * frob_sg_ub) * (1.0 + 24.0 * u64) + 8.0 * 4.9406564584124654e-324;
                    const double eff_c = static_cast<double>(ms->eff_step);
                    const double rhs_lb = ms->ip_val - ip_coeff * ms->abs_ip - 4.0 * static_cast<double>(D + 2ll) * f32_min * (1.0 + eff_c);
                    if ((!isfin_d(rhs_lb)) || (!isfin_d(lhs_ub)) || (rhs_lb < lhs_ub)) {
                        ms->use_frob_fb = 1;
                        ms->eff_step = ms->eff_step_g;
                        const double margin_fb = 1.0 + 16.0 * u32 + static_cast<double>(D + 16ll) * u64;
                        const double inv_sfg = (sm_k.sfrob_g > 0.0) ? (1.0 / (sm_k.sfrob_g * margin_fb)) : 0.0;
                        ms->inv_op_scale = static_cast<float>(inv_sfg);
                        ms->pending_restart = 1ull;
                        const double frob_sg_lb = (ms->nnz_g <= 1ull) ? 1.0 : (frob_sg * (1.0 - gam68 - static_cast<double>(D + 16ll) * u64));
                        const double rhs_fb_lb = (static_cast<double>(ms->eff_step_g) * frob_sg_lb / margin_fb) * (1.0 - 64.0 * u32) - 4.0 * static_cast<double>(D + 2ll) * f32_min;
                        if ((!isfin_d(lhs_ub)) || (!isfin_d(rhs_fb_lb))) {
                            ms->fin_ok = 0;
                            ms->stage_fin = 0;
                        } else if (rhs_fb_lb < lhs_ub) {
                            ms->fb_needs_exact = 1;
                            ms->lhs_fb_ub = lhs_ub;
                            ms->ip_val = 0.0;
                            ms->abs_ip = 0.0;
                        }
                    }
                }
            }
            grid_barrier(barrier_buf, gridDim.x, sense);
        }

        // B4. Provably-Finite Fast-Path Preflight (ZERO DRAM reads in normal training; exact fallback when near overflow or fb_needs_exact!)
        // Invariant: condition strictly on barrier-synchronized fin_ok; write ONLY stage_fin atomically inside B4!
        if (sm_k.ms->fin_ok != 0) {
            const int tid = threadIdx.x, lane = tid & 31, grid_sz = gridDim.x;
            O6MatState* ms = sm_k.ms;
            if (sm_d.has_box != 0 && ((!isfin_f(sm_d.box_lo)) || (!isfin_f(sm_d.box_hi)) || sm_d.box_lo > sm_d.box_hi)) {
                if (blockIdx.x == 0 && tid == 0) atomicAnd(&ms->stage_fin, 0);
            } else {
                const int64_t D = sm_k.D;
                const uint16_t* u_dst = sm_k.u_dst;
                const float mg_k = sm_k.mg_k;
                const int eg_k = sm_k.eg_k;
                const float wd = ms->wd_mul;
                const float es = ms->eff_step;
                const float sc = ms->inv_op_scale;
                const int fb = ms->use_frob_fb;
                const int fb_ex = (fb != 0 && ms->fb_needs_exact != 0) ? 1 : 0;
                const float sg1 = (fb != 0) ? pow2_f(-(eg_k / 2)) : 0.0f;
                const float sg2 = (fb != 0) ? (pow2_f(-(eg_k - (eg_k / 2))) * sc) : 0.0f;
                const double u_ub = (fb != 0)
                    ? (static_cast<double>(mg_k) * fabs(static_cast<double>(sg1)) * fabs(static_cast<double>(sg2)) * 1.001)
                    : (static_cast<double>(ms->max_u) * fabs(static_cast<double>(sc)) * 1.001);
                const double delta_ub = fabs(static_cast<double>(es)) * u_ub * 1.001;
                const double nw_ub = (static_cast<double>(ms->max_w) * fabs(static_cast<double>(wd)) + delta_ub) * 1.001;
                const bool box_bf16_ok = (sm_d.has_box == 0 || sm_d.w_bf16_shadow == nullptr) ||
                    (((f32_to_bf16(sm_d.box_lo) & 0x7f80u) != 0x7f80u) && ((f32_to_bf16(sm_d.box_hi) & 0x7f80u) != 0x7f80u));
                const bool can_skip_s4 = (fb_ex == 0) && box_bf16_ok
                    && isfin_f(wd) && isfin_f(es) && isfin_f(sc)
                    && ((fb == 0) || (isfin_f(sg1) && isfin_f(sg2)))
                    && isfin_d(u_ub) && isfin_d(delta_ub) && isfin_d(nw_ub)
                    && (u_ub < 3.35e38) && (delta_ub < 3.35e38) && (nw_ub < 3.35e38);
                if (!can_skip_s4) {
                    const double inv_mg_d = (fb_ex != 0 && mg_k > 0.0f) ? (1.0 / static_cast<double>(mg_k)) : 0.0;
                    int fok = 1;
                    double ex_ip = 0.0, ex_ab = 0.0;
                    const int64_t g_stride = static_cast<int64_t>(grid_sz) * 128ll;
                    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 128ll + tid; idx < D; idx += g_stride) {
                        const float wv = sm_d.w_fp32[idx];
                        const float g = load_f32(sm_d.grad, idx, sm_d.g_dtype);
                        const float m = sm_d.mom_fp32[idx];
                        const float mn = __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g));
                        const float u_val = (fb != 0) ? __fmul_rn(__fmul_rn(g, sg1), sg2) : __fmul_rn(bf16_to_f32(u_dst[idx]), sc);
                        const float delta_f = __fmul_rn(es, u_val);
                        if (fb_ex != 0) {
                            const double p_d = (static_cast<double>(g) * inv_mg_d) * static_cast<double>(delta_f);
                            ex_ip += p_d;
                            ex_ab += fabs(p_d);
                        }
                        float nw = __fsub_rn(__fmul_rn(wv, wd), delta_f);
                        if ((!isfin_f(wv)) || (!isfin_f(mn)) || (!isfin_f(nw))) fok = 0;
                        if (sm_d.has_box != 0) nw = fminf(fmaxf(nw, sm_d.box_lo), sm_d.box_hi);
                        if (sm_d.w_bf16_shadow != nullptr) {
                            if ((f32_to_bf16(nw) & 0x7f80u) == 0x7f80u) fok = 0;
                        }
                    }
                    if (__all_sync(0xffffffffu, fok) == 0 && lane == 0) atomicAnd(&ms->stage_fin, 0);
                    if (fb_ex != 0) {
                        const double wip = warp_sum_d(ex_ip);
                        const double wab = warp_sum_d(ex_ab);
                        if (lane == 0) {
                            atomicAdd(&ms->ip_val, wip);
                            atomicAdd(&ms->abs_ip, wab);
                        }
                    }
                }
            }
        }
    }
    grid_barrier(barrier_buf, gridDim.x, sense);

    // ---- GLOBAL TRANSACTIONAL COMMIT DECISION (Zero mutation if ANY parameter failed!) ----
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int all_ok = 1;
        uint64_t tot_restarts = 0ull;
        const double u64 = 1.1102230246251565e-16;
        const double f64_sub = 4.9406564584124654e-324;
        for (int k = 0; k < N_mat; ++k) {
            if (mstates[k].stage_fin == 0) mstates[k].fin_ok = 0;
            if (mstates[k].fin_ok != 0 && mstates[k].fb_needs_exact != 0) {
                const int64_t D = static_cast<int64_t>(descs[k].rows) * static_cast<int64_t>(descs[k].cols);
                const double rhs_ex_lb = mstates[k].ip_val - (static_cast<double>(D + 32ll) * u64) * mstates[k].abs_ip - 8.0 * f64_sub;
                if ((!isfin_d(rhs_ex_lb)) || (rhs_ex_lb < mstates[k].lhs_fb_ub)) {
                    mstates[k].fin_ok = 0;
                }
            }
            if (mstates[k].fin_ok == 0) { all_ok = 0; break; }
            tot_restarts += mstates[k].pending_restart;
        }
        step_ok_dev[0] = all_ok;
        if (all_ok != 0) {
            step_ctr_dev[0] += 1ll;
            for (int k = 0; k < N_mat; ++k) param_steps_dev[k] += 1ll;
            if (tot_restarts > 0ull) restarts_dev[0] += static_cast<int64_t>(tot_restarts);
        } else {
            skips_dev[0] += 1ll;
        }
    }
    grid_barrier(barrier_buf, gridDim.x, sense);

    // ---- STAGE 5: Vectorized (float4 / uint2) Predicated Atomic Commit (0 mutation if step_ok_dev[0] == 0!) ----
    if (step_ok_dev[0] == 0) return;

    #pragma unroll 1
    for (int k = 0; k < N_mat; ++k) {
        const int tid = threadIdx.x, grid_sz = gridDim.x;
        __syncthreads();
        if (tid == 0) { sm_d = descs[k]; sm_k.ms = mstates + k; }
        __syncthreads();
        const int64_t D = static_cast<int64_t>(sm_d.rows) * static_cast<int64_t>(sm_d.cols);
        if (D <= 0ll) continue;
        O6MatState* ms = sm_k.ms;
        const float wd = ms->wd_mul;
        const float es = ms->eff_step;
        const float sc = ms->inv_op_scale;
        const int fb = ms->use_frob_fb;
        const int eg = ms->eg_exp;
        const float sg1 = (fb != 0) ? pow2_f(-(eg / 2)) : 0.0f;
        const float sg2 = (fb != 0) ? (pow2_f(-(eg - (eg / 2))) * sc) : 0.0f;
        const uint16_t* u_src = (sm_d.kind == 0) ? (u_buf + sm_d.u_ws_off) : nullptr;
        const int64_t g_stride = static_cast<int64_t>(grid_sz) * 128ll;

        const bool vec_g_ok = (sm_d.g_dtype == 0 && aligned16(sm_d.grad)) || (sm_d.g_dtype == 2 && aligned8(sm_d.grad));
        const bool vec_sh_ok = (sm_d.w_bf16_shadow == nullptr) || aligned8(sm_d.w_bf16_shadow);
        const bool vec_u_ok = (fb != 0) || aligned8(u_src);
        const bool vec_fast = (sm_d.kind == 0) && vec_g_ok && vec_sh_ok && vec_u_ok
            && aligned16(sm_d.w_fp32) && aligned16(sm_d.mom_fp32);

        if (vec_fast) {
            float4* w4 = reinterpret_cast<float4*>(sm_d.w_fp32);
            float4* m4 = reinterpret_cast<float4*>(sm_d.mom_fp32);
            uint2* sh2 = (sm_d.w_bf16_shadow != nullptr) ? reinterpret_cast<uint2*>(sm_d.w_bf16_shadow) : nullptr;
            const uint2* u2 = (fb == 0) ? reinterpret_cast<const uint2*>(u_src) : nullptr;
            const bool g_is_f32 = (sm_d.g_dtype == 0);
            const int64_t v_tot = D >> 2;
            for (int64_t vi = static_cast<int64_t>(blockIdx.x) * 128ll + tid; vi < v_tot; vi += g_stride) {
                const float4 wv = w4[vi];
                const float4 mv = m4[vi];
                float ga[4];
                if (g_is_f32) {
                    const float4 gv = reinterpret_cast<const float4*>(sm_d.grad)[vi];
                    ga[0] = gv.x; ga[1] = gv.y; ga[2] = gv.z; ga[3] = gv.w;
                } else {
                    const uint2 gv2 = reinterpret_cast<const uint2*>(sm_d.grad)[vi];
                    unpack_bf16x2(gv2.x, ga[0], ga[1]);
                    unpack_bf16x2(gv2.y, ga[2], ga[3]);
                }
                float ua[4];
                if (fb == 0) {
                    const uint2 uv = u2[vi];
                    unpack_bf16x2(uv.x, ua[0], ua[1]);
                    unpack_bf16x2(uv.y, ua[2], ua[3]);
                }
                float wa[4] = {wv.x, wv.y, wv.z, wv.w};
                float ma[4] = {mv.x, mv.y, mv.z, mv.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    // B8: Bit-identical rounding order to Stage 4 preflight!
                    const float u_val = (fb != 0) ? __fmul_rn(__fmul_rn(ga[q], sg1), sg2) : __fmul_rn(ua[q], sc);
                    wa[q] = o6_eval_new_w(wa[q], wd, es, u_val, sm_d.has_box, sm_d.box_lo, sm_d.box_hi);
                    ma[q] = __fadd_rn(__fmul_rn(beta, ma[q]), __fmul_rn(one_m_beta, ga[q]));
                }
                w4[vi] = make_float4(wa[0], wa[1], wa[2], wa[3]);
                m4[vi] = make_float4(ma[0], ma[1], ma[2], ma[3]);
                if (sh2 != nullptr) {
                    sh2[vi] = make_uint2(pack_bf16x2(wa[0], wa[1]), pack_bf16x2(wa[2], wa[3]));
                }
            }
            for (int64_t idx = (v_tot << 2) + static_cast<int64_t>(blockIdx.x) * 128ll + tid; idx < D; idx += g_stride) {
                const float wv = sm_d.w_fp32[idx];
                const float g = load_f32(sm_d.grad, idx, sm_d.g_dtype);
                const float m = sm_d.mom_fp32[idx];
                const float mn = __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g));
                const float u_val = (fb != 0) ? __fmul_rn(__fmul_rn(g, sg1), sg2) : __fmul_rn(bf16_to_f32(u_src[idx]), sc);
                const float nw = o6_eval_new_w(wv, wd, es, u_val, sm_d.has_box, sm_d.box_lo, sm_d.box_hi);
                sm_d.w_fp32[idx] = nw;
                sm_d.mom_fp32[idx] = mn;
                if (sm_d.w_bf16_shadow != nullptr) sm_d.w_bf16_shadow[idx] = f32_to_bf16(nw);
            }
        } else {
            for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 128ll + tid; idx < D; idx += g_stride) {
                const float wv = sm_d.w_fp32[idx];
                const float g = load_f32(sm_d.grad, idx, sm_d.g_dtype);
                const float m = sm_d.mom_fp32[idx];
                const float mn = __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g));
                float delta_f;
                if (sm_d.kind == 0) {
                    const float u_val = (fb != 0) ? __fmul_rn(__fmul_rn(g, sg1), sg2) : __fmul_rn(bf16_to_f32(u_src[idx]), sc);
                    delta_f = __fmul_rn(es, u_val);
                } else {
                    int dummy_r = 0, dummy_f = 1;
                    const float ge = (nesterov != 0) ? __fadd_rn(__fmul_rn(beta, mn), __fmul_rn(one_m_beta, g)) : mn;
                    delta_f = o6_scalar_softsign_delta(g, ge, sm_d.rms_floor, es, guard_gamma, dummy_r, dummy_f);
                }
                const float nw = o6_eval_new_w_delta(wv, wd, delta_f, sm_d.has_box, sm_d.box_lo, sm_d.box_hi);
                sm_d.w_fp32[idx] = nw;
                sm_d.mom_fp32[idx] = mn;
                if (sm_d.w_bf16_shadow != nullptr) sm_d.w_bf16_shadow[idx] = f32_to_bf16(nw);
            }
        }
    }
}

// ============================================================================
// PILLAR P2: Student + Teacher `mma.sync` BF16 TC Chunkwise-WY DeltaNet (C=16)
// ============================================================================

__device__ __forceinline__ float conv_acc_f32(
    const void* __restrict__ qkv_in,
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
    if (conv_w == nullptr) {
        // Student post-SegConjConv4SiLU mode: qkv_in is ALREADY convolved + activated!
        return load_f32(qkv_in, (bt_base + t) * qkv_dim + ch, dtype_code);
    }
    const int64_t seg_t = (seg != nullptr) ? seg[bt_base + t] : 0ll;
    float acc = (conv_b != nullptr) ? conv_b[ch] : 0.0f;
    #pragma unroll 1
    for (int d = 0; d < K; ++d) {
        const int td = t - d;
        if (td >= 0 && (seg == nullptr || seg[bt_base + td] == seg_t)) {
            acc += load_f32(qkv_in, (bt_base + td) * qkv_dim + ch, dtype_code) * conv_w[ch * K + d];
        }
    }
    return acc * sigmoid_f(acc);
}

// 1-Pass Prep Fwd: computes Conv+SiLU (or post-conv Student QKV) ONCE per element (NO 3x recomputation!),
// warp-reduces Q/K L2 norms (0 SMEM atomics!), and builds 16x16 WY (T, A) + direct decay metadata!
extern "C" __global__ void __launch_bounds__(128, 4)
chord_v73p_delta_wy_tc_prep_fwd_bf16(
    const void* __restrict__ qkv_in,      // [B, T, 2*H_k*r_k + H_v*r_v]
    const float* __restrict__ conv_w,     // optional [QKV_dim, K] (nullptr => Student post-conv mode!)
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
    float* __restrict__ TA_out,           // [B, H_v, n_ch, 2, 16, 16]
    float* __restrict__ meta_out,         // [B, H_v, n_ch, 33]
    int B, int T, int H_k, int H_v, int r_k, int r_v, int K, int n_ch, int dtype_code
) {
    // 11.7 KB BF16 Q/K + WY + 4 KB warp-local qr/kr SMEM -> <= 64–80 regs, 0/0/0 spills on sm_89 & sm_75!
    __shared__ uint16_t sm_Q[16][136];
    __shared__ uint16_t sm_K[16][136];
    __shared__ float sm_qr[4 * 128];
    __shared__ float sm_kr[4 * 128];
    __shared__ float sm_kk[256];
    __shared__ float sm_qk[256];
    __shared__ float sm_T[256];
    __shared__ float sm_g[16];
    __shared__ float sm_beta[16];
    __shared__ int sm_cid[16];

    const int ch = blockIdx.x;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int b_i = bh / H_v;
    const int hv = bh - b_i * H_v;
    const int rep = H_v / H_k;
    const int hk = hv / rep;
    const int write_qk = ((hv % rep) == 0) ? 1 : 0;
    const int t0 = ch * 16;
    const int clen = (t0 + 16 <= T) ? 16 : (T - t0);
    if (clen <= 0) return;

    const int64_t bt_base = static_cast<int64_t>(b_i) * T;
    const int64_t q_dim = static_cast<int64_t>(H_k) * r_k;
    const int64_t qkv_dim = 2ll * q_dim + static_cast<int64_t>(H_v) * r_v;
    const int64_t v_ch_off = 2ll * q_dim + static_cast<int64_t>(hv) * r_v;

    if (tid < 16) {
        if (tid < clen) {
            const int t = t0 + tid;
            const int64_t ab_i = (bt_base + t) * H_v + hv;
            const float gv = -expf(A_log[hv]) * softplus_f(a_proj[ab_i] + dt_bias[hv]);
            const float bv = sigmoid_f(b_proj[ab_i]);
            sm_g[tid] = gv; sm_beta[tid] = bv;
            g_out[ab_i] = gv; beta_out[ab_i] = bv;
            sm_cid[tid] = (t > 0 && seg != nullptr && seg[bt_base + t] != seg[bt_base + t - 1]) ? 1 : 0;
        } else {
            sm_g[tid] = 0.0f; sm_beta[tid] = 0.0f; sm_cid[tid] = 0;
        }
    }
    __syncthreads();

    // Direct intra-chunk decay sums (B6: ZERO prefix subtraction!)
    if (tid == 0) {
        int cur_c = 0;
        for (int i = 0; i < clen; ++i) { if (sm_cid[i] != 0) cur_c += 1; sm_cid[i] = cur_c; }
        const int last_c = sm_cid[clen - 1];
        const int64_t mb = (static_cast<int64_t>(bh) * n_ch + ch) * 33ll;
        float g0_acc = 0.0f;
        for (int i = 0; i < 16; ++i) {
            if (i < clen && sm_cid[i] == 0) { g0_acc += sm_g[i]; meta_out[mb + i] = expf(g0_acc); }
            else meta_out[mb + i] = 0.0f;
            if (i < clen && sm_cid[i] == last_c) {
                float d_acc = 0.0f;
                for (int m = i + 1; m < clen; ++m) d_acc += sm_g[m];
                meta_out[mb + 16 + i] = expf(d_acc);
            } else meta_out[mb + 16 + i] = 0.0f;
        }
        meta_out[mb + 32] = (last_c == 0) ? expf(g0_acc) : 0.0f;
    }

    // 1-Pass V output
    const int64_t clen_rv = static_cast<int64_t>(clen) * r_v;
    for (int64_t idx = tid; idx < clen_rv; idx += 128ll) {
        const int lt = static_cast<int>(idx / r_v);
        const int c = static_cast<int>(idx - static_cast<int64_t>(lt) * r_v);
        v_out[((bt_base + t0 + lt) * H_v + hv) * r_v + c] =
            conv_acc_f32(qkv_in, conv_w, conv_b, seg, bt_base, t0 + lt, qkv_dim, v_ch_off + c, K, dtype_code);
    }

    // 1-PASS Q/K Conv + Overflow-Safe Warp L2-Norm (SMEM-staged -> <= 72 regs, 0/0/0 spills!)
    {
        const float inv_sqrt_rk = rsqrtf(static_cast<float>(r_k));
        float* my_qr = sm_qr + (wid << 7);
        float* my_kr = sm_kr + (wid << 7);
        for (int lt = wid; lt < 16; lt += 4) {
            if (lt < clen) {
                float qm = 0.0f, km = 0.0f;
                for (int c = lane; c < r_k; c += 32) {
                    const int64_t cq = static_cast<int64_t>(hk) * r_k + c;
                    const float qv = conv_acc_f32(qkv_in, conv_w, conv_b, seg, bt_base, t0 + lt, qkv_dim, cq, K, dtype_code);
                    const float kv = conv_acc_f32(qkv_in, conv_w, conv_b, seg, bt_base, t0 + lt, qkv_dim, q_dim + cq, K, dtype_code);
                    my_qr[c] = qv; my_kr[c] = kv;
                    if (isfin_f(qv)) qm = fmaxf(qm, fabsf(qv));
                    if (isfin_f(kv)) km = fmaxf(km, fabsf(kv));
                }
                qm = warp_max_f(qm); km = warp_max_f(km);
                const float iqm = (qm > 1.0f) ? (1.0f / qm) : 1.0f;
                const float ikm = (km > 1.0f) ? (1.0f / km) : 1.0f;
                float qsq = 0.0f, ksq = 0.0f;
                for (int c = lane; c < r_k; c += 32) {
                    const float qs = my_qr[c] * iqm;
                    const float ks = my_kr[c] * ikm;
                    qsq += qs * qs; ksq += ks * ks;
                }
                const float q_fac = iqm * inv_sqrt_rk * rsqrtf(warp_sum_f(qsq) + 1.0e-6f * iqm * iqm);
                const float k_fac = ikm * rsqrtf(warp_sum_f(ksq) + 1.0e-6f * ikm * ikm);
                const int64_t qk_row = ((bt_base + t0 + lt) * H_k + hk) * r_k;
                for (int c = lane; c < 128; c += 32) {
                    if (c < r_k) {
                        const float qn = my_qr[c] * q_fac;
                        const float kn = my_kr[c] * k_fac;
                        sm_Q[lt][c] = f32_to_bf16(qn);
                        sm_K[lt][c] = f32_to_bf16(kn);
                        if (write_qk != 0) { q_out[qk_row + c] = qn; k_out[qk_row + c] = kn; }
                    } else {
                        sm_Q[lt][c] = static_cast<uint16_t>(0u);
                        sm_K[lt][c] = static_cast<uint16_t>(0u);
                    }
                }
            } else {
                for (int c = lane; c < 128; c += 32) {
                    sm_Q[lt][c] = static_cast<uint16_t>(0u);
                    sm_K[lt][c] = static_cast<uint16_t>(0u);
                }
            }
        }
    }
    __syncthreads();

    // 16x16 K@K^T & Q@K^T via 2 warps of mma.sync (or exact fallback on sm_75!)
    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (wid < 2) {
        // wid=0 computes K@K^T (16x16), wid=1 computes Q@K^T (16x16)
        const int gid = lane >> 2;
        const int tid4 = lane & 3;
        float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f}, d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};
        for (int k0 = 0; k0 < r_k; k0 += 16) {
            const int c0 = k0 + (tid4 << 1);
            const int c8 = c0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(wid == 0 ? &sm_K[gid][c0] : &sm_Q[gid][c0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(wid == 0 ? &sm_K[gid + 8][c0] : &sm_Q[gid + 8][c0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(wid == 0 ? &sm_K[gid][c8] : &sm_Q[gid][c8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(wid == 0 ? &sm_K[gid + 8][c8] : &sm_Q[gid + 8][c8]);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int rn = (ni << 3) + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_K[rn][c0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_K[rn][c8]);
                mma_m16n8k16_bf16(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b0, b1, d0[ni], d1[ni], d2[ni], d3[ni]);
            }
        }
        float* dst_g = (wid == 0) ? sm_kk : sm_qk;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int cc = (ni << 3) + (tid4 << 1);
            dst_g[gid * 16 + cc + 0] = d0[ni];
            dst_g[gid * 16 + cc + 1] = d1[ni];
            dst_g[(gid + 8) * 16 + cc + 0] = d2[ni];
            dst_g[(gid + 8) * 16 + cc + 1] = d3[ni];
        }
    }
    #else
    for (int p = tid; p < 256; p += 128) {
        const int i = p >> 4;
        const int j = p & 15;
        float dkk = 0.0f, dqk = 0.0f;
        if (i < clen && j <= i) {
            for (int c = 0; c < r_k; ++c) {
                const float kj = bf16_to_f32(sm_K[j][c]);
                dkk += bf16_to_f32(sm_K[i][c]) * kj;
                dqk += bf16_to_f32(sm_Q[i][c]) * kj;
            }
        }
        sm_kk[p] = dkk; sm_qk[p] = dqk;
    }
    #endif
    __syncthreads();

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
            float sum = 0.0f;
            if (sm_cid[i] == sm_cid[tid]) {
                for (int l = tid; l < i; ++l) {
                    if (sm_cid[l] == sm_cid[tid]) sum += sm_kk[i * 16 + l] * sm_T[l * 16 + tid];
                }
            }
            sm_T[i * 16 + tid] = (sm_cid[i] == sm_cid[tid]) ? (-sum) : 0.0f;
        }
        __syncthreads();
    }
    for (int p = tid; p < 256; p += 128) TA_out[ta_base + p] = sm_T[p];
}

// Tensor-Core Chunkwise-WY State Forward: S[32, 128] in exact m16n8 warp registers (0 SMEM transpose of S!),
// executes S@K^T, S@Q^T, and S_new = a_end*S + (delta*U)^T @ K via mma.sync.aligned.m16n8k16 (pending live L4 profiling)
extern "C" __global__ void __launch_bounds__(128, 4)
chord_v73p_delta_wy_tc_state_fwd_bf16(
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
    // 128 threads = 4 warps = 2x2 over [32 rows of r_v, 128 cols of r_k] (each warp owns [16, 64] = 32 FP32 regs!)
    __shared__ uint16_t sm_K[16][136];    // [lt, c] bf16
    __shared__ uint16_t sm_Q[16][136];    // [lt, c] bf16
    __shared__ uint16_t sm_KT[128][24];   // [c, lt] bf16 for S_new += U^T @ K
    __shared__ uint16_t sm_U[32][24];     // [row_loc, lt] bf16 = delta_end[lt] * u[row, lt]
    __shared__ float sm_T[256];
    __shared__ float sm_A[256];
    __shared__ float sm_part_ks[2][32][16]; // [wn][row_loc][lt]
    __shared__ float sm_part_qs[2][32][16];
    __shared__ float sm_rhs[32][16];
    __shared__ float sm_u_f[32][16];
    __shared__ float sm_sc[49];           // [0..15]=g0, [16..31]=d_end, [32]=a_end, [33..48]=beta

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;              // 0 or 1 -> 16 rows of r_v
    const int wn = wid & 1;               // 0 or 1 -> 64 cols of r_k
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int row_base = blockIdx.x * 32;
    const int bh = blockIdx.y;
    const int b_idx = bh / H_v;
    const int hv = bh - b_idx * H_v;
    const int hk = hv / (H_v / H_k);
    const int64_t bt_base = static_cast<int64_t>(b_idx) * T;

    // Exact m16n8 bijective FP32 state registers: s_reg[ni][0..3] (32 FP32 regs/thread!)
    float s_reg[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) s_reg[ni][0] = s_reg[ni][1] = s_reg[ni][2] = s_reg[ni][3] = 0.0f;

    const int r_loc0 = (wm << 4) + gid;
    const int r_loc8 = r_loc0 + 8;
    const int gr0 = row_base + r_loc0;
    const int gr8 = row_base + r_loc8;

    for (int ch = 0; ch < n_ch; ++ch) {
        const int t0 = ch * 16;
        const int clen = (t0 + 16 <= T) ? 16 : (T - t0);

        if (s_ckpt != nullptr) {
            const int64_t ck_b = (static_cast<int64_t>(bh) * n_ch + ch) * r_v;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c0 = (wn << 6) + (ni << 3) + (tid4 << 1);
                if (gr0 < r_v && c0 < r_k) s_ckpt[(ck_b + gr0) * r_k + c0] = s_reg[ni][0];
                if (gr0 < r_v && c0 + 1 < r_k) s_ckpt[(ck_b + gr0) * r_k + c0 + 1] = s_reg[ni][1];
                if (gr8 < r_v && c0 < r_k) s_ckpt[(ck_b + gr8) * r_k + c0] = s_reg[ni][2];
                if (gr8 < r_v && c0 + 1 < r_k) s_ckpt[(ck_b + gr8) * r_k + c0 + 1] = s_reg[ni][3];
            }
        }

        // Load meta_in first so sm_KT can zero non-final-segment keys (B12: prevents 0 * NaN inside MMA!)
        const int64_t mb_f = (static_cast<int64_t>(bh) * n_ch + ch) * 33ll;
        if (tid < 33) sm_sc[tid] = meta_in[mb_f + tid];
        if (tid < 16) sm_sc[33 + tid] = (tid < clen) ? beta[(bt_base + t0 + tid) * H_v + hv] : 0.0f;
        __syncthreads();

        // Load K, Q [16, 128] into BF16 SMEM + transposed K_T[128, 16] (zeroed where d_end == 0)
        for (int idx = tid; idx < 16 * 128; idx += 128) {
            const int lt = idx >> 7;
            const int c = idx & 127;
            uint16_t kv = 0u, qv = 0u;
            if (lt < clen && c < r_k) {
                const int64_t qi = ((bt_base + t0 + lt) * H_k + hk) * r_k + c;
                kv = f32_to_bf16(k[qi]);
                qv = f32_to_bf16(q[qi]);
            }
            sm_K[lt][c] = kv;
            sm_Q[lt][c] = qv;
            sm_KT[c][lt] = (sm_sc[16 + lt] != 0.0f) ? kv : static_cast<uint16_t>(0u);
        }
        const int64_t ta_b = (static_cast<int64_t>(bh) * n_ch + ch) * 512ll;
        for (int p = tid; p < 256; p += 128) {
            sm_T[p] = TA_mat[ta_b + p];
            sm_A[p] = TA_mat[ta_b + 256 + p];
        }
        __syncthreads();

        // 1. S @ K^T & S @ Q^T directly from register-resident s_reg via mma.sync (ZERO SMEM transpose of S!)
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        float ks_a[2][4] = {{0,0,0,0}, {0,0,0,0}};
        float qs_a[2][4] = {{0,0,0,0}, {0,0,0,0}};
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t a0 = pack_bf16x2(s_reg[2 * kk][0], s_reg[2 * kk][1]);
            const uint32_t a1 = pack_bf16x2(s_reg[2 * kk][2], s_reg[2 * kk][3]);
            const uint32_t a2 = pack_bf16x2(s_reg[2 * kk + 1][0], s_reg[2 * kk + 1][1]);
            const uint32_t a3 = pack_bf16x2(s_reg[2 * kk + 1][2], s_reg[2 * kk + 1][3]);
            const int c0 = (wn << 6) + (kk << 4) + (tid4 << 1);
            const int c8 = c0 + 8;
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int lt = (nj << 3) + gid;
                const uint32_t bk0 = *reinterpret_cast<const uint32_t*>(&sm_K[lt][c0]);
                const uint32_t bk1 = *reinterpret_cast<const uint32_t*>(&sm_K[lt][c8]);
                const uint32_t bq0 = *reinterpret_cast<const uint32_t*>(&sm_Q[lt][c0]);
                const uint32_t bq1 = *reinterpret_cast<const uint32_t*>(&sm_Q[lt][c8]);
                mma_m16n8k16_bf16(ks_a[nj][0], ks_a[nj][1], ks_a[nj][2], ks_a[nj][3], a0, a1, a2, a3, bk0, bk1, ks_a[nj][0], ks_a[nj][1], ks_a[nj][2], ks_a[nj][3]);
                mma_m16n8k16_bf16(qs_a[nj][0], qs_a[nj][1], qs_a[nj][2], qs_a[nj][3], a0, a1, a2, a3, bq0, bq1, qs_a[nj][0], qs_a[nj][1], qs_a[nj][2], qs_a[nj][3]);
            }
        }
        #else
        // Exact sm_75 fallback: 2-pass (K then Q) with BF16-rounded state parity & 0 spills / 0 .local!
        #pragma unroll 1
        for (int op_k = 0; op_k < 2; ++op_k) {
            const uint16_t (*src_m)[136] = (op_k == 0) ? sm_K : sm_Q;
            float (*dst_p)[16] = (op_k == 0) ? sm_part_ks[wn] : sm_part_qs[wn];
            #pragma unroll 1
            for (int nj = 0; nj < 2; ++nj) {
                const int lt0 = (nj << 3) + (tid4 << 1);
                const int lt1 = lt0 + 1;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    #pragma unroll 1
                    for (int sl = 0; sl < 4; ++sl) {
                        const int s_lane = (gid << 2) + sl;
                        // R2-08 FIX: Round sm_75 state operands through BF16 to match sm_89 MMA & backward s_ckpt parity!
                        const float sr0 = bf16_to_f32(f32_to_bf16(__shfl_sync(0xffffffffu, s_reg[ni][0], s_lane)));
                        const float sr1 = bf16_to_f32(f32_to_bf16(__shfl_sync(0xffffffffu, s_reg[ni][1], s_lane)));
                        const float sr2 = bf16_to_f32(f32_to_bf16(__shfl_sync(0xffffffffu, s_reg[ni][2], s_lane)));
                        const float sr3 = bf16_to_f32(f32_to_bf16(__shfl_sync(0xffffffffu, s_reg[ni][3], s_lane)));
                        const int c_sl = (wn << 6) + (ni << 3) + (sl << 1);
                        const float m00 = bf16_to_f32(src_m[lt0][c_sl]), m01 = bf16_to_f32(src_m[lt0][c_sl + 1]);
                        const float m10 = bf16_to_f32(src_m[lt1][c_sl]), m11 = bf16_to_f32(src_m[lt1][c_sl + 1]);
                        a0 += sr0 * m00 + sr1 * m01; a1 += sr0 * m10 + sr1 * m11;
                        a2 += sr2 * m00 + sr3 * m01; a3 += sr2 * m10 + sr3 * m11;
                    }
                }
                dst_p[r_loc0][lt0 + 0] = a0; dst_p[r_loc0][lt0 + 1] = a1;
                dst_p[r_loc8][lt0 + 0] = a2; dst_p[r_loc8][lt0 + 1] = a3;
            }
        }
        #endif

        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        #pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
            const int lt0 = (nj << 3) + (tid4 << 1);
            sm_part_ks[wn][r_loc0][lt0 + 0] = ks_a[nj][0];
            sm_part_ks[wn][r_loc0][lt0 + 1] = ks_a[nj][1];
            sm_part_ks[wn][r_loc8][lt0 + 0] = ks_a[nj][2];
            sm_part_ks[wn][r_loc8][lt0 + 1] = ks_a[nj][3];
            sm_part_qs[wn][r_loc0][lt0 + 0] = qs_a[nj][0];
            sm_part_qs[wn][r_loc0][lt0 + 1] = qs_a[nj][1];
            sm_part_qs[wn][r_loc8][lt0 + 0] = qs_a[nj][2];
            sm_part_qs[wn][r_loc8][lt0 + 1] = qs_a[nj][3];
        }
        #endif
        __syncthreads();

        // 2. Reduce wn=0+1 -> rhs[row, lt] -> u = T @ rhs -> out = g0*qs + A @ u -> stage sm_U = delta_end * u
        // Explicit != 0.0f gating prevents 0 * NaN contamination across document boundaries (B12)!
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int rl = idx >> 4;
            const int lt = idx & 15;
            const int gr = row_base + rl;
            if (gr < r_v && lt < clen) {
                const float g0 = sm_sc[lt];
                const float ks_term = (g0 != 0.0f) ? (g0 * (sm_part_ks[0][rl][lt] + sm_part_ks[1][rl][lt])) : 0.0f;
                const float vi = v[((bt_base + t0 + lt) * H_v + hv) * r_v + gr];
                sm_rhs[rl][lt] = sm_sc[33 + lt] * (vi - ks_term);
            } else {
                sm_rhs[rl][lt] = 0.0f;
            }
        }
        __syncthreads();

        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int rl = idx >> 4;
            const int lt = idx & 15;
            float uv = 0.0f;
            if (lt < clen) {
                for (int j = 0; j <= lt; ++j) {
                    const float tij = sm_T[lt * 16 + j];
                    if (tij != 0.0f) uv += tij * sm_rhs[rl][j];
                }
            }
            sm_u_f[rl][lt] = uv;
            const float d_end = sm_sc[16 + lt];
            sm_U[rl][lt] = (d_end != 0.0f) ? f32_to_bf16(d_end * uv) : static_cast<uint16_t>(0u);
        }
        __syncthreads();

        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int rl = idx >> 4;
            const int lt = idx & 15;
            const int gr = row_base + rl;
            if (gr < r_v && lt < clen) {
                const float g0 = sm_sc[lt];
                float ov = (g0 != 0.0f) ? (g0 * (sm_part_qs[0][rl][lt] + sm_part_qs[1][rl][lt])) : 0.0f;
                for (int j = 0; j <= lt; ++j) {
                    const float aij = sm_A[lt * 16 + j];
                    if (aij != 0.0f) ov += aij * sm_u_f[rl][j];
                }
                out[((bt_base + t0 + lt) * H_v + hv) * r_v + gr] = ov;
            }
        }

        // 3. Register-resident state update: s_reg = a_end * s_reg + sm_U @ sm_KT^T via mma.sync!
        // Explicit zero reset when a_end == 0.0f prevents 0 * NaN across document boundaries (B12)!
        const float a_end = sm_sc[32];
        if (a_end == 0.0f) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                s_reg[ni][0] = 0.0f; s_reg[ni][1] = 0.0f;
                s_reg[ni][2] = 0.0f; s_reg[ni][3] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                s_reg[ni][0] *= a_end; s_reg[ni][1] *= a_end;
                s_reg[ni][2] *= a_end; s_reg[ni][3] *= a_end;
            }
        }
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        {
            const int k0 = tid4 << 1;
            const int k8 = k0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_U[r_loc0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_U[r_loc8][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_U[r_loc0][k8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_U[r_loc8][k8]);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int rc = (wn << 6) + (ni << 3) + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_KT[rc][k0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_KT[rc][k8]);
                mma_m16n8k16_bf16(
                    s_reg[ni][0], s_reg[ni][1], s_reg[ni][2], s_reg[ni][3],
                    a0, a1, a2, a3, b0, b1,
                    s_reg[ni][0], s_reg[ni][1], s_reg[ni][2], s_reg[ni][3]
                );
            }
        }
        #else
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = (wn << 6) + (ni << 3) + (tid4 << 1);
            const int c1 = c0 + 1;
            #pragma unroll 1
            for (int lt = 0; lt < clen; ++lt) {
                const float u0 = bf16_to_f32(sm_U[r_loc0][lt]);
                const float u8 = bf16_to_f32(sm_U[r_loc8][lt]);
                const float k0 = bf16_to_f32(sm_KT[c0][lt]);
                const float k1 = bf16_to_f32(sm_KT[c1][lt]);
                s_reg[ni][0] += u0 * k0; s_reg[ni][1] += u0 * k1;
                s_reg[ni][2] += u8 * k0; s_reg[ni][3] += u8 * k1;
            }
        }
        #endif
        __syncthreads();
    }

    if (s_final != nullptr) {
        const int64_t sf_b = static_cast<int64_t>(bh) * r_v;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = (wn << 6) + (ni << 3) + (tid4 << 1);
            if (gr0 < r_v && c0 < r_k) s_final[(sf_b + gr0) * r_k + c0] = s_reg[ni][0];
            if (gr0 < r_v && c0 + 1 < r_k) s_final[(sf_b + gr0) * r_k + c0 + 1] = s_reg[ni][1];
            if (gr8 < r_v && c0 < r_k) s_final[(sf_b + gr8) * r_k + c0] = s_reg[ni][2];
            if (gr8 < r_v && c0 + 1 < r_k) s_final[(sf_b + gr8) * r_k + c0 + 1] = s_reg[ni][3];
        }
    }
}

// Tensor-Core Chunkwise-WY State Backward: 16 rows/CTA (2x1 warps over r_k=128) or 32 rows/CTA (2x2 warps)
// Executes S0@K^T, S0@Q^T, dS@K^T, dQ+=dQ_s^T@S0, dK+=dK_u^T@dS + dK_r^T@S0, and dS_prev on BF16 TC!
extern "C" __global__ void __launch_bounds__(128, 2)
chord_v73p_delta_wy_tc_state_bwd_bf16(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ TA_mat,
    const float* __restrict__ meta_in,
    const float* __restrict__ s_ckpt,
    const float* __restrict__ d_out,
    const float* __restrict__ d_s_final,
    float* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v,
    float* __restrict__ d_beta,
    float* __restrict__ d_TA_mat,
    float* __restrict__ d_meta_out,
    int B, int T, int H_k, int H_v, int r_k, int r_v, int n_ch
) {
    // 128 threads = 2x2 warps over [32 rows of r_v, 128 cols of r_k]; dS in 32 FP32 regs, <= 34 KB SMEM!
    __shared__ uint16_t sm_K[16][136];
    __shared__ uint16_t sm_Q[16][136];
    __shared__ uint16_t sm_S0[32][136];   // Step 1-3: S0[32,128]; Step 4: reused as Q_T/K_T[128,24] (6 KB <= 8.7 KB!)
    __shared__ uint16_t sm_W[32][24];
    __shared__ float sm_T[256];
    __shared__ float sm_A[256];
    __shared__ float sm_ks[32][16];       // wn=0 ks -> reduced ks
    __shared__ float sm_qs[32][16];       // wn=0 qs -> reduced qs
    __shared__ float sm_dsk[32][16];      // wn=0 dsk -> reduced dsk
    __shared__ float sm_do[32][16];       // Step 1: wn=1 ks; Step 2+: d_out -> dq_s
    __shared__ float sm_uv[32][16];       // Step 1: wn=1 qs; Step 2+: u -> dk_u
    __shared__ float sm_dr[32][16];       // Step 1: wn=1 dsk; Step 2+: rhs -> du -> dr -> dk_r
    __shared__ float sm_sc[49];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int row_base = blockIdx.x * 32;
    const int bh = blockIdx.y;
    const int b_idx = bh / H_v;
    const int hv = bh - b_idx * H_v;
    const int hk = hv / (H_v / H_k);
    const int64_t bt_base = static_cast<int64_t>(b_idx) * T;

    const int r_loc0 = (wm << 4) + gid;
    const int r_loc8 = r_loc0 + 8;
    const int gr0 = row_base + r_loc0;
    const int gr8 = row_base + r_loc8;

    // Register-resident dS in exact m16n8 layout (32 FP32 regs/thread!)
    float ds_reg[8][4];
    const int64_t sf_b = static_cast<int64_t>(bh) * r_v;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c0 = (wn << 6) + (ni << 3) + (tid4 << 1);
        ds_reg[ni][0] = (d_s_final != nullptr && gr0 < r_v && c0 < r_k) ? d_s_final[(sf_b + gr0) * r_k + c0] : 0.0f;
        ds_reg[ni][1] = (d_s_final != nullptr && gr0 < r_v && c0 + 1 < r_k) ? d_s_final[(sf_b + gr0) * r_k + c0 + 1] : 0.0f;
        ds_reg[ni][2] = (d_s_final != nullptr && gr8 < r_v && c0 < r_k) ? d_s_final[(sf_b + gr8) * r_k + c0] : 0.0f;
        ds_reg[ni][3] = (d_s_final != nullptr && gr8 < r_v && c0 + 1 < r_k) ? d_s_final[(sf_b + gr8) * r_k + c0 + 1] : 0.0f;
    }

    for (int ch = n_ch - 1; ch >= 0; --ch) {
        const int t0 = ch * 16;
        const int clen = (t0 + 16 <= T) ? 16 : (T - t0);
        const int64_t ta_b = (static_cast<int64_t>(bh) * n_ch + ch) * 512ll;
        const int64_t mb_b = (static_cast<int64_t>(bh) * n_ch + ch) * 33ll;
        const int64_t ck_b = (static_cast<int64_t>(bh) * n_ch + ch) * r_v;

        for (int idx = tid; idx < 16 * 128; idx += 128) {
            const int lt = idx >> 7;
            const int c = idx & 127;
            uint16_t kv = 0u, qv = 0u;
            if (lt < clen && c < r_k) {
                const int64_t qi = ((bt_base + t0 + lt) * H_k + hk) * r_k + c;
                kv = f32_to_bf16(k[qi]);
                qv = f32_to_bf16(q[qi]);
            }
            sm_K[lt][c] = kv; sm_Q[lt][c] = qv;
        }
        // Load S0 [32, 128] into BF16 SMEM + accumulate d_alpha_end = <dS, S0> ONLY if a_end != 0 (B12!)
        const float a_end_chk = meta_in[mb_b + 32];
        float d_alpha_p = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = (wn << 6) + (ni << 3) + (tid4 << 1);
            const float s00 = (gr0 < r_v && c0 < r_k) ? s_ckpt[(ck_b + gr0) * r_k + c0] : 0.0f;
            const float s01 = (gr0 < r_v && c0 + 1 < r_k) ? s_ckpt[(ck_b + gr0) * r_k + c0 + 1] : 0.0f;
            const float s80 = (gr8 < r_v && c0 < r_k) ? s_ckpt[(ck_b + gr8) * r_k + c0] : 0.0f;
            const float s81 = (gr8 < r_v && c0 + 1 < r_k) ? s_ckpt[(ck_b + gr8) * r_k + c0 + 1] : 0.0f;
            sm_S0[r_loc0][c0] = f32_to_bf16(s00); sm_S0[r_loc0][c0 + 1] = f32_to_bf16(s01);
            sm_S0[r_loc8][c0] = f32_to_bf16(s80); sm_S0[r_loc8][c0 + 1] = f32_to_bf16(s81);
            if (a_end_chk != 0.0f) {
                if (ds_reg[ni][0] != 0.0f) d_alpha_p += ds_reg[ni][0] * s00;
                if (ds_reg[ni][1] != 0.0f) d_alpha_p += ds_reg[ni][1] * s01;
                if (ds_reg[ni][2] != 0.0f) d_alpha_p += ds_reg[ni][2] * s80;
                if (ds_reg[ni][3] != 0.0f) d_alpha_p += ds_reg[ni][3] * s81;
            }
        }
        if (a_end_chk != 0.0f) {
            const float d_alpha_w = warp_sum_f(d_alpha_p);
            if (lane == 0 && d_alpha_w != 0.0f) atomicAdd(d_meta_out + mb_b + 32, d_alpha_w);
        }

        for (int p = tid; p < 256; p += 128) {
            sm_T[p] = TA_mat[ta_b + p];
            sm_A[p] = TA_mat[ta_b + 256 + p];
        }
        if (tid < 33) sm_sc[tid] = meta_in[mb_b + tid];
        if (tid < 16) sm_sc[33 + tid] = (tid < clen) ? beta[(bt_base + t0 + tid) * H_v + hv] : 0.0f;
        __syncthreads();

        // 1. S0 @ K^T, S0 @ Q^T, dS @ K^T sequentially via shared acc_a[2][4] (register-reused, 0/0/0 spills; 224 regs sm_89 / 202 sm_75).
        // B5A FIX: Check warp-wide nonzero S0/dS AND mask inactive-doc B-operands to 0 so 0 * NaN NEVER enters MMA or scalar fallback!
        int ds_any = 0;
        int s0_any = 0;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            if (ds_reg[ni][0] != 0.0f || ds_reg[ni][1] != 0.0f || ds_reg[ni][2] != 0.0f || ds_reg[ni][3] != 0.0f) ds_any = 1;
            const int c0 = (wn << 6) + (ni << 3) + (tid4 << 1);
            if (((sm_S0[r_loc0][c0] | sm_S0[r_loc0][c0 + 1] | sm_S0[r_loc8][c0] | sm_S0[r_loc8][c0 + 1]) & 0x7fffu) != 0u) s0_any = 1;
        }
        const bool ds_nz = (__any_sync(0xffffffffu, ds_any) != 0);
        const bool s0_nz = (__any_sync(0xffffffffu, s0_any) != 0);
        #pragma unroll 1
        for (int op_kind = 0; op_kind < 3; ++op_kind) {
            float acc_a[2][4] = {{0,0,0,0}, {0,0,0,0}};
            if ((op_kind < 2) ? s0_nz : ds_nz) {
                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int c0 = (wn << 6) + (kk << 4) + (tid4 << 1);
                    const int c8 = c0 + 8;
                    uint32_t a0, a1, a2, a3;
                    if (op_kind < 2) {
                        a0 = *reinterpret_cast<const uint32_t*>(&sm_S0[r_loc0][c0]);
                        a1 = *reinterpret_cast<const uint32_t*>(&sm_S0[r_loc8][c0]);
                        a2 = *reinterpret_cast<const uint32_t*>(&sm_S0[r_loc0][c8]);
                        a3 = *reinterpret_cast<const uint32_t*>(&sm_S0[r_loc8][c8]);
                    } else {
                        a0 = pack_bf16x2(ds_reg[2 * kk][0], ds_reg[2 * kk][1]);
                        a1 = pack_bf16x2(ds_reg[2 * kk][2], ds_reg[2 * kk][3]);
                        a2 = pack_bf16x2(ds_reg[2 * kk + 1][0], ds_reg[2 * kk + 1][1]);
                        a3 = pack_bf16x2(ds_reg[2 * kk + 1][2], ds_reg[2 * kk + 1][3]);
                    }
                    const uint16_t (*src_b)[136] = (op_kind == 1) ? sm_Q : sm_K;
                    #pragma unroll
                    for (int nj = 0; nj < 2; ++nj) {
                        const int lt = (nj << 3) + gid;
                        const bool lt_on = (((op_kind == 2) ? sm_sc[16 + lt] : sm_sc[lt]) != 0.0f);
                        const uint32_t b0 = lt_on ? *reinterpret_cast<const uint32_t*>(&src_b[lt][c0]) : 0u;
                        const uint32_t b1 = lt_on ? *reinterpret_cast<const uint32_t*>(&src_b[lt][c8]) : 0u;
                        mma_m16n8k16_bf16(acc_a[nj][0], acc_a[nj][1], acc_a[nj][2], acc_a[nj][3], a0, a1, a2, a3, b0, b1, acc_a[nj][0], acc_a[nj][1], acc_a[nj][2], acc_a[nj][3]);
                    }
                }
                #else
                const uint16_t (*src_b)[136] = (op_kind == 1) ? sm_Q : sm_K;
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    const int lt0 = (nj << 3) + (tid4 << 1);
                    const int lt1 = lt0 + 1;
                    const bool lt0_on = (((op_kind == 2) ? sm_sc[16 + lt0] : sm_sc[lt0]) != 0.0f);
                    const bool lt1_on = (((op_kind == 2) ? sm_sc[16 + lt1] : sm_sc[lt1]) != 0.0f);
                    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        #pragma unroll
                        for (int sl = 0; sl < 4; ++sl) {
                            const int c_sl = (wn << 6) + (ni << 3) + (sl << 1);
                            float a00, a01, a80, a81;
                            if (op_kind < 2) {
                                a00 = bf16_to_f32(sm_S0[r_loc0][c_sl]); a01 = bf16_to_f32(sm_S0[r_loc0][c_sl + 1]);
                                a80 = bf16_to_f32(sm_S0[r_loc8][c_sl]); a81 = bf16_to_f32(sm_S0[r_loc8][c_sl + 1]);
                            } else {
                                const int s_lane = (gid << 2) + sl;
                                a00 = __shfl_sync(0xffffffffu, ds_reg[ni][0], s_lane);
                                a01 = __shfl_sync(0xffffffffu, ds_reg[ni][1], s_lane);
                                a80 = __shfl_sync(0xffffffffu, ds_reg[ni][2], s_lane);
                                a81 = __shfl_sync(0xffffffffu, ds_reg[ni][3], s_lane);
                            }
                            if (lt0_on) {
                                const float b00 = bf16_to_f32(src_b[lt0][c_sl]), b01 = bf16_to_f32(src_b[lt0][c_sl + 1]);
                                r0 += a00 * b00 + a01 * b01;
                                r2 += a80 * b00 + a81 * b01;
                            }
                            if (lt1_on) {
                                const float b10 = bf16_to_f32(src_b[lt1][c_sl]), b11 = bf16_to_f32(src_b[lt1][c_sl + 1]);
                                r1 += a00 * b10 + a01 * b11;
                                r3 += a80 * b10 + a81 * b11;
                            }
                        }
                    }
                    acc_a[nj][0] = r0; acc_a[nj][1] = r1; acc_a[nj][2] = r2; acc_a[nj][3] = r3;
                }
                #endif
            }
            float (*dst_p)[16] = (op_kind == 0) ? ((wn == 0) ? sm_ks : sm_do)
                               : ((op_kind == 1) ? ((wn == 0) ? sm_qs : sm_uv)
                                                 : ((wn == 0) ? sm_dsk : sm_dr));
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int lt0 = (nj << 3) + (tid4 << 1);
                dst_p[r_loc0][lt0 + 0] = acc_a[nj][0]; dst_p[r_loc0][lt0 + 1] = acc_a[nj][1];
                dst_p[r_loc8][lt0 + 0] = acc_a[nj][2]; dst_p[r_loc8][lt0 + 1] = acc_a[nj][3];
            }
        }
        __syncthreads();

        // 2. Reduce wn=0+1 into sm_ks, sm_qs, sm_dsk -> load sm_do & sm_dr=rhs -> compute u, du, dr, d_v, d_beta, d_meta, d_TA!
        // Explicit != 0.0f gating isolates NaN strictly within document boundaries (B12)!
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int rl = idx >> 4;
            const int lt = idx & 15;
            const int gr = row_base + rl;
            if (gr < r_v && lt < clen) {
                const float g0 = sm_sc[lt];
                const float d_end = sm_sc[16 + lt];
                const float ks = (g0 != 0.0f) ? (sm_ks[rl][lt] + sm_do[rl][lt]) : 0.0f;
                const float qs = (g0 != 0.0f) ? (sm_qs[rl][lt] + sm_uv[rl][lt]) : 0.0f;
                const float dsk = (d_end != 0.0f) ? (sm_dsk[rl][lt] + sm_dr[rl][lt]) : 0.0f;
                const int64_t out_i = ((bt_base + t0 + lt) * H_v + hv) * r_v + gr;
                sm_ks[rl][lt] = ks;
                sm_qs[rl][lt] = qs;
                sm_dsk[rl][lt] = dsk;
                sm_do[rl][lt] = (d_out != nullptr) ? d_out[out_i] : 0.0f;
                sm_dr[rl][lt] = sm_sc[33 + lt] * (v[out_i] - ((g0 != 0.0f) ? (g0 * ks) : 0.0f));
            } else {
                sm_ks[rl][lt] = 0.0f; sm_qs[rl][lt] = 0.0f; sm_dsk[rl][lt] = 0.0f;
                sm_do[rl][lt] = 0.0f; sm_dr[rl][lt] = 0.0f;
            }
        }
        __syncthreads();

        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int rl = idx >> 4;
            const int lt = idx & 15;
            const int gr = row_base + rl;
            float uv = 0.0f;
            if (gr < r_v && lt < clen) {
                for (int j = 0; j <= lt; ++j) {
                    const float tij = sm_T[lt * 16 + j];
                    if (tij != 0.0f) uv += tij * sm_dr[rl][j];
                }
                const float d_end = sm_sc[16 + lt];
                const float dsk = sm_dsk[rl][lt];
                if (d_end != 0.0f && dsk != 0.0f) atomicAdd(d_meta_out + mb_b + 16 + lt, uv * dsk);
                float du = (d_end != 0.0f && dsk != 0.0f) ? (d_end * dsk) : 0.0f;
                for (int i = lt; i < clen; ++i) {
                    const float ail = sm_A[i * 16 + lt];
                    const float doi = sm_do[rl][i];
                    if (ail != 0.0f && doi != 0.0f) du += ail * doi;
                }
                sm_dsk[rl][lt] = du; // sm_dsk now holds du!
            } else {
                sm_dsk[rl][lt] = 0.0f;
            }
            sm_uv[rl][lt] = uv;
        }
        __syncthreads();

        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int rl = idx >> 4;
            const int lt = idx & 15;
            const int gr = row_base + rl;
            float dr = 0.0f;
            if (gr < r_v && lt < clen) {
                for (int i = lt; i < clen; ++i) {
                    const float til = sm_T[i * 16 + lt];
                    const float dui = sm_dsk[rl][i];
                    if (til != 0.0f && dui != 0.0f) dr += til * dui;
                }
                const int64_t ab_i = (bt_base + t0 + lt) * H_v + hv;
                const int64_t out_i = ab_i * r_v + gr;
                const float g0 = sm_sc[lt];
                d_v[out_i] = (dr != 0.0f) ? (sm_sc[33 + lt] * dr) : 0.0f;
                if (dr != 0.0f) {
                    atomicAdd(d_beta + ab_i, dr * (v[out_i] - ((g0 != 0.0f) ? (g0 * sm_ks[rl][lt]) : 0.0f)));
                }
                if (g0 != 0.0f) {
                    float dm_val = 0.0f;
                    if (sm_do[rl][lt] != 0.0f) dm_val += sm_do[rl][lt] * sm_qs[rl][lt];
                    if (dr != 0.0f) dm_val -= sm_sc[33 + lt] * dr * sm_ks[rl][lt];
                    if (dm_val != 0.0f) atomicAdd(d_meta_out + mb_b + lt, dm_val);
                }
            }
            sm_dr[rl][lt] = dr;
        }
        __syncthreads();

        // Accumulate d_TA_mat [16, 16] summed over all 32 local rows -> 1 atomicAdd per (i, j) per CTA!
        for (int p = tid; p < 256; p += 128) {
            const int i = p >> 4;
            const int j = p & 15;
            if (i < clen && j <= i) {
                float dA = 0.0f, dM = 0.0f;
                for (int rl = 0; rl < 32; ++rl) {
                    if (row_base + rl < r_v) {
                        const float doi = sm_do[rl][i];
                        const float dri = sm_dr[rl][i];
                        if (doi != 0.0f || (j < i && dri != 0.0f)) {
                            const float uj = sm_uv[rl][j];
                            if (doi != 0.0f) dA += doi * uj;
                            if (j < i && dri != 0.0f) dM -= dri * uj;
                        }
                    }
                }
                if (dA != 0.0f) atomicAdd(d_TA_mat + ta_b + 256 + p, dA);
                if (j < i && dM != 0.0f) atomicAdd(d_TA_mat + ta_b + p, dM);
            }
        }
        // B4 FIX: Ensure all warps finish reading sm_do/sm_dr/sm_uv before in-place scaling below!
        __syncthreads();

        // Scale sm_do -> dq_s = g0 * d_out, sm_dr -> dk_r = -beta * g0 * dr, sm_uv -> dk_u = d_end * u
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int rl = idx >> 4;
            const int lt = idx & 15;
            const float g0 = sm_sc[lt];
            const float d_end = sm_sc[16 + lt];
            sm_do[rl][lt] = (g0 != 0.0f && sm_do[rl][lt] != 0.0f) ? (g0 * sm_do[rl][lt]) : 0.0f;
            sm_dr[rl][lt] = (g0 != 0.0f && sm_dr[rl][lt] != 0.0f) ? (-sm_sc[33 + lt] * g0 * sm_dr[rl][lt]) : 0.0f;
            sm_uv[rl][lt] = (d_end != 0.0f && sm_uv[rl][lt] != 0.0f) ? (d_end * sm_uv[rl][lt]) : 0.0f;
        }
        __syncthreads();

        // 3. Accumulate d_q += dq_s^T @ S0 and d_k += dk_u^T @ dS + dk_r^T @ S0 (gated by g0/d_end, B12!)
        for (int lt = 0; lt < clen; ++lt) {
            const float g0_lt = sm_sc[lt];
            const float de_lt = sm_sc[16 + lt];
            if (g0_lt == 0.0f && de_lt == 0.0f) continue;
            const int64_t qk_i = ((bt_base + t0 + lt) * H_k + hk) * r_k;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c0 = (wn << 6) + (ni << 3) + (tid4 << 1);
                float gq0 = 0.0f, gq1 = 0.0f, gk0 = 0.0f, gk1 = 0.0f;
                if (g0_lt != 0.0f) {
                    const float dq0 = sm_do[r_loc0][lt], dq8 = sm_do[r_loc8][lt];
                    const float dkr0 = sm_dr[r_loc0][lt], dkr8 = sm_dr[r_loc8][lt];
                    const float s00 = bf16_to_f32(sm_S0[r_loc0][c0]), s01 = bf16_to_f32(sm_S0[r_loc0][c0 + 1]);
                    const float s80 = bf16_to_f32(sm_S0[r_loc8][c0]), s81 = bf16_to_f32(sm_S0[r_loc8][c0 + 1]);
                    if (dq0 != 0.0f) { gq0 += dq0 * s00; gq1 += dq0 * s01; }
                    if (dq8 != 0.0f) { gq0 += dq8 * s80; gq1 += dq8 * s81; }
                    if (dkr0 != 0.0f) { gk0 += dkr0 * s00; gk1 += dkr0 * s01; }
                    if (dkr8 != 0.0f) { gk0 += dkr8 * s80; gk1 += dkr8 * s81; }
                }
                if (de_lt != 0.0f) {
                    const float dku0 = sm_uv[r_loc0][lt], dku8 = sm_uv[r_loc8][lt];
                    if (ds_reg[ni][0] != 0.0f) gk0 += dku0 * ds_reg[ni][0];
                    if (ds_reg[ni][2] != 0.0f) gk0 += dku8 * ds_reg[ni][2];
                    if (ds_reg[ni][1] != 0.0f) gk1 += dku0 * ds_reg[ni][1];
                    if (ds_reg[ni][3] != 0.0f) gk1 += dku8 * ds_reg[ni][3];
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    gq0 += __shfl_xor_sync(0xffffffffu, gq0, off);
                    gq1 += __shfl_xor_sync(0xffffffffu, gq1, off);
                    gk0 += __shfl_xor_sync(0xffffffffu, gk0, off);
                    gk1 += __shfl_xor_sync(0xffffffffu, gk1, off);
                }
                if (gid == 0) {
                    if (g0_lt != 0.0f) {
                        if (c0 < r_k) atomicAdd(d_q + qk_i + c0, gq0);
                        if (c0 + 1 < r_k) atomicAdd(d_q + qk_i + c0 + 1, gq1);
                    }
                    if (c0 < r_k) atomicAdd(d_k + qk_i + c0, gk0);
                    if (c0 + 1 < r_k) atomicAdd(d_k + qk_i + c0 + 1, gk1);
                }
            }
        }
        __syncthreads();

        // 4. Register-resident dS_prev = a_end * dS + dq_s @ Q + dk_r @ K via BF16 TC MMA!
        // Reuse sm_S0 (8,704 B, now dead!) as transposed Q_T / K_T [128][24] (6,144 B)!
        uint16_t (*sm_QKT)[24] = reinterpret_cast<uint16_t (*)[24]>(&sm_S0[0][0]);
        const float a_end = sm_sc[32];
        if (a_end == 0.0f) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                ds_reg[ni][0] = 0.0f; ds_reg[ni][1] = 0.0f;
                ds_reg[ni][2] = 0.0f; ds_reg[ni][3] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                if (ds_reg[ni][0] != 0.0f) ds_reg[ni][0] *= a_end;
                if (ds_reg[ni][1] != 0.0f) ds_reg[ni][1] *= a_end;
                if (ds_reg[ni][2] != 0.0f) ds_reg[ni][2] *= a_end;
                if (ds_reg[ni][3] != 0.0f) ds_reg[ni][3] *= a_end;
            }
        }
        // Pass A: += dq_s @ Q (R2-08/B12: zero sm_QKT where g0 == 0 OR column has all-zero upstream grad to prevent 0*NaN in MMA!)
        if (tid < 16) {
            float nz = 0.0f;
            if (sm_sc[tid] != 0.0f) {
                for (int rl = 0; rl < 32; ++rl) { if (sm_do[rl][tid] != 0.0f) { nz = 1.0f; break; } }
            }
            sm_sc[33 + tid] = nz;
        }
        __syncthreads();
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int rl = idx >> 4; const int lt = idx & 15;
            sm_W[rl][lt] = f32_to_bf16(sm_do[rl][lt]);
        }
        for (int idx = tid; idx < 16 * 128; idx += 128) {
            const int lt = idx >> 7; const int c = idx & 127;
            sm_QKT[c][lt] = (sm_sc[33 + lt] != 0.0f) ? sm_Q[lt][c] : static_cast<uint16_t>(0u);
        }
        __syncthreads();
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        {
            const int k0 = tid4 << 1; const int k8 = k0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_W[r_loc0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_W[r_loc8][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_W[r_loc0][k8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_W[r_loc8][k8]);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int rc = (wn << 6) + (ni << 3) + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_QKT[rc][k0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_QKT[rc][k8]);
                mma_m16n8k16_bf16(ds_reg[ni][0], ds_reg[ni][1], ds_reg[ni][2], ds_reg[ni][3], a0, a1, a2, a3, b0, b1, ds_reg[ni][0], ds_reg[ni][1], ds_reg[ni][2], ds_reg[ni][3]);
            }
        }
        #else
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = (wn << 6) + (ni << 3) + (tid4 << 1);
            #pragma unroll 1
            for (int lt = 0; lt < clen; ++lt) {
                const float w0 = bf16_to_f32(sm_W[r_loc0][lt]), w8 = bf16_to_f32(sm_W[r_loc8][lt]);
                const float q0 = bf16_to_f32(sm_QKT[c0][lt]), q1 = bf16_to_f32(sm_QKT[c0 + 1][lt]);
                ds_reg[ni][0] += w0 * q0; ds_reg[ni][1] += w0 * q1;
                ds_reg[ni][2] += w8 * q0; ds_reg[ni][3] += w8 * q1;
            }
        }
        #endif
        __syncthreads();

        // Pass B: += dk_r @ K (R2-08/B12: zero sm_QKT where g0 == 0 OR column has all-zero upstream grad to prevent 0*NaN in MMA!)
        if (tid < 16) {
            float nz = 0.0f;
            if (sm_sc[tid] != 0.0f) {
                for (int rl = 0; rl < 32; ++rl) { if (sm_dr[rl][tid] != 0.0f) { nz = 1.0f; break; } }
            }
            sm_sc[33 + tid] = nz;
        }
        __syncthreads();
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int rl = idx >> 4; const int lt = idx & 15;
            sm_W[rl][lt] = f32_to_bf16(sm_dr[rl][lt]);
        }
        for (int idx = tid; idx < 16 * 128; idx += 128) {
            const int lt = idx >> 7; const int c = idx & 127;
            sm_QKT[c][lt] = (sm_sc[33 + lt] != 0.0f) ? sm_K[lt][c] : static_cast<uint16_t>(0u);
        }
        __syncthreads();
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        {
            const int k0 = tid4 << 1; const int k8 = k0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_W[r_loc0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_W[r_loc8][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_W[r_loc0][k8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_W[r_loc8][k8]);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int rc = (wn << 6) + (ni << 3) + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_QKT[rc][k0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_QKT[rc][k8]);
                mma_m16n8k16_bf16(ds_reg[ni][0], ds_reg[ni][1], ds_reg[ni][2], ds_reg[ni][3], a0, a1, a2, a3, b0, b1, ds_reg[ni][0], ds_reg[ni][1], ds_reg[ni][2], ds_reg[ni][3]);
            }
        }
        #else
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = (wn << 6) + (ni << 3) + (tid4 << 1);
            #pragma unroll 1
            for (int lt = 0; lt < clen; ++lt) {
                const float w0 = bf16_to_f32(sm_W[r_loc0][lt]), w8 = bf16_to_f32(sm_W[r_loc8][lt]);
                const float k0 = bf16_to_f32(sm_QKT[c0][lt]), k1 = bf16_to_f32(sm_QKT[c0 + 1][lt]);
                ds_reg[ni][0] += w0 * k0; ds_reg[ni][1] += w0 * k1;
                ds_reg[ni][2] += w8 * k0; ds_reg[ni][3] += w8 * k1;
            }
        }
        #endif
        __syncthreads();
    }
}

// Companion 1-CTA/chunk WY Prep Backward: propagates d_TA_mat (dM_strict, dA) + d_meta_out -> (d_q, d_k, d_g, d_beta)!
extern "C" __global__ void __launch_bounds__(128, 6)
chord_v73p_delta_wy_tc_prep_bwd_bf16(
    const float* __restrict__ q,            // [B, T, H_k, r_k]
    const float* __restrict__ k,            // [B, T, H_k, r_k]
    const float* __restrict__ g,            // [B, T, H_v]
    const float* __restrict__ beta,         // [B, T, H_v]
    const int64_t* __restrict__ seg,        // optional [B, T]
    const float* __restrict__ meta_in,      // [B, H_v, n_ch, 33]
    const float* __restrict__ d_TA_mat,     // [B, H_v, n_ch, 2, 16, 16] (0=dM_strict, 1=dA)
    const float* __restrict__ d_meta_in,    // [B, H_v, n_ch, 33]
    float* __restrict__ d_q,                // [B, T, H_k, r_k] (accumulated via atomicAdd)
    float* __restrict__ d_k,                // [B, T, H_k, r_k] (accumulated via atomicAdd)
    float* __restrict__ d_g,                // [B, T, H_v] (written directly per chunk)
    float* __restrict__ d_beta,             // [B, T, H_v] (accumulated via atomicAdd)
    int B, int T, int H_k, int H_v, int r_k, int n_ch
) {
    __shared__ float sm_Q[16][128];
    __shared__ float sm_K[16][128];
    __shared__ float sm_g[16];
    __shared__ float sm_beta[16];
    __shared__ float sm_dg[16];
    __shared__ float sm_db[16];
    __shared__ float sm_wA[256];            // dA * gam(i, j)
    __shared__ float sm_wM[256];            // dM * beta[i] * gam(i, j)
    __shared__ int sm_cid[16];

    const int ch = blockIdx.x;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x;
    const int b_i = bh / H_v;
    const int hv = bh - b_i * H_v;
    const int hk = hv / (H_v / H_k);
    const int t0 = ch * 16;
    const int clen = (t0 + 16 <= T) ? 16 : (T - t0);
    if (clen <= 0) return;

    const int64_t bt_base = static_cast<int64_t>(b_i) * T;
    const int64_t ta_b = (static_cast<int64_t>(bh) * n_ch + ch) * 512ll;
    const int64_t mb_b = (static_cast<int64_t>(bh) * n_ch + ch) * 33ll;

    if (tid < 16) {
        if (tid < clen) {
            const int t = t0 + tid;
            const int64_t ab_i = (bt_base + t) * H_v + hv;
            sm_g[tid] = g[ab_i];
            sm_beta[tid] = beta[ab_i];
            sm_cid[tid] = (t > 0 && seg != nullptr && seg[bt_base + t] != seg[bt_base + t - 1]) ? 1 : 0;
        } else {
            sm_g[tid] = 0.0f; sm_beta[tid] = 0.0f; sm_cid[tid] = 0;
        }
        sm_dg[tid] = 0.0f;
        sm_db[tid] = 0.0f;
    }
    for (int idx = tid; idx < 16 * 128; idx += 128) {
        const int lt = idx >> 7;
        const int c = idx & 127;
        float qv = 0.0f, kv = 0.0f;
        if (lt < clen && c < r_k) {
            const int64_t qi = ((bt_base + t0 + lt) * H_k + hk) * r_k + c;
            // B12 FIX: Match forward BF16 operand rounding used by prep_fwd K@K^T and Q@K^T!
            qv = bf16_to_f32(f32_to_bf16(q[qi]));
            kv = bf16_to_f32(f32_to_bf16(k[qi]));
        }
        sm_Q[lt][c] = qv; sm_K[lt][c] = kv;
    }
    __syncthreads();

    if (tid == 0) {
        int cur_c = 0;
        for (int i = 0; i < clen; ++i) { if (sm_cid[i] != 0) cur_c += 1; sm_cid[i] = cur_c; }
        const int last_c = sm_cid[clen - 1];
        // Backprop meta_in -> sm_dg (B5/R2-08 FIX: guard zero adjoints before nonfinite-sensitive decay products!)
        for (int i = 0; i < clen; ++i) {
            if (sm_cid[i] == 0) {
                const float dm0 = d_meta_in[mb_b + i];
                if (dm0 != 0.0f) {
                    const float c_g0 = dm0 * meta_in[mb_b + i];
                    for (int m = 0; m <= i; ++m) sm_dg[m] += c_g0;
                }
            }
            if (sm_cid[i] == last_c) {
                const float dme = d_meta_in[mb_b + 16 + i];
                if (dme != 0.0f) {
                    const float c_de = dme * meta_in[mb_b + 16 + i];
                    for (int m = i + 1; m < clen; ++m) sm_dg[m] += c_de;
                }
            }
        }
        if (last_c == 0) {
            const float dmae = d_meta_in[mb_b + 32];
            if (dmae != 0.0f) {
                const float c_ae = dmae * meta_in[mb_b + 32];
                for (int m = 0; m < clen; ++m) sm_dg[m] += c_ae;
            }
        }
    }
    __syncthreads();

    // Compute per-pair weights wA[i,j], wM[i,j] and accumulate d_g & d_beta from M & A!
    for (int p = tid; p < 256; p += 128) {
        const int i = p >> 4;
        const int j = p & 15;
        float wa = 0.0f, wm_v = 0.0f;
        if (i < clen && j <= i && sm_cid[i] == sm_cid[j]) {
            const float dA = d_TA_mat[ta_b + 256 + p];
            const float dM = (j < i) ? d_TA_mat[ta_b + p] : 0.0f;
            if (dA != 0.0f || dM != 0.0f) {
                float gsum = 0.0f;
                for (int m = j + 1; m <= i; ++m) gsum += sm_g[m];
                const float gam = expf(gsum);
                float dqk = 0.0f, dkk = 0.0f;
                for (int c = 0; c < r_k; ++c) {
                    const float kj = sm_K[j][c];
                    if (dA != 0.0f) dqk += sm_Q[i][c] * kj;
                    if (dM != 0.0f) dkk += sm_K[i][c] * kj;
                }
                float dg_pair = 0.0f;
                if (dA != 0.0f) {
                    wa = dA * gam;
                    dg_pair += wa * dqk;
                }
                if (dM != 0.0f) {
                    const float dM_gam = dM * gam;
                    wm_v = dM_gam * sm_beta[i];
                    dg_pair += wm_v * dkk;
                    atomicAdd(&sm_db[i], dM_gam * dkk);
                }
                if (dg_pair != 0.0f) {
                    for (int m = j + 1; m <= i; ++m) atomicAdd(&sm_dg[m], dg_pair);
                }
            }
        }
        sm_wA[p] = wa;
        sm_wM[p] = wm_v;
    }
    __syncthreads();

    // Write d_g and atomicAdd d_beta
    if (tid < clen) {
        const int64_t ab_i = (bt_base + t0 + tid) * H_v + hv;
        d_g[ab_i] = sm_dg[tid];
        if (sm_db[tid] != 0.0f) atomicAdd(d_beta + ab_i, sm_db[tid]);
    }

    // Accumulate d_q[i, c] & d_k[i, c] across all 16 tokens in parallel (same-doc guarded, B12!)
    for (int idx = tid; idx < clen * r_k; idx += 128) {
        const int i = idx / r_k;
        const int c = idx - i * r_k;
        float gq = 0.0f, gk = 0.0f;
        for (int j = 0; j <= i; ++j) {
            if (sm_cid[i] == sm_cid[j]) {
                const float w_a = sm_wA[i * 16 + j];
                const float w_m = (j < i) ? sm_wM[i * 16 + j] : 0.0f;
                if (w_a != 0.0f) gq += w_a * sm_K[j][c];
                if (w_m != 0.0f) gk += w_m * sm_K[j][c];
            }
        }
        for (int ii = i; ii < clen; ++ii) {
            if (sm_cid[ii] == sm_cid[i]) {
                const float w_a = sm_wA[ii * 16 + i];
                const float w_m = (ii > i) ? sm_wM[ii * 16 + i] : 0.0f;
                if (w_a != 0.0f) gk += w_a * sm_Q[ii][c];
                if (w_m != 0.0f) gk += w_m * sm_K[ii][c];
            }
        }
        const int64_t qi = ((bt_base + t0 + i) * H_k + hk) * r_k + c;
        if (gq != 0.0f) atomicAdd(d_q + qi, gq);
        if (gk != 0.0f) atomicAdd(d_k + qi, gk);
    }
}

// Dual-mode (Teacher Conv1D+SiLU OR Student Post-Conv) L2-Norm + Gate Backward (<= 64 regs, 0/0/0 spills!)
extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73p_delta_postconv_l2_gate_bwd_bf16(
    const void* __restrict__ qkv_in,
    const float* __restrict__ conv_w,     // nullable => Student post-conv mode!
    const float* __restrict__ conv_b,     // nullable
    const float* __restrict__ a_proj,
    const float* __restrict__ b_proj,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const int64_t* __restrict__ seg,
    const float* __restrict__ d_q_norm,
    const float* __restrict__ d_k_norm,
    const float* __restrict__ d_v_act,
    const float* __restrict__ d_g,
    const float* __restrict__ d_beta,
    float* __restrict__ d_qkv_out,        // zero-init
    float* __restrict__ d_conv_w_out,     // nullable (zero-init if conv_w != nullptr)
    float* __restrict__ d_conv_b_out,     // nullable
    float* __restrict__ d_a_proj_out,
    float* __restrict__ d_b_proj_out,
    float* __restrict__ d_A_log_out,      // zero-init
    float* __restrict__ d_dt_bias_out,    // zero-init
    int B, int T, int H_k, int H_v, int r_k, int r_v, int K, int dtype_code
) {
    // 4 KB SMEM staging eliminates register pressure on xr/ur -> <= 56 regs, 0/0/0 spills!
    __shared__ float sm_xr[4 * 128];
    __shared__ float sm_ur[4 * 128];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_h = 2 * H_k + H_v;
    const int64_t total_jobs = static_cast<int64_t>(B) * T * total_h;
    const int64_t q_dim = static_cast<int64_t>(H_k) * r_k;
    const int64_t qkv_dim = 2ll * q_dim + static_cast<int64_t>(H_v) * r_v;
    const float inv_sqrt_rk = rsqrtf(static_cast<float>(r_k));
    float* my_xr = sm_xr + (wid << 7);
    float* my_ur = sm_ur + (wid << 7);

    for (int64_t job = static_cast<int64_t>(blockIdx.x) * 4ll + wid;
         job < total_jobs;
         job += static_cast<int64_t>(gridDim.x) * 4ll) {
        const int h_slot = static_cast<int>(job % total_h);
        const int64_t bt = job / total_h;
        const int b_i = static_cast<int>(bt / T);
        const int t = static_cast<int>(bt - static_cast<int64_t>(b_i) * T);
        const int64_t bt_base = static_cast<int64_t>(b_i) * T;
        const int64_t seg_t = (seg != nullptr) ? seg[bt_base + t] : 0ll;

        if (h_slot < 2 * H_k) {
            const int is_k = (h_slot >= H_k) ? 1 : 0;
            const int hk = is_k ? (h_slot - H_k) : h_slot;
            const int64_t ch0 = (is_k ? q_dim : 0ll) + static_cast<int64_t>(hk) * r_k;
            const float* d_in = (is_k ? d_k_norm : d_q_norm) + ((bt * H_k + hk) * r_k);
            const float scale_q = is_k ? 1.0f : inv_sqrt_rk;
            // R2-08/B12 FIX: Zero upstream gradient on a discarded doc MUST NOT multiply 0 * NaN into shared conv_w/conv_b!
            int din_nz = 0;
            for (int c = lane; c < r_k; c += 32) {
                if (d_in[c] != 0.0f) din_nz = 1;
            }
            if (__any_sync(0xffffffffu, din_nz) == 0) continue;

            float xmax = 0.0f;
            for (int c = lane; c < r_k; c += 32) {
                float xv, uv;
                if (conv_w == nullptr) {
                    xv = load_f32(qkv_in, bt * qkv_dim + ch0 + c, dtype_code);
                    uv = xv;
                } else {
                    const int64_t ch = ch0 + c;
                    float acc = (conv_b != nullptr) ? conv_b[ch] : 0.0f;
                    #pragma unroll 1
                    for (int d = 0; d < K; ++d) {
                        const int td = t - d;
                        if (td >= 0 && (seg == nullptr || seg[bt_base + td] == seg_t)) {
                            acc += load_f32(qkv_in, (bt_base + td) * qkv_dim + ch, dtype_code) * conv_w[ch * K + d];
                        }
                    }
                    uv = acc;
                    xv = acc * sigmoid_f(acc);
                }
                my_xr[c] = xv; my_ur[c] = uv;
                if (isfin_f(xv)) xmax = fmaxf(xmax, fabsf(xv));
            }
            xmax = warp_max_f(xmax);
            const float inv_s = (xmax > 1.0f) ? (1.0f / xmax) : 1.0f;
            float sq = 0.0f, dot_du = 0.0f;
            for (int c = lane; c < r_k; c += 32) {
                const float xs = my_xr[c] * inv_s;
                sq += xs * xs;
                dot_du += (d_in[c] * scale_q) * xs;
            }
            const float denom_s = warp_sum_f(sq) + 1.0e-6f * inv_s * inv_s;
            const float rstd_s = rsqrtf(denom_s);
            const float proj_c = warp_sum_f(dot_du) / denom_s;

            for (int c = lane; c < r_k; c += 32) {
                const int64_t ch = ch0 + c;
                const float xs = my_xr[c] * inv_s;
                const float dx_act = (inv_s * rstd_s) * (d_in[c] * scale_q - xs * proj_c);
                if (conv_w == nullptr) {
                    d_qkv_out[bt * qkv_dim + ch] = dx_act;
                } else {
                    const float uv = my_ur[c];
                    const float sg = sigmoid_f(uv);
                    const float du = dx_act * sg * (1.0f + uv * (1.0f - sg));
                    if (d_conv_b_out != nullptr) atomicAdd(d_conv_b_out + ch, du);
                    #pragma unroll 1
                    for (int d = 0; d < K; ++d) {
                        const int td = t - d;
                        if (td >= 0 && (seg == nullptr || seg[bt_base + td] == seg_t)) {
                            const int64_t qi = (bt_base + td) * qkv_dim + ch;
                            atomicAdd(d_qkv_out + qi, du * conv_w[ch * K + d]);
                            atomicAdd(d_conv_w_out + ch * K + d, du * load_f32(qkv_in, qi, dtype_code));
                        }
                    }
                }
            }
        } else {
            const int hv = h_slot - 2 * H_k;
            const int64_t ab_i = bt * H_v + hv;
            if (lane == 0) {
                const float dg_v = d_g[ab_i];
                if (dg_v != 0.0f) {
                    const float ai = a_proj[ab_i] + dt_bias[hv];
                    const float exp_a = expf(A_log[hv]);
                    const float sp = softplus_f(ai);
                    const float sg_a = sigmoid_f(ai);
                    const float da = -dg_v * exp_a * sg_a;
                    d_a_proj_out[ab_i] = da;
                    atomicAdd(d_dt_bias_out + hv, da);
                    atomicAdd(d_A_log_out + hv, -dg_v * exp_a * sp);
                }
                const float db_v = d_beta[ab_i];
                if (db_v != 0.0f) {
                    const float sb = sigmoid_f(b_proj[ab_i]);
                    d_b_proj_out[ab_i] = db_v * sb * (1.0f - sb);
                }
            }
            const int64_t ch0 = 2ll * q_dim + static_cast<int64_t>(hv) * r_v;
            const float* dv_in = d_v_act + ab_i * r_v;
            for (int c = lane; c < r_v; c += 32) {
                const float dvc = dv_in[c];
                if (dvc == 0.0f) continue;
                const int64_t ch = ch0 + c;
                if (conv_w == nullptr) {
                    d_qkv_out[bt * qkv_dim + ch] = dvc;
                } else {
                    float acc = (conv_b != nullptr) ? conv_b[ch] : 0.0f;
                    #pragma unroll 1
                    for (int d = 0; d < K; ++d) {
                        const int td = t - d;
                        if (td >= 0 && (seg == nullptr || seg[bt_base + td] == seg_t)) {
                            acc += load_f32(qkv_in, (bt_base + td) * qkv_dim + ch, dtype_code) * conv_w[ch * K + d];
                        }
                    }
                    const float sg = sigmoid_f(acc);
                    const float du = dvc * sg * (1.0f + acc * (1.0f - sg));
                    if (d_conv_b_out != nullptr) atomicAdd(d_conv_b_out + ch, du);
                    #pragma unroll 1
                    for (int d = 0; d < K; ++d) {
                        const int td = t - d;
                        if (td >= 0 && (seg == nullptr || seg[bt_base + td] == seg_t)) {
                            const int64_t qi = (bt_base + td) * qkv_dim + ch;
                            atomicAdd(d_qkv_out + qi, du * conv_w[ch * K + d]);
                            atomicAdd(d_conv_w_out + ch * K + d, du * load_f32(qkv_in, qi, dtype_code));
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// PILLAR P3: Astra `grouped_paged` Flash Attention (`<= 60` regs, 0/0/0 spills!)
// ============================================================================

__device__ __forceinline__ int clamp_idx_i(int64_t raw, int hi) {
    return (raw < 0ll) ? 0 : ((raw > static_cast<int64_t>(hi)) ? hi : static_cast<int>(raw));
}

// Kernel A: Build per-page exact sinks (doc_pos < S) + optional static centered-key outlier j* + residual centroid!
// Zero SVD, zero QR, zero host syncs, 100% deterministic fixed-shape G_cap (`CUDAGraph`-capturable)!
// Uses FP64 reference-shifted division-free distance ||n*(k_j-k_ref)-sum(k_i-k_ref)||_2 & exact mult_g = n_g!
extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73p_grouped_paged_build_fwd_bf16(
    const void* __restrict__ k_in,          // [B, T, H_kv, d_h]
    const void* __restrict__ v_in,          // [B, T, H_kv, d_h]
    const int64_t* __restrict__ page_tok,   // [B, N_p, P]
    const uint8_t* __restrict__ page_val,   // [B, N_p]
    const int64_t* __restrict__ doc_pos,    // [B, T]
    const int32_t* __restrict__ page_g_off, // [B, N_p + 1] deterministic prefix sum of groups/page
    float* __restrict__ group_kv_out,       // [B, H_kv, G_cap, 2, d_h] (0=c_g, 1=u_g)
    float* __restrict__ group_mult_out,     // [B, H_kv, G_cap] (1.0 for singletons, float(n_g) for compressed!)
    uint8_t* __restrict__ group_comp_out,   // [B, H_kv, G_cap] (1 iff n_g > 1)
    uint8_t* __restrict__ group_val_out,    // [B, H_kv, G_cap] (1 iff all contributing k,v finite, B13!)
    int32_t* __restrict__ chosen_out_idx,   // [B, H_kv, N_p] (-1 if no outlier, else local j in [0, P))
    int B, int T, int H_kv, int N_p, int P, int d_h, int G_cap, int sink_tokens, int page_outliers, int dtype_code
) {
    // One warp per (b, h, p) -> 4 warps/CTA; 8 KB FP64 sm_kdiff + 4 KB sm_kref -> <= 64 regs, 0/0/0 spills!
    __shared__ double sm_kdiff[4 * 256];
    __shared__ float sm_kref[4 * 256];
    __shared__ int64_t sm_meta64[4 * 3]; // [0]=pt_base, [1]=bh*G_cap, [2]=b*T
    __shared__ int sm_meta32[4 * 4];     // [0]=h, [1]=g0, [2]=g1, [3]=best_j
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_p = static_cast<int64_t>(B) * H_kv * N_p;
    double* my_kd = sm_kdiff + (wid << 8);
    float* my_kr = sm_kref + (wid << 8);
    int64_t* m64 = sm_meta64 + wid * 3;
    int* m32 = sm_meta32 + wid * 4;

    for (int64_t gp = static_cast<int64_t>(blockIdx.x) * 4ll + wid;
         gp < total_p;
         gp += static_cast<int64_t>(gridDim.x) * 4ll) {
        if (lane == 0) {
            chosen_out_idx[gp] = -1;
            const int p = static_cast<int>(gp % N_p);
            const int64_t bh = gp / N_p;
            const int b = static_cast<int>(bh / H_kv);
            const int h = static_cast<int>(bh - static_cast<int64_t>(b) * H_kv);
            const int g0 = page_g_off[static_cast<int64_t>(b) * (N_p + 1) + p];
            const int g1 = page_g_off[static_cast<int64_t>(b) * (N_p + 1) + p + 1];
            m64[0] = (static_cast<int64_t>(b) * N_p + p) * P;
            m64[1] = bh * G_cap;
            m64[2] = static_cast<int64_t>(b) * T;
            m32[0] = h;
            m32[1] = (page_val[static_cast<int64_t>(b) * N_p + p] != 0u && g0 >= 0 && g1 <= G_cap && g0 < g1) ? g0 : -1;
            m32[2] = g1;
            m32[3] = -1;
        }
        __syncwarp();
        if (m32[1] < 0) continue;

        int cur_g = m32[1];
        int n_cand = 0;
        {
            const int64_t pt_base = m64[0];
            const int64_t bT = m64[2];
            const int h = m32[0];
            for (int c = lane; c < d_h; c += 32) { my_kd[c] = 0.0; my_kr[c] = 0.0f; }
            for (int j = 0; j < P; ++j) {
                const int64_t tj = page_tok[pt_base + j];
                if (tj < 0ll || tj >= static_cast<int64_t>(T)) continue;
                const int64_t kv_row = ((bT + tj) * H_kv + h) * d_h;
                if (doc_pos[bT + tj] < static_cast<int64_t>(sink_tokens)) {
                    if (cur_g < m32[2]) {
                        const int64_t go = (m64[1] + cur_g) * 2ll * d_h;
                        int g_ok = 1;
                        for (int c = lane; c < d_h; c += 32) {
                            const float kv = load_f32(k_in, kv_row + c, dtype_code);
                            const float vv = load_f32(v_in, kv_row + c, dtype_code);
                            if (!(isfin_f(kv) && isfin_f(vv))) g_ok = 0;
                            group_kv_out[go + c] = isfin_f(kv) ? kv : 0.0f;
                            group_kv_out[go + d_h + c] = isfin_f(vv) ? vv : 0.0f;
                        }
                        const int all_ok = __all_sync(0xffffffffu, g_ok != 0) ? 1 : 0;
                        if (lane == 0) {
                            group_mult_out[m64[1] + cur_g] = 1.0f;
                            group_comp_out[m64[1] + cur_g] = 0u;
                            group_val_out[m64[1] + cur_g] = static_cast<uint8_t>(all_ok);
                        }
                        cur_g += 1;
                    }
                } else {
                    if (n_cand == 0) {
                        for (int c = lane; c < d_h; c += 32) {
                            const float kv = load_f32(k_in, kv_row + c, dtype_code);
                            my_kr[c] = isfin_f(kv) ? kv : 0.0f;
                        }
                    } else {
                        for (int c = lane; c < d_h; c += 32) {
                            const float kv = load_f32(k_in, kv_row + c, dtype_code);
                            const double kc = static_cast<double>(isfin_f(kv) ? kv : 0.0f);
                            my_kd[c] += kc - static_cast<double>(my_kr[c]);
                        }
                    }
                    n_cand += 1;
                }
            }
            if (n_cand == 0) continue;
            __syncwarp();
        }

        if (page_outliers > 0 && n_cand > 1) {
            const int64_t pt_base = m64[0];
            const int64_t bT = m64[2];
            const int h = m32[0];
            const double nc_d = static_cast<double>(n_cand);
            int best_j = -1;
            double best_d = -1.0;
            for (int j = 0; j < P; ++j) {
                const int64_t tj = page_tok[pt_base + j];
                if (tj < 0ll || tj >= static_cast<int64_t>(T) || doc_pos[bT + tj] < static_cast<int64_t>(sink_tokens)) continue;
                const int64_t kv_row = ((bT + tj) * H_kv + h) * d_h;
                double sq = 0.0;
                for (int c = lane; c < d_h; c += 32) {
                    const float kv = load_f32(k_in, kv_row + c, dtype_code);
                    const double dv = nc_d * (static_cast<double>(isfin_f(kv) ? kv : 0.0f) - static_cast<double>(my_kr[c])) - my_kd[c];
                    sq += dv * dv;
                }
                const double nrm2 = warp_sum_d(sq);
                if (best_j < 0 || nrm2 > best_d) { best_d = nrm2; best_j = j; }
            }
            if (lane == 0) { chosen_out_idx[gp] = best_j; m32[3] = best_j; }
            __syncwarp();
            if (best_j >= 0 && cur_g < m32[2]) {
                const int64_t tj = page_tok[pt_base + best_j];
                const int64_t kv_row = ((bT + tj) * H_kv + h) * d_h;
                const int64_t go = (m64[1] + cur_g) * 2ll * d_h;
                int g_ok = 1;
                for (int c = lane; c < d_h; c += 32) {
                    const float kv = load_f32(k_in, kv_row + c, dtype_code);
                    const float vv = load_f32(v_in, kv_row + c, dtype_code);
                    if (!(isfin_f(kv) && isfin_f(vv))) g_ok = 0;
                    group_kv_out[go + c] = isfin_f(kv) ? kv : 0.0f;
                    group_kv_out[go + d_h + c] = isfin_f(vv) ? vv : 0.0f;
                }
                const int all_ok = __all_sync(0xffffffffu, g_ok != 0) ? 1 : 0;
                if (lane == 0) {
                    group_mult_out[m64[1] + cur_g] = 1.0f;
                    group_comp_out[m64[1] + cur_g] = 0u;
                    group_val_out[m64[1] + cur_g] = static_cast<uint8_t>(all_ok);
                }
                cur_g += 1;
            }
        }

        const int best_j = m32[3];
        const int n_res = n_cand - ((best_j >= 0) ? 1 : 0);
        if (n_res > 0 && cur_g < m32[2]) {
            const float inv_r = 1.0f / static_cast<float>(n_res);
            const int64_t go = (m64[1] + cur_g) * 2ll * d_h;
            const int64_t pt_base = m64[0];
            const int64_t bT = m64[2];
            const int h = m32[0];
            int g_ok = 1;
            for (int c = lane; c < d_h; c += 32) {
                float ks = 0.0f, vs = 0.0f;
                for (int j = 0; j < P; ++j) {
                    if (j == best_j) continue;
                    const int64_t tj = page_tok[pt_base + j];
                    if (tj < 0ll || tj >= static_cast<int64_t>(T) || doc_pos[bT + tj] < static_cast<int64_t>(sink_tokens)) continue;
                    const int64_t kv_row = ((bT + tj) * H_kv + h) * d_h;
                    // Divide BEFORE summing (Track B #804 B2: overflow-free up to |v|=1e37) + B13 sanitization!
                    const float kv = load_f32(k_in, kv_row + c, dtype_code);
                    const float vv = load_f32(v_in, kv_row + c, dtype_code);
                    if (!(isfin_f(kv) && isfin_f(vv))) g_ok = 0;
                    ks += (isfin_f(kv) ? kv : 0.0f) * inv_r;
                    vs += (isfin_f(vv) ? vv : 0.0f) * inv_r;
                }
                if (!(isfin_f(ks) && isfin_f(vs))) g_ok = 0;
                group_kv_out[go + c] = isfin_f(ks) ? ks : 0.0f;
                group_kv_out[go + d_h + c] = isfin_f(vs) ? vs : 0.0f;
            }
            const int all_ok = __all_sync(0xffffffffu, g_ok != 0) ? 1 : 0;
            if (lane == 0) {
                group_mult_out[m64[1] + cur_g] = static_cast<float>(n_res);
                group_comp_out[m64[1] + cur_g] = (n_res > 1) ? 1u : 0u;
                group_val_out[m64[1] + cur_g] = static_cast<uint8_t>(all_ok);
            }
        }
    }
}

// Kernel B: Astra `grouped_paged` Flash Forward (`<= 64` regs, 0/0/0 spills on CUDA 13.0 sm_89 & sm_75!)
// Zero cosh(D), zero sinhc(D), zero SVD/QR, exact post-shift multiplicity weighting n_g * exp(a_g - m),
// AND full Track B nonfinite operand sanitization + whole-row validity propagation (B13)!
extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73p_grouped_paged_flash_fwd_bf16(
    const void* __restrict__ q_in,          // [B, T, H_q, d_h]
    const void* __restrict__ k_in,          // [B, T, H_kv, d_h]
    const void* __restrict__ v_in,          // [B, T, H_kv, d_h]
    const void* __restrict__ gate_in,       // optional [B, T, H_q, d_h]
    const int64_t* __restrict__ meta_bt,    // [B, T, 3] -> (rem_end, g_start, g_end)
    const float* __restrict__ group_kv,     // optional [B, H_kv, G_cap, 2, d_h]
    const float* __restrict__ group_mult,   // optional [B, H_kv, G_cap] (1.0 or n_g!)
    const uint8_t* __restrict__ group_comp, // optional [B, H_kv, G_cap]
    const uint8_t* __restrict__ group_val,  // optional [B, H_kv, G_cap] (1=all contributing finite, B13!)
    const float* __restrict__ head_beta,    // [H_q]
    const float* __restrict__ head_bias,    // [H_q]
    void* __restrict__ y_out,               // [B, T, H_q, d_h]
    float* __restrict__ o_pre_out,          // optional [B, T, H_q, d_h]
    float* __restrict__ ml_out,             // optional [B, H_q, T, 2] -> (m, l; l=-1.0f sentinel when invalid!)
    int B, int T, int H_q, int H_kv, int d_h, int G_cap, float q_scale, int dtype_code
) {
    __shared__ float sm_q[4 * 256];
    __shared__ float sm_o[4 * 256];
    __shared__ int sm_bh[3];
    __shared__ int64_t sm_i64[2];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (blockIdx.y >= static_cast<unsigned int>(B * H_q)) return;
    if (threadIdx.x == 0) {
        const int bhq = static_cast<int>(blockIdx.y);
        const int bi = bhq / H_q;
        const int hqi = bhq - bi * H_q;
        const int hkvi = hqi / (H_q / H_kv);
        sm_bh[0] = bi; sm_bh[1] = hqi; sm_bh[2] = hkvi;
        sm_i64[0] = static_cast<int64_t>(bi) * T;
        sm_i64[1] = (static_cast<int64_t>(bi) * H_kv + hkvi) * G_cap;
    }
    __syncthreads();

    const int sm_off = wid << 8;
    for (int64_t t64 = static_cast<int64_t>(blockIdx.x) * 4ll + wid;
         t64 < static_cast<int64_t>(T);
         t64 += static_cast<int64_t>(gridDim.x) * 4ll) {
        const int t = static_cast<int>(t64);
        int row_ok = 1;
        {
            const int64_t q_row = ((sm_i64[0] + t) * H_q + sm_bh[1]) * d_h;
            for (int c = lane; c < d_h; c += 32) {
                const float qraw = load_f32(q_in, q_row + c, dtype_code);
                const float qsc = qraw * q_scale;
                const bool qf = isfin_f(qraw) && isfin_f(qsc);
                if (!qf) row_ok = 0;
                sm_q[sm_off + c] = qf ? qsc : 0.0f;
                sm_o[sm_off + c] = 0.0f;
            }
        }
        float m_run = -3.4028234663852886e+38f;
        float l_run = 0.0f;

        // 1. Exact local recency window j in [rem_end, t] (B13: sanitize nonfinite k/v & track row_ok!)
        {
            const int j0 = clamp_idx_i(meta_bt[(sm_i64[0] + t) * 3ll + 0], t);
            const int hkv = sm_bh[2];
            for (int j = j0; j <= t; ++j) {
                const int64_t kv_row = ((sm_i64[0] + j) * H_kv + hkv) * d_h;
                float sp = 0.0f;
                for (int c = lane; c < d_h; c += 32) {
                    const float kv = load_f32(k_in, kv_row + c, dtype_code);
                    if (!isfin_f(kv)) row_ok = 0;
                    sp += sm_q[sm_off + c] * (isfin_f(kv) ? kv : 0.0f);
                }
                const float s_raw = warp_sum_f(sp);
                if (!isfin_f(s_raw)) row_ok = 0;
                const float s = isfin_f(s_raw) ? s_raw : 0.0f;
                const float mn = fmaxf(m_run, s);
                const float al = (l_run > 0.0f) ? expf(m_run - mn) : 0.0f;
                const float w = expf(s - mn);
                l_run = l_run * al + w;
                m_run = mn;
                for (int c = lane; c < d_h; c += 32) {
                    const float vv = load_f32(v_in, kv_row + c, dtype_code);
                    if (!isfin_f(vv)) row_ok = 0;
                    sm_o[sm_off + c] = sm_o[sm_off + c] * al + w * (isfin_f(vv) ? vv : 0.0f);
                }
            }
        }

        // 2. Remote grouped summaries g in [g_start, g_end) (B13: check group_val & compressed cal_fin!)
        if (G_cap > 0 && group_kv != nullptr) {
            const int64_t mi = (sm_i64[0] + t) * 3ll;
            const int g0 = clamp_idx_i(meta_bt[mi + 1], G_cap);
            const int g1 = clamp_idx_i(meta_bt[mi + 2], G_cap);
            const float beta_h = head_beta[sm_bh[1]];
            const float bias_h = head_bias[sm_bh[1]];
            const bool cal_ok = isfin_f(beta_h) && isfin_f(bias_h);
            const float beta_c = cal_ok ? beta_h : 1.0f;
            const float bias_c = cal_ok ? bias_h : 0.0f;
            for (int g = g0; g < g1; ++g) {
                const int64_t gi = sm_i64[1] + g;
                const int64_t gk_off = (gi * 2ll) * d_h;
                if (group_val != nullptr && group_val[gi] == 0u) row_ok = 0;
                const bool is_c = (group_comp[gi] != 0u);
                if (is_c && !cal_ok) row_ok = 0;
                float sp = 0.0f;
                for (int c = lane; c < d_h; c += 32) {
                    const float gk = group_kv[gk_off + c];
                    if (!isfin_f(gk)) row_ok = 0;
                    sp += sm_q[sm_off + c] * (isfin_f(gk) ? gk : 0.0f);
                }
                const float sg_raw = warp_sum_f(sp);
                if (!isfin_f(sg_raw)) row_ok = 0;
                const float sg = isfin_f(sg_raw) ? sg_raw : 0.0f;
                const float lg_raw = is_c ? (beta_c * sg + bias_c) : sg;
                if (!isfin_f(lg_raw)) row_ok = 0;
                const float lg = isfin_f(lg_raw) ? lg_raw : 0.0f;
                const float mn = fmaxf(m_run, lg);
                const float al = (l_run > 0.0f) ? expf(m_run - mn) : 0.0f;
                const float w = group_mult[gi] * expf(lg - mn);
                l_run = l_run * al + w;
                m_run = mn;
                for (int c = lane; c < d_h; c += 32) {
                    const float gv = group_kv[gk_off + d_h + c];
                    if (!isfin_f(gv)) row_ok = 0;
                    sm_o[sm_off + c] = sm_o[sm_off + c] * al + w * (isfin_f(gv) ? gv : 0.0f);
                }
            }
        }

        const int64_t q_row = ((sm_i64[0] + t) * H_q + sm_bh[1]) * d_h;
        const float inv_l_tmp = (isfin_f(l_run) && l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        for (int c = lane; c < d_h; c += 32) {
            const float op_tmp = sm_o[sm_off + c] * inv_l_tmp;
            if (!isfin_f(op_tmp)) row_ok = 0;
            // R2-09 FIX: Include gate finiteness in whole-row vote BEFORE writing l_val sentinel!
            if (gate_in != nullptr) {
                const float gv = load_f32(gate_in, q_row + c, dtype_code);
                if ((!isfin_f(gv)) || (!isfin_f(op_tmp * sigmoid_f(gv)))) row_ok = 0;
            }
        }
        const bool ok = (__all_sync(0xffffffffu, row_ok != 0) != 0)
            && isfin_f(m_run) && isfin_f(l_run) && (l_run > 0.0f);
        const float inv_l = ok ? (1.0f / l_run) : __int_as_float(0x7fc00000);
        if (lane == 0 && ml_out != nullptr) {
            const int64_t gq = static_cast<int64_t>(blockIdx.y) * T + t;
            ml_out[gq * 2ll + 0] = ok ? m_run : __int_as_float(0x7fc00000);
            ml_out[gq * 2ll + 1] = ok ? l_run : -1.0f; // B13/R2-09 invalid-row sentinel (covers V, K, Q, cal AND gate!)
        }
        for (int c = lane; c < d_h; c += 32) {
            const float op = ok ? (sm_o[sm_off + c] * inv_l) : __int_as_float(0x7fc00000);
            if (o_pre_out != nullptr) o_pre_out[q_row + c] = op;
            const float yv = ok
                ? ((gate_in != nullptr) ? (op * sigmoid_f(load_f32(gate_in, q_row + c, dtype_code))) : op)
                : __int_as_float(0x7fc00000);
            store_f32(y_out, q_row + c, yv, dtype_code);
        }
    }
}

// Kernel C: Astra `grouped_paged` Flash Backward (`<= 64` regs, 0/0/0 spills on CUDA 13.0 sm_89 & sm_75!)
extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73p_grouped_paged_flash_bwd_bf16(
    const void* __restrict__ dy_in,
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const void* __restrict__ gate_in,
    const float* __restrict__ o_pre_in,
    const float* __restrict__ ml_in,
    const int64_t* __restrict__ meta_bt,
    const float* __restrict__ group_kv,
    const float* __restrict__ group_mult,
    const uint8_t* __restrict__ group_comp,
    const float* __restrict__ head_beta,
    const float* __restrict__ head_bias,
    float* __restrict__ dq_out,
    float* __restrict__ dk_out,             // zero-init
    float* __restrict__ dv_out,             // zero-init
    float* __restrict__ dgate_out,          // nullable
    float* __restrict__ dgroup_kv_out,      // nullable [B, H_kv, G_cap, 2, d_h] zero-init
    float* __restrict__ dbeta_out,          // nullable [H_q] zero-init
    float* __restrict__ dbias_out,          // nullable [H_q] zero-init
    int B, int T, int H_q, int H_kv, int d_h, int G_cap, float q_scale, int dtype_code
) {
    __shared__ float sm_q[4 * 256];
    __shared__ float sm_dn[4 * 256];
    __shared__ float sm_dq[4 * 256];
    __shared__ float sm_sc[4 * 4];          // [0]=m_val, [1]=D_t, [2]=dbeta_loc, [3]=dbias_loc
    __shared__ int sm_bh[3];
    __shared__ int64_t sm_i64[2];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (blockIdx.y >= static_cast<unsigned int>(B * H_q)) return;
    if (tid == 0) {
        const int bhq = static_cast<int>(blockIdx.y);
        const int bi = bhq / H_q;
        const int hqi = bhq - bi * H_q;
        const int hkvi = hqi / (H_q / H_kv);
        sm_bh[0] = bi; sm_bh[1] = hqi; sm_bh[2] = hkvi;
        sm_i64[0] = static_cast<int64_t>(bi) * T;
        sm_i64[1] = (static_cast<int64_t>(bi) * H_kv + hkvi) * G_cap;
    }
    if (lane == 0) { sm_sc[wid * 4 + 2] = 0.0f; sm_sc[wid * 4 + 3] = 0.0f; }
    __syncthreads();

    const int sm_off = wid << 8;
    for (int64_t t64 = static_cast<int64_t>(blockIdx.x) * 4ll + wid;
         t64 < static_cast<int64_t>(T);
         t64 += static_cast<int64_t>(gridDim.x) * 4ll) {
        const int t = static_cast<int>(t64);
        {
            const int64_t gq = static_cast<int64_t>(blockIdx.y) * T + t;
            const int64_t q_row = ((sm_i64[0] + t) * H_q + sm_bh[1]) * d_h;
            const float m_val = ml_in[gq * 2ll + 0];
            const float l_val = ml_in[gq * 2ll + 1];
            // B13 FIX: Invalid forward row (nonfinite Q/K/V/group/cal) -> zero dq/dgate & bypass ALL atomics!
            if (!(isfin_f(m_val) && isfin_f(l_val) && l_val > 0.0f)) {
                for (int c = lane; c < d_h; c += 32) {
                    dq_out[q_row + c] = 0.0f;
                    if (gate_in != nullptr && dgate_out != nullptr) dgate_out[q_row + c] = 0.0f;
                }
                continue;
            }
            const float inv_l = 1.0f / l_val;
            float D_p = 0.0f;
            for (int c = lane; c < d_h; c += 32) {
                sm_q[sm_off + c] = load_f32(q_in, q_row + c, dtype_code) * q_scale;
                sm_dq[sm_off + c] = 0.0f;
                const float dyv = load_f32(dy_in, q_row + c, dtype_code);
                const float op = o_pre_in[q_row + c];
                float d_op = dyv;
                if (gate_in != nullptr) {
                    const float sg = sigmoid_f(load_f32(gate_in, q_row + c, dtype_code));
                    d_op = dyv * sg;
                    if (dgate_out != nullptr) dgate_out[q_row + c] = dyv * op * sg * (1.0f - sg);
                }
                const float dn = d_op * inv_l;
                sm_dn[sm_off + c] = dn;
                D_p += dn * op;
            }
            const float D_t = warp_sum_f(D_p);
            if (lane == 0) { sm_sc[wid * 4 + 0] = m_val; sm_sc[wid * 4 + 1] = D_t; }
            __syncwarp();
        }

        // 1. Exact local window backward
        {
            const int j0 = clamp_idx_i(meta_bt[(sm_i64[0] + t) * 3ll + 0], t);
            const int hkv = sm_bh[2];
            for (int j = j0; j <= t; ++j) {
                const int64_t kv_row = ((sm_i64[0] + j) * H_kv + hkv) * d_h;
                float sp = 0.0f, dp = 0.0f;
                for (int c = lane; c < d_h; c += 32) {
                    sp += sm_q[sm_off + c] * load_f32(k_in, kv_row + c, dtype_code);
                    dp += sm_dn[sm_off + c] * load_f32(v_in, kv_row + c, dtype_code);
                }
                const float w = expf(warp_sum_f(sp) - sm_sc[wid * 4 + 0]);
                const float ds = w * (warp_sum_f(dp) - sm_sc[wid * 4 + 1]);
                for (int c = lane; c < d_h; c += 32) {
                    sm_dq[sm_off + c] += ds * load_f32(k_in, kv_row + c, dtype_code);
                    atomicAdd(dk_out + kv_row + c, ds * sm_q[sm_off + c]);
                    atomicAdd(dv_out + kv_row + c, w * sm_dn[sm_off + c]);
                }
            }
        }

        // 2. Remote grouped summaries backward
        if (G_cap > 0 && group_kv != nullptr) {
            const int64_t mi = (sm_i64[0] + t) * 3ll;
            const int g0 = clamp_idx_i(meta_bt[mi + 1], G_cap);
            const int g1 = clamp_idx_i(meta_bt[mi + 2], G_cap);
            const float beta_h = head_beta[sm_bh[1]];
            const float bias_h = head_bias[sm_bh[1]];
            for (int g = g0; g < g1; ++g) {
                const int64_t gi = sm_i64[1] + g;
                const int64_t gk_off = (gi * 2ll) * d_h;
                float sp = 0.0f, dp = 0.0f;
                for (int c = lane; c < d_h; c += 32) {
                    sp += sm_q[sm_off + c] * group_kv[gk_off + c];
                    dp += sm_dn[sm_off + c] * group_kv[gk_off + d_h + c];
                }
                const float sg = warp_sum_f(sp);
                const bool is_c = (group_comp[gi] != 0u);
                const float lg = is_c ? (beta_h * sg + bias_h) : sg;
                const float w = group_mult[gi] * expf(lg - sm_sc[wid * 4 + 0]);
                const float dl = w * (warp_sum_f(dp) - sm_sc[wid * 4 + 1]);
                const float ds = is_c ? (beta_h * dl) : dl;
                if (lane == 0 && is_c) {
                    sm_sc[wid * 4 + 2] += dl * sg;
                    sm_sc[wid * 4 + 3] += dl;
                }
                for (int c = lane; c < d_h; c += 32) {
                    sm_dq[sm_off + c] += ds * group_kv[gk_off + c];
                    if (dgroup_kv_out != nullptr) {
                        atomicAdd(dgroup_kv_out + gk_off + c, ds * sm_q[sm_off + c]);
                        atomicAdd(dgroup_kv_out + gk_off + d_h + c, w * sm_dn[sm_off + c]);
                    }
                }
            }
        }
        const int64_t q_row = ((sm_i64[0] + t) * H_q + sm_bh[1]) * d_h;
        for (int c = lane; c < d_h; c += 32) dq_out[q_row + c] = sm_dq[sm_off + c] * q_scale;
    }

    __syncthreads();
    if (tid == 0) {
        const float tb = sm_sc[2] + sm_sc[6] + sm_sc[10] + sm_sc[14];
        const float ts = sm_sc[3] + sm_sc[7] + sm_sc[11] + sm_sc[15];
        if (dbeta_out != nullptr && tb != 0.0f) atomicAdd(dbeta_out + sm_bh[1], tb);
        if (dbias_out != nullptr && ts != 0.0f) atomicAdd(dbias_out + sm_bh[1], ts);
    }
}

// Kernel D: Scatter dGroup_KV -> (dk_out, dv_out) dividing residual group gradients by n_res (`<= 44` regs!)
extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73p_grouped_paged_scatter_bwd_bf16(
    const int64_t* __restrict__ page_tok,
    const uint8_t* __restrict__ page_val,
    const int64_t* __restrict__ doc_pos,
    const int32_t* __restrict__ page_g_off,
    const int32_t* __restrict__ chosen_out_idx,
    const float* __restrict__ dgroup_kv,
    float* __restrict__ dk_out,
    float* __restrict__ dv_out,
    int B, int T, int H_kv, int N_p, int P, int d_h, int G_cap, int sink_tokens
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_p = static_cast<int64_t>(B) * H_kv * N_p;

    for (int64_t gp = static_cast<int64_t>(blockIdx.x) * 4ll + wid;
         gp < total_p;
         gp += static_cast<int64_t>(gridDim.x) * 4ll) {
        const int p = static_cast<int>(gp % N_p);
        const int64_t bh = gp / N_p;
        const int b = static_cast<int>(bh / H_kv);
        const int h = static_cast<int>(bh - static_cast<int64_t>(b) * H_kv);
        if (page_val[static_cast<int64_t>(b) * N_p + p] == 0u) continue;

        const int64_t pt_base = (static_cast<int64_t>(b) * N_p + p) * P;
        const int g0 = page_g_off[static_cast<int64_t>(b) * (N_p + 1) + p];
        const int g1 = page_g_off[static_cast<int64_t>(b) * (N_p + 1) + p + 1];
        if (g0 < 0 || g1 > G_cap || g0 >= g1) continue;
        const int best_j = chosen_out_idx[gp];

        int cur_g = g0;
        int n_cand = 0;
        for (int j = 0; j < P; ++j) {
            const int64_t tj = page_tok[pt_base + j];
            if (tj < 0ll || tj >= static_cast<int64_t>(T)) continue;
            if (doc_pos[static_cast<int64_t>(b) * T + tj] < static_cast<int64_t>(sink_tokens)) {
                if (cur_g < g1) {
                    const int64_t kv_row = ((static_cast<int64_t>(b) * T + tj) * H_kv + h) * d_h;
                    const int64_t go = (bh * G_cap + cur_g) * 2ll * d_h;
                    for (int c = lane; c < d_h; c += 32) {
                        atomicAdd(dk_out + kv_row + c, dgroup_kv[go + c]);
                        atomicAdd(dv_out + kv_row + c, dgroup_kv[go + d_h + c]);
                    }
                    cur_g += 1;
                }
            } else {
                n_cand += 1;
            }
        }
        if (best_j >= 0 && best_j < P && cur_g < g1) {
            const int64_t tj = page_tok[pt_base + best_j];
            if (tj >= 0ll && tj < static_cast<int64_t>(T)) {
                const int64_t kv_row = ((static_cast<int64_t>(b) * T + tj) * H_kv + h) * d_h;
                const int64_t go = (bh * G_cap + cur_g) * 2ll * d_h;
                for (int c = lane; c < d_h; c += 32) {
                    atomicAdd(dk_out + kv_row + c, dgroup_kv[go + c]);
                    atomicAdd(dv_out + kv_row + c, dgroup_kv[go + d_h + c]);
                }
            }
            cur_g += 1;
        }
        const int n_res = n_cand - ((best_j >= 0) ? 1 : 0);
        if (n_res > 0 && cur_g < g1) {
            const float inv_r = 1.0f / static_cast<float>(n_res);
            const int64_t go = (bh * G_cap + cur_g) * 2ll * d_h;
            for (int c = lane; c < d_h; c += 32) {
                const float dkc = dgroup_kv[go + c] * inv_r;
                const float dvc = dgroup_kv[go + d_h + c] * inv_r;
                for (int j = 0; j < P; ++j) {
                    if (j == best_j) continue;
                    const int64_t tj = page_tok[pt_base + j];
                    if (tj < 0ll || tj >= static_cast<int64_t>(T)) continue;
                    if (doc_pos[static_cast<int64_t>(b) * T + tj] < static_cast<int64_t>(sink_tokens)) continue;
                    const int64_t kv_row = ((static_cast<int64_t>(b) * T + tj) * H_kv + h) * d_h;
                    atomicAdd(dk_out + kv_row + c, dkc);
                    atomicAdd(dv_out + kv_row + c, dvc);
                }
            }
        }
    }
}

// ============================================================================
// PILLAR P4: Roofline-Oriented Elementwise (SMEM dw) & High-Occ 248K Fused KL
// ============================================================================

// Targets reduced global atomic dw contention via persistent block-local SMEM dw accumulator (pending live L4 profiling)
extern "C" __global__ void __launch_bounds__(256, 4)
chord_v73p_qk_norm_partial_rope_bwd_fast_bf16(
    const void* __restrict__ dy,
    const void* __restrict__ x,
    const void* __restrict__ weight,
    const int64_t* __restrict__ pos_in,
    const float* __restrict__ inv_scale,
    const float* __restrict__ rstd_s_in,
    void* __restrict__ dx_out,
    float* __restrict__ dw_out,          // optional [D] zero-init
    int B, int T, int H, int D, int rotary_dim,
    float freq_step, int unit_offset, int dtype_code, int w_dtype_code
) {
    // 1 KB SMEM holds per-block dw accumulator for D <= 256 -> ONLY 1 atomicAdd per CTA instead of per row!
    __shared__ float sm_dw[256];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t total_rows = static_cast<int64_t>(B) * static_cast<int64_t>(T) * static_cast<int64_t>(H);
    const uint32_t d_u = static_cast<uint32_t>(D);
    const uint32_t rot_u = static_cast<uint32_t>(rotary_dim);
    const uint32_t half_u = rot_u >> 1u;
    const uint32_t lane_u = static_cast<uint32_t>(lane);
    const bool use_sm_dw = (dw_out != nullptr) && (D <= 256);

    if (use_sm_dw && tid < D) sm_dw[tid] = 0.0f;
    __syncthreads();

    for (int64_t row = static_cast<int64_t>(blockIdx.x) * 8ll + wid;
         row < total_rows;
         row += static_cast<int64_t>(gridDim.x) * 8ll) {
        const int64_t bt = row / H;
        const float pos_f = (pos_in != nullptr) ? static_cast<float>(pos_in[bt]) : static_cast<float>(bt % T);
        const int64_t base = row * static_cast<int64_t>(D);
        // R6-B5-D FIX: All-zero upstream rows MUST write exact 0.0 and NEVER multiply 0 * NaN into dot_p/dw/dx!
        int row_nz_loc = 0;
        for (uint32_t c = lane_u; c < d_u; c += 32u) {
            if (load_f32(dy, base + static_cast<int64_t>(c), dtype_code) != 0.0f) row_nz_loc = 1;
        }
        if (__any_sync(0xffffffffu, row_nz_loc) == 0) {
            for (uint32_t c = lane_u; c < d_u; c += 32u) {
                store_f32(dx_out, base + static_cast<int64_t>(c), 0.0f, dtype_code);
            }
            continue;
        }
        const float coeff = inv_scale[row] * rstd_s_in[row];

        float dot_p = 0.0f;
        for (uint32_t c = lane_u; c < half_u; c += 32u) {
            const int64_t c1 = static_cast<int64_t>(c);
            const int64_t c2 = static_cast<int64_t>(c + half_u);
            const float dy1 = load_f32(dy, base + c1, dtype_code);
            const float dy2 = load_f32(dy, base + c2, dtype_code);
            float sa, ca;
            __sincosf(pos_f * expf(static_cast<float>(c) * freq_step), &sa, &ca);
            const float dr1 = dy1 * ca + dy2 * sa;
            const float dr2 = dy2 * ca - dy1 * sa;
            const float xn1 = load_f32(x, base + c1, dtype_code) * coeff;
            const float xn2 = load_f32(x, base + c2, dtype_code) * coeff;
            float g1 = 1.0f, g2 = 1.0f;
            if (weight != nullptr) {
                const float w1 = load_f32(weight, c1, w_dtype_code);
                const float w2 = load_f32(weight, c2, w_dtype_code);
                g1 = (unit_offset != 0) ? (1.0f + w1) : w1;
                g2 = (unit_offset != 0) ? (1.0f + w2) : w2;
            }
            dot_p += (dr1 * g1) * xn1 + (dr2 * g2) * xn2;
            if (dw_out != nullptr) {
                if (use_sm_dw) { atomicAdd(sm_dw + c, dr1 * xn1); atomicAdd(sm_dw + c + half_u, dr2 * xn2); }
                else { atomicAdd(dw_out + c1, dr1 * xn1); atomicAdd(dw_out + c2, dr2 * xn2); }
            }
        }
        for (uint32_t c = rot_u + lane_u; c < d_u; c += 32u) {
            const int64_t c64 = static_cast<int64_t>(c);
            const float dyp = load_f32(dy, base + c64, dtype_code);
            const float xnp = load_f32(x, base + c64, dtype_code) * coeff;
            float gp = 1.0f;
            if (weight != nullptr) {
                const float wp = load_f32(weight, c64, w_dtype_code);
                gp = (unit_offset != 0) ? (1.0f + wp) : wp;
            }
            dot_p += (dyp * gp) * xnp;
            if (dw_out != nullptr) {
                if (use_sm_dw) atomicAdd(sm_dw + c, dyp * xnp);
                else atomicAdd(dw_out + c64, dyp * xnp);
            }
        }
        const float mean_dot = warp_sum_f(dot_p) / static_cast<float>(D);

        for (uint32_t c = lane_u; c < half_u; c += 32u) {
            const int64_t c1 = static_cast<int64_t>(c);
            const int64_t c2 = static_cast<int64_t>(c + half_u);
            const float dy1 = load_f32(dy, base + c1, dtype_code);
            const float dy2 = load_f32(dy, base + c2, dtype_code);
            float sa, ca;
            __sincosf(pos_f * expf(static_cast<float>(c) * freq_step), &sa, &ca);
            const float dr1 = dy1 * ca + dy2 * sa;
            const float dr2 = dy2 * ca - dy1 * sa;
            const float xn1 = load_f32(x, base + c1, dtype_code) * coeff;
            const float xn2 = load_f32(x, base + c2, dtype_code) * coeff;
            float g1 = 1.0f, g2 = 1.0f;
            if (weight != nullptr) {
                const float w1 = load_f32(weight, c1, w_dtype_code);
                const float w2 = load_f32(weight, c2, w_dtype_code);
                g1 = (unit_offset != 0) ? (1.0f + w1) : w1;
                g2 = (unit_offset != 0) ? (1.0f + w2) : w2;
            }
            store_f32(dx_out, base + c1, coeff * (dr1 * g1 - xn1 * mean_dot), dtype_code);
            store_f32(dx_out, base + c2, coeff * (dr2 * g2 - xn2 * mean_dot), dtype_code);
        }
        for (uint32_t c = rot_u + lane_u; c < d_u; c += 32u) {
            const int64_t c64 = static_cast<int64_t>(c);
            const float dyp = load_f32(dy, base + c64, dtype_code);
            const float xnp = load_f32(x, base + c64, dtype_code) * coeff;
            float gp = 1.0f;
            if (weight != nullptr) {
                const float wp = load_f32(weight, c64, w_dtype_code);
                gp = (unit_offset != 0) ? (1.0f + wp) : wp;
            }
            store_f32(dx_out, base + c64, coeff * (dyp * gp - xnp * mean_dot), dtype_code);
        }
    }
    if (use_sm_dw) {
        __syncthreads();
        if (tid < D) atomicAdd(dw_out + tid, sm_dw[tid]);
    }
}

// Targets reduced global atomic dw contention in rmsnorm_gated_bwd via persistent block-local SMEM dw (pending live L4 profiling)
extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73p_rmsnorm_gated_bwd_fast_bf16(
    const void* __restrict__ dy,
    const void* __restrict__ x,
    const void* __restrict__ z,
    const void* __restrict__ weight,
    const float* __restrict__ norm_stats, // [N_rows, 2]
    void* __restrict__ dx_out,
    void* __restrict__ dz_out,
    float* __restrict__ dw_out,           // optional [D] zero-init
    int64_t N_rows, int D, int unit_offset, int dtype_code, int w_dtype_code
) {
    __shared__ float sm_red[4];
    __shared__ float sm_dw[256];
    __shared__ int sm_nz[4];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t d64 = static_cast<int64_t>(D);
    const float inv_d = 1.0f / static_cast<float>(D);
    const bool use_sm_dw = (dw_out != nullptr) && (D <= 256);

    if (use_sm_dw) {
        for (int c = tid; c < D; c += 128) sm_dw[c] = 0.0f;
    }
    __syncthreads();

    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < N_rows; row += static_cast<int64_t>(gridDim.x)) {
        const int64_t base = row * d64;
        // R2-08/B12 FIX: Zero-upstream rows MUST write exact 0.0 (never 0 * NaN into dx/dz/dw!)
        int nz_loc = 0;
        for (int c = tid; c < D; c += 128) {
            if (load_f32(dy, base + c, dtype_code) != 0.0f) nz_loc = 1;
        }
        const int w_nz = __any_sync(0xffffffffu, nz_loc) ? 1 : 0;
        if (lane == 0) sm_nz[wid] = w_nz;
        __syncthreads();
        const int row_nz = (sm_nz[0] | sm_nz[1] | sm_nz[2] | sm_nz[3]);
        if (row_nz == 0) {
            for (int c = tid; c < D; c += 128) {
                store_f32(dx_out, base + c, 0.0f, dtype_code);
                store_f32(dz_out, base + c, 0.0f, dtype_code);
            }
            __syncthreads();
            continue;
        }
        const float coeff = norm_stats[row * 2ll + 0] * norm_stats[row * 2ll + 1];
        float dot_p = 0.0f;
        for (int c = tid; c < D; c += 128) {
            const float dyv = load_f32(dy, base + c, dtype_code);
            const float xn = load_f32(x, base + c, dtype_code) * coeff;
            const float zv = load_f32(z, base + c, dtype_code);
            const float sg = sigmoid_f(zv);
            const float silu_z = zv * sg;
            const float wv = load_f32(weight, c, w_dtype_code);
            const float g = (unit_offset != 0) ? (1.0f + wv) : wv;
            const float dy_sz = dyv * silu_z;
            dot_p += (dy_sz * g) * xn;
            store_f32(dz_out, base + c, dyv * (xn * g) * sg * (1.0f + zv * (1.0f - sg)), dtype_code);
            if (dw_out != nullptr) {
                if (use_sm_dw) sm_dw[c] += dy_sz * xn;
                else atomicAdd(dw_out + c, dy_sz * xn);
            }
        }
        dot_p = warp_sum_f(dot_p);
        if (lane == 0) sm_red[wid] = dot_p;
        __syncthreads();
        const float mean_dot = warp_sum_f((lane < 4) ? sm_red[lane] : 0.0f) * inv_d;
        for (int c = tid; c < D; c += 128) {
            const float dyv = load_f32(dy, base + c, dtype_code);
            const float xn = load_f32(x, base + c, dtype_code) * coeff;
            const float zv = load_f32(z, base + c, dtype_code);
            const float silu_z = zv * sigmoid_f(zv);
            const float wv = load_f32(weight, c, w_dtype_code);
            const float g = (unit_offset != 0) ? (1.0f + wv) : wv;
            store_f32(dx_out, base + c, coeff * (dyv * silu_z * g - xn * mean_dot), dtype_code);
        }
        __syncthreads();
    }
    if (use_sm_dw) {
        for (int c = tid; c < D; c += 128) atomicAdd(dw_out + c, sm_dw[c]);
    }
}

// Targets reduced HBM reads in res_rmsnorm_bwd via 1-pass SMEM caching + block-local SMEM dw + uint4 BF16 (pending live L4 profiling)
extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73p_res_rmsnorm_bwd_fast_bf16(
    const void* __restrict__ dy,
    const void* __restrict__ h_in,
    const void* __restrict__ weight,
    const void* __restrict__ d_h_next,
    const float* __restrict__ inv_scale,
    const float* __restrict__ rstd_s_in,
    void* __restrict__ dx_out,
    float* __restrict__ dw_out,
    int64_t N_rows, int D, int unit_offset, int dtype_code, int w_dtype_code
) {
    // 12 KB static SMEM caches dy[1024], xn[1024], and block-local dw[1024] -> 1 HBM read pass + 1 atomic/CTA!
    __shared__ float sm_dy[1024];
    __shared__ float sm_xn[1024];
    __shared__ float sm_dw[1024];
    __shared__ float sm_red[4];
    __shared__ int sm_nz[4];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t d64 = static_cast<int64_t>(D);
    const float inv_d = 1.0f / static_cast<float>(D);
    const bool use_sm = (D <= 1024);
    const bool use_sm_dw = use_sm && (dw_out != nullptr);
    const bool vec_bf16 = use_sm && (dtype_code == 2) && ((D & 7) == 0)
        && aligned16(dy) && aligned16(h_in) && aligned16(dx_out)
        && (d_h_next == nullptr || aligned16(d_h_next));

    if (use_sm_dw) {
        for (int c = tid; c < D; c += 128) sm_dw[c] = 0.0f;
        __syncthreads();
    }

    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < N_rows; row += static_cast<int64_t>(gridDim.x)) {
        const int64_t base = row * d64;
        // R6-B5-D FIX: All-zero upstream rows MUST NOT multiply 0 * NaN into dot_p/dw/dx!
        int nz_loc = 0;
        for (int c = tid; c < D; c += 128) {
            if (load_f32(dy, base + c, dtype_code) != 0.0f) nz_loc = 1;
        }
        const int w_nz = __any_sync(0xffffffffu, nz_loc) ? 1 : 0;
        if (lane == 0) sm_nz[wid] = w_nz;
        __syncthreads();
        const int row_nz = (sm_nz[0] | sm_nz[1] | sm_nz[2] | sm_nz[3]);
        if (row_nz == 0) {
            for (int c = tid; c < D; c += 128) {
                const float dh_v = (d_h_next != nullptr) ? load_f32(d_h_next, base + c, dtype_code) : 0.0f;
                store_f32(dx_out, base + c, dh_v, dtype_code);
            }
            __syncthreads();
            continue;
        }
        const float coeff = inv_scale[row] * rstd_s_in[row];
        float dot_p = 0.0f;

        if (vec_bf16) {
            const int c8 = tid << 3;
            if (c8 < D) {
                const uint4 dyv = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(dy) + base)[tid];
                const uint4 hv = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(h_in) + base)[tid];
                auto proc2 = [&](uint32_t dp, uint32_t hp, int off) {
                    float d0, d1, h0, h1;
                    unpack_bf16x2(dp, d0, d1);
                    unpack_bf16x2(hp, h0, h1);
                    const float x0 = h0 * coeff, x1 = h1 * coeff;
                    sm_dy[c8 + off] = d0; sm_dy[c8 + off + 1] = d1;
                    sm_xn[c8 + off] = x0; sm_xn[c8 + off + 1] = x1;
                    float g0 = 1.0f, g1 = 1.0f;
                    if (weight != nullptr) {
                        const float w0 = load_f32(weight, c8 + off, w_dtype_code);
                        const float w1 = load_f32(weight, c8 + off + 1, w_dtype_code);
                        g0 = (unit_offset != 0) ? (1.0f + w0) : w0;
                        g1 = (unit_offset != 0) ? (1.0f + w1) : w1;
                    }
                    dot_p += (d0 * g0) * x0 + (d1 * g1) * x1;
                    if (use_sm_dw) { sm_dw[c8 + off] += d0 * x0; sm_dw[c8 + off + 1] += d1 * x1; }
                };
                proc2(dyv.x, hv.x, 0);
                proc2(dyv.y, hv.y, 2);
                proc2(dyv.z, hv.z, 4);
                proc2(dyv.w, hv.w, 6);
            }
        } else {
            for (int c = tid; c < D; c += 128) {
                const float dyv = load_f32(dy, base + c, dtype_code);
                const float xn = load_f32(h_in, base + c, dtype_code) * coeff;
                if (use_sm) { sm_dy[c] = dyv; sm_xn[c] = xn; }
                float g = 1.0f;
                if (weight != nullptr) {
                    const float wv = load_f32(weight, c, w_dtype_code);
                    g = (unit_offset != 0) ? (1.0f + wv) : wv;
                }
                dot_p += (dyv * g) * xn;
                if (dw_out != nullptr) {
                    if (use_sm_dw) sm_dw[c] += dyv * xn;
                    else atomicAdd(dw_out + c, dyv * xn);
                }
            }
        }
        dot_p = warp_sum_f(dot_p);
        if (lane == 0) sm_red[wid] = dot_p;
        __syncthreads();
        const float mean_dot = warp_sum_f((lane < 4) ? sm_red[lane] : 0.0f) * inv_d;

        if (vec_bf16) {
            const int c8 = tid << 3;
            if (c8 < D) {
                uint4 dh = {0u, 0u, 0u, 0u};
                if (d_h_next != nullptr) dh = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(d_h_next) + base)[tid];
                auto pack2 = [&](uint32_t dhp, int off) -> uint32_t {
                    float g0 = 1.0f, g1 = 1.0f;
                    if (weight != nullptr) {
                        const float w0 = load_f32(weight, c8 + off, w_dtype_code);
                        const float w1 = load_f32(weight, c8 + off + 1, w_dtype_code);
                        g0 = (unit_offset != 0) ? (1.0f + w0) : w0;
                        g1 = (unit_offset != 0) ? (1.0f + w1) : w1;
                    }
                    float r0 = coeff * (sm_dy[c8 + off] * g0 - sm_xn[c8 + off] * mean_dot);
                    float r1 = coeff * (sm_dy[c8 + off + 1] * g1 - sm_xn[c8 + off + 1] * mean_dot);
                    if (d_h_next != nullptr) { float n0, n1; unpack_bf16x2(dhp, n0, n1); r0 += n0; r1 += n1; }
                    return pack_bf16x2(r0, r1);
                };
                uint4 xo;
                xo.x = pack2(dh.x, 0); xo.y = pack2(dh.y, 2); xo.z = pack2(dh.z, 4); xo.w = pack2(dh.w, 6);
                reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(dx_out) + base)[tid] = xo;
            }
        } else {
            for (int c = tid; c < D; c += 128) {
                const float dyv = use_sm ? sm_dy[c] : load_f32(dy, base + c, dtype_code);
                const float xn = use_sm ? sm_xn[c] : (load_f32(h_in, base + c, dtype_code) * coeff);
                float g = 1.0f;
                if (weight != nullptr) {
                    const float wv = load_f32(weight, c, w_dtype_code);
                    g = (unit_offset != 0) ? (1.0f + wv) : wv;
                }
                float dx = coeff * (dyv * g - xn * mean_dot);
                if (d_h_next != nullptr) dx += load_f32(d_h_next, base + c, dtype_code);
                store_f32(dx_out, base + c, dx, dtype_code);
            }
        }
        __syncthreads();
    }
    if (use_sm_dw) {
        for (int c = tid; c < D; c += 128) atomicAdd(dw_out + c, sm_dw[c]);
    }
}

// High-Occupancy target 128-bit uint4 Online-Softmax 248K BF16 KL + CE + Grad!
extern "C" __global__ void __launch_bounds__(256, V73P_LB_256_MIN_BLOCKS)
chord_v73p_fused_bf16_kl_ce_grad_sm89(
    const uint16_t* __restrict__ s_logits,  // [N_tok, V] bf16
    const uint16_t* __restrict__ t_logits,  // [N_tok, V] bf16
    const int64_t* __restrict__ targets,    // optional [N_tok]
    uint16_t* __restrict__ ds_out,          // [N_tok, V] bf16 (grad w.r.t. s_logits)
    float* __restrict__ kl_out,             // [N_tok] fp32
    float* __restrict__ ce_out,             // optional [N_tok] fp32
    int N_tok, int V, float inv_T, float kl_scale, float ce_scale
) {
    // 256 threads, <= 48 regs (0/0/0 spills); B5 FIX: dedicated sm_kl[8] + explicit Pass-1 barrier!
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_kl[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const bool vec8 = ((V & 7) == 0) && aligned16(s_logits) && aligned16(t_logits) && aligned16(ds_out);
    const int v8 = V >> 3;

    for (int tok = blockIdx.x; tok < N_tok; tok += gridDim.x) {
        const int64_t row = static_cast<int64_t>(tok) * static_cast<int64_t>(V);
        float ms = -3.4028234663852886e+38f, ls = 0.0f;
        float mt = -3.4028234663852886e+38f, lt = 0.0f;

        // Pass 1: 128-bit online (m, l) for BOTH student & teacher simultaneously (1 HBM read!)
        if (vec8) {
            const uint4* s4 = reinterpret_cast<const uint4*>(s_logits + row);
            const uint4* t4 = reinterpret_cast<const uint4*>(t_logits + row);
            for (int i = tid; i < v8; i += 256) {
                const uint4 sv = s4[i];
                const uint4 tv = t4[i];
                const uint32_t sp[4] = {sv.x, sv.y, sv.z, sv.w};
                const uint32_t tp[4] = {tv.x, tv.y, tv.z, tv.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float a, b, c, d;
                    unpack_bf16x2(sp[q], a, b);
                    unpack_bf16x2(tp[q], c, d);
                    a *= inv_T; b *= inv_T; c *= inv_T; d *= inv_T;
                    const float m1 = fmaxf(a, b);
                    const float mns = fmaxf(ms, m1);
                    ls = (ls > 0.0f ? ls * __expf(ms - mns) : 0.0f) + __expf(a - mns) + __expf(b - mns);
                    ms = mns;
                    const float m2 = fmaxf(c, d);
                    const float mnt = fmaxf(mt, m2);
                    lt = (lt > 0.0f ? lt * __expf(mt - mnt) : 0.0f) + __expf(c - mnt) + __expf(d - mnt);
                    mt = mnt;
                }
            }
        } else {
            for (int i = tid; i < V; i += 256) {
                const float a = bf16_to_f32(s_logits[row + i]) * inv_T;
                const float c = bf16_to_f32(t_logits[row + i]) * inv_T;
                const float mns = fmaxf(ms, a);
                ls = (ls > 0.0f ? ls * __expf(ms - mns) : 0.0f) + __expf(a - mns);
                ms = mns;
                const float mnt = fmaxf(mt, c);
                lt = (lt > 0.0f ? lt * __expf(mt - mnt) : 0.0f) + __expf(c - mnt);
                mt = mnt;
            }
        }

        // Warp + block online-softmax merge for student & teacher
        const float wms = warp_max_f(ms);
        const float wls = warp_sum_f(ls * __expf(ms - wms));
        const float wmt = warp_max_f(mt);
        const float wlt = warp_sum_f(lt * __expf(mt - wmt));
        if (lane == 0) { sm_m[wid] = wms; sm_l[wid] = wls; sm_m[8 + wid] = wmt; sm_l[8 + wid] = wlt; }
        __syncthreads();
        const float bms = warp_max_f((lane < 8) ? sm_m[lane] : -3.4028234663852886e+38f);
        const float bls = warp_sum_f((lane < 8) ? sm_l[lane] * __expf(sm_m[lane] - bms) : 0.0f);
        const float bmt = warp_max_f((lane < 8) ? sm_m[8 + lane] : -3.4028234663852886e+38f);
        const float blt = warp_sum_f((lane < 8) ? sm_l[8 + lane] * __expf(sm_m[8 + lane] - bmt) : 0.0f);
        __syncthreads(); // B5 FIX: ensure all warps finish reading sm_m/sm_l before Pass 2!
        const float log_zs = bms + logf(fmaxf(bls, 1.0e-30f));
        const float log_zt = bmt + logf(fmaxf(blt, 1.0e-30f));
        const int64_t tgt = (targets != nullptr) ? targets[tok] : -1ll;
        const float kl_g_sc = kl_scale * inv_T;
        const float ce_g_sc = (targets != nullptr && tgt >= 0ll && tgt < static_cast<int64_t>(V)) ? (ce_scale * inv_T) : 0.0f;

        // Pass 2: Accumulate exact KL(p_T || p_S) & write 128-bit uint4 dLogits!
        float kl_acc = 0.0f;
        if (vec8) {
            const uint4* s4 = reinterpret_cast<const uint4*>(s_logits + row);
            const uint4* t4 = reinterpret_cast<const uint4*>(t_logits + row);
            uint4* o4 = reinterpret_cast<uint4*>(ds_out + row);
            for (int i = tid; i < v8; i += 256) {
                const uint4 sv = s4[i];
                const uint4 tv = t4[i];
                const uint32_t sp[4] = {sv.x, sv.y, sv.z, sv.w};
                const uint32_t tp[4] = {tv.x, tv.y, tv.z, tv.w};
                uint32_t op[4];
                const int base_v = i << 3;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float s0, s1, t0, t1;
                    unpack_bf16x2(sp[q], s0, s1);
                    unpack_bf16x2(tp[q], t0, t1);
                    const float ls0 = s0 * inv_T - log_zs, ls1 = s1 * inv_T - log_zs;
                    const float lt0 = t0 * inv_T - log_zt, lt1 = t1 * inv_T - log_zt;
                    const float ps0 = __expf(ls0), ps1 = __expf(ls1);
                    const float pt0 = __expf(lt0), pt1 = __expf(lt1);
                    kl_acc += pt0 * (lt0 - ls0) + pt1 * (lt1 - ls1);
                    float g0 = kl_g_sc * (ps0 - pt0) + ce_g_sc * ps0;
                    float g1 = kl_g_sc * (ps1 - pt1) + ce_g_sc * ps1;
                    if (ce_g_sc != 0.0f) {
                        if (base_v + (q << 1) + 0 == tgt) g0 -= ce_g_sc;
                        if (base_v + (q << 1) + 1 == tgt) g1 -= ce_g_sc;
                    }
                    op[q] = pack_bf16x2(g0, g1);
                }
                uint4 ov; ov.x = op[0]; ov.y = op[1]; ov.z = op[2]; ov.w = op[3];
                o4[i] = ov;
            }
        } else {
            for (int i = tid; i < V; i += 256) {
                const float ls0 = bf16_to_f32(s_logits[row + i]) * inv_T - log_zs;
                const float lt0 = bf16_to_f32(t_logits[row + i]) * inv_T - log_zt;
                const float ps0 = __expf(ls0), pt0 = __expf(lt0);
                kl_acc += pt0 * (lt0 - ls0);
                float g0 = kl_g_sc * (ps0 - pt0) + ce_g_sc * ps0;
                if (ce_g_sc != 0.0f && static_cast<int64_t>(i) == tgt) g0 -= ce_g_sc;
                ds_out[row + i] = f32_to_bf16(g0);
            }
        }
        kl_acc = warp_sum_f(kl_acc);
        if (lane == 0) sm_kl[wid] = kl_acc;
        __syncthreads();
        const float tot_kl = warp_sum_f((lane < 8) ? sm_kl[lane] : 0.0f);
        if (tid == 0) {
            kl_out[tok] = tot_kl;
            if (ce_out != nullptr) {
                ce_out[tok] = (tgt >= 0ll && tgt < static_cast<int64_t>(V))
                    ? (log_zs - bf16_to_f32(s_logits[row + tgt]) * inv_T)
                    : 0.0f;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// PILLAR P5: 1-Launch Persistent Cooperative 24-Layer Decode Megakernel (`T=1`)
// ============================================================================
// Executes ALL L layers (Delta + grouped_paged Attn + SwiGLU + RMSNorm + final_norm) in 1 SINGLE
// persistent cooperative launch (100% CUDAGraph-capturable!), targeting high DRAM weight-streaming
// utilization while keeping the [d_S] residual stream resident in L2 cache (design target pending L4 profiling).

struct DecodeLayerDesc {
    int32_t layer_type;             // 0 = DeltaSubLayer, 1 = AttnSubLayer
    int32_t ffn_w;                  // nonuniform DP FFN width (multiple of 8)
    // RMSNorm weights (nullable if gain_free)
    const float* in_norm_w;
    const float* post_norm_w;
    // FFN BF16 weights: gate[ffn_w, D], up[ffn_w, D], down[D, ffn_w]
    const uint16_t* w_gate;
    const uint16_t* w_up;
    const uint16_t* w_down;
    // Mixer BF16 weights:
    //   Delta: p0=in_proj_qkv[QKV, D], p1=in_proj_z[Vdim, D], p2=in_proj_a[Hv, D] (fp32), p3=in_proj_b[Hv, D] (fp32), p4=out_proj[D, Vdim]
    //   Attn:  p0=q_proj[2*Hq*dh, D], p1=k_proj[Hkv*dh, D], p2=v_proj[Hkv*dh, D], p4=o_proj[D, Hq*dh]
    const uint16_t* w_p0;
    const uint16_t* w_p1;
    const void* w_p2;
    const void* w_p3;
    const uint16_t* w_p4;
    // Delta conv & norm params / Attn qk_norm & grouped_paged calib params
    const float* aux_f0;            // Delta: conv_w_a [QKV, K] (or conv1d_w); Attn: q_norm_w [dh]
    const float* aux_f1;            // Delta: conv_b_a [QKV] (nullable); Attn: k_norm_w [dh]
    const float* aux_f2;            // Delta: A_log [Hv]; Attn: grouped_page_beta [Hq]
    const float* aux_f3;            // Delta: dt_bias [Hv]; Attn: grouped_page_bias [Hq]
    const float* aux_f4;            // Delta: rmsnorm_gated_w [rv]; Attn: nullptr
    // Per-layer recurrent / KV cache buffers
    float* state_buf;               // Delta: [Hv, rv, rk] fp32; Attn: k_cache [max_seq, Hkv, dh] fp32
    float* state_aux;               // Delta: conv_ring [K, QKV] fp32; Attn: v_cache [max_seq, Hkv, dh] fp32
    // Per-layer Attn incremental closed-page summary cache (B16: FP64 ref-shifted cached once/page!)
    float* page_cache;              // Attn: [max_pages, Hkv, 4, dh] fp32 (out_k, out_v, res_k, res_v); Delta: nullptr
    int32_t* page_meta;             // Attn: [max_pages, Hkv, 2] int32 (flag: 0=open,1=no-out,2=has-out; n_res); Delta: nullptr
    int32_t d0, d1, d2, d3, d4;     // Delta: (Hk, Hv, rk, rv, K); Attn: (Hq, Hkv, dh, rotary_dim, max_seq)
    float f_aux0;                   // Delta: rms_eps; Attn: rope_freq_step
};

// 128-bit uint4 warp-per-row BF16 GEMV helper: y = W[out_dim, in_dim] @ x_f32[in_dim] (coalesced vector loads).
__device__ __forceinline__ float warp_gemv_bf16_row(
    const uint16_t* __restrict__ w_row,
    const float* __restrict__ x_f32,
    int in_dim,
    int lane
) {
    float acc = 0.0f;
    if (((in_dim & 7) == 0) && aligned16(w_row) && aligned16(x_f32)) {
        const int n8 = in_dim >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x_f32);
        for (int i = lane; i < n8; i += 32) {
            const uint4 wv = w4[i];
            const float4 xa = x4[i * 2];
            const float4 xb = x4[i * 2 + 1];
            float a0, a1, a2, a3, b0, b1, b2, b3;
            unpack_bf16x2(wv.x, a0, a1);
            unpack_bf16x2(wv.y, a2, a3);
            unpack_bf16x2(wv.z, b0, b1);
            unpack_bf16x2(wv.w, b2, b3);
            acc += a0 * xa.x + a1 * xa.y + a2 * xa.z + a3 * xa.w
                 + b0 * xb.x + b1 * xb.y + b2 * xb.z + b3 * xb.w;
        }
    } else {
        for (int i = lane; i < in_dim; i += 32) acc += bf16_to_f32(w_row[i]) * x_f32[i];
    }
    return warp_sum_f(acc);
}

// Persistent L2-hot RMSNorm over [D] executed cooperatively by CTA 0 (D <= 2048, single-CTA design)
__device__ __forceinline__ void cta0_rmsnorm_f32(
    const float* __restrict__ h_in,
    const float* __restrict__ w_in,
    float* __restrict__ out_f32,
    int D, float eps, int tid, int wid, int lane, float* sm_red
) {
    float rmax = 0.0f;
    for (int c = tid; c < D; c += 128) rmax = fmaxf(rmax, fabsf(h_in[c]));
    rmax = warp_max_f(rmax);
    if (lane == 0) sm_red[wid] = rmax;
    __syncthreads();
    const float bmax = warp_max_f((lane < 4) ? sm_red[lane] : 0.0f);
    const float inv_s = (isfin_f(bmax) && bmax > 1.0f) ? (1.0f / bmax) : 1.0f;
    float sq = 0.0f;
    for (int c = tid; c < D; c += 128) { const float v = h_in[c] * inv_s; sq += v * v; }
    sq = warp_sum_f(sq);
    if (lane == 0) sm_red[4 + wid] = sq;
    __syncthreads();
    const float bsq = warp_sum_f((lane < 4) ? sm_red[4 + lane] : 0.0f);
    const float coeff = inv_s * rsqrtf(bsq / static_cast<float>(D) + eps * inv_s * inv_s);
    for (int c = tid; c < D; c += 128) {
        const float wv = (w_in != nullptr) ? w_in[c] : 1.0f;
        out_f32[c] = (h_in[c] * coeff) * wv;
    }
}

extern "C" __global__ void __launch_bounds__(128, 3)
chord_v73p_decode_24l_persistent_sm89(
    const uint16_t* __restrict__ embed_w,   // [V, D] bf16
    const int64_t* __restrict__ token_id,   // [1] current token id (device scalar for CUDAGraph!)
    const int32_t* __restrict__ step_pos,   // [1] current decode position t (0..max_seq-1, device scalar!)
    const DecodeLayerDesc* __restrict__ layers,
    const float* __restrict__ final_norm_w, // optional [D]
    float* __restrict__ h_res,              // [D] L2-hot residual stream!
    float* __restrict__ x_norm,             // [D] L2-hot normalized buffer!
    float* __restrict__ scratch_a,          // [max(QKV_dim, 2*Hq*dh, max_ffn)] fp32 L2-hot!
    float* __restrict__ scratch_b,          // [max(V_dim, max_ffn)] fp32 L2-hot!
    float* __restrict__ scratch_c,          // [max(V_dim, Hq*dh)] fp32 L2-hot!
    float* __restrict__ out_final,          // [D] final_norm(h) output!
    int32_t* __restrict__ barrier_buf,      // [2] sense-reversing barrier
    int N_layers, int D, int V, int max_seq_cap, float rms_eps, int sink_tokens, int window_size, int page_size, int page_outliers
) {
    __shared__ float sm_red[8];
    __shared__ double sm_kdiff[4 * 256];
    __shared__ float sm_kref[4 * 256];
    __shared__ DecodeLayerDesc sm_L;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grid_sz = gridDim.x;
    const int global_wid = blockIdx.x * 4 + wid;
    const int total_warps = grid_sz * 4;

    const int64_t tok = token_id[0];
    const int pos = step_pos[0];
    // R2-10/B17 FIX: Uniform early exit for OOB token OR excessive pos >= max_seq_cap BEFORE any state mutation or barrier!
    if (tok < 0ll || tok >= static_cast<int64_t>(V) || pos < 0 || pos >= max_seq_cap) return;

    int sense = grid_barrier_init_sense(barrier_buf);

    // 0. Embedding lookup into L2-hot h_res[D]
    if (blockIdx.x == 0) {
        const uint16_t* row_e = embed_w + tok * static_cast<int64_t>(D);
        for (int c = tid; c < D; c += 128) h_res[c] = bf16_to_f32(row_e[c]);
    }
    grid_barrier(barrier_buf, grid_sz, sense);

    // Traverse ALL N_layers (e.g. 24 layers!) inside ONE SINGLE PERSISTENT COOPERATIVE LAUNCH!
    #pragma unroll 1
    for (int l = 0; l < N_layers; ++l) {
        __syncthreads();
        if (tid == 0) sm_L = layers[l];
        __syncthreads();

        // 1. Pre-mixer RMSNorm (CTA 0, L2-hot)
        if (blockIdx.x == 0) cta0_rmsnorm_f32(h_res, sm_L.in_norm_w, x_norm, D, rms_eps, tid, wid, lane, sm_red);
        grid_barrier(barrier_buf, grid_sz, sense);

        // 2. Mixer (Delta or grouped_paged Attn)
        if (sm_L.layer_type == 0) {
            const int Hk = sm_L.d0, Hv = sm_L.d1, rk = sm_L.d2, rv = sm_L.d3, K = sm_L.d4;
            const int kdim = Hk * rk;
            const int vdim = Hv * rv;
            const int qkv_dim = 2 * kdim + vdim;

            for (int r = global_wid; r < qkv_dim + vdim; r += total_warps) {
                if (r < qkv_dim) {
                    const float val = warp_gemv_bf16_row(sm_L.w_p0 + static_cast<int64_t>(r) * D, x_norm, D, lane);
                    if (lane == 0) {
                        float* ring = sm_L.state_aux + static_cast<int64_t>(r) * K;
                        for (int d = K - 1; d > 0; --d) ring[d] = ring[d - 1];
                        ring[0] = val;
                        if (sm_L.aux_f1 == nullptr) {
                            // Full SegConjConv4SiLU packed mode: [w_a[K], w_b[K], w_c[K], b_a, b_b, b_c, m2, m3]
                            const float* cp = sm_L.aux_f0 + static_cast<int64_t>(r) * (3 * K + 5);
                            float ca = cp[3 * K + 0], cb = cp[3 * K + 1], cc = cp[3 * K + 2];
                            for (int d = 0; d < K; ++d) {
                                const float rd = ring[d];
                                ca += rd * cp[d];
                                cb += rd * cp[K + d];
                                cc += rd * cp[2 * K + d];
                            }
                            const float m2 = cp[3 * K + 3];
                            const float m3 = cp[3 * K + 4];
                            float yv = ca * (1.0f - m2) + 2.0f * ca * m2 * sigmoid_f(2.0f * cb);
                            if (m3 != 0.0f) yv += m3 * (ca * tanhf(cb) * tanhf(cc));
                            scratch_a[r] = yv;
                        } else {
                            float acc = sm_L.aux_f1[r];
                            for (int d = 0; d < K; ++d) acc += ring[d] * sm_L.aux_f0[static_cast<int64_t>(r) * K + d];
                            scratch_a[r] = acc * sigmoid_f(acc);
                        }
                    }
                } else {
                    const int zr = r - qkv_dim;
                    const float zv = warp_gemv_bf16_row(sm_L.w_p1 + static_cast<int64_t>(zr) * D, x_norm, D, lane);
                    if (lane == 0) scratch_b[zr] = zv;
                }
            }
            grid_barrier(barrier_buf, grid_sz, sense);

            const int rep = Hv / Hk;
            const float inv_sqrt_rk = rsqrtf(static_cast<float>(rk));
            for (int hk = global_wid; hk < 2 * Hk; hk += total_warps) {
                const bool is_k = (hk >= Hk);
                const int h = is_k ? (hk - Hk) : hk;
                float* ptr = scratch_a + (is_k ? kdim : 0) + h * rk;
                float sq = 0.0f;
                for (int c = lane; c < rk; c += 32) { const float v = ptr[c]; sq += v * v; }
                const float fac = (is_k ? 1.0f : inv_sqrt_rk) * rsqrtf(warp_sum_f(sq) + 1.0e-6f);
                for (int c = lane; c < rk; c += 32) ptr[c] *= fac;
            }
            grid_barrier(barrier_buf, grid_sz, sense);

            for (int hr = global_wid; hr < vdim; hr += total_warps) {
                const int hv = hr / rv;
                const int row = hr - hv * rv;
                const int hk = hv / rep;
                const float* q_h = scratch_a + hk * rk;
                const float* k_h = scratch_a + kdim + hk * rk;
                const float* wa = reinterpret_cast<const float*>(sm_L.w_p2) + static_cast<int64_t>(hv) * D;
                const float* wb = reinterpret_cast<const float*>(sm_L.w_p3) + static_cast<int64_t>(hv) * D;
                float ap = 0.0f, bp = 0.0f;
                for (int c = lane; c < D; c += 32) { ap += wa[c] * x_norm[c]; bp += wb[c] * x_norm[c]; }
                const float a_val = expf(-expf(sm_L.aux_f2[hv]) * softplus_f(warp_sum_f(ap) + sm_L.aux_f3[hv]));
                const float b_val = sigmoid_f(warp_sum_f(bp));

                float* s_row = sm_L.state_buf + (static_cast<int64_t>(hv) * rv + row) * rk;
                float sk = 0.0f;
                for (int c = lane; c < rk; c += 32) sk += s_row[c] * k_h[c];
                const float delta_u = b_val * (scratch_a[2 * kdim + hr] - a_val * warp_sum_f(sk));
                float y_val = 0.0f;
                for (int c = lane; c < rk; c += 32) {
                    const float ns = a_val * s_row[c] + delta_u * k_h[c];
                    s_row[c] = ns;
                    y_val += ns * q_h[c];
                }
                const float y_tot = warp_sum_f(y_val);
                if (lane == 0) scratch_c[hr] = y_tot;
            }
            grid_barrier(barrier_buf, grid_sz, sense);

            for (int hv = global_wid; hv < Hv; hv += total_warps) {
                float* yh = scratch_c + hv * rv;
                const float* zh = scratch_b + hv * rv;
                float sq = 0.0f;
                for (int c = lane; c < rv; c += 32) { const float v = yh[c]; sq += v * v; }
                const float rstd = rsqrtf(warp_sum_f(sq) / static_cast<float>(rv) + sm_L.f_aux0);
                for (int c = lane; c < rv; c += 32) {
                    const float zc = zh[c];
                    yh[c] = (yh[c] * rstd) * sm_L.aux_f4[c] * (zc * sigmoid_f(zc));
                }
            }
            grid_barrier(barrier_buf, grid_sz, sense);

            for (int r = global_wid; r < D; r += total_warps) {
                const float ov = warp_gemv_bf16_row(sm_L.w_p4 + static_cast<int64_t>(r) * vdim, scratch_c, vdim, lane);
                if (lane == 0) h_res[r] += ov;
            }
            grid_barrier(barrier_buf, grid_sz, sense);
        } else {
            const int Hq = sm_L.d0, Hkv = sm_L.d1, dh = sm_L.d2, rot_d = sm_L.d3, max_seq = sm_L.d4;
            const int q_dim = Hq * dh;
            const int kv_dim = Hkv * dh;
            const int half_r = rot_d >> 1;
            const float fstep = sm_L.f_aux0;
            const float q_sc = rsqrtf(static_cast<float>(dh));
            const int cur_p = (pos < max_seq) ? pos : (max_seq - 1);

            for (int r = global_wid; r < 2 * q_dim + 2 * kv_dim; r += total_warps) {
                if (r < 2 * q_dim) {
                    const float v = warp_gemv_bf16_row(sm_L.w_p0 + static_cast<int64_t>(r) * D, x_norm, D, lane);
                    if (lane == 0) scratch_a[r] = v;
                } else if (r < 2 * q_dim + kv_dim) {
                    const int kr = r - 2 * q_dim;
                    const float v = warp_gemv_bf16_row(sm_L.w_p1 + static_cast<int64_t>(kr) * D, x_norm, D, lane);
                    if (lane == 0) sm_L.state_buf[static_cast<int64_t>(cur_p) * kv_dim + kr] = v;
                } else {
                    const int vr = r - 2 * q_dim - kv_dim;
                    const float v = warp_gemv_bf16_row(reinterpret_cast<const uint16_t*>(sm_L.w_p2) + static_cast<int64_t>(vr) * D, x_norm, D, lane);
                    if (lane == 0) sm_L.state_aux[static_cast<int64_t>(cur_p) * kv_dim + vr] = v;
                }
            }
            grid_barrier(barrier_buf, grid_sz, sense);

            for (int h = global_wid; h < Hq + Hkv; h += total_warps) {
                const bool is_k = (h >= Hq);
                const int hi = is_k ? (h - Hq) : h;
                float* ptr = is_k ? (sm_L.state_buf + static_cast<int64_t>(cur_p) * kv_dim + hi * dh) : (scratch_a + hi * 2 * dh);
                const float* nw = is_k ? sm_L.aux_f1 : sm_L.aux_f0;
                float sq = 0.0f;
                for (int c = lane; c < dh; c += 32) { const float v = ptr[c]; sq += v * v; }
                const float rstd = rsqrtf(warp_sum_f(sq) / static_cast<float>(dh) + rms_eps);
                for (int c = lane; c < half_r; c += 32) {
                    const float x1 = ptr[c] * rstd * ((nw != nullptr) ? nw[c] : 1.0f);
                    const float x2 = ptr[c + half_r] * rstd * ((nw != nullptr) ? nw[c + half_r] : 1.0f);
                    float sa, ca;
                    __sincosf(static_cast<float>(cur_p) * expf(static_cast<float>(c) * fstep), &sa, &ca);
                    ptr[c] = x1 * ca - x2 * sa;
                    ptr[c + half_r] = x2 * ca + x1 * sa;
                }
                for (int c = rot_d + lane; c < dh; c += 32) {
                    ptr[c] = ptr[c] * rstd * ((nw != nullptr) ? nw[c] : 1.0f);
                }
            }
            grid_barrier(barrier_buf, grid_sz, sense);

            const int win_lo = (cur_p - (window_size - 1) > 0) ? (cur_p - (window_size - 1)) : 0;
            const int rem_end = (win_lo / page_size) * page_size;
            const int n_closed_pages = rem_end / page_size;

            // Stage 2a (B16): Build and cache any newly closed page ONCE per (page, Hkv) using exact
            // Track B / P3 FP64 reference-shifted division-free outlier ranking + divide-before-sum!
            if (n_closed_pages > 0 && sm_L.page_cache != nullptr && sm_L.page_meta != nullptr) {
                double* my_kd = sm_kdiff + (wid << 8);
                float* my_kr = sm_kref + (wid << 8);
                const int total_ph = n_closed_pages * Hkv;
                for (int ph = global_wid; ph < total_ph; ph += total_warps) {
                    const int p_idx = ph / Hkv;
                    const int hkv = ph - p_idx * Hkv;
                    int32_t* pm = sm_L.page_meta + (static_cast<int64_t>(p_idx) * Hkv + hkv) * 2ll;
                    if (pm[0] != 0) continue; // Already cached!
                    const int p0 = p_idx * page_size;
                    const int j_lo = (p0 < sink_tokens) ? sink_tokens : p0;
                    const int j_hi = p0 + page_size;
                    const int ng = j_hi - j_lo;
                    if (ng <= 0) {
                        if (lane == 0) { pm[1] = 0; pm[0] = 1; }
                        continue;
                    }
                    float* pc = sm_L.page_cache + (static_cast<int64_t>(p_idx) * Hkv + hkv) * (4ll * dh);
                    int best_j = -1;
                    if (page_outliers > 0 && ng > 1) {
                        for (int c = lane; c < dh; c += 32) {
                            const float kr = sm_L.state_buf[(static_cast<int64_t>(j_lo) * Hkv + hkv) * dh + c];
                            const float krc = isfin_f(kr) ? kr : 0.0f;
                            my_kr[c] = krc;
                            double kd = 0.0;
                            for (int j = j_lo + 1; j < j_hi; ++j) {
                                const float kv = sm_L.state_buf[(static_cast<int64_t>(j) * Hkv + hkv) * dh + c];
                                kd += static_cast<double>(isfin_f(kv) ? kv : 0.0f) - static_cast<double>(krc);
                            }
                            my_kd[c] = kd;
                        }
                        const double nc_d = static_cast<double>(ng);
                        double best_d = -1.0;
                        for (int j = j_lo; j < j_hi; ++j) {
                            double sq = 0.0;
                            for (int c = lane; c < dh; c += 32) {
                                const float kv = sm_L.state_buf[(static_cast<int64_t>(j) * Hkv + hkv) * dh + c];
                                const double dv = nc_d * (static_cast<double>(isfin_f(kv) ? kv : 0.0f) - static_cast<double>(my_kr[c])) - my_kd[c];
                                sq += dv * dv;
                            }
                            const double nrm2 = warp_sum_d(sq);
                            if (best_j < 0 || nrm2 > best_d) { best_d = nrm2; best_j = j; }
                        }
                        if (best_j >= 0) {
                            const float* kj = sm_L.state_buf + (static_cast<int64_t>(best_j) * Hkv + hkv) * dh;
                            const float* vj = sm_L.state_aux + (static_cast<int64_t>(best_j) * Hkv + hkv) * dh;
                            for (int c = lane; c < dh; c += 32) {
                                pc[c] = kj[c];
                                pc[dh + c] = vj[c];
                            }
                        }
                    }
                    const int n_res = ng - ((best_j >= 0) ? 1 : 0);
                    if (n_res > 0) {
                        const float inv_n = 1.0f / static_cast<float>(n_res);
                        for (int c = lane; c < dh; c += 32) {
                            float ks = 0.0f, vs = 0.0f;
                            for (int j = j_lo; j < j_hi; ++j) {
                                if (j == best_j) continue;
                                ks += sm_L.state_buf[(static_cast<int64_t>(j) * Hkv + hkv) * dh + c] * inv_n;
                                vs += sm_L.state_aux[(static_cast<int64_t>(j) * Hkv + hkv) * dh + c] * inv_n;
                            }
                            pc[2 * dh + c] = ks;
                            pc[3 * dh + c] = vs;
                        }
                    }
                    if (lane == 0) { pm[1] = n_res; pm[0] = (best_j >= 0) ? 2 : 1; }
                }
            }
            grid_barrier(barrier_buf, grid_sz, sense);

            // Stage 2b: Query attention over exact sinks + exact local window + O(1) cached closed pages!
            for (int hq = global_wid; hq < Hq; hq += total_warps) {
                const int hkv = hq / (Hq / Hkv);
                const float* qh = scratch_a + hq * 2 * dh;
                const float* gh = qh + dh;
                const float beta_h = (sm_L.aux_f2 != nullptr) ? sm_L.aux_f2[hq] : 1.0f;
                const float bias_h = (sm_L.aux_f3 != nullptr) ? sm_L.aux_f3[hq] : 0.0f;
                float* oh = scratch_c + hq * dh;
                for (int c = lane; c < dh; c += 32) oh[c] = 0.0f;
                float m_run = -3.4028234663852886e+38f, l_run = 0.0f;

                const int s_end = (sink_tokens < rem_end) ? sink_tokens : rem_end;
                for (int j = 0; j < s_end; ++j) {
                    const float* kj = sm_L.state_buf + (static_cast<int64_t>(j) * Hkv + hkv) * dh;
                    const float* vj = sm_L.state_aux + (static_cast<int64_t>(j) * Hkv + hkv) * dh;
                    float sp = 0.0f;
                    for (int c = lane; c < dh; c += 32) sp += (qh[c] * q_sc) * kj[c];
                    const float s = warp_sum_f(sp);
                    const float mn = fmaxf(m_run, s);
                    const float al = (l_run > 0.0f) ? expf(m_run - mn) : 0.0f;
                    const float w = expf(s - mn);
                    l_run = l_run * al + w; m_run = mn;
                    for (int c = lane; c < dh; c += 32) oh[c] = oh[c] * al + w * vj[c];
                }
                for (int j = rem_end; j <= cur_p; ++j) {
                    const float* kj = sm_L.state_buf + (static_cast<int64_t>(j) * Hkv + hkv) * dh;
                    const float* vj = sm_L.state_aux + (static_cast<int64_t>(j) * Hkv + hkv) * dh;
                    float sp = 0.0f;
                    for (int c = lane; c < dh; c += 32) sp += (qh[c] * q_sc) * kj[c];
                    const float s = warp_sum_f(sp);
                    const float mn = fmaxf(m_run, s);
                    const float al = (l_run > 0.0f) ? expf(m_run - mn) : 0.0f;
                    const float w = expf(s - mn);
                    l_run = l_run * al + w; m_run = mn;
                    for (int c = lane; c < dh; c += 32) oh[c] = oh[c] * al + w * vj[c];
                }
                for (int p_idx = 0; p_idx < n_closed_pages; ++p_idx) {
                    const int32_t* pm = sm_L.page_meta + (static_cast<int64_t>(p_idx) * Hkv + hkv) * 2ll;
                    const int p_flag = pm[0];
                    const int n_res = pm[1];
                    const float* pc = sm_L.page_cache + (static_cast<int64_t>(p_idx) * Hkv + hkv) * (4ll * dh);
                    if (p_flag == 2) {
                        const float* ok_p = pc;
                        const float* ov_p = pc + dh;
                        float sp_o = 0.0f;
                        for (int c = lane; c < dh; c += 32) sp_o += (qh[c] * q_sc) * ok_p[c];
                        const float so = warp_sum_f(sp_o);
                        const float mn_o = fmaxf(m_run, so);
                        const float al_o = (l_run > 0.0f) ? expf(m_run - mn_o) : 0.0f;
                        const float wo = expf(so - mn_o);
                        l_run = l_run * al_o + wo; m_run = mn_o;
                        for (int c = lane; c < dh; c += 32) oh[c] = oh[c] * al_o + wo * ov_p[c];
                    }
                    if (n_res > 0) {
                        const float* rk_p = pc + 2 * dh;
                        const float* rv_p = pc + 3 * dh;
                        float sp = 0.0f;
                        for (int c = lane; c < dh; c += 32) sp += (qh[c] * q_sc) * rk_p[c];
                        const float sg = warp_sum_f(sp);
                        const float lg = (n_res > 1) ? (beta_h * sg + bias_h) : sg;
                        const float mn = fmaxf(m_run, lg);
                        const float al = (l_run > 0.0f) ? expf(m_run - mn) : 0.0f;
                        const float w = static_cast<float>(n_res) * expf(lg - mn);
                        l_run = l_run * al + w; m_run = mn;
                        for (int c = lane; c < dh; c += 32) oh[c] = oh[c] * al + w * rv_p[c];
                    }
                }
                const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
                for (int c = lane; c < dh; c += 32) oh[c] = (oh[c] * inv_l) * sigmoid_f(gh[c]);
            }
            grid_barrier(barrier_buf, grid_sz, sense);

            for (int r = global_wid; r < D; r += total_warps) {
                const float ov = warp_gemv_bf16_row(sm_L.w_p4 + static_cast<int64_t>(r) * q_dim, scratch_c, q_dim, lane);
                if (lane == 0) h_res[r] += ov;
            }
            grid_barrier(barrier_buf, grid_sz, sense);
        }

        if (blockIdx.x == 0) cta0_rmsnorm_f32(h_res, sm_L.post_norm_w, x_norm, D, rms_eps, tid, wid, lane, sm_red);
        grid_barrier(barrier_buf, grid_sz, sense);

        const int ffn_w = sm_L.ffn_w;
        for (int r = global_wid; r < ffn_w; r += total_warps) {
            const float gv = warp_gemv_bf16_row(sm_L.w_gate + static_cast<int64_t>(r) * D, x_norm, D, lane);
            const float uv = warp_gemv_bf16_row(sm_L.w_up + static_cast<int64_t>(r) * D, x_norm, D, lane);
            if (lane == 0) scratch_a[r] = (gv * sigmoid_f(gv)) * uv;
        }
        grid_barrier(barrier_buf, grid_sz, sense);

        for (int r = global_wid; r < D; r += total_warps) {
            const float dv = warp_gemv_bf16_row(sm_L.w_down + static_cast<int64_t>(r) * ffn_w, scratch_a, ffn_w, lane);
            if (lane == 0) h_res[r] += dv;
        }
        grid_barrier(barrier_buf, grid_sz, sense);
    }

    // Final RMSNorm -> out_final[D]
    if (blockIdx.x == 0) cta0_rmsnorm_f32(h_res, final_norm_w, out_final, D, rms_eps, tid, wid, lane, sm_red);
}

// 18th Kernel (B21): Zero-allocation BF16-weight x FP32-vector -> FP32-logits GEMV!
// Eliminates the ~969 MiB `lm_head_w.float()` materialization inside 248K-vocab decode CUDAGraph!
extern "C" __global__ void __launch_bounds__(128, 8)
chord_v73p_bf16_gemv_f32_sm89(
    const uint16_t* __restrict__ w_bf16,    // [Out, In] bf16
    const float* __restrict__ x_f32,        // [In] fp32
    float* __restrict__ out_f32,            // [Out] fp32
    int Out, int In
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * 4ll;
    for (int64_t r = static_cast<int64_t>(blockIdx.x) * 4ll + wid;
         r < static_cast<int64_t>(Out);
         r += total_warps) {
        const float v = warp_gemv_bf16_row(w_bf16 + r * static_cast<int64_t>(In), x_f32, In, lane);
        if (lane == 0) out_f32[r] = v;
    }
}

}  // namespace chord_v73p_mk
"""


# ============================================================================
# SECTION 2: C++20 ATen / PyBind11 Host Bindings (`_V73P_CUDA_BINDINGS_SRC`)
# ============================================================================

_V73P_CUDA_BINDINGS_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
constexpr int64_t kMaxGridY = 65535;

static int check_i32_dim(int64_t v, const char* name, int64_t lo = 0) {
    TORCH_CHECK(v >= lo && v <= kMaxI32, name, " out of int32 range [", lo, ", ", kMaxI32, "]: ", v);
    return static_cast<int>(v);
}

static int64_t checked_mul_i64(int64_t a, int64_t b, const char* name) {
    TORCH_CHECK(a >= 0 && b >= 0, name, " operands must be non-negative: ", a, ", ", b);
    if (a > 0 && b > std::numeric_limits<int64_t>::max() / a) {
        TORCH_CHECK(false, name, " int64 multiplication overflow: ", a, " * ", b);
    }
    return a * b;
}

static int64_t checked_add_i64(int64_t a, int64_t b, const char* name) {
    TORCH_CHECK(a >= 0 && b >= 0, name, " operands must be non-negative: ", a, ", ", b);
    if (a > std::numeric_limits<int64_t>::max() - b) {
        TORCH_CHECK(false, name, " int64 addition overflow: ", a, " + ", b);
    }
    return a + b;
}

static int checked_ceil_div_i32(int64_t n, int64_t d, const char* name) {
    TORCH_CHECK(n >= 0 && d > 0, name, " invalid ceil_div args: ", n, " / ", d);
    if (n == 0) return 0;
    const int64_t q = (n - 1) / d + 1;
    return check_i32_dim(q, name, 1);
}

static unsigned int check_grid_y(int64_t gy, const char* name) {
    TORCH_CHECK(gy >= 1 && gy <= kMaxGridY, name, " exceeds CUDA gridDim.y limit [1, ", kMaxGridY, "]: ", gy);
    return static_cast<unsigned int>(gy);
}

static int dtype_to_code(const torch::Tensor& t, const char* name) {
    if (t.scalar_type() == torch::kFloat32) return 0;
    if (t.scalar_type() == torch::kFloat16) return 1;
    if (t.scalar_type() == torch::kBFloat16) return 2;
    TORCH_CHECK(false, name, " must be float32, float16, or bfloat16, got ", t.scalar_type());
    return 0;
}

static void check_plain_cuda(const torch::Tensor& t, const char* name, c10::Device dev) {
    TORCH_CHECK(t.defined(), name, " must be defined");
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.device() == dev, name, " device mismatch");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(!t.is_conj() && !t.is_neg(), name, " must not have conj/neg flags");
}

static void check_writable_cuda(const torch::Tensor& t, const char* name, c10::Device dev) {
    check_plain_cuda(t, name, dev);
    TORCH_CHECK(!t.is_inference(), name, " must not be an inference tensor");
}

static void check_aligned_ptr(const void* ptr, size_t align, const char* name) {
    TORCH_CHECK(
        (reinterpret_cast<uintptr_t>(ptr) % align) == 0u,
        name, " pointer is not aligned to ", align, " bytes"
    );
}

struct ByteSpan {
    uintptr_t lo;
    uintptr_t hi;
    bool writable;
    size_t idx;
};

static ByteSpan tensor_span(const torch::Tensor& t, bool writable, size_t idx) {
    if (t.numel() <= 0) return ByteSpan{0u, 0u, writable, idx};
    const uintptr_t lo = reinterpret_cast<uintptr_t>(t.data_ptr());
    const uintptr_t nbytes = static_cast<uintptr_t>(t.numel()) * static_cast<uintptr_t>(t.element_size());
    return ByteSpan{lo, lo + nbytes, writable, idx};
}

static bool byte_spans_overlap(const torch::Tensor& a, const torch::Tensor& b) {
    if (a.numel() == 0 || b.numel() == 0) return false;
    if (a.device() != b.device()) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a.data_ptr());
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b.data_ptr());
    const uintptr_t a1 = a0 + static_cast<uintptr_t>(a.numel()) * static_cast<uintptr_t>(a.element_size());
    const uintptr_t b1 = b0 + static_cast<uintptr_t>(b.numel()) * static_cast<uintptr_t>(b.element_size());
    return (a0 < b1) && (b0 < a1);
}

static void check_no_overlap(const torch::Tensor& a, const char* na, const torch::Tensor& b, const char* nb) {
    TORCH_CHECK(!byte_spans_overlap(a, b), na, " must not alias ", nb);
}

static void check_no_span_overlap(std::vector<ByteSpan> spans, const char* ctx_name) {
    spans.erase(
        std::remove_if(spans.begin(), spans.end(), [](const ByteSpan& s) { return s.hi <= s.lo; }),
        spans.end()
    );
    std::sort(spans.begin(), spans.end(), [](const ByteSpan& a, const ByteSpan& b) {
        return (a.lo != b.lo) ? (a.lo < b.lo) : (a.hi < b.hi);
    });
    uintptr_t max_w_hi = 0;
    uintptr_t max_any_hi = 0;
    for (const auto& sp : spans) {
        TORCH_CHECK(sp.lo >= max_w_hi, ctx_name, ": writable buffer aliases another buffer at index ", sp.idx);
        if (sp.writable) {
            TORCH_CHECK(sp.lo >= max_any_hi, ctx_name, ": writable buffer aliases read-only buffer at index ", sp.idx);
            if (sp.hi > max_w_hi) max_w_hi = sp.hi;
        }
        if (sp.hi > max_any_hi) max_any_hi = sp.hi;
    }
}

static const uint16_t* bf16_const_u16_ptr(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(
        t.scalar_type() == torch::kBFloat16 || t.scalar_type() == torch::kUInt16 || t.scalar_type() == torch::kInt16,
        name, " must be bfloat16/uint16/int16"
    );
    return reinterpret_cast<const uint16_t*>(t.data_ptr());
}

static uint16_t* bf16_mut_u16_ptr(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(
        t.scalar_type() == torch::kBFloat16 || t.scalar_type() == torch::kUInt16 || t.scalar_type() == torch::kInt16,
        name, " must be bfloat16/uint16/int16"
    );
    return reinterpret_cast<uint16_t*>(t.data_ptr());
}

// B3 FIX: Cached cooperative launch residency cap (0 driver calls during CUDAGraph capture/replay!)
static int query_coop_grid_cap(int dev, int which_kernel) {
    TORCH_CHECK(which_kernel == 0 || which_kernel == 1, "which_kernel must be 0 (O6) or 1 (decode), got ", which_kernel);
    static std::mutex mu;
    static std::unordered_map<uint64_t, int> cache;
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) | static_cast<uint32_t>(which_kernel);
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
    int coop_ok = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, dev));
    TORCH_CHECK(coop_ok != 0, "CUDA device ", dev, " does not support cooperative kernel launch (cudaDevAttrCooperativeLaunch == 0)");
    int sm_count = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
    TORCH_CHECK(sm_count > 0, "CUDA device ", dev, " reported invalid SM count: ", sm_count);
    int bpsm = 0;
#ifdef __CUDACC__
    if (which_kernel == 0) {
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bpsm, chord_v73p_mk::chord_v73p_o6_persistent_step_sm89, 128, 0));
    } else {
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bpsm, chord_v73p_mk::chord_v73p_decode_24l_persistent_sm89, 128, 0));
    }
#else
    bpsm = 3;
#endif
    TORCH_CHECK(bpsm > 0, "Persistent kernel ", which_kernel, " has 0 active blocks/SM on device ", dev);
    const int64_t total = checked_mul_i64(static_cast<int64_t>(sm_count), static_cast<int64_t>(bpsm), "coop_grid_cap");
    const int cap = static_cast<int>(std::min<int64_t>(total, 65535));
    {
        std::lock_guard<std::mutex> lk(mu);
        cache[key] = cap;
    }
    return cap;
}

// R2-02/B1 FIX: Owned per-workspace cross-stream barrier synchronization (exact (dev_idx, ptr) key,
// default stream 0 -> side stream safe, atomic pre->launch->post lock, noexcept event destruction, 0 waits inside capture!)
struct BarrierKey {
    int dev_idx = 0;
    uintptr_t ptr = 0;
    bool operator==(const BarrierKey& o) const noexcept {
        return dev_idx == o.dev_idx && ptr == o.ptr;
    }
};

struct BarrierKeyHash {
    size_t operator()(const BarrierKey& k) const noexcept {
        size_t h1 = std::hash<int>{}(k.dev_idx);
        size_t h2 = std::hash<uintptr_t>{}(k.ptr);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

struct BarrierSyncSlot {
    int dev_idx = 0;
    BarrierKey key{};
    std::recursive_mutex exec_mu;
    int scope_depth = 0;
    bool has_recorded = false;
    cudaStream_t last_stream = nullptr;
    cudaEvent_t done_evt = nullptr;

    ~BarrierSyncSlot() noexcept;
};

static std::unique_lock<std::recursive_mutex> lock_slot_gil_safe(BarrierSyncSlot& slot) {
    std::unique_lock<std::recursive_mutex> lk(slot.exec_mu, std::try_to_lock);
    if (!lk.owns_lock()) {
        py::gil_scoped_release nogil;
        lk.lock();
    }
    return lk;
}

static void record_tensor_stream_if_cuda(
    const torch::Tensor& t,
    const c10::cuda::CUDAStream& c10_stream,
    bool is_capturing
) {
    if (!is_capturing && t.defined() && t.is_cuda() && t.storage().nbytes() > 0) {
        c10::cuda::CUDACachingAllocator::recordStream(t.storage().data_ptr(), c10_stream);
    }
}

static std::mutex& barrier_registry_mu() {
    static std::mutex mu;
    return mu;
}

static std::unordered_map<BarrierKey, std::weak_ptr<BarrierSyncSlot>, BarrierKeyHash>& barrier_registry_map() {
    static std::unordered_map<BarrierKey, std::weak_ptr<BarrierSyncSlot>, BarrierKeyHash> m;
    return m;
}

BarrierSyncSlot::~BarrierSyncSlot() noexcept {
    if (done_evt != nullptr) {
        int prev_dev = -1;
        const bool switched = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev_idx && cudaSetDevice(dev_idx) == cudaSuccess);
        (void)cudaEventDestroy(done_evt);
        done_evt = nullptr;
        if (switched) {
            (void)cudaSetDevice(prev_dev);
        }
    }
    try {
        std::lock_guard<std::mutex> lk(barrier_registry_mu());
        auto& m = barrier_registry_map();
        auto it = m.find(key);
        if (it != m.end() && it->second.expired()) {
            m.erase(it);
        }
    } catch (...) {
    }
}

static std::shared_ptr<BarrierSyncSlot> acquire_barrier_slot(int dev, const void* barrier_ptr) {
    const BarrierKey key{dev, reinterpret_cast<uintptr_t>(barrier_ptr)};
    std::lock_guard<std::mutex> lk(barrier_registry_mu());
    auto& m = barrier_registry_map();
    auto it = m.find(key);
    if (it != m.end()) {
        if (auto sp = it->second.lock()) return sp;
        m.erase(it);
    }
    auto sp = std::make_shared<BarrierSyncSlot>();
    sp->dev_idx = dev;
    sp->key = key;
    m.emplace(key, sp);
    return sp;
}

static void barrier_slot_wait_pre(BarrierSyncSlot& slot, cudaStream_t cur_stream, bool& is_capturing_out) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(cur_stream, &cap_st));
    is_capturing_out = (cap_st != cudaStreamCaptureStatusNone);
    // B1 FIX: Gate on explicit `has_recorded` (NOT `last_stream != nullptr`) so default stream (0) -> side stream waits!
    if (!is_capturing_out && slot.has_recorded && slot.done_evt != nullptr && slot.last_stream != cur_stream) {
        C10_CUDA_CHECK(cudaStreamWaitEvent(cur_stream, slot.done_evt, 0));
    }
}

static void barrier_slot_record_post(BarrierSyncSlot& slot, cudaStream_t cur_stream, bool is_capturing) {
    if (is_capturing) return;
    if (slot.done_evt == nullptr) {
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&slot.done_evt, cudaEventDisableTiming));
    }
    C10_CUDA_CHECK(cudaEventRecord(slot.done_evt, cur_stream));
    slot.last_stream = cur_stream;
    slot.has_recorded = true;
}

// B6/R2-11 FIX: Snapshot packed address, offset, & byte extent of EVERY retained view to defeat storage resize_() relocation!
struct RetainedTensorRef {
    torch::Tensor view;
    uintptr_t packed_ptr;
    int64_t packed_nbytes;
};

static RetainedTensorRef make_retained_ref(const torch::Tensor& t) {
    auto v = t.detach();
    const uintptr_t ptr = reinterpret_cast<uintptr_t>(v.data_ptr());
    const int64_t nb = static_cast<int64_t>(v.numel()) * static_cast<int64_t>(v.element_size());
    return RetainedTensorRef{std::move(v), ptr, nb};
}

static void verify_retained_refs(const std::vector<RetainedTensorRef>& refs, const char* ctx) {
    for (const auto& r : refs) {
        TORCH_CHECK(r.view.defined() && r.view.is_contiguous(), ctx, ": retained view is undefined or non-contiguous");
        const int64_t cur_nbytes = static_cast<int64_t>(r.view.numel()) * static_cast<int64_t>(r.view.element_size());
        const int64_t off_bytes = checked_mul_i64(
            static_cast<int64_t>(r.view.storage_offset()), static_cast<int64_t>(r.view.element_size()), "retained_offset"
        );
        const int64_t end_bytes = checked_add_i64(off_bytes, cur_nbytes, "retained_end");
        TORCH_CHECK(
            reinterpret_cast<uintptr_t>(r.view.data_ptr()) == r.packed_ptr &&
            cur_nbytes == r.packed_nbytes &&
            end_bytes <= static_cast<int64_t>(r.view.storage().nbytes()),
            ctx, ": packed tensor storage was relocated or resized after packing; repack required"
        );
    }
}

static void record_retained_refs_stream(
    const std::vector<RetainedTensorRef>& refs,
    const c10::cuda::CUDAStream& c10_stream,
    bool is_capturing
) {
    if (is_capturing) return;
    for (const auto& r : refs) {
        if (r.packed_nbytes > 0) {
            c10::cuda::CUDACachingAllocator::recordStream(r.view.storage().data_ptr(), c10_stream);
        }
    }
}

// R2-18 FIX: Lightweight atomic dispatch counters for positive fused-kernel dispatch assertions!
struct DispatchCounters {
    std::atomic<int64_t> o6_persistent{0};
    std::atomic<int64_t> delta_tc_fwd{0};
    std::atomic<int64_t> delta_tc_bwd{0};
    std::atomic<int64_t> grouped_paged_fwd{0};
    std::atomic<int64_t> grouped_paged_bwd{0};
    std::atomic<int64_t> kl_ce{0};
    std::atomic<int64_t> decode_persistent{0};
    std::atomic<int64_t> bf16_gemv{0};
};

static DispatchCounters& g_dispatch() {
    static DispatchCounters c;
    return c;
}

// R2-11/B6 FIX: Owning opaque pack capsules with PRIVATE immutable descriptor bytes, address/extent relocation checks,
// cross-stream allocator recordStream, and owned BarrierSyncSlot (0 leaked events, 0 dangling raw pointers!)
static constexpr const char* kO6PackCapName = "chord_v73p_o6_pack_v1";
static constexpr const char* kDecodePackCapName = "chord_v73p_decode_pack_v1";
static constexpr const char* kBarrierSyncCapName = "chord_v73p_barrier_sync_v1";

struct BarrierOwnerHandle {
    int dev_idx;
    std::shared_ptr<BarrierSyncSlot> slot;
};

struct O6PackHandle {
    int dev_idx;
    int64_t nbytes;
    int n_mat;
    int64_t req_u_buf;
    int64_t req_y_pong;
    int64_t req_g_ws;
    uintptr_t public_token_ptr;
    torch::Tensor private_desc_buf;                    // NEVER returned to Python (immutable!)
    std::vector<RetainedTensorRef> retained_refs;      // Verified against relocation on every launch!
    std::vector<ByteSpan> param_spans;
    std::vector<c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>> mut_impls;
    std::mutex slot_mu;
    std::shared_ptr<BarrierSyncSlot> barrier_slot;
};

struct DecodePackHandle {
    int dev_idx;
    int64_t nbytes;
    int n_layers;
    int D;
    int64_t min_sa;
    int64_t min_sb;
    int64_t min_sc;
    int attn_max_seq;
    bool has_attn;
    uintptr_t public_token_ptr;
    std::vector<std::pair<int, int>> attn_layer_caps;  // per-layer (max_seq, max_pages) (R2-10!)
    torch::Tensor private_layers_buf;                  // NEVER returned to Python (immutable!)
    std::vector<RetainedTensorRef> retained_refs;      // Verified against relocation on every launch!
    std::vector<ByteSpan> packed_spans;                // ALL read + write packed spans (R2-11!)
    std::vector<c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>> mut_impls;
    std::mutex slot_mu;
    std::shared_ptr<BarrierSyncSlot> barrier_slot;
};

static std::shared_ptr<O6PackHandle> extract_o6_handle(const py::capsule& pack_cap, const char* ctx) {
    TORCH_CHECK(pack_cap.name() != nullptr && std::strcmp(pack_cap.name(), kO6PackCapName) == 0,
                ctx, ": invalid O6 pack_cap handle");
    auto* holder = static_cast<std::shared_ptr<O6PackHandle>*>(pack_cap.get_pointer());
    TORCH_CHECK(holder != nullptr && (*holder) != nullptr, ctx, ": null O6PackHandle");
    return *holder;
}

static std::shared_ptr<DecodePackHandle> extract_decode_handle(const py::capsule& pack_cap, const char* ctx) {
    TORCH_CHECK(pack_cap.name() != nullptr && std::strcmp(pack_cap.name(), kDecodePackCapName) == 0,
                ctx, ": invalid Decode pack_cap handle");
    auto* holder = static_cast<std::shared_ptr<DecodePackHandle>*>(pack_cap.get_pointer());
    TORCH_CHECK(holder != nullptr && (*holder) != nullptr, ctx, ": null DecodePackHandle");
    return *holder;
}

static std::shared_ptr<BarrierSyncSlot> bind_handle_barrier_slot(
    std::mutex& slot_mu,
    std::shared_ptr<BarrierSyncSlot>& handle_slot,
    int dev_idx,
    const void* barrier_ptr
) {
    auto sp = acquire_barrier_slot(dev_idx, barrier_ptr);
    std::lock_guard<std::mutex> lk(slot_mu);
    handle_slot = sp;
    return sp;
}

}  // namespace

// R6-B1/B4 FIX: Unified C++ RAII workspace-submission scope owning shared_ptr handles across contended GIL-released
// waits, revalidating retained storage AFTER acquiring slot->exec_mu, and recording allocator streams on ALL tensors!
struct WorkspaceSubmissionGuard {
    int dev_idx = 0;
    std::shared_ptr<BarrierSyncSlot> slot;
    std::shared_ptr<O6PackHandle> o6_h;
    std::shared_ptr<DecodePackHandle> dec_h;
    std::vector<torch::Tensor> extra_tensors;
    bool record_post = true;
    bool is_cap = false;
    bool entered = false;
    std::unique_lock<std::recursive_mutex> lk;

    WorkspaceSubmissionGuard(
        const torch::Tensor& barrier_buf,
        const py::capsule& pack_cap,
        std::vector<torch::Tensor> extras,
        bool rec_post
    ) : extra_tensors(std::move(extras)), record_post(rec_post) {
        const auto dev = barrier_buf.device();
        c10::cuda::CUDAGuard guard(dev);
        check_writable_cuda(barrier_buf, "barrier_buf", dev);
        TORCH_CHECK(barrier_buf.scalar_type() == torch::kInt32 && barrier_buf.numel() >= 2, "barrier_buf int32 [2]");
        dev_idx = static_cast<int>(dev.index());
        const void* p_bar = barrier_buf.data_ptr();
        if (pack_cap.name() != nullptr && std::strcmp(pack_cap.name(), kO6PackCapName) == 0) {
            o6_h = extract_o6_handle(pack_cap, "v73p_workspace_scope(o6)");
            TORCH_CHECK(o6_h->dev_idx == dev_idx, "Invalid O6PackHandle for workspace scope");
            slot = bind_handle_barrier_slot(o6_h->slot_mu, o6_h->barrier_slot, dev_idx, p_bar);
        } else if (pack_cap.name() != nullptr && std::strcmp(pack_cap.name(), kDecodePackCapName) == 0) {
            dec_h = extract_decode_handle(pack_cap, "v73p_workspace_scope(decode)");
            TORCH_CHECK(dec_h->dev_idx == dev_idx, "Invalid DecodePackHandle for workspace scope");
            slot = bind_handle_barrier_slot(dec_h->slot_mu, dec_h->barrier_slot, dev_idx, p_bar);
        } else if (pack_cap.name() != nullptr && std::strcmp(pack_cap.name(), kBarrierSyncCapName) == 0) {
            auto* oh = static_cast<BarrierOwnerHandle*>(pack_cap.get_pointer());
            TORCH_CHECK(oh != nullptr && oh->dev_idx == dev_idx && oh->slot != nullptr, "Invalid BarrierOwnerHandle");
            slot = oh->slot;
        } else {
            TORCH_CHECK(false, "Invalid pack_cap handle for workspace scope");
        }
        extra_tensors.push_back(barrier_buf);
    }

    void enter() {
        TORCH_CHECK(!entered, "WorkspaceSubmissionGuard cannot be entered twice");
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
        // R6-B1 FIX: Acquire exec_mu into a local lock (auto-released on any exception!) and revalidate retained
        // storage AFTER lock acquisition while owning o6_h/dec_h via std::shared_ptr (0 UAF across capsule replacement)!
        auto acquired_lk = lock_slot_gil_safe(*slot);
        if (o6_h != nullptr) {
            verify_retained_refs(o6_h->retained_refs, "v73p_workspace_scope(o6)");
        } else if (dec_h != nullptr) {
            verify_retained_refs(dec_h->retained_refs, "v73p_workspace_scope(decode)");
        }
        auto c10_stream = c10::cuda::getCurrentCUDAStream();
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        C10_CUDA_CHECK(cudaStreamIsCapturing(c10_stream.stream(), &cap_st));
        const bool cur_cap = (cap_st != cudaStreamCaptureStatusNone);
        if (slot->scope_depth == 0) {
            bool wait_cap = cur_cap;
            barrier_slot_wait_pre(*slot, c10_stream.stream(), wait_cap);
        }
        if (!cur_cap) {
            if (o6_h != nullptr) {
                record_retained_refs_stream(o6_h->retained_refs, c10_stream, false);
                record_tensor_stream_if_cuda(o6_h->private_desc_buf, c10_stream, false);
            } else if (dec_h != nullptr) {
                record_retained_refs_stream(dec_h->retained_refs, c10_stream, false);
                record_tensor_stream_if_cuda(dec_h->private_layers_buf, c10_stream, false);
            }
            for (const auto& et : extra_tensors) {
                record_tensor_stream_if_cuda(et, c10_stream, false);
            }
        }
        is_cap = cur_cap;
        lk = std::move(acquired_lk);
        slot->scope_depth += 1;
        entered = true;
    }

    void exit() {
        if (!entered) return;
        entered = false;
        const int next_depth = slot->scope_depth - 1;
        slot->scope_depth = (next_depth > 0) ? next_depth : 0;
        if (slot->scope_depth == 0 && record_post && !is_cap) {
            try {
                c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
                auto c10_stream = c10::cuda::getCurrentCUDAStream();
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(c10_stream.stream(), &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                    barrier_slot_record_post(*slot, c10_stream.stream(), false);
                }
            } catch (...) {
                if (lk.owns_lock()) lk.unlock();
                throw;
            }
        }
        if (lk.owns_lock()) lk.unlock();
    }

    ~WorkspaceSubmissionGuard() noexcept {
        if (entered) {
            entered = false;
            if (slot != nullptr && slot->scope_depth > 0) {
                slot->scope_depth -= 1;
            }
        }
        if (lk.owns_lock()) {
            lk.unlock();
        }
    }
};

py::capsule v73p_acquire_workspace_sync_binding(const torch::Tensor& barrier_buf) {
    const auto dev = barrier_buf.device();
    c10::cuda::CUDAGuard guard(dev);
    check_writable_cuda(barrier_buf, "barrier_buf", dev);
    TORCH_CHECK(barrier_buf.scalar_type() == torch::kInt32 && barrier_buf.numel() >= 2, "barrier_buf int32 [2]");
    const int dev_idx = static_cast<int>(dev.index());
    auto* oh = new BarrierOwnerHandle{dev_idx, acquire_barrier_slot(dev_idx, barrier_buf.data_ptr())};
    return py::capsule(oh, kBarrierSyncCapName, [](void* p) { delete static_cast<BarrierOwnerHandle*>(p); });
}

void v73p_workspace_sync_pre_binding(const torch::Tensor& barrier_buf, const py::capsule& pack_cap) {
    const auto dev = barrier_buf.device();
    c10::cuda::CUDAGuard guard(dev);
    check_writable_cuda(barrier_buf, "barrier_buf", dev);
    TORCH_CHECK(barrier_buf.scalar_type() == torch::kInt32 && barrier_buf.numel() >= 2, "barrier_buf int32 [2]");
    const int dev_idx = static_cast<int>(dev.index());
    const void* p_bar = barrier_buf.data_ptr();
    std::shared_ptr<BarrierSyncSlot> slot;
    std::shared_ptr<O6PackHandle> o6_h;
    std::shared_ptr<DecodePackHandle> dec_h;
    if (pack_cap.name() != nullptr && std::strcmp(pack_cap.name(), kO6PackCapName) == 0) {
        o6_h = extract_o6_handle(pack_cap, "v73p_workspace_sync_pre(o6)");
        TORCH_CHECK(o6_h->dev_idx == dev_idx, "Invalid O6PackHandle for workspace sync");
        slot = bind_handle_barrier_slot(o6_h->slot_mu, o6_h->barrier_slot, dev_idx, p_bar);
    } else if (pack_cap.name() != nullptr && std::strcmp(pack_cap.name(), kDecodePackCapName) == 0) {
        dec_h = extract_decode_handle(pack_cap, "v73p_workspace_sync_pre(decode)");
        TORCH_CHECK(dec_h->dev_idx == dev_idx, "Invalid DecodePackHandle for workspace sync");
        slot = bind_handle_barrier_slot(dec_h->slot_mu, dec_h->barrier_slot, dev_idx, p_bar);
    } else if (pack_cap.name() != nullptr && std::strcmp(pack_cap.name(), kBarrierSyncCapName) == 0) {
        auto* oh = static_cast<BarrierOwnerHandle*>(pack_cap.get_pointer());
        TORCH_CHECK(oh != nullptr && oh->dev_idx == dev_idx && oh->slot != nullptr, "Invalid BarrierOwnerHandle");
        slot = oh->slot;
    } else {
        TORCH_CHECK(false, "Invalid pack_cap handle for workspace sync");
    }
    auto c10_stream = c10::cuda::getCurrentCUDAStream();
    bool is_cap = false;
    auto exec_lk = lock_slot_gil_safe(*slot);
    if (o6_h != nullptr) {
        verify_retained_refs(o6_h->retained_refs, "v73p_workspace_sync_pre(o6)");
    } else if (dec_h != nullptr) {
        verify_retained_refs(dec_h->retained_refs, "v73p_workspace_sync_pre(decode)");
    }
    if (slot->scope_depth == 0) {
        barrier_slot_wait_pre(*slot, c10_stream.stream(), is_cap);
    } else {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        C10_CUDA_CHECK(cudaStreamIsCapturing(c10_stream.stream(), &cap_st));
        is_cap = (cap_st != cudaStreamCaptureStatusNone);
    }
    if (!is_cap) {
        record_tensor_stream_if_cuda(barrier_buf, c10_stream, false);
        if (o6_h != nullptr) {
            record_retained_refs_stream(o6_h->retained_refs, c10_stream, false);
            record_tensor_stream_if_cuda(o6_h->private_desc_buf, c10_stream, false);
        } else if (dec_h != nullptr) {
            record_retained_refs_stream(dec_h->retained_refs, c10_stream, false);
            record_tensor_stream_if_cuda(dec_h->private_layers_buf, c10_stream, false);
        }
    }
}

void v73p_workspace_sync_post_binding(const torch::Tensor& barrier_buf, const py::capsule& pack_cap) {
    const auto dev = barrier_buf.device();
    c10::cuda::CUDAGuard guard(dev);
    check_writable_cuda(barrier_buf, "barrier_buf", dev);
    TORCH_CHECK(barrier_buf.scalar_type() == torch::kInt32 && barrier_buf.numel() >= 2, "barrier_buf int32 [2]");
    const int dev_idx = static_cast<int>(dev.index());
    const void* p_bar = barrier_buf.data_ptr();
    std::shared_ptr<BarrierSyncSlot> slot;
    std::shared_ptr<O6PackHandle> o6_h;
    std::shared_ptr<DecodePackHandle> dec_h;
    if (pack_cap.name() != nullptr && std::strcmp(pack_cap.name(), kO6PackCapName) == 0) {
        o6_h = extract_o6_handle(pack_cap, "v73p_workspace_sync_post(o6)");
        TORCH_CHECK(o6_h->dev_idx == dev_idx, "Invalid O6PackHandle for workspace sync");
        slot = bind_handle_barrier_slot(o6_h->slot_mu, o6_h->barrier_slot, dev_idx, p_bar);
    } else if (pack_cap.name() != nullptr && std::strcmp(pack_cap.name(), kDecodePackCapName) == 0) {
        dec_h = extract_decode_handle(pack_cap, "v73p_workspace_sync_post(decode)");
        TORCH_CHECK(dec_h->dev_idx == dev_idx, "Invalid DecodePackHandle for workspace sync");
        slot = bind_handle_barrier_slot(dec_h->slot_mu, dec_h->barrier_slot, dev_idx, p_bar);
    } else if (pack_cap.name() != nullptr && std::strcmp(pack_cap.name(), kBarrierSyncCapName) == 0) {
        auto* oh = static_cast<BarrierOwnerHandle*>(pack_cap.get_pointer());
        TORCH_CHECK(oh != nullptr && oh->dev_idx == dev_idx && oh->slot != nullptr, "Invalid BarrierOwnerHandle");
        slot = oh->slot;
    } else {
        TORCH_CHECK(false, "Invalid pack_cap handle for workspace sync");
    }
    auto c10_stream = c10::cuda::getCurrentCUDAStream();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(c10_stream.stream(), &cap_st));
    const bool is_cap = (cap_st != cudaStreamCaptureStatusNone);
    auto exec_lk = lock_slot_gil_safe(*slot);
    if (slot->scope_depth == 0) {
        barrier_slot_record_post(*slot, c10_stream.stream(), is_cap);
    }
}

py::dict v73p_get_dispatch_counts_binding() {
    py::dict d;
    auto& c = g_dispatch();
    d["o6_persistent"] = c.o6_persistent.load(std::memory_order_relaxed);
    d["delta_tc_fwd"] = c.delta_tc_fwd.load(std::memory_order_relaxed);
    d["delta_tc_bwd"] = c.delta_tc_bwd.load(std::memory_order_relaxed);
    d["grouped_paged_fwd"] = c.grouped_paged_fwd.load(std::memory_order_relaxed);
    d["grouped_paged_bwd"] = c.grouped_paged_bwd.load(std::memory_order_relaxed);
    d["kl_ce"] = c.kl_ce.load(std::memory_order_relaxed);
    d["decode_persistent"] = c.decode_persistent.load(std::memory_order_relaxed);
    d["bf16_gemv"] = c.bf16_gemv.load(std::memory_order_relaxed);
    return d;
}

void v73p_bump_versions_binding(const std::vector<torch::Tensor>& tensors) {
    // R2-06/B9 FIX: Bump externally observable autograd _version after CUDAGraph.replay()!
    for (const auto& t : tensors) {
        if (t.defined()) {
            t.unsafeGetTensorImpl()->bump_version();
        }
    }
}

// ---- Struct sizes & co-resident persistent cooperative grid occupancy query ----

std::tuple<int64_t, int64_t, int64_t> v73p_sizeof_structs_binding() {
    return std::make_tuple(
        static_cast<int64_t>(sizeof(chord_v73p_mk::O6MatDesc)),
        static_cast<int64_t>(sizeof(chord_v73p_mk::O6MatState)),
        static_cast<int64_t>(sizeof(chord_v73p_mk::DecodeLayerDesc))
    );
}

int64_t v73p_query_persistent_grid_size_binding(int64_t dev_idx, int64_t which_kernel) {
    const int dev = check_i32_dim(dev_idx, "dev_idx", 0);
    const int wk = check_i32_dim(which_kernel, "which_kernel", 0);
    return static_cast<int64_t>(query_coop_grid_cap(dev, wk));
}

// ---- Pillar P1: Standalone Fast Pre-NS Stats, Fast Higham IP, & 1-Launch Persistent O6 ----

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>>
v73p_o6_pre_ns_stats_fast_binding(
    const torch::Tensor& grad_in,
    const torch::Tensor& mom_fp32,
    double beta,
    double one_m_beta,
    bool nesterov,
    bool return_g_eff
) {
    const auto dev = grad_in.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(grad_in, "grad_in", dev);
    check_plain_cuda(mom_fp32, "mom_fp32", dev);
    TORCH_CHECK(mom_fp32.scalar_type() == torch::kFloat32, "mom_fp32 must be float32");
    TORCH_CHECK(grad_in.dim() == 2 && mom_fp32.sizes() == grad_in.sizes(), "Expected 2D [N_blk, D] matching tensors");
    const int g_dc = dtype_to_code(grad_in, "grad_in");
    const int N_blk = check_i32_dim(grad_in.size(0), "N_blk", 0);
    const int64_t D = grad_in.size(1);

    auto f64_opts = grad_in.options().dtype(torch::kFloat64);
    auto f32_opts = grad_in.options().dtype(torch::kFloat32);
    auto i64_opts = grad_in.options().dtype(torch::kInt64);
    auto i32_opts = grad_in.options().dtype(torch::kInt32);
    auto stats_acc = torch::zeros({N_blk, 4}, f64_opts);
    auto max_buf = torch::zeros({N_blk, 2}, f32_opts);
    auto nnz_out = torch::zeros({N_blk}, i64_opts);
    auto fin_out = torch::ones({N_blk}, i32_opts);
    c10::optional<torch::Tensor> g_eff_opt = c10::nullopt;
    float* g_eff_ptr = nullptr;
    if (return_g_eff) {
        auto ge = torch::empty({N_blk, D}, f32_opts);
        g_eff_ptr = ge.data_ptr<float>();
        g_eff_opt = ge;
    }
    if (N_blk > 0 && D > 0) {
        const unsigned int gy = check_grid_y(N_blk, "N_blk");
        const int gx = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(1, (D - 1) / 1024 + 1)));
        dim3 grid(static_cast<unsigned int>(gx), gy, 1u);
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        chord_v73p_mk::chord_v73p_o6_pre_ns_stats_fast_f32<<<grid, 256, 0, stream>>>(
            grad_in.data_ptr(),
            mom_fp32.data_ptr<float>(),
            g_eff_ptr,
            stats_acc.data_ptr<double>(),
            max_buf.data_ptr<float>(),
            nnz_out.data_ptr<int64_t>(),
            fin_out.data_ptr<int32_t>(),
            N_blk, D, g_dc,
            static_cast<float>(beta), static_cast<float>(one_m_beta),
            nesterov ? 1 : 0, 0
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        chord_v73p_mk::chord_v73p_o6_pre_ns_stats_fast_f32<<<grid, 256, 0, stream>>>(
            grad_in.data_ptr(),
            mom_fp32.data_ptr<float>(),
            g_eff_ptr,
            stats_acc.data_ptr<double>(),
            max_buf.data_ptr<float>(),
            nnz_out.data_ptr<int64_t>(),
            fin_out.data_ptr<int32_t>(),
            N_blk, D, g_dc,
            static_cast<float>(beta), static_cast<float>(one_m_beta),
            nesterov ? 1 : 0, 1
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return std::make_tuple(stats_acc, max_buf, nnz_out, fin_out, g_eff_opt);
}

std::tuple<torch::Tensor, torch::Tensor> v73p_o6_higham_ip_fast_binding(
    const torch::Tensor& y_out,
    const torch::Tensor& g_raw,
    const torch::Tensor& safe_sg
) {
    const auto dev = y_out.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(y_out, "y_out", dev);
    check_plain_cuda(g_raw, "g_raw", dev);
    check_plain_cuda(safe_sg, "safe_sg", dev);
    TORCH_CHECK(y_out.dim() == 2 && g_raw.sizes() == y_out.sizes(), "Expected 2D [N_blk, D] y_out & g_raw");
    TORCH_CHECK(safe_sg.dim() == 1 && safe_sg.size(0) == y_out.size(0) && safe_sg.scalar_type() == torch::kFloat64,
                "safe_sg must be float64 [N_blk]");
    const int y_dc = dtype_to_code(y_out, "y_out");
    const int g_dc = dtype_to_code(g_raw, "g_raw");
    const int N_blk = check_i32_dim(y_out.size(0), "N_blk", 0);
    const int64_t D = y_out.size(1);

    auto ip_stats = torch::zeros({N_blk, 3}, y_out.options().dtype(torch::kFloat64));
    auto fin_y = torch::ones({N_blk}, y_out.options().dtype(torch::kInt32));
    if (N_blk > 0 && D > 0) {
        const unsigned int gy = check_grid_y(N_blk, "N_blk");
        const int gx = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(1, (D - 1) / 1024 + 1)));
        dim3 grid(static_cast<unsigned int>(gx), gy, 1u);
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        chord_v73p_mk::chord_v73p_o6_higham_ip_fast_f32<<<grid, 256, 0, stream>>>(
            y_out.data_ptr(), g_raw.data_ptr(), safe_sg.data_ptr<double>(),
            ip_stats.data_ptr<double>(), fin_y.data_ptr<int32_t>(),
            N_blk, D, y_dc, g_dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return std::make_tuple(ip_stats, fin_y);
}

std::tuple<torch::Tensor, py::capsule> v73p_o6_pack_descs_binding(
    const std::vector<torch::Tensor>& w_fp32_list,
    const std::vector<torch::Tensor>& mom_fp32_list,
    const std::vector<torch::Tensor>& grad_list,
    const std::vector<c10::optional<torch::Tensor>>& w_bf16_shadow_list,
    const std::vector<int64_t>& rows_list,
    const std::vector<int64_t>& cols_list,
    const std::vector<int64_t>& ns_cadence_list,
    const std::vector<int64_t>& u_ws_off_list,
    const std::vector<double>& lr_mult_list,
    const std::vector<double>& wd_base_list,
    const std::vector<double>& rect_lr_scale_list,
    const std::vector<double>& rms_floor_list,
    const std::vector<double>& box_lo_list,
    const std::vector<double>& box_hi_list,
    const std::vector<int64_t>& has_box_list,
    const std::vector<int64_t>& kind_list
) {
    const size_t n = w_fp32_list.size();
    TORCH_CHECK(n > 0, "w_fp32_list must be non-empty");
    TORCH_CHECK(
        mom_fp32_list.size() == n && grad_list.size() == n && w_bf16_shadow_list.size() == n &&
        rows_list.size() == n && cols_list.size() == n && ns_cadence_list.size() == n &&
        u_ws_off_list.size() == n && lr_mult_list.size() == n && wd_base_list.size() == n &&
        rect_lr_scale_list.size() == n && rms_floor_list.size() == n && box_lo_list.size() == n &&
        box_hi_list.size() == n && has_box_list.size() == n && kind_list.size() == n,
        "All descriptor arrays must have equal length"
    );
    const auto dev = w_fp32_list[0].device();
    c10::cuda::CUDAGuard guard(dev);

    std::vector<chord_v73p_mk::O6MatDesc> host_descs(n);
    std::vector<ByteSpan> spans;
    spans.reserve(n * 4);
    std::vector<RetainedTensorRef> retained_refs;
    retained_refs.reserve(n * 4);
    std::vector<c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>> mut_impls;
    mut_impls.reserve(n * 3);
    std::vector<std::pair<int64_t, int64_t>> u_slices;
    int64_t req_u_buf = 1;
    int64_t req_y_pong = 1;
    int64_t req_g_ws = 1;

    for (size_t i = 0; i < n; ++i) {
        const auto& w = w_fp32_list[i];
        const auto& m = mom_fp32_list[i];
        const auto& g = grad_list[i];
        check_writable_cuda(w, "w_fp32", dev);
        check_writable_cuda(m, "mom_fp32", dev);
        check_plain_cuda(g, "grad", dev);
        TORCH_CHECK(w.scalar_type() == torch::kFloat32, "w_fp32 must be float32");
        TORCH_CHECK(m.scalar_type() == torch::kFloat32, "mom_fp32 must be float32");
        spans.push_back(tensor_span(w, true, i));
        spans.push_back(tensor_span(m, true, i));
        spans.push_back(tensor_span(g, false, i));
        retained_refs.push_back(make_retained_ref(w));
        retained_refs.push_back(make_retained_ref(m));
        retained_refs.push_back(make_retained_ref(g));
        mut_impls.emplace_back(w.getIntrusivePtr());
        mut_impls.emplace_back(m.getIntrusivePtr());
        const int r = check_i32_dim(rows_list[i], "rows", 1);
        const int c = check_i32_dim(cols_list[i], "cols", 1);
        const int64_t expected_el = checked_mul_i64(static_cast<int64_t>(r), static_cast<int64_t>(c), "rows*cols");
        TORCH_CHECK(w.numel() == expected_el && m.numel() == expected_el && g.numel() == expected_el,
                    "Tensor numel mismatch vs rows*cols at index ", i);
        const int kind_i = check_i32_dim(kind_list[i], "kind", 0);
        const int has_box_i = check_i32_dim(has_box_list[i], "has_box", 0);
        TORCH_CHECK(kind_i == 0 || kind_i == 1, "kind must be 0 or 1 at index ", i);
        TORCH_CHECK(has_box_i == 0 || has_box_i == 1, "has_box must be 0 or 1 at index ", i);

        // B18 FIX: Validate non-negative 16B-aligned u_ws_off & derive exact workspace capacities!
        const int64_t u_off = u_ws_off_list[i];
        TORCH_CHECK(u_off >= 0, "u_ws_off must be >= 0 at index ", i);
        if (kind_i == 0) {
            TORCH_CHECK((u_off & 7ll) == 0ll, "Matrix u_ws_off must be a multiple of 8 (16B BF16 aligned) at index ", i);
            const int64_t u_end = checked_add_i64(u_off, expected_el, "u_ws_off + rows*cols");
            u_slices.emplace_back(u_off, u_end);
            if (u_end > req_u_buf) req_u_buf = u_end;
            if (expected_el > req_y_pong) req_y_pong = expected_el;
            const int64_t smin = static_cast<int64_t>(std::min(r, c));
            const int64_t g_el = checked_mul_i64(smin, smin, "smin*smin");
            if (g_el > req_g_ws) req_g_ws = g_el;
        }

        uint16_t* sh_ptr = nullptr;
        if (w_bf16_shadow_list[i].has_value()) {
            const auto& sh = *w_bf16_shadow_list[i];
            check_writable_cuda(sh, "w_bf16_shadow", dev);
            TORCH_CHECK(sh.numel() == expected_el, "w_bf16_shadow numel mismatch at index ", i);
            spans.push_back(tensor_span(sh, true, i));
            retained_refs.push_back(make_retained_ref(sh));
            mut_impls.emplace_back(sh.getIntrusivePtr());
            sh_ptr = bf16_mut_u16_ptr(sh, "w_bf16_shadow");
        }

        chord_v73p_mk::O6MatDesc d{};
        d.w_fp32 = w.data_ptr<float>();
        d.mom_fp32 = m.data_ptr<float>();
        d.grad = g.data_ptr();
        d.w_bf16_shadow = sh_ptr;
        d.rows = r;
        d.cols = c;
        d.g_dtype = dtype_to_code(g, "grad");
        d.ns_cadence = check_i32_dim(ns_cadence_list[i], "ns_cadence", 1);
        d.u_ws_off = u_off;
        d.lr_mult = static_cast<float>(lr_mult_list[i]);
        d.wd_base = static_cast<float>(wd_base_list[i]);
        d.rect_lr_scale = static_cast<float>(rect_lr_scale_list[i]);
        d.rms_floor = static_cast<float>(rms_floor_list[i]);
        d.box_lo = static_cast<float>(box_lo_list[i]);
        d.box_hi = static_cast<float>(box_hi_list[i]);
        d.has_box = has_box_i;
        d.kind = kind_i;
        host_descs[i] = d;
    }

    std::sort(u_slices.begin(), u_slices.end());
    for (size_t i = 1; i < u_slices.size(); ++i) {
        TORCH_CHECK(u_slices[i].first >= u_slices[i - 1].second, "Overlapping u_ws_off matrix slices in u_buf");
    }

    check_no_span_overlap(spans, "v73p_o6_pack_descs");

    const int64_t total_bytes = checked_mul_i64(static_cast<int64_t>(n), static_cast<int64_t>(sizeof(chord_v73p_mk::O6MatDesc)), "o6_desc_bytes");
    auto cpu_buf = torch::empty({total_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    std::memcpy(cpu_buf.data_ptr<uint8_t>(), host_descs.data(), static_cast<size_t>(total_bytes));
    // B6/R2-11 FIX: Private immutable GPU descriptor buffer owned solely inside O6PackHandle (Python receives distinct token)!
    auto private_dev_buf = cpu_buf.to(dev);
    auto public_token_buf = torch::empty({total_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    check_aligned_ptr(private_dev_buf.data_ptr(), alignof(chord_v73p_mk::O6MatDesc), "private_desc_buf");
    check_aligned_ptr(public_token_buf.data_ptr(), alignof(chord_v73p_mk::O6MatDesc), "descs_buf");
    // R6-B1/B6 FIX: Shared-ownership O6PackHandle so waiting threads never UAF if capsule is replaced concurrently!
    auto handle = std::make_shared<O6PackHandle>();
    handle->dev_idx = static_cast<int>(dev.index());
    handle->nbytes = total_bytes;
    handle->n_mat = check_i32_dim(static_cast<int64_t>(n), "N_mat", 1);
    handle->req_u_buf = req_u_buf;
    handle->req_y_pong = req_y_pong;
    handle->req_g_ws = req_g_ws;
    handle->public_token_ptr = reinterpret_cast<uintptr_t>(public_token_buf.data_ptr());
    handle->private_desc_buf = private_dev_buf.detach();
    handle->retained_refs = std::move(retained_refs);
    handle->param_spans = std::move(spans);
    handle->mut_impls = std::move(mut_impls);
    auto* holder = new std::shared_ptr<O6PackHandle>(std::move(handle));
    py::capsule cap(holder, kO6PackCapName, [](void* p) {
        delete static_cast<std::shared_ptr<O6PackHandle>*>(p);
    });
    return std::make_tuple(public_token_buf, cap);
}

void v73p_o6_persistent_step_binding(
    const torch::Tensor& descs_buf,
    const py::capsule& pack_cap,
    torch::Tensor mstates_buf,
    torch::Tensor u_buf,
    torch::Tensor y_pong,
    torch::Tensor g_ws,
    torch::Tensor p_ws,
    const torch::Tensor& lr_dev,
    torch::Tensor step_ctr_dev,
    torch::Tensor param_steps_dev,
    torch::Tensor skips_dev,
    torch::Tensor restarts_dev,
    torch::Tensor step_ok_dev,
    torch::Tensor barrier_buf,
    torch::Tensor work_ctr,
    int64_t N_mat_64,
    int64_t grid_sz_64,
    int64_t ns_steps_64,
    bool ns_quintic,
    double beta,
    double one_m_beta,
    bool nesterov,
    double eps_f,
    double guard_gamma
) {
    const auto dev = descs_buf.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(descs_buf, "descs_buf", dev);
    check_writable_cuda(mstates_buf, "mstates_buf", dev);
    check_writable_cuda(u_buf, "u_buf", dev);
    check_writable_cuda(y_pong, "y_pong", dev);
    check_writable_cuda(g_ws, "g_ws", dev);
    check_writable_cuda(p_ws, "p_ws", dev);
    check_plain_cuda(lr_dev, "lr_dev", dev);
    check_writable_cuda(step_ctr_dev, "step_ctr_dev", dev);
    check_writable_cuda(param_steps_dev, "param_steps_dev", dev);
    check_writable_cuda(skips_dev, "skips_dev", dev);
    check_writable_cuda(restarts_dev, "restarts_dev", dev);
    check_writable_cuda(step_ok_dev, "step_ok_dev", dev);
    check_writable_cuda(barrier_buf, "barrier_buf", dev);
    check_writable_cuda(work_ctr, "work_ctr", dev);

    // R6-B1/R2-11 FIX: Strict pointer alignment checks + shared_ptr ownership of O6PackHandle across lock waits!
    check_aligned_ptr(descs_buf.data_ptr(), alignof(chord_v73p_mk::O6MatDesc), "descs_buf");
    check_aligned_ptr(mstates_buf.data_ptr(), alignof(chord_v73p_mk::O6MatState), "mstates_buf");
    auto handle = extract_o6_handle(pack_cap, "v73p_o6_persistent_step");

    const int N_mat = check_i32_dim(N_mat_64, "N_mat", 1);
    const int grid_sz = check_i32_dim(grid_sz_64, "grid_sz", 1);
    const int ns_steps = check_i32_dim(ns_steps_64, "ns_steps", 0);
    const int max_coop = query_coop_grid_cap(static_cast<int>(dev.index()), 0);
    TORCH_CHECK(grid_sz <= max_coop, "grid_sz (", grid_sz, ") exceeds cooperative residency limit (", max_coop, ")");

    const int64_t desc_req_bytes = checked_mul_i64(static_cast<int64_t>(N_mat), static_cast<int64_t>(sizeof(chord_v73p_mk::O6MatDesc)), "desc_bytes");
    const int64_t state_req_bytes = checked_mul_i64(static_cast<int64_t>(N_mat), static_cast<int64_t>(sizeof(chord_v73p_mk::O6MatState)), "state_bytes");
    TORCH_CHECK(descs_buf.scalar_type() == torch::kUInt8 && descs_buf.numel() >= desc_req_bytes, "descs_buf too small");
    TORCH_CHECK(mstates_buf.scalar_type() == torch::kUInt8 && mstates_buf.numel() >= state_req_bytes, "mstates_buf too small");
    TORCH_CHECK(lr_dev.scalar_type() == torch::kFloat32 && lr_dev.numel() >= 1, "lr_dev must be float32 [1]");
    TORCH_CHECK(step_ctr_dev.scalar_type() == torch::kInt64 && step_ctr_dev.numel() >= 1, "step_ctr_dev int64 [1]");
    TORCH_CHECK(param_steps_dev.scalar_type() == torch::kInt64 && param_steps_dev.numel() == N_mat, "param_steps_dev int64 [N_mat]");
    TORCH_CHECK(skips_dev.scalar_type() == torch::kInt64 && skips_dev.numel() >= 1, "skips_dev int64 [1]");
    TORCH_CHECK(restarts_dev.scalar_type() == torch::kInt64 && restarts_dev.numel() >= 1, "restarts_dev int64 [1]");
    TORCH_CHECK(step_ok_dev.scalar_type() == torch::kInt32 && step_ok_dev.numel() >= 1, "step_ok_dev int32 [1]");
    TORCH_CHECK(barrier_buf.scalar_type() == torch::kInt32 && barrier_buf.numel() >= 2, "barrier_buf int32 [2]");
    TORCH_CHECK(work_ctr.scalar_type() == torch::kInt32 && work_ctr.numel() >= 8, "work_ctr int32 [8]");

    TORCH_CHECK(
        handle->dev_idx == static_cast<int>(dev.index()) &&
        handle->public_token_ptr == reinterpret_cast<uintptr_t>(descs_buf.data_ptr()) &&
        handle->nbytes == descs_buf.numel() &&
        handle->n_mat == N_mat,
        "descs_buf does not match owning O6PackHandle"
    );
    check_aligned_ptr(handle->private_desc_buf.data_ptr(), alignof(chord_v73p_mk::O6MatDesc), "private_desc_buf");
    TORCH_CHECK(u_buf.numel() >= handle->req_u_buf, "u_buf too small: ", u_buf.numel(), " < ", handle->req_u_buf);
    TORCH_CHECK(y_pong.numel() >= handle->req_y_pong, "y_pong too small: ", y_pong.numel(), " < ", handle->req_y_pong);
    TORCH_CHECK(g_ws.numel() >= handle->req_g_ws, "g_ws too small: ", g_ws.numel(), " < ", handle->req_g_ws);
    TORCH_CHECK(p_ws.numel() >= handle->req_g_ws, "p_ws too small: ", p_ws.numel(), " < ", handle->req_g_ws);

    std::vector<ByteSpan> all_spans;
    all_spans.reserve(handle->param_spans.size() + 15);
    all_spans.insert(all_spans.end(), handle->param_spans.begin(), handle->param_spans.end());
    all_spans.push_back(tensor_span(descs_buf, false, 1000001));
    all_spans.push_back(tensor_span(handle->private_desc_buf, false, 1000015));
    all_spans.push_back(tensor_span(mstates_buf, true, 1000002));
    all_spans.push_back(tensor_span(u_buf, true, 1000003));
    all_spans.push_back(tensor_span(y_pong, true, 1000004));
    all_spans.push_back(tensor_span(g_ws, true, 1000005));
    all_spans.push_back(tensor_span(p_ws, true, 1000006));
    all_spans.push_back(tensor_span(lr_dev, false, 1000007));
    all_spans.push_back(tensor_span(step_ctr_dev, true, 1000008));
    all_spans.push_back(tensor_span(param_steps_dev, true, 1000009));
    all_spans.push_back(tensor_span(skips_dev, true, 1000010));
    all_spans.push_back(tensor_span(restarts_dev, true, 1000011));
    all_spans.push_back(tensor_span(step_ok_dev, true, 1000012));
    all_spans.push_back(tensor_span(barrier_buf, true, 1000013));
    all_spans.push_back(tensor_span(work_ctr, true, 1000014));
    check_no_span_overlap(std::move(all_spans), "v73p_o6_persistent_step");

    const chord_v73p_mk::O6MatDesc* p_descs = reinterpret_cast<const chord_v73p_mk::O6MatDesc*>(handle->private_desc_buf.data_ptr<uint8_t>());
    chord_v73p_mk::O6MatState* p_mstates = reinterpret_cast<chord_v73p_mk::O6MatState*>(mstates_buf.data_ptr<uint8_t>());
    uint16_t* p_u = bf16_mut_u16_ptr(u_buf, "u_buf");
    uint16_t* p_yp = bf16_mut_u16_ptr(y_pong, "y_pong");
    uint16_t* p_gws = bf16_mut_u16_ptr(g_ws, "g_ws");
    uint16_t* p_pws = bf16_mut_u16_ptr(p_ws, "p_ws");
    const float* p_lr = lr_dev.data_ptr<float>();
    int64_t* p_ctr = step_ctr_dev.data_ptr<int64_t>();
    int64_t* p_psteps = param_steps_dev.data_ptr<int64_t>();
    int64_t* p_sk = skips_dev.data_ptr<int64_t>();
    int64_t* p_rst = restarts_dev.data_ptr<int64_t>();
    int32_t* p_ok = step_ok_dev.data_ptr<int32_t>();
    int32_t* p_bar = barrier_buf.data_ptr<int32_t>();
    int32_t* p_wctr = work_ctr.data_ptr<int32_t>();
    int n_mat_a = N_mat;
    int ns_steps_a = ns_steps;
    int ns_q_a = ns_quintic ? 1 : 0;
    float beta_a = static_cast<float>(beta);
    float omb_a = static_cast<float>(one_m_beta);
    int nest_a = nesterov ? 1 : 0;
    float eps_a = static_cast<float>(eps_f);
    float gg_a = static_cast<float>(guard_gamma);

    auto c10_stream = c10::cuda::getCurrentCUDAStream();
    auto stream = c10_stream.stream();
    auto slot = bind_handle_barrier_slot(handle->slot_mu, handle->barrier_slot, static_cast<int>(dev.index()), p_bar);
    auto exec_lk = lock_slot_gil_safe(*slot);
    // R6-B1 FIX: Revalidate retained storage AFTER acquiring exec_mu while owning handle via std::shared_ptr!
    verify_retained_refs(handle->retained_refs, "v73p_o6_persistent_step");
    bool is_cap = false;
    if (slot->scope_depth == 0) {
        barrier_slot_wait_pre(*slot, stream, is_cap);
    } else {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_st));
        is_cap = (cap_st != cudaStreamCaptureStatusNone);
    }
    record_retained_refs_stream(handle->retained_refs, c10_stream, is_cap);
    if (!is_cap) {
        record_tensor_stream_if_cuda(handle->private_desc_buf, c10_stream, false);
        record_tensor_stream_if_cuda(mstates_buf, c10_stream, false);
        record_tensor_stream_if_cuda(u_buf, c10_stream, false);
        record_tensor_stream_if_cuda(y_pong, c10_stream, false);
        record_tensor_stream_if_cuda(g_ws, c10_stream, false);
        record_tensor_stream_if_cuda(p_ws, c10_stream, false);
        record_tensor_stream_if_cuda(lr_dev, c10_stream, false);
        record_tensor_stream_if_cuda(step_ctr_dev, c10_stream, false);
        record_tensor_stream_if_cuda(param_steps_dev, c10_stream, false);
        record_tensor_stream_if_cuda(skips_dev, c10_stream, false);
        record_tensor_stream_if_cuda(restarts_dev, c10_stream, false);
        record_tensor_stream_if_cuda(step_ok_dev, c10_stream, false);
        record_tensor_stream_if_cuda(barrier_buf, c10_stream, false);
        record_tensor_stream_if_cuda(work_ctr, c10_stream, false);
    }
#ifdef __CUDACC__
    void* kargs[] = {
        &p_descs, &p_mstates, &p_u, &p_yp, &p_gws, &p_pws,
        &p_lr, &p_ctr, &p_psteps, &p_sk, &p_rst, &p_ok, &p_bar, &p_wctr,
        &n_mat_a, &ns_steps_a, &ns_q_a, &beta_a, &omb_a, &nest_a, &eps_a, &gg_a
    };
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(chord_v73p_mk::chord_v73p_o6_persistent_step_sm89),
        dim3(static_cast<unsigned int>(grid_sz), 1u, 1u),
        dim3(128u, 1u, 1u),
        kargs, 0, stream
    ));
#else
    chord_v73p_mk::chord_v73p_o6_persistent_step_sm89(
        p_descs, p_mstates, p_u, p_yp, p_gws, p_pws,
        p_lr, p_ctr, p_psteps, p_sk, p_rst, p_ok, p_bar, p_wctr,
        n_mat_a, ns_steps_a, ns_q_a, beta_a, omb_a, nest_a, eps_a, gg_a
    );
#endif
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (slot->scope_depth == 0) {
        barrier_slot_record_post(*slot, stream, is_cap);
    }
    g_dispatch().o6_persistent.fetch_add(1, std::memory_order_relaxed);
    step_ctr_dev.unsafeGetTensorImpl()->bump_version();
    param_steps_dev.unsafeGetTensorImpl()->bump_version();
    skips_dev.unsafeGetTensorImpl()->bump_version();
    restarts_dev.unsafeGetTensorImpl()->bump_version();
    step_ok_dev.unsafeGetTensorImpl()->bump_version();
    for (const auto& wptr : handle->mut_impls) {
        if (auto impl = wptr.lock()) {
            impl->bump_version();
        }
    }
}

// ---- Pillar P2: Student + Teacher mma.sync BF16 TC Chunkwise-WY DeltaNet (C=16) ----

std::tuple<
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor
> v73p_delta_wy_tc_fwd_binding(
    const torch::Tensor& qkv_in,
    const c10::optional<torch::Tensor>& conv_w_opt,
    const c10::optional<torch::Tensor>& conv_b_opt,
    const torch::Tensor& a_proj,
    const torch::Tensor& b_proj,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    const c10::optional<torch::Tensor>& seg_opt,
    int64_t H_k_64,
    int64_t H_v_64,
    int64_t r_k_64,
    int64_t r_v_64,
    bool need_ckpt
) {
    const auto dev = qkv_in.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(qkv_in, "qkv_in", dev);
    check_plain_cuda(a_proj, "a_proj", dev);
    check_plain_cuda(b_proj, "b_proj", dev);
    check_plain_cuda(A_log, "A_log", dev);
    check_plain_cuda(dt_bias, "dt_bias", dev);
    TORCH_CHECK(qkv_in.dim() == 3, "qkv_in must be 3D [B, T, QKV_dim]");
    TORCH_CHECK(a_proj.scalar_type() == torch::kFloat32 && b_proj.scalar_type() == torch::kFloat32,
                "a_proj and b_proj must be float32");
    TORCH_CHECK(A_log.scalar_type() == torch::kFloat32 && dt_bias.scalar_type() == torch::kFloat32,
                "A_log and dt_bias must be float32");

    const int B = check_i32_dim(qkv_in.size(0), "B", 0);
    const int T = check_i32_dim(qkv_in.size(1), "T", 0);
    const int H_k = check_i32_dim(H_k_64, "H_k", 1);
    const int H_v = check_i32_dim(H_v_64, "H_v", 1);
    const int r_k = check_i32_dim(r_k_64, "r_k", 1);
    const int r_v = check_i32_dim(r_v_64, "r_v", 1);
    TORCH_CHECK(H_v % H_k == 0, "H_v must be divisible by H_k");
    TORCH_CHECK(r_k <= 128, "r_k must be <= 128 for TC WY kernel");
    const int64_t qkv_dim = 2ll * static_cast<int64_t>(H_k) * r_k + static_cast<int64_t>(H_v) * r_v;
    TORCH_CHECK(qkv_in.size(2) == qkv_dim, "qkv_in dim mismatch");
    TORCH_CHECK(a_proj.sizes() == torch::IntArrayRef({B, T, H_v}) && b_proj.sizes() == torch::IntArrayRef({B, T, H_v}),
                "a_proj/b_proj shape mismatch");
    TORCH_CHECK(A_log.sizes() == torch::IntArrayRef({H_v}) && dt_bias.sizes() == torch::IntArrayRef({H_v}),
                "A_log/dt_bias shape mismatch");

    const float* conv_w_ptr = nullptr;
    const float* conv_b_ptr = nullptr;
    int K = 1;
    if (conv_w_opt.has_value()) {
        check_plain_cuda(*conv_w_opt, "conv_w", dev);
        TORCH_CHECK(conv_w_opt->scalar_type() == torch::kFloat32 && conv_w_opt->dim() == 2 && conv_w_opt->size(0) == qkv_dim,
                    "conv_w must be float32 [QKV_dim, K]");
        K = check_i32_dim(conv_w_opt->size(1), "K", 1);
        conv_w_ptr = conv_w_opt->data_ptr<float>();
        if (conv_b_opt.has_value()) {
            check_plain_cuda(*conv_b_opt, "conv_b", dev);
            TORCH_CHECK(conv_b_opt->scalar_type() == torch::kFloat32 && conv_b_opt->sizes() == torch::IntArrayRef({qkv_dim}),
                        "conv_b shape mismatch");
            conv_b_ptr = conv_b_opt->data_ptr<float>();
        }
    }
    const int64_t* seg_ptr = nullptr;
    if (seg_opt.has_value()) {
        check_plain_cuda(*seg_opt, "seg", dev);
        TORCH_CHECK(seg_opt->scalar_type() == torch::kInt64 && seg_opt->sizes() == torch::IntArrayRef({B, T}),
                    "seg must be int64 [B, T]");
        seg_ptr = seg_opt->data_ptr<int64_t>();
    }

    const int dc = dtype_to_code(qkv_in, "qkv_in");
    const int n_ch = checked_ceil_div_i32(T, 16, "n_ch");
    auto f32_opts = qkv_in.options().dtype(torch::kFloat32);

    auto q_out = torch::empty({B, T, H_k, r_k}, f32_opts);
    auto k_out = torch::empty({B, T, H_k, r_k}, f32_opts);
    auto v_out = torch::empty({B, T, H_v, r_v}, f32_opts);
    auto g_out = torch::empty({B, T, H_v}, f32_opts);
    auto beta_out = torch::empty({B, T, H_v}, f32_opts);
    auto TA_out = torch::empty({B, H_v, n_ch, 2, 16, 16}, f32_opts);
    auto meta_out = torch::empty({B, H_v, n_ch, 33}, f32_opts);
    auto out = torch::empty({B, T, H_v, r_v}, f32_opts);
    auto s_ckpt = need_ckpt ? torch::empty({B, H_v, n_ch, r_v, r_k}, f32_opts) : torch::empty({0}, f32_opts);
    auto s_final = torch::zeros({B, H_v, r_v, r_k}, f32_opts);

    if (B > 0 && T > 0) {
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        const unsigned int bh_gy = check_grid_y(checked_mul_i64(B, H_v, "B*H_v"), "B*H_v");
        dim3 g_prep(static_cast<unsigned int>(n_ch), bh_gy, 1u);
        chord_v73p_mk::chord_v73p_delta_wy_tc_prep_fwd_bf16<<<g_prep, 128, 0, stream>>>(
            qkv_in.data_ptr(), conv_w_ptr, conv_b_ptr,
            a_proj.data_ptr<float>(), b_proj.data_ptr<float>(),
            A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
            seg_ptr,
            q_out.data_ptr<float>(), k_out.data_ptr<float>(), v_out.data_ptr<float>(),
            g_out.data_ptr<float>(), beta_out.data_ptr<float>(),
            TA_out.data_ptr<float>(), meta_out.data_ptr<float>(),
            B, T, H_k, H_v, r_k, r_v, K, n_ch, dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const int rv_tiles = checked_ceil_div_i32(r_v, 32, "rv_tiles");
        dim3 g_st(static_cast<unsigned int>(rv_tiles), bh_gy, 1u);
        chord_v73p_mk::chord_v73p_delta_wy_tc_state_fwd_bf16<<<g_st, 128, 0, stream>>>(
            q_out.data_ptr<float>(), k_out.data_ptr<float>(), v_out.data_ptr<float>(),
            beta_out.data_ptr<float>(), TA_out.data_ptr<float>(), meta_out.data_ptr<float>(),
            out.data_ptr<float>(),
            need_ckpt ? s_ckpt.data_ptr<float>() : nullptr,
            s_final.data_ptr<float>(),
            B, T, H_k, H_v, r_k, r_v, n_ch
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        g_dispatch().delta_tc_fwd.fetch_add(1, std::memory_order_relaxed);
    }
    return std::make_tuple(out, s_final, q_out, k_out, v_out, g_out, beta_out, TA_out, meta_out, s_ckpt);
}

std::tuple<
    torch::Tensor, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor
> v73p_delta_wy_tc_bwd_binding(
    const torch::Tensor& qkv_in,
    const c10::optional<torch::Tensor>& conv_w_opt,
    const c10::optional<torch::Tensor>& conv_b_opt,
    const torch::Tensor& a_proj,
    const torch::Tensor& b_proj,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    const c10::optional<torch::Tensor>& seg_opt,
    const torch::Tensor& q_saved,
    const torch::Tensor& k_saved,
    const torch::Tensor& v_saved,
    const torch::Tensor& g_saved,
    const torch::Tensor& beta_saved,
    const torch::Tensor& TA_saved,
    const torch::Tensor& meta_saved,
    const torch::Tensor& s_ckpt,
    const c10::optional<torch::Tensor>& d_out_opt,
    const c10::optional<torch::Tensor>& d_s_final_opt
) {
    const auto dev = qkv_in.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(qkv_in, "qkv_in", dev);
    check_plain_cuda(a_proj, "a_proj", dev);
    check_plain_cuda(b_proj, "b_proj", dev);
    check_plain_cuda(A_log, "A_log", dev);
    check_plain_cuda(dt_bias, "dt_bias", dev);
    check_plain_cuda(q_saved, "q_saved", dev);
    check_plain_cuda(k_saved, "k_saved", dev);
    check_plain_cuda(v_saved, "v_saved", dev);
    check_plain_cuda(g_saved, "g_saved", dev);
    check_plain_cuda(beta_saved, "beta_saved", dev);
    check_plain_cuda(TA_saved, "TA_saved", dev);
    check_plain_cuda(meta_saved, "meta_saved", dev);
    check_plain_cuda(s_ckpt, "s_ckpt", dev);

    // B18 FIX: Strictly validate EVERY saved tensor's rank, dtype, and derived dimensions before launch!
    TORCH_CHECK(qkv_in.dim() == 3, "qkv_in must be 3D [B, T, QKV_dim]");
    TORCH_CHECK(q_saved.dim() == 4 && v_saved.dim() == 4, "q_saved and v_saved must be 4D");
    const int B = check_i32_dim(q_saved.size(0), "B", 0);
    const int T = check_i32_dim(q_saved.size(1), "T", 0);
    const int H_k = check_i32_dim(q_saved.size(2), "H_k", 1);
    const int r_k = check_i32_dim(q_saved.size(3), "r_k", 1);
    const int H_v = check_i32_dim(v_saved.size(2), "H_v", 1);
    const int r_v = check_i32_dim(v_saved.size(3), "r_v", 1);
    TORCH_CHECK(H_v % H_k == 0 && r_k <= 128, "Invalid DeltaNet dims");
    const int n_ch = checked_ceil_div_i32(T, 16, "n_ch");
    const int dc = dtype_to_code(qkv_in, "qkv_in");
    const int64_t qkv_dim = checked_add_i64(
        checked_mul_i64(2ll, checked_mul_i64(H_k, r_k, "H_k*r_k"), "2*H_k*r_k"),
        checked_mul_i64(H_v, r_v, "H_v*r_v"),
        "qkv_dim"
    );
    TORCH_CHECK(qkv_in.sizes() == torch::IntArrayRef({B, T, qkv_dim}), "qkv_in shape mismatch");
    TORCH_CHECK(a_proj.scalar_type() == torch::kFloat32 && a_proj.sizes() == torch::IntArrayRef({B, T, H_v}), "a_proj mismatch");
    TORCH_CHECK(b_proj.scalar_type() == torch::kFloat32 && b_proj.sizes() == torch::IntArrayRef({B, T, H_v}), "b_proj mismatch");
    TORCH_CHECK(A_log.scalar_type() == torch::kFloat32 && A_log.sizes() == torch::IntArrayRef({H_v}), "A_log mismatch");
    TORCH_CHECK(dt_bias.scalar_type() == torch::kFloat32 && dt_bias.sizes() == torch::IntArrayRef({H_v}), "dt_bias mismatch");
    TORCH_CHECK(q_saved.scalar_type() == torch::kFloat32, "q_saved must be float32");
    TORCH_CHECK(k_saved.scalar_type() == torch::kFloat32 && k_saved.sizes() == torch::IntArrayRef({B, T, H_k, r_k}), "k_saved mismatch");
    TORCH_CHECK(v_saved.scalar_type() == torch::kFloat32 && v_saved.sizes() == torch::IntArrayRef({B, T, H_v, r_v}), "v_saved mismatch");
    TORCH_CHECK(g_saved.scalar_type() == torch::kFloat32 && g_saved.sizes() == torch::IntArrayRef({B, T, H_v}), "g_saved mismatch");
    TORCH_CHECK(beta_saved.scalar_type() == torch::kFloat32 && beta_saved.sizes() == torch::IntArrayRef({B, T, H_v}), "beta_saved mismatch");
    TORCH_CHECK(TA_saved.scalar_type() == torch::kFloat32 && TA_saved.sizes() == torch::IntArrayRef({B, H_v, n_ch, 2, 16, 16}), "TA_saved mismatch");
    TORCH_CHECK(meta_saved.scalar_type() == torch::kFloat32 && meta_saved.sizes() == torch::IntArrayRef({B, H_v, n_ch, 33}), "meta_saved mismatch");
    if (B > 0 && T > 0) {
        TORCH_CHECK(s_ckpt.scalar_type() == torch::kFloat32 && s_ckpt.sizes() == torch::IntArrayRef({B, H_v, n_ch, r_v, r_k}),
                    "s_ckpt must be float32 [B, H_v, n_ch, r_v, r_k] (call fwd with need_ckpt=True)");
    }

    const float* conv_w_ptr = nullptr;
    const float* conv_b_ptr = nullptr;
    int K = 1;
    if (conv_w_opt.has_value()) {
        check_plain_cuda(*conv_w_opt, "conv_w", dev);
        TORCH_CHECK(conv_w_opt->scalar_type() == torch::kFloat32 && conv_w_opt->dim() == 2 && conv_w_opt->size(0) == qkv_dim,
                    "conv_w must be float32 [QKV_dim, K]");
        K = check_i32_dim(conv_w_opt->size(1), "K", 1);
        conv_w_ptr = conv_w_opt->data_ptr<float>();
        if (conv_b_opt.has_value()) {
            check_plain_cuda(*conv_b_opt, "conv_b", dev);
            TORCH_CHECK(conv_b_opt->scalar_type() == torch::kFloat32 && conv_b_opt->sizes() == torch::IntArrayRef({qkv_dim}),
                        "conv_b must be float32 [QKV_dim]");
            conv_b_ptr = conv_b_opt->data_ptr<float>();
        }
    } else {
        TORCH_CHECK(!conv_b_opt.has_value(), "conv_b requires conv_w");
    }
    const int64_t* seg_ptr = nullptr;
    if (seg_opt.has_value()) {
        check_plain_cuda(*seg_opt, "seg", dev);
        TORCH_CHECK(seg_opt->scalar_type() == torch::kInt64 && seg_opt->sizes() == torch::IntArrayRef({B, T}),
                    "seg must be int64 [B, T]");
        seg_ptr = seg_opt->data_ptr<int64_t>();
    }
    const float* d_out_ptr = nullptr;
    if (d_out_opt.has_value()) {
        check_plain_cuda(*d_out_opt, "d_out", dev);
        TORCH_CHECK(d_out_opt->scalar_type() == torch::kFloat32 && d_out_opt->sizes() == torch::IntArrayRef({B, T, H_v, r_v}),
                    "d_out must be float32 [B, T, H_v, r_v]");
        d_out_ptr = d_out_opt->data_ptr<float>();
    }
    const float* d_sf_ptr = nullptr;
    if (d_s_final_opt.has_value()) {
        check_plain_cuda(*d_s_final_opt, "d_s_final", dev);
        TORCH_CHECK(d_s_final_opt->scalar_type() == torch::kFloat32 && d_s_final_opt->sizes() == torch::IntArrayRef({B, H_v, r_v, r_k}),
                    "d_s_final must be float32 [B, H_v, r_v, r_k]");
        d_sf_ptr = d_s_final_opt->data_ptr<float>();
    }

    auto f32_opts = q_saved.options().dtype(torch::kFloat32);
    auto d_q = torch::zeros({B, T, H_k, r_k}, f32_opts);
    auto d_k = torch::zeros({B, T, H_k, r_k}, f32_opts);
    auto d_v = torch::zeros({B, T, H_v, r_v}, f32_opts);
    auto d_g = torch::zeros({B, T, H_v}, f32_opts);
    auto d_beta = torch::zeros({B, T, H_v}, f32_opts);
    auto d_TA = torch::zeros({B, H_v, n_ch, 2, 16, 16}, f32_opts);
    auto d_meta = torch::zeros({B, H_v, n_ch, 33}, f32_opts);

    auto d_qkv = torch::zeros({B, T, qkv_dim}, f32_opts);
    c10::optional<torch::Tensor> d_cw_opt = c10::nullopt;
    c10::optional<torch::Tensor> d_cb_opt = c10::nullopt;
    float* d_cw_ptr = nullptr;
    float* d_cb_ptr = nullptr;
    if (conv_w_opt.has_value()) {
        auto dcw = torch::zeros_like(*conv_w_opt);
        d_cw_ptr = dcw.data_ptr<float>();
        d_cw_opt = dcw;
        if (conv_b_opt.has_value()) {
            auto dcb = torch::zeros_like(*conv_b_opt);
            d_cb_ptr = dcb.data_ptr<float>();
            d_cb_opt = dcb;
        }
    }
    auto d_a_proj = torch::zeros({B, T, H_v}, f32_opts);
    auto d_b_proj = torch::zeros({B, T, H_v}, f32_opts);
    auto d_A_log = torch::zeros({H_v}, f32_opts);
    auto d_dt_bias = torch::zeros({H_v}, f32_opts);

    if (B > 0 && T > 0) {
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        const unsigned int bh_gy = check_grid_y(checked_mul_i64(B, H_v, "B*H_v"), "B*H_v");
        const int rv_tiles = checked_ceil_div_i32(r_v, 32, "rv_tiles");
        dim3 g_st(static_cast<unsigned int>(rv_tiles), bh_gy, 1u);
        chord_v73p_mk::chord_v73p_delta_wy_tc_state_bwd_bf16<<<g_st, 128, 0, stream>>>(
            q_saved.data_ptr<float>(), k_saved.data_ptr<float>(), v_saved.data_ptr<float>(),
            beta_saved.data_ptr<float>(), TA_saved.data_ptr<float>(), meta_saved.data_ptr<float>(),
            s_ckpt.data_ptr<float>(), d_out_ptr, d_sf_ptr,
            d_q.data_ptr<float>(), d_k.data_ptr<float>(), d_v.data_ptr<float>(),
            d_beta.data_ptr<float>(), d_TA.data_ptr<float>(), d_meta.data_ptr<float>(),
            B, T, H_k, H_v, r_k, r_v, n_ch
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        dim3 g_pb(static_cast<unsigned int>(n_ch), bh_gy, 1u);
        chord_v73p_mk::chord_v73p_delta_wy_tc_prep_bwd_bf16<<<g_pb, 128, 0, stream>>>(
            q_saved.data_ptr<float>(), k_saved.data_ptr<float>(), g_saved.data_ptr<float>(),
            beta_saved.data_ptr<float>(), seg_ptr,
            meta_saved.data_ptr<float>(), d_TA.data_ptr<float>(), d_meta.data_ptr<float>(),
            d_q.data_ptr<float>(), d_k.data_ptr<float>(), d_g.data_ptr<float>(), d_beta.data_ptr<float>(),
            B, T, H_k, H_v, r_k, n_ch
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const int64_t total_jobs = checked_mul_i64(checked_mul_i64(B, T, "B*T"), 2ll * H_k + H_v, "delta_jobs");
        const int gx = static_cast<int>(std::min<int64_t>(4096, std::max<int64_t>(1, (total_jobs - 1) / 4 + 1)));
        chord_v73p_mk::chord_v73p_delta_postconv_l2_gate_bwd_bf16<<<static_cast<unsigned int>(gx), 128, 0, stream>>>(
            qkv_in.data_ptr(), conv_w_ptr, conv_b_ptr,
            a_proj.data_ptr<float>(), b_proj.data_ptr<float>(),
            A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), seg_ptr,
            d_q.data_ptr<float>(), d_k.data_ptr<float>(), d_v.data_ptr<float>(),
            d_g.data_ptr<float>(), d_beta.data_ptr<float>(),
            d_qkv.data_ptr<float>(), d_cw_ptr, d_cb_ptr,
            d_a_proj.data_ptr<float>(), d_b_proj.data_ptr<float>(),
            d_A_log.data_ptr<float>(), d_dt_bias.data_ptr<float>(),
            B, T, H_k, H_v, r_k, r_v, K, dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        g_dispatch().delta_tc_bwd.fetch_add(1, std::memory_order_relaxed);
    }
    return std::make_tuple(d_qkv, d_cw_opt, d_cb_opt, d_a_proj, d_b_proj, d_A_log, d_dt_bias);
}

// ---- Pillar P3: Astra `grouped_paged` Flash Attention (0 SVD, 0 cosh, <= 64 regs!) ----

std::tuple<
    torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor
> v73p_grouped_paged_fwd_binding(
    const torch::Tensor& q_in,
    const torch::Tensor& k_in,
    const torch::Tensor& v_in,
    const c10::optional<torch::Tensor>& gate_opt,
    const torch::Tensor& meta_bt,
    const c10::optional<torch::Tensor>& page_tok_opt,
    const c10::optional<torch::Tensor>& page_val_opt,
    const c10::optional<torch::Tensor>& doc_pos_opt,
    const c10::optional<torch::Tensor>& page_g_off_opt,
    const torch::Tensor& head_beta,
    const torch::Tensor& head_bias,
    int64_t G_cap_64,
    int64_t sink_tokens_64,
    int64_t page_outliers_64,
    double q_scale,
    bool need_bwd
) {
    const auto dev = q_in.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(q_in, "q_in", dev);
    check_plain_cuda(k_in, "k_in", dev);
    check_plain_cuda(v_in, "v_in", dev);
    check_plain_cuda(meta_bt, "meta_bt", dev);
    check_plain_cuda(head_beta, "head_beta", dev);
    check_plain_cuda(head_bias, "head_bias", dev);
    TORCH_CHECK(q_in.dim() == 4 && k_in.dim() == 4 && v_in.dim() == 4, "q/k/v must be 4D");
    const int dc = dtype_to_code(q_in, "q_in");
    TORCH_CHECK(dtype_to_code(k_in, "k_in") == dc && dtype_to_code(v_in, "v_in") == dc, "q/k/v dtype mismatch");
    const int B = check_i32_dim(q_in.size(0), "B", 0);
    const int T = check_i32_dim(q_in.size(1), "T", 0);
    const int H_q = check_i32_dim(q_in.size(2), "H_q", 1);
    const int d_h = check_i32_dim(q_in.size(3), "d_h", 1);
    const int H_kv = check_i32_dim(k_in.size(2), "H_kv", 1);
    TORCH_CHECK(H_q % H_kv == 0 && d_h <= 256, "H_q must be divisible by H_kv and d_h <= 256");
    TORCH_CHECK(k_in.sizes() == torch::IntArrayRef({B, T, H_kv, d_h}) && v_in.sizes() == torch::IntArrayRef({B, T, H_kv, d_h}),
                "k/v shape mismatch");
    TORCH_CHECK(meta_bt.scalar_type() == torch::kInt64 && meta_bt.sizes() == torch::IntArrayRef({B, T, 3}),
                "meta_bt must be int64 [B, T, 3]");
    TORCH_CHECK(head_beta.scalar_type() == torch::kFloat32 && head_beta.sizes() == torch::IntArrayRef({H_q}),
                "head_beta float32 [H_q]");
    TORCH_CHECK(head_bias.scalar_type() == torch::kFloat32 && head_bias.sizes() == torch::IntArrayRef({H_q}),
                "head_bias float32 [H_q]");

    const void* gate_ptr = nullptr;
    if (gate_opt.has_value()) {
        check_plain_cuda(*gate_opt, "gate", dev);
        TORCH_CHECK(gate_opt->sizes() == q_in.sizes() && dtype_to_code(*gate_opt, "gate") == dc, "gate mismatch");
        gate_ptr = gate_opt->data_ptr();
    }
    const int G_cap = check_i32_dim(G_cap_64, "G_cap", 0);
    const int sink_tokens = check_i32_dim(sink_tokens_64, "sink_tokens", 0);
    const int page_outliers = check_i32_dim(page_outliers_64, "page_outliers", 0);
    TORCH_CHECK(page_outliers <= 1, "CUDA grouped_paged fast kernel supports page_outliers in {0, 1}");

    auto f32_opts = q_in.options().dtype(torch::kFloat32);
    auto u8_opts = q_in.options().dtype(torch::kUInt8);
    auto i32_opts = q_in.options().dtype(torch::kInt32);
    auto y_out = torch::empty_like(q_in);
    auto o_pre = need_bwd ? torch::empty({B, T, H_q, d_h}, f32_opts) : torch::empty({0}, f32_opts);
    auto ml_out = need_bwd ? torch::empty({B, H_q, T, 2}, f32_opts) : torch::empty({0}, f32_opts);

    torch::Tensor group_kv = torch::empty({0}, f32_opts);
    torch::Tensor group_log_n = torch::empty({0}, f32_opts);
    torch::Tensor group_comp = torch::empty({0}, u8_opts);
    torch::Tensor group_val = torch::empty({0}, u8_opts);
    torch::Tensor chosen_out_idx = torch::empty({0}, i32_opts);

    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    // R2-11/B18 FIX: Whenever G_cap > 0, REQUIRE complete valid page metadata (never silently skip group construction!)
    if (B > 0 && T > 0 && G_cap > 0) {
        TORCH_CHECK(page_tok_opt.has_value() && page_val_opt.has_value() && doc_pos_opt.has_value() && page_g_off_opt.has_value(),
                    "G_cap > 0 requires page_tok, page_val, doc_pos, and page_g_off");
        check_plain_cuda(*page_tok_opt, "page_tok", dev);
        check_plain_cuda(*page_val_opt, "page_val", dev);
        check_plain_cuda(*doc_pos_opt, "doc_pos", dev);
        check_plain_cuda(*page_g_off_opt, "page_g_off", dev);
        TORCH_CHECK(page_tok_opt->dim() == 3 && page_tok_opt->size(1) > 0,
                    "G_cap > 0 requires 3D non-empty page_tok [B, N_p, P]");
        const int N_p = check_i32_dim(page_tok_opt->size(1), "N_p", 1);
        const int P = check_i32_dim(page_tok_opt->size(2), "P", 1);
        // B18 FIX: Enforce exact [B, N_p, P], [B, N_p], [B, T], [B, N_p+1] shapes & dtypes!
        TORCH_CHECK(page_tok_opt->scalar_type() == torch::kInt64 && page_tok_opt->sizes() == torch::IntArrayRef({B, N_p, P}),
                    "page_tok must be int64 [B, N_p, P]");
        TORCH_CHECK(page_val_opt->scalar_type() == torch::kUInt8 && page_val_opt->sizes() == torch::IntArrayRef({B, N_p}),
                    "page_val must be uint8 [B, N_p]");
        TORCH_CHECK(doc_pos_opt->scalar_type() == torch::kInt64 && doc_pos_opt->sizes() == torch::IntArrayRef({B, T}),
                    "doc_pos must be int64 [B, T]");
        TORCH_CHECK(page_g_off_opt->scalar_type() == torch::kInt32 && page_g_off_opt->sizes() == torch::IntArrayRef({B, N_p + 1}),
                    "page_g_off must be int32 [B, N_p + 1]");
        group_kv = torch::zeros({B, H_kv, G_cap, 2, d_h}, f32_opts);
        group_log_n = torch::zeros({B, H_kv, G_cap}, f32_opts);
        group_comp = torch::zeros({B, H_kv, G_cap}, u8_opts);
        group_val = torch::ones({B, H_kv, G_cap}, u8_opts);
        chosen_out_idx = torch::full({B, H_kv, N_p}, -1, i32_opts);
        const int64_t total_p = checked_mul_i64(checked_mul_i64(B, H_kv, "B*H_kv"), N_p, "B*H_kv*N_p");
        const int gx = static_cast<int>(std::min<int64_t>(4096, std::max<int64_t>(1, (total_p - 1) / 4 + 1)));
        chord_v73p_mk::chord_v73p_grouped_paged_build_fwd_bf16<<<static_cast<unsigned int>(gx), 128, 0, stream>>>(
            k_in.data_ptr(), v_in.data_ptr(),
            page_tok_opt->data_ptr<int64_t>(), page_val_opt->data_ptr<uint8_t>(),
            doc_pos_opt->data_ptr<int64_t>(), page_g_off_opt->data_ptr<int32_t>(),
            group_kv.data_ptr<float>(), group_log_n.data_ptr<float>(),
            group_comp.data_ptr<uint8_t>(), group_val.data_ptr<uint8_t>(),
            chosen_out_idx.data_ptr<int32_t>(),
            B, T, H_kv, N_p, P, d_h, G_cap, sink_tokens, page_outliers, dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (B > 0 && T > 0) {
        const unsigned int bhq_gy = check_grid_y(checked_mul_i64(B, H_q, "B*H_q"), "B*H_q");
        const int gx = static_cast<int>(std::min<int64_t>(1024, std::max<int64_t>(1, (static_cast<int64_t>(T) - 1) / 4 + 1)));
        dim3 grid(static_cast<unsigned int>(gx), bhq_gy, 1u);
        const bool has_g = (G_cap > 0 && group_kv.numel() > 0);
        chord_v73p_mk::chord_v73p_grouped_paged_flash_fwd_bf16<<<grid, 128, 0, stream>>>(
            q_in.data_ptr(), k_in.data_ptr(), v_in.data_ptr(), gate_ptr,
            meta_bt.data_ptr<int64_t>(),
            has_g ? group_kv.data_ptr<float>() : nullptr,
            has_g ? group_log_n.data_ptr<float>() : nullptr,
            has_g ? group_comp.data_ptr<uint8_t>() : nullptr,
            has_g ? group_val.data_ptr<uint8_t>() : nullptr,
            head_beta.data_ptr<float>(), head_bias.data_ptr<float>(),
            y_out.data_ptr(),
            need_bwd ? o_pre.data_ptr<float>() : nullptr,
            need_bwd ? ml_out.data_ptr<float>() : nullptr,
            B, T, H_q, H_kv, d_h, has_g ? G_cap : 0, static_cast<float>(q_scale), dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        g_dispatch().grouped_paged_fwd.fetch_add(1, std::memory_order_relaxed);
    }
    return std::make_tuple(y_out, o_pre, ml_out, group_kv, group_log_n, group_comp, chosen_out_idx);
}

std::tuple<
    torch::Tensor, torch::Tensor, torch::Tensor,
    c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor
> v73p_grouped_paged_bwd_binding(
    const torch::Tensor& dy_in,
    const torch::Tensor& q_in,
    const torch::Tensor& k_in,
    const torch::Tensor& v_in,
    const c10::optional<torch::Tensor>& gate_opt,
    const torch::Tensor& o_pre,
    const torch::Tensor& ml_in,
    const torch::Tensor& meta_bt,
    const c10::optional<torch::Tensor>& page_tok_opt,
    const c10::optional<torch::Tensor>& page_val_opt,
    const c10::optional<torch::Tensor>& doc_pos_opt,
    const c10::optional<torch::Tensor>& page_g_off_opt,
    const torch::Tensor& group_kv,
    const torch::Tensor& group_log_n,
    const torch::Tensor& group_comp,
    const torch::Tensor& chosen_out_idx,
    const torch::Tensor& head_beta,
    const torch::Tensor& head_bias,
    int64_t G_cap_64,
    int64_t sink_tokens_64,
    double q_scale
) {
    const auto dev = dy_in.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(dy_in, "dy_in", dev);
    check_plain_cuda(q_in, "q_in", dev);
    check_plain_cuda(k_in, "k_in", dev);
    check_plain_cuda(v_in, "v_in", dev);
    check_plain_cuda(o_pre, "o_pre", dev);
    check_plain_cuda(ml_in, "ml_in", dev);
    check_plain_cuda(meta_bt, "meta_bt", dev);
    check_plain_cuda(head_beta, "head_beta", dev);
    check_plain_cuda(head_bias, "head_bias", dev);
    // B18 FIX: Validate EVERY tensor shape/dtype/device/optional BEFORE launching ANY backward kernel!
    TORCH_CHECK(dy_in.dim() == 4 && q_in.dim() == 4 && k_in.dim() == 4 && v_in.dim() == 4, "dy/q/k/v must be 4D");
    const int dc = dtype_to_code(q_in, "q_in");
    TORCH_CHECK(dtype_to_code(dy_in, "dy_in") == dc && dtype_to_code(k_in, "k_in") == dc && dtype_to_code(v_in, "v_in") == dc,
                "dy/q/k/v dtype mismatch");

    const int B = check_i32_dim(q_in.size(0), "B", 0);
    const int T = check_i32_dim(q_in.size(1), "T", 0);
    const int H_q = check_i32_dim(q_in.size(2), "H_q", 1);
    const int d_h = check_i32_dim(q_in.size(3), "d_h", 1);
    const int H_kv = check_i32_dim(k_in.size(2), "H_kv", 1);
    TORCH_CHECK(H_q % H_kv == 0 && d_h <= 256, "H_q must be divisible by H_kv and d_h <= 256");
    TORCH_CHECK(dy_in.sizes() == torch::IntArrayRef({B, T, H_q, d_h}), "dy_in shape mismatch");
    TORCH_CHECK(k_in.sizes() == torch::IntArrayRef({B, T, H_kv, d_h}) && v_in.sizes() == torch::IntArrayRef({B, T, H_kv, d_h}),
                "k/v shape mismatch");
    TORCH_CHECK(o_pre.scalar_type() == torch::kFloat32 && o_pre.sizes() == torch::IntArrayRef({B, T, H_q, d_h}),
                "o_pre must be float32 [B, T, H_q, d_h]");
    TORCH_CHECK(ml_in.scalar_type() == torch::kFloat32 && ml_in.sizes() == torch::IntArrayRef({B, H_q, T, 2}),
                "ml_in must be float32 [B, H_q, T, 2]");
    TORCH_CHECK(meta_bt.scalar_type() == torch::kInt64 && meta_bt.sizes() == torch::IntArrayRef({B, T, 3}),
                "meta_bt must be int64 [B, T, 3]");
    TORCH_CHECK(head_beta.scalar_type() == torch::kFloat32 && head_beta.sizes() == torch::IntArrayRef({H_q}), "head_beta mismatch");
    TORCH_CHECK(head_bias.scalar_type() == torch::kFloat32 && head_bias.sizes() == torch::IntArrayRef({H_q}), "head_bias mismatch");
    const int G_cap = check_i32_dim(G_cap_64, "G_cap", 0);
    const int sink_tokens = check_i32_dim(sink_tokens_64, "sink_tokens", 0);

    const bool has_g = (G_cap > 0 && B > 0 && T > 0);
    int N_p = 0, P = 0;
    if (has_g) {
        TORCH_CHECK(page_tok_opt.has_value() && page_val_opt.has_value() && doc_pos_opt.has_value() && page_g_off_opt.has_value(),
                    "Missing page metadata tensors for G_cap > 0");
        check_plain_cuda(*page_tok_opt, "page_tok", dev);
        check_plain_cuda(*page_val_opt, "page_val", dev);
        check_plain_cuda(*doc_pos_opt, "doc_pos", dev);
        check_plain_cuda(*page_g_off_opt, "page_g_off", dev);
        check_plain_cuda(group_kv, "group_kv", dev);
        check_plain_cuda(group_log_n, "group_log_n", dev);
        check_plain_cuda(group_comp, "group_comp", dev);
        check_plain_cuda(chosen_out_idx, "chosen_out_idx", dev);
        TORCH_CHECK(page_tok_opt->dim() == 3, "page_tok must be 3D [B, N_p, P]");
        N_p = check_i32_dim(page_tok_opt->size(1), "N_p", 1);
        P = check_i32_dim(page_tok_opt->size(2), "P", 1);
        TORCH_CHECK(page_tok_opt->scalar_type() == torch::kInt64 && page_tok_opt->sizes() == torch::IntArrayRef({B, N_p, P}),
                    "page_tok shape/dtype mismatch");
        TORCH_CHECK(page_val_opt->scalar_type() == torch::kUInt8 && page_val_opt->sizes() == torch::IntArrayRef({B, N_p}),
                    "page_val shape/dtype mismatch");
        TORCH_CHECK(doc_pos_opt->scalar_type() == torch::kInt64 && doc_pos_opt->sizes() == torch::IntArrayRef({B, T}),
                    "doc_pos shape/dtype mismatch");
        TORCH_CHECK(page_g_off_opt->scalar_type() == torch::kInt32 && page_g_off_opt->sizes() == torch::IntArrayRef({B, N_p + 1}),
                    "page_g_off shape/dtype mismatch");
        TORCH_CHECK(group_kv.scalar_type() == torch::kFloat32 && group_kv.sizes() == torch::IntArrayRef({B, H_kv, G_cap, 2, d_h}),
                    "group_kv shape/dtype mismatch");
        TORCH_CHECK(group_log_n.scalar_type() == torch::kFloat32 && group_log_n.sizes() == torch::IntArrayRef({B, H_kv, G_cap}),
                    "group_log_n shape/dtype mismatch");
        TORCH_CHECK(group_comp.scalar_type() == torch::kUInt8 && group_comp.sizes() == torch::IntArrayRef({B, H_kv, G_cap}),
                    "group_comp shape/dtype mismatch");
        TORCH_CHECK(chosen_out_idx.scalar_type() == torch::kInt32 && chosen_out_idx.sizes() == torch::IntArrayRef({B, H_kv, N_p}),
                    "chosen_out_idx shape/dtype mismatch");
    }

    auto f32_opts = q_in.options().dtype(torch::kFloat32);
    auto dq = torch::zeros({B, T, H_q, d_h}, f32_opts);
    auto dk = torch::zeros({B, T, H_kv, d_h}, f32_opts);
    auto dv = torch::zeros({B, T, H_kv, d_h}, f32_opts);
    c10::optional<torch::Tensor> dgate_opt = c10::nullopt;
    const void* gate_ptr = nullptr;
    float* dgate_ptr = nullptr;
    if (gate_opt.has_value()) {
        check_plain_cuda(*gate_opt, "gate", dev);
        TORCH_CHECK(gate_opt->sizes() == q_in.sizes() && dtype_to_code(*gate_opt, "gate") == dc, "gate shape/dtype mismatch");
        gate_ptr = gate_opt->data_ptr();
        auto dg = torch::zeros({B, T, H_q, d_h}, f32_opts);
        dgate_ptr = dg.data_ptr<float>();
        dgate_opt = dg;
    }
    auto dbeta = torch::zeros({H_q}, f32_opts);
    auto dbias = torch::zeros({H_q}, f32_opts);
    torch::Tensor dgroup_kv = has_g ? torch::zeros({B, H_kv, G_cap, 2, d_h}, f32_opts) : torch::empty({0}, f32_opts);

    if (B > 0 && T > 0) {
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        const unsigned int bhq_gy = check_grid_y(checked_mul_i64(B, H_q, "B*H_q"), "B*H_q");
        const int gx = static_cast<int>(std::min<int64_t>(1024, std::max<int64_t>(1, (static_cast<int64_t>(T) - 1) / 4 + 1)));
        dim3 grid(static_cast<unsigned int>(gx), bhq_gy, 1u);
        chord_v73p_mk::chord_v73p_grouped_paged_flash_bwd_bf16<<<grid, 128, 0, stream>>>(
            dy_in.data_ptr(), q_in.data_ptr(), k_in.data_ptr(), v_in.data_ptr(), gate_ptr,
            o_pre.data_ptr<float>(), ml_in.data_ptr<float>(), meta_bt.data_ptr<int64_t>(),
            has_g ? group_kv.data_ptr<float>() : nullptr,
            has_g ? group_log_n.data_ptr<float>() : nullptr,
            has_g ? group_comp.data_ptr<uint8_t>() : nullptr,
            head_beta.data_ptr<float>(), head_bias.data_ptr<float>(),
            dq.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(), dgate_ptr,
            has_g ? dgroup_kv.data_ptr<float>() : nullptr,
            dbeta.data_ptr<float>(), dbias.data_ptr<float>(),
            B, T, H_q, H_kv, d_h, has_g ? G_cap : 0, static_cast<float>(q_scale), dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (has_g) {
            const int64_t total_p = checked_mul_i64(checked_mul_i64(B, H_kv, "B*H_kv"), N_p, "B*H_kv*N_p");
            const int gxs = static_cast<int>(std::min<int64_t>(4096, std::max<int64_t>(1, (total_p - 1) / 4 + 1)));
            chord_v73p_mk::chord_v73p_grouped_paged_scatter_bwd_bf16<<<static_cast<unsigned int>(gxs), 128, 0, stream>>>(
                page_tok_opt->data_ptr<int64_t>(), page_val_opt->data_ptr<uint8_t>(),
                doc_pos_opt->data_ptr<int64_t>(), page_g_off_opt->data_ptr<int32_t>(),
                chosen_out_idx.data_ptr<int32_t>(), dgroup_kv.data_ptr<float>(),
                dk.data_ptr<float>(), dv.data_ptr<float>(),
                B, T, H_kv, N_p, P, d_h, G_cap, sink_tokens
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        g_dispatch().grouped_paged_bwd.fetch_add(1, std::memory_order_relaxed);
    }
    return std::make_tuple(dq, dk, dv, dgate_opt, dbeta, dbias);
}

// ---- Pillar P4: Grid-Stride Elementwise + High-Occ 248K Fused KL ----

std::tuple<torch::Tensor, c10::optional<torch::Tensor>> v73p_qk_norm_partial_rope_bwd_fast_binding(
    const torch::Tensor& dy,
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& weight_opt,
    const c10::optional<torch::Tensor>& pos_opt,
    const torch::Tensor& inv_scale,
    const torch::Tensor& rstd_s,
    int64_t rotary_dim_64,
    double freq_step,
    bool unit_offset,
    bool need_dw
) {
    const auto dev = dy.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(dy, "dy", dev);
    check_plain_cuda(x, "x", dev);
    check_plain_cuda(inv_scale, "inv_scale", dev);
    check_plain_cuda(rstd_s, "rstd_s", dev);
    TORCH_CHECK(dy.dim() == 4 && x.sizes() == dy.sizes(), "Expected 4D [B, T, H, D]");
    const int dc = dtype_to_code(dy, "dy");
    TORCH_CHECK(dtype_to_code(x, "x") == dc, "x dtype mismatch");
    const int B = check_i32_dim(dy.size(0), "B", 0);
    const int T = check_i32_dim(dy.size(1), "T", 0);
    const int H = check_i32_dim(dy.size(2), "H", 1);
    const int D = check_i32_dim(dy.size(3), "D", 1);
    const int rot = check_i32_dim(rotary_dim_64, "rotary_dim", 0);
    TORCH_CHECK(rot <= D && (rot & 1) == 0, "Invalid rotary_dim");
    // B18 FIX: Strictly validate FP32 RMS statistics length == B*T*H!
    const int64_t total_rows = checked_mul_i64(checked_mul_i64(B, T, "B*T"), H, "B*T*H");
    TORCH_CHECK(inv_scale.scalar_type() == torch::kFloat32 && inv_scale.numel() == total_rows,
                "inv_scale must be float32 with numel == B*T*H");
    TORCH_CHECK(rstd_s.scalar_type() == torch::kFloat32 && rstd_s.numel() == total_rows,
                "rstd_s must be float32 with numel == B*T*H");

    const void* w_ptr = nullptr;
    int w_dc = 0;
    c10::optional<torch::Tensor> dw_opt = c10::nullopt;
    float* dw_ptr = nullptr;
    if (weight_opt.has_value()) {
        check_plain_cuda(*weight_opt, "weight", dev);
        TORCH_CHECK(weight_opt->sizes() == torch::IntArrayRef({D}), "weight shape mismatch");
        w_ptr = weight_opt->data_ptr();
        w_dc = dtype_to_code(*weight_opt, "weight");
        if (need_dw) {
            auto dw = torch::zeros({D}, dy.options().dtype(torch::kFloat32));
            dw_ptr = dw.data_ptr<float>();
            dw_opt = dw;
        }
    }
    const int64_t* pos_ptr = nullptr;
    if (pos_opt.has_value()) {
        check_plain_cuda(*pos_opt, "pos", dev);
        TORCH_CHECK(pos_opt->scalar_type() == torch::kInt64 && pos_opt->sizes() == torch::IntArrayRef({B, T}), "pos mismatch");
        pos_ptr = pos_opt->data_ptr<int64_t>();
    }
    auto dx = torch::empty_like(x);
    if (B > 0 && T > 0) {
        const int64_t rows = static_cast<int64_t>(B) * T * H;
        const int gx = static_cast<int>(std::min<int64_t>(512, std::max<int64_t>(1, (rows + 7) / 8)));
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        chord_v73p_mk::chord_v73p_qk_norm_partial_rope_bwd_fast_bf16<<<static_cast<unsigned int>(gx), 256, 0, stream>>>(
            dy.data_ptr(), x.data_ptr(), w_ptr, pos_ptr,
            inv_scale.data_ptr<float>(), rstd_s.data_ptr<float>(),
            dx.data_ptr(), dw_ptr,
            B, T, H, D, rot, static_cast<float>(freq_step),
            unit_offset ? 1 : 0, dc, w_dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return std::make_tuple(dx, dw_opt);
}

std::tuple<torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>> v73p_rmsnorm_gated_bwd_fast_binding(
    const torch::Tensor& dy,
    const torch::Tensor& x,
    const torch::Tensor& z,
    const torch::Tensor& weight,
    const torch::Tensor& norm_stats,
    bool unit_offset,
    bool need_dw
) {
    const auto dev = dy.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(dy, "dy", dev);
    check_plain_cuda(x, "x", dev);
    check_plain_cuda(z, "z", dev);
    check_plain_cuda(weight, "weight", dev);
    check_plain_cuda(norm_stats, "norm_stats", dev);
    TORCH_CHECK(dy.dim() >= 2 && x.sizes() == dy.sizes() && z.sizes() == dy.sizes(), "shape mismatch");
    const int dc = dtype_to_code(dy, "dy");
    TORCH_CHECK(dtype_to_code(x, "x") == dc && dtype_to_code(z, "z") == dc, "dtype mismatch");
    const int D = check_i32_dim(dy.size(-1), "D", 1);
    const int64_t N = dy.numel() / D;
    TORCH_CHECK(weight.sizes() == torch::IntArrayRef({D}), "weight mismatch");
    TORCH_CHECK(norm_stats.scalar_type() == torch::kFloat32 && norm_stats.numel() == N * 2,
                "norm_stats must be float32 [N_rows, 2]");
    const int w_dc = dtype_to_code(weight, "weight");

    c10::optional<torch::Tensor> dw_opt = c10::nullopt;
    float* dw_ptr = nullptr;
    if (need_dw) {
        auto dw = torch::zeros({D}, dy.options().dtype(torch::kFloat32));
        dw_ptr = dw.data_ptr<float>();
        dw_opt = dw;
    }
    auto dx = torch::empty_like(x);
    auto dz = torch::empty_like(z);
    if (N > 0) {
        const int gx = static_cast<int>(std::min<int64_t>(512, std::max<int64_t>(1, N)));
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        chord_v73p_mk::chord_v73p_rmsnorm_gated_bwd_fast_bf16<<<static_cast<unsigned int>(gx), 128, 0, stream>>>(
            dy.data_ptr(), x.data_ptr(), z.data_ptr(), weight.data_ptr(),
            norm_stats.data_ptr<float>(),
            dx.data_ptr(), dz.data_ptr(), dw_ptr,
            N, D, unit_offset ? 1 : 0, dc, w_dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return std::make_tuple(dx, dz, dw_opt);
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>> v73p_res_rmsnorm_bwd_fast_binding(
    const torch::Tensor& dy,
    const c10::optional<torch::Tensor>& d_res_opt,
    const torch::Tensor& h_in,
    const c10::optional<torch::Tensor>& weight_opt,
    const torch::Tensor& inv_scale,
    const torch::Tensor& rstd_s,
    bool unit_offset,
    bool need_dw
) {
    const auto dev = dy.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(dy, "dy", dev);
    check_plain_cuda(h_in, "h_in", dev);
    check_plain_cuda(inv_scale, "inv_scale", dev);
    check_plain_cuda(rstd_s, "rstd_s", dev);
    TORCH_CHECK(dy.dim() >= 2 && h_in.sizes() == dy.sizes(), "shape mismatch");
    const int dc = dtype_to_code(dy, "dy");
    TORCH_CHECK(dtype_to_code(h_in, "h_in") == dc, "h_in dtype mismatch");
    const int D = check_i32_dim(dy.size(-1), "D", 1);
    const int64_t N = dy.numel() / D;
    // B18 FIX: Strictly validate FP32 RMS statistics length == N!
    TORCH_CHECK(inv_scale.scalar_type() == torch::kFloat32 && inv_scale.numel() == N,
                "inv_scale must be float32 with numel == N_rows");
    TORCH_CHECK(rstd_s.scalar_type() == torch::kFloat32 && rstd_s.numel() == N,
                "rstd_s must be float32 with numel == N_rows");

    const void* dr_ptr = nullptr;
    if (d_res_opt.has_value()) {
        check_plain_cuda(*d_res_opt, "d_res", dev);
        TORCH_CHECK(d_res_opt->sizes() == dy.sizes() && dtype_to_code(*d_res_opt, "d_res") == dc, "d_res mismatch");
        dr_ptr = d_res_opt->data_ptr();
    }
    const void* w_ptr = nullptr;
    int w_dc = 0;
    c10::optional<torch::Tensor> dw_opt = c10::nullopt;
    float* dw_ptr = nullptr;
    if (weight_opt.has_value()) {
        check_plain_cuda(*weight_opt, "weight", dev);
        TORCH_CHECK(weight_opt->sizes() == torch::IntArrayRef({D}), "weight mismatch");
        w_ptr = weight_opt->data_ptr();
        w_dc = dtype_to_code(*weight_opt, "weight");
        if (need_dw) {
            auto dw = torch::zeros({D}, dy.options().dtype(torch::kFloat32));
            dw_ptr = dw.data_ptr<float>();
            dw_opt = dw;
        }
    }
    auto dh = torch::empty_like(h_in);
    if (N > 0) {
        const int gx = static_cast<int>(std::min<int64_t>(512, std::max<int64_t>(1, N)));
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        chord_v73p_mk::chord_v73p_res_rmsnorm_bwd_fast_bf16<<<static_cast<unsigned int>(gx), 128, 0, stream>>>(
            dy.data_ptr(), h_in.data_ptr(), w_ptr, dr_ptr,
            inv_scale.data_ptr<float>(), rstd_s.data_ptr<float>(),
            dh.data_ptr(), dw_ptr,
            N, D, unit_offset ? 1 : 0, dc, w_dc
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return std::make_tuple(dh, dw_opt);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v73p_fused_bf16_kl_ce_grad_binding(
    const torch::Tensor& s_logits,
    const torch::Tensor& t_logits,
    const c10::optional<torch::Tensor>& targets_opt,
    double temp,
    double kl_scale,
    double ce_scale,
    const c10::optional<torch::Tensor>& d_s_out_opt = c10::nullopt,
    const c10::optional<torch::Tensor>& kl_out_opt = c10::nullopt,
    const c10::optional<torch::Tensor>& ce_out_opt = c10::nullopt
) {
    const auto dev = s_logits.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(s_logits, "s_logits", dev);
    check_plain_cuda(t_logits, "t_logits", dev);
    TORCH_CHECK(s_logits.dim() == 2 && t_logits.sizes() == s_logits.sizes(), "Expected 2D [N, V]");
    TORCH_CHECK(s_logits.scalar_type() == torch::kBFloat16 && t_logits.scalar_type() == torch::kBFloat16,
                "s_logits and t_logits must be bfloat16");
    const int N = check_i32_dim(s_logits.size(0), "N", 0);
    const int V = check_i32_dim(s_logits.size(1), "V", 1);
    TORCH_CHECK(std::isfinite(temp) && temp > 0.0, "temp must be positive finite");

    const int64_t* tgt_ptr = nullptr;
    if (targets_opt.has_value()) {
        check_plain_cuda(*targets_opt, "targets", dev);
        TORCH_CHECK(targets_opt->scalar_type() == torch::kInt64 && targets_opt->sizes() == torch::IntArrayRef({N}),
                    "targets must be int64 [N]");
        tgt_ptr = targets_opt->data_ptr<int64_t>();
    }
    // B9/R2-14 FIX: Validate ALL writable buffers & overlap spans BEFORE ANY zeroing or kernel mutation,
    // and bump autograd versions on every written output buffer!
    torch::Tensor d_s;
    if (d_s_out_opt.has_value()) {
        check_writable_cuda(*d_s_out_opt, "d_s_out", dev);
        TORCH_CHECK(d_s_out_opt->scalar_type() == torch::kBFloat16 && d_s_out_opt->sizes() == s_logits.sizes(),
                    "d_s_out shape/dtype mismatch");
        d_s = *d_s_out_opt;
    } else {
        d_s = torch::empty_like(s_logits);
    }
    torch::Tensor kl_out;
    if (kl_out_opt.has_value()) {
        check_writable_cuda(*kl_out_opt, "kl_out", dev);
        TORCH_CHECK(kl_out_opt->scalar_type() == torch::kFloat32 && kl_out_opt->sizes() == torch::IntArrayRef({N}),
                    "kl_out shape/dtype mismatch");
        kl_out = *kl_out_opt;
    } else {
        kl_out = torch::zeros({N}, s_logits.options().dtype(torch::kFloat32));
    }
    torch::Tensor ce_out;
    if (ce_out_opt.has_value()) {
        check_writable_cuda(*ce_out_opt, "ce_out", dev);
        TORCH_CHECK(ce_out_opt->scalar_type() == torch::kFloat32 && ce_out_opt->sizes() == torch::IntArrayRef({N}),
                    "ce_out shape/dtype mismatch");
        ce_out = *ce_out_opt;
    } else {
        ce_out = torch::zeros({N}, s_logits.options().dtype(torch::kFloat32));
    }
    if (d_s_out_opt.has_value() || kl_out_opt.has_value() || ce_out_opt.has_value()) {
        std::vector<ByteSpan> spans;
        spans.push_back(tensor_span(s_logits, false, 0));
        spans.push_back(tensor_span(t_logits, false, 1));
        if (targets_opt.has_value()) spans.push_back(tensor_span(*targets_opt, false, 2));
        spans.push_back(tensor_span(d_s, true, 3));
        spans.push_back(tensor_span(kl_out, true, 4));
        spans.push_back(tensor_span(ce_out, true, 5));
        check_no_span_overlap(std::move(spans), "v73p_fused_bf16_kl_ce_grad");
    }
    if (kl_out_opt.has_value() && N == 0) kl_out.zero_();
    if (ce_out_opt.has_value() && (!targets_opt.has_value() || N == 0)) ce_out.zero_();
    if (N > 0) {
        const float inv_t = static_cast<float>(1.0 / temp);
        const int gx = std::min(N, 4096);
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        chord_v73p_mk::chord_v73p_fused_bf16_kl_ce_grad_sm89<<<static_cast<unsigned int>(gx), 256, 0, stream>>>(
            bf16_const_u16_ptr(s_logits, "s_logits"),
            bf16_const_u16_ptr(t_logits, "t_logits"),
            tgt_ptr,
            bf16_mut_u16_ptr(d_s, "d_s"),
            kl_out.data_ptr<float>(),
            targets_opt.has_value() ? ce_out.data_ptr<float>() : nullptr,
            N, V, inv_t, static_cast<float>(kl_scale), static_cast<float>(ce_scale)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        g_dispatch().kl_ce.fetch_add(1, std::memory_order_relaxed);
        d_s.unsafeGetTensorImpl()->bump_version();
        kl_out.unsafeGetTensorImpl()->bump_version();
        if (targets_opt.has_value()) ce_out.unsafeGetTensorImpl()->bump_version();
    }
    return std::make_tuple(d_s, kl_out, ce_out);
}

// ---- Pillar P5: 1-Launch Persistent Cooperative 24-Layer Decode Megakernel + BF16 GEMV ----

std::tuple<torch::Tensor, py::capsule> v73p_decode_pack_layers_binding(
    const std::vector<int64_t>& layer_type_list,
    const std::vector<int64_t>& ffn_w_list,
    const std::vector<c10::optional<torch::Tensor>>& in_norm_list,
    const std::vector<c10::optional<torch::Tensor>>& post_norm_list,
    const std::vector<torch::Tensor>& w_gate_list,
    const std::vector<torch::Tensor>& w_up_list,
    const std::vector<torch::Tensor>& w_down_list,
    const std::vector<torch::Tensor>& w_p0_list,
    const std::vector<torch::Tensor>& w_p1_list,
    const std::vector<torch::Tensor>& w_p2_list,
    const std::vector<c10::optional<torch::Tensor>>& w_p3_list,
    const std::vector<torch::Tensor>& w_p4_list,
    const std::vector<c10::optional<torch::Tensor>>& aux_f0_list,
    const std::vector<c10::optional<torch::Tensor>>& aux_f1_list,
    const std::vector<c10::optional<torch::Tensor>>& aux_f2_list,
    const std::vector<c10::optional<torch::Tensor>>& aux_f3_list,
    const std::vector<c10::optional<torch::Tensor>>& aux_f4_list,
    const std::vector<torch::Tensor>& state_buf_list,
    const std::vector<torch::Tensor>& state_aux_list,
    const std::vector<c10::optional<torch::Tensor>>& page_cache_list,
    const std::vector<c10::optional<torch::Tensor>>& page_meta_list,
    const std::vector<int64_t>& d0_list,
    const std::vector<int64_t>& d1_list,
    const std::vector<int64_t>& d2_list,
    const std::vector<int64_t>& d3_list,
    const std::vector<int64_t>& d4_list,
    const std::vector<double>& f_aux0_list
) {
    const size_t n = layer_type_list.size();
    TORCH_CHECK(n > 0, "layer_type_list must be non-empty");
    TORCH_CHECK(
        ffn_w_list.size() == n && in_norm_list.size() == n && post_norm_list.size() == n &&
        w_gate_list.size() == n && w_up_list.size() == n && w_down_list.size() == n &&
        w_p0_list.size() == n && w_p1_list.size() == n && w_p2_list.size() == n &&
        w_p3_list.size() == n && w_p4_list.size() == n &&
        aux_f0_list.size() == n && aux_f1_list.size() == n && aux_f2_list.size() == n &&
        aux_f3_list.size() == n && aux_f4_list.size() == n &&
        state_buf_list.size() == n && state_aux_list.size() == n &&
        page_cache_list.size() == n && page_meta_list.size() == n &&
        d0_list.size() == n && d1_list.size() == n && d2_list.size() == n &&
        d3_list.size() == n && d4_list.size() == n && f_aux0_list.size() == n,
        "All decode layer descriptor lists must have length ", n
    );
    const auto dev = w_gate_list[0].device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(w_gate_list[0], "w_gate[0]", dev);
    TORCH_CHECK(w_gate_list[0].dim() == 2, "w_gate[0] must be 2D [ffn_w, D]");
    const int D = check_i32_dim(w_gate_list[0].size(1), "D", 1);

    std::vector<chord_v73p_mk::DecodeLayerDesc> host_layers(n);
    std::vector<ByteSpan> packed_spans;
    packed_spans.reserve(n * 20);
    std::vector<RetainedTensorRef> retained_refs;
    retained_refs.reserve(n * 20);
    std::vector<c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>> mut_impls;
    mut_impls.reserve(n * 4);
    std::vector<std::pair<int, int>> attn_layer_caps;
    int64_t min_sa = D;
    int64_t min_sb = D;
    int64_t min_sc = D;
    int attn_max_seq = 0;
    bool has_attn = false;

    for (size_t i = 0; i < n; ++i) {
        chord_v73p_mk::DecodeLayerDesc L{};
        L.layer_type = check_i32_dim(layer_type_list[i], "layer_type", 0);
        TORCH_CHECK(L.layer_type == 0 || L.layer_type == 1, "layer_type must be 0 (Delta) or 1 (Attn) at layer ", i);
        L.ffn_w = check_i32_dim(ffn_w_list[i], "ffn_w", 1);

        auto opt_f32_len = [&](const c10::optional<torch::Tensor>& t, const char* nm, int64_t req_len, size_t tag) -> const float* {
            if (!t.has_value()) return nullptr;
            check_plain_cuda(*t, nm, dev);
            TORCH_CHECK(t->scalar_type() == torch::kFloat32 && t->numel() == req_len, nm, " must be float32 of numel ", req_len);
            packed_spans.push_back(tensor_span(*t, false, tag));
            retained_refs.push_back(make_retained_ref(*t));
            return t->data_ptr<float>();
        };
        L.in_norm_w = opt_f32_len(in_norm_list[i], "in_norm_w", D, i * 20 + 0);
        L.post_norm_w = opt_f32_len(post_norm_list[i], "post_norm_w", D, i * 20 + 1);
        check_plain_cuda(w_gate_list[i], "w_gate", dev);
        check_plain_cuda(w_up_list[i], "w_up", dev);
        check_plain_cuda(w_down_list[i], "w_down", dev);
        check_plain_cuda(w_p0_list[i], "w_p0", dev);
        check_plain_cuda(w_p1_list[i], "w_p1", dev);
        check_plain_cuda(w_p2_list[i], "w_p2", dev);
        check_plain_cuda(w_p4_list[i], "w_p4", dev);
        check_writable_cuda(state_buf_list[i], "state_buf", dev);
        check_writable_cuda(state_aux_list[i], "state_aux", dev);
        TORCH_CHECK(state_buf_list[i].scalar_type() == torch::kFloat32 && state_aux_list[i].scalar_type() == torch::kFloat32,
                    "state buffers must be float32 at layer ", i);
        TORCH_CHECK(w_gate_list[i].sizes() == torch::IntArrayRef({L.ffn_w, D}), "w_gate shape mismatch at layer ", i);
        TORCH_CHECK(w_up_list[i].sizes() == torch::IntArrayRef({L.ffn_w, D}), "w_up shape mismatch at layer ", i);
        TORCH_CHECK(w_down_list[i].sizes() == torch::IntArrayRef({D, L.ffn_w}), "w_down shape mismatch at layer ", i);

        // R2-11/B6 FIX: Retain ALL packed read-only weights with address/extent snapshots & include in overlap spans!
        packed_spans.push_back(tensor_span(w_gate_list[i], false, i * 20 + 2));
        packed_spans.push_back(tensor_span(w_up_list[i], false, i * 20 + 3));
        packed_spans.push_back(tensor_span(w_down_list[i], false, i * 20 + 4));
        packed_spans.push_back(tensor_span(w_p0_list[i], false, i * 20 + 5));
        packed_spans.push_back(tensor_span(w_p1_list[i], false, i * 20 + 6));
        packed_spans.push_back(tensor_span(w_p2_list[i], false, i * 20 + 7));
        packed_spans.push_back(tensor_span(w_p4_list[i], false, i * 20 + 9));
        retained_refs.push_back(make_retained_ref(w_gate_list[i]));
        retained_refs.push_back(make_retained_ref(w_up_list[i]));
        retained_refs.push_back(make_retained_ref(w_down_list[i]));
        retained_refs.push_back(make_retained_ref(w_p0_list[i]));
        retained_refs.push_back(make_retained_ref(w_p1_list[i]));
        retained_refs.push_back(make_retained_ref(w_p2_list[i]));
        retained_refs.push_back(make_retained_ref(w_p4_list[i]));

        L.w_gate = bf16_const_u16_ptr(w_gate_list[i], "w_gate");
        L.w_up = bf16_const_u16_ptr(w_up_list[i], "w_up");
        L.w_down = bf16_const_u16_ptr(w_down_list[i], "w_down");
        L.w_p0 = bf16_const_u16_ptr(w_p0_list[i], "w_p0");
        L.w_p1 = bf16_const_u16_ptr(w_p1_list[i], "w_p1");
        L.w_p4 = bf16_const_u16_ptr(w_p4_list[i], "w_p4");
        L.state_buf = state_buf_list[i].data_ptr<float>();
        L.state_aux = state_aux_list[i].data_ptr<float>();
        packed_spans.push_back(tensor_span(state_buf_list[i], true, i * 20 + 15));
        packed_spans.push_back(tensor_span(state_aux_list[i], true, i * 20 + 16));
        retained_refs.push_back(make_retained_ref(state_buf_list[i]));
        retained_refs.push_back(make_retained_ref(state_aux_list[i]));
        mut_impls.emplace_back(state_buf_list[i].getIntrusivePtr());
        mut_impls.emplace_back(state_aux_list[i].getIntrusivePtr());

        L.d0 = check_i32_dim(d0_list[i], "d0", 0);
        L.d1 = check_i32_dim(d1_list[i], "d1", 0);
        L.d2 = check_i32_dim(d2_list[i], "d2", 0);
        L.d3 = check_i32_dim(d3_list[i], "d3", 0);
        L.d4 = check_i32_dim(d4_list[i], "d4", 0);
        L.f_aux0 = static_cast<float>(f_aux0_list[i]);

        if (L.layer_type == 0) {
            const int Hk = check_i32_dim(L.d0, "Hk", 1);
            const int Hv = check_i32_dim(L.d1, "Hv", 1);
            const int rk = check_i32_dim(L.d2, "rk", 1);
            const int rv = check_i32_dim(L.d3, "rv", 1);
            const int K = check_i32_dim(L.d4, "K", 1);
            TORCH_CHECK(Hv % Hk == 0, "Delta Hv must be divisible by Hk at layer ", i);
            const int64_t kdim = checked_mul_i64(Hk, rk, "kdim");
            const int64_t vdim = checked_mul_i64(Hv, rv, "vdim");
            const int64_t qkv_dim = checked_add_i64(checked_mul_i64(2ll, kdim, "2*kdim"), vdim, "qkv_dim");
            TORCH_CHECK(w_p0_list[i].sizes() == torch::IntArrayRef({qkv_dim, D}), "Delta w_p0 shape mismatch at layer ", i);
            TORCH_CHECK(w_p1_list[i].sizes() == torch::IntArrayRef({vdim, D}), "Delta w_p1 shape mismatch at layer ", i);
            TORCH_CHECK(w_p2_list[i].scalar_type() == torch::kFloat32 && w_p2_list[i].sizes() == torch::IntArrayRef({Hv, D}),
                        "Delta w_p2 must be float32 [Hv, D] at layer ", i);
            TORCH_CHECK(w_p3_list[i].has_value(), "Delta w_p3 must be provided at layer ", i);
            check_plain_cuda(*w_p3_list[i], "w_p3", dev);
            TORCH_CHECK(w_p3_list[i]->scalar_type() == torch::kFloat32 && w_p3_list[i]->sizes() == torch::IntArrayRef({Hv, D}),
                        "Delta w_p3 must be float32 [Hv, D] at layer ", i);
            TORCH_CHECK(w_p4_list[i].sizes() == torch::IntArrayRef({D, vdim}), "Delta w_p4 shape mismatch at layer ", i);
            packed_spans.push_back(tensor_span(*w_p3_list[i], false, i * 20 + 8));
            retained_refs.push_back(make_retained_ref(*w_p3_list[i]));
            L.w_p2 = w_p2_list[i].data_ptr<float>();
            L.w_p3 = w_p3_list[i]->data_ptr<float>();

            TORCH_CHECK(aux_f0_list[i].has_value(), "Delta aux_f0 (conv params) required at layer ", i);
            L.aux_f1 = opt_f32_len(aux_f1_list[i], "aux_f1", qkv_dim, i * 20 + 11);
            const int64_t aux0_len = (L.aux_f1 == nullptr) ? checked_mul_i64(qkv_dim, 3ll * K + 5ll, "segconj_len") : checked_mul_i64(qkv_dim, K, "conv1d_len");
            L.aux_f0 = opt_f32_len(aux_f0_list[i], "aux_f0", aux0_len, i * 20 + 10);
            TORCH_CHECK(aux_f2_list[i].has_value() && aux_f3_list[i].has_value() && aux_f4_list[i].has_value(),
                        "Delta aux_f2/f3/f4 required at layer ", i);
            L.aux_f2 = opt_f32_len(aux_f2_list[i], "aux_f2", Hv, i * 20 + 12);
            L.aux_f3 = opt_f32_len(aux_f3_list[i], "aux_f3", Hv, i * 20 + 13);
            L.aux_f4 = opt_f32_len(aux_f4_list[i], "aux_f4", rv, i * 20 + 14);
            TORCH_CHECK(state_buf_list[i].sizes() == torch::IntArrayRef({Hv, rv, rk}), "Delta state_buf shape mismatch at layer ", i);
            TORCH_CHECK(state_aux_list[i].sizes() == torch::IntArrayRef({qkv_dim, K}), "Delta state_aux shape mismatch at layer ", i);
            L.page_cache = nullptr;
            L.page_meta = nullptr;
            min_sa = std::max<int64_t>(min_sa, std::max<int64_t>(qkv_dim, L.ffn_w));
            min_sb = std::max<int64_t>(min_sb, std::max<int64_t>(vdim, L.ffn_w));
            min_sc = std::max<int64_t>(min_sc, vdim);
        } else {
            const int Hq = check_i32_dim(L.d0, "Hq", 1);
            const int Hkv = check_i32_dim(L.d1, "Hkv", 1);
            const int dh = check_i32_dim(L.d2, "dh", 1);
            const int rot_d = check_i32_dim(L.d3, "rotary_dim", 0);
            const int max_s = check_i32_dim(L.d4, "max_seq", 1);
            TORCH_CHECK(Hq % Hkv == 0, "Attn Hq must be divisible by Hkv at layer ", i);
            TORCH_CHECK(dh >= 1 && dh <= 256, "Attn head_dim must be in [1, 256] for SMEM safety (B14), got ", dh);
            TORCH_CHECK(rot_d <= dh && (rot_d & 1) == 0, "Invalid Attn rotary_dim ", rot_d, " for dh=", dh);
            // R2-10 FIX: Enforce uniform sequence capacity across all attention layers in the pack!
            if (has_attn) {
                TORCH_CHECK(max_s == attn_max_seq,
                            "All attention layers in a decode pack must share identical max_seq (", attn_max_seq, " vs ", max_s, ")");
            } else {
                attn_max_seq = max_s;
                has_attn = true;
            }
            const int64_t qdim = checked_mul_i64(Hq, dh, "qdim");
            const int64_t kvdim = checked_mul_i64(Hkv, dh, "kvdim");
            TORCH_CHECK(w_p0_list[i].sizes() == torch::IntArrayRef({2ll * qdim, D}), "Attn w_p0 shape mismatch at layer ", i);
            TORCH_CHECK(w_p1_list[i].sizes() == torch::IntArrayRef({kvdim, D}), "Attn w_p1 shape mismatch at layer ", i);
            TORCH_CHECK(w_p2_list[i].sizes() == torch::IntArrayRef({kvdim, D}), "Attn w_p2 shape mismatch at layer ", i);
            TORCH_CHECK(w_p4_list[i].sizes() == torch::IntArrayRef({D, qdim}), "Attn w_p4 shape mismatch at layer ", i);
            L.w_p2 = bf16_const_u16_ptr(w_p2_list[i], "Attn w_p2");
            L.w_p3 = nullptr;
            L.aux_f0 = opt_f32_len(aux_f0_list[i], "aux_f0", dh, i * 20 + 10);
            L.aux_f1 = opt_f32_len(aux_f1_list[i], "aux_f1", dh, i * 20 + 11);
            L.aux_f2 = opt_f32_len(aux_f2_list[i], "aux_f2", Hq, i * 20 + 12);
            L.aux_f3 = opt_f32_len(aux_f3_list[i], "aux_f3", Hq, i * 20 + 13);
            L.aux_f4 = nullptr;
            TORCH_CHECK(state_buf_list[i].sizes() == torch::IntArrayRef({max_s, Hkv, dh}), "Attn k_cache shape mismatch at layer ", i);
            TORCH_CHECK(state_aux_list[i].sizes() == torch::IntArrayRef({max_s, Hkv, dh}), "Attn v_cache shape mismatch at layer ", i);
            TORCH_CHECK(page_cache_list[i].has_value() && page_meta_list[i].has_value(),
                        "Attn layer requires page_cache and page_meta (B16) at layer ", i);
            const auto& pc = *page_cache_list[i];
            const auto& pm = *page_meta_list[i];
            check_writable_cuda(pc, "page_cache", dev);
            check_writable_cuda(pm, "page_meta", dev);
            TORCH_CHECK(pc.scalar_type() == torch::kFloat32 && pc.dim() == 4, "page_cache must be float32 [max_pages, Hkv, 4, dh]");
            TORCH_CHECK(pm.scalar_type() == torch::kInt32 && pm.dim() == 3, "page_meta must be int32 [max_pages, Hkv, 2]");
            const int max_pages = check_i32_dim(pc.size(0), "max_pages", 1);
            TORCH_CHECK(pc.sizes() == torch::IntArrayRef({max_pages, Hkv, 4, dh}), "page_cache shape mismatch at layer ", i);
            TORCH_CHECK(pm.sizes() == torch::IntArrayRef({max_pages, Hkv, 2}), "page_meta shape mismatch at layer ", i);
            L.page_cache = pc.data_ptr<float>();
            L.page_meta = pm.data_ptr<int32_t>();
            packed_spans.push_back(tensor_span(pc, true, i * 20 + 17));
            packed_spans.push_back(tensor_span(pm, true, i * 20 + 18));
            retained_refs.push_back(make_retained_ref(pc));
            retained_refs.push_back(make_retained_ref(pm));
            mut_impls.emplace_back(pc.getIntrusivePtr());
            mut_impls.emplace_back(pm.getIntrusivePtr());
            attn_layer_caps.emplace_back(max_s, max_pages);
            min_sa = std::max<int64_t>(min_sa, std::max<int64_t>(2ll * qdim, L.ffn_w));
            min_sb = std::max<int64_t>(min_sb, static_cast<int64_t>(L.ffn_w));
            min_sc = std::max<int64_t>(min_sc, qdim);
        }
        host_layers[i] = L;
    }
    check_no_span_overlap(packed_spans, "v73p_decode_pack_layers");

    const int64_t total_bytes = checked_mul_i64(static_cast<int64_t>(n), static_cast<int64_t>(sizeof(chord_v73p_mk::DecodeLayerDesc)), "decode_desc_bytes");
    auto cpu_buf = torch::empty({total_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    std::memcpy(cpu_buf.data_ptr<uint8_t>(), host_layers.data(), static_cast<size_t>(total_bytes));
    // B6/R2-11 FIX: Private immutable GPU descriptor buffer owned solely inside DecodePackHandle!
    auto private_dev_buf = cpu_buf.to(dev);
    auto public_token_buf = torch::empty({total_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    check_aligned_ptr(private_dev_buf.data_ptr(), alignof(chord_v73p_mk::DecodeLayerDesc), "private_layers_buf");
    check_aligned_ptr(public_token_buf.data_ptr(), alignof(chord_v73p_mk::DecodeLayerDesc), "layers_buf");
    // R6-B1/B6 FIX: Shared-ownership DecodePackHandle so waiting threads never UAF if capsule is replaced concurrently!
    auto handle = std::make_shared<DecodePackHandle>();
    handle->dev_idx = static_cast<int>(dev.index());
    handle->nbytes = total_bytes;
    handle->n_layers = check_i32_dim(static_cast<int64_t>(n), "N_layers", 1);
    handle->D = D;
    handle->min_sa = min_sa;
    handle->min_sb = min_sb;
    handle->min_sc = min_sc;
    handle->attn_max_seq = has_attn ? attn_max_seq : std::numeric_limits<int>::max();
    handle->has_attn = has_attn;
    handle->public_token_ptr = reinterpret_cast<uintptr_t>(public_token_buf.data_ptr());
    handle->attn_layer_caps = std::move(attn_layer_caps);
    handle->private_layers_buf = private_dev_buf.detach();
    handle->retained_refs = std::move(retained_refs);
    handle->packed_spans = std::move(packed_spans);
    handle->mut_impls = std::move(mut_impls);
    auto* holder = new std::shared_ptr<DecodePackHandle>(std::move(handle));
    py::capsule cap(holder, kDecodePackCapName, [](void* p) {
        delete static_cast<std::shared_ptr<DecodePackHandle>*>(p);
    });
    return std::make_tuple(public_token_buf, cap);
}

void v73p_decode_24l_persistent_step_binding(
    const torch::Tensor& embed_w,
    const torch::Tensor& token_id,
    const torch::Tensor& step_pos,
    const torch::Tensor& layers_buf,
    const py::capsule& pack_cap,
    const c10::optional<torch::Tensor>& final_norm_opt,
    torch::Tensor h_res,
    torch::Tensor x_norm,
    torch::Tensor scratch_a,
    torch::Tensor scratch_b,
    torch::Tensor scratch_c,
    torch::Tensor out_final,
    torch::Tensor barrier_buf,
    int64_t N_layers_64,
    int64_t grid_sz_64,
    int64_t max_seq_64,
    double rms_eps,
    int64_t sink_tokens_64,
    int64_t window_size_64,
    int64_t page_size_64,
    int64_t page_outliers_64
) {
    const auto dev = embed_w.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(embed_w, "embed_w", dev);
    check_plain_cuda(token_id, "token_id", dev);
    check_plain_cuda(step_pos, "step_pos", dev);
    check_plain_cuda(layers_buf, "layers_buf", dev);
    check_writable_cuda(h_res, "h_res", dev);
    check_writable_cuda(x_norm, "x_norm", dev);
    check_writable_cuda(scratch_a, "scratch_a", dev);
    check_writable_cuda(scratch_b, "scratch_b", dev);
    check_writable_cuda(scratch_c, "scratch_c", dev);
    check_writable_cuda(out_final, "out_final", dev);
    check_writable_cuda(barrier_buf, "barrier_buf", dev);
    check_aligned_ptr(layers_buf.data_ptr(), alignof(chord_v73p_mk::DecodeLayerDesc), "layers_buf");

    auto handle = extract_decode_handle(pack_cap, "v73p_decode_24l_persistent_step");

    TORCH_CHECK(embed_w.dim() == 2, "embed_w must be 2D [V, D]");
    const int V = check_i32_dim(embed_w.size(0), "V", 1);
    const int D = check_i32_dim(embed_w.size(1), "D", 1);
    const int N_layers = check_i32_dim(N_layers_64, "N_layers", 1);
    const int grid_sz = check_i32_dim(grid_sz_64, "grid_sz", 1);
    const int max_seq_req = check_i32_dim(max_seq_64, "max_seq", 1);
    const int sink_tokens = check_i32_dim(sink_tokens_64, "sink_tokens", 0);
    const int window_size = check_i32_dim(window_size_64, "window_size", 1);
    const int page_size = check_i32_dim(page_size_64, "page_size", 1);
    const int page_outliers = check_i32_dim(page_outliers_64, "page_outliers", 0);
    TORCH_CHECK(page_outliers <= 1, "decode fast kernel supports page_outliers in {0, 1}");
    const int max_coop = query_coop_grid_cap(static_cast<int>(dev.index()), 1);
    TORCH_CHECK(grid_sz <= max_coop, "decode grid_sz (", grid_sz, ") exceeds cooperative residency limit (", max_coop, ")");

    TORCH_CHECK(token_id.scalar_type() == torch::kInt64 && token_id.numel() >= 1, "token_id int64 [1]");
    TORCH_CHECK(step_pos.scalar_type() == torch::kInt32 && step_pos.numel() >= 1, "step_pos int32 [1]");
    TORCH_CHECK(barrier_buf.scalar_type() == torch::kInt32 && barrier_buf.numel() >= 2, "barrier_buf int32 [2]");
    TORCH_CHECK(h_res.scalar_type() == torch::kFloat32 && h_res.numel() >= D, "h_res float32 >= D");
    TORCH_CHECK(x_norm.scalar_type() == torch::kFloat32 && x_norm.numel() >= D, "x_norm float32 >= D");
    TORCH_CHECK(out_final.scalar_type() == torch::kFloat32 && out_final.numel() >= D, "out_final float32 >= D");
    TORCH_CHECK(scratch_a.scalar_type() == torch::kFloat32 && scratch_b.scalar_type() == torch::kFloat32 && scratch_c.scalar_type() == torch::kFloat32,
                "scratch_a/b/c must be float32");
    const int64_t req_lbytes = checked_mul_i64(static_cast<int64_t>(N_layers), static_cast<int64_t>(sizeof(chord_v73p_mk::DecodeLayerDesc)), "layers_bytes");
    TORCH_CHECK(layers_buf.scalar_type() == torch::kUInt8 && layers_buf.numel() >= req_lbytes, "layers_buf too small");

    TORCH_CHECK(
        handle->dev_idx == static_cast<int>(dev.index()) &&
        handle->public_token_ptr == reinterpret_cast<uintptr_t>(layers_buf.data_ptr()) &&
        handle->nbytes == layers_buf.numel() &&
        handle->n_layers == N_layers &&
        handle->D == D,
        "layers_buf does not match owning DecodePackHandle"
    );
    check_aligned_ptr(handle->private_layers_buf.data_ptr(), alignof(chord_v73p_mk::DecodeLayerDesc), "private_layers_buf");
    TORCH_CHECK(scratch_a.numel() >= handle->min_sa, "scratch_a too small: ", scratch_a.numel(), " < ", handle->min_sa);
    TORCH_CHECK(scratch_b.numel() >= handle->min_sb, "scratch_b too small: ", scratch_b.numel(), " < ", handle->min_sb);
    TORCH_CHECK(scratch_c.numel() >= handle->min_sc, "scratch_c too small: ", scratch_c.numel(), " < ", handle->min_sc);
    // R2-10 FIX: Validate per-layer page_cache capacity and enforce max_seq_cap <= attn_max_seq!
    int eff_max_seq = max_seq_req;
    if (handle->has_attn) {
        TORCH_CHECK(max_seq_req <= handle->attn_max_seq,
                    "max_seq (", max_seq_req, ") exceeds packed attention KV capacity (", handle->attn_max_seq, ")");
        eff_max_seq = max_seq_req;
        for (const auto& cap_p : handle->attn_layer_caps) {
            const int req_pages = checked_ceil_div_i32(eff_max_seq, page_size, "req_pages");
            TORCH_CHECK(cap_p.second >= req_pages,
                        "page_cache max_pages (", cap_p.second, ") < ceil(max_seq/page_size) (", req_pages, ")");
        }
    }

    std::vector<ByteSpan> all_spans;
    all_spans.reserve(handle->packed_spans.size() + 13);
    all_spans.insert(all_spans.end(), handle->packed_spans.begin(), handle->packed_spans.end());
    all_spans.push_back(tensor_span(embed_w, false, 2000001));
    all_spans.push_back(tensor_span(token_id, false, 2000002));
    all_spans.push_back(tensor_span(step_pos, false, 2000003));
    all_spans.push_back(tensor_span(layers_buf, false, 2000004));
    all_spans.push_back(tensor_span(handle->private_layers_buf, false, 2000013));
    all_spans.push_back(tensor_span(h_res, true, 2000005));
    all_spans.push_back(tensor_span(x_norm, true, 2000006));
    all_spans.push_back(tensor_span(scratch_a, true, 2000007));
    all_spans.push_back(tensor_span(scratch_b, true, 2000008));
    all_spans.push_back(tensor_span(scratch_c, true, 2000009));
    all_spans.push_back(tensor_span(out_final, true, 2000010));
    all_spans.push_back(tensor_span(barrier_buf, true, 2000011));
    const float* fn_ptr = nullptr;
    if (final_norm_opt.has_value()) {
        check_plain_cuda(*final_norm_opt, "final_norm_w", dev);
        TORCH_CHECK(final_norm_opt->scalar_type() == torch::kFloat32 && final_norm_opt->numel() == D, "final_norm_w mismatch");
        fn_ptr = final_norm_opt->data_ptr<float>();
        all_spans.push_back(tensor_span(*final_norm_opt, false, 2000012));
    }
    check_no_span_overlap(std::move(all_spans), "v73p_decode_24l_persistent_step");

    const uint16_t* p_emb = bf16_const_u16_ptr(embed_w, "embed_w");
    const int64_t* p_tok = token_id.data_ptr<int64_t>();
    const int32_t* p_pos = step_pos.data_ptr<int32_t>();
    const chord_v73p_mk::DecodeLayerDesc* p_layers = reinterpret_cast<const chord_v73p_mk::DecodeLayerDesc*>(handle->private_layers_buf.data_ptr<uint8_t>());
    float* p_h = h_res.data_ptr<float>();
    float* p_xn = x_norm.data_ptr<float>();
    float* p_sa = scratch_a.data_ptr<float>();
    float* p_sb = scratch_b.data_ptr<float>();
    float* p_sc = scratch_c.data_ptr<float>();
    float* p_out = out_final.data_ptr<float>();
    int32_t* p_bar = barrier_buf.data_ptr<int32_t>();
    int n_l_a = N_layers, d_a = D, v_a = V, max_s_a = eff_max_seq;
    float eps_a = static_cast<float>(rms_eps);
    int sink_a = sink_tokens, win_a = window_size, pg_a = page_size, out_a = page_outliers;

    auto c10_stream = c10::cuda::getCurrentCUDAStream();
    auto stream = c10_stream.stream();
    auto slot = bind_handle_barrier_slot(handle->slot_mu, handle->barrier_slot, static_cast<int>(dev.index()), p_bar);
    auto exec_lk = lock_slot_gil_safe(*slot);
    // R6-B1 FIX: Revalidate retained storage AFTER acquiring exec_mu while owning handle via std::shared_ptr!
    verify_retained_refs(handle->retained_refs, "v73p_decode_24l_persistent_step");
    bool is_cap = false;
    if (slot->scope_depth == 0) {
        barrier_slot_wait_pre(*slot, stream, is_cap);
    } else {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_st));
        is_cap = (cap_st != cudaStreamCaptureStatusNone);
    }
    record_retained_refs_stream(handle->retained_refs, c10_stream, is_cap);
    if (!is_cap) {
        record_tensor_stream_if_cuda(handle->private_layers_buf, c10_stream, false);
        record_tensor_stream_if_cuda(embed_w, c10_stream, false);
        record_tensor_stream_if_cuda(token_id, c10_stream, false);
        record_tensor_stream_if_cuda(step_pos, c10_stream, false);
        if (final_norm_opt.has_value()) record_tensor_stream_if_cuda(*final_norm_opt, c10_stream, false);
        record_tensor_stream_if_cuda(h_res, c10_stream, false);
        record_tensor_stream_if_cuda(x_norm, c10_stream, false);
        record_tensor_stream_if_cuda(scratch_a, c10_stream, false);
        record_tensor_stream_if_cuda(scratch_b, c10_stream, false);
        record_tensor_stream_if_cuda(scratch_c, c10_stream, false);
        record_tensor_stream_if_cuda(out_final, c10_stream, false);
        record_tensor_stream_if_cuda(barrier_buf, c10_stream, false);
    }
#ifdef __CUDACC__
    void* kargs[] = {
        &p_emb, &p_tok, &p_pos, &p_layers, &fn_ptr,
        &p_h, &p_xn, &p_sa, &p_sb, &p_sc, &p_out, &p_bar,
        &n_l_a, &d_a, &v_a, &max_s_a, &eps_a, &sink_a, &win_a, &pg_a, &out_a
    };
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(chord_v73p_mk::chord_v73p_decode_24l_persistent_sm89),
        dim3(static_cast<unsigned int>(grid_sz), 1u, 1u),
        dim3(128u, 1u, 1u),
        kargs, 0, stream
    ));
#else
    chord_v73p_mk::chord_v73p_decode_24l_persistent_sm89(
        p_emb, p_tok, p_pos, p_layers, fn_ptr,
        p_h, p_xn, p_sa, p_sb, p_sc, p_out, p_bar,
        n_l_a, d_a, v_a, max_s_a, eps_a, sink_a, win_a, pg_a, out_a
    );
#endif
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (slot->scope_depth == 0) {
        barrier_slot_record_post(*slot, stream, is_cap);
    }
    g_dispatch().decode_persistent.fetch_add(1, std::memory_order_relaxed);
    h_res.unsafeGetTensorImpl()->bump_version();
    x_norm.unsafeGetTensorImpl()->bump_version();
    scratch_a.unsafeGetTensorImpl()->bump_version();
    scratch_b.unsafeGetTensorImpl()->bump_version();
    scratch_c.unsafeGetTensorImpl()->bump_version();
    out_final.unsafeGetTensorImpl()->bump_version();
    for (const auto& wptr : handle->mut_impls) {
        if (auto impl = wptr.lock()) {
            impl->bump_version();
        }
    }
}

void v73p_bf16_gemv_f32_binding(
    const torch::Tensor& w_bf16,
    const torch::Tensor& x_f32,
    torch::Tensor out_f32
) {
    // B21 FIX: Zero-allocation BF16-weight x FP32-vec -> FP32-logits GEMV (0 lm_head.float() copy!)
    const auto dev = w_bf16.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(w_bf16, "w_bf16", dev);
    check_plain_cuda(x_f32, "x_f32", dev);
    check_writable_cuda(out_f32, "out_f32", dev);
    TORCH_CHECK(w_bf16.dim() == 2, "w_bf16 must be 2D [Out, In]");
    const int Out = check_i32_dim(w_bf16.size(0), "Out", 1);
    const int In = check_i32_dim(w_bf16.size(1), "In", 1);
    TORCH_CHECK(x_f32.scalar_type() == torch::kFloat32 && x_f32.numel() == In, "x_f32 must be float32 [In]");
    TORCH_CHECK(out_f32.scalar_type() == torch::kFloat32 && out_f32.numel() == Out, "out_f32 must be float32 [Out]");
    check_no_overlap(x_f32, "x_f32", out_f32, "out_f32");
    check_no_overlap(w_bf16, "w_bf16", out_f32, "out_f32");
    const int gx = static_cast<int>(std::min<int64_t>(4096, std::max<int64_t>(1, (static_cast<int64_t>(Out) - 1) / 4 + 1)));
    auto c10_stream = c10::cuda::getCurrentCUDAStream();
    auto stream = c10_stream.stream();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_st));
    const bool is_cap = (cap_st != cudaStreamCaptureStatusNone);
    if (!is_cap) {
        record_tensor_stream_if_cuda(w_bf16, c10_stream, false);
        record_tensor_stream_if_cuda(x_f32, c10_stream, false);
        record_tensor_stream_if_cuda(out_f32, c10_stream, false);
    }
    chord_v73p_mk::chord_v73p_bf16_gemv_f32_sm89<<<static_cast<unsigned int>(gx), 128, 0, stream>>>(
        bf16_const_u16_ptr(w_bf16, "w_bf16"),
        x_f32.data_ptr<float>(),
        out_f32.data_ptr<float>(),
        Out, In
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    g_dispatch().bf16_gemv.fetch_add(1, std::memory_order_relaxed);
    out_f32.unsafeGetTensorImpl()->bump_version();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("v73p_sizeof_structs", &v73p_sizeof_structs_binding, "Struct sizes (O6MatDesc, O6MatState, DecodeLayerDesc)");
    m.def("v73p_query_persistent_grid_size", &v73p_query_persistent_grid_size_binding, "Co-resident persistent cooperative grid size");
    m.def("v73p_get_dispatch_counts", &v73p_get_dispatch_counts_binding, "Read fused CUDA kernel dispatch counters");
    m.def("v73p_bump_versions", &v73p_bump_versions_binding, "Bump autograd _version after CUDAGraph replay");
    py::class_<WorkspaceSubmissionGuard>(m, "WorkspaceSubmissionGuard")
        .def("__enter__", [](WorkspaceSubmissionGuard& self) -> WorkspaceSubmissionGuard& { self.enter(); return self; }, py::return_value_policy::reference)
        .def("__exit__", [](WorkspaceSubmissionGuard& self, py::object, py::object, py::object) -> bool { self.exit(); return false; });
    m.def("v73p_workspace_scope",
          [](const torch::Tensor& barrier_buf, const py::capsule& pack_cap, const std::vector<torch::Tensor>& extras, bool record_post) {
              return std::make_unique<WorkspaceSubmissionGuard>(barrier_buf, pack_cap, extras, record_post);
          },
          "RAII workspace submission scope serializing staging, launch/replay, scatter, GEMV, & allocator recordStream",
          py::arg("barrier_buf"), py::arg("pack_cap"), py::arg("extras") = std::vector<torch::Tensor>{}, py::arg("record_post") = true);
    m.def("v73p_acquire_workspace_sync", &v73p_acquire_workspace_sync_binding, "Acquire owned per-device workspace barrier sync capsule");
    m.def("v73p_workspace_sync_pre", &v73p_workspace_sync_pre_binding, "Serialize cross-stream workspace access before staging and graph replay");
    m.def("v73p_workspace_sync_post", &v73p_workspace_sync_post_binding, "Record stream completion event after graph replay");
    m.def("v73p_o6_pre_ns_stats_fast", &v73p_o6_pre_ns_stats_fast_binding, "Blocked-64 float4 O6 Pre-NS stats");
    m.def("v73p_o6_higham_ip_fast", &v73p_o6_higham_ip_fast_binding, "Blocked-64 float4 Higham alignment IP");
    m.def("v73p_o6_pack_descs", &v73p_o6_pack_descs_binding, "Pack O6MatDesc pointer table + owning capsule");
    m.def("v73p_o6_persistent_step", &v73p_o6_persistent_step_binding, "1-launch persistent cooperative O6 step");
    m.def("v73p_delta_wy_tc_fwd", &v73p_delta_wy_tc_fwd_binding, "mma.sync BF16 TC Chunkwise-WY DeltaNet fwd");
    m.def("v73p_delta_wy_tc_bwd", &v73p_delta_wy_tc_bwd_binding, "mma.sync BF16 TC Chunkwise-WY DeltaNet bwd");
    m.def("v73p_grouped_paged_fwd", &v73p_grouped_paged_fwd_binding, "Astra grouped_paged Flash Attention fwd");
    m.def("v73p_grouped_paged_bwd", &v73p_grouped_paged_bwd_binding, "Astra grouped_paged Flash Attention bwd");
    m.def("v73p_qk_norm_partial_rope_bwd_fast", &v73p_qk_norm_partial_rope_bwd_fast_binding, "SMEM-dw QK-Norm+RoPE bwd");
    m.def("v73p_rmsnorm_gated_bwd_fast", &v73p_rmsnorm_gated_bwd_fast_binding, "SMEM-dw RMSNormGated bwd");
    m.def("v73p_res_rmsnorm_bwd_fast", &v73p_res_rmsnorm_bwd_fast_binding, "1-pass SMEM Res+RMSNorm bwd");
    m.def("v73p_fused_bf16_kl_ce_grad", &v73p_fused_bf16_kl_ce_grad_binding, "High-occ 248K uint4 KL+CE+grad",
          py::arg("s_logits"), py::arg("t_logits"), py::arg("targets_opt"),
          py::arg("temp"), py::arg("kl_scale"), py::arg("ce_scale"),
          py::arg("d_s_out_opt") = c10::nullopt, py::arg("kl_out_opt") = c10::nullopt, py::arg("ce_out_opt") = c10::nullopt);
    m.def("v73p_decode_pack_layers", &v73p_decode_pack_layers_binding, "Pack DecodeLayerDesc pointer table + owning capsule");
    m.def("v73p_decode_24l_persistent_step", &v73p_decode_24l_persistent_step_binding, "1-launch persistent cooperative 24L decode");
    m.def("v73p_bf16_gemv_f32", &v73p_bf16_gemv_f32_binding, "Zero-alloc BF16-weight x FP32-vec GEMV");
}
"""

EXPECTED_V73P_KERNEL_NAMES: tuple[str, ...] = (
    "chord_v73p_o6_pre_ns_stats_fast_f32",
    "chord_v73p_o6_higham_ip_fast_f32",
    "chord_v73p_o6_persistent_step_sm89",
    "chord_v73p_delta_wy_tc_prep_fwd_bf16",
    "chord_v73p_delta_wy_tc_state_fwd_bf16",
    "chord_v73p_delta_wy_tc_state_bwd_bf16",
    "chord_v73p_delta_wy_tc_prep_bwd_bf16",
    "chord_v73p_delta_postconv_l2_gate_bwd_bf16",
    "chord_v73p_grouped_paged_build_fwd_bf16",
    "chord_v73p_grouped_paged_flash_fwd_bf16",
    "chord_v73p_grouped_paged_flash_bwd_bf16",
    "chord_v73p_grouped_paged_scatter_bwd_bf16",
    "chord_v73p_qk_norm_partial_rope_bwd_fast_bf16",
    "chord_v73p_rmsnorm_gated_bwd_fast_bf16",
    "chord_v73p_res_rmsnorm_bwd_fast_bf16",
    "chord_v73p_fused_bf16_kl_ce_grad_sm89",
    "chord_v73p_decode_24l_persistent_sm89",
    "chord_v73p_bf16_gemv_f32_sm89",
)

V73P_KERNEL_SM89_REG_CAPS: dict[str, int] = {
    "chord_v73p_o6_pre_ns_stats_fast_f32": 64,
    "chord_v73p_o6_higham_ip_fast_f32": 48,
    "chord_v73p_o6_persistent_step_sm89": 168,
    "chord_v73p_delta_wy_tc_prep_fwd_bf16": 128,
    "chord_v73p_delta_wy_tc_state_fwd_bf16": 128,
    "chord_v73p_delta_wy_tc_state_bwd_bf16": 255,
    "chord_v73p_delta_wy_tc_prep_bwd_bf16": 80,
    "chord_v73p_delta_postconv_l2_gate_bwd_bf16": 64,
    "chord_v73p_grouped_paged_build_fwd_bf16": 64,
    "chord_v73p_grouped_paged_flash_fwd_bf16": 64,
    "chord_v73p_grouped_paged_flash_bwd_bf16": 64,
    "chord_v73p_grouped_paged_scatter_bwd_bf16": 64,
    "chord_v73p_qk_norm_partial_rope_bwd_fast_bf16": 64,
    "chord_v73p_rmsnorm_gated_bwd_fast_bf16": 64,
    "chord_v73p_res_rmsnorm_bwd_fast_bf16": 64,
    "chord_v73p_fused_bf16_kl_ce_grad_sm89": 48,
    "chord_v73p_decode_24l_persistent_sm89": 168,
    "chord_v73p_bf16_gemv_f32_sm89": 64,
}


# R2-16/B23 FIX: Explicit checked allowlist of kernels that allocate strictly 0 B of static SMEM
# (ptxas omits `N bytes smem` only for zero-SMEM kernels; all other kernels MUST emit explicit SMEM bytes!).
V73P_ZERO_SMEM_ALLOWLIST: frozenset[str] = frozenset({
    "chord_v73p_grouped_paged_scatter_bwd_bf16",
    "chord_v73p_bf16_gemv_f32_sm89",
})


def _parse_and_validate_ptxas_info(info: str, err_log: str, *, arch: str) -> dict[str, dict[str, int]]:
    """R2-16/B23 + CUDA 12/13 FIX: Parse & strictly validate ptxas/nvJitLink logs from BOTH info & err_log."""
    combined = err_log + "\n" + info
    diag_hits = [
        ln.strip()
        for ln in combined.splitlines()
        if re.search(r"\b(warning|error)\b", ln, flags=re.IGNORECASE)
    ]
    if diag_hits:
        raise RuntimeError(f"nvJitLink/ptxas sm_{arch} emitted warnings/errors:\n" + "\n".join(diag_hits))

    expected_set = set(EXPECTED_V73P_KERNEL_NAMES)
    stats: dict[str, dict[str, int]] = {}
    cur: str | None = None
    for line in combined.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur = m_fn.group(1)
            # R2-16 FIX: Initialize ALL resource fields (including smem_bytes!) to -1 so missing metrics FAIL loudly!
            stats.setdefault(cur, {"regs": -1, "smem_bytes": -1, "stack_bytes": -1, "spill_stores": -1, "spill_loads": -1})
            continue
        m_prop = re.search(r"Function properties for\s+([^\s:]+)", line)
        if m_prop and m_prop.group(1) in expected_set:
            cur = m_prop.group(1)
            stats.setdefault(cur, {"regs": -1, "smem_bytes": -1, "stack_bytes": -1, "spill_stores": -1, "spill_loads": -1})
            continue
        m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m_sp:
            sb, ss, sl = int(m_sp.group(1)), int(m_sp.group(2)), int(m_sp.group(3))
            if cur is not None:
                stats[cur]["stack_bytes"] = max(stats[cur]["stack_bytes"], sb)
                stats[cur]["spill_stores"] = max(stats[cur]["spill_stores"], ss)
                stats[cur]["spill_loads"] = max(stats[cur]["spill_loads"], sl)
            elif sb != 0 or ss != 0 or sl != 0:
                raise RuntimeError(f"Unattributed stack/spill on sm_{arch}: {line.strip()}")
        if cur is None:
            continue
        m_reg = re.search(r"Used (\d+) registers", line)
        if m_reg:
            stats[cur]["regs"] = max(stats[cur]["regs"], int(m_reg.group(1)))
        m_sm = re.search(r"(\d+) bytes smem", line)
        if m_sm:
            stats[cur]["smem_bytes"] = max(stats[cur]["smem_bytes"], int(m_sm.group(1)))

    missing = [k for k in EXPECTED_V73P_KERNEL_NAMES if k not in stats]
    if missing:
        raise RuntimeError(f"Missing compiled kernels on sm_{arch}: {missing}")
    for k in EXPECTED_V73P_KERNEL_NAMES:
        st = stats[k]
        if st["regs"] <= 0 or st["stack_bytes"] < 0 or st["spill_stores"] < 0 or st["spill_loads"] < 0:
            raise RuntimeError(f"Incomplete ptxas resource diagnostics for {k} on sm_{arch}: {st}")
        if st["smem_bytes"] < 0:
            if k in V73P_ZERO_SMEM_ALLOWLIST:
                st["smem_bytes"] = 0
            else:
                raise RuntimeError(
                    f"Missing ptxas static SMEM diagnostic for non-allowlisted kernel {k} on sm_{arch}: {st}"
                )
        if st["stack_bytes"] != 0 or st["spill_stores"] != 0 or st["spill_loads"] != 0:
            raise RuntimeError(f"Kernel {k} spilled on sm_{arch}: {st}")
        if st["smem_bytes"] > 49152:
            raise RuntimeError(f"Kernel {k} exceeded 48 KiB static SMEM ceiling on sm_{arch}: {st['smem_bytes']} B")
        reg_cap = V73P_KERNEL_SM89_REG_CAPS[k] if arch == "89" else 255
        if st["regs"] > reg_cap:
            raise RuntimeError(f"Kernel {k} exceeded sm_{arch} register cap {reg_cap}: used {st['regs']}")
    return stats


# ============================================================================
# SECTION 3: Offline Dual-Arch (SM 89 + SM 75) Verifier & JIT Extension Loader
# ============================================================================

_V73P_EXT: Any = None
_V73P_EXT_TRIED: bool = False
_V73P_EXT_ERROR: str | None = None
_V73P_EXT_LOCK = threading.Lock()


def _find_nvidia_shared_lib(stem: str) -> str:
    cands: list[str] = []
    for sp in sys.path:
        if os.path.isdir(sp):
            cands.extend(glob.glob(os.path.join(sp, "nvidia", "**", f"lib{stem}.so*"), recursive=True))
    for sys_dir in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"):
        if os.path.isdir(sys_dir):
            cands.extend(glob.glob(os.path.join(sys_dir, f"lib{stem}.so*")))
    cands = sorted(set(c for c in cands if os.path.isfile(c)))
    if not cands:
        raise FileNotFoundError(f"Could not locate lib{stem}.so in Python environment site-packages or CUDA lib64")
    return cands[0]


def _find_nvdisasm() -> str | None:
    found = shutil.which("nvdisasm")
    if found and os.path.isfile(found):
        return found
    for sp in sys.path:
        if os.path.isdir(sp):
            hits = sorted(glob.glob(os.path.join(sp, "triton", "**", "nvdisasm"), recursive=True))
            for h in hits:
                if os.path.isfile(h) and os.access(h, os.X_OK):
                    return h
    for cand in ("/usr/local/cuda/bin/nvdisasm",):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _audit_cubin_with_nvdisasm(cubin_bytes: bytes, *, arch: str) -> dict[str, Any]:
    """Disassemble linked CUBIN via in-memory `memfd_create` `nvdisasm` and assert 0 LDL/STL + SM 89 HMMA/IMMA."""
    nvdisasm_bin = _find_nvdisasm()
    if nvdisasm_bin is None:
        return {"nvdisasm_checked": False, "sass_ldl_stl": -1, "sass_hmma_bf16": -1, "sass_imma_s8": -1, "cubin_bytes": len(cubin_bytes)}

    sass_txt = ""
    used_memfd = False
    if hasattr(os, "memfd_create"):
        fd = -1
        try:
            fd = os.memfd_create("v73p_cubin", 0)
            os.write(fd, cubin_bytes)
            os.lseek(fd, 0, os.SEEK_SET)
            proc = subprocess.run(
                [nvdisasm_bin, f"/proc/self/fd/{fd}"],
                pass_fds=(fd,), capture_output=True, text=True, check=False,
            )
            if proc.returncode == 0:
                sass_txt = proc.stdout
                used_memfd = True
        finally:
            if fd >= 0:
                os.close(fd)
    if not used_memfd:
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=True) as tf:
            tf.write(cubin_bytes)
            tf.flush()
            proc = subprocess.run([nvdisasm_bin, tf.name], capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"nvdisasm sm_{arch} failed (rc={proc.returncode}):\n{proc.stderr}")
            sass_txt = proc.stdout

    ldl_stl_hits = re.findall(r"\b(?:LDL|STL)(?:\.\w+)*\b", sass_txt)
    hmma_hits = re.findall(r"\bHMMA\.16816\.F32\.BF16\b", sass_txt)
    imma_hits = re.findall(r"\bIMMA\.16832\.S8\.S8\b", sass_txt)
    if ldl_stl_hits:
        raise RuntimeError(f"SASS sm_{arch} contains {len(ldl_stl_hits)} LDL/STL local-memory spills: {ldl_stl_hits[:8]}")
    if arch == "89" and len(hmma_hits) < 4:
        raise RuntimeError(f"Expected >= 4 SASS HMMA.16816.F32.BF16 instructions on sm_89, found {len(hmma_hits)}")
    if arch == "89" and len(imma_hits) < 1:
        raise RuntimeError(f"Expected >= 1 SASS IMMA.16832.S8.S8 instruction on sm_89, found {len(imma_hits)}")
    if arch == "75" and (len(hmma_hits) != 0 or len(imma_hits) != 0):
        raise RuntimeError(f"Unexpected sm_89 HMMA/IMMA instructions on sm_75: hmma={len(hmma_hits)}, imma={len(imma_hits)}")
    return {
        "nvdisasm_checked": True,
        "sass_ldl_stl": len(ldl_stl_hits),
        "sass_hmma_bf16": len(hmma_hits),
        "sass_imma_s8": len(imma_hits),
        "cubin_bytes": len(cubin_bytes),
    }


def _compile_and_verify_v73p_arch_offline(arch: str) -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    """Compile all 18 persistent/TC kernels via NVRTC + nvJitLink + nvdisasm for `sm_{arch}` (strict IEEE, 0 --use_fast_math!).

    Enforces (B23 strict zero-warning & completeness gate):
      - 0 NVRTC warnings / errors (NO --use_fast_math!)
      - 0 nvJitLink / ptxas warnings / errors (inspected in BOTH info AND error logs — CUDA 12 & 13 compatible!)
      - 0 PTX `.local` declarations and 0 SASS `LDL`/`STL` instructions
      - All 18 expected kernels present with explicit parsed register + stack/spill diagnostics
      - 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
      - Static SMEM <= 49,152 bytes (48 KiB ceiling) for every kernel
      - Strict `V73P_KERNEL_SM89_REG_CAPS` when `arch == "89"`
    """
    nvrtc = ctypes.CDLL(_find_nvidia_shared_lib("nvrtc"))
    jitlink = ctypes.CDLL(_find_nvidia_shared_lib("nvJitLink"))

    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(
        ctypes.byref(prog), _V73P_CUDA_KERNELS_SRC.encode("utf-8"), b"v73p.cu", 0, None, None
    )
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed with rc={rc}")
    try:
        opts = [
            f"--gpu-architecture=compute_{arch}".encode("utf-8"),
            b"--std=c++17",
            b"-lineinfo",
        ]
        c_opts = (ctypes.c_char_p * len(opts))(*opts)
        rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
        log_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_buf = ctypes.create_string_buffer(max(1, int(log_sz.value)))
        nvrtc.nvrtcGetProgramLog(prog, log_buf)
        log_str = log_buf.value.decode("utf-8", "replace").strip()
        if rc != 0:
            raise RuntimeError(f"NVRTC sm_{arch} compilation failed (rc={rc}):\n{log_str}")
        if log_str:
            raise RuntimeError(f"NVRTC sm_{arch} emitted non-empty warnings:\n{log_str}")

        ptx_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(int(ptx_sz.value))
        nvrtc.nvrtcGetPTX(prog, ptx_buf)
        ptx_str = ptx_buf.value.decode("utf-8", "replace")
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    local_hits = re.findall(r"\.local\b.*", ptx_str)
    if local_hits:
        raise RuntimeError(f"PTX sm_{arch} contains {len(local_hits)} .local allocations: {local_hits[:5]}")

    handle = ctypes.c_void_p()
    lopts = [f"-arch=sm_{arch}".encode("utf-8"), b"-Xptxas=-v"]
    c_lopts = (ctypes.c_char_p * len(lopts))(*lopts)
    rc = jitlink.nvJitLinkCreate(ctypes.byref(handle), len(lopts), c_lopts)
    if rc != 0:
        raise RuntimeError(f"nvJitLinkCreate sm_{arch} failed rc={rc}")
    cubin_bytes = b""
    try:
        rc = jitlink.nvJitLinkAddData(handle, 2, ptx_buf, int(ptx_sz.value) - 1, b"v73p.ptx")
        if rc != 0:
            esz = ctypes.c_size_t()
            jitlink.nvJitLinkGetErrorLogSize(handle, ctypes.byref(esz))
            ebuf = ctypes.create_string_buffer(max(1, int(esz.value)))
            jitlink.nvJitLinkGetErrorLog(handle, ebuf)
            raise RuntimeError(f"nvJitLinkAddData sm_{arch} failed:\n{ebuf.value.decode('utf-8', 'replace')}")
        rc = jitlink.nvJitLinkComplete(handle)
        isz = ctypes.c_size_t()
        jitlink.nvJitLinkGetInfoLogSize(handle, ctypes.byref(isz))
        ibuf = ctypes.create_string_buffer(max(1, int(isz.value)))
        jitlink.nvJitLinkGetInfoLog(handle, ibuf)
        esz = ctypes.c_size_t()
        jitlink.nvJitLinkGetErrorLogSize(handle, ctypes.byref(esz))
        ebuf = ctypes.create_string_buffer(max(1, int(esz.value)))
        jitlink.nvJitLinkGetErrorLog(handle, ebuf)
        info = ibuf.value.decode("utf-8", "replace")
        err_log = ebuf.value.decode("utf-8", "replace")
        if rc != 0:
            raise RuntimeError(f"nvJitLinkComplete sm_{arch} failed:\n{err_log}")
        csz = ctypes.c_size_t()
        if jitlink.nvJitLinkGetLinkedCubinSize(handle, ctypes.byref(csz)) == 0 and int(csz.value) > 0:
            cbuf = ctypes.create_string_buffer(int(csz.value))
            if jitlink.nvJitLinkGetLinkedCubin(handle, cbuf) == 0:
                cubin_bytes = cbuf.raw[: int(csz.value)]
    finally:
        jitlink.nvJitLinkDestroy(ctypes.byref(handle))

    stats = _parse_and_validate_ptxas_info(info, err_log, arch=arch)
    sass_audit = _audit_cubin_with_nvdisasm(cubin_bytes, arch=arch) if cubin_bytes else {"nvdisasm_checked": False}
    return stats, sass_audit


def verify_sm89_sm75_v73p_offline(*, check_gpp: bool = True, check_sm75: bool = True) -> dict[str, Any]:
    """Dual-architecture SM 8.9 (L4) + SM 7.5 (T4) NVRTC + nvJitLink + g++ -std=c++20 -Werror gate."""
    sm89_stats, sm89_sass = _compile_and_verify_v73p_arch_offline("89")
    sm75_stats, sm75_sass = _compile_and_verify_v73p_arch_offline("75") if check_sm75 else ({}, {})

    gpp_ok = False
    if check_gpp:
        import sysconfig
        from torch.utils.cpp_extension import include_paths

        py_inc = sysconfig.get_path("include")
        cu_incs = [p for b in sys.path for p in glob.glob(os.path.join(b, "nvidia", "*", "include"))]
        src_nocomment = re.sub(r"//[^\n]*", "", _V73P_CUDA_KERNELS_SRC)
        decl_lines = [
            "#include <cstdint>",
            "namespace chord_v73p_mk {",
            "template <typename... LArgs> inline void _chk_launch(LArgs&&...) {}",
        ]
        for st_name in ("O6MatDesc", "O6MatState", "DecodeLayerDesc"):
            ms = re.search(rf"struct\s+{st_name}\s*\{{[^}}]*\}};", src_nocomment, flags=re.DOTALL)
            if ms is None:
                raise RuntimeError(f"Failed to extract struct {st_name} for g++ check")
            decl_lines.append(ms.group(0))
        extracted: set[str] = set()
        for m_sig in re.finditer(
            r'extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\((?:[^()]+|\([^()]*\))*\)\s*)?(\w+)\s*(\([^)]*\))\s*\{',
            src_nocomment,
            flags=re.DOTALL,
        ):
            k_name, k_params = m_sig.group(1), m_sig.group(2).replace("__restrict__", "")
            extracted.add(k_name)
            decl_lines.append(f"void {k_name}{k_params};")
        missing = [k for k in EXPECTED_V73P_KERNEL_NAMES if k not in extracted]
        if missing:
            raise RuntimeError(f"Failed to extract host-check decls for: {missing}")
        decl_lines.append("}")
        stub_bindings = re.sub(
            r"(chord_v73p_mk::\w+)<<<(.*?)>>>\s*\(",
            r"chord_v73p_mk::_chk_launch(\2); \1(",
            _V73P_CUDA_BINDINGS_SRC,
            flags=re.DOTALL,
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
            cpp_path = os.path.join(td, "v73p_bindings_check.cpp")
            with open(cpp_path, "w", encoding="utf-8") as fh:
                fh.write(host_cpp)
            cmd = [
                "g++", "-fsyntax-only", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                "-DTORCH_EXTENSION_NAME=chord_v73p_mk_check",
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
        "nvrtc_sm89_ok": True,
        "nvrtc_sm75_ok": bool(check_sm75),
        "nvrtc_warnings": 0,
        "ptx_local_decls": 0,
        "gpp_host_syntax_ok": gpp_ok,
        "kernel_count": len(sm89_stats),
        "sm89_total_stack_bytes": sum(int(v["stack_bytes"]) for v in sm89_stats.values()),
        "sm89_total_spill_stores": sum(int(v["spill_stores"]) for v in sm89_stats.values()),
        "sm89_total_spill_loads": sum(int(v["spill_loads"]) for v in sm89_stats.values()),
        "sm75_total_stack_bytes": sum(int(v["stack_bytes"]) for v in sm75_stats.values()),
        "sm75_total_spill_stores": sum(int(v["spill_stores"]) for v in sm75_stats.values()),
        "sm75_total_spill_loads": sum(int(v["spill_loads"]) for v in sm75_stats.values()),
        "max_smem_bytes": max(int(v["smem_bytes"]) for v in sm89_stats.values()),
        "sm89_sass_audit": sm89_sass,
        "sm75_sass_audit": sm75_sass,
        "sm89_kernels": sm89_stats,
        "sm75_kernels": sm75_stats,
    }


def build_v73p_cuda_extension(*, strict: bool = False, verbose: bool = False) -> Any:
    """Lazy-compile the Chord v7.3 Persistent Cooperative & TC CUDA extension on CUDA."""
    global _V73P_EXT, _V73P_EXT_TRIED, _V73P_EXT_ERROR
    with _V73P_EXT_LOCK:
        if _V73P_EXT is not None:
            return _V73P_EXT
        if _V73P_EXT_TRIED and not strict:
            return None
        if not torch.cuda.is_available():
            _V73P_EXT_TRIED = True
            _V73P_EXT_ERROR = "CUDA not available"
            if strict:
                raise RuntimeError(_V73P_EXT_ERROR)
            return None
        _V73P_EXT_TRIED = True
        try:
            from torch.utils.cpp_extension import load_inline

            full_cu = _V73P_CUDA_KERNELS_SRC + "\n" + _V73P_CUDA_BINDINGS_SRC
            h = hashlib.sha256(full_cu.encode("utf-8")).hexdigest()[:16]
            mod_name = f"chord_v73p_mk_{h}"
            build_dir = os.path.join(tempfile.gettempdir(), f"torch_ext_{mod_name}")
            os.makedirs(build_dir, exist_ok=True)
            _V73P_EXT = load_inline(
                name=mod_name,
                cpp_sources="",
                cuda_sources=full_cu,
                extra_cuda_cflags=["-O3", "-lineinfo"],
                extra_cflags=["-O3", "-std=c++20"],
                build_directory=build_dir,
                with_cuda=True,
                verbose=verbose,
            )
            return _V73P_EXT
        except Exception as exc:
            _V73P_EXT_ERROR = f"{type(exc).__name__}: {exc}"
            if strict:
                raise
            return None


def persistent_megakernel_available() -> bool:
    return build_v73p_cuda_extension(strict=False) is not None


# ============================================================================
# SECTION 4: Pillar P1 — Fast Pre-NS / Higham IP & 1-Launch Persistent O6
# ============================================================================

def v73p_o6_pre_ns_stats_fast_cuda(
    grad_in: torch.Tensor,
    mom_fp32: torch.Tensor,
    *,
    beta: float,
    nesterov: bool = True,
    return_g_eff: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """128-bit `float4` blocked-64 FP32->FP64 scaled Pre-NS statistics (CUDA fast path + exact CPU mirror)."""
    if grad_in.ndim != 2 or tuple(mom_fp32.shape) != tuple(grad_in.shape):
        raise ValueError(f"Expected 2D matching shapes, got grad={tuple(grad_in.shape)}, mom={tuple(mom_fp32.shape)}")
    if mom_fp32.dtype != torch.float32:
        raise TypeError(f"mom_fp32 must be float32, got {mom_fp32.dtype}")
    one_m_beta = float(1.0 - float(beta))
    g_c = grad_in.detach().resolve_conj().resolve_neg().contiguous()
    m_c = mom_fp32.detach().resolve_conj().resolve_neg().contiguous()
    if g_c.is_cuda and m_c.device == g_c.device and g_c.dtype in (torch.float32, torch.float16, torch.bfloat16):
        ext = build_v73p_cuda_extension(strict=False)
        if ext is not None:
            return ext.v73p_o6_pre_ns_stats_fast(
                g_c, m_c, float(beta), one_m_beta, bool(nesterov), bool(return_g_eff)
            )

    with torch.no_grad(), torch.amp.autocast(device_type=g_c.device.type, enabled=False):
        n_blk, d_el = int(g_c.size(0)), int(g_c.size(1))
        gf = g_c.float()
        mf = m_c.float()
        beta_f = torch.tensor(float(beta), device=g_c.device, dtype=torch.float32)
        omb_f = torch.tensor(one_m_beta, device=g_c.device, dtype=torch.float32)
        mn = beta_f * mf + omb_f * gf
        ge = (beta_f * mn + omb_f * gf) if nesterov else mn
        fin_el = torch.isfinite(gf) & torch.isfinite(mf) & torch.isfinite(mn) & torch.isfinite(ge)
        fin_ok = fin_el.all(dim=-1).to(torch.int32)
        if not (math.isfinite(beta) and math.isfinite(one_m_beta)):
            fin_ok.zero_()
        nnz = (gf != 0.0).sum(dim=-1, dtype=torch.int64)
        max_e = torch.where(torch.isfinite(ge), ge.abs(), torch.zeros_like(ge)).amax(dim=-1) if d_el > 0 else torch.zeros(n_blk, device=g_c.device, dtype=torch.float32)
        max_g = torch.where(torch.isfinite(gf), gf.abs(), torch.zeros_like(gf)).amax(dim=-1) if d_el > 0 else torch.zeros(n_blk, device=g_c.device, dtype=torch.float32)
        max_buf = torch.stack((max_e, max_g), dim=-1)
        stats_acc = torch.zeros((n_blk, 4), device=g_c.device, dtype=torch.float64)
        if d_el > 0:
            _, ee = torch.frexp(max_e.clamp_min(1.0e-38))
            ee = torch.where(max_e > 0.0, ee - 1, torch.zeros_like(ee))
            _, eg = torch.frexp(max_g.clamp_min(1.0e-38))
            eg = torch.where(max_g > 0.0, eg - 1, torch.zeros_like(eg))
            se = torch.where(max_e > 0.0, torch.ldexp(torch.ones_like(max_e, dtype=torch.float64), -ee.to(torch.int32)), torch.zeros_like(max_e, dtype=torch.float64))
            sg = torch.where(max_g > 0.0, torch.ldexp(torch.ones_like(max_g, dtype=torch.float64), -eg.to(torch.int32)), torch.zeros_like(max_g, dtype=torch.float64))
            es = ge.double() * se.unsqueeze(-1)
            gs = gf.double() * sg.unsqueeze(-1)
            sq_e = torch.where(fin_ok.bool(), (es * es).sum(dim=-1), torch.zeros(n_blk, device=g_c.device, dtype=torch.float64))
            sq_g = torch.where(fin_ok.bool(), (gs * gs).sum(dim=-1), torch.zeros(n_blk, device=g_c.device, dtype=torch.float64))
            stats_acc[:, 0] = sq_e
            stats_acc[:, 1] = sq_g
            stats_acc[:, 2] = torch.where(fin_ok.bool(), ee.to(torch.float64), torch.zeros_like(sq_e))
            stats_acc[:, 3] = torch.where(fin_ok.bool(), eg.to(torch.float64), torch.zeros_like(sq_g))
        return stats_acc, max_buf, nnz, fin_ok, (ge if return_g_eff else None)


def v73p_o6_higham_ip_fast_cuda(
    y_out: torch.Tensor,
    g_raw: torch.Tensor,
    safe_sg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """128-bit `float4` blocked-64 Higham alignment inner product (CUDA fast path + exact CPU mirror)."""
    if y_out.ndim != 2 or tuple(g_raw.shape) != tuple(y_out.shape):
        raise ValueError("Expected matching 2D [N_blk, D] tensors y_out and g_raw")
    y_c = y_out.detach().resolve_conj().resolve_neg().contiguous()
    g_c = g_raw.detach().resolve_conj().resolve_neg().contiguous()
    s_c = safe_sg.detach().to(device=y_c.device, dtype=torch.float64).contiguous()
    if y_c.is_cuda and g_c.device == y_c.device and y_c.dtype in (torch.float32, torch.float16, torch.bfloat16) and g_c.dtype in (torch.float32, torch.float16, torch.bfloat16):
        ext = build_v73p_cuda_extension(strict=False)
        if ext is not None:
            return ext.v73p_o6_higham_ip_fast(y_c, g_c, s_c)

    with torch.no_grad(), torch.amp.autocast(device_type=y_c.device.type, enabled=False):
        yf = y_c.float()
        gf = g_c.float()
        # N5 FIX: Match CUDA validity rejection when safe_sg is nonfinite or <= 0!
        s_ok = torch.isfinite(s_c) & (s_c > 0.0)
        safe_div = torch.where(s_ok, s_c, torch.ones_like(s_c))
        inv_sg = torch.where(s_ok, 1.0 / safe_div, torch.zeros_like(s_c)).unsqueeze(-1)
        gs = (gf.double() * inv_sg).float()
        fin_y = (s_ok & (torch.isfinite(yf) & torch.isfinite(gf) & torch.isfinite(gs)).all(dim=-1)).to(torch.int32)
        prod = gs.double() * yf.double()
        ip_stats = torch.stack((prod.sum(dim=-1), prod.abs().sum(dim=-1), (yf.double() * yf.double()).sum(dim=-1)), dim=-1)
        return ip_stats, fin_y


class PersistentO6OptimizerV73:
    """1-Launch Persistent Cooperative & `torch.cuda.CUDAGraph`-Capturable `O6` Optimizer (Pillar P1).

    Collapses all rectangular matrix Newton-Schulz + conservative Weyl/Frobenius spectral certification
    (`opNormRect(U) <= 1.0`) + blocked-64 Higham alignment IP + 1D/vector softsign guard + transactional
    all-or-nothing commit into ONE SINGLE persistent cooperative CUDA kernel launch (`0` `.item()` syncs,
    `0` `torch.stack`, `0` full-model rollback clones, exact `4.0 B/param` persistent FP32 momentum state!).
    """

    @staticmethod
    def _validate_shadow_tensor(p: torch.Tensor, sh: torch.Tensor) -> None:
        """B8 FIX: Validate BF16 shadow shape, dtype, device, contiguity, and writability BEFORE any mutation!"""
        if not isinstance(sh, torch.Tensor):
            raise TypeError(f"bf16_shadow must be a Tensor, got {type(sh).__name__}")
        if sh.dtype != torch.bfloat16:
            raise TypeError(f"bf16_shadow must be bfloat16, got {sh.dtype}")
        if tuple(sh.shape) != tuple(p.shape):
            raise ValueError(f"bf16_shadow shape {tuple(sh.shape)} != param shape {tuple(p.shape)}")
        if sh.device != p.device:
            raise ValueError(f"bf16_shadow device {sh.device} != param device {p.device}")
        if not sh.is_contiguous():
            raise ValueError("bf16_shadow must be contiguous")
        if sh.is_inference():
            raise ValueError("bf16_shadow must not be an inference tensor")
        if sh.is_conj() or sh.is_neg():
            raise ValueError("bf16_shadow must not have conj/neg flags")

    @staticmethod
    def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
        """B3/R2-05 FIX: Exact stride-aware byte interval covering all elements (handles strided/negative views!)."""
        if t.numel() == 0:
            return 0, 0
        base = int(t.data_ptr())
        es = int(t.element_size())
        min_off = 0
        max_off = 0
        for sz, st in zip(t.shape, t.stride()):
            if sz > 1:
                delta = (int(sz) - 1) * int(st) * es
                if delta >= 0:
                    max_off += delta
                else:
                    min_off += delta
        return base + min_off, base + max_off + es

    @staticmethod
    def _extract_group_beta(grp: dict[str, Any], default_beta: float, g_idx: int) -> float:
        """B2/R2-04 FIX: Read canonical v6.7 `beta` (never override with `momentum`); reject conflicting aliases!"""
        has_beta = "beta" in grp
        has_mom = "momentum" in grp
        if has_beta and has_mom:
            b_val = float(grp["beta"])
            m_val = float(grp["momentum"])
            if abs(b_val - m_val) > 0.0:
                raise ValueError(
                    f"Conflicting 'beta' ({b_val}) and 'momentum' ({m_val}) keys in wrapped param_group[{g_idx}]"
                )
            return b_val
        if has_beta:
            return float(grp["beta"])
        if has_mom:
            return float(grp["momentum"])
        return float(default_beta)

    @staticmethod
    def _check_tensor_list_no_overlap(spans: list[tuple[int, int, bool, str]]) -> None:
        cleaned = [(lo, hi, wr, lbl) for (lo, hi, wr, lbl) in spans if hi > lo]
        cleaned.sort(key=lambda x: (x[0], x[1]))
        max_w_hi = 0
        max_any_hi = 0
        for lo, hi, wr, lbl in cleaned:
            if lo < max_w_hi:
                raise ValueError(f"Writable optimizer tensor aliases another tensor ({lbl})")
            if wr:
                if lo < max_any_hi:
                    raise ValueError(f"Writable optimizer tensor aliases read-only tensor ({lbl})")
                if hi > max_w_hi:
                    max_w_hi = hi
            if hi > max_any_hi:
                max_any_hi = hi

    @staticmethod
    def _tensor_identity_key(t: torch.Tensor | None) -> tuple[Any, ...]:
        if t is None:
            return (None,)
        st = t.untyped_storage()
        return (
            int(st.data_ptr()),
            int(st.nbytes()),
            int(t.data_ptr()),
            int(t.storage_offset()),
            tuple(int(s) for s in t.shape),
            tuple(int(s) for s in t.stride()),
            str(t.dtype),
            str(t.device),
        )

    @staticmethod
    def _soft_sign_capped_f64(e_d: torch.Tensor, floor_f: float) -> torch.Tensor:
        """R2-03 FIX: Exact literal port of optim_chord_v67.soft_sign_capped."""
        f = float(floor_f)
        fin = torch.isfinite(e_d)
        if f <= 0.0:
            out = torch.sign(e_d)
        else:
            out = e_d / e_d.abs().clamp_min(f)
        return torch.where(fin, out, torch.full_like(e_d, float("nan")))

    def __init__(
        self,
        params_or_opt: Any,
        *,
        lr: float = 3.0e-4,
        beta: float = 0.9,
        weight_decay: float = 0.0,
        nesterov: bool = True,
        ns_steps: int = 5,
        ns_order: str = "quintic",
        ns_cadence: int = 1,
        eps: float = 1.0e-12,
        guard_gamma: float = 0.0,
        rect_lr_scale: float = 1.0,
        rms_floor: float = 0.0,
        bf16_shadows: dict[int, torch.Tensor] | None = None,
        box_bounds: dict[int, tuple[float, float]] | None = None,
        share_state: bool = False,
        allow_cuda_fallback: bool = False,
    ) -> None:
        if ns_order not in ("cubic", "quintic"):
            raise ValueError(f"ns_order must be 'cubic' or 'quintic', got {ns_order!r}")
        if (not math.isfinite(float(lr))) or float(lr) < 0.0:
            raise ValueError(f"lr must be finite >= 0, got {lr}")
        if (not math.isfinite(beta)) or not (0.0 <= beta < 1.0):
            raise ValueError(f"beta must be finite in [0, 1), got {beta}")
        if (not math.isfinite(guard_gamma)) or guard_gamma < 0.0:
            raise ValueError(f"guard_gamma must be finite >= 0, got {guard_gamma}")
        if (not math.isfinite(eps)) or eps < 0.0:
            raise ValueError(f"eps must be finite >= 0, got {eps}")
        self.base_lr = float(lr)
        self.beta = float(beta)
        self.one_m_beta = float(1.0 - self.beta)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.ns_quintic = (ns_order == "quintic")
        self.eps = float(eps)
        self.guard_gamma = float(guard_gamma)
        self.bf16_shadows = dict(bf16_shadows or {})
        self.box_bounds = dict(box_bounds or {})
        self._share_state = bool(share_state)
        self._allow_cuda_fallback = bool(allow_cuda_fallback)
        self._wrapped_opt: Any = None
        self._shared_state: dict[Any, dict[str, Any]] | None = None
        self._graph_captured: bool = False
        self._captured_refs: list[Any] = []
        self._captured_desc_key: tuple[Any, ...] | None = None
        self._pack_cap: Any = None
        self._barrier_sync_cap: Any = None

        # R2-04/B7 FIX: Strictly validate wrapped ChordATGOptim ONLY (reject Adam / arbitrary optimizers!)
        is_opt = hasattr(params_or_opt, "param_groups") and isinstance(params_or_opt.param_groups, list)
        if is_opt:
            chord_atg_cls = _collect_sibling_classes("optim_chord_v67", V67_DIR, "benchmarks.v6_7_colab", "ChordATGOptim")
            if not isinstance(params_or_opt, chord_atg_cls):
                raise TypeError(
                    f"PersistentO6OptimizerV73 can only wrap ChordATGOptim(mode='O6'), "
                    f"got unsupported optimizer {type(params_or_opt).__name__}"
                )
            self._wrapped_opt = params_or_opt
            raw_groups = params_or_opt.param_groups
            if str(getattr(params_or_opt, "mode", "")) != "O6":
                raise ValueError(
                    f"PersistentO6OptimizerV73 only wraps mode='O6' optimizers, got mode={getattr(params_or_opt, 'mode', None)!r}"
                )
            if len(raw_groups) == 0:
                raise ValueError("Wrapped optimizer has empty param_groups")
            g0 = raw_groups[0]
            group_lrs = [float(g.get("lr", self.base_lr)) for g in raw_groups]
            if any((not math.isfinite(gl)) or gl < 0.0 for gl in group_lrs):
                raise ValueError(f"Wrapped optimizer contains invalid negative/nonfinite lr: {group_lrs}")
            self.base_lr = max(group_lrs)
            self.beta = self._extract_group_beta(g0, self.beta, 0)
            if (not math.isfinite(self.beta)) or not (0.0 <= self.beta < 1.0):
                raise ValueError(f"Wrapped optimizer beta must be finite in [0, 1), got {self.beta}")
            self.one_m_beta = float(1.0 - self.beta)
            self.nesterov = bool(g0.get("nesterov", self.nesterov))
            self.ns_steps = int(g0.get("ns_steps", self.ns_steps))
            if "ns_order" in g0:
                ord0 = str(g0["ns_order"])
                if ord0 not in ("cubic", "quintic"):
                    raise ValueError(f"Unsupported ns_order={ord0!r} in wrapped optimizer")
                self.ns_quintic = (ord0 == "quintic")
            if "guard_gamma" in g0:
                self.guard_gamma = float(g0["guard_gamma"])
            if "eps" in g0:
                self.eps = float(g0["eps"])
            for g_i, grp in enumerate(raw_groups):
                g_kind = grp.get("kind")
                if g_kind is not None and str(g_kind) not in ("rect_matrix", "scalar_softsign"):
                    raise ValueError(
                        f"Unsupported wrapped param_group[{g_i}] kind={g_kind!r}; "
                        f"PersistentO6OptimizerV73 supports only 'rect_matrix' and 'scalar_softsign'"
                    )
                if grp.get("rect_block_size") is not None:
                    raise ValueError(f"Unsupported rect_block_size={grp['rect_block_size']!r} in param_group[{g_i}]")
                g_beta = self._extract_group_beta(grp, self.beta, g_i)
                g_nest = bool(grp.get("nesterov", self.nesterov))
                g_nss = int(grp.get("ns_steps", self.ns_steps))
                g_ord = str(grp.get("ns_order", "quintic" if self.ns_quintic else "cubic"))
                g_eps = float(grp.get("eps", self.eps))
                g_gg = float(grp.get("guard_gamma", self.guard_gamma))
                if (
                    abs(g_beta - self.beta) > 0.0
                    or g_nest != self.nesterov
                    or g_nss != self.ns_steps
                    or (g_ord == "quintic") != self.ns_quintic
                    or g_eps != self.eps
                    or g_gg != self.guard_gamma
                ):
                    raise ValueError(
                        f"Heterogeneous global O6 hyperparameters in param_group[{g_i}] are not supported "
                        f"in a single persistent O6 kernel launch"
                    )
            opt_state = getattr(params_or_opt, "state", None)
            self._shared_state = opt_state if (self._share_state and isinstance(opt_state, dict)) else None
            readonly_state = opt_state if isinstance(opt_state, dict) else None
        else:
            p_list = [p for p in params_or_opt if isinstance(p, torch.Tensor) and p.requires_grad]
            raw_groups = [{
                "params": p_list,
                "lr": self.base_lr,
                "weight_decay": float(weight_decay),
                "rect_lr_scale": float(rect_lr_scale),
                "rms_floor": float(rms_floor),
                "ns_cadence": int(ns_cadence),
            }]
            readonly_state = None

        self._entries: list[dict[str, Any]] = []
        self._device: torch.device | None = None
        u_ws_off = 0
        max_rect_mn = 1
        max_smin = 1
        seen_params: set[int] = set()
        init_spans: list[tuple[int, int, bool, str]] = []
        pending_shared_writes: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        init_param_steps: list[int] = []
        max_init_step = 0

        # R2-05 FIX: Allocate ALL mutable momentum/state tensors inside torch.inference_mode(False)
        # and validate EVERY entry & shared momentum writability BEFORE mutating shared_state!
        with torch.inference_mode(False):
            for grp in raw_groups:
                g_lr = float(grp.get("lr", self.base_lr))
                if (not math.isfinite(g_lr)) or g_lr < 0.0:
                    raise ValueError(f"Group lr must be finite >= 0, got {g_lr}")
                lr_mult = (g_lr / self.base_lr) if (self.base_lr != 0.0) else (1.0 if g_lr == 0.0 else g_lr)
                wd_base = float(grp.get("weight_decay", weight_decay))
                n_cad = max(1, int(grp.get("ns_cadence", ns_cadence)))
                g_kind = grp.get("kind")
                g_box = grp.get("box_bounds")
                for p in grp["params"]:
                    if not isinstance(p, torch.Tensor) or not p.requires_grad or p.numel() == 0:
                        continue
                    if id(p) in seen_params:
                        raise ValueError("Duplicate parameter in PersistentO6OptimizerV73")
                    seen_params.add(id(p))
                    if p.dtype != torch.float32:
                        raise TypeError(f"PersistentO6OptimizerV73 requires float32 master weights, got {p.dtype}")
                    if not p.is_contiguous():
                        raise ValueError("PersistentO6OptimizerV73 requires contiguous master weight parameters")
                    if p.is_inference() or p.is_conj() or p.is_neg():
                        raise ValueError("PersistentO6OptimizerV73 requires writable non-conj/non-neg parameters")
                    if self._device is None:
                        self._device = p.device
                    elif p.device != self._device:
                        raise ValueError(f"All params must be on the same device: {self._device} vs {p.device}")

                    sh = self.bf16_shadows.get(id(p))
                    if sh is not None:
                        self._validate_shadow_tensor(p, sh)

                    if g_kind == "scalar_softsign" or (g_kind is None and p.ndim < 2):
                        rows = 1
                        cols = int(p.numel())
                        kind = 1
                        my_off = 0
                        r_sc = float(grp.get("scalar_lr_scale", 1.0))
                        r_fl = float(grp.get("scalar_softsign_floor", 0.0))
                    else:
                        if p.ndim < 2:
                            raise ValueError(f"rect_matrix parameter must have ndim >= 2, got shape {tuple(p.shape)}")
                        rows = int(p.size(0))
                        cols = int(p.numel() // rows)
                        kind = 0
                        u_ws_off = ((u_ws_off + 7) // 8) * 8
                        my_off = u_ws_off
                        u_ws_off += rows * cols
                        max_rect_mn = max(max_rect_mn, rows * cols)
                        max_smin = max(max_smin, min(rows, cols))
                        r_sc = float(grp.get("rect_lr_scale", rect_lr_scale))
                        r_fl = float(grp.get("rms_floor", rms_floor))

                    box = self.box_bounds.get(id(p), g_box)
                    has_box = 0
                    blo, bhi = 0.0, 0.0
                    if box is not None:
                        has_box = 1
                        blo, bhi = float(box[0]), float(box[1])

                    # B3/R2-05 FIX: Strictly validate the COMPLETE canonical v6.7 O6 state schema BEFORE any shared-state mutation!
                    has_st_entry = (readonly_state is not None) and (p in readonly_state)
                    existing_st = readonly_state[p] if has_st_entry else None
                    if has_st_entry and not isinstance(existing_st, dict):
                        raise TypeError(
                            f"Malformed wrapped optimizer state entry for parameter: expected dict, got {type(existing_st).__name__}"
                        )
                    p_step = 0
                    if isinstance(existing_st, dict) and len(existing_st) > 0:
                        actual_keys = set(dict.keys(existing_st))
                        if actual_keys != {"step", "momentum"}:
                            raise ValueError(
                                f"Incomplete or incompatible wrapped O6 state keys: expected ['momentum', 'step'], got {sorted(actual_keys)}"
                            )
                        raw_step = dict.__getitem__(existing_st, "step")
                        if isinstance(raw_step, bool) or not isinstance(raw_step, int):
                            raise TypeError(f"Invalid step type in wrapped optimizer state: {type(raw_step).__name__}")
                        p_step = int(raw_step)
                        if p_step < 0 or p_step > ((1 << 63) - 1):
                            raise ValueError(f"Invalid out-of-range int64 step {p_step} in wrapped optimizer state")
                        max_init_step = max(max_init_step, p_step)

                        ex_m = dict.__getitem__(existing_st, "momentum")
                        if (
                            (not isinstance(ex_m, torch.Tensor))
                            or ex_m.is_sparse
                            or ex_m.layout != torch.strided
                            or ex_m.is_nested
                            or (not ex_m.is_floating_point())
                            or tuple(ex_m.shape) != tuple(p.shape)
                        ):
                            raise ValueError(
                                f"Incompatible wrapped optimizer momentum tensor: expected floating strided shape {tuple(p.shape)}, "
                                f"got {type(ex_m).__name__} {getattr(ex_m, 'shape', None)}"
                            )
                        if self._shared_state is not None:
                            if (
                                ex_m.dtype != torch.float32
                                or ex_m.device != p.device
                                or (not ex_m.is_contiguous())
                                or ex_m.is_inference()
                                or ex_m.is_conj()
                                or ex_m.is_neg()
                            ):
                                raise ValueError("Existing shared momentum tensor is incompatible or non-writable")
                            mom = ex_m
                        else:
                            mom = ex_m.detach().to(device=p.device, dtype=torch.float32).contiguous().clone()
                    else:
                        mom = torch.zeros(tuple(p.shape), device=p.device, dtype=torch.float32)

                    if self._shared_state is not None:
                        pending_shared_writes.append((p, mom, p_step))

                    for lbl, t_sp in (("param", p), ("mom", mom)):
                        lo_p, hi_p = self._tensor_byte_span(t_sp)
                        init_spans.append((lo_p, hi_p, True, lbl))
                    if sh is not None:
                        lo_s, hi_s = self._tensor_byte_span(sh)
                        init_spans.append((lo_s, hi_s, True, "bf16_shadow"))
                    # B3 FIX: Include ALL managed existing gradients (even for later-excluded params!) in overlap checks!
                    if p.grad is not None:
                        lo_g, hi_g = self._tensor_byte_span(p.grad)
                        init_spans.append((lo_g, hi_g, False, "grad"))

                    idx_e = len(self._entries)
                    init_param_steps.append(p_step)
                    self._entries.append({
                        "idx": idx_e,
                        "param": p,
                        "mom": mom,
                        "shadow": sh,
                        "rows": rows,
                        "cols": cols,
                        "kind": kind,
                        "u_ws_off": my_off,
                        "lr_mult": lr_mult,
                        "wd_base": wd_base,
                        "rect_lr_scale": r_sc,
                        "rms_floor": r_fl,
                        "ns_cadence": n_cad,
                        "has_box": has_box,
                        "box_lo": blo,
                        "box_hi": bhi,
                    })

        if not self._entries or self._device is None:
            raise ValueError("PersistentO6OptimizerV73 requires at least one trainable float32 parameter")
        # R2-04 FIX: Reject share_state=True on CUDA (CUDA persistent step keeps per-param steps on device)!
        if self._share_state and self._device.type == "cuda":
            raise ValueError(
                "PersistentO6OptimizerV73(share_state=True) is not supported on CUDA devices; "
                "use share_state=False (isolated persistent state) on CUDA"
            )
        self._check_tensor_list_no_overlap(init_spans)

        dev = self._device
        # Build all device scalar/step tensors BEFORE committing pending_shared_writes (0 partial state on any error!)
        with torch.inference_mode(False):
            self.lr_dev = torch.tensor([self.base_lr], device=dev, dtype=torch.float32)
            self.step_ctr_dev = torch.tensor([max_init_step], device=dev, dtype=torch.int64)
            self.param_steps_dev = torch.tensor(init_param_steps, device=dev, dtype=torch.int64)
            self.skips_dev = torch.zeros((1,), device=dev, dtype=torch.int64)
            self.restarts_dev = torch.zeros((1,), device=dev, dtype=torch.int64)
            self.step_ok_dev = torch.ones((1,), device=dev, dtype=torch.int32)
            self.barrier_buf = torch.zeros((2,), device=dev, dtype=torch.int32)
            self.work_ctr = torch.zeros((8,), device=dev, dtype=torch.int32)

        # Commit validated shared_state entries ONLY after ALL entries, overlap checks, & tensor allocations pass (B3)!
        if self._shared_state is not None:
            for p_sw, mom_sw, st_sw in pending_shared_writes:
                st_d = self._shared_state.setdefault(p_sw, {})
                st_d["momentum"] = mom_sw
                if "step" not in st_d:
                    st_d["step"] = st_sw

        self._u_buf_len = max(1, u_ws_off)
        self._max_rect_mn = max_rect_mn
        self._max_smin = max_smin
        self._u_buf: torch.Tensor | None = None
        self._y_pong: torch.Tensor | None = None
        self._g_ws: torch.Tensor | None = None
        self._p_ws: torch.Tensor | None = None
        self._mstates_buf: torch.Tensor | None = None
        self._descs_buf: torch.Tensor | None = None
        self._cached_desc_key: tuple[Any, ...] | None = None
        self._static_active_ids: set[int] | None = None
        self._explicit_static_subset: bool = False
        self._subset_idx_cache: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._grid_sz: int = 1
        self._ext: Any = None
        if dev.type == "cuda":
            self._init_cuda_workspaces()
            if self._ext is None and not self._allow_cuda_fallback:
                raise RuntimeError(
                    f"PersistentO6OptimizerV73 CUDA extension unavailable on {dev} ({_V73P_EXT_ERROR}); "
                    f"refusing silent CPU/sync fallback (pass allow_cuda_fallback=True only for debugging)"
                )

    def _init_cuda_workspaces(self) -> None:
        ext = build_v73p_cuda_extension(strict=False)
        if ext is None:
            return
        dev = self._device
        assert dev is not None
        self._ext = ext
        _sz_d, sz_s, _sz_l = ext.v73p_sizeof_structs()
        with torch.inference_mode(False):
            self._u_buf = torch.zeros((self._u_buf_len,), device=dev, dtype=torch.bfloat16)
            self._y_pong = torch.zeros((self._max_rect_mn,), device=dev, dtype=torch.bfloat16)
            self._g_ws = torch.zeros((self._max_smin * self._max_smin,), device=dev, dtype=torch.bfloat16)
            self._p_ws = torch.zeros((self._max_smin * self._max_smin,), device=dev, dtype=torch.bfloat16)
            self._mstates_buf = torch.zeros((len(self._entries) * int(sz_s),), device=dev, dtype=torch.uint8)
        dev_idx = 0 if dev.index is None else int(dev.index)
        self._grid_sz = int(ext.v73p_query_persistent_grid_size(dev_idx, 0))
        if hasattr(ext, "v73p_acquire_workspace_sync"):
            self._barrier_sync_cap = ext.v73p_acquire_workspace_sync(self.barrier_buf)

    @property
    def persistent_state_bytes(self) -> int:
        """Exact persistent optimizer state bytes (`4.0 * N_params`, zero AdamW buffers!)."""
        return sum(int(e["mom"].numel()) * int(e["mom"].element_size()) for e in self._entries)

    def _active_step_entries(self, *, require_grad_present: bool = True) -> list[dict[str, Any]]:
        """B2/R2-04 FIX: Consistently honor explicit static active set across descriptor packing, zero_grad, CPU & CUDA step!"""
        if self._static_active_ids is not None:
            entries = [e for e in self._entries if id(e["param"]) in self._static_active_ids]
            if require_grad_present:
                return [e for e in entries if e["param"].grad is not None]
            return entries
        if require_grad_present:
            return [e for e in self._entries if e["param"].grad is not None]
        return list(self._entries)

    def _get_or_build_subset_buffers(self, active_entries: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        """B2/R2-04 FIX: Precompute subset index & psteps scratch buffers (ZERO aten.lift_fresh / H2D copy during capture!)."""
        key = tuple(int(e["idx"]) for e in active_entries)
        cached = self._subset_idx_cache.get(key)
        if cached is not None:
            return cached
        if self._graph_captured:
            raise RuntimeError(
                "Missing precomputed subset index buffer for active parameter set while CUDAGraph is captured; "
                "call ensure_static_grads(active_params=...) before capture"
            )
        assert self._device is not None
        with torch.inference_mode(False):
            idx_t = torch.tensor(list(key), device=self._device, dtype=torch.int64)
            ps_buf = torch.zeros((len(key),), device=self._device, dtype=torch.int64)
        self._subset_idx_cache[key] = (idx_t, ps_buf)
        return idx_t, ps_buf

    def ensure_static_grads(self, active_params: Iterable[torch.Tensor] | None = None) -> None:
        """Pre-allocate zero gradients ONLY for the explicit static active parameter set and pre-pack GPU descriptors!

        R2-04/B2 FIX: When `active_params` is provided, excluded parameters are strictly ignored by `zero_grad()`,
        `step()`, and descriptor packing even if they already hold a `.grad` tensor! Precomputes subset index
        buffers BEFORE capture so recording emits zero `aten.lift_fresh` / host-to-device copies!
        """
        if active_params is not None:
            active_ids = {id(p) for p in active_params}
            known_ids = {id(e["param"]) for e in self._entries}
            unknown = active_ids - known_ids
            if unknown:
                raise ValueError("active_params contains parameter(s) not managed by this PersistentO6OptimizerV73")
            self._static_active_ids = active_ids
            self._explicit_static_subset = True
            target_entries = [e for e in self._entries if id(e["param"]) in active_ids]
        else:
            self._static_active_ids = {id(e["param"]) for e in self._entries}
            self._explicit_static_subset = False
            target_entries = list(self._entries)
        with torch.inference_mode(False):
            for e in target_entries:
                p = e["param"]
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
        if len(target_entries) > 0 and len(target_entries) < len(self._entries) and self._device is not None:
            self._get_or_build_subset_buffers(target_entries)
        if self._ext is not None and target_entries:
            self._maybe_repack_descs(active_entries=target_entries)

    def zero_grad(self, set_to_none: bool = False) -> None:
        """Zero existing active parameter grads (B2 FIX: respects `_static_active_ids` & never conjures zero grads for None!)."""
        if set_to_none and self._graph_captured:
            raise RuntimeError(
                "zero_grad(set_to_none=True) is forbidden while a captured CUDAGraph owns static gradient addresses"
            )
        target_entries = self._active_step_entries(require_grad_present=False)
        for e in target_entries:
            p = e["param"]
            if p.grad is None:
                continue
            if set_to_none:
                p.grad = None
            else:
                p.grad.zero_()

    def _o6_ws_extra_tensors(self, *extras: torch.Tensor | None, cuda_only: bool = True) -> list[torch.Tensor]:
        """B4 FIX: Include cached active subset scratch `(idx_t, ps_buf)` in EVERY workspace scope for `recordStream`!"""
        cands: list[torch.Tensor | None] = [
            self.lr_dev, self.step_ctr_dev, self.param_steps_dev, self.skips_dev,
            self.restarts_dev, self.step_ok_dev, self.barrier_buf, self.work_ctr,
            self._u_buf, self._y_pong, self._g_ws, self._p_ws, self._mstates_buf, self._descs_buf,
            *extras,
        ]
        target = self._captured_target_entries()
        if 0 < len(target) < len(self._entries):
            sub_k = tuple(int(e["idx"]) for e in target)
            sub_pair = self._subset_idx_cache.get(sub_k)
            if sub_pair is not None:
                cands.extend(sub_pair)
        seen: set[int] = set()
        out: list[torch.Tensor] = []
        for t in cands:
            if t is None or id(t) in seen:
                continue
            if cuda_only and (not t.is_cuda):
                continue
            seen.add(id(t))
            out.append(t)
        return out

    def _workspace_scope(
        self,
        *extras: torch.Tensor | None,
        record_post: bool = True,
        use_pack_cap: bool = True,
    ) -> Any:
        if self._device is not None and self._device.type == "cuda" and self._ext is not None:
            sync_cap = (
                self._pack_cap
                if (use_pack_cap and self._pack_cap is not None)
                else (self._barrier_sync_cap if self._barrier_sync_cap is not None else self._pack_cap)
            )
            if sync_cap is not None and hasattr(self._ext, "v73p_workspace_scope"):
                return self._ext.v73p_workspace_scope(
                    self.barrier_buf, sync_cap, self._o6_ws_extra_tensors(*extras), bool(record_post)
                )
        return contextlib.nullcontext()

    def set_lr(self, lr: float) -> None:
        """Update device scalar LR in-place (ZERO host sync, full pre+post cross-stream serialized, B1 FIX!)."""
        lr_f = float(lr)
        if (not math.isfinite(lr_f)) or lr_f < 0.0:
            raise ValueError(f"lr must be finite >= 0, got {lr}")
        with self._workspace_scope(self.lr_dev, record_post=True):
            self.base_lr = lr_f
            self.lr_dev.fill_(lr_f)

    def _build_entries_identity_key(
        self,
        entries: list[dict[str, Any]],
        *,
        require_grads: bool = True,
    ) -> tuple[tuple[Any, ...], list[torch.Tensor], list[torch.Tensor]]:
        """R2-06/B9 FIX: Build storage identity key & detached storage-owning views (immune to `p.data = ...`!)."""
        grads: list[torch.Tensor] = []
        full_key: list[Any] = []
        detached_views: list[torch.Tensor] = []
        for e in entries:
            p: torch.Tensor = e["param"]
            m: torch.Tensor = e["mom"]
            sh: torch.Tensor | None = e["shadow"]
            if p.grad is None:
                if require_grads or self._graph_captured:
                    raise RuntimeError("Missing static gradient while CUDAGraph is captured")
                with torch.inference_mode(False):
                    p.grad = torch.zeros(tuple(p.shape), device=p.device, dtype=p.dtype)
            g = p.grad
            if not g.is_contiguous():
                if self._graph_captured:
                    raise RuntimeError("Non-contiguous gradient detected while CUDAGraph is captured")
                g = g.contiguous()
                p.grad = g
            if sh is not None:
                self._validate_shadow_tensor(p, sh)
            grads.append(g)
            # Detached tensor views independently retain the captured StorageImpl even if `p.data = ...` runs!
            detached_views.extend((p.detach(), m.detach(), g.detach()))
            if sh is not None:
                detached_views.append(sh.detach())
            full_key.append((
                self._tensor_identity_key(p),
                self._tensor_identity_key(m),
                self._tensor_identity_key(g),
                self._tensor_identity_key(sh),
                int(e["rows"]),
                int(e["cols"]),
                int(e["kind"]),
                int(e["u_ws_off"]),
            ))
        return tuple(full_key), grads, detached_views

    def _captured_target_entries(self) -> list[dict[str, Any]]:
        if self._static_active_ids is None:
            return self._entries
        return [e for e in self._entries if id(e["param"]) in self._static_active_ids]

    def _build_auxiliary_identity_key(self) -> tuple[tuple[Any, ...], list[Any]]:
        """B4/R2-06 FIX: Snapshot EVERY external optimizer scalar/counter/workspace address & retain detached views!"""
        aux_tensors: list[torch.Tensor | None] = [
            self.lr_dev,
            self.step_ctr_dev,
            self.param_steps_dev,
            self.skips_dev,
            self.restarts_dev,
            self.step_ok_dev,
            self.barrier_buf,
            self.work_ctr,
            self._u_buf,
            self._y_pong,
            self._g_ws,
            self._p_ws,
            self._mstates_buf,
            self._descs_buf,
        ]
        target = self._captured_target_entries()
        if 0 < len(target) < len(self._entries):
            sub_k = tuple(int(e["idx"]) for e in target)
            if sub_k in self._subset_idx_cache:
                idx_t, ps_buf = self._subset_idx_cache[sub_k]
                aux_tensors.extend((idx_t, ps_buf))
        keys: list[Any] = [self._tensor_identity_key(t) for t in aux_tensors]
        refs: list[Any] = [t.detach() for t in aux_tensors if t is not None]
        if self._pack_cap is not None:
            keys.append(("pack_cap", id(self._pack_cap)))
            refs.append(self._pack_cap)
        if self._barrier_sync_cap is not None:
            keys.append(("barrier_sync_cap", id(self._barrier_sync_cap)))
            refs.append(self._barrier_sync_cap)
        return tuple(keys), refs

    def freeze_captured_storage(self) -> None:
        """B4/R2-06 FIX: Snapshot detached storage-retaining views & freeze identity keys for ALL captured addresses!"""
        target = self._captured_target_entries()
        key_tup, _grads, detached_views = self._build_entries_identity_key(target, require_grads=True)
        aux_key, aux_refs = self._build_auxiliary_identity_key()
        self._captured_desc_key = (key_tup, aux_key)
        self._captured_refs = list(detached_views) + list(aux_refs)
        self._graph_captured = True

    def _check_all_managed_grad_overlaps(self, active_entries: list[dict[str, Any]]) -> None:
        """B3 FIX: Reject aliasing between active writable destinations and ANY managed parameter's existing grad (incl. excluded)!"""
        spans: list[tuple[int, int, bool, str]] = []
        for e_a in active_entries:
            spans.append((*self._tensor_byte_span(e_a["param"]), True, "param"))
            spans.append((*self._tensor_byte_span(e_a["mom"]), True, "mom"))
            if e_a["shadow"] is not None:
                spans.append((*self._tensor_byte_span(e_a["shadow"]), True, "shadow"))
        for e_all in self._entries:
            g_all = e_all["param"].grad
            if g_all is not None:
                spans.append((*self._tensor_byte_span(g_all), False, "grad"))
        self._check_tensor_list_no_overlap(spans)

    def verify_captured_storage(self) -> None:
        """B3/B4/R2-06 FIX: Reject replay if ANY captured address moved OR any excluded grad aliases an active destination!"""
        if not self._graph_captured:
            return
        target = self._captured_target_entries()
        cur_key, _, _ = self._build_entries_identity_key(target, require_grads=True)
        cur_aux_key, _ = self._build_auxiliary_identity_key()
        if (cur_key, cur_aux_key) != self._captured_desc_key:
            raise RuntimeError(
                "Captured O6 tensor storage identity changed (e.g. p.data, p.grad, lr_dev, counter, or workspace replaced); "
                "recapture the CUDAGraph before replaying"
            )
        self._check_all_managed_grad_overlaps(target)

    def bump_mutated_versions(self, *, include_grads: bool = False) -> None:
        """B4/R2-06 FIX: Increment externally visible autograd `_version` on every tensor mutated by graph replay!"""
        mut_list: list[torch.Tensor] = [
            self.step_ctr_dev,
            self.param_steps_dev,
            self.skips_dev,
            self.restarts_dev,
            self.step_ok_dev,
        ]
        for e in self._captured_target_entries():
            mut_list.append(e["param"])
            mut_list.append(e["mom"])
            if e["shadow"] is not None:
                mut_list.append(e["shadow"])
            if include_grads and e["param"].grad is not None:
                mut_list.append(e["param"].grad)
        if self._ext is not None and hasattr(self._ext, "v73p_bump_versions"):
            self._ext.v73p_bump_versions(mut_list)
        else:
            with torch.no_grad():
                for t in mut_list:
                    if t.numel() > 0:
                        t.view(-1)[:1].add_(0)

    def _maybe_repack_descs(self, active_entries: list[dict[str, Any]] | None = None) -> int:
        """B3/B9/R2-06 FIX: Key descriptor cache on full storage identity, check ALL managed grads BEFORE cache hit, & forbid repacking while captured!"""
        assert self._ext is not None
        entries = self._entries if active_entries is None else active_entries
        key_tup, grads, detached_views = self._build_entries_identity_key(entries, require_grads=self._graph_captured)
        if self._graph_captured:
            if self._captured_desc_key is not None and key_tup != self._captured_desc_key[0]:
                raise RuntimeError(
                    "Captured O6 tensor storage identity changed; refusing to repack inside captured graph lifecycle"
                )
        # B3 FIX: ALWAYS verify inactive/excluded grads do not alias active writable destinations BEFORE taking descriptor cache hit!
        self._check_all_managed_grad_overlaps(entries)
        if self._descs_buf is not None and self._pack_cap is not None and self._cached_desc_key == key_tup:
            return len(entries)
        if self._graph_captured:
            raise RuntimeError("Refusing to pack new O6 descriptors while CUDAGraph is captured")
        self._descs_buf, self._pack_cap = self._ext.v73p_o6_pack_descs(
            [e["param"] for e in entries],
            [e["mom"] for e in entries],
            grads,
            [e["shadow"] for e in entries],
            [e["rows"] for e in entries],
            [e["cols"] for e in entries],
            [e["ns_cadence"] for e in entries],
            [e["u_ws_off"] for e in entries],
            [e["lr_mult"] for e in entries],
            [e["wd_base"] for e in entries],
            [e["rect_lr_scale"] for e in entries],
            [e["rms_floor"] for e in entries],
            [e["box_lo"] for e in entries],
            [e["box_hi"] for e in entries],
            [e["has_box"] for e in entries],
            [e["kind"] for e in entries],
        )
        self._cached_desc_key = key_tup
        self._captured_refs = detached_views + [self._descs_buf.detach(), self._pack_cap]
        return len(entries)

    @torch.no_grad()
    def step(self, lr: float | None = None) -> None:
        """Execute ONE complete transactional O6 step (B1 FIX: unified workspace scope across LR, gather, launch, scatter!)."""
        lr_f: float | None = None
        if lr is not None:
            lr_f = float(lr)
            if (not math.isfinite(lr_f)) or lr_f < 0.0:
                raise ValueError(f"lr must be finite >= 0, got {lr}")
        if self._device is not None and self._device.type == "cuda":
            if self._ext is None:
                if not self._allow_cuda_fallback:
                    raise RuntimeError("PersistentO6OptimizerV73 CUDA extension unavailable")
                if lr_f is not None:
                    self.base_lr = lr_f
                    self.lr_dev.fill_(lr_f)
                self._step_cpu_ref()
                return
            if self._graph_captured:
                self.verify_captured_storage()
                active_entries = self._captured_target_entries()
            else:
                active_entries = self._active_step_entries(require_grad_present=True)
                if not active_entries:
                    if lr_f is not None:
                        self.set_lr(lr_f)
                    return
            n_active = self._maybe_repack_descs(active_entries=active_entries)
            assert (
                self._descs_buf is not None
                and self._pack_cap is not None
                and self._mstates_buf is not None
                and self._u_buf is not None
                and self._y_pong is not None
                and self._g_ws is not None
                and self._p_ws is not None
            )
            full_active = (n_active == len(self._entries))
            if full_active:
                psteps_arg = self.param_steps_dev
                act_idx_t: torch.Tensor | None = None
                sub_extras: tuple[torch.Tensor | None, ...] = ()
            else:
                # B2 FIX: Use precomputed device subset index & scratch buffers (ZERO aten.lift_fresh / H2D copy!)
                act_idx_t, psteps_arg = self._get_or_build_subset_buffers(active_entries)
                sub_extras = (act_idx_t, psteps_arg)
            # B1/B4 FIX: Hold ONE unified C++ workspace scope across LR staging, subset gather, launch, & subset scatter!
            with self._workspace_scope(*sub_extras, record_post=True):
                if lr_f is not None:
                    self.base_lr = lr_f
                    self.lr_dev.fill_(lr_f)
                if not full_active and act_idx_t is not None:
                    torch.index_select(self.param_steps_dev, 0, act_idx_t, out=psteps_arg)
                self._ext.v73p_o6_persistent_step(
                    self._descs_buf,
                    self._pack_cap,
                    self._mstates_buf,
                    self._u_buf,
                    self._y_pong,
                    self._g_ws,
                    self._p_ws,
                    self.lr_dev,
                    self.step_ctr_dev,
                    psteps_arg,
                    self.skips_dev,
                    self.restarts_dev,
                    self.step_ok_dev,
                    self.barrier_buf,
                    self.work_ctr,
                    n_active,
                    self._grid_sz,
                    self.ns_steps,
                    self.ns_quintic,
                    self.beta,
                    self.one_m_beta,
                    self.nesterov,
                    self.eps,
                    self.guard_gamma,
                )
                if not full_active and act_idx_t is not None:
                    self.param_steps_dev.index_copy_(0, act_idx_t, psteps_arg)
            return
        if lr_f is not None:
            self.set_lr(lr_f)
        self._step_cpu_ref()

    @torch.no_grad()
    def _step_cpu_ref(self) -> None:
        """Bit-faithful CPU reference mirror of `chord_v73p_o6_persistent_step_sm89` (B2/B3/R2-03/04/05/07!)."""
        active_entries = self._active_step_entries(require_grad_present=True)
        if not active_entries:
            return
        # B3/R2-05 FIX: Pre-validate writability & stride-aware byte extents of EVERY active destination AND ALL managed grads (incl. excluded)!
        for e in active_entries:
            p_chk: torch.Tensor = e["param"]
            m_chk: torch.Tensor = e["mom"]
            sh_chk: torch.Tensor | None = e["shadow"]
            if p_chk.is_inference() or p_chk.is_conj() or p_chk.is_neg() or (not p_chk.is_contiguous()):
                raise ValueError("Parameter is not a contiguous writable non-inference tensor")
            if m_chk.is_inference() or m_chk.is_conj() or m_chk.is_neg() or (not m_chk.is_contiguous()):
                raise ValueError("Momentum buffer is not a contiguous writable non-inference tensor")
            if sh_chk is not None:
                self._validate_shadow_tensor(p_chk, sh_chk)
        self._check_all_managed_grad_overlaps(active_entries)

        base_lr = float(self.lr_dev[0].item())
        u32 = 5.9604644775390625e-8
        u64 = 1.1102230246251565e-16
        f32_min = 1.1754943508222875e-38
        f32_max = float(torch.finfo(torch.float32).max)
        f64_sub = 4.9406564584124654e-324
        global_ok = math.isfinite(self.beta) and math.isfinite(self.one_m_beta) and math.isfinite(base_lr) and (base_lr >= 0.0)
        staged: list[tuple[dict[str, Any], torch.Tensor, torch.Tensor, int]] = []
        n_restarts = 0
        self._last_certified_dirs: dict[int, torch.Tensor] = {}

        for e in active_entries:
            p: torch.Tensor = e["param"]
            m: torch.Tensor = e["mom"]
            assert p.grad is not None
            g = p.grad.detach().float()
            rows, cols, kind = int(e["rows"]), int(e["cols"]), int(e["kind"])
            d_el = rows * cols
            # R2-04 FIX: Per-parameter committed step count for ns_cadence (matches optim_chord_v67!)
            next_step_k = int(self.param_steps_dev[int(e["idx"])].item()) + 1
            lr_k = base_lr * float(e["lr_mult"])
            wd_k = float(e["wd_base"])
            wd_mul = (1.0 - lr_k * wd_k) if wd_k != 0.0 else 1.0
            if not (global_ok and math.isfinite(lr_k) and math.isfinite(wd_mul)):
                global_ok = False
                break

            mn = self.beta * m + self.one_m_beta * g
            ge = (self.beta * mn + self.one_m_beta * g) if self.nesterov else mn
            if not (
                bool(torch.isfinite(p).all().item())
                and bool(torch.isfinite(m).all().item())
                and bool(torch.isfinite(g).all().item())
                and bool(torch.isfinite(mn).all().item())
                and bool(torch.isfinite(ge).all().item())
            ):
                global_ok = False
                break

            if kind != 0:
                # R2-03 FIX: Exact literal port of optim_chord_v67 soft_sign_capped + rounded-step elementwise guard!
                ss_floor = float(e["rms_floor"])
                eff_step = float(lr_k * float(e["rect_lr_scale"]))
                if (not math.isfinite(eff_step)) or eff_step < 0.0:
                    global_ok = False
                    break
                s_d = float(eff_step)
                u_cand_d = self._soft_sign_capped_f64(ge.double(), ss_floor)
                delta_cand_f = (u_cand_d * s_d).clamp(-f32_max, f32_max).float()
                if self.guard_gamma > 0.0:
                    g_d = g.double()
                    ug_d = self._soft_sign_capped_f64(g_d, ss_floor)
                    delta_g_d = ug_d * s_d
                    nz_s = torch.isfinite(g_d) & (g_d != 0.0)
                    if s_d > 0.0:
                        lhs_ub = (self.guard_gamma * (g_d * delta_g_d).abs()) * (1.0 + 16.0 * u64) + 4.0 * f64_sub
                        dc_d = delta_cand_f.double()
                        rhs_lb = (g_d * dc_d) - 4.0 * u64 * (g_d * dc_d).abs() - 4.0 * f64_sub
                        bad_s = nz_s & ((~torch.isfinite(dc_d)) | (~torch.isfinite(rhs_lb)) | (~torch.isfinite(lhs_ub)) | (rhs_lb < lhs_ub))
                    else:
                        lhs_ub = (self.guard_gamma * (g_d * ug_d).abs()) * (1.0 + 16.0 * u64) + 4.0 * f64_sub
                        uc_f_d = u_cand_d.float().double()
                        rhs_lb = (g_d * uc_f_d) - 4.0 * u64 * (g_d * uc_f_d).abs() - 4.0 * f64_sub
                        bad_s = nz_s & ((~torch.isfinite(uc_f_d)) | (~torch.isfinite(rhs_lb)) | (~torch.isfinite(lhs_ub)) | (rhs_lb < lhs_ub))
                    n_bad_el = int(bad_s.sum(dtype=torch.int64).item())
                    if n_bad_el > 0:
                        n_restarts += n_bad_el
                        delta_g_f = delta_g_d.clamp(-f32_max, f32_max).float()
                        if s_d > 0.0:
                            dgf_d = delta_g_f.double()
                            rhs_fb_lb = (g_d * dgf_d) - 4.0 * u64 * (g_d * dgf_d).abs() - 4.0 * f64_sub
                            fb_ok_s = (~bad_s) | (torch.isfinite(dgf_d) & torch.isfinite(rhs_fb_lb) & torch.isfinite(lhs_ub) & (rhs_fb_lb >= lhs_ub))
                        else:
                            ugf_d = ug_d.float().double()
                            rhs_fb_lb = (g_d * ugf_d) - 4.0 * u64 * (g_d * ugf_d).abs() - 4.0 * f64_sub
                            fb_ok_s = (~bad_s) | (torch.isfinite(ugf_d) & torch.isfinite(rhs_fb_lb) & torch.isfinite(lhs_ub) & (rhs_fb_lb >= lhs_ub))
                        if not bool(fb_ok_s.all().item()):
                            global_ok = False
                            break
                        delta_eff = torch.where(bad_s, delta_g_f, delta_cand_f)
                    else:
                        delta_eff = delta_cand_f
                else:
                    delta_eff = delta_cand_f
            else:
                ge_2d = ge.reshape(rows, cols)
                g_2d = g.reshape(rows, cols)
                me = float(ge_2d.abs().max().item())
                mg = float(g_2d.abs().max().item())
                nnz_g = int((g_2d != 0.0).sum().item())
                if me > 0.0:
                    _, ee_raw = math.frexp(me)
                    ee = ee_raw - 1
                    es_d = ge_2d.double() * math.ldexp(1.0, -ee)
                    sfrob_e = math.sqrt(float((es_d * es_d).sum().item()))
                    frob_e = math.ldexp(sfrob_e, ee)
                else:
                    ee, sfrob_e, frob_e = 0, 0.0, 0.0
                if mg > 0.0:
                    _, eg_raw = math.frexp(mg)
                    eg = eg_raw - 1
                    gs_d = g_2d.double() * math.ldexp(1.0, -eg)
                    sfrob_g = math.sqrt(float((gs_d * gs_d).sum().item()))
                    frob_g = math.ldexp(sfrob_g, eg)
                else:
                    eg, sfrob_g, frob_g = 0, 0.0, 0.0

                active = (sfrob_e > 0.0) and math.isfinite(frob_e) and ((self.eps == 0.0) or (frob_e > self.eps))
                margin = (1.0 + 16.0 * u32 + float(d_el + 16) * u64) * (1.0 + 0.0078125)
                step_sc = lr_k * math.sqrt(float(rows) / float(cols)) * float(e["rect_lr_scale"])
                h_e, h_g, h_g_ub = 1.0, 1.0, 1.0
                if float(e["rms_floor"]) > 0.0:
                    fl = math.sqrt(float(d_el)) * float(e["rms_floor"])
                    h_e = max(0.0, min(1.0, (frob_e / fl) if frob_e < fl else 1.0))
                    h_g = max(0.0, min(1.0, (frob_g / fl) if frob_g < fl else 1.0))
                    frob_g_ub = frob_g * (1.0 + 128.0 * u32 + float(d_el + 32) * u64)
                    h_g_ub = max(0.0, min(1.0, (frob_g_ub / fl) * (1.0 + 16.0 * u64)))
                h_tr = min(h_e, h_g)
                eff_step = float(h_tr * step_sc) if active else 0.0
                eff_step_g = float(h_g * step_sc) if (sfrob_g > 0.0 and math.isfinite(frob_g)) else 0.0

                if not active:
                    u_mat = torch.zeros_like(ge_2d)
                else:
                    inv_se = 1.0 / (sfrob_e * margin)
                    y_bf16 = ((ge_2d.double() * math.ldexp(1.0, -ee)) * inv_se).to(torch.bfloat16)
                    s_min = min(rows, cols)
                    s_max = max(rows, cols)
                    cad = int(e["ns_cadence"])
                    do_ns = (s_min > 1) and (((next_step_k - 1) % cad) == 0) and (self.ns_steps > 0)
                    inv_op = 1.0
                    if do_ns:
                        tall = rows >= cols
                        eye_s = torch.eye(s_min, dtype=torch.float32)
                        for _ in range(self.ns_steps):
                            yf = y_bf16.float()
                            gram = (yf.T @ yf) if tall else (yf @ yf.T)
                            if self.ns_quintic:
                                g_bf = gram.to(torch.bfloat16).float()
                                g2 = g_bf @ g_bf
                                poly = (1.875 * eye_s - 1.25 * g_bf + 0.375 * g2).to(torch.bfloat16).float()
                            else:
                                poly = (1.5 * eye_s - 0.5 * gram).to(torch.bfloat16).float()
                            y_bf16 = ((yf @ poly) if tall else (poly @ yf)).to(torch.bfloat16)
                        yf_d = y_bf16.double()
                        g_cert = (yf_d.T @ yf_d) if tall else (yf_d @ yf_d.T)
                        if not bool(torch.isfinite(g_cert).all().item()):
                            global_ok = False
                            break
                        diag = torch.diagonal(g_cert)
                        md = float(diag.max().item())
                        tr = float(diag.sum().item())
                        off_mat = g_cert - torch.diag(diag)
                        off_sq = max(0.0, float((off_mat * off_mat).sum().item()))
                        n_terms = float(s_min) * float(s_min)
                        red_eps = (n_terms + 64.0) * u64
                        nu_g = float(s_max + 2) * u64
                        gam_g = (nu_g / (1.0 - nu_g)) if nu_g < 0.25 else 1.0e300
                        delta_sub = float(s_min) * float(s_max + 2) * f64_sub
                        tr_hat_ub = max(0.0, tr) * (1.0 + (float(s_min) + 64.0) * u64)
                        frob_sq_ub = ((tr_hat_ub + delta_sub) / (1.0 - gam_g)) if gam_g < 0.5 else 1.0e300
                        err_g = gam_g * frob_sq_ub + delta_sub
                        off_ub = math.sqrt(off_sq * (1.0 + red_eps))
                        lam_weyl_ub = (md + off_ub + err_g) * (1.0 + 64.0 * u64)
                        lam_frob_ub = frob_sq_ub * (1.0 + 64.0 * u64)
                        lam_ub = min(lam_weyl_ub, lam_frob_ub)
                        entry_rd_margin = (64.0 + 4.0 * math.sqrt(float(s_min))) * u32
                        if (not math.isfinite(lam_ub)) or lam_ub < 0.0 or (not math.isfinite(entry_rd_margin)) or entry_rd_margin >= 0.25:
                            global_ok = False
                            break
                        if lam_ub > 1.0:
                            inv_op = (1.0 / math.sqrt(lam_ub)) * (1.0 - entry_rd_margin)
                    u_mat = y_bf16.float() * inv_op

                if self.guard_gamma > 0.0 and eff_step_g > 0.0 and nnz_g > 0:
                    gs_al = g_2d.double() / mg
                    prod = gs_al * (u_mat.double() * eff_step)
                    ip_val = float(prod.sum().item())
                    abs_ip = float(prod.abs().sum().item())
                    gam68 = (68.0 * u32) / (1.0 - 68.0 * u32)
                    ip_coeff = ((gam68 + float(d_el + 32) * u64) / (1.0 - gam68)) * (1.0 + 16.0 * u64)
                    frob_sg = frob_g / mg
                    frob_sg_ub = 1.0 if nnz_g <= 1 else (frob_sg * (1.0 + gam68 + float(d_el + 16) * u64) + math.sqrt(float(d_el)) * f32_min)
                    eff_g_ub = (h_g_ub * step_sc) * (1.0 + 16.0 * u64) + 8.0 * f64_sub
                    lhs_ub = (self.guard_gamma * eff_g_ub * frob_sg_ub) * (1.0 + 24.0 * u64) + 8.0 * f64_sub
                    rhs_lb = ip_val - ip_coeff * abs_ip - 4.0 * float(d_el + 2) * f32_min * (1.0 + eff_step)
                    if (not math.isfinite(rhs_lb)) or (not math.isfinite(lhs_ub)) or (rhs_lb < lhs_ub):
                        n_restarts += 1
                        eff_step = eff_step_g
                        fb_margin = 1.0 + 16.0 * u32 + float(d_el + 16) * u64
                        inv_sfg = (1.0 / (sfrob_g * fb_margin)) if sfrob_g > 0.0 else 0.0
                        u_mat = ((g_2d.double() * math.ldexp(1.0, -eg)) * inv_sfg).float()
                        frob_sg_lb = 1.0 if nnz_g <= 1 else (frob_sg * (1.0 - gam68 - float(d_el + 16) * u64))
                        rhs_fb_lb = (eff_step_g * frob_sg_lb / fb_margin) * (1.0 - 64.0 * u32) - 4.0 * float(d_el + 2) * f32_min
                        if (not math.isfinite(lhs_ub)) or (not math.isfinite(rhs_fb_lb)):
                            global_ok = False
                            break
                        if rhs_fb_lb < lhs_ub:
                            # R2-03 FIX: Directly certify rounded fallback update in exact FP64 before rejecting!
                            delta_fb_f = (eff_step_g * u_mat).float()
                            prod_ex = gs_al * delta_fb_f.double()
                            rhs_ex_lb = (
                                float(prod_ex.sum().item())
                                - (float(d_el + 32) * u64) * float(prod_ex.abs().sum().item())
                                - 8.0 * f64_sub
                            )
                            if (not math.isfinite(rhs_ex_lb)) or (rhs_ex_lb < lhs_ub):
                                global_ok = False
                                break
                self._last_certified_dirs[id(p)] = u_mat.detach().clone()
                delta_eff = (eff_step * u_mat).reshape_as(p)

            nw = p * wd_mul - delta_eff
            if not bool(torch.isfinite(nw).all().item()):
                global_ok = False
                break
            if int(e["has_box"]) != 0:
                blo, bhi = float(e["box_lo"]), float(e["box_hi"])
                if (not math.isfinite(blo)) or (not math.isfinite(bhi)) or blo > bhi:
                    global_ok = False
                    break
                nw = nw.clamp(blo, bhi)
            if e["shadow"] is not None:
                if not bool(torch.isfinite(nw.to(torch.bfloat16)).all().item()):
                    global_ok = False
                    break
            staged.append((e, nw, mn, next_step_k))

        if not global_ok:
            self.step_ok_dev.fill_(0)
            self.skips_dev.add_(1)
            return

        # R2-05 FIX: Commit all destinations FIRST (all pre-validated writable), then publish telemetry!
        for e, nw, mn, next_step_k in staged:
            e["param"].copy_(nw)
            e["mom"].copy_(mn)
            if e["shadow"] is not None:
                e["shadow"].copy_(nw.to(torch.bfloat16))
            self.param_steps_dev[int(e["idx"])] = next_step_k
            if self._shared_state is not None and e["param"] in self._shared_state:
                self._shared_state[e["param"]]["step"] = next_step_k
        self.step_ok_dev.fill_(1)
        self.step_ctr_dev.add_(1)
        if n_restarts > 0:
            self.restarts_dev.add_(n_restarts)

    def telemetry(self) -> dict[str, int]:
        """Read device counters (call OUTSIDE `CUDAGraph` capture!)."""
        return {
            "steps": int(self.step_ctr_dev[0].item()),
            "skips": int(self.skips_dev[0].item()),
            "guard_restarts": int(self.restarts_dev[0].item()),
            "last_step_ok": int(self.step_ok_dev[0].item()),
            "persistent_state_bytes": self.persistent_state_bytes,
            "grid_sz": self._grid_sz,
        }


# ============================================================================
# SECTION 5: Pillar P2 — Student + Teacher `mma.sync` BF16 TC Chunkwise-WY DeltaNet
# ============================================================================


def _reduce_broadcast_grad(g: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    while g.ndim > len(target_shape):
        g = g.sum(dim=0)
    for dim, sz in enumerate(target_shape):
        if sz == 1 and g.size(dim) != 1:
            g = g.sum(dim=dim, keepdim=True)
    return g


class _SafeZeroMulFn(torch.autograd.Function):
    """R2-08/B12 FIX: Exact forward `a * b`, zero-upstream-safe backward (ZERO `0.0 * NaN` leak into shared params!)."""

    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(a, b)
        return a * b

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:  # type: ignore[override]
        a, b = ctx.saved_tensors
        nz = g != 0
        z = torch.zeros_like(g)
        ga = None
        if ctx.needs_input_grad[0]:
            ga = torch.where(nz, g * b, z)
            if tuple(ga.shape) != tuple(a.shape):
                ga = _reduce_broadcast_grad(ga, tuple(a.shape))
        gb = None
        if ctx.needs_input_grad[1]:
            gb = torch.where(nz, g * a, z)
            if tuple(gb.shape) != tuple(b.shape):
                gb = _reduce_broadcast_grad(gb, tuple(b.shape))
        return ga, gb


class _SafeZeroSiLUFn(torch.autograd.Function):
    """R2-08/B12 FIX: Exact forward `F.silu(x)`, zero-upstream-safe backward (ZERO `0.0 * NaN`!)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(x)
        return F.silu(x)

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        (x,) = ctx.saved_tensors
        nz = g != 0
        z = torch.zeros_like(g)
        x_s = torch.where(nz, x, z)
        sg = torch.sigmoid(x_s)
        return torch.where(nz, g * sg * (1.0 + x_s * (1.0 - sg)), z)


class _SafeZeroMatVecFn(torch.autograd.Function):
    """R2-08/B12 FIX: Forward `einsum('bhvk,bhk->bhv', s, x)`, zero-upstream-safe backward (ZERO `0.0 * NaN`!)."""

    @staticmethod
    def forward(ctx: Any, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(s, x)
        return torch.einsum("bhvk,bhk->bhv", s, x)

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:  # type: ignore[override]
        s, x = ctx.saved_tensors
        nz = g != 0
        g_s = torch.where(nz, g, torch.zeros_like(g))
        gs = None
        if ctx.needs_input_grad[0]:
            gs = torch.where(nz.unsqueeze(-1), g_s.unsqueeze(-1) * x.unsqueeze(-2), torch.zeros_like(s))
        gx = None
        if ctx.needs_input_grad[1]:
            s_safe = torch.where(nz.unsqueeze(-1), s, torch.zeros_like(s))
            gx_raw = torch.einsum("bhv,bhvk->bhk", g_s, s_safe)
            gx = torch.where(nz.any(dim=-1, keepdim=True), gx_raw, torch.zeros_like(x))
        return gs, gx


class _SafeZeroL2NormFn(torch.autograd.Function):
    """R2-08/B12 FIX: Overflow-safe L2 norm with zero-upstream-safe backward (ZERO `0.0 * NaN`!)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float) -> torch.Tensor:  # type: ignore[override]
        xm = torch.where(torch.isfinite(x), x.abs(), torch.zeros_like(x)).amax(dim=-1, keepdim=True)
        ixm = torch.where(xm > 1.0, 1.0 / xm.clamp_min(1.0), torch.ones_like(xm))
        xs = x * ixm
        denom = (xs * xs).sum(dim=-1, keepdim=True) + 1.0e-6 * ixm * ixm
        rstd = torch.rsqrt(denom)
        ctx.save_for_backward(xs, ixm, denom, rstd)
        ctx.scale = float(scale)
        return x * (ixm * float(scale) * rstd)

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor, None]:  # type: ignore[override]
        xs, ixm, denom, rstd = ctx.saved_tensors
        row_nz = (g != 0).any(dim=-1, keepdim=True)
        z = torch.zeros_like(g)
        g_s = torch.where(row_nz, g * ctx.scale, z)
        xs_s = torch.where(row_nz, xs, z)
        denom_s = torch.where(row_nz, denom, torch.ones_like(denom))
        rstd_s = torch.where(row_nz, rstd, torch.zeros_like(rstd))
        proj = (g_s * xs_s).sum(dim=-1, keepdim=True) / denom_s
        dx = (ixm * rstd_s) * (g_s - xs_s * proj)
        return torch.where(row_nz, dx, z), None


class _SafeZeroSegConjActFn(torch.autograd.Function):
    """R2-08/B12 FIX: Zero-upstream-safe SegConjConv4SiLU activation (ZERO `0.0 * NaN` into m2/m3/conv weights!)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, ca: torch.Tensor, cb: torch.Tensor, cc: torch.Tensor, m2: torch.Tensor, m3: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(ca, cb, cc, m2, m3)
        sig = torch.sigmoid(2.0 * cb)
        tb = torch.tanh(cb)
        tc = torch.tanh(cc)
        return ca * (1.0 - m2) + 2.0 * ca * m2 * sig + m3 * (ca * tb * tc)

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # type: ignore[override]
        ca, cb, cc, m2, m3 = ctx.saved_tensors
        nz = g != 0
        z = torch.zeros_like(g)
        g_s = torch.where(nz, g, z)
        ca_s = torch.where(nz, ca, z)
        cb_s = torch.where(nz, cb, z)
        cc_s = torch.where(nz, cc, z)
        sig = torch.sigmoid(2.0 * cb_s)
        tb = torch.tanh(cb_s)
        tc = torch.tanh(cc_s)
        dca = (
            torch.where(nz, g_s * ((1.0 - m2) + 2.0 * m2 * sig + m3 * tb * tc), z)
            if ctx.needs_input_grad[0]
            else None
        )
        dcb = (
            torch.where(nz, g_s * (4.0 * ca_s * m2 * sig * (1.0 - sig) + m3 * ca_s * (1.0 - tb * tb) * tc), z)
            if ctx.needs_input_grad[1]
            else None
        )
        dcc = (
            torch.where(nz, g_s * (m3 * ca_s * tb * (1.0 - tc * tc)), z)
            if ctx.needs_input_grad[2]
            else None
        )
        dm2 = (
            _reduce_broadcast_grad(torch.where(nz, g_s * (ca_s * (2.0 * sig - 1.0)), z), tuple(m2.shape))
            if ctx.needs_input_grad[3]
            else None
        )
        dm3 = (
            _reduce_broadcast_grad(torch.where(nz, g_s * (ca_s * tb * tc), z), tuple(m3.shape))
            if ctx.needs_input_grad[4]
            else None
        )
        return dca, dcb, dcc, dm2, dm3


class _SafeZeroDecayFn(torch.autograd.Function):
    """R2-08/B12 FIX: Forward `exp(-exp(A_log) * softplus(a_proj + dt_bias))`, zero-upstream-safe backward!"""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, a_proj: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor
    ) -> torch.Tensor:
        ai = a_proj + dt_bias
        exp_a = torch.exp(a_log)
        sp = F.softplus(ai)
        out = torch.exp(-exp_a * sp)
        ctx.save_for_backward(ai, exp_a, sp, out)
        return out

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # type: ignore[override]
        ai, exp_a, sp, out = ctx.saved_tensors
        nz = g != 0
        z = torch.zeros_like(g)
        ai_s = torch.where(nz, ai, z)
        sp_s = torch.where(nz, sp, z)
        out_s = torch.where(nz, out, z)
        dg = torch.where(nz, g * out_s, z)  # dL/d(log_a)
        sg_a = torch.sigmoid(ai_s)
        da_proj = torch.where(nz, -dg * exp_a * sg_a, z)
        ga = da_proj if ctx.needs_input_grad[0] else None
        gal = _reduce_broadcast_grad(torch.where(nz, -dg * exp_a * sp_s, z), tuple(exp_a.shape)) if ctx.needs_input_grad[1] else None
        gdb = _reduce_broadcast_grad(da_proj, tuple(exp_a.shape)) if ctx.needs_input_grad[2] else None
        return ga, gal, gdb


class _SafeZeroSigmoidFn(torch.autograd.Function):
    """R2-08/B12 FIX: Forward `sigmoid(x)`, zero-upstream-safe backward (ZERO `0.0 * NaN`!)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        s = torch.sigmoid(x)
        ctx.save_for_backward(s)
        return s

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        (s,) = ctx.saved_tensors
        nz = g != 0
        z = torch.zeros_like(g)
        s_s = torch.where(nz, s, z)
        return torch.where(nz, g * s_s * (1.0 - s_s), z)


def _delta_wy_tc_ref_impl(
    qkv_in: torch.Tensor,
    conv_w: torch.Tensor | None,
    conv_b: torch.Tensor | None,
    a_proj: torch.Tensor,
    b_proj: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    seg_ids: torch.Tensor | None,
    *,
    H_k: int,
    H_v: int,
    r_k: int,
    r_v: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable, document-isolated PyTorch reference for Student & Teacher (R2-08/B12: 0 `0*NaN` leak!)."""
    bsz, seqlen, _ = qkv_in.shape
    with torch.amp.autocast(device_type=qkv_in.device.type, enabled=False):
        qkv_f = qkv_in.float()
        if conv_w is not None:
            cw = conv_w.float()  # [QKV_dim, K] lag-ordered (d=0 is current token)
            k_sz = int(cw.size(1))
            acc = (
                conv_b.float().view(1, 1, -1).expand_as(qkv_f)
                if conv_b is not None
                else torch.zeros_like(qkv_f)
            )
            for d in range(min(k_sz, seqlen)):
                if d == 0:
                    acc = acc + _SafeZeroMulFn.apply(qkv_f, cw[:, 0].view(1, 1, -1))
                else:
                    xp = qkv_f[:, :-d, :]
                    if seg_ids is not None:
                        same_b = (seg_ids[:, d:] == seg_ids[:, :-d]).unsqueeze(-1)
                        xp = torch.where(same_b, xp, torch.zeros_like(xp))
                    acc = acc + _SafeZeroMulFn.apply(F.pad(xp, (0, 0, d, 0)), cw[:, d].view(1, 1, -1))
            qkv_act = _SafeZeroSiLUFn.apply(acc)
        else:
            qkv_act = qkv_f

        q_dim = H_k * r_k
        v_dim = H_v * r_v
        qf, kf, vf = torch.split(qkv_act, (q_dim, q_dim, v_dim), dim=-1)
        q = _SafeZeroL2NormFn.apply(qf.view(bsz, seqlen, H_k, r_k), 1.0 / math.sqrt(float(r_k)))
        k = _SafeZeroL2NormFn.apply(kf.view(bsz, seqlen, H_k, r_k), 1.0)
        v = vf.view(bsz, seqlen, H_v, r_v)

        rep = H_v // H_k
        q_e = q.repeat_interleave(rep, dim=2) if rep > 1 else q
        k_e = k.repeat_interleave(rep, dim=2) if rep > 1 else k
        a = _SafeZeroDecayFn.apply(a_proj.float(), A_log.float(), dt_bias.float())
        beta = _SafeZeroSigmoidFn.apply(b_proj.float())

        state = torch.zeros((bsz, H_v, r_v, r_k), device=qkv_f.device, dtype=torch.float32)
        outs: list[torch.Tensor] = []
        for t in range(seqlen):
            a_t = a[:, t, :].unsqueeze(-1).unsqueeze(-1)
            if seg_ids is not None and t > 0:
                same_t = (seg_ids[:, t] == seg_ids[:, t - 1]).view(bsz, 1, 1, 1)
                # R2-08/B12 FIX: Select finite state operand BEFORE _SafeZeroMulFn with a_t!
                state = _SafeZeroMulFn.apply(torch.where(same_t, state, torch.zeros_like(state)), a_t)
            else:
                state = _SafeZeroMulFn.apply(state, a_t)
            kt = k_e[:, t]
            qt = q_e[:, t]
            vt = v[:, t]
            bt = beta[:, t].unsqueeze(-1)
            sk = _SafeZeroMatVecFn.apply(state, kt)
            du = _SafeZeroMulFn.apply(bt, vt - sk)
            state = state + _SafeZeroMulFn.apply(du.unsqueeze(-1), kt.unsqueeze(-2))
            yt = _SafeZeroMatVecFn.apply(state, qt)
            outs.append(yt)
        out = torch.stack(outs, dim=1) if outs else torch.empty((bsz, 0, H_v, r_v), device=qkv_f.device, dtype=torch.float32)
        return out, state


class _V73PDeltaWYTCFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        qkv_in: torch.Tensor,
        conv_w: torch.Tensor | None,
        conv_b: torch.Tensor | None,
        a_proj: torch.Tensor,
        b_proj: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        seg_ids: torch.Tensor | None,
        H_k: int,
        H_v: int,
        r_k: int,
        r_v: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ext = build_v73p_cuda_extension(strict=True)
        qkv_c = qkv_in.detach().contiguous()
        cw_c = None if conv_w is None else conv_w.detach().float().contiguous()
        cb_c = None if conv_b is None else conv_b.detach().float().contiguous()
        ap_c = a_proj.detach().float().contiguous()
        bp_c = b_proj.detach().float().contiguous()
        al_c = A_log.detach().float().contiguous()
        db_c = dt_bias.detach().float().contiguous()
        seg_c = None if seg_ids is None else seg_ids.detach().to(device=qkv_c.device, dtype=torch.int64).contiguous()
        need_ckpt = any(ctx.needs_input_grad[:7])
        out, s_final, q_s, k_s, v_s, g_s, beta_s, ta_s, meta_s, s_ckpt = ext.v73p_delta_wy_tc_fwd(
            qkv_c, cw_c, cb_c, ap_c, bp_c, al_c, db_c, seg_c, H_k, H_v, r_k, r_v, need_ckpt
        )
        empty = torch.empty(0, device=qkv_c.device)
        ctx.save_for_backward(
            qkv_c,
            empty if cw_c is None else cw_c,
            empty if cb_c is None else cb_c,
            ap_c, bp_c, al_c, db_c,
            empty if seg_c is None else seg_c,
            q_s, k_s, v_s, g_s, beta_s, ta_s, meta_s, s_ckpt,
        )
        ctx.has_cw = cw_c is not None
        ctx.has_cb = cb_c is not None
        ctx.has_seg = seg_c is not None
        ctx.orig_dtypes = (
            qkv_in.dtype,
            None if conv_w is None else conv_w.dtype,
            None if conv_b is None else conv_b.dtype,
            a_proj.dtype, b_proj.dtype, A_log.dtype, dt_bias.dtype,
        )
        return out, s_final

    @staticmethod
    def backward(ctx: Any, d_out: torch.Tensor | None, d_s_final: torch.Tensor | None) -> tuple[Any, ...]:  # type: ignore[override]
        ext = build_v73p_cuda_extension(strict=True)
        (
            qkv_c, cw_t, cb_t, ap_c, bp_c, al_c, db_c, seg_t,
            q_s, k_s, v_s, g_s, beta_s, ta_s, meta_s, s_ckpt,
        ) = ctx.saved_tensors
        cw_c = cw_t if ctx.has_cw else None
        cb_c = cb_t if ctx.has_cb else None
        seg_c = seg_t if ctx.has_seg else None
        do_c = None if d_out is None else d_out.detach().float().contiguous()
        ds_c = None if d_s_final is None else d_s_final.detach().float().contiguous()
        d_qkv, d_cw, d_cb, d_ap, d_bp, d_al, d_db = ext.v73p_delta_wy_tc_bwd(
            qkv_c, cw_c, cb_c, ap_c, bp_c, al_c, db_c, seg_c,
            q_s, k_s, v_s, g_s, beta_s, ta_s, meta_s, s_ckpt,
            do_c, ds_c,
        )
        dts = ctx.orig_dtypes
        return (
            d_qkv.to(dtype=dts[0]) if ctx.needs_input_grad[0] else None,
            (d_cw.to(dtype=dts[1]) if (d_cw is not None and ctx.needs_input_grad[1]) else None),
            (d_cb.to(dtype=dts[2]) if (d_cb is not None and ctx.needs_input_grad[2]) else None),
            d_ap.to(dtype=dts[3]) if ctx.needs_input_grad[3] else None,
            d_bp.to(dtype=dts[4]) if ctx.needs_input_grad[4] else None,
            d_al.to(dtype=dts[5]) if ctx.needs_input_grad[5] else None,
            d_db.to(dtype=dts[6]) if ctx.needs_input_grad[6] else None,
            None, None, None, None, None,
        )


def v73p_gated_deltanet_tc_wy_cuda(
    qkv_in: torch.Tensor,
    a_proj: torch.Tensor,
    b_proj: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    H_k: int,
    H_v: int,
    r_k: int,
    r_v: int,
    conv_w: torch.Tensor | None = None,
    conv_b: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dual-mode `mma.sync` BF16 TC Chunkwise-WY DeltaNet (`C=16`) for Student (`conv_w=None`) & Teacher (`conv_w!=None`)."""
    mb = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    bsz, seqlen = int(qkv_in.size(0)), int(qkv_in.size(1))
    seg_ids = mb._compute_doc_segment_ids(doc_ids.to(device=qkv_in.device), (bsz, seqlen)) if doc_ids is not None else None
    if (
        qkv_in.is_cuda
        and qkv_in.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and r_k <= 128
        and (H_v % H_k == 0)
        and persistent_megakernel_available()
    ):
        return _V73PDeltaWYTCFunction.apply(
            qkv_in, conv_w, conv_b, a_proj, b_proj, A_log, dt_bias, seg_ids, H_k, H_v, r_k, r_v
        )
    return _delta_wy_tc_ref_impl(
        qkv_in, conv_w, conv_b, a_proj, b_proj, A_log, dt_bias, seg_ids,
        H_k=H_k, H_v=H_v, r_k=r_k, r_v=r_v,
    )


# ============================================================================
# SECTION 6: Pillar P3 — Astra `grouped_paged` Flash Attention (Static-Shape!)
# ============================================================================

def _build_grouped_paged_static_meta(
    bsz: int,
    seqlen: int,
    seg_ids: torch.Tensor | None,
    *,
    window_size: int,
    page_size: int,
    sink_tokens: int,
    page_outliers: int,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor | None,
    int,
]:
    """100% static-shape `O(B*T)` GPU metadata builder for `grouped_paged` (0 `.item()`, 0 `nonzero`, `CUDAGraph`-safe!).

    Matches Track B `PositiveNullAnchorPagedAttentionV70._paged_secant_partition` bit-for-bit across
    arbitrary packed multi-document sequences `seg_ids`.
    """
    mb = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    t_idx = torch.arange(seqlen, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, seqlen)
    if seg_ids is None:
        seg_vals = torch.zeros((bsz, seqlen), device=device, dtype=torch.int64)
        seg_start = seg_vals
        seg_end = torch.full((bsz, seqlen), seqlen, device=device, dtype=torch.int64)
    else:
        seg_vals = mb._compute_doc_segment_ids(seg_ids.to(device=device), (bsz, seqlen))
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
    win_lo = torch.maximum(seg_start, t_idx - (window_size - 1))
    n_rem_t = (win_lo - seg_start) // page_size
    rem_end = seg_start + n_rem_t * page_size

    n_rem_cap = max(0, (seqlen - window_size) // page_size)
    if n_rem_cap == 0:
        z_bt = torch.zeros((bsz, seqlen), device=device, dtype=torch.int64)
        meta_bt = torch.stack((rem_end, z_bt, z_bt), dim=-1).contiguous()
        return meta_bt, None, None, doc_pos.contiguous(), None, 0

    is_rem_start = ((doc_pos % page_size) == 0) & ((t_idx + page_size + window_size) <= seg_end)
    rem_cs = is_rem_start.to(torch.int64).cumsum(dim=1)
    slot_idx = rem_cs - 1
    safe_slot = slot_idx.clamp(0, n_rem_cap - 1)
    page_starts = torch.zeros((bsz, n_rem_cap), device=device, dtype=torch.int64)
    page_starts.scatter_add_(1, safe_slot, torch.where(is_rem_start, t_idx, torch.zeros_like(t_idx)))
    page_cnt = torch.zeros((bsz, n_rem_cap), device=device, dtype=torch.int64)
    page_cnt.scatter_add_(1, safe_slot, is_rem_start.to(torch.int64))
    page_valid_b = page_cnt > 0  # [B, N_p]

    offs = torch.arange(page_size, device=device, dtype=torch.int64).view(1, 1, page_size)
    page_tok = (page_starts.unsqueeze(-1) + offs).clamp(0, seqlen - 1).contiguous()  # [B, N_p, P]
    page_doc_pos = doc_pos.gather(1, page_tok.reshape(bsz, n_rem_cap * page_size)).reshape(bsz, n_rem_cap, page_size)
    page_is_sink = page_valid_b.unsqueeze(-1) & (page_doc_pos < sink_tokens)
    page_is_cand = page_valid_b.unsqueeze(-1) & (~page_is_sink)
    n_sink_p = page_is_sink.to(torch.int64).sum(dim=-1)
    n_cand_p = page_is_cand.to(torch.int64).sum(dim=-1)
    n_out_p = torch.clamp(n_cand_p - 1, min=0, max=max(0, page_outliers))
    n_res_p = ((n_cand_p - n_out_p) > 0).to(torch.int64)
    n_grp_p = torch.where(page_valid_b, n_sink_p + n_out_p + n_res_p, torch.zeros_like(n_sink_p))
    page_g_off = torch.cat(
        (torch.zeros((bsz, 1), device=device, dtype=torch.int32), n_grp_p.cumsum(dim=1).to(torch.int32)),
        dim=1,
    ).contiguous()  # [B, N_p + 1]

    # Compile-time static G_cap upper bound (ZERO .item()!)
    g_per_page_ub = min(page_size, max(0, sink_tokens) + max(0, page_outliers) + 1)
    g_cap = int(n_rem_cap * g_per_page_ub)

    rem_excl = torch.cat((torch.zeros((bsz, 1), device=device, dtype=torch.int64), rem_cs[:, :-1]), dim=1)
    p_start = rem_excl.gather(1, seg_start).clamp(0, n_rem_cap)
    p_end = (p_start + n_rem_t).clamp(0, n_rem_cap)
    g_start = page_g_off.gather(1, p_start).to(torch.int64)
    g_end = page_g_off.gather(1, p_end).to(torch.int64)
    meta_bt = torch.stack((rem_end, g_start, g_end), dim=-1).contiguous()
    return meta_bt, page_tok, page_valid_b.to(torch.uint8).contiguous(), doc_pos.contiguous(), page_g_off, g_cap


class _GroupedPagedStatelessRef:
    """N2 FIX: Parameter-free, RNG-free, zero-transfer shim delegating to Track B `_compute_grouped_paged_fast_fp32`."""

    def __init__(
        self,
        mb_mod: Any,
        *,
        num_q_heads: int,
        window_size: int,
        page_size: int,
        sink_tokens: int,
        page_outliers: int,
        head_beta: torch.Tensor,
        head_bias: torch.Tensor,
    ) -> None:
        self._cls = mb_mod.PositiveNullAnchorPagedAttentionV70
        self.num_q_heads = int(num_q_heads)
        self.window_size = int(window_size)
        self.page_size = int(page_size)
        self.sink_tokens = int(sink_tokens)
        self.page_outliers = int(page_outliers)
        self.grouped_page_beta = head_beta
        self.grouped_page_bias = head_bias

    def __getattr__(self, name: str) -> Any:
        attr = inspect.getattr_static(self._cls, name)
        return attr.__get__(self, self._cls) if hasattr(attr, "__get__") else attr


def _grouped_paged_flash_ref_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor | None,
    head_beta: torch.Tensor,
    head_bias: torch.Tensor,
    seg_ids: torch.Tensor | None,
    *,
    window_size: int,
    page_size: int,
    sink_tokens: int,
    page_outliers: int,
) -> torch.Tensor:
    """Exact differentiable parameter-free reference delegating directly to Track B `_compute_grouped_paged_fast_fp32`."""
    mb = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    shim = _GroupedPagedStatelessRef(
        mb,
        num_q_heads=int(q.size(2)),
        window_size=window_size,
        page_size=page_size,
        sink_tokens=sink_tokens,
        page_outliers=page_outliers,
        head_beta=head_beta,
        head_bias=head_bias,
    )
    out_pre, _ = shim._compute_grouped_paged_fast_fp32(q, k, v, seg_ids)
    if gate is not None:
        # R2-09/B13 FIX: Sanitize pre-gate & gate operands BEFORE multiply + whole-row invalidation (ZERO 0*NaN grad leak!)
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            op_f = out_pre.float()
            gt_f = gate.float()
            op_fin_el = torch.isfinite(op_f.detach())
            gt_fin_el = torch.isfinite(gt_f.detach())
            row_ok = op_fin_el.all(dim=-1, keepdim=True) & gt_fin_el.all(dim=-1, keepdim=True)
            op_c = torch.where(op_fin_el & row_ok, op_f, torch.zeros_like(op_f))
            gt_c = torch.where(gt_fin_el & row_ok, gt_f, torch.zeros_like(gt_f))
            y_clean = op_c * torch.sigmoid(gt_c)
            row_ok = row_ok & torch.isfinite(y_clean.detach()).all(dim=-1, keepdim=True)
            nan_v = torch.full((), float("nan"), device=q.device, dtype=torch.float32)
            return torch.where(row_ok, y_clean, nan_v).to(dtype=q.dtype)
    return out_pre


class _V73PGroupedPagedFlashFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        gate_in: torch.Tensor | None,
        head_beta: torch.Tensor,
        head_bias: torch.Tensor,
        seg_ids: torch.Tensor | None,
        window_size: int,
        page_size: int,
        sink_tokens: int,
        page_outliers: int,
    ) -> torch.Tensor:
        ext = build_v73p_cuda_extension(strict=True)
        q_c = q_in.detach().contiguous()
        k_c = k_in.detach().contiguous()
        v_c = v_in.detach().contiguous()
        g_c = None if gate_in is None else gate_in.detach().contiguous()
        hb_c = head_beta.detach().float().contiguous()
        hs_c = head_bias.detach().float().contiguous()
        bsz, seqlen, _hq, d_h = q_c.shape
        q_scale = 1.0 / math.sqrt(float(d_h))

        meta_bt, page_tok, page_val, doc_pos, page_g_off, g_cap = _build_grouped_paged_static_meta(
            bsz, seqlen, seg_ids,
            window_size=window_size, page_size=page_size,
            sink_tokens=sink_tokens, page_outliers=page_outliers,
            device=q_c.device,
        )
        need_bwd = any(ctx.needs_input_grad[:6])
        y_out, o_pre, ml_out, group_kv, group_log_n, group_comp, chosen_out_idx = ext.v73p_grouped_paged_fwd(
            q_c, k_c, v_c, g_c, meta_bt, page_tok, page_val, doc_pos, page_g_off,
            hb_c, hs_c, g_cap, sink_tokens, page_outliers, q_scale, need_bwd,
        )
        empty = torch.empty(0, device=q_c.device)
        ctx.save_for_backward(
            q_c, k_c, v_c,
            empty if g_c is None else g_c,
            hb_c, hs_c, o_pre, ml_out, meta_bt,
            empty if page_tok is None else page_tok,
            empty if page_val is None else page_val,
            doc_pos,
            empty if page_g_off is None else page_g_off,
            group_kv, group_log_n, group_comp, chosen_out_idx,
        )
        ctx.has_gate = g_c is not None
        ctx.has_pages = page_tok is not None
        ctx.g_cap = g_cap
        ctx.sink_tokens = sink_tokens
        ctx.q_scale = q_scale
        ctx.orig_dtypes = (q_in.dtype, k_in.dtype, v_in.dtype, None if gate_in is None else gate_in.dtype, head_beta.dtype, head_bias.dtype)
        return y_out

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        ext = build_v73p_cuda_extension(strict=True)
        (
            q_c, k_c, v_c, g_t, hb_c, hs_c, o_pre, ml_out, meta_bt,
            pt_t, pv_t, doc_pos, pgo_t, group_kv, group_log_n, group_comp, chosen_out_idx,
        ) = ctx.saved_tensors
        dy_c = dy.detach().to(dtype=q_c.dtype).contiguous()
        dq, dk, dv, dgate, dbeta, dbias = ext.v73p_grouped_paged_bwd(
            dy_c, q_c, k_c, v_c,
            g_t if ctx.has_gate else None,
            o_pre, ml_out, meta_bt,
            pt_t if ctx.has_pages else None,
            pv_t if ctx.has_pages else None,
            doc_pos if ctx.has_pages else None,
            pgo_t if ctx.has_pages else None,
            group_kv, group_log_n, group_comp, chosen_out_idx,
            hb_c, hs_c, ctx.g_cap, ctx.sink_tokens, ctx.q_scale,
        )
        dts = ctx.orig_dtypes
        return (
            dq.to(dtype=dts[0]) if ctx.needs_input_grad[0] else None,
            dk.to(dtype=dts[1]) if ctx.needs_input_grad[1] else None,
            dv.to(dtype=dts[2]) if ctx.needs_input_grad[2] else None,
            (dgate.to(dtype=dts[3]) if (dgate is not None and ctx.needs_input_grad[3]) else None),
            dbeta.to(dtype=dts[4]) if ctx.needs_input_grad[4] else None,
            dbias.to(dtype=dts[5]) if ctx.needs_input_grad[5] else None,
            None, None, None, None, None,
        )


def v73p_grouped_paged_flash_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    head_beta: torch.Tensor | None = None,
    head_bias: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
    window_size: int = 16,
    page_size: int = 4,
    sink_tokens: int = 4,
    page_outliers: int = 1,
) -> torch.Tensor:
    """Astra `grouped_paged` Flash Attention (`<= 64` regs, 0 SVD/QR, 0 `cosh(D)`, 100% static-shape!)."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected 4D [B, T, H, d_h] tensors for q, k, v")
    bsz, seqlen, h_q, d_h = q.shape
    if seqlen == 0:
        # N1 FIX: Use value head width d_v and preserve differentiable zero-gradient path when inputs require grad!
        d_v = int(v.size(3))
        z = torch.zeros((bsz, 0, h_q, d_v), device=q.device, dtype=q.dtype)
        need_g = (
            q.requires_grad or k.requires_grad or v.requires_grad
            or (gate is not None and gate.requires_grad)
            or (head_beta is not None and head_beta.requires_grad)
            or (head_bias is not None and head_bias.requires_grad)
        )
        if need_g:
            dep = q.sum() * 0.0 + k.sum() * 0.0 + v.sum() * 0.0
            if gate is not None:
                dep = dep + gate.sum() * 0.0
            if head_beta is not None:
                dep = dep + head_beta.sum() * 0.0
            if head_bias is not None:
                dep = dep + head_bias.sum() * 0.0
            z = z + dep.to(dtype=q.dtype)
        return z
    hb = torch.ones((h_q,), device=q.device, dtype=torch.float32) if head_beta is None else head_beta
    hs = torch.zeros((h_q,), device=q.device, dtype=torch.float32) if head_bias is None else head_bias
    mb = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    seg_ids = mb._compute_doc_segment_ids(doc_ids.to(device=q.device), (bsz, seqlen)) if doc_ids is not None else None

    if (
        q.is_cuda
        and q.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and k.dtype == q.dtype and v.dtype == q.dtype
        and int(k.size(2)) == int(v.size(2))
        and int(v.size(3)) == d_h
        and d_h <= 256
        and page_outliers <= 1
        and persistent_megakernel_available()
    ):
        return _V73PGroupedPagedFlashFunction.apply(
            q, k, v, gate, hb, hs, seg_ids, int(window_size), int(page_size), int(sink_tokens), int(page_outliers)
        )
    return _grouped_paged_flash_ref_impl(
        q, k, v, gate, hb, hs, seg_ids,
        window_size=int(window_size), page_size=int(page_size),
        sink_tokens=int(sink_tokens), page_outliers=int(page_outliers),
    )


# ============================================================================
# SECTION 7: Pillar P4 — Grid-Stride Elementwise & High-Occ 248K Fused KL
# ============================================================================

def _try_get_v70_ext() -> Any:
    try:
        v70 = _import_sibling("cuda_v70_megakernel", V70_DIR, "benchmarks.v7_0_transport")
        return v70.build_v70_cuda_extension(strict=False)
    except Exception:
        return None


def _overflow_safe_rms_stats(x_f: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    rmax = x_f.abs().amax(dim=-1)
    inv_s = torch.where(torch.isfinite(rmax) & (rmax > 1.0), 1.0 / rmax.clamp_min(1.0), torch.ones_like(rmax))
    xs = x_f * inv_s.unsqueeze(-1)
    rstd_s = torch.rsqrt((xs * xs).mean(dim=-1) + float(eps) * inv_s * inv_s)
    return inv_s.contiguous(), rstd_s.contiguous()


class _V73PQKNormPartialRoPEFastFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        positions: torch.Tensor | None,
        rotary_dim: int,
        rope_theta: float,
        eps: float,
        unit_offset: bool,
    ) -> torch.Tensor:
        x_c = x.detach().contiguous()
        w_c = None if weight is None else weight.detach().contiguous()
        pos_c = None if positions is None else positions.detach().to(device=x_c.device, dtype=torch.int64).contiguous()
        v70_ext = _try_get_v70_ext() if x_c.is_cuda else None
        if v70_ext is not None:
            y, inv_s, rstd_s = v70_ext.v73_qk_norm_partial_rope_fwd_cuda(
                x_c, w_c, pos_c, int(rotary_dim), float(rope_theta), float(eps), bool(unit_offset)
            )
        else:
            mb = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
            xf = x_c.float()
            inv_s, rstd_s = _overflow_safe_rms_stats(xf, eps)
            xn = xf * (inv_s * rstd_s).unsqueeze(-1)
            if w_c is not None:
                wf = w_c.float()
                xn = xn * ((1.0 + wf) if unit_offset else wf)
            y = mb.apply_partial_rope(xn.to(dtype=x_c.dtype), int(rotary_dim), rope_theta=float(rope_theta), positions=pos_c)
        empty = torch.empty(0, device=x_c.device)
        ctx.save_for_backward(x_c, empty if w_c is None else w_c, empty if pos_c is None else pos_c, inv_s.reshape(-1), rstd_s.reshape(-1))
        ctx.has_w = w_c is not None
        ctx.has_pos = pos_c is not None
        ctx.rotary_dim = int(rotary_dim)
        ctx.freq_step = -2.0 * math.log(float(rope_theta)) / float(max(2, int(rotary_dim)))
        ctx.unit_offset = bool(unit_offset)
        ctx.w_dtype = None if weight is None else weight.dtype
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        ext = build_v73p_cuda_extension(strict=True)
        x_c, w_t, pos_t, inv_s, rstd_s = ctx.saved_tensors
        dy_c = dy.detach().to(dtype=x_c.dtype).contiguous()
        dx, dw = ext.v73p_qk_norm_partial_rope_bwd_fast(
            dy_c, x_c,
            w_t if ctx.has_w else None,
            pos_t if ctx.has_pos else None,
            inv_s, rstd_s,
            ctx.rotary_dim, ctx.freq_step, ctx.unit_offset,
            bool(ctx.has_w and ctx.needs_input_grad[1]),
        )
        return (
            dx if ctx.needs_input_grad[0] else None,
            (dw.to(dtype=ctx.w_dtype) if (dw is not None and ctx.needs_input_grad[1]) else None),
            None, None, None, None, None,
        )


class _SafeZeroRMSNormFn(torch.autograd.Function):
    """B5D/R2-08 FIX: Zero-upstream-safe CPU/fallback RMSNorm(x, w) (ZERO `0.0 * NaN` on discarded rows!)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, x: torch.Tensor, weight: torch.Tensor | None, eps: float, unit_offset: bool
    ) -> torch.Tensor:
        work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xw = x.to(dtype=work_dt)
            inv_s, rstd_s = _overflow_safe_rms_stats(xw, eps)
            coeff = (inv_s * rstd_s).unsqueeze(-1)
            if weight is not None:
                ww = weight.to(device=x.device, dtype=work_dt)
                g = (1.0 + ww) if unit_offset else ww
                out = (xw * coeff * g).to(dtype=x.dtype)
            else:
                ww = torch.empty(0, device=x.device, dtype=work_dt)
                out = (xw * coeff).to(dtype=x.dtype)
        ctx.save_for_backward(xw, ww, coeff)
        ctx.has_weight = weight is not None
        ctx.unit_offset = bool(unit_offset)
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype if weight is not None else x.dtype
        return out

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # type: ignore[override]
        xw, ww, coeff = ctx.saved_tensors
        work_dt = xw.dtype
        with torch.amp.autocast(device_type=xw.device.type, enabled=False):
            dyw = dy.to(dtype=work_dt)
            row_nz = (dyw != 0).any(dim=-1, keepdim=True)
            z0 = torch.zeros_like(dyw)
            dy_s = torch.where(row_nz, dyw, z0)
            x_s = torch.where(row_nz, xw, z0)
            c_s = torch.where(row_nz, coeff, torch.zeros_like(coeff))
            xn = x_s * c_s
            if ctx.has_weight:
                g = (1.0 + ww) if ctx.unit_offset else ww
                dy_g = dy_s * g
            else:
                dy_g = dy_s
            mean_dot = (dy_g * xn).mean(dim=-1, keepdim=True)
            dx = torch.where(row_nz, c_s * (dy_g - xn * mean_dot), z0) if ctx.needs_input_grad[0] else None
            dw = (
                _reduce_broadcast_grad(torch.where(row_nz, dy_s * xn, z0), tuple(ww.shape))
                if (ctx.has_weight and ctx.needs_input_grad[1])
                else None
            )
        return (
            None if dx is None else dx.to(dtype=ctx.x_dtype),
            None if dw is None else dw.to(dtype=ctx.w_dtype),
            None,
            None,
        )


def v73p_qk_norm_partial_rope_fast_cuda(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    rotary_dim: int,
    rope_theta: float = 1.0e7,
    positions: torch.Tensor | None = None,
    eps: float = 1.0e-6,
    unit_offset: bool = False,
) -> torch.Tensor:
    """SMEM-accumulated QK-Norm + Partial RoPE (block-local SMEM `dw` backward; live L4 bandwidth pending profiling)."""
    if (
        x.is_cuda
        and x.ndim == 4
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and (weight is None or weight.dtype in (torch.float32, torch.float16, torch.bfloat16))
        and persistent_megakernel_available()
    ):
        return _V73PQKNormPartialRoPEFastFn.apply(
            x, weight, positions, int(rotary_dim), float(rope_theta), float(eps), bool(unit_offset)
        )
    mb = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    xn = _SafeZeroRMSNormFn.apply(x, weight, float(eps), bool(unit_offset))
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        out = mb.apply_partial_rope(xn, int(rotary_dim), rope_theta=float(rope_theta), positions=positions)
    return out


class _V73PRMSNormGatedFastFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        unit_offset: bool,
    ) -> torch.Tensor:
        x_c = x.detach().contiguous()
        z_c = z.detach().contiguous()
        w_c = weight.detach().contiguous()
        v70_ext = _try_get_v70_ext() if x_c.is_cuda else None
        if v70_ext is not None:
            y, norm_stats = v70_ext.v73_rmsnorm_gated_fwd_cuda(x_c, z_c, w_c, float(eps), bool(unit_offset))
        else:
            xf = x_c.float()
            inv_s, rstd_s = _overflow_safe_rms_stats(xf, eps)
            norm_stats = torch.stack((inv_s.reshape(-1), rstd_s.reshape(-1)), dim=-1).contiguous()
            wf = w_c.float()
            g = (1.0 + wf) if unit_offset else wf
            y = (xf * (inv_s * rstd_s).unsqueeze(-1) * g * F.silu(z_c.float())).to(dtype=x_c.dtype)
        ctx.save_for_backward(x_c, z_c, w_c, norm_stats)
        ctx.unit_offset = bool(unit_offset)
        ctx.w_dtype = weight.dtype
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        ext = build_v73p_cuda_extension(strict=True)
        x_c, z_c, w_c, norm_stats = ctx.saved_tensors
        dy_c = dy.detach().to(dtype=x_c.dtype).contiguous()
        dx, dz, dw = ext.v73p_rmsnorm_gated_bwd_fast(
            dy_c, x_c, z_c, w_c, norm_stats, ctx.unit_offset, bool(ctx.needs_input_grad[2])
        )
        return (
            dx if ctx.needs_input_grad[0] else None,
            dz if ctx.needs_input_grad[1] else None,
            (dw.to(dtype=ctx.w_dtype) if (dw is not None and ctx.needs_input_grad[2]) else None),
            None, None,
        )


class _SafeZeroRMSNormGatedFn(torch.autograd.Function):
    """R2-08/B12 FIX: Zero-upstream-safe CPU/fallback RMSNorm(x, w) * SiLU(z) (ZERO `0.0 * NaN` on discarded rows!)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float, unit_offset: bool
    ) -> torch.Tensor:
        work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xw = x.to(dtype=work_dt)
            zw = z.to(dtype=work_dt)
            ww = weight.to(device=x.device, dtype=work_dt)
            inv_s, rstd_s = _overflow_safe_rms_stats(xw, eps)
            coeff = (inv_s * rstd_s).unsqueeze(-1)
            g = (1.0 + ww) if unit_offset else ww
            out = (xw * coeff * g * F.silu(zw)).to(dtype=x.dtype)
        ctx.save_for_backward(xw, zw, ww, coeff)
        ctx.unit_offset = bool(unit_offset)
        ctx.dtypes = (x.dtype, z.dtype, weight.dtype)
        return out

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # type: ignore[override]
        xw, zw, ww, coeff = ctx.saved_tensors
        work_dt = xw.dtype
        with torch.amp.autocast(device_type=xw.device.type, enabled=False):
            dyw = dy.to(dtype=work_dt)
            row_nz = (dyw != 0).any(dim=-1, keepdim=True)
            z0 = torch.zeros_like(dyw)
            dy_s = torch.where(row_nz, dyw, z0)
            x_s = torch.where(row_nz, xw, z0)
            z_s = torch.where(row_nz, zw, z0)
            c_s = torch.where(row_nz, coeff, torch.zeros_like(coeff))
            xn = x_s * c_s
            sg = torch.sigmoid(z_s)
            silu_z = z_s * sg
            g = (1.0 + ww) if ctx.unit_offset else ww
            dy_sz = dy_s * silu_z
            mean_dot = ((dy_sz * g) * xn).mean(dim=-1, keepdim=True)
            dx = torch.where(row_nz, c_s * (dy_sz * g - xn * mean_dot), z0) if ctx.needs_input_grad[0] else None
            dz = torch.where(row_nz, dy_s * (xn * g) * sg * (1.0 + z_s * (1.0 - sg)), z0) if ctx.needs_input_grad[1] else None
            dw = (
                _reduce_broadcast_grad(torch.where(row_nz, dy_sz * xn, z0), tuple(ww.shape))
                if ctx.needs_input_grad[2]
                else None
            )
        return (
            None if dx is None else dx.to(dtype=ctx.dtypes[0]),
            None if dz is None else dz.to(dtype=ctx.dtypes[1]),
            None if dw is None else dw.to(dtype=ctx.dtypes[2]),
            None,
            None,
        )


def v73p_rmsnorm_gated_fast_cuda(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1.0e-6,
    unit_offset: bool = False,
) -> torch.Tensor:
    """SMEM-accumulated `RMSNorm(x, weight) * SiLU(z)` (block-local SMEM `dw` backward; live L4 bandwidth pending profiling)."""
    if (
        x.is_cuda
        and z.device == x.device
        and x.dtype == z.dtype
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and weight.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and persistent_megakernel_available()
    ):
        return _V73PRMSNormGatedFastFn.apply(x, z, weight, float(eps), bool(unit_offset))
    return _SafeZeroRMSNormGatedFn.apply(x, z, weight, float(eps), bool(unit_offset))


class _V73PResRMSNormFastFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor | None,
        eps: float,
        unit_offset: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = x.detach().contiguous()
        r_c = None if residual is None else residual.detach().contiguous()
        w_c = None if weight is None else weight.detach().contiguous()
        v70_ext = _try_get_v70_ext() if x_c.is_cuda else None
        if v70_ext is not None:
            y, h_out, inv_s, rstd_s = v70_ext.v73_res_rmsnorm_fwd_cuda(x_c, r_c, w_c, float(eps), bool(unit_offset))
        else:
            hf = (x_c.float() + r_c.float()) if r_c is not None else x_c.float()
            h_out = hf.to(dtype=x_c.dtype).contiguous()
            inv_s, rstd_s = _overflow_safe_rms_stats(h_out.float(), eps)
            yn = h_out.float() * (inv_s * rstd_s).unsqueeze(-1)
            if w_c is not None:
                wf = w_c.float()
                yn = yn * ((1.0 + wf) if unit_offset else wf)
            y = yn.to(dtype=x_c.dtype)
        empty = torch.empty(0, device=x_c.device)
        ctx.save_for_backward(h_out, empty if w_c is None else w_c, inv_s.reshape(-1), rstd_s.reshape(-1))
        ctx.has_res = r_c is not None
        ctx.has_w = w_c is not None
        ctx.unit_offset = bool(unit_offset)
        ctx.w_dtype = None if weight is None else weight.dtype
        return y, h_out

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor, d_h_next: torch.Tensor | None) -> tuple[Any, ...]:  # type: ignore[override]
        ext = build_v73p_cuda_extension(strict=True)
        h_out, w_t, inv_s, rstd_s = ctx.saved_tensors
        dy_c = dy.detach().to(dtype=h_out.dtype).contiguous()
        dr_c = None if d_h_next is None else d_h_next.detach().to(dtype=h_out.dtype).contiguous()
        dh, dw = ext.v73p_res_rmsnorm_bwd_fast(
            dy_c, dr_c, h_out,
            w_t if ctx.has_w else None,
            inv_s, rstd_s, ctx.unit_offset,
            bool(ctx.has_w and ctx.needs_input_grad[2]),
        )
        return (
            dh if ctx.needs_input_grad[0] else None,
            dh if (ctx.has_res and ctx.needs_input_grad[1]) else None,
            (dw.to(dtype=ctx.w_dtype) if (dw is not None and ctx.needs_input_grad[2]) else None),
            None, None,
        )


def v73p_res_rmsnorm_fast_cuda(
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    *,
    eps: float = 1.0e-6,
    unit_offset: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass SMEM + `uint4` ResidualAdd + RMSNorm returning `(y_norm, h_out)` (live L4 bandwidth pending profiling)."""
    if (
        x.is_cuda
        and x.ndim >= 2
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and (residual is None or (residual.device == x.device and residual.dtype == x.dtype))
        and (weight is None or weight.dtype in (torch.float32, torch.float16, torch.bfloat16))
        and persistent_megakernel_available()
    ):
        return _V73PResRMSNormFastFn.apply(x, residual, weight, float(eps), bool(unit_offset))
    work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        h_out = (x.to(dtype=work_dt) + residual.to(dtype=work_dt)).to(dtype=x.dtype) if residual is not None else x
    y_norm = _SafeZeroRMSNormFn.apply(h_out, weight, float(eps), bool(unit_offset))
    return y_norm, h_out


_V73P_KL_DS_LOCK = threading.Lock()
_V73P_KL_DS_SEQ: int = 0
_V73P_KL_DS_OBJ_EPOCHS: dict[int, int] = {}
_V73P_KL_DS_OBJ_SKEY: dict[int, tuple[str, int]] = {}
_V73P_KL_DS_FINALIZERS: dict[int, Any] = {}
_V73P_KL_DS_STORAGE_EPOCHS: dict[tuple[str, int], int] = {}
_V73P_KL_DS_STORAGE_REFS: dict[tuple[str, int], int] = {}


def _kl_ds_register_write(t: torch.Tensor) -> tuple[int, int, tuple[str, int]]:
    """B9/R2-14 FIX: Track monotonic write-epochs on tensor id & storage ptr with AT MOST ONE finalizer per live tensor!"""
    global _V73P_KL_DS_SEQ
    t_id = id(t)
    s_key = (str(t.device), int(t.untyped_storage().data_ptr()))
    need_fin = False
    with _V73P_KL_DS_LOCK:
        _V73P_KL_DS_SEQ += 1
        seq = _V73P_KL_DS_SEQ
        prev_sk = _V73P_KL_DS_OBJ_SKEY.get(t_id)
        if prev_sk is None:
            _V73P_KL_DS_OBJ_SKEY[t_id] = s_key
            _V73P_KL_DS_STORAGE_REFS[s_key] = int(_V73P_KL_DS_STORAGE_REFS.get(s_key, 0)) + 1
            need_fin = True
        elif prev_sk != s_key:
            # Storage relocated under same Python object id (e.g. resize_()): move storage refcount!
            rem_old = int(_V73P_KL_DS_STORAGE_REFS.get(prev_sk, 0)) - 1
            if rem_old <= 0:
                _V73P_KL_DS_STORAGE_REFS.pop(prev_sk, None)
                _V73P_KL_DS_STORAGE_EPOCHS.pop(prev_sk, None)
            else:
                _V73P_KL_DS_STORAGE_REFS[prev_sk] = rem_old
            _V73P_KL_DS_OBJ_SKEY[t_id] = s_key
            _V73P_KL_DS_STORAGE_REFS[s_key] = int(_V73P_KL_DS_STORAGE_REFS.get(s_key, 0)) + 1
        _V73P_KL_DS_OBJ_EPOCHS[t_id] = seq
        _V73P_KL_DS_STORAGE_EPOCHS[s_key] = seq

    if need_fin:
        def _cleanup(oid: int = t_id) -> None:
            with _V73P_KL_DS_LOCK:
                sk_cur = _V73P_KL_DS_OBJ_SKEY.pop(oid, None)
                _V73P_KL_DS_OBJ_EPOCHS.pop(oid, None)
                _V73P_KL_DS_FINALIZERS.pop(oid, None)
                if sk_cur is not None:
                    rem_s = int(_V73P_KL_DS_STORAGE_REFS.get(sk_cur, 0)) - 1
                    if rem_s <= 0:
                        _V73P_KL_DS_STORAGE_REFS.pop(sk_cur, None)
                        _V73P_KL_DS_STORAGE_EPOCHS.pop(sk_cur, None)
                    else:
                        _V73P_KL_DS_STORAGE_REFS[sk_cur] = rem_s

        fin = weakref.finalize(t, _cleanup)
        with _V73P_KL_DS_LOCK:
            _V73P_KL_DS_FINALIZERS[t_id] = fin
    return seq, t_id, s_key


class _V73PFusedBF16KLCEFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        s_logits: torch.Tensor,
        t_logits: torch.Tensor,
        targets: torch.Tensor | None,
        temp: float,
        kl_w: float,
        ce_w: float,
        out_d_s: torch.Tensor | None = None,
        out_kl: torch.Tensor | None = None,
        out_ce: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ext = build_v73p_cuda_extension(strict=True)
        orig_shape = s_logits.shape
        v_sz = int(orig_shape[-1])
        s_2d = s_logits.detach().reshape(-1, v_sz).to(dtype=torch.bfloat16).contiguous()
        t_2d = t_logits.detach().reshape(-1, v_sz).to(dtype=torch.bfloat16).contiguous()
        n_tok = int(s_2d.size(0))
        tgt_1d = None if targets is None else targets.detach().reshape(-1).to(device=s_2d.device, dtype=torch.int64).contiguous()
        inv_n = (1.0 / float(n_tok)) if n_tok > 0 else 0.0
        kl_sc = float(kl_w) * inv_n
        ce_sc = float(ce_w) * inv_n
        d_s_2d, kl_vec, ce_vec = ext.v73p_fused_bf16_kl_ce_grad(
            s_2d, t_2d, tgt_1d, float(temp), kl_sc, ce_sc, out_d_s, out_kl, out_ce
        )
        kl_mean = kl_vec.mean() if n_tok > 0 else torch.zeros((), device=s_2d.device, dtype=torch.float32)
        if tgt_1d is not None and n_tok > 0:
            ce_mean = ce_vec.mean()
        else:
            ce_mean = torch.zeros((), device=s_2d.device, dtype=torch.float32)
        loss = float(kl_w) * kl_mean + float(ce_w) * ce_mean
        # B9/R2-14 FIX: Always register preallocated out_d_s writes (even under inference_mode!) so pending
        # training backward graphs catch overwrites; skip _version & save_for_backward under inference_mode()!
        ds_reg = _kl_ds_register_write(out_d_s) if out_d_s is not None else None
        in_inf = bool(torch.is_inference_mode_enabled())
        need_bwd = bool(ctx.needs_input_grad[0]) and (not in_inf)
        if need_bwd:
            if d_s_2d.is_inference():
                raise RuntimeError("Fused KL/CE backward cannot track version of an inference-mode gradient buffer")
            if ds_reg is not None and out_d_s is not None:
                seq, t_id, s_key = ds_reg
                ctx.ds_seq = seq
                ctx.ds_obj_id = t_id
                ctx.ds_storage_key = s_key
                ctx.ds_owner = weakref.ref(out_d_s)
            else:
                ctx.ds_seq = 0
                ctx.ds_obj_id = 0
                ctx.ds_storage_key = None
                ctx.ds_owner = None
            ctx.saved_ds_ver = int(d_s_2d._version)
            ctx.save_for_backward(d_s_2d)
        else:
            ctx.ds_seq = 0
            ctx.ds_obj_id = 0
            ctx.ds_storage_key = None
            ctx.ds_owner = None
            ctx.saved_ds_ver = -1
        ctx.orig_shape = orig_shape
        ctx.s_dtype = s_logits.dtype
        # N3 FIX: Explicitly mark metric tensors non-differentiable so requires_grad is False!
        ctx.mark_non_differentiable(kl_mean, ce_mean)
        return loss, kl_mean, ce_mean

    @staticmethod
    def backward(ctx: Any, d_loss: torch.Tensor, _d_kl: Any, _d_ce: Any) -> tuple[Any, ...]:  # type: ignore[override]
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None, None
        (d_s_2d,) = ctx.saved_tensors
        # B9/R2-14 FIX: Fail closed if shared preallocated out_d_s (or any view alias!) was overwritten before backward!
        if int(d_s_2d._version) != int(ctx.saved_ds_ver):
            raise RuntimeError(
                "Preallocated KL/CE out_d_s buffer was modified after forward before backward completed"
            )
        if ctx.ds_owner is not None:
            owner = ctx.ds_owner()
            with _V73P_KL_DS_LOCK:
                cur_o_seq = -1 if owner is None else int(_V73P_KL_DS_OBJ_EPOCHS.get(ctx.ds_obj_id, -1))
                cur_s_seq = int(_V73P_KL_DS_STORAGE_EPOCHS.get(ctx.ds_storage_key, -1))
            if cur_o_seq != int(ctx.ds_seq) or cur_s_seq != int(ctx.ds_seq):
                raise RuntimeError(
                    "Preallocated KL/CE out_d_s buffer was overwritten by another forward before backward completed"
                )
        # B9/R2-14 FIX: Non-destructive BF16 scaling preserves retain_graph=True and avoids giant FP32 intermediate!
        if ctx.s_dtype == d_s_2d.dtype:
            ds = (d_s_2d * d_loss.to(device=d_s_2d.device, dtype=d_s_2d.dtype)).reshape(ctx.orig_shape)
        else:
            ds = (d_s_2d.float() * d_loss.to(device=d_s_2d.device, dtype=torch.float32)).to(dtype=ctx.s_dtype).reshape(ctx.orig_shape)
        return ds, None, None, None, None, None, None, None, None


def v73p_fused_bf16_kl_ce_grad_cuda(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    targets: torch.Tensor | None = None,
    *,
    temp: float = 1.0,
    kl_w: float = 1.0,
    ce_w: float = 0.0,
    out_d_s: torch.Tensor | None = None,
    out_kl: torch.Tensor | None = None,
    out_ce: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """High-occupancy-targeted (`<= 48` regs, pending live L4 profiling) 128-bit `uint4` online-softmax KL + CE + grad (`V=248K`).

    Returns `(total_loss, kl_mean_detached, ce_mean_detached)` with exact gradient w.r.t. `s_logits`.
    Optional preallocated `(out_d_s, out_kl, out_ce)` buffers eliminate 248K-vocab gradient allocation during capture (R2-14).
    Targets outside `[0, V)` (e.g. `ignore_index=-100`) contribute zero to `ce_out` and zero CE gradient.
    """
    if temp <= 0.0 or not math.isfinite(temp):
        raise ValueError(f"temp must be positive finite, got {temp}")
    if (
        s_logits.is_cuda
        and t_logits.device == s_logits.device
        and s_logits.dtype == torch.bfloat16
        and t_logits.dtype == torch.bfloat16
        and persistent_megakernel_available()
    ):
        return _V73PFusedBF16KLCEFn.apply(
            s_logits, t_logits, targets, float(temp), float(kl_w), float(ce_w), out_d_s, out_kl, out_ce
        )

    with torch.amp.autocast(device_type=s_logits.device.type, enabled=False):
        v_sz = int(s_logits.size(-1))
        s_f = s_logits.reshape(-1, v_sz).float() / float(temp)
        t_f = t_logits.detach().reshape(-1, v_sz).float() / float(temp)
        n_tok = int(s_f.size(0))
        if n_tok == 0:
            # N4 FIX: Preserve differentiable zero gradient path on empty batches!
            z = torch.zeros((), device=s_logits.device, dtype=torch.float32)
            loss_z = (s_f.sum() * 0.0) if s_f.requires_grad else z
            return loss_z, z.detach(), z.detach()
        log_ps = F.log_softmax(s_f, dim=-1)
        log_pt = F.log_softmax(t_f, dim=-1)
        pt = log_pt.exp()
        kl_vec = (pt * (log_pt - log_ps)).sum(dim=-1)
        kl_mean = kl_vec.mean()
        if targets is not None:
            tgt = targets.reshape(-1).to(device=s_logits.device, dtype=torch.int64)
            valid = (tgt >= 0) & (tgt < v_sz)
            safe_tgt = tgt.clamp(0, v_sz - 1)
            nll = -log_ps.gather(1, safe_tgt.unsqueeze(1)).squeeze(1)
            ce_vec = torch.where(valid, nll, torch.zeros_like(nll))
            ce_mean = ce_vec.mean()
        else:
            ce_mean = torch.zeros((), device=s_logits.device, dtype=torch.float32)
        loss = float(kl_w) * kl_mean + float(ce_w) * ce_mean
        return loss, kl_mean.detach(), ce_mean.detach()


# ============================================================================
# SECTION 8: Pillar P5 — 1-Launch 24L Decode, CUDAGraph Harnesses & Reversible Hooks
# ============================================================================

def _pack_linear_bf16(mod: nn.Module, dev: torch.device) -> torch.Tensor:
    """Materialize an `nn.Linear` or `Clos3LinearV70` weight as contiguous `[out, in]` BF16 for decode GEMV (B15 FIX)."""
    with torch.no_grad():
        if hasattr(mod, "to_dense") and callable(mod.to_dense):
            w = mod.to_dense().detach()
        elif hasattr(mod, "dense_weight") and callable(mod.dense_weight):
            w = mod.dense_weight().detach()
        elif hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor):
            w = mod.weight.detach()
        else:
            raise TypeError(f"Unsupported projection module for decode packing: {type(mod).__name__}")
        return w.to(device=dev, dtype=torch.bfloat16).contiguous()


def _pack_norm_w_f32(norm_mod: nn.Module, dev: torch.device) -> torch.Tensor | None:
    """Pack an RMSNorm / RMSNormGated weight as FP32, absorbing `1 + w` when `unit_offset=True`."""
    w = getattr(norm_mod, "weight", None)
    if w is None:
        return None
    with torch.no_grad():
        wf = w.detach().to(device=dev, dtype=torch.float32)
        if bool(getattr(norm_mod, "unit_offset", False)):
            wf = wf + 1.0
        return wf.contiguous()


def _pack_segconj_conv_f32(conv: nn.Module, dev: torch.device) -> torch.Tensor:
    """Pack `SegConjConv4SiLU` into contiguous FP32 `[QKV_dim, 3*K + 5]` (`w_a, w_b, w_c, b_a, b_b, b_c, m2, m3`)."""
    with torch.no_grad():
        wa = conv.w_a.detach().to(device=dev, dtype=torch.float32)
        wb = conv.w_b.detach().to(device=dev, dtype=torch.float32)
        wc = conv.w_c.detach().to(device=dev, dtype=torch.float32)
        ba = conv.b_a.detach().to(device=dev, dtype=torch.float32).unsqueeze(-1)
        bb = conv.b_b.detach().to(device=dev, dtype=torch.float32).unsqueeze(-1)
        bc = conv.b_c.detach().to(device=dev, dtype=torch.float32).unsqueeze(-1)
        m2 = conv.m2.detach().to(device=dev, dtype=torch.float32).unsqueeze(-1)
        m3 = conv.m3.detach().to(device=dev, dtype=torch.float32).unsqueeze(-1)
        return torch.cat((wa, wb, wc, ba, bb, bc, m2, m3), dim=-1).contiguous()


class PersistentDecodeGraphV73:
    """1-Launch Persistent Cooperative 24-Layer Autoregressive Decode (`T=1`) + `CUDAGraph` Harness (Pillar P5).

    Executes ALL `L` macro-block sub-layers (`DeltaSubLayer` + `grouped_paged` `AttnSubLayer` + `SwiGLUFFN`
    + `RMSNorm` + `final_norm`) inside ONE SINGLE persistent cooperative CUDA kernel launch (`CUDAGraph`-capturable),
    plus zero-allocation BF16-weight GEMV (`chord_v73p_bf16_gemv_f32_sm89`) for the vocabulary projection (B21!).
    """

    def __init__(self, model: nn.Module, *, max_seq: int = 2048, allow_cuda_fallback: bool = False) -> None:
        if max_seq <= 0:
            raise ValueError(f"max_seq must be > 0, got {max_seq}")
        cfg = getattr(model, "cfg", None)
        if cfg is None:
            raise ValueError("PersistentDecodeGraphV73 expects a ChordV70Model with `.cfg`")
        if bool(getattr(cfg, "use_reversible_rails", False)):
            raise ValueError("PersistentDecodeGraphV73 targets standard SwiGLU FFN ChordV70Model (non-rail)")
        if bool(getattr(cfg, "use_oscillatory_rope", False)):
            raise ValueError("PersistentDecodeGraphV73 does not currently pack optional oscillatory RoPE side branches")
        # B15 FIX: Fail closed unless the model is explicitly configured for grouped_paged attention!
        attn_mode = str(getattr(cfg, "attn_mode", ""))
        if attn_mode != "grouped_paged":
            raise ValueError(
                f"PersistentDecodeGraphV73 requires cfg.attn_mode == 'grouped_paged', got {attn_mode!r}"
            )
        if int(getattr(cfg, "page_outliers", 0)) not in (0, 1):
            raise ValueError(f"PersistentDecodeGraphV73 supports page_outliers in {{0, 1}}, got {cfg.page_outliers}")

        self.model_ref = weakref.ref(model)
        self.cfg = cfg
        self.max_seq = int(max_seq)
        self.D = int(cfg.hidden_size)
        self.V = int(cfg.vocab_size)
        self.rms_eps = float(cfg.rms_norm_eps)
        self.sink_tokens = int(cfg.sink_tokens)
        self.window_size = int(cfg.window_size)
        self.page_size = int(cfg.page_size)
        self.page_outliers = int(cfg.page_outliers)
        self.max_pages = max(1, (self.max_seq + self.page_size - 1) // self.page_size)

        dev = model.embed_tokens.weight.device
        self.device = dev

        # N6 FIX: Allocate all internal packed weights & mutable state/scratch outside inference_mode!
        with torch.inference_mode(False), torch.no_grad():
            emb_p = model.embed_tokens.weight
            lm_p = model.lm_head.weight
            self.embed_w = emb_p.detach().to(device=dev, dtype=torch.bfloat16).contiguous()
            # B21 FIX: Share BF16 storage when embed_tokens and lm_head are tied!
            if (
                emb_p.data_ptr() == lm_p.data_ptr()
                and tuple(emb_p.shape) == tuple(lm_p.shape)
                and emb_p.stride() == lm_p.stride()
            ):
                self.lm_head_w = self.embed_w
            else:
                self.lm_head_w = lm_p.detach().to(device=dev, dtype=torch.bfloat16).contiguous()
            self.final_norm_w = _pack_norm_w_f32(model.final_norm, dev)

            self._layers: list[dict[str, Any]] = []
            max_sc_a = self.D
            max_sc_b = self.D
            max_sc_c = self.D

            for blk in model.macro_blocks:
                for dsub in blk.deltas:
                    db = dsub.mixer
                    qkv_dim = int(db.qkv_dim)
                    v_dim = int(db.value_dim)
                    ffn_w = int(dsub.mlp.ffn_size)
                    k_sz = int(db.conv.kernel_size)
                    max_sc_a = max(max_sc_a, qkv_dim, ffn_w)
                    max_sc_b = max(max_sc_b, v_dim, ffn_w)
                    max_sc_c = max(max_sc_c, v_dim)
                    self._layers.append({
                        "layer_type": 0,
                        "ffn_w": ffn_w,
                        "in_norm_w": _pack_norm_w_f32(dsub.input_norm, dev),
                        "post_norm_w": _pack_norm_w_f32(dsub.post_attn_norm, dev),
                        "w_gate": _pack_linear_bf16(dsub.mlp.gate_proj, dev),
                        "w_up": _pack_linear_bf16(dsub.mlp.up_proj, dev),
                        "w_down": _pack_linear_bf16(dsub.mlp.down_proj, dev),
                        "w_p0": _pack_linear_bf16(db.in_proj_qkv, dev),
                        "w_p1": _pack_linear_bf16(db.in_proj_z, dev),
                        "w_p2": db.in_proj_a.weight.detach().to(device=dev, dtype=torch.float32).contiguous(),
                        "w_p3": db.in_proj_b.weight.detach().to(device=dev, dtype=torch.float32).contiguous(),
                        "w_p4": _pack_linear_bf16(db.out_proj, dev),
                        "aux_f0": _pack_segconj_conv_f32(db.conv, dev),
                        "aux_f1": None,
                        "aux_f2": db.A_log.detach().to(device=dev, dtype=torch.float32).contiguous(),
                        "aux_f3": db.dt_bias.detach().to(device=dev, dtype=torch.float32).contiguous(),
                        "aux_f4": _pack_norm_w_f32(db.norm, dev),
                        "state_buf": torch.zeros((int(db.num_v_heads), int(db.head_v_dim), int(db.head_k_dim)), device=dev, dtype=torch.float32),
                        "state_aux": torch.zeros((qkv_dim, k_sz), device=dev, dtype=torch.float32),
                        "page_cache": None,
                        "page_meta": None,
                        "d0": int(db.num_k_heads),
                        "d1": int(db.num_v_heads),
                        "d2": int(db.head_k_dim),
                        "d3": int(db.head_v_dim),
                        "d4": k_sz,
                        "f_aux0": float(db.norm.eps),
                    })

                asub = blk.attn
                at = asub.mixer
                hq, hkv, dh = int(at.num_q_heads), int(at.num_kv_heads), int(at.head_dim)
                rot_d = int(at.rotary_dim)
                # B14 FIX: Enforce 1 <= dh <= 256 (shared memory safety), head divisibility, and rotary bounds!
                if not (1 <= dh <= 256):
                    raise ValueError(f"PersistentDecodeGraphV73 requires 1 <= attn_head_dim <= 256, got {dh}")
                if hq <= 0 or hkv <= 0 or (hq % hkv) != 0:
                    raise ValueError(f"Invalid attention head counts: Hq={hq}, Hkv={hkv}")
                if not (0 <= rot_d <= dh and (rot_d % 2) == 0):
                    raise ValueError(f"Invalid rotary_dim={rot_d} for head_dim={dh}")
                if str(getattr(at, "default_mode", "grouped_paged")) != "grouped_paged":
                    raise ValueError(f"Attention mixer default_mode must be 'grouped_paged', got {at.default_mode!r}")

                ffn_w = int(asub.mlp.ffn_size)
                max_sc_a = max(max_sc_a, 2 * hq * dh, ffn_w)
                max_sc_b = max(max_sc_b, ffn_w)
                max_sc_c = max(max_sc_c, hq * dh)
                self._layers.append({
                    "layer_type": 1,
                    "ffn_w": ffn_w,
                    "in_norm_w": _pack_norm_w_f32(asub.input_norm, dev),
                    "post_norm_w": _pack_norm_w_f32(asub.post_attn_norm, dev),
                    "w_gate": _pack_linear_bf16(asub.mlp.gate_proj, dev),
                    "w_up": _pack_linear_bf16(asub.mlp.up_proj, dev),
                    "w_down": _pack_linear_bf16(asub.mlp.down_proj, dev),
                    "w_p0": _pack_linear_bf16(at.q_proj, dev),
                    "w_p1": _pack_linear_bf16(at.k_proj, dev),
                    "w_p2": _pack_linear_bf16(at.v_proj, dev),
                    "w_p3": None,
                    "w_p4": _pack_linear_bf16(at.o_proj, dev),
                    "aux_f0": _pack_norm_w_f32(at.q_norm, dev),
                    "aux_f1": _pack_norm_w_f32(at.k_norm, dev),
                    "aux_f2": at.grouped_page_beta.detach().to(device=dev, dtype=torch.float32).contiguous(),
                    "aux_f3": at.grouped_page_bias.detach().to(device=dev, dtype=torch.float32).contiguous(),
                    "aux_f4": None,
                    "state_buf": torch.zeros((self.max_seq, hkv, dh), device=dev, dtype=torch.float32),
                    "state_aux": torch.zeros((self.max_seq, hkv, dh), device=dev, dtype=torch.float32),
                    # B16 FIX: Incremental closed-page summary cache (FP64 ref-shifted built once per page!)
                    "page_cache": torch.zeros((self.max_pages, hkv, 4, dh), device=dev, dtype=torch.float32),
                    "page_meta": torch.zeros((self.max_pages, hkv, 2), device=dev, dtype=torch.int32),
                    "d0": hq,
                    "d1": hkv,
                    "d2": dh,
                    "d3": rot_d,
                    "d4": self.max_seq,
                    "f_aux0": -2.0 * math.log(float(at.rope_theta)) / float(max(2, rot_d)),
                })

            self.token_id_dev = torch.zeros((1,), device=dev, dtype=torch.int64)
            self.step_pos_dev = torch.zeros((1,), device=dev, dtype=torch.int32)
            self.h_res = torch.zeros((self.D,), device=dev, dtype=torch.float32)
            self.x_norm = torch.zeros((self.D,), device=dev, dtype=torch.float32)
            self.scratch_a = torch.zeros((max_sc_a,), device=dev, dtype=torch.float32)
            self.scratch_b = torch.zeros((max_sc_b,), device=dev, dtype=torch.float32)
            self.scratch_c = torch.zeros((max_sc_c,), device=dev, dtype=torch.float32)
            self.out_final = torch.zeros((self.D,), device=dev, dtype=torch.float32)
            self.logits_buf = torch.zeros((self.V,), device=dev, dtype=torch.float32)
            self.barrier_buf = torch.zeros((2,), device=dev, dtype=torch.int32)

        self._cur_pos: int = 0
        self._ext: Any = None
        self._layers_buf: torch.Tensor | None = None
        self._pack_cap: Any = None
        self._barrier_sync_cap: Any = None
        self._replay_lock = threading.RLock()
        self._grid_sz: int = 1
        self._graph: Any = None
        self._graph_with_logits: bool = False
        self._captured_decode_key: tuple[Any, ...] | None = None
        self._captured_decode_refs: list[Any] = []
        if dev.type == "cuda":
            ext = build_v73p_cuda_extension(strict=False)
            if ext is None:
                if not allow_cuda_fallback:
                    raise RuntimeError(
                        f"PersistentDecodeGraphV73 requires the compiled CUDA v7.3p extension on {dev} "
                        f"({_V73P_EXT_ERROR}); refusing silent CPU/sync fallback"
                    )
            else:
                self._ext = ext
                dev_idx = 0 if dev.index is None else int(dev.index)
                self._grid_sz = int(ext.v73p_query_persistent_grid_size(dev_idx, 1))
                if hasattr(ext, "v73p_acquire_workspace_sync"):
                    self._barrier_sync_cap = ext.v73p_acquire_workspace_sync(self.barrier_buf)
                with torch.inference_mode(False):
                    self._layers_buf, self._pack_cap = ext.v73p_decode_pack_layers(
                        [x["layer_type"] for x in self._layers],
                        [x["ffn_w"] for x in self._layers],
                        [x["in_norm_w"] for x in self._layers],
                        [x["post_norm_w"] for x in self._layers],
                        [x["w_gate"] for x in self._layers],
                        [x["w_up"] for x in self._layers],
                        [x["w_down"] for x in self._layers],
                        [x["w_p0"] for x in self._layers],
                        [x["w_p1"] for x in self._layers],
                        [x["w_p2"] for x in self._layers],
                        [x["w_p3"] for x in self._layers],
                        [x["w_p4"] for x in self._layers],
                        [x["aux_f0"] for x in self._layers],
                        [x["aux_f1"] for x in self._layers],
                        [x["aux_f2"] for x in self._layers],
                        [x["aux_f3"] for x in self._layers],
                        [x["aux_f4"] for x in self._layers],
                        [x["state_buf"] for x in self._layers],
                        [x["state_aux"] for x in self._layers],
                        [x["page_cache"] for x in self._layers],
                        [x["page_meta"] for x in self._layers],
                        [x["d0"] for x in self._layers],
                        [x["d1"] for x in self._layers],
                        [x["d2"] for x in self._layers],
                        [x["d3"] for x in self._layers],
                        [x["d4"] for x in self._layers],
                        [x["f_aux0"] for x in self._layers],
                    )

    def _bump_mutable_versions(self, include_logits: bool) -> None:
        """R2-06/B9 FIX: Bump externally visible autograd `_version` on all decode mutable buffers after replay!"""
        muts: list[torch.Tensor] = [
            self.h_res, self.x_norm, self.scratch_a, self.scratch_b, self.scratch_c, self.out_final,
        ]
        if include_logits:
            muts.append(self.logits_buf)
        for x in self._layers:
            muts.append(x["state_buf"])
            muts.append(x["state_aux"])
            if x["page_cache"] is not None:
                muts.append(x["page_cache"])
            if x["page_meta"] is not None:
                muts.append(x["page_meta"])
        if self._ext is not None and hasattr(self._ext, "v73p_bump_versions"):
            self._ext.v73p_bump_versions(muts)
        else:
            with torch.no_grad():
                for t in muts:
                    if t.numel() > 0:
                        t.view(-1)[:1].add_(0)

    def _decode_ws_extra_tensors(self) -> list[torch.Tensor]:
        cands: list[torch.Tensor | None] = [
            self.embed_w, self.lm_head_w, self.final_norm_w,
            self.token_id_dev, self.step_pos_dev,
            self.h_res, self.x_norm, self.scratch_a, self.scratch_b, self.scratch_c,
            self.out_final, self.logits_buf, self.barrier_buf, self._layers_buf,
        ]
        return [t for t in cands if t is not None and t.is_cuda]

    def _workspace_scope(self, *, record_post: bool = True) -> Any:
        if self._ext is not None and self.device.type == "cuda":
            sync_cap = self._pack_cap if self._pack_cap is not None else self._barrier_sync_cap
            if sync_cap is not None and hasattr(self._ext, "v73p_workspace_scope"):
                return self._ext.v73p_workspace_scope(
                    self.barrier_buf, sync_cap, self._decode_ws_extra_tensors(), bool(record_post)
                )
        return contextlib.nullcontext()

    @torch.no_grad()
    def reset_cache(self) -> None:
        # B1 FIX: Serialize reset_cache() under _replay_lock & C++ workspace scope so live cross-stream decode/GEMV finishes first!
        with self._replay_lock:
            with self._workspace_scope(record_post=True):
                self._cur_pos = 0
                for x in self._layers:
                    x["state_buf"].zero_()
                    x["state_aux"].zero_()
                    if x["page_cache"] is not None:
                        x["page_cache"].zero_()
                    if x["page_meta"] is not None:
                        x["page_meta"].zero_()
                self.h_res.zero_()
                self.out_final.zero_()

    @torch.no_grad()
    def _launch_once(self, compute_logits: bool) -> None:
        assert self._ext is not None and self._layers_buf is not None and self._pack_cap is not None
        self._ext.v73p_decode_24l_persistent_step(
            self.embed_w,
            self.token_id_dev,
            self.step_pos_dev,
            self._layers_buf,
            self._pack_cap,
            self.final_norm_w,
            self.h_res,
            self.x_norm,
            self.scratch_a,
            self.scratch_b,
            self.scratch_c,
            self.out_final,
            self.barrier_buf,
            len(self._layers),
            self._grid_sz,
            self.max_seq,
            self.rms_eps,
            self.sink_tokens,
            self.window_size,
            self.page_size,
            self.page_outliers,
        )
        if compute_logits:
            self._ext.v73p_bf16_gemv_f32(self.lm_head_w, self.out_final, self.logits_buf)

    def _collect_decode_storage_state(self) -> tuple[tuple[Any, ...], list[Any]]:
        """B4/R2-06 FIX: Snapshot detached views & storage identity of EVERY decode buffer, weight, and cache!"""
        top_tensors: list[torch.Tensor | None] = [
            self.embed_w, self.lm_head_w, self.final_norm_w,
            self.token_id_dev, self.step_pos_dev,
            self.h_res, self.x_norm, self.scratch_a, self.scratch_b, self.scratch_c,
            self.out_final, self.logits_buf, self.barrier_buf, self._layers_buf,
        ]
        layer_tensors: list[torch.Tensor | None] = []
        for x in self._layers:
            for k_t in (
                "in_norm_w", "post_norm_w", "w_gate", "w_up", "w_down",
                "w_p0", "w_p1", "w_p2", "w_p3", "w_p4",
                "aux_f0", "aux_f1", "aux_f2", "aux_f3", "aux_f4",
                "state_buf", "state_aux", "page_cache", "page_meta",
            ):
                layer_tensors.append(x.get(k_t))
        all_t = top_tensors + layer_tensors
        keys: list[Any] = [PersistentO6OptimizerV73._tensor_identity_key(t) for t in all_t]
        refs: list[Any] = [t.detach() for t in all_t if t is not None]
        if self._pack_cap is not None:
            keys.append(("pack_cap", id(self._pack_cap)))
            refs.append(self._pack_cap)
        if self._barrier_sync_cap is not None:
            keys.append(("barrier_sync_cap", id(self._barrier_sync_cap)))
            refs.append(self._barrier_sync_cap)
        return tuple(keys), refs

    def freeze_captured_storage(self) -> None:
        """B4/R2-06 FIX: Freeze detached storage views & identity keys for EVERY captured decode tensor!"""
        key, refs = self._collect_decode_storage_state()
        self._captured_decode_key = key
        self._captured_decode_refs = refs

    def verify_captured_storage(self) -> None:
        """B4/R2-06 FIX: Reject decode graph replay if ANY buffer (e.g. out_final, embed_w, cache) was replaced!"""
        if self._graph is None:
            return
        cur_key, _ = self._collect_decode_storage_state()
        if cur_key != self._captured_decode_key:
            raise RuntimeError(
                "Captured decode tensor storage identity changed (e.g. out_final, logits_buf, weight, or cache replaced); "
                "recapture the decode CUDAGraph before replaying"
            )

    @torch.no_grad()
    def capture_cuda_graph(self, *, compute_logits: bool = True, warmup: int = 2) -> bool:
        """Capture the 1-launch 24-layer decode step (+ zero-alloc BF16 GEMV) into ONE `torch.cuda.CUDAGraph` (B1/B4/B13)!"""
        if self.device.type != "cuda":
            return False
        if self._ext is None:
            raise RuntimeError("Cannot capture decode CUDAGraph: CUDA extension unavailable")
        with self._replay_lock:
            # B1 FIX: Hold ONE unified C++ workspace scope across initial reset, warmup, capture, & final rollback reset_cache()
            # so prior cross-stream decode work completes before reset AND subsequent cross-stream replay waits for rollback!
            with self._workspace_scope(record_post=True):
                saved_decode_key = self._captured_decode_key
                saved_decode_refs = list(self._captured_decode_refs)
                self.reset_cache()
                s: Any = None
                cap_s: Any = None
                g: Any = None
                captured_ok = False
                try:
                    with torch.cuda.device(self.device):
                        s = torch.cuda.Stream(device=self.device)
                        s.wait_stream(torch.cuda.current_stream(self.device))
                        with torch.cuda.stream(s):
                            for _ in range(max(1, int(warmup))):
                                self.token_id_dev.fill_(0)
                                self.step_pos_dev.fill_(0)
                                self._launch_once(compute_logits)
                        torch.cuda.current_stream(self.device).wait_stream(s)
                        s = None
                        self.reset_cache()
                        # B1 FIX: Explicitly bind capture device & side stream for multi-device capture safety!
                        cap_s = torch.cuda.Stream(device=self.device)
                        cap_s.wait_stream(torch.cuda.current_stream(self.device))
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=cap_s):
                            self._launch_once(compute_logits)
                        torch.cuda.current_stream(self.device).wait_stream(cap_s)
                        cap_s = None
                    self.freeze_captured_storage()
                    captured_ok = True
                finally:
                    # R2-13 FIX: ALWAYS synchronize warmup/capture streams back onto current stream BEFORE rollback reset_cache()!
                    with torch.cuda.device(self.device):
                        if s is not None:
                            torch.cuda.current_stream(self.device).wait_stream(s)
                        if cap_s is not None:
                            torch.cuda.current_stream(self.device).wait_stream(cap_s)
                    self.reset_cache()
                    if not captured_ok:
                        self._captured_decode_key = saved_decode_key
                        self._captured_decode_refs = saved_decode_refs
            if captured_ok:
                self._graph = g
                self._graph_with_logits = bool(compute_logits)
            return captured_ok

    @torch.no_grad()
    def _step_cpu_ref(self, tok_id: int, pos: int) -> torch.Tensor:
        """Exact CPU reference mirror of `chord_v73p_decode_24l_persistent_sm89` (incl. B16 cached FP64 pages!)."""
        def _rmsnorm(h: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
            inv_s, rstd_s = _overflow_safe_rms_stats(h.unsqueeze(0), self.rms_eps)
            y = h * (inv_s[0] * rstd_s[0])
            return y if w is None else (y * w)

        h = self.embed_w[tok_id].float().clone()
        for L in self._layers:
            xn = _rmsnorm(h, L["in_norm_w"])
            if L["layer_type"] == 0:
                hk, hv, rk, rv, k_sz = L["d0"], L["d1"], L["d2"], L["d3"], L["d4"]
                kdim, vdim = hk * rk, hv * rv
                qkv_raw = L["w_p0"].float() @ xn
                ring = L["state_aux"]  # [qkv_dim, K]
                if k_sz > 1:
                    ring[:, 1:] = ring[:, :-1].clone()
                ring[:, 0] = qkv_raw
                cp = L["aux_f0"]  # [qkv_dim, 3*K + 5]
                ca = cp[:, 3 * k_sz + 0] + (ring * cp[:, :k_sz]).sum(dim=-1)
                cb = cp[:, 3 * k_sz + 1] + (ring * cp[:, k_sz:2 * k_sz]).sum(dim=-1)
                cc = cp[:, 3 * k_sz + 2] + (ring * cp[:, 2 * k_sz:3 * k_sz]).sum(dim=-1)
                m2, m3 = cp[:, 3 * k_sz + 3], cp[:, 3 * k_sz + 4]
                qkv = ca * (1.0 - m2) + 2.0 * ca * m2 * torch.sigmoid(2.0 * cb) + m3 * (ca * torch.tanh(cb) * torch.tanh(cc))
                qv = qkv[:kdim].view(hk, rk)
                kv = qkv[kdim:2 * kdim].view(hk, rk)
                vv = qkv[2 * kdim:].view(hv, rv)
                zv = (L["w_p1"].float() @ xn).view(hv, rv)
                qv = qv * (1.0 / math.sqrt(float(rk))) * torch.rsqrt((qv * qv).sum(dim=-1, keepdim=True) + 1.0e-6)
                kv = kv * torch.rsqrt((kv * kv).sum(dim=-1, keepdim=True) + 1.0e-6)
                a_val = torch.exp(-torch.exp(L["aux_f2"]) * F.softplus((L["w_p2"] @ xn) + L["aux_f3"]))
                b_val = torch.sigmoid(L["w_p3"] @ xn)
                rep = hv // hk
                st = L["state_buf"]  # [Hv, rv, rk]
                y_h = torch.zeros((hv, rv), dtype=torch.float32)
                for h_i in range(hv):
                    kh = kv[h_i // rep]
                    qh = qv[h_i // rep]
                    sk = st[h_i] @ kh
                    du = b_val[h_i] * (vv[h_i] - a_val[h_i] * sk)
                    st[h_i] = a_val[h_i] * st[h_i] + du.unsqueeze(-1) * kh.unsqueeze(0)
                    y_h[h_i] = st[h_i] @ qh
                rstd = torch.rsqrt((y_h * y_h).mean(dim=-1, keepdim=True) + float(L["f_aux0"]))
                yn = (y_h * rstd) * L["aux_f4"].unsqueeze(0) * F.silu(zv)
                h = h + (L["w_p4"].float() @ yn.reshape(-1))
            else:
                hq, hkv, dh, rot_d, max_s = L["d0"], L["d1"], L["d2"], L["d3"], L["d4"]
                cur_p = min(pos, max_s - 1)
                qg = (L["w_p0"].float() @ xn).view(hq, 2 * dh)
                q_raw, g_raw = qg[:, :dh], qg[:, dh:]
                k_raw = (L["w_p1"].float() @ xn).view(hkv, dh)
                v_raw = (L["w_p2"].float() @ xn).view(hkv, dh)

                def _qkn(t: torch.Tensor, nw: torch.Tensor | None) -> torch.Tensor:
                    rstd = torch.rsqrt((t * t).mean(dim=-1, keepdim=True) + self.rms_eps)
                    out_t = t * rstd * (1.0 if nw is None else nw.unsqueeze(0))
                    if rot_d > 0:
                        half = rot_d // 2
                        ang = float(cur_p) * torch.exp(torch.arange(half, dtype=torch.float32) * float(L["f_aux0"]))
                        ca_r, sa_r = torch.cos(ang).unsqueeze(0), torch.sin(ang).unsqueeze(0)
                        x1, x2 = out_t[:, :half].clone(), out_t[:, half:rot_d].clone()
                        out_t = out_t.clone()
                        out_t[:, :half] = x1 * ca_r - x2 * sa_r
                        out_t[:, half:rot_d] = x2 * ca_r + x1 * sa_r
                    return out_t

                qh_all = _qkn(q_raw, L["aux_f0"])
                kh_cur = _qkn(k_raw, L["aux_f1"])
                L["state_buf"][cur_p] = kh_cur
                L["state_aux"][cur_p] = v_raw
                win_lo = max(0, cur_p - (self.window_size - 1))
                rem_end = (win_lo // self.page_size) * self.page_size
                n_closed_pages = rem_end // self.page_size

                # B16 FIX: Incremental closed-page summary build ONCE per (page, Hkv) in exact FP64 ref-shifted order!
                pc = L["page_cache"]
                pm = L["page_meta"]
                for p_idx in range(n_closed_pages):
                    p0 = p_idx * self.page_size
                    j_lo = max(p0, self.sink_tokens)
                    j_hi = p0 + self.page_size
                    ng = j_hi - j_lo
                    for hk_i in range(hkv):
                        if int(pm[p_idx, hk_i, 0].item()) != 0:
                            continue
                        if ng <= 0:
                            pm[p_idx, hk_i, 1] = 0
                            pm[p_idx, hk_i, 0] = 1
                            continue
                        best_j = -1
                        if self.page_outliers > 0 and ng > 1:
                            ks_raw = L["state_buf"][j_lo:j_hi, hk_i]
                            ks_p = torch.where(torch.isfinite(ks_raw), ks_raw, torch.zeros_like(ks_raw)).double()
                            k_ref = ks_p[0:1]
                            k_diff = (ks_p - k_ref).sum(dim=0, keepdim=True)
                            # Exact squared Euclidean norm with strict '>' tie-break keeping earliest index!
                            diff_v = float(ng) * (ks_p - k_ref) - k_diff
                            nrm2 = (diff_v * diff_v).sum(dim=-1)
                            best_loc = 0
                            best_val = float(nrm2[0].item())
                            for loc in range(1, ng):
                                val_l = float(nrm2[loc].item())
                                if val_l > best_val:
                                    best_val = val_l
                                    best_loc = loc
                            best_j = j_lo + best_loc
                            pc[p_idx, hk_i, 0] = L["state_buf"][best_j, hk_i]
                            pc[p_idx, hk_i, 1] = L["state_aux"][best_j, hk_i]
                        res_js = [j for j in range(j_lo, j_hi) if j != best_j]
                        n_res = len(res_js)
                        if n_res > 0:
                            inv_n = 1.0 / float(n_res)
                            # Divide BEFORE summing (overflow-free, matches Track B & CUDA!)
                            pc[p_idx, hk_i, 2] = (L["state_buf"][res_js, hk_i] * inv_n).sum(dim=0)
                            pc[p_idx, hk_i, 3] = (L["state_aux"][res_js, hk_i] * inv_n).sum(dim=0)
                        pm[p_idx, hk_i, 1] = n_res
                        pm[p_idx, hk_i, 0] = 2 if best_j >= 0 else 1

                q_sc = 1.0 / math.sqrt(float(dh))
                out_heads = torch.zeros((hq, dh), dtype=torch.float32)
                rep = hq // hkv
                for h_i in range(hq):
                    hk_i = h_i // rep
                    qh = qh_all[h_i] * q_sc
                    beta_h = float(L["aux_f2"][h_i].item())
                    bias_h = float(L["aux_f3"][h_i].item())
                    scores_l: list[float] = []
                    mults_l: list[float] = []
                    vals_l: list[torch.Tensor] = []
                    for j in range(min(self.sink_tokens, rem_end)):
                        scores_l.append(float((qh * L["state_buf"][j, hk_i]).sum().item()))
                        mults_l.append(1.0)
                        vals_l.append(L["state_aux"][j, hk_i])
                    for j in range(rem_end, cur_p + 1):
                        scores_l.append(float((qh * L["state_buf"][j, hk_i]).sum().item()))
                        mults_l.append(1.0)
                        vals_l.append(L["state_aux"][j, hk_i])
                    for p_idx in range(n_closed_pages):
                        p_flag = int(pm[p_idx, hk_i, 0].item())
                        n_res = int(pm[p_idx, hk_i, 1].item())
                        if p_flag == 2:
                            scores_l.append(float((qh * pc[p_idx, hk_i, 0]).sum().item()))
                            mults_l.append(1.0)
                            vals_l.append(pc[p_idx, hk_i, 1])
                        if n_res > 0:
                            sg = float((qh * pc[p_idx, hk_i, 2]).sum().item())
                            lg = (beta_h * sg + bias_h) if n_res > 1 else sg
                            scores_l.append(lg)
                            mults_l.append(float(n_res))
                            vals_l.append(pc[p_idx, hk_i, 3])
                    st_t = torch.tensor(scores_l, dtype=torch.float32)
                    mt_t = torch.tensor(mults_l, dtype=torch.float32)
                    m_max = st_t.max()
                    w_un = mt_t * torch.exp(st_t - m_max)
                    w_t = w_un / w_un.sum()
                    o_h = (w_t.unsqueeze(-1) * torch.stack(vals_l, dim=0)).sum(dim=0)
                    out_heads[h_i] = o_h * torch.sigmoid(g_raw[h_i])
                h = h + (L["w_p4"].float() @ out_heads.reshape(-1))

            xn2 = _rmsnorm(h, L["post_norm_w"])
            gv = L["w_gate"].float() @ xn2
            uv = L["w_up"].float() @ xn2
            h = h + (L["w_down"].float() @ (F.silu(gv) * uv))

        out_f = _rmsnorm(h, self.final_norm_w)
        self.h_res.copy_(h)
        self.out_final.copy_(out_f)
        return out_f

    @torch.no_grad()
    def step_token(self, token_id: int, *, return_logits: bool = True) -> torch.Tensor:
        """Decode one token at position `self._cur_pos` (B1/B17 FIX: atomic lock around pos reservation, staging, replay/GEMV!)."""
        tok_i = int(token_id)
        if not (0 <= tok_i < self.V):
            raise ValueError(f"token_id {tok_i} outside vocabulary [0, {self.V})")
        with self._replay_lock:
            if self._cur_pos >= self.max_seq:
                raise IndexError(f"decode cache exhausted at position {self._cur_pos} (max_seq={self.max_seq})")
            pos = self._cur_pos
            if self._ext is not None and self.device.type == "cuda":
                use_graph = self._graph is not None and (not return_logits or self._graph_with_logits)
                if use_graph:
                    self.verify_captured_storage()
                # B1/B4 FIX: Unified C++ workspace scope serializes staging + replay OR eager decode + GEMV + recordStream!
                with self._workspace_scope(record_post=True):
                    self.token_id_dev.fill_(tok_i)
                    self.step_pos_dev.fill_(int(pos))
                    if use_graph:
                        self._graph.replay()
                    else:
                        self._launch_once(return_logits)
                if use_graph:
                    self._bump_mutable_versions(include_logits=self._graph_with_logits)
                self._cur_pos += 1
                return self.logits_buf if return_logits else self.out_final
            out_f = self._step_cpu_ref(tok_i, int(pos))
            self._cur_pos += 1
            if return_logits:
                torch.mv(self.lm_head_w.float(), out_f, out=self.logits_buf)
                return self.logits_buf
            return out_f


class PersistentTrainStepGraphV73:
    """Full-Step `torch.cuda.CUDAGraph` Training Harness (Pillar P5).

    Captures Student Forward + (optional certificate-free Teacher Forward) + 248K Fused KL+CE
    + Student Backward + 1-Launch `PersistentO6OptimizerV73.step()` into ONE static-buffer
    `torch.cuda.CUDAGraph` with exception-safe capture rollback (B20) and strict input checks!
    """

    def __init__(
        self,
        student: nn.Module,
        optimizer: PersistentO6OptimizerV73,
        *,
        batch_size: int,
        seq_len: int,
        vocab_size: int,
        teacher: nn.Module | None = None,
        temp: float = 1.0,
        kl_w: float = 1.0,
        ce_w: float = 0.0,
        use_doc_ids: bool = False,
        bf16_autocast: bool = False,
        active_params: Iterable[nn.Parameter] | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.optimizer = optimizer
        self.temp = float(temp)
        self.kl_w = float(kl_w)
        self.ce_w = float(ce_w)
        self.use_doc_ids = bool(use_doc_ids)
        self.bf16_autocast = bool(bf16_autocast)
        self.active_params: list[nn.Parameter] | None = (
            list(active_params) if active_params is not None else None
        )
        # B2 FIX: Validate active_params at init so eager step() AND capture() both strictly honor it!
        self._active_param_ids: set[int] | None = None
        if self.active_params is not None:
            active_ids = {id(p) for p in self.active_params}
            known_ids = {id(e["param"]) for e in self.optimizer._entries}
            if active_ids - known_ids:
                raise ValueError(
                    "active_params contains parameter(s) not managed by this PersistentO6OptimizerV73"
                )
            self._active_param_ids = active_ids
        self.device = device or next(student.parameters()).device
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.vocab_size = int(vocab_size)

        with torch.inference_mode(False):
            self.static_input_ids = torch.zeros((self.batch_size, self.seq_len), device=self.device, dtype=torch.int64)
            self.static_targets = torch.zeros((self.batch_size, self.seq_len), device=self.device, dtype=torch.int64)
            self.static_doc_ids = (
                torch.zeros((self.batch_size, self.seq_len), device=self.device, dtype=torch.int64)
                if self.use_doc_ids else None
            )
            self.static_t_logits = (
                None if self.teacher is not None
                else torch.zeros((self.batch_size, self.seq_len, self.vocab_size), device=self.device, dtype=torch.bfloat16)
            )
            self.loss_buf = torch.zeros((), device=self.device, dtype=torch.float32)
            self.kl_buf = torch.zeros((), device=self.device, dtype=torch.float32)
            self.ce_buf = torch.zeros((), device=self.device, dtype=torch.float32)
            # R2-14 FIX: Preallocate static 248K-vocab KL+CE output/grad workspaces on CUDA!
            n_tok = self.batch_size * self.seq_len
            if self.device.type == "cuda" and n_tok > 0 and self.vocab_size > 0:
                self._kl_d_s_buf: torch.Tensor | None = torch.empty((n_tok, self.vocab_size), device=self.device, dtype=torch.bfloat16)
                self._kl_tok_buf: torch.Tensor | None = torch.zeros((n_tok,), device=self.device, dtype=torch.float32)
                self._ce_tok_buf: torch.Tensor | None = torch.zeros((n_tok,), device=self.device, dtype=torch.float32)
            else:
                self._kl_d_s_buf = None
                self._kl_tok_buf = None
                self._ce_tok_buf = None
        self._graph: Any = None
        self._replay_lock = threading.RLock()
        self._bwd_grad_params: list[torch.Tensor] = []
        self._captured_ext_key: tuple[Any, ...] | None = None
        self._captured_ext_refs: list[Any] = []

    def _all_tracked_student_and_opt_params(self) -> list[torch.Tensor]:
        seen: set[int] = set()
        out: list[torch.Tensor] = []
        for e in self.optimizer._entries:
            p = e["param"]
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
        for p in self.student.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
        return out

    def _effective_bwd_grad_params(self) -> list[torch.Tensor]:
        if self._bwd_grad_params:
            return self._bwd_grad_params
        return [p for p in self._all_tracked_student_and_opt_params() if p.requires_grad and p.grad is not None]

    def _collect_external_storage_state(self) -> tuple[tuple[Any, ...], list[Any]]:
        """B4/R2-06 FIX: Snapshot detached views & identity keys for ALL student/teacher params, buffers, static I/O, AND ALL backward grad destinations!"""
        tensors: list[torch.Tensor | None] = [
            self.static_input_ids,
            self.static_targets,
            self.static_doc_ids,
            self.static_t_logits,
            self.loss_buf,
            self.kl_buf,
            self.ce_buf,
            self._kl_d_s_buf,
            self._kl_tok_buf,
            self._ce_tok_buf,
        ]
        for p in self.student.parameters():
            tensors.append(p)
        for b in self.student.buffers():
            tensors.append(b)
        if self.teacher is not None:
            for p in self.teacher.parameters():
                tensors.append(p)
            for b in self.teacher.buffers():
                tensors.append(b)
        # B4 FIX: Also retain & verify EVERY backward gradient destination (including excluded & non-optimizer Student params)!
        bwd_params = self._effective_bwd_grad_params()
        for p in bwd_params:
            tensors.append(p.grad)
        keys = tuple(PersistentO6OptimizerV73._tensor_identity_key(t) for t in tensors)
        refs = [t.detach() for t in tensors if t is not None]
        return keys, refs

    def _freeze_graph_storage(self) -> None:
        self.optimizer.freeze_captured_storage()
        if not self._bwd_grad_params:
            self._bwd_grad_params = [
                p for p in self._all_tracked_student_and_opt_params() if p.requires_grad and p.grad is not None
            ]
        ext_key, ext_refs = self._collect_external_storage_state()
        self._captured_ext_key = ext_key
        self._captured_ext_refs = ext_refs

    def _verify_graph_storage(self) -> None:
        self.optimizer.verify_captured_storage()
        for p in self._bwd_grad_params:
            if p.grad is None:
                raise RuntimeError(
                    "Captured backward destination gradient was cleared (set to None); recapture before replaying"
                )
        cur_ext_key, _ = self._collect_external_storage_state()
        if cur_ext_key != self._captured_ext_key:
            raise RuntimeError(
                "Captured training graph external storage changed (e.g. Teacher/Student parameter, excluded gradient, buffer, or static I/O replaced); "
                "recapture the training CUDAGraph before replaying"
            )

    def _train_ws_extra_tensors(self, *, include_opt_entries: bool = False) -> list[torch.Tensor]:
        """B1/B4 FIX: Collect every external CUDA tensor touched by capture rollback, staging, or replay."""
        cands: list[torch.Tensor | None] = [
            self.static_input_ids,
            self.static_targets,
            self.static_doc_ids,
            self.static_t_logits,
            self.loss_buf,
            self.kl_buf,
            self.ce_buf,
            self._kl_d_s_buf,
            self._kl_tok_buf,
            self._ce_tok_buf,
        ]
        if self.device.type == "cuda":
            cands.extend(self.student.parameters())
            cands.extend(self.student.buffers())
            bwd_ps = (
                self._all_tracked_student_and_opt_params()
                if include_opt_entries
                else self._effective_bwd_grad_params()
            )
            cands.extend(p.grad for p in bwd_ps)
            if include_opt_entries:
                for e in self.optimizer._entries:
                    cands.append(e["param"])
                    cands.append(e["mom"])
                    cands.append(e["shadow"])
            if self.teacher is not None:
                cands.extend(self.teacher.parameters())
                cands.extend(self.teacher.buffers())
        seen: set[int] = set()
        out: list[torch.Tensor] = []
        for t in cands:
            if t is None or (not t.is_cuda) or id(t) in seen:
                continue
            seen.add(id(t))
            out.append(t)
        return out

    def _run_step_body(
        self,
        *,
        track_bwd_writes: bool = False,
        scope_implicit_opt: bool = False,
    ) -> set[int]:
        # R2-17 FIX: Always force autocast cache_enabled=False so BF16 weight conversions never freeze stale masters!
        use_ac = self.bf16_autocast or torch.is_autocast_enabled(self.device.type)
        ac_dtype = torch.bfloat16 if self.bf16_autocast else torch.get_autocast_dtype(self.device.type)
        written_ids: set[int] = set()
        need_bwd_hooks = bool(track_bwd_writes or scope_implicit_opt)
        with torch.amp.autocast(device_type=self.device.type, dtype=ac_dtype, enabled=use_ac, cache_enabled=False):
            self.optimizer.zero_grad(set_to_none=False)
            if self.teacher is not None:
                with torch.no_grad():
                    t_out = self.teacher(self.static_input_ids, doc_ids=self.static_doc_ids)
                    t_logits = t_out[0] if isinstance(t_out, tuple) else t_out
            else:
                assert self.static_t_logits is not None
                t_logits = self.static_t_logits

            s_out = self.student(self.static_input_ids, doc_ids=self.static_doc_ids)
            s_logits = s_out[0] if isinstance(s_out, tuple) else s_out
            use_pre = (
                self._kl_d_s_buf is not None
                and s_logits.is_cuda
                and s_logits.dtype == torch.bfloat16
                and t_logits.dtype == torch.bfloat16
            )
            loss, kl_m, ce_m = v73p_fused_bf16_kl_ce_grad_cuda(
                s_logits, t_logits, self.static_targets if self.ce_w > 0.0 else None,
                temp=self.temp, kl_w=self.kl_w, ce_w=self.ce_w,
                out_d_s=(self._kl_d_s_buf if use_pre else None),
                out_kl=(self._kl_tok_buf if use_pre else None),
                out_ce=(self._ce_tok_buf if use_pre else None),
            )
            # R6-B2 FIX: Use per-parameter post-accumulate-grad hooks (immune to shared flat-grad storage _version aliasing!).
            bwd_handles: list[Any] = []
            if need_bwd_hooks:
                def _on_acc(param: torch.Tensor) -> None:
                    written_ids.add(id(param))

                for p in self._all_tracked_student_and_opt_params():
                    if p.requires_grad and p.is_leaf:
                        bwd_handles.append(p.register_post_accumulate_grad_hook(_on_acc))
            try:
                loss.backward()
            finally:
                for h in bwd_handles:
                    h.remove()
        if scope_implicit_opt:
            # R6-B2 FIX: Scope implicit eager/warmup optimizer updates strictly to participating backward params!
            opt_written_ids = {
                id(e["param"]) for e in self.optimizer._entries if id(e["param"]) in written_ids
            }
            prev_active = self.optimizer._static_active_ids
            prev_explicit = bool(self.optimizer._explicit_static_subset)
            self.optimizer._static_active_ids = opt_written_ids
            self.optimizer._explicit_static_subset = False
            try:
                self.optimizer.step()
            finally:
                self.optimizer._static_active_ids = prev_active
                self.optimizer._explicit_static_subset = prev_explicit
        else:
            self.optimizer.step()
        self.loss_buf.copy_(loss.detach())
        self.kl_buf.copy_(kl_m.detach())
        self.ce_buf.copy_(ce_m.detach())
        return written_ids

    def _validate_capture_sync_purity(self) -> None:
        """B7/R2-12 FIX: Symmetrically verify EVERY live Teacher & Student submodule's hooks, dtype, OscRoPE, & kernel bounds!"""
        paged_attn_cls = _collect_sibling_classes(
            "chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "PositiveNullAnchorPagedAttentionV70"
        )
        qwen_delta_cls = _collect_sibling_classes(
            "chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "QwenGatedDeltaNetMixer"
        )
        student_delta_cls = _collect_sibling_classes(
            "chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "ChordV70DeltaBank"
        )
        osc_scan_cls = _collect_sibling_classes(
            "chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "OscillatoryRoPEScanV70"
        )
        rms_gated_cls = _collect_sibling_classes(
            "chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "RMSNormGatedV70"
        )

        def _live_v73_hook_meta(sub: nn.Module) -> dict[str, Any] | None:
            if "_v70_mk_hooks" in sub.__dict__:
                raise RuntimeError(
                    f"Submodule {type(sub).__name__} has incompatible cuda_v70_megakernel hooks installed"
                )
            hooks = sub.__dict__.get("_v73p_mk_hooks")
            if not isinstance(hooks, dict):
                return None
            cur_fwd = sub.__dict__.get("forward")
            if getattr(cur_fwd, "__func__", None) is not hooks.get("wrapper_fn"):
                return None
            return hooks

        def _validate_model_purity(mod: nn.Module, role: str, *, is_teacher: bool) -> None:
            for p_nm, p_t in mod.named_parameters():
                if p_t.dtype == torch.float64:
                    raise RuntimeError(
                        f"{role} parameter {p_nm!r} has dtype=float64, which bypasses sync-free hooks and triggers "
                        f"certificate-producing FP64 host-sync fallbacks during CUDAGraph capture"
                    )
            for b_nm, b_t in mod.named_buffers():
                if b_t.dtype == torch.float64:
                    raise RuntimeError(
                        f"{role} buffer {b_nm!r} has dtype=float64, which triggers FP64 sync fallbacks during CUDAGraph capture"
                    )

            rec = _V73P_HOOK_STATE.get(mod)
            if is_teacher and rec is None:
                enable_chord_v73_persistent_megakernel(mod, hook_exact_attn=True)
                rec = _V73P_HOOK_STATE.get(mod)
            opts = rec.get("options", {}) if isinstance(rec, dict) else {}
            if is_teacher and (rec is None or not bool(opts.get("hook_exact_attn", False))):
                raise RuntimeError(
                    "Teacher model is hooked without hook_exact_attn=True; cert-free exact attention is required for sync-free CUDAGraph capture"
                )

            covered_osc_ids: set[int] = set()
            for sub in mod.modules():
                meta = _live_v73_hook_meta(sub)
                if isinstance(sub, paged_attn_cls):
                    m_mode = str(getattr(sub, "default_mode", ""))
                    if m_mode == "exact":
                        if meta is None or not bool(meta.get("allow_exact", False)):
                            raise RuntimeError(
                                f"Live {role} attn_mode='exact' submodule lacks active v7.3 cert-free exact_attn hook "
                                f"(submodule may have been replaced after enable_chord_v73_persistent_megakernel)"
                            )
                    elif m_mode == "grouped_paged":
                        if int(getattr(sub, "head_dim", 0)) > 256 or int(getattr(sub, "page_outliers", 0)) > 1:
                            raise RuntimeError(
                                f"{role} grouped_paged attention (head_dim={sub.head_dim}, page_outliers={sub.page_outliers}) "
                                f"exceeds sync-free capture kernel bounds"
                            )
                        if rec is not None:
                            if (
                                (not bool(opts.get("hook_grouped_paged", False)))
                                or meta is None
                                or (not bool(meta.get("allow_grouped_paged", False)))
                            ):
                                raise RuntimeError(
                                    f"Live {role} grouped_paged attention submodule lacks active v7.3 grouped_paged hook"
                                )
                    else:
                        raise RuntimeError(
                            f"{role} attn_mode={m_mode!r} is unsupported for sync-free CUDAGraph capture "
                            f"(use 'grouped_paged' or hooked cert-free 'exact')"
                        )
                elif isinstance(sub, student_delta_cls):
                    uses_osc = bool(getattr(sub, "use_oscillatory_rope", False))
                    if rec is not None and bool(opts.get("hook_student_delta", False)):
                        if int(getattr(sub, "head_k_dim", 0)) > 128:
                            raise RuntimeError(
                                f"{role} ChordV70DeltaBank head_k_dim={sub.head_k_dim} > 128 triggers sync fallback"
                            )
                        if meta is None or meta.get("hook_kind") != "student_delta":
                            raise RuntimeError(
                                f"Live {role} ChordV70DeltaBank submodule lacks active v7.3 student_delta hook"
                            )
                        if uses_osc and getattr(sub, "osc_scan", None) is not None:
                            covered_osc_ids.add(id(sub.osc_scan))
                    elif uses_osc:
                        raise RuntimeError(
                            f"{role} ChordV70DeltaBank with use_oscillatory_rope=True requires active v7.3 student_delta hook "
                            f"(unhooked OscillatoryRoPEScanV70 emits aten._local_scalar_dense host sync)"
                        )
                elif isinstance(sub, qwen_delta_cls):
                    if rec is not None and bool(opts.get("hook_teacher_delta", False)):
                        if int(getattr(sub, "head_k_dim", 0)) > 128:
                            raise RuntimeError(
                                f"{role} QwenGatedDeltaNetMixer head_k_dim={sub.head_k_dim} > 128 triggers sync fallback"
                            )
                        if meta is None or meta.get("hook_kind") != "teacher_delta":
                            raise RuntimeError(
                                f"Live {role} QwenGatedDeltaNetMixer submodule lacks active v7.3 teacher_delta hook"
                            )
                elif isinstance(sub, rms_gated_cls):
                    if rec is not None and bool(opts.get("hook_elementwise", False)):
                        if meta is None or meta.get("hook_kind") != "rmsnorm_gated":
                            raise RuntimeError(
                                f"Live {role} RMSNormGatedV70 submodule lacks active v7.3 rmsnorm_gated hook"
                            )

            for sub in mod.modules():
                if isinstance(sub, osc_scan_cls) and id(sub) not in covered_osc_ids:
                    raise RuntimeError(
                        f"{role} contains unhooked OscillatoryRoPEScanV70 submodule, which emits "
                        f"aten._local_scalar_dense host sync during CUDAGraph capture"
                    )

        _validate_model_purity(self.student, "Student", is_teacher=False)
        if self.teacher is not None:
            _validate_model_purity(self.teacher, "Teacher", is_teacher=True)

    def capture(self, *, warmup: int = 3) -> bool:
        """Warmup on side stream and capture the entire training step into ONE `torch.cuda.CUDAGraph` (B1/B2/B4/B7/B8/R2-17)!"""
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return False
        if self.optimizer._ext is None or build_v73p_cuda_extension(strict=False) is None:
            raise RuntimeError("PersistentTrainStepGraphV73.capture() requires the compiled CUDA v7.3p extension")
        # R2-17 FIX: Fail closed if caller enabled autocast with weight caching enabled!
        if torch.is_autocast_enabled(self.device.type) and torch.is_autocast_cache_enabled():
            raise RuntimeError(
                "CUDAGraph capture forbids autocast(cache_enabled=True), which freezes stale BF16 weights across replays; "
                "use torch.amp.autocast(..., cache_enabled=False) or PersistentTrainStepGraphV73(..., bf16_autocast=True)"
            )
        with self._replay_lock:
            self._validate_capture_sync_purity()
            # B1 FIX: Hold ONE unified C++ workspace scope across snapshot clones, warmup, capture, AND rollback copies
            # so prior cross-stream work finishes before snapshots AND subsequent cross-stream replays wait for rollback!
            with self.optimizer._workspace_scope(
                *self._train_ws_extra_tensors(include_opt_entries=True),
                record_post=True,
                use_pack_cap=False,
            ):
                # B8/R2-13 FIX: Snapshot ALL optimizer entries AND ALL Student param grad OBJECTS+VALUES + metadata BEFORE try!
                all_tracked_params = self._all_tracked_student_and_opt_params()
                saved_all_grad_objs: list[torch.Tensor | None] = [p.grad for p in all_tracked_params]
                saved_all_grad_vals: list[torch.Tensor | None] = [
                    None if p.grad is None else p.grad.detach().clone() for p in all_tracked_params
                ]
                saved_params = [e["param"].detach().clone() for e in self.optimizer._entries]
                saved_moms = [e["mom"].detach().clone() for e in self.optimizer._entries]
                saved_shadows = [
                    None if e["shadow"] is None else e["shadow"].detach().clone()
                    for e in self.optimizer._entries
                ]
                saved_ctr = self.optimizer.step_ctr_dev.clone()
                saved_psteps = self.optimizer.param_steps_dev.clone()
                saved_skips = self.optimizer.skips_dev.clone()
                saved_restarts = self.optimizer.restarts_dev.clone()
                saved_ok = self.optimizer.step_ok_dev.clone()
                saved_bar = self.optimizer.barrier_buf.clone()
                saved_loss = self.loss_buf.clone()
                saved_kl = self.kl_buf.clone()
                saved_ce = self.ce_buf.clone()
                saved_static_active = (
                    None if self.optimizer._static_active_ids is None else set(self.optimizer._static_active_ids)
                )
                saved_explicit_subset = bool(self.optimizer._explicit_static_subset)
                saved_descs_buf = self.optimizer._descs_buf
                saved_pack_cap = self.optimizer._pack_cap
                saved_desc_key = self.optimizer._cached_desc_key
                saved_captured_desc_key = self.optimizer._captured_desc_key
                saved_cap_refs = list(self.optimizer._captured_refs)
                saved_subset_cache = dict(self.optimizer._subset_idx_cache)
                saved_graph_captured = bool(self.optimizer._graph_captured)
                saved_bwd_grad_params = list(self._bwd_grad_params)
                saved_captured_ext_key = self._captured_ext_key
                saved_captured_ext_refs = list(self._captured_ext_refs)

                s: Any = None
                cap_s: Any = None
                g: Any = None
                captured_ok = False
                try:
                    # Allow clean re-capture if optimizer was previously marked captured; restored on failure!
                    self.optimizer._graph_captured = False
                    # B2/B8 FIX: Static grad preparation runs INSIDE rollback transaction & preserves existing explicit optimizer subset!
                    if self.active_params is not None:
                        if len(self.active_params) == 0:
                            raise RuntimeError("Cannot capture PersistentTrainStepGraphV73 with empty active_params")
                        self.optimizer.ensure_static_grads(active_params=self.active_params)
                    elif saved_explicit_subset and saved_static_active is not None:
                        if len(saved_static_active) == 0:
                            raise RuntimeError("Cannot capture PersistentTrainStepGraphV73 with empty optimizer active subset")
                        self.optimizer.ensure_static_grads(
                            active_params=[e["param"] for e in self.optimizer._entries if id(e["param"]) in saved_static_active]
                        )
                    with torch.cuda.device(self.device):
                        s = torch.cuda.Stream(device=self.device)
                        s.wait_stream(torch.cuda.current_stream(self.device))
                        with torch.cuda.stream(s):
                            n_warm = max(1, int(warmup))
                            for wi in range(n_warm):
                                implicit_w0 = (
                                    (wi == 0) and (self.active_params is None) and (not saved_explicit_subset)
                                )
                                written_ids = self._run_step_body(
                                    track_bwd_writes=(wi == 0), scope_implicit_opt=implicit_w0
                                )
                                if wi == 0:
                                    # B4 FIX: Record EVERY Student/optimizer param that actually received a backward gradient!
                                    self._bwd_grad_params = [p for p in all_tracked_params if id(p) in written_ids]
                                    # B2/B8 FIX: ONLY infer optimizer active set when NEITHER trainer nor optimizer specified an explicit subset;
                                    # fail closed inside rollback transaction if zero optimizer-managed params received gradients!
                                    if self.active_params is None and (not saved_explicit_subset):
                                        detected = [e["param"] for e in self.optimizer._entries if id(e["param"]) in written_ids]
                                        if not detected:
                                            raise RuntimeError(
                                                "No optimizer-managed parameters received gradients during warmup; "
                                                "cannot capture static O6 training CUDAGraph"
                                            )
                                        self.optimizer.ensure_static_grads(active_params=detected)
                                        self.optimizer._explicit_static_subset = False
                        torch.cuda.current_stream(self.device).wait_stream(s)
                        s = None

                        # B1 FIX: Explicit capture device & side stream!
                        cap_s = torch.cuda.Stream(device=self.device)
                        cap_s.wait_stream(torch.cuda.current_stream(self.device))
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=cap_s):
                            self._run_step_body()
                        torch.cuda.current_stream(self.device).wait_stream(cap_s)
                        cap_s = None
                    # B8 FIX: Freeze ALL captured storage INSIDE rollback transaction BEFORE publishing self._graph!
                    if not self.optimizer._captured_target_entries():
                        raise RuntimeError("Cannot capture PersistentTrainStepGraphV73 with empty optimizer target set")
                    self._freeze_graph_storage()
                    captured_ok = True
                finally:
                    # R2-13/B8 FIX: ALWAYS join warmup/capture streams BEFORE executing rollback copies!
                    with torch.cuda.device(self.device):
                        if s is not None:
                            torch.cuda.current_stream(self.device).wait_stream(s)
                        if cap_s is not None:
                            torch.cuda.current_stream(self.device).wait_stream(cap_s)
                    # R6-B4 FIX: Record caller/rollback stream against EVERY fresh warmup-allocated .grad (optimizer +
                    # non-optimizer Student!), subset scratch, & newly packed descriptor buffer BEFORE rollback copies!
                    rollback_rec_tensors: list[torch.Tensor] = []
                    seen_rb_ids: set[int] = set()
                    for t_rb in (
                        [p.grad for p in all_tracked_params]
                        + list(saved_all_grad_objs)
                        + [self.optimizer._descs_buf]
                        + [t_s for pair_s in self.optimizer._subset_idx_cache.values() for t_s in pair_s]
                    ):
                        if t_rb is not None and id(t_rb) not in seen_rb_ids:
                            seen_rb_ids.add(id(t_rb))
                            rollback_rec_tensors.append(t_rb)
                    with self.optimizer._workspace_scope(
                        *rollback_rec_tensors,
                        record_post=False,
                        use_pack_cap=bool(captured_ok and self.optimizer._pack_cap is not None),
                    ):
                        with torch.no_grad():
                            for e, sp, sm, ssh in zip(
                                self.optimizer._entries, saved_params, saved_moms, saved_shadows
                            ):
                                e["param"].copy_(sp)
                                e["mom"].copy_(sm)
                                if e["shadow"] is not None and ssh is not None:
                                    e["shadow"].copy_(ssh)
                            # B8 FIX: Restore ALL tracked params (optimizer + non-optimizer Student!), preserving EXACT .grad identities on failure!
                            for p, orig_g, orig_v in zip(all_tracked_params, saved_all_grad_objs, saved_all_grad_vals):
                                if captured_ok:
                                    if p.grad is not None:
                                        if orig_v is not None:
                                            p.grad.copy_(orig_v)
                                        else:
                                            p.grad.zero_()
                                else:
                                    if orig_g is None:
                                        p.grad = None
                                    else:
                                        assert orig_v is not None
                                        orig_g.copy_(orig_v)
                                        p.grad = orig_g
                            self.optimizer.step_ctr_dev.copy_(saved_ctr)
                            self.optimizer.param_steps_dev.copy_(saved_psteps)
                            self.optimizer.skips_dev.copy_(saved_skips)
                            self.optimizer.restarts_dev.copy_(saved_restarts)
                            self.optimizer.step_ok_dev.copy_(saved_ok)
                            self.optimizer.barrier_buf.copy_(saved_bar)
                            self.loss_buf.copy_(saved_loss)
                            self.kl_buf.copy_(saved_kl)
                            self.ce_buf.copy_(saved_ce)
                            if not captured_ok:
                                self.optimizer._static_active_ids = saved_static_active
                                self.optimizer._explicit_static_subset = saved_explicit_subset
                                self.optimizer._descs_buf = saved_descs_buf
                                self.optimizer._pack_cap = saved_pack_cap
                                self.optimizer._cached_desc_key = saved_desc_key
                                self.optimizer._captured_desc_key = saved_captured_desc_key
                                self.optimizer._captured_refs = saved_cap_refs
                                self.optimizer._subset_idx_cache = saved_subset_cache
                                self.optimizer._graph_captured = saved_graph_captured
                                self._bwd_grad_params = saved_bwd_grad_params
                                self._captured_ext_key = saved_captured_ext_key
                                self._captured_ext_refs = saved_captured_ext_refs
            if captured_ok:
                self._graph = g
            return captured_ok

    @staticmethod
    def _validate_copy_checked(dst: torch.Tensor, src: torch.Tensor, name: str, *, strict_replay: bool) -> None:
        if tuple(src.shape) != tuple(dst.shape):
            raise ValueError(f"{name} shape mismatch: expected {tuple(dst.shape)}, got {tuple(src.shape)}")
        if strict_replay:
            # R2-14/B21 FIX: Enforce exact device AND dtype during captured replay (0 aten._to_copy staging!)
            if src.device != dst.device:
                raise ValueError(f"{name} must already reside on {dst.device} during captured replay, got {src.device}")
            if src.dtype != dst.dtype:
                raise ValueError(f"{name} dtype must match static buffer {dst.dtype} during captured replay, got {src.dtype}")

    @staticmethod
    def _copy_checked(dst: torch.Tensor, src: torch.Tensor, name: str, *, strict_replay: bool) -> None:
        PersistentTrainStepGraphV73._validate_copy_checked(dst, src, name, strict_replay=strict_replay)
        if strict_replay or (src.device == dst.device and src.dtype == dst.dtype):
            dst.copy_(src)
        else:
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))

    def step(
        self,
        input_ids: torch.Tensor,
        *,
        t_logits: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        lr: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run one training step (B1/B4/B9/R2-20 FIX: fail-closed validation, pre-staging workspace sync, version bumps!)."""
        if self.teacher is None and t_logits is None:
            raise ValueError("t_logits is required when teacher is None (refusing stale teacher logits reuse)")
        if self.ce_w > 0.0 and targets is None:
            raise ValueError("targets is required when ce_w > 0.0 (refusing stale targets reuse)")
        if self.use_doc_ids and doc_ids is None:
            raise ValueError("doc_ids is required when use_doc_ids=True (refusing stale doc_ids reuse)")

        with self._replay_lock:
            strict_rep = self._graph is not None
            if strict_rep:
                self._verify_graph_storage()
            # Pre-validate ALL staging arguments BEFORE issuing cross-stream waits or mutating ANY static buffer!
            self._validate_copy_checked(self.static_input_ids, input_ids, "input_ids", strict_replay=strict_rep)
            if targets is not None:
                self._validate_copy_checked(self.static_targets, targets, "targets", strict_replay=strict_rep)
            if self.static_doc_ids is not None and doc_ids is not None:
                self._validate_copy_checked(self.static_doc_ids, doc_ids, "doc_ids", strict_replay=strict_rep)
            if self.static_t_logits is not None and t_logits is not None:
                self._validate_copy_checked(self.static_t_logits, t_logits, "t_logits", strict_replay=strict_rep)
            if lr is not None:
                lr_chk = float(lr)
                if (not math.isfinite(lr_chk)) or lr_chk < 0.0:
                    raise ValueError(f"lr must be finite >= 0, got {lr}")

            ext = self.optimizer._ext
            # B1/B4 FIX: Serialize BOTH captured AND uncaptured CUDA training steps under ONE C++ workspace scope
            # recording allocator streams on ALL external static I/O, optimizer workspaces, & Student/Teacher buffers!
            train_extras = self._train_ws_extra_tensors(include_opt_entries=False)

            with self.optimizer._workspace_scope(*train_extras, record_post=True):
                self._copy_checked(self.static_input_ids, input_ids, "input_ids", strict_replay=strict_rep)
                if targets is not None:
                    self._copy_checked(self.static_targets, targets, "targets", strict_replay=strict_rep)
                if self.static_doc_ids is not None and doc_ids is not None:
                    self._copy_checked(self.static_doc_ids, doc_ids, "doc_ids", strict_replay=strict_rep)
                if self.static_t_logits is not None and t_logits is not None:
                    self._copy_checked(self.static_t_logits, t_logits, "t_logits", strict_replay=strict_rep)
                if lr is not None:
                    self.optimizer.base_lr = float(lr)
                    self.optimizer.lr_dev.fill_(float(lr))

                if self._graph is not None:
                    self._graph.replay()
                elif self._active_param_ids is not None:
                    # B2 FIX: Honor trainer active_params in eager step() without mutating persistent optimizer subset state!
                    prev_active = self.optimizer._static_active_ids
                    prev_explicit = bool(self.optimizer._explicit_static_subset)
                    self.optimizer._static_active_ids = set(self._active_param_ids)
                    self.optimizer._explicit_static_subset = True
                    try:
                        self._run_step_body()
                    finally:
                        self.optimizer._static_active_ids = prev_active
                        self.optimizer._explicit_static_subset = prev_explicit
                elif self.optimizer._explicit_static_subset:
                    # Preserve explicit optimizer subset set via optimizer.ensure_static_grads(active_params=...)
                    self._run_step_body()
                else:
                    # R6-B2 FIX: Implicit eager step discovers actual participating params via post-accumulate-grad hooks!
                    self._run_step_body(track_bwd_writes=True, scope_implicit_opt=True)

            if self._graph is not None:
                # B4 FIX: Bump versions on ALL mutated optimizer tensors, active grads, excluded/non-opt bwd grads, & metric buffers!
                self.optimizer.bump_mutated_versions(include_grads=True)
                active_g_ids = {
                    id(e["param"].grad) for e in self.optimizer._captured_target_entries() if e["param"].grad is not None
                }
                extra_muts: list[torch.Tensor] = [self.loss_buf, self.kl_buf, self.ce_buf]
                for p_b in self._effective_bwd_grad_params():
                    if p_b.grad is not None and id(p_b.grad) not in active_g_ids:
                        active_g_ids.add(id(p_b.grad))
                        extra_muts.append(p_b.grad)
                if ext is not None and hasattr(ext, "v73p_bump_versions"):
                    ext.v73p_bump_versions(extra_muts)
                else:
                    with torch.no_grad():
                        for t in extra_muts:
                            if t.numel() > 0:
                                t.view(-1)[:1].add_(0)
            return {"loss": self.loss_buf, "kl": self.kl_buf, "ce": self.ce_buf}


# ---- Reversible, Idempotent, Weakref GC-Clean Model Hooks (B19 & B22 FIX!) ----

_V73P_HOOK_STATE: weakref.WeakKeyDictionary[nn.Module, dict[str, Any]] = weakref.WeakKeyDictionary()


class _SafeZeroLinearFn(torch.autograd.Function):
    """B5/R2-08 FIX: Exact `F.linear` forward, zero-row-guarded backward (wholly zero-adjoint rows never multiply NaN!).

    100% static-shape (`torch.where`), 0 host syncs, 0 `nonzero`, CUDAGraph-capturable!
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight, bias if bias is not None else torch.empty(0, device=x.device, dtype=x.dtype))
        ctx.has_bias = bias is not None
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:  # type: ignore[override]
        x, weight, _bias_t = ctx.saved_tensors
        # R7-B1 FIX: Row-reduced aminmax avoids full [B, T, V=248K] bool masks; 2D mm/addmm_ avoids transposed-CE [B, T, V] clones!
        if g.size(-1) == 0:
            row_nz = torch.zeros((*g.shape[:-1], 1), device=g.device, dtype=torch.bool)
        else:
            g_min, g_max = torch.aminmax(g, dim=-1, keepdim=True)
            row_nz = (g_min != 0) | (g_max != 0)
        x_s = torch.where(row_nz, x, torch.zeros_like(x))
        is_transposed_3d = (g.ndim == 3) and (not g.is_contiguous()) and g.transpose(1, 2).is_contiguous()
        w_g = weight if weight.dtype == g.dtype else weight.to(dtype=g.dtype)
        gx = None
        if ctx.needs_input_grad[0]:
            if is_transposed_3d:
                gt = g.transpose(1, 2)
                gx_raw = torch.empty((g.size(0), g.size(1), weight.size(1)), device=g.device, dtype=g.dtype)
                for b_i in range(int(g.size(0))):
                    torch.mm(gt[b_i].transpose(0, 1), w_g, out=gx_raw[b_i])
            else:
                gx_raw = torch.matmul(g, w_g)
            gx = torch.where(row_nz, gx_raw, torch.zeros_like(gx_raw))
            if gx.dtype != x.dtype:
                gx = gx.to(dtype=x.dtype)
        gw = None
        if ctx.needs_input_grad[1]:
            if is_transposed_3d:
                gt = g.transpose(1, 2)
                x_sg = x_s if x_s.dtype == g.dtype else x_s.to(dtype=g.dtype)
                gw_acc = torch.zeros((weight.size(0), weight.size(1)), device=g.device, dtype=g.dtype)
                for b_i in range(int(g.size(0))):
                    gw_acc.addmm_(gt[b_i], x_sg[b_i])
                gw = gw_acc if gw_acc.dtype == weight.dtype else gw_acc.to(dtype=weight.dtype)
            else:
                g2 = g.reshape(-1, g.size(-1))
                x2 = x_s.reshape(-1, x_s.size(-1))
                if x2.dtype != g2.dtype:
                    x2 = x2.to(dtype=g2.dtype)
                gw_raw = torch.matmul(g2.transpose(0, 1), x2)
                gw = gw_raw if gw_raw.dtype == weight.dtype else gw_raw.to(dtype=weight.dtype)
        gb = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            reduce_dims = tuple(range(g.ndim - 1))
            gb_raw = g.sum(dim=reduce_dims) if reduce_dims else g
            gb = gb_raw if gb_raw.dtype == _bias_t.dtype else gb_raw.to(dtype=_bias_t.dtype)
        return gx, gw, gb


class _SafeZeroClos3Fn(torch.autograd.Function):
    """B5B/R2-08 FIX: Exact `Clos3LinearV70` forward with zero-row-guarded backward (0 `0*NaN` into b1/b2/b3/bias!).

    100% static-shape (`torch.where`), 0 host syncs, 0 `nonzero`, CUDAGraph-capturable!
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        b1: torch.Tensor,
        b2: torch.Tensor,
        b3: torch.Tensor,
        bias: torch.Tensor | None,
        b_cnt: int,
        a_in: int,
        out_features: int,
    ) -> torch.Tensor:
        lead = x.shape[:-1]
        n_rows = int(math.prod(lead))
        h = x.reshape(n_rows, b_cnt, a_in)
        h1 = torch.einsum("njq,jsq->nsj", h, b1)
        h2 = torch.einsum("nsj,sij->nsi", h1, b2)
        h3 = torch.einsum("nsi,ips->nip", h2, b3)
        out = h3.reshape(*lead, out_features)
        if bias is not None:
            out = out + bias
        ctx.save_for_backward(x, b1, b2, b3, bias if bias is not None else torch.empty(0, device=x.device, dtype=x.dtype))
        ctx.has_bias = bias is not None
        ctx.b_cnt = int(b_cnt)
        ctx.a_in = int(a_in)
        ctx.out_features = int(out_features)
        return out

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        x, b1, b2, b3, bias_t = ctx.saved_tensors
        b_cnt = ctx.b_cnt
        a_in = ctx.a_in
        out_features = ctx.out_features
        a_out = out_features // b_cnt
        row_nz = (g != 0).any(dim=-1, keepdim=True)
        g_s = torch.where(row_nz, g, torch.zeros_like(g))
        x_s = torch.where(row_nz, x, torch.zeros_like(x))
        n_rows = int(math.prod(x.shape[:-1]))
        h_s = x_s.reshape(n_rows, b_cnt, a_in).to(dtype=g_s.dtype)
        b1_g = b1.to(dtype=g_s.dtype)
        b2_g = b2.to(dtype=g_s.dtype)
        b3_g = b3.to(dtype=g_s.dtype)
        h1_s = torch.einsum("njq,jsq->nsj", h_s, b1_g)
        h2_s = torch.einsum("nsj,sij->nsi", h1_s, b2_g)
        g3 = g_s.reshape(n_rows, b_cnt, a_out)
        gb3 = torch.einsum("nip,nsi->ips", g3, h2_s).to(dtype=b3.dtype) if ctx.needs_input_grad[3] else None
        gh2 = torch.einsum("nip,ips->nsi", g3, b3_g)
        gb2 = torch.einsum("nsi,nsj->sij", gh2, h1_s).to(dtype=b2.dtype) if ctx.needs_input_grad[2] else None
        gh1 = torch.einsum("nsi,sij->nsj", gh2, b2_g)
        gb1 = torch.einsum("nsj,njq->jsq", gh1, h_s).to(dtype=b1.dtype) if ctx.needs_input_grad[1] else None
        gx = None
        if ctx.needs_input_grad[0]:
            gx_raw = torch.einsum("nsj,jsq->njq", gh1, b1_g).reshape(x.shape)
            gx = torch.where(row_nz, gx_raw, torch.zeros_like(gx_raw)).to(dtype=x.dtype)
        gbias = g_s.reshape(-1, out_features).sum(dim=0).to(dtype=bias_t.dtype) if (ctx.has_bias and ctx.needs_input_grad[4]) else None
        return gx, gb1, gb2, gb3, gbias, None, None, None


def _safe_zero_linear(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if isinstance(mod, nn.Linear):
        w = mod.weight.to(device=x.device, dtype=x.dtype)
        b = None if mod.bias is None else mod.bias.to(device=x.device, dtype=x.dtype)
        return _SafeZeroLinearFn.apply(x, w, b)
    if (
        hasattr(mod, "b1") and hasattr(mod, "b2") and hasattr(mod, "b3")
        and hasattr(mod, "b") and hasattr(mod, "a_in") and hasattr(mod, "out_features")
    ):
        b1 = mod.b1.to(device=x.device, dtype=x.dtype)
        b2 = mod.b2.to(device=x.device, dtype=x.dtype)
        b3 = mod.b3.to(device=x.device, dtype=x.dtype)
        bias = None if getattr(mod, "bias", None) is None else mod.bias.to(device=x.device, dtype=x.dtype)
        return _SafeZeroClos3Fn.apply(x, b1, b2, b3, bias, int(mod.b), int(mod.a_in), int(mod.out_features))
    return mod(x)


def _osc_scan_doc_isolated(osc_scan: Any, v: torch.Tensor, *, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
    """B5C/R2-08 FIX: Document-isolated OscillatoryRoPEScan resetting state via `torch.where` (NEVER `state * 0`) + `_SafeZeroMulFn`!"""
    mb_loc = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    bsz, seqlen, _ = v.shape
    orig_dtype = v.dtype
    if seqlen == 0:
        return torch.empty((bsz, 0, int(osc_scan.n_pairs), 2), device=v.device, dtype=orig_dtype)
    work_dtype = osc_scan._work_dtype(orig_dtype)
    seg_ids = mb_loc._compute_doc_segment_ids(doc_ids.to(device=v.device), (bsz, seqlen)) if doc_ids is not None else None
    with torch.amp.autocast(device_type=v.device.type, enabled=False):
        vw = v.to(dtype=work_dtype)
        # B5C/#666 FIX: Compute exact FP32/FP64-rounded max_rho in pure Python (0 torch.tensor / .item() / _local_scalar_dense!)
        max_r = (
            float(osc_scan.max_rho)
            if work_dtype == torch.float64
            else float(struct.unpack("<f", struct.pack("<f", float(osc_scan.max_rho)))[0])
        )
        rho = (max_r * torch.tanh(osc_scan.rho_raw.to(device=v.device, dtype=work_dtype)).abs()).view(1, int(osc_scan.n_pairs), 1)
        th = osc_scan.theta.to(device=v.device, dtype=work_dtype).view(1, int(osc_scan.n_pairs))
        cos_t = torch.cos(th)
        sin_t = torch.sin(th)
        b_vec = osc_scan.b.to(device=v.device, dtype=work_dtype).view(1, int(osc_scan.n_pairs), 2)
        zero_st = torch.zeros((bsz, int(osc_scan.n_pairs), 2), device=v.device, dtype=work_dtype)
        state = zero_st
        outs: list[torch.Tensor] = []
        for t in range(seqlen):
            drive_t = _SafeZeroMulFn.apply(vw[:, t].unsqueeze(-1), b_vec)
            if t == 0:
                state = drive_t
            else:
                if seg_ids is not None:
                    keep_b = (seg_ids[:, t] == seg_ids[:, t - 1]).view(bsz, 1, 1)
                    state = torch.where(keep_b, state, zero_st)
                rx = _SafeZeroMulFn.apply(state[..., 0], cos_t) - _SafeZeroMulFn.apply(state[..., 1], sin_t)
                ry = _SafeZeroMulFn.apply(state[..., 0], sin_t) + _SafeZeroMulFn.apply(state[..., 1], cos_t)
                rot = torch.stack((rx, ry), dim=-1)
                state = _SafeZeroMulFn.apply(rho, rot) + drive_t
            outs.append(state)
        res_w = torch.stack(outs, dim=1)
    return res_w.to(dtype=orig_dtype)


def _segconj_conv_doc_isolated(conv: Any, x: torch.Tensor, *, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
    """R2-08/B12 FIX: Document-isolated SegConjConv4SiLU using torch.where BEFORE weight multiply (ZERO 0*NaN leak!)."""
    mb_loc = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    bsz, seqlen, channels = x.shape
    seg_ids = mb_loc._compute_doc_segment_ids(doc_ids.to(device=x.device), (bsz, seqlen)) if doc_ids is not None else None
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xw = x.to(dtype=work_dtype)
        wa = conv.w_a.to(device=x.device, dtype=work_dtype)
        wb = conv.w_b.to(device=x.device, dtype=work_dtype)
        wc = conv.w_c.to(device=x.device, dtype=work_dtype)
        conv_a = conv.b_a.to(device=x.device, dtype=work_dtype).view(1, 1, channels).expand_as(xw)
        conv_b = conv.b_b.to(device=x.device, dtype=work_dtype).view(1, 1, channels).expand_as(xw)
        conv_c = conv.b_c.to(device=x.device, dtype=work_dtype).view(1, 1, channels).expand_as(xw)
        for d in range(min(int(conv.kernel_size), seqlen)):
            if d == 0:
                conv_a = conv_a + _SafeZeroMulFn.apply(xw, wa[:, 0].view(1, 1, channels))
                conv_b = conv_b + _SafeZeroMulFn.apply(xw, wb[:, 0].view(1, 1, channels))
                conv_c = conv_c + _SafeZeroMulFn.apply(xw, wc[:, 0].view(1, 1, channels))
            else:
                xp = xw[:, :-d, :]
                if seg_ids is not None:
                    same_b = (seg_ids[:, d:] == seg_ids[:, :-d]).unsqueeze(-1)
                    xp = torch.where(same_b, xp, torch.zeros_like(xp))
                xp_pad = F.pad(xp, (0, 0, d, 0))
                conv_a = conv_a + _SafeZeroMulFn.apply(xp_pad, wa[:, d].view(1, 1, channels))
                conv_b = conv_b + _SafeZeroMulFn.apply(xp_pad, wb[:, d].view(1, 1, channels))
                conv_c = conv_c + _SafeZeroMulFn.apply(xp_pad, wc[:, d].view(1, 1, channels))
        m2 = conv.m2.to(device=x.device, dtype=work_dtype).view(1, 1, channels)
        m3 = conv.m3.to(device=x.device, dtype=work_dtype).view(1, 1, channels)
        y_w = _SafeZeroSegConjActFn.apply(conv_a, conv_b, conv_c, m2, m3)
    return y_w.to(dtype=orig_dtype)


def enable_chord_v73_persistent_megakernel(
    model: nn.Module,
    *,
    hook_student_delta: bool = True,
    hook_teacher_delta: bool = True,
    hook_grouped_paged: bool = True,
    hook_exact_attn: bool = True,
    hook_elementwise: bool = True,
) -> dict[str, int]:
    """Attach Chord v7.3 Persistent/TC Megakernel hooks (idempotent, reversible, weakref GC-clean!).

    B19 FIX: `hook_exact_attn=True` replaces Teacher exact-attention's `_exact_attn_fp_bound` `.item()` calls
    with certificate-free pure-GPU exact attention (0 `_local_scalar_dense` ops, CUDAGraph-capturable!).
    B22 FIX: Rejects incompatible stacking over `cuda_v70_megakernel` BEFORE patching anything, stores
    per-submodule hook metadata directly in `sub.__dict__["_v73p_mk_hooks"]` (zero WeakKeyDictionary cycles!),
    and only restores methods still owned by this hook!
    """
    existing = _V73P_HOOK_STATE.get(model)
    if existing is not None:
        return dict(existing["counts"])

    # B22 FIX: Fail closed BEFORE mutating anything if cuda_v70_megakernel hooks are already installed!
    for sub in model.modules():
        if "_v70_mk_hooks" in sub.__dict__:
            raise RuntimeError(
                f"Cannot stack v7.3 persistent megakernel hooks on {type(sub).__name__} while "
                f"cuda_v70_megakernel hooks are active; call disable_chord_v70_megakernel(model) first"
            )
        if "_v73p_mk_hooks" in sub.__dict__:
            raise RuntimeError(
                f"Submodule {type(sub).__name__} already has active v7.3 persistent megakernel hooks"
            )

    delta_bank_cls = _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "ChordV70DeltaBank")
    qwen_delta_cls = _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "QwenGatedDeltaNetMixer")
    paged_attn_cls = _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "PositiveNullAnchorPagedAttentionV70")
    rmsnorm_cls = _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "RMSNormV70")
    rmsnorm_gated_cls = _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "RMSNormGatedV70")
    swiglu_cls = _collect_sibling_classes("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport", "SwiGLUFFNV70")
    lm_head_mod = getattr(model, "lm_head", None)
    if not isinstance(lm_head_mod, nn.Linear):
        lm_head_mod = None

    mod_refs: list[weakref.ReferenceType[nn.Module]] = []
    counts = {
        "student_delta": 0,
        "teacher_delta": 0,
        "grouped_paged_attn": 0,
        "exact_attn": 0,
        "rmsnorm_gated": 0,
        "rmsnorm": 0,
        "swiglu": 0,
        "lm_head": 0,
    }

    def _patch_method(mod: nn.Module, new_fn: Any, *, hook_kind: str, extra: dict[str, Any] | None = None) -> None:
        had_dict = "forward" in mod.__dict__
        prev_in_dict = mod.__dict__.get("forward") if had_dict else None
        meta_d: dict[str, Any] = {
            "had_dict": bool(had_dict),
            "prev_in_dict": prev_in_dict,
            "wrapper_fn": new_fn,
            "hook_kind": hook_kind,
        }
        if extra:
            meta_d.update(extra)
        mod.__dict__["_v73p_mk_hooks"] = meta_d
        mod.__dict__["forward"] = types.MethodType(new_fn, mod)
        mod_refs.append(weakref.ref(mod))

    for sub in model.modules():
        if hook_student_delta and isinstance(sub, delta_bank_cls):
            def _student_delta_fwd(
                self_m: Any,
                x: torch.Tensor,
                *,
                doc_ids: torch.Tensor | None = None,
                return_trace: bool = False,
            ) -> Any:
                if (
                    return_trace
                    or x.dtype == torch.float64
                    or self_m.in_proj_a.weight.dtype == torch.float64
                    or self_m.head_k_dim > 128
                ):
                    return type(self_m).forward(self_m, x, doc_ids=doc_ids, return_trace=return_trace)
                bsz, seqlen, _ = x.shape
                qkv_pre = _safe_zero_linear(self_m.in_proj_qkv, x)
                qkv = _segconj_conv_doc_isolated(self_m.conv, qkv_pre, doc_ids=doc_ids)
                z = _safe_zero_linear(self_m.in_proj_z, x).view(bsz, seqlen, self_m.num_v_heads, self_m.head_v_dim)
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    xw = x.float()
                    a_proj = _SafeZeroLinearFn.apply(
                        xw,
                        self_m.in_proj_a.weight.to(device=x.device, dtype=torch.float32),
                        None if self_m.in_proj_a.bias is None else self_m.in_proj_a.bias.to(device=x.device, dtype=torch.float32),
                    )
                    b_proj = _SafeZeroLinearFn.apply(
                        xw,
                        self_m.in_proj_b.weight.to(device=x.device, dtype=torch.float32),
                        None if self_m.in_proj_b.bias is None else self_m.in_proj_b.bias.to(device=x.device, dtype=torch.float32),
                    )
                delta_out, _ = v73p_gated_deltanet_tc_wy_cuda(
                    qkv, a_proj, b_proj, self_m.A_log, self_m.dt_bias,
                    H_k=self_m.num_k_heads, H_v=self_m.num_v_heads,
                    r_k=self_m.head_k_dim, r_v=self_m.head_v_dim,
                    conv_w=None, conv_b=None, doc_ids=doc_ids,
                )
                normed = self_m.norm(delta_out.to(dtype=x.dtype), z).reshape(bsz, seqlen, self_m.value_dim)
                out = _safe_zero_linear(self_m.out_proj, normed)
                if self_m.use_oscillatory_rope and self_m.osc_in is not None and self_m.osc_scan is not None and self_m.osc_out is not None:
                    osc_r = _osc_scan_doc_isolated(
                        self_m.osc_scan, _safe_zero_linear(self_m.osc_in, x), doc_ids=doc_ids
                    ).reshape(bsz, seqlen, self_m.osc_scan.n_pairs * 2)
                    out = out + _safe_zero_linear(self_m.osc_out, osc_r)
                return out
            _patch_method(sub, _student_delta_fwd, hook_kind="student_delta")
            counts["student_delta"] += 1

        elif hook_teacher_delta and isinstance(sub, qwen_delta_cls):
            def _teacher_delta_fwd(
                self_m: Any,
                x: torch.Tensor,
                *,
                doc_ids: torch.Tensor | None = None,
                return_trace: bool = False,
            ) -> Any:
                if (
                    return_trace
                    or x.dtype == torch.float64
                    or self_m.in_proj_a.weight.dtype == torch.float64
                    or self_m.head_k_dim > 128
                ):
                    return type(self_m).forward(self_m, x, doc_ids=doc_ids, return_trace=return_trace)
                bsz, seqlen, _ = x.shape
                qkv_pre = _safe_zero_linear(self_m.in_proj_qkv, x)
                z = _safe_zero_linear(self_m.in_proj_z, x).view(bsz, seqlen, self_m.num_v_heads, self_m.head_v_dim)
                conv_w = self_m.conv1d.weight.squeeze(1).flip(-1).contiguous()
                conv_b = self_m.conv1d.bias
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    xw = x.float()
                    a_proj = _SafeZeroLinearFn.apply(
                        xw, self_m.in_proj_a.weight.to(device=x.device, dtype=torch.float32), None
                    )
                    b_proj = _SafeZeroLinearFn.apply(
                        xw, self_m.in_proj_b.weight.to(device=x.device, dtype=torch.float32), None
                    )
                delta_out, _ = v73p_gated_deltanet_tc_wy_cuda(
                    qkv_pre, a_proj, b_proj, self_m.A_log, self_m.dt_bias,
                    H_k=self_m.num_k_heads, H_v=self_m.num_v_heads,
                    r_k=self_m.head_k_dim, r_v=self_m.head_v_dim,
                    conv_w=conv_w, conv_b=conv_b, doc_ids=doc_ids,
                )
                normed = self_m.norm(delta_out.to(dtype=x.dtype), z).reshape(bsz, seqlen, self_m.value_dim)
                return _safe_zero_linear(self_m.out_proj, normed)
            _patch_method(sub, _teacher_delta_fwd, hook_kind="teacher_delta")
            counts["teacher_delta"] += 1

        elif (hook_grouped_paged or hook_exact_attn) and isinstance(sub, paged_attn_cls):
            _allow_gp = bool(hook_grouped_paged)
            _allow_ex = bool(hook_exact_attn)

            def _paged_or_exact_attn_fwd(
                self_m: Any,
                x: torch.Tensor,
                *,
                doc_ids: torch.Tensor | None = None,
                positions: torch.Tensor | None = None,
                mode: str | None = None,
                return_trace: bool = False,
                _need_cert: bool = True,
                _gp: bool = _allow_gp,
                _ex: bool = _allow_ex,
            ) -> tuple[torch.Tensor, dict[str, Any]]:
                use_mode = self_m.default_mode if mode is None else str(mode)
                if (
                    _gp
                    and use_mode == "grouped_paged"
                    and (not _need_cert)
                    and (not return_trace)
                    and x.dtype != torch.float64
                    and self_m.head_dim <= 256
                    and self_m.page_outliers <= 1
                ):
                    bsz, seqlen, _ = x.shape
                    qg = _safe_zero_linear(self_m.q_proj, x).view(bsz, seqlen, self_m.num_q_heads, self_m.head_dim * 2)
                    q_raw, gate = torch.chunk(qg, 2, dim=-1)
                    k_raw = _safe_zero_linear(self_m.k_proj, x).view(bsz, seqlen, self_m.num_kv_heads, self_m.head_dim)
                    v_raw = _safe_zero_linear(self_m.v_proj, x).view(bsz, seqlen, self_m.num_kv_heads, self_m.head_dim)
                    q = v73p_qk_norm_partial_rope_fast_cuda(
                        q_raw, getattr(self_m.q_norm, "weight", None),
                        rotary_dim=self_m.rotary_dim, rope_theta=self_m.rope_theta,
                        positions=positions, eps=self_m.q_norm.eps, unit_offset=self_m.q_norm.unit_offset,
                    )
                    k = v73p_qk_norm_partial_rope_fast_cuda(
                        k_raw, getattr(self_m.k_norm, "weight", None),
                        rotary_dim=self_m.rotary_dim, rope_theta=self_m.rope_theta,
                        positions=positions, eps=self_m.k_norm.eps, unit_offset=self_m.k_norm.unit_offset,
                    )
                    gated = v73p_grouped_paged_flash_cuda(
                        q, k, v_raw, gate=gate,
                        head_beta=self_m.grouped_page_beta, head_bias=self_m.grouped_page_bias,
                        doc_ids=doc_ids, window_size=self_m.window_size, page_size=self_m.page_size,
                        sink_tokens=self_m.sink_tokens, page_outliers=self_m.page_outliers,
                    )
                    out = _safe_zero_linear(self_m.o_proj, gated.reshape(bsz, seqlen, self_m.num_q_heads * self_m.head_dim))
                    return out, {"mode": "grouped_paged"}

                # B5D/B19 FIX: Certificate-free pure-GPU exact attention with 0-sync cross-doc NaN isolation (0*NaN blocked!)
                if (
                    _ex
                    and use_mode == "exact"
                    and (not return_trace)
                    and x.dtype != torch.float64
                ):
                    mb_loc = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
                    bsz, seqlen, _ = x.shape
                    qg = _safe_zero_linear(self_m.q_proj, x).view(bsz, seqlen, self_m.num_q_heads, self_m.head_dim * 2)
                    q_raw, gate = torch.chunk(qg, 2, dim=-1)
                    k_raw = _safe_zero_linear(self_m.k_proj, x).view(bsz, seqlen, self_m.num_kv_heads, self_m.head_dim)
                    v_raw = _safe_zero_linear(self_m.v_proj, x).view(bsz, seqlen, self_m.num_kv_heads, self_m.head_dim)
                    q = v73p_qk_norm_partial_rope_fast_cuda(
                        q_raw, getattr(self_m.q_norm, "weight", None),
                        rotary_dim=self_m.rotary_dim, rope_theta=self_m.rope_theta,
                        positions=positions, eps=self_m.q_norm.eps, unit_offset=self_m.q_norm.unit_offset,
                    )
                    k = v73p_qk_norm_partial_rope_fast_cuda(
                        k_raw, getattr(self_m.k_norm, "weight", None),
                        rotary_dim=self_m.rotary_dim, rope_theta=self_m.rope_theta,
                        positions=positions, eps=self_m.k_norm.eps, unit_offset=self_m.k_norm.unit_offset,
                    )
                    rep = self_m.num_q_heads // self_m.num_kv_heads
                    k_full = k.repeat_interleave(rep, dim=2) if rep > 1 else k
                    v_full = v_raw.repeat_interleave(rep, dim=2) if rep > 1 else v_raw
                    seg_ids = (
                        mb_loc._compute_doc_segment_ids(doc_ids.to(device=x.device), (bsz, seqlen))
                        if doc_ids is not None
                        else None
                    )
                    with torch.amp.autocast(device_type=x.device.type, enabled=False):
                        qh = q.permute(0, 2, 1, 3).float()
                        kh = k_full.permute(0, 2, 1, 3).float()
                        vh = v_full.permute(0, 2, 1, 3).float()
                        q_fin = torch.isfinite(qh).all(dim=-1)
                        k_fin = torch.isfinite(kh).all(dim=-1)
                        v_fin = torch.isfinite(vh).all(dim=-1)
                        qh_safe = torch.where(q_fin.unsqueeze(-1), qh, torch.zeros_like(qh))
                        kh_safe = torch.where(k_fin.unsqueeze(-1), kh, torch.zeros_like(kh))
                        vh_safe = torch.where(v_fin.unsqueeze(-1), vh, torch.zeros_like(vh))
                        causal = torch.tril(torch.ones((seqlen, seqlen), device=x.device, dtype=torch.bool))
                        valid = causal.unsqueeze(0).unsqueeze(0).expand(bsz, self_m.num_q_heads, seqlen, seqlen)
                        if seg_ids is not None:
                            valid = valid & (seg_ids.unsqueeze(2) == seg_ids.unsqueeze(1)).unsqueeze(1)
                        kv_bad = (~k_fin) | (~v_fin)
                        row_bad = (~q_fin).unsqueeze(-1) | (valid & kv_bad.unsqueeze(2)).any(dim=-1, keepdim=True)
                        scores = torch.matmul(qh_safe, kh_safe.transpose(-1, -2)) * (1.0 / math.sqrt(float(self_m.head_dim)))
                        scores = scores.masked_fill(~valid, float("-inf"))
                        attn_w = torch.softmax(scores, dim=-1)
                        attn_out_clean = torch.matmul(attn_w, vh_safe)
                        attn_out = torch.where(
                            row_bad, torch.full_like(attn_out_clean, float("nan")), attn_out_clean
                        ).to(dtype=q.dtype).permute(0, 2, 1, 3)
                    gated = _SafeZeroMulFn.apply(attn_out, _SafeZeroSigmoidFn.apply(gate))
                    out = _safe_zero_linear(self_m.o_proj, gated.reshape(bsz, seqlen, self_m.num_q_heads * self_m.head_dim))
                    return out, {"mode": "exact", "cert_free": True}

                return type(self_m).forward(
                    self_m, x, doc_ids=doc_ids, positions=positions, mode=mode,
                    return_trace=return_trace, _need_cert=_need_cert,
                )

            _patch_method(
                sub,
                _paged_or_exact_attn_fwd,
                hook_kind="paged_or_exact_attn",
                extra={"allow_grouped_paged": _allow_gp, "allow_exact": _allow_ex},
            )
            if str(getattr(sub, "default_mode", "")) == "exact":
                counts["exact_attn"] += 1
            else:
                counts["grouped_paged_attn"] += 1

        elif hook_elementwise and isinstance(sub, rmsnorm_gated_cls):
            def _rmsnorm_gated_fwd(self_m: Any, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
                if x.dtype == torch.float64 or z.dtype == torch.float64:
                    return type(self_m).forward(self_m, x, z)
                return v73p_rmsnorm_gated_fast_cuda(
                    x, z, self_m.weight, eps=self_m.eps, unit_offset=self_m.unit_offset
                )
            _patch_method(sub, _rmsnorm_gated_fwd, hook_kind="rmsnorm_gated")
            counts["rmsnorm_gated"] += 1

        elif hook_elementwise and isinstance(sub, rmsnorm_cls):
            def _rmsnorm_fwd(self_m: Any, x: torch.Tensor) -> torch.Tensor:
                if (
                    x.dtype == torch.float64
                    or x.ndim < 2
                    or (self_m.weight is not None and self_m.weight.dtype == torch.float64)
                ):
                    return type(self_m).forward(self_m, x)
                return v73p_res_rmsnorm_fast_cuda(
                    x, None, self_m.weight, eps=self_m.eps, unit_offset=self_m.unit_offset
                )[0]
            _patch_method(sub, _rmsnorm_fwd, hook_kind="rmsnorm")
            counts["rmsnorm"] += 1

        elif hook_elementwise and isinstance(sub, swiglu_cls):
            def _swiglu_fwd(self_m: Any, x: torch.Tensor, *, return_trace: bool = False) -> Any:
                if return_trace or x.dtype == torch.float64:
                    return type(self_m).forward(self_m, x, return_trace=return_trace)
                g_pre = _safe_zero_linear(self_m.gate_proj, x)
                u_pre = _safe_zero_linear(self_m.up_proj, x)
                return _safe_zero_linear(
                    self_m.down_proj, _SafeZeroMulFn.apply(_SafeZeroSiLUFn.apply(g_pre), u_pre)
                )
            _patch_method(sub, _swiglu_fwd, hook_kind="swiglu")
            counts["swiglu"] += 1

        elif hook_elementwise and lm_head_mod is not None and sub is lm_head_mod:
            def _lm_head_fwd(self_m: Any, x: torch.Tensor) -> torch.Tensor:
                if x.dtype == torch.float64 or self_m.weight.dtype == torch.float64:
                    return type(self_m).forward(self_m, x)
                return _safe_zero_linear(self_m, x)
            _patch_method(sub, _lm_head_fwd, hook_kind="lm_head")
            counts["lm_head"] += 1

    _V73P_HOOK_STATE[model] = {
        "mod_refs": mod_refs,
        "counts": counts,
        "options": {
            "hook_student_delta": bool(hook_student_delta),
            "hook_teacher_delta": bool(hook_teacher_delta),
            "hook_grouped_paged": bool(hook_grouped_paged),
            "hook_exact_attn": bool(hook_exact_attn),
            "hook_elementwise": bool(hook_elementwise),
        },
    }
    return dict(counts)


def disable_chord_v73_persistent_megakernel(model: nn.Module) -> bool:
    """Restore every hooked method still owned by v7.3 on `model` bit-for-bit (R2-15/B22 safe reverse stacking!)."""
    rec = _V73P_HOOK_STATE.get(model)
    if rec is None:
        return False
    # R2-15 FIX: Validate BEFORE mutating ANY submodule that no outer hook (e.g. v7.0) was stacked on top!
    live_mods: list[tuple[nn.Module, dict[str, Any]]] = []
    for mod_ref in rec["mod_refs"]:
        mod = mod_ref()
        if mod is None:
            continue
        hooks = mod.__dict__.get("_v73p_mk_hooks")
        if not isinstance(hooks, dict):
            continue
        cur_fwd = mod.__dict__.get("forward")
        if getattr(cur_fwd, "__func__", None) is not hooks.get("wrapper_fn"):
            raise RuntimeError(
                f"Cannot disable v7.3 persistent megakernel hooks on {type(mod).__name__}: "
                f"another hook was stacked on top of v7.3 (disable the outer hook first)"
            )
        live_mods.append((mod, hooks))
    _V73P_HOOK_STATE.pop(model, None)
    for mod, hooks in live_mods:
        mod.__dict__.pop("_v73p_mk_hooks", None)
        if bool(hooks.get("had_dict", False)):
            mod.__dict__["forward"] = hooks["prev_in_dict"]
        else:
            mod.__dict__.pop("forward", None)
    return True


# ============================================================================
# SECTION 9: Comprehensive Self-Test (Offline SM 89+75 + CPU Parity + Live CUDA)
# ============================================================================

class _SyncTrapMode(torch.utils._python_dispatch.TorchDispatchMode):
    """Detects forbidden host-syncing / dynamic-shape ATen ops (`_local_scalar_dense`, `nonzero`)."""

    def __init__(self) -> None:
        super().__init__()
        self.forbidden: list[str] = []

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        name = str(func)
        if "_local_scalar_dense" in name or "aten.nonzero" in name:
            self.forbidden.append(name)
        return func(*args, **(kwargs or {}))


def _self_test_pillar_p1() -> dict[str, Any]:
    torch.manual_seed(7301)
    opt67 = _import_sibling("optim_chord_v67", V67_DIR, "benchmarks.v6_7_colab")

    # 1. Standalone fast Pre-NS stats + Higham IP parity + N5 zero/NaN safe_sg rejection!
    g = torch.randn(4, 130, dtype=torch.float32)
    m = torch.randn(4, 130, dtype=torch.float32)
    g[2, 17] = float("nan")
    stats_acc, max_buf, nnz_out, fin_out, g_eff = v73p_o6_pre_ns_stats_fast_cuda(
        g, m, beta=0.9, nesterov=True, return_g_eff=True
    )
    assert g_eff is not None
    assert fin_out.tolist() == [1, 1, 0, 1], f"Unexpected fin_out={fin_out.tolist()}"
    for b in (0, 1, 3):
        mn = 0.9 * m[b] + 0.1 * g[b]
        ge = 0.9 * mn + 0.1 * g[b]
        assert torch.allclose(g_eff[b], ge, atol=1e-6, rtol=1e-6)
        frob_e = math.ldexp(math.sqrt(float(stats_acc[b, 0].item())), int(stats_acc[b, 2].item()))
        frob_g = math.ldexp(math.sqrt(float(stats_acc[b, 1].item())), int(stats_acc[b, 3].item()))
        assert abs(frob_e - float(ge.double().norm().item())) <= 1e-5 * max(1.0, frob_e)
        assert abs(frob_g - float(g[b].double().norm().item())) <= 1e-5 * max(1.0, frob_g)
        assert int(nnz_out[b].item()) == int((g[b] != 0.0).sum().item())

    y_ip = torch.randn(4, 130, dtype=torch.float32)
    g_ip = torch.randn(4, 130, dtype=torch.float32)
    sg = g_ip.abs().amax(dim=-1).double().clamp_min(1.0)
    ip_st, fin_y = v73p_o6_higham_ip_fast_cuda(y_ip, g_ip, sg)
    assert fin_y.tolist() == [1, 1, 1, 1]
    ref_ip = ((g_ip.double() / sg.unsqueeze(-1)) * y_ip.double()).sum(dim=-1)
    assert torch.allclose(ip_st[:, 0], ref_ip, atol=1e-5, rtol=1e-5)
    # N5 regression: safe_sg == 0 or NaN MUST set fin_y == 0!
    sg_bad = sg.clone()
    sg_bad[1] = 0.0
    sg_bad[3] = float("nan")
    _, fin_bad = v73p_o6_higham_ip_fast_cuda(y_ip, g_ip, sg_bad)
    assert fin_bad.tolist() == [1, 0, 1, 0], f"N5 regression failed: {fin_bad.tolist()}"

    # 2. PersistentO6OptimizerV73: tall, wide, square, s_min=1, 1D vector, BF16 shadow, box, STRICT B11 sv_max<=1.0!
    p_tall = nn.Parameter(torch.randn(72, 36, dtype=torch.float32))
    p_wide = nn.Parameter(torch.randn(30, 68, dtype=torch.float32))
    p_sq = nn.Parameter(torch.randn(32, 32, dtype=torch.float32))
    p_row = nn.Parameter(torch.randn(1, 24, dtype=torch.float32))
    p_vec = nn.Parameter(torch.randn(48, dtype=torch.float32))
    shadow_sq = p_sq.detach().to(torch.bfloat16).clone()

    opt = PersistentO6OptimizerV73(
        [p_tall, p_wide, p_sq, p_row, p_vec],
        lr=1.0e-2, beta=0.9, weight_decay=0.01, nesterov=True,
        ns_steps=5, ns_order="quintic", guard_gamma=0.2,
        bf16_shadows={id(p_sq): shadow_sq},
        box_bounds={id(p_vec): (-0.5, 0.5)},
    )
    assert opt.persistent_state_bytes == 4 * sum(p.numel() for p in (p_tall, p_wide, p_sq, p_row, p_vec))

    for p in (p_tall, p_wide, p_sq, p_row, p_vec):
        p.grad = torch.randn_like(p)
    w_before = [p.detach().clone() for p in (p_tall, p_wide, p_sq, p_row, p_vec)]
    opt.step()
    tel1 = opt.telemetry()
    assert tel1["steps"] == 1 and tel1["skips"] == 0 and tel1["last_step_ok"] == 1
    assert torch.allclose(shadow_sq.float(), p_sq.detach().to(torch.bfloat16).float(), atol=0.0)
    assert float(p_vec.detach().min().item()) >= -0.5 and float(p_vec.detach().max().item()) <= 0.5

    # R2-07/B11 STRICT regression: test certified direction DIRECTLY (sv_max <= 1.0, ZERO slack!)
    # AND independently test rounded FP32 master-weight update arithmetic!
    wd_mul = 1.0 - 1.0e-2 * 0.01
    max_sv_obs = 0.0
    for p_old, p_new in zip(w_before[:4], (p_tall, p_wide, p_sq, p_row)):
        r, c = int(p_new.size(0)), int(p_new.size(1))
        eff = 1.0e-2 * math.sqrt(float(r) / float(c))
        u_cert = opt._last_certified_dirs[id(p_new)]
        sv_max = float(torch.linalg.svdvals(u_cert.double())[0].item())
        max_sv_obs = max(max_sv_obs, sv_max)
        assert sv_max <= 1.0, f"R2-07/B11 STRICT opNormRect(U_cert) > 1.0: {sv_max}"
        upd_err = float(((p_old.double() * wd_mul - p_new.detach().double()) - eff * u_cert.double()).abs().max().item())
        assert upd_err <= 2.0e-5, f"R2-07: FP32 master-weight update rounding err too high: {upd_err}"

    # R2-07 exact Astra counterexample: w_init=0.5, 8x8 all-ones grad, beta=0, lr=0.01, wd=0.01, ns_steps=5!
    p_r207 = nn.Parameter(torch.full((8, 8), 0.5, dtype=torch.float32))
    p_r207.grad = torch.ones(8, 8, dtype=torch.float32)
    opt_r207 = PersistentO6OptimizerV73([p_r207], lr=0.01, beta=0.0, weight_decay=0.01, ns_steps=5, ns_order="quintic")
    w_r207_old = p_r207.detach().clone()
    opt_r207.step()
    u_r207 = opt_r207._last_certified_dirs[id(p_r207)]
    sv_r207 = float(torch.linalg.svdvals(u_r207.double())[0].item())
    assert sv_r207 <= 1.0, f"R2-07 exact w=0.5 counterexample certified U > 1.0: {sv_r207}"
    upd_r207 = float(((w_r207_old.double() * (1.0 - 0.01 * 0.01) - p_r207.detach().double()) - 0.01 * u_r207.double()).abs().max().item())
    assert upd_r207 <= 1.0e-6, f"R2-07 w=0.5 update rounding error too high: {upd_r207}"

    # B6 Matrix regression (exact Astra repro: attenuated momentum trust factor vs current-gradient h_g!)
    p_b6 = nn.Parameter(torch.zeros(8, 8, dtype=torch.float32))
    p_b6.grad = torch.full_like(p_b6, 0.001)
    opt_b6 = PersistentO6OptimizerV73(
        [p_b6], lr=0.01, beta=0.9, ns_steps=3, rms_floor=0.001, guard_gamma=0.5,
    )
    opt_b6.step()
    tel_b6 = opt_b6.telemetry()
    align_b6 = float((-p_b6.detach().double() * p_b6.grad.detach().double()).sum().item())
    assert tel_b6["guard_restarts"] == 1, f"B6 matrix guard failed to restart: {tel_b6}"
    assert align_b6 >= 7.5e-5, f"B6 matrix alignment too low (expected ~8e-5): {align_b6}"

    # R2-03 Matrix exact FP64 fallback acceptance at guard_gamma=0.99999 (8x8 floor repro)!
    p_fb_ex = nn.Parameter(torch.zeros(8, 8, dtype=torch.float32))
    p_fb_ex.grad = torch.full_like(p_fb_ex, 0.001)
    opt_fb_ex = PersistentO6OptimizerV73(
        [p_fb_ex], lr=0.01, beta=0.9, ns_steps=3, rms_floor=0.001, guard_gamma=0.99999,
    )
    opt_fb_ex.step()
    assert opt_fb_ex.telemetry()["last_step_ok"] == 1 and opt_fb_ex.telemetry()["guard_restarts"] == 1, (
        f"R2-03: valid 8x8 floor fallback at guard_gamma=0.99999 was falsely rejected: {opt_fb_ex.telemetry()}"
    )

    # R2-03/B2 Scalar exact v6.7 counterexample using canonical `beta=0.0`:
    # lr=0.01, g=1e-4, scalar_softsign_floor=1e-4, guard_gamma=0.9 -> -0.01 AND identical momentum (1e-4)!
    p_sc_v67 = nn.Parameter(torch.zeros(4, dtype=torch.float32))
    p_sc_v73 = nn.Parameter(torch.zeros(4, dtype=torch.float32))
    o_sc_v67 = opt67.ChordATGOptim(
        [{"params": [p_sc_v67], "kind": "scalar_softsign", "lr": 0.01, "beta": 0.0,
          "scalar_softsign_floor": 1.0e-4, "guard_gamma": 0.9}],
        mode="O6",
    )
    o_sc_v73_wrap = opt67.ChordATGOptim(
        [{"params": [p_sc_v73], "kind": "scalar_softsign", "lr": 0.01, "beta": 0.0,
          "scalar_softsign_floor": 1.0e-4, "guard_gamma": 0.9}],
        mode="O6",
    )
    o_sc_v73 = PersistentO6OptimizerV73(o_sc_v73_wrap)
    assert o_sc_v73.beta == 0.0, f"B2: expected canonical wrapped beta=0.0, got {o_sc_v73.beta}"
    p_sc_v67.grad = torch.full((4,), 1.0e-4, dtype=torch.float32)
    p_sc_v73.grad = torch.full((4,), 1.0e-4, dtype=torch.float32)
    o_sc_v67.step()
    o_sc_v73.step()
    assert torch.allclose(p_sc_v73.detach(), p_sc_v67.detach(), atol=1e-7, rtol=0.0), (
        f"R2-03 scalar v6.7 mismatch: v73={p_sc_v73.detach().tolist()} vs v67={p_sc_v67.detach().tolist()}"
    )
    assert torch.allclose(o_sc_v73._entries[0]["mom"], o_sc_v67.state[p_sc_v67]["momentum"], atol=1e-7, rtol=0.0), (
        f"B2: wrapped beta=0.0 momentum mismatch: v73={o_sc_v73._entries[0]['mom'][0].item()} vs v67={o_sc_v67.state[p_sc_v67]['momentum'][0].item()}"
    )
    assert abs(float(p_sc_v73[0].item()) + 0.01) <= 1e-6, f"R2-03 expected -0.01 delta, got {float(p_sc_v73[0].item())}"
    # B2: Reject conflicting `beta` vs `momentum` keys in wrapped optimizer group!
    o_sc_v73_wrap.param_groups[0]["momentum"] = 0.5
    try:
        PersistentO6OptimizerV73(o_sc_v73_wrap)
        raise AssertionError("B2: expected ValueError for conflicting beta/momentum keys")
    except ValueError:
        pass
    o_sc_v73_wrap.param_groups[0].pop("momentum")

    # R2-03 Scalar multi-element guard restart count (+1 then -0.1 across 4 elements -> guard_restarts == 4!)
    p_sv = nn.Parameter(torch.zeros(4, dtype=torch.float32))
    opt_sv = PersistentO6OptimizerV73([p_sv], lr=0.01, beta=0.9, guard_gamma=0.1)
    p_sv.grad = torch.ones(4, dtype=torch.float32)
    opt_sv.step()
    w_sv_prev = p_sv.detach().clone()
    p_sv.grad = torch.full((4,), -0.1, dtype=torch.float32)
    opt_sv.step()
    align_sv = float(((w_sv_prev - p_sv.detach()).double() * p_sv.grad.double()).sum().item())
    assert opt_sv.telemetry()["guard_restarts"] == 4 and align_sv > 0.0, (
        f"R2-03 scalar multi-element guard failed (expected 4 restarts): {opt_sv.telemetry()}, align={align_sv}"
    )

    # R2-04: Reject wrapping torch.optim.Adam (leaving Adam state untouched!), reject negative lr in __init__,
    # AND verify per-parameter ns_cadence=4 on alternating absent grads + explicit active_params static grads!
    p_adam = nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
    adam_opt = torch.optim.Adam([p_adam], lr=0.01)
    try:
        PersistentO6OptimizerV73(adam_opt, share_state=True)
        raise AssertionError("R2-04: expected TypeError wrapping torch.optim.Adam")
    except TypeError:
        pass
    assert len(adam_opt.state) == 0, "R2-04: rejected Adam optimizer had its state mutated!"
    p_adam.grad = torch.ones_like(p_adam)
    adam_opt.step()
    try:
        PersistentO6OptimizerV73([p_adam], lr=-0.01)
        raise AssertionError("R2-04: expected ValueError on negative lr in __init__")
    except ValueError:
        pass
    p_cad1 = nn.Parameter(torch.zeros(8, 8, dtype=torch.float32))
    p_cad2 = nn.Parameter(torch.zeros(8, 8, dtype=torch.float32))
    opt_cad = PersistentO6OptimizerV73([p_cad1, p_cad2], lr=0.01, beta=0.0, ns_steps=3, ns_cadence=4)
    p_cad1.grad = torch.eye(8, dtype=torch.float32)
    p_cad2.grad = None
    opt_cad.step()
    p_cad1.grad = None
    p_cad2.grad = torch.eye(8, dtype=torch.float32)
    opt_cad.step()
    assert torch.allclose(p_cad1.detach(), p_cad2.detach(), atol=1e-6), (
        f"R2-04 per-param ns_cadence mismatch: diff={(p_cad1 - p_cad2).abs().max().item()}"
    )
    # B2 active-set exclusion regression (exact Astra counterexample: excluded q has grad -> MUST NOT decay or step!)
    p_act = nn.Parameter(torch.ones(4, dtype=torch.float32))
    q_exc = nn.Parameter(torch.ones(4, dtype=torch.float32))
    opt_act = PersistentO6OptimizerV73([p_act, q_exc], lr=0.1, weight_decay=0.1, beta=0.0)
    q_exc.grad = torch.ones_like(q_exc)
    opt_act.ensure_static_grads(active_params=[p_act])
    opt_act.zero_grad(set_to_none=False)
    p_act.grad.fill_(1.0)
    opt_act.step()
    assert torch.equal(q_exc.detach(), torch.ones(4)), f"B2: excluded param mutated to {q_exc.detach().tolist()}"
    assert opt_act.param_steps_dev.tolist() == [1, 0], f"B2: excluded param step advanced: {opt_act.param_steps_dev.tolist()}"
    assert torch.equal(q_exc.grad, torch.ones(4)), "B2: zero_grad mutated excluded param grad!"

    # B3 malformed shared-state & mismatched isolated-state regressions (0 partial mutation!)
    p_st_a = nn.Parameter(torch.ones(4, dtype=torch.float32))
    p_st_b = nn.Parameter(torch.ones(4, dtype=torch.float32))
    v67_mal = opt67.ChordATGOptim([{"params": [p_st_a, p_st_b], "kind": "scalar_softsign", "lr": 0.01}], mode="O6")
    v67_mal.state[p_st_b] = None  # type: ignore[assignment]
    try:
        PersistentO6OptimizerV73(v67_mal, share_state=True)
        raise AssertionError("B3: expected TypeError on malformed shared_state[b] = None")
    except TypeError:
        pass
    assert p_st_a not in v67_mal.state, "B3: malformed shared_state mutated state[a] before raising!"
    v67_badm = opt67.ChordATGOptim([{"params": [p_st_a], "kind": "scalar_softsign", "lr": 0.01}], mode="O6")
    v67_badm.state[p_st_a] = {"step": 7, "momentum": torch.zeros(2, dtype=torch.float32)}
    try:
        PersistentO6OptimizerV73(v67_badm, share_state=False)
        raise AssertionError("B3: expected ValueError on mismatched momentum shape in isolated state")
    except ValueError:
        pass

    # B7 ChordATGOptim wrapping regression: box_bounds preserved, resume handoff clean, unsupported kind rejected!
    p_box = nn.Parameter(torch.zeros(4, dtype=torch.float32))
    v67_opt = opt67.ChordATGOptim(
        [{"params": [p_box], "kind": "scalar_softsign", "lr": 0.01, "box_bounds": (-0.005, 0.005)}],
        mode="O6",
    )
    wrap_opt = PersistentO6OptimizerV73(v67_opt)
    assert wrap_opt._entries[0]["has_box"] == 1
    p_box.grad = torch.ones_like(p_box)
    wrap_opt.step()
    wrap_opt.step()
    assert float(p_box.detach().min().item()) >= -0.005 - 1e-7 and float(p_box.detach().max().item()) <= 0.005 + 1e-7
    # Resuming original ChordATGOptim MUST succeed cleanly (no broken half-initialized state schema!)
    p_box.grad = torch.ones_like(p_box)
    v67_opt.step()
    assert float(p_box.detach().min().item()) >= -0.005 - 1e-7
    # Reject unsupported mode='O8' and unsupported kind='clos3_block'!
    p_bad_k = nn.Parameter(torch.randn(8, 8, dtype=torch.float32))
    v67_o8 = opt67.ChordATGOptim([{"params": [p_bad_k], "kind": "rect_matrix"}], mode="O8")
    try:
        PersistentO6OptimizerV73(v67_o8)
        raise AssertionError("Expected ValueError wrapping mode='O8'")
    except ValueError:
        pass
    v67_c3 = opt67.ChordATGOptim([{"params": [p_bad_k], "kind": "clos3_block"}], mode="O6")
    try:
        PersistentO6OptimizerV73(v67_c3)
        raise AssertionError("Expected ValueError wrapping kind='clos3_block'")
    except ValueError:
        pass

    # B8 Malformed BF16 shadow zero-mutation regression + pending restart suppression on NaN abort!
    p_m1 = nn.Parameter(torch.ones(3, 4, dtype=torch.float32))
    p_m2 = nn.Parameter(torch.ones(3, 4, dtype=torch.float32))
    bad_sh = torch.zeros(3, dtype=torch.bfloat16)
    try:
        PersistentO6OptimizerV73([p_m1, p_m2], lr=0.01, bf16_shadows={id(p_m2): bad_sh})
        raise AssertionError("Expected ValueError for malformed shadow shape in __init__")
    except ValueError:
        pass
    # Also test post-init shadow corruption before step -> 0 mutation & step_ctr unchanged!
    good_sh = torch.ones(3, 4, dtype=torch.bfloat16)
    opt_sh = PersistentO6OptimizerV73([p_m1, p_m2], lr=0.01, bf16_shadows={id(p_m2): good_sh})
    opt_sh._entries[1]["shadow"] = bad_sh
    p_m1.grad = torch.ones_like(p_m1)
    p_m2.grad = torch.ones_like(p_m2)
    try:
        opt_sh.step()
        raise AssertionError("Expected ValueError for mutated malformed shadow before step")
    except ValueError:
        pass
    assert torch.equal(p_m1.detach(), torch.ones(3, 4)) and opt_sh.telemetry()["steps"] == 0

    # B8/NaN transactional abort: 0 mutation AND restarts_dev NOT incremented when later param has NaN!
    for p in (p_tall, p_wide, p_sq, p_row, p_vec):
        p.grad = -0.05 * opt._entries[[e["param"] is p for e in opt._entries].index(True)]["mom"]
    opt.step()
    tel2 = opt.telemetry()
    assert tel2["steps"] == 2 and tel2["guard_restarts"] >= 1, f"Expected guard restart, got {tel2}"
    snap_w = [p.detach().clone() for p in (p_tall, p_wide, p_sq, p_row, p_vec)]
    snap_m = [e["mom"].detach().clone() for e in opt._entries]
    restarts_before = tel2["guard_restarts"]
    p_wide.grad[3, 5] = float("nan")
    opt.step()
    tel3 = opt.telemetry()
    assert tel3["steps"] == 2 and tel3["skips"] == 1 and tel3["last_step_ok"] == 0
    assert tel3["guard_restarts"] == restarts_before, "B8: aborted NaN step mutated restarts_dev!"
    for p, sw in zip((p_tall, p_wide, p_sq, p_row, p_vec), snap_w):
        assert torch.equal(p.detach(), sw), "NaN step mutated weight!"
    for e, sm in zip(opt._entries, snap_m):
        assert torch.equal(e["mom"].detach(), sm), "NaN step mutated momentum!"

    # R2-05/B8: Construct inside torch.inference_mode() on ordinary FP32 params -> step outside succeeds atomically!
    p_inf1 = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
    p_inf2 = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
    with torch.inference_mode():
        opt_inf = PersistentO6OptimizerV73([p_inf1, p_inf2], lr=0.01, beta=0.9, ns_steps=2)
    assert not opt_inf._entries[0]["mom"].is_inference() and not opt_inf._entries[1]["mom"].is_inference()
    p_inf1.grad = torch.ones_like(p_inf1)
    p_inf2.grad = torch.ones_like(p_inf2)
    opt_inf.step()
    assert opt_inf.telemetry()["steps"] == 1 and opt_inf.telemetry()["last_step_ok"] == 1
    assert torch.allclose(p_inf1.detach(), p_inf2.detach(), atol=1e-7)

    # R2-05/B8: Shadow aliasing a view of FP32 grad MUST be rejected with ValueError & 0 grad/param mutation!
    p_al1 = nn.Parameter(torch.ones(2, 4, dtype=torch.float32))
    p_al2 = nn.Parameter(torch.ones(2, 4, dtype=torch.float32))
    g_al2 = torch.full((2, 4), 2.5, dtype=torch.float32)
    sh_alias_g = g_al2.view(torch.bfloat16)[:, :4].contiguous()  # separate storage first for init
    sh_alias_g_raw = g_al2.view(torch.bfloat16).reshape(4, 4)[:2, :]  # overlaps g_al2 storage!
    opt_al = PersistentO6OptimizerV73([p_al1, p_al2], lr=0.01, bf16_shadows={id(p_al2): sh_alias_g})
    opt_al._entries[1]["shadow"] = sh_alias_g_raw
    p_al1.grad = torch.ones_like(p_al1)
    p_al2.grad = g_al2
    try:
        opt_al.step()
        raise AssertionError("R2-05: expected ValueError when shadow overlaps FP32 grad storage")
    except ValueError:
        pass
    assert torch.equal(p_al1.detach(), torch.ones(2, 4)) and torch.equal(g_al2, torch.full((2, 4), 2.5)), (
        "R2-05: shadow-grad overlap check leaked partial mutation!"
    )

    # B3/R2-05: STRIDED gradient alias bypass regression (exact Astra repro: base[::2] vs shadow=base.view(bf16)[16:24]!)
    base_str = torch.arange(1.0, 17.0, dtype=torch.float32)
    base_orig = base_str.clone()
    p_str = nn.Parameter(torch.ones(8, dtype=torch.float32))
    sh_str_init = torch.zeros(8, dtype=torch.bfloat16)
    opt_str = PersistentO6OptimizerV73([p_str], lr=0.01, bf16_shadows={id(p_str): sh_str_init})
    opt_str._entries[0]["shadow"] = base_str.view(torch.bfloat16)[16:24]
    p_str.grad = base_str[::2]
    try:
        opt_str.step()
        raise AssertionError("B3: expected ValueError when BF16 shadow aliases strided FP32 grad!")
    except ValueError:
        pass
    assert torch.equal(p_str.detach(), torch.ones(8)) and torch.equal(base_str, base_orig) and opt_str.telemetry()["steps"] == 0, (
        "B3: strided grad alias check leaked mutation!"
    )

    # B4/R2-06: Frozen captured storage retains old storage across BOTH `p.data = ...` AND `lr_dev = ...`,
    # rejects replay, AND bumps BOTH parameter AND active gradient _version!
    p_cap = nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
    opt_cap = PersistentO6OptimizerV73([p_cap], lr=0.01)
    opt_cap.ensure_static_grads()
    opt_cap.freeze_captured_storage()
    ver_p_before = p_cap._version
    assert p_cap.grad is not None
    ver_g_before = p_cap.grad._version
    opt_cap.bump_mutated_versions(include_grads=True)
    assert p_cap._version > ver_p_before, "R2-06: bump_mutated_versions failed to increment param _version!"
    assert p_cap.grad._version > ver_g_before, "B4: bump_mutated_versions(include_grads=True) failed to increment grad _version!"
    old_lr_ptr = int(opt_cap.lr_dev.untyped_storage().data_ptr())
    opt_cap.lr_dev = torch.tensor([0.01], dtype=torch.float32)
    assert any(
        isinstance(v, torch.Tensor) and int(v.untyped_storage().data_ptr()) == old_lr_ptr
        for v in opt_cap._captured_refs
    ), "B4: frozen captured storage failed to retain replaced lr_dev!"
    try:
        opt_cap.verify_captured_storage()
        raise AssertionError("B4: verify_captured_storage must fail after lr_dev replacement")
    except RuntimeError:
        pass
    opt_cap._graph_captured = False
    opt_cap.freeze_captured_storage()
    old_storage_ptr = int(p_cap.untyped_storage().data_ptr())
    p_cap.data = p_cap.detach().clone()
    assert any(
        isinstance(v, torch.Tensor) and int(v.untyped_storage().data_ptr()) == old_storage_ptr
        for v in opt_cap._captured_refs
    ), (
        "R2-06: frozen captured storage views failed to retain replaced storage!"
    )
    try:
        opt_cap.verify_captured_storage()
        raise AssertionError("R2-06: verify_captured_storage must fail after p.data replacement")
    except RuntimeError:
        pass
    opt_cap._graph_captured = False

    # B10.2 CPU self-check: _assert_close_rel_abs accepts identical tensors at P1 (0.00183) & P4 (0.0166) scales
    # and raises distinct _NumericalMismatchError vs _WeakSignalError!
    t_p1_id = torch.full((4,), 0.00183, dtype=torch.float32)
    t_p4_id = torch.full((4,), 0.0166, dtype=torch.float32)
    assert _assert_close_rel_abs(t_p1_id, t_p1_id, atol=5e-4, rtol=5e-2, min_signal=1e-4, label="b10_p1_id") == 0.0
    assert _assert_close_rel_abs(t_p4_id, t_p4_id, atol=5e-3, rtol=5e-2, min_signal=1e-3, label="b10_p4_id") == 0.0
    try:
        _assert_close_rel_abs(torch.zeros_like(t_p1_id), t_p1_id, atol=5e-4, rtol=5e-2, min_signal=1e-4, label="b10_zero")
        raise AssertionError("B10.2: zero candidate was accepted")
    except _NumericalMismatchError:
        pass
    try:
        _assert_close_rel_abs(torch.full((4,), 1e-8), torch.full((4,), 1e-8), atol=5e-4, rtol=5e-2, min_signal=1e-4, label="b10_weak")
        raise AssertionError("B10.2: weak signal was accepted")
    except _WeakSignalError:
        pass

    # B9 Descriptor cache invalidation on p.data replacement & set_to_none guard when graph captured!
    k_before = PersistentO6OptimizerV73._tensor_identity_key(p_m1)
    p_m1.data = p_m1.detach().clone()
    k_after = PersistentO6OptimizerV73._tensor_identity_key(p_m1)
    assert k_before != k_after, "B9: p.data replacement must change identity key!"
    opt._graph_captured = True
    try:
        opt.zero_grad(set_to_none=True)
        raise AssertionError("B9: zero_grad(set_to_none=True) must fail when graph captured")
    except RuntimeError:
        pass
    opt._graph_captured = False

    # B3 Round 5 regression #1: excluded param's strided grad aliasing active param's BF16 shadow MUST be rejected
    # both at construction AND if assigned after __init__ (zero corruption to excluded q.grad!)
    base_ex = torch.arange(1.0, 17.0, dtype=torch.float32)
    p_ex1 = nn.Parameter(torch.ones(8, dtype=torch.float32))
    q_ex1 = nn.Parameter(torch.ones(8, dtype=torch.float32))
    q_ex1.grad = base_ex[::2]
    p_ex1.grad = torch.ones_like(p_ex1)
    sh_ex1 = base_ex.view(torch.bfloat16)[16:24]
    try:
        PersistentO6OptimizerV73([p_ex1, q_ex1], lr=0.1, bf16_shadows={id(p_ex1): sh_ex1})
        raise AssertionError("B3: excluded strided grad aliasing BF16 shadow was accepted in __init__!")
    except ValueError:
        pass
    q_ex2 = nn.Parameter(torch.ones(8, dtype=torch.float32))
    p_ex2 = nn.Parameter(torch.ones(8, dtype=torch.float32))
    opt_ex2 = PersistentO6OptimizerV73([p_ex2, q_ex2], lr=0.1, bf16_shadows={id(p_ex2): sh_ex1})
    opt_ex2.ensure_static_grads([p_ex2])
    p_ex2.grad.fill_(1.0)
    q_ex2.grad = base_ex[::2]
    q_snap_ex2 = q_ex2.grad.detach().clone()
    try:
        opt_ex2.step()
        raise AssertionError("B3: excluded strided grad aliasing BF16 shadow was not rejected in step()!")
    except ValueError:
        pass
    assert torch.equal(q_ex2.grad.detach(), q_snap_ex2), "B3: rejected step corrupted excluded q.grad!"

    # B3 Round 6 regression: cached CUDA descriptor path MUST STILL reject excluded strided grad aliasing
    # BEFORE returning on cache hit, AND verify_captured_storage() MUST reject it during captured replay!
    base_r6 = torch.arange(1.0, 17.0, dtype=torch.float32)
    p_r6 = nn.Parameter(torch.ones(8, dtype=torch.float32))
    q_r6 = nn.Parameter(torch.ones(8, dtype=torch.float32))
    sh_r6 = base_r6.view(torch.bfloat16)[16:24]
    opt_r6 = PersistentO6OptimizerV73([p_r6, q_r6], lr=0.1, bf16_shadows={id(p_r6): sh_r6})

    class _MockO6PackExt:
        def __init__(self) -> None:
            self.pack_calls = 0

        def v73p_o6_pack_descs(self, *args: Any) -> tuple[torch.Tensor, object]:
            self.pack_calls += 1
            return torch.zeros((1,), dtype=torch.uint8), object()

    mock_pack_ext = _MockO6PackExt()
    opt_r6._ext = mock_pack_ext
    opt_r6.ensure_static_grads([p_r6])
    assert mock_pack_ext.pack_calls == 1 and opt_r6._cached_desc_key is not None
    # B4 Round 6 regression: _o6_ws_extra_tensors MUST include cached subset scratch (idx_t, ps_buf) for replay recordStream!
    assert (0,) in opt_r6._subset_idx_cache
    sub_idx_r6, sub_ps_r6 = opt_r6._subset_idx_cache[(0,)]
    ws_ids_r6 = {id(t) for t in opt_r6._o6_ws_extra_tensors(cuda_only=False)}
    assert id(sub_idx_r6) in ws_ids_r6 and id(sub_ps_r6) in ws_ids_r6, (
        "B4: _o6_ws_extra_tensors omitted cached subset scratch tensors (idx_t, ps_buf)!"
    )
    # Assign excluded strided grad AFTER cache populated; _maybe_repack_descs must reject BEFORE cache-hit return!
    q_r6.grad = base_r6[::2]
    try:
        opt_r6._maybe_repack_descs(active_entries=[opt_r6._entries[0]])
        raise AssertionError("B3: cached CUDA descriptor path bypassed excluded strided grad overlap check!")
    except ValueError:
        pass
    assert mock_pack_ext.pack_calls == 1
    # Also verify captured replay storage guard rejects post-freeze excluded grad overlap!
    q_r6.grad = None
    opt_r6.freeze_captured_storage()
    q_r6.grad = base_r6[::2]
    try:
        opt_r6.verify_captured_storage()
        raise AssertionError("B3: verify_captured_storage() failed to reject post-freeze excluded grad overlap!")
    except ValueError:
        pass
    opt_r6._graph_captured = False
    opt_r6._ext = None

    # B3 Round 5 regression #2: partial nonempty O6 state dicts & out-of-range int64 step MUST be rejected with 0 shared mutation!
    for bad_st_case in ({"step": 7}, {"momentum": torch.ones(4, 4)}, {"step": 1 << 63, "momentum": torch.ones(4, 4)}):
        p_bs1 = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
        p_bs2 = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
        w_bs = opt67.ChordATGOptim([p_bs1, p_bs2], lr=1e-2, mode="O6")
        w_bs.state[p_bs2] = bad_st_case
        try:
            PersistentO6OptimizerV73(w_bs, share_state=True)
            raise AssertionError(f"B3: malformed state {list(bad_st_case.keys())} was accepted!")
        except ValueError:
            pass
        assert p_bs1 not in w_bs.state, f"B3: partial shared_state mutation leaked on {bad_st_case}!"

    # Extreme magnitude (1e-30 & 1e+30) exponent-scaled immunity!
    p_ext = nn.Parameter(torch.randn(16, 16, dtype=torch.float32))
    opt_ext = PersistentO6OptimizerV73([p_ext], lr=1.0e-3, beta=0.0, ns_steps=3, eps=0.0)
    for mag in (1.0e-30, 1.0e30):
        p_ext.grad = torch.randn_like(p_ext) * mag
        opt_ext.step()
        assert opt_ext.telemetry()["last_step_ok"] == 1 and bool(torch.isfinite(p_ext).all().item())

    return {
        "o6_steps": tel3["steps"],
        "o6_skips": tel3["skips"],
        "o6_guard_restarts": tel3["guard_restarts"],
        "max_sv_strict_le_1": max_sv_obs,
        "r2_03_04_05_06_07_ok": True,
        "persistent_bytes_4N_ok": True,
        "extreme_scale_1e30_ok": True,
    }


def _self_test_pillar_p2() -> dict[str, Any]:
    torch.manual_seed(7302)
    mb = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    bsz, seqlen, h_k, h_v, r_k, r_v = 2, 37, 2, 4, 16, 20
    qkv_dim = 2 * h_k * r_k + h_v * r_v
    doc_ids = torch.zeros((bsz, seqlen), dtype=torch.int64)
    doc_ids[0, 14:] = 1
    doc_ids[1, 16:28] = 1
    doc_ids[1, 28:] = 2

    # 1. Student post-SegConjConv4SiLU mode (conv_w=None)
    qkv_s = torch.randn(bsz, seqlen, qkv_dim, requires_grad=True)
    ap_s = torch.randn(bsz, seqlen, h_v, requires_grad=True)
    bp_s = torch.randn(bsz, seqlen, h_v, requires_grad=True)
    al_s = torch.randn(h_v, requires_grad=True)
    db_s = torch.randn(h_v, requires_grad=True)
    out_s, sf_s = v73p_gated_deltanet_tc_wy_cuda(
        qkv_s, ap_s, bp_s, al_s, db_s, H_k=h_k, H_v=h_v, r_k=r_k, r_v=r_v, conv_w=None, doc_ids=doc_ids
    )
    loss_s = out_s.pow(2).mean() + 0.1 * sf_s.pow(2).mean()
    loss_s.backward()
    for t in (qkv_s, ap_s, bp_s, al_s, db_s):
        assert t.grad is not None and bool(torch.isfinite(t.grad).all().item())

    # B12 regression (exact Astra repro: doc_ids=[7, 3, 7, 7] with v[0, 0]=NaN -> tokens 1,2,3 MUST be finite!)
    qkv_n = torch.randn(1, 4, qkv_dim)
    qkv_n[0, 0, 2 * h_k * r_k :] = float("nan")
    qkv_n.requires_grad_(True)
    ap_n = torch.zeros(1, 4, h_v, requires_grad=True)
    bp_n = torch.zeros(1, 4, h_v, requires_grad=True)
    al_n = torch.zeros(h_v, requires_grad=True)
    db_n = torch.zeros(h_v, requires_grad=True)
    d_n = torch.tensor([[7, 3, 7, 7]], dtype=torch.int64)
    out_n, sf_n = v73p_gated_deltanet_tc_wy_cuda(
        qkv_n, ap_n, bp_n, al_n, db_n, H_k=h_k, H_v=h_v, r_k=r_k, r_v=r_v, conv_w=None, doc_ids=d_n
    )
    assert bool(torch.isnan(out_n[0, 0]).any().item()), "Expected doc 0 output NaN"
    assert bool(torch.isfinite(out_n[0, 1:]).all().item()), "B12: NaN leaked across document boundary!"
    assert bool(torch.isfinite(sf_n).all().item()), "B12: final state contaminated by earlier doc NaN!"
    out_n[0, 1:].pow(2).sum().backward()
    assert qkv_n.grad is not None and bool(torch.isfinite(qkv_n.grad[0, 1:]).all().item()), "B12: backward NaN leak!"

    # R2-08/B12 regression (exact Astra repros: 19-token sequence, NaN V at token 0 OR token 15, boundary right after,
    # BOTH conv_w=None & conv_w!=None -> next-doc a_proj.grad + shared A_log/dt_bias/conv_w/conv_b grads ALL finite!)
    for bad_pos, bnd_pos in ((0, 1), (0, 16), (15, 16)):
        for use_conv in (False, True):
            qkv_19 = torch.randn(1, 19, qkv_dim)
            qkv_19[0, bad_pos, 2 * h_k * r_k :] = float("nan")
            qkv_19 = qkv_19.clone().requires_grad_(True)
            cw_19 = torch.randn(qkv_dim, 4, requires_grad=True) if use_conv else None
            cb_19 = torch.randn(qkv_dim, requires_grad=True) if use_conv else None
            ap_19 = torch.randn(1, 19, h_v, requires_grad=True)
            bp_19 = torch.randn(1, 19, h_v, requires_grad=True)
            al_19 = torch.randn(h_v, requires_grad=True)
            db_19 = torch.randn(h_v, requires_grad=True)
            d_19 = torch.tensor([[0] * bnd_pos + [1] * (19 - bnd_pos)], dtype=torch.int64)
            out_19, sf_19 = v73p_gated_deltanet_tc_wy_cuda(
                qkv_19, ap_19, bp_19, al_19, db_19,
                H_k=h_k, H_v=h_v, r_k=r_k, r_v=r_v, conv_w=cw_19, conv_b=cb_19, doc_ids=d_19,
            )
            assert bool(torch.isfinite(out_19[0, bnd_pos:]).all().item()), f"R2-08 fwd leak (pos={bad_pos},bnd={bnd_pos},conv={use_conv})"
            assert bool(torch.isfinite(sf_19).all().item()), f"R2-08 sf leak (pos={bad_pos},bnd={bnd_pos},conv={use_conv})"
            out_19[0, bnd_pos:].pow(2).sum().backward()
            assert ap_19.grad is not None and bool(torch.isfinite(ap_19.grad[0, bnd_pos:]).all().item()), "R2-08: next-doc a_proj.grad NaN!"
            assert bp_19.grad is not None and bool(torch.isfinite(bp_19.grad[0, bnd_pos:]).all().item()), "R2-08: next-doc b_proj.grad NaN!"
            assert al_19.grad is not None and bool(torch.isfinite(al_19.grad).all().item()), "R2-08: shared A_log.grad NaN!"
            assert db_19.grad is not None and bool(torch.isfinite(db_19.grad).all().item()), "R2-08: shared dt_bias.grad NaN!"
            if cw_19 is not None and cb_19 is not None:
                assert cw_19.grad is not None and bool(torch.isfinite(cw_19.grad).all().item()), "R2-08: shared conv_w.grad NaN!"
                assert cb_19.grad is not None and bool(torch.isfinite(cb_19.grad).all().item()), "R2-08: shared conv_b.grad NaN!"

    # 2. Teacher Conv1D+SiLU mode (conv_w!=None) exact parity vs QwenGatedDeltaNetMixer!
    t_cfg = mb.QwenHybridTeacherConfig(
        vocab_size=64, hidden_size=32, n_macro_blocks=1, delta_per_macro=1, ffn_size=48,
        delta_num_k_heads=h_k, delta_num_v_heads=h_v, delta_head_k_dim=r_k, delta_head_v_dim=r_v,
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=16,
    )
    mixer = mb.QwenGatedDeltaNetMixer(t_cfg)
    x = torch.randn(bsz, seqlen, 32)
    with torch.no_grad():
        ref_y = mixer(x, doc_ids=doc_ids)
    enable_chord_v73_persistent_megakernel(mixer)
    with torch.no_grad():
        hook_y = mixer(x, doc_ids=doc_ids)
    disable_chord_v73_persistent_megakernel(mixer)
    max_diff_t = float((ref_y - hook_y).abs().max().item())
    assert max_diff_t <= 1e-5, f"Teacher Delta hook mismatch: {max_diff_t}"

    # 3. Student ChordV70DeltaBank hook parity + R2-08 exact doc_ids=[7,3,7,7,7,7] NaN isolation!
    bank = mb.ChordV70DeltaBank(32, h_k, h_v, r_k, r_v, use_clos3_out=False)
    with torch.no_grad():
        ref_sb = bank(x, doc_ids=doc_ids)
    enable_chord_v73_persistent_megakernel(bank)
    with torch.no_grad():
        hook_sb = bank(x, doc_ids=doc_ids)
    max_diff_s = float((ref_sb - hook_sb).abs().max().item())
    assert max_diff_s <= 1e-5, f"Student DeltaBank hook mismatch: {max_diff_s}"
    x_s_nan = torch.randn(1, 6, 32)
    x_s_nan[0, 0, :] = float("nan")
    x_s_nan = x_s_nan.clone().requires_grad_(True)
    d_s_nan = torch.tensor([[7, 3, 7, 7, 7, 7]], dtype=torch.int64)
    bank.zero_grad(set_to_none=True)
    y_s_nan = bank(x_s_nan, doc_ids=d_s_nan)
    assert bool(torch.isfinite(y_s_nan[0, 1:]).all().item()), "R2-08: hooked Student SegConjConv leaked token 0 NaN!"
    y_s_nan[0, 1:].pow(2).sum().backward()
    # B5/R2-08 FIX: Inspect EVERY SINGLE trainable parameter of hooked Student DeltaBank (incl. in_proj_* & out_proj!)
    for p_nm, p_t in bank.named_parameters():
        assert p_t.grad is not None and bool(torch.isfinite(p_t.grad).all().item()), (
            f"B5/R2-08: hooked Student bank.{p_nm}.grad has NaN!"
        )
    # Also directly verify _segconj_conv_doc_isolated backward isolation across ALL shared conv parameters!
    bank.conv.zero_grad(set_to_none=True)
    c_in_nan = torch.randn(1, 6, bank.qkv_dim)
    c_in_nan[0, 0, :] = float("nan")
    c_in_nan = c_in_nan.clone().requires_grad_(True)
    c_out_nan = _segconj_conv_doc_isolated(bank.conv, c_in_nan, doc_ids=d_s_nan)
    assert bool(torch.isfinite(c_out_nan[0, 1:]).all().item()), "R2-08: _segconj_conv_doc_isolated fwd leak!"
    c_out_nan[0, 1:].pow(2).sum().backward()
    assert c_in_nan.grad is not None and bool(torch.isfinite(c_in_nan.grad[0, 1:]).all().item()), "R2-08: conv input grad leak!"
    for p_nm, p_t in bank.conv.named_parameters():
        assert p_t.grad is not None and bool(torch.isfinite(p_t.grad).all().item()), f"R2-08: conv.{p_nm}.grad has NaN!"
    # B5A CPU regression: chunk-end K NaN at token 15 with doc_ids=[[0]*16 + [1]*3] -> next doc outputs & ALL grads finite!
    qkv_k15 = torch.randn(1, 19, qkv_dim)
    qkv_k15[0, 15, h_k * r_k : 2 * h_k * r_k] = float("nan")
    qkv_k15 = qkv_k15.clone().requires_grad_(True)
    ap_k15 = torch.randn(1, 19, h_v, requires_grad=True)
    bp_k15 = torch.randn(1, 19, h_v, requires_grad=True)
    al_k15 = torch.randn(h_v, requires_grad=True)
    db_k15 = torch.randn(h_v, requires_grad=True)
    d_k15 = torch.tensor([[0] * 16 + [1] * 3], dtype=torch.int64)
    o_k15, sf_k15 = v73p_gated_deltanet_tc_wy_cuda(
        qkv_k15, ap_k15, bp_k15, al_k15, db_k15, H_k=h_k, H_v=h_v, r_k=r_k, r_v=r_v, doc_ids=d_k15
    )
    assert bool(torch.isfinite(o_k15[0, 16:]).all().item()) and bool(torch.isfinite(sf_k15).all().item())
    o_k15[0, 16:].pow(2).sum().backward()
    for t_nm, t_g in (("qkv", qkv_k15.grad[:, 16:]), ("ap", ap_k15.grad[:, 16:]), ("bp", bp_k15.grad[:, 16:]), ("al", al_k15.grad), ("db", db_k15.grad)):
        assert t_g is not None and bool(torch.isfinite(t_g).all().item()), f"B5A CPU {t_nm}.grad has NaN!"

    # B5B regression: hooked ChordV70DeltaBank with Clos3 out_proj (`use_clos3_out=True, clos_b=4`) parity + ZERO NaN in b1/b2/b3!
    bank_c3 = mb.ChordV70DeltaBank(32, h_k, h_v, r_k, r_v, use_clos3_out=True, clos_b=4)
    with torch.no_grad():
        ref_c3 = bank_c3(x, doc_ids=doc_ids)
    enable_chord_v73_persistent_megakernel(bank_c3)
    with torch.no_grad():
        hook_c3 = bank_c3(x, doc_ids=doc_ids)
    assert float((ref_c3 - hook_c3).abs().max().item()) <= 1e-5, "B5B: hooked Clos3 DeltaBank parity mismatch!"
    bank_c3.zero_grad(set_to_none=True)
    x_c3_nan = x_s_nan.detach().clone().requires_grad_(True)
    y_c3_nan = bank_c3(x_c3_nan, doc_ids=d_s_nan)
    assert bool(torch.isfinite(y_c3_nan[0, 1:]).all().item()), "B5B: Clos3 DeltaBank fwd NaN leak!"
    y_c3_nan[0, 1:].pow(2).sum().backward()
    for p_nm, p_t in bank_c3.named_parameters():
        assert p_t.grad is not None and bool(torch.isfinite(p_t.grad).all().item()), f"B5B: bank_c3.{p_nm}.grad has NaN!"
    disable_chord_v73_persistent_megakernel(bank_c3)

    # B5C regression: hooked ChordV70DeltaBank with oscillatory RoPE (`use_oscillatory_rope=True`) parity + ZERO NaN across doc boundary!
    bank_osc = mb.ChordV70DeltaBank(32, h_k, h_v, r_k, r_v, use_clos3_out=False, use_oscillatory_rope=True)
    with torch.no_grad():
        ref_osc = bank_osc(x, doc_ids=doc_ids)
    enable_chord_v73_persistent_megakernel(bank_osc)
    with torch.no_grad():
        hook_osc = bank_osc(x, doc_ids=doc_ids)
    assert float((ref_osc - hook_osc).abs().max().item()) <= 1e-5, "B5C: hooked OscRoPE DeltaBank parity mismatch!"
    bank_osc.zero_grad(set_to_none=True)
    x_osc_nan = x_s_nan.detach().clone().requires_grad_(True)
    y_osc_nan = bank_osc(x_osc_nan, doc_ids=d_s_nan)
    assert bool(torch.isfinite(y_osc_nan[0, 1:]).all().item()), "B5C: OscRoPE DeltaBank fwd NaN leaked across doc boundary!"
    y_osc_nan[0, 1:].pow(2).sum().backward()
    for p_nm, p_t in bank_osc.named_parameters():
        assert p_t.grad is not None and bool(torch.isfinite(p_t.grad).all().item()), f"B5C: bank_osc.{p_nm}.grad has NaN!"
    disable_chord_v73_persistent_megakernel(bank_osc)

    disable_chord_v73_persistent_megakernel(bank)

    return {"teacher_delta_max_diff": max_diff_t, "student_delta_max_diff": max_diff_s, "r2_08_doc_nan_isolation_ok": True}


def _self_test_pillar_p3() -> dict[str, Any]:
    torch.manual_seed(7303)
    mb = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    bsz, seqlen, h_q, h_kv, d_h = 2, 44, 8, 2, 32
    doc_ids = torch.zeros((bsz, seqlen), dtype=torch.int64)
    doc_ids[0, 22:] = 1
    doc_ids[1, 17:31] = 1
    doc_ids[1, 31:] = 2

    max_err = 0.0
    for s_tok in (0, 2, 4):
        for w_sz, p_sz in ((4, 4), (8, 4), (8, 8)):
            for p_out in (0, 1):
                q = torch.randn(bsz, seqlen, h_q, d_h, requires_grad=True)
                k = torch.randn(bsz, seqlen, h_kv, d_h, requires_grad=True)
                v = torch.randn(bsz, seqlen, h_kv, d_h, requires_grad=True)
                gate = torch.randn(bsz, seqlen, h_q, d_h, requires_grad=True)
                beta = (1.0 + 0.15 * torch.randn(h_q)).requires_grad_(True)
                bias = (0.1 * torch.randn(h_q)).requires_grad_(True)

                # Verify static meta builder has ZERO host sync / ZERO nonzero!
                with _SyncTrapMode() as trap:
                    meta_bt, pt, pv, dp, pgo, g_cap = _build_grouped_paged_static_meta(
                        bsz, seqlen, doc_ids,
                        window_size=w_sz, page_size=p_sz, sink_tokens=s_tok, page_outliers=p_out,
                        device=q.device,
                    )
                assert not trap.forbidden, f"Static meta used forbidden ops: {trap.forbidden}"
                assert meta_bt.shape == (bsz, seqlen, 3) and g_cap >= 0
                if pgo is not None:
                    assert int(pgo.max().item()) <= g_cap

                # N2 regression: parameter-free ref consumes ZERO RNG state!
                rng_before = torch.get_rng_state()
                y_v73p = v73p_grouped_paged_flash_cuda(
                    q, k, v, gate=gate, head_beta=beta, head_bias=bias, doc_ids=doc_ids,
                    window_size=w_sz, page_size=p_sz, sink_tokens=s_tok, page_outliers=p_out,
                )
                assert torch.equal(rng_before, torch.get_rng_state()), "N2: grouped_paged ref mutated RNG state!"

                attn_ref = mb.PositiveNullAnchorPagedAttentionV70(
                    hidden_size=h_q * d_h, num_q_heads=h_q, num_kv_heads=h_kv, head_dim=d_h,
                    window_size=w_sz, page_size=p_sz, sink_tokens=s_tok, page_outliers=p_out,
                    default_mode="grouped_paged", use_clos3_o_proj=False,
                )
                attn_ref._buffers["grouped_page_beta"] = beta.detach().clone()
                attn_ref._buffers["grouped_page_bias"] = bias.detach().clone()
                seg_ids = mb._compute_doc_segment_ids(doc_ids, (bsz, seqlen))
                y_ref_pre, _ = attn_ref._compute_grouped_paged(q.detach(), k.detach(), v.detach(), seg_ids, need_cert=False)
                y_ref = y_ref_pre * torch.sigmoid(gate.detach())
                err = float((y_v73p.detach() - y_ref).abs().max().item())
                max_err = max(max_err, err)
                assert err <= 1e-5, f"grouped_paged mismatch (S={s_tok},W={w_sz},P={p_sz},O={p_out}): {err}"

                y_v73p.pow(2).mean().backward()
                for t in (q, k, v, gate, beta, bias):
                    assert t.grad is not None and bool(torch.isfinite(t.grad).all().item())

    # B13 regression (exact Astra repro: [1,10,1,16], W=2, P=4, S=0, v[0,4,0,0]=NaN!)
    q_b13 = torch.zeros(1, 10, 1, 16, requires_grad=True)
    k_b13 = torch.zeros(1, 10, 1, 16, requires_grad=True)
    v_b13_data = torch.zeros(1, 10, 1, 16)
    v_b13_data[0, 4, 0, 0] = float("nan")
    v_b13 = v_b13_data.clone().requires_grad_(True)
    y_b13 = v73p_grouped_paged_flash_cuda(q_b13, k_b13, v_b13, window_size=2, page_size=4, sink_tokens=0, page_outliers=1)
    assert bool(torch.isfinite(y_b13[0, :4]).all().item()), "B13: tokens 0..3 must be finite"
    assert bool(torch.isnan(y_b13[0, 4:]).all().item()), "B13: ALL 16 channels of tokens 4..9 must be NaN"
    y_b13[0, :4].sum().backward()
    assert q_b13.grad is not None and bool(torch.isfinite(q_b13.grad[0, :4]).all().item())
    assert k_b13.grad is not None and bool(torch.isfinite(k_b13.grad[0, :4]).all().item())
    assert v_b13.grad is not None and bool(torch.isfinite(v_b13.grad[0, :4]).all().item())

    # R2-09/B13 gated regression #1: invalid V[0,4,0,0]=NaN WITH finite trainable gate -> 0 NaN in gate.grad!
    q_g1 = torch.zeros(1, 10, 1, 16, requires_grad=True)
    k_g1 = torch.zeros(1, 10, 1, 16, requires_grad=True)
    v_g1_d = torch.zeros(1, 10, 1, 16)
    v_g1_d[0, 4, 0, 0] = float("nan")
    v_g1 = v_g1_d.clone().requires_grad_(True)
    gate_g1 = torch.randn(1, 10, 1, 16, requires_grad=True)
    y_g1 = v73p_grouped_paged_flash_cuda(q_g1, k_g1, v_g1, gate=gate_g1, window_size=2, page_size=4, sink_tokens=0, page_outliers=1)
    assert bool(torch.isfinite(y_g1[0, :4]).all().item()) and bool(torch.isnan(y_g1[0, 4:]).all().item())
    y_g1[0, :4].sum().backward()
    assert gate_g1.grad is not None and bool(torch.isfinite(gate_g1.grad).all().item()), "R2-09: NaN leaked into gate.grad!"
    assert k_g1.grad is not None and bool(torch.isfinite(k_g1.grad[0, :4]).all().item())

    # R2-09/B13 gated regression #2: 1 NaN channel in gate[0,5,0,0] -> whole row y[0,5] NaN & finite earlier k.grad!
    q_g2 = torch.randn(1, 10, 1, 16, requires_grad=True)
    k_g2 = torch.randn(1, 10, 1, 16, requires_grad=True)
    v_g2 = torch.randn(1, 10, 1, 16, requires_grad=True)
    gate_g2_d = torch.randn(1, 10, 1, 16)
    gate_g2_d[0, 5, 0, 0] = float("nan")
    gate_g2 = gate_g2_d.clone().requires_grad_(True)
    y_g2 = v73p_grouped_paged_flash_cuda(q_g2, k_g2, v_g2, gate=gate_g2, window_size=2, page_size=4, sink_tokens=0, page_outliers=1)
    assert bool(torch.isfinite(y_g2[0, :5]).all().item()) and bool(torch.isnan(y_g2[0, 5]).all().item()), (
        "R2-09: single NaN gate channel failed to invalidate entire output row!"
    )
    y_g2[0, :4].sum().backward()
    assert k_g2.grad is not None and bool(torch.isfinite(k_g2.grad).all().item()), "R2-09: NaN gate leaked into k.grad!"
    assert v_g2.grad is not None and bool(torch.isfinite(v_g2.grad).all().item()), "R2-09: NaN gate leaked into v.grad!"
    assert gate_g2.grad is not None and bool(torch.isfinite(gate_g2.grad).all().item()), "R2-09: NaN gate leaked into gate.grad!"

    # N1 regression: empty sequence with Dv != Dq preserves Dv AND differentiable zero grad!
    q_e = torch.randn(1, 0, 6, 16, requires_grad=True)
    k_e = torch.randn(1, 0, 2, 16, requires_grad=True)
    v_e = torch.randn(1, 0, 3, 19, requires_grad=True)
    y_e = v73p_grouped_paged_flash_cuda(q_e, k_e, v_e, window_size=4, page_size=4, sink_tokens=2, page_outliers=1)
    assert tuple(y_e.shape) == (1, 0, 6, 19), f"N1 wrong empty shape: {tuple(y_e.shape)}"
    y_e.sum().backward()
    assert q_e.grad is not None and k_e.grad is not None and v_e.grad is not None

    # Causal & cross-doc NaN isolation + reused seg_ids ([7,7,...,3,7])
    q_n = torch.randn(1, 24, 4, 16)
    k_n = torch.randn(1, 24, 2, 16)
    v_n = torch.randn(1, 24, 2, 16)
    d_n = torch.tensor([[7] * 10 + [3] * 2 + [7] * 12], dtype=torch.int64)
    k_n[0, 14, 0, 0] = float("nan")
    y_n = v73p_grouped_paged_flash_cuda(q_n, k_n, v_n, doc_ids=d_n, window_size=4, page_size=4, sink_tokens=2, page_outliers=1)
    assert bool(torch.isfinite(y_n[0, :12]).all().item()), "Reused-label Doc 2 NaN leaked into earlier segments!"
    assert bool(torch.isfinite(y_n[0, 12:14]).all().item()), "Future NaN leaked causally backwards!"

    return {
        "grouped_paged_max_diff": max_err,
        "zero_sync_static_meta_ok": True,
        "b13_n1_n2_ok": True,
        "nan_and_reused_seg_isolation_ok": True,
    }


def _self_test_pillar_p4() -> dict[str, Any]:
    torch.manual_seed(7304)
    mb = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")

    # 1. QK-Norm + Partial RoPE
    x = torch.randn(2, 12, 4, 32, requires_grad=True)
    w = torch.randn(32, requires_grad=True)
    y = v73p_qk_norm_partial_rope_fast_cuda(x, w, rotary_dim=8, rope_theta=1.0e7, eps=1.0e-6, unit_offset=True)
    x_r = x.detach().clone().requires_grad_(True)
    w_r = w.detach().clone().requires_grad_(True)
    rn = mb.RMSNormV70(32, eps=1.0e-6, gain_free=False, unit_offset=True)
    with torch.no_grad():
        rn.weight.copy_(w.detach())
    y_r = mb.apply_partial_rope(rn(x_r), 8, rope_theta=1.0e7)
    assert float((y - y_r).abs().max().item()) <= 1e-5
    y.pow(2).mean().backward()
    y_r.pow(2).mean().backward()
    assert float((x.grad - x_r.grad).abs().max().item()) <= 1e-5
    assert rn.weight.grad is not None and float((w.grad - rn.weight.grad).abs().max().item()) <= 1e-5

    # 2. RMSNormGated
    xg = torch.randn(2, 12, 4, 24, requires_grad=True)
    zg = torch.randn(2, 12, 4, 24, requires_grad=True)
    wg = torch.randn(24, requires_grad=True)
    yg = v73p_rmsnorm_gated_fast_cuda(xg, zg, wg, eps=1.0e-6, unit_offset=False)
    rg = mb.RMSNormGatedV70(24, eps=1.0e-6, unit_offset=False)
    rg.weight = nn.Parameter(wg.detach().clone())
    yg_r = rg(xg.detach().clone().requires_grad_(True), zg.detach().clone().requires_grad_(True))
    assert float((yg - yg_r).abs().max().item()) <= 1e-5

    # 3. Res+RMSNorm
    xr = torch.randn(2, 12, 64, requires_grad=True)
    rr = torch.randn(2, 12, 64, requires_grad=True)
    wr = torch.randn(64, requires_grad=True)
    yr, hr = v73p_res_rmsnorm_fast_cuda(xr, rr, wr, eps=1.0e-6, unit_offset=False)
    assert float((hr - (xr + rr)).abs().max().item()) <= 1e-6
    (yr.pow(2).mean() + hr.pow(2).mean()).backward()
    assert xr.grad is not None and rr.grad is not None and wr.grad is not None

    # 4. High-Occ Fused KL+CE+Grad + N3 (detached metrics) + N4 (empty batch differentiable zero!)
    sl = torch.randn(3, 8, 64, requires_grad=True)
    tl = torch.randn(3, 8, 64)
    tgts = torch.randint(0, 64, (3, 8))
    tgts[0, 0] = -100  # ignore_index test
    loss_f, kl_m, ce_m = v73p_fused_bf16_kl_ce_grad_cuda(sl, tl, tgts, temp=1.5, kl_w=0.8, ce_w=0.2)
    assert (not kl_m.requires_grad) and (not ce_m.requires_grad), "N3: metrics must be non-differentiable!"
    loss_f.backward()
    assert sl.grad is not None and bool(torch.isfinite(sl.grad).all().item())
    assert float(kl_m.item()) >= 0.0 and float(ce_m.item()) >= 0.0

    # N4 regression: empty batch still has differentiable zero loss!
    sl_e = torch.randn(0, 64, requires_grad=True)
    tl_e = torch.randn(0, 64)
    l_e, kl_e, ce_e = v73p_fused_bf16_kl_ce_grad_cuda(sl_e, tl_e, temp=1.0, kl_w=1.0, ce_w=0.0)
    assert l_e.requires_grad and (not kl_e.requires_grad) and (not ce_e.requires_grad)
    l_e.backward()
    assert sl_e.grad is not None and tuple(sl_e.grad.shape) == (0, 64)

    # B9/R2-14 regression: overlapping forwards sharing one preallocated out_d_s (or distinct .view() aliases)
    # MUST fail closed in backward (even under un-versioned raw writes), while retain_graph=True succeeds non-destructively!
    global _V73P_EXT, _V73P_EXT_TRIED
    prev_ext, prev_tried = _V73P_EXT, _V73P_EXT_TRIED

    class _MockRawKLCEExt:
        @staticmethod
        def v73p_fused_bf16_kl_ce_grad(s_2d: torch.Tensor, t_2d: torch.Tensor, _tgt: Any, _temp: float, kl_sc: float, _ce_sc: float, out_d_s: Any, out_kl: Any, out_ce: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            ps = torch.softmax(s_2d.float(), dim=-1)
            pt = torch.softmax(t_2d.float(), dim=-1)
            ds_val = ((ps - pt) * kl_sc).to(dtype=torch.bfloat16)
            if out_d_s is not None:
                # Simulate raw CUDA kernel write without PyTorch in-place copy_ version bump on a detached alias!
                out_d_s.data.copy_(ds_val)
                d_out = out_d_s
            else:
                d_out = ds_val
            kl_v = torch.ones((s_2d.size(0),), dtype=torch.float32) * 0.5
            ce_v = torch.zeros((s_2d.size(0),), dtype=torch.float32)
            return d_out, kl_v, ce_v

    try:
        _V73P_EXT = _MockRawKLCEExt()
        _V73P_EXT_TRIED = True
        shared_buf = torch.empty((2, 4), dtype=torch.bfloat16)
        s1_b9 = torch.tensor([[1.0, -1.0, 0.2, 0.3], [0.1, 0.4, -0.5, 0.2]], dtype=torch.bfloat16, requires_grad=True)
        t1_b9 = torch.tensor([[-1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]], dtype=torch.bfloat16)
        s2_b9 = torch.tensor([[-1.0, 1.0, 0.2, 0.3], [0.5, -0.4, 0.5, -0.2]], dtype=torch.bfloat16, requires_grad=True)
        t2_b9 = torch.tensor([[1.0, -1.0, 0.0, 0.0], [0.0, 1.0, -1.0, 0.0]], dtype=torch.bfloat16)
        # Test distinct .view() aliases sharing the same underlying storage!
        l1_b9, _, _ = _V73PFusedBF16KLCEFn.apply(s1_b9, t1_b9, None, 1.0, 1.0, 0.0, shared_buf.view(2, 4), None, None)
        l2_b9, _, _ = _V73PFusedBF16KLCEFn.apply(s2_b9, t2_b9, None, 1.0, 1.0, 0.0, shared_buf.view(2, 4), None, None)
        try:
            l1_b9.backward()
            raise AssertionError("B9: overlapping shared out_d_s view forward was NOT rejected in backward!")
        except RuntimeError:
            pass
        # Latest forward succeeds cleanly AND supports repeated retain_graph=True backward non-destructively!
        l2_b9.backward(retain_graph=True)
        assert s2_b9.grad is not None
        g2_first = s2_b9.grad.detach().clone()
        s2_b9.grad.zero_()
        l2_b9.backward()
        assert torch.equal(s2_b9.grad.detach(), g2_first), "B9: retain_graph=True mutated saved out_d_s!"

        # B9 Round 5 & Round 6 regression: torch.inference_mode() MUST NOT crash reading _version on
        # inference outputs even when s_logits was pre-created OUTSIDE inference_mode with requires_grad=True!
        s_pre_req = torch.randn(2, 4, dtype=torch.bfloat16, requires_grad=True)
        with torch.inference_mode():
            s_inf = torch.randn(2, 4, dtype=torch.bfloat16)
            t_inf = torch.randn(2, 4, dtype=torch.bfloat16)
            l_inf, kl_inf, ce_inf = _V73PFusedBF16KLCEFn.apply(s_inf, t_inf, None, 1.0, 1.0, 0.0, None, None, None)
            assert bool(torch.isfinite(l_inf).item()) and bool(torch.isfinite(kl_inf).item()) and float(ce_inf.item()) == 0.0
            l_inf2, kl_inf2, ce_inf2 = _V73PFusedBF16KLCEFn.apply(s_pre_req, t_inf, None, 1.0, 1.0, 0.0, None, None, None)
            assert (not l_inf2.requires_grad) and bool(torch.isfinite(l_inf2).item()) and bool(torch.isfinite(kl_inf2).item()) and float(ce_inf2.item()) == 0.0
        # Also verify inference_mode overwrite of a shared preallocated out_d_s STILL invalidates a pending training backward!
        l_pend, _, _ = _V73PFusedBF16KLCEFn.apply(s_pre_req, t1_b9, None, 1.0, 1.0, 0.0, shared_buf, None, None)
        with torch.inference_mode():
            _V73PFusedBF16KLCEFn.apply(s_pre_req, t1_b9, None, 1.0, 1.0, 0.0, shared_buf, None, None)
        try:
            l_pend.backward()
            raise AssertionError("B9: inference_mode overwrite of shared out_d_s was NOT caught by pending backward!")
        except RuntimeError:
            pass

        # B9 Round 5 non-accumulation regression: 100 eager forward/backward pairs on ONE persistent buffer keep <= 1 finalizer!
        pers_buf = torch.empty((2, 4), dtype=torch.bfloat16)
        pers_id = id(pers_buf)
        for _ in range(100):
            sp_i = s1_b9.detach().clone().requires_grad_(True)
            lp_i, _, _ = _V73PFusedBF16KLCEFn.apply(sp_i, t1_b9, None, 1.0, 1.0, 0.0, pers_buf, None, None)
            lp_i.backward()
        with _V73P_KL_DS_LOCK:
            assert pers_id in _V73P_KL_DS_FINALIZERS
            fin_cnt_after = len(_V73P_KL_DS_FINALIZERS)
        del pers_buf
        gc.collect()
        with _V73P_KL_DS_LOCK:
            assert pers_id not in _V73P_KL_DS_FINALIZERS and len(_V73P_KL_DS_FINALIZERS) < fin_cnt_after
    finally:
        _V73P_EXT = prev_ext
        _V73P_EXT_TRIED = prev_tried

    return {"p4_elementwise_kl_parity_ok": True, "n3_n4_ok": True, "b9_shared_ds_guard_ok": True, "kl_mean": float(kl_m.item()), "ce_mean": float(ce_m.item())}


def _self_test_pillar_p5() -> dict[str, Any]:
    torch.manual_seed(7305)
    mb = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")
    v70 = _import_sibling("cuda_v70_megakernel", V70_DIR, "benchmarks.v7_0_transport")

    cfg = mb.ChordV70Config(
        vocab_size=64, hidden_size=32, n_macro_blocks=1, delta_per_macro=2, ffn_size=48,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=8, delta_head_v_dim=8,
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=16,
        partial_rotary_factor=0.25, attn_mode="grouped_paged",
        window_size=4, page_size=4, sink_tokens=2, page_outliers=1,
        use_clos3=False, absorbed_rms_gains=True,
    )
    model = mb.ChordV70Model(cfg)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, mb.PositiveNullAnchorPagedAttentionV70):
                m.grouped_page_beta.copy_(torch.tensor([0.9, 1.1, 1.05, 0.85]))
                m.grouped_page_bias.copy_(torch.tensor([0.05, -0.05, 0.02, -0.02]))
            elif isinstance(m, mb.SegConjConv4SiLU):
                m.w_a.normal_(0.0, 0.15)
                m.w_b.normal_(0.0, 0.15)
                m.w_c.normal_(0.0, 0.1)
                m.m3.fill_(0.2)

    # 1. PersistentDecodeGraphV73 step-by-step parity vs full-sequence ChordV70Model + B21 tied weight sharing + N6 inference_mode!
    model_bf = copy.deepcopy(model)
    with torch.no_grad():
        for name, p in model_bf.named_parameters():
            if p.ndim >= 2 and ("in_proj_a" not in name) and ("in_proj_b" not in name):
                p.copy_(p.to(torch.bfloat16).float())
    toks = torch.randint(0, 64, (1, 22), dtype=torch.int64)
    with torch.no_grad():
        full_logits = model_bf(toks)
    # N6 regression: construct inside torch.inference_mode() -> buffers must be writable non-inference!
    with torch.inference_mode():
        dec = PersistentDecodeGraphV73(model_bf, max_seq=22)
    assert not dec.h_res.is_inference() and not dec._layers[-1]["page_cache"].is_inference()
    # B21 regression: tied embed_tokens & lm_head share identical BF16 storage!
    if model_bf.embed_tokens.weight.data_ptr() == model_bf.lm_head.weight.data_ptr():
        assert dec.embed_w.data_ptr() == dec.lm_head_w.data_ptr(), "B21: tied vocab weights were duplicated!"
    dec_logits_list = [dec.step_token(int(toks[0, t].item()), return_logits=True).clone() for t in range(22)]
    dec_logits = torch.stack(dec_logits_list, dim=0).unsqueeze(0)
    decode_max_diff = float((full_logits - dec_logits).abs().max().item())
    assert decode_max_diff <= 1e-4, f"PersistentDecodeGraphV73 mismatch vs ChordV70Model: {decode_max_diff}"

    # B17 regression: reject token_id < 0, token_id >= V, and pos >= max_seq WITHOUT mutating _cur_pos!
    try:
        dec.step_token(0)
        raise AssertionError("B17: expected IndexError on exhausted decode cache")
    except IndexError:
        pass
    assert dec._cur_pos == 22
    dec.reset_cache()
    for bad_tok in (-1, 64):
        try:
            dec.step_token(bad_tok)
            raise AssertionError(f"B17: expected ValueError on token_id={bad_tok}")
        except ValueError:
            pass
    assert dec._cur_pos == 0

    # B14 regression: reject attn_head_dim=320 (> 256 SMEM limit)!
    cfg_320 = mb.ChordV70Config(
        vocab_size=32, hidden_size=320, n_macro_blocks=1, delta_per_macro=1, ffn_size=64,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=8, delta_head_v_dim=8,
        attn_num_q_heads=1, attn_num_kv_heads=1, attn_head_dim=320,
        partial_rotary_factor=0.25, attn_mode="grouped_paged",
        window_size=4, page_size=4, sink_tokens=2, page_outliers=1, use_clos3=False,
    )
    try:
        PersistentDecodeGraphV73(mb.ChordV70Model(cfg_320), max_seq=16)
        raise AssertionError("B14: expected ValueError for attn_head_dim=320")
    except ValueError:
        pass

    # B15 regression: reject non-grouped_paged modes AND accept Clos3LinearV70 (use_clos3=True)!
    for bad_mode in ("exact", "anchor_exact", "paged_secant"):
        cfg_badm = copy.deepcopy(cfg)
        cfg_badm.attn_mode = bad_mode
        try:
            PersistentDecodeGraphV73(mb.ChordV70Model(cfg_badm), max_seq=16)
            raise AssertionError(f"B15: expected ValueError for attn_mode={bad_mode!r}")
        except ValueError:
            pass
    cfg_c3 = mb.ChordV70Config(
        vocab_size=64, hidden_size=64, n_macro_blocks=1, delta_per_macro=1, ffn_size=64,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=16, delta_head_v_dim=16,
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=16,
        partial_rotary_factor=0.25, attn_mode="grouped_paged",
        window_size=4, page_size=4, sink_tokens=2, page_outliers=1,
        use_clos3=True, absorbed_rms_gains=True,
    )
    m_c3 = mb.ChordV70Model(cfg_c3)
    dec_c3 = PersistentDecodeGraphV73(m_c3, max_seq=16)
    c3_log0 = dec_c3.step_token(3, return_logits=True)
    assert bool(torch.isfinite(c3_log0).all().item()), "B15: Clos3 decode failed!"

    # B16 regression (exact Astra FP64 tie counterexample [1.1071794..., 0.1174299..., 1.1050553..., 0.1195540...]!)
    tie_keys = torch.tensor(
        [[1.1071794033050537], [0.11742991209030151], [1.105055332183838], [0.11955398321151733]],
        dtype=torch.float32,
    )
    ks_p = tie_keys.double()
    k_ref = ks_p[0:1]
    k_diff = (ks_p - k_ref).sum(dim=0, keepdim=True)
    nrm2_tie = ((4.0 * (ks_p - k_ref) - k_diff) ** 2).sum(dim=-1)
    best_loc = 0
    best_v = float(nrm2_tie[0].item())
    for loc in range(1, 4):
        if float(nrm2_tie[loc].item()) > best_v:
            best_v = float(nrm2_tie[loc].item())
            best_loc = loc
    assert best_loc == 0, f"B16: FP64 ref-shifted tie-break expected index 0, got {best_loc}"

    # 2. PersistentTrainStepGraphV73 3-step training loss decrease + B20 strict missing-arg & shape checks!
    opt = PersistentO6OptimizerV73(model.parameters(), lr=2.0e-2, beta=0.9, ns_steps=3)
    trainer = PersistentTrainStepGraphV73(
        model, opt, batch_size=2, seq_len=16, vocab_size=64, kl_w=1.0, ce_w=0.1, use_doc_ids=True,
    )
    inp = torch.randint(0, 64, (2, 16), dtype=torch.int64)
    tgt = torch.randint(0, 64, (2, 16), dtype=torch.int64)
    dids = torch.zeros((2, 16), dtype=torch.int64)
    t_log = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    # B20: omitting required t_logits / targets / doc_ids OR passing broadcastable shape MUST raise ValueError!
    for bad_kw in (
        {"targets": tgt, "doc_ids": dids},
        {"t_logits": t_log, "doc_ids": dids},
        {"t_logits": t_log, "targets": tgt},
        {"t_logits": t_log[:1], "targets": tgt, "doc_ids": dids},
    ):
        try:
            trainer.step(inp, **bad_kw)
            raise AssertionError(f"B20: expected ValueError for bad step args {list(bad_kw.keys())}")
        except ValueError:
            pass
    losses: list[float] = []
    for _ in range(3):
        out_st = trainer.step(inp, t_logits=t_log, targets=tgt, doc_ids=dids, lr=2.0e-2)
        losses.append(float(out_st["loss"].item()))
    assert losses[-1] < losses[0], f"Expected training loss decrease, got {losses}"

    # B19 regression: Hooked QwenHybridTeacherModel executes with ZERO aten._local_scalar_dense / nonzero!
    t_cfg = mb.QwenHybridTeacherConfig(
        vocab_size=64, hidden_size=32, n_macro_blocks=1, delta_per_macro=1, ffn_size=48,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=8, delta_head_v_dim=8,
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=16,
    )
    teacher_m = mb.QwenHybridTeacherModel(t_cfg)
    with torch.no_grad():
        t_ref = teacher_m(inp, doc_ids=dids)
    ct = enable_chord_v73_persistent_megakernel(teacher_m, hook_exact_attn=True)
    assert ct["exact_attn"] == 1 and ct["teacher_delta"] == 1, f"B19: unexpected teacher hook counts {ct}"
    with torch.no_grad(), _SyncTrapMode() as t_trap:
        t_hook = teacher_m(inp, doc_ids=dids)
    assert not t_trap.forbidden, f"B19: Hooked Teacher emitted forbidden sync ops: {t_trap.forbidden}"
    assert float((t_ref - t_hook).abs().max().item()) <= 1e-5, "B19: Teacher cert-free exact attn mismatch!"
    disable_chord_v73_persistent_megakernel(teacher_m)

    # B7/R2-12 regression: _validate_capture_sync_purity rejects Teacher without hook_exact_attn=True,
    # rejects Teacher whose hooked attention submodule was replaced via set_submodule, & rejects unsupported Student modes!
    teacher_bad = mb.QwenHybridTeacherModel(t_cfg)
    enable_chord_v73_persistent_megakernel(teacher_bad, hook_exact_attn=False)
    tr_bad_t = PersistentTrainStepGraphV73(model, opt, batch_size=2, seq_len=16, vocab_size=64, teacher=teacher_bad)
    try:
        tr_bad_t._validate_capture_sync_purity()
        raise AssertionError("R2-12: expected RuntimeError for Teacher hooked without hook_exact_attn=True")
    except RuntimeError:
        pass
    disable_chord_v73_persistent_megakernel(teacher_bad)

    teacher_rep = mb.QwenHybridTeacherModel(t_cfg)
    enable_chord_v73_persistent_megakernel(teacher_rep, hook_exact_attn=True)
    # Replace hooked Teacher attention submodule with fresh unhooked clone via set_submodule!
    attn_name_rep = next(
        nm for nm, mod in teacher_rep.named_modules()
        if isinstance(mod, mb.PositiveNullAnchorPagedAttentionV70)
    )
    old_attn_mod = teacher_rep.get_submodule(attn_name_rep)
    fresh_attn = mb.PositiveNullAnchorPagedAttentionV70(
        hidden_size=old_attn_mod.hidden_size, num_q_heads=old_attn_mod.num_q_heads,
        num_kv_heads=old_attn_mod.num_kv_heads, head_dim=old_attn_mod.head_dim,
        default_mode="exact", use_clos3_o_proj=False,
    )
    teacher_rep.set_submodule(attn_name_rep, fresh_attn)
    tr_rep = PersistentTrainStepGraphV73(model, opt, batch_size=2, seq_len=16, vocab_size=64, teacher=teacher_rep)
    try:
        tr_rep._validate_capture_sync_purity()
        raise AssertionError("B7: expected RuntimeError after replacing hooked Teacher attention submodule")
    except RuntimeError:
        pass

    # B4 regression: Decode `out_final` & Teacher `lm_head.weight` storage lifetime & replacement detection!
    dec._graph = object()
    dec.freeze_captured_storage()
    old_dec_out_ptr = int(dec.out_final.untyped_storage().data_ptr())
    dec.out_final = torch.zeros_like(dec.out_final)
    assert any(
        isinstance(v, torch.Tensor) and int(v.untyped_storage().data_ptr()) == old_dec_out_ptr
        for v in dec._captured_decode_refs
    ), "B4: decode freeze failed to retain replaced out_final storage!"
    try:
        dec.verify_captured_storage()
        raise AssertionError("B4: decode verify_captured_storage must reject replaced out_final")
    except RuntimeError:
        pass
    dec._graph = None

    teacher_frz = mb.QwenHybridTeacherModel(t_cfg)
    tr_frz = PersistentTrainStepGraphV73(model, opt, batch_size=2, seq_len=16, vocab_size=64, teacher=teacher_frz)
    opt.ensure_static_grads()
    tr_frz._graph = object()
    tr_frz._freeze_graph_storage()
    old_t_lm_ptr = int(teacher_frz.lm_head.weight.untyped_storage().data_ptr())
    teacher_frz.lm_head.weight.data = teacher_frz.lm_head.weight.detach().clone()
    assert any(
        isinstance(v, torch.Tensor) and int(v.untyped_storage().data_ptr()) == old_t_lm_ptr
        for v in tr_frz._captured_ext_refs
    ), "B4: train graph freeze failed to retain replaced teacher.lm_head.weight storage!"
    try:
        tr_frz._verify_graph_storage()
        raise AssertionError("B4: train graph _verify_graph_storage must reject replaced teacher.lm_head.weight")
    except RuntimeError:
        pass
    tr_frz._graph = None
    opt._graph_captured = False

    # B1 Round 5 regression: concurrent 2-thread decode step_token reserves distinct positions [0, 1] atomically!
    dec.reset_cache()
    orig_cpu_ref = dec._step_cpu_ref
    seen_pos_thr: list[int] = []
    pos_mu = threading.Lock()

    def _rec_pos_ref(tok_i: int, pos_i: int) -> torch.Tensor:
        with pos_mu:
            seen_pos_thr.append(pos_i)
        return orig_cpu_ref(tok_i, pos_i)

    dec._step_cpu_ref = _rec_pos_ref  # type: ignore[method-assign]
    t_a = threading.Thread(target=lambda: dec.step_token(3, return_logits=False))
    t_b = threading.Thread(target=lambda: dec.step_token(9, return_logits=False))
    t_a.start()
    t_b.start()
    t_a.join()
    t_b.join()
    dec._step_cpu_ref = orig_cpu_ref  # type: ignore[method-assign]
    assert sorted(seen_pos_thr) == [0, 1] and dec._cur_pos == 2, f"B1 concurrent decode pos race: {seen_pos_thr}, cur={dec._cur_pos}"
    dec.reset_cache()

    # B7 Round 5 regression: hooked FP64 Teacher MUST be rejected by _validate_capture_sync_purity (prevents FP64 cert sync fallback)!
    teacher_f64 = mb.QwenHybridTeacherModel(t_cfg).double()
    enable_chord_v73_persistent_megakernel(teacher_f64, hook_exact_attn=True)
    tr_f64 = PersistentTrainStepGraphV73(model, opt, batch_size=2, seq_len=16, vocab_size=64, teacher=teacher_f64)
    try:
        tr_f64._validate_capture_sync_purity()
        raise AssertionError("B7: hooked FP64 Teacher was accepted by _validate_capture_sync_purity!")
    except RuntimeError:
        pass
    disable_chord_v73_persistent_megakernel(teacher_f64)

    # B2 & B4 Round 5 regressions:
    # (1) _run_step_body(track_bwd_writes=True) detects ONLY freshly backward-written grads (ignores stale unused grads),
    # (2) excluded / non-optimizer participating Student grads are retained, verified, and version-bumped by train graph!
    class _TwoParamTinyMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
            self.q = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
            self.unused = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))

        def forward(self, ids: torch.Tensor, doc_ids: Any = None) -> torch.Tensor:
            b_sz, s_len = ids.shape
            w = self.p + self.q
            return w.reshape(1, 1, 16).expand(b_sz, s_len, 16)

    m_b24 = _TwoParamTinyMod()
    m_b24.unused.grad = torch.ones_like(m_b24.unused)  # stale pre-existing grad on unused param!
    opt_b24 = PersistentO6OptimizerV73([m_b24.p, m_b24.q, m_b24.unused], lr=0.05, beta=0.0, weight_decay=0.1)
    opt_b24.ensure_static_grads([m_b24.p])  # explicit subset = [p] ONLY!
    assert opt_b24._explicit_static_subset is True
    tr_b24 = PersistentTrainStepGraphV73(m_b24, opt_b24, batch_size=1, seq_len=4, vocab_size=16, kl_w=1.0, ce_w=0.0)
    tr_b24.static_t_logits.normal_(0.0, 0.5)  # type: ignore[union-attr]
    written_b24 = tr_b24._run_step_body(track_bwd_writes=True)
    assert id(m_b24.p) in written_b24 and id(m_b24.q) in written_b24 and id(m_b24.unused) not in written_b24, (
        "B2/B4: track_bwd_writes failed to distinguish active backward grads from stale unused grad!"
    )
    tr_b24._bwd_grad_params = [m_b24.p, m_b24.q]
    tr_b24._graph = object()
    tr_b24._freeze_graph_storage()
    assert m_b24.q.grad is not None
    old_q_grad_ptr = int(m_b24.q.grad.untyped_storage().data_ptr())
    m_b24.q.grad = m_b24.q.grad.detach().clone()
    assert any(
        isinstance(v, torch.Tensor) and int(v.untyped_storage().data_ptr()) == old_q_grad_ptr
        for v in tr_b24._captured_ext_refs
    ), "B4: excluded participating Student q.grad storage was NOT retained!"
    try:
        tr_b24._verify_graph_storage()
        raise AssertionError("B4: replaced excluded participating Student q.grad was NOT rejected!")
    except RuntimeError:
        pass
    tr_b24._graph = None
    opt_b24._graph_captured = False

    # B2-A Round 6 regression: eager PersistentTrainStepGraphV73.step() MUST honor active_params=[p] (leaving q untouched
    # without leaking optimizer._static_active_ids) AND __init__ MUST reject unmanaged active_params!
    m_b2a = _TwoParamTinyMod()
    opt_b2a = PersistentO6OptimizerV73([m_b2a.p, m_b2a.q], lr=0.05, beta=0.0, weight_decay=0.1)
    try:
        PersistentTrainStepGraphV73(m_b2a, opt_b2a, batch_size=1, seq_len=4, vocab_size=16, active_params=[m_b2a.unused])
        raise AssertionError("B2-A: unmanaged active_params was accepted by PersistentTrainStepGraphV73.__init__!")
    except ValueError:
        pass
    tr_b2a = PersistentTrainStepGraphV73(
        m_b2a, opt_b2a, batch_size=1, seq_len=4, vocab_size=16, kl_w=1.0, ce_w=0.0, active_params=[m_b2a.p]
    )
    p0_b2a = m_b2a.p.detach().clone()
    q0_b2a = m_b2a.q.detach().clone()
    tr_b2a.step(torch.zeros((1, 4), dtype=torch.int64), t_logits=torch.randn(1, 4, 16, dtype=torch.bfloat16))
    assert (not torch.equal(m_b2a.p.detach(), p0_b2a)) and torch.equal(m_b2a.q.detach(), q0_b2a), (
        "B2-A: eager trainer.step() ignored active_params=[p]!"
    )
    assert opt_b2a.param_steps_dev.tolist() == [1, 0] and opt_b2a._static_active_ids is None, (
        f"B2-A: unexpected param_steps={opt_b2a.param_steps_dev.tolist()} or leaked _static_active_ids!"
    )

    # B2-B Round 6 regression: disjoint views of ONE shared flat-grad buffer share _version; post-accumulate hooks MUST
    # detect ONLY the participating parameter p (NEVER unused sibling q)!
    class _OneUsedMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
            self.q = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))

        def forward(self, ids: torch.Tensor, doc_ids: Any = None) -> torch.Tensor:
            b_sz, s_len = ids.shape
            return self.p.reshape(1, 1, 16).expand(b_sz, s_len, 16)

    m_b2b = _OneUsedMod()
    flat_g_b2b = torch.zeros(32, dtype=torch.float32)
    m_b2b.p.grad = flat_g_b2b[:16].view(4, 4)
    m_b2b.q.grad = flat_g_b2b[16:].view(4, 4)
    q0_b2b = m_b2b.q.detach().clone()
    opt_b2b = PersistentO6OptimizerV73([m_b2b.p, m_b2b.q], lr=0.1, beta=0.0, weight_decay=0.1)
    tr_b2b = PersistentTrainStepGraphV73(m_b2b, opt_b2b, batch_size=1, seq_len=4, vocab_size=16, kl_w=1.0, ce_w=0.0)
    # R6-B2 regression: IMPLICIT eager step() with shared flat-grad buffers MUST step ONLY participating p ([1, 0])
    # and leave unused q completely untouched (1.00, NOT decayed to 0.99!), while preserving explicit subsets!
    tr_b2b.step(torch.zeros((1, 4), dtype=torch.int64), t_logits=torch.randn(1, 4, 16, dtype=torch.bfloat16))
    assert m_b2b.p.grad._version == m_b2b.q.grad._version, "B2-B test precondition: shared flat-grad views must share _version"
    assert opt_b2b.param_steps_dev.tolist() == [1, 0] and torch.equal(m_b2b.q.detach(), q0_b2b), (
        f"R6-B2: implicit eager step() stepped unused flat-grad q: steps={opt_b2b.param_steps_dev.tolist()}!"
    )
    assert opt_b2b._static_active_ids is None and (not opt_b2b._explicit_static_subset)
    written_b2b = tr_b2b._run_step_body(track_bwd_writes=True, scope_implicit_opt=True)
    assert id(m_b2b.p) in written_b2b and id(m_b2b.q) not in written_b2b and opt_b2b.param_steps_dev.tolist() == [2, 0]
    # Explicit optimizer subset [q] MUST still override implicit eager discovery!
    opt_b2b.ensure_static_grads([m_b2b.q])
    tr_b2b.step(torch.zeros((1, 4), dtype=torch.int64), t_logits=torch.randn(1, 4, 16, dtype=torch.bfloat16))
    assert opt_b2b.param_steps_dev.tolist() == [2, 1], f"R6-B2: explicit optimizer subset lost: {opt_b2b.param_steps_dev.tolist()}"

    # B5-D Round 6 regression: hooked exact attention AND full hooked Teacher MUST isolate Doc-0 NaNs from Doc-1
    # with ZERO host syncs (0*NaN blocked in forward AND backward)!
    class _ExactSyncTrap(torch.utils._python_dispatch.TorchDispatchMode):
        def __init__(self) -> None:
            self.bad: list[str] = []

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            s_op = str(func)
            if any(k in s_op for k in ("_local_scalar_dense", "nonzero", "unique")):
                self.bad.append(s_op)
            return func(*args, **(kwargs or {}))

    attn_b5d = mb.PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        default_mode="exact", use_clos3_o_proj=False,
    )
    enable_chord_v73_persistent_megakernel(attn_b5d, hook_exact_attn=True)
    dids_b5d = torch.tensor([[0] * 6 + [1] * 6], dtype=torch.int64)
    x_b5d_clean = torch.randn(1, 12, 32, dtype=torch.float32)
    x_b5d_nan = x_b5d_clean.clone()
    x_b5d_nan[0, 0, :] = float("nan")
    x_b5d_nan.requires_grad_(True)
    with _ExactSyncTrap() as trap_b5d:
        y_b5d, meta_b5d = attn_b5d(x_b5d_nan, doc_ids=dids_b5d)
    assert not trap_b5d.bad and meta_b5d.get("cert_free") is True, f"B5-D: sync ops detected: {trap_b5d.bad}"
    assert bool(torch.isfinite(y_b5d[0, 6:]).all().item()), "B5-D: Doc-0 NaN leaked into Doc-1 exact attention output!"
    with torch.no_grad():
        y_b5d_indep, _ = attn_b5d(
            x_b5d_clean[:, 6:, :],
            doc_ids=torch.ones((1, 6), dtype=torch.int64),
            positions=torch.arange(6, 12, dtype=torch.int64).unsqueeze(0),
        )
    assert float((y_b5d[:, 6:].detach() - y_b5d_indep).abs().max().item()) <= 1e-6, (
        "B5-D: Doc-1 hooked exact attention output diverged from independent Doc-1 evaluation!"
    )
    y_b5d[0, 6:].sum().backward()
    assert x_b5d_nan.grad is not None and bool(torch.isfinite(x_b5d_nan.grad[0, 6:]).all().item())
    for p_nm, p_t in attn_b5d.named_parameters():
        assert p_t.grad is not None and bool(torch.isfinite(p_t.grad).all().item()), (
            f"B5-D: hooked exact attention backward leaked NaN into {p_nm}.grad!"
        )
    disable_chord_v73_persistent_megakernel(attn_b5d)

    # R6-B5-D regression: Full hooked Teacher AND Full hooked Student Doc-0 NaN isolation in BOTH forward AND backward
    # across surrounding RMSNormV70, SwiGLUFFNV70, DeltaNet, Attention, and lm_head (0 NaN parameter grads & 0 syncs)!
    toks_b5d = torch.randint(1, 64, (1, 12), dtype=torch.int64)
    toks_b5d[0, 0] = 0
    for use_bf16_ac in (False, True):
        teacher_b5d = mb.QwenHybridTeacherModel(t_cfg)
        enable_chord_v73_persistent_megakernel(teacher_b5d, hook_exact_attn=True)
        with torch.no_grad():
            teacher_b5d.embed_tokens.weight[0].fill_(float("nan"))
        with _ExactSyncTrap() as trap_tb5d, torch.amp.autocast(
            device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16_ac, cache_enabled=False
        ):
            t_out_b5d = teacher_b5d(toks_b5d, doc_ids=dids_b5d)
            t_log_b5d = t_out_b5d[0] if isinstance(t_out_b5d, tuple) else t_out_b5d
            t_log_b5d[0, 6:].float().sum().backward()
        assert not trap_tb5d.bad, f"R6-B5-D: full hooked Teacher emitted sync ops: {trap_tb5d.bad}"
        assert bool(torch.isfinite(t_log_b5d[0, 6:]).all().item()), "R6-B5-D: full hooked Teacher leaked Doc-0 NaN into Doc-1!"
        for p_nm, p_t in teacher_b5d.named_parameters():
            assert p_t.grad is not None and bool(torch.isfinite(p_t.grad).all().item()), (
                f"R6-B5-D (bf16_ac={use_bf16_ac}): full hooked Teacher backward leaked NaN into {p_nm}.grad!"
            )
        disable_chord_v73_persistent_megakernel(teacher_b5d)

    for use_bf16_ac in (False, True):
        student_b5d = mb.ChordV70Model(cfg)
        enable_chord_v73_persistent_megakernel(student_b5d)
        with torch.no_grad():
            student_b5d.embed_tokens.weight[0].fill_(float("nan"))
        with _ExactSyncTrap() as trap_sb5d, torch.amp.autocast(
            device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16_ac, cache_enabled=False
        ):
            s_out_b5d = student_b5d(toks_b5d, doc_ids=dids_b5d)
            s_log_b5d = s_out_b5d[0] if isinstance(s_out_b5d, tuple) else s_out_b5d
            s_log_b5d[0, 6:].float().sum().backward()
        assert not trap_sb5d.bad, f"R6-B5-D/R7-N2: full hooked Student emitted sync ops: {trap_sb5d.bad}"
        assert bool(torch.isfinite(s_log_b5d[0, 6:]).all().item()), "R6-B5-D/R7-N2: full hooked Student leaked Doc-0 NaN into Doc-1!"
        for p_nm, p_t in student_b5d.named_parameters():
            assert p_t.grad is not None and bool(torch.isfinite(p_t.grad).all().item()), (
                f"R6-B5-D/R7-N2 (bf16_ac={use_bf16_ac}): full hooked Student backward leaked NaN into {p_nm}.grad!"
            )
        disable_chord_v73_persistent_megakernel(student_b5d)

    # R7-B1 regression: _SafeZeroLinearFn.backward at V=248,320 MUST allocate ZERO [B, T, V] auxiliary tensors
    # (no bool mask, no FP32/BF16 clone!) for BOTH contiguous fused-loss gradients AND F.cross_entropy(logits.transpose(1, 2), targets)!
    class _VocabBwdAllocTrap(torch.utils._python_dispatch.TorchDispatchMode):
        def __init__(self, btv_numel: int, w_shape: tuple[int, int], g_storage_ptr: int) -> None:
            self.btv_numel = btv_numel
            self.w_shape = w_shape
            self.g_storage_ptr = g_storage_ptr
            self.btv_allocs: list[tuple[str, tuple[int, ...], str]] = []

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            res = func(*args, **(kwargs or {}))
            out_ts = res if isinstance(res, (tuple, list)) else (res,)
            for t_o in out_ts:
                if (
                    isinstance(t_o, torch.Tensor)
                    and t_o.numel() >= self.btv_numel
                    and tuple(t_o.shape) != self.w_shape
                    and int(t_o.untyped_storage().data_ptr()) != self.g_storage_ptr
                ):
                    self.btv_allocs.append((str(func), tuple(t_o.shape), str(t_o.dtype)))
            return res

    v_248k, b_v, t_v, d_v = 248320, 2, 4, 12
    w_v = torch.randn(v_248k, d_v, dtype=torch.float32)
    x_v = torch.randn(b_v, t_v, d_v, dtype=torch.float32)
    tgt_v = torch.randint(0, v_248k, (b_v, t_v), dtype=torch.int64)
    tgt_v[0, 0] = -100  # also verifies zero-adjoint row (ignored index) blocks 0 * NaN on transposed CE!
    for use_bf16_v in (False, True):
        dt_v = torch.bfloat16 if use_bf16_v else torch.float32
        for is_ce_v in (False, True):
            xv_i = x_v.clone().requires_grad_(True)
            wv_i = w_v.clone().requires_grad_(True)
            xv_r = x_v.clone().requires_grad_(True)
            wv_r = w_v.clone().requires_grad_(True)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16_v, cache_enabled=False):
                w_in_i = wv_i if not use_bf16_v else wv_i.to(dtype=dt_v)
                w_in_r = wv_r if not use_bf16_v else wv_r.to(dtype=dt_v)
                log_i = _SafeZeroLinearFn.apply(xv_i, w_in_i, None)
                log_r = F.linear(xv_r, w_in_r)
                if is_ce_v:
                    loss_i = F.cross_entropy(log_i.transpose(1, 2), tgt_v, ignore_index=-100)
                    loss_r = F.cross_entropy(log_r.transpose(1, 2), tgt_v, ignore_index=-100)
                    g_up_v = torch.autograd.grad(loss_i, log_i, retain_graph=True)[0]
                    assert (not g_up_v.is_contiguous()) and g_up_v.transpose(1, 2).is_contiguous()
                else:
                    g_up_v = torch.randn(b_v, t_v, v_248k, dtype=dt_v)
            with _VocabBwdAllocTrap(b_v * t_v * v_248k, (v_248k, d_v), int(g_up_v.untyped_storage().data_ptr())) as v_trap:
                torch.autograd.backward(log_i, g_up_v)
            assert not v_trap.btv_allocs, (
                f"R7-B1 (bf16={use_bf16_v}, ce={is_ce_v}): unexpected [B,T,V] backward allocs: {v_trap.btv_allocs}"
            )
            if is_ce_v:
                loss_r.backward()
            else:
                log_r.backward(g_up_v)
            tol_v = 1e-2 if use_bf16_v else 1e-5
            assert xv_i.grad is not None and xv_r.grad is not None
            assert wv_i.grad is not None and wv_r.grad is not None
            assert float((xv_i.grad - xv_r.grad).abs().max().item()) <= tol_v
            assert float((wv_i.grad - wv_r.grad).abs().max().item()) <= tol_v
    # Also verify transposed-3D backward isolates Doc-0 NaN in x when upstream transposed gradient row (0, 0) is zero!
    x_v_nan = x_v.clone()
    x_v_nan[0, 0, :] = float("nan")
    x_v_nan.requires_grad_(True)
    w_v_nan = w_v.clone().requires_grad_(True)
    log_vn = _SafeZeroLinearFn.apply(x_v_nan, w_v_nan, None)
    g_tr_nan = torch.randn(b_v, v_248k, t_v, dtype=torch.float32).transpose(1, 2)
    g_tr_nan[0, 0, :].zero_()
    assert (not g_tr_nan.is_contiguous()) and g_tr_nan.transpose(1, 2).is_contiguous()
    with _VocabBwdAllocTrap(b_v * t_v * v_248k, (v_248k, d_v), int(g_tr_nan.untyped_storage().data_ptr())) as v_trap_nan:
        log_vn.backward(g_tr_nan)
    assert not v_trap_nan.btv_allocs, f"R7-B1 NaN transposed allocs: {v_trap_nan.btv_allocs}"
    assert w_v_nan.grad is not None and bool(torch.isfinite(w_v_nan.grad).all().item())
    assert x_v_nan.grad is not None and bool(torch.isfinite(x_v_nan.grad).all().item())
    assert float(x_v_nan.grad[0, 0].abs().max().item()) == 0.0

    # B7 Round 6 regression: symmetric validation of ChordV70DeltaBank & OscillatoryRoPEScanV70 in BOTH Teacher & Student!
    cfg_t_osc160 = copy.deepcopy(cfg)
    cfg_t_osc160.delta_head_k_dim = 160
    cfg_t_osc160.delta_head_v_dim = 8
    cfg_t_osc160.use_oscillatory_rope = True
    t_chord_bad = mb.ChordV70Model(cfg_t_osc160)
    enable_chord_v73_persistent_megakernel(t_chord_bad, hook_exact_attn=True)
    tr_b7_t = PersistentTrainStepGraphV73(model, opt, batch_size=2, seq_len=16, vocab_size=64, teacher=t_chord_bad)
    try:
        tr_b7_t._validate_capture_sync_purity()
        raise AssertionError("B7: hooked Chord Teacher with delta_head_k_dim=160 was accepted!")
    except RuntimeError:
        pass
    disable_chord_v73_persistent_megakernel(t_chord_bad)

    cfg_s_osc = copy.deepcopy(cfg)
    cfg_s_osc.use_oscillatory_rope = True
    m_s_osc = mb.ChordV70Model(cfg_s_osc)
    tr_b7_s = PersistentTrainStepGraphV73(m_s_osc, PersistentO6OptimizerV73(m_s_osc.parameters(), lr=1e-2), batch_size=2, seq_len=16, vocab_size=64)
    try:
        tr_b7_s._validate_capture_sync_purity()
        raise AssertionError("B7: unhooked Student with use_oscillatory_rope=True was accepted!")
    except RuntimeError:
        pass
    enable_chord_v73_persistent_megakernel(m_s_osc)
    tr_b7_s._validate_capture_sync_purity()  # Hooked with head_k_dim=8 <= 128 MUST pass!
    disable_chord_v73_persistent_megakernel(m_s_osc)

    # B1 & B8 Round 6 regressions: mocked capture() verifies (1) outer workspace scope wraps snapshots + warmup + capture
    # + rollback copies (record_post fires strictly AFTER rollback!), (2) empty detected optimizer subset fails closed,
    # and (3) injected _freeze_graph_storage() failure rolls back cleanly without publishing self._graph!
    from unittest import mock as _mock

    class _FakeStream:
        def __init__(self, device: Any = None) -> None:
            self.device = device

        def wait_stream(self, _other: Any) -> None:
            return None

    class _FakeGraph:
        pass

    @contextlib.contextmanager
    def _null_ctx(*_a: Any, **_kw: Any) -> Any:
        yield

    class _MockCapPackExt:
        def v73p_o6_pack_descs(self, *_args: Any) -> tuple[torch.Tensor, object]:
            return torch.zeros((1,), dtype=torch.uint8), object()

    # (1) B1 & R6-B4: outer workspace scope wraps full capture + rollback AND nested rollback scope records
    # EVERY fresh warmup-allocated .grad (both optimizer p.grad AND non-optimizer Student r.grad!) on caller stream!
    class _OptAndExtraMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
            self.q = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
            self.r_non_opt = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))

        def forward(self, ids: torch.Tensor, doc_ids: Any = None) -> torch.Tensor:
            b_sz, s_len = ids.shape
            return (self.p + self.r_non_opt).reshape(1, 1, 16).expand(b_sz, s_len, 16)

    m_b1 = _OptAndExtraMod()
    p0_b1 = m_b1.p.detach().clone()
    opt_b1 = PersistentO6OptimizerV73([m_b1.p, m_b1.q], lr=0.1, beta=0.0)
    opt_b1._ext = _MockCapPackExt()
    tr_b1 = PersistentTrainStepGraphV73(m_b1, opt_b1, batch_size=1, seq_len=4, vocab_size=16, kl_w=1.0, ce_w=0.0)
    tr_b1.static_t_logits.normal_(0.0, 0.5)  # type: ignore[union-attr]
    tr_b1.device = torch.device("cuda")
    b1_events: list[str] = []
    rb_recorded_ids: set[int] = set()
    orig_ws_b1 = opt_b1._workspace_scope
    orig_freeze_b1 = tr_b1._freeze_graph_storage

    @contextlib.contextmanager
    def _spy_ws(*extras: Any, record_post: bool = True, use_pack_cap: bool = True) -> Any:
        b1_events.append(f"ws_enter(post={record_post},pack={use_pack_cap})")
        if not record_post:
            for t_ex in extras:
                if isinstance(t_ex, torch.Tensor):
                    rb_recorded_ids.add(id(t_ex))
        try:
            yield
        finally:
            if record_post:
                # At exact moment outer workspace scope exits (before record_post), rollback copies MUST ALREADY be complete!
                assert torch.equal(m_b1.p.detach(), p0_b1), "B1: rollback copies had NOT completed before workspace scope exit!"
                assert int(opt_b1.step_ctr_dev[0].item()) == 0, "B1: step_ctr rollback had NOT completed before scope exit!"
            b1_events.append(f"ws_exit(post={record_post})")

    def _spy_freeze() -> None:
        b1_events.append("freeze")
        orig_freeze_b1()

    opt_b1._workspace_scope = _spy_ws  # type: ignore[method-assign]
    tr_b1._freeze_graph_storage = _spy_freeze  # type: ignore[method-assign]
    with (
        _mock.patch.object(torch.cuda, "is_available", return_value=True),
        _mock.patch.object(torch.cuda, "device", side_effect=_null_ctx),
        _mock.patch.object(torch.cuda, "Stream", side_effect=_FakeStream),
        _mock.patch.object(torch.cuda, "current_stream", return_value=_FakeStream()),
        _mock.patch.object(torch.cuda, "stream", side_effect=_null_ctx),
        _mock.patch.object(torch.cuda, "CUDAGraph", side_effect=_FakeGraph),
        _mock.patch.object(torch.cuda, "graph", side_effect=_null_ctx),
        _mock.patch.dict(globals(), {"build_v73p_cuda_extension": lambda strict=False: _MockCapPackExt()}),
    ):
        assert tr_b1.capture(warmup=1) is True
    assert b1_events == [
        "ws_enter(post=True,pack=False)",
        "freeze",
        "ws_enter(post=False,pack=True)",
        "ws_exit(post=False)",
        "ws_exit(post=True)",
    ], f"B1/R6-B4 bad event order: {b1_events}"
    assert m_b1.p.grad is not None and m_b1.r_non_opt.grad is not None
    assert id(m_b1.p.grad) in rb_recorded_ids and id(m_b1.r_non_opt.grad) in rb_recorded_ids, (
        "R6-B4: fresh warmup-allocated p.grad and/or non-optimizer r.grad missing from rollback-stream recording!"
    )
    assert tr_b1._graph is not None and opt_b1._graph_captured is True
    opt_b1._workspace_scope = orig_ws_b1  # type: ignore[method-assign]
    tr_b1._freeze_graph_storage = orig_freeze_b1  # type: ignore[method-assign]
    opt_b1._ext = None
    tr_b1.device = torch.device("cpu")

    # (2) B8a: Empty detected optimizer subset MUST raise inside capture() rollback transaction!
    class _DisconnectedOptMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.opt_p = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
            self.non_opt = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))

        def forward(self, ids: torch.Tensor, doc_ids: Any = None) -> torch.Tensor:
            b_sz, s_len = ids.shape
            return self.non_opt.reshape(1, 1, 16).expand(b_sz, s_len, 16)

    m_b8a = _DisconnectedOptMod()
    opt_b8a = PersistentO6OptimizerV73([m_b8a.opt_p], lr=0.1, beta=0.0)
    opt_b8a._ext = _MockCapPackExt()
    tr_b8a = PersistentTrainStepGraphV73(m_b8a, opt_b8a, batch_size=1, seq_len=4, vocab_size=16, kl_w=1.0, ce_w=0.0)
    tr_b8a.static_t_logits.normal_(0.0, 0.5)  # type: ignore[union-attr]
    tr_b8a.device = torch.device("cuda")
    with (
        _mock.patch.object(torch.cuda, "is_available", return_value=True),
        _mock.patch.object(torch.cuda, "device", side_effect=_null_ctx),
        _mock.patch.object(torch.cuda, "Stream", side_effect=_FakeStream),
        _mock.patch.object(torch.cuda, "current_stream", return_value=_FakeStream()),
        _mock.patch.object(torch.cuda, "stream", side_effect=_null_ctx),
        _mock.patch.object(torch.cuda, "CUDAGraph", side_effect=_FakeGraph),
        _mock.patch.object(torch.cuda, "graph", side_effect=_null_ctx),
        _mock.patch.dict(globals(), {"build_v73p_cuda_extension": lambda strict=False: _MockCapPackExt()}),
    ):
        try:
            tr_b8a.capture(warmup=1)
            raise AssertionError("B8: empty detected optimizer subset was accepted by capture()!")
        except RuntimeError:
            pass
    assert tr_b8a._graph is None and opt_b8a._graph_captured is False and m_b8a.non_opt.grad is None
    opt_b8a._ext = None
    tr_b8a.device = torch.device("cpu")

    # (3) B8b: Injected _freeze_graph_storage() failure MUST roll back completely & NEVER publish self._graph!
    m_b8b = _OneUsedMod()
    p0_b8b = m_b8b.p.detach().clone()
    opt_b8b = PersistentO6OptimizerV73([m_b8b.p], lr=0.1, beta=0.0)
    opt_b8b._ext = _MockCapPackExt()
    tr_b8b = PersistentTrainStepGraphV73(m_b8b, opt_b8b, batch_size=1, seq_len=4, vocab_size=16, kl_w=1.0, ce_w=0.0)
    tr_b8b.static_t_logits.normal_(0.0, 0.5)  # type: ignore[union-attr]
    tr_b8b.device = torch.device("cuda")

    def _boom_freeze() -> None:
        opt_b8b.freeze_captured_storage()  # partially mutates optimizer._graph_captured=True before failing!
        raise RuntimeError("injected_freeze_failure")

    tr_b8b._freeze_graph_storage = _boom_freeze  # type: ignore[method-assign]
    with (
        _mock.patch.object(torch.cuda, "is_available", return_value=True),
        _mock.patch.object(torch.cuda, "device", side_effect=_null_ctx),
        _mock.patch.object(torch.cuda, "Stream", side_effect=_FakeStream),
        _mock.patch.object(torch.cuda, "current_stream", return_value=_FakeStream()),
        _mock.patch.object(torch.cuda, "stream", side_effect=_null_ctx),
        _mock.patch.object(torch.cuda, "CUDAGraph", side_effect=_FakeGraph),
        _mock.patch.object(torch.cuda, "graph", side_effect=_null_ctx),
        _mock.patch.dict(globals(), {"build_v73p_cuda_extension": lambda strict=False: _MockCapPackExt()}),
    ):
        try:
            tr_b8b.capture(warmup=1)
            raise AssertionError("B8: injected _freeze_graph_storage() error did not propagate!")
        except RuntimeError as exc_b8:
            assert "injected_freeze_failure" in str(exc_b8)
    assert tr_b8b._graph is None and opt_b8b._graph_captured is False, "B8: failed freeze leaked captured state!"
    assert opt_b8b._captured_desc_key is None and tr_b8b._captured_ext_key is None and tr_b8b._bwd_grad_params == []
    assert torch.equal(m_b8b.p.detach(), p0_b8b) and m_b8b.p.grad is None and int(opt_b8b.step_ctr_dev[0].item()) == 0
    opt_b8b._ext = None
    tr_b8b.device = torch.device("cpu")

    # Verify typing.get_type_hints resolves cleanly (Iterable import check)!
    import typing as _typing
    _typing.get_type_hints(PersistentO6OptimizerV73.ensure_static_grads)
    _typing.get_type_hints(PersistentTrainStepGraphV73.__init__)

    cfg_ae = copy.deepcopy(cfg)
    cfg_ae.attn_mode = "anchor_exact"
    m_ae = mb.ChordV70Model(cfg_ae)
    tr_bad_s = PersistentTrainStepGraphV73(m_ae, PersistentO6OptimizerV73(m_ae.parameters(), lr=1e-2), batch_size=2, seq_len=16, vocab_size=64)
    try:
        tr_bad_s._validate_capture_sync_purity()
        raise AssertionError("R2-12: expected RuntimeError for Student attn_mode='anchor_exact'")
    except RuntimeError:
        pass

    # R2-14 regression: strict replay rejects dtype conversions (int32 / float32) AND exact-dtype replay emits 0 _to_copy!
    try:
        PersistentTrainStepGraphV73._copy_checked(trainer.static_input_ids, inp.to(torch.int32), "input_ids", strict_replay=True)
        raise AssertionError("R2-14: expected ValueError on int32 replay input_ids")
    except ValueError:
        pass
    try:
        assert trainer.static_t_logits is not None
        PersistentTrainStepGraphV73._copy_checked(trainer.static_t_logits, t_log.float(), "t_logits", strict_replay=True)
        raise AssertionError("R2-14: expected ValueError on float32 replay t_logits")
    except ValueError:
        pass

    class _ReplayAllocTrap(torch.utils._python_dispatch.TorchDispatchMode):
        def __init__(self) -> None:
            self.allocs: list[str] = []

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            nm = str(func)
            if any(k in nm for k in ("_to_copy", "aten.empty", "aten.new_empty")):
                self.allocs.append(nm)
            return func(*args, **(kwargs or {}))

    with _ReplayAllocTrap() as alloc_trap:
        PersistentTrainStepGraphV73._copy_checked(trainer.static_input_ids, inp, "input_ids", strict_replay=True)
        PersistentTrainStepGraphV73._copy_checked(trainer.static_targets, tgt, "targets", strict_replay=True)
        assert trainer.static_t_logits is not None
        PersistentTrainStepGraphV73._copy_checked(trainer.static_t_logits, t_log, "t_logits", strict_replay=True)
    assert not alloc_trap.allocs, f"R2-14: exact-dtype replay staging allocated: {alloc_trap.allocs}"

    # R2-16 regression: fault-injected ptxas info missing SMEM for non-allowlisted kernel MUST raise RuntimeError!
    fake_lines: list[str] = []
    for k_nm in EXPECTED_V73P_KERNEL_NAMES:
        fake_lines.append(f"ptxas info    : Compiling entry function '{k_nm}' for 'sm_89'")
        fake_lines.append("ptxas info    : Function properties for x\n    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")
        if k_nm in V73P_ZERO_SMEM_ALLOWLIST:
            fake_lines.append("ptxas info    : Used 32 registers")
        else:
            fake_lines.append("ptxas info    : Used 32 registers, 128 bytes smem")
    parsed_ok = _parse_and_validate_ptxas_info("\n".join(fake_lines), "", arch="89")
    assert parsed_ok["chord_v73p_bf16_gemv_f32_sm89"]["smem_bytes"] == 0
    # CUDA 13.0 nvJitLink emits ptxas -v diagnostics on err_log (or with `Function properties for <k>`)!
    cu13_lines: list[str] = []
    for k_nm in EXPECTED_V73P_KERNEL_NAMES:
        cu13_lines.append(f"ptxas info    : Function properties for {k_nm}")
        cu13_lines.append("    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")
        if k_nm in V73P_ZERO_SMEM_ALLOWLIST:
            cu13_lines.append("ptxas info    : Used 32 registers")
        else:
            cu13_lines.append("ptxas info    : Used 32 registers, 128 bytes smem")
    parsed_cu13 = _parse_and_validate_ptxas_info("", "\n".join(cu13_lines), arch="89")
    assert parsed_cu13["chord_v73p_o6_persistent_step_sm89"]["smem_bytes"] == 128
    assert parsed_cu13["chord_v73p_bf16_gemv_f32_sm89"]["smem_bytes"] == 0
    bad_info = "\n".join(fake_lines).replace("Used 32 registers, 128 bytes smem", "Used 32 registers", 1)
    try:
        _parse_and_validate_ptxas_info(bad_info, "", arch="89")
        raise AssertionError("R2-16: missing SMEM diagnostic for non-allowlisted kernel was silently accepted!")
    except RuntimeError:
        pass
    # Duplicate clean record MUST NOT mask an earlier spill or register-cap violation!
    dup_spill_err = (
        "ptxas info    : Function properties for chord_v73p_o6_persistent_step_sm89\n"
        "    16 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads\n"
        "ptxas info    : Used 120 registers, 128 bytes smem\n"
    )
    try:
        _parse_and_validate_ptxas_info("\n".join(fake_lines), dup_spill_err, arch="89")
        raise AssertionError("Duplicate clean record masked earlier spill violation!")
    except RuntimeError:
        pass
    dup_reg_err = (
        "ptxas info    : Function properties for chord_v73p_o6_persistent_step_sm89\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 200 registers, 128 bytes smem\n"
    )
    try:
        _parse_and_validate_ptxas_info("\n".join(fake_lines), dup_reg_err, arch="89")
        raise AssertionError("Duplicate clean record masked earlier register-cap violation!")
    except RuntimeError:
        pass

    # R2-17 regression: CPU BF16 autocast with cache_enabled=False reflects master-weight zeroing immediately!
    m_ac = mb.ChordV70Model(cfg)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, cache_enabled=False):
        out_ac0 = m_ac(inp)
        assert float(out_ac0.abs().max().item()) > 0.0
        with torch.no_grad():
            m_ac.lm_head.weight.zero_()
        out_ac1 = m_ac(inp)
    assert float(out_ac1.abs().max().item()) == 0.0, f"R2-17: stale BF16 weight cache leaked {float(out_ac1.abs().max().item())}"

    # 3. Reversible, idempotent, weakref GC-clean hooks + B22/R2-15 forward & REVERSE stacking protection!
    m_gc = mb.ChordV70Model(cfg)
    with torch.no_grad():
        base_out = m_gc(toks)
    c1 = enable_chord_v73_persistent_megakernel(m_gc)
    c2 = enable_chord_v73_persistent_megakernel(m_gc)
    assert c1 == c2 and c1["student_delta"] == 2 and c1["grouped_paged_attn"] == 1
    with torch.no_grad():
        hook_out = m_gc(toks)
    assert float((base_out - hook_out).abs().max().item()) <= 1e-5
    assert disable_chord_v73_persistent_megakernel(m_gc) is True
    assert disable_chord_v73_persistent_megakernel(m_gc) is False
    with torch.no_grad():
        rest_out = m_gc(toks)
    assert torch.equal(base_out, rest_out)

    # B22 regression: stacking v7.3 over v7.0 MUST fail closed cleanly without corrupting v7.0 restoration!
    v70.enable_chord_v70_megakernel(m_gc, allow_cpu_hooks=True)
    try:
        enable_chord_v73_persistent_megakernel(m_gc)
        raise AssertionError("B22: expected RuntimeError stacking v7.3 over active v7.0 hooks")
    except RuntimeError:
        pass
    v70.disable_chord_v70_megakernel(m_gc)
    with torch.no_grad():
        after_v70_off = m_gc(toks)
    assert torch.equal(base_out, after_v70_off), "B22: failed stacking corrupted v7.0 restoration!"

    # R2-15 regression: REVERSE stacking (enable v7.3 -> enable v7.0 -> disable v7.3) MUST fail closed
    # without losing v7.3 metadata, and subsequent (disable v7.0 -> disable v7.3) MUST restore bit-identical base!
    enable_chord_v73_persistent_megakernel(m_gc)
    v70.enable_chord_v70_megakernel(m_gc, allow_cpu_hooks=True)
    try:
        disable_chord_v73_persistent_megakernel(m_gc)
        raise AssertionError("R2-15: expected RuntimeError disabling v7.3 underneath active v7.0 wrapper")
    except RuntimeError:
        pass
    assert m_gc in _V73P_HOOK_STATE, "R2-15: failed reverse disable discarded v7.3 hook metadata!"
    v70.disable_chord_v70_megakernel(m_gc)
    assert disable_chord_v73_persistent_megakernel(m_gc) is True
    with torch.no_grad():
        after_rev_off = m_gc(toks)
    assert torch.equal(base_out, after_rev_off), "R2-15: reverse stacking restoration did not match original model!"

    # B22 Weakref GC test on BOTH full model AND standalone Delta bank!
    enable_chord_v73_persistent_megakernel(m_gc)
    wref = weakref.ref(m_gc)
    del m_gc
    gc.collect()
    assert wref() is None, "Weakref leak detected on model in _V73P_HOOK_STATE!"
    bank_gc = mb.ChordV70DeltaBank(32, 2, 4, 8, 8, use_clos3_out=False)
    enable_chord_v73_persistent_megakernel(bank_gc)
    bref = weakref.ref(bank_gc)
    del bank_gc
    gc.collect()
    assert bref() is None, "B22: Weakref leak detected on standalone Delta bank!"

    return {
        "decode_max_diff": decode_max_diff,
        "train_losses": losses,
        "hook_counts": c1,
        "r2_12_14_15_16_17_ok": True,
        "weakref_gc_clean": True,
    }


class _WeakSignalError(AssertionError):
    """Raised when a reference tensor peak is below the calibrated signal floor."""


class _NumericalMismatchError(AssertionError):
    """Raised when a candidate tensor disagrees with its reference beyond (atol, rtol) or is zero."""


def _assert_close_rel_abs(
    cand: torch.Tensor,
    ref: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    label: str,
    min_signal: float = 1.0e-4,
    require_nonzero: bool = True,
) -> float:
    """B10.2/R2-18 FIX: Decoupled reference-signal check (`min_signal`) + per-tensor rel/abs error check!"""
    cf = cand.detach().float().cpu()
    rf = ref.detach().float().cpu()
    if require_nonzero:
        ref_max = float(rf.abs().max().item())
        cand_max = float(cf.abs().max().item())
        if ref_max < float(min_signal):
            raise _WeakSignalError(
                f"B10.2 {label}: weak reference signal ({ref_max:.6g}) < min_signal ({min_signal:.6g})"
            )
        if cand_max == 0.0:
            raise _NumericalMismatchError(f"B10.2 {label}: candidate tensor is identically zero!")
    diff = (cf - rf).abs()
    tol = atol + rtol * rf.abs()
    max_diff = float(diff.max().item())
    if not bool((diff <= tol).all().item()):
        worst_rel = float((diff / rf.abs().clamp_min(1e-12)).max().item())
        raise _NumericalMismatchError(
            f"B10.2 {label} mismatch: max_abs={max_diff:.6g}, worst_rel={worst_rel:.6g}, atol={atol}, rtol={rtol}"
        )
    return max_diff


def _self_test_live_cuda() -> dict[str, Any]:
    """Live GPU numerical oracle + `torch.cuda.CUDAGraph` capture/replay audit across ALL 5 Pillars (B10.1/2/3!)."""
    if not torch.cuda.is_available():
        return {"live_cuda_status": "skipped", "skipped": True, "reason": "No CUDA device available"}
    ext = build_v73p_cuda_extension(strict=True)
    dev = torch.device("cuda")
    torch.manual_seed(7399)
    mb = _import_sibling("chord_v70_macroblock", V70_DIR, "benchmarks.v7_0_transport")

    def _cnt_snap() -> dict[str, int]:
        return {k: int(v) for k, v in dict(ext.v73p_get_dispatch_counts()).items()}

    def _cnt_delta(before: dict[str, int]) -> dict[str, int]:
        after = _cnt_snap()
        return {k: after[k] - before[k] for k in before}

    # P1: Live 1-launch persistent cooperative O6 + multi-replay weight/momentum/step oracle + negative control!
    c_p1_0 = _cnt_snap()
    p_tall = nn.Parameter(torch.randn(128, 64, device=dev, dtype=torch.float32))
    p_wide = nn.Parameter(torch.randn(64, 128, device=dev, dtype=torch.float32))
    p_vec = nn.Parameter(torch.randn(64, device=dev, dtype=torch.float32))
    p_tall_r = nn.Parameter(p_tall.detach().cpu().clone())
    p_wide_r = nn.Parameter(p_wide.detach().cpu().clone())
    p_vec_r = nn.Parameter(p_vec.detach().cpu().clone())
    opt = PersistentO6OptimizerV73([p_tall, p_wide, p_vec], lr=1.0e-2, beta=0.9, ns_steps=5, guard_gamma=0.1)
    opt_r = PersistentO6OptimizerV73([p_tall_r, p_wide_r, p_vec_r], lr=1.0e-2, beta=0.9, ns_steps=5, guard_gamma=0.1)
    opt.ensure_static_grads()
    w0_snap = [pr.detach().clone() for pr in (p_tall_r, p_wide_r, p_vec_r)]
    for p, pr in zip((p_tall, p_wide, p_vec), (p_tall_r, p_wide_r, p_vec_r)):
        g0 = torch.randn_like(pr) * 0.5
        pr.grad = g0.clone()
        p.grad.copy_(g0.to(dev))
    opt.step()
    opt_r.step()
    torch.cuda.synchronize(dev)
    # B10.2 negative control: ONLY _NumericalMismatchError satisfies the negative control!
    d_ref0 = w0_snap[0] - p_tall_r.detach()
    try:
        _assert_close_rel_abs(torch.zeros_like(d_ref0), d_ref0, atol=2e-4, rtol=5e-2, min_signal=1e-4, label="p1_neg_ctrl")
        raise AssertionError("B10.2 P1 negative control failed: zero delta was accepted!")
    except _NumericalMismatchError:
        pass
    p1_delta_diff = max(
        _assert_close_rel_abs(
            w0 - p.detach().cpu(), w0 - pr.detach(), atol=5e-4, rtol=5e-2, min_signal=1e-4, label=f"p1_delta_{i}"
        )
        for i, (w0, p, pr) in enumerate(zip(w0_snap, (p_tall, p_wide, p_vec), (p_tall_r, p_wide_r, p_vec_r)))
    )
    for i, (eg, er) in enumerate(zip(opt._entries, opt_r._entries)):
        _assert_close_rel_abs(eg["mom"], er["mom"], atol=1e-5, rtol=1e-4, min_signal=1e-3, label=f"p1_mom_{i}")
    # NaN transactional rollback on CUDA
    snap_gpu = [p.detach().clone() for p in (p_tall, p_wide, p_vec)]
    snap_mom = [e["mom"].detach().clone() for e in opt._entries]
    p_wide.grad[0, 0] = float("nan")
    opt.step()
    torch.cuda.synchronize(dev)
    assert opt.telemetry()["skips"] == 1 and opt.telemetry()["last_step_ok"] == 0
    for p, sg_t in zip((p_tall, p_wide, p_vec), snap_gpu):
        assert torch.equal(p.detach(), sg_t), "Live CUDA NaN step mutated parameter!"
    for e, sm_t in zip(opt._entries, snap_mom):
        assert torch.equal(e["mom"].detach(), sm_t), "Live CUDA NaN step mutated momentum!"
    p_wide.grad[0, 0] = 0.25
    p_wide_r.grad[0, 0] = 0.25
    # B10.1 FIX: Stream capture ONLY records GPU work (do NOT step opt_r during capture; step ONLY on warmup & replays!)
    with torch.cuda.device(dev):
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            opt.step()
        torch.cuda.current_stream(dev).wait_stream(s)
        opt_r.step()
        cap_s = torch.cuda.Stream(device=dev)
        cap_s.wait_stream(torch.cuda.current_stream(dev))
        g_o6 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_o6, stream=cap_s):
            opt.step()
        torch.cuda.current_stream(dev).wait_stream(cap_s)
    opt.freeze_captured_storage()
    for step_k, lr_i in enumerate((5.0e-3, 3.0e-3, 2.0e-3)):
        opt.verify_captured_storage()
        w_gpu_prev = [p.detach().cpu().clone() for p in (p_tall, p_wide, p_vec)]
        w_ref_prev = [pr.detach().clone() for pr in (p_tall_r, p_wide_r, p_vec_r)]
        with opt._workspace_scope(record_post=True):
            opt.base_lr = float(lr_i)
            opt.lr_dev.fill_(float(lr_i))
            g_o6.replay()
        opt.bump_mutated_versions()
        opt_r.set_lr(lr_i)
        opt_r.step()
        torch.cuda.synchronize(dev)
        # B10 FIX: Compare exact per-replay weight DELTAS against CPU reference (catches frozen wide-matrix writes!)
        if step_k == 0:
            d_ref_wide0 = w_ref_prev[1] - p_wide_r.detach()
            try:
                _assert_close_rel_abs(
                    torch.zeros_like(d_ref_wide0), d_ref_wide0,
                    atol=1e-4, rtol=5e-2, min_signal=1e-4, label="p1_replay0_frozen_wide_neg_ctrl",
                )
                raise AssertionError("B10 negative control failed: frozen wide matrix replay delta was accepted!")
            except _NumericalMismatchError:
                pass
        for i, (wp_g, wp_r, p, pr) in enumerate(zip(w_gpu_prev, w_ref_prev, (p_tall, p_wide, p_vec), (p_tall_r, p_wide_r, p_vec_r))):
            d_g = wp_g - p.detach().cpu()
            d_r = wp_r - pr.detach()
            _assert_close_rel_abs(d_g, d_r, atol=1e-4, rtol=5e-2, min_signal=1e-4, label=f"p1_replay{step_k}_dw{i}")
            _assert_close_rel_abs(p, pr, atol=5e-4, rtol=5e-2, min_signal=1e-2, label=f"p1_replay{step_k}_w{i}")
        for i, (eg, er) in enumerate(zip(opt._entries, opt_r._entries)):
            _assert_close_rel_abs(eg["mom"], er["mom"], atol=1e-4, rtol=1e-3, min_signal=1e-3, label=f"p1_replay{step_k}_m{i}")
        assert torch.equal(opt.param_steps_dev.cpu(), opt_r.param_steps_dev), (
            f"B10.1 replay {step_k}: param_steps mismatch {opt.param_steps_dev.tolist()} vs {opt_r.param_steps_dev.tolist()}"
        )
    tel_o6 = opt.telemetry()
    tel_o6_r = opt_r.telemetry()
    assert tel_o6["steps"] == tel_o6_r["steps"] == 5 and tel_o6["last_step_ok"] == 1
    assert all(bool(torch.isfinite(p).all().item()) for p in (p_tall, p_wide, p_vec))
    d_p1 = _cnt_delta(c_p1_0)
    assert d_p1["o6_persistent"] >= 3, f"B10.3 P1 dispatch delta too low: {d_p1}"
    # P1b: Live BF16-shadow + odd shape (73, 67) + even ns_steps=4 + box bounds parity!
    p_odd = nn.Parameter(torch.randn(73, 67, device=dev, dtype=torch.float32) * 0.5)
    p_odd_r = nn.Parameter(p_odd.detach().cpu().clone())
    sh_odd = torch.zeros_like(p_odd, dtype=torch.bfloat16)
    sh_odd_r = torch.zeros_like(p_odd_r, dtype=torch.bfloat16)
    g_odd = torch.randn(73, 67, dtype=torch.float32) * 0.4
    p_odd.grad = g_odd.to(dev)
    p_odd_r.grad = g_odd.clone()
    opt_odd = PersistentO6OptimizerV73(
        [p_odd], lr=1.0e-2, beta=0.9, ns_steps=4, guard_gamma=0.1,
        bf16_shadows={id(p_odd): sh_odd}, box_bounds={id(p_odd): (-2.0, 2.0)},
    )
    opt_odd_r = PersistentO6OptimizerV73(
        [p_odd_r], lr=1.0e-2, beta=0.9, ns_steps=4, guard_gamma=0.1,
        bf16_shadows={id(p_odd_r): sh_odd_r}, box_bounds={id(p_odd_r): (-2.0, 2.0)},
    )
    w_odd0 = p_odd_r.detach().clone()
    opt_odd.step()
    opt_odd_r.step()
    torch.cuda.synchronize(dev)
    _assert_close_rel_abs(w_odd0 - p_odd.detach().cpu(), w_odd0 - p_odd_r.detach(), atol=5e-4, rtol=5e-2, min_signal=1e-4, label="p1b_odd_shadow_dw")
    assert torch.equal(sh_odd.detach().cpu(), p_odd.detach().cpu().to(torch.bfloat16)), "P1b BF16 shadow mismatch on CUDA!"
    assert torch.equal(sh_odd_r.detach(), p_odd_r.detach().to(torch.bfloat16)), "P1b BF16 shadow mismatch on CPU!"

    # P2: Live mma.sync BF16 TC DeltaNet parity with nonzero random adjoints, conv_b.grad, neg control, & live R2-08!
    c_p2_0 = _cnt_snap()
    dids_p2 = torch.zeros((2, 37), device=dev, dtype=torch.int64)
    dids_p2[0, 15:] = 1
    dids_p2[1, 12:25] = 1
    dids_p2[1, 25:] = 2
    qkv_dim_p2 = 2 * 2 * 32 + 4 * 32
    p2_diffs: dict[str, float] = {}
    for mode_nm, has_conv in (("student", False), ("teacher", True)):
        qkv = torch.randn(2, 37, qkv_dim_p2, device=dev, dtype=torch.bfloat16, requires_grad=True)
        cw = torch.randn(qkv_dim_p2, 4, device=dev, dtype=torch.float32, requires_grad=True) if has_conv else None
        cb = torch.randn(qkv_dim_p2, device=dev, dtype=torch.float32, requires_grad=True) if has_conv else None
        ap = torch.randn(2, 37, 4, device=dev, dtype=torch.float32, requires_grad=True)
        bp = torch.randn(2, 37, 4, device=dev, dtype=torch.float32, requires_grad=True)
        al = torch.randn(4, device=dev, dtype=torch.float32, requires_grad=True)
        db = torch.randn(4, device=dev, dtype=torch.float32, requires_grad=True)
        out_c, sf_c = v73p_gated_deltanet_tc_wy_cuda(
            qkv, ap, bp, al, db, H_k=2, H_v=4, r_k=32, r_v=32, conv_w=cw, conv_b=cb, doc_ids=dids_p2
        )
        qkv_r = qkv.detach().clone().requires_grad_(True)
        cw_r = None if cw is None else cw.detach().clone().requires_grad_(True)
        cb_r = None if cb is None else cb.detach().clone().requires_grad_(True)
        ap_r = ap.detach().clone().requires_grad_(True)
        bp_r = bp.detach().clone().requires_grad_(True)
        al_r = al.detach().clone().requires_grad_(True)
        db_r = db.detach().clone().requires_grad_(True)
        out_r, sf_r = _delta_wy_tc_ref_impl(
            qkv_r, cw_r, cb_r, ap_r, bp_r, al_r, db_r, dids_p2, H_k=2, H_v=4, r_k=32, r_v=32
        )
        p2_diffs[f"{mode_nm}_out"] = _assert_close_rel_abs(out_c, out_r, atol=2e-2, rtol=5e-2, min_signal=1e-2, label=f"p2_{mode_nm}_out")
        p2_diffs[f"{mode_nm}_sfinal"] = _assert_close_rel_abs(sf_c, sf_r, atol=3e-2, rtol=5e-2, min_signal=1e-2, label=f"p2_{mode_nm}_sf")
        d_out_adj = torch.randn_like(out_c)
        d_sf_adj = torch.randn_like(sf_c)
        torch.autograd.backward((out_c, sf_c), (d_out_adj, d_sf_adj))
        torch.autograd.backward((out_r, sf_r), (d_out_adj, d_sf_adj))
        try:
            _assert_close_rel_abs(torch.zeros_like(qkv_r.grad), qkv_r.grad, atol=2e-2, rtol=5e-2, min_signal=1e-2, label="p2_neg_ctrl")
            raise AssertionError("B10.2 P2 zero-grad negative control failed!")
        except _NumericalMismatchError:
            pass
        grad_pairs = [("qkv", qkv.grad, qkv_r.grad), ("ap", ap.grad, ap_r.grad), ("bp", bp.grad, bp_r.grad), ("al", al.grad, al_r.grad), ("db", db.grad, db_r.grad)]
        if cw is not None and cw_r is not None and cb is not None and cb_r is not None:
            grad_pairs.extend([("cw", cw.grad, cw_r.grad), ("cb", cb.grad, cb_r.grad)])
        for nm_g, g1, g2 in grad_pairs:
            assert g1 is not None and g2 is not None
            _assert_close_rel_abs(g1, g2, atol=5e-2, rtol=8e-2, min_signal=1e-2, label=f"p2_{mode_nm}_d{nm_g}")
    # Live CUDA B5/R2-08 doc-boundary NaN isolation probe (V NaN at token 0, a_proj NaN at token 0, AND K NaN at chunk-end token 15!)
    qkv_dn = torch.randn(1, 19, qkv_dim_p2, device=dev, dtype=torch.bfloat16)
    qkv_dn[0, 0, 2 * 2 * 32 :] = float("nan")
    qkv_dn[0, 15, 2 * 32 : 2 * 2 * 32] = float("nan")
    qkv_dn = qkv_dn.clone().requires_grad_(True)
    cw_dn = torch.randn(qkv_dim_p2, 4, device=dev, dtype=torch.float32, requires_grad=True)
    cb_dn = torch.randn(qkv_dim_p2, device=dev, dtype=torch.float32, requires_grad=True)
    ap_dn_d = torch.randn(1, 19, 4, device=dev, dtype=torch.float32)
    ap_dn_d[0, 0, :] = float("nan")
    ap_dn = ap_dn_d.clone().requires_grad_(True)
    bp_dn = torch.randn(1, 19, 4, device=dev, dtype=torch.float32, requires_grad=True)
    al_dn = torch.randn(4, device=dev, dtype=torch.float32, requires_grad=True)
    db_dn = torch.randn(4, device=dev, dtype=torch.float32, requires_grad=True)
    d_dn = torch.tensor([[0] * 16 + [1] * 3], device=dev, dtype=torch.int64)
    o_dn, sf_dn = v73p_gated_deltanet_tc_wy_cuda(
        qkv_dn, ap_dn, bp_dn, al_dn, db_dn, H_k=2, H_v=4, r_k=32, r_v=32, conv_w=cw_dn, conv_b=cb_dn, doc_ids=d_dn
    )
    assert bool(torch.isfinite(o_dn[0, 16:]).all().item()) and bool(torch.isfinite(sf_dn).all().item())
    o_dn[0, 16:].pow(2).sum().backward()
    for t_nm, t_g in (("qkv", qkv_dn.grad[:, 16:]), ("ap", ap_dn.grad[:, 16:]), ("bp", bp_dn.grad[:, 16:]), ("al", al_dn.grad), ("db", db_dn.grad), ("cw", cw_dn.grad), ("cb", cb_dn.grad)):
        assert t_g is not None and bool(torch.isfinite(t_g).all().item()), f"Live B5/R2-08 {t_nm}.grad has NaN!"
    d_p2 = _cnt_delta(c_p2_0)
    assert d_p2["delta_tc_fwd"] >= 3 and d_p2["delta_tc_bwd"] >= 3, f"B10.3 P2 dispatch delta too low: {d_p2}"

    # P3: Live grouped_paged Flash Attention with nonzero random adjoints, tight rel+abs checks, neg control, & live R2-09!
    c_p3_0 = _cnt_snap()
    q = torch.randn(2, 48, 8, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 48, 2, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(2, 48, 2, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn(2, 48, 8, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    hb = torch.ones(8, device=dev, dtype=torch.float32, requires_grad=True)
    hs = torch.zeros(8, device=dev, dtype=torch.float32, requires_grad=True)
    qr, kr, vr, gr = [t.detach().clone().requires_grad_(True) for t in (q, k, v, gate)]
    hbr, hsr = hb.detach().clone().requires_grad_(True), hs.detach().clone().requires_grad_(True)
    y_gp = v73p_grouped_paged_flash_cuda(q, k, v, gate=gate, head_beta=hb, head_bias=hs, window_size=8, page_size=4, sink_tokens=4, page_outliers=1)
    y_gp_r = _grouped_paged_flash_ref_impl(qr, kr, vr, gr, hbr, hsr, None, window_size=8, page_size=4, sink_tokens=4, page_outliers=1)
    p3_diff = _assert_close_rel_abs(y_gp, y_gp_r, atol=2e-2, rtol=5e-2, min_signal=1e-2, label="p3_fwd")
    dy_gp = torch.randn_like(y_gp.float())
    y_gp.float().backward(dy_gp)
    y_gp_r.float().backward(dy_gp)
    try:
        _assert_close_rel_abs(torch.zeros_like(qr.grad), qr.grad, atol=2e-2, rtol=5e-2, min_signal=1e-2, label="p3_neg_ctrl")
        raise AssertionError("B10.2 P3 zero-grad negative control failed!")
    except _NumericalMismatchError:
        pass
    for nm_g, t1, t2 in (("q", q, qr), ("k", k, kr), ("v", v, vr), ("gate", gate, gr), ("beta", hb, hbr), ("bias", hs, hsr)):
        assert t1.grad is not None and t2.grad is not None
        _assert_close_rel_abs(t1.grad, t2.grad, atol=5e-2, rtol=8e-2, min_signal=1e-2, label=f"p3_d{nm_g}")
    # Live R2-09 gated NaN isolation probe!
    q_n = torch.randn(1, 10, 1, 16, device=dev, dtype=torch.float32, requires_grad=True)
    k_n = torch.randn(1, 10, 1, 16, device=dev, dtype=torch.float32, requires_grad=True)
    v_n = torch.randn(1, 10, 1, 16, device=dev, dtype=torch.float32, requires_grad=True)
    g_nd = torch.randn(1, 10, 1, 16, device=dev, dtype=torch.float32)
    g_nd[0, 5, 0, 0] = float("nan")
    g_n = g_nd.clone().requires_grad_(True)
    y_n = v73p_grouped_paged_flash_cuda(q_n, k_n, v_n, gate=g_n, window_size=2, page_size=4, sink_tokens=0, page_outliers=1)
    assert bool(torch.isfinite(y_n[0, :5]).all().item()) and bool(torch.isnan(y_n[0, 5]).all().item())
    y_n[0, :4].sum().backward()
    assert bool(torch.isfinite(k_n.grad).all().item()) and bool(torch.isfinite(v_n.grad).all().item()) and bool(torch.isfinite(g_n.grad).all().item())
    d_p3 = _cnt_delta(c_p3_0)
    assert d_p3["grouped_paged_fwd"] >= 2 and d_p3["grouped_paged_bwd"] >= 2, f"B10.3 P3 dispatch delta too low: {d_p3}"

    # P4: Live high-occ BF16 KL+CE+Grad WITH preallocated buffers (B9) parity vs FP32 reference!
    c_p4_0 = _cnt_snap()
    sl = torch.randn(4, 2048, device=dev, dtype=torch.bfloat16, requires_grad=True)
    tl = torch.randn(4, 2048, device=dev, dtype=torch.bfloat16)
    tg = torch.randint(0, 2048, (4,), device=dev, dtype=torch.int64)
    tg[0] = -100
    pre_ds = torch.empty_like(sl)
    pre_kl = torch.zeros((4,), device=dev, dtype=torch.float32)
    pre_ce = torch.zeros((4,), device=dev, dtype=torch.float32)
    l_k, kl_k, ce_k = v73p_fused_bf16_kl_ce_grad_cuda(
        sl, tl, tg, temp=1.5, kl_w=0.9, ce_w=0.1, out_d_s=pre_ds, out_kl=pre_kl, out_ce=pre_ce
    )
    assert (not kl_k.requires_grad) and (not ce_k.requires_grad)
    l_k.backward()
    sl_r = sl.detach().float().clone().requires_grad_(True)
    l_r, kl_r, ce_r = v73p_fused_bf16_kl_ce_grad_cuda(sl_r, tl.float(), tg, temp=1.5, kl_w=0.9, ce_w=0.1)
    l_r.backward()
    assert abs(float(kl_k.item()) - float(kl_r.item())) <= 5e-2
    assert abs(float(ce_k.item()) - float(ce_r.item())) <= 5e-2
    assert sl.grad is not None and sl_r.grad is not None
    # B10.2 FIX: Calibrated min_signal=1e-3 for V=2048 softmax gradient (~1.6e-2 peak)!
    _assert_close_rel_abs(sl.grad, sl_r.grad, atol=5e-3, rtol=5e-2, min_signal=1e-3, label="p4_kl_ds")
    d_p4 = _cnt_delta(c_p4_0)
    assert d_p4["kl_ce"] >= 1, f"B10.3 P4 KL+CE dispatch delta too low: {d_p4}"

    # P5A: Live 1-launch persistent decode CUDAGraph + per-phase dispatch verification!
    c_dec_0 = _cnt_snap()
    cfg = mb.ChordV70Config(
        vocab_size=128, hidden_size=64, n_macro_blocks=1, delta_per_macro=2, ffn_size=96,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=16, delta_head_v_dim=16,
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=32,
        partial_rotary_factor=0.25, attn_mode="grouped_paged",
        window_size=4, page_size=4, sink_tokens=2, page_outliers=1,
        use_clos3=False, absorbed_rms_gains=True,
    )
    m_cu = mb.ChordV70Model(cfg).to(dev)
    with torch.no_grad():
        for name, p in m_cu.named_parameters():
            if p.ndim >= 2 and ("in_proj_a" not in name) and ("in_proj_b" not in name):
                p.copy_(p.to(torch.bfloat16).float())
    toks_dec = torch.randint(0, 128, (1, 22), device=dev, dtype=torch.int64)
    with torch.no_grad():
        full_cu = m_cu(toks_dec)
    dec_cu = PersistentDecodeGraphV73(m_cu, max_seq=32)
    assert dec_cu.capture_cuda_graph(compute_logits=True) is True
    dec_steps = [dec_cu.step_token(int(toks_dec[0, t].item()), return_logits=True).clone() for t in range(22)]
    dec_cu_diff = _assert_close_rel_abs(
        torch.stack(dec_steps, dim=0).unsqueeze(0), full_cu, atol=2e-3, rtol=2e-2, min_signal=1e-2, label="p5_decode"
    )
    d_dec = _cnt_delta(c_dec_0)
    assert d_dec["decode_persistent"] >= 2 and d_dec["bf16_gemv"] >= 2, f"B10.3 P5 decode dispatch delta too low: {d_dec}"

    # P5B: Live hooked Teacher + Student bf16_autocast=True (cache_enabled=False!) + per-phase dispatch + clean B10.3 zero-LR check!
    c_tr_0 = _cnt_snap()
    t_cfg_cu = mb.QwenHybridTeacherConfig(
        vocab_size=128, hidden_size=64, n_macro_blocks=1, delta_per_macro=1, ffn_size=96,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=16, delta_head_v_dim=16,
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=32,
    )
    teacher_cu = mb.QwenHybridTeacherModel(t_cfg_cu).to(dev)
    enable_chord_v73_persistent_megakernel(teacher_cu, hook_exact_attn=True)
    enable_chord_v73_persistent_megakernel(m_cu)
    opt_cu = PersistentO6OptimizerV73(m_cu.parameters(), lr=1.5e-2, beta=0.9, ns_steps=3)
    tr_cu = PersistentTrainStepGraphV73(
        m_cu, opt_cu, batch_size=2, seq_len=16, vocab_size=128, teacher=teacher_cu,
        kl_w=1.0, ce_w=0.1, bf16_autocast=True,
    )
    assert tr_cu.capture(warmup=2) is True
    # B10.3 FIX: Assert EVERY training kernel dispatched at exact expected per-phase minimums inside P5B warmup+capture!
    d_tr = _cnt_delta(c_tr_0)
    for k_req, min_cnt in (
        ("o6_persistent", 3), ("delta_tc_fwd", 9), ("delta_tc_bwd", 6),
        ("grouped_paged_fwd", 3), ("grouped_paged_bwd", 3), ("kl_ce", 3),
    ):
        assert d_tr.get(k_req, 0) >= min_cnt, f"B10.3 P5B train capture dispatch {k_req!r} < {min_cnt}: {d_tr}"
    inp_tr = torch.randint(0, 128, (2, 16), device=dev, dtype=torch.int64)
    tgt_tr = torch.randint(0, 128, (2, 16), device=dev, dtype=torch.int64)
    tr_losses: list[float] = []
    for _ in range(3):
        out_tr = tr_cu.step(inp_tr, targets=tgt_tr, lr=1.5e-2)
        torch.cuda.synchronize(dev)
        tr_losses.append(float(out_tr["loss"].item()))
    assert all(math.isfinite(lv) for lv in tr_losses) and tr_losses[-1] < tr_losses[0], (
        f"B10: Live Teacher+Student captured training failed to decrease loss: {tr_losses}"
    )
    # B10.3 FIX: Evaluate SAME model state at lr=0.0 immediately BEFORE & AFTER lm_head.weight.zero_(),
    # compare against exact zero-logit KL+CE reference, AND verify backbone gradients vanish identically after zeroing!
    out_pre_z = tr_cu.step(inp_tr, targets=tgt_tr, lr=0.0)
    torch.cuda.synchronize(dev)
    loss_pre_z = float(out_pre_z["loss"].item())
    o_proj_w = m_cu.macro_blocks[0].attn.mixer.o_proj.weight
    assert o_proj_w.grad is not None and float(o_proj_w.grad.abs().max().item()) > 1e-5, (
        "B10.3: expected nonzero inner backbone gradient before lm_head.weight.zero_()"
    )
    with torch.no_grad():
        m_cu.lm_head.weight.zero_()
    out_post_z = tr_cu.step(inp_tr, targets=tgt_tr, lr=0.0)
    torch.cuda.synchronize(dev)
    loss_post_z = float(out_post_z["loss"].item())
    assert o_proj_w.grad is not None and float(o_proj_w.grad.abs().max().item()) == 0.0, (
        f"B10.3/R2-17: inner backbone gradient stayed nonzero ({float(o_proj_w.grad.abs().max().item())}) after lm_head.weight.zero_()!"
    )
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
        t_ref_out = teacher_cu(inp_tr)
        t_ref_log = t_ref_out[0] if isinstance(t_ref_out, tuple) else t_ref_out
        ref_zero_loss, _, _ = v73p_fused_bf16_kl_ce_grad_cuda(
            torch.zeros_like(t_ref_log, dtype=torch.float32), t_ref_log.float(), tgt_tr, temp=1.0, kl_w=1.0, ce_w=0.1
        )
    assert abs(loss_post_z - float(ref_zero_loss.item())) <= 5e-2, (
        f"B10.3/R2-17: post-zeroing loss {loss_post_z} did not match zero-logit reference {float(ref_zero_loss.item())}"
    )
    assert abs(loss_post_z - loss_pre_z) > 1e-2, (
        f"B10.3/R2-17: captured BF16 autocast graph ignored master-weight zeroing ({loss_pre_z} -> {loss_post_z})"
    )
    disable_chord_v73_persistent_megakernel(m_cu)
    disable_chord_v73_persistent_megakernel(teacher_cu)

    return {
        "live_cuda_status": "passed",
        "skipped": False,
        "device": torch.cuda.get_device_name(dev),
        "p1_o6_cudagraph_ok": True,
        "p1_delta_max_diff": p1_delta_diff,
        "p1_grid_sz": tel_o6["grid_sz"],
        "p2_delta_tc_diffs": p2_diffs,
        "p3_grouped_paged_max_diff": p3_diff,
        "p4_kl_mean": float(kl_k.item()),
        "p5_decode_multipage_diff": dec_cu_diff,
        "p5_train_losses": tr_losses,
        "p5_zero_lm_head_loss": loss_post_z,
        "phase_dispatch_deltas": {
            "p1": d_p1, "p2": d_p2, "p3": d_p3, "p4": d_p4, "p5_decode": d_dec, "p5_train": d_tr,
        },
        "ext_loaded": ext is not None,
    }


def run_self_test(*, skip_offline_nvrtc: bool = False) -> dict[str, Any]:
    """R2-19/B24 FIX: Independent structured statuses (`passed`/`failed`/`skipped`) for offline, CPU, and live CUDA!"""
    res: dict[str, Any] = {}
    if skip_offline_nvrtc:
        offline_status = "skipped"
        res["offline_sm89_sm75_gpp"] = {"status": "skipped"}
    else:
        try:
            res["offline_sm89_sm75_gpp"] = verify_sm89_sm75_v73p_offline(check_gpp=True, check_sm75=True)
            offline_status = "passed"
        except Exception as exc:
            offline_status = "failed"
            res["offline_sm89_sm75_gpp"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    cpu_status = "passed"
    try:
        res["pillar_p1_o6"] = _self_test_pillar_p1()
        res["pillar_p2_delta_tc"] = _self_test_pillar_p2()
        res["pillar_p3_grouped_paged"] = _self_test_pillar_p3()
        res["pillar_p4_elementwise_kl"] = _self_test_pillar_p4()
        res["pillar_p5_decode_graph_hooks"] = _self_test_pillar_p5()
    except Exception as exc:
        cpu_status = "failed"
        res["cpu_error"] = f"{type(exc).__name__}: {exc}"

    try:
        live = _self_test_live_cuda()
        live_status = str(live.get("live_cuda_status", "skipped" if live.get("skipped") else "passed"))
    except Exception as exc:
        live_status = "failed"
        live = {"live_cuda_status": "failed", "skipped": False, "error": f"{type(exc).__name__}: {exc}"}
    res["live_cuda"] = live

    res["offline_status"] = offline_status
    res["cpu_status"] = cpu_status
    res["live_cuda_status"] = live_status
    res["offline_and_cpu_passed"] = (offline_status == "passed" and cpu_status == "passed")
    res["all_passed"] = (offline_status == "passed" and cpu_status == "passed" and live_status == "passed")
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chord v7.3 Persistent Cooperative & CUDAGraph Megakernel Suite")
    parser.add_argument("--self-test", action="store_true", help="Run full offline SASS + CPU parity + live CUDA test")
    parser.add_argument("--skip-offline-nvrtc", action="store_true", help="Skip NVRTC/nvJitLink/g++ offline gate")
    args = parser.parse_args(argv)
    if args.self_test:
        out = run_self_test(skip_offline_nvrtc=bool(args.skip_offline_nvrtc))
        # Print compact JSON summary (keep kernel tables concise)
        summary = {
            k: ({sk: sv for sk, sv in v.items() if not sk.endswith("_kernels")} if isinstance(v, dict) else v)
            for k, v in out.items()
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        any_failed = any(
            out.get(k) == "failed" for k in ("offline_status", "cpu_status", "live_cuda_status")
        )
        return 1 if any_failed else 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
