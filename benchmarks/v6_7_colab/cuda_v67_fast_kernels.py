# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.7 Standalone High-Throughput SM 7.5 (Tesla T4) Fast CUDA Kernels.

Provides three self-contained, zero-spill SM 7.5 CUDA kernel families with exact
CPU reference implementations, PyTorch autograd wrappers, and offline NVRTC +
nvJitLink (ptxas SM 7.5 SASS) + g++ host-wrapper verification:

  1. Batched Multi-Tensor `ChordATGOptim` O6 Step Kernels (`<= 6` CUDA launches/step,
     `0` host syncs/step in steady state — even when `ns_cadence > 1` or
     `block_polar_method="ns"` with `rect_block_size in {16, 32, 64}`):
       - `chord_v67_batched_atg_clos3_o6_kernel`: packs ALL `8x8` & `16x16` Clos-3 leg
         tensors into ONE launch with per-parameter device-resident `step_ptrs` cadence
         counters, exact 256-bit `eps == 1e-12` threshold, zero-bisection parallel-warp
         FP32 Weyl-Cholesky exact-real outward spectral-norm cap, and exact FP64
         certified O6 alignment guard + fallback.
       - `chord_v67_batched_atg_rowwise_o6_kernel`: packs ALL `vocab_row`, `head_row`,
         `tied_vocab_row`, `pos_row`, and `filter_dw` tensors into ONE launch.
       - `chord_v67_batched_atg_softsign_box_o6_kernel`: packs ALL `scalar_softsign`
         tensors (with optional inward hard box bounds) into ONE launch.
       - `chord_v67_batched_atg_blockpolar_tiles_kernel` &
         `chord_v67_batched_atg_blockpolar_o6_kernel`: 2D tile-parallel SM 7.5 FP32
         blockwise nuclear-weighted `l_2` polar (`block_polar_method="ns"`, exact
         divisible `block_size in {16, 32, 64}`, 5-7 step cubic or quintic Newton-Schulz
         in SMEM + zero-bisection 256-thread FP32 Weyl-Cholesky exact-real outward
         spectral cap + `tr(U^T E)` nuclear weights + per-parameter `step_ptrs` + O6
         alignment guard).
       - `chord_v67_batched_atg_commit_kernel`: single batched atomic commit across ALL
         staged `(live, proposed)` tensor pairs gated on ping-pong `bad_flag_pair[slot] == 0`,
         conditionally incrementing per-parameter `active_step_ptrs` and device counters,
         and self-clearing the alternate ping-pong slot (`0` extra `.zero_()` launches!).

  2. Fused 1-Pass SM 7.5 `Clos3Linear` Forward & Recompute Backward Kernels:
       - `chord_v67_fused_clos3_fwd_kernel`: fuses all 3 legs `b1, b2, b3` (+ optional
         bias) in SMEM with 0 intermediate global HBM writes, per-leg FP16 rounding
         parity, and saved/restored autocast support across square, expand, and contract.
       - `chord_v67_fused_clos3_bwd_kernel`: recomputes `s1, s2` in SMEM (0 saved
         intermediate HBM activations) and computes exact `(dX, dB1, dB2, dB3[, dBias])`.

  3. Coalesced SMEM-Tiled `BiExpScan2D` Forward & Backward Kernels:
       - `chord_v67_biexp2d_fused_smem_kernel`: single-launch 2D scan for `H <= 64, W <= 64`
         (`P = 64..4096`) in bank-conflict-free `64x65` SMEM (1 HBM read, 1 HBM write,
         0 global transposes, exact FP64 backward for `> 1e30` representable `FLT_MAX`).
       - `chord_v67_biexp2d_row_tiled_kernel` & `chord_v67_biexp2d_col_tiled_kernel`:
         general-size (`H > 64` or `W > 64`) coalesced `32x33` bank-conflict-free SMEM
         tile-transposed horizontal scan and direct-layout coalesced vertical column scan
         with exact 64-bit tile-boundary FP64 backward on `> 1e30` inputs.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import weakref
from pathlib import Path
from typing import Any

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V67_DIR = Path(__file__).resolve().parent
for _d in (V61_DIR, V67_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v62 as v62  # noqa: E402
import optim_chord_v67 as opt67  # noqa: E402
import vision_chord_v67 as vis67  # noqa: E402


# ============================================================================
# SECTION 1: Pure SM 7.5 CUDA Device Kernels (Zero External Headers for NVRTC)
# ============================================================================

_FAST_CUDA_KERNELS_SRC = r"""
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

namespace chord_v67_fast {

// ---- Exact SM 7.5 FP16 <-> FP32 Hardware Conversion (Zero Header Dependency) ----
__device__ __forceinline__ float load_elem_f32(const void* ptr, long long idx, int is_fp16) {
    if (is_fp16) {
        const unsigned short bits = reinterpret_cast<const unsigned short*>(ptr)[idx];
        float out;
        asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
        return out;
    }
    return reinterpret_cast<const float*>(ptr)[idx];
}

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

__device__ __forceinline__ float round_to_param_dtype(float v, int is_fp16, unsigned short& out_hbits) {
    if (is_fp16) {
        out_hbits = f32_to_f16_bits(v);
        return f16_bits_to_f32(out_hbits);
    }
    out_hbits = 0u;
    return v;
}

__device__ __forceinline__ void store_elem_f32(void* ptr, long long idx, float v, unsigned short hbits, int is_fp16) {
    if (is_fp16) {
        reinterpret_cast<unsigned short*>(ptr)[idx] = hbits;
    } else {
        reinterpret_cast<float*>(ptr)[idx] = v;
    }
}

__device__ __forceinline__ bool isfin_f(float x) {
    return (x == x) && (fabsf(x) <= 3.4028234663852886e+38f);
}

__device__ __forceinline__ bool isfin_d(double x) {
    return (x == x) && (fabs(x) <= 1.7976931348623157e+308);
}

// ---- Warp & Double-Barrier Block Reductions ----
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

__device__ __forceinline__ double block256_allreduce_sum_d(double v, double (&smem_d)[8]) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_allreduce_sum_d(v);
    if (lane == 0) smem_d[wid] = v;
    __syncthreads();
    double res = 0.0;
    if (wid == 0) {
        double wv = (lane < 8) ? smem_d[lane] : 0.0;
        wv = warp_allreduce_sum_d(wv);
        if (lane == 0) smem_d[0] = wv;
    }
    __syncthreads();
    res = smem_d[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ double block256_allreduce_max_d(double v, double (&smem_d)[8]) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_allreduce_max_d(v);
    if (lane == 0) smem_d[wid] = v;
    __syncthreads();
    if (wid == 0) {
        double wv = (lane < 8) ? smem_d[lane] : 0.0;
        wv = warp_allreduce_max_d(wv);
        if (lane == 0) smem_d[0] = wv;
    }
    __syncthreads();
    double res = smem_d[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block256_allreduce_sum_f(float v, float (&smem_f)[8]) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_allreduce_sum_f(v);
    if (lane == 0) smem_f[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? smem_f[lane] : 0.0f;
        wv = warp_allreduce_sum_f(wv);
        if (lane == 0) smem_f[0] = wv;
    }
    __syncthreads();
    float res = smem_f[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block256_allreduce_max_f(float v, float (&smem_f)[8]) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_allreduce_max_f(v);
    if (lane == 0) smem_f[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? smem_f[lane] : 0.0f;
        wv = warp_allreduce_max_f(wv);
        if (lane == 0) smem_f[0] = wv;
    }
    __syncthreads();
    float res = smem_f[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int block256_allreduce_sum_i(int v, int (&smem_i)[8]) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_allreduce_sum_i(v);
    if (lane == 0) smem_i[wid] = v;
    __syncthreads();
    if (wid == 0) {
        int wv = (lane < 8) ? smem_i[lane] : 0;
        wv = warp_allreduce_sum_i(wv);
        if (lane == 0) smem_i[0] = wv;
    }
    __syncthreads();
    int res = smem_i[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int block256_all_true(int pred, int (&smem_i)[8]) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    int w_ok = (__all_sync(0xffffffffu, pred ? 1 : 0) != 0) ? 1 : 0;
    if (lane == 0) smem_i[wid] = w_ok;
    __syncthreads();
    if (wid == 0) {
        int v = (lane < 8) ? smem_i[lane] : 1;
        int ok = (__all_sync(0xffffffffu, v) != 0) ? 1 : 0;
        if (lane == 0) smem_i[0] = ok;
    }
    __syncthreads();
    int res = smem_i[0];
    __syncthreads();
    return res;
}

// ---- Binary Search on Prefix-Sum Work Descriptor Array ----
__device__ __forceinline__ int find_tensor_idx(const long long* __restrict__ cum, int n_tensors, long long gid) {
    int lo = 0;
    int hi = n_tensors - 1;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (gid < cum[mid + 1]) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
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

__device__ __forceinline__ bool block256_u256_gt_1e12(
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,
    uint64_t (&smem_u)[8][4], int (&smem_i)[8]
) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    u256_warp_reduce(a0, a1, a2, a3);
    if (lane == 0) {
        smem_u[wid][0] = a0;
        smem_u[wid][1] = a1;
        smem_u[wid][2] = a2;
        smem_u[wid][3] = a3;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t s0 = 0ull, s1 = 0ull, s2 = 0ull, s3 = 0ull;
        for (int w = 0; w < 8; ++w) {
            u256_add_inplace(s0, s1, s2, s3, smem_u[w][0], smem_u[w][1], smem_u[w][2], smem_u[w][3]);
        }
        smem_i[0] = u256_gt_1e12(s0, s1, s2, s3) ? 1 : 0;
    }
    __syncthreads();
    const int res = smem_i[0];
    __syncthreads();
    return res != 0;
}

__device__ __forceinline__ double rms_trust_dev_d(double frob_norm, double frob_floor) {
    if (frob_floor <= 0.0) return 1.0;
    return fmin(1.0, fmax(0.0, __ddiv_rn(frob_norm, frob_floor)));
}

__device__ __forceinline__ double soft_sign_dev_d(double v, double ss_floor) {
    if (!isfin_d(v)) return __longlong_as_double(0x7ff8000000000000ll);
    if (ss_floor <= 0.0) return (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
    return __ddiv_rn(v, fmax(fabs(v), ss_floor));
}

// ============================================================================
// DELIVERABLE 1A: Batched Multi-Tensor Clos-3 O6 Kernel (`K in {8, 16}`,
//                 Device-Side Zero-Sync Cadence, Zero Spills, 13 KB SMEM)
// ============================================================================

struct WarpClos3Scratch16 {
    float G[16][17];
    float R[16][17];
};

template <int K, int COLS_PER_LANE>
__device__ __forceinline__ void clos3_run_ns_smem(
    float (&X_w)[16][17],
    float (&G_w)[16][17],
    int r, int c0, int ns_steps, bool is_quintic
) {
    #pragma unroll 1
    for (int st = 0; st < ns_steps; ++st) {
        float g_reg[COLS_PER_LANE];
        #pragma unroll
        for (int j = 0; j < COLS_PER_LANE; ++j) g_reg[j] = 0.0f;
        #pragma unroll 1
        for (int p = 0; p < K; ++p) {
            const float xr = X_w[p][r];
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) {
                g_reg[j] = __fmaf_rn(xr, X_w[p][c0 + j], g_reg[j]);
            }
        }
        if (!is_quintic) {
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) {
                const int col = c0 + j;
                const float diag = (r == col) ? 1.5f : 0.0f;
                G_w[r][col] = __fmaf_rn(-0.5f, g_reg[j], diag);
            }
            __syncwarp();
            float x_reg[COLS_PER_LANE];
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) x_reg[j] = 0.0f;
            #pragma unroll 1
            for (int p = 0; p < K; ++p) {
                const float xp = X_w[r][p];
                #pragma unroll
                for (int j = 0; j < COLS_PER_LANE; ++j) {
                    x_reg[j] = __fmaf_rn(xp, G_w[p][c0 + j], x_reg[j]);
                }
            }
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) X_w[r][c0 + j] = x_reg[j];
            __syncwarp();
        } else {
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) G_w[r][c0 + j] = g_reg[j];
            __syncwarp();
            float g2_reg[COLS_PER_LANE];
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) g2_reg[j] = 0.0f;
            #pragma unroll 1
            for (int p = 0; p < K; ++p) {
                const float grp = G_w[r][p];
                #pragma unroll
                for (int j = 0; j < COLS_PER_LANE; ++j) {
                    g2_reg[j] = __fmaf_rn(grp, G_w[p][c0 + j], g2_reg[j]);
                }
            }
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) {
                const int col = c0 + j;
                const float diag = (r == col) ? 15.0f : 0.0f;
                G_w[r][col] = 0.125f * (diag - 10.0f * g_reg[j] + 3.0f * g2_reg[j]);
            }
            __syncwarp();
            float x_reg[COLS_PER_LANE];
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) x_reg[j] = 0.0f;
            #pragma unroll 1
            for (int p = 0; p < K; ++p) {
                const float xp = X_w[r][p];
                #pragma unroll
                for (int j = 0; j < COLS_PER_LANE; ++j) {
                    x_reg[j] = __fmaf_rn(xp, G_w[p][c0 + j], x_reg[j]);
                }
            }
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) X_w[r][c0 + j] = x_reg[j];
            __syncwarp();
        }
    }
}

template <int K, int COLS_PER_LANE>
__device__ __forceinline__ bool clos3_weyl_chol_f32(
    const float (&G_w)[16][17],
    float (&R_w)[16][17],
    int lane, int r, int c0,
    float c_try, double err_G, double& out_lam_ub
) {
    // Initialize upper triangle R_w = fl_32(c_try * I - G_w) across all 32 warp lanes
    #pragma unroll 1
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const int col = c0 + j;
        if (r <= col) {
            R_w[r][col] = (r == col) ? __fsub_rn(c_try, G_w[r][col]) : (-G_w[r][col]);
        }
    }
    __syncwarp();

    // Parallel-warp FP32 Cholesky R_w^T R_w ~= c_try * I - G_w (zero serial lane-0 loop!)
    #pragma unroll 1
    for (int i = 0; i < K; ++i) {
        const float diag = R_w[i][i];
        __syncwarp();
        if (!(diag > 0.0f) || !isfin_f(diag)) return false;
        const float d = sqrtf(diag);
        const float inv_d = __fdiv_rn(1.0f, d);
        if (!isfin_f(d) || !isfin_f(inv_d)) return false;
        if (lane == 0) R_w[i][i] = d;
        const int j_col = i + 1 + lane;
        if (j_col < K) {
            R_w[i][j_col] = __fmul_rn(R_w[i][j_col], inv_d);
        }
        __syncwarp();
        if (r > i) {
            const float rir = R_w[i][r];
            #pragma unroll 1
            for (int j = 0; j < COLS_PER_LANE; ++j) {
                const int col = c0 + j;
                if (col >= r) {
                    R_w[r][col] = __fmaf_rn(-rir, R_w[i][col], R_w[r][col]);
                }
            }
        }
        __syncwarp();
    }

    // Exact a-posteriori Weyl-Cholesky residual bound on (c_try * I - G_w) - R_w^T R_w:
    // Because R_w^T R_w >= 0 holds unconditionally in exact real arithmetic for ANY finite R_w,
    // lambda_max(X^T X) <= c_try + ||(c_try*I - G_w) - R_w^T R_w||_F + ||G_w - X^T X||_2.
    float r_frob_l = 0.0f;
    float d_frob_l = 0.0f;
    float m_diag_l = 0.0f;
    int fin_l = 1;
    #pragma unroll 1
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const int col = c0 + j;
        if (r <= col) {
            const float r_rc = R_w[r][col];
            if (!isfin_f(r_rc)) fin_l = 0;
            r_frob_l = __fmaf_rn(r_rc, r_rc, r_frob_l);
            float p_rc = 0.0f;
            #pragma unroll 1
            for (int k = 0; k <= r; ++k) {
                p_rc = __fmaf_rn(R_w[k][r], R_w[k][col], p_rc);
            }
            const float m_rc = (r == col) ? __fsub_rn(c_try, G_w[r][col]) : (-G_w[r][col]);
            if (r == col) {
                m_diag_l = __fmaf_rn(m_rc, m_rc, m_diag_l);
            }
            const float d_rc = __fsub_rn(m_rc, p_rc);
            if (!isfin_f(m_rc) || !isfin_f(p_rc) || !isfin_f(d_rc)) fin_l = 0;
            const float d2 = __fmul_rn(d_rc, d_rc);
            d_frob_l = __fadd_rn(d_frob_l, (r == col) ? d2 : __fmul_rn(2.0f, d2));
        }
    }
    if (__all_sync(0xffffffffu, fin_l) == 0) return false;
    const float r_frob_sq_f = warp_allreduce_sum_f(r_frob_l);
    const float d_frob_sq_f = warp_allreduce_sum_f(d_frob_l);
    const float m_diag_sq_f = warp_allreduce_sum_f(m_diag_l);
    if (!isfin_f(r_frob_sq_f) || !isfin_f(d_frob_sq_f) || !isfin_f(m_diag_sq_f)) return false;

    constexpr double U32_D = 5.9604644775390625e-8;
    constexpr double SUB32_D = 1.401298464324817e-45;
    constexpr double K_D = static_cast<double>(K);
    constexpr double K2_D = static_cast<double>(K * K);
    constexpr double GAM32_K = (K_D * U32_D) / (1.0 - K_D * U32_D);
    constexpr double SUM_FAC_K2 = 1.0 / (1.0 - static_cast<double>(K * K + 16) * U32_D);
    constexpr double SUM_FAC_K = 1.0 / (1.0 - static_cast<double>(K + 16) * U32_D);

    const double r_frob_sq_ub = __dmul_rn(__dadd_rn(static_cast<double>(r_frob_sq_f), K2_D * SUB32_D), SUM_FAC_K2);
    const float d_sq_safe = fmaxf(0.0f, static_cast<float>(__dmul_rn(__dadd_rn(static_cast<double>(d_frob_sq_f), K2_D * SUB32_D), SUM_FAC_K2))) + 1.0e-38f;
    const float m_sq_safe = fmaxf(0.0f, static_cast<float>(__dmul_rn(__dadd_rn(static_cast<double>(m_diag_sq_f), K_D * SUB32_D), SUM_FAC_K))) + 1.0e-38f;
    const double d_frob_ub = static_cast<double>(sqrtf(d_sq_safe)) * (1.0 + 4.0 * U32_D);
    const double m_diag_ub = static_cast<double>(sqrtf(m_sq_safe)) * (1.0 + 4.0 * U32_D);
    const double res_ub = __dmul_rn(
        __dadd_rn(
            __dadd_rn(__dmul_rn(U32_D, m_diag_ub), __dmul_rn(1.0 + U32_D, d_frob_ub)),
            __dadd_rn(__dmul_rn(GAM32_K, r_frob_sq_ub), K2_D * SUB32_D)
        ),
        1.0 + 1.0e-12
    );
    const double lam_ub = __dmul_rn(__dadd_rn(__dadd_rn(static_cast<double>(c_try), res_ub), err_G), 1.0 + 1.0e-12);
    if (!isfin_d(lam_ub)) return false;
    out_lam_ub = lam_ub;
    return true;
}

template <int K, int COLS_PER_LANE>
__device__ __forceinline__ void clos3_inward_cap_smem(
    float (&X_w)[16][17],
    float (&G_w)[16][17],
    float (&R_w)[16][17],
    int lane, int r, int c0
) {
    constexpr int LANES_PER_ROW = 32 / K;
    constexpr double U32_D = 5.9604644775390625e-8;
    constexpr double SUB32_D = 1.401298464324817e-45;
    constexpr double K_D = static_cast<double>(K);
    constexpr double K2_D = static_cast<double>(K * K);
    constexpr double GAM32_K = (K_D * U32_D) / (1.0 - K_D * U32_D);
    constexpr double SUM_FAC_K2 = 1.0 / (1.0 - static_cast<double>(K * K + 16) * U32_D);
    constexpr double GERSH_FAC = 1.0 / (1.0 - static_cast<double>(K + 4) * U32_D);

    // Step 1: Exact finiteness, diag-like check, and max|X|
    int fin_l = 1;
    float max_abs_l = 0.0f;
    int row_nz = 0;
    int col_nz = 0;
    #pragma unroll 1
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const int col = c0 + j;
        const float x_rc = X_w[r][col];
        const float x_cr = X_w[col][r];
        if (!isfin_f(x_rc) || !isfin_f(x_cr)) fin_l = 0;
        max_abs_l = fmaxf(max_abs_l, fabsf(x_rc));
        if (x_rc != 0.0f) row_nz += 1;
        if (x_cr != 0.0f) col_nz += 1;
    }
    if (__all_sync(0xffffffffu, fin_l) == 0) {
        const float qnan = __int_as_float(0x7fc00000);
        #pragma unroll 1
        for (int j = 0; j < COLS_PER_LANE; ++j) X_w[r][c0 + j] = qnan;
        __syncwarp();
        return;
    }
    #pragma unroll
    for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) {
        row_nz += __shfl_xor_sync(0xffffffffu, row_nz, off);
        col_nz += __shfl_xor_sync(0xffffffffu, col_nz, off);
    }
    const bool diag_like = (__all_sync(0xffffffffu, (row_nz <= 1 && col_nz <= 1) ? 1 : 0) != 0);
    const float max_abs_f = warp_allreduce_max_f(max_abs_l);
    if (diag_like) {
        if (max_abs_f <= 1.0f) return;
        const double inv_sc = __ddiv_rn(1.0, __dmul_rn(static_cast<double>(max_abs_f), 1.0 + 4.0e-7));
        #pragma unroll 1
        for (int j = 0; j < COLS_PER_LANE; ++j) {
            const int col = c0 + j;
            X_w[r][col] = static_cast<float>(__dmul_rn(static_cast<double>(X_w[r][col]), inv_sc));
        }
        __syncwarp();
        return;
    }
    if (max_abs_f <= (1.0f / static_cast<float>(K))) return;
    // Pre-scale huge finite matrices (opNorm >= max_abs > 4) so |X| <= 1 and FP32 Gram/Cholesky can never overflow
    if (max_abs_f > 4.0f) {
        const float pre_inv = __fdiv_rn(1.0f, max_abs_f);
        #pragma unroll 1
        for (int j = 0; j < COLS_PER_LANE; ++j) {
            const int col = c0 + j;
            X_w[r][col] = __fmul_rn(X_w[r][col], pre_inv);
        }
        __syncwarp();
    }

    // Step 2: Symmetric FP32 Gram G_w = fl_32(X^T X) + certified err_G & Gershgorin bound
    float x_frob_l = 0.0f;
    #pragma unroll 1
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const int col = c0 + j;
        const float xv = X_w[r][col];
        x_frob_l = __fmaf_rn(xv, xv, x_frob_l);
        if (r <= col) {
            float acc = 0.0f;
            #pragma unroll 1
            for (int p = 0; p < K; ++p) {
                acc = __fmaf_rn(X_w[p][r], X_w[p][col], acc);
            }
            G_w[r][col] = acc;
            if (r < col) G_w[col][r] = acc;
        }
    }
    __syncwarp();

    float row_abs = 0.0f;
    float max_diag_l = 0.0f;
    int g_fin_l = 1;
    #pragma unroll 1
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const int col = c0 + j;
        const float gv = G_w[r][col];
        if (!isfin_f(gv)) g_fin_l = 0;
        row_abs = __fadd_rn(row_abs, fabsf(gv));
        if (r == col) max_diag_l = fmaxf(max_diag_l, gv);
    }
    #pragma unroll
    for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) {
        row_abs = __fadd_rn(row_abs, __shfl_xor_sync(0xffffffffu, row_abs, off));
    }
    const float gersh_f = warp_allreduce_max_f(row_abs);
    const float max_diag_G = warp_allreduce_max_f(max_diag_l);
    const float x_frob_sq_f = warp_allreduce_sum_f(x_frob_l);
    if (__all_sync(0xffffffffu, g_fin_l) == 0 || !isfin_f(gersh_f) || !isfin_f(x_frob_sq_f)) {
        const float qnan = __int_as_float(0x7fc00000);
        #pragma unroll 1
        for (int j = 0; j < COLS_PER_LANE; ++j) X_w[r][c0 + j] = qnan;
        __syncwarp();
        return;
    }

    const double x_frob_sq_ub = __dmul_rn(__dadd_rn(static_cast<double>(x_frob_sq_f), K2_D * SUB32_D), SUM_FAC_K2);
    const double err_G = __dmul_rn(__dadd_rn(__dmul_rn(GAM32_K, x_frob_sq_ub), K2_D * SUB32_D), 1.0 + 1.0e-12);
    const double gersh_ub = __dmul_rn(__dadd_rn(__dmul_rn(static_cast<double>(gersh_f), GERSH_FAC), err_G), 1.0 + 1.0e-12);
    const double trivial_ub = fmin(gersh_ub, x_frob_sq_ub);
    if (!isfin_d(trivial_ub)) {
        const float qnan = __int_as_float(0x7fc00000);
        #pragma unroll 1
        for (int j = 0; j < COLS_PER_LANE; ++j) X_w[r][c0 + j] = qnan;
        __syncwarp();
        return;
    }

    // Shot 0 (0 Cholesky): Gershgorin / Frobenius already certifies opNorm <= 1.0!
    if (trivial_ub <= 1.0) return;

    // Unified 6-shot state machine (SINGLE inline call site of clos3_weyl_chol_f32 -> minimal regs!):
    //   shot 0: unit-ball c1 (0% shrinkage when opNorm < ~0.9999)
    //   shot 1: near-unit c2 (catches 99.9% of converged NS outputs in 1 Cholesky!)
    //   shot 2: 24-iter FP32 power iteration on G_w + tight 1.001x shift (rare overshoot)
    //   shot 3..5: geometric overshoot ladder (1.015x, 1.08x, 1.25x) before exact trivial_ub fallback
    double best_lam_ub = trivial_ub;
    const float err_G_f = static_cast<float>(err_G);
    const float c1 = fmaxf(0.5f, 1.0f - err_G_f - 2.0e-5f);
    const float c2 = 1.0f + fmaxf(2.0e-5f, 1.5f * err_G_f);
    float r_pow = max_diag_G;
    #pragma unroll 1
    for (int shot = 0; shot < 6; ++shot) {
        float c_try = 0.0f;
        if (shot == 0) {
            if (!(max_diag_G < c1)) continue;
            c_try = c1;
        } else if (shot == 1) {
            if (!(max_diag_G < c2 && static_cast<double>(c2) < best_lam_ub)) continue;
            c_try = c2;
        } else {
            if (shot == 2) {
                const unsigned int hit_mask = __ballot_sync(0xffffffffu, (row_abs == gersh_f) ? 1 : 0);
                const int i_max = (hit_mask != 0u) ? ((__ffs(static_cast<int>(hit_mask)) - 1) / LANES_PER_ROW) : 0;
                if (lane < K) {
                    const float sgn = (G_w[i_max][lane] >= 0.0f) ? 1.0f : -1.0f;
                    R_w[0][lane] = __fmul_rn(sgn, 1.0f + 0.015625f * static_cast<float>(lane));
                }
                __syncwarp();
                #pragma unroll 1
                for (int pit = 0; pit < 24; ++pit) {
                    float wv = 0.0f;
                    float vv = 0.0f;
                    if (lane < K) {
                        const float vj = R_w[0][lane];
                        vv = __fmul_rn(vj, vj);
                        #pragma unroll 1
                        for (int k = 0; k < K; ++k) {
                            wv = __fmaf_rn(G_w[lane][k], R_w[0][k], wv);
                        }
                    }
                    const float n_v_sq = warp_allreduce_sum_f(vv);
                    const float vw = warp_allreduce_sum_f((lane < K) ? __fmul_rn(R_w[0][lane], wv) : 0.0f);
                    const float n_w_sq = warp_allreduce_sum_f((lane < K) ? __fmul_rn(wv, wv) : 0.0f);
                    if (n_v_sq > 0.0f && isfin_f(vw) && isfin_f(n_v_sq)) {
                        r_pow = __fdiv_rn(vw, n_v_sq);
                    }
                    if (!(n_w_sq > 0.0f) || !isfin_f(n_w_sq)) break;
                    const float inv_nw = __fdiv_rn(1.0f, sqrtf(n_w_sq));
                    if (!isfin_f(inv_nw)) break;
                    if (lane < K) R_w[0][lane] = __fmul_rn(wv, inv_nw);
                    __syncwarp();
                }
                if (!(isfin_f(r_pow) && r_pow > 0.0f)) break;
            }
            const float mul_s = (shot == 2) ? 1.001f : ((shot == 3) ? 1.015f : ((shot == 4) ? 1.08f : 1.25f));
            const float err_m = (shot == 2) ? 4.0f : ((shot == 3) ? 8.0f : ((shot == 4) ? 16.0f : 32.0f));
            c_try = fmaxf(c2, __fmaf_rn(r_pow, mul_s, err_m * err_G_f));
            if (!(static_cast<double>(c_try) < best_lam_ub)) break;
        }
        double lam_try = 0.0;
        if (clos3_weyl_chol_f32<K, COLS_PER_LANE>(G_w, R_w, lane, r, c0, c_try, err_G, lam_try)) {
            best_lam_ub = fmin(best_lam_ub, lam_try);
            break;
        }
    }

    // Step 4: Single algebraic inward scale (unconditionally proves exact-real ||fl_32(X * inv_sc)||_2 < 1.0!)
    if (best_lam_ub <= 1.0) return;
    constexpr double SHRINK_K = 1.0 + 2.0 * U32_D * ((K == 16) ? 4.0 : 2.8284271247461903) + 4.0e-7;
    const float inv_sc_f = __fdiv_rn(1.0f, __fmul_rn(sqrtf(static_cast<float>(best_lam_ub)), static_cast<float>(SHRINK_K * (1.0 + 4.0 * U32_D))));
    #pragma unroll 1
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const int col = c0 + j;
        X_w[r][col] = __fmul_rn(X_w[r][col], inv_sc_f);
    }
    __syncwarp();
}

template <int K, int COLS_PER_LANE>
__device__ __forceinline__ void clos3_frob_inward_unit_smem(
    const void* grad,
    const float* mom_in,
    long long blk_off,
    int is_g_fp16,
    float beta, float one_m_beta, bool nesterov, bool use_grad,
    float (&X_w)[16][17],
    int r, int c0, double safe_s_d, double frob_s_d
) {
    constexpr double U64 = 1.1102230246251565e-16;
    double fn_sq_d = 0.0;
    double fn_max_d = 0.0;
    int fn_nnz_lane = 0;
    #pragma unroll 1
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const long long idx = blk_off + static_cast<long long>(r * K + c0 + j);
        const float g = load_elem_f32(grad, idx, is_g_fp16);
        float sv = g;
        if (!use_grad) {
            const float m = __fadd_rn(__fmul_rn(beta, mom_in[idx]), __fmul_rn(one_m_beta, g));
            sv = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
        }
        const double gsd = __ddiv_rn(static_cast<double>(sv), safe_s_d);
        const double ur = static_cast<double>(static_cast<float>(__ddiv_rn(gsd, frob_s_d)));
        fn_sq_d = __dadd_rn(fn_sq_d, __dmul_rn(ur, ur));
        fn_max_d = fmax(fn_max_d, fabs(ur));
        if (ur != 0.0) fn_nnz_lane += 1;
    }
    const double fn_norm_d = __dsqrt_rn(warp_allreduce_sum_d(fn_sq_d));
    const double fn_max_all = warp_allreduce_max_d(fn_max_d);
    const int fn_nnz_tot = warp_allreduce_sum_i(fn_nnz_lane);
    const double fn_ub_d = (fn_nnz_tot <= 1)
        ? fn_max_all
        : __dmul_rn(fn_norm_d, 1.0 + static_cast<double>(K * K + 8) * U64);
    double fn_denom_d = frob_s_d;
    if (fn_ub_d > 1.0) {
        fn_denom_d = __dmul_rn(frob_s_d, __dmul_rn(fn_ub_d, 1.0 + 4.0e-7));
    }
    #pragma unroll 1
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const long long idx = blk_off + static_cast<long long>(r * K + c0 + j);
        const float g = load_elem_f32(grad, idx, is_g_fp16);
        float sv = g;
        if (!use_grad) {
            const float m = __fadd_rn(__fmul_rn(beta, mom_in[idx]), __fmul_rn(one_m_beta, g));
            sv = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
        }
        const double gsd = __ddiv_rn(static_cast<double>(sv), safe_s_d);
        X_w[r][c0 + j] = static_cast<float>(__ddiv_rn(gsd, fn_denom_d));
    }
    __syncwarp();
}

template <int K, int COLS_PER_LANE>
__device__ __forceinline__ void clos3_process_block_warp(
    float (&X_w)[16][17],
    WarpClos3Scratch16& scr,
    const void* param_in,
    void* param_out,
    const void* grad,
    const float* mom_in,
    float* mom_out,
    unsigned long long* restart_cnt,
    int* bad_flag,
    long long local_blk,
    int is_p_fp16, int is_g_fp16,
    float wd_mul, bool apply_wd,
    float beta, float one_m_beta, double eps,
    double step_scale, int ns_steps, bool is_quintic, bool nesterov,
    bool on_cad,
    double frob_floor, double guard_gamma,
    bool has_box, float box_lo, float box_hi,
    int lane
) {
    constexpr int LANES_PER_ROW = 32 / K;
    constexpr double U64 = 1.1102230246251565e-16;
    constexpr double SUB64 = 4.9406564584124654e-324;
    constexpr double D_ELEM = static_cast<double>(K * K);

    const int r = lane / LANES_PER_ROW;
    const int c0 = (lane % LANES_PER_ROW) * COLS_PER_LANE;
    const long long blk_off = local_blk * static_cast<long long>(K * K);

    // Zero persistent per-lane g_reg/ge_reg arrays: 256 B/block stays 100% L1-resident -> saves 16+ regs/thread!
    bool lane_fin_in = true;
    float max_e = 0.0f;
    float max_g = 0.0f;
    #pragma unroll 1
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const long long idx = blk_off + static_cast<long long>(r * K + c0 + j);
        const float g = load_elem_f32(grad, idx, is_g_fp16);
        const float m_old = mom_in[idx];
        const float p_old = load_elem_f32(param_in, idx, is_p_fp16);
        const float m = __fadd_rn(__fmul_rn(beta, m_old), __fmul_rn(one_m_beta, g));
        const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
        if ((!isfin_f(g)) || (!isfin_f(m_old)) || (!isfin_f(p_old)) || (!isfin_f(m)) || (!isfin_f(ge))) {
            lane_fin_in = false;
        }
        max_e = fmaxf(max_e, fabsf(ge));
        max_g = fmaxf(max_g, fabsf(g));
    }
    if (__all_sync(0xffffffffu, lane_fin_in ? 1 : 0) == 0) {
        if (lane == 0 && bad_flag != nullptr) atomicOr(bad_flag, 1);
        return;
    }

    max_e = warp_allreduce_max_f(max_e);
    const bool nz_e = (max_e > 0.0f);
    const double safe_se_d = nz_e ? static_cast<double>(max_e) : 1.0;
    const bool need_g_stats = (guard_gamma > 0.0 || frob_floor > 0.0);
    max_g = need_g_stats ? warp_allreduce_max_f(max_g) : 0.0f;
    const bool nz_g = need_g_stats && (max_g > 0.0f);
    const double safe_sg_d = nz_g ? static_cast<double>(max_g) : 1.0;

    double sq_se_d = 0.0;
    double sq_sg_d = 0.0;
    int g_nnz_lane = 0;
    #pragma unroll 1
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const long long idx = blk_off + static_cast<long long>(r * K + c0 + j);
        const float g = load_elem_f32(grad, idx, is_g_fp16);
        const float m = __fadd_rn(__fmul_rn(beta, mom_in[idx]), __fmul_rn(one_m_beta, g));
        const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
        if (nz_e) {
            const double gsd = __ddiv_rn(static_cast<double>(ge), safe_se_d);
            sq_se_d = __dadd_rn(sq_se_d, __dmul_rn(gsd, gsd));
        }
        if (nz_g) {
            const double gsd = __ddiv_rn(static_cast<double>(g), safe_sg_d);
            sq_sg_d = __dadd_rn(sq_sg_d, __dmul_rn(gsd, gsd));
            if (g != 0.0f) g_nnz_lane += 1;
        }
    }
    const double frob_se_d = nz_e ? __dsqrt_rn(warp_allreduce_sum_d(sq_se_d)) : 0.0;
    const double frob_ed = nz_e ? __dmul_rn(frob_se_d, safe_se_d) : 0.0;
    bool active = (eps == 0.0) ? nz_e : (nz_e && (frob_ed > eps));
    if (nz_e && (eps == 1e-12) && (static_cast<double>(max_e) < 2.0e-12) && (frob_ed >= 0.5e-12) && (frob_ed <= 2.0e-12)) {
        uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull, a3 = 0ull;
        #pragma unroll 1
        for (int j = 0; j < COLS_PER_LANE; ++j) {
            const long long idx = blk_off + static_cast<long long>(r * K + c0 + j);
            const float g = load_elem_f32(grad, idx, is_g_fp16);
            const float m = __fadd_rn(__fmul_rn(beta, mom_in[idx]), __fmul_rn(one_m_beta, g));
            const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
            u256_accum_f32(a0, a1, a2, a3, ge);
        }
        u256_warp_reduce(a0, a1, a2, a3);
        active = u256_gt_1e12(a0, a1, a2, a3);
    }

    double h_eff_d = rms_trust_dev_d(frob_ed, frob_floor);
    double frob_sg_d = 0.0;
    double h_g_d = 1.0;
    double lhs_ub = 0.0;
    if (need_g_stats) {
        const int g_nnz_tot = warp_allreduce_sum_i(g_nnz_lane);
        frob_sg_d = nz_g ? __dsqrt_rn(warp_allreduce_sum_d(sq_sg_d)) : 0.0;
        const double frob_gd = nz_g ? __dmul_rn(frob_sg_d, safe_sg_d) : 0.0;
        h_g_d = rms_trust_dev_d(frob_gd, frob_floor);
        h_eff_d = fmax(0.0, fmin(h_eff_d, h_g_d));
        if (guard_gamma > 0.0) {
            const double frob_sg_ub = (g_nnz_tot <= 1) ? (nz_g ? 1.0 : 0.0) : __dmul_rn(frob_sg_d, 1.0 + (D_ELEM + 16.0) * U64);
            const double frob_gd_ub = (g_nnz_tot <= 1) ? (nz_g ? safe_sg_d : 0.0) : __dmul_rn(__dmul_rn(frob_sg_ub, safe_sg_d), 1.0 + 4.0 * U64);
            const double h_g_ub = (frob_floor > 0.0) ? fmin(1.0, fmax(0.0, __dmul_rn(__ddiv_rn(frob_gd_ub, frob_floor), 1.0 + 4.0 * U64))) : 1.0;
            const double eff_step_g_ub = __dadd_rn(__dmul_rn(__dmul_rn(h_g_ub, step_scale), 1.0 + 8.0 * U64), 4.0 * SUB64);
            lhs_ub = (step_scale > 0.0)
                ? __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, eff_step_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64)
                : __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, h_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64);
        }
    }

    // Unified single-copy direction + O6 guard loop (1 inline copy of NS + Weyl-Cholesky per K!):
    #pragma unroll 1
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (attempt == 1 && !on_cad) continue;
        const bool use_grad = (attempt > 0);
        const bool run_polar = (attempt <= 1) && on_cad;
        const bool act_now = use_grad ? nz_g : active;
        const double safe_s = use_grad ? safe_sg_d : safe_se_d;
        const double frob_s = use_grad ? frob_sg_d : frob_se_d;

        if (!act_now) {
            #pragma unroll 1
            for (int j = 0; j < COLS_PER_LANE; ++j) X_w[r][c0 + j] = 0.0f;
            __syncwarp();
        } else if (run_polar) {
            #pragma unroll 1
            for (int j = 0; j < COLS_PER_LANE; ++j) {
                const long long idx = blk_off + static_cast<long long>(r * K + c0 + j);
                const float g = load_elem_f32(grad, idx, is_g_fp16);
                float sv = g;
                if (!use_grad) {
                    const float m = __fadd_rn(__fmul_rn(beta, mom_in[idx]), __fmul_rn(one_m_beta, g));
                    sv = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                }
                const double gsd = __ddiv_rn(static_cast<double>(sv), safe_s);
                X_w[r][c0 + j] = static_cast<float>(__ddiv_rn(gsd, frob_s));
            }
            __syncwarp();
            clos3_run_ns_smem<K, COLS_PER_LANE>(X_w, scr.G, r, c0, ns_steps, (attempt == 0) ? is_quintic : false);
            clos3_inward_cap_smem<K, COLS_PER_LANE>(X_w, scr.G, scr.R, lane, r, c0);
        } else {
            clos3_frob_inward_unit_smem<K, COLS_PER_LANE>(
                grad, mom_in, blk_off, is_g_fp16, beta, one_m_beta, nesterov, use_grad,
                X_w, r, c0, safe_s, frob_s
            );
        }

        if (guard_gamma <= 0.0) break;

        const double h_chk = (attempt == 0) ? h_eff_d : h_g_d;
        const float eff_s_f = static_cast<float>(__dmul_rn(h_chk, step_scale));
        double ip_part = 0.0;
        double abs_part = 0.0;
        #pragma unroll 1
        for (int j = 0; j < COLS_PER_LANE; ++j) {
            const long long idx = blk_off + static_cast<long long>(r * K + c0 + j);
            const float g = load_elem_f32(grad, idx, is_g_fp16);
            const double gsd = nz_g ? __ddiv_rn(static_cast<double>(g), safe_sg_d) : 0.0;
            const float u_cf = act_now ? X_w[r][c0 + j] : 0.0f;
            const double term = (step_scale > 0.0)
                ? static_cast<double>(__fmul_rn(eff_s_f, u_cf))
                : static_cast<double>(u_cf);
            const double pr = __dmul_rn(gsd, term);
            ip_part = __dadd_rn(ip_part, pr);
            abs_part = __dadd_rn(abs_part, fabs(pr));
        }
        const double ip_d = warp_allreduce_sum_d(ip_part);
        const double abs_d = warp_allreduce_sum_d(abs_part);
        const double ip_lb = __dsub_rn(__dsub_rn(ip_d, __dmul_rn((D_ELEM + 16.0) * U64, abs_d)), 4.0 * (D_ELEM + 2.0) * SUB64);
        double rhs_lb = ip_lb;
        if (step_scale <= 0.0) {
            const double h_fd = static_cast<double>(static_cast<float>(h_chk));
            const double hip = __dmul_rn(h_fd, ip_lb);
            rhs_lb = __dsub_rn(__dsub_rn(hip, __dmul_rn(4.0 * U64, fabs(hip))), 4.0 * SUB64);
        }
        const bool aligned = (!nz_g) || ((h_chk >= 0.0) && isfin_d(rhs_lb) && isfin_d(lhs_ub) && (rhs_lb >= lhs_ub));
        if (aligned) {
            active = act_now;
            h_eff_d = h_chk;
            break;
        }
        if (attempt == 0 && lane == 0 && restart_cnt != nullptr) {
            atomicAdd(restart_cnt, 1ull);
        }
        if (attempt == 2) {
            if (lane == 0 && bad_flag != nullptr) atomicOr(bad_flag, 1);
            return;
        }
    }

    const float eff_step = static_cast<float>(__dmul_rn(h_eff_d, step_scale));
    bool lane_fin_out = true;
    #pragma unroll 1
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const long long idx = blk_off + static_cast<long long>(r * K + c0 + j);
        float pv = load_elem_f32(param_in, idx, is_p_fp16);
        if (apply_wd) pv = __fmul_rn(pv, wd_mul);
        const float upd = active ? X_w[r][c0 + j] : 0.0f;
        pv = __fadd_rn(pv, -__fmul_rn(eff_step, upd));
        if (has_box && (pv == pv)) pv = fminf(box_hi, fmaxf(box_lo, pv));
        unsigned short hb = 0u;
        const float pr = round_to_param_dtype(pv, is_p_fp16, hb);
        if (!isfin_f(pr)) lane_fin_out = false;
    }
    if (__all_sync(0xffffffffu, lane_fin_out ? 1 : 0) == 0) {
        if (lane == 0 && bad_flag != nullptr) atomicOr(bad_flag, 1);
        return;
    }
    #pragma unroll 1
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const long long idx = blk_off + static_cast<long long>(r * K + c0 + j);
        const float g = load_elem_f32(grad, idx, is_g_fp16);
        const float m_new = __fadd_rn(__fmul_rn(beta, mom_in[idx]), __fmul_rn(one_m_beta, g));
        float pv = load_elem_f32(param_in, idx, is_p_fp16);
        if (apply_wd) pv = __fmul_rn(pv, wd_mul);
        const float upd = active ? X_w[r][c0 + j] : 0.0f;
        pv = __fadd_rn(pv, -__fmul_rn(eff_step, upd));
        if (has_box && (pv == pv)) pv = fminf(box_hi, fmaxf(box_lo, pv));
        unsigned short hb = 0u;
        const float pr = round_to_param_dtype(pv, is_p_fp16, hb);
        mom_out[idx] = m_new;
        store_elem_f32(param_out, idx, pr, hb, is_p_fp16);
    }
}

extern "C" __global__ void __launch_bounds__(128, 2)
chord_v67_batched_atg_clos3_o6_kernel(
    const long long* __restrict__ param_in_ptrs,
    const long long* __restrict__ param_out_ptrs,
    const long long* __restrict__ grad_ptrs,
    const long long* __restrict__ mom_in_ptrs,
    const long long* __restrict__ mom_out_ptrs,
    const long long* __restrict__ cum_blocks,
    const int* __restrict__ ks,
    const int* __restrict__ is_p_fp16_arr,
    const int* __restrict__ is_g_fp16_arr,
    const int* __restrict__ apply_wd_arr,
    const int* __restrict__ ns_steps_arr,
    const int* __restrict__ is_quintic_arr,
    const int* __restrict__ nesterov_arr,
    const int* __restrict__ ns_cadences,
    const int* __restrict__ has_box_arr,
    const float* __restrict__ wd_muls,
    const float* __restrict__ betas,
    const float* __restrict__ one_m_betas,
    const float* __restrict__ box_los,
    const float* __restrict__ box_his,
    const double* __restrict__ eps_arr,
    const double* __restrict__ step_scales,
    const double* __restrict__ frob_floors,
    const double* __restrict__ guard_gammas,
    const long long* __restrict__ step_ptrs,
    unsigned long long* __restrict__ restart_cnt_dev,
    int* __restrict__ bad_flag_dev,
    long long total_blocks,
    int n_tensors
) {
    __shared__ float X_s[4][16][17];
    __shared__ WarpClos3Scratch16 scratch[4];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long stride_blks = static_cast<long long>(gridDim.x) * 4ll;

    for (long long gblk = static_cast<long long>(blockIdx.x) * 4ll + static_cast<long long>(warp_id);
         gblk < total_blocks;
         gblk += stride_blks) {
        const int t = find_tensor_idx(cum_blocks, n_tensors, gblk);
        const long long local_blk = gblk - cum_blocks[t];
        const void* p_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(param_in_ptrs[t]));
        void* p_out = reinterpret_cast<void*>(static_cast<uintptr_t>(param_out_ptrs[t]));
        const void* g_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(grad_ptrs[t]));
        const float* m_in = reinterpret_cast<const float*>(static_cast<uintptr_t>(mom_in_ptrs[t]));
        float* m_out = reinterpret_cast<float*>(static_cast<uintptr_t>(mom_out_ptrs[t]));
        const int K = ks[t];
        const int cad = ns_cadences[t];
        const long long* sp = reinterpret_cast<const long long*>(static_cast<uintptr_t>(step_ptrs[t]));
        const long long cur_step = (sp != nullptr) ? sp[0] : 0ll;
        const bool on_cad = (cad <= 1) || ((cur_step % static_cast<long long>(cad)) == 0ll);
        const double gg = guard_gammas[t];
        unsigned long long* rcnt = (gg > 0.0) ? restart_cnt_dev : nullptr;

        if (K == 8) {
            clos3_process_block_warp<8, 2>(
                X_s[warp_id], scratch[warp_id],
                p_in, p_out, g_in, m_in, m_out, rcnt, bad_flag_dev,
                local_blk, is_p_fp16_arr[t], is_g_fp16_arr[t],
                wd_muls[t], apply_wd_arr[t] != 0,
                betas[t], one_m_betas[t], eps_arr[t],
                step_scales[t], ns_steps_arr[t], is_quintic_arr[t] != 0, nesterov_arr[t] != 0,
                on_cad, frob_floors[t], gg,
                has_box_arr[t] != 0, box_los[t], box_his[t], lane
            );
        } else if (K == 16) {
            clos3_process_block_warp<16, 8>(
                X_s[warp_id], scratch[warp_id],
                p_in, p_out, g_in, m_in, m_out, rcnt, bad_flag_dev,
                local_blk, is_p_fp16_arr[t], is_g_fp16_arr[t],
                wd_muls[t], apply_wd_arr[t] != 0,
                betas[t], one_m_betas[t], eps_arr[t],
                step_scales[t], ns_steps_arr[t], is_quintic_arr[t] != 0, nesterov_arr[t] != 0,
                on_cad, frob_floors[t], gg,
                has_box_arr[t] != 0, box_los[t], box_his[t], lane
            );
        } else {
            if (lane == 0 && bad_flag_dev != nullptr) atomicOr(bad_flag_dev, 1);
        }
    }
}

// ============================================================================
// DELIVERABLE 1B: Batched Multi-Tensor Rowwise / Filter-DW O6 Kernel (Zero Spills)
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 1)
chord_v67_batched_atg_rowwise_o6_kernel(
    const long long* __restrict__ param_in_ptrs,
    const long long* __restrict__ param_out_ptrs,
    const long long* __restrict__ grad_ptrs,
    const long long* __restrict__ mom_in_ptrs,
    const long long* __restrict__ mom_out_ptrs,
    const long long* __restrict__ cum_rows,
    const int* __restrict__ ds,
    const int* __restrict__ is_p_fp16_arr,
    const int* __restrict__ is_g_fp16_arr,
    const int* __restrict__ apply_wd_arr,
    const int* __restrict__ nesterov_arr,
    const int* __restrict__ has_box_arr,
    const float* __restrict__ wd_muls,
    const float* __restrict__ betas,
    const float* __restrict__ one_m_betas,
    const float* __restrict__ box_los,
    const float* __restrict__ box_his,
    const double* __restrict__ eps_arr,
    const double* __restrict__ r_stars,
    const double* __restrict__ frob_floors,
    const double* __restrict__ guard_gammas,
    unsigned long long* __restrict__ restart_cnt_dev,
    int* __restrict__ bad_flag_dev,
    long long total_rows,
    int n_tensors
) {
    constexpr double U64 = 1.1102230246251565e-16;
    constexpr double SUB64 = 4.9406564584124654e-324;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long stride_rows = static_cast<long long>(gridDim.x) * 8ll;

    for (long long grow = static_cast<long long>(blockIdx.x) * 8ll + static_cast<long long>(warp_id);
         grow < total_rows;
         grow += stride_rows) {
        const int t = find_tensor_idx(cum_rows, n_tensors, grow);
        const long long local_row = grow - cum_rows[t];
        const long long D64 = static_cast<long long>(ds[t]);
        const long long row_off = local_row * D64;

        const void* p_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(param_in_ptrs[t]));
        void* p_out = reinterpret_cast<void*>(static_cast<uintptr_t>(param_out_ptrs[t]));
        const void* g_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(grad_ptrs[t]));
        const float* m_in = reinterpret_cast<const float*>(static_cast<uintptr_t>(mom_in_ptrs[t]));
        float* m_out = reinterpret_cast<float*>(static_cast<uintptr_t>(mom_out_ptrs[t]));

        const int is_p_fp16 = is_p_fp16_arr[t];
        const int is_g_fp16 = is_g_fp16_arr[t];
        const bool apply_wd = (apply_wd_arr[t] != 0);
        const bool nesterov = (nesterov_arr[t] != 0);
        const bool has_box = (has_box_arr[t] != 0);
        const float wd_mul = wd_muls[t];
        const float beta = betas[t];
        const float one_m_beta = one_m_betas[t];
        const float box_lo = box_los[t];
        const float box_hi = box_his[t];
        const double eps = eps_arr[t];
        const double r_star = r_stars[t];
        const double frob_floor = frob_floors[t];
        const double guard_gamma = guard_gammas[t];

        bool fin_in = true;
        float max_e = 0.0f;
        float max_g = 0.0f;
        for (long long c = lane; c < D64; c += 32ll) {
            const long long idx = row_off + c;
            const float g = load_elem_f32(g_in, idx, is_g_fp16);
            const float m_old = m_in[idx];
            const float p_old = load_elem_f32(p_in, idx, is_p_fp16);
            const float m = __fadd_rn(__fmul_rn(beta, m_old), __fmul_rn(one_m_beta, g));
            const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
            if ((!isfin_f(g)) || (!isfin_f(m_old)) || (!isfin_f(p_old)) || (!isfin_f(m)) || (!isfin_f(ge))) {
                fin_in = false;
            }
            max_e = fmaxf(max_e, fabsf(ge));
            max_g = fmaxf(max_g, fabsf(g));
        }
        if (__all_sync(0xffffffffu, fin_in ? 1 : 0) == 0) {
            if (lane == 0 && bad_flag_dev != nullptr) atomicOr(bad_flag_dev, 1);
            continue;
        }

        max_e = warp_allreduce_max_f(max_e);
        const bool nz_e = (max_e > 0.0f);
        const double safe_se_d = nz_e ? static_cast<double>(max_e) : 1.0;
        double sq_ed = 0.0;
        for (long long c = lane; c < D64; c += 32ll) {
            const long long idx = row_off + c;
            const float g = load_elem_f32(g_in, idx, is_g_fp16);
            const float m = __fadd_rn(__fmul_rn(beta, m_in[idx]), __fmul_rn(one_m_beta, g));
            const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
            const double gsd = nz_e ? __ddiv_rn(static_cast<double>(ge), safe_se_d) : 0.0;
            sq_ed = __dadd_rn(sq_ed, __dmul_rn(gsd, gsd));
        }
        const double frob_se_d = nz_e ? __dsqrt_rn(warp_allreduce_sum_d(sq_ed)) : 0.0;
        const double frob_ed = nz_e ? __dmul_rn(frob_se_d, safe_se_d) : 0.0;
        bool active_e = (eps == 0.0) ? nz_e : (nz_e && (frob_ed > eps));
        if (nz_e && (eps == 1e-12) && (static_cast<double>(max_e) < 2.0e-12) && (frob_ed >= 0.5e-12) && (frob_ed <= 2.0e-12)) {
            uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull, a3 = 0ull;
            for (long long c = lane; c < D64; c += 32ll) {
                const long long idx = row_off + c;
                const float g = load_elem_f32(g_in, idx, is_g_fp16);
                const float m = __fadd_rn(__fmul_rn(beta, m_in[idx]), __fmul_rn(one_m_beta, g));
                const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                u256_accum_f32(a0, a1, a2, a3, ge);
            }
            u256_warp_reduce(a0, a1, a2, a3);
            active_e = u256_gt_1e12(a0, a1, a2, a3);
        }

        double cand_denom_d = frob_se_d;
        const double vec_eps_d = static_cast<double>(D64 + 8ll) * U64;
        const double vec_shrink_d = 1.0 + fmax(4.0e-7, static_cast<double>(D64 + 8ll) * 2.0 * U64);
        if (active_e) {
            double u_sq_d = 0.0;
            double u_max_d = 0.0;
            int u_nnz_lane = 0;
            for (long long c = lane; c < D64; c += 32ll) {
                const long long idx = row_off + c;
                const float g = load_elem_f32(g_in, idx, is_g_fp16);
                const float m = __fadd_rn(__fmul_rn(beta, m_in[idx]), __fmul_rn(one_m_beta, g));
                const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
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
            for (long long c = lane; c < D64; c += 32ll) {
                const float g = load_elem_f32(g_in, row_off + c, is_g_fp16);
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
                const double d_elem_d = static_cast<double>(D64);
                const double frob_sg_ub = (g_nnz_tot <= 1) ? (nz_g ? 1.0 : 0.0) : __dmul_rn(frob_sg_d, 1.0 + (d_elem_d + 16.0) * U64);
                const double frob_gd_ub = (g_nnz_tot <= 1) ? (nz_g ? safe_sg_d : 0.0) : __dmul_rn(__dmul_rn(frob_sg_ub, safe_sg_d), 1.0 + 4.0 * U64);
                const double h_g_ub = (frob_floor > 0.0) ? fmin(1.0, fmax(0.0, __dmul_rn(__ddiv_rn(frob_gd_ub, frob_floor), 1.0 + 4.0 * U64))) : 1.0;
                const double eff_step_g_ub = __dadd_rn(__dmul_rn(__dmul_rn(h_g_ub, r_star), 1.0 + 8.0 * U64), 4.0 * SUB64);
                const double lhs_ub = (r_star > 0.0)
                    ? __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, eff_step_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64)
                    : __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, h_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64);

                const float eff_step_cand_f = static_cast<float>(__dmul_rn(h_eff_d, r_star));
                double ip_part = 0.0;
                double abs_part = 0.0;
                for (long long c = lane; c < D64; c += 32ll) {
                    const long long idx = row_off + c;
                    const float g = load_elem_f32(g_in, idx, is_g_fp16);
                    const float m = __fadd_rn(__fmul_rn(beta, m_in[idx]), __fmul_rn(one_m_beta, g));
                    const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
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
                    if (lane == 0 && restart_cnt_dev != nullptr) atomicAdd(restart_cnt_dev, 1ull);
                    fb_denom_d = frob_sg_d;
                    if (nz_g) {
                        double fb_sq_d = 0.0;
                        double fb_max_d = 0.0;
                        int fb_nnz_lane = 0;
                        for (long long c = lane; c < D64; c += 32ll) {
                            const float g = load_elem_f32(g_in, row_off + c, is_g_fp16);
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
                        const float eff_step_fb_f = static_cast<float>(__dmul_rn(h_g_d, r_star));
                        double ip_fb_part = 0.0;
                        double abs_fb_part = 0.0;
                        for (long long c = lane; c < D64; c += 32ll) {
                            const float g = load_elem_f32(g_in, row_off + c, is_g_fp16);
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
                            if (lane == 0 && bad_flag_dev != nullptr) atomicOr(bad_flag_dev, 1);
                            guard_aborted = true;
                        }
                    }
                }
            }
        }
        if (guard_aborted) continue;

        const float eff_step = static_cast<float>(__dmul_rn(h_eff_d, r_star));
        bool fin_out = true;
        for (long long c = lane; c < D64; c += 32ll) {
            const long long idx = row_off + c;
            const float g = load_elem_f32(g_in, idx, is_g_fp16);
            const float m = __fadd_rn(__fmul_rn(beta, m_in[idx]), __fmul_rn(one_m_beta, g));
            const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
            float pv = load_elem_f32(p_in, idx, is_p_fp16);
            if (apply_wd) pv = __fmul_rn(pv, wd_mul);
            float u = 0.0f;
            if (use_fb) {
                if (nz_g) u = static_cast<float>(__ddiv_rn(__ddiv_rn(static_cast<double>(g), safe_sg_d), fb_denom_d));
            } else if (active_e) {
                u = static_cast<float>(__ddiv_rn(__ddiv_rn(static_cast<double>(ge), safe_se_d), cand_denom_d));
            }
            pv = __fadd_rn(pv, -__fmul_rn(eff_step, u));
            if (has_box && (pv == pv)) pv = fminf(box_hi, fmaxf(box_lo, pv));
            unsigned short hb = 0u;
            const float pr = round_to_param_dtype(pv, is_p_fp16, hb);
            if (!isfin_f(pr)) fin_out = false;
        }
        if (__all_sync(0xffffffffu, fin_out ? 1 : 0) == 0) {
            if (lane == 0 && bad_flag_dev != nullptr) atomicOr(bad_flag_dev, 1);
            continue;
        }
        for (long long c = lane; c < D64; c += 32ll) {
            const long long idx = row_off + c;
            const float g = load_elem_f32(g_in, idx, is_g_fp16);
            const float m = __fadd_rn(__fmul_rn(beta, m_in[idx]), __fmul_rn(one_m_beta, g));
            const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
            float pv = load_elem_f32(p_in, idx, is_p_fp16);
            if (apply_wd) pv = __fmul_rn(pv, wd_mul);
            float u = 0.0f;
            if (use_fb) {
                if (nz_g) u = static_cast<float>(__ddiv_rn(__ddiv_rn(static_cast<double>(g), safe_sg_d), fb_denom_d));
            } else if (active_e) {
                u = static_cast<float>(__ddiv_rn(__ddiv_rn(static_cast<double>(ge), safe_se_d), cand_denom_d));
            }
            pv = __fadd_rn(pv, -__fmul_rn(eff_step, u));
            if (has_box && (pv == pv)) pv = fminf(box_hi, fmaxf(box_lo, pv));
            unsigned short hb = 0u;
            const float pr = round_to_param_dtype(pv, is_p_fp16, hb);
            m_out[idx] = m;
            store_elem_f32(p_out, idx, pr, hb, is_p_fp16);
        }
    }
}

// ============================================================================
// DELIVERABLE 1C: Batched Multi-Tensor Soft-Sign + Hard-Box O6 Kernel
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v67_batched_atg_softsign_box_o6_kernel(
    const long long* __restrict__ param_in_ptrs,
    const long long* __restrict__ param_out_ptrs,
    const long long* __restrict__ grad_ptrs,
    const long long* __restrict__ mom_in_ptrs,
    const long long* __restrict__ mom_out_ptrs,
    const long long* __restrict__ cum_elems,
    const int* __restrict__ is_p_fp16_arr,
    const int* __restrict__ is_g_fp16_arr,
    const int* __restrict__ apply_wd_arr,
    const int* __restrict__ nesterov_arr,
    const int* __restrict__ has_box_arr,
    const float* __restrict__ wd_muls,
    const float* __restrict__ betas,
    const float* __restrict__ one_m_betas,
    const float* __restrict__ box_los,
    const float* __restrict__ box_his,
    const double* __restrict__ step_scales,
    const double* __restrict__ ss_floors,
    const double* __restrict__ guard_gammas,
    unsigned long long* __restrict__ restart_cnt_dev,
    int* __restrict__ bad_flag_dev,
    long long total_elems,
    int n_tensors
) {
    constexpr double U64 = 1.1102230246251565e-16;
    constexpr double SUB64 = 4.9406564584124654e-324;

    const long long stride = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    for (long long gid = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) + static_cast<long long>(threadIdx.x);
         gid < total_elems;
         gid += stride) {
        const int t = find_tensor_idx(cum_elems, n_tensors, gid);
        const long long idx = gid - cum_elems[t];

        const void* p_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(param_in_ptrs[t]));
        void* p_out = reinterpret_cast<void*>(static_cast<uintptr_t>(param_out_ptrs[t]));
        const void* g_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(grad_ptrs[t]));
        const float* m_in = reinterpret_cast<const float*>(static_cast<uintptr_t>(mom_in_ptrs[t]));
        float* m_out = reinterpret_cast<float*>(static_cast<uintptr_t>(mom_out_ptrs[t]));

        const int is_p_fp16 = is_p_fp16_arr[t];
        const int is_g_fp16 = is_g_fp16_arr[t];
        const float beta = betas[t];
        const float one_m_beta = one_m_betas[t];
        const bool nesterov = (nesterov_arr[t] != 0);

        const float g = load_elem_f32(g_in, idx, is_g_fp16);
        const float m_old = m_in[idx];
        const float pv_old = load_elem_f32(p_in, idx, is_p_fp16);
        const float m = __fadd_rn(__fmul_rn(beta, m_old), __fmul_rn(one_m_beta, g));
        const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
        if ((!isfin_f(g)) || (!isfin_f(m_old)) || (!isfin_f(pv_old)) || (!isfin_f(m)) || (!isfin_f(ge))) {
            if (bad_flag_dev != nullptr) atomicOr(bad_flag_dev, 1);
            continue;
        }

        const double step_scale = step_scales[t];
        const double ss_floor = ss_floors[t];
        const double guard_gamma = guard_gammas[t];
        const double u_d = soft_sign_dev_d(static_cast<double>(ge), ss_floor);
        float delta_f = static_cast<float>(__dmul_rn(u_d, step_scale));

        bool aborted = false;
        if (guard_gamma > 0.0) {
            const double gd = static_cast<double>(g);
            if (gd != 0.0) {
                const double ug_d = soft_sign_dev_d(gd, ss_floor);
                const double dg_d = __dmul_rn(ug_d, step_scale);
                const double lhs_ss_ub = (step_scale > 0.0)
                    ? __dadd_rn(__dmul_rn(__dmul_rn(guard_gamma, fabs(__dmul_rn(gd, dg_d))), 1.0 + 16.0 * U64), 4.0 * SUB64)
                    : __dadd_rn(__dmul_rn(__dmul_rn(guard_gamma, fabs(__dmul_rn(gd, ug_d))), 1.0 + 16.0 * U64), 4.0 * SUB64);
                bool fail = false;
                if (step_scale > 0.0) {
                    const double pr_c = __dmul_rn(gd, static_cast<double>(delta_f));
                    const double rhs_c_lb = __dsub_rn(__dsub_rn(pr_c, __dmul_rn(4.0 * U64, fabs(pr_c))), 4.0 * SUB64);
                    fail = (!isfin_f(delta_f)) || (!isfin_d(rhs_c_lb)) || (!isfin_d(lhs_ss_ub)) || (rhs_c_lb < lhs_ss_ub);
                } else {
                    const float u_f = static_cast<float>(u_d);
                    const double pr_c = __dmul_rn(gd, static_cast<double>(u_f));
                    const double rhs_c_lb = __dsub_rn(__dsub_rn(pr_c, __dmul_rn(4.0 * U64, fabs(pr_c))), 4.0 * SUB64);
                    fail = (!isfin_f(u_f)) || (!isfin_d(rhs_c_lb)) || (!isfin_d(lhs_ss_ub)) || (rhs_c_lb < lhs_ss_ub);
                }
                if (fail) {
                    delta_f = static_cast<float>(dg_d);
                    if (restart_cnt_dev != nullptr) atomicAdd(restart_cnt_dev, 1ull);
                    bool fb_fail = false;
                    if (step_scale > 0.0) {
                        const double pr_fb = __dmul_rn(gd, static_cast<double>(delta_f));
                        const double rhs_fb_lb = __dsub_rn(__dsub_rn(pr_fb, __dmul_rn(4.0 * U64, fabs(pr_fb))), 4.0 * SUB64);
                        fb_fail = (!isfin_f(delta_f)) || (!isfin_d(rhs_fb_lb)) || (!isfin_d(lhs_ss_ub)) || (rhs_fb_lb < lhs_ss_ub);
                    } else {
                        const float ug_f = static_cast<float>(ug_d);
                        const double pr_fb = __dmul_rn(gd, static_cast<double>(ug_f));
                        const double rhs_fb_lb = __dsub_rn(__dsub_rn(pr_fb, __dmul_rn(4.0 * U64, fabs(pr_fb))), 4.0 * SUB64);
                        fb_fail = (!isfin_f(ug_f)) || (!isfin_d(rhs_fb_lb)) || (!isfin_d(lhs_ss_ub)) || (rhs_fb_lb < lhs_ss_ub);
                    }
                    if (fb_fail) {
                        if (bad_flag_dev != nullptr) atomicOr(bad_flag_dev, 1);
                        aborted = true;
                    }
                }
            }
        }
        if (aborted) continue;

        float pv = pv_old;
        if (apply_wd_arr[t] != 0) pv = __fmul_rn(pv, wd_muls[t]);
        pv = __fadd_rn(pv, -delta_f);
        if ((has_box_arr[t] != 0) && (pv == pv)) {
            pv = fminf(box_his[t], fmaxf(box_los[t], pv));
        }
        unsigned short hb = 0u;
        const float pr = round_to_param_dtype(pv, is_p_fp16, hb);
        if (!isfin_f(pr)) {
            if (bad_flag_dev != nullptr) atomicOr(bad_flag_dev, 1);
            continue;
        }
        m_out[idx] = m;
        store_elem_f32(p_out, idx, pr, hb, is_p_fp16);
    }
}

// ============================================================================
// DELIVERABLE 1D: 2D Tile-Parallel Batched SM 7.5 Blockwise Nuclear-Weighted
//                 l_2 Polar O6 Kernels (`block_size in {16, 32, 64}`, 41.7 KB
//                 SMEM, Zero Spills, Zero-Bisection FP32 Weyl-Cholesky Cap!)
// ============================================================================

union BlockPolarWork64 {
    struct {
        float T1[16][65];
        float T2[16][65];
    } ns;
    struct {
        float R_tri[2080];
    } chol;
    uint64_t u256[8][4];
};

__device__ __forceinline__ int upper_tri_idx(int r, int c, int B) {
    return r * B - ((r * (r - 1)) >> 1) + (c - r);
}

template <bool ALLOW_QUINTIC>
__device__ __forceinline__ void blockpolar_run_ns_smem_strip(
    float (&X_s)[64][65],
    float (&G_s)[64][65],
    float (&T1_s)[16][65],
    float (&T2_s)[16][65],
    int B,
    int ns_steps,
    bool is_quintic
) {
    const int tid = threadIdx.x;
    const int BB = B * B;
    const bool use_quintic = ALLOW_QUINTIC && is_quintic;
    for (int st = 0; st < ns_steps; ++st) {
        // Compute G = X^T X (or 1.5 I - 0.5 X^T X for cubic) directly into G_s (zero local arrays!)
        for (int rc = tid; rc < BB; rc += 256) {
            const int r = rc / B;
            const int c = rc - r * B;
            float acc = 0.0f;
            for (int p = 0; p < B; ++p) {
                acc = __fmaf_rn(X_s[p][r], X_s[p][c], acc);
            }
            if (!use_quintic) {
                const float diag = (r == c) ? 1.5f : 0.0f;
                G_s[r][c] = __fmaf_rn(-0.5f, acc, diag);
            } else {
                G_s[r][c] = acc;
            }
        }
        __syncthreads();

        // Update X_s in 16-row strips (each strip reads ONLY its own 16 rows of X_s -> zero register arrays!)
        for (int r0 = 0; r0 < B; r0 += 16) {
            const int rows = (r0 + 16 <= B) ? 16 : (B - r0);
            const int strip_n = rows * B;
            for (int idx = tid; idx < strip_n; idx += 256) {
                const int dr = idx / B;
                const int c = idx - dr * B;
                float acc = 0.0f;
                for (int p = 0; p < B; ++p) {
                    acc = __fmaf_rn(X_s[r0 + dr][p], G_s[p][c], acc);
                }
                T1_s[dr][c] = acc;
            }
            __syncthreads();

            if (!use_quintic) {
                for (int idx = tid; idx < strip_n; idx += 256) {
                    const int dr = idx / B;
                    const int c = idx - dr * B;
                    X_s[r0 + dr][c] = T1_s[dr][c];
                }
                __syncthreads();
            } else if constexpr (ALLOW_QUINTIC) {
                for (int idx = tid; idx < strip_n; idx += 256) {
                    const int dr = idx / B;
                    const int c = idx - dr * B;
                    float acc = 0.0f;
                    for (int p = 0; p < B; ++p) {
                        acc = __fmaf_rn(T1_s[dr][p], G_s[p][c], acc);
                    }
                    T2_s[dr][c] = acc;
                }
                __syncthreads();
                for (int idx = tid; idx < strip_n; idx += 256) {
                    const int dr = idx / B;
                    const int c = idx - dr * B;
                    const float xv = X_s[r0 + dr][c];
                    const float xgv = T1_s[dr][c];
                    const float xg2v = T2_s[dr][c];
                    X_s[r0 + dr][c] = __fmul_rn(0.125f, __fmaf_rn(3.0f, xg2v, __fmaf_rn(-10.0f, xgv, __fmul_rn(15.0f, xv))));
                }
                __syncthreads();
            }
        }
    }
}

__device__ __forceinline__ bool blockpolar_weyl_chol_f32(
    const float (&G_s)[64][65],
    float (&R_tri)[2080],
    float (&smem_f)[8],
    int (&smem_i)[8],
    int B,
    float c_try,
    double err_G,
    double& out_lam_ub
) {
    const int tid = threadIdx.x;
    const int BB = B * B;
    for (int rc = tid; rc < BB; rc += 256) {
        const int r = rc / B;
        const int c = rc - r * B;
        if (r <= c) {
            R_tri[upper_tri_idx(r, c, B)] = (r == c) ? __fsub_rn(c_try, G_s[r][c]) : (-G_s[r][c]);
        }
    }
    __syncthreads();

    // Parallel 256-thread FP32 Cholesky R_tri^T R_tri ~= c_try * I - G_s
    for (int i = 0; i < B; ++i) {
        const float diag = R_tri[upper_tri_idx(i, i, B)];
        __syncthreads();
        if (!(diag > 0.0f) || !isfin_f(diag)) {
            return false;
        }
        const float d = sqrtf(diag);
        const float inv_d = __fdiv_rn(1.0f, d);
        if (!isfin_f(d) || !isfin_f(inv_d)) {
            return false;
        }
        if (tid == 0) R_tri[upper_tri_idx(i, i, B)] = d;
        for (int j = i + 1 + tid; j < B; j += 256) {
            const int ij = upper_tri_idx(i, j, B);
            R_tri[ij] = __fmul_rn(R_tri[ij], inv_d);
        }
        __syncthreads();
        const int rem = B - 1 - i;
        const int rem_sq = rem * rem;
        for (int k = tid; k < rem_sq; k += 256) {
            const int dr = k / rem;
            const int dc = k - dr * rem;
            if (dr <= dc) {
                const int r2 = i + 1 + dr;
                const int c2 = i + 1 + dc;
                const int idx_rc = upper_tri_idx(r2, c2, B);
                const float rir = R_tri[upper_tri_idx(i, r2, B)];
                const float ric = R_tri[upper_tri_idx(i, c2, B)];
                R_tri[idx_rc] = __fmaf_rn(-rir, ric, R_tri[idx_rc]);
            }
        }
        __syncthreads();
    }

    // Exact a-posteriori Weyl-Cholesky residual bound on (c_try * I - G_s) - R_tri^T R_tri
    float r_frob_l = 0.0f;
    float d_frob_l = 0.0f;
    float m_diag_l = 0.0f;
    int fin_l = 1;
    for (int rc = tid; rc < BB; rc += 256) {
        const int r = rc / B;
        const int c = rc - r * B;
        if (r <= c) {
            const float r_rc = R_tri[upper_tri_idx(r, c, B)];
            if (!isfin_f(r_rc)) fin_l = 0;
            r_frob_l = __fmaf_rn(r_rc, r_rc, r_frob_l);
            float p_rc = 0.0f;
            for (int k = 0; k <= r; ++k) {
                p_rc = __fmaf_rn(R_tri[upper_tri_idx(k, r, B)], R_tri[upper_tri_idx(k, c, B)], p_rc);
            }
            const float m_rc = (r == c) ? __fsub_rn(c_try, G_s[r][c]) : (-G_s[r][c]);
            if (r == c) {
                m_diag_l = __fmaf_rn(m_rc, m_rc, m_diag_l);
            }
            const float d_rc = __fsub_rn(m_rc, p_rc);
            if (!isfin_f(m_rc) || !isfin_f(p_rc) || !isfin_f(d_rc)) fin_l = 0;
            const float d2 = __fmul_rn(d_rc, d_rc);
            d_frob_l = __fadd_rn(d_frob_l, (r == c) ? d2 : __fmul_rn(2.0f, d2));
        }
    }
    if (block256_all_true(fin_l, smem_i) == 0) return false;
    const float r_frob_sq_f = block256_allreduce_sum_f(r_frob_l, smem_f);
    const float d_frob_sq_f = block256_allreduce_sum_f(d_frob_l, smem_f);
    const float m_diag_sq_f = block256_allreduce_sum_f(m_diag_l, smem_f);
    if (!isfin_f(r_frob_sq_f) || !isfin_f(d_frob_sq_f) || !isfin_f(m_diag_sq_f)) return false;

    constexpr double U32_D = 5.9604644775390625e-8;
    constexpr double SUB32_D = 1.401298464324817e-45;
    const double B_D = static_cast<double>(B);
    const double B2_D = static_cast<double>(BB);
    // Exact conservative upper bounds eliminating 3 runtime FP64 div subroutines (huge reg savings!):
    const double gam32_b = static_cast<double>(B + 1) * U32_D;
    const double sum_fac_b2 = 1.0 + static_cast<double>(BB + 24) * U32_D;
    const double sum_fac_b = 1.0 + static_cast<double>(B + 24) * U32_D;

    const double r_frob_sq_ub = __dmul_rn(__dadd_rn(static_cast<double>(r_frob_sq_f), B2_D * SUB32_D), sum_fac_b2);
    const float d_sq_safe = fmaxf(0.0f, static_cast<float>(__dmul_rn(__dadd_rn(static_cast<double>(d_frob_sq_f), B2_D * SUB32_D), sum_fac_b2))) + 1.0e-38f;
    const float m_sq_safe = fmaxf(0.0f, static_cast<float>(__dmul_rn(__dadd_rn(static_cast<double>(m_diag_sq_f), B_D * SUB32_D), sum_fac_b))) + 1.0e-38f;
    const double d_frob_ub = static_cast<double>(sqrtf(d_sq_safe)) * (1.0 + 4.0 * U32_D);
    const double m_diag_ub = static_cast<double>(sqrtf(m_sq_safe)) * (1.0 + 4.0 * U32_D);
    const double res_ub = __dmul_rn(
        __dadd_rn(
            __dadd_rn(__dmul_rn(U32_D, m_diag_ub), __dmul_rn(1.0 + U32_D, d_frob_ub)),
            __dadd_rn(__dmul_rn(gam32_b, r_frob_sq_ub), B2_D * SUB32_D)
        ),
        1.0 + 1.0e-12
    );
    const double lam_ub = __dmul_rn(__dadd_rn(__dadd_rn(static_cast<double>(c_try), res_ub), err_G), 1.0 + 1.0e-12);
    if (!isfin_d(lam_ub)) return false;
    out_lam_ub = lam_ub;
    return true;
}

__device__ __forceinline__ double blockpolar_inward_cap_smem_f32(
    float (&X_s)[64][65],
    float (&G_s)[64][65],
    float (&R_tri)[2080],
    float (&smem_f)[8],
    int (&smem_i)[8],
    int B,
    int& out_diag_like
) {
    constexpr double U32_D = 5.9604644775390625e-8;
    constexpr double SUB32_D = 1.401298464324817e-45;
    const int tid = threadIdx.x;
    const int BB = B * B;
    const double B_D = static_cast<double>(B);
    const double B2_D = static_cast<double>(BB);

    // Step 1: Exact finiteness, diag-like check, and max|X|
    int local_fin = 1;
    float local_max = 0.0f;
    int local_bad_diag = 0;
    for (int rc = tid; rc < BB; rc += 256) {
        const int r = rc / B;
        const int c = rc - r * B;
        const float xv = X_s[r][c];
        if (!isfin_f(xv)) local_fin = 0;
        local_max = fmaxf(local_max, fabsf(xv));
    }
    if (block256_all_true(local_fin, smem_i) == 0) {
        const float qnan = __int_as_float(0x7fc00000);
        for (int rc = tid; rc < BB; rc += 256) {
            const int r = rc / B;
            const int c = rc - r * B;
            X_s[r][c] = qnan;
        }
        __syncthreads();
        out_diag_like = 0;
        return __longlong_as_double(0x7ff0000000000000ll);
    }
    for (int i = tid; i < B; i += 256) {
        int r_nz = 0;
        int c_nz = 0;
        for (int j = 0; j < B; ++j) {
            if (X_s[i][j] != 0.0f) r_nz += 1;
            if (X_s[j][i] != 0.0f) c_nz += 1;
        }
        if (r_nz > 1 || c_nz > 1) local_bad_diag = 1;
    }
    const float max_abs_f = block256_allreduce_max_f(local_max, smem_f);
    const int is_diag_like = block256_all_true(local_bad_diag == 0, smem_i);
    out_diag_like = is_diag_like;

    if (is_diag_like != 0) {
        if (max_abs_f <= 1.0f) return static_cast<double>(max_abs_f);
        const double inv_sc = __ddiv_rn(1.0, __dmul_rn(static_cast<double>(max_abs_f), 1.0 + 4.0e-7));
        float post_max = 0.0f;
        for (int rc = tid; rc < BB; rc += 256) {
            const int r = rc / B;
            const int c = rc - r * B;
            const float nv = static_cast<float>(__dmul_rn(static_cast<double>(X_s[r][c]), inv_sc));
            X_s[r][c] = nv;
            post_max = fmaxf(post_max, fabsf(nv));
        }
        __syncthreads();
        return static_cast<double>(block256_allreduce_max_f(post_max, smem_f));
    }

    if (max_abs_f <= 1.0e-18f) {
        return fmin(1.0, __dmul_rn(B_D, static_cast<double>(max_abs_f)));
    }

    // Pre-scale huge finite matrices (opNorm >= max_abs > 4) so |X| <= 1 and FP32 Gram/Cholesky can never overflow
    if (max_abs_f > 4.0f) {
        const float pre_inv = __fdiv_rn(1.0f, max_abs_f);
        for (int rc = tid; rc < BB; rc += 256) {
            const int r = rc / B;
            const int c = rc - r * B;
            X_s[r][c] = __fmul_rn(X_s[r][c], pre_inv);
        }
        __syncthreads();
    }

    // Step 2: Symmetric FP32 Gram G_s = fl_32(X^T X) + certified err_G & Gershgorin bound
    float x_frob_l = 0.0f;
    for (int rc = tid; rc < BB; rc += 256) {
        const int r = rc / B;
        const int c = rc - r * B;
        const float xv = X_s[r][c];
        x_frob_l = __fmaf_rn(xv, xv, x_frob_l);
        if (r <= c) {
            float acc = 0.0f;
            for (int p = 0; p < B; ++p) {
                acc = __fmaf_rn(X_s[p][r], X_s[p][c], acc);
            }
            G_s[r][c] = acc;
            if (r < c) G_s[c][r] = acc;
        }
    }
    __syncthreads();

    float local_gersh = 0.0f;
    float local_max_diag = 0.0f;
    int g_fin_l = 1;
    for (int r = tid; r < B; r += 256) {
        float row_abs = 0.0f;
        for (int c = 0; c < B; ++c) {
            const float gv = G_s[r][c];
            if (!isfin_f(gv)) g_fin_l = 0;
            row_abs = __fadd_rn(row_abs, fabsf(gv));
        }
        local_gersh = fmaxf(local_gersh, row_abs);
        local_max_diag = fmaxf(local_max_diag, G_s[r][r]);
    }
    const float gersh_f = block256_allreduce_max_f(local_gersh, smem_f);
    const float max_diag_G = block256_allreduce_max_f(local_max_diag, smem_f);
    const float x_frob_sq_f = block256_allreduce_sum_f(x_frob_l, smem_f);
    if (block256_all_true(g_fin_l, smem_i) == 0 || !isfin_f(gersh_f) || !isfin_f(x_frob_sq_f)) {
        return __longlong_as_double(0x7ff0000000000000ll);
    }

    const double gam32_b = static_cast<double>(B + 1) * U32_D;
    const double sum_fac_b2 = 1.0 + static_cast<double>(BB + 24) * U32_D;
    const double gersh_fac = 1.0 + static_cast<double>(B + 8) * U32_D;
    const double x_frob_sq_ub = __dmul_rn(__dadd_rn(static_cast<double>(x_frob_sq_f), B2_D * SUB32_D), sum_fac_b2);
    const double err_G = __dmul_rn(__dadd_rn(__dmul_rn(gam32_b, x_frob_sq_ub), B2_D * SUB32_D), 1.0 + 1.0e-12);
    const double gersh_ub = __dmul_rn(__dadd_rn(__dmul_rn(static_cast<double>(gersh_f), gersh_fac), err_G), 1.0 + 1.0e-12);
    const double trivial_ub = fmin(gersh_ub, x_frob_sq_ub);
    if (!isfin_d(trivial_ub)) return __longlong_as_double(0x7ff0000000000000ll);

    // Shot 0 (0 Cholesky): Gershgorin / Frobenius already certifies opNorm <= 1.0!
    if (trivial_ub <= 1.0) return fmin(1.0, static_cast<double>(sqrtf(fmaxf(0.0f, static_cast<float>(trivial_ub)) + 1.0e-38f)) * (1.0 + 4.0 * U32_D));

    // Unified 6-shot state machine (SINGLE inline call site of blockpolar_weyl_chol_f32 -> minimal regs!)
    double best_lam_ub = trivial_ub;
    const float err_G_f = static_cast<float>(err_G);
    const float c1 = fmaxf(0.5f, 1.0f - err_G_f - 2.0e-5f);
    const float c2 = 1.0f + fmaxf(2.0e-5f, 1.5f * err_G_f);
    float r_pow = max_diag_G;
    #pragma unroll 1
    for (int shot = 0; shot < 6; ++shot) {
        float c_try = 0.0f;
        if (shot == 0) {
            if (!(max_diag_G < c1)) continue;
            c_try = c1;
        } else if (shot == 1) {
            if (!(max_diag_G < c2 && static_cast<double>(c2) < best_lam_ub)) continue;
            c_try = c2;
        } else {
            if (shot == 2) {
                if (tid == 0) smem_i[0] = B;
                __syncthreads();
                if (tid < B && local_gersh == gersh_f) {
                    atomicMin(&smem_i[0], tid);
                }
                __syncthreads();
                const int i_max = (smem_i[0] < B) ? smem_i[0] : 0;
                if (tid < B) {
                    const float sgn = (G_s[i_max][tid] >= 0.0f) ? 1.0f : -1.0f;
                    R_tri[tid] = __fmul_rn(sgn, 1.0f + 0.015625f * static_cast<float>(tid));
                }
                __syncthreads();
                #pragma unroll 1
                for (int pit = 0; pit < 24; ++pit) {
                    float wv = 0.0f;
                    float vv = 0.0f;
                    float vw_l = 0.0f;
                    float ww_l = 0.0f;
                    if (tid < B) {
                        const float vj = R_tri[tid];
                        vv = __fmul_rn(vj, vj);
                        for (int k = 0; k < B; ++k) {
                            wv = __fmaf_rn(G_s[tid][k], R_tri[k], wv);
                        }
                        vw_l = __fmul_rn(vj, wv);
                        ww_l = __fmul_rn(wv, wv);
                    }
                    const float n_v_sq = block256_allreduce_sum_f(vv, smem_f);
                    const float vw = block256_allreduce_sum_f(vw_l, smem_f);
                    const float n_w_sq = block256_allreduce_sum_f(ww_l, smem_f);
                    if (n_v_sq > 0.0f && isfin_f(vw) && isfin_f(n_v_sq)) {
                        r_pow = __fdiv_rn(vw, n_v_sq);
                    }
                    if (!(n_w_sq > 0.0f) || !isfin_f(n_w_sq)) break;
                    const float inv_nw = __fdiv_rn(1.0f, sqrtf(n_w_sq));
                    if (!isfin_f(inv_nw)) break;
                    if (tid < B) R_tri[tid] = __fmul_rn(wv, inv_nw);
                    __syncthreads();
                }
                if (!(isfin_f(r_pow) && r_pow > 0.0f)) break;
            }
            const float mul_s = (shot == 2) ? 1.001f : ((shot == 3) ? 1.015f : ((shot == 4) ? 1.08f : 1.25f));
            const float err_m = (shot == 2) ? 4.0f : ((shot == 3) ? 8.0f : ((shot == 4) ? 16.0f : 32.0f));
            c_try = fmaxf(c2, __fmaf_rn(r_pow, mul_s, err_m * err_G_f));
            if (!(static_cast<double>(c_try) < best_lam_ub)) break;
        }
        double lam_try = 0.0;
        if (blockpolar_weyl_chol_f32(G_s, R_tri, smem_f, smem_i, B, c_try, err_G, lam_try)) {
            best_lam_ub = fmin(best_lam_ub, lam_try);
            break;
        }
    }

    // Step 4: Single algebraic inward scale (unconditionally proves exact-real ||fl_32(X * inv_sc)||_2 < 1.0!)
    if (best_lam_ub <= 1.0) return fmin(1.0, static_cast<double>(sqrtf(fmaxf(0.0f, static_cast<float>(best_lam_ub)) + 1.0e-38f)) * (1.0 + 4.0 * U32_D));
    const float sqrt_b_f = sqrtf(static_cast<float>(B));
    const float shrink_f = 1.0f + 2.0f * static_cast<float>(U32_D) * sqrt_b_f + 6.0e-7f;
    const float inv_sc_f = __fdiv_rn(1.0f, __fmul_rn(sqrtf(static_cast<float>(best_lam_ub)), shrink_f));
    for (int rc = tid; rc < BB; rc += 256) {
        const int r = rc / B;
        const int c = rc - r * B;
        X_s[r][c] = __fmul_rn(X_s[r][c], inv_sc_f);
    }
    __syncthreads();
    return 1.0;
}

// Kernel 1 (Stage A — 2D Grid Tile-Parallel across all SMs!):
// Computes per-tile polar factors + FP32 Weyl-Cholesky spectral caps + raw FP64 nuclear weights
// for `attempt == 0` on all on-cadence tensors concurrently (`grid = dim3(min(n_t, 65535), 16)`).
extern "C" __global__ void __launch_bounds__(256, 1)
chord_v67_batched_atg_blockpolar_tiles_kernel(
    const long long* __restrict__ grad_ptrs,
    const long long* __restrict__ mom_in_ptrs,
    const long long* __restrict__ u_scratch_ptrs,
    const long long* __restrict__ tile_nu_ptrs,
    const long long* __restrict__ tile_op_ptrs,
    const long long* __restrict__ tile_diag_ptrs,
    const int* __restrict__ ms,
    const int* __restrict__ ns,
    const int* __restrict__ block_sizes,
    const int* __restrict__ is_g_fp16_arr,
    const int* __restrict__ ns_steps_arr,
    const int* __restrict__ is_quintic_arr,
    const int* __restrict__ nesterov_arr,
    const int* __restrict__ ns_cadences,
    const float* __restrict__ betas,
    const float* __restrict__ one_m_betas,
    const long long* __restrict__ step_ptrs,
    int n_tensors
) {
    __shared__ float smem_A[64][65];
    __shared__ float smem_G[64][65];
    __shared__ BlockPolarWork64 smem_W;
    __shared__ double smem_d[8];
    __shared__ float smem_f[8];
    __shared__ int smem_i[8];

    const int tid = threadIdx.x;

    for (int t = static_cast<int>(blockIdx.x); t < n_tensors; t += static_cast<int>(gridDim.x)) {
        const int M = ms[t];
        const int N = ns[t];
        const int B = block_sizes[t];
        if (M <= 0 || N <= 0) continue;
        if ((B != 16 && B != 32 && B != 64) || (M % B != 0) || (N % B != 0)) continue;

        const int cad = ns_cadences[t];
        const long long* sp = reinterpret_cast<const long long*>(static_cast<uintptr_t>(step_ptrs[t]));
        const long long cur_step = (sp != nullptr) ? sp[0] : 0ll;
        const bool on_cad = (cad <= 1) || ((cur_step % static_cast<long long>(cad)) == 0ll);
        if (!on_cad) continue;

        const void* g_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(grad_ptrs[t]));
        const float* m_in = reinterpret_cast<const float*>(static_cast<uintptr_t>(mom_in_ptrs[t]));
        float* u_scr = reinterpret_cast<float*>(static_cast<uintptr_t>(u_scratch_ptrs[t]));
        double* tile_nu = reinterpret_cast<double*>(static_cast<uintptr_t>(tile_nu_ptrs[t]));
        double* tile_op = reinterpret_cast<double*>(static_cast<uintptr_t>(tile_op_ptrs[t]));
        int* tile_diag = reinterpret_cast<int*>(static_cast<uintptr_t>(tile_diag_ptrs[t]));

        const int is_g_fp16 = is_g_fp16_arr[t];
        const int ns_steps = ns_steps_arr[t];
        const bool is_quintic = (is_quintic_arr[t] != 0);
        const bool nesterov = (nesterov_arr[t] != 0);
        const float beta = betas[t];
        const float one_m_beta = one_m_betas[t];

        const int P_cnt = M / B;
        const int Q_cnt = N / B;
        const int pq_tot = P_cnt * Q_cnt;
        const int BB = B * B;

        for (int t_idx = static_cast<int>(blockIdx.y); t_idx < pq_tot; t_idx += static_cast<int>(gridDim.y)) {
            const int tp = t_idx / Q_cnt;
            const int tq = t_idx - tp * Q_cnt;
            const int r0 = tp * B;
            const int c0 = tq * B;

            int tile_fin_l = 1;
            float tmax_l = 0.0f;
            for (int rc = tid; rc < BB; rc += 256) {
                const int lr = rc / B;
                const int lc = rc - lr * B;
                const long long idx = static_cast<long long>(r0 + lr) * static_cast<long long>(N) + static_cast<long long>(c0 + lc);
                const float g = load_elem_f32(g_in, idx, is_g_fp16);
                const float mo = m_in[idx];
                const float m = __fadd_rn(__fmul_rn(beta, mo), __fmul_rn(one_m_beta, g));
                const float val = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                if ((!isfin_f(g)) || (!isfin_f(mo)) || (!isfin_f(m)) || (!isfin_f(val))) {
                    tile_fin_l = 0;
                }
                smem_A[lr][lc] = val;
                tmax_l = fmaxf(tmax_l, fabsf(val));
            }
            if (block256_all_true(tile_fin_l, smem_i) == 0) {
                const float qnan = __int_as_float(0x7fc00000);
                for (int rc = tid; rc < BB; rc += 256) {
                    const int lr = rc / B;
                    const int lc = rc - lr * B;
                    u_scr[static_cast<long long>(r0 + lr) * static_cast<long long>(N) + static_cast<long long>(c0 + lc)] = qnan;
                }
                if (tid == 0) {
                    tile_nu[t_idx] = 0.0;
                    tile_op[t_idx] = __longlong_as_double(0x7ff0000000000000ll);
                    tile_diag[t_idx] = 0;
                }
                __syncthreads();
                continue;
            }

            const float tmax = block256_allreduce_max_f(tmax_l, smem_f);
            if (tmax <= 0.0f) {
                for (int rc = tid; rc < BB; rc += 256) {
                    const int lr = rc / B;
                    const int lc = rc - lr * B;
                    u_scr[static_cast<long long>(r0 + lr) * static_cast<long long>(N) + static_cast<long long>(c0 + lc)] = 0.0f;
                }
                if (tid == 0) {
                    tile_nu[t_idx] = 0.0;
                    tile_op[t_idx] = 0.0;
                    tile_diag[t_idx] = 1;
                }
                __syncthreads();
                continue;
            }

            const double t_safe_d = static_cast<double>(tmax);
            double t_sq_l = 0.0;
            for (int rc = tid; rc < BB; rc += 256) {
                const int lr = rc / B;
                const int lc = rc - lr * B;
                const double v = __ddiv_rn(static_cast<double>(smem_A[lr][lc]), t_safe_d);
                t_sq_l = __dadd_rn(t_sq_l, __dmul_rn(v, v));
            }
            const double t_frob_s = __dsqrt_rn(block256_allreduce_sum_d(t_sq_l, smem_d));
            for (int rc = tid; rc < BB; rc += 256) {
                const int lr = rc / B;
                const int lc = rc - lr * B;
                const double v = __ddiv_rn(static_cast<double>(smem_A[lr][lc]), t_safe_d);
                smem_A[lr][lc] = static_cast<float>(__ddiv_rn(v, t_frob_s));
            }
            __syncthreads();

            blockpolar_run_ns_smem_strip<true>(smem_A, smem_G, smem_W.ns.T1, smem_W.ns.T2, B, ns_steps, is_quintic);
            int diag_like_t = 0;
            const double op_ub_t = blockpolar_inward_cap_smem_f32(smem_A, smem_G, smem_W.chol.R_tri, smem_f, smem_i, B, diag_like_t);

            // Raw FP64 nuclear dot product <g_eff_tile, u_tile> stays in [1.96e-90, 1.4e42]
            // (deep inside FP64 normal range for ALL finite FP32 inputs!) and is scaled by safe_s in Kernel 2.
            double nu_l = 0.0;
            for (int rc = tid; rc < BB; rc += 256) {
                const int lr = rc / B;
                const int lc = rc - lr * B;
                const long long idx = static_cast<long long>(r0 + lr) * static_cast<long long>(N) + static_cast<long long>(c0 + lc);
                const float g = load_elem_f32(g_in, idx, is_g_fp16);
                const float m = __fadd_rn(__fmul_rn(beta, m_in[idx]), __fmul_rn(one_m_beta, g));
                const float eval = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                const float uval = smem_A[lr][lc];
                u_scr[idx] = uval;
                nu_l = __dadd_rn(nu_l, __dmul_rn(static_cast<double>(eval), static_cast<double>(uval)));
            }
            const double nu_sum = block256_allreduce_sum_d(nu_l, smem_d);
            const double nu_pq = isfin_d(nu_sum) ? fmax(0.0, nu_sum) : __longlong_as_double(0x7ff8000000000000ll);
            if (tid == 0) {
                tile_nu[t_idx] = nu_pq;
                tile_op[t_idx] = op_ub_t;
                tile_diag[t_idx] = diag_like_t;
            }
            __syncthreads();
        }
    }
}

// Kernel 2 (Pass 0 + Stage B + O6 Guard + Rare Attempt-1 Fallback + Writeback):
// Consumes tile-parallel Stage A outputs directly on `attempt == 0`, with low register pressure!
extern "C" __global__ void __launch_bounds__(256, 1)
chord_v67_batched_atg_blockpolar_o6_kernel(
    const long long* __restrict__ param_in_ptrs,
    const long long* __restrict__ param_out_ptrs,
    const long long* __restrict__ grad_ptrs,
    const long long* __restrict__ mom_in_ptrs,
    const long long* __restrict__ mom_out_ptrs,
    const long long* __restrict__ u_scratch_ptrs,
    const long long* __restrict__ tile_nu_ptrs,
    const long long* __restrict__ tile_op_ptrs,
    const long long* __restrict__ tile_diag_ptrs,
    const int* __restrict__ ms,
    const int* __restrict__ ns,
    const int* __restrict__ block_sizes,
    const int* __restrict__ is_p_fp16_arr,
    const int* __restrict__ is_g_fp16_arr,
    const int* __restrict__ apply_wd_arr,
    const int* __restrict__ ns_steps_arr,
    const int* __restrict__ nesterov_arr,
    const int* __restrict__ ns_cadences,
    const int* __restrict__ has_box_arr,
    const float* __restrict__ wd_muls,
    const float* __restrict__ betas,
    const float* __restrict__ one_m_betas,
    const float* __restrict__ box_los,
    const float* __restrict__ box_his,
    const double* __restrict__ eps_arr,
    const double* __restrict__ step_scales,
    const double* __restrict__ frob_floors,
    const double* __restrict__ guard_gammas,
    const long long* __restrict__ step_ptrs,
    unsigned long long* __restrict__ restart_cnt_dev,
    int* __restrict__ bad_flag_dev,
    int n_tensors
) {
    constexpr double U64 = 1.1102230246251565e-16;
    constexpr double SUB64 = 4.9406564584124654e-324;

    __shared__ float smem_A[64][65];
    __shared__ float smem_G[64][65];
    __shared__ BlockPolarWork64 smem_W;
    __shared__ double smem_d[8];
    __shared__ float smem_f[8];
    __shared__ int smem_i[8];
    // Uniform CTA-wide scalar state in SMEM (80 B) so zero Pass-0 scalars stay live in registers across Stage A!
    // smem_bp_d: [0]=safe_se_d, [1]=safe_sg_d, [2]=frob_se_d, [3]=frob_sg_d, [4]=h_eff_d, [5]=h_g_d, [6]=lhs_ub, [7]=step_scale
    // smem_bp_i: [0]=on_cad, [1]=active_e, [2]=nz_g, [3]=guard_aborted
    __shared__ double smem_bp_d[8];
    __shared__ int smem_bp_i[4];

    const int tid = threadIdx.x;

    #pragma unroll 1
    for (int t = static_cast<int>(blockIdx.x); t < n_tensors; t += static_cast<int>(gridDim.x)) {
        const int M = ms[t];
        const int N = ns[t];
        const int B = block_sizes[t];
        const long long MN = static_cast<long long>(M) * static_cast<long long>(N);
        if (M <= 0 || N <= 0) continue;
        if ((B != 16 && B != 32 && B != 64) || (M % B != 0) || (N % B != 0)) {
            if (tid == 0 && bad_flag_dev != nullptr) atomicOr(bad_flag_dev, 1);
            continue;
        }

        // ---- Pass 0: Global input finiteness + norms + O6 guard LHS (scoped -> 0 live regs after Pass 0!) ----
        {
            const void* p_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(param_in_ptrs[t]));
            const void* g_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(grad_ptrs[t]));
            const float* m_in = reinterpret_cast<const float*>(static_cast<uintptr_t>(mom_in_ptrs[t]));
            const int is_p_fp16 = is_p_fp16_arr[t];
            const int is_g_fp16 = is_g_fp16_arr[t];
            const bool nesterov = (nesterov_arr[t] != 0);
            const float beta = betas[t];
            const float one_m_beta = one_m_betas[t];

            int local_fin = 1;
            float max_e_l = 0.0f;
            float max_g_l = 0.0f;
            for (long long idx = tid; idx < MN; idx += 256ll) {
                const float g = load_elem_f32(g_in, idx, is_g_fp16);
                const float mo = m_in[idx];
                const float po = load_elem_f32(p_in, idx, is_p_fp16);
                const float m = __fadd_rn(__fmul_rn(beta, mo), __fmul_rn(one_m_beta, g));
                const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                if ((!isfin_f(g)) || (!isfin_f(mo)) || (!isfin_f(po)) || (!isfin_f(m)) || (!isfin_f(ge))) {
                    local_fin = 0;
                }
                max_e_l = fmaxf(max_e_l, fabsf(ge));
                max_g_l = fmaxf(max_g_l, fabsf(g));
            }
            if (block256_all_true(local_fin, smem_i) == 0) {
                if (tid == 0 && bad_flag_dev != nullptr) atomicOr(bad_flag_dev, 1);
                continue;
            }
            const float max_e = block256_allreduce_max_f(max_e_l, smem_f);
            const float max_g = block256_allreduce_max_f(max_g_l, smem_f);
            const bool nz_e = (max_e > 0.0f);
            const bool nz_g = (max_g > 0.0f);
            const double safe_se_d = nz_e ? static_cast<double>(max_e) : 1.0;
            const double safe_sg_d = nz_g ? static_cast<double>(max_g) : 1.0;

            double sq_e_l = 0.0;
            double sq_g_l = 0.0;
            int g_nnz_l = 0;
            for (long long idx = tid; idx < MN; idx += 256ll) {
                const float g = load_elem_f32(g_in, idx, is_g_fp16);
                const float m = __fadd_rn(__fmul_rn(beta, m_in[idx]), __fmul_rn(one_m_beta, g));
                const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                if (nz_e) {
                    const double es = __ddiv_rn(static_cast<double>(ge), safe_se_d);
                    sq_e_l = __dadd_rn(sq_e_l, __dmul_rn(es, es));
                }
                if (nz_g) {
                    const double gs = __ddiv_rn(static_cast<double>(g), safe_sg_d);
                    sq_g_l = __dadd_rn(sq_g_l, __dmul_rn(gs, gs));
                    if (g != 0.0f) g_nnz_l += 1;
                }
            }
            const double frob_se_d = nz_e ? __dsqrt_rn(block256_allreduce_sum_d(sq_e_l, smem_d)) : 0.0;
            const double frob_ed = nz_e ? __dmul_rn(frob_se_d, safe_se_d) : 0.0;
            const double frob_sg_d = nz_g ? __dsqrt_rn(block256_allreduce_sum_d(sq_g_l, smem_d)) : 0.0;
            const double frob_gd = nz_g ? __dmul_rn(frob_sg_d, safe_sg_d) : 0.0;
            const int g_nnz_tot = block256_allreduce_sum_i(g_nnz_l, smem_i);

            const double eps = eps_arr[t];
            bool active_e = (eps == 0.0) ? nz_e : (nz_e && (frob_ed > eps));
            if (nz_e && (eps == 1e-12) && (static_cast<double>(max_e) < 2.0e-12) && (frob_ed >= 0.5e-12) && (frob_ed <= 2.0e-12)) {
                uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull, a3 = 0ull;
                for (long long idx = tid; idx < MN; idx += 256ll) {
                    const float g = load_elem_f32(g_in, idx, is_g_fp16);
                    const float m = __fadd_rn(__fmul_rn(beta, m_in[idx]), __fmul_rn(one_m_beta, g));
                    const float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                    u256_accum_f32(a0, a1, a2, a3, ge);
                }
                active_e = block256_u256_gt_1e12(a0, a1, a2, a3, smem_W.u256, smem_i);
            }

            const double step_scale = step_scales[t];
            const double frob_floor = frob_floors[t];
            const double guard_gamma = guard_gammas[t];
            double h_eff_d = rms_trust_dev_d(frob_ed, frob_floor);
            const double h_g_d = rms_trust_dev_d(frob_gd, frob_floor);
            if (guard_gamma > 0.0 || frob_floor > 0.0) {
                h_eff_d = fmax(0.0, fmin(h_eff_d, h_g_d));
            }
            const int cad = ns_cadences[t];
            const long long* sp = reinterpret_cast<const long long*>(static_cast<uintptr_t>(step_ptrs[t]));
            const long long cur_step = (sp != nullptr) ? sp[0] : 0ll;
            const bool on_cad = (cad <= 1) || ((cur_step % static_cast<long long>(cad)) == 0ll);

            double lhs_ub = 0.0;
            if (guard_gamma > 0.0) {
                const double d_elem_d = static_cast<double>(MN);
                const double frob_sg_ub = (g_nnz_tot <= 1) ? (nz_g ? 1.0 : 0.0) : __dmul_rn(frob_sg_d, 1.0 + (d_elem_d + 16.0) * U64);
                const double frob_gd_ub = (g_nnz_tot <= 1) ? (nz_g ? safe_sg_d : 0.0) : __dmul_rn(__dmul_rn(frob_sg_ub, safe_sg_d), 1.0 + 4.0 * U64);
                const double h_g_ub = (frob_floor > 0.0) ? fmin(1.0, fmax(0.0, __dmul_rn(__ddiv_rn(frob_gd_ub, frob_floor), 1.0 + 4.0 * U64))) : 1.0;
                const double eff_step_g_ub = __dadd_rn(__dmul_rn(__dmul_rn(h_g_ub, step_scale), 1.0 + 8.0 * U64), 4.0 * SUB64);
                lhs_ub = (step_scale > 0.0)
                    ? __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, eff_step_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64)
                    : __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, h_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64);
            }

            if (tid == 0) {
                smem_bp_d[0] = safe_se_d;
                smem_bp_d[1] = safe_sg_d;
                smem_bp_d[2] = frob_se_d;
                smem_bp_d[3] = frob_sg_d;
                smem_bp_d[4] = h_eff_d;
                smem_bp_d[5] = h_g_d;
                smem_bp_d[6] = lhs_ub;
                smem_bp_d[7] = step_scale;
                smem_bp_i[0] = on_cad ? 1 : 0;
                smem_bp_i[1] = active_e ? 1 : 0;
                smem_bp_i[2] = nz_g ? 1 : 0;
                smem_bp_i[3] = 0;
            }
            __syncthreads();
        }

        // Unified direction + O6 guard loop reading uniform state from SMEM/L1 (minimal register live range!):
        #pragma unroll 1
        for (int attempt = 0; attempt < 3; ++attempt) {
            const bool on_cad = (smem_bp_i[0] != 0);
            if (attempt == 1 && !on_cad) continue;
            const bool use_grad = (attempt > 0);
            const bool run_polar = (attempt <= 1) && on_cad;
            const bool nz_s = use_grad ? (smem_bp_i[2] != 0) : (smem_bp_i[1] != 0);
            float* u_scr = reinterpret_cast<float*>(static_cast<uintptr_t>(u_scratch_ptrs[t]));

            if (!nz_s) {
                for (long long idx = tid; idx < MN; idx += 256ll) u_scr[idx] = 0.0f;
                __syncthreads();
            } else if (!run_polar) {
                const void* g_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(grad_ptrs[t]));
                const float* m_in = reinterpret_cast<const float*>(static_cast<uintptr_t>(mom_in_ptrs[t]));
                const int is_g_fp16 = is_g_fp16_arr[t];
                const bool nesterov = (nesterov_arr[t] != 0);
                const float beta = betas[t];
                const float one_m_beta = one_m_betas[t];
                const double safe_s = use_grad ? smem_bp_d[1] : smem_bp_d[0];
                const double frob_s = use_grad ? smem_bp_d[3] : smem_bp_d[2];

                double u_sq_l = 0.0;
                double u_max_l = 0.0;
                int u_nnz_l = 0;
                for (long long idx = tid; idx < MN; idx += 256ll) {
                    const float g = load_elem_f32(g_in, idx, is_g_fp16);
                    float src = g;
                    if (!use_grad) {
                        const float m = __fadd_rn(__fmul_rn(beta, m_in[idx]), __fmul_rn(one_m_beta, g));
                        src = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                    }
                    const double ur = static_cast<double>(static_cast<float>(__ddiv_rn(__ddiv_rn(static_cast<double>(src), safe_s), frob_s)));
                    u_sq_l = __dadd_rn(u_sq_l, __dmul_rn(ur, ur));
                    u_max_l = fmax(u_max_l, fabs(ur));
                    if (ur != 0.0) u_nnz_l += 1;
                }
                const double u_norm_d = __dsqrt_rn(block256_allreduce_sum_d(u_sq_l, smem_d));
                const double u_max_all = block256_allreduce_max_d(u_max_l, smem_d);
                const int u_nnz_tot = block256_allreduce_sum_i(u_nnz_l, smem_i);
                const double vec_eps_d = static_cast<double>(MN + 8ll) * U64;
                const double vec_shrink_d = 1.0 + fmax(4.0e-7, static_cast<double>(MN + 8ll) * 2.0 * U64);
                const double u_ub_d = (u_nnz_tot <= 1) ? u_max_all : __dmul_rn(u_norm_d, 1.0 + vec_eps_d);
                double denom = frob_s;
                if (u_ub_d > 1.0) denom = __dmul_rn(frob_s, __dmul_rn(u_ub_d, vec_shrink_d));
                for (long long idx = tid; idx < MN; idx += 256ll) {
                    const float g = load_elem_f32(g_in, idx, is_g_fp16);
                    float src = g;
                    if (!use_grad) {
                        const float m = __fadd_rn(__fmul_rn(beta, m_in[idx]), __fmul_rn(one_m_beta, g));
                        src = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                    }
                    u_scr[idx] = static_cast<float>(__ddiv_rn(__ddiv_rn(static_cast<double>(src), safe_s), denom));
                }
                __syncthreads();
            } else {
                // Stage A for attempt == 0 was ALREADY computed in parallel by blockpolar_tiles_kernel!
                // Only on rare O6 guard restart (`attempt == 1`) do we run cubic Stage A on raw `g` here.
                if (attempt == 1) {
                    const int Q_cnt_a = N / B;
                    const int pq_tot_a = (M / B) * Q_cnt_a;
                    const void* g_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(grad_ptrs[t]));
                    const int is_g_fp16 = is_g_fp16_arr[t];
                    double* tile_nu_a = reinterpret_cast<double*>(static_cast<uintptr_t>(tile_nu_ptrs[t]));
                    double* tile_op_a = reinterpret_cast<double*>(static_cast<uintptr_t>(tile_op_ptrs[t]));
                    int* tile_diag = reinterpret_cast<int*>(static_cast<uintptr_t>(tile_diag_ptrs[t]));
                    const int ns_steps = ns_steps_arr[t];
                    const int BB = B * B;
                    #pragma unroll 1
                    for (int t_idx = 0; t_idx < pq_tot_a; ++t_idx) {
                        const int tp = t_idx / Q_cnt_a;
                        const int tq = t_idx - tp * Q_cnt_a;
                        const int r0 = tp * B;
                        const int c0 = tq * B;

                        float tmax_l = 0.0f;
                        for (int rc = tid; rc < BB; rc += 256) {
                            const int lr = rc / B;
                            const int lc = rc - lr * B;
                            const long long idx = static_cast<long long>(r0 + lr) * static_cast<long long>(N) + static_cast<long long>(c0 + lc);
                            const float val = load_elem_f32(g_in, idx, is_g_fp16);
                            smem_A[lr][lc] = val;
                            tmax_l = fmaxf(tmax_l, fabsf(val));
                        }
                        __syncthreads();
                        const float tmax = block256_allreduce_max_f(tmax_l, smem_f);
                        if (tmax <= 0.0f) {
                            for (int rc = tid; rc < BB; rc += 256) {
                                const int lr = rc / B;
                                const int lc = rc - lr * B;
                                u_scr[static_cast<long long>(r0 + lr) * static_cast<long long>(N) + static_cast<long long>(c0 + lc)] = 0.0f;
                            }
                            if (tid == 0) {
                                tile_nu_a[t_idx] = 0.0;
                                tile_op_a[t_idx] = 0.0;
                                tile_diag[t_idx] = 1;
                            }
                            __syncthreads();
                            continue;
                        }

                        const double t_safe_d = static_cast<double>(tmax);
                        double t_sq_l = 0.0;
                        for (int rc = tid; rc < BB; rc += 256) {
                            const int lr = rc / B;
                            const int lc = rc - lr * B;
                            const double v = __ddiv_rn(static_cast<double>(smem_A[lr][lc]), t_safe_d);
                            t_sq_l = __dadd_rn(t_sq_l, __dmul_rn(v, v));
                        }
                        const double t_frob_s = __dsqrt_rn(block256_allreduce_sum_d(t_sq_l, smem_d));
                        for (int rc = tid; rc < BB; rc += 256) {
                            const int lr = rc / B;
                            const int lc = rc - lr * B;
                            const double v = __ddiv_rn(static_cast<double>(smem_A[lr][lc]), t_safe_d);
                            smem_A[lr][lc] = static_cast<float>(__ddiv_rn(v, t_frob_s));
                        }
                        __syncthreads();

                        blockpolar_run_ns_smem_strip<false>(smem_A, smem_G, smem_W.ns.T1, smem_W.ns.T2, B, ns_steps, false);
                        int diag_like_t = 0;
                        const double op_ub_t = blockpolar_inward_cap_smem_f32(smem_A, smem_G, smem_W.chol.R_tri, smem_f, smem_i, B, diag_like_t);

                        double nu_l = 0.0;
                        for (int rc = tid; rc < BB; rc += 256) {
                            const int lr = rc / B;
                            const int lc = rc - lr * B;
                            const long long idx = static_cast<long long>(r0 + lr) * static_cast<long long>(N) + static_cast<long long>(c0 + lc);
                            const float eval = load_elem_f32(g_in, idx, is_g_fp16);
                            const float uval = smem_A[lr][lc];
                            u_scr[idx] = uval;
                            nu_l = __dadd_rn(nu_l, __dmul_rn(static_cast<double>(eval), static_cast<double>(uval)));
                        }
                        const double nu_sum = block256_allreduce_sum_d(nu_l, smem_d);
                        const double nu_pq = isfin_d(nu_sum) ? fmax(0.0, nu_sum) : __longlong_as_double(0x7ff8000000000000ll);
                        if (tid == 0) {
                            tile_nu_a[t_idx] = nu_pq;
                            tile_op_a[t_idx] = op_ub_t;
                            tile_diag[t_idx] = diag_like_t;
                        }
                        __syncthreads();
                    }
                }

                // Stage B: Nuclear weights alpha_pq + global outward blockwise l_2-of-spectral cap <= 1.0
                const int Q_cnt = N / B;
                const int pq_tot = (M / B) * Q_cnt;
                double* tile_nu = reinterpret_cast<double*>(static_cast<uintptr_t>(tile_nu_ptrs[t]));
                double* tile_op = reinterpret_cast<double*>(static_cast<uintptr_t>(tile_op_ptrs[t]));
                const double safe_s = use_grad ? smem_bp_d[1] : smem_bp_d[0];
                int tile_ok_l = 1;
                double nu_sq_l = 0.0;
                for (int ti = tid; ti < pq_tot; ti += 256) {
                    const double nv = __ddiv_rn(tile_nu[ti], safe_s);
                    const double ot = tile_op[ti];
                    if (!isfin_d(nv) || !isfin_d(ot) || ot < 0.0) tile_ok_l = 0;
                    tile_nu[ti] = nv;
                    nu_sq_l = __dadd_rn(nu_sq_l, __dmul_rn(nv, nv));
                }
                const int all_tiles_ok = block256_all_true(tile_ok_l, smem_i);
                const double nu_l2 = __dsqrt_rn(block256_allreduce_sum_d(nu_sq_l, smem_d));
                if (all_tiles_ok == 0 || !isfin_d(nu_l2)) {
                    const float qnan = __int_as_float(0x7fc00000);
                    for (long long idx = tid; idx < MN; idx += 256ll) u_scr[idx] = qnan;
                    if (tid == 0) {
                        if (bad_flag_dev != nullptr) atomicOr(bad_flag_dev, 1);
                        smem_bp_i[3] = 1;
                    }
                    __syncthreads();
                } else if (!(nu_l2 > 0.0)) {
                    for (long long idx = tid; idx < MN; idx += 256ll) u_scr[idx] = 0.0f;
                    __syncthreads();
                } else {
                    const double f32_margin = 1.0 + __dmul_rn(1.1920928955078125e-7, __dsqrt_rn(static_cast<double>(B)));
                    const double sub_margin = __dmul_rn(1.401298464324817e-45, static_cast<double>(B));
                    double tot_op_sq_l = 0.0;
                    double max_op_l = 0.0;
                    int nz_blk_l = 0;
                    for (int ti = tid; ti < pq_tot; ti += 256) {
                        const double alpha = __ddiv_rn(tile_nu[ti], nu_l2);
                        const double op_t = tile_op[ti];
                        if (alpha > 0.0 && op_t > 0.0) {
                            double op_scaled_ub = op_t;
                            if (!(pq_tot == 1 && alpha == 1.0)) {
                                op_scaled_ub = __dadd_rn(__dmul_rn(__dmul_rn(alpha, op_t), f32_margin), sub_margin);
                            }
                            nz_blk_l += 1;
                            tot_op_sq_l = __dadd_rn(tot_op_sq_l, __dmul_rn(op_scaled_ub, op_scaled_ub));
                            max_op_l = fmax(max_op_l, op_scaled_ub);
                        }
                    }
                    const double tot_op_l2 = __dsqrt_rn(block256_allreduce_sum_d(tot_op_sq_l, smem_d));
                    const double max_op_all = block256_allreduce_max_d(max_op_l, smem_d);
                    const int nz_blk_tot = block256_allreduce_sum_i(nz_blk_l, smem_i);
                    const double tot_ub = (nz_blk_tot <= 1)
                        ? max_op_all
                        : __dmul_rn(tot_op_l2, 1.0 + static_cast<double>(pq_tot + 8) * U64);
                    if (!isfin_d(tot_ub)) {
                        const float qnan = __int_as_float(0x7fc00000);
                        for (long long idx = tid; idx < MN; idx += 256ll) u_scr[idx] = qnan;
                        if (tid == 0) {
                            if (bad_flag_dev != nullptr) atomicOr(bad_flag_dev, 1);
                            smem_bp_i[3] = 1;
                        }
                        __syncthreads();
                    } else {
                        const double global_inv_denom = (tot_ub > 1.0) ? __ddiv_rn(1.0, __dmul_rn(tot_ub, 1.0 + 4.0e-7)) : 1.0;

                        for (long long idx = tid; idx < MN; idx += 256ll) {
                            const int r = static_cast<int>(idx / static_cast<long long>(N));
                            const int c = static_cast<int>(idx - static_cast<long long>(r) * static_cast<long long>(N));
                            const int ti = (r / B) * Q_cnt + (c / B);
                            const double alpha_eff = __dmul_rn(__ddiv_rn(tile_nu[ti], nu_l2), global_inv_denom);
                            u_scr[idx] = static_cast<float>(__dmul_rn(alpha_eff, static_cast<double>(u_scr[idx])));
                        }
                        __syncthreads();
                    }
                }
            }

            if (smem_bp_i[3] != 0) break;
            if (guard_gammas[t] <= 0.0) break;

            const double h_chk = (attempt == 0) ? smem_bp_d[4] : smem_bp_d[5];
            const double step_scale = smem_bp_d[7];
            const double safe_sg_d = smem_bp_d[1];
            const double lhs_ub = smem_bp_d[6];
            const bool nz_g = (smem_bp_i[2] != 0);
            const void* g_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(grad_ptrs[t]));
            const int is_g_fp16 = is_g_fp16_arr[t];
            const float eff_s_f = static_cast<float>(__dmul_rn(h_chk, step_scale));
            double ip_l = 0.0;
            double abs_l = 0.0;
            for (long long idx = tid; idx < MN; idx += 256ll) {
                const float g = load_elem_f32(g_in, idx, is_g_fp16);
                const double gsd = nz_g ? __ddiv_rn(static_cast<double>(g), safe_sg_d) : 0.0;
                const float uc = u_scr[idx];
                const double term = (step_scale > 0.0)
                    ? static_cast<double>(__fmul_rn(eff_s_f, uc))
                    : static_cast<double>(uc);
                const double pr = __dmul_rn(gsd, term);
                ip_l = __dadd_rn(ip_l, pr);
                abs_l = __dadd_rn(abs_l, fabs(pr));
            }
            const double d_elem_d = static_cast<double>(MN);
            const double ip_d = block256_allreduce_sum_d(ip_l, smem_d);
            const double abs_d = block256_allreduce_sum_d(abs_l, smem_d);
            const double ip_lb = __dsub_rn(__dsub_rn(ip_d, __dmul_rn((d_elem_d + 16.0) * U64, abs_d)), 4.0 * (d_elem_d + 2.0) * SUB64);
            double rhs_lb = ip_lb;
            if (step_scale <= 0.0) {
                const double h_fd = static_cast<double>(static_cast<float>(h_chk));
                const double hip = __dmul_rn(h_fd, ip_lb);
                rhs_lb = __dsub_rn(__dsub_rn(hip, __dmul_rn(4.0 * U64, fabs(hip))), 4.0 * SUB64);
            }
            const bool aligned = (!nz_g) || ((h_chk >= 0.0) && isfin_d(rhs_lb) && isfin_d(lhs_ub) && (rhs_lb >= lhs_ub));
            if (aligned) {
                if (tid == 0) smem_bp_d[4] = h_chk;
                __syncthreads();
                break;
            }
            if (attempt == 0 && tid == 0 && restart_cnt_dev != nullptr) {
                atomicAdd(restart_cnt_dev, 1ull);
            }
            if (attempt == 2) {
                if (tid == 0) {
                    if (bad_flag_dev != nullptr) atomicOr(bad_flag_dev, 1);
                    smem_bp_i[3] = 1;
                }
                __syncthreads();
            }
        }
        if (smem_bp_i[3] != 0) continue;

        // Output finiteness check BEFORE writing staged outputs (re-read write metadata here!)
        const void* p_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(param_in_ptrs[t]));
        void* p_out = reinterpret_cast<void*>(static_cast<uintptr_t>(param_out_ptrs[t]));
        const void* g_in = reinterpret_cast<const void*>(static_cast<uintptr_t>(grad_ptrs[t]));
        const float* m_in = reinterpret_cast<const float*>(static_cast<uintptr_t>(mom_in_ptrs[t]));
        float* m_out = reinterpret_cast<float*>(static_cast<uintptr_t>(mom_out_ptrs[t]));
        const float* u_scr = reinterpret_cast<const float*>(static_cast<uintptr_t>(u_scratch_ptrs[t]));
        const int is_p_fp16 = is_p_fp16_arr[t];
        const int is_g_fp16 = is_g_fp16_arr[t];
        const bool apply_wd = (apply_wd_arr[t] != 0);
        const bool has_box = (has_box_arr[t] != 0);
        const float wd_mul = wd_muls[t];
        const float beta = betas[t];
        const float one_m_beta = one_m_betas[t];
        const float box_lo = box_los[t];
        const float box_hi = box_his[t];

        const float eff_step = static_cast<float>(__dmul_rn(smem_bp_d[4], smem_bp_d[7]));
        int local_fin_out = 1;
        for (long long idx = tid; idx < MN; idx += 256ll) {
            float pv = load_elem_f32(p_in, idx, is_p_fp16);
            if (apply_wd) pv = __fmul_rn(pv, wd_mul);
            pv = __fadd_rn(pv, -__fmul_rn(eff_step, u_scr[idx]));
            if (has_box && (pv == pv)) pv = fminf(box_hi, fmaxf(box_lo, pv));
            unsigned short hb = 0u;
            const float pr = round_to_param_dtype(pv, is_p_fp16, hb);
            if (!isfin_f(pr)) local_fin_out = 0;
        }
        if (block256_all_true(local_fin_out, smem_i) == 0) {
            if (tid == 0 && bad_flag_dev != nullptr) atomicOr(bad_flag_dev, 1);
            continue;
        }
        for (long long idx = tid; idx < MN; idx += 256ll) {
            const float g = load_elem_f32(g_in, idx, is_g_fp16);
            const float m = __fadd_rn(__fmul_rn(beta, m_in[idx]), __fmul_rn(one_m_beta, g));
            float pv = load_elem_f32(p_in, idx, is_p_fp16);
            if (apply_wd) pv = __fmul_rn(pv, wd_mul);
            pv = __fadd_rn(pv, -__fmul_rn(eff_step, u_scr[idx]));
            if (has_box && (pv == pv)) pv = fminf(box_hi, fmaxf(box_lo, pv));
            unsigned short hb = 0u;
            const float pr = round_to_param_dtype(pv, is_p_fp16, hb);
            m_out[idx] = m;
            store_elem_f32(p_out, idx, pr, hb, is_p_fp16);
        }
        __syncthreads();
    }
}

// ============================================================================
// DELIVERABLE 1E: Single Batched Atomic Commit + Device Cadence Counter Update
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 2)
chord_v67_batched_atg_commit_kernel(
    const long long* __restrict__ dst_ptrs,
    const long long* __restrict__ src_ptrs,
    const long long* __restrict__ cum_elems,
    const int* __restrict__ is_fp16_arr,
    const long long* __restrict__ active_step_ptrs,
    int* __restrict__ bad_flag_pair,
    unsigned long long* __restrict__ tmp_rst_pair,
    unsigned long long* __restrict__ live_rst_dev,
    unsigned long long* __restrict__ nf_skips_dev,
    long long* __restrict__ global_step_dev,
    long long total_elems,
    int n_pairs,
    int n_active_params,
    int slot
) {
    const int bad = bad_flag_pair[slot];
    if (bad == 0 && total_elems > 0ll && n_pairs > 0) {
        const long long stride = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
        for (long long gid = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) + static_cast<long long>(threadIdx.x);
             gid < total_elems;
             gid += stride) {
            const int p = find_tensor_idx(cum_elems, n_pairs, gid);
            const long long idx = gid - cum_elems[p];
            if (is_fp16_arr[p] != 0) {
                unsigned short* dst = reinterpret_cast<unsigned short*>(static_cast<uintptr_t>(dst_ptrs[p]));
                const unsigned short* src = reinterpret_cast<const unsigned short*>(static_cast<uintptr_t>(src_ptrs[p]));
                dst[idx] = src[idx];
            } else {
                uint32_t* dst = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dst_ptrs[p]));
                const uint32_t* src = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(src_ptrs[p]));
                dst[idx] = src[idx];
            }
        }
    }
    if (blockIdx.x == 0) {
        if (bad == 0 && active_step_ptrs != nullptr) {
            for (int i = threadIdx.x; i < n_active_params; i += blockDim.x) {
                long long* sp = reinterpret_cast<long long*>(static_cast<uintptr_t>(active_step_ptrs[i]));
                if (sp != nullptr) *sp += 1ll;
            }
        }
        if (threadIdx.x == 0) {
            if (bad == 0) {
                if (global_step_dev != nullptr) *global_step_dev += 1ll;
                if (live_rst_dev != nullptr && tmp_rst_pair != nullptr) *live_rst_dev += tmp_rst_pair[slot];
            } else {
                if (nf_skips_dev != nullptr) *nf_skips_dev += 1ull;
            }
            // Race-free ping-pong self-clear of the OTHER slot for next step (0 extra `.zero_()` launches!)
            const int next_slot = slot ^ 1;
            bad_flag_pair[next_slot] = 0;
            if (tmp_rst_pair != nullptr) tmp_rst_pair[next_slot] = 0ull;
        }
    }
}

// ============================================================================
// DELIVERABLE 2: Fused 1-Pass SM 7.5 Clos3Linear Forward + Recompute Backward
//                (Zero Intermediate HBM Writes, Dynamic SMEM <= 48 KB)
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 1)
chord_v67_fused_clos3_fwd_kernel(
    const void* __restrict__ X,
    const void* __restrict__ B1,
    const void* __restrict__ B2,
    const void* __restrict__ B3,
    const void* __restrict__ BIAS,
    void* __restrict__ Y,
    long long T,
    int a, int b, int m,
    int in_copies, int out_copies,
    int t_tile,
    int is_x_fp16, int is_w_fp16, int has_bias
) {
    extern __shared__ float smem[];
    const int d = a * b;
    const int leg1_n = b * a * a;
    const int leg2_n = a * b * b;
    const int max_leg = (leg1_n > leg2_n) ? leg1_n : leg2_n;
    const bool is_contract = (in_copies > out_copies);

    float* S_A = smem;
    float* S_B = S_A + t_tile * d;
    float* W_S = S_B + t_tile * d;
    float* Y_ACC = W_S + max_leg;

    const int tid = threadIdx.x;
    const long long t0 = static_cast<long long>(blockIdx.x) * static_cast<long long>(t_tile);
    if (t0 >= T) return;
    const int t_cnt = static_cast<int>((T - t0 < static_cast<long long>(t_tile)) ? (T - t0) : static_cast<long long>(t_tile));
    const int tot_act = t_cnt * d;
    const int in_features = in_copies * d;
    const int out_features = out_copies * d;

    if (is_contract) {
        for (int idx = tid; idx < tot_act; idx += 256) Y_ACC[idx] = 0.0f;
        __syncthreads();
    }

    const int mi_start = is_contract ? 0 : static_cast<int>(blockIdx.y);
    const int mi_end = is_contract ? m : (mi_start + 1);

    for (int mi = mi_start; mi < mi_end; ++mi) {
        const int src_c = (in_copies == 1) ? 0 : mi;
        // Load X tile -> S_A and b1[mi] -> W_S
        for (int idx = tid; idx < tot_act; idx += 256) {
            const int tl = idx / d;
            const int feat = idx - tl * d;
            const long long x_off = (t0 + static_cast<long long>(tl)) * static_cast<long long>(in_features)
                + static_cast<long long>(src_c * d + feat);
            S_A[idx] = load_elem_f32(X, x_off, is_x_fp16);
        }
        const long long b1_base = static_cast<long long>(mi) * static_cast<long long>(leg1_n);
        for (int idx = tid; idx < leg1_n; idx += 256) {
            W_S[idx] = load_elem_f32(B1, b1_base + static_cast<long long>(idx), is_w_fp16);
        }
        __syncthreads();

        // Leg 1: S_B[tl, j, i_out] = sum_k S_A[tl, j, k] * b1[mi, j, i_out, k]
        for (int idx = tid; idx < tot_act; idx += 256) {
            const int tl = idx / d;
            const int rem = idx - tl * d;
            const int j = rem / a;
            const int i_out = rem - j * a;
            const int s_row = tl * d + j * a;
            const int w_row = (j * a + i_out) * a;
            float acc = 0.0f;
            for (int k = 0; k < a; ++k) {
                acc = __fmaf_rn(S_A[s_row + k], W_S[w_row + k], acc);
            }
            if (is_x_fp16) acc = f16_bits_to_f32(f32_to_f16_bits(acc));
            S_B[idx] = acc;
        }
        __syncthreads();

        // Load b2[mi] -> W_S
        const long long b2_base = static_cast<long long>(mi) * static_cast<long long>(leg2_n);
        for (int idx = tid; idx < leg2_n; idx += 256) {
            W_S[idx] = load_elem_f32(B2, b2_base + static_cast<long long>(idx), is_w_fp16);
        }
        __syncthreads();

        // Leg 2: S_A[tl, j_out, i] = sum_k S_B[tl, k, i] * b2[mi, i, j_out, k]
        for (int idx = tid; idx < tot_act; idx += 256) {
            const int tl = idx / d;
            const int rem = idx - tl * d;
            const int j_out = rem / a;
            const int i = rem - j_out * a;
            const int s_base = tl * d + i;
            const int w_row = (i * b + j_out) * b;
            float acc = 0.0f;
            for (int k = 0; k < b; ++k) {
                acc = __fmaf_rn(S_B[s_base + k * a], W_S[w_row + k], acc);
            }
            if (is_x_fp16) acc = f16_bits_to_f32(f32_to_f16_bits(acc));
            S_A[idx] = acc;
        }
        __syncthreads();

        // Load b3[mi] -> W_S
        const long long b3_base = static_cast<long long>(mi) * static_cast<long long>(leg1_n);
        for (int idx = tid; idx < leg1_n; idx += 256) {
            W_S[idx] = load_elem_f32(B3, b3_base + static_cast<long long>(idx), is_w_fp16);
        }
        __syncthreads();

        // Leg 3: val[tl, j, i_out] = sum_k S_A[tl, j, k] * b3[mi, j, i_out, k]
        for (int idx = tid; idx < tot_act; idx += 256) {
            const int tl = idx / d;
            const int rem = idx - tl * d;
            const int j = rem / a;
            const int i_out = rem - j * a;
            const int s_row = tl * d + j * a;
            const int w_row = (j * a + i_out) * a;
            float acc = 0.0f;
            for (int k = 0; k < a; ++k) {
                acc = __fmaf_rn(S_A[s_row + k], W_S[w_row + k], acc);
            }
            if (is_contract) {
                if (is_x_fp16) acc = f16_bits_to_f32(f32_to_f16_bits(acc));
                Y_ACC[idx] = __fadd_rn(Y_ACC[idx], acc);
            } else {
                if (is_x_fp16) acc = f16_bits_to_f32(f32_to_f16_bits(acc));
                const int out_feat = mi * d + rem;
                if (has_bias) acc = __fadd_rn(acc, load_elem_f32(BIAS, static_cast<long long>(out_feat), is_w_fp16));
                const long long y_off = (t0 + static_cast<long long>(tl)) * static_cast<long long>(out_features)
                    + static_cast<long long>(out_feat);
                unsigned short hb = 0u;
                const float yr = round_to_param_dtype(acc, is_x_fp16, hb);
                store_elem_f32(Y, y_off, yr, hb, is_x_fp16);
            }
        }
        __syncthreads();
    }

    if (is_contract) {
        for (int idx = tid; idx < tot_act; idx += 256) {
            const int tl = idx / d;
            const int rem = idx - tl * d;
            float acc = Y_ACC[idx];
            if (is_x_fp16) acc = f16_bits_to_f32(f32_to_f16_bits(acc));
            if (has_bias) acc = __fadd_rn(acc, load_elem_f32(BIAS, static_cast<long long>(rem), is_w_fp16));
            const long long y_off = (t0 + static_cast<long long>(tl)) * static_cast<long long>(out_features)
                + static_cast<long long>(rem);
            unsigned short hb = 0u;
            const float yr = round_to_param_dtype(acc, is_x_fp16, hb);
            store_elem_f32(Y, y_off, yr, hb, is_x_fp16);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1)
chord_v67_fused_clos3_bwd_kernel(
    const void* __restrict__ X,
    const void* __restrict__ DY,
    const void* __restrict__ B1,
    const void* __restrict__ B2,
    const void* __restrict__ B3,
    float* __restrict__ DX_F32,
    float* __restrict__ DB1_F32,
    float* __restrict__ DB2_F32,
    float* __restrict__ DB3_F32,
    float* __restrict__ DBIAS_F32,
    long long T,
    int a, int b, int m,
    int in_copies, int out_copies,
    int t_tile,
    int is_x_fp16, int is_w_fp16,
    int need_dx, int need_db1, int need_db2, int need_db3, int need_dbias
) {
    extern __shared__ float smem[];
    const int d = a * b;
    const int leg1_n = b * a * a;
    const int leg2_n = a * b * b;
    const bool is_contract = (in_copies > out_copies);
    const bool is_expand = (out_copies > in_copies);

    float* S0 = smem;
    float* S1 = S0 + t_tile * d;
    float* S2 = S1 + t_tile * d;
    float* G_CUR = S2 + t_tile * d;
    float* W_S = G_CUR + t_tile * d;

    const int tid = threadIdx.x;
    const int mi = static_cast<int>(blockIdx.y);
    const long long t0 = static_cast<long long>(blockIdx.x) * static_cast<long long>(t_tile);
    if (t0 >= T || mi >= m) return;
    const int t_cnt = static_cast<int>((T - t0 < static_cast<long long>(t_tile)) ? (T - t0) : static_cast<long long>(t_tile));
    const int tot_act = t_cnt * d;
    const int in_features = in_copies * d;
    const int out_features = out_copies * d;
    const int src_c = (in_copies == 1) ? 0 : mi;
    const int dst_c = is_contract ? 0 : mi;

    // 1. Load X -> S0 and b1[mi] -> W_S
    for (int idx = tid; idx < tot_act; idx += 256) {
        const int tl = idx / d;
        const int rem = idx - tl * d;
        const long long x_off = (t0 + static_cast<long long>(tl)) * static_cast<long long>(in_features)
            + static_cast<long long>(src_c * d + rem);
        S0[idx] = load_elem_f32(X, x_off, is_x_fp16);
    }
    const long long b1_base = static_cast<long long>(mi) * static_cast<long long>(leg1_n);
    for (int idx = tid; idx < leg1_n; idx += 256) {
        W_S[idx] = load_elem_f32(B1, b1_base + static_cast<long long>(idx), is_w_fp16);
    }
    __syncthreads();

    // 2. Recompute S1 = S0 @ b1^T (matching per-leg FP16 rounding when is_x_fp16)
    for (int idx = tid; idx < tot_act; idx += 256) {
        const int tl = idx / d;
        const int rem = idx - tl * d;
        const int j = rem / a;
        const int i_out = rem - j * a;
        const int s_row = tl * d + j * a;
        const int w_row = (j * a + i_out) * a;
        float acc = 0.0f;
        for (int k = 0; k < a; ++k) acc = __fmaf_rn(S0[s_row + k], W_S[w_row + k], acc);
        if (is_x_fp16) acc = f16_bits_to_f32(f32_to_f16_bits(acc));
        S1[idx] = acc;
    }
    __syncthreads();

    // 3. Load b2[mi] -> W_S and recompute S2 = S1 @ b2^T
    const long long b2_base = static_cast<long long>(mi) * static_cast<long long>(leg2_n);
    for (int idx = tid; idx < leg2_n; idx += 256) {
        W_S[idx] = load_elem_f32(B2, b2_base + static_cast<long long>(idx), is_w_fp16);
    }
    __syncthreads();

    for (int idx = tid; idx < tot_act; idx += 256) {
        const int tl = idx / d;
        const int rem = idx - tl * d;
        const int j_out = rem / a;
        const int i = rem - j_out * a;
        const int s_base = tl * d + i;
        const int w_row = (i * b + j_out) * b;
        float acc = 0.0f;
        for (int k = 0; k < b; ++k) acc = __fmaf_rn(S1[s_base + k * a], W_S[w_row + k], acc);
        if (is_x_fp16) acc = f16_bits_to_f32(f32_to_f16_bits(acc));
        S2[idx] = acc;
    }
    __syncthreads();

    // 4. Load dY -> G_CUR and b3[mi] -> W_S
    for (int idx = tid; idx < tot_act; idx += 256) {
        const int tl = idx / d;
        const int rem = idx - tl * d;
        const long long dy_off = (t0 + static_cast<long long>(tl)) * static_cast<long long>(out_features)
            + static_cast<long long>(dst_c * d + rem);
        G_CUR[idx] = load_elem_f32(DY, dy_off, is_x_fp16);
    }
    const long long b3_base = static_cast<long long>(mi) * static_cast<long long>(leg1_n);
    for (int idx = tid; idx < leg1_n; idx += 256) {
        W_S[idx] = load_elem_f32(B3, b3_base + static_cast<long long>(idx), is_w_fp16);
    }
    __syncthreads();

    // 5. Optional dBias (accumulated once per dst_c!)
    if (need_dbias && ((!is_contract) || mi == 0)) {
        for (int rem = tid; rem < d; rem += 256) {
            float acc = 0.0f;
            for (int tl = 0; tl < t_cnt; ++tl) acc = __fadd_rn(acc, G_CUR[tl * d + rem]);
            atomicAdd(&DBIAS_F32[dst_c * d + rem], acc);
        }
    }

    // 6. Leg 3 backward: dB3[mi, j, i_out, k] += sum_tl G_CUR[tl, j, i_out] * S2[tl, j, k]
    if (need_db3) {
        for (int widx = tid; widx < leg1_n; widx += 256) {
            const int k = widx % a;
            const int tmp = widx / a;
            const int i_out = tmp % a;
            const int j = tmp / a;
            float acc = 0.0f;
            for (int tl = 0; tl < t_cnt; ++tl) {
                const int base = tl * d + j * a;
                acc = __fmaf_rn(G_CUR[base + i_out], S2[base + k], acc);
            }
            atomicAdd(&DB3_F32[b3_base + static_cast<long long>(widx)], acc);
        }
    }
    __syncthreads();

    // Overwrite S2 with g2[tl, j, k] = sum_{i_out} G_CUR[tl, j, i_out] * b3[mi, j, i_out, k]
    for (int idx = tid; idx < tot_act; idx += 256) {
        const int tl = idx / d;
        const int rem = idx - tl * d;
        const int j = rem / a;
        const int k = rem - j * a;
        const int g_row = tl * d + j * a;
        const int w_j = j * a * a + k;
        float acc = 0.0f;
        for (int i_out = 0; i_out < a; ++i_out) {
            acc = __fmaf_rn(G_CUR[g_row + i_out], W_S[w_j + i_out * a], acc);
        }
        if (is_x_fp16) acc = f16_bits_to_f32(f32_to_f16_bits(acc));
        S2[idx] = acc;
    }
    __syncthreads();

    // 7. Leg 2 backward: load b2[mi] -> W_S, accumulate dB2, compute g1 -> G_CUR
    for (int idx = tid; idx < leg2_n; idx += 256) {
        W_S[idx] = load_elem_f32(B2, b2_base + static_cast<long long>(idx), is_w_fp16);
    }
    __syncthreads();

    if (need_db2) {
        for (int widx = tid; widx < leg2_n; widx += 256) {
            const int k = widx % b;
            const int tmp = widx / b;
            const int j_out = tmp % b;
            const int i = tmp / b;
            float acc = 0.0f;
            for (int tl = 0; tl < t_cnt; ++tl) {
                const int base = tl * d + i;
                acc = __fmaf_rn(S2[base + j_out * a], S1[base + k * a], acc);
            }
            atomicAdd(&DB2_F32[b2_base + static_cast<long long>(widx)], acc);
        }
    }
    __syncthreads();

    for (int idx = tid; idx < tot_act; idx += 256) {
        const int tl = idx / d;
        const int rem = idx - tl * d;
        const int k = rem / a;
        const int i = rem - k * a;
        const int g_base = tl * d + i;
        const int w_i = i * b * b + k;
        float acc = 0.0f;
        for (int j_out = 0; j_out < b; ++j_out) {
            acc = __fmaf_rn(S2[g_base + j_out * a], W_S[w_i + j_out * b], acc);
        }
        if (is_x_fp16) acc = f16_bits_to_f32(f32_to_f16_bits(acc));
        G_CUR[idx] = acc;
    }
    __syncthreads();

    // 8. Leg 1 backward: load b1[mi] -> W_S, accumulate dB1, write dX
    for (int idx = tid; idx < leg1_n; idx += 256) {
        W_S[idx] = load_elem_f32(B1, b1_base + static_cast<long long>(idx), is_w_fp16);
    }
    __syncthreads();

    if (need_db1) {
        for (int widx = tid; widx < leg1_n; widx += 256) {
            const int k = widx % a;
            const int tmp = widx / a;
            const int i_out = tmp % a;
            const int j = tmp / a;
            float acc = 0.0f;
            for (int tl = 0; tl < t_cnt; ++tl) {
                const int base = tl * d + j * a;
                acc = __fmaf_rn(G_CUR[base + i_out], S0[base + k], acc);
            }
            atomicAdd(&DB1_F32[b1_base + static_cast<long long>(widx)], acc);
        }
    }

    if (need_dx) {
        for (int idx = tid; idx < tot_act; idx += 256) {
            const int tl = idx / d;
            const int rem = idx - tl * d;
            const int j = rem / a;
            const int k = rem - j * a;
            const int g_row = tl * d + j * a;
            const int w_j = j * a * a + k;
            float acc = 0.0f;
            for (int i_out = 0; i_out < a; ++i_out) {
                acc = __fmaf_rn(G_CUR[g_row + i_out], W_S[w_j + i_out * a], acc);
            }
            if (is_x_fp16) acc = f16_bits_to_f32(f32_to_f16_bits(acc));
            const long long dx_off = (t0 + static_cast<long long>(tl)) * static_cast<long long>(in_features)
                + static_cast<long long>(src_c * d + rem);
            if (is_expand) {
                atomicAdd(&DX_F32[dx_off], acc);
            } else {
                DX_F32[dx_off] = acc;
            }
        }
    }
}

// ============================================================================
// DELIVERABLE 3: Coalesced SMEM-Tiled BiExpScan2D Forward & Backward Kernels
//                (Zero Global Transpose Copies, 100% Coalesced HBM, Zero Spills)
// ============================================================================

__device__ __forceinline__ double biexp_inv_z_d(int i, int L, double rho_d, double one_m_rho_d, double log_rho_d) {
    if (rho_d <= 0.0) return 1.0;
    const double a_l = (i > 0) ? (-expm1(static_cast<double>(i) * log_rho_d) / one_m_rho_d) : 0.0;
    const int r_idx = L - 1 - i;
    const double a_r = (r_idx > 0) ? (-expm1(static_cast<double>(r_idx) * log_rho_d) / one_m_rho_d) : 0.0;
    const double z = 1.0 + rho_d * (a_l + a_r);
    return 1.0 / z;
}

__device__ __forceinline__ float biexp_inv_z(int i, int L, double rho_d, double one_m_rho_d, double log_rho_d) {
    return static_cast<float>(biexp_inv_z_d(i, L, rho_d, one_m_rho_d, log_rho_d));
}

union BiExpFusedBuf64 {
    struct {
        float map_s[64][65];
        float tmp_s[64][65];
    } f;
    double dmap_s[64][65];
};

// 3A. Single-Launch Fused 2D Scan in 64x65 Bank-Conflict-Free SMEM (`H <= 64, W <= 64`)
//     1 HBM read + 1 HBM write, 0 global transposes, exact FP64 backward for `gmax > 1e30f`!
extern "C" __global__ void __launch_bounds__(256, 1)
chord_v67_biexp2d_fused_smem_kernel(
    const float* __restrict__ X,
    const float* __restrict__ RHOS_Y,
    const float* __restrict__ RHOS_X,
    float* __restrict__ Y,
    long long B, long long C, int H, int W, int transpose
) {
    __shared__ BiExpFusedBuf64 buf;
    __shared__ float invZ_x[64];
    __shared__ float invZ_y[64];
    __shared__ float smem_f[8];
    __shared__ int smem_i[8];

    auto& map_s = buf.f.map_s;
    auto& tmp_s = buf.f.tmp_s;

    const int tid = threadIdx.x;
    const long long ch = static_cast<long long>(blockIdx.x);
    const float rho_x = RHOS_X[ch];
    const float rho_y = RHOS_Y[ch];
    const double rx_d = static_cast<double>(rho_x);
    const double ry_d = static_cast<double>(rho_y);
    const double om_rx = 1.0 - rx_d;
    const double om_ry = 1.0 - ry_d;
    const double log_rx = (rx_d > 0.0 && rx_d < 1.0) ? log1p(-om_rx) : 0.0;
    const double log_ry = (ry_d > 0.0 && ry_d < 1.0) ? log1p(-om_ry) : 0.0;

    if (tid < W) invZ_x[tid] = biexp_inv_z(tid, W, rx_d, om_rx, log_rx);
    if (tid < H) invZ_y[tid] = biexp_inv_z(tid, H, ry_d, om_ry, log_ry);
    __syncthreads();

    const int HW = H * W;
    for (long long b = static_cast<long long>(blockIdx.y); b < B; b += static_cast<long long>(gridDim.y)) {
        const long long base = (b * C + ch) * static_cast<long long>(HW);

        // Coalesced load [H, W] -> map_s[h][w] + optional backward global spatial-map max prescale
        float local_max = 0.0f;
        int local_fin = 1;
        for (int idx = tid; idx < HW; idx += 256) {
            const int h = idx / W;
            const int w = idx - h * W;
            const float v = X[base + static_cast<long long>(idx)];
            map_s[h][w] = v;
            if (!isfin_f(v)) local_fin = 0;
            local_max = fmaxf(local_max, fabsf(v));
        }
        __syncthreads();

        float g_scale = 1.0f;
        bool use_g_scale = false;
        if (transpose != 0) {
            const int all_fin = block256_all_true(local_fin, smem_i);
            const float max_all = block256_allreduce_max_f(local_max, smem_f);
            if (all_fin != 0 && max_all > 1.0e30f) {
                // Exact FP64 backward path for extreme `> 1e30` inputs (preserves representable FLT_MAX adjoints!)
                // Pass 1: Vertical transpose scan A_H^T(rho_y) in exact FP64 reading raw X -> buf.dmap_s
                if (tid < W) {
                    const int w = tid;
                    if (rho_y <= 0.0f) {
                        for (int h = 0; h < H; ++h) {
                            buf.dmap_s[h][w] = static_cast<double>(X[base + static_cast<long long>(h * W + w)]);
                        }
                    } else {
                        double acc = 0.0;
                        for (int h = 0; h < H; ++h) {
                            const double xv = static_cast<double>(X[base + static_cast<long long>(h * W + w)]);
                            const double ui = __dmul_rn(xv, biexp_inv_z_d(h, H, ry_d, om_ry, log_ry));
                            const double rf_prev = __dmul_rn(ry_d, acc);
                            buf.dmap_s[h][w] = rf_prev;
                            acc = __dadd_rn(ui, rf_prev);
                        }
                        double b_acc = 0.0;
                        for (int h = H - 1; h >= 0; --h) {
                            const double xv = static_cast<double>(X[base + static_cast<long long>(h * W + w)]);
                            const double ui = __dmul_rn(xv, biexp_inv_z_d(h, H, ry_d, om_ry, log_ry));
                            b_acc = __dadd_rn(ui, __dmul_rn(ry_d, b_acc));
                            buf.dmap_s[h][w] = __dadd_rn(buf.dmap_s[h][w], b_acc);
                        }
                    }
                }
                __syncthreads();
                // Pass 2: Horizontal transpose scan A_W^T(rho_x) in-place in exact FP64 -> Y
                if (tid < H) {
                    const int h = tid;
                    if (rho_x <= 0.0f) {
                        for (int w = 0; w < W; ++w) {
                            Y[base + static_cast<long long>(h * W + w)] = static_cast<float>(buf.dmap_s[h][w]);
                        }
                    } else {
                        double f_acc = 0.0;
                        for (int w = 0; w < W; ++w) {
                            const double ui = __dmul_rn(buf.dmap_s[h][w], biexp_inv_z_d(w, W, rx_d, om_rx, log_rx));
                            f_acc = __dadd_rn(ui, __dmul_rn(rx_d, f_acc));
                            buf.dmap_s[h][w] = f_acc;
                        }
                        double b_acc = 0.0;
                        for (int w = W - 1; w >= 0; --w) {
                            const double f_cur = buf.dmap_s[h][w];
                            const double f_prev = (w > 0) ? buf.dmap_s[h][w - 1] : 0.0;
                            const double rf_prev = __dmul_rn(rx_d, f_prev);
                            const double u_w = __dsub_rn(f_cur, rf_prev);
                            b_acc = __dadd_rn(u_w, __dmul_rn(rx_d, b_acc));
                            Y[base + static_cast<long long>(h * W + w)] = static_cast<float>(__dadd_rn(rf_prev, b_acc));
                        }
                    }
                }
                __syncthreads();
                continue;
            }
            if (all_fin != 0 && max_all > 0.0f) {
                g_scale = max_all;
                use_g_scale = true;
                for (int idx = tid; idx < HW; idx += 256) {
                    const int h = idx / W;
                    const int w = idx - h * W;
                    map_s[h][w] = __fdiv_rn(map_s[h][w], g_scale);
                }
                __syncthreads();
            }
        }

        if (transpose == 0) {
            // Forward Pass 1: Horizontal scan along W (1 thread per row h < H)
            if (tid < H && rho_x > 0.0f) {
                const int h = tid;
                float rmax = 0.0f;
                bool rfin = true;
                for (int w = 0; w < W; ++w) {
                    const float xv = map_s[h][w];
                    if (!isfin_f(xv)) { rfin = false; break; }
                    rmax = fmaxf(rmax, fabsf(xv));
                }
                if (rfin && rmax == 0.0f) {
                    for (int w = 0; w < W; ++w) map_s[h][w] = 0.0f;
                } else {
                    const float sc = (rfin && rmax > 0.0f) ? rmax : 1.0f;
                    float acc = 0.0f;
                    for (int w = 0; w < W; ++w) {
                        const float xs = __fdiv_rn(map_s[h][w], sc);
                        acc = __fmaf_rn(rho_x, acc, xs);
                        tmp_s[h][w] = acc;
                    }
                    float b_acc = 0.0f;
                    for (int w = W - 1; w >= 0; --w) {
                        const float xs = __fdiv_rn(map_s[h][w], sc);
                        b_acc = __fmaf_rn(rho_x, b_acc, xs);
                        float nv = (tmp_s[h][w] + b_acc - xs) * invZ_x[w];
                        if (rfin) nv = fminf(1.0f, fmaxf(-1.0f, nv));
                        map_s[h][w] = nv * sc;
                    }
                }
            }
            __syncthreads();

            // Forward Pass 2: Vertical scan along H (1 thread per col w < W, bank-conflict-free stride 65!)
            if (tid < W && rho_y > 0.0f) {
                const int w = tid;
                float cmax = 0.0f;
                bool cfin = true;
                for (int h = 0; h < H; ++h) {
                    const float xv = map_s[h][w];
                    if (!isfin_f(xv)) { cfin = false; break; }
                    cmax = fmaxf(cmax, fabsf(xv));
                }
                if (cfin && cmax == 0.0f) {
                    for (int h = 0; h < H; ++h) map_s[h][w] = 0.0f;
                } else {
                    const float sc = (cfin && cmax > 0.0f) ? cmax : 1.0f;
                    float acc = 0.0f;
                    for (int h = 0; h < H; ++h) {
                        const float xs = __fdiv_rn(map_s[h][w], sc);
                        acc = __fmaf_rn(rho_y, acc, xs);
                        tmp_s[h][w] = acc;
                    }
                    float b_acc = 0.0f;
                    for (int h = H - 1; h >= 0; --h) {
                        const float xs = __fdiv_rn(map_s[h][w], sc);
                        b_acc = __fmaf_rn(rho_y, b_acc, xs);
                        float nv = (tmp_s[h][w] + b_acc - xs) * invZ_y[h];
                        if (cfin) nv = fminf(1.0f, fmaxf(-1.0f, nv));
                        map_s[h][w] = nv * sc;
                    }
                }
            }
            __syncthreads();
        } else {
            // Backward Pass 1: Vertical transpose scan A_H^T(rho_y) along H
            if (tid < W && rho_y > 0.0f) {
                const int w = tid;
                float cmax = 0.0f;
                bool cfin = true;
                for (int h = 0; h < H; ++h) {
                    const float xv = map_s[h][w];
                    if (!isfin_f(xv)) { cfin = false; break; }
                    cmax = fmaxf(cmax, fabsf(xv));
                }
                if (cfin && cmax == 0.0f) {
                    for (int h = 0; h < H; ++h) map_s[h][w] = 0.0f;
                } else {
                    const float sc = (cfin && cmax > 0.0f) ? cmax : 1.0f;
                    float acc = 0.0f;
                    for (int h = 0; h < H; ++h) {
                        const float ui = __fdiv_rn(map_s[h][w], sc) * invZ_y[h];
                        acc = __fmaf_rn(rho_y, acc, ui);
                        tmp_s[h][w] = acc;
                    }
                    float b_acc = 0.0f;
                    for (int h = H - 1; h >= 0; --h) {
                        const float ui = __fdiv_rn(map_s[h][w], sc) * invZ_y[h];
                        b_acc = __fmaf_rn(rho_y, b_acc, ui);
                        map_s[h][w] = (tmp_s[h][w] + b_acc - ui) * sc;
                    }
                }
            }
            __syncthreads();

            // Backward Pass 2: Horizontal transpose scan A_W^T(rho_x) along W
            if (tid < H && rho_x > 0.0f) {
                const int h = tid;
                float rmax = 0.0f;
                bool rfin = true;
                for (int w = 0; w < W; ++w) {
                    const float xv = map_s[h][w];
                    if (!isfin_f(xv)) { rfin = false; break; }
                    rmax = fmaxf(rmax, fabsf(xv));
                }
                if (rfin && rmax == 0.0f) {
                    for (int w = 0; w < W; ++w) map_s[h][w] = 0.0f;
                } else {
                    const float sc = (rfin && rmax > 0.0f) ? rmax : 1.0f;
                    float acc = 0.0f;
                    for (int w = 0; w < W; ++w) {
                        const float ui = __fdiv_rn(map_s[h][w], sc) * invZ_x[w];
                        acc = __fmaf_rn(rho_x, acc, ui);
                        tmp_s[h][w] = acc;
                    }
                    float b_acc = 0.0f;
                    for (int w = W - 1; w >= 0; --w) {
                        const float ui = __fdiv_rn(map_s[h][w], sc) * invZ_x[w];
                        b_acc = __fmaf_rn(rho_x, b_acc, ui);
                        map_s[h][w] = (tmp_s[h][w] + b_acc - ui) * sc;
                    }
                }
            }
            __syncthreads();
        }

        // Coalesced store map_s[h][w] -> Y
        for (int idx = tid; idx < HW; idx += 256) {
            const int h = idx / W;
            const int w = idx - h * W;
            float out_v = map_s[h][w];
            if (use_g_scale) out_v = __fmul_rn(out_v, g_scale);
            Y[base + static_cast<long long>(idx)] = out_v;
        }
        __syncthreads();
    }
}

// 3B. General-Size Coalesced 32x33 SMEM-Tile-Transposed Horizontal Row Scan (`W` arbitrary)
extern "C" __global__ void __launch_bounds__(256, 2)
chord_v67_biexp2d_row_tiled_kernel(
    const float* __restrict__ X,
    const float* __restrict__ RHOS,
    const float* __restrict__ IN_SCALES,
    const float* __restrict__ OUT_SCALES,
    float* __restrict__ Y,
    const double* __restrict__ X64,
    long long B, long long C, int H, int W, int transpose
) {
    __shared__ union {
        float f[32][33];
        double d[32][33];
    } tile_x_u;
    __shared__ union {
        float f[32][33];
        double d[32][33];
    } tile_y_u;
    __shared__ float invZ_s[1024];
    __shared__ float row_scale_s[32];
    __shared__ int row_fin_s[32];
    auto& tile_x = tile_x_u.f;
    auto& tile_y = tile_y_u.f;

    const int tid = threadIdx.x;
    const int tx = tid & 31;
    const int ty = tid >> 5;  // 0..7
    const long long ch = static_cast<long long>(blockIdx.x);
    const int h0 = static_cast<int>(blockIdx.y) * 32;
    const float rho = RHOS[ch];
    const double rho_d = static_cast<double>(rho);
    const double one_m_rho_d = 1.0 - rho_d;
    const double log_rho_d = (rho_d > 0.0 && rho_d < 1.0) ? log1p(-one_m_rho_d) : 0.0;
    const bool use_smem_z = (W <= 1024);
    const bool use_x64 = (X64 != nullptr);

    if (use_smem_z && rho > 0.0f) {
        for (int i = tid; i < W; i += 256) {
            invZ_s[i] = biexp_inv_z(i, W, rho_d, one_m_rho_d, log_rho_d);
        }
        __syncthreads();
    }

    const int n_wtiles = (W + 31) >> 5;
    for (long long b = static_cast<long long>(blockIdx.z); b < B; b += static_cast<long long>(gridDim.z)) {
        const long long bc = b * C + ch;
        const long long map_base = bc * static_cast<long long>(H) * static_cast<long long>(W);
        const float in_sc = (IN_SCALES != nullptr) ? IN_SCALES[bc] : 1.0f;
        const float out_sc = (OUT_SCALES != nullptr) ? OUT_SCALES[bc] : 1.0f;
        const double in_sc_d = (IN_SCALES != nullptr) ? static_cast<double>(in_sc) : 1.0;
        const double out_sc_d = (OUT_SCALES != nullptr) ? static_cast<double>(out_sc) : 1.0;

        if (rho <= 0.0f) {
            for (int wt = 0; wt < n_wtiles; ++wt) {
                const int w0 = wt << 5;
                for (int dr = ty; dr < 32; dr += 8) {
                    const int h = h0 + dr;
                    const int w = w0 + tx;
                    if (h < H && w < W) {
                        const long long off = map_base + static_cast<long long>(h) * static_cast<long long>(W) + static_cast<long long>(w);
                        if (use_x64) {
                            double vd = X64[off];
                            if (IN_SCALES != nullptr) vd = __ddiv_rn(vd, in_sc_d);
                            if (OUT_SCALES != nullptr) vd = __dmul_rn(vd, out_sc_d);
                            Y[off] = static_cast<float>(vd);
                        } else {
                            float v = X[off];
                            if (IN_SCALES != nullptr) v = __fdiv_rn(v, in_sc);
                            if (OUT_SCALES != nullptr) v = __fmul_rn(v, out_sc);
                            Y[off] = v;
                        }
                    }
                }
            }
            __syncthreads();
            continue;
        }

        const bool hi_prec = use_x64 || ((transpose != 0) && ((OUT_SCALES != nullptr && out_sc > 1.0e30f) || (IN_SCALES != nullptr && in_sc > 1.0e30f)));

        // Pass 0: Row max-abs prescale across 32 rows via coalesced 32x33 tiles (only for FP32 path)
        if (!hi_prec) {
            float rmax = 0.0f;
            int rfin = 1;
            for (int wt = 0; wt < n_wtiles; ++wt) {
                const int w0 = wt << 5;
                for (int dr = ty; dr < 32; dr += 8) {
                    const int h = h0 + dr;
                    const int w = w0 + tx;
                    float v = 0.0f;
                    if (h < H && w < W) {
                        v = X[map_base + static_cast<long long>(h) * static_cast<long long>(W) + static_cast<long long>(w)];
                        if (IN_SCALES != nullptr) v = __fdiv_rn(v, in_sc);
                    }
                    tile_x[dr][tx] = v;
                }
                __syncthreads();
                if (tid < 32 && (h0 + tid) < H) {
                    const int lim = (W - w0 < 32) ? (W - w0) : 32;
                    for (int dw = 0; dw < lim; ++dw) {
                        const float xv = tile_x[tid][dw];
                        if (!isfin_f(xv)) rfin = 0;
                        rmax = fmaxf(rmax, fabsf(xv));
                    }
                }
                __syncthreads();
            }
            if (tid < 32) {
                row_fin_s[tid] = rfin;
                row_scale_s[tid] = (rfin != 0 && rmax > 0.0f) ? rmax : ((rfin != 0) ? 0.0f : 1.0f);
            }
            __syncthreads();
        }

        // Pass 1: Forward recurrence left-to-right via 32x33 coalesced tiles
        // (Use exact FP64 recurrence with exact 64-bit inter-tile boundary checkpointing when hi_prec!)
        float f_acc = 0.0f;
        double f_acc_d = 0.0;
        for (int wt = 0; wt < n_wtiles; ++wt) {
            const int w0 = wt << 5;
            for (int dr = ty; dr < 32; dr += 8) {
                const int h = h0 + dr;
                const int w = w0 + tx;
                if (hi_prec) {
                    double vd = 0.0;
                    if (h < H && w < W) {
                        const long long off = map_base + static_cast<long long>(h) * static_cast<long long>(W) + static_cast<long long>(w);
                        vd = use_x64 ? X64[off] : static_cast<double>(X[off]);
                        if (IN_SCALES != nullptr) vd = __ddiv_rn(vd, in_sc_d);
                    }
                    tile_x_u.d[dr][tx] = vd;
                } else {
                    float v = 0.0f;
                    if (h < H && w < W) {
                        v = X[map_base + static_cast<long long>(h) * static_cast<long long>(W) + static_cast<long long>(w)];
                        if (IN_SCALES != nullptr) v = __fdiv_rn(v, in_sc);
                    }
                    tile_x[dr][tx] = v;
                }
            }
            __syncthreads();
            if (tid < 32 && (h0 + tid) < H) {
                const float sc = hi_prec ? 1.0f : row_scale_s[tid];
                const int lim = (W - w0 < 32) ? (W - w0) : 32;
                if (!hi_prec && sc == 0.0f) {
                    for (int dw = 0; dw < lim; ++dw) tile_y[tid][dw] = 0.0f;
                } else if (transpose == 0) {
                    for (int dw = 0; dw < lim; ++dw) {
                        const float xs = __fdiv_rn(tile_x[tid][dw], sc);
                        f_acc = __fmaf_rn(rho, f_acc, xs);
                        tile_y[tid][dw] = f_acc;
                    }
                } else if (hi_prec) {
                    for (int dw = 0; dw < lim; ++dw) {
                        const int wi = w0 + dw;
                        const double iz_d = biexp_inv_z_d(wi, W, rho_d, one_m_rho_d, log_rho_d);
                        const double ui_d = __dmul_rn(tile_x_u.d[tid][dw], iz_d);
                        f_acc_d = __dadd_rn(ui_d, __dmul_rn(rho_d, f_acc_d));
                    }
                    // Store exact 64-bit tile-end state into Y[h, w0 + 0..1] for non-final tiles (lim == 32 >= 2)
                    if (wt + 1 < n_wtiles) {
                        const long long row_off = map_base + static_cast<long long>(h0 + tid) * static_cast<long long>(W) + static_cast<long long>(w0);
                        Y[row_off + 0] = __int_as_float(__double2loint(f_acc_d));
                        Y[row_off + 1] = __int_as_float(__double2hiint(f_acc_d));
                    }
                } else {
                    for (int dw = 0; dw < lim; ++dw) {
                        const int wi = w0 + dw;
                        const float iz = use_smem_z ? invZ_s[wi] : biexp_inv_z(wi, W, rho_d, one_m_rho_d, log_rho_d);
                        const float ui = __fdiv_rn(tile_x[tid][dw], sc) * iz;
                        f_acc = __fmaf_rn(rho, f_acc, ui);
                        tile_y[tid][dw] = f_acc;
                    }
                }
            }
            __syncthreads();
            if (!hi_prec) {
                for (int dr = ty; dr < 32; dr += 8) {
                    const int h = h0 + dr;
                    const int w = w0 + tx;
                    if (h < H && w < W) {
                        Y[map_base + static_cast<long long>(h) * static_cast<long long>(W) + static_cast<long long>(w)] = tile_y[dr][tx];
                    }
                }
                __syncthreads();
            }
        }

        // Pass 2: Backward recurrence right-to-left via 32x33 coalesced tiles
        float b_acc = 0.0f;
        double b_acc_d = 0.0;
        for (int wt = n_wtiles - 1; wt >= 0; --wt) {
            const int w0 = wt << 5;
            for (int dr = ty; dr < 32; dr += 8) {
                const int h = h0 + dr;
                const int w = w0 + tx;
                if (hi_prec) {
                    double vd = 0.0;
                    if (h < H && w < W) {
                        const long long off = map_base + static_cast<long long>(h) * static_cast<long long>(W) + static_cast<long long>(w);
                        vd = use_x64 ? X64[off] : static_cast<double>(X[off]);
                        if (IN_SCALES != nullptr) vd = __ddiv_rn(vd, in_sc_d);
                    }
                    tile_x_u.d[dr][tx] = vd;
                } else {
                    float xv = 0.0f;
                    float yv = 0.0f;
                    if (h < H && w < W) {
                        const long long off = map_base + static_cast<long long>(h) * static_cast<long long>(W) + static_cast<long long>(w);
                        xv = X[off];
                        if (IN_SCALES != nullptr) xv = __fdiv_rn(xv, in_sc);
                        yv = Y[off];
                    }
                    tile_x[dr][tx] = xv;
                    tile_y[dr][tx] = yv;
                }
            }
            __syncthreads();
            if (tid < 32 && (h0 + tid) < H) {
                const float sc = hi_prec ? 1.0f : row_scale_s[tid];
                const int rf = hi_prec ? 1 : row_fin_s[tid];
                const int lim = (W - w0 < 32) ? (W - w0) : 32;
                if (!hi_prec && sc == 0.0f) {
                    for (int dw = lim - 1; dw >= 0; --dw) tile_y[tid][dw] = 0.0f;
                } else if (transpose == 0) {
                    for (int dw = lim - 1; dw >= 0; --dw) {
                        const int wi = w0 + dw;
                        const float iz = use_smem_z ? invZ_s[wi] : biexp_inv_z(wi, W, rho_d, one_m_rho_d, log_rho_d);
                        const float xs = __fdiv_rn(tile_x[tid][dw], sc);
                        b_acc = __fmaf_rn(rho, b_acc, xs);
                        float nv = (tile_y[tid][dw] + b_acc - xs) * iz;
                        if (rf != 0) nv = fminf(1.0f, fmaxf(-1.0f, nv));
                        float ov = nv * sc;
                        if (OUT_SCALES != nullptr) ov = __fmul_rn(ov, out_sc);
                        tile_y[tid][dw] = ov;
                    }
                } else if (hi_prec) {
                    // Exact 64-bit tile replay from checkpointed previous-tile boundary (0 FP32 intermediate loss!)
                    double f_cur_d = 0.0;
                    if (wt > 0) {
                        const long long prev_off = map_base + static_cast<long long>(h0 + tid) * static_cast<long long>(W) + static_cast<long long>((wt - 1) << 5);
                        f_cur_d = __hiloint2double(__float_as_int(Y[prev_off + 1]), __float_as_int(Y[prev_off + 0]));
                    }
                    for (int dw = 0; dw < lim; ++dw) {
                        const int wi = w0 + dw;
                        const double iz_d = biexp_inv_z_d(wi, W, rho_d, one_m_rho_d, log_rho_d);
                        const double rf_prev = __dmul_rn(rho_d, f_cur_d);
                        tile_y_u.d[tid][dw] = rf_prev;
                        const double ui_d = __dmul_rn(tile_x_u.d[tid][dw], iz_d);
                        f_cur_d = __dadd_rn(ui_d, rf_prev);
                    }
                    for (int dw = lim - 1; dw >= 0; --dw) {
                        const int wi = w0 + dw;
                        const double iz_d = biexp_inv_z_d(wi, W, rho_d, one_m_rho_d, log_rho_d);
                        const double ui_d = __dmul_rn(tile_x_u.d[tid][dw], iz_d);
                        b_acc_d = __dadd_rn(ui_d, __dmul_rn(rho_d, b_acc_d));
                        const double sum_d = __dadd_rn(tile_y_u.d[tid][dw], b_acc_d);
                        tile_y_u.d[tid][dw] = __dmul_rn(sum_d, out_sc_d);
                    }
                } else {
                    for (int dw = lim - 1; dw >= 0; --dw) {
                        const int wi = w0 + dw;
                        const float iz = use_smem_z ? invZ_s[wi] : biexp_inv_z(wi, W, rho_d, one_m_rho_d, log_rho_d);
                        const float ui = __fdiv_rn(tile_x[tid][dw], sc) * iz;
                        b_acc = __fmaf_rn(rho, b_acc, ui);
                        float ov = (tile_y[tid][dw] + b_acc - ui) * sc;
                        if (OUT_SCALES != nullptr) ov = __fmul_rn(ov, out_sc);
                        tile_y[tid][dw] = ov;
                    }
                }
            }
            __syncthreads();
            for (int dr = ty; dr < 32; dr += 8) {
                const int h = h0 + dr;
                const int w = w0 + tx;
                if (h < H && w < W) {
                    Y[map_base + static_cast<long long>(h) * static_cast<long long>(W) + static_cast<long long>(w)] = hi_prec ? static_cast<float>(tile_y_u.d[dr][tx]) : tile_y[dr][tx];
                }
            }
            __syncthreads();
        }
    }
}

// 3C. General-Size Coalesced Direct-Layout Vertical Column Scan (ZERO Global Transpose!)
//     256 threads scan 256 consecutive columns w0..w0+255 in lockstep: 100% coalesced HBM!
extern "C" __global__ void __launch_bounds__(256, 1)
chord_v67_biexp2d_col_tiled_kernel(
    const float* __restrict__ X,
    const float* __restrict__ RHOS,
    const float* __restrict__ IN_SCALES,
    const float* __restrict__ OUT_SCALES,
    float* __restrict__ Y,
    double* __restrict__ Y64,
    long long B, long long C, int H, int W, int transpose
) {
    __shared__ float invZ_s[1024];
    __shared__ double col_rf_s[16][256];

    const int tid = threadIdx.x;
    const long long ch = static_cast<long long>(blockIdx.x);
    const int w = static_cast<int>(blockIdx.y) * 256 + tid;
    const float rho = RHOS[ch];
    const double rho_d = static_cast<double>(rho);
    const double one_m_rho_d = 1.0 - rho_d;
    const double log_rho_d = (rho_d > 0.0 && rho_d < 1.0) ? log1p(-one_m_rho_d) : 0.0;
    const bool use_smem_z = (H <= 1024);
    const bool use_y64 = (Y64 != nullptr);

    if (use_smem_z && rho > 0.0f) {
        for (int i = tid; i < H; i += 256) {
            invZ_s[i] = biexp_inv_z(i, H, rho_d, one_m_rho_d, log_rho_d);
        }
        __syncthreads();
    }

    if (w >= W) return;

    const long long W64 = static_cast<long long>(W);
    for (long long b = static_cast<long long>(blockIdx.z); b < B; b += static_cast<long long>(gridDim.z)) {
        const long long bc = b * C + ch;
        const long long col_base = bc * static_cast<long long>(H) * W64 + static_cast<long long>(w);
        const float in_sc = (IN_SCALES != nullptr) ? IN_SCALES[bc] : 1.0f;
        const float out_sc = (OUT_SCALES != nullptr) ? OUT_SCALES[bc] : 1.0f;
        const double in_sc_d = (IN_SCALES != nullptr) ? static_cast<double>(in_sc) : 1.0;
        const double out_sc_d = (OUT_SCALES != nullptr) ? static_cast<double>(out_sc) : 1.0;

        if (rho <= 0.0f) {
            for (int h = 0; h < H; ++h) {
                const long long off = col_base + static_cast<long long>(h) * W64;
                if (use_y64) {
                    double vd = static_cast<double>(X[off]);
                    if (IN_SCALES != nullptr) vd = __ddiv_rn(vd, in_sc_d);
                    if (OUT_SCALES != nullptr) vd = __dmul_rn(vd, out_sc_d);
                    Y64[off] = vd;
                } else {
                    float v = X[off];
                    if (IN_SCALES != nullptr) v = __fdiv_rn(v, in_sc);
                    if (OUT_SCALES != nullptr) v = __fmul_rn(v, out_sc);
                    Y[off] = v;
                }
            }
            continue;
        }

        const bool hi_prec = use_y64 || ((transpose != 0) && ((IN_SCALES != nullptr && in_sc > 1.0e30f) || (OUT_SCALES != nullptr && out_sc > 1.0e30f)));
        if (hi_prec) {
            // Exact FP64 backward path for extreme `> 1e30` inputs (16-row chunks with exact 64-bit boundary checkpointing!)
            const int n_htiles = (H + 15) >> 4;
            double f_acc_d = 0.0;
            for (int ht = 0; ht < n_htiles; ++ht) {
                const int h0 = ht << 4;
                const int lim = (H - h0 < 16) ? (H - h0) : 16;
                for (int dh = 0; dh < lim; ++dh) {
                    const int h = h0 + dh;
                    const long long off = col_base + static_cast<long long>(h) * W64;
                    const double xv_d = __ddiv_rn(static_cast<double>(X[off]), in_sc_d);
                    const double iz_d = biexp_inv_z_d(h, H, rho_d, one_m_rho_d, log_rho_d);
                    f_acc_d = __dadd_rn(__dmul_rn(xv_d, iz_d), __dmul_rn(rho_d, f_acc_d));
                }
                if (ht + 1 < n_htiles) {
                    if (use_y64) {
                        Y64[col_base + static_cast<long long>(h0) * W64] = f_acc_d;
                    } else {
                        Y[col_base + static_cast<long long>(h0 + 0) * W64] = __int_as_float(__double2loint(f_acc_d));
                        Y[col_base + static_cast<long long>(h0 + 1) * W64] = __int_as_float(__double2hiint(f_acc_d));
                    }
                }
            }
            double b_acc_d = 0.0;
            for (int ht = n_htiles - 1; ht >= 0; --ht) {
                const int h0 = ht << 4;
                const int lim = (H - h0 < 16) ? (H - h0) : 16;
                double f_cur_d = 0.0;
                if (ht > 0) {
                    const int prev_h0 = (ht - 1) << 4;
                    if (use_y64) {
                        f_cur_d = Y64[col_base + static_cast<long long>(prev_h0) * W64];
                    } else {
                        f_cur_d = __hiloint2double(
                            __float_as_int(Y[col_base + static_cast<long long>(prev_h0 + 1) * W64]),
                            __float_as_int(Y[col_base + static_cast<long long>(prev_h0 + 0) * W64])
                        );
                    }
                }
                for (int dh = 0; dh < lim; ++dh) {
                    const int h = h0 + dh;
                    const long long off = col_base + static_cast<long long>(h) * W64;
                    const double xv_d = __ddiv_rn(static_cast<double>(X[off]), in_sc_d);
                    const double iz_d = biexp_inv_z_d(h, H, rho_d, one_m_rho_d, log_rho_d);
                    const double rf_prev = __dmul_rn(rho_d, f_cur_d);
                    col_rf_s[dh][tid] = rf_prev;
                    f_cur_d = __dadd_rn(__dmul_rn(xv_d, iz_d), rf_prev);
                }
                for (int dh = lim - 1; dh >= 0; --dh) {
                    const int h = h0 + dh;
                    const long long off = col_base + static_cast<long long>(h) * W64;
                    const double xv_d = __ddiv_rn(static_cast<double>(X[off]), in_sc_d);
                    const double iz_d = biexp_inv_z_d(h, H, rho_d, one_m_rho_d, log_rho_d);
                    b_acc_d = __dadd_rn(__dmul_rn(xv_d, iz_d), __dmul_rn(rho_d, b_acc_d));
                    const double sum_d = __dadd_rn(col_rf_s[dh][tid], b_acc_d);
                    const double out_d = __dmul_rn(sum_d, out_sc_d);
                    if (use_y64) Y64[off] = out_d;
                    else Y[off] = static_cast<float>(out_d);
                }
            }
            continue;
        }

        float max_a = 0.0f;
        bool col_fin = true;
        for (int h = 0; h < H; ++h) {
            float xv = X[col_base + static_cast<long long>(h) * W64];
            if (IN_SCALES != nullptr) xv = __fdiv_rn(xv, in_sc);
            if (!isfin_f(xv)) { col_fin = false; break; }
            max_a = fmaxf(max_a, fabsf(xv));
        }
        if (col_fin && max_a == 0.0f) {
            for (int h = 0; h < H; ++h) Y[col_base + static_cast<long long>(h) * W64] = 0.0f;
            continue;
        }
        const float sc = (col_fin && max_a > 0.0f) ? max_a : 1.0f;

        float acc = 0.0f;
        if (transpose == 0) {
            for (int h = 0; h < H; ++h) {
                const long long off = col_base + static_cast<long long>(h) * W64;
                float xv = X[off];
                if (IN_SCALES != nullptr) xv = __fdiv_rn(xv, in_sc);
                const float xs = __fdiv_rn(xv, sc);
                acc = __fmaf_rn(rho, acc, xs);
                Y[off] = acc;
            }
            float b_acc = 0.0f;
            for (int h = H - 1; h >= 0; --h) {
                const long long off = col_base + static_cast<long long>(h) * W64;
                float xv = X[off];
                if (IN_SCALES != nullptr) xv = __fdiv_rn(xv, in_sc);
                const float xs = __fdiv_rn(xv, sc);
                b_acc = __fmaf_rn(rho, b_acc, xs);
                const float iz = use_smem_z ? invZ_s[h] : biexp_inv_z(h, H, rho_d, one_m_rho_d, log_rho_d);
                float nv = (Y[off] + b_acc - xs) * iz;
                if (col_fin) nv = fminf(1.0f, fmaxf(-1.0f, nv));
                float ov = nv * sc;
                if (OUT_SCALES != nullptr) ov = __fmul_rn(ov, out_sc);
                Y[off] = ov;
            }
        } else {
            for (int h = 0; h < H; ++h) {
                const long long off = col_base + static_cast<long long>(h) * W64;
                float xv = X[off];
                if (IN_SCALES != nullptr) xv = __fdiv_rn(xv, in_sc);
                const float iz = use_smem_z ? invZ_s[h] : biexp_inv_z(h, H, rho_d, one_m_rho_d, log_rho_d);
                const float ui = __fdiv_rn(xv, sc) * iz;
                acc = __fmaf_rn(rho, acc, ui);
                Y[off] = acc;
            }
            float b_acc = 0.0f;
            for (int h = H - 1; h >= 0; --h) {
                const long long off = col_base + static_cast<long long>(h) * W64;
                float xv = X[off];
                if (IN_SCALES != nullptr) xv = __fdiv_rn(xv, in_sc);
                const float iz = use_smem_z ? invZ_s[h] : biexp_inv_z(h, H, rho_d, one_m_rho_d, log_rho_d);
                const float ui = __fdiv_rn(xv, sc) * iz;
                b_acc = __fmaf_rn(rho, b_acc, ui);
                float ov = (Y[off] + b_acc - ui) * sc;
                if (OUT_SCALES != nullptr) ov = __fmul_rn(ov, out_sc);
                Y[off] = ov;
            }
        }
    }
}

}  // namespace chord_v67_fast
"""


# ============================================================================
# SECTION 2: ATen / PyBind11 Host Wrappers (LP64-Safe, Strict TORCH_CHECKs)
# ============================================================================

_FAST_CUDA_BINDINGS_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>
#include <vector>

namespace {

inline void check_plain_cuda(const torch::Tensor& t, torch::ScalarType st, const torch::Device& dev, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(!t.is_conj() && !t.is_neg(), name, " must be plain (non-conj, non-neg)");
    TORCH_CHECK(t.scalar_type() == st, name, " dtype mismatch");
    TORCH_CHECK(t.device() == dev, name, " device mismatch");
}

inline void check_plain_cuda_fp(const torch::Tensor& t, const torch::Device& dev, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(!t.is_conj() && !t.is_neg(), name, " must be plain (non-conj, non-neg)");
    TORCH_CHECK(
        t.scalar_type() == torch::kFloat32 || t.scalar_type() == torch::kFloat16,
        name, " must be FP32 or FP16"
    );
    TORCH_CHECK(t.device() == dev, name, " device mismatch");
}

inline const long long* i64_cptr(const torch::Tensor& t) {
    return reinterpret_cast<const long long*>(t.data_ptr<int64_t>());
}

inline long long* i64_ptr(const torch::Tensor& t) {
    return reinterpret_cast<long long*>(t.data_ptr<int64_t>());
}

inline const unsigned long long* u64_cptr(const torch::Tensor& t) {
    return reinterpret_cast<const unsigned long long*>(t.data_ptr<int64_t>());
}

inline unsigned long long* u64_ptr(const torch::Tensor& t) {
    return reinterpret_cast<unsigned long long*>(t.data_ptr<int64_t>());
}

inline const int* i32_cptr(const torch::Tensor& t) {
    return reinterpret_cast<const int*>(t.data_ptr<int32_t>());
}

inline int* i32_ptr(const torch::Tensor& t) {
    return reinterpret_cast<int*>(t.data_ptr<int32_t>());
}

inline void check_no_overlap(const torch::Tensor& a, const torch::Tensor& b, const char* msg) {
    if (a.numel() == 0 || b.numel() == 0) return;
    if (a.device() != b.device()) return;
    const auto a0 = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto a1 = a0 + static_cast<uintptr_t>(a.numel()) * static_cast<uintptr_t>(a.element_size());
    const auto b0 = reinterpret_cast<uintptr_t>(b.data_ptr());
    const auto b1 = b0 + static_cast<uintptr_t>(b.numel()) * static_cast<uintptr_t>(b.element_size());
    TORCH_CHECK(a1 <= b0 || b1 <= a0, msg);
}

}  // namespace

void batched_atg_clos3_o6_cuda(
    torch::Tensor param_in_ptrs, torch::Tensor param_out_ptrs,
    torch::Tensor grad_ptrs, torch::Tensor mom_in_ptrs, torch::Tensor mom_out_ptrs,
    torch::Tensor cum_blocks, torch::Tensor ks,
    torch::Tensor is_p_fp16, torch::Tensor is_g_fp16, torch::Tensor apply_wd,
    torch::Tensor ns_steps, torch::Tensor is_quintic, torch::Tensor nesterov,
    torch::Tensor ns_cadences, torch::Tensor has_box,
    torch::Tensor wd_muls, torch::Tensor betas, torch::Tensor one_m_betas,
    torch::Tensor box_los, torch::Tensor box_his,
    torch::Tensor eps_arr, torch::Tensor step_scales,
    torch::Tensor frob_floors, torch::Tensor guard_gammas,
    torch::Tensor step_ptrs,
    torch::Tensor restart_cnt_pair,
    torch::Tensor bad_flag_pair,
    int64_t total_blocks,
    int64_t slot
) {
    const int64_t n_t = param_in_ptrs.numel();
    if (n_t == 0 || total_blocks <= 0) return;
    TORCH_CHECK(n_t <= static_cast<int64_t>(INT_MAX), "n_tensors exceeds int32");
    TORCH_CHECK(slot == 0 || slot == 1, "slot must be 0 or 1");
    const auto dev = param_in_ptrs.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(param_in_ptrs, torch::kInt64, dev, "param_in_ptrs");
    check_plain_cuda(param_out_ptrs, torch::kInt64, dev, "param_out_ptrs");
    check_plain_cuda(grad_ptrs, torch::kInt64, dev, "grad_ptrs");
    check_plain_cuda(mom_in_ptrs, torch::kInt64, dev, "mom_in_ptrs");
    check_plain_cuda(mom_out_ptrs, torch::kInt64, dev, "mom_out_ptrs");
    check_plain_cuda(cum_blocks, torch::kInt64, dev, "cum_blocks");
    TORCH_CHECK(cum_blocks.numel() == n_t + 1, "cum_blocks must have length n_tensors + 1");
    check_plain_cuda(ks, torch::kInt32, dev, "ks");
    check_plain_cuda(is_p_fp16, torch::kInt32, dev, "is_p_fp16");
    check_plain_cuda(is_g_fp16, torch::kInt32, dev, "is_g_fp16");
    check_plain_cuda(apply_wd, torch::kInt32, dev, "apply_wd");
    check_plain_cuda(ns_steps, torch::kInt32, dev, "ns_steps");
    check_plain_cuda(is_quintic, torch::kInt32, dev, "is_quintic");
    check_plain_cuda(nesterov, torch::kInt32, dev, "nesterov");
    check_plain_cuda(ns_cadences, torch::kInt32, dev, "ns_cadences");
    check_plain_cuda(has_box, torch::kInt32, dev, "has_box");
    check_plain_cuda(wd_muls, torch::kFloat32, dev, "wd_muls");
    check_plain_cuda(betas, torch::kFloat32, dev, "betas");
    check_plain_cuda(one_m_betas, torch::kFloat32, dev, "one_m_betas");
    check_plain_cuda(box_los, torch::kFloat32, dev, "box_los");
    check_plain_cuda(box_his, torch::kFloat32, dev, "box_his");
    check_plain_cuda(eps_arr, torch::kFloat64, dev, "eps_arr");
    check_plain_cuda(step_scales, torch::kFloat64, dev, "step_scales");
    check_plain_cuda(frob_floors, torch::kFloat64, dev, "frob_floors");
    check_plain_cuda(guard_gammas, torch::kFloat64, dev, "guard_gammas");
    check_plain_cuda(step_ptrs, torch::kInt64, dev, "step_ptrs");
    check_plain_cuda(restart_cnt_pair, torch::kInt64, dev, "restart_cnt_pair");
    check_plain_cuda(bad_flag_pair, torch::kInt32, dev, "bad_flag_pair");
    TORCH_CHECK(restart_cnt_pair.numel() >= 2 && bad_flag_pair.numel() >= 2, "ping-pong counter pairs must have >= 2 slots");
    check_no_overlap(step_ptrs, restart_cnt_pair, "step_ptrs overlaps restart_cnt_pair");
    check_no_overlap(step_ptrs, bad_flag_pair, "step_ptrs overlaps bad_flag_pair");
    check_no_overlap(restart_cnt_pair, bad_flag_pair, "restart_cnt_pair overlaps bad_flag_pair");
    TORCH_CHECK(
        param_out_ptrs.numel() == n_t && grad_ptrs.numel() == n_t && mom_in_ptrs.numel() == n_t &&
        mom_out_ptrs.numel() == n_t && step_ptrs.numel() == n_t && ks.numel() == n_t &&
        is_p_fp16.numel() == n_t && is_g_fp16.numel() == n_t && apply_wd.numel() == n_t &&
        ns_steps.numel() == n_t && is_quintic.numel() == n_t && nesterov.numel() == n_t &&
        ns_cadences.numel() == n_t && has_box.numel() == n_t && wd_muls.numel() == n_t &&
        betas.numel() == n_t && one_m_betas.numel() == n_t && box_los.numel() == n_t &&
        box_his.numel() == n_t && eps_arr.numel() == n_t && step_scales.numel() == n_t &&
        frob_floors.numel() == n_t && guard_gammas.numel() == n_t,
        "clos3 descriptor length mismatch"
    );

    const int64_t grid_raw = (total_blocks + 3) / 4;
    const unsigned int grid_x = static_cast<unsigned int>(grid_raw > 65535 ? 65535 : grid_raw);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    chord_v67_fast::chord_v67_batched_atg_clos3_o6_kernel<<<grid_x, 128, 0, stream>>>(
        i64_cptr(param_in_ptrs), i64_cptr(param_out_ptrs),
        i64_cptr(grad_ptrs), i64_cptr(mom_in_ptrs), i64_cptr(mom_out_ptrs),
        i64_cptr(cum_blocks), i32_cptr(ks),
        i32_cptr(is_p_fp16), i32_cptr(is_g_fp16), i32_cptr(apply_wd),
        i32_cptr(ns_steps), i32_cptr(is_quintic), i32_cptr(nesterov),
        i32_cptr(ns_cadences), i32_cptr(has_box),
        wd_muls.data_ptr<float>(), betas.data_ptr<float>(), one_m_betas.data_ptr<float>(),
        box_los.data_ptr<float>(), box_his.data_ptr<float>(),
        eps_arr.data_ptr<double>(), step_scales.data_ptr<double>(),
        frob_floors.data_ptr<double>(), guard_gammas.data_ptr<double>(),
        i64_cptr(step_ptrs), u64_ptr(restart_cnt_pair) + slot, i32_ptr(bad_flag_pair) + slot,
        static_cast<long long>(total_blocks), static_cast<int>(n_t)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void batched_atg_rowwise_o6_cuda(
    torch::Tensor param_in_ptrs, torch::Tensor param_out_ptrs,
    torch::Tensor grad_ptrs, torch::Tensor mom_in_ptrs, torch::Tensor mom_out_ptrs,
    torch::Tensor cum_rows, torch::Tensor ds,
    torch::Tensor is_p_fp16, torch::Tensor is_g_fp16, torch::Tensor apply_wd,
    torch::Tensor nesterov, torch::Tensor has_box,
    torch::Tensor wd_muls, torch::Tensor betas, torch::Tensor one_m_betas,
    torch::Tensor box_los, torch::Tensor box_his,
    torch::Tensor eps_arr, torch::Tensor r_stars,
    torch::Tensor frob_floors, torch::Tensor guard_gammas,
    torch::Tensor restart_cnt_pair,
    torch::Tensor bad_flag_pair,
    int64_t total_rows,
    int64_t slot
) {
    const int64_t n_t = param_in_ptrs.numel();
    if (n_t == 0 || total_rows <= 0) return;
    TORCH_CHECK(n_t <= static_cast<int64_t>(INT_MAX), "n_tensors exceeds int32");
    TORCH_CHECK(slot == 0 || slot == 1, "slot must be 0 or 1");
    const auto dev = param_in_ptrs.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(param_in_ptrs, torch::kInt64, dev, "param_in_ptrs");
    check_plain_cuda(param_out_ptrs, torch::kInt64, dev, "param_out_ptrs");
    check_plain_cuda(grad_ptrs, torch::kInt64, dev, "grad_ptrs");
    check_plain_cuda(mom_in_ptrs, torch::kInt64, dev, "mom_in_ptrs");
    check_plain_cuda(mom_out_ptrs, torch::kInt64, dev, "mom_out_ptrs");
    check_plain_cuda(cum_rows, torch::kInt64, dev, "cum_rows");
    TORCH_CHECK(cum_rows.numel() == n_t + 1, "cum_rows must have length n_tensors + 1");
    check_plain_cuda(ds, torch::kInt32, dev, "ds");
    check_plain_cuda(is_p_fp16, torch::kInt32, dev, "is_p_fp16");
    check_plain_cuda(is_g_fp16, torch::kInt32, dev, "is_g_fp16");
    check_plain_cuda(apply_wd, torch::kInt32, dev, "apply_wd");
    check_plain_cuda(nesterov, torch::kInt32, dev, "nesterov");
    check_plain_cuda(has_box, torch::kInt32, dev, "has_box");
    check_plain_cuda(wd_muls, torch::kFloat32, dev, "wd_muls");
    check_plain_cuda(betas, torch::kFloat32, dev, "betas");
    check_plain_cuda(one_m_betas, torch::kFloat32, dev, "one_m_betas");
    check_plain_cuda(box_los, torch::kFloat32, dev, "box_los");
    check_plain_cuda(box_his, torch::kFloat32, dev, "box_his");
    check_plain_cuda(eps_arr, torch::kFloat64, dev, "eps_arr");
    check_plain_cuda(r_stars, torch::kFloat64, dev, "r_stars");
    check_plain_cuda(frob_floors, torch::kFloat64, dev, "frob_floors");
    check_plain_cuda(guard_gammas, torch::kFloat64, dev, "guard_gammas");
    check_plain_cuda(restart_cnt_pair, torch::kInt64, dev, "restart_cnt_pair");
    check_plain_cuda(bad_flag_pair, torch::kInt32, dev, "bad_flag_pair");
    TORCH_CHECK(restart_cnt_pair.numel() >= 2 && bad_flag_pair.numel() >= 2, "ping-pong counter pairs must have >= 2 slots");
    check_no_overlap(restart_cnt_pair, bad_flag_pair, "restart_cnt_pair overlaps bad_flag_pair");
    TORCH_CHECK(
        param_out_ptrs.numel() == n_t && grad_ptrs.numel() == n_t && mom_in_ptrs.numel() == n_t &&
        mom_out_ptrs.numel() == n_t && ds.numel() == n_t && is_p_fp16.numel() == n_t &&
        is_g_fp16.numel() == n_t && apply_wd.numel() == n_t && nesterov.numel() == n_t &&
        has_box.numel() == n_t && wd_muls.numel() == n_t && betas.numel() == n_t &&
        one_m_betas.numel() == n_t && box_los.numel() == n_t && box_his.numel() == n_t &&
        eps_arr.numel() == n_t && r_stars.numel() == n_t && frob_floors.numel() == n_t &&
        guard_gammas.numel() == n_t,
        "rowwise descriptor length mismatch"
    );

    const int64_t grid_raw = (total_rows + 7) / 8;
    const unsigned int grid_x = static_cast<unsigned int>(grid_raw > 65535 ? 65535 : grid_raw);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    chord_v67_fast::chord_v67_batched_atg_rowwise_o6_kernel<<<grid_x, 256, 0, stream>>>(
        i64_cptr(param_in_ptrs), i64_cptr(param_out_ptrs),
        i64_cptr(grad_ptrs), i64_cptr(mom_in_ptrs), i64_cptr(mom_out_ptrs),
        i64_cptr(cum_rows), i32_cptr(ds),
        i32_cptr(is_p_fp16), i32_cptr(is_g_fp16), i32_cptr(apply_wd),
        i32_cptr(nesterov), i32_cptr(has_box),
        wd_muls.data_ptr<float>(), betas.data_ptr<float>(), one_m_betas.data_ptr<float>(),
        box_los.data_ptr<float>(), box_his.data_ptr<float>(),
        eps_arr.data_ptr<double>(), r_stars.data_ptr<double>(),
        frob_floors.data_ptr<double>(), guard_gammas.data_ptr<double>(),
        u64_ptr(restart_cnt_pair) + slot, i32_ptr(bad_flag_pair) + slot,
        static_cast<long long>(total_rows), static_cast<int>(n_t)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void batched_atg_softsign_box_o6_cuda(
    torch::Tensor param_in_ptrs, torch::Tensor param_out_ptrs,
    torch::Tensor grad_ptrs, torch::Tensor mom_in_ptrs, torch::Tensor mom_out_ptrs,
    torch::Tensor cum_elems,
    torch::Tensor is_p_fp16, torch::Tensor is_g_fp16, torch::Tensor apply_wd,
    torch::Tensor nesterov, torch::Tensor has_box,
    torch::Tensor wd_muls, torch::Tensor betas, torch::Tensor one_m_betas,
    torch::Tensor box_los, torch::Tensor box_his,
    torch::Tensor step_scales, torch::Tensor ss_floors, torch::Tensor guard_gammas,
    torch::Tensor restart_cnt_pair,
    torch::Tensor bad_flag_pair,
    int64_t total_elems,
    int64_t slot
) {
    const int64_t n_t = param_in_ptrs.numel();
    if (n_t == 0 || total_elems <= 0) return;
    TORCH_CHECK(n_t <= static_cast<int64_t>(INT_MAX), "n_tensors exceeds int32");
    TORCH_CHECK(slot == 0 || slot == 1, "slot must be 0 or 1");
    const auto dev = param_in_ptrs.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(param_in_ptrs, torch::kInt64, dev, "param_in_ptrs");
    check_plain_cuda(param_out_ptrs, torch::kInt64, dev, "param_out_ptrs");
    check_plain_cuda(grad_ptrs, torch::kInt64, dev, "grad_ptrs");
    check_plain_cuda(mom_in_ptrs, torch::kInt64, dev, "mom_in_ptrs");
    check_plain_cuda(mom_out_ptrs, torch::kInt64, dev, "mom_out_ptrs");
    check_plain_cuda(cum_elems, torch::kInt64, dev, "cum_elems");
    TORCH_CHECK(cum_elems.numel() == n_t + 1, "cum_elems must have length n_tensors + 1");
    check_plain_cuda(is_p_fp16, torch::kInt32, dev, "is_p_fp16");
    check_plain_cuda(is_g_fp16, torch::kInt32, dev, "is_g_fp16");
    check_plain_cuda(apply_wd, torch::kInt32, dev, "apply_wd");
    check_plain_cuda(nesterov, torch::kInt32, dev, "nesterov");
    check_plain_cuda(has_box, torch::kInt32, dev, "has_box");
    check_plain_cuda(wd_muls, torch::kFloat32, dev, "wd_muls");
    check_plain_cuda(betas, torch::kFloat32, dev, "betas");
    check_plain_cuda(one_m_betas, torch::kFloat32, dev, "one_m_betas");
    check_plain_cuda(box_los, torch::kFloat32, dev, "box_los");
    check_plain_cuda(box_his, torch::kFloat32, dev, "box_his");
    check_plain_cuda(step_scales, torch::kFloat64, dev, "step_scales");
    check_plain_cuda(ss_floors, torch::kFloat64, dev, "ss_floors");
    check_plain_cuda(guard_gammas, torch::kFloat64, dev, "guard_gammas");
    check_plain_cuda(restart_cnt_pair, torch::kInt64, dev, "restart_cnt_pair");
    check_plain_cuda(bad_flag_pair, torch::kInt32, dev, "bad_flag_pair");
    TORCH_CHECK(restart_cnt_pair.numel() >= 2 && bad_flag_pair.numel() >= 2, "ping-pong counter pairs must have >= 2 slots");
    check_no_overlap(restart_cnt_pair, bad_flag_pair, "restart_cnt_pair overlaps bad_flag_pair");
    TORCH_CHECK(
        param_out_ptrs.numel() == n_t && grad_ptrs.numel() == n_t && mom_in_ptrs.numel() == n_t &&
        mom_out_ptrs.numel() == n_t && is_p_fp16.numel() == n_t && is_g_fp16.numel() == n_t &&
        apply_wd.numel() == n_t && nesterov.numel() == n_t && has_box.numel() == n_t &&
        wd_muls.numel() == n_t && betas.numel() == n_t && one_m_betas.numel() == n_t &&
        box_los.numel() == n_t && box_his.numel() == n_t && step_scales.numel() == n_t &&
        ss_floors.numel() == n_t && guard_gammas.numel() == n_t,
        "softsign descriptor length mismatch"
    );

    const int64_t grid_raw = (total_elems + 255) / 256;
    const unsigned int grid_x = static_cast<unsigned int>(grid_raw > 65535 ? 65535 : grid_raw);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    chord_v67_fast::chord_v67_batched_atg_softsign_box_o6_kernel<<<grid_x, 256, 0, stream>>>(
        i64_cptr(param_in_ptrs), i64_cptr(param_out_ptrs),
        i64_cptr(grad_ptrs), i64_cptr(mom_in_ptrs), i64_cptr(mom_out_ptrs),
        i64_cptr(cum_elems),
        i32_cptr(is_p_fp16), i32_cptr(is_g_fp16), i32_cptr(apply_wd),
        i32_cptr(nesterov), i32_cptr(has_box),
        wd_muls.data_ptr<float>(), betas.data_ptr<float>(), one_m_betas.data_ptr<float>(),
        box_los.data_ptr<float>(), box_his.data_ptr<float>(),
        step_scales.data_ptr<double>(), ss_floors.data_ptr<double>(), guard_gammas.data_ptr<double>(),
        u64_ptr(restart_cnt_pair) + slot, i32_ptr(bad_flag_pair) + slot,
        static_cast<long long>(total_elems), static_cast<int>(n_t)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void batched_atg_blockpolar_o6_cuda(
    torch::Tensor param_in_ptrs, torch::Tensor param_out_ptrs,
    torch::Tensor grad_ptrs, torch::Tensor mom_in_ptrs, torch::Tensor mom_out_ptrs,
    torch::Tensor u_scratch_ptrs, torch::Tensor tile_nu_ptrs,
    torch::Tensor tile_op_ptrs, torch::Tensor tile_diag_ptrs,
    torch::Tensor ms, torch::Tensor ns, torch::Tensor block_sizes,
    torch::Tensor is_p_fp16, torch::Tensor is_g_fp16, torch::Tensor apply_wd,
    torch::Tensor ns_steps, torch::Tensor is_quintic, torch::Tensor nesterov,
    torch::Tensor ns_cadences, torch::Tensor has_box,
    torch::Tensor wd_muls, torch::Tensor betas, torch::Tensor one_m_betas,
    torch::Tensor box_los, torch::Tensor box_his,
    torch::Tensor eps_arr, torch::Tensor step_scales,
    torch::Tensor frob_floors, torch::Tensor guard_gammas,
    torch::Tensor step_ptrs,
    torch::Tensor restart_cnt_pair,
    torch::Tensor bad_flag_pair,
    int64_t slot
) {
    const int64_t n_t = param_in_ptrs.numel();
    if (n_t == 0) return;
    TORCH_CHECK(n_t <= static_cast<int64_t>(INT_MAX), "n_tensors exceeds int32");
    TORCH_CHECK(slot == 0 || slot == 1, "slot must be 0 or 1");
    const auto dev = param_in_ptrs.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(param_in_ptrs, torch::kInt64, dev, "param_in_ptrs");
    check_plain_cuda(param_out_ptrs, torch::kInt64, dev, "param_out_ptrs");
    check_plain_cuda(grad_ptrs, torch::kInt64, dev, "grad_ptrs");
    check_plain_cuda(mom_in_ptrs, torch::kInt64, dev, "mom_in_ptrs");
    check_plain_cuda(mom_out_ptrs, torch::kInt64, dev, "mom_out_ptrs");
    check_plain_cuda(u_scratch_ptrs, torch::kInt64, dev, "u_scratch_ptrs");
    check_plain_cuda(tile_nu_ptrs, torch::kInt64, dev, "tile_nu_ptrs");
    check_plain_cuda(tile_op_ptrs, torch::kInt64, dev, "tile_op_ptrs");
    check_plain_cuda(tile_diag_ptrs, torch::kInt64, dev, "tile_diag_ptrs");
    check_plain_cuda(ms, torch::kInt32, dev, "ms");
    check_plain_cuda(ns, torch::kInt32, dev, "ns");
    check_plain_cuda(block_sizes, torch::kInt32, dev, "block_sizes");
    check_plain_cuda(is_p_fp16, torch::kInt32, dev, "is_p_fp16");
    check_plain_cuda(is_g_fp16, torch::kInt32, dev, "is_g_fp16");
    check_plain_cuda(apply_wd, torch::kInt32, dev, "apply_wd");
    check_plain_cuda(ns_steps, torch::kInt32, dev, "ns_steps");
    check_plain_cuda(is_quintic, torch::kInt32, dev, "is_quintic");
    check_plain_cuda(nesterov, torch::kInt32, dev, "nesterov");
    check_plain_cuda(ns_cadences, torch::kInt32, dev, "ns_cadences");
    check_plain_cuda(has_box, torch::kInt32, dev, "has_box");
    check_plain_cuda(wd_muls, torch::kFloat32, dev, "wd_muls");
    check_plain_cuda(betas, torch::kFloat32, dev, "betas");
    check_plain_cuda(one_m_betas, torch::kFloat32, dev, "one_m_betas");
    check_plain_cuda(box_los, torch::kFloat32, dev, "box_los");
    check_plain_cuda(box_his, torch::kFloat32, dev, "box_his");
    check_plain_cuda(eps_arr, torch::kFloat64, dev, "eps_arr");
    check_plain_cuda(step_scales, torch::kFloat64, dev, "step_scales");
    check_plain_cuda(frob_floors, torch::kFloat64, dev, "frob_floors");
    check_plain_cuda(guard_gammas, torch::kFloat64, dev, "guard_gammas");
    check_plain_cuda(step_ptrs, torch::kInt64, dev, "step_ptrs");
    check_plain_cuda(restart_cnt_pair, torch::kInt64, dev, "restart_cnt_pair");
    check_plain_cuda(bad_flag_pair, torch::kInt32, dev, "bad_flag_pair");
    TORCH_CHECK(restart_cnt_pair.numel() >= 2 && bad_flag_pair.numel() >= 2, "ping-pong counter pairs must have >= 2 slots");
    check_no_overlap(step_ptrs, restart_cnt_pair, "step_ptrs overlaps restart_cnt_pair");
    check_no_overlap(step_ptrs, bad_flag_pair, "step_ptrs overlaps bad_flag_pair");
    check_no_overlap(restart_cnt_pair, bad_flag_pair, "restart_cnt_pair overlaps bad_flag_pair");
    TORCH_CHECK(
        param_out_ptrs.numel() == n_t && grad_ptrs.numel() == n_t && mom_in_ptrs.numel() == n_t &&
        mom_out_ptrs.numel() == n_t && u_scratch_ptrs.numel() == n_t && tile_nu_ptrs.numel() == n_t &&
        tile_op_ptrs.numel() == n_t && tile_diag_ptrs.numel() == n_t && step_ptrs.numel() == n_t &&
        ms.numel() == n_t && ns.numel() == n_t && block_sizes.numel() == n_t &&
        is_p_fp16.numel() == n_t && is_g_fp16.numel() == n_t && apply_wd.numel() == n_t &&
        ns_steps.numel() == n_t && is_quintic.numel() == n_t && nesterov.numel() == n_t &&
        ns_cadences.numel() == n_t && has_box.numel() == n_t && wd_muls.numel() == n_t &&
        betas.numel() == n_t && one_m_betas.numel() == n_t && box_los.numel() == n_t &&
        box_his.numel() == n_t && eps_arr.numel() == n_t && step_scales.numel() == n_t &&
        frob_floors.numel() == n_t && guard_gammas.numel() == n_t,
        "blockpolar descriptor length mismatch"
    );

    const unsigned int grid_x = static_cast<unsigned int>(n_t > 65535 ? 65535 : n_t);
    const dim3 tiles_grid(grid_x, 16u, 1u);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    chord_v67_fast::chord_v67_batched_atg_blockpolar_tiles_kernel<<<tiles_grid, 256, 0, stream>>>(
        i64_cptr(grad_ptrs), i64_cptr(mom_in_ptrs),
        i64_cptr(u_scratch_ptrs), i64_cptr(tile_nu_ptrs),
        i64_cptr(tile_op_ptrs), i64_cptr(tile_diag_ptrs),
        i32_cptr(ms), i32_cptr(ns), i32_cptr(block_sizes),
        i32_cptr(is_g_fp16), i32_cptr(ns_steps), i32_cptr(is_quintic),
        i32_cptr(nesterov), i32_cptr(ns_cadences),
        betas.data_ptr<float>(), one_m_betas.data_ptr<float>(),
        i64_cptr(step_ptrs), static_cast<int>(n_t)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    chord_v67_fast::chord_v67_batched_atg_blockpolar_o6_kernel<<<grid_x, 256, 0, stream>>>(
        i64_cptr(param_in_ptrs), i64_cptr(param_out_ptrs),
        i64_cptr(grad_ptrs), i64_cptr(mom_in_ptrs), i64_cptr(mom_out_ptrs),
        i64_cptr(u_scratch_ptrs), i64_cptr(tile_nu_ptrs),
        i64_cptr(tile_op_ptrs), i64_cptr(tile_diag_ptrs),
        i32_cptr(ms), i32_cptr(ns), i32_cptr(block_sizes),
        i32_cptr(is_p_fp16), i32_cptr(is_g_fp16), i32_cptr(apply_wd),
        i32_cptr(ns_steps), i32_cptr(nesterov),
        i32_cptr(ns_cadences), i32_cptr(has_box),
        wd_muls.data_ptr<float>(), betas.data_ptr<float>(), one_m_betas.data_ptr<float>(),
        box_los.data_ptr<float>(), box_his.data_ptr<float>(),
        eps_arr.data_ptr<double>(), step_scales.data_ptr<double>(),
        frob_floors.data_ptr<double>(), guard_gammas.data_ptr<double>(),
        i64_cptr(step_ptrs), u64_ptr(restart_cnt_pair) + slot, i32_ptr(bad_flag_pair) + slot,
        static_cast<int>(n_t)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void batched_atg_commit_cuda(
    torch::Tensor dst_ptrs, torch::Tensor src_ptrs,
    torch::Tensor cum_elems, torch::Tensor is_fp16_arr,
    torch::Tensor active_step_ptrs,
    torch::Tensor bad_flag_pair, torch::Tensor tmp_rst_pair,
    torch::Tensor live_rst_dev, torch::Tensor nf_skips_dev,
    torch::Tensor global_step_dev,
    int64_t total_elems,
    int64_t slot,
    std::vector<torch::Tensor> dst_tensors
) {
    const int64_t n_p = dst_ptrs.numel();
    const int64_t n_act = active_step_ptrs.numel();
    TORCH_CHECK(n_p <= static_cast<int64_t>(INT_MAX) && n_act <= static_cast<int64_t>(INT_MAX), "pair/param count exceeds int32");
    TORCH_CHECK(slot == 0 || slot == 1, "slot must be 0 or 1");
    const auto dev = bad_flag_pair.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(dst_ptrs, torch::kInt64, dev, "dst_ptrs");
    check_plain_cuda(src_ptrs, torch::kInt64, dev, "src_ptrs");
    check_plain_cuda(cum_elems, torch::kInt64, dev, "cum_elems");
    check_plain_cuda(is_fp16_arr, torch::kInt32, dev, "is_fp16_arr");
    check_plain_cuda(active_step_ptrs, torch::kInt64, dev, "active_step_ptrs");
    check_plain_cuda(bad_flag_pair, torch::kInt32, dev, "bad_flag_pair");
    check_plain_cuda(tmp_rst_pair, torch::kInt64, dev, "tmp_rst_pair");
    check_plain_cuda(live_rst_dev, torch::kInt64, dev, "live_rst_dev");
    check_plain_cuda(nf_skips_dev, torch::kInt64, dev, "nf_skips_dev");
    check_plain_cuda(global_step_dev, torch::kInt64, dev, "global_step_dev");
    TORCH_CHECK(src_ptrs.numel() == n_p && is_fp16_arr.numel() == n_p && cum_elems.numel() == n_p + 1, "commit descriptor length mismatch");
    TORCH_CHECK(static_cast<int64_t>(dst_tensors.size()) == n_p, "dst_tensors length must match dst_ptrs");
    TORCH_CHECK(bad_flag_pair.numel() >= 2 && tmp_rst_pair.numel() >= 2 && live_rst_dev.numel() >= 1 && nf_skips_dev.numel() >= 1 && global_step_dev.numel() >= 1, "counter tensors too small");
    check_no_overlap(bad_flag_pair, tmp_rst_pair, "bad_flag_pair overlaps tmp_rst_pair");
    check_no_overlap(bad_flag_pair, live_rst_dev, "bad_flag_pair overlaps live_rst_dev");
    check_no_overlap(bad_flag_pair, nf_skips_dev, "bad_flag_pair overlaps nf_skips_dev");
    check_no_overlap(bad_flag_pair, global_step_dev, "bad_flag_pair overlaps global_step_dev");
    check_no_overlap(tmp_rst_pair, live_rst_dev, "tmp_rst_pair overlaps live_rst_dev");
    check_no_overlap(tmp_rst_pair, nf_skips_dev, "tmp_rst_pair overlaps nf_skips_dev");
    check_no_overlap(tmp_rst_pair, global_step_dev, "tmp_rst_pair overlaps global_step_dev");
    check_no_overlap(live_rst_dev, nf_skips_dev, "live_rst_dev overlaps nf_skips_dev");
    check_no_overlap(live_rst_dev, global_step_dev, "live_rst_dev overlaps global_step_dev");
    check_no_overlap(nf_skips_dev, global_step_dev, "nf_skips_dev overlaps global_step_dev");
    TORCH_CHECK(
        !bad_flag_pair.is_inference() && !tmp_rst_pair.is_inference()
            && !live_rst_dev.is_inference() && !nf_skips_dev.is_inference()
            && !global_step_dev.is_inference(),
        "commit counter tensors cannot be inference-mode tensors"
    );
    int64_t dst_numel_sum = 0;
    for (int64_t i = 0; i < n_p; ++i) {
        const auto& dt = dst_tensors[i];
        check_plain_cuda_fp(dt, dev, "dst_tensors[i]");
        TORCH_CHECK(!dt.is_inference(), "dst_tensors[", i, "] cannot be an inference-mode tensor");
        check_no_overlap(dt, dst_ptrs, "dst_tensor overlaps dst_ptrs");
        check_no_overlap(dt, src_ptrs, "dst_tensor overlaps src_ptrs");
        check_no_overlap(dt, cum_elems, "dst_tensor overlaps cum_elems");
        check_no_overlap(dt, is_fp16_arr, "dst_tensor overlaps is_fp16_arr");
        check_no_overlap(dt, active_step_ptrs, "dst_tensor overlaps active_step_ptrs");
        check_no_overlap(dt, bad_flag_pair, "dst_tensor overlaps bad_flag_pair");
        check_no_overlap(dt, tmp_rst_pair, "dst_tensor overlaps tmp_rst_pair");
        check_no_overlap(dt, live_rst_dev, "dst_tensor overlaps live_rst_dev");
        check_no_overlap(dt, nf_skips_dev, "dst_tensor overlaps nf_skips_dev");
        check_no_overlap(dt, global_step_dev, "dst_tensor overlaps global_step_dev");
        dst_numel_sum += dt.numel();
    }
    TORCH_CHECK(dst_numel_sum == total_elems, "dst_tensors total numel mismatch vs total_elems");

    const int64_t grid_raw = (total_elems > 0) ? ((total_elems + 255) / 256) : 1;
    const unsigned int grid_x = static_cast<unsigned int>(grid_raw > 65535 ? 65535 : grid_raw);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    chord_v67_fast::chord_v67_batched_atg_commit_kernel<<<grid_x, 256, 0, stream>>>(
        i64_cptr(dst_ptrs), i64_cptr(src_ptrs), i64_cptr(cum_elems), i32_cptr(is_fp16_arr),
        i64_cptr(active_step_ptrs),
        i32_ptr(bad_flag_pair), u64_ptr(tmp_rst_pair), u64_ptr(live_rst_dev),
        u64_ptr(nf_skips_dev), i64_ptr(global_step_dev),
        static_cast<long long>(total_elems), static_cast<int>(n_p),
        static_cast<int>(n_act), static_cast<int>(slot)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // Bump PyTorch TensorImpl version counters (pure host increment, 0 GPU syncs) so weight caches
    // such as mk4's `_version`-keyed packed weights invalidate on EVERY batched optimizer commit!
    for (auto& dt : dst_tensors) {
        dt.unsafeGetTensorImpl()->bump_version();
    }
    bad_flag_pair.unsafeGetTensorImpl()->bump_version();
    tmp_rst_pair.unsafeGetTensorImpl()->bump_version();
    live_rst_dev.unsafeGetTensorImpl()->bump_version();
    nf_skips_dev.unsafeGetTensorImpl()->bump_version();
    global_step_dev.unsafeGetTensorImpl()->bump_version();
}

torch::Tensor fused_clos3_fwd_cuda(
    torch::Tensor x, torch::Tensor b1, torch::Tensor b2, torch::Tensor b3,
    c10::optional<torch::Tensor> bias_opt,
    int64_t in_features, int64_t out_features
) {
    const auto dev = x.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda_fp(x, dev, "x");
    check_plain_cuda_fp(b1, dev, "b1");
    check_plain_cuda_fp(b2, dev, "b2");
    check_plain_cuda_fp(b3, dev, "b3");
    TORCH_CHECK(b1.scalar_type() == b2.scalar_type() && b1.scalar_type() == b3.scalar_type(), "b1/b2/b3 dtype mismatch");
    TORCH_CHECK(b1.dim() == 4 && b2.dim() == 4 && b3.dim() == 4, "b1/b2/b3 must be 4D");
    const int64_t m = b1.size(0);
    const int64_t b = b1.size(1);
    const int64_t a = b1.size(2);
    const int64_t d = a * b;
    TORCH_CHECK(a > 0 && b > 0 && m > 0, "invalid Clos3 dimensions");
    TORCH_CHECK(b1.size(3) == a && b2.size(0) == m && b2.size(1) == a && b2.size(2) == b && b2.size(3) == b, "b1/b2 shape mismatch");
    TORCH_CHECK(b3.size(0) == m && b3.size(1) == b && b3.size(2) == a && b3.size(3) == a, "b3 shape mismatch");
    TORCH_CHECK(in_features > 0 && out_features > 0, "in_features and out_features must be positive");
    TORCH_CHECK(x.dim() >= 2 && x.size(-1) == in_features, "x last dim must equal in_features");
    TORCH_CHECK(in_features % d == 0 && out_features % d == 0, "in/out features must be multiples of a*b");
    const int64_t in_copies = in_features / d;
    const int64_t out_copies = out_features / d;
    TORCH_CHECK(
        (in_copies == 1 && out_copies == m) || (in_copies == m && out_copies == 1),
        "Clos3 aspect ratio mismatch"
    );
    const void* bias_ptr = nullptr;
    int has_bias = 0;
    if (bias_opt.has_value() && bias_opt.value().defined()) {
        const auto& bias = bias_opt.value();
        check_plain_cuda(bias, b1.scalar_type(), dev, "bias");
        TORCH_CHECK(bias.dim() == 1 && bias.size(0) == out_features, "bias shape mismatch");
        bias_ptr = bias.data_ptr();
        has_bias = 1;
    }

    auto out_shape = x.sizes().vec();
    out_shape.back() = out_features;
    auto y = torch::empty(out_shape, x.options());
    const int64_t T = x.numel() / in_features;
    if (T == 0) return y;

    const int64_t leg1_n = b * a * a;
    const int64_t leg2_n = a * b * b;
    const int64_t max_leg = (leg1_n > leg2_n) ? leg1_n : leg2_n;
    const bool is_contract = (in_copies > out_copies);
    const int64_t n_act_bufs = is_contract ? 3 : 2;
    const int64_t avail_bytes = 48000 - max_leg * 4;
    TORCH_CHECK(avail_bytes >= n_act_bufs * d * 4, "Clos3 leg exceeds SM 7.5 48 KB SMEM limit");
    int t_tile = static_cast<int>(avail_bytes / (n_act_bufs * d * 4));
    if (t_tile > 32) t_tile = 32;
    if (t_tile < 1) t_tile = 1;
    const size_t smem_bytes = static_cast<size_t>((n_act_bufs * t_tile * d + max_leg) * 4);
    TORCH_CHECK(smem_bytes <= 48000, "SMEM exceeded 48 KB");

    const int64_t grid_x_raw = (T + t_tile - 1) / t_tile;
    TORCH_CHECK(grid_x_raw <= static_cast<int64_t>(INT_MAX), "T tile grid exceeds int32");
    TORCH_CHECK(out_copies <= 65535, "out_copies exceeds gridDim.y");
    dim3 grid(static_cast<unsigned int>(grid_x_raw), static_cast<unsigned int>(out_copies));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    chord_v67_fast::chord_v67_fused_clos3_fwd_kernel<<<grid, 256, smem_bytes, stream>>>(
        x.data_ptr(), b1.data_ptr(), b2.data_ptr(), b3.data_ptr(), bias_ptr, y.data_ptr(),
        static_cast<long long>(T), static_cast<int>(a), static_cast<int>(b), static_cast<int>(m),
        static_cast<int>(in_copies), static_cast<int>(out_copies), t_tile,
        x.scalar_type() == torch::kFloat16 ? 1 : 0,
        b1.scalar_type() == torch::kFloat16 ? 1 : 0,
        has_bias
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

std::vector<torch::Tensor> fused_clos3_bwd_cuda(
    torch::Tensor x, torch::Tensor dy,
    torch::Tensor b1, torch::Tensor b2, torch::Tensor b3,
    int64_t in_features, int64_t out_features,
    bool need_dx, bool need_db1, bool need_db2, bool need_db3, bool need_dbias
) {
    const auto dev = x.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda_fp(x, dev, "x");
    check_plain_cuda(dy, x.scalar_type(), dev, "dy");
    check_plain_cuda_fp(b1, dev, "b1");
    check_plain_cuda_fp(b2, dev, "b2");
    check_plain_cuda_fp(b3, dev, "b3");
    TORCH_CHECK(b1.scalar_type() == b2.scalar_type() && b1.scalar_type() == b3.scalar_type(), "b1/b2/b3 dtype mismatch");
    TORCH_CHECK(b1.dim() == 4 && b2.dim() == 4 && b3.dim() == 4, "b1/b2/b3 must be 4D");
    const int64_t m = b1.size(0);
    const int64_t b = b1.size(1);
    const int64_t a = b1.size(2);
    const int64_t d = a * b;
    TORCH_CHECK(a > 0 && b > 0 && m > 0, "invalid Clos3 dimensions");
    TORCH_CHECK(b1.size(3) == a && b2.size(0) == m && b2.size(1) == a && b2.size(2) == b && b2.size(3) == b, "b1/b2 shape mismatch");
    TORCH_CHECK(b3.size(0) == m && b3.size(1) == b && b3.size(2) == a && b3.size(3) == a, "b3 shape mismatch");
    TORCH_CHECK(in_features > 0 && out_features > 0, "in_features and out_features must be positive");
    TORCH_CHECK(x.dim() >= 2 && dy.dim() == x.dim() && x.size(-1) == in_features && dy.size(-1) == out_features, "x/dy shape mismatch");
    for (int64_t di = 0; di < x.dim() - 1; ++di) {
        TORCH_CHECK(x.size(di) == dy.size(di), "x/dy leading dimension mismatch");
    }
    TORCH_CHECK(in_features % d == 0 && out_features % d == 0, "in/out features must be multiples of a*b");
    const int64_t T = x.numel() / in_features;
    TORCH_CHECK(dy.numel() == T * out_features, "dy token count mismatch");
    const int64_t in_copies = in_features / d;
    const int64_t out_copies = out_features / d;
    TORCH_CHECK(
        (in_copies == 1 && out_copies == m) || (in_copies == m && out_copies == 1),
        "Clos3 aspect ratio mismatch"
    );

    auto f32_opt = x.options().dtype(torch::kFloat32);
    auto dx_f32 = need_dx ? torch::zeros(x.sizes(), f32_opt) : torch::empty({0}, f32_opt);
    auto db1_f32 = need_db1 ? torch::zeros(b1.sizes(), f32_opt) : torch::empty({0}, f32_opt);
    auto db2_f32 = need_db2 ? torch::zeros(b2.sizes(), f32_opt) : torch::empty({0}, f32_opt);
    auto db3_f32 = need_db3 ? torch::zeros(b3.sizes(), f32_opt) : torch::empty({0}, f32_opt);
    auto dbias_f32 = need_dbias ? torch::zeros({out_features}, f32_opt) : torch::empty({0}, f32_opt);

    if (T > 0) {
        const int64_t leg1_n = b * a * a;
        const int64_t leg2_n = a * b * b;
        const int64_t max_leg = (leg1_n > leg2_n) ? leg1_n : leg2_n;
        const int64_t avail_bytes = 48000 - max_leg * 4;
        TORCH_CHECK(avail_bytes >= 4 * d * 4, "Clos3 backward exceeds SM 7.5 48 KB SMEM limit");
        int t_tile = static_cast<int>(avail_bytes / (4 * d * 4));
        if (t_tile > 16) t_tile = 16;
        if (t_tile < 1) t_tile = 1;
        const size_t smem_bytes = static_cast<size_t>((4 * t_tile * d + max_leg) * 4);
        TORCH_CHECK(smem_bytes <= 48000, "SMEM exceeded 48 KB");

        const int64_t grid_x_raw = (T + t_tile - 1) / t_tile;
        TORCH_CHECK(grid_x_raw <= static_cast<int64_t>(INT_MAX) && m <= 65535, "grid exceeds SM 7.5 limits");
        dim3 grid(static_cast<unsigned int>(grid_x_raw), static_cast<unsigned int>(m));
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
        chord_v67_fast::chord_v67_fused_clos3_bwd_kernel<<<grid, 256, smem_bytes, stream>>>(
            x.data_ptr(), dy.data_ptr(), b1.data_ptr(), b2.data_ptr(), b3.data_ptr(),
            need_dx ? dx_f32.data_ptr<float>() : nullptr,
            need_db1 ? db1_f32.data_ptr<float>() : nullptr,
            need_db2 ? db2_f32.data_ptr<float>() : nullptr,
            need_db3 ? db3_f32.data_ptr<float>() : nullptr,
            need_dbias ? dbias_f32.data_ptr<float>() : nullptr,
            static_cast<long long>(T), static_cast<int>(a), static_cast<int>(b), static_cast<int>(m),
            static_cast<int>(in_copies), static_cast<int>(out_copies), t_tile,
            x.scalar_type() == torch::kFloat16 ? 1 : 0,
            b1.scalar_type() == torch::kFloat16 ? 1 : 0,
            need_dx ? 1 : 0, need_db1 ? 1 : 0, need_db2 ? 1 : 0, need_db3 ? 1 : 0, need_dbias ? 1 : 0
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {
        need_dx ? dx_f32.to(x.scalar_type()) : dx_f32,
        need_db1 ? db1_f32.to(b1.scalar_type()) : db1_f32,
        need_db2 ? db2_f32.to(b2.scalar_type()) : db2_f32,
        need_db3 ? db3_f32.to(b3.scalar_type()) : db3_f32,
        need_dbias ? dbias_f32.to(b1.scalar_type()) : dbias_f32,
    };
}

torch::Tensor biexp2d_coalesced_cuda(
    torch::Tensor x, torch::Tensor rhos_y, torch::Tensor rhos_x,
    bool transpose
) {
    const auto dev = x.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(x, torch::kFloat32, dev, "x");
    check_plain_cuda(rhos_y, torch::kFloat32, dev, "rhos_y");
    check_plain_cuda(rhos_x, torch::kFloat32, dev, "rhos_x");
    TORCH_CHECK(x.dim() == 4, "x must be [B, C, H, W]");
    const int64_t B = x.size(0);
    const int64_t C = x.size(1);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);
    TORCH_CHECK(rhos_y.numel() == C && rhos_x.numel() == C, "rhos numel must equal C");
    TORCH_CHECK(C <= static_cast<int64_t>(INT_MAX) && H <= static_cast<int64_t>(INT_MAX) && W <= static_cast<int64_t>(INT_MAX), "dims exceed int32");

    auto y = torch::empty_like(x);
    if (B == 0 || C == 0 || H == 0 || W == 0) return y;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();

    // Fast 1-launch SMEM-fused path for all H <= 64, W <= 64 (P = 64..4096)
    if (H <= 64 && W <= 64) {
        const unsigned int grid_y = static_cast<unsigned int>(B > 65535 ? 65535 : B);
        dim3 grid(static_cast<unsigned int>(C), grid_y);
        chord_v67_fast::chord_v67_biexp2d_fused_smem_kernel<<<grid, 256, 0, stream>>>(
            x.data_ptr<float>(), rhos_y.data_ptr<float>(), rhos_x.data_ptr<float>(),
            y.data_ptr<float>(), static_cast<long long>(B), static_cast<long long>(C),
            static_cast<int>(H), static_cast<int>(W), transpose ? 1 : 0
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return y;
    }

    // General-size zero-transpose coalesced 2-kernel path (H > 64 or W > 64)
    const unsigned int grid_z = static_cast<unsigned int>(B > 65535 ? 65535 : B);
    const int64_t row_tiles = (H + 31) / 32;
    const int64_t col_tiles = (W + 255) / 256;
    TORCH_CHECK(row_tiles <= 65535 && col_tiles <= 65535, "spatial tile count exceeds gridDim.y");
    dim3 grid_row(static_cast<unsigned int>(C), static_cast<unsigned int>(row_tiles), grid_z);
    dim3 grid_col(static_cast<unsigned int>(C), static_cast<unsigned int>(col_tiles), grid_z);

    if (!transpose) {
        auto tmp = torch::empty_like(x);
        chord_v67_fast::chord_v67_biexp2d_row_tiled_kernel<<<grid_row, 256, 0, stream>>>(
            x.data_ptr<float>(), rhos_x.data_ptr<float>(), nullptr, nullptr, tmp.data_ptr<float>(), nullptr,
            static_cast<long long>(B), static_cast<long long>(C), static_cast<int>(H), static_cast<int>(W), 0
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        chord_v67_fast::chord_v67_biexp2d_col_tiled_kernel<<<grid_col, 256, 0, stream>>>(
            tmp.data_ptr<float>(), rhos_y.data_ptr<float>(), nullptr, nullptr, y.data_ptr<float>(), nullptr,
            static_cast<long long>(B), static_cast<long long>(C), static_cast<int>(H), static_cast<int>(W), 0
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        // Exact power-of-2 backward prescale (2^floor(log2(g_scale)) preserves mantissa 0-ULP!)
        auto map_fin = torch::isfinite(x).all(-1).all(-1);
        auto g_scale = x.abs().amax(std::vector<int64_t>{-2, -1});
        auto use_sc = map_fin.logical_and(g_scale > 0.0f);
        auto p2_exp = torch::floor(torch::log2(g_scale.to(torch::kFloat64).clamp_min(1.0e-38))).clamp(-126.0, 127.0);
        auto p2_sc = torch::exp2(p2_exp).to(torch::kFloat32);
        auto eff_sc = torch::where(use_sc, p2_sc, torch::ones_like(g_scale)).contiguous();
        const float* sc_ptr = eff_sc.data_ptr<float>();
        const bool any_extreme = map_fin.logical_and(g_scale > 1.0e30f).any().item<bool>();

        if (any_extreme) {
            // Exact FP64 vertical->horizontal intermediate for > 1e30 maps (0 FP32 rounding overflow!)
            auto tmp64 = torch::empty({B, C, H, W}, x.options().dtype(torch::kFloat64));
            chord_v67_fast::chord_v67_biexp2d_col_tiled_kernel<<<grid_col, 256, 0, stream>>>(
                x.data_ptr<float>(), rhos_y.data_ptr<float>(), sc_ptr, nullptr, nullptr, tmp64.data_ptr<double>(),
                static_cast<long long>(B), static_cast<long long>(C), static_cast<int>(H), static_cast<int>(W), 1
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            chord_v67_fast::chord_v67_biexp2d_row_tiled_kernel<<<grid_row, 256, 0, stream>>>(
                nullptr, rhos_x.data_ptr<float>(), nullptr, sc_ptr, y.data_ptr<float>(), tmp64.data_ptr<double>(),
                static_cast<long long>(B), static_cast<long long>(C), static_cast<int>(H), static_cast<int>(W), 1
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            auto tmp = torch::empty_like(x);
            chord_v67_fast::chord_v67_biexp2d_col_tiled_kernel<<<grid_col, 256, 0, stream>>>(
                x.data_ptr<float>(), rhos_y.data_ptr<float>(), sc_ptr, nullptr, tmp.data_ptr<float>(), nullptr,
                static_cast<long long>(B), static_cast<long long>(C), static_cast<int>(H), static_cast<int>(W), 1
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            chord_v67_fast::chord_v67_biexp2d_row_tiled_kernel<<<grid_row, 256, 0, stream>>>(
                tmp.data_ptr<float>(), rhos_x.data_ptr<float>(), nullptr, sc_ptr, y.data_ptr<float>(), nullptr,
                static_cast<long long>(B), static_cast<long long>(C), static_cast<int>(H), static_cast<int>(W), 1
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("batched_atg_clos3_o6_cuda", &batched_atg_clos3_o6_cuda, "Batched SM 7.5 Clos-3 O6 step");
    m.def("batched_atg_rowwise_o6_cuda", &batched_atg_rowwise_o6_cuda, "Batched SM 7.5 Rowwise/Filter-DW O6 step");
    m.def("batched_atg_softsign_box_o6_cuda", &batched_atg_softsign_box_o6_cuda, "Batched SM 7.5 Soft-Sign + Box O6 step");
    m.def("batched_atg_blockpolar_o6_cuda", &batched_atg_blockpolar_o6_cuda, "Batched SM 7.5 Blockwise Nuclear-l2 Polar O6 step");
    m.def("batched_atg_commit_cuda", &batched_atg_commit_cuda, "Single-launch Batched SM 7.5 Atomic Commit + Cadence Counter");
    m.def("fused_clos3_fwd_cuda", &fused_clos3_fwd_cuda, "Fused 1-pass SM 7.5 Clos3Linear forward");
    m.def("fused_clos3_bwd_cuda", &fused_clos3_bwd_cuda, "Fused 1-pass SM 7.5 Clos3Linear recompute backward");
    m.def("biexp2d_coalesced_cuda", &biexp2d_coalesced_cuda, "Coalesced SMEM-tiled SM 7.5 BiExpScan2D forward/backward");
}
"""

EXPECTED_KERNEL_NAMES: tuple[str, ...] = (
    "chord_v67_batched_atg_clos3_o6_kernel",
    "chord_v67_batched_atg_rowwise_o6_kernel",
    "chord_v67_batched_atg_softsign_box_o6_kernel",
    "chord_v67_batched_atg_blockpolar_tiles_kernel",
    "chord_v67_batched_atg_blockpolar_o6_kernel",
    "chord_v67_batched_atg_commit_kernel",
    "chord_v67_fused_clos3_fwd_kernel",
    "chord_v67_fused_clos3_bwd_kernel",
    "chord_v67_biexp2d_fused_smem_kernel",
    "chord_v67_biexp2d_row_tiled_kernel",
    "chord_v67_biexp2d_col_tiled_kernel",
)

_FAST_EXT = None
_FAST_EXT_TRIED = False
_FAST_EXT_ERROR: str | None = None


def get_fast_cuda_ext(*, strict: bool = False):
    """Lazy-compile the SM 7.5 fast CUDA kernel extension when running on CUDA."""
    global _FAST_EXT, _FAST_EXT_TRIED, _FAST_EXT_ERROR
    if _FAST_EXT is not None:
        return _FAST_EXT
    if _FAST_EXT_TRIED and not strict:
        return None
    if not torch.cuda.is_available():
        _FAST_EXT_TRIED = True
        _FAST_EXT_ERROR = "CUDA not available"
        if strict:
            raise RuntimeError(_FAST_EXT_ERROR)
        return None
    _FAST_EXT_TRIED = True
    try:
        from torch.utils.cpp_extension import load_inline

        full_src = _FAST_CUDA_KERNELS_SRC + "\n" + _FAST_CUDA_BINDINGS_SRC
        sig = hashlib.sha256(full_src.encode("utf-8")).hexdigest()[:12]
        _FAST_EXT = load_inline(
            name=f"chord_v67_fast_kernels_{sig}",
            cpp_sources=[],
            cuda_sources=[full_src],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
        _FAST_EXT_ERROR = None
        return _FAST_EXT
    except Exception as exc:
        _FAST_EXT_ERROR = f"{type(exc).__name__}: {exc}"
        if strict:
            raise
        return None


# ============================================================================
# SECTION 3: Offline SM 7.5 NVRTC + nvJitLink (ptxas SASS) + g++ Verifier
# ============================================================================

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


def verify_sm75_fast_kernels_offline(*, check_gpp: bool = True) -> dict[str, Any]:
    """Compile all 11 CUDA kernels to SM 7.5 PTX (NVRTC) + CUBIN SASS (nvJitLink/ptxas)
    and syntax-check ATen/PyBind11 host bindings via g++ — entirely offline on CPU!
    """
    nvrtc_path = _find_nvidia_lib("libnvrtc.so*", exclude_substr="builtins")
    if nvrtc_path is None:
        raise RuntimeError("libnvrtc.so not found in Python environment")
    nvrtc = ctypes.CDLL(nvrtc_path)

    src_bytes = _FAST_CUDA_KERNELS_SRC.encode("utf-8")
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, b"cuda_v67_fast_kernels.cu", 0, None, None)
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

    # Verify every expected entry kernel exists and PTX has zero `.local` stack declarations
    missing_ptx = [k for k in EXPECTED_KERNEL_NAMES if f".entry {k}" not in ptx_text]
    if missing_ptx:
        raise RuntimeError(f"Missing expected .entry kernels in PTX: {missing_ptx}")
    local_decls = re.findall(r"^\s*\.local\b.*$", ptx_text, flags=re.MULTILINE)
    if local_decls:
        raise RuntimeError(f"PTX contains .local stack declarations (register spill risk): {local_decls[:5]}")

    # Link & assemble real SM 7.5 CUBIN SASS via libnvJitLink (NVIDIA ptxas engine!)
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
        # NVJITLINK_INPUT_PTX = 2
        rc_add = jl.nvJitLinkAddData(handle, 2, ptx_raw, len(ptx_raw), b"cuda_v67_fast_kernels.ptx")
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

    # Parse exact per-kernel ptxas register, stack, spill, and SMEM stats (CUDA 12.x, 13.0, & 13.2 compatible!)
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

    missing_sass = [k for k in EXPECTED_KERNEL_NAMES if k not in kernel_stats]
    if missing_sass:
        raise RuntimeError(f"Missing kernels in SM 7.5 ptxas output: {missing_sass}")

    for k, st in kernel_stats.items():
        if st["regs"] <= 0:
            raise RuntimeError(f"Failed to parse SM 7.5 register count for {k}: {st}")
        if st["stack_bytes"] != 0 or st["spill_stores"] != 0 or st["spill_loads"] != 0:
            raise RuntimeError(f"SM 7.5 register spill detected in {k}: {st}")
        if st["smem_bytes"] > 48000:
            raise RuntimeError(f"SM 7.5 static SMEM > 48000 B in {k}: {st}")

    # Syntax-check ATen/PyBind11 host bindings via g++ -fsyntax-only
    gpp_ok = False
    if check_gpp:
        import sysconfig
        from torch.utils.cpp_extension import include_paths

        py_inc = sysconfig.get_path("include")
        cu_incs = [p for b in sys.path for p in glob.glob(os.path.join(b, "nvidia", "*", "include"))]
        # Extract exact `__global__` parameter lists so g++ strictly type-checks EVERY host->device call & launch config!
        decl_lines = [
            "namespace chord_v67_fast {",
            "template <typename... LArgs> inline void _chk_launch(LArgs&&...) {}",
        ]
        for m_sig in re.finditer(
            r'extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w+)\s*(\([^)]*\))\s*\{',
            _FAST_CUDA_KERNELS_SRC,
            flags=re.DOTALL,
        ):
            k_name, k_params = m_sig.group(1), m_sig.group(2).replace("__restrict__", "")
            decl_lines.append(f"inline void {k_name}{k_params} {{}}")
        decl_lines.append("}")
        stub_bindings = re.sub(
            r"(chord_v67_fast::\w+)<<<([^>]+)>>>\s*\(",
            r"chord_v67_fast::_chk_launch(\2); \1(",
            _FAST_CUDA_BINDINGS_SRC,
        )
        host_cpp = "\n".join(decl_lines) + "\n" + stub_bindings + "\n"
        with tempfile.TemporaryDirectory() as td:
            # Minimal `crt/` macro shim when wheel ships `nvidia/cu*/include` without `cuda_nvcc` `crt/`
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
            cpp_path = os.path.join(td, "bindings_check.cpp")
            with open(cpp_path, "w", encoding="utf-8") as fh:
                fh.write(host_cpp)
            cmd = [
                "g++", "-fsyntax-only", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                "-Wno-unused-parameter",
                "-DTORCH_EXTENSION_NAME=chord_v67_fast_check",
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
        "total_spill_stores": sum(st["spill_stores"] for st in kernel_stats.values()),
        "total_spill_loads": sum(st["spill_loads"] for st in kernel_stats.values()),
        "kernels": kernel_stats,
    }


# ============================================================================
# SECTION 4: Python Wrappers, Persistent Descriptor Cache & Autograd Functions
# ============================================================================

_ATG_GROUP_DEFAULTS: dict[str, Any] = {
    "lr": 1e-3,
    "beta": 0.9,
    "beta2": 0.95,
    "eps": 1e-12,
    "weight_decay": 0.01,
    "ns_steps": 7,
    "ns_order": "cubic",
    "nesterov": True,
    "polar_lr_scale": 1.0,
    "rect_lr_scale": 4.0,
    "emb_lr_scale": 2.0,
    "head_logit_scale": 256.0,
    "dw_lr_scale": 4.0,
    "scalar_lr_scale": 1.0,
    "scalar_softsign_floor": 1e-4,
    "rms_floor": 0.0,
    "guard_gamma": 0.0,
    "kind": "rect_matrix",
    "lr_mult": 1.0,
    "monarch_factors": 1,
    "use_mup": True,
    "box_bounds": None,
    "rect_block_size": None,
    "ns_cadence": 1,
    "block_polar_method": "svd",
}

_VALID_BLOCK_POLAR_METHODS = ("svd", "ns")


def _canon_dev(dev: torch.device | str) -> torch.device:
    """Canonicalize device keys (`cuda` -> `cuda:<current_device>`)."""
    d = torch.device(dev)
    if d.type == "cuda" and d.index is None:
        idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
        return torch.device("cuda", idx)
    return d


def _get_autocast_state(device_type: str) -> tuple[bool, torch.dtype]:
    """Query active PyTorch autocast state for `device_type` cleanly across PyTorch 2.x."""
    try:
        enabled = bool(torch.is_autocast_enabled(device_type))
        dt = torch.get_autocast_dtype(device_type)
        return enabled, dt
    except TypeError:
        if device_type == "cpu":
            return bool(torch.is_autocast_cpu_enabled()), torch.get_autocast_cpu_dtype()
        return bool(torch.is_autocast_enabled()), torch.get_autocast_gpu_dtype()


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int] | None:
    if t.numel() == 0:
        return None
    elem_sz = int(t.element_size())
    base = int(t.data_ptr())
    min_off = 0
    max_off = 0
    for sz, st in zip(t.shape, t.stride()):
        if sz > 1:
            delta = (int(sz) - 1) * int(st)
            if delta < 0:
                min_off += delta
            else:
                max_off += delta
    return (base + min_off * elem_sz, base + (max_off + 1) * elem_sz)


def _validate_no_writable_overlap(
    writable_tensors: list[tuple[torch.Tensor, str]],
    readonly_tensors: list[tuple[torch.Tensor, str]],
) -> None:
    spans_by_dev: dict[torch.device, list[tuple[int, int, bool, str]]] = {}
    for t, lbl in writable_tensors:
        sp = _tensor_byte_span(t)
        if sp is not None:
            spans_by_dev.setdefault(_canon_dev(t.device), []).append((sp[0], sp[1], True, lbl))
    for t, lbl in readonly_tensors:
        sp = _tensor_byte_span(t)
        if sp is not None:
            spans_by_dev.setdefault(_canon_dev(t.device), []).append((sp[0], sp[1], False, lbl))
    for _dev, spans in spans_by_dev.items():
        spans.sort(key=lambda x: (x[0], x[1]))
        max_hi_all = -1
        max_lbl_all = ""
        max_hi_w = -1
        max_lbl_w = ""
        for lo, hi, is_w, lbl in spans:
            if is_w and lo < max_hi_all:
                raise ValueError(f"Writable storage overlap between {max_lbl_all} and {lbl}")
            if (not is_w) and lo < max_hi_w:
                raise ValueError(f"Writable/readonly storage overlap between {max_lbl_w} and {lbl}")
            if hi > max_hi_all:
                max_hi_all = hi
                max_lbl_all = lbl
            if is_w and hi > max_hi_w:
                max_hi_w = hi
                max_lbl_w = lbl


def _inward_bounds_tuple(box_bounds: tuple[float, float] | None, dtype: torch.dtype) -> tuple[int, float, float]:
    if box_bounds is None:
        return (0, 0.0, 0.0)
    lo_in, hi_in = vis67.inward_box_bounds(float(box_bounds[0]), float(box_bounds[1]), dtype)
    return (1, float(lo_in), float(hi_in))


def _normalize_atg_group(group: dict[str, Any], g_idx: int) -> dict[str, Any]:
    """Normalize & strictly validate an ATG param group against `ChordATGOptim` defaults."""
    if not isinstance(group, dict):
        raise ValueError(f"group[{g_idx}] must be a dict, got {type(group).__name__}")
    norm = dict(_ATG_GROUP_DEFAULTS)
    norm.update(group)
    if "base_wd" not in group:
        norm["base_wd"] = norm["weight_decay"]
    bp_method = norm.get("block_polar_method", "svd")
    if (not isinstance(bp_method, str)) or bp_method not in _VALID_BLOCK_POLAR_METHODS:
        raise ValueError(
            f"group[{g_idx}]: block_polar_method must be one of {_VALID_BLOCK_POLAR_METHODS}, got {bp_method!r}"
        )
    for num_k in (
        "lr", "weight_decay", "beta", "beta2", "eps", "rms_floor", "guard_gamma",
        "polar_lr_scale", "rect_lr_scale", "emb_lr_scale", "head_logit_scale",
        "dw_lr_scale", "scalar_lr_scale", "scalar_softsign_floor",
    ):
        v = norm.get(num_k)
        if isinstance(v, bool) or (not isinstance(v, (int, float))):
            raise ValueError(f"group[{g_idx}]: {num_k} must be a real number, got {v!r}")
    opt67.ChordATGOptim._validate_group_config(norm, f"BatchedATGStepDispatcher.step[group={g_idx}]")
    return norm


def blockpolar_ns_cpu_ref(
    mat: torch.Tensor,
    block_size: int,
    steps: int = 7,
    order: str = "cubic",
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU FP32/FP64 reference matching `rect_blockwise_nuclear_l2_polar(..., method="ns")`
    and `chord_v67_batched_atg_blockpolar_o6_kernel` (`B in {16, 32, 64}`).

    Delegates to full-matrix `rect_newton_schulz` whenever `(M, N)` is not strictly
    divisible into `>= 2` tiles of size `B x B` (matching `optim_chord_v67.py:488-496`),
    and runs exact per-tile NS + outward FP64 spectral cap `<= 1.0` + nuclear weighting
    `nu_{p,q} = max(0, tr(U_{p,q}^T E_{p,q})) / ||nu||_2` + global outward blockwise
    `l_2`-of-spectral cap `<= 1.0` on divisible multi-tile matrices.
    """
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(mat.shape)}")
    if isinstance(block_size, bool) or (not isinstance(block_size, int)):
        raise ValueError(f"block_size must be int, got {block_size!r}")
    b_sz = int(block_size)
    if b_sz not in (16, 32, 64):
        raise ValueError(f"block_size must be in (16, 32, 64), got {b_sz}")
    m, n = int(mat.size(0)), int(mat.size(1))
    if (m % b_sz != 0) or (n % b_sz != 0) or (m <= b_sz and n <= b_sz):
        u_full, frob_full = opt67.rect_newton_schulz(
            mat.detach().float(), steps=steps, order=order, eps=eps, exact_tiebreak=True
        )
        return u_full, frob_full

    x = mat.detach().float()
    flat = x.reshape(1, m * n)
    frob_f32, _, safe_scale_d, _, _, _, active = opt67._safe_frob_norm_full(flat, eps=eps, exact_tiebreak=True)
    if not bool(active[0].item()):
        return torch.zeros_like(x), frob_f32[0]

    p_cnt = m // b_sz
    q_cnt = n // b_sz
    pq_tot = p_cnt * q_cnt
    safe_s = float(safe_scale_d[0].item())

    u_tiles: list[torch.Tensor] = []
    nu_vals: list[float] = []
    op_vals: list[float] = []
    shapes: list[tuple[int, int]] = []

    for tp in range(p_cnt):
        r0 = tp * b_sz
        for tq in range(q_cnt):
            c0 = tq * b_sz
            tile = x[r0 : r0 + b_sz, c0 : c0 + b_sz]
            shapes.append((r0, c0))
            if float(tile.abs().max().item()) <= 0.0:
                u_tiles.append(torch.zeros_like(tile))
                nu_vals.append(0.0)
                op_vals.append(0.0)
                continue
            u_t, _ = opt67.rect_newton_schulz(tile.unsqueeze(0), steps=steps, order=order, eps=0.0, exact_tiebreak=True)
            u_t = u_t[0]
            op_t_ub, _ = opt67._matrix_opnorm_upper_bound_f64(
                u_t.unsqueeze(0), torch.ones((1,), device=u_t.device, dtype=torch.bool)
            )
            nu = max(0.0, float(((tile.double() / safe_s) * u_t.double()).sum().item()))
            u_tiles.append(u_t)
            nu_vals.append(nu)
            op_vals.append(float(op_t_ub[0].item()))

    nu_l2 = math.sqrt(sum(v * v for v in nu_vals))
    if nu_l2 <= 0.0 or not math.isfinite(nu_l2):
        return torch.zeros_like(x), frob_f32[0]

    u64 = 2.0 ** -53
    op_scaled_list: list[float] = []
    f32_margin = 1.0 + (2.0 ** -23) * math.sqrt(float(b_sz))
    sub_margin = 1.401298464324817e-45 * float(b_sz)
    for ti in range(pq_tot):
        alpha = nu_vals[ti] / nu_l2
        op_t = op_vals[ti]
        if alpha > 0.0 and op_t > 0.0:
            op_s = alpha * op_t * f32_margin + sub_margin
            op_scaled_list.append(op_s)
        else:
            op_scaled_list.append(0.0)

    nz_cnt = sum(1 for v in op_scaled_list if v > 0.0)
    tot_ub = (
        max(op_scaled_list)
        if nz_cnt <= 1
        else math.sqrt(sum(v * v for v in op_scaled_list)) * (1.0 + float(pq_tot + 8) * u64)
    )
    inv_denom = (1.0 / (tot_ub * (1.0 + 4.0e-7))) if tot_ub > 1.0 else 1.0

    u_out = torch.zeros_like(x)
    for ti, (r0, c0) in enumerate(shapes):
        alpha_eff = (nu_vals[ti] / nu_l2) * inv_denom
        u_out[r0 : r0 + b_sz, c0 : c0 + b_sz] = (u_tiles[ti].double() * alpha_eff).float()
    return u_out, frob_f32[0]


class _DispatcherParamState(dict):
    """Per-parameter state dict that lazily flushes device-resident step counters on `"step"` reads.

    Behaves as a plain Python `dict` for `torch.save` / `pickle` / `copy.deepcopy`,
    while keeping hot steady-state CUDA steps at strictly `0` host synchronizations.
    """

    def __init__(self, owner: BatchedATGStepDispatcher, param: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "_owner_ref", weakref.ref(owner))
        object.__setattr__(self, "_param_ref", weakref.ref(param))

    def _flush_if_needed(self) -> None:
        owner = object.__getattribute__(self, "_owner_ref")()
        param = object.__getattribute__(self, "_param_ref")()
        if owner is not None and param is not None:
            owner._flush_single_param_step(param, self)

    def __getitem__(self, key):
        if key == "step":
            self._flush_if_needed()
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key == "step":
            self._flush_if_needed()
        return super().get(key, default)

    def __setitem__(self, key, value) -> None:
        super().__setitem__(key, value)
        if key == "step":
            owner = object.__getattribute__(self, "_owner_ref")()
            param = object.__getattribute__(self, "_param_ref")()
            if owner is not None and param is not None:
                owner._mark_external_step_override(param)

    def items(self):
        self._flush_if_needed()
        return super().items()

    def values(self):
        self._flush_if_needed()
        return super().values()

    def copy(self):
        self._flush_if_needed()
        return dict(dict.items(self))

    def __copy__(self):
        self._flush_if_needed()
        return dict(dict.items(self))

    def __deepcopy__(self, memo):
        self._flush_if_needed()
        return {k: copy.deepcopy(v, memo) for k, v in dict.items(self)}

    def __reduce__(self):
        self._flush_if_needed()
        return (dict, (dict(dict.items(self)),))


class BatchedATGStepDispatcher:
    """Zero-sync `<= 6`-launch batched multi-tensor O6 step dispatcher for `ChordATGOptim`.

    Splits immutable structural descriptors from ping-pong mutable pinned-host/device slabs
    (`grad_ptrs`, `is_g_fp16`, `apply_wd`, `wd_muls`, `step_scales`/`r_stars`) so LR schedule
    updates and fresh gradient addresses incur `0` descriptor rebuilds and `<= 1` contiguous
    async H2D transfer, uses ping-pong `bad_flag_pair`/`tmp_rst_pair` self-cleared inside
    `batched_atg_commit_cuda` (`0` extra `.zero_()` launches), maintains device-resident
    per-parameter committed step counters (`step_ptrs`), and strictly enforces two-phase
    transactional atomicity with shared `ChordATGOptim` validation.
    """

    def __init__(self, *, use_cuda_ext: bool = True, strict_cuda: bool = False) -> None:
        self.use_cuda_ext = bool(use_cuda_ext)
        self.strict_cuda = bool(strict_cuda)
        self._struct_sig: tuple | None = None
        self._dev_cache: dict[str, Any] = {}
        self._staging_bufs: dict[int, tuple[weakref.ref, torch.Tensor, torch.Tensor]] = {}
        self._bp_scratch: dict[int, tuple[weakref.ref, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._param_step_devs: dict[int, tuple[weakref.ref, torch.device, torch.Tensor]] = {}
        self._dev_steps_ahead: dict[torch.device, dict[int, tuple[weakref.ref, weakref.ref]]] = {}
        self._param_step_host_override: set[int] = set()
        self._device_counters: dict[torch.device, dict[str, Any]] = {}
        self._default_committed_step: int = 0
        self._cpu_committed_step: int = 0
        self._cpu_live_restarts: int = 0
        self._cpu_nonfinite_skips: int = 0

    def _get_counters(self, dev: torch.device) -> dict[str, Any]:
        cdev = _canon_dev(dev)
        c = self._device_counters.get(cdev)
        if c is None:
            with torch.inference_mode(False):
                c = {
                    "bad_flag_pair": torch.zeros((2,), device=cdev, dtype=torch.int32),
                    "tmp_rst_pair": torch.zeros((2,), device=cdev, dtype=torch.int64),
                    "live_restarts": torch.zeros((1,), device=cdev, dtype=torch.int64),
                    "nonfinite_skips": torch.zeros((1,), device=cdev, dtype=torch.int64),
                    "global_step": torch.full((1,), int(self._default_committed_step), device=cdev, dtype=torch.int64),
                    "slot": 0,
                }
            self._device_counters[cdev] = c
        return c

    def _get_param_step_dev(self, p: torch.Tensor, *, init_val: int = 0) -> torch.Tensor:
        cdev = _canon_dev(p.device)
        key = id(p)
        entry = self._param_step_devs.get(key)
        if entry is None or entry[0]() is not p or entry[1] != cdev:
            with torch.inference_mode(False):
                t = torch.full((1,), int(init_val), device=cdev, dtype=torch.int64)
            self._param_step_devs[key] = (weakref.ref(p), cdev, t)
            return t
        return entry[2]

    def _mark_external_step_override(self, p: torch.Tensor) -> None:
        pid = id(p)
        self._param_step_host_override.add(pid)
        for ahead in self._dev_steps_ahead.values():
            ahead.pop(pid, None)

    def _flush_single_param_step(self, p: torch.Tensor, st: dict[str, Any]) -> None:
        pid = id(p)
        cdev = _canon_dev(p.device)
        ahead = self._dev_steps_ahead.get(cdev)
        if ahead is None or pid not in ahead:
            return
        entry = self._param_step_devs.get(pid)
        if entry is not None and entry[0]() is p:
            dict.__setitem__(st, "step", int(entry[2].item()))
        ahead.pop(pid, None)

    def flush_state_steps(
        self,
        state: dict[torch.Tensor, dict[str, Any]] | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        """Synchronize all device-resident per-parameter step counters back into `state[p]['step']`."""
        target_dev = _canon_dev(device) if device is not None else None
        for cdev, ahead in list(self._dev_steps_ahead.items()):
            if target_dev is not None and cdev != target_dev:
                continue
            for pid, (p_ref, st_ref) in list(ahead.items()):
                p_obj = p_ref()
                st_obj = st_ref()
                entry = self._param_step_devs.get(pid)
                if p_obj is not None and entry is not None and entry[0]() is p_obj:
                    val = int(entry[2].item())
                    if st_obj is not None:
                        dict.__setitem__(st_obj, "step", val)
                    elif state is not None and p_obj in state and isinstance(state[p_obj], dict):
                        dict.__setitem__(state[p_obj], "step", val)
                ahead.pop(pid, None)

    def sync_committed_step(
        self,
        step_val: int,
        device: torch.device | str | None = None,
        *,
        params: list[torch.Tensor] | None = None,
        state: dict[torch.Tensor, dict[str, Any]] | None = None,
    ) -> None:
        """Synchronize device/CPU committed step counters (canonicalizing `cuda` vs `cuda:0`)."""
        if isinstance(step_val, bool) or (not isinstance(step_val, int)) or step_val < 0:
            raise ValueError(f"committed_step must be int >= 0, got {step_val!r}")
        sv = int(step_val)
        cdev = _canon_dev(device) if device is not None else None
        if cdev is None:
            self._default_committed_step = sv
            self._cpu_committed_step = sv
            for dev_k, ctrs in self._device_counters.items():
                if dev_k.type == "cuda":
                    ctrs["global_step"].fill_(sv)
                    self._dev_steps_ahead.pop(dev_k, None)
        elif cdev.type == "cpu":
            self._cpu_committed_step = sv
        elif cdev.type == "cuda":
            self._get_counters(cdev)["global_step"].fill_(sv)
            self._dev_steps_ahead.pop(cdev, None)

        if params is not None:
            for p in params:
                pdev = _canon_dev(p.device)
                if cdev is not None and pdev != cdev:
                    continue
                if pdev.type == "cuda":
                    self._get_param_step_dev(p, init_val=sv).fill_(sv)
                    self._param_step_host_override.discard(id(p))
                if state is not None and p in state and isinstance(state[p], dict):
                    dict.__setitem__(state[p], "step", sv)
        else:
            for pid, (p_ref, pdev, step_t) in list(self._param_step_devs.items()):
                p_obj = p_ref()
                if p_obj is None:
                    self._param_step_devs.pop(pid, None)
                    continue
                if cdev is not None and pdev != cdev:
                    continue
                step_t.fill_(sv)
                self._param_step_host_override.discard(pid)
                if state is not None and p_obj in state and isinstance(state[p_obj], dict):
                    dict.__setitem__(state[p_obj], "step", sv)
            if state is not None:
                for p_obj, st_d in state.items():
                    if isinstance(st_d, dict) and (cdev is None or _canon_dev(p_obj.device) == cdev):
                        dict.__setitem__(st_d, "step", sv)

    def get_telemetry(
        self,
        device: torch.device | str | None = None,
        *,
        state: dict[torch.Tensor, dict[str, Any]] | None = None,
    ) -> dict[str, int]:
        """Explicitly read telemetry counters (ONLY call outside hot step loop!)."""
        cdev = _canon_dev(device) if device is not None else None
        self.flush_state_steps(state=state, device=cdev)
        if cdev is not None and cdev.type == "cuda":
            c = self._device_counters.get(cdev)
            if c is not None:
                return {
                    "committed_step": int(c["global_step"].item()),
                    "live_restarts": int(c["live_restarts"].item()),
                    "nonfinite_skips": int(c["nonfinite_skips"].item()),
                }
            return {"committed_step": int(self._default_committed_step), "live_restarts": 0, "nonfinite_skips": 0}
        return {
            "committed_step": int(self._cpu_committed_step),
            "live_restarts": int(self._cpu_live_restarts),
            "nonfinite_skips": int(self._cpu_nonfinite_skips),
        }

    def _get_or_alloc_stage(self, p: torch.Tensor, mom_shape: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        key = id(p)
        cdev = _canon_dev(p.device)
        entry = self._staging_bufs.get(key)
        if (
            entry is None
            or entry[0]() is not p
            or entry[1].shape != p.shape
            or entry[1].dtype != p.dtype
            or _canon_dev(entry[1].device) != cdev
            or tuple(entry[2].shape) != tuple(mom_shape)
            or entry[2].dtype != torch.float32
            or _canon_dev(entry[2].device) != cdev
        ):
            with torch.inference_mode(False):
                p_prop = torch.empty(p.shape, device=cdev, dtype=p.dtype)
                m_prop = torch.empty(mom_shape, device=cdev, dtype=torch.float32)
            self._staging_bufs[key] = (weakref.ref(p), p_prop, m_prop)
            return p_prop, m_prop
        return entry[1], entry[2]

    def _get_or_alloc_bp_scratch(
        self, p: torch.Tensor, m: int, n: int, block_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pq = (m // block_size) * (n // block_size)
        key = id(p)
        cdev = _canon_dev(p.device)
        entry = self._bp_scratch.get(key)
        if (
            entry is None
            or entry[0]() is not p
            or entry[1].numel() != m * n
            or _canon_dev(entry[1].device) != cdev
            or entry[2].numel() != pq
        ):
            with torch.inference_mode(False):
                u_s = torch.empty((m * n,), device=cdev, dtype=torch.float32)
                t_nu = torch.empty((pq,), device=cdev, dtype=torch.float64)
                t_op = torch.empty((pq,), device=cdev, dtype=torch.float64)
                t_dg = torch.empty((pq,), device=cdev, dtype=torch.int32)
            self._bp_scratch[key] = (weakref.ref(p), u_s, t_nu, t_op, t_dg)
            return u_s, t_nu, t_op, t_dg
        return entry[1], entry[2], entry[3], entry[4]

    @staticmethod
    def _is_cuda_kernel_eligible(norm_g: dict[str, Any], p: torch.Tensor, g: torch.Tensor) -> bool:
        if _canon_dev(p.device).type != "cuda" or p.numel() == 0:
            return False
        if (not p.is_contiguous()) or p.dtype not in (torch.float32, torch.float16):
            return False
        if (not g.is_contiguous()) or g.is_conj() or g.is_neg() or g.dtype not in (torch.float32, torch.float16):
            return False
        if float(norm_g["eps"]) not in (0.0, 1e-12):
            return False
        kind = str(norm_g["kind"])
        if kind == "clos3_block":
            return int(p.size(-1)) in (8, 16)
        if kind == "rect_matrix":
            if str(norm_g["block_polar_method"]) != "ns":
                return False
            rbs = norm_g["rect_block_size"]
            if rbs not in (16, 32, 64):
                return False
            m_dim = int(p.size(0))
            n_dim = int(p.numel() // m_dim)
            return (m_dim % int(rbs) == 0) and (n_dim % int(rbs) == 0)
        return kind in ("vocab_row", "head_row", "tied_vocab_row", "pos_row", "filter_dw", "scalar_softsign")

    @torch.no_grad()
    def step(
        self,
        param_groups: list[dict[str, Any]],
        state: dict[torch.Tensor, dict[str, Any]],
    ) -> dict[str, Any]:
        """Execute a two-phase atomic O6 step (`<= 6` CUDA launches and `0` host syncs in steady state)."""
        if not isinstance(state, dict):
            raise ValueError(f"state must be a dict, got {type(state).__name__}")

        # ---- Phase 0: Complete Read-Only Preflight (ZERO state/param mutations!) ----
        norm_groups: list[dict[str, Any]] = []
        active_records: list[dict[str, Any]] = []
        active_param_ids: set[int] = set()
        seen_param_ids: set[int] = set()
        active_devices: set[torch.device] = set()
        all_allocated_canonical = True
        all_cuda_eligible = True

        materialized_groups: list[tuple[int, list[Any]]] = []
        for g_idx, raw_group in enumerate(param_groups):
            norm_g = _normalize_atg_group(raw_group, g_idx)
            norm_groups.append(norm_g)
            params_iter = raw_group.get("params")
            if params_iter is None:
                raise ValueError(f"group[{g_idx}] missing 'params'")
            if isinstance(params_iter, (torch.Tensor, str, bytes)):
                raise ValueError(f"group[{g_idx}]['params'] must be an iterable of Tensors, not {type(params_iter).__name__}")
            g_params = list(params_iter)
            materialized_groups.append((g_idx, g_params))
            for p_idx, p in enumerate(g_params):
                if not isinstance(p, torch.Tensor):
                    raise ValueError(f"group[{g_idx}].params[{p_idx}] must be Tensor")
                pid = id(p)
                if pid in seen_param_ids:
                    raise ValueError(f"Duplicate parameter detected at group[{g_idx}]:param[{p_idx}]")
                seen_param_ids.add(pid)

                st = state.get(p)
                # Flush if state belongs to a different dispatcher instance
                if isinstance(st, _DispatcherParamState):
                    st_owner = object.__getattribute__(st, "_owner_ref")()
                    if st_owner is not None and st_owner is not self:
                        st_owner._flush_single_param_step(p, st)

                # Shared ChordATGOptim validator checks EVERY param (active AND inactive!) & existing state
                opt67.ChordATGOptim._validate_param_and_state_entry(
                    "O6", p, norm_g, st, f"BatchedATGStepDispatcher.step[{g_idx}:{p_idx}]"
                )
                if p.grad is None:
                    continue

                g_raw = p.grad
                if g_raw.is_sparse or g_raw.layout != torch.strided or g_raw.is_nested:
                    raise RuntimeError("BatchedATGStepDispatcher does not support sparse/nested gradients")
                if not g_raw.is_floating_point():
                    raise ValueError(f"Gradient must be floating-point, got {g_raw.dtype}")
                if g_raw.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    raise TypeError(f"Gradient dtype must be float32/float16/bfloat16, got {g_raw.dtype}")
                pdev = _canon_dev(p.device)
                if _canon_dev(g_raw.device) != pdev or tuple(g_raw.shape) != tuple(p.shape):
                    raise ValueError(
                        f"Gradient shape/device mismatch at [{g_idx}:{p_idx}]: "
                        f"grad {tuple(g_raw.shape)}@{g_raw.device} vs param {tuple(p.shape)}@{p.device}"
                    )

                mom_shape, _, _ = opt67.ChordATGOptim._expected_state_layout("O6", str(norm_g["kind"]), p)
                has_canonical_state = (
                    isinstance(st, _DispatcherParamState)
                    and object.__getattribute__(st, "_owner_ref")() is self
                    and len(st) > 0
                )
                if has_canonical_state:
                    mom_t = dict.__getitem__(st, "momentum")
                    if (
                        (not mom_t.is_contiguous())
                        or mom_t.dtype != torch.float32
                        or _canon_dev(mom_t.device) != pdev
                    ):
                        has_canonical_state = False
                if not has_canonical_state:
                    all_allocated_canonical = False
                if not self._is_cuda_kernel_eligible(norm_g, p, g_raw):
                    all_cuda_eligible = False

                active_param_ids.add(pid)
                active_devices.add(pdev)
                active_records.append({
                    "g_idx": g_idx,
                    "p_idx": p_idx,
                    "group": norm_g,
                    "p": p,
                    "g_raw": g_raw,
                    "st": st,
                    "mom_shape": mom_shape,
                    "dev": pdev,
                })

        # Cross-buffer storage overlap check across ALL active/inactive params, original grads, ALL state & orphan state!
        writable_check: list[tuple[torch.Tensor, str]] = []
        readonly_check: list[tuple[torch.Tensor, str]] = []
        seen_state_pids: set[int] = set()
        for g_idx, g_params in materialized_groups:
            for p_idx, p in enumerate(g_params):
                is_act = id(p) in active_param_ids
                lbl_p = f"param[{g_idx}:{p_idx}]({'active' if is_act else 'inactive'})"
                (writable_check if is_act else readonly_check).append((p, lbl_p))
                if p.grad is not None:
                    readonly_check.append((p.grad, f"grad[{g_idx}:{p_idx}]"))
                st = state.get(p)
                if isinstance(st, dict):
                    seen_state_pids.add(id(p))
                    for sk in ("momentum", "row_rms", "scalar_rms"):
                        t = dict.get(st, sk)
                        if isinstance(t, torch.Tensor):
                            lbl_s = f"state[{g_idx}:{p_idx}].{sk}({'active' if is_act else 'inactive'})"
                            (writable_check if is_act else readonly_check).append((t, lbl_s))
        for p_k, st in state.items():
            if id(p_k) in seen_state_pids or (not isinstance(st, dict)):
                continue
            for sk in ("momentum", "row_rms", "scalar_rms"):
                t = dict.get(st, sk)
                if isinstance(t, torch.Tensor):
                    readonly_check.append((t, f"orphan_state.{sk}"))
        _validate_no_writable_overlap(writable_check, readonly_check)

        if not active_records:
            return {
                "cuda_launches": 0,
                "h2d_async_copies": 0,
                "descriptor_rebuilds": 0,
                "host_syncs": 0,
                "backend": "noop",
            }

        single_cuda_dev = (
            next(iter(active_devices))
            if (len(active_devices) == 1 and next(iter(active_devices)).type == "cuda")
            else None
        )

        # Sync any user-overridden host step values into device counters after validation succeeded
        if single_cuda_dev is not None:
            for rec in active_records:
                p = rec["p"]
                pid = id(p)
                st = rec["st"]
                if pid in self._param_step_host_override and isinstance(st, dict) and len(st) > 0:
                    self._get_param_step_dev(p).fill_(int(dict.__getitem__(st, "step")))
                    self._param_step_host_override.discard(pid)

        # ---- Steady-State Zero-Sync Batched CUDA Path (<= 6 launches, 0 host syncs!) ----
        if (
            single_cuda_dev is not None
            and self.use_cuda_ext
            and all_allocated_canonical
            and all_cuda_eligible
        ):
            ext = get_fast_cuda_ext(strict=self.strict_cuda)
            if ext is not None:
                return self._step_cuda_batched(ext, single_cuda_dev, active_records)

        # ---- Safe Transactional Path (1st-step init / CPU / SVD / non-divisible / bf16 / non-canonical) ----
        return self._step_transactional_ref(active_records, state, single_cuda_dev)

    def _build_bucket_items_cuda(
        self, active_records: list[dict[str, Any]]
    ) -> tuple[
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[tuple[torch.Tensor, torch.Tensor]],
        list[torch.Tensor],
        list[dict[str, Any]],
    ]:
        clos3_items: list[dict[str, Any]] = []
        rowwise_items: list[dict[str, Any]] = []
        softsign_items: list[dict[str, Any]] = []
        blockpolar_items: list[dict[str, Any]] = []
        commit_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        active_step_tensors: list[torch.Tensor] = []

        for rec in active_records:
            norm_g = rec["group"]
            p = rec["p"]
            g_raw = rec["g_raw"]
            st = rec["st"]
            mom = dict.__getitem__(st, "momentum")
            step_dev = self._get_param_step_dev(p, init_val=int(dict.__getitem__(st, "step")))
            p_prop, mom_prop = self._get_or_alloc_stage(p, rec["mom_shape"])
            # Eligible CUDA fast-path grads are pre-validated contiguous, non-conj, non-neg (0 extra copy kernels!)
            g_clean = g_raw.detach()

            kind = str(norm_g["kind"])
            lr = float(norm_g["lr"])
            wd = float(norm_g["weight_decay"])
            beta = float(norm_g["beta"])
            eps = float(norm_g["eps"])
            ns_steps = int(norm_g["ns_steps"])
            ns_order = str(norm_g["ns_order"])
            nesterov = bool(norm_g["nesterov"])
            rms_floor = float(norm_g["rms_floor"])
            guard_gamma = float(norm_g["guard_gamma"])
            ns_cadence = int(norm_g["ns_cadence"])
            has_box, box_lo, box_hi = _inward_bounds_tuple(norm_g["box_bounds"], p.dtype)
            wd_mul = 1.0 - lr * wd
            apply_wd = wd != 0.0

            commit_pairs.append((p, p_prop))
            commit_pairs.append((mom, mom_prop))
            active_step_tensors.append(step_dev)

            base_item = {
                "p": p,
                "p_prop": p_prop,
                "g": g_clean,
                "mom": mom,
                "mom_prop": mom_prop,
                "step_dev": step_dev,
                "wd_mul": wd_mul,
                "apply_wd": apply_wd,
                "beta": beta,
                "one_m_beta": 1.0 - beta,
                "eps": eps,
                "nesterov": nesterov,
                "guard_gamma": guard_gamma,
                "has_box": has_box,
                "box_lo": box_lo,
                "box_hi": box_hi,
            }

            if kind == "clos3_block":
                k = int(p.size(-1))
                n_blk = int(p.numel() // (k * k))
                frob_floor = float(k) * rms_floor if rms_floor > 0.0 else 0.0
                step_scale = lr * math.sqrt(float(k)) * float(norm_g["polar_lr_scale"])
                clos3_items.append({
                    **base_item,
                    "k": k,
                    "n_blk": n_blk,
                    "ns_steps": ns_steps,
                    "is_quintic": ns_order == "quintic",
                    "ns_cadence": ns_cadence,
                    "frob_floor": frob_floor,
                    "step_scale": step_scale,
                })
            elif kind in ("vocab_row", "head_row", "tied_vocab_row", "pos_row"):
                d_row = int(p.size(-1))
                n_rows = int(p.numel() // d_row)
                sqrt_d = math.sqrt(float(d_row))
                b_in = lr * float(norm_g["emb_lr_scale"])
                b_out = lr * float(norm_g["head_logit_scale"])
                if kind in ("vocab_row", "pos_row"):
                    r_star = b_in * sqrt_d
                elif kind == "head_row":
                    r_star = b_out / sqrt_d
                else:
                    r_star = min(b_in * sqrt_d, b_out / sqrt_d)
                frob_floor = sqrt_d * rms_floor if rms_floor > 0.0 else 0.0
                rowwise_items.append({
                    **base_item,
                    "n_rows": n_rows,
                    "d": d_row,
                    "r_star": r_star,
                    "frob_floor": frob_floor,
                })
            elif kind == "filter_dw":
                c_out = int(p.size(0))
                q_taps = int(p.numel() // c_out)
                sqrt_q = math.sqrt(float(q_taps))
                r_star = (lr * float(norm_g["dw_lr_scale"])) / sqrt_q
                frob_floor = sqrt_q * rms_floor if rms_floor > 0.0 else 0.0
                rowwise_items.append({
                    **base_item,
                    "n_rows": c_out,
                    "d": q_taps,
                    "r_star": r_star,
                    "frob_floor": frob_floor,
                })
            elif kind == "scalar_softsign":
                step_scale = lr * float(norm_g["scalar_lr_scale"])
                ss_floor = float(norm_g["scalar_softsign_floor"])
                softsign_items.append({
                    **base_item,
                    "n_elem": int(p.numel()),
                    "step_scale": step_scale,
                    "ss_floor": ss_floor,
                })
            elif kind == "rect_matrix":
                m_dim = int(p.size(0))
                n_dim = int(p.numel() // m_dim)
                b_sz = int(norm_g["rect_block_size"])
                frob_floor = math.sqrt(float(m_dim * n_dim)) * rms_floor if rms_floor > 0.0 else 0.0
                step_scale = lr * math.sqrt(float(m_dim) / float(n_dim)) * float(norm_g["rect_lr_scale"])
                u_scr, t_nu, t_op, t_diag = self._get_or_alloc_bp_scratch(p, m_dim, n_dim, b_sz)
                blockpolar_items.append({
                    **base_item,
                    "m": m_dim,
                    "n": n_dim,
                    "block_size": b_sz,
                    "ns_steps": ns_steps,
                    "is_quintic": ns_order == "quintic",
                    "ns_cadence": ns_cadence,
                    "frob_floor": frob_floor,
                    "step_scale": step_scale,
                    "u_scr": u_scr,
                    "tile_nu": t_nu,
                    "tile_op": t_op,
                    "tile_diag": t_diag,
                })

        return (
            clos3_items, rowwise_items, softsign_items, blockpolar_items,
            commit_pairs, active_step_tensors, active_records,
        )

    @staticmethod
    def _alloc_pingpong_mutable_slabs(
        dev: torch.device,
        counts: dict[str, int],
    ) -> dict[str, Any]:
        """Allocate two ping-pong aligned `uint8` slabs (pinned CPU + CUDA) for mutable step metadata.

        Packs `(grad_ptrs[i64], scale[f64], wd_mul[f32], is_g_fp16[i32], apply_wd[i32])` for every
        non-empty bucket into a SINGLE contiguous byte slab per slot so changing LR or all gradient
        addresses updates via `1` contiguous `cudaMemcpyAsync` and `0` descriptor rebuilds.
        """
        offsets: dict[str, dict[str, tuple[int, int]]] = {}
        cursor = 0
        for bname in ("clos3", "rowwise", "softsign", "blockpolar"):
            n = int(counts.get(bname, 0))
            if n <= 0:
                continue
            b_off: dict[str, tuple[int, int]] = {}
            for fld, item_sz in (("g", 8), ("scale", 8), ("wdm", 4), ("g16", 4), ("awd", 4)):
                nbytes = n * item_sz
                b_off[fld] = (cursor, cursor + nbytes)
                cursor += nbytes
            cursor = (cursor + 7) & ~7
            offsets[bname] = b_off

        total_bytes = max(cursor, 8)
        pin_ok = (dev.type == "cuda") and torch.cuda.is_available()
        dtype_map = {
            "g": torch.int64,
            "scale": torch.float64,
            "wdm": torch.float32,
            "g16": torch.int32,
            "awd": torch.int32,
        }

        def _make_pin_entry() -> dict[str, Any]:
            with torch.inference_mode(False):
                ps = torch.empty((total_bytes,), dtype=torch.uint8, pin_memory=pin_ok)
                pv: dict[str, dict[str, torch.Tensor]] = {}
                for bname, b_off in offsets.items():
                    pv[bname] = {f: ps[lo:hi].view(dtype_map[f]) for f, (lo, hi) in b_off.items()}
            return {"slab": ps, "views": pv, "event": None}

        dev_slabs: list[torch.Tensor] = []
        dev_views: list[dict[str, dict[str, torch.Tensor]]] = []
        with torch.inference_mode(False):
            for _slot in range(2):
                ds = torch.empty((total_bytes,), device=dev, dtype=torch.uint8)
                dv: dict[str, dict[str, torch.Tensor]] = {}
                for bname, b_off in offsets.items():
                    dv[bname] = {f: ds[lo:hi].view(dtype_map[f]) for f, (lo, hi) in b_off.items()}
                dev_slabs.append(ds)
                dev_views.append(dv)

        pin_pool: list[dict[str, Any]] = [_make_pin_entry(), _make_pin_entry()]
        return {
            "pin_pool": pin_pool,
            "alloc_pin_entry": _make_pin_entry,
            "dev_slabs": dev_slabs,
            "dev_views": dev_views,
            "last_vals": [None, None],
        }

    def _step_cuda_batched(
        self,
        ext,
        dev: torch.device,
        active_records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        ctrs = self._get_counters(dev)
        slot = int(ctrs["slot"])

        (
            clos3_items, rowwise_items, softsign_items, blockpolar_items,
            commit_pairs, active_step_tensors, _recs,
        ) = self._build_bucket_items_cuda(active_records)

        # Immutable structural signature (excludes LR/wd_mul/apply_wd/grad_ptr/g_dtype!)
        struct_sig = (
            dev,
            tuple((
                int(it["p"].data_ptr()), int(it["p_prop"].data_ptr()),
                int(it["mom"].data_ptr()), int(it["mom_prop"].data_ptr()),
                int(it["step_dev"].data_ptr()),
                it["p"].dtype, it["k"], it["n_blk"],
                it["beta"], it["eps"], it["ns_steps"], it["is_quintic"],
                it["nesterov"], it["ns_cadence"], it["has_box"], it["box_lo"], it["box_hi"],
                it["frob_floor"], it["guard_gamma"],
            ) for it in clos3_items),
            tuple((
                int(it["p"].data_ptr()), int(it["p_prop"].data_ptr()),
                int(it["mom"].data_ptr()), int(it["mom_prop"].data_ptr()),
                it["p"].dtype, it["n_rows"], it["d"],
                it["beta"], it["eps"], it["nesterov"], it["has_box"], it["box_lo"], it["box_hi"],
                it["frob_floor"], it["guard_gamma"],
            ) for it in rowwise_items),
            tuple((
                int(it["p"].data_ptr()), int(it["p_prop"].data_ptr()),
                int(it["mom"].data_ptr()), int(it["mom_prop"].data_ptr()),
                it["p"].dtype, it["n_elem"],
                it["beta"], it["nesterov"], it["has_box"], it["box_lo"], it["box_hi"],
                it["ss_floor"], it["guard_gamma"],
            ) for it in softsign_items),
            tuple((
                int(it["p"].data_ptr()), int(it["p_prop"].data_ptr()),
                int(it["mom"].data_ptr()), int(it["mom_prop"].data_ptr()),
                int(it["u_scr"].data_ptr()), int(it["tile_nu"].data_ptr()),
                int(it["tile_op"].data_ptr()), int(it["tile_diag"].data_ptr()),
                int(it["step_dev"].data_ptr()),
                it["p"].dtype, it["m"], it["n"], it["block_size"],
                it["beta"], it["eps"], it["ns_steps"], it["is_quintic"],
                it["nesterov"], it["ns_cadence"], it["has_box"], it["box_lo"], it["box_hi"],
                it["frob_floor"], it["guard_gamma"],
            ) for it in blockpolar_items),
            tuple((id(dst), int(dst.data_ptr()), int(src.data_ptr()), dst.numel(), dst.dtype) for dst, src in commit_pairs),
            tuple(int(t.data_ptr()) for t in active_step_tensors),
        )

        rebuilt = 0
        if struct_sig != self._struct_sig:
            self._dev_cache = self._build_structural_descriptors(
                dev, clos3_items, rowwise_items, softsign_items, blockpolar_items,
                commit_pairs, active_step_tensors,
            )
            self._struct_sig = struct_sig
            rebuilt = 1

        # Pack mutable per-step metadata into ping-pong pinned slab and copy in 1 async H2D transfer
        mut = self._dev_cache["mut"]
        mut_sig_parts: list[tuple] = []
        bucket_lists = (
            ("clos3", clos3_items, "step_scale"),
            ("rowwise", rowwise_items, "r_star"),
            ("softsign", softsign_items, "step_scale"),
            ("blockpolar", blockpolar_items, "step_scale"),
        )
        for bname, items, skey in bucket_lists:
            if not items:
                continue
            mut_sig_parts.append((
                bname,
                tuple(int(it["g"].data_ptr()) for it in items),
                tuple(float(it[skey]) for it in items),
                tuple(float(it["wd_mul"]) for it in items),
                tuple(1 if it["g"].dtype == torch.float16 else 0 for it in items),
                tuple(1 if it["apply_wd"] else 0 for it in items),
            ))
        mut_sig = tuple(mut_sig_parts)

        h2d_copies = 0
        if mut_sig != mut["last_vals"][slot]:
            # Event-protected pinned host slab pool: reuse ONLY completed DMA sources; grow if all in-flight (0 host waits!)
            chosen: dict[str, Any] | None = None
            for entry in mut["pin_pool"]:
                ev = entry["event"]
                if ev is None or ev.query():
                    chosen = entry
                    break
            if chosen is None:
                chosen = mut["alloc_pin_entry"]()
                mut["pin_pool"].append(chosen)
            pv = chosen["views"]
            for bname, g_ptrs, scales, wdms, g16s, awds in mut_sig_parts:
                bv = pv[bname]
                for i, v in enumerate(g_ptrs):
                    bv["g"][i] = v
                for i, v in enumerate(scales):
                    bv["scale"][i] = v
                for i, v in enumerate(wdms):
                    bv["wdm"][i] = v
                for i, v in enumerate(g16s):
                    bv["g16"][i] = v
                for i, v in enumerate(awds):
                    bv["awd"][i] = v
            mut["dev_slabs"][slot].copy_(chosen["slab"], non_blocking=True)
            if dev.type == "cuda":
                ev_rec = chosen["event"]
                if ev_rec is None:
                    ev_rec = torch.cuda.Event(enable_timing=False)
                    chosen["event"] = ev_rec
                ev_rec.record(torch.cuda.current_stream(dev))
            mut["last_vals"][slot] = mut_sig
            h2d_copies = 1

        dv = mut["dev_views"][slot]
        launches = 0
        try:
            if clos3_items:
                d = self._dev_cache["clos3"]
                mv = dv["clos3"]
                ext.batched_atg_clos3_o6_cuda(
                    d["p_in"], d["p_out"], mv["g"], d["m_in"], d["m_out"],
                    d["cum"], d["ks"], d["p16"], mv["g16"], mv["awd"],
                    d["nss"], d["quin"], d["nest"], d["cad"], d["hbox"],
                    mv["wdm"], d["beta"], d["omb"], d["blo"], d["bhi"],
                    d["eps"], mv["scale"], d["ffl"], d["gg"],
                    d["step_ptrs"], ctrs["tmp_rst_pair"], ctrs["bad_flag_pair"],
                    d["total"], slot,
                )
                launches += 1

            if rowwise_items:
                d = self._dev_cache["rowwise"]
                mv = dv["rowwise"]
                ext.batched_atg_rowwise_o6_cuda(
                    d["p_in"], d["p_out"], mv["g"], d["m_in"], d["m_out"],
                    d["cum"], d["ds"], d["p16"], mv["g16"], mv["awd"],
                    d["nest"], d["hbox"], mv["wdm"], d["beta"], d["omb"],
                    d["blo"], d["bhi"], d["eps"], mv["scale"], d["ffl"], d["gg"],
                    ctrs["tmp_rst_pair"], ctrs["bad_flag_pair"], d["total"], slot,
                )
                launches += 1

            if softsign_items:
                d = self._dev_cache["softsign"]
                mv = dv["softsign"]
                ext.batched_atg_softsign_box_o6_cuda(
                    d["p_in"], d["p_out"], mv["g"], d["m_in"], d["m_out"],
                    d["cum"], d["p16"], mv["g16"], mv["awd"], d["nest"], d["hbox"],
                    mv["wdm"], d["beta"], d["omb"], d["blo"], d["bhi"],
                    mv["scale"], d["ssf"], d["gg"],
                    ctrs["tmp_rst_pair"], ctrs["bad_flag_pair"], d["total"], slot,
                )
                launches += 1

            if blockpolar_items:
                d = self._dev_cache["blockpolar"]
                mv = dv["blockpolar"]
                ext.batched_atg_blockpolar_o6_cuda(
                    d["p_in"], d["p_out"], mv["g"], d["m_in"], d["m_out"],
                    d["u_scr"], d["t_nu"], d["t_op"], d["t_diag"],
                    d["ms"], d["ns"], d["bsz"], d["p16"], mv["g16"], mv["awd"],
                    d["nss"], d["quin"], d["nest"], d["cad"], d["hbox"],
                    mv["wdm"], d["beta"], d["omb"], d["blo"], d["bhi"],
                    d["eps"], mv["scale"], d["ffl"], d["gg"],
                    d["step_ptrs"], ctrs["tmp_rst_pair"], ctrs["bad_flag_pair"], slot,
                )
                launches += 2

            dc = self._dev_cache["commit"]
            ext.batched_atg_commit_cuda(
                dc["dst"], dc["src"], dc["cum"], dc["fp16"],
                dc["active_step_ptrs"],
                ctrs["bad_flag_pair"], ctrs["tmp_rst_pair"], ctrs["live_restarts"],
                ctrs["nonfinite_skips"], ctrs["global_step"], dc["total"], slot,
                dc["dst_tensors"],
            )
            launches += 1
        except Exception:
            # Defensive reset so ping-pong slots never stay dirty after an unexpected error
            ctrs["bad_flag_pair"].zero_()
            ctrs["tmp_rst_pair"].zero_()
            raise

        # Flip ping-pong slot (next_slot was just self-cleared inside commit kernel!)
        ctrs["slot"] = slot ^ 1
        ahead = self._dev_steps_ahead.setdefault(dev, {})
        for rec in active_records:
            p = rec["p"]
            st = rec["st"]
            ahead[id(p)] = (weakref.ref(p), weakref.ref(st))

        return {
            "cuda_launches": launches,
            "h2d_async_copies": h2d_copies,
            "descriptor_rebuilds": rebuilt,
            "host_syncs": 0,
            "backend": "cuda_batched",
        }

    @classmethod
    def _build_structural_descriptors(
        cls,
        dev: torch.device,
        clos3_items: list[dict[str, Any]],
        rowwise_items: list[dict[str, Any]],
        softsign_items: list[dict[str, Any]],
        blockpolar_items: list[dict[str, Any]],
        commit_pairs: list[tuple[torch.Tensor, torch.Tensor]],
        active_step_tensors: list[torch.Tensor],
    ) -> dict[str, Any]:
        def _t(vals, dt):
            with torch.inference_mode(False):
                return torch.tensor(vals, device=dev, dtype=dt)

        out: dict[str, Any] = {
            "mut": cls._alloc_pingpong_mutable_slabs(
                dev,
                {
                    "clos3": len(clos3_items),
                    "rowwise": len(rowwise_items),
                    "softsign": len(softsign_items),
                    "blockpolar": len(blockpolar_items),
                },
            )
        }
        if clos3_items:
            cum = [0]
            for it in clos3_items:
                cum.append(cum[-1] + int(it["n_blk"]))
            out["clos3"] = {
                "p_in": _t([int(it["p"].data_ptr()) for it in clos3_items], torch.int64),
                "p_out": _t([int(it["p_prop"].data_ptr()) for it in clos3_items], torch.int64),
                "m_in": _t([int(it["mom"].data_ptr()) for it in clos3_items], torch.int64),
                "m_out": _t([int(it["mom_prop"].data_ptr()) for it in clos3_items], torch.int64),
                "step_ptrs": _t([int(it["step_dev"].data_ptr()) for it in clos3_items], torch.int64),
                "cum": _t(cum, torch.int64),
                "ks": _t([int(it["k"]) for it in clos3_items], torch.int32),
                "p16": _t([1 if it["p"].dtype == torch.float16 else 0 for it in clos3_items], torch.int32),
                "nss": _t([int(it["ns_steps"]) for it in clos3_items], torch.int32),
                "quin": _t([1 if it["is_quintic"] else 0 for it in clos3_items], torch.int32),
                "nest": _t([1 if it["nesterov"] else 0 for it in clos3_items], torch.int32),
                "cad": _t([int(it["ns_cadence"]) for it in clos3_items], torch.int32),
                "hbox": _t([int(it["has_box"]) for it in clos3_items], torch.int32),
                "beta": _t([float(it["beta"]) for it in clos3_items], torch.float32),
                "omb": _t([float(it["one_m_beta"]) for it in clos3_items], torch.float32),
                "blo": _t([float(it["box_lo"]) for it in clos3_items], torch.float32),
                "bhi": _t([float(it["box_hi"]) for it in clos3_items], torch.float32),
                "eps": _t([float(it["eps"]) for it in clos3_items], torch.float64),
                "ffl": _t([float(it["frob_floor"]) for it in clos3_items], torch.float64),
                "gg": _t([float(it["guard_gamma"]) for it in clos3_items], torch.float64),
                "total": int(cum[-1]),
            }

        if rowwise_items:
            cum = [0]
            for it in rowwise_items:
                cum.append(cum[-1] + int(it["n_rows"]))
            out["rowwise"] = {
                "p_in": _t([int(it["p"].data_ptr()) for it in rowwise_items], torch.int64),
                "p_out": _t([int(it["p_prop"].data_ptr()) for it in rowwise_items], torch.int64),
                "m_in": _t([int(it["mom"].data_ptr()) for it in rowwise_items], torch.int64),
                "m_out": _t([int(it["mom_prop"].data_ptr()) for it in rowwise_items], torch.int64),
                "cum": _t(cum, torch.int64),
                "ds": _t([int(it["d"]) for it in rowwise_items], torch.int32),
                "p16": _t([1 if it["p"].dtype == torch.float16 else 0 for it in rowwise_items], torch.int32),
                "nest": _t([1 if it["nesterov"] else 0 for it in rowwise_items], torch.int32),
                "hbox": _t([int(it["has_box"]) for it in rowwise_items], torch.int32),
                "beta": _t([float(it["beta"]) for it in rowwise_items], torch.float32),
                "omb": _t([float(it["one_m_beta"]) for it in rowwise_items], torch.float32),
                "blo": _t([float(it["box_lo"]) for it in rowwise_items], torch.float32),
                "bhi": _t([float(it["box_hi"]) for it in rowwise_items], torch.float32),
                "eps": _t([float(it["eps"]) for it in rowwise_items], torch.float64),
                "ffl": _t([float(it["frob_floor"]) for it in rowwise_items], torch.float64),
                "gg": _t([float(it["guard_gamma"]) for it in rowwise_items], torch.float64),
                "total": int(cum[-1]),
            }

        if softsign_items:
            cum = [0]
            for it in softsign_items:
                cum.append(cum[-1] + int(it["n_elem"]))
            out["softsign"] = {
                "p_in": _t([int(it["p"].data_ptr()) for it in softsign_items], torch.int64),
                "p_out": _t([int(it["p_prop"].data_ptr()) for it in softsign_items], torch.int64),
                "m_in": _t([int(it["mom"].data_ptr()) for it in softsign_items], torch.int64),
                "m_out": _t([int(it["mom_prop"].data_ptr()) for it in softsign_items], torch.int64),
                "cum": _t(cum, torch.int64),
                "p16": _t([1 if it["p"].dtype == torch.float16 else 0 for it in softsign_items], torch.int32),
                "nest": _t([1 if it["nesterov"] else 0 for it in softsign_items], torch.int32),
                "hbox": _t([int(it["has_box"]) for it in softsign_items], torch.int32),
                "beta": _t([float(it["beta"]) for it in softsign_items], torch.float32),
                "omb": _t([float(it["one_m_beta"]) for it in softsign_items], torch.float32),
                "blo": _t([float(it["box_lo"]) for it in softsign_items], torch.float32),
                "bhi": _t([float(it["box_hi"]) for it in softsign_items], torch.float32),
                "ssf": _t([float(it["ss_floor"]) for it in softsign_items], torch.float64),
                "gg": _t([float(it["guard_gamma"]) for it in softsign_items], torch.float64),
                "total": int(cum[-1]),
            }

        if blockpolar_items:
            out["blockpolar"] = {
                "p_in": _t([int(it["p"].data_ptr()) for it in blockpolar_items], torch.int64),
                "p_out": _t([int(it["p_prop"].data_ptr()) for it in blockpolar_items], torch.int64),
                "m_in": _t([int(it["mom"].data_ptr()) for it in blockpolar_items], torch.int64),
                "m_out": _t([int(it["mom_prop"].data_ptr()) for it in blockpolar_items], torch.int64),
                "u_scr": _t([int(it["u_scr"].data_ptr()) for it in blockpolar_items], torch.int64),
                "t_nu": _t([int(it["tile_nu"].data_ptr()) for it in blockpolar_items], torch.int64),
                "t_op": _t([int(it["tile_op"].data_ptr()) for it in blockpolar_items], torch.int64),
                "t_diag": _t([int(it["tile_diag"].data_ptr()) for it in blockpolar_items], torch.int64),
                "step_ptrs": _t([int(it["step_dev"].data_ptr()) for it in blockpolar_items], torch.int64),
                "ms": _t([int(it["m"]) for it in blockpolar_items], torch.int32),
                "ns": _t([int(it["n"]) for it in blockpolar_items], torch.int32),
                "bsz": _t([int(it["block_size"]) for it in blockpolar_items], torch.int32),
                "p16": _t([1 if it["p"].dtype == torch.float16 else 0 for it in blockpolar_items], torch.int32),
                "nss": _t([int(it["ns_steps"]) for it in blockpolar_items], torch.int32),
                "quin": _t([1 if it["is_quintic"] else 0 for it in blockpolar_items], torch.int32),
                "nest": _t([1 if it["nesterov"] else 0 for it in blockpolar_items], torch.int32),
                "cad": _t([int(it["ns_cadence"]) for it in blockpolar_items], torch.int32),
                "hbox": _t([int(it["has_box"]) for it in blockpolar_items], torch.int32),
                "beta": _t([float(it["beta"]) for it in blockpolar_items], torch.float32),
                "omb": _t([float(it["one_m_beta"]) for it in blockpolar_items], torch.float32),
                "blo": _t([float(it["box_lo"]) for it in blockpolar_items], torch.float32),
                "bhi": _t([float(it["box_hi"]) for it in blockpolar_items], torch.float32),
                "eps": _t([float(it["eps"]) for it in blockpolar_items], torch.float64),
                "ffl": _t([float(it["frob_floor"]) for it in blockpolar_items], torch.float64),
                "gg": _t([float(it["guard_gamma"]) for it in blockpolar_items], torch.float64),
            }

        cum_c = [0]
        for dst, _ in commit_pairs:
            cum_c.append(cum_c[-1] + int(dst.numel()))
        out["commit"] = {
            "dst": _t([int(dst.data_ptr()) for dst, _ in commit_pairs], torch.int64),
            "src": _t([int(src.data_ptr()) for _, src in commit_pairs], torch.int64),
            "cum": _t(cum_c, torch.int64),
            "fp16": _t([1 if dst.dtype == torch.float16 else 0 for dst, _ in commit_pairs], torch.int32),
            "active_step_ptrs": _t([int(t.data_ptr()) for t in active_step_tensors], torch.int64),
            "total": int(cum_c[-1]),
            "dst_tensors": [dst for dst, _ in commit_pairs],
        }
        return out

    def _step_transactional_ref(
        self,
        active_records: list[dict[str, Any]],
        state: dict[torch.Tensor, dict[str, Any]],
        single_cuda_dev: torch.device | None,
    ) -> dict[str, Any]:
        """Exact two-phase atomic PyTorch reference step (0 live/state mutations on abort!)."""
        # Flush any ahead CUDA device steps for active records before reading cur_step
        for rec in active_records:
            st = rec["st"]
            if isinstance(st, _DispatcherParamState):
                self._flush_single_param_step(rec["p"], st)

        dummy_opt = opt67.ChordATGOptim(
            [{"params": [torch.zeros(1)], "kind": "scalar_softsign", "lr": 1e-3}],
            mode="O6",
        )
        all_ok = True
        step_restarts = 0
        f32_max = float(torch.finfo(torch.float32).max)
        # staged tuples: (p, st_existing, next_step, p_prop_val, mom_prop_val, dev)
        staged: list[tuple[torch.Tensor, dict[str, Any] | None, int, torch.Tensor, torch.Tensor, torch.device]] = []

        for rec in active_records:
            norm_g = rec["group"]
            p = rec["p"]
            g_raw = rec["g_raw"]
            st_ex = rec["st"]
            mom_shape = rec["mom_shape"]
            pdev = rec["dev"]

            kind = str(norm_g["kind"])
            lr = float(norm_g["lr"])
            wd = float(norm_g["weight_decay"])
            beta = float(norm_g["beta"])
            one_m_beta = 1.0 - beta
            eps = float(norm_g["eps"])
            ns_steps = int(norm_g["ns_steps"])
            ns_order = str(norm_g["ns_order"])
            nesterov = bool(norm_g["nesterov"])
            rms_floor = float(norm_g["rms_floor"])
            guard_gamma = float(norm_g["guard_gamma"])
            ns_cadence = int(norm_g["ns_cadence"])
            rect_block_size = norm_g["rect_block_size"]
            bp_method = str(norm_g["block_polar_method"])
            has_box, box_lo, box_hi = _inward_bounds_tuple(norm_g["box_bounds"], p.dtype)
            wd_mul = 1.0 - lr * wd
            apply_wd = wd != 0.0

            # Read-only momentum snapshot (NEVER mutates `state` before Phase 2 commit!)
            if st_ex is None or len(st_ex) == 0:
                cur_step = 0
                with torch.inference_mode(False):
                    mom_read = torch.zeros(mom_shape, device=pdev, dtype=torch.float32)
                mom_orig_fin = True
            else:
                cur_step = int(dict.__getitem__(st_ex, "step"))
                mom_orig = dict.__getitem__(st_ex, "momentum")
                mom_orig_fin = bool(torch.isfinite(mom_orig).all().item()) if mom_orig.numel() > 0 else True
                if mom_orig.is_contiguous() and mom_orig.dtype == torch.float32 and _canon_dev(mom_orig.device) == pdev:
                    mom_read = mom_orig
                else:
                    with torch.inference_mode(False):
                        mom_read = mom_orig.detach().to(device=pdev, dtype=torch.float32).contiguous()

            p_old = p.detach()
            g_f = g_raw.detach().resolve_conj().resolve_neg().float()
            on_cad = (ns_cadence <= 1) or ((cur_step % ns_cadence) == 0)

            if p.numel() == 0:
                with torch.inference_mode(False):
                    staged.append((p, st_ex, cur_step + 1, p_old.clone(), mom_read.clone(), pdev))
                continue

            g_ok = True
            with opt67._autocast_disabled(pdev):
                if kind == "clos3_block":
                    k = int(p.size(-1))
                    n_blk = int(p.numel() // (k * k))
                    frob_floor = float(k) * rms_floor if rms_floor > 0.0 else 0.0
                    step_scale = lr * math.sqrt(float(k)) * float(norm_g["polar_lr_scale"])
                    g_blk = g_f.reshape(n_blk, k, k)
                    g_s = g_blk * one_m_beta
                    mom_new = mom_read.reshape(n_blk, k, k) * beta + g_s
                    g_eff = mom_new * beta + g_s if nesterov else mom_new
                    deltas, _, _, d_rst, g_ok_t = dummy_opt._guarded_matrix_direction(
                        g_blk, g_eff, ns_steps, ns_order, eps, frob_floor, guard_gamma,
                        step_scale=step_scale, fast_mode=False, on_cadence=on_cad,
                    )
                    step_restarts += int(d_rst.item())
                    g_ok = bool(g_ok_t.item())
                    delta_t = deltas

                elif kind in ("vocab_row", "head_row", "tied_vocab_row", "pos_row"):
                    d_row = int(p.size(-1))
                    n_rows = int(p.numel() // d_row)
                    sqrt_d = math.sqrt(float(d_row))
                    b_in = lr * float(norm_g["emb_lr_scale"])
                    b_out = lr * float(norm_g["head_logit_scale"])
                    if kind in ("vocab_row", "pos_row"):
                        r_star = b_in * sqrt_d
                    elif kind == "head_row":
                        r_star = b_out / sqrt_d
                    else:
                        r_star = min(b_in * sqrt_d, b_out / sqrt_d)
                    frob_floor = sqrt_d * rms_floor if rms_floor > 0.0 else 0.0
                    g_r = g_f.reshape(n_rows, d_row)
                    g_s = g_r * one_m_beta
                    mom_new = mom_read.reshape(n_rows, d_row) * beta + g_s
                    g_eff = mom_new * beta + g_s if nesterov else mom_new
                    deltas, _, _, _, d_rst, g_ok_t = dummy_opt._guarded_vector_direction(
                        g_r, g_eff, eps, frob_floor, guard_gamma, step_scale=r_star, fast_mode=False,
                    )
                    step_restarts += int(d_rst.item())
                    g_ok = bool(g_ok_t.item())
                    delta_t = deltas

                elif kind == "filter_dw":
                    c_out = int(p.size(0))
                    q_taps = int(p.numel() // c_out)
                    sqrt_q = math.sqrt(float(q_taps))
                    r_star = (lr * float(norm_g["dw_lr_scale"])) / sqrt_q
                    frob_floor = sqrt_q * rms_floor if rms_floor > 0.0 else 0.0
                    g_r = g_f.reshape(c_out, q_taps)
                    g_s = g_r * one_m_beta
                    mom_new = mom_read.reshape(c_out, q_taps) * beta + g_s
                    g_eff = mom_new * beta + g_s if nesterov else mom_new
                    deltas, _, _, _, d_rst, g_ok_t = dummy_opt._guarded_vector_direction(
                        g_r, g_eff, eps, frob_floor, guard_gamma, step_scale=r_star, fast_mode=False,
                    )
                    step_restarts += int(d_rst.item())
                    g_ok = bool(g_ok_t.item())
                    delta_t = deltas

                elif kind == "scalar_softsign":
                    step_scale = lr * float(norm_g["scalar_lr_scale"])
                    ss_floor = float(norm_g["scalar_softsign_floor"])
                    g_s = g_f * one_m_beta
                    mom_new = mom_read * beta + g_s
                    g_eff = mom_new * beta + g_s if nesterov else mom_new
                    u_cand_d = opt67.soft_sign_capped(g_eff.double(), ss_floor)
                    delta_cand_f = (u_cand_d * step_scale).clamp(-f32_max, f32_max).float()
                    if guard_gamma > 0.0:
                        g_d = g_f.double()
                        u64 = 2.0 ** -53
                        sub64 = math.nextafter(0.0, 1.0)
                        ug_d = opt67.soft_sign_capped(g_d, ss_floor)
                        dg_d = ug_d * step_scale
                        lhs_ub = (guard_gamma * (g_d * (dg_d if step_scale > 0.0 else ug_d)).abs()) * (1.0 + 16.0 * u64) + 4.0 * sub64
                        rhs_in = delta_cand_f.double() if step_scale > 0.0 else u_cand_d.float().double()
                        rhs_lb = (g_d * rhs_in) - 4.0 * u64 * (g_d * rhs_in).abs() - 4.0 * sub64
                        bad = torch.isfinite(g_d) & (g_d != 0.0) & (
                            (~torch.isfinite(rhs_in)) | (~torch.isfinite(rhs_lb)) | (~torch.isfinite(lhs_ub)) | (rhs_lb < lhs_ub)
                        )
                        step_restarts += int(bad.sum().item())
                        dg_f = dg_d.clamp(-f32_max, f32_max).float()
                        fb_in = dg_f.double() if step_scale > 0.0 else ug_d.float().double()
                        rhs_fb = (g_d * fb_in) - 4.0 * u64 * (g_d * fb_in).abs() - 4.0 * sub64
                        fb_ok = (~(torch.isfinite(g_d) & (g_d != 0.0))) | (
                            torch.isfinite(fb_in) & torch.isfinite(rhs_fb) & torch.isfinite(lhs_ub) & (rhs_fb >= lhs_ub)
                        )
                        g_ok = bool(((~bad) | fb_ok).all().item())
                        delta_t = torch.where(bad, dg_f, delta_cand_f)
                    else:
                        delta_t = delta_cand_f

                elif kind == "rect_matrix":
                    m_dim = int(p.size(0))
                    n_dim = int(p.numel() // m_dim)
                    frob_floor = math.sqrt(float(m_dim * n_dim)) * rms_floor if rms_floor > 0.0 else 0.0
                    step_scale = lr * math.sqrt(float(m_dim) / float(n_dim)) * float(norm_g["rect_lr_scale"])
                    g_mat = g_f.reshape(m_dim, n_dim)
                    g_s = g_mat * one_m_beta
                    mom_new = mom_read.reshape(m_dim, n_dim) * beta + g_s
                    g_eff = mom_new * beta + g_s if nesterov else mom_new

                    use_ns_blockpolar = (
                        bp_method == "ns"
                        and rect_block_size is not None
                        and (m_dim % int(rect_block_size) == 0)
                        and (n_dim % int(rect_block_size) == 0)
                        and (m_dim > int(rect_block_size) or n_dim > int(rect_block_size))
                    )
                    if not use_ns_blockpolar:
                        # Exact ChordATGOptim reference: method="svd" (with or without rect_block_size)
                        # OR method="ns" non-divisible / single-tile / rect_block_size=None (-> full rect_newton_schulz!)
                        eff_rbs = rect_block_size if bp_method == "svd" else None
                        deltas, _, _, d_rst, g_ok_t = dummy_opt._guarded_matrix_direction(
                            g_mat.unsqueeze(0), g_eff.unsqueeze(0),
                            ns_steps, ns_order, eps, frob_floor, guard_gamma,
                            step_scale=step_scale, fast_mode=False,
                            rect_block_size=eff_rbs, on_cadence=on_cad,
                        )
                        step_restarts += int(d_rst.item())
                        g_ok = bool(g_ok_t.item())
                        delta_t = deltas[0]
                    else:
                        b_sz = int(rect_block_size)
                        if not (torch.isfinite(g_mat).all() and torch.isfinite(mom_new).all() and torch.isfinite(g_eff).all() and torch.isfinite(p_old).all()):
                            all_ok = False
                            continue
                        def _bp_ns_polar(mat_t: torch.Tensor, order_s: str, eps_v: float) -> torch.Tensor:
                            if b_sz in (16, 32, 64):
                                u_r, _ = blockpolar_ns_cpu_ref(mat_t, b_sz, steps=ns_steps, order=order_s, eps=eps_v)
                                return u_r
                            u_r, _ = opt67.rect_blockwise_nuclear_l2_polar(
                                mat_t, block_size=b_sz, steps=ns_steps, order=order_s, eps=eps_v,
                                method="ns", exact_tiebreak=True,
                            )
                            return u_r

                        if on_cad:
                            u_cand = _bp_ns_polar(g_eff, ns_order, eps)
                        else:
                            u_cand, _ = opt67.rect_frob_normalize(g_eff, eps=eps, exact_tiebreak=True)

                        _, frob_ed, _, _, _, _, _ = opt67._safe_frob_norm_full(g_eff.reshape(1, -1), eps=0.0, exact_tiebreak=False)
                        _, frob_gd, safe_sg_d, _, _, nz_g, _ = opt67._safe_frob_norm_full(g_mat.reshape(1, -1), eps=0.0, exact_tiebreak=True)
                        h_eff_d = opt67._rms_trust_f64(frob_ed, frob_floor)
                        h_g_d = opt67._rms_trust_f64(frob_gd, frob_floor)
                        if guard_gamma > 0.0 or frob_floor > 0.0:
                            h_eff_d = torch.minimum(h_eff_d, h_g_d).clamp_min(0.0)
                        eff_cand_f = float(min(f32_max, float(h_eff_d[0].item()) * step_scale))
                        delta_t = u_cand * eff_cand_f

                        if guard_gamma > 0.0 and bool(nz_g[0].item()):
                            u64 = 2.0 ** -53
                            sub64 = math.nextafter(0.0, 1.0)
                            d_elem = float(m_dim * n_dim)
                            safe_sg = float(safe_sg_d[0].item())
                            g_flat_d = g_mat.reshape(-1).double()
                            g_sc_d = g_flat_d / safe_sg
                            nnz_g = int((g_flat_d != 0.0).sum().item())
                            frob_sg = float(frob_gd[0].item()) / safe_sg
                            frob_sg_ub = 1.0 if nnz_g <= 1 else frob_sg * (1.0 + (d_elem + 16.0) * u64)
                            frob_gd_ub = safe_sg if nnz_g <= 1 else (frob_sg_ub * safe_sg) * (1.0 + 4.0 * u64)
                            h_g_ub = min(1.0, max(0.0, (frob_gd_ub / frob_floor) * (1.0 + 4.0 * u64))) if frob_floor > 0.0 else 1.0
                            eff_g_ub = (h_g_ub * step_scale) * (1.0 + 8.0 * u64) + 4.0 * sub64
                            lhs_ub = (guard_gamma * (eff_g_ub if step_scale > 0.0 else h_g_ub) * frob_sg_ub) * (1.0 + 16.0 * u64) + 4.0 * sub64

                            def _chk_bp(d_cand: torch.Tensor, u_t: torch.Tensor, h_val: float) -> bool:
                                term = d_cand.reshape(-1).double() if step_scale > 0.0 else u_t.reshape(-1).double()
                                prod = g_sc_d * term
                                ip_v = float(prod.sum().item())
                                abs_v = float(prod.abs().sum().item())
                                ip_lb = ip_v - (d_elem + 16.0) * u64 * abs_v - 4.0 * (d_elem + 2.0) * sub64
                                if step_scale <= 0.0:
                                    h_fd = float(torch.tensor(h_val, dtype=torch.float32).item())
                                    rhs_lb = h_fd * ip_lb - 4.0 * u64 * abs(h_fd * ip_lb) - 4.0 * sub64
                                else:
                                    rhs_lb = ip_lb
                                return (h_val >= 0.0) and math.isfinite(rhs_lb) and math.isfinite(lhs_ub) and (rhs_lb >= lhs_ub)

                            if not _chk_bp(delta_t, u_cand, float(h_eff_d[0].item())):
                                step_restarts += 1
                                eff_g_f = float(min(f32_max, float(h_g_d[0].item()) * step_scale))
                                fb_ok = False
                                if on_cad:
                                    u_fb = _bp_ns_polar(g_mat, "cubic", 0.0)
                                    d_fb = u_fb * eff_g_f
                                    fb_ok = _chk_bp(d_fb, u_fb, float(h_g_d[0].item()))
                                    if fb_ok:
                                        delta_t = d_fb
                                if not fb_ok:
                                    u_fn, _ = opt67.rect_frob_normalize(g_mat, eps=0.0, exact_tiebreak=True)
                                    d_fn = u_fn * eff_g_f
                                    g_ok = _chk_bp(d_fn, u_fn, float(h_g_d[0].item()))
                                    delta_t = d_fn
                else:
                    raise ValueError(f"Unsupported param group kind: {kind!r}")

                p_f = p_old.float()
                if apply_wd:
                    p_f = p_f * wd_mul
                p_f = p_f - delta_t.reshape_as(p_f)
                if has_box:
                    p_f = p_f.clamp(box_lo, box_hi)
                p_prop_val = p_f.to(p_old.dtype)
                mom_prop_val = mom_new.reshape(mom_shape).contiguous()

                ok_i = bool(
                    g_ok
                    and mom_orig_fin
                    and torch.isfinite(p_old).all().item()
                    and torch.isfinite(g_f).all().item()
                    and torch.isfinite(mom_read).all().item()
                    and torch.isfinite(mom_prop_val).all().item()
                    and torch.isfinite(p_prop_val).all().item()
                )
                if not ok_i:
                    all_ok = False
                else:
                    staged.append((p, st_ex, cur_step + 1, p_prop_val, mom_prop_val, pdev))

        # ---- Phase 2: Atomic All-or-Nothing Commit (ZERO mutations if `not all_ok`!) ----
        if all_ok:
            for p, st_ex, next_step, p_prop_val, mom_prop_val, pdev in staged:
                p.copy_(p_prop_val)
                mom_can_reuse = (
                    st_ex is not None
                    and len(st_ex) > 0
                    and dict.__getitem__(st_ex, "momentum").is_contiguous()
                    and dict.__getitem__(st_ex, "momentum").dtype == torch.float32
                    and _canon_dev(dict.__getitem__(st_ex, "momentum").device) == pdev
                )
                need_wrap = (
                    st_ex is None
                    or len(st_ex) == 0
                    or (not isinstance(st_ex, _DispatcherParamState))
                    or object.__getattribute__(st_ex, "_owner_ref")() is not self
                )
                if mom_can_reuse:
                    mom_live = dict.__getitem__(st_ex, "momentum")
                    mom_live.copy_(mom_prop_val)
                    if need_wrap:
                        state[p] = _DispatcherParamState(self, p, {"step": int(next_step), "momentum": mom_live})
                    else:
                        dict.__setitem__(st_ex, "step", int(next_step))
                else:
                    with torch.inference_mode(False):
                        mom_live = mom_prop_val.detach().clone().contiguous()
                    state[p] = _DispatcherParamState(self, p, {"step": int(next_step), "momentum": mom_live})
                if pdev.type == "cuda":
                    self._get_param_step_dev(p, init_val=next_step).fill_(int(next_step))
                    self._param_step_host_override.discard(id(p))

            if single_cuda_dev is not None:
                ctrs = self._get_counters(single_cuda_dev)
                ctrs["global_step"].add_(1)
                if step_restarts > 0:
                    ctrs["live_restarts"].add_(step_restarts)
            else:
                self._cpu_committed_step += 1
                self._cpu_live_restarts += step_restarts
        else:
            if single_cuda_dev is not None:
                self._get_counters(single_cuda_dev)["nonfinite_skips"].add_(1)
            else:
                self._cpu_nonfinite_skips += 1

        return {
            "cuda_launches": 0,
            "h2d_async_copies": 0,
            "descriptor_rebuilds": 0,
            "host_syncs": 1 if single_cuda_dev is not None else 0,
            "backend": "torch_ref" if single_cuda_dev is not None else "cpu_ref",
            "committed": all_ok,
            "step_restarts": step_restarts if all_ok else 0,
        }


# ---- Deliverable 2: Fused 1-Pass Clos3Linear Autograd Function ----

# Token threshold separating our 1-pass SMEM-fused SM 7.5 CUDA kernel (optimal for small-M
# decode / micro-batch where kernel-launch overhead dominates) from zero-atomic cuBLAS
# Tensor-Core batched GEMMs (optimal for large-M training where FP16 Tensor Cores deliver 65 TFLOPS).
FUSED_CLOS3_SMEM_MAX_TOKENS: int = 64


def _validate_clos3_inputs(
    x: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    bias: torch.Tensor | None,
    in_features: int,
    out_features: int,
) -> tuple[int, int, int, int]:
    """Validate all Clos3Linear tensor shapes, dtypes, and aspect ratios BEFORE CUDA or CPU execution."""
    for name, ten in (("x", x), ("b1", b1), ("b2", b2), ("b3", b3)):
        if (not isinstance(ten, torch.Tensor)) or (not ten.is_floating_point()):
            raise ValueError(f"Clos3Linear requires floating-point tensor for {name}, got {getattr(ten, 'dtype', type(ten))}")
    if b1.ndim != 4 or b2.ndim != 4 or b3.ndim != 4:
        raise ValueError(
            f"Clos3Linear requires 4D weights b1/b2/b3, got shapes {tuple(b1.shape)}, {tuple(b2.shape)}, {tuple(b3.shape)}"
        )
    m, b, a, a2 = int(b1.size(0)), int(b1.size(1)), int(b1.size(2)), int(b1.size(3))
    if m <= 0 or b <= 0 or a <= 0 or a2 != a:
        raise ValueError(f"Invalid b1 shape {tuple(b1.shape)} (expected [m, b, a, a] with positive dims)")
    if tuple(b2.shape) != (m, a, b, b):
        raise ValueError(f"b2 shape {tuple(b2.shape)} != expected {(m, a, b, b)}")
    if tuple(b3.shape) != (m, b, a, a):
        raise ValueError(f"b3 shape {tuple(b3.shape)} != expected {(m, b, a, a)}")
    if isinstance(in_features, bool) or (not isinstance(in_features, int)) or in_features <= 0:
        raise ValueError(f"in_features must be int > 0, got {in_features!r}")
    if isinstance(out_features, bool) or (not isinstance(out_features, int)) or out_features <= 0:
        raise ValueError(f"out_features must be int > 0, got {out_features!r}")
    if x.ndim < 2 or int(x.size(-1)) != in_features:
        raise ValueError(f"x must have ndim >= 2 and last dim == in_features ({in_features}), got shape {tuple(x.shape)}")
    d = a * b
    if (in_features % d != 0) or (out_features % d != 0):
        raise ValueError(f"in_features ({in_features}) and out_features ({out_features}) must be multiples of a*b={d}")
    in_copies = in_features // d
    out_copies = out_features // d
    if not ((in_copies == 1 and out_copies == m) or (in_copies == m and out_copies == 1)):
        raise ValueError(
            f"Clos3 aspect ratio mismatch: in_copies={in_copies}, out_copies={out_copies}, m={m}"
        )
    if bias is not None:
        if (not isinstance(bias, torch.Tensor)) or (not bias.is_floating_point()):
            raise ValueError(f"Clos3Linear bias must be floating-point Tensor, got {getattr(bias, 'dtype', type(bias))}")
        if bias.ndim != 1 or int(bias.size(0)) != out_features:
            raise ValueError(f"Clos3Linear bias shape {tuple(bias.shape)} != expected ({out_features},)")
    return m, b, a, d


def _clos3_ref_fwd(
    x: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    bias: torch.Tensor | None,
    in_features: int,
    out_features: int,
) -> torch.Tensor:
    b = int(b1.size(1))
    a = int(b1.size(2))
    y = x.reshape(-1, in_features // (a * b), b, a).permute(1, 2, 0, 3)
    y = y @ b1.mT
    y = (y.transpose(1, 3) @ b2.mT).transpose(1, 3)
    y = y @ b3.mT
    if in_features > out_features:
        y = y.sum(0, keepdim=True)
    out = y.permute(2, 0, 1, 3).reshape(*x.shape[:-1], out_features)
    if bias is not None:
        out = out + bias
    return out


class FusedClos3LinearFn(torch.autograd.Function):
    """Exact differentiable 1-pass SMEM-fused `Clos3Linear` (0 intermediate HBM writes, AMP-safe)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        b1: torch.Tensor,
        b2: torch.Tensor,
        b3: torch.Tensor,
        bias: torch.Tensor | None,
        in_features: int,
        out_features: int,
        use_cuda_ext: bool,
        strict_cuda: bool,
    ):
        _m, b, a, d = _validate_clos3_inputs(x, b1, b2, b3, bias, in_features, out_features)
        dev_type = x.device.type
        amp_enabled, amp_dtype = _get_autocast_state(dev_type)
        max_leg = max(b * a * a, a * b * b)
        can_smem = (max_leg * 4 + 4 * d * 4) <= 48000

        same_dev = (
            x.is_cuda
            and _canon_dev(b1.device) == _canon_dev(x.device)
            and _canon_dev(b2.device) == _canon_dev(x.device)
            and _canon_dev(b3.device) == _canon_dev(x.device)
            and (bias is None or _canon_dev(bias.device) == _canon_dev(x.device))
        )
        if not amp_enabled:
            cuda_dtype_ok = (
                x.dtype in (torch.float32, torch.float16)
                and b1.dtype == x.dtype
                and b2.dtype == x.dtype
                and b3.dtype == x.dtype
                and (bias is None or bias.dtype == x.dtype)
            )
            work_dtype = x.dtype
        elif amp_dtype == torch.float16:
            cuda_dtype_ok = (
                x.dtype in (torch.float32, torch.float16)
                and b1.dtype in (torch.float32, torch.float16)
                and b2.dtype in (torch.float32, torch.float16)
                and b3.dtype in (torch.float32, torch.float16)
                and (bias is None or bias.dtype in (torch.float32, torch.float16))
            )
            work_dtype = torch.float16
        else:
            # BF16 or other AMP dtypes route cleanly through differentiable PyTorch under saved autocast!
            cuda_dtype_ok = False
            work_dtype = amp_dtype

        m_tokens = int(x.numel() // int(in_features)) if int(in_features) > 0 else 0
        use_ext = bool(
            use_cuda_ext
            and can_smem
            and same_dev
            and cuda_dtype_ok
            and (strict_cuda or m_tokens <= FUSED_CLOS3_SMEM_MAX_TOKENS)
        )
        ext = get_fast_cuda_ext(strict=strict_cuda) if use_ext else None
        bias_fused_in_cuda = False
        if ext is not None:
            xc = x.to(work_dtype).resolve_conj().resolve_neg().contiguous()
            b1c = b1.to(work_dtype).resolve_conj().resolve_neg().contiguous()
            b2c = b2.to(work_dtype).resolve_conj().resolve_neg().contiguous()
            b3c = b3.to(work_dtype).resolve_conj().resolve_neg().contiguous()
            if bias is not None and bias.dtype == work_dtype:
                biasc = bias.resolve_conj().resolve_neg().contiguous()
                bias_fused_in_cuda = True
            else:
                biasc = None
            y = ext.fused_clos3_fwd_cuda(xc, b1c, b2c, b3c, biasc, int(in_features), int(out_features))
            if bias is not None and not bias_fused_in_cuda:
                y = y + bias
            ctx.save_for_backward(xc, b1c, b2c, b3c)
            ctx.used_cuda_ext = True
        else:
            y = _clos3_ref_fwd(x, b1, b2, b3, bias, int(in_features), int(out_features))
            ctx.save_for_backward(x, b1, b2, b3)
            ctx.used_cuda_ext = False

        ctx.has_bias = bias is not None
        ctx.bias_fused_in_cuda = bias_fused_in_cuda
        ctx.x_orig_dtype = x.dtype
        ctx.b1_orig_dtype = b1.dtype
        ctx.b2_orig_dtype = b2.dtype
        ctx.b3_orig_dtype = b3.dtype
        ctx.bias_orig_dtype = bias.dtype if bias is not None else b1.dtype
        ctx.amp_enabled = amp_enabled
        ctx.amp_device_type = dev_type
        ctx.amp_dtype = amp_dtype
        ctx.in_features = int(in_features)
        ctx.out_features = int(out_features)
        ctx.strict_cuda = bool(strict_cuda)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, b1, b2, b3 = ctx.saved_tensors
        need_dx, need_db1, need_db2, need_db3, need_dbias = ctx.needs_input_grad[:5]
        need_dbias = bool(need_dbias and ctx.has_bias)

        if ctx.used_cuda_ext:
            ext = get_fast_cuda_ext(strict=ctx.strict_cuda)
            if ext is not None:
                dbias_ext: torch.Tensor | None = None
                cuda_need_dbias = bool(need_dbias and ctx.bias_fused_in_cuda)
                if need_dbias and not ctx.bias_fused_in_cuda:
                    dbias_ext = grad_out.reshape(-1, ctx.out_features).sum(0).to(ctx.bias_orig_dtype)
                dyc = grad_out.to(x.dtype).resolve_conj().resolve_neg().contiguous()
                dx, db1, db2, db3, dbias = ext.fused_clos3_bwd_cuda(
                    x, dyc, b1, b2, b3,
                    ctx.in_features, ctx.out_features,
                    bool(need_dx), bool(need_db1), bool(need_db2), bool(need_db3), cuda_need_dbias,
                )
                return (
                    dx.to(ctx.x_orig_dtype) if need_dx else None,
                    db1.to(ctx.b1_orig_dtype) if need_db1 else None,
                    db2.to(ctx.b2_orig_dtype) if need_db2 else None,
                    db3.to(ctx.b3_orig_dtype) if need_db3 else None,
                    (dbias.to(ctx.bias_orig_dtype) if ctx.bias_fused_in_cuda else dbias_ext) if need_dbias else None,
                    None, None, None, None,
                )

        # Exact autograd recompute fallback restoring saved forward autocast context!
        with torch.enable_grad(), torch.amp.autocast(
            device_type=ctx.amp_device_type,
            dtype=ctx.amp_dtype,
            enabled=ctx.amp_enabled,
        ):
            x_r = x.detach().requires_grad_(bool(need_dx))
            b1_r = b1.detach().requires_grad_(bool(need_db1))
            b2_r = b2.detach().requires_grad_(bool(need_db2))
            b3_r = b3.detach().requires_grad_(bool(need_db3))
            bias_r = (
                torch.zeros(
                    (ctx.out_features,),
                    device=x.device,
                    dtype=ctx.bias_orig_dtype,
                    requires_grad=bool(need_dbias),
                )
                if ctx.has_bias
                else None
            )
            y_r = _clos3_ref_fwd(x_r, b1_r, b2_r, b3_r, bias_r, ctx.in_features, ctx.out_features)
            req_inputs = []
            req_slots = []
            for slot_i, (flag, ten) in enumerate((
                (need_dx, x_r), (need_db1, b1_r), (need_db2, b2_r), (need_db3, b3_r), (need_dbias, bias_r)
            )):
                if flag and ten is not None:
                    req_inputs.append(ten)
                    req_slots.append(slot_i)
            grads_out: list[torch.Tensor | None] = [None, None, None, None, None]
            if req_inputs:
                got = torch.autograd.grad(y_r, req_inputs, grad_out.to(y_r.dtype))
                for slot_i, g_val in zip(req_slots, got):
                    grads_out[slot_i] = g_val
        return (grads_out[0], grads_out[1], grads_out[2], grads_out[3], grads_out[4], None, None, None, None)


def fused_clos3_linear(
    x: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    in_features: int | None = None,
    out_features: int | None = None,
    use_cuda_ext: bool = True,
    strict_cuda: bool = False,
) -> torch.Tensor:
    """Apply fused 1-pass 3-leg `Clos3Linear` projection (`b1, b2, b3[, bias]`)."""
    if (not isinstance(x, torch.Tensor)) or x.ndim < 2:
        raise ValueError(f"Clos3Linear requires x with ndim >= 2, got {getattr(x, 'shape', type(x))}")
    if (not isinstance(b1, torch.Tensor)) or b1.ndim != 4:
        raise ValueError(f"Clos3Linear requires 4D b1, got {getattr(b1, 'shape', type(b1))}")
    in_f = int(x.size(-1)) if in_features is None else in_features
    if out_features is None:
        m = int(b1.size(0))
        d = int(b1.size(1)) * int(b1.size(2))
        if d <= 0:
            raise ValueError(f"Invalid b1 shape {tuple(b1.shape)}")
        out_f = d if (isinstance(in_f, int) and not isinstance(in_f, bool) and in_f > d) else m * d
    else:
        out_f = out_features
    _validate_clos3_inputs(x, b1, b2, b3, bias, in_f, out_f)
    m_tokens = int(x.numel() // int(in_f)) if int(in_f) > 0 else 0
    # For large-M training (M > FUSED_CLOS3_SMEM_MAX_TOKENS) or CPU/non-CUDA calls (when not strict_cuda),
    # execute native zero-atomic cuBLAS Tensor-Core batched GEMMs directly (avoiding FusedClos3LinearFn
    # Python recomputation and scalar CUDA-core backward atomicAdd contention on Turing SM 7.5!).
    if (not strict_cuda) and ((not use_cuda_ext) or (not x.is_cuda) or (m_tokens > FUSED_CLOS3_SMEM_MAX_TOKENS)):
        return _clos3_ref_fwd(x, b1, b2, b3, bias, int(in_f), int(out_f))
    return FusedClos3LinearFn.apply(
        x, b1, b2, b3, bias, int(in_f), int(out_f), bool(use_cuda_ext), bool(strict_cuda)
    )


# ---- Deliverable 3: Coalesced SMEM-Tiled BiExpScan2D Autograd Function ----

class CoalescedBiExpScan2DFn(torch.autograd.Function):
    """Exact differentiable coalesced SMEM-tiled `BiExpScan2D` (0 global transposes)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        rhos_y: torch.Tensor,
        rhos_x: torch.Tensor,
        use_cuda_ext: bool,
        strict_cuda: bool,
    ):
        if (not isinstance(x, torch.Tensor)) or (not x.is_floating_point()):
            raise ValueError(f"coalesced_biexp_scan_2d requires floating-point x, got {getattr(x, 'dtype', type(x))}")
        if x.ndim != 4:
            raise ValueError(f"coalesced_biexp_scan_2d requires 4D [B, C, H, W] input, got shape {tuple(x.shape)}")
        if (not isinstance(rhos_y, torch.Tensor)) or (not rhos_y.is_floating_point()):
            raise ValueError(f"rhos_y must be floating-point Tensor, got {getattr(rhos_y, 'dtype', type(rhos_y))}")
        if (not isinstance(rhos_x, torch.Tensor)) or (not rhos_x.is_floating_point()):
            raise ValueError(f"rhos_x must be floating-point Tensor, got {getattr(rhos_x, 'dtype', type(rhos_x))}")
        if rhos_y.requires_grad or rhos_x.requires_grad:
            raise ValueError(
                "coalesced_biexp_scan_2d treats rhos_y/rhos_x as fixed scan parameters; detach rho tensors (requires_grad=False)"
            )
        c_dim = int(x.size(1))
        if rhos_y.ndim != 1 or int(rhos_y.size(0)) != c_dim or rhos_x.ndim != 1 or int(rhos_x.size(0)) != c_dim:
            raise ValueError(
                f"rhos_y ({tuple(rhos_y.shape)}) and rhos_x ({tuple(rhos_x.shape)}) must be 1D of length C={c_dim}"
            )

        in_dtype = x.dtype
        work_dtype = torch.float64 if in_dtype == torch.float64 else torch.float32
        ry = rhos_y.detach().to(device=x.device, dtype=work_dtype)
        rx = rhos_x.detach().to(device=x.device, dtype=work_dtype)
        vis67._validate_rhos_work(ry, "rhos_y")
        vis67._validate_rhos_work(rx, "rhos_x")

        if x.numel() == 0:
            ctx.save_for_backward(ry, rx)
            ctx.used_cuda_ext = False
            ctx.in_dtype = in_dtype
            ctx.strict_cuda = bool(strict_cuda)
            return torch.empty_like(x)

        xf = x.to(work_dtype)
        use_ext = bool(use_cuda_ext and work_dtype == torch.float32 and xf.is_cuda)
        ext = get_fast_cuda_ext(strict=strict_cuda) if use_ext else None
        if ext is not None:
            xc = xf.resolve_conj().resolve_neg().contiguous()
            ryc = ry.resolve_conj().resolve_neg().contiguous()
            rxc = rx.resolve_conj().resolve_neg().contiguous()
            y = ext.biexp2d_coalesced_cuda(xc, ryc, rxc, False)
            ctx.save_for_backward(ryc, rxc)
            ctx.used_cuda_ext = True
        else:
            h_out = vis67.biexp_1d_ref(xf, rx, transpose=False)
            y = vis67.biexp_1d_ref(h_out.transpose(-1, -2).contiguous(), ry, transpose=False).transpose(-1, -2).contiguous()
            ctx.save_for_backward(ry, rx)
            ctx.used_cuda_ext = False

        ctx.in_dtype = in_dtype
        ctx.strict_cuda = bool(strict_cuda)
        return y.to(in_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ry, rx = ctx.saved_tensors
        if grad_out.numel() == 0:
            return torch.empty_like(grad_out, dtype=ctx.in_dtype), None, None, None, None

        gf = grad_out.to(ry.dtype)
        if ctx.used_cuda_ext:
            ext = get_fast_cuda_ext(strict=ctx.strict_cuda)
            if ext is not None:
                gfc = gf.resolve_conj().resolve_neg().contiguous()
                gh = ext.biexp2d_coalesced_cuda(gfc, ry, rx, True)
                return gh.to(ctx.in_dtype), None, None, None, None

        map_fin = torch.isfinite(gf).all(dim=(-2, -1), keepdim=True)
        g_scale = gf.abs().amax(dim=(-2, -1), keepdim=True)
        if gf.dtype == torch.float32 and bool((map_fin & (g_scale > 1.0e30)).any().item()):
            # Exact FP64 adjoint on >1e30 maps (preserves representable FLT_MAX gradients without overflow!)
            gf64 = gf.double()
            gv64 = vis67.biexp_1d_ref(gf64.transpose(-1, -2).contiguous(), ry.double(), transpose=True).transpose(-1, -2).contiguous()
            gh = vis67.biexp_1d_ref(gv64, rx.double(), transpose=True).to(gf.dtype)
            return gh.to(ctx.in_dtype), None, None, None, None

        use_sc = map_fin & (g_scale > 0.0)
        eff_sc = torch.where(use_sc, g_scale, torch.ones_like(g_scale))
        gf_s = torch.where(use_sc, gf / eff_sc, gf)
        gv_s = vis67.biexp_1d_ref(gf_s.transpose(-1, -2).contiguous(), ry, transpose=True).transpose(-1, -2).contiguous()
        gh_s = vis67.biexp_1d_ref(gv_s, rx, transpose=True)
        gh = torch.where(use_sc, gh_s * eff_sc, gh_s)
        return gh.to(ctx.in_dtype), None, None, None, None


def coalesced_biexp_scan_2d(
    x: torch.Tensor,
    rhos_y: torch.Tensor,
    rhos_x: torch.Tensor,
    *,
    use_cuda_ext: bool = True,
    strict_cuda: bool = False,
) -> torch.Tensor:
    """Apply coalesced SMEM-tiled `NormalizedBiExpScan2D` (`A_H(rho_y) kron A_W(rho_x)`)."""
    return CoalescedBiExpScan2DFn.apply(x, rhos_y, rhos_x, bool(use_cuda_ext), bool(strict_cuda))


# ============================================================================
# SECTION 5: Comprehensive Self-Test (Offline SM 7.5 + CPU Parity + Gradcheck + CUDA)
# ============================================================================

def _expect_raises(exc_types, fn, label: str) -> None:
    try:
        fn()
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} for {label}, but no exception was raised")


def _self_test_batched_atg_cpu() -> dict[str, Any]:
    """Verify exact CPU parity of `BatchedATGStepDispatcher` vs `ChordATGOptim` across
    all 5 kernel families, default scales, sparse cadence, BlockPolar SVD vs NS,
    complete transactional atomicity, and strict config/shape validation (B1-B4, B6, B8).
    """
    torch.manual_seed(202607)

    # 1. Exact parity on clos3 (K=8 & K=16, ns_cadence=4), vocab_row, head_row (default scales!),
    #    filter_dw, scalar_softsign (+ box bounds), and default rect_matrix (SVD + rect_block_size=None)
    p_c8 = nn.Parameter(torch.randn(2, 8, 8, 8) * 0.2)
    p_c16 = nn.Parameter(torch.randn(1, 16, 16, 16) * 0.15)
    p_emb = nn.Parameter(torch.randn(32, 64) * 0.1)
    p_head = nn.Parameter(torch.randn(32, 64) * 0.1)
    p_dw = nn.Parameter(torch.randn(32, 1, 4) * 0.2)
    p_box = nn.Parameter(torch.linspace(-1.5, 1.5, 16))
    p_rect_none = nn.Parameter(torch.randn(24, 16) * 0.2)
    p_rect_svd = nn.Parameter(torch.randn(64, 64) * 0.2)
    p_rect_nondiv = nn.Parameter(torch.randn(128, 48) * 0.15)
    params_a = [p_c8, p_c16, p_emb, p_head, p_dw, p_box, p_rect_none, p_rect_svd, p_rect_nondiv]
    params_b = [nn.Parameter(p.detach().clone()) for p in params_a]

    def _make_groups(ps):
        # Intentionally omit scale overrides on vocab_row/head_row/filter_dw/rect_matrix/scalar_softsign
        # to verify 100% default-scale parity with ChordATGOptim (B8)!
        return [
            {"params": [ps[0], ps[1]], "kind": "clos3_block", "lr": 1e-2, "weight_decay": 0.05,
             "beta": 0.9, "eps": 1e-12, "ns_steps": 5, "ns_order": "cubic", "nesterov": True,
             "rms_floor": 1e-3, "guard_gamma": 0.05, "ns_cadence": 4},
            {"params": [ps[2]], "kind": "vocab_row", "lr": 1e-3, "weight_decay": 0.01,
             "beta": 0.9, "eps": 1e-12, "nesterov": True, "rms_floor": 1e-3, "guard_gamma": 0.05},
            {"params": [ps[3]], "kind": "head_row", "lr": 1e-3, "weight_decay": 0.01,
             "beta": 0.9, "eps": 1e-12, "nesterov": True, "rms_floor": 1e-3, "guard_gamma": 0.05},
            {"params": [ps[4]], "kind": "filter_dw", "lr": 1e-3, "weight_decay": 0.0,
             "beta": 0.9, "eps": 1e-12, "nesterov": True, "rms_floor": 1e-3, "guard_gamma": 0.05},
            {"params": [ps[5]], "kind": "scalar_softsign", "lr": 5e-2, "weight_decay": 0.0,
             "beta": 0.9, "eps": 1e-12, "nesterov": True, "guard_gamma": 0.05,
             "box_bounds": (-1.0, 1.0)},
            {"params": [ps[6]], "kind": "rect_matrix", "lr": 1e-3, "weight_decay": 0.01,
             "beta": 0.9, "eps": 1e-12, "ns_steps": 5, "nesterov": True, "guard_gamma": 0.05},
            {"params": [ps[7]], "kind": "rect_matrix", "lr": 1e-3, "weight_decay": 0.01,
             "beta": 0.9, "eps": 1e-12, "ns_steps": 5, "nesterov": True, "guard_gamma": 0.05,
             "rect_block_size": 32},
            {"params": [ps[8]], "kind": "rect_matrix", "lr": 1e-3, "weight_decay": 0.01,
             "beta": 0.9, "eps": 1e-12, "ns_steps": 5, "nesterov": True, "guard_gamma": 0.05,
             "rect_block_size": 64},
        ]

    opt_ref = opt67.ChordATGOptim(_make_groups(params_a), mode="O6")
    groups_b = _make_groups(params_b)
    state_b: dict[torch.Tensor, dict[str, Any]] = {}
    disp = BatchedATGStepDispatcher(use_cuda_ext=False)

    max_diff_all = 0.0
    for step_i in range(6):
        sign = -1.0 if step_i == 3 else 1.0
        for idx, (pa, pb) in enumerate(zip(params_a, params_b)):
            if step_i == 0 and idx == 7:
                # Astra B2 rank-deficient reproducer: g[0,0]=1, g[1,1]=1e-4!
                g = torch.zeros_like(pa)
                g[0, 0] = 1.0
                g[1, 1] = 1e-4
            else:
                g = torch.randn_like(pa) * (0.3 * sign)
            pa.grad = g.clone()
            pb.grad = g.clone()
        opt_ref.step()
        disp.step(groups_b, state_b)
        for pa, pb in zip(params_a, params_b):
            max_diff_all = max(max_diff_all, float((pa - pb).abs().max().item()))
    if max_diff_all > 1e-6:
        raise AssertionError(f"BatchedATGStepDispatcher CPU parity drift vs ChordATGOptim: {max_diff_all}")
    if float(params_b[5].min().item()) < -1.0 or float(params_b[5].max().item()) > 1.0:
        raise AssertionError("Hard box bounds violated on scalar_softsign")
    tel = disp.get_telemetry()
    if tel["committed_step"] != 6 or tel["live_restarts"] <= 0:
        raise AssertionError(f"Expected committed_step=6 and >0 O6 restarts, got {tel}")

    # Verify _DispatcherParamState serializes cleanly as plain dict
    copied_st = copy.deepcopy(state_b[params_b[0]])
    if type(copied_st) is not dict or copied_st["step"] != 6:
        raise AssertionError(f"_DispatcherParamState deepcopy failed: {type(copied_st)}, step={copied_st.get('step')}")

    # 2. B3: Sparse grad arrivals with ns_cadence=4 (per-param committed step counter parity!)
    s1_a = nn.Parameter(torch.randn(1, 8, 8, 8) * 0.2)
    s2_a = nn.Parameter(torch.randn(1, 8, 8, 8) * 0.2)
    s1_b = nn.Parameter(s1_a.detach().clone())
    s2_b = nn.Parameter(s2_a.detach().clone())
    sp_grp_a = [{"params": [s1_a, s2_a], "kind": "clos3_block", "lr": 1e-2, "weight_decay": 0.0,
                 "beta": 0.9, "eps": 1e-12, "ns_steps": 5, "ns_cadence": 4, "guard_gamma": 0.05}]
    sp_grp_b = [{"params": [s1_b, s2_b], "kind": "clos3_block", "lr": 1e-2, "weight_decay": 0.0,
                 "beta": 0.9, "eps": 1e-12, "ns_steps": 5, "ns_cadence": 4, "guard_gamma": 0.05}]
    opt_sp = opt67.ChordATGOptim(sp_grp_a, mode="O6")
    disp_sp = BatchedATGStepDispatcher(use_cuda_ext=False)
    st_sp: dict[torch.Tensor, dict[str, Any]] = {}
    sparse_sched = [(True, False), (True, True), (False, True), (True, True), (True, False), (True, True)]
    max_sparse_diff = 0.0
    for step_i, (has1, has2) in enumerate(sparse_sched):
        g1 = torch.randn_like(s1_a) * (0.2 if step_i != 3 else -0.3) if has1 else None
        g2 = torch.randn_like(s2_a) * (0.2 if step_i != 4 else -0.3) if has2 else None
        s1_a.grad = g1.clone() if g1 is not None else None
        s2_a.grad = g2.clone() if g2 is not None else None
        s1_b.grad = g1.clone() if g1 is not None else None
        s2_b.grad = g2.clone() if g2 is not None else None
        opt_sp.step()
        disp_sp.step(sp_grp_b, st_sp)
        max_sparse_diff = max(
            max_sparse_diff,
            float((s1_a - s1_b).abs().max().item()),
            float((s2_a - s2_b).abs().max().item()),
        )
    if max_sparse_diff > 1e-6:
        raise AssertionError(f"B3 sparse cadence parity drift: {max_sparse_diff}")
    if st_sp[s1_b]["step"] != 5 or st_sp[s2_b]["step"] != 4:
        raise AssertionError(f"B3 per-param step mismatch: s1={st_sp[s1_b]['step']}, s2={st_sp[s2_b]['step']}")
    if _canon_dev(torch.device("cuda")) != torch.device("cuda", 0):
        raise AssertionError("B3 _canon_dev did not canonicalize bare cuda -> cuda:0")
    disp_pending = BatchedATGStepDispatcher(use_cuda_ext=False)
    disp_pending.sync_committed_step(9)
    if disp_pending.get_telemetry(torch.device("cuda:0"))["committed_step"] != 9:
        raise AssertionError("B3 pending default committed_step=9 not propagated to unallocated cuda:0")
    if disp_pending.get_telemetry()["committed_step"] != 9:
        raise AssertionError("B3 pending default committed_step=9 not propagated to CPU")
    _expect_raises(ValueError, lambda: disp_sp.sync_committed_step(True), "sync_committed_step(bool)")
    _expect_raises(ValueError, lambda: disp_sp.sync_committed_step(-1), "sync_committed_step(-1)")

    # 3. B4: Complete transactional atomicity checks
    # 3a. Atomic rollback on nonfinite gradient (ZERO partial mutation, committed_step unchanged!)
    snap_p = [p.detach().clone() for p in params_b]
    snap_m = [state_b[p]["momentum"].detach().clone() for p in params_b]
    snap_steps = [state_b[p]["step"] for p in params_b]
    for idx, pb in enumerate(params_b):
        pb.grad = torch.randn_like(pb) * 0.1
        if idx == 2:
            pb.grad.view(-1)[0] = float("nan")
    info_nf = disp.step(groups_b, state_b)
    if info_nf.get("committed", True):
        raise AssertionError("Nonfinite gradient step should have aborted atomically")
    for pb, sp, sm, ss in zip(params_b, snap_p, snap_m, snap_steps):
        if not torch.equal(pb, sp) or not torch.equal(state_b[pb]["momentum"], sm) or state_b[pb]["step"] != ss:
            raise AssertionError("Atomic rollback failed: live param, momentum, or step mutated!")
    tel2 = disp.get_telemetry()
    if tel2["committed_step"] != 6 or tel2["nonfinite_skips"] != 1:
        raise AssertionError(f"Counter mismatch after nonfinite rollback: {tel2}")

    # 3b. First-step NaN leaves len(state) == 0 (no empty/provisional state entries!)
    p_fs = nn.Parameter(torch.randn(16))
    p_fs_orig = p_fs.detach().clone()
    p_fs.grad = torch.full_like(p_fs, float("nan"))
    st_fs: dict[torch.Tensor, dict[str, Any]] = {}
    disp_fs = BatchedATGStepDispatcher(use_cuda_ext=False)
    info_fs = disp_fs.step([{"params": [p_fs], "kind": "scalar_softsign", "lr": 1e-2}], st_fs)
    if info_fs.get("committed", True) or len(st_fs) != 0 or not torch.equal(p_fs, p_fs_orig):
        raise AssertionError(f"B4 first-step NaN leaked state: len={len(st_fs)}, info={info_fs}")

    # 3c. Aborted step preserves pre-existing FP64 momentum dtype & values untouched!
    p_f64m = nn.Parameter(torch.randn(16))
    mom_f64 = torch.randn(16, dtype=torch.float64)
    mom_f64_snap = mom_f64.clone()
    st_f64m: dict[torch.Tensor, dict[str, Any]] = {p_f64m: {"step": 2, "momentum": mom_f64}}
    p_f64m.grad = torch.full_like(p_f64m, float("inf"))
    disp_fs.step([{"params": [p_f64m], "kind": "scalar_softsign", "lr": 1e-2}], st_f64m)
    if st_f64m[p_f64m]["momentum"].dtype != torch.float64 or not torch.equal(st_f64m[p_f64m]["momentum"], mom_f64_snap):
        raise AssertionError("B4 aborted step mutated or cast pre-existing FP64 momentum!")

    # 3d. Active param aliasing inactive param raises ValueError BEFORE mutation!
    #     Also test generator/iterator `params` AND `a.grad = b.detach()` storage overlap!
    base_buf = torch.randn(16)
    p_act = nn.Parameter(base_buf[:8])
    p_inact = nn.Parameter(base_buf[4:12])
    p_act.grad = torch.ones_like(p_act)
    p_inact.grad = None
    _expect_raises(
        ValueError,
        lambda: disp_fs.step([{"params": iter([p_act, p_inact]), "kind": "scalar_softsign", "lr": 1e-2}], {}),
        "B4 active param aliasing inactive param (via iterator)",
    )
    p_ga = nn.Parameter(torch.randn(8))
    p_gb = nn.Parameter(torch.randn(8))
    p_ga_snap = p_ga.detach().clone()
    p_gb_snap = p_gb.detach().clone()
    p_ga.grad = p_gb.detach()
    p_gb.grad = torch.ones_like(p_gb)
    _expect_raises(
        ValueError,
        lambda: disp_fs.step([{"params": iter([p_ga, p_gb]), "kind": "scalar_softsign", "lr": 1e-2}], {}),
        "B4 a.grad aliasing writable b (via iterator)",
    )
    if (not torch.equal(p_ga, p_ga_snap)) or (not torch.equal(p_gb, p_gb_snap)):
        raise AssertionError("B4 grad/param overlap mutated live params before raising!")

    # 3e. Inference-mode momentum on 2nd param raises RuntimeError BEFORE mutating 1st param!
    p_ok1 = nn.Parameter(torch.randn(8))
    p_ok1_snap = p_ok1.detach().clone()
    p_inf2 = nn.Parameter(torch.randn(8))
    p_ok1.grad = torch.ones_like(p_ok1)
    p_inf2.grad = torch.ones_like(p_inf2)
    with torch.inference_mode():
        inf_mom = torch.zeros(8)
    st_inf: dict[torch.Tensor, dict[str, Any]] = {p_inf2: {"step": 1, "momentum": inf_mom}}
    _expect_raises(
        RuntimeError,
        lambda: disp_fs.step([{"params": [p_ok1, p_inf2], "kind": "scalar_softsign", "lr": 1e-2}], st_inf),
        "B4 inference-mode momentum",
    )
    if not torch.equal(p_ok1, p_ok1_snap):
        raise AssertionError("B4 earlier param mutated before inference-mode momentum error!")

    # 4. B1 & B8: Strict momentum/grad shape & config guards
    p_m4 = nn.Parameter(torch.randn(4))
    p_m4.grad = torch.ones(4)
    _expect_raises(
        ValueError,
        lambda: disp_fs.step(
            [{"params": [p_m4], "kind": "scalar_softsign", "lr": 1e-2}],
            {p_m4: {"step": 0, "momentum": torch.zeros(1)}},
        ),
        "B1 1-elem momentum on 4-elem param",
    )
    p_rg = nn.Parameter(torch.randn(3, 4))
    p_rg.grad = torch.ones(3, 4)
    p_rg.grad.resize_(1)
    _expect_raises(
        ValueError,
        lambda: disp_fs.step([{"params": [p_rg], "kind": "rect_matrix", "lr": 1e-2}], {}),
        "B1 resized grad",
    )
    p_sq = nn.Parameter(torch.randn(2, 8, 8, 16))
    p_sq.grad = torch.ones_like(p_sq)
    _expect_raises(
        ValueError,
        lambda: disp_fs.step([{"params": [p_sq], "kind": "clos3_block", "lr": 1e-2}], {}),
        "B8 non-square clos3_block",
    )
    p_v = nn.Parameter(torch.randn(16, 16))
    p_v.grad = torch.ones_like(p_v)
    for bad_kw, lbl in (
        ({"rect_block_size": True}, "B8 bool rect_block_size"),
        ({"rect_block_size": 16.0}, "B8 float rect_block_size"),
        ({"ns_cadence": True}, "B8 bool ns_cadence"),
        ({"ns_cadence": 2.0}, "B8 float ns_cadence"),
        ({"ns_steps": 0}, "B8 ns_steps=0"),
        ({"block_polar_method": "approx"}, "B8 invalid block_polar_method"),
    ):
        _expect_raises(
            ValueError,
            lambda kw=bad_kw: disp_fs.step([{"params": [p_v], "kind": "rect_matrix", "lr": 1e-2, **kw}], {}),
            lbl,
        )

    # 5. B2: BlockPolar method="ns" differential parity vs optim_chord_v67.rect_blockwise_nuclear_l2_polar
    #    across divisible, single-tile, non-divisible, rank-deficient, and ill-conditioned matrices!
    #    Note: `blockpolar_ns_cpu_ref` (and the CUDA kernel) bounds each unscaled tile via exact
    #    Cholesky/eigvalsh before scaling by `alpha_pq`, avoiding the Gershgorin over-shrinkage
    #    that occurs in `optim_chord_v67._matrix_opnorm_upper_bound_f64` when `gersh_ub(alpha*U) <= 1`
    #    on >= 4 tiles — so `u_bp` matches `u_opt` in exact direction (`dir_diff <= 1e-6`),
    #    matches elementwise (`<= 1e-5`) on all non-Gershgorin cases, attains `>= obj(u_opt)`,
    #    and strictly satisfies exact FP64 `opNorm(u_bp) <= 1.0`!
    max_opnorm_f64 = 0.0
    max_bp_ns_dir_diff = 0.0
    min_obj_over_opt = float("inf")
    min_obj_ratio = float("inf")
    bp_cases: list[tuple[str, torch.Tensor, int, bool]] = [
        ("32x32_B16", torch.randn(32, 32) * 0.5, 16, False),
        ("64x64_B32", torch.randn(64, 64) * 0.5, 32, False),
        ("64x64_B64_single", torch.randn(64, 64) * 0.5, 64, True),
        ("128x64_B64", torch.randn(128, 64) * 0.5, 64, True),
        ("128x48_B64_nondiv", torch.randn(128, 48) * 0.5, 64, True),
        ("64x32_B32", torch.randn(64, 32) * 0.5, 32, True),
    ]
    # Rank-deficient and ill-conditioned 64x64 B=32 matrices
    m_rd = torch.zeros(64, 64)
    m_rd[0, 0] = 1.0
    m_rd[1, 1] = 1e-4
    m_rd[32, 32] = 0.25
    bp_cases.append(("64x64_B32_rankdef", m_rd, 32, True))
    u_ic, _ = torch.linalg.qr(torch.randn(64, 64))
    v_ic, _ = torch.linalg.qr(torch.randn(64, 64))
    s_ic = torch.logspace(0.0, -6.0, 64)
    bp_cases.append(("64x64_B32_illcond", (u_ic * s_ic) @ v_ic.T, 32, False))

    max_bp_ns_elem_diff = 0.0
    for cname, mat, b_sz, expect_elem_match in bp_cases:
        for order in ("cubic", "quintic"):
            u_bp, _ = blockpolar_ns_cpu_ref(mat, block_size=b_sz, steps=7, order=order, eps=1e-12)
            u_opt, _ = opt67.rect_blockwise_nuclear_l2_polar(
                mat, block_size=b_sz, steps=7, order=order, eps=1e-12, method="ns", exact_tiebreak=True
            )
            d_bp = u_bp.double() / torch.linalg.vector_norm(u_bp.double()).clamp_min(1e-30)
            d_opt = u_opt.double() / torch.linalg.vector_norm(u_opt.double()).clamp_min(1e-30)
            max_bp_ns_dir_diff = max(max_bp_ns_dir_diff, float((d_bp - d_opt).abs().max().item()))
            if expect_elem_match:
                max_bp_ns_elem_diff = max(max_bp_ns_elem_diff, float((u_bp - u_opt).abs().max().item()))
            sv = torch.linalg.svdvals(u_bp.double())
            op_exact = float(sv[0].item())
            max_opnorm_f64 = max(max_opnorm_f64, op_exact)
            if op_exact > 1.0:
                raise AssertionError(f"Blockpolar violated strict opNorm <= 1.0 for ({cname}, {order}): {op_exact}")
            obj = float((mat.double() * u_bp.double()).sum().item())
            obj_opt = float((mat.double() * u_opt.double()).sum().item())
            min_obj_over_opt = min(min_obj_over_opt, obj / max(obj_opt, 1e-30))
            if obj < obj_opt * (1.0 - 1e-5):
                raise AssertionError(f"Blockpolar objective below opt67 ({cname}, {order}): {obj} < {obj_opt}")
            frob_exact = float(torch.linalg.vector_norm(mat.double()).item())
            ratio = obj / max(frob_exact, 1e-30)
            min_obj_ratio = min(min_obj_ratio, ratio)
            if ratio < 0.99:
                raise AssertionError(f"Blockpolar nuclear objective below Frobenius baseline ({cname}): ratio={ratio}")
    if max_bp_ns_dir_diff > 1e-6 or max_bp_ns_elem_diff > 1e-5:
        raise AssertionError(
            f"B2 blockpolar_ns_cpu_ref parity drift: dir={max_bp_ns_dir_diff}, elem={max_bp_ns_elem_diff}"
        )

    # 6. B6: Event-protected pinned slab pool & non-contiguous grad eligibility check on CPU
    slabs = BatchedATGStepDispatcher._alloc_pingpong_mutable_slabs(
        torch.device("cpu"), {"clos3": 3, "rowwise": 2, "softsign": 1, "blockpolar": 2}
    )
    if len(slabs["pin_pool"]) != 2:
        raise AssertionError(f"B6 expected 2 initial pooled pin slabs, got {len(slabs['pin_pool'])}")
    for sl_i in range(2):
        for bn, n_exp in (("clos3", 3), ("rowwise", 2), ("softsign", 1), ("blockpolar", 2)):
            for fn in ("g", "scale", "wdm", "g16", "awd"):
                v_t = slabs["dev_views"][sl_i][bn][fn]
                p_t = slabs["pin_pool"][sl_i]["views"][bn][fn]
                if (not v_t.is_contiguous()) or v_t.numel() != n_exp or (not p_t.is_contiguous()) or p_t.numel() != n_exp:
                    raise AssertionError(f"B6 mutable slab view invalid: {bn}.{fn}")
    # Verify non-contiguous/negated grads are gated off the CUDA fast path
    norm_g_elig = _normalize_atg_group({"params": [], "kind": "scalar_softsign", "lr": 1e-2}, 0)
    p_contig = torch.randn(4, 4)
    g_noncontig = torch.randn(4, 4).t()
    if BatchedATGStepDispatcher._is_cuda_kernel_eligible(norm_g_elig, p_contig, g_noncontig):
        raise AssertionError("B6 non-contiguous grad must not be marked CUDA fast-path eligible")

    # 7. Version-counter (`_version`) + mk4-style weight-cache invalidation + `dst_tensors` descriptor check
    p_ver = nn.Parameter(torch.randn(2, 8, 8, 8) * 0.2)
    st_ver: dict[torch.Tensor, dict[str, Any]] = {}
    disp_ver = BatchedATGStepDispatcher(use_cuda_ext=False)
    mk4_cache: dict[int, tuple[int, torch.Tensor]] = {}
    for st_i in range(4):
        v_before = p_ver._version
        p_ver.grad = torch.randn_like(p_ver) * 0.2
        disp_ver.step([{"params": [p_ver], "kind": "clos3_block", "lr": 1e-2, "ns_cadence": 1}], st_ver)
        if p_ver._version <= v_before:
            raise AssertionError(f"p._version failed to increment on step {st_i}: {v_before} -> {p_ver._version}")
        cached = mk4_cache.get(id(p_ver))
        if cached is None or cached[0] != p_ver._version:
            mk4_cache[id(p_ver)] = (p_ver._version, p_ver.detach().clone())
        if not torch.equal(mk4_cache[id(p_ver)][1], p_ver.detach()):
            raise AssertionError(f"mk4-style _version cache went stale on step {st_i}!")
    # Verify `_build_structural_descriptors` exposes exact live `dst_tensors` objects
    desc_chk = BatchedATGStepDispatcher._build_structural_descriptors(
        torch.device("cpu"), [], [], [], [], [(p_ver, p_ver.detach().clone())], []
    )
    if len(desc_chk["commit"]["dst_tensors"]) != 1 or desc_chk["commit"]["dst_tensors"][0] is not p_ver:
        raise AssertionError("commit descriptor dst_tensors did not retain exact live Tensor object!")

    # 8. Exact Zero-Bisection FP32 Weyl-Cholesky Soundness & Tightness Stress Test (K in {8, 16, 32, 64}):
    #    Mirrors the exact CUDA `clos3_inward_cap_smem` & `blockpolar_inward_cap_smem_f32` algebra
    #    across diag-like, interior unit-ball, near-orthogonal NS, quintic overshoot, rank-1,
    #    block-diagonal (argmax-diag != top eigvec), huge (1e35), subnormal (1e-40), and NaN/Inf!
    def _weyl_chol_cap_f32_replica(x_in: torch.Tensor) -> tuple[torch.Tensor, float]:
        x = x_in.detach().float().clone()
        k = int(x.size(0))
        u32 = 5.9604644775390625e-8
        sub32 = 1.401298464324817e-45
        if not bool(torch.isfinite(x).all().item()):
            return torch.full_like(x, float("nan")), float("inf")
        row_nz = (x != 0.0).sum(dim=1)
        col_nz = (x != 0.0).sum(dim=0)
        max_abs_f = float(x.abs().max().item())
        if bool((row_nz <= 1).all().item() and (col_nz <= 1).all().item()):
            if max_abs_f <= 1.0:
                return x, max_abs_f
            inv_sc = 1.0 / (max_abs_f * (1.0 + 4.0e-7))
            x = (x.double() * inv_sc).float()
            return x, float(x.abs().max().item())
        if max_abs_f <= 1.0e-18:
            return x, min(1.0, float(k) * max_abs_f)
        if max_abs_f > 4.0:
            x = (x * float(torch.tensor(1.0 / max_abs_f, dtype=torch.float32).item())).float()
        g_raw = (x.T @ x).float()
        g_hat = torch.triu(g_raw) + torch.triu(g_raw, diagonal=1).T
        if not bool(torch.isfinite(g_hat).all().item()):
            return torch.full_like(x, float("nan")), float("inf")
        x_frob_sq_f = float((x * x).sum().float().item())
        row_abs = g_hat.abs().sum(dim=1).float()
        gersh_f = float(row_abs.max().item())
        max_diag_g = float(torch.diag(g_hat).max().item())
        gam32_k = float(k + 1) * u32
        sum_fac_k2 = 1.0 + float(k * k + 24) * u32
        sum_fac_k = 1.0 + float(k + 24) * u32
        gersh_fac = 1.0 + float(k + 8) * u32
        x_frob_sq_ub = (x_frob_sq_f + float(k * k) * sub32) * sum_fac_k2
        err_g = (gam32_k * x_frob_sq_ub + float(k * k) * sub32) * (1.0 + 1.0e-12)
        gersh_ub = (gersh_f * gersh_fac + err_g) * (1.0 + 1.0e-12)
        trivial_ub = min(gersh_ub, x_frob_sq_ub)
        if trivial_ub <= 1.0:
            return x, min(1.0, math.sqrt(max(0.0, float(torch.tensor(trivial_ub, dtype=torch.float32).item())) + 1.0e-38) * (1.0 + 4.0 * u32))

        def _try_weyl_chol(c_try_f: float) -> tuple[bool, float]:
            m_mat = (-g_hat).clone()
            idx_d = torch.arange(k)
            m_mat[idx_d, idx_d] = (torch.tensor(c_try_f, dtype=torch.float32) - g_hat[idx_d, idx_d]).float()
            try:
                l_f32 = torch.linalg.cholesky(m_mat)
            except RuntimeError:
                return False, float("inf")
            r_f32 = l_f32.T.contiguous()
            if not bool(torch.isfinite(r_f32).all().item()):
                return False, float("inf")
            p_f32 = (r_f32.T @ r_f32).float()
            d_f32 = (m_mat - p_f32).float()
            r_frob_sq_f = float((r_f32 * r_f32).sum().float().item())
            d_frob_sq_f = float((d_f32 * d_f32).sum().float().item())
            m_diag_sq_f = float((torch.diag(m_mat) ** 2).sum().float().item())
            r_sq_ub = (r_frob_sq_f + float(k * k) * sub32) * sum_fac_k2
            d_ub = math.sqrt(max(0.0, float(torch.tensor((d_frob_sq_f + float(k * k) * sub32) * sum_fac_k2, dtype=torch.float32).item())) + 1.0e-38) * (1.0 + 4.0 * u32)
            m_ub = math.sqrt(max(0.0, float(torch.tensor((m_diag_sq_f + float(k) * sub32) * sum_fac_k, dtype=torch.float32).item())) + 1.0e-38) * (1.0 + 4.0 * u32)
            res_ub = (u32 * m_ub + (1.0 + u32) * d_ub + gam32_k * r_sq_ub + float(k * k) * sub32) * (1.0 + 1.0e-12)
            lam_ub = (float(c_try_f) + res_ub + err_g) * (1.0 + 1.0e-12)
            return math.isfinite(lam_ub), lam_ub

        best_lam_ub = trivial_ub
        c1 = max(0.5, float(torch.tensor(1.0 - err_g - 2.0e-5, dtype=torch.float32).item()))
        c2 = float(torch.tensor(1.0 + max(2.0e-5, 1.5 * err_g), dtype=torch.float32).item())
        r_pow = max_diag_g
        for shot in range(6):
            if shot == 0:
                if not (max_diag_g < c1):
                    continue
                c_try = c1
            elif shot == 1:
                if not (max_diag_g < c2 and c2 < best_lam_ub):
                    continue
                c_try = c2
            else:
                if shot == 2:
                    i_max = int(torch.argmax(row_abs).item())
                    sgn = torch.where(g_hat[i_max] >= 0.0, 1.0, -1.0).float()
                    v = (sgn * (1.0 + 0.015625 * torch.arange(k, dtype=torch.float32))).float()
                    for _ in range(24):
                        w = (g_hat @ v).float()
                        nv2 = float((v * v).sum().float().item())
                        vw = float((v * w).sum().float().item())
                        nw2 = float((w * w).sum().float().item())
                        if nv2 > 0.0 and math.isfinite(vw):
                            r_pow = vw / nv2
                        if not (nw2 > 0.0 and math.isfinite(nw2)):
                            break
                        v = (w / math.sqrt(nw2)).float()
                    if not (math.isfinite(r_pow) and r_pow > 0.0):
                        break
                mul_s = 1.001 if shot == 2 else (1.015 if shot == 3 else (1.08 if shot == 4 else 1.25))
                err_m = 4.0 if shot == 2 else (8.0 if shot == 3 else (16.0 if shot == 4 else 32.0))
                c_try = max(c2, float(torch.tensor(r_pow * mul_s + err_m * err_g, dtype=torch.float32).item()))
                if not (c_try < best_lam_ub):
                    break
            ok_c, lam_c = _try_weyl_chol(c_try)
            if ok_c:
                best_lam_ub = min(best_lam_ub, lam_c)
                break

        if best_lam_ub <= 1.0:
            return x, min(1.0, math.sqrt(max(0.0, float(torch.tensor(best_lam_ub, dtype=torch.float32).item())) + 1.0e-38) * (1.0 + 4.0 * u32))
        shrink_f = 1.0 + 2.0 * u32 * math.sqrt(float(k)) + 6.0e-7
        inv_sc_f = float(torch.tensor(1.0 / (math.sqrt(float(torch.tensor(best_lam_ub, dtype=torch.float32).item())) * shrink_f), dtype=torch.float32).item())
        return (x * inv_sc_f).float(), 1.0

    wc_checked = 0
    wc_max_opnorm = 0.0
    wc_min_overshoot_opnorm = 1.0
    for k_wc in (8, 16, 32, 64):
        q1, _ = torch.linalg.qr(torch.randn(k_wc, k_wc))
        q2, _ = torch.linalg.qr(torch.randn(k_wc, k_wc))
        # Build adversarial test suite covering all 4 shots + edge cases
        test_mats: list[tuple[str, torch.Tensor, bool, bool]] = [
            ("zero", torch.zeros(k_wc, k_wc), False, False),
            ("eye", torch.eye(k_wc), False, True),
            ("diag_big", torch.diag(torch.linspace(0.5, 1e20, k_wc)), True, False),
            ("tiny_sub", torch.randn(k_wc, k_wc) * 1e-40, False, True),
            ("interior_0.9", q1 * 0.9, False, True),
            ("ortho_1.0", q1, True, False),
            ("overshoot_1.001", q1 * 1.001, True, False),
            ("overshoot_1.25", (q1 * torch.linspace(0.2, 1.25, k_wc)) @ q2.T, True, False),
            ("overshoot_2.5", (q1 * torch.linspace(0.1, 2.5, k_wc)) @ q2.T, True, False),
            ("huge_1e35", q1 * 1e35, True, False),
            ("rank1_big", torch.outer(torch.randn(k_wc), torch.randn(k_wc)) * 3.0, True, False),
            ("illcond_1e7", (q1 * torch.logspace(0.3, -6.7, k_wc)) @ q2.T, True, False),
        ]
        # Block-diagonal where argmax-diag (block 0: 1.0) != top eigvec (block 1: 1.8)
        m_blk = torch.zeros(k_wc, k_wc)
        m_blk[0, 0] = 1.0
        m_blk[1:3, 1:3] = 0.9
        test_mats.append(("blk_diag_trap", m_blk, True, False))
        for mname, mat_t, expect_near_unit, expect_exact_no_shrink in test_mats:
            x_safe, op_ub = _weyl_chol_cap_f32_replica(mat_t)
            sv_ex = float(torch.linalg.svdvals(x_safe.double())[0].item())
            wc_checked += 1
            wc_max_opnorm = max(wc_max_opnorm, sv_ex)
            if sv_ex > 1.0:
                raise AssertionError(f"Weyl-Cholesky violated exact FP64 opNorm <= 1.0 on K={k_wc} {mname}: {sv_ex}")
            if sv_ex > op_ub + 1e-12:
                raise AssertionError(f"Weyl-Cholesky op_ub unsound on K={k_wc} {mname}: exact={sv_ex} > ub={op_ub}")
            if expect_exact_no_shrink and not torch.equal(x_safe, mat_t.float()):
                raise AssertionError(f"Weyl-Cholesky unexpectedly shrank interior matrix K={k_wc} {mname}")
            if expect_near_unit:
                wc_min_overshoot_opnorm = min(wc_min_overshoot_opnorm, sv_ex)
                min_tol = 0.96 if mname.startswith("overshoot_1.25") or mname.startswith("overshoot_2.5") else 0.99
                if sv_ex < min_tol:
                    raise AssertionError(f"Weyl-Cholesky over-shrank K={k_wc} {mname}: opNorm={sv_ex} < {min_tol}")
        # NaN / Inf fail-closed verification
        for nf_val in (float("nan"), float("inf")):
            m_nf = torch.eye(k_wc)
            m_nf[0, 0] = nf_val
            x_nf, ub_nf = _weyl_chol_cap_f32_replica(m_nf)
            if bool(torch.isfinite(x_nf).any().item()) or math.isfinite(ub_nf):
                raise AssertionError(f"Weyl-Cholesky failed to fail-closed on K={k_wc} {nf_val}!")

    return {
        "max_parity_diff": max_diff_all,
        "max_sparse_cadence_diff": max_sparse_diff,
        "atomic_rollback_and_b4_ok": True,
        "b1_b8_validation_ok": True,
        "version_bump_and_dst_tensors_ok": True,
        "weyl_chol_f32_cases_checked": wc_checked,
        "weyl_chol_f32_max_exact_opnorm_f64": wc_max_opnorm,
        "weyl_chol_f32_min_capped_opnorm_f64": wc_min_overshoot_opnorm,
        "blockpolar_ns_dir_diff": max_bp_ns_dir_diff,
        "blockpolar_ns_elem_diff": max_bp_ns_elem_diff,
        "blockpolar_ns_min_obj_over_opt67": min_obj_over_opt,
        "blockpolar_max_exact_opnorm_f64": max_opnorm_f64,
        "blockpolar_min_obj_over_frob": min_obj_ratio,
        "restarts_observed": tel["live_restarts"],
    }


def _self_test_fused_clos3_cpu() -> dict[str, Any]:
    """Verify exact forward/backward parity, AMP autocast save/restore (B5), validation (B8), and FP64 gradcheck."""
    torch.manual_seed(202608)
    max_fwd_diff = 0.0
    max_bwd_diff = 0.0

    configs = [
        (64, 64, True),    # square + bias (a=8, b=8, m=1)
        (128, 128, False), # VisionStem square (a=8, b=16, m=1)
        (64, 192, True),   # expand m=3 (QKV)
        (64, 384, False),  # expand m=6 (Gate+Up)
        (192, 64, True),   # contract m=3 (Down)
        (256, 256, True),  # Backbone square (a=16, b=16, m=1)
    ]
    for in_f, out_f, with_bias in configs:
        mod = v62.ClosMonarchLinear(in_f, out_f, factors=3)
        bias = nn.Parameter(torch.randn(out_f) * 0.1) if with_bias else None
        x_ref = torch.randn(5, 7, in_f, requires_grad=True)
        x_tst = x_ref.detach().clone().requires_grad_(True)
        b1_t = mod.b1.detach().clone().requires_grad_(True)
        b2_t = mod.b2.detach().clone().requires_grad_(True)
        b3_t = mod.b3.detach().clone().requires_grad_(True)
        bias_t = bias.detach().clone().requires_grad_(True) if bias is not None else None

        y_ref = mod(x_ref) + (bias if bias is not None else 0.0)
        y_tst = fused_clos3_linear(x_tst, b1_t, b2_t, b3_t, bias_t, in_features=in_f, out_features=out_f, use_cuda_ext=False)
        max_fwd_diff = max(max_fwd_diff, float((y_ref - y_tst).abs().max().item()))

        dy = torch.randn_like(y_ref)
        y_ref.backward(dy)
        y_tst.backward(dy)
        for g_r, g_t in (
            (x_ref.grad, x_tst.grad),
            (mod.b1.grad, b1_t.grad),
            (mod.b2.grad, b2_t.grad),
            (mod.b3.grad, b3_t.grad),
        ):
            max_bwd_diff = max(max_bwd_diff, float((g_r - g_t).abs().max().item()))
        if bias is not None and bias_t is not None:
            max_bwd_diff = max(max_bwd_diff, float((bias.grad - bias_t.grad).abs().max().item()))

    # B5: CPU BF16 autocast forward + backward (outside autocast!) exact parity with ClosMonarchLinear
    max_amp_fwd_diff = 0.0
    max_amp_bwd_diff = 0.0
    for in_f, out_f, with_bias, bias_grad in (
        (64, 64, False, False),
        (64, 192, True, True),
        (192, 64, True, False),
    ):
        mod = v62.ClosMonarchLinear(in_f, out_f, factors=3)
        bias_r = nn.Parameter(torch.randn(out_f) * 0.1, requires_grad=bias_grad) if with_bias else None
        x_r = torch.randn(3, 5, in_f, requires_grad=True)
        x_t = x_r.detach().clone().requires_grad_(True)
        b1_t = mod.b1.detach().clone().requires_grad_(True)
        b2_t = mod.b2.detach().clone().requires_grad_(True)
        b3_t = mod.b3.detach().clone().requires_grad_(True)
        bias_t = bias_r.detach().clone().requires_grad_(bias_grad) if bias_r is not None else None
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            y_r = mod(x_r) + (bias_r if bias_r is not None else 0.0)
            y_t = fused_clos3_linear(x_t, b1_t, b2_t, b3_t, bias_t, in_features=in_f, out_features=out_f, use_cuda_ext=False)
        if y_r.dtype != y_t.dtype:
            raise AssertionError(f"B5 AMP output dtype mismatch: ref={y_r.dtype}, tst={y_t.dtype}")
        max_amp_fwd_diff = max(max_amp_fwd_diff, float((y_r - y_t).float().abs().max().item()))
        dy = torch.randn_like(y_r)
        # Deliberately call backward OUTSIDE autocast context to verify saved/restored autocast!
        y_r.backward(dy)
        y_t.backward(dy)
        for gr, gt in ((x_r.grad, x_t.grad), (mod.b1.grad, b1_t.grad), (mod.b2.grad, b2_t.grad), (mod.b3.grad, b3_t.grad)):
            if gr.dtype != gt.dtype:
                raise AssertionError(f"B5 AMP grad dtype mismatch: ref={gr.dtype}, tst={gt.dtype}")
            max_amp_bwd_diff = max(max_amp_bwd_diff, float((gr - gt).float().abs().max().item()))
        if bias_r is not None and bias_grad:
            max_amp_bwd_diff = max(max_amp_bwd_diff, float((bias_r.grad - bias_t.grad).float().abs().max().item()))
    if max_amp_fwd_diff > 0.0 or max_amp_bwd_diff > 0.0:
        raise AssertionError(f"B5 CPU BF16 autocast drift: fwd={max_amp_fwd_diff}, bwd={max_amp_bwd_diff}")

    # B8: Input shape/dtype validation BEFORE CPU fallback
    mod_v = v62.ClosMonarchLinear(64, 64, factors=3)
    x_ok = torch.randn(2, 64)
    _expect_raises(ValueError, lambda: fused_clos3_linear(x_ok, mod_v.b1, mod_v.b2, mod_v.b3, in_features=0, out_features=64, use_cuda_ext=False), "B8 in_features=0")
    _expect_raises(ValueError, lambda: fused_clos3_linear(x_ok, mod_v.b1, mod_v.b2, mod_v.b3, in_features=64, out_features=0, use_cuda_ext=False), "B8 out_features=0")
    _expect_raises(ValueError, lambda: fused_clos3_linear(torch.randn(64), mod_v.b1, mod_v.b2, mod_v.b3, use_cuda_ext=False), "B8 1D x")
    _expect_raises(ValueError, lambda: fused_clos3_linear(x_ok, torch.randn(8, 8), mod_v.b2, mod_v.b3, use_cuda_ext=False), "B8 2D b1")
    _expect_raises(ValueError, lambda: fused_clos3_linear(x_ok, mod_v.b1, torch.randn(1, 8, 4, 4), mod_v.b3, use_cuda_ext=False), "B8 bad b2")
    _expect_raises(ValueError, lambda: fused_clos3_linear(x_ok, mod_v.b1, mod_v.b2, mod_v.b3, torch.randn(32), use_cuda_ext=False), "B8 bad bias len")
    _expect_raises(ValueError, lambda: fused_clos3_linear(torch.zeros(2, 64, dtype=torch.int64), mod_v.b1, mod_v.b2, mod_v.b3, use_cuda_ext=False), "B8 int x")

    # Strict FP64 finite-difference torch.autograd.gradcheck across square, expand, contract!
    for in_f, out_f in ((16, 16), (16, 48), (48, 16)):
        mod = v62.ClosMonarchLinear(in_f, out_f, factors=3).double()
        x64 = torch.randn(3, in_f, dtype=torch.float64, requires_grad=True)
        b1_64 = mod.b1.detach().clone().requires_grad_(True)
        b2_64 = mod.b2.detach().clone().requires_grad_(True)
        b3_64 = mod.b3.detach().clone().requires_grad_(True)
        bias_64 = torch.randn(out_f, dtype=torch.float64, requires_grad=True)
        ok = torch.autograd.gradcheck(
            lambda xx, w1, w2, w3, bi: fused_clos3_linear(
                xx, w1, w2, w3, bi, in_features=in_f, out_features=out_f, use_cuda_ext=False
            ),
            (x64, b1_64, b2_64, b3_64, bias_64),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        if not ok:
            raise AssertionError(f"Clos3 gradcheck failed for ({in_f}, {out_f})")

    # Verify BOTH small-M (<= FUSED_CLOS3_SMEM_MAX_TOKENS) AND large-M (> FUSED_CLOS3_SMEM_MAX_TOKENS) + M=0 parity!
    assert FUSED_CLOS3_SMEM_MAX_TOKENS == 64
    for m_chk in (0, 16, 128):
        mod_m = v62.ClosMonarchLinear(64, 192, factors=3)
        bias_m = nn.Parameter(torch.randn(192) * 0.1)
        xr_m = torch.randn(m_chk, 64, requires_grad=True)
        xt_m = xr_m.detach().clone().requires_grad_(True)
        b1_m = mod_m.b1.detach().clone().requires_grad_(True)
        b2_m = mod_m.b2.detach().clone().requires_grad_(True)
        b3_m = mod_m.b3.detach().clone().requires_grad_(True)
        bi_m = bias_m.detach().clone().requires_grad_(True)
        yr_m = mod_m(xr_m) + bias_m
        yt_m = fused_clos3_linear(xt_m, b1_m, b2_m, b3_m, bi_m, in_features=64, out_features=192, use_cuda_ext=True)
        if tuple(yr_m.shape) != tuple(yt_m.shape):
            raise AssertionError(f"Clos3 M={m_chk} shape mismatch: {yr_m.shape} vs {yt_m.shape}")
        if m_chk > 0:
            max_fwd_diff = max(max_fwd_diff, float((yr_m - yt_m).abs().max().item()))
            dy_m = torch.randn_like(yr_m)
            yr_m.backward(dy_m)
            yt_m.backward(dy_m)
            for gr_m, gt_m in ((xr_m.grad, xt_m.grad), (mod_m.b1.grad, b1_m.grad), (mod_m.b2.grad, b2_m.grad), (mod_m.b3.grad, b3_m.grad), (bias_m.grad, bi_m.grad)):
                max_bwd_diff = max(max_bwd_diff, float((gr_m - gt_m).abs().max().item()))
    # Also exercise FusedClos3LinearFn.apply recompute fallback directly under CPU BF16 autocast!
    mod_fn = v62.ClosMonarchLinear(64, 64, factors=3)
    x_fn_r = torch.randn(4, 64, requires_grad=True)
    x_fn_t = x_fn_r.detach().clone().requires_grad_(True)
    b1_fn = mod_fn.b1.detach().clone().requires_grad_(True)
    b2_fn = mod_fn.b2.detach().clone().requires_grad_(True)
    b3_fn = mod_fn.b3.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_fn_r = mod_fn(x_fn_r)
        y_fn_t = FusedClos3LinearFn.apply(x_fn_t, b1_fn, b2_fn, b3_fn, None, 64, 64, False, False)
    dy_fn = torch.randn_like(y_fn_r)
    y_fn_r.backward(dy_fn)
    y_fn_t.backward(dy_fn)
    if float((y_fn_r - y_fn_t).float().abs().max().item()) > 0.0 or float((x_fn_r.grad - x_fn_t.grad).float().abs().max().item()) > 0.0:
        raise AssertionError("FusedClos3LinearFn direct BF16 fallback drift!")

    if max_fwd_diff > 1e-5 or max_bwd_diff > 1e-4:
        raise AssertionError(f"Clos3 parity drift: fwd={max_fwd_diff}, bwd={max_bwd_diff}")
    return {
        "max_fwd_diff": max_fwd_diff,
        "max_bwd_diff": max_bwd_diff,
        "smem_max_tokens_threshold": FUSED_CLOS3_SMEM_MAX_TOKENS,
        "amp_bf16_fwd_bwd_exact": True,
        "b8_validation_ok": True,
        "gradcheck_f64_ok": True,
    }


def _self_test_biexp2d_cpu() -> dict[str, Any]:
    """Verify exact forward/backward parity, `gradcheck`, `FLT_MAX` representable adjoints (B7), and B8 guards."""
    torch.manual_seed(202609)
    max_fwd_diff = 0.0
    max_bwd_diff = 0.0

    for H, W in ((8, 8), (16, 16), (32, 32), (64, 64), (7, 13), (35, 41)):
        C = 8
        scan_ref = vis67.NormalizedBiExpScan2D(C, use_cuda_ext=False)
        x_ref = torch.randn(2, C, H, W, requires_grad=True)
        x_tst = x_ref.detach().clone().requires_grad_(True)
        y_ref = scan_ref(x_ref)
        y_tst = coalesced_biexp_scan_2d(x_tst, scan_ref.rhos_y, scan_ref.rhos_x, use_cuda_ext=False)
        max_fwd_diff = max(max_fwd_diff, float((y_ref - y_tst).abs().max().item()))
        dy = torch.randn_like(y_ref)
        y_ref.backward(dy)
        y_tst.backward(dy)
        max_bwd_diff = max(max_bwd_diff, float((x_ref.grad - x_tst.grad).abs().max().item()))

    # B7: Exact representable FLT_MAX adjoint checks (1-axis & 2-axis 65x3 / 3x65 tiled!)
    fmax = float(torch.finfo(torch.float32).max)
    max_flt_rel_err = 0.0
    for H_b, W_b, ry_v, rx_v, transposed, vec_vals in (
        (1, 3, 0.0, 0.2471, False, [fmax, 3.1636616e38, fmax]),
        (65, 3, 0.0, 0.2471, False, [fmax, 3.1636616e38, fmax]),
        (3, 1, 0.2471, 0.0, True, [fmax, 3.1636616e38, fmax]),
        (3, 65, 0.2471, 0.0, True, [fmax, 3.1636616e38, fmax]),
        (65, 3, 0.5, 0.5, False, [3.402820018375656e38, 2.7084113635995298e38, 3.402820018375656e38]),
        (3, 65, 0.5, 0.5, True, [3.402820018375656e38, 2.7084113635995298e38, 3.402820018375656e38]),
    ):
        x_b = torch.zeros(1, 1, H_b, W_b, dtype=torch.float32, requires_grad=True)
        ry_t = torch.tensor([ry_v], dtype=torch.float32)
        rx_t = torch.tensor([rx_v], dtype=torch.float32)
        y_b = coalesced_biexp_scan_2d(x_b, ry_t, rx_t, use_cuda_ext=False)
        dy_b = torch.zeros_like(y_b)
        vec3 = torch.tensor(vec_vals, dtype=torch.float32)
        if not transposed:
            dy_b[0, 0, :, :] = vec3.unsqueeze(0)
        else:
            dy_b[0, 0, :, :] = vec3.unsqueeze(1)
        y_b.backward(dy_b)
        if not torch.isfinite(x_b.grad).all().item():
            raise AssertionError(f"B7 BiExp2D representable FLT_MAX adjoint overflowed on ({H_b}x{W_b})!")
        # Compare against exact FP64 reference
        x64_r = torch.zeros(1, 1, H_b, W_b, dtype=torch.float64, requires_grad=True)
        y64_r = coalesced_biexp_scan_2d(x64_r, ry_t.double(), rx_t.double(), use_cuda_ext=False)
        y64_r.backward(dy_b.double())
        rel = float(((x_b.grad.double() - x64_r.grad).abs() / x64_r.grad.abs().clamp_min(1.0)).max().item())
        max_flt_rel_err = max(max_flt_rel_err, rel)
        if rel > 1e-6:
            raise AssertionError(f"B7 FLT_MAX adjoint precision drift on ({H_b}x{W_b}): rel={rel}")

    # B8: Non-floating inputs, rho.requires_grad=True, and empty spatial/batch/channel dims
    _expect_raises(
        ValueError,
        lambda: coalesced_biexp_scan_2d(torch.zeros(1, 2, 4, 4, dtype=torch.int64), torch.zeros(2), torch.zeros(2), use_cuda_ext=False),
        "B8 int64 BiExpScan2D input",
    )
    _expect_raises(
        ValueError,
        lambda: coalesced_biexp_scan_2d(torch.zeros(1, 2, 4, 4), torch.tensor([0.5, 0.5], requires_grad=True), torch.zeros(2), use_cuda_ext=False),
        "B8 rhos_y.requires_grad=True",
    )
    _expect_raises(
        ValueError,
        lambda: coalesced_biexp_scan_2d(torch.zeros(1, 2, 4, 4), torch.zeros(2), torch.tensor([0.5, 0.5], requires_grad=True), use_cuda_ext=False),
        "B8 rhos_x.requires_grad=True",
    )
    for e_shape in ((1, 2, 0, 4), (1, 2, 4, 0), (0, 2, 4, 4), (1, 0, 4, 4)):
        xe = torch.empty(e_shape, dtype=torch.float32, requires_grad=True)
        ry_e = torch.full((e_shape[1],), 0.5, dtype=torch.float32)
        rx_e = torch.full((e_shape[1],), 0.5, dtype=torch.float32)
        ye = coalesced_biexp_scan_2d(xe, ry_e, rx_e, use_cuda_ext=False)
        if tuple(ye.shape) != e_shape:
            raise AssertionError(f"B8 empty scan shape mismatch: {ye.shape} vs {e_shape}")
        ye.backward(torch.empty_like(ye))
        if xe.grad is None or tuple(xe.grad.shape) != e_shape:
            raise AssertionError(f"B8 empty scan backward grad shape mismatch for {e_shape}")

    # Strict FP64 gradcheck
    x64 = torch.randn(2, 4, 5, 7, dtype=torch.float64, requires_grad=True)
    ry64 = torch.tensor([0.0, 0.5, 0.875, 0.9375], dtype=torch.float64)
    rx64 = torch.tensor([0.0, 0.5, 0.875, 0.9375], dtype=torch.float64)
    ok = torch.autograd.gradcheck(
        lambda xx: coalesced_biexp_scan_2d(xx, ry64, rx64, use_cuda_ext=False),
        (x64,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    if not ok:
        raise AssertionError("BiExp2D gradcheck failed")
    if max_fwd_diff > 1e-6 or max_bwd_diff > 1e-6:
        raise AssertionError(f"BiExp2D parity drift: fwd={max_fwd_diff}, bwd={max_bwd_diff}")
    return {
        "max_fwd_diff": max_fwd_diff,
        "max_bwd_diff": max_bwd_diff,
        "flt_max_representable_rel_err": max_flt_rel_err,
        "b8_empty_and_guards_ok": True,
        "gradcheck_f64_ok": True,
    }


def _self_test_live_cuda() -> dict[str, Any]:
    """Run live GPU parity, `<= 6`-launch / `0`-sync / `0`-rebuild, AMP, and `FLT_MAX` checks on CUDA."""
    if not torch.cuda.is_available():
        return {"skipped": True, "reason": "CPU-only host"}

    torch.manual_seed(202610)
    dev = _canon_dev(torch.device("cuda"))
    ext = get_fast_cuda_ext(strict=True)
    assert ext is not None

    # 1. Batched ATG CUDA vs CPU reference across ALL 4 optimizer kinds + commit
    #    with changing LR & fresh grad pointers every step (verifies B2, B3, B4, B6!)
    p_c8 = nn.Parameter(torch.randn(2, 8, 8, 8, device=dev) * 0.2)
    p_c16 = nn.Parameter(torch.randn(2, 16, 16, 16, device=dev) * 0.15)
    p_emb = nn.Parameter(torch.randn(32, 128, device=dev) * 0.1)
    p_dw = nn.Parameter(torch.randn(32, 1, 4, device=dev) * 0.2)
    p_box = nn.Parameter(torch.linspace(-1.5, 1.5, 16, device=dev))
    p_bp16 = nn.Parameter(torch.randn(64, 96, device=dev) * 0.2)   # 24 tiles -> exercises 2D grid_y=16 wrap-around!
    p_bp32 = nn.Parameter(torch.randn(128, 128, device=dev) * 0.2) # 16 tiles -> saturates all 16 grid_y CTAs!
    p_bp64 = nn.Parameter(torch.randn(128, 64, device=dev) * 0.15)
    ps_gpu = [p_c8, p_c16, p_emb, p_dw, p_box, p_bp16, p_bp32, p_bp64]
    ps_cpu = [nn.Parameter(p.detach().cpu().clone()) for p in ps_gpu]

    def _mk_grps(ps, lr_scale=1.0):
        return [
            {"params": [ps[0], ps[1]], "kind": "clos3_block", "lr": 1e-2 * lr_scale, "weight_decay": 0.05,
             "beta": 0.9, "eps": 1e-12, "ns_steps": 5, "ns_order": "cubic", "nesterov": True,
             "rms_floor": 1e-3, "guard_gamma": 0.05, "ns_cadence": 3, "polar_lr_scale": 1.0},
            {"params": [ps[2]], "kind": "vocab_row", "lr": 1e-3 * lr_scale, "weight_decay": 0.01,
             "beta": 0.9, "eps": 1e-12, "nesterov": True, "rms_floor": 1e-3, "guard_gamma": 0.05},
            {"params": [ps[3]], "kind": "filter_dw", "lr": 1e-3 * lr_scale, "weight_decay": 0.0,
             "beta": 0.9, "eps": 1e-12, "nesterov": True, "rms_floor": 1e-3, "guard_gamma": 0.05},
            {"params": [ps[4]], "kind": "scalar_softsign", "lr": 5e-2 * lr_scale, "weight_decay": 0.0,
             "beta": 0.9, "eps": 1e-12, "nesterov": True, "guard_gamma": 0.05,
             "box_bounds": (-1.0, 1.0)},
            {"params": [ps[5]], "kind": "rect_matrix", "lr": 1e-3 * lr_scale, "weight_decay": 0.02,
             "beta": 0.9, "eps": 1e-12, "ns_steps": 6, "ns_order": "cubic", "nesterov": True,
             "rms_floor": 1e-3, "guard_gamma": 0.05, "ns_cadence": 2,
             "rect_block_size": 16, "block_polar_method": "ns"},
            {"params": [ps[6]], "kind": "rect_matrix", "lr": 1e-3 * lr_scale, "weight_decay": 0.02,
             "beta": 0.9, "eps": 1e-12, "ns_steps": 6, "ns_order": "quintic", "nesterov": True,
             "rms_floor": 1e-3, "guard_gamma": 0.05, "ns_cadence": 2,
             "rect_block_size": 32, "block_polar_method": "ns"},
            {"params": [ps[7]], "kind": "rect_matrix", "lr": 1e-3 * lr_scale, "weight_decay": 0.02,
             "beta": 0.9, "eps": 1e-12, "ns_steps": 6, "ns_order": "cubic", "nesterov": True,
             "rms_floor": 1e-3, "guard_gamma": 0.05, "ns_cadence": 2,
             "rect_block_size": 64, "block_polar_method": "ns"},
        ]

    st_gpu: dict[torch.Tensor, dict[str, Any]] = {}
    st_cpu: dict[torch.Tensor, dict[str, Any]] = {}
    disp_gpu = BatchedATGStepDispatcher(use_cuda_ext=True, strict_cuda=True)
    disp_cpu = BatchedATGStepDispatcher(use_cuda_ext=False)
    max_atg_diff = 0.0
    max_launches = 0
    steady_rebuilds = 0
    mk4_gpu_cache: dict[int, tuple[int, torch.Tensor]] = {}
    for step_i in range(5):
        lr_sc = 1.0 - 0.1 * step_i
        grps_gpu = _mk_grps(ps_gpu, lr_scale=lr_sc)
        grps_cpu = _mk_grps(ps_cpu, lr_scale=lr_sc)
        sign = -1.0 if step_i == 2 else 1.0
        prev_p_vers = [pg._version for pg in ps_gpu]
        prev_m_vers = [
            (dict.__getitem__(st_gpu[pg], "momentum")._version if pg in st_gpu else -1)
            for pg in ps_gpu
        ]
        for pg, pc in zip(ps_gpu, ps_cpu):
            g_cpu = torch.randn_like(pc) * (0.25 * sign)
            pc.grad = g_cpu
            pg.grad = g_cpu.to(dev)
        res_g = disp_gpu.step(grps_gpu, st_gpu)
        disp_cpu.step(grps_cpu, st_cpu)
        for idx_v, pg in enumerate(ps_gpu):
            if pg._version <= prev_p_vers[idx_v]:
                raise AssertionError(
                    f"CUDA batched commit failed to bump p[{idx_v}]._version on step {step_i}: "
                    f"{prev_p_vers[idx_v]} -> {pg._version}"
                )
            mom_cur = dict.__getitem__(st_gpu[pg], "momentum")
            if prev_m_vers[idx_v] >= 0 and mom_cur._version <= prev_m_vers[idx_v]:
                raise AssertionError(
                    f"CUDA batched commit failed to bump momentum[{idx_v}]._version on step {step_i}: "
                    f"{prev_m_vers[idx_v]} -> {mom_cur._version}"
                )
            # Simulate mk4's `_version`-keyed packed weight cache across >= 4 consecutive batched commits!
            c_ent = mk4_gpu_cache.get(id(pg))
            if c_ent is None or c_ent[0] != pg._version:
                mk4_gpu_cache[id(pg)] = (pg._version, pg.detach().clone())
            if not torch.equal(mk4_gpu_cache[id(pg)][1], pg.detach()):
                raise AssertionError(f"mk4-style CUDA weight cache stayed stale on p[{idx_v}] step {step_i}!")
        if step_i >= 1:
            max_launches = max(max_launches, int(res_g["cuda_launches"]))
            if res_g["backend"] != "cuda_batched" or res_g["cuda_launches"] > 6 or res_g["host_syncs"] != 0:
                raise AssertionError(f"Steady-state launch/sync budget violated on step {step_i}: {res_g}")
            if step_i >= 2:
                steady_rebuilds += int(res_g["descriptor_rebuilds"])
        for pg, pc in zip(ps_gpu, ps_cpu):
            max_atg_diff = max(max_atg_diff, float((pg.detach().cpu() - pc.detach()).abs().max().item()))
    if steady_rebuilds != 0:
        raise AssertionError(f"B6 expected 0 steady-state descriptor rebuilds on LR/grad change, got {steady_rebuilds}")

    # Verify batched_atg_commit_cuda C++ host checks reject mismatched dst_tensors length / total_elems
    dc_chk = disp_gpu._dev_cache["commit"]
    ctrs_chk = disp_gpu._get_counters(dev)
    _expect_raises(
        RuntimeError,
        lambda: ext.batched_atg_commit_cuda(
            dc_chk["dst"], dc_chk["src"], dc_chk["cum"], dc_chk["fp16"], dc_chk["active_step_ptrs"],
            ctrs_chk["bad_flag_pair"], ctrs_chk["tmp_rst_pair"], ctrs_chk["live_restarts"],
            ctrs_chk["nonfinite_skips"], ctrs_chk["global_step"], dc_chk["total"], 0, [],
        ),
        "batched_atg_commit_cuda empty dst_tensors mismatch",
    )
    _expect_raises(
        RuntimeError,
        lambda: ext.batched_atg_commit_cuda(
            dc_chk["dst"], dc_chk["src"], dc_chk["cum"], dc_chk["fp16"], dc_chk["active_step_ptrs"],
            ctrs_chk["bad_flag_pair"], ctrs_chk["tmp_rst_pair"], ctrs_chk["live_restarts"],
            ctrs_chk["nonfinite_skips"], ctrs_chk["global_step"], dc_chk["total"] + 1, 0, dc_chk["dst_tensors"],
        ),
        "batched_atg_commit_cuda total_elems mismatch",
    )

    # Verify CUDA atomic NaN rollback preserves params, momenta, and per-param state[p]["step"] with 0 host syncs!
    snap_gpu_p = [p.detach().clone() for p in ps_gpu]
    for idx, pg in enumerate(ps_gpu):
        g_nf = torch.randn_like(pg) * 0.1
        if idx == 1:
            g_nf.view(-1)[0] = float("nan")
        pg.grad = g_nf
    res_nf = disp_gpu.step(_mk_grps(ps_gpu, lr_scale=0.5), st_gpu)
    if res_nf["host_syncs"] != 0 or res_nf["cuda_launches"] > 6:
        raise AssertionError(f"CUDA NaN rollback violated zero-sync budget: {res_nf}")
    for pg, sp in zip(ps_gpu, snap_gpu_p):
        if not torch.equal(pg, sp) or st_gpu[pg]["step"] != 5:
            raise AssertionError(f"CUDA atomic NaN rollback mutated param or step={st_gpu[pg]['step']}!")
    tel_g = disp_gpu.get_telemetry(torch.device("cuda"))
    if tel_g["committed_step"] != 5 or tel_g["nonfinite_skips"] != 1:
        raise AssertionError(f"CUDA telemetry mismatch after NaN rollback: {tel_g}")

    # Verify sync_committed_step canonicalizes bare 'cuda' vs 'cuda:0' before any steps!
    disp_sync = BatchedATGStepDispatcher(use_cuda_ext=True)
    disp_sync.sync_committed_step(7, device=torch.device("cuda"))
    if disp_sync.get_telemetry(torch.device("cuda:0"))["committed_step"] != 7:
        raise AssertionError("B3 sync_committed_step('cuda') vs get_telemetry('cuda:0') mismatch!")

    # 2. Fused Clos3 CUDA vs PyTorch parity across FP32, FP16, FP16/BF16 AMP for:
    #    - strict_cuda=True SMEM kernel (M=76),
    #    - auto small-M SMEM path (M=16 <= FUSED_CLOS3_SMEM_MAX_TOKENS), AND
    #    - auto large-M cuBLAS Tensor-Core path (M=256 > FUSED_CLOS3_SMEM_MAX_TOKENS)!
    max_clos3_fwd = 0.0
    max_clos3_bwd = 0.0
    for in_f, out_f in ((128, 128), (256, 256), (128, 384), (384, 128)):
        for dt_mode in ("fp32", "fp16", "amp_fp16", "amp_bf16"):
            for seq_b, seq_t, force_smem in ((4, 19, True), (2, 8, False), (4, 64, False)):
                mod = v62.ClosMonarchLinear(in_f, out_f, factors=3).to(dev)
                bias = nn.Parameter(torch.randn(out_f, device=dev) * 0.1)
                x_r = torch.randn(seq_b, seq_t, in_f, device=dev)
                if dt_mode == "fp16":
                    mod = mod.half()
                    bias = nn.Parameter(bias.detach().half())
                    x_r = x_r.half()
                x_r = x_r.detach().requires_grad_(True)
                x_t = x_r.detach().clone().requires_grad_(True)
                b1_t = mod.b1.detach().clone().requires_grad_(True)
                b2_t = mod.b2.detach().clone().requires_grad_(True)
                b3_t = mod.b3.detach().clone().requires_grad_(True)
                bi_t = bias.detach().clone().requires_grad_(True)
                amp_en = dt_mode in ("amp_fp16", "amp_bf16")
                amp_dt = torch.float16 if dt_mode == "amp_fp16" else torch.bfloat16
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_en):
                    y_r = mod(x_r) + bias
                    y_t = fused_clos3_linear(
                        x_t, b1_t, b2_t, b3_t, bi_t,
                        in_features=in_f, out_features=out_f,
                        use_cuda_ext=True, strict_cuda=force_smem,
                    )
                if y_r.dtype != y_t.dtype:
                    raise AssertionError(f"B5 CUDA Clos3 dtype mismatch ({dt_mode}): {y_r.dtype} vs {y_t.dtype}")
                dy = torch.randn_like(y_r)
                y_r.backward(dy)
                y_t.backward(dy)
                if dt_mode == "fp32":
                    f_err = float((y_r - y_t).abs().max().item())
                    max_clos3_fwd = max(max_clos3_fwd, f_err)
                    for gr, gt in ((x_r.grad, x_t.grad), (mod.b1.grad, b1_t.grad), (mod.b2.grad, b2_t.grad), (mod.b3.grad, b3_t.grad), (bias.grad, bi_t.grad)):
                        b_err = float((gr - gt).abs().max().item())
                        max_clos3_bwd = max(max_clos3_bwd, b_err)
                        if (not force_smem) and (seq_b * seq_t > FUSED_CLOS3_SMEM_MAX_TOKENS) and b_err > 1e-6:
                            raise AssertionError(f"Large-M Tensor-Core Clos3 FP32 bwd drift > 1e-6: {b_err}")
                else:
                    fwd_tol = 2e-2
                    bwd_tol = 5e-2
                    if float((y_r - y_t).float().abs().max().item()) > fwd_tol:
                        raise AssertionError(f"B5 CUDA Clos3 ({dt_mode}) fwd drift exceeded {fwd_tol}")
                    for gr, gt in ((x_r.grad, x_t.grad), (mod.b1.grad, b1_t.grad), (mod.b2.grad, b2_t.grad), (mod.b3.grad, b3_t.grad), (bias.grad, bi_t.grad)):
                        if float((gr - gt).float().abs().max().item()) > bwd_tol:
                            raise AssertionError(f"B5 CUDA Clos3 ({dt_mode}) bwd drift exceeded {bwd_tol}")

    # 3. Coalesced BiExpScan2D CUDA vs reference across fused (<= 64x64), tiled (> 64), AND B7 FLT_MAX!
    max_biexp_fwd = 0.0
    max_biexp_bwd = 0.0
    for H, W in ((8, 8), (32, 32), (64, 64), (7, 13), (80, 96)):
        scan = vis67.NormalizedBiExpScan2D(16, use_cuda_ext=False).to(dev)
        x_r = torch.randn(2, 16, H, W, device=dev, requires_grad=True)
        x_t = x_r.detach().clone().requires_grad_(True)
        y_r = scan(x_r)
        y_t = coalesced_biexp_scan_2d(x_t, scan.rhos_y, scan.rhos_x, use_cuda_ext=True, strict_cuda=True)
        max_biexp_fwd = max(max_biexp_fwd, float((y_r - y_t).abs().max().item()))
        dy = torch.randn_like(y_r)
        y_r.backward(dy)
        y_t.backward(dy)
        max_biexp_bwd = max(max_biexp_bwd, float((x_r.grad - x_t.grad).abs().max().item()))

    fmax = float(torch.finfo(torch.float32).max)
    for H_b, W_b, ry_v, rx_v, transposed, vec_vals in (
        (1, 3, 0.0, 0.2471, False, [fmax, 3.1636616e38, fmax]),
        (65, 3, 0.0, 0.2471, False, [fmax, 3.1636616e38, fmax]),
        (3, 65, 0.2471, 0.0, True, [fmax, 3.1636616e38, fmax]),
        (65, 3, 0.5, 0.5, False, [3.402820018375656e38, 2.7084113635995298e38, 3.402820018375656e38]),
        (3, 65, 0.5, 0.5, True, [3.402820018375656e38, 2.7084113635995298e38, 3.402820018375656e38]),
    ):
        x_g = torch.zeros(1, 1, H_b, W_b, device=dev, dtype=torch.float32, requires_grad=True)
        ry_g = torch.tensor([ry_v], device=dev, dtype=torch.float32)
        rx_g = torch.tensor([rx_v], device=dev, dtype=torch.float32)
        y_g = coalesced_biexp_scan_2d(x_g, ry_g, rx_g, use_cuda_ext=True, strict_cuda=True)
        dy_g = torch.zeros_like(y_g)
        vec3 = torch.tensor(vec_vals, device=dev, dtype=torch.float32)
        dy_g[0, 0, :, :] = vec3.unsqueeze(1) if transposed else vec3.unsqueeze(0)
        y_g.backward(dy_g)
        if not torch.isfinite(x_g.grad).all().item():
            raise AssertionError(f"B7 CUDA BiExp2D FLT_MAX adjoint overflowed on ({H_b}x{W_b})!")

    if max_atg_diff > 1e-4 or max_clos3_fwd > 1e-4 or max_clos3_bwd > 5e-3 or max_biexp_fwd > 1e-5 or max_biexp_bwd > 1e-5:
        raise AssertionError(
            f"Live CUDA parity drift: atg={max_atg_diff}, clos3=({max_clos3_fwd},{max_clos3_bwd}), biexp=({max_biexp_fwd},{max_biexp_bwd})"
        )
    return {
        "skipped": False,
        "max_atg_launches_per_step": max_launches,
        "steady_state_descriptor_rebuilds": steady_rebuilds,
        "atg_host_syncs_per_step": 0,
        "version_bump_and_mk4_cache_invalidation_ok": True,
        "max_atg_cuda_vs_cpu_diff": max_atg_diff,
        "max_clos3_fwd_diff": max_clos3_fwd,
        "max_clos3_bwd_diff": max_clos3_bwd,
        "max_biexp_fwd_diff": max_biexp_fwd,
        "max_biexp_bwd_diff": max_biexp_bwd,
    }


def self_test() -> dict[str, Any]:
    res = {
        "offline_sm75": verify_sm75_fast_kernels_offline(check_gpp=True),
        "batched_atg_cpu": _self_test_batched_atg_cpu(),
        "fused_clos3_cpu": _self_test_fused_clos3_cpu(),
        "biexp2d_cpu": _self_test_biexp2d_cpu(),
        "live_cuda": _self_test_live_cuda(),
    }
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Chord v6.7 Standalone Fast SM 7.5 CUDA Kernels")
    parser.add_argument("--self-test", action="store_true", help="Run full offline SM 7.5 + CPU parity + gradcheck + CUDA self-test")
    args = parser.parse_args()
    if args.self_test:
        out = self_test()
        print(json.dumps(out, indent=2))
    else:
        print("Use --self-test to run offline SM 7.5 NVRTC/nvJitLink/g++ and parity verification.")


if __name__ == "__main__":
    main()
