# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.7 Fully Fused CUDA Training Megakernel (`ChordV67` + `ChordATGOptim O6`).

Unifies ALL hot-path forward, backward, and 100%-AdamW-free optimizer kernels so Chord v6.7
iterates at full theoretical GPU speed (zero Python loops, zero GPU->CPU syncs in the step):

  1. Backbone & Vision Compute Fusion (reusing audited Megakernel V3/V4.1):
     - WMMA Tensor Core `ClosMonarchLinear` across BOTH the 52 backbone maps (`16x16`) AND
       the 37 `ChordVisionV67` maps (`8x8`/`16x16`),
     - Fused WMMA `StructuredSwiGLUV62` across BOTH backbone & `ChordVisionBlockV67` FFNs,
     - Fused `RMSNorm`, 4x4 register-tiled Householder Delta V3, document/event Window V4,
       FP64 segmented Pointer V4, Checked Q30 Reversible Rails, and WMMA Flash Semantic V4.1,
     - Block-shared `invZ` zero-`powf` `O(P)` `NormalizedBiExpScan2D` CUDA forward/backward.
  2. Fully Fused `ChordATGOptim O6` (`4N` exact bytes) CUDA Kernels (`chord_v67_atg_optim`):
     - `atg_clos3_o6_step_kernel<P_T, G_T, K>` (`K in {8, 16}`): 1 warp per square block in
       padded SMEM running momentum + Nesterov + overflow-safe Frobenius norm + cubic OR
       monotone-quintic Newton-Schulz + inline alignment guard (`atgGuardedGroupStep` with
       in-SMEM fallback NS, zero extra launch!) + 3-leg WD + FP16/FP32 param update with
       ZERO `block_rms` buffer (`4N` exact bytes!).
     - `atg_rowwise_o6_step_kernel<P_T, G_T>`: 1 warp per row/channel for Geometry C
       (`vocab_row`, `head_row`, `tied_vocab_row`, `pos_row`) AND Geometry D1 (`filter_dw`),
       with local-memory / register-cached path for `D <= 256` and inline alignment guard.
     - `atg_softsign_o6_step_kernel<P_T, G_T>`: 1 thread per element for Geometry D2
       (`scalar_softsign`) with exact Lean capped soft-sign `e / max(|e|, f)`, inline guard,
       and permanent hard-box clamp `[box_lo, box_hi]` (`rail_norm`, `log_tau`, `null_logit`).
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import dataclasses
import hashlib
import json
import math
import os
import sys
import types
import weakref
from pathlib import Path
from typing import Any

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V65_DIR = REPO_ROOT / "benchmarks" / "v6_5_colab"
V66_DIR = REPO_ROOT / "benchmarks" / "v6_6_colab"
V67_DIR = Path(__file__).resolve().parent
for _d in (V61_DIR, V65_DIR, V66_DIR, V67_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v62 as v62  # noqa: E402
import models_dense as md  # noqa: E402
import optim_chord_v67 as opt67  # noqa: E402
import vision_chord_v67 as vis67  # noqa: E402


_V67_ATG_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <c10/util/Half.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <>
__device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half_rn(v); }

__device__ __forceinline__ float warp_allreduce_sum_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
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

__device__ __forceinline__ int warp_allreduce_sum_i(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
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

// ============================================================================
// Exact 256-Bit Integer Squared-Norm Threshold for Canonical `eps = 1e-12`
// (`eps = 0.0` uses exact nonzero test; exotic `eps` routes to Python Fraction, closes A7 #4!).
// ============================================================================

__device__ __forceinline__ void v67_u256_accum_f32(
    uint64_t& a0, uint64_t& a1, uint64_t& a2, uint64_t& a3, float val
) {
    uint32_t u = __float_as_uint(val) & 0x7fffffffu;
    if (u != 0u) {
        uint32_t exp_b = (u >> 23) & 0xffu;
        uint32_t frac = u & 0x7fffffu;
        uint64_t mant = (exp_b == 0u) ? static_cast<uint64_t>(frac) : static_cast<uint64_t>((1u << 23) | frac);
        int sh = (exp_b == 0u) ? 0 : static_cast<int>(exp_b - 1u);
        uint64_t m2 = mant * mant;
        int bit_pos = 2 * sh;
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

__device__ __forceinline__ void v67_u256_warp_reduce(
    uint64_t& a0, uint64_t& a1, uint64_t& a2, uint64_t& a3
) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint64_t b0 = __shfl_xor_sync(0xffffffffu, a0, off);
        uint64_t b1 = __shfl_xor_sync(0xffffffffu, a1, off);
        uint64_t b2 = __shfl_xor_sync(0xffffffffu, a2, off);
        uint64_t b3 = __shfl_xor_sync(0xffffffffu, a3, off);
        uint64_t s0 = a0 + b0; uint64_t c0 = (s0 < a0) ? 1ull : 0ull;
        uint64_t s1 = a1 + b1; uint64_t c1 = (s1 < a1) ? 1ull : 0ull;
        uint64_t t1 = s1 + c0; c1 += (t1 < s1) ? 1ull : 0ull;
        uint64_t s2 = a2 + b2; uint64_t c2 = (s2 < a2) ? 1ull : 0ull;
        uint64_t t2 = s2 + c1; c2 += (t2 < s2) ? 1ull : 0ull;
        a0 = s0; a1 = t1; a2 = t2; a3 = a3 + b3 + c2;
    }
}

__device__ __forceinline__ bool v67_u256_gt_1e12(
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3
) {
    // Exact floor(2^298 / 10^24) with nonzero remainder -> exact ||x||_F > 1e-12 iff sum > T!
    constexpr uint64_t T0 = 0xae79d0286791a392ull;
    constexpr uint64_t T1 = 0xb393c9aa16bc61b0ull;
    constexpr uint64_t T2 = 0x6a23a9da96249354ull;
    constexpr uint64_t T3 = 0x0000000004d5f0a6ull;
    if (a3 != T3) return a3 > T3;
    if (a2 != T2) return a2 > T2;
    if (a1 != T1) return a1 > T1;
    return a0 > T0;
}

__device__ __forceinline__ double rms_trust_dev_d(double frob_norm, double frob_floor) {
    if (frob_floor <= 0.0) return 1.0;
    return fmin(1.0, fmax(0.0, __ddiv_rn(frob_norm, frob_floor)));
}

__device__ __forceinline__ double soft_sign_dev_d(double v, double ss_floor) {
    if (!isfinite(v)) return static_cast<double>(NAN);
    if (ss_floor <= 0.0) return (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
    return __ddiv_rn(v, fmax(fabs(v), ss_floor));
}

// ============================================================================
// KERNEL 1: Fused Warp-Level Clos-3 O6 (`4N` exact bytes) + Cubic/Quintic NS
//           + FP64 Alignment Guard + Staged Two-Phase Atomic Output (`closes A1/A3/A7`)
// ============================================================================

template <int K, int COLS_PER_LANE, int KP>
__device__ __forceinline__ void run_ns_smem(
    float (&X_w)[K][KP],
    float (&G_w)[K][KP],
    int r, int c0, int ns_steps, bool is_quintic
) {
    for (int st = 0; st < ns_steps; ++st) {
        float g_reg[COLS_PER_LANE];
        #pragma unroll
        for (int j = 0; j < COLS_PER_LANE; ++j) g_reg[j] = 0.0f;
        #pragma unroll
        for (int p = 0; p < K; ++p) {
            float xr = X_w[p][r];
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) {
                g_reg[j] = __fmaf_rn(xr, X_w[p][c0 + j], g_reg[j]);
            }
        }

        if (!is_quintic) {
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) {
                int col = c0 + j;
                float diag = (r == col) ? 1.5f : 0.0f;
                G_w[r][col] = __fmaf_rn(-0.5f, g_reg[j], diag);
            }
            __syncwarp();
            float x_reg[COLS_PER_LANE];
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) x_reg[j] = 0.0f;
            #pragma unroll
            for (int p = 0; p < K; ++p) {
                float xp = X_w[r][p];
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
            #pragma unroll
            for (int p = 0; p < K; ++p) {
                float grp = G_w[r][p];
                #pragma unroll
                for (int j = 0; j < COLS_PER_LANE; ++j) {
                    g2_reg[j] = __fmaf_rn(grp, G_w[p][c0 + j], g2_reg[j]);
                }
            }
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) {
                int col = c0 + j;
                float diag = (r == col) ? 15.0f : 0.0f;
                G_w[r][col] = 0.125f * (diag - 10.0f * g_reg[j] + 3.0f * g2_reg[j]);
            }
            __syncwarp();
            float x_reg[COLS_PER_LANE];
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) x_reg[j] = 0.0f;
            #pragma unroll
            for (int p = 0; p < K; ++p) {
                float xp = X_w[r][p];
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

template <int K, int COLS_PER_LANE, int KP>
__device__ __forceinline__ bool clos3_check_pd_smem(
    const float (&X_w)[K][KP],
    double (&L_w)[K][KP],
    int lane,
    int r,
    int c0,
    double alpha_sq
) {
    #pragma unroll
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const int col = c0 + j;
        double acc = 0.0;
        #pragma unroll
        for (int p = 0; p < K; ++p) {
            acc = __dadd_rn(acc, __dmul_rn(static_cast<double>(X_w[p][r]), static_cast<double>(X_w[p][col])));
        }
        L_w[r][col] = (r == col) ? __dsub_rn(alpha_sq, acc) : (-acc);
    }
    __syncwarp();
    int pd_ok = 1;
    if (lane == 0) {
        for (int i = 0; i < K; ++i) {
            double diag = L_w[i][i];
            if (!(diag > 1.0e-14)) {
                pd_ok = 0;
                break;
            }
            double inv_d = __ddiv_rn(1.0, __dsqrt_rn(diag));
            for (int j = i + 1; j < K; ++j) {
                L_w[i][j] = __dmul_rn(L_w[i][j], inv_d);
            }
            for (int r2 = i + 1; r2 < K; ++r2) {
                double lik = L_w[i][r2];
                for (int c2 = r2; c2 < K; ++c2) {
                    L_w[r2][c2] = __dsub_rn(L_w[r2][c2], __dmul_rn(lik, L_w[i][c2]));
                }
            }
        }
    }
    pd_ok = __shfl_sync(0xffffffffu, pd_ok, 0);
    __syncwarp();
    return pd_ok != 0;
}

template <int K, int COLS_PER_LANE, int KP>
__device__ __forceinline__ void clos3_inward_cap_smem(
    float (&X_w)[K][KP],
    double (&L_w)[K][KP],
    int lane,
    int r,
    int c0
) {
    // Higham outward spectral-norm enclosure + exact generalized-permutation fast path (closes #5!)
    constexpr int LANES_PER_ROW = 32 / K;
    constexpr double EPS_MAT = static_cast<double>((6 * K + 16) * K) * 1.1102230246251565e-16;
    double max_abs_d = 0.0;
    int row_nz = 0;
    int col_nz = 0;
    double row_abs = 0.0;
    #pragma unroll
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const int col = c0 + j;
        const float x_rc = X_w[r][col];
        const float x_cr = X_w[col][r];
        max_abs_d = fmax(max_abs_d, fabs(static_cast<double>(x_rc)));
        if (x_rc != 0.0f) row_nz += 1;
        if (x_cr != 0.0f) col_nz += 1;
        double acc = 0.0;
        #pragma unroll
        for (int p = 0; p < K; ++p) {
            acc = __dadd_rn(acc, __dmul_rn(static_cast<double>(X_w[p][r]), static_cast<double>(X_w[p][col])));
        }
        row_abs = __dadd_rn(row_abs, fabs(acc));
    }
    #pragma unroll
    for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) {
        row_abs = __dadd_rn(row_abs, __shfl_xor_sync(0xffffffffu, row_abs, off));
        row_nz += __shfl_xor_sync(0xffffffffu, row_nz, off);
        col_nz += __shfl_xor_sync(0xffffffffu, col_nz, off);
    }
    const bool diag_like = (__all_sync(0xffffffffu, (row_nz <= 1 && col_nz <= 1) ? 1 : 0) != 0);
    max_abs_d = warp_allreduce_max_d(max_abs_d);
    if (diag_like) {
        if (max_abs_d <= 1.0) {
            return;
        }
        const double inv_sc = __ddiv_rn(1.0, __dmul_rn(max_abs_d, 1.0 + 4.0e-7));
        #pragma unroll
        for (int j = 0; j < COLS_PER_LANE; ++j) {
            const int col = c0 + j;
            X_w[r][col] = static_cast<float>(__dmul_rn(static_cast<double>(X_w[r][col]), inv_sc));
        }
        __syncwarp();
        return;
    }
    const double gersh_d = warp_allreduce_max_d(row_abs);
    const double gersh_ub_d = __dmul_rn(gersh_d, 1.0 + EPS_MAT);
    if (gersh_ub_d <= 1.0) {
        return;
    }
    if (clos3_check_pd_smem<K, COLS_PER_LANE, KP>(X_w, L_w, lane, r, c0, 1.0 - EPS_MAT)) {
        return;
    }
    double lo = 1.0;
    double hi = __dmul_rn(__dsqrt_rn(gersh_ub_d), 1.0 + 1.0e-6);
    for (int it = 0; it < 20; ++it) {
        double mid = __dmul_rn(0.5, __dadd_rn(lo, hi));
        double m2 = __dmul_rn(mid, mid);
        double alpha_sq = __dsub_rn(m2, __dmul_rn(m2, EPS_MAT));
        if (clos3_check_pd_smem<K, COLS_PER_LANE, KP>(X_w, L_w, lane, r, c0, alpha_sq)) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    const double inv_sc = __ddiv_rn(1.0, __dmul_rn(hi, 1.0 + 1.0e-6));
    #pragma unroll
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        const int col = c0 + j;
        X_w[r][col] = static_cast<float>(__dmul_rn(static_cast<double>(X_w[r][col]), inv_sc));
    }
    __syncwarp();
}

template <typename P_T, typename G_T, int K>
__global__ void __launch_bounds__(128, 3)
atg_clos3_o6_step_kernel(
    const P_T* __restrict__ PARAM_IN,    // [N_blk, K, K]
    P_T* __restrict__ PARAM_OUT,         // [N_blk, K, K]
    const G_T* __restrict__ GRAD,        // [N_blk, K, K]
    const float* __restrict__ MOM_IN,    // [N_blk, K, K] FP32
    float* __restrict__ MOM_OUT,         // [N_blk, K, K] FP32
    unsigned long long* __restrict__ RESTART_CNT,  // [1] optional
    int32_t* __restrict__ BAD_FLAG,                // [1] optional atomic nonfinite flag
    int n_blk,
    float wd_mul, bool apply_wd,
    float beta, float one_m_beta, double eps,
    double step_scale, int ns_steps, bool is_quintic, bool nesterov,
    double frob_floor, double guard_gamma
) {
    static_assert(K == 8 || K == 16, "K must be 8 or 16");
    constexpr int LANES_PER_ROW = 32 / K;
    constexpr int COLS_PER_LANE = K / LANES_PER_ROW;
    constexpr int KP = K + 1;

    // 13,056 B at K=16 (3 CTAs/SM = 38.25 KB <= 48 KB Turing SMEM limit, 0 spills!)
    // Per-warp union eliminates all inter-warp SMEM overlap across run_ns_smem / clos3_inward_cap_smem (closes #1!)
    __shared__ float X_s[4][K][KP];
    union WarpClos3Scratch {
        float G[K][KP];
        double L[K][KP];
    };
    __shared__ WarpClos3Scratch scratch[4];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + warp_id;
    if (blk >= n_blk) return;

    const int r = lane / LANES_PER_ROW;
    const int c0 = (lane % LANES_PER_ROW) * COLS_PER_LANE;
    const int64_t blk_off = static_cast<int64_t>(blk) * (K * K);

    float g_reg[COLS_PER_LANE];
    float m_reg[COLS_PER_LANE];
    float ge_reg[COLS_PER_LANE];
    float p_reg[COLS_PER_LANE];
    bool lane_fin_in = true;
    float max_e = 0.0f;
    #pragma unroll
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        int col = c0 + j;
        int64_t idx = blk_off + r * K + col;
        float g = to_f32<G_T>(GRAD[idx]);
        float m_old = MOM_IN[idx];
        float p_old = to_f32<P_T>(PARAM_IN[idx]);
        float m = __fadd_rn(__fmul_rn(beta, m_old), __fmul_rn(one_m_beta, g));
        float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
        g_reg[j] = g;
        m_reg[j] = m;
        ge_reg[j] = ge;
        p_reg[j] = p_old;
        if ((!isfinite(g)) || (!isfinite(m_old)) || (!isfinite(p_old)) || (!isfinite(m)) || (!isfinite(ge))) {
            lane_fin_in = false;
        }
        max_e = fmaxf(max_e, fabsf(ge));
    }
    if (__all_sync(0xffffffffu, lane_fin_in ? 1 : 0) == 0) {
        if (lane == 0 && BAD_FLAG != nullptr) atomicOr(BAD_FLAG, 1);
        return;
    }

    max_e = warp_allreduce_max_f(max_e);
    const bool nz_e = (max_e > 0.0f);
    const float safe_se = nz_e ? max_e : 1.0f;
    const double safe_se_d = static_cast<double>(safe_se);
    double sq_se_d = 0.0;
    #pragma unroll
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        double gsd = nz_e ? __ddiv_rn(static_cast<double>(ge_reg[j]), safe_se_d) : 0.0;
        double gsd2 = __dmul_rn(gsd, gsd);
        sq_se_d = (j == 0) ? gsd2 : __dadd_rn(sq_se_d, gsd2);
    }
    const double frob_se_d = nz_e ? __dsqrt_rn(warp_allreduce_sum_d(sq_se_d)) : 0.0;
    const double frob_ed = nz_e ? __dmul_rn(frob_se_d, safe_se_d) : 0.0;
    bool active = (eps == 0.0) ? nz_e : (nz_e && (frob_ed > eps));
    if (nz_e && (eps == 1e-12) && (static_cast<double>(max_e) < 2.0e-12) && (frob_ed >= 0.5e-12) && (frob_ed <= 2.0e-12)) {
        uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull, a3 = 0ull;
        #pragma unroll
        for (int j = 0; j < COLS_PER_LANE; ++j) {
            v67_u256_accum_f32(a0, a1, a2, a3, ge_reg[j]);
        }
        v67_u256_warp_reduce(a0, a1, a2, a3);
        active = v67_u256_gt_1e12(a0, a1, a2, a3);
    }

    #pragma unroll
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        double gsd = active ? __ddiv_rn(static_cast<double>(ge_reg[j]), safe_se_d) : 0.0;
        X_s[warp_id][r][c0 + j] = active ? static_cast<float>(__ddiv_rn(gsd, frob_se_d)) : 0.0f;
    }
    __syncwarp();

    if (active) {
        run_ns_smem<K, COLS_PER_LANE, KP>(X_s[warp_id], scratch[warp_id].G, r, c0, ns_steps, is_quintic);
        clos3_inward_cap_smem<K, COLS_PER_LANE, KP>(X_s[warp_id], scratch[warp_id].L, lane, r, c0);
    }

    double h_eff_d = rms_trust_dev_d(frob_ed, frob_floor);

    if (guard_gamma > 0.0 || frob_floor > 0.0) {
        float max_g = 0.0f;
        #pragma unroll
        for (int j = 0; j < COLS_PER_LANE; ++j) {
            max_g = fmaxf(max_g, fabsf(g_reg[j]));
        }
        max_g = warp_allreduce_max_f(max_g);
        const bool nz_g = (max_g > 0.0f);
        const double safe_sg_d = nz_g ? static_cast<double>(max_g) : 1.0;
        double sq_sg_d = 0.0;
        int g_nnz_lane = 0;
        #pragma unroll
        for (int j = 0; j < COLS_PER_LANE; ++j) {
            double gsd = nz_g ? __ddiv_rn(static_cast<double>(g_reg[j]), safe_sg_d) : 0.0;
            if (g_reg[j] != 0.0f) g_nnz_lane += 1;
            double gsd2 = __dmul_rn(gsd, gsd);
            sq_sg_d = (j == 0) ? gsd2 : __dadd_rn(sq_sg_d, gsd2);
        }
        const int g_nnz_tot = warp_allreduce_sum_i(g_nnz_lane);
        const double frob_sg_d = nz_g ? __dsqrt_rn(warp_allreduce_sum_d(sq_sg_d)) : 0.0;
        const double frob_gd = nz_g ? __dmul_rn(frob_sg_d, safe_sg_d) : 0.0;
        const double h_g_d = rms_trust_dev_d(frob_gd, frob_floor);
        h_eff_d = fmax(0.0, fmin(h_eff_d, h_g_d));

        if (guard_gamma > 0.0) {
            // Certified lower/upper FP64 alignment enclosure on BOTH sides (closes R6-3!)
            constexpr double U64 = 1.1102230246251565e-16;
            constexpr double SUB64 = 4.9406564584124654e-324;
            constexpr double D_ELEM = static_cast<double>(K * K);
            const double frob_sg_ub = (g_nnz_tot <= 1) ? (nz_g ? 1.0 : 0.0) : __dmul_rn(frob_sg_d, 1.0 + (D_ELEM + 16.0) * U64);
            const double frob_gd_ub = (g_nnz_tot <= 1) ? (nz_g ? safe_sg_d : 0.0) : __dmul_rn(__dmul_rn(frob_sg_ub, safe_sg_d), 1.0 + 4.0 * U64);
            const double h_g_ub = (frob_floor > 0.0) ? fmin(1.0, fmax(0.0, __dmul_rn(__ddiv_rn(frob_gd_ub, frob_floor), 1.0 + 4.0 * U64))) : 1.0;
            const double eff_step_g_ub = __dadd_rn(__dmul_rn(__dmul_rn(h_g_ub, step_scale), 1.0 + 8.0 * U64), 4.0 * SUB64);
            const double lhs_ub = (step_scale > 0.0)
                ? __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, eff_step_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64)
                : __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, h_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64);

            const float eff_step_cand_f = static_cast<float>(__dmul_rn(h_eff_d, step_scale));
            double ip_part_d = 0.0;
            double abs_ip_part_d = 0.0;
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) {
                double gsd = nz_g ? __ddiv_rn(static_cast<double>(g_reg[j]), safe_sg_d) : 0.0;
                float u_cf = active ? X_s[warp_id][r][c0 + j] : 0.0f;
                double term = (step_scale > 0.0)
                    ? static_cast<double>(__fmul_rn(eff_step_cand_f, u_cf))
                    : static_cast<double>(u_cf);
                double pr = __dmul_rn(gsd, term);
                ip_part_d = __dadd_rn(ip_part_d, pr);
                abs_ip_part_d = __dadd_rn(abs_ip_part_d, fabs(pr));
            }
            const double ip_d = warp_allreduce_sum_d(ip_part_d);
            const double abs_ip_d = warp_allreduce_sum_d(abs_ip_part_d);
            const double ip_lb = __dsub_rn(__dsub_rn(ip_d, __dmul_rn((D_ELEM + 16.0) * U64, abs_ip_d)), 4.0 * (D_ELEM + 2.0) * SUB64);
            double rhs_lb = ip_lb;
            if (step_scale <= 0.0) {
                const double h_fd = static_cast<double>(static_cast<float>(h_eff_d));
                const double hip = __dmul_rn(h_fd, ip_lb);
                rhs_lb = __dsub_rn(__dsub_rn(hip, __dmul_rn(4.0 * U64, fabs(hip))), 4.0 * SUB64);
            }
            const bool ok = (!nz_g) || ((h_eff_d >= 0.0) && isfinite(rhs_lb) && isfinite(lhs_ub) && (rhs_lb >= lhs_ub));
            if (!ok) {
                if (lane == 0 && RESTART_CNT != nullptr) {
                    atomicAdd(RESTART_CNT, 1ull);
                }
                #pragma unroll
                for (int j = 0; j < COLS_PER_LANE; ++j) {
                    double gsd = __ddiv_rn(static_cast<double>(g_reg[j]), safe_sg_d);
                    X_s[warp_id][r][c0 + j] = static_cast<float>(__ddiv_rn(gsd, frob_sg_d));
                }
                __syncwarp();
                run_ns_smem<K, COLS_PER_LANE, KP>(X_s[warp_id], scratch[warp_id].G, r, c0, ns_steps, false);
                clos3_inward_cap_smem<K, COLS_PER_LANE, KP>(X_s[warp_id], scratch[warp_id].L, lane, r, c0);

                // Validate ACTUAL FP32 executed fallback delta with certified enclosure; promote or abort (closes R6-3/#4!)
                const float eff_step_fb_f = static_cast<float>(__dmul_rn(h_g_d, step_scale));
                double ip_fb_part_d = 0.0;
                double abs_fb_part_d = 0.0;
                #pragma unroll
                for (int j = 0; j < COLS_PER_LANE; ++j) {
                    double gsd = __ddiv_rn(static_cast<double>(g_reg[j]), safe_sg_d);
                    float u_ff = X_s[warp_id][r][c0 + j];
                    double term = (step_scale > 0.0)
                        ? static_cast<double>(__fmul_rn(eff_step_fb_f, u_ff))
                        : static_cast<double>(u_ff);
                    double pr = __dmul_rn(gsd, term);
                    ip_fb_part_d = __dadd_rn(ip_fb_part_d, pr);
                    abs_fb_part_d = __dadd_rn(abs_fb_part_d, fabs(pr));
                }
                const double ip_fb_d = warp_allreduce_sum_d(ip_fb_part_d);
                const double abs_fb_d = warp_allreduce_sum_d(abs_fb_part_d);
                const double ip_fb_lb = __dsub_rn(__dsub_rn(ip_fb_d, __dmul_rn((D_ELEM + 16.0) * U64, abs_fb_d)), 4.0 * (D_ELEM + 2.0) * SUB64);
                double rhs_fb_lb = ip_fb_lb;
                if (step_scale <= 0.0) {
                    const double hg_fd = static_cast<double>(static_cast<float>(h_g_d));
                    const double hip_fb = __dmul_rn(hg_fd, ip_fb_lb);
                    rhs_fb_lb = __dsub_rn(__dsub_rn(hip_fb, __dmul_rn(4.0 * U64, fabs(hip_fb))), 4.0 * SUB64);
                }
                const bool fb_ok = (h_g_d >= 0.0) && isfinite(rhs_fb_lb) && isfinite(lhs_ub) && (rhs_fb_lb >= lhs_ub);
                if (!fb_ok) {
                    double fn_sq_d = 0.0;
                    double fn_max_d = 0.0;
                    int fn_nnz_lane = 0;
                    #pragma unroll
                    for (int j = 0; j < COLS_PER_LANE; ++j) {
                        double gsd = __ddiv_rn(static_cast<double>(g_reg[j]), safe_sg_d);
                        double ur = static_cast<double>(static_cast<float>(__ddiv_rn(gsd, frob_sg_d)));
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
                    double fn_denom_d = frob_sg_d;
                    if (fn_ub_d > 1.0) {
                        fn_denom_d = __dmul_rn(frob_sg_d, __dmul_rn(fn_ub_d, 1.0 + 4.0e-7));
                    }
                    double ip_fn_part_d = 0.0;
                    double abs_fn_part_d = 0.0;
                    #pragma unroll
                    for (int j = 0; j < COLS_PER_LANE; ++j) {
                        double gsd = __ddiv_rn(static_cast<double>(g_reg[j]), safe_sg_d);
                        float u_fn = static_cast<float>(__ddiv_rn(gsd, fn_denom_d));
                        X_s[warp_id][r][c0 + j] = u_fn;
                        double term = (step_scale > 0.0)
                            ? static_cast<double>(__fmul_rn(eff_step_fb_f, u_fn))
                            : static_cast<double>(u_fn);
                        double pr = __dmul_rn(gsd, term);
                        ip_fn_part_d = __dadd_rn(ip_fn_part_d, pr);
                        abs_fn_part_d = __dadd_rn(abs_fn_part_d, fabs(pr));
                    }
                    __syncwarp();
                    const double ip_fn_d = warp_allreduce_sum_d(ip_fn_part_d);
                    const double abs_fn_d = warp_allreduce_sum_d(abs_fn_part_d);
                    const double ip_fn_lb = __dsub_rn(__dsub_rn(ip_fn_d, __dmul_rn((D_ELEM + 16.0) * U64, abs_fn_d)), 4.0 * (D_ELEM + 2.0) * SUB64);
                    double rhs_fn_lb = ip_fn_lb;
                    if (step_scale <= 0.0) {
                        const double hg_fd = static_cast<double>(static_cast<float>(h_g_d));
                        const double hip_fn = __dmul_rn(hg_fd, ip_fn_lb);
                        rhs_fn_lb = __dsub_rn(__dsub_rn(hip_fn, __dmul_rn(4.0 * U64, fabs(hip_fn))), 4.0 * SUB64);
                    }
                    const bool fn_ok = (h_g_d >= 0.0) && isfinite(rhs_fn_lb) && isfinite(lhs_ub) && (rhs_fn_lb >= lhs_ub);
                    if (!fn_ok) {
                        if (lane == 0 && BAD_FLAG != nullptr) atomicOr(BAD_FLAG, 1);
                        return;
                    }
                }
                active = true;
                h_eff_d = h_g_d;
            }
        }
    }

    const float eff_step = static_cast<float>(__dmul_rn(h_eff_d, step_scale));
    P_T out_p[COLS_PER_LANE];
    bool lane_fin_out = true;
    #pragma unroll
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        int col = c0 + j;
        float pv = p_reg[j];
        if (apply_wd) pv = __fmul_rn(pv, wd_mul);
        float upd = active ? X_s[warp_id][r][col] : 0.0f;
        float delta = __fmul_rn(eff_step, upd);
        pv = __fadd_rn(pv, -delta);
        out_p[j] = from_f32<P_T>(pv);
        if (!isfinite(to_f32<P_T>(out_p[j]))) lane_fin_out = false;
    }
    if (__all_sync(0xffffffffu, lane_fin_out ? 1 : 0) == 0) {
        if (lane == 0 && BAD_FLAG != nullptr) atomicOr(BAD_FLAG, 1);
        return;
    }
    #pragma unroll
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        int col = c0 + j;
        int64_t idx = blk_off + r * K + col;
        MOM_OUT[idx] = m_reg[j];
        PARAM_OUT[idx] = out_p[j];
    }
}

// ============================================================================
// KERNEL 2: Fused Warp-Per-Row O6 Dual Kernel (Geometry C rows + Geometry D1 filter_dw)
// Exact 256-bit 1e-12 threshold, measured FP64 inward unit norm & executed-delta guard (`closes A1 #2 & #3`)!
// ============================================================================

template <typename P_T, typename G_T>
__global__ void atg_rowwise_o6_step_kernel(
    const P_T* __restrict__ PARAM_IN,
    P_T* __restrict__ PARAM_OUT,
    const G_T* __restrict__ GRAD,
    const float* __restrict__ MOM_IN,
    float* __restrict__ MOM_OUT,
    unsigned long long* __restrict__ RESTART_CNT,
    int32_t* __restrict__ BAD_FLAG,
    int n_rows, int D,
    float wd_mul, bool apply_wd,
    float beta, float one_m_beta, double eps,
    double r_star, bool nesterov,
    double frob_floor, double guard_gamma
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= n_rows) return;
    const int64_t D64 = static_cast<int64_t>(D);
    const int64_t row_off = static_cast<int64_t>(row) * D64;

    if (D <= 256) {
        float g_buf[8];
        float m_buf[8];
        float ge_buf[8];
        float p_buf[8];
        bool fin_in = true;
        float max_e = 0.0f, max_g = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = lane + (k << 5);
            if (c < D) {
                int64_t idx = row_off + c;
                float g = to_f32<G_T>(GRAD[idx]);
                float m_old = MOM_IN[idx];
                float p_old = to_f32<P_T>(PARAM_IN[idx]);
                float m = __fadd_rn(__fmul_rn(beta, m_old), __fmul_rn(one_m_beta, g));
                float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                g_buf[k] = g;
                m_buf[k] = m;
                ge_buf[k] = ge;
                p_buf[k] = p_old;
                if ((!isfinite(g)) || (!isfinite(m_old)) || (!isfinite(p_old)) || (!isfinite(m)) || (!isfinite(ge))) {
                    fin_in = false;
                }
                max_e = fmaxf(max_e, fabsf(ge));
                max_g = fmaxf(max_g, fabsf(g));
            } else {
                g_buf[k] = 0.0f;
                m_buf[k] = 0.0f;
                ge_buf[k] = 0.0f;
                p_buf[k] = 0.0f;
            }
        }
        if (__all_sync(0xffffffffu, fin_in ? 1 : 0) == 0) {
            if (lane == 0 && BAD_FLAG != nullptr) atomicOr(BAD_FLAG, 1);
            return;
        }

        max_e = warp_allreduce_max_f(max_e);
        const bool nz_e = (max_e > 0.0f);
        const double safe_se_d = nz_e ? static_cast<double>(max_e) : 1.0;
        double sq_ed = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (lane + (k << 5) < D) {
                double gsd = nz_e ? __ddiv_rn(static_cast<double>(ge_buf[k]), safe_se_d) : 0.0;
                sq_ed = __dadd_rn(sq_ed, __dmul_rn(gsd, gsd));
            }
        }
        const double frob_se_d = nz_e ? __dsqrt_rn(warp_allreduce_sum_d(sq_ed)) : 0.0;
        const double frob_ed = nz_e ? __dmul_rn(frob_se_d, safe_se_d) : 0.0;
        bool active_e = (eps == 0.0) ? nz_e : (nz_e && (frob_ed > eps));
        if (nz_e && (eps == 1e-12) && (static_cast<double>(max_e) < 2.0e-12) && (frob_ed >= 0.5e-12) && (frob_ed <= 2.0e-12)) {
            uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull, a3 = 0ull;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (lane + (k << 5) < D) {
                    v67_u256_accum_f32(a0, a1, a2, a3, ge_buf[k]);
                }
            }
            v67_u256_warp_reduce(a0, a1, a2, a3);
            active_e = v67_u256_gt_1e12(a0, a1, a2, a3);
        }
        double cand_denom_d = frob_se_d;
        const double vec_eps_d = static_cast<double>(D64 + 8) * 1.1102230246251565e-16;
        const double vec_shrink_d = 1.0 + fmax(4.0e-7, static_cast<double>(D64 + 8) * 2.220446049250313e-16);
        if (active_e) {
            double u_sq_d = 0.0;
            double u_max_d = 0.0;
            int u_nnz_lane = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (lane + (k << 5) < D) {
                    double gsd = __ddiv_rn(static_cast<double>(ge_buf[k]), safe_se_d);
                    double ur = static_cast<double>(static_cast<float>(__ddiv_rn(gsd, frob_se_d)));
                    u_sq_d = __dadd_rn(u_sq_d, __dmul_rn(ur, ur));
                    u_max_d = fmax(u_max_d, fabs(ur));
                    if (ur != 0.0) u_nnz_lane += 1;
                }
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
        double safe_sg_d = 1.0, frob_sg_d = 1.0, fb_denom_d = 1.0;
        bool nz_g = false;
        if (guard_gamma > 0.0 || frob_floor > 0.0) {
            max_g = warp_allreduce_max_f(max_g);
            nz_g = (max_g > 0.0f);
            safe_sg_d = nz_g ? static_cast<double>(max_g) : 1.0;
            double sq_gd = 0.0;
            int g_nnz_lane = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (lane + (k << 5) < D) {
                    double gsd = nz_g ? __ddiv_rn(static_cast<double>(g_buf[k]), safe_sg_d) : 0.0;
                    if (g_buf[k] != 0.0f) g_nnz_lane += 1;
                    sq_gd = __dadd_rn(sq_gd, __dmul_rn(gsd, gsd));
                }
            }
            const int g_nnz_tot = warp_allreduce_sum_i(g_nnz_lane);
            frob_sg_d = nz_g ? __dsqrt_rn(warp_allreduce_sum_d(sq_gd)) : 0.0;
            const double frob_gd = nz_g ? __dmul_rn(frob_sg_d, safe_sg_d) : 0.0;
            const double h_g_d = rms_trust_dev_d(frob_gd, frob_floor);
            h_eff_d = fmax(0.0, fmin(h_eff_d, h_g_d));
            if (guard_gamma > 0.0) {
                // Certified lower/upper FP64 alignment enclosure on BOTH sides (closes R6-3!)
                constexpr double U64 = 1.1102230246251565e-16;
                constexpr double SUB64 = 4.9406564584124654e-324;
                const double d_elem_d = static_cast<double>(D64);
                const double frob_sg_ub = (g_nnz_tot <= 1) ? (nz_g ? 1.0 : 0.0) : __dmul_rn(frob_sg_d, 1.0 + (d_elem_d + 16.0) * U64);
                const double frob_gd_ub = (g_nnz_tot <= 1) ? (nz_g ? safe_sg_d : 0.0) : __dmul_rn(__dmul_rn(frob_sg_ub, safe_sg_d), 1.0 + 4.0 * U64);
                const double h_g_ub = (frob_floor > 0.0) ? fmin(1.0, fmax(0.0, __dmul_rn(__ddiv_rn(frob_gd_ub, frob_floor), 1.0 + 4.0 * U64))) : 1.0;
                const double eff_step_g_ub = __dadd_rn(__dmul_rn(__dmul_rn(h_g_ub, r_star), 1.0 + 8.0 * U64), 4.0 * SUB64);
                const double lhs_ub = (r_star > 0.0)
                    ? __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, eff_step_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64)
                    : __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, h_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64);

                const float eff_step_cand_f = static_cast<float>(__dmul_rn(h_eff_d, r_star));
                double ip_part_d = 0.0;
                double abs_ip_part_d = 0.0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (lane + (k << 5) < D) {
                        double gsd = nz_g ? __ddiv_rn(static_cast<double>(g_buf[k]), safe_sg_d) : 0.0;
                        float u_cf = active_e
                            ? static_cast<float>(__ddiv_rn(__ddiv_rn(static_cast<double>(ge_buf[k]), safe_se_d), cand_denom_d))
                            : 0.0f;
                        double term = (r_star > 0.0)
                            ? static_cast<double>(__fmul_rn(eff_step_cand_f, u_cf))
                            : static_cast<double>(u_cf);
                        double pr = __dmul_rn(gsd, term);
                        ip_part_d = __dadd_rn(ip_part_d, pr);
                        abs_ip_part_d = __dadd_rn(abs_ip_part_d, fabs(pr));
                    }
                }
                const double ip_d = warp_allreduce_sum_d(ip_part_d);
                const double abs_ip_d = warp_allreduce_sum_d(abs_ip_part_d);
                const double ip_lb = __dsub_rn(__dsub_rn(ip_d, __dmul_rn((d_elem_d + 16.0) * U64, abs_ip_d)), 4.0 * (d_elem_d + 2.0) * SUB64);
                double rhs_lb = ip_lb;
                if (r_star <= 0.0) {
                    const double h_fd = static_cast<double>(static_cast<float>(h_eff_d));
                    const double hip = __dmul_rn(h_fd, ip_lb);
                    rhs_lb = __dsub_rn(__dsub_rn(hip, __dmul_rn(4.0 * U64, fabs(hip))), 4.0 * SUB64);
                }
                const bool ok = (!nz_g) || ((h_eff_d >= 0.0) && isfinite(rhs_lb) && isfinite(lhs_ub) && (rhs_lb >= lhs_ub));
                if (!ok) {
                    use_fb = true;
                    h_eff_d = h_g_d;
                    if (lane == 0 && RESTART_CNT != nullptr) atomicAdd(RESTART_CNT, 1ull);
                    fb_denom_d = frob_sg_d;
                    if (nz_g) {
                        double fb_sq_d = 0.0;
                        double fb_max_d = 0.0;
                        int fb_nnz_lane = 0;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            if (lane + (k << 5) < D) {
                                double gsd = __ddiv_rn(static_cast<double>(g_buf[k]), safe_sg_d);
                                double fr = static_cast<double>(static_cast<float>(__ddiv_rn(gsd, frob_sg_d)));
                                fb_sq_d = __dadd_rn(fb_sq_d, __dmul_rn(fr, fr));
                                fb_max_d = fmax(fb_max_d, fabs(fr));
                                if (fr != 0.0) fb_nnz_lane += 1;
                            }
                        }
                        const double fb_norm_d = __dsqrt_rn(warp_allreduce_sum_d(fb_sq_d));
                        const double fb_max_all = warp_allreduce_max_d(fb_max_d);
                        const int fb_nnz_tot = warp_allreduce_sum_i(fb_nnz_lane);
                        const double fb_ub_d = (fb_nnz_tot <= 1) ? fb_max_all : __dmul_rn(fb_norm_d, 1.0 + vec_eps_d);
                        if (fb_ub_d > 1.0) {
                            fb_denom_d = __dmul_rn(frob_sg_d, __dmul_rn(fb_ub_d, vec_shrink_d));
                        }
                        // Validate ACTUAL FP32 executed fallback delta with certified enclosure (closes R6-3/#4!)
                        const float eff_step_fb_f = static_cast<float>(__dmul_rn(h_g_d, r_star));
                        double ip_fb_part_d = 0.0;
                        double abs_fb_part_d = 0.0;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            if (lane + (k << 5) < D) {
                                double gsd = __ddiv_rn(static_cast<double>(g_buf[k]), safe_sg_d);
                                float u_fb = static_cast<float>(__ddiv_rn(gsd, fb_denom_d));
                                double term = (r_star > 0.0)
                                    ? static_cast<double>(__fmul_rn(eff_step_fb_f, u_fb))
                                    : static_cast<double>(u_fb);
                                double pr = __dmul_rn(gsd, term);
                                ip_fb_part_d = __dadd_rn(ip_fb_part_d, pr);
                                abs_fb_part_d = __dadd_rn(abs_fb_part_d, fabs(pr));
                            }
                        }
                        const double ip_fb_d = warp_allreduce_sum_d(ip_fb_part_d);
                        const double abs_fb_d = warp_allreduce_sum_d(abs_fb_part_d);
                        const double ip_fb_lb = __dsub_rn(__dsub_rn(ip_fb_d, __dmul_rn((d_elem_d + 16.0) * U64, abs_fb_d)), 4.0 * (d_elem_d + 2.0) * SUB64);
                        double rhs_fb_lb = ip_fb_lb;
                        if (r_star <= 0.0) {
                            const double hg_fd = static_cast<double>(static_cast<float>(h_g_d));
                            const double hip_fb = __dmul_rn(hg_fd, ip_fb_lb);
                            rhs_fb_lb = __dsub_rn(__dsub_rn(hip_fb, __dmul_rn(4.0 * U64, fabs(hip_fb))), 4.0 * SUB64);
                        }
                        const bool fb_ok = (h_g_d >= 0.0) && isfinite(rhs_fb_lb) && isfinite(lhs_ub) && (rhs_fb_lb >= lhs_ub);
                        if (!fb_ok) {
                            if (lane == 0 && BAD_FLAG != nullptr) atomicOr(BAD_FLAG, 1);
                            return;
                        }
                    }
                }
            }
        }

        const float eff_step = static_cast<float>(__dmul_rn(h_eff_d, r_star));
        P_T out_p[8];
        bool fin_out = true;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (lane + (k << 5) < D) {
                float pv = p_buf[k];
                if (apply_wd) pv = __fmul_rn(pv, wd_mul);
                float u = 0.0f;
                if (use_fb) {
                    if (nz_g) {
                        double gsd = __ddiv_rn(static_cast<double>(g_buf[k]), safe_sg_d);
                        u = static_cast<float>(__ddiv_rn(gsd, fb_denom_d));
                    }
                } else if (active_e) {
                    double gsd_e = __ddiv_rn(static_cast<double>(ge_buf[k]), safe_se_d);
                    u = static_cast<float>(__ddiv_rn(gsd_e, cand_denom_d));
                }
                float delta = __fmul_rn(eff_step, u);
                pv = __fadd_rn(pv, -delta);
                out_p[k] = from_f32<P_T>(pv);
                if (!isfinite(to_f32<P_T>(out_p[k]))) fin_out = false;
            } else {
                out_p[k] = from_f32<P_T>(0.0f);
            }
        }
        if (__all_sync(0xffffffffu, fin_out ? 1 : 0) == 0) {
            if (lane == 0 && BAD_FLAG != nullptr) atomicOr(BAD_FLAG, 1);
            return;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = lane + (k << 5);
            if (c < D) {
                int64_t idx = row_off + c;
                MOM_OUT[idx] = m_buf[k];
                PARAM_OUT[idx] = out_p[k];
            }
        }
    } else {
        bool fin_in = true;
        float max_e = 0.0f, max_g = 0.0f;
        for (int64_t c = lane; c < D64; c += 32) {
            int64_t idx = row_off + c;
            float g = to_f32<G_T>(GRAD[idx]);
            float m_old = MOM_IN[idx];
            float p_old = to_f32<P_T>(PARAM_IN[idx]);
            float m = __fadd_rn(__fmul_rn(beta, m_old), __fmul_rn(one_m_beta, g));
            float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
            if ((!isfinite(g)) || (!isfinite(m_old)) || (!isfinite(p_old)) || (!isfinite(m)) || (!isfinite(ge))) {
                fin_in = false;
            }
            max_e = fmaxf(max_e, fabsf(ge));
            max_g = fmaxf(max_g, fabsf(g));
        }
        if (__all_sync(0xffffffffu, fin_in ? 1 : 0) == 0) {
            if (lane == 0 && BAD_FLAG != nullptr) atomicOr(BAD_FLAG, 1);
            return;
        }
        max_e = warp_allreduce_max_f(max_e);
        const bool nz_e = (max_e > 0.0f);
        const double safe_se_d = nz_e ? static_cast<double>(max_e) : 1.0;
        double sq_ed = 0.0;
        for (int64_t c = lane; c < D64; c += 32) {
            int64_t idx = row_off + c;
            float g = to_f32<G_T>(GRAD[idx]);
            float m = __fadd_rn(__fmul_rn(beta, MOM_IN[idx]), __fmul_rn(one_m_beta, g));
            float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
            double gsd = nz_e ? __ddiv_rn(static_cast<double>(ge), safe_se_d) : 0.0;
            sq_ed = __dadd_rn(sq_ed, __dmul_rn(gsd, gsd));
        }
        const double frob_se_d = nz_e ? __dsqrt_rn(warp_allreduce_sum_d(sq_ed)) : 0.0;
        const double frob_ed = nz_e ? __dmul_rn(frob_se_d, safe_se_d) : 0.0;
        bool active_e = (eps == 0.0) ? nz_e : (nz_e && (frob_ed > eps));
        if (nz_e && (eps == 1e-12) && (static_cast<double>(max_e) < 2.0e-12) && (frob_ed >= 0.5e-12) && (frob_ed <= 2.0e-12)) {
            uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull, a3 = 0ull;
            for (int64_t c = lane; c < D64; c += 32) {
                int64_t idx = row_off + c;
                float g = to_f32<G_T>(GRAD[idx]);
                float m = __fadd_rn(__fmul_rn(beta, MOM_IN[idx]), __fmul_rn(one_m_beta, g));
                float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                v67_u256_accum_f32(a0, a1, a2, a3, ge);
            }
            v67_u256_warp_reduce(a0, a1, a2, a3);
            active_e = v67_u256_gt_1e12(a0, a1, a2, a3);
        }
        double cand_denom_d = frob_se_d;
        const double vec_eps_d = static_cast<double>(D64 + 8) * 1.1102230246251565e-16;
        const double vec_shrink_d = 1.0 + fmax(4.0e-7, static_cast<double>(D64 + 8) * 2.220446049250313e-16);
        if (active_e) {
            double u_sq_d = 0.0;
            double u_max_d = 0.0;
            int u_nnz_lane = 0;
            for (int64_t c = lane; c < D64; c += 32) {
                int64_t idx = row_off + c;
                float g = to_f32<G_T>(GRAD[idx]);
                float m = __fadd_rn(__fmul_rn(beta, MOM_IN[idx]), __fmul_rn(one_m_beta, g));
                float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                double gsd = __ddiv_rn(static_cast<double>(ge), safe_se_d);
                double ur = static_cast<double>(static_cast<float>(__ddiv_rn(gsd, frob_se_d)));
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
        double safe_sg_d = 1.0, frob_sg_d = 1.0, fb_denom_d = 1.0;
        bool nz_g = false;
        if (guard_gamma > 0.0 || frob_floor > 0.0) {
            max_g = warp_allreduce_max_f(max_g);
            nz_g = (max_g > 0.0f);
            safe_sg_d = nz_g ? static_cast<double>(max_g) : 1.0;
            double sq_gd = 0.0;
            int g_nnz_lane = 0;
            for (int64_t c = lane; c < D64; c += 32) {
                int64_t idx = row_off + c;
                float g = to_f32<G_T>(GRAD[idx]);
                double gsd = nz_g ? __ddiv_rn(static_cast<double>(g), safe_sg_d) : 0.0;
                if (g != 0.0f) g_nnz_lane += 1;
                sq_gd = __dadd_rn(sq_gd, __dmul_rn(gsd, gsd));
            }
            const int g_nnz_tot = warp_allreduce_sum_i(g_nnz_lane);
            frob_sg_d = nz_g ? __dsqrt_rn(warp_allreduce_sum_d(sq_gd)) : 0.0;
            const double frob_gd = nz_g ? __dmul_rn(frob_sg_d, safe_sg_d) : 0.0;
            const double h_g_d = rms_trust_dev_d(frob_gd, frob_floor);
            h_eff_d = fmax(0.0, fmin(h_eff_d, h_g_d));
            if (guard_gamma > 0.0) {
                // Certified lower/upper FP64 alignment enclosure on BOTH sides (closes R6-3!)
                constexpr double U64 = 1.1102230246251565e-16;
                constexpr double SUB64 = 4.9406564584124654e-324;
                const double d_elem_d = static_cast<double>(D64);
                const double frob_sg_ub = (g_nnz_tot <= 1) ? (nz_g ? 1.0 : 0.0) : __dmul_rn(frob_sg_d, 1.0 + (d_elem_d + 16.0) * U64);
                const double frob_gd_ub = (g_nnz_tot <= 1) ? (nz_g ? safe_sg_d : 0.0) : __dmul_rn(__dmul_rn(frob_sg_ub, safe_sg_d), 1.0 + 4.0 * U64);
                const double h_g_ub = (frob_floor > 0.0) ? fmin(1.0, fmax(0.0, __dmul_rn(__ddiv_rn(frob_gd_ub, frob_floor), 1.0 + 4.0 * U64))) : 1.0;
                const double eff_step_g_ub = __dadd_rn(__dmul_rn(__dmul_rn(h_g_ub, r_star), 1.0 + 8.0 * U64), 4.0 * SUB64);
                const double lhs_ub = (r_star > 0.0)
                    ? __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, eff_step_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64)
                    : __dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(guard_gamma, h_g_ub), frob_sg_ub), 1.0 + 16.0 * U64), 4.0 * SUB64);

                const float eff_step_cand_f = static_cast<float>(__dmul_rn(h_eff_d, r_star));
                double ip_part_d = 0.0;
                double abs_ip_part_d = 0.0;
                for (int64_t c = lane; c < D64; c += 32) {
                    int64_t idx = row_off + c;
                    float g = to_f32<G_T>(GRAD[idx]);
                    float m = __fadd_rn(__fmul_rn(beta, MOM_IN[idx]), __fmul_rn(one_m_beta, g));
                    float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
                    double gsd = nz_g ? __ddiv_rn(static_cast<double>(g), safe_sg_d) : 0.0;
                    float u_cf = active_e
                        ? static_cast<float>(__ddiv_rn(__ddiv_rn(static_cast<double>(ge), safe_se_d), cand_denom_d))
                        : 0.0f;
                    double term = (r_star > 0.0)
                        ? static_cast<double>(__fmul_rn(eff_step_cand_f, u_cf))
                        : static_cast<double>(u_cf);
                    double pr = __dmul_rn(gsd, term);
                    ip_part_d = __dadd_rn(ip_part_d, pr);
                    abs_ip_part_d = __dadd_rn(abs_ip_part_d, fabs(pr));
                }
                const double ip_d = warp_allreduce_sum_d(ip_part_d);
                const double abs_ip_d = warp_allreduce_sum_d(abs_ip_part_d);
                const double ip_lb = __dsub_rn(__dsub_rn(ip_d, __dmul_rn((d_elem_d + 16.0) * U64, abs_ip_d)), 4.0 * (d_elem_d + 2.0) * SUB64);
                double rhs_lb = ip_lb;
                if (r_star <= 0.0) {
                    const double h_fd = static_cast<double>(static_cast<float>(h_eff_d));
                    const double hip = __dmul_rn(h_fd, ip_lb);
                    rhs_lb = __dsub_rn(__dsub_rn(hip, __dmul_rn(4.0 * U64, fabs(hip))), 4.0 * SUB64);
                }
                const bool ok = (!nz_g) || ((h_eff_d >= 0.0) && isfinite(rhs_lb) && isfinite(lhs_ub) && (rhs_lb >= lhs_ub));
                if (!ok) {
                    use_fb = true;
                    h_eff_d = h_g_d;
                    if (lane == 0 && RESTART_CNT != nullptr) atomicAdd(RESTART_CNT, 1ull);
                    fb_denom_d = frob_sg_d;
                    if (nz_g) {
                        double fb_sq_d = 0.0;
                        double fb_max_d = 0.0;
                        int fb_nnz_lane = 0;
                        for (int64_t c = lane; c < D64; c += 32) {
                            float g = to_f32<G_T>(GRAD[row_off + c]);
                            double gsd = __ddiv_rn(static_cast<double>(g), safe_sg_d);
                            double fr = static_cast<double>(static_cast<float>(__ddiv_rn(gsd, frob_sg_d)));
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
                        // Validate ACTUAL FP32 executed fallback delta with certified enclosure (closes R6-3/#4!)
                        const float eff_step_fb_f = static_cast<float>(__dmul_rn(h_g_d, r_star));
                        double ip_fb_part_d = 0.0;
                        double abs_fb_part_d = 0.0;
                        for (int64_t c = lane; c < D64; c += 32) {
                            float g = to_f32<G_T>(GRAD[row_off + c]);
                            double gsd = __ddiv_rn(static_cast<double>(g), safe_sg_d);
                            float u_fb = static_cast<float>(__ddiv_rn(gsd, fb_denom_d));
                            double term = (r_star > 0.0)
                                ? static_cast<double>(__fmul_rn(eff_step_fb_f, u_fb))
                                : static_cast<double>(u_fb);
                            double pr = __dmul_rn(gsd, term);
                            ip_fb_part_d = __dadd_rn(ip_fb_part_d, pr);
                            abs_fb_part_d = __dadd_rn(abs_fb_part_d, fabs(pr));
                        }
                        const double ip_fb_d = warp_allreduce_sum_d(ip_fb_part_d);
                        const double abs_fb_d = warp_allreduce_sum_d(abs_fb_part_d);
                        const double ip_fb_lb = __dsub_rn(__dsub_rn(ip_fb_d, __dmul_rn((d_elem_d + 16.0) * U64, abs_fb_d)), 4.0 * (d_elem_d + 2.0) * SUB64);
                        double rhs_fb_lb = ip_fb_lb;
                        if (r_star <= 0.0) {
                            const double hg_fd = static_cast<double>(static_cast<float>(h_g_d));
                            const double hip_fb = __dmul_rn(hg_fd, ip_fb_lb);
                            rhs_fb_lb = __dsub_rn(__dsub_rn(hip_fb, __dmul_rn(4.0 * U64, fabs(hip_fb))), 4.0 * SUB64);
                        }
                        const bool fb_ok = (h_g_d >= 0.0) && isfinite(rhs_fb_lb) && isfinite(lhs_ub) && (rhs_fb_lb >= lhs_ub);
                        if (!fb_ok) {
                            if (lane == 0 && BAD_FLAG != nullptr) atomicOr(BAD_FLAG, 1);
                            return;
                        }
                    }
                }
            }
        }

        const float eff_step = static_cast<float>(__dmul_rn(h_eff_d, r_star));
        bool fin_out = true;
        for (int64_t c = lane; c < D64; c += 32) {
            int64_t idx = row_off + c;
            float g = to_f32<G_T>(GRAD[idx]);
            float m = __fadd_rn(__fmul_rn(beta, MOM_IN[idx]), __fmul_rn(one_m_beta, g));
            float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
            float pv = to_f32<P_T>(PARAM_IN[idx]);
            if (apply_wd) pv = __fmul_rn(pv, wd_mul);
            float u = 0.0f;
            if (use_fb) {
                if (nz_g) {
                    double gsd = __ddiv_rn(static_cast<double>(g), safe_sg_d);
                    u = static_cast<float>(__ddiv_rn(gsd, fb_denom_d));
                }
            } else if (active_e) {
                double gsd_e = __ddiv_rn(static_cast<double>(ge), safe_se_d);
                u = static_cast<float>(__ddiv_rn(gsd_e, cand_denom_d));
            }
            float delta = __fmul_rn(eff_step, u);
            pv = __fadd_rn(pv, -delta);
            if (!isfinite(to_f32<P_T>(from_f32<P_T>(pv)))) fin_out = false;
        }
        if (__all_sync(0xffffffffu, fin_out ? 1 : 0) == 0) {
            if (lane == 0 && BAD_FLAG != nullptr) atomicOr(BAD_FLAG, 1);
            return;
        }
        for (int64_t c = lane; c < D64; c += 32) {
            int64_t idx = row_off + c;
            float g = to_f32<G_T>(GRAD[idx]);
            float m = __fadd_rn(__fmul_rn(beta, MOM_IN[idx]), __fmul_rn(one_m_beta, g));
            float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
            float pv = to_f32<P_T>(PARAM_IN[idx]);
            if (apply_wd) pv = __fmul_rn(pv, wd_mul);
            float u = 0.0f;
            if (use_fb) {
                if (nz_g) {
                    double gsd = __ddiv_rn(static_cast<double>(g), safe_sg_d);
                    u = static_cast<float>(__ddiv_rn(gsd, fb_denom_d));
                }
            } else if (active_e) {
                double gsd_e = __ddiv_rn(static_cast<double>(ge), safe_se_d);
                u = static_cast<float>(__ddiv_rn(gsd_e, cand_denom_d));
            }
            float delta = __fmul_rn(eff_step, u);
            pv = __fadd_rn(pv, -delta);
            MOM_OUT[idx] = m;
            PARAM_OUT[idx] = from_f32<P_T>(pv);
        }
    }
}

// ============================================================================
// KERNEL 3: Fused Elementwise Capped Soft-Sign + Inward Hard Box Projection (Geometry D2)
// FP64 rounded-step guard + staged atomic output + BAD_FLAG propagation (`closes A1/A3/C7`)
// ============================================================================

template <typename P_T, typename G_T>
__global__ void atg_softsign_o6_step_kernel(
    const P_T* __restrict__ PARAM_IN,
    P_T* __restrict__ PARAM_OUT,
    const G_T* __restrict__ GRAD,
    const float* __restrict__ MOM_IN,
    float* __restrict__ MOM_OUT,
    unsigned long long* __restrict__ RESTART_CNT,
    int32_t* __restrict__ BAD_FLAG,
    int64_t n_elem,
    float wd_mul, bool apply_wd,
    float beta, float one_m_beta,
    double step_scale, bool nesterov,
    double ss_floor, double guard_gamma,
    bool has_box, float box_lo, float box_hi
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elem) return;

    float g = to_f32<G_T>(GRAD[idx]);
    float m_old = MOM_IN[idx];
    float pv_old = to_f32<P_T>(PARAM_IN[idx]);
    float m = __fadd_rn(__fmul_rn(beta, m_old), __fmul_rn(one_m_beta, g));
    float ge = nesterov ? __fadd_rn(__fmul_rn(beta, m), __fmul_rn(one_m_beta, g)) : m;
    if ((!isfinite(g)) || (!isfinite(m_old)) || (!isfinite(pv_old)) || (!isfinite(m)) || (!isfinite(ge))) {
        if (BAD_FLAG != nullptr) atomicOr(BAD_FLAG, 1);
        return;
    }

    double u_d = soft_sign_dev_d(static_cast<double>(ge), ss_floor);
    float delta_f = static_cast<float>(__dmul_rn(u_d, step_scale));
    if (guard_gamma > 0.0) {
        double gd = static_cast<double>(g);
        if (gd != 0.0) {
            constexpr double U64 = 1.1102230246251565e-16;
            constexpr double SUB64 = 4.9406564584124654e-324;
            double ug_d = soft_sign_dev_d(gd, ss_floor);
            double dg_d = __dmul_rn(ug_d, step_scale);
            const double lhs_ss_ub = (step_scale > 0.0)
                ? __dadd_rn(__dmul_rn(__dmul_rn(guard_gamma, fabs(__dmul_rn(gd, dg_d))), 1.0 + 16.0 * U64), 4.0 * SUB64)
                : __dadd_rn(__dmul_rn(__dmul_rn(guard_gamma, fabs(__dmul_rn(gd, ug_d))), 1.0 + 16.0 * U64), 4.0 * SUB64);
            bool fail = false;
            if (step_scale > 0.0) {
                double pr_c = __dmul_rn(gd, static_cast<double>(delta_f));
                double rhs_c_lb = __dsub_rn(__dsub_rn(pr_c, __dmul_rn(4.0 * U64, fabs(pr_c))), 4.0 * SUB64);
                fail = (!isfinite(delta_f)) || (!isfinite(rhs_c_lb)) || (!isfinite(lhs_ss_ub)) || (rhs_c_lb < lhs_ss_ub);
            } else {
                float u_f = static_cast<float>(u_d);
                double pr_c = __dmul_rn(gd, static_cast<double>(u_f));
                double rhs_c_lb = __dsub_rn(__dsub_rn(pr_c, __dmul_rn(4.0 * U64, fabs(pr_c))), 4.0 * SUB64);
                fail = (!isfinite(u_f)) || (!isfinite(rhs_c_lb)) || (!isfinite(lhs_ss_ub)) || (rhs_c_lb < lhs_ss_ub);
            }
            if (fail) {
                delta_f = static_cast<float>(dg_d);
                if (RESTART_CNT != nullptr) atomicAdd(RESTART_CNT, 1ull);
                bool fb_fail = false;
                if (step_scale > 0.0) {
                    double pr_fb = __dmul_rn(gd, static_cast<double>(delta_f));
                    double rhs_fb_lb = __dsub_rn(__dsub_rn(pr_fb, __dmul_rn(4.0 * U64, fabs(pr_fb))), 4.0 * SUB64);
                    fb_fail = (!isfinite(delta_f)) || (!isfinite(rhs_fb_lb)) || (!isfinite(lhs_ss_ub)) || (rhs_fb_lb < lhs_ss_ub);
                } else {
                    float ug_f = static_cast<float>(ug_d);
                    double pr_fb = __dmul_rn(gd, static_cast<double>(ug_f));
                    double rhs_fb_lb = __dsub_rn(__dsub_rn(pr_fb, __dmul_rn(4.0 * U64, fabs(pr_fb))), 4.0 * SUB64);
                    fb_fail = (!isfinite(ug_f)) || (!isfinite(rhs_fb_lb)) || (!isfinite(lhs_ss_ub)) || (rhs_fb_lb < lhs_ss_ub);
                }
                if (fb_fail) {
                    if (BAD_FLAG != nullptr) atomicOr(BAD_FLAG, 1);
                    return;
                }
            }
        }
    }

    float pv = pv_old;
    if (apply_wd) pv = __fmul_rn(pv, wd_mul);
    pv = __fadd_rn(pv, -delta_f);
    if (has_box && !isnan(pv)) pv = fminf(box_hi, fmaxf(box_lo, pv));
    P_T out_p = from_f32<P_T>(pv);
    if (!isfinite(to_f32<P_T>(out_p))) {
        if (BAD_FLAG != nullptr) atomicOr(BAD_FLAG, 1);
        return;
    }
    MOM_OUT[idx] = m;
    PARAM_OUT[idx] = out_p;
}

// ============================================================================
// KERNEL 4: Zero-Sync On-Device Exact 256-Bit Frobenius Threshold Mask (`eps in {0, 1e-12}`, closes A7 #4!)
// ============================================================================

__global__ void atg_frob_active_u256_kernel(
    const float* __restrict__ FLAT,  // [N, D] FP32 contiguous
    bool* __restrict__ ACTIVE,       // [N] bool
    int n_rows, int D, double eps
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= n_rows) return;
    const int64_t D64 = static_cast<int64_t>(D);
    const int64_t row_off = static_cast<int64_t>(row) * D64;

    bool fin = true;
    float max_a = 0.0f;
    for (int64_t c = lane; c < D64; c += 32) {
        float v = FLAT[row_off + c];
        if (!isfinite(v)) fin = false;
        max_a = fmaxf(max_a, fabsf(v));
    }
    const bool all_fin = (__all_sync(0xffffffffu, fin ? 1 : 0) != 0);
    max_a = warp_allreduce_max_f(max_a);
    const bool nz = all_fin && (max_a > 0.0f);
    bool act = nz;
    if (nz && eps == 1e-12) {
        const double safe_s = static_cast<double>(max_a);
        double sq_d = 0.0;
        for (int64_t c = lane; c < D64; c += 32) {
            double sd = __ddiv_rn(static_cast<double>(FLAT[row_off + c]), safe_s);
            sq_d = __dadd_rn(sq_d, __dmul_rn(sd, sd));
        }
        const double frob_d = __dmul_rn(__dsqrt_rn(warp_allreduce_sum_d(sq_d)), safe_s);
        act = (frob_d > 1e-12);
        if ((static_cast<double>(max_a) < 2.0e-12) && (frob_d >= 0.5e-12) && (frob_d <= 2.0e-12)) {
            uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull, a3 = 0ull;
            for (int64_t c = lane; c < D64; c += 32) {
                v67_u256_accum_f32(a0, a1, a2, a3, FLAT[row_off + c]);
            }
            v67_u256_warp_reduce(a0, a1, a2, a3);
            act = v67_u256_gt_1e12(a0, a1, a2, a3);
        }
    }
    if (lane == 0) {
        ACTIVE[row] = act;
    }
}

// ============================================================================
// KERNELS 6 & 7: Zero-Sync On-Device Atomic Two-Phase Commit & Finalize (`closes A3`)
// ============================================================================

template <typename T>
__global__ void atg_commit_if_ok_kernel(
    T* __restrict__ DST,
    const T* __restrict__ SRC,
    const int32_t* __restrict__ BAD_FLAG,
    int64_t n_elem
) {
    if (BAD_FLAG[0] != 0) return;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_elem) {
        DST[idx] = SRC[idx];
    }
}

__global__ void atg_finalize_step_kernel(
    const int32_t* __restrict__ BAD_FLAG,
    const unsigned long long* __restrict__ TMP_RST,
    unsigned long long* __restrict__ LIVE_RST,
    unsigned long long* __restrict__ NF_SKIPS
) {
    if (BAD_FLAG[0] == 0) {
        if (LIVE_RST != nullptr && TMP_RST != nullptr) {
            *LIVE_RST += *TMP_RST;
        }
    } else {
        if (NF_SKIPS != nullptr) {
            *NF_SKIPS += 1ull;
        }
    }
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

inline float inward_f16_bound(double val, bool round_up) {
    if (val > 65504.0) return round_up ? std::numeric_limits<float>::infinity() : 65504.0f;
    if (val < -65504.0) return round_up ? -65504.0f : -std::numeric_limits<float>::infinity();
    c10::Half h = c10::Half(static_cast<float>(val));
    for (int it = 0; it < 4; ++it) {
        double hv = static_cast<double>(static_cast<float>(h));
        if (round_up ? (hv >= val) : (hv <= val)) break;
        uint16_t bits = h.x;
        bool is_neg = (bits & 0x8000u) != 0u;
        if (round_up) {
            if (bits == 0x8000u || bits == 0x0000u) bits = 0x0001u;
            else if (is_neg) bits -= 1u;
            else bits += 1u;
        } else {
            if (bits == 0x8000u || bits == 0x0000u) bits = 0x8001u;
            else if (is_neg) bits += 1u;
            else bits -= 1u;
        }
        h = c10::Half(bits, c10::Half::from_bits());
    }
    return static_cast<float>(h);
}

// ============================================================================
// KERNEL 5: Zero-Sync Zero-Mask Per-Query Visible Nonfinite Check (`closes C6`)
// ============================================================================

__global__ void semantic_vis_nonfin_kernel(
    const int64_t* __restrict__ Q_DOC,  // [B, Q]
    const int64_t* __restrict__ Q_EV,   // [B, Q]
    const int64_t* __restrict__ M_DOC,  // [B, M]
    const int64_t* __restrict__ M_EV,   // [B, M]
    const uint8_t* __restrict__ M_NF,   // [B, M]
    bool* __restrict__ Q_VIS_NF,        // [B, Q]
    int B, int Q_len, int M_len
) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    for (int b = blockIdx.y; b < B; b += gridDim.y) {
        const int64_t m_off = static_cast<int64_t>(b) * M_len;
        int local_nf = 0;
        for (int m = threadIdx.x; m < M_len; m += blockDim.x) {
            if (M_NF[m_off + m] != 0u) {
                local_nf = 1;
                break;
            }
        }
        const int any_nf = __syncthreads_or(local_nf);
        if (q < Q_len) {
            const int64_t q_off = static_cast<int64_t>(b) * Q_len + q;
            bool bad = false;
            if (any_nf != 0) {
                const int64_t qd = Q_DOC[q_off];
                const int64_t qe = Q_EV[q_off];
                for (int m = 0; m < M_len; ++m) {
                    if (M_NF[m_off + m] != 0u && M_DOC[m_off + m] == qd && M_EV[m_off + m] <= qe) {
                        bad = true;
                        break;
                    }
                }
            }
            Q_VIS_NF[q_off] = bad;
        }
        __syncthreads();
    }
}

}  // namespace

void mk_atg_clos3_o6_step(
    torch::Tensor param_in, torch::Tensor param_out, torch::Tensor grad,
    torch::Tensor mom_in, torch::Tensor mom_out,
    double lr, double wd, double beta, double eps, double step_scale,
    int ns_steps, bool is_quintic, bool nesterov,
    double frob_floor, double guard_gamma,
    c10::optional<torch::Tensor> restart_cnt,
    c10::optional<torch::Tensor> bad_flag
) {
    TORCH_CHECK(param_in.is_cuda() && param_in.is_contiguous() && !param_in.is_conj() && !param_in.is_neg(), "param_in must be plain contiguous CUDA");
    TORCH_CHECK(param_out.is_cuda() && param_out.is_contiguous() && !param_out.is_conj() && !param_out.is_neg() && !param_out.is_inference(), "param_out must be plain writable contiguous CUDA");
    TORCH_CHECK(grad.is_cuda() && grad.is_contiguous() && !grad.is_conj() && !grad.is_neg(), "grad must be plain contiguous CUDA");
    TORCH_CHECK(mom_in.is_cuda() && mom_in.is_contiguous() && !mom_in.is_conj() && !mom_in.is_neg() && mom_in.scalar_type() == torch::kFloat32, "mom_in must be plain FP32 CUDA");
    TORCH_CHECK(mom_out.is_cuda() && mom_out.is_contiguous() && !mom_out.is_conj() && !mom_out.is_neg() && !mom_out.is_inference() && mom_out.scalar_type() == torch::kFloat32, "mom_out must be plain writable FP32 CUDA");
    TORCH_CHECK(param_in.device() == param_out.device() && param_in.device() == grad.device() && param_in.device() == mom_in.device() && param_in.device() == mom_out.device(), "device mismatch");
    TORCH_CHECK(param_in.scalar_type() == param_out.scalar_type(), "param_in/param_out dtype mismatch");
    TORCH_CHECK(param_in.numel() == param_out.numel() && param_in.numel() == grad.numel() && param_in.numel() == mom_in.numel() && param_in.numel() == mom_out.numel(), "numel mismatch");
    TORCH_CHECK(param_in.dim() >= 2 && param_in.size(-1) == param_in.size(-2), "clos3 param must be square [..., k, k]");
    TORCH_CHECK(ns_steps >= 1 && (eps == 0.0 || eps == 1e-12), "CUDA ATG clos3 supports ns_steps >= 1 and eps in {0.0, 1e-12}");
    TORCH_CHECK(std::isfinite(step_scale) && step_scale >= 0.0, "invalid step_scale");
    TORCH_CHECK(std::isfinite(guard_gamma) && guard_gamma >= 0.0 && guard_gamma <= 1.0 - 1e-5, "guard_gamma must lie in [0, 1 - 1e-5]");
    TORCH_CHECK(std::isfinite(frob_floor) && frob_floor >= 0.0, "invalid frob_floor");
    TORCH_CHECK(bad_flag.has_value(), "bad_flag is required (writable int32 CUDA tensor) on every staged ATG kernel");
    check_no_overlap(param_in, param_out, "param_out must be strictly disjoint from param_in (use staged buffers + mk_atg_commit_step)");
    check_no_overlap(mom_in, mom_out, "mom_out must be strictly disjoint from mom_in (use staged buffers + mk_atg_commit_step)");
    check_no_overlap(param_out, mom_in, "param_out overlaps mom_in");
    check_no_overlap(param_out, mom_out, "param_out overlaps mom_out");
    check_no_overlap(param_out, grad, "param_out overlaps grad");
    check_no_overlap(mom_out, param_in, "mom_out overlaps param_in");
    check_no_overlap(mom_out, grad, "mom_out overlaps grad");
    c10::cuda::CUDAGuard guard(param_in.device());
    const int k = static_cast<int>(param_in.size(-1));
    TORCH_CHECK(k == 8 || k == 16, "k must be 8 or 16");
    const int64_t n_blk64 = param_in.numel() / (static_cast<int64_t>(k) * k);
    TORCH_CHECK(n_blk64 <= static_cast<int64_t>(INT_MAX), "n_blk exceeds int32");
    const int n_blk = static_cast<int>(n_blk64);

    TORCH_CHECK(
        bad_flag->is_cuda() && bad_flag->is_contiguous() &&
        !bad_flag->is_conj() && !bad_flag->is_neg() && !bad_flag->is_inference() &&
        bad_flag->device() == param_in.device() &&
        bad_flag->scalar_type() == torch::kInt32 && bad_flag->numel() >= 1,
        "bad_flag must be plain writable contiguous int32 CUDA tensor on param device"
    );
    check_no_overlap(*bad_flag, param_in, "bad_flag overlaps param_in");
    check_no_overlap(*bad_flag, param_out, "bad_flag overlaps param_out");
    check_no_overlap(*bad_flag, mom_in, "bad_flag overlaps mom_in");
    check_no_overlap(*bad_flag, mom_out, "bad_flag overlaps mom_out");
    check_no_overlap(*bad_flag, grad, "bad_flag overlaps grad");
    if (n_blk == 0) return;

    unsigned long long* rst_ptr = nullptr;
    if (restart_cnt.has_value()) {
        TORCH_CHECK(
            restart_cnt->is_cuda() && restart_cnt->is_contiguous() &&
            !restart_cnt->is_conj() && !restart_cnt->is_neg() && !restart_cnt->is_inference() &&
            restart_cnt->device() == param_in.device() &&
            restart_cnt->scalar_type() == torch::kInt64 && restart_cnt->numel() >= 1,
            "restart_cnt must be plain writable contiguous int64 CUDA tensor on param device"
        );
        check_no_overlap(*restart_cnt, param_in, "restart_cnt overlaps param_in");
        check_no_overlap(*restart_cnt, param_out, "restart_cnt overlaps param_out");
        check_no_overlap(*restart_cnt, mom_in, "restart_cnt overlaps mom_in");
        check_no_overlap(*restart_cnt, mom_out, "restart_cnt overlaps mom_out");
        check_no_overlap(*restart_cnt, grad, "restart_cnt overlaps grad");
        check_no_overlap(*bad_flag, *restart_cnt, "bad_flag overlaps restart_cnt");
        rst_ptr = reinterpret_cast<unsigned long long*>(restart_cnt->data_ptr<int64_t>());
    }
    int32_t* bad_ptr = bad_flag->data_ptr<int32_t>();
    const float wd_mul = static_cast<float>(1.0 - lr * wd);
    const bool apply_wd = (wd != 0.0);
    const float b_f = static_cast<float>(beta);
    const float ob_f = static_cast<float>(1.0 - beta);
    const int grid = static_cast<int>((n_blk64 + 3) / 4);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(param_in.get_device()).stream();

    auto launch = [&](auto p_tag, auto g_tag) {
        using PT = decltype(p_tag);
        using GT = decltype(g_tag);
        if (k == 16) {
            atg_clos3_o6_step_kernel<PT, GT, 16><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const PT*>(param_in.data_ptr()),
                reinterpret_cast<PT*>(param_out.data_ptr()),
                reinterpret_cast<const GT*>(grad.data_ptr()),
                mom_in.data_ptr<float>(), mom_out.data_ptr<float>(),
                rst_ptr, bad_ptr, n_blk,
                wd_mul, apply_wd, b_f, ob_f, eps,
                step_scale, ns_steps, is_quintic, nesterov, frob_floor, guard_gamma
            );
        } else {
            atg_clos3_o6_step_kernel<PT, GT, 8><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const PT*>(param_in.data_ptr()),
                reinterpret_cast<PT*>(param_out.data_ptr()),
                reinterpret_cast<const GT*>(grad.data_ptr()),
                mom_in.data_ptr<float>(), mom_out.data_ptr<float>(),
                rst_ptr, bad_ptr, n_blk,
                wd_mul, apply_wd, b_f, ob_f, eps,
                step_scale, ns_steps, is_quintic, nesterov, frob_floor, guard_gamma
            );
        }
    };

    if (param_in.scalar_type() == torch::kFloat32 && grad.scalar_type() == torch::kFloat32) {
        launch(float{}, float{});
    } else if (param_in.scalar_type() == torch::kFloat32 && grad.scalar_type() == torch::kFloat16) {
        launch(float{}, __half{});
    } else if (param_in.scalar_type() == torch::kFloat16 && grad.scalar_type() == torch::kFloat16) {
        launch(__half{}, __half{});
    } else if (param_in.scalar_type() == torch::kFloat16 && grad.scalar_type() == torch::kFloat32) {
        launch(__half{}, float{});
    } else {
        TORCH_CHECK(false, "Unsupported param/grad dtype combination (expected FP32/FP16)");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    param_out.unsafeGetTensorImpl()->bump_version();
    mom_out.unsafeGetTensorImpl()->bump_version();
    if (restart_cnt.has_value()) restart_cnt->unsafeGetTensorImpl()->bump_version();
    if (bad_flag.has_value()) bad_flag->unsafeGetTensorImpl()->bump_version();
}

void mk_atg_rowwise_o6_step(
    torch::Tensor param_in, torch::Tensor param_out, torch::Tensor grad,
    torch::Tensor mom_in, torch::Tensor mom_out,
    int n_rows, int D,
    double lr, double wd, double beta, double eps, double r_star,
    bool nesterov, double frob_floor, double guard_gamma,
    c10::optional<torch::Tensor> restart_cnt,
    c10::optional<torch::Tensor> bad_flag
) {
    TORCH_CHECK(param_in.is_cuda() && param_in.is_contiguous() && !param_in.is_conj() && !param_in.is_neg(), "param_in must be plain contiguous CUDA");
    TORCH_CHECK(param_out.is_cuda() && param_out.is_contiguous() && !param_out.is_conj() && !param_out.is_neg() && !param_out.is_inference(), "param_out must be plain writable contiguous CUDA");
    TORCH_CHECK(grad.is_cuda() && grad.is_contiguous() && !grad.is_conj() && !grad.is_neg(), "grad must be plain contiguous CUDA");
    TORCH_CHECK(mom_in.is_cuda() && mom_in.is_contiguous() && !mom_in.is_conj() && !mom_in.is_neg() && mom_in.scalar_type() == torch::kFloat32, "mom_in must be plain FP32 CUDA");
    TORCH_CHECK(mom_out.is_cuda() && mom_out.is_contiguous() && !mom_out.is_conj() && !mom_out.is_neg() && !mom_out.is_inference() && mom_out.scalar_type() == torch::kFloat32, "mom_out must be plain writable FP32 CUDA");
    TORCH_CHECK(param_in.device() == param_out.device() && param_in.device() == grad.device() && param_in.device() == mom_in.device() && param_in.device() == mom_out.device(), "device mismatch");
    TORCH_CHECK(param_in.scalar_type() == param_out.scalar_type(), "param_in/param_out dtype mismatch");
    TORCH_CHECK(param_in.numel() == param_out.numel() && param_in.numel() == grad.numel() && param_in.numel() == mom_in.numel() && param_in.numel() == mom_out.numel(), "numel mismatch");
    TORCH_CHECK(n_rows >= 0 && D >= 0 && static_cast<int64_t>(n_rows) * D == param_in.numel(), "n_rows * D != param.numel()");
    TORCH_CHECK(eps == 0.0 || eps == 1e-12, "CUDA ATG rowwise supports eps in {0.0, 1e-12}");
    TORCH_CHECK(std::isfinite(r_star) && r_star >= 0.0, "invalid r_star");
    TORCH_CHECK(std::isfinite(guard_gamma) && guard_gamma >= 0.0 && guard_gamma <= 1.0 - 1e-5, "guard_gamma must lie in [0, 1 - 1e-5]");
    TORCH_CHECK(std::isfinite(frob_floor) && frob_floor >= 0.0, "invalid frob_floor");
    TORCH_CHECK(bad_flag.has_value(), "bad_flag is required (writable int32 CUDA tensor) on every staged ATG kernel");
    check_no_overlap(param_in, param_out, "param_out must be strictly disjoint from param_in (use staged buffers + mk_atg_commit_step)");
    check_no_overlap(mom_in, mom_out, "mom_out must be strictly disjoint from mom_in (use staged buffers + mk_atg_commit_step)");
    check_no_overlap(param_out, mom_in, "param_out overlaps mom_in");
    check_no_overlap(param_out, mom_out, "param_out overlaps mom_out");
    check_no_overlap(param_out, grad, "param_out overlaps grad");
    check_no_overlap(mom_out, param_in, "mom_out overlaps param_in");
    check_no_overlap(mom_out, grad, "mom_out overlaps grad");
    c10::cuda::CUDAGuard guard(param_in.device());
    TORCH_CHECK(
        bad_flag->is_cuda() && bad_flag->is_contiguous() &&
        !bad_flag->is_conj() && !bad_flag->is_neg() && !bad_flag->is_inference() &&
        bad_flag->device() == param_in.device() &&
        bad_flag->scalar_type() == torch::kInt32 && bad_flag->numel() >= 1,
        "bad_flag must be plain writable contiguous int32 CUDA tensor on param device"
    );
    check_no_overlap(*bad_flag, param_in, "bad_flag overlaps param_in");
    check_no_overlap(*bad_flag, param_out, "bad_flag overlaps param_out");
    check_no_overlap(*bad_flag, mom_in, "bad_flag overlaps mom_in");
    check_no_overlap(*bad_flag, mom_out, "bad_flag overlaps mom_out");
    check_no_overlap(*bad_flag, grad, "bad_flag overlaps grad");
    if (n_rows == 0 || D == 0) return;

    unsigned long long* rst_ptr = nullptr;
    if (restart_cnt.has_value()) {
        TORCH_CHECK(
            restart_cnt->is_cuda() && restart_cnt->is_contiguous() &&
            !restart_cnt->is_conj() && !restart_cnt->is_neg() && !restart_cnt->is_inference() &&
            restart_cnt->device() == param_in.device() &&
            restart_cnt->scalar_type() == torch::kInt64 && restart_cnt->numel() >= 1,
            "restart_cnt must be plain writable contiguous int64 CUDA tensor on param device"
        );
        check_no_overlap(*restart_cnt, param_in, "restart_cnt overlaps param_in");
        check_no_overlap(*restart_cnt, param_out, "restart_cnt overlaps param_out");
        check_no_overlap(*restart_cnt, mom_in, "restart_cnt overlaps mom_in");
        check_no_overlap(*restart_cnt, mom_out, "restart_cnt overlaps mom_out");
        check_no_overlap(*restart_cnt, grad, "restart_cnt overlaps grad");
        check_no_overlap(*bad_flag, *restart_cnt, "bad_flag overlaps restart_cnt");
        rst_ptr = reinterpret_cast<unsigned long long*>(restart_cnt->data_ptr<int64_t>());
    }
    int32_t* bad_ptr = bad_flag->data_ptr<int32_t>();
    const float wd_mul = static_cast<float>(1.0 - lr * wd);
    const bool apply_wd = (wd != 0.0);
    const float b_f = static_cast<float>(beta);
    const float ob_f = static_cast<float>(1.0 - beta);
    const int grid = static_cast<int>((static_cast<int64_t>(n_rows) + 7) / 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(param_in.get_device()).stream();

    auto launch = [&](auto p_tag, auto g_tag) {
        using PT = decltype(p_tag);
        using GT = decltype(g_tag);
        atg_rowwise_o6_step_kernel<PT, GT><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const PT*>(param_in.data_ptr()),
            reinterpret_cast<PT*>(param_out.data_ptr()),
            reinterpret_cast<const GT*>(grad.data_ptr()),
            mom_in.data_ptr<float>(), mom_out.data_ptr<float>(),
            rst_ptr, bad_ptr, n_rows, D,
            wd_mul, apply_wd, b_f, ob_f, eps,
            r_star, nesterov, frob_floor, guard_gamma
        );
    };

    if (param_in.scalar_type() == torch::kFloat32 && grad.scalar_type() == torch::kFloat32) {
        launch(float{}, float{});
    } else if (param_in.scalar_type() == torch::kFloat32 && grad.scalar_type() == torch::kFloat16) {
        launch(float{}, __half{});
    } else if (param_in.scalar_type() == torch::kFloat16 && grad.scalar_type() == torch::kFloat16) {
        launch(__half{}, __half{});
    } else if (param_in.scalar_type() == torch::kFloat16 && grad.scalar_type() == torch::kFloat32) {
        launch(__half{}, float{});
    } else {
        TORCH_CHECK(false, "Unsupported param/grad dtype combination (expected FP32/FP16)");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    param_out.unsafeGetTensorImpl()->bump_version();
    mom_out.unsafeGetTensorImpl()->bump_version();
    if (restart_cnt.has_value()) restart_cnt->unsafeGetTensorImpl()->bump_version();
    if (bad_flag.has_value()) bad_flag->unsafeGetTensorImpl()->bump_version();
}

void mk_atg_softsign_o6_step(
    torch::Tensor param_in, torch::Tensor param_out, torch::Tensor grad,
    torch::Tensor mom_in, torch::Tensor mom_out,
    double lr, double wd, double beta, double step_scale,
    bool nesterov, double ss_floor, double guard_gamma,
    bool has_box, double box_lo, double box_hi,
    c10::optional<torch::Tensor> restart_cnt,
    c10::optional<torch::Tensor> bad_flag
) {
    TORCH_CHECK(param_in.is_cuda() && param_in.is_contiguous() && !param_in.is_conj() && !param_in.is_neg(), "param_in must be plain contiguous CUDA");
    TORCH_CHECK(param_out.is_cuda() && param_out.is_contiguous() && !param_out.is_conj() && !param_out.is_neg() && !param_out.is_inference(), "param_out must be plain writable contiguous CUDA");
    TORCH_CHECK(grad.is_cuda() && grad.is_contiguous() && !grad.is_conj() && !grad.is_neg(), "grad must be plain contiguous CUDA");
    TORCH_CHECK(mom_in.is_cuda() && mom_in.is_contiguous() && !mom_in.is_conj() && !mom_in.is_neg() && mom_in.scalar_type() == torch::kFloat32, "mom_in must be plain FP32 CUDA");
    TORCH_CHECK(mom_out.is_cuda() && mom_out.is_contiguous() && !mom_out.is_conj() && !mom_out.is_neg() && !mom_out.is_inference() && mom_out.scalar_type() == torch::kFloat32, "mom_out must be plain writable FP32 CUDA");
    TORCH_CHECK(param_in.device() == param_out.device() && param_in.device() == grad.device() && param_in.device() == mom_in.device() && param_in.device() == mom_out.device(), "device mismatch");
    TORCH_CHECK(param_in.scalar_type() == param_out.scalar_type(), "param_in/param_out dtype mismatch");
    TORCH_CHECK(param_in.numel() == param_out.numel() && param_in.numel() == grad.numel() && param_in.numel() == mom_in.numel() && param_in.numel() == mom_out.numel(), "numel mismatch");
    TORCH_CHECK(std::isfinite(guard_gamma) && guard_gamma >= 0.0 && guard_gamma <= 1.0 - 1e-5, "guard_gamma must lie in [0, 1 - 1e-5]");
    TORCH_CHECK(bad_flag.has_value(), "bad_flag is required (writable int32 CUDA tensor) on every staged ATG kernel");
    check_no_overlap(param_in, param_out, "param_out must be strictly disjoint from param_in (use staged buffers + mk_atg_commit_step)");
    check_no_overlap(mom_in, mom_out, "mom_out must be strictly disjoint from mom_in (use staged buffers + mk_atg_commit_step)");
    check_no_overlap(param_out, mom_in, "param_out overlaps mom_in");
    check_no_overlap(param_out, mom_out, "param_out overlaps mom_out");
    check_no_overlap(param_out, grad, "param_out overlaps grad");
    check_no_overlap(mom_out, param_in, "mom_out overlaps param_in");
    check_no_overlap(mom_out, grad, "mom_out overlaps grad");
    c10::cuda::CUDAGuard guard(param_in.device());
    TORCH_CHECK(
        bad_flag->is_cuda() && bad_flag->is_contiguous() &&
        !bad_flag->is_conj() && !bad_flag->is_neg() && !bad_flag->is_inference() &&
        bad_flag->device() == param_in.device() &&
        bad_flag->scalar_type() == torch::kInt32 && bad_flag->numel() >= 1,
        "bad_flag must be plain writable contiguous int32 CUDA tensor on param device"
    );
    check_no_overlap(*bad_flag, param_in, "bad_flag overlaps param_in");
    check_no_overlap(*bad_flag, param_out, "bad_flag overlaps param_out");
    check_no_overlap(*bad_flag, mom_in, "bad_flag overlaps mom_in");
    check_no_overlap(*bad_flag, mom_out, "bad_flag overlaps mom_out");
    check_no_overlap(*bad_flag, grad, "bad_flag overlaps grad");
    const int64_t n_elem = param_in.numel();
    if (n_elem == 0) return;

    unsigned long long* rst_ptr = nullptr;
    if (restart_cnt.has_value()) {
        TORCH_CHECK(
            restart_cnt->is_cuda() && restart_cnt->is_contiguous() &&
            !restart_cnt->is_conj() && !restart_cnt->is_neg() && !restart_cnt->is_inference() &&
            restart_cnt->device() == param_in.device() &&
            restart_cnt->scalar_type() == torch::kInt64 && restart_cnt->numel() >= 1,
            "restart_cnt must be plain writable contiguous int64 CUDA tensor on param device"
        );
        check_no_overlap(*restart_cnt, param_in, "restart_cnt overlaps param_in");
        check_no_overlap(*restart_cnt, param_out, "restart_cnt overlaps param_out");
        check_no_overlap(*restart_cnt, mom_in, "restart_cnt overlaps mom_in");
        check_no_overlap(*restart_cnt, mom_out, "restart_cnt overlaps mom_out");
        check_no_overlap(*restart_cnt, grad, "restart_cnt overlaps grad");
        check_no_overlap(*bad_flag, *restart_cnt, "bad_flag overlaps restart_cnt");
        rst_ptr = reinterpret_cast<unsigned long long*>(restart_cnt->data_ptr<int64_t>());
    }
    int32_t* bad_ptr = bad_flag->data_ptr<int32_t>();
    const float wd_mul = static_cast<float>(1.0 - lr * wd);
    const bool apply_wd = (wd != 0.0);
    const float b_f = static_cast<float>(beta);
    const float ob_f = static_cast<float>(1.0 - beta);
    TORCH_CHECK(std::isfinite(step_scale) && step_scale >= 0.0 && std::isfinite(ss_floor) && ss_floor >= 0.0, "invalid step_scale or ss_floor");
    float lo_f = static_cast<float>(box_lo);
    float hi_f = static_cast<float>(box_hi);
    if (has_box) {
        TORCH_CHECK(std::isfinite(box_lo) && std::isfinite(box_hi) && box_lo <= box_hi, "invalid box_bounds");
        if (param_in.scalar_type() == torch::kFloat16) {
            lo_f = inward_f16_bound(box_lo, true);
            hi_f = inward_f16_bound(box_hi, false);
            TORCH_CHECK(
                std::isfinite(lo_f) && std::isfinite(hi_f) && lo_f <= hi_f &&
                static_cast<double>(lo_f) >= box_lo && static_cast<double>(hi_f) <= box_hi,
                "no representable FP16 value inside box_bounds"
            );
        } else {
            if (static_cast<double>(lo_f) < box_lo) lo_f = std::nextafter(lo_f, std::numeric_limits<float>::infinity());
            if (static_cast<double>(hi_f) > box_hi) hi_f = std::nextafter(hi_f, -std::numeric_limits<float>::infinity());
            TORCH_CHECK(std::isfinite(lo_f) && std::isfinite(hi_f) && lo_f <= hi_f, "no representable FP32 value inside box_bounds");
        }
    }
    const int64_t grid64 = (n_elem + 255) / 256;
    TORCH_CHECK(grid64 <= static_cast<int64_t>(INT_MAX), "grid exceeds int32");
    const int grid = static_cast<int>(grid64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(param_in.get_device()).stream();

    auto launch = [&](auto p_tag, auto g_tag) {
        using PT = decltype(p_tag);
        using GT = decltype(g_tag);
        atg_softsign_o6_step_kernel<PT, GT><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const PT*>(param_in.data_ptr()),
            reinterpret_cast<PT*>(param_out.data_ptr()),
            reinterpret_cast<const GT*>(grad.data_ptr()),
            mom_in.data_ptr<float>(), mom_out.data_ptr<float>(),
            rst_ptr, bad_ptr, n_elem,
            wd_mul, apply_wd, b_f, ob_f, step_scale, nesterov, ss_floor, guard_gamma, has_box, lo_f, hi_f
        );
    };

    if (param_in.scalar_type() == torch::kFloat32 && grad.scalar_type() == torch::kFloat32) {
        launch(float{}, float{});
    } else if (param_in.scalar_type() == torch::kFloat32 && grad.scalar_type() == torch::kFloat16) {
        launch(float{}, __half{});
    } else if (param_in.scalar_type() == torch::kFloat16 && grad.scalar_type() == torch::kFloat16) {
        launch(__half{}, __half{});
    } else if (param_in.scalar_type() == torch::kFloat16 && grad.scalar_type() == torch::kFloat32) {
        launch(__half{}, float{});
    } else {
        TORCH_CHECK(false, "Unsupported param/grad dtype combination (expected FP32/FP16)");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    param_out.unsafeGetTensorImpl()->bump_version();
    mom_out.unsafeGetTensorImpl()->bump_version();
    if (restart_cnt.has_value()) restart_cnt->unsafeGetTensorImpl()->bump_version();
    if (bad_flag.has_value()) bad_flag->unsafeGetTensorImpl()->bump_version();
}

void mk_atg_commit_step(
    std::vector<torch::Tensor> dsts,
    std::vector<torch::Tensor> srcs,
    torch::Tensor bad_flag,
    torch::Tensor tmp_restarts,
    c10::optional<torch::Tensor> live_restarts,
    c10::optional<torch::Tensor> nf_skips
) {
    TORCH_CHECK(dsts.size() == srcs.size(), "dsts/srcs length mismatch");
    TORCH_CHECK(bad_flag.is_cuda() && bad_flag.is_contiguous() && !bad_flag.is_conj() && !bad_flag.is_neg() && bad_flag.scalar_type() == torch::kInt32 && bad_flag.numel() >= 1, "bad_flag must be plain int32 CUDA");
    TORCH_CHECK(tmp_restarts.is_cuda() && tmp_restarts.is_contiguous() && !tmp_restarts.is_conj() && !tmp_restarts.is_neg() && tmp_restarts.scalar_type() == torch::kInt64 && tmp_restarts.numel() >= 1 && tmp_restarts.device() == bad_flag.device(), "tmp_restarts must be plain int64 CUDA");

    struct SpanRec {
        uintptr_t lo;
        uintptr_t hi;
        bool writable;
    };
    std::vector<SpanRec> spans;
    spans.reserve(2 * dsts.size() + 4);
    auto add_span = [&](const torch::Tensor& t, bool writable) {
        if (t.numel() <= 0) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(t.data_ptr());
        const uintptr_t hi = lo + static_cast<uintptr_t>(t.numel()) * static_cast<uintptr_t>(t.element_size());
        spans.push_back({lo, hi, writable});
    };

    // Upfront complete validation of ALL dtypes, grids, and global cross-pair aliasing BEFORE launching ANY kernel (closes A3 #1 & C5 #13!)
    add_span(bad_flag, false);
    add_span(tmp_restarts, false);
    for (size_t i = 0; i < dsts.size(); ++i) {
        const auto& d = dsts[i];
        const auto& s = srcs[i];
        TORCH_CHECK(d.is_cuda() && d.is_contiguous() && !d.is_conj() && !d.is_neg() && !d.is_inference(), "commit dst must be plain writable contiguous CUDA");
        TORCH_CHECK(s.is_cuda() && s.is_contiguous() && !s.is_conj() && !s.is_neg(), "commit src must be plain contiguous CUDA");
        TORCH_CHECK(d.device() == bad_flag.device() && s.device() == bad_flag.device(), "commit device mismatch");
        TORCH_CHECK(d.scalar_type() == s.scalar_type() && d.numel() == s.numel(), "commit dtype/numel mismatch");
        TORCH_CHECK(
            d.scalar_type() == torch::kFloat32 || d.scalar_type() == torch::kFloat16,
            "commit supports FP32 and FP16 tensors"
        );
        const int64_t grid64 = (d.numel() + 255) / 256;
        TORCH_CHECK(grid64 <= static_cast<int64_t>(INT_MAX), "commit grid exceeds int32");
        add_span(d, true);
        add_span(s, false);
    }
    unsigned long long* live_rst_ptr = nullptr;
    if (live_restarts.has_value()) {
        TORCH_CHECK(live_restarts->is_cuda() && live_restarts->is_contiguous() && !live_restarts->is_conj() && !live_restarts->is_neg() && !live_restarts->is_inference() && live_restarts->scalar_type() == torch::kInt64 && live_restarts->numel() >= 1 && live_restarts->device() == bad_flag.device(), "live_restarts invalid");
        add_span(*live_restarts, true);
        live_rst_ptr = reinterpret_cast<unsigned long long*>(live_restarts->data_ptr<int64_t>());
    }
    unsigned long long* nf_ptr = nullptr;
    if (nf_skips.has_value()) {
        TORCH_CHECK(nf_skips->is_cuda() && nf_skips->is_contiguous() && !nf_skips->is_conj() && !nf_skips->is_neg() && !nf_skips->is_inference() && nf_skips->scalar_type() == torch::kInt64 && nf_skips->numel() >= 1 && nf_skips->device() == bad_flag.device(), "nf_skips invalid");
        add_span(*nf_skips, true);
        nf_ptr = reinterpret_cast<unsigned long long*>(nf_skips->data_ptr<int64_t>());
    }

    std::sort(spans.begin(), spans.end(), [](const SpanRec& a, const SpanRec& b) {
        return (a.lo < b.lo) || (a.lo == b.lo && a.hi < b.hi);
    });
    uintptr_t max_hi_all = 0;
    uintptr_t max_hi_w = 0;
    bool have_all = false;
    bool have_w = false;
    for (const auto& sp : spans) {
        if (sp.writable && have_all && sp.lo < max_hi_all) {
            TORCH_CHECK(false, "mk_atg_commit_step: writable buffer overlaps another commit buffer");
        }
        if (!sp.writable && have_w && sp.lo < max_hi_w) {
            TORCH_CHECK(false, "mk_atg_commit_step: read buffer overlaps a writable commit buffer");
        }
        if (!have_all || sp.hi > max_hi_all) {
            max_hi_all = sp.hi;
            have_all = true;
        }
        if (sp.writable && (!have_w || sp.hi > max_hi_w)) {
            max_hi_w = sp.hi;
            have_w = true;
        }
    }

    c10::cuda::CUDAGuard guard(bad_flag.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(bad_flag.get_device()).stream();
    const int32_t* bad_ptr = bad_flag.data_ptr<int32_t>();

    for (size_t i = 0; i < dsts.size(); ++i) {
        auto& d = dsts[i];
        const auto& s = srcs[i];
        const int64_t n_elem = d.numel();
        if (n_elem == 0) continue;
        const int grid = static_cast<int>((n_elem + 255) / 256);
        if (d.scalar_type() == torch::kFloat32) {
            atg_commit_if_ok_kernel<float><<<grid, 256, 0, stream>>>(
                d.data_ptr<float>(), s.data_ptr<float>(), bad_ptr, n_elem
            );
        } else {
            atg_commit_if_ok_kernel<__half><<<grid, 256, 0, stream>>>(
                reinterpret_cast<__half*>(d.data_ptr()),
                reinterpret_cast<const __half*>(s.data_ptr()),
                bad_ptr, n_elem
            );
        }
        d.unsafeGetTensorImpl()->bump_version();
    }
    atg_finalize_step_kernel<<<1, 1, 0, stream>>>(
        bad_ptr,
        reinterpret_cast<const unsigned long long*>(tmp_restarts.data_ptr<int64_t>()),
        live_rst_ptr,
        nf_ptr
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (live_restarts.has_value()) live_restarts->unsafeGetTensorImpl()->bump_version();
    if (nf_skips.has_value()) nf_skips->unsafeGetTensorImpl()->bump_version();
}

torch::Tensor mk_atg_frob_active_u256(torch::Tensor flat, double eps) {
    TORCH_CHECK(flat.is_cuda() && flat.is_contiguous() && !flat.is_conj() && !flat.is_neg() && flat.scalar_type() == torch::kFloat32, "flat must be plain contiguous FP32 CUDA");
    TORCH_CHECK(flat.dim() == 2 && (eps == 0.0 || eps == 1e-12), "flat must be 2D and eps in {0.0, 1e-12}");
    c10::cuda::CUDAGuard guard(flat.device());
    const int64_t n64 = flat.size(0);
    const int64_t d64 = flat.size(1);
    TORCH_CHECK(n64 <= static_cast<int64_t>(INT_MAX) && d64 <= static_cast<int64_t>(INT_MAX), "shape exceeds int32");
    auto out = torch::empty({n64}, flat.options().dtype(torch::kBool));
    if (n64 == 0) return out;
    const int grid = static_cast<int>((n64 + 7) / 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(flat.get_device()).stream();
    atg_frob_active_u256_kernel<<<grid, 256, 0, stream>>>(
        flat.data_ptr<float>(), out.data_ptr<bool>(),
        static_cast<int>(n64), static_cast<int>(d64), eps
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor mk_semantic_vis_nonfin(
    torch::Tensor q_doc, torch::Tensor q_ev,
    torch::Tensor m_doc, torch::Tensor m_ev, torch::Tensor m_nf
) {
    TORCH_CHECK(q_doc.is_cuda() && q_doc.is_contiguous() && !q_doc.is_conj() && !q_doc.is_neg() && q_doc.scalar_type() == torch::kInt64 && q_doc.dim() == 2, "q_doc must be plain [B, Q] int64 CUDA");
    TORCH_CHECK(q_ev.is_cuda() && q_ev.is_contiguous() && !q_ev.is_conj() && !q_ev.is_neg() && q_ev.scalar_type() == torch::kInt64 && q_ev.sizes() == q_doc.sizes(), "q_ev mismatch");
    TORCH_CHECK(m_doc.is_cuda() && m_doc.is_contiguous() && !m_doc.is_conj() && !m_doc.is_neg() && m_doc.scalar_type() == torch::kInt64 && m_doc.dim() == 2 && m_doc.size(0) == q_doc.size(0), "m_doc mismatch");
    TORCH_CHECK(m_ev.is_cuda() && m_ev.is_contiguous() && !m_ev.is_conj() && !m_ev.is_neg() && m_ev.scalar_type() == torch::kInt64 && m_ev.sizes() == m_doc.sizes(), "m_ev mismatch");
    TORCH_CHECK(m_nf.is_cuda() && m_nf.is_contiguous() && !m_nf.is_conj() && !m_nf.is_neg() && m_nf.scalar_type() == torch::kUInt8 && m_nf.sizes() == m_doc.sizes(), "m_nf must be plain [B, M] uint8 CUDA");
    TORCH_CHECK(q_doc.device() == q_ev.device() && q_doc.device() == m_doc.device() && q_doc.device() == m_ev.device() && q_doc.device() == m_nf.device(), "device mismatch");
    c10::cuda::CUDAGuard guard(q_doc.device());
    const int64_t B64 = q_doc.size(0);
    const int64_t Q64 = q_doc.size(1);
    const int64_t M64 = m_doc.size(1);
    TORCH_CHECK(B64 <= static_cast<int64_t>(INT_MAX) && Q64 <= static_cast<int64_t>(INT_MAX) && M64 <= static_cast<int64_t>(INT_MAX), "shape exceeds int32");
    auto out = torch::zeros({B64, Q64}, q_doc.options().dtype(torch::kBool));
    if (B64 == 0 || Q64 == 0 || M64 == 0) return out;
    const unsigned int gx = static_cast<unsigned int>((Q64 + 255) / 256);
    const unsigned int gy = static_cast<unsigned int>(B64 < 65535 ? B64 : 65535);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_doc.get_device()).stream();
    semantic_vis_nonfin_kernel<<<dim3(gx, gy, 1u), 256, 0, stream>>>(
        q_doc.data_ptr<int64_t>(), q_ev.data_ptr<int64_t>(),
        m_doc.data_ptr<int64_t>(), m_ev.data_ptr<int64_t>(),
        m_nf.data_ptr<uint8_t>(), out.data_ptr<bool>(),
        static_cast<int>(B64), static_cast<int>(Q64), static_cast<int>(M64)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mk_atg_clos3_o6_step", &mk_atg_clos3_o6_step, "Fused ATG O6 Clos-3 block step (CUDA, staged)");
    m.def("mk_atg_rowwise_o6_step", &mk_atg_rowwise_o6_step, "Fused ATG O6 rowwise/filter_dw step (CUDA, staged)");
    m.def("mk_atg_softsign_o6_step", &mk_atg_softsign_o6_step, "Fused ATG O6 scalar softsign+box step (CUDA, staged)");
    m.def("mk_atg_commit_step", &mk_atg_commit_step, "Atomic two-phase on-device commit + finalize (CUDA)");
    m.def("mk_atg_frob_active_u256", &mk_atg_frob_active_u256, "Exact 256-bit Frobenius threshold mask for eps in {0.0, 1e-12} (CUDA)");
    m.def("mk_semantic_vis_nonfin", &mk_semantic_vis_nonfin, "Zero-sync visible nonfinite memory check (CUDA)");
}
"""

_V67_ATG_EXT = None


def _get_v67_atg_ext():
    global _V67_ATG_EXT
    if _V67_ATG_EXT is not None:
        return _V67_ATG_EXT
    if not torch.cuda.is_available():
        return None
    from torch.utils.cpp_extension import load_inline
    h = hashlib.sha256(_V67_ATG_CUDA_SRC.encode()).hexdigest()[:12]
    _V67_ATG_EXT = load_inline(
        name=f"chord_v67_atg_optim_{h}",
        cpp_sources="",
        cuda_sources=_V67_ATG_CUDA_SRC,
        functions=None,
        with_cuda=True,
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )
    return _V67_ATG_EXT


def _validate_staged_cuda_args(
    param_in: torch.Tensor,
    param_out: torch.Tensor,
    mom_in: torch.Tensor,
    mom_out: torch.Tensor,
    bad_flag_dev: torch.Tensor | None,
) -> None:
    """Enforce non-None writable `bad_flag_dev` and strictly disjoint live-in vs staged-out storage (closes R6-4!)."""
    if bad_flag_dev is None or (not isinstance(bad_flag_dev, torch.Tensor)):
        raise ValueError("Staged CUDA ATG kernel requires a writable non-None int32 `bad_flag_dev` tensor")
    if bad_flag_dev.is_inference() or bad_flag_dev.dtype != torch.int32 or bad_flag_dev.numel() < 1:
        raise ValueError("`bad_flag_dev` must be a writable int32 tensor with numel >= 1")
    for name, a, b in (
        ("param_in/param_out", param_in, param_out),
        ("mom_in/mom_out", mom_in, mom_out),
    ):
        if a.numel() > 0 and b.numel() > 0 and a.device == b.device:
            a0 = int(a.data_ptr())
            a1 = a0 + int(a.numel()) * int(a.element_size())
            b0 = int(b.data_ptr())
            b1 = b0 + int(b.numel()) * int(b.element_size())
            if not (a1 <= b0 or b1 <= a0):
                raise ValueError(
                    f"Staged CUDA ATG kernel forbids aliased/overlapping {name} storage "
                    "(use disjoint staged output buffers + mk_atg_commit_step!)"
                )


def _mk_v67_clos3_backend(
    param_in: torch.Tensor, param_out: torch.Tensor, grad: torch.Tensor,
    mom_in: torch.Tensor, mom_out: torch.Tensor,
    lr: float, wd: float, beta: float, eps: float, step_scale: float,
    ns_steps: int, ns_order: str, nesterov: bool,
    frob_floor: float, guard_gamma: float,
    restart_dev: torch.Tensor | None,
    bad_flag_dev: torch.Tensor,
) -> None:
    _validate_staged_cuda_args(param_in, param_out, mom_in, mom_out, bad_flag_dev)
    ext = _get_v67_atg_ext()
    g_c = grad.detach().resolve_conj().resolve_neg().contiguous()
    ext.mk_atg_clos3_o6_step(
        param_in, param_out, g_c, mom_in, mom_out,
        float(lr), float(wd), float(beta), float(eps), float(step_scale),
        int(ns_steps), bool(ns_order == "quintic"), bool(nesterov),
        float(frob_floor), float(guard_gamma), restart_dev, bad_flag_dev,
    )


def _mk_v67_rowwise_backend(
    param_in: torch.Tensor, param_out: torch.Tensor, grad: torch.Tensor,
    mom_in: torch.Tensor, mom_out: torch.Tensor,
    n_rows: int, d_row: int, lr: float, wd: float, beta: float, eps: float, r_star: float,
    nesterov: bool, frob_floor: float, guard_gamma: float,
    restart_dev: torch.Tensor | None,
    bad_flag_dev: torch.Tensor,
) -> None:
    _validate_staged_cuda_args(param_in, param_out, mom_in, mom_out, bad_flag_dev)
    ext = _get_v67_atg_ext()
    g_c = grad.detach().resolve_conj().resolve_neg().contiguous()
    ext.mk_atg_rowwise_o6_step(
        param_in, param_out, g_c, mom_in, mom_out,
        int(n_rows), int(d_row),
        float(lr), float(wd), float(beta), float(eps), float(r_star),
        bool(nesterov), float(frob_floor), float(guard_gamma), restart_dev, bad_flag_dev,
    )


def _mk_v67_softsign_backend(
    param_in: torch.Tensor, param_out: torch.Tensor, grad: torch.Tensor,
    mom_in: torch.Tensor, mom_out: torch.Tensor,
    lr: float, wd: float, beta: float, step_scale: float,
    nesterov: bool, ss_floor: float, guard_gamma: float,
    box_bounds: tuple[float, float] | None,
    restart_dev: torch.Tensor | None,
    bad_flag_dev: torch.Tensor,
) -> None:
    _validate_staged_cuda_args(param_in, param_out, mom_in, mom_out, bad_flag_dev)
    ext = _get_v67_atg_ext()
    g_c = grad.detach().resolve_conj().resolve_neg().contiguous()
    has_box = box_bounds is not None
    lo = float(box_bounds[0]) if has_box else 0.0
    hi = float(box_bounds[1]) if has_box else 0.0
    ext.mk_atg_softsign_o6_step(
        param_in, param_out, g_c, mom_in, mom_out,
        float(lr), float(wd), float(beta), float(step_scale),
        bool(nesterov), float(ss_floor), float(guard_gamma),
        has_box, lo, hi, restart_dev, bad_flag_dev,
    )


def _mk_v67_commit_step_backend(
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
    bad_flag_dev: torch.Tensor,
    tmp_restarts_dev: torch.Tensor,
    live_restarts_dev: torch.Tensor | None,
    nf_skips_dev: torch.Tensor | None,
) -> None:
    ext = _get_v67_atg_ext()
    dsts = [d for d, _ in pairs]
    srcs = [s for _, s in pairs]
    ext.mk_atg_commit_step(dsts, srcs, bad_flag_dev, tmp_restarts_dev, live_restarts_dev, nf_skips_dev)


def _mk_v67_frob_active_backend(flat: torch.Tensor, eps: float) -> torch.Tensor:
    ext = _get_v67_atg_ext()
    flat_c = flat.detach().resolve_conj().resolve_neg().contiguous()
    return ext.mk_atg_frob_active_u256(flat_c, float(eps))


def _compute_vis_nonfin(
    q_doc: torch.Tensor,
    q_ev: torch.Tensor,
    m_doc: torch.Tensor,
    m_ev: torch.Tensor,
    m_nf: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync, memory-bounded per-query check for any visible valid-nonfinite memory slot (closes C5/C6)."""
    b, q_len = q_doc.shape
    m_len = m_doc.size(1)
    if b == 0 or q_len == 0 or m_len == 0:
        return torch.zeros((b, q_len), dtype=torch.bool, device=q_doc.device)
    if q_doc.is_cuda:
        ext = _get_v67_atg_ext()
        if ext is not None:
            return ext.mk_semantic_vis_nonfin(
                q_doc.detach().resolve_conj().resolve_neg().to(torch.int64).contiguous(),
                q_ev.detach().resolve_conj().resolve_neg().to(torch.int64).contiguous(),
                m_doc.detach().resolve_conj().resolve_neg().to(torch.int64).contiguous(),
                m_ev.detach().resolve_conj().resolve_neg().to(torch.int64).contiguous(),
                m_nf.detach().resolve_conj().resolve_neg().bool().to(torch.uint8).contiguous(),
            )
    # CPU / fallback: memory-bounded chunked visibility check (<= 1 MiB working bool tensor)
    q_chunk = max(1, min(q_len, 1_048_576 // max(1, b * m_len)))
    out_parts = []
    md_u = m_doc.detach().resolve_conj().resolve_neg().to(torch.int64).unsqueeze(1)
    me_u = m_ev.detach().resolve_conj().resolve_neg().to(torch.int64).unsqueeze(1)
    nf_u = m_nf.detach().resolve_conj().resolve_neg().bool().unsqueeze(1)
    for q0 in range(0, q_len, q_chunk):
        q1 = min(q_len, q0 + q_chunk)
        qd_sl = q_doc[:, q0:q1].detach().resolve_conj().resolve_neg().to(torch.int64).unsqueeze(2)
        qe_sl = q_ev[:, q0:q1].detach().resolve_conj().resolve_neg().to(torch.int64).unsqueeze(2)
        vis_nf = ((md_u == qd_sl) & (me_u <= qe_sl) & nf_u).any(dim=2)
        out_parts.append(vis_nf)
    return out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=1)


# =============================================================================
# Fast-Mode Checked Provenance & Seamless Audit-State Bridge (Closes C2!)
# =============================================================================

_V67_FAST_ORIGIN_SECRET = os.urandom(32)
_V67_FAST_RAIL_REGISTRY: dict[tuple[int, int], tuple[Any, ...]] = {}


def _tensor_ver(t: torch.Tensor | None) -> int | None:
    if t is None or t.is_inference():
        return None
    return int(t._version)


def _tensor_skey(t: torch.Tensor) -> tuple:
    return (int(t.data_ptr()), int(t.storage_offset()), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)


_INFERENCE_SENTINEL = object()


def _capture_tensor_binding(t: torch.Tensor | None):
    """Bind tensor identity, layout, autograd version, and (on CPU) content fingerprint (closes C2!).

    Inference-mode tensors have no `_version` counter and cannot be proven unmodified; they return
    `_INFERENCE_SENTINEL` so unverifiable inference-mode states are never registered for sealing.
    """
    if t is None:
        return None
    if t.is_inference():
        return _INFERENCE_SENTINEL
    fp = None
    if t.device.type == "cpu":
        import models_chord_v66 as v66  # noqa: E402
        fp = v66._tensor_fingerprint(t)
    return (id(t), _tensor_skey(t), int(t._version), fp)


def _verify_tensor_binding(t: torch.Tensor | None, bind) -> bool:
    if bind is None:
        return t is None
    if bind is _INFERENCE_SENTINEL or t is None or t.is_inference():
        return False
    tid, skey, ver, fp = bind
    if id(t) != tid or _tensor_skey(t) != skey or int(t._version) != ver:
        return False
    if fp is not None:
        import models_chord_v66 as v66  # noqa: E402
        if v66._tensor_fingerprint(t) != fp:
            return False
    return True


def _capture_meta_bindings(meta) -> tuple | None:
    """Capture creation-time bindings for EVERY tensor inside `MultimodalBatchMeta` (closes C2!)."""
    fields = (
        meta.lexical_id,
        meta.is_lex,
        meta.modality,
        meta.doc_id,
        meta.event_id,
        meta.span_id,
        meta.route,
    )
    m_binds = []
    for t in fields:
        b = _capture_tensor_binding(t)
        if b is _INFERENCE_SENTINEL:
            return None
        m_binds.append(b)
    fm = meta.fine_mem
    fm_binds = None
    if fm is not None:
        fm_list = []
        for t in (fm.feats, fm.doc_id, fm.event_id, fm.modality, fm.valid, fm.pos_yx):
            b = _capture_tensor_binding(t)
            if b is _INFERENCE_SENTINEL:
                return None
            fm_list.append(b)
        fm_binds = (id(fm), tuple(fm_list))
    return (tuple(m_binds), fm_binds)


def _verify_meta_bindings(meta, bindings: tuple | None) -> bool:
    if bindings is None:
        return False
    m_binds, fm_binds = bindings
    fields = (
        meta.lexical_id,
        meta.is_lex,
        meta.modality,
        meta.doc_id,
        meta.event_id,
        meta.span_id,
        meta.route,
    )
    for t, b in zip(fields, m_binds):
        if not _verify_tensor_binding(t, b):
            return False
    fm = meta.fine_mem
    if fm_binds is None:
        return fm is None
    if fm is None or id(fm) != fm_binds[0]:
        return False
    for t, b in zip((fm.feats, fm.doc_id, fm.event_id, fm.modality, fm.valid, fm.pos_yx), fm_binds[1]):
        if not _verify_tensor_binding(t, b):
            return False
    return True


def _stamp_fast_fine_mem(model: nn.Module, fine_mem) -> None:
    head = getattr(model, "semantic_head", None)
    binds = []
    for t in (fine_mem.feats, fine_mem.doc_id, fine_mem.event_id, fine_mem.modality, fine_mem.valid, fine_mem.pos_yx):
        b = _capture_tensor_binding(t)
        if b is _INFERENCE_SENTINEL:
            # Unverifiable inference-mode fine memory must NOT be stamped as sealable (closes C2!)
            return
        binds.append(b)
    token = (
        _V67_FAST_ORIGIN_SECRET,
        id(model),
        id(head) if head is not None else 0,
        tuple(binds),
    )
    object.__setattr__(fine_mem, "_v67_fast_origin", token)


def _has_valid_fast_fine_mem_origin(
    fm,
    *,
    expected_model_id: int | None = None,
    expected_head_id: int | None = None,
) -> bool:
    orig = getattr(fm, "_v67_fast_origin", None)
    if orig is None or not isinstance(orig, tuple) or len(orig) != 4:
        return False
    if orig[0] is not _V67_FAST_ORIGIN_SECRET:
        return False
    if expected_model_id is not None and orig[1] != expected_model_id:
        return False
    if expected_head_id is not None and orig[2] != expected_head_id:
        return False
    binds = orig[3]
    if not isinstance(binds, tuple) or len(binds) != 6:
        return False
    for t, b in zip((fm.feats, fm.doc_id, fm.event_id, fm.modality, fm.valid, fm.pos_yx), binds):
        if not _verify_tensor_binding(t, b):
            return False
    return True


def _seal_fast_fine_mem_if_trusted(
    fm,
    *,
    expected_model_id: int | None = None,
    expected_head_id: int | None = None,
):
    import models_chord_v66 as v66  # noqa: E402

    if fm is None or getattr(fm, "_origin_sealed", False):
        return fm
    if not _has_valid_fast_fine_mem_origin(
        fm, expected_model_id=expected_model_id, expected_head_id=expected_head_id
    ):
        return fm
    fm_doc = fm.doc_id.detach().clone()
    fm_ev = fm.event_id.detach().clone()
    fm_mod = fm.modality.detach().clone()
    fm_val = fm.valid.detach().clone()
    return v66.FineEvidenceMemory(
        feats=fm.feats,
        doc_id=fm_doc,
        event_id=fm_ev,
        modality=fm_mod,
        valid=fm_val,
        pos_yx=fm.pos_yx,
        _origin_feats_id=id(fm.feats),
        _origin_digest=v66._tensor_fingerprint(fm.feats),
        _origin_provenance=(fm_doc.detach().clone(), fm_ev.detach().clone(), fm_mod.detach().clone()),
        _origin_seal=v66._compute_fine_mem_seal(fm.feats, fm.pos_yx, fm_doc, fm_ev, fm_mod, fm_val),
        _origin_sealed=True,
    )


def _register_fast_state(
    model: nn.Module,
    u: torch.Tensor,
    v: torch.Tensor,
    uq: torch.Tensor,
    vq: torch.Tensor,
    x0: torch.Tensor,
    meta,
    *,
    layer_pos: int,
) -> None:
    bind_uq = _capture_tensor_binding(uq)
    bind_vq = _capture_tensor_binding(vq)
    bind_u = _capture_tensor_binding(u)
    bind_v = _capture_tensor_binding(v)
    bind_x0 = _capture_tensor_binding(x0)
    bind_meta = _capture_meta_bindings(meta)
    if (
        bind_uq is _INFERENCE_SENTINEL
        or bind_vq is _INFERENCE_SENTINEL
        or bind_u is _INFERENCE_SENTINEL
        or bind_v is _INFERENCE_SENTINEL
        or bind_x0 is _INFERENCE_SENTINEL
        or bind_meta is None
    ):
        # Unverifiable inference-mode rails/anchors/metadata are never blessed for checked sealing (closes C2!)
        return
    key = (id(uq), id(vq))
    ref_uq = weakref.ref(uq)
    ref_vq = weakref.ref(vq)
    ref_u = weakref.ref(u)
    ref_v = weakref.ref(v)
    ref_meta = weakref.ref(meta)
    ref_x0 = weakref.ref(x0)
    entry = (
        ref_uq, ref_vq, ref_u, ref_v,
        id(model), int(layer_pos), ref_meta, ref_x0,
        bind_uq, bind_vq, bind_u, bind_v, bind_x0, bind_meta,
    )
    _V67_FAST_RAIL_REGISTRY[key] = entry

    def _cleanup(_k=key, _e=entry):
        if _V67_FAST_RAIL_REGISTRY.get(_k) is _e:
            _V67_FAST_RAIL_REGISTRY.pop(_k, None)

    weakref.finalize(uq, _cleanup)
    weakref.finalize(vq, _cleanup)


def _lookup_fast_rails(
    model: nn.Module,
    uq: torch.Tensor,
    vq: torch.Tensor,
    *,
    u: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    x0: torch.Tensor | None = None,
    meta=None,
) -> tuple[int, Any, torch.Tensor] | None:
    entry = _V67_FAST_RAIL_REGISTRY.get((id(uq), id(vq)))
    if entry is None:
        return None
    (
        ref_uq, ref_vq, ref_u, ref_v,
        model_id, layer_pos, ref_meta, ref_x0,
        bind_uq, bind_vq, bind_u, bind_v, bind_x0, bind_meta,
    ) = entry
    if model_id != id(model):
        return None
    if ref_uq() is not uq or ref_vq() is not vq:
        return None
    if not _verify_tensor_binding(uq, bind_uq) or not _verify_tensor_binding(vq, bind_vq):
        return None
    if u is not None:
        if ref_u() is not u or not _verify_tensor_binding(u, bind_u):
            return None
    if v is not None:
        if ref_v() is not v or not _verify_tensor_binding(v, bind_v):
            return None
    reg_meta = ref_meta()
    reg_x0 = ref_x0()
    if reg_meta is None or reg_x0 is None:
        return None
    if not _verify_tensor_binding(reg_x0, bind_x0):
        return None
    if not _verify_meta_bindings(reg_meta, bind_meta):
        return None
    if x0 is not None and x0 is not reg_x0:
        return None
    if meta is not None and meta is not reg_meta:
        import models_chord_v66 as v66  # noqa: E402
        reg_snap = v66._capture_meta_snapshot(reg_meta)
        if not v66._snapshot_matches_meta(reg_snap, meta):
            return None
    return layer_pos, reg_meta, reg_x0


def seal_fast_meta(
    model: nn.Module,
    meta,
    *,
    expected_bn: tuple[int, int] | None = None,
    expected_device: torch.device | None = None,
    require_route: bool | None = None,
):
    """Upgrade a fast-mode `MultimodalBatchMeta` produced by `model` into a checked, HMAC-sealed audit meta.

    Forged or tampered external `FineEvidenceMemory` objects lacking `model`'s in-process fast-origin
    token are NOT sealed and will still be rejected by `validate_schedule_meta` / `_verify_fine_mem_seal`.
    """
    import models_chord_v66 as v66  # noqa: E402

    fm = meta.fine_mem
    if fm is not None and not getattr(fm, "_origin_sealed", False):
        fm_sealed = _seal_fast_fine_mem_if_trusted(fm, expected_model_id=id(model))
        if fm_sealed is not fm:
            meta = v66.MultimodalBatchMeta(
                lexical_id=meta.lexical_id,
                is_lex=meta.is_lex,
                modality=meta.modality,
                doc_id=meta.doc_id,
                event_id=meta.event_id,
                span_id=meta.span_id,
                route=meta.route,
                fine_mem=fm_sealed,
            )
    return model._ensure_valid_meta(
        meta,
        expected_bn=expected_bn,
        expected_device=expected_device,
        require_route=require_route,
    )


def seal_fast_state(model: nn.Module, state):
    """Transition a fast-mode `ChordV66State` into a fully bound, HMAC-sealed audit state (closes C2).

    Usable both while the megakernel is active and before/after `disable_chord_v67_megakernel(...)`
    so callers can freely mix fast training with checked `read(..., return_aux=True)`, paged retrieval,
    and bit-exact `invert(...)`. Rejects forged or mutated states.
    """
    import models_chord_v66 as v66  # noqa: E402

    if getattr(state, "_exec_snapshot", None) is not None:
        v66._resolve_rail_exec_snapshot(
            (state.u, state.v, state.uq, state.vq),
            ("u", "v", "uq", "vq"),
            state._exec_snapshot,
            state.meta,
            model_id=id(model),
            x0=state.x0,
            allow_unbound=False,
        )
        return state
    reg = _lookup_fast_rails(
        model, state.uq, state.vq, u=state.u, v=state.v, x0=state.x0, meta=state.meta
    )
    if reg is None:
        raise ValueError("State is not a valid unmodified fast-mode state produced by this model")
    layer_pos, _reg_meta, _reg_x0 = reg
    sealed_meta = seal_fast_meta(
        model,
        state.meta,
        expected_bn=(state.uq.size(0), state.uq.size(1)),
        expected_device=state.uq.device,
        require_route=bool(getattr(model, "pointer", False)),
    )
    snap = v66._capture_meta_snapshot(sealed_meta)
    anchor_fp = v66._tensor_fingerprint(state.x0)
    u_s = state.u.clone()
    v_s = state.v.clone()
    uq_s = state.uq.clone()
    vq_s = state.vq.clone()
    for t_b, role in ((u_s, "u"), (v_s, "v"), (uq_s, "uq"), (vq_s, "vq")):
        v66._bind_rail_exec_snapshot(
            t_b, snap, role=role, layer_pos=layer_pos, model_id=id(model), anchor_fp=anchor_fp
        )
    return v66.ChordV66State(u_s, v_s, uq_s, vq_s, state.x0, sealed_meta, _exec_snapshot=snap)


def _is_canonical_sem_method(cls: type, attr: str) -> bool:
    """Return True if `cls.<attr>` is the unoverridden `SemanticEvidenceHeadV66` or `SemanticEvidenceHeadV67` method."""
    import models_chord_v66 as v66  # noqa: E402
    import models_chord_v67 as m67  # noqa: E402

    meth = getattr(cls, attr, None)
    return (
        meth is getattr(v66.SemanticEvidenceHeadV66, attr, None)
        or meth is getattr(m67.SemanticEvidenceHeadV67, attr, None)
    )


def _call_canonical_sem_forward(
    self,
    h_full: torch.Tensor,
    meta,
    *,
    positions=None,
    mode: str = "dense",
    return_aux: bool = False,
    page_size: int | None = None,
    open_pages: int | None = None,
    rail_nonfin: torch.Tensor | None = None,
):
    """Dispatch fallback to `SemanticEvidenceHeadV67.forward` (supports Part V Clos-3!) or `V66.forward`."""
    import models_chord_v66 as v66  # noqa: E402
    import models_chord_v67 as m67  # noqa: E402

    if isinstance(self, m67.SemanticEvidenceHeadV67):
        return m67.SemanticEvidenceHeadV67.forward(
            self, h_full, meta, positions=positions, mode=mode, return_aux=return_aux,
            page_size=page_size, open_pages=open_pages, rail_nonfin=rail_nonfin,
        )
    return v66.SemanticEvidenceHeadV66.forward(
        self, h_full, meta, positions=positions, mode=mode, return_aux=return_aux,
        page_size=page_size, open_pages=open_pages, rail_nonfin=rail_nonfin,
    )


def _semantic_head_has_custom_override(model: nn.Module) -> bool:
    """Return True if `model.semantic_head` has any class or instance override on forward/retrieve_dense/_build_memory."""
    import cuda_chord_v66_megakernel_v4 as mk4  # noqa: E402
    import models_chord_v66 as v66  # noqa: E402

    sh = getattr(model, "semantic_head", None)
    if sh is None or (not isinstance(sh, v66.SemanticEvidenceHeadV66)):
        return False
    return not (
        getattr(sh.forward, "__func__", None) is _mk_v67_semantic_head_forward
        and _is_canonical_sem_method(type(sh), "forward")
        and _is_canonical_sem_method(type(sh), "retrieve_dense")
        and _is_canonical_sem_method(type(sh), "_build_memory")
        and mk4._is_unoverridden_or_ours(sh, "retrieve_dense")
        and mk4._is_unoverridden_or_ours(sh, "_build_memory")
    )


def _mk_v67_prepare_text_and_image_fast(
    self,
    prefix_ids: torch.Tensor | None,
    images: torch.Tensor,
    suffix_ids: torch.Tensor,
):
    """Zero-sync `fast_train=True` multimodal prep with unforgeable fast-origin provenance (closes C2 & C3)."""
    import cuda_chord_v66_megakernel_v4 as mk4  # noqa: E402
    import models_chord_v66 as v66  # noqa: E402

    # Under torch.inference_mode(), tensors lack `_version` counters so deferred sealing cannot prove
    # immutability; build an immediately HMAC-sealed `FineEvidenceMemory` via eager prepare_text_and_image
    # so custom semantic overrides and non-Flash reads succeed seamlessly under inference_mode (closes C3 #12!).
    if torch.is_inference_mode_enabled():
        return v66.ChordV66.prepare_text_and_image(self, prefix_ids, images, suffix_ids)
    x0, meta = mk4._mk_v66_prepare_text_and_image_fast(self, prefix_ids, images, suffix_ids)
    if meta.fine_mem is not None:
        _stamp_fast_fine_mem(self, meta.fine_mem)
    return x0, meta


def _mk_v67_states_fast(self, ids: torch.Tensor, doc_id: torch.Tensor | None = None, stop: int | None = None):
    """Zero-sync `fast_train=True` pure-text state initialization delegating to checked init under inference_mode (closes C3/D3 #12)."""
    import cuda_chord_v66_megakernel_v4 as mk4  # noqa: E402
    import models_chord_v66 as v66  # noqa: E402

    if torch.is_inference_mode_enabled() or ids.is_inference():
        return v66.ChordV66.states(self, ids, doc_id=doc_id, stop=stop)
    return mk4._mk_v66_states_fast(self, ids, doc_id=doc_id, stop=stop)


def _mk_v67_states_from_prepared_fast(self, x0: torch.Tensor, meta, stop: int | None = None):
    """Checked Q30 `fast_train=True` rail initialization with explicit fast-origin registration (closes C2 & C3/D3 #12)."""
    import models_chord_v66 as v66  # noqa: E402

    if x0.ndim != 3 or x0.size(2) != self.dim:
        raise ValueError(f"Expected x0 shape [B, N, {self.dim}], got {tuple(x0.shape)}")
    # Under torch.inference_mode(), tensors lack `_version` counters so deferred sealing cannot track
    # them; delegate to `v66.ChordV66.states_from_prepared` so full-depth multimodal forward succeeds
    # seamlessly with immediately bound checked rails on CPU/eager fallback and CUDA (closes C3/D3 #12!).
    if torch.is_inference_mode_enabled() or x0.is_inference():
        return v66.ChordV66.states_from_prepared(self, x0, meta, stop=stop)
    q = v66._quantize_q30_checked(x0)
    rail = v62._STE.apply(q, x0, None)
    u0, v0_r, uq0, vq0 = rail, rail.clone(), q, q.clone()
    _register_fast_state(self, u0, v0_r, uq0, vq0, x0, meta, layer_pos=0)
    return self.advance(v66.ChordV66State(u0, v0_r, uq0, vq0, x0, meta), stop=stop)


def _mk_v67_chord_advance(
    self,
    state,
    start: int = 0,
    stop: int | None = None,
    *,
    allow_unbound_rails: bool = False,
):
    """Provenance-preserving `ChordV67.advance` bridging fast states seamlessly into eager fallback & audit."""
    import cuda_chord_v66_megakernel_v4 as mk4  # noqa: E402
    import models_chord_v66 as v66  # noqa: E402

    fast_train = bool(getattr(self, "_v66_fast_train", False))
    if not fast_train:
        return mk4._mk_v66_chord_advance(
            self, state, start=start, stop=stop, allow_unbound_rails=allow_unbound_rails
        )

    u, v, uq, vq, x0, meta = state
    eff_start = int(start)
    eff_stop = len(self.blocks) if stop is None else int(stop)
    if not (0 <= eff_start <= eff_stop <= len(self.blocks)):
        raise ValueError(
            f"Invalid block range [start={eff_start}, stop={eff_stop}] for depth={len(self.blocks)}"
        )
    blocks = list(self.blocks if eff_start == 0 and stop is None else self.blocks[eff_start:eff_stop])
    in_reg = _lookup_fast_rails(self, uq, vq, u=u, v=v, x0=x0, meta=meta)
    state_snap = getattr(state, "_exec_snapshot", None)
    if state_snap is not None:
        # Fully validate checked-state bindings, layer_pos, anchor x0, and fine_mem seal BEFORE advancing
        # so invalid/misaligned checked states are NEVER advanced or blessed into fast registry (closes C2 #11!).
        resolved_snap, _res_pos, _res_anchor = v66._resolve_rail_exec_snapshot(
            (u, v, uq, vq),
            ("u", "v", "uq", "vq"),
            state_snap,
            meta,
            model_id=id(self),
            expected_layer_pos=(eff_start if blocks else None),
            x0=x0,
            allow_unbound=allow_unbound_rails,
        )
        if meta.fine_mem is not None:
            v66._verify_fine_mem_seal(meta.fine_mem)
        in_provenance_ok = (resolved_snap is not None)
    else:
        in_provenance_ok = (in_reg is not None and in_reg[0] == eff_start)
    if not blocks:
        if state_snap is not None:
            return state
        if in_reg is not None:
            _register_fast_state(self, u, v, uq, vq, x0, meta, layer_pos=in_reg[0])
        return v66.ChordV66State(u, v, uq, vq, x0, meta)

    dev = uq.device
    amp_enabled = torch.is_autocast_enabled("cuda") if dev.type == "cuda" else False
    amp_dtype = torch.get_autocast_dtype("cuda") if amp_enabled else None
    dtype_ok = (
        dev.type == "cuda"
        and uq.dtype == torch.int64
        and vq.dtype == torch.int64
        and u.dtype in (torch.float16, torch.float32)
        and v.dtype in (torch.float16, torch.float32)
        and x0.dtype in (torch.float16, torch.float32)
        and ((not amp_enabled) or amp_dtype == torch.float16)
        and all(p.dtype in (torch.float16, torch.float32) for blk in blocks for p in blk.parameters())
    )
    need_eager_autograd = (
        torch.is_grad_enabled()
        and (
            (not self.use_lattice_reversible)
            or v66._blocks_have_forward_hooks(blocks)
            or v66._blocks_have_nonleaf_diff(blocks)
            or v66._blocks_have_tensor_grad_hooks(blocks)
        )
    )
    if (not dtype_ok) or need_eager_autograd:
        if getattr(state, "_exec_snapshot", None) is None and in_reg is not None and in_reg[0] == eff_start:
            state = seal_fast_state(self, state)
        return v66.ChordV66.advance(
            self, state, start=eff_start, stop=stop, allow_unbound_rails=allow_unbound_rails
        )

    st_out = mk4._mk_v66_chord_advance(
        self, state, start=start, stop=stop, allow_unbound_rails=allow_unbound_rails
    )
    # Only bless advanced fast state if incoming state had verified provenance at `eff_start` (closes C2!)
    if getattr(st_out, "_exec_snapshot", None) is None and in_provenance_ok:
        _register_fast_state(
            self, st_out.u, st_out.v, st_out.uq, st_out.vq, st_out.x0, st_out.meta, layer_pos=eff_stop
        )
    return st_out


def _mk_v67_chord_read_fast(
    self,
    state,
    positions=None,
    semantic_mode: str | None = None,
    return_aux: bool = False,
    page_size: int | None = None,
    open_pages: int | None = None,
    *,
    allow_unbound_rails: bool = False,
):
    """Zero-sync `fast_train=True` terminal readout with seamless checked upgrade, override compat & C6 isolation."""
    import cuda_chord_v66_megakernel_v4 as mk4  # noqa: E402
    import models_chord_v66 as v66  # noqa: E402

    smode = self.semantic_mode if semantic_mode is None else str(semantic_mode)
    if return_aux or smode == "paged":
        if (
            getattr(state, "_exec_snapshot", None) is None
            and _lookup_fast_rails(
                self, state.uq, state.vq, u=state.u, v=state.v, x0=state.x0, meta=state.meta
            ) is not None
        ):
            state = seal_fast_state(self, state)
        return v66.ChordV66.read(
            self, state, positions=positions, semantic_mode=semantic_mode,
            return_aux=return_aux, page_size=page_size, open_pages=open_pages,
            allow_unbound_rails=allow_unbound_rails,
        )

    # C6: Sanitize nonfinite rail averages BEFORE `self.norm_f` (zero GPU->CPU syncs via torch.where!)
    rail_avg = (state.u + state.v) * 0.5
    rail_bad = (
        (~torch.isfinite(state.u).all(dim=-1))
        | (~torch.isfinite(state.v).all(dim=-1))
        | (~torch.isfinite(rail_avg).all(dim=-1))
    )
    rail_avg_clean = torch.where(rail_bad.unsqueeze(-1), torch.zeros_like(rail_avg), rail_avg)
    h_full = self.norm_f(rail_avg_clean)

    eff_meta = state.meta
    if self.semantic_head is not None:
        sh = self.semantic_head
        # C3: If semantic_head has any custom override on forward/retrieve_dense/_build_memory,
        # upgrade trusted fast fine_mem to HMAC-sealed meta so custom overrides work seamlessly!
        sh_uses_ours = not _semantic_head_has_custom_override(self)
        if (
            (not sh_uses_ours)
            and eff_meta.fine_mem is not None
            and (not getattr(eff_meta.fine_mem, "_origin_sealed", False))
        ):
            eff_meta = seal_fast_meta(
                self,
                eff_meta,
                expected_bn=(state.u.size(0), state.u.size(1)),
                expected_device=state.u.device,
                require_route=bool(getattr(self, "pointer", False)),
            )
        h_fused, _ = sh(
            h_full, eff_meta, positions=positions, mode="dense", return_aux=False,
            rail_nonfin=rail_bad,
        )
    else:
        h_fused = v66._select_v66(h_full, positions)

    # C6: Isolate nonfinite `h_fused` BEFORE `self.head` and re-mark bad positions as NaN (zero syncs!)
    h_bad = (~torch.isfinite(h_fused).all(dim=-1)) | v66._select_v66(rail_bad, positions)
    h_head_in = torch.where(h_bad.unsqueeze(-1), torch.zeros_like(h_fused), h_fused)
    logits = self.head(h_head_in)
    if self.terminal_readout is not None and eff_meta.route is not None:
        logits = self.terminal_readout(logits, h_full, eff_meta, positions=positions)
    logits = torch.where(h_bad.unsqueeze(-1), torch.full_like(logits, float("nan")), logits)
    return logits


@torch.no_grad()
def _mk_v67_chord_invert_fast(
    self,
    uq: torch.Tensor,
    vq: torch.Tensor,
    meta,
    x0: torch.Tensor | None = None,
    start: int = 0,
    stop: int | None = None,
    *,
    allow_unbound_rails: bool = False,
):
    """Checked `invert()` seamlessly accepting unmodified fast-mode rails & metadata produced by `self` (closes C2)."""
    import models_chord_v66 as v66  # noqa: E402

    reg = _lookup_fast_rails(self, uq, vq, x0=x0, meta=meta)
    if reg is not None:
        layer_pos, _reg_meta, reg_x0 = reg
        sealed_meta = seal_fast_meta(
            self,
            meta,
            expected_bn=(uq.size(0), uq.size(1)),
            expected_device=uq.device,
            require_route=bool(getattr(self, "pointer", False)),
        )
        snap = v66._capture_meta_snapshot(sealed_meta)
        anchor_fp = v66._tensor_fingerprint(reg_x0)
        uq_b = uq.clone()
        vq_b = vq.clone()
        v66._bind_rail_exec_snapshot(
            uq_b, snap, role="uq", layer_pos=layer_pos, model_id=id(self), anchor_fp=anchor_fp
        )
        v66._bind_rail_exec_snapshot(
            vq_b, snap, role="vq", layer_pos=layer_pos, model_id=id(self), anchor_fp=anchor_fp
        )
        return v66.ChordV66.invert(
            self, uq_b, vq_b, sealed_meta, x0=x0, start=start, stop=stop,
            allow_unbound_rails=allow_unbound_rails,
        )
    elif allow_unbound_rails and meta.fine_mem is not None and _has_valid_fast_fine_mem_origin(
        meta.fine_mem, expected_model_id=id(self)
    ):
        sealed_meta = seal_fast_meta(
            self,
            meta,
            expected_bn=(uq.size(0), uq.size(1)),
            expected_device=uq.device,
            require_route=bool(getattr(self, "pointer", False)),
        )
        return v66.ChordV66.invert(
            self, uq, vq, sealed_meta, x0=x0, start=start, stop=stop,
            allow_unbound_rails=allow_unbound_rails,
        )
    return v66.ChordV66.invert(
        self, uq, vq, meta, x0=x0, start=start, stop=stop,
        allow_unbound_rails=allow_unbound_rails,
    )


def _mk_v67_semantic_retrieve_dense(
    self,
    q_norm: torch.Tensor,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    vis_mask: torch.Tensor,
    *,
    need_weights: bool = True,
    mem_nonfin_bm: torch.Tensor | None = None,
    return_bad_mask: bool = False,
):
    """Subclass-safe CUDA dense semantic retrieval for `SemanticEvidenceHeadV67`."""
    import cuda_chord_v66_megakernel_v4 as mk4  # noqa: E402
    import models_chord_v66 as v66  # noqa: E402

    amp_enabled = torch.is_autocast_enabled("cuda") if q_norm.is_cuda else False
    amp_dtype = torch.get_autocast_dtype("cuda") if amp_enabled else None
    if (
        (not q_norm.is_cuda)
        or need_weights
        or (not torch.is_grad_enabled())
        or (not mk4._no_global_module_hooks())
        or (not isinstance(self, v66.SemanticEvidenceHeadV66))
        or type(self).retrieve_dense is not v66.SemanticEvidenceHeadV66.retrieve_dense
        or q_norm.dtype not in (torch.float16, torch.float32)
        or k_mem.size(1) == 0
        or q_norm.size(0) == 0
        or q_norm.size(1) == 0
        or (amp_enabled and amp_dtype != torch.float16)
    ):
        return v66.SemanticEvidenceHeadV66.retrieve_dense(
            self, q_norm, k_mem, v_mem, vis_mask,
            need_weights=need_weights, mem_nonfin_bm=mem_nonfin_bm, return_bad_mask=return_bad_mask,
        )
    with v66._autocast_disabled(q_norm.device):
        b, q_len, k_r, _d_m = q_norm.shape
        q_f32 = q_norm.float()
        k_f32 = k_mem.float()
        v_f32 = v_mem.float()
        has_bad_mem = (mem_nonfin_bm is not None) and bool(mem_nonfin_bm.any().item())
        if (
            has_bad_mem
            or (not bool(torch.isfinite(q_f32).all().item()))
            or (not bool(torch.isfinite(k_f32).all().item()))
            or (not bool(torch.isfinite(v_f32).all().item()))
        ):
            return v66.SemanticEvidenceHeadV66.retrieve_dense(
                self, q_norm, k_mem, v_mem, vis_mask,
                need_weights=need_weights, mem_nonfin_bm=mem_nonfin_bm, return_bad_mask=return_bad_mask,
            )
        tau_f = self.log_tau.float().clamp(-4.0, 4.0).exp().view(1, k_r, 1, 1)
        null_l_f = self.null_logit.float().clamp(-10.0, 10.0).view(1, k_r, 1, 1)
        vis_eff = vis_mask.detach().clone().unsqueeze(1)
        out_f = mk4._MkDenseRetrievalFastCudaFn.apply(
            q_f32.permute(0, 2, 1, 3),
            k_f32.permute(0, 2, 1, 3),
            v_f32.permute(0, 2, 1, 3),
            tau_f,
            null_l_f,
            vis_eff,
            bool(amp_enabled and amp_dtype == torch.float16),
        )
        reads = out_f.permute(0, 2, 1, 3)
        empty_w = q_norm.new_empty((0,), dtype=torch.float32)
        if return_bad_mask:
            return reads, empty_w, q_norm.new_zeros((b, k_r, q_len), dtype=torch.bool)
        return reads, empty_w


# Reuse canonical unpatched references captured at `vision_chord_v67` definition time (closes B7b!).
_CANONICAL_CLOS_MONARCH_FORWARD = vis67._CANONICAL_CLOS3_CLASS_FWD
_CANONICAL_FUSED_CLOS3_FORWARD = vis67._CANONICAL_FUSED_CLOS3_CLASS_FWD
_CANONICAL_SWIGLU_FORWARD = vis67._CANONICAL_SWIGLU_CLASS_FWD


def _is_canonical_clos_class_forward(mod: nn.Module) -> bool:
    """True iff `mod` is an exact canonical Clos-3 class whose class-level `forward` was not monkeypatched."""
    t = type(mod)
    if t is vis67.FusedClos3Linear:
        return (
            t.forward is _CANONICAL_FUSED_CLOS3_FORWARD
            and v62.ClosMonarchLinear.forward is _CANONICAL_CLOS_MONARCH_FORWARD
        )
    if t is v62.ClosMonarchLinear:
        return t.forward is _CANONICAL_CLOS_MONARCH_FORWARD
    return False


def _mk_v67_clos3_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Override-safe WMMA Tensor Core dispatch for `FusedClos3Linear` under AMP FP16 / FP16 CUDA (closes B7)."""
    import cuda_chord_v65_megakernel_v3 as mk3  # noqa: E402
    import cuda_chord_v66_megakernel_v4 as mk4  # noqa: E402

    if not _is_canonical_clos_class_forward(self):
        return type(self).forward(self, x)
    if x.size(-1) != self.in_features:
        raise ValueError(f"Expected {self.in_features} input features")
    amp_enabled = bool(torch.is_autocast_enabled("cuda")) if x.is_cuda else False
    amp_dtype = torch.get_autocast_dtype("cuda") if amp_enabled else None
    amp_fp16 = amp_enabled and (amp_dtype == torch.float16)
    can_wmma = (
        x.is_cuda
        and x.is_floating_point()
        and x.ndim >= 2
        and int(self.factors) == 3
        and (not bool(getattr(self, "use_hadamard", False)))
        and self.b3 is not None
        and self.b1.device == x.device
        and self.b2.device == x.device
        and self.b3.device == x.device
        and self.in_features == self.a * self.b
        and self.in_features <= self.out_features
        and self.a <= 16
        and self.b <= 16
        and mk4._no_global_module_hooks()
        and mk3._no_hooks(self)
        and (
            (
                amp_fp16
                and x.dtype in (torch.float16, torch.float32)
                and self.b1.dtype in (torch.float16, torch.float32)
                and self.b2.dtype in (torch.float16, torch.float32)
                and self.b3.dtype in (torch.float16, torch.float32)
            )
            or (
                (not amp_enabled)
                and x.dtype == torch.float16
                and self.b1.dtype == torch.float16
                and self.b2.dtype == torch.float16
                and self.b3.dtype == torch.float16
            )
        )
    )
    if can_wmma:
        return mk3.mk_clos3_expand(self, x)
    if type(self) is vis67.FusedClos3Linear:
        return _CANONICAL_FUSED_CLOS3_FORWARD(self, x)
    return _CANONICAL_CLOS_MONARCH_FORWARD(self, x)


def _mk_v67_ffn_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Override-safe WMMA Tensor Core SwiGLU FFN dispatch supporting `ClosMonarchLinear` & `FusedClos3Linear` (closes B7)."""
    import cuda_chord_v65_megakernel_v3 as mk3  # noqa: E402
    import cuda_chord_v66_megakernel_v4 as mk4  # noqa: E402
    from torch.nn import functional as F  # noqa: E402

    if type(self) is not v62.StructuredSwiGLUV62 or type(self).forward is not _CANONICAL_SWIGLU_FORWARD:
        return type(self).forward(self, x)
    gu, dn = self.gate_up, self.down
    amp_enabled = bool(torch.is_autocast_enabled("cuda")) if x.is_cuda else False
    amp_dtype = torch.get_autocast_dtype("cuda") if amp_enabled else None
    amp_fp16 = amp_enabled and (amp_dtype == torch.float16)
    can_wmma = (
        x.is_cuda
        and x.is_floating_point()
        and x.ndim >= 2
        and mk4._no_global_module_hooks()
        and mk3._no_hooks(self)
        and _is_canonical_clos_class_forward(gu)
        and _is_canonical_clos_class_forward(dn)
        and mk4._is_unoverridden_or_ours(gu, "forward")
        and mk4._is_unoverridden_or_ours(dn, "forward")
        and mk3._no_hooks(gu)
        and mk3._no_hooks(dn)
        and int(gu.factors) == 3
        and int(dn.factors) == 3
        and (not bool(getattr(gu, "use_hadamard", False)))
        and (not bool(getattr(dn, "use_hadamard", False)))
        and gu.b3 is not None
        and dn.b3 is not None
        and x.size(-1) == gu.in_features
        and gu.in_features == gu.a * gu.b
        and dn.out_features == gu.in_features
        and gu.out_features == 2 * dn.in_features
        and gu.a == dn.a
        and gu.b == dn.b
        and gu.a <= 16
        and gu.b <= 16
        and gu.m == 2 * dn.m
        and gu.b1.device == x.device
        and gu.b2.device == x.device
        and gu.b3.device == x.device
        and dn.b1.device == x.device
        and dn.b2.device == x.device
        and dn.b3.device == x.device
        and (
            (
                amp_fp16
                and x.dtype in (torch.float16, torch.float32)
                and gu.b1.dtype in (torch.float16, torch.float32)
                and gu.b2.dtype in (torch.float16, torch.float32)
                and gu.b3.dtype in (torch.float16, torch.float32)
                and dn.b1.dtype in (torch.float16, torch.float32)
                and dn.b2.dtype in (torch.float16, torch.float32)
                and dn.b3.dtype in (torch.float16, torch.float32)
            )
            or (
                (not amp_enabled)
                and x.dtype == torch.float16
                and gu.b1.dtype == torch.float16
                and gu.b2.dtype == torch.float16
                and gu.b3.dtype == torch.float16
                and dn.b1.dtype == torch.float16
                and dn.b2.dtype == torch.float16
                and dn.b3.dtype == torch.float16
            )
        )
    )
    if can_wmma:
        return mk3.mk_ffn_swiglu(self, x)
    gate, up = gu(x).chunk(2, dim=-1)
    return dn(F.silu(gate) * up)


def _proj_dtype(mod: nn.Module, fallback: torch.dtype) -> torch.dtype:
    """Return working parameter dtype for both dense `nn.Linear` and Part V `ClosMonarchLinear` projections."""
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor):
        return w.dtype
    for p in mod.parameters():
        return p.dtype
    return fallback


def _apply_sem_proj_v67(
    mod: nn.Module,
    x: torch.Tensor,
    *,
    amp_enabled: bool,
    device: torch.device,
    input_sanitized: bool = False,
    apply_output_where: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run semantic projection with sound per-leg FP32 isolation on Clos-3 (closes #10, B1, B2) and fast AMP on nn.Linear."""
    import models_chord_v66 as v66  # noqa: E402
    import models_chord_v67 as m67  # noqa: E402

    if isinstance(mod, (v62.ClosMonarchLinear, m67._BiasedClosMonarchLinear)):
        with v66._autocast_disabled(device):
            x_f32 = x.float()
            if input_sanitized:
                if x.dtype in (torch.float16, torch.float32):
                    x_fin = torch.ones(x.shape[:-1], device=device, dtype=torch.bool)
                    x_safe = x_f32
                else:
                    x_fin = torch.isfinite(x_f32).all(dim=-1)
                    x_safe = torch.where(x_fin.unsqueeze(-1), x_f32, torch.zeros_like(x_f32))
            else:
                x_fin = (
                    torch.isfinite(x).all(dim=-1)
                    if x.dtype in (torch.float16, torch.float32)
                    else (torch.isfinite(x).all(dim=-1) & torch.isfinite(x_f32).all(dim=-1))
                )
                x_safe = torch.where(x_fin.unsqueeze(-1), x_f32, torch.zeros_like(x_f32))
            y_safe, y_fin = m67._apply_proj_fp32_checked(mod, x_safe)
            return y_safe, (x_fin & y_fin)

    work_dtype = torch.float16 if amp_enabled else _proj_dtype(mod, x.dtype)
    if input_sanitized:
        # Each projection performs its own independent cast so backward accumulates in the caller's FP32 dtype (closes B3!)
        x_in = x if x.dtype == work_dtype else x.to(work_dtype)
        widening_or_same = (x_in.dtype == x.dtype) or (x.dtype == torch.float16 and x_in.dtype == torch.float32)
        if widening_or_same:
            x_fin = torch.ones(x.shape[:-1], device=device, dtype=torch.bool)
        else:
            x_fin = torch.isfinite(x_in).all(dim=-1)
            x_in = torch.where(x_fin.unsqueeze(-1), x_in, torch.zeros_like(x_in))
    else:
        x_cast = x if x.dtype == work_dtype else x.to(work_dtype)
        widening_or_same = (x_cast.dtype == x.dtype) or (x.dtype == torch.float16 and x_cast.dtype == torch.float32)
        x_fin = (
            torch.isfinite(x).all(dim=-1)
            if widening_or_same
            else (torch.isfinite(x).all(dim=-1) & torch.isfinite(x_cast).all(dim=-1))
        )
        x_in = torch.where(x_fin.unsqueeze(-1), x_cast, torch.zeros_like(x_cast))
    y_raw = mod(x_in)
    with v66._autocast_disabled(device):
        # Widening FP16/FP32 -> FP32 preserves finiteness 1-to-1; scan narrower `y_raw` ONCE!
        y_fin = (
            x_fin & torch.isfinite(y_raw).all(dim=-1)
            if y_raw.dtype in (torch.float16, torch.float32)
            else (x_fin & torch.isfinite(y_raw).all(dim=-1) & torch.isfinite(y_raw.float()).all(dim=-1))
        )
        y_f32 = y_raw.float()
        if apply_output_where:
            y_f32 = torch.where(y_fin.unsqueeze(-1), y_f32, torch.zeros_like(y_f32))
        return y_f32, y_fin


def _build_memory_sanitized_fast_v67(
    self,
    h_full: torch.Tensor,
    meta,
    *,
    amp_enabled: bool,
    rail_nonfin: torch.Tensor | None = None,
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
]:
    """Device-side zero-sync sanitized memory builder isolating invalid & nonfinite slots (closes C6, #10, B3 & B4)."""
    import models_chord_v66 as v66  # noqa: E402

    b, n, _ = h_full.shape
    k_parts, v_parts, d_parts, e_parts, val_parts, nf_parts = [], [], [], [], [], []
    if meta.fine_mem is not None and meta.fine_mem.feats.size(1) > 0:
        fm = meta.fine_mem
        m_f = fm.feats.size(1)
        f_val_b = fm.valid.bool()
        # Share input-dtype sanitization across `wk_fine` & `wv_fine` WITHOUT sharing an FP16 pre-cast
        # so backward accumulates `df_wk + df_wv` in FP32 without FP16 overflow (closes B3!).
        f_fin_b = torch.isfinite(fm.feats).all(dim=-1)
        # Restrict `pos_yx[0]` broadcast strictly to inference (`not is_grad_enabled`) so training preserves
        # exact per-example & AMP FP16 gradients into `fine_pos_proj` (closes B4!).
        pos_bcast = (
            (not torch.is_grad_enabled())
            and fm.pos_yx is not None
            and fm.pos_yx.ndim == 3
            and b > 1
            and int(fm.pos_yx.stride(0)) == 0
        )
        if pos_bcast:
            p0 = fm.pos_yx[0]
            p0_fin = torch.isfinite(p0).all(dim=-1)
            p_fin_b = p0_fin.unsqueeze(0).expand(b, m_f)
        elif fm.pos_yx is not None:
            p_fin_b = torch.isfinite(fm.pos_yx).all(dim=-1)
        else:
            p_fin_b = torch.ones_like(f_fin_b)
        f_clean_mask = f_val_b & f_fin_b & p_fin_b
        f_clean_u = f_clean_mask.unsqueeze(-1)
        f_in = torch.where(f_clean_u, fm.feats, torch.zeros_like(fm.feats))
        kf_f32, kf_fin = _apply_sem_proj_v67(
            self.wk_fine, f_in, amp_enabled=amp_enabled, device=h_full.device,
            input_sanitized=True, apply_output_where=False,
        )
        if pos_bcast:
            p0_in = torch.where(p0_fin.unsqueeze(-1), p0, torch.zeros_like(p0))
            kp0_f32, kp0_fin = _apply_sem_proj_v67(
                self.fine_pos_proj, p0_in, amp_enabled=amp_enabled, device=h_full.device,
                input_sanitized=True, apply_output_where=False,
            )
            with v66._autocast_disabled(h_full.device):
                kf_f32 = kf_f32 + kp0_f32.unsqueeze(0)
                kf_fin = kf_fin & kp0_fin.unsqueeze(0) & torch.isfinite(kf_f32).all(dim=-1)
        elif fm.pos_yx is not None:
            p_in = torch.where(f_clean_u, fm.pos_yx, torch.zeros_like(fm.pos_yx))
            kp_f32, kp_fin = _apply_sem_proj_v67(
                self.fine_pos_proj, p_in, amp_enabled=amp_enabled, device=h_full.device,
                input_sanitized=True, apply_output_where=False,
            )
            with v66._autocast_disabled(h_full.device):
                kf_f32 = kf_f32 + kp_f32
                kf_fin = kf_fin & kp_fin & torch.isfinite(kf_f32).all(dim=-1)
        vf_f32, vf_fin = _apply_sem_proj_v67(
            self.wv_fine, f_in, amp_enabled=amp_enabled, device=h_full.device,
            input_sanitized=True, apply_output_where=False,
        )
        with v66._autocast_disabled(h_full.device):
            f_proj_fin = kf_fin & vf_fin
            f_all_ok = f_clean_mask & f_proj_fin
            f_ok_u = f_all_ok.unsqueeze(-1)
            kf_safe = torch.where(f_ok_u, kf_f32, torch.zeros_like(kf_f32))
            vf_safe = torch.where(f_ok_u, vf_f32, torch.zeros_like(vf_f32))
            kf = v66._safe_l2_normalize(kf_safe.view(b, m_f, self.k_reads, self.d_mem), eps=1e-6)
            vf = v66._safe_soft_ball(vf_safe.view(b, m_f, self.k_reads, self.d_mem))
        k_parts.append(kf)
        v_parts.append(vf)
        d_parts.append(fm.doc_id.to(torch.int64))
        e_parts.append(fm.event_id.to(torch.int64))
        val_parts.append(f_all_ok)
        nf_parts.append(f_val_b & (~f_all_ok))

    if self.include_rail_memory and n > 0:
        h_fin_b = torch.isfinite(h_full).all(dim=-1)
        if rail_nonfin is not None:
            h_fin_b = h_fin_b & (~rail_nonfin.bool())
        h_in = torch.where(h_fin_b.unsqueeze(-1), h_full, torch.zeros_like(h_full))
        kr_f32, kr_fin = _apply_sem_proj_v67(
            self.wk_rail, h_in, amp_enabled=amp_enabled, device=h_full.device,
            input_sanitized=True, apply_output_where=False,
        )
        vr_f32, vr_fin = _apply_sem_proj_v67(
            self.wv_rail, h_in, amp_enabled=amp_enabled, device=h_full.device,
            input_sanitized=True, apply_output_where=False,
        )
        with v66._autocast_disabled(h_full.device):
            r_all_ok = h_fin_b & kr_fin & vr_fin
            r_ok_u = r_all_ok.unsqueeze(-1)
            kr_safe = torch.where(r_ok_u, kr_f32, torch.zeros_like(kr_f32))
            vr_safe = torch.where(r_ok_u, vr_f32, torch.zeros_like(vr_f32))
            kr = v66._safe_l2_normalize(kr_safe.view(b, n, self.k_reads, self.d_mem), eps=1e-6)
            vr = v66._safe_soft_ball(vr_safe.view(b, n, self.k_reads, self.d_mem))
        k_parts.append(kr)
        v_parts.append(vr)
        d_parts.append(meta.doc_id.to(torch.int64))
        e_parts.append(meta.event_id.to(torch.int64))
        val_parts.append(r_all_ok)
        nf_parts.append(~r_all_ok)

    return k_parts, v_parts, d_parts, e_parts, val_parts, nf_parts


def _mk_v67_semantic_head_forward(
    self,
    h_full: torch.Tensor,
    meta,
    positions=None,
    mode: str = "dense",
    return_aux: bool = False,
    page_size: int | None = None,
    open_pages: int | None = None,
    *,
    rail_nonfin: torch.Tensor | None = None,
):
    """Subclass-safe WMMA SRAM Flash Semantic V4.1 forward for `SemanticEvidenceHeadV67`.

    Respects custom class/instance overrides on `forward`, `retrieve_dense`, and `_build_memory` (C3),
    isolates invalid/nonfinite inputs & AMP projection overflows device-side with ZERO `[B, Q, M]` mask
    and ZERO GPU->CPU syncs in `fast_train=True` (C6), and preserves full HMAC seal + exact nonfinite
    fallback in `fast_train=False` (C2).
    """
    import cuda_chord_v66_megakernel_v4 as mk4  # noqa: E402
    import cuda_chord_v66_semantic_v41 as sem41  # noqa: E402
    import models_chord_v66 as v66  # noqa: E402
    from torch.nn import functional as F  # noqa: E402

    amp_enabled = torch.is_autocast_enabled("cuda") if h_full.is_cuda else False
    amp_dtype = torch.get_autocast_dtype("cuda") if amp_enabled else None
    fast_train = bool(getattr(self, "_v66_fast_train", False))
    use_flash_v41 = (
        h_full.is_cuda
        and mode == "dense"
        and (not return_aux)
        and self.d_mem in (32, 64)
        and h_full.dtype in (torch.float16, torch.float32)
        and mk4._no_global_module_hooks()
        and isinstance(self, v66.SemanticEvidenceHeadV66)
        and _is_canonical_sem_method(type(self), "forward")
        and _is_canonical_sem_method(type(self), "retrieve_dense")
        and _is_canonical_sem_method(type(self), "_build_memory")
        and mk4._is_unoverridden_or_ours(self, "retrieve_dense")
        and mk4._is_unoverridden_or_ours(self, "_build_memory")
        and ((not amp_enabled) or amp_dtype == torch.float16)
        and (fast_train or (amp_enabled and torch.is_grad_enabled()))
    )
    if not use_flash_v41:
        if meta.fine_mem is not None and not getattr(meta.fine_mem, "_origin_sealed", False):
            fm_sealed = _seal_fast_fine_mem_if_trusted(meta.fine_mem, expected_head_id=id(self))
            if fm_sealed is not meta.fine_mem:
                meta = dataclasses.replace(meta, fine_mem=fm_sealed)
        return _call_canonical_sem_forward(
            self, h_full, meta, positions=positions, mode=mode, return_aux=return_aux,
            page_size=page_size, open_pages=open_pages, rail_nonfin=rail_nonfin,
        )

    b, n, _ = h_full.shape
    h_sel = v66._select_v66(h_full, positions)
    squeezed = h_sel.ndim == 2
    h_sel_q = h_sel.unsqueeze(1) if squeezed else h_sel
    q_len = int(h_sel_q.size(1))
    if b == 0 or n == 0 or q_len == 0:
        return h_sel, None

    q_doc = v66._select_v66(meta.doc_id.to(torch.int64), positions)
    q_ev = v66._select_v66(meta.event_id.to(torch.int64), positions)
    if q_doc.ndim == 1:
        q_doc = q_doc.unsqueeze(1)
        q_ev = q_ev.unsqueeze(1)

    if fast_train:
        k_parts, v_parts, d_parts, e_parts, val_parts, nf_parts = _build_memory_sanitized_fast_v67(
            self, h_full, meta, amp_enabled=amp_enabled, rail_nonfin=rail_nonfin
        )

        # Sanitize queries BEFORE projection and honor `rail_nonfin` on selected query positions (closes #10!)
        q_in_fin = torch.isfinite(h_sel_q).all(dim=-1)
        if rail_nonfin is not None:
            rnf_sel = v66._select_v66(rail_nonfin.bool(), positions)
            if rnf_sel.ndim == 1:
                rnf_sel = rnf_sel.unsqueeze(1)
            q_in_fin = q_in_fin & (~rnf_sel)
        q_in = torch.where(q_in_fin.unsqueeze(-1), h_sel_q, torch.zeros_like(h_sel_q))
        q_safe, q_proj_fin = _apply_sem_proj_v67(self.wq, q_in, amp_enabled=amp_enabled, device=h_full.device)
        with v66._autocast_disabled(h_full.device):
            q_norm = v66._safe_l2_normalize(q_safe.view(b, q_len, self.k_reads, self.d_mem), eps=1e-6)
            q_bad = ~(q_in_fin & q_proj_fin)
            if k_parts:
                # Single-pass permute+concat straight into contiguous `[B, K, M_tot, D]` (halves HBM traffic!)
                k_bkmd = (
                    k_parts[0].permute(0, 2, 1, 3).contiguous()
                    if len(k_parts) == 1
                    else torch.cat([t.permute(0, 2, 1, 3) for t in k_parts], dim=2).contiguous()
                )
                v_bkmd = (
                    v_parts[0].permute(0, 2, 1, 3).contiguous()
                    if len(v_parts) == 1
                    else torch.cat([t.permute(0, 2, 1, 3) for t in v_parts], dim=2).contiguous()
                )
                m_doc = d_parts[0] if len(d_parts) == 1 else torch.cat(d_parts, dim=1)
                m_ev = e_parts[0] if len(e_parts) == 1 else torch.cat(e_parts, dim=1)
                m_val = val_parts[0] if len(val_parts) == 1 else torch.cat(val_parts, dim=1)
                m_nf = nf_parts[0] if len(nf_parts) == 1 else torch.cat(nf_parts, dim=1)
                q_bad = q_bad | _compute_vis_nonfin(q_doc, q_ev, m_doc, m_ev, m_nf)
                tau_k = self.log_tau.float().clamp(-4.0, 4.0).exp()
                null_k = self.null_logit.float().clamp(-10.0, 10.0)
                reads_bkqd = sem41.mk_semantic_flash_v41(
                    q_norm.permute(0, 2, 1, 3).contiguous(),
                    k_bkmd,
                    v_bkmd,
                    tau_k, null_k, q_doc, q_ev, m_doc, m_ev, m_val,
                )
                reads = reads_bkqd.permute(0, 2, 1, 3).reshape(b, q_len, -1)
            else:
                reads = h_full.new_zeros((b, q_len, self.k_reads * self.d_mem), dtype=torch.float32)

        q_clean_u = (~q_bad).unsqueeze(-1)
        h_clean = torch.where(q_clean_u, h_sel_q, torch.zeros_like(h_sel_q))
        r_clean = torch.where(q_clean_u, reads, torch.zeros_like(reads))
        fus_in = torch.cat((h_clean.float(), r_clean.float()), dim=-1)
        h_mid_f32, f1_fin = _apply_sem_proj_v67(self.fusion_in, fus_in, amp_enabled=amp_enabled, device=h_full.device)
        with v66._autocast_disabled(h_full.device):
            h_act_f32 = F.silu(h_mid_f32)
            act_fin = f1_fin & torch.isfinite(h_act_f32).all(dim=-1)
            h_act_safe = torch.where(act_fin.unsqueeze(-1), h_act_f32, torch.zeros_like(h_act_f32))
        delta_h_f32, f2_fin = _apply_sem_proj_v67(self.fusion_out, h_act_safe, amp_enabled=amp_enabled, device=h_full.device)
        with v66._autocast_disabled(h_full.device):
            out_f32 = h_clean.float() + delta_h_f32
            out_clean = out_f32.to(h_full.dtype)
            q_out_ok = (~q_bad) & act_fin & f2_fin & torch.isfinite(out_f32).all(dim=-1) & torch.isfinite(out_clean).all(dim=-1)
            out = torch.where(q_out_ok.unsqueeze(-1), out_clean, torch.full_like(out_clean, float("nan")))
        if squeezed:
            out = out.squeeze(1)
        return out, None

    # Strict audit-preserving path (`fast_train=False`): keeps HMAC seal + exact nonfinite fallback
    if meta.fine_mem is not None:
        v66._verify_fine_mem_seal(meta.fine_mem)
    with v66._autocast_disabled(h_full.device):
        k_mem, v_mem, m_doc, m_ev, m_valid, _n_fine, mem_nonfin = self._build_memory(
            h_full, meta, rail_nonfin=rail_nonfin, return_nonfin=True
        )
        if bool(mem_nonfin.any().item()) or (rail_nonfin is not None and bool(rail_nonfin.any().item())):
            return _call_canonical_sem_forward(
                self, h_full, meta, positions=positions, mode=mode, return_aux=return_aux,
                page_size=page_size, open_pages=open_pages, rail_nonfin=rail_nonfin,
            )
        q_proj_f32, q_proj_fin = _apply_sem_proj_v67(self.wq, h_sel_q, amp_enabled=False, device=h_full.device)
        if (
            (not bool(torch.isfinite(h_sel_q).all().item()))
            or (not bool(q_proj_fin.all().item()))
            or (not bool(torch.isfinite(k_mem).all().item()))
            or (not bool(torch.isfinite(v_mem).all().item()))
        ):
            return _call_canonical_sem_forward(
                self, h_full, meta, positions=positions, mode=mode, return_aux=return_aux,
                page_size=page_size, open_pages=open_pages, rail_nonfin=rail_nonfin,
            )
        q_norm = v66._safe_l2_normalize(q_proj_f32.view(b, q_len, self.k_reads, self.d_mem), eps=1e-6)
        if k_mem.size(1) > 0:
            tau_k = self.log_tau.float().clamp(-4.0, 4.0).exp()
            null_k = self.null_logit.float().clamp(-10.0, 10.0)
            reads_bkqd = sem41.mk_semantic_flash_v41(
                q_norm.permute(0, 2, 1, 3).contiguous(),
                k_mem.float().permute(0, 2, 1, 3).contiguous(),
                v_mem.float().permute(0, 2, 1, 3).contiguous(),
                tau_k, null_k, q_doc, q_ev, m_doc, m_ev, m_valid,
            )
            reads_clean = reads_bkqd.permute(0, 2, 1, 3).reshape(b, q_len, -1)
        else:
            reads_clean = h_full.new_zeros((b, q_len, self.k_reads * self.d_mem), dtype=torch.float32)
        fus_in = torch.cat((h_sel_q.float(), reads_clean), dim=-1)
        h_mid_f32, f1_fin = _apply_sem_proj_v67(self.fusion_in, fus_in, amp_enabled=False, device=h_full.device)
        h_act_f32 = F.silu(h_mid_f32)
        act_fin = f1_fin & torch.isfinite(h_act_f32).all(dim=-1)
        delta_h, f2_fin = _apply_sem_proj_v67(
            self.fusion_out,
            torch.where(act_fin.unsqueeze(-1), h_act_f32, torch.zeros_like(h_act_f32)),
            amp_enabled=False,
            device=h_full.device,
        )
        if not bool((act_fin & f2_fin).all().item()):
            return _call_canonical_sem_forward(
                self, h_full, meta, positions=positions, mode=mode, return_aux=return_aux,
                page_size=page_size, open_pages=open_pages, rail_nonfin=rail_nonfin,
            )
        out = (h_sel_q.float() + delta_h).to(h_full.dtype)
    if squeezed:
        out = out.squeeze(1)
    return out, None


def _revert_v66_owned_patch(mod: nn.Module, attr: str) -> bool:
    """Cleanly revert a single V4/V67-owned instance patch on `mod` when overridden (closes B7a!)."""
    owned = mod.__dict__.get("_triton_v65_owned")
    inst = mod.__dict__.get("_v66_installed_patches")
    if owned and inst and attr in inst and mod.__dict__.get(attr) == inst[attr]:
        import triton_chord_v65 as tc65  # noqa: E402
        prev = owned.pop(attr, tc65._MISSING_ATTR)
        inst.pop(attr, None)
        if prev is tc65._MISSING_ATTR:
            mod.__dict__.pop(attr, None)
        else:
            mod.__dict__[attr] = prev
        if not owned:
            mod.__dict__.pop("_triton_v65_owned", None)
        if not inst:
            mod.__dict__.pop("_v66_installed_patches", None)
        return True
    return False


def enable_chord_v67_megakernel(
    model: nn.Module,
    optimizer: opt67.ChordATGOptim | None = None,
    *,
    fast_train: bool = True,
) -> dict[str, Any]:
    """Transactionally & idempotently attach the Chord v6.7 Fused CUDA Megakernel to `ChordV67` & `ChordATGOptim`.

    Transactional guarantees (closes C3):
      - Precompiles CUDA ATG kernels BEFORE mutating `model` or `optimizer` (failure leaves zero partial patches).
      - Cleans prior owned V4/V67 model patches BEFORE re-applying so switching `fast_train=True -> False`
        never leaves stale fast hooks active.
      - Preserves external class/instance overrides on `forward`, `retrieve_dense`, `_build_memory`, etc.
      - Rolls back all owned mutations automatically if any step raises an exception.
    """
    counts: dict[str, Any] = {
        "backbone_v41": {},
        "vision_cuda_scans": 0,
        "fused_clos3_layers": 0,
        "atg_optim_fused": False,
        "fast_train": bool(fast_train),
    }

    has_cuda = bool(torch.cuda.is_available())
    attach_opt = bool(optimizer is not None and isinstance(optimizer, opt67.ChordATGOptim) and has_cuda)
    has_biexp = any(isinstance(mod, vis67.NormalizedBiExpScan2D) for mod in model.modules())

    # 0. Pre-compile ALL required CUDA extensions BEFORE mutating model or optimizer (closes C3 atomicity!)
    if attach_opt:
        _get_v67_atg_ext()
    if has_cuda and has_biexp:
        vis67._get_biexp_cuda_ext(strict=True)

    try:
        # 1. Clean any prior owned V4/V67 patches on `model` so Fast -> Strict never leaves stale hooks!
        if has_cuda:
            import cuda_chord_v66_megakernel_v4 as mk4  # noqa: E402
            import models_chord_v66 as v66  # noqa: E402

            mk4.disable_chord_v66_megakernel(model, optimizer=None)
            v4_counts = mk4.enable_chord_v66_megakernel(model, optimizer=None, fast_train=False)
            # Re-install override-safe & provenance-preserving V67 hooks on ALL SemanticEvidenceHead & ChordV66/V67
            for mod in model.modules():
                if isinstance(mod, v66.SemanticEvidenceHeadV66):
                    # First remove any mk4-installed `forward` on exact SemanticEvidenceHeadV66 if overrides exist
                    mod.__dict__["_v66_fast_train"] = bool(fast_train)
                    can_rd = (
                        _is_canonical_sem_method(type(mod), "retrieve_dense")
                        and mk4._is_unoverridden_or_ours(mod, "retrieve_dense")
                    )
                    can_bm = (
                        _is_canonical_sem_method(type(mod), "_build_memory")
                        and mk4._is_unoverridden_or_ours(mod, "_build_memory")
                    )
                    can_fwd = (
                        _is_canonical_sem_method(type(mod), "forward")
                        and mk4._is_unoverridden_or_ours(mod, "forward")
                    )
                    if type(mod) is v66.SemanticEvidenceHeadV66:
                        # If mk4 installed forward despite external retrieve_dense/_build_memory override, revert it!
                        if not (can_rd and can_bm):
                            if _revert_v66_owned_patch(mod, "forward"):
                                v4_counts["semantic_flash_v41"] = max(0, v4_counts["semantic_flash_v41"] - 1)
                        elif can_fwd:
                            mk4._install_v66_patch(mod, "forward", types.MethodType(_mk_v67_semantic_head_forward, mod))
                    else:
                        if can_rd:
                            mk4._install_v66_patch(mod, "retrieve_dense", types.MethodType(_mk_v67_semantic_retrieve_dense, mod))
                            v4_counts["semantic_dense_v4"] += 1
                        if can_fwd and can_rd and can_bm:
                            mk4._install_v66_patch(mod, "forward", types.MethodType(_mk_v67_semantic_head_forward, mod))
                            v4_counts["semantic_flash_v41"] += 1
                elif isinstance(mod, v66.ChordV66):
                    mod.__dict__["_v66_fast_train"] = bool(fast_train)
                    if type(mod).advance is v66.ChordV66.advance and mk4._is_unoverridden_or_ours(mod, "advance"):
                        already_counted = (type(mod) is v66.ChordV66)
                        mk4._install_v66_patch(mod, "advance", types.MethodType(_mk_v67_chord_advance, mod))
                        if not already_counted:
                            v4_counts["chord_stack_v4"] += 1
                    if fast_train:
                        for attr_name, fn in (
                            ("prepare_text_and_image", _mk_v67_prepare_text_and_image_fast),
                            ("states", _mk_v67_states_fast),
                            ("states_from_prepared", _mk_v67_states_from_prepared_fast),
                            ("read", _mk_v67_chord_read_fast),
                            ("invert", _mk_v67_chord_invert_fast),
                        ):
                            if (
                                getattr(type(mod), attr_name, None) is getattr(v66.ChordV66, attr_name, None)
                                and mk4._is_unoverridden_or_ours(mod, attr_name)
                            ):
                                mk4._install_v66_patch(mod, attr_name, types.MethodType(fn, mod))
                                v4_counts["fast_train_hooks"] += 1
            # Wire override-safe WMMA Tensor-Core `mk3` fusion onto ALL canonical `ClosMonarchLinear`/`FusedClos3Linear`
            # layers AND `StructuredSwiGLUV62` FFNs; revert any preliminary V4 patch if externally overridden (closes B7a/B7b!).
            for mod in model.modules():
                if type(mod) is v62.StructuredSwiGLUV62:
                    can_ffn_v67 = (
                        type(mod).forward is _CANONICAL_SWIGLU_FORWARD
                        and mk4._is_unoverridden_or_ours(mod, "forward")
                        and _is_canonical_clos_class_forward(mod.gate_up)
                        and _is_canonical_clos_class_forward(mod.down)
                        and mk4._is_unoverridden_or_ours(mod.gate_up, "forward")
                        and mk4._is_unoverridden_or_ours(mod.down, "forward")
                    )
                    if can_ffn_v67:
                        had_v4_ffn = "forward" in (mod.__dict__.get("_v66_installed_patches") or {})
                        mk4._install_v66_patch(mod, "forward", types.MethodType(_mk_v67_ffn_forward, mod))
                        if not had_v4_ffn:
                            v4_counts["ffn_swiglu"] += 1
                    else:
                        if _revert_v66_owned_patch(mod, "forward"):
                            v4_counts["ffn_swiglu"] = max(0, v4_counts["ffn_swiglu"] - 1)
                elif type(mod) in (vis67.FusedClos3Linear, v62.ClosMonarchLinear):
                    can_c3_v67 = (
                        _is_canonical_clos_class_forward(mod)
                        and mk4._is_unoverridden_or_ours(mod, "forward")
                        and int(mod.factors) == 3
                        and (not bool(getattr(mod, "use_hadamard", False)))
                        and mod.b3 is not None
                        and mod.in_features == mod.a * mod.b
                        and mod.in_features <= mod.out_features
                        and mod.a <= 16
                        and mod.b <= 16
                    )
                    if can_c3_v67:
                        had_v4_c3 = "forward" in (mod.__dict__.get("_v66_installed_patches") or {})
                        mk4._install_v66_patch(mod, "forward", types.MethodType(_mk_v67_clos3_forward, mod))
                        if not had_v4_c3:
                            v4_counts["clos3_expand"] += 1
                    else:
                        if _revert_v66_owned_patch(mod, "forward"):
                            v4_counts["clos3_expand"] = max(0, v4_counts["clos3_expand"] - 1)
            mk4._bump_v66_replay_gen(model)
            counts["backbone_v41"] = v4_counts

        # 2. Enable fused CUDA scan & 1-pass SMEM Clos-3 layers inside ChordV67/ChordVisionV67 (preserving original flags)
        for mod in model.modules():
            if isinstance(mod, vis67.NormalizedBiExpScan2D):
                if "_v67_prev_use_cuda_ext" not in mod.__dict__:
                    mod.__dict__["_v67_prev_use_cuda_ext"] = bool(mod.use_cuda_ext)
                mod.use_cuda_ext = True
                counts["vision_cuda_scans"] += 1
            elif isinstance(mod, vis67.FusedClos3Linear):
                if "_v67_prev_use_cuda_ext" not in mod.__dict__:
                    mod.__dict__["_v67_prev_use_cuda_ext"] = bool(mod.use_cuda_ext)
                mod.use_cuda_ext = True
                counts["fused_clos3_layers"] += 1

        # 3. Attach fused ChordATGOptim O6 CUDA kernels (preserving any prior hooks across re-enables)
        if attach_opt and optimizer is not None:
            for key, prev_key, fn in (
                ("_clos3_backend_fn", "_v67_prev_clos3_backend", _mk_v67_clos3_backend),
                ("_rowwise_backend_fn", "_v67_prev_rowwise_backend", _mk_v67_rowwise_backend),
                ("_softsign_backend_fn", "_v67_prev_softsign_backend", _mk_v67_softsign_backend),
                ("_frob_active_backend_fn", "_v67_prev_frob_active_backend", _mk_v67_frob_active_backend),
                ("_commit_step_backend_fn", "_v67_prev_commit_step_backend", _mk_v67_commit_step_backend),
            ):
                if prev_key not in optimizer.__dict__:
                    optimizer.__dict__[prev_key] = getattr(optimizer, key)
                setattr(optimizer, key, fn)
            if "_v67_prev_fast_train" not in optimizer.__dict__:
                optimizer.__dict__["_v67_prev_fast_train"] = bool(optimizer._fast_train)
            optimizer._fast_train = bool(fast_train)
            counts["atg_optim_fused"] = True
    except Exception:
        disable_chord_v67_megakernel(model, optimizer)
        raise

    return counts


def disable_chord_v67_megakernel(
    model: nn.Module,
    optimizer: opt67.ChordATGOptim | None = None,
) -> int:
    """Cleanly and idempotently detach v6.7 Megakernel & ATG CUDA optimizer hooks (closes C3)."""
    restored = 0
    try:
        import cuda_chord_v66_megakernel_v4 as mk4  # noqa: E402
        restored += mk4.disable_chord_v66_megakernel(model, optimizer=None)
    except Exception:
        pass
    for mod in model.modules():
        if isinstance(mod, (vis67.NormalizedBiExpScan2D, vis67.FusedClos3Linear)) and "_v67_prev_use_cuda_ext" in mod.__dict__:
            mod.use_cuda_ext = bool(mod.__dict__.pop("_v67_prev_use_cuda_ext"))
            restored += 1
    if optimizer is not None and isinstance(optimizer, opt67.ChordATGOptim):
        for key, prev_key, ours in (
            ("_clos3_backend_fn", "_v67_prev_clos3_backend", _mk_v67_clos3_backend),
            ("_rowwise_backend_fn", "_v67_prev_rowwise_backend", _mk_v67_rowwise_backend),
            ("_softsign_backend_fn", "_v67_prev_softsign_backend", _mk_v67_softsign_backend),
            ("_frob_active_backend_fn", "_v67_prev_frob_active_backend", _mk_v67_frob_active_backend),
            ("_commit_step_backend_fn", "_v67_prev_commit_step_backend", _mk_v67_commit_step_backend),
        ):
            if prev_key in optimizer.__dict__:
                prev_fn = optimizer.__dict__.pop(prev_key)
                if getattr(optimizer, key) is ours:
                    setattr(optimizer, key, prev_fn)
                    restored += 1
            elif getattr(optimizer, key) is ours:
                setattr(optimizer, key, None)
                restored += 1
        if "_v67_prev_fast_train" in optimizer.__dict__:
            optimizer._fast_train = bool(optimizer.__dict__.pop("_v67_prev_fast_train"))
            restored += 1
    return restored


def _self_test_cpu_c2_c3_c6() -> dict[str, Any]:
    """CPU-runnable regression suite verifying Astra C2, C3, and C6 without needing a GPU."""
    import models_chord_v66 as v66  # noqa: E402
    import models_chord_v67 as m67  # noqa: E402

    torch.manual_seed(2026)
    model = m67.ChordV67(
        vocab=20, dim=64, depth=2, n_heads=4, max_len=128,
        enable_vision=True, patch_size=4, max_grid=16, vis_dim=32, vis_depth=1, vis_heads=4,
        n_summary_tokens=4, enable_semantic_head=True, semantic_k_reads=2, semantic_d_mem=32,
        use_cuda_scan=False,
    )
    opt = opt67.ChordATGOptim(model.optimizer_param_groups(1e-3, 0.01), lr=1e-3, mode="O6")
    opt._fast_train = True
    orig_fc3_flags = {id(m): bool(m.use_cuda_ext) for m in model.modules() if isinstance(m, vis67.FusedClos3Linear)}
    assert orig_fc3_flags and any(not v for v in orig_fc3_flags.values()) and any(v for v in orig_fc3_flags.values())

    # C3: Transactional compile rollback (mock CUDA available + failing ATG or BiExp scan compile)
    orig_cuda_avail = torch.cuda.is_available
    orig_get_ext = globals()["_get_v67_atg_ext"]
    orig_get_scan = vis67._get_biexp_cuda_ext
    try:
        torch.cuda.is_available = lambda: True

        def _boom_atg():
            raise RuntimeError("simulated nvcc failure")

        def _boom_scan(*, strict: bool = False):
            raise RuntimeError("simulated biexp scan compile failure")

        globals()["_get_v67_atg_ext"] = _boom_atg
        vis67._get_biexp_cuda_ext = lambda *, strict=False: None
        try:
            enable_chord_v67_megakernel(model, opt, fast_train=True)
            raise AssertionError("Expected ATG compile failure to propagate")
        except RuntimeError as exc:
            assert "simulated nvcc failure" in str(exc)
        assert "_v66_installed_patches" not in model.__dict__
        assert opt._clos3_backend_fn is None and opt._commit_step_backend_fn is None and opt._fast_train is True

        # C3 R3: Scan compilation failure MUST leave zero leaked patches or use_cuda_ext mutations!
        globals()["_get_v67_atg_ext"] = lambda: None
        vis67._get_biexp_cuda_ext = _boom_scan
        try:
            enable_chord_v67_megakernel(model, opt, fast_train=True)
            raise AssertionError("Expected scan compile failure to propagate")
        except RuntimeError as exc:
            assert "simulated biexp scan compile failure" in str(exc)
        assert "read" not in model.__dict__ and "_v66_installed_patches" not in model.__dict__
        assert all(not m.use_cuda_ext for m in model.modules() if isinstance(m, vis67.NormalizedBiExpScan2D))
        assert {id(m): bool(m.use_cuda_ext) for m in model.modules() if isinstance(m, vis67.FusedClos3Linear)} == orig_fc3_flags
        assert opt._clos3_backend_fn is None and opt._fast_train is True

        # C3: Fast -> Strict mode switch removes ALL fast hooks, and repeated disable() preserves original _fast_train & FusedClos3Linear flags
        vis67._get_biexp_cuda_ext = lambda *, strict=False: None
        c1 = enable_chord_v67_megakernel(model, opt, fast_train=True)
        assert c1["backbone_v41"]["fast_train_hooks"] == 5, c1
        assert c1["fused_clos3_layers"] == len(orig_fc3_flags) and all(m.use_cuda_ext for m in model.modules() if isinstance(m, vis67.FusedClos3Linear))
        assert c1["backbone_v41"]["clos3_expand"] >= len(orig_fc3_flags) - 1, c1  # all expanding/square FusedClos3Linear wired to mk3 WMMA!
        assert getattr(model.vision_stem.blocks[0].ffn.__dict__.get("forward"), "__func__", None) is _mk_v67_ffn_forward
        assert getattr(model.blocks[0].mixer.wqkv.__dict__.get("forward"), "__func__", None) is _mk_v67_clos3_forward
        assert "read" in model.__dict__ and "invert" in model.__dict__
        assert opt._commit_step_backend_fn is _mk_v67_commit_step_backend
        c2 = enable_chord_v67_megakernel(model, opt, fast_train=False)
        assert c2["backbone_v41"]["fast_train_hooks"] == 0, c2
        assert "read" not in model.__dict__ and "states" not in model.__dict__ and "invert" not in model.__dict__
        assert opt._fast_train is False
        r1 = disable_chord_v67_megakernel(model, opt)
        assert r1 > 0 and opt._fast_train is True and opt._commit_step_backend_fn is None
        assert "forward" not in model.vision_stem.blocks[0].ffn.__dict__
        assert "forward" not in model.blocks[0].mixer.wqkv.__dict__
        assert {id(m): bool(m.use_cuda_ext) for m in model.modules() if isinstance(m, vis67.FusedClos3Linear)} == orig_fc3_flags
        r2 = disable_chord_v67_megakernel(model, opt)
        assert r2 == 0 and opt._fast_train is True  # idempotent!

        # C3 R3: Custom instance overrides on forward, retrieve_dense, AND _build_memory survive enable/disable
        # AND work seamlessly on fast multimodal reads!
        imgs = torch.randn(2, 3, 16, 16)
        pre = torch.randint(1, 20, (2, 2))
        suf = torch.randint(1, 20, (2, 4))
        for ov_attr in ("forward", "retrieve_dense", "_build_memory"):
            called = [False]
            orig_fn = getattr(model.semantic_head, ov_attr)

            def _make_ov(fn, flag):
                def _ov(*a, **kw):
                    flag[0] = True
                    return fn(*a, **kw)
                return _ov

            ov_fn = _make_ov(orig_fn, called)
            setattr(model.semantic_head, ov_attr, ov_fn)
            c_ov = enable_chord_v67_megakernel(model, None, fast_train=True)
            assert c_ov["backbone_v41"]["semantic_flash_v41"] == 0, f"Bypassed custom {ov_attr}: {c_ov}"
            x0_ov, meta_ov = model.prepare_text_and_image(pre, imgs, suf)
            st_ov = model.states_from_prepared(x0_ov, meta_ov, stop=0)
            lg_ov = model.read(st_ov)
            assert called[0] and torch.isfinite(lg_ov).all(), f"C3 R3 custom {ov_attr} failed under fast read!"
            # #12 (C3+D3 R5): Custom overrides MUST succeed BOTH stop=0 AND full-depth forward_multimodal under torch.inference_mode()!
            called[0] = False
            with torch.inference_mode():
                x0_ovi, meta_ovi = model.prepare_text_and_image(pre, imgs, suf)
                st_ovi = model.states_from_prepared(x0_ovi, meta_ovi, stop=0)
                lg_ovi = model.read(st_ovi)
            assert called[0] and torch.isfinite(lg_ovi).all(), f"C3 R4 custom {ov_attr} failed under inference_mode stop=0!"
            called[0] = False
            with torch.inference_mode():
                lg_mm_inf = model.forward_multimodal(None, imgs, suf, positions=-1)
            assert called[0] and torch.isfinite(lg_mm_inf).all(), f"C3+D3 #12 full-depth inference_mode failed for custom {ov_attr}!"
            disable_chord_v67_megakernel(model, None)
            assert getattr(model.semantic_head, ov_attr) is ov_fn
            del model.semantic_head.__dict__[ov_attr]
        # Also verify unoverridden full-depth multimodal AND text forward under torch.inference_mode()!
        enable_chord_v67_megakernel(model, None, fast_train=True)
        with torch.inference_mode():
            lg_mm_un = model.forward_multimodal(None, imgs, suf, positions=-1)
            lg_txt_un = model(suf)
        assert torch.isfinite(lg_mm_un).all() and torch.isfinite(lg_txt_un).all(), "C3+D3 #12 unoverridden inference_mode failed!"
        disable_chord_v67_megakernel(model, None)

        # C2: Fast-mode multimodal state -> checked read(return_aux=True), paged read, invert, invert(allow_unbound_rails=True),
        #     explicit seal_fast_state after disable(), checked Q30 nonfinite rejection, forged-meta rejection,
        #     AND Round 3 provenance checks (in-place x0.add_(1), lexical_id mutation, and inference_mode rejection)!
        enable_chord_v67_megakernel(model, None, fast_train=True)
        x0, meta = model.prepare_text_and_image(pre, imgs, suf)
        # Checked Q30 rejects NaN x0 even in fast_train=True
        x0_nan = x0.clone()
        x0_nan[0, 0, 0] = float("nan")
        try:
            model.states_from_prepared(x0_nan, meta, stop=0)
            raise AssertionError("Expected fast states_from_prepared to reject NaN x0")
        except FloatingPointError:
            pass
        # stop=0 fast state interop (reproduces exact Astra C2 setup)
        st0 = model.states_from_prepared(x0, meta, stop=0)
        lg0, aux0 = model.read(st0, return_aux=True)
        assert lg0.shape == (2, x0.size(1), 20) and aux0 is not None
        u0_inv, v0_inv = model.invert(st0.uq, st0.vq, st0.meta, x0=x0, start=0, stop=0)
        assert torch.equal(u0_inv, st0.uq) and torch.equal(v0_inv, st0.vq)
        u0_inv2, v0_inv2 = model.invert(st0.uq, st0.vq, st0.meta, x0=x0, start=0, stop=0, allow_unbound_rails=True)
        assert torch.equal(u0_inv2, st0.uq) and torch.equal(v0_inv2, st0.vq)
        # Explicit transition to sealed audit state works even after disable_chord_v67_megakernel
        sealed0 = seal_fast_state(model, st0)
        # Full-depth fast state (falls back cleanly to eager advance on CPU)
        st_full = model.states_from_prepared(x0, meta)
        u_rec, v_rec = model.invert(st_full.uq, st_full.vq, st_full.meta, x0=x0)
        q_orig = v66._quantize_q30_checked(x0)
        assert torch.equal(u_rec, q_orig) and torch.equal(v_rec, q_orig)

        # C2 R3 #1: In-place mutation of anchor `x0.add_(1)` MUST invalidate seal_fast_state!
        x0_mut, meta_mut = model.prepare_text_and_image(pre, imgs, suf)
        st_mut_x0 = model.states_from_prepared(x0_mut, meta_mut, stop=0)
        with torch.no_grad():
            st_mut_x0.x0.add_(1.0)
        try:
            seal_fast_state(model, st_mut_x0)
            raise AssertionError("C2 R3 failed: mutated anchor x0.add_(1) should not seal!")
        except ValueError:
            pass

        # C2 R3 #2: In-place mutation of `meta.lexical_id` MUST invalidate checked read / sealing!
        x0_m2, meta_m2 = model.prepare_text_and_image(pre, imgs, suf)
        st_mut_lex = model.states_from_prepared(x0_m2, meta_m2, stop=0)
        st_mut_lex.meta.lexical_id[0, 0] = (int(st_mut_lex.meta.lexical_id[0, 0].item()) + 1) % 20
        try:
            model.read(st_mut_lex, return_aux=True)
            raise AssertionError("C2 R3 failed: mutated meta.lexical_id should fail checked read!")
        except ValueError:
            pass

        # C2 R3 #3: Externally constructed / unbound inference-mode state MUST NOT seal (while checked inference_mode states succeed)!
        with torch.inference_mode():
            x0_inf, meta_inf = model.prepare_text_and_image(pre, imgs, suf)
            st_inf_chk = model.states_from_prepared(x0_inf, meta_inf, stop=0)
            st_inf_unb = v66.ChordV66State(
                st_inf_chk.u, st_inf_chk.v, st_inf_chk.uq, st_inf_chk.vq, x0_inf, meta_inf
            )
            _register_fast_state(model, st_inf_chk.u, st_inf_chk.v, st_inf_chk.uq, st_inf_chk.vq, x0_inf, meta_inf, layer_pos=0)
        try:
            seal_fast_state(model, st_inf_unb)
            raise AssertionError("C2 R3 failed: unverifiable unbound inference-mode state should not seal!")
        except ValueError:
            pass

        # #11 (C2 R4): Checked state with wrong start layer (start=1 on layer-0 state) or mutated x0
        # MUST raise ValueError in fast advance() and NEVER be blessed into fast registry!
        st_chk0 = seal_fast_state(model, st0)
        try:
            model.advance(st_chk0, start=1, stop=2)
            raise AssertionError("C2 R4 failed: checked layer-0 state accepted at start=1!")
        except ValueError:
            pass
        st_chk_badx0 = v66.ChordV66State(
            st_chk0.u, st_chk0.v, st_chk0.uq, st_chk0.vq, st_chk0.x0 + 1.0, st_chk0.meta, _exec_snapshot=st_chk0._exec_snapshot
        )
        try:
            model.advance(st_chk_badx0, start=0, stop=1)
            raise AssertionError("C2 R4 failed: checked state with mutated x0 accepted in advance!")
        except ValueError:
            pass

        # C6 R3: Future rail NaN at t=-1 querying earlier position t=0 under `_mk_v67_chord_read_fast`
        # MUST yield finite logits AND finite `norm_f.weight.grad` AND finite earlier rail grad!
        x0_c6, meta_c6_r = model.prepare_text_and_image(pre, imgs, suf)
        st_c6_r = model.states_from_prepared(x0_c6, meta_c6_r, stop=0)
        u_c6 = st_c6_r.u.detach().clone()
        v_c6 = st_c6_r.v.detach().clone()
        u_c6[0, -1, 0] = float("nan")
        u_c6.requires_grad_(True)
        v_c6.requires_grad_(True)
        st_c6_bad = v66.ChordV66State(u_c6, v_c6, st_c6_r.uq, st_c6_r.vq, st_c6_r.x0, st_c6_r.meta)
        model.zero_grad(set_to_none=True)
        lg_c6 = model.read(st_c6_bad, positions=0)
        assert torch.isfinite(lg_c6).all(), f"C6 R3: future rail NaN poisoned t=0 logits!"
        lg_c6.sum().backward()
        assert torch.isfinite(model.norm_f.weight.grad).all(), "C6 R3: future rail NaN poisoned norm_f.weight.grad!"
        assert torch.isfinite(u_c6.grad).all() and torch.isfinite(v_c6.grad).all(), "C6 R3: future rail NaN poisoned rail grads!"
        model.zero_grad(set_to_none=True)

        # Forged unsealed FineEvidenceMemory MUST STILL BE REJECTED!
        forged_fm = v66.FineEvidenceMemory(
            feats=meta.fine_mem.feats.clone(),
            doc_id=meta.fine_mem.doc_id.clone(),
            event_id=meta.fine_mem.event_id.clone(),
            modality=meta.fine_mem.modality.clone(),
            valid=meta.fine_mem.valid.clone(),
            pos_yx=meta.fine_mem.pos_yx,
        )
        forged_meta = dataclasses.replace(meta, fine_mem=forged_fm)
        try:
            seal_fast_meta(model, forged_meta)
            raise AssertionError("Expected forged unsealed FineEvidenceMemory to be rejected")
        except ValueError:
            pass
        disable_chord_v67_megakernel(model, None)
        lg_after, aux_after = model.read(sealed0, return_aux=True)
        assert torch.allclose(lg_after, lg0, atol=1e-6) and aux_after is not None
    finally:
        torch.cuda.is_available = orig_cuda_avail
        globals()["_get_v67_atg_ext"] = orig_get_ext
        vis67._get_biexp_cuda_ext = orig_get_scan

    # C6: Sanitized fast memory builder isolates masked invalid NaNs & future valid NaNs cleanly
    sh = model.semantic_head
    h_test = torch.randn(1, 4, 64, requires_grad=True)
    fm_feats = torch.randn(1, 4, 32, requires_grad=True)
    fm_feats_bad = fm_feats.clone()
    with torch.no_grad():
        fm_feats_bad[0, 3, 0] = float("nan")
    fm_feats_bad.requires_grad_(True)
    fm_valid = torch.tensor([[True, True, True, False]])
    fm_c6 = v66.FineEvidenceMemory(
        feats=fm_feats_bad,
        doc_id=torch.zeros((1, 4), dtype=torch.int64),
        event_id=torch.zeros((1, 4), dtype=torch.int64),
        modality=torch.full((1, 4), v66.MODALITY_IMAGE, dtype=torch.int64),
        valid=fm_valid,
        pos_yx=torch.zeros((1, 4, 2)),
    )
    meta_c6 = v66.MultimodalBatchMeta(
        lexical_id=torch.ones((1, 4), dtype=torch.int64),
        is_lex=torch.ones((1, 4), dtype=torch.bool),
        modality=torch.zeros((1, 4), dtype=torch.int64),
        doc_id=torch.zeros((1, 4), dtype=torch.int64),
        event_id=torch.arange(4, dtype=torch.int64).unsqueeze(0),
        span_id=torch.arange(4, dtype=torch.int64).unsqueeze(0),
        route=None,
        fine_mem=fm_c6,
    )
    k_p, v_p, d_p, e_p, val_p, nf_p = _build_memory_sanitized_fast_v67(
        sh, h_test, meta_c6, amp_enabled=False, rail_nonfin=torch.tensor([[False, False, False, True]])
    )
    assert all(torch.isfinite(t).all() for t in k_p + v_p)
    assert not bool(nf_p[0].any().item()), "Invalid masked NaN must not mark valid nonfinite!"
    assert nf_p[1][0].tolist() == [False, False, False, True], "rail_nonfin must mark exact slot!"
    vis_nf = _compute_vis_nonfin(
        meta_c6.doc_id, meta_c6.event_id,
        torch.cat(d_p, dim=1), torch.cat(e_p, dim=1), torch.cat(nf_p, dim=1)
    )
    assert vis_nf[0].tolist() == [False, False, False, True], f"Future rail_nonfin leaked earlier: {vis_nf}"
    (k_p[0].sum() + v_p[0].sum() + k_p[1].sum() + v_p[1].sum()).backward()
    assert torch.isfinite(sh.wk_fine.weight.grad).all() and torch.isfinite(sh.wk_rail.weight.grad).all()
    sh.zero_grad(set_to_none=True)

    # Iter #2 B4: Under grad_enabled, broadcast `pos_yx` matches materialized `pos_yx` per-example grads (0.0 diff);
    # under no_grad, broadcast `pos_yx[0]` fast-path matches materialized `pos_yx` exactly!
    pos_base = torch.linspace(0.0, 1.0, 8).view(1, 4, 2)
    pos_bc_g = pos_base.clone().requires_grad_(True)
    pos_bc = pos_bc_g.expand(3, 4, 2)
    pos_mat = pos_base.expand(3, 4, 2).clone().requires_grad_(True)
    h_bc = torch.randn(3, 4, 64)
    fm_feats_bc = torch.randn(3, 4, 32)
    fm_feats_bc[1, 3, 0] = float("nan")
    fm_val_bc = torch.ones((3, 4), dtype=torch.bool)
    fm_val_bc[1, 3] = False
    meta_bc = v66.MultimodalBatchMeta(
        lexical_id=torch.ones((3, 4), dtype=torch.int64),
        is_lex=torch.ones((3, 4), dtype=torch.bool),
        modality=torch.zeros((3, 4), dtype=torch.int64),
        doc_id=torch.zeros((3, 4), dtype=torch.int64),
        event_id=torch.arange(4, dtype=torch.int64).unsqueeze(0).expand(3, 4),
        span_id=torch.arange(4, dtype=torch.int64).unsqueeze(0).expand(3, 4),
        route=None,
        fine_mem=v66.FineEvidenceMemory(
            feats=fm_feats_bc.clone().requires_grad_(True),
            doc_id=torch.zeros((3, 4), dtype=torch.int64),
            event_id=torch.zeros((3, 4), dtype=torch.int64),
            modality=torch.full((3, 4), v66.MODALITY_IMAGE, dtype=torch.int64),
            valid=fm_val_bc,
            pos_yx=pos_bc,
        ),
    )
    meta_mat = dataclasses.replace(
        meta_bc,
        fine_mem=dataclasses.replace(meta_bc.fine_mem, feats=fm_feats_bc.clone().requires_grad_(True), pos_yx=pos_mat),
    )
    sh.zero_grad(set_to_none=True)
    k_bc, v_bc, _, _, val_bc, nf_bc = _build_memory_sanitized_fast_v67(sh, h_bc, meta_bc, amp_enabled=False)
    w_loss = torch.tensor([1.0, 3.0, -2.0]).view(3, 1, 1, 1)
    ((k_bc[0] * w_loss).sum() + v_bc[0].sum()).backward()
    g_pos_bc = sh.fine_pos_proj.weight.grad.clone()
    g_pos_in_bc = pos_bc_g.grad.clone()
    sh.zero_grad(set_to_none=True)
    k_mt, v_mt, _, _, val_mt, nf_mt = _build_memory_sanitized_fast_v67(sh, h_bc, meta_mat, amp_enabled=False)
    ((k_mt[0] * w_loss).sum() + v_mt[0].sum()).backward()
    assert torch.equal(val_bc[0], val_mt[0]) and torch.equal(nf_bc[0], nf_mt[0])
    assert float((k_bc[0] - k_mt[0]).abs().max().item()) < 1e-6
    assert float((g_pos_bc - sh.fine_pos_proj.weight.grad).abs().max().item()) < 1e-5
    assert float((g_pos_in_bc - pos_mat.grad.sum(dim=0, keepdim=True)).abs().max().item()) < 1e-5
    with torch.no_grad():
        k_bc_ng, _, _, _, _, _ = _build_memory_sanitized_fast_v67(sh, h_bc, meta_bc, amp_enabled=False)
        k_mt_ng, _, _, _, _, _ = _build_memory_sanitized_fast_v67(sh, h_bc, meta_mat, amp_enabled=False)
        assert float((k_bc_ng[0] - k_mt_ng[0]).abs().max().item()) < 1e-6
    sh.zero_grad(set_to_none=True)

    # Iter #2 B3: FP32 input into FP16-weight wk/wv accumulates backward grads in FP32 (40000+40000=80000, NOT FP16 +inf!)
    sh_b3 = m67.SemanticEvidenceHeadV67(rail_dim=4, fine_dim=4, k_reads=1, d_mem=4, include_rail_memory=True).half()
    with torch.no_grad():
        sh_b3.wk_rail.weight.copy_(torch.eye(4, dtype=torch.float16))
        sh_b3.wv_rail.weight.copy_(torch.eye(4, dtype=torch.float16))
    h_b3 = torch.ones((1, 1, 4), dtype=torch.float32, requires_grad=True)
    meta_b3 = v66.MultimodalBatchMeta(
        lexical_id=torch.zeros((1, 1), dtype=torch.int64), is_lex=torch.ones((1, 1), dtype=torch.bool),
        modality=torch.zeros((1, 1), dtype=torch.int64), doc_id=torch.zeros((1, 1), dtype=torch.int64),
        event_id=torch.zeros((1, 1), dtype=torch.int64), span_id=torch.zeros((1, 1), dtype=torch.int64),
        route=None, fine_mem=None,
    )
    kr_b3, kr_f_b3 = _apply_sem_proj_v67(sh_b3.wk_rail, h_b3, amp_enabled=True, device=h_b3.device, input_sanitized=True)
    vr_b3, vr_f_b3 = _apply_sem_proj_v67(sh_b3.wv_rail, h_b3, amp_enabled=True, device=h_b3.device, input_sanitized=True)
    assert bool(kr_f_b3.all().item()) and bool(vr_f_b3.all().item())
    (kr_b3.sum() * 40000.0 + vr_b3.sum() * 40000.0).backward()
    assert torch.isfinite(h_b3.grad).all() and float(h_b3.grad.min().item()) > 70000.0, f"B3 FP16 grad overflow: {h_b3.grad}"

    # Iter #2 B7/B7a/B7b: Canonical refs come from `vis67`, AND class-level monkeypatches on
    # `FusedClos3Linear.forward`, `ClosMonarchLinear.forward`, or `StructuredSwiGLUV62.forward`
    # MUST revert any preliminary V4 patch during `enable_chord_v67_megakernel` and be respected at dispatch!
    assert _CANONICAL_CLOS_MONARCH_FORWARD is vis67._CANONICAL_CLOS3_CLASS_FWD
    assert _CANONICAL_FUSED_CLOS3_FORWARD is vis67._CANONICAL_FUSED_CLOS3_CLASS_FWD
    assert _CANONICAL_SWIGLU_FORWARD is vis67._CANONICAL_SWIGLU_CLASS_FWD
    orig_fc3_cls_fwd = vis67.FusedClos3Linear.forward
    orig_sw_cls_fwd = v62.StructuredSwiGLUV62.forward
    try:
        b7_hits = [0]
        def _custom_fc3_cls_fwd(self_m, x_in):
            b7_hits[0] += 1
            return orig_fc3_cls_fwd(self_m, x_in)
        vis67.FusedClos3Linear.forward = _custom_fc3_cls_fwd
        assert not _is_canonical_clos_class_forward(model.blocks[0].mixer.wqkv)
        _ = _mk_v67_clos3_forward(model.blocks[0].mixer.wqkv, torch.randn(1, 2, 64))
        assert b7_hits[0] == 1, "B7: _mk_v67_clos3_forward bypassed class-level FusedClos3Linear.forward override!"
    finally:
        vis67.FusedClos3Linear.forward = orig_fc3_cls_fwd
    # B7a: Preliminary V4 `_mk_v66_ffn_forward` MUST be reverted when `StructuredSwiGLUV62.forward` is overridden!
    try:
        torch.cuda.is_available = lambda: True
        globals()["_get_v67_atg_ext"] = lambda: None
        vis67._get_biexp_cuda_ext = lambda *, strict=False: None
        sw_hits = [0]
        def _custom_sw_cls_fwd(self_m, x_in):
            sw_hits[0] += 1
            return orig_sw_cls_fwd(self_m, x_in)
        v62.StructuredSwiGLUV62.forward = _custom_sw_cls_fwd
        c_b7a = enable_chord_v67_megakernel(model, None, fast_train=True)
        assert c_b7a["backbone_v41"]["ffn_swiglu"] == 0, f"B7a: stale V4 ffn_swiglu count {c_b7a}"
        assert "forward" not in model.blocks[0].ffn.__dict__, "B7a: V4 patch lingered on backbone ffn!"
        assert "forward" not in model.vision_stem.blocks[0].ffn.__dict__, "B7a: V4 patch lingered on vision ffn!"
        _ = model.blocks[0].ffn(torch.randn(1, 2, 64))
        _ = model.vision_stem.blocks[0].ffn(torch.randn(1, 2, 32))
        assert sw_hits[0] == 2, f"B7a: StructuredSwiGLUV62.forward override bypassed ({sw_hits[0]})!"
        disable_chord_v67_megakernel(model, None)
    finally:
        v62.StructuredSwiGLUV62.forward = orig_sw_cls_fwd
        torch.cuda.is_available = orig_cuda_avail
        globals()["_get_v67_atg_ext"] = orig_get_ext
        vis67._get_biexp_cuda_ext = orig_get_scan

    # Part V Clos-3 semantic head + megakernel interop check (sanitized fast builder + canonical override detection!)
    model_c3 = m67.ChordV67(
        vocab=32, dim=64, depth=1, n_heads=2, max_len=32,
        enable_vision=True, patch_size=4, max_grid=8, vis_dim=32, vis_depth=1, vis_heads=2, n_summary_tokens=4,
        enable_semantic_head=True, semantic_k_reads=2, semantic_d_mem=32, semantic_proj_mode="clos3",
    )
    assert _is_canonical_sem_method(type(model_c3.semantic_head), "forward")
    assert _is_canonical_sem_method(type(model_c3.semantic_head), "_build_memory")
    k_c3, v_c3, _, _, _, nf_c3 = _build_memory_sanitized_fast_v67(
        model_c3.semantic_head, h_test, meta_c6, amp_enabled=False
    )
    assert all(torch.isfinite(t).all() for t in k_c3 + v_c3)
    assert not bool(nf_c3[0].any().item())
    (k_c3[0].sum() + v_c3[0].sum() + k_c3[1].sum() + v_c3[1].sum()).backward()
    assert torch.isfinite(model_c3.semantic_head.wk_fine.b1.grad).all()
    assert torch.isfinite(model_c3.semantic_head.wk_rail.b1.grad).all()
    model_c3.zero_grad(set_to_none=True)

    # Round 6 Astra #10 witness: Clos-3 intermediate overflow (FP16 `40000` AND FP32 `2e38` with b1=2I, b2=0.25I, b3=I)
    # MUST NOT poison `b1/b2/b3` grads on `_build_memory_sanitized_fast_v67`!
    sh_r6 = m67.SemanticEvidenceHeadV67(rail_dim=64, fine_dim=32, k_reads=2, d_mem=32, include_rail_memory=True, semantic_proj_mode="clos3")
    with torch.no_grad():
        for prj in (sh_r6.wk_rail, sh_r6.wv_rail, sh_r6.wq):
            prj.b1.zero_()
            prj.b2.zero_()
            prj.b3.zero_()
            eye8 = torch.eye(prj.a)
            prj.b1.copy_(2.0 * eye8.view(1, 1, prj.a, prj.a).expand_as(prj.b1))
            prj.b2.copy_(0.25 * eye8.view(1, 1, prj.a, prj.a).expand_as(prj.b2))
            prj.b3.copy_(eye8.view(1, 1, prj.a, prj.a).expand_as(prj.b3))
    meta_r6 = v66.MultimodalBatchMeta(
        lexical_id=torch.zeros(1, 2, dtype=torch.int64),
        is_lex=torch.ones(1, 2, dtype=torch.bool),
        modality=torch.zeros(1, 2, dtype=torch.int64),
        doc_id=torch.zeros(1, 2, dtype=torch.int64),
        event_id=torch.tensor([[0, 1]], dtype=torch.int64),
        span_id=torch.zeros(1, 2, dtype=torch.int64),
        route=None,
        fine_mem=None,
    )
    # 10a: FP16 `h[:,1,:]=40000` (would overflow FP16 leg 1 -> NaN in b2.grad if executed in FP16!)
    sh_r6_fp16 = m67.SemanticEvidenceHeadV67(rail_dim=64, fine_dim=32, k_reads=2, d_mem=32, include_rail_memory=True, semantic_proj_mode="clos3").half()
    sh_r6_fp16.load_state_dict({k: v.to(sh_r6_fp16.state_dict()[k].dtype) for k, v in sh_r6.state_dict().items()})
    h_r6_16 = torch.ones(1, 2, 64, dtype=torch.float16)
    h_r6_16[:, 1, :] = 40000.0
    k_16, v_16, _, _, _, nf_16 = _build_memory_sanitized_fast_v67(sh_r6_fp16, h_r6_16, meta_r6, amp_enabled=True)
    assert all(torch.isfinite(t).all() for t in k_16 + v_16) and not bool(nf_16[0].any().item())
    (k_16[0][:, :1].sum() + v_16[0][:, :1].sum()).backward()
    for p_name in ("b1", "b2", "b3"):
        g_16 = getattr(sh_r6_fp16.wk_rail, p_name).grad
        assert g_16 is not None and torch.isfinite(g_16).all(), f"R6 #10 FP16 {p_name}.grad nonfinite!"
    # 10b: FP32 `h[:,1,:]=2e38` (genuinely overflows leg 1 even in FP32 -> slot 1 isolated, token 0 grads 100% finite!)
    h_r6_32 = torch.ones(1, 2, 64, dtype=torch.float32)
    h_r6_32[:, 1, :] = 2.0e38
    k_32, v_32, _, _, _, nf_32 = _build_memory_sanitized_fast_v67(sh_r6, h_r6_32, meta_r6, amp_enabled=False)
    assert all(torch.isfinite(t).all() for t in k_32 + v_32) and nf_32[0][0].tolist() == [False, True], nf_32[0]
    (k_32[0][:, :1].sum() + v_32[0][:, :1].sum()).backward()
    for p_name in ("b1", "b2", "b3"):
        g_32 = getattr(sh_r6.wk_rail, p_name).grad
        assert g_32 is not None and torch.isfinite(g_32).all(), f"R6 #10 FP32 {p_name}.grad nonfinite!"
    sh_r6.zero_grad(set_to_none=True)

    # Round 7 R6-4 CPU guard check: staged wrappers MUST reject `bad_flag_dev=None` and aliased `param_out is param_in` / `mom_out is mom_in`!
    t_pi = torch.zeros(2, dtype=torch.float16)
    t_po = torch.zeros(2, dtype=torch.float16)
    t_mi = torch.zeros(2, dtype=torch.float32)
    t_mo = torch.zeros(2, dtype=torch.float32)
    t_bf = torch.zeros(1, dtype=torch.int32)
    for bad_call in (
        lambda: _validate_staged_cuda_args(t_pi, t_po, t_mi, t_mo, None),
        lambda: _validate_staged_cuda_args(t_pi, t_pi, t_mi, t_mo, t_bf),
        lambda: _validate_staged_cuda_args(t_pi, t_po, t_mi, t_mi, t_bf),
    ):
        try:
            bad_call()
            raise AssertionError("R6-4 staged wrapper guard failed to reject bad_flag=None or aliased out!")
        except ValueError:
            pass

    return {
        "c2_fast_state_interop": "PASS",
        "c3_lifecycle_transactional": "PASS",
        "c6_nonfin_sanitization": "PASS",
        "r6_clos3_leg_isolation": "PASS",
        "r7_staged_wrapper_disjoint_guard": "PASS",
    }


def self_test() -> dict[str, Any]:
    """Verify CPU C2/C3/C6 lifecycle+interop AND exact CUDA vs Eager parity across ALL v6.7 kernels."""
    cpu_checks = _self_test_cpu_c2_c3_c6()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return {"device": "cpu", "cuda_available": False, "cpu_checks": cpu_checks, "status": "SKIPPED_NO_CUDA"}

    torch.manual_seed(2026)
    ext = _get_v67_atg_ext()
    report: dict[str, Any] = {"device": str(device), "cuda_available": True, "cpu_checks": cpu_checks}

    # 1. Clos-3 O6 parity (K=16 and K=8, cubic and quintic, with guard_gamma=0.5 triggering restarts!)
    max_clos_err = 0.0
    for k in (8, 16):
        for order in ("cubic", "quintic"):
            p_ref = nn.Parameter(torch.randn(2, 4, k, k, device=device, dtype=torch.float32))
            p_cu = nn.Parameter(p_ref.detach().clone())
            o_ref = opt67.ChordATGOptim(
                [{"params": [p_ref], "kind": "clos3_block", "lr": 1e-2, "weight_decay": 0.01}],
                lr=1e-2, beta=0.95, ns_steps=5, ns_order=order, guard_gamma=0.5, rms_floor=1e-3,
            )
            o_cu = opt67.ChordATGOptim(
                [{"params": [p_cu], "kind": "clos3_block", "lr": 1e-2, "weight_decay": 0.01}],
                lr=1e-2, beta=0.95, ns_steps=5, ns_order=order, guard_gamma=0.5, rms_floor=1e-3,
            )
            o_cu._clos3_backend_fn = _mk_v67_clos3_backend
            g1 = torch.randn_like(p_ref)
            for s in range(4):
                g_cur = g1 if s < 3 else -g1  # step 3 flips sign -> forces cubic guard restarts!
                p_ref.grad = g_cur.clone()
                p_cu.grad = g_cur.clone()
                o_ref.step()
                o_cu.step()
            err = float((p_ref - p_cu).abs().max().item())
            max_clos_err = max(max_clos_err, err)
            assert err < 2e-5, f"Clos-3 k={k} order={order} CUDA parity err={err}"
            assert o_cu.total_guard_restarts() == o_ref.total_guard_restarts() and o_cu.total_guard_restarts() > 0
    report["clos3_o6_max_err"] = max_clos_err

    # 2. Rowwise O6 parity (D=9, 64, 256 fast reg path, D=512 general path + guard restarts!)
    max_row_err = 0.0
    for d in (9, 64, 256, 512):
        p_ref = nn.Parameter(torch.randn(32, d, device=device, dtype=torch.float32))
        p_cu = nn.Parameter(p_ref.detach().clone())
        o_ref = opt67.ChordATGOptim(
            [{"params": [p_ref], "kind": "tied_vocab_row", "lr": 1e-3, "weight_decay": 0.01}],
            lr=1e-3, beta=0.95, guard_gamma=0.5, rms_floor=1e-3,
        )
        o_cu = opt67.ChordATGOptim(
            [{"params": [p_cu], "kind": "tied_vocab_row", "lr": 1e-3, "weight_decay": 0.01}],
            lr=1e-3, beta=0.95, guard_gamma=0.5, rms_floor=1e-3,
        )
        o_cu._rowwise_backend_fn = _mk_v67_rowwise_backend
        g1 = torch.randn_like(p_ref)
        for s in range(4):
            g_cur = g1 if s < 3 else -g1
            p_ref.grad = g_cur.clone()
            p_cu.grad = g_cur.clone()
            o_ref.step()
            o_cu.step()
        err = float((p_ref - p_cu).abs().max().item())
        max_row_err = max(max_row_err, err)
        assert err < 1e-5, f"Rowwise d={d} CUDA parity err={err}"
        assert o_cu.total_guard_restarts() == o_ref.total_guard_restarts() and o_cu.total_guard_restarts() > 0
    report["rowwise_o6_max_err"] = max_row_err

    # 3. Soft-sign + inward FP16/FP32 box projection O6 parity (rail_norm [-0.04, 0.04])
    for dt in (torch.float32, torch.float16):
        p_ref = nn.Parameter(torch.full((256,), 0.02, device=device, dtype=dt))
        p_cu = nn.Parameter(p_ref.detach().clone())
        o_ref = opt67.ChordATGOptim(
            [{"params": [p_ref], "kind": "scalar_softsign", "lr": 5e-2, "weight_decay": 0.0, "box_bounds": (-0.04, 0.04)}],
            lr=5e-2, beta=0.95, guard_gamma=0.5,
        )
        o_cu = opt67.ChordATGOptim(
            [{"params": [p_cu], "kind": "scalar_softsign", "lr": 5e-2, "weight_decay": 0.0, "box_bounds": (-0.04, 0.04)}],
            lr=5e-2, beta=0.95, guard_gamma=0.5,
        )
        o_cu._softsign_backend_fn = _mk_v67_softsign_backend
        g1 = torch.randn(256, device=device, dtype=dt)
        for s in range(4):
            g_cur = g1 if s < 3 else -g1
            p_ref.grad = g_cur.clone()
            p_cu.grad = g_cur.clone()
            o_ref.step()
            o_cu.step()
        ss_err = float((p_ref.float() - p_cu.float()).abs().max().item())
        assert ss_err < (1e-3 if dt == torch.float16 else 1e-6), f"Softsign {dt} CUDA parity err={ss_err}"
        # Astra C7: exact inward bound `|w| <= 0.04` in FP64 with ZERO slack!
        assert float(p_cu.double().abs().max().item()) <= 0.04, f"C7 violated for {dt}"
        assert o_cu.total_guard_restarts() == o_ref.total_guard_restarts() and o_cu.total_guard_restarts() > 0
        if dt == torch.float32:
            report["softsign_o6_max_err"] = ss_err

    # 4. Matched-dtype step() + direct mixed-dtype extension interface deriving EXACT args from o_r (closes C1!)
    max_fp16_err = 0.0
    for p_dt, g_dt in (
        (torch.float32, torch.float16),
        (torch.float16, torch.float16),
        (torch.float16, torch.float32),
    ):
        for kind, shape, hook_attr, hook_fn in (
            ("clos3_block", (1, 2, 16, 16), "_clos3_backend_fn", _mk_v67_clos3_backend),
            ("tied_vocab_row", (16, 64), "_rowwise_backend_fn", _mk_v67_rowwise_backend),
            ("scalar_softsign", (64,), "_softsign_backend_fn", _mk_v67_softsign_backend),
        ):
            p_init = torch.randn(*shape, device=device, dtype=p_dt)
            g_m = torch.randn(*shape, device=device, dtype=g_dt)
            p_r = nn.Parameter(p_init.float().clone())
            o_r = opt67.ChordATGOptim(
                [{"params": [p_r], "kind": kind, "lr": 1e-2, "weight_decay": 0.01}],
                lr=1e-2, beta=0.95, ns_steps=5, ns_order="quintic", guard_gamma=0.1, rms_floor=1e-3,
            )
            p_r.grad = g_m.float().clone()
            o_r.step()
            grp_r = o_r.param_groups[0]
            if p_dt == g_dt:
                p_c = nn.Parameter(p_init.clone())
                o_c = opt67.ChordATGOptim(
                    [{"params": [p_c], "kind": kind, "lr": 1e-2, "weight_decay": 0.01}],
                    lr=1e-2, beta=0.95, ns_steps=5, ns_order="quintic", guard_gamma=0.1, rms_floor=1e-3,
                )
                setattr(o_c, hook_attr, hook_fn)
                p_c.grad = g_m.clone()
                o_c.step()
                p_out = p_c.float()
                m_out = o_c.state[p_c]["momentum"]
            else:
                # Derive EVERY argument directly from `grp_r` so CUDA extension matches `o_r` identically!
                p_c_in = p_init.clone()
                p_c_out = torch.empty_like(p_c_in)
                m_c_in = torch.zeros_like(p_c_in, dtype=torch.float32)
                m_c_out = torch.empty_like(m_c_in)
                bad_f = torch.zeros(1, device=device, dtype=torch.int32)
                lr_r = float(grp_r["lr"])
                wd_r = float(grp_r["weight_decay"])
                beta_r = float(grp_r["beta"])
                eps_r = float(grp_r["eps"])
                nesterov_r = bool(grp_r["nesterov"])
                rms_fl_r = float(grp_r["rms_floor"])
                gg_r = float(grp_r["guard_gamma"])
                if kind == "clos3_block":
                    k_dim = int(p_c_in.size(-1))
                    sc_r = lr_r * math.sqrt(float(k_dim)) * float(grp_r["polar_lr_scale"])
                    fl_r = float(k_dim) * rms_fl_r
                    ext.mk_atg_clos3_o6_step(
                        p_c_in, p_c_out, g_m, m_c_in, m_c_out,
                        lr_r, wd_r, beta_r, eps_r, sc_r,
                        int(grp_r["ns_steps"]), bool(grp_r["ns_order"] == "quintic"), nesterov_r,
                        fl_r, gg_r, None, bad_f,
                    )
                elif kind == "tied_vocab_row":
                    d_r = int(p_c_in.size(-1))
                    n_r = int(p_c_in.numel() // d_r)
                    sqrt_d = math.sqrt(float(d_r))
                    r_star_r = min(lr_r * float(grp_r["emb_lr_scale"]) * sqrt_d, (lr_r * float(grp_r["head_logit_scale"])) / sqrt_d)
                    fl_r = sqrt_d * rms_fl_r
                    ext.mk_atg_rowwise_o6_step(
                        p_c_in, p_c_out, g_m, m_c_in, m_c_out, n_r, d_r,
                        lr_r, wd_r, beta_r, eps_r, r_star_r, nesterov_r, fl_r, gg_r, None, bad_f,
                    )
                else:
                    sc_r = lr_r * float(grp_r["scalar_lr_scale"])
                    ss_fl_r = float(grp_r["scalar_softsign_floor"])
                    ext.mk_atg_softsign_o6_step(
                        p_c_in, p_c_out, g_m, m_c_in, m_c_out,
                        lr_r, wd_r, beta_r, sc_r, nesterov_r, ss_fl_r, gg_r, False, 0.0, 0.0, None, bad_f,
                    )
                assert int(bad_f.item()) == 0
                p_out = p_c_out.float()
                m_out = m_c_out
            tol = 2e-3 if p_dt == torch.float16 else 2e-5
            e_m = float((p_r.to(p_dt).float() - p_out).abs().max().item())
            m_err = float((o_r.state[p_r]["momentum"] - m_out.reshape_as(o_r.state[p_r]["momentum"])).abs().max().item())
            max_fp16_err = max(max_fp16_err, e_m)
            assert e_m < tol, f"Mixed dtype ({p_dt}, {g_dt}) {kind} err={e_m}"
            assert m_err < 1e-6, f"Mixed dtype ({p_dt}, {g_dt}) {kind} mom err={m_err}"
    report["mixed_fp16_max_err"] = max_fp16_err

    # 5. Astra A1/A3/A7/C5 CUDA regressions
    # A7: exact 256-bit threshold on canonical 1e-12; exotic eps cleanly routes to Python exact Fraction!
    g_a7 = torch.full((1, 1, 8, 8), 3e-21, device=device, dtype=torch.float32)
    g_a7[0, 0, 0, 0] = 1e-12
    g_a7[0, 0, 0, 1] = 8.939578e-17
    assert bool(_mk_v67_frob_active_backend(g_a7.reshape(1, 64), 1e-12)[0].item()) is True
    try:
        _mk_v67_frob_active_backend(torch.tensor([[1.0, 1e-9]], device=device, dtype=torch.float32), 1.0)
        raise AssertionError("A7 R4: CUDA fast path should reject exotic eps=1.0 (routed to Python Fraction)")
    except RuntimeError:
        pass
    # #5 (A7 R5): Exotic eps=1.0 Python Fraction fallback: active with beta=0.0, inactive with beta=0.9!
    p_a7_ex = nn.Parameter(torch.zeros(1, 2, device=device, dtype=torch.float32))
    o_a7_ex = opt67.ChordATGOptim(
        [{"params": [p_a7_ex], "kind": "vocab_row", "lr": 1e-2, "weight_decay": 0.0, "eps": 1.0}],
        lr=1e-2, beta=0.0, eps=1.0,
    )
    o_a7_ex._rowwise_backend_fn = _mk_v67_rowwise_backend
    o_a7_ex._frob_active_backend_fn = _mk_v67_frob_active_backend
    p_a7_ex.grad = torch.tensor([[1.0, 1e-9]], device=device, dtype=torch.float32)
    o_a7_ex.step()
    assert float(p_a7_ex.abs().max().item()) > 0.0, "A7 R5 Python Fraction active witness (beta=0.0) failed on CUDA!"
    p_a7_in = nn.Parameter(torch.zeros(1, 2, device=device, dtype=torch.float32))
    o_a7_in = opt67.ChordATGOptim(
        [{"params": [p_a7_in], "kind": "vocab_row", "lr": 1e-2, "weight_decay": 0.0, "eps": 1.0}],
        lr=1e-2, beta=0.9, eps=1.0,
    )
    o_a7_in._rowwise_backend_fn = _mk_v67_rowwise_backend
    o_a7_in._frob_active_backend_fn = _mk_v67_frob_active_backend
    p_a7_in.grad = torch.tensor([[1.0, 1e-9]], device=device, dtype=torch.float32)
    o_a7_in.step()
    assert float(p_a7_in.abs().max().item()) == 0.0, "A7 R5 inactive witness (beta=0.9, ||G_eff||=0.19 < 1.0) moved!"
    # #1 (A3 R5): mk_atg_commit_step rejects inference-mode dst BEFORE mutating earlier dsts[0]!
    d0_ok = torch.ones(4, device=device, dtype=torch.float32)
    s0_ok = torch.full((4,), 9.0, device=device, dtype=torch.float32)
    with torch.inference_mode():
        d1_inf = torch.ones(4, device=device, dtype=torch.float32)
    s1_ok = torch.full((4,), 9.0, device=device, dtype=torch.float32)
    try:
        ext.mk_atg_commit_step(
            [d0_ok, d1_inf], [s0_ok, s1_ok],
            torch.zeros(1, device=device, dtype=torch.int32),
            torch.zeros(1, device=device, dtype=torch.int64),
            None, None,
        )
        raise AssertionError("A3 #1: mk_atg_commit_step failed to reject inference-mode dst!")
    except RuntimeError:
        pass
    assert torch.equal(d0_ok, torch.ones(4, device=device)), "A3 #1 mutated d0_ok before rejecting inference dst!"
    # #2 & #3 (A1 R5): CUDA rowwise 2-coord executed-delta guard + 256-dim ||u||_2 <= 1.0 + clos3 K=16 opNorm <= 1.0!
    p_r5_2c = nn.Parameter(torch.zeros(1, 2, device=device))
    o_r5_2c = opt67.ChordATGOptim(
        [{"params": [p_r5_2c], "kind": "vocab_row", "lr": 1.0, "weight_decay": 0.0}],
        lr=1.0, beta=0.3, nesterov=False, rms_floor=0.99999997, guard_gamma=0.7, emb_lr_scale=1.0, eps=0.0,
    )
    o_r5_2c._rowwise_backend_fn = _mk_v67_rowwise_backend
    g_2c = torch.tensor([[1.0, 1.0]], device=device)
    p_r5_2c.grad = g_2c.clone()
    o_r5_2c.step()
    frob_2c = float(torch.linalg.vector_norm(g_2c.double()).item())
    h_g_2c = min(1.0, frob_2c / (math.sqrt(2.0) * 0.99999997))
    assert float((g_2c.double() * (-p_r5_2c.detach().double())).sum().item()) >= 0.7 * math.sqrt(2.0) * h_g_2c * frob_2c
    p_r5_256 = nn.Parameter(torch.zeros(1, 256, device=device))
    o_r5_256 = opt67.ChordATGOptim(
        [{"params": [p_r5_256], "kind": "vocab_row", "lr": 1.0 / 16.0, "weight_decay": 0.0}],
        lr=1.0 / 16.0, beta=0.0, nesterov=False, emb_lr_scale=1.0, eps=0.0,
    )
    o_r5_256._rowwise_backend_fn = _mk_v67_rowwise_backend
    g_256 = torch.full((1, 256), 1e-3, device=device)
    g_256[0, 0] = 1.0
    p_r5_256.grad = g_256
    o_r5_256.step()
    assert float(torch.linalg.vector_norm(p_r5_256.detach().double()).item()) <= 1.0
    p_r5_c16 = nn.Parameter(torch.zeros(1, 16, 16, device=device))
    o_r5_c16 = opt67.ChordATGOptim(
        [{"params": [p_r5_c16], "kind": "clos3_block", "lr": 0.25, "weight_decay": 0.0}],
        lr=0.25, beta=0.0, nesterov=False, polar_lr_scale=1.0, eps=0.0,
    )
    o_r5_c16._clos3_backend_fn = _mk_v67_clos3_backend
    p_r5_c16.grad = torch.ones(1, 16, 16, device=device)
    o_r5_c16.step()
    assert float(torch.linalg.svdvals(p_r5_c16[0].detach().double()).max().item()) <= 1.0
    # R6 #1/#4/#5 CUDA regressions: multi-warp K=16 SMEM contention (warps 0..3 disjoint!), outward 2^-27 cap, and #4 guard!
    g_r6_mw = torch.randn(4, 4, 16, 16, device=device)
    g_r6_mw[0, 0] = 1.0  # warp 0 triggers clos3_inward_cap_smem Cholesky L_w while warps 1..3 run NS G_w!
    g_r6_mw[0, 1, :, 0] = 2.0 ** -27
    g_r6_mw[0, 1, 0, 0] = 1.0
    p_mw_r = nn.Parameter(torch.zeros_like(g_r6_mw))
    p_mw_c = nn.Parameter(torch.zeros_like(g_r6_mw))
    o_mw_r = opt67.ChordATGOptim([{"params": [p_mw_r], "kind": "clos3_block", "lr": 0.25, "weight_decay": 0.0}], lr=0.25, beta=0.0, nesterov=False, polar_lr_scale=1.0, eps=0.0)
    o_mw_c = opt67.ChordATGOptim([{"params": [p_mw_c], "kind": "clos3_block", "lr": 0.25, "weight_decay": 0.0}], lr=0.25, beta=0.0, nesterov=False, polar_lr_scale=1.0, eps=0.0)
    o_mw_c._clos3_backend_fn = _mk_v67_clos3_backend
    p_mw_r.grad = g_r6_mw.clone()
    p_mw_c.grad = g_r6_mw.clone()
    o_mw_r.step()
    o_mw_c.step()
    assert float((p_mw_r - p_mw_c).abs().max().item()) < 2e-5, "R6 #1 multi-warp SMEM race mismatch!"
    for bi in range(4):
        for bj in range(4):
            assert float(torch.linalg.svdvals(p_mw_c[bi, bj].detach().double()).max().item()) <= 1.0
    p_r6_v8 = nn.Parameter(torch.zeros(1, 8, device=device))
    o_r6_v8 = opt67.ChordATGOptim([{"params": [p_r6_v8], "kind": "vocab_row", "lr": 1.0 / math.sqrt(8.0), "weight_decay": 0.0}], lr=1.0 / math.sqrt(8.0), beta=0.0, nesterov=False, emb_lr_scale=1.0, eps=0.0)
    o_r6_v8._rowwise_backend_fn = _mk_v67_rowwise_backend
    g_v8 = torch.full((1, 8), 2.0 ** -27, device=device)
    g_v8[0, 0] = 1.0
    p_r6_v8.grad = g_v8
    o_r6_v8.step()
    assert math.hypot(*[float(v) for v in p_r6_v8[0].detach().cpu().tolist()]) <= 1.0, "R6 #5 CUDA 8-coord vector norm > 1.0!"
    p_a7 = torch.zeros_like(g_a7)
    p_a7_out = torch.empty_like(p_a7)
    m_a7 = torch.zeros_like(g_a7)
    m_a7_out = torch.empty_like(m_a7)
    bad_a7 = torch.zeros(1, device=device, dtype=torch.int32)
    ext.mk_atg_clos3_o6_step(p_a7, p_a7_out, g_a7, m_a7, m_a7_out, 1e-2, 0.0, 0.0, 1e-12, 1e-2, 5, True, False, 0.0, 0.1, None, bad_a7)
    assert int(bad_a7.item()) == 0 and float(p_a7_out.abs().max().item()) > 1e-3, "A7 CUDA clos3 boundary block collapsed to zero!"
    # R6-4 CUDA regression: direct C++ extension rejects bad_flag=None AND aliased param_out/mom_out (mixed overflow stays untouched!)
    p_ss_r6 = torch.tensor([65504.0, 0.0], device=device, dtype=torch.float16)
    g_ss_r6 = torch.tensor([-1.0, 1.0], device=device, dtype=torch.float16)
    m_ss_r6 = torch.zeros(2, device=device, dtype=torch.float32)
    p_ss_out = torch.empty_like(p_ss_r6)
    m_ss_out = torch.empty_like(m_ss_r6)
    bf_ss = torch.zeros(1, device=device, dtype=torch.int32)
    for bad_ext_call in (
        lambda: ext.mk_atg_softsign_o6_step(p_ss_r6, p_ss_out, g_ss_r6, m_ss_r6, m_ss_out, 1.0, 0.0, 0.0, 32.0, False, 1.0, 0.0, False, 0.0, 0.0, None, None),
        lambda: ext.mk_atg_softsign_o6_step(p_ss_r6, p_ss_r6, g_ss_r6, m_ss_r6, m_ss_out, 1.0, 0.0, 0.0, 32.0, False, 1.0, 0.0, False, 0.0, 0.0, None, bf_ss),
        lambda: ext.mk_atg_softsign_o6_step(p_ss_r6, p_ss_out, g_ss_r6, m_ss_r6, m_ss_r6, 1.0, 0.0, 0.0, 32.0, False, 1.0, 0.0, False, 0.0, 0.0, None, bf_ss),
    ):
        try:
            bad_ext_call()
            raise AssertionError("R6-4 C++ extension allowed bad_flag=None or aliased output!")
        except RuntimeError:
            pass
    ext.mk_atg_softsign_o6_step(p_ss_r6, p_ss_out, g_ss_r6, m_ss_r6, m_ss_out, 1.0, 0.0, 0.0, 32.0, False, 1.0, 0.0, False, 0.0, 0.0, None, bf_ss)
    assert int(bf_ss.item()) == 1 and float(p_ss_r6[0].item()) == 65504.0 and float(p_ss_r6[1].item()) == 0.0, "R6-4 mixed overflow failed!"
    # A1: FP64 guard_gamma=0.50000001 AND rounded-candidate 0.7 trigger restart in CUDA rowwise kernel!
    for beta_t, gamma_t in ((0.5, 0.50000001), (0.3, 0.7)):
        p_a1c = nn.Parameter(torch.zeros(1, 1, device=device))
        o_a1c = opt67.ChordATGOptim(
            [{"params": [p_a1c], "kind": "vocab_row", "lr": 1.0, "weight_decay": 0.0}],
            lr=1.0, beta=beta_t, nesterov=False, rms_floor=1.0, guard_gamma=gamma_t, emb_lr_scale=1.0,
        )
        o_a1c._rowwise_backend_fn = _mk_v67_rowwise_backend
        p_a1c.grad = torch.tensor([[1.0]], device=device)
        o_a1c.step()
        assert o_a1c.total_guard_restarts() == 1, f"A1 CUDA failed for beta={beta_t}, gamma={gamma_t}!"
    # A3/C5 R4: mk_atg_commit_step rejects cross-pair aliasing dsts=[A,B], srcs=[B,A] & late BF16 BEFORE any mutation!
    a_c = torch.ones(4, device=device, dtype=torch.float32)
    b_c = torch.full((4,), 2.0, device=device, dtype=torch.float32)
    bad_c = torch.zeros(1, device=device, dtype=torch.int32)
    tmp_c = torch.zeros(1, device=device, dtype=torch.int64)
    try:
        ext.mk_atg_commit_step([a_c, b_c], [b_c, a_c], bad_c, tmp_c, None, None)
        raise AssertionError("C5 R4: mk_atg_commit_step allowed cross-pair alias!")
    except RuntimeError:
        pass
    assert torch.equal(a_c, torch.ones(4, device=device)) and torch.equal(b_c, torch.full((4,), 2.0, device=device))
    # A3: Two-phase atomic fast CUDA step rejects whole step on param 2 FP16 overflow without mutating param 1!
    p_tx1 = nn.Parameter(torch.zeros(1, 1, 8, 8, device=device, dtype=torch.float32))
    p_tx2 = nn.Parameter(torch.zeros(4, device=device, dtype=torch.float16))
    o_txc = opt67.ChordATGOptim(
        [
            {"params": [p_tx1], "kind": "clos3_block", "lr": 32.0, "weight_decay": 0.0},
            {"params": [p_tx2], "kind": "scalar_softsign", "lr": 32.0, "weight_decay": 0.0},
        ],
        lr=32.0,
    )
    o_txc._clos3_backend_fn = _mk_v67_clos3_backend
    o_txc._softsign_backend_fn = _mk_v67_softsign_backend
    o_txc._commit_step_backend_fn = _mk_v67_commit_step_backend
    o_txc._fast_train = True
    p_tx1.grad = torch.ones_like(p_tx1)
    p_tx2.grad = torch.ones_like(p_tx2)
    o_txc.step()  # Step 1 allocates state cleanly
    snap_tx1, snap_m1 = p_tx1.detach().clone(), o_txc.state[p_tx1]["momentum"].clone()
    with torch.no_grad():
        p_tx2.fill_(65504.0)
    p_tx1.grad = torch.ones_like(p_tx1)
    p_tx2.grad = torch.full_like(p_tx2, -1.0)  # overflows FP16 on p_tx2!
    o_txc.step()  # Step 2 fast CUDA tx MUST rollback p_tx1 & m1 completely!
    assert torch.equal(p_tx1.detach(), snap_tx1) and torch.equal(o_txc.state[p_tx1]["momentum"], snap_m1)
    assert o_txc.state[p_tx1]["step"] == 1 and o_txc.nonfinite_skips == 1
    # C5: genuine PyTorch negative view (`torch._neg_view`, asserting `is_neg() is True`!) on BOTH optimizer & vis_nonfin!
    p_c5r = nn.Parameter(torch.zeros(4, 16, device=device))
    p_c5c = nn.Parameter(torch.zeros(4, 16, device=device))
    o_c5r = opt67.ChordATGOptim([{"params": [p_c5r], "kind": "tied_vocab_row", "lr": 1e-2, "weight_decay": 0.0}], lr=1e-2)
    o_c5c = opt67.ChordATGOptim([{"params": [p_c5c], "kind": "tied_vocab_row", "lr": 1e-2, "weight_decay": 0.0}], lr=1e-2)
    o_c5c._rowwise_backend_fn = _mk_v67_rowwise_backend
    g_base = torch.ones(4, 16, device=device)
    g_nv = torch._neg_view(g_base)
    assert g_nv.is_neg() is True
    p_c5r.grad = -g_base.clone()
    p_c5c.grad = g_nv
    o_c5r.step()
    o_c5c.step()
    assert torch.allclose(p_c5r, p_c5c, atol=1e-6), "C5 genuine _neg_view grad mismatch!"
    qd_nv = torch._neg_view(torch.tensor([[-1, -1]], device=device, dtype=torch.int64))
    assert qd_nv.is_neg() is True
    vis_c5 = _compute_vis_nonfin(
        qd_nv,
        torch.tensor([[0, 1]], device=device, dtype=torch.int64),
        torch.tensor([[1, 1]], device=device, dtype=torch.int64),
        torch.tensor([[0, 1]], device=device, dtype=torch.int64),
        torch.tensor([[False, True]], device=device, dtype=torch.bool),
    )
    assert vis_c5[0].tolist() == [False, True], f"C5 _neg_view vis_nonfin mismatch: {vis_c5}"

    # 6. Strengthened E2E ChordV67 + named param/momentum/step/restart parity + exact fast invert (closes C1/C2/C3!)
    import models_chord_v66 as v66  # noqa: E402
    import models_chord_v67 as m67  # noqa: E402
    from torch.nn import functional as F  # noqa: E402

    m_eager = m67.ChordV67(
        vocab=20, dim=256, depth=2, n_heads=4, max_len=128,
        enable_vision=True, patch_size=4, max_grid=32, vis_dim=128, vis_depth=2, vis_heads=4,
        n_summary_tokens=8, enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
    ).to(device)
    with torch.no_grad():
        nn.init.normal_(m_eager.semantic_head.fusion_out.weight, std=0.05)  # exercise Flash Semantic V4.1 backward!
    m_fused = m67.ChordV67(
        vocab=20, dim=256, depth=2, n_heads=4, max_len=128,
        enable_vision=True, patch_size=4, max_grid=32, vis_dim=128, vis_depth=2, vis_heads=4,
        n_summary_tokens=8, enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
    ).to(device)
    m_fused.load_state_dict(m_eager.state_dict())
    o_eager = opt67.ChordATGOptim(m_eager.optimizer_param_groups(1e-3, 0.01), lr=1e-3, mode="O6", guard_gamma=0.1)
    o_fused = opt67.ChordATGOptim(m_fused.optimizer_param_groups(1e-3, 0.01), lr=1e-3, mode="O6", guard_gamma=0.1)
    hook_counts = enable_chord_v67_megakernel(m_fused, o_fused, fast_train=True)
    assert hook_counts["backbone_v41"]["semantic_flash_v41"] == 1, hook_counts
    assert hook_counts["backbone_v41"]["chord_stack_v4"] == 1, hook_counts
    assert hook_counts["vision_cuda_scans"] == 2, hook_counts
    assert hook_counts["atg_optim_fused"] is True

    imgs = torch.randn(2, 3, 64, 64, device=device)
    pre = torch.randint(1, 20, (2, 4), device=device)
    suf = torch.randint(1, 20, (2, 12), device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        x0_e, meta_e = m_eager.prepare_text_and_image(pre, imgs, suf)
        st_e = m_eager.states_from_prepared(x0_e, meta_e)
        lg_e = m_eager.read(st_e)
        x0_f, meta_f = m_fused.prepare_text_and_image(pre, imgs, suf)
        st_f = m_fused.states_from_prepared(x0_f, meta_f)
        lg_f = m_fused.read(st_f)
    e2e_fwd_err = float((lg_e.float() - lg_f.float()).abs().max().item())
    assert e2e_fwd_err < 5e-2, f"ChordV67 AMP forward parity drift: {e2e_fwd_err}"

    # C2 GPU check: exact invert() & read(return_aux=True) on the ACTUAL fast-prepared state!
    with torch.amp.autocast("cuda", dtype=torch.float16):
        u0_inv, v0_inv = m_fused.invert(st_f.uq, st_f.vq, st_f.meta, x0=x0_f)
        lg_aux, aux = m_fused.read(st_f, return_aux=True)
    q0_f = v66._quantize_q30_checked(x0_f)
    assert torch.equal(u0_inv, q0_f) and torch.equal(v0_inv, q0_f), "Fast GPU Q30 inversion mismatch!"
    assert aux is not None and torch.isfinite(lg_aux).all()

    tgt = torch.randint(0, 20, (2, lg_e.size(1)), device=device)
    F.cross_entropy(lg_e.float().reshape(-1, 20), tgt.reshape(-1)).backward()
    F.cross_entropy(lg_f.float().reshape(-1, 20), tgt.reshape(-1)).backward()
    max_grad_err = 0.0
    for (n_e, p_e), (n_f, p_f) in zip(m_eager.named_parameters(), m_fused.named_parameters()):
        assert n_e == n_f
        assert (p_e.grad is None) == (p_f.grad is None), f"Grad presence mismatch on {n_e}"
        if p_e.grad is not None and p_f.grad is not None:
            assert bool(torch.isfinite(p_e.grad).all().item()) and bool(torch.isfinite(p_f.grad).all().item()), (
                f"Nonfinite AMP grad on {n_e}"
            )
            ge = float((p_e.grad.float() - p_f.grad.float()).abs().max().item())
            assert math.isfinite(ge), f"Nonfinite AMP grad drift on {n_e}: {ge}"
            max_grad_err = max(max_grad_err, ge)
    assert math.isfinite(max_grad_err) and max_grad_err < 1e-1, f"E2E AMP named grad drift too large: {max_grad_err}"
    # Copy Step-1 grads before Step 1 (after asserting AMP grad parity < 1e-1) so FP16 cuBLAS vs WMMA
    # sign-flips on near-zero (~2e-7) gradients never cause spurious Step-2 guard restart divergence!
    for (n_e, p_e), (n_f, p_f) in zip(m_eager.named_parameters(), m_fused.named_parameters()):
        if p_e.grad is not None and p_f.grad is not None:
            p_f.grad.copy_(p_e.grad)
    o_eager.step()
    o_fused.step()
    # Run Step 2 as well so steady-state fast CUDA two-phase commit (`use_fast_cuda_tx=True`) executes!
    for (n_e, p_e), (n_f, p_f) in zip(m_eager.named_parameters(), m_fused.named_parameters()):
        if p_e.grad is not None and p_f.grad is not None:
            p_f.grad.copy_(p_e.grad)  # identical step-2 gradients to test exact optimizer update parity
    o_eager.step()
    o_fused.step()
    max_param_err = 0.0
    max_mom_err = 0.0
    for (n_e, p_e), (n_f, p_f) in zip(m_eager.named_parameters(), m_fused.named_parameters()):
        if p_e in o_eager.state and p_f in o_fused.state:
            max_param_err = max(max_param_err, float((p_e.float() - p_f.float()).abs().max().item()))
            max_mom_err = max(
                max_mom_err,
                float((o_eager.state[p_e]["momentum"] - o_fused.state[p_f]["momentum"]).abs().max().item()),
            )
            assert o_eager.state[p_e]["step"] == o_fused.state[p_f]["step"] == 2, f"Step mismatch on {n_e}"
    assert max_param_err < 5e-3, f"E2E named param drift: {max_param_err}"
    assert max_mom_err < 5e-2, f"E2E named momentum drift: {max_mom_err}"
    assert o_fused.total_guard_restarts() == o_eager.total_guard_restarts()
    assert float(m_fused.vision_stem.rail_norm.weight.double().abs().max().item()) <= 0.04
    assert o_fused.persistent_state_bytes()["total_persistent_bytes"] == o_eager.persistent_state_bytes()["total_persistent_bytes"]

    # Mode switch Fast -> Strict -> Disable -> Disable idempotency
    enable_chord_v67_megakernel(m_fused, o_fused, fast_train=False)
    assert o_fused._fast_train is False and "read" not in m_fused.__dict__
    restored = disable_chord_v67_megakernel(m_fused, o_fused)
    assert restored > 0 and o_fused._clos3_backend_fn is None and o_fused._frob_active_backend_fn is None and o_fused._commit_step_backend_fn is None
    assert disable_chord_v67_megakernel(m_fused, o_fused) == 0

    # Iter #2 CUDA check: fast_mode=True hybrid batched commit bumps p._version & invalidates mk4 weight cache,
    # AND Clos3Sem prescaled WMMA path passes AMP parity + Witness 10a (h[:,1]=40000 FP16) on CUDA!
    m_c3e = m67.ChordV67(
        vocab=20, dim=256, depth=2, n_heads=4, max_len=128,
        enable_vision=True, patch_size=4, max_grid=32, vis_dim=128, vis_depth=2, vis_heads=4,
        n_summary_tokens=8, enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
        semantic_proj_mode="clos3",
    ).to(device)
    with torch.no_grad():
        m_c3e.semantic_head.fusion_out.reset_balanced(gain=0.25)
    m_c3f = m67.ChordV67(
        vocab=20, dim=256, depth=2, n_heads=4, max_len=128,
        enable_vision=True, patch_size=4, max_grid=32, vis_dim=128, vis_depth=2, vis_heads=4,
        n_summary_tokens=8, enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
        semantic_proj_mode="clos3",
    ).to(device)
    m_c3f.load_state_dict(m_c3e.state_dict())
    o_c3f = opt67.ChordATGOptim(
        m_c3f.optimizer_param_groups(1e-3, 0.01), lr=1e-3, mode="O6", guard_gamma=0.1, fast_mode=True
    )
    enable_chord_v67_megakernel(m_c3f, o_c3f, fast_train=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg_c3e = m_c3e.forward_multimodal(pre, imgs, suf)
        lg_c3f = m_c3f.forward_multimodal(pre, imgs, suf)
    c3_fwd_err = float((lg_c3e.float() - lg_c3f.float()).abs().max().item())
    assert c3_fwd_err < 5e-2, f"Clos3Sem AMP WMMA forward drift: {c3_fwd_err}"
    F.cross_entropy(lg_c3f.float().reshape(-1, 20), tgt.reshape(-1)).backward()
    v_w0 = int(m_c3f.blocks[0].mixer.wqkv.b1._version)
    o_c3f.step()  # Step 1 (promotes to dispatcher)
    v_w1 = int(m_c3f.blocks[0].mixer.wqkv.b1._version)
    assert v_w1 > v_w0, "Step 1 failed to bump b1._version!"
    m_c3f.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg_c3f2 = m_c3f.forward_multimodal(pre, imgs, suf)
    F.cross_entropy(lg_c3f2.float().reshape(-1, 20), tgt.reshape(-1)).backward()
    o_c3f.step()  # Step 2 (runs _step_hybrid_batched_cuda -> batched_atg_commit_cuda(..., dc["dst_tensors"]))
    v_w2 = int(m_c3f.blocks[0].mixer.wqkv.b1._version)
    assert v_w2 > v_w1, "Step 2 hybrid batched commit failed to bump b1._version (mk4 cache would freeze)!"
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg_c3f3 = m_c3f.forward_multimodal(pre, imgs, suf)
    assert float((lg_c3f3.float() - lg_c3f2.float()).abs().max().item()) > 1e-6, "mk4 weight cache froze after Step 2!"
    disable_chord_v67_megakernel(m_c3f, o_c3f)
    # Witness 10a on CUDA AMP WMMA Clos-3 path: h[:,1]=40000 with b1=2I, b2=0.25I, b3=I -> finite output & grads!
    sh_c10 = m67.SemanticEvidenceHeadV67(
        rail_dim=64, fine_dim=32, k_reads=2, d_mem=32, include_rail_memory=True, semantic_proj_mode="clos3"
    ).to(device=device, dtype=torch.float16)
    with torch.no_grad():
        for prj in (sh_c10.wk_rail, sh_c10.wv_rail, sh_c10.wq):
            prj.b1.zero_(); prj.b2.zero_(); prj.b3.zero_()
            eye8 = torch.eye(prj.a, device=device, dtype=torch.float16)
            prj.b1.copy_(2.0 * eye8.view(1, 1, prj.a, prj.a).expand_as(prj.b1))
            prj.b2.copy_(0.25 * eye8.view(1, 1, prj.a, prj.a).expand_as(prj.b2))
            prj.b3.copy_(eye8.view(1, 1, prj.a, prj.a).expand_as(prj.b3))
    h_c10 = torch.ones(1, 2, 64, device=device, dtype=torch.float16)
    h_c10[:, 1, :] = 40000.0
    meta_c10 = v66.MultimodalBatchMeta(
        lexical_id=torch.zeros(1, 2, device=device, dtype=torch.int64),
        is_lex=torch.ones(1, 2, device=device, dtype=torch.bool),
        modality=torch.zeros(1, 2, device=device, dtype=torch.int64),
        doc_id=torch.zeros(1, 2, device=device, dtype=torch.int64),
        event_id=torch.tensor([[0, 1]], device=device, dtype=torch.int64),
        span_id=torch.zeros(1, 2, device=device, dtype=torch.int64),
        route=None, fine_mem=None,
    )
    k_c10, v_c10, _, _, _, nf_c10 = _build_memory_sanitized_fast_v67(sh_c10, h_c10, meta_c10, amp_enabled=True)
    assert all(torch.isfinite(t).all() for t in k_c10 + v_c10) and not bool(nf_c10[0].any().item())
    (k_c10[0][:, :1].sum() + v_c10[0][:, :1].sum()).backward()
    for p_name in ("b1", "b2", "b3"):
        g_c10 = getattr(sh_c10.wk_rail, p_name).grad
        assert g_c10 is not None and torch.isfinite(g_c10).all(), f"CUDA Witness 10a {p_name}.grad nonfinite!"
    report["e2e_clos3sem_amp_fwd_max_err"] = round(c3_fwd_err, 6)

    report["e2e_hook_counts"] = hook_counts
    report["e2e_amp_fwd_max_err"] = round(e2e_fwd_err, 6)
    report["e2e_amp_grad_max_err"] = round(max_grad_err, 6)
    report["e2e_param_max_err"] = round(max_param_err, 6)
    report["e2e_mom_max_err"] = round(max_mom_err, 6)
    report["status"] = "PASS"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chord v6.7 Fused CUDA Megakernel self-test")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(self_test(), indent=2))
