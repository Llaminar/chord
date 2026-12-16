# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Fused Turing/Ampere Tensor Core CUDA WMMA Extension for Chord v6.5 Clos-3 Monarch.

Solves Triton 3.8/3.9's disabled MMA lowering on Tesla T4 (`sm_75`, compute capability < 8.0)
by mapping Clos-3's native `16x16x16` block geometry directly onto CUDA `<mma.h>`
`nvcuda::wmma::mma_sync` (FP16 inputs, FP32 accumulate -> Turing `HMMA.1688.F32` /
Ampere `HMMA.16816.F32` Tensor Core instructions).

Key design & invariants (Astra-audited):
  - Supports ALL `A <= 16, B <= 16, 1 <= M <= 8` (including `d=256 (16,16)`, `d=128 (8,16)`,
    `d=180 (12,15)`, `d=64 (8,8)`) via zero-padded `16x16` SRAM tiles with zero padding
    leakage into outputs or weight gradients.
  - 8 warps (256 threads/CTA) + 32-byte aligned shared memory (`SLICE_STRIDE = 272` halfs =
    544 B = 17*32 B, cutting 16-way full-warp scatter conflicts in half to 8-way) while keeping
    ALL 3 kernels strictly `< 48 KiB` static shared memory and 0 spills:
      * Forward expand:   29.0 KiB static shared memory (50% T4 warp occupancy)
      * Forward reduce:   45.0 KiB static shared memory (25% T4 warp occupancy)
      * Backward grouped: 46.0 KiB static shared memory (25% T4 warp occupancy,
        `GROUP_TILES = 8` token tiles/CTA -> 8x smaller partial-grad buffer allocation,
        zero atomics, deterministic reduction)
  - Exact CUDA AMP FP16 reduce rounding/dtype contract: rounds each copy's stage-3 output
    via IEEE round-to-nearest-even (`__float2half_rn`) before FP32 reduction, returning
    `float32` under CUDA AMP FP16 and `float16` under pure FP16.
  - Explicit FP32 `dx` partial accumulation and FP32 deterministic weight-gradient reduction.
  - Compiles strictly with `-O3` (NO `--use_fast_math`). Note: deterministic Tensor Core
    replay preserves bit-exact 0-flip inversion within the WMMA model (not bit-equality
    with eager cuBLAS).
  - Zero global state mutations; ownership-tracked per-instance patching (`enable_cuda_clos3_wmma`)
    integrated with `triton_chord_v65`'s replay dispatch-version guard.

Usage:
  python3 -B cuda_clos3_wmma.py --self-test
  python3 -B cuda_clos3_wmma.py --benchmark
"""
import argparse
import copy
import json
import math
import sys
import time
import types
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.cpp_extension import load_inline

V65_DIR = Path(__file__).resolve().parent
V61_DIR = V65_DIR.parent / "v6_1_colab"
V64_DIR = V65_DIR.parent / "v6_4_colab"
for _d in (V61_DIR, V64_DIR, V65_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v62 as v62  # noqa: E402
import models_chord_v65 as v65  # noqa: E402
import models_dense as md  # noqa: E402
import triton_chord_v65 as tc65  # noqa: E402


CUDA_CLOS3_WMMA_SRC = r"""
#include <climits>
#include <torch/extension.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

namespace {

constexpr int BLOCK_T = 16;
constexpr int NUM_WARPS = 8;
constexpr int BLOCK_THREADS = NUM_WARPS * 32;  // 256 threads
// 256 + 16 halfs = 544 bytes = 17 * 32 bytes (strict 32-byte WMMA alignment,
// shifts outer-slice bank stride to 8 words/slice, cutting 16-way conflicts 4x).
constexpr int SLICE_STRIDE = 272;
constexpr int GROUP_TILES = 8;

__device__ __forceinline__ void load_weight_tile_16x16(
    __half* __restrict__ smem_w,
    const __half* __restrict__ W_base,
    int rows,
    int cols,
    int lane
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = lane + i * 32;
        int r = idx >> 4;
        int c = idx & 15;
        smem_w[idx] = (r < rows && c < cols) ? W_base[r * cols + c] : __float2half_rn(0.0f);
    }
}

// ============================================================================
// Forward Expand: X [T, B, A] -> OUT [T, M, B, A] (FP16)
// Static shared memory: 29.0 KiB (8 warps, 32-byte aligned)
// ============================================================================
__global__ void clos3_fwd_expand_wmma_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ B1,
    const __half* __restrict__ B2,
    const __half* __restrict__ B3,
    __half* __restrict__ OUT,
    int T, int M, int B, int A
) {
    const int pid_t = blockIdx.x;
    const int pid_m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t t0 = static_cast<int64_t>(pid_t) * BLOCK_T;
    const int BA = B * A;
    const int MBA = M * BA;
    const int BAA = B * A * A;
    const int ABB = A * B * B;

    __align__(32) __shared__ __half buf0[16][SLICE_STRIDE]; // 8.5 KiB: X / Y2
    __align__(32) __shared__ __half buf1[16][SLICE_STRIDE]; // 8.5 KiB: Y1_t
    __align__(32) __shared__ __half smem_w[NUM_WARPS][256]; // 4.0 KiB
    __align__(32) __shared__ float smem_f[NUM_WARPS][256];  // 8.0 KiB

    // Cooperative load X[t, b, a] -> buf0[b][t_loc * 16 + a] & zero-init buf1
    #pragma unroll
    for (int idx = tid; idx < 4096; idx += BLOCK_THREADS) {
        int b = idx >> 8;
        int rc = idx & 255;
        int t_loc = rc >> 4;
        int a = rc & 15;
        int64_t t = t0 + t_loc;
        __half xv = (t < T && b < B && a < A) ? X[t * BA + b * A + a] : __float2half_rn(0.0f);
        buf0[b][rc] = xv;
        buf1[b][rc] = __float2half_rn(0.0f);
    }
    __syncthreads();

    // Stage 1: Y1[b, t, a_out] = X[b, t, a_in] @ B1[m, b, a_out, a_in]^T
    // Permute (b, t, a_out) -> buf1[a_out][t * 16 + b]
    for (int b = warp_id; b < B; b += NUM_WARPS) {
        load_weight_tile_16x16(smem_w[warp_id], B1 + pid_m * BAA + b * A * A, A, A, lane);
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::load_matrix_sync(a_frag, &buf0[b][0], 16);
        wmma::load_matrix_sync(b_frag, smem_w[warp_id], 16);
        wmma::fill_fragment(c_frag, 0.0f);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
        __syncwarp();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            int t_loc = idx >> 4;
            int a_out = idx & 15;
            __half v = (a_out < A && (t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            buf1[a_out][t_loc * 16 + b] = v;
        }
        __syncwarp();
    }
    __syncthreads();

    // Zero buf0 before writing permuted Y2
    #pragma unroll
    for (int idx = tid; idx < 4096; idx += BLOCK_THREADS) {
        buf0[idx >> 8][idx & 255] = __float2half_rn(0.0f);
    }
    __syncthreads();

    // Stage 2: Y2_t[a, t, b_out] = Y1_t[a, t, b_in] @ B2[m, a, b_out, b_in]^T
    // Permute (a, t, b_out) -> buf0[b_out][t * 16 + a]
    for (int a = warp_id; a < A; a += NUM_WARPS) {
        load_weight_tile_16x16(smem_w[warp_id], B2 + pid_m * ABB + a * B * B, B, B, lane);
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::load_matrix_sync(a_frag, &buf1[a][0], 16);
        wmma::load_matrix_sync(b_frag, smem_w[warp_id], 16);
        wmma::fill_fragment(c_frag, 0.0f);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
        __syncwarp();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            int t_loc = idx >> 4;
            int b_out = idx & 15;
            if (b_out < B && (t0 + t_loc) < T) {
                buf0[b_out][t_loc * 16 + a] = __float2half_rn(smem_f[warp_id][idx]);
            }
        }
        __syncwarp();
    }
    __syncthreads();

    // Stage 3: Y3[b, t, a_out] = Y2[b, t, a_in] @ B3[m, b, a_out, a_in]^T
    for (int b = warp_id; b < B; b += NUM_WARPS) {
        load_weight_tile_16x16(smem_w[warp_id], B3 + pid_m * BAA + b * A * A, A, A, lane);
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::load_matrix_sync(a_frag, &buf0[b][0], 16);
        wmma::load_matrix_sync(b_frag, smem_w[warp_id], 16);
        wmma::fill_fragment(c_frag, 0.0f);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
        __syncwarp();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            int t_loc = idx >> 4;
            int a_out = idx & 15;
            int64_t t = t0 + t_loc;
            if (t < T && a_out < A) {
                OUT[t * MBA + pid_m * BA + b * A + a_out] = __float2half_rn(smem_f[warp_id][idx]);
            }
        }
        __syncwarp();
    }
}

// ============================================================================
// Forward Reduce: X [T, M, B, A] -> OUT [T, B, A] (FP32 under AMP, FP16 under pure FP16)
// Static shared memory: 45.0 KiB (8 warps, 32-byte aligned)
// ============================================================================
template <bool OUT_FP16>
__global__ void clos3_fwd_reduce_wmma_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ B1,
    const __half* __restrict__ B2,
    const __half* __restrict__ B3,
    void* __restrict__ OUT_raw,
    int T, int M, int B, int A
) {
    const int pid_t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t t0 = static_cast<int64_t>(pid_t) * BLOCK_T;
    const int BA = B * A;
    const int MBA = M * BA;
    const int BAA = B * A * A;
    const int ABB = A * B * B;

    __align__(32) __shared__ __half buf0[16][SLICE_STRIDE]; // 8.5 KiB
    __align__(32) __shared__ __half buf1[16][SLICE_STRIDE]; // 8.5 KiB
    __align__(32) __shared__ __half smem_w[NUM_WARPS][256]; // 4.0 KiB
    __align__(32) __shared__ float smem_f[NUM_WARPS][256];  // 8.0 KiB
    __align__(32) __shared__ float acc_out[16][256];        // 16.0 KiB

    #pragma unroll
    for (int idx = tid; idx < 4096; idx += BLOCK_THREADS) {
        acc_out[idx >> 8][idx & 255] = 0.0f;
    }
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int idx = tid; idx < 4096; idx += BLOCK_THREADS) {
            int b = idx >> 8;
            int rc = idx & 255;
            int t_loc = rc >> 4;
            int a = rc & 15;
            int64_t t = t0 + t_loc;
            __half xv = (t < T && b < B && a < A) ? X[t * MBA + m * BA + b * A + a] : __float2half_rn(0.0f);
            buf0[b][rc] = xv;
            buf1[b][rc] = __float2half_rn(0.0f);
        }
        __syncthreads();

        // Stage 1
        for (int b = warp_id; b < B; b += NUM_WARPS) {
            load_weight_tile_16x16(smem_w[warp_id], B1 + m * BAA + b * A * A, A, A, lane);
            __syncwarp();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, &buf0[b][0], 16);
            wmma::load_matrix_sync(b_frag, smem_w[warp_id], 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
            __syncwarp();

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int t_loc = idx >> 4;
                int a_out = idx & 15;
                __half v = (a_out < A && (t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                buf1[a_out][t_loc * 16 + b] = v;
            }
            __syncwarp();
        }
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < 4096; idx += BLOCK_THREADS) {
            buf0[idx >> 8][idx & 255] = __float2half_rn(0.0f);
        }
        __syncthreads();

        // Stage 2
        for (int a = warp_id; a < A; a += NUM_WARPS) {
            load_weight_tile_16x16(smem_w[warp_id], B2 + m * ABB + a * B * B, B, B, lane);
            __syncwarp();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, &buf1[a][0], 16);
            wmma::load_matrix_sync(b_frag, smem_w[warp_id], 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
            __syncwarp();

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int t_loc = idx >> 4;
                int b_out = idx & 15;
                if (b_out < B && (t0 + t_loc) < T) {
                    buf0[b_out][t_loc * 16 + a] = __float2half_rn(smem_f[warp_id][idx]);
                }
            }
            __syncwarp();
        }
        __syncthreads();

        // Stage 3: per-copy FP16 rounding before FP32 sum across M
        for (int b = warp_id; b < B; b += NUM_WARPS) {
            load_weight_tile_16x16(smem_w[warp_id], B3 + m * BAA + b * A * A, A, A, lane);
            __syncwarp();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, &buf0[b][0], 16);
            wmma::load_matrix_sync(b_frag, smem_w[warp_id], 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
            __syncwarp();

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int t_loc = idx >> 4;
                int a_out = idx & 15;
                if (a_out < A && (t0 + t_loc) < T) {
                    float rounded = __half2float(__float2half_rn(smem_f[warp_id][idx]));
                    acc_out[b][idx] += rounded;
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    #pragma unroll
    for (int idx = tid; idx < 4096; idx += BLOCK_THREADS) {
        int b = idx >> 8;
        int rc = idx & 255;
        int t_loc = rc >> 4;
        int a = rc & 15;
        int64_t t = t0 + t_loc;
        if (t < T && b < B && a < A) {
            float v = acc_out[b][rc];
            if constexpr (OUT_FP16) {
                reinterpret_cast<__half*>(OUT_raw)[t * BA + b * A + a] = __float2half_rn(v);
            } else {
                reinterpret_cast<float*>(OUT_raw)[t * BA + b * A + a] = v;
            }
        }
    }
}

// ============================================================================
// Grouped Backward WMMA (GROUP_TILES=8 tiles/CTA, zero-atomic deterministic)
// Static shared memory: 46.0 KiB (8 warps, 32-byte aligned, 0 spills)
// ============================================================================
template <bool IS_REDUCE>
__global__ void clos3_bwd_grouped_wmma_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ DY,
    const __half* __restrict__ B1,
    const __half* __restrict__ B2,
    const __half* __restrict__ B3,
    float* __restrict__ DX,
    float* __restrict__ DB1_part,
    float* __restrict__ DB2_part,
    float* __restrict__ DB3_part,
    int T, int GROUP_OFFSET, int TOTAL_TILES, int M, int B, int A
) {
    const int pid_group = blockIdx.x;
    const int pid_m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int BA = B * A;
    const int MBA = M * BA;
    const int BAA = B * A * A;
    const int ABB = A * B * B;
    const int64_t group_off_13 = (static_cast<int64_t>(pid_group) * M + pid_m) * BAA;
    const int64_t group_off_2 = (static_cast<int64_t>(pid_group) * M + pid_m) * ABB;
    const int64_t base_tile = (static_cast<int64_t>(GROUP_OFFSET) + pid_group) * GROUP_TILES;

    __align__(32) __shared__ __half buf_x[16][SLICE_STRIDE];   // 8.5 KiB: X[b][t*16+a]
    __align__(32) __shared__ __half buf_y1t[16][SLICE_STRIDE]; // 8.5 KiB: Y1_t -> dY1_t
    __align__(32) __shared__ __half buf_y2[16][SLICE_STRIDE];  // 8.5 KiB: Y2 -> dY2
    __align__(32) __shared__ __half buf_dy[16][SLICE_STRIDE];  // 8.5 KiB: dY3 -> dY2_t -> dY1
    __align__(32) __shared__ __half smem_w[NUM_WARPS][256];    // 4.0 KiB
    __align__(32) __shared__ float smem_f[NUM_WARPS][256];     // 8.0 KiB

    for (int g = 0; g < GROUP_TILES; ++g) {
        const int64_t tile_idx = base_tile + g;
        // Uniform across CTA: safe early exit on partial final group
        if (tile_idx >= TOTAL_TILES) {
            break;
        }
        const int64_t t0 = tile_idx * BLOCK_T;

        // Load X and DY3; zero-init buf_y1t and buf_y2
        #pragma unroll
        for (int idx = tid; idx < 4096; idx += BLOCK_THREADS) {
            int b = idx >> 8;
            int rc = idx & 255;
            int t_loc = rc >> 4;
            int a = rc & 15;
            int64_t t = t0 + t_loc;
            __half xv = __float2half_rn(0.0f);
            __half dyv = __float2half_rn(0.0f);
            if (t < T && b < B && a < A) {
                if constexpr (IS_REDUCE) {
                    xv = X[t * MBA + pid_m * BA + b * A + a];
                    dyv = DY[t * BA + b * A + a];
                } else {
                    xv = X[t * BA + b * A + a];
                    dyv = DY[t * MBA + pid_m * BA + b * A + a];
                }
            }
            buf_x[b][rc] = xv;
            buf_dy[b][rc] = dyv;
            buf_y1t[b][rc] = __float2half_rn(0.0f);
            buf_y2[b][rc] = __float2half_rn(0.0f);
        }
        __syncthreads();

        // Recompute Fwd Stage 1: Y1[b, t, a_out] = X[b] @ B1[m, b]^T -> permute into buf_y1t[a_out][t*16+b]
        for (int b = warp_id; b < B; b += NUM_WARPS) {
            load_weight_tile_16x16(smem_w[warp_id], B1 + pid_m * BAA + b * A * A, A, A, lane);
            __syncwarp();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, &buf_x[b][0], 16);
            wmma::load_matrix_sync(b_frag, smem_w[warp_id], 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
            __syncwarp();

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int t_loc = idx >> 4;
                int a_out = idx & 15;
                if (a_out < A && (t0 + t_loc) < T) {
                    buf_y1t[a_out][t_loc * 16 + b] = __float2half_rn(smem_f[warp_id][idx]);
                }
            }
            __syncwarp();
        }
        __syncthreads();

        // Recompute Fwd Stage 2: Y2_t[a, t, b_out] = Y1_t[a] @ B2[m, a]^T -> permute into buf_y2[b_out][t*16+a]
        for (int a = warp_id; a < A; a += NUM_WARPS) {
            load_weight_tile_16x16(smem_w[warp_id], B2 + pid_m * ABB + a * B * B, B, B, lane);
            __syncwarp();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, &buf_y1t[a][0], 16);
            wmma::load_matrix_sync(b_frag, smem_w[warp_id], 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
            __syncwarp();

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int t_loc = idx >> 4;
                int b_out = idx & 15;
                if (b_out < B && (t0 + t_loc) < T) {
                    buf_y2[b_out][t_loc * 16 + a] = __float2half_rn(smem_f[warp_id][idx]);
                }
            }
            __syncwarp();
        }
        __syncthreads();

        // Bwd Stage 3: dB3[b] = dY3[b]^T @ Y2[b]; dY2[b] = dY3[b] @ B3[m, b]
        for (int b = warp_id; b < B; b += NUM_WARPS) {
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, &buf_dy[b][0], 16);
                wmma::load_matrix_sync(b_frag, &buf_y2[b][0], 16);
                wmma::fill_fragment(c_frag, 0.0f);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
                __syncwarp();

                float* db3_dst = DB3_part + group_off_13 + b * A * A;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int idx = lane + i * 32;
                    int ao = idx >> 4;
                    int ai = idx & 15;
                    if (ao < A && ai < A) {
                        if (g == 0) {
                            db3_dst[ao * A + ai] = smem_f[warp_id][idx];
                        } else {
                            db3_dst[ao * A + ai] += smem_f[warp_id][idx];
                        }
                    }
                }
                __syncwarp();
            }
            {
                load_weight_tile_16x16(smem_w[warp_id], B3 + pid_m * BAA + b * A * A, A, A, lane);
                __syncwarp();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, &buf_dy[b][0], 16);
                wmma::load_matrix_sync(b_frag, smem_w[warp_id], 16);
                wmma::fill_fragment(c_frag, 0.0f);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
                __syncwarp();

                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int idx = lane + i * 32;
                    int t_loc = idx >> 4;
                    int a_in = idx & 15;
                    __half v = (a_in < A && (t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                    buf_y2[b][idx] = v;
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // Permute buf_y2[b][t*16+a] -> buf_dy[a][t*16+b] (dY2_t)
        #pragma unroll
        for (int idx = tid; idx < 4096; idx += BLOCK_THREADS) {
            int a = idx >> 8;
            int rc = idx & 255;
            int t_loc = rc >> 4;
            int b = rc & 15;
            buf_dy[a][rc] = (a < A && b < B && (t0 + t_loc) < T) ? buf_y2[b][t_loc * 16 + a] : __float2half_rn(0.0f);
        }
        __syncthreads();

        // Bwd Stage 2: dB2[a] = dY2_t[a]^T @ Y1_t[a]; dY1_t[a] = dY2_t[a] @ B2[m, a]
        for (int a = warp_id; a < A; a += NUM_WARPS) {
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, &buf_dy[a][0], 16);
                wmma::load_matrix_sync(b_frag, &buf_y1t[a][0], 16);
                wmma::fill_fragment(c_frag, 0.0f);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
                __syncwarp();

                float* db2_dst = DB2_part + group_off_2 + a * B * B;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int idx = lane + i * 32;
                    int bo = idx >> 4;
                    int bi = idx & 15;
                    if (bo < B && bi < B) {
                        if (g == 0) {
                            db2_dst[bo * B + bi] = smem_f[warp_id][idx];
                        } else {
                            db2_dst[bo * B + bi] += smem_f[warp_id][idx];
                        }
                    }
                }
                __syncwarp();
            }
            {
                load_weight_tile_16x16(smem_w[warp_id], B2 + pid_m * ABB + a * B * B, B, B, lane);
                __syncwarp();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, &buf_dy[a][0], 16);
                wmma::load_matrix_sync(b_frag, smem_w[warp_id], 16);
                wmma::fill_fragment(c_frag, 0.0f);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
                __syncwarp();

                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int idx = lane + i * 32;
                    int t_loc = idx >> 4;
                    int b_in = idx & 15;
                    __half v = (b_in < B && (t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                    buf_y1t[a][idx] = v;
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // Permute buf_y1t[a][t*16+b] -> buf_dy[b][t*16+a] (dY1)
        #pragma unroll
        for (int idx = tid; idx < 4096; idx += BLOCK_THREADS) {
            int b = idx >> 8;
            int rc = idx & 255;
            int t_loc = rc >> 4;
            int a = rc & 15;
            buf_dy[b][rc] = (b < B && a < A && (t0 + t_loc) < T) ? buf_y1t[a][t_loc * 16 + b] : __float2half_rn(0.0f);
        }
        __syncthreads();

        // Bwd Stage 1: dB1[b] = dY1[b]^T @ X[b]; dX[b] = dY1[b] @ B1[m, b] (FP32)
        for (int b = warp_id; b < B; b += NUM_WARPS) {
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, &buf_dy[b][0], 16);
                wmma::load_matrix_sync(b_frag, &buf_x[b][0], 16);
                wmma::fill_fragment(c_frag, 0.0f);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
                __syncwarp();

                float* db1_dst = DB1_part + group_off_13 + b * A * A;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int idx = lane + i * 32;
                    int ao = idx >> 4;
                    int ai = idx & 15;
                    if (ao < A && ai < A) {
                        if (g == 0) {
                            db1_dst[ao * A + ai] = smem_f[warp_id][idx];
                        } else {
                            db1_dst[ao * A + ai] += smem_f[warp_id][idx];
                        }
                    }
                }
                __syncwarp();
            }
            {
                load_weight_tile_16x16(smem_w[warp_id], B1 + pid_m * BAA + b * A * A, A, A, lane);
                __syncwarp();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, &buf_dy[b][0], 16);
                wmma::load_matrix_sync(b_frag, smem_w[warp_id], 16);
                wmma::fill_fragment(c_frag, 0.0f);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
                __syncwarp();

                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int idx = lane + i * 32;
                    int t_loc = idx >> 4;
                    int a_in = idx & 15;
                    int64_t t = t0 + t_loc;
                    if (t < T && a_in < A) {
                        if constexpr (IS_REDUCE) {
                            DX[t * MBA + pid_m * BA + b * A + a_in] = smem_f[warp_id][idx];
                        } else {
                            DX[(static_cast<int64_t>(pid_m) * T + t) * BA + b * A + a_in] = smem_f[warp_id][idx];
                        }
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }
}

}  // namespace

torch::Tensor clos3_wmma_fwd(
    torch::Tensor x,
    torch::Tensor b1,
    torch::Tensor b2,
    torch::Tensor b3,
    bool is_reduce,
    bool out_fp16
) {
    TORCH_CHECK(x.is_cuda() && b1.is_cuda() && b2.is_cuda() && b3.is_cuda(), "Expected CUDA tensors");
    TORCH_CHECK(b1.device() == x.device() && b2.device() == x.device() && b3.device() == x.device(),
                "All tensors must reside on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == torch::kFloat16 && b1.scalar_type() == torch::kFloat16 &&
                b2.scalar_type() == torch::kFloat16 && b3.scalar_type() == torch::kFloat16,
                "Expected FP16 inputs");
    TORCH_CHECK(!x.is_neg() && !b1.is_neg() && !b2.is_neg() && !b3.is_neg(),
                "Resolve lazy-negative tensor views before invoking clos3_wmma_fwd");
    TORCH_CHECK(x.is_contiguous() && b1.is_contiguous() && b2.is_contiguous() && b3.is_contiguous(),
                "Expected contiguous tensors");
    TORCH_CHECK(x.dim() == 2 && b1.dim() == 4 && b2.dim() == 4 && b3.dim() == 4, "Invalid dims");
    TORCH_CHECK(is_reduce || out_fp16, "Expand mode returns FP16");

    const c10::cuda::CUDAGuard device_guard(x.device());
    const int64_t T64 = x.size(0);
    const int64_t M64 = b1.size(0);
    const int64_t B64 = b1.size(1);
    const int64_t A64 = b1.size(2);
    TORCH_CHECK(T64 >= 0 && T64 <= INT_MAX, "T out of valid range");
    TORCH_CHECK(A64 >= 1 && A64 <= 16 && B64 >= 1 && B64 <= 16 && M64 >= 1 && M64 <= 8,
                "Unsupported WMMA tile shape");
    TORCH_CHECK(b1.size(3) == A64 && b2.sizes() == torch::IntArrayRef({M64, A64, B64, B64}) &&
                b3.sizes() == torch::IntArrayRef({M64, B64, A64, A64}), "Malformed factor shapes");

    const int T = static_cast<int>(T64);
    const int M = static_cast<int>(M64);
    const int B = static_cast<int>(B64);
    const int A = static_cast<int>(A64);
    const int64_t expected_in = is_reduce ? (M64 * B64 * A64) : (B64 * A64);
    const int64_t out_features = is_reduce ? (B64 * A64) : (M64 * B64 * A64);
    TORCH_CHECK(x.size(1) == expected_in, "Input width mismatch");

    auto out_dtype = out_fp16 ? torch::kFloat16 : torch::kFloat32;
    auto out = torch::empty({T64, out_features}, x.options().dtype(out_dtype));
    if (T == 0) {
        return out;
    }

    const int64_t num_tiles64 = (T64 + BLOCK_T - 1) / BLOCK_T;
    TORCH_CHECK(num_tiles64 <= INT_MAX, "num_tiles exceeds grid range");
    const int num_tiles = static_cast<int>(num_tiles64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const __half* x_ptr = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const __half* b1_ptr = reinterpret_cast<const __half*>(b1.data_ptr<at::Half>());
    const __half* b2_ptr = reinterpret_cast<const __half*>(b2.data_ptr<at::Half>());
    const __half* b3_ptr = reinterpret_cast<const __half*>(b3.data_ptr<at::Half>());

    if (is_reduce) {
        dim3 grid(num_tiles);
        if (out_fp16) {
            clos3_fwd_reduce_wmma_kernel<true><<<grid, BLOCK_THREADS, 0, stream>>>(
                x_ptr, b1_ptr, b2_ptr, b3_ptr, out.data_ptr(), T, M, B, A
            );
        } else {
            clos3_fwd_reduce_wmma_kernel<false><<<grid, BLOCK_THREADS, 0, stream>>>(
                x_ptr, b1_ptr, b2_ptr, b3_ptr, out.data_ptr(), T, M, B, A
            );
        }
    } else {
        dim3 grid(num_tiles, M);
        clos3_fwd_expand_wmma_kernel<<<grid, BLOCK_THREADS, 0, stream>>>(
            x_ptr, b1_ptr, b2_ptr, b3_ptr,
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()), T, M, B, A
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void clos3_wmma_bwd_chunk(
    torch::Tensor x,
    torch::Tensor dy,
    torch::Tensor b1,
    torch::Tensor b2,
    torch::Tensor b3,
    torch::Tensor dx,
    torch::Tensor db1_part,
    torch::Tensor db2_part,
    torch::Tensor db3_part,
    int group_offset,
    int num_groups,
    bool is_reduce
) {
    TORCH_CHECK(x.is_cuda() && dy.is_cuda() && b1.is_cuda() && b2.is_cuda() && b3.is_cuda(), "Expected CUDA");
    TORCH_CHECK(dx.is_cuda() && db1_part.is_cuda() && db2_part.is_cuda() && db3_part.is_cuda(), "Expected CUDA out");
    const auto dev = x.device();
    TORCH_CHECK(dy.device() == dev && b1.device() == dev && b2.device() == dev && b3.device() == dev &&
                dx.device() == dev && db1_part.device() == dev && db2_part.device() == dev && db3_part.device() == dev,
                "All tensors must reside on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == torch::kFloat16 && dy.scalar_type() == torch::kFloat16 &&
                b1.scalar_type() == torch::kFloat16 && b2.scalar_type() == torch::kFloat16 &&
                b3.scalar_type() == torch::kFloat16, "Expected FP16 inputs");
    TORCH_CHECK(dx.scalar_type() == torch::kFloat32 && db1_part.scalar_type() == torch::kFloat32 &&
                db2_part.scalar_type() == torch::kFloat32 && db3_part.scalar_type() == torch::kFloat32,
                "Expected FP32 outputs");
    TORCH_CHECK(!x.is_neg() && !dy.is_neg() && !b1.is_neg() && !b2.is_neg() && !b3.is_neg() &&
                !dx.is_neg() && !db1_part.is_neg() && !db2_part.is_neg() && !db3_part.is_neg(),
                "Resolve lazy-negative tensor views before invoking clos3_wmma_bwd_chunk");
    TORCH_CHECK(x.is_contiguous() && dy.is_contiguous() && b1.is_contiguous() && b2.is_contiguous() &&
                b3.is_contiguous() && dx.is_contiguous() && db1_part.is_contiguous() &&
                db2_part.is_contiguous() && db3_part.is_contiguous(), "Expected contiguous tensors");
    TORCH_CHECK(x.dim() == 2 && dy.dim() == 2 && b1.dim() == 4 && b2.dim() == 4 && b3.dim() == 4, "Invalid input dims");

    // Reject overlapping writable output buffers (__restrict__ aliasing safety)
    at::assert_no_overlap(dx, db1_part);
    at::assert_no_overlap(dx, db2_part);
    at::assert_no_overlap(dx, db3_part);
    at::assert_no_overlap(db1_part, db2_part);
    at::assert_no_overlap(db1_part, db3_part);
    at::assert_no_overlap(db2_part, db3_part);
    for (const auto& out_t : {dx, db1_part, db2_part, db3_part}) {
        for (const auto& in_t : {x, dy, b1, b2, b3}) {
            at::assert_no_overlap(out_t, in_t);
        }
    }

    const c10::cuda::CUDAGuard device_guard(dev);
    const int64_t T64 = x.size(0);
    const int64_t M64 = b1.size(0);
    const int64_t B64 = b1.size(1);
    const int64_t A64 = b1.size(2);
    TORCH_CHECK(T64 >= 0 && T64 <= INT_MAX, "T out of valid range");
    TORCH_CHECK(A64 >= 1 && A64 <= 16 && B64 >= 1 && B64 <= 16 && M64 >= 1 && M64 <= 8,
                "Unsupported WMMA tile shape");
    TORCH_CHECK(b1.size(3) == A64 && b2.sizes() == torch::IntArrayRef({M64, A64, B64, B64}) &&
                b3.sizes() == torch::IntArrayRef({M64, B64, A64, A64}), "Malformed factor shapes");

    const int64_t expected_in = is_reduce ? (M64 * B64 * A64) : (B64 * A64);
    const int64_t expected_out = is_reduce ? (B64 * A64) : (M64 * B64 * A64);
    TORCH_CHECK(x.size(1) == expected_in && dy.size(0) == T64 && dy.size(1) == expected_out, "X/DY shape mismatch");
    if (is_reduce) {
        TORCH_CHECK(dx.sizes() == torch::IntArrayRef({T64, M64 * B64 * A64}), "DX shape mismatch (reduce)");
    } else {
        TORCH_CHECK(dx.sizes() == torch::IntArrayRef({M64, T64, B64 * A64}), "DX shape mismatch (expand)");
    }

    const int64_t total_tiles64 = (T64 + BLOCK_T - 1) / BLOCK_T;
    const int64_t total_groups64 = (total_tiles64 + GROUP_TILES - 1) / GROUP_TILES;
    TORCH_CHECK(group_offset >= 0 && num_groups >= 0 &&
                static_cast<int64_t>(group_offset) + static_cast<int64_t>(num_groups) <= total_groups64,
                "Invalid group_offset/num_groups range");
    TORCH_CHECK(db1_part.sizes() == torch::IntArrayRef({num_groups, M64, B64, A64, A64}) &&
                db2_part.sizes() == torch::IntArrayRef({num_groups, M64, A64, B64, B64}) &&
                db3_part.sizes() == torch::IntArrayRef({num_groups, M64, B64, A64, A64}),
                "Partial weight-grad buffer shape mismatch");
    if (T64 == 0 || num_groups == 0) {
        return;
    }

    const int T = static_cast<int>(T64);
    const int TOTAL_TILES = static_cast<int>(total_tiles64);
    const int M = static_cast<int>(M64);
    const int B = static_cast<int>(B64);
    const int A = static_cast<int>(A64);
    dim3 grid(num_groups, M);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const __half* x_ptr = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const __half* dy_ptr = reinterpret_cast<const __half*>(dy.data_ptr<at::Half>());
    const __half* b1_ptr = reinterpret_cast<const __half*>(b1.data_ptr<at::Half>());
    const __half* b2_ptr = reinterpret_cast<const __half*>(b2.data_ptr<at::Half>());
    const __half* b3_ptr = reinterpret_cast<const __half*>(b3.data_ptr<at::Half>());

    if (is_reduce) {
        clos3_bwd_grouped_wmma_kernel<true><<<grid, BLOCK_THREADS, 0, stream>>>(
            x_ptr, dy_ptr, b1_ptr, b2_ptr, b3_ptr,
            dx.data_ptr<float>(), db1_part.data_ptr<float>(),
            db2_part.data_ptr<float>(), db3_part.data_ptr<float>(),
            T, group_offset, TOTAL_TILES, M, B, A
        );
    } else {
        clos3_bwd_grouped_wmma_kernel<false><<<grid, BLOCK_THREADS, 0, stream>>>(
            x_ptr, dy_ptr, b1_ptr, b2_ptr, b3_ptr,
            dx.data_ptr<float>(), db1_part.data_ptr<float>(),
            db2_part.data_ptr<float>(), db3_part.data_ptr<float>(),
            T, group_offset, TOTAL_TILES, M, B, A
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

CPP_DECLS = r"""
torch::Tensor clos3_wmma_fwd(
    torch::Tensor x,
    torch::Tensor b1,
    torch::Tensor b2,
    torch::Tensor b3,
    bool is_reduce,
    bool out_fp16
);
void clos3_wmma_bwd_chunk(
    torch::Tensor x,
    torch::Tensor dy,
    torch::Tensor b1,
    torch::Tensor b2,
    torch::Tensor b3,
    torch::Tensor dx,
    torch::Tensor db1_part,
    torch::Tensor db2_part,
    torch::Tensor db3_part,
    int group_offset,
    int num_groups,
    bool is_reduce
);
"""

_WMMA_MODS: dict[tuple[int, int], object] = {}
_GROUP_TILES = 8


def _get_wmma_ext(device: torch.device | None = None):
    """Lazily compile & cache the native CUDA WMMA extension per SM architecture."""
    if getattr(torch.version, "hip", None) is not None or not torch.cuda.is_available():
        raise RuntimeError("CUDA WMMA extension requires an NVIDIA CUDA GPU (sm_70+)")
    dev = device if (device is not None and device.type == "cuda") else torch.device("cuda")
    cap = torch.cuda.get_device_capability(dev)
    if cap in _WMMA_MODS:
        return _WMMA_MODS[cap]
    maj, min_ = cap
    if maj < 7:
        raise RuntimeError(f"CUDA WMMA requires compute capability >= 7.0, got sm_{maj}{min_}")
    arch_flag = f"-gencode=arch=compute_{maj}{min_},code=sm_{maj}{min_}"
    mod = load_inline(
        name=f"chord_clos3_wmma_v2_sm{maj}{min_}",
        cpp_sources=CPP_DECLS,
        cuda_sources=CUDA_CLOS3_WMMA_SRC,
        functions=["clos3_wmma_fwd", "clos3_wmma_bwd_chunk"],
        extra_cuda_cflags=["-O3", arch_flag, "--expt-relaxed-constexpr"],
        verbose=False,
    )
    _WMMA_MODS[cap] = mod
    return mod


def _can_use_clos3_wmma(
    x: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    in_features: int,
    out_features: int,
) -> bool:
    if getattr(torch.version, "hip", None) is not None or (not x.is_cuda):
        return False
    maj, _ = torch.cuda.get_device_capability(x.device)
    if maj < 7:
        return False
    amp_fp16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
    if torch.is_autocast_enabled("cuda") and not amp_fp16:
        return False
    if not amp_fp16:
        if x.dtype != torch.float16 or b1.dtype != torch.float16:
            return False
    else:
        if x.dtype not in (torch.float16, torch.float32) or b1.dtype not in (torch.float16, torch.float32):
            return False
    if b1.ndim != 4 or b2.ndim != 4 or b3.ndim != 4:
        return False
    if not (b1.device == x.device and b2.device == x.device and b3.device == x.device):
        return False
    if not (b1.dtype == b2.dtype == b3.dtype):
        return False
    m, b, a, a2 = b1.shape
    if m < 1 or m > 8 or b < 1 or b > 16 or a < 1 or a > 16 or a2 != a:
        return False
    if b2.shape != (m, a, b, b) or b3.shape != (m, b, a, a):
        return False
    d = a * b
    big = m * d
    is_reduce = in_features > out_features
    expected_in = big if is_reduce else d
    expected_out = d if is_reduce else big
    return in_features == expected_in and out_features == expected_out and x.size(-1) == in_features


def _to_fp16_clean(t: torch.Tensor) -> torch.Tensor:
    """Resolve lazy-negative/conj views and materialize contiguous FP16."""
    return t.resolve_neg().resolve_conj().to(torch.float16).contiguous()


class _CudaClos3WMMAFunction(torch.autograd.Function):
    """Fused Turing/Ampere Tensor Core Clos-3 autograd with exact AMP reduce contract."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor, b3: torch.Tensor, is_reduce: bool):
        orig_shape = x.shape
        m, b, a, expected_in, out_features = tc65._validate_clos3_tensors(x, b1, b2, b3, is_reduce)
        if not _can_use_clos3_wmma(x, b1, b2, b3, expected_in, out_features):
            raise ValueError(
                f"Unsupported Clos-3 WMMA launch configuration: "
                f"b1={tuple(b1.shape)}, x={tuple(x.shape)}/{x.dtype}/{x.device}"
            )
        amp_fp16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
        out_fp16 = not (is_reduce and amp_fp16)

        x_2d = _to_fp16_clean(x.reshape(-1, expected_in))
        b1_h = _to_fp16_clean(b1)
        b2_h = _to_fp16_clean(b2)
        b3_h = _to_fp16_clean(b3)

        ext = _get_wmma_ext(x.device)
        out = ext.clos3_wmma_fwd(x_2d, b1_h, b2_h, b3_h, bool(is_reduce), bool(out_fp16))

        ctx.save_for_backward(x_2d, b1_h, b2_h, b3_h)
        ctx.is_reduce = bool(is_reduce)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.b_dtype = b1.dtype
        ctx.meta = (m, b, a)
        return out.reshape(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_h, b1_h, b2_h, b3_h = ctx.saved_tensors
        m, b, a = ctx.meta
        t_len = x_h.size(0)
        if t_len == 0:
            return (
                torch.zeros(ctx.orig_shape, device=x_h.device, dtype=ctx.x_dtype),
                torch.zeros_like(b1_h, dtype=ctx.b_dtype),
                torch.zeros_like(b2_h, dtype=ctx.b_dtype),
                torch.zeros_like(b3_h, dtype=ctx.b_dtype),
                None,
            )

        out_features = (b * a) if ctx.is_reduce else (m * b * a)
        dy_h = _to_fp16_clean(dy.reshape(t_len, out_features))

        if ctx.is_reduce:
            dx_buf = torch.empty((t_len, m * b * a), device=x_h.device, dtype=torch.float32)
        else:
            dx_buf = torch.empty((m, t_len, b * a), device=x_h.device, dtype=torch.float32)

        total_tiles = (t_len + 15) // 16
        total_groups = (total_tiles + _GROUP_TILES - 1) // _GROUP_TILES
        chunk_groups = 128  # 128 * 8 * 16 = 16,384 tokens in 1 single kernel launch!
        db1 = torch.zeros((m, b, a, a), device=x_h.device, dtype=torch.float32)
        db2 = torch.zeros((m, a, b, b), device=x_h.device, dtype=torch.float32)
        db3 = torch.zeros((m, b, a, a), device=x_h.device, dtype=torch.float32)

        ext = _get_wmma_ext(x_h.device)
        for grp_off in range(0, total_groups, chunk_groups):
            ng = min(chunk_groups, total_groups - grp_off)
            db1_part = torch.empty((ng, m, b, a, a), device=x_h.device, dtype=torch.float32)
            db2_part = torch.empty((ng, m, a, b, b), device=x_h.device, dtype=torch.float32)
            db3_part = torch.empty((ng, m, b, a, a), device=x_h.device, dtype=torch.float32)
            ext.clos3_wmma_bwd_chunk(
                x_h, dy_h, b1_h, b2_h, b3_h,
                dx_buf, db1_part, db2_part, db3_part,
                int(grp_off), int(ng), bool(ctx.is_reduce),
            )
            db1 = db1 + db1_part.sum(dim=0)
            db2 = db2 + db2_part.sum(dim=0)
            db3 = db3 + db3_part.sum(dim=0)

        dx = dx_buf if ctx.is_reduce else dx_buf.sum(dim=0)
        return (
            dx.to(ctx.x_dtype).reshape(ctx.orig_shape),
            db1.to(ctx.b_dtype),
            db2.to(ctx.b_dtype),
            db3.to(ctx.b_dtype),
            None,
        )


def cuda_clos3_wmma_linear(
    x: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor, b3: torch.Tensor, is_reduce: bool
) -> torch.Tensor:
    is_red = bool(is_reduce)
    _, _, _, in_features, out_features = tc65._validate_clos3_tensors(x, b1, b2, b3, is_red)
    if _can_use_clos3_wmma(x, b1, b2, b3, in_features, out_features):
        return _CudaClos3WMMAFunction.apply(x, b1, b2, b3, is_red)
    return tc65._eager_clos3_linear(x, b1, b2, b3, is_red)


def _clos3_wmma_bound_forward(self, x: torch.Tensor) -> torch.Tensor:
    is_reduce = self.in_features > self.out_features
    m, b, a, expected_in, expected_out = tc65._validate_clos3_tensors(
        x, self.b1, self.b2, self.b3, is_reduce
    )
    if (m, b, a, expected_in, expected_out) != (
        self.m, self.b, self.a, self.in_features, self.out_features
    ):
        raise ValueError("Clos-3 factor dimensions disagree with module metadata")
    if _can_use_clos3_wmma(x, self.b1, self.b2, self.b3, self.in_features, self.out_features):
        return _CudaClos3WMMAFunction.apply(x, self.b1, self.b2, self.b3, is_reduce)
    return v62.ClosMonarchLinear.forward(self, x)


def enable_cuda_clos3_wmma(
    model: nn.Module,
    *,
    also_enable_triton_others: bool = True,
    window_block: int = 16,
) -> dict:
    """Patch a `ChordV65` model to use Turing/Ampere CUDA WMMA Tensor Core Clos-3
    (optionally alongside Triton Window + Delta + Checked Q30 Rails).

    Reuses `triton_chord_v65`'s ownership tracking and replay dispatch-version guard,
    so `disable_cuda_clos3_wmma(model)` cleanly restores everything and mid-graph toggling aborts.
    """
    counts = {"clos3_wmma": 0, "window": 0, "delta": 0, "rails": 0}
    if also_enable_triton_others and tc65.HAS_TRITON:
        tc_counts = tc65.enable_triton_v65(
            model,
            use_clos3=False,
            use_window=True,
            use_delta=True,
            use_rails=True,
            window_block=window_block,
        )
        counts["window"] = tc_counts["window"]
        counts["delta"] = tc_counts["delta"]
        counts["rails"] = tc_counts["rails"]

    patched_any = False
    for mod in model.modules():
        if isinstance(mod, v62.ClosMonarchLinear) and mod.factors == 3 and mod.b3 is not None:
            tc65._patch_owned_attr(mod, "forward", types.MethodType(_clos3_wmma_bound_forward, mod))
            counts["clos3_wmma"] += 1
            patched_any = True
        if isinstance(mod, v65.ChordV65) and not also_enable_triton_others:
            tc65._patch_owned_attr(mod, "_triton_use_rails", False)
            tc65._patch_owned_attr(mod, "advance", types.MethodType(tc65._chord_bound_advance, mod))
            patched_any = True

    if patched_any:
        tc65._bump_replay_dispatch_version(model)
    return counts


disable_cuda_clos3_wmma = tc65.disable_triton_v65


def _self_test():
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        print(json.dumps({"status": "SKIPPED_NO_NVIDIA_CUDA"}))
        return
    device = torch.device("cuda")
    torch.manual_seed(4099)
    _get_wmma_ext(device)

    report = {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(device)),
    }

    clos_res = {}
    for label, b_dim, t_dim, in_f, out_f, dtype, amp_on, fwd_atol, bwd_rtol in (
        ("wqkv_256_T37_fp16", 1, 37, 256, 768, torch.float16, False, 2e-3, 2e-2),
        ("gateup_256_T148_fp16", 4, 37, 256, 1536, torch.float16, False, 2e-3, 2e-2),
        ("down_256_T148_fp16", 4, 37, 768, 256, torch.float16, False, 3e-3, 2e-2),
        ("nonpow2_180_expand_T37_fp16", 1, 37, 180, 540, torch.float16, False, 2e-3, 2e-2),
        ("nonpow2_180_reduce_T37_fp16", 1, 37, 540, 180, torch.float16, False, 3e-3, 2e-2),
        ("wo_128_amp_fp16", 2, 65, 128, 128, torch.float32, True, 2e-3, 2e-2),
        ("down_256_amp_fp16", 4, 37, 768, 256, torch.float32, True, 2e-3, 2e-2),
        ("gateup_256_amp_fp16", 4, 37, 256, 1536, torch.float32, True, 2e-3, 2e-2),
    ):
        lin = v62.ClosMonarchLinear(in_f, out_f, factors=3).to(device=device, dtype=dtype)
        x = torch.randn(b_dim, t_dim, in_f, device=device, dtype=dtype, requires_grad=True)
        x_w = x.detach().clone().requires_grad_(True)
        b1_w = lin.b1.detach().clone().requires_grad_(True)
        b2_w = lin.b2.detach().clone().requires_grad_(True)
        b3_w = lin.b3.detach().clone().requires_grad_(True)

        with md.autocast_fp16(amp_on):
            assert _can_use_clos3_wmma(x_w, b1_w, b2_w, b3_w, in_f, out_f), f"Expected WMMA dispatch for {label}"
            y_ref = lin(x)
            y_wmma = cuda_clos3_wmma_linear(x_w, b1_w, b2_w, b3_w, in_f > out_f)
        assert y_wmma.dtype == y_ref.dtype, (label, y_wmma.dtype, y_ref.dtype)
        go = torch.randn_like(y_ref)
        y_ref.backward(go)
        y_wmma.backward(go)

        fwd_err = float((y_ref.detach().float() - y_wmma.detach().float()).abs().max())
        max_bwd_rel = max(
            tc65._rel_err(x.grad, x_w.grad),
            tc65._rel_err(lin.b1.grad, b1_w.grad),
            tc65._rel_err(lin.b2.grad, b2_w.grad),
            tc65._rel_err(lin.b3.grad, b3_w.grad),
        )
        assert fwd_err < fwd_atol and max_bwd_rel < bwd_rtol, (label, fwd_err, max_bwd_rel)
        clos_res[label] = {"dtype": str(y_wmma.dtype), "fwd_abs": round(fwd_err, 6), "bwd_rel": round(max_bwd_rel, 6)}

    # Lazy-negative contiguous FP16 view test (_neg_view creates a true is_neg() view)
    lin_neg = v62.ClosMonarchLinear(256, 256, factors=3).to(device=device, dtype=torch.float16)
    x_pos = torch.randn(2, 19, 256, device=device, dtype=torch.float16)
    x_neg = torch.ops.aten._neg_view.default(x_pos)
    assert x_neg.is_contiguous() and x_neg.is_neg()
    y_neg_ref = lin_neg(x_neg)
    y_neg_w = cuda_clos3_wmma_linear(x_neg, lin_neg.b1, lin_neg.b2, lin_neg.b3, False)
    assert float((y_neg_ref.float() - y_neg_w.float()).abs().max()) < 2e-3

    # T=0 empty test checking all 4 gradient shapes & zero values
    lin0 = v62.ClosMonarchLinear(256, 768, factors=3).to(device=device, dtype=torch.float16)
    x0 = torch.empty((0, 0, 256), device=device, dtype=torch.float16, requires_grad=True)
    y0 = cuda_clos3_wmma_linear(x0, lin0.b1, lin0.b2, lin0.b3, False)
    y0.backward(torch.empty_like(y0))
    assert x0.grad.shape == (0, 0, 256)
    assert lin0.b1.grad.shape == lin0.b1.shape and float(lin0.b1.grad.abs().max()) == 0.0
    assert lin0.b2.grad.shape == lin0.b2.shape and float(lin0.b2.grad.abs().max()) == 0.0
    assert lin0.b3.grad.shape == lin0.b3.shape and float(lin0.b3.grad.abs().max()) == 0.0

    # Multi-group + multi-chunk boundary test (T=17000 > 128*8*16 = 16384!) checking ALL 4 grads
    lin_big = v62.ClosMonarchLinear(256, 768, factors=3).to(device=device, dtype=torch.float16)
    x_big = torch.randn(1, 17000, 256, device=device, dtype=torch.float16, requires_grad=True)
    x_big_w = x_big.detach().clone().requires_grad_(True)
    b1_b, b2_b, b3_b = (p.detach().clone().requires_grad_(True) for p in (lin_big.b1, lin_big.b2, lin_big.b3))
    yb_ref = lin_big(x_big)
    yb_w = cuda_clos3_wmma_linear(x_big_w, b1_b, b2_b, b3_b, False)
    gob = torch.randn_like(yb_ref)
    yb_ref.backward(gob)
    yb_w.backward(gob)
    assert float((yb_ref.detach().float() - yb_w.detach().float()).abs().max()) < 3e-3
    assert max(
        tc65._rel_err(x_big.grad, x_big_w.grad),
        tc65._rel_err(lin_big.b1.grad, b1_b.grad),
        tc65._rel_err(lin_big.b2.grad, b2_b.grad),
        tc65._rel_err(lin_big.b3.grad, b3_b.grad),
    ) < 2e-2

    # Prime d=509 eager fallback + malformed-factor rejection on both public and patched modules
    lin_509 = v62.ClosMonarchLinear(509, 509, factors=3).to(device=device, dtype=torch.float16)
    x_509 = torch.randn(1, 3, 509, device=device, dtype=torch.float16)
    assert not _can_use_clos3_wmma(x_509, lin_509.b1, lin_509.b2, lin_509.b3, 509, 509)
    y_509_w = cuda_clos3_wmma_linear(x_509, lin_509.b1, lin_509.b2, lin_509.b3, False)
    assert torch.allclose(y_509_w, lin_509(x_509), atol=1e-3)

    lin_bad = v62.ClosMonarchLinear(512, 256, factors=3).to(device=device, dtype=torch.float16)
    enable_cuda_clos3_wmma(lin_bad, also_enable_triton_others=False)
    lin_bad.b2 = nn.Parameter(lin_bad.b2[:1].detach().clone())
    malformed_caught = False
    try:
        lin_bad(torch.randn(1, 4, 512, device=device, dtype=torch.float16))
    except ValueError:
        malformed_caught = True
    assert malformed_caught, "Patched module failed to reject malformed b2 on fallback"
    clos_res["guards_neg_d509_chunk17000"] = "PASS"
    report["clos3_wmma"] = clos_res

    # End-to-end ChordV65 AMP FP16 + 0-bit-flip inversion + parameter-grad parity + replay mutation guard
    torch.manual_seed(4099)
    m_ref = v65.ChordV65(256, 256, 2, 4, 256).to(device)
    m_wmma = copy.deepcopy(m_ref)
    pinfo = enable_cuda_clos3_wmma(m_wmma, also_enable_triton_others=True)
    ids = torch.randint(0, 256, (2, 96), device=device)
    targets = torch.randint(0, 256, (2, 96), device=device)
    with md.autocast_fp16(True):
        l_ref = m_ref(ids)
        l_w = m_wmma(ids)
        F.cross_entropy(l_ref.float().reshape(-1, 256), targets.reshape(-1)).backward()
        F.cross_entropy(l_w.float().reshape(-1, 256), targets.reshape(-1)).backward()
    rev_stats = dict(m_wmma.last_reversible_stats)
    assert rev_stats.get("packed_end") is True and rev_stats.get("forward_fallbacks") == 0 and rev_stats.get("backward_fallbacks") == 0
    grad_rels = [
        tc65._rel_err(p1.grad, p2.grad)
        for p1, p2 in zip(m_ref.parameters(), m_wmma.parameters())
        if p1.grad is not None and p2.grad is not None
    ]

    with md.autocast_fp16(True):
        st0_q = v65.quantize_checked(m_wmma.emb(ids))
        rt = v65.suffix_backoff_plan(ids)
        st0 = v65.ChordState(v62.dequantize(st0_q), v62.dequantize(st0_q), st0_q.clone(), st0_q.clone(), ids, rt)
        st_end = m_wmma.advance(st0)
        u_rec, v_rec = m_wmma.invert(st_end.uq, st_end.vq, ids=ids, slots=rt)
    inv_changed = [int((u_rec != st0_q).sum()), int((v_rec != st0_q).sum())]
    e2e_diff = float((l_ref.detach().float() - l_w.detach().float()).abs().max())
    assert inv_changed == [0, 0] and e2e_diff < 5e-3 and max(grad_rels) < 0.25, (
        e2e_diff, max(grad_rels), inv_changed
    )

    # Mid-graph replay mutation guard (both patched->disable and eager->enable)
    for mode in ("disable", "eager_to_wmma"):
        m_mut = copy.deepcopy(m_ref)
        if mode == "disable":
            enable_cuda_clos3_wmma(m_mut, also_enable_triton_others=True)
        with md.autocast_fp16(True):
            l_mut = m_mut(ids)
        if mode == "disable":
            disable_cuda_clos3_wmma(m_mut)
        else:
            enable_cuda_clos3_wmma(m_mut, also_enable_triton_others=True)
        caught = False
        try:
            F.cross_entropy(l_mut.float().reshape(-1, 256), targets.reshape(-1)).backward()
        except RuntimeError:
            caught = True
        assert caught, f"WMMA replay guard failed for mode={mode}"

    disable_cuda_clos3_wmma(m_wmma)
    report["e2e_wmma_amp"] = {
        "patched": pinfo,
        "max_logit_diff": round(e2e_diff, 6),
        "max_param_grad_rel": round(max(grad_rels), 6),
        "invert_changed_ints": inv_changed,
        "packed_end": rev_stats.get("packed_end"),
        "fallbacks": 0,
        "replay_guard": "PASS",
    }
    print(json.dumps(report, indent=2))


def _benchmark():
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        print("NVIDIA CUDA required for benchmark")
        return
    import run_v65_benchmark as r65

    device = torch.device("cuda")
    _get_wmma_ext(device)

    # 1. Isolated Clos-3 forward+backward micro-benchmark (d=256, T=16384 = B32*N512, AMP FP16)
    micro = {}
    for label, in_f, out_f in (("wqkv_256_768", 256, 768), ("gateup_256_1536", 256, 1536), ("down_768_256", 768, 256)):
        lin = v62.ClosMonarchLinear(in_f, out_f, factors=3).to(device)
        x = torch.randn(32, 512, in_f, device=device, requires_grad=True)
        go = torch.randn(32, 512, out_f, device=device, dtype=torch.float32 if in_f > out_f else torch.float16)
        with md.autocast_fp16(True):
            assert tc65._can_use_clos3_triton(x, lin.b1, lin.b2, lin.b3, in_f, out_f)
            assert _can_use_clos3_wmma(x, lin.b1, lin.b2, lin.b3, in_f, out_f)

        def _time_fn(fn):
            for _ in range(3):
                with md.autocast_fp16(True):
                    y = fn(x)
                y.backward(go)
                x.grad = None
                lin.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                with md.autocast_fp16(True):
                    y = fn(x)
                y.backward(go)
                x.grad = None
                lin.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            return round(1000.0 * (time.perf_counter() - t0) / 10.0, 2)

        ms_eager = _time_fn(lambda inp: lin(inp))
        ms_triton = _time_fn(lambda inp: tc65.triton_clos3_linear(inp, lin.b1, lin.b2, lin.b3, in_f > out_f))
        ms_wmma = _time_fn(lambda inp: cuda_clos3_wmma_linear(inp, lin.b1, lin.b2, lin.b3, in_f > out_f))
        micro[label] = {
            "eager_ms": ms_eager,
            "triton_fma_ms": ms_triton,
            "cuda_wmma_tc_ms": ms_wmma,
            "wmma_vs_eager_x": round(ms_eager / ms_wmma, 2),
            "wmma_vs_triton_x": round(ms_triton / ms_wmma, 2),
        }

    # 2. Full ChordV65 prose-scale step benchmark (d=256, L=6, N=512, B=32, AMP FP16)
    torch.manual_seed(4099)
    base_chord = r65.build_model("ChordV65", 4096, 256, 6, 4, 1024, device)
    base_sd = {k: v.detach().cpu().clone() for k, v in base_chord.state_dict().items()}
    del base_chord

    gen = torch.Generator(device=device).manual_seed(2026)
    batches = [
        (
            torch.randint(0, 4096, (32, 512), generator=gen, device=device),
            torch.randint(0, 4096, (32, 512), generator=gen, device=device),
        )
        for _ in range(12)
    ]

    arms = (
        ("ChordV65_eager", "ChordV65", "eager"),
        ("ChordV65_triton_all", "ChordV65", "triton_all"),
        ("ChordV65_wmma_clos3_only", "ChordV65", "wmma_only"),
        ("ChordV65_wmma_plus_triton", "ChordV65", "wmma_plus_triton"),
        ("StdDense", "StdDense", "eager"),
    )
    e2e = {}
    for label, mname, mode in arms:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(4099)
        m = r65.build_model(mname, 4096, 256, 6, 4, 1024, device)
        if mname == "ChordV65":
            m.load_state_dict(base_sd)
        if mode == "triton_all":
            pinfo = tc65.enable_triton_v65(m)
        elif mode == "wmma_only":
            pinfo = enable_cuda_clos3_wmma(m, also_enable_triton_others=False)
        elif mode == "wmma_plus_triton":
            pinfo = enable_cuda_clos3_wmma(m, also_enable_triton_others=True)
        else:
            pinfo = {}

        opt, sc = r65.make_unified_optimizer(m, peak_lr=1e-3, wd=0.1)
        scaler = md.make_scaler(True)
        timed_losses = []
        total_fallbacks = 0
        for step_idx, (xb, yb) in enumerate(batches):
            if step_idx == 2:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            res = r65._step_batch_micro(m, opt, sc, scaler, xb, yb, micro_batch=32, use_amp=True)
            if (
                res.get("numerical_error")
                or res.get("nonfinite_loss")
                or res.get("norm_overflow")
                or not res.get("step_ran", False)
                or not math.isfinite(float(res["loss"]))
            ):
                raise RuntimeError(f"{label} failed update at step {step_idx}: {res}")
            total_fallbacks += int(res.get("fallbacks", 0))
            if step_idx >= 2:
                timed_losses.append(float(res["loss"]))
        torch.cuda.synchronize()
        ms = 1000.0 * (time.perf_counter() - t0) / 10.0
        e2e[label] = {
            "patched": pinfo,
            "ms_per_step": round(ms, 1),
            "est_1500_steps_min": round(ms * 1500 / 60000.0, 2),
            "peak_alloc_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
            "final_loss": round(timed_losses[-1], 5),
            "fallbacks": total_fallbacks,
        }
        del m, opt, scaler

    print("WMMA_BENCHMARK:", json.dumps({"clos3_micro_fwd_bwd": micro, "e2e_prose_scale": e2e}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args()
    if args.self_test:
        _self_test()
    if args.benchmark:
        _benchmark()
    if not (args.self_test or args.benchmark):
        _self_test()
