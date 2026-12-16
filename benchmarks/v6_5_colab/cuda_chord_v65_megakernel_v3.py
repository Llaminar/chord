# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Full C++/CUDA Megakernel Engine for Chord v6.5 (Tesla T4 sm_75 & RTX 3090 sm_86).

Single-compilation-unit CUDA C++ extension (`chord_v65_megakernel_v3`) eliminating all 6
measured T4 bottlenecks from live profiling (`763.5 ms/step` -> target `< 238 ms/step`
at `N=512` and decisively faster than `StdDense` at `N=1024`, while preserving exact
Chord v6.5 semantics and `[0, 0]` bit-exact packed Q30 lattice reversibility):

  MK-1 — Zero-RMW Clos-3 WMMA V2 + Fused SwiGLU-FFN WMMA + Fused RMSNorm:
         Accumulates `dB1/dB2/dB3` in WMMA accumulator registers across `GROUP_TILES=16`
         (eliminating the 1,248 MiB/layer partial-buffer RMW storm) and fuses
         `gate_up + SiLU*mul + down` in SMEM (`38.4 KiB` fwd, `47.1 KiB` bwd) so the
         `768`-wide hidden activation never touches HBM.
  MK-2 — Fused Mixer Pre Megakernel (`9.1 KiB` fwd / `38.3 KiB` bwd SMEM at `D=64`):
         Fuses `v0` blend, `split`, `RoPE`, `ConjunctiveShortConv (q, k)`,
         `SignedLinearShortConv (v)`, `F.normalize`, `_soft_ball`, `delta_lag_keys`,
         and `delta_gates` sigmoid/scaling into 1 forward + 1 backward launch.
  MK-3 — Pure-CUDA Causal Sliding-Window Attention (`28.0-28.7 KiB` SMEM, 2 CTAs/SM at `W<=24`):
         8-thread sub-warp vectorized float4 IEEE FP32 online softmax + CTA-reduced `DNULL_OUT` atomicAdd.
  MK-4 — Split Value-Column-Parallel Delta V3 (`<= 46.4 KiB` SMEM, 0 spills, 25-50% T4 occ):
         Generalized Astra value-column-split recurrence (`delta_v3_a`, `delta_v3_b`,
         `delta_v3_reverse`, `delta_v3_local_bwd`, `delta_v3_stage_a_bwd`) for any
         `(BH, N)` with `C=32, D=64`, bit-exact `SAVE=false` vs `SAVE=true`.
  MK-5 — Fused `SuffixCopyPointerV65` + Post-Mixer (`PerHeadRMSNorm` + `delta_gate` +
         `window + delta + pointer -> mixed`) + Fused `suffix_plan` (`<= 4 KiB` SMEM)
         + Fused `DeepTerminalCopyReadoutV65` scorer (destroys PyTorch's `indexing_backward`).
  MK-6 — Speculative Checked Q30 Packed Rails (`cuda_q30_rails`):
         Eliminates per-layer flag host-syncs across the `L`-block stack with automatic
         exact lossless fallback whenever `f1 != 0` (checked before `f0`!).

Usage:
  python3 -B cuda_chord_v65_megakernel_v3.py --self-test
  python3 -B cuda_chord_v65_megakernel_v3.py --benchmark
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

import models_chord_v61 as v61  # noqa: E402
import models_chord_v62 as v62  # noqa: E402
import models_chord_v63 as v63  # noqa: E402
import models_chord_v64 as v64  # noqa: E402
import models_chord_v65 as v65  # noqa: E402
import models_dense as md  # noqa: E402
import triton_chord_v65 as tc65  # noqa: E402
import cuda_clos3_wmma as wmma65  # noqa: E402
import cuda_delta_fused as df65  # noqa: E402


CUDA_MEGAKERNEL_SRC = r"""
#include <climits>
#include <cmath>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

namespace {

// ============================================================================
// Common Device Helpers
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    return val;
}

__device__ __forceinline__ float warp_allreduce_sum(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    return val;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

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

// ============================================================================
// MODULE A: Checked Q30 Packed Rails + Fast RMSNorm
// ============================================================================

constexpr double LATTICE_SCALE_D = 1073741824.0;   // 2^30
constexpr float INV_LATTICE_SCALE_F = 9.313225746154785e-10f; // 2^-30
constexpr float Q30_MAX_ABS_F = 4294967296.0f;     // 2^32: exact match to |x * 2^30| >= 2^62 in quantize_checked

__device__ __forceinline__ int64_t unpack_packed_q30(int32_t q32, uint8_t r8) {
    // Explicit unsigned modular shift avoids C++17 UB on negative signed left-shift.
    uint64_t uq = (static_cast<uint64_t>(static_cast<int64_t>(q32)) << 6) | static_cast<uint64_t>(r8);
    return static_cast<int64_t>(uq);
}

__device__ __forceinline__ int64_t wrap_add_i64(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
}

__device__ __forceinline__ int64_t wrap_neg_i64(int64_t a) {
    return static_cast<int64_t>(0ULL - static_cast<uint64_t>(a));
}

template <bool PACKED>
__global__ void q30_unpack_dequant_kernel(
    const void* __restrict__ rail_ptr,
    const uint8_t* __restrict__ r_ptr,
    float* __restrict__ out_ptr,
    int64_t numel
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    int64_t q;
    if constexpr (PACKED) {
        q = unpack_packed_q30(static_cast<const int32_t*>(rail_ptr)[idx], r_ptr[idx]);
    } else {
        q = static_cast<const int64_t*>(rail_ptr)[idx];
    }
    out_ptr[idx] = static_cast<float>(q) * INV_LATTICE_SCALE_F;
}

template <typename T, bool PACKED>
__global__ void q30_df_shear_kernel(
    const void* __restrict__ src_ptr,
    const uint8_t* __restrict__ r_ptr,
    const T* __restrict__ df_ptr,
    int64_t* __restrict__ qf_ptr,
    float* __restrict__ tf_ptr,
    int32_t* __restrict__ flags_ptr,
    int64_t numel
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float df = to_f32<T>(df_ptr[idx]);
    bool bad = (!isfinite(df)) || (fabsf(df) >= Q30_MAX_ABS_F);
    if (bad) {
        atomicOr(&flags_ptr[0], 1);
        qf_ptr[idx] = 0;
        tf_ptr[idx] = 0.0f;
        return;
    }
    double scaled = static_cast<double>(df) * LATTICE_SCALE_D;
    int64_t qf = static_cast<int64_t>(rint(scaled));
    int64_t sq;
    if constexpr (PACKED) {
        sq = unpack_packed_q30(static_cast<const int32_t*>(src_ptr)[idx], r_ptr[idx]);
    } else {
        sq = static_cast<const int64_t*>(src_ptr)[idx];
    }
    qf_ptr[idx] = qf;
    tf_ptr[idx] = static_cast<float>(wrap_add_i64(sq, qf)) * INV_LATTICE_SCALE_F;
}

template <typename T, bool PACKED, int SIGN>
__global__ void q30_dg_update_kernel(
    const int64_t* __restrict__ qf_ptr,
    const T* __restrict__ dg_ptr,
    const void* __restrict__ dst_in_ptr,
    void* __restrict__ dst_out_ptr,
    int32_t* __restrict__ flags_ptr,
    int64_t numel
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float dg = to_f32<T>(dg_ptr[idx]);
    bool bad = (!isfinite(dg)) || (fabsf(dg) >= Q30_MAX_ABS_F);
    if (bad) {
        atomicOr(&flags_ptr[0], 1);
        if constexpr (PACKED) static_cast<int32_t*>(dst_out_ptr)[idx] = 0;
        else static_cast<int64_t*>(dst_out_ptr)[idx] = 0;
        return;
    }
    int64_t qg = static_cast<int64_t>(rint(static_cast<double>(dg) * LATTICE_SCALE_D));
    int64_t sum_q = wrap_add_i64(qf_ptr[idx], qg);
    int64_t dq = (SIGN > 0) ? sum_q : wrap_neg_i64(sum_q);
    if constexpr (PACKED) {
        if ((static_cast<uint64_t>(dq) & 63ULL) != 0ULL) {
            atomicOr(&flags_ptr[1], 1);
            static_cast<int32_t*>(dst_out_ptr)[idx] = 0;
            return;
        }
        int64_t cur = static_cast<int64_t>(static_cast<const int32_t*>(dst_in_ptr)[idx]);
        int64_t nxt = wrap_add_i64(cur, dq / 64LL);
        if (nxt < static_cast<int64_t>(INT32_MIN) || nxt > static_cast<int64_t>(INT32_MAX)) {
            atomicOr(&flags_ptr[1], 1);
            static_cast<int32_t*>(dst_out_ptr)[idx] = 0;
            return;
        }
        static_cast<int32_t*>(dst_out_ptr)[idx] = static_cast<int32_t>(nxt);
    } else {
        int64_t cur = static_cast<const int64_t*>(dst_in_ptr)[idx];
        static_cast<int64_t*>(dst_out_ptr)[idx] = wrap_add_i64(cur, dq);
    }
}

template <typename IN_T, typename OUT_T>
__global__ void rmsnorm_fwd_kernel(
    const IN_T* __restrict__ X,
    const float* __restrict__ W,
    OUT_T* __restrict__ Y,
    float* __restrict__ INV_RMS,
    int T_rows, int D, float eps
) {
    // 1 warp per token row; 4 warps = 128 threads per CTA
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= T_rows) return;
    const int lane = threadIdx.x & 31;
    const int64_t base = static_cast<int64_t>(row) * D;
    float sum_sq = 0.0f;
    for (int c = lane; c < D; c += 32) {
        float v = to_f32<IN_T>(X[base + c]);
        sum_sq += v * v;
    }
    sum_sq = warp_allreduce_sum(sum_sq);
    float inv_r = rsqrtf(sum_sq / static_cast<float>(D) + eps);
    if (lane == 0 && INV_RMS != nullptr) {
        INV_RMS[row] = inv_r;
    }
    for (int c = lane; c < D; c += 32) {
        float v = to_f32<IN_T>(X[base + c]);
        Y[base + c] = from_f32<OUT_T>(v * inv_r * W[c]);
    }
}

template <typename IN_T, typename DY_T>
__global__ void rmsnorm_bwd_kernel(
    const IN_T* __restrict__ X,
    const DY_T* __restrict__ DY,
    const float* __restrict__ W,
    const float* __restrict__ INV_RMS,
    float* __restrict__ DX,
    float* __restrict__ DW_out,
    int T_rows, int D, int rows_per_cta
) {
    // Each CTA handles `rows_per_cta` rows with 4 warps (128 threads), accumulating DW in SMEM.
    // Supports D <= 1024 (4 KiB SMEM).
    __shared__ float dw_s[1024];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    for (int c = tid; c < D; c += 128) {
        dw_s[c] = 0.0f;
    }
    __syncthreads();

    const int row_start = blockIdx.x * rows_per_cta;
    const int row_end = min(T_rows, row_start + rows_per_cta);
    for (int row = row_start + warp_id; row < row_end; row += 4) {
        const int64_t base = static_cast<int64_t>(row) * D;
        const float inv_r = INV_RMS[row];
        float dot = 0.0f;
        for (int c = lane; c < D; c += 32) {
            float xv = to_f32<IN_T>(X[base + c]);
            float dyv = to_f32<DY_T>(DY[base + c]);
            dot += dyv * W[c] * xv;
        }
        dot = warp_allreduce_sum(dot);
        const float coeff = dot * (inv_r * inv_r * inv_r) / static_cast<float>(D);
        for (int c = lane; c < D; c += 32) {
            float xv = to_f32<IN_T>(X[base + c]);
            float dyv = to_f32<DY_T>(DY[base + c]);
            DX[base + c] = dyv * W[c] * inv_r - xv * coeff;
            atomicAdd(&dw_s[c], dyv * xv * inv_r);
        }
    }
    __syncthreads();
    for (int c = tid; c < D; c += 128) {
        atomicAdd(&DW_out[c], dw_s[c]);
    }
}

// ============================================================================
// MODULE B: Zero-RMW Clos-3 WMMA V2 + Fused SwiGLU-FFN WMMA
// ============================================================================

constexpr int WMMA_BLOCK_T = 16;
constexpr int WMMA_NUM_WARPS = 8;
constexpr int WMMA_THREADS = WMMA_NUM_WARPS * 32;  // 256
constexpr int WMMA_SLICE_STRIDE = 272;              // 256 + 16 half padding (32B aligned, required by WMMA load_matrix_sync)
static_assert((WMMA_SLICE_STRIDE * sizeof(__half)) % 32 == 0, "WMMA requires 32-byte alignment");
constexpr int WMMA_GROUP_TILES = 16;                // 256 tokens/CTA -> 16x less dB traffic

__device__ __forceinline__ void load_weight_tile_16x16(
    __half* __restrict__ smem_tile,
    const __half* __restrict__ gmem_mat,
    int rows, int cols, int lane
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = lane + i * 32;
        int r = idx >> 4;
        int c = idx & 15;
        smem_tile[idx] = (r < rows && c < cols) ? gmem_mat[r * cols + c] : __float2half_rn(0.0f);
    }
}

// Device helper: run 1 Clos-3 map (B1, B2, B3) on `buf_in[16][WMMA_SLICE_STRIDE]`
// producing output into `buf_out[16][WMMA_SLICE_STRIDE]` (uses `buf_tmp` as scratch).
__device__ __forceinline__ void clos3_map_smem_wmma(
    const __half buf_in[16][WMMA_SLICE_STRIDE],
    __half buf_tmp[16][WMMA_SLICE_STRIDE],
    __half buf_out[16][WMMA_SLICE_STRIDE],
    __half smem_w[WMMA_NUM_WARPS][256],
    float smem_f[WMMA_NUM_WARPS][256],
    const __half* __restrict__ B1_m,
    const __half* __restrict__ B2_m,
    const __half* __restrict__ B3_m,
    int64_t t0, int T, int B, int A, int warp_id, int lane, int tid
) {
    // Zero buf_tmp and buf_out if B < 16 or A < 16 (when B==16 && A==16 every element overwritten)
    if (B < 16 || A < 16) {
        #pragma unroll
        for (int idx = tid; idx < 4096; idx += WMMA_THREADS) {
            buf_tmp[idx >> 8][idx & 255] = __float2half_rn(0.0f);
            buf_out[idx >> 8][idx & 255] = __float2half_rn(0.0f);
        }
        __syncthreads();
    }
    // Stage 1: Y1[b] = X[b] @ B1[b]^T -> permute into buf_tmp[a_out][t_loc*16 + b]
    for (int b = warp_id; b < B; b += WMMA_NUM_WARPS) {
        load_weight_tile_16x16(smem_w[warp_id], B1_m + b * A * A, A, A, lane);
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::load_matrix_sync(a_frag, &buf_in[b][0], 16);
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
            if (a_out < A) {
                __half hv = ((t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                buf_tmp[a_out][t_loc * 16 + b] = hv;
            }
        }
        __syncwarp();
    }
    __syncthreads();

    // Stage 2: Y2_t[a] = Y1_t[a] @ B2[a]^T -> permute into buf_out[b_out][t_loc*16 + a]
    for (int a = warp_id; a < A; a += WMMA_NUM_WARPS) {
        load_weight_tile_16x16(smem_w[warp_id], B2_m + a * B * B, B, B, lane);
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::load_matrix_sync(a_frag, &buf_tmp[a][0], 16);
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
            if (b_out < B) {
                __half hv = ((t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                buf_out[b_out][t_loc * 16 + a] = hv;
            }
        }
        __syncwarp();
    }
    __syncthreads();

    // Stage 3: Y3[b] = Y2[b] @ B3[b]^T -> write back into buf_out[b]
    for (int b = warp_id; b < B; b += WMMA_NUM_WARPS) {
        load_weight_tile_16x16(smem_w[warp_id], B3_m + b * A * A, A, A, lane);
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::load_matrix_sync(a_frag, &buf_out[b][0], 16);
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
            if (a_out < A) {
                buf_out[b][idx] = ((t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            }
        }
        __syncwarp();
    }
    __syncthreads();
}

__global__ void clos3_v2_fwd_expand_wmma_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ B1,
    const __half* __restrict__ B2,
    const __half* __restrict__ B3,
    __half* __restrict__ Y,
    int T, int M, int B, int A
) {
    const int pid_t = blockIdx.x;
    const int pid_m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t t0 = static_cast<int64_t>(pid_t) * WMMA_BLOCK_T;
    const int BA = B * A;
    const int MBA = M * BA;
    const int BAA = B * A * A;
    const int ABB = A * B * B;

    __align__(32) __shared__ __half buf_in[16][WMMA_SLICE_STRIDE];
    __align__(32) __shared__ __half buf_tmp[16][WMMA_SLICE_STRIDE];
    __align__(32) __shared__ __half buf_out[16][WMMA_SLICE_STRIDE];
    __align__(32) __shared__ __half smem_w[WMMA_NUM_WARPS][256];
    __align__(32) __shared__ float smem_f[WMMA_NUM_WARPS][256];

    #pragma unroll
    for (int idx = tid; idx < 4096; idx += WMMA_THREADS) {
        int b = idx >> 8;
        int rc = idx & 255;
        int t_loc = rc >> 4;
        int a = rc & 15;
        int64_t t = t0 + t_loc;
        buf_in[b][rc] = (t < T && b < B && a < A) ? X[t * BA + b * A + a] : __float2half_rn(0.0f);
    }
    __syncthreads();

    clos3_map_smem_wmma(
        buf_in, buf_tmp, buf_out, smem_w, smem_f,
        B1 + pid_m * BAA, B2 + pid_m * ABB, B3 + pid_m * BAA,
        t0, T, B, A, warp_id, lane, tid
    );

    #pragma unroll
    for (int idx = tid; idx < 4096; idx += WMMA_THREADS) {
        int b = idx >> 8;
        int rc = idx & 255;
        int t_loc = rc >> 4;
        int a = rc & 15;
        int64_t t = t0 + t_loc;
        if (t < T && b < B && a < A) {
            Y[t * MBA + pid_m * BA + b * A + a] = buf_out[b][rc];
        }
    }
}

// ZERO-RMW Clos-3 Backward WMMA Kernel:
// Keeps dB1[2], dB2[2], dB3[2] WMMA accumulator fragments in registers across
// all WMMA_GROUP_TILES=16 tiles, writing DB_part ONCE per CTA (16x less traffic!).
template <bool IS_REDUCE>
__global__ void clos3_v2_bwd_zerormw_wmma_kernel(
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
    const int64_t base_tile = (static_cast<int64_t>(GROUP_OFFSET) + pid_group) * WMMA_GROUP_TILES;

    __align__(32) __shared__ __half buf_x[16][WMMA_SLICE_STRIDE];   // 8.5 KiB
    __align__(32) __shared__ __half buf_y1t[16][WMMA_SLICE_STRIDE]; // 8.5 KiB
    __align__(32) __shared__ __half buf_y2[16][WMMA_SLICE_STRIDE];  // 8.5 KiB
    __align__(32) __shared__ __half buf_dy[16][WMMA_SLICE_STRIDE];  // 8.5 KiB
    __align__(32) __shared__ __half smem_w[WMMA_NUM_WARPS][256];    // 4.0 KiB
    __align__(32) __shared__ float smem_f[WMMA_NUM_WARPS][256];     // 8.0 KiB (Total = 46.0 KiB)

    // Register-resident weight-gradient accumulators across all 16 tiles (0 global RMW!)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> db1_acc[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> db2_acc[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> db3_acc[2];
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        wmma::fill_fragment(db1_acc[s], 0.0f);
        wmma::fill_fragment(db2_acc[s], 0.0f);
        wmma::fill_fragment(db3_acc[s], 0.0f);
    }

    for (int g = 0; g < WMMA_GROUP_TILES; ++g) {
        const int64_t tile_idx = base_tile + g;
        if (tile_idx >= TOTAL_TILES) break;
        const int64_t t0 = tile_idx * WMMA_BLOCK_T;

        #pragma unroll
        for (int idx = tid; idx < 4096; idx += WMMA_THREADS) {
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
            if (B < 16 || A < 16) {
                buf_y1t[b][rc] = __float2half_rn(0.0f);
                buf_y2[b][rc] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        // Recompute Fwd Stage 1
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * WMMA_NUM_WARPS;
            if (b < B) {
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
                    if (a_out < A) {
                        buf_y1t[a_out][t_loc * 16 + b] = ((t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // Recompute Fwd Stage 2
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * WMMA_NUM_WARPS;
            if (a < A) {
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
                    if (b_out < B) {
                        buf_y2[b_out][t_loc * 16 + a] = ((t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // Bwd Stage 3: accumulate dB3 in registers + compute dY2
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * WMMA_NUM_WARPS;
            if (b < B) {
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                    wmma::load_matrix_sync(a_frag, &buf_dy[b][0], 16);
                    wmma::load_matrix_sync(b_frag, &buf_y2[b][0], 16);
                    wmma::mma_sync(db3_acc[s], a_frag, b_frag, db3_acc[s]);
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
                        buf_y2[b][idx] = (a_in < A && (t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();

        // Permute dY2 -> dY2_t in buf_dy
        #pragma unroll
        for (int idx = tid; idx < 4096; idx += WMMA_THREADS) {
            int a = idx >> 8;
            int rc = idx & 255;
            int t_loc = rc >> 4;
            int b = rc & 15;
            buf_dy[a][rc] = (a < A && b < B && (t0 + t_loc) < T) ? buf_y2[b][t_loc * 16 + a] : __float2half_rn(0.0f);
        }
        __syncthreads();

        // Bwd Stage 2: accumulate dB2 in registers + compute dY1_t
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * WMMA_NUM_WARPS;
            if (a < A) {
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                    wmma::load_matrix_sync(a_frag, &buf_dy[a][0], 16);
                    wmma::load_matrix_sync(b_frag, &buf_y1t[a][0], 16);
                    wmma::mma_sync(db2_acc[s], a_frag, b_frag, db2_acc[s]);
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
                        buf_y1t[a][idx] = (b_in < B && (t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();

        // Permute dY1_t -> dY1 in buf_dy
        #pragma unroll
        for (int idx = tid; idx < 4096; idx += WMMA_THREADS) {
            int b = idx >> 8;
            int rc = idx & 255;
            int t_loc = rc >> 4;
            int a = rc & 15;
            buf_dy[b][rc] = (b < B && a < A && (t0 + t_loc) < T) ? buf_y1t[a][t_loc * 16 + b] : __float2half_rn(0.0f);
        }
        __syncthreads();

        // Bwd Stage 1: accumulate dB1 in registers + compute dX
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * WMMA_NUM_WARPS;
            if (b < B) {
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                    wmma::load_matrix_sync(a_frag, &buf_dy[b][0], 16);
                    wmma::load_matrix_sync(b_frag, &buf_x[b][0], 16);
                    wmma::mma_sync(db1_acc[s], a_frag, b_frag, db1_acc[s]);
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
                            float dxv = smem_f[warp_id][idx];
                            if constexpr (IS_REDUCE) {
                                DX[t * MBA + pid_m * BA + b * A + a_in] = dxv;
                            } else if (M == 1) {
                                DX[t * BA + b * A + a_in] = dxv;
                            } else {
                                atomicAdd(&DX[t * BA + b * A + a_in], dxv);
                            }
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }

    // Flush register-accumulated weight gradients ONCE to global DB_part!
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int b = warp_id + s * WMMA_NUM_WARPS;
        if (b < B) {
            wmma::store_matrix_sync(smem_f[warp_id], db3_acc[s], 16, wmma::mem_row_major);
            __syncwarp();
            float* dst3 = DB3_part + group_off_13 + b * A * A;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int ao = idx >> 4;
                int ai = idx & 15;
                if (ao < A && ai < A) dst3[ao * A + ai] = smem_f[warp_id][idx];
            }
            __syncwarp();

            wmma::store_matrix_sync(smem_f[warp_id], db1_acc[s], 16, wmma::mem_row_major);
            __syncwarp();
            float* dst1 = DB1_part + group_off_13 + b * A * A;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int ao = idx >> 4;
                int ai = idx & 15;
                if (ao < A && ai < A) dst1[ao * A + ai] = smem_f[warp_id][idx];
            }
            __syncwarp();
        }
        int a = warp_id + s * WMMA_NUM_WARPS;
        if (a < A) {
            wmma::store_matrix_sync(smem_f[warp_id], db2_acc[s], 16, wmma::mem_row_major);
            __syncwarp();
            float* dst2 = DB2_part + group_off_2 + a * B * B;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int bo = idx >> 4;
                int bi = idx & 15;
                if (bo < B && bi < B) dst2[bo * B + bi] = smem_f[warp_id][idx];
            }
            __syncwarp();
        }
    }
}

// Fused SwiGLU-FFN Forward WMMA Megakernel:
// Runs `gate_up(X)` + `silu(gate) * up` + `down(...)` keeping the entire 768-wide
// hidden activation completely inside SMEM (37.5 KiB)!
// Exact bit-identity between SAVE_GU=false (no-grad reversible fwd) and SAVE_GU=true!
template <bool SAVE_GU, typename OUT_T>
__global__ void ffn_swiglu_fwd_wmma_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ GU_B1,
    const __half* __restrict__ GU_B2,
    const __half* __restrict__ GU_B3,
    const __half* __restrict__ DN_B1,
    const __half* __restrict__ DN_B2,
    const __half* __restrict__ DN_B3,
    OUT_T* __restrict__ Y_out,
    __half* __restrict__ GU_save,
    int T, int MD, int B, int A
) {
    const int pid_t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t t0 = static_cast<int64_t>(pid_t) * WMMA_BLOCK_T;
    const int BA = B * A;
    const int H2 = 2 * MD * BA;
    const int BAA = B * A * A;
    const int ABB = A * B * B;

    __align__(32) __shared__ __half buf_x[16][WMMA_SLICE_STRIDE];    // 8.5 KiB: X
    __align__(32) __shared__ __half buf_gate[16][WMMA_SLICE_STRIDE]; // 8.5 KiB: gate_k -> act_k -> down_k
    __align__(32) __shared__ __half buf_up[16][WMMA_SLICE_STRIDE];   // 8.5 KiB: up_k / scratch
    __align__(32) __shared__ __half smem_w[WMMA_NUM_WARPS][256];     // 4.0 KiB
    __align__(32) __shared__ float smem_f[WMMA_NUM_WARPS][256];      // 8.0 KiB (Total = 37.5 KiB)

    // Load X once for all k = 0..MD-1
    #pragma unroll
    for (int idx = tid; idx < 4096; idx += WMMA_THREADS) {
        int b = idx >> 8;
        int rc = idx & 255;
        int t_loc = rc >> 4;
        int a = rc & 15;
        int64_t t = t0 + t_loc;
        buf_x[b][rc] = (t < T && b < B && a < A) ? X[t * BA + b * A + a] : __float2half_rn(0.0f);
    }
    __syncthreads();

    // Register accumulator for final output tile [16, 256] (16 floats/thread = 4096 floats!)
    float out_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) out_acc[i] = 0.0f;

    for (int k = 0; k < MD; ++k) {
        // 1) gate_k -> buf_gate (uses buf_up as scratch)
        clos3_map_smem_wmma(
            buf_x, buf_up, buf_gate, smem_w, smem_f,
            GU_B1 + k * BAA, GU_B2 + k * ABB, GU_B3 + k * BAA,
            t0, T, B, A, warp_id, lane, tid
        );
        // Save gate_k to register / optional GU_save before buf_gate is overwritten?
        // Keep gate_k in 16 half registers per thread while computing up_k into buf_up!
        __half g_reg[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int idx = tid + i * WMMA_THREADS;
            int b = idx >> 8;
            int rc = idx & 255;
            g_reg[i] = buf_gate[b][rc];
            if constexpr (SAVE_GU) {
                int t_loc = rc >> 4;
                int a = rc & 15;
                int64_t t = t0 + t_loc;
                if (t < T && b < B && a < A) {
                    GU_save[t * H2 + k * BA + b * A + a] = g_reg[i];
                }
            }
        }
        __syncthreads();

        // 2) up_k -> buf_up (uses buf_gate as scratch!)
        const int ku = MD + k;
        clos3_map_smem_wmma(
            buf_x, buf_gate, buf_up, smem_w, smem_f,
            GU_B1 + ku * BAA, GU_B2 + ku * ABB, GU_B3 + ku * BAA,
            t0, T, B, A, warp_id, lane, tid
        );

        // 3) SwiGLU act_k = silu(g_reg) * up_k -> buf_gate (and optional GU_save for up_k)
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int idx = tid + i * WMMA_THREADS;
            int b = idx >> 8;
            int rc = idx & 255;
            int t_loc = rc >> 4;
            int a = rc & 15;
            int64_t t = t0 + t_loc;
            __half uh = buf_up[b][rc];
            if constexpr (SAVE_GU) {
                if (t < T && b < B && a < A) {
                    GU_save[t * H2 + ku * BA + b * A + a] = uh;
                }
            }
            if (t < T && b < B && a < A) {
                float gf = __half2float(g_reg[i]);
                float uf = __half2float(uh);
                // Match canonical FP16 F.silu(gate) * up intermediate FP16 rounding
                float silu_h = __half2float(__float2half_rn(fast_silu(gf)));
                buf_gate[b][rc] = __float2half_rn(silu_h * uf);
            } else {
                buf_gate[b][rc] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        // 4) down_k(act_k): Stage 1 & 2 into buf_gate, Stage 3 accumulated in FP32 directly!
        // Stage 1: buf_gate -> buf_up (Y1_t)
        if (B < 16 || A < 16) {
            #pragma unroll
            for (int idx = tid; idx < 4096; idx += WMMA_THREADS) {
                buf_up[idx >> 8][idx & 255] = __float2half_rn(0.0f);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * WMMA_NUM_WARPS;
            if (b < B) {
                load_weight_tile_16x16(smem_w[warp_id], DN_B1 + k * BAA + b * A * A, A, A, lane);
                __syncwarp();
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, &buf_gate[b][0], 16);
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
                    if (a_out < A) {
                        buf_up[a_out][t_loc * 16 + b] = ((t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // Stage 2: buf_up -> buf_gate (Y2)
        if (B < 16 || A < 16) {
            #pragma unroll
            for (int idx = tid; idx < 4096; idx += WMMA_THREADS) {
                buf_gate[idx >> 8][idx & 255] = __float2half_rn(0.0f);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * WMMA_NUM_WARPS;
            if (a < A) {
                load_weight_tile_16x16(smem_w[warp_id], DN_B2 + k * ABB + a * B * B, B, B, lane);
                __syncwarp();
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, &buf_up[a][0], 16);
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
                    if (b_out < B) {
                        buf_gate[b_out][t_loc * 16 + a] = ((t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // Stage 3: buf_gate -> buf_up (Y3_k) -> add in FP32 to out_acc[0..15]
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * WMMA_NUM_WARPS;
            if (b < B) {
                load_weight_tile_16x16(smem_w[warp_id], DN_B3 + k * BAA + b * A * A, A, A, lane);
                __syncwarp();
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, &buf_gate[b][0], 16);
                wmma::load_matrix_sync(b_frag, smem_w[warp_id], 16);
                wmma::fill_fragment(c_frag, 0.0f);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int idx = lane + i * 32;
                    buf_up[b][idx] = __float2half_rn(smem_f[warp_id][idx]);
                }
                __syncwarp();
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int idx = tid + i * WMMA_THREADS;
            int b = idx >> 8;
            int rc = idx & 255;
            out_acc[i] += __half2float(buf_up[b][rc]);
        }
        __syncthreads();
    }

    // Write final FFN output ONCE!
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = tid + i * WMMA_THREADS;
        int b = idx >> 8;
        int rc = idx & 255;
        int t_loc = rc >> 4;
        int a = rc & 15;
        int64_t t = t0 + t_loc;
        if (t < T && b < B && a < A) {
            Y_out[t * BA + b * A + a] = from_f32<OUT_T>(out_acc[i]);
        }
    }
}

// Fused SwiGLU-FFN Backward Pass 1 (`down` bwd + `SwiGLU` bwd -> `d_gate_up` + `dB_down`):
// Zero-RMW register accumulation of dB_down[1..3] across WMMA_GROUP_TILES=16 tiles!
__global__ void ffn_swiglu_bwd_down_wmma_kernel(
    const __half* __restrict__ GU_save,
    const __half* __restrict__ DY,
    const __half* __restrict__ DN_B1,
    const __half* __restrict__ DN_B2,
    const __half* __restrict__ DN_B3,
    __half* __restrict__ DGU_out,
    float* __restrict__ DB1_part,
    float* __restrict__ DB2_part,
    float* __restrict__ DB3_part,
    int T, int GROUP_OFFSET, int TOTAL_TILES, int MD, int B, int A
) {
    const int pid_group = blockIdx.x;
    const int pid_k = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int BA = B * A;
    const int H2 = 2 * MD * BA;
    const int BAA = B * A * A;
    const int ABB = A * B * B;
    const int64_t group_off_13 = (static_cast<int64_t>(pid_group) * MD + pid_k) * BAA;
    const int64_t group_off_2 = (static_cast<int64_t>(pid_group) * MD + pid_k) * ABB;
    const int64_t base_tile = (static_cast<int64_t>(GROUP_OFFSET) + pid_group) * WMMA_GROUP_TILES;

    __align__(32) __shared__ __half buf_x[16][WMMA_SLICE_STRIDE];   // act_k
    __align__(32) __shared__ __half buf_y1t[16][WMMA_SLICE_STRIDE]; // Y1_t -> dY1_t
    __align__(32) __shared__ __half buf_y2[16][WMMA_SLICE_STRIDE];  // Y2 -> dY2
    __align__(32) __shared__ __half buf_dy[16][WMMA_SLICE_STRIDE];  // DY -> dY2_t -> dY1
    __align__(32) __shared__ __half smem_w[WMMA_NUM_WARPS][256];
    __align__(32) __shared__ float smem_f[WMMA_NUM_WARPS][256];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> db1_acc[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> db2_acc[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> db3_acc[2];
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        wmma::fill_fragment(db1_acc[s], 0.0f);
        wmma::fill_fragment(db2_acc[s], 0.0f);
        wmma::fill_fragment(db3_acc[s], 0.0f);
    }

    for (int g = 0; g < WMMA_GROUP_TILES; ++g) {
        const int64_t tile_idx = base_tile + g;
        if (tile_idx >= TOTAL_TILES) break;
        const int64_t t0 = tile_idx * WMMA_BLOCK_T;

        // Recompute act_k = silu(gate_k) * up_k on load into buf_x; load DY into buf_dy
        #pragma unroll
        for (int idx = tid; idx < 4096; idx += WMMA_THREADS) {
            int b = idx >> 8;
            int rc = idx & 255;
            int t_loc = rc >> 4;
            int a = rc & 15;
            int64_t t = t0 + t_loc;
            __half actv = __float2half_rn(0.0f);
            __half dyv = __float2half_rn(0.0f);
            if (t < T && b < B && a < A) {
                float gv = __half2float(GU_save[t * H2 + pid_k * BA + b * A + a]);
                float uv = __half2float(GU_save[t * H2 + (MD + pid_k) * BA + b * A + a]);
                float silu_h = __half2float(__float2half_rn(fast_silu(gv)));
                actv = __float2half_rn(silu_h * uv);
                dyv = DY[t * BA + b * A + a];
            }
            buf_x[b][rc] = actv;
            buf_dy[b][rc] = dyv;
            if (B < 16 || A < 16) {
                buf_y1t[b][rc] = __float2half_rn(0.0f);
                buf_y2[b][rc] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        // Fwd Stage 1
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * WMMA_NUM_WARPS;
            if (b < B) {
                load_weight_tile_16x16(smem_w[warp_id], DN_B1 + pid_k * BAA + b * A * A, A, A, lane);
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
                    if (a_out < A) {
                        buf_y1t[a_out][t_loc * 16 + b] = ((t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // Fwd Stage 2
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * WMMA_NUM_WARPS;
            if (a < A) {
                load_weight_tile_16x16(smem_w[warp_id], DN_B2 + pid_k * ABB + a * B * B, B, B, lane);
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
                    if (b_out < B) {
                        buf_y2[b_out][t_loc * 16 + a] = ((t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // Bwd Stage 3
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * WMMA_NUM_WARPS;
            if (b < B) {
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                    wmma::load_matrix_sync(a_frag, &buf_dy[b][0], 16);
                    wmma::load_matrix_sync(b_frag, &buf_y2[b][0], 16);
                    wmma::mma_sync(db3_acc[s], a_frag, b_frag, db3_acc[s]);
                }
                {
                    load_weight_tile_16x16(smem_w[warp_id], DN_B3 + pid_k * BAA + b * A * A, A, A, lane);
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
                        buf_y2[b][idx] = (a_in < A && (t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < 4096; idx += WMMA_THREADS) {
            int a = idx >> 8;
            int rc = idx & 255;
            int t_loc = rc >> 4;
            int b = rc & 15;
            buf_dy[a][rc] = (a < A && b < B && (t0 + t_loc) < T) ? buf_y2[b][t_loc * 16 + a] : __float2half_rn(0.0f);
        }
        __syncthreads();

        // Bwd Stage 2
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * WMMA_NUM_WARPS;
            if (a < A) {
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                    wmma::load_matrix_sync(a_frag, &buf_dy[a][0], 16);
                    wmma::load_matrix_sync(b_frag, &buf_y1t[a][0], 16);
                    wmma::mma_sync(db2_acc[s], a_frag, b_frag, db2_acc[s]);
                }
                {
                    load_weight_tile_16x16(smem_w[warp_id], DN_B2 + pid_k * ABB + a * B * B, B, B, lane);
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
                        buf_y1t[a][idx] = (b_in < B && (t0 + t_loc) < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < 4096; idx += WMMA_THREADS) {
            int b = idx >> 8;
            int rc = idx & 255;
            int t_loc = rc >> 4;
            int a = rc & 15;
            buf_dy[b][rc] = (b < B && a < A && (t0 + t_loc) < T) ? buf_y1t[a][t_loc * 16 + b] : __float2half_rn(0.0f);
        }
        __syncthreads();

        // Bwd Stage 1 + fused SwiGLU backward -> write DGU_out directly!
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * WMMA_NUM_WARPS;
            if (b < B) {
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                    wmma::load_matrix_sync(a_frag, &buf_dy[b][0], 16);
                    wmma::load_matrix_sync(b_frag, &buf_x[b][0], 16);
                    wmma::mma_sync(db1_acc[s], a_frag, b_frag, db1_acc[s]);
                }
                {
                    load_weight_tile_16x16(smem_w[warp_id], DN_B1 + pid_k * BAA + b * A * A, A, A, lane);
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
                            float d_act = smem_f[warp_id][idx];
                            int64_t off_g = t * H2 + pid_k * BA + b * A + a_in;
                            int64_t off_u = t * H2 + (MD + pid_k) * BA + b * A + a_in;
                            float gv = __half2float(GU_save[off_g]);
                            float uv = __half2float(GU_save[off_u]);
                            float sig = fast_sigmoid(gv);
                            float d_up = d_act * (gv * sig);
                            float d_gate = d_act * uv * sig * (1.0f + gv * (1.0f - sig));
                            DGU_out[off_g] = __float2half_rn(d_gate);
                            DGU_out[off_u] = __float2half_rn(d_up);
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }

    // Flush dB_down ONCE!
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int b = warp_id + s * WMMA_NUM_WARPS;
        if (b < B) {
            wmma::store_matrix_sync(smem_f[warp_id], db3_acc[s], 16, wmma::mem_row_major);
            __syncwarp();
            float* dst3 = DB3_part + group_off_13 + b * A * A;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int ao = idx >> 4;
                int ai = idx & 15;
                if (ao < A && ai < A) dst3[ao * A + ai] = smem_f[warp_id][idx];
            }
            __syncwarp();

            wmma::store_matrix_sync(smem_f[warp_id], db1_acc[s], 16, wmma::mem_row_major);
            __syncwarp();
            float* dst1 = DB1_part + group_off_13 + b * A * A;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int ao = idx >> 4;
                int ai = idx & 15;
                if (ao < A && ai < A) dst1[ao * A + ai] = smem_f[warp_id][idx];
            }
            __syncwarp();
        }
        int a = warp_id + s * WMMA_NUM_WARPS;
        if (a < A) {
            wmma::store_matrix_sync(smem_f[warp_id], db2_acc[s], 16, wmma::mem_row_major);
            __syncwarp();
            float* dst2 = DB2_part + group_off_2 + a * B * B;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int bo = idx >> 4;
                int bi = idx & 15;
                if (bo < B && bi < B) dst2[bo * B + bi] = smem_f[warp_id][idx];
            }
            __syncwarp();
        }
    }
}

// ============================================================================
// V2 UPGRADE 1: Direct-L1 Col-Major 2-CTA/SM Clos-3 & SwiGLU-FFN WMMA V3
// Specialized for A==16 && B==16 (32B-aligned pointers -> 25.0 KiB SMEM,
// 2 CTAs/SM = 50% T4 occ, 0 bank conflicts, 0 SMEM weight copies, 0 separate
// transpose passes, direct atomicAdd dB flush!). Falls back to V1 generic
// kernels whenever A != 16 || B != 16 or pointers are not 32B-aligned.
// ============================================================================

template <typename Use, typename Layout>
__device__ __forceinline__ void load_tok_tile_16x16(
    wmma::fragment<Use, 16, 16, 16, __half, Layout>& frag,
    const __half* __restrict__ base_ptr,
    int ldm, int64_t t0, int T, bool full_tile,
    __half* __restrict__ warp_scratch, int lane
) {
    if (full_tile) {
        wmma::load_matrix_sync(frag, base_ptr, ldm);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            int t_loc = idx >> 4;
            int col = idx & 15;
            warp_scratch[idx] = ((t0 + t_loc) < T)
                ? base_ptr[static_cast<int64_t>(t_loc) * ldm + col]
                : __float2half_rn(0.0f);
        }
        __syncwarp();
        wmma::load_matrix_sync(frag, warp_scratch, 16);
        __syncwarp();
    }
}

__global__ void __launch_bounds__(WMMA_THREADS, 2)
clos3_v3_fwd_expand_16x16_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ B1,
    const __half* __restrict__ B2,
    const __half* __restrict__ B3,
    __half* __restrict__ Y,
    int T, int M
) {
    const int pid_t = blockIdx.x;
    const int pid_m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t t0 = static_cast<int64_t>(pid_t) * 16;
    const bool full_tile = (t0 + 16 <= T);
    const int M256 = M * 256;
    const __half* B1_m = B1 + static_cast<int64_t>(pid_m) * 4096;
    const __half* B2_m = B2 + static_cast<int64_t>(pid_m) * 4096;
    const __half* B3_m = B3 + static_cast<int64_t>(pid_m) * 4096;

    __align__(32) __shared__ __half buf_y1t[16][WMMA_SLICE_STRIDE]; // 8.5 KiB (col_major: [a][b*16+t])
    __align__(32) __shared__ __half buf_y2[16][WMMA_SLICE_STRIDE];  // 8.5 KiB (col_major: [b][a*16+t])
    __align__(32) __shared__ float smem_f[WMMA_NUM_WARPS][256];     // 8.0 KiB (Total = 25.0 KiB -> 2 CTAs/SM!)
    __half* warp_scratch = reinterpret_cast<__half*>(smem_f[warp_id]);

    // Stage 1: X[b] (direct L1) @ B1[b]^T (direct L1) -> col-major buf_y1t[a_out][b*16 + t_loc]
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int b = warp_id + s * 8;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        load_tok_tile_16x16(a_frag, X + t0 * 256 + b * 16, 256, t0, T, full_tile, warp_scratch, lane);
        wmma::load_matrix_sync(b_frag, B1_m + b * 256, 16);
        wmma::fill_fragment(c_frag, 0.0f);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            int a_out = idx >> 4;
            int t_loc = idx & 15;
            buf_y1t[a_out][b * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
        }
        __syncwarp();
    }
    __syncthreads();

    // Stage 2: buf_y1t[a] (col_major) @ B2[a]^T (direct L1) -> col-major buf_y2[b_out][a*16 + t_loc]
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int a = warp_id + s * 8;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::load_matrix_sync(a_frag, &buf_y1t[a][0], 16);
        wmma::load_matrix_sync(b_frag, B2_m + a * 256, 16);
        wmma::fill_fragment(c_frag, 0.0f);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            int b_out = idx >> 4;
            int t_loc = idx & 15;
            buf_y2[b_out][a * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
        }
        __syncwarp();
    }
    __syncthreads();

    // Stage 3: buf_y2[b] (col_major) @ B3[b]^T (direct L1) -> coalesced global Y write
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int b = warp_id + s * 8;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::load_matrix_sync(a_frag, &buf_y2[b][0], 16);
        wmma::load_matrix_sync(b_frag, B3_m + b * 256, 16);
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
            if (full_tile || t < T) {
                Y[t * M256 + pid_m * 256 + b * 16 + a_out] = __float2half_rn(smem_f[warp_id][idx]);
            }
        }
        __syncwarp();
    }
}

template <bool IS_REDUCE, bool DX_FP16>
__global__ void __launch_bounds__(WMMA_THREADS, 2)
clos3_v3_bwd_zerormw_16x16_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ DY,
    const __half* __restrict__ B1,
    const __half* __restrict__ B2,
    const __half* __restrict__ B3,
    void* __restrict__ DX_raw,
    float* __restrict__ DB1_out,
    float* __restrict__ DB2_out,
    float* __restrict__ DB3_out,
    int T, int TOTAL_TILES, int M
) {
    const int pid_group = blockIdx.x;
    const int pid_m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int M256 = M * 256;
    const int X_ldm = IS_REDUCE ? M256 : 256;
    const int DY_ldm = IS_REDUCE ? 256 : M256;
    const int X_moff = IS_REDUCE ? (pid_m * 256) : 0;
    const int DY_moff = IS_REDUCE ? 0 : (pid_m * 256);
    const int64_t m_off4096 = static_cast<int64_t>(pid_m) * 4096;
    const __half* B1_m = B1 + m_off4096;
    const __half* B2_m = B2 + m_off4096;
    const __half* B3_m = B3 + m_off4096;
    const int64_t base_tile = static_cast<int64_t>(pid_group) * WMMA_GROUP_TILES;

    __align__(32) __shared__ __half buf_y1t[16][WMMA_SLICE_STRIDE]; // 8.5 KiB
    __align__(32) __shared__ __half buf_y2[16][WMMA_SLICE_STRIDE];  // 8.5 KiB
    __align__(32) __shared__ float smem_f[WMMA_NUM_WARPS][256];     // 8.0 KiB (Total = 25.0 KiB -> 2 CTAs/SM!)
    __half* warp_scratch = reinterpret_cast<__half*>(smem_f[warp_id]);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> db1_acc[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> db2_acc[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> db3_acc[2];
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        wmma::fill_fragment(db1_acc[s], 0.0f);
        wmma::fill_fragment(db2_acc[s], 0.0f);
        wmma::fill_fragment(db3_acc[s], 0.0f);
    }

    for (int g = 0; g < WMMA_GROUP_TILES; ++g) {
        const int64_t tile_idx = base_tile + g;
        if (tile_idx >= TOTAL_TILES) break;
        const int64_t t0 = tile_idx * 16;
        const bool full_tile = (t0 + 16 <= T);

        // Recompute Fwd Stage 1: X[b] @ B1[b]^T -> buf_y1t[a_out][b*16 + t_loc]
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            load_tok_tile_16x16(a_frag, X + t0 * X_ldm + X_moff + b * 16, X_ldm, t0, T, full_tile, warp_scratch, lane);
            wmma::load_matrix_sync(b_frag, B1_m + b * 256, 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int a_out = idx >> 4;
                int t_loc = idx & 15;
                buf_y1t[a_out][b * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                    ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            }
            __syncwarp();
        }
        __syncthreads();

        // Recompute Fwd Stage 2: buf_y1t[a] @ B2[a]^T -> buf_y2[b_out][a*16 + t_loc]
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, &buf_y1t[a][0], 16);
            wmma::load_matrix_sync(b_frag, B2_m + a * 256, 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int b_out = idx >> 4;
                int t_loc = idx & 15;
                buf_y2[b_out][a * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                    ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            }
            __syncwarp();
        }
        __syncthreads();

        // Bwd Stage 3a: db3_acc += DY[b]^T @ Y2[b] (reads buf_y2[b], does not modify buf_y2!)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            load_tok_tile_16x16(a_frag, DY + t0 * DY_ldm + DY_moff + b * 16, DY_ldm, t0, T, full_tile, warp_scratch, lane);
            wmma::load_matrix_sync(b_frag, &buf_y2[b][0], 16);
            wmma::mma_sync(db3_acc[s], a_frag, b_frag, db3_acc[s]);
        }
        __syncthreads();

        // Bwd Stage 3b: dY2[b] = DY[b] @ B3[b] -> directly transposed into buf_y2[a_in][b*16 + t_loc]!
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            load_tok_tile_16x16(a_frag, DY + t0 * DY_ldm + DY_moff + b * 16, DY_ldm, t0, T, full_tile, warp_scratch, lane);
            wmma::load_matrix_sync(b_frag, B3_m + b * 256, 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int a_in = idx >> 4;
                int t_loc = idx & 15;
                buf_y2[a_in][b * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                    ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            }
            __syncwarp();
        }
        __syncthreads();

        // Bwd Stage 2a: db2_acc += dY2_t[a]^T @ Y1_t[a]
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &buf_y2[a][0], 16);
            wmma::load_matrix_sync(b_frag, &buf_y1t[a][0], 16);
            wmma::mma_sync(db2_acc[s], a_frag, b_frag, db2_acc[s]);
        }
        __syncthreads();

        // Bwd Stage 2b: dY1_t[a] = dY2_t[a] @ B2[a] -> directly transposed into buf_y1t[b_in][a*16 + t_loc]!
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, &buf_y2[a][0], 16);
            wmma::load_matrix_sync(b_frag, B2_m + a * 256, 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int b_in = idx >> 4;
                int t_loc = idx & 15;
                buf_y1t[b_in][a * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                    ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            }
            __syncwarp();
        }
        __syncthreads();

        // Bwd Stage 1: db1_acc += dY1[b]^T @ X[b] AND dX[b] = dY1[b] @ B1[b]
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * 8;
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                wmma::load_matrix_sync(a_frag, &buf_y1t[b][0], 16);
                load_tok_tile_16x16(b_frag, X + t0 * X_ldm + X_moff + b * 16, X_ldm, t0, T, full_tile, warp_scratch, lane);
                wmma::mma_sync(db1_acc[s], a_frag, b_frag, db1_acc[s]);
            }
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, &buf_y1t[b][0], 16);
                wmma::load_matrix_sync(b_frag, B1_m + b * 256, 16);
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
                    if (full_tile || t < T) {
                        float dxv = smem_f[warp_id][idx];
                        if constexpr (DX_FP16) {
                            reinterpret_cast<__half*>(DX_raw)[t * X_ldm + X_moff + b * 16 + a_in] = __float2half_rn(dxv);
                        } else if constexpr (IS_REDUCE) {
                            reinterpret_cast<float*>(DX_raw)[t * M256 + pid_m * 256 + b * 16 + a_in] = dxv;
                        } else if (M == 1) {
                            reinterpret_cast<float*>(DX_raw)[t * 256 + b * 16 + a_in] = dxv;
                        } else {
                            atomicAdd(&reinterpret_cast<float*>(DX_raw)[t * 256 + b * 16 + a_in], dxv);
                        }
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    // Flush register-accumulated weight gradients ONCE directly via atomicAdd (eliminates 72 .sum(0) launches!)
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int slice = warp_id + s * 8;
        wmma::store_matrix_sync(smem_f[warp_id], db3_acc[s], 16, wmma::mem_row_major);
        __syncwarp();
        float* dst3 = DB3_out + m_off4096 + slice * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            atomicAdd(&dst3[idx], smem_f[warp_id][idx]);
        }
        __syncwarp();

        wmma::store_matrix_sync(smem_f[warp_id], db1_acc[s], 16, wmma::mem_row_major);
        __syncwarp();
        float* dst1 = DB1_out + m_off4096 + slice * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            atomicAdd(&dst1[idx], smem_f[warp_id][idx]);
        }
        __syncwarp();

        wmma::store_matrix_sync(smem_f[warp_id], db2_acc[s], 16, wmma::mem_row_major);
        __syncwarp();
        float* dst2 = DB2_out + m_off4096 + slice * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            atomicAdd(&dst2[idx], smem_f[warp_id][idx]);
        }
        __syncwarp();
    }
}

template <bool SAVE_GU, typename OUT_T>
__global__ void __launch_bounds__(WMMA_THREADS, 2)
ffn_swiglu_v3_fwd_16x16_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ GU_B1,
    const __half* __restrict__ GU_B2,
    const __half* __restrict__ GU_B3,
    const __half* __restrict__ DN_B1,
    const __half* __restrict__ DN_B2,
    const __half* __restrict__ DN_B3,
    OUT_T* __restrict__ Y_out,
    __half* __restrict__ GU_save,
    int T, int MD
) {
    const int pid_t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t t0 = static_cast<int64_t>(pid_t) * 16;
    const bool full_tile = (t0 + 16 <= T);
    const int H2 = 2 * MD * 256;

    __align__(32) __shared__ __half buf_a[16][WMMA_SLICE_STRIDE]; // 8.5 KiB (col_major)
    __align__(32) __shared__ __half buf_b[16][WMMA_SLICE_STRIDE]; // 8.5 KiB (col_major)
    __align__(32) __shared__ float smem_f[WMMA_NUM_WARPS][256];   // 8.0 KiB (Total = 25.0 KiB -> 2 CTAs/SM!)
    __half* warp_scratch = reinterpret_cast<__half*>(smem_f[warp_id]);

    float out_acc[2][8];
    #pragma unroll
    for (int s = 0; s < 2; ++s)
        #pragma unroll
        for (int i = 0; i < 8; ++i) out_acc[s][i] = 0.0f;

    for (int k = 0; k < MD; ++k) {
        const int64_t off_g = static_cast<int64_t>(k) * 4096;
        const int64_t off_u = static_cast<int64_t>(MD + k) * 4096;

        // 1) gate_k Stage 1: X -> buf_a
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            load_tok_tile_16x16(a_frag, X + t0 * 256 + b * 16, 256, t0, T, full_tile, warp_scratch, lane);
            wmma::load_matrix_sync(b_frag, GU_B1 + off_g + b * 256, 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int a_out = idx >> 4;
                int t_loc = idx & 15;
                buf_a[a_out][b * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                    ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            }
            __syncwarp();
        }
        __syncthreads();

        // 1b) gate_k Stage 2: buf_a -> buf_b
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, &buf_a[a][0], 16);
            wmma::load_matrix_sync(b_frag, GU_B2 + off_g + a * 256, 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int b_out = idx >> 4;
                int t_loc = idx & 15;
                buf_b[b_out][a * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                    ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            }
            __syncwarp();
        }
        __syncthreads();

        // 1c) gate_k Stage 3 -> registers g_reg[2][8] (no SMEM write!) + 2a) up_k Stage 1: X -> buf_a
        __half g_reg[2][8];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * 8;
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, &buf_b[b][0], 16);
                wmma::load_matrix_sync(b_frag, GU_B3 + off_g + b * 256, 16);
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
                    __half gv = (full_tile || t < T) ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                    g_reg[s][i] = gv;
                    if constexpr (SAVE_GU) {
                        if (full_tile || t < T) GU_save[t * H2 + k * 256 + b * 16 + a_out] = gv;
                    }
                }
                __syncwarp();
            }
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                load_tok_tile_16x16(a_frag, X + t0 * 256 + b * 16, 256, t0, T, full_tile, warp_scratch, lane);
                wmma::load_matrix_sync(b_frag, GU_B1 + off_u + b * 256, 16);
                wmma::fill_fragment(c_frag, 0.0f);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
                __syncwarp();
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int idx = lane + i * 32;
                    int a_out = idx >> 4;
                    int t_loc = idx & 15;
                    buf_a[a_out][b * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                        ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // 2b) up_k Stage 2: buf_a -> buf_b
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, &buf_a[a][0], 16);
            wmma::load_matrix_sync(b_frag, GU_B2 + off_u + a * 256, 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int b_out = idx >> 4;
                int t_loc = idx & 15;
                buf_b[b_out][a * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                    ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            }
            __syncwarp();
        }
        __syncthreads();

        // 2c + 3 + 4a) Fused up_k Stage 3 + SwiGLU + down_k Stage 1: buf_b -> buf_a (0 intermediate SMEM!)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * 8;
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, &buf_b[b][0], 16);
                wmma::load_matrix_sync(b_frag, GU_B3 + off_u + b * 256, 16);
                wmma::fill_fragment(c_frag, 0.0f);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
                __syncwarp();
            }
            __half act_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int t_loc = idx >> 4;
                int a_out = idx & 15;
                int64_t t = t0 + t_loc;
                if (full_tile || t < T) {
                    __half uh = __float2half_rn(smem_f[warp_id][idx]);
                    if constexpr (SAVE_GU) {
                        GU_save[t * H2 + (MD + k) * 256 + b * 16 + a_out] = uh;
                    }
                    float gf = __half2float(g_reg[s][i]);
                    float silu_h = __half2float(__float2half_rn(fast_silu(gf)));
                    act_reg[i] = __float2half_rn(silu_h * __half2float(uh));
                } else {
                    act_reg[i] = __float2half_rn(0.0f);
                }
            }
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) warp_scratch[lane + i * 32] = act_reg[i];
            __syncwarp();
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, warp_scratch, 16);
                wmma::load_matrix_sync(b_frag, DN_B1 + off_g + b * 256, 16);
                wmma::fill_fragment(c_frag, 0.0f);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
                __syncwarp();
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int idx = lane + i * 32;
                    int a_out = idx >> 4;
                    int t_loc = idx & 15;
                    buf_a[a_out][b * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                        ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // 4b) down_k Stage 2: buf_a -> buf_b
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, &buf_a[a][0], 16);
            wmma::load_matrix_sync(b_frag, DN_B2 + off_g + a * 256, 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int b_out = idx >> 4;
                int t_loc = idx & 15;
                buf_b[b_out][a * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                    ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            }
            __syncwarp();
        }
        __syncthreads();

        // 4c) down_k Stage 3: buf_b -> accumulate directly into out_acc[2][8] (exact FP16-rounded sum!)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, &buf_b[b][0], 16);
            wmma::load_matrix_sync(b_frag, DN_B3 + off_g + b * 256, 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                out_acc[s][i] += __half2float(__float2half_rn(smem_f[warp_id][idx]));
            }
            __syncwarp();
        }
    }

    // Write final FFN output ONCE (coalesced 16-elem sectors!)
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int b = warp_id + s * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = lane + i * 32;
            int t_loc = idx >> 4;
            int a_out = idx & 15;
            int64_t t = t0 + t_loc;
            if (full_tile || t < T) {
                Y_out[t * 256 + b * 16 + a_out] = from_f32<OUT_T>(out_acc[s][i]);
            }
        }
    }
}

__global__ void __launch_bounds__(WMMA_THREADS, 2)
ffn_swiglu_v3_bwd_down_16x16_kernel(
    const __half* __restrict__ GU_save,
    const __half* __restrict__ DY,
    const __half* __restrict__ DN_B1,
    const __half* __restrict__ DN_B2,
    const __half* __restrict__ DN_B3,
    __half* __restrict__ DGU_out,
    float* __restrict__ DB1_out,
    float* __restrict__ DB2_out,
    float* __restrict__ DB3_out,
    int T, int TOTAL_TILES, int MD
) {
    const int pid_group = blockIdx.x;
    const int pid_k = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int H2 = 2 * MD * 256;
    const int64_t k_off4096 = static_cast<int64_t>(pid_k) * 4096;
    const __half* B1_k = DN_B1 + k_off4096;
    const __half* B2_k = DN_B2 + k_off4096;
    const __half* B3_k = DN_B3 + k_off4096;
    const int64_t base_tile = static_cast<int64_t>(pid_group) * WMMA_GROUP_TILES;

    __align__(32) __shared__ __half buf_y1t[16][WMMA_SLICE_STRIDE]; // 8.5 KiB
    __align__(32) __shared__ __half buf_y2[16][WMMA_SLICE_STRIDE];  // 8.5 KiB
    __align__(32) __shared__ float smem_f[WMMA_NUM_WARPS][256];     // 8.0 KiB (Total = 25.0 KiB -> 2 CTAs/SM!)
    __half* warp_scratch = reinterpret_cast<__half*>(smem_f[warp_id]);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> db1_acc[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> db2_acc[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> db3_acc[2];
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        wmma::fill_fragment(db1_acc[s], 0.0f);
        wmma::fill_fragment(db2_acc[s], 0.0f);
        wmma::fill_fragment(db3_acc[s], 0.0f);
    }

    for (int g = 0; g < WMMA_GROUP_TILES; ++g) {
        const int64_t tile_idx = base_tile + g;
        if (tile_idx >= TOTAL_TILES) break;
        const int64_t t0 = tile_idx * 16;
        const bool full_tile = (t0 + 16 <= T);

        // Fwd Stage 1: recompute act_k[b] in warp_scratch -> buf_y1t[a_out][b*16 + t_loc]
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int t_loc = idx >> 4;
                int a_in = idx & 15;
                int64_t t = t0 + t_loc;
                __half actv = __float2half_rn(0.0f);
                if (full_tile || t < T) {
                    float gv = __half2float(GU_save[t * H2 + pid_k * 256 + b * 16 + a_in]);
                    float uv = __half2float(GU_save[t * H2 + (MD + pid_k) * 256 + b * 16 + a_in]);
                    float silu_h = __half2float(__float2half_rn(fast_silu(gv)));
                    actv = __float2half_rn(silu_h * uv);
                }
                warp_scratch[idx] = actv;
            }
            __syncwarp();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, warp_scratch, 16);
            wmma::load_matrix_sync(b_frag, B1_k + b * 256, 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int a_out = idx >> 4;
                int t_loc = idx & 15;
                buf_y1t[a_out][b * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                    ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            }
            __syncwarp();
        }
        __syncthreads();

        // Fwd Stage 2: buf_y1t -> buf_y2
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, &buf_y1t[a][0], 16);
            wmma::load_matrix_sync(b_frag, B2_k + a * 256, 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int b_out = idx >> 4;
                int t_loc = idx & 15;
                buf_y2[b_out][a * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                    ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            }
            __syncwarp();
        }
        __syncthreads();

        // Bwd Stage 3a: db3_acc += DY[b]^T @ Y2[b]
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            load_tok_tile_16x16(a_frag, DY + t0 * 256 + b * 16, 256, t0, T, full_tile, warp_scratch, lane);
            wmma::load_matrix_sync(b_frag, &buf_y2[b][0], 16);
            wmma::mma_sync(db3_acc[s], a_frag, b_frag, db3_acc[s]);
        }
        __syncthreads();

        // Bwd Stage 3b: dY2[b] = DY[b] @ B3[b] -> buf_y2[a_in][b*16 + t_loc]
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            load_tok_tile_16x16(a_frag, DY + t0 * 256 + b * 16, 256, t0, T, full_tile, warp_scratch, lane);
            wmma::load_matrix_sync(b_frag, B3_k + b * 256, 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int a_in = idx >> 4;
                int t_loc = idx & 15;
                buf_y2[a_in][b * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                    ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            }
            __syncwarp();
        }
        __syncthreads();

        // Bwd Stage 2a: db2_acc += dY2_t[a]^T @ Y1_t[a]
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &buf_y2[a][0], 16);
            wmma::load_matrix_sync(b_frag, &buf_y1t[a][0], 16);
            wmma::mma_sync(db2_acc[s], a_frag, b_frag, db2_acc[s]);
        }
        __syncthreads();

        // Bwd Stage 2b: dY1_t[a] = dY2_t[a] @ B2[a] -> buf_y1t[b_in][a*16 + t_loc]
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int a = warp_id + s * 8;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(a_frag, &buf_y2[a][0], 16);
            wmma::load_matrix_sync(b_frag, B2_k + a * 256, 16);
            wmma::fill_fragment(c_frag, 0.0f);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            wmma::store_matrix_sync(smem_f[warp_id], c_frag, 16, wmma::mem_col_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int b_in = idx >> 4;
                int t_loc = idx & 15;
                buf_y1t[b_in][a * 16 + t_loc] = (full_tile || (t0 + t_loc) < T)
                    ? __float2half_rn(smem_f[warp_id][idx]) : __float2half_rn(0.0f);
            }
            __syncwarp();
        }
        __syncthreads();

        // Bwd Stage 1 + fused SwiGLU backward (single GU_save read into __half2 gu_reg[8]!)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int b = warp_id + s * 8;
            __half2 gu_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = lane + i * 32;
                int t_loc = idx >> 4;
                int a_in = idx & 15;
                int64_t t = t0 + t_loc;
                __half gh = __float2half_rn(0.0f), uh = __float2half_rn(0.0f), actv = __float2half_rn(0.0f);
                if (full_tile || t < T) {
                    gh = GU_save[t * H2 + pid_k * 256 + b * 16 + a_in];
                    uh = GU_save[t * H2 + (MD + pid_k) * 256 + b * 16 + a_in];
                    float silu_h = __half2float(__float2half_rn(fast_silu(__half2float(gh))));
                    actv = __float2half_rn(silu_h * __half2float(uh));
                }
                gu_reg[i] = __halves2half2(gh, uh);
                warp_scratch[idx] = actv;
            }
            __syncwarp();
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                wmma::load_matrix_sync(a_frag, &buf_y1t[b][0], 16);
                wmma::load_matrix_sync(b_frag, warp_scratch, 16);
                wmma::mma_sync(db1_acc[s], a_frag, b_frag, db1_acc[s]);
            }
            __syncwarp();
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::load_matrix_sync(a_frag, &buf_y1t[b][0], 16);
                wmma::load_matrix_sync(b_frag, B1_k + b * 256, 16);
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
                    if (full_tile || t < T) {
                        float d_act = smem_f[warp_id][idx];
                        float gv = __low2float(gu_reg[i]);
                        float uv = __high2float(gu_reg[i]);
                        float sig = fast_sigmoid(gv);
                        float d_up = d_act * (gv * sig);
                        float d_gate = d_act * uv * sig * (1.0f + gv * (1.0f - sig));
                        DGU_out[t * H2 + pid_k * 256 + b * 16 + a_in] = __float2half_rn(d_gate);
                        DGU_out[t * H2 + (MD + pid_k) * 256 + b * 16 + a_in] = __float2half_rn(d_up);
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    // Flush dB_down ONCE directly via atomicAdd!
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int slice = warp_id + s * 8;
        wmma::store_matrix_sync(smem_f[warp_id], db3_acc[s], 16, wmma::mem_row_major);
        __syncwarp();
        float* dst3 = DB3_out + k_off4096 + slice * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) atomicAdd(&dst3[lane + i * 32], smem_f[warp_id][lane + i * 32]);
        __syncwarp();

        wmma::store_matrix_sync(smem_f[warp_id], db1_acc[s], 16, wmma::mem_row_major);
        __syncwarp();
        float* dst1 = DB1_out + k_off4096 + slice * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) atomicAdd(&dst1[lane + i * 32], smem_f[warp_id][lane + i * 32]);
        __syncwarp();

        wmma::store_matrix_sync(smem_f[warp_id], db2_acc[s], 16, wmma::mem_row_major);
        __syncwarp();
        float* dst2 = DB2_out + k_off4096 + slice * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) atomicAdd(&dst2[lane + i * 32], smem_f[warp_id][lane + i * 32]);
        __syncwarp();
    }
}

// ============================================================================
// MODULE C: Fused Mixer Pre Megakernel (v0 + RoPE + ConjunctiveShortConv x2 +
//           SignedLinearShortConv + F.normalize + _soft_ball + delta_lag_keys)
// Static SMEM (D=64): 9.2 KiB fwd (100% occ!), 36.4 KiB bwd, 0 local spills.
// ============================================================================

template <typename T, int D>
__global__ void mixer_pre_fwd_kernel(
    const T* __restrict__ QKV,          // [B, N, 3 * H * D]
    const T* __restrict__ V0,           // [B, N, H * D] or nullptr
    const float* __restrict__ V0_LOGIT, // [H] or nullptr
    const float* __restrict__ COS,      // [max_len, D/2]
    const float* __restrict__ SIN,      // [max_len, D/2]
    const float* __restrict__ Q_WA,     // [H * D, 4]
    const float* __restrict__ Q_WB,
    const float* __restrict__ Q_WC,
    const float* __restrict__ Q_M2,     // [H * D]
    const float* __restrict__ Q_M3,
    const float* __restrict__ K_WA,
    const float* __restrict__ K_WB,
    const float* __restrict__ K_WC,
    const float* __restrict__ K_M2,
    const float* __restrict__ K_M3,
    const float* __restrict__ V_W,      // [H * D, 4]
    float* __restrict__ Q_WIN,          // [BH, N, D]
    float* __restrict__ K_WIN,          // [BH, N, D]
    float* __restrict__ V_WIN,          // [BH, N, D]
    float* __restrict__ Q_DELTA,        // [BH, N, D]
    float* __restrict__ K_DELTA,        // [BH, N, D]
    float* __restrict__ V_DELTA,        // [BH, N, D]
    int B_sz, int H, int N, bool has_v0, bool delta_lag_keys
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    constexpr int TILE_T = 32;
    constexpr int DP = D + 1;
    constexpr int ROWS_PER_STEP = 256 / D;  // 4 for D=64, 8 for D=32
    constexpr int SUB_WARPS = D / 32;       // 2 for D=64, 1 for D=32

    const int bh = blockIdx.x;
    const int b_idx = bh / H;
    const int h_idx = bh % H;
    const int t0 = blockIdx.y * TILE_T;
    const int tid = threadIdx.x;
    const int r_loc = tid / D;
    const int c = tid % D;
    const int lane = tid & 31;
    const int sub_w = c >> 5;
    const int dim = H * D;
    const int ch = h_idx * D + c;
    const int64_t bh_nd = static_cast<int64_t>(bh) * N * D;
    const int64_t b_qkv = static_cast<int64_t>(b_idx) * N * (3 * dim);
    const int64_t b_v0 = static_cast<int64_t>(b_idx) * N * dim;

    __shared__ float tile_x[TILE_T + 3][DP];  // 9.1 KiB for D=64
    __shared__ float red_s[ROWS_PER_STEP][2];

    // ---- PASS 1: Q (RoPE -> Q_WIN, ConjunctiveShortConv + F.normalize -> Q_DELTA) ----
    {
        for (int idx = tid; idx < (TILE_T + 3) * D; idx += 256) {
            int r = idx / D;
            int cc = idx % D;
            int t = t0 - 3 + r;
            float val = (t >= 0 && t < N)
                ? to_f32<T>(QKV[b_qkv + static_cast<int64_t>(t) * (3 * dim) + h_idx * D + cc])
                : 0.0f;
            tile_x[r][cc] = val;
        }
        __syncthreads();

        const float wa0 = Q_WA[ch * 4 + 0], wa1 = Q_WA[ch * 4 + 1], wa2 = Q_WA[ch * 4 + 2], wa3 = Q_WA[ch * 4 + 3];
        const float wb0 = Q_WB[ch * 4 + 0], wb1 = Q_WB[ch * 4 + 1], wb2 = Q_WB[ch * 4 + 2], wb3 = Q_WB[ch * 4 + 3];
        const float wc0 = Q_WC[ch * 4 + 0], wc1 = Q_WC[ch * 4 + 1], wc2 = Q_WC[ch * 4 + 2], wc3 = Q_WC[ch * 4 + 3];
        const float m2 = Q_M2[ch], m3 = Q_M3[ch];

        for (int step = 0; step < TILE_T; step += ROWS_PER_STEP) {
            int tr = step + r_loc;
            int t = t0 + tr;
            float x0 = tile_x[tr + 0][c];
            float x1 = tile_x[tr + 1][c];
            float x2 = tile_x[tr + 2][c];
            float x3 = tile_x[tr + 3][c];

            // RoPE via adjacent-lane shuffle (all 32 lanes participate!)
            float pair_x = __shfl_xor_sync(0xffffffffu, x3, 1);
            if (t < N) {
                int half_c = c >> 1;
                float cc = COS[static_cast<int64_t>(t) * (D / 2) + half_c];
                float ss = SIN[static_cast<int64_t>(t) * (D / 2) + half_c];
                float rot = ((c & 1) == 0) ? (x3 * cc - pair_x * ss) : (pair_x * ss + x3 * cc);
                Q_WIN[bh_nd + static_cast<int64_t>(t) * D + c] = rot;
            }

            float a = wa0 * x0 + wa1 * x1 + wa2 * x2 + wa3 * x3;
            float b = tanhf(wb0 * x0 + wb1 * x1 + wb2 * x2 + wb3 * x3);
            float ct = tanhf(wc0 * x0 + wc1 * x1 + wc2 * x2 + wc3 * x3);
            float ab = a * b;
            float y = (t < N) ? (a + m2 * ab + m3 * (ab * ct)) : 0.0f;

            float sum_sq;
            if constexpr (SUB_WARPS == 2) {
                float ws = warp_reduce_sum(y * y);
                if (lane == 0) red_s[r_loc][sub_w] = ws;
                __syncthreads();
                sum_sq = red_s[r_loc][0] + red_s[r_loc][1];
                __syncthreads();
            } else {
                sum_sq = warp_allreduce_sum(y * y);
            }
            if (t < N) {
                float inv_n = 1.0f / fmaxf(sqrtf(sum_sq), 1e-6f);
                Q_DELTA[bh_nd + static_cast<int64_t>(t) * D + c] = y * inv_n;
            }
        }
        __syncthreads();
    }

    // ---- PASS 2: K (RoPE -> K_WIN, ConjunctiveShortConv + F.normalize + optional lag -> K_DELTA) ----
    {
        for (int idx = tid; idx < (TILE_T + 3) * D; idx += 256) {
            int r = idx / D;
            int cc = idx % D;
            int t = t0 - 3 + r;
            float val = (t >= 0 && t < N)
                ? to_f32<T>(QKV[b_qkv + static_cast<int64_t>(t) * (3 * dim) + dim + h_idx * D + cc])
                : 0.0f;
            tile_x[r][cc] = val;
        }
        __syncthreads();

        const float wa0 = K_WA[ch * 4 + 0], wa1 = K_WA[ch * 4 + 1], wa2 = K_WA[ch * 4 + 2], wa3 = K_WA[ch * 4 + 3];
        const float wb0 = K_WB[ch * 4 + 0], wb1 = K_WB[ch * 4 + 1], wb2 = K_WB[ch * 4 + 2], wb3 = K_WB[ch * 4 + 3];
        const float wc0 = K_WC[ch * 4 + 0], wc1 = K_WC[ch * 4 + 1], wc2 = K_WC[ch * 4 + 2], wc3 = K_WC[ch * 4 + 3];
        const float m2 = K_M2[ch], m3 = K_M3[ch];

        for (int step = 0; step < TILE_T; step += ROWS_PER_STEP) {
            int tr = step + r_loc;
            int t = t0 + tr;
            float x0 = tile_x[tr + 0][c];
            float x1 = tile_x[tr + 1][c];
            float x2 = tile_x[tr + 2][c];
            float x3 = tile_x[tr + 3][c];

            float pair_x = __shfl_xor_sync(0xffffffffu, x3, 1);
            if (t < N) {
                int half_c = c >> 1;
                float cc = COS[static_cast<int64_t>(t) * (D / 2) + half_c];
                float ss = SIN[static_cast<int64_t>(t) * (D / 2) + half_c];
                float rot = ((c & 1) == 0) ? (x3 * cc - pair_x * ss) : (pair_x * ss + x3 * cc);
                K_WIN[bh_nd + static_cast<int64_t>(t) * D + c] = rot;
            }

            float a = wa0 * x0 + wa1 * x1 + wa2 * x2 + wa3 * x3;
            float b = tanhf(wb0 * x0 + wb1 * x1 + wb2 * x2 + wb3 * x3);
            float ct = tanhf(wc0 * x0 + wc1 * x1 + wc2 * x2 + wc3 * x3);
            float ab = a * b;
            float y = (t < N) ? (a + m2 * ab + m3 * (ab * ct)) : 0.0f;

            float sum_sq;
            if constexpr (SUB_WARPS == 2) {
                float ws = warp_reduce_sum(y * y);
                if (lane == 0) red_s[r_loc][sub_w] = ws;
                __syncthreads();
                sum_sq = red_s[r_loc][0] + red_s[r_loc][1];
                __syncthreads();
            } else {
                sum_sq = warp_allreduce_sum(y * y);
            }
            if (t < N) {
                float kn = y / fmaxf(sqrtf(sum_sq), 1e-6f);
                if (delta_lag_keys) {
                    if (t == 0) {
                        K_DELTA[bh_nd + c] = 0.0f;
                    }
                    if (t + 1 < N) {
                        K_DELTA[bh_nd + static_cast<int64_t>(t + 1) * D + c] = kn;
                    }
                } else {
                    K_DELTA[bh_nd + static_cast<int64_t>(t) * D + c] = kn;
                }
            }
        }
        __syncthreads();
    }

    // ---- PASS 3: V (optional v0 blend -> V_WIN, SignedLinearShortConv + _soft_ball -> V_DELTA) ----
    {
        const float lam = has_v0 ? fast_sigmoid(V0_LOGIT[h_idx]) : 0.0f;
        for (int idx = tid; idx < (TILE_T + 3) * D; idx += 256) {
            int r = idx / D;
            int cc = idx % D;
            int t = t0 - 3 + r;
            float val = 0.0f;
            if (t >= 0 && t < N) {
                float vr = to_f32<T>(QKV[b_qkv + static_cast<int64_t>(t) * (3 * dim) + 2 * dim + h_idx * D + cc]);
                if (has_v0) {
                    float v0v = to_f32<T>(V0[b_v0 + static_cast<int64_t>(t) * dim + h_idx * D + cc]);
                    val = to_f32<T>(from_f32<T>((1.0f - lam) * vr + lam * v0v));
                } else {
                    val = vr;
                }
            }
            tile_x[r][cc] = val;
        }
        __syncthreads();

        const float wv0 = V_W[ch * 4 + 0], wv1 = V_W[ch * 4 + 1], wv2 = V_W[ch * 4 + 2], wv3 = V_W[ch * 4 + 3];
        const float inv_d = 1.0f / static_cast<float>(D);

        for (int step = 0; step < TILE_T; step += ROWS_PER_STEP) {
            int tr = step + r_loc;
            int t = t0 + tr;
            float x0 = tile_x[tr + 0][c];
            float x1 = tile_x[tr + 1][c];
            float x2 = tile_x[tr + 2][c];
            float x3 = tile_x[tr + 3][c];
            if (t < N) {
                V_WIN[bh_nd + static_cast<int64_t>(t) * D + c] = x3;
            }
            float y = (t < N) ? (wv0 * x0 + wv1 * x1 + wv2 * x2 + wv3 * x3) : 0.0f;
            float sum_sq;
            if constexpr (SUB_WARPS == 2) {
                float ws = warp_reduce_sum(y * y);
                if (lane == 0) red_s[r_loc][sub_w] = ws;
                __syncthreads();
                sum_sq = red_s[r_loc][0] + red_s[r_loc][1];
                __syncthreads();
            } else {
                sum_sq = warp_allreduce_sum(y * y);
            }
            if (t < N) {
                float g = rsqrtf(1.0f + sum_sq * inv_d);
                V_DELTA[bh_nd + static_cast<int64_t>(t) * D + c] = y * g;
            }
        }
    }
}

// ============================================================================
// V2 UPGRADE 4: mixer_pre_bwd_kernel with TILE_T=24 (29.26 KiB -> 2 CTAs/SM!)
// + batched SMEM param reductions (6 barriers instead of 28 per pass!)
// ============================================================================
template <typename T, int D>
__global__ void __launch_bounds__(256, 2)
mixer_pre_bwd_kernel(
    const T* __restrict__ QKV,
    const T* __restrict__ V0,
    const float* __restrict__ V0_LOGIT,
    const float* __restrict__ COS,
    const float* __restrict__ SIN,
    const float* __restrict__ Q_WA,
    const float* __restrict__ Q_WB,
    const float* __restrict__ Q_WC,
    const float* __restrict__ Q_M2,
    const float* __restrict__ Q_M3,
    const float* __restrict__ K_WA,
    const float* __restrict__ K_WB,
    const float* __restrict__ K_WC,
    const float* __restrict__ K_M2,
    const float* __restrict__ K_M3,
    const float* __restrict__ V_W,
    const float* __restrict__ DQ_WIN,
    const float* __restrict__ DK_WIN,
    const float* __restrict__ DV_WIN,
    const float* __restrict__ DQ_DELTA,
    const float* __restrict__ DK_DELTA,
    const float* __restrict__ DV_DELTA,
    T* __restrict__ DQKV_OUT,
    float* __restrict__ DV0_OUT,
    float* __restrict__ DV0_LOGIT_OUT,
    float* __restrict__ DQ_WA,
    float* __restrict__ DQ_WB,
    float* __restrict__ DQ_WC,
    float* __restrict__ DQ_M2,
    float* __restrict__ DQ_M3,
    float* __restrict__ DK_WA,
    float* __restrict__ DK_WB,
    float* __restrict__ DK_WC,
    float* __restrict__ DK_M2,
    float* __restrict__ DK_M3,
    float* __restrict__ DV_W,
    int B_sz, int H, int N, bool has_v0, bool delta_lag_keys
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    constexpr int TILE_T = 24;
    constexpr int DP = D + 1;
    constexpr int ROWS_PER_STEP = 256 / D;  // 4 for D=64, 8 for D=32
    constexpr int SUB_WARPS = D / 32;

    const int bh = blockIdx.x;
    const int b_idx = bh / H;
    const int h_idx = bh % H;
    const int t0 = blockIdx.y * TILE_T;
    const int tid = threadIdx.x;
    const int r_loc = tid / D;
    const int c = tid % D;
    const int lane = tid & 31;
    const int sub_w = c >> 5;
    const int dim = H * D;
    const int ch = h_idx * D + c;
    const int64_t bh_nd = static_cast<int64_t>(bh) * N * D;
    const int64_t b_qkv = static_cast<int64_t>(b_idx) * N * (3 * dim);
    const int64_t b_v0 = static_cast<int64_t>(b_idx) * N * dim;

    __shared__ float x_s[TILE_T + 6][DP];    // 7.62 KiB
    __shared__ float dya_s[TILE_T + 3][DP];  // 6.86 KiB
    __shared__ float dyb_s[TILE_T + 3][DP];  // 6.86 KiB
    __shared__ float dyc_s[TILE_T + 3][DP];  // 6.86 KiB
    __shared__ float red_s[ROWS_PER_STEP][4];
    __shared__ float p_red[ROWS_PER_STEP][DP]; // 1.02 KiB (Total = 29.26 KiB -> 2 CTAs/SM!)

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const bool is_k = (pass == 1);
        const int qkv_slice = is_k ? dim : 0;
        const float* WA = is_k ? K_WA : Q_WA;
        const float* WB = is_k ? K_WB : Q_WB;
        const float* WC = is_k ? K_WC : Q_WC;
        const float* M2 = is_k ? K_M2 : Q_M2;
        const float* M3 = is_k ? K_M3 : Q_M3;
        const float* DWIN = is_k ? DK_WIN : DQ_WIN;
        const float* DDEL = is_k ? DK_DELTA : DQ_DELTA;
        float* DWA = is_k ? DK_WA : DQ_WA;
        float* DWB = is_k ? DK_WB : DQ_WB;
        float* DWC = is_k ? DK_WC : DQ_WC;
        float* DM2 = is_k ? DK_M2 : DQ_M2;
        float* DM3 = is_k ? DK_M3 : DQ_M3;

        for (int idx = tid; idx < (TILE_T + 6) * D; idx += 256) {
            int r = idx / D;
            int cc = idx % D;
            int t = t0 - 3 + r;
            x_s[r][cc] = (t >= 0 && t < N)
                ? to_f32<T>(QKV[b_qkv + static_cast<int64_t>(t) * (3 * dim) + qkv_slice + h_idx * D + cc])
                : 0.0f;
        }
        __syncthreads();

        const float wa0 = WA[ch * 4 + 0], wa1 = WA[ch * 4 + 1], wa2 = WA[ch * 4 + 2], wa3 = WA[ch * 4 + 3];
        const float wb0 = WB[ch * 4 + 0], wb1 = WB[ch * 4 + 1], wb2 = WB[ch * 4 + 2], wb3 = WB[ch * 4 + 3];
        const float wc0 = WC[ch * 4 + 0], wc1 = WC[ch * 4 + 1], wc2 = WC[ch * 4 + 2], wc3 = WC[ch * 4 + 3];
        const float m2 = M2[ch], m3 = M3[ch];

        float dwa[4] = {0.f, 0.f, 0.f, 0.f};
        float dwb[4] = {0.f, 0.f, 0.f, 0.f};
        float dwc[4] = {0.f, 0.f, 0.f, 0.f};
        float dm2 = 0.0f, dm3 = 0.0f;

        for (int step = 0; step < TILE_T + 3; step += ROWS_PER_STEP) {
            int u_loc = step + r_loc;
            int u = t0 + u_loc;
            bool in_halo = (u_loc < TILE_T + 3);
            bool valid_u = in_halo && (u < N);

            float x0 = 0.f, x1 = 0.f, x2 = 0.f, x3 = 0.f;
            float a = 0.f, b = 0.f, ct = 0.f, y = 0.f;
            if (valid_u) {
                x0 = x_s[u_loc + 0][c];
                x1 = x_s[u_loc + 1][c];
                x2 = x_s[u_loc + 2][c];
                x3 = x_s[u_loc + 3][c];
                a = wa0 * x0 + wa1 * x1 + wa2 * x2 + wa3 * x3;
                b = tanhf(wb0 * x0 + wb1 * x1 + wb2 * x2 + wb3 * x3);
                ct = tanhf(wc0 * x0 + wc1 * x1 + wc2 * x2 + wc3 * x3);
                float ab = a * b;
                y = a + m2 * ab + m3 * (ab * ct);
            }
            float d_yn = 0.0f;
            if (valid_u) {
                if (is_k && delta_lag_keys) {
                    d_yn = (u + 1 < N) ? DDEL[bh_nd + static_cast<int64_t>(u + 1) * D + c] : 0.0f;
                } else {
                    d_yn = DDEL[bh_nd + static_cast<int64_t>(u) * D + c];
                }
            }

            float sum_sq, dot_dy_y;
            if constexpr (SUB_WARPS == 2) {
                float ws1 = warp_reduce_sum(y * y);
                float ws2 = warp_reduce_sum(d_yn * y);
                if (lane == 0) {
                    red_s[r_loc][sub_w] = ws1;
                    red_s[r_loc][2 + sub_w] = ws2;
                }
                __syncthreads();
                sum_sq = red_s[r_loc][0] + red_s[r_loc][1];
                dot_dy_y = red_s[r_loc][2] + red_s[r_loc][3];
                __syncthreads();
            } else {
                sum_sq = warp_allreduce_sum(y * y);
                dot_dy_y = warp_allreduce_sum(d_yn * y);
            }

            if (in_halo) {
                if (valid_u) {
                    float r_norm = sqrtf(sum_sq);
                    float d_y;
                    if (r_norm > 1e-6f) {
                        float inv_r = 1.0f / r_norm;
                        float inv_r3 = inv_r * inv_r * inv_r;
                        d_y = d_yn * inv_r - y * (dot_dy_y * inv_r3);
                    } else {
                        d_y = d_yn * 1e6f;
                    }
                    float da = d_y * (1.0f + m2 * b + m3 * b * ct);
                    float db_pre = d_y * (m2 * a + m3 * a * ct) * (1.0f - b * b);
                    float dc_pre = d_y * (m3 * a * b) * (1.0f - ct * ct);
                    dya_s[u_loc][c] = da;
                    dyb_s[u_loc][c] = db_pre;
                    dyc_s[u_loc][c] = dc_pre;
                    if (u_loc < TILE_T) {
                        float ab = a * b;
                        dm2 += d_y * ab;
                        dm3 += d_y * (ab * ct);
                        dwa[0] += da * x0; dwa[1] += da * x1; dwa[2] += da * x2; dwa[3] += da * x3;
                        dwb[0] += db_pre * x0; dwb[1] += db_pre * x1; dwb[2] += db_pre * x2; dwb[3] += db_pre * x3;
                        dwc[0] += dc_pre * x0; dwc[1] += dc_pre * x1; dwc[2] += dc_pre * x2; dwc[3] += dc_pre * x3;
                    }
                } else {
                    dya_s[u_loc][c] = 0.0f;
                    dyb_s[u_loc][c] = 0.0f;
                    dyc_s[u_loc][c] = 0.0f;
                }
            }
        }
        __syncthreads();

        for (int step = 0; step < TILE_T; step += ROWS_PER_STEP) {
            int tr = step + r_loc;
            int t = t0 + tr;
            float dw = (t < N) ? DWIN[bh_nd + static_cast<int64_t>(t) * D + c] : 0.0f;
            float pair_dw = __shfl_xor_sync(0xffffffffu, dw, 1);
            if (t < N) {
                int half_c = c >> 1;
                float cc = COS[static_cast<int64_t>(t) * (D / 2) + half_c];
                float ss = SIN[static_cast<int64_t>(t) * (D / 2) + half_c];
                float d_rope = ((c & 1) == 0) ? (dw * cc + pair_dw * ss) : (-pair_dw * ss + dw * cc);
                float d_conv =
                    wa3 * dya_s[tr + 0][c] + wa2 * dya_s[tr + 1][c] + wa1 * dya_s[tr + 2][c] + wa0 * dya_s[tr + 3][c] +
                    wb3 * dyb_s[tr + 0][c] + wb2 * dyb_s[tr + 1][c] + wb1 * dyb_s[tr + 2][c] + wb0 * dyb_s[tr + 3][c] +
                    wc3 * dyc_s[tr + 0][c] + wc2 * dyc_s[tr + 1][c] + wc1 * dyc_s[tr + 2][c] + wc0 * dyc_s[tr + 3][c];
                DQKV_OUT[b_qkv + static_cast<int64_t>(t) * (3 * dim) + qkv_slice + h_idx * D + c] =
                    from_f32<T>(d_rope + d_conv);
            }
        }
        __syncthreads();

        // Batched SMEM param reduction reusing dead dya_s/dyb_s/dyc_s/x_s (2 barriers total vs 28!)
        if constexpr (ROWS_PER_STEP <= 4) {
            // D==64: ROWS_PER_STEP==4 -> 4*4=16 rows fit in dya_s[0..15], dyb_s[0..15], dyc_s[0..15], x_s[0..7]!
            #pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
                dya_s[tap * 4 + r_loc][c] = dwa[tap];
                dyb_s[tap * 4 + r_loc][c] = dwb[tap];
                dyc_s[tap * 4 + r_loc][c] = dwc[tap];
            }
            x_s[0 + r_loc][c] = dm2;
            x_s[4 + r_loc][c] = dm3;
            __syncthreads();
            if (r_loc == 0) {
                float sm2 = 0.0f, sm3 = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) { sm2 += x_s[r][c]; sm3 += x_s[4 + r][c]; }
                atomicAdd(DM2 + ch, sm2);
                atomicAdd(DM3 + ch, sm3);
            } else {
                // r_loc in {1, 2, 3} -> warp-parallel across WA, WB, WC!
                float (*src_arr)[DP] = (r_loc == 1) ? dya_s : ((r_loc == 2) ? dyb_s : dyc_s);
                float* dst_w = (r_loc == 1) ? DWA : ((r_loc == 2) ? DWB : DWC);
                #pragma unroll
                for (int tap = 0; tap < 4; ++tap) {
                    float s = src_arr[tap * 4 + 0][c] + src_arr[tap * 4 + 1][c] +
                              src_arr[tap * 4 + 2][c] + src_arr[tap * 4 + 3][c];
                    atomicAdd(dst_w + ch * 4 + tap, s);
                }
            }
            __syncthreads();
        } else {
            auto reduce_add_ch = [&](float val, float* dst_elem) {
                p_red[r_loc][c] = val;
                __syncthreads();
                if (r_loc == 0) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_STEP; ++r) s += p_red[r][c];
                    atomicAdd(dst_elem, s);
                }
                __syncthreads();
            };
            reduce_add_ch(dm2, DM2 + ch);
            reduce_add_ch(dm3, DM3 + ch);
            #pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
                reduce_add_ch(dwa[tap], DWA + ch * 4 + tap);
                reduce_add_ch(dwb[tap], DWB + ch * 4 + tap);
                reduce_add_ch(dwc[tap], DWC + ch * 4 + tap);
            }
        }
    }

    // ---- PASS 3: V Backward ----
    {
        const float lam = has_v0 ? fast_sigmoid(V0_LOGIT[h_idx]) : 0.0f;
        for (int idx = tid; idx < (TILE_T + 6) * D; idx += 256) {
            int r = idx / D;
            int cc = idx % D;
            int t = t0 - 3 + r;
            float val = 0.0f;
            if (t >= 0 && t < N) {
                float vr = to_f32<T>(QKV[b_qkv + static_cast<int64_t>(t) * (3 * dim) + 2 * dim + h_idx * D + cc]);
                if (has_v0) {
                    float v0v = to_f32<T>(V0[b_v0 + static_cast<int64_t>(t) * dim + h_idx * D + cc]);
                    val = to_f32<T>(from_f32<T>((1.0f - lam) * vr + lam * v0v));
                } else {
                    val = vr;
                }
            }
            x_s[r][cc] = val;
        }
        __syncthreads();

        const float wv0 = V_W[ch * 4 + 0], wv1 = V_W[ch * 4 + 1], wv2 = V_W[ch * 4 + 2], wv3 = V_W[ch * 4 + 3];
        const float inv_d = 1.0f / static_cast<float>(D);
        float dwv[4] = {0.f, 0.f, 0.f, 0.f};

        for (int step = 0; step < TILE_T + 3; step += ROWS_PER_STEP) {
            int u_loc = step + r_loc;
            int u = t0 + u_loc;
            bool in_halo = (u_loc < TILE_T + 3);
            bool valid_u = in_halo && (u < N);

            float x0 = 0.f, x1 = 0.f, x2 = 0.f, x3 = 0.f, y = 0.f, d_vh = 0.f;
            if (valid_u) {
                x0 = x_s[u_loc + 0][c];
                x1 = x_s[u_loc + 1][c];
                x2 = x_s[u_loc + 2][c];
                x3 = x_s[u_loc + 3][c];
                y = wv0 * x0 + wv1 * x1 + wv2 * x2 + wv3 * x3;
                d_vh = DV_DELTA[bh_nd + static_cast<int64_t>(u) * D + c];
            }

            float sum_sq, dot_dy_y;
            if constexpr (SUB_WARPS == 2) {
                float ws1 = warp_reduce_sum(y * y);
                float ws2 = warp_reduce_sum(d_vh * y);
                if (lane == 0) {
                    red_s[r_loc][sub_w] = ws1;
                    red_s[r_loc][2 + sub_w] = ws2;
                }
                __syncthreads();
                sum_sq = red_s[r_loc][0] + red_s[r_loc][1];
                dot_dy_y = red_s[r_loc][2] + red_s[r_loc][3];
                __syncthreads();
            } else {
                sum_sq = warp_allreduce_sum(y * y);
                dot_dy_y = warp_allreduce_sum(d_vh * y);
            }

            if (in_halo) {
                if (valid_u) {
                    float g = rsqrtf(1.0f + sum_sq * inv_d);
                    float g3 = g * g * g;
                    float dy = g * d_vh - (g3 * inv_d * dot_dy_y) * y;
                    dya_s[u_loc][c] = dy;
                    if (u_loc < TILE_T) {
                        dwv[0] += dy * x0; dwv[1] += dy * x1; dwv[2] += dy * x2; dwv[3] += dy * x3;
                    }
                } else {
                    dya_s[u_loc][c] = 0.0f;
                }
            }
        }
        __syncthreads();

        float d_logit_acc = 0.0f;
        for (int step = 0; step < TILE_T; step += ROWS_PER_STEP) {
            int tr = step + r_loc;
            int t = t0 + tr;
            if (t < N) {
                float d_eff = DV_WIN[bh_nd + static_cast<int64_t>(t) * D + c] +
                    wv3 * dya_s[tr + 0][c] + wv2 * dya_s[tr + 1][c] +
                    wv1 * dya_s[tr + 2][c] + wv0 * dya_s[tr + 3][c];
                int64_t qkv_v_off = b_qkv + static_cast<int64_t>(t) * (3 * dim) + 2 * dim + h_idx * D + c;
                if (has_v0) {
                    int64_t v0_off = b_v0 + static_cast<int64_t>(t) * dim + h_idx * D + c;
                    float vr = to_f32<T>(QKV[qkv_v_off]);
                    float v0v = to_f32<T>(V0[v0_off]);
                    DQKV_OUT[qkv_v_off] = from_f32<T>((1.0f - lam) * d_eff);
                    DV0_OUT[v0_off] = lam * d_eff;
                    d_logit_acc += d_eff * (v0v - vr) * lam * (1.0f - lam);
                } else {
                    DQKV_OUT[qkv_v_off] = from_f32<T>(d_eff);
                }
            }
        }
        __syncthreads();

        if constexpr (ROWS_PER_STEP <= 4) {
            #pragma unroll
            for (int tap = 0; tap < 4; ++tap) dya_s[tap * 4 + r_loc][c] = dwv[tap];
            __syncthreads();
            float s = dya_s[r_loc * 4 + 0][c] + dya_s[r_loc * 4 + 1][c] +
                      dya_s[r_loc * 4 + 2][c] + dya_s[r_loc * 4 + 3][c];
            atomicAdd(DV_W + ch * 4 + r_loc, s);
        } else {
            #pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
                p_red[r_loc][c] = dwv[tap];
                __syncthreads();
                if (r_loc == 0) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_STEP; ++r) s += p_red[r][c];
                    atomicAdd(DV_W + ch * 4 + tap, s);
                }
                __syncthreads();
            }
        }
        if (has_v0) {
            float ws = warp_reduce_sum(d_logit_acc);
            if (lane == 0) atomicAdd(DV0_LOGIT_OUT + h_idx, ws);
        }
    }
}

__global__ void delta_gates_act_fwd_kernel(
    const float* __restrict__ RAW,  // [B, N, 2 * H]
    float* __restrict__ A_OUT,      // [B, H, N]
    float* __restrict__ BETA_OUT,   // [B, H, N]
    int B_sz, int H, int N, float cap, float beta_max, bool delta_lag_keys
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B_sz) * H * N;
    if (idx >= total) return;
    int t = static_cast<int>(idx % N);
    int bh = static_cast<int>(idx / N);
    int b = bh / H;
    int h = bh % H;
    int64_t in_off = (static_cast<int64_t>(b) * N + t) * (2 * H);
    float ar = RAW[in_off + h];
    float br = RAW[in_off + H + h];
    A_OUT[idx] = cap * fast_sigmoid(ar);
    BETA_OUT[idx] = (delta_lag_keys && t == 0) ? 0.0f : (beta_max * fast_sigmoid(br));
}

__global__ void delta_gates_act_bwd_kernel(
    const float* __restrict__ RAW,
    const float* __restrict__ DA_IN,
    const float* __restrict__ DB_IN,
    float* __restrict__ DRAW_OUT,
    int B_sz, int H, int N, float cap, float beta_max, bool delta_lag_keys
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B_sz) * H * N;
    if (idx >= total) return;
    int t = static_cast<int>(idx % N);
    int bh = static_cast<int>(idx / N);
    int b = bh / H;
    int h = bh % H;
    int64_t in_off = (static_cast<int64_t>(b) * N + t) * (2 * H);
    float sa = fast_sigmoid(RAW[in_off + h]);
    float sb = fast_sigmoid(RAW[in_off + H + h]);
    DRAW_OUT[in_off + h] = DA_IN[idx] * cap * sa * (1.0f - sa);
    DRAW_OUT[in_off + H + h] = (delta_lag_keys && t == 0) ? 0.0f : (DB_IN[idx] * beta_max * sb * (1.0f - sb));
}

// ============================================================================
// V3 UPGRADE 2: 8-Thread Sub-Warp Vectorized float4 Window Attention (IEEE FP32)
// - 32 sub-warps of 8 threads cover TILE_Q=32 / TILE_K=32 in ONE pass (no p=0..3 loop!)
// - Exact sub-warp membermask `0xffu << (tid & 24)` -> 100% mask-safe on sm_75/sm_86!
// - Explicit `float4*` typed global accesses guarantee LDG.128/STG.128 on BOTH D=32 & D=64!
// - Register reuse of ks/qs/dos across shuffles halves SMEM reads in bwd!
// - K_s reused for dnull reduction -> <= 28.66 KiB for W<=24 (2 CTAs/SM on T4!)
// ============================================================================

__device__ __forceinline__ float subwarp8_allreduce_sum(unsigned mask, float val) {
    val += __shfl_xor_sync(mask, val, 4, 8);
    val += __shfl_xor_sync(mask, val, 2, 8);
    val += __shfl_xor_sync(mask, val, 1, 8);
    return val;
}

__device__ __forceinline__ float win_dot4(float4 a, float4 b, float acc) {
    acc = __fmaf_rn(a.x, b.x, acc);
    acc = __fmaf_rn(a.y, b.y, acc);
    acc = __fmaf_rn(a.z, b.z, acc);
    acc = __fmaf_rn(a.w, b.w, acc);
    return acc;
}

__device__ __forceinline__ float4 win_fma4(float s, float4 a, float4 b) {
    return make_float4(
        __fmaf_rn(s, a.x, b.x),
        __fmaf_rn(s, a.y, b.y),
        __fmaf_rn(s, a.z, b.z),
        __fmaf_rn(s, a.w, b.w)
    );
}

__device__ __forceinline__ float4 win_mul4(float s, float4 a) {
    return make_float4(s * a.x, s * a.y, s * a.z, s * a.w);
}

__device__ __forceinline__ float4 win_axpby4(float a, float4 x, float b, float4 y) {
    return make_float4(
        __fmaf_rn(a, x.x, b * y.x),
        __fmaf_rn(a, x.y, b * y.y),
        __fmaf_rn(a, x.z, b * y.z),
        __fmaf_rn(a, x.w, b * y.w)
    );
}

template <int D, int KV_BUF, bool SAVE_LSE>
__global__ void __launch_bounds__(256, 2)
window_attn_fwd_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ NULL_K,
    float* __restrict__ OUT,
    float* __restrict__ ROW_MAX,
    float* __restrict__ INV_SUM,
    int H, int N, int W, float scale_log2
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    constexpr int TILE_Q = 32;
    constexpr int NV4 = D / 32;            // 2 for D=64, 1 for D=32
    constexpr int VEC_PER_ROW = D / 4;

    const float4* __restrict__ Q4 = reinterpret_cast<const float4*>(Q);
    const float4* __restrict__ K4 = reinterpret_cast<const float4*>(K);
    const float4* __restrict__ V4 = reinterpret_cast<const float4*>(V);
    const float4* __restrict__ NK4 = reinterpret_cast<const float4*>(NULL_K);
    float4* __restrict__ OUT4 = reinterpret_cast<float4*>(OUT);

    const int bh = blockIdx.x;
    const int h_idx = bh % H;
    const int t0 = blockIdx.y * TILE_Q;
    const int tid = threadIdx.x;
    const int sub_id = tid >> 3;           // 0..31 (1 query per sub-warp!)
    const int sub_lane = tid & 7;          // 0..7
    const unsigned sub_mask = 0xffu << (tid & 24);
    const int lane_c = sub_lane * 4;

    const int64_t bh_nd4 = static_cast<int64_t>(bh) * N * VEC_PER_ROW;
    const int64_t bh_n = static_cast<int64_t>(bh) * N;
    const int k_start = max(0, t0 - W + 1);
    const int k_end = min(N, t0 + TILE_Q);
    const int n_kv = k_end - k_start;

    __align__(16) __shared__ float K_s[KV_BUF][D];
    __align__(16) __shared__ float V_s[KV_BUF][D];

    for (int idx = tid; idx < n_kv * VEC_PER_ROW; idx += 256) {
        int r = idx / VEC_PER_ROW;
        int c4 = idx % VEC_PER_ROW;
        int64_t off4 = bh_nd4 + static_cast<int64_t>(k_start + r) * VEC_PER_ROW + c4;
        *reinterpret_cast<float4*>(&K_s[r][c4 * 4]) = K4[off4];
        *reinterpret_cast<float4*>(&V_s[r][c4 * 4]) = V4[off4];
    }
    __syncthreads();

    const int t = t0 + sub_id;
    if (t >= N) return;

    float4 qv[NV4], acc[NV4];
    float null_dot = 0.0f;
    const int64_t t_off4 = bh_nd4 + static_cast<int64_t>(t) * VEC_PER_ROW + sub_lane;
    const int nk_off4 = h_idx * VEC_PER_ROW + sub_lane;
    #pragma unroll
    for (int v4 = 0; v4 < NV4; ++v4) {
        qv[v4] = Q4[t_off4 + v4 * 8];
        float4 nkv = NK4[nk_off4 + v4 * 8];
        acc[v4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        null_dot = win_dot4(qv[v4], nkv, null_dot);
    }
    float m = subwarp8_allreduce_sum(sub_mask, null_dot) * scale_log2;
    float l_sum = 1.0f;

    const int j_lo = max(0, t - W + 1);
    for (int j = j_lo; j <= t; ++j) {
        const int kl = j - k_start;
        float dot = 0.0f;
        #pragma unroll
        for (int v4 = 0; v4 < NV4; ++v4) {
            float4 kv = *reinterpret_cast<const float4*>(&K_s[kl][v4 * 32 + lane_c]);
            dot = win_dot4(qv[v4], kv, dot);
        }
        float s = subwarp8_allreduce_sum(sub_mask, dot) * scale_log2;
        float m_new = fmaxf(m, s);
        float alpha = exp2f(m - m_new);
        float pj = exp2f(s - m_new);
        l_sum = __fmaf_rn(l_sum, alpha, pj);
        #pragma unroll
        for (int v4 = 0; v4 < NV4; ++v4) {
            float4 vv = *reinterpret_cast<const float4*>(&V_s[kl][v4 * 32 + lane_c]);
            acc[v4] = win_axpby4(alpha, acc[v4], pj, vv);
        }
        m = m_new;
    }

    float inv_s = 1.0f / l_sum;
    #pragma unroll
    for (int v4 = 0; v4 < NV4; ++v4) {
        OUT4[t_off4 + v4 * 8] = win_mul4(inv_s, acc[v4]);
    }
    if constexpr (SAVE_LSE) {
        if (sub_lane == 0) {
            ROW_MAX[bh_n + t] = m;
            INV_SUM[bh_n + t] = inv_s;
        }
    }
}

template <int D, int KV_BUF>
__global__ void __launch_bounds__(256, 2)
window_attn_bwd_dq_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ NULL_K,
    const float* __restrict__ OUT,
    const float* __restrict__ DO,
    const float* __restrict__ ROW_MAX,
    const float* __restrict__ INV_SUM,
    float* __restrict__ DQ,
    float* __restrict__ DELTA_OUT,
    float* __restrict__ DNULL_OUT,  // [H, D] zero-init, direct atomicAdd!
    int H, int N, int W, float scale, float scale_log2
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    static_assert(KV_BUF >= 32, "KV_BUF must be >= 32 for K_s dnull reuse");
    constexpr int TILE_Q = 32;
    constexpr int NV4 = D / 32;
    constexpr int VEC_PER_ROW = D / 4;

    const float4* __restrict__ Q4 = reinterpret_cast<const float4*>(Q);
    const float4* __restrict__ K4 = reinterpret_cast<const float4*>(K);
    const float4* __restrict__ V4 = reinterpret_cast<const float4*>(V);
    const float4* __restrict__ NK4 = reinterpret_cast<const float4*>(NULL_K);
    const float4* __restrict__ OUT4 = reinterpret_cast<const float4*>(OUT);
    const float4* __restrict__ DO4 = reinterpret_cast<const float4*>(DO);
    float4* __restrict__ DQ4 = reinterpret_cast<float4*>(DQ);

    const int bh = blockIdx.x;
    const int q_tile = blockIdx.y;
    const int h_idx = bh % H;
    const int t0 = q_tile * TILE_Q;
    const int tid = threadIdx.x;
    const int sub_id = tid >> 3;
    const int sub_lane = tid & 7;
    const unsigned sub_mask = 0xffu << (tid & 24);
    const int lane_c = sub_lane * 4;

    const int64_t bh_nd4 = static_cast<int64_t>(bh) * N * VEC_PER_ROW;
    const int64_t bh_n = static_cast<int64_t>(bh) * N;
    const int k_start = max(0, t0 - W + 1);
    const int k_end = min(N, t0 + TILE_Q);
    const int n_kv = k_end - k_start;

    __align__(16) __shared__ float K_s[KV_BUF][D];
    __align__(16) __shared__ float V_s[KV_BUF][D];

    for (int idx = tid; idx < n_kv * VEC_PER_ROW; idx += 256) {
        int r = idx / VEC_PER_ROW;
        int c4 = idx % VEC_PER_ROW;
        int64_t off4 = bh_nd4 + static_cast<int64_t>(k_start + r) * VEC_PER_ROW + c4;
        *reinterpret_cast<float4*>(&K_s[r][c4 * 4]) = K4[off4];
        *reinterpret_cast<float4*>(&V_s[r][c4 * 4]) = V4[off4];
    }
    __syncthreads();

    float4 dnull[NV4];
    #pragma unroll
    for (int v4 = 0; v4 < NV4; ++v4) dnull[v4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int t = t0 + sub_id;
    if (t < N) {
        float4 qv[NV4], dov[NV4], dq[NV4], nk[NV4];
        float del_dot = 0.0f, null_dot = 0.0f;
        const int64_t t_off4 = bh_nd4 + static_cast<int64_t>(t) * VEC_PER_ROW + sub_lane;
        const int nk_off4 = h_idx * VEC_PER_ROW + sub_lane;
        #pragma unroll
        for (int v4 = 0; v4 < NV4; ++v4) {
            int off8 = v4 * 8;
            qv[v4] = Q4[t_off4 + off8];
            dov[v4] = DO4[t_off4 + off8];
            float4 outv = OUT4[t_off4 + off8];
            nk[v4] = NK4[nk_off4 + off8];
            del_dot = win_dot4(dov[v4], outv, del_dot);
            null_dot = win_dot4(qv[v4], nk[v4], null_dot);
        }
        float delta = subwarp8_allreduce_sum(sub_mask, del_dot);
        if (sub_lane == 0) DELTA_OUT[bh_n + t] = delta;
        float m = ROW_MAX[bh_n + t];
        float inv_s = INV_SUM[bh_n + t];
        float l_null = subwarp8_allreduce_sum(sub_mask, null_dot) * scale_log2;
        float p_null = exp2f(l_null - m) * inv_s;
        float ds_null = -p_null * delta * scale;
        #pragma unroll
        for (int v4 = 0; v4 < NV4; ++v4) {
            dq[v4] = win_mul4(ds_null, nk[v4]);
            dnull[v4] = win_mul4(ds_null, qv[v4]);
        }

        const int j_lo = max(0, t - W + 1);
        for (int j = j_lo; j <= t; ++j) {
            const int kl = j - k_start;
            float4 ks[NV4];
            float qk = 0.0f, dp_dot = 0.0f;
            #pragma unroll
            for (int v4 = 0; v4 < NV4; ++v4) {
                ks[v4] = *reinterpret_cast<const float4*>(&K_s[kl][v4 * 32 + lane_c]);
                float4 vs = *reinterpret_cast<const float4*>(&V_s[kl][v4 * 32 + lane_c]);
                qk = win_dot4(qv[v4], ks[v4], qk);
                dp_dot = win_dot4(dov[v4], vs, dp_dot);
            }
            float s = subwarp8_allreduce_sum(sub_mask, qk) * scale_log2;
            float dp = subwarp8_allreduce_sum(sub_mask, dp_dot);
            float pj = exp2f(s - m) * inv_s;
            float ds = pj * (dp - delta) * scale;
            #pragma unroll
            for (int v4 = 0; v4 < NV4; ++v4) dq[v4] = win_fma4(ds, ks[v4], dq[v4]);
        }
        #pragma unroll
        for (int v4 = 0; v4 < NV4; ++v4) {
            DQ4[t_off4 + v4 * 8] = dq[v4];
        }
    }

    // Reuse dead K_s[0..31][0..D-1] for CTA reduction of dnull (0 extra SMEM!)
    __syncthreads();
    #pragma unroll
    for (int v4 = 0; v4 < NV4; ++v4) {
        *reinterpret_cast<float4*>(&K_s[sub_id][v4 * 32 + lane_c]) = dnull[v4];
    }
    __syncthreads();
    if (tid < D) {
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < 32; ++s) sum += K_s[s][tid];
        atomicAdd(&DNULL_OUT[h_idx * D + tid], sum);
    }
}

template <int D, int KV_BUF>
__global__ void __launch_bounds__(256, 2)
window_attn_bwd_dkv_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ DO,
    const float* __restrict__ ROW_MAX,
    const float* __restrict__ INV_SUM,
    const float* __restrict__ DELTA,
    float* __restrict__ DK,
    float* __restrict__ DV,
    int N, int W, float scale, float scale_log2
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    constexpr int TILE_K = 32;
    constexpr int NV4 = D / 32;
    constexpr int VEC_PER_ROW = D / 4;

    const float4* __restrict__ Q4 = reinterpret_cast<const float4*>(Q);
    const float4* __restrict__ K4 = reinterpret_cast<const float4*>(K);
    const float4* __restrict__ V4 = reinterpret_cast<const float4*>(V);
    const float4* __restrict__ DO4 = reinterpret_cast<const float4*>(DO);
    float4* __restrict__ DK4 = reinterpret_cast<float4*>(DK);
    float4* __restrict__ DV4 = reinterpret_cast<float4*>(DV);

    const int bh = blockIdx.x;
    const int k0 = blockIdx.y * TILE_K;
    const int tid = threadIdx.x;
    const int sub_id = tid >> 3;
    const int sub_lane = tid & 7;
    const unsigned sub_mask = 0xffu << (tid & 24);
    const int lane_c = sub_lane * 4;

    const int64_t bh_nd4 = static_cast<int64_t>(bh) * N * VEC_PER_ROW;
    const int64_t bh_n = static_cast<int64_t>(bh) * N;
    const int q_end = min(N, k0 + TILE_K + W - 1);
    const int n_q = q_end - k0;

    __align__(16) __shared__ float Q_s[KV_BUF][D];
    __align__(16) __shared__ float DO_s[KV_BUF][D];
    __shared__ float M_s[KV_BUF];
    __shared__ float IS_s[KV_BUF];
    __shared__ float DEL_s[KV_BUF];

    for (int idx = tid; idx < n_q * VEC_PER_ROW; idx += 256) {
        int r = idx / VEC_PER_ROW;
        int c4 = idx % VEC_PER_ROW;
        int64_t off4 = bh_nd4 + static_cast<int64_t>(k0 + r) * VEC_PER_ROW + c4;
        *reinterpret_cast<float4*>(&Q_s[r][c4 * 4]) = Q4[off4];
        *reinterpret_cast<float4*>(&DO_s[r][c4 * 4]) = DO4[off4];
    }
    if (tid < n_q) {
        M_s[tid] = ROW_MAX[bh_n + k0 + tid];
        IS_s[tid] = INV_SUM[bh_n + k0 + tid];
        DEL_s[tid] = DELTA[bh_n + k0 + tid];
    }
    __syncthreads();

    const int j = k0 + sub_id;
    if (j >= N) return;

    float4 kv[NV4], vv[NV4], dk[NV4], dv[NV4];
    const int64_t j_off4 = bh_nd4 + static_cast<int64_t>(j) * VEC_PER_ROW + sub_lane;
    #pragma unroll
    for (int v4 = 0; v4 < NV4; ++v4) {
        kv[v4] = K4[j_off4 + v4 * 8];
        vv[v4] = V4[j_off4 + v4 * 8];
        dk[v4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        dv[v4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int i_hi = min(N - 1, j + W - 1);
    for (int i = j; i <= i_hi; ++i) {
        const int ql = i - k0;
        float4 qs[NV4], dos[NV4];
        float qk = 0.0f, dp_dot = 0.0f;
        #pragma unroll
        for (int v4 = 0; v4 < NV4; ++v4) {
            qs[v4] = *reinterpret_cast<const float4*>(&Q_s[ql][v4 * 32 + lane_c]);
            dos[v4] = *reinterpret_cast<const float4*>(&DO_s[ql][v4 * 32 + lane_c]);
            qk = win_dot4(qs[v4], kv[v4], qk);
            dp_dot = win_dot4(dos[v4], vv[v4], dp_dot);
        }
        float s = subwarp8_allreduce_sum(sub_mask, qk) * scale_log2;
        float dp = subwarp8_allreduce_sum(sub_mask, dp_dot);
        float pj = exp2f(s - M_s[ql]) * IS_s[ql];
        float ds = pj * (dp - DEL_s[ql]) * scale;
        #pragma unroll
        for (int v4 = 0; v4 < NV4; ++v4) {
            dv[v4] = win_fma4(pj, dos[v4], dv[v4]);
            dk[v4] = win_fma4(ds, qs[v4], dk[v4]);
        }
    }
    #pragma unroll
    for (int v4 = 0; v4 < NV4; ++v4) {
        DK4[j_off4 + v4 * 8] = dk[v4];
        DV4[j_off4 + v4 * 8] = dv[v4];
    }
}

// ============================================================================
// MODULE E: Generalized Split Value-Column-Parallel Delta V3 (C=32, D=64)
// Works for ANY BH >= 1, ANY N >= 1 (exact neutral padding on partial tail).
// 2 CTAs/SM (50% occ) on recurrence, 2048+ CTAs on Stage A & local adjoints!
// ============================================================================

template <int C, int CP>
__device__ __forceinline__ void compute_decay_and_prefix(
    const float* __restrict__ a_s,
    float* __restrict__ pref_s,
    float dec_s[C][CP],
    int tid
) {
    if (tid == 0) {
        float p = 1.0f;
        #pragma unroll
        for (int i = 0; i < C; ++i) {
            p *= a_s[i];
            pref_s[i] = p;
        }
    }
    if (tid < C) {
        int j = tid;
        #pragma unroll
        for (int i = 0; i < j; ++i) dec_s[i][j] = 0.0f;
        float d = 1.0f;
        dec_s[j][j] = 1.0f;
        for (int i = j + 1; i < C; ++i) {
            d *= a_s[i];
            dec_s[i][j] = d;
        }
    }
}

template <int C, int CP>
__device__ __forceinline__ void accumulate_subrange_da(
    const float* __restrict__ a_s,
    float W_a[C][CP],
    float tmp_mat[C][CP],
    float* __restrict__ da_out,
    int tid,
    bool add_to_existing
) {
    if (tid < C) {
        int l = tid;
        for (int p = 0; p < l; ++p) tmp_mat[l][p] = 0.0f;
        float prod = 1.0f;
        for (int p = l; p < C; ++p) {
            tmp_mat[l][p] = prod;
            prod *= a_s[p];
        }
        float suf = 0.0f;
        for (int p = C - 1; p >= l; --p) {
            suf = W_a[l][p] + ((p + 1 < C) ? (a_s[p + 1] * suf) : 0.0f);
            tmp_mat[l][p] *= suf;
        }
    }
    __syncthreads();
    if (tid < C) {
        int p = tid;
        float sum = 0.0f;
        #pragma unroll
        for (int l = 0; l <= p; ++l) sum += tmp_mat[l][p];
        if (add_to_existing) da_out[p] += sum;
        else da_out[p] = sum;
    }
    __syncthreads();
}

// ============================================================================
// V3 UPGRADE 3: 4x4 Register-Tiled FP32 Delta V3 (TRI36 + 4-way K-split!)
// - TRI36[36]: 36 4x4 lower-triangle tiles x 4 K-splits = 144 threads, 16 iters,
//   2.0-2.67 FMAs/SMEM-load (4-5.3x higher arithmetic intensity than TRI496!)
// - delta_product32_4x4: 64 4x4 tiles x 4 K-splits = 256 threads (100% active!),
//   16 iters, 2.0 FMAs/SMEM-load + 8-col fused DK/DQ!
// - Hoisted p[u-1] / z[u] + bank-conflict-free S[64][33] & G[64][33]!
// ============================================================================

static __constant__ const uint8_t TRI36[36] = {
    0, 8, 9, 16, 17, 18, 24, 25, 26, 27, 32, 33, 34, 35, 36, 40, 41, 42,
    43, 44, 45, 48, 49, 50, 51, 52, 53, 54, 56, 57, 58, 59, 60, 61, 62, 63
};

__global__ void __launch_bounds__(256, 2)
delta_v3_a_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ A_in,
    const float* __restrict__ BETA_in,
    float* __restrict__ U_out,
    float* __restrict__ W_out,
    float* __restrict__ M_out,
    float* __restrict__ P_out,
    float* __restrict__ Z_out,
    float* __restrict__ L_out,
    int N, int NC
) {
    __shared__ float k_s[32][65], q_s[32][65], l_s[32][33], dec_s[32][33];
    __shared__ float p_s[32], av[32], bv[32];
    const int tid = threadIdx.x;
    const int chunk_id = blockIdx.x;
    const int bh = chunk_id / NC;
    const int c = chunk_id % NC;
    const int t0 = c * 32;
    const int64_t bh_nd = static_cast<int64_t>(bh) * N * 64;
    const int64_t bh_n = static_cast<int64_t>(bh) * N;
    const int64_t o_cd = static_cast<int64_t>(chunk_id) * 2048;
    const int64_t o_cc = static_cast<int64_t>(chunk_id) * 1024;
    const int64_t o_c = static_cast<int64_t>(chunk_id) * 32;

    for (int x = tid; x < 2048; x += 256) {
        int i = x >> 6, d = x & 63, t = t0 + i;
        bool valid = (t < N);
        k_s[i][d] = valid ? K[bh_nd + static_cast<int64_t>(t) * 64 + d] : 0.0f;
        q_s[i][d] = valid ? Q[bh_nd + static_cast<int64_t>(t) * 64 + d] : 0.0f;
    }
    for (int x = tid; x < 1024; x += 256) {
        l_s[x >> 5][x & 31] = 0.0f;
        M_out[o_cc + x] = 0.0f;
        if (L_out != nullptr) L_out[o_cc + x] = 0.0f;
    }
    if (tid < 32) {
        int t = t0 + tid;
        av[tid] = (t < N) ? A_in[bh_n + t] : 1.0f;
        bv[tid] = (t < N) ? BETA_in[bh_n + t] : 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        float s = 1.0f;
        for (int i = 0; i < 32; ++i) {
            s *= av[i];
            p_s[i] = s;
            P_out[o_c + i] = s;
        }
    }
    if (tid < 32) {
        float s = 1.0f;
        dec_s[tid][tid] = s;
        for (int i = tid + 1; i < 32; ++i) {
            s *= av[i];
            dec_s[i][tid] = s;
        }
        Z_out[o_c + tid] = s;
    }
    __syncthreads();

    // 4x4 register-tiled shared-B GEMM: K@K^T & Q@K^T in 16 iterations (2.67 FMAs/SMEM-load!)
    if (tid < 144) {
        const int tile_id = tid >> 2;
        const int k_split = tid & 3;
        const unsigned mask = (tid < 128) ? 0xffffffffu : 0x0000ffffu;
        const uint8_t bibj = TRI36[tile_id];
        const int i0 = (bibj >> 3) * 4;
        const int j0 = (bibj & 7) * 4;
        const int k0 = k_split * 16;

        float ckk[4][4] = {{0.f}}, cqk[4][4] = {{0.f}};
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int d = k0 + k;
            float kj0 = k_s[j0 + 0][d], kj1 = k_s[j0 + 1][d], kj2 = k_s[j0 + 2][d], kj3 = k_s[j0 + 3][d];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float ki = k_s[i0 + r][d];
                float qi = q_s[i0 + r][d];
                ckk[r][0] = __fmaf_rn(ki, kj0, ckk[r][0]); ckk[r][1] = __fmaf_rn(ki, kj1, ckk[r][1]);
                ckk[r][2] = __fmaf_rn(ki, kj2, ckk[r][2]); ckk[r][3] = __fmaf_rn(ki, kj3, ckk[r][3]);
                cqk[r][0] = __fmaf_rn(qi, kj0, cqk[r][0]); cqk[r][1] = __fmaf_rn(qi, kj1, cqk[r][1]);
                cqk[r][2] = __fmaf_rn(qi, kj2, cqk[r][2]); cqk[r][3] = __fmaf_rn(qi, kj3, cqk[r][3]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = i0 + r;
            float bvi = bv[i];
            #pragma unroll
            for (int col = 0; col < 4; ++col) {
                int j = j0 + col;
                float kk = ckk[r][col];
                kk += __shfl_down_sync(mask, kk, 2, 4);
                kk += __shfl_down_sync(mask, kk, 1, 4);
                float qk = cqk[r][col];
                qk += __shfl_down_sync(mask, qk, 2, 4);
                qk += __shfl_down_sync(mask, qk, 1, 4);
                if (k_split == 0 && j < i) {
                    float kk_s = kk * (bvi * dec_s[i][j]);
                    float qk_s = qk * dec_s[i - 1][j];
                    l_s[i][j] = kk_s;
                    int x = (i << 5) | j;
                    if (L_out != nullptr) L_out[o_cc + x] = kk_s;
                    M_out[o_cc + x] = qk_s;
                }
            }
        }
    }
    __syncthreads();

    if (tid < 128) {
        const int d = tid & 63;
        const bool is_u = (tid < 64);
        float rhs[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int t = t0 + i;
            if (is_u) {
                float vv = (t < N) ? V[bh_nd + static_cast<int64_t>(t) * 64 + d] : 0.0f;
                rhs[i] = bv[i] * vv;
            } else {
                rhs[i] = (bv[i] * p_s[i]) * k_s[i][d];
            }
        }
        float* dst = is_u ? (U_out + o_cd) : (W_out + o_cd);
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            dst[j * 64 + d] = rhs[j];
            #pragma unroll
            for (int i = j + 1; i < 32; ++i) {
                rhs[i] = __fmaf_rn(-l_s[i][j], rhs[j], rhs[i]);
            }
        }
    }
}

// Kernel E2: Value-Column-Split Stage-B Forward (grid = 2*BH, 256 threads, 25.1 KiB SMEM, 2 CTAs/SM!)
// Bit-identical between SAVE=false and SAVE=true.
template <bool SAVE>
__global__ void __launch_bounds__(256, 2) delta_v3_b_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ U,
    const float* __restrict__ W,
    const float* __restrict__ M,
    const float* __restrict__ P,
    const float* __restrict__ Z,
    float* __restrict__ Y_out,
    float* __restrict__ Sh_out,
    float* __restrict__ E_out,
    int N, int NC
) {
    __shared__ float S[64][33], X[32][65], R[32][33], A[32][33];
    __shared__ float p[32], z[32];
    const int tid = threadIdx.x;
    const int r = tid >> 4;
    const int v = tid & 15;
    const int bh = blockIdx.x >> 1;
    const int j_half = (blockIdx.x & 1) * 32;
    const int64_t bh_nd = static_cast<int64_t>(bh) * N * 64;

    for (int a = tid; a < 2048; a += 256) S[a >> 5][a & 31] = 0.0f;
    __syncthreads();

    for (int c = 0; c < NC; ++c) {
        const int t0 = c * 32;
        const int64_t chunk_id = static_cast<int64_t>(bh) * NC + c;
        const int64_t o_cd = chunk_id * 2048;
        const int64_t o_cc = chunk_id * 1024;
        const int64_t o_c = chunk_id * 32;

        if (tid < 32) {
            p[tid] = P[o_c + tid];
            z[tid] = Z[o_c + tid];
        }
        for (int a = tid; a < 1024; a += 256) A[a >> 5][a & 31] = M[o_cc + a];
        for (int a = tid; a < 2048; a += 256) X[a >> 6][a & 63] = W[o_cd + a];
        __syncthreads();

        if constexpr (SAVE) {
            for (int a = tid; a < 2048; a += 256) {
                Sh_out[chunk_id * 4096 + (a >> 5) * 64 + j_half + (a & 31)] = S[a >> 5][a & 31];
            }
        }

        #pragma unroll
        for (int phase = 0; phase < 2; ++phase) {
            float acc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
            for (int g = 0; g < 4; ++g) {
                float part[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
                #pragma unroll
                for (int l = 0; l < 16; ++l) {
                    int k = g * 16 + l;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        int u = r + 16 * i;
                        float x = X[u][k];
                        #pragma unroll
                        for (int d = 0; d < 2; ++d) {
                            part[i][d] = __fmaf_rn(x, S[k][v + d * 16], part[i][d]);
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int d = 0; d < 2; ++d)
                        acc[i][d] = __fadd_rn(acc[i][d], part[i][d]);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int u = r + 16 * i;
                int t = t0 + u;
                #pragma unroll
                for (int d = 0; d < 2; ++d) {
                    int f = v + 16 * d;
                    if (!phase) {
                        float e = __fsub_rn(U[o_cd + 64 * u + j_half + f], acc[i][d]);
                        R[u][f] = e;
                        if constexpr (SAVE) {
                            E_out[o_cd + 64 * u + j_half + f] = e;
                        }
                    } else if (t < N) {
                        float y = u ? __fmul_rn(acc[i][d], p[u - 1]) : acc[i][d];
                        for (int k = 0; k < u; ++k) y = __fmaf_rn(A[u][k], R[k][f], y);
                        Y_out[bh_nd + static_cast<int64_t>(t) * 64 + j_half + f] = y;
                    }
                }
            }
            __syncthreads();
            for (int a = tid; a < 2048; a += 256) {
                int ii = a >> 6, dd = a & 63, tt = t0 + ii;
                const float* src_ptr = phase ? K : Q;
                X[ii][dd] = (tt < N) ? src_ptr[bh_nd + static_cast<int64_t>(tt) * 64 + dd] : 0.0f;
            }
            __syncthreads();
        }

        float s_reg[4][2];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int d = 0; d < 2; ++d)
                s_reg[i][d] = __fmul_rn(p[31], S[r + 16 * i][v + 16 * d]);
        #pragma unroll 4
        for (int k = 0; k < 32; ++k) {
            #pragma unroll
            for (int d = 0; d < 2; ++d) {
                float e = __fmul_rn(z[k], R[k][v + 16 * d]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s_reg[i][d] = __fmaf_rn(X[k][r + 16 * i], e, s_reg[i][d]);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int d = 0; d < 2; ++d)
                S[r + 16 * i][v + 16 * d] = s_reg[i][d];
        __syncthreads();
    }
}

// Kernel E3: Value-Column-Split Stage-B Reverse Recurrence (grid = 2*BH, 256 threads, 29.2 KiB SMEM, 2 CTAs/SM!)
__global__ void __launch_bounds__(256, 2) delta_v3_reverse_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ W,
    const float* __restrict__ M,
    const float* __restrict__ P,
    const float* __restrict__ Z,
    const float* __restrict__ DY,
    float* __restrict__ Gh_out,
    float* __restrict__ DU_out,
    int N, int NC
) {
    __shared__ float G[64][33], X[32][65], D_s[32][33], F_s[32][33], A[32][33];
    __shared__ float p[32], z[32];
    const int tid = threadIdx.x;
    const int r = tid >> 4;
    const int v = tid & 15;
    const int bh = blockIdx.x >> 1;
    const int j_half = (blockIdx.x & 1) * 32;
    const int64_t bh_nd = static_cast<int64_t>(bh) * N * 64;

    for (int a = tid; a < 2048; a += 256) G[a >> 5][a & 31] = 0.0f;
    __syncthreads();

    for (int c = NC - 1; c >= 0; --c) {
        const int t0 = c * 32;
        const int64_t chunk_id = static_cast<int64_t>(bh) * NC + c;
        const int64_t o_cd = chunk_id * 2048;
        const int64_t o_cc = chunk_id * 1024;
        const int64_t o_c = chunk_id * 32;

        if (tid < 32) {
            p[tid] = P[o_c + tid];
            z[tid] = Z[o_c + tid];
        }
        for (int a = tid; a < 1024; a += 256) {
            int ii = a >> 5, jj = a & 31, tt = t0 + ii;
            A[ii][jj] = M[o_cc + a];
            D_s[ii][jj] = (tt < N) ? DY[bh_nd + static_cast<int64_t>(tt) * 64 + j_half + jj] : 0.0f;
        }
        for (int a = tid; a < 2048; a += 256) {
            int ii = a >> 6, dd = a & 63, tt = t0 + ii;
            X[ii][dd] = (tt < N) ? K[bh_nd + static_cast<int64_t>(tt) * 64 + dd] : 0.0f;
        }
        __syncthreads();

        for (int a = tid; a < 2048; a += 256) {
            Gh_out[chunk_id * 4096 + (a >> 5) * 64 + j_half + (a & 31)] = G[a >> 5][a & 31];
        }

        float de[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
        for (int g = 0; g < 4; ++g) {
            float part[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
            #pragma unroll
            for (int l = 0; l < 16; ++l) {
                int k = g * 16 + l;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float xv = X[r + 16 * i][k];
                    #pragma unroll
                    for (int d = 0; d < 2; ++d)
                        part[i][d] = __fmaf_rn(xv, G[k][v + 16 * d], part[i][d]);
                }
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int d = 0; d < 2; ++d) de[i][d] += part[i][d];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int u = r + 16 * i;
            #pragma unroll
            for (int d = 0; d < 2; ++d) {
                int f = v + 16 * d;
                float s = 0.0f;
                for (int k = u + 1; k < 32; ++k) s += A[k][u] * D_s[k][f];
                float val = __fmaf_rn(z[u], de[i][d], s);
                F_s[u][f] = val;
                DU_out[o_cd + 64 * u + j_half + f] = val;
            }
        }
        __syncthreads();

        float g_reg[4][2];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int d = 0; d < 2; ++d)
                g_reg[i][d] = p[31] * G[r + 16 * i][v + 16 * d];
        #pragma unroll
        for (int phase = 0; phase < 2; ++phase) {
            for (int a = tid; a < 2048; a += 256) {
                int ii = a >> 6, dd = a & 63, tt = t0 + ii;
                if (phase == 0) {
                    X[ii][dd] = (tt < N) ? Q[bh_nd + static_cast<int64_t>(tt) * 64 + dd] : 0.0f;
                } else {
                    X[ii][dd] = W[o_cd + a];
                }
            }
            __syncthreads();
            #pragma unroll 4
            for (int k = 0; k < 32; ++k) {
                #pragma unroll
                for (int d = 0; d < 2; ++d) {
                    float val = phase ? -F_s[k][v + 16 * d] : ((k ? p[k - 1] : 1.0f) * D_s[k][v + 16 * d]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        g_reg[i][d] += X[k][r + 16 * i] * val;
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int d = 0; d < 2; ++d)
                G[r + 16 * i][v + 16 * d] = g_reg[i][d];
        __syncthreads();
    }
}

// 4x4 register-tiled 4-way K-split state product: A[32][65] @ Sh[32][65]^T
// 100% of 256 threads active (64 tiles x 4 K-splits), 16 iters, 2.0 FMAs/SMEM-load!
// Output: thread `tid` receives 4 contiguous cols `f_base+0..3` of row `u = (tid>>5)*4 + (tid&3)`!
__device__ __forceinline__ void delta_product32_4x4(
    float A[32][65], float Sh[32][65], float (&out)[2][4], int half
) {
    const int tid = threadIdx.x;
    const int tile_id = tid >> 2;
    const int k_split = tid & 3;
    const int tr = (tile_id >> 3) * 4;
    const int tc = (tile_id & 7) * 4;
    const int k0 = k_split * 16;

    float c[4][4] = {{0.f}};
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int d = k0 + k;
        float b0 = Sh[tc + 0][d], b1 = Sh[tc + 1][d], b2 = Sh[tc + 2][d], b3 = Sh[tc + 3][d];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float a = A[tr + r][d];
            c[r][0] = __fmaf_rn(a, b0, c[r][0]);
            c[r][1] = __fmaf_rn(a, b1, c[r][1]);
            c[r][2] = __fmaf_rn(a, b2, c[r][2]);
            c[r][3] = __fmaf_rn(a, b3, c[r][3]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int col = 0; col < 4; ++col) {
            float v = c[r][col];
            v += __shfl_xor_sync(0xffffffffu, v, 2, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 1, 4);
            if (k_split == r) out[half][col] = v;
        }
    }
}

// Kernel E4 V3: 29.03 KiB SMEM (2 CTAs/SM!) + 4x4 state products + TRI36 4x4 GEMMs + 8-col fused DK/DQ!
__global__ void __launch_bounds__(256, 2)
delta_v3_local_bwd_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ A_in,
    const float* __restrict__ Sh,
    const float* __restrict__ E,
    const float* __restrict__ Gh,
    const float* __restrict__ DY,
    const float* __restrict__ DU,
    float* __restrict__ DQ_out,
    float* __restrict__ DK_out,
    float* __restrict__ DW_out,
    float* __restrict__ DA_out,
    int N, int NC
) {
    __shared__ float x[32][65];
    __shared__ float y[32][65];
    __shared__ union {
        float sh[32][65];
        struct {
            float m[32][33];
            float dec[32][33];
        } md;
    } u_s;
    __shared__ float w[32][33];
    __shared__ float av[32], p[32], da[32], red[8];

    const int chunk_id = blockIdx.x;
    const int bh = chunk_id / NC;
    const int c = chunk_id % NC;
    const int t0 = c * 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5, lane = tid & 31;
    const int64_t bh_nd = static_cast<int64_t>(bh) * N * 64;
    const int64_t bh_n = static_cast<int64_t>(bh) * N;
    const int64_t o_cd = static_cast<int64_t>(chunk_id) * 2048;
    const int64_t o_dd = static_cast<int64_t>(chunk_id) * 4096;

    if (tid < 32) {
        int t = t0 + tid;
        av[tid] = (t < N) ? A_in[bh_n + t] : 1.0f;
    }
    for (int i = tid; i < 1024; i += 256) w[i >> 5][i & 31] = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        int ii = i >> 6, dd = i & 63, tt = t0 + ii;
        x[ii][dd] = E[o_cd + i];
        y[ii][dd] = (tt < N) ? DY[bh_nd + static_cast<int64_t>(tt) * 64 + dd] : 0.0f;
        u_s.sh[ii][dd] = Gh[o_dd + i];
    }
    __syncthreads();

    float ek[2][4] = {{0.f}}, qp[2][4] = {{0.f}}, dw[2][4] = {{0.f}};
    float z = 0.0f;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half == 1) {
            for (int i = tid; i < 2048; i += 256) {
                x[i >> 6][i & 63] = E[o_cd + i];
                u_s.sh[i >> 6][i & 63] = Gh[o_dd + 2048 + i];
            }
            __syncthreads();
        }
        delta_product32_4x4(x, u_s.sh, ek, half);
        __syncthreads();
        const int64_t h_off = o_dd + static_cast<int64_t>(half) * 2048;
        for (int i = tid; i < 2048; i += 256) {
            float st = Sh[h_off + i];
            z = __fmaf_rn(st, u_s.sh[i >> 6][i & 63], z);
            u_s.sh[i >> 6][i & 63] = st;
            x[i >> 6][i & 63] = DU[o_cd + i];
        }
        __syncthreads();
        delta_product32_4x4(y, u_s.sh, qp, half);
        delta_product32_4x4(x, u_s.sh, dw, half);
        __syncthreads();
    }

    z = warp_reduce_sum(z);
    if (!lane) red[warp_id] = z;
    for (int i = tid; i < 2048; i += 256) x[i >> 6][i & 63] = E[o_cd + i];
    for (int i = tid; i < 1024; i += 256) u_s.md.m[i >> 5][i & 31] = 0.0f;
    compute_decay_and_prefix<32, 33>(av, p, u_s.md.dec, tid);
    __syncthreads();

    if (!tid) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += red[i];
        w[0][31] += tot;
    }

    // Phase 2a: TRI36 4x4 GEMM dot = <DY[i], E[j]> -> u_s.md.m[i][j]
    if (tid < 144) {
        const int tile_id = tid >> 2;
        const int k_split = tid & 3;
        const unsigned mask = (tid < 128) ? 0xffffffffu : 0x0000ffffu;
        const uint8_t bibj = TRI36[tile_id];
        const int i0 = (bibj >> 3) * 4, j0 = (bibj & 7) * 4, k0 = k_split * 16;
        float cd[4][4] = {{0.f}};
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int d = k0 + k;
            float e0 = x[j0 + 0][d], e1 = x[j0 + 1][d], e2 = x[j0 + 2][d], e3 = x[j0 + 3][d];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float dyi = y[i0 + r][d];
                cd[r][0] = __fmaf_rn(dyi, e0, cd[r][0]); cd[r][1] = __fmaf_rn(dyi, e1, cd[r][1]);
                cd[r][2] = __fmaf_rn(dyi, e2, cd[r][2]); cd[r][3] = __fmaf_rn(dyi, e3, cd[r][3]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int col = 0; col < 4; ++col) {
                float v = cd[r][col];
                v += __shfl_down_sync(mask, v, 2, 4);
                v += __shfl_down_sync(mask, v, 1, 4);
                if (k_split == 0 && (i0 + r) > (j0 + col)) u_s.md.m[i0 + r][j0 + col] = v;
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < 2048; i += 256) {
        int ii = i >> 6, dd = i & 63, tt = t0 + ii;
        bool valid = (tt < N);
        x[ii][dd] = valid ? Q[bh_nd + static_cast<int64_t>(tt) * 64 + dd] : 0.0f;
        y[ii][dd] = valid ? K[bh_nd + static_cast<int64_t>(tt) * 64 + dd] : 0.0f;
    }
    __syncthreads();

    // Phase 2b: TRI36 4x4 GEMM qk = <Q[i], K[j]> -> update w & decay m
    if (tid < 144) {
        const int tile_id = tid >> 2;
        const int k_split = tid & 3;
        const unsigned mask = (tid < 128) ? 0xffffffffu : 0x0000ffffu;
        const uint8_t bibj = TRI36[tile_id];
        const int i0 = (bibj >> 3) * 4, j0 = (bibj & 7) * 4, k0 = k_split * 16;
        float cq[4][4] = {{0.f}};
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int d = k0 + k;
            float k0v = y[j0 + 0][d], k1v = y[j0 + 1][d], k2v = y[j0 + 2][d], k3v = y[j0 + 3][d];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float qi = x[i0 + r][d];
                cq[r][0] = __fmaf_rn(qi, k0v, cq[r][0]); cq[r][1] = __fmaf_rn(qi, k1v, cq[r][1]);
                cq[r][2] = __fmaf_rn(qi, k2v, cq[r][2]); cq[r][3] = __fmaf_rn(qi, k3v, cq[r][3]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = i0 + r;
            #pragma unroll
            for (int col = 0; col < 4; ++col) {
                int j = j0 + col;
                float qk = cq[r][col];
                qk += __shfl_down_sync(mask, qk, 2, 4);
                qk += __shfl_down_sync(mask, qk, 1, 4);
                if (k_split == 0 && i > j) {
                    float dot = u_s.md.m[i][j];
                    if (i > j + 1) w[j + 1][i - 1] += qk * dot;
                    u_s.md.m[i][j] = dot * u_s.md.dec[i - 1][j];
                }
            }
        }
    }
    __syncthreads();

    // 8-column fused DW/DK/DQ per thread with 100% coalesced float4 STG.128 stores!
    const int u = warp_id * 4 + (tid & 3);
    const int f_base4 = (tid >> 2) & 7;
    const int f_base = f_base4 * 4;
    const int tt = t0 + u;
    float4* __restrict__ DW4 = reinterpret_cast<float4*>(DW_out);
    float4* __restrict__ DK4 = reinterpret_cast<float4*>(DK_out);
    float4* __restrict__ DQ4 = reinterpret_cast<float4*>(DQ_out);
    float dkz = 0.0f, dqp = 0.0f;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int fb = h * 32 + f_base;
        DW4[(o_cd >> 2) + 16 * u + h * 8 + f_base4] = make_float4(-dw[h][0], -dw[h][1], -dw[h][2], -dw[h][3]);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int f = fb + q;
            dkz = __fmaf_rn(ek[h][q], y[u][f], dkz);
            dqp = __fmaf_rn(qp[h][q], x[u][f], dqp);
        }
    }
    if (tt < N) {
        float k_in[2][4] = {{0.f}}, q_in[2][4] = {{0.f}};
        for (int j = u + 1; j < 32; ++j) {
            float mju = u_s.md.m[j][u];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                k_in[0][q] = __fmaf_rn(mju, x[j][f_base + q], k_in[0][q]);
                k_in[1][q] = __fmaf_rn(mju, x[j][32 + f_base + q], k_in[1][q]);
            }
        }
        for (int j = 0; j < u; ++j) {
            float muj = u_s.md.m[u][j];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                q_in[0][q] = __fmaf_rn(muj, y[j][f_base + q], q_in[0][q]);
                q_in[1][q] = __fmaf_rn(muj, y[j][32 + f_base + q], q_in[1][q]);
            }
        }
        float dec_u = u_s.md.dec[31][u];
        float p_prev = u ? p[u - 1] : 1.0f;
        int64_t row_off4 = (bh_nd >> 2) + static_cast<int64_t>(tt) * 16 + f_base4;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            DK4[row_off4 + h * 8] = make_float4(
                __fmaf_rn(dec_u, ek[h][0], k_in[h][0]),
                __fmaf_rn(dec_u, ek[h][1], k_in[h][1]),
                __fmaf_rn(dec_u, ek[h][2], k_in[h][2]),
                __fmaf_rn(dec_u, ek[h][3], k_in[h][3])
            );
            DQ4[row_off4 + h * 8] = make_float4(
                __fmaf_rn(p_prev, qp[h][0], q_in[h][0]),
                __fmaf_rn(p_prev, qp[h][1], q_in[h][1]),
                __fmaf_rn(p_prev, qp[h][2], q_in[h][2]),
                __fmaf_rn(p_prev, qp[h][3], q_in[h][3])
            );
        }
    }
    // Stride-4 8-thread reduction within warp for shared row `u`!
    dkz += __shfl_xor_sync(0xffffffffu, dkz, 16);
    dkz += __shfl_xor_sync(0xffffffffu, dkz, 8);
    dkz += __shfl_xor_sync(0xffffffffu, dkz, 4);
    dqp += __shfl_xor_sync(0xffffffffu, dqp, 16);
    dqp += __shfl_xor_sync(0xffffffffu, dqp, 8);
    dqp += __shfl_xor_sync(0xffffffffu, dqp, 4);
    if ((tid & 28) == 0) {
        if (u < 31) w[u + 1][31] += dkz;
        if (u > 0) w[0][u - 1] += dqp;
    }
    __syncthreads();

    accumulate_subrange_da<32, 33>(av, w, u_s.md.m, da, tid, false);
    if (tid < 32) {
        int t = t0 + tid;
        if (t < N) DA_out[bh_n + t] = da[tid];
    }
}

// Kernel E5 V3: 29.25 KiB SMEM (2 CTAs/SM!) + TRI36 4x4 GEMMs + 8-col coalesced DK_inout!
__global__ void __launch_bounds__(256, 2)
delta_v3_stage_a_bwd_kernel(
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ A_in,
    const float* __restrict__ BETA_in,
    const float* __restrict__ U_save,
    const float* __restrict__ W_save,
    const float* __restrict__ L_save,
    const float* __restrict__ DU_in,
    const float* __restrict__ DW_in,
    float* __restrict__ DK_inout,
    float* __restrict__ DV_out,
    float* __restrict__ DA_inout,
    float* __restrict__ DBETA_out,
    int N, int NC
) {
    constexpr int C = 32, D = 64, DP = 65, CP = 33;
    const int pid = blockIdx.x;
    const int pid_bh = pid / NC;
    const int c = pid % NC;
    const int tid = threadIdx.x;
    const int t0 = c * C;
    const int64_t bh_nd = static_cast<int64_t>(pid_bh) * N * D;
    const int64_t bh_n = static_cast<int64_t>(pid_bh) * N;
    const int64_t chunk_cd = static_cast<int64_t>(pid) * C * D;
    const int64_t chunk_cc = static_cast<int64_t>(pid) * C * C;

    __shared__ float matA[C][DP];
    __shared__ float matB[C][DP];
    __shared__ float L_or_dec[C][CP];
    __shared__ float dL_s[C][CP];
    __shared__ float W_a[C][CP];
    __shared__ float a_s[C], beta_s[C], pref_s[C], da_s[C], db_l_s[C];

    for (int idx = tid; idx < C * C; idx += 256) {
        L_or_dec[idx >> 5][idx & 31] = L_save[chunk_cc + idx];
        dL_s[idx >> 5][idx & 31] = 0.0f;
        W_a[idx >> 5][idx & 31] = 0.0f;
    }
    for (int idx = tid; idx < C * D; idx += 256) {
        matA[idx >> 6][idx & 63] = DU_in[chunk_cd + idx];
        matB[idx >> 6][idx & 63] = U_save[chunk_cd + idx];
    }
    if (tid < C) {
        int t = t0 + tid;
        a_s[tid] = (t < N) ? A_in[bh_n + t] : 1.0f;
        beta_s[tid] = (t < N) ? BETA_in[bh_n + t] : 0.0f;
        da_s[tid] = (t < N) ? DA_inout[bh_n + t] : 0.0f;
        db_l_s[tid] = 0.0f;
    }
    __syncthreads();

    if (tid < D) {
        for (int i = C - 1; i >= 0; --i) {
            float val = matA[i][tid];
            for (int j = i + 1; j < C; ++j) val = __fmaf_rn(-L_or_dec[j][i], matA[j][tid], val);
            matA[i][tid] = val;
        }
    }
    __syncthreads();

    // TRI36 4x4 GEMM: dL = -dBU @ U^T
    if (tid < 144) {
        const int tile_id = tid >> 2, k_split = tid & 3;
        const unsigned mask = (tid < 128) ? 0xffffffffu : 0x0000ffffu;
        const uint8_t bibj = TRI36[tile_id];
        const int i0 = (bibj >> 3) * 4, j0 = (bibj & 7) * 4, k0 = k_split * 16;
        float cs[4][4] = {{0.f}};
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int d = k0 + k;
            float b0 = matB[j0 + 0][d], b1 = matB[j0 + 1][d], b2 = matB[j0 + 2][d], b3 = matB[j0 + 3][d];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float ai = matA[i0 + r][d];
                cs[r][0] = __fmaf_rn(ai, b0, cs[r][0]); cs[r][1] = __fmaf_rn(ai, b1, cs[r][1]);
                cs[r][2] = __fmaf_rn(ai, b2, cs[r][2]); cs[r][3] = __fmaf_rn(ai, b3, cs[r][3]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int col = 0; col < 4; ++col) {
                float v = cs[r][col];
                v += __shfl_down_sync(mask, v, 2, 4);
                v += __shfl_down_sync(mask, v, 1, 4);
                if (k_split == 0 && (j0 + col) < (i0 + r)) dL_s[i0 + r][j0 + col] = -v;
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < C * D; idx += 256) {
        int i = idx >> 6, j = idx & 63, t = t0 + i;
        matB[i][j] = (t < N) ? V[bh_nd + static_cast<int64_t>(t) * D + j] : 0.0f;
        if (t < N) DV_out[bh_nd + static_cast<int64_t>(t) * D + j] = beta_s[i] * matA[i][j];
    }
    __syncthreads();

    if (tid < C) {
        int t = t0 + tid;
        if (t < N) {
            float db_u = 0.0f;
            #pragma unroll
            for (int d_i = 0; d_i < D; ++d_i) db_u = __fmaf_rn(matA[tid][d_i], matB[tid][d_i], db_u);
            DBETA_out[bh_n + t] = db_u;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < C * D; idx += 256) {
        matA[idx >> 6][idx & 63] = DW_in[chunk_cd + idx];
        matB[idx >> 6][idx & 63] = W_save[chunk_cd + idx];
    }
    __syncthreads();

    if (tid < D) {
        for (int i = C - 1; i >= 0; --i) {
            float val = matA[i][tid];
            for (int j = i + 1; j < C; ++j) val = __fmaf_rn(-L_or_dec[j][i], matA[j][tid], val);
            matA[i][tid] = val;
        }
    }
    __syncthreads();

    // Reuse L_or_dec for dec_s while computing dL -= dBW @ W^T via TRI36 4x4 GEMM!
    compute_decay_and_prefix<C, CP>(a_s, pref_s, L_or_dec, tid);
    if (tid < 144) {
        const int tile_id = tid >> 2, k_split = tid & 3;
        const unsigned mask = (tid < 128) ? 0xffffffffu : 0x0000ffffu;
        const uint8_t bibj = TRI36[tile_id];
        const int i0 = (bibj >> 3) * 4, j0 = (bibj & 7) * 4, k0 = k_split * 16;
        float cs[4][4] = {{0.f}};
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int d = k0 + k;
            float b0 = matB[j0 + 0][d], b1 = matB[j0 + 1][d], b2 = matB[j0 + 2][d], b3 = matB[j0 + 3][d];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float ai = matA[i0 + r][d];
                cs[r][0] = __fmaf_rn(ai, b0, cs[r][0]); cs[r][1] = __fmaf_rn(ai, b1, cs[r][1]);
                cs[r][2] = __fmaf_rn(ai, b2, cs[r][2]); cs[r][3] = __fmaf_rn(ai, b3, cs[r][3]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int col = 0; col < 4; ++col) {
                float v = cs[r][col];
                v += __shfl_down_sync(mask, v, 2, 4);
                v += __shfl_down_sync(mask, v, 1, 4);
                if (k_split == 0 && (j0 + col) < (i0 + r)) dL_s[i0 + r][j0 + col] -= v;
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < C * D; idx += 256) {
        int i = idx >> 6, j = idx & 63, t = t0 + i;
        matB[i][j] = (t < N) ? K[bh_nd + static_cast<int64_t>(t) * D + j] : 0.0f;
    }
    __syncthreads();

    // TRI36 4x4 GEMM: kk = <K[i], K[j]> -> W_a[j+1][i] & row-batched db_l_s[i]
    if (tid < 144) {
        const int tile_id = tid >> 2, k_split = tid & 3;
        const unsigned mask = (tid < 128) ? 0xffffffffu : 0x0000ffffu;
        const uint8_t bibj = TRI36[tile_id];
        const int i0 = (bibj >> 3) * 4, j0 = (bibj & 7) * 4, k0 = k_split * 16;
        float ck[4][4] = {{0.f}};
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int d = k0 + k;
            float b0 = matB[j0 + 0][d], b1 = matB[j0 + 1][d], b2 = matB[j0 + 2][d], b3 = matB[j0 + 3][d];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float ai = matB[i0 + r][d];
                ck[r][0] = __fmaf_rn(ai, b0, ck[r][0]); ck[r][1] = __fmaf_rn(ai, b1, ck[r][1]);
                ck[r][2] = __fmaf_rn(ai, b2, ck[r][2]); ck[r][3] = __fmaf_rn(ai, b3, ck[r][3]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = i0 + r;
            float row_dbl = 0.0f;
            float bi = beta_s[i];
            #pragma unroll
            for (int col = 0; col < 4; ++col) {
                int j = j0 + col;
                float kk = ck[r][col];
                kk += __shfl_down_sync(mask, kk, 2, 4);
                kk += __shfl_down_sync(mask, kk, 1, 4);
                if (k_split == 0 && j < i) {
                    float dl_kk = dL_s[i][j] * kk;
                    W_a[j + 1][i] = dl_kk * bi;
                    row_dbl = __fmaf_rn(dl_kk, L_or_dec[i][j], row_dbl);
                }
            }
            if (k_split == 0 && row_dbl != 0.0f) atomicAdd(&db_l_s[i], row_dbl);
        }
    }
    __syncthreads();

    if (tid < C) {
        float bw_k = 0.0f;
        #pragma unroll
        for (int d_i = 0; d_i < D; ++d_i) bw_k = __fmaf_rn(matA[tid][d_i], matB[tid][d_i], bw_k);
        W_a[0][tid] = beta_s[tid] * bw_k;
        int t = t0 + tid;
        if (t < N) DBETA_out[bh_n + t] += __fmaf_rn(pref_s[tid], bw_k, db_l_s[tid]);
    }

    // 8-column fused DK_inout per thread: 2 halves x float4 (100% coalesced LDG.128 + STG.128!)
    {
        const int i = tid >> 3;
        const int c4 = tid & 7;
        const int d0 = c4 * 4;
        const int t = t0 + i;
        if (t < N) {
            float dk_add[2][4];
            const float bpi = beta_s[i] * pref_s[i];
            const float bi = beta_s[i];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                dk_add[0][q] = bpi * matA[i][d0 + q];
                dk_add[1][q] = bpi * matA[i][32 + d0 + q];
            }
            for (int j = 0; j < i; ++j) {
                float c_ij = dL_s[i][j] * bi * L_or_dec[i][j];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    dk_add[0][q] = __fmaf_rn(c_ij, matB[j][d0 + q], dk_add[0][q]);
                    dk_add[1][q] = __fmaf_rn(c_ij, matB[j][32 + d0 + q], dk_add[1][q]);
                }
            }
            for (int rr = i + 1; rr < C; ++rr) {
                float c_ri = dL_s[rr][i] * beta_s[rr] * L_or_dec[rr][i];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    dk_add[0][q] = __fmaf_rn(c_ri, matB[rr][d0 + q], dk_add[0][q]);
                    dk_add[1][q] = __fmaf_rn(c_ri, matB[rr][32 + d0 + q], dk_add[1][q]);
                }
            }
            float4* __restrict__ DK4 = reinterpret_cast<float4*>(DK_inout);
            int64_t row_off4 = (bh_nd >> 2) + static_cast<int64_t>(t) * 16 + c4;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float4 cur = DK4[row_off4 + h * 8];
                DK4[row_off4 + h * 8] = make_float4(
                    cur.x + dk_add[h][0],
                    cur.y + dk_add[h][1],
                    cur.z + dk_add[h][2],
                    cur.w + dk_add[h][3]
                );
            }
        }
    }
    __syncthreads();

    accumulate_subrange_da<C, CP>(a_s, W_a, dL_s, da_s, tid, true);
    if (tid < C) {
        int t = t0 + tid;
        if (t < N) DA_inout[bh_n + t] = da_s[tid];
    }
}

// ============================================================================
// MODULE F: Fused Suffix Planner + SuffixCopyPointerV65 + Post-Mixer
//           (PerHeadRMSNorm + delta_gate + window + pointer -> mixed)
//           + DeepTerminalCopyReadoutV65 Weights
// ============================================================================

template <int MAX_N>
__global__ void suffix_plan_kernel(
    const int64_t* __restrict__ IDS,   // [B, N]
    int64_t* __restrict__ ROUTE,       // [B, N, 2]
    int N, int max_order
) {
    __shared__ int s[MAX_N];
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int64_t b_off = static_cast<int64_t>(b) * N;

    for (int idx = tid; idx < N; idx += 256) {
        s[idx] = static_cast<int>(IDS[b_off + idx]);
    }
    __syncthreads();

    const int i = blockIdx.x * 8 + (tid >> 5);
    if (i >= N) return;

    int a = -1, c = -1;
    const int tok_i = s[i];
    const int tok_im1 = (i >= 1) ? s[i - 1] : -1;
    const int tok_im2 = (i >= 2) ? s[i - 2] : -1;
    for (int j = lane; j + 1 < i; j += 32) {
        if (s[j] != tok_i) continue;
        int m = 1;
        if (max_order >= 2 && j >= 1 && s[j - 1] == tok_im1) {
            m = 2;
            if (max_order >= 3 && j >= 2 && s[j - 2] == tok_im2) {
                m = 3;
            }
        }
        int x = (m << 20) | (j + 1);
        c = max(c, min(a, x));
        a = max(a, x);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        int x = __shfl_down_sync(0xffffffffu, a, d);
        int y = __shfl_down_sync(0xffffffffu, c, d);
        c = max(max(c, y), min(a, x));
        a = max(a, x);
    }
    if (lane == 0) {
        int64_t out_off = (b_off + i) * 2;
        ROUTE[out_off + 0] = static_cast<int64_t>(a);
        ROUTE[out_off + 1] = static_cast<int64_t>(c);
    }
}

// 1-CTA inclusive log-prefix scan for N <= 1024 (4 elems/thread, 256 threads = 8 warps)
__global__ void pointer_logprefix_fwd_kernel(
    const float* __restrict__ KEEP_LOGIT, // [B, N]
    float* __restrict__ KEEP_OUT,         // [B, N]
    float* __restrict__ LOG_PREF_OUT,     // [B, N]
    int N
) {
    __shared__ float warp_tot[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t b_off = static_cast<int64_t>(b) * N;

    float v[4];
    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = tid * 4 + i;
        if (t < N) {
            float kp = fast_sigmoid(KEEP_LOGIT[b_off + t]);
            KEEP_OUT[b_off + t] = kp;
            float lk = logf(fmaxf(kp, 1e-6f));
            local_sum += lk;
        }
        v[i] = local_sum;
    }

    // Inclusive warp scan on local_sum
    float ws = local_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float n = __shfl_up_sync(0xffffffffu, ws, off);
        if (lane >= off) ws += n;
    }
    float lane_excl = ws - local_sum;
    if (lane == 31) warp_tot[warp_id] = ws;
    __syncthreads();

    if (warp_id == 0) {
        float wt = (lane < 8) ? warp_tot[lane] : 0.0f;
        float wscan = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            float n = __shfl_up_sync(0xffffffffu, wscan, off);
            if (lane >= off) wscan += n;
        }
        if (lane < 8) warp_tot[lane] = wscan - wt;  // exclusive warp prefix
    }
    __syncthreads();

    float base = warp_tot[warp_id] + lane_excl;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = tid * 4 + i;
        if (t < N) {
            LOG_PREF_OUT[b_off + t] = base + v[i];
        }
    }
}

// 1-CTA reverse suffix sum for N <= 1024: d_keep_logit[t] = (keep > 1e-6 ? 1-keep : 0) * sum_{j>=t} d_lp[j]
__global__ void pointer_logprefix_bwd_kernel(
    const float* __restrict__ KEEP_IN,    // [B, N]
    const float* __restrict__ D_LP_IN,    // [B, N]
    float* __restrict__ D_KEEP_LOGIT_OUT, // [B, N]
    int N
) {
    __shared__ float warp_tot[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t b_off = static_cast<int64_t>(b) * N;

    float v[4];
    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 3; i >= 0; --i) {
        int t = tid * 4 + i;
        if (t < N) local_sum += D_LP_IN[b_off + t];
        v[i] = local_sum;
    }

    // Reverse inclusive warp scan (sum over lanes >= lane)
    float ws = local_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float n = __shfl_down_sync(0xffffffffu, ws, off);
        if (lane + off < 32) ws += n;
    }
    float lane_excl = ws - local_sum;
    if (lane == 0) warp_tot[warp_id] = ws;
    __syncthreads();

    if (warp_id == 0) {
        float wt = (lane < 8) ? warp_tot[lane] : 0.0f;
        float wscan = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            float n = __shfl_down_sync(0xffffffffu, wscan, off);
            if (lane + off < 8) wscan += n;
        }
        if (lane < 8) warp_tot[lane] = wscan - wt;  // exclusive reverse suffix
    }
    __syncthreads();

    float base = warp_tot[warp_id] + lane_excl;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = tid * 4 + i;
        if (t < N) {
            float kp = KEEP_IN[b_off + t];
            float d_lk = base + v[i];
            D_KEEP_LOGIT_OUT[b_off + t] = (kp > 1e-6f) ? (d_lk * (1.0f - kp)) : 0.0f;
        }
    }
}

// Fused Post-Mixer + SuffixCopyPointerV65 Forward:
//   mixed[b, t, :] = window[b, :, t, :] + delta_gate[b, t, :] * PerHeadRMSNorm(delta[b, :, t, :])
//                    + (HAS_POINTER ? w0*x[s0] + w1*x[s1] : 0)
// Grid = (B, ceil(N / 8)), Block = 256 (8 warps = 1 warp/token), D_HEAD in {32, 64}.
template <typename X_T, int D_HEAD, bool HAS_POINTER, bool SAVE_BWD>
__global__ void mixer_post_pointer_fwd_kernel(
    const X_T* __restrict__ X_NORM,         // [B, N, H*D_HEAD]
    const float* __restrict__ WINDOW,       // [B, H, N, D_HEAD]
    const float* __restrict__ DELTA,        // [B, H, N, D_HEAD]
    const float* __restrict__ DNORM_W,      // [H, D_HEAD]
    const float* __restrict__ DGATE_VAL,    // [B, N, H*D_HEAD]
    const int64_t* __restrict__ ROUTE,      // [B, N, 2] or nullptr
    const float* __restrict__ READ_TERM,    // [B, N] or nullptr
    const float* __restrict__ BIAS_TABLE,   // [3, 2] or nullptr
    const float* __restrict__ LOG_PREF,     // [B, N] or nullptr
    X_T* __restrict__ MIXED_OUT,            // [B, N, H*D_HEAD]
    float* __restrict__ DINV_RMS_SAVE,      // [B, H, N] or nullptr
    float* __restrict__ PTR_W_SAVE,         // [B, N, 2] or nullptr
    float* __restrict__ PTR_PI_SAVE,        // [B, N, 2] or nullptr
    float* __restrict__ PTR_ERASE_SAVE,     // [B, N, 2] or nullptr
    int H, int N
) {
    static_assert(D_HEAD == 32 || D_HEAD == 64, "D_HEAD must be 32 or 64");
    constexpr int R_LANES = D_HEAD / 32;

    const int b = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y * 8 + warp_id;
    if (t >= N) return;

    const int dim = H * D_HEAD;
    const int64_t b_nd = static_cast<int64_t>(b) * N * dim;
    const int64_t bt_d = b_nd + static_cast<int64_t>(t) * dim;
    const int64_t b_n = static_cast<int64_t>(b) * N;

    // Step 1 (if HAS_POINTER): compute pointer weights w0, w1 in 1 warp!
    bool valid0 = false, valid1 = false;
    int slot0 = -1, slot1 = -1;
    float w0 = 0.0f, w1 = 0.0f;
    if constexpr (HAS_POINTER) {
        const int64_t r0 = ROUTE[(b_n + t) * 2 + 0];
        const int64_t r1 = ROUTE[(b_n + t) * 2 + 1];
        const int raw_s0 = (r0 >= 0) ? static_cast<int>(r0 & 0xFFFFFLL) : -1;
        const int raw_s1 = (r1 >= 0) ? static_cast<int>(r1 & 0xFFFFFLL) : -1;
        valid0 = (r0 >= 0) && (raw_s0 >= 0) && (raw_s0 < N);
        valid1 = (r1 >= 0) && (raw_s1 >= 0) && (raw_s1 < N);
        slot0 = valid0 ? raw_s0 : -1;
        slot1 = valid1 ? raw_s1 : -1;
        const int m0 = valid0 ? max(0, min(N, static_cast<int>(r0 >> 20))) : 0;
        const int m1 = valid1 ? max(0, min(N, static_cast<int>(r1 >> 20))) : 0;
        const int c_idx = (valid0 && valid1) ? 1 : 0;
        const int m_idx0 = max(0, min(2, m0 - 1));
        const int m_idx1 = max(0, min(2, m1 - 1));
        const int q_ctx0 = t - m0, s_ctx0 = slot0 - 1 - m0;
        const int q_ctx1 = t - m1, s_ctx1 = slot1 - 1 - m1;
        const bool cv0 = valid0 && (q_ctx0 >= 0) && (q_ctx0 < N) && (s_ctx0 >= 0) && (s_ctx0 < N);
        const bool cv1 = valid1 && (q_ctx1 >= 0) && (q_ctx1 < N) && (s_ctx1 >= 0) && (s_ctx1 < N);

        float dot0 = 0.0f, dot1 = 0.0f;
        if (cv0) {
            const X_T* pq = X_NORM + b_nd + static_cast<int64_t>(q_ctx0) * dim;
            const X_T* ps = X_NORM + b_nd + static_cast<int64_t>(s_ctx0) * dim;
            for (int c = lane; c < dim; c += 32) dot0 += to_f32<X_T>(pq[c]) * to_f32<X_T>(ps[c]);
        }
        if (cv1) {
            const X_T* pq = X_NORM + b_nd + static_cast<int64_t>(q_ctx1) * dim;
            const X_T* ps = X_NORM + b_nd + static_cast<int64_t>(s_ctx1) * dim;
            for (int c = lane; c < dim; c += 32) dot1 += to_f32<X_T>(pq[c]) * to_f32<X_T>(ps[c]);
        }
        float inv_dim = 1.0f / static_cast<float>(dim);
        float rho0 = cv0 ? (warp_allreduce_sum(dot0) * inv_dim) : 0.0f;
        float rho1 = cv1 ? (warp_allreduce_sum(dot1) * inv_dim) : 0.0f;

        float rt = READ_TERM[b_n + t];
        float sc0 = valid0 ? (rt + BIAS_TABLE[m_idx0 * 2 + c_idx] + rho0) : -1e30f;
        float sc1 = valid1 ? (rt + BIAS_TABLE[m_idx1 * 2 + c_idx] + rho1) : -1e30f;
        float mmax = fmaxf(0.0f, fmaxf(sc0, sc1));
        float en = expf(0.0f - mmax);
        float e0 = valid0 ? expf(sc0 - mmax) : 0.0f;
        float e1 = valid1 ? expf(sc1 - mmax) : 0.0f;
        float inv_z = 1.0f / (en + e0 + e1);
        float pi0 = e0 * inv_z;
        float pi1 = e1 * inv_z;

        float lp_t = LOG_PREF[b_n + t];
        float er0 = valid0 ? expf(fminf(0.0f, fmaxf(-30.0f, lp_t - LOG_PREF[b_n + slot0]))) : 0.0f;
        float er1 = valid1 ? expf(fminf(0.0f, fmaxf(-30.0f, lp_t - LOG_PREF[b_n + slot1]))) : 0.0f;
        w0 = pi0 * er0;
        w1 = pi1 * er1;

        if constexpr (SAVE_BWD) {
            if (lane == 0) {
                int64_t o2 = (b_n + t) * 2;
                PTR_W_SAVE[o2 + 0] = w0;
                PTR_W_SAVE[o2 + 1] = w1;
                PTR_PI_SAVE[o2 + 0] = pi0;
                PTR_PI_SAVE[o2 + 1] = pi1;
                PTR_ERASE_SAVE[o2 + 0] = er0;
                PTR_ERASE_SAVE[o2 + 1] = er1;
            }
        }
    }

    // Step 2: PerHeadRMSNorm(delta) * delta_gate + window + pointer -> MIXED_OUT
    for (int h = 0; h < H; ++h) {
        const int64_t bh_nd = (static_cast<int64_t>(b) * H + h) * N * D_HEAD + static_cast<int64_t>(t) * D_HEAD;
        float dv[R_LANES];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int r = 0; r < R_LANES; ++r) {
            float v = DELTA[bh_nd + lane + r * 32];
            dv[r] = v;
            sum_sq += v * v;
        }
        float inv_rms = rsqrtf(warp_allreduce_sum(sum_sq) / static_cast<float>(D_HEAD) + 1e-6f);
        if constexpr (SAVE_BWD) {
            if (lane == 0) {
                DINV_RMS_SAVE[(static_cast<int64_t>(b) * H + h) * N + t] = inv_rms;
            }
        }
        #pragma unroll
        for (int r = 0; r < R_LANES; ++r) {
            int c_h = lane + r * 32;
            int c_all = h * D_HEAD + c_h;
            float d_normed = dv[r] * inv_rms * DNORM_W[h * D_HEAD + c_h];
            float mix = WINDOW[bh_nd + c_h] + DGATE_VAL[bt_d + c_all] * d_normed;
            if constexpr (HAS_POINTER) {
                if (valid0) mix += w0 * to_f32<X_T>(X_NORM[b_nd + static_cast<int64_t>(slot0) * dim + c_all]);
                if (valid1) mix += w1 * to_f32<X_T>(X_NORM[b_nd + static_cast<int64_t>(slot1) * dim + c_all]);
            }
            MIXED_OUT[bt_d + c_all] = from_f32<X_T>(mix);
        }
    }
}

// Fused Post-Mixer + SuffixCopyPointerV65 Backward:
// Destroys PyTorch's 29.4 ms `indexing_backward_kernel_stride_1` via coalesced 32-lane L2 atomics!
// Processes TILE_T=32 tokens/CTA (4 tokens/warp) and CTA-reduces DDNORM_W & DBIAS in SMEM
// (32x fewer global atomics on parameter gradients, 4.1 KiB SMEM!).
template <typename X_T, int D_HEAD, bool HAS_POINTER>
__global__ void mixer_post_pointer_bwd_kernel(
    const X_T* __restrict__ X_NORM,
    const float* __restrict__ DELTA,
    const float* __restrict__ DNORM_W,
    const float* __restrict__ DGATE_VAL,
    const float* __restrict__ DINV_RMS,
    const int64_t* __restrict__ ROUTE,
    const float* __restrict__ LOG_PREF,
    const float* __restrict__ PTR_W,
    const float* __restrict__ PTR_PI,
    const float* __restrict__ PTR_ERASE,
    const float* __restrict__ DMIXED_IN,    // [B, N, H*D_HEAD] FP32
    float* __restrict__ DWINDOW_OUT,        // [B, H, N, D_HEAD]
    float* __restrict__ DDELTA_OUT,         // [B, H, N, D_HEAD]
    float* __restrict__ DDNORM_W_OUT,       // [H, D_HEAD] (zero-init, atomicAdd)
    float* __restrict__ DDGATE_VAL_OUT,     // [B, N, H*D_HEAD]
    float* __restrict__ DX_OUT,             // [B, N, H*D_HEAD] (zero-init, atomicAdd if HAS_POINTER)
    float* __restrict__ DREAD_OUT,          // [B, N]
    float* __restrict__ DBIAS_OUT,          // [3, 2] (zero-init, atomicAdd)
    float* __restrict__ DLOG_PREF_OUT,      // [B, N] (zero-init, atomicAdd)
    int H, int N
) {
    static_assert(D_HEAD == 32 || D_HEAD == 64, "D_HEAD must be 32 or 64");
    constexpr int R_LANES = D_HEAD / 32;
    constexpr int TILE_T = 32;

    __shared__ float ddnw_s[1024];
    __shared__ float dbias_s[6];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int t0 = blockIdx.y * TILE_T;
    const int dim = H * D_HEAD;
    const int64_t b_nd = static_cast<int64_t>(b) * N * dim;
    const int64_t b_n = static_cast<int64_t>(b) * N;

    for (int c = tid; c < dim; c += 256) ddnw_s[c] = 0.0f;
    if constexpr (HAS_POINTER) {
        if (tid < 6) dbias_s[tid] = 0.0f;
    }
    __syncthreads();

    for (int p = 0; p < 4; ++p) {
        const int t = t0 + warp_id + p * 8;
        if (t >= N) continue;
        const int64_t bt_d = b_nd + static_cast<int64_t>(t) * dim;

        // Step 1: Window, Delta (PerHeadRMSNorm), DeltaGate backward
        for (int h = 0; h < H; ++h) {
            const int64_t bh_nd = (static_cast<int64_t>(b) * H + h) * N * D_HEAD + static_cast<int64_t>(t) * D_HEAD;
            const float inv_rms = DINV_RMS[(static_cast<int64_t>(b) * H + h) * N + t];
            float dv[R_LANES], d_dn[R_LANES];
            float dot = 0.0f;
            #pragma unroll
            for (int r = 0; r < R_LANES; ++r) {
                int c_h = lane + r * 32;
                int c_all = h * D_HEAD + c_h;
                float dm_v = DMIXED_IN[bt_d + c_all];
                DWINDOW_OUT[bh_nd + c_h] = dm_v;
                float del_v = DELTA[bh_nd + c_h];
                dv[r] = del_v;
                float w_h = DNORM_W[c_all];
                float dg_v = DGATE_VAL[bt_d + c_all];
                DDGATE_VAL_OUT[bt_d + c_all] = dm_v * (del_v * inv_rms * w_h);
                float d_n = dm_v * dg_v;
                d_dn[r] = d_n;
                dot += d_n * w_h * del_v;
                atomicAdd(&ddnw_s[c_all], d_n * del_v * inv_rms);
            }
            float coeff = warp_allreduce_sum(dot) * (inv_rms * inv_rms * inv_rms) / static_cast<float>(D_HEAD);
            #pragma unroll
            for (int r = 0; r < R_LANES; ++r) {
                int c_h = lane + r * 32;
                DDELTA_OUT[bh_nd + c_h] = d_dn[r] * DNORM_W[h * D_HEAD + c_h] * inv_rms - dv[r] * coeff;
            }
        }

        // Step 2 (if HAS_POINTER): exact coalesced warp backward for SuffixCopyPointerV65!
        if constexpr (HAS_POINTER) {
            const int64_t o2 = (b_n + t) * 2;
            const int64_t r0 = ROUTE[o2 + 0];
            const int64_t r1 = ROUTE[o2 + 1];
            const int raw_s0 = (r0 >= 0) ? static_cast<int>(r0 & 0xFFFFFLL) : -1;
            const int raw_s1 = (r1 >= 0) ? static_cast<int>(r1 & 0xFFFFFLL) : -1;
            const bool valid0 = (r0 >= 0) && (raw_s0 >= 0) && (raw_s0 < N);
            const bool valid1 = (r1 >= 0) && (raw_s1 >= 0) && (raw_s1 < N);
            const int slot0 = valid0 ? raw_s0 : -1;
            const int slot1 = valid1 ? raw_s1 : -1;
            const int m0 = valid0 ? max(0, min(N, static_cast<int>(r0 >> 20))) : 0;
            const int m1 = valid1 ? max(0, min(N, static_cast<int>(r1 >> 20))) : 0;
            const int c_idx = (valid0 && valid1) ? 1 : 0;
            const int m_idx0 = max(0, min(2, m0 - 1));
            const int m_idx1 = max(0, min(2, m1 - 1));

            const float w0 = PTR_W[o2 + 0], w1 = PTR_W[o2 + 1];
            const float pi0 = PTR_PI[o2 + 0], pi1 = PTR_PI[o2 + 1];
            const float er0 = PTR_ERASE[o2 + 0], er1 = PTR_ERASE[o2 + 1];

            float dw0_acc = 0.0f, dw1_acc = 0.0f;
            if (valid0) {
                const int64_t s0_off = b_nd + static_cast<int64_t>(slot0) * dim;
                for (int c = lane; c < dim; c += 32) {
                    float dmv = DMIXED_IN[bt_d + c];
                    dw0_acc += dmv * to_f32<X_T>(X_NORM[s0_off + c]);
                    atomicAdd(&DX_OUT[s0_off + c], w0 * dmv);
                }
            }
            if (valid1) {
                const int64_t s1_off = b_nd + static_cast<int64_t>(slot1) * dim;
                for (int c = lane; c < dim; c += 32) {
                    float dmv = DMIXED_IN[bt_d + c];
                    dw1_acc += dmv * to_f32<X_T>(X_NORM[s1_off + c]);
                    atomicAdd(&DX_OUT[s1_off + c], w1 * dmv);
                }
            }
            float dw0 = valid0 ? warp_allreduce_sum(dw0_acc) : 0.0f;
            float dw1 = valid1 ? warp_allreduce_sum(dw1_acc) : 0.0f;

            float dpi0 = dw0 * er0, dpi1 = dw1 * er1;
            float dot_pi = dpi0 * pi0 + dpi1 * pi1;
            float dsc0 = valid0 ? (pi0 * (dpi0 - dot_pi)) : 0.0f;
            float dsc1 = valid1 ? (pi1 * (dpi1 - dot_pi)) : 0.0f;

            if (lane == 0) {
                DREAD_OUT[b_n + t] = dsc0 + dsc1;
                if (valid0 && dsc0 != 0.0f) atomicAdd(&dbias_s[m_idx0 * 2 + c_idx], dsc0);
                if (valid1 && dsc1 != 0.0f) atomicAdd(&dbias_s[m_idx1 * 2 + c_idx], dsc1);
                float lp_t = LOG_PREF[b_n + t];
                float d_lp_self = 0.0f;
                if (valid0) {
                    float diff0 = lp_t - LOG_PREF[b_n + slot0];
                    if (diff0 > -30.0f && diff0 < 0.0f) {
                        float dd0 = (dw0 * pi0) * er0;
                        d_lp_self += dd0;
                        atomicAdd(&DLOG_PREF_OUT[b_n + slot0], -dd0);
                    }
                }
                if (valid1) {
                    float diff1 = lp_t - LOG_PREF[b_n + slot1];
                    if (diff1 > -30.0f && diff1 < 0.0f) {
                        float dd1 = (dw1 * pi1) * er1;
                        d_lp_self += dd1;
                        atomicAdd(&DLOG_PREF_OUT[b_n + slot1], -dd1);
                    }
                }
                if (d_lp_self != 0.0f) {
                    atomicAdd(&DLOG_PREF_OUT[b_n + t], d_lp_self);
                }
            }

            const float inv_dim = 1.0f / static_cast<float>(dim);
            const int q_ctx0 = t - m0, s_ctx0 = slot0 - 1 - m0;
            if (valid0 && q_ctx0 >= 0 && q_ctx0 < N && s_ctx0 >= 0 && s_ctx0 < N && dsc0 != 0.0f) {
                float sc = dsc0 * inv_dim;
                int64_t qo = b_nd + static_cast<int64_t>(q_ctx0) * dim;
                int64_t so = b_nd + static_cast<int64_t>(s_ctx0) * dim;
                for (int c = lane; c < dim; c += 32) {
                    float qv = to_f32<X_T>(X_NORM[qo + c]);
                    float sv = to_f32<X_T>(X_NORM[so + c]);
                    atomicAdd(&DX_OUT[qo + c], sc * sv);
                    atomicAdd(&DX_OUT[so + c], sc * qv);
                }
            }
            const int q_ctx1 = t - m1, s_ctx1 = slot1 - 1 - m1;
            if (valid1 && q_ctx1 >= 0 && q_ctx1 < N && s_ctx1 >= 0 && s_ctx1 < N && dsc1 != 0.0f) {
                float sc = dsc1 * inv_dim;
                int64_t qo = b_nd + static_cast<int64_t>(q_ctx1) * dim;
                int64_t so = b_nd + static_cast<int64_t>(s_ctx1) * dim;
                for (int c = lane; c < dim; c += 32) {
                    float qv = to_f32<X_T>(X_NORM[qo + c]);
                    float sv = to_f32<X_T>(X_NORM[so + c]);
                    atomicAdd(&DX_OUT[qo + c], sc * sv);
                    atomicAdd(&DX_OUT[so + c], sc * qv);
                }
            }
        }
    }

    __syncthreads();

    for (int c = tid; c < dim; c += 256) {
        atomicAdd(&DDNORM_W_OUT[c], ddnw_s[c]);
    }
    if constexpr (HAS_POINTER) {
        if (tid < 6 && dbias_s[tid] != 0.0f) {
            atomicAdd(&DBIAS_OUT[tid], dbias_s[tid]);
        }
    }
}

// Standalone Pointer-Weights-Only Forward & Backward (for DeepTerminalCopyReadoutV65!)
template <typename X_T>
__global__ void pointer_weights_only_fwd_kernel(
    const X_T* __restrict__ X_NORM,
    const int64_t* __restrict__ ROUTE,
    const float* __restrict__ READ_TERM,
    const float* __restrict__ BIAS_TABLE,
    const float* __restrict__ LOG_PREF,
    float* __restrict__ PTR_W_OUT,
    float* __restrict__ PTR_PI_OUT,
    float* __restrict__ PTR_ERASE_OUT,
    int dim, int N
) {
    const int b = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y * 8 + warp_id;
    if (t >= N) return;

    const int64_t b_nd = static_cast<int64_t>(b) * N * dim;
    const int64_t b_n = static_cast<int64_t>(b) * N;
    const int64_t o2 = (b_n + t) * 2;
    const int64_t r0 = ROUTE[o2 + 0];
    const int64_t r1 = ROUTE[o2 + 1];
    const int raw_s0 = (r0 >= 0) ? static_cast<int>(r0 & 0xFFFFFLL) : -1;
    const int raw_s1 = (r1 >= 0) ? static_cast<int>(r1 & 0xFFFFFLL) : -1;
    const bool valid0 = (r0 >= 0) && (raw_s0 >= 0) && (raw_s0 < N);
    const bool valid1 = (r1 >= 0) && (raw_s1 >= 0) && (raw_s1 < N);
    const int slot0 = valid0 ? raw_s0 : -1;
    const int slot1 = valid1 ? raw_s1 : -1;
    const int m0 = valid0 ? max(0, min(N, static_cast<int>(r0 >> 20))) : 0;
    const int m1 = valid1 ? max(0, min(N, static_cast<int>(r1 >> 20))) : 0;
    const int c_idx = (valid0 && valid1) ? 1 : 0;
    const int m_idx0 = max(0, min(2, m0 - 1));
    const int m_idx1 = max(0, min(2, m1 - 1));
    const int q_ctx0 = t - m0, s_ctx0 = slot0 - 1 - m0;
    const int q_ctx1 = t - m1, s_ctx1 = slot1 - 1 - m1;
    const bool cv0 = valid0 && (q_ctx0 >= 0) && (q_ctx0 < N) && (s_ctx0 >= 0) && (s_ctx0 < N);
    const bool cv1 = valid1 && (q_ctx1 >= 0) && (q_ctx1 < N) && (s_ctx1 >= 0) && (s_ctx1 < N);

    float dot0 = 0.0f, dot1 = 0.0f;
    if (cv0) {
        const X_T* pq = X_NORM + b_nd + static_cast<int64_t>(q_ctx0) * dim;
        const X_T* ps = X_NORM + b_nd + static_cast<int64_t>(s_ctx0) * dim;
        for (int c = lane; c < dim; c += 32) dot0 += to_f32<X_T>(pq[c]) * to_f32<X_T>(ps[c]);
    }
    if (cv1) {
        const X_T* pq = X_NORM + b_nd + static_cast<int64_t>(q_ctx1) * dim;
        const X_T* ps = X_NORM + b_nd + static_cast<int64_t>(s_ctx1) * dim;
        for (int c = lane; c < dim; c += 32) dot1 += to_f32<X_T>(pq[c]) * to_f32<X_T>(ps[c]);
    }
    float inv_dim = 1.0f / static_cast<float>(dim);
    float rho0 = cv0 ? (warp_allreduce_sum(dot0) * inv_dim) : 0.0f;
    float rho1 = cv1 ? (warp_allreduce_sum(dot1) * inv_dim) : 0.0f;

    float rt = READ_TERM[b_n + t];
    float sc0 = valid0 ? (rt + BIAS_TABLE[m_idx0 * 2 + c_idx] + rho0) : -1e30f;
    float sc1 = valid1 ? (rt + BIAS_TABLE[m_idx1 * 2 + c_idx] + rho1) : -1e30f;
    float mmax = fmaxf(0.0f, fmaxf(sc0, sc1));
    float en = expf(0.0f - mmax);
    float e0 = valid0 ? expf(sc0 - mmax) : 0.0f;
    float e1 = valid1 ? expf(sc1 - mmax) : 0.0f;
    float inv_z = 1.0f / (en + e0 + e1);
    float pi0 = e0 * inv_z;
    float pi1 = e1 * inv_z;

    float lp_t = LOG_PREF[b_n + t];
    float er0 = valid0 ? expf(fminf(0.0f, fmaxf(-30.0f, lp_t - LOG_PREF[b_n + slot0]))) : 0.0f;
    float er1 = valid1 ? expf(fminf(0.0f, fmaxf(-30.0f, lp_t - LOG_PREF[b_n + slot1]))) : 0.0f;
    if (lane == 0) {
        PTR_W_OUT[o2 + 0] = pi0 * er0;
        PTR_W_OUT[o2 + 1] = pi1 * er1;
        PTR_PI_OUT[o2 + 0] = pi0;
        PTR_PI_OUT[o2 + 1] = pi1;
        PTR_ERASE_OUT[o2 + 0] = er0;
        PTR_ERASE_OUT[o2 + 1] = er1;
    }
}

template <typename X_T>
__global__ void pointer_weights_only_bwd_kernel(
    const X_T* __restrict__ X_NORM,
    const int64_t* __restrict__ ROUTE,
    const float* __restrict__ LOG_PREF,
    const float* __restrict__ PTR_PI,
    const float* __restrict__ PTR_ERASE,
    const float* __restrict__ DW_IN,
    float* __restrict__ DX_OUT,
    float* __restrict__ DREAD_OUT,
    float* __restrict__ DBIAS_OUT,
    float* __restrict__ DLOG_PREF_OUT,
    int dim, int N
) {
    constexpr int TILE_T = 32;
    __shared__ float dbias_s[6];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int t0 = blockIdx.y * TILE_T;
    const int64_t b_nd = static_cast<int64_t>(b) * N * dim;
    const int64_t b_n = static_cast<int64_t>(b) * N;

    if (tid < 6) dbias_s[tid] = 0.0f;
    __syncthreads();

    for (int p = 0; p < 4; ++p) {
        const int t = t0 + warp_id + p * 8;
        if (t >= N) continue;

        const int64_t o2 = (b_n + t) * 2;
        const int64_t r0 = ROUTE[o2 + 0];
        const int64_t r1 = ROUTE[o2 + 1];
        const int raw_s0 = (r0 >= 0) ? static_cast<int>(r0 & 0xFFFFFLL) : -1;
        const int raw_s1 = (r1 >= 0) ? static_cast<int>(r1 & 0xFFFFFLL) : -1;
        const bool valid0 = (r0 >= 0) && (raw_s0 >= 0) && (raw_s0 < N);
        const bool valid1 = (r1 >= 0) && (raw_s1 >= 0) && (raw_s1 < N);
        const int slot0 = valid0 ? raw_s0 : -1;
        const int slot1 = valid1 ? raw_s1 : -1;
        const int m0 = valid0 ? max(0, min(N, static_cast<int>(r0 >> 20))) : 0;
        const int m1 = valid1 ? max(0, min(N, static_cast<int>(r1 >> 20))) : 0;
        const int c_idx = (valid0 && valid1) ? 1 : 0;
        const int m_idx0 = max(0, min(2, m0 - 1));
        const int m_idx1 = max(0, min(2, m1 - 1));

        const float dw0 = valid0 ? DW_IN[o2 + 0] : 0.0f;
        const float dw1 = valid1 ? DW_IN[o2 + 1] : 0.0f;
        const float pi0 = PTR_PI[o2 + 0], pi1 = PTR_PI[o2 + 1];
        const float er0 = PTR_ERASE[o2 + 0], er1 = PTR_ERASE[o2 + 1];

        float dpi0 = dw0 * er0, dpi1 = dw1 * er1;
        float dot_pi = dpi0 * pi0 + dpi1 * pi1;
        float dsc0 = valid0 ? (pi0 * (dpi0 - dot_pi)) : 0.0f;
        float dsc1 = valid1 ? (pi1 * (dpi1 - dot_pi)) : 0.0f;

        if (lane == 0) {
            DREAD_OUT[b_n + t] = dsc0 + dsc1;
            if (valid0 && dsc0 != 0.0f) atomicAdd(&dbias_s[m_idx0 * 2 + c_idx], dsc0);
            if (valid1 && dsc1 != 0.0f) atomicAdd(&dbias_s[m_idx1 * 2 + c_idx], dsc1);
            float lp_t = LOG_PREF[b_n + t];
            float d_lp_self = 0.0f;
            if (valid0) {
                float diff0 = lp_t - LOG_PREF[b_n + slot0];
                if (diff0 > -30.0f && diff0 < 0.0f) {
                    float dd0 = (dw0 * pi0) * er0;
                    d_lp_self += dd0;
                    atomicAdd(&DLOG_PREF_OUT[b_n + slot0], -dd0);
                }
            }
            if (valid1) {
                float diff1 = lp_t - LOG_PREF[b_n + slot1];
                if (diff1 > -30.0f && diff1 < 0.0f) {
                    float dd1 = (dw1 * pi1) * er1;
                    d_lp_self += dd1;
                    atomicAdd(&DLOG_PREF_OUT[b_n + slot1], -dd1);
                }
            }
            if (d_lp_self != 0.0f) atomicAdd(&DLOG_PREF_OUT[b_n + t], d_lp_self);
        }

        const float inv_dim = 1.0f / static_cast<float>(dim);
        const int q_ctx0 = t - m0, s_ctx0 = slot0 - 1 - m0;
        if (valid0 && q_ctx0 >= 0 && q_ctx0 < N && s_ctx0 >= 0 && s_ctx0 < N && dsc0 != 0.0f) {
            float sc = dsc0 * inv_dim;
            int64_t qo = b_nd + static_cast<int64_t>(q_ctx0) * dim;
            int64_t so = b_nd + static_cast<int64_t>(s_ctx0) * dim;
            for (int c = lane; c < dim; c += 32) {
                atomicAdd(&DX_OUT[qo + c], sc * to_f32<X_T>(X_NORM[so + c]));
                atomicAdd(&DX_OUT[so + c], sc * to_f32<X_T>(X_NORM[qo + c]));
            }
        }
        const int q_ctx1 = t - m1, s_ctx1 = slot1 - 1 - m1;
        if (valid1 && q_ctx1 >= 0 && q_ctx1 < N && s_ctx1 >= 0 && s_ctx1 < N && dsc1 != 0.0f) {
            float sc = dsc1 * inv_dim;
            int64_t qo = b_nd + static_cast<int64_t>(q_ctx1) * dim;
            int64_t so = b_nd + static_cast<int64_t>(s_ctx1) * dim;
            for (int c = lane; c < dim; c += 32) {
                atomicAdd(&DX_OUT[qo + c], sc * to_f32<X_T>(X_NORM[so + c]));
                atomicAdd(&DX_OUT[so + c], sc * to_f32<X_T>(X_NORM[qo + c]));
            }
        }
    }

    __syncthreads();
    if (tid < 6 && dbias_s[tid] != 0.0f) {
        atomicAdd(&DBIAS_OUT[tid], dbias_s[tid]);
    }
}

// C++17 dispatch helpers for post-mixer + pointer kernels
template <typename XT, int DH>
static void launch_post_fwd(
    dim3 grid, cudaStream_t stream,
    const torch::Tensor& x_norm, const torch::Tensor& window, const torch::Tensor& delta,
    const torch::Tensor& dnorm_w, const torch::Tensor& dgate_val,
    const int64_t* rp, const float* rtp, const float* btp, const float* lpp,
    torch::Tensor& mixed, float* dinvp, float* pwp, float* ppip, float* perp,
    int H, int N, bool has_pointer, bool save_bwd
) {
    const XT* xp = reinterpret_cast<const XT*>(x_norm.data_ptr());
    XT* mp = reinterpret_cast<XT*>(mixed.data_ptr());
    if (has_pointer && save_bwd) {
        mixer_post_pointer_fwd_kernel<XT, DH, true, true><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(), dgate_val.data_ptr<float>(),
            rp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    } else if (has_pointer && !save_bwd) {
        mixer_post_pointer_fwd_kernel<XT, DH, true, false><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(), dgate_val.data_ptr<float>(),
            rp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    } else if (!has_pointer && save_bwd) {
        mixer_post_pointer_fwd_kernel<XT, DH, false, true><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(), dgate_val.data_ptr<float>(),
            rp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    } else {
        mixer_post_pointer_fwd_kernel<XT, DH, false, false><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(), dgate_val.data_ptr<float>(),
            rp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    }
}

template <typename XT, int DH>
static void launch_post_bwd(
    dim3 grid, cudaStream_t stream,
    const torch::Tensor& x_norm, const torch::Tensor& delta, const torch::Tensor& dnorm_w,
    const torch::Tensor& dgate_val, const torch::Tensor& dinv_rms,
    const int64_t* rp, const float* lpp, const float* pwp, const float* ppip, const float* perp,
    const torch::Tensor& dmixed, torch::Tensor& dwin, torch::Tensor& ddel,
    torch::Tensor& ddnorm_w, torch::Tensor& ddgate,
    float* dxp, float* drp, float* dbp, float* dlpp,
    int H, int N, bool has_pointer
) {
    const XT* xp = reinterpret_cast<const XT*>(x_norm.data_ptr());
    if (has_pointer) {
        mixer_post_pointer_bwd_kernel<XT, DH, true><<<grid, 256, 0, stream>>>(
            xp, delta.data_ptr<float>(), dnorm_w.data_ptr<float>(), dgate_val.data_ptr<float>(), dinv_rms.data_ptr<float>(),
            rp, lpp, pwp, ppip, perp, dmixed.data_ptr<float>(), dwin.data_ptr<float>(), ddel.data_ptr<float>(),
            ddnorm_w.data_ptr<float>(), ddgate.data_ptr<float>(), dxp, drp, dbp, dlpp, H, N
        );
    } else {
        mixer_post_pointer_bwd_kernel<XT, DH, false><<<grid, 256, 0, stream>>>(
            xp, delta.data_ptr<float>(), dnorm_w.data_ptr<float>(), dgate_val.data_ptr<float>(), dinv_rms.data_ptr<float>(),
            rp, lpp, pwp, ppip, perp, dmixed.data_ptr<float>(), dwin.data_ptr<float>(), ddel.data_ptr<float>(),
            ddnorm_w.data_ptr<float>(), ddgate.data_ptr<float>(), dxp, drp, dbp, dlpp, H, N
        );
    }
}

// ============================================================================
// V2 UPGRADE 3: Fused Rank-16 CalibratedDeltaGate inside Post-Mixer + Pointer
// Keeps the entire 16 MiB dgate_val / ddgate_val off HBM completely!
// - Fwd: 19.5 KiB SMEM (3 CTAs/SM = 75% T4 occ!), direct FP16 MIXED_OUT option
// - Bwd: 30.1 KiB SMEM (2 CTAs/SM!), SMEM-cached dgw_s[256][17] (0-conflict reads)
//        + 2-bank ddnw_s[2][256] + canonical head order (bit-exact DDG_RAW) + register ddgw_reg[16]/ddgb_reg
// ============================================================================

template <typename X_T, typename OUT_T, int D_HEAD, bool HAS_POINTER, bool SAVE_BWD>
__global__ void __launch_bounds__(256, 2)
mixer_post_pointer_fused_dg_fwd_kernel(
    const X_T* __restrict__ X_NORM,         // [B, N, H*D_HEAD]
    const float* __restrict__ WINDOW,       // [B, H, N, D_HEAD]
    const float* __restrict__ DELTA,        // [B, H, N, D_HEAD]
    const float* __restrict__ DNORM_W,      // [H*D_HEAD]
    const float* __restrict__ DG_RAW,       // [B, N, 16] pre-SiLU
    const float* __restrict__ DG_UP_W,      // [H*D_HEAD, 16]
    const float* __restrict__ DG_UP_B,      // [H*D_HEAD]
    const int64_t* __restrict__ ROUTE,      // [B, N, 2] or nullptr
    const float* __restrict__ READ_TERM,    // [B, N] or nullptr
    const float* __restrict__ BIAS_TABLE,   // [3, 2] or nullptr
    const float* __restrict__ LOG_PREF,     // [B, N] or nullptr
    OUT_T* __restrict__ MIXED_OUT,          // [B, N, H*D_HEAD]
    float* __restrict__ DINV_RMS_SAVE,      // [B, H, N] or nullptr
    float* __restrict__ PTR_W_SAVE,         // [B, N, 2] or nullptr
    float* __restrict__ PTR_PI_SAVE,        // [B, N, 2] or nullptr
    float* __restrict__ PTR_ERASE_SAVE,     // [B, N, 2] or nullptr
    int H, int N
) {
    static_assert(D_HEAD == 32 || D_HEAD == 64, "D_HEAD must be 32 or 64");
    constexpr int R_LANES = D_HEAD / 32;
    constexpr int TILE_T = 32;

    __shared__ float dgw_s[256][17];  // 17,408 B (stride 17 -> 0 bank conflicts!)
    __shared__ float dgb_s[256];      //  1,024 B
    __shared__ float dnw_s[256];      //  1,024 B
    __shared__ float h_s[8][17];      //    544 B (Total = 20,000 B = 19.53 KiB -> 3 CTAs/SM!)

    const int b = blockIdx.x;
    const int t0 = blockIdx.y * TILE_T;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int dim = H * D_HEAD;
    const int64_t b_nd = static_cast<int64_t>(b) * N * dim;
    const int64_t b_n = static_cast<int64_t>(b) * N;

    for (int idx = tid; idx < dim * 16; idx += 256) {
        dgw_s[idx >> 4][idx & 15] = DG_UP_W[idx];
    }
    if (tid < dim) {
        dgb_s[tid] = DG_UP_B[tid];
        dnw_s[tid] = DNORM_W[tid];
    }
    __syncthreads();

    for (int p = 0; p < 4; ++p) {
        const int t = t0 + p * 8 + warp_id;
        if (t >= N) continue;
        const int64_t bt_d = b_nd + static_cast<int64_t>(t) * dim;

        __syncwarp();
        if (lane < 16) {
            h_s[warp_id][lane] = fast_silu(DG_RAW[(b_n + t) * 16 + lane]);
        }
        __syncwarp();

        bool valid0 = false, valid1 = false;
        int slot0 = -1, slot1 = -1;
        float w0 = 0.0f, w1 = 0.0f;
        if constexpr (HAS_POINTER) {
            const int64_t r0 = ROUTE[(b_n + t) * 2 + 0];
            const int64_t r1 = ROUTE[(b_n + t) * 2 + 1];
            const int raw_s0 = (r0 >= 0) ? static_cast<int>(r0 & 0xFFFFFLL) : -1;
            const int raw_s1 = (r1 >= 0) ? static_cast<int>(r1 & 0xFFFFFLL) : -1;
            valid0 = (r0 >= 0) && (raw_s0 >= 0) && (raw_s0 < N);
            valid1 = (r1 >= 0) && (raw_s1 >= 0) && (raw_s1 < N);
            slot0 = valid0 ? raw_s0 : -1;
            slot1 = valid1 ? raw_s1 : -1;
            const int m0 = valid0 ? max(0, min(N, static_cast<int>(r0 >> 20))) : 0;
            const int m1 = valid1 ? max(0, min(N, static_cast<int>(r1 >> 20))) : 0;
            const int c_idx = (valid0 && valid1) ? 1 : 0;
            const int m_idx0 = max(0, min(2, m0 - 1));
            const int m_idx1 = max(0, min(2, m1 - 1));
            const int q_ctx0 = t - m0, s_ctx0 = slot0 - 1 - m0;
            const int q_ctx1 = t - m1, s_ctx1 = slot1 - 1 - m1;
            const bool cv0 = valid0 && (q_ctx0 >= 0) && (q_ctx0 < N) && (s_ctx0 >= 0) && (s_ctx0 < N);
            const bool cv1 = valid1 && (q_ctx1 >= 0) && (q_ctx1 < N) && (s_ctx1 >= 0) && (s_ctx1 < N);

            float dot0 = 0.0f, dot1 = 0.0f;
            if (cv0) {
                const X_T* pq = X_NORM + b_nd + static_cast<int64_t>(q_ctx0) * dim;
                const X_T* ps = X_NORM + b_nd + static_cast<int64_t>(s_ctx0) * dim;
                for (int c = lane; c < dim; c += 32) dot0 += to_f32<X_T>(pq[c]) * to_f32<X_T>(ps[c]);
            }
            if (cv1) {
                const X_T* pq = X_NORM + b_nd + static_cast<int64_t>(q_ctx1) * dim;
                const X_T* ps = X_NORM + b_nd + static_cast<int64_t>(s_ctx1) * dim;
                for (int c = lane; c < dim; c += 32) dot1 += to_f32<X_T>(pq[c]) * to_f32<X_T>(ps[c]);
            }
            float inv_dim = 1.0f / static_cast<float>(dim);
            float rho0 = cv0 ? (warp_allreduce_sum(dot0) * inv_dim) : 0.0f;
            float rho1 = cv1 ? (warp_allreduce_sum(dot1) * inv_dim) : 0.0f;

            float rt = READ_TERM[b_n + t];
            float sc0 = valid0 ? (rt + BIAS_TABLE[m_idx0 * 2 + c_idx] + rho0) : -1e30f;
            float sc1 = valid1 ? (rt + BIAS_TABLE[m_idx1 * 2 + c_idx] + rho1) : -1e30f;
            float mmax = fmaxf(0.0f, fmaxf(sc0, sc1));
            float en = expf(0.0f - mmax);
            float e0 = valid0 ? expf(sc0 - mmax) : 0.0f;
            float e1 = valid1 ? expf(sc1 - mmax) : 0.0f;
            float inv_z = 1.0f / (en + e0 + e1);
            float pi0 = e0 * inv_z;
            float pi1 = e1 * inv_z;

            float lp_t = LOG_PREF[b_n + t];
            float er0 = valid0 ? expf(fminf(0.0f, fmaxf(-30.0f, lp_t - LOG_PREF[b_n + slot0]))) : 0.0f;
            float er1 = valid1 ? expf(fminf(0.0f, fmaxf(-30.0f, lp_t - LOG_PREF[b_n + slot1]))) : 0.0f;
            w0 = pi0 * er0;
            w1 = pi1 * er1;

            if constexpr (SAVE_BWD) {
                if (lane == 0) {
                    int64_t o2 = (b_n + t) * 2;
                    PTR_W_SAVE[o2 + 0] = w0;
                    PTR_W_SAVE[o2 + 1] = w1;
                    PTR_PI_SAVE[o2 + 0] = pi0;
                    PTR_PI_SAVE[o2 + 1] = pi1;
                    PTR_ERASE_SAVE[o2 + 0] = er0;
                    PTR_ERASE_SAVE[o2 + 1] = er1;
                }
            }
        }

        for (int h = 0; h < H; ++h) {
            const int64_t bh_nd = (static_cast<int64_t>(b) * H + h) * N * D_HEAD + static_cast<int64_t>(t) * D_HEAD;
            float dv[R_LANES];
            float sum_sq = 0.0f;
            #pragma unroll
            for (int r = 0; r < R_LANES; ++r) {
                float v = DELTA[bh_nd + lane + r * 32];
                dv[r] = v;
                sum_sq = __fmaf_rn(v, v, sum_sq);
            }
            float inv_rms = rsqrtf(warp_allreduce_sum(sum_sq) / static_cast<float>(D_HEAD) + 1e-6f);
            if constexpr (SAVE_BWD) {
                if (lane == 0) DINV_RMS_SAVE[(static_cast<int64_t>(b) * H + h) * N + t] = inv_rms;
            }
            #pragma unroll
            for (int r = 0; r < R_LANES; ++r) {
                int c_h = lane + r * 32;
                int c_all = h * D_HEAD + c_h;
                float pre = dgb_s[c_all];
                #pragma unroll
                for (int k = 0; k < 16; ++k) pre = __fmaf_rn(h_s[warp_id][k], dgw_s[c_all][k], pre);
                float dg_val = fast_sigmoid(pre);
                float d_normed = dv[r] * inv_rms * dnw_s[c_all];
                float mix = __fmaf_rn(dg_val, d_normed, WINDOW[bh_nd + c_h]);
                if constexpr (HAS_POINTER) {
                    if (valid0) mix = __fmaf_rn(w0, to_f32<X_T>(X_NORM[b_nd + static_cast<int64_t>(slot0) * dim + c_all]), mix);
                    if (valid1) mix = __fmaf_rn(w1, to_f32<X_T>(X_NORM[b_nd + static_cast<int64_t>(slot1) * dim + c_all]), mix);
                }
                MIXED_OUT[bt_d + c_all] = from_f32<OUT_T>(mix);
            }
        }
    }
}

template <typename X_T, typename DM_T, int D_HEAD, bool HAS_POINTER>
__global__ void __launch_bounds__(256, 2)
mixer_post_pointer_fused_dg_bwd_kernel(
    const X_T* __restrict__ X_NORM,
    const float* __restrict__ DELTA,
    const float* __restrict__ DNORM_W,
    const float* __restrict__ DG_RAW,        // [B, N, 16]
    const float* __restrict__ DG_UP_W,       // [H*D_HEAD, 16]
    const float* __restrict__ DG_UP_B,       // [H*D_HEAD]
    const float* __restrict__ DINV_RMS,
    const int64_t* __restrict__ ROUTE,
    const float* __restrict__ LOG_PREF,
    const float* __restrict__ PTR_W,
    const float* __restrict__ PTR_PI,
    const float* __restrict__ PTR_ERASE,
    const DM_T* __restrict__ DMIXED_IN,      // [B, N, H*D_HEAD] FP16 or FP32
    float* __restrict__ DWINDOW_OUT,         // [B, H, N, D_HEAD]
    float* __restrict__ DDELTA_OUT,          // [B, H, N, D_HEAD]
    float* __restrict__ DDNORM_W_OUT,        // [H*D_HEAD] zero-init, atomicAdd
    float* __restrict__ DDG_RAW_OUT,         // [B, N, 16]
    float* __restrict__ DDG_UP_W_OUT,        // [H*D_HEAD, 16] zero-init, atomicAdd
    float* __restrict__ DDG_UP_B_OUT,        // [H*D_HEAD] zero-init, atomicAdd
    float* __restrict__ DX_OUT,              // [B, N, H*D_HEAD] zero-init, atomicAdd if HAS_POINTER
    float* __restrict__ DREAD_OUT,           // [B, N]
    float* __restrict__ DBIAS_OUT,           // [3, 2] zero-init, atomicAdd
    float* __restrict__ DLOG_PREF_OUT,       // [B, N] zero-init, atomicAdd
    int H, int N
) {
    static_assert(D_HEAD == 32 || D_HEAD == 64, "D_HEAD must be 32 or 64");
    constexpr int R_LANES = D_HEAD / 32;
    constexpr int TILE_T = 64;

    // V3: Cache DG_UP_W in conflict-free dgw_s[256][17] (gcd(17,32)=1 on reads!)
    // + 2-bank ddnw_s[2][256] (halves SMEM atomic contention) + canonical head traversal (bit-exact DDG_RAW!)
    // Total SMEM = 17408 + 8224 + 2048 + 1024 + 1024 + 544 + 544 + 24 = 30,840 B = 30.12 KiB (2 CTAs/SM!)
    __shared__ float dgw_s[256][17];   // 17,408 B
    __shared__ float dpre_s[8][257];   //  8,224 B
    __shared__ float ddnw_s[2][256];   //  2,048 B (2-bank CTA-local ddnw, warp_id & 1)
    __shared__ float dnw_s[256];       //  1,024 B
    __shared__ float dgb_s[256];       //  1,024 B
    __shared__ float h_s[8][17];       //    544 B
    __shared__ float dh_s[8][17];      //    544 B
    __shared__ float dbias_s[6];       //     24 B

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int t0 = blockIdx.y * TILE_T;
    const int dim = H * D_HEAD;
    const int64_t b_nd = static_cast<int64_t>(b) * N * dim;
    const int64_t b_n = static_cast<int64_t>(b) * N;

    for (int idx = tid; idx < dim * 16; idx += 256) {
        dgw_s[idx >> 4][idx & 15] = DG_UP_W[idx];
    }
    if (tid < dim) {
        dnw_s[tid] = DNORM_W[tid];
        dgb_s[tid] = DG_UP_B[tid];
        ddnw_s[0][tid] = 0.0f;
        ddnw_s[1][tid] = 0.0f;
    }
    if constexpr (HAS_POINTER) {
        if (tid < 6) dbias_s[tid] = 0.0f;
    }
    __syncthreads();

    float ddgw_reg[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) ddgw_reg[k] = 0.0f;
    float ddgb_reg = 0.0f;

    for (int p = 0; p < 8; ++p) {
        const int t = t0 + p * 8 + warp_id;
        if (t < N) {
            const int64_t bt_d = b_nd + static_cast<int64_t>(t) * dim;
            float raw_my = (lane < 16) ? DG_RAW[(b_n + t) * 16 + lane] : 0.0f;
            if (lane < 16) h_s[warp_id][lane] = fast_silu(raw_my);
            __syncwarp();

            float dh_part[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) dh_part[k] = 0.0f;

            for (int h = 0; h < H; ++h) {
                const int64_t bh_nd = (static_cast<int64_t>(b) * H + h) * N * D_HEAD + static_cast<int64_t>(t) * D_HEAD;
                const float inv_rms = DINV_RMS[(static_cast<int64_t>(b) * H + h) * N + t];
                float dv[R_LANES], d_dn[R_LANES];
                float dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < R_LANES; ++r) {
                    int c_h = lane + r * 32;
                    int c_all = h * D_HEAD + c_h;
                    float dm_v = to_f32<DM_T>(DMIXED_IN[bt_d + c_all]);
                    DWINDOW_OUT[bh_nd + c_h] = dm_v;
                    float del_v = DELTA[bh_nd + c_h];
                    dv[r] = del_v;
                    float w_h = dnw_s[c_all];
                    float pre = dgb_s[c_all];
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) pre = __fmaf_rn(h_s[warp_id][k], dgw_s[c_all][k], pre);
                    float dg_val = fast_sigmoid(pre);
                    float d_dg = dm_v * (del_v * inv_rms * w_h);
                    float d_pre = d_dg * dg_val * (1.0f - dg_val);
                    dpre_s[warp_id][c_all] = d_pre;
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) dh_part[k] = __fmaf_rn(d_pre, dgw_s[c_all][k], dh_part[k]);
                    float d_n = dm_v * dg_val;
                    d_dn[r] = d_n;
                    dot = __fmaf_rn(d_n * w_h, del_v, dot);
                    atomicAdd(&ddnw_s[warp_id & 1][c_all], d_n * del_v * inv_rms);
                }
                float coeff = warp_allreduce_sum(dot) * (inv_rms * inv_rms * inv_rms) / static_cast<float>(D_HEAD);
                #pragma unroll
                for (int r = 0; r < R_LANES; ++r) {
                    int c_h = lane + r * 32;
                    DDELTA_OUT[bh_nd + c_h] = d_dn[r] * dnw_s[h * D_HEAD + c_h] * inv_rms - dv[r] * coeff;
                }
            }

            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float s = warp_reduce_sum(dh_part[k]);
                if (lane == 0) dh_s[warp_id][k] = s;
            }
            __syncwarp();
            if (lane < 16) {
                float sig = fast_sigmoid(raw_my);
                float dsilu = sig * (1.0f + raw_my * (1.0f - sig));
                DDG_RAW_OUT[(b_n + t) * 16 + lane] = dh_s[warp_id][lane] * dsilu;
            }

            if constexpr (HAS_POINTER) {
                const int64_t o2 = (b_n + t) * 2;
                const int64_t r0 = ROUTE[o2 + 0];
                const int64_t r1 = ROUTE[o2 + 1];
                const int raw_s0 = (r0 >= 0) ? static_cast<int>(r0 & 0xFFFFFLL) : -1;
                const int raw_s1 = (r1 >= 0) ? static_cast<int>(r1 & 0xFFFFFLL) : -1;
                const bool valid0 = (r0 >= 0) && (raw_s0 >= 0) && (raw_s0 < N);
                const bool valid1 = (r1 >= 0) && (raw_s1 >= 0) && (raw_s1 < N);
                const int slot0 = valid0 ? raw_s0 : -1;
                const int slot1 = valid1 ? raw_s1 : -1;
                const int m0 = valid0 ? max(0, min(N, static_cast<int>(r0 >> 20))) : 0;
                const int m1 = valid1 ? max(0, min(N, static_cast<int>(r1 >> 20))) : 0;
                const int c_idx = (valid0 && valid1) ? 1 : 0;
                const int m_idx0 = max(0, min(2, m0 - 1));
                const int m_idx1 = max(0, min(2, m1 - 1));

                const float w0 = PTR_W[o2 + 0], w1 = PTR_W[o2 + 1];
                const float pi0 = PTR_PI[o2 + 0], pi1 = PTR_PI[o2 + 1];
                const float er0 = PTR_ERASE[o2 + 0], er1 = PTR_ERASE[o2 + 1];

                float dw0_acc = 0.0f, dw1_acc = 0.0f;
                if (valid0) {
                    const int64_t s0_off = b_nd + static_cast<int64_t>(slot0) * dim;
                    for (int c = lane; c < dim; c += 32) {
                        float dmv = to_f32<DM_T>(DMIXED_IN[bt_d + c]);
                        dw0_acc += dmv * to_f32<X_T>(X_NORM[s0_off + c]);
                        atomicAdd(&DX_OUT[s0_off + c], w0 * dmv);
                    }
                }
                if (valid1) {
                    const int64_t s1_off = b_nd + static_cast<int64_t>(slot1) * dim;
                    for (int c = lane; c < dim; c += 32) {
                        float dmv = to_f32<DM_T>(DMIXED_IN[bt_d + c]);
                        dw1_acc += dmv * to_f32<X_T>(X_NORM[s1_off + c]);
                        atomicAdd(&DX_OUT[s1_off + c], w1 * dmv);
                    }
                }
                float dw0 = valid0 ? warp_allreduce_sum(dw0_acc) : 0.0f;
                float dw1 = valid1 ? warp_allreduce_sum(dw1_acc) : 0.0f;

                float dpi0 = dw0 * er0, dpi1 = dw1 * er1;
                float dot_pi = dpi0 * pi0 + dpi1 * pi1;
                float dsc0 = valid0 ? (pi0 * (dpi0 - dot_pi)) : 0.0f;
                float dsc1 = valid1 ? (pi1 * (dpi1 - dot_pi)) : 0.0f;

                if (lane == 0) {
                    DREAD_OUT[b_n + t] = dsc0 + dsc1;
                    if (valid0 && dsc0 != 0.0f) atomicAdd(&dbias_s[m_idx0 * 2 + c_idx], dsc0);
                    if (valid1 && dsc1 != 0.0f) atomicAdd(&dbias_s[m_idx1 * 2 + c_idx], dsc1);
                    float lp_t = LOG_PREF[b_n + t];
                    float d_lp_self = 0.0f;
                    if (valid0) {
                        float diff0 = lp_t - LOG_PREF[b_n + slot0];
                        if (diff0 > -30.0f && diff0 < 0.0f) {
                            float dd0 = (dw0 * pi0) * er0;
                            d_lp_self += dd0;
                            atomicAdd(&DLOG_PREF_OUT[b_n + slot0], -dd0);
                        }
                    }
                    if (valid1) {
                        float diff1 = lp_t - LOG_PREF[b_n + slot1];
                        if (diff1 > -30.0f && diff1 < 0.0f) {
                            float dd1 = (dw1 * pi1) * er1;
                            d_lp_self += dd1;
                            atomicAdd(&DLOG_PREF_OUT[b_n + slot1], -dd1);
                        }
                    }
                    if (d_lp_self != 0.0f) atomicAdd(&DLOG_PREF_OUT[b_n + t], d_lp_self);
                }

                const float inv_dim = 1.0f / static_cast<float>(dim);
                const int q_ctx0 = t - m0, s_ctx0 = slot0 - 1 - m0;
                if (valid0 && q_ctx0 >= 0 && q_ctx0 < N && s_ctx0 >= 0 && s_ctx0 < N && dsc0 != 0.0f) {
                    float sc = dsc0 * inv_dim;
                    int64_t qo = b_nd + static_cast<int64_t>(q_ctx0) * dim;
                    int64_t so = b_nd + static_cast<int64_t>(s_ctx0) * dim;
                    for (int c = lane; c < dim; c += 32) {
                        atomicAdd(&DX_OUT[qo + c], sc * to_f32<X_T>(X_NORM[so + c]));
                        atomicAdd(&DX_OUT[so + c], sc * to_f32<X_T>(X_NORM[qo + c]));
                    }
                }
                const int q_ctx1 = t - m1, s_ctx1 = slot1 - 1 - m1;
                if (valid1 && q_ctx1 >= 0 && q_ctx1 < N && s_ctx1 >= 0 && s_ctx1 < N && dsc1 != 0.0f) {
                    float sc = dsc1 * inv_dim;
                    int64_t qo = b_nd + static_cast<int64_t>(q_ctx1) * dim;
                    int64_t so = b_nd + static_cast<int64_t>(s_ctx1) * dim;
                    for (int c = lane; c < dim; c += 32) {
                        atomicAdd(&DX_OUT[qo + c], sc * to_f32<X_T>(X_NORM[so + c]));
                        atomicAdd(&DX_OUT[so + c], sc * to_f32<X_T>(X_NORM[qo + c]));
                    }
                }
            }
        } else {
            for (int c = lane; c < dim; c += 32) dpre_s[warp_id][c] = 0.0f;
            if (lane < 16) h_s[warp_id][lane] = 0.0f;
        }
        __syncthreads();

        if (tid < dim) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                float dp = dpre_s[w][tid];
                ddgb_reg += dp;
                #pragma unroll
                for (int k = 0; k < 16; ++k) ddgw_reg[k] = __fmaf_rn(dp, h_s[w][k], ddgw_reg[k]);
            }
        }
        __syncthreads();
    }

    if (tid < dim) {
        atomicAdd(&DDNORM_W_OUT[tid], ddnw_s[0][tid] + ddnw_s[1][tid]);
        atomicAdd(&DDG_UP_B_OUT[tid], ddgb_reg);
        #pragma unroll
        for (int k = 0; k < 16; ++k) atomicAdd(&DDG_UP_W_OUT[tid * 16 + k], ddgw_reg[k]);
    }
    if constexpr (HAS_POINTER) {
        if (tid < 6 && dbias_s[tid] != 0.0f) atomicAdd(&DBIAS_OUT[tid], dbias_s[tid]);
    }
}

template <typename XT, typename OT, int DH>
static void launch_post_fused_dg_fwd(
    dim3 grid, cudaStream_t stream,
    const torch::Tensor& x_norm, const torch::Tensor& window, const torch::Tensor& delta,
    const torch::Tensor& dnorm_w, const torch::Tensor& dg_raw,
    const torch::Tensor& dg_up_w, const torch::Tensor& dg_up_b,
    const int64_t* rp, const float* rtp, const float* btp, const float* lpp,
    torch::Tensor& mixed, float* dinvp, float* pwp, float* ppip, float* perp,
    int H, int N, bool has_pointer, bool save_bwd
) {
    const XT* xp = reinterpret_cast<const XT*>(x_norm.data_ptr());
    OT* mp = reinterpret_cast<OT*>(mixed.data_ptr());
    if (has_pointer && save_bwd) {
        mixer_post_pointer_fused_dg_fwd_kernel<XT, OT, DH, true, true><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(),
            dg_raw.data_ptr<float>(), dg_up_w.data_ptr<float>(), dg_up_b.data_ptr<float>(),
            rp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    } else if (has_pointer && !save_bwd) {
        mixer_post_pointer_fused_dg_fwd_kernel<XT, OT, DH, true, false><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(),
            dg_raw.data_ptr<float>(), dg_up_w.data_ptr<float>(), dg_up_b.data_ptr<float>(),
            rp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    } else if (!has_pointer && save_bwd) {
        mixer_post_pointer_fused_dg_fwd_kernel<XT, OT, DH, false, true><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(),
            dg_raw.data_ptr<float>(), dg_up_w.data_ptr<float>(), dg_up_b.data_ptr<float>(),
            rp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    } else {
        mixer_post_pointer_fused_dg_fwd_kernel<XT, OT, DH, false, false><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(),
            dg_raw.data_ptr<float>(), dg_up_w.data_ptr<float>(), dg_up_b.data_ptr<float>(),
            rp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    }
}

template <typename XT, typename DMT, int DH>
static void launch_post_fused_dg_bwd(
    dim3 grid, cudaStream_t stream,
    const torch::Tensor& x_norm, const torch::Tensor& delta, const torch::Tensor& dnorm_w,
    const torch::Tensor& dg_raw, const torch::Tensor& dg_up_w, const torch::Tensor& dg_up_b,
    const torch::Tensor& dinv_rms,
    const int64_t* rp, const float* lpp, const float* pwp, const float* ppip, const float* perp,
    const torch::Tensor& dmixed, torch::Tensor& dwin, torch::Tensor& ddel,
    torch::Tensor& ddnorm_w, torch::Tensor& ddg_raw, torch::Tensor& ddg_up_w, torch::Tensor& ddg_up_b,
    float* dxp, float* drp, float* dbp, float* dlpp,
    int H, int N, bool has_pointer
) {
    const XT* xp = reinterpret_cast<const XT*>(x_norm.data_ptr());
    const DMT* dmp = reinterpret_cast<const DMT*>(dmixed.data_ptr());
    if (has_pointer) {
        mixer_post_pointer_fused_dg_bwd_kernel<XT, DMT, DH, true><<<grid, 256, 0, stream>>>(
            xp, delta.data_ptr<float>(), dnorm_w.data_ptr<float>(),
            dg_raw.data_ptr<float>(), dg_up_w.data_ptr<float>(), dg_up_b.data_ptr<float>(),
            dinv_rms.data_ptr<float>(), rp, lpp, pwp, ppip, perp, dmp,
            dwin.data_ptr<float>(), ddel.data_ptr<float>(), ddnorm_w.data_ptr<float>(),
            ddg_raw.data_ptr<float>(), ddg_up_w.data_ptr<float>(), ddg_up_b.data_ptr<float>(),
            dxp, drp, dbp, dlpp, H, N
        );
    } else {
        mixer_post_pointer_fused_dg_bwd_kernel<XT, DMT, DH, false><<<grid, 256, 0, stream>>>(
            xp, delta.data_ptr<float>(), dnorm_w.data_ptr<float>(),
            dg_raw.data_ptr<float>(), dg_up_w.data_ptr<float>(), dg_up_b.data_ptr<float>(),
            dinv_rms.data_ptr<float>(), rp, lpp, pwp, ppip, perp, dmp,
            dwin.data_ptr<float>(), ddel.data_ptr<float>(), ddnorm_w.data_ptr<float>(),
            ddg_raw.data_ptr<float>(), ddg_up_w.data_ptr<float>(), ddg_up_b.data_ptr<float>(),
            dxp, drp, dbp, dlpp, H, N
        );
    }
}

}  // namespace

// ============================================================================
// PyTorch C++ Host Entry Points (Hardened Device/Shape/Dtype Validation)
// ============================================================================

static inline bool is_32b_aligned(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 31ULL) == 0ULL;
}

static inline torch::Tensor ensure_16b_aligned(const torch::Tensor& t) {
    return ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15ULL) == 0ULL) ? t : t.clone();
}

static inline void check_cuda_f32(const torch::Tensor& t, c10::Device dev, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.device() == dev && t.is_contiguous() && !t.is_neg() && t.scalar_type() == torch::kFloat32,
                name, ": expected contiguous FP32 CUDA tensor on same device");
}

static inline void check_cuda_f16(const torch::Tensor& t, c10::Device dev, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.device() == dev && t.is_contiguous() && !t.is_neg() && t.scalar_type() == torch::kFloat16,
                name, ": expected contiguous FP16 CUDA tensor on same device");
}

static inline void check_cuda_fp(const torch::Tensor& t, c10::Device dev, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.device() == dev && t.is_contiguous() && !t.is_neg() &&
                (t.scalar_type() == torch::kFloat16 || t.scalar_type() == torch::kFloat32),
                name, ": expected contiguous FP16/FP32 CUDA tensor on same device");
}

torch::Tensor mk_q30_unpack(torch::Tensor rail, torch::Tensor r, bool packed) {
    TORCH_CHECK(rail.is_cuda() && rail.is_contiguous() && !rail.is_neg(), "Invalid rail");
    const auto dev = rail.device();
    const c10::cuda::CUDAGuard guard(dev);
    auto out = torch::empty(rail.sizes(), rail.options().dtype(torch::kFloat32));
    int64_t n = rail.numel();
    if (packed) {
        TORCH_CHECK(rail.scalar_type() == torch::kInt32 && r.is_cuda() && r.device() == dev &&
                    r.is_contiguous() && r.scalar_type() == torch::kUInt8 && r.numel() == n, "Invalid packed rail/r");
    } else {
        TORCH_CHECK(rail.scalar_type() == torch::kInt64, "Expected int64 wide rail");
    }
    if (n == 0) return out;
    int blocks = static_cast<int>((n + 255) / 256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (packed) {
        q30_unpack_dequant_kernel<true><<<blocks, 256, 0, stream>>>(
            rail.data_ptr(), r.data_ptr<uint8_t>(), out.data_ptr<float>(), n
        );
    } else {
        q30_unpack_dequant_kernel<false><<<blocks, 256, 0, stream>>>(
            rail.data_ptr(), nullptr, out.data_ptr<float>(), n
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> mk_q30_df_shear(
    torch::Tensor src_rail, torch::Tensor r, torch::Tensor df, torch::Tensor flags, bool packed
) {
    TORCH_CHECK(src_rail.is_cuda() && src_rail.is_contiguous() && !src_rail.is_neg(), "Invalid src_rail");
    const auto dev = src_rail.device();
    check_cuda_fp(df, dev, "df");
    TORCH_CHECK(flags.is_cuda() && flags.device() == dev && flags.is_contiguous() &&
                flags.scalar_type() == torch::kInt32 && flags.numel() >= 2, "Invalid flags");
    TORCH_CHECK(df.numel() == src_rail.numel(), "df/src_rail numel mismatch");
    if (packed) {
        TORCH_CHECK(src_rail.scalar_type() == torch::kInt32 && r.is_cuda() && r.device() == dev &&
                    r.is_contiguous() && r.scalar_type() == torch::kUInt8 && r.numel() == src_rail.numel(), "Invalid packed src_rail/r");
    } else {
        TORCH_CHECK(src_rail.scalar_type() == torch::kInt64, "Expected int64 wide src_rail");
    }
    const c10::cuda::CUDAGuard guard(dev);
    auto qf = torch::empty(src_rail.sizes(), src_rail.options().dtype(torch::kInt64));
    auto tf = torch::empty(src_rail.sizes(), src_rail.options().dtype(torch::kFloat32));
    int64_t n = src_rail.numel();
    if (n == 0) return {qf, tf};
    int blocks = static_cast<int>((n + 255) / 256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const uint8_t* rp = packed ? r.data_ptr<uint8_t>() : nullptr;
    if (df.scalar_type() == torch::kFloat16) {
        if (packed) {
            q30_df_shear_kernel<__half, true><<<blocks, 256, 0, stream>>>(
                src_rail.data_ptr(), rp, reinterpret_cast<const __half*>(df.data_ptr<at::Half>()),
                qf.data_ptr<int64_t>(), tf.data_ptr<float>(), flags.data_ptr<int32_t>(), n
            );
        } else {
            q30_df_shear_kernel<__half, false><<<blocks, 256, 0, stream>>>(
                src_rail.data_ptr(), nullptr, reinterpret_cast<const __half*>(df.data_ptr<at::Half>()),
                qf.data_ptr<int64_t>(), tf.data_ptr<float>(), flags.data_ptr<int32_t>(), n
            );
        }
    } else {
        if (packed) {
            q30_df_shear_kernel<float, true><<<blocks, 256, 0, stream>>>(
                src_rail.data_ptr(), rp, df.data_ptr<float>(),
                qf.data_ptr<int64_t>(), tf.data_ptr<float>(), flags.data_ptr<int32_t>(), n
            );
        } else {
            q30_df_shear_kernel<float, false><<<blocks, 256, 0, stream>>>(
                src_rail.data_ptr(), nullptr, df.data_ptr<float>(),
                qf.data_ptr<int64_t>(), tf.data_ptr<float>(), flags.data_ptr<int32_t>(), n
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {qf, tf};
}

torch::Tensor mk_q30_dg_update(
    torch::Tensor qf, torch::Tensor dg, torch::Tensor dst_rail, torch::Tensor flags, int sign, bool packed
) {
    TORCH_CHECK(dst_rail.is_cuda() && dst_rail.is_contiguous() && !dst_rail.is_neg(), "Invalid dst_rail");
    const auto dev = dst_rail.device();
    check_cuda_fp(dg, dev, "dg");
    TORCH_CHECK(qf.is_cuda() && qf.device() == dev && qf.is_contiguous() && !qf.is_neg() &&
                qf.scalar_type() == torch::kInt64 && (sign == 1 || sign == -1), "Invalid qf/sign");
    TORCH_CHECK(flags.is_cuda() && flags.device() == dev && flags.is_contiguous() &&
                flags.scalar_type() == torch::kInt32 && flags.numel() >= 2, "Invalid flags");
    TORCH_CHECK(qf.numel() == dst_rail.numel() && dg.numel() == dst_rail.numel(), "Shape mismatch");
    TORCH_CHECK(dst_rail.scalar_type() == (packed ? torch::kInt32 : torch::kInt64), "Invalid dst_rail dtype");
    const c10::cuda::CUDAGuard guard(dev);
    auto out = torch::empty_like(dst_rail);
    int64_t n = dst_rail.numel();
    if (n == 0) return out;
    int blocks = static_cast<int>((n + 255) / 256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (dg.scalar_type() == torch::kFloat16) {
        const __half* dgp = reinterpret_cast<const __half*>(dg.data_ptr<at::Half>());
        if (packed && sign > 0) q30_dg_update_kernel<__half, true, 1><<<blocks, 256, 0, stream>>>(qf.data_ptr<int64_t>(), dgp, dst_rail.data_ptr(), out.data_ptr(), flags.data_ptr<int32_t>(), n);
        else if (packed && sign < 0) q30_dg_update_kernel<__half, true, -1><<<blocks, 256, 0, stream>>>(qf.data_ptr<int64_t>(), dgp, dst_rail.data_ptr(), out.data_ptr(), flags.data_ptr<int32_t>(), n);
        else if (!packed && sign > 0) q30_dg_update_kernel<__half, false, 1><<<blocks, 256, 0, stream>>>(qf.data_ptr<int64_t>(), dgp, dst_rail.data_ptr(), out.data_ptr(), flags.data_ptr<int32_t>(), n);
        else q30_dg_update_kernel<__half, false, -1><<<blocks, 256, 0, stream>>>(qf.data_ptr<int64_t>(), dgp, dst_rail.data_ptr(), out.data_ptr(), flags.data_ptr<int32_t>(), n);
    } else {
        const float* dgp = dg.data_ptr<float>();
        if (packed && sign > 0) q30_dg_update_kernel<float, true, 1><<<blocks, 256, 0, stream>>>(qf.data_ptr<int64_t>(), dgp, dst_rail.data_ptr(), out.data_ptr(), flags.data_ptr<int32_t>(), n);
        else if (packed && sign < 0) q30_dg_update_kernel<float, true, -1><<<blocks, 256, 0, stream>>>(qf.data_ptr<int64_t>(), dgp, dst_rail.data_ptr(), out.data_ptr(), flags.data_ptr<int32_t>(), n);
        else if (!packed && sign > 0) q30_dg_update_kernel<float, false, 1><<<blocks, 256, 0, stream>>>(qf.data_ptr<int64_t>(), dgp, dst_rail.data_ptr(), out.data_ptr(), flags.data_ptr<int32_t>(), n);
        else q30_dg_update_kernel<float, false, -1><<<blocks, 256, 0, stream>>>(qf.data_ptr<int64_t>(), dgp, dst_rail.data_ptr(), out.data_ptr(), flags.data_ptr<int32_t>(), n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> mk_rmsnorm_fwd(torch::Tensor x, torch::Tensor w, double eps, bool out_fp16, bool save_inv) {
    TORCH_CHECK(x.is_cuda() && x.dim() >= 2, "Expected >=2D CUDA x");
    const auto dev = x.device();
    check_cuda_fp(x, dev, "x");
    check_cuda_f32(w, dev, "w");
    int64_t D64 = x.size(-1);
    TORCH_CHECK(D64 > 0 && D64 <= 1024 && w.dim() == 1 && w.size(0) == D64, "Unsupported RMSNorm dim");
    int D = static_cast<int>(D64);
    int64_t T64 = x.numel() / D64;
    TORCH_CHECK(T64 <= INT_MAX, "RMSNorm T overflow");
    int T_rows = static_cast<int>(T64);
    const c10::cuda::CUDAGuard guard(dev);
    auto y = torch::empty(x.sizes(), x.options().dtype(out_fp16 ? torch::kFloat16 : torch::kFloat32));
    auto inv = save_inv ? torch::empty({T_rows}, x.options().dtype(torch::kFloat32)) : torch::empty({0}, x.options().dtype(torch::kFloat32));
    if (T_rows == 0) return {y, inv};
    int blocks = (T_rows + 3) / 4;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    float* inv_p = save_inv ? inv.data_ptr<float>() : nullptr;
    if (x.scalar_type() == torch::kFloat16) {
        const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
        if (out_fp16) rmsnorm_fwd_kernel<__half, __half><<<blocks, 128, 0, stream>>>(xp, w.data_ptr<float>(), reinterpret_cast<__half*>(y.data_ptr<at::Half>()), inv_p, T_rows, D, static_cast<float>(eps));
        else rmsnorm_fwd_kernel<__half, float><<<blocks, 128, 0, stream>>>(xp, w.data_ptr<float>(), y.data_ptr<float>(), inv_p, T_rows, D, static_cast<float>(eps));
    } else {
        if (out_fp16) rmsnorm_fwd_kernel<float, __half><<<blocks, 128, 0, stream>>>(x.data_ptr<float>(), w.data_ptr<float>(), reinterpret_cast<__half*>(y.data_ptr<at::Half>()), inv_p, T_rows, D, static_cast<float>(eps));
        else rmsnorm_fwd_kernel<float, float><<<blocks, 128, 0, stream>>>(x.data_ptr<float>(), w.data_ptr<float>(), y.data_ptr<float>(), inv_p, T_rows, D, static_cast<float>(eps));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, inv};
}

std::vector<torch::Tensor> mk_rmsnorm_bwd(torch::Tensor x, torch::Tensor dy, torch::Tensor w, torch::Tensor inv_rms) {
    TORCH_CHECK(x.is_cuda() && x.dim() >= 2, "Expected >=2D CUDA x");
    const auto dev = x.device();
    check_cuda_fp(x, dev, "x");
    check_cuda_fp(dy, dev, "dy");
    check_cuda_f32(w, dev, "w");
    check_cuda_f32(inv_rms, dev, "inv_rms");
    int64_t D64 = x.size(-1);
    TORCH_CHECK(D64 > 0 && D64 <= 1024 && w.dim() == 1 && w.size(0) == D64 && dy.sizes() == x.sizes(), "RMSNorm bwd shape mismatch");
    int D = static_cast<int>(D64);
    int64_t T64 = x.numel() / D64;
    TORCH_CHECK(T64 <= INT_MAX && inv_rms.numel() == T64, "RMSNorm bwd T mismatch");
    int T_rows = static_cast<int>(T64);
    const c10::cuda::CUDAGuard guard(dev);
    auto dx = torch::empty(x.sizes(), x.options().dtype(torch::kFloat32));
    if (T_rows == 0) return {dx, torch::zeros_like(w)};
    int rows_per_cta = 128;
    int blocks = (T_rows + rows_per_cta - 1) / rows_per_cta;
    auto dw = torch::zeros_like(w);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (x.scalar_type() == torch::kFloat16 && dy.scalar_type() == torch::kFloat16) {
        rmsnorm_bwd_kernel<__half, __half><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(dy.data_ptr<at::Half>()),
            w.data_ptr<float>(), inv_rms.data_ptr<float>(), dx.data_ptr<float>(), dw.data_ptr<float>(), T_rows, D, rows_per_cta
        );
    } else if (x.scalar_type() == torch::kFloat32 && dy.scalar_type() == torch::kFloat16) {
        rmsnorm_bwd_kernel<float, __half><<<blocks, 128, 0, stream>>>(
            x.data_ptr<float>(), reinterpret_cast<const __half*>(dy.data_ptr<at::Half>()),
            w.data_ptr<float>(), inv_rms.data_ptr<float>(), dx.data_ptr<float>(), dw.data_ptr<float>(), T_rows, D, rows_per_cta
        );
    } else if (x.scalar_type() == torch::kFloat16 && dy.scalar_type() == torch::kFloat32) {
        rmsnorm_bwd_kernel<__half, float><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), dy.data_ptr<float>(),
            w.data_ptr<float>(), inv_rms.data_ptr<float>(), dx.data_ptr<float>(), dw.data_ptr<float>(), T_rows, D, rows_per_cta
        );
    } else {
        rmsnorm_bwd_kernel<float, float><<<blocks, 128, 0, stream>>>(
            x.data_ptr<float>(), dy.data_ptr<float>(),
            w.data_ptr<float>(), inv_rms.data_ptr<float>(), dx.data_ptr<float>(), dw.data_ptr<float>(), T_rows, D, rows_per_cta
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dw};
}

static inline void check_clos3_weights(const torch::Tensor& b1, const torch::Tensor& b2, const torch::Tensor& b3, c10::Device dev) {
    check_cuda_f16(b1, dev, "b1");
    check_cuda_f16(b2, dev, "b2");
    check_cuda_f16(b3, dev, "b3");
    TORCH_CHECK(b1.dim() == 4 && b2.dim() == 4 && b3.dim() == 4, "Clos3 weights must be 4D");
    int64_t M = b1.size(0), B = b1.size(1), A = b1.size(2);
    TORCH_CHECK(M >= 1 && B >= 1 && B <= 16 && A >= 1 && A <= 16 && b1.size(3) == A, "Invalid b1 shape");
    TORCH_CHECK(b2.sizes() == torch::IntArrayRef({M, A, B, B}), "Invalid b2 shape");
    TORCH_CHECK(b3.sizes() == torch::IntArrayRef({M, B, A, A}), "Invalid b3 shape");
}

torch::Tensor mk_clos3_fwd_expand(torch::Tensor x, torch::Tensor b1, torch::Tensor b2, torch::Tensor b3) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2, "Expected 2D CUDA x");
    const auto dev = x.device();
    check_cuda_f16(x, dev, "x");
    check_clos3_weights(b1, b2, b3, dev);
    const c10::cuda::CUDAGuard guard(dev);
    int T = static_cast<int>(x.size(0));
    int M = static_cast<int>(b1.size(0)), B = static_cast<int>(b1.size(1)), A = static_cast<int>(b1.size(2));
    TORCH_CHECK(x.size(1) == B * A, "Clos3 x.size(1) mismatch");
    auto y = torch::empty({T, M * B * A}, x.options());
    if (T == 0) return y;
    dim3 grid((T + WMMA_BLOCK_T - 1) / WMMA_BLOCK_T, M);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const __half* b1p = reinterpret_cast<const __half*>(b1.data_ptr<at::Half>());
    const __half* b2p = reinterpret_cast<const __half*>(b2.data_ptr<at::Half>());
    const __half* b3p = reinterpret_cast<const __half*>(b3.data_ptr<at::Half>());
    __half* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
    if (A == 16 && B == 16 && is_32b_aligned(xp) && is_32b_aligned(b1p) && is_32b_aligned(b2p) && is_32b_aligned(b3p)) {
        clos3_v3_fwd_expand_16x16_kernel<<<grid, WMMA_THREADS, 0, stream>>>(xp, b1p, b2p, b3p, yp, T, M);
    } else {
        clos3_v2_fwd_expand_wmma_kernel<<<grid, WMMA_THREADS, 0, stream>>>(xp, b1p, b2p, b3p, yp, T, M, B, A);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

std::vector<torch::Tensor> mk_clos3_bwd_zerormw(
    torch::Tensor x, torch::Tensor dy, torch::Tensor b1, torch::Tensor b2, torch::Tensor b3, bool is_reduce, bool dx_fp16
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && dy.dim() == 2, "Expected 2D CUDA x/dy");
    const auto dev = x.device();
    check_cuda_f16(x, dev, "x");
    check_cuda_f16(dy, dev, "dy");
    check_clos3_weights(b1, b2, b3, dev);
    const c10::cuda::CUDAGuard guard(dev);
    int T = static_cast<int>(x.size(0));
    int M = static_cast<int>(b1.size(0)), B = static_cast<int>(b1.size(1)), A = static_cast<int>(b1.size(2));
    int64_t in_f = is_reduce ? static_cast<int64_t>(M) * B * A : static_cast<int64_t>(B) * A;
    int64_t out_f = is_reduce ? static_cast<int64_t>(B) * A : static_cast<int64_t>(M) * B * A;
    TORCH_CHECK(x.size(1) == in_f && dy.size(0) == T && dy.size(1) == out_f, "Clos3 bwd x/dy shape mismatch");
    const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const __half* dyp = reinterpret_cast<const __half*>(dy.data_ptr<at::Half>());
    const __half* b1p = reinterpret_cast<const __half*>(b1.data_ptr<at::Half>());
    const __half* b2p = reinterpret_cast<const __half*>(b2.data_ptr<at::Half>());
    const __half* b3p = reinterpret_cast<const __half*>(b3.data_ptr<at::Half>());
    bool use_v3 = (A == 16 && B == 16 && is_32b_aligned(xp) && is_32b_aligned(dyp) &&
                   is_32b_aligned(b1p) && is_32b_aligned(b2p) && is_32b_aligned(b3p));
    bool out_half = dx_fp16 && use_v3 && (is_reduce || M == 1);
    auto dx = (is_reduce || M == 1)
        ? torch::empty(x.sizes(), x.options().dtype(out_half ? torch::kFloat16 : torch::kFloat32))
        : torch::zeros(x.sizes(), x.options().dtype(torch::kFloat32));
    if (T == 0) {
        return {dx, torch::zeros_like(b1, torch::kFloat32), torch::zeros_like(b2, torch::kFloat32), torch::zeros_like(b3, torch::kFloat32)};
    }
    int total_tiles = (T + WMMA_BLOCK_T - 1) / WMMA_BLOCK_T;
    int num_groups = (total_tiles + WMMA_GROUP_TILES - 1) / WMMA_GROUP_TILES;
    dim3 grid(num_groups, M);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (use_v3) {
        auto db1 = torch::zeros_like(b1, torch::kFloat32);
        auto db2 = torch::zeros_like(b2, torch::kFloat32);
        auto db3 = torch::zeros_like(b3, torch::kFloat32);
        if (is_reduce) {
            if (out_half) clos3_v3_bwd_zerormw_16x16_kernel<true, true><<<grid, WMMA_THREADS, 0, stream>>>(xp, dyp, b1p, b2p, b3p, dx.data_ptr(), db1.data_ptr<float>(), db2.data_ptr<float>(), db3.data_ptr<float>(), T, total_tiles, M);
            else clos3_v3_bwd_zerormw_16x16_kernel<true, false><<<grid, WMMA_THREADS, 0, stream>>>(xp, dyp, b1p, b2p, b3p, dx.data_ptr(), db1.data_ptr<float>(), db2.data_ptr<float>(), db3.data_ptr<float>(), T, total_tiles, M);
        } else {
            if (out_half) clos3_v3_bwd_zerormw_16x16_kernel<false, true><<<grid, WMMA_THREADS, 0, stream>>>(xp, dyp, b1p, b2p, b3p, dx.data_ptr(), db1.data_ptr<float>(), db2.data_ptr<float>(), db3.data_ptr<float>(), T, total_tiles, M);
            else clos3_v3_bwd_zerormw_16x16_kernel<false, false><<<grid, WMMA_THREADS, 0, stream>>>(xp, dyp, b1p, b2p, b3p, dx.data_ptr(), db1.data_ptr<float>(), db2.data_ptr<float>(), db3.data_ptr<float>(), T, total_tiles, M);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {dx, db1, db2, db3};
    }
    auto db1_p = torch::empty({num_groups, M, B, A, A}, x.options().dtype(torch::kFloat32));
    auto db2_p = torch::empty({num_groups, M, A, B, B}, x.options().dtype(torch::kFloat32));
    auto db3_p = torch::empty({num_groups, M, B, A, A}, x.options().dtype(torch::kFloat32));
    if (is_reduce) {
        clos3_v2_bwd_zerormw_wmma_kernel<true><<<grid, WMMA_THREADS, 0, stream>>>(
            xp, dyp, b1p, b2p, b3p, dx.data_ptr<float>(), db1_p.data_ptr<float>(), db2_p.data_ptr<float>(), db3_p.data_ptr<float>(), T, 0, total_tiles, M, B, A
        );
    } else {
        clos3_v2_bwd_zerormw_wmma_kernel<false><<<grid, WMMA_THREADS, 0, stream>>>(
            xp, dyp, b1p, b2p, b3p, dx.data_ptr<float>(), db1_p.data_ptr<float>(), db2_p.data_ptr<float>(), db3_p.data_ptr<float>(), T, 0, total_tiles, M, B, A
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, db1_p.sum(0), db2_p.sum(0), db3_p.sum(0)};
}

std::vector<torch::Tensor> mk_ffn_swiglu_fwd(
    torch::Tensor x,
    torch::Tensor gu_b1, torch::Tensor gu_b2, torch::Tensor gu_b3,
    torch::Tensor dn_b1, torch::Tensor dn_b2, torch::Tensor dn_b3,
    bool save_gu, bool out_fp32
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2, "Expected 2D CUDA x");
    const auto dev = x.device();
    check_cuda_f16(x, dev, "x");
    check_clos3_weights(gu_b1, gu_b2, gu_b3, dev);
    check_clos3_weights(dn_b1, dn_b2, dn_b3, dev);
    const c10::cuda::CUDAGuard guard(dev);
    int T = static_cast<int>(x.size(0));
    int MD = static_cast<int>(dn_b1.size(0)), B = static_cast<int>(dn_b1.size(1)), A = static_cast<int>(dn_b1.size(2));
    TORCH_CHECK(gu_b1.size(0) == 2 * MD && gu_b1.size(1) == B && gu_b1.size(2) == A && x.size(1) == B * A, "FFN shape mismatch");
    auto y = torch::empty({T, B * A}, x.options().dtype(out_fp32 ? torch::kFloat32 : torch::kFloat16));
    auto gu_s = save_gu ? torch::empty({T, 2 * MD * B * A}, x.options()) : torch::empty({0}, x.options());
    if (T == 0) return {y, gu_s};
    int blocks = (T + WMMA_BLOCK_T - 1) / WMMA_BLOCK_T;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const __half* gb1 = reinterpret_cast<const __half*>(gu_b1.data_ptr<at::Half>());
    const __half* gb2 = reinterpret_cast<const __half*>(gu_b2.data_ptr<at::Half>());
    const __half* gb3 = reinterpret_cast<const __half*>(gu_b3.data_ptr<at::Half>());
    const __half* db1 = reinterpret_cast<const __half*>(dn_b1.data_ptr<at::Half>());
    const __half* db2 = reinterpret_cast<const __half*>(dn_b2.data_ptr<at::Half>());
    const __half* db3 = reinterpret_cast<const __half*>(dn_b3.data_ptr<at::Half>());
    __half* gsp = save_gu ? reinterpret_cast<__half*>(gu_s.data_ptr<at::Half>()) : nullptr;
    bool use_v3 = (A == 16 && B == 16 && is_32b_aligned(xp) &&
                   is_32b_aligned(gb1) && is_32b_aligned(gb2) && is_32b_aligned(gb3) &&
                   is_32b_aligned(db1) && is_32b_aligned(db2) && is_32b_aligned(db3));
    if (use_v3) {
        if (out_fp32) {
            if (save_gu) ffn_swiglu_v3_fwd_16x16_kernel<true, float><<<blocks, WMMA_THREADS, 0, stream>>>(xp, gb1, gb2, gb3, db1, db2, db3, y.data_ptr<float>(), gsp, T, MD);
            else ffn_swiglu_v3_fwd_16x16_kernel<false, float><<<blocks, WMMA_THREADS, 0, stream>>>(xp, gb1, gb2, gb3, db1, db2, db3, y.data_ptr<float>(), gsp, T, MD);
        } else {
            if (save_gu) ffn_swiglu_v3_fwd_16x16_kernel<true, __half><<<blocks, WMMA_THREADS, 0, stream>>>(xp, gb1, gb2, gb3, db1, db2, db3, reinterpret_cast<__half*>(y.data_ptr<at::Half>()), gsp, T, MD);
            else ffn_swiglu_v3_fwd_16x16_kernel<false, __half><<<blocks, WMMA_THREADS, 0, stream>>>(xp, gb1, gb2, gb3, db1, db2, db3, reinterpret_cast<__half*>(y.data_ptr<at::Half>()), gsp, T, MD);
        }
    } else if (out_fp32) {
        if (save_gu) ffn_swiglu_fwd_wmma_kernel<true, float><<<blocks, WMMA_THREADS, 0, stream>>>(xp, gb1, gb2, gb3, db1, db2, db3, y.data_ptr<float>(), gsp, T, MD, B, A);
        else ffn_swiglu_fwd_wmma_kernel<false, float><<<blocks, WMMA_THREADS, 0, stream>>>(xp, gb1, gb2, gb3, db1, db2, db3, y.data_ptr<float>(), gsp, T, MD, B, A);
    } else {
        if (save_gu) ffn_swiglu_fwd_wmma_kernel<true, __half><<<blocks, WMMA_THREADS, 0, stream>>>(xp, gb1, gb2, gb3, db1, db2, db3, reinterpret_cast<__half*>(y.data_ptr<at::Half>()), gsp, T, MD, B, A);
        else ffn_swiglu_fwd_wmma_kernel<false, __half><<<blocks, WMMA_THREADS, 0, stream>>>(xp, gb1, gb2, gb3, db1, db2, db3, reinterpret_cast<__half*>(y.data_ptr<at::Half>()), gsp, T, MD, B, A);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, gu_s};
}

std::vector<torch::Tensor> mk_ffn_swiglu_bwd(
    torch::Tensor x, torch::Tensor gu_save, torch::Tensor dy,
    torch::Tensor gu_b1, torch::Tensor gu_b2, torch::Tensor gu_b3,
    torch::Tensor dn_b1, torch::Tensor dn_b2, torch::Tensor dn_b3
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && gu_save.dim() == 2 && dy.dim() == 2, "Expected 2D CUDA tensors");
    const auto dev = x.device();
    check_cuda_f16(x, dev, "x");
    check_cuda_f16(gu_save, dev, "gu_save");
    check_cuda_f16(dy, dev, "dy");
    check_clos3_weights(gu_b1, gu_b2, gu_b3, dev);
    check_clos3_weights(dn_b1, dn_b2, dn_b3, dev);
    const c10::cuda::CUDAGuard guard(dev);
    int T = static_cast<int>(x.size(0));
    int MD = static_cast<int>(dn_b1.size(0)), B = static_cast<int>(dn_b1.size(1)), A = static_cast<int>(dn_b1.size(2));
    TORCH_CHECK(gu_b1.size(0) == 2 * MD && gu_b1.size(1) == B && gu_b1.size(2) == A &&
                x.size(1) == B * A && dy.sizes() == x.sizes() &&
                gu_save.size(0) == T && gu_save.size(1) == 2 * MD * B * A, "FFN bwd shape mismatch");
    int total_tiles = (T + WMMA_BLOCK_T - 1) / WMMA_BLOCK_T;
    int num_groups = (total_tiles + WMMA_GROUP_TILES - 1) / WMMA_GROUP_TILES;
    auto dgu = torch::empty_like(gu_save);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const __half* gusp = reinterpret_cast<const __half*>(gu_save.data_ptr<at::Half>());
    const __half* dyp = reinterpret_cast<const __half*>(dy.data_ptr<at::Half>());
    const __half* db1p = reinterpret_cast<const __half*>(dn_b1.data_ptr<at::Half>());
    const __half* db2p = reinterpret_cast<const __half*>(dn_b2.data_ptr<at::Half>());
    const __half* db3p = reinterpret_cast<const __half*>(dn_b3.data_ptr<at::Half>());
    __half* dgup = reinterpret_cast<__half*>(dgu.data_ptr<at::Half>());
    bool use_v3 = (A == 16 && B == 16 && is_32b_aligned(dyp) &&
                   is_32b_aligned(db1p) && is_32b_aligned(db2p) && is_32b_aligned(db3p));
    torch::Tensor dn_db1, dn_db2, dn_db3;
    if (use_v3) {
        dn_db1 = torch::zeros_like(dn_b1, torch::kFloat32);
        dn_db2 = torch::zeros_like(dn_b2, torch::kFloat32);
        dn_db3 = torch::zeros_like(dn_b3, torch::kFloat32);
        if (T > 0) {
            dim3 grid_dn(num_groups, MD);
            ffn_swiglu_v3_bwd_down_16x16_kernel<<<grid_dn, WMMA_THREADS, 0, stream>>>(
                gusp, dyp, db1p, db2p, db3p, dgup,
                dn_db1.data_ptr<float>(), dn_db2.data_ptr<float>(), dn_db3.data_ptr<float>(),
                T, total_tiles, MD
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    } else {
        auto dn_db1_p = torch::empty({num_groups, MD, B, A, A}, x.options().dtype(torch::kFloat32));
        auto dn_db2_p = torch::empty({num_groups, MD, A, B, B}, x.options().dtype(torch::kFloat32));
        auto dn_db3_p = torch::empty({num_groups, MD, B, A, A}, x.options().dtype(torch::kFloat32));
        if (T > 0) {
            dim3 grid_dn(num_groups, MD);
            ffn_swiglu_bwd_down_wmma_kernel<<<grid_dn, WMMA_THREADS, 0, stream>>>(
                gusp, dyp, db1p, db2p, db3p, dgup,
                dn_db1_p.data_ptr<float>(), dn_db2_p.data_ptr<float>(), dn_db3_p.data_ptr<float>(),
                T, 0, total_tiles, MD, B, A
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        dn_db1 = (T > 0) ? dn_db1_p.sum(0) : torch::zeros_like(dn_b1, torch::kFloat32);
        dn_db2 = (T > 0) ? dn_db2_p.sum(0) : torch::zeros_like(dn_b2, torch::kFloat32);
        dn_db3 = (T > 0) ? dn_db3_p.sum(0) : torch::zeros_like(dn_b3, torch::kFloat32);
    }
    auto gu_grads = mk_clos3_bwd_zerormw(x, dgu, gu_b1, gu_b2, gu_b3, false, false);
    return {gu_grads[0], gu_grads[1], gu_grads[2], gu_grads[3], dn_db1, dn_db2, dn_db3};
}

static inline void check_mixer_pre_common(
    const torch::Tensor& qkv, const torch::Tensor& v0, const torch::Tensor& v0_logit,
    const torch::Tensor& cos_t, const torch::Tensor& sin_t,
    const torch::Tensor& q_wa, const torch::Tensor& q_wb, const torch::Tensor& q_wc,
    const torch::Tensor& q_m2, const torch::Tensor& q_m3,
    const torch::Tensor& k_wa, const torch::Tensor& k_wb, const torch::Tensor& k_wc,
    const torch::Tensor& k_m2, const torch::Tensor& k_m3,
    const torch::Tensor& v_w, int H, bool has_v0,
    int& B_sz, int& N, int& dim, int& D
) {
    TORCH_CHECK(qkv.is_cuda() && qkv.dim() == 3 && H > 0, "Invalid qkv or H <= 0");
    const auto dev = qkv.device();
    check_cuda_fp(qkv, dev, "qkv");
    B_sz = static_cast<int>(qkv.size(0));
    N = static_cast<int>(qkv.size(1));
    int64_t qkv_c = qkv.size(2);
    TORCH_CHECK(qkv_c > 0 && qkv_c % (3LL * H) == 0, "qkv.size(2) must be divisible by 3*H");
    dim = static_cast<int>(qkv_c / 3);
    D = dim / H;
    TORCH_CHECK(D == 32 || D == 64, "Supported head dim D in {32, 64}");
    check_cuda_f32(cos_t, dev, "cos_t");
    check_cuda_f32(sin_t, dev, "sin_t");
    TORCH_CHECK(cos_t.dim() == 2 && sin_t.dim() == 2 &&
                cos_t.size(0) >= N && sin_t.size(0) >= N &&
                cos_t.size(1) == D / 2 && sin_t.size(1) == D / 2, "RoPE cos/sin shape or length insufficient");
    const int64_t w4_arr[2] = {dim, 4};
    const int64_t d1_arr[1] = {dim};
    const torch::IntArrayRef w4_shape(w4_arr, 2);
    const torch::IntArrayRef d1_shape(d1_arr, 1);
    for (const auto& tw : {q_wa, q_wb, q_wc, k_wa, k_wb, k_wc, v_w}) {
        check_cuda_f32(tw, dev, "conv_w");
        TORCH_CHECK(tw.sizes() == w4_shape, "Expected conv weight [dim, 4]");
    }
    for (const auto& tm : {q_m2, q_m3, k_m2, k_m3}) {
        check_cuda_f32(tm, dev, "conv_m");
        TORCH_CHECK(tm.sizes() == d1_shape, "Expected conv m2/m3 [dim]");
    }
    if (has_v0) {
        TORCH_CHECK(v0.is_cuda() && v0.device() == dev && v0.is_contiguous() && !v0.is_neg() &&
                    v0.scalar_type() == qkv.scalar_type() && v0.dim() == 3 &&
                    v0.sizes() == torch::IntArrayRef({B_sz, N, dim}), "Invalid v0");
        check_cuda_f32(v0_logit, dev, "v0_logit");
        TORCH_CHECK(v0_logit.dim() == 1 && v0_logit.size(0) == H, "Invalid v0_logit shape");
    }
}

std::vector<torch::Tensor> mk_mixer_pre_fwd(
    torch::Tensor qkv, torch::Tensor v0, torch::Tensor v0_logit,
    torch::Tensor cos_t, torch::Tensor sin_t,
    torch::Tensor q_wa, torch::Tensor q_wb, torch::Tensor q_wc, torch::Tensor q_m2, torch::Tensor q_m3,
    torch::Tensor k_wa, torch::Tensor k_wb, torch::Tensor k_wc, torch::Tensor k_m2, torch::Tensor k_m3,
    torch::Tensor v_w, int H, bool has_v0, bool delta_lag_keys
) {
    int B_sz, N, dim, D;
    check_mixer_pre_common(qkv, v0, v0_logit, cos_t, sin_t, q_wa, q_wb, q_wc, q_m2, q_m3, k_wa, k_wb, k_wc, k_m2, k_m3, v_w, H, has_v0, B_sz, N, dim, D);
    const c10::cuda::CUDAGuard guard(qkv.device());
    auto opts = qkv.options().dtype(torch::kFloat32);
    auto q_win = torch::empty({B_sz, H, N, D}, opts);
    auto k_win = torch::empty({B_sz, H, N, D}, opts);
    auto v_win = torch::empty({B_sz, H, N, D}, opts);
    auto q_del = torch::empty({B_sz, H, N, D}, opts);
    auto k_del = torch::empty({B_sz, H, N, D}, opts);
    auto v_del = torch::empty({B_sz, H, N, D}, opts);
    if (B_sz == 0 || N == 0) return {q_win, k_win, v_win, q_del, k_del, v_del};
    dim3 grid(B_sz * H, (N + 31) / 32);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const float* v0l = has_v0 ? v0_logit.data_ptr<float>() : nullptr;
    if (qkv.scalar_type() == torch::kFloat16) {
        const __half* qp = reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>());
        const __half* v0p = has_v0 ? reinterpret_cast<const __half*>(v0.data_ptr<at::Half>()) : nullptr;
        if (D == 64) {
            mixer_pre_fwd_kernel<__half, 64><<<grid, 256, 0, stream>>>(
                qp, v0p, v0l, cos_t.data_ptr<float>(), sin_t.data_ptr<float>(),
                q_wa.data_ptr<float>(), q_wb.data_ptr<float>(), q_wc.data_ptr<float>(), q_m2.data_ptr<float>(), q_m3.data_ptr<float>(),
                k_wa.data_ptr<float>(), k_wb.data_ptr<float>(), k_wc.data_ptr<float>(), k_m2.data_ptr<float>(), k_m3.data_ptr<float>(),
                v_w.data_ptr<float>(), q_win.data_ptr<float>(), k_win.data_ptr<float>(), v_win.data_ptr<float>(),
                q_del.data_ptr<float>(), k_del.data_ptr<float>(), v_del.data_ptr<float>(), B_sz, H, N, has_v0, delta_lag_keys
            );
        } else {
            mixer_pre_fwd_kernel<__half, 32><<<grid, 256, 0, stream>>>(
                qp, v0p, v0l, cos_t.data_ptr<float>(), sin_t.data_ptr<float>(),
                q_wa.data_ptr<float>(), q_wb.data_ptr<float>(), q_wc.data_ptr<float>(), q_m2.data_ptr<float>(), q_m3.data_ptr<float>(),
                k_wa.data_ptr<float>(), k_wb.data_ptr<float>(), k_wc.data_ptr<float>(), k_m2.data_ptr<float>(), k_m3.data_ptr<float>(),
                v_w.data_ptr<float>(), q_win.data_ptr<float>(), k_win.data_ptr<float>(), v_win.data_ptr<float>(),
                q_del.data_ptr<float>(), k_del.data_ptr<float>(), v_del.data_ptr<float>(), B_sz, H, N, has_v0, delta_lag_keys
            );
        }
    } else {
        const float* v0p = has_v0 ? v0.data_ptr<float>() : nullptr;
        if (D == 64) {
            mixer_pre_fwd_kernel<float, 64><<<grid, 256, 0, stream>>>(
                qkv.data_ptr<float>(), v0p, v0l, cos_t.data_ptr<float>(), sin_t.data_ptr<float>(),
                q_wa.data_ptr<float>(), q_wb.data_ptr<float>(), q_wc.data_ptr<float>(), q_m2.data_ptr<float>(), q_m3.data_ptr<float>(),
                k_wa.data_ptr<float>(), k_wb.data_ptr<float>(), k_wc.data_ptr<float>(), k_m2.data_ptr<float>(), k_m3.data_ptr<float>(),
                v_w.data_ptr<float>(), q_win.data_ptr<float>(), k_win.data_ptr<float>(), v_win.data_ptr<float>(),
                q_del.data_ptr<float>(), k_del.data_ptr<float>(), v_del.data_ptr<float>(), B_sz, H, N, has_v0, delta_lag_keys
            );
        } else {
            mixer_pre_fwd_kernel<float, 32><<<grid, 256, 0, stream>>>(
                qkv.data_ptr<float>(), v0p, v0l, cos_t.data_ptr<float>(), sin_t.data_ptr<float>(),
                q_wa.data_ptr<float>(), q_wb.data_ptr<float>(), q_wc.data_ptr<float>(), q_m2.data_ptr<float>(), q_m3.data_ptr<float>(),
                k_wa.data_ptr<float>(), k_wb.data_ptr<float>(), k_wc.data_ptr<float>(), k_m2.data_ptr<float>(), k_m3.data_ptr<float>(),
                v_w.data_ptr<float>(), q_win.data_ptr<float>(), k_win.data_ptr<float>(), v_win.data_ptr<float>(),
                q_del.data_ptr<float>(), k_del.data_ptr<float>(), v_del.data_ptr<float>(), B_sz, H, N, has_v0, delta_lag_keys
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_win, k_win, v_win, q_del, k_del, v_del};
}

std::vector<torch::Tensor> mk_mixer_pre_bwd(
    torch::Tensor qkv, torch::Tensor v0, torch::Tensor v0_logit,
    torch::Tensor cos_t, torch::Tensor sin_t,
    torch::Tensor q_wa, torch::Tensor q_wb, torch::Tensor q_wc, torch::Tensor q_m2, torch::Tensor q_m3,
    torch::Tensor k_wa, torch::Tensor k_wb, torch::Tensor k_wc, torch::Tensor k_m2, torch::Tensor k_m3,
    torch::Tensor v_w,
    torch::Tensor dq_win, torch::Tensor dk_win, torch::Tensor dv_win,
    torch::Tensor dq_del, torch::Tensor dk_del, torch::Tensor dv_del,
    int H, bool has_v0, bool delta_lag_keys
) {
    int B_sz, N, dim, D;
    check_mixer_pre_common(qkv, v0, v0_logit, cos_t, sin_t, q_wa, q_wb, q_wc, q_m2, q_m3, k_wa, k_wb, k_wc, k_m2, k_m3, v_w, H, has_v0, B_sz, N, dim, D);
    const auto dev = qkv.device();
    const int64_t g4_arr[4] = {B_sz, H, N, D};
    const torch::IntArrayRef g4_shape(g4_arr, 4);
    for (const auto& tg : {dq_win, dk_win, dv_win, dq_del, dk_del, dv_del}) {
        check_cuda_f32(tg, dev, "mixer_pre_bwd_grad");
        TORCH_CHECK(tg.sizes() == g4_shape, "Expected [B, H, N, D] FP32 gradient");
    }
    const c10::cuda::CUDAGuard guard(dev);
    auto fopts = qkv.options().dtype(torch::kFloat32);
    auto dqkv = torch::empty_like(qkv);
    auto dv0 = has_v0 ? torch::empty({B_sz, N, dim}, fopts) : torch::empty({0}, fopts);
    auto dv0l = has_v0 ? torch::zeros({H}, fopts) : torch::empty({0}, fopts);
    auto dq_wa = torch::zeros_like(q_wa), dq_wb = torch::zeros_like(q_wb), dq_wc = torch::zeros_like(q_wc);
    auto dq_m2 = torch::zeros_like(q_m2), dq_m3 = torch::zeros_like(q_m3);
    auto dk_wa = torch::zeros_like(k_wa), dk_wb = torch::zeros_like(k_wb), dk_wc = torch::zeros_like(k_wc);
    auto dk_m2 = torch::zeros_like(k_m2), dk_m3 = torch::zeros_like(k_m3);
    auto dv_w = torch::zeros_like(v_w);
    if (B_sz == 0 || N == 0) {
        return {dqkv, dv0, dv0l, dq_wa, dq_wb, dq_wc, dq_m2, dq_m3, dk_wa, dk_wb, dk_wc, dk_m2, dk_m3, dv_w};
    }
    dim3 grid(B_sz * H, (N + 23) / 24);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const float* v0l = has_v0 ? v0_logit.data_ptr<float>() : nullptr;
    float* dv0p = has_v0 ? dv0.data_ptr<float>() : nullptr;
    float* dv0lp = has_v0 ? dv0l.data_ptr<float>() : nullptr;
    if (qkv.scalar_type() == torch::kFloat16) {
        const __half* qp = reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>());
        const __half* v0p = has_v0 ? reinterpret_cast<const __half*>(v0.data_ptr<at::Half>()) : nullptr;
        __half* dqp = reinterpret_cast<__half*>(dqkv.data_ptr<at::Half>());
        if (D == 64) {
            mixer_pre_bwd_kernel<__half, 64><<<grid, 256, 0, stream>>>(
                qp, v0p, v0l, cos_t.data_ptr<float>(), sin_t.data_ptr<float>(),
                q_wa.data_ptr<float>(), q_wb.data_ptr<float>(), q_wc.data_ptr<float>(), q_m2.data_ptr<float>(), q_m3.data_ptr<float>(),
                k_wa.data_ptr<float>(), k_wb.data_ptr<float>(), k_wc.data_ptr<float>(), k_m2.data_ptr<float>(), k_m3.data_ptr<float>(),
                v_w.data_ptr<float>(), dq_win.data_ptr<float>(), dk_win.data_ptr<float>(), dv_win.data_ptr<float>(),
                dq_del.data_ptr<float>(), dk_del.data_ptr<float>(), dv_del.data_ptr<float>(),
                dqp, dv0p, dv0lp, dq_wa.data_ptr<float>(), dq_wb.data_ptr<float>(), dq_wc.data_ptr<float>(), dq_m2.data_ptr<float>(), dq_m3.data_ptr<float>(),
                dk_wa.data_ptr<float>(), dk_wb.data_ptr<float>(), dk_wc.data_ptr<float>(), dk_m2.data_ptr<float>(), dk_m3.data_ptr<float>(),
                dv_w.data_ptr<float>(), B_sz, H, N, has_v0, delta_lag_keys
            );
        } else {
            mixer_pre_bwd_kernel<__half, 32><<<grid, 256, 0, stream>>>(
                qp, v0p, v0l, cos_t.data_ptr<float>(), sin_t.data_ptr<float>(),
                q_wa.data_ptr<float>(), q_wb.data_ptr<float>(), q_wc.data_ptr<float>(), q_m2.data_ptr<float>(), q_m3.data_ptr<float>(),
                k_wa.data_ptr<float>(), k_wb.data_ptr<float>(), k_wc.data_ptr<float>(), k_m2.data_ptr<float>(), k_m3.data_ptr<float>(),
                v_w.data_ptr<float>(), dq_win.data_ptr<float>(), dk_win.data_ptr<float>(), dv_win.data_ptr<float>(),
                dq_del.data_ptr<float>(), dk_del.data_ptr<float>(), dv_del.data_ptr<float>(),
                dqp, dv0p, dv0lp, dq_wa.data_ptr<float>(), dq_wb.data_ptr<float>(), dq_wc.data_ptr<float>(), dq_m2.data_ptr<float>(), dq_m3.data_ptr<float>(),
                dk_wa.data_ptr<float>(), dk_wb.data_ptr<float>(), dk_wc.data_ptr<float>(), dk_m2.data_ptr<float>(), dk_m3.data_ptr<float>(),
                dv_w.data_ptr<float>(), B_sz, H, N, has_v0, delta_lag_keys
            );
        }
    } else {
        const float* v0p = has_v0 ? v0.data_ptr<float>() : nullptr;
        if (D == 64) {
            mixer_pre_bwd_kernel<float, 64><<<grid, 256, 0, stream>>>(
                qkv.data_ptr<float>(), v0p, v0l, cos_t.data_ptr<float>(), sin_t.data_ptr<float>(),
                q_wa.data_ptr<float>(), q_wb.data_ptr<float>(), q_wc.data_ptr<float>(), q_m2.data_ptr<float>(), q_m3.data_ptr<float>(),
                k_wa.data_ptr<float>(), k_wb.data_ptr<float>(), k_wc.data_ptr<float>(), k_m2.data_ptr<float>(), k_m3.data_ptr<float>(),
                v_w.data_ptr<float>(), dq_win.data_ptr<float>(), dk_win.data_ptr<float>(), dv_win.data_ptr<float>(),
                dq_del.data_ptr<float>(), dk_del.data_ptr<float>(), dv_del.data_ptr<float>(),
                dqkv.data_ptr<float>(), dv0p, dv0lp, dq_wa.data_ptr<float>(), dq_wb.data_ptr<float>(), dq_wc.data_ptr<float>(), dq_m2.data_ptr<float>(), dq_m3.data_ptr<float>(),
                dk_wa.data_ptr<float>(), dk_wb.data_ptr<float>(), dk_wc.data_ptr<float>(), dk_m2.data_ptr<float>(), dk_m3.data_ptr<float>(),
                dv_w.data_ptr<float>(), B_sz, H, N, has_v0, delta_lag_keys
            );
        } else {
            mixer_pre_bwd_kernel<float, 32><<<grid, 256, 0, stream>>>(
                qkv.data_ptr<float>(), v0p, v0l, cos_t.data_ptr<float>(), sin_t.data_ptr<float>(),
                q_wa.data_ptr<float>(), q_wb.data_ptr<float>(), q_wc.data_ptr<float>(), q_m2.data_ptr<float>(), q_m3.data_ptr<float>(),
                k_wa.data_ptr<float>(), k_wb.data_ptr<float>(), k_wc.data_ptr<float>(), k_m2.data_ptr<float>(), k_m3.data_ptr<float>(),
                v_w.data_ptr<float>(), dq_win.data_ptr<float>(), dk_win.data_ptr<float>(), dv_win.data_ptr<float>(),
                dq_del.data_ptr<float>(), dk_del.data_ptr<float>(), dv_del.data_ptr<float>(),
                dqkv.data_ptr<float>(), dv0p, dv0lp, dq_wa.data_ptr<float>(), dq_wb.data_ptr<float>(), dq_wc.data_ptr<float>(), dq_m2.data_ptr<float>(), dq_m3.data_ptr<float>(),
                dk_wa.data_ptr<float>(), dk_wb.data_ptr<float>(), dk_wc.data_ptr<float>(), dk_m2.data_ptr<float>(), dk_m3.data_ptr<float>(),
                dv_w.data_ptr<float>(), B_sz, H, N, has_v0, delta_lag_keys
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dqkv, dv0, dv0l, dq_wa, dq_wb, dq_wc, dq_m2, dq_m3, dk_wa, dk_wb, dk_wc, dk_m2, dk_m3, dv_w};
}

std::vector<torch::Tensor> mk_delta_gates_act_fwd(
    torch::Tensor raw, double cap, double beta_max, bool delta_lag_keys
) {
    TORCH_CHECK(raw.is_cuda() && raw.dim() == 3 && raw.size(2) > 0 && raw.size(2) % 2 == 0, "Invalid raw delta gates");
    check_cuda_f32(raw, raw.device(), "raw");
    const c10::cuda::CUDAGuard guard(raw.device());
    int B_sz = static_cast<int>(raw.size(0)), N = static_cast<int>(raw.size(1)), H = static_cast<int>(raw.size(2) / 2);
    auto a = torch::empty({B_sz, H, N}, raw.options());
    auto beta = torch::empty({B_sz, H, N}, raw.options());
    int64_t total = static_cast<int64_t>(B_sz) * H * N;
    if (total > 0) {
        int blocks = static_cast<int>((total + 255) / 256);
        delta_gates_act_fwd_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            raw.data_ptr<float>(), a.data_ptr<float>(), beta.data_ptr<float>(),
            B_sz, H, N, static_cast<float>(cap), static_cast<float>(beta_max), delta_lag_keys
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {a, beta};
}

torch::Tensor mk_delta_gates_act_bwd(
    torch::Tensor raw, torch::Tensor da, torch::Tensor db, double cap, double beta_max, bool delta_lag_keys
) {
    TORCH_CHECK(raw.is_cuda() && raw.dim() == 3 && raw.size(2) > 0 && raw.size(2) % 2 == 0, "Invalid raw delta gates");
    const auto dev = raw.device();
    check_cuda_f32(raw, dev, "raw");
    check_cuda_f32(da, dev, "da");
    check_cuda_f32(db, dev, "db");
    int B_sz = static_cast<int>(raw.size(0)), N = static_cast<int>(raw.size(1)), H = static_cast<int>(raw.size(2) / 2);
    const int64_t g_arr[3] = {B_sz, H, N};
    const torch::IntArrayRef g_shape(g_arr, 3);
    TORCH_CHECK(da.sizes() == g_shape && db.sizes() == g_shape, "da/db shape mismatch");
    const c10::cuda::CUDAGuard guard(dev);
    auto draw = torch::empty_like(raw);
    int64_t total = static_cast<int64_t>(B_sz) * H * N;
    if (total > 0) {
        int blocks = static_cast<int>((total + 255) / 256);
        delta_gates_act_bwd_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            raw.data_ptr<float>(), da.data_ptr<float>(), db.data_ptr<float>(), draw.data_ptr<float>(),
            B_sz, H, N, static_cast<float>(cap), static_cast<float>(beta_max), delta_lag_keys
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return draw;
}

std::vector<torch::Tensor> mk_window_fwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor null_k, int W, bool save_lse
) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 4 && W >= 1 && W <= 32, "Window args");
    const auto dev = q.device();
    check_cuda_f32(q, dev, "q");
    check_cuda_f32(k, dev, "k");
    check_cuda_f32(v, dev, "v");
    check_cuda_f32(null_k, dev, "null_k");
    int B_sz = static_cast<int>(q.size(0)), H = static_cast<int>(q.size(1)), N = static_cast<int>(q.size(2)), D = static_cast<int>(q.size(3));
    TORCH_CHECK((D == 32 || D == 64) && k.sizes() == q.sizes() && v.sizes() == q.sizes() &&
                null_k.sizes() == torch::IntArrayRef({H, D}), "Window fwd shape mismatch");
    const c10::cuda::CUDAGuard guard(dev);
    q = ensure_16b_aligned(q);
    k = ensure_16b_aligned(k);
    v = ensure_16b_aligned(v);
    null_k = ensure_16b_aligned(null_k);
    int BH = B_sz * H;
    auto out = torch::empty_like(q);
    auto rmax = save_lse ? torch::empty({BH, N}, q.options()) : torch::empty({0}, q.options());
    auto isum = save_lse ? torch::empty({BH, N}, q.options()) : torch::empty({0}, q.options());
    if (BH == 0 || N == 0) return {out, rmax, isum};
    float scale_log2 = (1.0f / sqrtf(static_cast<float>(D))) * 1.4426950408889634f;
    dim3 grid(BH, (N + 31) / 32);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    float* rmp = save_lse ? rmax.data_ptr<float>() : nullptr;
    float* isp = save_lse ? isum.data_ptr<float>() : nullptr;
    if (D == 64) {
        if (W <= 24) {
            if (save_lse) window_attn_fwd_kernel<64, 56, true><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
            else window_attn_fwd_kernel<64, 56, false><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
        } else {
            if (save_lse) window_attn_fwd_kernel<64, 64, true><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
            else window_attn_fwd_kernel<64, 64, false><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
        }
    } else {
        if (W <= 24) {
            if (save_lse) window_attn_fwd_kernel<32, 56, true><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
            else window_attn_fwd_kernel<32, 56, false><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
        } else {
            if (save_lse) window_attn_fwd_kernel<32, 64, true><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
            else window_attn_fwd_kernel<32, 64, false><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, rmax, isum};
}

std::vector<torch::Tensor> mk_window_bwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor null_k,
    torch::Tensor out, torch::Tensor do_in, torch::Tensor rmax, torch::Tensor isum, int W
) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 4 && W >= 1 && W <= 32, "Window bwd args");
    const auto dev = q.device();
    for (const auto& t : {q, k, v, null_k, out, do_in, rmax, isum}) check_cuda_f32(t, dev, "window_bwd");
    int B_sz = static_cast<int>(q.size(0)), H = static_cast<int>(q.size(1)), N = static_cast<int>(q.size(2)), D = static_cast<int>(q.size(3));
    int BH = B_sz * H;
    TORCH_CHECK((D == 32 || D == 64) && k.sizes() == q.sizes() && v.sizes() == q.sizes() &&
                out.sizes() == q.sizes() && do_in.sizes() == q.sizes() &&
                null_k.sizes() == torch::IntArrayRef({H, D}) &&
                rmax.numel() == static_cast<int64_t>(BH) * N && isum.numel() == static_cast<int64_t>(BH) * N,
                "Window bwd shape mismatch");
    const c10::cuda::CUDAGuard guard(dev);
    q = ensure_16b_aligned(q);
    k = ensure_16b_aligned(k);
    v = ensure_16b_aligned(v);
    null_k = ensure_16b_aligned(null_k);
    out = ensure_16b_aligned(out);
    do_in = ensure_16b_aligned(do_in);
    int num_tiles = (N + 31) / 32;
    auto dq = torch::empty_like(q), dk = torch::empty_like(k), dv = torch::empty_like(v);
    if (BH == 0 || N == 0) return {dq, dk, dv, torch::zeros_like(null_k)};
    auto delta = torch::empty({BH, N}, q.options());
    auto dnull = torch::zeros_like(null_k);
    float scale = 1.0f / sqrtf(static_cast<float>(D));
    float scale_log2 = scale * 1.4426950408889634f;
    dim3 grid(BH, num_tiles);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (D == 64) {
        if (W <= 24) {
            window_attn_bwd_dq_kernel<64, 56><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(), out.data_ptr<float>(), do_in.data_ptr<float>(), rmax.data_ptr<float>(), isum.data_ptr<float>(), dq.data_ptr<float>(), delta.data_ptr<float>(), dnull.data_ptr<float>(), H, N, W, scale, scale_log2);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            window_attn_bwd_dkv_kernel<64, 56><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), do_in.data_ptr<float>(), rmax.data_ptr<float>(), isum.data_ptr<float>(), delta.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(), N, W, scale, scale_log2);
        } else {
            window_attn_bwd_dq_kernel<64, 64><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(), out.data_ptr<float>(), do_in.data_ptr<float>(), rmax.data_ptr<float>(), isum.data_ptr<float>(), dq.data_ptr<float>(), delta.data_ptr<float>(), dnull.data_ptr<float>(), H, N, W, scale, scale_log2);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            window_attn_bwd_dkv_kernel<64, 64><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), do_in.data_ptr<float>(), rmax.data_ptr<float>(), isum.data_ptr<float>(), delta.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(), N, W, scale, scale_log2);
        }
    } else {
        if (W <= 24) {
            window_attn_bwd_dq_kernel<32, 56><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(), out.data_ptr<float>(), do_in.data_ptr<float>(), rmax.data_ptr<float>(), isum.data_ptr<float>(), dq.data_ptr<float>(), delta.data_ptr<float>(), dnull.data_ptr<float>(), H, N, W, scale, scale_log2);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            window_attn_bwd_dkv_kernel<32, 56><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), do_in.data_ptr<float>(), rmax.data_ptr<float>(), isum.data_ptr<float>(), delta.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(), N, W, scale, scale_log2);
        } else {
            window_attn_bwd_dq_kernel<32, 64><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(), out.data_ptr<float>(), do_in.data_ptr<float>(), rmax.data_ptr<float>(), isum.data_ptr<float>(), dq.data_ptr<float>(), delta.data_ptr<float>(), dnull.data_ptr<float>(), H, N, W, scale, scale_log2);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            window_attn_bwd_dkv_kernel<32, 64><<<grid, 256, 0, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), do_in.data_ptr<float>(), rmax.data_ptr<float>(), isum.data_ptr<float>(), delta.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(), N, W, scale, scale_log2);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv, dnull};
}

std::vector<torch::Tensor> mk_delta_v3_fwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor a, torch::Tensor beta, bool save_for_bwd
) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(2) == 64, "Delta V3 expects [BH, N, 64] FP32");
    const auto dev = q.device();
    for (const auto& t : {q, k, v, a, beta}) check_cuda_f32(t, dev, "delta_v3_fwd");
    int64_t bh64 = q.size(0), n64 = q.size(1);
    TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes() &&
                a.sizes() == torch::IntArrayRef({bh64, n64}) && beta.sizes() == torch::IntArrayRef({bh64, n64}),
                "Delta V3 fwd shape mismatch");
    TORCH_CHECK(bh64 >= 1 && n64 >= 1 && n64 <= INT_MAX - 32, "BH/N range");
    int64_t nc64 = (n64 + 31) / 32;
    TORCH_CHECK(bh64 * nc64 <= INT_MAX && 2 * bh64 <= INT_MAX, "Grid overflow");
    const c10::cuda::CUDAGuard guard(dev);
    int bh = static_cast<int>(bh64), n = static_cast<int>(n64), nc = static_cast<int>(nc64);
    int total_chunks = bh * nc;
    auto opts = q.options();
    auto U = torch::empty({bh64, nc64, 32, 64}, opts);
    auto W = torch::empty({bh64, nc64, 32, 64}, opts);
    auto M = torch::empty({bh64, nc64, 32, 32}, opts);
    auto P = torch::empty({bh64, nc64, 32}, opts);
    auto Z = torch::empty({bh64, nc64, 32}, opts);
    auto Y = torch::empty_like(q);
    auto L = save_for_bwd ? torch::empty({bh64, nc64, 32, 32}, opts) : torch::empty({0}, opts);
    auto Sh = save_for_bwd ? torch::empty({bh64, nc64, 64, 64}, opts) : torch::empty({0}, opts);
    auto E = save_for_bwd ? torch::empty({bh64, nc64, 32, 64}, opts) : torch::empty({0}, opts);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    delta_v3_a_kernel<<<total_chunks, 256, 0, stream>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), a.data_ptr<float>(), beta.data_ptr<float>(),
        U.data_ptr<float>(), W.data_ptr<float>(), M.data_ptr<float>(), P.data_ptr<float>(), Z.data_ptr<float>(),
        save_for_bwd ? L.data_ptr<float>() : nullptr, n, nc
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (save_for_bwd) {
        delta_v3_b_kernel<true><<<2 * bh, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), U.data_ptr<float>(), W.data_ptr<float>(),
            M.data_ptr<float>(), P.data_ptr<float>(), Z.data_ptr<float>(),
            Y.data_ptr<float>(), Sh.data_ptr<float>(), E.data_ptr<float>(), n, nc
        );
    } else {
        delta_v3_b_kernel<false><<<2 * bh, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), U.data_ptr<float>(), W.data_ptr<float>(),
            M.data_ptr<float>(), P.data_ptr<float>(), Z.data_ptr<float>(),
            Y.data_ptr<float>(), nullptr, nullptr, n, nc
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (save_for_bwd) return {Y, U, W, L, Sh, E, M, P, Z};
    return {Y};
}

std::vector<torch::Tensor> mk_delta_v3_bwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor a, torch::Tensor beta,
    torch::Tensor U, torch::Tensor W, torch::Tensor L, torch::Tensor Sh, torch::Tensor E,
    torch::Tensor M, torch::Tensor P, torch::Tensor Z, torch::Tensor dy
) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(2) == 64, "Delta V3 bwd expects [BH, N, 64]");
    const auto dev = q.device();
    for (const auto& t : {q, k, v, a, beta, U, W, L, Sh, E, M, P, Z, dy}) check_cuda_f32(t, dev, "delta_v3_bwd");
    int64_t bh64 = q.size(0), n64 = q.size(1);
    TORCH_CHECK(bh64 >= 1 && n64 >= 1 && n64 <= INT_MAX - 32, "BH/N range");
    int64_t nc64 = (n64 + 31) / 32;
    TORCH_CHECK(bh64 * nc64 <= INT_MAX && 2 * bh64 <= INT_MAX, "Grid overflow");
    TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes() && dy.sizes() == q.sizes() &&
                a.sizes() == torch::IntArrayRef({bh64, n64}) && beta.sizes() == torch::IntArrayRef({bh64, n64}) &&
                U.sizes() == torch::IntArrayRef({bh64, nc64, 32, 64}) && W.sizes() == torch::IntArrayRef({bh64, nc64, 32, 64}) &&
                E.sizes() == torch::IntArrayRef({bh64, nc64, 32, 64}) && Sh.sizes() == torch::IntArrayRef({bh64, nc64, 64, 64}) &&
                L.sizes() == torch::IntArrayRef({bh64, nc64, 32, 32}) && M.sizes() == torch::IntArrayRef({bh64, nc64, 32, 32}) &&
                P.sizes() == torch::IntArrayRef({bh64, nc64, 32}) && Z.sizes() == torch::IntArrayRef({bh64, nc64, 32}),
                "Delta V3 bwd saved-tensor shape mismatch");
    const c10::cuda::CUDAGuard guard(dev);
    int bh = static_cast<int>(bh64), n = static_cast<int>(n64), nc = static_cast<int>(nc64);
    int total_chunks = bh * nc;
    auto opts = q.options();
    auto Gh = torch::empty({bh64, nc64, 64, 64}, opts);
    auto DU = torch::empty({bh64, nc64, 32, 64}, opts);
    auto DW = torch::empty({bh64, nc64, 32, 64}, opts);
    auto dq = torch::empty_like(q), dk = torch::empty_like(k), dv = torch::empty_like(v);
    auto da = torch::empty_like(a), db = torch::empty_like(beta);
    TORCH_CHECK(
        ((reinterpret_cast<uintptr_t>(DW.data_ptr()) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(dq.data_ptr()) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(dk.data_ptr()) & 15ULL) == 0ULL),
        "Delta V3 bwd float4 outputs must be 16-byte aligned"
    );
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    delta_v3_reverse_kernel<<<2 * bh, 256, 0, stream>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), W.data_ptr<float>(), M.data_ptr<float>(),
        P.data_ptr<float>(), Z.data_ptr<float>(), dy.data_ptr<float>(),
        Gh.data_ptr<float>(), DU.data_ptr<float>(), n, nc
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    delta_v3_local_bwd_kernel<<<total_chunks, 256, 0, stream>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), a.data_ptr<float>(),
        Sh.data_ptr<float>(), E.data_ptr<float>(), Gh.data_ptr<float>(), dy.data_ptr<float>(), DU.data_ptr<float>(),
        dq.data_ptr<float>(), dk.data_ptr<float>(), DW.data_ptr<float>(), da.data_ptr<float>(), n, nc
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    delta_v3_stage_a_bwd_kernel<<<total_chunks, 256, 0, stream>>>(
        k.data_ptr<float>(), v.data_ptr<float>(), a.data_ptr<float>(), beta.data_ptr<float>(),
        U.data_ptr<float>(), W.data_ptr<float>(), L.data_ptr<float>(), DU.data_ptr<float>(), DW.data_ptr<float>(),
        dk.data_ptr<float>(), dv.data_ptr<float>(), da.data_ptr<float>(), db.data_ptr<float>(), n, nc
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv, da, db};
}

torch::Tensor mk_suffix_plan(torch::Tensor ids, int max_order) {
    TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && !ids.is_neg() && ids.scalar_type() == torch::kInt64 && ids.dim() == 2, "ids [B, N] int64 CUDA");
    const c10::cuda::CUDAGuard guard(ids.device());
    int B_sz = static_cast<int>(ids.size(0)), N = static_cast<int>(ids.size(1));
    TORCH_CHECK(N <= 1024 && max_order >= 1 && max_order <= 3, "N <= 1024, max_order in {1,2,3}");
    auto out = torch::empty({B_sz, N, 2}, ids.options());
    if (B_sz == 0 || N == 0) return out;
    dim3 grid((N + 7) / 8, B_sz);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (N <= 512) {
        suffix_plan_kernel<512><<<grid, 256, 0, stream>>>(ids.data_ptr<int64_t>(), out.data_ptr<int64_t>(), N, max_order);
    } else {
        suffix_plan_kernel<1024><<<grid, 256, 0, stream>>>(ids.data_ptr<int64_t>(), out.data_ptr<int64_t>(), N, max_order);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> mk_mixer_post_pointer_fwd(
    torch::Tensor x_norm, torch::Tensor window, torch::Tensor delta,
    torch::Tensor dnorm_w, torch::Tensor dgate_val,
    torch::Tensor route, torch::Tensor keep_logit, torch::Tensor read_term, torch::Tensor bias_table,
    bool has_pointer, bool save_bwd
) {
    TORCH_CHECK(x_norm.is_cuda() && window.dim() == 4 && x_norm.dim() == 3, "Post-mixer dims");
    const auto dev = x_norm.device();
    check_cuda_fp(x_norm, dev, "x_norm");
    check_cuda_f32(window, dev, "window");
    check_cuda_f32(delta, dev, "delta");
    check_cuda_f32(dnorm_w, dev, "dnorm_w");
    check_cuda_f32(dgate_val, dev, "dgate_val");
    int B_sz = static_cast<int>(window.size(0)), H = static_cast<int>(window.size(1));
    int N = static_cast<int>(window.size(2)), D_HEAD = static_cast<int>(window.size(3));
    TORCH_CHECK(H > 0 && (D_HEAD == 32 || D_HEAD == 64) && (H * D_HEAD <= 1024) && (!has_pointer || N <= 1024), "Post-mixer shape");
    int dim = H * D_HEAD;
    TORCH_CHECK(delta.sizes() == window.sizes() && x_norm.sizes() == torch::IntArrayRef({B_sz, N, dim}) &&
                dgate_val.sizes() == x_norm.sizes() && dnorm_w.numel() == dim, "Post-mixer tensor shapes");
    if (has_pointer) {
        TORCH_CHECK(route.is_cuda() && route.device() == dev && route.is_contiguous() && !route.is_neg() &&
                    route.scalar_type() == torch::kInt64 && route.sizes() == torch::IntArrayRef({B_sz, N, 2}), "Invalid route");
        check_cuda_f32(keep_logit, dev, "keep_logit");
        check_cuda_f32(read_term, dev, "read_term");
        check_cuda_f32(bias_table, dev, "bias_table");
        TORCH_CHECK(keep_logit.sizes() == torch::IntArrayRef({B_sz, N}) &&
                    read_term.sizes() == torch::IntArrayRef({B_sz, N}) &&
                    bias_table.sizes() == torch::IntArrayRef({3, 2}), "Pointer aux shapes");
    }
    const c10::cuda::CUDAGuard guard(dev);
    auto mixed = torch::empty_like(x_norm);
    auto fopts = window.options();
    auto keep = has_pointer ? torch::empty({B_sz, N}, fopts) : torch::empty({0}, fopts);
    auto log_pref = has_pointer ? torch::empty({B_sz, N}, fopts) : torch::empty({0}, fopts);
    auto dinv = save_bwd ? torch::empty({B_sz, H, N}, fopts) : torch::empty({0}, fopts);
    auto pw = (has_pointer && save_bwd) ? torch::empty({B_sz, N, 2}, fopts) : torch::empty({0}, fopts);
    auto ppi = (has_pointer && save_bwd) ? torch::empty({B_sz, N, 2}, fopts) : torch::empty({0}, fopts);
    auto per = (has_pointer && save_bwd) ? torch::empty({B_sz, N, 2}, fopts) : torch::empty({0}, fopts);
    if (B_sz == 0 || N == 0) return {mixed, keep, log_pref, dinv, pw, ppi, per};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (has_pointer) {
        pointer_logprefix_fwd_kernel<<<B_sz, 256, 0, stream>>>(
            keep_logit.data_ptr<float>(), keep.data_ptr<float>(), log_pref.data_ptr<float>(), N
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    dim3 grid(B_sz, (N + 7) / 8);
    const int64_t* rp = has_pointer ? route.data_ptr<int64_t>() : nullptr;
    const float* rtp = has_pointer ? read_term.data_ptr<float>() : nullptr;
    const float* btp = has_pointer ? bias_table.data_ptr<float>() : nullptr;
    const float* lpp = has_pointer ? log_pref.data_ptr<float>() : nullptr;
    float* dinvp = save_bwd ? dinv.data_ptr<float>() : nullptr;
    float* pwp = (has_pointer && save_bwd) ? pw.data_ptr<float>() : nullptr;
    float* ppip = (has_pointer && save_bwd) ? ppi.data_ptr<float>() : nullptr;
    float* perp = (has_pointer && save_bwd) ? per.data_ptr<float>() : nullptr;

    if (x_norm.scalar_type() == torch::kFloat16) {
        if (D_HEAD == 64) launch_post_fwd<__half, 64>(grid, stream, x_norm, window, delta, dnorm_w, dgate_val, rp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
        else launch_post_fwd<__half, 32>(grid, stream, x_norm, window, delta, dnorm_w, dgate_val, rp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
    } else {
        if (D_HEAD == 64) launch_post_fwd<float, 64>(grid, stream, x_norm, window, delta, dnorm_w, dgate_val, rp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
        else launch_post_fwd<float, 32>(grid, stream, x_norm, window, delta, dnorm_w, dgate_val, rp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {mixed, keep, log_pref, dinv, pw, ppi, per};
}

std::vector<torch::Tensor> mk_mixer_post_pointer_bwd(
    torch::Tensor x_norm, torch::Tensor delta, torch::Tensor dnorm_w, torch::Tensor dgate_val,
    torch::Tensor dinv_rms, torch::Tensor route, torch::Tensor keep, torch::Tensor log_pref,
    torch::Tensor pw, torch::Tensor ppi, torch::Tensor per, torch::Tensor dmixed,
    bool has_pointer
) {
    TORCH_CHECK(x_norm.is_cuda() && delta.dim() == 4 && x_norm.dim() == 3, "Post-mixer bwd dims");
    const auto dev = x_norm.device();
    check_cuda_fp(x_norm, dev, "x_norm");
    for (const auto& t : {delta, dnorm_w, dgate_val, dinv_rms, dmixed}) check_cuda_f32(t, dev, "post_bwd");
    int B_sz = static_cast<int>(delta.size(0)), H = static_cast<int>(delta.size(1));
    int N = static_cast<int>(delta.size(2)), D_HEAD = static_cast<int>(delta.size(3));
    TORCH_CHECK(H > 0 && (D_HEAD == 32 || D_HEAD == 64) && (H * D_HEAD <= 1024) && (!has_pointer || N <= 1024), "Post-mixer bwd shape");
    int dim = H * D_HEAD;
    TORCH_CHECK(x_norm.sizes() == torch::IntArrayRef({B_sz, N, dim}) && dgate_val.sizes() == x_norm.sizes() &&
                dmixed.sizes() == x_norm.sizes() && dnorm_w.numel() == dim &&
                dinv_rms.sizes() == torch::IntArrayRef({B_sz, H, N}), "Post-mixer bwd tensor shapes");
    if (has_pointer) {
        TORCH_CHECK(route.is_cuda() && route.device() == dev && route.is_contiguous() && !route.is_neg() &&
                    route.scalar_type() == torch::kInt64 && route.sizes() == torch::IntArrayRef({B_sz, N, 2}), "Invalid route");
        for (const auto& t : {keep, log_pref}) {
            check_cuda_f32(t, dev, "ptr_bwd_1d");
            TORCH_CHECK(t.sizes() == torch::IntArrayRef({B_sz, N}), "keep/log_pref shape");
        }
        for (const auto& t : {pw, ppi, per}) {
            check_cuda_f32(t, dev, "ptr_bwd_2d");
            TORCH_CHECK(t.sizes() == torch::IntArrayRef({B_sz, N, 2}), "pw/ppi/per shape");
        }
    }
    const c10::cuda::CUDAGuard guard(dev);
    auto fopts = delta.options();
    auto dwin = torch::empty_like(delta);
    auto ddel = torch::empty_like(delta);
    auto ddnorm_w = torch::zeros_like(dnorm_w);
    auto ddgate = torch::empty_like(dgate_val);
    auto dx = has_pointer ? torch::zeros(x_norm.sizes(), fopts) : torch::empty({0}, fopts);
    auto dread = has_pointer ? torch::empty({B_sz, N}, fopts) : torch::empty({0}, fopts);
    auto dbias = has_pointer ? torch::zeros({3, 2}, fopts) : torch::empty({0}, fopts);
    auto dkeep_logit = has_pointer ? torch::empty({B_sz, N}, fopts) : torch::empty({0}, fopts);
    if (B_sz == 0 || N == 0) return {dwin, ddel, ddnorm_w, ddgate, dx, dkeep_logit, dread, dbias};

    auto dlp = has_pointer ? torch::zeros({B_sz, N}, fopts) : torch::empty({0}, fopts);
    dim3 grid(B_sz, (N + 31) / 32);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t* rp = has_pointer ? route.data_ptr<int64_t>() : nullptr;
    const float* lpp = has_pointer ? log_pref.data_ptr<float>() : nullptr;
    const float* pwp = has_pointer ? pw.data_ptr<float>() : nullptr;
    const float* ppip = has_pointer ? ppi.data_ptr<float>() : nullptr;
    const float* perp = has_pointer ? per.data_ptr<float>() : nullptr;
    float* dxp = has_pointer ? dx.data_ptr<float>() : nullptr;
    float* drp = has_pointer ? dread.data_ptr<float>() : nullptr;
    float* dbp = has_pointer ? dbias.data_ptr<float>() : nullptr;
    float* dlpp = has_pointer ? dlp.data_ptr<float>() : nullptr;

    if (x_norm.scalar_type() == torch::kFloat16) {
        if (D_HEAD == 64) launch_post_bwd<__half, 64>(grid, stream, x_norm, delta, dnorm_w, dgate_val, dinv_rms, rp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnorm_w, ddgate, dxp, drp, dbp, dlpp, H, N, has_pointer);
        else launch_post_bwd<__half, 32>(grid, stream, x_norm, delta, dnorm_w, dgate_val, dinv_rms, rp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnorm_w, ddgate, dxp, drp, dbp, dlpp, H, N, has_pointer);
    } else {
        if (D_HEAD == 64) launch_post_bwd<float, 64>(grid, stream, x_norm, delta, dnorm_w, dgate_val, dinv_rms, rp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnorm_w, ddgate, dxp, drp, dbp, dlpp, H, N, has_pointer);
        else launch_post_bwd<float, 32>(grid, stream, x_norm, delta, dnorm_w, dgate_val, dinv_rms, rp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnorm_w, ddgate, dxp, drp, dbp, dlpp, H, N, has_pointer);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (has_pointer) {
        pointer_logprefix_bwd_kernel<<<B_sz, 256, 0, stream>>>(
            keep.data_ptr<float>(), dlp.data_ptr<float>(), dkeep_logit.data_ptr<float>(), N
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dwin, ddel, ddnorm_w, ddgate, dx, dkeep_logit, dread, dbias};
}

std::vector<torch::Tensor> mk_mixer_post_pointer_fused_dg_fwd(
    torch::Tensor x_norm, torch::Tensor window, torch::Tensor delta,
    torch::Tensor dnorm_w, torch::Tensor dg_raw, torch::Tensor dg_up_w, torch::Tensor dg_up_b,
    torch::Tensor route, torch::Tensor keep_logit, torch::Tensor read_term, torch::Tensor bias_table,
    bool has_pointer, bool save_bwd, bool out_fp16
) {
    TORCH_CHECK(x_norm.is_cuda() && window.dim() == 4 && x_norm.dim() == 3, "Post-mixer fused_dg dims");
    const auto dev = x_norm.device();
    check_cuda_fp(x_norm, dev, "x_norm");
    for (const auto& t : {window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b}) check_cuda_f32(t, dev, "post_fdg_fwd");
    int B_sz = static_cast<int>(window.size(0)), H = static_cast<int>(window.size(1));
    int N = static_cast<int>(window.size(2)), D_HEAD = static_cast<int>(window.size(3));
    int dim = H * D_HEAD;
    TORCH_CHECK(H > 0 && (D_HEAD == 32 || D_HEAD == 64) && dim <= 256 && (!has_pointer || N <= 1024), "Post-mixer fused_dg shape");
    const int64_t x3_arr[3] = {B_sz, N, dim};
    const int64_t r3_arr[3] = {B_sz, N, 16};
    const int64_t w2_arr[2] = {dim, 16};
    const int64_t b1_arr[1] = {dim};
    TORCH_CHECK(delta.sizes() == window.sizes() && x_norm.sizes() == torch::IntArrayRef(x3_arr, 3) &&
                dg_raw.sizes() == torch::IntArrayRef(r3_arr, 3) &&
                dg_up_w.sizes() == torch::IntArrayRef(w2_arr, 2) &&
                dg_up_b.sizes() == torch::IntArrayRef(b1_arr, 1) &&
                dnorm_w.numel() == dim, "Post-mixer fused_dg tensor shapes");
    if (has_pointer) {
        const int64_t rt_arr[3] = {B_sz, N, 2};
        const int64_t bn_arr[2] = {B_sz, N};
        const int64_t bt_arr[2] = {3, 2};
        TORCH_CHECK(route.is_cuda() && route.device() == dev && route.is_contiguous() && !route.is_neg() &&
                    route.scalar_type() == torch::kInt64 && route.sizes() == torch::IntArrayRef(rt_arr, 3), "Invalid route");
        check_cuda_f32(keep_logit, dev, "keep_logit");
        check_cuda_f32(read_term, dev, "read_term");
        check_cuda_f32(bias_table, dev, "bias_table");
        TORCH_CHECK(keep_logit.sizes() == torch::IntArrayRef(bn_arr, 2) &&
                    read_term.sizes() == torch::IntArrayRef(bn_arr, 2) &&
                    bias_table.sizes() == torch::IntArrayRef(bt_arr, 2), "Pointer aux shapes");
    }
    const c10::cuda::CUDAGuard guard(dev);
    auto mixed = torch::empty(x_norm.sizes(), x_norm.options().dtype(out_fp16 ? torch::kFloat16 : torch::kFloat32));
    auto fopts = window.options();
    auto keep = has_pointer ? torch::empty({B_sz, N}, fopts) : torch::empty({0}, fopts);
    auto log_pref = has_pointer ? torch::empty({B_sz, N}, fopts) : torch::empty({0}, fopts);
    auto dinv = save_bwd ? torch::empty({B_sz, H, N}, fopts) : torch::empty({0}, fopts);
    auto pw = (has_pointer && save_bwd) ? torch::empty({B_sz, N, 2}, fopts) : torch::empty({0}, fopts);
    auto ppi = (has_pointer && save_bwd) ? torch::empty({B_sz, N, 2}, fopts) : torch::empty({0}, fopts);
    auto per = (has_pointer && save_bwd) ? torch::empty({B_sz, N, 2}, fopts) : torch::empty({0}, fopts);
    if (B_sz == 0 || N == 0) return {mixed, keep, log_pref, dinv, pw, ppi, per};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (has_pointer) {
        pointer_logprefix_fwd_kernel<<<B_sz, 256, 0, stream>>>(
            keep_logit.data_ptr<float>(), keep.data_ptr<float>(), log_pref.data_ptr<float>(), N
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    dim3 grid(B_sz, (N + 31) / 32);
    const int64_t* rp = has_pointer ? route.data_ptr<int64_t>() : nullptr;
    const float* rtp = has_pointer ? read_term.data_ptr<float>() : nullptr;
    const float* btp = has_pointer ? bias_table.data_ptr<float>() : nullptr;
    const float* lpp = has_pointer ? log_pref.data_ptr<float>() : nullptr;
    float* dinvp = save_bwd ? dinv.data_ptr<float>() : nullptr;
    float* pwp = (has_pointer && save_bwd) ? pw.data_ptr<float>() : nullptr;
    float* ppip = (has_pointer && save_bwd) ? ppi.data_ptr<float>() : nullptr;
    float* perp = (has_pointer && save_bwd) ? per.data_ptr<float>() : nullptr;

    if (x_norm.scalar_type() == torch::kFloat16) {
        if (out_fp16) {
            if (D_HEAD == 64) launch_post_fused_dg_fwd<__half, __half, 64>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
            else launch_post_fused_dg_fwd<__half, __half, 32>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
        } else {
            if (D_HEAD == 64) launch_post_fused_dg_fwd<__half, float, 64>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
            else launch_post_fused_dg_fwd<__half, float, 32>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
        }
    } else {
        if (out_fp16) {
            if (D_HEAD == 64) launch_post_fused_dg_fwd<float, __half, 64>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
            else launch_post_fused_dg_fwd<float, __half, 32>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
        } else {
            if (D_HEAD == 64) launch_post_fused_dg_fwd<float, float, 64>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
            else launch_post_fused_dg_fwd<float, float, 32>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {mixed, keep, log_pref, dinv, pw, ppi, per};
}

std::vector<torch::Tensor> mk_mixer_post_pointer_fused_dg_bwd(
    torch::Tensor x_norm, torch::Tensor delta, torch::Tensor dnorm_w,
    torch::Tensor dg_raw, torch::Tensor dg_up_w, torch::Tensor dg_up_b,
    torch::Tensor dinv_rms, torch::Tensor route, torch::Tensor keep, torch::Tensor log_pref,
    torch::Tensor pw, torch::Tensor ppi, torch::Tensor per, torch::Tensor dmixed,
    bool has_pointer
) {
    TORCH_CHECK(x_norm.is_cuda() && delta.dim() == 4 && x_norm.dim() == 3, "Post-mixer fused_dg bwd dims");
    const auto dev = x_norm.device();
    check_cuda_fp(x_norm, dev, "x_norm");
    check_cuda_fp(dmixed, dev, "dmixed");
    for (const auto& t : {delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms}) check_cuda_f32(t, dev, "post_fdg_bwd");
    int B_sz = static_cast<int>(delta.size(0)), H = static_cast<int>(delta.size(1));
    int N = static_cast<int>(delta.size(2)), D_HEAD = static_cast<int>(delta.size(3));
    int dim = H * D_HEAD;
    TORCH_CHECK(H > 0 && (D_HEAD == 32 || D_HEAD == 64) && dim <= 256 && (!has_pointer || N <= 1024), "Post-mixer fused_dg bwd shape");
    const int64_t x3_arr[3] = {B_sz, N, dim};
    const int64_t r3_arr[3] = {B_sz, N, 16};
    const int64_t w2_arr[2] = {dim, 16};
    const int64_t b1_arr[1] = {dim};
    const int64_t di_arr[3] = {B_sz, H, N};
    TORCH_CHECK(x_norm.sizes() == torch::IntArrayRef(x3_arr, 3) && dmixed.sizes() == x_norm.sizes() &&
                dg_raw.sizes() == torch::IntArrayRef(r3_arr, 3) &&
                dg_up_w.sizes() == torch::IntArrayRef(w2_arr, 2) &&
                dg_up_b.sizes() == torch::IntArrayRef(b1_arr, 1) &&
                dnorm_w.numel() == dim && dinv_rms.sizes() == torch::IntArrayRef(di_arr, 3), "Post-mixer fused_dg bwd shapes");
    if (has_pointer) {
        const int64_t rt_arr[3] = {B_sz, N, 2};
        const int64_t bn_arr[2] = {B_sz, N};
        TORCH_CHECK(route.is_cuda() && route.device() == dev && route.is_contiguous() && !route.is_neg() &&
                    route.scalar_type() == torch::kInt64 && route.sizes() == torch::IntArrayRef(rt_arr, 3), "Invalid route");
        for (const auto& t : {keep, log_pref}) {
            check_cuda_f32(t, dev, "ptr_bwd_1d");
            TORCH_CHECK(t.sizes() == torch::IntArrayRef(bn_arr, 2), "keep/log_pref shape");
        }
        for (const auto& t : {pw, ppi, per}) {
            check_cuda_f32(t, dev, "ptr_bwd_2d");
            TORCH_CHECK(t.sizes() == torch::IntArrayRef(rt_arr, 3), "pw/ppi/per shape");
        }
    }
    const c10::cuda::CUDAGuard guard(dev);
    auto fopts = delta.options();
    auto dwin = torch::empty_like(delta);
    auto ddel = torch::empty_like(delta);
    auto ddnorm_w = torch::zeros_like(dnorm_w);
    auto ddg_raw = torch::empty_like(dg_raw);
    auto ddg_up_w = torch::zeros_like(dg_up_w);
    auto ddg_up_b = torch::zeros_like(dg_up_b);
    auto dx = has_pointer ? torch::zeros(x_norm.sizes(), fopts) : torch::empty({0}, fopts);
    auto dread = has_pointer ? torch::empty({B_sz, N}, fopts) : torch::empty({0}, fopts);
    auto dbias = has_pointer ? torch::zeros({3, 2}, fopts) : torch::empty({0}, fopts);
    auto dkeep_logit = has_pointer ? torch::empty({B_sz, N}, fopts) : torch::empty({0}, fopts);
    if (B_sz == 0 || N == 0) return {dwin, ddel, ddnorm_w, ddg_raw, ddg_up_w, ddg_up_b, dx, dkeep_logit, dread, dbias};

    auto dlp = has_pointer ? torch::zeros({B_sz, N}, fopts) : torch::empty({0}, fopts);
    dim3 grid(B_sz, (N + 63) / 64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t* rp = has_pointer ? route.data_ptr<int64_t>() : nullptr;
    const float* lpp = has_pointer ? log_pref.data_ptr<float>() : nullptr;
    const float* pwp = has_pointer ? pw.data_ptr<float>() : nullptr;
    const float* ppip = has_pointer ? ppi.data_ptr<float>() : nullptr;
    const float* perp = has_pointer ? per.data_ptr<float>() : nullptr;
    float* dxp = has_pointer ? dx.data_ptr<float>() : nullptr;
    float* drp = has_pointer ? dread.data_ptr<float>() : nullptr;
    float* dbp = has_pointer ? dbias.data_ptr<float>() : nullptr;
    float* dlpp = has_pointer ? dlp.data_ptr<float>() : nullptr;

    if (x_norm.scalar_type() == torch::kFloat16) {
        if (dmixed.scalar_type() == torch::kFloat16) {
            if (D_HEAD == 64) launch_post_fused_dg_bwd<__half, __half, 64>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnorm_w, ddg_raw, ddg_up_w, ddg_up_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
            else launch_post_fused_dg_bwd<__half, __half, 32>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnorm_w, ddg_raw, ddg_up_w, ddg_up_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
        } else {
            if (D_HEAD == 64) launch_post_fused_dg_bwd<__half, float, 64>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnorm_w, ddg_raw, ddg_up_w, ddg_up_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
            else launch_post_fused_dg_bwd<__half, float, 32>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnorm_w, ddg_raw, ddg_up_w, ddg_up_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
        }
    } else {
        if (dmixed.scalar_type() == torch::kFloat16) {
            if (D_HEAD == 64) launch_post_fused_dg_bwd<float, __half, 64>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnorm_w, ddg_raw, ddg_up_w, ddg_up_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
            else launch_post_fused_dg_bwd<float, __half, 32>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnorm_w, ddg_raw, ddg_up_w, ddg_up_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
        } else {
            if (D_HEAD == 64) launch_post_fused_dg_bwd<float, float, 64>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnorm_w, ddg_raw, ddg_up_w, ddg_up_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
            else launch_post_fused_dg_bwd<float, float, 32>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnorm_w, ddg_raw, ddg_up_w, ddg_up_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (has_pointer) {
        pointer_logprefix_bwd_kernel<<<B_sz, 256, 0, stream>>>(
            keep.data_ptr<float>(), dlp.data_ptr<float>(), dkeep_logit.data_ptr<float>(), N
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dwin, ddel, ddnorm_w, ddg_raw, ddg_up_w, ddg_up_b, dx, dkeep_logit, dread, dbias};
}

std::vector<torch::Tensor> mk_pointer_weights_fwd(
    torch::Tensor x_norm, torch::Tensor route, torch::Tensor keep_logit,
    torch::Tensor read_term, torch::Tensor bias_table
) {
    TORCH_CHECK(x_norm.is_cuda() && x_norm.dim() == 3, "x_norm 3D CUDA");
    const auto dev = x_norm.device();
    check_cuda_fp(x_norm, dev, "x_norm");
    int B_sz = static_cast<int>(x_norm.size(0)), N = static_cast<int>(x_norm.size(1)), dim = static_cast<int>(x_norm.size(2));
    TORCH_CHECK(dim > 0 && N <= 1024, "dim > 0 and N <= 1024");
    TORCH_CHECK(route.is_cuda() && route.device() == dev && route.is_contiguous() && !route.is_neg() &&
                route.scalar_type() == torch::kInt64 && route.sizes() == torch::IntArrayRef({B_sz, N, 2}), "Invalid route");
    check_cuda_f32(keep_logit, dev, "keep_logit");
    check_cuda_f32(read_term, dev, "read_term");
    check_cuda_f32(bias_table, dev, "bias_table");
    TORCH_CHECK(keep_logit.sizes() == torch::IntArrayRef({B_sz, N}) &&
                read_term.sizes() == torch::IntArrayRef({B_sz, N}) &&
                bias_table.sizes() == torch::IntArrayRef({3, 2}), "Pointer weights fwd shape mismatch");
    const c10::cuda::CUDAGuard guard(dev);
    auto fopts = keep_logit.options();
    auto keep = torch::empty({B_sz, N}, fopts);
    auto log_pref = torch::empty({B_sz, N}, fopts);
    auto pw = torch::empty({B_sz, N, 2}, fopts);
    auto ppi = torch::empty({B_sz, N, 2}, fopts);
    auto per = torch::empty({B_sz, N, 2}, fopts);
    if (B_sz == 0 || N == 0) return {pw, keep, log_pref, ppi, per};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    pointer_logprefix_fwd_kernel<<<B_sz, 256, 0, stream>>>(
        keep_logit.data_ptr<float>(), keep.data_ptr<float>(), log_pref.data_ptr<float>(), N
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    dim3 grid(B_sz, (N + 7) / 8);
    if (x_norm.scalar_type() == torch::kFloat16) {
        pointer_weights_only_fwd_kernel<__half><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x_norm.data_ptr<at::Half>()), route.data_ptr<int64_t>(),
            read_term.data_ptr<float>(), bias_table.data_ptr<float>(), log_pref.data_ptr<float>(),
            pw.data_ptr<float>(), ppi.data_ptr<float>(), per.data_ptr<float>(), dim, N
        );
    } else {
        pointer_weights_only_fwd_kernel<float><<<grid, 256, 0, stream>>>(
            x_norm.data_ptr<float>(), route.data_ptr<int64_t>(),
            read_term.data_ptr<float>(), bias_table.data_ptr<float>(), log_pref.data_ptr<float>(),
            pw.data_ptr<float>(), ppi.data_ptr<float>(), per.data_ptr<float>(), dim, N
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {pw, keep, log_pref, ppi, per};
}

std::vector<torch::Tensor> mk_pointer_weights_bwd(
    torch::Tensor x_norm, torch::Tensor route, torch::Tensor keep, torch::Tensor log_pref,
    torch::Tensor ppi, torch::Tensor per, torch::Tensor dw_in
) {
    TORCH_CHECK(x_norm.is_cuda() && x_norm.dim() == 3, "x_norm 3D CUDA");
    const auto dev = x_norm.device();
    check_cuda_fp(x_norm, dev, "x_norm");
    int B_sz = static_cast<int>(x_norm.size(0)), N = static_cast<int>(x_norm.size(1)), dim = static_cast<int>(x_norm.size(2));
    TORCH_CHECK(dim > 0 && N <= 1024, "dim > 0 and N <= 1024");
    TORCH_CHECK(route.is_cuda() && route.device() == dev && route.is_contiguous() && !route.is_neg() &&
                route.scalar_type() == torch::kInt64 && route.sizes() == torch::IntArrayRef({B_sz, N, 2}), "Invalid route");
    for (const auto& t : {keep, log_pref}) {
        check_cuda_f32(t, dev, "ptr_w_bwd_1d");
        TORCH_CHECK(t.sizes() == torch::IntArrayRef({B_sz, N}), "keep/log_pref shape");
    }
    for (const auto& t : {ppi, per, dw_in}) {
        check_cuda_f32(t, dev, "ptr_w_bwd_2d");
        TORCH_CHECK(t.sizes() == torch::IntArrayRef({B_sz, N, 2}), "ppi/per/dw shape");
    }
    const c10::cuda::CUDAGuard guard(dev);
    auto fopts = dw_in.options();
    auto dx = torch::zeros(x_norm.sizes(), fopts);
    auto dread = torch::empty({B_sz, N}, fopts);
    auto dbias = torch::zeros({3, 2}, fopts);
    auto dkeep_logit = torch::empty({B_sz, N}, fopts);
    if (B_sz == 0 || N == 0) return {dx, dkeep_logit, dread, dbias};
    auto dlp = torch::zeros({B_sz, N}, fopts);
    dim3 grid(B_sz, (N + 31) / 32);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (x_norm.scalar_type() == torch::kFloat16) {
        pointer_weights_only_bwd_kernel<__half><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x_norm.data_ptr<at::Half>()), route.data_ptr<int64_t>(),
            log_pref.data_ptr<float>(), ppi.data_ptr<float>(), per.data_ptr<float>(), dw_in.data_ptr<float>(),
            dx.data_ptr<float>(), dread.data_ptr<float>(), dbias.data_ptr<float>(), dlp.data_ptr<float>(), dim, N
        );
    } else {
        pointer_weights_only_bwd_kernel<float><<<grid, 256, 0, stream>>>(
            x_norm.data_ptr<float>(), route.data_ptr<int64_t>(),
            log_pref.data_ptr<float>(), ppi.data_ptr<float>(), per.data_ptr<float>(), dw_in.data_ptr<float>(),
            dx.data_ptr<float>(), dread.data_ptr<float>(), dbias.data_ptr<float>(), dlp.data_ptr<float>(), dim, N
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    pointer_logprefix_bwd_kernel<<<B_sz, 256, 0, stream>>>(
        keep.data_ptr<float>(), dlp.data_ptr<float>(), dkeep_logit.data_ptr<float>(), N
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dkeep_logit, dread, dbias};
}
"""

CPP_DECLS = r"""
torch::Tensor mk_q30_unpack(torch::Tensor rail, torch::Tensor r, bool packed);
std::vector<torch::Tensor> mk_q30_df_shear(torch::Tensor src_rail, torch::Tensor r, torch::Tensor df, torch::Tensor flags, bool packed);
torch::Tensor mk_q30_dg_update(torch::Tensor qf, torch::Tensor dg, torch::Tensor dst_rail, torch::Tensor flags, int sign, bool packed);
std::vector<torch::Tensor> mk_rmsnorm_fwd(torch::Tensor x, torch::Tensor w, double eps, bool out_fp16, bool save_inv);
std::vector<torch::Tensor> mk_rmsnorm_bwd(torch::Tensor x, torch::Tensor dy, torch::Tensor w, torch::Tensor inv_rms);
torch::Tensor mk_clos3_fwd_expand(torch::Tensor x, torch::Tensor b1, torch::Tensor b2, torch::Tensor b3);
std::vector<torch::Tensor> mk_clos3_bwd_zerormw(torch::Tensor x, torch::Tensor dy, torch::Tensor b1, torch::Tensor b2, torch::Tensor b3, bool is_reduce, bool dx_fp16);
std::vector<torch::Tensor> mk_ffn_swiglu_fwd(torch::Tensor x, torch::Tensor gu_b1, torch::Tensor gu_b2, torch::Tensor gu_b3, torch::Tensor dn_b1, torch::Tensor dn_b2, torch::Tensor dn_b3, bool save_gu, bool out_fp32);
std::vector<torch::Tensor> mk_ffn_swiglu_bwd(torch::Tensor x, torch::Tensor gu_save, torch::Tensor dy, torch::Tensor gu_b1, torch::Tensor gu_b2, torch::Tensor gu_b3, torch::Tensor dn_b1, torch::Tensor dn_b2, torch::Tensor dn_b3);
std::vector<torch::Tensor> mk_mixer_pre_fwd(torch::Tensor qkv, torch::Tensor v0, torch::Tensor v0_logit, torch::Tensor cos_t, torch::Tensor sin_t, torch::Tensor q_wa, torch::Tensor q_wb, torch::Tensor q_wc, torch::Tensor q_m2, torch::Tensor q_m3, torch::Tensor k_wa, torch::Tensor k_wb, torch::Tensor k_wc, torch::Tensor k_m2, torch::Tensor k_m3, torch::Tensor v_w, int H, bool has_v0, bool delta_lag_keys);
std::vector<torch::Tensor> mk_mixer_pre_bwd(torch::Tensor qkv, torch::Tensor v0, torch::Tensor v0_logit, torch::Tensor cos_t, torch::Tensor sin_t, torch::Tensor q_wa, torch::Tensor q_wb, torch::Tensor q_wc, torch::Tensor q_m2, torch::Tensor q_m3, torch::Tensor k_wa, torch::Tensor k_wb, torch::Tensor k_wc, torch::Tensor k_m2, torch::Tensor k_m3, torch::Tensor v_w, torch::Tensor dq_win, torch::Tensor dk_win, torch::Tensor dv_win, torch::Tensor dq_del, torch::Tensor dk_del, torch::Tensor dv_del, int H, bool has_v0, bool delta_lag_keys);
std::vector<torch::Tensor> mk_delta_gates_act_fwd(torch::Tensor raw, double cap, double beta_max, bool delta_lag_keys);
torch::Tensor mk_delta_gates_act_bwd(torch::Tensor raw, torch::Tensor da, torch::Tensor db, double cap, double beta_max, bool delta_lag_keys);
std::vector<torch::Tensor> mk_window_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor null_k, int W, bool save_lse);
std::vector<torch::Tensor> mk_window_bwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor null_k, torch::Tensor out, torch::Tensor do_in, torch::Tensor rmax, torch::Tensor isum, int W);
std::vector<torch::Tensor> mk_delta_v3_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor a, torch::Tensor beta, bool save_for_bwd);
std::vector<torch::Tensor> mk_delta_v3_bwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor a, torch::Tensor beta, torch::Tensor U, torch::Tensor W, torch::Tensor L, torch::Tensor Sh, torch::Tensor E, torch::Tensor M, torch::Tensor P, torch::Tensor Z, torch::Tensor dy);
torch::Tensor mk_suffix_plan(torch::Tensor ids, int max_order);
std::vector<torch::Tensor> mk_mixer_post_pointer_fwd(torch::Tensor x_norm, torch::Tensor window, torch::Tensor delta, torch::Tensor dnorm_w, torch::Tensor dgate_val, torch::Tensor route, torch::Tensor keep_logit, torch::Tensor read_term, torch::Tensor bias_table, bool has_pointer, bool save_bwd);
std::vector<torch::Tensor> mk_mixer_post_pointer_bwd(torch::Tensor x_norm, torch::Tensor delta, torch::Tensor dnorm_w, torch::Tensor dgate_val, torch::Tensor dinv_rms, torch::Tensor route, torch::Tensor keep, torch::Tensor log_pref, torch::Tensor pw, torch::Tensor ppi, torch::Tensor per, torch::Tensor dmixed, bool has_pointer);
std::vector<torch::Tensor> mk_mixer_post_pointer_fused_dg_fwd(torch::Tensor x_norm, torch::Tensor window, torch::Tensor delta, torch::Tensor dnorm_w, torch::Tensor dg_raw, torch::Tensor dg_up_w, torch::Tensor dg_up_b, torch::Tensor route, torch::Tensor keep_logit, torch::Tensor read_term, torch::Tensor bias_table, bool has_pointer, bool save_bwd, bool out_fp16);
std::vector<torch::Tensor> mk_mixer_post_pointer_fused_dg_bwd(torch::Tensor x_norm, torch::Tensor delta, torch::Tensor dnorm_w, torch::Tensor dg_raw, torch::Tensor dg_up_w, torch::Tensor dg_up_b, torch::Tensor dinv_rms, torch::Tensor route, torch::Tensor keep, torch::Tensor log_pref, torch::Tensor pw, torch::Tensor ppi, torch::Tensor per, torch::Tensor dmixed, bool has_pointer);
std::vector<torch::Tensor> mk_pointer_weights_fwd(torch::Tensor x_norm, torch::Tensor route, torch::Tensor keep_logit, torch::Tensor read_term, torch::Tensor bias_table);
std::vector<torch::Tensor> mk_pointer_weights_bwd(torch::Tensor x_norm, torch::Tensor route, torch::Tensor keep, torch::Tensor log_pref, torch::Tensor ppi, torch::Tensor per, torch::Tensor dw_in);
"""

_MK_MODS: dict[tuple[int, int], object] = {}


def _get_mk_ext(device: torch.device | None = None):
    if getattr(torch.version, "hip", None) is not None or not torch.cuda.is_available():
        raise RuntimeError("Chord v6.5 Megakernel requires an NVIDIA CUDA GPU")
    dev = device if (device is not None and device.type == "cuda") else torch.device("cuda")
    cap = torch.cuda.get_device_capability(dev)
    if cap in _MK_MODS:
        return _MK_MODS[cap]
    maj, min_ = cap
    if (maj, min_) < (7, 0):
        raise RuntimeError(f"Chord v6.5 Megakernel requires sm_70+ (WMMA), got sm_{maj}{min_}")
    arch_flag = f"-gencode=arch=compute_{maj}{min_},code=sm_{maj}{min_}"
    mod = load_inline(
        name=f"chord_v65_megakernel_v3_sm{maj}{min_}",
        cpp_sources=CPP_DECLS,
        cuda_sources=CUDA_MEGAKERNEL_SRC,
        functions=[
            "mk_q30_unpack", "mk_q30_df_shear", "mk_q30_dg_update",
            "mk_rmsnorm_fwd", "mk_rmsnorm_bwd",
            "mk_clos3_fwd_expand", "mk_clos3_bwd_zerormw",
            "mk_ffn_swiglu_fwd", "mk_ffn_swiglu_bwd",
            "mk_mixer_pre_fwd", "mk_mixer_pre_bwd",
            "mk_delta_gates_act_fwd", "mk_delta_gates_act_bwd",
            "mk_window_fwd", "mk_window_bwd",
            "mk_delta_v3_fwd", "mk_delta_v3_bwd",
            "mk_suffix_plan",
            "mk_mixer_post_pointer_fwd", "mk_mixer_post_pointer_bwd",
            "mk_mixer_post_pointer_fused_dg_fwd", "mk_mixer_post_pointer_fused_dg_bwd",
            "mk_pointer_weights_fwd", "mk_pointer_weights_bwd",
        ],
        extra_cuda_cflags=["-O3", arch_flag, "--expt-relaxed-constexpr"],
        verbose=False,
    )
    _MK_MODS[cap] = mod
    return mod


def _clean_f32(t: torch.Tensor) -> torch.Tensor:
    return t.resolve_neg().resolve_conj().to(torch.float32).contiguous()


def _clean_f16(t: torch.Tensor) -> torch.Tensor:
    return t.resolve_neg().resolve_conj().to(torch.float16).contiguous()


def _clean_same(t: torch.Tensor) -> torch.Tensor:
    return t.resolve_neg().resolve_conj().contiguous()


def _no_hooks(mod: nn.Module) -> bool:
    return not (
        mod._forward_hooks
        or mod._forward_pre_hooks
        or mod._backward_hooks
        or mod._backward_pre_hooks
    )


def _is_plain_conv1d(mod: nn.Module) -> bool:
    return type(mod) is nn.Conv1d and "forward" not in mod.__dict__ and _no_hooks(mod) and mod.bias is None


def _get_f16_weight(mod: nn.Module, slot: str, w: torch.Tensor) -> torch.Tensor:
    if w.is_inference():
        with torch.inference_mode(False), torch.no_grad():
            return w.detach().clone().resolve_neg().resolve_conj().to(torch.float16).contiguous()
    if w.dtype == torch.float16 and w.is_contiguous() and not w.is_neg() and not w.is_conj():
        return w
    if not w.is_cuda:
        return _clean_f16(w)
    cache = mod.__dict__.get("_mk_f16_cache")
    if cache is None:
        cache = {}
        mod.__dict__["_mk_f16_cache"] = cache
    key = (w._version, w.data_ptr(), w.device, w.shape, w.stride(), w.is_neg(), w.is_conj())
    entry = cache.get(slot)
    if entry is not None and entry[0] == key:
        return entry[1]
    with torch.inference_mode(False), torch.no_grad():
        wh = w.detach().resolve_neg().resolve_conj().to(torch.float16).contiguous()
    cache[slot] = (key, wh)
    return wh


# =============================================================================
# Python Autograd Functions Wrapping All 6 Fused CUDA Subsystems
# =============================================================================

class _MkRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps: float, out_fp16: bool):
        ext = _get_mk_ext(x.device)
        x_c = _clean_same(x)
        w_f = _clean_f32(w)
        y, inv = ext.mk_rmsnorm_fwd(x_c, w_f, float(eps), bool(out_fp16), True)
        ctx.save_for_backward(x_c, w_f, inv)
        ctx.x_dtype = x.dtype
        ctx.w_dtype = w.dtype
        return y

    @staticmethod
    def backward(ctx, dy):
        x_c, w_f, inv = ctx.saved_tensors
        ext = _get_mk_ext(x_c.device)
        dx, dw = ext.mk_rmsnorm_bwd(x_c, _clean_same(dy), w_f, inv)
        return dx.to(ctx.x_dtype), dw.to(ctx.w_dtype), None, None


def mk_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5, force_out_fp16: bool = False) -> torch.Tensor:
    out_fp16 = bool(force_out_fp16) or (x.dtype == torch.float16)
    if (not x.is_cuda) or x.dtype not in (torch.float16, torch.float32) or x.size(-1) > 1024:
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w).to(torch.float16 if out_fp16 else x.dtype)
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad):
        return _MkRMSNormFn.apply(x, w, float(eps), out_fp16)
    ext = _get_mk_ext(x.device)
    y, _ = ext.mk_rmsnorm_fwd(_clean_same(x), _clean_f32(w), float(eps), out_fp16, False)
    return y


class _MkClos3ExpandFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, b1, b2, b3, b1h, b2h, b3h):
        ext = _get_mk_ext(x.device)
        orig_shape = x.shape[:-1]
        in_f = x.size(-1)
        m = b1.size(0)
        x2 = _clean_f16(x).reshape(-1, in_f)
        y2 = ext.mk_clos3_fwd_expand(x2, b1h, b2h, b3h)
        ctx.save_for_backward(x2, b1h, b2h, b3h)
        ctx.orig_shape = orig_shape
        ctx.dtypes = (x.dtype, b1.dtype, b2.dtype, b3.dtype)
        return y2.reshape(*orig_shape, m * in_f)

    @staticmethod
    def backward(ctx, dy):
        x2, b1h, b2h, b3h = ctx.saved_tensors
        ext = _get_mk_ext(x2.device)
        m, in_f = b1h.size(0), x2.size(1)
        dy2 = _clean_f16(dy).reshape(-1, m * in_f)
        xt, b1t, b2t, b3t = ctx.dtypes
        dx_fp16 = (xt == torch.float16) and (m == 1)
        dx, db1, db2, db3 = ext.mk_clos3_bwd_zerormw(x2, dy2, b1h, b2h, b3h, False, dx_fp16)
        dx_out = dx.reshape(*ctx.orig_shape, in_f)
        if dx_out.dtype != xt:
            dx_out = dx_out.to(xt)
        return dx_out, db1.to(b1t), db2.to(b2t), db3.to(b3t), None, None, None


def mk_clos3_expand(mod: v62.ClosMonarchLinear, x: torch.Tensor) -> torch.Tensor:
    amp_on = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
    use_wmma = (
        x.is_cuda
        and (amp_on or x.dtype == torch.float16)
        and mod.b3 is not None
        and mod.in_features <= mod.out_features
        and mod.a <= 16
        and mod.b <= 16
    )
    if not use_wmma:
        return v62.ClosMonarchLinear.forward(mod, x)
    b1h = _get_f16_weight(mod, "b1", mod.b1)
    b2h = _get_f16_weight(mod, "b2", mod.b2)
    b3h = _get_f16_weight(mod, "b3", mod.b3)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, mod.b1, mod.b2, mod.b3)):
        return _MkClos3ExpandFn.apply(x, mod.b1, mod.b2, mod.b3, b1h, b2h, b3h)
    ext = _get_mk_ext(x.device)
    orig_shape = x.shape[:-1]
    x2 = _clean_f16(x).reshape(-1, mod.in_features)
    y2 = ext.mk_clos3_fwd_expand(x2, b1h, b2h, b3h)
    return y2.reshape(*orig_shape, mod.out_features)


class _MkFfnSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu_b1, gu_b2, gu_b3, dn_b1, dn_b2, dn_b3, gb1, gb2, gb3, db1, db2, db3, out_fp32: bool):
        ext = _get_mk_ext(x.device)
        orig_shape = x.shape[:-1]
        in_f = x.size(-1)
        x2 = _clean_f16(x).reshape(-1, in_f)
        y2, gu_s = ext.mk_ffn_swiglu_fwd(x2, gb1, gb2, gb3, db1, db2, db3, True, bool(out_fp32))
        ctx.save_for_backward(x2, gu_s, gb1, gb2, gb3, db1, db2, db3)
        ctx.orig_shape = orig_shape
        ctx.dtypes = (x.dtype, gu_b1.dtype, gu_b2.dtype, gu_b3.dtype, dn_b1.dtype, dn_b2.dtype, dn_b3.dtype)
        return y2.reshape(*orig_shape, in_f)

    @staticmethod
    def backward(ctx, dy):
        x2, gu_s, gb1, gb2, gb3, db1, db2, db3 = ctx.saved_tensors
        ext = _get_mk_ext(x2.device)
        in_f = x2.size(1)
        dy2 = _clean_f16(dy).reshape(-1, in_f)
        dx, dgb1, dgb2, dgb3, ddb1, ddb2, ddb3 = ext.mk_ffn_swiglu_bwd(
            x2, gu_s, dy2, gb1, gb2, gb3, db1, db2, db3
        )
        t0, t1, t2, t3, t4, t5, t6 = ctx.dtypes
        return (
            dx.reshape(*ctx.orig_shape, in_f).to(t0),
            dgb1.to(t1), dgb2.to(t2), dgb3.to(t3),
            ddb1.to(t4), ddb2.to(t5), ddb3.to(t6),
            None, None, None, None, None, None, None,
        )


def mk_ffn_swiglu(ffn: v62.StructuredSwiGLUV62, x: torch.Tensor) -> torch.Tensor:
    amp_on = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
    gu, dn = ffn.gate_up, ffn.down
    can_fuse = (
        x.is_cuda
        and (amp_on or x.dtype == torch.float16)
        and isinstance(gu, v62.ClosMonarchLinear)
        and isinstance(dn, v62.ClosMonarchLinear)
        and _no_hooks(gu) and _no_hooks(dn)
        and gu.b3 is not None and dn.b3 is not None
        and gu.a == dn.a and gu.b == dn.b and gu.a <= 16 and gu.b <= 16
        and gu.m == 2 * dn.m
    )
    if not can_fuse:
        gate, up = gu(x).chunk(2, dim=-1)
        return dn(F.silu(gate) * up)
    out_fp32 = bool(amp_on and (dn.in_features > dn.out_features))
    gb1 = _get_f16_weight(gu, "b1", gu.b1)
    gb2 = _get_f16_weight(gu, "b2", gu.b2)
    gb3 = _get_f16_weight(gu, "b3", gu.b3)
    db1 = _get_f16_weight(dn, "b1", dn.b1)
    db2 = _get_f16_weight(dn, "b2", dn.b2)
    db3 = _get_f16_weight(dn, "b3", dn.b3)
    params = (x, gu.b1, gu.b2, gu.b3, dn.b1, dn.b2, dn.b3)
    if torch.is_grad_enabled() and any(t.requires_grad for t in params):
        return _MkFfnSwiGLUFn.apply(*params, gb1, gb2, gb3, db1, db2, db3, out_fp32)
    ext = _get_mk_ext(x.device)
    orig_shape = x.shape[:-1]
    in_f = x.size(-1)
    x2 = _clean_f16(x).reshape(-1, in_f)
    y2, _ = ext.mk_ffn_swiglu_fwd(x2, gb1, gb2, gb3, db1, db2, db3, False, out_fp32)
    return y2.reshape(*orig_shape, in_f)


class _MkMixerPreFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, qkv, v0, v0_logit, cos_f, sin_f,
        q_wa, q_wb, q_wc, q_m2, q_m3,
        k_wa, k_wb, k_wc, k_m2, k_m3,
        v_w, heads: int, delta_lag_keys: bool,
    ):
        ext = _get_mk_ext(qkv.device)
        has_v0 = (v0 is not None) and (v0_logit is not None)
        qkv_c = _clean_same(qkv)
        dummy_t = torch.empty((0,), device=qkv.device, dtype=qkv_c.dtype)
        dummy_f = torch.empty((0,), device=qkv.device, dtype=torch.float32)
        v0_c = _clean_same(v0.to(qkv_c.dtype)) if has_v0 else dummy_t
        v0l_f = _clean_f32(v0_logit) if has_v0 else dummy_f
        qwa, qwb, qwc = _clean_f32(q_wa).squeeze(1), _clean_f32(q_wb).squeeze(1), _clean_f32(q_wc).squeeze(1)
        qm2, qm3 = _clean_f32(q_m2), _clean_f32(q_m3)
        kwa, kwb, kwc = _clean_f32(k_wa).squeeze(1), _clean_f32(k_wb).squeeze(1), _clean_f32(k_wc).squeeze(1)
        km2, km3 = _clean_f32(k_m2), _clean_f32(k_m3)
        vw = _clean_f32(v_w).squeeze(1)
        outs = ext.mk_mixer_pre_fwd(
            qkv_c, v0_c, v0l_f, cos_f, sin_f,
            qwa, qwb, qwc, qm2, qm3, kwa, kwb, kwc, km2, km3, vw,
            int(heads), has_v0, bool(delta_lag_keys),
        )
        ctx.save_for_backward(
            qkv_c, v0_c, v0l_f, cos_f, sin_f,
            qwa, qwb, qwc, qm2, qm3, kwa, kwb, kwc, km2, km3, vw,
        )
        ctx.meta = (int(heads), has_v0, bool(delta_lag_keys), qkv.dtype, v0.dtype if has_v0 else None)
        return tuple(outs)

    @staticmethod
    def backward(ctx, dq_w, dk_w, dv_w, dq_d, dk_d, dv_d):
        (
            qkv_c, v0_c, v0l_f, cos_f, sin_f,
            qwa, qwb, qwc, qm2, qm3, kwa, kwb, kwc, km2, km3, vw,
        ) = ctx.saved_tensors
        heads, has_v0, delta_lag_keys, qkv_dt, v0_dt = ctx.meta
        ext = _get_mk_ext(qkv_c.device)
        z = lambda g, ref: torch.zeros_like(ref, dtype=torch.float32) if g is None else _clean_f32(g)
        b_sz, n_len = qkv_c.size(0), qkv_c.size(1)
        d_head = (qkv_c.size(2) // 3) // heads
        ref4 = torch.empty((b_sz, heads, n_len, d_head), device=qkv_c.device, dtype=torch.float32)
        res = ext.mk_mixer_pre_bwd(
            qkv_c, v0_c, v0l_f, cos_f, sin_f,
            qwa, qwb, qwc, qm2, qm3, kwa, kwb, kwc, km2, km3, vw,
            z(dq_w, ref4), z(dk_w, ref4), z(dv_w, ref4),
            z(dq_d, ref4), z(dk_d, ref4), z(dv_d, ref4),
            heads, has_v0, delta_lag_keys,
        )
        (
            dqkv, dv0, dv0l, dqwa, dqwb, dqwc, dqm2, dqm3,
            dkwa, dkwb, dkwc, dkm2, dkm3, dvw,
        ) = res
        return (
            dqkv.to(qkv_dt),
            dv0.to(v0_dt) if has_v0 else None,
            dv0l if has_v0 else None,
            None, None,
            dqwa.unsqueeze(1), dqwb.unsqueeze(1), dqwc.unsqueeze(1), dqm2, dqm3,
            dkwa.unsqueeze(1), dkwb.unsqueeze(1), dkwc.unsqueeze(1), dkm2, dkm3,
            dvw.unsqueeze(1),
            None, None,
        )


class _MkDeltaGatesActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, cap: float, beta_max: float, delta_lag_keys: bool):
        ext = _get_mk_ext(raw.device)
        raw_f = _clean_f32(raw)
        a, beta = ext.mk_delta_gates_act_fwd(raw_f, float(cap), float(beta_max), bool(delta_lag_keys))
        ctx.save_for_backward(raw_f)
        ctx.meta = (float(cap), float(beta_max), bool(delta_lag_keys))
        return a, beta

    @staticmethod
    def backward(ctx, da, db):
        (raw_f,) = ctx.saved_tensors
        cap, beta_max, lag = ctx.meta
        ext = _get_mk_ext(raw_f.device)
        b_sz, n_len, h2 = raw_f.shape
        h = h2 // 2
        daf = torch.zeros((b_sz, h, n_len), device=raw_f.device, dtype=torch.float32) if da is None else _clean_f32(da)
        dbf = torch.zeros((b_sz, h, n_len), device=raw_f.device, dtype=torch.float32) if db is None else _clean_f32(db)
        draw = ext.mk_delta_gates_act_bwd(raw_f, daf, dbf, cap, beta_max, lag)
        return draw, None, None, None


class _MkWindowAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, null_k, window: int):
        ext = _get_mk_ext(q.device)
        qf, kf, vf, nkf = _clean_f32(q), _clean_f32(k), _clean_f32(v), _clean_f32(null_k)
        out, rmax, isum = ext.mk_window_fwd(qf, kf, vf, nkf, int(window), True)
        ctx.save_for_backward(qf, kf, vf, nkf, out, rmax, isum)
        ctx.window = int(window)
        return out

    @staticmethod
    def backward(ctx, do):
        qf, kf, vf, nkf, out, rmax, isum = ctx.saved_tensors
        ext = _get_mk_ext(qf.device)
        dq, dk, dv, dnull = ext.mk_window_bwd(qf, kf, vf, nkf, out, _clean_f32(do), rmax, isum, ctx.window)
        return dq, dk, dv, dnull, None


def mk_window_attn(q, k, v, null_k, window: int):
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, null_k)):
        return _MkWindowAttnFn.apply(q, k, v, null_k, int(window))
    ext = _get_mk_ext(q.device)
    out, _, _ = ext.mk_window_fwd(_clean_f32(q), _clean_f32(k), _clean_f32(v), _clean_f32(null_k), int(window), False)
    return out


class _MkDeltaV3Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, a, beta):
        ext = _get_mk_ext(q.device)
        bsz, h, n, d = q.shape
        bh = bsz * h
        qf, kf, vf = _clean_f32(q).reshape(bh, n, d), _clean_f32(k).reshape(bh, n, d), _clean_f32(v).reshape(bh, n, d)
        af, bf = _clean_f32(a).reshape(bh, n), _clean_f32(beta).reshape(bh, n)
        Y, U, W, L, Sh, E, M, P, Z = ext.mk_delta_v3_fwd(qf, kf, vf, af, bf, True)
        ctx.save_for_backward(qf, kf, vf, af, bf, U, W, L, Sh, E, M, P, Z)
        ctx.shape = (bsz, h, n, d)
        return Y.view(bsz, h, n, d)

    @staticmethod
    def backward(ctx, dy):
        qf, kf, vf, af, bf, U, W, L, Sh, E, M, P, Z = ctx.saved_tensors
        bsz, h, n, d = ctx.shape
        bh = bsz * h
        ext = _get_mk_ext(qf.device)
        dq, dk, dv, da, db = ext.mk_delta_v3_bwd(
            qf, kf, vf, af, bf, U, W, L, Sh, E, M, P, Z, _clean_f32(dy).reshape(bh, n, d)
        )
        return (
            dq.view(bsz, h, n, d),
            dk.view(bsz, h, n, d),
            dv.view(bsz, h, n, d),
            da.view(bsz, h, n),
            db.view(bsz, h, n),
        )


def mk_delta_v3(q, k, v, a, beta, chunk_size: int = 32):
    if int(chunk_size) != 32 or q.size(-1) != 64 or not q.is_cuda:
        return df65.cuda_chunkwise_gated_delta(q, k, v, a, beta, chunk_size=chunk_size, return_state=False)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, a, beta)):
        return _MkDeltaV3Fn.apply(q, k, v, a, beta)
    ext = _get_mk_ext(q.device)
    bsz, h, n, d = q.shape
    bh = bsz * h
    (Y,) = ext.mk_delta_v3_fwd(
        _clean_f32(q).reshape(bh, n, d),
        _clean_f32(k).reshape(bh, n, d),
        _clean_f32(v).reshape(bh, n, d),
        _clean_f32(a).reshape(bh, n),
        _clean_f32(beta).reshape(bh, n),
        False,
    )
    return Y.view(bsz, h, n, d)


class _MkMixerPostPointerFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x_norm, window, delta, dnorm_w, dgate_val,
        route, keep_logit, read_term, bias_table, has_pointer: bool,
    ):
        ext = _get_mk_ext(x_norm.device)
        xc = _clean_same(x_norm)
        wf, df, dnw, dgv = _clean_f32(window), _clean_f32(delta), _clean_f32(dnorm_w), _clean_f32(dgate_val)
        dummy_i = torch.empty((0,), device=x_norm.device, dtype=torch.int64)
        dummy_f = torch.empty((0,), device=x_norm.device, dtype=torch.float32)
        rt = route.contiguous() if has_pointer else dummy_i
        kl = _clean_f32(keep_logit) if has_pointer else dummy_f
        rd = _clean_f32(read_term) if has_pointer else dummy_f
        bt = _clean_f32(bias_table) if has_pointer else dummy_f
        mixed, keep, lp, dinv, pw, ppi, per = ext.mk_mixer_post_pointer_fwd(
            xc, wf, df, dnw, dgv, rt, kl, rd, bt, bool(has_pointer), True
        )
        ctx.save_for_backward(xc, df, dnw, dgv, dinv, rt, keep, lp, pw, ppi, per)
        ctx.meta = (bool(has_pointer), x_norm.dtype)
        return mixed

    @staticmethod
    def backward(ctx, dmixed):
        xc, df, dnw, dgv, dinv, rt, keep, lp, pw, ppi, per = ctx.saved_tensors
        has_pointer, x_dt = ctx.meta
        ext = _get_mk_ext(xc.device)
        dwin, ddel, ddnw, ddgv, dx, dkl, drd, dbt = ext.mk_mixer_post_pointer_bwd(
            xc, df, dnw, dgv, dinv, rt, keep, lp, pw, ppi, per, _clean_f32(dmixed), has_pointer
        )
        return (
            dx.to(x_dt) if has_pointer else None,
            dwin, ddel, ddnw, ddgv,
            None,
            dkl if has_pointer else None,
            drd if has_pointer else None,
            dbt if has_pointer else None,
            None,
        )


class _MkMixerPostPointerFusedDgFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b,
        route, keep_logit, read_term, bias_table, has_pointer: bool, out_fp16: bool,
    ):
        ext = _get_mk_ext(x_norm.device)
        xc = _clean_same(x_norm)
        wf, df, dnw = _clean_f32(window), _clean_f32(delta), _clean_f32(dnorm_w)
        dgr, dgw, dgb = _clean_f32(dg_raw), _clean_f32(dg_up_w), _clean_f32(dg_up_b)
        dummy_i = torch.empty((0,), device=x_norm.device, dtype=torch.int64)
        dummy_f = torch.empty((0,), device=x_norm.device, dtype=torch.float32)
        rt = route.contiguous() if has_pointer else dummy_i
        kl = _clean_f32(keep_logit) if has_pointer else dummy_f
        rd = _clean_f32(read_term) if has_pointer else dummy_f
        bt = _clean_f32(bias_table) if has_pointer else dummy_f
        mixed, keep, lp, dinv, pw, ppi, per = ext.mk_mixer_post_pointer_fused_dg_fwd(
            xc, wf, df, dnw, dgr, dgw, dgb, rt, kl, rd, bt, bool(has_pointer), True, bool(out_fp16)
        )
        ctx.save_for_backward(xc, df, dnw, dgr, dgw, dgb, dinv, rt, keep, lp, pw, ppi, per)
        ctx.meta = (bool(has_pointer), x_norm.dtype, dnorm_w.dtype, dg_up_w.dtype, dg_up_b.dtype)
        return mixed

    @staticmethod
    def backward(ctx, dmixed):
        xc, df, dnw, dgr, dgw, dgb, dinv, rt, keep, lp, pw, ppi, per = ctx.saved_tensors
        has_pointer, x_dt, dnw_dt, dgw_dt, dgb_dt = ctx.meta
        ext = _get_mk_ext(xc.device)
        dwin, ddel, ddnw, ddgr, ddgw, ddgb, dx, dkl, drd, dbt = ext.mk_mixer_post_pointer_fused_dg_bwd(
            xc, df, dnw, dgr, dgw, dgb, dinv, rt, keep, lp, pw, ppi, per, _clean_same(dmixed), has_pointer
        )
        return (
            dx.to(x_dt) if has_pointer else None,
            dwin, ddel, ddnw.to(dnw_dt), ddgr, ddgw.to(dgw_dt), ddgb.to(dgb_dt),
            None,
            dkl if has_pointer else None,
            drd if has_pointer else None,
            dbt if has_pointer else None,
            None, None,
        )


class _MkPointerWeightsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_norm, route, keep_logit, read_term, bias_table):
        ext = _get_mk_ext(x_norm.device)
        xc = _clean_same(x_norm)
        rt = route.contiguous()
        kl, rd, bt = _clean_f32(keep_logit), _clean_f32(read_term), _clean_f32(bias_table)
        pw, keep, lp, ppi, per = ext.mk_pointer_weights_fwd(xc, rt, kl, rd, bt)
        ctx.save_for_backward(xc, rt, keep, lp, ppi, per)
        ctx.x_dtype = x_norm.dtype
        return pw

    @staticmethod
    def backward(ctx, dw):
        xc, rt, keep, lp, ppi, per = ctx.saved_tensors
        ext = _get_mk_ext(xc.device)
        dx, dkl, drd, dbt = ext.mk_pointer_weights_bwd(xc, rt, keep, lp, ppi, per, _clean_f32(dw))
        return dx.to(ctx.x_dtype), None, dkl, drd, dbt


# =============================================================================
# Zero-Sync-Per-Layer Checked Q30 Reversible Autograd + Patched Modules
# =============================================================================

def _mk_q30_advance_fallback(pair, blocks, start_idx, alpha, route, v0):
    """Exact slow lossless fallback (only triggered if rare Q30 overflow/non-multiple-of-64 occurs)."""
    for offset, block in enumerate(blocks):
        idx = start_idx + offset
        src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
        sq = v65.unpack_rail(pair, src_k)
        src_f = v62.dequantize(sq)
        df = block.f(src_f, route, alpha, v0=v0)
        qf = v65.quantize_checked(df)
        t_f = v62.dequantize(sq + qf)
        dg = block.g(t_f, alpha)
        qg = v65.quantize_checked(dg)
        pair = v65.update_packed_rail(pair, dst_k, qf + qg, sign=1)
    return pair


def _mk_snapshot_block_dispatch(blocks):
    snap = [
        tc65._snapshot_block_dispatch(blocks),
        (
            "matmul_prec",
            bool(torch.backends.cuda.matmul.allow_tf32),
            bool(torch.backends.cudnn.allow_tf32),
            torch.get_float32_matmul_precision(),
        ),
    ]
    for block in blocks:
        snap.append((
            "block_fg",
            id(block),
            tc65._callable_identity(block.f),
            tc65._callable_identity(block.g),
        ))
        snap.append((
            "params_bufs",
            id(block),
            tuple((n, id(p), bool(p.requires_grad)) for n, p in block.named_parameters(remove_duplicate=False)),
            tuple((n, id(b)) for n, b in block.named_buffers(remove_duplicate=False)),
        ))
        for mod in block.modules():
            snap.append((
                id(mod), "mod_state",
                tc65._callable_identity(mod.forward),
                tc65._callable_identity(mod.__dict__.get("forward")),
                tuple(mod._forward_hooks.keys()),
                tuple(mod._forward_pre_hooks.keys()),
                tuple(mod._backward_hooks.keys()),
                tuple(mod._backward_pre_hooks.keys()),
            ))
            if isinstance(mod, v62.StructuredSwiGLUV62):
                snap.append((
                    id(mod), "ffn",
                    id(mod.gate_up), id(mod.down),
                ))
            elif isinstance(mod, md.RMSNorm):
                snap.append((id(mod), "rmsnorm", float(mod.eps)))
            elif isinstance(mod, v63.PerHeadRMSNorm):
                snap.append((id(mod), "ph_rmsnorm", float(mod.eps)))
            elif isinstance(mod, nn.Linear):
                snap.append((id(mod), "linear", int(mod.in_features), int(mod.out_features), mod.bias is not None))
            elif isinstance(mod, v65.SuffixCopyPointerV65):
                snap.append((
                    id(mod), "ptr_methods",
                    tc65._callable_identity(mod.weights),
                    tc65._callable_identity(mod.weights_with_probs),
                ))
            elif isinstance(mod, v65.MixerV65):
                snap.append((
                    id(mod), "mixer_extra",
                    int(mod.heads), int(mod.d),
                    mod.pointer is not None,
                    mod.v0_logit is not None,
                    mod.key_conv is not None,
                    type(mod.delta_q_conv).__name__ if mod.delta_q_conv is not None else None,
                    type(mod.delta_k_conv).__name__ if mod.delta_k_conv is not None else None,
                    type(mod.delta_v_conv).__name__ if mod.delta_v_conv is not None else None,
                    getattr(mod.delta_q_conv, "k", None),
                    getattr(mod.delta_k_conv, "k", None),
                    getattr(mod.delta_v_conv, "k", None),
                ))
    return tuple(snap)


def _mk_q30_backward_fallback(pair_init, du_init, dv_init, route, v0_saved, ctx):
    """Exact slow lossless backward fallback if rare packed overflow occurs during backward."""
    pair = pair_init
    du = du_init
    dv = dv_init
    dv0 = torch.zeros_like(v0_saved, dtype=torch.float32) if ctx.has_v0 else None
    grads = {}
    with torch.no_grad():
        for offset in range(len(ctx.blocks) - 1, -1, -1):
            block = ctx.blocks[offset]
            idx = ctx.start_idx + offset
            src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
            sq = v65.unpack_rail(pair, src_k)
            d_dst = du if dst_k == "u" else dv
            b_params = [p for p in block.parameters() if p.requires_grad]
            with torch.enable_grad(), torch.autocast(
                device_type=ctx.device_type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled
            ):
                src_in = v62.dequantize(sq).detach().requires_grad_()
                v0_in = v0_saved.detach().requires_grad_() if ctx.has_v0 else None
                df = block.f(src_in, route, ctx.alpha, v0=v0_in)
                qf = v65.quantize_checked(df.detach())
                t_in = v62._STE.apply(sq + qf, src_in, df)
                dg = block.g(t_in, ctx.alpha)
                qg = v65.quantize_checked(dg.detach())
                total_inc = df.float() + dg.float()
            pair = v65.update_packed_rail(pair, dst_k, qf + qg, sign=-1)
            inputs = (src_in, v0_in, *b_params) if ctx.has_v0 else (src_in, *b_params)
            got = torch.autograd.grad(total_inc, inputs, d_dst, allow_unused=True)
            if got[0] is not None:
                if src_k == "u":
                    du = du + got[0].float()
                else:
                    dv = dv + got[0].float()
            if ctx.has_v0:
                if got[1] is not None:
                    dv0 = dv0 + got[1].float()
                p_grads = got[2:]
            else:
                p_grads = got[1:]
            for p, g in zip(b_params, p_grads):
                if g is not None:
                    grads[p] = g if p not in grads else grads[p] + g
    return pair, du, dv, dv0, grads


class _MegakernelLatticeReversibleV65(torch.autograd.Function):
    """Bit-exact reversible Sequential Single Shear with 1 host-sync per stack (not 24!)."""

    @staticmethod
    def forward(
        ctx, u, v, uq, vq, route, v0, blocks, start_idx, alpha, use_packed, stats_out, fallback_accum, *params
    ):
        ctx.blocks = blocks
        ctx.start_idx = int(start_idx)
        ctx.alpha = float(alpha)
        dev = uq.device
        dev_type = dev.type
        ctx.device_type = dev_type
        ctx.amp_enabled = torch.is_autocast_enabled(dev_type)
        ctx.amp_dtype = torch.get_autocast_dtype(dev_type)
        ctx.has_route = route is not None
        ctx.has_v0 = v0 is not None
        ctx.use_packed = bool(use_packed)
        ctx.stats_out = stats_out
        ctx.fallback_accum = fallback_accum
        ctx.num_grad_params = len(params)
        ctx.dispatch_snapshot = _mk_snapshot_block_dispatch(blocks)

        ext = _get_mk_ext(dev)
        if use_packed:
            pair_init = v65.checked_pack_initial_rails(uq, vq)
        else:
            pair_init = v65.PackedRailPair(False, uq.clone(), vq.clone(), None, fallbacks=0)

        pair = pair_init
        flags = torch.zeros(2, device=dev, dtype=torch.int32)
        dummy_r = torch.empty((0,), device=dev, dtype=torch.uint8)
        with torch.no_grad():
            for offset, block in enumerate(blocks):
                idx = ctx.start_idx + offset
                src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
                src_raw = (pair.u if src_k == "u" else pair.v).contiguous()
                dst_raw = (pair.u if dst_k == "u" else pair.v).contiguous()
                r_raw = pair.r.contiguous() if pair.packed else dummy_r
                src_f = ext.mk_q30_unpack(src_raw, r_raw, pair.packed)
                df = block.f(src_f, route, ctx.alpha, v0=v0)
                qf, t_f = ext.mk_q30_df_shear(src_raw, r_raw, _clean_same(df), flags, pair.packed)
                dg = block.g(t_f, ctx.alpha)
                out_q = ext.mk_q30_dg_update(qf, _clean_same(dg), dst_raw, flags, 1, pair.packed)
                if dst_k == "u":
                    pair = v65.PackedRailPair(pair.packed, out_q, pair.v, pair.r, pair.fallbacks)
                else:
                    pair = v65.PackedRailPair(pair.packed, pair.u, out_q, pair.r, pair.fallbacks)

            f0, f1 = flags.tolist()
            # Always check f1 (packed fallback) BEFORE f0 so contaminated speculative
            # outputs never suppress a valid lossless fallback; checked replay decides true f0!
            if f1 != 0:
                pair = _mk_q30_advance_fallback(pair_init, blocks, ctx.start_idx, ctx.alpha, route, v0)
            elif f0 != 0:
                raise FloatingPointError(
                    "Nonfinite or out-of-range activation encountered before Q30 lattice quantization"
                )

        uq_end = v65.unpack_rail(pair, "u")
        vq_end = v65.unpack_rail(pair, "v")
        ctx.packed_end = pair.packed
        ctx.fallbacks = pair.fallbacks
        r_end = pair.r.contiguous() if pair.packed else dummy_r
        u_end = ext.mk_q30_unpack(pair.u.contiguous(), r_end, pair.packed)
        v_end = ext.mk_q30_unpack(pair.v.contiguous(), r_end, pair.packed)

        if stats_out is not None:
            stats_out["packed_end"] = bool(pair.packed)
            stats_out["forward_fallbacks"] = int(pair.fallbacks)
            stats_out["saved_rail_bytes"] = int(v65.rail_storage_bytes(pair))
            stats_out["wide_rail_bytes"] = int(2 * uq_end.numel() * uq_end.element_size())
            stats_out["amp_enabled"] = bool(ctx.amp_enabled)
            stats_out["configured_autocast_dtype"] = str(ctx.amp_dtype)
            stats_out["effective_dtype"] = str(ctx.amp_dtype) if ctx.amp_enabled else "torch.float32"
            stats_out["backward_fallbacks"] = None
        if fallback_accum is not None:
            fallback_accum[0] += int(pair.fallbacks)

        saved = [pair.u, pair.v]
        if pair.packed:
            saved.append(pair.r)
        if route is not None:
            saved.append(route)
        if v0 is not None:
            saved.append(v0)
        replay_tensors = [p for b in blocks for p in b.parameters()] + [
            buf for b in blocks for buf in b.buffers()
        ]
        ctx.num_prefix_saved = len(saved)
        ctx.save_for_backward(*saved, *params, *replay_tensors)
        ctx.mark_non_differentiable(uq_end, vq_end)
        ctx.set_materialize_grads(False)
        return u_end, v_end, uq_end, vq_end

    @staticmethod
    def backward(ctx, du, dv, _duq, _dvq):
        if _mk_snapshot_block_dispatch(ctx.blocks) != ctx.dispatch_snapshot:
            raise RuntimeError(
                "Reversible replay aborted: megakernel dispatch state mutated between forward() and backward()"
            )
        all_saved = ctx.saved_tensors
        prefix = list(all_saved[:ctx.num_prefix_saved])
        params = all_saved[ctx.num_prefix_saved:ctx.num_prefix_saved + ctx.num_grad_params]

        u_raw = prefix.pop(0)
        v_raw = prefix.pop(0)
        r_raw = prefix.pop(0) if ctx.packed_end else None
        pair = v65.PackedRailPair(ctx.packed_end, u_raw, v_raw, r_raw, ctx.fallbacks)
        route = prefix.pop(0) if ctx.has_route else None
        v0_saved = prefix.pop(0) if ctx.has_v0 else None
        dev = u_raw.device
        ext = _get_mk_ext(dev)
        dummy_r = torch.empty((0,), device=dev, dtype=torch.uint8)
        du_init = torch.zeros(u_raw.shape, device=dev, dtype=torch.float32) if du is None else du.float()
        dv_init = torch.zeros(v_raw.shape, device=dev, dtype=torch.float32) if dv is None else dv.float()
        pair_init = pair
        du = du_init
        dv = dv_init
        dv0 = torch.zeros_like(v0_saved, dtype=torch.float32) if ctx.has_v0 else None
        grads = {}
        flags = torch.zeros(2, device=dev, dtype=torch.int32)

        with torch.no_grad():
            for offset in range(len(ctx.blocks) - 1, -1, -1):
                block = ctx.blocks[offset]
                idx = ctx.start_idx + offset
                src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
                d_dst = du if dst_k == "u" else dv
                b_params = [p for p in block.parameters() if p.requires_grad]

                src_raw = (pair.u if src_k == "u" else pair.v).contiguous()
                dst_raw = (pair.u if dst_k == "u" else pair.v).contiguous()
                r_c = pair.r.contiguous() if pair.packed else dummy_r

                with torch.enable_grad(), torch.autocast(
                    device_type=ctx.device_type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled
                ):
                    src_in = ext.mk_q30_unpack(src_raw, r_c, pair.packed).detach().requires_grad_()
                    if ctx.has_v0:
                        v0_in = v0_saved.detach().requires_grad_()
                        df = block.f(src_in, route, ctx.alpha, v0=v0_in)
                    else:
                        v0_in = None
                        df = block.f(src_in, route, ctx.alpha, v0=None)
                    qf, t_f = ext.mk_q30_df_shear(src_raw, r_c, _clean_same(df.detach()), flags, pair.packed)
                    t_in = tc65._STEPreDequant.apply(t_f, src_in, df)
                    dg = block.g(t_in, ctx.alpha)

                out_q = ext.mk_q30_dg_update(qf, _clean_same(dg.detach()), dst_raw, flags, -1, pair.packed)
                if dst_k == "u":
                    pair = v65.PackedRailPair(pair.packed, out_q, pair.v, pair.r, pair.fallbacks)
                else:
                    pair = v65.PackedRailPair(pair.packed, pair.u, out_q, pair.r, pair.fallbacks)

                inputs = (src_in, v0_in, *b_params) if ctx.has_v0 else (src_in, *b_params)
                if df.requires_grad and dg.requires_grad:
                    d_df = d_dst if df.dtype == d_dst.dtype else d_dst.to(df.dtype)
                    d_dg = d_dst if dg.dtype == d_dst.dtype else d_dst.to(dg.dtype)
                    got = torch.autograd.grad((df, dg), inputs, (d_df, d_dg), allow_unused=True)
                else:
                    total_inc = df.float() + dg.float()
                    got = torch.autograd.grad(total_inc, inputs, d_dst, allow_unused=True)
                if got[0] is not None:
                    if src_k == "u":
                        du = du + got[0].float()
                    else:
                        dv = dv + got[0].float()
                if ctx.has_v0:
                    if got[1] is not None:
                        dv0 = dv0 + got[1].float()
                    p_grads = got[2:]
                else:
                    p_grads = got[1:]
                for p, g in zip(b_params, p_grads):
                    if g is not None:
                        grads[p] = g if p not in grads else grads[p] + g

            f0, f1 = flags.tolist()
            if f1 != 0:
                pair, du, dv, dv0, grads = _mk_q30_backward_fallback(
                    pair_init, du_init, dv_init, route, v0_saved, ctx
                )
            elif f0 != 0:
                raise FloatingPointError(
                    "Nonfinite or out-of-range activation encountered during Q30 reversible backward"
                )

        bwd_fb = int(pair.fallbacks - ctx.fallbacks)
        if ctx.stats_out is not None:
            ctx.stats_out["backward_fallbacks"] = bwd_fb
            ctx.stats_out["total_fallbacks"] = int(pair.fallbacks)
        if ctx.fallback_accum is not None:
            ctx.fallback_accum[0] += bwd_fb

        dv0_out = None if (not ctx.has_v0) else dv0.to(v0_saved.dtype)
        return (
            du, dv, None, None, None, dv0_out, None, None, None, None, None, None,
            *(grads.get(p) for p in params),
        )


# =============================================================================
# Bound Patched Methods & Per-Instance Patcher (`enable_chord_v65_megakernel`)
# =============================================================================

def _mk_rmsnorm_forward(self, x):
    return mk_rmsnorm(x, self.weight, self.eps)


def _mk_clos3_forward(self, x):
    if x.size(-1) != self.in_features:
        raise ValueError(f"Expected {self.in_features} input features")
    return mk_clos3_expand(self, x)


def _mk_ffn_forward(self, x):
    return mk_ffn_swiglu(self, x)


def _mk_block_g(self, x, alpha):
    amp_on = x.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
    can_fp16_norm2 = (
        amp_on
        and isinstance(self.norm2, md.RMSNorm)
        and _no_hooks(self.norm2)
        and getattr(self.norm2.__dict__.get("forward"), "__func__", None) is _mk_rmsnorm_forward
        and isinstance(self.ffn, v62.StructuredSwiGLUV62)
        and _no_hooks(self.ffn)
        and _no_hooks(self.ffn.gate_up)
        and _no_hooks(self.ffn.down)
        and getattr(self.ffn.__dict__.get("forward"), "__func__", None) is _mk_ffn_forward
        and isinstance(self.ffn.gate_up, v62.ClosMonarchLinear)
        and isinstance(self.ffn.down, v62.ClosMonarchLinear)
        and self.ffn.gate_up.b3 is not None and self.ffn.down.b3 is not None
        and self.ffn.gate_up.a <= 16 and self.ffn.gate_up.b <= 16
        and self.ffn.gate_up.a == self.ffn.down.a and self.ffn.gate_up.b == self.ffn.down.b
        and self.ffn.gate_up.m == 2 * self.ffn.down.m
        and x.size(-1) <= 1024
    )
    h = mk_rmsnorm(x, self.norm2.weight, self.norm2.eps, force_out_fp16=True) if can_fp16_norm2 else self.norm2(x)
    out = self.ffn(h)
    return out if alpha == 1.0 else out * alpha


def _get_rope_f32(mod: v65.MixerV65, n: int):
    c_buf, s_buf = mod.cos, mod.sin
    if c_buf.size(0) < n or s_buf.size(0) < n:
        raise ValueError(f"Sequence length {n} exceeds RoPE buffer capacity ({c_buf.size(0)}, {s_buf.size(0)})")
    if c_buf.is_inference() or s_buf.is_inference():
        with torch.inference_mode(False), torch.no_grad():
            cf = c_buf.detach().clone().resolve_neg().resolve_conj().float().contiguous()
            sf = s_buf.detach().clone().resolve_neg().resolve_conj().float().contiguous()
        return cf, sf
    cache = mod.__dict__.get("_mk_rope_cache")
    key = (
        c_buf._version, s_buf._version,
        c_buf.data_ptr(), s_buf.data_ptr(),
        c_buf.device, c_buf.shape, s_buf.shape,
        c_buf.stride(), s_buf.stride(),
        c_buf.is_neg(), s_buf.is_neg(),
        c_buf.is_conj(), s_buf.is_conj(),
    )
    if cache is not None and cache[0] == key:
        return cache[1], cache[2]
    # Exit inference_mode so cached tensors are normal tensors safe to save for backward later!
    with torch.inference_mode(False), torch.no_grad():
        cf = c_buf.detach().clone().resolve_neg().resolve_conj().float().contiguous()
        sf = s_buf.detach().clone().resolve_neg().resolve_conj().float().contiguous()
    mod.__dict__["_mk_rope_cache"] = (key, cf, sf)
    return cf, sf


def _mk_mixer_forward(self, x, route, v0=None):
    if x.size(0) == 0 or x.size(1) == 0:
        return self.wo(x)
    b_sz, n_len, dim = x.shape
    has_ptr = (self.pointer is not None) and (route is not None)
    can_megakernel = (
        x.is_cuda
        and self.key_conv is None
        and type(self.delta_q_conv) is v64.ConjunctiveShortConv
        and type(self.delta_k_conv) is v64.ConjunctiveShortConv
        and type(self.delta_v_conv) is v64.SignedLinearShortConv
        and "forward" not in self.delta_q_conv.__dict__
        and "forward" not in self.delta_k_conv.__dict__
        and "forward" not in self.delta_v_conv.__dict__
        and _no_hooks(self.delta_q_conv) and _no_hooks(self.delta_k_conv) and _no_hooks(self.delta_v_conv)
        and _is_plain_conv1d(self.delta_q_conv.conv_a) and _is_plain_conv1d(self.delta_q_conv.conv_b) and _is_plain_conv1d(self.delta_q_conv.conv_c)
        and _is_plain_conv1d(self.delta_k_conv.conv_a) and _is_plain_conv1d(self.delta_k_conv.conv_b) and _is_plain_conv1d(self.delta_k_conv.conv_c)
        and _is_plain_conv1d(self.delta_v_conv.conv)
        and self.delta_q_conv.k == 4 and self.delta_k_conv.k == 4 and self.delta_v_conv.k == 4
        and type(self.delta_norm) is v63.PerHeadRMSNorm
        and "forward" not in self.delta_norm.__dict__
        and _no_hooks(self.delta_norm)
        and float(self.delta_norm.eps) == 1e-6
        and self.d in (32, 64)
        and dim <= 1024
        and self.window <= 32
        and self.delta_solver == "triangular"
        and self.chunk_size in (16, 32)
        and (
            (not has_ptr) or (
                n_len <= 1024
                and type(self.pointer) is v65.SuffixCopyPointerV65
                and "forward" not in self.pointer.__dict__
                and "weights" not in self.pointer.__dict__
                and "weights_with_probs" not in self.pointer.__dict__
                and _no_hooks(self.pointer)
            )
        )
    )
    if not can_megakernel:
        return v65.MixerV65.forward(self, x, route, v0=v0)

    # 1. Clos-3 WMMA wqkv (zero-RMW backward!)
    qkv = self.wqkv(x)
    cos_f, sin_f = _get_rope_f32(self, n_len)
    has_v0 = (v0 is not None) and (self.v0_logit is not None)

    # 2. Fused Mixer Pre (v0 + RoPE + ConjunctiveShortConv x2 + SignedLinearShortConv + normalize + soft_ball)
    pre_params = (
        qkv, v0 if has_v0 else None, self.v0_logit if has_v0 else None,
        cos_f, sin_f,
        self.delta_q_conv.conv_a.weight, self.delta_q_conv.conv_b.weight, self.delta_q_conv.conv_c.weight,
        self.delta_q_conv.m2, self.delta_q_conv.m3,
        self.delta_k_conv.conv_a.weight, self.delta_k_conv.conv_b.weight, self.delta_k_conv.conv_c.weight,
        self.delta_k_conv.m2, self.delta_k_conv.m3,
        self.delta_v_conv.conv.weight,
    )
    if torch.is_grad_enabled() and any((t is not None and t.requires_grad) for t in pre_params):
        q_win, k_win, v_win, q_del, k_del, v_del = _MkMixerPreFn.apply(
            *pre_params, self.heads, self.delta_lag_keys
        )
    else:
        ext = _get_mk_ext(x.device)
        qkv_c = _clean_same(qkv)
        dummy_t = torch.empty((0,), device=x.device, dtype=qkv_c.dtype)
        dummy_f = torch.empty((0,), device=x.device, dtype=torch.float32)
        v0_c = _clean_same(v0.to(qkv_c.dtype)) if has_v0 else dummy_t
        v0l_f = _clean_f32(self.v0_logit) if has_v0 else dummy_f
        q_win, k_win, v_win, q_del, k_del, v_del = ext.mk_mixer_pre_fwd(
            qkv_c, v0_c, v0l_f, cos_f, sin_f,
            _clean_f32(self.delta_q_conv.conv_a.weight).squeeze(1),
            _clean_f32(self.delta_q_conv.conv_b.weight).squeeze(1),
            _clean_f32(self.delta_q_conv.conv_c.weight).squeeze(1),
            _clean_f32(self.delta_q_conv.m2), _clean_f32(self.delta_q_conv.m3),
            _clean_f32(self.delta_k_conv.conv_a.weight).squeeze(1),
            _clean_f32(self.delta_k_conv.conv_b.weight).squeeze(1),
            _clean_f32(self.delta_k_conv.conv_c.weight).squeeze(1),
            _clean_f32(self.delta_k_conv.m2), _clean_f32(self.delta_k_conv.m3),
            _clean_f32(self.delta_v_conv.conv.weight).squeeze(1),
            self.heads, has_v0, self.delta_lag_keys,
        )

    # 3. Pure-CUDA Window Attention (50% occ, IEEE FP32)
    window = mk_window_attn(q_win, k_win, v_win, self.null_key, self.window)

    # 4 & 5. Batched Aux Down-Proj + Delta V3 + Fused Rank-16 CalibratedDeltaGate Post-Mixer!
    # Handles BOTH `delta_gates.down is None` (canonical d=256, H=4 -> fuses delta_gates.up directly!)
    # AND `delta_gates.down is not None` (low-rank FactoredDeltaGates).
    dg_direct = (self.delta_gates.down is None)
    can_fuse_aux = (
        type(self.delta_gates) is v63.FactoredDeltaGates
        and "forward" not in self.delta_gates.__dict__
        and _no_hooks(self.delta_gates)
        and (
            (dg_direct and type(self.delta_gates.up) is nn.Linear and "forward" not in self.delta_gates.up.__dict__ and _no_hooks(self.delta_gates.up) and self.delta_gates.up.in_features == dim)
            or (
                (not dg_direct)
                and type(self.delta_gates.down) is nn.Linear
                and self.delta_gates.down.bias is None
                and "forward" not in self.delta_gates.down.__dict__
                and _no_hooks(self.delta_gates.down)
                and type(self.delta_gates.up) is nn.Linear
                and "forward" not in self.delta_gates.up.__dict__
                and _no_hooks(self.delta_gates.up)
            )
        )
        and type(self.delta_gate) is v63.CalibratedDeltaGate
        and "forward" not in self.delta_gate.__dict__
        and _no_hooks(self.delta_gate)
        and type(self.delta_gate.down) is nn.Linear
        and self.delta_gate.down.bias is None
        and "forward" not in self.delta_gate.down.__dict__
        and _no_hooks(self.delta_gate.down)
        and type(self.delta_gate.up) is nn.Linear
        and self.delta_gate.up.bias is not None
        and "forward" not in self.delta_gate.up.__dict__
        and _no_hooks(self.delta_gate.up)
        and self.delta_gate.down.out_features == 16
        and dim <= 256
        and _no_hooks(self.delta_norm)
        and (
            (not has_ptr) or (
                type(self.pointer) is v65.SuffixCopyPointerV65
                and "forward" not in self.pointer.__dict__
                and "weights" not in self.pointer.__dict__
                and "weights_with_probs" not in self.pointer.__dict__
                and _no_hooks(self.pointer)
                and type(self.pointer.keep) is nn.Linear
                and type(self.pointer.read) is nn.Linear
                and "forward" not in self.pointer.keep.__dict__
                and "forward" not in self.pointer.read.__dict__
                and _no_hooks(self.pointer.keep)
                and _no_hooks(self.pointer.read)
            )
        )
    )
    amp_on = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
    wo_fp16_in = (
        amp_on
        and isinstance(self.wo, v62.ClosMonarchLinear)
        and _no_hooks(self.wo)
        and getattr(self.wo.__dict__.get("forward"), "__func__", None) is _mk_clos3_forward
        and self.wo.b3 is not None and self.wo.in_features <= self.wo.out_features
        and self.wo.a <= 16 and self.wo.b <= 16
    )

    if can_fuse_aux:
        with md.autocast_fp16(False):
            xf = x.float()
            if dg_direct:
                r_dg = self.delta_gates.up.out_features
                w_dg_first = self.delta_gates.up.weight.float()
            else:
                r_dg = self.delta_gates.down.out_features
                w_dg_first = self.delta_gates.down.weight.float()
            w_list = [w_dg_first, self.delta_gate.down.weight.float()]
            dg_b = self.delta_gates.up.bias if dg_direct else None
            pk_b = self.pointer.keep.bias if has_ptr else None
            pr_b = self.pointer.read.bias if has_ptr else None
            if has_ptr:
                w_list.append(self.pointer.keep.weight.float())
                w_list.append(self.pointer.read.weight.float())
            if (dg_b is not None) or (pk_b is not None) or (pr_b is not None):
                b_list = [
                    dg_b.float() if dg_b is not None else xf.new_zeros(r_dg),
                    xf.new_zeros(16),
                ]
                if has_ptr:
                    b_list.append(pk_b.float() if pk_b is not None else xf.new_zeros(1))
                    b_list.append(pr_b.float() if pr_b is not None else xf.new_zeros(1))
                b_cat = torch.cat(b_list, dim=0)
            else:
                b_cat = None
            aux = F.linear(xf.reshape(-1, dim), torch.cat(w_list, dim=0), b_cat).view(b_sz, n_len, -1)
            if dg_direct:
                dg_raw = aux[..., :r_dg]
            else:
                up_b = self.delta_gates.up.bias
                dg_raw = F.linear(
                    F.silu(aux[..., :r_dg]),
                    self.delta_gates.up.weight.float(),
                    up_b.float() if up_b is not None else None,
                )
            dgate_raw16 = aux[..., r_dg:r_dg + 16]
            if has_ptr:
                keep_logit = aux[..., r_dg + 16]
                read_term = aux[..., r_dg + 17]
                bias_table = self.pointer.bias_table
            else:
                keep_logit = read_term = bias_table = None
            if torch.is_grad_enabled() and dg_raw.requires_grad:
                a, beta_w = _MkDeltaGatesActFn.apply(dg_raw, v65.CAP, v65.BETA_MAX, self.delta_lag_keys)
            else:
                a, beta_w = _get_mk_ext(x.device).mk_delta_gates_act_fwd(
                    _clean_f32(dg_raw), v65.CAP, v65.BETA_MAX, self.delta_lag_keys
                )
        delta = mk_delta_v3(q_del, k_del, v_del, a, beta_w, chunk_size=self.chunk_size)
        post_tensors = (
            x, window, delta, self.delta_norm.weight,
            dgate_raw16, self.delta_gate.up.weight, self.delta_gate.up.bias,
            keep_logit, read_term, bias_table,
        )
        if torch.is_grad_enabled() and any((t is not None and t.requires_grad) for t in post_tensors):
            mixed = _MkMixerPostPointerFusedDgFn.apply(
                x, window, delta, self.delta_norm.weight,
                dgate_raw16, self.delta_gate.up.weight, self.delta_gate.up.bias,
                route, keep_logit, read_term, bias_table, has_ptr, wo_fp16_in,
            )
        else:
            ext = _get_mk_ext(x.device)
            dummy_i = torch.empty((0,), device=x.device, dtype=torch.int64)
            dummy_f = torch.empty((0,), device=x.device, dtype=torch.float32)
            mixed = ext.mk_mixer_post_pointer_fused_dg_fwd(
                _clean_same(x), _clean_f32(window), _clean_f32(delta),
                _clean_f32(self.delta_norm.weight),
                _clean_f32(dgate_raw16), _clean_f32(self.delta_gate.up.weight), _clean_f32(self.delta_gate.up.bias),
                route.contiguous() if has_ptr else dummy_i,
                _clean_f32(keep_logit) if has_ptr else dummy_f,
                _clean_f32(read_term) if has_ptr else dummy_f,
                _clean_f32(bias_table) if has_ptr else dummy_f,
                has_ptr, False, wo_fp16_in,
            )[0]
    else:
        with md.autocast_fp16(False):
            xf = x.float()
            dg_raw = self.delta_gates(xf)
            if torch.is_grad_enabled() and dg_raw.requires_grad:
                a, beta_w = _MkDeltaGatesActFn.apply(dg_raw, v65.CAP, v65.BETA_MAX, self.delta_lag_keys)
            else:
                a, beta_w = _get_mk_ext(x.device).mk_delta_gates_act_fwd(
                    _clean_f32(dg_raw), v65.CAP, v65.BETA_MAX, self.delta_lag_keys
                )
        delta = mk_delta_v3(q_del, k_del, v_del, a, beta_w, chunk_size=self.chunk_size)
        with md.autocast_fp16(False):
            dgate_val = self.delta_gate(xf)
            if has_ptr:
                keep_logit = self.pointer.keep(xf).squeeze(-1)
                read_term = self.pointer.read(xf).squeeze(-1)
                bias_table = self.pointer.bias_table
            else:
                keep_logit = read_term = bias_table = None
        post_tensors = (x, window, delta, self.delta_norm.weight, dgate_val, keep_logit, read_term, bias_table)
        if torch.is_grad_enabled() and any((t is not None and t.requires_grad) for t in post_tensors):
            mixed = _MkMixerPostPointerFn.apply(
                x, window, delta, self.delta_norm.weight, dgate_val,
                route, keep_logit, read_term, bias_table, has_ptr,
            )
        else:
            ext = _get_mk_ext(x.device)
            dummy_i = torch.empty((0,), device=x.device, dtype=torch.int64)
            dummy_f = torch.empty((0,), device=x.device, dtype=torch.float32)
            mixed = ext.mk_mixer_post_pointer_fwd(
                _clean_same(x), _clean_f32(window), _clean_f32(delta),
                _clean_f32(self.delta_norm.weight), _clean_f32(dgate_val),
                route.contiguous() if has_ptr else dummy_i,
                _clean_f32(keep_logit) if has_ptr else dummy_f,
                _clean_f32(read_term) if has_ptr else dummy_f,
                _clean_f32(bias_table) if has_ptr else dummy_f,
                has_ptr, False,
            )[0]

    return self.wo(mixed)


def _mk_terminal_readout_forward(self, logits, h_full, ids, route, positions=None):
    if ids.size(0) == 0 or ids.size(1) == 0:
        return logits
    can_mk_ptr = (
        h_full.is_cuda
        and h_full.size(1) <= 1024
        and type(self.scorer) is v65.SuffixCopyPointerV65
        and "forward" not in self.scorer.__dict__
        and "weights" not in self.scorer.__dict__
        and "weights_with_probs" not in self.scorer.__dict__
        and _no_hooks(self.scorer)
    )
    if not can_mk_ptr:
        return v65.DeepTerminalCopyReadoutV65.forward(self, logits, h_full, ids, route, positions=positions)
    with md.autocast_fp16(False):
        hf = h_full.float()
        keep_logit = self.scorer.keep(hf).squeeze(-1)
        read_term = self.scorer.read(hf).squeeze(-1)
        bias_table = self.scorer.bias_table
    if torch.is_grad_enabled() and any(t.requires_grad for t in (h_full, keep_logit, read_term, bias_table)):
        weights = _MkPointerWeightsFn.apply(h_full, route, keep_logit, read_term, bias_table)
    else:
        ext = _get_mk_ext(h_full.device)
        weights = ext.mk_pointer_weights_fwd(
            _clean_same(h_full), route.contiguous(),
            _clean_f32(keep_logit), _clean_f32(read_term), _clean_f32(bias_table),
        )[0]
    slots = torch.where(route >= 0, route & v65.SLOT_MASK, -1)
    target_ids = ids.gather(1, slots.clamp_min(0).flatten(1)).view_as(slots)
    target_ids = v62._select(target_ids, positions)
    weights_sel = v62._select(weights, positions)
    bonus = (self.gamma.float() * weights_sel).to(logits.dtype)
    return logits.scatter_add(-1, target_ids, bonus)


def _mk_chord_states(self, ids: torch.Tensor, stop: int | None = None):
    v65._check_ids_tensor(ids)
    x = self.emb(ids)
    q = v65.quantize_checked(x)
    rail = v62._STE.apply(q, x, None)
    if self.pointer:
        if ids.is_cuda and ids.size(1) <= 1024 and ids.dtype == torch.int64:
            route = _get_mk_ext(ids.device).mk_suffix_plan(ids.contiguous(), int(self.suffix_orders))
        else:
            route = v65.suffix_backoff_plan(ids, max_order=self.suffix_orders, validate_ids=False)
    else:
        route = None
    return self.advance(v65.ChordState(rail, rail.clone(), q, q.clone(), ids, route), stop=stop)


def _mk_chord_advance(self, state, start: int = 0, stop: int | None = None):
    blocks = list(self.blocks if start == 0 and stop is None else self.blocks[start:stop])
    if not blocks:
        return state
    route = state.slots
    if self.pointer and route is None:
        raise ValueError("Pointer-enabled advance() requires a non-None packed route in state.slots")
    if (not self.use_lattice_reversible) and torch.is_grad_enabled():
        return v65.ChordV65.advance(self, state, start=start, stop=stop)
    v0 = self._compute_v0(state.ids) if self.value_residual else None
    if self.use_lattice_reversible and torch.is_grad_enabled():
        params = [p for b in blocks for p in b.parameters() if p.requires_grad]
        stats_out = {}
        self.last_reversible_stats = stats_out
        u, v, uq, vq = _MegakernelLatticeReversibleV65.apply(
            state.u, state.v, state.uq, state.vq, route, v0,
            blocks, int(start), float(self.alpha), bool(self.packed_rails),
            stats_out, self._reversible_fallback_accum, *params,
        )
        return v65.ChordState(u, v, uq, vq, state.ids, route)

    # No-grad forward (eval / invert): exact wide int64 CUDA rails matching canonical no-grad advance()!
    dev = state.uq.device
    if dev.type != "cuda":
        return v65.ChordV65.advance(self, state, start=start, stop=stop)
    ext = _get_mk_ext(dev)
    uq = state.uq.clone().contiguous()
    vq = state.vq.clone().contiguous()
    flags = torch.zeros(2, device=dev, dtype=torch.int32)
    dummy_r = torch.empty((0,), device=dev, dtype=torch.uint8)
    for offset, block in enumerate(blocks):
        idx = int(start) + offset
        src_q, dst_q = (vq, uq) if (idx % 2 == 0) else (uq, vq)
        src_f = ext.mk_q30_unpack(src_q, dummy_r, False)
        df = block.f(src_f, route, self.alpha, v0=v0)
        qf, t_f = ext.mk_q30_df_shear(src_q, dummy_r, _clean_same(df), flags, False)
        dg = block.g(t_f, self.alpha)
        out_q = ext.mk_q30_dg_update(qf, _clean_same(dg), dst_q, flags, 1, False)
        if idx % 2 == 0:
            uq = out_q
        else:
            vq = out_q
    f0 = int(flags[0].item())
    if f0 != 0:
        raise FloatingPointError("Nonfinite or out-of-range activation encountered before Q30 lattice quantization")
    u_end = ext.mk_q30_unpack(uq, dummy_r, False)
    v_end = ext.mk_q30_unpack(vq, dummy_r, False)
    return v65.ChordState(u_end, v_end, uq, vq, state.ids, route)


def enable_chord_v65_megakernel(model: nn.Module) -> dict:
    """Attach the complete C++/CUDA Megakernel Engine per-instance to a `ChordV65` model."""
    counts = {
        "rmsnorm": 0, "clos3_expand": 0, "ffn_swiglu": 0,
        "block_g": 0, "mixer_fused": 0, "terminal_readout": 0, "chord_stack": 0,
    }
    for mod in model.modules():
        if isinstance(mod, md.RMSNorm):
            tc65._patch_owned_attr(mod, "forward", types.MethodType(_mk_rmsnorm_forward, mod))
            counts["rmsnorm"] += 1
        elif isinstance(mod, v62.StructuredSwiGLUV62):
            tc65._patch_owned_attr(mod, "forward", types.MethodType(_mk_ffn_forward, mod))
            counts["ffn_swiglu"] += 1
        elif isinstance(mod, v62.ClosMonarchLinear):
            if mod.b3 is not None and mod.in_features <= mod.out_features and mod.a <= 16 and mod.b <= 16:
                tc65._patch_owned_attr(mod, "forward", types.MethodType(_mk_clos3_forward, mod))
                counts["clos3_expand"] += 1
        elif isinstance(mod, v65.BlockV65):
            tc65._patch_owned_attr(mod, "g", types.MethodType(_mk_block_g, mod))
            counts["block_g"] += 1
        elif isinstance(mod, v65.MixerV65):
            tc65._patch_owned_attr(mod, "forward", types.MethodType(_mk_mixer_forward, mod))
            counts["mixer_fused"] += 1
        elif isinstance(mod, v65.DeepTerminalCopyReadoutV65):
            tc65._patch_owned_attr(mod, "forward", types.MethodType(_mk_terminal_readout_forward, mod))
            counts["terminal_readout"] += 1
        elif isinstance(mod, v65.ChordV65):
            tc65._patch_owned_attr(mod, "states", types.MethodType(_mk_chord_states, mod))
            tc65._patch_owned_attr(mod, "advance", types.MethodType(_mk_chord_advance, mod))
            counts["chord_stack"] += 1
    tc65._bump_replay_dispatch_version(model)
    return counts


def disable_chord_v65_megakernel(model: nn.Module) -> int:
    restored = tc65.disable_triton_v65(model)
    for mod in model.modules():
        if "_mk_rope_cache" in mod.__dict__:
            del mod.__dict__["_mk_rope_cache"]
        if "_mk_f16_cache" in mod.__dict__:
            del mod.__dict__["_mk_f16_cache"]
    return restored


# =============================================================================
# Comprehensive Self-Test & Head-to-Head Benchmark (vs StdDense @ N=512 & N=1024)
# =============================================================================

def _self_test():
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        print(json.dumps({"status": "SKIPPED_NO_NVIDIA_CUDA"}))
        return
    device = torch.device("cuda")
    torch.manual_seed(4099)
    ext = _get_mk_ext(device)
    report = {"device": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(device))}

    # 1. Suffix planner exact bit identity (N=1, 31, 33, 77, 512, 1024; vocab=1, 7, 4096)
    for n_len in (1, 31, 33, 77, 512, 1024):
        for voc in (1, 7, 4096):
            ids = torch.randint(0, voc, (4, n_len), device=device, dtype=torch.int64)
            assert torch.equal(ext.mk_suffix_plan(ids, 3), v65.suffix_backoff_plan(ids, max_order=3)), (n_len, voc)
    report["suffix_plan"] = "BIT_EXACT_PASS (N=1,31,33,77,512,1024)"

    # 2. RMSNorm fwd + bwd
    x_rn = torch.randn(4, 64, 256, device=device, dtype=torch.float32, requires_grad=True)
    x_rn2 = x_rn.detach().clone().requires_grad_(True)
    rn_ref = md.RMSNorm(256).to(device)
    rn_mk = copy.deepcopy(rn_ref)
    tc65._patch_owned_attr(rn_mk, "forward", types.MethodType(_mk_rmsnorm_forward, rn_mk))
    go_rn = torch.randn_like(x_rn)
    (rn_ref(x_rn) * go_rn).sum().backward()
    (rn_mk(x_rn2) * go_rn).sum().backward()
    rn_err = max(float((rn_ref(x_rn.detach()).detach() - rn_mk(x_rn2.detach()).detach()).abs().max()),
                 float((x_rn.grad - x_rn2.grad).abs().max()),
                 float((rn_ref.weight.grad - rn_mk.weight.grad).abs().max()))
    assert rn_err < 1e-4, rn_err
    report["rmsnorm"] = {"max_err": round(rn_err, 7)}

    # 3. Fused SwiGLU-FFN WMMA + Zero-RMW Clos-3 (partial WMMA group T=257 & MD=1 & MD=3, AMP FP16!)
    ffn_worst = (0.0, 0.0)
    for t_len, hid in ((33, 256), (257, 768)):
        ffn_ref = v62.StructuredSwiGLUV62(256, hid, "clos3").to(device)
        ffn_mk = copy.deepcopy(ffn_ref)
        x_f = torch.randn(1, t_len, 256, device=device, dtype=torch.float16, requires_grad=True)
        x_f2 = x_f.detach().clone().requires_grad_(True)
        go_f = torch.randn(1, t_len, 256, device=device, dtype=torch.float32)
        with md.autocast_fp16(True):
            y_f1 = ffn_ref(x_f)
            (y_f1.float() * go_f).sum().backward()
            y_f2 = mk_ffn_swiglu(ffn_mk, x_f2)
            (y_f2.float() * go_f).sum().backward()
            with torch.no_grad():
                y_f2_ng = mk_ffn_swiglu(ffn_mk, x_f2.detach())
        assert y_f2.dtype == y_f1.dtype, (hid, y_f2.dtype, y_f1.dtype)
        assert torch.equal(y_f2.detach(), y_f2_ng), f"FFN nograd vs grad mismatch hid={hid}"
        ffn_fwd_err = float((y_f1.detach().float() - y_f2.detach().float()).abs().max())
        ffn_grad_rel = max(
            [tc65._rel_err(x_f.grad, x_f2.grad)] +
            [tc65._rel_err(p1.grad, p2.grad) for p1, p2 in zip(ffn_ref.parameters(), ffn_mk.parameters())]
        )
        assert ffn_fwd_err < 5e-3 and ffn_grad_rel < 5e-3, (t_len, hid, ffn_fwd_err, ffn_grad_rel)
        ffn_worst = (max(ffn_worst[0], ffn_fwd_err), max(ffn_worst[1], ffn_grad_rel))
    report["ffn_swiglu_wmma"] = {"fwd_max": round(ffn_worst[0], 6), "grad_rel": round(ffn_worst[1], 6), "nograd_bit_exact": True}

    # 4. Pure-CUDA Window Attention (D=32 and D=64, W=24, N=77)
    win_worst = (0.0, 0.0)
    for d_head in (32, 64):
        qw = torch.randn(2, 4, 77, d_head, device=device, requires_grad=True)
        kw = torch.randn(2, 4, 77, d_head, device=device, requires_grad=True)
        vw = torch.randn(2, 4, 77, d_head, device=device, requires_grad=True)
        nk = torch.randn(4, d_head, device=device, requires_grad=True)
        qw2, kw2, vw2, nk2 = (t.detach().clone().requires_grad_(True) for t in (qw, kw, vw, nk))
        gow = torch.randn_like(qw)
        yw_ref = tc65.triton_window_attn(qw, kw, vw, nk, 24)
        (yw_ref * gow).sum().backward()
        yw_mk = mk_window_attn(qw2, kw2, vw2, nk2, 24)
        (yw_mk * gow).sum().backward()
        with torch.no_grad():
            yw_ng = mk_window_attn(qw2.detach(), kw2.detach(), vw2.detach(), nk2.detach(), 24)
        assert torch.equal(yw_mk.detach(), yw_ng), f"Window nograd vs grad mismatch D={d_head}"
        win_fwd = float((yw_ref.detach() - yw_mk.detach()).abs().max())
        win_bwd = max(float((a.grad - b.grad).abs().max()) for a, b in ((qw, qw2), (kw, kw2), (vw, vw2), (nk, nk2)))
        assert win_fwd < 1e-5 and win_bwd < 5e-5, (d_head, win_fwd, win_bwd)
        win_worst = (max(win_worst[0], win_fwd), max(win_worst[1], win_bwd))
    report["window_cuda"] = {"D32_D64_fwd_max": round(win_worst[0], 7), "bwd_max": round(win_worst[1], 7), "nograd_bit_exact": True}

    # 5. Split Delta V3 (N=1, 31, 33, 77, 512, 1024 with exact a=0 resets)
    d_worst = (0.0, 0.0)
    for n_len in (1, 31, 33, 77, 512, 1024):
        qd = F.normalize(torch.randn(2, 4, n_len, 64, device=device), dim=-1).requires_grad_(True)
        kd = F.normalize(torch.randn(2, 4, n_len, 64, device=device), dim=-1).requires_grad_(True)
        vd = torch.randn(2, 4, n_len, 64, device=device, requires_grad=True)
        ad_r = 0.9995 * torch.sigmoid(torch.randn(2, 4, n_len, device=device) + 2.0)
        ad_r[:, :, ::17] = 0.0
        ad = ad_r.detach().requires_grad_(True)
        bd = (1.5 * torch.sigmoid(torch.randn(2, 4, n_len, device=device))).detach().requires_grad_(True)
        qd2, kd2, vd2, ad2, bd2 = (t.detach().clone().requires_grad_(True) for t in (qd, kd, vd, ad, bd))
        god = torch.randn_like(qd)
        yd_ref = v61.chunkwise_gated_delta(qd, kd, vd, ad, bd, chunk_size=32)
        (yd_ref * god).sum().backward()
        yd_mk = mk_delta_v3(qd2, kd2, vd2, ad2, bd2, chunk_size=32)
        (yd_mk * god).sum().backward()
        with torch.no_grad():
            yd_ng = mk_delta_v3(qd2.detach(), kd2.detach(), vd2.detach(), ad2.detach(), bd2.detach(), chunk_size=32)
        assert torch.equal(yd_mk.detach(), yd_ng), f"Delta V3 nograd vs grad mismatch at N={n_len}"
        dfwd = float((yd_ref.detach() - yd_mk.detach()).abs().max())
        dbwd = max(float((a.grad - b.grad).abs().max()) for a, b in ((qd, qd2), (kd, kd2), (vd, vd2), (ad, ad2), (bd, bd2)))
        assert dfwd < 1e-5 and dbwd < 1e-4, (n_len, dfwd, dbwd)
        d_worst = (max(d_worst[0], dfwd), max(d_worst[1], dbwd))
    report["delta_v3_split"] = {"N1_to_1024_fwd_max": round(d_worst[0], 7), "bwd_max": round(d_worst[1], 7), "nograd_bit_exact": True}

    # 6. End-to-End Full Megakernel ChordV65 (value_residual=False/True x lag=False/True, D=32 & D=64,
    #    split start/stop, inference_mode->train, non-reversible train, forced widening, nonfinite reject, replay guards!)
    for cfg_tag, dim, heads, vres, lag_flag in (
        ("D64_vres0_lag0", 256, 4, False, False),
        ("D64_vres1_lag0", 256, 4, True, False),
        ("D64_vres1_lag1", 256, 4, True, True),
        ("D32_vres0_lag1", 128, 4, False, True),
    ):
        torch.manual_seed(4099)
        m_ref = v65.ChordV65(256, dim, 2, heads, 256, value_residual=vres, delta_lag_keys=lag_flag).to(device)
        m_mk = copy.deepcopy(m_ref)
        pinfo = enable_chord_v65_megakernel(m_mk)
        ids = torch.randint(0, 256, (2, 77), device=device)
        targets = torch.randint(0, 256, (2, 77), device=device)
        # First run under torch.inference_mode() to verify RoPE cache doesn't poison training!
        with torch.inference_mode(), md.autocast_fp16(True):
            _ = m_mk(ids)
        with md.autocast_fp16(True):
            l_ref = m_ref(ids)
            l_mk = m_mk(ids)
            F.cross_entropy(l_ref.float().reshape(-1, 256), targets.reshape(-1)).backward()
            F.cross_entropy(l_mk.float().reshape(-1, 256), targets.reshape(-1)).backward()
        rev_stats = dict(m_mk.last_reversible_stats)
        assert rev_stats.get("packed_end") is True and rev_stats.get("forward_fallbacks") == 0 and rev_stats.get("backward_fallbacks") == 0
        assert m_mk.get_reversible_fallbacks() == 0
        ref_named = list(m_ref.named_parameters())
        mk_named = list(m_mk.named_parameters())
        assert [n for n, _ in ref_named] == [n for n, _ in mk_named]
        grad_rels = []
        for (n1, p1), (_, p2) in zip(ref_named, mk_named):
            assert (p1.grad is None) == (p2.grad is None), f"Grad presence mismatch on {n1}"
            if p1.grad is not None:
                grad_rels.append(tc65._rel_err(p1.grad, p2.grad))
        # Exact packed inversion (both full advance and split start/stop!)
        with md.autocast_fp16(True):
            st_mid = m_mk.states(ids, stop=1)
            st_end = m_mk.advance(st_mid, start=1, stop=2)
            st0_q = v65.quantize_checked(m_mk.emb(ids))
            u_rec, v_rec = m_mk.invert(st_end.uq, st_end.vq, ids=ids, slots=st_end.slots)
        inv_changed = [int((u_rec != st0_q).sum()), int((v_rec != st0_q).sum())]
        logit_diff = float((l_ref.detach().float() - l_mk.detach().float()).abs().max())
        assert inv_changed == [0, 0] and logit_diff < 1e-2 and max(grad_rels) < 0.25, (
            cfg_tag, logit_diff, max(grad_rels), inv_changed
        )
        report[f"e2e_{cfg_tag}"] = {
            "max_logit_diff": round(logit_diff, 6),
            "max_param_grad_rel": round(max(grad_rels), 6),
            "grad_tensors": len(grad_rels),
            "invert_changed_ints": inv_changed,
            "fallbacks": m_mk.get_reversible_fallbacks(),
        }

    # 7. Edge-case & safety tests: non-reversible train, forced widening fallback, nonfinite reject, replay guards
    m_edge = v65.ChordV65(256, 256, 2, 4, 256).to(device)
    enable_chord_v65_megakernel(m_edge)
    ids_e = torch.randint(0, 256, (2, 64), device=device)
    tgt_e = torch.randint(0, 256, (2, 64), device=device)

    # 7a. Non-reversible training preserves gradients
    m_edge.use_lattice_reversible = False
    m_edge.zero_grad(set_to_none=True)
    with md.autocast_fp16(True):
        F.cross_entropy(m_edge(ids_e).float().reshape(-1, 256), tgt_e.reshape(-1)).backward()
    assert m_edge.emb.weight.grad is not None and float(m_edge.emb.weight.grad.abs().max()) > 0
    m_edge.use_lattice_reversible = True

    # 7b. Forced packed->wide widening (alpha=0.12345 breaks mod-64 divisibility -> triggers fallback & increments canonical counter!)
    m_edge.reset_reversible_counters()
    m_edge.alpha = 0.12345
    m_edge.zero_grad(set_to_none=True)
    with md.autocast_fp16(True):
        F.cross_entropy(m_edge(ids_e).float().reshape(-1, 256), tgt_e.reshape(-1)).backward()
    assert m_edge.get_reversible_fallbacks() > 0 and m_edge.last_reversible_stats.get("packed_end") is False
    m_edge.alpha = 1.0

    # 7c. Nonfinite activation rejection raises FloatingPointError
    saved_w = m_edge.blocks[0].norm1.weight.detach().clone()
    with torch.no_grad():
        m_edge.blocks[0].norm1.weight.fill_(float("nan"))
    nan_rejected = False
    try:
        with md.autocast_fp16(True):
            _ = m_edge(ids_e)
    except FloatingPointError:
        nan_rejected = True
    assert nan_rejected, "Expected FloatingPointError on NaN activation"
    with torch.no_grad():
        m_edge.blocks[0].norm1.weight.copy_(saved_w)

    # 7d. Replay guards: chunk_size, RMSNorm.eps, parameter rebinding, forward hook, nested_forward, disable mid-graph
    for guard_name, mutator in (
        ("chunk_size", lambda m: setattr(m.blocks[0].mixer, "chunk_size", 16)),
        ("rmsnorm_eps", lambda m: setattr(m.blocks[0].norm1, "eps", 1e-4)),
        ("param_rebind", lambda m: setattr(m.blocks[0].norm1, "weight", nn.Parameter(m.blocks[0].norm1.weight.detach().clone()))),
        ("nested_forward", lambda m: setattr(m.blocks[1].mixer.delta_gate, "forward", lambda x: x * 0.0)),
        ("wo_hook", lambda m: m.blocks[0].mixer.wo.register_forward_hook(lambda mod, inp, out: out * 0.0)),
        ("disable_mid_graph", lambda m: disable_chord_v65_megakernel(m)),
    ):
        m_g = v65.ChordV65(256, 256, 2, 4, 256).to(device)
        enable_chord_v65_megakernel(m_g)
        with md.autocast_fp16(True):
            lg = m_g(ids_e)
        mutator(m_g)
        aborted = False
        try:
            F.cross_entropy(lg.float().reshape(-1, 256), tgt_e.reshape(-1)).backward()
        except RuntimeError as exc:
            assert "Reversible replay aborted" in str(exc) or "modified by an inplace" in str(exc)
            aborted = True
        assert aborted, f"Replay guard missed {guard_name}"
    # 7d-alias. Parameter alias rebinding guard (P1-3 witness: read.bias aliased to keep.bias then rebound to v0_logit)
    m_alias = v65.ChordV65(64, 64, 2, 1, 64, value_residual=True).to(device)
    m_alias.blocks[1].mixer.pointer.read.bias = m_alias.blocks[1].mixer.pointer.keep.bias
    enable_chord_v65_megakernel(m_alias)
    ids_a = torch.randint(0, 64, (2, 32), device=device)
    tgt_a = torch.randint(0, 64, (2, 32), device=device)
    with md.autocast_fp16(True):
        lg_a = m_alias(ids_a)
    m_alias.blocks[1].mixer.pointer.read.bias = m_alias.blocks[1].mixer.v0_logit
    alias_aborted = False
    try:
        F.cross_entropy(lg_a.float().reshape(-1, 64), tgt_a.reshape(-1)).backward()
    except RuntimeError as exc:
        assert "Reversible replay aborted" in str(exc)
        alias_aborted = True
    assert alias_aborted, "Replay guard missed parameter alias rebinding"

    # 7d-align & a=0 reset: misaligned window_attn storage_offset + delta_v3 exact a=0 reset
    for d_al in (32, 64):
        buf = torch.randn(2 * 2 * 37 * d_al + 3, device=device, dtype=torch.float32)
        q_al = buf[1:1 + 2 * 2 * 37 * d_al].view(2, 2, 37, d_al).detach().requires_grad_(True)
        k_al = buf[2:2 + 2 * 2 * 37 * d_al].view(2, 2, 37, d_al).detach().requires_grad_(True)
        v_al = buf[3:3 + 2 * 2 * 37 * d_al].view(2, 2, 37, d_al).detach().requires_grad_(True)
        nk_buf = torch.randn(2 * d_al + 1, device=device, dtype=torch.float32)
        nk_al = nk_buf[1:].view(2, d_al).detach().requires_grad_(True)
        y_al = mk_window_attn(q_al, k_al, v_al, nk_al, 24)
        y_al.sum().backward()
        assert torch.isfinite(y_al).all() and torch.isfinite(q_al.grad).all() and torch.isfinite(nk_al.grad).all()
    q_z = F.normalize(torch.randn(2, 2, 65, 64, device=device), dim=-1).requires_grad_(True)
    k_z = F.normalize(torch.randn(2, 2, 65, 64, device=device), dim=-1).requires_grad_(True)
    v_z = torch.randn(2, 2, 65, 64, device=device, requires_grad=True)
    a_z_raw = torch.rand(2, 2, 65, device=device) * 0.9
    a_z_raw[..., [0, 7, 31, 32, 64]] = 0.0
    a_z = a_z_raw.detach().requires_grad_(True)
    b_z = (torch.rand(2, 2, 65, device=device) * 1.5).detach().requires_grad_(True)
    y_zm = mk_delta_v3(q_z, k_z, v_z, a_z, b_z)
    q_zr, k_zr, v_zr = q_z.detach().requires_grad_(True), k_z.detach().requires_grad_(True), v_z.detach().requires_grad_(True)
    a_zr, b_zr = a_z.detach().requires_grad_(True), b_z.detach().requires_grad_(True)
    y_zr = v61.chunkwise_gated_delta(q_zr, k_zr, v_zr, a_zr, b_zr, chunk_size=32)
    assert float((y_zm - y_zr).detach().abs().max()) < 1e-4, float((y_zm - y_zr).detach().abs().max())
    dy_z = torch.randn_like(y_zm)
    y_zm.backward(dy_z)
    y_zr.backward(dy_z)
    assert float((a_z.grad - a_zr.grad).abs().max()) < 1e-4, float((a_z.grad - a_zr.grad).abs().max())
    assert float((q_z.grad - q_zr.grad).abs().max()) < 1e-4, float((q_z.grad - q_zr.grad).abs().max())
    assert float((k_z.grad - k_zr.grad).abs().max()) < 1e-4, float((k_z.grad - k_zr.grad).abs().max())

    # 7e. Verify FP16 weight cache refreshes immediately after in-place parameter update!
    with torch.no_grad():
        m_edge.blocks[0].mixer.wqkv.b1.mul_(0.5)
    m_edge_ref = copy.deepcopy(m_edge)
    disable_chord_v65_megakernel(m_edge_ref)
    with torch.no_grad(), md.autocast_fp16(True):
        diff_after_upd = float((m_edge(ids_e).float() - m_edge_ref(ids_e).float()).abs().max())
    assert diff_after_upd < 1e-2, f"FP16 weight cache stale after update: {diff_after_upd}"
    disable_chord_v65_megakernel(m_edge)
    assert all("_mk_rope_cache" not in mod.__dict__ and "_mk_f16_cache" not in mod.__dict__ for mod in m_edge.modules())
    report["edge_and_guards"] = "ALL_PASS (nonrev, forced_widen, nan_reject, 7x_replay_guards_incl_alias, misaligned_win, delta_a0_reset, f16_cache_refresh, cache_cleanup)"
    print(json.dumps(report, indent=2))


def _benchmark():
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        print("NVIDIA CUDA required")
        return
    import run_v65_benchmark as r65

    device = torch.device("cuda")
    _get_mk_ext(device)

    results = {}
    for cfg_name, bsz, seq_len in (("N512_B32", 32, 512), ("N1024_B16", 16, 1024)):
        torch.manual_seed(4099)
        base_chord = r65.build_model("ChordV65", 4096, 256, 6, 4, max(1024, seq_len), device)
        base_sd = {k: v.detach().cpu().clone() for k, v in base_chord.state_dict().items()}
        del base_chord

        gen = torch.Generator(device=device).manual_seed(2026)
        batches = [
            (
                torch.randint(0, 4096, (bsz, seq_len), generator=gen, device=device),
                torch.randint(0, 4096, (bsz, seq_len), generator=gen, device=device),
            )
            for _ in range(12)
        ]

        cfg_res = {}
        import cuda_chord_v65_megakernel_v2 as mk_v2
        for label, mname, mode in (
            ("StdDense", "StdDense", "eager"),
            ("ChordV65_megakernel_v2", "ChordV65", "megakernel_v2"),
            ("ChordV65_megakernel_v3", "ChordV65", "megakernel_v3"),
        ):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.manual_seed(4099)
            m = r65.build_model(mname, 4096, 256, 6, 4, max(1024, seq_len), device)
            if mname == "ChordV65":
                m.load_state_dict(base_sd)
            if mode == "megakernel_v2":
                pinfo = mk_v2.enable_chord_v65_megakernel(m)
            elif mode == "megakernel_v3":
                pinfo = enable_chord_v65_megakernel(m)
            else:
                pinfo = {}

            opt, sc = r65.make_unified_optimizer(m, peak_lr=1e-3, wd=0.1)
            scaler = md.make_scaler(True)
            losses = []
            if hasattr(m, "reset_reversible_counters"):
                m.reset_reversible_counters()
            for idx, (xb, yb) in enumerate(batches):
                if idx == 2:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                res = r65._step_batch_micro(m, opt, sc, scaler, xb, yb, micro_batch=bsz, use_amp=True)
                if (
                    res.get("numerical_error") or res.get("nonfinite_loss")
                    or res.get("norm_overflow") or not res.get("step_ran", False)
                    or not math.isfinite(float(res["loss"]))
                ):
                    raise RuntimeError(f"{cfg_name} {label} failed at step {idx}: {res}")
                if idx >= 2:
                    losses.append(float(res["loss"]))
            torch.cuda.synchronize()
            ms = 1000.0 * (time.perf_counter() - t0) / 10.0
            fallbacks = int(m.get_reversible_fallbacks()) if hasattr(m, "get_reversible_fallbacks") else 0
            cfg_res[label] = {
                "ms_per_step": round(ms, 1),
                "est_1500_steps_min": round(ms * 1500 / 60000.0, 2),
                "peak_alloc_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
                "final_loss": round(losses[-1], 5),
                "fallbacks": fallbacks,
                "patched": pinfo,
            }
            del m, opt, scaler
        results[cfg_name] = cfg_res

    print("MEGAKERNEL_V3_BENCHMARK:", json.dumps(results, indent=2), flush=True)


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
