# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.6 Megakernel V4: Arbitrary-N Multimodal + Semantic + Clos-3 Polar CUDA Engine.

Sequence-length contract:
  - Raw segmented scan kernels (`pointer_logprefix_v4_*`): `N <= 1,048,576` (`2^20`).
  - Complete 20-bit route-packed `ChordV66` model (`typed_suffix_backoff_plan`, Lean `N < 2^20`):
    `N <= 1,048,575`.

Reuses the already-audited Megakernel V3 CUDA primitives (`benchmarks/v6_5_colab/cuda_chord_v65_megakernel_v3.py`)
for WMMA Clos-3, Fused WMMA SwiGLU-FFN, 4x4 Register-Tiled Delta V3, RMSNorm, and Checked Q30 Rails,
and adds a surgical V4 C++/CUDA extension (`chord_v66_megakernel_v4`) implementing all Chord v6.6 upgrades:

  1. `pointer_logprefix_v4_{fwd,bwd}`: 1-CTA (`N <= 1024`) + 2-level Multi-CTA (`1024 < N <= 1,048,576`)
     genuinely segmented FP64 non-cancelling `segOp` prefix/suffix scan (ZERO `ws - local_sum`, ZERO
     `csum - doc_base` subtraction, 0-ULP cross-doc isolation, FP64 non-cancellation across long docs
     and frozen media spans, and end-to-end FP64 pointer backward accumulation).
  2. `delta_gates_act_v4_{fwd,bwd}`: fused protected instruction heads `(a=1, beta=0)` across media,
     strict-precedence pre-read document reset `(a=0)`, and segmented lag-1 `beta_write`.
  3. `mixer_pre_v4_{fwd,bwd}`: document-masked width-4 conjunctive & linear ShortConvs WITH biases
     (exact eager tap order `cur -> bias -> lag1 -> lag2 -> lag3`, FP32 intermediate accumulation in AMP),
     RoPE, pre-read `q_norm` document reset, FP32 mixed-dtype `v0` anchor blending, and segmented lag-1 `k_write`.
  4. `window_v4_event_{fwd,bwd}`: 8-thread sub-warp `float4` (`LDG.128`/`STG.128`) W-token causal window
     with exact uniform document & completed-event visibility (`DOC[j] == DOC[t] && EV[j] <= EV[t]`).
  5. `mixer_post_pointer_v4[_fused_dg]_{fwd,bwd}` & `pointer_weights_only_v4_{fwd,bwd}`: grid-X token
     tiles supporting `N <= 1,048,576`, exact Lean `typedContextValid` + slot-validity guards, exact
     inclusive `clamp(-30, 0)` endpoint derivatives, and FP64 prefix differences.
  6. `clos3_polar_step_v4`: 1 warp per `16x16` (or `8x8`) Clos-3 leg block running momentum + Nesterov +
     overflow-safe max-abs Frobenius norm + 7-step cubic Newton-Schulz in padded SMEM + block-RMS +
     decoupled k-factor WD + weight update in ONE kernel launch (0 global memory traffic across all NS steps!).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.cpp_extension import load_inline

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V64_DIR = REPO_ROOT / "benchmarks" / "v6_4_colab"
V65_DIR = REPO_ROOT / "benchmarks" / "v6_5_colab"
V66_DIR = Path(__file__).resolve().parent
for _d in (V61_DIR, V64_DIR, V65_DIR, V66_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import cuda_chord_v65_megakernel_v3 as mk3  # noqa: E402
import cuda_chord_v66_semantic_v41 as sem41  # noqa: E402
import models_chord_v62 as v62  # noqa: E402
import models_chord_v63 as v63  # noqa: E402
import models_chord_v65 as v65  # noqa: E402
import models_chord_v66 as v66  # noqa: E402
import models_dense as md  # noqa: E402
import optim_chord_v66 as opt66  # noqa: E402
import triton_chord_v65 as tc65  # noqa: E402


_V4_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

static constexpr int MAX_V4_SEQ_LEN = 1048576;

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

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void v4_u256_add_shifted(
    uint64_t& a0, uint64_t& a1, uint64_t& a2, uint64_t& a3,
    uint64_t m2, int bit_pos
) {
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

__device__ __forceinline__ double warp_allreduce_sum_d_canon(double v) {
    // Strictly ascending power-of-2 XOR binary tree (off = 1, 2, 4, 8, 16) with non-FMA __dadd_rn,
    // matching eager `optim_chord_v66.py` tree reduction bit-for-bit (0-ULP — closes H2-R4!).
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        v = __dadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_min_int(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = min(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_max_int(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = max(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

// ============================================================================
// MODULE 1: Non-Cancelling Segmented Frozen-Clock Log-Prefix Scan (N <= 1,048,576)
// Exact Lean `segOp` & `tiledSegScan`: ZERO `ws - local_sum`, ZERO `csum - doc_base`!
// Guarantees 0-ULP cross-document & future FP32 non-leakage across arbitrary N.
// ============================================================================

struct SegVal {
    bool r;
    double s;
};

__device__ __forceinline__ SegVal seg_op_fwd(SegVal a, SegVal b) {
    return SegVal{a.r || b.r, b.r ? b.s : (a.s + b.s)};
}

__device__ __forceinline__ SegVal seg_op_rev(SegVal left, SegVal right) {
    return SegVal{left.r || right.r, left.r ? left.s : (left.s + right.s)};
}

template <bool MULTI_CTA>
__global__ void pointer_logprefix_v4_fwd_tile_kernel(
    const float* __restrict__ KEEP_LOGIT,   // [B, N]
    const uint8_t* __restrict__ IS_LEX,     // [B, N]
    const int64_t* __restrict__ DOC_ID,     // [B, N]
    float* __restrict__ KEEP_OUT,           // [B, N]
    double* __restrict__ LOG_PREF_OUT,      // [B, N] FP64 (zero long-doc cancellation!)
    uint8_t* __restrict__ TILE_R_OUT,       // [B, num_tiles] or nullptr
    double* __restrict__ TILE_S_OUT,        // [B, num_tiles] or nullptr
    int* __restrict__ TILE_FIRST_RESET_OUT, // [B, num_tiles] or nullptr
    int N, int num_tiles
) {
    __shared__ int warp_r[8];
    __shared__ double warp_s[8];
    __shared__ int warp_min_r[8];

    const int b = blockIdx.x;
    const int tile = MULTI_CTA ? blockIdx.y : 0;
    const int tile_start = tile * 1024;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t b_off = static_cast<int64_t>(b) * N;

    SegVal v[4];
    int first_r_loc = 1024;
    SegVal acc = SegVal{false, 0.0};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int loc = tid * 4 + i;
        int t = tile_start + loc;
        if (t < N) {
            float kp = fast_sigmoid(KEEP_LOGIT[b_off + t]);
            KEEP_OUT[b_off + t] = kp;
            bool lex = (IS_LEX[b_off + t] != 0);
            double lk = lex ? static_cast<double>(logf(fmaxf(kp, 1e-6f))) : 0.0;
            bool is_rst = (t == 0) || (DOC_ID[b_off + t] != DOC_ID[b_off + t - 1]);
            if (is_rst && loc < first_r_loc) first_r_loc = loc;
            acc = seg_op_fwd(acc, SegVal{is_rst, lk});
        }
        v[i] = acc;
    }

    // Inclusive seg_op_fwd scan across 32 lanes (FP64, ZERO subtraction!)
    SegVal cur = acc;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int pr = __shfl_up_sync(0xffffffffu, cur.r ? 1 : 0, off);
        double ps = __shfl_up_sync(0xffffffffu, cur.s, off);
        if (lane >= off) cur = seg_op_fwd(SegVal{pr != 0, ps}, cur);
    }
    int prev_r = __shfl_up_sync(0xffffffffu, cur.r ? 1 : 0, 1);
    double prev_s = __shfl_up_sync(0xffffffffu, cur.s, 1);
    SegVal lane_excl = (lane == 0) ? SegVal{false, 0.0} : SegVal{prev_r != 0, prev_s};

    int w_min_r = MULTI_CTA ? warp_reduce_min_int(first_r_loc) : 1024;
    if (lane == 31) {
        warp_r[warp_id] = cur.r ? 1 : 0;
        warp_s[warp_id] = cur.s;
    }
    if constexpr (MULTI_CTA) {
        if (lane == 0) warp_min_r[warp_id] = w_min_r;
    }
    __syncthreads();

    if (warp_id == 0) {
        SegVal wt = (lane < 8) ? SegVal{warp_r[lane] != 0, warp_s[lane]} : SegVal{false, 0.0};
        SegVal ws = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int pr = __shfl_up_sync(0xffffffffu, ws.r ? 1 : 0, off);
            double ps = __shfl_up_sync(0xffffffffu, ws.s, off);
            if (lane >= off) ws = seg_op_fwd(SegVal{pr != 0, ps}, ws);
        }
        if constexpr (MULTI_CTA) {
            if (lane == 7) {
                int64_t toff = static_cast<int64_t>(b) * num_tiles + tile;
                TILE_R_OUT[toff] = ws.r ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
                TILE_S_OUT[toff] = ws.s;
                int mr = 1024;
                #pragma unroll
                for (int w = 0; w < 8; ++w) mr = min(mr, warp_min_r[w]);
                TILE_FIRST_RESET_OUT[toff] = mr;
            }
        }
        int pwr = __shfl_up_sync(0xffffffffu, ws.r ? 1 : 0, 1);
        double pws = __shfl_up_sync(0xffffffffu, ws.s, 1);
        if (lane < 8) {
            warp_r[lane] = (lane == 0) ? 0 : pwr;
            warp_s[lane] = (lane == 0) ? 0.0 : pws;
        }
    }
    __syncthreads();

    SegVal thr_excl = seg_op_fwd(SegVal{warp_r[warp_id] != 0, warp_s[warp_id]}, lane_excl);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = tile_start + tid * 4 + i;
        if (t < N) {
            SegVal out_i = seg_op_fwd(thr_excl, v[i]);
            LOG_PREF_OUT[b_off + t] = out_i.s;
        }
    }
}

__global__ void pointer_logprefix_v4_fwd_scan_tiles_kernel(
    const uint8_t* __restrict__ TILE_R,
    const double* __restrict__ TILE_S,
    double* __restrict__ TILE_EXCL_S,
    int num_tiles
) {
    __shared__ int warp_r[8];
    __shared__ double warp_s[8];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t b_off = static_cast<int64_t>(b) * num_tiles;

    SegVal v_excl[4];
    SegVal acc = SegVal{false, 0.0};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid * 4 + i;
        v_excl[i] = acc;
        if (idx < num_tiles) {
            acc = seg_op_fwd(acc, SegVal{TILE_R[b_off + idx] != 0, TILE_S[b_off + idx]});
        }
    }

    SegVal cur = acc;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int pr = __shfl_up_sync(0xffffffffu, cur.r ? 1 : 0, off);
        double ps = __shfl_up_sync(0xffffffffu, cur.s, off);
        if (lane >= off) cur = seg_op_fwd(SegVal{pr != 0, ps}, cur);
    }
    int prev_r = __shfl_up_sync(0xffffffffu, cur.r ? 1 : 0, 1);
    double prev_s = __shfl_up_sync(0xffffffffu, cur.s, 1);
    SegVal lane_excl = (lane == 0) ? SegVal{false, 0.0} : SegVal{prev_r != 0, prev_s};

    if (lane == 31) {
        warp_r[warp_id] = cur.r ? 1 : 0;
        warp_s[warp_id] = cur.s;
    }
    __syncthreads();

    if (warp_id == 0) {
        SegVal wt = (lane < 8) ? SegVal{warp_r[lane] != 0, warp_s[lane]} : SegVal{false, 0.0};
        SegVal ws = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int pr = __shfl_up_sync(0xffffffffu, ws.r ? 1 : 0, off);
            double ps = __shfl_up_sync(0xffffffffu, ws.s, off);
            if (lane >= off) ws = seg_op_fwd(SegVal{pr != 0, ps}, ws);
        }
        int pwr = __shfl_up_sync(0xffffffffu, ws.r ? 1 : 0, 1);
        double pws = __shfl_up_sync(0xffffffffu, ws.s, 1);
        if (lane < 8) {
            warp_r[lane] = (lane == 0) ? 0 : pwr;
            warp_s[lane] = (lane == 0) ? 0.0 : pws;
        }
    }
    __syncthreads();

    SegVal thr_excl = seg_op_fwd(SegVal{warp_r[warp_id] != 0, warp_s[warp_id]}, lane_excl);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid * 4 + i;
        if (idx < num_tiles) {
            SegVal ex_i = seg_op_fwd(thr_excl, v_excl[i]);
            TILE_EXCL_S[b_off + idx] = ex_i.s;
        }
    }
}

__global__ void pointer_logprefix_v4_fwd_apply_carry_kernel(
    double* __restrict__ LOG_PREF_IO,
    const double* __restrict__ TILE_EXCL_S,
    const int* __restrict__ TILE_FIRST_RESET,
    int N, int num_tiles
) {
    const int b = blockIdx.x;
    const int tile = blockIdx.y;
    if (tile == 0) return;
    const int64_t toff = static_cast<int64_t>(b) * num_tiles + tile;
    const int first_r = TILE_FIRST_RESET[toff];
    if (first_r == 0) return;
    const double carry = TILE_EXCL_S[toff];
    const int tile_start = tile * 1024;
    const int tid = threadIdx.x;
    const int64_t b_off = static_cast<int64_t>(b) * N;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int loc = tid * 4 + i;
        int t = tile_start + loc;
        if (loc < first_r && t < N) {
            LOG_PREF_IO[b_off + t] = carry + LOG_PREF_IO[b_off + t];
        }
    }
}

template <bool MULTI_CTA>
__global__ void pointer_logprefix_v4_bwd_tile_kernel(
    const float* __restrict__ KEEP_IN,      // [B, N]
    const double* __restrict__ D_LP_IN,     // [B, N] FP64 (closes H1-R2!)
    const uint8_t* __restrict__ IS_LEX,     // [B, N]
    const int64_t* __restrict__ DOC_ID,     // [B, N]
    float* __restrict__ OUT_BUF,            // D_KEEP_LOGIT if !MULTI_CTA else unused
    double* __restrict__ D_LK_TMP_OUT,      // [B, N] FP64 if MULTI_CTA else nullptr
    uint8_t* __restrict__ TILE_R_OUT,       // [B, num_tiles] or nullptr
    double* __restrict__ TILE_S_OUT,        // [B, num_tiles] or nullptr
    int* __restrict__ TILE_LAST_END_OUT,    // [B, num_tiles] or nullptr
    int N, int num_tiles
) {
    __shared__ int warp_r[8];
    __shared__ double warp_s[8];
    __shared__ int warp_max_e[8];

    const int b = blockIdx.x;
    const int tile = MULTI_CTA ? blockIdx.y : 0;
    const int tile_start = tile * 1024;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t b_off = static_cast<int64_t>(b) * N;

    SegVal v[4];
    int last_e_loc = -1;
    SegVal acc = SegVal{false, 0.0};
    #pragma unroll
    for (int i = 3; i >= 0; --i) {
        int loc = tid * 4 + i;
        int t = tile_start + loc;
        if (t < N) {
            double dlp = D_LP_IN[b_off + t];
            bool is_end = (t == N - 1) || (DOC_ID[b_off + t] != DOC_ID[b_off + t + 1]);
            if (is_end && loc > last_e_loc) last_e_loc = loc;
            acc = seg_op_rev(SegVal{is_end, dlp}, acc);
        }
        v[i] = acc;
    }

    // Reverse inclusive seg_op_rev scan across 32 lanes (FP64, ZERO subtraction!)
    SegVal cur = acc;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int nr = __shfl_down_sync(0xffffffffu, cur.r ? 1 : 0, off);
        double ns = __shfl_down_sync(0xffffffffu, cur.s, off);
        if (lane + off < 32) cur = seg_op_rev(cur, SegVal{nr != 0, ns});
    }
    int next_r = __shfl_down_sync(0xffffffffu, cur.r ? 1 : 0, 1);
    double next_s = __shfl_down_sync(0xffffffffu, cur.s, 1);
    SegVal lane_excl = (lane == 31) ? SegVal{false, 0.0} : SegVal{next_r != 0, next_s};

    int w_max_e = MULTI_CTA ? warp_reduce_max_int(last_e_loc) : -1;
    if (lane == 0) {
        warp_r[warp_id] = cur.r ? 1 : 0;
        warp_s[warp_id] = cur.s;
        if constexpr (MULTI_CTA) warp_max_e[warp_id] = w_max_e;
    }
    __syncthreads();

    if (warp_id == 0) {
        SegVal wt = (lane < 8) ? SegVal{warp_r[lane] != 0, warp_s[lane]} : SegVal{false, 0.0};
        SegVal ws = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int nr = __shfl_down_sync(0xffffffffu, ws.r ? 1 : 0, off);
            double ns = __shfl_down_sync(0xffffffffu, ws.s, off);
            if (lane + off < 8) ws = seg_op_rev(ws, SegVal{nr != 0, ns});
        }
        if constexpr (MULTI_CTA) {
            if (lane == 0) {
                int64_t toff = static_cast<int64_t>(b) * num_tiles + tile;
                TILE_R_OUT[toff] = ws.r ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
                TILE_S_OUT[toff] = ws.s;
                int me = -1;
                #pragma unroll
                for (int w = 0; w < 8; ++w) me = max(me, warp_max_e[w]);
                TILE_LAST_END_OUT[toff] = me;
            }
        }
        int nwr = __shfl_down_sync(0xffffffffu, ws.r ? 1 : 0, 1);
        double nws = __shfl_down_sync(0xffffffffu, ws.s, 1);
        if (lane < 8) {
            warp_r[lane] = (lane == 7) ? 0 : nwr;
            warp_s[lane] = (lane == 7) ? 0.0 : nws;
        }
    }
    __syncthreads();

    SegVal thr_excl = seg_op_rev(lane_excl, SegVal{warp_r[warp_id] != 0, warp_s[warp_id]});
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = tile_start + tid * 4 + i;
        if (t < N) {
            SegVal out_i = seg_op_rev(v[i], thr_excl);
            if constexpr (MULTI_CTA) {
                D_LK_TMP_OUT[b_off + t] = out_i.s;
            } else {
                float kp = KEEP_IN[b_off + t];
                bool lex = (IS_LEX[b_off + t] != 0);
                OUT_BUF[b_off + t] = (lex && kp >= 1e-6f) ? static_cast<float>(out_i.s * static_cast<double>(1.0f - kp)) : 0.0f;
            }
        }
    }
}

__global__ void pointer_logprefix_v4_bwd_scan_tiles_kernel(
    const uint8_t* __restrict__ TILE_R,
    const double* __restrict__ TILE_S,
    double* __restrict__ TILE_EXCL_S,
    int num_tiles
) {
    __shared__ int warp_r[8];
    __shared__ double warp_s[8];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t b_off = static_cast<int64_t>(b) * num_tiles;

    SegVal v_excl[4];
    SegVal acc = SegVal{false, 0.0};
    #pragma unroll
    for (int i = 3; i >= 0; --i) {
        int idx = tid * 4 + i;
        v_excl[i] = acc;
        if (idx < num_tiles) {
            acc = seg_op_rev(SegVal{TILE_R[b_off + idx] != 0, TILE_S[b_off + idx]}, acc);
        }
    }

    SegVal cur = acc;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int nr = __shfl_down_sync(0xffffffffu, cur.r ? 1 : 0, off);
        double ns = __shfl_down_sync(0xffffffffu, cur.s, off);
        if (lane + off < 32) cur = seg_op_rev(cur, SegVal{nr != 0, ns});
    }
    int next_r = __shfl_down_sync(0xffffffffu, cur.r ? 1 : 0, 1);
    double next_s = __shfl_down_sync(0xffffffffu, cur.s, 1);
    SegVal lane_excl = (lane == 31) ? SegVal{false, 0.0} : SegVal{next_r != 0, next_s};

    if (lane == 0) {
        warp_r[warp_id] = cur.r ? 1 : 0;
        warp_s[warp_id] = cur.s;
    }
    __syncthreads();

    if (warp_id == 0) {
        SegVal wt = (lane < 8) ? SegVal{warp_r[lane] != 0, warp_s[lane]} : SegVal{false, 0.0};
        SegVal ws = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int nr = __shfl_down_sync(0xffffffffu, ws.r ? 1 : 0, off);
            double ns = __shfl_down_sync(0xffffffffu, ws.s, off);
            if (lane + off < 8) ws = seg_op_rev(ws, SegVal{nr != 0, ns});
        }
        int nwr = __shfl_down_sync(0xffffffffu, ws.r ? 1 : 0, 1);
        double nws = __shfl_down_sync(0xffffffffu, ws.s, 1);
        if (lane < 8) {
            warp_r[lane] = (lane == 7) ? 0 : nwr;
            warp_s[lane] = (lane == 7) ? 0.0 : nws;
        }
    }
    __syncthreads();

    SegVal thr_excl = seg_op_rev(lane_excl, SegVal{warp_r[warp_id] != 0, warp_s[warp_id]});
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid * 4 + i;
        if (idx < num_tiles) {
            SegVal ex_i = seg_op_rev(v_excl[i], thr_excl);
            TILE_EXCL_S[b_off + idx] = ex_i.s;
        }
    }
}

__global__ void pointer_logprefix_v4_bwd_apply_carry_kernel(
    const float* __restrict__ KEEP_IN,
    const uint8_t* __restrict__ IS_LEX,
    const double* __restrict__ D_LK_TMP,
    const double* __restrict__ TILE_EXCL_S,
    const int* __restrict__ TILE_LAST_END,
    float* __restrict__ D_KEEP_LOGIT_OUT,
    int N, int num_tiles
) {
    const int b = blockIdx.x;
    const int tile = blockIdx.y;
    const int64_t toff = static_cast<int64_t>(b) * num_tiles + tile;
    const int last_e = TILE_LAST_END[toff];
    const double carry = (tile + 1 < num_tiles) ? TILE_EXCL_S[toff] : 0.0;
    const int tile_start = tile * 1024;
    const int tid = threadIdx.x;
    const int64_t b_off = static_cast<int64_t>(b) * N;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int loc = tid * 4 + i;
        int t = tile_start + loc;
        if (t < N) {
            double dlk = D_LK_TMP[b_off + t];
            if (loc > last_e) dlk += carry;
            float kp = KEEP_IN[b_off + t];
            bool lex = (IS_LEX[b_off + t] != 0);
            D_KEEP_LOGIT_OUT[b_off + t] = (lex && kp >= 1e-6f) ? static_cast<float>(dlk * static_cast<double>(1.0f - kp)) : 0.0f;
        }
    }
}

// ============================================================================
// MODULE 2: Protected & Document-Reset Delta Gates Activation V4
// Exact Lean `protectedEffectiveGates` + `segmentedLagBeta`:
//   - Pre-read doc reset (t > 0 && doc[t] != doc[t-1]) sets a=0 (STRICT precedence!)
//   - Protected heads (h < n_prot && !is_lex[t]) hold exact (a=1, beta=0)
//   - Segmented lag-1 sets beta=0 at t == 0 OR doc_start
// ============================================================================

__global__ void delta_gates_act_v4_fwd_kernel(
    const float* __restrict__ RAW,      // [B, N, 2 * H]
    const uint8_t* __restrict__ IS_LEX, // [B, N]
    const int64_t* __restrict__ DOC_ID, // [B, N]
    float* __restrict__ A_OUT,          // [B, H, N]
    float* __restrict__ BETA_OUT,       // [B, H, N]
    int B_sz, int H, int N, float cap, float beta_max,
    int n_protected_heads, bool delta_lag_keys
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B_sz) * H * N;
    if (idx >= total) return;
    int t = static_cast<int>(idx % N);
    int bh = static_cast<int>(idx / N);
    int b = bh / H;
    int h = bh % H;
    int64_t bn_t = static_cast<int64_t>(b) * N + t;
    int64_t in_off = bn_t * (2 * H);

    bool is_doc_start = (t > 0) && (DOC_ID[bn_t] != DOC_ID[bn_t - 1]);
    bool is_prot = (h < n_protected_heads) && (IS_LEX[bn_t] == 0);
    bool beta_zero = is_prot || (delta_lag_keys && (t == 0 || is_doc_start));

    float ar = RAW[in_off + h];
    float br = RAW[in_off + H + h];
    A_OUT[idx] = is_doc_start ? 0.0f : (is_prot ? 1.0f : (cap * fast_sigmoid(ar)));
    BETA_OUT[idx] = beta_zero ? 0.0f : (beta_max * fast_sigmoid(br));
}

__global__ void delta_gates_act_v4_bwd_kernel(
    const float* __restrict__ RAW,
    const uint8_t* __restrict__ IS_LEX,
    const int64_t* __restrict__ DOC_ID,
    const float* __restrict__ DA_IN,
    const float* __restrict__ DB_IN,
    float* __restrict__ DRAW_OUT,
    int B_sz, int H, int N, float cap, float beta_max,
    int n_protected_heads, bool delta_lag_keys
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B_sz) * H * N;
    if (idx >= total) return;
    int t = static_cast<int>(idx % N);
    int bh = static_cast<int>(idx / N);
    int b = bh / H;
    int h = bh % H;
    int64_t bn_t = static_cast<int64_t>(b) * N + t;
    int64_t in_off = bn_t * (2 * H);

    bool is_doc_start = (t > 0) && (DOC_ID[bn_t] != DOC_ID[bn_t - 1]);
    bool is_prot = (h < n_protected_heads) && (IS_LEX[bn_t] == 0);
    bool beta_zero = is_prot || (delta_lag_keys && (t == 0 || is_doc_start));

    float sa = fast_sigmoid(RAW[in_off + h]);
    float sb = fast_sigmoid(RAW[in_off + H + h]);
    DRAW_OUT[in_off + h] = (is_doc_start || is_prot) ? 0.0f : (DA_IN[idx] * cap * sa * (1.0f - sa));
    DRAW_OUT[in_off + H + h] = beta_zero ? 0.0f : (DB_IN[idx] * beta_max * sb * (1.0f - sb));
}

// ============================================================================
// MODULE 3: Document-Safe Mixer Pre V4 (ShortConv WITH biases + RoPE + Pre-Read Q Reset + Segmented Lag-1 K)
// ============================================================================

template <typename T, int D>
__global__ void mixer_pre_v4_fwd_kernel(
    const T* __restrict__ QKV,          // [B, N, 3 * H * D]
    const float* __restrict__ V0,       // [B, N, H * D] FP32 (closes M4 mixed-dtype rounding!) or nullptr
    const float* __restrict__ V0_LOGIT, // [H] or nullptr
    const float* __restrict__ COS,      // [max_len, D/2]
    const float* __restrict__ SIN,      // [max_len, D/2]
    const int64_t* __restrict__ DOC_ID, // [B, N]
    const float* __restrict__ Q_WA, const float* __restrict__ Q_BA,
    const float* __restrict__ Q_WB, const float* __restrict__ Q_BB,
    const float* __restrict__ Q_WC, const float* __restrict__ Q_BC,
    const float* __restrict__ Q_M2, const float* __restrict__ Q_M3,
    const float* __restrict__ K_WA, const float* __restrict__ K_BA,
    const float* __restrict__ K_WB, const float* __restrict__ K_BB,
    const float* __restrict__ K_WC, const float* __restrict__ K_BC,
    const float* __restrict__ K_M2, const float* __restrict__ K_M3,
    const float* __restrict__ V_W,  const float* __restrict__ V_B,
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
    constexpr int ROWS_PER_STEP = 256 / D;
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
    const int64_t b_n = static_cast<int64_t>(b_idx) * N;

    __shared__ float tile_x[TILE_T + 3][DP];
    __shared__ int64_t doc_s[TILE_T + 4];
    __shared__ float red_s[ROWS_PER_STEP][2];

    if (tid < TILE_T + 4) {
        int t = t0 - 3 + tid;
        doc_s[tid] = (t >= 0 && t < N) ? DOC_ID[b_n + t] : -1LL;
    }
    __syncthreads();

    // ---- PASS 1: Q ----
    {
        for (int idx = tid; idx < (TILE_T + 3) * D; idx += 256) {
            int r = idx / D;
            int cc = idx % D;
            int t = t0 - 3 + r;
            tile_x[r][cc] = (t >= 0 && t < N)
                ? to_f32<T>(QKV[b_qkv + static_cast<int64_t>(t) * (3 * dim) + h_idx * D + cc])
                : 0.0f;
        }
        __syncthreads();

        const float wa0 = Q_WA[ch * 4 + 0], wa1 = Q_WA[ch * 4 + 1], wa2 = Q_WA[ch * 4 + 2], wa3 = Q_WA[ch * 4 + 3];
        const float wb0 = Q_WB[ch * 4 + 0], wb1 = Q_WB[ch * 4 + 1], wb2 = Q_WB[ch * 4 + 2], wb3 = Q_WB[ch * 4 + 3];
        const float wc0 = Q_WC[ch * 4 + 0], wc1 = Q_WC[ch * 4 + 1], wc2 = Q_WC[ch * 4 + 2], wc3 = Q_WC[ch * 4 + 3];
        const float ba = Q_BA[ch], bb = Q_BB[ch], bc = Q_BC[ch];
        const float m2 = Q_M2[ch], m3 = Q_M3[ch];

        for (int step = 0; step < TILE_T; step += ROWS_PER_STEP) {
            int tr = step + r_loc;
            int t = t0 + tr;
            int64_t dt = doc_s[tr + 3];
            float x0 = (t >= 3 && doc_s[tr + 0] == dt) ? tile_x[tr + 0][c] : 0.0f;
            float x1 = (t >= 2 && doc_s[tr + 1] == dt) ? tile_x[tr + 1][c] : 0.0f;
            float x2 = (t >= 1 && doc_s[tr + 2] == dt) ? tile_x[tr + 2][c] : 0.0f;
            float x3 = tile_x[tr + 3][c];

            float pair_x = __shfl_xor_sync(0xffffffffu, x3, 1);
            if (t < N) {
                int half_c = c >> 1;
                float cc = COS[static_cast<int64_t>(t) * (D / 2) + half_c];
                float ss = SIN[static_cast<int64_t>(t) * (D / 2) + half_c];
                float rot = ((c & 1) == 0) ? (x3 * cc - pair_x * ss) : (pair_x * ss + x3 * cc);
                Q_WIN[bh_nd + static_cast<int64_t>(t) * D + c] = rot;
            }

            // Match eager ShortConv tap accumulation order: cur -> bias -> lag1 -> lag2 -> lag3 (closes M3!)
            float a = (((wa3 * x3 + ba) + wa2 * x2) + wa1 * x1) + wa0 * x0;
            float b = tanhf((((wb3 * x3 + bb) + wb2 * x2) + wb1 * x1) + wb0 * x0);
            float ct = tanhf((((wc3 * x3 + bc) + wc2 * x2) + wc1 * x1) + wc0 * x0);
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
                bool is_doc_start = (t > 0) && (dt != doc_s[tr + 2]);
                float inv_n = 1.0f / fmaxf(sqrtf(sum_sq), 1e-6f);
                Q_DELTA[bh_nd + static_cast<int64_t>(t) * D + c] = is_doc_start ? 0.0f : (y * inv_n);
            }
        }
        __syncthreads();
    }

    // ---- PASS 2: K ----
    {
        for (int idx = tid; idx < (TILE_T + 3) * D; idx += 256) {
            int r = idx / D;
            int cc = idx % D;
            int t = t0 - 3 + r;
            tile_x[r][cc] = (t >= 0 && t < N)
                ? to_f32<T>(QKV[b_qkv + static_cast<int64_t>(t) * (3 * dim) + dim + h_idx * D + cc])
                : 0.0f;
        }
        __syncthreads();

        const float wa0 = K_WA[ch * 4 + 0], wa1 = K_WA[ch * 4 + 1], wa2 = K_WA[ch * 4 + 2], wa3 = K_WA[ch * 4 + 3];
        const float wb0 = K_WB[ch * 4 + 0], wb1 = K_WB[ch * 4 + 1], wb2 = K_WB[ch * 4 + 2], wb3 = K_WB[ch * 4 + 3];
        const float wc0 = K_WC[ch * 4 + 0], wc1 = K_WC[ch * 4 + 1], wc2 = K_WC[ch * 4 + 2], wc3 = K_WC[ch * 4 + 3];
        const float ba = K_BA[ch], bb = K_BB[ch], bc = K_BC[ch];
        const float m2 = K_M2[ch], m3 = K_M3[ch];

        for (int step = 0; step < TILE_T; step += ROWS_PER_STEP) {
            int tr = step + r_loc;
            int t = t0 + tr;
            int64_t dt = doc_s[tr + 3];
            float x0 = (t >= 3 && doc_s[tr + 0] == dt) ? tile_x[tr + 0][c] : 0.0f;
            float x1 = (t >= 2 && doc_s[tr + 1] == dt) ? tile_x[tr + 1][c] : 0.0f;
            float x2 = (t >= 1 && doc_s[tr + 2] == dt) ? tile_x[tr + 2][c] : 0.0f;
            float x3 = tile_x[tr + 3][c];

            float pair_x = __shfl_xor_sync(0xffffffffu, x3, 1);
            if (t < N) {
                int half_c = c >> 1;
                float cc = COS[static_cast<int64_t>(t) * (D / 2) + half_c];
                float ss = SIN[static_cast<int64_t>(t) * (D / 2) + half_c];
                float rot = ((c & 1) == 0) ? (x3 * cc - pair_x * ss) : (pair_x * ss + x3 * cc);
                K_WIN[bh_nd + static_cast<int64_t>(t) * D + c] = rot;
            }

            // Match eager ShortConv tap accumulation order: cur -> bias -> lag1 -> lag2 -> lag3 (closes M3!)
            float a = (((wa3 * x3 + ba) + wa2 * x2) + wa1 * x1) + wa0 * x0;
            float b = tanhf((((wb3 * x3 + bb) + wb2 * x2) + wb1 * x1) + wb0 * x0);
            float ct = tanhf((((wc3 * x3 + bc) + wc2 * x2) + wc1 * x1) + wc0 * x0);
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
                    bool is_doc_start = (t > 0) && (dt != doc_s[tr + 2]);
                    if (t == 0 || is_doc_start) {
                        K_DELTA[bh_nd + static_cast<int64_t>(t) * D + c] = 0.0f;
                    }
                    if (t + 1 < N && doc_s[tr + 4] == dt) {
                        K_DELTA[bh_nd + static_cast<int64_t>(t + 1) * D + c] = kn;
                    }
                } else {
                    K_DELTA[bh_nd + static_cast<int64_t>(t) * D + c] = kn;
                }
            }
        }
        __syncthreads();
    }

    // ---- PASS 3: V ----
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
                    float v0v = V0[b_v0 + static_cast<int64_t>(t) * dim + h_idx * D + cc];
                    val = to_f32<T>(from_f32<T>((1.0f - lam) * vr + lam * v0v));
                } else {
                    val = vr;
                }
            }
            tile_x[r][cc] = val;
        }
        __syncthreads();

        const float wv0 = V_W[ch * 4 + 0], wv1 = V_W[ch * 4 + 1], wv2 = V_W[ch * 4 + 2], wv3 = V_W[ch * 4 + 3];
        const float bv = V_B[ch];
        const float inv_d = 1.0f / static_cast<float>(D);

        for (int step = 0; step < TILE_T; step += ROWS_PER_STEP) {
            int tr = step + r_loc;
            int t = t0 + tr;
            int64_t dt = doc_s[tr + 3];
            float x0 = (t >= 3 && doc_s[tr + 0] == dt) ? tile_x[tr + 0][c] : 0.0f;
            float x1 = (t >= 2 && doc_s[tr + 1] == dt) ? tile_x[tr + 1][c] : 0.0f;
            float x2 = (t >= 1 && doc_s[tr + 2] == dt) ? tile_x[tr + 2][c] : 0.0f;
            float x3 = tile_x[tr + 3][c];
            if (t < N) {
                V_WIN[bh_nd + static_cast<int64_t>(t) * D + c] = x3;
            }
            float y = (t < N) ? ((((wv3 * x3 + bv) + wv2 * x2) + wv1 * x1) + wv0 * x0) : 0.0f;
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

template <typename T, int D>
__global__ void __launch_bounds__(256, 2)
mixer_pre_v4_bwd_kernel(
    const T* __restrict__ QKV,
    const float* __restrict__ V0,
    const float* __restrict__ V0_LOGIT,
    const float* __restrict__ COS,
    const float* __restrict__ SIN,
    const int64_t* __restrict__ DOC_ID,
    const float* __restrict__ Q_WA, const float* __restrict__ Q_BA,
    const float* __restrict__ Q_WB, const float* __restrict__ Q_BB,
    const float* __restrict__ Q_WC, const float* __restrict__ Q_BC,
    const float* __restrict__ Q_M2, const float* __restrict__ Q_M3,
    const float* __restrict__ K_WA, const float* __restrict__ K_BA,
    const float* __restrict__ K_WB, const float* __restrict__ K_BB,
    const float* __restrict__ K_WC, const float* __restrict__ K_BC,
    const float* __restrict__ K_M2, const float* __restrict__ K_M3,
    const float* __restrict__ V_W,  const float* __restrict__ V_B,
    const float* __restrict__ DQ_WIN,
    const float* __restrict__ DK_WIN,
    const float* __restrict__ DV_WIN,
    const float* __restrict__ DQ_DELTA,
    const float* __restrict__ DK_DELTA,
    const float* __restrict__ DV_DELTA,
    T* __restrict__ DQKV_OUT,
    float* __restrict__ DV0_OUT,
    float* __restrict__ DV0_LOGIT_OUT,
    float* __restrict__ DQ_WA, float* __restrict__ DQ_BA,
    float* __restrict__ DQ_WB, float* __restrict__ DQ_BB,
    float* __restrict__ DQ_WC, float* __restrict__ DQ_BC,
    float* __restrict__ DQ_M2, float* __restrict__ DQ_M3,
    float* __restrict__ DK_WA, float* __restrict__ DK_BA,
    float* __restrict__ DK_WB, float* __restrict__ DK_BB,
    float* __restrict__ DK_WC, float* __restrict__ DK_BC,
    float* __restrict__ DK_M2, float* __restrict__ DK_M3,
    float* __restrict__ DV_W,  float* __restrict__ DV_B,
    int B_sz, int H, int N, bool has_v0, bool delta_lag_keys
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    constexpr int TILE_T = 24;
    constexpr int DP = D + 1;
    constexpr int ROWS_PER_STEP = 256 / D;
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
    const int64_t b_n = static_cast<int64_t>(b_idx) * N;

    __shared__ float x_s[TILE_T + 6][DP];
    __shared__ float dya_s[TILE_T + 3][DP];
    __shared__ float dyb_s[TILE_T + 3][DP];
    __shared__ float dyc_s[TILE_T + 3][DP];
    __shared__ int64_t doc_s[TILE_T + 7];  // covers t0-3 .. t0+TILE_T+3 (incl u+1 for u=t0+TILE_T+2!)
    __shared__ float red_s[ROWS_PER_STEP][4];
    __shared__ float p_red[ROWS_PER_STEP][DP];

    if (tid < TILE_T + 7) {
        int t = t0 - 3 + tid;
        doc_s[tid] = (t >= 0 && t < N) ? DOC_ID[b_n + t] : -1LL;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const bool is_k = (pass == 1);
        const int qkv_slice = is_k ? dim : 0;
        const float* WA = is_k ? K_WA : Q_WA;
        const float* BA = is_k ? K_BA : Q_BA;
        const float* WB = is_k ? K_WB : Q_WB;
        const float* BB = is_k ? K_BB : Q_BB;
        const float* WC = is_k ? K_WC : Q_WC;
        const float* BC = is_k ? K_BC : Q_BC;
        const float* M2 = is_k ? K_M2 : Q_M2;
        const float* M3 = is_k ? K_M3 : Q_M3;
        const float* DWIN = is_k ? DK_WIN : DQ_WIN;
        const float* DDEL = is_k ? DK_DELTA : DQ_DELTA;
        float* DWA = is_k ? DK_WA : DQ_WA;
        float* DBA = is_k ? DK_BA : DQ_BA;
        float* DWB = is_k ? DK_WB : DQ_WB;
        float* DBB = is_k ? DK_BB : DQ_BB;
        float* DWC = is_k ? DK_WC : DQ_WC;
        float* DBC = is_k ? DK_BC : DQ_BC;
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
        const float ba = BA[ch], bb = BB[ch], bc = BC[ch];
        const float m2 = M2[ch], m3 = M3[ch];

        float dwa[4] = {0.f, 0.f, 0.f, 0.f};
        float dwb[4] = {0.f, 0.f, 0.f, 0.f};
        float dwc[4] = {0.f, 0.f, 0.f, 0.f};
        float dba = 0.0f, dbb = 0.0f, dbc = 0.0f;
        float dm2 = 0.0f, dm3 = 0.0f;

        for (int step = 0; step < TILE_T + 3; step += ROWS_PER_STEP) {
            int u_loc = step + r_loc;
            int u = t0 + u_loc;
            bool in_halo = (u_loc < TILE_T + 3);
            bool valid_u = in_halo && (u < N);

            float x0 = 0.f, x1 = 0.f, x2 = 0.f, x3 = 0.f;
            float a = 0.f, b = 0.f, ct = 0.f, y = 0.f;
            int64_t du = valid_u ? doc_s[u_loc + 3] : -1LL;
            if (valid_u) {
                x0 = (u >= 3 && doc_s[u_loc + 0] == du) ? x_s[u_loc + 0][c] : 0.0f;
                x1 = (u >= 2 && doc_s[u_loc + 1] == du) ? x_s[u_loc + 1][c] : 0.0f;
                x2 = (u >= 1 && doc_s[u_loc + 2] == du) ? x_s[u_loc + 2][c] : 0.0f;
                x3 = x_s[u_loc + 3][c];
                a = (((wa3 * x3 + ba) + wa2 * x2) + wa1 * x1) + wa0 * x0;
                b = tanhf((((wb3 * x3 + bb) + wb2 * x2) + wb1 * x1) + wb0 * x0);
                ct = tanhf((((wc3 * x3 + bc) + wc2 * x2) + wc1 * x1) + wc0 * x0);
                float ab = a * b;
                y = a + m2 * ab + m3 * (ab * ct);
            }
            float d_yn = 0.0f;
            if (valid_u) {
                if (is_k) {
                    if (delta_lag_keys) {
                        d_yn = (u + 1 < N && doc_s[u_loc + 4] == du)
                            ? DDEL[bh_nd + static_cast<int64_t>(u + 1) * D + c]
                            : 0.0f;
                    } else {
                        d_yn = DDEL[bh_nd + static_cast<int64_t>(u) * D + c];
                    }
                } else {
                    bool is_doc_start = (u > 0) && (du != doc_s[u_loc + 2]);
                    d_yn = is_doc_start ? 0.0f : DDEL[bh_nd + static_cast<int64_t>(u) * D + c];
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
                    if (r_norm >= 1e-6f) {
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
                        dba += da; dbb += db_pre; dbc += dc_pre;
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
                int64_t dt = doc_s[tr + 3];
                float m1 = (t + 1 < N && doc_s[tr + 4] == dt) ? 1.0f : 0.0f;
                float m2_d = (t + 2 < N && doc_s[tr + 5] == dt) ? 1.0f : 0.0f;
                float m3_d = (t + 3 < N && doc_s[tr + 6] == dt) ? 1.0f : 0.0f;
                float d_conv =
                    wa3 * dya_s[tr + 0][c] + m1 * wa2 * dya_s[tr + 1][c] + m2_d * wa1 * dya_s[tr + 2][c] + m3_d * wa0 * dya_s[tr + 3][c] +
                    wb3 * dyb_s[tr + 0][c] + m1 * wb2 * dyb_s[tr + 1][c] + m2_d * wb1 * dyb_s[tr + 2][c] + m3_d * wb0 * dyb_s[tr + 3][c] +
                    wc3 * dyc_s[tr + 0][c] + m1 * wc2 * dyc_s[tr + 1][c] + m2_d * wc1 * dyc_s[tr + 2][c] + m3_d * wc0 * dyc_s[tr + 3][c];
                DQKV_OUT[b_qkv + static_cast<int64_t>(t) * (3 * dim) + qkv_slice + h_idx * D + c] =
                    from_f32<T>(d_rope + d_conv);
            }
        }
        __syncthreads();

        if constexpr (ROWS_PER_STEP <= 4) {
            #pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
                dya_s[tap * 4 + r_loc][c] = dwa[tap];
                dyb_s[tap * 4 + r_loc][c] = dwb[tap];
                dyc_s[tap * 4 + r_loc][c] = dwc[tap];
            }
            x_s[0 + r_loc][c] = dm2;
            x_s[4 + r_loc][c] = dm3;
            x_s[8 + r_loc][c] = dba;
            x_s[12 + r_loc][c] = dbb;
            x_s[16 + r_loc][c] = dbc;
            __syncthreads();
            if (r_loc == 0) {
                float sm2 = 0.0f, sm3 = 0.0f, sba = 0.0f, sbb = 0.0f, sbc = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    sm2 += x_s[r][c]; sm3 += x_s[4 + r][c];
                    sba += x_s[8 + r][c]; sbb += x_s[12 + r][c]; sbc += x_s[16 + r][c];
                }
                atomicAdd(DM2 + ch, sm2); atomicAdd(DM3 + ch, sm3);
                atomicAdd(DBA + ch, sba); atomicAdd(DBB + ch, sbb); atomicAdd(DBC + ch, sbc);
            } else {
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
            reduce_add_ch(dm2, DM2 + ch); reduce_add_ch(dm3, DM3 + ch);
            reduce_add_ch(dba, DBA + ch); reduce_add_ch(dbb, DBB + ch); reduce_add_ch(dbc, DBC + ch);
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
                    float v0v = V0[b_v0 + static_cast<int64_t>(t) * dim + h_idx * D + cc];
                    val = to_f32<T>(from_f32<T>((1.0f - lam) * vr + lam * v0v));
                } else {
                    val = vr;
                }
            }
            x_s[r][cc] = val;
        }
        __syncthreads();

        const float wv0 = V_W[ch * 4 + 0], wv1 = V_W[ch * 4 + 1], wv2 = V_W[ch * 4 + 2], wv3 = V_W[ch * 4 + 3];
        const float bv = V_B[ch];
        const float inv_d = 1.0f / static_cast<float>(D);
        float dwv[4] = {0.f, 0.f, 0.f, 0.f};
        float dbv = 0.0f;

        for (int step = 0; step < TILE_T + 3; step += ROWS_PER_STEP) {
            int u_loc = step + r_loc;
            int u = t0 + u_loc;
            bool in_halo = (u_loc < TILE_T + 3);
            bool valid_u = in_halo && (u < N);

            float x0 = 0.f, x1 = 0.f, x2 = 0.f, x3 = 0.f, y = 0.f, d_vh = 0.f;
            if (valid_u) {
                int64_t du = doc_s[u_loc + 3];
                x0 = (u >= 3 && doc_s[u_loc + 0] == du) ? x_s[u_loc + 0][c] : 0.0f;
                x1 = (u >= 2 && doc_s[u_loc + 1] == du) ? x_s[u_loc + 1][c] : 0.0f;
                x2 = (u >= 1 && doc_s[u_loc + 2] == du) ? x_s[u_loc + 2][c] : 0.0f;
                x3 = x_s[u_loc + 3][c];
                y = (((wv3 * x3 + bv) + wv2 * x2) + wv1 * x1) + wv0 * x0;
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
                        dbv += dy;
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
                int64_t dt = doc_s[tr + 3];
                float m1 = (t + 1 < N && doc_s[tr + 4] == dt) ? 1.0f : 0.0f;
                float m2_d = (t + 2 < N && doc_s[tr + 5] == dt) ? 1.0f : 0.0f;
                float m3_d = (t + 3 < N && doc_s[tr + 6] == dt) ? 1.0f : 0.0f;
                float d_eff = DV_WIN[bh_nd + static_cast<int64_t>(t) * D + c] +
                    wv3 * dya_s[tr + 0][c] + m1 * wv2 * dya_s[tr + 1][c] +
                    m2_d * wv1 * dya_s[tr + 2][c] + m3_d * wv0 * dya_s[tr + 3][c];
                int64_t qkv_v_off = b_qkv + static_cast<int64_t>(t) * (3 * dim) + 2 * dim + h_idx * D + c;
                if (has_v0) {
                    int64_t v0_off = b_v0 + static_cast<int64_t>(t) * dim + h_idx * D + c;
                    float vr = to_f32<T>(QKV[qkv_v_off]);
                    float v0v = V0[v0_off];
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
            x_s[0 + r_loc][c] = dbv;
            __syncthreads();
            float s = dya_s[r_loc * 4 + 0][c] + dya_s[r_loc * 4 + 1][c] +
                      dya_s[r_loc * 4 + 2][c] + dya_s[r_loc * 4 + 3][c];
            atomicAdd(DV_W + ch * 4 + r_loc, s);
            if (r_loc == 0) {
                float sbv = x_s[0][c] + x_s[1][c] + x_s[2][c] + x_s[3][c];
                atomicAdd(DV_B + ch, sbv);
            }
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
            reduce_add_ch(dbv, DV_B + ch);
            #pragma unroll
            for (int tap = 0; tap < 4; ++tap) reduce_add_ch(dwv[tap], DV_W + ch * 4 + tap);
        }
        if (has_v0) {
            float ws = warp_reduce_sum(d_logit_acc);
            if (lane == 0) atomicAdd(DV0_LOGIT_OUT + h_idx, ws);
        }
    }
}

// ============================================================================
// MODULE 4: Document & Completed-Event Masked 8-Thread Sub-Warp float4 Window V4
// Exact Lean `docMaskedWindow_local`: DOC_ID[j] == DOC_ID[t] && EVENT_ID[j] <= EVENT_ID[t]
// Uniform across all 8 threads of each sub-warp -> 0 warp divergence, LDG.128/STG.128, 2 CTAs/SM!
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
window_v4_event_fwd_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ NULL_K,
    const int64_t* __restrict__ DOC_ID,    // [B, N]
    const int64_t* __restrict__ EVENT_ID,  // [B, N]
    float* __restrict__ OUT,
    float* __restrict__ ROW_MAX,
    float* __restrict__ INV_SUM,
    int H, int N, int W, float scale_log2
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    constexpr int TILE_Q = 32;
    constexpr int NV4 = D / 32;
    constexpr int VEC_PER_ROW = D / 4;

    const float4* __restrict__ Q4 = reinterpret_cast<const float4*>(Q);
    const float4* __restrict__ K4 = reinterpret_cast<const float4*>(K);
    const float4* __restrict__ V4 = reinterpret_cast<const float4*>(V);
    const float4* __restrict__ NK4 = reinterpret_cast<const float4*>(NULL_K);
    float4* __restrict__ OUT4 = reinterpret_cast<float4*>(OUT);

    const int bh = blockIdx.x;
    const int b_idx = bh / H;
    const int h_idx = bh % H;
    const int t0 = blockIdx.y * TILE_Q;
    const int tid = threadIdx.x;
    const int sub_id = tid >> 3;
    const int sub_lane = tid & 7;
    const unsigned sub_mask = 0xffu << (tid & 24);
    const int lane_c = sub_lane * 4;

    const int64_t bh_nd4 = static_cast<int64_t>(bh) * N * VEC_PER_ROW;
    const int64_t bh_n = static_cast<int64_t>(bh) * N;
    const int64_t b_n = static_cast<int64_t>(b_idx) * N;
    const int k_start = max(0, t0 - W + 1);
    const int k_end = min(N, t0 + TILE_Q);
    const int n_kv = k_end - k_start;

    __align__(16) __shared__ float K_s[KV_BUF][D];
    __align__(16) __shared__ float V_s[KV_BUF][D];
    __shared__ int64_t DOC_s[KV_BUF];
    __shared__ int64_t EV_s[KV_BUF];

    for (int idx = tid; idx < n_kv * VEC_PER_ROW; idx += 256) {
        int r = idx / VEC_PER_ROW;
        int c4 = idx % VEC_PER_ROW;
        int64_t off4 = bh_nd4 + static_cast<int64_t>(k_start + r) * VEC_PER_ROW + c4;
        *reinterpret_cast<float4*>(&K_s[r][c4 * 4]) = K4[off4];
        *reinterpret_cast<float4*>(&V_s[r][c4 * 4]) = V4[off4];
    }
    if (tid < n_kv) {
        DOC_s[tid] = DOC_ID[b_n + k_start + tid];
        EV_s[tid] = EVENT_ID[b_n + k_start + tid];
    }
    __syncthreads();

    const int t = t0 + sub_id;
    if (t >= N) return;

    const int64_t doc_t = DOC_s[t - k_start];
    const int64_t ev_t = EV_s[t - k_start];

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
        // 100% uniform across all 8 lanes of sub-warp!
        if (DOC_s[kl] != doc_t || EV_s[kl] > ev_t) continue;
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
window_v4_event_bwd_dq_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ NULL_K,
    const int64_t* __restrict__ DOC_ID,
    const int64_t* __restrict__ EVENT_ID,
    const float* __restrict__ OUT,
    const float* __restrict__ DO,
    const float* __restrict__ ROW_MAX,
    const float* __restrict__ INV_SUM,
    float* __restrict__ DQ,
    float* __restrict__ DELTA_OUT,
    float* __restrict__ DNULL_OUT,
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
    const int b_idx = bh / H;
    const int h_idx = bh % H;
    const int t0 = blockIdx.y * TILE_Q;
    const int tid = threadIdx.x;
    const int sub_id = tid >> 3;
    const int sub_lane = tid & 7;
    const unsigned sub_mask = 0xffu << (tid & 24);
    const int lane_c = sub_lane * 4;

    const int64_t bh_nd4 = static_cast<int64_t>(bh) * N * VEC_PER_ROW;
    const int64_t bh_n = static_cast<int64_t>(bh) * N;
    const int64_t b_n = static_cast<int64_t>(b_idx) * N;
    const int k_start = max(0, t0 - W + 1);
    const int k_end = min(N, t0 + TILE_Q);
    const int n_kv = k_end - k_start;

    __align__(16) __shared__ float K_s[KV_BUF][D];
    __align__(16) __shared__ float V_s[KV_BUF][D];
    __shared__ int64_t DOC_s[KV_BUF];
    __shared__ int64_t EV_s[KV_BUF];

    for (int idx = tid; idx < n_kv * VEC_PER_ROW; idx += 256) {
        int r = idx / VEC_PER_ROW;
        int c4 = idx % VEC_PER_ROW;
        int64_t off4 = bh_nd4 + static_cast<int64_t>(k_start + r) * VEC_PER_ROW + c4;
        *reinterpret_cast<float4*>(&K_s[r][c4 * 4]) = K4[off4];
        *reinterpret_cast<float4*>(&V_s[r][c4 * 4]) = V4[off4];
    }
    if (tid < n_kv) {
        DOC_s[tid] = DOC_ID[b_n + k_start + tid];
        EV_s[tid] = EVENT_ID[b_n + k_start + tid];
    }
    __syncthreads();

    float4 dnull[NV4];
    #pragma unroll
    for (int v4 = 0; v4 < NV4; ++v4) dnull[v4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int t = t0 + sub_id;
    if (t < N) {
        const int64_t doc_t = DOC_s[t - k_start];
        const int64_t ev_t = EV_s[t - k_start];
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
            if (DOC_s[kl] != doc_t || EV_s[kl] > ev_t) continue;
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
        for (int v4 = 0; v4 < NV4; ++v4) DQ4[t_off4 + v4 * 8] = dq[v4];
    }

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
window_v4_event_bwd_dkv_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const int64_t* __restrict__ DOC_ID,
    const int64_t* __restrict__ EVENT_ID,
    const float* __restrict__ DO,
    const float* __restrict__ ROW_MAX,
    const float* __restrict__ INV_SUM,
    const float* __restrict__ DELTA,
    float* __restrict__ DK,
    float* __restrict__ DV,
    int H, int N, int W, float scale, float scale_log2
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
    const int b_idx = bh / H;
    const int k0 = blockIdx.y * TILE_K;
    const int tid = threadIdx.x;
    const int sub_id = tid >> 3;
    const int sub_lane = tid & 7;
    const unsigned sub_mask = 0xffu << (tid & 24);
    const int lane_c = sub_lane * 4;

    const int64_t bh_nd4 = static_cast<int64_t>(bh) * N * VEC_PER_ROW;
    const int64_t bh_n = static_cast<int64_t>(bh) * N;
    const int64_t b_n = static_cast<int64_t>(b_idx) * N;
    const int q_end = min(N, k0 + TILE_K + W - 1);
    const int n_q = q_end - k0;

    __align__(16) __shared__ float Q_s[KV_BUF][D];
    __align__(16) __shared__ float DO_s[KV_BUF][D];
    __shared__ float M_s[KV_BUF];
    __shared__ float IS_s[KV_BUF];
    __shared__ float DEL_s[KV_BUF];
    __shared__ int64_t DOC_s[KV_BUF];
    __shared__ int64_t EV_s[KV_BUF];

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
        DOC_s[tid] = DOC_ID[b_n + k0 + tid];
        EV_s[tid] = EVENT_ID[b_n + k0 + tid];
    }
    __syncthreads();

    const int j = k0 + sub_id;
    if (j >= N) return;

    const int64_t doc_j = DOC_s[j - k0];
    const int64_t ev_j = EV_s[j - k0];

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
        // 100% uniform across all 8 lanes of sub-warp!
        if (DOC_s[ql] != doc_j || EV_s[ql] < ev_j) continue;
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
// MODULE 5: Post-Mixer + Typed Context-Guarded Pointer V4 (Arbitrary N <= 1,048,576)
// Exact Lean `typedContextValid`: IS_LEX[q_ctx] && IS_LEX[s_ctx] && DOC[q_ctx] == DOC[t] == DOC[s_ctx]
// ============================================================================

__device__ __forceinline__ bool check_typed_slot_valid(
    int64_t r, int t, int N, int64_t b_n, int64_t cur_doc,
    const uint8_t* __restrict__ IS_LEX, const int64_t* __restrict__ DOC_ID,
    int& slot_out, int& mlen_out
) {
    if (r < 0 || IS_LEX[b_n + t] == 0) {
        slot_out = -1;
        mlen_out = 0;
        return false;
    }
    // Validate full 64-bit match length BEFORE narrowing to int (closes M3!)
    int64_t raw_m64 = r >> 20;
    if (raw_m64 < 1LL || raw_m64 > 3LL) {
        slot_out = -1;
        mlen_out = 0;
        return false;
    }
    int raw_s = static_cast<int>(r & 0xFFFFFLL);
    int raw_m = static_cast<int>(raw_m64);
    bool ok = (raw_s >= 0) && (raw_s < t) && (raw_s < N)
        && (IS_LEX[b_n + raw_s] != 0) && (DOC_ID[b_n + raw_s] == cur_doc);
    slot_out = ok ? raw_s : -1;
    mlen_out = ok ? raw_m : 0;
    return ok;
}

__device__ __forceinline__ bool clamp_neg30_zero_pass(double diff) {
    return (diff >= -30.0) && (diff <= 0.0);
}

__device__ __forceinline__ bool check_typed_ctx_valid(
    bool valid, int q_ctx, int s_ctx, int N, int64_t b_n, int64_t cur_doc,
    const uint8_t* __restrict__ IS_LEX, const int64_t* __restrict__ DOC_ID
) {
    return valid
        && (q_ctx >= 0) && (q_ctx < N) && (s_ctx >= 0) && (s_ctx < N)
        && (IS_LEX[b_n + q_ctx] != 0) && (IS_LEX[b_n + s_ctx] != 0)
        && (DOC_ID[b_n + q_ctx] == cur_doc) && (DOC_ID[b_n + s_ctx] == cur_doc);
}

template <typename X_T, int D_HEAD, bool HAS_POINTER, bool SAVE_BWD>
__global__ void mixer_post_pointer_v4_fwd_kernel(
    const X_T* __restrict__ X_NORM,
    const float* __restrict__ WINDOW,
    const float* __restrict__ DELTA,
    const float* __restrict__ DNORM_W,
    const float* __restrict__ DGATE_VAL,
    const int64_t* __restrict__ ROUTE,
    const uint8_t* __restrict__ IS_LEX,
    const int64_t* __restrict__ DOC_ID,
    const float* __restrict__ READ_TERM,
    const float* __restrict__ BIAS_TABLE,
    const double* __restrict__ LOG_PREF,
    X_T* __restrict__ MIXED_OUT,
    float* __restrict__ DINV_RMS_SAVE,
    float* __restrict__ PTR_W_SAVE,
    float* __restrict__ PTR_PI_SAVE,
    float* __restrict__ PTR_ERASE_SAVE,
    int H, int N
) {
    static_assert(D_HEAD == 32 || D_HEAD == 64, "D_HEAD must be 32 or 64");
    constexpr int R_LANES = D_HEAD / 32;

    // Grid X = token tiles (supports N up to 1,048,576 without exceeding 65,535 grid.y limit — closes H1!)
    const int b = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp_id;
    if (t >= N) return;

    const int dim = H * D_HEAD;
    const int64_t b_nd = static_cast<int64_t>(b) * N * dim;
    const int64_t bt_d = b_nd + static_cast<int64_t>(t) * dim;
    const int64_t b_n = static_cast<int64_t>(b) * N;

    bool valid0 = false, valid1 = false;
    int slot0 = -1, slot1 = -1;
    float w0 = 0.0f, w1 = 0.0f;
    if constexpr (HAS_POINTER) {
        const int64_t cur_doc = DOC_ID[b_n + t];
        const int64_t r0 = ROUTE[(b_n + t) * 2 + 0];
        const int64_t r1 = ROUTE[(b_n + t) * 2 + 1];
        int m0 = 0, m1 = 0;
        valid0 = check_typed_slot_valid(r0, t, N, b_n, cur_doc, IS_LEX, DOC_ID, slot0, m0);
        valid1 = check_typed_slot_valid(r1, t, N, b_n, cur_doc, IS_LEX, DOC_ID, slot1, m1);
        const int c_idx = (valid0 && valid1) ? 1 : 0;
        const int m_idx0 = max(0, min(2, m0 - 1));
        const int m_idx1 = max(0, min(2, m1 - 1));
        const int q_ctx0 = t - m0, s_ctx0 = slot0 - 1 - m0;
        const int q_ctx1 = t - m1, s_ctx1 = slot1 - 1 - m1;
        const bool cv0 = check_typed_ctx_valid(valid0, q_ctx0, s_ctx0, N, b_n, cur_doc, IS_LEX, DOC_ID);
        const bool cv1 = check_typed_ctx_valid(valid1, q_ctx1, s_ctx1, N, b_n, cur_doc, IS_LEX, DOC_ID);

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

        double lp_t = LOG_PREF[b_n + t];
        float er0 = valid0 ? expf(static_cast<float>(fmin(0.0, fmax(-30.0, lp_t - LOG_PREF[b_n + slot0])))) : 0.0f;
        float er1 = valid1 ? expf(static_cast<float>(fmin(0.0, fmax(-30.0, lp_t - LOG_PREF[b_n + slot1])))) : 0.0f;
        w0 = pi0 * er0;
        w1 = pi1 * er1;

        if constexpr (SAVE_BWD) {
            if (lane == 0) {
                int64_t o2 = (b_n + t) * 2;
                PTR_W_SAVE[o2 + 0] = w0;     PTR_W_SAVE[o2 + 1] = w1;
                PTR_PI_SAVE[o2 + 0] = pi0;   PTR_PI_SAVE[o2 + 1] = pi1;
                PTR_ERASE_SAVE[o2 + 0] = er0; PTR_ERASE_SAVE[o2 + 1] = er1;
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
            float d_normed = dv[r] * inv_rms * DNORM_W[c_all];
            float mix = __fmaf_rn(DGATE_VAL[bt_d + c_all], d_normed, WINDOW[bh_nd + c_h]);
            if constexpr (HAS_POINTER) {
                if (valid0) mix = __fmaf_rn(w0, to_f32<X_T>(X_NORM[b_nd + static_cast<int64_t>(slot0) * dim + c_all]), mix);
                if (valid1) mix = __fmaf_rn(w1, to_f32<X_T>(X_NORM[b_nd + static_cast<int64_t>(slot1) * dim + c_all]), mix);
            }
            MIXED_OUT[bt_d + c_all] = from_f32<X_T>(mix);
        }
    }
}

template <typename X_T, int D_HEAD, bool HAS_POINTER>
__global__ void mixer_post_pointer_v4_bwd_kernel(
    const X_T* __restrict__ X_NORM,
    const float* __restrict__ DELTA,
    const float* __restrict__ DNORM_W,
    const float* __restrict__ DGATE_VAL,
    const float* __restrict__ DINV_RMS,
    const int64_t* __restrict__ ROUTE,
    const uint8_t* __restrict__ IS_LEX,
    const int64_t* __restrict__ DOC_ID,
    const double* __restrict__ LOG_PREF,
    const float* __restrict__ PTR_W,
    const float* __restrict__ PTR_PI,
    const float* __restrict__ PTR_ERASE,
    const float* __restrict__ DMIXED_IN,
    float* __restrict__ DWINDOW_OUT,
    float* __restrict__ DDELTA_OUT,
    float* __restrict__ DDNORM_W_OUT,
    float* __restrict__ DDGATE_VAL_OUT,
    float* __restrict__ DX_OUT,
    float* __restrict__ DREAD_OUT,
    float* __restrict__ DBIAS_OUT,
    double* __restrict__ DLOG_PREF_OUT,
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
                dot = __fmaf_rn(d_n * w_h, del_v, dot);
                atomicAdd(&ddnw_s[c_all], d_n * del_v * inv_rms);
            }
            float coeff = warp_allreduce_sum(dot) * (inv_rms * inv_rms * inv_rms) / static_cast<float>(D_HEAD);
            #pragma unroll
            for (int r = 0; r < R_LANES; ++r) {
                int c_h = lane + r * 32;
                DDELTA_OUT[bh_nd + c_h] = d_dn[r] * DNORM_W[h * D_HEAD + c_h] * inv_rms - dv[r] * coeff;
            }
        }

        if constexpr (HAS_POINTER) {
            const int64_t cur_doc = DOC_ID[b_n + t];
            const int64_t o2 = (b_n + t) * 2;
            const int64_t r0 = ROUTE[o2 + 0], r1 = ROUTE[o2 + 1];
            int slot0 = -1, slot1 = -1, m0 = 0, m1 = 0;
            const bool valid0 = check_typed_slot_valid(r0, t, N, b_n, cur_doc, IS_LEX, DOC_ID, slot0, m0);
            const bool valid1 = check_typed_slot_valid(r1, t, N, b_n, cur_doc, IS_LEX, DOC_ID, slot1, m1);
            const int c_idx = (valid0 && valid1) ? 1 : 0;
            const int m_idx0 = max(0, min(2, m0 - 1)), m_idx1 = max(0, min(2, m1 - 1));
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
                double lp_t = LOG_PREF[b_n + t];
                double d_lp_self = 0.0;
                if (valid0) {
                    double diff0 = lp_t - LOG_PREF[b_n + slot0];
                    if (clamp_neg30_zero_pass(diff0)) {
                        double dd0 = static_cast<double>(dw0) * static_cast<double>(pi0) * static_cast<double>(er0);
                        d_lp_self += dd0;
                        atomicAdd(&DLOG_PREF_OUT[b_n + slot0], -dd0);
                    }
                }
                if (valid1) {
                    double diff1 = lp_t - LOG_PREF[b_n + slot1];
                    if (clamp_neg30_zero_pass(diff1)) {
                        double dd1 = static_cast<double>(dw1) * static_cast<double>(pi1) * static_cast<double>(er1);
                        d_lp_self += dd1;
                        atomicAdd(&DLOG_PREF_OUT[b_n + slot1], -dd1);
                    }
                }
                if (d_lp_self != 0.0) atomicAdd(&DLOG_PREF_OUT[b_n + t], d_lp_self);
            }

            const float inv_dim = 1.0f / static_cast<float>(dim);
            const int q_ctx0 = t - m0, s_ctx0 = slot0 - 1 - m0;
            if (check_typed_ctx_valid(valid0, q_ctx0, s_ctx0, N, b_n, cur_doc, IS_LEX, DOC_ID) && dsc0 != 0.0f) {
                float sc = dsc0 * inv_dim;
                int64_t qo = b_nd + static_cast<int64_t>(q_ctx0) * dim;
                int64_t so = b_nd + static_cast<int64_t>(s_ctx0) * dim;
                for (int c = lane; c < dim; c += 32) {
                    atomicAdd(&DX_OUT[qo + c], sc * to_f32<X_T>(X_NORM[so + c]));
                    atomicAdd(&DX_OUT[so + c], sc * to_f32<X_T>(X_NORM[qo + c]));
                }
            }
            const int q_ctx1 = t - m1, s_ctx1 = slot1 - 1 - m1;
            if (check_typed_ctx_valid(valid1, q_ctx1, s_ctx1, N, b_n, cur_doc, IS_LEX, DOC_ID) && dsc1 != 0.0f) {
                float sc = dsc1 * inv_dim;
                int64_t qo = b_nd + static_cast<int64_t>(q_ctx1) * dim;
                int64_t so = b_nd + static_cast<int64_t>(s_ctx1) * dim;
                for (int c = lane; c < dim; c += 32) {
                    atomicAdd(&DX_OUT[qo + c], sc * to_f32<X_T>(X_NORM[so + c]));
                    atomicAdd(&DX_OUT[so + c], sc * to_f32<X_T>(X_NORM[qo + c]));
                }
            }
        }
    }

    __syncthreads();
    for (int c = tid; c < dim; c += 256) atomicAdd(&DDNORM_W_OUT[c], ddnw_s[c]);
    if constexpr (HAS_POINTER) {
        if (tid < 6 && dbias_s[tid] != 0.0f) atomicAdd(&DBIAS_OUT[tid], dbias_s[tid]);
    }
}

template <typename X_T, typename OUT_T, int D_HEAD, bool HAS_POINTER, bool SAVE_BWD>
__global__ void __launch_bounds__(256, 2)
mixer_post_pointer_v4_fused_dg_fwd_kernel(
    const X_T* __restrict__ X_NORM,
    const float* __restrict__ WINDOW,
    const float* __restrict__ DELTA,
    const float* __restrict__ DNORM_W,
    const float* __restrict__ DG_RAW,
    const float* __restrict__ DG_UP_W,
    const float* __restrict__ DG_UP_B,
    const int64_t* __restrict__ ROUTE,
    const uint8_t* __restrict__ IS_LEX,
    const int64_t* __restrict__ DOC_ID,
    const float* __restrict__ READ_TERM,
    const float* __restrict__ BIAS_TABLE,
    const double* __restrict__ LOG_PREF,
    OUT_T* __restrict__ MIXED_OUT,
    float* __restrict__ DINV_RMS_SAVE,
    float* __restrict__ PTR_W_SAVE,
    float* __restrict__ PTR_PI_SAVE,
    float* __restrict__ PTR_ERASE_SAVE,
    int H, int N
) {
    static_assert(D_HEAD == 32 || D_HEAD == 64, "D_HEAD must be 32 or 64");
    constexpr int R_LANES = D_HEAD / 32;
    constexpr int TILE_T = 32;

    __shared__ float dgw_s[256][17];
    __shared__ float dgb_s[256];
    __shared__ float dnw_s[256];
    __shared__ float h_s[8][17];

    const int b = blockIdx.x;
    const int t0 = blockIdx.y * TILE_T;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int dim = H * D_HEAD;
    const int64_t b_nd = static_cast<int64_t>(b) * N * dim;
    const int64_t b_n = static_cast<int64_t>(b) * N;

    for (int idx = tid; idx < dim * 16; idx += 256) dgw_s[idx >> 4][idx & 15] = DG_UP_W[idx];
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
        if (lane < 16) h_s[warp_id][lane] = fast_silu(DG_RAW[(b_n + t) * 16 + lane]);
        __syncwarp();

        bool valid0 = false, valid1 = false;
        int slot0 = -1, slot1 = -1;
        float w0 = 0.0f, w1 = 0.0f;
        if constexpr (HAS_POINTER) {
            const int64_t cur_doc = DOC_ID[b_n + t];
            const int64_t r0 = ROUTE[(b_n + t) * 2 + 0], r1 = ROUTE[(b_n + t) * 2 + 1];
            int m0 = 0, m1 = 0;
            valid0 = check_typed_slot_valid(r0, t, N, b_n, cur_doc, IS_LEX, DOC_ID, slot0, m0);
            valid1 = check_typed_slot_valid(r1, t, N, b_n, cur_doc, IS_LEX, DOC_ID, slot1, m1);
            const int c_idx = (valid0 && valid1) ? 1 : 0;
            const int m_idx0 = max(0, min(2, m0 - 1)), m_idx1 = max(0, min(2, m1 - 1));
            const int q_ctx0 = t - m0, s_ctx0 = slot0 - 1 - m0;
            const int q_ctx1 = t - m1, s_ctx1 = slot1 - 1 - m1;
            const bool cv0 = check_typed_ctx_valid(valid0, q_ctx0, s_ctx0, N, b_n, cur_doc, IS_LEX, DOC_ID);
            const bool cv1 = check_typed_ctx_valid(valid1, q_ctx1, s_ctx1, N, b_n, cur_doc, IS_LEX, DOC_ID);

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
            float pi0 = e0 * inv_z, pi1 = e1 * inv_z;

            double lp_t = LOG_PREF[b_n + t];
            float er0 = valid0 ? expf(static_cast<float>(fmin(0.0, fmax(-30.0, lp_t - LOG_PREF[b_n + slot0])))) : 0.0f;
            float er1 = valid1 ? expf(static_cast<float>(fmin(0.0, fmax(-30.0, lp_t - LOG_PREF[b_n + slot1])))) : 0.0f;
            w0 = pi0 * er0; w1 = pi1 * er1;

            if constexpr (SAVE_BWD) {
                if (lane == 0) {
                    int64_t o2 = (b_n + t) * 2;
                    PTR_W_SAVE[o2 + 0] = w0;      PTR_W_SAVE[o2 + 1] = w1;
                    PTR_PI_SAVE[o2 + 0] = pi0;    PTR_PI_SAVE[o2 + 1] = pi1;
                    PTR_ERASE_SAVE[o2 + 0] = er0; PTR_ERASE_SAVE[o2 + 1] = er1;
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
mixer_post_pointer_v4_fused_dg_bwd_kernel(
    const X_T* __restrict__ X_NORM,
    const float* __restrict__ DELTA,
    const float* __restrict__ DNORM_W,
    const float* __restrict__ DG_RAW,
    const float* __restrict__ DG_UP_W,
    const float* __restrict__ DG_UP_B,
    const float* __restrict__ DINV_RMS,
    const int64_t* __restrict__ ROUTE,
    const uint8_t* __restrict__ IS_LEX,
    const int64_t* __restrict__ DOC_ID,
    const double* __restrict__ LOG_PREF,
    const float* __restrict__ PTR_W,
    const float* __restrict__ PTR_PI,
    const float* __restrict__ PTR_ERASE,
    const DM_T* __restrict__ DMIXED_IN,
    float* __restrict__ DWINDOW_OUT,
    float* __restrict__ DDELTA_OUT,
    float* __restrict__ DDNORM_W_OUT,
    float* __restrict__ DDG_RAW_OUT,
    float* __restrict__ DDG_UP_W_OUT,
    float* __restrict__ DDG_UP_B_OUT,
    float* __restrict__ DX_OUT,
    float* __restrict__ DREAD_OUT,
    float* __restrict__ DBIAS_OUT,
    double* __restrict__ DLOG_PREF_OUT,
    int H, int N
) {
    static_assert(D_HEAD == 32 || D_HEAD == 64, "D_HEAD must be 32 or 64");
    constexpr int R_LANES = D_HEAD / 32;
    constexpr int TILE_T = 64;

    __shared__ float dgw_s[256][17];
    __shared__ float dpre_s[8][257];
    __shared__ float ddnw_s[2][256];
    __shared__ float dnw_s[256];
    __shared__ float dgb_s[256];
    __shared__ float h_s[8][17];
    __shared__ float dh_s[8][17];
    __shared__ float dbias_s[6];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int t0 = blockIdx.y * TILE_T;
    const int dim = H * D_HEAD;
    const int64_t b_nd = static_cast<int64_t>(b) * N * dim;
    const int64_t b_n = static_cast<int64_t>(b) * N;

    for (int idx = tid; idx < dim * 16; idx += 256) dgw_s[idx >> 4][idx & 15] = DG_UP_W[idx];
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
                const int64_t cur_doc = DOC_ID[b_n + t];
                const int64_t o2 = (b_n + t) * 2;
                const int64_t r0 = ROUTE[o2 + 0], r1 = ROUTE[o2 + 1];
                int slot0 = -1, slot1 = -1, m0 = 0, m1 = 0;
                const bool valid0 = check_typed_slot_valid(r0, t, N, b_n, cur_doc, IS_LEX, DOC_ID, slot0, m0);
                const bool valid1 = check_typed_slot_valid(r1, t, N, b_n, cur_doc, IS_LEX, DOC_ID, slot1, m1);
                const int c_idx = (valid0 && valid1) ? 1 : 0;
                const int m_idx0 = max(0, min(2, m0 - 1)), m_idx1 = max(0, min(2, m1 - 1));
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
                    double lp_t = LOG_PREF[b_n + t];
                    double d_lp_self = 0.0;
                    if (valid0) {
                        double diff0 = lp_t - LOG_PREF[b_n + slot0];
                        if (clamp_neg30_zero_pass(diff0)) {
                            double dd0 = static_cast<double>(dw0) * static_cast<double>(pi0) * static_cast<double>(er0);
                            d_lp_self += dd0;
                            atomicAdd(&DLOG_PREF_OUT[b_n + slot0], -dd0);
                        }
                    }
                    if (valid1) {
                        double diff1 = lp_t - LOG_PREF[b_n + slot1];
                        if (clamp_neg30_zero_pass(diff1)) {
                            double dd1 = static_cast<double>(dw1) * static_cast<double>(pi1) * static_cast<double>(er1);
                            d_lp_self += dd1;
                            atomicAdd(&DLOG_PREF_OUT[b_n + slot1], -dd1);
                        }
                    }
                    if (d_lp_self != 0.0) atomicAdd(&DLOG_PREF_OUT[b_n + t], d_lp_self);
                }

                const float inv_dim = 1.0f / static_cast<float>(dim);
                const int q_ctx0 = t - m0, s_ctx0 = slot0 - 1 - m0;
                if (check_typed_ctx_valid(valid0, q_ctx0, s_ctx0, N, b_n, cur_doc, IS_LEX, DOC_ID) && dsc0 != 0.0f) {
                    float sc = dsc0 * inv_dim;
                    int64_t qo = b_nd + static_cast<int64_t>(q_ctx0) * dim;
                    int64_t so = b_nd + static_cast<int64_t>(s_ctx0) * dim;
                    for (int c = lane; c < dim; c += 32) {
                        atomicAdd(&DX_OUT[qo + c], sc * to_f32<X_T>(X_NORM[so + c]));
                        atomicAdd(&DX_OUT[so + c], sc * to_f32<X_T>(X_NORM[qo + c]));
                    }
                }
                const int q_ctx1 = t - m1, s_ctx1 = slot1 - 1 - m1;
                if (check_typed_ctx_valid(valid1, q_ctx1, s_ctx1, N, b_n, cur_doc, IS_LEX, DOC_ID) && dsc1 != 0.0f) {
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

template <typename X_T>
__global__ void pointer_weights_only_v4_fwd_kernel(
    const X_T* __restrict__ X_NORM,
    const int64_t* __restrict__ ROUTE,
    const uint8_t* __restrict__ IS_LEX,
    const int64_t* __restrict__ DOC_ID,
    const float* __restrict__ READ_TERM,
    const float* __restrict__ BIAS_TABLE,
    const double* __restrict__ LOG_PREF,
    float* __restrict__ PTR_W_OUT,
    float* __restrict__ PTR_PI_OUT,
    float* __restrict__ PTR_ERASE_OUT,
    int dim, int N
) {
    // Grid X = token tiles (supports N up to 1,048,576 — closes H1!)
    const int b = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp_id;
    if (t >= N) return;

    const int64_t b_nd = static_cast<int64_t>(b) * N * dim;
    const int64_t b_n = static_cast<int64_t>(b) * N;
    const int64_t o2 = (b_n + t) * 2;
    const int64_t cur_doc = DOC_ID[b_n + t];
    const int64_t r0 = ROUTE[o2 + 0], r1 = ROUTE[o2 + 1];
    int slot0 = -1, slot1 = -1, m0 = 0, m1 = 0;
    const bool valid0 = check_typed_slot_valid(r0, t, N, b_n, cur_doc, IS_LEX, DOC_ID, slot0, m0);
    const bool valid1 = check_typed_slot_valid(r1, t, N, b_n, cur_doc, IS_LEX, DOC_ID, slot1, m1);
    const int c_idx = (valid0 && valid1) ? 1 : 0;
    const int m_idx0 = max(0, min(2, m0 - 1)), m_idx1 = max(0, min(2, m1 - 1));
    const int q_ctx0 = t - m0, s_ctx0 = slot0 - 1 - m0;
    const int q_ctx1 = t - m1, s_ctx1 = slot1 - 1 - m1;
    const bool cv0 = check_typed_ctx_valid(valid0, q_ctx0, s_ctx0, N, b_n, cur_doc, IS_LEX, DOC_ID);
    const bool cv1 = check_typed_ctx_valid(valid1, q_ctx1, s_ctx1, N, b_n, cur_doc, IS_LEX, DOC_ID);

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
    float pi0 = e0 * inv_z, pi1 = e1 * inv_z;

    double lp_t = LOG_PREF[b_n + t];
    float er0 = valid0 ? expf(static_cast<float>(fmin(0.0, fmax(-30.0, lp_t - LOG_PREF[b_n + slot0])))) : 0.0f;
    float er1 = valid1 ? expf(static_cast<float>(fmin(0.0, fmax(-30.0, lp_t - LOG_PREF[b_n + slot1])))) : 0.0f;
    if (lane == 0) {
        PTR_W_OUT[o2 + 0] = pi0 * er0; PTR_W_OUT[o2 + 1] = pi1 * er1;
        PTR_PI_OUT[o2 + 0] = pi0;      PTR_PI_OUT[o2 + 1] = pi1;
        PTR_ERASE_OUT[o2 + 0] = er0;   PTR_ERASE_OUT[o2 + 1] = er1;
    }
}

template <typename X_T>
__global__ void pointer_weights_only_v4_bwd_kernel(
    const X_T* __restrict__ X_NORM,
    const int64_t* __restrict__ ROUTE,
    const uint8_t* __restrict__ IS_LEX,
    const int64_t* __restrict__ DOC_ID,
    const double* __restrict__ LOG_PREF,
    const float* __restrict__ PTR_PI,
    const float* __restrict__ PTR_ERASE,
    const float* __restrict__ DW_IN,
    float* __restrict__ DX_OUT,
    float* __restrict__ DREAD_OUT,
    float* __restrict__ DBIAS_OUT,
    double* __restrict__ DLOG_PREF_OUT,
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

        const int64_t cur_doc = DOC_ID[b_n + t];
        const int64_t o2 = (b_n + t) * 2;
        const int64_t r0 = ROUTE[o2 + 0], r1 = ROUTE[o2 + 1];
        int slot0 = -1, slot1 = -1, m0 = 0, m1 = 0;
        const bool valid0 = check_typed_slot_valid(r0, t, N, b_n, cur_doc, IS_LEX, DOC_ID, slot0, m0);
        const bool valid1 = check_typed_slot_valid(r1, t, N, b_n, cur_doc, IS_LEX, DOC_ID, slot1, m1);
        const int c_idx = (valid0 && valid1) ? 1 : 0;
        const int m_idx0 = max(0, min(2, m0 - 1)), m_idx1 = max(0, min(2, m1 - 1));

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
            double lp_t = LOG_PREF[b_n + t];
            double d_lp_self = 0.0;
            if (valid0) {
                double diff0 = lp_t - LOG_PREF[b_n + slot0];
                if (clamp_neg30_zero_pass(diff0)) {
                    double dd0 = static_cast<double>(dw0) * static_cast<double>(pi0) * static_cast<double>(er0);
                    d_lp_self += dd0;
                    atomicAdd(&DLOG_PREF_OUT[b_n + slot0], -dd0);
                }
            }
            if (valid1) {
                double diff1 = lp_t - LOG_PREF[b_n + slot1];
                if (clamp_neg30_zero_pass(diff1)) {
                    double dd1 = static_cast<double>(dw1) * static_cast<double>(pi1) * static_cast<double>(er1);
                    d_lp_self += dd1;
                    atomicAdd(&DLOG_PREF_OUT[b_n + slot1], -dd1);
                }
            }
            if (d_lp_self != 0.0) atomicAdd(&DLOG_PREF_OUT[b_n + t], d_lp_self);
        }

        const float inv_dim = 1.0f / static_cast<float>(dim);
        const int q_ctx0 = t - m0, s_ctx0 = slot0 - 1 - m0;
        if (check_typed_ctx_valid(valid0, q_ctx0, s_ctx0, N, b_n, cur_doc, IS_LEX, DOC_ID) && dsc0 != 0.0f) {
            float sc = dsc0 * inv_dim;
            int64_t qo = b_nd + static_cast<int64_t>(q_ctx0) * dim;
            int64_t so = b_nd + static_cast<int64_t>(s_ctx0) * dim;
            for (int c = lane; c < dim; c += 32) {
                atomicAdd(&DX_OUT[qo + c], sc * to_f32<X_T>(X_NORM[so + c]));
                atomicAdd(&DX_OUT[so + c], sc * to_f32<X_T>(X_NORM[qo + c]));
            }
        }
        const int q_ctx1 = t - m1, s_ctx1 = slot1 - 1 - m1;
        if (check_typed_ctx_valid(valid1, q_ctx1, s_ctx1, N, b_n, cur_doc, IS_LEX, DOC_ID) && dsc1 != 0.0f) {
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
    if (tid < 6 && dbias_s[tid] != 0.0f) atomicAdd(&DBIAS_OUT[tid], dbias_s[tid]);
}

// ============================================================================
// MODULE 6: Fused 1-Warp-per-Block Clos-3 Polar Optimizer Step (K in {8, 16})
// Runs momentum + Nesterov + Frobenius norm + ns_steps cubic Newton-Schulz in
// conflict-free SMEM + block-RMS EMA + decoupled k-factor WD + weight update
// in ONE launch (17.0 KiB SMEM for K=16 -> 3 CTAs/SM on T4, 0 global traffic during NS!).
// ============================================================================

template <typename P_T, typename G_T, int K>
__global__ void __launch_bounds__(256, 3)
clos3_polar_step_v4_kernel(
    P_T* __restrict__ PARAM,        // [N_blk, K, K]
    const G_T* __restrict__ GRAD,   // [N_blk, K, K]
    float* __restrict__ MOM,        // [N_blk, K, K] FP32
    float* __restrict__ BRMS,       // [N_blk] FP32
    int n_blk,
    float wd_mul, bool apply_wd,
    float pbeta, float one_m_pb,
    float rbeta, float one_m_rb,
    float step_scale, int ns_steps, bool nesterov, float rms_floor
) {
    static_assert(K == 8 || K == 16, "K must be 8 or 16");
    constexpr int LANES_PER_ROW = 32 / K;      // 2 for K=16, 4 for K=8
    constexpr int COLS_PER_LANE = K / LANES_PER_ROW; // 8 for K=16, 2 for K=8
    constexpr int KP = K + 1;

    __shared__ float X_s[8][K][KP];
    __shared__ float G_s[8][K][KP];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 8 + warp_id;
    if (blk >= n_blk) return;

    const int r = lane / LANES_PER_ROW;
    const int c0 = (lane % LANES_PER_ROW) * COLS_PER_LANE;
    const int64_t blk_off = static_cast<int64_t>(blk) * (K * K);

    float ge_reg[COLS_PER_LANE];
    bool lane_fin = true;
    float max_a = 0.0f;
    #pragma unroll
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        int col = c0 + j;
        int64_t idx = blk_off + r * K + col;
        float g = to_f32<G_T>(GRAD[idx]);
        // Exact IEEE-754 rounding matching eager `mom.mul_(pbeta).add_(g, alpha=1-pbeta)` (closes H5-R2!)
        float m = __fadd_rn(__fmul_rn(pbeta, MOM[idx]), __fmul_rn(one_m_pb, g));
        MOM[idx] = m;
        float ge = nesterov ? __fadd_rn(__fmul_rn(pbeta, m), __fmul_rn(one_m_pb, g)) : m;
        ge_reg[j] = ge;
        if (!isfinite(ge)) lane_fin = false;
        max_a = fmaxf(max_a, fabsf(ge));
    }
    // Overflow/subnormal-safe Frobenius norm across the warp (handles BOTH 1e38 AND 1e-40 — closes M5!)
    const bool all_fin = (__all_sync(0xffffffffu, lane_fin ? 1 : 0) != 0);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_a = fmaxf(max_a, __shfl_xor_sync(0xffffffffu, max_a, off));
    }
    const bool nz = all_fin && (max_a > 0.0f);
    const float safe_scale = nz ? max_a : 1.0f;
    const double safe_scale_d = static_cast<double>(safe_scale);
    float sq_scaled = 0.0f;
    double sq_scaled_d = 0.0;
    #pragma unroll
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        // Direct division `ge / safe_scale` avoids `1 / 1e-40 = inf` overflow on subnormals!
        float gs = nz ? __fdiv_rn(ge_reg[j], safe_scale) : 0.0f;
        sq_scaled = __fmaf_rn(gs, gs, sq_scaled);
        // Exact non-FMA FP64 canonical per-lane sequential sum matching eager bit-for-bit (closes R6-P8 & H2-R4!)
        double gsd = nz ? __ddiv_rn(static_cast<double>(ge_reg[j]), safe_scale_d) : 0.0;
        double gsd_sq = __dmul_rn(gsd, gsd);
        sq_scaled_d = (j == 0) ? gsd_sq : __dadd_rn(sq_scaled_d, gsd_sq);
    }
    float frob_scaled = nz ? sqrtf(warp_allreduce_sum(sq_scaled)) : 0.0f;
    double frob_d = nz ? __dmul_rn(__dsqrt_rn(warp_allreduce_sum_d_canon(sq_scaled_d)), safe_scale_d) : 0.0;
    // Divide by K BEFORE multiplying by safe_scale so full 1e38 blocks return exact finite 1e38 RMS!
    float frob_rms = nz ? __fmul_rn(__fdiv_rn(frob_scaled, static_cast<float>(K)), safe_scale) : 0.0f;
    if (lane == 0) {
        BRMS[blk] = __fadd_rn(__fmul_rn(rbeta, BRMS[blk]), __fmul_rn(one_m_rb, frob_rms));
    }
    // Evaluate activity threshold: fast FP64 path + exact 256-bit integer sum of exact FP32 squares
    // in the warp-uniform boundary band [0.5e-12, 2.0e-12], matching Lean exact R & eager Fraction (closes R9-P4!)
    bool active = nz && (frob_d > 1e-12);
    if (nz && (max_a < 2.0e-12f) && (frob_d >= 0.5e-12) && (frob_d <= 2.0e-12)) {
        uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull, a3 = 0ull;
        #pragma unroll
        for (int j = 0; j < COLS_PER_LANE; ++j) {
            uint32_t u = __float_as_uint(ge_reg[j]) & 0x7fffffffu;
            if (u != 0u) {
                uint32_t exp_b = (u >> 23) & 0xffu;
                uint32_t frac = u & 0x7fffffu;
                uint64_t mant = (exp_b == 0u) ? static_cast<uint64_t>(frac) : static_cast<uint64_t>((1u << 23) | frac);
                int sh = (exp_b == 0u) ? 0 : static_cast<int>(exp_b - 1u);
                v4_u256_add_shifted(a0, a1, a2, a3, mant * mant, 2 * sh);
            }
        }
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
        // Exact floor(2^298 / 10^24) in 4 little-endian uint64 limbs (non-integer, so > is iff in exact R!)
        constexpr uint64_t T0 = 0xae79d0286791a392ull;
        constexpr uint64_t T1 = 0xb393c9aa16bc61b0ull;
        constexpr uint64_t T2 = 0x6a23a9da96249354ull;
        constexpr uint64_t T3 = 0x0000000004d5f0a6ull;
        active = (a3 != T3) ? (a3 > T3)
               : (a2 != T2) ? (a2 > T2)
               : (a1 != T1) ? (a1 > T1)
                            : (a0 > T0);
    }

    #pragma unroll
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        X_s[warp_id][r][c0 + j] = active ? __fdiv_rn(__fdiv_rn(ge_reg[j], safe_scale), frob_scaled) : 0.0f;
    }
    __syncwarp();

    if (active) {
        for (int st = 0; st < ns_steps; ++st) {
            float g_reg[COLS_PER_LANE];
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) g_reg[j] = 0.0f;
            #pragma unroll
            for (int p = 0; p < K; ++p) {
                float xr = X_s[warp_id][p][r];
                #pragma unroll
                for (int j = 0; j < COLS_PER_LANE; ++j) {
                    g_reg[j] = __fmaf_rn(xr, X_s[warp_id][p][c0 + j], g_reg[j]);
                }
            }
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) {
                int col = c0 + j;
                float diag = (r == col) ? 1.5f : 0.0f;
                G_s[warp_id][r][col] = __fmaf_rn(-0.5f, g_reg[j], diag);
            }
            __syncwarp();

            float x_reg[COLS_PER_LANE];
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) x_reg[j] = 0.0f;
            #pragma unroll
            for (int p = 0; p < K; ++p) {
                float xp = X_s[warp_id][r][p];
                #pragma unroll
                for (int j = 0; j < COLS_PER_LANE; ++j) {
                    x_reg[j] = __fmaf_rn(xp, G_s[warp_id][p][c0 + j], x_reg[j]);
                }
            }
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < COLS_PER_LANE; ++j) {
                X_s[warp_id][r][c0 + j] = x_reg[j];
            }
            __syncwarp();
        }
    }

    const float eff_step = (rms_floor > 0.0f)
        ? __fmul_rn(step_scale, fminf(1.0f, __fdiv_rn(frob_rms, rms_floor)))
        : step_scale;
    #pragma unroll
    for (int j = 0; j < COLS_PER_LANE; ++j) {
        int col = c0 + j;
        int64_t idx = blk_off + r * K + col;
        float pv = to_f32<P_T>(PARAM[idx]);
        if (apply_wd) pv = __fmul_rn(pv, wd_mul);
        float upd = active ? X_s[warp_id][r][col] : 0.0f;
        pv = __fadd_rn(pv, __fmul_rn(-eff_step, upd));
        PARAM[idx] = from_f32<P_T>(pv);
    }
}

// ============================================================================
// MODULE 7: Overflow-Checked Signed-Int64 Q30 Shear & Rail Update (Closes H3-R4!)
// Exact match to Lean `Int64AddInRange` & Python `_checked_i64_add`/`_checked_i64_sub`:
//   flags[0] = nonfinite or |x| >= 2^32 (FloatingPointError)
//   flags[1] = packed residue or int32 range fallback (lossless unpack to int64)
//   flags[2] = signed 64-bit integer overflow (OverflowError — NEVER wraps!)
// ============================================================================

constexpr double V4_LATTICE_SCALE_D = 1073741824.0;
constexpr float V4_INV_LATTICE_SCALE_F = 9.313225746154785e-10f;
constexpr float V4_Q30_MAX_ABS_F = 4294967296.0f;
constexpr int64_t V4_I64_MAX = 9223372036854775807LL;
constexpr int64_t V4_I64_MIN = (-9223372036854775807LL - 1LL);

__device__ __forceinline__ int64_t v4_unpack_packed_q30(int32_t q32, uint8_t r8) {
    uint64_t uq = (static_cast<uint64_t>(static_cast<int64_t>(q32)) << 6) | static_cast<uint64_t>(r8);
    return static_cast<int64_t>(uq);
}

__device__ __forceinline__ bool v4_checked_add_i64(int64_t a, int64_t b, int64_t& out) {
    if ((b > 0 && a > V4_I64_MAX - b) || (b < 0 && a < V4_I64_MIN - b)) {
        out = 0;
        return false;
    }
    out = static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
    return true;
}

__device__ __forceinline__ bool v4_checked_sub_i64(int64_t a, int64_t b, int64_t& out) {
    if ((b < 0 && a > V4_I64_MAX + b) || (b > 0 && a < V4_I64_MIN + b)) {
        out = 0;
        return false;
    }
    out = static_cast<int64_t>(static_cast<uint64_t>(a) - static_cast<uint64_t>(b));
    return true;
}

template <typename T, bool PACKED>
__global__ void q30_df_shear_v4_kernel(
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
    if ((!isfinite(df)) || (fabsf(df) >= V4_Q30_MAX_ABS_F)) {
        atomicOr(&flags_ptr[0], 1);
        qf_ptr[idx] = 0;
        tf_ptr[idx] = 0.0f;
        return;
    }
    int64_t qf = static_cast<int64_t>(rint(static_cast<double>(df) * V4_LATTICE_SCALE_D));
    int64_t sq;
    if constexpr (PACKED) {
        sq = v4_unpack_packed_q30(static_cast<const int32_t*>(src_ptr)[idx], r_ptr[idx]);
    } else {
        sq = static_cast<const int64_t*>(src_ptr)[idx];
    }
    qf_ptr[idx] = qf;
    int64_t mid_q = 0;
    if (!v4_checked_add_i64(sq, qf, mid_q)) {
        atomicOr(&flags_ptr[2], 1);
        tf_ptr[idx] = 0.0f;
        return;
    }
    tf_ptr[idx] = static_cast<float>(mid_q) * V4_INV_LATTICE_SCALE_F;
}

template <typename T, bool PACKED, int SIGN>
__global__ void q30_dg_update_v4_kernel(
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
    if ((!isfinite(dg)) || (fabsf(dg) >= V4_Q30_MAX_ABS_F)) {
        atomicOr(&flags_ptr[0], 1);
        if constexpr (PACKED) static_cast<int32_t*>(dst_out_ptr)[idx] = 0;
        else static_cast<int64_t*>(dst_out_ptr)[idx] = 0;
        return;
    }
    int64_t qg = static_cast<int64_t>(rint(static_cast<double>(dg) * V4_LATTICE_SCALE_D));
    int64_t sum_q = 0;
    if (!v4_checked_add_i64(qf_ptr[idx], qg, sum_q)) {
        atomicOr(&flags_ptr[2], 1);
        if constexpr (PACKED) static_cast<int32_t*>(dst_out_ptr)[idx] = 0;
        else static_cast<int64_t*>(dst_out_ptr)[idx] = 0;
        return;
    }
    if constexpr (PACKED) {
        if ((static_cast<uint64_t>(sum_q) & 63ULL) != 0ULL) {
            atomicOr(&flags_ptr[1], 1);
            static_cast<int32_t*>(dst_out_ptr)[idx] = 0;
            return;
        }
        int64_t cur = static_cast<int64_t>(static_cast<const int32_t*>(dst_in_ptr)[idx]);
        int64_t step32 = sum_q / 64LL;
        int64_t nxt = 0;
        bool ok = (SIGN > 0) ? v4_checked_add_i64(cur, step32, nxt) : v4_checked_sub_i64(cur, step32, nxt);
        if (!ok || nxt < static_cast<int64_t>(-2147483648LL) || nxt > static_cast<int64_t>(2147483647LL)) {
            atomicOr(&flags_ptr[1], 1);
            static_cast<int32_t*>(dst_out_ptr)[idx] = 0;
            return;
        }
        static_cast<int32_t*>(dst_out_ptr)[idx] = static_cast<int32_t>(nxt);
    } else {
        int64_t cur = static_cast<const int64_t*>(dst_in_ptr)[idx];
        int64_t nxt = 0;
        bool ok = (SIGN > 0) ? v4_checked_add_i64(cur, sum_q, nxt) : v4_checked_sub_i64(cur, sum_q, nxt);
        if (!ok) {
            atomicOr(&flags_ptr[2], 1);
            static_cast<int64_t*>(dst_out_ptr)[idx] = 0;
            return;
        }
        static_cast<int64_t*>(dst_out_ptr)[idx] = nxt;
    }
}

// ============================================================================
// C++ Dispatch Helpers & Hardened PyTorch Host Entry Points (Closes V4 C1/H1/H3/M4/M6/M7)
// ============================================================================

static inline torch::Tensor ensure_16b_aligned(const torch::Tensor& t) {
    if ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15ULL) == 0ULL && t.is_contiguous()
        && !t.is_neg() && !t.is_conj()) {
        return t;
    }
    return t.resolve_conj().resolve_neg().contiguous().clone();
}

static inline void check_cuda_common(const torch::Tensor& t, const torch::Device& dev, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be on CUDA");
    TORCH_CHECK(t.device() == dev, name, " must be on the same CUDA device as primary input");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(!t.is_neg() && !t.is_conj(), name, " must not be a lazy neg/conj view");
}

static inline void check_cuda_f32(const torch::Tensor& t, const torch::Device& dev, const char* name) {
    check_cuda_common(t, dev, name);
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
}

static inline void check_cuda_f64(const torch::Tensor& t, const torch::Device& dev, const char* name) {
    check_cuda_common(t, dev, name);
    TORCH_CHECK(t.scalar_type() == torch::kFloat64, name, " must be float64");
}

static inline void check_cuda_i64(const torch::Tensor& t, const torch::Device& dev, const char* name) {
    check_cuda_common(t, dev, name);
    TORCH_CHECK(t.scalar_type() == torch::kInt64, name, " must be int64");
}

static inline void check_cuda_u8(const torch::Tensor& t, const torch::Device& dev, const char* name) {
    check_cuda_common(t, dev, name);
    TORCH_CHECK(t.scalar_type() == torch::kUInt8 || t.scalar_type() == torch::kBool, name, " must be uint8 or bool");
}

static inline void check_cuda_fp(const torch::Tensor& t, const torch::Device& dev, const char* name) {
    check_cuda_common(t, dev, name);
    TORCH_CHECK(t.scalar_type() == torch::kFloat32 || t.scalar_type() == torch::kFloat16,
                name, " must be float32 or float16");
}

static inline bool tensors_overlap(const torch::Tensor& a, const torch::Tensor& b) {
    if (a.numel() == 0 || b.numel() == 0) return false;
    if (a.device() != b.device()) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a.data_ptr());
    const uintptr_t a1 = a0 + static_cast<uintptr_t>(a.numel()) * a.element_size();
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b.data_ptr());
    const uintptr_t b1 = b0 + static_cast<uintptr_t>(b.numel()) * b.element_size();
    return (a0 < b1) && (b0 < a1);
}

static inline const uint8_t* u8_ptr(const torch::Tensor& t) {
    return reinterpret_cast<const uint8_t*>(t.data_ptr());
}

static void launch_logprefix_v4_fwd(
    const torch::Tensor& keep_logit,
    const torch::Tensor& is_lex,
    const torch::Tensor& doc_id,
    torch::Tensor& keep_out,
    torch::Tensor& log_pref_out,
    cudaStream_t stream
) {
    const auto dev = keep_logit.device();
    check_cuda_f32(keep_logit, dev, "keep_logit");
    check_cuda_u8(is_lex, dev, "is_lex");
    check_cuda_i64(doc_id, dev, "doc_id");
    check_cuda_f32(keep_out, dev, "keep_out");
    check_cuda_f64(log_pref_out, dev, "log_pref_out");
    TORCH_CHECK(keep_logit.dim() == 2 && is_lex.sizes() == keep_logit.sizes() &&
                doc_id.sizes() == keep_logit.sizes() && keep_out.sizes() == keep_logit.sizes() &&
                log_pref_out.sizes() == keep_logit.sizes(),
                "launch_logprefix_v4_fwd: mismatched [B, N] tensor shapes");
    int64_t B64 = keep_logit.size(0);
    int64_t N64 = keep_logit.size(1);
    TORCH_CHECK(B64 >= 0 && B64 <= 2147483647LL, "B out of range: ", B64);
    TORCH_CHECK(N64 >= 0 && N64 <= MAX_V4_SEQ_LEN, "N=", N64, " exceeds V4 limit ", MAX_V4_SEQ_LEN);
    int B = static_cast<int>(B64);
    int N = static_cast<int>(N64);
    if (B == 0 || N == 0) return;

    if (N <= 1024) {
        pointer_logprefix_v4_fwd_tile_kernel<false><<<B, 256, 0, stream>>>(
            keep_logit.data_ptr<float>(), u8_ptr(is_lex), doc_id.data_ptr<int64_t>(),
            keep_out.data_ptr<float>(), log_pref_out.data_ptr<double>(),
            nullptr, nullptr, nullptr, N, 1
        );
    } else {
        int num_tiles = (N + 1023) / 1024;
        auto opts_d = keep_logit.options().dtype(torch::kFloat64);
        auto opts_u8 = keep_logit.options().dtype(torch::kUInt8);
        auto opts_i32 = keep_logit.options().dtype(torch::kInt32);
        auto tile_r = torch::empty({B, num_tiles}, opts_u8);
        auto tile_s = torch::empty({B, num_tiles}, opts_d);
        auto tile_fr = torch::empty({B, num_tiles}, opts_i32);
        auto tile_excl = torch::empty({B, num_tiles}, opts_d);

        dim3 grid_t(B, num_tiles);
        pointer_logprefix_v4_fwd_tile_kernel<true><<<grid_t, 256, 0, stream>>>(
            keep_logit.data_ptr<float>(), u8_ptr(is_lex), doc_id.data_ptr<int64_t>(),
            keep_out.data_ptr<float>(), log_pref_out.data_ptr<double>(),
            tile_r.data_ptr<uint8_t>(), tile_s.data_ptr<double>(), tile_fr.data_ptr<int>(),
            N, num_tiles
        );
        pointer_logprefix_v4_fwd_scan_tiles_kernel<<<B, 256, 0, stream>>>(
            tile_r.data_ptr<uint8_t>(), tile_s.data_ptr<double>(), tile_excl.data_ptr<double>(),
            num_tiles
        );
        pointer_logprefix_v4_fwd_apply_carry_kernel<<<grid_t, 256, 0, stream>>>(
            log_pref_out.data_ptr<double>(), tile_excl.data_ptr<double>(), tile_fr.data_ptr<int>(),
            N, num_tiles
        );
    }
}

static void launch_logprefix_v4_bwd(
    const torch::Tensor& keep_in,
    const torch::Tensor& d_lp_in,
    const torch::Tensor& is_lex,
    const torch::Tensor& doc_id,
    torch::Tensor& d_keep_logit_out,
    cudaStream_t stream
) {
    const auto dev = keep_in.device();
    check_cuda_f32(keep_in, dev, "keep_in");
    check_cuda_f64(d_lp_in, dev, "d_lp_in");
    check_cuda_u8(is_lex, dev, "is_lex");
    check_cuda_i64(doc_id, dev, "doc_id");
    check_cuda_f32(d_keep_logit_out, dev, "d_keep_logit_out");
    TORCH_CHECK(keep_in.dim() == 2 && d_lp_in.sizes() == keep_in.sizes() &&
                is_lex.sizes() == keep_in.sizes() && doc_id.sizes() == keep_in.sizes() &&
                d_keep_logit_out.sizes() == keep_in.sizes(),
                "launch_logprefix_v4_bwd: mismatched [B, N] tensor shapes");
    int64_t B64 = keep_in.size(0);
    int64_t N64 = keep_in.size(1);
    TORCH_CHECK(B64 >= 0 && B64 <= 2147483647LL, "B out of range: ", B64);
    TORCH_CHECK(N64 >= 0 && N64 <= MAX_V4_SEQ_LEN, "N=", N64, " exceeds V4 limit ", MAX_V4_SEQ_LEN);
    int B = static_cast<int>(B64);
    int N = static_cast<int>(N64);
    if (B == 0 || N == 0) return;

    if (N <= 1024) {
        pointer_logprefix_v4_bwd_tile_kernel<false><<<B, 256, 0, stream>>>(
            keep_in.data_ptr<float>(), d_lp_in.data_ptr<double>(),
            u8_ptr(is_lex), doc_id.data_ptr<int64_t>(),
            d_keep_logit_out.data_ptr<float>(),
            nullptr, nullptr, nullptr, nullptr, N, 1
        );
    } else {
        int num_tiles = (N + 1023) / 1024;
        auto opts_d = keep_in.options().dtype(torch::kFloat64);
        auto opts_u8 = keep_in.options().dtype(torch::kUInt8);
        auto opts_i32 = keep_in.options().dtype(torch::kInt32);
        auto d_lk_tmp = torch::empty({B, N}, opts_d);
        auto tile_r = torch::empty({B, num_tiles}, opts_u8);
        auto tile_s = torch::empty({B, num_tiles}, opts_d);
        auto tile_le = torch::empty({B, num_tiles}, opts_i32);
        auto tile_excl = torch::empty({B, num_tiles}, opts_d);

        dim3 grid_t(B, num_tiles);
        pointer_logprefix_v4_bwd_tile_kernel<true><<<grid_t, 256, 0, stream>>>(
            keep_in.data_ptr<float>(), d_lp_in.data_ptr<double>(),
            u8_ptr(is_lex), doc_id.data_ptr<int64_t>(),
            nullptr, d_lk_tmp.data_ptr<double>(),
            tile_r.data_ptr<uint8_t>(), tile_s.data_ptr<double>(), tile_le.data_ptr<int>(),
            N, num_tiles
        );
        pointer_logprefix_v4_bwd_scan_tiles_kernel<<<B, 256, 0, stream>>>(
            tile_r.data_ptr<uint8_t>(), tile_s.data_ptr<double>(), tile_excl.data_ptr<double>(),
            num_tiles
        );
        pointer_logprefix_v4_bwd_apply_carry_kernel<<<grid_t, 256, 0, stream>>>(
            keep_in.data_ptr<float>(), u8_ptr(is_lex), d_lk_tmp.data_ptr<double>(),
            tile_excl.data_ptr<double>(), tile_le.data_ptr<int>(),
            d_keep_logit_out.data_ptr<float>(), N, num_tiles
        );
    }
}

template <typename XT, int DH>
static void launch_post_v4_fwd(
    dim3 grid, cudaStream_t stream,
    const torch::Tensor& x_norm, const torch::Tensor& window, const torch::Tensor& delta,
    const torch::Tensor& dnorm_w, const torch::Tensor& dgate_val,
    const int64_t* rp, const uint8_t* lexp, const int64_t* docp,
    const float* rtp, const float* btp, const double* lpp,
    torch::Tensor& mixed, float* dinvp, float* pwp, float* ppip, float* perp,
    int H, int N, bool has_pointer, bool save_bwd
) {
    const XT* xp = reinterpret_cast<const XT*>(x_norm.data_ptr());
    XT* mp = reinterpret_cast<XT*>(mixed.data_ptr());
    if (has_pointer && save_bwd) {
        mixer_post_pointer_v4_fwd_kernel<XT, DH, true, true><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(), dgate_val.data_ptr<float>(),
            rp, lexp, docp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    } else if (has_pointer && !save_bwd) {
        mixer_post_pointer_v4_fwd_kernel<XT, DH, true, false><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(), dgate_val.data_ptr<float>(),
            rp, lexp, docp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    } else if (!has_pointer && save_bwd) {
        mixer_post_pointer_v4_fwd_kernel<XT, DH, false, true><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(), dgate_val.data_ptr<float>(),
            rp, lexp, docp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    } else {
        mixer_post_pointer_v4_fwd_kernel<XT, DH, false, false><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(), dgate_val.data_ptr<float>(),
            rp, lexp, docp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    }
}

template <typename XT, int DH>
static void launch_post_v4_bwd(
    dim3 grid, cudaStream_t stream,
    const torch::Tensor& x_norm, const torch::Tensor& delta, const torch::Tensor& dnorm_w,
    const torch::Tensor& dgate_val, const torch::Tensor& dinv_rms,
    const int64_t* rp, const uint8_t* lexp, const int64_t* docp,
    const double* lpp, const float* pwp, const float* ppip, const float* perp,
    const torch::Tensor& dmixed, torch::Tensor& dwin, torch::Tensor& ddel,
    torch::Tensor& ddnorm_w, torch::Tensor& ddgate,
    float* dxp, float* drp, float* dbp, double* dlpp,
    int H, int N, bool has_pointer
) {
    const XT* xp = reinterpret_cast<const XT*>(x_norm.data_ptr());
    if (has_pointer) {
        mixer_post_pointer_v4_bwd_kernel<XT, DH, true><<<grid, 256, 0, stream>>>(
            xp, delta.data_ptr<float>(), dnorm_w.data_ptr<float>(), dgate_val.data_ptr<float>(), dinv_rms.data_ptr<float>(),
            rp, lexp, docp, lpp, pwp, ppip, perp, dmixed.data_ptr<float>(), dwin.data_ptr<float>(), ddel.data_ptr<float>(),
            ddnorm_w.data_ptr<float>(), ddgate.data_ptr<float>(), dxp, drp, dbp, dlpp, H, N
        );
    } else {
        mixer_post_pointer_v4_bwd_kernel<XT, DH, false><<<grid, 256, 0, stream>>>(
            xp, delta.data_ptr<float>(), dnorm_w.data_ptr<float>(), dgate_val.data_ptr<float>(), dinv_rms.data_ptr<float>(),
            rp, lexp, docp, lpp, pwp, ppip, perp, dmixed.data_ptr<float>(), dwin.data_ptr<float>(), ddel.data_ptr<float>(),
            ddnorm_w.data_ptr<float>(), ddgate.data_ptr<float>(), dxp, drp, dbp, dlpp, H, N
        );
    }
}

template <typename XT, typename OT, int DH>
static void launch_post_v4_fused_dg_fwd(
    dim3 grid, cudaStream_t stream,
    const torch::Tensor& x_norm, const torch::Tensor& window, const torch::Tensor& delta,
    const torch::Tensor& dnorm_w, const torch::Tensor& dg_raw,
    const torch::Tensor& dg_up_w, const torch::Tensor& dg_up_b,
    const int64_t* rp, const uint8_t* lexp, const int64_t* docp,
    const float* rtp, const float* btp, const double* lpp,
    torch::Tensor& mixed, float* dinvp, float* pwp, float* ppip, float* perp,
    int H, int N, bool has_pointer, bool save_bwd
) {
    const XT* xp = reinterpret_cast<const XT*>(x_norm.data_ptr());
    OT* mp = reinterpret_cast<OT*>(mixed.data_ptr());
    if (has_pointer && save_bwd) {
        mixer_post_pointer_v4_fused_dg_fwd_kernel<XT, OT, DH, true, true><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(),
            dg_raw.data_ptr<float>(), dg_up_w.data_ptr<float>(), dg_up_b.data_ptr<float>(),
            rp, lexp, docp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    } else if (has_pointer && !save_bwd) {
        mixer_post_pointer_v4_fused_dg_fwd_kernel<XT, OT, DH, true, false><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(),
            dg_raw.data_ptr<float>(), dg_up_w.data_ptr<float>(), dg_up_b.data_ptr<float>(),
            rp, lexp, docp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    } else if (!has_pointer && save_bwd) {
        mixer_post_pointer_v4_fused_dg_fwd_kernel<XT, OT, DH, false, true><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(),
            dg_raw.data_ptr<float>(), dg_up_w.data_ptr<float>(), dg_up_b.data_ptr<float>(),
            rp, lexp, docp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    } else {
        mixer_post_pointer_v4_fused_dg_fwd_kernel<XT, OT, DH, false, false><<<grid, 256, 0, stream>>>(
            xp, window.data_ptr<float>(), delta.data_ptr<float>(), dnorm_w.data_ptr<float>(),
            dg_raw.data_ptr<float>(), dg_up_w.data_ptr<float>(), dg_up_b.data_ptr<float>(),
            rp, lexp, docp, rtp, btp, lpp, mp, dinvp, pwp, ppip, perp, H, N
        );
    }
}

template <typename XT, typename DMT, int DH>
static void launch_post_v4_fused_dg_bwd(
    dim3 grid, cudaStream_t stream,
    const torch::Tensor& x_norm, const torch::Tensor& delta, const torch::Tensor& dnorm_w,
    const torch::Tensor& dg_raw, const torch::Tensor& dg_up_w, const torch::Tensor& dg_up_b,
    const torch::Tensor& dinv_rms,
    const int64_t* rp, const uint8_t* lexp, const int64_t* docp,
    const double* lpp, const float* pwp, const float* ppip, const float* perp,
    const torch::Tensor& dmixed, torch::Tensor& dwin, torch::Tensor& ddel,
    torch::Tensor& ddnorm_w, torch::Tensor& ddg_raw, torch::Tensor& ddg_up_w, torch::Tensor& ddg_up_b,
    float* dxp, float* drp, float* dbp, double* dlpp,
    int H, int N, bool has_pointer
) {
    const XT* xp = reinterpret_cast<const XT*>(x_norm.data_ptr());
    const DMT* dmp = reinterpret_cast<const DMT*>(dmixed.data_ptr());
    if (has_pointer) {
        mixer_post_pointer_v4_fused_dg_bwd_kernel<XT, DMT, DH, true><<<grid, 256, 0, stream>>>(
            xp, delta.data_ptr<float>(), dnorm_w.data_ptr<float>(),
            dg_raw.data_ptr<float>(), dg_up_w.data_ptr<float>(), dg_up_b.data_ptr<float>(),
            dinv_rms.data_ptr<float>(), rp, lexp, docp, lpp, pwp, ppip, perp, dmp,
            dwin.data_ptr<float>(), ddel.data_ptr<float>(), ddnorm_w.data_ptr<float>(),
            ddg_raw.data_ptr<float>(), ddg_up_w.data_ptr<float>(), ddg_up_b.data_ptr<float>(),
            dxp, drp, dbp, dlpp, H, N
        );
    } else {
        mixer_post_pointer_v4_fused_dg_bwd_kernel<XT, DMT, DH, false><<<grid, 256, 0, stream>>>(
            xp, delta.data_ptr<float>(), dnorm_w.data_ptr<float>(),
            dg_raw.data_ptr<float>(), dg_up_w.data_ptr<float>(), dg_up_b.data_ptr<float>(),
            dinv_rms.data_ptr<float>(), rp, lexp, docp, lpp, pwp, ppip, perp, dmp,
            dwin.data_ptr<float>(), ddel.data_ptr<float>(), ddnorm_w.data_ptr<float>(),
            ddg_raw.data_ptr<float>(), ddg_up_w.data_ptr<float>(), ddg_up_b.data_ptr<float>(),
            dxp, drp, dbp, dlpp, H, N
        );
    }
}

static void validate_mixer_pre_inputs(
    const torch::Tensor& qkv, const torch::Tensor& v0, const torch::Tensor& v0_logit,
    const torch::Tensor& cos_t, const torch::Tensor& sin_t, const torch::Tensor& doc_id,
    const torch::Tensor& q_wa, const torch::Tensor& q_ba, const torch::Tensor& q_wb, const torch::Tensor& q_bb,
    const torch::Tensor& q_wc, const torch::Tensor& q_bc, const torch::Tensor& q_m2, const torch::Tensor& q_m3,
    const torch::Tensor& k_wa, const torch::Tensor& k_ba, const torch::Tensor& k_wb, const torch::Tensor& k_bb,
    const torch::Tensor& k_wc, const torch::Tensor& k_bc, const torch::Tensor& k_m2, const torch::Tensor& k_m3,
    const torch::Tensor& v_w, const torch::Tensor& v_b,
    int H, bool has_v0,
    int& B_out, int& N_out, int& D_out, int& dim_out
) {
    const auto dev = qkv.device();
    check_cuda_fp(qkv, dev, "qkv");
    TORCH_CHECK(qkv.dim() == 3, "qkv must be 3D [B, N, 3*dim]");
    TORCH_CHECK(H > 0, "H must be > 0, got ", H);
    int64_t B64 = qkv.size(0);
    int64_t N64 = qkv.size(1);
    int64_t qkv_dim64 = qkv.size(2);
    TORCH_CHECK(B64 >= 0 && B64 <= 65535 && N64 >= 0 && N64 <= MAX_V4_SEQ_LEN,
                "Invalid [B, N] = [", B64, ", ", N64, "]");
    TORCH_CHECK(qkv_dim64 > 0 && (qkv_dim64 % (3LL * H)) == 0, "qkv.size(2) must be divisible by 3*H");
    int64_t D64 = qkv_dim64 / (3LL * H);
    TORCH_CHECK(D64 == 32 || D64 == 64, "D must be 32 or 64, got ", D64);
    int64_t dim64 = static_cast<int64_t>(H) * D64;
    TORCH_CHECK(B64 * H <= 2147483647LL, "B*H exceeds grid.x limit");

    check_cuda_f32(cos_t, dev, "cos_t");
    check_cuda_f32(sin_t, dev, "sin_t");
    TORCH_CHECK(cos_t.dim() == 2 && sin_t.dim() == 2 &&
                cos_t.size(0) >= N64 && sin_t.size(0) >= N64 &&
                cos_t.size(1) == D64 / 2 && sin_t.size(1) == D64 / 2,
                "cos_t/sin_t must have shape [>=N, D/2]");
    check_cuda_i64(doc_id, dev, "doc_id");
    TORCH_CHECK(doc_id.sizes() == torch::IntArrayRef({B64, N64}), "doc_id must have shape [B, N]");

    if (has_v0) {
        check_cuda_fp(v0, dev, "v0");
        TORCH_CHECK(v0.sizes() == torch::IntArrayRef({B64, N64, dim64}), "v0 must have shape [B, N, dim]");
        check_cuda_f32(v0_logit, dev, "v0_logit");
        TORCH_CHECK(v0_logit.sizes() == torch::IntArrayRef({H}), "v0_logit must have shape [H]");
    }

    auto chk_w = [&](const torch::Tensor& w, const char* nm) {
        check_cuda_f32(w, dev, nm);
        TORCH_CHECK(w.sizes() == torch::IntArrayRef({dim64, 4}), nm, " must have shape [dim, 4]");
    };
    auto chk_b = [&](const torch::Tensor& b, const char* nm) {
        check_cuda_f32(b, dev, nm);
        TORCH_CHECK(b.sizes() == torch::IntArrayRef({dim64}), nm, " must have shape [dim]");
    };
    chk_w(q_wa, "q_wa"); chk_b(q_ba, "q_ba");
    chk_w(q_wb, "q_wb"); chk_b(q_bb, "q_bb");
    chk_w(q_wc, "q_wc"); chk_b(q_bc, "q_bc");
    chk_b(q_m2, "q_m2"); chk_b(q_m3, "q_m3");
    chk_w(k_wa, "k_wa"); chk_b(k_ba, "k_ba");
    chk_w(k_wb, "k_wb"); chk_b(k_bb, "k_bb");
    chk_w(k_wc, "k_wc"); chk_b(k_bc, "k_bc");
    chk_b(k_m2, "k_m2"); chk_b(k_m3, "k_m3");
    chk_w(v_w, "v_w");   chk_b(v_b, "v_b");

    B_out = static_cast<int>(B64);
    N_out = static_cast<int>(N64);
    D_out = static_cast<int>(D64);
    dim_out = static_cast<int>(dim64);
}

static void validate_post_common(
    const torch::Tensor& x_norm, const torch::Tensor& ref_4d, const torch::Tensor& dnorm_w,
    const torch::Tensor& route, const torch::Tensor& is_lex, const torch::Tensor& doc_id,
    bool has_pointer, int max_dim,
    int& B_out, int& H_out, int& N_out, int& DH_out
) {
    const auto dev = x_norm.device();
    check_cuda_fp(x_norm, dev, "x_norm");
    check_cuda_f32(ref_4d, dev, "delta/window");
    TORCH_CHECK(ref_4d.dim() == 4, "window/delta must be 4D [B, H, N, DH]");
    int64_t B64 = ref_4d.size(0), H64 = ref_4d.size(1), N64 = ref_4d.size(2), DH64 = ref_4d.size(3);
    TORCH_CHECK(B64 >= 0 && B64 <= 65535 && H64 > 0 && N64 >= 0 && N64 <= MAX_V4_SEQ_LEN,
                "Invalid [B, H, N] in post-mixer");
    TORCH_CHECK(DH64 == 32 || DH64 == 64, "DH must be 32 or 64, got ", DH64);
    int64_t dim64 = H64 * DH64;
    TORCH_CHECK(dim64 <= max_dim, "H*DH=", dim64, " exceeds kernel limit ", max_dim);
    TORCH_CHECK(x_norm.sizes() == torch::IntArrayRef({B64, N64, dim64}),
                "x_norm must have shape [B, N, H*DH]");
    check_cuda_f32(dnorm_w, dev, "dnorm_w");
    // PerHeadRMSNorm.weight has shape [H, DH] (also accept flat [H*DH]) (closes C1-R2!)
    TORCH_CHECK(
        dnorm_w.sizes() == torch::IntArrayRef({H64, DH64}) ||
        dnorm_w.sizes() == torch::IntArrayRef({dim64}),
        "dnorm_w must have shape [H, DH] or [H*DH]"
    );
    if (has_pointer) {
        check_cuda_i64(route, dev, "route");
        check_cuda_u8(is_lex, dev, "is_lex");
        check_cuda_i64(doc_id, dev, "doc_id");
        TORCH_CHECK(route.sizes() == torch::IntArrayRef({B64, N64, 2}), "route must have shape [B, N, 2]");
        TORCH_CHECK(is_lex.sizes() == torch::IntArrayRef({B64, N64}), "is_lex must have shape [B, N]");
        TORCH_CHECK(doc_id.sizes() == torch::IntArrayRef({B64, N64}), "doc_id must have shape [B, N]");
    }
    B_out = static_cast<int>(B64);
    H_out = static_cast<int>(H64);
    N_out = static_cast<int>(N64);
    DH_out = static_cast<int>(DH64);
}

}  // namespace

std::vector<torch::Tensor> mk_pointer_logprefix_v4_fwd(
    torch::Tensor keep_logit, torch::Tensor is_lex, torch::Tensor doc_id
) {
    TORCH_CHECK(keep_logit.is_cuda(), "keep_logit must be on CUDA");
    c10::cuda::CUDAGuard guard(keep_logit.device());
    const auto dev = keep_logit.device();
    check_cuda_f32(keep_logit, dev, "keep_logit");
    check_cuda_u8(is_lex, dev, "is_lex");
    check_cuda_i64(doc_id, dev, "doc_id");
    TORCH_CHECK(keep_logit.dim() == 2 && is_lex.sizes() == keep_logit.sizes() && doc_id.sizes() == keep_logit.sizes());
    auto keep_out = torch::empty_like(keep_logit);
    auto log_pref = torch::empty(keep_logit.sizes(), keep_logit.options().dtype(torch::kFloat64));
    auto stream = at::cuda::getCurrentCUDAStream(keep_logit.get_device()).stream();
    launch_logprefix_v4_fwd(keep_logit, is_lex, doc_id, keep_out, log_pref, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {keep_out, log_pref};
}

torch::Tensor mk_pointer_logprefix_v4_bwd(
    torch::Tensor keep_in, torch::Tensor d_lp_in, torch::Tensor is_lex, torch::Tensor doc_id
) {
    TORCH_CHECK(keep_in.is_cuda(), "keep_in must be on CUDA");
    c10::cuda::CUDAGuard guard(keep_in.device());
    const auto dev = keep_in.device();
    check_cuda_f32(keep_in, dev, "keep_in");
    TORCH_CHECK(d_lp_in.is_cuda() && d_lp_in.device() == dev && d_lp_in.is_contiguous() &&
                (d_lp_in.scalar_type() == torch::kFloat32 || d_lp_in.scalar_type() == torch::kFloat64),
                "d_lp_in must be contiguous CUDA float32 or float64 on same device");
    check_cuda_u8(is_lex, dev, "is_lex");
    check_cuda_i64(doc_id, dev, "doc_id");
    TORCH_CHECK(keep_in.dim() == 2 && d_lp_in.sizes() == keep_in.sizes() &&
                is_lex.sizes() == keep_in.sizes() && doc_id.sizes() == keep_in.sizes());
    auto d_lp_f64 = (d_lp_in.scalar_type() == torch::kFloat64) ? d_lp_in : d_lp_in.to(torch::kFloat64).contiguous();
    auto d_keep_logit = torch::empty_like(keep_in);
    auto stream = at::cuda::getCurrentCUDAStream(keep_in.get_device()).stream();
    launch_logprefix_v4_bwd(keep_in, d_lp_f64, is_lex, doc_id, d_keep_logit, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return d_keep_logit;
}

std::vector<torch::Tensor> mk_delta_gates_act_v4_fwd(
    torch::Tensor raw, torch::Tensor is_lex, torch::Tensor doc_id,
    double cap, double beta_max, int n_protected_heads, bool delta_lag_keys
) {
    TORCH_CHECK(raw.is_cuda(), "raw must be on CUDA");
    c10::cuda::CUDAGuard guard(raw.device());
    const auto dev = raw.device();
    check_cuda_f32(raw, dev, "raw");
    check_cuda_u8(is_lex, dev, "is_lex");
    check_cuda_i64(doc_id, dev, "doc_id");
    TORCH_CHECK(raw.dim() == 3 && raw.size(2) > 0 && (raw.size(2) % 2) == 0, "raw must be [B, N, 2*H] with H>0");
    int64_t B64 = raw.size(0), N64 = raw.size(1), H64 = raw.size(2) / 2;
    TORCH_CHECK(B64 >= 0 && B64 <= 65535 && N64 >= 0 && N64 <= MAX_V4_SEQ_LEN &&
                H64 > 0 && H64 <= 65535 && B64 * H64 <= 2147483647LL,
                "Invalid [B, N, H] in delta_gates_act_v4_fwd");
    TORCH_CHECK(is_lex.sizes() == torch::IntArrayRef({B64, N64}) && doc_id.sizes() == torch::IntArrayRef({B64, N64}));
    int B = static_cast<int>(B64), N = static_cast<int>(N64), H = static_cast<int>(H64);
    auto a_out = torch::empty({B, H, N}, raw.options());
    auto b_out = torch::empty({B, H, N}, raw.options());
    int64_t total = B64 * H64 * N64;
    if (total > 0) {
        int64_t blocks64 = (total + 255) / 256;
        TORCH_CHECK(blocks64 <= 2147483647LL, "grid blocks overflow");
        auto stream = at::cuda::getCurrentCUDAStream(raw.get_device()).stream();
        delta_gates_act_v4_fwd_kernel<<<static_cast<int>(blocks64), 256, 0, stream>>>(
            raw.data_ptr<float>(), u8_ptr(is_lex), doc_id.data_ptr<int64_t>(),
            a_out.data_ptr<float>(), b_out.data_ptr<float>(),
            B, H, N, static_cast<float>(cap), static_cast<float>(beta_max),
            n_protected_heads, delta_lag_keys
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {a_out, b_out};
}

torch::Tensor mk_delta_gates_act_v4_bwd(
    torch::Tensor raw, torch::Tensor is_lex, torch::Tensor doc_id,
    torch::Tensor da, torch::Tensor db,
    double cap, double beta_max, int n_protected_heads, bool delta_lag_keys
) {
    TORCH_CHECK(raw.is_cuda(), "raw must be on CUDA");
    c10::cuda::CUDAGuard guard(raw.device());
    const auto dev = raw.device();
    check_cuda_f32(raw, dev, "raw");
    check_cuda_u8(is_lex, dev, "is_lex");
    check_cuda_i64(doc_id, dev, "doc_id");
    check_cuda_f32(da, dev, "da");
    check_cuda_f32(db, dev, "db");
    TORCH_CHECK(raw.dim() == 3 && raw.size(2) > 0 && (raw.size(2) % 2) == 0, "raw must be [B, N, 2*H] with H>0");
    int64_t B64 = raw.size(0), N64 = raw.size(1), H64 = raw.size(2) / 2;
    TORCH_CHECK(B64 >= 0 && B64 <= 65535 && N64 >= 0 && N64 <= MAX_V4_SEQ_LEN &&
                H64 > 0 && H64 <= 65535 && B64 * H64 <= 2147483647LL,
                "Invalid [B, N, H] in delta_gates_act_v4_bwd");
    TORCH_CHECK(is_lex.sizes() == torch::IntArrayRef({B64, N64}) && doc_id.sizes() == torch::IntArrayRef({B64, N64}));
    TORCH_CHECK(da.sizes() == torch::IntArrayRef({B64, H64, N64}) && db.sizes() == torch::IntArrayRef({B64, H64, N64}));
    int B = static_cast<int>(B64), N = static_cast<int>(N64), H = static_cast<int>(H64);
    auto draw = torch::empty_like(raw);
    int64_t total = B64 * H64 * N64;
    if (total > 0) {
        int64_t blocks64 = (total + 255) / 256;
        TORCH_CHECK(blocks64 <= 2147483647LL, "grid blocks overflow");
        auto stream = at::cuda::getCurrentCUDAStream(raw.get_device()).stream();
        delta_gates_act_v4_bwd_kernel<<<static_cast<int>(blocks64), 256, 0, stream>>>(
            raw.data_ptr<float>(), u8_ptr(is_lex), doc_id.data_ptr<int64_t>(),
            da.data_ptr<float>(), db.data_ptr<float>(), draw.data_ptr<float>(),
            B, H, N, static_cast<float>(cap), static_cast<float>(beta_max),
            n_protected_heads, delta_lag_keys
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return draw;
}

std::vector<torch::Tensor> mk_mixer_pre_v4_fwd(
    torch::Tensor qkv, torch::Tensor v0, torch::Tensor v0_logit,
    torch::Tensor cos_t, torch::Tensor sin_t, torch::Tensor doc_id,
    torch::Tensor q_wa, torch::Tensor q_ba, torch::Tensor q_wb, torch::Tensor q_bb,
    torch::Tensor q_wc, torch::Tensor q_bc, torch::Tensor q_m2, torch::Tensor q_m3,
    torch::Tensor k_wa, torch::Tensor k_ba, torch::Tensor k_wb, torch::Tensor k_bb,
    torch::Tensor k_wc, torch::Tensor k_bc, torch::Tensor k_m2, torch::Tensor k_m3,
    torch::Tensor v_w, torch::Tensor v_b,
    int H, bool has_v0, bool delta_lag_keys
) {
    TORCH_CHECK(qkv.is_cuda(), "qkv must be on CUDA");
    c10::cuda::CUDAGuard guard(qkv.device());
    int B = 0, N = 0, D = 0, dim = 0;
    validate_mixer_pre_inputs(
        qkv, v0, v0_logit, cos_t, sin_t, doc_id,
        q_wa, q_ba, q_wb, q_bb, q_wc, q_bc, q_m2, q_m3,
        k_wa, k_ba, k_wb, k_bb, k_wc, k_bc, k_m2, k_m3,
        v_w, v_b, H, has_v0, B, N, D, dim
    );
    auto opts_f = qkv.options().dtype(torch::kFloat32);
    auto q_win = torch::empty({B, H, N, D}, opts_f);
    auto k_win = torch::empty({B, H, N, D}, opts_f);
    auto v_win = torch::empty({B, H, N, D}, opts_f);
    auto q_del = torch::empty({B, H, N, D}, opts_f);
    auto k_del = torch::empty({B, H, N, D}, opts_f);
    auto v_del = torch::empty({B, H, N, D}, opts_f);
    if (B == 0 || N == 0) return {q_win, k_win, v_win, q_del, k_del, v_del};
    auto v0_f = has_v0 ? v0.to(torch::kFloat32).contiguous() : torch::Tensor();
    auto stream = at::cuda::getCurrentCUDAStream(qkv.get_device()).stream();
    dim3 grid(B * H, (N + 31) / 32);
    auto run = [&](auto dummy_t) {
        using T = decltype(dummy_t);
        const T* qkvp = reinterpret_cast<const T*>(qkv.data_ptr());
        const float* v0p = has_v0 ? v0_f.data_ptr<float>() : nullptr;
        const float* v0lp = has_v0 ? v0_logit.data_ptr<float>() : nullptr;
        if (D == 64) {
            mixer_pre_v4_fwd_kernel<T, 64><<<grid, 256, 0, stream>>>(
                qkvp, v0p, v0lp, cos_t.data_ptr<float>(), sin_t.data_ptr<float>(), doc_id.data_ptr<int64_t>(),
                q_wa.data_ptr<float>(), q_ba.data_ptr<float>(), q_wb.data_ptr<float>(), q_bb.data_ptr<float>(),
                q_wc.data_ptr<float>(), q_bc.data_ptr<float>(), q_m2.data_ptr<float>(), q_m3.data_ptr<float>(),
                k_wa.data_ptr<float>(), k_ba.data_ptr<float>(), k_wb.data_ptr<float>(), k_bb.data_ptr<float>(),
                k_wc.data_ptr<float>(), k_bc.data_ptr<float>(), k_m2.data_ptr<float>(), k_m3.data_ptr<float>(),
                v_w.data_ptr<float>(), v_b.data_ptr<float>(),
                q_win.data_ptr<float>(), k_win.data_ptr<float>(), v_win.data_ptr<float>(),
                q_del.data_ptr<float>(), k_del.data_ptr<float>(), v_del.data_ptr<float>(),
                B, H, N, has_v0, delta_lag_keys
            );
        } else {
            mixer_pre_v4_fwd_kernel<T, 32><<<grid, 256, 0, stream>>>(
                qkvp, v0p, v0lp, cos_t.data_ptr<float>(), sin_t.data_ptr<float>(), doc_id.data_ptr<int64_t>(),
                q_wa.data_ptr<float>(), q_ba.data_ptr<float>(), q_wb.data_ptr<float>(), q_bb.data_ptr<float>(),
                q_wc.data_ptr<float>(), q_bc.data_ptr<float>(), q_m2.data_ptr<float>(), q_m3.data_ptr<float>(),
                k_wa.data_ptr<float>(), k_ba.data_ptr<float>(), k_wb.data_ptr<float>(), k_bb.data_ptr<float>(),
                k_wc.data_ptr<float>(), k_bc.data_ptr<float>(), k_m2.data_ptr<float>(), k_m3.data_ptr<float>(),
                v_w.data_ptr<float>(), v_b.data_ptr<float>(),
                q_win.data_ptr<float>(), k_win.data_ptr<float>(), v_win.data_ptr<float>(),
                q_del.data_ptr<float>(), k_del.data_ptr<float>(), v_del.data_ptr<float>(),
                B, H, N, has_v0, delta_lag_keys
            );
        }
    };
    if (qkv.scalar_type() == torch::kFloat16) run(__half{});
    else run(float{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_win, k_win, v_win, q_del, k_del, v_del};
}

std::vector<torch::Tensor> mk_mixer_pre_v4_bwd(
    torch::Tensor qkv, torch::Tensor v0, torch::Tensor v0_logit,
    torch::Tensor cos_t, torch::Tensor sin_t, torch::Tensor doc_id,
    torch::Tensor q_wa, torch::Tensor q_ba, torch::Tensor q_wb, torch::Tensor q_bb,
    torch::Tensor q_wc, torch::Tensor q_bc, torch::Tensor q_m2, torch::Tensor q_m3,
    torch::Tensor k_wa, torch::Tensor k_ba, torch::Tensor k_wb, torch::Tensor k_bb,
    torch::Tensor k_wc, torch::Tensor k_bc, torch::Tensor k_m2, torch::Tensor k_m3,
    torch::Tensor v_w, torch::Tensor v_b,
    torch::Tensor dq_win, torch::Tensor dk_win, torch::Tensor dv_win,
    torch::Tensor dq_del, torch::Tensor dk_del, torch::Tensor dv_del,
    int H, bool has_v0, bool delta_lag_keys
) {
    TORCH_CHECK(qkv.is_cuda(), "qkv must be on CUDA");
    c10::cuda::CUDAGuard guard(qkv.device());
    const auto dev = qkv.device();
    int B = 0, N = 0, D = 0, dim = 0;
    validate_mixer_pre_inputs(
        qkv, v0, v0_logit, cos_t, sin_t, doc_id,
        q_wa, q_ba, q_wb, q_bb, q_wc, q_bc, q_m2, q_m3,
        k_wa, k_ba, k_wb, k_bb, k_wc, k_bc, k_m2, k_m3,
        v_w, v_b, H, has_v0, B, N, D, dim
    );
    auto chk_g = [&](const torch::Tensor& g, const char* nm) {
        check_cuda_f32(g, dev, nm);
        TORCH_CHECK(g.sizes() == torch::IntArrayRef({B, H, N, D}), nm, " must have shape [B, H, N, D]");
    };
    chk_g(dq_win, "dq_win"); chk_g(dk_win, "dk_win"); chk_g(dv_win, "dv_win");
    chk_g(dq_del, "dq_del"); chk_g(dk_del, "dk_del"); chk_g(dv_del, "dv_del");

    auto opts_f = qkv.options().dtype(torch::kFloat32);
    auto dqkv = torch::empty_like(qkv);
    auto dv0 = has_v0 ? torch::empty({B, N, dim}, opts_f) : torch::empty({0}, opts_f);
    auto dv0l = has_v0 ? torch::zeros({H}, opts_f) : torch::empty({0}, opts_f);
    auto dq_wa = torch::zeros_like(q_wa), dq_ba = torch::zeros_like(q_ba);
    auto dq_wb = torch::zeros_like(q_wb), dq_bb = torch::zeros_like(q_bb);
    auto dq_wc = torch::zeros_like(q_wc), dq_bc = torch::zeros_like(q_bc);
    auto dq_m2 = torch::zeros_like(q_m2), dq_m3 = torch::zeros_like(q_m3);
    auto dk_wa = torch::zeros_like(k_wa), dk_ba = torch::zeros_like(k_ba);
    auto dk_wb = torch::zeros_like(k_wb), dk_bb = torch::zeros_like(k_bb);
    auto dk_wc = torch::zeros_like(k_wc), dk_bc = torch::zeros_like(k_bc);
    auto dk_m2 = torch::zeros_like(k_m2), dk_m3 = torch::zeros_like(k_m3);
    auto dv_w = torch::zeros_like(v_w), dv_b = torch::zeros_like(v_b);
    if (B > 0 && N > 0) {
        auto v0_f = has_v0 ? v0.to(torch::kFloat32).contiguous() : torch::Tensor();
        auto stream = at::cuda::getCurrentCUDAStream(qkv.get_device()).stream();
        dim3 grid(B * H, (N + 23) / 24);
        auto run = [&](auto dummy_t) {
            using T = decltype(dummy_t);
            const T* qkvp = reinterpret_cast<const T*>(qkv.data_ptr());
            const float* v0p = has_v0 ? v0_f.data_ptr<float>() : nullptr;
            const float* v0lp = has_v0 ? v0_logit.data_ptr<float>() : nullptr;
            T* dqkvp = reinterpret_cast<T*>(dqkv.data_ptr());
            float* dv0p = has_v0 ? dv0.data_ptr<float>() : nullptr;
            float* dv0lp = has_v0 ? dv0l.data_ptr<float>() : nullptr;
            if (D == 64) {
                mixer_pre_v4_bwd_kernel<T, 64><<<grid, 256, 0, stream>>>(
                    qkvp, v0p, v0lp, cos_t.data_ptr<float>(), sin_t.data_ptr<float>(), doc_id.data_ptr<int64_t>(),
                    q_wa.data_ptr<float>(), q_ba.data_ptr<float>(), q_wb.data_ptr<float>(), q_bb.data_ptr<float>(),
                    q_wc.data_ptr<float>(), q_bc.data_ptr<float>(), q_m2.data_ptr<float>(), q_m3.data_ptr<float>(),
                    k_wa.data_ptr<float>(), k_ba.data_ptr<float>(), k_wb.data_ptr<float>(), k_bb.data_ptr<float>(),
                    k_wc.data_ptr<float>(), k_bc.data_ptr<float>(), k_m2.data_ptr<float>(), k_m3.data_ptr<float>(),
                    v_w.data_ptr<float>(), v_b.data_ptr<float>(),
                    dq_win.data_ptr<float>(), dk_win.data_ptr<float>(), dv_win.data_ptr<float>(),
                    dq_del.data_ptr<float>(), dk_del.data_ptr<float>(), dv_del.data_ptr<float>(),
                    dqkvp, dv0p, dv0lp,
                    dq_wa.data_ptr<float>(), dq_ba.data_ptr<float>(), dq_wb.data_ptr<float>(), dq_bb.data_ptr<float>(),
                    dq_wc.data_ptr<float>(), dq_bc.data_ptr<float>(), dq_m2.data_ptr<float>(), dq_m3.data_ptr<float>(),
                    dk_wa.data_ptr<float>(), dk_ba.data_ptr<float>(), dk_wb.data_ptr<float>(), dk_bb.data_ptr<float>(),
                    dk_wc.data_ptr<float>(), dk_bc.data_ptr<float>(), dk_m2.data_ptr<float>(), dk_m3.data_ptr<float>(),
                    dv_w.data_ptr<float>(), dv_b.data_ptr<float>(),
                    B, H, N, has_v0, delta_lag_keys
                );
            } else {
                mixer_pre_v4_bwd_kernel<T, 32><<<grid, 256, 0, stream>>>(
                    qkvp, v0p, v0lp, cos_t.data_ptr<float>(), sin_t.data_ptr<float>(), doc_id.data_ptr<int64_t>(),
                    q_wa.data_ptr<float>(), q_ba.data_ptr<float>(), q_wb.data_ptr<float>(), q_bb.data_ptr<float>(),
                    q_wc.data_ptr<float>(), q_bc.data_ptr<float>(), q_m2.data_ptr<float>(), q_m3.data_ptr<float>(),
                    k_wa.data_ptr<float>(), k_ba.data_ptr<float>(), k_wb.data_ptr<float>(), k_bb.data_ptr<float>(),
                    k_wc.data_ptr<float>(), k_bc.data_ptr<float>(), k_m2.data_ptr<float>(), k_m3.data_ptr<float>(),
                    v_w.data_ptr<float>(), v_b.data_ptr<float>(),
                    dq_win.data_ptr<float>(), dk_win.data_ptr<float>(), dv_win.data_ptr<float>(),
                    dq_del.data_ptr<float>(), dk_del.data_ptr<float>(), dv_del.data_ptr<float>(),
                    dqkvp, dv0p, dv0lp,
                    dq_wa.data_ptr<float>(), dq_ba.data_ptr<float>(), dq_wb.data_ptr<float>(), dq_bb.data_ptr<float>(),
                    dq_wc.data_ptr<float>(), dq_bc.data_ptr<float>(), dq_m2.data_ptr<float>(), dq_m3.data_ptr<float>(),
                    dk_wa.data_ptr<float>(), dk_ba.data_ptr<float>(), dk_wb.data_ptr<float>(), dk_bb.data_ptr<float>(),
                    dk_wc.data_ptr<float>(), dk_bc.data_ptr<float>(), dk_m2.data_ptr<float>(), dk_m3.data_ptr<float>(),
                    dv_w.data_ptr<float>(), dv_b.data_ptr<float>(),
                    B, H, N, has_v0, delta_lag_keys
                );
            }
        };
        if (qkv.scalar_type() == torch::kFloat16) run(__half{});
        else run(float{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {
        dqkv, dv0, dv0l,
        dq_wa, dq_ba, dq_wb, dq_bb, dq_wc, dq_bc, dq_m2, dq_m3,
        dk_wa, dk_ba, dk_wb, dk_bb, dk_wc, dk_bc, dk_m2, dk_m3,
        dv_w, dv_b
    };
}

std::vector<torch::Tensor> mk_window_v4_event_fwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor null_k,
    torch::Tensor doc_id, torch::Tensor event_id, int W, bool save_lse
) {
    TORCH_CHECK(q.is_cuda(), "q must be on CUDA");
    c10::cuda::CUDAGuard guard(q.device());
    const auto dev = q.device();
    q = ensure_16b_aligned(q);
    k = ensure_16b_aligned(k);
    v = ensure_16b_aligned(v);
    null_k = ensure_16b_aligned(null_k);
    check_cuda_f32(q, dev, "q"); check_cuda_f32(k, dev, "k"); check_cuda_f32(v, dev, "v"); check_cuda_f32(null_k, dev, "null_k");
    check_cuda_i64(doc_id, dev, "doc_id"); check_cuda_i64(event_id, dev, "event_id");
    TORCH_CHECK(q.dim() == 4 && W >= 1 && W <= 32, "q must be 4D and W in [1, 32]");
    int64_t B64 = q.size(0), H64 = q.size(1), N64 = q.size(2), D64 = q.size(3);
    TORCH_CHECK(B64 >= 0 && H64 > 0 && N64 >= 0 && N64 <= MAX_V4_SEQ_LEN && (D64 == 32 || D64 == 64),
                "Invalid window shapes");
    TORCH_CHECK(B64 * H64 <= 2147483647LL, "B*H exceeds grid.x limit");
    TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(), "k, v must match q");
    TORCH_CHECK(null_k.sizes() == torch::IntArrayRef({H64, D64}), "null_k must be [H, D]");
    TORCH_CHECK(doc_id.sizes() == torch::IntArrayRef({B64, N64}) && event_id.sizes() == torch::IntArrayRef({B64, N64}),
                "doc_id, event_id must be [B, N]");
    int B = static_cast<int>(B64), H = static_cast<int>(H64), N = static_cast<int>(N64), D = static_cast<int>(D64);
    auto out = torch::empty_like(q);
    auto row_max = save_lse ? torch::empty({B, H, N}, q.options()) : torch::empty({0}, q.options());
    auto inv_sum = save_lse ? torch::empty({B, H, N}, q.options()) : torch::empty({0}, q.options());
    if (B == 0 || N == 0) return {out, row_max, inv_sum};
    float scale_log2 = (1.0f / sqrtf(static_cast<float>(D))) * 1.4426950408889634f;
    auto stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
    dim3 grid(B * H, (N + 31) / 32);
    float* rmp = save_lse ? row_max.data_ptr<float>() : nullptr;
    float* isp = save_lse ? inv_sum.data_ptr<float>() : nullptr;
    if (D == 64 && W <= 24) {
        if (save_lse) window_v4_event_fwd_kernel<64, 56, true><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
        else window_v4_event_fwd_kernel<64, 56, false><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
    } else if (D == 64) {
        if (save_lse) window_v4_event_fwd_kernel<64, 64, true><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
        else window_v4_event_fwd_kernel<64, 64, false><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
    } else if (W <= 24) {
        if (save_lse) window_v4_event_fwd_kernel<32, 56, true><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
        else window_v4_event_fwd_kernel<32, 56, false><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
    } else {
        if (save_lse) window_v4_event_fwd_kernel<32, 64, true><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
        else window_v4_event_fwd_kernel<32, 64, false><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), out.data_ptr<float>(), rmp, isp, H, N, W, scale_log2);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, row_max, inv_sum};
}

std::vector<torch::Tensor> mk_window_v4_event_bwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor null_k,
    torch::Tensor doc_id, torch::Tensor event_id,
    torch::Tensor out, torch::Tensor do_in, torch::Tensor row_max, torch::Tensor inv_sum, int W
) {
    TORCH_CHECK(q.is_cuda(), "q must be on CUDA");
    c10::cuda::CUDAGuard guard(q.device());
    const auto dev = q.device();
    q = ensure_16b_aligned(q); k = ensure_16b_aligned(k); v = ensure_16b_aligned(v);
    null_k = ensure_16b_aligned(null_k); out = ensure_16b_aligned(out); do_in = ensure_16b_aligned(do_in);
    check_cuda_f32(q, dev, "q"); check_cuda_f32(k, dev, "k"); check_cuda_f32(v, dev, "v"); check_cuda_f32(null_k, dev, "null_k");
    check_cuda_i64(doc_id, dev, "doc_id"); check_cuda_i64(event_id, dev, "event_id");
    check_cuda_f32(out, dev, "out"); check_cuda_f32(do_in, dev, "do_in");
    check_cuda_f32(row_max, dev, "row_max"); check_cuda_f32(inv_sum, dev, "inv_sum");
    TORCH_CHECK(q.dim() == 4 && W >= 1 && W <= 32, "q must be 4D and W in [1, 32]");
    int64_t B64 = q.size(0), H64 = q.size(1), N64 = q.size(2), D64 = q.size(3);
    TORCH_CHECK(B64 >= 0 && H64 > 0 && N64 >= 0 && N64 <= MAX_V4_SEQ_LEN && (D64 == 32 || D64 == 64),
                "Invalid window bwd shapes");
    TORCH_CHECK(B64 * H64 <= 2147483647LL, "B*H exceeds grid.x limit");
    TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes() && out.sizes() == q.sizes() && do_in.sizes() == q.sizes());
    TORCH_CHECK(null_k.sizes() == torch::IntArrayRef({H64, D64}));
    TORCH_CHECK(doc_id.sizes() == torch::IntArrayRef({B64, N64}) && event_id.sizes() == torch::IntArrayRef({B64, N64}));
    TORCH_CHECK(row_max.sizes() == torch::IntArrayRef({B64, H64, N64}) && inv_sum.sizes() == torch::IntArrayRef({B64, H64, N64}));
    int B = static_cast<int>(B64), H = static_cast<int>(H64), N = static_cast<int>(N64), D = static_cast<int>(D64);
    auto dq = torch::empty_like(q), dk = torch::empty_like(k), dv = torch::empty_like(v);
    auto dnull = torch::zeros_like(null_k);
    auto delta = torch::empty({B, H, N}, q.options());
    if (B == 0 || N == 0) return {dq, dk, dv, dnull};
    float scale = 1.0f / sqrtf(static_cast<float>(D));
    float scale_log2 = scale * 1.4426950408889634f;
    auto stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
    dim3 grid(B * H, (N + 31) / 32);
    if (D == 64 && W <= 24) {
        window_v4_event_bwd_dq_kernel<64, 56><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), out.data_ptr<float>(), do_in.data_ptr<float>(),
            row_max.data_ptr<float>(), inv_sum.data_ptr<float>(), dq.data_ptr<float>(), delta.data_ptr<float>(),
            dnull.data_ptr<float>(), H, N, W, scale, scale_log2);
        window_v4_event_bwd_dkv_kernel<64, 56><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), do_in.data_ptr<float>(),
            row_max.data_ptr<float>(), inv_sum.data_ptr<float>(), delta.data_ptr<float>(),
            dk.data_ptr<float>(), dv.data_ptr<float>(), H, N, W, scale, scale_log2);
    } else if (D == 64) {
        window_v4_event_bwd_dq_kernel<64, 64><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), out.data_ptr<float>(), do_in.data_ptr<float>(),
            row_max.data_ptr<float>(), inv_sum.data_ptr<float>(), dq.data_ptr<float>(), delta.data_ptr<float>(),
            dnull.data_ptr<float>(), H, N, W, scale, scale_log2);
        window_v4_event_bwd_dkv_kernel<64, 64><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), do_in.data_ptr<float>(),
            row_max.data_ptr<float>(), inv_sum.data_ptr<float>(), delta.data_ptr<float>(),
            dk.data_ptr<float>(), dv.data_ptr<float>(), H, N, W, scale, scale_log2);
    } else if (W <= 24) {
        window_v4_event_bwd_dq_kernel<32, 56><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), out.data_ptr<float>(), do_in.data_ptr<float>(),
            row_max.data_ptr<float>(), inv_sum.data_ptr<float>(), dq.data_ptr<float>(), delta.data_ptr<float>(),
            dnull.data_ptr<float>(), H, N, W, scale, scale_log2);
        window_v4_event_bwd_dkv_kernel<32, 56><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), do_in.data_ptr<float>(),
            row_max.data_ptr<float>(), inv_sum.data_ptr<float>(), delta.data_ptr<float>(),
            dk.data_ptr<float>(), dv.data_ptr<float>(), H, N, W, scale, scale_log2);
    } else {
        window_v4_event_bwd_dq_kernel<32, 64><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), null_k.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), out.data_ptr<float>(), do_in.data_ptr<float>(),
            row_max.data_ptr<float>(), inv_sum.data_ptr<float>(), dq.data_ptr<float>(), delta.data_ptr<float>(),
            dnull.data_ptr<float>(), H, N, W, scale, scale_log2);
        window_v4_event_bwd_dkv_kernel<32, 64><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
            doc_id.data_ptr<int64_t>(), event_id.data_ptr<int64_t>(), do_in.data_ptr<float>(),
            row_max.data_ptr<float>(), inv_sum.data_ptr<float>(), delta.data_ptr<float>(),
            dk.data_ptr<float>(), dv.data_ptr<float>(), H, N, W, scale, scale_log2);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv, dnull};
}

std::vector<torch::Tensor> mk_mixer_post_pointer_v4_fwd(
    torch::Tensor x_norm, torch::Tensor window, torch::Tensor delta,
    torch::Tensor dnorm_w, torch::Tensor dgate_val,
    torch::Tensor route, torch::Tensor is_lex, torch::Tensor doc_id,
    torch::Tensor keep_logit, torch::Tensor read_term, torch::Tensor bias_table,
    bool has_pointer, bool save_bwd
) {
    TORCH_CHECK(x_norm.is_cuda(), "x_norm must be on CUDA");
    c10::cuda::CUDAGuard guard(x_norm.device());
    const auto dev = x_norm.device();
    int B = 0, H = 0, N = 0, DH = 0;
    validate_post_common(x_norm, window, dnorm_w, route, is_lex, doc_id, has_pointer, 1024, B, H, N, DH);
    check_cuda_f32(delta, dev, "delta");
    TORCH_CHECK(delta.sizes() == window.sizes(), "delta must match window");
    check_cuda_f32(dgate_val, dev, "dgate_val");
    TORCH_CHECK(dgate_val.sizes() == torch::IntArrayRef({B, N, H * DH}), "dgate_val must be [B, N, H*DH]");
    if (has_pointer) {
        check_cuda_f32(keep_logit, dev, "keep_logit");
        check_cuda_f32(read_term, dev, "read_term");
        check_cuda_f32(bias_table, dev, "bias_table");
        TORCH_CHECK(keep_logit.sizes() == torch::IntArrayRef({B, N}) && read_term.sizes() == torch::IntArrayRef({B, N}));
        TORCH_CHECK(bias_table.sizes() == torch::IntArrayRef({3, 2}));
    }
    auto opts_f = window.options().dtype(torch::kFloat32);
    auto opts_d = window.options().dtype(torch::kFloat64);
    auto mixed = torch::empty_like(x_norm);
    auto dinv = save_bwd ? torch::empty({B, H, N}, opts_f) : torch::empty({0}, opts_f);
    auto keep = (has_pointer && save_bwd) ? torch::empty({B, N}, opts_f) : torch::empty({0}, opts_f);
    auto lpref = has_pointer ? torch::empty({B, N}, opts_d) : torch::empty({0}, opts_d);
    auto pw = (has_pointer && save_bwd) ? torch::empty({B, N, 2}, opts_f) : torch::empty({0}, opts_f);
    auto ppi = (has_pointer && save_bwd) ? torch::empty({B, N, 2}, opts_f) : torch::empty({0}, opts_f);
    auto per = (has_pointer && save_bwd) ? torch::empty({B, N, 2}, opts_f) : torch::empty({0}, opts_f);
    if (B == 0 || N == 0) return {mixed, dinv, keep, lpref, pw, ppi, per};
    auto stream = at::cuda::getCurrentCUDAStream(x_norm.get_device()).stream();
    if (has_pointer) {
        auto keep_tmp = save_bwd ? keep : torch::empty({B, N}, opts_f);
        launch_logprefix_v4_fwd(keep_logit, is_lex, doc_id, keep_tmp, lpref, stream);
    }
    // Grid X = token tiles, Grid Y = batch (closes H1 for N up to 1,048,576!)
    dim3 grid((N + 7) / 8, B);
    const int64_t* rp = has_pointer ? route.data_ptr<int64_t>() : nullptr;
    const uint8_t* lexp = has_pointer ? u8_ptr(is_lex) : nullptr;
    const int64_t* docp = has_pointer ? doc_id.data_ptr<int64_t>() : nullptr;
    const float* rtp = has_pointer ? read_term.data_ptr<float>() : nullptr;
    const float* btp = has_pointer ? bias_table.data_ptr<float>() : nullptr;
    const double* lpp = has_pointer ? lpref.data_ptr<double>() : nullptr;
    float* dinvp = save_bwd ? dinv.data_ptr<float>() : nullptr;
    float* pwp = (has_pointer && save_bwd) ? pw.data_ptr<float>() : nullptr;
    float* ppip = (has_pointer && save_bwd) ? ppi.data_ptr<float>() : nullptr;
    float* perp = (has_pointer && save_bwd) ? per.data_ptr<float>() : nullptr;
    if (x_norm.scalar_type() == torch::kFloat16) {
        if (DH == 64) launch_post_v4_fwd<__half, 64>(grid, stream, x_norm, window, delta, dnorm_w, dgate_val, rp, lexp, docp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
        else launch_post_v4_fwd<__half, 32>(grid, stream, x_norm, window, delta, dnorm_w, dgate_val, rp, lexp, docp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
    } else {
        if (DH == 64) launch_post_v4_fwd<float, 64>(grid, stream, x_norm, window, delta, dnorm_w, dgate_val, rp, lexp, docp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
        else launch_post_v4_fwd<float, 32>(grid, stream, x_norm, window, delta, dnorm_w, dgate_val, rp, lexp, docp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {mixed, dinv, keep, lpref, pw, ppi, per};
}

std::vector<torch::Tensor> mk_mixer_post_pointer_v4_bwd(
    torch::Tensor x_norm, torch::Tensor delta, torch::Tensor dnorm_w, torch::Tensor dgate_val,
    torch::Tensor dinv_rms, torch::Tensor route, torch::Tensor is_lex, torch::Tensor doc_id,
    torch::Tensor keep, torch::Tensor log_pref, torch::Tensor pw, torch::Tensor ppi, torch::Tensor per,
    torch::Tensor dmixed, bool has_pointer
) {
    TORCH_CHECK(x_norm.is_cuda(), "x_norm must be on CUDA");
    c10::cuda::CUDAGuard guard(x_norm.device());
    const auto dev = x_norm.device();
    int B = 0, H = 0, N = 0, DH = 0;
    validate_post_common(x_norm, delta, dnorm_w, route, is_lex, doc_id, has_pointer, 1024, B, H, N, DH);
    check_cuda_f32(dgate_val, dev, "dgate_val");
    check_cuda_f32(dinv_rms, dev, "dinv_rms");
    check_cuda_f32(dmixed, dev, "dmixed");
    TORCH_CHECK(dgate_val.sizes() == torch::IntArrayRef({B, N, H * DH}));
    TORCH_CHECK(dinv_rms.sizes() == torch::IntArrayRef({B, H, N}));
    TORCH_CHECK(dmixed.sizes() == torch::IntArrayRef({B, N, H * DH}));
    if (has_pointer) {
        check_cuda_f32(keep, dev, "keep");
        check_cuda_f64(log_pref, dev, "log_pref");
        check_cuda_f32(pw, dev, "pw");
        check_cuda_f32(ppi, dev, "ppi");
        check_cuda_f32(per, dev, "per");
        TORCH_CHECK(keep.sizes() == torch::IntArrayRef({B, N}) && log_pref.sizes() == torch::IntArrayRef({B, N}));
        TORCH_CHECK(pw.sizes() == torch::IntArrayRef({B, N, 2}) && ppi.sizes() == torch::IntArrayRef({B, N, 2}) &&
                    per.sizes() == torch::IntArrayRef({B, N, 2}));
    }
    auto opts_f = delta.options().dtype(torch::kFloat32);
    auto dwin = torch::empty_like(delta), ddel = torch::empty_like(delta);
    auto ddnw = torch::zeros_like(dnorm_w);
    auto ddgate = torch::empty_like(dgate_val);
    auto dx = has_pointer ? torch::zeros({B, N, H * DH}, opts_f) : torch::empty({0}, opts_f);
    auto dklog = has_pointer ? torch::empty({B, N}, opts_f) : torch::empty({0}, opts_f);
    auto dread = has_pointer ? torch::empty({B, N}, opts_f) : torch::empty({0}, opts_f);
    auto dbias = has_pointer ? torch::zeros({3, 2}, opts_f) : torch::empty({0}, opts_f);
    if (B == 0 || N == 0) return {dwin, ddel, ddnw, ddgate, dx, dklog, dread, dbias};
    auto opts_d = delta.options().dtype(torch::kFloat64);
    auto dlp = has_pointer ? torch::zeros({B, N}, opts_d) : torch::empty({0}, opts_d);
    auto stream = at::cuda::getCurrentCUDAStream(x_norm.get_device()).stream();
    dim3 grid(B, (N + 31) / 32);
    const int64_t* rp = has_pointer ? route.data_ptr<int64_t>() : nullptr;
    const uint8_t* lexp = has_pointer ? u8_ptr(is_lex) : nullptr;
    const int64_t* docp = has_pointer ? doc_id.data_ptr<int64_t>() : nullptr;
    const double* lpp = has_pointer ? log_pref.data_ptr<double>() : nullptr;
    const float* pwp = has_pointer ? pw.data_ptr<float>() : nullptr;
    const float* ppip = has_pointer ? ppi.data_ptr<float>() : nullptr;
    const float* perp = has_pointer ? per.data_ptr<float>() : nullptr;
    float* dxp = has_pointer ? dx.data_ptr<float>() : nullptr;
    float* drp = has_pointer ? dread.data_ptr<float>() : nullptr;
    float* dbp = has_pointer ? dbias.data_ptr<float>() : nullptr;
    double* dlpp = has_pointer ? dlp.data_ptr<double>() : nullptr;
    if (x_norm.scalar_type() == torch::kFloat16) {
        if (DH == 64) launch_post_v4_bwd<__half, 64>(grid, stream, x_norm, delta, dnorm_w, dgate_val, dinv_rms, rp, lexp, docp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnw, ddgate, dxp, drp, dbp, dlpp, H, N, has_pointer);
        else launch_post_v4_bwd<__half, 32>(grid, stream, x_norm, delta, dnorm_w, dgate_val, dinv_rms, rp, lexp, docp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnw, ddgate, dxp, drp, dbp, dlpp, H, N, has_pointer);
    } else {
        if (DH == 64) launch_post_v4_bwd<float, 64>(grid, stream, x_norm, delta, dnorm_w, dgate_val, dinv_rms, rp, lexp, docp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnw, ddgate, dxp, drp, dbp, dlpp, H, N, has_pointer);
        else launch_post_v4_bwd<float, 32>(grid, stream, x_norm, delta, dnorm_w, dgate_val, dinv_rms, rp, lexp, docp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnw, ddgate, dxp, drp, dbp, dlpp, H, N, has_pointer);
    }
    if (has_pointer) launch_logprefix_v4_bwd(keep, dlp, is_lex, doc_id, dklog, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dwin, ddel, ddnw, ddgate, dx, dklog, dread, dbias};
}

std::vector<torch::Tensor> mk_mixer_post_pointer_v4_fused_dg_fwd(
    torch::Tensor x_norm, torch::Tensor window, torch::Tensor delta,
    torch::Tensor dnorm_w, torch::Tensor dg_raw, torch::Tensor dg_up_w, torch::Tensor dg_up_b,
    torch::Tensor route, torch::Tensor is_lex, torch::Tensor doc_id,
    torch::Tensor keep_logit, torch::Tensor read_term, torch::Tensor bias_table,
    bool has_pointer, bool save_bwd, bool out_fp16
) {
    TORCH_CHECK(x_norm.is_cuda(), "x_norm must be on CUDA");
    c10::cuda::CUDAGuard guard(x_norm.device());
    const auto dev = x_norm.device();
    int B = 0, H = 0, N = 0, DH = 0;
    validate_post_common(x_norm, window, dnorm_w, route, is_lex, doc_id, has_pointer, 256, B, H, N, DH);
    check_cuda_f32(delta, dev, "delta");
    TORCH_CHECK(delta.sizes() == window.sizes(), "delta must match window");
    check_cuda_f32(dg_raw, dev, "dg_raw");
    check_cuda_f32(dg_up_w, dev, "dg_up_w");
    check_cuda_f32(dg_up_b, dev, "dg_up_b");
    TORCH_CHECK(dg_raw.sizes() == torch::IntArrayRef({B, N, 16}));
    TORCH_CHECK(dg_up_w.sizes() == torch::IntArrayRef({H * DH, 16}));
    TORCH_CHECK(dg_up_b.sizes() == torch::IntArrayRef({H * DH}));
    if (has_pointer) {
        check_cuda_f32(keep_logit, dev, "keep_logit");
        check_cuda_f32(read_term, dev, "read_term");
        check_cuda_f32(bias_table, dev, "bias_table");
        TORCH_CHECK(keep_logit.sizes() == torch::IntArrayRef({B, N}) && read_term.sizes() == torch::IntArrayRef({B, N}));
        TORCH_CHECK(bias_table.sizes() == torch::IntArrayRef({3, 2}));
    }
    auto opts_f = window.options().dtype(torch::kFloat32);
    auto opts_d = window.options().dtype(torch::kFloat64);
    auto out_dtype = out_fp16 ? torch::kFloat16 : x_norm.scalar_type();
    auto mixed = torch::empty({B, N, H * DH}, x_norm.options().dtype(out_dtype));
    auto dinv = save_bwd ? torch::empty({B, H, N}, opts_f) : torch::empty({0}, opts_f);
    auto keep = (has_pointer && save_bwd) ? torch::empty({B, N}, opts_f) : torch::empty({0}, opts_f);
    auto lpref = has_pointer ? torch::empty({B, N}, opts_d) : torch::empty({0}, opts_d);
    auto pw = (has_pointer && save_bwd) ? torch::empty({B, N, 2}, opts_f) : torch::empty({0}, opts_f);
    auto ppi = (has_pointer && save_bwd) ? torch::empty({B, N, 2}, opts_f) : torch::empty({0}, opts_f);
    auto per = (has_pointer && save_bwd) ? torch::empty({B, N, 2}, opts_f) : torch::empty({0}, opts_f);
    if (B == 0 || N == 0) return {mixed, dinv, keep, lpref, pw, ppi, per};
    auto stream = at::cuda::getCurrentCUDAStream(x_norm.get_device()).stream();
    if (has_pointer) {
        auto keep_tmp = save_bwd ? keep : torch::empty({B, N}, opts_f);
        launch_logprefix_v4_fwd(keep_logit, is_lex, doc_id, keep_tmp, lpref, stream);
    }
    dim3 grid(B, (N + 31) / 32);
    const int64_t* rp = has_pointer ? route.data_ptr<int64_t>() : nullptr;
    const uint8_t* lexp = has_pointer ? u8_ptr(is_lex) : nullptr;
    const int64_t* docp = has_pointer ? doc_id.data_ptr<int64_t>() : nullptr;
    const float* rtp = has_pointer ? read_term.data_ptr<float>() : nullptr;
    const float* btp = has_pointer ? bias_table.data_ptr<float>() : nullptr;
    const double* lpp = has_pointer ? lpref.data_ptr<double>() : nullptr;
    float* dinvp = save_bwd ? dinv.data_ptr<float>() : nullptr;
    float* pwp = (has_pointer && save_bwd) ? pw.data_ptr<float>() : nullptr;
    float* ppip = (has_pointer && save_bwd) ? ppi.data_ptr<float>() : nullptr;
    float* perp = (has_pointer && save_bwd) ? per.data_ptr<float>() : nullptr;
    bool x16 = (x_norm.scalar_type() == torch::kFloat16);
    bool o16 = (out_dtype == torch::kFloat16);
    if (x16 && o16) {
        if (DH == 64) launch_post_v4_fused_dg_fwd<__half, __half, 64>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, lexp, docp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
        else launch_post_v4_fused_dg_fwd<__half, __half, 32>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, lexp, docp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
    } else if (!x16 && o16) {
        if (DH == 64) launch_post_v4_fused_dg_fwd<float, __half, 64>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, lexp, docp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
        else launch_post_v4_fused_dg_fwd<float, __half, 32>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, lexp, docp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
    } else if (x16 && !o16) {
        if (DH == 64) launch_post_v4_fused_dg_fwd<__half, float, 64>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, lexp, docp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
        else launch_post_v4_fused_dg_fwd<__half, float, 32>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, lexp, docp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
    } else {
        if (DH == 64) launch_post_v4_fused_dg_fwd<float, float, 64>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, lexp, docp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
        else launch_post_v4_fused_dg_fwd<float, float, 32>(grid, stream, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, rp, lexp, docp, rtp, btp, lpp, mixed, dinvp, pwp, ppip, perp, H, N, has_pointer, save_bwd);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {mixed, dinv, keep, lpref, pw, ppi, per};
}

std::vector<torch::Tensor> mk_mixer_post_pointer_v4_fused_dg_bwd(
    torch::Tensor x_norm, torch::Tensor delta, torch::Tensor dnorm_w,
    torch::Tensor dg_raw, torch::Tensor dg_up_w, torch::Tensor dg_up_b,
    torch::Tensor dinv_rms, torch::Tensor route, torch::Tensor is_lex, torch::Tensor doc_id,
    torch::Tensor keep, torch::Tensor log_pref, torch::Tensor pw, torch::Tensor ppi, torch::Tensor per,
    torch::Tensor dmixed, bool has_pointer
) {
    TORCH_CHECK(x_norm.is_cuda(), "x_norm must be on CUDA");
    c10::cuda::CUDAGuard guard(x_norm.device());
    const auto dev = x_norm.device();
    int B = 0, H = 0, N = 0, DH = 0;
    validate_post_common(x_norm, delta, dnorm_w, route, is_lex, doc_id, has_pointer, 256, B, H, N, DH);
    check_cuda_f32(dg_raw, dev, "dg_raw");
    check_cuda_f32(dg_up_w, dev, "dg_up_w");
    check_cuda_f32(dg_up_b, dev, "dg_up_b");
    check_cuda_f32(dinv_rms, dev, "dinv_rms");
    check_cuda_fp(dmixed, dev, "dmixed");
    TORCH_CHECK(dg_raw.sizes() == torch::IntArrayRef({B, N, 16}));
    TORCH_CHECK(dg_up_w.sizes() == torch::IntArrayRef({H * DH, 16}));
    TORCH_CHECK(dg_up_b.sizes() == torch::IntArrayRef({H * DH}));
    TORCH_CHECK(dinv_rms.sizes() == torch::IntArrayRef({B, H, N}));
    TORCH_CHECK(dmixed.sizes() == torch::IntArrayRef({B, N, H * DH}));
    if (has_pointer) {
        check_cuda_f32(keep, dev, "keep");
        check_cuda_f64(log_pref, dev, "log_pref");
        check_cuda_f32(pw, dev, "pw");
        check_cuda_f32(ppi, dev, "ppi");
        check_cuda_f32(per, dev, "per");
        TORCH_CHECK(keep.sizes() == torch::IntArrayRef({B, N}) && log_pref.sizes() == torch::IntArrayRef({B, N}));
        TORCH_CHECK(pw.sizes() == torch::IntArrayRef({B, N, 2}) && ppi.sizes() == torch::IntArrayRef({B, N, 2}) &&
                    per.sizes() == torch::IntArrayRef({B, N, 2}));
    }
    auto opts_f = delta.options().dtype(torch::kFloat32);
    auto dwin = torch::empty_like(delta), ddel = torch::empty_like(delta);
    auto ddnw = torch::zeros_like(dnorm_w);
    auto ddg_raw = torch::empty_like(dg_raw);
    auto ddg_w = torch::zeros_like(dg_up_w), ddg_b = torch::zeros_like(dg_up_b);
    auto dx = has_pointer ? torch::zeros({B, N, H * DH}, opts_f) : torch::empty({0}, opts_f);
    auto dklog = has_pointer ? torch::empty({B, N}, opts_f) : torch::empty({0}, opts_f);
    auto dread = has_pointer ? torch::empty({B, N}, opts_f) : torch::empty({0}, opts_f);
    auto dbias = has_pointer ? torch::zeros({3, 2}, opts_f) : torch::empty({0}, opts_f);
    if (B == 0 || N == 0) return {dwin, ddel, ddnw, ddg_raw, ddg_w, ddg_b, dx, dklog, dread, dbias};
    auto opts_d = delta.options().dtype(torch::kFloat64);
    auto dlp = has_pointer ? torch::zeros({B, N}, opts_d) : torch::empty({0}, opts_d);
    auto stream = at::cuda::getCurrentCUDAStream(x_norm.get_device()).stream();
    dim3 grid(B, (N + 63) / 64);
    const int64_t* rp = has_pointer ? route.data_ptr<int64_t>() : nullptr;
    const uint8_t* lexp = has_pointer ? u8_ptr(is_lex) : nullptr;
    const int64_t* docp = has_pointer ? doc_id.data_ptr<int64_t>() : nullptr;
    const double* lpp = has_pointer ? log_pref.data_ptr<double>() : nullptr;
    const float* pwp = has_pointer ? pw.data_ptr<float>() : nullptr;
    const float* ppip = has_pointer ? ppi.data_ptr<float>() : nullptr;
    const float* perp = has_pointer ? per.data_ptr<float>() : nullptr;
    float* dxp = has_pointer ? dx.data_ptr<float>() : nullptr;
    float* drp = has_pointer ? dread.data_ptr<float>() : nullptr;
    float* dbp = has_pointer ? dbias.data_ptr<float>() : nullptr;
    double* dlpp = has_pointer ? dlp.data_ptr<double>() : nullptr;
    bool x16 = (x_norm.scalar_type() == torch::kFloat16);
    bool dm16 = (dmixed.scalar_type() == torch::kFloat16);
    if (x16 && dm16) {
        if (DH == 64) launch_post_v4_fused_dg_bwd<__half, __half, 64>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lexp, docp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnw, ddg_raw, ddg_w, ddg_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
        else launch_post_v4_fused_dg_bwd<__half, __half, 32>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lexp, docp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnw, ddg_raw, ddg_w, ddg_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
    } else if (x16 && !dm16) {
        if (DH == 64) launch_post_v4_fused_dg_bwd<__half, float, 64>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lexp, docp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnw, ddg_raw, ddg_w, ddg_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
        else launch_post_v4_fused_dg_bwd<__half, float, 32>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lexp, docp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnw, ddg_raw, ddg_w, ddg_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
    } else if (!x16 && dm16) {
        if (DH == 64) launch_post_v4_fused_dg_bwd<float, __half, 64>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lexp, docp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnw, ddg_raw, ddg_w, ddg_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
        else launch_post_v4_fused_dg_bwd<float, __half, 32>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lexp, docp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnw, ddg_raw, ddg_w, ddg_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
    } else {
        if (DH == 64) launch_post_v4_fused_dg_bwd<float, float, 64>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lexp, docp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnw, ddg_raw, ddg_w, ddg_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
        else launch_post_v4_fused_dg_bwd<float, float, 32>(grid, stream, x_norm, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b, dinv_rms, rp, lexp, docp, lpp, pwp, ppip, perp, dmixed, dwin, ddel, ddnw, ddg_raw, ddg_w, ddg_b, dxp, drp, dbp, dlpp, H, N, has_pointer);
    }
    if (has_pointer) launch_logprefix_v4_bwd(keep, dlp, is_lex, doc_id, dklog, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dwin, ddel, ddnw, ddg_raw, ddg_w, ddg_b, dx, dklog, dread, dbias};
}

std::vector<torch::Tensor> mk_pointer_weights_v4_fwd(
    torch::Tensor x_norm, torch::Tensor route, torch::Tensor is_lex, torch::Tensor doc_id,
    torch::Tensor keep_logit, torch::Tensor read_term, torch::Tensor bias_table
) {
    TORCH_CHECK(x_norm.is_cuda(), "x_norm must be on CUDA");
    c10::cuda::CUDAGuard guard(x_norm.device());
    const auto dev = x_norm.device();
    check_cuda_fp(x_norm, dev, "x_norm");
    TORCH_CHECK(x_norm.dim() == 3, "x_norm must be 3D [B, N, dim]");
    int64_t B64 = x_norm.size(0), N64 = x_norm.size(1), dim64 = x_norm.size(2);
    TORCH_CHECK(B64 >= 0 && B64 <= 65535 && N64 >= 0 && N64 <= MAX_V4_SEQ_LEN && dim64 > 0);
    check_cuda_i64(route, dev, "route");
    check_cuda_u8(is_lex, dev, "is_lex");
    check_cuda_i64(doc_id, dev, "doc_id");
    check_cuda_f32(keep_logit, dev, "keep_logit");
    check_cuda_f32(read_term, dev, "read_term");
    check_cuda_f32(bias_table, dev, "bias_table");
    TORCH_CHECK(route.sizes() == torch::IntArrayRef({B64, N64, 2}));
    TORCH_CHECK(is_lex.sizes() == torch::IntArrayRef({B64, N64}) && doc_id.sizes() == torch::IntArrayRef({B64, N64}));
    TORCH_CHECK(keep_logit.sizes() == torch::IntArrayRef({B64, N64}) && read_term.sizes() == torch::IntArrayRef({B64, N64}));
    TORCH_CHECK(bias_table.sizes() == torch::IntArrayRef({3, 2}));
    int B = static_cast<int>(B64), N = static_cast<int>(N64), dim = static_cast<int>(dim64);
    auto opts_f = keep_logit.options().dtype(torch::kFloat32);
    auto opts_d = keep_logit.options().dtype(torch::kFloat64);
    auto keep = torch::empty({B, N}, opts_f), lpref = torch::empty({B, N}, opts_d);
    auto pw = torch::empty({B, N, 2}, opts_f), ppi = torch::empty({B, N, 2}, opts_f), per = torch::empty({B, N, 2}, opts_f);
    if (B == 0 || N == 0) return {pw, keep, lpref, ppi, per};
    auto stream = at::cuda::getCurrentCUDAStream(x_norm.get_device()).stream();
    launch_logprefix_v4_fwd(keep_logit, is_lex, doc_id, keep, lpref, stream);
    // Grid X = token tiles, Grid Y = batch (closes H1 for N up to 1,048,576!)
    dim3 grid((N + 7) / 8, B);
    if (x_norm.scalar_type() == torch::kFloat16) {
        pointer_weights_only_v4_fwd_kernel<__half><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x_norm.data_ptr()), route.data_ptr<int64_t>(),
            u8_ptr(is_lex), doc_id.data_ptr<int64_t>(),
            read_term.data_ptr<float>(), bias_table.data_ptr<float>(), lpref.data_ptr<double>(),
            pw.data_ptr<float>(), ppi.data_ptr<float>(), per.data_ptr<float>(), dim, N
        );
    } else {
        pointer_weights_only_v4_fwd_kernel<float><<<grid, 256, 0, stream>>>(
            x_norm.data_ptr<float>(), route.data_ptr<int64_t>(),
            u8_ptr(is_lex), doc_id.data_ptr<int64_t>(),
            read_term.data_ptr<float>(), bias_table.data_ptr<float>(), lpref.data_ptr<double>(),
            pw.data_ptr<float>(), ppi.data_ptr<float>(), per.data_ptr<float>(), dim, N
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {pw, keep, lpref, ppi, per};
}

std::vector<torch::Tensor> mk_pointer_weights_v4_bwd(
    torch::Tensor x_norm, torch::Tensor route, torch::Tensor is_lex, torch::Tensor doc_id,
    torch::Tensor keep, torch::Tensor log_pref, torch::Tensor ppi, torch::Tensor per, torch::Tensor dw_in
) {
    TORCH_CHECK(x_norm.is_cuda(), "x_norm must be on CUDA");
    c10::cuda::CUDAGuard guard(x_norm.device());
    const auto dev = x_norm.device();
    check_cuda_fp(x_norm, dev, "x_norm");
    TORCH_CHECK(x_norm.dim() == 3, "x_norm must be 3D [B, N, dim]");
    int64_t B64 = x_norm.size(0), N64 = x_norm.size(1), dim64 = x_norm.size(2);
    TORCH_CHECK(B64 >= 0 && B64 <= 65535 && N64 >= 0 && N64 <= MAX_V4_SEQ_LEN && dim64 > 0);
    check_cuda_i64(route, dev, "route");
    check_cuda_u8(is_lex, dev, "is_lex");
    check_cuda_i64(doc_id, dev, "doc_id");
    check_cuda_f32(keep, dev, "keep");
    check_cuda_f64(log_pref, dev, "log_pref");
    check_cuda_f32(ppi, dev, "ppi");
    check_cuda_f32(per, dev, "per");
    check_cuda_f32(dw_in, dev, "dw_in");
    TORCH_CHECK(route.sizes() == torch::IntArrayRef({B64, N64, 2}));
    TORCH_CHECK(is_lex.sizes() == torch::IntArrayRef({B64, N64}) && doc_id.sizes() == torch::IntArrayRef({B64, N64}));
    TORCH_CHECK(keep.sizes() == torch::IntArrayRef({B64, N64}) && log_pref.sizes() == torch::IntArrayRef({B64, N64}));
    TORCH_CHECK(ppi.sizes() == torch::IntArrayRef({B64, N64, 2}) && per.sizes() == torch::IntArrayRef({B64, N64, 2}) &&
                dw_in.sizes() == torch::IntArrayRef({B64, N64, 2}));
    int B = static_cast<int>(B64), N = static_cast<int>(N64), dim = static_cast<int>(dim64);
    auto opts_f = dw_in.options().dtype(torch::kFloat32);
    auto dx = torch::zeros({B, N, dim}, opts_f);
    auto dklog = torch::empty({B, N}, opts_f);
    auto dread = torch::empty({B, N}, opts_f);
    auto dbias = torch::zeros({3, 2}, opts_f);
    if (B == 0 || N == 0) return {dx, dklog, dread, dbias};
    auto opts_d = dw_in.options().dtype(torch::kFloat64);
    auto dlp = torch::zeros({B, N}, opts_d);
    auto stream = at::cuda::getCurrentCUDAStream(x_norm.get_device()).stream();
    dim3 grid(B, (N + 31) / 32);
    if (x_norm.scalar_type() == torch::kFloat16) {
        pointer_weights_only_v4_bwd_kernel<__half><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x_norm.data_ptr()), route.data_ptr<int64_t>(),
            u8_ptr(is_lex), doc_id.data_ptr<int64_t>(),
            log_pref.data_ptr<double>(), ppi.data_ptr<float>(), per.data_ptr<float>(), dw_in.data_ptr<float>(),
            dx.data_ptr<float>(), dread.data_ptr<float>(), dbias.data_ptr<float>(), dlp.data_ptr<double>(), dim, N
        );
    } else {
        pointer_weights_only_v4_bwd_kernel<float><<<grid, 256, 0, stream>>>(
            x_norm.data_ptr<float>(), route.data_ptr<int64_t>(),
            u8_ptr(is_lex), doc_id.data_ptr<int64_t>(),
            log_pref.data_ptr<double>(), ppi.data_ptr<float>(), per.data_ptr<float>(), dw_in.data_ptr<float>(),
            dx.data_ptr<float>(), dread.data_ptr<float>(), dbias.data_ptr<float>(), dlp.data_ptr<double>(), dim, N
        );
    }
    launch_logprefix_v4_bwd(keep, dlp, is_lex, doc_id, dklog, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dklog, dread, dbias};
}

void mk_clos3_polar_step_v4(
    torch::Tensor param, torch::Tensor grad, torch::Tensor mom, torch::Tensor brms,
    double lr, double wd, double pbeta, double rbeta, double step_scale, int ns_steps, bool nesterov, double rms_floor
) {
    TORCH_CHECK(param.is_cuda(), "param must be on CUDA");
    c10::cuda::CUDAGuard guard(param.device());
    const auto dev = param.device();
    check_cuda_fp(param, dev, "param");
    check_cuda_fp(grad, dev, "grad");
    check_cuda_f32(mom, dev, "mom");
    check_cuda_f32(brms, dev, "brms");
    TORCH_CHECK(param.sizes() == grad.sizes(), "grad shape must match param");
    TORCH_CHECK(param.dim() >= 2 && param.size(-1) == param.size(-2), "param must end in square [..., K, K]");
    int64_t K64 = param.size(-1);
    TORCH_CHECK(K64 == 8 || K64 == 16, "Clos-3 Polar V4 kernel supports K in {8, 16}, got ", K64);
    TORCH_CHECK(ns_steps >= 0, "ns_steps must be >= 0");
    int K = static_cast<int>(K64);
    int64_t n_blk64 = param.numel() / (K64 * K64);
    TORCH_CHECK(n_blk64 >= 0 && n_blk64 <= 2147483647LL, "n_blk out of range");
    TORCH_CHECK(mom.numel() == param.numel() && brms.numel() == n_blk64,
                "mom/brms numels must match param/n_blk");
    // Reject unsupported storage aliasing among mutated/read optimizer tensors (closes C1!)
    TORCH_CHECK(!tensors_overlap(param, mom) && !tensors_overlap(param, brms) && !tensors_overlap(mom, brms) &&
                !tensors_overlap(grad, param) && !tensors_overlap(grad, mom) && !tensors_overlap(grad, brms),
                "mk_clos3_polar_step_v4: overlapping storage among param/grad/mom/brms is unsupported");
    int n_blk = static_cast<int>(n_blk64);
    if (n_blk == 0) return;

    // Compute exact double-precision complements BEFORE narrowing to float32 (closes M6!)
    const float wd_mul = static_cast<float>(1.0 - lr * wd);
    const bool apply_wd = (wd != 0.0);
    const float pb = static_cast<float>(pbeta);
    const float one_m_pb = static_cast<float>(1.0 - pbeta);
    const float rb = static_cast<float>(rbeta);
    const float one_m_rb = static_cast<float>(1.0 - rbeta);

    auto stream = at::cuda::getCurrentCUDAStream(param.get_device()).stream();
    int grid = (n_blk + 7) / 8;
    bool p16 = (param.scalar_type() == torch::kFloat16);
    bool g16 = (grad.scalar_type() == torch::kFloat16);
    auto run = [&](auto pt, auto gt) {
        using PT = decltype(pt);
        using GT = decltype(gt);
        PT* pp = reinterpret_cast<PT*>(param.data_ptr());
        const GT* gp = reinterpret_cast<const GT*>(grad.data_ptr());
        if (K == 16) {
            clos3_polar_step_v4_kernel<PT, GT, 16><<<grid, 256, 0, stream>>>(
                pp, gp, mom.data_ptr<float>(), brms.data_ptr<float>(), n_blk,
                wd_mul, apply_wd, pb, one_m_pb, rb, one_m_rb,
                static_cast<float>(step_scale), ns_steps, nesterov, static_cast<float>(rms_floor)
            );
        } else {
            clos3_polar_step_v4_kernel<PT, GT, 8><<<grid, 256, 0, stream>>>(
                pp, gp, mom.data_ptr<float>(), brms.data_ptr<float>(), n_blk,
                wd_mul, apply_wd, pb, one_m_pb, rb, one_m_rb,
                static_cast<float>(step_scale), ns_steps, nesterov, static_cast<float>(rms_floor)
            );
        }
    };
    if (p16 && g16) run(__half{}, __half{});
    else if (p16 && !g16) run(__half{}, float{});
    else if (!p16 && g16) run(float{}, __half{});
    else run(float{}, float{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // Bump PyTorch autograd version counters on ALL mutated tensors (closes M7 & Astra R3 §7.2!)
    param.unsafeGetTensorImpl()->bump_version();
    mom.unsafeGetTensorImpl()->bump_version();
    brms.unsafeGetTensorImpl()->bump_version();
}

std::vector<torch::Tensor> mk_q30_df_shear_v4(
    torch::Tensor src, torch::Tensor r, torch::Tensor df, torch::Tensor flags, bool packed
) {
    TORCH_CHECK(src.is_cuda(), "src must be on CUDA");
    c10::cuda::CUDAGuard guard(src.device());
    const auto dev = src.device();
    check_cuda_fp(df, dev, "df");
    TORCH_CHECK(src.is_contiguous() && src.device() == dev && src.sizes() == df.sizes(),
                "src must be contiguous CUDA matching df shape");
    TORCH_CHECK(src.scalar_type() == (packed ? torch::kInt32 : torch::kInt64),
                "src dtype mismatch for packed=", packed);
    if (packed) {
        check_cuda_u8(r, dev, "r");
        TORCH_CHECK(r.sizes() == src.sizes(), "r shape must match src");
    }
    TORCH_CHECK(flags.is_cuda() && flags.device() == dev && flags.is_contiguous() &&
                flags.scalar_type() == torch::kInt32 && flags.numel() >= 3,
                "flags must be contiguous CUDA int32 with numel >= 3");
    auto qf = torch::empty(df.sizes(), df.options().dtype(torch::kInt64));
    auto tf = torch::empty(df.sizes(), df.options().dtype(torch::kFloat32));
    int64_t numel = df.numel();
    if (numel > 0) {
        int64_t blocks = (numel + 255) / 256;
        TORCH_CHECK(blocks <= 2147483647LL, "q30_df_shear_v4 blocks overflow");
        auto stream = at::cuda::getCurrentCUDAStream(src.get_device()).stream();
        const uint8_t* rp = packed ? u8_ptr(r) : nullptr;
        bool is16 = (df.scalar_type() == torch::kFloat16);
        if (is16 && packed) {
            q30_df_shear_v4_kernel<__half, true><<<static_cast<int>(blocks), 256, 0, stream>>>(
                src.data_ptr(), rp, reinterpret_cast<const __half*>(df.data_ptr()),
                qf.data_ptr<int64_t>(), tf.data_ptr<float>(), flags.data_ptr<int32_t>(), numel);
        } else if (is16 && !packed) {
            q30_df_shear_v4_kernel<__half, false><<<static_cast<int>(blocks), 256, 0, stream>>>(
                src.data_ptr(), rp, reinterpret_cast<const __half*>(df.data_ptr()),
                qf.data_ptr<int64_t>(), tf.data_ptr<float>(), flags.data_ptr<int32_t>(), numel);
        } else if (!is16 && packed) {
            q30_df_shear_v4_kernel<float, true><<<static_cast<int>(blocks), 256, 0, stream>>>(
                src.data_ptr(), rp, df.data_ptr<float>(),
                qf.data_ptr<int64_t>(), tf.data_ptr<float>(), flags.data_ptr<int32_t>(), numel);
        } else {
            q30_df_shear_v4_kernel<float, false><<<static_cast<int>(blocks), 256, 0, stream>>>(
                src.data_ptr(), rp, df.data_ptr<float>(),
                qf.data_ptr<int64_t>(), tf.data_ptr<float>(), flags.data_ptr<int32_t>(), numel);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {qf, tf};
}

torch::Tensor mk_q30_dg_update_v4(
    torch::Tensor qf, torch::Tensor dg, torch::Tensor dst_in, torch::Tensor flags, int sign, bool packed
) {
    TORCH_CHECK(qf.is_cuda(), "qf must be on CUDA");
    c10::cuda::CUDAGuard guard(qf.device());
    const auto dev = qf.device();
    check_cuda_i64(qf, dev, "qf");
    check_cuda_fp(dg, dev, "dg");
    TORCH_CHECK(dg.sizes() == qf.sizes() && dst_in.sizes() == qf.sizes(), "qf/dg/dst_in shape mismatch");
    TORCH_CHECK(dst_in.is_cuda() && dst_in.device() == dev && dst_in.is_contiguous() &&
                dst_in.scalar_type() == (packed ? torch::kInt32 : torch::kInt64),
                "dst_in dtype/device/contiguity mismatch");
    TORCH_CHECK(flags.is_cuda() && flags.device() == dev && flags.is_contiguous() &&
                flags.scalar_type() == torch::kInt32 && flags.numel() >= 3,
                "flags must be contiguous CUDA int32 with numel >= 3");
    TORCH_CHECK(sign == 1 || sign == -1, "sign must be +1 or -1");
    auto dst_out = torch::empty_like(dst_in);
    int64_t numel = qf.numel();
    if (numel > 0) {
        int64_t blocks = (numel + 255) / 256;
        TORCH_CHECK(blocks <= 2147483647LL, "q30_dg_update_v4 blocks overflow");
        auto stream = at::cuda::getCurrentCUDAStream(qf.get_device()).stream();
        bool is16 = (dg.scalar_type() == torch::kFloat16);
        auto launch = [&](auto dummy_t) {
            using T = decltype(dummy_t);
            const T* dgp = reinterpret_cast<const T*>(dg.data_ptr());
            if (packed && sign > 0) q30_dg_update_v4_kernel<T, true, 1><<<static_cast<int>(blocks), 256, 0, stream>>>(qf.data_ptr<int64_t>(), dgp, dst_in.data_ptr(), dst_out.data_ptr(), flags.data_ptr<int32_t>(), numel);
            else if (packed && sign < 0) q30_dg_update_v4_kernel<T, true, -1><<<static_cast<int>(blocks), 256, 0, stream>>>(qf.data_ptr<int64_t>(), dgp, dst_in.data_ptr(), dst_out.data_ptr(), flags.data_ptr<int32_t>(), numel);
            else if (!packed && sign > 0) q30_dg_update_v4_kernel<T, false, 1><<<static_cast<int>(blocks), 256, 0, stream>>>(qf.data_ptr<int64_t>(), dgp, dst_in.data_ptr(), dst_out.data_ptr(), flags.data_ptr<int32_t>(), numel);
            else q30_dg_update_v4_kernel<T, false, -1><<<static_cast<int>(blocks), 256, 0, stream>>>(qf.data_ptr<int64_t>(), dgp, dst_in.data_ptr(), dst_out.data_ptr(), flags.data_ptr<int32_t>(), numel);
        };
        if (is16) launch(__half{});
        else launch(float{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return dst_out;
}
"""

_V4_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> mk_pointer_logprefix_v4_fwd(torch::Tensor keep_logit, torch::Tensor is_lex, torch::Tensor doc_id);
torch::Tensor mk_pointer_logprefix_v4_bwd(torch::Tensor keep_in, torch::Tensor d_lp_in, torch::Tensor is_lex, torch::Tensor doc_id);
std::vector<torch::Tensor> mk_delta_gates_act_v4_fwd(torch::Tensor raw, torch::Tensor is_lex, torch::Tensor doc_id, double cap, double beta_max, int n_protected_heads, bool delta_lag_keys);
torch::Tensor mk_delta_gates_act_v4_bwd(torch::Tensor raw, torch::Tensor is_lex, torch::Tensor doc_id, torch::Tensor da, torch::Tensor db, double cap, double beta_max, int n_protected_heads, bool delta_lag_keys);
std::vector<torch::Tensor> mk_mixer_pre_v4_fwd(
    torch::Tensor qkv, torch::Tensor v0, torch::Tensor v0_logit,
    torch::Tensor cos_t, torch::Tensor sin_t, torch::Tensor doc_id,
    torch::Tensor q_wa, torch::Tensor q_ba, torch::Tensor q_wb, torch::Tensor q_bb,
    torch::Tensor q_wc, torch::Tensor q_bc, torch::Tensor q_m2, torch::Tensor q_m3,
    torch::Tensor k_wa, torch::Tensor k_ba, torch::Tensor k_wb, torch::Tensor k_bb,
    torch::Tensor k_wc, torch::Tensor k_bc, torch::Tensor k_m2, torch::Tensor k_m3,
    torch::Tensor v_w, torch::Tensor v_b, int H, bool has_v0, bool delta_lag_keys);
std::vector<torch::Tensor> mk_mixer_pre_v4_bwd(
    torch::Tensor qkv, torch::Tensor v0, torch::Tensor v0_logit,
    torch::Tensor cos_t, torch::Tensor sin_t, torch::Tensor doc_id,
    torch::Tensor q_wa, torch::Tensor q_ba, torch::Tensor q_wb, torch::Tensor q_bb,
    torch::Tensor q_wc, torch::Tensor q_bc, torch::Tensor q_m2, torch::Tensor q_m3,
    torch::Tensor k_wa, torch::Tensor k_ba, torch::Tensor k_wb, torch::Tensor k_bb,
    torch::Tensor k_wc, torch::Tensor k_bc, torch::Tensor k_m2, torch::Tensor k_m3,
    torch::Tensor v_w, torch::Tensor v_b,
    torch::Tensor dq_win, torch::Tensor dk_win, torch::Tensor dv_win,
    torch::Tensor dq_del, torch::Tensor dk_del, torch::Tensor dv_del,
    int H, bool has_v0, bool delta_lag_keys);
std::vector<torch::Tensor> mk_window_v4_event_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor null_k, torch::Tensor doc_id, torch::Tensor event_id, int W, bool save_lse);
std::vector<torch::Tensor> mk_window_v4_event_bwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor null_k, torch::Tensor doc_id, torch::Tensor event_id, torch::Tensor out, torch::Tensor do_in, torch::Tensor row_max, torch::Tensor inv_sum, int W);
std::vector<torch::Tensor> mk_mixer_post_pointer_v4_fwd(torch::Tensor x_norm, torch::Tensor window, torch::Tensor delta, torch::Tensor dnorm_w, torch::Tensor dgate_val, torch::Tensor route, torch::Tensor is_lex, torch::Tensor doc_id, torch::Tensor keep_logit, torch::Tensor read_term, torch::Tensor bias_table, bool has_pointer, bool save_bwd);
std::vector<torch::Tensor> mk_mixer_post_pointer_v4_bwd(torch::Tensor x_norm, torch::Tensor delta, torch::Tensor dnorm_w, torch::Tensor dgate_val, torch::Tensor dinv_rms, torch::Tensor route, torch::Tensor is_lex, torch::Tensor doc_id, torch::Tensor keep, torch::Tensor log_pref, torch::Tensor pw, torch::Tensor ppi, torch::Tensor per, torch::Tensor dmixed, bool has_pointer);
std::vector<torch::Tensor> mk_mixer_post_pointer_v4_fused_dg_fwd(torch::Tensor x_norm, torch::Tensor window, torch::Tensor delta, torch::Tensor dnorm_w, torch::Tensor dg_raw, torch::Tensor dg_up_w, torch::Tensor dg_up_b, torch::Tensor route, torch::Tensor is_lex, torch::Tensor doc_id, torch::Tensor keep_logit, torch::Tensor read_term, torch::Tensor bias_table, bool has_pointer, bool save_bwd, bool out_fp16);
std::vector<torch::Tensor> mk_mixer_post_pointer_v4_fused_dg_bwd(torch::Tensor x_norm, torch::Tensor delta, torch::Tensor dnorm_w, torch::Tensor dg_raw, torch::Tensor dg_up_w, torch::Tensor dg_up_b, torch::Tensor dinv_rms, torch::Tensor route, torch::Tensor is_lex, torch::Tensor doc_id, torch::Tensor keep, torch::Tensor log_pref, torch::Tensor pw, torch::Tensor ppi, torch::Tensor per, torch::Tensor dmixed, bool has_pointer);
std::vector<torch::Tensor> mk_pointer_weights_v4_fwd(torch::Tensor x_norm, torch::Tensor route, torch::Tensor is_lex, torch::Tensor doc_id, torch::Tensor keep_logit, torch::Tensor read_term, torch::Tensor bias_table);
std::vector<torch::Tensor> mk_pointer_weights_v4_bwd(torch::Tensor x_norm, torch::Tensor route, torch::Tensor is_lex, torch::Tensor doc_id, torch::Tensor keep, torch::Tensor log_pref, torch::Tensor ppi, torch::Tensor per, torch::Tensor dw_in);
void mk_clos3_polar_step_v4(torch::Tensor param, torch::Tensor grad, torch::Tensor mom, torch::Tensor brms, double lr, double wd, double pbeta, double rbeta, double step_scale, int ns_steps, bool nesterov, double rms_floor);
std::vector<torch::Tensor> mk_q30_df_shear_v4(torch::Tensor src, torch::Tensor r, torch::Tensor df, torch::Tensor flags, bool packed);
torch::Tensor mk_q30_dg_update_v4(torch::Tensor qf, torch::Tensor dg, torch::Tensor dst_in, torch::Tensor flags, int sign, bool packed);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mk_pointer_logprefix_v4_fwd", &mk_pointer_logprefix_v4_fwd);
    m.def("mk_pointer_logprefix_v4_bwd", &mk_pointer_logprefix_v4_bwd);
    m.def("mk_delta_gates_act_v4_fwd", &mk_delta_gates_act_v4_fwd);
    m.def("mk_delta_gates_act_v4_bwd", &mk_delta_gates_act_v4_bwd);
    m.def("mk_mixer_pre_v4_fwd", &mk_mixer_pre_v4_fwd);
    m.def("mk_mixer_pre_v4_bwd", &mk_mixer_pre_v4_bwd);
    m.def("mk_window_v4_event_fwd", &mk_window_v4_event_fwd);
    m.def("mk_window_v4_event_bwd", &mk_window_v4_event_bwd);
    m.def("mk_mixer_post_pointer_v4_fwd", &mk_mixer_post_pointer_v4_fwd);
    m.def("mk_mixer_post_pointer_v4_bwd", &mk_mixer_post_pointer_v4_bwd);
    m.def("mk_mixer_post_pointer_v4_fused_dg_fwd", &mk_mixer_post_pointer_v4_fused_dg_fwd);
    m.def("mk_mixer_post_pointer_v4_fused_dg_bwd", &mk_mixer_post_pointer_v4_fused_dg_bwd);
    m.def("mk_pointer_weights_v4_fwd", &mk_pointer_weights_v4_fwd);
    m.def("mk_pointer_weights_v4_bwd", &mk_pointer_weights_v4_bwd);
    m.def("mk_clos3_polar_step_v4", &mk_clos3_polar_step_v4);
    m.def("mk_q30_df_shear_v4", &mk_q30_df_shear_v4);
    m.def("mk_q30_dg_update_v4", &mk_q30_dg_update_v4);
}
"""


# =============================================================================
# JIT Extension Loader & Autograd Wrappers (Reusing Audited V3 Primitives)
# =============================================================================

_V4_EXT_CACHE: dict[tuple, object] = {}


def _get_v4_ext(device: torch.device | None = None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Chord v6.6 Megakernel V4")
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    cap = torch.cuda.get_device_capability(dev)
    key = (dev.index, cap)
    if key in _V4_EXT_CACHE:
        return _V4_EXT_CACHE[key]
    src_hash = hashlib.sha256((_V4_CUDA_SRC + _V4_CPP_SRC).encode("utf-8")).hexdigest()[:12]
    name = f"chord_v66_mk_v4_sm{cap[0]}{cap[1]}_{src_hash}"
    build_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions")) / name
    build_dir.mkdir(parents=True, exist_ok=True)
    ext = load_inline(
        name=name,
        cpp_sources=[_V4_CPP_SRC],
        cuda_sources=[_V4_CUDA_SRC],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "--expt-relaxed-constexpr",
            f"-gencode=arch=compute_{cap[0]}{cap[1]},code=sm_{cap[0]}{cap[1]}",
        ],
        build_directory=str(build_dir),
        verbose=False,
    )
    _V4_EXT_CACHE[key] = ext
    return ext


def _clean_u8(t: torch.Tensor) -> torch.Tensor:
    return t.detach().resolve_conj().resolve_neg().ne(0).to(dtype=torch.uint8).contiguous()


def _clean_i64(t: torch.Tensor) -> torch.Tensor:
    return t.detach().resolve_conj().resolve_neg().to(dtype=torch.int64).contiguous()


def _clean_f32(t: torch.Tensor) -> torch.Tensor:
    return t.detach().resolve_conj().resolve_neg().to(dtype=torch.float32).contiguous()


def _clean_same(t: torch.Tensor) -> torch.Tensor:
    return t.detach().resolve_conj().resolve_neg().contiguous()


class _MkDeltaGatesActV4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, is_lex, doc_id, cap: float, beta_max: float, n_prot: int, delta_lag: bool):
        raw_c = _clean_f32(raw)
        lex_u8 = _clean_u8(is_lex)
        doc_i64 = _clean_i64(doc_id)
        ext = _get_v4_ext(raw_c.device)
        a, beta = ext.mk_delta_gates_act_v4_fwd(raw_c, lex_u8, doc_i64, cap, beta_max, int(n_prot), bool(delta_lag))
        ctx.save_for_backward(raw_c, lex_u8, doc_i64)
        ctx.params = (float(cap), float(beta_max), int(n_prot), bool(delta_lag))
        return a, beta

    @staticmethod
    def backward(ctx, da, db):
        raw_c, lex_u8, doc_i64 = ctx.saved_tensors
        cap, beta_max, n_prot, delta_lag = ctx.params
        ext = _get_v4_ext(raw_c.device)
        da_c = torch.zeros((raw_c.size(0), raw_c.size(2) // 2, raw_c.size(1)), device=raw_c.device, dtype=torch.float32) if da is None else _clean_f32(da)
        db_c = torch.zeros_like(da_c) if db is None else _clean_f32(db)
        draw = ext.mk_delta_gates_act_v4_bwd(raw_c, lex_u8, doc_i64, da_c, db_c, cap, beta_max, n_prot, delta_lag)
        return draw, None, None, None, None, None, None


class _MkMixerPreV4Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, qkv, v0, v0_logit, cos_f, sin_f, doc_id,
        q_wa, q_ba, q_wb, q_bb, q_wc, q_bc, q_m2, q_m3,
        k_wa, k_ba, k_wb, k_bb, k_wc, k_bc, k_m2, k_m3,
        v_w, v_b, heads: int, delta_lag: bool,
    ):
        qkv_c = _clean_same(qkv)
        has_v0 = (v0 is not None) and (v0_logit is not None)
        dummy_f = torch.empty((0,), device=qkv_c.device, dtype=torch.float32)
        # Preserve FP32 mixed-dtype `v0` anchor without premature FP16 rounding (closes M4!)
        v0_f = _clean_f32(v0) if has_v0 else dummy_f
        v0l_f = _clean_f32(v0_logit) if has_v0 else dummy_f
        doc_i64 = _clean_i64(doc_id)
        qwa = _clean_f32(q_wa).squeeze(1); qba = _clean_f32(q_ba)
        qwb = _clean_f32(q_wb).squeeze(1); qbb = _clean_f32(q_bb)
        qwc = _clean_f32(q_wc).squeeze(1); qbc = _clean_f32(q_bc)
        qm2 = _clean_f32(q_m2); qm3 = _clean_f32(q_m3)
        kwa = _clean_f32(k_wa).squeeze(1); kba = _clean_f32(k_ba)
        kwb = _clean_f32(k_wb).squeeze(1); kbb = _clean_f32(k_bb)
        kwc = _clean_f32(k_wc).squeeze(1); kbc = _clean_f32(k_bc)
        km2 = _clean_f32(k_m2); km3 = _clean_f32(k_m3)
        vw = _clean_f32(v_w).squeeze(1); vb = _clean_f32(v_b)
        ext = _get_v4_ext(qkv_c.device)
        outs = ext.mk_mixer_pre_v4_fwd(
            qkv_c, v0_f, v0l_f, cos_f, sin_f, doc_i64,
            qwa, qba, qwb, qbb, qwc, qbc, qm2, qm3,
            kwa, kba, kwb, kbb, kwc, kbc, km2, km3,
            vw, vb, int(heads), bool(has_v0), bool(delta_lag),
        )
        ctx.save_for_backward(
            qkv_c, v0_f, v0l_f, cos_f, sin_f, doc_i64,
            qwa, qba, qwb, qbb, qwc, qbc, qm2, qm3,
            kwa, kba, kwb, kbb, kwc, kbc, km2, km3,
            vw, vb,
        )
        ctx.meta = (int(heads), bool(has_v0), bool(delta_lag), None if v0 is None else v0.dtype)
        return tuple(outs)

    @staticmethod
    def backward(ctx, dq_w, dk_w, dv_w, dq_d, dk_d, dv_d):
        saved = ctx.saved_tensors
        qkv_c = saved[0]
        heads, has_v0, delta_lag, v0_dtype = ctx.meta
        b, n, dim3 = qkv_c.shape
        d = dim3 // (3 * heads)
        z = lambda g: torch.zeros((b, heads, n, d), device=qkv_c.device, dtype=torch.float32) if g is None else _clean_f32(g)
        ext = _get_v4_ext(qkv_c.device)
        grads = ext.mk_mixer_pre_v4_bwd(
            *saved, z(dq_w), z(dk_w), z(dv_w), z(dq_d), z(dk_d), z(dv_d),
            heads, has_v0, delta_lag,
        )
        (
            dqkv, dv0, dv0l,
            dq_wa, dq_ba, dq_wb, dq_bb, dq_wc, dq_bc, dq_m2, dq_m3,
            dk_wa, dk_ba, dk_wb, dk_bb, dk_wc, dk_bc, dk_m2, dk_m3,
            dv_w_g, dv_b_g,
        ) = grads
        dv0_out = dv0.to(v0_dtype) if has_v0 else None
        dv0l_out = dv0l if has_v0 else None
        return (
            dqkv, dv0_out, dv0l_out, None, None, None,
            dq_wa.unsqueeze(1), dq_ba, dq_wb.unsqueeze(1), dq_bb, dq_wc.unsqueeze(1), dq_bc, dq_m2, dq_m3,
            dk_wa.unsqueeze(1), dk_ba, dk_wb.unsqueeze(1), dk_bb, dk_wc.unsqueeze(1), dk_bc, dk_m2, dk_m3,
            dv_w_g.unsqueeze(1), dv_b_g, None, None,
        )


class _MkWindowV4EventFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, null_k, doc_id, event_id, window: int):
        qf = _clean_f32(q); kf = _clean_f32(k); vf = _clean_f32(v); nkf = _clean_f32(null_k)
        doc_i64 = _clean_i64(doc_id); ev_i64 = _clean_i64(event_id)
        ext = _get_v4_ext(qf.device)
        out, row_max, inv_sum = ext.mk_window_v4_event_fwd(qf, kf, vf, nkf, doc_i64, ev_i64, int(window), True)
        ctx.save_for_backward(qf, kf, vf, nkf, doc_i64, ev_i64, out, row_max, inv_sum)
        ctx.window = int(window)
        return out

    @staticmethod
    def backward(ctx, do):
        qf, kf, vf, nkf, doc_i64, ev_i64, out, row_max, inv_sum = ctx.saved_tensors
        ext = _get_v4_ext(qf.device)
        do_f = torch.zeros_like(out) if do is None else _clean_f32(do)
        dq, dk, dv, dnull = ext.mk_window_v4_event_bwd(
            qf, kf, vf, nkf, doc_i64, ev_i64, out, do_f, row_max, inv_sum, ctx.window
        )
        return dq, dk, dv, dnull, None, None, None


def mk_window_v4_event(q, k, v, null_k, doc_id, event_id, window: int):
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, null_k)):
        return _MkWindowV4EventFn.apply(q, k, v, null_k, doc_id, event_id, int(window))
    ext = _get_v4_ext(q.device)
    return ext.mk_window_v4_event_fwd(
        _clean_f32(q), _clean_f32(k), _clean_f32(v), _clean_f32(null_k),
        _clean_i64(doc_id), _clean_i64(event_id), int(window), False,
    )[0]


class _MkMixerPostPointerV4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_norm, window, delta, dnorm_w, dgate_val, route, is_lex, doc_id, keep_logit, read_term, bias_table, has_ptr: bool):
        xc = _clean_same(x_norm); wf = _clean_f32(window); df = _clean_f32(delta)
        dnw = _clean_f32(dnorm_w); dgv = _clean_f32(dgate_val)
        dev = xc.device
        dummy_i = torch.empty((0,), device=dev, dtype=torch.int64)
        dummy_u = torch.empty((0,), device=dev, dtype=torch.uint8)
        dummy_f = torch.empty((0,), device=dev, dtype=torch.float32)
        rc = _clean_i64(route) if has_ptr else dummy_i
        lu = _clean_u8(is_lex) if has_ptr else dummy_u
        di = _clean_i64(doc_id) if has_ptr else dummy_i
        kl = _clean_f32(keep_logit) if has_ptr else dummy_f
        rt = _clean_f32(read_term) if has_ptr else dummy_f
        bt = _clean_f32(bias_table) if has_ptr else dummy_f
        ext = _get_v4_ext(dev)
        mixed, dinv, keep, lpref, pw, ppi, per = ext.mk_mixer_post_pointer_v4_fwd(
            xc, wf, df, dnw, dgv, rc, lu, di, kl, rt, bt, bool(has_ptr), True
        )
        ctx.save_for_backward(xc, df, dnw, dgv, dinv, rc, lu, di, keep, lpref, pw, ppi, per)
        ctx.has_ptr = bool(has_ptr)
        ctx.x_dtype = xc.dtype
        return mixed

    @staticmethod
    def backward(ctx, dmixed):
        xc, df, dnw, dgv, dinv, rc, lu, di, keep, lpref, pw, ppi, per = ctx.saved_tensors
        ext = _get_v4_ext(xc.device)
        dm = torch.zeros(xc.shape, device=xc.device, dtype=torch.float32) if dmixed is None else _clean_f32(dmixed)
        dwin, ddel, ddnw, ddgate, dx, dklog, dread, dbias = ext.mk_mixer_post_pointer_v4_bwd(
            xc, df, dnw, dgv, dinv, rc, lu, di, keep, lpref, pw, ppi, per, dm, ctx.has_ptr
        )
        return (
            dx.to(ctx.x_dtype) if ctx.has_ptr else None,
            dwin, ddel, ddnw, ddgate,
            None, None, None,
            dklog if ctx.has_ptr else None,
            dread if ctx.has_ptr else None,
            dbias if ctx.has_ptr else None,
            None,
        )


class _MkMixerPostPointerV4FusedDgFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x_norm, window, delta, dnorm_w, dg_raw, dg_up_w, dg_up_b,
        route, is_lex, doc_id, keep_logit, read_term, bias_table, has_ptr: bool, out_fp16: bool,
    ):
        xc = _clean_same(x_norm); wf = _clean_f32(window); df = _clean_f32(delta)
        dnw = _clean_f32(dnorm_w); dgr = _clean_f32(dg_raw)
        dgw = _clean_f32(dg_up_w); dgb = _clean_f32(dg_up_b)
        dev = xc.device
        dummy_i = torch.empty((0,), device=dev, dtype=torch.int64)
        dummy_u = torch.empty((0,), device=dev, dtype=torch.uint8)
        dummy_f = torch.empty((0,), device=dev, dtype=torch.float32)
        rc = _clean_i64(route) if has_ptr else dummy_i
        lu = _clean_u8(is_lex) if has_ptr else dummy_u
        di = _clean_i64(doc_id) if has_ptr else dummy_i
        kl = _clean_f32(keep_logit) if has_ptr else dummy_f
        rt = _clean_f32(read_term) if has_ptr else dummy_f
        bt = _clean_f32(bias_table) if has_ptr else dummy_f
        ext = _get_v4_ext(dev)
        mixed, dinv, keep, lpref, pw, ppi, per = ext.mk_mixer_post_pointer_v4_fused_dg_fwd(
            xc, wf, df, dnw, dgr, dgw, dgb, rc, lu, di, kl, rt, bt, bool(has_ptr), True, bool(out_fp16)
        )
        ctx.save_for_backward(xc, df, dnw, dgr, dgw, dgb, dinv, rc, lu, di, keep, lpref, pw, ppi, per)
        ctx.has_ptr = bool(has_ptr)
        ctx.x_dtype = xc.dtype
        return mixed

    @staticmethod
    def backward(ctx, dmixed):
        xc, df, dnw, dgr, dgw, dgb, dinv, rc, lu, di, keep, lpref, pw, ppi, per = ctx.saved_tensors
        ext = _get_v4_ext(xc.device)
        dm = torch.zeros(xc.shape, device=xc.device, dtype=torch.float32) if dmixed is None else _clean_same(dmixed)
        dwin, ddel, ddnw, ddg_raw, ddg_w, ddg_b, dx, dklog, dread, dbias = ext.mk_mixer_post_pointer_v4_fused_dg_bwd(
            xc, df, dnw, dgr, dgw, dgb, dinv, rc, lu, di, keep, lpref, pw, ppi, per, dm, ctx.has_ptr
        )
        return (
            dx.to(ctx.x_dtype) if ctx.has_ptr else None,
            dwin, ddel, ddnw, ddg_raw, ddg_w, ddg_b,
            None, None, None,
            dklog if ctx.has_ptr else None,
            dread if ctx.has_ptr else None,
            dbias if ctx.has_ptr else None,
            None, None,
        )


class _MkPointerWeightsV4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_norm, route, is_lex, doc_id, keep_logit, read_term, bias_table):
        xc = _clean_same(x_norm); rc = _clean_i64(route)
        lu = _clean_u8(is_lex); di = _clean_i64(doc_id)
        kl = _clean_f32(keep_logit); rt = _clean_f32(read_term); bt = _clean_f32(bias_table)
        ext = _get_v4_ext(xc.device)
        pw, keep, lpref, ppi, per = ext.mk_pointer_weights_v4_fwd(xc, rc, lu, di, kl, rt, bt)
        ctx.save_for_backward(xc, rc, lu, di, keep, lpref, ppi, per)
        ctx.x_dtype = xc.dtype
        return pw

    @staticmethod
    def backward(ctx, dw):
        xc, rc, lu, di, keep, lpref, ppi, per = ctx.saved_tensors
        ext = _get_v4_ext(xc.device)
        dw_f = torch.zeros((xc.size(0), xc.size(1), 2), device=xc.device, dtype=torch.float32) if dw is None else _clean_f32(dw)
        dx, dklog, dread, dbias = ext.mk_pointer_weights_v4_bwd(xc, rc, lu, di, keep, lpref, ppi, per, dw_f)
        return dx.to(ctx.x_dtype), None, None, None, dklog, dread, dbias


# =============================================================================
# Bit-Exact Multimodal Reversible Q30 Autograd (1 Sync/Stack During Traversal)
# =============================================================================

def _v66_snapshot_block_dispatch(blocks) -> tuple:
    """Complete single-pass V6.6 dispatch/configuration + live tensor identity/version snapshot (closes H5, H2-R2, R6-P4!)."""
    items = [
        (
            "matmul_prec",
            bool(torch.backends.cuda.matmul.allow_tf32),
            bool(torch.backends.cudnn.allow_tf32),
            torch.get_float32_matmul_precision(),
        ),
        v66._capture_blocks_replay_snapshot(blocks),
    ]
    for blk in blocks:
        mx = blk._modules.get("mixer")
        items.append((
            "v66_mk_gen",
            id(blk),
            int(blk.__dict__.get("_v66_mk_gen", 0)),
            int(blk.__dict__.get("_triton_v65_gen", 0)),
            None if mx is None else int(mx.__dict__.get("_v66_mk_gen", 0)),
            None if mx is None else int(mx.__dict__.get("_triton_v65_gen", 0)),
        ))
    return tuple(items)


def _bump_v66_replay_gen(model: nn.Module) -> None:
    """Invalidate any in-flight V6.6 reversible graphs (inference-mode safe — closes M9!)."""
    seen_normal: set[int] = set()
    replaced_inf: dict[int, torch.Tensor] = {}
    for mod in model.modules():
        if isinstance(mod, (v65.ChordV65, v65.BlockV65, v65.MixerV65, v62.ClosMonarchLinear)):
            mod.__dict__["_triton_v65_gen"] = int(mod.__dict__.get("_triton_v65_gen", 0)) + 1
        if isinstance(mod, v65.MixerV65):
            cos_buf = mod._buffers.get("cos")
            if cos_buf is not None and not cos_buf.is_inference() and id(cos_buf) not in seen_normal:
                seen_normal.add(id(cos_buf))
                with torch.inference_mode(False), torch.no_grad():
                    cos_buf.copy_(cos_buf)
        if isinstance(mod, (v66.ChordV66, v66.BlockV66, v66.MixerV66, v66.DeepTerminalCopyReadoutV66)):
            mod.__dict__["_v66_mk_gen"] = int(mod.__dict__.get("_v66_mk_gen", 0)) + 1
        if isinstance(mod, v66.BlockV66):
            rgen = mod._buffers.get("_v66_replay_gen")
            if rgen is None:
                continue
            rid = id(rgen)
            if rgen.is_inference():
                new_rgen = replaced_inf.get(rid)
                if new_rgen is None:
                    with torch.inference_mode(False):
                        new_rgen = rgen.detach().clone() + 1
                    replaced_inf[rid] = new_rgen
                mod._buffers["_v66_replay_gen"] = new_rgen
            elif rid not in seen_normal:
                seen_normal.add(rid)
                with torch.inference_mode(False), torch.no_grad():
                    rgen.add_(1)


def _mk_v66_q30_advance_fallback(pair, blocks, start_idx, alpha, meta, v0):
    with torch.no_grad():
        for offset, block in enumerate(blocks):
            idx = start_idx + offset
            src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
            sq = v65.unpack_rail(pair, src_k)
            src_f = v62.dequantize(sq)
            df = block.f(src_f, meta, alpha, v0=v0)
            qf = v66._quantize_q30_checked(df)
            t_f = v62.dequantize(v66._checked_i64_add(sq, qf))
            dg = block.g(t_f, alpha)
            qg = v66._quantize_q30_checked(dg)
            dq = v66._checked_i64_add(qf, qg)
            pair = v66._checked_update_packed_rail(pair, dst_k, dq, sign=1)
    return pair


def _mk_v66_q30_backward_fallback(
    pair_init, du_init, dv_init, du_active_init: bool, dv_active_init: bool, meta, v0_saved, ctx
):
    pair = pair_init
    du_active = bool(du_active_init)
    dv_active = bool(dv_active_init)
    du = du_init.clone()
    dv = dv_init.clone()
    dv0 = None
    grads: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for offset in range(len(ctx.blocks) - 1, -1, -1):
            block = ctx.blocks[offset]
            idx = ctx.start_idx + offset
            src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
            sq = v65.unpack_rail(pair, src_k)
            dst_active = du_active if dst_k == "u" else dv_active
            d_dst = du if dst_k == "u" else dv
            b_params = list(
                dict.fromkeys(
                    t for t in (*block.parameters(), *block.buffers()) if t.requires_grad
                )
            )
            if dst_active:
                with torch.enable_grad(), torch.autocast(
                    device_type=ctx.device_type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled
                ):
                    src_in = v62.dequantize(sq).detach().requires_grad_()
                    v0_in = v0_saved.detach().requires_grad_() if ctx.has_v0 else None
                    df = block.f(src_in, meta, ctx.alpha, v0=v0_in)
                    qf = v66._quantize_q30_checked(df.detach())
                    t_in = v62._STE.apply(v66._checked_i64_add(sq, qf), src_in, df)
                    dg = block.g(t_in, ctx.alpha)
                    qg = v66._quantize_q30_checked(dg.detach())
                    dq = v66._checked_i64_add(qf, qg)
            else:
                with torch.autocast(
                    device_type=ctx.device_type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled
                ):
                    src_in = v62.dequantize(sq)
                    v0_in = v0_saved if ctx.has_v0 else None
                    df = block.f(src_in, meta, ctx.alpha, v0=v0_in)
                    qf = v66._quantize_q30_checked(df)
                    t_in = v62.dequantize(v66._checked_i64_add(sq, qf))
                    dg = block.g(t_in, ctx.alpha)
                    qg = v66._quantize_q30_checked(dg)
                    dq = v66._checked_i64_add(qf, qg)
            pair = v66._checked_update_packed_rail(pair, dst_k, dq, sign=-1)
            inputs = (src_in, v0_in, *b_params) if ctx.has_v0 else (src_in, *b_params)
            if dst_active:
                with torch.enable_grad(), v66._suspend_tensor_grad_hooks(b_params):
                    if df.requires_grad and dg.requires_grad:
                        d_df = d_dst if df.dtype == d_dst.dtype else d_dst.to(df.dtype)
                        d_dg = d_dst if dg.dtype == d_dst.dtype else d_dst.to(dg.dtype)
                        got = torch.autograd.grad((df, dg), inputs, (d_df, d_dg), allow_unused=True)
                    elif df.requires_grad:
                        d_df = d_dst if df.dtype == d_dst.dtype else d_dst.to(df.dtype)
                        got = torch.autograd.grad(df, inputs, d_df, allow_unused=True)
                    elif dg.requires_grad:
                        d_dg = d_dst if dg.dtype == d_dst.dtype else d_dst.to(dg.dtype)
                        got = torch.autograd.grad(dg, inputs, d_dg, allow_unused=True)
                    else:
                        got = (None,) * len(inputs)
            else:
                got = (None,) * len(inputs)
            if got[0] is not None:
                if src_k == "u":
                    du = du + got[0].float()
                    du_active = True
                else:
                    dv = dv + got[0].float()
                    dv_active = True
            if ctx.has_v0:
                if got[1] is not None:
                    g_v0 = got[1].float()
                    dv0 = g_v0 if dv0 is None else (dv0 + g_v0)
                p_grads = got[2:]
            else:
                p_grads = got[1:]
            for p, g in zip(b_params, p_grads):
                if g is not None:
                    pid = id(p)
                    grads[pid] = g if pid not in grads else grads[pid] + g
    return pair, du, dv, du_active, dv_active, dv0, grads


class _MegakernelLatticeReversibleV66(torch.autograd.Function):
    """Bit-exact reversible SeqSingleShear for Multimodal ChordV66 (1 sync/stack during traversal)."""

    @staticmethod
    def forward(
        ctx, u, v, uq, vq, meta, v0, blocks, start_idx, alpha, use_packed, stats_out, fallback_accum, fast_train, *params
    ):
        ctx.blocks = blocks
        ctx.start_idx = int(start_idx)
        ctx.alpha = float(alpha)
        dev = uq.device
        ctx.device_type = dev.type
        ctx.amp_enabled = torch.is_autocast_enabled(dev.type)
        ctx.amp_dtype = torch.get_autocast_dtype(dev.type)
        ctx.has_v0 = v0 is not None
        ctx.meta_has_route = meta.route is not None
        ctx.fine_mem = meta.fine_mem
        ctx.use_packed = bool(use_packed)
        ctx.stats_out = stats_out
        ctx.fallback_accum = fallback_accum
        ctx.fast_train = bool(fast_train)
        ctx.num_grad_params = len(params)
        # Store stable parameter IDs & full dispatch + metadata snapshot (closes H6, H2-R2, R5-P2!)
        ctx.param_ids = tuple(id(p) for p in params)
        if not ctx.fast_train:
            ctx.dispatch_snapshot = _v66_snapshot_block_dispatch(blocks)
            ctx.live_meta_ref = meta
            ctx.meta_snap = v66._capture_meta_snapshot(meta)
        else:
            ctx.dispatch_snapshot = None
            ctx.live_meta_ref = None
            ctx.meta_snap = None

        ext3 = mk3._get_mk_ext(dev)
        ext4 = _get_v4_ext(dev)
        if use_packed:
            pair_init = v65.checked_pack_initial_rails(uq, vq)
        else:
            pair_init = v65.PackedRailPair(False, uq.clone(), vq.clone(), None, fallbacks=0)
        ctx.packed_init = pair_init.packed

        pair = pair_init
        # flags: [0]=FloatingPointError, [1]=packed fallback, [2]=signed int64 OverflowError (closes H3-R4!)
        flags = torch.zeros(3, device=dev, dtype=torch.int32)
        dummy_r = torch.empty((0,), device=dev, dtype=torch.uint8)
        with torch.no_grad():
            for offset, block in enumerate(blocks):
                idx = ctx.start_idx + offset
                src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
                src_raw = (pair.u if src_k == "u" else pair.v).contiguous()
                dst_raw = (pair.u if dst_k == "u" else pair.v).contiguous()
                r_raw = pair.r.contiguous() if pair.packed else dummy_r
                src_f = ext3.mk_q30_unpack(src_raw, r_raw, pair.packed)
                df = block.f(src_f, meta, ctx.alpha, v0=v0)
                qf, t_f = ext4.mk_q30_df_shear_v4(src_raw, r_raw, _clean_same(df), flags, pair.packed)
                dg = block.g(t_f, ctx.alpha)
                out_q = ext4.mk_q30_dg_update_v4(qf, _clean_same(dg), dst_raw, flags, 1, pair.packed)
                if dst_k == "u":
                    pair = v65.PackedRailPair(pair.packed, out_q, pair.v, pair.r, pair.fallbacks)
                else:
                    pair = v65.PackedRailPair(pair.packed, pair.u, out_q, pair.r, pair.fallbacks)

            f0, f1, f2 = flags.tolist()
            if f1 != 0:
                # Packed widening takes strict precedence: temporary zeros written on packed overflow
                # can trigger spurious f0/f2 in later layers; lossless checked fallback decides (closes H1-R5!).
                pair = _mk_v66_q30_advance_fallback(pair_init, blocks, ctx.start_idx, ctx.alpha, meta, v0)
            elif f0 != 0:
                raise FloatingPointError("Nonfinite or out-of-range activation before Q30 quantization")
            elif f2 != 0:
                raise OverflowError("Signed int64 Q30 rail addition overflow (would wrap around 2^64)")

        uq_end = v65.unpack_rail(pair, "u")
        vq_end = v65.unpack_rail(pair, "v")
        ctx.packed_end = pair.packed
        ctx.fallbacks = pair.fallbacks
        r_end = pair.r.contiguous() if pair.packed else dummy_r
        u_end = ext3.mk_q30_unpack(pair.u.contiguous(), r_end, pair.packed)
        v_end = ext3.mk_q30_unpack(pair.v.contiguous(), r_end, pair.packed)

        if stats_out is not None:
            end_bytes = int(v65.rail_storage_bytes(pair))
            init_bytes = int(v65.rail_storage_bytes(pair_init))
            stats_out["packed_end"] = bool(pair.packed)
            stats_out["forward_fallbacks"] = int(pair.fallbacks)
            stats_out["saved_end_rail_bytes"] = end_bytes
            stats_out["saved_init_rail_bytes"] = init_bytes
            stats_out["saved_rail_bytes"] = v66._distinct_rail_bytes(pair, pair_init)
            stats_out["wide_rail_bytes"] = int(2 * uq_end.numel() * uq_end.element_size())
            stats_out["amp_enabled"] = bool(ctx.amp_enabled)
            stats_out["effective_dtype"] = str(ctx.amp_dtype) if ctx.amp_enabled else "torch.float32"
            stats_out["backward_fallbacks"] = None
        if fallback_accum is not None:
            fallback_accum[0] += int(pair.fallbacks)

        if ctx.fast_train:
            saved = [
                pair.u, pair.v,
                pair_init.u, pair_init.v,
                meta.lexical_id, meta.is_lex, meta.modality,
                meta.doc_id, meta.event_id, meta.span_id,
            ]
        else:
            saved = [
                pair.u, pair.v,
                pair_init.u, pair_init.v,
                meta.lexical_id.detach().clone(),
                meta.is_lex.detach().clone(),
                meta.modality.detach().clone(),
                meta.doc_id.detach().clone(),
                meta.event_id.detach().clone(),
                meta.span_id.detach().clone(),
            ]
        if pair.packed:
            saved.append(pair.r)
        if pair_init.packed:
            saved.append(pair_init.r)
        if meta.route is not None:
            saved.append(meta.route if ctx.fast_train else meta.route.detach().clone())
        if v0 is not None:
            saved.append(v0)
        if ctx.fast_train:
            ctx.num_prefix_saved = len(saved)
            ctx.save_for_backward(*saved, *params)
        else:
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
        if not ctx.fast_train:
            if _v66_snapshot_block_dispatch(ctx.blocks) != ctx.dispatch_snapshot:
                raise RuntimeError("Reversible replay aborted: V6.6 dispatch, parameters, or configuration mutated between forward and backward")
            if not v66._snapshot_matches_meta(ctx.meta_snap, ctx.live_meta_ref):
                raise RuntimeError("Reversible replay aborted: schedule metadata mutated between forward and backward")
        all_saved = ctx.saved_tensors
        prefix = list(all_saved[:ctx.num_prefix_saved])

        u_raw = prefix.pop(0); v_raw = prefix.pop(0)
        u_init_raw = prefix.pop(0); v_init_raw = prefix.pop(0)
        lex_id = prefix.pop(0); is_lex = prefix.pop(0); modality = prefix.pop(0)
        doc_id = prefix.pop(0); event_id = prefix.pop(0); span_id = prefix.pop(0)
        r_raw = prefix.pop(0) if ctx.packed_end else None
        r_init_raw = prefix.pop(0) if ctx.packed_init else None
        route = prefix.pop(0) if ctx.meta_has_route else None
        v0_saved = prefix.pop(0) if ctx.has_v0 else None

        pair = v65.PackedRailPair(ctx.packed_end, u_raw, v_raw, r_raw, ctx.fallbacks)
        pair_init_ref = v65.PackedRailPair(ctx.packed_init, u_init_raw, v_init_raw, r_init_raw, 0)
        meta = v66.MultimodalBatchMeta(
            lexical_id=lex_id, is_lex=is_lex, modality=modality,
            doc_id=doc_id, event_id=event_id, span_id=span_id,
            route=route, fine_mem=ctx.fine_mem,
        )
        dev = u_raw.device
        ext3 = mk3._get_mk_ext(dev)
        ext4 = _get_v4_ext(dev)
        dummy_r = torch.empty((0,), device=dev, dtype=torch.uint8)
        du_active_init = du is not None
        dv_active_init = dv is not None
        du_init = torch.zeros(u_raw.shape, device=dev, dtype=torch.float32) if not du_active_init else du.float()
        dv_init = torch.zeros(v_raw.shape, device=dev, dtype=torch.float32) if not dv_active_init else dv.float()
        pair_init = pair
        du_active = du_active_init
        dv_active = dv_active_init
        du = du_init; dv = dv_init
        dv0 = None
        grads: dict[int, torch.Tensor] = {}
        flags = torch.zeros(3, device=dev, dtype=torch.int32)

        with torch.no_grad():
            for offset in range(len(ctx.blocks) - 1, -1, -1):
                block = ctx.blocks[offset]
                idx = ctx.start_idx + offset
                src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
                dst_active = du_active if dst_k == "u" else dv_active
                d_dst = du if dst_k == "u" else dv
                b_params = list(
                    dict.fromkeys(
                        t for t in (*block.parameters(), *block.buffers()) if t.requires_grad
                    )
                )

                src_raw = (pair.u if src_k == "u" else pair.v).contiguous()
                dst_raw = (pair.u if dst_k == "u" else pair.v).contiguous()
                r_c = pair.r.contiguous() if pair.packed else dummy_r

                if dst_active:
                    with torch.enable_grad(), torch.autocast(
                        device_type=ctx.device_type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled
                    ):
                        src_in = ext3.mk_q30_unpack(src_raw, r_c, pair.packed).detach().requires_grad_()
                        v0_in = v0_saved.detach().requires_grad_() if ctx.has_v0 else None
                        df = block.f(src_in, meta, ctx.alpha, v0=v0_in)
                        qf, t_f = ext4.mk_q30_df_shear_v4(src_raw, r_c, _clean_same(df.detach()), flags, pair.packed)
                        t_in = tc65._STEPreDequant.apply(t_f, src_in, df)
                        dg = block.g(t_in, ctx.alpha)
                else:
                    with torch.autocast(
                        device_type=ctx.device_type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled
                    ):
                        src_in = ext3.mk_q30_unpack(src_raw, r_c, pair.packed)
                        v0_in = v0_saved if ctx.has_v0 else None
                        df = block.f(src_in, meta, ctx.alpha, v0=v0_in)
                        qf, t_f = ext4.mk_q30_df_shear_v4(src_raw, r_c, _clean_same(df), flags, pair.packed)
                        dg = block.g(t_f, ctx.alpha)

                out_q = ext4.mk_q30_dg_update_v4(qf, _clean_same(dg.detach()), dst_raw, flags, -1, pair.packed)
                if dst_k == "u":
                    pair = v65.PackedRailPair(pair.packed, out_q, pair.v, pair.r, pair.fallbacks)
                else:
                    pair = v65.PackedRailPair(pair.packed, pair.u, out_q, pair.r, pair.fallbacks)

                inputs = (src_in, v0_in, *b_params) if ctx.has_v0 else (src_in, *b_params)
                # Differentiate ONLY active destination rails with grad graph & prevent double param-hook fire (closes M9 & R8-P5!)
                if dst_active:
                    with torch.enable_grad(), v66._suspend_tensor_grad_hooks(b_params):
                        if df.requires_grad and dg.requires_grad:
                            d_df = d_dst if df.dtype == d_dst.dtype else d_dst.to(df.dtype)
                            d_dg = d_dst if dg.dtype == d_dst.dtype else d_dst.to(dg.dtype)
                            got = torch.autograd.grad((df, dg), inputs, (d_df, d_dg), allow_unused=True)
                        elif df.requires_grad:
                            d_df = d_dst if df.dtype == d_dst.dtype else d_dst.to(df.dtype)
                            got = torch.autograd.grad(df, inputs, d_df, allow_unused=True)
                        elif dg.requires_grad:
                            d_dg = d_dst if dg.dtype == d_dst.dtype else d_dst.to(dg.dtype)
                            got = torch.autograd.grad(dg, inputs, d_dg, allow_unused=True)
                        else:
                            got = (None,) * len(inputs)
                else:
                    got = (None,) * len(inputs)
                if got[0] is not None:
                    if src_k == "u":
                        du = du + got[0].float()
                        du_active = True
                    else:
                        dv = dv + got[0].float()
                        dv_active = True
                if ctx.has_v0:
                    if got[1] is not None:
                        g_v0 = got[1].float()
                        dv0 = g_v0 if dv0 is None else (dv0 + g_v0)
                    p_grads = got[2:]
                else:
                    p_grads = got[1:]
                for p, g in zip(b_params, p_grads):
                    if g is not None:
                        pid = id(p)
                        grads[pid] = g if pid not in grads else grads[pid] + g

            f0, f1, f2 = flags.tolist()
            if f1 != 0:
                # Packed widening takes strict precedence over speculative f0/f2 flags (closes H1-R5!).
                pair, du, dv, du_active, dv_active, dv0, grads = _mk_v66_q30_backward_fallback(
                    pair_init, du_init, dv_init, du_active_init, dv_active_init, meta, v0_saved, ctx
                )
            elif f0 != 0:
                raise FloatingPointError("Nonfinite or out-of-range activation during Q30 reversible backward")
            elif f2 != 0:
                raise OverflowError("Signed int64 Q30 rail overflow during reversible backward")

            # Exact zero-collision initial Q30 rail verification (closes R9-P2 & H2-R7!)
            if not ctx.fast_train:
                uq_rec = v65.unpack_rail(pair, "u")
                vq_rec = v65.unpack_rail(pair, "v")
                uq_init = v65.unpack_rail(pair_init_ref, "u")
                vq_init = v65.unpack_rail(pair_init_ref, "v")
                if not (bool(torch.equal(uq_rec, uq_init)) and bool(torch.equal(vq_rec, vq_init))):
                    raise RuntimeError(
                        "Reversible replay aborted: reconstructed initial Q30 rails disagree with forward input"
                    )

        bwd_fb = int(pair.fallbacks - ctx.fallbacks)
        if ctx.stats_out is not None:
            ctx.stats_out["backward_fallbacks"] = bwd_fb
            ctx.stats_out["total_fallbacks"] = int(pair.fallbacks)
        if ctx.fallback_accum is not None:
            ctx.fallback_accum[0] += bwd_fb

        dv0_out = None if (not ctx.has_v0 or dv0 is None) else dv0.to(v0_saved.dtype)
        return (
            (du if du_active else None), (dv if dv_active else None),
            None, None, None, dv0_out, None, None, None, None, None, None, None,
            *(grads.get(pid) for pid in ctx.param_ids),
        )


# =============================================================================
# Bound Patched Methods & Per-Instance Patcher (`enable_chord_v66_megakernel`)
# =============================================================================

def _no_global_module_hooks() -> bool:
    """Return True iff no global PyTorch module forward/backward hooks are registered (closes H1-R8!)."""
    nn_mod = torch.nn.modules.module
    return not (
        getattr(nn_mod, "_global_forward_pre_hooks", None)
        or getattr(nn_mod, "_global_forward_hooks", None)
        or getattr(nn_mod, "_global_backward_pre_hooks", None)
        or getattr(nn_mod, "_global_backward_hooks", None)
    )


def _mk_v66_mixer_forward(self, x, meta, v0=None):
    if x.size(0) == 0 or x.size(1) == 0:
        return self.wo(x)
    b_sz, n_len, dim = x.shape
    has_ptr = (self.pointer is not None) and (meta.route is not None)
    amp_enabled = torch.is_autocast_enabled("cuda")
    amp_dtype = torch.get_autocast_dtype("cuda") if amp_enabled else None
    dtype_ok = (
        x.dtype in (torch.float16, torch.float32)
        and (v0 is None or v0.dtype in (torch.float16, torch.float32))
        and ((not amp_enabled) or amp_dtype == torch.float16)
    )
    can_v4 = (
        x.is_cuda
        and dtype_ok
        and _no_global_module_hooks()
        and type(self) is v66.MixerV66
        and (not self.cos.requires_grad)
        and (not self.sin.requires_grad)
        and "split" not in self.__dict__
        and "window_read" not in self.__dict__
        and n_len < v66.MAX_SEQ_LEN
        and meta.doc_id.shape == (b_sz, n_len)
        and meta.doc_id.device == x.device
        and meta.event_id.shape == (b_sz, n_len)
        and meta.is_lex.shape == (b_sz, n_len)
        and type(self.delta_q_conv) is v66.DocMaskedConjunctiveShortConv
        and type(self.delta_k_conv) is v66.DocMaskedConjunctiveShortConv
        and type(self.delta_v_conv) is v66.DocMaskedSignedShortConv
        and "forward" not in self.delta_q_conv.__dict__
        and "forward" not in self.delta_k_conv.__dict__
        and "forward" not in self.delta_v_conv.__dict__
        and mk3._no_hooks(self.delta_q_conv) and mk3._no_hooks(self.delta_k_conv) and mk3._no_hooks(self.delta_v_conv)
        and type(self.delta_norm) is v63.PerHeadRMSNorm
        and "forward" not in self.delta_norm.__dict__
        and mk3._no_hooks(self.delta_norm)
        and float(self.delta_norm.eps) == 1e-6
        and self.d in (32, 64)
        and dim <= 1024
        and 1 <= self.window <= 32
        and self.delta_solver == "triangular"
        and self.chunk_size in (16, 32)
        and (
            (not has_ptr) or (
                type(self.pointer) is v66.SuffixCopyPointerV66
                and "forward" not in self.pointer.__dict__
                and "weights" not in self.pointer.__dict__
                and "weights_with_probs" not in self.pointer.__dict__
                and mk3._no_hooks(self.pointer)
                and meta.route.shape == (b_sz, n_len, 2)
            )
        )
    )
    if not can_v4:
        return v66.MixerV66.forward(self, x, meta, v0=v0)

    # 1. WMMA Clos-3 wqkv
    qkv = self.wqkv(x)
    if qkv.dtype not in (torch.float16, torch.float32):
        return v66.MixerV66.forward(self, x, meta, v0=v0)
    cos_f, sin_f = mk3._get_rope_f32(self, n_len)
    has_v0 = (v0 is not None) and (self.v0_logit is not None)

    # 2. Fused Document-Masked Mixer Pre V4 (WITH conv biases + RoPE + pre-read q reset + segmented lag-1)
    pre_params = (
        qkv, v0 if has_v0 else None, self.v0_logit if has_v0 else None,
        cos_f, sin_f, meta.doc_id,
        self.delta_q_conv.conv_a.weight, self.delta_q_conv.conv_a.bias,
        self.delta_q_conv.conv_b.weight, self.delta_q_conv.conv_b.bias,
        self.delta_q_conv.conv_c.weight, self.delta_q_conv.conv_c.bias,
        self.delta_q_conv.mix2, self.delta_q_conv.mix3,
        self.delta_k_conv.conv_a.weight, self.delta_k_conv.conv_a.bias,
        self.delta_k_conv.conv_b.weight, self.delta_k_conv.conv_b.bias,
        self.delta_k_conv.conv_c.weight, self.delta_k_conv.conv_c.bias,
        self.delta_k_conv.mix2, self.delta_k_conv.mix3,
        self.delta_v_conv.conv.weight, self.delta_v_conv.conv.bias,
    )
    if torch.is_grad_enabled() and any((t is not None and t.requires_grad) for t in pre_params):
        q_win, k_win, v_win, q_del, k_del, v_del = _MkMixerPreV4Fn.apply(
            *pre_params, self.heads, self.delta_lag_keys
        )
    else:
        ext4 = _get_v4_ext(x.device)
        qkv_c = _clean_same(qkv)
        dummy_f = torch.empty((0,), device=x.device, dtype=torch.float32)
        q_win, k_win, v_win, q_del, k_del, v_del = ext4.mk_mixer_pre_v4_fwd(
            qkv_c,
            _clean_f32(v0) if has_v0 else dummy_f,
            _clean_f32(self.v0_logit) if has_v0 else dummy_f,
            cos_f, sin_f, _clean_i64(meta.doc_id),
            _clean_f32(self.delta_q_conv.conv_a.weight).squeeze(1), _clean_f32(self.delta_q_conv.conv_a.bias),
            _clean_f32(self.delta_q_conv.conv_b.weight).squeeze(1), _clean_f32(self.delta_q_conv.conv_b.bias),
            _clean_f32(self.delta_q_conv.conv_c.weight).squeeze(1), _clean_f32(self.delta_q_conv.conv_c.bias),
            _clean_f32(self.delta_q_conv.mix2), _clean_f32(self.delta_q_conv.mix3),
            _clean_f32(self.delta_k_conv.conv_a.weight).squeeze(1), _clean_f32(self.delta_k_conv.conv_a.bias),
            _clean_f32(self.delta_k_conv.conv_b.weight).squeeze(1), _clean_f32(self.delta_k_conv.conv_b.bias),
            _clean_f32(self.delta_k_conv.conv_c.weight).squeeze(1), _clean_f32(self.delta_k_conv.conv_c.bias),
            _clean_f32(self.delta_k_conv.mix2), _clean_f32(self.delta_k_conv.mix3),
            _clean_f32(self.delta_v_conv.conv.weight).squeeze(1), _clean_f32(self.delta_v_conv.conv.bias),
            self.heads, has_v0, self.delta_lag_keys,
        )

    # 3. Document & Completed-Event Masked 8-Thread Sub-Warp Window Attention V4
    window = mk_window_v4_event(q_win, k_win, v_win, self.null_key, meta.doc_id, meta.event_id, self.window)

    # 4 & 5. Batched Aux Down-Proj + Protected Delta Gates V4 + Delta V3 + Post-Mixer Typed Pointer V4
    # Test module type BEFORE accessing `.down` (closes M11!)
    is_factored_dg = (
        type(self.delta_gates) in (v66.AffineDeltaGatesV66, v63.FactoredDeltaGates)
        and "forward" not in self.delta_gates.__dict__ and mk3._no_hooks(self.delta_gates)
    )
    dg_direct = bool(self.delta_gates.down is None) if is_factored_dg else False
    can_fuse_aux = (
        is_factored_dg
        and (
            (dg_direct and type(self.delta_gates.up) is nn.Linear and "forward" not in self.delta_gates.up.__dict__ and mk3._no_hooks(self.delta_gates.up) and self.delta_gates.up.in_features == dim)
            or (
                (not dg_direct)
                and type(self.delta_gates.down) is nn.Linear and self.delta_gates.down.bias is None
                and "forward" not in self.delta_gates.down.__dict__ and mk3._no_hooks(self.delta_gates.down)
                and type(self.delta_gates.up) is nn.Linear and "forward" not in self.delta_gates.up.__dict__ and mk3._no_hooks(self.delta_gates.up)
            )
        )
        and type(self.delta_gate) is v63.CalibratedDeltaGate
        and "forward" not in self.delta_gate.__dict__ and mk3._no_hooks(self.delta_gate)
        and type(self.delta_gate.down) is nn.Linear and self.delta_gate.down.bias is None
        and "forward" not in self.delta_gate.down.__dict__ and mk3._no_hooks(self.delta_gate.down)
        and type(self.delta_gate.up) is nn.Linear and self.delta_gate.up.bias is not None
        and "forward" not in self.delta_gate.up.__dict__ and mk3._no_hooks(self.delta_gate.up)
        and self.delta_gate.down.out_features == 16
        and dim <= 256
        and (
            (not has_ptr) or (
                type(self.pointer.keep) is nn.Linear and type(self.pointer.read) is nn.Linear
                and "forward" not in self.pointer.keep.__dict__ and "forward" not in self.pointer.read.__dict__
                and mk3._no_hooks(self.pointer.keep) and mk3._no_hooks(self.pointer.read)
            )
        )
    )
    amp_on = amp_enabled and (amp_dtype == torch.float16)
    wo_fp16_in = (
        amp_on
        and isinstance(self.wo, v62.ClosMonarchLinear) and mk3._no_hooks(self.wo)
        and getattr(self.wo.__dict__.get("forward"), "__func__", None) is mk3._mk_clos3_forward
        and self.wo.b3 is not None and self.wo.in_features <= self.wo.out_features
        and self.wo.a <= 16 and self.wo.b <= 16
    )

    if can_fuse_aux:
        with v66._autocast_disabled(x.device):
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
                dg_mid = aux[..., :r_dg] if type(self.delta_gates) is v66.AffineDeltaGatesV66 else F.silu(aux[..., :r_dg])
                dg_raw = F.linear(
                    dg_mid,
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
                a, beta_w = _MkDeltaGatesActV4Fn.apply(
                    dg_raw, meta.is_lex, meta.doc_id, v66.CAP, v66.BETA_MAX, self.n_protected_heads, self.delta_lag_keys
                )
            else:
                a, beta_w = _get_v4_ext(x.device).mk_delta_gates_act_v4_fwd(
                    _clean_f32(dg_raw), _clean_u8(meta.is_lex), _clean_i64(meta.doc_id),
                    v66.CAP, v66.BETA_MAX, self.n_protected_heads, self.delta_lag_keys,
                )
        delta = mk3.mk_delta_v3(q_del, k_del, v_del, a, beta_w, chunk_size=self.chunk_size)
        post_tensors = (
            x, window, delta, self.delta_norm.weight,
            dgate_raw16, self.delta_gate.up.weight, self.delta_gate.up.bias,
            keep_logit, read_term, bias_table,
        )
        if torch.is_grad_enabled() and any((t is not None and t.requires_grad) for t in post_tensors):
            mixed = _MkMixerPostPointerV4FusedDgFn.apply(
                x, window, delta, self.delta_norm.weight,
                dgate_raw16, self.delta_gate.up.weight, self.delta_gate.up.bias,
                meta.route, meta.is_lex, meta.doc_id, keep_logit, read_term, bias_table, has_ptr, wo_fp16_in,
            )
        else:
            ext4 = _get_v4_ext(x.device)
            dummy_i = torch.empty((0,), device=x.device, dtype=torch.int64)
            dummy_u = torch.empty((0,), device=x.device, dtype=torch.uint8)
            dummy_f = torch.empty((0,), device=x.device, dtype=torch.float32)
            mixed = ext4.mk_mixer_post_pointer_v4_fused_dg_fwd(
                _clean_same(x), _clean_f32(window), _clean_f32(delta),
                _clean_f32(self.delta_norm.weight),
                _clean_f32(dgate_raw16), _clean_f32(self.delta_gate.up.weight), _clean_f32(self.delta_gate.up.bias),
                _clean_i64(meta.route) if has_ptr else dummy_i,
                _clean_u8(meta.is_lex) if has_ptr else dummy_u,
                _clean_i64(meta.doc_id) if has_ptr else dummy_i,
                _clean_f32(keep_logit) if has_ptr else dummy_f,
                _clean_f32(read_term) if has_ptr else dummy_f,
                _clean_f32(bias_table) if has_ptr else dummy_f,
                has_ptr, False, wo_fp16_in,
            )[0]
    else:
        with v66._autocast_disabled(x.device):
            xf = x.float()
            dg_raw = self.delta_gates(xf)
            if torch.is_grad_enabled() and dg_raw.requires_grad:
                a, beta_w = _MkDeltaGatesActV4Fn.apply(
                    dg_raw, meta.is_lex, meta.doc_id, v66.CAP, v66.BETA_MAX, self.n_protected_heads, self.delta_lag_keys
                )
            else:
                a, beta_w = _get_v4_ext(x.device).mk_delta_gates_act_v4_fwd(
                    _clean_f32(dg_raw), _clean_u8(meta.is_lex), _clean_i64(meta.doc_id),
                    v66.CAP, v66.BETA_MAX, self.n_protected_heads, self.delta_lag_keys,
                )
        delta = mk3.mk_delta_v3(q_del, k_del, v_del, a, beta_w, chunk_size=self.chunk_size)
        with v66._autocast_disabled(x.device):
            dgate_val = self.delta_gate(xf)
            if has_ptr:
                keep_logit = self.pointer.keep(xf).squeeze(-1)
                read_term = self.pointer.read(xf).squeeze(-1)
                bias_table = self.pointer.bias_table
            else:
                keep_logit = read_term = bias_table = None
        post_tensors = (x, window, delta, self.delta_norm.weight, dgate_val, keep_logit, read_term, bias_table)
        if torch.is_grad_enabled() and any((t is not None and t.requires_grad) for t in post_tensors):
            mixed = _MkMixerPostPointerV4Fn.apply(
                x, window, delta, self.delta_norm.weight, dgate_val,
                meta.route, meta.is_lex, meta.doc_id, keep_logit, read_term, bias_table, has_ptr,
            )
        else:
            ext4 = _get_v4_ext(x.device)
            dummy_i = torch.empty((0,), device=x.device, dtype=torch.int64)
            dummy_u = torch.empty((0,), device=x.device, dtype=torch.uint8)
            dummy_f = torch.empty((0,), device=x.device, dtype=torch.float32)
            mixed = ext4.mk_mixer_post_pointer_v4_fwd(
                _clean_same(x), _clean_f32(window), _clean_f32(delta),
                _clean_f32(self.delta_norm.weight), _clean_f32(dgate_val),
                _clean_i64(meta.route) if has_ptr else dummy_i,
                _clean_u8(meta.is_lex) if has_ptr else dummy_u,
                _clean_i64(meta.doc_id) if has_ptr else dummy_i,
                _clean_f32(keep_logit) if has_ptr else dummy_f,
                _clean_f32(read_term) if has_ptr else dummy_f,
                _clean_f32(bias_table) if has_ptr else dummy_f,
                has_ptr, False,
            )[0]

    return self.wo(mixed)


class _MkDenseRetrievalFastCudaFn(torch.autograd.Function):
    """Memory-bounded Tensor-Core FP16 / FP32 CUDA dense semantic retrieval for Megakernel V4 training.

    Avoids Tesla T4 1/32nd-rate FP64 GEMMs while maintaining <32 MB peak memory, FP32 online softmax,
    and GradScaler-overflow-proof dynamic prescaling on FP16 Tensor Core backward matmuls.
    """

    @staticmethod
    def forward(ctx, q_f, k_f, v_f, tau_f, null_l_f, vis_eff, use_fp16_tc: bool):
        b, k_r, q_len, d_m = q_f.shape
        m_len = k_f.size(2)
        q_chunk = max(1, min(q_len, 4_000_000 // max(1, b * k_r * max(m_len, 1)), 512))

        out_f = torch.empty((b, k_r, q_len, d_m), dtype=torch.float32, device=q_f.device)
        log_z = torch.empty((b, k_r, q_len, 1), dtype=torch.float32, device=q_f.device)
        zeros_1 = q_f.new_zeros((1,))
        neg_big = q_f.new_full((1,), -1e9)
        neg_inf = -math.inf

        if use_fp16_tc:
            kt_h = k_f.transpose(-1, -2).half()
            v_h = v_f.half()
        else:
            kt_f = k_f.transpose(-1, -2)

        for q0 in range(0, q_len, q_chunk):
            q1 = min(q_len, q0 + q_chunk)
            qc = q1 - q0
            q_sl = q_f[:, :, q0:q1, :]
            vis_q = vis_eff[:, :, q0:q1, :]
            if use_fp16_tc:
                s_raw = torch.matmul(q_sl.half(), kt_h).float()
            else:
                s_raw = torch.matmul(q_sl, kt_f)
            scores = (tau_f * s_raw).masked_fill(~vis_q, neg_inf)
            row_max = torch.maximum(null_l_f.expand(b, k_r, qc, 1), scores.amax(dim=-1, keepdim=True))
            e_null = (null_l_f - row_max).exp()
            s_safe = torch.where(vis_q, scores - row_max, neg_big)
            e_m = torch.where(vis_q, s_safe.exp(), zeros_1)
            z = e_null + e_m.sum(dim=-1, keepdim=True)
            log_z[:, :, q0:q1, :] = row_max + z.log()
            w_m = e_m / z
            if use_fp16_tc:
                out_f[:, :, q0:q1, :] = torch.matmul(w_m.half(), v_h).float()
            else:
                out_f[:, :, q0:q1, :] = torch.matmul(w_m, v_f)

        ctx.save_for_backward(q_f, k_f, v_f, tau_f, null_l_f, vis_eff, out_f, log_z)
        ctx.q_chunk = int(q_chunk)
        ctx.use_fp16_tc = bool(use_fp16_tc)
        return out_f

    @staticmethod
    def backward(ctx, d_out):
        if d_out is None:
            return None, None, None, None, None, None, None
        q_f, k_f, v_f, tau_f, null_l_f, vis_eff, out_f, log_z = ctx.saved_tensors
        b, k_r, q_len, _ = q_f.shape
        q_chunk = ctx.q_chunk
        use_fp16_tc = ctx.use_fp16_tc

        dq = torch.zeros_like(q_f) if ctx.needs_input_grad[0] else None
        dk = torch.zeros_like(k_f) if ctx.needs_input_grad[1] else None
        dv = torch.zeros_like(v_f) if ctx.needs_input_grad[2] else None
        dtau = torch.zeros_like(tau_f) if ctx.needs_input_grad[3] else None
        dnull = torch.zeros_like(null_l_f) if ctx.needs_input_grad[4] else None

        zeros_1 = q_f.new_zeros((1,))
        if use_fp16_tc:
            k_h = k_f.half()
            kt_h = k_h.transpose(-1, -2)
            vt_h = v_f.transpose(-1, -2).half()
        else:
            kt_f = k_f.transpose(-1, -2)
            vt_f = v_f.transpose(-1, -2)

        for q0 in range(0, q_len, q_chunk):
            q1 = min(q_len, q0 + q_chunk)
            q_sl = q_f[:, :, q0:q1, :]
            vis_q = vis_eff[:, :, q0:q1, :]
            lz_sl = log_z[:, :, q0:q1, :]
            do_sl = d_out[:, :, q0:q1, :].float()
            o_sl = out_f[:, :, q0:q1, :]

            if use_fp16_tc:
                q_h = q_sl.half()
                s_raw = torch.matmul(q_h, kt_h).float()
            else:
                s_raw = torch.matmul(q_sl, kt_f)
            scores = tau_f * s_raw
            w_m = torch.where(
                vis_q,
                torch.where(vis_q, scores - lz_sl, zeros_1).clamp_min(-1e9).exp(),
                zeros_1,
            )
            w_null = (null_l_f - lz_sl).exp()

            if use_fp16_tc:
                # Dynamic per-chunk prescaling prevents FP16 overflow under large GradScaler factors!
                s_do = do_sl.abs().amax().clamp_min(1.0)
                do_h = (do_sl / s_do).half()
                if dv is not None:
                    dv.add_(torch.matmul(w_m.half().transpose(-1, -2), do_h).float() * s_do)
                dw_m = torch.matmul(do_h, vt_h).float() * s_do
            else:
                if dv is not None:
                    dv.add_(torch.matmul(w_m.transpose(-1, -2), do_sl))
                dw_m = torch.matmul(do_sl, vt_f)

            d_dot = (o_sl * do_sl).sum(dim=-1, keepdim=True)
            ds_m = w_m * (dw_m - d_dot)
            if dnull is not None:
                dnull.add_((-w_null * d_dot).sum(dim=(0, 2, 3), keepdim=True))
            if dtau is not None:
                dtau.add_((ds_m * s_raw).sum(dim=(0, 2, 3), keepdim=True))
            if use_fp16_tc:
                s_ds = ds_m.abs().amax().clamp_min(1e-6)
                ds_h = (ds_m / s_ds).half()
                if dq is not None:
                    dq[:, :, q0:q1, :] = tau_f * (torch.matmul(ds_h, k_h).float() * s_ds)
                if dk is not None:
                    dk.add_(tau_f * (torch.matmul(ds_h.transpose(-1, -2), q_h).float() * s_ds))
            else:
                if dq is not None:
                    dq[:, :, q0:q1, :] = tau_f * torch.matmul(ds_m, k_f)
                if dk is not None:
                    dk.add_(tau_f * torch.matmul(ds_m.transpose(-1, -2), q_sl))

        return dq, dk, dv, dtau, dnull, None, None


def _mk_v66_semantic_retrieve_dense(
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
    """Fast CUDA FP16-TC / FP32 dense semantic retrieval for Megakernel V4 training (exact FP64 preserved in eval/weights/nonfinite!)."""
    amp_enabled = torch.is_autocast_enabled("cuda") if q_norm.is_cuda else False
    amp_dtype = torch.get_autocast_dtype("cuda") if amp_enabled else None
    if (
        (not q_norm.is_cuda)
        or need_weights
        or (not torch.is_grad_enabled())
        or (not _no_global_module_hooks())
        or type(self) is not v66.SemanticEvidenceHeadV66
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
        b, q_len, k_r, d_m = q_norm.shape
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
        out_f = _MkDenseRetrievalFastCudaFn.apply(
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


def _mk_v66_semantic_head_forward(
    self,
    h_full: torch.Tensor,
    meta: v66.MultimodalBatchMeta,
    positions=None,
    mode: str = "dense",
    return_aux: bool = False,
    page_size: int | None = None,
    open_pages: int | None = None,
    *,
    rail_nonfin: torch.Tensor | None = None,
):
    """Fused WMMA SRAM Flash Semantic Head forward (ZERO `[B, Q, M]` mask allocation!)."""
    amp_enabled = torch.is_autocast_enabled("cuda") if h_full.is_cuda else False
    amp_dtype = torch.get_autocast_dtype("cuda") if amp_enabled else None
    fast_train = bool(getattr(self, "_v66_fast_train", False))
    use_flash_v41 = (
        h_full.is_cuda
        and mode == "dense"
        and (not return_aux)
        and self.d_mem in (32, 64)
        and h_full.dtype in (torch.float16, torch.float32)
        and _no_global_module_hooks()
        and type(self) is v66.SemanticEvidenceHeadV66
        and ((not amp_enabled) or amp_dtype == torch.float16)
        and (fast_train or (amp_enabled and torch.is_grad_enabled()))
    )
    if not use_flash_v41:
        return v66.SemanticEvidenceHeadV66.forward(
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
        # Zero-sync fast_train path: NO HMAC seal sync, NO [B, Q, M] mask, NO isfinite scans!
        k_parts, v_parts, d_parts, e_parts, val_parts = [], [], [], [], []
        if meta.fine_mem is not None and meta.fine_mem.feats.size(1) > 0:
            fm = meta.fine_mem
            m_f = fm.feats.size(1)
            kf_raw = self.wk_fine(fm.feats)
            if fm.pos_yx is not None:
                kf_raw = kf_raw + self.fine_pos_proj(fm.pos_yx)
            vf_raw = self.wv_fine(fm.feats)
            with v66._autocast_disabled(h_full.device):
                kf = v66._safe_l2_normalize(kf_raw.float().view(b, m_f, self.k_reads, self.d_mem), eps=1e-6)
                vf = v66._safe_soft_ball(vf_raw.float().view(b, m_f, self.k_reads, self.d_mem))
            k_parts.append(kf)
            v_parts.append(vf)
            d_parts.append(fm.doc_id.to(torch.int64))
            e_parts.append(fm.event_id.to(torch.int64))
            val_parts.append(fm.valid.bool())
        if self.include_rail_memory and n > 0:
            kr_raw = self.wk_rail(h_full)
            vr_raw = self.wv_rail(h_full)
            with v66._autocast_disabled(h_full.device):
                kr = v66._safe_l2_normalize(kr_raw.float().view(b, n, self.k_reads, self.d_mem), eps=1e-6)
                vr = v66._safe_soft_ball(vr_raw.float().view(b, n, self.k_reads, self.d_mem))
            k_parts.append(kr)
            v_parts.append(vr)
            d_parts.append(meta.doc_id.to(torch.int64))
            e_parts.append(meta.event_id.to(torch.int64))
            val_parts.append(torch.ones((b, n), dtype=torch.bool, device=h_full.device))

        q_raw = self.wq(h_sel_q)
        with v66._autocast_disabled(h_full.device):
            q_norm = v66._safe_l2_normalize(q_raw.float().view(b, q_len, self.k_reads, self.d_mem), eps=1e-6)
            if k_parts:
                k_cat = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=1)
                v_cat = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=1)
                m_doc = d_parts[0] if len(d_parts) == 1 else torch.cat(d_parts, dim=1)
                m_ev = e_parts[0] if len(e_parts) == 1 else torch.cat(e_parts, dim=1)
                m_val = val_parts[0] if len(val_parts) == 1 else torch.cat(val_parts, dim=1)
                tau_k = self.log_tau.float().clamp(-4.0, 4.0).exp()
                null_k = self.null_logit.float().clamp(-10.0, 10.0)
                reads_bkqd = sem41.mk_semantic_flash_v41(
                    q_norm.permute(0, 2, 1, 3).contiguous(),
                    k_cat.permute(0, 2, 1, 3).contiguous(),
                    v_cat.permute(0, 2, 1, 3).contiguous(),
                    tau_k, null_k, q_doc, q_ev, m_doc, m_ev, m_val,
                )
                reads = reads_bkqd.permute(0, 2, 1, 3).reshape(b, q_len, -1)
            else:
                reads = h_full.new_zeros((b, q_len, self.k_reads * self.d_mem), dtype=torch.float32)
        fus_in = torch.cat((h_sel_q.to(h_full.dtype), reads.to(h_full.dtype)), dim=-1)
        delta_h = self.fusion_out(F.silu(self.fusion_in(fus_in)))
        out = (h_sel_q.float() + delta_h.float()).to(h_full.dtype)
        if squeezed:
            out = out.squeeze(1)
        return out, None

    # Strict audit-preserving path (`fast_train=False`): keeps HMAC seal + exact nonfinite fallback, STILL zero [B, Q, M] mask!
    if meta.fine_mem is not None:
        v66._verify_fine_mem_seal(meta.fine_mem)
    with v66._autocast_disabled(h_full.device):
        k_mem, v_mem, m_doc, m_ev, m_valid, _n_fine, mem_nonfin = self._build_memory(
            h_full, meta, rail_nonfin=rail_nonfin, return_nonfin=True
        )
        if bool(mem_nonfin.any().item()) or (rail_nonfin is not None and bool(rail_nonfin.any().item())):
            return v66.SemanticEvidenceHeadV66.forward(
                self, h_full, meta, positions=positions, mode=mode, return_aux=return_aux,
                page_size=page_size, open_pages=open_pages, rail_nonfin=rail_nonfin,
            )
        h_sel_cast = h_sel_q.to(self.wq.weight.dtype)
        q_proj_raw = self.wq(h_sel_cast)
        q_proj_f32 = q_proj_raw.float()
        if (
            (not bool(torch.isfinite(h_sel_q).all().item()))
            or (not bool(torch.isfinite(q_proj_f32).all().item()))
            or (not bool(torch.isfinite(k_mem).all().item()))
            or (not bool(torch.isfinite(v_mem).all().item()))
        ):
            return v66.SemanticEvidenceHeadV66.forward(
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
        fus_in = torch.cat((h_sel_q.float(), reads_clean), dim=-1).to(self.fusion_in.weight.dtype)
        delta_h = self.fusion_out(F.silu(self.fusion_in(fus_in))).float()
        out = (h_sel_q.float() + delta_h).to(h_full.dtype)
    if squeezed:
        out = out.squeeze(1)
    return out, None


def _mk_v66_terminal_readout_forward(self, logits, h_full, meta, positions=None):
    if h_full.size(0) == 0 or h_full.size(1) == 0 or meta.route is None:
        return logits
    amp_enabled = torch.is_autocast_enabled("cuda")
    amp_dtype = torch.get_autocast_dtype("cuda") if amp_enabled else None
    can_v4_ptr = (
        h_full.is_cuda
        and h_full.dtype in (torch.float16, torch.float32)
        and ((not amp_enabled) or amp_dtype == torch.float16)
        and _no_global_module_hooks()
        and type(self) is v66.DeepTerminalCopyReadoutV66
        and h_full.size(1) < v66.MAX_SEQ_LEN
        and type(self.scorer) is v66.SuffixCopyPointerV66
        and "forward" not in self.scorer.__dict__
        and "weights" not in self.scorer.__dict__
        and "weights_with_probs" not in self.scorer.__dict__
        and mk3._no_hooks(self.scorer)
    )
    if not can_v4_ptr:
        return v66.DeepTerminalCopyReadoutV66.forward(self, logits, h_full, meta, positions=positions)
    with v66._autocast_disabled(h_full.device):
        hf = h_full.float()
        keep_logit = self.scorer.keep(hf).squeeze(-1)
        read_term = self.scorer.read(hf).squeeze(-1)
        bias_table = self.scorer.bias_table
    if torch.is_grad_enabled() and any(t.requires_grad for t in (h_full, keep_logit, read_term, bias_table)):
        weights = _MkPointerWeightsV4Fn.apply(
            h_full, meta.route, meta.is_lex, meta.doc_id, keep_logit, read_term, bias_table
        )
    else:
        ext4 = _get_v4_ext(h_full.device)
        weights = ext4.mk_pointer_weights_v4_fwd(
            _clean_same(h_full), _clean_i64(meta.route), _clean_u8(meta.is_lex), _clean_i64(meta.doc_id),
            _clean_f32(keep_logit), _clean_f32(read_term), _clean_f32(bias_table),
        )[0]
    # Exact slot validity + zeroed invalid target vocab IDs (closes H4 & M12!)
    b_sz, n_len = h_full.shape[:2]
    raw_slots = meta.route & v66.SLOT_MASK
    mlen = meta.route >> 20
    t_idx = torch.arange(n_len, device=h_full.device, dtype=torch.int64).view(1, n_len, 1)
    lex_b = meta.is_lex.bool()
    in_bounds = (meta.route >= 0) & (raw_slots >= 0) & (raw_slots < t_idx) & (raw_slots < n_len) & (mlen >= 1) & (mlen <= 3)
    s_safe = raw_slots.clamp(0, max(0, n_len - 1))
    s_lex = lex_b.gather(1, s_safe.flatten(1)).view_as(raw_slots)
    s_doc = meta.doc_id.gather(1, s_safe.flatten(1)).view_as(raw_slots)
    valid = in_bounds & lex_b.unsqueeze(-1) & s_lex & (s_doc == meta.doc_id.unsqueeze(-1))
    target_ids = meta.lexical_id.to(torch.int64).gather(1, s_safe.flatten(1)).view_as(raw_slots)
    target_ids = torch.where(valid, target_ids, torch.zeros_like(target_ids))
    weights = torch.where(valid, weights, torch.zeros_like(weights))
    target_ids = v66._select_v66(target_ids, positions)
    weights_sel = v66._select_v66(weights, positions)
    bonus = (self.gamma.float() * weights_sel).to(logits.dtype)
    return logits.scatter_add(-1, target_ids, bonus)


def _mk_v66_prepare_text_and_image_fast(
    self,
    prefix_ids: torch.Tensor | None,
    images: torch.Tensor,
    suffix_ids: torch.Tensor,
) -> tuple[torch.Tensor, v66.MultimodalBatchMeta]:
    """Zero-sync `fast_train=True` multimodal batch preparation (NO HMAC/fingerprint GPU->CPU syncs!)."""
    if self.vision_stem is None:
        raise RuntimeError("enable_vision=False; cannot encode images")
    b = images.size(0)
    device = images.device
    summaries, fine_feats, pos_yx = self.vision_stem(images)
    s_len = summaries.size(1)
    p_len = fine_feats.size(1)

    parts_x, parts_id, parts_lex, parts_mod, parts_ev, parts_sp = [], [], [], [], [], []
    cur_ev = 0
    if prefix_ids is not None and prefix_ids.size(1) > 0:
        n_pre = prefix_ids.size(1)
        parts_x.append(self.emb(prefix_ids))
        parts_id.append(prefix_ids.to(torch.int64))
        parts_lex.append(torch.ones((b, n_pre), dtype=torch.bool, device=device))
        parts_mod.append(torch.full((b, n_pre), v66.MODALITY_TEXT, dtype=torch.int64, device=device))
        ev_pre = torch.arange(n_pre, dtype=torch.int64, device=device).unsqueeze(0).expand(b, n_pre)
        parts_ev.append(ev_pre)
        parts_sp.append(ev_pre)
        cur_ev = n_pre

    img_ev = cur_ev
    parts_x.append(summaries)
    parts_id.append(torch.zeros((b, s_len), dtype=torch.int64, device=device))
    parts_lex.append(torch.zeros((b, s_len), dtype=torch.bool, device=device))
    parts_mod.append(torch.full((b, s_len), v66.MODALITY_IMAGE, dtype=torch.int64, device=device))
    parts_ev.append(torch.full((b, s_len), img_ev, dtype=torch.int64, device=device))
    parts_sp.append(torch.full((b, s_len), img_ev, dtype=torch.int64, device=device))
    cur_ev += 1

    if suffix_ids.size(1) > 0:
        n_suf = suffix_ids.size(1)
        parts_x.append(self.emb(suffix_ids))
        parts_id.append(suffix_ids.to(torch.int64))
        parts_lex.append(torch.ones((b, n_suf), dtype=torch.bool, device=device))
        parts_mod.append(torch.full((b, n_suf), v66.MODALITY_TEXT, dtype=torch.int64, device=device))
        ev_suf = (
            torch.arange(cur_ev, cur_ev + n_suf, dtype=torch.int64, device=device)
            .unsqueeze(0)
            .expand(b, n_suf)
        )
        parts_ev.append(ev_suf)
        parts_sp.append(ev_suf)

    x0 = torch.cat(parts_x, dim=1)
    lex_id = torch.cat(parts_id, dim=1)
    is_lex = torch.cat(parts_lex, dim=1)
    modality = torch.cat(parts_mod, dim=1)
    doc_id = torch.zeros_like(lex_id)
    event_id = torch.cat(parts_ev, dim=1)
    span_id = torch.cat(parts_sp, dim=1)
    route = (
        v66.typed_suffix_backoff_plan(lex_id, is_lex, doc_id, max_order=self.suffix_orders, validate_ids=False)
        if self.pointer
        else None
    )
    fine_mem = v66.FineEvidenceMemory(
        feats=fine_feats,
        doc_id=torch.zeros((b, p_len), dtype=torch.int64, device=device),
        event_id=torch.full((b, p_len), img_ev, dtype=torch.int64, device=device),
        modality=torch.full((b, p_len), v66.MODALITY_IMAGE, dtype=torch.int64, device=device),
        valid=torch.ones((b, p_len), dtype=torch.bool, device=device),
        pos_yx=pos_yx,
    )
    meta = v66.MultimodalBatchMeta(
        lexical_id=lex_id, is_lex=is_lex, modality=modality,
        doc_id=doc_id, event_id=event_id, span_id=span_id,
        route=route, fine_mem=fine_mem,
    )
    return x0, meta


def _mk_v66_states_fast(self, ids: torch.Tensor, doc_id: torch.Tensor | None = None, stop: int | None = None):
    """Zero-sync `fast_train=True` pure-text state initialization."""
    b, n = ids.shape
    device = ids.device
    lex_id = ids.to(torch.int64)
    is_lex = torch.ones((b, n), dtype=torch.bool, device=device)
    modality = torch.zeros((b, n), dtype=torch.int64, device=device)
    doc_i = torch.zeros((b, n), dtype=torch.int64, device=device) if doc_id is None else doc_id.to(torch.int64)
    ev = torch.arange(n, dtype=torch.int64, device=device).unsqueeze(0).expand(b, n)
    route = (
        v66.typed_suffix_backoff_plan(lex_id, is_lex, doc_i, max_order=self.suffix_orders, validate_ids=False)
        if self.pointer
        else None
    )
    meta = v66.MultimodalBatchMeta(
        lexical_id=lex_id, is_lex=is_lex, modality=modality,
        doc_id=doc_i, event_id=ev, span_id=ev, route=route, fine_mem=None,
    )
    return self.states_from_prepared(self.emb(ids), meta, stop=stop)


def _mk_v66_states_from_prepared_fast(self, x0: torch.Tensor, meta: v66.MultimodalBatchMeta, stop: int | None = None):
    """Zero-sync `fast_train=True` Q30 rail initialization (NO CPU SHA-256 fingerprint or binding syncs!)."""
    q = torch.round(x0.detach().float() * v62.LATTICE_SCALE).to(torch.int64)
    rail = v62._STE.apply(q, x0, None)
    return self.advance(v66.ChordV66State(rail, rail.clone(), q, q.clone(), x0, meta), stop=stop)


def _mk_v66_chord_read_fast(
    self,
    state: v66.ChordV66State,
    positions=None,
    semantic_mode: str | None = None,
    return_aux: bool = False,
    page_size: int | None = None,
    open_pages: int | None = None,
    *,
    allow_unbound_rails: bool = False,
):
    """Zero-sync `fast_train=True` terminal readout (NO 49× torch.equal or isfinite syncs!)."""
    smode = self.semantic_mode if semantic_mode is None else str(semantic_mode)
    if return_aux or smode == "paged":
        return v66.ChordV66.read(
            self, state, positions=positions, semantic_mode=semantic_mode,
            return_aux=return_aux, page_size=page_size, open_pages=open_pages,
            allow_unbound_rails=True,
        )
    h_full = self.norm_f((state.u + state.v) * 0.5)
    if self.semantic_head is not None:
        h_fused, _ = self.semantic_head(
            h_full, state.meta, positions=positions, mode="dense", return_aux=False,
        )
    else:
        h_fused = v66._select_v66(h_full, positions)
    logits = self.head(h_fused)
    if self.terminal_readout is not None and state.meta.route is not None:
        logits = self.terminal_readout(logits, h_full, state.meta, positions=positions)
    return logits


def _mk_v66_chord_advance(self, state, start: int = 0, stop: int | None = None, *, allow_unbound_rails: bool = False):
    u, v, uq, vq, x0, meta = state
    eff_start = int(start)
    eff_stop = len(self.blocks) if stop is None else int(stop)
    if not (0 <= eff_start <= eff_stop <= len(self.blocks)):
        raise ValueError(
            f"Invalid block range [start={eff_start}, stop={eff_stop}] for depth={len(self.blocks)}"
        )
    blocks = list(self.blocks if eff_start == 0 and stop is None else self.blocks[eff_start:eff_stop])
    fast_train = bool(getattr(self, "_v66_fast_train", False))
    if not fast_train:
        # Enforce ALL rail & x0 shape/device/dtype contracts (including uq/vq == int64 — closes R6-P7 & M2-R3!)
        self._validate_state_rails(u, v, uq, vq, x0, require_x0=bool(self.value_residual and blocks))
        exec_snap, cur_layer_pos, anchor_fp = v66._resolve_rail_exec_snapshot(
            (u, v, uq, vq),
            ("u", "v", "uq", "vq"),
            getattr(state, "_exec_snapshot", None),
            meta,
            model_id=id(self),
            expected_layer_pos=(eff_start if blocks else None),
            x0=x0,
            allow_unbound=allow_unbound_rails,
        )
        # Always re-validate meta at advance() boundary (closes C1, H4, M2, R5-P1/P2, R6-P2, R7-P2!)
        meta = self._ensure_valid_meta(
            meta,
            expected_bn=(u.size(0), u.size(1)),
            expected_device=u.device,
            require_route=bool(self.pointer),
            exec_snapshot=exec_snap,
        )
        if self.pointer and meta.route is None:
            raise ValueError("Pointer-enabled advance() requires non-None meta.route")
        out_snap = exec_snap if exec_snap is not None else v66._capture_meta_snapshot(meta)
        out_anchor_fp = anchor_fp if anchor_fp is not None else v66._tensor_fingerprint(x0)
        if not blocks:
            # Never rebind existing tensors on empty advance (closes R7-P2!)
            return v66.ChordV66State(u, v, uq, vq, x0, meta, _exec_snapshot=out_snap)
    else:
        exec_snap = out_snap = out_anchor_fp = None
        if not blocks:
            return v66.ChordV66State(u, v, uq, vq, x0, meta)

    dev = uq.device
    amp_enabled = torch.is_autocast_enabled("cuda") if dev.type == "cuda" else False
    amp_dtype = torch.get_autocast_dtype("cuda") if amp_enabled else None
    # Stack-level eligibility guard for unsupported BF16 autocast or non-FP16/FP32 dtypes (closes H4-R2 & M2-R3!)
    dtype_ok = (
        dev.type == "cuda"
        and uq.dtype == torch.int64
        and vq.dtype == torch.int64
        and u.dtype in (torch.float16, torch.float32)
        and v.dtype in (torch.float16, torch.float32)
        and x0.dtype in (torch.float16, torch.float32)
        and ((not amp_enabled) or amp_dtype == torch.float16)
        and all(p.dtype in (torch.float16, torch.float32) for b in blocks for p in b.parameters())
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
        return v66.ChordV66.advance(
            self,
            v66.ChordV66State(u, v, uq, vq, x0, meta, _exec_snapshot=exec_snap),
            start=eff_start,
            stop=stop,
            allow_unbound_rails=allow_unbound_rails,
        )

    v0 = self._compute_v0(x0) if self.value_residual else None
    if v0 is not None and v0.dtype not in (torch.float16, torch.float32):
        return v66.ChordV66.advance(
            self,
            v66.ChordV66State(u, v, uq, vq, x0, meta, _exec_snapshot=exec_snap),
            start=eff_start,
            stop=stop,
            allow_unbound_rails=allow_unbound_rails,
        )

    out_layer_pos = eff_start + len(blocks)
    if self.use_lattice_reversible and torch.is_grad_enabled():
        # Deduplicate shared parameters & differentiable buffers while preserving order (closes H6 & R8-P5!)
        params = list(
            dict.fromkeys(
                t for b in blocks for t in (*b.parameters(), *b.buffers()) if t.requires_grad
            )
        )
        stats_out = {}
        self.last_reversible_stats = stats_out
        u_in, v_in, uq_in, vq_in = u, v, uq, vq
        u, v, uq, vq = _MegakernelLatticeReversibleV66.apply(
            u, v, uq, vq, meta, v0, blocks, eff_start, float(self.alpha), bool(self.packed_rails),
            stats_out, self._reversible_fallback_accum, fast_train, *params,
        )
        if not fast_train:
            if u is u_in:
                u = u.clone()
            if v is v_in:
                v = v.clone()
            if uq is uq_in:
                uq = uq.clone()
            if vq is vq_in:
                vq = vq.clone()
            for t_b, role in ((u, "u"), (v, "v"), (uq, "uq"), (vq, "vq")):
                v66._bind_rail_exec_snapshot(
                    t_b, out_snap, role=role, layer_pos=out_layer_pos, model_id=id(self), anchor_fp=out_anchor_fp
                )
            return v66.ChordV66State(u, v, uq, vq, x0, meta, _exec_snapshot=out_snap)
        return v66.ChordV66State(u, v, uq, vq, x0, meta)

    ext3 = mk3._get_mk_ext(dev)
    ext4 = _get_v4_ext(dev)
    uq_c = uq.clone().contiguous(); vq_c = vq.clone().contiguous()
    flags = torch.zeros(3, device=dev, dtype=torch.int32)
    dummy_r = torch.empty((0,), device=dev, dtype=torch.uint8)
    for offset, block in enumerate(blocks):
        idx = eff_start + offset
        src_q, dst_q = (vq_c, uq_c) if (idx % 2 == 0) else (uq_c, vq_c)
        src_f = ext3.mk_q30_unpack(src_q, dummy_r, False)
        df = block.f(src_f, meta, self.alpha, v0=v0)
        qf, t_f = ext4.mk_q30_df_shear_v4(src_q, dummy_r, _clean_same(df), flags, False)
        dg = block.g(t_f, self.alpha)
        out_q = ext4.mk_q30_dg_update_v4(qf, _clean_same(dg), dst_q, flags, 1, False)
        if idx % 2 == 0:
            uq_c = out_q
        else:
            vq_c = out_q
    f0, _, f2 = flags.tolist()
    if f0 != 0:
        raise FloatingPointError("Nonfinite or out-of-range activation before Q30 quantization")
    if f2 != 0:
        raise OverflowError("Signed int64 Q30 rail addition overflow (would wrap around 2^64)")
    u_end = ext3.mk_q30_unpack(uq_c, dummy_r, False)
    v_end = ext3.mk_q30_unpack(vq_c, dummy_r, False)
    if not fast_train:
        for t_b, role in ((u_end, "u"), (v_end, "v"), (uq_c, "uq"), (vq_c, "vq")):
            v66._bind_rail_exec_snapshot(
                t_b, out_snap, role=role, layer_pos=out_layer_pos, model_id=id(self), anchor_fp=out_anchor_fp
            )
        return v66.ChordV66State(u_end, v_end, uq_c, vq_c, x0, meta, _exec_snapshot=out_snap)
    return v66.ChordV66State(u_end, v_end, uq_c, vq_c, x0, meta)


def _mk_v66_polar_backend_fn(
    param: torch.Tensor, grad: torch.Tensor, mom: torch.Tensor, brms: torch.Tensor,
    lr: float, wd: float, pbeta: float, rbeta: float, step_scale: float, ns_steps: int, nesterov: bool,
    rms_floor: float = 0.0,
) -> None:
    """Clean backend hook plugged into `ChordClosPolarOptim._polar_backend_fn` (closes M8!)."""
    ext4 = _get_v4_ext(param.device)
    ext4.mk_clos3_polar_step_v4(
        param, _clean_same(grad), mom, brms,
        float(lr), float(wd), float(pbeta), float(rbeta), float(step_scale), int(ns_steps), bool(nesterov),
        float(rms_floor),
    )


def _is_unoverridden_or_ours(mod: nn.Module, attr: str) -> bool:
    """Return True iff `mod` has no external instance override on `attr` (only unpatched or our own V4 patch)."""
    if attr not in mod.__dict__:
        return True
    installed = mod.__dict__.get("_v66_installed_patches")
    if installed is not None and attr in installed and mod.__dict__.get(attr) == installed[attr]:
        return True
    return False


def _mk_v66_ffn_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Override-safe V4 FFN wrapper preventing V3 fusion from bypassing custom `gate_up`/`down` overrides or global hooks (closes M3-R3 & H1-R8!)."""
    gu, dn = self.gate_up, self.down
    if (
        _no_global_module_hooks()
        and type(self) is v62.StructuredSwiGLUV62
        and type(gu) is v62.ClosMonarchLinear
        and type(dn) is v62.ClosMonarchLinear
        and _is_unoverridden_or_ours(gu, "forward")
        and _is_unoverridden_or_ours(dn, "forward")
    ):
        return mk3.mk_ffn_swiglu(self, x)
    gate, up = gu(x).chunk(2, dim=-1)
    return dn(F.silu(gate) * up)


def _mk_v66_block_g(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
    """Override-safe V4 BlockV66.g wrapper preventing V3 fusion from bypassing child overrides or global hooks (closes M3-R3 & H1-R8!)."""
    if (
        _no_global_module_hooks()
        and type(self) is v66.BlockV66
        and type(self.norm2) is md.RMSNorm
        and type(self.ffn) is v62.StructuredSwiGLUV62
        and type(self.ffn.gate_up) is v62.ClosMonarchLinear
        and type(self.ffn.down) is v62.ClosMonarchLinear
        and _is_unoverridden_or_ours(self.norm2, "forward")
        and _is_unoverridden_or_ours(self.ffn, "forward")
        and _is_unoverridden_or_ours(self.ffn.gate_up, "forward")
        and _is_unoverridden_or_ours(self.ffn.down, "forward")
    ):
        return mk3._mk_block_g(self, x, alpha)
    return v66.BlockV66.g(self, x, alpha)


def _can_patch_attr(mod: nn.Module, exact_cls: type, attr: str) -> bool:
    """Return True iff `mod` is an exact `exact_cls` instance with no external override on `attr` (closes M8 & M3-R3!)."""
    if type(mod) is not exact_cls:
        return False
    return _is_unoverridden_or_ours(mod, attr)


def _install_v66_patch(mod: nn.Module, attr: str, bound_fn) -> None:
    tc65._patch_owned_attr(mod, attr, bound_fn)
    installed = mod.__dict__.get("_v66_installed_patches")
    if installed is None:
        installed = {}
        mod.__dict__["_v66_installed_patches"] = installed
    installed[attr] = bound_fn


def enable_chord_v66_megakernel(
    model: nn.Module,
    optimizer: opt66.ChordClosPolarOptim | None = None,
    *,
    fast_train: bool = False,
) -> dict:
    """Attach the complete Chord v6.6 Megakernel V4.1 Engine per-instance to a `ChordV66` model.

    Default `fast_train=False` keeps 100% of Astra R1-R17 runtime audit/seal guards active while
    enabling the zero-mask WMMA Flash Semantic CUDA kernel (`mk_semantic_flash_v41`) in AMP training.
    Opt-in `fast_train=True` additionally eliminates ~120 redundant per-step GPU->CPU audit/HMAC
    synchronizations for maximum training throughput while preserving packed Q30 reversibility & overflow checks.
    """
    counts = {
        "rmsnorm": 0, "clos3_expand": 0, "ffn_swiglu": 0,
        "block_g": 0, "mixer_v4": 0, "terminal_readout_v4": 0,
        "semantic_dense_v4": 0, "semantic_flash_v41": 0, "chord_stack_v4": 0,
        "fast_train_hooks": 0, "polar_optim_v4": 0,
    }
    for mod in model.modules():
        if _can_patch_attr(mod, md.RMSNorm, "forward"):
            _install_v66_patch(mod, "forward", types.MethodType(mk3._mk_rmsnorm_forward, mod))
            counts["rmsnorm"] += 1
        elif _can_patch_attr(mod, v62.StructuredSwiGLUV62, "forward"):
            _install_v66_patch(mod, "forward", types.MethodType(_mk_v66_ffn_forward, mod))
            counts["ffn_swiglu"] += 1
        elif _can_patch_attr(mod, v62.ClosMonarchLinear, "forward"):
            if mod.b3 is not None and mod.in_features <= mod.out_features and mod.a <= 16 and mod.b <= 16:
                _install_v66_patch(mod, "forward", types.MethodType(mk3._mk_clos3_forward, mod))
                counts["clos3_expand"] += 1
        elif _can_patch_attr(mod, v66.BlockV66, "g"):
            _install_v66_patch(mod, "g", types.MethodType(_mk_v66_block_g, mod))
            counts["block_g"] += 1
        elif _can_patch_attr(mod, v66.MixerV66, "forward"):
            _install_v66_patch(mod, "forward", types.MethodType(_mk_v66_mixer_forward, mod))
            counts["mixer_v4"] += 1
        elif _can_patch_attr(mod, v66.DeepTerminalCopyReadoutV66, "forward"):
            _install_v66_patch(mod, "forward", types.MethodType(_mk_v66_terminal_readout_forward, mod))
            counts["terminal_readout_v4"] += 1
        elif type(mod) is v66.SemanticEvidenceHeadV66:
            mod.__dict__["_v66_fast_train"] = bool(fast_train)
            if _can_patch_attr(mod, v66.SemanticEvidenceHeadV66, "retrieve_dense"):
                _install_v66_patch(mod, "retrieve_dense", types.MethodType(_mk_v66_semantic_retrieve_dense, mod))
                counts["semantic_dense_v4"] += 1
            if _can_patch_attr(mod, v66.SemanticEvidenceHeadV66, "forward"):
                _install_v66_patch(mod, "forward", types.MethodType(_mk_v66_semantic_head_forward, mod))
                counts["semantic_flash_v41"] += 1
        elif type(mod) is v66.ChordV66:
            mod.__dict__["_v66_fast_train"] = bool(fast_train)
            if _can_patch_attr(mod, v66.ChordV66, "advance"):
                _install_v66_patch(mod, "advance", types.MethodType(_mk_v66_chord_advance, mod))
                counts["chord_stack_v4"] += 1
            if fast_train:
                for attr_name, fn in (
                    ("prepare_text_and_image", _mk_v66_prepare_text_and_image_fast),
                    ("states", _mk_v66_states_fast),
                    ("states_from_prepared", _mk_v66_states_from_prepared_fast),
                    ("read", _mk_v66_chord_read_fast),
                ):
                    if _can_patch_attr(mod, v66.ChordV66, attr_name):
                        _install_v66_patch(mod, attr_name, types.MethodType(fn, mod))
                        counts["fast_train_hooks"] += 1
    if optimizer is not None and isinstance(optimizer, opt66.ChordClosPolarOptim):
        # Preserve any previously installed backend hook before attaching V4 (closes M7 & M8!)
        if "_v66_prev_polar_backend" not in optimizer.__dict__:
            optimizer.__dict__["_v66_prev_polar_backend"] = optimizer._polar_backend_fn
        optimizer._polar_backend_fn = _mk_v66_polar_backend_fn
        if "_v66_prev_fast_train" not in optimizer.__dict__:
            optimizer.__dict__["_v66_prev_fast_train"] = bool(getattr(optimizer, "_fast_train", False))
        optimizer._fast_train = bool(fast_train)
        counts["polar_optim_v4"] = 1
    _bump_v66_replay_gen(model)
    return counts


def disable_chord_v66_megakernel(model: nn.Module, optimizer: opt66.ChordClosPolarOptim | None = None) -> int:
    """Restore ONLY still-owned V4/V4.1 patches while preserving any late user overrides (closes M7/M8/M3-R3/L4!)."""
    restored = 0
    for mod in model.modules():
        owned = mod.__dict__.pop("_triton_v65_owned", None)
        installed = mod.__dict__.pop("_v66_installed_patches", None)
        mod.__dict__.pop("_v66_fast_train", None)
        if owned:
            for attr, prev in owned.items():
                if installed is not None and attr in installed and mod.__dict__.get(attr) != installed[attr]:
                    # User installed a late custom override AFTER enable -> preserve it intact!
                    continue
                if prev is tc65._MISSING_ATTR:
                    mod.__dict__.pop(attr, None)
                else:
                    mod.__dict__[attr] = prev
                restored += 1
        if "_mk_rope_cache" in mod.__dict__:
            del mod.__dict__["_mk_rope_cache"]
        if "_mk_f16_cache" in mod.__dict__:
            del mod.__dict__["_mk_f16_cache"]
    if optimizer is not None and isinstance(optimizer, opt66.ChordClosPolarOptim):
        if "_v66_prev_polar_backend" in optimizer.__dict__:
            prev_fn = optimizer.__dict__.pop("_v66_prev_polar_backend")
            if optimizer._polar_backend_fn is _mk_v66_polar_backend_fn:
                optimizer._polar_backend_fn = prev_fn
                restored += 1
        elif optimizer._polar_backend_fn is _mk_v66_polar_backend_fn:
            optimizer._polar_backend_fn = None
            restored += 1
        if "_v66_prev_fast_train" in optimizer.__dict__:
            optimizer._fast_train = bool(optimizer.__dict__.pop("_v66_prev_fast_train"))
        else:
            optimizer._fast_train = False
    _bump_v66_replay_gen(model)
    return restored


# =============================================================================
# Comprehensive GPU Self-Test & Long-Sequence Benchmark (N=512..4096)
# =============================================================================

def _assert_named_grad_parity(m_ref: nn.Module, m_got: nn.Module, *, atol: float, rtol: float, label: str) -> float:
    """Strict named-parameter gradient parity verifier (closes M14!)."""
    ref = dict(m_ref.named_parameters())
    got = dict(m_got.named_parameters())
    assert ref.keys() == got.keys(), f"{label}: parameter key mismatch"
    checked = 0
    max_abs = 0.0
    for name, p in ref.items():
        a, b = p.grad, got[name].grad
        assert (a is None) == (b is None), f"{label}: grad presence mismatch on {name} ({a is None} vs {b is None})"
        if a is None:
            continue
        assert torch.isfinite(a).all(), f"{label}: nonfinite ref grad on {name}"
        assert torch.isfinite(b).all(), f"{label}: nonfinite v4 grad on {name}"
        checked += 1
        diff = float((a.float() - b.float()).abs().max().item())
        max_abs = max(max_abs, diff)
        torch.testing.assert_close(b.float(), a.float(), atol=atol, rtol=rtol, msg=f"{label}: grad mismatch on {name}")
    assert checked > 0, f"{label}: zero parameters had gradients!"
    return max_abs


def _randomize_nondegenerate_v66_params(model: nn.Module, seed: int = 77) -> None:
    """Randomize ALL zero-init gates, semantic fusion & conv biases so every grad path is active (closes M15 & R2 §4!)."""
    gen = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, v63.CalibratedDeltaGate):
                mod.up.weight.normal_(0.0, 0.2, generator=gen)
                mod.up.bias.normal_(0.0, 0.2, generator=gen)
            elif isinstance(mod, (v66.AffineDeltaGatesV66, v63.FactoredDeltaGates)):
                mod.up.weight.normal_(0.0, 0.15, generator=gen)
            elif isinstance(mod, v66.SemanticEvidenceHeadV66):
                mod.fusion_out.weight.normal_(0.0, 0.1, generator=gen)
            elif isinstance(mod, v66.DocMaskedConjunctiveShortConv):
                for c in (mod.conv_a, mod.conv_b, mod.conv_c):
                    c.bias.normal_(0.0, 0.1, generator=gen)
                mod.mix2.normal_(0.25, 0.1, generator=gen)
                mod.mix3.normal_(0.125, 0.05, generator=gen)
            elif isinstance(mod, v66.DocMaskedSignedShortConv):
                mod.conv.bias.normal_(0.0, 0.1, generator=gen)
            elif isinstance(mod, v66.SuffixCopyPointerV66):
                mod.keep.weight.normal_(0.0, 0.05, generator=gen)
                mod.read.weight.normal_(0.0, 0.05, generator=gen)


def _segmented_logprefix_ref_f64(kl: torch.Tensor, lex: torch.Tensor, doc: torch.Tensor, dlp: torch.Tensor):
    """Fast O(N log N) vectorized FP64 Hillis-Steele reference for fwd + analytical reverse scan (closes M15!)."""
    b, n = kl.shape
    kp = kl.float().sigmoid()
    lex_b = lex.bool()
    log_step = torch.where(lex_b, kp.clamp_min(1e-6).log().double(), torch.zeros((b, n), device=kl.device, dtype=torch.float64))
    r = torch.ones((b, n), dtype=torch.bool, device=kl.device)
    if n > 1:
        r[:, 1:] = doc[:, 1:] != doc[:, :-1]
    seg = log_step.clone()
    stride = 1
    while stride < n:
        r_prev = r[:, :-stride]
        s_prev = seg[:, :-stride]
        r_cur = r[:, stride:]
        s_cur = seg[:, stride:]
        seg = torch.cat([seg[:, :stride], torch.where(r_cur, s_cur, s_prev + s_cur)], dim=1)
        r = torch.cat([r[:, :stride], r_prev | r_cur], dim=1)
        stride <<= 1

    # Reverse segmented suffix sum of dlp in FP64
    e = torch.ones((b, n), dtype=torch.bool, device=kl.device)
    if n > 1:
        e[:, :-1] = doc[:, :-1] != doc[:, 1:]
    rev = dlp.double().clone()
    stride = 1
    while stride < n:
        e_left = e[:, :-stride]
        s_left = rev[:, :-stride]
        e_right = e[:, stride:]
        s_right = rev[:, stride:]
        rev = torch.cat([torch.where(e_left, s_left, s_left + s_right), rev[:, -stride:]], dim=1)
        e = torch.cat([e_left | e_right, e[:, -stride:]], dim=1)
        stride <<= 1
    dkl = torch.where(lex_b & (kp >= 1e-6), (rev * (1.0 - kp).double()).float(), torch.zeros_like(kl))
    return kp, seg, dkl


def _self_test() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Megakernel V4 --self-test")
    device = torch.device("cuda")
    torch.manual_seed(2026)
    ext4 = _get_v4_ext(device)
    report: dict = {"device": torch.cuda.get_device_name(device)}

    # 1. FP64 Segmented log-prefix scan (fwd + bwd) across 1-CTA & Multi-CTA N in {1..8193}
    max_lp_fwd = 0.0
    max_lp_bwd = 0.0
    for n in (1, 31, 32, 33, 512, 1023, 1024, 1025, 2048, 4096, 8193):
        kl = torch.randn((2, n), device=device, dtype=torch.float32) * 3.0
        lex = (torch.rand((2, n), device=device) > 0.35)
        doc = (torch.rand((2, n), device=device) < 0.02).to(torch.int64).cumsum(dim=1)
        # Force adversarial boundary resets around 24, 32, 1024 when in range
        for pos in (1, 24, 32, 1023, 1024, 1025):
            if pos < n:
                doc[1, pos:] += 1
        dlp = torch.randn((2, n), device=device, dtype=torch.float32)
        _, lp_ref, dkl_ref = _segmented_logprefix_ref_f64(kl, lex, doc, dlp)
        kp_v4, lp_v4 = ext4.mk_pointer_logprefix_v4_fwd(kl.contiguous(), _clean_u8(lex), _clean_i64(doc))
        assert lp_v4.dtype == torch.float64, lp_v4.dtype
        dkl_v4 = ext4.mk_pointer_logprefix_v4_bwd(kp_v4, dlp.contiguous(), _clean_u8(lex), _clean_i64(doc))
        max_lp_fwd = max(max_lp_fwd, float((lp_v4 - lp_ref).abs().max().item()))
        max_lp_bwd = max(max_lp_bwd, float((dkl_v4 - dkl_ref).abs().max().item()))
    assert max_lp_fwd < 1e-6 and max_lp_bwd < 1e-5, (max_lp_fwd, max_lp_bwd)
    report["logprefix_v4_f64_N1_to_8193_max_fwd_err"] = max_lp_fwd
    report["logprefix_v4_f64_N1_to_8193_max_bwd_err"] = max_lp_bwd

    # 2. Exact 0-ULP cross-doc isolation AND long-doc FP64 non-cancellation (closes H3 & M2!)
    doc_cd = torch.zeros((1, 2048), dtype=torch.int64, device=device)
    doc_cd[0, 1025:] = 1
    lex_cd = torch.ones((1, 2048), dtype=torch.bool, device=device)
    kl_hi = torch.zeros((1, 2048), dtype=torch.float32, device=device)
    kl_lo = kl_hi.clone()
    kl_lo[0, :1025] = -20.0
    _, lp_hi = ext4.mk_pointer_logprefix_v4_fwd(kl_hi, _clean_u8(lex_cd), _clean_i64(doc_cd))
    _, lp_lo = ext4.mk_pointer_logprefix_v4_fwd(kl_lo, _clean_u8(lex_cd), _clean_i64(doc_cd))
    cd_diff = float((lp_hi[0, 1025:] - lp_lo[0, 1025:]).abs().max().item())
    assert cd_diff == 0.0, f"Cross-doc leak in V4 multi-CTA scan: {cd_diff}"
    # Media-span exact bitwise stability (Astra M2 witness: 30 lexical + 16 media)
    kl_m2 = torch.zeros((1, 46), dtype=torch.float32, device=device)
    lex_m2 = torch.cat([torch.ones((1, 30), dtype=torch.bool, device=device), torch.zeros((1, 16), dtype=torch.bool, device=device)], dim=1)
    doc_m2 = torch.zeros((1, 46), dtype=torch.int64, device=device)
    _, lp_m2 = ext4.mk_pointer_logprefix_v4_fwd(kl_m2, _clean_u8(lex_m2), _clean_i64(doc_m2))
    assert float((lp_m2[0, 29:] - lp_m2[0, 29]).abs().max().item()) == 0.0, "Media span prefix ULP drift!"
    # Clamp endpoint exact NON-ZERO gradient tests at BOTH diff == 0.0 AND diff == -30.0 (closes H2 & R2 §4!)
    x_ep = torch.randn((1, 5, 32), device=device, dtype=torch.float32)
    route_ep = torch.full((1, 5, 2), -1, dtype=torch.int64, device=device)
    route_ep[0, 3, 0] = (1 << 20) | 1  # diff == 0.0 at (t=3, slot=1)
    route_ep[0, 4, 0] = (1 << 20) | 2  # diff == -30.0 at (t=4, slot=2)
    lex_ep = torch.tensor([[True, True, True, True, True]], device=device)
    doc_ep = torch.zeros((1, 5), dtype=torch.int64, device=device)
    keep_ep = torch.full((1, 5), 0.5, device=device, dtype=torch.float32)
    lp_ep = torch.tensor([[0.0, -5.0, -5.0, -5.0, -35.0]], device=device, dtype=torch.float64)
    ppi_ep = torch.zeros((1, 5, 2), device=device, dtype=torch.float32)
    ppi_ep[0, 3, 0] = 0.5; ppi_ep[0, 4, 0] = 0.5
    per_ep = torch.zeros((1, 5, 2), device=device, dtype=torch.float32)
    per_ep[0, 3, 0] = 1.0; per_ep[0, 4, 0] = math.exp(-30.0)
    dw_ep = torch.zeros((1, 5, 2), device=device, dtype=torch.float32)
    dw_ep[0, 3, 0] = 2.0; dw_ep[0, 4, 0] = 1e14
    _, dkl_ep, _, _ = ext4.mk_pointer_weights_v4_bwd(
        x_ep, route_ep, _clean_u8(lex_ep), doc_ep, keep_ep, lp_ep, ppi_ep, per_ep, dw_ep
    )
    # Exact analytical gradients: dd0_3 = 2.0*0.5*1.0 = 1.0 (spans (1,3] -> t=2,3); dd0_4 = 1e14*0.5*exp(-30) (spans (2,4] -> t=3,4)
    dd_zero = 1.0
    dd_neg30 = 1e14 * 0.5 * math.exp(-30.0)
    exp_dkl_ep = torch.tensor(
        [[0.0, 0.0, dd_zero * 0.5, (dd_zero + dd_neg30) * 0.5, dd_neg30 * 0.5]],
        device=device, dtype=torch.float32,
    )
    assert exp_dkl_ep[0, 2] > 0.1 and exp_dkl_ep[0, 4] > 0.1
    torch.testing.assert_close(dkl_ep, exp_dkl_ep, atol=1e-4, rtol=1e-4)

    # Direct eager vs V4 exact clamp-endpoint comparison at diff == -30.0 (Astra H2-R3 witness!)
    kp_h2 = torch.tensor([[0.5, 0.5, math.exp(-10.0), math.exp(-10.0), math.exp(-10.0)]], device=device, dtype=torch.float32)
    kl_h2_e = torch.logit(kp_h2).detach().clone().requires_grad_(True)
    kl_h2_v = kl_h2_e.detach().clone().requires_grad_(True)
    slots_h2 = torch.full((1, 5, 2), -1, dtype=torch.int64, device=device)
    slots_h2[0, 4, 0] = 1
    route_h2 = torch.full((1, 5, 2), -1, dtype=torch.int64, device=device)
    route_h2[0, 4, 0] = (1 << 20) | 1
    lex_h2 = torch.ones((1, 5), dtype=torch.bool, device=device)
    doc_h2 = torch.zeros((1, 5), dtype=torch.int64, device=device)
    er_e = v66.frozen_segmented_erase_weights(kl_h2_e.sigmoid(), slots_h2, lex_h2, doc_h2)
    (er_e[0, 4, 0] * 1e14).backward()
    x_h2 = torch.zeros((1, 5, 32), device=device, dtype=torch.float32)
    rt_h2 = torch.zeros((1, 5), device=device, dtype=torch.float32)
    bt_h2 = torch.zeros((3, 2), device=device, dtype=torch.float32)
    pw_h2 = _MkPointerWeightsV4Fn.apply(x_h2, route_h2, lex_h2, doc_h2, kl_h2_v, rt_h2, bt_h2)
    # pi0 at rt=0, bt=0, rho=0 is 0.5 -> divide loss by 0.5 to compare pure erase grad directly
    (pw_h2[0, 4, 0] * 2.0e14).backward()
    assert float(kl_h2_e.grad[0, 2].item()) > 1.0, f"H2-R3 eager endpoint grad was zero: {kl_h2_e.grad}"
    torch.testing.assert_close(kl_h2_v.grad, kl_h2_e.grad, atol=1e-3, rtol=1e-3)

    # H1-R2 FP64 pointer backward accumulation test: sequence [1, 2, 1, 3, 1], slots [3, 1] with 33554432 + 1!
    x_h1 = torch.zeros((1, 5, 32), device=device, dtype=torch.float32)
    route_h1 = torch.full((1, 5, 2), -1, dtype=torch.int64, device=device)
    route_h1[0, 4, 0] = (1 << 20) | 3  # slot 3
    route_h1[0, 4, 1] = (1 << 20) | 1  # slot 1
    lex_h1 = torch.ones((1, 5), dtype=torch.bool, device=device)
    doc_h1 = torch.zeros((1, 5), dtype=torch.int64, device=device)
    keep_h1 = torch.full((1, 5), 0.5, device=device, dtype=torch.float32)
    lp_h1 = torch.arange(5, device=device, dtype=torch.float64).unsqueeze(0) * math.log(0.5)
    ppi_h1 = torch.zeros((1, 5, 2), device=device, dtype=torch.float32)
    ppi_h1[0, 4, 0] = 0.5; ppi_h1[0, 4, 1] = 0.5
    per_h1 = torch.zeros((1, 5, 2), device=device, dtype=torch.float32)
    per_h1[0, 4, 0] = 0.5; per_h1[0, 4, 1] = 0.125
    dw_h1 = torch.zeros((1, 5, 2), device=device, dtype=torch.float32)
    dw_h1[0, 4, 0] = 33554432.0 / (0.5 * 0.5)   # dd0 = 33554432.0 on (3, 4] -> t=4
    dw_h1[0, 4, 1] = 1.0 / (0.5 * 0.125)        # dd1 = 1.0 on (1, 4] -> t=2, 3, 4
    _, dkl_h1, _, _ = ext4.mk_pointer_weights_v4_bwd(
        x_h1, route_h1, _clean_u8(lex_h1), doc_h1, keep_h1, lp_h1, ppi_h1, per_h1, dw_h1
    )
    exp_h1 = torch.tensor([[0.0, 0.0, 0.5, 0.5, (33554432.0 + 1.0) * 0.5]], device=device, dtype=torch.float32)
    torch.testing.assert_close(dkl_h1, exp_h1, atol=1e-4, rtol=1e-6)
    report["logprefix_v4_multicta_cross_doc_ulp_diff"] = cd_diff
    report["media_span_f64_zero_drift"] = True
    report["clamp_endpoints_and_h1_f64_ptr_bwd_ok"] = True

    # 3. Fused Clos-3 Polar CUDA step vs eager ChordClosPolarOptim (K=8/16, Nesterov T/F, H5-R2, M5 1e38/1e-40, GradScaler!)
    max_pol_err = 0.0
    max_mom_err = 0.0
    max_brms_err = 0.0
    for k_dim in (8, 16):
        for nesterov in (True, False):
            for pbeta in (0.9, 0.99999999):
                p_ref = torch.randn((3, 16, k_dim, k_dim), device=device, dtype=torch.float32, requires_grad=True)
                p_v4 = p_ref.detach().clone().requires_grad_(True)
                o_ref = opt66.ChordClosPolarOptim([{"params": [p_ref], "kind": "clos_polar", "use_polar": True}], lr=1e-3, polar_beta=pbeta, nesterov=nesterov, weight_decay=0.01)
                o_v4 = opt66.ChordClosPolarOptim([{"params": [p_v4], "kind": "clos_polar", "use_polar": True}], lr=1e-3, polar_beta=pbeta, nesterov=nesterov, weight_decay=0.01)
                o_v4._polar_backend_fn = _mk_v66_polar_backend_fn
                for step_i in range(2):
                    g_in = torch.randn_like(p_ref)
                    if step_i == 1 and k_dim == 16 and nesterov and pbeta == 0.9:
                        g_in[0, 0] = 1e38    # M5: full 1e38 block -> exact finite 1e38 RMS!
                        g_in[0, 1] = 1e-40   # M5: subnormal 1e-40 block -> finite RMS, inactive update!
                    p_ref.grad = g_in.clone()
                    p_v4.grad = g_in.clone()
                    v_pre = p_v4._version
                    o_ref.step()
                    o_v4.step()
                    assert p_v4._version > v_pre, "CUDA Polar step did NOT bump parameter version!"
                    assert torch.isfinite(p_v4).all(), "Nonfinite param after 1e38/1e-40 gradient!"
                    assert torch.isfinite(o_v4.state[p_v4]["block_rms"]).all(), "Nonfinite block_rms after 1e38/1e-40!"
                assert o_v4.state[p_v4]["momentum"]._version > 0 and o_v4.state[p_v4]["block_rms"]._version > 0
                torch.testing.assert_close(p_v4, p_ref, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(o_v4.state[p_v4]["momentum"], o_ref.state[p_ref]["momentum"], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(o_v4.state[p_v4]["block_rms"], o_ref.state[p_ref]["block_rms"], atol=1e-5, rtol=1e-5)
                max_pol_err = max(max_pol_err, float((p_v4 - p_ref).abs().max().item()))
                m_ref_t = o_ref.state[p_ref]["momentum"]
                b_ref_t = o_ref.state[p_ref]["block_rms"]
                max_mom_err = max(max_mom_err, float(((o_v4.state[p_v4]["momentum"] - m_ref_t).abs() / m_ref_t.abs().clamp_min(1.0)).max().item()))
                max_brms_err = max(max_brms_err, float(((o_v4.state[p_v4]["block_rms"] - b_ref_t).abs() / b_ref_t.abs().clamp_min(1.0)).max().item()))
    assert max_pol_err < 1e-5 and max_mom_err < 1e-5 and max_brms_err < 1e-5, (max_pol_err, max_mom_err, max_brms_err)

    # H5-R2 & H1-R3 exact rounding boundary witnesses (beta=0.75 AND beta=0.9 with Nesterov F/T!)
    for pb_w, nest_w, vals_w in (
        (0.75, False, (4.000000476837158, -3.000000476837158)),
        (0.9, False, (1.0, -0.9)),
        (0.9, True, (1.0625, -0.4529604911804199)),
    ):
        p_hw_r = torch.zeros((1, 1, 16, 16), device=device, dtype=torch.float32, requires_grad=True)
        p_hw_v = torch.zeros((1, 1, 16, 16), device=device, dtype=torch.float32, requires_grad=True)
        o_hw_r = opt66.ChordClosPolarOptim([{"params": [p_hw_r], "kind": "clos_polar", "use_polar": True}], lr=1e-3, polar_beta=pb_w, nesterov=nest_w, weight_decay=0.0)
        o_hw_v = opt66.ChordClosPolarOptim([{"params": [p_hw_v], "kind": "clos_polar", "use_polar": True}], lr=1e-3, polar_beta=pb_w, nesterov=nest_w, weight_decay=0.0)
        o_hw_v._polar_backend_fn = _mk_v66_polar_backend_fn
        for val in vals_w:
            g_hw = torch.zeros_like(p_hw_r)
            g_hw[0, 0, 0, 0] = val
            p_hw_r.grad = g_hw.clone(); p_hw_v.grad = g_hw.clone()
            o_hw_r.step(); o_hw_v.step()
        torch.testing.assert_close(o_hw_v.state[p_hw_v]["momentum"], o_hw_r.state[p_hw_r]["momentum"], atol=0.0, rtol=0.0)
        torch.testing.assert_close(p_hw_v, p_hw_r, atol=1e-6, rtol=1e-6)

    # M4-R3 & R6-P8 fresh zero-state polar_beta=0 extreme/boundary witnesses: 1e38, 1e-40, and 7.071067906552764e-13!
    p_m4_r = torch.zeros((1, 3, 16, 16), device=device, dtype=torch.float32, requires_grad=True)
    p_m4_v = torch.zeros((1, 3, 16, 16), device=device, dtype=torch.float32, requires_grad=True)
    o_m4_r = opt66.ChordClosPolarOptim([{"params": [p_m4_r], "kind": "clos_polar", "use_polar": True}], lr=1e-3, polar_beta=0.0, rms_beta=0.0, nesterov=False, weight_decay=0.0)
    o_m4_v = opt66.ChordClosPolarOptim([{"params": [p_m4_v], "kind": "clos_polar", "use_polar": True}], lr=1e-3, polar_beta=0.0, rms_beta=0.0, nesterov=False, weight_decay=0.0)
    o_m4_v._polar_backend_fn = _mk_v66_polar_backend_fn
    g_m4 = torch.zeros_like(p_m4_r)
    g_m4[0, 0] = 1e38                                   # full 1e38 block -> exact finite 1e38 RMS & active polar step!
    g_m4[0, 1] = 1e-40                                  # true subnormal block -> finite RMS & inactive (0 update)!
    g_m4[0, 2, 0, 0] = 7.071067906552764e-13            # R6-P8: sqrt(2)*val > 1e-12 -> active!
    g_m4[0, 2, 0, 1] = 7.071067906552764e-13
    p_m4_r.grad = g_m4.clone(); p_m4_v.grad = g_m4.clone()
    o_m4_r.step(); o_m4_v.step()
    assert torch.isfinite(p_m4_v).all() and torch.isfinite(o_m4_v.state[p_m4_v]["block_rms"]).all()
    assert float(p_m4_v[0, 1].abs().max().item()) == 0.0, "1e-40 subnormal block should be inactive!"
    assert float(p_m4_v[0, 2].abs().max().item()) > 0.0, "R6-P8 boundary block (>1e-12) must be active!"
    torch.testing.assert_close(p_m4_v, p_m4_r, atol=1e-5, rtol=1e-5)
    # Explicit subnormal-sensitive positive RMS check (closes M1-R4!)
    brms_v = o_m4_v.state[p_m4_v]["block_rms"]
    brms_r = o_m4_r.state[p_m4_r]["block_rms"]
    assert float(brms_v[1].item()) > 0.0 and float(brms_r[1].item()) > 0.0, "Subnormal 1e-40 RMS must be strictly positive!"
    torch.testing.assert_close(brms_v, brms_r, atol=0.0, rtol=1e-5)

    # H2-R4 & R8-P4 canonical FP64 threshold witnesses (K=16 and K=8 -> 0-ULP identical classification between eager & CUDA!)
    for k_h2, bg_val in ((16, 2.1e-21), (8, 4.2e-21)):
        p_t_r = torch.zeros((1, 1, k_h2, k_h2), device=device, dtype=torch.float32, requires_grad=True)
        p_t_v = torch.zeros((1, 1, k_h2, k_h2), device=device, dtype=torch.float32, requires_grad=True)
        o_t_r = opt66.ChordClosPolarOptim([{"params": [p_t_r], "kind": "clos_polar", "use_polar": True}], lr=1e-3, polar_beta=0.0, rms_beta=0.0, nesterov=False, weight_decay=0.0)
        o_t_v = opt66.ChordClosPolarOptim([{"params": [p_t_v], "kind": "clos_polar", "use_polar": True}], lr=1e-3, polar_beta=0.0, rms_beta=0.0, nesterov=False, weight_decay=0.0)
        o_t_v._polar_backend_fn = _mk_v66_polar_backend_fn
        g_t = torch.full((1, 1, k_h2, k_h2), bg_val, device=device, dtype=torch.float32)
        g_t[0, 0, 0, 0] = 1e-12
        g_t[0, 0, 0, 1] = 8.939578e-17
        p_t_r.grad = g_t.clone(); p_t_v.grad = g_t.clone()
        o_t_r.step(); o_t_v.step()
        torch.testing.assert_close(p_t_v, p_t_r, atol=1e-6, rtol=1e-6)
    for k_r8 in (8, 16):
        a_w, b_w, c_w = 7.235297430630006e-13, 6.902932002048057e-13, 9.30279345310453e-17
        for perm in ((a_w, b_w, c_w), (b_w, c_w, a_w), (c_w, a_w, b_w)):
            p_r8_r = torch.zeros((1, 1, k_r8, k_r8), device=device, dtype=torch.float32, requires_grad=True)
            p_r8_v = torch.zeros((1, 1, k_r8, k_r8), device=device, dtype=torch.float32, requires_grad=True)
            o_r8_r = opt66.ChordClosPolarOptim([{"params": [p_r8_r], "kind": "clos_polar", "use_polar": True}], lr=1e-3, polar_beta=0.0, rms_beta=0.0, nesterov=False, weight_decay=0.0)
            o_r8_v = opt66.ChordClosPolarOptim([{"params": [p_r8_v], "kind": "clos_polar", "use_polar": True}], lr=1e-3, polar_beta=0.0, rms_beta=0.0, nesterov=False, weight_decay=0.0)
            o_r8_v._polar_backend_fn = _mk_v66_polar_backend_fn
            g_r8 = torch.zeros((1, 1, k_r8, k_r8), device=device, dtype=torch.float32)
            g_r8[0, 0, 0, :3] = torch.tensor(perm, device=device, dtype=torch.float32)
            p_r8_r.grad = g_r8.clone(); p_r8_v.grad = g_r8.clone()
            o_r8_r.step(); o_r8_v.step()
            assert float(p_r8_v.abs().max().item()) > 0.0 and float(p_r8_r.abs().max().item()) > 0.0
            torch.testing.assert_close(p_r8_v, p_r8_r, atol=1e-6, rtol=1e-6)

    # H3-R4 signed int64 Q30 overflow detection test (must raise OverflowError, NEVER wrap!)
    flags_ov = torch.zeros(3, device=device, dtype=torch.int32)
    src_ov = torch.full((1, 1, 8), (1 << 62), device=device, dtype=torch.int64)
    df_ov = torch.full((1, 1, 8), float(3 << 30), device=device, dtype=torch.float32)
    qf_ov, _ = ext4.mk_q30_df_shear_v4(src_ov, torch.empty((0,), device=device, dtype=torch.uint8), df_ov, flags_ov, False)
    _ = ext4.mk_q30_dg_update_v4(qf_ov, df_ov, src_ov, flags_ov, 1, False)
    assert int(flags_ov[2].item()) != 0, "H3-R4: CUDA Q30 shear/update did NOT flag signed int64 overflow!"

    # GradScaler skipped inf step test (closes C2-R2!)
    p_sc = torch.randn((2, 8, 16, 16), device=device, dtype=torch.float32, requires_grad=True)
    o_sc = opt66.ChordClosPolarOptim([{"params": [p_sc], "kind": "clos_polar", "use_polar": True}], lr=1e-3)
    o_sc._polar_backend_fn = _mk_v66_polar_backend_fn
    scaler_t = torch.amp.GradScaler("cuda")
    scaler_t.scale((p_sc * 0.0).sum()).backward()
    p_sc.grad = torch.full_like(p_sc, float("inf"))
    v_before = p_sc._version
    p_before = p_sc.detach().clone()
    scaler_t.step(o_sc)
    scaler_t.update()
    assert p_sc._version == v_before and torch.equal(p_sc, p_before) and len(o_sc.state[p_sc]) == 0
    report["clos3_polar_v4_max_param_err"] = max_pol_err
    report["clos3_polar_v4_max_mom_err"] = max_mom_err
    report["clos3_polar_v4_h5_m5_gradscaler_ok"] = True

    # 4. Multi-document, non-degenerate full ChordV66 parity at N=1280 (>1024 Multi-CTA!) vs BOTH reversible & non-reversible eager oracles!
    def _build_pair(dim=256, n_heads=4, window=24, chunk=32, lag=False, v0=False, ptr=True, rev_ref=True):
        kw = dict(
            vocab=256, dim=dim, depth=4, n_heads=n_heads, max_len=2048,
            window=window, chunk_size=chunk, n_protected_heads=1,
            delta_lag_keys=lag, value_residual=v0,
            enable_vision=True, patch_size=4, vis_dim=128, vis_depth=1, vis_heads=4,
            n_summary_tokens=16, enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
        )
        m_r = v66.ChordV66(**kw, use_lattice_reversible=rev_ref).to(device)
        m_r.pointer = ptr
        for b in m_r.blocks:
            if not ptr:
                b.mixer.pointer = None
        if not ptr:
            m_r.terminal_readout = None
        _randomize_nondegenerate_v66_params(m_r, seed=101 + dim + int(lag) * 7 + int(v0) * 13)
        m_g = v66.ChordV66(**kw, use_lattice_reversible=True).to(device)
        m_g.pointer = ptr
        for b in m_g.blocks:
            if not ptr:
                b.mixer.pointer = None
        if not ptr:
            m_g.terminal_readout = None
        m_g.load_state_dict(m_r.state_dict())
        cnts = enable_chord_v66_megakernel(m_g)
        return m_r, m_g, cnts

    m_ref, m_v4, counts = _build_pair(dim=256, n_heads=4, window=24, chunk=32, lag=True, v0=True, ptr=True, rev_ref=False)
    # Real multi-document packed stream across N=1280 with doc splits at t=24, 640, 1024, 1025!
    ids_md = torch.randint(0, 256, (1, 1280), device=device)
    doc_md = torch.zeros((1, 1280), dtype=torch.int64, device=device)
    doc_md[0, 24:640] = 1
    doc_md[0, 640:1024] = 2
    doc_md[0, 1024:1025] = 3
    doc_md[0, 1025:] = 4
    out_ref = m_ref(ids_md, doc_id=doc_md)
    out_v4 = m_v4(ids_md, doc_id=doc_md)
    fwd_diff = float((out_ref - out_v4).abs().max().item())
    out_ref.pow(2).mean().backward()
    out_v4.pow(2).mean().backward()
    max_gdiff = _assert_named_grad_parity(m_ref, m_v4, atol=1e-4, rtol=1e-3, label="multidoc_N1280_nonrev_oracle")
    assert fwd_diff < 1e-3, fwd_diff
    # Confirm semantic head and factored delta gates received non-zero gradients
    assert float(m_v4.semantic_head.wq.weight.grad.abs().max().item()) > 0.0
    assert float(m_v4.blocks[0].mixer.delta_gates.up.weight.grad.abs().max().item()) > 0.0

    # 5. Secondary config matrix: D=32/W=32/C=16/noptr AND explicit unfused post-mixer (dim=384, n_heads=6 -> dim>256)!
    m_r2, m_v42, _ = _build_pair(dim=128, n_heads=4, window=32, chunk=16, lag=True, v0=True, ptr=False, rev_ref=True)
    ids_s2 = torch.randint(0, 256, (2, 192), device=device)
    doc_s2 = torch.zeros((2, 192), dtype=torch.int64, device=device)
    doc_s2[:, 64:128] = 1; doc_s2[:, 128:] = 2
    o_r2 = m_r2(ids_s2, doc_id=doc_s2)
    o_g2 = m_v42(ids_s2, doc_id=doc_s2)
    assert float((o_r2 - o_g2).abs().max().item()) < 1e-3
    o_r2.pow(2).mean().backward(); o_g2.pow(2).mean().backward()
    max_gdiff_d32 = _assert_named_grad_parity(m_r2, m_v42, atol=1e-4, rtol=1e-3, label="D32_W32_C16_lag_v0_noptr")

    # Explicit unfused post-mixer path (dim=384 > 256 exercises mk_mixer_post_pointer_v4_{fwd,bwd} with [6, 64] dnorm_w!)
    m_r3, m_v43, _ = _build_pair(dim=384, n_heads=6, window=24, chunk=32, lag=False, v0=True, ptr=True, rev_ref=False)
    ids_s3 = torch.randint(0, 256, (1, 128), device=device)
    o_r3 = m_r3(ids_s3)
    o_g3 = m_v43(ids_s3)
    assert float((o_r3 - o_g3).abs().max().item()) < 1e-3
    o_r3.pow(2).mean().backward(); o_g3.pow(2).mean().backward()
    max_gdiff_unfused = _assert_named_grad_parity(m_r3, m_v43, atol=1e-4, rtol=1e-3, label="unfused_post_D384_H6")

    # 6. Replay safety guards (H5 scalar, H2-R2 saved-tensor-hooks + split, M7 backend restore, M8 custom dispatch, M9 inference_mode, H6 shared-block)
    ids_g = torch.randint(0, 256, (1, 64), device=device)
    y_mut = m_v4(ids_g)
    m_v4.blocks[0].mixer.delta_lag_keys = not m_v4.blocks[0].mixer.delta_lag_keys
    mut_caught = False
    try:
        y_mut.pow(2).mean().backward()
    except RuntimeError:
        mut_caught = True
    finally:
        m_v4.blocks[0].mixer.delta_lag_keys = not m_v4.blocks[0].mixer.delta_lag_keys
    assert mut_caught, "Mutating delta_lag_keys between fwd/bwd was NOT caught!"

    # H2-R2: Parameter mutation under clone-returning saved_tensors_hooks MUST be caught!
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
        y_hk = m_v4(ids_g)
    with torch.no_grad():
        m_v4.blocks[0].mixer.delta_norm.weight.add_(0.05)
    hk_caught = False
    try:
        y_hk.pow(2).mean().backward()
    except RuntimeError:
        hk_caught = True
    finally:
        with torch.no_grad():
            m_v4.blocks[0].mixer.delta_norm.weight.sub_(0.05)
    assert hk_caught, "H2-R2: parameter mutation under clone-returning saved_tensors_hooks was NOT caught!"

    # Explicit MixerV66.split mutation regression (H2-R2 / H3-R3)
    y_sp = m_v4(ids_g)
    orig_split = m_v4.blocks[0].mixer.split
    m_v4.blocks[0].mixer.split = types.MethodType(lambda s, x: orig_split(x), m_v4.blocks[0].mixer)
    sp_caught = False
    try:
        y_sp.pow(2).mean().backward()
    except RuntimeError:
        sp_caught = True
    finally:
        m_v4.blocks[0].mixer.__dict__.pop("split", None)
    assert sp_caught, "H2-R2: MixerV66.split replacement between fwd/bwd was NOT caught!"

    # M7 & M8 & M9 & M3-R3: Custom dispatch (early + late + nested gate_up) preserved, backend restored, inference_mode safe!
    with torch.inference_mode():
        m_inf = v66.ChordV66(vocab=64, dim=128, depth=2, n_heads=2, max_len=64, enable_vision=False, enable_semantic_head=False).to(device)
    sentinel_fn = lambda *a, **kw: None
    o_inf = opt66.ChordClosPolarOptim(m_inf.optimizer_param_groups(1e-3, 0.0), lr=1e-3)
    o_inf._polar_backend_fn = sentinel_fn
    custom_fwd = lambda self_m, x, meta, v0=None: torch.zeros_like(x)
    late_fwd = lambda self_m, x, meta, v0=None: torch.zeros_like(x)
    m_inf.blocks[0].mixer.forward = types.MethodType(custom_fwd, m_inf.blocks[0].mixer)
    enable_chord_v66_megakernel(m_inf, optimizer=o_inf)
    assert m_inf.blocks[0].mixer.forward.__func__ is custom_fwd, "M8: custom mixer forward was overwritten!"
    m_inf.blocks[1].mixer.forward = types.MethodType(late_fwd, m_inf.blocks[1].mixer)
    disable_chord_v66_megakernel(m_inf, optimizer=o_inf)
    assert m_inf.blocks[1].mixer.forward.__func__ is late_fwd, "M3-R3: late override lost on disable!"
    assert o_inf._polar_backend_fn is sentinel_fn, "M7: prior optimizer backend was not restored!"

    # Disable/enable toggle invalidates outstanding graph AND returns restored int > 0 (L4!)
    m_tog = v66.ChordV66(vocab=128, dim=128, depth=2, n_heads=2, max_len=128, enable_vision=False, enable_semantic_head=False).to(device)
    y_eager = m_tog(torch.randint(0, 128, (1, 32), device=device))
    enable_chord_v66_megakernel(m_tog)
    tog_caught = False
    try:
        y_eager.pow(2).mean().backward()
    except RuntimeError:
        tog_caught = True
    assert tog_caught, "Enabling megakernel mid-eager-graph was NOT caught!"
    restored_cnt = disable_chord_v66_megakernel(m_tog)
    assert isinstance(restored_cnt, int) and restored_cnt > 0, restored_cnt

    # Shared-block parameter deduplication (H6): tie blocks[1] = blocks[0], compare vs non-reversible oracle!
    m_sh_r = v66.ChordV66(vocab=64, dim=128, depth=2, n_heads=2, max_len=64, use_lattice_reversible=False, enable_vision=False, enable_semantic_head=False).to(device)
    m_sh_r.blocks[1] = m_sh_r.blocks[0]
    m_sh_g = v66.ChordV66(vocab=64, dim=128, depth=2, n_heads=2, max_len=64, use_lattice_reversible=True, enable_vision=False, enable_semantic_head=False).to(device)
    m_sh_g.blocks[1] = m_sh_g.blocks[0]
    m_sh_g.load_state_dict(m_sh_r.state_dict())
    enable_chord_v66_megakernel(m_sh_g)
    x_sh = torch.randint(0, 64, (1, 32), device=device)
    m_sh_r(x_sh).pow(2).mean().backward()
    m_sh_g(x_sh).pow(2).mean().backward()
    _assert_named_grad_parity(m_sh_r, m_sh_g, atol=1e-4, rtol=1e-3, label="shared_block_H6")

    # 7. AMP FP16 packed Q30 [0, 0] invert + 0 fallbacks + AMP grad parity vs eager at N=2048!
    m_amp_r, m_amp_v4, _ = _build_pair(dim=256, n_heads=4, window=24, chunk=32, lag=False, v0=False, ptr=True, rev_ref=True)
    m_amp_v4.reset_reversible_counters()
    imgs = torch.randn((1, 3, 16, 16), device=device)
    pre2 = torch.randint(0, 256, (1, 1024), device=device)
    suf2 = torch.randint(0, 256, (1, 1008), device=device)  # Total N = 2048!
    with torch.autocast("cuda", dtype=torch.float16, enabled=True):
        x0_r, meta_r = m_amp_r.prepare_text_and_image(pre2, imgs, suf2)
        st_r = m_amp_r.states_from_prepared(x0_r, meta_r)
        lg_r = m_amp_r.read(st_r, semantic_mode="dense")
        lg_r.float().pow(2).mean().backward()

        x0_2, meta_2 = m_amp_v4.prepare_text_and_image(pre2, imgs, suf2)
        st_2 = m_amp_v4.states_from_prepared(x0_2, meta_2)
        lg_2 = m_amp_v4.read(st_2, semantic_mode="dense")
        lg_2.float().pow(2).mean().backward()
    amp_fb = m_amp_v4.get_reversible_fallbacks()
    assert amp_fb == 0, m_amp_v4.last_reversible_stats
    amp_fwd_diff = float((lg_r.float() - lg_2.float()).abs().max().item())
    assert amp_fwd_diff < 5e-2, amp_fwd_diff
    amp_gdiff = _assert_named_grad_parity(m_amp_r, m_amp_v4, atol=5e-2, rtol=1e-1, label="multimodal_N2048_amp_fp16")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=True):
        uq0_2 = v65.quantize_checked(x0_2)
        uq_rec, vq_rec = m_amp_v4.invert(st_2.uq, st_2.vq, meta_2, x0=x0_2)
        inv_err = [int((uq_rec - uq0_2).abs().max().item()), int((vq_rec - uq0_2).abs().max().item())]
        assert inv_err == [0, 0], inv_err

    # 8. V4.1 fast_train=True parity + [0, 0] packed Q30 invertibility + clean disable restore!
    m_ft = v66.ChordV66(
        vocab=256, dim=256, depth=4, n_heads=4, max_len=2048,
        window=24, chunk_size=32, n_protected_heads=1,
        enable_vision=True, patch_size=4, vis_dim=128, vis_depth=1, vis_heads=4,
        n_summary_tokens=16, enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
        use_lattice_reversible=True,
    ).to(device)
    m_ft.load_state_dict(m_amp_r.state_dict())
    o_ft = opt66.ChordClosPolarOptim(m_ft.optimizer_param_groups(1e-3, 0.01, use_polar=True), lr=1e-3)
    ft_counts = enable_chord_v66_megakernel(m_ft, optimizer=o_ft, fast_train=True)
    m_ft.reset_reversible_counters()
    with torch.autocast("cuda", dtype=torch.float16, enabled=True):
        x0_ft, meta_ft = m_ft.prepare_text_and_image(pre2, imgs, suf2)
        st_ft = m_ft.states_from_prepared(x0_ft, meta_ft)
        lg_ft = m_ft.read(st_ft, semantic_mode="dense")
        lg_ft.float().pow(2).mean().backward()
    ft_fb = m_ft.get_reversible_fallbacks()
    assert ft_fb == 0, ft_fb
    ft_fwd_diff = float((lg_r.float() - lg_ft.float()).abs().max().item())
    assert ft_fwd_diff < 5e-2, ft_fwd_diff
    ft_gdiff = _assert_named_grad_parity(m_amp_r, m_ft, atol=5e-2, rtol=1e-1, label="multimodal_N2048_fast_train_fp16")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=True):
        assert torch.equal(meta_ft.lexical_id, meta_2.lexical_id) and torch.equal(meta_ft.event_id, meta_2.event_id)
        uq0_ft = v65.quantize_checked(x0_ft)
        uq_ft_rec, vq_ft_rec = m_ft.invert(st_ft.uq, st_ft.vq, meta_2, x0=x0_ft, allow_unbound_rails=True)
        ft_inv_err = [int((uq_ft_rec - uq0_ft).abs().max().item()), int((vq_ft_rec - uq0_ft).abs().max().item())]
        assert ft_inv_err == [0, 0], ft_inv_err
    o_ft.step()
    ft_restored = disable_chord_v66_megakernel(m_ft, optimizer=o_ft)
    assert (not o_ft._fast_train) and (not hasattr(m_ft, "_v66_fast_train")) and ft_restored > 0

    # 9. Lean-derived RMS-trust-capped Polar (`polar_rms_floor > 0`) CUDA vs eager parity (active + saturated blocks!)
    p_tr_r = torch.randn((1, 4, 16, 16), device=device, dtype=torch.float32, requires_grad=True)
    p_tr_v = p_tr_r.detach().clone().requires_grad_(True)
    o_tr_r = opt66.ChordClosPolarOptim(
        [{"params": [p_tr_r], "kind": "clos_polar", "use_polar": True}],
        lr=1e-3, polar_lr_scale=1.0, polar_rms_floor=1e-2, weight_decay=0.01,
    )
    o_tr_v = opt66.ChordClosPolarOptim(
        [{"params": [p_tr_v], "kind": "clos_polar", "use_polar": True}],
        lr=1e-3, polar_lr_scale=1.0, polar_rms_floor=1e-2, weight_decay=0.01,
    )
    o_tr_v._polar_backend_fn = _mk_v66_polar_backend_fn
    g_tr = torch.randn_like(p_tr_r)
    g_tr[0, 0] *= 1.0     # active regime (frob_rms >> 1e-2 -> full Polar step)
    g_tr[0, 1] *= 1e-4    # saturated regime (frob_rms << 1e-2 -> linearly damped!)
    g_tr[0, 2].zero_()    # exact zero gradient -> zero drift!
    p_tr_r.grad = g_tr.clone(); p_tr_v.grad = g_tr.clone()
    o_tr_r.step(); o_tr_v.step()
    torch.testing.assert_close(p_tr_v, p_tr_r, atol=1e-5, rtol=1e-5)

    report.update({
        "patched_counts": counts,
        "fast_train_counts": ft_counts,
        "multidoc_N1280_fp32_max_fwd_diff": round(fwd_diff, 6),
        "multidoc_N1280_fp32_max_grad_diff": round(max_gdiff, 6),
        "config_D32_W32_C16_lag_v0_max_grad_diff": round(max_gdiff_d32, 6),
        "config_unfused_D384_H6_max_grad_diff": round(max_gdiff_unfused, 6),
        "replay_mutation_hooks_m7_m8_m9_shared_block_guards": True,
        "disable_restored_count": restored_cnt,
        "multimodal_N2048_amp_fp16_fallbacks": amp_fb,
        "multimodal_N2048_amp_fp16_fwd_diff": round(amp_fwd_diff, 6),
        "multimodal_N2048_amp_fp16_grad_diff": round(amp_gdiff, 6),
        "multimodal_N2048_amp_fp16_invert_err": inv_err,
        "multimodal_N2048_fast_train_fwd_diff": round(ft_fwd_diff, 6),
        "multimodal_N2048_fast_train_grad_diff": round(ft_gdiff, 6),
        "multimodal_N2048_fast_train_invert_err": ft_inv_err,
        "multimodal_N2048_fast_train_fallbacks": ft_fb,
    })
    return report


def run_self_test() -> dict:
    """Public self-test entry point called by Stage A of `run_v66_benchmark.py` (closes C2-R3!)."""
    return _self_test()


def _run_bench_arm(label: str, is_chord: bool, n_seq: int, b: int, pre, imgs, suf, device: torch.device) -> dict:
    """Isolated benchmark arm with full GC, peak-memory reset, and AMP GradScaler (closes H7 & M16!)."""
    import models_dense_mm as dmm
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    if is_chord:
        model = v66.ChordV66(
            vocab=256, dim=256, depth=6, n_heads=4, max_len=n_seq + 64,
            window=24, chunk_size=32, n_protected_heads=1,
            enable_vision=True, patch_size=4, vis_dim=128, vis_depth=2, vis_heads=4,
            n_summary_tokens=16, enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
            semantic_mode="dense",
        ).to(device)
        opt = opt66.ChordClosPolarOptim(model.optimizer_param_groups(1e-3, 0.01, use_polar=True), lr=1e-3)
        enable_chord_v66_megakernel(model, optimizer=opt)
    else:
        model = dmm.StdDenseMM(
            vocab=256, dim=256, depth=6, n_heads=4, max_len=n_seq + 256,
            patch_size=4, vis_dim=128, vis_depth=2, vis_heads=4,
            n_summary_tokens=16, use_fine_patches=False,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    scaler = torch.amp.GradScaler("cuda")
    n_params = md.count_params(model)

    def _one_step() -> tuple[bool, bool]:
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=True):
            res = model.forward_multimodal(pre, imgs, suf)
            lg = res[0] if isinstance(res, tuple) else res
            loss = lg.float().square().mean()
        fin = bool(torch.isfinite(loss).item())
        scale_before = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        skipped = scaler.get_scale() < scale_before
        return fin, skipped

    # Warmup
    for _ in range(2):
        _one_step()
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    iters = 6
    all_fin = True
    skipped_steps = 0
    for _ in range(iters):
        fin, sk = _one_step()
        all_fin = all_fin and fin
        skipped_steps += int(sk)
    torch.cuda.synchronize(device)
    ms = 1e3 * (time.perf_counter() - t0) / iters
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    if is_chord:
        disable_chord_v66_megakernel(model, optimizer=opt)
    del model, opt, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "batch": b,
        "ms_per_step": round(ms, 2),
        "toks_per_sec": round((b * n_seq) / (ms / 1e3), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "params": n_params,
        "all_finite": all_fin,
        "skipped_steps": skipped_steps,
    }


def _benchmark() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Megakernel V4 --benchmark")
    device = torch.device("cuda")
    results = {"device": torch.cuda.get_device_name(device), "seq_lens": {}}
    for n_seq in (512, 1024, 2048, 4096):
        b = 8 if n_seq <= 1024 else (4 if n_seq == 2048 else 2)
        pre_n = n_seq // 2 - 16
        suf_n = n_seq - pre_n - 16
        pre = torch.randint(0, 256, (b, pre_n), device=device)
        imgs = torch.randn((b, 3, 32, 32), device=device)
        suf = torch.randint(0, 256, (b, suf_n), device=device)
        row = {}
        for label, is_chord in (("ChordV66_V4_Polar", True), ("StdDenseMM", False)):
            row[label] = _run_bench_arm(label, is_chord, n_seq, b, pre, imgs, suf, device)
        results["seq_lens"][str(n_seq)] = row
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()
    out = {}
    if args.self_test:
        out["self_test"] = _self_test()
    if args.benchmark:
        out["benchmark"] = _benchmark()
    if out:
        print(json.dumps(out, indent=2))
