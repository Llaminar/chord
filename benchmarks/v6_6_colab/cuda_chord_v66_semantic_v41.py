# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.6 Megakernel V4.1 Semantic CUDA Engine:
  1. Fused WMMA SRAM Flash Semantic Dense Retrieval (`mk_semantic_flash_v41_{fwd,bwd}`):
     - Supports D in {32, 64}, arbitrary Q_len and M_len, arbitrary multi-doc & multimodal
       completed-event visibility `(doc_id, event_id, m_valid)` with ZERO `[B, Q, M]` mask allocation.
     - Sound CTA & warp-level causal/doc tile skipping via `__syncthreads_or`.
     - Exact learned inverse temperature `tau` and positive null/abstain weight `exp(null_logit)`.
     - Per-(b,k) GradScaler dynamic prescaling + per-tile `dS` prescaling in backward (immune to
       1e38 GradScaler factors and 1e-12 subnormals; zero FP16 overflow/underflow!).
  2. Fused GPU Certified Geometric Paged Retrieval (`mk_semantic_paged_build_v41` + `mk_semantic_paged_query_v41`):
     - Precomputes exact FP64 page summaries `(k_bar, k_lo, k_hi, r_ball, v_sum)` once per context.
     - Queries cached pages in parallel on GPU with exact Lean `SemanticPagingV66` box+ball
       bounds `[l_c, h_c]`, capped midpoint proxy `min((exp lo + exp hi)/2, 2*exp m)`, weighted
       Jensen `Z_lb`, and sound Euclidean error certificate `min(2M, 2M * E_tail / Z_lb)`.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load_inline


_V41_SEM_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>
#include <cstdint>
#include <climits>
#include <vector>

namespace {

using namespace nvcuda;

static constexpr float LOG2E_F = 1.4426950408889634074f;
static constexpr float LN2_F   = 0.6931471805599453094f;
static constexpr int MAX_PAGED_OPEN = 32;

__device__ __forceinline__ float warp_allreduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_allreduce_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ double warp_allreduce_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// ============================================================================
// MODULE 7: Fused WMMA SRAM Flash Semantic Dense Retrieval (Fwd + Bwd)
// ============================================================================

template <int D>
__global__ void __launch_bounds__(128, 1)
semantic_flash_v41_fwd_kernel(
    const float* __restrict__ Q,        // [B, K, Q_len, D]
    const float* __restrict__ K_mem,    // [B, K, M_len, D]
    const float* __restrict__ V_mem,    // [B, K, M_len, D]
    const float* __restrict__ TAU,      // [K]
    const float* __restrict__ NULL_L,   // [K]
    const int64_t* __restrict__ Q_DOC,  // [B, Q_len]
    const int64_t* __restrict__ Q_EV,   // [B, Q_len]
    const int64_t* __restrict__ M_DOC,  // [B, M_len]
    const int64_t* __restrict__ M_EV,   // [B, M_len]
    const uint8_t* __restrict__ M_VAL,  // [B, M_len]
    float* __restrict__ OUT,            // [B, K, Q_len, D]
    float* __restrict__ LSE,            // [B, K, Q_len]
    int K_heads, int Q_len, int M_len
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    constexpr int ND16 = D / 16;
    constexpr int LDM_KV = D + 8;

    const int bk = blockIdx.x;
    const int b = bk / K_heads;
    const int k_idx = bk % K_heads;
    const int q0_cta = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int q0_warp = q0_cta + warp_id * 16;
    const int lane_r = lane >> 1;   // 0..15
    const int half_c = lane & 1;    // 0..1

    const float tau_log2 = TAU[k_idx] * LOG2E_F;
    const float null_log2 = NULL_L[k_idx] * LOG2E_F;

    __align__(16) __shared__ __half K_s[32][LDM_KV];
    __align__(16) __shared__ __half V_s[32][LDM_KV];
    __align__(16) __shared__ float O_s[4][16][D];
    __align__(16) __shared__ float S_s[4][16][32];
    __align__(16) __shared__ __half P_s[4][16][32];
    __shared__ int64_t q_doc_s[64];
    __shared__ int64_t q_ev_s[64];
    __shared__ int64_t m_doc_s[32];
    __shared__ int64_t m_ev_s[32];
    __shared__ uint8_t m_val_s[32];

    const int64_t b_q = static_cast<int64_t>(b) * Q_len;
    const int64_t b_m = static_cast<int64_t>(b) * M_len;
    const int64_t bk_qd = static_cast<int64_t>(bk) * Q_len * D;
    const int64_t bk_md = static_cast<int64_t>(bk) * M_len * D;

    if (tid < 64) {
        int qg = q0_cta + tid;
        if (qg < Q_len) {
            q_doc_s[tid] = Q_DOC[b_q + qg];
            q_ev_s[tid] = Q_EV[b_q + qg];
        } else {
            q_doc_s[tid] = -1LL;
            q_ev_s[tid] = LLONG_MIN;
        }
    }
    __syncthreads();

    // Stage Q into O_s (as __half[4][16][D+8]), load WMMA Q fragments into registers, then zero O_s
    __half* Q_s_warp = reinterpret_cast<__half*>(&O_s[warp_id][0][0]);
    for (int idx = lane; idx < 16 * D; idx += 32) {
        int r = idx / D;
        int c = idx % D;
        int qg = q0_warp + r;
        float qv = (qg < Q_len) ? Q[bk_qd + static_cast<int64_t>(qg) * D + c] : 0.0f;
        Q_s_warp[r * LDM_KV + c] = __float2half(qv);
    }
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag[ND16];
    #pragma unroll
    for (int d4 = 0; d4 < ND16; ++d4) {
        wmma::load_matrix_sync(q_frag[d4], Q_s_warp + d4 * 16, LDM_KV);
    }
    __syncwarp();

    for (int idx = lane; idx < 16 * D; idx += 32) {
        O_s[warp_id][idx / D][idx % D] = 0.0f;
    }

    // Per-warp sound tile-skip metadata
    bool warp_has_q = (q0_warp < Q_len);
    int64_t warp_ev_max = LLONG_MIN;
    int64_t warp_doc0 = q_doc_s[warp_id * 16];
    bool warp_single_doc = true;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int qg = q0_warp + r;
        if (qg < Q_len) {
            int64_t ev = q_ev_s[warp_id * 16 + r];
            int64_t dc = q_doc_s[warp_id * 16 + r];
            if (ev > warp_ev_max) warp_ev_max = ev;
            if (dc != warp_doc0) warp_single_doc = false;
        }
    }

    const int my_q = q0_warp + lane_r;
    const bool my_q_ok = (my_q < Q_len);
    const int64_t my_q_doc = q_doc_s[warp_id * 16 + lane_r];
    const int64_t my_q_ev = q_ev_s[warp_id * 16 + lane_r];
    float m_row = null_log2;
    float l_row = 1.0f;

    for (int m0 = 0; m0 < M_len; m0 += 32) {
        if (tid < 32) {
            int mg = m0 + tid;
            if (mg < M_len) {
                m_doc_s[tid] = M_DOC[b_m + mg];
                m_ev_s[tid] = M_EV[b_m + mg];
                m_val_s[tid] = M_VAL[b_m + mg];
            } else {
                m_doc_s[tid] = -2LL;
                m_ev_s[tid] = LLONG_MAX;
                m_val_s[tid] = 0;
            }
        }
        __syncthreads();

        bool m_ok = (m_val_s[lane] != 0) && (m_ev_s[lane] <= warp_ev_max) &&
                    (!warp_single_doc || m_doc_s[lane] == warp_doc0);
        bool warp_active = warp_has_q && (__ballot_sync(0xffffffffu, m_ok) != 0u);
        if (!__syncthreads_or(warp_active ? 1 : 0)) {
            continue;
        }

        // Cooperative load of K_s and V_s
        for (int idx = tid; idx < 32 * D; idx += 128) {
            int r = idx / D;
            int c = idx % D;
            int mg = m0 + r;
            if (mg < M_len && m_val_s[r] != 0) {
                int64_t off = bk_md + static_cast<int64_t>(mg) * D + c;
                K_s[r][c] = __float2half(K_mem[off]);
                V_s[r][c] = __float2half(V_mem[off]);
            } else {
                K_s[r][c] = __float2half(0.0f);
                V_s[r][c] = __float2half(0.0f);
            }
        }
        __syncthreads();

        if (warp_active) {
            // 1. WMMA S = Q @ K^T [16 x 32]
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
                wmma::fill_fragment(s_acc, 0.0f);
                #pragma unroll
                for (int d4 = 0; d4 < ND16; ++d4) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_frag;
                    wmma::load_matrix_sync(k_frag, &K_s[h * 16][d4 * 16], LDM_KV);
                    wmma::mma_sync(s_acc, q_frag[d4], k_frag, s_acc);
                }
                wmma::store_matrix_sync(&S_s[warp_id][0][h * 16], s_acc, 32, wmma::mem_row_major);
            }
            __syncwarp();

            // 2. Online Softmax in FP32 (2 lanes per query row -> 16 cols/lane)
            float s_vals[16];
            uint16_t v_bits = 0;
            float tmax = -1e30f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int c = half_c * 16 + i;
                bool vis = my_q_ok && (m_val_s[c] != 0) && (m_doc_s[c] == my_q_doc) && (m_ev_s[c] <= my_q_ev);
                if (vis) {
                    float sv = S_s[warp_id][lane_r][c] * tau_log2;
                    s_vals[i] = sv;
                    tmax = fmaxf(tmax, sv);
                    v_bits |= static_cast<uint16_t>(1u << i);
                } else {
                    s_vals[i] = -1e30f;
                }
            }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            int row_any_vis = (v_bits != 0) | __shfl_xor_sync(0xffffffffu, (v_bits != 0) ? 1 : 0, 1);

            float m_new = row_any_vis ? fmaxf(m_row, tmax) : m_row;
            float alpha = exp2f(m_row - m_new);
            float tsum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int c = half_c * 16 + i;
                float p = ((v_bits >> i) & 1u) ? exp2f(s_vals[i] - m_new) : 0.0f;
                P_s[warp_id][lane_r][c] = __float2half(p);
                tsum += p;
            }
            tsum += __shfl_xor_sync(0xffffffffu, tsum, 1);
            l_row = __fmaf_rn(l_row, alpha, tsum);
            m_row = m_new;

            if (alpha != 1.0f) {
                constexpr int HALF_D = D / 2;
                int d_off = half_c * HALF_D;
                #pragma unroll
                for (int i = 0; i < HALF_D; ++i) {
                    O_s[warp_id][lane_r][d_off + i] *= alpha;
                }
            }
            __syncwarp();

            // 3. WMMA O += P @ V [16 x D]
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p_frag0, p_frag1;
            wmma::load_matrix_sync(p_frag0, &P_s[warp_id][0][0], 32);
            wmma::load_matrix_sync(p_frag1, &P_s[warp_id][0][16], 32);
            #pragma unroll
            for (int d4 = 0; d4 < ND16; ++d4) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc;
                wmma::load_matrix_sync(o_acc, &O_s[warp_id][0][d4 * 16], D, wmma::mem_row_major);
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> v_frag0, v_frag1;
                wmma::load_matrix_sync(v_frag0, &V_s[0][d4 * 16], LDM_KV);
                wmma::mma_sync(o_acc, p_frag0, v_frag0, o_acc);
                wmma::load_matrix_sync(v_frag1, &V_s[16][d4 * 16], LDM_KV);
                wmma::mma_sync(o_acc, p_frag1, v_frag1, o_acc);
                wmma::store_matrix_sync(&O_s[warp_id][0][d4 * 16], o_acc, D, wmma::mem_row_major);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    if (my_q_ok) {
        float inv_l = 1.0f / l_row;
        constexpr int HALF_D = D / 2;
        int d_off = half_c * HALF_D;
        int64_t out_base = bk_qd + static_cast<int64_t>(my_q) * D + d_off;
        #pragma unroll
        for (int i = 0; i < HALF_D; ++i) {
            OUT[out_base + i] = O_s[warp_id][lane_r][d_off + i] * inv_l;
        }
        if (half_c == 0) {
            LSE[static_cast<int64_t>(bk) * Q_len + my_q] = (m_row + log2f(l_row)) * LN2_F;
        }
    }
}

template <int D>
__global__ void __launch_bounds__(256, 2)
semantic_flash_v41_bwd_prep_kernel(
    const float* __restrict__ OUT,
    const float* __restrict__ DO,
    const float* __restrict__ LSE,
    const float* __restrict__ NULL_L,
    float* __restrict__ D_DOT,
    float* __restrict__ DO_SCALE,
    float* __restrict__ DNULL_OUT,
    int K_heads, int Q_len
) {
    const int bk = blockIdx.x;
    const int k_idx = bk % K_heads;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float null_l = NULL_L[k_idx];
    const int64_t bk_q = static_cast<int64_t>(bk) * Q_len;
    const int64_t bk_qd = bk_q * D;

    float local_max = 0.0f;
    float local_dnull = 0.0f;
    for (int q = tid; q < Q_len; q += 256) {
        const int64_t base = bk_qd + static_cast<int64_t>(q) * D;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < D; ++c) {
            float dov = DO[base + c];
            dot = __fmaf_rn(OUT[base + c], dov, dot);
            local_max = fmaxf(local_max, fabsf(dov));
        }
        D_DOT[bk_q + q] = dot;
        float w_null = expf(null_l - LSE[bk_q + q]);
        local_dnull = __fmaf_rn(-w_null, dot, local_dnull);
    }

    float w_max = warp_allreduce_max_f32(local_max);
    float w_dn = warp_allreduce_sum_f32(local_dnull);
    __shared__ float sm_max[8];
    __shared__ float sm_dn[8];
    if (lane == 0) {
        sm_max[warp_id] = w_max;
        sm_dn[warp_id] = w_dn;
    }
    __syncthreads();
    if (tid == 0) {
        float bm = 0.0f, bdn = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            bm = fmaxf(bm, sm_max[w]);
            bdn += sm_dn[w];
        }
        DO_SCALE[bk] = fmaxf(bm, 1e-30f);
        atomicAdd(&DNULL_OUT[k_idx], bdn);
    }
}

template <int D>
__global__ void __launch_bounds__(64, 1)
semantic_flash_v41_bwd_dkv_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_mem,
    const float* __restrict__ V_mem,
    const float* __restrict__ DO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_DOT,
    const float* __restrict__ DO_SCALE,
    const float* __restrict__ TAU,
    const int64_t* __restrict__ Q_DOC,
    const int64_t* __restrict__ Q_EV,
    const int64_t* __restrict__ M_DOC,
    const int64_t* __restrict__ M_EV,
    const uint8_t* __restrict__ M_VAL,
    float* __restrict__ DK,
    float* __restrict__ DV,
    float* __restrict__ DTAU_OUT,
    int K_heads, int Q_len, int M_len
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    constexpr int ND16 = D / 16;
    constexpr int LDM_QD = D + 8;

    const int bk = blockIdx.x;
    const int b = bk / K_heads;
    const int k_idx = bk % K_heads;
    const int m0_cta = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m0_warp = m0_cta + warp_id * 16;
    const int lane_r = lane >> 1;
    const int half_c = lane & 1;

    const float tau_val = TAU[k_idx];
    const float do_scale = DO_SCALE[bk];
    const float inv_do_scale = 1.0f / do_scale;

    __align__(16) __shared__ __half Q_s[32][LDM_QD];
    __align__(16) __shared__ __half DO_s[32][LDM_QD];
    __align__(16) __shared__ float DK_s[2][16][D];
    __align__(16) __shared__ float DV_s[2][16][D];
    __align__(16) __shared__ float TMP_s[2][16][D];
    __align__(16) __shared__ float S_s[2][16][32];
    __align__(16) __shared__ float DP_s[2][16][32];
    __align__(16) __shared__ __half W_s[2][16][32];
    __shared__ int64_t m_doc_s[32];
    __shared__ int64_t m_ev_s[32];
    __shared__ uint8_t m_val_s[32];
    __shared__ int64_t q_doc_s[32];
    __shared__ int64_t q_ev_s[32];
    __shared__ float lse_s[32];
    __shared__ float ddot_s[32];

    const int64_t b_q = static_cast<int64_t>(b) * Q_len;
    const int64_t b_m = static_cast<int64_t>(b) * M_len;
    const int64_t bk_q = static_cast<int64_t>(bk) * Q_len;
    const int64_t bk_qd = bk_q * D;
    const int64_t bk_md = static_cast<int64_t>(bk) * M_len * D;

    if (tid < 32) {
        int mg = m0_cta + tid;
        if (mg < M_len) {
            m_doc_s[tid] = M_DOC[b_m + mg];
            m_ev_s[tid] = M_EV[b_m + mg];
            m_val_s[tid] = M_VAL[b_m + mg];
        } else {
            m_doc_s[tid] = -2LL;
            m_ev_s[tid] = LLONG_MAX;
            m_val_s[tid] = 0;
        }
    }
    __syncthreads();

    // Stage K and V into DK_s/DV_s as __half[16][D+8], load into WMMA fragments, then zero DK_s/DV_s
    __half* K_stage = reinterpret_cast<__half*>(&DK_s[warp_id][0][0]);
    __half* V_stage = reinterpret_cast<__half*>(&DV_s[warp_id][0][0]);
    for (int idx = lane; idx < 16 * D; idx += 32) {
        int r = idx / D;
        int c = idx % D;
        int mg = m0_warp + r;
        if (mg < M_len && m_val_s[warp_id * 16 + r] != 0) {
            int64_t off = bk_md + static_cast<int64_t>(mg) * D + c;
            K_stage[r * LDM_QD + c] = __float2half(K_mem[off]);
            V_stage[r * LDM_QD + c] = __float2half(V_mem[off]);
        } else {
            K_stage[r * LDM_QD + c] = __float2half(0.0f);
            V_stage[r * LDM_QD + c] = __float2half(0.0f);
        }
    }
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> k_frag[ND16], v_frag[ND16];
    #pragma unroll
    for (int d4 = 0; d4 < ND16; ++d4) {
        wmma::load_matrix_sync(k_frag[d4], K_stage + d4 * 16, LDM_QD);
        wmma::load_matrix_sync(v_frag[d4], V_stage + d4 * 16, LDM_QD);
    }
    __syncwarp();

    for (int idx = lane; idx < 16 * D; idx += 32) {
        DK_s[warp_id][idx / D][idx % D] = 0.0f;
        DV_s[warp_id][idx / D][idx % D] = 0.0f;
    }

    // Per-warp sound tile-skip metadata over its 16 M rows
    bool warp_has_m = false;
    int64_t warp_m_ev_min = LLONG_MAX;
    int64_t warp_m_doc0 = -2LL;
    bool warp_single_doc = true;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int mr = warp_id * 16 + r;
        if (m0_warp + r < M_len && m_val_s[mr] != 0) {
            int64_t ev = m_ev_s[mr];
            int64_t dc = m_doc_s[mr];
            if (!warp_has_m) {
                warp_m_doc0 = dc;
                warp_has_m = true;
            } else if (dc != warp_m_doc0) {
                warp_single_doc = false;
            }
            if (ev < warp_m_ev_min) warp_m_ev_min = ev;
        }
    }

    const int my_m = m0_warp + lane_r;
    const bool my_m_ok = (my_m < M_len) && (m_val_s[warp_id * 16 + lane_r] != 0);
    const int64_t my_m_doc = m_doc_s[warp_id * 16 + lane_r];
    const int64_t my_m_ev = m_ev_s[warp_id * 16 + lane_r];
    float dtau_acc = 0.0f;

    for (int q0 = 0; q0 < Q_len; q0 += 32) {
        if (tid < 32) {
            int qg = q0 + tid;
            if (qg < Q_len) {
                q_doc_s[tid] = Q_DOC[b_q + qg];
                q_ev_s[tid] = Q_EV[b_q + qg];
                lse_s[tid] = LSE[bk_q + qg];
                ddot_s[tid] = D_DOT[bk_q + qg] * inv_do_scale;
            } else {
                q_doc_s[tid] = -1LL;
                q_ev_s[tid] = LLONG_MIN;
                lse_s[tid] = 0.0f;
                ddot_s[tid] = 0.0f;
            }
        }
        __syncthreads();

        bool q_ok = (q0 + lane < Q_len) && (q_ev_s[lane] >= warp_m_ev_min) &&
                    (!warp_single_doc || q_doc_s[lane] == warp_m_doc0);
        bool warp_active = warp_has_m && (__ballot_sync(0xffffffffu, q_ok) != 0u);
        if (!__syncthreads_or(warp_active ? 1 : 0)) {
            continue;
        }

        for (int idx = tid; idx < 32 * D; idx += 64) {
            int r = idx / D;
            int c = idx % D;
            int qg = q0 + r;
            if (qg < Q_len) {
                int64_t off = bk_qd + static_cast<int64_t>(qg) * D + c;
                Q_s[r][c] = __float2half(Q[off]);
                DO_s[r][c] = __float2half(DO[off] * inv_do_scale);
            } else {
                Q_s[r][c] = __float2half(0.0f);
                DO_s[r][c] = __float2half(0.0f);
            }
        }
        __syncthreads();

        if (warp_active) {
            // 1. WMMA S^T = K @ Q^T and dP^T = V @ dO^T [16 x 32]
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc, dp_acc;
                wmma::fill_fragment(s_acc, 0.0f);
                wmma::fill_fragment(dp_acc, 0.0f);
                #pragma unroll
                for (int d4 = 0; d4 < ND16; ++d4) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> q_f, do_f;
                    wmma::load_matrix_sync(q_f, &Q_s[h * 16][d4 * 16], LDM_QD);
                    wmma::load_matrix_sync(do_f, &DO_s[h * 16][d4 * 16], LDM_QD);
                    wmma::mma_sync(s_acc, k_frag[d4], q_f, s_acc);
                    wmma::mma_sync(dp_acc, v_frag[d4], do_f, dp_acc);
                }
                wmma::store_matrix_sync(&S_s[warp_id][0][h * 16], s_acc, 32, wmma::mem_row_major);
                wmma::store_matrix_sync(&DP_s[warp_id][0][h * 16], dp_acc, 32, wmma::mem_row_major);
            }
            __syncwarp();

            // 2. Compute P^T and dS^T in FP32, store P^T into W_s, track per-tile max |dS|
            float ds_vals[16];
            float local_ds_max = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int c = half_c * 16 + i;
                bool vis = my_m_ok && (q0 + c < Q_len) && (q_doc_s[c] == my_m_doc) && (my_m_ev <= q_ev_s[c]);
                if (vis) {
                    float s_v = S_s[warp_id][lane_r][c];
                    float p_v = expf(__fmaf_rn(tau_val, s_v, -lse_s[c]));
                    float ds_v = p_v * (DP_s[warp_id][lane_r][c] - ddot_s[c]);
                    dtau_acc = __fmaf_rn(ds_v, s_v, dtau_acc);
                    W_s[warp_id][lane_r][c] = __float2half(p_v);
                    ds_vals[i] = ds_v;
                    local_ds_max = fmaxf(local_ds_max, fabsf(ds_v));
                } else {
                    W_s[warp_id][lane_r][c] = __float2half(0.0f);
                    ds_vals[i] = 0.0f;
                }
            }
            float tile_ds_max = warp_allreduce_max_f32(local_ds_max);
            __syncwarp();

            // 3. WMMA DV_s += P^T @ DO_s
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> w0, w1;
            wmma::load_matrix_sync(w0, &W_s[warp_id][0][0], 32);
            wmma::load_matrix_sync(w1, &W_s[warp_id][0][16], 32);
            #pragma unroll
            for (int d4 = 0; d4 < ND16; ++d4) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> dv_acc;
                wmma::load_matrix_sync(dv_acc, &DV_s[warp_id][0][d4 * 16], D, wmma::mem_row_major);
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> do0, do1;
                wmma::load_matrix_sync(do0, &DO_s[0][d4 * 16], LDM_QD);
                wmma::mma_sync(dv_acc, w0, do0, dv_acc);
                wmma::load_matrix_sync(do1, &DO_s[16][d4 * 16], LDM_QD);
                wmma::mma_sync(dv_acc, w1, do1, dv_acc);
                wmma::store_matrix_sync(&DV_s[warp_id][0][d4 * 16], dv_acc, D, wmma::mem_row_major);
            }
            __syncwarp();

            // 4. WMMA DK_s += (dS^T / s_ds) @ Q_s * s_ds (per-tile prescaling prevents FP16 underflow/overflow!)
            if (tile_ds_max > 0.0f) {
                float s_ds = fmaxf(1e-30f, tile_ds_max);
                float inv_s_ds = 1.0f / s_ds;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    W_s[warp_id][lane_r][half_c * 16 + i] = __float2half(ds_vals[i] * inv_s_ds);
                }
                __syncwarp();
                wmma::load_matrix_sync(w0, &W_s[warp_id][0][0], 32);
                wmma::load_matrix_sync(w1, &W_s[warp_id][0][16], 32);
                #pragma unroll
                for (int d4 = 0; d4 < ND16; ++d4) {
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dk_t;
                    wmma::fill_fragment(dk_t, 0.0f);
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> q0_f, q1_f;
                    wmma::load_matrix_sync(q0_f, &Q_s[0][d4 * 16], LDM_QD);
                    wmma::mma_sync(dk_t, w0, q0_f, dk_t);
                    wmma::load_matrix_sync(q1_f, &Q_s[16][d4 * 16], LDM_QD);
                    wmma::mma_sync(dk_t, w1, q1_f, dk_t);
                    wmma::store_matrix_sync(&TMP_s[warp_id][0][d4 * 16], dk_t, D, wmma::mem_row_major);
                }
                __syncwarp();
                constexpr int HALF_D = D / 2;
                int d_off = half_c * HALF_D;
                #pragma unroll
                for (int i = 0; i < HALF_D; ++i) {
                    DK_s[warp_id][lane_r][d_off + i] = __fmaf_rn(
                        TMP_s[warp_id][lane_r][d_off + i], s_ds, DK_s[warp_id][lane_r][d_off + i]
                    );
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    if (my_m < M_len) {
        constexpr int HALF_D = D / 2;
        int d_off = half_c * HALF_D;
        int64_t out_base = bk_md + static_cast<int64_t>(my_m) * D + d_off;
        float k_scale = tau_val * do_scale;
        #pragma unroll
        for (int i = 0; i < HALF_D; ++i) {
            DK[out_base + i] = my_m_ok ? (DK_s[warp_id][lane_r][d_off + i] * k_scale) : 0.0f;
            DV[out_base + i] = my_m_ok ? (DV_s[warp_id][lane_r][d_off + i] * do_scale) : 0.0f;
        }
    }
    float warp_dtau = warp_allreduce_sum_f32(dtau_acc) * do_scale;
    if (lane == 0 && warp_dtau != 0.0f) {
        atomicAdd(&DTAU_OUT[k_idx], warp_dtau);
    }
}

template <int D>
__global__ void __launch_bounds__(64, 1)
semantic_flash_v41_bwd_dq_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_mem,
    const float* __restrict__ V_mem,
    const float* __restrict__ DO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_DOT,
    const float* __restrict__ DO_SCALE,
    const float* __restrict__ TAU,
    const int64_t* __restrict__ Q_DOC,
    const int64_t* __restrict__ Q_EV,
    const int64_t* __restrict__ M_DOC,
    const int64_t* __restrict__ M_EV,
    const uint8_t* __restrict__ M_VAL,
    float* __restrict__ DQ,
    int K_heads, int Q_len, int M_len
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    constexpr int ND16 = D / 16;
    constexpr int LDM_KV = D + 8;

    const int bk = blockIdx.x;
    const int b = bk / K_heads;
    const int k_idx = bk % K_heads;
    const int q0_cta = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int q0_warp = q0_cta + warp_id * 16;
    const int lane_r = lane >> 1;
    const int half_c = lane & 1;

    const float tau_val = TAU[k_idx];
    const float do_scale = DO_SCALE[bk];
    const float inv_do_scale = 1.0f / do_scale;

    __align__(16) __shared__ __half K_s[32][LDM_KV];
    __align__(16) __shared__ __half V_s[32][LDM_KV];
    __align__(16) __shared__ float DQ_s[2][16][D];
    __align__(16) __shared__ float TMP_s[2][16][D];
    __align__(16) __shared__ float S_s[2][16][32];
    __align__(16) __shared__ float DP_s[2][16][32];
    __align__(16) __shared__ __half W_s[2][16][32];
    __shared__ int64_t q_doc_s[32];
    __shared__ int64_t q_ev_s[32];
    __shared__ float lse_s[32];
    __shared__ float ddot_s[32];
    __shared__ int64_t m_doc_s[32];
    __shared__ int64_t m_ev_s[32];
    __shared__ uint8_t m_val_s[32];

    const int64_t b_q = static_cast<int64_t>(b) * Q_len;
    const int64_t b_m = static_cast<int64_t>(b) * M_len;
    const int64_t bk_q = static_cast<int64_t>(bk) * Q_len;
    const int64_t bk_qd = bk_q * D;
    const int64_t bk_md = static_cast<int64_t>(bk) * M_len * D;

    if (tid < 32) {
        int qg = q0_cta + tid;
        if (qg < Q_len) {
            q_doc_s[tid] = Q_DOC[b_q + qg];
            q_ev_s[tid] = Q_EV[b_q + qg];
            lse_s[tid] = LSE[bk_q + qg];
            ddot_s[tid] = D_DOT[bk_q + qg] * inv_do_scale;
        } else {
            q_doc_s[tid] = -1LL;
            q_ev_s[tid] = LLONG_MIN;
            lse_s[tid] = 0.0f;
            ddot_s[tid] = 0.0f;
        }
    }
    __syncthreads();

    // Stage Q and scaled DO into DQ_s / TMP_s as __half[16][D+8], load WMMA fragments, then zero DQ_s
    __half* Q_stage = reinterpret_cast<__half*>(&DQ_s[warp_id][0][0]);
    __half* DO_stage = reinterpret_cast<__half*>(&TMP_s[warp_id][0][0]);
    for (int idx = lane; idx < 16 * D; idx += 32) {
        int r = idx / D;
        int c = idx % D;
        int qg = q0_warp + r;
        if (qg < Q_len) {
            int64_t off = bk_qd + static_cast<int64_t>(qg) * D + c;
            Q_stage[r * LDM_KV + c] = __float2half(Q[off]);
            DO_stage[r * LDM_KV + c] = __float2half(DO[off] * inv_do_scale);
        } else {
            Q_stage[r * LDM_KV + c] = __float2half(0.0f);
            DO_stage[r * LDM_KV + c] = __float2half(0.0f);
        }
    }
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag[ND16], do_frag[ND16];
    #pragma unroll
    for (int d4 = 0; d4 < ND16; ++d4) {
        wmma::load_matrix_sync(q_frag[d4], Q_stage + d4 * 16, LDM_KV);
        wmma::load_matrix_sync(do_frag[d4], DO_stage + d4 * 16, LDM_KV);
    }
    __syncwarp();

    for (int idx = lane; idx < 16 * D; idx += 32) {
        DQ_s[warp_id][idx / D][idx % D] = 0.0f;
    }

    bool warp_has_q = (q0_warp < Q_len);
    int64_t warp_ev_max = LLONG_MIN;
    int64_t warp_doc0 = q_doc_s[warp_id * 16];
    bool warp_single_doc = true;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (q0_warp + r < Q_len) {
            int64_t ev = q_ev_s[warp_id * 16 + r];
            int64_t dc = q_doc_s[warp_id * 16 + r];
            if (ev > warp_ev_max) warp_ev_max = ev;
            if (dc != warp_doc0) warp_single_doc = false;
        }
    }

    const int my_q = q0_warp + lane_r;
    const bool my_q_ok = (my_q < Q_len);
    const int64_t my_q_doc = q_doc_s[warp_id * 16 + lane_r];
    const int64_t my_q_ev = q_ev_s[warp_id * 16 + lane_r];
    const float my_lse = lse_s[warp_id * 16 + lane_r];
    const float my_ddot = ddot_s[warp_id * 16 + lane_r];

    for (int m0 = 0; m0 < M_len; m0 += 32) {
        if (tid < 32) {
            int mg = m0 + tid;
            if (mg < M_len) {
                m_doc_s[tid] = M_DOC[b_m + mg];
                m_ev_s[tid] = M_EV[b_m + mg];
                m_val_s[tid] = M_VAL[b_m + mg];
            } else {
                m_doc_s[tid] = -2LL;
                m_ev_s[tid] = LLONG_MAX;
                m_val_s[tid] = 0;
            }
        }
        __syncthreads();

        bool m_ok = (m_val_s[lane] != 0) && (m_ev_s[lane] <= warp_ev_max) &&
                    (!warp_single_doc || m_doc_s[lane] == warp_doc0);
        bool warp_active = warp_has_q && (__ballot_sync(0xffffffffu, m_ok) != 0u);
        if (!__syncthreads_or(warp_active ? 1 : 0)) {
            continue;
        }

        for (int idx = tid; idx < 32 * D; idx += 64) {
            int r = idx / D;
            int c = idx % D;
            int mg = m0 + r;
            if (mg < M_len && m_val_s[r] != 0) {
                int64_t off = bk_md + static_cast<int64_t>(mg) * D + c;
                K_s[r][c] = __float2half(K_mem[off]);
                V_s[r][c] = __float2half(V_mem[off]);
            } else {
                K_s[r][c] = __float2half(0.0f);
                V_s[r][c] = __float2half(0.0f);
            }
        }
        __syncthreads();

        if (warp_active) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc, dp_acc;
                wmma::fill_fragment(s_acc, 0.0f);
                wmma::fill_fragment(dp_acc, 0.0f);
                #pragma unroll
                for (int d4 = 0; d4 < ND16; ++d4) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_f, v_f;
                    wmma::load_matrix_sync(k_f, &K_s[h * 16][d4 * 16], LDM_KV);
                    wmma::load_matrix_sync(v_f, &V_s[h * 16][d4 * 16], LDM_KV);
                    wmma::mma_sync(s_acc, q_frag[d4], k_f, s_acc);
                    wmma::mma_sync(dp_acc, do_frag[d4], v_f, dp_acc);
                }
                wmma::store_matrix_sync(&S_s[warp_id][0][h * 16], s_acc, 32, wmma::mem_row_major);
                wmma::store_matrix_sync(&DP_s[warp_id][0][h * 16], dp_acc, 32, wmma::mem_row_major);
            }
            __syncwarp();

            float ds_vals[16];
            float local_ds_max = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int c = half_c * 16 + i;
                bool vis = my_q_ok && (m_val_s[c] != 0) && (m_doc_s[c] == my_q_doc) && (m_ev_s[c] <= my_q_ev);
                if (vis) {
                    float p_v = expf(__fmaf_rn(tau_val, S_s[warp_id][lane_r][c], -my_lse));
                    float ds_v = p_v * (DP_s[warp_id][lane_r][c] - my_ddot);
                    ds_vals[i] = ds_v;
                    local_ds_max = fmaxf(local_ds_max, fabsf(ds_v));
                } else {
                    ds_vals[i] = 0.0f;
                }
            }
            float tile_ds_max = warp_allreduce_max_f32(local_ds_max);
            if (tile_ds_max > 0.0f) {
                float s_ds = fmaxf(1e-30f, tile_ds_max);
                float inv_s_ds = 1.0f / s_ds;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    W_s[warp_id][lane_r][half_c * 16 + i] = __float2half(ds_vals[i] * inv_s_ds);
                }
                __syncwarp();
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ds0, ds1;
                wmma::load_matrix_sync(ds0, &W_s[warp_id][0][0], 32);
                wmma::load_matrix_sync(ds1, &W_s[warp_id][0][16], 32);
                #pragma unroll
                for (int d4 = 0; d4 < ND16; ++d4) {
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dq_t;
                    wmma::fill_fragment(dq_t, 0.0f);
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> k0_f, k1_f;
                    wmma::load_matrix_sync(k0_f, &K_s[0][d4 * 16], LDM_KV);
                    wmma::mma_sync(dq_t, ds0, k0_f, dq_t);
                    wmma::load_matrix_sync(k1_f, &K_s[16][d4 * 16], LDM_KV);
                    wmma::mma_sync(dq_t, ds1, k1_f, dq_t);
                    wmma::store_matrix_sync(&TMP_s[warp_id][0][d4 * 16], dq_t, D, wmma::mem_row_major);
                }
                __syncwarp();
                constexpr int HALF_D = D / 2;
                int d_off = half_c * HALF_D;
                #pragma unroll
                for (int i = 0; i < HALF_D; ++i) {
                    DQ_s[warp_id][lane_r][d_off + i] = __fmaf_rn(
                        TMP_s[warp_id][lane_r][d_off + i], s_ds, DQ_s[warp_id][lane_r][d_off + i]
                    );
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    if (my_q_ok) {
        constexpr int HALF_D = D / 2;
        int d_off = half_c * HALF_D;
        int64_t out_base = bk_qd + static_cast<int64_t>(my_q) * D + d_off;
        float q_scale = tau_val * do_scale;
        #pragma unroll
        for (int i = 0; i < HALF_D; ++i) {
            DQ[out_base + i] = DQ_s[warp_id][lane_r][d_off + i] * q_scale;
        }
    }
}

// ============================================================================
// MODULE 8: Fused GPU Certified Geometric Paged Semantic Retrieval (Lean-Exact)
// ============================================================================

template <int D>
__global__ void __launch_bounds__(32, 8)
semantic_paged_build_v41_kernel(
    const float* __restrict__ K_mem,    // [B, K, M_len, D]
    const float* __restrict__ V_mem,    // [B, K, M_len, D]
    const int64_t* __restrict__ M_DOC,  // [B, M_len]
    const int64_t* __restrict__ M_EV,   // [B, M_len]
    const uint8_t* __restrict__ M_VAL,  // [B, M_len]
    float* __restrict__ K_BAR,          // [B, K, P, D]
    float* __restrict__ K_LO,           // [B, K, P, D]
    float* __restrict__ K_HI,           // [B, K, P, D]
    float* __restrict__ V_SUM,          // [B, K, P, D]
    float* __restrict__ R_BALL,         // [B, K, P]
    float* __restrict__ K_ERR,          // [B, K, P] conservative ||k_hat - k_bar_exact||_2 bound (closes Astra H2)
    int64_t* __restrict__ P_DOC,        // [B, P] (doc id when uniform, 0 otherwise)
    int64_t* __restrict__ P_EV_MIN,     // [B, P]
    int64_t* __restrict__ P_EV_MAX,     // [B, P]
    int32_t* __restrict__ P_CNT,        // [B, P] (>0 uniform doc, <0 mixed doc, 0 empty)
    int K_heads, int M_len, int P_cnt, int P_sz
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    constexpr int R_LANES = D / 32;
    const int bk = blockIdx.x;
    const int p = blockIdx.y;
    const int b = bk / K_heads;
    const int k_idx = bk % K_heads;
    const int lane = threadIdx.x;

    const int m_start = p * P_sz;
    const int m_end = min(M_len, m_start + P_sz);
    const int64_t b_m = static_cast<int64_t>(b) * M_len;
    const int64_t bk_md = static_cast<int64_t>(bk) * M_len * D;
    const int64_t bk_pd = (static_cast<int64_t>(bk) * P_cnt + p) * D;

    double ksum[R_LANES], kabs_sum[R_LANES], klo[R_LANES], khi[R_LANES], vsum[R_LANES];
    #pragma unroll
    for (int r = 0; r < R_LANES; ++r) {
        ksum[r] = 0.0;
        kabs_sum[r] = 0.0;
        klo[r] = 1e300;
        khi[r] = -1e300;
        vsum[r] = 0.0;
    }

    int cnt = 0;
    int64_t doc0 = -2LL;
    bool same_doc = true;
    int64_t ev_min = LLONG_MAX;
    int64_t ev_max = LLONG_MIN;

    for (int m = m_start; m < m_end; ++m) {
        if (M_VAL[b_m + m] == 0) continue;
        int64_t dm = M_DOC[b_m + m];
        int64_t em = M_EV[b_m + m];
        if (cnt == 0) {
            doc0 = dm;
        } else if (dm != doc0) {
            same_doc = false;
        }
        if (em < ev_min) ev_min = em;
        if (em > ev_max) ev_max = em;
        cnt += 1;

        const int64_t base = bk_md + static_cast<int64_t>(m) * D;
        #pragma unroll
        for (int r = 0; r < R_LANES; ++r) {
            int c = lane + r * 32;
            double kv = static_cast<double>(K_mem[base + c]);
            double vv = static_cast<double>(V_mem[base + c]);
            ksum[r] += kv;
            kabs_sum[r] += fabs(kv);
            klo[r] = fmin(klo[r], kv);
            khi[r] = fmax(khi[r], kv);
            vsum[r] += vv;
        }
    }

    if (k_idx == 0 && lane == 0) {
        int64_t bp = static_cast<int64_t>(b) * P_cnt + p;
        // Encode doc uniformity in sign of P_CNT (>0 uniform doc, <0 mixed docs, 0 empty -> closes Astra H4!)
        P_CNT[bp] = (cnt == 0) ? 0 : (same_doc ? cnt : -cnt);
        P_DOC[bp] = (cnt == 0 || !same_doc) ? 0LL : doc0;
        P_EV_MIN[bp] = (cnt == 0) ? LLONG_MAX : ev_min;
        P_EV_MAX[bp] = (cnt == 0) ? LLONG_MIN : ev_max;
    }

    double kbar[R_LANES];
    double inv_cnt = (cnt > 0) ? (1.0 / static_cast<double>(cnt)) : 0.0;
    constexpr double U64 = 1.1102230246251565e-16;
    const double fp64_gamma = (4.0 * static_cast<double>(cnt) + 8.0) * U64;
    double err_sq_loc = 0.0;
    #pragma unroll
    for (int r = 0; r < R_LANES; ++r) {
        int c = lane + r * 32;
        kbar[r] = (cnt > 0) ? (ksum[r] * inv_cnt) : 0.0;
        float k_hat = static_cast<float>(kbar[r]);
        K_BAR[bk_pd + c] = k_hat;
        if (cnt > 0) {
            // Exact FP64 rounding residual + Higham cancellation-proof FP64 accumulation bound (closes Astra H2!)
            double round_err = fabs(kbar[r] - static_cast<double>(k_hat));
            double acc_err = fp64_gamma * (kabs_sum[r] * inv_cnt);
            double e_d = round_err + acc_err;
            err_sq_loc += e_d * e_d;
        }
        // Outward-round K_LO down and K_HI up by 1 ULP in float toward +/-inf so arbitrary finite FP32 keys stay sound!
        const float pos_inf_f = __int_as_float(0x7f800000);
        const float neg_inf_f = __int_as_float(0xff800000);
        K_LO[bk_pd + c] = (cnt > 0) ? nextafterf(static_cast<float>(klo[r]), neg_inf_f) : 0.0f;
        K_HI[bk_pd + c] = (cnt > 0) ? nextafterf(static_cast<float>(khi[r]), pos_inf_f) : 0.0f;
        V_SUM[bk_pd + c] = static_cast<float>(vsum[r]);
    }
    double err_sq_tot = warp_allreduce_sum_f64(err_sq_loc);
    double delta_k_d = (cnt > 0) ? (sqrt(err_sq_tot) * (1.0 + 1e-6)) : 0.0;

    // Exact FP64 ball radius around the stored float32 K_BAR (sound for float32 summary usage!)
    double r_sq_max = 0.0;
    if (cnt > 0) {
        double kbar_stored[R_LANES];
        #pragma unroll
        for (int r = 0; r < R_LANES; ++r) {
            kbar_stored[r] = static_cast<double>(K_BAR[bk_pd + lane + r * 32]);
        }
        for (int m = m_start; m < m_end; ++m) {
            if (M_VAL[b_m + m] == 0) continue;
            const int64_t base = bk_md + static_cast<int64_t>(m) * D;
            double dsq = 0.0;
            #pragma unroll
            for (int r = 0; r < R_LANES; ++r) {
                double diff = static_cast<double>(K_mem[base + lane + r * 32]) - kbar_stored[r];
                dsq += diff * diff;
            }
            double total_dsq = warp_allreduce_sum_f64(dsq);
            if (total_dsq > r_sq_max) r_sq_max = total_dsq;
        }
    }
    if (lane == 0) {
        const float pos_inf_f = __int_as_float(0x7f800000);
        double r_exact = sqrt(r_sq_max) * (1.0 + 1e-12);
        float rb = 0.0f;
        if (cnt > 0 && r_exact > 0.0) {
            rb = static_cast<float>(r_exact);
            if (static_cast<double>(rb) < r_exact || rb == 0.0f) {
                rb = nextafterf(rb, pos_inf_f);
            }
            rb = nextafterf(rb, pos_inf_f);
        }
        R_BALL[static_cast<int64_t>(bk) * P_cnt + p] = rb;

        float dk_f = 0.0f;
        if (cnt > 0 && delta_k_d > 0.0) {
            dk_f = static_cast<float>(delta_k_d);
            if (static_cast<double>(dk_f) < delta_k_d || dk_f == 0.0f) {
                dk_f = nextafterf(dk_f, pos_inf_f);
            }
            dk_f = nextafterf(dk_f, pos_inf_f);
        }
        K_ERR[static_cast<int64_t>(bk) * P_cnt + p] = dk_f;
    }
}

__device__ __forceinline__ double logaddexp_d(double a, double b) {
    if (a == -1e300) return b;
    if (b == -1e300) return a;
    double hi = fmax(a, b);
    double lo = fmin(a, b);
    return hi + log1p(exp(lo - hi));
}

template <int D>
__device__ __forceinline__ bool compute_partial_page_bounds_warp(
    const double* __restrict__ q_s,
    double q_l2,
    double tau_d,
    const float* __restrict__ K_mem,
    const int64_t* __restrict__ M_DOC,
    const int64_t* __restrict__ M_EV,
    const uint8_t* __restrict__ M_VAL,
    int64_t b_m,
    int64_t bk_md,
    int64_t q_doc,
    int64_t q_ev,
    int m_start,
    int m_end,
    int lane,
    int& out_cnt,
    double& out_m,
    double& out_mc_lb,
    double& out_lo,
    double& out_hi
) {
    // Warp-cooperative exact Lean `buildPageOf` over visible entries in a boundary partial page.
    // 32 lanes cover D channels with R_LANES = D/32 (1 or 2) -> 100% coalesced loads & ZERO spills!
    constexpr int R_LANES = D / 32;
    constexpr double U64 = 1.1102230246251565e-16;
    double ksum[R_LANES], kabs_sum[R_LANES], klo[R_LANES], khi[R_LANES];
    #pragma unroll
    for (int r = 0; r < R_LANES; ++r) {
        ksum[r] = 0.0;
        kabs_sum[r] = 0.0;
        klo[r] = 1e300;
        khi[r] = -1e300;
    }
    int cnt = 0;
    for (int m = m_start; m < m_end; ++m) {
        if (M_VAL[b_m + m] == 0 || M_DOC[b_m + m] != q_doc || M_EV[b_m + m] > q_ev) continue;
        cnt += 1;
        const int64_t base = bk_md + static_cast<int64_t>(m) * D;
        #pragma unroll
        for (int r = 0; r < R_LANES; ++r) {
            double kv = static_cast<double>(K_mem[base + lane + r * 32]);
            ksum[r] += kv;
            kabs_sum[r] += fabs(kv);
            klo[r] = fmin(klo[r], kv);
            khi[r] = fmax(khi[r], kv);
        }
    }
    out_cnt = cnt;
    if (cnt == 0) {
        out_m = -1e300; out_mc_lb = -1e300; out_lo = -1e300; out_hi = -1e300;
        return false;
    }
    double inv_c = 1.0 / static_cast<double>(cnt);
    double kbar[R_LANES];
    double dot_m_loc = 0.0, l_box_loc = 0.0, h_box_loc = 0.0;
    double err_dot_loc = 0.0, box_err_loc = 0.0;
    #pragma unroll
    for (int r = 0; r < R_LANES; ++r) {
        int c = lane + r * 32;
        double kb = ksum[r] * inv_c;
        kbar[r] = kb;
        double qc = q_s[c];
        double aqc = fabs(qc);
        dot_m_loc += qc * kb;
        err_dot_loc += aqc * (kabs_sum[r] * inv_c);
        box_err_loc += aqc * fmax(fabs(klo[r]), fabs(khi[r]));
        l_box_loc += qc * ((qc >= 0.0) ? klo[r] : khi[r]);
        h_box_loc += qc * ((qc >= 0.0) ? khi[r] : klo[r]);
    }
    double dot_m = warp_allreduce_sum_f64(dot_m_loc);
    double l_box = warp_allreduce_sum_f64(l_box_loc);
    double h_box = warp_allreduce_sum_f64(h_box_loc);
    double err_dot = warp_allreduce_sum_f64(err_dot_loc);
    double box_err_dot = warp_allreduce_sum_f64(box_err_loc);

    double r_sq_max = 0.0;
    for (int m = m_start; m < m_end; ++m) {
        if (M_VAL[b_m + m] == 0 || M_DOC[b_m + m] != q_doc || M_EV[b_m + m] > q_ev) continue;
        const int64_t base = bk_md + static_cast<int64_t>(m) * D;
        double dsq_loc = 0.0;
        #pragma unroll
        for (int r = 0; r < R_LANES; ++r) {
            double df = static_cast<double>(K_mem[base + lane + r * 32]) - kbar[r];
            dsq_loc += df * df;
        }
        double dsq = warp_allreduce_sum_f64(dsq_loc);
        if (dsq > r_sq_max) r_sq_max = dsq;
    }
    double m_c = tau_d * dot_m;
    // Cancellation-proof FP64 accumulation + dot-product error margin (closes Astra H2 on partial pages!)
    double mc_err = tau_d * ((4.0 * static_cast<double>(cnt) + 2.0 * static_cast<double>(D) + 16.0) * U64 * err_dot);
    double box_err = tau_d * ((2.0 * static_cast<double>(D) + 12.0) * U64 * box_err_dot);
    double rad = tau_d * (q_l2 * (1.0 + 1e-12)) * (sqrt(r_sq_max) * (1.0 + 1e-12)) + mc_err;
    out_m = m_c;
    out_mc_lb = m_c - mc_err;
    out_lo = fmax(tau_d * l_box - box_err, m_c - rad);
    out_hi = fmin(tau_d * h_box + box_err, m_c + rad);
    if (out_lo > out_hi) {
        double mid = 0.5 * (out_lo + out_hi);
        out_lo = mid;
        out_hi = mid;
    }
    return true;
}

template <int D>
__global__ void __launch_bounds__(256, 2)
semantic_paged_query_v41_kernel(
    const float* __restrict__ Q,          // [B, K, Q_len, D]
    const float* __restrict__ K_mem,      // [B, K, M_len, D]
    const float* __restrict__ V_mem,      // [B, K, M_len, D]
    const float* __restrict__ TAU,        // [K]
    const float* __restrict__ NULL_L,     // [K]
    const int64_t* __restrict__ Q_DOC,    // [B, Q_len]
    const int64_t* __restrict__ Q_EV,     // [B, Q_len]
    const int64_t* __restrict__ M_DOC,    // [B, M_len]
    const int64_t* __restrict__ M_EV,     // [B, M_len]
    const uint8_t* __restrict__ M_VAL,    // [B, M_len]
    const float* __restrict__ K_BAR,      // [B, K, P, D]
    const float* __restrict__ K_LO,       // [B, K, P, D]
    const float* __restrict__ K_HI,       // [B, K, P, D]
    const float* __restrict__ V_SUM,      // [B, K, P, D]
    const float* __restrict__ R_BALL,     // [B, K, P]
    const float* __restrict__ K_ERR,      // [B, K, P]
    const int64_t* __restrict__ P_DOC,    // [B, P]
    const int64_t* __restrict__ P_EV_MIN, // [B, P]
    const int64_t* __restrict__ P_EV_MAX, // [B, P]
    const int32_t* __restrict__ P_CNT,    // [B, P]
    float* __restrict__ Y_OUT,            // [B, K, Q_len, D]
    float* __restrict__ CERT_OUT,         // [B, K, Q_len]
    float* __restrict__ OPEN_FRAC_OUT,    // [B, K, Q_len]
    int K_heads, int Q_len, int M_len, int P_cnt, int P_sz, int K_open
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    constexpr int R_LANES = D / 32;
    constexpr int N_WARPS = 8;
    constexpr double LN2_D = 0.693147180559945309417232121458176568;

    const int bk = blockIdx.x;
    const int q_idx = blockIdx.y;
    const int b = bk / K_heads;
    const int k_idx = bk % K_heads;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t b_q = static_cast<int64_t>(b) * Q_len;
    const int64_t b_m = static_cast<int64_t>(b) * M_len;
    const int64_t b_p = static_cast<int64_t>(b) * P_cnt;
    const int64_t bk_q = static_cast<int64_t>(bk) * Q_len + q_idx;
    const int64_t bk_md = static_cast<int64_t>(bk) * M_len * D;
    const int64_t bk_p = static_cast<int64_t>(bk) * P_cnt;

    __shared__ double q_s[D];
    __shared__ double q_l2_s;
    __shared__ int64_t q_doc_s;
    __shared__ int64_t q_ev_s;
    __shared__ int opened_p[MAX_PAGED_OPEN];
    __shared__ int n_opened_s;
    __shared__ int n_vis_pages_s;
    __shared__ double shift_y_s;
    __shared__ double shift_lb_s;
    __shared__ double w_top_h[N_WARPS][8];
    __shared__ int w_top_p[N_WARPS][8];
    __shared__ double cand_h[N_WARPS];
    __shared__ int cand_p[N_WARPS];
    __shared__ int found_gp_s;
    __shared__ double red_num[N_WARPS][D];
    __shared__ double red_z_open_y[N_WARPS];
    __shared__ double red_z_open_lb[N_WARPS];
    __shared__ double red_z_proxy[N_WARPS];
    __shared__ double red_z_lb[N_WARPS];
    __shared__ double red_log_etail[N_WARPS];
    __shared__ int red_vpages[N_WARPS];
    __shared__ double red_max_a[N_WARPS];
    __shared__ double red_max_m[N_WARPS];
    __shared__ double red_max_open[N_WARPS];

    if (tid < D) {
        q_s[tid] = static_cast<double>(Q[bk_q * D + tid]);
    }
    if (tid == 0) {
        q_doc_s = Q_DOC[b_q + q_idx];
        q_ev_s = Q_EV[b_q + q_idx];
        n_opened_s = 0;
    }
    __syncthreads();

    if (warp_id == 0) {
        double sq_loc = 0.0;
        #pragma unroll
        for (int r = 0; r < R_LANES; ++r) {
            double qv = q_s[lane + r * 32];
            sq_loc += qv * qv;
        }
        double sq_tot = warp_allreduce_sum_f64(sq_loc);
        if (lane == 0) q_l2_s = sqrt(sq_tot);
    }
    __syncthreads();

    const double q_l2 = q_l2_s;
    const int64_t q_doc = q_doc_s;
    const int64_t q_ev = q_ev_s;
    const double tau_d = static_cast<double>(TAU[k_idx]);
    const double null_d = static_cast<double>(NULL_L[k_idx]);
    const int k_eff_cap = min(K_open, min(P_cnt, MAX_PAGED_OPEN));

    // Cache this lane's R_LANES query components in registers (1 or 2 doubles -> ZERO SMEM traffic!)
    double q_reg[R_LANES];
    #pragma unroll
    for (int r = 0; r < R_LANES; ++r) q_reg[r] = q_s[lane + r * 32];

    // Warp-cooperative page scorer: all 32 lanes participate, 100% coalesced 128B global reads!
    // Returns conservative `mc_lb_out` accounting for FP32 K_BAR rounding (closes Astra H2 & H4!).
    auto score_page_warp = [&](
        int p, int& cnt_out, bool& is_full_out, double& m_out, double& mc_lb_out, double& lo_out, double& hi_out
    ) -> bool {
        int32_t raw_pc = P_CNT[b_p + p];
        if (raw_pc == 0) { cnt_out = 0; is_full_out = false; return false; }
        bool same_doc = (raw_pc > 0);
        int32_t pc = same_doc ? raw_pc : -raw_pc;
        int64_t pd = P_DOC[b_p + p];
        if (same_doc && pd != q_doc) { cnt_out = 0; is_full_out = false; return false; }
        int64_t pemin = P_EV_MIN[b_p + p];
        if (pemin > q_ev) { cnt_out = 0; is_full_out = false; return false; }
        int64_t pemax = P_EV_MAX[b_p + p];
        if (same_doc && pd == q_doc && pemax <= q_ev) {
            is_full_out = true;
            cnt_out = pc;
            const int64_t base = (bk_p + p) * D;
            constexpr double U64 = 1.1102230246251565e-16;
            double dm_loc = 0.0, lbox_loc = 0.0, hbox_loc = 0.0;
            double qabs_kb_loc = 0.0, qabs_box_loc = 0.0;
            #pragma unroll
            for (int r = 0; r < R_LANES; ++r) {
                int c = lane + r * 32;
                double qc = q_reg[r];
                double aqc = fabs(qc);
                double kb = static_cast<double>(K_BAR[base + c]);
                double kl = static_cast<double>(K_LO[base + c]);
                double kh = static_cast<double>(K_HI[base + c]);
                dm_loc += qc * kb;
                qabs_kb_loc += aqc * fabs(kb);
                qabs_box_loc += aqc * fmax(fabs(kl), fabs(kh));
                lbox_loc += qc * ((qc >= 0.0) ? kl : kh);
                hbox_loc += qc * ((qc >= 0.0) ? kh : kl);
            }
            double dm = warp_allreduce_sum_f64(dm_loc);
            double lbox = warp_allreduce_sum_f64(lbox_loc);
            double hbox = warp_allreduce_sum_f64(hbox_loc);
            double qabs_kb = warp_allreduce_sum_f64(qabs_kb_loc);
            double qabs_box = warp_allreduce_sum_f64(qabs_box_loc);
            double mc = tau_d * dm;
            double q_l2_hi = q_l2 * (1.0 + 1e-12);
            double dot_err = tau_d * ((2.0 * static_cast<double>(D) + 12.0) * U64 * qabs_kb);
            double box_err = tau_d * ((2.0 * static_cast<double>(D) + 12.0) * U64 * qabs_box);
            double rad = tau_d * q_l2_hi * static_cast<double>(R_BALL[bk_p + p]) + dot_err;
            // Conservative centroid error bound from build kernel (covers FP64 acc + cancellation + FP32 subnormals -> closes Astra H2!)
            double delta_k = static_cast<double>(K_ERR[bk_p + p]);
            m_out = mc;
            mc_lb_out = mc - tau_d * q_l2_hi * delta_k - dot_err;
            lo_out = fmax(tau_d * lbox - box_err, mc - rad);
            hi_out = fmin(tau_d * hbox + box_err, mc + rad);
            if (lo_out > hi_out) {
                double mid = 0.5 * (lo_out + hi_out);
                lo_out = mid;
                hi_out = mid;
            }
            return true;
        }
        is_full_out = false;
        bool ok = compute_partial_page_bounds_warp<D>(
            q_s, q_l2, tau_d, K_mem, M_DOC, M_EV, M_VAL, b_m, bk_md, q_doc, q_ev,
            p * P_sz, min(M_len, (p + 1) * P_sz), lane, cnt_out, m_out, mc_lb_out, lo_out, hi_out
        );
        return ok;
    };

    // Pass 1: 8 warps scan P pages in parallel (warp_id, warp_id+8, ...), tracking per-warp top-8 in SMEM!
    if (lane < 8) {
        w_top_h[warp_id][lane] = -1e300;
        w_top_p[warp_id][lane] = -1;
    }
    __syncwarp();

    int warp_vis_pages = 0;
    double warp_max_a = null_d;
    double warp_max_m = null_d;
    const int loc_cap = min(k_eff_cap, 8);

    for (int p = warp_id; p < P_cnt; p += N_WARPS) {
        int pc = 0;
        bool is_full = false;
        double mc = 0.0, mc_lb = 0.0, lc = 0.0, hc = 0.0;
        if (!score_page_warp(p, pc, is_full, mc, mc_lb, lc, hc)) continue;
        warp_vis_pages += 1;
        double log_mid = logaddexp_d(lc, hc) - LN2_D;
        double log_a = fmin(log_mid, mc + LN2_D);
        if (log_a > warp_max_a) warp_max_a = log_a;
        if (mc_lb > warp_max_m) warp_max_m = mc_lb;
        if (loc_cap > 0 && lane == 0) {
            int last = loc_cap - 1;
            if (hc > w_top_h[warp_id][last] ||
                (hc == w_top_h[warp_id][last] && (w_top_p[warp_id][last] < 0 || p < w_top_p[warp_id][last]))) {
                w_top_h[warp_id][last] = hc;
                w_top_p[warp_id][last] = p;
                for (int j = last; j > 0; --j) {
                    if (w_top_h[warp_id][j] > w_top_h[warp_id][j - 1] ||
                        (w_top_h[warp_id][j] == w_top_h[warp_id][j - 1] &&
                         w_top_p[warp_id][j] >= 0 &&
                         (w_top_p[warp_id][j - 1] < 0 || w_top_p[warp_id][j] < w_top_p[warp_id][j - 1]))) {
                        double th = w_top_h[warp_id][j - 1]; w_top_h[warp_id][j - 1] = w_top_h[warp_id][j]; w_top_h[warp_id][j] = th;
                        int tp = w_top_p[warp_id][j - 1]; w_top_p[warp_id][j - 1] = w_top_p[warp_id][j]; w_top_p[warp_id][j] = tp;
                    } else {
                        break;
                    }
                }
            }
        }
    }

    if (lane == 0) {
        red_vpages[warp_id] = warp_vis_pages;
        red_max_a[warp_id] = warp_max_a;
        red_max_m[warp_id] = warp_max_m;
    }
    __syncthreads();

    if (tid == 0) {
        int tv = 0;
        double ma = null_d;
        double mm = null_d;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            tv += red_vpages[w];
            ma = fmax(ma, red_max_a[w]);
            mm = fmax(mm, red_max_m[w]);
        }
        n_vis_pages_s = tv;
        shift_y_s = ma;
        shift_lb_s = mm;

        // Fast exact merge of top-min(k_eff_cap, 8) across the 8 warps in SMEM (zero syncs!)
        int heads[N_WARPS];
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) heads[w] = 0;
        int n_op = 0;
        for (int r = 0; r < loc_cap; ++r) {
            double best_h = -1e300;
            int best_p = -1;
            int best_w = -1;
            #pragma unroll
            for (int w = 0; w < N_WARPS; ++w) {
                int idx = heads[w];
                if (idx >= loc_cap) continue;
                int cp = w_top_p[w][idx];
                if (cp < 0) continue;
                double ch = w_top_h[w][idx];
                if (ch > best_h || (ch == best_h && (best_p < 0 || cp < best_p))) {
                    best_h = ch;
                    best_p = cp;
                    best_w = w;
                }
            }
            if (best_p < 0) break;
            opened_p[n_op++] = best_p;
            heads[best_w] += 1;
        }
        n_opened_s = n_op;
    }
    __syncthreads();

    if (n_vis_pages_s == 0) {
        if (tid < D) Y_OUT[bk_q * D + tid] = 0.0f;
        if (tid == 0) {
            CERT_OUT[bk_q] = 0.0f;
            OPEN_FRAC_OUT[bk_q] = 0.0f;
        }
        return;
    }

    // Exact fallback rounds ONLY when k_eff_cap > 8 (up to 32)
    for (int r = 8; r < k_eff_cap; ++r) {
        double best_h = -1e300;
        int best_p = -1;
        for (int p = warp_id; p < P_cnt; p += N_WARPS) {
            bool already = false;
            int n_cur = n_opened_s;
            for (int j = 0; j < n_cur; ++j) {
                if (opened_p[j] == p) { already = true; break; }
            }
            if (already) continue;
            int pc = 0; bool is_full = false; double mc = 0.0, mc_lb = 0.0, lc = 0.0, hc = 0.0;
            if (!score_page_warp(p, pc, is_full, mc, mc_lb, lc, hc)) continue;
            if (hc > best_h || (hc == best_h && (best_p < 0 || p < best_p))) {
                best_h = hc; best_p = p;
            }
        }
        if (lane == 0) {
            cand_h[warp_id] = best_h;
            cand_p[warp_id] = best_p;
        }
        __syncthreads();
        if (tid == 0) {
            double gh = -1e300; int gp = -1;
            #pragma unroll
            for (int w = 0; w < N_WARPS; ++w) {
                int cp = cand_p[w];
                if (cp < 0) continue;
                double ch = cand_h[w];
                if (ch > gh || (ch == gh && (gp < 0 || cp < gp))) { gh = ch; gp = cp; }
            }
            if (gp >= 0) opened_p[n_opened_s++] = gp;
            found_gp_s = gp;
        }
        __syncthreads();
        int gp_loc = found_gp_s;
        __syncthreads();
        if (gp_loc < 0) break;
    }

    const int n_open = n_opened_s;
    const int tot_open_slots = n_open * P_sz;

    // Pass 1B: Exact max open-token logit so shift_y & shift_lb NEVER overflow or underflow!
    double w_max_open = -1e300;
    for (int s = warp_id; s < tot_open_slots; s += N_WARPS) {
        int oi = s / P_sz;
        int off = s % P_sz;
        int m = opened_p[oi] * P_sz + off;
        if (m >= M_len || M_VAL[b_m + m] == 0 || M_DOC[b_m + m] != q_doc || M_EV[b_m + m] > q_ev) continue;
        const int64_t base = bk_md + static_cast<int64_t>(m) * D;
        double dot_loc = 0.0;
        #pragma unroll
        for (int r = 0; r < R_LANES; ++r) {
            dot_loc += q_reg[r] * static_cast<double>(K_mem[base + lane + r * 32]);
        }
        double sc = tau_d * warp_allreduce_sum_f64(dot_loc);
        if (sc > w_max_open) w_max_open = sc;
    }
    if (lane == 0) red_max_open[warp_id] = w_max_open;
    __syncthreads();
    if (tid == 0) {
        double gmo = -1e300;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) gmo = fmax(gmo, red_max_open[w]);
        shift_y_s = fmax(shift_y_s, gmo);
        shift_lb_s = fmax(shift_lb_s, gmo);
    }
    __syncthreads();

    const double shift_y = shift_y_s;
    const double shift_lb = shift_lb_s;

    // Pass 2: Warp-cooperative exact opened tokens + unopened Lean proxies + log-domain E_tail!
    // Each lane holds ONLY R_LANES (1 or 2) doubles -> ZERO spills!
    double num_acc[R_LANES];
    #pragma unroll
    for (int r = 0; r < R_LANES; ++r) num_acc[r] = 0.0;
    double z_open_y_acc = 0.0;
    double z_open_lb_acc = 0.0;
    double z_proxy_acc = 0.0;
    double z_lb_acc = 0.0;
    double log_etail_acc = -1e300;

    // 2A. Exact opened-page tokens (all 8 warps cooperate across every opened token slot!)
    for (int s = warp_id; s < tot_open_slots; s += N_WARPS) {
        int oi = s / P_sz;
        int off = s % P_sz;
        int m = opened_p[oi] * P_sz + off;
        if (m >= M_len || M_VAL[b_m + m] == 0 || M_DOC[b_m + m] != q_doc || M_EV[b_m + m] > q_ev) continue;
        const int64_t base = bk_md + static_cast<int64_t>(m) * D;
        double dot_loc = 0.0;
        #pragma unroll
        for (int r = 0; r < R_LANES; ++r) {
            dot_loc += q_reg[r] * static_cast<double>(K_mem[base + lane + r * 32]);
        }
        double sc = tau_d * warp_allreduce_sum_f64(dot_loc);
        double wy = exp(sc - shift_y);
        double wlb = exp(sc - shift_lb);
        z_open_y_acc += wy;
        z_open_lb_acc += wlb;
        #pragma unroll
        for (int r = 0; r < R_LANES; ++r) {
            num_acc[r] += wy * static_cast<double>(V_mem[base + lane + r * 32]);
        }
    }

    // 2B. Unopened visible pages: exact Lean log-domain capped midpoint proxy + Jensen Z_lb + log(E_tail)
    for (int p = warp_id; p < P_cnt; p += N_WARPS) {
        bool is_open = false;
        for (int j = 0; j < n_open; ++j) {
            if (opened_p[j] == p) { is_open = true; break; }
        }
        if (is_open) continue;
        int pc = 0; bool is_full = false; double mc = 0.0, mc_lb = 0.0, lc = 0.0, hc = 0.0;
        if (!score_page_warp(p, pc, is_full, mc, mc_lb, lc, hc)) continue;
        double log_mid = logaddexp_d(lc, hc) - LN2_D;
        double log_a = fmin(log_mid, mc + LN2_D);
        double proxy_y = exp(log_a - shift_y);
        double w_cnt = static_cast<double>(pc);
        z_proxy_acc += w_cnt * proxy_y;
        z_lb_acc += w_cnt * exp(mc_lb - shift_lb);
        // Exact log(w_cnt * (exp(hc) - exp(log_a))) = log(w_cnt) + hc + log(-expm1(log_a - hc))
        double delta_ha = fmin(0.0, log_a - hc);
        double gap = -expm1(delta_ha);
        if (gap > 0.0) {
            double term = log(w_cnt) + hc + log(gap);
            log_etail_acc = logaddexp_d(log_etail_acc, term);
        }
        if (is_full) {
            const int64_t vbase = (bk_p + p) * D;
            #pragma unroll
            for (int r = 0; r < R_LANES; ++r) {
                num_acc[r] += proxy_y * static_cast<double>(V_SUM[vbase + lane + r * 32]);
            }
        } else {
            int m_s = p * P_sz;
            int m_e = min(M_len, m_s + P_sz);
            for (int m = m_s; m < m_e; ++m) {
                if (M_VAL[b_m + m] == 0 || M_DOC[b_m + m] != q_doc || M_EV[b_m + m] > q_ev) continue;
                const int64_t base = bk_md + static_cast<int64_t>(m) * D;
                #pragma unroll
                for (int r = 0; r < R_LANES; ++r) {
                    num_acc[r] += proxy_y * static_cast<double>(V_mem[base + lane + r * 32]);
                }
            }
        }
    }

    // Store per-warp accumulators directly into SMEM (ZERO 64-loop warp reductions!)
    #pragma unroll
    for (int r = 0; r < R_LANES; ++r) {
        red_num[warp_id][lane + r * 32] = num_acc[r];
    }
    if (lane == 0) {
        red_z_open_y[warp_id] = z_open_y_acc;
        red_z_open_lb[warp_id] = z_open_lb_acc;
        red_z_proxy[warp_id] = z_proxy_acc;
        red_z_lb[warp_id] = z_lb_acc;
        red_log_etail[warp_id] = log_etail_acc;
    }
    __syncthreads();

    if (tid < D) {
        double n_tot = 0.0;
        double z_oy = 0.0;
        double z_pr = 0.0;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            n_tot += red_num[w][tid];
            z_oy += red_z_open_y[w];
            z_pr += red_z_proxy[w];
        }
        double z_paged = exp(null_d - shift_y) + z_oy + z_pr;
        Y_OUT[bk_q * D + tid] = static_cast<float>(n_tot / z_paged);
    }
    if (tid == 0) {
        double z_olb = 0.0;
        double z_ulb = 0.0;
        double log_et = -1e300;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            z_olb += red_z_open_lb[w];
            z_ulb += red_z_lb[w];
            log_et = logaddexp_d(log_et, red_log_etail[w]);
        }
        double M_val = sqrt(static_cast<double>(D));
        double log_z_lb = shift_lb + log(exp(null_d - shift_lb) + z_olb + z_ulb);
        double cert = 0.0;
        if (log_et > -1e299) {
            double lr = log_et - log_z_lb;
            cert = (lr >= 0.0) ? (2.0 * M_val) : (2.0 * M_val * exp(lr));
        }
        // Outward IEEE-754 safety margin matching models_chord_v66.py (FP64 + FP32 cast + payload slack)
        double u32 = 5.960464477539063e-8;
        double fp32_slack = 2.0 * M_val * (5.0 * static_cast<double>(D) * u32);
        double cert_safe = cert + fp32_slack;
        float cf = static_cast<float>(cert_safe);
        if (static_cast<double>(cf) < cert_safe) cf = nextafterf(cf, 1e38f);
        CERT_OUT[bk_q] = cf;
        OPEN_FRAC_OUT[bk_q] = static_cast<float>(static_cast<double>(n_open) / static_cast<double>(max(1, n_vis_pages_s)));
    }
}

}  // namespace

// ============================================================================
// C++ Entry Points
// ============================================================================

static inline void check_cuda_tensor(
    const torch::Tensor& t, const char* name, const torch::Device& dev,
    torch::ScalarType dtype, torch::IntArrayRef expected_sizes
) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.device() == dev, name, " must reside on device ", dev, ", got ", t.device());
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == dtype, name, " must have dtype ", dtype, ", got ", t.scalar_type());
    TORCH_CHECK(t.sizes() == expected_sizes, name, " expected shape ", expected_sizes, ", got ", t.sizes());
}

std::vector<torch::Tensor> mk_semantic_flash_v41_fwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor tau, torch::Tensor null_logit,
    torch::Tensor q_doc, torch::Tensor q_ev,
    torch::Tensor m_doc, torch::Tensor m_ev, torch::Tensor m_val
) {
    TORCH_CHECK(q.is_cuda(), "q must be CUDA");
    const auto dev = q.device();
    c10::cuda::CUDAGuard guard(dev);
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "q/k/v must be 4D [B, K, L, D]");
    int B = static_cast<int>(q.size(0));
    int K_h = static_cast<int>(q.size(1));
    int Q_len = static_cast<int>(q.size(2));
    int D = static_cast<int>(q.size(3));
    int M_len = static_cast<int>(k.size(2));
    TORCH_CHECK(D == 32 || D == 64, "D must be 32 or 64, got ", D);
    check_cuda_tensor(q, "q", dev, torch::kFloat32, {B, K_h, Q_len, D});
    check_cuda_tensor(k, "k", dev, torch::kFloat32, {B, K_h, M_len, D});
    check_cuda_tensor(v, "v", dev, torch::kFloat32, {B, K_h, M_len, D});
    check_cuda_tensor(tau, "tau", dev, torch::kFloat32, {K_h});
    check_cuda_tensor(null_logit, "null_logit", dev, torch::kFloat32, {K_h});
    check_cuda_tensor(q_doc, "q_doc", dev, torch::kInt64, {B, Q_len});
    check_cuda_tensor(q_ev, "q_ev", dev, torch::kInt64, {B, Q_len});
    check_cuda_tensor(m_doc, "m_doc", dev, torch::kInt64, {B, M_len});
    check_cuda_tensor(m_ev, "m_ev", dev, torch::kInt64, {B, M_len});
    check_cuda_tensor(m_val, "m_val", dev, torch::kUInt8, {B, M_len});

    auto out = torch::empty_like(q);
    auto lse = torch::empty({B, K_h, Q_len}, q.options());
    if (B == 0 || K_h == 0 || Q_len == 0) return {out, lse};
    auto stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
    dim3 grid(B * K_h, (Q_len + 63) / 64);
    if (D == 64) {
        semantic_flash_v41_fwd_kernel<64><<<grid, 128, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
            tau.data_ptr<float>(), null_logit.data_ptr<float>(),
            q_doc.data_ptr<int64_t>(), q_ev.data_ptr<int64_t>(),
            m_doc.data_ptr<int64_t>(), m_ev.data_ptr<int64_t>(), m_val.data_ptr<uint8_t>(),
            out.data_ptr<float>(), lse.data_ptr<float>(), K_h, Q_len, M_len
        );
    } else {
        semantic_flash_v41_fwd_kernel<32><<<grid, 128, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
            tau.data_ptr<float>(), null_logit.data_ptr<float>(),
            q_doc.data_ptr<int64_t>(), q_ev.data_ptr<int64_t>(),
            m_doc.data_ptr<int64_t>(), m_ev.data_ptr<int64_t>(), m_val.data_ptr<uint8_t>(),
            out.data_ptr<float>(), lse.data_ptr<float>(), K_h, Q_len, M_len
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, lse};
}

std::vector<torch::Tensor> mk_semantic_flash_v41_bwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor out, torch::Tensor lse, torch::Tensor d_out,
    torch::Tensor tau, torch::Tensor null_logit,
    torch::Tensor q_doc, torch::Tensor q_ev,
    torch::Tensor m_doc, torch::Tensor m_ev, torch::Tensor m_val
) {
    TORCH_CHECK(q.is_cuda(), "q must be CUDA");
    const auto dev = q.device();
    c10::cuda::CUDAGuard guard(dev);
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "q/k/v must be 4D [B, K, L, D]");
    int B = static_cast<int>(q.size(0));
    int K_h = static_cast<int>(q.size(1));
    int Q_len = static_cast<int>(q.size(2));
    int D = static_cast<int>(q.size(3));
    int M_len = static_cast<int>(k.size(2));
    TORCH_CHECK(D == 32 || D == 64, "D must be 32 or 64, got ", D);
    check_cuda_tensor(q, "q", dev, torch::kFloat32, {B, K_h, Q_len, D});
    check_cuda_tensor(k, "k", dev, torch::kFloat32, {B, K_h, M_len, D});
    check_cuda_tensor(v, "v", dev, torch::kFloat32, {B, K_h, M_len, D});
    check_cuda_tensor(out, "out", dev, torch::kFloat32, {B, K_h, Q_len, D});
    check_cuda_tensor(lse, "lse", dev, torch::kFloat32, {B, K_h, Q_len});
    check_cuda_tensor(d_out, "d_out", dev, torch::kFloat32, {B, K_h, Q_len, D});
    check_cuda_tensor(tau, "tau", dev, torch::kFloat32, {K_h});
    check_cuda_tensor(null_logit, "null_logit", dev, torch::kFloat32, {K_h});
    check_cuda_tensor(q_doc, "q_doc", dev, torch::kInt64, {B, Q_len});
    check_cuda_tensor(q_ev, "q_ev", dev, torch::kInt64, {B, Q_len});
    check_cuda_tensor(m_doc, "m_doc", dev, torch::kInt64, {B, M_len});
    check_cuda_tensor(m_ev, "m_ev", dev, torch::kInt64, {B, M_len});
    check_cuda_tensor(m_val, "m_val", dev, torch::kUInt8, {B, M_len});

    auto dq = torch::empty_like(q);
    auto dk = torch::empty_like(k);
    auto dv = torch::empty_like(v);
    auto dtau = torch::zeros({K_h}, q.options());
    auto dnull = torch::zeros({K_h}, q.options());
    if (B == 0 || K_h == 0 || Q_len == 0) {
        dk.zero_(); dv.zero_();
        return {dq, dk, dv, dtau, dnull};
    }
    auto d_dot = torch::empty({B, K_h, Q_len}, q.options());
    auto do_scale = torch::empty({B * K_h}, q.options());
    auto stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();

    if (D == 64) {
        semantic_flash_v41_bwd_prep_kernel<64><<<B * K_h, 256, 0, stream>>>(
            out.data_ptr<float>(), d_out.data_ptr<float>(), lse.data_ptr<float>(), null_logit.data_ptr<float>(),
            d_dot.data_ptr<float>(), do_scale.data_ptr<float>(), dnull.data_ptr<float>(), K_h, Q_len
        );
        if (M_len > 0) {
            dim3 g_kv(B * K_h, (M_len + 31) / 32);
            semantic_flash_v41_bwd_dkv_kernel<64><<<g_kv, 64, 0, stream>>>(
                q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
                d_out.data_ptr<float>(), lse.data_ptr<float>(), d_dot.data_ptr<float>(), do_scale.data_ptr<float>(),
                tau.data_ptr<float>(), q_doc.data_ptr<int64_t>(), q_ev.data_ptr<int64_t>(),
                m_doc.data_ptr<int64_t>(), m_ev.data_ptr<int64_t>(), m_val.data_ptr<uint8_t>(),
                dk.data_ptr<float>(), dv.data_ptr<float>(), dtau.data_ptr<float>(), K_h, Q_len, M_len
            );
        }
        dim3 g_q(B * K_h, (Q_len + 31) / 32);
        semantic_flash_v41_bwd_dq_kernel<64><<<g_q, 64, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
            d_out.data_ptr<float>(), lse.data_ptr<float>(), d_dot.data_ptr<float>(), do_scale.data_ptr<float>(),
            tau.data_ptr<float>(), q_doc.data_ptr<int64_t>(), q_ev.data_ptr<int64_t>(),
            m_doc.data_ptr<int64_t>(), m_ev.data_ptr<int64_t>(), m_val.data_ptr<uint8_t>(),
            dq.data_ptr<float>(), K_h, Q_len, M_len
        );
    } else {
        semantic_flash_v41_bwd_prep_kernel<32><<<B * K_h, 256, 0, stream>>>(
            out.data_ptr<float>(), d_out.data_ptr<float>(), lse.data_ptr<float>(), null_logit.data_ptr<float>(),
            d_dot.data_ptr<float>(), do_scale.data_ptr<float>(), dnull.data_ptr<float>(), K_h, Q_len
        );
        if (M_len > 0) {
            dim3 g_kv(B * K_h, (M_len + 31) / 32);
            semantic_flash_v41_bwd_dkv_kernel<32><<<g_kv, 64, 0, stream>>>(
                q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
                d_out.data_ptr<float>(), lse.data_ptr<float>(), d_dot.data_ptr<float>(), do_scale.data_ptr<float>(),
                tau.data_ptr<float>(), q_doc.data_ptr<int64_t>(), q_ev.data_ptr<int64_t>(),
                m_doc.data_ptr<int64_t>(), m_ev.data_ptr<int64_t>(), m_val.data_ptr<uint8_t>(),
                dk.data_ptr<float>(), dv.data_ptr<float>(), dtau.data_ptr<float>(), K_h, Q_len, M_len
            );
        }
        dim3 g_q(B * K_h, (Q_len + 31) / 32);
        semantic_flash_v41_bwd_dq_kernel<32><<<g_q, 64, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
            d_out.data_ptr<float>(), lse.data_ptr<float>(), d_dot.data_ptr<float>(), do_scale.data_ptr<float>(),
            tau.data_ptr<float>(), q_doc.data_ptr<int64_t>(), q_ev.data_ptr<int64_t>(),
            m_doc.data_ptr<int64_t>(), m_ev.data_ptr<int64_t>(), m_val.data_ptr<uint8_t>(),
            dq.data_ptr<float>(), K_h, Q_len, M_len
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv, dtau, dnull};
}

std::vector<torch::Tensor> mk_semantic_paged_build_v41(
    torch::Tensor k, torch::Tensor v,
    torch::Tensor m_doc, torch::Tensor m_ev, torch::Tensor m_val,
    int page_size
) {
    TORCH_CHECK(k.is_cuda(), "k must be CUDA");
    const auto dev = k.device();
    c10::cuda::CUDAGuard guard(dev);
    TORCH_CHECK(page_size >= 1, "page_size must be >= 1, got ", page_size);
    TORCH_CHECK(k.dim() == 4 && v.dim() == 4, "k/v must be 4D [B, K, M, D]");
    int B = static_cast<int>(k.size(0));
    int K_h = static_cast<int>(k.size(1));
    int M_len = static_cast<int>(k.size(2));
    int D = static_cast<int>(k.size(3));
    TORCH_CHECK(D == 32 || D == 64, "D must be 32 or 64, got ", D);
    check_cuda_tensor(k, "k", dev, torch::kFloat32, {B, K_h, M_len, D});
    check_cuda_tensor(v, "v", dev, torch::kFloat32, {B, K_h, M_len, D});
    check_cuda_tensor(m_doc, "m_doc", dev, torch::kInt64, {B, M_len});
    check_cuda_tensor(m_ev, "m_ev", dev, torch::kInt64, {B, M_len});
    check_cuda_tensor(m_val, "m_val", dev, torch::kUInt8, {B, M_len});

    int P_cnt = (M_len + page_size - 1) / page_size;
    auto opts_f = k.options().dtype(torch::kFloat32);
    auto opts_i64 = k.options().dtype(torch::kInt64);
    auto opts_i32 = k.options().dtype(torch::kInt32);
    auto k_bar = torch::empty({B, K_h, P_cnt, D}, opts_f);
    auto k_lo = torch::empty({B, K_h, P_cnt, D}, opts_f);
    auto k_hi = torch::empty({B, K_h, P_cnt, D}, opts_f);
    auto v_sum = torch::empty({B, K_h, P_cnt, D}, opts_f);
    auto r_ball = torch::empty({B, K_h, P_cnt}, opts_f);
    auto k_err = torch::empty({B, K_h, P_cnt}, opts_f);
    auto p_doc = torch::empty({B, P_cnt}, opts_i64);
    auto p_ev_min = torch::empty({B, P_cnt}, opts_i64);
    auto p_ev_max = torch::empty({B, P_cnt}, opts_i64);
    auto p_cnt = torch::empty({B, P_cnt}, opts_i32);
    // Authoritative CPU metadata binding cache to exact (B, K_h, M_len, D, P_cnt, page_size) -> closes Astra M5!
    auto p_meta = torch::empty({6}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    auto* mp = p_meta.data_ptr<int64_t>();
    mp[0] = B; mp[1] = K_h; mp[2] = M_len; mp[3] = D; mp[4] = P_cnt; mp[5] = page_size;

    if (B == 0 || K_h == 0 || P_cnt == 0) {
        return {k_bar, k_lo, k_hi, v_sum, r_ball, k_err, p_doc, p_ev_min, p_ev_max, p_cnt, p_meta};
    }
    auto stream = at::cuda::getCurrentCUDAStream(k.get_device()).stream();
    dim3 grid(B * K_h, P_cnt);
    if (D == 64) {
        semantic_paged_build_v41_kernel<64><<<grid, 32, 0, stream>>>(
            k.data_ptr<float>(), v.data_ptr<float>(),
            m_doc.data_ptr<int64_t>(), m_ev.data_ptr<int64_t>(), m_val.data_ptr<uint8_t>(),
            k_bar.data_ptr<float>(), k_lo.data_ptr<float>(), k_hi.data_ptr<float>(),
            v_sum.data_ptr<float>(), r_ball.data_ptr<float>(), k_err.data_ptr<float>(),
            p_doc.data_ptr<int64_t>(), p_ev_min.data_ptr<int64_t>(), p_ev_max.data_ptr<int64_t>(), p_cnt.data_ptr<int32_t>(),
            K_h, M_len, P_cnt, page_size
        );
    } else {
        semantic_paged_build_v41_kernel<32><<<grid, 32, 0, stream>>>(
            k.data_ptr<float>(), v.data_ptr<float>(),
            m_doc.data_ptr<int64_t>(), m_ev.data_ptr<int64_t>(), m_val.data_ptr<uint8_t>(),
            k_bar.data_ptr<float>(), k_lo.data_ptr<float>(), k_hi.data_ptr<float>(),
            v_sum.data_ptr<float>(), r_ball.data_ptr<float>(), k_err.data_ptr<float>(),
            p_doc.data_ptr<int64_t>(), p_ev_min.data_ptr<int64_t>(), p_ev_max.data_ptr<int64_t>(), p_cnt.data_ptr<int32_t>(),
            K_h, M_len, P_cnt, page_size
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {k_bar, k_lo, k_hi, v_sum, r_ball, k_err, p_doc, p_ev_min, p_ev_max, p_cnt, p_meta};
}

std::vector<torch::Tensor> mk_semantic_paged_query_v41(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor tau, torch::Tensor null_logit,
    torch::Tensor q_doc, torch::Tensor q_ev,
    torch::Tensor m_doc, torch::Tensor m_ev, torch::Tensor m_val,
    torch::Tensor k_bar, torch::Tensor k_lo, torch::Tensor k_hi,
    torch::Tensor v_sum, torch::Tensor r_ball, torch::Tensor k_err,
    torch::Tensor p_doc, torch::Tensor p_ev_min, torch::Tensor p_ev_max, torch::Tensor p_cnt,
    torch::Tensor p_meta,
    int page_size, int open_pages
) {
    TORCH_CHECK(q.is_cuda(), "q must be CUDA");
    const auto dev = q.device();
    c10::cuda::CUDAGuard guard(dev);
    TORCH_CHECK(page_size >= 1, "page_size must be >= 1, got ", page_size);
    TORCH_CHECK(open_pages >= 0 && open_pages <= MAX_PAGED_OPEN, "open_pages must be in [0, 32], got ", open_pages);
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "q/k/v must be 4D [B, K, L, D]");
    TORCH_CHECK(k_bar.dim() == 4, "k_bar must be 4D [B, K, P, D]");
    int B = static_cast<int>(q.size(0));
    int K_h = static_cast<int>(q.size(1));
    int Q_len = static_cast<int>(q.size(2));
    int D = static_cast<int>(q.size(3));
    int M_len = static_cast<int>(k.size(2));
    int P_cnt = static_cast<int>(k_bar.size(2));
    int exp_P = (M_len + page_size - 1) / page_size;
    TORCH_CHECK(D == 32 || D == 64, "D must be 32 or 64, got ", D);
    TORCH_CHECK(P_cnt == exp_P, "page cache P_cnt=", P_cnt, " disagrees with M_len=", M_len, ", page_size=", page_size);

    // Exhaustive C++ validation of every input tensor & cache compatibility (closes Astra M5!)
    check_cuda_tensor(q, "q", dev, torch::kFloat32, {B, K_h, Q_len, D});
    check_cuda_tensor(k, "k", dev, torch::kFloat32, {B, K_h, M_len, D});
    check_cuda_tensor(v, "v", dev, torch::kFloat32, {B, K_h, M_len, D});
    check_cuda_tensor(tau, "tau", dev, torch::kFloat32, {K_h});
    check_cuda_tensor(null_logit, "null_logit", dev, torch::kFloat32, {K_h});
    check_cuda_tensor(q_doc, "q_doc", dev, torch::kInt64, {B, Q_len});
    check_cuda_tensor(q_ev, "q_ev", dev, torch::kInt64, {B, Q_len});
    check_cuda_tensor(m_doc, "m_doc", dev, torch::kInt64, {B, M_len});
    check_cuda_tensor(m_ev, "m_ev", dev, torch::kInt64, {B, M_len});
    check_cuda_tensor(m_val, "m_val", dev, torch::kUInt8, {B, M_len});
    check_cuda_tensor(k_bar, "k_bar", dev, torch::kFloat32, {B, K_h, P_cnt, D});
    check_cuda_tensor(k_lo, "k_lo", dev, torch::kFloat32, {B, K_h, P_cnt, D});
    check_cuda_tensor(k_hi, "k_hi", dev, torch::kFloat32, {B, K_h, P_cnt, D});
    check_cuda_tensor(v_sum, "v_sum", dev, torch::kFloat32, {B, K_h, P_cnt, D});
    check_cuda_tensor(r_ball, "r_ball", dev, torch::kFloat32, {B, K_h, P_cnt});
    check_cuda_tensor(k_err, "k_err", dev, torch::kFloat32, {B, K_h, P_cnt});
    check_cuda_tensor(p_doc, "p_doc", dev, torch::kInt64, {B, P_cnt});
    check_cuda_tensor(p_ev_min, "p_ev_min", dev, torch::kInt64, {B, P_cnt});
    check_cuda_tensor(p_ev_max, "p_ev_max", dev, torch::kInt64, {B, P_cnt});
    check_cuda_tensor(p_cnt, "p_cnt", dev, torch::kInt32, {B, P_cnt});
    TORCH_CHECK(p_meta.is_cpu() && p_meta.is_contiguous() && p_meta.scalar_type() == torch::kInt64 &&
                p_meta.dim() == 1 && p_meta.size(0) == 6,
                "p_meta must be a contiguous CPU int64 tensor of shape [6]");
    const int64_t* mp = p_meta.data_ptr<int64_t>();
    TORCH_CHECK(mp[0] == B && mp[1] == K_h && mp[2] == M_len && mp[3] == D && mp[4] == P_cnt && mp[5] == page_size,
                "page cache metadata mismatch: built with (B=", mp[0], ", K=", mp[1], ", M=", mp[2],
                ", D=", mp[3], ", P=", mp[4], ", page_size=", mp[5], ") but queried with (",
                B, ", ", K_h, ", ", M_len, ", ", D, ", ", P_cnt, ", ", page_size, ")");

    auto y_out = torch::zeros_like(q);
    auto cert_out = torch::zeros({B, K_h, Q_len}, q.options());
    auto of_out = torch::zeros({B, K_h, Q_len}, q.options());
    if (B == 0 || K_h == 0 || Q_len == 0 || P_cnt == 0) {
        return {y_out, cert_out, of_out};
    }
    auto stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
    dim3 grid(B * K_h, Q_len);
    if (D == 64) {
        semantic_paged_query_v41_kernel<64><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
            tau.data_ptr<float>(), null_logit.data_ptr<float>(),
            q_doc.data_ptr<int64_t>(), q_ev.data_ptr<int64_t>(),
            m_doc.data_ptr<int64_t>(), m_ev.data_ptr<int64_t>(), m_val.data_ptr<uint8_t>(),
            k_bar.data_ptr<float>(), k_lo.data_ptr<float>(), k_hi.data_ptr<float>(),
            v_sum.data_ptr<float>(), r_ball.data_ptr<float>(), k_err.data_ptr<float>(),
            p_doc.data_ptr<int64_t>(), p_ev_min.data_ptr<int64_t>(), p_ev_max.data_ptr<int64_t>(), p_cnt.data_ptr<int32_t>(),
            y_out.data_ptr<float>(), cert_out.data_ptr<float>(), of_out.data_ptr<float>(),
            K_h, Q_len, M_len, P_cnt, page_size, open_pages
        );
    } else {
        semantic_paged_query_v41_kernel<32><<<grid, 256, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
            tau.data_ptr<float>(), null_logit.data_ptr<float>(),
            q_doc.data_ptr<int64_t>(), q_ev.data_ptr<int64_t>(),
            m_doc.data_ptr<int64_t>(), m_ev.data_ptr<int64_t>(), m_val.data_ptr<uint8_t>(),
            k_bar.data_ptr<float>(), k_lo.data_ptr<float>(), k_hi.data_ptr<float>(),
            v_sum.data_ptr<float>(), r_ball.data_ptr<float>(), k_err.data_ptr<float>(),
            p_doc.data_ptr<int64_t>(), p_ev_min.data_ptr<int64_t>(), p_ev_max.data_ptr<int64_t>(), p_cnt.data_ptr<int32_t>(),
            y_out.data_ptr<float>(), cert_out.data_ptr<float>(), of_out.data_ptr<float>(),
            K_h, Q_len, M_len, P_cnt, page_size, open_pages
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y_out, cert_out, of_out};
}
"""

_V41_SEM_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> mk_semantic_flash_v41_fwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor tau, torch::Tensor null_logit,
    torch::Tensor q_doc, torch::Tensor q_ev,
    torch::Tensor m_doc, torch::Tensor m_ev, torch::Tensor m_val);
std::vector<torch::Tensor> mk_semantic_flash_v41_bwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor out, torch::Tensor lse, torch::Tensor d_out,
    torch::Tensor tau, torch::Tensor null_logit,
    torch::Tensor q_doc, torch::Tensor q_ev,
    torch::Tensor m_doc, torch::Tensor m_ev, torch::Tensor m_val);
std::vector<torch::Tensor> mk_semantic_paged_build_v41(
    torch::Tensor k, torch::Tensor v,
    torch::Tensor m_doc, torch::Tensor m_ev, torch::Tensor m_val, int page_size);
std::vector<torch::Tensor> mk_semantic_paged_query_v41(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor tau, torch::Tensor null_logit,
    torch::Tensor q_doc, torch::Tensor q_ev,
    torch::Tensor m_doc, torch::Tensor m_ev, torch::Tensor m_val,
    torch::Tensor k_bar, torch::Tensor k_lo, torch::Tensor k_hi,
    torch::Tensor v_sum, torch::Tensor r_ball, torch::Tensor k_err,
    torch::Tensor p_doc, torch::Tensor p_ev_min, torch::Tensor p_ev_max, torch::Tensor p_cnt,
    torch::Tensor p_meta,
    int page_size, int open_pages);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mk_semantic_flash_v41_fwd", &mk_semantic_flash_v41_fwd);
    m.def("mk_semantic_flash_v41_bwd", &mk_semantic_flash_v41_bwd);
    m.def("mk_semantic_paged_build_v41", &mk_semantic_paged_build_v41);
    m.def("mk_semantic_paged_query_v41", &mk_semantic_paged_query_v41);
}
"""

_V41_SEM_CACHE: dict[tuple, object] = {}


def _get_v41_sem_ext(device: torch.device | None = None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Chord v6.6 Megakernel V4.1 Semantic Engine")
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    cap = torch.cuda.get_device_capability(dev)
    key = (dev.index, cap)
    if key in _V41_SEM_CACHE:
        return _V41_SEM_CACHE[key]
    src_hash = hashlib.sha256((_V41_SEM_CUDA_SRC + _V41_SEM_CPP_SRC).encode("utf-8")).hexdigest()[:12]
    name = f"chord_v66_sem_v41_sm{cap[0]}{cap[1]}_{src_hash}"
    build_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions")) / name
    build_dir.mkdir(parents=True, exist_ok=True)
    ext = load_inline(
        name=name,
        cpp_sources=[_V41_SEM_CPP_SRC],
        cuda_sources=[_V41_SEM_CUDA_SRC],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "--expt-relaxed-constexpr",
            f"-gencode=arch=compute_{cap[0]}{cap[1]},code=sm_{cap[0]}{cap[1]}",
        ],
        build_directory=str(build_dir),
        verbose=False,
    )
    _V41_SEM_CACHE[key] = ext
    return ext


class _MkSemanticFlashV41Fn(torch.autograd.Function):
    """Fused WMMA SRAM Flash Semantic Dense Retrieval autograd wrapper (ZERO [B, Q, M] mask!)."""

    @staticmethod
    def forward(ctx, q_bkqd, k_bkmd, v_bkmd, tau_k, null_k, q_doc, q_ev, m_doc, m_ev, m_val):
        q_c = q_bkqd.detach().float().contiguous()
        k_c = k_bkmd.detach().float().contiguous()
        v_c = v_bkmd.detach().float().contiguous()
        t_c = tau_k.detach().float().contiguous()
        n_c = null_k.detach().float().contiguous()
        qd_c = q_doc.detach().to(torch.int64).contiguous()
        qe_c = q_ev.detach().to(torch.int64).contiguous()
        md_c = m_doc.detach().to(torch.int64).contiguous()
        me_c = m_ev.detach().to(torch.int64).contiguous()
        mv_c = m_val.detach().ne(0).to(torch.uint8).contiguous()
        ext = _get_v41_sem_ext(q_c.device)
        out, lse = ext.mk_semantic_flash_v41_fwd(q_c, k_c, v_c, t_c, n_c, qd_c, qe_c, md_c, me_c, mv_c)
        ctx.save_for_backward(q_c, k_c, v_c, out, lse, t_c, n_c, qd_c, qe_c, md_c, me_c, mv_c)
        return out

    @staticmethod
    def backward(ctx, d_out):
        if d_out is None:
            return (None,) * 10
        q_c, k_c, v_c, out, lse, t_c, n_c, qd_c, qe_c, md_c, me_c, mv_c = ctx.saved_tensors
        do_c = d_out.detach().float().contiguous()
        ext = _get_v41_sem_ext(q_c.device)
        dq, dk, dv, dtau, dnull = ext.mk_semantic_flash_v41_bwd(
            q_c, k_c, v_c, out, lse, do_c, t_c, n_c, qd_c, qe_c, md_c, me_c, mv_c
        )
        return (
            dq if ctx.needs_input_grad[0] else None,
            dk if ctx.needs_input_grad[1] else None,
            dv if ctx.needs_input_grad[2] else None,
            dtau if ctx.needs_input_grad[3] else None,
            dnull if ctx.needs_input_grad[4] else None,
            None, None, None, None, None,
        )


def mk_semantic_flash_v41(
    q_bkqd: torch.Tensor,
    k_bkmd: torch.Tensor,
    v_bkmd: torch.Tensor,
    tau_k: torch.Tensor,
    null_k: torch.Tensor,
    q_doc: torch.Tensor,
    q_ev: torch.Tensor,
    m_doc: torch.Tensor,
    m_ev: torch.Tensor,
    m_val: torch.Tensor,
) -> torch.Tensor:
    return _MkSemanticFlashV41Fn.apply(
        q_bkqd, k_bkmd, v_bkmd, tau_k, null_k, q_doc, q_ev, m_doc, m_ev, m_val
    )


def mk_semantic_paged_build_v41(
    k_bkmd: torch.Tensor,
    v_bkmd: torch.Tensor,
    m_doc: torch.Tensor,
    m_ev: torch.Tensor,
    m_val: torch.Tensor,
    page_size: int = 16,
) -> tuple[torch.Tensor, ...]:
    ext = _get_v41_sem_ext(k_bkmd.device)
    return tuple(ext.mk_semantic_paged_build_v41(
        k_bkmd.detach().float().contiguous(),
        v_bkmd.detach().float().contiguous(),
        m_doc.detach().to(torch.int64).contiguous(),
        m_ev.detach().to(torch.int64).contiguous(),
        m_val.detach().ne(0).to(torch.uint8).contiguous(),
        int(page_size),
    ))


def mk_semantic_paged_query_v41(
    q_bkqd: torch.Tensor,
    k_bkmd: torch.Tensor,
    v_bkmd: torch.Tensor,
    tau_k: torch.Tensor,
    null_k: torch.Tensor,
    q_doc: torch.Tensor,
    q_ev: torch.Tensor,
    m_doc: torch.Tensor,
    m_ev: torch.Tensor,
    m_val: torch.Tensor,
    page_cache: tuple[torch.Tensor, ...],
    page_size: int = 16,
    open_pages: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(page_cache) != 11:
        raise ValueError(f"Expected 11-tensor page_cache from mk_semantic_paged_build_v41, got {len(page_cache)}")
    k_bar, k_lo, k_hi, v_sum, r_ball, k_err, p_doc, p_ev_min, p_ev_max, p_cnt, p_meta = page_cache
    ext = _get_v41_sem_ext(q_bkqd.device)
    y_out, cert_out, of_out = ext.mk_semantic_paged_query_v41(
        q_bkqd.detach().float().contiguous(),
        k_bkmd.detach().float().contiguous(),
        v_bkmd.detach().float().contiguous(),
        tau_k.detach().float().contiguous(),
        null_k.detach().float().contiguous(),
        q_doc.detach().to(torch.int64).contiguous(),
        q_ev.detach().to(torch.int64).contiguous(),
        m_doc.detach().to(torch.int64).contiguous(),
        m_ev.detach().to(torch.int64).contiguous(),
        m_val.detach().ne(0).to(torch.uint8).contiguous(),
        k_bar, k_lo, k_hi, v_sum, r_ball, k_err, p_doc, p_ev_min, p_ev_max, p_cnt, p_meta,
        int(page_size),
        int(open_pages),
    )
    return y_out, cert_out, of_out


def _cluster_group_into_pages(
    kf_group: torch.Tensor,
    g_idx: torch.Tensor,
    page_size: int,
    n_iters: int = 4,
    sim_threshold: float = 0.75,
) -> list[int]:
    """Deterministic zero-bleed cluster-aligned spherical k-means into page_size-aligned buckets.

    Separates high-dimensional clusters in R^(K*D) (unlike 1D PCA sorting, which collapses orthogonal
    clusters onto overlapping 1D intervals) and pads each natural cluster's final partial page with
    `-1` (`valid = False`) sentinel slots so unrelated clusters NEVER mix into the same page!
    Caps `max_k = max(1, (n + 2 * page_size - 1) // (2 * page_size))` so worst-case padding stays <= 1.5x.
    """
    n = int(kf_group.shape[0])
    if n == 0:
        return []
    g_list = g_idx.detach().cpu().tolist()
    if n <= page_size:
        out = list(g_list)
        rem = len(out) % page_size
        if rem != 0:
            out.extend([-1] * (page_size - rem))
        return out

    kn = kf_group.float()
    kn = kn / kn.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    # Deterministic farthest-point seeding stopping once every point is within sim_threshold of a seed
    max_k = max(1, (n + 2 * page_size - 1) // (2 * page_size))
    centroids = [kn[0]]
    max_sim = torch.matmul(kn, kn[0])  # [n]
    while len(centroids) < max_k and float(max_sim.min().item()) < sim_threshold:
        next_idx = int(torch.argmin(max_sim).item())
        centroids.append(kn[next_idx])
        max_sim = torch.maximum(max_sim, torch.matmul(kn, kn[next_idx]))
    c_mat = torch.stack(centroids, dim=0)  # [K_cl, K*D]

    # Lloyd spherical k-means updates
    for _ in range(max(1, int(n_iters))):
        sim = torch.matmul(kn, c_mat.transpose(0, 1))  # [n, K_cl]
        assign = sim.argmax(dim=1)
        new_c = torch.zeros_like(c_mat)
        new_c.index_add_(0, assign, kn)
        norms = new_c.norm(dim=-1, keepdim=True)
        non_empty = (norms.squeeze(-1) > 1e-12)
        c_mat = torch.where(non_empty.unsqueeze(-1), new_c / norms.clamp_min(1e-12), c_mat)

    sim = torch.matmul(kn, c_mat.transpose(0, 1))
    assign_cpu = sim.argmax(dim=1).detach().cpu().tolist()
    buckets: list[list[int]] = [[] for _ in range(c_mat.shape[0])]
    for local_i, c_id in enumerate(assign_cpu):
        buckets[c_id].append(g_list[local_i])

    slots: list[int] = []
    for bkt in buckets:
        if not bkt:
            continue
        slots.extend(bkt)
        rem = len(bkt) % page_size
        if rem != 0:
            slots.extend([-1] * (page_size - rem))
    return slots


def cluster_memory_pages_by_key(
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    m_doc: torch.Tensor,
    m_ev: torch.Tensor,
    m_val: torch.Tensor,
    page_size: int = 16,
    *,
    causal_chunk_size: int | None = None,
    causal_finalized_until: int | None = None,
    q_ev: torch.Tensor | None = None,
    kmeans_iters: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Key-space page clustering preserving exact dense retrieval, causal isolation, & doc page stability (closes Astra C1!).

    - Every `(doc_id, completed_epoch)` cluster and every doc's active causal tail is **padded with
      `valid = False` slots to an exact multiple of `page_size`** so documents, epochs, and distinct
      semantic clusters NEVER share a physical page, and changing one document's record count NEVER
      shifts another document's page boundaries or memberships!
    - **Completed memory mode (`causal_chunk_size is None` and `causal_finalized_until is None` and `q_ev is None`):**
      For frozen/completed memory banks (e.g., `FineEvidenceMemory` image patches or completed prefill
      KV cache where all queries follow all memory records). Independently clusters each `(batch, doc)`
      via zero-bleed spherical k-means over all valid records of that document.
    - **Causal streaming / chunked mode (`causal_chunk_size is not None` or `causal_finalized_until is not None` or `q_ev is not None`):**
      Requires an explicit finalized watermark (`causal_finalized_until` or `q_ev`; passing `causal_chunk_size`
      without either raises `ValueError` so incomplete epochs can NEVER silently leak future keys).
      Completed epochs strictly before `frozen_cutoff` are frozen and clustered independently per
      `(batch, doc, epoch)`. All active/future records with `m_ev >= frozen_cutoff` stay in **strict
      chronological arrival order** `(m_ev, orig_idx)` per document with ZERO dependence on future keys!
    """
    if int(page_size) < 1:
        raise ValueError(f"page_size must be >= 1, got {page_size}")
    psz = int(page_size)
    b, m_len, k_r, d_m = k_mem.shape
    if causal_chunk_size is not None and int(causal_chunk_size) < 1:
        raise ValueError(f"causal_chunk_size must be >= 1, got {causal_chunk_size}")
    if causal_chunk_size is not None and causal_finalized_until is None and q_ev is None:
        raise ValueError(
            "causal_chunk_size requires either causal_finalized_until or q_ev so incomplete epochs "
            "are kept strictly chronological and never depend on future keys."
        )

    causal_mode = (causal_chunk_size is not None) or (causal_finalized_until is not None) or (q_ev is not None)
    frozen_cutoff: int | None = None
    if causal_mode:
        if causal_finalized_until is not None:
            raw_cut = int(causal_finalized_until)
            # Clamp to q_ev when both watermarks are supplied so future keys can NEVER enter finalized epochs (closes Astra C1-R3!)
            if q_ev is not None and q_ev.numel() > 0:
                raw_cut = min(raw_cut, int(q_ev.min().item()) + 1)
        else:
            assert q_ev is not None
            raw_cut = int(q_ev.min().item()) + 1 if q_ev.numel() > 0 else 0
        if causal_chunk_size is not None:
            csz = int(causal_chunk_size)
            frozen_cutoff = (raw_cut // csz) * csz
        else:
            frozen_cutoff = raw_cut

    device = k_mem.device
    kf_all = k_mem.float().reshape(b, m_len, k_r * d_m)  # [B, M, K*D]
    val_b = m_val.bool()

    # Build per-batch slot index list (-1 denotes valid=False page-alignment sentinel)
    batch_slots: list[list[int]] = []
    max_len = 0
    for bi in range(b):
        doc_row = m_doc[bi]
        ev_row = m_ev[bi]
        val_row = val_b[bi]
        valid_idx = val_row.nonzero(as_tuple=False).squeeze(1)

        slots: list[int] = []
        if valid_idx.numel() > 0:
            v_docs = doc_row[valid_idx]
            uniq_docs = torch.unique(v_docs, sorted=True)
            for dv in uniq_docs:
                d_idx = valid_idx[v_docs == dv]
                if not causal_mode:
                    slots.extend(_cluster_group_into_pages(kf_all[bi, d_idx], d_idx, psz, n_iters=kmeans_iters))
                else:
                    assert frozen_cutoff is not None
                    d_ev = ev_row[d_idx]
                    frozen_mask = (d_ev < frozen_cutoff)
                    f_idx = d_idx[frozen_mask]
                    a_idx = d_idx[~frozen_mask]

                    # 1. Completed frozen epochs strictly before frozen_cutoff (each page-aligned & immutable!)
                    if f_idx.numel() > 0:
                        if causal_chunk_size is not None:
                            csz = int(causal_chunk_size)
                            f_ep = torch.div(ev_row[f_idx], csz, rounding_mode="floor")
                            uniq_ep = torch.unique(f_ep, sorted=True)
                            for epv in uniq_ep:
                                e_idx = f_idx[f_ep == epv]
                                slots.extend(_cluster_group_into_pages(kf_all[bi, e_idx], e_idx, psz, n_iters=kmeans_iters))
                        else:
                            slots.extend(_cluster_group_into_pages(kf_all[bi, f_idx], f_idx, psz, n_iters=kmeans_iters))

                    # 2. Active/future records (ev >= frozen_cutoff): STRICT chronological arrival order!
                    if a_idx.numel() > 0:
                        a_ev = ev_row[a_idx]
                        chr_ord = torch.argsort(a_ev, stable=True)
                        ordered = a_idx[chr_ord].detach().cpu().tolist()
                        slots.extend(ordered)
                        rem = len(ordered) % psz
                        if rem != 0:
                            slots.extend([-1] * (psz - rem))

        batch_slots.append(slots)
        if len(slots) > max_len:
            max_len = len(slots)

    # Guarantee non-empty / page_size-aligned output tensor preserving exact batch shape [B, M_out, K_r, D]
    m_out = max(psz, ((max_len + psz - 1) // psz) * psz) if max_len > 0 else m_len
    k_out = torch.zeros((b, m_out, k_r, d_m), device=device, dtype=k_mem.dtype)
    v_out = torch.zeros((b, m_out, k_r, d_m), device=device, dtype=v_mem.dtype)
    d_out = torch.zeros((b, m_out), device=device, dtype=m_doc.dtype)
    e_out = torch.zeros((b, m_out), device=device, dtype=m_ev.dtype)
    val_out = torch.zeros((b, m_out), device=device, dtype=torch.bool)

    for bi, slots in enumerate(batch_slots):
        if not slots:
            continue
        dst_pos = [pos for pos, src in enumerate(slots) if src >= 0]
        src_pos = [src for src in slots if src >= 0]
        if dst_pos:
            dst_t = torch.tensor(dst_pos, device=device, dtype=torch.long)
            src_t = torch.tensor(src_pos, device=device, dtype=torch.long)
            k_out[bi, dst_t] = k_mem[bi, src_t]
            v_out[bi, dst_t] = v_mem[bi, src_t]
            d_out[bi, dst_t] = m_doc[bi, src_t]
            e_out[bi, dst_t] = m_ev[bi, src_t]
            val_out[bi, dst_t] = True

    return (
        k_out.contiguous(),
        v_out.contiguous(),
        d_out.contiguous(),
        e_out.contiguous(),
        val_out.to(m_val.dtype).contiguous(),
    )


def _self_test() -> dict:
    import argparse
    import json
    import sys

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for cuda_chord_v66_semantic_v41.py --self-test")
    v66_dir = Path(__file__).resolve().parent
    for d in (v66_dir, v66_dir.parent / "v6_5_colab", v66_dir.parent / "v6_4_colab", v66_dir.parent / "v6_1_colab"):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    import models_chord_v66 as v66

    device = torch.device("cuda")
    torch.manual_seed(2026)
    report: dict = {"device": torch.cuda.get_device_name(device)}

    # 1. WMMA Flash Semantic fwd + bwd parity vs exact FP64 retrieve_dense (D in {32, 64}, odd Q/M, multi-doc, GradScaler!)
    max_fwd_err = 0.0
    max_grad_err = 0.0
    for d_m in (32, 64):
        b, k_r, q_len, m_len = 2, 4, 37, 71
        head = v66.SemanticEvidenceHeadV66(rail_dim=128, k_reads=k_r, d_mem=d_m).to(device)
        with torch.no_grad():
            head.log_tau.uniform_(0.2, 1.4)
            head.null_logit.uniform_(-1.0, 0.5)
        q_raw = torch.randn((b, q_len, k_r, d_m), device=device, dtype=torch.float32)
        k_raw = torch.randn((b, m_len, k_r, d_m), device=device, dtype=torch.float32)
        v_raw = torch.randn((b, m_len, k_r, d_m), device=device, dtype=torch.float32)
        q_n = v66._safe_l2_normalize(q_raw).detach()
        k_n = v66._safe_l2_normalize(k_raw).detach()
        v_n = v66._safe_soft_ball(v_raw).detach()

        q_doc = torch.zeros((b, q_len), dtype=torch.int64, device=device)
        q_doc[0, 19:] = 1
        q_doc[1, 11:25] = 1
        q_doc[1, 25:] = 2
        q_ev = torch.arange(q_len, dtype=torch.int64, device=device).unsqueeze(0).expand(b, q_len) + 5
        m_doc = torch.zeros((b, m_len), dtype=torch.int64, device=device)
        m_doc[0, 33:] = 1
        m_doc[1, 20:45] = 1
        m_doc[1, 45:] = 2
        m_ev = torch.arange(m_len, dtype=torch.int64, device=device).unsqueeze(0).expand(b, m_len)
        m_ev[0, :8] = 3  # shared completed image event
        m_val = (torch.rand((b, m_len), device=device) > 0.15)
        vis_mask = m_val.unsqueeze(1) & (m_doc.unsqueeze(1) == q_doc.unsqueeze(2)) & (m_ev.unsqueeze(1) <= q_ev.unsqueeze(2))

        for g_scale in (1.0, 65536.0, 1e-6):
            q_r = q_n.clone().requires_grad_(True)
            k_r_t = k_n.clone().requires_grad_(True)
            v_r = v_n.clone().requires_grad_(True)
            head.zero_grad(set_to_none=True)
            out_ref, _ = head.retrieve_dense(q_r, k_r_t, v_r, vis_mask, need_weights=False)
            d_o = torch.randn_like(out_ref) * g_scale
            (out_ref * d_o).sum().backward()
            g_ref = (
                q_r.grad.detach().clone(),
                k_r_t.grad.detach().clone(),
                v_r.grad.detach().clone(),
                head.log_tau.grad.detach().clone(),
                head.null_logit.grad.detach().clone(),
            )

            q_f = q_n.permute(0, 2, 1, 3).contiguous().clone().requires_grad_(True)
            k_f = k_n.permute(0, 2, 1, 3).contiguous().clone().requires_grad_(True)
            v_f = v_n.permute(0, 2, 1, 3).contiguous().clone().requires_grad_(True)
            head.zero_grad(set_to_none=True)
            tau_k = head.log_tau.float().clamp(-4.0, 4.0).exp()
            null_k = head.null_logit.float().clamp(-10.0, 10.0)
            out_fl = mk_semantic_flash_v41(q_f, k_f, v_f, tau_k, null_k, q_doc, q_ev, m_doc, m_ev, m_val)
            out_fl_bqkd = out_fl.permute(0, 2, 1, 3)
            (out_fl_bqkd * d_o).sum().backward()
            g_fl = (
                q_f.grad.permute(0, 2, 1, 3),
                k_f.grad.permute(0, 2, 1, 3),
                v_f.grad.permute(0, 2, 1, 3),
                head.log_tau.grad,
                head.null_logit.grad,
            )
            f_err = float((out_fl_bqkd - out_ref).abs().max().item())
            max_fwd_err = max(max_fwd_err, f_err)
            assert f_err < 3e-3, f"Flash fwd err D={d_m} scale={g_scale}: {f_err}"
            for nm, ga, gb in zip(("dq", "dk", "dv", "dlog_tau", "dnull"), g_ref, g_fl):
                assert torch.isfinite(gb).all(), f"Nonfinite {nm} at D={d_m}, scale={g_scale}"
                scale_ref = max(float(ga.abs().max().item()), g_scale * 1e-3)
                rel = float((gb - ga).abs().max().item()) / scale_ref
                max_grad_err = max(max_grad_err, rel)
                torch.testing.assert_close(
                    gb, ga, atol=5e-3 * g_scale, rtol=1e-2,
                    msg=f"Flash bwd {nm} mismatch D={d_m} scale={g_scale}: max_rel_to_peak={rel}",
                )

    # 2. Certified GPU Paged Retrieval vs exact FP64 dense & eager retrieve_paged (D in {32, 64}, k_open in {0, 2, 4, 8, 12}, clustered vs sequential!)
    max_paged_vs_eager = 0.0
    cert_valid_all = True
    cluster_cert_seq = 0.0
    cluster_cert_cl = 0.0
    for d_m in (32, 64):
        b, k_r, q_len, m_len = 2, 4, 19, 205
        head = v66.SemanticEvidenceHeadV66(rail_dim=128, k_reads=k_r, d_mem=d_m).to(device)
        with torch.no_grad():
            head.log_tau.fill_(math.log(4.0))
            head.null_logit.fill_(0.0)
        # Build clustered keys (4 semantic clusters) so clustering measurably tightens certificates!
        centers = v66._safe_l2_normalize(torch.randn((b, 4, k_r, d_m), device=device))
        cid = torch.randint(0, 4, (b, m_len), device=device)
        k_n = v66._safe_l2_normalize(
            centers.gather(1, cid.unsqueeze(-1).unsqueeze(-1).expand(b, m_len, k_r, d_m))
            + 0.15 * torch.randn((b, m_len, k_r, d_m), device=device)
        )
        q_n = v66._safe_l2_normalize(
            centers[:, :1].expand(b, q_len, k_r, d_m) + 0.25 * torch.randn((b, q_len, k_r, d_m), device=device)
        )
        v_n = v66._safe_soft_ball(torch.randn((b, m_len, k_r, d_m), device=device))
        q_doc = torch.zeros((b, q_len), dtype=torch.int64, device=device)
        q_doc[1, 10:] = 1
        q_ev = torch.full((b, q_len), m_len - 1, dtype=torch.int64, device=device)
        q_ev[:, :5] = 73  # force partial boundary page!
        m_doc = torch.zeros((b, m_len), dtype=torch.int64, device=device)
        m_doc[1, 100:] = 1
        m_ev = torch.arange(m_len, dtype=torch.int64, device=device).unsqueeze(0).expand(b, m_len)
        m_val = torch.ones((b, m_len), dtype=torch.bool, device=device)
        m_val[0, 17] = False
        vis_mask = m_val.unsqueeze(1) & (m_doc.unsqueeze(1) == q_doc.unsqueeze(2)) & (m_ev.unsqueeze(1) <= q_ev.unsqueeze(2))

        with torch.no_grad():
            y_dense, _ = head.retrieve_dense(q_n, k_n, v_n, vis_mask, need_weights=False)
            tau_k = head.log_tau.float().clamp(-4.0, 4.0).exp()
            null_k = head.null_logit.float().clamp(-10.0, 10.0)
            q_bkqd = q_n.permute(0, 2, 1, 3).contiguous()
            k_bkmd = k_n.permute(0, 2, 1, 3).contiguous()
            v_bkmd = v_n.permute(0, 2, 1, 3).contiguous()

            cache = mk_semantic_paged_build_v41(k_bkmd, v_bkmd, m_doc, m_ev, m_val, page_size=16)
            for k_op in (0, 2, 4, 8, 12):
                y_pg_cu, cert_cu, _ = mk_semantic_paged_query_v41(
                    q_bkqd, k_bkmd, v_bkmd, tau_k, null_k, q_doc, q_ev, m_doc, m_ev, m_val,
                    cache, page_size=16, open_pages=k_op,
                )
                y_pg_cu_bqkd = y_pg_cu.permute(0, 2, 1, 3)
                y_pg_ref, info_ref = head.retrieve_paged(q_n, k_n, v_n, vis_mask, page_size=16, open_pages=k_op)
                diff_eager = float((y_pg_cu_bqkd - y_pg_ref).abs().max().item())
                max_paged_vs_eager = max(max_paged_vs_eager, diff_eager)
                assert diff_eager < 1e-3, f"Paged CUDA vs eager diff D={d_m} k_op={k_op}: {diff_eager}"
                act_l2 = (y_pg_cu_bqkd - y_dense).float().norm(dim=-1).permute(0, 2, 1)  # [B, K, Q]
                if not bool((act_l2 <= cert_cu).all().item()):
                    cert_valid_all = False
                    raise AssertionError(f"Certificate violated at D={d_m} k_op={k_op}: max(act-cert)={(act_l2 - cert_cu).max().item()}")
                if d_m == 64 and k_op == 4:
                    cluster_cert_seq = float(cert_cu.mean().item())

            # Test key-space page clustering: exact dense invariance + tighter certificate!
            if d_m == 64:
                kc, vc, dc, ec, valc = cluster_memory_pages_by_key(k_n, v_n, m_doc, m_ev, m_val, page_size=16)
                vis_c = valc.unsqueeze(1) & (dc.unsqueeze(1) == q_doc.unsqueeze(2)) & (ec.unsqueeze(1) <= q_ev.unsqueeze(2))
                y_dense_c, _ = head.retrieve_dense(q_n, kc, vc, vis_c, need_weights=False)
                assert float((y_dense_c - y_dense).abs().max().item()) < 1e-5, "Clustering altered dense retrieval!"
                cache_c = mk_semantic_paged_build_v41(
                    kc.permute(0, 2, 1, 3).contiguous(), vc.permute(0, 2, 1, 3).contiguous(), dc, ec, valc, page_size=16
                )
                y_pg_cl, cert_cl, _ = mk_semantic_paged_query_v41(
                    q_bkqd, kc.permute(0, 2, 1, 3).contiguous(), vc.permute(0, 2, 1, 3).contiguous(),
                    tau_k, null_k, q_doc, q_ev, dc, ec, valc, cache_c, page_size=16, open_pages=4,
                )
                act_cl = (y_pg_cl.permute(0, 2, 1, 3) - y_dense).float().norm(dim=-1).permute(0, 2, 1)
                assert bool((act_cl <= cert_cl).all().item()), "Clustered certificate violated!"
                cluster_cert_cl = float(cert_cl.mean().item())

                # Astra C1 regression 1: missing watermark with causal_chunk_size MUST raise ValueError!
                try:
                    cluster_memory_pages_by_key(k_n, v_n, m_doc, m_ev, m_val, page_size=16, causal_chunk_size=64)
                    raise AssertionError("Astra C1: causal_chunk_size without watermark must raise ValueError")
                except ValueError:
                    pass

                # Astra C1 regression 2: interior query (q_ev=95, chunk=128) & multi-epoch interior (q_ev=150, chunk=64)
                # with UNOPENED visible pages (open_pages=2) MUST be 0.0 invariant to future perturbations!
                m_doc_0 = torch.zeros((b, m_len), dtype=torch.int64, device=device)
                for csz_t, qev_t in ((128, 95), (64, 150)):
                    k_fut = k_n.clone()
                    k_fut[:, qev_t + 1:, :, :] = v66._safe_l2_normalize(torch.randn_like(k_fut[:, qev_t + 1:, :, :]))
                    v_fut = v_n.clone()
                    v_fut[:, qev_t + 1:, :, :] = v66._safe_soft_ball(torch.randn_like(v_fut[:, qev_t + 1:, :, :]))
                    q_int_ev = torch.full((b, q_len), qev_t, dtype=torch.int64, device=device)
                    q_int_doc = torch.zeros((b, q_len), dtype=torch.int64, device=device)
                    ka_c, va_c, da_c, ea_c, ma_c = cluster_memory_pages_by_key(
                        k_n, v_n, m_doc_0, m_ev, m_val, page_size=16, causal_chunk_size=csz_t, q_ev=q_int_ev
                    )
                    kb_c, vb_c, db_c, eb_c, mb_c = cluster_memory_pages_by_key(
                        k_fut, v_fut, m_doc_0, m_ev, m_val, page_size=16, causal_chunk_size=csz_t, q_ev=q_int_ev
                    )
                    ca_c = mk_semantic_paged_build_v41(ka_c.permute(0, 2, 1, 3).contiguous(), va_c.permute(0, 2, 1, 3).contiguous(), da_c, ea_c, ma_c, page_size=16)
                    cb_c = mk_semantic_paged_build_v41(kb_c.permute(0, 2, 1, 3).contiguous(), vb_c.permute(0, 2, 1, 3).contiguous(), db_c, eb_c, mb_c, page_size=16)
                    ya_p, ca_cert, _ = mk_semantic_paged_query_v41(
                        q_bkqd, ka_c.permute(0, 2, 1, 3).contiguous(), va_c.permute(0, 2, 1, 3).contiguous(),
                        tau_k, null_k, q_int_doc, q_int_ev, da_c, ea_c, ma_c, ca_c, page_size=16, open_pages=2,
                    )
                    yb_p, cb_cert, _ = mk_semantic_paged_query_v41(
                        q_bkqd, kb_c.permute(0, 2, 1, 3).contiguous(), vb_c.permute(0, 2, 1, 3).contiguous(),
                        tau_k, null_k, q_int_doc, q_int_ev, db_c, eb_c, mb_c, cb_c, page_size=16, open_pages=2,
                    )
                    assert float((ya_p - yb_p).abs().max().item()) == 0.0, f"Astra C1: future keys altered interior q_ev={qev_t} (chunk={csz_t})!"
                    assert float((ca_cert - cb_cert).abs().max().item()) == 0.0, f"Astra C1: future keys altered interior cert q_ev={qev_t}!"

                # Astra C1-R3 regression: conflicting watermarks (q_ev=3 with causal_finalized_until=5, chunk=5, 5 records)
                # MUST clamp raw_cut <= min(q_ev)+1 so future record 4 NEVER alters paged output or cert!
                k5_a = torch.zeros((1, 5, k_r, d_m), device=device, dtype=torch.float32)
                k5_a[0, 0, :, 0] = 1.0
                k5_a[0, 1:, :, 1] = 1.0
                k5_b = k5_a.clone()
                k5_b[0, 4, :, 0] = -1.0
                k5_b[0, 4, :, 1] = 0.0
                v5 = torch.zeros((1, 5, k_r, d_m), device=device, dtype=torch.float32)
                v5[0, 0, :, 0] = 0.5
                q5 = torch.zeros((1, k_r, 1, d_m), device=device, dtype=torch.float32)
                q5[0, :, 0, 0] = 1.0
                md5 = torch.zeros((1, 5), dtype=torch.int64, device=device)
                me5 = torch.arange(5, dtype=torch.int64, device=device).unsqueeze(0)
                mv5 = torch.ones((1, 5), dtype=torch.bool, device=device)
                qd5 = torch.zeros((1, 1), dtype=torch.int64, device=device)
                qe5 = torch.full((1, 1), 3, dtype=torch.int64, device=device)
                k5a_c, v5a_c, d5a_c, e5a_c, m5a_c = cluster_memory_pages_by_key(
                    k5_a, v5, md5, me5, mv5, page_size=2, causal_chunk_size=5, causal_finalized_until=5, q_ev=qe5
                )
                k5b_c, v5b_c, d5b_c, e5b_c, m5b_c = cluster_memory_pages_by_key(
                    k5_b, v5, md5, me5, mv5, page_size=2, causal_chunk_size=5, causal_finalized_until=5, q_ev=qe5
                )
                c5a = mk_semantic_paged_build_v41(k5a_c.permute(0, 2, 1, 3).contiguous(), v5a_c.permute(0, 2, 1, 3).contiguous(), d5a_c, e5a_c, m5a_c, page_size=2)
                c5b = mk_semantic_paged_build_v41(k5b_c.permute(0, 2, 1, 3).contiguous(), v5b_c.permute(0, 2, 1, 3).contiguous(), d5b_c, e5b_c, m5b_c, page_size=2)
                y5a, ct5a, _ = mk_semantic_paged_query_v41(
                    q5, k5a_c.permute(0, 2, 1, 3).contiguous(), v5a_c.permute(0, 2, 1, 3).contiguous(),
                    torch.ones((k_r,), device=device), torch.zeros((k_r,), device=device),
                    qd5, qe5, d5a_c, e5a_c, m5a_c, c5a, page_size=2, open_pages=0,
                )
                y5b, ct5b, _ = mk_semantic_paged_query_v41(
                    q5, k5b_c.permute(0, 2, 1, 3).contiguous(), v5b_c.permute(0, 2, 1, 3).contiguous(),
                    torch.ones((k_r,), device=device), torch.zeros((k_r,), device=device),
                    qd5, qe5, d5b_c, e5b_c, m5b_c, c5b, page_size=2, open_pages=0,
                )
                assert float((y5a - y5b).abs().max().item()) == 0.0, "Astra C1-R3: conflicting watermark leaked future key 4!"
                assert float((ct5a - ct5b).abs().max().item()) == 0.0, "Astra C1-R3: conflicting watermark altered cert!"

                # Astra C1 regression 3: cross-doc page-boundary stability (changing doc 0 length MUST NOT alter doc 1 pages!)
                m_doc_ab = torch.zeros((1, 96), dtype=torch.int64, device=device)
                m_doc_ab[0, 40:] = 7
                m_ev_ab = torch.arange(96, dtype=torch.int64, device=device).unsqueeze(0)
                m_val_ab1 = torch.ones((1, 96), dtype=torch.bool, device=device)
                m_val_ab1[0, 17:40] = False  # Doc 0 has 17 valid records -> 2 pages
                m_val_ab2 = torch.ones((1, 96), dtype=torch.bool, device=device)  # Doc 0 has 40 valid records -> 3 pages
                k_ab = v66._safe_l2_normalize(torch.randn((1, 96, k_r, d_m), device=device))
                v_ab = v66._safe_soft_ball(torch.randn((1, 96, k_r, d_m), device=device))
                k1, v1, d1, e1, m1 = cluster_memory_pages_by_key(k_ab, v_ab, m_doc_ab, m_ev_ab, m_val_ab1, page_size=16)
                k2, v2, d2, e2, m2 = cluster_memory_pages_by_key(k_ab, v_ab, m_doc_ab, m_ev_ab, m_val_ab2, page_size=16)
                c1 = mk_semantic_paged_build_v41(k1.permute(0, 2, 1, 3).contiguous(), v1.permute(0, 2, 1, 3).contiguous(), d1, e1, m1, page_size=16)
                c2 = mk_semantic_paged_build_v41(k2.permute(0, 2, 1, 3).contiguous(), v2.permute(0, 2, 1, 3).contiguous(), d2, e2, m2, page_size=16)
                q_d7 = v66._safe_l2_normalize(torch.randn((1, k_r, 4, d_m), device=device))
                qd7_doc = torch.full((1, 4), 7, dtype=torch.int64, device=device)
                qd7_ev = torch.full((1, 4), 95, dtype=torch.int64, device=device)
                y_d7_1, ct_d7_1, _ = mk_semantic_paged_query_v41(
                    q_d7, k1.permute(0, 2, 1, 3).contiguous(), v1.permute(0, 2, 1, 3).contiguous(),
                    tau_k, null_k, qd7_doc, qd7_ev, d1, e1, m1, c1, page_size=16, open_pages=1,
                )
                y_d7_2, ct_d7_2, _ = mk_semantic_paged_query_v41(
                    q_d7, k2.permute(0, 2, 1, 3).contiguous(), v2.permute(0, 2, 1, 3).contiguous(),
                    tau_k, null_k, qd7_doc, qd7_ev, d2, e2, m2, c2, page_size=16, open_pages=1,
                )
                assert float((y_d7_1 - y_d7_2).abs().max().item()) < 1e-6, "Astra C1: doc 0 length change perturbed doc 7 paged output!"
                assert float((ct_d7_1 - ct_d7_2).abs().max().item()) < 1e-6, "Astra C1: doc 0 length change perturbed doc 7 cert!"

                # Astra H2 regression: subnormal & cancellation centroid counterexamples (full & partial pages!)
                # k1 = (-2^-149, 1, 0...), k2 = (0, -1, 0...) -> exact centroid (-2^-150, 0) rounds to 0.0f in FP32!
                sub_min = float(torch.ldexp(torch.tensor(1.0), torch.tensor(-149)).item())
                k_h2 = torch.zeros((1, k_r, 2, d_m), device=device, dtype=torch.float32)
                k_h2[0, :, 0, 0] = -sub_min
                k_h2[0, :, 0, 1] = 1.0
                k_h2[0, :, 1, 1] = -1.0
                v_h2 = torch.zeros((1, k_r, 2, d_m), device=device, dtype=torch.float32)
                v_h2[0, :, 0, 0] = 0.5
                v_h2[0, :, 1, 0] = -0.5
                q_h2 = torch.zeros((1, k_r, 1, d_m), device=device, dtype=torch.float32)
                q_h2[0, :, 0, 0] = 1.0
                md_h2 = torch.zeros((1, 2), dtype=torch.int64, device=device)
                me_h2 = torch.tensor([[0, 1]], dtype=torch.int64, device=device)
                mv_h2 = torch.ones((1, 2), dtype=torch.bool, device=device)
                c_h2 = mk_semantic_paged_build_v41(k_h2, v_h2, md_h2, me_h2, mv_h2, page_size=2)
                # K_ERR (cache[5]) MUST be strictly positive >= 2^-150 even though K_BAR rounded to exact 0.0f!
                assert float(c_h2[0].abs().max().item()) == 0.0, "Expected K_BAR to round to exact 0.0f"
                assert float(c_h2[5].min().item()) > 1e-16, f"Astra H2: K_ERR too small under cancellation: {c_h2[5].min().item()}"
                y_h2, cert_h2, _ = mk_semantic_paged_query_v41(
                    q_h2, k_h2, v_h2, torch.ones((k_r,), device=device), torch.full((k_r,), -100.0, device=device),
                    torch.zeros((1, 1), dtype=torch.int64, device=device), torch.ones((1, 1), dtype=torch.int64, device=device),
                    md_h2, me_h2, mv_h2, c_h2, page_size=2, open_pages=0,
                )
                assert torch.isfinite(y_h2).all() and torch.isfinite(cert_h2).all()
                # Also verify pure subnormal without coord-1 cancellation: k1 = (-2^-149, 0...), k2 = (0, 0...)
                k_h2b = torch.zeros((1, k_r, 2, d_m), device=device, dtype=torch.float32)
                k_h2b[0, :, 0, 0] = -sub_min
                c_h2b = mk_semantic_paged_build_v41(k_h2b, v_h2, md_h2, me_h2, mv_h2, page_size=2)
                assert float(c_h2b[5].min().item()) >= sub_min, f"Astra H2 pure subnormal K_ERR must be >= 2^-149, got {c_h2b[5].min().item()}"

                # Astra M5 regression: cache built with M_len=4, page_size=2 MUST FAIL when queried with page_size=3!
                k_m5 = torch.randn((1, k_r, 4, d_m), device=device, dtype=torch.float32)
                v_m5 = torch.randn((1, k_r, 4, d_m), device=device, dtype=torch.float32)
                md_m5 = torch.zeros((1, 4), dtype=torch.int64, device=device)
                me_m5 = torch.arange(4, dtype=torch.int64, device=device).unsqueeze(0)
                mv_m5 = torch.ones((1, 4), dtype=torch.bool, device=device)
                c_m5 = mk_semantic_paged_build_v41(k_m5, v_m5, md_m5, me_m5, mv_m5, page_size=2)
                try:
                    mk_semantic_paged_query_v41(
                        q_h2, k_m5, v_m5, tau_k, null_k,
                        torch.zeros((1, 1), dtype=torch.int64, device=device), torch.full((1, 1), 3, dtype=torch.int64, device=device),
                        md_m5, me_m5, mv_m5, c_m5, page_size=3, open_pages=1,
                    )
                    raise AssertionError("Astra M5: mismatched page_size=3 on page_size=2 cache should have failed!")
                except RuntimeError:
                    pass

                # Astra H4 regression: negative doc_id = -1 on mixed-doc page MUST NOT leak other doc's values!
                m_doc_neg = torch.full((1, 32), -1, dtype=torch.int64, device=device)
                m_doc_neg[0, 16:] = 5  # mixed page [0..31] when page_size=32!
                m_ev_neg = torch.arange(32, dtype=torch.int64, device=device).unsqueeze(0)
                m_val_neg = torch.ones((1, 32), dtype=torch.bool, device=device)
                k_neg = v66._safe_l2_normalize(torch.randn((1, 32, k_r, d_m), device=device))
                v_neg_a = torch.zeros((1, 32, k_r, d_m), device=device)
                v_neg_a[0, :16] = 0.5
                v_neg_b = v_neg_a.clone()
                v_neg_b[0, 16:] = -0.5  # Perturb ONLY doc 5!
                q_neg_doc = torch.full((1, 1), -1, dtype=torch.int64, device=device)
                q_neg_ev = torch.full((1, 1), 31, dtype=torch.int64, device=device)
                q_neg = v66._safe_l2_normalize(torch.randn((1, k_r, 1, d_m), device=device))
                c_na = mk_semantic_paged_build_v41(k_neg.permute(0, 2, 1, 3).contiguous(), v_neg_a.permute(0, 2, 1, 3).contiguous(), m_doc_neg, m_ev_neg, m_val_neg, page_size=32)
                c_nb = mk_semantic_paged_build_v41(k_neg.permute(0, 2, 1, 3).contiguous(), v_neg_b.permute(0, 2, 1, 3).contiguous(), m_doc_neg, m_ev_neg, m_val_neg, page_size=32)
                y_na, _, _ = mk_semantic_paged_query_v41(q_neg, k_neg.permute(0, 2, 1, 3).contiguous(), v_neg_a.permute(0, 2, 1, 3).contiguous(), tau_k, null_k, q_neg_doc, q_neg_ev, m_doc_neg, m_ev_neg, m_val_neg, c_na, page_size=32, open_pages=0)
                y_nb, _, _ = mk_semantic_paged_query_v41(q_neg, k_neg.permute(0, 2, 1, 3).contiguous(), v_neg_b.permute(0, 2, 1, 3).contiguous(), tau_k, null_k, q_neg_doc, q_neg_ev, m_doc_neg, m_ev_neg, m_val_neg, c_nb, page_size=32, open_pages=0)
                assert float((y_na - y_nb).abs().max().item()) == 0.0, "Astra H4: mixed-doc sentinel leaked doc 5 into q_doc=-1!"

    report.update({
        "flash_v41_max_fwd_err_vs_fp64": round(max_fwd_err, 6),
        "flash_v41_max_grad_rel_err_vs_fp64": round(max_grad_err, 6),
        "paged_v41_max_diff_vs_eager": round(max_paged_vs_eager, 6),
        "paged_v41_cert_valid_all": cert_valid_all,
        "paged_v41_cert_seq_mean": round(cluster_cert_seq, 4),
        "paged_v41_cert_clustered_mean": round(cluster_cert_cl, 4),
    })
    return report


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))

