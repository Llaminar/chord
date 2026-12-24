# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CUDA C++ Phase 2B Shared Helpers: CTA RMSNorm, 64x32 SMEM-Tiled WMMA, LDG.64 KV, and Tree Update."""

from __future__ import annotations

__all__ = [
    "CUDA_HELPERS_SRC",
]

CUDA_HELPERS_SRC: str = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <mma.h>
#include <cmath>
#include <cstdint>

namespace cg = cooperative_groups;

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
#define CHORD_GRID_CONST __grid_constant__
#else
#define CHORD_GRID_CONST
#endif

__device__ __forceinline__ int64_t ld_coherent_i64(const int64_t* p) {
    return (int64_t)__ldcg(reinterpret_cast<const long long*>(p));
}
__device__ __forceinline__ void st_coherent_i64(int64_t* p, int64_t v) {
    __stcg(reinterpret_cast<long long*>(p), (long long)v);
}
__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return __shfl_sync(0xffffffffu, v, 0);
}
__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return __shfl_sync(0xffffffffu, v, 0);
}
struct Phase2BTreeArgsV80 {
    __nv_bfloat16 *k_bf16, *v_bf16, *k_min, *k_max, *kp_min, *kp_max;
    int8_t *k_i8, *v_i8;
    float *k_sc, *v_sc, *counts, *k_mean, *v_sum, *radius, *rho_perp, *v_norm_max;
    float *r_par, *r_perp, *r_full, *r_proj_hi;
    const float *u_basis, *w_k_basis, *k_anchor, *k_kv_anchor, *v_kv_anchor;
    const int64_t* lvl_offsets;
    const int8_t *slow_mask, *slow_active;
    int H_kv, D_head, Max_T, sink_len, local_win, page_sz, num_levels, n_nodes;
    int cross_off, min_cross_lvl, rank_r, key_rank_r, beam_width, max_splits, use_int8;
    float proj_err_thresh;
};

__device__ __forceinline__ void rmsnorm_m1_to_smem_bf16(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ rms_w,
    __nv_bfloat16* __restrict__ s_out,
    float* __restrict__ s_red,
    int D_model, float rms_eps, int tid, int lane, int warp_in_cta, int warps_per_cta
) {
    float sq = 0.0f;
    for (int d = tid; d < D_model; d += blockDim.x) {
        float v = __bfloat162float(x_in[d]);
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum_f32(sq);
    if (lane == 0) s_red[warp_in_cta] = sq;
    __syncthreads();
    if (warp_in_cta == 0) {
        float tot = (lane < warps_per_cta) ? s_red[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)D_model + rms_eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];
    for (int d = tid; d < D_model; d += blockDim.x) {
        s_out[d] = __float2bfloat16_rn(__bfloat162float(x_in[d]) * inv_rms * __bfloat162float(rms_w[d]));
    }
    __syncthreads();
}

__device__ __forceinline__ float dot_bf16_vec8(const __nv_bfloat16* __restrict__ a,
                                               const __nv_bfloat16* __restrict__ b,
                                               int K, int lane) {
    float acc = 0.0f;
    const bool aligned = ((((uintptr_t)a | (uintptr_t)b) & 15u) == 0u);
    const int k_vec = aligned ? (K >> 3) : 0;
    if (k_vec > 0) {
        const uint4* a4 = reinterpret_cast<const uint4*>(a);
        const uint4* b4 = reinterpret_cast<const uint4*>(b);
        for (int i = lane; i < k_vec; i += 32) {
            uint4 va = a4[i], vb = b4[i];
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&va);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&vb);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fa = __bfloat1622float2(a2[j]), fb = __bfloat1622float2(b2[j]);
                acc = fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
            }
        }
    }
    for (int k = (k_vec << 3) + lane; k < K; k += 32) {
        acc = fmaf(__bfloat162float(a[k]), __bfloat162float(b[k]), acc);
    }
    return warp_sum_f32(acc);
}

__device__ __forceinline__ void dot_bf16_vec8_dual(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w0,
    const __nv_bfloat16* __restrict__ w1,
    int K, int lane, float& out0, float& out1
) {
    float a0 = 0.0f, a1 = 0.0f;
    const bool aligned = ((((uintptr_t)x | (uintptr_t)w0 | (uintptr_t)w1) & 15u) == 0u);
    const int k_vec = aligned ? (K >> 3) : 0;
    if (k_vec > 0) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        const uint4* w04 = reinterpret_cast<const uint4*>(w0);
        const uint4* w14 = reinterpret_cast<const uint4*>(w1);
        for (int i = lane; i < k_vec; i += 32) {
            uint4 vx = x4[i], v0 = w04[i], v1 = w14[i];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&vx);
            const __nv_bfloat162* b02 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b12 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fx = __bfloat1622float2(x2[j]);
                float2 f0 = __bfloat1622float2(b02[j]);
                float2 f1 = __bfloat1622float2(b12[j]);
                a0 = fmaf(fx.x, f0.x, fmaf(fx.y, f0.y, a0));
                a1 = fmaf(fx.x, f1.x, fmaf(fx.y, f1.y, a1));
            }
        }
    }
    for (int k = (k_vec << 3) + lane; k < K; k += 32) {
        float fx = __bfloat162float(x[k]);
        a0 = fmaf(fx, __bfloat162float(w0[k]), a0);
        a1 = fmaf(fx, __bfloat162float(w1[k]), a1);
    }
    out0 = warp_sum_f32(a0);
    out1 = warp_sum_f32(a1);
}

// 16x16x16 Warp WMMA tile (for boundary M%64 != 0 tiles)
__device__ __forceinline__ void wmma_tile_bf16_16x16(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
    int m0, int n0, int K, float* __restrict__ s_out, int lane
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag, X + (int64_t)m0 * K + k, K);
        wmma::load_matrix_sync(b_frag, W + (int64_t)n0 * K + k, K);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(s_out, c_frag, 16, wmma::mem_row_major);
    __syncwarp();
#else
    for (int idx = lane; idx < 256; idx += 32) {
        int r = idx >> 4, c = idx & 15;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc = fmaf(__bfloat162float(X[(int64_t)(m0 + r) * K + k]),
                       __bfloat162float(W[(int64_t)(n0 + c) * K + k]), acc);
        }
        s_out[idx] = acc;
    }
    __syncwarp();
#endif
}

// 64x32x16 CTA SMEM-Tiled WMMA (8 warps = 4x2 grid -> 4x W reuse + 2x X reuse in 3 KiB SMEM, 0 spills!)
__device__ __forceinline__ void wmma_cta_64x32_bf16(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
    int m0, int n0, int K,
    __nv_bfloat16* __restrict__ sA, __nv_bfloat16* __restrict__ sB,
    float* __restrict__ s_warp_out, int tid, int warp_in_cta, int lane
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    const int wm = warp_in_cta >> 1, wn = warp_in_cta & 1;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
    const int a_r = tid >> 2, a_c4 = (tid & 3) << 2;
    const int b_r = tid >> 3, b_c2 = (tid & 7) << 1;
    for (int k0 = 0; k0 < K; k0 += 16) {
        *reinterpret_cast<uint2*>(sA + a_r * 16 + a_c4) =
            *reinterpret_cast<const uint2*>(X + (int64_t)(m0 + a_r) * K + k0 + a_c4);
        *reinterpret_cast<uint32_t*>(sB + b_r * 16 + b_c2) =
            *reinterpret_cast<const uint32_t*>(W + (int64_t)(n0 + b_r) * K + k0 + b_c2);
        __syncthreads();
        wmma::load_matrix_sync(a_frag, sA + (wm * 16) * 16, 16);
        wmma::load_matrix_sync(b_frag, sB + (wn * 16) * 16, 16);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncthreads();
    }
    wmma::store_matrix_sync(s_warp_out, c_frag, 16, wmma::mem_row_major);
    __syncwarp();
#else
    const int wm = warp_in_cta >> 1, wn = warp_in_cta & 1;
    wmma_tile_bf16_16x16(X, W, m0 + wm * 16, n0 + wn * 16, K, s_warp_out, lane);
#endif
}

// Dual 64x32x16 CTA SMEM-Tiled WMMA (computes BOTH Gate & Up reusing sA + a_frag in 4 KiB SMEM!)
__device__ __forceinline__ void wmma_cta_64x32_bf16_dual(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W0, const __nv_bfloat16* __restrict__ W1,
    int m0, int n0, int K,
    __nv_bfloat16* __restrict__ sA, __nv_bfloat16* __restrict__ sB0, __nv_bfloat16* __restrict__ sB1,
    float* __restrict__ s_out0, float* __restrict__ s_out1, int tid, int warp_in_cta, int lane
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    const int wm = warp_in_cta >> 1, wn = warp_in_cta & 1;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b0_frag, b1_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0_frag, c1_frag;
    wmma::fill_fragment(c0_frag, 0.0f);
    wmma::fill_fragment(c1_frag, 0.0f);
    const int a_r = tid >> 2, a_c4 = (tid & 3) << 2;
    const int b_r = tid >> 3, b_c2 = (tid & 7) << 1;
    for (int k0 = 0; k0 < K; k0 += 16) {
        *reinterpret_cast<uint2*>(sA + a_r * 16 + a_c4) =
            *reinterpret_cast<const uint2*>(X + (int64_t)(m0 + a_r) * K + k0 + a_c4);
        *reinterpret_cast<uint32_t*>(sB0 + b_r * 16 + b_c2) =
            *reinterpret_cast<const uint32_t*>(W0 + (int64_t)(n0 + b_r) * K + k0 + b_c2);
        *reinterpret_cast<uint32_t*>(sB1 + b_r * 16 + b_c2) =
            *reinterpret_cast<const uint32_t*>(W1 + (int64_t)(n0 + b_r) * K + k0 + b_c2);
        __syncthreads();
        wmma::load_matrix_sync(a_frag, sA + (wm * 16) * 16, 16);
        wmma::load_matrix_sync(b0_frag, sB0 + (wn * 16) * 16, 16);
        wmma::load_matrix_sync(b1_frag, sB1 + (wn * 16) * 16, 16);
        wmma::mma_sync(c0_frag, a_frag, b0_frag, c0_frag);
        wmma::mma_sync(c1_frag, a_frag, b1_frag, c1_frag);
        __syncthreads();
    }
    wmma::store_matrix_sync(s_out0, c0_frag, 16, wmma::mem_row_major);
    wmma::store_matrix_sync(s_out1, c1_frag, 16, wmma::mem_row_major);
    __syncwarp();
#else
    const int wm = warp_in_cta >> 1, wn = warp_in_cta & 1;
    wmma_tile_bf16_16x16(X, W0, m0 + wm * 16, n0 + wn * 16, K, s_out0, lane);
    wmma_tile_bf16_16x16(X, W1, m0 + wm * 16, n0 + wn * 16, K, s_out1, lane);
#endif
}

__device__ __forceinline__ float load_kv_f32(
    int64_t tok_idx, int d, int64_t kv_base, int D_head, int use_int8,
    const __nv_bfloat16* __restrict__ buf_bf16, const int8_t* __restrict__ buf_i8,
    const float* __restrict__ buf_sc
) {
    const int64_t off = (kv_base + tok_idx) * D_head + d;
    return use_int8 ? ((float)buf_i8[off] * buf_sc[kv_base + tok_idx]) : __bfloat162float(buf_bf16[off]);
}

__device__ __forceinline__ void accum_exact_range_vec4_f32(
    int64_t t_lo, int64_t t_hi, int64_t kv_base, int D_head, int lane, int use_int8,
    const __nv_bfloat16* __restrict__ k_bf16, const __nv_bfloat16* __restrict__ v_bf16,
    const int8_t* __restrict__ k_i8, const int8_t* __restrict__ v_i8,
    const float* __restrict__ k_sc, const float* __restrict__ v_sc,
    float q0, float q1, float q2, float q3,
    float& m_acc, float& z_acc, float& o0, float& o1, float& o2, float& o3
) {
    const int d0 = lane << 2;
    const bool valid4 = (d0 + 3 < D_head);
    for (int64_t t = t_lo; t < t_hi; ++t) {
        const int64_t toff = (kv_base + t) * D_head + d0;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid4) {
            if (!use_int8) {
                uint2 ku = *reinterpret_cast<const uint2*>(k_bf16 + toff);
                uint2 vu = *reinterpret_cast<const uint2*>(v_bf16 + toff);
                const __nv_bfloat162* k2p = reinterpret_cast<const __nv_bfloat162*>(&ku);
                const __nv_bfloat162* v2p = reinterpret_cast<const __nv_bfloat162*>(&vu);
                float2 fk0 = __bfloat1622float2(k2p[0]), fk1 = __bfloat1622float2(k2p[1]);
                float2 fv0 = __bfloat1622float2(v2p[0]), fv1 = __bfloat1622float2(v2p[1]);
                k0 = fk0.x; k1 = fk0.y; k2 = fk1.x; k3 = fk1.y;
                v0 = fv0.x; v1 = fv0.y; v2 = fv1.x; v3 = fv1.y;
            } else {
                const float ks_t = k_sc[kv_base + t], vs_t = v_sc[kv_base + t];
                char4 kc = *reinterpret_cast<const char4*>(k_i8 + toff);
                char4 vc = *reinterpret_cast<const char4*>(v_i8 + toff);
                k0 = (float)kc.x * ks_t; k1 = (float)kc.y * ks_t; k2 = (float)kc.z * ks_t; k3 = (float)kc.w * ks_t;
                v0 = (float)vc.x * vs_t; v1 = (float)vc.y * vs_t; v2 = (float)vc.z * vs_t; v3 = (float)vc.w * vs_t;
            }
        }
        const float sc = warp_sum_f32(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3))));
        const float m_new = fmaxf(m_acc, sc);
        const float alpha = isfinite(m_acc) ? __expf(m_acc - m_new) : 0.0f;
        const float w_t = __expf(sc - m_new);
        z_acc = fmaf(z_acc, alpha, w_t);
        o0 = fmaf(o0, alpha, w_t * v0); o1 = fmaf(o1, alpha, w_t * v1);
        o2 = fmaf(o2, alpha, w_t * v2); o3 = fmaf(o3, alpha, w_t * v3);
        m_acc = m_new;
    }
}

// Standalone Stage A1c-0: Lean #66 Leaf Key-Ball Envelope (1-pass 4-reg/lane, 0 spills!)
__device__ __noinline__ void update_leaf_key_env_m66_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    int g_warp, int total_warps, int lane, int B, int64_t old_len0, int64_t new_len0
) {
    const int rk_eff = (ta->key_rank_r <= 16) ? ta->key_rank_r : 16;
    if (ta->kp_min == nullptr || ta->w_k_basis == nullptr || rk_eff <= 0) return;
    const int sink_len = ta->sink_len, page_sz = ta->page_sz;
    const int64_t p0 = (old_len0 > sink_len) ? ((old_len0 - sink_len) / page_sz) : 0;
    const int64_t p1 = (new_len0 > sink_len) ? ((new_len0 - sink_len) / page_sz) : 0;
    if (p1 <= p0) return;
    const int H_kv = ta->H_kv, D_head = ta->D_head, Max_T = ta->Max_T;
    const int n_nodes = ta->n_nodes, key_rank_r = ta->key_rank_r, use_int8 = ta->use_int8, d4 = lane << 2;
    const bool v4 = (d4 + 3 < D_head);
    const int64_t n_p = p1 - p0, total_leaves = (int64_t)B * H_kv * n_p;
    for (int64_t idx = g_warp; idx < total_leaves; idx += total_warps) {
        const int64_t pg = p0 + (idx % n_p), tmp = idx / n_p;
        const int hkv = (int)(tmp % H_kv), b = (int)(tmp / H_kv);
        const int64_t kv_base = ((int64_t)b * H_kv + hkv) * Max_T, n_base = ((int64_t)b * H_kv + hkv) * n_nodes;
        const int64_t t_start = (int64_t)sink_len + pg * page_sz;
        const int wk_base = hkv * D_head * key_rank_r, anc_base = hkv * D_head;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (v4 && ta->k_anchor != nullptr) {
            const float4 ca = *reinterpret_cast<const float4*>(ta->k_anchor + anc_base + d4);
            a0 = ca.x; a1 = ca.y; a2 = ca.z; a3 = ca.w;
        }
        float rpar_m = 0.0f, rperp_m = 0.0f, rfull_m = 0.0f, kp_mn = INFINITY, kp_mx = -INFINITY;
        for (int64_t t = t_start; t < t_start + page_sz; ++t) {
            float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
            if (v4) {
                const int64_t toff = (kv_base + t) * D_head + d4;
                if (!use_int8) {
                    uint2 ku = *reinterpret_cast<const uint2*>(ta->k_bf16 + toff);
                    const __nv_bfloat162* k2p = reinterpret_cast<const __nv_bfloat162*>(&ku);
                    float2 f0 = __bfloat1622float2(k2p[0]), f1 = __bfloat1622float2(k2p[1]);
                    x0 = f0.x - a0; x1 = f0.y - a1; x2 = f1.x - a2; x3 = f1.y - a3;
                } else {
                    const float ks_t = ta->k_sc[kv_base + t];
                    char4 kc = *reinterpret_cast<const char4*>(ta->k_i8 + toff);
                    x0 = (float)kc.x * ks_t - a0; x1 = (float)kc.y * ks_t - a1;
                    x2 = (float)kc.z * ks_t - a2; x3 = (float)kc.w * ks_t - a3;
                }
            }
            const float x2_tot = warp_sum_f32(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3))));
            float z2_tot = 0.0f, xr0 = x0, xr1 = x1, xr2 = x2, xr3 = x3;
            for (int ri = 0; ri < rk_eff; ++ri) {
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                if (v4) {
                    w0 = ta->w_k_basis[wk_base + d4 * key_rank_r + ri];
                    w1 = ta->w_k_basis[wk_base + (d4 + 1) * key_rank_r + ri];
                    w2 = ta->w_k_basis[wk_base + (d4 + 2) * key_rank_r + ri];
                    w3 = ta->w_k_basis[wk_base + (d4 + 3) * key_rank_r + ri];
                }
                const float z_ri = warp_sum_f32(fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, x3 * w3))));
                if (lane == ri) { kp_mn = fminf(kp_mn, z_ri); kp_mx = fmaxf(kp_mx, z_ri); }
                z2_tot = fmaf(z_ri, z_ri, z2_tot);
                xr0 = fmaf(-z_ri, w0, xr0); xr1 = fmaf(-z_ri, w1, xr1);
                xr2 = fmaf(-z_ri, w2, xr2); xr3 = fmaf(-z_ri, w3, xr3);
            }
            const float res2 = warp_sum_f32(fmaf(xr0, xr0, fmaf(xr1, xr1, fmaf(xr2, xr2, xr3 * xr3))));
            rpar_m = fmaxf(rpar_m, sqrtf(fmaxf(z2_tot, 0.0f)));
            rperp_m = fmaxf(rperp_m, sqrtf(fmaxf(res2, 0.0f)));
            rfull_m = fmaxf(rfull_m, sqrtf(fmaxf(x2_tot, 0.0f)));
        }
        if (lane < rk_eff) {
            const int64_t kp_off = (n_base + pg) * key_rank_r;
            ta->kp_min[kp_off + lane] = __float2bfloat16_rd(kp_mn);
            ta->kp_max[kp_off + lane] = __float2bfloat16_ru(kp_mx);
        }
        if (lane == 0 && ta->r_par != nullptr) {
            ta->r_par[n_base + pg] = rpar_m; ta->r_perp[n_base + pg] = rperp_m; ta->r_full[n_base + pg] = rfull_m;
        }
    }
}

// Stage A1c: __noinline__ with constant-bank ta* (0 nested calls -> 0 spills!)
__device__ __noinline__ void update_dyadic_tree_stage_a1c(
    const Phase2BTreeArgsV80* __restrict__ ta,
    int g_warp, int total_warps, int lane, float* s_rk, int B, int64_t old_len0, int64_t new_len0
) {
    const int sink_len = ta->sink_len, page_sz = ta->page_sz;
    const int64_t p0 = (old_len0 > sink_len) ? ((old_len0 - sink_len) / page_sz) : 0;
    const int64_t p1 = (new_len0 > sink_len) ? ((new_len0 - sink_len) / page_sz) : 0;
    if (p1 <= p0) return;
    cg::grid_group grid = cg::this_grid();
    const int H_kv = ta->H_kv, D_head = ta->D_head, Max_T = ta->Max_T, num_levels = ta->num_levels;
    const int n_nodes = ta->n_nodes, cross_off = ta->cross_off, min_cross_lvl = ta->min_cross_lvl;
    const int rank_r = ta->rank_r, key_rank_r = ta->key_rank_r, use_int8 = ta->use_int8;
    const int r_eff = (rank_r <= 8) ? rank_r : 8, rk_eff = (key_rank_r <= 16) ? key_rank_r : 16;
    const int64_t n_cross = (int64_t)(n_nodes - cross_off), n_p = p1 - p0, total_leaves = (int64_t)B * H_kv * n_p;
    for (int64_t idx = g_warp; idx < total_leaves; idx += total_warps) {
        const int64_t pg = p0 + (idx % n_p), tmp = idx / n_p;
        const int hkv = (int)(tmp % H_kv), b = (int)(tmp / H_kv);
        const int64_t kv_base = ((int64_t)b * H_kv + hkv) * Max_T, n_base = ((int64_t)b * H_kv + hkv) * n_nodes;
        const int64_t v_off = (n_base + pg) * D_head, u_base = (int64_t)hkv * D_head * rank_r;
        const int64_t t_start = (int64_t)sink_len + pg * page_sz;
        const float inv_p = 1.0f / (float)page_sz;
        for (int d = lane; d < D_head; d += 32) {
            float kmn = INFINITY, kmx = -INFINITY, ks = 0.0f, vs = 0.0f;
            for (int64_t t = t_start; t < t_start + page_sz; ++t) {
                const float kv = load_kv_f32(t, d, kv_base, D_head, use_int8, ta->k_bf16, ta->k_i8, ta->k_sc);
                const float vv = load_kv_f32(t, d, kv_base, D_head, use_int8, ta->v_bf16, ta->v_i8, ta->v_sc);
                kmn = fminf(kmn, kv); kmx = fmaxf(kmx, kv); ks += kv; vs += vv;
            }
            ta->k_min[v_off + d] = __float2bfloat16_rd(kmn); ta->k_max[v_off + d] = __float2bfloat16_ru(kmx);
            ta->k_mean[v_off + d] = ks * inv_p; ta->v_sum[v_off + d] = vs;
        }
        if (lane == 0) ta->counts[n_base + pg] = (float)page_sz;
        const bool store_r0 = (min_cross_lvl == 0) && (n_cross > 0) && (ta->r_proj_hi != nullptr);
        const int64_t r_base = store_r0 ? ((((int64_t)b * H_kv + hkv) * n_cross + pg) * D_head * rank_r) : 0;
        if (store_r0) {
            for (int d = lane; d < D_head; d += 32) {
                for (int ri = 0; ri < r_eff; ++ri) ta->r_proj_hi[r_base + d * rank_r + ri] = 0.0f;
            }
        }
        float rad_max = 0.0f, rho_sum = 0.0f, vmax_max = 0.0f;
        for (int64_t t = t_start; t < t_start + page_sz; ++t) {
            float dn2 = 0.0f, vn2 = 0.0f;
            for (int d = lane; d < D_head; d += 32) {
                const float kv = load_kv_f32(t, d, kv_base, D_head, use_int8, ta->k_bf16, ta->k_i8, ta->k_sc);
                const float kc = kv - ta->k_mean[v_off + d];
                const float vv = load_kv_f32(t, d, kv_base, D_head, use_int8, ta->v_bf16, ta->v_i8, ta->v_sc);
                dn2 = fmaf(kc, kc, dn2); vn2 = fmaf(vv, vv, vn2);
            }
            rad_max = fmaxf(rad_max, sqrtf(fmaxf(warp_sum_f32(dn2), 0.0f)));
            vmax_max = fmaxf(vmax_max, sqrtf(fmaxf(warp_sum_f32(vn2), 0.0f)));
            for (int ri = 0; ri < r_eff; ++ri) {
                float acc = 0.0f;
                for (int d = lane; d < D_head; d += 32) {
                    const float vv = load_kv_f32(t, d, kv_base, D_head, use_int8, ta->v_bf16, ta->v_i8, ta->v_sc);
                    acc = fmaf(vv, ta->u_basis[u_base + d * rank_r + ri], acc);
                }
                acc = warp_sum_f32(acc);
                if (lane == 0) s_rk[ri] = acc;
            }
            __syncwarp();
            float res2 = 0.0f;
            for (int d = lane; d < D_head; d += 32) {
                const float kc = load_kv_f32(t, d, kv_base, D_head, use_int8, ta->k_bf16, ta->k_i8, ta->k_sc)
                                 - ta->k_mean[v_off + d];
                const float vv = load_kv_f32(t, d, kv_base, D_head, use_int8, ta->v_bf16, ta->v_i8, ta->v_sc);
                float vrec = 0.0f;
                for (int ri = 0; ri < r_eff; ++ri) {
                    const float pr = s_rk[ri];
                    vrec = fmaf(pr, ta->u_basis[u_base + d * rank_r + ri], vrec);
                    if (store_r0) ta->r_proj_hi[r_base + d * rank_r + ri] += kc * pr;
                }
                const float vr = vv - vrec;
                res2 = fmaf(vr, vr, res2);
            }
            rho_sum += sqrtf(fmaxf(warp_sum_f32(res2), 0.0f));
        }
        if (lane == 0) {
            ta->radius[n_base + pg] = rad_max; ta->rho_perp[n_base + pg] = rho_sum;
            ta->v_norm_max[n_base + pg] = vmax_max;
        }
    }
    grid.sync();

    for (int lvl = 1; lvl < num_levels; ++lvl) {
        const int64_t par0 = p0 >> lvl, par1 = p1 >> lvl;
        if (par1 <= par0) break;
        const int64_t c_off = ta->lvl_offsets[lvl - 1], p_off = ta->lvl_offsets[lvl];
        const int64_t n_par = par1 - par0, tot_par = (int64_t)B * H_kv * n_par;

        for (int64_t idx = g_warp; idx < tot_par; idx += total_warps) {
            const int64_t pa = par0 + (idx % n_par), tmp = idx / n_par;
            const int hkv = (int)(tmp % H_kv), b = (int)(tmp / H_kv);
            const int64_t n_base = ((int64_t)b * H_kv + hkv) * n_nodes;
            const int64_t u_base = (int64_t)hkv * D_head * rank_r;
            const int64_t id_l = c_off + (pa << 1), id_r = id_l + 1, id_p = p_off + pa;
            const float nl = ta->counts[n_base + id_l], nr = ta->counts[n_base + id_r];
            const float np_ = nl + nr, inv_np = 1.0f / fmaxf(np_, 1.0f);
            const float wl = nl * inv_np, wr = nr * inv_np;
            const int64_t vl_off = (n_base + id_l) * D_head;
            const int64_t vr_off = (n_base + id_r) * D_head;
            const int64_t vp_off = (n_base + id_p) * D_head;

            float dl2 = 0.0f, dr2 = 0.0f;
            for (int d = lane; d < D_head; d += 32) {
                const float kml = ta->k_mean[vl_off + d], kmr = ta->k_mean[vr_off + d];
                const float kmp = fmaf(wl, kml, wr * kmr);
                const float dl = kml - kmp, dr = kmr - kmp;
                dl2 = fmaf(dl, dl, dl2); dr2 = fmaf(dr, dr, dr2);
                ta->k_min[vp_off + d] = __float2bfloat16_rd(fminf(
                    __bfloat162float(ta->k_min[vl_off + d]), __bfloat162float(ta->k_min[vr_off + d])
                ));
                ta->k_max[vp_off + d] = __float2bfloat16_ru(fmaxf(
                    __bfloat162float(ta->k_max[vl_off + d]), __bfloat162float(ta->k_max[vr_off + d])
                ));
                ta->k_mean[vp_off + d] = kmp;
                ta->v_sum[vp_off + d] = ta->v_sum[vl_off + d] + ta->v_sum[vr_off + d];
            }
            const float ndl = sqrtf(fmaxf(warp_sum_f32(dl2), 0.0f));
            const float ndr = sqrtf(fmaxf(warp_sum_f32(dr2), 0.0f));
            if (ta->kp_min != nullptr && lane < rk_eff) {
                const int64_t kpl = (n_base + id_l) * key_rank_r + lane;
                const int64_t kpr = (n_base + id_r) * key_rank_r + lane;
                const int64_t kpp = (n_base + id_p) * key_rank_r + lane;
                ta->kp_min[kpp] = __float2bfloat16_rd(fminf(__bfloat162float(ta->kp_min[kpl]),
                                                           __bfloat162float(ta->kp_min[kpr])));
                ta->kp_max[kpp] = __float2bfloat16_ru(fmaxf(__bfloat162float(ta->kp_max[kpl]),
                                                           __bfloat162float(ta->kp_max[kpr])));
            }
            if (lane == 0) {
                ta->counts[n_base + id_p] = np_;
                ta->radius[n_base + id_p] = fmaxf(ta->radius[n_base + id_l] + ndl, ta->radius[n_base + id_r] + ndr);
                ta->rho_perp[n_base + id_p] = ta->rho_perp[n_base + id_l] + ta->rho_perp[n_base + id_r];
                ta->v_norm_max[n_base + id_p] = fmaxf(ta->v_norm_max[n_base + id_l], ta->v_norm_max[n_base + id_r]);
                if (ta->r_par != nullptr) {
                    ta->r_par[n_base + id_p] = fmaxf(ta->r_par[n_base + id_l], ta->r_par[n_base + id_r]);
                    ta->r_perp[n_base + id_p] = fmaxf(ta->r_perp[n_base + id_l], ta->r_perp[n_base + id_r]);
                    ta->r_full[n_base + id_p] = fmaxf(ta->r_full[n_base + id_l], ta->r_full[n_base + id_r]);
                }
            }

            if (n_cross > 0 && ta->r_proj_hi != nullptr && lvl >= min_cross_lvl) {
                const int64_t bh_c = ((int64_t)b * H_kv + hkv) * n_cross;
                const int64_t rp_base = (bh_c + (id_p - cross_off)) * D_head * rank_r;
                if (lvl == min_cross_lvl) {
                    const int64_t span = (int64_t)page_sz << lvl;
                    const int64_t t0 = (int64_t)sink_len + pa * span;
                    const int64_t kv_base = ((int64_t)b * H_kv + hkv) * Max_T;
                    for (int d = lane; d < D_head; d += 32) {
                        for (int ri = 0; ri < r_eff; ++ri) ta->r_proj_hi[rp_base + d * rank_r + ri] = 0.0f;
                    }
                    for (int64_t t = t0; t < t0 + span; ++t) {
                        for (int ri = 0; ri < r_eff; ++ri) {
                            float acc = 0.0f;
                            for (int d = lane; d < D_head; d += 32) {
                                const float vv = load_kv_f32(
                                    t, d, kv_base, D_head, use_int8, ta->v_bf16, ta->v_i8, ta->v_sc
                                );
                                acc = fmaf(vv, ta->u_basis[u_base + d * rank_r + ri], acc);
                            }
                            acc = warp_sum_f32(acc);
                            if (lane == 0) s_rk[ri] = acc;
                        }
                        __syncwarp();
                        for (int d = lane; d < D_head; d += 32) {
                            const float kc = load_kv_f32(
                                t, d, kv_base, D_head, use_int8, ta->k_bf16, ta->k_i8, ta->k_sc
                            ) - ta->k_mean[vp_off + d];
                            for (int ri = 0; ri < r_eff; ++ri) {
                                ta->r_proj_hi[rp_base + d * rank_r + ri] += kc * s_rk[ri];
                            }
                        }
                    }
                } else {
                    const int64_t rl_base = (bh_c + (id_l - cross_off)) * D_head * rank_r;
                    const int64_t rr_base = (bh_c + (id_r - cross_off)) * D_head * rank_r;
                    for (int ri = 0; ri < r_eff; ++ri) {
                        float al = 0.0f, ar = 0.0f;
                        for (int d = lane; d < D_head; d += 32) {
                            const float udr = ta->u_basis[u_base + d * rank_r + ri];
                            al = fmaf(ta->v_sum[vl_off + d], udr, al);
                            ar = fmaf(ta->v_sum[vr_off + d], udr, ar);
                        }
                        al = warp_sum_f32(al); ar = warp_sum_f32(ar);
                        if (lane == 0) { s_rk[ri] = al; s_rk[8 + ri] = ar; }
                    }
                    __syncwarp();
                    for (int d = lane; d < D_head; d += 32) {
                        const float kmp = ta->k_mean[vp_off + d];
                        const float dl = ta->k_mean[vl_off + d] - kmp;
                        const float dr = ta->k_mean[vr_off + d] - kmp;
                        for (int ri = 0; ri < r_eff; ++ri) {
                            const int64_t off_dr = d * rank_r + ri;
                            ta->r_proj_hi[rp_base + off_dr] = ta->r_proj_hi[rl_base + off_dr]
                                + ta->r_proj_hi[rr_base + off_dr]
                                + fmaf(dl, s_rk[ri], dr * s_rk[8 + ri]);
                        }
                    }
                }
            }
        }
        grid.sync();
    }
}
'''
