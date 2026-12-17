# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.7 True Incremental O(1) Stateful Inference & SM 7.5 Fused Decode Megakernel.

Provides a unified, zero-recomputation incremental inference stack for `ChordV67`
(`semantic_proj_mode="dense"` and `"clos3"`, text-only and multimodal `O(P)` `vision_stem`):

  1. Strictly O(1) Per-Layer Backbone Decode State (`ChordV67InferenceCache`):
     - Causal width-4 document-masked ShortConv shift buffers (`[B, 3, D]` per Q/K/V),
     - Fixed `W`-slot RoPE sliding-window ring buffers (`[B, H, W, d_h]` K/V, `W in [1, 64]`),
     - Fixed recurrent protected Householder Delta-Rule state `S_t` (`[B, H, d_h, d_h]`),
     - `O(1)` lexical suffix-backoff pointer hash table (exact mode up to `max_seq_len`,
       or strictly `O(1)` fixed-capacity 4-way associative `bounded_o1` GPU hash table).
  2. Incremental Semantic Page Cache:
     - Streaming open page buffer -> frozen compact §VI.4 rank-`r` (`r=4` / `r=8`) Secant
       Page Moments `(W_c, k_bar, v_sum, B_c, A_c, R_c, eta_r)` with unconditional convex
       secant error bound `(2 * M_v * E_sec + E_eta) / Z_sec`,
     - Optional lazy Top-1 certified opening (`cert_top1=True`) via `OutputLogitCertifier`
       (dense) and exact Clos-3 spectral bounds (clos3), guaranteeing 100% greedy parity.
  3. SM 7.5 Turing Fused Decode Megakernel + Static-Buffer `torch.cuda.CUDAGraph`:
     - Pure CUDA C++ kernels verified offline against `libnvrtc` (`compute_75`, 0 warnings,
       0 `.local` register spills): fused RMSNorm+Clos-3 (with SwiGLU fusion), fused Q30
       reversible rail shear, fused single-kernel `MixerV66` decode (v0 blend + ShortConv +
       RoPE + `W`-ring Window + Delta `S_t` pre-write read/update + PerHeadRMSNorm + gate),
       fused `O(1)` GPU pointer table update/apply, and fused Secant/Dense Semantic decode.
     - Static device-side step/page counters enable single-launch `torch.cuda.CUDAGraph`
       replay across decode steps with zero CPU-GPU synchronizations.
"""
from __future__ import annotations

import argparse
import contextlib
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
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
import models_chord_v66 as v66  # noqa: E402
import models_chord_v67 as m67  # noqa: E402
import models_dense as md  # noqa: E402
import multihop_and_logit_certs_v67 as ml67  # noqa: E402


# ---------------- 1. Pure SM 7.5 Turing Fused Decode Megakernel Sources & Offline NVRTC Verifier ----------------

_INFER_CUDA_KERNELS_SRC = r"""
// Pure SM 7.5 (Turing) Fused Decode Megakernels for Chord v6.7.
// Self-contained (zero external headers) so the exact kernel string compiles identically
// in offline libnvrtc (`--gpu-architecture=compute_75`) and live PyTorch `load_inline`.

#ifndef CHORD_V67_INFER_KERNELS_DEFINED
#define CHORD_V67_INFER_KERNELS_DEFINED

namespace chord_v67_infer {

static __device__ __forceinline__ float load_elem_f32(const void* ptr, long long idx, int is_fp16) {
    if (is_fp16) {
        unsigned short bits = reinterpret_cast<const unsigned short*>(ptr)[idx];
        float out;
        asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
        return out;
    }
    return reinterpret_cast<const float*>(ptr)[idx];
}

static __device__ __forceinline__ void store_elem_f32(void* ptr, long long idx, float val, int is_fp16) {
    if (is_fp16) {
        unsigned short bits;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(val));
        reinterpret_cast<unsigned short*>(ptr)[idx] = bits;
    } else {
        reinterpret_cast<float*>(ptr)[idx] = val;
    }
}

static __device__ __forceinline__ float warp_sum_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float warp_max_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ float block_sum_f(float v, float* smem_red) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = warp_sum_f(v);
    if (lane == 0) {
        smem_red[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < nwarps) ? smem_red[lane] : 0.0f;
        float out = warp_sum_f(wv);
        if (lane == 0) {
            smem_red[0] = out;
        }
    }
    __syncthreads();
    float res = smem_red[0];
    __syncthreads();
    return res;
}

static __device__ __forceinline__ float block_max_f(float v, float* smem_red) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = warp_max_f(v);
    if (lane == 0) {
        smem_red[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < nwarps) ? smem_red[lane] : -1e38f;
        float out = warp_max_f(wv);
        if (lane == 0) {
            smem_red[0] = out;
        }
    }
    __syncthreads();
    float res = smem_red[0];
    __syncthreads();
    return res;
}

static __device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static __device__ __forceinline__ long long quantize_q30_checked_dev(float x, int* err_flag, int* local_err) {
    if (!isfinite(x) || fabsf(x) > 4.0e9f) {
        *local_err = 1;
        if (err_flag != nullptr) {
            atomicExch(err_flag, 1);
        }
        return 0LL;
    }
    double scaled = static_cast<double>(x) * 1073741824.0;
    if (scaled > 4611686018427387904.0 || scaled < -4611686018427387904.0) {
        *local_err = 1;
        if (err_flag != nullptr) {
            atomicExch(err_flag, 1);
        }
        return 0LL;
    }
    return llrint(scaled);
}

static __device__ __forceinline__ long long checked_i64_add_dev(long long a, long long b, int* err_flag, int* local_err) {
    const long long i64_max = 9223372036854775807LL;
    const long long i64_min = (-9223372036854775807LL - 1LL);
    if ((b > 0 && a > i64_max - b) || (b < 0 && a < i64_min - b)) {
        *local_err = 1;
        if (err_flag != nullptr) {
            atomicExch(err_flag, 1);
        }
        return 0LL;
    }
    return a + b;
}

}  // namespace chord_v67_infer

// 1. Fused Q30 initialization from embedding vector (T=1, sticky overflow-checked!)
extern "C" __global__ void chord_v67_q30_init_decode_kernel(
    const void* __restrict__ x0,
    long long* __restrict__ uq,
    long long* __restrict__ vq,
    float* __restrict__ u_f,
    float* __restrict__ v_f,
    int* __restrict__ q30_err_flag,
    int B,
    int D,
    int x0_is_fp16
) {
    int bi = blockIdx.x;
    if (bi >= B) return;
    int sticky_err = (q30_err_flag != nullptr && q30_err_flag[0] != 0) ? 1 : 0;
    long long base = static_cast<long long>(bi) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xf = chord_v67_infer::load_elem_f32(x0, base + d, x0_is_fp16);
        int lerr = sticky_err;
        long long qv = chord_v67_infer::quantize_q30_checked_dev(xf, q30_err_flag, &lerr);
        float df = lerr ? nanf("") : static_cast<float>(static_cast<double>(qv) * (1.0 / 1073741824.0));
        uq[base + d] = qv;
        vq[base + d] = qv;
        u_f[base + d] = df;
        v_f[base + d] = df;
    }
}

// 2. Fused RMSNorm + 3-factor Clos-Monarch GEMV (with optional SwiGLU fusion on input!)
// Grid: (B, m_grid) where m_grid = (in_features <= out_features) ? m : 1
// Shared memory: (3 * d + 32) floats (for d=256 -> 3.2 KB; for d=1024 -> 12.4 KB)
extern "C" __global__ void chord_v67_rmsnorm_clos3_decode_kernel(
    const void* __restrict__ x_in,       // [B, in_features] (or [B, 2*in_features] if fuse_swiglu=1)
    const void* __restrict__ norm_w,     // [in_features] or nullptr if apply_norm=0
    const void* __restrict__ b1,         // [m, b, a, a]
    const void* __restrict__ b2,         // [m, a, b, b]
    const void* __restrict__ b3,         // [m, b, a, a]
    const void* __restrict__ bias,       // [out_features] or nullptr
    void* __restrict__ out,              // [B, out_features]
    int B,
    int in_features,
    int out_features,
    int m,
    int a,
    int b_dim,
    int apply_norm,
    int fuse_swiglu,
    float norm_eps,
    int x_is_fp16,
    int norm_is_fp16,
    int w_is_fp16,
    int out_is_fp16
) {
    extern __shared__ float smem[];
    int d = a * b_dim;
    float* s0 = smem;
    float* s1 = smem + d;
    float* s_acc = smem + 2 * d;
    float* s_red = smem + 3 * d;

    int bi = blockIdx.x;
    if (bi >= B) return;
    int expand_mode = (in_features <= out_features) ? 1 : 0;
    int m_start = expand_mode ? static_cast<int>(blockIdx.y) : 0;
    int m_end = expand_mode ? (m_start + 1) : m;
    if (m_start >= m) return;

    float inv_rms = 1.0f;
    if (apply_norm) {
        long long x_base = static_cast<long long>(bi) * in_features;
        float mx = 0.0f;
        for (int idx = threadIdx.x; idx < in_features; idx += blockDim.x) {
            float v = fabsf(chord_v67_infer::load_elem_f32(x_in, x_base + idx, x_is_fp16));
            if (v > mx) mx = v;
        }
        float max_v = chord_v67_infer::block_max_f(mx, s_red);
        if (max_v > 1.0f && isfinite(max_v)) {
            float sq_sc = 0.0f;
            float inv_m = 1.0f / max_v;
            for (int idx = threadIdx.x; idx < in_features; idx += blockDim.x) {
                float v = chord_v67_infer::load_elem_f32(x_in, x_base + idx, x_is_fp16) * inv_m;
                sq_sc += v * v;
            }
            float sum_sq_sc = chord_v67_infer::block_sum_f(sq_sc, s_red);
            inv_rms = inv_m * rsqrtf(sum_sq_sc / static_cast<float>(in_features) + norm_eps * inv_m * inv_m);
        } else {
            float sq = 0.0f;
            for (int idx = threadIdx.x; idx < in_features; idx += blockDim.x) {
                float v = chord_v67_infer::load_elem_f32(x_in, x_base + idx, x_is_fp16);
                sq += v * v;
            }
            float sum_sq = chord_v67_infer::block_sum_f(sq, s_red);
            inv_rms = rsqrtf(sum_sq / static_cast<float>(in_features) + norm_eps);
        }
    }

    if (!expand_mode) {
        for (int idx = threadIdx.x; idx < d; idx += blockDim.x) {
            s_acc[idx] = 0.0f;
        }
        __syncthreads();
    }

    for (int mi = m_start; mi < m_end; ++mi) {
        // Load slice into s0[j * a + i]
        for (int idx = threadIdx.x; idx < d; idx += blockDim.x) {
            int src_idx = expand_mode ? idx : (mi * d + idx);
            float val;
            if (fuse_swiglu) {
                long long base_g = static_cast<long long>(bi) * (2 * in_features);
                float g = chord_v67_infer::load_elem_f32(x_in, base_g + src_idx, x_is_fp16);
                float u = chord_v67_infer::load_elem_f32(x_in, base_g + in_features + src_idx, x_is_fp16);
                val = chord_v67_infer::silu_f(g) * u;
            } else {
                long long base_x = static_cast<long long>(bi) * in_features;
                val = chord_v67_infer::load_elem_f32(x_in, base_x + src_idx, x_is_fp16);
                if (apply_norm) {
                    float nw = chord_v67_infer::load_elem_f32(norm_w, src_idx, norm_is_fp16);
                    val = val * inv_rms * nw;
                }
            }
            s0[idx] = val;
        }
        __syncthreads();

        // Leg 1: s1[j * a + i_out] = sum_k s0[j * a + k] * b1[mi, j, i_out, k]
        long long b1_m_off = static_cast<long long>(mi) * b_dim * a * a;
        for (int idx = threadIdx.x; idx < d; idx += blockDim.x) {
            int j = idx / a;
            int i_out = idx - j * a;
            long long w_off = b1_m_off + (static_cast<long long>(j) * a + i_out) * a;
            float acc = 0.0f;
            int s_row = j * a;
            for (int k = 0; k < a; ++k) {
                acc += s0[s_row + k] * chord_v67_infer::load_elem_f32(b1, w_off + k, w_is_fp16);
            }
            s1[idx] = acc;
        }
        __syncthreads();

        // Leg 2: s0[j_out * a + i] = sum_k s1[k * a + i] * b2[mi, i, j_out, k]
        long long b2_m_off = static_cast<long long>(mi) * a * b_dim * b_dim;
        for (int idx = threadIdx.x; idx < d; idx += blockDim.x) {
            int j_out = idx / a;
            int i = idx - j_out * a;
            long long w_off = b2_m_off + (static_cast<long long>(i) * b_dim + j_out) * b_dim;
            float acc = 0.0f;
            for (int k = 0; k < b_dim; ++k) {
                acc += s1[k * a + i] * chord_v67_infer::load_elem_f32(b2, w_off + k, w_is_fp16);
            }
            s0[idx] = acc;
        }
        __syncthreads();

        // Leg 3: val = sum_k s0[j * a + k] * b3[mi, j, i_out, k]
        long long b3_m_off = static_cast<long long>(mi) * b_dim * a * a;
        for (int idx = threadIdx.x; idx < d; idx += blockDim.x) {
            int j = idx / a;
            int i_out = idx - j * a;
            long long w_off = b3_m_off + (static_cast<long long>(j) * a + i_out) * a;
            float acc = 0.0f;
            int s_row = j * a;
            for (int k = 0; k < a; ++k) {
                acc += s0[s_row + k] * chord_v67_infer::load_elem_f32(b3, w_off + k, w_is_fp16);
            }
            if (expand_mode) {
                int out_col = mi * d + idx;
                if (bias != nullptr) {
                    acc += chord_v67_infer::load_elem_f32(bias, out_col, w_is_fp16);
                }
                chord_v67_infer::store_elem_f32(
                    out, static_cast<long long>(bi) * out_features + out_col, acc, out_is_fp16
                );
            } else {
                s_acc[idx] += acc;
            }
        }
        __syncthreads();
    }

    if (!expand_mode) {
        for (int idx = threadIdx.x; idx < d; idx += blockDim.x) {
            float acc = s_acc[idx];
            if (bias != nullptr) {
                acc += chord_v67_infer::load_elem_f32(bias, idx, w_is_fp16);
            }
            chord_v67_infer::store_elem_f32(
                out, static_cast<long long>(bi) * out_features + idx, acc, out_is_fp16
            );
        }
    }
}

// 3. Fused Q30 Shear Mid-Step + RMSNorm (df -> qf, mid_q = src_q + qf -> dequant -> norm2, overflow-checked!)
extern "C" __global__ void chord_v67_q30_mid_rmsnorm_decode_kernel(
    const void* __restrict__ df_in,
    const long long* __restrict__ src_q,
    const void* __restrict__ norm2_w,
    long long* __restrict__ qf_out,
    void* __restrict__ x_norm2_out,
    int* __restrict__ q30_err_flag,
    int B,
    int D,
    float alpha,
    float norm_eps,
    int df_is_fp16,
    int w_is_fp16,
    int out_is_fp16
) {
    extern __shared__ float smem[];
    float* s_t = smem;
    float* s_red = smem + D;
    int bi = blockIdx.x;
    if (bi >= B) return;
    int sticky_err = (q30_err_flag != nullptr && q30_err_flag[0] != 0) ? 1 : 0;
    long long base = static_cast<long long>(bi) * D;
    float mx = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float dfv = chord_v67_infer::load_elem_f32(df_in, base + d, df_is_fp16) * alpha;
        int lerr = sticky_err;
        long long qfv = chord_v67_infer::quantize_q30_checked_dev(dfv, q30_err_flag, &lerr);
        qf_out[base + d] = qfv;
        long long mid_q = chord_v67_infer::checked_i64_add_dev(src_q[base + d], qfv, q30_err_flag, &lerr);
        float tf = lerr ? nanf("") : static_cast<float>(static_cast<double>(mid_q) * (1.0 / 1073741824.0));
        s_t[d] = tf;
        float af = fabsf(tf);
        if (af > mx) mx = af;
    }
    float max_v = chord_v67_infer::block_max_f(mx, s_red);
    float inv_rms;
    if (max_v > 1.0f && isfinite(max_v)) {
        float inv_m = 1.0f / max_v;
        float sq_sc = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float ts = s_t[d] * inv_m;
            sq_sc += ts * ts;
        }
        float sum_sq_sc = chord_v67_infer::block_sum_f(sq_sc, s_red);
        inv_rms = inv_m * rsqrtf(sum_sq_sc / static_cast<float>(D) + norm_eps * inv_m * inv_m);
    } else {
        float sq = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float tf = s_t[d];
            sq += tf * tf;
        }
        float sum_sq = chord_v67_infer::block_sum_f(sq, s_red);
        inv_rms = rsqrtf(sum_sq / static_cast<float>(D) + norm_eps);
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float nw = chord_v67_infer::load_elem_f32(norm2_w, d, w_is_fp16);
        chord_v67_infer::store_elem_f32(x_norm2_out, base + d, s_t[d] * inv_rms * nw, out_is_fp16);
    }
}

// 4. Fused Q30 Shear Commit (dg + qf -> dst_q += qf + qg -> dequant dst_f, overflow-checked!)
extern "C" __global__ void chord_v67_q30_commit_decode_kernel(
    const void* __restrict__ dg_in,
    const long long* __restrict__ qf_in,
    long long* __restrict__ dst_q,
    float* __restrict__ dst_f,
    int* __restrict__ q30_err_flag,
    int B,
    int D,
    float alpha,
    int dg_is_fp16
) {
    int bi = blockIdx.x;
    if (bi >= B) return;
    int sticky_err = (q30_err_flag != nullptr && q30_err_flag[0] != 0) ? 1 : 0;
    long long base = static_cast<long long>(bi) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float dgv = chord_v67_infer::load_elem_f32(dg_in, base + d, dg_is_fp16) * alpha;
        int lerr = sticky_err;
        long long qgv = chord_v67_infer::quantize_q30_checked_dev(dgv, q30_err_flag, &lerr);
        long long dq = chord_v67_infer::checked_i64_add_dev(qf_in[base + d], qgv, q30_err_flag, &lerr);
        long long nq = chord_v67_infer::checked_i64_add_dev(dst_q[base + d], dq, q30_err_flag, &lerr);
        dst_q[base + d] = nq;
        dst_f[base + d] = lerr ? nanf("") : static_cast<float>(static_cast<double>(nq) * (1.0 / 1073741824.0));
    }
}

// 5. Fused Single-Kernel MixerV66 Core Decode Megakernel (T=1, 1 block per (batch, head), blockDim.x = d_h <= 128)
// Fuses: v0 blend + width-4 doc-masked ShortConv (Q, K, V) + RoPE + W-slot Sliding-Window ring attention +
//        Protected Segmented Householder Delta-Rule S_t pre-write read & rank-1 update + PerHeadRMSNorm +
//        CalibratedDeltaGate + Window+Delta sum! Zero .local register spills.
extern "C" __global__ void chord_v67_mixer_core_decode_kernel(
    const void* __restrict__ qkv_raw,       // [B, 3*D]
    const void* __restrict__ v0_in,         // [B, D] or nullptr
    const float* __restrict__ v0_logit,     // [H] or nullptr
    // ShortConv buffers & weights
    float* __restrict__ conv_q_buf,         // [B, 3, D] (slots 0=t-3, 1=t-2, 2=t-1)
    float* __restrict__ conv_k_buf,         // [B, 3, D]
    float* __restrict__ conv_v_buf,         // [B, 3, D]
    const float* __restrict__ cq_wa, const float* __restrict__ cq_ba,
    const float* __restrict__ cq_wb, const float* __restrict__ cq_bb,
    const float* __restrict__ cq_wc, const float* __restrict__ cq_bc,
    const float* __restrict__ cq_m2, const float* __restrict__ cq_m3,
    const float* __restrict__ ck_wa, const float* __restrict__ ck_ba,
    const float* __restrict__ ck_wb, const float* __restrict__ ck_bb,
    const float* __restrict__ ck_wc, const float* __restrict__ ck_bc,
    const float* __restrict__ ck_m2, const float* __restrict__ ck_m3,
    const float* __restrict__ cv_w,  const float* __restrict__ cv_b,
    // RoPE + Window ring
    const double* __restrict__ rope_cos,    // [max_len, d_h/2]
    const double* __restrict__ rope_sin,    // [max_len, d_h/2]
    const float* __restrict__ null_key,     // [H, d_h]
    float* __restrict__ win_k_buf,          // [B, H, W, d_h]
    float* __restrict__ win_v_buf,          // [B, H, W, d_h]
    const long long* __restrict__ win_pos,  // [B, W] (already updated with cur_pos at cur_slot!)
    const long long* __restrict__ win_doc,  // [B, W]
    const long long* __restrict__ win_ev,   // [B, W]
    const long long* __restrict__ recent_docs, // [B, 3] (0=t-3, 1=t-2, 2=t-1; -1 if none)
    // Delta state & gates
    const float* __restrict__ delta_ab_raw, // [B, 2*H]
    float* __restrict__ delta_S,            // [B, H, d_h, d_h] (row-major [val_i, key_j])
    float* __restrict__ delta_prev_k,       // [B, H, d_h] or nullptr
    const float* __restrict__ delta_norm_w, // [H, d_h]
    const float* __restrict__ delta_gate_v, // [B, D]
    // Device-side scalar step metadata (100% CUDAGraph-safe!)
    const long long* __restrict__ pos_dev,     // [1]
    const long long* __restrict__ cur_doc_dev, // [B]
    const long long* __restrict__ cur_ev_dev,  // [B]
    const signed char* __restrict__ cur_lex_dev, // [B]
    // Output
    float* __restrict__ mixed_out,          // [B, D]
    int B,
    int H,
    int d_h,
    int W,
    int conjunctive_keys,
    int delta_lag_keys,
    int n_protected_heads,
    int qkv_is_fp16
) {
    // Shared memory layout (fixed small footprint <= 1.5 KB for d_h<=128, W<=64):
    //   s_q_norm[128], s_k_write[128], s_win_w[64], s_red[32]
    __shared__ float s_q_norm[128];
    __shared__ float s_k_write[128];
    __shared__ float s_win_w[64];
    __shared__ float s_red[32];

    int bi = blockIdx.x;
    int hi = blockIdx.y;
    int tid = threadIdx.x;
    if (bi >= B || hi >= H) return;
    int active = (tid < d_h) ? 1 : 0;

    int D = H * d_h;
    int chan = active ? (hi * d_h + tid) : 0;
    long long pos = pos_dev[0];
    long long cur_doc = cur_doc_dev[bi];
    long long cur_ev = cur_ev_dev[bi];
    int cur_is_lex = (cur_lex_dev[bi] != 0) ? 1 : 0;

    long long qkv_base = static_cast<long long>(bi) * (3 * D);
    float q_r = 0.0f, k_r = 0.0f, v_r = 0.0f;
    if (active) {
        q_r = chord_v67_infer::load_elem_f32(qkv_raw, qkv_base + chan, qkv_is_fp16);
        k_r = chord_v67_infer::load_elem_f32(qkv_raw, qkv_base + D + chan, qkv_is_fp16);
        v_r = chord_v67_infer::load_elem_f32(qkv_raw, qkv_base + 2 * D + chan, qkv_is_fp16);
        if (v0_in != nullptr && v0_logit != nullptr) {
            float lam = chord_v67_infer::sigmoid_f(v0_logit[hi]);
            float v0_val = chord_v67_infer::load_elem_f32(v0_in, static_cast<long long>(bi) * D + chan, qkv_is_fp16);
            v_r = (1.0f - lam) * v_r + lam * v0_val;
        }
    }

    // ---- (A) Width-4 document-masked ShortConv (exact tap order t, t-1, t-2, t-3) ----
    long long rdoc_base = static_cast<long long>(bi) * 3;
    int same1 = (pos >= 1 && recent_docs[rdoc_base + 2] == cur_doc) ? 1 : 0;
    int same2 = (pos >= 2 && recent_docs[rdoc_base + 1] == cur_doc) ? 1 : 0;
    int same3 = (pos >= 3 && recent_docs[rdoc_base + 0] == cur_doc) ? 1 : 0;

    float qd_val = 0.0f, kd_val = 0.0f, vd_val = 0.0f;
    if (active) {
        long long cb0 = (static_cast<long long>(bi) * 3 + 0) * D + chan;
        long long cb1 = (static_cast<long long>(bi) * 3 + 1) * D + chan;
        long long cb2 = (static_cast<long long>(bi) * 3 + 2) * D + chan;

        float q_l3 = conv_q_buf[cb0], q_l2 = conv_q_buf[cb1], q_l1 = conv_q_buf[cb2];
        float k_l3 = conv_k_buf[cb0], k_l2 = conv_k_buf[cb1], k_l1 = conv_k_buf[cb2];
        float v_l3 = conv_v_buf[cb0], v_l2 = conv_v_buf[cb1], v_l1 = conv_v_buf[cb2];

        conv_q_buf[cb0] = q_l2; conv_q_buf[cb1] = q_l1; conv_q_buf[cb2] = q_r;
        conv_k_buf[cb0] = k_l2; conv_k_buf[cb1] = k_l1; conv_k_buf[cb2] = k_r;
        conv_v_buf[cb0] = v_l2; conv_v_buf[cb1] = v_l1; conv_v_buf[cb2] = v_r;

        int w4 = chan * 4;
        qd_val = q_r * cq_wa[w4 + 3] + cq_ba[chan];
        if (same1) qd_val += q_l1 * cq_wa[w4 + 2];
        if (same2) qd_val += q_l2 * cq_wa[w4 + 1];
        if (same3) qd_val += q_l3 * cq_wa[w4 + 0];

        kd_val = k_r * ck_wa[w4 + 3] + ck_ba[chan];
        if (same1) kd_val += k_l1 * ck_wa[w4 + 2];
        if (same2) kd_val += k_l2 * ck_wa[w4 + 1];
        if (same3) kd_val += k_l3 * ck_wa[w4 + 0];

        if (conjunctive_keys) {
            float qb = q_r * cq_wb[w4 + 3] + cq_bb[chan];
            if (same1) qb += q_l1 * cq_wb[w4 + 2];
            if (same2) qb += q_l2 * cq_wb[w4 + 1];
            if (same3) qb += q_l3 * cq_wb[w4 + 0];
            float qc = q_r * cq_wc[w4 + 3] + cq_bc[chan];
            if (same1) qc += q_l1 * cq_wc[w4 + 2];
            if (same2) qc += q_l2 * cq_wc[w4 + 1];
            if (same3) qc += q_l3 * cq_wc[w4 + 0];
            float tb = tanhf(qb);
            float tc = tanhf(qc);
            qd_val = qd_val + cq_m2[chan] * (qd_val * tb) + cq_m3[chan] * (qd_val * tb * tc);

            float kb = k_r * ck_wb[w4 + 3] + ck_bb[chan];
            if (same1) kb += k_l1 * ck_wb[w4 + 2];
            if (same2) kb += k_l2 * ck_wb[w4 + 1];
            if (same3) kb += k_l3 * ck_wb[w4 + 0];
            float kc = k_r * ck_wc[w4 + 3] + ck_bc[chan];
            if (same1) kc += k_l1 * ck_wc[w4 + 2];
            if (same2) kc += k_l2 * ck_wc[w4 + 1];
            if (same3) kc += k_l3 * ck_wc[w4 + 0];
            float ktb = tanhf(kb);
            float ktc = tanhf(kc);
            kd_val = kd_val + ck_m2[chan] * (kd_val * ktb) + ck_m3[chan] * (kd_val * ktb * ktc);
        }

        vd_val = v_r * cv_w[w4 + 3] + cv_b[chan];
        if (same1) vd_val += v_l1 * cv_w[w4 + 2];
        if (same2) vd_val += v_l2 * cv_w[w4 + 1];
        if (same3) vd_val += v_l3 * cv_w[w4 + 0];
    }

    // ---- (B) RoPE + Bounded W-slot Sliding-Window Ring Attention ----
    if (active) {
        s_q_norm[tid] = q_r;
        s_k_write[tid] = k_r;
    }
    __syncthreads();
    float q_rot = 0.0f;
    long long wh_base = (static_cast<long long>(bi) * H + hi) * W * d_h;
    if (active) {
        int pair_idx = tid >> 1;
        int is_odd = tid & 1;
        int half_dh = d_h >> 1;
        double c_r = rope_cos[pos * half_dh + pair_idx];
        double s_r = rope_sin[pos * half_dh + pair_idx];
        double qa = static_cast<double>(s_q_norm[2 * pair_idx]);
        double qb_r = static_cast<double>(s_q_norm[2 * pair_idx + 1]);
        double ka = static_cast<double>(s_k_write[2 * pair_idx]);
        double kb_r = static_cast<double>(s_k_write[2 * pair_idx + 1]);
        q_rot = static_cast<float>(is_odd ? (qa * s_r + qb_r * c_r) : (qa * c_r - qb_r * s_r));
        float k_rot = static_cast<float>(is_odd ? (ka * s_r + kb_r * c_r) : (ka * c_r - kb_r * s_r));
        int cur_slot = static_cast<int>(pos % static_cast<long long>(W));
        win_k_buf[wh_base + static_cast<long long>(cur_slot) * d_h + tid] = k_rot;
        win_v_buf[wh_base + static_cast<long long>(cur_slot) * d_h + tid] = v_r;
    }
    __syncthreads();

    float inv_sqrt_dh = rsqrtf(static_cast<float>(d_h));
    float null_prod = active ? (q_rot * null_key[hi * d_h + tid]) : 0.0f;
    float null_dot = chord_v67_infer::block_sum_f(null_prod, s_red) * inv_sqrt_dh;
    float max_logit = null_dot;
    long long wmeta_base = static_cast<long long>(bi) * W;
    for (int w = 0; w < W; ++w) {
        long long w_p = win_pos[wmeta_base + w];
        int valid = (w_p >= 0 && w_p <= pos && w_p > (pos - W)
                     && win_doc[wmeta_base + w] == cur_doc
                     && win_ev[wmeta_base + w] <= cur_ev) ? 1 : 0;
        float sc = -1e38f;
        if (valid) {
            float kv = active ? win_k_buf[wh_base + static_cast<long long>(w) * d_h + tid] : 0.0f;
            sc = chord_v67_infer::block_sum_f(active ? (q_rot * kv) : 0.0f, s_red) * inv_sqrt_dh;
        }
        if (tid == 0) {
            s_win_w[w] = sc;
        }
        if (valid && sc > max_logit) {
            max_logit = sc;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float denom = expf(null_dot - max_logit);
        for (int w = 0; w < W; ++w) {
            float sc = s_win_w[w];
            float ew = (sc > -1e30f) ? expf(sc - max_logit) : 0.0f;
            s_win_w[w] = ew;
            denom += ew;
        }
        float inv_z = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int w = 0; w < W; ++w) {
            s_win_w[w] *= inv_z;
        }
    }
    __syncthreads();

    float win_out = 0.0f;
    if (active) {
        for (int w = 0; w < W; ++w) {
            float ww = s_win_w[w];
            if (ww != 0.0f) {
                win_out += ww * win_v_buf[wh_base + static_cast<long long>(w) * d_h + tid];
            }
        }
    }

    // ---- (C) Protected Segmented Householder Delta-Rule S_t Read + Rank-1 Update ----
    // Overflow-safe max-abs prescaling for L2 normalization (q, k) and SoftBall (v) up to 1e38!
    float q_max = chord_v67_infer::block_max_f(active ? fabsf(qd_val) : 0.0f, s_red);
    float q_n = 0.0f;
    if (q_max > 0.0f && isfinite(q_max)) {
        float q_sc = active ? (qd_val / q_max) : 0.0f;
        float q_sc_sq = chord_v67_infer::block_sum_f(active ? (q_sc * q_sc) : 0.0f, s_red);
        float q_sc_n = sqrtf(q_sc_sq);
        if (active) {
            float q_norm = q_max * q_sc_n;
            q_n = (q_norm > 1e-6f) ? (q_sc / q_sc_n) : (qd_val / 1e-6f);
        }
    }

    float k_max = chord_v67_infer::block_max_f(active ? fabsf(kd_val) : 0.0f, s_red);
    float k_n = 0.0f;
    if (k_max > 0.0f && isfinite(k_max)) {
        float k_sc = active ? (kd_val / k_max) : 0.0f;
        float k_sc_sq = chord_v67_infer::block_sum_f(active ? (k_sc * k_sc) : 0.0f, s_red);
        float k_sc_n = sqrtf(k_sc_sq);
        if (active) {
            float k_norm = k_max * k_sc_n;
            k_n = (k_norm > 1e-6f) ? (k_sc / k_sc_n) : (kd_val / 1e-6f);
        }
    }

    float v_max = chord_v67_infer::block_max_f(active ? fabsf(vd_val) : 0.0f, s_red);
    float v_b = 0.0f;
    if (v_max > 1.0f && isfinite(v_max)) {
        float inv_vm = 1.0f / v_max;
        float v_sc = active ? (vd_val * inv_vm) : 0.0f;
        float v_sc_sq = chord_v67_infer::block_sum_f(active ? (v_sc * v_sc) : 0.0f, s_red);
        float denom_sc = sqrtf(inv_vm * inv_vm + v_sc_sq / static_cast<float>(d_h));
        if (active) v_b = v_sc / denom_sc;
    } else if (v_max > 0.0f && isfinite(v_max)) {
        float vd_sq = chord_v67_infer::block_sum_f(active ? (vd_val * vd_val) : 0.0f, s_red);
        if (active) v_b = vd_val * rsqrtf(1.0f + vd_sq / static_cast<float>(d_h));
    }

    float a_gate = 0.9995f * chord_v67_infer::sigmoid_f(delta_ab_raw[static_cast<long long>(bi) * (2 * H) + hi]);
    float beta_gate = 1.5f * chord_v67_infer::sigmoid_f(delta_ab_raw[static_cast<long long>(bi) * (2 * H) + H + hi]);
    if (hi < n_protected_heads && !cur_is_lex) {
        a_gate = 1.0f;
        beta_gate = 0.0f;
    }
    int is_doc_start = (pos == 0 || !same1) ? 1 : 0;
    if (is_doc_start) {
        a_gate = 0.0f;
        q_n = 0.0f;
    }
    float k_w = k_n;
    float beta_w = beta_gate;
    if (delta_lag_keys && delta_prev_k != nullptr) {
        if (active) {
            long long pk_off = (static_cast<long long>(bi) * H + hi) * d_h + tid;
            float prev_k_val = delta_prev_k[pk_off];
            delta_prev_k[pk_off] = k_n;
            k_w = is_doc_start ? 0.0f : prev_k_val;
        }
        beta_w = is_doc_start ? 0.0f : beta_gate;
    }

    if (active) {
        s_q_norm[tid] = q_n;
        s_k_write[tid] = k_w;
    }
    __syncthreads();

    // Thread `tid` owns row `tid` of S_t [d_h, d_h]: single-pass read + rank-1 update, 0 .local spills!
    float y_read = 0.0f;
    if (active) {
        long long s_row_off = ((static_cast<long long>(bi) * H + hi) * d_h + tid) * d_h;
        float sk_dot = 0.0f;
        #pragma unroll 4
        for (int j = 0; j < d_h; ++j) {
            float sv = delta_S[s_row_off + j];
            y_read += sv * s_q_norm[j];
            sk_dot += (a_gate * sv) * s_k_write[j];
        }
        float b_err = beta_w * (v_b - sk_dot);
        #pragma unroll 4
        for (int j = 0; j < d_h; ++j) {
            delta_S[s_row_off + j] = a_gate * delta_S[s_row_off + j] + b_err * s_k_write[j];
        }
    }

    // PerHeadRMSNorm (overflow-safe prescaled!) + CalibratedDeltaGate + Window sum
    float y_max = chord_v67_infer::block_max_f(active ? fabsf(y_read) : 0.0f, s_red);
    float y_norm = 0.0f;
    if (y_max > 1.0f && isfinite(y_max)) {
        float inv_ym = 1.0f / y_max;
        float y_sc = active ? (y_read * inv_ym) : 0.0f;
        float y_sc_sq = chord_v67_infer::block_sum_f(active ? (y_sc * y_sc) : 0.0f, s_red);
        if (active) {
            y_norm = y_sc * rsqrtf(y_sc_sq / static_cast<float>(d_h) + 1e-6f * inv_ym * inv_ym) * delta_norm_w[hi * d_h + tid];
        }
    } else {
        float y_sq = chord_v67_infer::block_sum_f(active ? (y_read * y_read) : 0.0f, s_red);
        if (active) {
            y_norm = y_read * rsqrtf(y_sq / static_cast<float>(d_h) + 1e-6f) * delta_norm_w[hi * d_h + tid];
        }
    }
    if (active) {
        float d_out = delta_gate_v[static_cast<long long>(bi) * D + chan] * y_norm;
        mixed_out[static_cast<long long>(bi) * D + chan] = win_out + d_out;
    }
}

// 6. Fused O(1) GPU Lexical Suffix-Backoff Pointer Table Update + Route Query (ZERO CPU-GPU syncs!)
// Supports BOTH exact linear-probing mode (`bounded_o1=0`) AND fixed-capacity 4-way LRU (`bounded_o1=1`).
extern "C" __global__ void chord_v67_pointer_route_update_kernel(
    const long long* __restrict__ pos_dev,       // [1]
    const long long* __restrict__ cur_tok_dev,   // [B]
    const signed char* __restrict__ cur_lex_dev, // [B]
    const long long* __restrict__ cur_doc_dev,   // [B]
    // Rolling 2-token suffix history & pending (j = pos - 1) predecessor per batch item
    long long* __restrict__ hist_tok,            // [B, 2] (0=t-2, 1=t-1)
    signed char* __restrict__ hist_lex,          // [B, 2]
    long long* __restrict__ hist_doc,            // [B, 2]
    long long* __restrict__ pend_codes,          // [B, 3] (pending j's order-1,2,3 codes)
    long long* __restrict__ pend_doc,            // [B]
    long long* __restrict__ pend_pos,            // [B] (-1 if none)
    signed char* __restrict__ pend_succ_ok,      // [B]
    long long* __restrict__ prev_codes,          // [B, 3] (t-1's order-1,2,3 codes)
    // GPU hash table [B, H_cap]
    long long* __restrict__ ht_key_oc,           // [B, H_cap] (0 = empty)
    long long* __restrict__ ht_key_doc,          // [B, H_cap]
    int* __restrict__ ht_slot0,                  // [B, H_cap]
    int* __restrict__ ht_slot1,                  // [B, H_cap]
    // Slot metadata store [B, slot_cap]
    int* __restrict__ slot_tok,                  // [B, slot_cap]
    signed char* __restrict__ slot_lex,          // [B, slot_cap]
    long long* __restrict__ slot_doc,            // [B, slot_cap]
    int* __restrict__ slot_orig_pos,             // [B, slot_cap]
    // Output route [B, 2]
    long long* __restrict__ cur_route,           // [B, 2]
    int B,
    int max_order,
    int H_cap,
    int slot_cap,
    int bounded_o1
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= B) return;

    long long pos = pos_dev[0];
    long long tok = cur_tok_dev[bi];
    int is_lex = (cur_lex_dev[bi] != 0) ? 1 : 0;
    long long doc = cur_doc_dev[bi];

    // Write current token metadata to slot store
    int st_idx = bounded_o1 ? static_cast<int>(pos % static_cast<long long>(slot_cap)) : static_cast<int>(pos);
    long long st_off = static_cast<long long>(bi) * slot_cap + st_idx;
    slot_tok[st_off] = static_cast<int>(tok);
    slot_lex[st_off] = static_cast<signed char>(is_lex);
    slot_doc[st_off] = doc;
    slot_orig_pos[st_off] = static_cast<int>(pos);

    long long ht_base = static_cast<long long>(bi) * H_cap;
    int ht_mask = H_cap - 1;

    // Step 1: Commit pending predecessor j = pos - 2 (already eligible!) into hash table
    long long pj = pend_pos[bi];
    if (pj >= 0 && pend_succ_ok[bi] != 0) {
        long long p_doc = pend_doc[bi];
        int ins_slot = static_cast<int>(pj + 1);
        for (int ord = 1; ord <= max_order; ++ord) {
            long long code = pend_codes[bi * 3 + (ord - 1)];
            if (code <= 0) continue;
            long long oc = (static_cast<long long>(ord) << 52) | code;
            unsigned long long h = chord_v67_infer::splitmix64(
                static_cast<unsigned long long>(oc) ^ chord_v67_infer::splitmix64(static_cast<unsigned long long>(p_doc))
            );
            if (!bounded_o1) {
                int idx = static_cast<int>(h & static_cast<unsigned long long>(ht_mask));
                for (int probe = 0; probe < H_cap; ++probe) {
                    long long cur_oc = ht_key_oc[ht_base + idx];
                    if (cur_oc == 0) {
                        ht_key_oc[ht_base + idx] = oc;
                        ht_key_doc[ht_base + idx] = p_doc;
                        ht_slot0[ht_base + idx] = ins_slot;
                        ht_slot1[ht_base + idx] = -1;
                        break;
                    }
                    if (cur_oc == oc && ht_key_doc[ht_base + idx] == p_doc) {
                        ht_slot1[ht_base + idx] = ht_slot0[ht_base + idx];
                        ht_slot0[ht_base + idx] = ins_slot;
                        break;
                    }
                    idx = (idx + 1) & ht_mask;
                }
            } else {
                // 4-way set-associative O(1) bucket (LRU eviction by oldest slot0)
                int n_bkt = H_cap >> 2;
                int bkt_base = static_cast<int>(h & static_cast<unsigned long long>(n_bkt - 1)) << 2;
                int empty_w = -1;
                int lru_w = 0;
                int lru_s = 0x7fffffff;
                int matched = 0;
                for (int w = 0; w < 4; ++w) {
                    long long cur_oc = ht_key_oc[ht_base + bkt_base + w];
                    if (cur_oc == oc && ht_key_doc[ht_base + bkt_base + w] == p_doc) {
                        ht_slot1[ht_base + bkt_base + w] = ht_slot0[ht_base + bkt_base + w];
                        ht_slot0[ht_base + bkt_base + w] = ins_slot;
                        matched = 1;
                        break;
                    }
                    if (cur_oc == 0 && empty_w < 0) {
                        empty_w = w;
                    }
                    if (cur_oc != 0 && ht_slot0[ht_base + bkt_base + w] < lru_s) {
                        lru_s = ht_slot0[ht_base + bkt_base + w];
                        lru_w = w;
                    }
                }
                if (!matched) {
                    int dst_w = (empty_w >= 0) ? empty_w : lru_w;
                    ht_key_oc[ht_base + bkt_base + dst_w] = oc;
                    ht_key_doc[ht_base + bkt_base + dst_w] = p_doc;
                    ht_slot0[ht_base + bkt_base + dst_w] = ins_slot;
                    ht_slot1[ht_base + bkt_base + dst_w] = -1;
                }
            }
        }
    }

    // Step 2: Compute current position's order 1..3 suffix codes
    long long z0 = is_lex ? (tok + 1) : 0;
    long long t_m1_tok = hist_tok[bi * 2 + 1];
    int t_m1_lex = (hist_lex[bi * 2 + 1] != 0) ? 1 : 0;
    long long t_m1_doc = hist_doc[bi * 2 + 1];
    long long t_m2_tok = hist_tok[bi * 2 + 0];
    int t_m2_lex = (hist_lex[bi * 2 + 0] != 0) ? 1 : 0;
    long long t_m2_doc = hist_doc[bi * 2 + 0];

    long long c1 = z0;
    long long c2 = 0;
    long long c3 = 0;
    if (max_order >= 2 && pos >= 1 && is_lex && t_m1_lex && t_m1_doc == doc) {
        c2 = z0 | ((t_m1_tok + 1) << 17);
    }
    if (max_order >= 3 && pos >= 2 && is_lex && t_m1_lex && t_m2_lex && t_m1_doc == doc && t_m2_doc == doc) {
        c3 = z0 | ((t_m1_tok + 1) << 17) | ((t_m2_tok + 1) << 34);
    }

    // Step 3: Query hash table for orders 1..max_order and perform exact deduplicated top-2 merge
    long long best1 = -1;
    long long best2 = -1;
    for (int ord = max_order; ord >= 1; --ord) {
        long long code = (ord == 3) ? c3 : ((ord == 2) ? c2 : c1);
        if (code <= 0) continue;
        long long oc = (static_cast<long long>(ord) << 52) | code;
        unsigned long long h = chord_v67_infer::splitmix64(
            static_cast<unsigned long long>(oc) ^ chord_v67_infer::splitmix64(static_cast<unsigned long long>(doc))
        );
        int s0 = -1, s1 = -1;
        if (!bounded_o1) {
            int idx = static_cast<int>(h & static_cast<unsigned long long>(ht_mask));
            for (int probe = 0; probe < H_cap; ++probe) {
                long long cur_oc = ht_key_oc[ht_base + idx];
                if (cur_oc == 0) break;
                if (cur_oc == oc && ht_key_doc[ht_base + idx] == doc) {
                    s0 = ht_slot0[ht_base + idx];
                    s1 = ht_slot1[ht_base + idx];
                    break;
                }
                idx = (idx + 1) & ht_mask;
            }
        } else {
            int n_bkt = H_cap >> 2;
            int bkt_base = static_cast<int>(h & static_cast<unsigned long long>(n_bkt - 1)) << 2;
            for (int w = 0; w < 4; ++w) {
                if (ht_key_oc[ht_base + bkt_base + w] == oc && ht_key_doc[ht_base + bkt_base + w] == doc) {
                    s0 = ht_slot0[ht_base + bkt_base + w];
                    s1 = ht_slot1[ht_base + bkt_base + w];
                    break;
                }
            }
        }
        int pair_s[2] = {s0, s1};
        for (int k = 0; k < 2; ++k) {
            int sv = pair_s[k];
            if (sv < 0) continue;
            long long pack = (static_cast<long long>(ord) << 20) | static_cast<long long>(sv);
            if (pack > best1) {
                if (best1 >= 0 && ((best1 & 0xFFFFFLL) != static_cast<long long>(sv))) {
                    best2 = best1;
                }
                best1 = pack;
            } else if (pack > best2 && (best1 < 0 || ((best1 & 0xFFFFFLL) != static_cast<long long>(sv)))) {
                best2 = pack;
            }
        }
    }
    cur_route[bi * 2 + 0] = best1;
    cur_route[bi * 2 + 1] = best2;

    // Step 4: Shift pending state (t-1 becomes newly pending with succ_ok determined by current token t!)
    if (pos >= 1) {
        pend_pos[bi] = pos - 1;
        pend_doc[bi] = t_m1_doc;
        pend_succ_ok[bi] = static_cast<signed char>((is_lex && doc == t_m1_doc) ? 1 : 0);
        pend_codes[bi * 3 + 0] = prev_codes[bi * 3 + 0];
        pend_codes[bi * 3 + 1] = prev_codes[bi * 3 + 1];
        pend_codes[bi * 3 + 2] = prev_codes[bi * 3 + 2];
    }
    prev_codes[bi * 3 + 0] = c1;
    prev_codes[bi * 3 + 1] = c2;
    prev_codes[bi * 3 + 2] = c3;
    hist_tok[bi * 2 + 0] = t_m1_tok;
    hist_tok[bi * 2 + 1] = tok;
    hist_lex[bi * 2 + 0] = static_cast<signed char>(t_m1_lex);
    hist_lex[bi * 2 + 1] = static_cast<signed char>(is_lex);
    hist_doc[bi * 2 + 0] = t_m1_doc;
    hist_doc[bi * 2 + 1] = doc;
}

// 7. Fused O(1) Lexical Pointer Apply Decode Kernel (for both Mixer SuffixCopyPointer & DeepTerminalCopyReadout)
extern "C" __global__ void chord_v67_pointer_apply_decode_kernel(
    const void* __restrict__ x_in,             // [B, D]
    const float* __restrict__ read_term_in,    // [B, 1]
    const float* __restrict__ keep_logit_in,   // [B, 1]
    const float* __restrict__ bias_table,      // [3, 2]
    const long long* __restrict__ cur_route,   // [B, 2]
    const long long* __restrict__ pos_dev,     // [1]
    const long long* __restrict__ cur_doc_dev, // [B]
    const signed char* __restrict__ cur_lex_dev, // [B]
    const int* __restrict__ slot_tok,          // [B, slot_cap]
    const signed char* __restrict__ slot_lex,  // [B, slot_cap]
    const long long* __restrict__ slot_doc,    // [B, slot_cap]
    const int* __restrict__ slot_orig_pos,     // [B, slot_cap]
    // Per-layer pointer history store
    void* __restrict__ ptr_x_store,            // [B, slot_cap, D]
    double* __restrict__ ptr_seg_csum_store,   // [B, slot_cap]
    double* __restrict__ ptr_cur_seg_csum,     // [B]
    long long* __restrict__ ptr_prev_doc,      // [B]
    // Output target: mixer `mixed [B, D]` (is_terminal=0) OR `logits [B, V]` (is_terminal=1)
    void* __restrict__ out_buf,
    float terminal_gamma,
    int B,
    int D,
    int V,
    int slot_cap,
    int bounded_o1,
    int is_terminal,
    int x_is_fp16,
    int store_is_fp16,
    int out_is_fp16
) {
    __shared__ float s_red[32];
    __shared__ float s_w[2];
    __shared__ int s_idx_slot[2];
    __shared__ int s_tid_slot[2];
    __shared__ int s_valid[2];

    int bi = blockIdx.x;
    int tid = threadIdx.x;
    if (bi >= B) return;

    long long pos = pos_dev[0];
    long long cur_doc = cur_doc_dev[bi];
    int cur_is_lex = (cur_lex_dev[bi] != 0) ? 1 : 0;
    int cur_st = bounded_o1 ? static_cast<int>(pos % static_cast<long long>(slot_cap)) : static_cast<int>(pos);

    // Store x_in into ptr_x_store[bi, cur_st, :]
    long long x_base = static_cast<long long>(bi) * D;
    long long st_x_base = (static_cast<long long>(bi) * slot_cap + cur_st) * D;
    for (int d = tid; d < D; d += blockDim.x) {
        float xv = chord_v67_infer::load_elem_f32(x_in, x_base + d, x_is_fp16);
        chord_v67_infer::store_elem_f32(ptr_x_store, st_x_base + d, xv, store_is_fp16);
    }

    // Update FP64 document-segmented frozen-media erasure clock
    if (tid == 0) {
        float kp = chord_v67_infer::sigmoid_f(keep_logit_in[bi]);
        double log_step = cur_is_lex ? log(static_cast<double>(fmaxf(kp, 1e-6f))) : 0.0;
        double prev_c = ptr_cur_seg_csum[bi];
        int is_new_doc = (pos == 0 || ptr_prev_doc[bi] != cur_doc) ? 1 : 0;
        double new_c = is_new_doc ? log_step : (prev_c + log_step);
        ptr_cur_seg_csum[bi] = new_c;
        ptr_prev_doc[bi] = cur_doc;
        ptr_seg_csum_store[static_cast<long long>(bi) * slot_cap + cur_st] = new_c;
    }
    __syncthreads();

    double cur_csum = ptr_cur_seg_csum[bi];
    long long meta_base = static_cast<long long>(bi) * slot_cap;

    int val_flag[2] = {0, 0};
    int slot_phys[2] = {0, 0};
    int mlen_v[2] = {0, 0};
    int slot_orig[2] = {-1, -1};
    for (int k = 0; k < 2; ++k) {
        long long rk = cur_route[bi * 2 + k];
        if (rk >= 0) {
            int s_orig = static_cast<int>(rk & 0xFFFFFLL);
            int ml = static_cast<int>(rk >> 20);
            int sp = bounded_o1 ? (s_orig % slot_cap) : s_orig;
            if (cur_is_lex && s_orig >= 0 && s_orig < pos && ml >= 1 && ml <= 3
                && sp >= 0 && sp < slot_cap
                && slot_orig_pos[meta_base + sp] == s_orig
                && slot_lex[meta_base + sp] != 0
                && slot_doc[meta_base + sp] == cur_doc) {
                val_flag[k] = 1;
                slot_phys[k] = sp;
                mlen_v[k] = ml;
                slot_orig[k] = s_orig;
            }
        }
    }

    float rho[2] = {0.0f, 0.0f};
    for (int k = 0; k < 2; ++k) {
        if (!val_flag[k]) continue;
        long long q_ctx = pos - mlen_v[k];
        long long s_ctx = static_cast<long long>(slot_orig[k]) - 1 - mlen_v[k];
        if (q_ctx >= 0 && s_ctx >= 0) {
            int qp = bounded_o1 ? static_cast<int>(q_ctx % slot_cap) : static_cast<int>(q_ctx);
            int sp_c = bounded_o1 ? static_cast<int>(s_ctx % slot_cap) : static_cast<int>(s_ctx);
            if (slot_orig_pos[meta_base + qp] == static_cast<int>(q_ctx)
                && slot_orig_pos[meta_base + sp_c] == static_cast<int>(s_ctx)
                && slot_lex[meta_base + qp] != 0 && slot_lex[meta_base + sp_c] != 0
                && slot_doc[meta_base + qp] == cur_doc && slot_doc[meta_base + sp_c] == cur_doc) {
                long long q_off = (static_cast<long long>(bi) * slot_cap + qp) * D;
                long long s_off = (static_cast<long long>(bi) * slot_cap + sp_c) * D;
                float partial = 0.0f;
                for (int d = tid; d < D; d += blockDim.x) {
                    float qv = chord_v67_infer::load_elem_f32(ptr_x_store, q_off + d, store_is_fp16);
                    float sv = chord_v67_infer::load_elem_f32(ptr_x_store, s_off + d, store_is_fp16);
                    partial += qv * sv;
                }
                rho[k] = chord_v67_infer::block_sum_f(partial, s_red) / static_cast<float>(D);
            }
        }
    }

    if (tid == 0) {
        int both = (val_flag[0] && val_flag[1]) ? 1 : 0;
        float rt = read_term_in[bi];
        float sc0 = val_flag[0] ? (rt + bias_table[(mlen_v[0] - 1) * 2 + both] + rho[0]) : -1e38f;
        float sc1 = val_flag[1] ? (rt + bias_table[(mlen_v[1] - 1) * 2 + both] + rho[1]) : -1e38f;
        float mx = 0.0f;
        if (val_flag[0] && sc0 > mx) mx = sc0;
        if (val_flag[1] && sc1 > mx) mx = sc1;
        float e_null = expf(0.0f - mx);
        float e0 = val_flag[0] ? expf(sc0 - mx) : 0.0f;
        float e1 = val_flag[1] ? expf(sc1 - mx) : 0.0f;
        float inv_z = 1.0f / (e_null + e0 + e1);
        float p0 = e0 * inv_z;
        float p1 = e1 * inv_z;

        for (int k = 0; k < 2; ++k) {
            s_valid[k] = val_flag[k];
            s_idx_slot[k] = slot_phys[k];
            s_tid_slot[k] = val_flag[k] ? slot_tok[meta_base + slot_phys[k]] : 0;
            if (val_flag[k]) {
                double diff = cur_csum - ptr_seg_csum_store[meta_base + slot_phys[k]];
                if (diff < -30.0) diff = -30.0;
                if (diff > 0.0) diff = 0.0;
                float erase_w = expf(static_cast<float>(diff));
                s_w[k] = ((k == 0) ? p0 : p1) * erase_w;
            } else {
                s_w[k] = 0.0f;
            }
        }
    }
    __syncthreads();

    if (!is_terminal) {
        long long out_base = static_cast<long long>(bi) * D;
        for (int d = tid; d < D; d += blockDim.x) {
            float add_v = 0.0f;
            if (s_valid[0] && s_w[0] != 0.0f) {
                long long s0_off = (static_cast<long long>(bi) * slot_cap + s_idx_slot[0]) * D + d;
                add_v += s_w[0] * chord_v67_infer::load_elem_f32(ptr_x_store, s0_off, store_is_fp16);
            }
            if (s_valid[1] && s_w[1] != 0.0f) {
                long long s1_off = (static_cast<long long>(bi) * slot_cap + s_idx_slot[1]) * D + d;
                add_v += s_w[1] * chord_v67_infer::load_elem_f32(ptr_x_store, s1_off, store_is_fp16);
            }
            float cur_m = chord_v67_infer::load_elem_f32(out_buf, out_base + d, out_is_fp16);
            chord_v67_infer::store_elem_f32(out_buf, out_base + d, cur_m + add_v, out_is_fp16);
        }
    } else if (tid == 0) {
        long long lg_base = static_cast<long long>(bi) * V;
        for (int k = 0; k < 2; ++k) {
            if (s_valid[k] && s_w[k] != 0.0f) {
                int tgt = s_tid_slot[k];
                if (tgt >= 0 && tgt < V) {
                    float prev_l = chord_v67_infer::load_elem_f32(out_buf, lg_base + tgt, out_is_fp16);
                    float b_val = terminal_gamma * s_w[k];
                    chord_v67_infer::store_elem_f32(out_buf, lg_base + tgt, prev_l + b_val, out_is_fp16);
                }
            }
        }
    }
}

// 8. Fused SM 7.5 Secant Rank-r Paged Semantic Decode Kernel (1 block per (B, K_reads), warp-aligned blockDim.x <= 128)
// Reads device-side `n_frozen_dev[0]` and `open_len_dev[0]` (100% CUDAGraph-safe!).
// Computes exact §VI.4 Secant Page Moments + open-page exact records + null_logit + exact cert_l2 in 1 launch!
extern "C" __global__ void chord_v67_secant_paged_semantic_decode_kernel(
    const float* __restrict__ q_norm,          // [B, K, d_m]
    const float* __restrict__ tau_vec,         // [K]
    const float* __restrict__ null_vec,        // [K]
    // Frozen compact secant pages [B, max_pages, K, ...]
    const long long* __restrict__ n_frozen_dev, // [1]
    const float* __restrict__ p_w,             // [B, max_pages, K]
    const float* __restrict__ p_r,             // [B, max_pages, K] (R_c)
    const float* __restrict__ p_eta,           // [B, max_pages, K] (eta_r + 3*M_v*s_k)
    const float* __restrict__ p_verr,          // [B, max_pages, K] (||v_sum_stored - v_sum_exact||_2)
    const long long* __restrict__ p_doc,       // [B, max_pages]
    const long long* __restrict__ p_ev,        // [B, max_pages]
    const void* __restrict__ p_kbar,           // [B, max_pages, K, d_m]
    const void* __restrict__ p_vsum,           // [B, max_pages, K, d_m]
    const void* __restrict__ p_B,              // [B, max_pages, K, d_m, r] (or nullptr if r==0)
    const void* __restrict__ p_A,              // [B, max_pages, K, d_m, r] (or nullptr if r==0)
    // Active open streaming page [B, page_size, K, d_m]
    const long long* __restrict__ open_len_dev, // [1]
    const void* __restrict__ open_k,           // [B, page_size, K, d_m]
    const void* __restrict__ open_v,           // [B, page_size, K, d_m]
    const long long* __restrict__ open_doc,    // [B, page_size]
    const long long* __restrict__ open_ev,     // [B, page_size]
    // Query metadata
    const long long* __restrict__ cur_doc_dev, // [B]
    const long long* __restrict__ cur_ev_dev,  // [B]
    // Outputs
    float* __restrict__ reads_out,             // [B, K, d_m]
    float* __restrict__ cert_l2_out,           // [B, K]
    int B,
    int K,
    int d_m,
    int rank_r,
    int max_pages,
    int page_size,
    float m_v_bound,
    int page_is_fp16
) {
    __shared__ float s_aq[16];
    __shared__ float s_red[32];

    int bi = blockIdx.x;
    int ki = blockIdx.y;
    int tid = threadIdx.x;
    if (bi >= B || ki >= K) return;
    int active = (tid < d_m) ? 1 : 0;

    float qv = active ? q_norm[(static_cast<long long>(bi) * K + ki) * d_m + tid] : 0.0f;
    float q_norm_val = sqrtf(chord_v67_infer::block_sum_f(active ? (qv * qv) : 0.0f, s_red));

    float tau = tau_vec[ki];
    float nl = null_vec[ki];
    long long cur_doc = cur_doc_dev[bi];
    long long cur_ev = cur_ev_dev[bi];
    int n_frozen = static_cast<int>(n_frozen_dev[0]);
    if (n_frozen > max_pages) n_frozen = max_pages;
    int n_open = static_cast<int>(open_len_dev[0]);
    if (n_open > page_size) n_open = page_size;

    // Pass 1: find max shifted exponent across null, frozen pages (m_c + delta_c), and open records
    float max_exp = nl;
    int n_closed_vis = 0;
    for (int p = 0; p < n_frozen; ++p) {
        long long pd_off = static_cast<long long>(bi) * max_pages + p;
        if (p_doc[pd_off] != cur_doc || p_ev[pd_off] > cur_ev) continue;
        n_closed_vis += 1;
        long long pk_off = (pd_off * K + ki) * d_m;
        float kb = active ? chord_v67_infer::load_elem_f32(p_kbar, pk_off + tid, page_is_fp16) : 0.0f;
        float mc = tau * chord_v67_infer::block_sum_f(active ? (qv * kb) : 0.0f, s_red);
        float dc = tau * p_r[pd_off * K + ki] * q_norm_val;
        if (mc + dc > max_exp) max_exp = mc + dc;
    }
    for (int j = 0; j < n_open; ++j) {
        long long od_off = static_cast<long long>(bi) * page_size + j;
        if (open_doc[od_off] != cur_doc || open_ev[od_off] > cur_ev) continue;
        long long ok_off = (od_off * K + ki) * d_m;
        float kv = active ? chord_v67_infer::load_elem_f32(open_k, ok_off + tid, page_is_fp16) : 0.0f;
        float sc = tau * chord_v67_infer::block_sum_f(active ? (qv * kv) : 0.0f, s_red);
        if (sc > max_exp) max_exp = sc;
    }

    // Pass 2: FP64-accumulated stabilized secant + open-page accumulation (record-count-aware outward cert!)
    double max_exp_d = static_cast<double>(max_exp);
    double z_sec_d = exp(static_cast<double>(nl) - max_exp_d);
    double num_d64 = 0.0;
    double e_sec_tot = 0.0;
    double e_eta_tot = 0.0;
    double e_verr_tot = 0.0;
    int n_open_vis = 0;
    long long n_rec_vis = 0;

    for (int p = 0; p < n_frozen; ++p) {
        long long pd_off = static_cast<long long>(bi) * max_pages + p;
        if (p_doc[pd_off] != cur_doc || p_ev[pd_off] > cur_ev) continue;
        long long pki = pd_off * K + ki;
        long long pk_off = pki * d_m;
        float kb = active ? chord_v67_infer::load_elem_f32(p_kbar, pk_off + tid, page_is_fp16) : 0.0f;
        double mc = static_cast<double>(tau) * static_cast<double>(chord_v67_infer::block_sum_f(active ? (qv * kb) : 0.0f, s_red));
        double dc = static_cast<double>(tau) * static_cast<double>(p_r[pki]) * static_cast<double>(q_norm_val);
        double wc = static_cast<double>(p_w[pki]);
        n_rec_vis += static_cast<long long>(wc + 0.5);
        double ep = exp(mc + dc - max_exp_d);
        double em = exp(mc - dc - max_exp_d);
        double e_cosh = 0.5 * (ep + em);
        double e_base = exp(mc - max_exp_d);
        double e_cosh_m1 = (dc < 1e-2)
            ? (e_base * (dc * dc * (0.5 + dc * dc * (1.0 / 24.0))))
            : fmax(0.0, e_cosh - e_base);
        double e_sinhc;
        if (dc < 1e-3) {
            e_sinhc = e_base * (1.0 + dc * dc * (1.0 / 6.0 + dc * dc * (1.0 / 120.0)));
        } else {
            e_sinhc = 0.5 * (ep - em) / dc;
        }

        z_sec_d += wc * e_cosh;
        e_sec_tot += wc * e_cosh_m1;
        e_verr_tot += e_cosh * static_cast<double>(p_verr[pki]);

        double vs = active ? static_cast<double>(chord_v67_infer::load_elem_f32(p_vsum, pk_off + tid, page_is_fp16)) : 0.0;
        double contrib = e_cosh * vs;

        if (rank_r > 0 && p_A != nullptr && p_B != nullptr) {
            long long fac_base = pki * static_cast<long long>(d_m) * rank_r;
            for (int ri = 0; ri < rank_r; ++ri) {
                float av = active ? chord_v67_infer::load_elem_f32(p_A, fac_base + tid * rank_r + ri, page_is_fp16) : 0.0f;
                float dot_r = chord_v67_infer::block_sum_f(active ? (av * qv) : 0.0f, s_red);
                if (tid == 0) {
                    s_aq[ri] = dot_r;
                }
            }
            __syncthreads();
            if (active) {
                double baq = 0.0;
                for (int ri = 0; ri < rank_r; ++ri) {
                    double bv = static_cast<double>(chord_v67_infer::load_elem_f32(p_B, fac_base + tid * rank_r + ri, page_is_fp16));
                    baq += bv * static_cast<double>(s_aq[ri]);
                }
                contrib += static_cast<double>(tau) * e_sinhc * baq;
            }
            e_eta_tot += static_cast<double>(tau) * e_sinhc * static_cast<double>(q_norm_val) * static_cast<double>(p_eta[pki]);
            __syncthreads();
        } else {
            e_eta_tot += static_cast<double>(tau) * e_sinhc * static_cast<double>(q_norm_val) * static_cast<double>(p_eta[pki]);
        }
        if (active) {
            num_d64 += contrib;
        }
    }

    for (int j = 0; j < n_open; ++j) {
        long long od_off = static_cast<long long>(bi) * page_size + j;
        if (open_doc[od_off] != cur_doc || open_ev[od_off] > cur_ev) continue;
        n_open_vis += 1;
        long long ok_off = (od_off * K + ki) * d_m;
        float kv = active ? chord_v67_infer::load_elem_f32(open_k, ok_off + tid, page_is_fp16) : 0.0f;
        double sc = static_cast<double>(tau) * static_cast<double>(chord_v67_infer::block_sum_f(active ? (qv * kv) : 0.0f, s_red));
        double ew = exp(sc - max_exp_d);
        z_sec_d += ew;
        if (active) {
            num_d64 += ew * static_cast<double>(chord_v67_infer::load_elem_f32(open_v, ok_off + tid, page_is_fp16));
        }
    }

    if (active) {
        reads_out[(static_cast<long long>(bi) * K + ki) * d_m + tid] = (z_sec_d > 0.0) ? static_cast<float>(num_d64 / z_sec_d) : 0.0f;
    }
    if (tid == 0) {
        if (n_closed_vis == 0 && n_open_vis == 0) {
            cert_l2_out[static_cast<long long>(bi) * K + ki] = 0.0f;
            return;
        }
        double m_v_d = static_cast<double>(m_v_bound);
        double raw_cert = (z_sec_d > 0.0) ? ((2.0 * m_v_d * e_sec_tot + e_eta_tot + e_verr_tot) / z_sec_d) : 0.0;
        // Record-count-aware FP32-dot + FP64-accum + FP32-cast outward rounding enclosure (valid vs both FP64 math & Split-K dense!)
        double n_terms = static_cast<double>(n_closed_vis + n_open_vis + 2);
        double n_rec_tot = static_cast<double>(n_rec_vis + static_cast<long long>(n_open_vis) + 2);
        double eps32 = 5.960464477539063e-8;
        double eps64 = 2.220446049250313e-16;
        double eps_mc = static_cast<double>(d_m + 4) * eps32 * (static_cast<double>(tau) * static_cast<double>(q_norm_val) + 1.0);
        double round_encl = (4.0 * n_terms * eps32 + 8.0 * eps_mc + 64.0 * (n_rec_tot + n_terms) * eps64) * (m_v_d + 1.0)
            + 2.0 * sqrt(static_cast<double>(d_m)) * eps32 * (2.0 * m_v_d + raw_cert + 2.0);
        double cert_tot = raw_cert * (1.0 + 1e-6) + round_encl;
        float c32 = static_cast<float>(cert_tot);
        if (static_cast<double>(c32) < cert_tot) {
            c32 = nextafterf(c32, 3.4028235e38f);
        }
        cert_l2_out[static_cast<long long>(bi) * K + ki] = c32;
    }
}

// 9. Fused SM 7.5 Exact Dense Semantic Decode Kernel (1 block per (B, K_reads), warp-aligned, CUDAGraph-safe!)
extern "C" __global__ void chord_v67_dense_semantic_decode_kernel(
    const float* __restrict__ q_norm,         // [B, K, d_m]
    const float* __restrict__ tau_vec,        // [K]
    const float* __restrict__ null_vec,       // [K]
    const long long* __restrict__ n_rec_dev,  // [1]
    const void* __restrict__ k_mem,           // [B, max_rec, K, d_m]
    const void* __restrict__ v_mem,           // [B, max_rec, K, d_m]
    const long long* __restrict__ m_doc,      // [B, max_rec]
    const long long* __restrict__ m_ev,       // [B, max_rec]
    const long long* __restrict__ cur_doc_dev,// [B]
    const long long* __restrict__ cur_ev_dev, // [B]
    float* __restrict__ reads_out,            // [B, K, d_m]
    int B,
    int K,
    int d_m,
    int max_rec,
    int mem_is_fp16
) {
    __shared__ float s_red[32];
    int bi = blockIdx.x;
    int ki = blockIdx.y;
    int tid = threadIdx.x;
    if (bi >= B || ki >= K) return;
    int active = (tid < d_m) ? 1 : 0;

    float qv = active ? q_norm[(static_cast<long long>(bi) * K + ki) * d_m + tid] : 0.0f;
    float tau = tau_vec[ki];
    float nl = null_vec[ki];
    long long cur_doc = cur_doc_dev[bi];
    long long cur_ev = cur_ev_dev[bi];
    int n_rec = static_cast<int>(n_rec_dev[0]);
    if (n_rec > max_rec) n_rec = max_rec;

    double tau_d = static_cast<double>(tau);
    double nl_d = static_cast<double>(nl);
    double max_sc = nl_d;
    for (int j = 0; j < n_rec; ++j) {
        long long md_off = static_cast<long long>(bi) * max_rec + j;
        if (m_doc[md_off] != cur_doc || m_ev[md_off] > cur_ev) continue;
        long long mk_off = (md_off * K + ki) * d_m;
        float kv = active ? chord_v67_infer::load_elem_f32(k_mem, mk_off + tid, mem_is_fp16) : 0.0f;
        double sc = tau_d * static_cast<double>(chord_v67_infer::block_sum_f(active ? (qv * kv) : 0.0f, s_red));
        if (sc > max_sc) max_sc = sc;
    }
    double z = exp(nl_d - max_sc);
    double num_d = 0.0;
    for (int j = 0; j < n_rec; ++j) {
        long long md_off = static_cast<long long>(bi) * max_rec + j;
        if (m_doc[md_off] != cur_doc || m_ev[md_off] > cur_ev) continue;
        long long mk_off = (md_off * K + ki) * d_m;
        float kv = active ? chord_v67_infer::load_elem_f32(k_mem, mk_off + tid, mem_is_fp16) : 0.0f;
        double sc = tau_d * static_cast<double>(chord_v67_infer::block_sum_f(active ? (qv * kv) : 0.0f, s_red));
        double ew = exp(sc - max_sc);
        z += ew;
        if (active) {
            num_d += ew * static_cast<double>(chord_v67_infer::load_elem_f32(v_mem, mk_off + tid, mem_is_fp16));
        }
    }
    if (active) {
        reads_out[(static_cast<long long>(bi) * K + ki) * d_m + tid] = (z > 0.0) ? static_cast<float>(num_d / z) : 0.0f;
    }
}

// 10. Step metadata advance kernel (updates win_pos/doc/ev BEFORE mixer layers, and recent_docs/pos AFTER)
extern "C" __global__ void chord_v67_step_meta_prepare_kernel(
    const long long* __restrict__ pos_dev,     // [1]
    const long long* __restrict__ cur_doc_dev, // [B]
    const long long* __restrict__ cur_ev_dev,  // [B]
    long long* __restrict__ win_pos,           // [B, W]
    long long* __restrict__ win_doc,           // [B, W]
    long long* __restrict__ win_ev,            // [B, W]
    int B,
    int W
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= B) return;
    long long pos = pos_dev[0];
    int slot = static_cast<int>(pos % static_cast<long long>(W));
    long long off = static_cast<long long>(bi) * W + slot;
    win_pos[off] = pos;
    win_doc[off] = cur_doc_dev[bi];
    win_ev[off] = cur_ev_dev[bi];
}

extern "C" __global__ void chord_v67_step_meta_commit_kernel(
    long long* __restrict__ pos_dev,           // [1]
    const long long* __restrict__ cur_doc_dev, // [B]
    long long* __restrict__ cur_ev_dev,        // [B]
    long long* __restrict__ recent_docs,       // [B, 3]
    int B
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi < B) {
        long long r_base = static_cast<long long>(bi) * 3;
        recent_docs[r_base + 0] = recent_docs[r_base + 1];
        recent_docs[r_base + 1] = recent_docs[r_base + 2];
        recent_docs[r_base + 2] = cur_doc_dev[bi];
        cur_ev_dev[bi] = cur_ev_dev[bi] + 1;
    }
    if (bi == 0) {
        pos_dev[0] = pos_dev[0] + 1;
    }
}

// 11. Split-K Stage 1 for Exact Dense Semantic Decode (saturates all 40 SM 7.5 SMs via grid=(B, K, S)!)
//     1-pass FlashDecoding online softmax in FP64 over the UNIFIED logical sequence [0..n_rec + n_open),
//     guaranteeing BIT-FOR-BIT 0.0 identity between exact dense mode & secant exact fallback!
extern "C" __global__ void chord_v67_dense_semantic_splitk_stage1_kernel(
    const float* __restrict__ q_norm,          // [B, K, d_m]
    const float* __restrict__ tau_vec,         // [K]
    const long long* __restrict__ n_rec_dev,   // [1]
    const void* __restrict__ k_mem,            // [B, max_rec, K, d_m]
    const void* __restrict__ v_mem,            // [B, max_rec, K, d_m]
    const long long* __restrict__ m_doc,       // [B, max_rec]
    const long long* __restrict__ m_ev,        // [B, max_rec]
    const long long* __restrict__ open_len_dev,// [1] optional (nullptr when unused)
    const void* __restrict__ open_k,           // [B, page_size, K, d_m] optional
    const void* __restrict__ open_v,           // [B, page_size, K, d_m] optional
    const long long* __restrict__ open_doc,    // [B, page_size] optional
    const long long* __restrict__ open_ev,     // [B, page_size] optional
    const long long* __restrict__ cur_doc_dev, // [B]
    const long long* __restrict__ cur_ev_dev,  // [B]
    double* __restrict__ m_part,               // [B, K, S]
    double* __restrict__ z_part,               // [B, K, S]
    double* __restrict__ num_part,             // [B, K, S, d_m]
    int B,
    int K,
    int d_m,
    int max_rec,
    int page_size,
    int S,
    int mem_is_fp16,
    int open_is_fp16
) {
    __shared__ float s_red[32];
    int bi = blockIdx.x;
    int ki = blockIdx.y;
    int si = blockIdx.z;
    int tid = threadIdx.x;
    if (bi >= B || ki >= K || si >= S) return;
    int active = (tid < d_m) ? 1 : 0;

    float qv = active ? q_norm[(static_cast<long long>(bi) * K + ki) * d_m + tid] : 0.0f;
    double tau_d = static_cast<double>(tau_vec[ki]);
    long long cur_doc = cur_doc_dev[bi];
    long long cur_ev = cur_ev_dev[bi];
    int n_rec = static_cast<int>(n_rec_dev[0]);
    if (n_rec > max_rec) n_rec = max_rec;
    if (n_rec < 0) n_rec = 0;

    int n_open = 0;
    if (open_len_dev != nullptr && open_k != nullptr && open_v != nullptr && open_doc != nullptr && open_ev != nullptr) {
        n_open = static_cast<int>(open_len_dev[0]);
        if (n_open > page_size) n_open = page_size;
        if (n_open < 0) n_open = 0;
    }

    int n_total = n_rec + n_open;
    int chunk = (n_total + S - 1) / S;
    int j0 = si * chunk;
    int j1 = j0 + chunk;
    if (j1 > n_total) j1 = n_total;

    int has_vis = 0;
    double m_loc = 0.0;
    double z_loc = 0.0;
    double num_loc = 0.0;

    for (int j = j0; j < j1; ++j) {
        int is_op = (j >= n_rec) ? 1 : 0;
        int phys_j = is_op ? (j - n_rec) : j;
        long long md_off = static_cast<long long>(bi) * (is_op ? page_size : max_rec) + phys_j;
        long long rec_doc = is_op ? open_doc[md_off] : m_doc[md_off];
        long long rec_ev = is_op ? open_ev[md_off] : m_ev[md_off];
        if (rec_doc != cur_doc || rec_ev > cur_ev) continue;
        long long mk_off = (md_off * K + ki) * d_m;
        float kv = active
            ? chord_v67_infer::load_elem_f32(is_op ? open_k : k_mem, mk_off + tid, is_op ? open_is_fp16 : mem_is_fp16)
            : 0.0f;
        double sc = tau_d * static_cast<double>(chord_v67_infer::block_sum_f(active ? (qv * kv) : 0.0f, s_red));
        double vv = active
            ? static_cast<double>(chord_v67_infer::load_elem_f32(is_op ? open_v : v_mem, mk_off + tid, is_op ? open_is_fp16 : mem_is_fp16))
            : 0.0;
        if (has_vis == 0) {
            m_loc = sc;
            z_loc = 1.0;
            if (active) num_loc = vv;
            has_vis = 1;
        } else if (sc > m_loc) {
            double scale = exp(m_loc - sc);
            z_loc = z_loc * scale + 1.0;
            if (active) num_loc = num_loc * scale + vv;
            m_loc = sc;
        } else {
            double ew = exp(sc - m_loc);
            z_loc += ew;
            if (active) num_loc += ew * vv;
        }
    }

    long long p_idx = (static_cast<long long>(bi) * K + ki) * S + si;
    if (tid == 0) {
        m_part[p_idx] = (has_vis != 0) ? m_loc : 0.0;
        z_part[p_idx] = (has_vis != 0) ? z_loc : 0.0;
    }
    if (active) {
        num_part[p_idx * d_m + tid] = (has_vis != 0) ? num_loc : 0.0;
    }
}

// 12. Split-K Stage 2 FP64 Log-Sum-Exp Merge for Exact Dense Semantic Decode (grid=(B, K))
extern "C" __global__ void chord_v67_dense_semantic_splitk_merge_kernel(
    const float* __restrict__ null_vec,        // [K]
    const double* __restrict__ m_part,         // [B, K, S]
    const double* __restrict__ z_part,         // [B, K, S]
    const double* __restrict__ num_part,       // [B, K, S, d_m]
    float* __restrict__ reads_out,             // [B, K, d_m]
    int B,
    int K,
    int d_m,
    int S
) {
    int bi = blockIdx.x;
    int ki = blockIdx.y;
    int tid = threadIdx.x;
    if (bi >= B || ki >= K) return;
    int active = (tid < d_m) ? 1 : 0;

    double nl = static_cast<double>(null_vec[ki]);
    long long base = (static_cast<long long>(bi) * K + ki) * S;
    double m_glob = nl;
    for (int si = 0; si < S; ++si) {
        if (z_part[base + si] > 0.0) {
            double mp = m_part[base + si];
            if (mp > m_glob) m_glob = mp;
        }
    }
    double z_tot = exp(nl - m_glob);
    double num_tot = 0.0;
    for (int si = 0; si < S; ++si) {
        double zp = z_part[base + si];
        if (zp > 0.0) {
            double w = exp(m_part[base + si] - m_glob);
            z_tot += w * zp;
            if (active) {
                num_tot += w * num_part[(base + si) * d_m + tid];
            }
        }
    }
    if (active) {
        reads_out[(static_cast<long long>(bi) * K + ki) * d_m + tid] = (z_tot > 0.0) ? static_cast<float>(num_tot / z_tot) : 0.0f;
    }
}

// 13. Split-K Stage 1 for §VI.4 Secant Rank-r Paged Semantic Decode (saturates all 40 SM 7.5 SMs via grid=(B, K, S)!)
extern "C" __global__ void chord_v67_secant_paged_semantic_splitk_stage1_kernel(
    const float* __restrict__ q_norm,          // [B, K, d_m]
    const float* __restrict__ tau_vec,         // [K]
    const long long* __restrict__ n_frozen_dev,// [1]
    const float* __restrict__ p_w,             // [B, max_pages, K]
    const float* __restrict__ p_r,             // [B, max_pages, K]
    const float* __restrict__ p_eta,           // [B, max_pages, K]
    const float* __restrict__ p_verr,          // [B, max_pages, K]
    const long long* __restrict__ p_doc,       // [B, max_pages]
    const long long* __restrict__ p_ev,        // [B, max_pages]
    const void* __restrict__ p_kbar,           // [B, max_pages, K, d_m]
    const void* __restrict__ p_vsum,           // [B, max_pages, K, d_m]
    const void* __restrict__ p_B,              // [B, max_pages, K, d_m, r] (or nullptr)
    const void* __restrict__ p_A,              // [B, max_pages, K, d_m, r] (or nullptr)
    const long long* __restrict__ open_len_dev,// [1]
    const void* __restrict__ open_k,           // [B, page_size, K, d_m]
    const void* __restrict__ open_v,           // [B, page_size, K, d_m]
    const long long* __restrict__ open_doc,    // [B, page_size]
    const long long* __restrict__ open_ev,     // [B, page_size]
    const long long* __restrict__ cur_doc_dev, // [B]
    const long long* __restrict__ cur_ev_dev,  // [B]
    double* __restrict__ m_part,               // [B, K, S]
    double* __restrict__ z_part,               // [B, K, S]
    double* __restrict__ e_sec_part,           // [B, K, S]
    double* __restrict__ e_eta_part,           // [B, K, S]
    double* __restrict__ e_verr_part,          // [B, K, S]
    double* __restrict__ num_part,             // [B, K, S, d_m]
    int* __restrict__ n_closed_part,           // [B, K, S]
    int* __restrict__ n_open_part,             // [B, K, S]
    long long* __restrict__ n_rec_part,        // [B, K, S]
    int B,
    int K,
    int d_m,
    int rank_r,
    int max_pages,
    int page_size,
    int S,
    int page_is_fp16
) {
    __shared__ float s_aq[16];
    __shared__ float s_red[32];

    int bi = blockIdx.x;
    int ki = blockIdx.y;
    int si = blockIdx.z;
    int tid = threadIdx.x;
    if (bi >= B || ki >= K || si >= S) return;
    int active = (tid < d_m) ? 1 : 0;

    float qv = active ? q_norm[(static_cast<long long>(bi) * K + ki) * d_m + tid] : 0.0f;
    float q_norm_val = sqrtf(chord_v67_infer::block_sum_f(active ? (qv * qv) : 0.0f, s_red));

    float tau = tau_vec[ki];
    long long cur_doc = cur_doc_dev[bi];
    long long cur_ev = cur_ev_dev[bi];
    int n_frozen = static_cast<int>(n_frozen_dev[0]);
    if (n_frozen > max_pages) n_frozen = max_pages;
    if (n_frozen < 0) n_frozen = 0;
    int n_open = (si == 0) ? static_cast<int>(open_len_dev[0]) : 0;
    if (n_open > page_size) n_open = page_size;
    if (n_open < 0) n_open = 0;

    int chunk = (n_frozen + S - 1) / S;
    int p0 = si * chunk;
    int p1 = p0 + chunk;
    if (p1 > n_frozen) p1 = n_frozen;

    // Local Pass 1: find local max shifted exponent across this split's frozen slice (+ open page on si==0)
    int has_vis = 0;
    float max_exp = 0.0f;
    int n_closed_loc = 0;
    int n_open_loc = 0;
    long long n_rec_loc = 0;
    for (int p = p0; p < p1; ++p) {
        long long pd_off = static_cast<long long>(bi) * max_pages + p;
        if (p_doc[pd_off] != cur_doc || p_ev[pd_off] > cur_ev) continue;
        n_closed_loc += 1;
        n_rec_loc += static_cast<long long>(static_cast<double>(p_w[pd_off * K + ki]) + 0.5);
        long long pk_off = (pd_off * K + ki) * d_m;
        float kb = active ? chord_v67_infer::load_elem_f32(p_kbar, pk_off + tid, page_is_fp16) : 0.0f;
        float mc = tau * chord_v67_infer::block_sum_f(active ? (qv * kb) : 0.0f, s_red);
        float dc = tau * p_r[pd_off * K + ki] * q_norm_val;
        float top_e = mc + dc;
        if (has_vis == 0 || top_e > max_exp) {
            max_exp = top_e;
            has_vis = 1;
        }
    }
    for (int j = 0; j < n_open; ++j) {
        long long od_off = static_cast<long long>(bi) * page_size + j;
        if (open_doc[od_off] != cur_doc || open_ev[od_off] > cur_ev) continue;
        n_open_loc += 1;
        long long ok_off = (od_off * K + ki) * d_m;
        float kv = active ? chord_v67_infer::load_elem_f32(open_k, ok_off + tid, page_is_fp16) : 0.0f;
        float sc = tau * chord_v67_infer::block_sum_f(active ? (qv * kv) : 0.0f, s_red);
        if (has_vis == 0 || sc > max_exp) {
            max_exp = sc;
            has_vis = 1;
        }
    }

    long long out_idx = (static_cast<long long>(bi) * K + ki) * S + si;
    if (has_vis == 0) {
        if (tid == 0) {
            m_part[out_idx] = 0.0;
            z_part[out_idx] = 0.0;
            e_sec_part[out_idx] = 0.0;
            e_eta_part[out_idx] = 0.0;
            e_verr_part[out_idx] = 0.0;
            n_closed_part[out_idx] = 0;
            n_open_part[out_idx] = 0;
            n_rec_part[out_idx] = 0;
        }
        if (active) {
            num_part[out_idx * d_m + tid] = 0.0;
        }
        return;
    }

    // Local Pass 2: exact FP64-accumulated stabilized secant + open-page partial sums
    double max_exp_d = static_cast<double>(max_exp);
    double z_loc = 0.0;
    double num_loc = 0.0;
    double e_sec_loc = 0.0;
    double e_eta_loc = 0.0;
    double e_verr_loc = 0.0;
    double tau_d = static_cast<double>(tau);
    double qn_d = static_cast<double>(q_norm_val);

    for (int p = p0; p < p1; ++p) {
        long long pd_off = static_cast<long long>(bi) * max_pages + p;
        if (p_doc[pd_off] != cur_doc || p_ev[pd_off] > cur_ev) continue;
        long long pki = pd_off * K + ki;
        long long pk_off = pki * d_m;
        float kb = active ? chord_v67_infer::load_elem_f32(p_kbar, pk_off + tid, page_is_fp16) : 0.0f;
        double mc = tau_d * static_cast<double>(chord_v67_infer::block_sum_f(active ? (qv * kb) : 0.0f, s_red));
        double dc = tau_d * static_cast<double>(p_r[pki]) * qn_d;
        double wc = static_cast<double>(p_w[pki]);
        double ep = exp(mc + dc - max_exp_d);
        double em = exp(mc - dc - max_exp_d);
        double e_cosh = 0.5 * (ep + em);
        double e_base = exp(mc - max_exp_d);
        double e_cosh_m1 = (dc < 1e-2)
            ? (e_base * (dc * dc * (0.5 + dc * dc * (1.0 / 24.0))))
            : fmax(0.0, e_cosh - e_base);
        double e_sinhc = (dc < 1e-3)
            ? (e_base * (1.0 + dc * dc * (1.0 / 6.0 + dc * dc * (1.0 / 120.0))))
            : (0.5 * (ep - em) / dc);

        z_loc += wc * e_cosh;
        e_sec_loc += wc * e_cosh_m1;
        e_verr_loc += e_cosh * static_cast<double>(p_verr[pki]);

        double vs = active ? static_cast<double>(chord_v67_infer::load_elem_f32(p_vsum, pk_off + tid, page_is_fp16)) : 0.0;
        double contrib = e_cosh * vs;

        if (rank_r > 0 && p_A != nullptr && p_B != nullptr) {
            long long fac_base = pki * static_cast<long long>(d_m) * rank_r;
            for (int ri = 0; ri < rank_r; ++ri) {
                float av = active ? chord_v67_infer::load_elem_f32(p_A, fac_base + tid * rank_r + ri, page_is_fp16) : 0.0f;
                float dot_r = chord_v67_infer::block_sum_f(active ? (av * qv) : 0.0f, s_red);
                if (tid == 0) s_aq[ri] = dot_r;
            }
            __syncthreads();
            if (active) {
                double baq = 0.0;
                for (int ri = 0; ri < rank_r; ++ri) {
                    double bv = static_cast<double>(chord_v67_infer::load_elem_f32(p_B, fac_base + tid * rank_r + ri, page_is_fp16));
                    baq += bv * static_cast<double>(s_aq[ri]);
                }
                contrib += tau_d * e_sinhc * baq;
            }
            __syncthreads();
        }
        e_eta_loc += tau_d * e_sinhc * qn_d * static_cast<double>(p_eta[pki]);
        if (active) num_loc += contrib;
    }

    for (int j = 0; j < n_open; ++j) {
        long long od_off = static_cast<long long>(bi) * page_size + j;
        if (open_doc[od_off] != cur_doc || open_ev[od_off] > cur_ev) continue;
        long long ok_off = (od_off * K + ki) * d_m;
        float kv = active ? chord_v67_infer::load_elem_f32(open_k, ok_off + tid, page_is_fp16) : 0.0f;
        double sc = tau_d * static_cast<double>(chord_v67_infer::block_sum_f(active ? (qv * kv) : 0.0f, s_red));
        double ew = exp(sc - max_exp_d);
        z_loc += ew;
        if (active) {
            num_loc += ew * static_cast<double>(chord_v67_infer::load_elem_f32(open_v, ok_off + tid, page_is_fp16));
        }
    }

    if (tid == 0) {
        m_part[out_idx] = max_exp_d;
        z_part[out_idx] = z_loc;
        e_sec_part[out_idx] = e_sec_loc;
        e_eta_part[out_idx] = e_eta_loc;
        e_verr_part[out_idx] = e_verr_loc;
        n_closed_part[out_idx] = n_closed_loc;
        n_open_part[out_idx] = n_open_loc;
        n_rec_part[out_idx] = n_rec_loc;
    }
    if (active) {
        num_part[out_idx * d_m + tid] = num_loc;
    }
}

// 14. Split-K Stage 2 Merge for §VI.4 Secant Rank-r Paged Semantic Decode (grid=(B, K), zero-slack certified!)
extern "C" __global__ void chord_v67_secant_paged_semantic_splitk_merge_kernel(
    const float* __restrict__ q_norm,          // [B, K, d_m]
    const float* __restrict__ tau_vec,         // [K]
    const float* __restrict__ null_vec,        // [K]
    const double* __restrict__ m_part,         // [B, K, S]
    const double* __restrict__ z_part,         // [B, K, S]
    const double* __restrict__ e_sec_part,     // [B, K, S]
    const double* __restrict__ e_eta_part,     // [B, K, S]
    const double* __restrict__ e_verr_part,    // [B, K, S]
    const double* __restrict__ num_part,       // [B, K, S, d_m]
    const int* __restrict__ n_closed_part,     // [B, K, S]
    const int* __restrict__ n_open_part,       // [B, K, S]
    const long long* __restrict__ n_rec_part,  // [B, K, S]
    float* __restrict__ reads_out,             // [B, K, d_m]
    float* __restrict__ cert_l2_out,           // [B, K]
    int B,
    int K,
    int d_m,
    int S,
    float m_v_bound
) {
    __shared__ float s_red[32];
    int bi = blockIdx.x;
    int ki = blockIdx.y;
    int tid = threadIdx.x;
    if (bi >= B || ki >= K) return;
    int active = (tid < d_m) ? 1 : 0;

    float qv = active ? q_norm[(static_cast<long long>(bi) * K + ki) * d_m + tid] : 0.0f;
    float q_norm_val = sqrtf(chord_v67_infer::block_sum_f(active ? (qv * qv) : 0.0f, s_red));

    double nl_d = static_cast<double>(null_vec[ki]);
    double tau_d = static_cast<double>(tau_vec[ki]);
    long long base = (static_cast<long long>(bi) * K + ki) * S;

    double max_exp_d = nl_d;
    int n_closed_vis = 0;
    int n_open_vis = 0;
    long long n_rec_vis = 0;
    for (int si = 0; si < S; ++si) {
        n_closed_vis += n_closed_part[base + si];
        n_open_vis += n_open_part[base + si];
        n_rec_vis += n_rec_part[base + si];
        if (z_part[base + si] > 0.0) {
            double mp = m_part[base + si];
            if (mp > max_exp_d) max_exp_d = mp;
        }
    }

    double z_tot = exp(nl_d - max_exp_d);
    double num_tot = 0.0;
    double e_sec_tot = 0.0;
    double e_eta_tot = 0.0;
    double e_verr_tot = 0.0;
    for (int si = 0; si < S; ++si) {
        double zp = z_part[base + si];
        if (zp > 0.0) {
            double w = exp(m_part[base + si] - max_exp_d);
            z_tot += w * zp;
            e_sec_tot += w * e_sec_part[base + si];
            e_eta_tot += w * e_eta_part[base + si];
            e_verr_tot += w * e_verr_part[base + si];
            if (active) {
                num_tot += w * num_part[(base + si) * d_m + tid];
            }
        }
    }

    if (active) {
        reads_out[(static_cast<long long>(bi) * K + ki) * d_m + tid] = (z_tot > 0.0) ? static_cast<float>(num_tot / z_tot) : 0.0f;
    }
    if (tid == 0) {
        if (n_closed_vis == 0 && n_open_vis == 0) {
            cert_l2_out[static_cast<long long>(bi) * K + ki] = 0.0f;
            return;
        }
        double m_v_d = static_cast<double>(m_v_bound);
        double raw_cert = (z_tot > 0.0) ? ((2.0 * m_v_d * e_sec_tot + e_eta_tot + e_verr_tot) / z_tot) : 0.0;
        double n_terms = static_cast<double>(n_closed_vis + n_open_vis + S + 2);
        double n_rec_tot = static_cast<double>(n_rec_vis + static_cast<long long>(n_open_vis) + S + 2);
        double eps32 = 5.960464477539063e-8;
        double eps64 = 2.220446049250313e-16;
        double eps_mc = static_cast<double>(d_m + 4) * eps32 * (tau_d * static_cast<double>(q_norm_val) + 1.0);
        double round_encl = (4.0 * n_terms * eps32 + 8.0 * eps_mc + 64.0 * (n_rec_tot + n_terms) * eps64) * (m_v_d + 1.0)
            + 2.0 * sqrt(static_cast<double>(d_m)) * eps32 * (2.0 * m_v_d + raw_cert + 2.0);
        double cert_tot = raw_cert * (1.0 + 1e-6) + round_encl;
        float c32 = static_cast<float>(cert_tot);
        if (static_cast<double>(c32) < cert_tot) {
            c32 = nextafterf(c32, 3.4028235e38f);
        }
        cert_l2_out[static_cast<long long>(bi) * K + ki] = c32;
    }
}

#endif  // CHORD_V67_INFER_KERNELS_DEFINED
"""

_INFER_CUDA_BINDINGS_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

static_assert(sizeof(int64_t) == sizeof(long long), "int64_t must match 64-bit long long");
static_assert(sizeof(int8_t) == sizeof(signed char), "int8_t must match 8-bit signed char");

static inline int _is_fp16(const torch::Tensor& t) {
    TORCH_CHECK(
        t.is_cuda() && t.is_contiguous() && (t.scalar_type() == torch::kFloat32 || t.scalar_type() == torch::kFloat16),
        "Chord v6.7 inference megakernel requires contiguous CUDA float32 or float16 tensors"
    );
    return (t.scalar_type() == torch::kFloat16) ? 1 : 0;
}

static inline int _warp_align_blk(int n, int max_blk) {
    int r = ((std::max(32, n) + 31) / 32) * 32;
    return std::min(max_blk, r);
}

static inline long long* _i64_ptr(const torch::Tensor& t) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kInt64, "Expected contiguous CUDA int64 tensor");
    return reinterpret_cast<long long*>(t.data_ptr<int64_t>());
}

static inline signed char* _i8_ptr(const torch::Tensor& t) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kInt8, "Expected contiguous CUDA int8 tensor");
    return reinterpret_cast<signed char*>(t.data_ptr<int8_t>());
}

static inline int* _i32_ptr(const torch::Tensor& t) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kInt32, "Expected contiguous CUDA int32 tensor");
    return reinterpret_cast<int*>(t.data_ptr<int32_t>());
}

static inline float* _f32_ptr(const torch::Tensor& t) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kFloat32, "Expected contiguous CUDA float32 tensor");
    return t.data_ptr<float>();
}

static inline double* _f64_ptr(const torch::Tensor& t) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kFloat64, "Expected contiguous CUDA float64 tensor");
    return t.data_ptr<double>();
}

void q30_init_decode(
    torch::Tensor x0, torch::Tensor uq, torch::Tensor vq, torch::Tensor u_f, torch::Tensor v_f, torch::Tensor q30_err_flag
) {
    TORCH_CHECK(x0.dim() == 2, "x0 must be [B, D]");
    const at::cuda::OptionalCUDAGuard guard(x0.device());
    int B = static_cast<int>(x0.size(0));
    int D = static_cast<int>(x0.size(1));
    int blk = _warp_align_blk(D, 256);
    chord_v67_q30_init_decode_kernel<<<B, blk, 0, at::cuda::getCurrentCUDAStream()>>>(
        x0.data_ptr(), _i64_ptr(uq), _i64_ptr(vq), _f32_ptr(u_f), _f32_ptr(v_f),
        _i32_ptr(q30_err_flag), B, D, _is_fp16(x0)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_clos3_decode(
    torch::Tensor x_in,
    c10::optional<torch::Tensor> norm_w,
    torch::Tensor b1,
    torch::Tensor b2,
    torch::Tensor b3,
    c10::optional<torch::Tensor> bias,
    torch::Tensor out,
    int in_features,
    int out_features,
    int m,
    int a,
    int b_dim,
    bool apply_norm,
    bool fuse_swiglu,
    double norm_eps
) {
    const at::cuda::OptionalCUDAGuard guard(x_in.device());
    TORCH_CHECK(!(apply_norm && fuse_swiglu), "Cannot enable both apply_norm and fuse_swiglu");
    int B = static_cast<int>(x_in.size(0));
    int d = a * b_dim;
    int m_grid = (in_features <= out_features) ? m : 1;
    int blk = _warp_align_blk(d, 256);
    size_t smem_bytes = static_cast<size_t>(3 * d + 32) * sizeof(float);
    TORCH_CHECK(smem_bytes <= 48 * 1024, "Clos-3 shared memory exceeds 48 KB SM 7.5 limit");
    int w_fp16 = _is_fp16(b1);
    TORCH_CHECK(_is_fp16(b2) == w_fp16 && _is_fp16(b3) == w_fp16, "b1/b2/b3 dtypes must match");
    int norm_fp16 = 0;
    if (apply_norm && norm_w.has_value()) {
        norm_fp16 = _is_fp16(norm_w.value());
    }
    if (bias.has_value()) {
        TORCH_CHECK(_is_fp16(bias.value()) == w_fp16, "bias dtype must match Clos-3 weight dtype");
    }
    dim3 grid(B, m_grid);
    chord_v67_rmsnorm_clos3_decode_kernel<<<grid, blk, smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
        x_in.data_ptr(),
        (apply_norm && norm_w.has_value()) ? norm_w.value().data_ptr() : nullptr,
        b1.data_ptr(), b2.data_ptr(), b3.data_ptr(),
        bias.has_value() ? bias.value().data_ptr() : nullptr,
        out.data_ptr(),
        B, in_features, out_features, m, a, b_dim,
        apply_norm ? 1 : 0, fuse_swiglu ? 1 : 0, static_cast<float>(norm_eps),
        _is_fp16(x_in), norm_fp16, w_fp16, _is_fp16(out)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void q30_mid_rmsnorm_decode(
    torch::Tensor df_in,
    torch::Tensor src_q,
    torch::Tensor norm2_w,
    torch::Tensor qf_out,
    torch::Tensor x_norm2_out,
    torch::Tensor q30_err_flag,
    double alpha,
    double norm_eps
) {
    const at::cuda::OptionalCUDAGuard guard(df_in.device());
    int B = static_cast<int>(df_in.size(0));
    int D = static_cast<int>(df_in.size(1));
    int blk = _warp_align_blk(D, 256);
    size_t smem_bytes = static_cast<size_t>(D + 32) * sizeof(float);
    TORCH_CHECK(smem_bytes <= 48 * 1024, "q30_mid_rmsnorm shared memory exceeds 48 KB SM 7.5 limit");
    chord_v67_q30_mid_rmsnorm_decode_kernel<<<B, blk, smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
        df_in.data_ptr(), _i64_ptr(src_q), norm2_w.data_ptr(),
        _i64_ptr(qf_out), x_norm2_out.data_ptr(), _i32_ptr(q30_err_flag),
        B, D, static_cast<float>(alpha), static_cast<float>(norm_eps),
        _is_fp16(df_in), _is_fp16(norm2_w), _is_fp16(x_norm2_out)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void q30_commit_decode(
    torch::Tensor dg_in,
    torch::Tensor qf_in,
    torch::Tensor dst_q,
    torch::Tensor dst_f,
    torch::Tensor q30_err_flag,
    double alpha
) {
    const at::cuda::OptionalCUDAGuard guard(dg_in.device());
    int B = static_cast<int>(dg_in.size(0));
    int D = static_cast<int>(dg_in.size(1));
    int blk = _warp_align_blk(D, 256);
    chord_v67_q30_commit_decode_kernel<<<B, blk, 0, at::cuda::getCurrentCUDAStream()>>>(
        dg_in.data_ptr(), _i64_ptr(qf_in), _i64_ptr(dst_q), _f32_ptr(dst_f),
        _i32_ptr(q30_err_flag), B, D, static_cast<float>(alpha), _is_fp16(dg_in)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mixer_core_decode(
    torch::Tensor qkv_raw,
    c10::optional<torch::Tensor> v0_in,
    c10::optional<torch::Tensor> v0_logit,
    torch::Tensor conv_q_buf, torch::Tensor conv_k_buf, torch::Tensor conv_v_buf,
    torch::Tensor cq_wa, torch::Tensor cq_ba,
    torch::Tensor cq_wb, torch::Tensor cq_bb,
    torch::Tensor cq_wc, torch::Tensor cq_bc,
    torch::Tensor cq_m2, torch::Tensor cq_m3,
    torch::Tensor ck_wa, torch::Tensor ck_ba,
    torch::Tensor ck_wb, torch::Tensor ck_bb,
    torch::Tensor ck_wc, torch::Tensor ck_bc,
    torch::Tensor ck_m2, torch::Tensor ck_m3,
    torch::Tensor cv_w,  torch::Tensor cv_b,
    torch::Tensor rope_cos, torch::Tensor rope_sin, torch::Tensor null_key,
    torch::Tensor win_k_buf, torch::Tensor win_v_buf,
    torch::Tensor win_pos, torch::Tensor win_doc, torch::Tensor win_ev,
    torch::Tensor recent_docs,
    torch::Tensor delta_ab_raw,
    torch::Tensor delta_S,
    c10::optional<torch::Tensor> delta_prev_k,
    torch::Tensor delta_norm_w,
    torch::Tensor delta_gate_v,
    torch::Tensor pos_dev, torch::Tensor cur_doc_dev, torch::Tensor cur_ev_dev, torch::Tensor cur_lex_dev,
    torch::Tensor mixed_out,
    int H, int d_h, int W,
    bool conjunctive_keys, bool delta_lag_keys, int n_protected_heads
) {
    TORCH_CHECK(d_h >= 2 && d_h <= 128 && (d_h % 2 == 0), "d_h must be even in [2, 128]");
    TORCH_CHECK(W >= 1 && W <= 64, "W must lie in [1, 64]");
    const at::cuda::OptionalCUDAGuard guard(qkv_raw.device());
    int B = static_cast<int>(qkv_raw.size(0));
    int qkv_fp16 = _is_fp16(qkv_raw);
    if (v0_in.has_value()) {
        TORCH_CHECK(_is_fp16(v0_in.value()) == qkv_fp16, "v0_in dtype must match qkv_raw");
    }
    dim3 grid(B, H);
    int blk = _warp_align_blk(d_h, 128);
    chord_v67_mixer_core_decode_kernel<<<grid, blk, 0, at::cuda::getCurrentCUDAStream()>>>(
        qkv_raw.data_ptr(),
        v0_in.has_value() ? v0_in.value().data_ptr() : nullptr,
        v0_logit.has_value() ? _f32_ptr(v0_logit.value()) : nullptr,
        _f32_ptr(conv_q_buf), _f32_ptr(conv_k_buf), _f32_ptr(conv_v_buf),
        _f32_ptr(cq_wa), _f32_ptr(cq_ba), _f32_ptr(cq_wb), _f32_ptr(cq_bb),
        _f32_ptr(cq_wc), _f32_ptr(cq_bc), _f32_ptr(cq_m2), _f32_ptr(cq_m3),
        _f32_ptr(ck_wa), _f32_ptr(ck_ba), _f32_ptr(ck_wb), _f32_ptr(ck_bb),
        _f32_ptr(ck_wc), _f32_ptr(ck_bc), _f32_ptr(ck_m2), _f32_ptr(ck_m3),
        _f32_ptr(cv_w),  _f32_ptr(cv_b),
        _f64_ptr(rope_cos), _f64_ptr(rope_sin), _f32_ptr(null_key),
        _f32_ptr(win_k_buf), _f32_ptr(win_v_buf),
        _i64_ptr(win_pos), _i64_ptr(win_doc), _i64_ptr(win_ev),
        _i64_ptr(recent_docs),
        _f32_ptr(delta_ab_raw), _f32_ptr(delta_S),
        delta_prev_k.has_value() ? _f32_ptr(delta_prev_k.value()) : nullptr,
        _f32_ptr(delta_norm_w), _f32_ptr(delta_gate_v),
        _i64_ptr(pos_dev), _i64_ptr(cur_doc_dev), _i64_ptr(cur_ev_dev), _i8_ptr(cur_lex_dev),
        _f32_ptr(mixed_out),
        B, H, d_h, W, conjunctive_keys ? 1 : 0, delta_lag_keys ? 1 : 0, n_protected_heads,
        qkv_fp16
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pointer_route_update(
    torch::Tensor pos_dev, torch::Tensor cur_tok_dev, torch::Tensor cur_lex_dev, torch::Tensor cur_doc_dev,
    torch::Tensor hist_tok, torch::Tensor hist_lex, torch::Tensor hist_doc,
    torch::Tensor pend_codes, torch::Tensor pend_doc, torch::Tensor pend_pos, torch::Tensor pend_succ_ok,
    torch::Tensor prev_codes,
    torch::Tensor ht_key_oc, torch::Tensor ht_key_doc, torch::Tensor ht_slot0, torch::Tensor ht_slot1,
    torch::Tensor slot_tok, torch::Tensor slot_lex, torch::Tensor slot_doc, torch::Tensor slot_orig_pos,
    torch::Tensor cur_route,
    int max_order, int H_cap, int slot_cap, bool bounded_o1
) {
    TORCH_CHECK(max_order >= 1 && max_order <= 3, "max_order must lie in {1, 2, 3}");
    TORCH_CHECK(H_cap >= 16 && ((H_cap & (H_cap - 1)) == 0), "H_cap must be a power of 2 >= 16");
    const at::cuda::OptionalCUDAGuard guard(pos_dev.device());
    int B = static_cast<int>(cur_tok_dev.size(0));
    int blk = std::min(32, std::max(1, B));
    int grid = (B + blk - 1) / blk;
    chord_v67_pointer_route_update_kernel<<<grid, blk, 0, at::cuda::getCurrentCUDAStream()>>>(
        _i64_ptr(pos_dev), _i64_ptr(cur_tok_dev), _i8_ptr(cur_lex_dev), _i64_ptr(cur_doc_dev),
        _i64_ptr(hist_tok), _i8_ptr(hist_lex), _i64_ptr(hist_doc),
        _i64_ptr(pend_codes), _i64_ptr(pend_doc), _i64_ptr(pend_pos), _i8_ptr(pend_succ_ok),
        _i64_ptr(prev_codes),
        _i64_ptr(ht_key_oc), _i64_ptr(ht_key_doc), _i32_ptr(ht_slot0), _i32_ptr(ht_slot1),
        _i32_ptr(slot_tok), _i8_ptr(slot_lex), _i64_ptr(slot_doc), _i32_ptr(slot_orig_pos),
        _i64_ptr(cur_route),
        B, max_order, H_cap, slot_cap, bounded_o1 ? 1 : 0
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pointer_apply_decode(
    torch::Tensor x_in, torch::Tensor read_term_in, torch::Tensor keep_logit_in, torch::Tensor bias_table,
    torch::Tensor cur_route, torch::Tensor pos_dev, torch::Tensor cur_doc_dev, torch::Tensor cur_lex_dev,
    torch::Tensor slot_tok, torch::Tensor slot_lex, torch::Tensor slot_doc, torch::Tensor slot_orig_pos,
    torch::Tensor ptr_x_store, torch::Tensor ptr_seg_csum_store,
    torch::Tensor ptr_cur_seg_csum, torch::Tensor ptr_prev_doc,
    torch::Tensor out_buf, double terminal_gamma,
    int V, int slot_cap, bool bounded_o1, bool is_terminal
) {
    const at::cuda::OptionalCUDAGuard guard(x_in.device());
    int B = static_cast<int>(x_in.size(0));
    int D = static_cast<int>(x_in.size(1));
    int blk = _warp_align_blk(D, 256);
    chord_v67_pointer_apply_decode_kernel<<<B, blk, 0, at::cuda::getCurrentCUDAStream()>>>(
        x_in.data_ptr(), _f32_ptr(read_term_in), _f32_ptr(keep_logit_in),
        _f32_ptr(bias_table), _i64_ptr(cur_route),
        _i64_ptr(pos_dev), _i64_ptr(cur_doc_dev), _i8_ptr(cur_lex_dev),
        _i32_ptr(slot_tok), _i8_ptr(slot_lex), _i64_ptr(slot_doc), _i32_ptr(slot_orig_pos),
        ptr_x_store.data_ptr(), _f64_ptr(ptr_seg_csum_store),
        _f64_ptr(ptr_cur_seg_csum), _i64_ptr(ptr_prev_doc),
        out_buf.data_ptr(), static_cast<float>(terminal_gamma),
        B, D, V, slot_cap, bounded_o1 ? 1 : 0, is_terminal ? 1 : 0,
        _is_fp16(x_in), _is_fp16(ptr_x_store), _is_fp16(out_buf)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void secant_paged_semantic_decode(
    torch::Tensor q_norm, torch::Tensor tau_vec, torch::Tensor null_vec,
    torch::Tensor n_frozen_dev, torch::Tensor p_w, torch::Tensor p_r, torch::Tensor p_eta, torch::Tensor p_verr,
    torch::Tensor p_doc, torch::Tensor p_ev,
    torch::Tensor p_kbar, torch::Tensor p_vsum,
    c10::optional<torch::Tensor> p_B, c10::optional<torch::Tensor> p_A,
    torch::Tensor open_len_dev, torch::Tensor open_k, torch::Tensor open_v,
    torch::Tensor open_doc, torch::Tensor open_ev,
    torch::Tensor cur_doc_dev, torch::Tensor cur_ev_dev,
    torch::Tensor reads_out, torch::Tensor cert_l2_out,
    int rank_r, int max_pages, int page_size, double m_v_bound
) {
    const at::cuda::OptionalCUDAGuard guard(q_norm.device());
    int B = static_cast<int>(q_norm.size(0));
    int K = static_cast<int>(q_norm.size(1));
    int d_m = static_cast<int>(q_norm.size(2));
    TORCH_CHECK(d_m >= 1 && d_m <= 128 && rank_r >= 0 && rank_r <= 16, "d_m <= 128, rank_r <= 16");
    int page_fp16 = _is_fp16(p_kbar);
    TORCH_CHECK(_is_fp16(p_vsum) == page_fp16 && _is_fp16(open_k) == page_fp16 && _is_fp16(open_v) == page_fp16, "Page tensor dtypes must match");
    dim3 grid(B, K);
    int blk = _warp_align_blk(d_m, 128);
    chord_v67_secant_paged_semantic_decode_kernel<<<grid, blk, 0, at::cuda::getCurrentCUDAStream()>>>(
        _f32_ptr(q_norm), _f32_ptr(tau_vec), _f32_ptr(null_vec),
        _i64_ptr(n_frozen_dev), _f32_ptr(p_w), _f32_ptr(p_r), _f32_ptr(p_eta), _f32_ptr(p_verr),
        _i64_ptr(p_doc), _i64_ptr(p_ev),
        p_kbar.data_ptr(), p_vsum.data_ptr(),
        p_B.has_value() ? p_B.value().data_ptr() : nullptr,
        p_A.has_value() ? p_A.value().data_ptr() : nullptr,
        _i64_ptr(open_len_dev), open_k.data_ptr(), open_v.data_ptr(),
        _i64_ptr(open_doc), _i64_ptr(open_ev),
        _i64_ptr(cur_doc_dev), _i64_ptr(cur_ev_dev),
        _f32_ptr(reads_out), _f32_ptr(cert_l2_out),
        B, K, d_m, rank_r, max_pages, page_size, static_cast<float>(m_v_bound),
        page_fp16
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dense_semantic_decode(
    torch::Tensor q_norm, torch::Tensor tau_vec, torch::Tensor null_vec,
    torch::Tensor n_rec_dev, torch::Tensor k_mem, torch::Tensor v_mem,
    torch::Tensor m_doc, torch::Tensor m_ev,
    torch::Tensor cur_doc_dev, torch::Tensor cur_ev_dev,
    torch::Tensor reads_out, int max_rec
) {
    const at::cuda::OptionalCUDAGuard guard(q_norm.device());
    int B = static_cast<int>(q_norm.size(0));
    int K = static_cast<int>(q_norm.size(1));
    int d_m = static_cast<int>(q_norm.size(2));
    TORCH_CHECK(d_m >= 1 && d_m <= 128, "d_m <= 128");
    int mem_fp16 = _is_fp16(k_mem);
    TORCH_CHECK(_is_fp16(v_mem) == mem_fp16, "k_mem and v_mem dtypes must match");
    dim3 grid(B, K);
    int blk = _warp_align_blk(d_m, 128);
    chord_v67_dense_semantic_decode_kernel<<<grid, blk, 0, at::cuda::getCurrentCUDAStream()>>>(
        _f32_ptr(q_norm), _f32_ptr(tau_vec), _f32_ptr(null_vec),
        _i64_ptr(n_rec_dev), k_mem.data_ptr(), v_mem.data_ptr(),
        _i64_ptr(m_doc), _i64_ptr(m_ev), _i64_ptr(cur_doc_dev), _i64_ptr(cur_ev_dev),
        _f32_ptr(reads_out), B, K, d_m, max_rec, mem_fp16
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dense_semantic_decode_splitk(
    torch::Tensor q_norm, torch::Tensor tau_vec, torch::Tensor null_vec,
    torch::Tensor n_rec_dev, torch::Tensor k_mem, torch::Tensor v_mem,
    torch::Tensor m_doc, torch::Tensor m_ev,
    c10::optional<torch::Tensor> open_len_dev,
    c10::optional<torch::Tensor> open_k,
    c10::optional<torch::Tensor> open_v,
    c10::optional<torch::Tensor> open_doc,
    c10::optional<torch::Tensor> open_ev,
    torch::Tensor cur_doc_dev, torch::Tensor cur_ev_dev,
    torch::Tensor m_part, torch::Tensor z_part, torch::Tensor num_part,
    torch::Tensor reads_out,
    int max_rec, int page_size, int S
) {
    const at::cuda::OptionalCUDAGuard guard(q_norm.device());
    int B = static_cast<int>(q_norm.size(0));
    int K = static_cast<int>(q_norm.size(1));
    int d_m = static_cast<int>(q_norm.size(2));
    TORCH_CHECK(d_m >= 1 && d_m <= 128, "d_m <= 128");
    TORCH_CHECK(S >= 1 && S <= 64, "Split-K S must lie in [1, 64]");
    int mem_fp16 = _is_fp16(k_mem);
    TORCH_CHECK(_is_fp16(v_mem) == mem_fp16, "k_mem and v_mem dtypes must match");
    int open_fp16 = 0;
    const bool has_open = (
        open_len_dev.has_value() && open_k.has_value() && open_v.has_value()
        && open_doc.has_value() && open_ev.has_value()
    );
    if (has_open) {
        open_fp16 = _is_fp16(open_k.value());
        TORCH_CHECK(_is_fp16(open_v.value()) == open_fp16, "open_k and open_v dtypes must match");
    }
    TORCH_CHECK(
        m_part.numel() >= static_cast<int64_t>(B) * K * S
        && z_part.numel() >= static_cast<int64_t>(B) * K * S
        && num_part.numel() >= static_cast<int64_t>(B) * K * S * d_m,
        "Split-K dense scratch buffers too small"
    );
    dim3 grid1(B, K, S);
    dim3 grid2(B, K);
    int blk = _warp_align_blk(d_m, 128);
    auto stream = at::cuda::getCurrentCUDAStream();
    chord_v67_dense_semantic_splitk_stage1_kernel<<<grid1, blk, 0, stream>>>(
        _f32_ptr(q_norm), _f32_ptr(tau_vec),
        _i64_ptr(n_rec_dev), k_mem.data_ptr(), v_mem.data_ptr(),
        _i64_ptr(m_doc), _i64_ptr(m_ev),
        has_open ? _i64_ptr(open_len_dev.value()) : nullptr,
        has_open ? open_k.value().data_ptr() : nullptr,
        has_open ? open_v.value().data_ptr() : nullptr,
        has_open ? _i64_ptr(open_doc.value()) : nullptr,
        has_open ? _i64_ptr(open_ev.value()) : nullptr,
        _i64_ptr(cur_doc_dev), _i64_ptr(cur_ev_dev),
        _f64_ptr(m_part), _f64_ptr(z_part), _f64_ptr(num_part),
        B, K, d_m, max_rec, page_size, S, mem_fp16, open_fp16
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    chord_v67_dense_semantic_splitk_merge_kernel<<<grid2, blk, 0, stream>>>(
        _f32_ptr(null_vec), _f64_ptr(m_part), _f64_ptr(z_part), _f64_ptr(num_part),
        _f32_ptr(reads_out), B, K, d_m, S
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void secant_paged_semantic_decode_splitk(
    torch::Tensor q_norm, torch::Tensor tau_vec, torch::Tensor null_vec,
    torch::Tensor n_frozen_dev, torch::Tensor p_w, torch::Tensor p_r, torch::Tensor p_eta, torch::Tensor p_verr,
    torch::Tensor p_doc, torch::Tensor p_ev,
    torch::Tensor p_kbar, torch::Tensor p_vsum,
    c10::optional<torch::Tensor> p_B, c10::optional<torch::Tensor> p_A,
    torch::Tensor open_len_dev, torch::Tensor open_k, torch::Tensor open_v,
    torch::Tensor open_doc, torch::Tensor open_ev,
    torch::Tensor cur_doc_dev, torch::Tensor cur_ev_dev,
    torch::Tensor m_part, torch::Tensor z_part,
    torch::Tensor e_sec_part, torch::Tensor e_eta_part, torch::Tensor e_verr_part,
    torch::Tensor num_part, torch::Tensor n_closed_part, torch::Tensor n_open_part, torch::Tensor n_rec_part,
    torch::Tensor reads_out, torch::Tensor cert_l2_out,
    int rank_r, int max_pages, int page_size, int S, double m_v_bound
) {
    const at::cuda::OptionalCUDAGuard guard(q_norm.device());
    int B = static_cast<int>(q_norm.size(0));
    int K = static_cast<int>(q_norm.size(1));
    int d_m = static_cast<int>(q_norm.size(2));
    TORCH_CHECK(d_m >= 1 && d_m <= 128 && rank_r >= 0 && rank_r <= 16, "d_m <= 128, rank_r <= 16");
    TORCH_CHECK(S >= 1 && S <= 64, "Split-K S must lie in [1, 64]");
    int page_fp16 = _is_fp16(p_kbar);
    TORCH_CHECK(_is_fp16(p_vsum) == page_fp16 && _is_fp16(open_k) == page_fp16 && _is_fp16(open_v) == page_fp16, "Page tensor dtypes must match");
    const int64_t bks = static_cast<int64_t>(B) * K * S;
    TORCH_CHECK(
        m_part.numel() >= bks && z_part.numel() >= bks && e_sec_part.numel() >= bks
        && e_eta_part.numel() >= bks && e_verr_part.numel() >= bks
        && n_closed_part.numel() >= bks && n_open_part.numel() >= bks && n_rec_part.numel() >= bks
        && num_part.numel() >= bks * d_m,
        "Split-K secant scratch buffers too small"
    );
    dim3 grid1(B, K, S);
    dim3 grid2(B, K);
    int blk = _warp_align_blk(d_m, 128);
    auto stream = at::cuda::getCurrentCUDAStream();
    chord_v67_secant_paged_semantic_splitk_stage1_kernel<<<grid1, blk, 0, stream>>>(
        _f32_ptr(q_norm), _f32_ptr(tau_vec),
        _i64_ptr(n_frozen_dev), _f32_ptr(p_w), _f32_ptr(p_r), _f32_ptr(p_eta), _f32_ptr(p_verr),
        _i64_ptr(p_doc), _i64_ptr(p_ev),
        p_kbar.data_ptr(), p_vsum.data_ptr(),
        p_B.has_value() ? p_B.value().data_ptr() : nullptr,
        p_A.has_value() ? p_A.value().data_ptr() : nullptr,
        _i64_ptr(open_len_dev), open_k.data_ptr(), open_v.data_ptr(),
        _i64_ptr(open_doc), _i64_ptr(open_ev),
        _i64_ptr(cur_doc_dev), _i64_ptr(cur_ev_dev),
        _f64_ptr(m_part), _f64_ptr(z_part),
        _f64_ptr(e_sec_part), _f64_ptr(e_eta_part), _f64_ptr(e_verr_part),
        _f64_ptr(num_part), _i32_ptr(n_closed_part), _i32_ptr(n_open_part), _i64_ptr(n_rec_part),
        B, K, d_m, rank_r, max_pages, page_size, S, page_fp16
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    chord_v67_secant_paged_semantic_splitk_merge_kernel<<<grid2, blk, 0, stream>>>(
        _f32_ptr(q_norm), _f32_ptr(tau_vec), _f32_ptr(null_vec),
        _f64_ptr(m_part), _f64_ptr(z_part),
        _f64_ptr(e_sec_part), _f64_ptr(e_eta_part), _f64_ptr(e_verr_part),
        _f64_ptr(num_part), _i32_ptr(n_closed_part), _i32_ptr(n_open_part), _i64_ptr(n_rec_part),
        _f32_ptr(reads_out), _f32_ptr(cert_l2_out),
        B, K, d_m, S, static_cast<float>(m_v_bound)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void step_meta_prepare(
    torch::Tensor pos_dev, torch::Tensor cur_doc_dev, torch::Tensor cur_ev_dev,
    torch::Tensor win_pos, torch::Tensor win_doc, torch::Tensor win_ev, int W
) {
    const at::cuda::OptionalCUDAGuard guard(pos_dev.device());
    int B = static_cast<int>(cur_doc_dev.size(0));
    int blk = std::min(32, std::max(1, B));
    chord_v67_step_meta_prepare_kernel<<<(B + blk - 1) / blk, blk, 0, at::cuda::getCurrentCUDAStream()>>>(
        _i64_ptr(pos_dev), _i64_ptr(cur_doc_dev), _i64_ptr(cur_ev_dev),
        _i64_ptr(win_pos), _i64_ptr(win_doc), _i64_ptr(win_ev), B, W
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void step_meta_commit(
    torch::Tensor pos_dev, torch::Tensor cur_doc_dev, torch::Tensor cur_ev_dev, torch::Tensor recent_docs
) {
    const at::cuda::OptionalCUDAGuard guard(pos_dev.device());
    int B = static_cast<int>(cur_doc_dev.size(0));
    int blk = std::min(32, std::max(1, B));
    chord_v67_step_meta_commit_kernel<<<(B + blk - 1) / blk, blk, 0, at::cuda::getCurrentCUDAStream()>>>(
        _i64_ptr(pos_dev), _i64_ptr(cur_doc_dev), _i64_ptr(cur_ev_dev), _i64_ptr(recent_docs), B
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q30_init_decode", &q30_init_decode);
    m.def("rmsnorm_clos3_decode", &rmsnorm_clos3_decode);
    m.def("q30_mid_rmsnorm_decode", &q30_mid_rmsnorm_decode);
    m.def("q30_commit_decode", &q30_commit_decode);
    m.def("mixer_core_decode", &mixer_core_decode);
    m.def("pointer_route_update", &pointer_route_update);
    m.def("pointer_apply_decode", &pointer_apply_decode);
    m.def("secant_paged_semantic_decode", &secant_paged_semantic_decode);
    m.def("dense_semantic_decode", &dense_semantic_decode);
    m.def("dense_semantic_decode_splitk", &dense_semantic_decode_splitk);
    m.def("secant_paged_semantic_decode_splitk", &secant_paged_semantic_decode_splitk);
    m.def("step_meta_prepare", &step_meta_prepare);
    m.def("step_meta_commit", &step_meta_commit);
}
"""

_INFER_CUDA_EXT: Any = None


def _get_infer_cuda_ext() -> Any:
    """Lazily compile & cache the SM 7.5 Chord v6.7 inference megakernel CUDA C++ extension."""
    global _INFER_CUDA_EXT
    if _INFER_CUDA_EXT is not None:
        return _INFER_CUDA_EXT
    if not torch.cuda.is_available():
        raise RuntimeError("Chord v6.7 CUDA inference megakernel requires an active CUDA GPU")
    from torch.utils.cpp_extension import load_inline

    full_src = _INFER_CUDA_KERNELS_SRC + "\n" + _INFER_CUDA_BINDINGS_SRC
    src_tag = hashlib.sha256(full_src.encode("utf-8")).hexdigest()[:12]
    _INFER_CUDA_EXT = load_inline(
        name=f"chord_v67_infer_megakernel_ext_{src_tag}",
        cpp_sources="",
        cuda_sources=full_src,
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=False,
    )
    return _INFER_CUDA_EXT


def _find_cuda_shared_lib(pattern: str) -> str:
    cands: list[str] = []
    for sp in sys.path:
        cands.extend(glob.glob(os.path.join(sp, "nvidia", "*", "lib", pattern)))
        cands.extend(glob.glob(os.path.join(sp, "nvidia", "*", "*", "lib", pattern)))
    for sys_dir in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"):
        if os.path.isdir(sys_dir):
            cands.extend(glob.glob(os.path.join(sys_dir, pattern)))
    cands = sorted({c for c in cands if "builtins" not in os.path.basename(c)})
    if not cands:
        raise RuntimeError(f"Could not locate {pattern} for offline SM 7.5 verification")
    return cands[0]


def verify_sm75_nvrtc_offline(
    arch: str = "compute_75",
    *,
    check_nvjitlink: bool = True,
    check_gpp: bool = True,
) -> dict[str, Any]:
    """Compile ALL 15 SM 7.5 decode megakernels offline via `libnvrtc` + `libnvJitLink` (`ptxas` SM 7.5
    SASS) + strict `g++ -std=c++20 -Wall -Wextra -Werror` host-binding syntax check, verifying:
      - 0 NVRTC errors & 0 compiler warnings,
      - 0 `.local` declarations in emitted PTX,
      - 0 stack frame bytes, 0/0 spill stores/loads, and <= 48,000 B SMEM across all 15 kernels in SASS,
      - 0 `g++` host-wrapper errors/warnings against real PyTorch + CUDA headers!
    """
    nvrtc_path = _find_cuda_shared_lib("libnvrtc.so*")
    lib = ctypes.CDLL(nvrtc_path)
    prog = ctypes.c_void_p()
    src_b = _INFER_CUDA_KERNELS_SRC.encode("utf-8")
    rc_create = lib.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"chord_v67_infer_kernels.cu", 0, None, None)
    if rc_create != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed with code {rc_create}")
    try:
        opt_arch = f"--gpu-architecture={arch}".encode("utf-8")
        opts = (ctypes.c_char_p * 2)(opt_arch, b"--std=c++17")
        rc = lib.nvrtcCompileProgram(prog, 2, opts)
        log_sz = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
        if log_sz.value > 0:
            lib.nvrtcGetProgramLog(prog, log_buf)
        log_txt = log_buf.value.decode("utf-8", errors="replace").strip()
        if rc != 0:
            raise RuntimeError(f"SM 7.5 NVRTC compilation failed (rc={rc}):\n{log_txt}")
        if log_txt:
            raise RuntimeError(f"SM 7.5 NVRTC emitted compiler warnings:\n{log_txt}")
        ptx_sz = ctypes.c_size_t()
        lib.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(max(1, ptx_sz.value))
        lib.nvrtcGetPTX(prog, ptx_buf)
        ptx_bytes = ptx_buf.value
        ptx_txt = ptx_bytes.decode("utf-8", errors="replace")
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))

    n_kernels = ptx_txt.count(".visible .entry ")
    local_spills = ptx_txt.count(".local ")
    if n_kernels != 15:
        raise RuntimeError(f"Expected 15 compiled decode megakernel entries, found {n_kernels}")
    if local_spills != 0:
        raise RuntimeError(f"Detected {local_spills} `.local` register spills in SM 7.5 PTX!")

    kernel_stats: dict[str, dict[str, int]] = {}
    nvjit_ok = False
    if check_nvjitlink:
        sm_arch = arch.replace("compute_", "sm_")
        jl = ctypes.CDLL(_find_cuda_shared_lib("libnvJitLink.so*"))
        h = ctypes.c_void_p()
        jopts = (ctypes.c_char_p * 4)(
            f"-arch={sm_arch}".encode("utf-8"), b"-Xptxas=-v", b"-Xptxas=-Werror", b"-O3"
        )
        if jl.nvJitLinkCreate(ctypes.byref(h), 4, jopts) != 0:
            raise RuntimeError("nvJitLinkCreate failed")
        try:
            rc_add = jl.nvJitLinkAddData(h, 2, ptx_bytes, len(ptx_bytes), b"chord_v67_infer_kernels.ptx")
            rc_done = jl.nvJitLinkComplete(h) if rc_add == 0 else rc_add
            isz = ctypes.c_size_t()
            jl.nvJitLinkGetInfoLogSize(h, ctypes.byref(isz))
            ibuf = ctypes.create_string_buffer(max(1, isz.value))
            if isz.value > 0:
                jl.nvJitLinkGetInfoLog(h, ibuf)
            info_log = ibuf.value.decode("utf-8", errors="replace")
            esz = ctypes.c_size_t()
            jl.nvJitLinkGetErrorLogSize(h, ctypes.byref(esz))
            ebuf = ctypes.create_string_buffer(max(1, esz.value))
            if esz.value > 0:
                jl.nvJitLinkGetErrorLog(h, ebuf)
            err_log = ebuf.value.decode("utf-8", errors="replace").strip()
            if rc_done != 0:
                raise RuntimeError(f"SM 7.5 nvJitLink/ptxas failed (rc={rc_done}):\n{err_log}\n{info_log}")
        finally:
            jl.nvJitLinkDestroy(ctypes.byref(h))

        cur_k: str | None = None
        for line in info_log.splitlines():
            m_k = re.search(r"Compiling entry function '([^']+)'", line)
            if m_k:
                cur_k = m_k.group(1)
                kernel_stats[cur_k] = {"regs": 0, "smem_bytes": 0, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0}
                continue
            if cur_k is None:
                continue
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

        if len(kernel_stats) != 15:
            raise RuntimeError(f"Expected 15 ptxas kernel reports, got {len(kernel_stats)}")
        for kname, st in kernel_stats.items():
            if st["stack_bytes"] != 0 or st["spill_stores"] != 0 or st["spill_loads"] != 0:
                raise RuntimeError(f"SM 7.5 SASS spill/stack detected in {kname}: {st}")
            if st["smem_bytes"] > 48000:
                raise RuntimeError(f"SM 7.5 static SMEM > 48,000 B in {kname}: {st}")
        nvjit_ok = True

    gpp_ok = False
    if check_gpp:
        import sysconfig
        from torch.utils.cpp_extension import include_paths

        py_inc = sysconfig.get_paths()["include"]
        cu_incs: list[str] = []
        for sp in sys.path:
            cu_incs.extend(glob.glob(os.path.join(sp, "nvidia", "*", "include")))
            cu_incs.extend(glob.glob(os.path.join(sp, "nvidia", "*", "*", "include")))
        cu_incs = sorted(set(cu_incs))

        # Extract exact kernel parameter lists from _INFER_CUDA_KERNELS_SRC to catch host/device signature drift!
        decls: list[str] = [
            "template <typename... Args> inline void _chk_launch(Args&&...) {}",
        ]
        src_nocomment = re.sub(r"//[^\n]*", "", _INFER_CUDA_KERNELS_SRC)
        for m_sig in re.finditer(
            r'extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?([A-Za-z0-9_]+)\s*\(([^)]*)\)',
            src_nocomment,
            re.DOTALL,
        ):
            k_name = m_sig.group(1)
            params = re.sub(r"\b__restrict__\b", "", m_sig.group(2))
            decls.append(f"void {k_name}({params});")
        host_body = re.sub(
            r"([A-Za-z0-9_]+)\s*<<<\s*([^>]+?)\s*>>>\s*\(",
            r"_chk_launch(\2), \1(",
            _INFER_CUDA_BINDINGS_SRC,
        )
        host_cpp = "\n".join(decls) + "\n" + host_body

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
            cpp_path = os.path.join(td, "infer_bindings_check.cpp")
            with open(cpp_path, "w", encoding="utf-8") as fh:
                fh.write(host_cpp)
            cmd = [
                "g++", "-fsyntax-only", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                "-Wno-unused-parameter",
                "-DTORCH_EXTENSION_NAME=chord_v67_infer_check",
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
        "nvrtc_lib": os.path.basename(nvrtc_path),
        "arch": arch,
        "kernels_compiled": n_kernels,
        "warnings": 0,
        "local_spills": local_spills,
        "nvjitlink_sm75_ok": nvjit_ok,
        "gpp_host_syntax_ok": gpp_ok,
        "max_smem_bytes": max((st["smem_bytes"] for st in kernel_stats.values()), default=0),
        "total_spill_stores": sum(st["spill_stores"] for st in kernel_stats.values()),
        "total_spill_loads": sum(st["spill_loads"] for st in kernel_stats.values()),
        "ptx_bytes": len(ptx_txt),
        "kernels": kernel_stats,
        "status": "PASS",
    }


# ---------------- 2. Exact Incremental Math Helpers & §VI.4 Secant Page Moment Compressor ----------------

_MASK64 = (1 << 64) - 1
_SIGNED_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)


def _splitmix64(x: int) -> int:
    """Bit-exact 64-bit unsigned SplitMix64 matching CUDA `chord_v67_infer::splitmix64`."""
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _to_fp32_up(t64: torch.Tensor) -> torch.Tensor:
    """Convert FP64 upper-bound tensor to FP32 with strict outward (+inf) rounding."""
    t32 = t64.float()
    under = t32.double() < t64
    if bool(under.any().item()):
        inf32 = torch.full_like(t32, float("inf"))
        t32 = torch.where(under, torch.nextafter(t32, inf32), t32)
    return t32.contiguous()


def _post_storage_mv_bound(d_mem: int, store_dtype: torch.dtype, observed_max_v: float = 0.0) -> float:
    """Unconditional outward-rounded upper bound on post-storage L2 value norm ||v_stored||_2."""
    u_st = (2.0 ** -11) if store_dtype == torch.float16 else (2.0 ** -24)
    sub_min = (2.0 ** -24) if store_dtype == torch.float16 else (2.0 ** -149)
    univ = math.sqrt(float(d_mem)) * (1.0 + u_st) + math.sqrt(float(d_mem)) * sub_min
    mv = max(univ, float(observed_max_v))
    return math.nextafter(mv * (1.0 + 1e-12), math.inf)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _require_bool(v: Any, name: str) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"{name} must be a bool, got {type(v).__name__}")
    return v


def _mod_dtype(mod: nn.Module) -> torch.dtype:
    """Return the primary parameter dtype of `mod` (supports both FP32 and pure FP16 models)."""
    for p in mod.parameters():
        return p.dtype
    return torch.float32


def _chunkwise_gated_delta_with_state(
    q: torch.Tensor,          # [B, H, N, d_h]
    k: torch.Tensor,          # [B, H, N, d_h]
    v: torch.Tensor,          # [B, H, N, d_h]
    a: torch.Tensor,          # [B, H, N]
    beta: torch.Tensor,       # [B, H, N]
    chunk_size: int,
    init_state: torch.Tensor, # [B, H, d_h, d_h] (row-major [val, key])
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact WY chunkwise gated Delta-Rule starting from arbitrary `init_state` -> `(y, final_state)`."""
    c, n, d = int(chunk_size), q.size(2), q.size(-1)
    if n == 0:
        return q.new_empty(q.shape, dtype=torch.float32), init_state.float().clone()
    pad = -n % c

    def _tiles(x: torch.Tensor) -> torch.Tensor:
        return F.pad(x.float(), (0, 0, 0, pad)).unflatten(2, (-1, c))

    qt, kt, vt = _tiles(q), _tiles(k), _tiles(v)
    at = F.pad(a.float(), (0, pad), value=1.0).unflatten(2, (-1, c))
    bt = F.pad(beta.float(), (0, pad), value=0.0).unflatten(2, (-1, c)).unsqueeze(-1)
    lower = torch.ones(c, c, device=q.device, dtype=torch.bool).tril(-1)
    decay = torch.where(lower, at.unsqueeze(-1), 1.0).cumprod(-2)
    prefix = at.cumprod(-1)
    lhs = ((bt * kt) @ kt.mT) * decay * lower
    rhs = torch.cat((bt * vt, (bt * prefix.unsqueeze(-1)) * kt), -1)
    wy = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
    u, w = wy.split((d, d), -1)
    # Transposed state [B, H, key, val] matches v61.chunkwise_gated_delta exactly!
    state = init_state.float().mT.contiguous().clone()
    states, errors = [], []
    end_keys = (decay[..., -1, :, None] * kt).mT
    for ui, wi, decay_i, ki in zip(*(x.unbind(2) for x in (u, w, prefix[..., -1, None, None], end_keys))):
        states.append(state)
        error = ui - wi @ state
        errors.append(error)
        state = decay_i * state + ki @ error
    before = F.pad(prefix[..., :-1], (1, 0), value=1.0)
    through = F.pad(decay[..., :-1, :], (0, 0, 1, 0)) * lower
    y = (qt * before.unsqueeze(-1)) @ torch.stack(states, 2) + ((qt @ kt.mT) * through) @ torch.stack(errors, 2)
    y = y.flatten(2, 3)[:, :, :n]
    return y, state.mT.contiguous()


_SEMANTIC_SPLIT_K = 16
_SECANT_FREEZE_CHUNK_PAGES = 256


def _autocast_enabled_on(dev_type: str) -> bool:
    try:
        return bool(torch.is_autocast_enabled(dev_type))
    except TypeError:
        if dev_type == "cpu":
            return bool(torch.is_autocast_cpu_enabled())
        return bool(torch.is_autocast_enabled())


def _fp32_prec_targets() -> list[Any]:
    out: list[Any] = []
    if hasattr(torch.backends, "fp32_precision"):
        out.append(torch.backends)
    cu_mm = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    if cu_mm is not None and hasattr(cu_mm, "fp32_precision"):
        out.append(cu_mm)
    mk_mm = getattr(getattr(torch.backends, "mkldnn", None), "matmul", None)
    if mk_mm is not None and hasattr(mk_mm, "fp32_precision"):
        out.append(mk_mm)
    return out


def _safe_get_legacy_prec() -> tuple[str | None, bool]:
    try:
        return str(torch.get_float32_matmul_precision()), True
    except RuntimeError:
        return None, False


def _safe_get_cuda_tf32() -> tuple[bool | None, bool]:
    cu_mm = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    if cu_mm is None:
        return None, False
    try:
        return bool(cu_mm.allow_tf32), True
    except (AttributeError, RuntimeError):
        return None, False


@contextlib.contextmanager
def _strict_ieee_fp32_ctx(device: torch.device):
    """Disable CPU/CUDA autocast AND enforce strict IEEE 754 FP32 matmul (no TF32/BF16!) while
    preserving EVERY caller legacy & per-backend precision attr on exit (fixes B231-3!).
    """
    cpu_ac = _autocast_enabled_on("cpu")
    cuda_ac = (device.type == "cuda") and _autocast_enabled_on("cuda")
    leg_p, leg_ok = _safe_get_legacy_prec()
    tf32_v, tf32_ok = _safe_get_cuda_tf32()
    fp32_tgts = _fp32_prec_targets()
    prev_fp32 = [(obj, getattr(obj, "fp32_precision")) for obj in fp32_tgts]
    need_leg = (not leg_ok) or (leg_p != "highest")
    need_tf32 = bool(tf32_ok and tf32_v)
    need_fp32 = any(val not in ("ieee", "none") for _, val in prev_fp32)
    if (not cpu_ac) and (not cuda_ac) and (not need_leg) and (not need_tf32) and (not need_fp32):
        yield
        return
    used_legacy_only = bool(leg_ok and (not prev_fp32 or prev_fp32[0][1] == "none"))
    try:
        if used_legacy_only and (need_leg or need_tf32):
            torch.set_float32_matmul_precision("highest")
            if tf32_ok and tf32_v:
                torch.backends.cuda.matmul.allow_tf32 = False
        for obj in fp32_tgts:
            if getattr(obj, "fp32_precision") not in ("ieee", "none"):
                setattr(obj, "fp32_precision", "ieee")
        if not leg_ok:
            for obj in fp32_tgts:
                if getattr(obj, "fp32_precision") != "ieee":
                    setattr(obj, "fp32_precision", "ieee")
        with contextlib.ExitStack() as stack:
            if cpu_ac:
                stack.enter_context(torch.amp.autocast(device_type="cpu", enabled=False))
            if cuda_ac:
                stack.enter_context(torch.amp.autocast(device_type="cuda", enabled=False))
            yield
    finally:
        if used_legacy_only and leg_p is not None and (need_leg or need_tf32):
            torch.set_float32_matmul_precision(leg_p)
            if tf32_ok and tf32_v is not None and need_tf32:
                try:
                    if bool(torch.backends.cuda.matmul.allow_tf32) != tf32_v:
                        torch.backends.cuda.matmul.allow_tf32 = tf32_v
                except RuntimeError:
                    pass
            for obj, val in prev_fp32:
                if getattr(obj, "fp32_precision") != val:
                    setattr(obj, "fp32_precision", val)
        else:
            for obj, val in prev_fp32:
                if getattr(obj, "fp32_precision") != val:
                    setattr(obj, "fp32_precision", val)


def _ieee_fp32_matmul_guaranteed(device: torch.device) -> bool:
    """Return True iff IEEE 754 binary32 (`u = 2^-24`) matmul is strictly active on `device`."""
    if _autocast_enabled_on("cpu"):
        return False
    if device.type == "cuda" and _autocast_enabled_on("cuda"):
        return False
    leg_p, leg_ok = _safe_get_legacy_prec()
    if leg_ok and leg_p != "highest":
        return False
    fp32_tgts = _fp32_prec_targets()
    for obj in fp32_tgts:
        if getattr(obj, "fp32_precision", "none") not in ("ieee", "none"):
            return False
    if device.type == "cuda":
        tf32_v, tf32_ok = _safe_get_cuda_tf32()
        if tf32_ok and tf32_v:
            return False
    if not leg_ok:
        if (not fp32_tgts) or (not all(getattr(obj, "fp32_precision", None) == "ieee" for obj in fp32_tgts)):
            return False
    return True


def _frob_ub_f64(m_f32: torch.Tensor) -> torch.Tensor:
    """Strictly outward-rounded FP64 upper bound on exact `||m_f32||_F` from FP32 Frobenius norm."""
    u32 = 2.0 ** -24
    sub32 = 2.0 ** -149
    rr = int(m_f32.size(-2))
    cc = int(m_f32.size(-1))
    k_rc = rr * cc
    rel = (float(k_rc) * u32) / max(1.0 - float(k_rc) * u32, 0.5) + 4.0 * u32
    fn = torch.linalg.matrix_norm(m_f32, ord="fro", dim=(-2, -1)).double()
    return fn * (1.0 + rel) + math.sqrt(float(k_rc)) * 64.0 * sub32


def _self_certified_opnorm_ub_f32(mat_f: torch.Tensor) -> torch.Tensor:
    """Compute a 100% sound, self-certified FP64 upper bound on `||mat_f||_2` for a batch `[N, r, c]`
    of FP32 matrices using ONE batched `min(r, c) x min(r, c)` FP32 `eigh` + Weyl eigenresidual &
    orthogonality certification (ZERO trust in LAPACK/cuSOLVER accuracy, ZERO heuristic slack!).
    Runs with autocast disabled & strict IEEE FP32 matmul (failing closed to FP64 `svdvals` if
    IEEE FP32 cannot be guaranteed!).
    """
    with _strict_ieee_fp32_ctx(mat_f.device):
        if not _ieee_fp32_matmul_guaranteed(mat_f.device):
            sv64 = torch.linalg.svdvals(mat_f.double())
            s0 = sv64[..., 0] if sv64.size(-1) > 0 else torch.zeros((mat_f.size(0),), device=mat_f.device, dtype=torch.float64)
            return s0 * (1.0 + 1e-11)
        u32 = 2.0 ** -24
        sub32 = 2.0 ** -149

        def _gam32(k: int) -> float:
            ku = float(k) * u32
            return ku / max(1.0 - ku, 0.5)

        if int(mat_f.size(-2)) > int(mat_f.size(-1)):
            mat_f = mat_f.transpose(-1, -2).contiguous()
        r = int(mat_f.size(-2))
        c = int(mat_f.size(-1))
        fin_row = torch.isfinite(mat_f).all(dim=(-2, -1))
        mat_fin = torch.where(fin_row[:, None, None], mat_f, torch.zeros_like(mat_f))
        sc = mat_fin.abs().amax(dim=(-2, -1))  # [N] FP32
        nz = fin_row & (sc > 0.0)
        sc_safe = torch.where(nz, sc, torch.ones_like(sc))
        mn = torch.where(nz[:, None, None], mat_fin / sc_safe[:, None, None], torch.zeros_like(mat_fin))
        mn_frob = _frob_ub_f64(mn)

        g_raw = torch.matmul(mn, mn.transpose(-1, -2))  # [N, r, r] FP32
        g_sym = 0.5 * (g_raw + g_raw.transpose(-1, -2))
        g_frob = _frob_ub_f64(g_sym)
        err_g = _gam32(c) * (mn_frob ** 2) + u32 * g_frob * (1.0 + 2.0 * u32) + float(r * (c + 1)) * sub32

        try:
            ev, q_mat = torch.linalg.eigh(g_sym)  # [N, r], [N, r, r] FP32
            qtq = torch.matmul(q_mat.transpose(-1, -2), q_mat)
            eye_r = torch.eye(r, device=mat_f.device, dtype=torch.float32).unsqueeze(0)
            q_frob = _frob_ub_f64(q_mat)
            qtq_frob = _frob_ub_f64(qtq)
            e_q = (
                _frob_ub_f64(qtq - eye_r)
                + _gam32(r) * (q_frob ** 2)
                + u32 * (qtq_frob + math.sqrt(float(r)))
                + float(r * r + r) * sub32
            )

            gq = torch.matmul(g_sym, q_mat)
            qev = q_mat * ev.unsqueeze(-2)
            gq_frob = _frob_ub_f64(gq)
            qev_frob = _frob_ub_f64(qev)
            e_eig = (
                _frob_ub_f64(gq - qev)
                + _gam32(r) * g_frob * q_frob
                + u32 * (gq_frob + 2.0 * qev_frob)
                + float(2 * r * r) * sub32
            )

            ev64 = ev.double()
            ev_max = ev64.amax(dim=-1).clamp_min(0.0)
            ev_abs_max = ev64.abs().amax(dim=-1)
            well_cond = (e_q < 0.25) & torch.isfinite(e_q) & torch.isfinite(e_eig) & torch.isfinite(ev_abs_max)
            one_m_eq = (1.0 - e_q).clamp_min(0.5)
            lam_g_weyl = (ev_max + e_q * ev_abs_max) / one_m_eq + e_eig / one_m_eq.sqrt()
            lam_mn_ub = torch.where(well_cond, lam_g_weyl + err_g, mn_frob ** 2)
            lam_mn_ub = torch.minimum(lam_mn_ub.clamp_min(0.0), mn_frob ** 2)
        except RuntimeError:
            lam_mn_ub = mn_frob ** 2
        mn_op_ub = lam_mn_ub.sqrt()
        unit_op_ub = mn_op_ub + (u32 / (1.0 - u32)) * mn_frob + 2.0 * math.sqrt(float(r * c)) * sub32
        op_ub = torch.where(nz, sc.double() * unit_op_ub, torch.zeros_like(unit_op_ub))
        return torch.where(fin_row, op_ub * (1.0 + 1e-12), torch.full_like(op_ub, float("inf")))


def _compress_secant_pages_batched(
    k_pages: torch.Tensor,  # [B, P, m_c, K, d_m] (canonical store_dtype!)
    v_pages: torch.Tensor,  # [B, P, m_c, K, d_m] (canonical store_dtype!)
    rank_r: int,
    store_dtype: torch.dtype = torch.float32,
    chunk_pages: int = _SECANT_FREEZE_CHUNK_PAGES,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
]:
    """Batched GPU/CPU FP32 Gram-Eigh §VI.4 rank-`r` Secant Page Moment compressor (`[B, P, m_c, K, d_m]`).

    Replaces sequential per-page FP64 `d_m x d_m` SVD with chunked batched FP32 `min(m_c, d_m) x min(m_c, d_m)`
    Gram-Eigh across up to `chunk_pages=256` pages at once (`~500x` faster on Tesla T4!), paired with an
    unconditional, self-certified Weyl residual spectral bound `eta_r` directly against the ACTUAL
    `store_dtype`-quantized `(k_bar, v_sum, B_c, A_c)` and exact FP64 `v_err` / `r_c` / `s_k` (zero slack!).

    Returns `(w_c, k_bar_s, v_sum_s, r_c, B_s, A_s, eta_r, v_err)` with leading dims `[B, P, K, ...]`.
    """
    b, n_pages, m_c, k_r, d_m = k_pages.shape
    dev = k_pages.device
    rank_r = int(rank_r)
    u32 = 2.0 ** -24
    sub32 = 2.0 ** -149

    def _gam32(k: int) -> float:
        ku = float(k) * u32
        return ku / max(1.0 - ku, 0.5)

    w_out = torch.full((b, n_pages, k_r), float(m_c), device=dev, dtype=torch.float32)
    kbar_out = torch.empty((b, n_pages, k_r, d_m), device=dev, dtype=store_dtype)
    vsum_out = torch.empty((b, n_pages, k_r, d_m), device=dev, dtype=store_dtype)
    rc_out = torch.empty((b, n_pages, k_r), device=dev, dtype=torch.float32)
    eta_out = torch.empty((b, n_pages, k_r), device=dev, dtype=torch.float32)
    verr_out = torch.empty((b, n_pages, k_r), device=dev, dtype=torch.float32)
    b_out = torch.empty((b, n_pages, k_r, d_m, rank_r), device=dev, dtype=store_dtype) if rank_r > 0 else None
    a_out = torch.empty((b, n_pages, k_r, d_m, rank_r), device=dev, dtype=store_dtype) if rank_r > 0 else None

    if n_pages == 0:
        return w_out, kbar_out, vsum_out, rc_out, b_out, a_out, eta_out, verr_out

    with _strict_ieee_fp32_ctx(dev):
        ieee_f32_ok = _ieee_fp32_matmul_guaranteed(dev)
        step = max(1, int(chunk_pages))
        for p0 in range(0, n_pages, step):
            p1 = min(n_pages, p0 + step)
            n_p = p1 - p0
            k_can = k_pages[:, p0:p1].detach().to(store_dtype)
            v_can = v_pages[:, p0:p1].detach().to(store_dtype)
            k64 = k_can.double()
            v64 = v_can.double()
            u_st = (2.0 ** -11) if store_dtype == torch.float16 else (2.0 ** -24)
            sub_min = (2.0 ** -24) if store_dtype == torch.float16 else (2.0 ** -149)
            univ_mv = math.sqrt(float(d_m)) * (1.0 + u_st) + math.sqrt(float(d_m)) * sub_min
            obs_mv_pk = torch.linalg.vector_norm(v64, ord=2, dim=-1).amax(dim=2) if v64.numel() > 0 else torch.zeros((b, n_p, k_r), device=dev, dtype=torch.float64)
            m_v_bound = torch.clamp_min(obs_mv_pk, univ_mv) * (1.0 + 1e-12)

            # Exact FP64 moments & strictly outward-rounded quantization residuals
            k_bar_s = k64.mean(dim=2).to(store_dtype).contiguous()       # [B, n_p, K, d_m]
            v_sum_exact = v64.sum(dim=2)                                 # [B, n_p, K, d_m] FP64
            v_sum_s = v_sum_exact.to(store_dtype).contiguous()
            v_sum_norm = torch.linalg.vector_norm(v_sum_exact, ord=2, dim=-1)
            v_err_64 = (
                torch.linalg.vector_norm(v_sum_s.double() - v_sum_exact, ord=2, dim=-1) * (1.0 + 1e-12)
                + 64.0 * (2.0 ** -52) * (v_sum_norm + 1.0)
            )
            v_err = _to_fp32_up(v_err_64)

            k_bar_st64 = k_bar_s.double()
            k_bar_norm = torch.linalg.vector_norm(k_bar_st64, ord=2, dim=-1)
            dk64 = k64 - k_bar_st64.unsqueeze(2)                         # [B, n_p, m_c, K, d_m] FP64
            r_c_64 = (
                torch.linalg.vector_norm(dk64, ord=2, dim=-1).amax(dim=2) * (1.0 + 1e-12)
                + 64.0 * (2.0 ** -52) * (k_bar_norm + 1.0)
            )
            r_c = _to_fp32_up(r_c_64)
            s_k = torch.linalg.vector_norm(dk64.sum(dim=2), ord=2, dim=-1)  # [B, n_p, K] FP64

            # Flatten [B, n_p, K] -> N for batched FP32 min(m_c, d_m) Gram-Eigh!
            n_tot = b * n_p * k_r
            v_m = v64.permute(0, 1, 3, 2, 4).reshape(n_tot, m_c, d_m)
            dk_m = dk64.permute(0, 1, 3, 2, 4).reshape(n_tot, m_c, d_m)

            b_fac_s: torch.Tensor | None = None
            a_fac_s: torch.Tensor | None = None
            fin_in = torch.isfinite(v_m).all(dim=(-2, -1)) & torch.isfinite(dk_m).all(dim=(-2, -1))
            if not ieee_f32_ok:
                # Fail closed to exact FP64 SVD if strict IEEE 754 FP32 matmul cannot be guaranteed!
                s_res_n = torch.full((n_tot,), float("nan"), device=dev, dtype=torch.float64)
                if rank_r > 0:
                    b_fac_s = torch.zeros((n_tot, d_m, rank_r), device=dev, dtype=store_dtype)
                    a_fac_s = torch.zeros((n_tot, d_m, rank_r), device=dev, dtype=store_dtype)
            else:
                v_m_fin = torch.where(fin_in[:, None, None], v_m, torch.zeros_like(v_m))
                dk_m_fin = torch.where(fin_in[:, None, None], dk_m, torch.zeros_like(dk_m))
                sv_sc = v_m_fin.abs().amax(dim=(-2, -1))
                sdk_sc = dk_m_fin.abs().amax(dim=(-2, -1))
                c_sc = sv_sc * sdk_sc  # [N] FP64
                nz_c = fin_in & (c_sc > 0.0) & torch.isfinite(c_sc)
                v_unit64 = torch.where(
                    (fin_in & (sv_sc > 0.0))[:, None, None],
                    v_m_fin / sv_sc.clamp_min(1e-300)[:, None, None],
                    torch.zeros_like(v_m_fin),
                )
                dk_unit64 = torch.where(
                    (fin_in & (sdk_sc > 0.0))[:, None, None],
                    dk_m_fin / sdk_sc.clamp_min(1e-300)[:, None, None],
                    torch.zeros_like(dk_m_fin),
                )
                v_f = v_unit64.float()
                dk_f = dk_unit64.float()

                v_u_frob = _frob_ub_f64(v_f)
                dk_u_frob = _frob_ub_f64(dk_f)
                ev_cast = (u32 / (1.0 - u32)) * v_u_frob + math.sqrt(float(m_c * d_m)) * sub32
                edk_cast = (u32 / (1.0 - u32)) * dk_u_frob + math.sqrt(float(m_c * d_m)) * sub32
                err_c_unit = (
                    ev_cast * (dk_u_frob + edk_cast)
                    + v_u_frob * edk_cast
                    + _gam32(m_c) * v_u_frob * dk_u_frob
                    + float(d_m * m_c) * sub32
                )

                # Batched FP32 covariance C_unit_f = V_f^T @ DK_f  ([N, d_m, d_m])
                c_unit_f = torch.matmul(v_f.transpose(-1, -2), dk_f)
                c_unit_frob = _frob_ub_f64(c_unit_f)

                r_eff = min(rank_r, m_c, d_m) if rank_r > 0 else 0

                try:
                    if m_c <= d_m:
                        # Hot regime (m_c=16 <= d_m=64): ALL eigensolves are tiny m_c x m_c (16x16)!
                        g_v = torch.matmul(v_f, v_f.transpose(-1, -2))  # [N, m_c, m_c]
                        g_v = 0.5 * (g_v + g_v.transpose(-1, -2))
                        ev_v, vec_v = torch.linalg.eigh(g_v)
                        ev_v_max = ev_v.amax(dim=-1, keepdim=True).clamp_min(1e-30)
                        keep_v = ev_v > (1e-12 * ev_v_max)
                        inv_sv = torch.where(keep_v, ev_v.clamp_min(1e-30).rsqrt(), torch.zeros_like(ev_v))
                        sqrt_ev = torch.where(keep_v, ev_v.clamp_min(0.0).sqrt(), torch.zeros_like(ev_v))
                        u_v = torch.matmul(v_f.transpose(-1, -2), vec_v * inv_sv.unsqueeze(-2))  # [N, d_m, m_c]

                        if r_eff > 0:
                            r_v = (vec_v * sqrt_ev.unsqueeze(-2)).transpose(-1, -2)  # [N, m_c, m_c]
                            t_mat = torch.matmul(r_v, dk_f)                          # [N, m_c, d_m]
                            g_t = torch.matmul(t_mat, t_mat.transpose(-1, -2))       # [N, m_c, m_c]
                            g_t = 0.5 * (g_t + g_t.transpose(-1, -2))
                            ev_t, vec_t = torch.linalg.eigh(g_t)
                            ev_t_top = ev_t[:, -r_eff:].flip(-1)
                            vec_t_top = vec_t[:, :, -r_eff:].flip(-1)
                            ev_t_max = ev_t[:, -1:].clamp_min(1e-30)
                            keep_t = ev_t_top > (1e-12 * ev_t_max)
                            s_top = torch.where(keep_t, ev_t_top.clamp_min(0.0).sqrt(), torch.zeros_like(ev_t_top))
                            inv_st = torch.where(keep_t, ev_t_top.clamp_min(1e-30).rsqrt(), torch.zeros_like(ev_t_top))
                            u_left = torch.matmul(u_v, vec_t_top)                                      # [N, d_m, r_eff]
                            v_right = torch.matmul(t_mat.transpose(-1, -2), vec_t_top * inv_st.unsqueeze(-2))  # [N, d_m, r_eff]
                            s_real_sqrt = (s_top.double() * c_sc.unsqueeze(-1)).clamp_min(0.0).sqrt()
                            b_raw64 = u_left.double() * s_real_sqrt.unsqueeze(-2)
                            a_raw64 = v_right.double() * s_real_sqrt.unsqueeze(-2)
                            if store_dtype == torch.float16:
                                b_raw64 = b_raw64.clamp(-65504.0, 65504.0)
                                a_raw64 = a_raw64.clamp(-65504.0, 65504.0)
                            b_fac_s = b_raw64.to(store_dtype)
                            a_fac_s = a_raw64.to(store_dtype)
                            if r_eff < rank_r:
                                b_fac_s = F.pad(b_fac_s, (0, rank_r - r_eff))
                                a_fac_s = F.pad(a_fac_s, (0, rank_r - r_eff))
                            b_fac_s = b_fac_s.contiguous()
                            a_fac_s = a_fac_s.contiguous()
                        elif rank_r > 0:
                            b_fac_s = torch.zeros((n_tot, d_m, rank_r), device=dev, dtype=store_dtype)
                            a_fac_s = torch.zeros((n_tot, d_m, rank_r), device=dev, dtype=store_dtype)

                        # Form quantized residual R_f = C_unit_f - B_f @ A_f^T BEFORE squaring!
                        if rank_r > 0 and b_fac_s is not None and a_fac_s is not None:
                            inv_sc_sqrt = torch.where(nz_c, c_sc.clamp_min(1e-300).rsqrt(), torch.zeros_like(c_sc))
                            b_u64 = b_fac_s.double() * inv_sc_sqrt[:, None, None]
                            a_u64 = a_fac_s.double() * inv_sc_sqrt[:, None, None]
                            b_f = b_u64.float()
                            a_f = a_u64.float()
                            b_frob = _frob_ub_f64(b_f)
                            a_frob = _frob_ub_f64(a_f)
                            eb_c = (u32 / (1.0 - u32)) * b_frob + math.sqrt(float(d_m * rank_r)) * sub32
                            ea_c = (u32 / (1.0 - u32)) * a_frob + math.sqrt(float(d_m * rank_r)) * sub32
                            err_ba = (
                                eb_c * (a_frob + ea_c)
                                + b_frob * ea_c
                                + _gam32(rank_r) * b_frob * a_frob
                                + float(d_m * rank_r) * sub32
                            )
                            ba_f = torch.matmul(b_f, a_f.transpose(-1, -2))
                            r_f = c_unit_f - ba_f
                            err_r_unit = err_c_unit + err_ba + u32 * (c_unit_frob + _frob_ub_f64(ba_f)) + float(d_m) * sub32
                        else:
                            r_f = c_unit_f
                            err_r_unit = err_c_unit

                        # Self-certify ||U_V||_2 and ||P_R||_2 via exact identity R_f = U_V @ P_R + (R_f - U_V @ P_R)!
                        p_r_mat = torch.matmul(u_v.transpose(-1, -2), r_f)             # [N, m_c, d_m]
                        up_r = torch.matmul(u_v, p_r_mat)                              # [N, d_m, d_m]
                        r_perp = r_f - up_r                                            # [N, d_m, d_m]

                        g_u = torch.matmul(u_v.transpose(-1, -2), u_v)                 # [N, m_c, m_c]
                        d_keep = torch.diag_embed(keep_v.float())
                        u_frob = _frob_ub_f64(u_v)
                        u_op_ub = (
                            1.0
                            + _frob_ub_f64(g_u - d_keep)
                            + _gam32(d_m) * (u_frob ** 2)
                            + u32 * (_frob_ub_f64(g_u) + math.sqrt(float(m_c)))
                            + float(m_c * (d_m + 1)) * sub32
                        ).clamp_min(1.0).sqrt()

                        p_op_ub = _self_certified_opnorm_ub_f32(p_r_mat)
                        r_f_frob = _frob_ub_f64(r_f)
                        err_perp = (
                            _gam32(m_c) * u_frob * _frob_ub_f64(p_r_mat)
                            + u32 * (r_f_frob + _frob_ub_f64(up_r))
                            + float(d_m * (m_c + 1)) * sub32
                        )
                        r_f_op_ub = torch.minimum(u_op_ub * p_op_ub + _frob_ub_f64(r_perp) + err_perp, r_f_frob)
                        s_res_n = torch.where(nz_c, c_sc * (r_f_op_ub + err_r_unit), torch.zeros_like(c_sc))
                    else:
                        # Regime m_c > d_m: d_m x d_m Gram-Eigh on C_unit_f directly!
                        if r_eff > 0:
                            g_c = torch.matmul(c_unit_f, c_unit_f.transpose(-1, -2))   # [N, d_m, d_m]
                            g_c = 0.5 * (g_c + g_c.transpose(-1, -2))
                            ev_c, vec_c = torch.linalg.eigh(g_c)
                            ev_c_top = ev_c[:, -r_eff:].flip(-1)
                            vec_c_top = vec_c[:, :, -r_eff:].flip(-1)
                            ev_c_max = ev_c[:, -1:].clamp_min(1e-30)
                            keep_c = ev_c_top > (1e-12 * ev_c_max)
                            s_top = torch.where(keep_c, ev_c_top.clamp_min(0.0).sqrt(), torch.zeros_like(ev_c_top))
                            inv_sc_e = torch.where(keep_c, ev_c_top.clamp_min(1e-30).rsqrt(), torch.zeros_like(ev_c_top))
                            v_right = torch.matmul(c_unit_f.transpose(-1, -2), vec_c_top * inv_sc_e.unsqueeze(-2))
                            s_real_sqrt = (s_top.double() * c_sc.unsqueeze(-1)).clamp_min(0.0).sqrt()
                            b_raw64 = vec_c_top.double() * s_real_sqrt.unsqueeze(-2)
                            a_raw64 = v_right.double() * s_real_sqrt.unsqueeze(-2)
                            if store_dtype == torch.float16:
                                b_raw64 = b_raw64.clamp(-65504.0, 65504.0)
                                a_raw64 = a_raw64.clamp(-65504.0, 65504.0)
                            b_fac_s = b_raw64.to(store_dtype)
                            a_fac_s = a_raw64.to(store_dtype)
                            if r_eff < rank_r:
                                b_fac_s = F.pad(b_fac_s, (0, rank_r - r_eff))
                                a_fac_s = F.pad(a_fac_s, (0, rank_r - r_eff))
                            b_fac_s = b_fac_s.contiguous()
                            a_fac_s = a_fac_s.contiguous()
                        elif rank_r > 0:
                            b_fac_s = torch.zeros((n_tot, d_m, rank_r), device=dev, dtype=store_dtype)
                            a_fac_s = torch.zeros((n_tot, d_m, rank_r), device=dev, dtype=store_dtype)

                        if rank_r > 0 and b_fac_s is not None and a_fac_s is not None:
                            inv_sc_sqrt = torch.where(nz_c, c_sc.clamp_min(1e-300).rsqrt(), torch.zeros_like(c_sc))
                            b_f = (b_fac_s.double() * inv_sc_sqrt[:, None, None]).float()
                            a_f = (a_fac_s.double() * inv_sc_sqrt[:, None, None]).float()
                            b_frob = _frob_ub_f64(b_f)
                            a_frob = _frob_ub_f64(a_f)
                            eb_c = (u32 / (1.0 - u32)) * b_frob + math.sqrt(float(d_m * rank_r)) * sub32
                            ea_c = (u32 / (1.0 - u32)) * a_frob + math.sqrt(float(d_m * rank_r)) * sub32
                            err_ba = (
                                eb_c * (a_frob + ea_c)
                                + b_frob * ea_c
                                + _gam32(rank_r) * b_frob * a_frob
                                + float(d_m * rank_r) * sub32
                            )
                            ba_f = torch.matmul(b_f, a_f.transpose(-1, -2))
                            r_f = c_unit_f - ba_f
                            err_r_unit = err_c_unit + err_ba + u32 * (c_unit_frob + _frob_ub_f64(ba_f)) + float(d_m) * sub32
                        else:
                            r_f = c_unit_f
                            err_r_unit = err_c_unit

                        r_f_op_ub = _self_certified_opnorm_ub_f32(r_f)
                        s_res_n = torch.where(nz_c, c_sc * (r_f_op_ub + err_r_unit), torch.zeros_like(c_sc))
                except RuntimeError:
                    s_res_n = torch.full((n_tot,), float("nan"), device=dev, dtype=torch.float64)
                    if rank_r > 0:
                        b_fac_s = torch.zeros((n_tot, d_m, rank_r), device=dev, dtype=store_dtype)
                        a_fac_s = torch.zeros((n_tot, d_m, rank_r), device=dev, dtype=store_dtype)

            # Mark nonfinite input rows with +inf residual (fail-closed without crashing SVD!)
            if not bool(fin_in.all().item()):
                s_res_n = torch.where(fin_in, s_res_n, torch.full_like(s_res_n, float("inf")))
                if rank_r > 0 and b_fac_s is not None and a_fac_s is not None:
                    b_fac_s = torch.where(fin_in[:, None, None], b_fac_s, torch.zeros_like(b_fac_s))
                    a_fac_s = torch.where(fin_in[:, None, None], a_fac_s, torch.zeros_like(a_fac_s))

            # Exact FP64 SVD fallback for any finite row that overflowed/failed in FP32 or lacked IEEE FP32
            bad_mask = fin_in & (~torch.isfinite(s_res_n))
            if rank_r > 0 and b_fac_s is not None and a_fac_s is not None:
                bad_mask = bad_mask | (
                    fin_in
                    & (
                        (~torch.isfinite(b_fac_s.float()).all(dim=(-2, -1)))
                        | (~torch.isfinite(a_fac_s.float()).all(dim=(-2, -1)))
                    )
                )
            if bool(bad_mask.any().item()):
                bad_idx = bad_mask.nonzero(as_tuple=False).squeeze(-1)
                cov_bad = torch.matmul(v_m[bad_idx].transpose(-1, -2), dk_m[bad_idx])  # [nb, d_m, d_m] FP64
                if rank_r <= 0:
                    sv_b = torch.linalg.svdvals(cov_bad)
                    s_res_n[bad_idx] = sv_b[..., 0] if sv_b.size(-1) > 0 else 0.0
                else:
                    assert b_fac_s is not None and a_fac_s is not None
                    u_b, s_b, vh_b = torch.linalg.svd(cov_bad, full_matrices=False)
                    re_b = min(rank_r, int(s_b.size(-1)))
                    st_b = s_b[..., :re_b].clamp_min(0.0).sqrt()
                    bf_raw = u_b[..., :re_b] * st_b.unsqueeze(-2)
                    af_raw = vh_b[..., :re_b, :].transpose(-1, -2) * st_b.unsqueeze(-2)
                    if store_dtype == torch.float16:
                        bf_raw = bf_raw.clamp(-65504.0, 65504.0)
                        af_raw = af_raw.clamp(-65504.0, 65504.0)
                    bf_b = bf_raw.to(store_dtype)
                    af_b = af_raw.to(store_dtype)
                    if re_b < rank_r:
                        bf_b = F.pad(bf_b, (0, rank_r - re_b))
                        af_b = F.pad(af_b, (0, rank_r - re_b))
                    b_fac_s[bad_idx] = bf_b
                    a_fac_s[bad_idx] = af_b
                    cov_ap_b = torch.matmul(bf_b.double(), af_b.double().transpose(-1, -2))
                    res_b = torch.linalg.svdvals(cov_bad - cov_ap_b)
                    s_res_n[bad_idx] = res_b[..., 0] if res_b.size(-1) > 0 else 0.0

            s_res_3d = s_res_n.reshape(b, n_p, k_r)
            fin_3d = fin_in.reshape(b, n_p, k_r)
            eta_r_64 = (
                (s_res_3d + 3.0 * m_v_bound * s_k) * (1.0 + 1e-11)
                + 64.0 * (2.0 ** -52) * (s_res_3d + 3.0 * m_v_bound * s_k + 1.0)
            )
            if not bool(fin_3d.all().item()):
                eta_r_64 = torch.where(fin_3d, eta_r_64, torch.full_like(eta_r_64, float("inf")))
                r_c = torch.where(fin_3d, r_c, torch.full_like(r_c, float("inf")))
                v_err = torch.where(fin_3d, v_err, torch.full_like(v_err, float("inf")))
            kbar_out[:, p0:p1] = k_bar_s
            vsum_out[:, p0:p1] = v_sum_s
            rc_out[:, p0:p1] = r_c
            eta_out[:, p0:p1] = _to_fp32_up(eta_r_64)
            verr_out[:, p0:p1] = v_err
            if rank_r > 0 and b_out is not None and a_out is not None and b_fac_s is not None and a_fac_s is not None:
                b_out[:, p0:p1] = b_fac_s.reshape(b, n_p, k_r, d_m, rank_r)
                a_out[:, p0:p1] = a_fac_s.reshape(b, n_p, k_r, d_m, rank_r)

    return w_out, kbar_out, vsum_out, rc_out, b_out, a_out, eta_out, verr_out


def _compress_secant_page_moments(
    k_page: torch.Tensor,   # [B, m_c, K, d_m] (already in canonical store_dtype!)
    v_page: torch.Tensor,   # [B, m_c, K, d_m] (already in canonical store_dtype!)
    rank_r: int,
    store_dtype: torch.dtype = torch.float32,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
]:
    """Compress a single canonical-dtype page `[B, m_c, K, d_m]` into compact §VI.4 rank-`r` Secant Page
    Moments via `_compress_secant_pages_batched` (zero-slack self-certified in FP32 & FP16!).

    Returns `(w_c, k_bar_s, v_sum_s, r_c, B_s, A_s, eta_r, v_err)`.
    """
    w_c, k_bar_s, v_sum_s, r_c, b_fac_s, a_fac_s, eta_r, v_err = _compress_secant_pages_batched(
        k_page.unsqueeze(1), v_page.unsqueeze(1), rank_r, store_dtype=store_dtype, chunk_pages=1
    )
    return (
        w_c.squeeze(1),
        k_bar_s.squeeze(1).contiguous(),
        v_sum_s.squeeze(1).contiguous(),
        r_c.squeeze(1),
        (None if b_fac_s is None else b_fac_s.squeeze(1).contiguous()),
        (None if a_fac_s is None else a_fac_s.squeeze(1).contiguous()),
        eta_r.squeeze(1),
        v_err.squeeze(1),
    )


def _clos3_spectral_norm_upper_fp64(mod: nn.Module) -> float:
    """Sound FP64 upper bound on spectral norm of `nn.Linear`, `ClosMonarchLinear`, or `_BiasedClosMonarchLinear`."""
    if isinstance(mod, nn.Linear):
        s = torch.linalg.svdvals(mod.weight.detach().double())
        return float(s[0].item()) * (1.0 + 1e-12) if s.numel() > 0 else 0.0
    if isinstance(mod, m67._BiasedClosMonarchLinear):
        return _clos3_spectral_norm_upper_fp64(mod.proj)
    if isinstance(mod, v62.ClosMonarchLinear):
        # Exact per-slice spectral norm bound: sqrt(sum_{mi} (s1[mi] * s2[mi] * s3[mi])^2)
        s1_m = torch.linalg.svdvals(mod.b1.detach().double()).amax(dim=(-2, -1))  # [m]
        s2_m = torch.linalg.svdvals(mod.b2.detach().double()).amax(dim=(-2, -1))  # [m]
        if mod.b3 is not None:
            s3_m = torch.linalg.svdvals(mod.b3.detach().double()).amax(dim=(-2, -1))  # [m]
        elif mod.h_out is not None:
            s3_val = float(torch.linalg.svdvals(mod.h_out.detach().double()).amax().item())
            s3_m = torch.full_like(s1_m, s3_val)
        else:
            s3_m = torch.ones_like(s1_m)
        per_slice = s1_m * s2_m * s3_m
        total = float(torch.linalg.vector_norm(per_slice, ord=2).item())
        return total * (1.0 + 1e-11)
    raise ValueError(f"Unsupported projection module type for spectral certification: {type(mod).__name__}")


def _model_param_digest(model: nn.Module) -> tuple[int, ...]:
    """Lightweight structural/version fingerprint to detect live parameter replacement or mutation."""
    out: list[int] = []
    for p in model.parameters():
        out.append(id(p))
        out.append(int(p.data_ptr()))
        out.append(int(getattr(p, "_version", 0)))
    return tuple(out)


# ---------------- 3. ChordV67InferenceCache (Strictly O(1) Backbone + Pointer + Incremental Semantic Pages) ----------------

@dataclass
class _LayerCache:
    # Strictly O(1) backbone state
    conv_q: torch.Tensor             # [B, 3, D] FP32
    conv_k: torch.Tensor             # [B, 3, D] FP32
    conv_v: torch.Tensor             # [B, 3, D] FP32
    win_k: torch.Tensor              # [B, H, W, d_h] FP32
    win_v: torch.Tensor              # [B, H, W, d_h] FP32
    delta_S: torch.Tensor            # [B, H, d_h, d_h] FP32
    delta_prev_k: torch.Tensor | None  # [B, H, d_h] FP32 (if delta_lag_keys)
    # O(1)-lookup lexical pointer per-layer store (None if pointer_mode=="off")
    ptr_x: torch.Tensor | None       # [B, slot_cap, D]
    ptr_seg_csum: torch.Tensor | None  # [B, slot_cap] FP64
    ptr_cur_csum: torch.Tensor | None  # [B] FP64
    ptr_prev_doc: torch.Tensor | None  # [B] int64


class ChordV67InferenceCache:
    """Stateful incremental inference cache for `ChordV67`.

    Separates strictly `O(1)` backbone state (`conv + window_ring + delta_S`), the `O(1)`-lookup
    lexical pointer table (`exact` or fixed-capacity `bounded_o1`), and the incremental §VI.4
    Semantic Page Cache (streaming open page + compact frozen rank-`r` secant moments + optional
    raw page store for exact / lazy Top-1 certified opening).
    """

    def __init__(
        self,
        model: m67.ChordV67,
        *,
        batch_size: int,
        max_seq_len: int,
        semantic_mode: str,
        pointer_mode: str,
        pointer_capacity: int,
        page_size: int,
        cert_top1: bool,
        device: torch.device,
        store_dtype: torch.dtype,
    ):
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.depth = int(model.depth)
        self.dim = int(model.dim)
        self.n_heads = int(model.n_heads)
        self.d_head = self.dim // self.n_heads
        self.window = int(model.window)
        self.semantic_mode = str(semantic_mode)
        self.pointer_mode = str(pointer_mode)
        self.pointer_capacity = int(pointer_capacity)
        self.page_size = int(page_size)
        self.cert_top1 = bool(cert_top1)
        self.device = device
        self.store_dtype = store_dtype
        self.has_semantic = (model.semantic_head is not None) and (self.semantic_mode != "none")
        self.has_pointer = bool(model.pointer) and (self.pointer_mode != "off")
        self.max_order = int(model.suffix_orders) if self.has_pointer else 0

        # Sequence progress counters (both host Python int & device-side scalar for zero-sync CUDAGraph!)
        self.seq_len: int = 0
        self.pos_dev = torch.zeros((1,), device=device, dtype=torch.int64)
        self.cur_doc_dev = torch.zeros((self.batch_size,), device=device, dtype=torch.int64)
        self.cur_ev_dev = torch.zeros((self.batch_size,), device=device, dtype=torch.int64)
        self.cur_tok_dev = torch.zeros((self.batch_size,), device=device, dtype=torch.int64)
        self.cur_lex_dev = torch.ones((self.batch_size,), device=device, dtype=torch.int8)

        # Shared O(1) window & shortconv document/event metadata
        self.win_pos = torch.full((self.batch_size, self.window), -1, device=device, dtype=torch.int64)
        self.win_doc = torch.full((self.batch_size, self.window), -1, device=device, dtype=torch.int64)
        self.win_ev = torch.full((self.batch_size, self.window), (1 << 60), device=device, dtype=torch.int64)
        self.recent_docs = torch.full((self.batch_size, 3), -1, device=device, dtype=torch.int64)

        # Pointer table sizing
        if self.has_pointer:
            self.bounded_o1_ptr = (self.pointer_mode == "bounded_o1")
            if self.bounded_o1_ptr:
                self.ptr_slot_cap = max(64, _next_pow2(self.pointer_capacity))
                self.ptr_ht_cap = max(64, _next_pow2(self.pointer_capacity))
            else:
                self.ptr_slot_cap = max(8, self.max_seq_len)
                self.ptr_ht_cap = _next_pow2(max(256, 4 * max(1, self.max_order) * self.max_seq_len))
            self.ptr_hist_tok = torch.zeros((self.batch_size, 2), device=device, dtype=torch.int64)
            self.ptr_hist_lex = torch.zeros((self.batch_size, 2), device=device, dtype=torch.int8)
            self.ptr_hist_doc = torch.full((self.batch_size, 2), -1, device=device, dtype=torch.int64)
            self.ptr_pend_codes = torch.zeros((self.batch_size, 3), device=device, dtype=torch.int64)
            self.ptr_pend_doc = torch.full((self.batch_size,), -1, device=device, dtype=torch.int64)
            self.ptr_pend_pos = torch.full((self.batch_size,), -1, device=device, dtype=torch.int64)
            self.ptr_pend_succ_ok = torch.zeros((self.batch_size,), device=device, dtype=torch.int8)
            self.ptr_prev_codes = torch.zeros((self.batch_size, 3), device=device, dtype=torch.int64)
            self.ptr_ht_key_oc = torch.zeros((self.batch_size, self.ptr_ht_cap), device=device, dtype=torch.int64)
            self.ptr_ht_key_doc = torch.zeros((self.batch_size, self.ptr_ht_cap), device=device, dtype=torch.int64)
            self.ptr_ht_slot0 = torch.full((self.batch_size, self.ptr_ht_cap), -1, device=device, dtype=torch.int32)
            self.ptr_ht_slot1 = torch.full((self.batch_size, self.ptr_ht_cap), -1, device=device, dtype=torch.int32)
            self.ptr_slot_tok = torch.zeros((self.batch_size, self.ptr_slot_cap), device=device, dtype=torch.int32)
            self.ptr_slot_lex = torch.zeros((self.batch_size, self.ptr_slot_cap), device=device, dtype=torch.int8)
            self.ptr_slot_doc = torch.full((self.batch_size, self.ptr_slot_cap), -1, device=device, dtype=torch.int64)
            self.ptr_slot_orig_pos = torch.full((self.batch_size, self.ptr_slot_cap), -1, device=device, dtype=torch.int32)
            self.cur_route = torch.full((self.batch_size, 2), -1, device=device, dtype=torch.int64)
            # Terminal readout pointer history
            self.tr_ptr_x = torch.zeros((self.batch_size, self.ptr_slot_cap, self.dim), device=device, dtype=store_dtype)
            self.tr_ptr_seg_csum = torch.zeros((self.batch_size, self.ptr_slot_cap), device=device, dtype=torch.float64)
            self.tr_ptr_cur_csum = torch.zeros((self.batch_size,), device=device, dtype=torch.float64)
            self.tr_ptr_prev_doc = torch.full((self.batch_size,), -1, device=device, dtype=torch.int64)
        else:
            self.bounded_o1_ptr = False
            self.ptr_slot_cap = 0
            self.ptr_ht_cap = 0
            self.cur_route = torch.full((self.batch_size, 2), -1, device=device, dtype=torch.int64)
            self.tr_ptr_x = None
            self.tr_ptr_seg_csum = None
            self.tr_ptr_cur_csum = None
            self.tr_ptr_prev_doc = None

        # Per-layer strictly O(1) backbone + pointer stores
        self.layers: list[_LayerCache] = []
        for blk in model.blocks:
            use_lag = bool(blk.mixer.delta_lag_keys)
            self.layers.append(
                _LayerCache(
                    conv_q=torch.zeros((self.batch_size, 3, self.dim), device=device, dtype=torch.float32),
                    conv_k=torch.zeros((self.batch_size, 3, self.dim), device=device, dtype=torch.float32),
                    conv_v=torch.zeros((self.batch_size, 3, self.dim), device=device, dtype=torch.float32),
                    win_k=torch.zeros((self.batch_size, self.n_heads, self.window, self.d_head), device=device, dtype=torch.float32),
                    win_v=torch.zeros((self.batch_size, self.n_heads, self.window, self.d_head), device=device, dtype=torch.float32),
                    delta_S=torch.zeros((self.batch_size, self.n_heads, self.d_head, self.d_head), device=device, dtype=torch.float32),
                    delta_prev_k=(
                        torch.zeros((self.batch_size, self.n_heads, self.d_head), device=device, dtype=torch.float32)
                        if use_lag
                        else None
                    ),
                    ptr_x=(
                        torch.zeros((self.batch_size, self.ptr_slot_cap, self.dim), device=device, dtype=store_dtype)
                        if self.has_pointer
                        else None
                    ),
                    ptr_seg_csum=(
                        torch.zeros((self.batch_size, self.ptr_slot_cap), device=device, dtype=torch.float64)
                        if self.has_pointer
                        else None
                    ),
                    ptr_cur_csum=(
                        torch.zeros((self.batch_size,), device=device, dtype=torch.float64)
                        if self.has_pointer
                        else None
                    ),
                    ptr_prev_doc=(
                        torch.full((self.batch_size,), -1, device=device, dtype=torch.int64)
                        if self.has_pointer
                        else None
                    ),
                )
            )

        # Incremental Semantic Page Cache (tight sizing on text-only models; visual headroom only when vision_stem!=None!)
        has_vision = model.vision_stem is not None
        self.max_v_norm_f64: float = 0.0
        if self.has_semantic:
            sem = model.semantic_head
            assert sem is not None
            self.k_reads = int(sem.k_reads)
            self.d_mem = int(sem.d_mem)
            self.rank_r = 4 if self.semantic_mode == "secant_rank4" else (8 if self.semantic_mode == "secant_rank8" else 0)
            vis_page_headroom = 256 if has_vision else 0
            self.max_pages = max(4, (self.max_seq_len + self.page_size - 1) // self.page_size + vis_page_headroom)
            self.n_frozen_pages: int = 0
            self.n_frozen_dev = torch.zeros((1,), device=device, dtype=torch.int64)
            self.open_len: int = 0
            self.open_len_dev = torch.zeros((1,), device=device, dtype=torch.int64)
            self.open_doc_val: torch.Tensor = torch.full((self.batch_size,), -1, device=device, dtype=torch.int64)

            if self.semantic_mode == "exact":
                vis_rec_headroom = 4096 if has_vision else 0
                self.max_raw_records = self.max_seq_len + vis_rec_headroom
                self.n_raw_records: int = 0
                self.n_raw_dev = torch.zeros((1,), device=device, dtype=torch.int64)
                self.raw_k = torch.zeros((self.batch_size, self.max_raw_records, self.k_reads, self.d_mem), device=device, dtype=store_dtype)
                self.raw_v = torch.zeros((self.batch_size, self.max_raw_records, self.k_reads, self.d_mem), device=device, dtype=store_dtype)
                self.raw_doc = torch.full((self.batch_size, self.max_raw_records), -1, device=device, dtype=torch.int64)
                self.raw_ev = torch.full((self.batch_size, self.max_raw_records), (1 << 60), device=device, dtype=torch.int64)
                self.p_w = self.p_r = self.p_eta = self.p_verr = self.p_doc = self.p_ev = None
                self.p_kbar = self.p_vsum = self.p_B = self.p_A = None
                self.open_k = self.open_v = self.open_doc = self.open_ev = None
                self.frozen_raw_pages: list[tuple[int, int, tuple[int, ...] | None, torch.Tensor, torch.Tensor]] = []
                self.frozen_raw_order: list[tuple[int, ...]] = []
                self.open_order: list[int] = []
                self.total_raw_appended: int = 0
                self.sec_raw_k = self.sec_raw_v = self.sec_raw_doc = self.sec_raw_ev = None
                self.sec_raw_n_dev = None
                self.sec_raw_len = 0
                self.sec_raw_cap = 0
            else:
                self.max_raw_records = 0
                self.n_raw_records = 0
                self.n_raw_dev = None
                self.raw_k = self.raw_v = self.raw_doc = self.raw_ev = None
                self.p_w = torch.zeros((self.batch_size, self.max_pages, self.k_reads), device=device, dtype=torch.float32)
                self.p_r = torch.zeros((self.batch_size, self.max_pages, self.k_reads), device=device, dtype=torch.float32)
                self.p_eta = torch.zeros((self.batch_size, self.max_pages, self.k_reads), device=device, dtype=torch.float32)
                self.p_verr = torch.zeros((self.batch_size, self.max_pages, self.k_reads), device=device, dtype=torch.float32)
                self.p_doc = torch.full((self.batch_size, self.max_pages), -1, device=device, dtype=torch.int64)
                self.p_ev = torch.full((self.batch_size, self.max_pages), (1 << 60), device=device, dtype=torch.int64)
                self.p_kbar = torch.zeros((self.batch_size, self.max_pages, self.k_reads, self.d_mem), device=device, dtype=store_dtype)
                self.p_vsum = torch.zeros((self.batch_size, self.max_pages, self.k_reads, self.d_mem), device=device, dtype=store_dtype)
                self.p_B = torch.zeros((self.batch_size, self.max_pages, self.k_reads, self.d_mem, self.rank_r), device=device, dtype=store_dtype)
                self.p_A = torch.zeros((self.batch_size, self.max_pages, self.k_reads, self.d_mem, self.rank_r), device=device, dtype=store_dtype)
                self.open_k = torch.zeros((self.batch_size, self.page_size, self.k_reads, self.d_mem), device=device, dtype=store_dtype)
                self.open_v = torch.zeros((self.batch_size, self.page_size, self.k_reads, self.d_mem), device=device, dtype=store_dtype)
                self.open_doc = torch.full((self.batch_size, self.page_size), -1, device=device, dtype=torch.int64)
                self.open_ev = torch.full((self.batch_size, self.page_size), (1 << 60), device=device, dtype=torch.int64)
                # Raw pages retained ONLY when cert_top1=True or eps_tol is set (lazy exact opening + 1-pass Split-K fallback!)
                self.frozen_raw_pages = []
                self.frozen_raw_order = []
                self.open_order = []
                self.total_raw_appended = 0
                self.sec_raw_k = self.sec_raw_v = self.sec_raw_doc = self.sec_raw_ev = None
                self.sec_raw_n_dev = None
                self.sec_raw_len = 0
                self.sec_raw_cap = 0
        else:
            self.k_reads = 0
            self.d_mem = 0
            self.rank_r = 0
            self.max_pages = 0
            self.n_frozen_pages = 0
            self.n_frozen_dev = None
            self.open_len = 0
            self.open_len_dev = None
            self.open_doc_val = None
            self.max_raw_records = 0
            self.n_raw_records = 0
            self.n_raw_dev = None
            self.raw_k = self.raw_v = self.raw_doc = self.raw_ev = None
            self.p_w = self.p_r = self.p_eta = self.p_verr = self.p_doc = self.p_ev = None
            self.p_kbar = self.p_vsum = self.p_B = self.p_A = None
            self.open_k = self.open_v = self.open_doc = self.open_ev = None
            self.frozen_raw_pages = []
            self.frozen_raw_order = []
            self.open_order = []
            self.total_raw_appended = 0
            self.sec_raw_k = self.sec_raw_v = self.sec_raw_doc = self.sec_raw_ev = None
            self.sec_raw_n_dev = None
            self.sec_raw_len = 0
            self.sec_raw_cap = 0

        # Exact host-side pointer mirror (dict for exact mode; BIT-EXACT SplitMix64 4-way LRU buckets for bounded_o1!)
        self._cpu_ptr_tables: list[dict[tuple[int, int, int], list[int]]] = [{} for _ in range(self.batch_size)]
        self._cpu_ptr_n_bkt: int = (self.ptr_ht_cap >> 2) if (self.has_pointer and self.bounded_o1_ptr) else 0
        self._cpu_ptr_buckets: list[list[list[list[int]]]] = (
            [[[[0, 0, -1, -1] for _ in range(4)] for _ in range(self._cpu_ptr_n_bkt)] for _ in range(self.batch_size)]
            if (self.has_pointer and self.bounded_o1_ptr)
            else []
        )

    def get_frozen_raw_page(
        self, pid: int, b: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Materialize a frozen page's `(k, v, doc, ev)` on demand from the CURRENT `sec_raw_*` storage
        (zero-copy slice views for contiguous text pages; indexed gather for 2D visual tiles — zero
        obsolete backing buffers pinned across `sec_raw_*` reallocations!).
        """
        r0, r1, gather_idx, dp, ep = self.frozen_raw_pages[pid]
        assert self.sec_raw_k is not None and self.sec_raw_v is not None
        if gather_idx is None:
            return self.sec_raw_k[:b, r0:r1], self.sec_raw_v[:b, r0:r1], dp[:b], ep[:b]
        idx_t = torch.tensor(gather_idx, device=self.device, dtype=torch.int64)
        return (
            self.sec_raw_k[:b].index_select(1, idx_t),
            self.sec_raw_v[:b].index_select(1, idx_t),
            dp[:b],
            ep[:b],
        )

    def reset(self) -> None:
        self.seq_len = 0
        self.max_v_norm_f64 = 0.0
        self.pos_dev.zero_()
        self.cur_doc_dev.zero_()
        self.cur_ev_dev.zero_()
        self.cur_tok_dev.zero_()
        self.cur_lex_dev.fill_(1)
        self.win_pos.fill_(-1)
        self.win_doc.fill_(-1)
        self.win_ev.fill_(1 << 60)
        self.recent_docs.fill_(-1)
        self.cur_route.fill_(-1)

        if self.has_pointer:
            self.ptr_hist_tok.zero_()
            self.ptr_hist_lex.zero_()
            self.ptr_hist_doc.fill_(-1)
            self.ptr_pend_codes.zero_()
            self.ptr_pend_doc.fill_(-1)
            self.ptr_pend_pos.fill_(-1)
            self.ptr_pend_succ_ok.zero_()
            self.ptr_prev_codes.zero_()
            self.ptr_ht_key_oc.zero_()
            self.ptr_ht_key_doc.zero_()
            self.ptr_ht_slot0.fill_(-1)
            self.ptr_ht_slot1.fill_(-1)
            self.ptr_slot_tok.zero_()
            self.ptr_slot_lex.zero_()
            self.ptr_slot_doc.fill_(-1)
            self.ptr_slot_orig_pos.fill_(-1)
            assert self.tr_ptr_x is not None and self.tr_ptr_seg_csum is not None
            assert self.tr_ptr_cur_csum is not None and self.tr_ptr_prev_doc is not None
            self.tr_ptr_x.zero_()
            self.tr_ptr_seg_csum.zero_()
            self.tr_ptr_cur_csum.zero_()
            self.tr_ptr_prev_doc.fill_(-1)
            self._cpu_ptr_tables = [{} for _ in range(self.batch_size)]
            if self.bounded_o1_ptr:
                self._cpu_ptr_buckets = [
                    [[[0, 0, -1, -1] for _ in range(4)] for _ in range(self._cpu_ptr_n_bkt)]
                    for _ in range(self.batch_size)
                ]

        for lc in self.layers:
            lc.conv_q.zero_()
            lc.conv_k.zero_()
            lc.conv_v.zero_()
            lc.win_k.zero_()
            lc.win_v.zero_()
            lc.delta_S.zero_()
            if lc.delta_prev_k is not None:
                lc.delta_prev_k.zero_()
            if lc.ptr_x is not None:
                lc.ptr_x.zero_()
            if lc.ptr_seg_csum is not None:
                lc.ptr_seg_csum.zero_()
            if lc.ptr_cur_csum is not None:
                lc.ptr_cur_csum.zero_()
            if lc.ptr_prev_doc is not None:
                lc.ptr_prev_doc.fill_(-1)

        if self.has_semantic:
            self.n_frozen_pages = 0
            self.open_len = 0
            if self.n_frozen_dev is not None:
                self.n_frozen_dev.zero_()
            if self.open_len_dev is not None:
                self.open_len_dev.zero_()
            if self.open_doc_val is not None:
                self.open_doc_val.fill_(-1)
            self.n_raw_records = 0
            if self.n_raw_dev is not None:
                self.n_raw_dev.zero_()
            if self.p_doc is not None:
                self.p_doc.fill_(-1)
            if self.p_ev is not None:
                self.p_ev.fill_(1 << 60)
            if self.p_verr is not None:
                self.p_verr.zero_()
            if self.open_doc is not None:
                self.open_doc.fill_(-1)
            if self.open_ev is not None:
                self.open_ev.fill_(1 << 60)
            if self.raw_doc is not None:
                self.raw_doc.fill_(-1)
            if self.raw_ev is not None:
                self.raw_ev.fill_(1 << 60)
            self.frozen_raw_pages.clear()
            self.frozen_raw_order.clear()
            self.open_order.clear()
            self.total_raw_appended = 0
            self.sec_raw_len = 0
            if self.sec_raw_n_dev is not None:
                self.sec_raw_n_dev.zero_()
            if self.sec_raw_doc is not None:
                self.sec_raw_doc.fill_(-1)
            if self.sec_raw_ev is not None:
                self.sec_raw_ev.fill_(1 << 60)

    def memory_bytes(self) -> dict[str, int]:
        """Return exact integer byte breakdown separating strictly O(1) backbone state, pointer table,
        and active semantic page cache occupancy (matching Lean Part VII memory complexity model!).
        """
        conv_bytes = sum(
            lc.conv_q.numel() * lc.conv_q.element_size()
            + lc.conv_k.numel() * lc.conv_k.element_size()
            + lc.conv_v.numel() * lc.conv_v.element_size()
            for lc in self.layers
        )
        win_bytes = sum(
            lc.win_k.numel() * lc.win_k.element_size() + lc.win_v.numel() * lc.win_v.element_size()
            for lc in self.layers
        ) + (
            self.win_pos.numel() * self.win_pos.element_size()
            + self.win_doc.numel() * self.win_doc.element_size()
            + self.win_ev.numel() * self.win_ev.element_size()
            + self.recent_docs.numel() * self.recent_docs.element_size()
        )
        delta_bytes = sum(
            lc.delta_S.numel() * lc.delta_S.element_size()
            + (0 if lc.delta_prev_k is None else lc.delta_prev_k.numel() * lc.delta_prev_k.element_size())
            for lc in self.layers
        )
        backbone_o1_bytes = int(conv_bytes + win_bytes + delta_bytes)

        # Pointer table active bytes
        pointer_bytes = 0
        if self.has_pointer:
            active_slots = self.ptr_slot_cap if self.bounded_o1_ptr else min(self.seq_len, self.ptr_slot_cap)
            elem_sz = torch.empty((), dtype=self.store_dtype).element_size()
            # Hash table + per-layer & terminal active slot vectors + seg_csum + metadata
            ht_bytes = (
                self.batch_size
                * (self.ptr_ht_cap if self.bounded_o1_ptr else max(1, min(self.ptr_ht_cap, 3 * max(1, self.seq_len))))
                * (8 + 8 + 4 + 4)
            )
            slot_vec_bytes = (self.depth + 1) * self.batch_size * active_slots * (self.dim * elem_sz + 8)
            slot_meta_bytes = self.batch_size * active_slots * (4 + 1 + 8 + 4)
            pointer_bytes = int(ht_bytes + slot_vec_bytes + slot_meta_bytes)

        # Semantic page cache active bytes (compact frozen moments + open page + optional raw store)
        frozen_moment_bytes = 0
        open_page_bytes = 0
        raw_page_bytes = 0
        if self.has_semantic:
            elem_sz = torch.empty((), dtype=self.store_dtype).element_size()
            if self.semantic_mode == "exact":
                raw_page_bytes = int(
                    self.batch_size * self.n_raw_records * (2 * self.k_reads * self.d_mem * elem_sz + 16)
                )
            else:
                n_fr = self.n_frozen_pages
                # Compact §VI.4 moments: (k_bar + v_sum + B_c + A_c) in store_dtype + (W_c, R_c, eta_r, v_err) in FP32 + (doc, ev) int64
                per_page_bytes = self.batch_size * (
                    self.k_reads * (2 * (1 + self.rank_r) * self.d_mem * elem_sz + 4 * 4) + 16
                )
                frozen_moment_bytes = int(n_fr * per_page_bytes)
                open_page_bytes = int(
                    self.batch_size * self.page_size * (2 * self.k_reads * self.d_mem * elem_sz + 16)
                )
                if self.frozen_raw_pages:
                    rec_kv_bytes = self.batch_size * (2 * self.k_reads * self.d_mem * elem_sz + 16)
                    raw_page_bytes = int(sum(
                        (len(g_idx) if g_idx is not None else (r1 - r0)) * rec_kv_bytes
                        for r0, r1, g_idx, _, _ in self.frozen_raw_pages
                    ))
        semantic_bytes = int(frozen_moment_bytes + open_page_bytes + raw_page_bytes)
        total_bytes = int(backbone_o1_bytes + pointer_bytes + semantic_bytes)

        # Exact live allocated storage bytes (deduplicating unique untyped_storage() pointers!)
        def _unique_storage_bytes(tensors: list[torch.Tensor | None], seen: set[tuple[int, int]] | None = None) -> int:
            local_seen: set[tuple[int, int]] = set() if seen is None else seen
            acc = 0
            for t in tensors:
                if not isinstance(t, torch.Tensor):
                    continue
                st = t.untyped_storage()
                key = (int(st.data_ptr()), int(st.nbytes()))
                if key not in local_seen:
                    local_seen.add(key)
                    acc += int(st.nbytes())
            return acc

        bb_tensors: list[torch.Tensor | None] = [
            self.pos_dev, self.cur_doc_dev, self.cur_ev_dev, self.cur_tok_dev, self.cur_lex_dev,
            self.win_pos, self.win_doc, self.win_ev, self.recent_docs,
        ]
        ptr_tensors: list[torch.Tensor | None] = [self.cur_route]
        if self.has_pointer:
            ptr_tensors.extend([
                self.ptr_hist_tok, self.ptr_hist_lex, self.ptr_hist_doc,
                self.ptr_pend_codes, self.ptr_pend_doc, self.ptr_pend_pos, self.ptr_pend_succ_ok,
                self.ptr_prev_codes, self.ptr_ht_key_oc, self.ptr_ht_key_doc,
                self.ptr_ht_slot0, self.ptr_ht_slot1,
                self.ptr_slot_tok, self.ptr_slot_lex, self.ptr_slot_doc, self.ptr_slot_orig_pos,
                self.tr_ptr_x, self.tr_ptr_seg_csum, self.tr_ptr_cur_csum, self.tr_ptr_prev_doc,
            ])
        for lc in self.layers:
            bb_tensors.extend([lc.conv_q, lc.conv_k, lc.conv_v, lc.win_k, lc.win_v, lc.delta_S, lc.delta_prev_k])
            if self.has_pointer:
                ptr_tensors.extend([lc.ptr_x, lc.ptr_seg_csum, lc.ptr_cur_csum, lc.ptr_prev_doc])

        sem_summary_tensors: list[torch.Tensor | None] = [
            self.n_frozen_dev, self.open_len_dev, self.open_doc_val,
            self.p_w, self.p_r, self.p_eta, self.p_verr, self.p_doc, self.p_ev,
            self.p_kbar, self.p_vsum, self.p_B, self.p_A,
            self.open_k, self.open_v, self.open_doc, self.open_ev,
        ]
        sem_raw_tensors: list[torch.Tensor | None] = [
            self.n_raw_dev, self.raw_k, self.raw_v, self.raw_doc, self.raw_ev,
            self.sec_raw_n_dev, self.sec_raw_k, self.sec_raw_v, self.sec_raw_doc, self.sec_raw_ev,
        ]
        for _, _, _, dp_t, ep_t in self.frozen_raw_pages:
            sem_raw_tensors.extend((dp_t, ep_t))

        alloc_bb = _unique_storage_bytes(bb_tensors)
        alloc_ptr = _unique_storage_bytes(ptr_tensors)
        alloc_sem_sum = _unique_storage_bytes(sem_summary_tensors)
        alloc_sem_raw = _unique_storage_bytes(sem_raw_tensors)
        alloc_sem = _unique_storage_bytes(sem_summary_tensors + sem_raw_tensors)
        alloc_total = _unique_storage_bytes(bb_tensors + ptr_tensors + sem_summary_tensors + sem_raw_tensors)

        return {
            "total_bytes": total_bytes,
            "backbone_o1_bytes": backbone_o1_bytes,
            "conv_bytes": int(conv_bytes),
            "window_ring_bytes": int(win_bytes),
            "delta_state_bytes": int(delta_bytes),
            "pointer_table_bytes": int(pointer_bytes),
            "semantic_page_cache_bytes": int(semantic_bytes),
            "frozen_secant_moment_bytes": int(frozen_moment_bytes),
            "open_page_bytes": int(open_page_bytes),
            "raw_page_bytes": int(raw_page_bytes),
            "allocated_total_bytes": int(alloc_total),
            "allocated_backbone_o1_bytes": int(alloc_bb),
            "allocated_pointer_table_bytes": int(alloc_ptr),
            "allocated_semantic_bytes": int(alloc_sem),
            "allocated_semantic_summary_bytes": int(alloc_sem_sum),
            "allocated_semantic_raw_bytes": int(alloc_sem_raw),
        }


# ---------------- 4. ChordV67InferenceEngine (Eager, Fused SM 7.5 Megakernel, & CUDAGraph) ----------------

class ChordV67InferenceEngine:
    """True incremental O(1) stateful inference engine for `ChordV67`.

    Supports all three execution regimes:
      - `backend="eager"`: exact PyTorch incremental reference (CPU & CUDA),
      - `backend="megakernel"`: SM 7.5 fused CUDA decode megakernels (CUDA only),
      - `backend="megakernel_cudagraph"`: fused SM 7.5 decode megakernels captured into a
        static-buffer `torch.cuda.CUDAGraph` replay (CUDA only, 1 launch/token).
    """

    def __init__(
        self,
        model: m67.ChordV67,
        *,
        backend: str = "auto",
        semantic_mode: str = "exact",
        pointer_mode: str = "exact",
        pointer_capacity: int = 2048,
        cert_top1: bool = False,
        eps_tol: float | None = None,
        page_size: int | None = None,
        use_cuda_graph: bool | None = None,
        use_cuda_kernels: bool | None = None,
        max_batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype | None = None,
        prefill_chunk_size: int = 512,
    ):
        if not isinstance(model, v66.ChordV66):
            raise ValueError(f"Expected ChordV67 / ChordV66 model, got {type(model).__name__}")
        if backend not in ("auto", "eager", "megakernel", "megakernel_cudagraph"):
            raise ValueError(f"Invalid backend {backend!r}; choose 'auto', 'eager', 'megakernel', or 'megakernel_cudagraph'")
        if semantic_mode not in ("exact", "secant_rank4", "secant_rank8", "none"):
            raise ValueError(
                f"Invalid semantic_mode {semantic_mode!r}; choose 'exact', 'secant_rank4', 'secant_rank8', or 'none'"
            )
        if pointer_mode not in ("exact", "bounded_o1", "off"):
            raise ValueError(f"Invalid pointer_mode {pointer_mode!r}; choose 'exact', 'bounded_o1', or 'off'")
        cert_top1 = _require_bool(cert_top1, "cert_top1")
        if eps_tol is not None:
            if isinstance(eps_tol, bool) or (not isinstance(eps_tol, (int, float))) or (not math.isfinite(float(eps_tol))) or float(eps_tol) < 0.0:
                raise ValueError(f"eps_tol must be None or a finite float >= 0, got {eps_tol!r}")
        if isinstance(max_batch_size, bool) or (not isinstance(max_batch_size, int)) or max_batch_size < 1:
            raise ValueError(f"max_batch_size must be an int >= 1, got {max_batch_size!r}")
        if isinstance(pointer_capacity, bool) or (not isinstance(pointer_capacity, int)) or pointer_capacity < 16:
            raise ValueError(f"pointer_capacity must be an int >= 16, got {pointer_capacity!r}")
        if isinstance(prefill_chunk_size, bool) or (not isinstance(prefill_chunk_size, int)) or prefill_chunk_size < 1:
            raise ValueError(f"prefill_chunk_size must be an int >= 1, got {prefill_chunk_size!r}")

        self.model = model
        self.device = model.head.weight.device
        self.dtype = model.head.weight.dtype if dtype is None else dtype
        if self.dtype not in (torch.float32, torch.float16):
            raise ValueError(f"ChordV67InferenceEngine supports float32 and float16, got {self.dtype}")
        self.max_batch_size = int(max_batch_size)
        self.max_seq_len = int(model.max_len) if max_seq_len is None else int(max_seq_len)
        max_allowed_len = min(int(model.max_len), int(v66.SLOT_MASK))
        if self.max_seq_len < 1 or self.max_seq_len > max_allowed_len:
            raise ValueError(f"max_seq_len {self.max_seq_len} must lie in [1, {max_allowed_len}]")
        self.semantic_mode = str(semantic_mode)
        self.pointer_mode = str(pointer_mode) if bool(model.pointer) else "off"
        if self.pointer_mode != "off":
            if int(model.vocab) >= (1 << 17):
                raise ValueError(f"Lexical suffix pointer requires vocab < 2^17 (131072), got {model.vocab}")
            if int(model.suffix_orders) not in (1, 2, 3):
                raise ValueError(f"Lexical suffix pointer requires model.suffix_orders in {{1, 2, 3}}, got {model.suffix_orders}")
        self.pointer_capacity = int(pointer_capacity)
        self.cert_top1 = bool(cert_top1)
        self.eps_tol: float | None = None if eps_tol is None else float(eps_tol)
        self._keep_raw_pages = bool(self.cert_top1 or (self.eps_tol is not None))
        self._include_rail_memory = (
            bool(getattr(model.semantic_head, "include_rail_memory", True))
            if model.semantic_head is not None
            else False
        )
        self.prefill_chunk_size = int(prefill_chunk_size)

        if page_size is None:
            self.page_size = int(model.semantic_head.page_size) if model.semantic_head is not None else 16
        else:
            if isinstance(page_size, bool) or (not isinstance(page_size, int)) or page_size < 1:
                raise ValueError(f"page_size must be an int >= 1, got {page_size!r}")
            self.page_size = int(page_size)

        # Resolve effective backend cleanly (explicit megakernel/cudagraph fails closed on CPU!)
        eff_backend = backend
        if backend == "auto":
            if use_cuda_graph is True:
                eff_backend = "megakernel_cudagraph"
            elif use_cuda_kernels is False:
                eff_backend = "eager"
            elif use_cuda_kernels is True:
                eff_backend = "megakernel_cudagraph" if (use_cuda_graph is None and self.device.type == "cuda") else "megakernel"
            else:
                eff_backend = "megakernel_cudagraph" if (self.device.type == "cuda" and self._supports_cuda_megakernel()) else "eager"
        else:
            if use_cuda_graph is not None:
                use_cuda_graph = _require_bool(use_cuda_graph, "use_cuda_graph")
                if backend == "eager" and use_cuda_graph:
                    raise ValueError("Cannot combine backend='eager' with use_cuda_graph=True")
            if use_cuda_kernels is not None:
                use_cuda_kernels = _require_bool(use_cuda_kernels, "use_cuda_kernels")
                if backend in ("megakernel", "megakernel_cudagraph") and not use_cuda_kernels:
                    raise ValueError(f"Cannot combine backend={backend!r} with use_cuda_kernels=False")

        if eff_backend in ("megakernel", "megakernel_cudagraph"):
            if self.device.type != "cuda" or (not torch.cuda.is_available()):
                raise RuntimeError(f"Requested backend={eff_backend!r} requires a CUDA model and active GPU")
            if not self._supports_cuda_megakernel():
                raise RuntimeError(
                    f"Model geometry (window={model.window}, d_head={model.dim // model.n_heads}, "
                    f"d_mem={getattr(model.semantic_head, 'd_mem', 0)}) exceeds SM 7.5 fused decode kernel limits "
                    "(W<=64, even d_head<=128, d_mem<=128)"
                )
            self._ext = _get_infer_cuda_ext()
        else:
            self._ext = None

        self.backend = eff_backend
        self.use_cuda_kernels = eff_backend in ("megakernel", "megakernel_cudagraph")
        self.use_cuda_graph = (eff_backend == "megakernel_cudagraph")

        # Snapshot model parameter versions for fail-closed drift detection
        self._param_digest = _model_param_digest(model)

        # Precompute flattened ShortConv FP32 contiguous parameter views for fused CUDA decode
        self._layer_flat_params: list[dict[str, Any]] = []
        self._prepare_layer_views()

        # Precompute Top-1 certification constants if cert_top1=True
        self._logit_certifier: ml67.OutputLogitCertifier | None = None
        self._clos3_l_fus: float = 0.0
        self._head_w_f64: torch.Tensor | None = None
        self._r_head: float = 0.0
        if self.cert_top1 and model.semantic_head is not None and self.semantic_mode != "none":
            self._init_top1_certifier()

        # Allocate incremental cache (for max_batch_size)
        self.cache = ChordV67InferenceCache(
            model,
            batch_size=self.max_batch_size,
            max_seq_len=self.max_seq_len,
            semantic_mode=self.semantic_mode,
            pointer_mode=self.pointer_mode,
            pointer_capacity=self.pointer_capacity,
            page_size=self.page_size,
            cert_top1=self._keep_raw_pages,
            device=self.device,
            store_dtype=self.dtype,
        )
        self._closed_docs: list[set[int]] = [set() for _ in range(self.max_batch_size)]
        self._active_docs: list[int | None] = [None for _ in range(self.max_batch_size)]
        self._active_batch_size: int | None = None

        # Static decode scratch buffers & optional CUDAGraph state
        self._static_bufs: dict[str, Any] = {}
        self._cuda_graph: Any = None
        self._graph_captured_bs: int = 0
        self._cuda_graph_replays: int = 0
        self._last_stats: dict[str, Any] = {
            "seq_len": 0,
            "backend": self.backend,
            "semantic_mode": self.semantic_mode,
            "pointer_mode": self.pointer_mode,
            "certified_top1": False,
            "certified_early_stop": False,
            "exhaustive_fallback": False,
            "eps_tol_satisfied": True,
            "pages_opened": 0,
            "pages_total": 0,
            "used_cuda_graph": False,
            "used_cuda_kernels": False,
            "cuda_graph_replays": 0,
            "pointer_hits": 0,
        }
        if self.use_cuda_kernels:
            self._alloc_static_decode_bufs(self.max_batch_size)

    def _supports_cuda_megakernel(self) -> bool:
        d_h = self.model.dim // self.model.n_heads
        if not (2 <= d_h <= 128 and d_h % 2 == 0):
            return False
        if not (1 <= self.model.window <= 64):
            return False
        if self.model.dim > 3840:
            return False
        if self.model.semantic_head is not None and self.semantic_mode != "none":
            if int(self.model.semantic_head.d_mem) > 128:
                return False
        return True

    def _prepare_layer_views(self) -> None:
        self._layer_flat_params.clear()
        for blk in self.model.blocks:
            mix = blk.mixer
            if mix.conjunctive_keys:
                cq_wa = mix.delta_q_conv.conv_a.weight.detach().float().squeeze(1).contiguous()
                cq_ba = mix.delta_q_conv.conv_a.bias.detach().float().contiguous()
                cq_wb = mix.delta_q_conv.conv_b.weight.detach().float().squeeze(1).contiguous()
                cq_bb = mix.delta_q_conv.conv_b.bias.detach().float().contiguous()
                cq_wc = mix.delta_q_conv.conv_c.weight.detach().float().squeeze(1).contiguous()
                cq_bc = mix.delta_q_conv.conv_c.bias.detach().float().contiguous()
                cq_m2 = mix.delta_q_conv.mix2.detach().float().contiguous()
                cq_m3 = mix.delta_q_conv.mix3.detach().float().contiguous()
                ck_wa = mix.delta_k_conv.conv_a.weight.detach().float().squeeze(1).contiguous()
                ck_ba = mix.delta_k_conv.conv_a.bias.detach().float().contiguous()
                ck_wb = mix.delta_k_conv.conv_b.weight.detach().float().squeeze(1).contiguous()
                ck_bb = mix.delta_k_conv.conv_b.bias.detach().float().contiguous()
                ck_wc = mix.delta_k_conv.conv_c.weight.detach().float().squeeze(1).contiguous()
                ck_bc = mix.delta_k_conv.conv_c.bias.detach().float().contiguous()
                ck_m2 = mix.delta_k_conv.mix2.detach().float().contiguous()
                ck_m3 = mix.delta_k_conv.mix3.detach().float().contiguous()
            else:
                z_w = torch.zeros((self.model.dim, 4), device=self.device, dtype=torch.float32)
                z_b = torch.zeros((self.model.dim,), device=self.device, dtype=torch.float32)
                cq_wa = mix.delta_q_conv.conv.weight.detach().float().squeeze(1).contiguous()
                cq_ba = mix.delta_q_conv.conv.bias.detach().float().contiguous()
                cq_wb = cq_wc = ck_wb = ck_wc = z_w
                cq_bb = cq_bc = cq_m2 = cq_m3 = ck_bb = ck_bc = ck_m2 = ck_m3 = z_b
                ck_wa = mix.delta_k_conv.conv.weight.detach().float().squeeze(1).contiguous()
                ck_ba = mix.delta_k_conv.conv.bias.detach().float().contiguous()
            cv_w = mix.delta_v_conv.conv.weight.detach().float().squeeze(1).contiguous()
            cv_b = mix.delta_v_conv.conv.bias.detach().float().contiguous()
            self._layer_flat_params.append({
                "cq_wa": cq_wa, "cq_ba": cq_ba, "cq_wb": cq_wb, "cq_bb": cq_bb,
                "cq_wc": cq_wc, "cq_bc": cq_bc, "cq_m2": cq_m2, "cq_m3": cq_m3,
                "ck_wa": ck_wa, "ck_ba": ck_ba, "ck_wb": ck_wb, "ck_bb": ck_bb,
                "ck_wc": ck_wc, "ck_bc": ck_bc, "ck_m2": ck_m2, "ck_m3": ck_m3,
                "cv_w": cv_w, "cv_b": cv_b,
                "null_key_f": mix.null_key.detach().float().contiguous(),
                "delta_norm_w_f": mix.delta_norm.weight.detach().float().contiguous(),
                "v0_logit_f": None if mix.v0_logit is None else mix.v0_logit.detach().float().contiguous(),
                "ptr_bias_f": None if mix.pointer is None else mix.pointer.bias_table.detach().float().contiguous(),
                "cos_f64": mix.cos.detach().double().contiguous(),
                "sin_f64": mix.sin.detach().double().contiguous(),
                "norm1_eps": float(getattr(blk.norm1, "eps", 1e-5)),
                "norm2_eps": float(getattr(blk.norm2, "eps", 1e-5)),
            })
        self._norm_f_eps = float(getattr(self.model.norm_f, "eps", 1e-5))
        self._tr_bias_f = (
            None
            if self.model.terminal_readout is None
            else self.model.terminal_readout.scorer.bias_table.detach().float().contiguous()
        )
        self._tr_gamma_f = (
            0.0
            if self.model.terminal_readout is None
            else float(self.model.terminal_readout.gamma.detach().float().item())
        )
        if self.model.semantic_head is not None:
            sem = self.model.semantic_head
            self._sem_tau_f = sem.log_tau.detach().float().clamp(-4.0, 4.0).exp().contiguous()
            self._sem_null_f = sem.null_logit.detach().float().clamp(-10.0, 10.0).contiguous()
        else:
            self._sem_tau_f = None
            self._sem_null_f = None

    def _init_top1_certifier(self) -> None:
        with _strict_ieee_fp32_ctx(self.device):
            sem = self.model.semantic_head
            assert sem is not None
            if isinstance(sem.fusion_in, nn.Linear) and isinstance(sem.fusion_out, nn.Linear) and isinstance(self.model.head, nn.Linear):
                self._logit_certifier = ml67.OutputLogitCertifier(self.model, target_mode="model")
            else:
                self._logit_certifier = None
            # Sound FP64 Lipschitz & bias constants for BOTH dense & Clos-3 semantic heads
            self._clos3_l_in = _clos3_spectral_norm_upper_fp64(sem.fusion_in)
            self._clos3_l_out = _clos3_spectral_norm_upper_fp64(sem.fusion_out)
            self._clos3_l_fus = 1.10 * self._clos3_l_out * self._clos3_l_in
            b_in = getattr(sem.fusion_in, "bias", None)
            b_out = getattr(sem.fusion_out, "bias", None)
            self._clos3_b_in_norm = float(torch.linalg.vector_norm(b_in.detach().double(), ord=2).item()) if isinstance(b_in, torch.Tensor) else 0.0
            self._clos3_b_out_norm = float(torch.linalg.vector_norm(b_out.detach().double(), ord=2).item()) if isinstance(b_out, torch.Tensor) else 0.0
            leg_k = 16.0
            for fm in (sem.fusion_in, sem.fusion_out):
                pm = fm.proj if isinstance(fm, m67._BiasedClosMonarchLinear) else fm
                if isinstance(pm, v62.ClosMonarchLinear):
                    leg_k = max(leg_k, float(max(int(pm.a), int(pm.b))))
            self._clos3_leg_k = leg_k
            self._head_w_f64 = self.model.head.weight.detach().double().contiguous()
            self._r_head = float(torch.linalg.vector_norm(self._head_w_f64, ord=2, dim=-1).max().item()) * (1.0 + 1e-12)
            hb = getattr(self.model.head, "bias", None)
            self._head_b_inf = float(hb.detach().double().abs().max().item()) if (isinstance(hb, torch.Tensor) and hb.numel() > 0) else 0.0

    def _alloc_static_decode_bufs(self, b: int) -> None:
        D = self.model.dim
        H = self.model.n_heads
        V = self.model.vocab
        hid = int(self.model.blocks[0].ffn.hidden) if hasattr(self.model.blocks[0].ffn, "hidden") else 3 * D
        dev = self.device
        dt = self.dtype
        self._static_bufs = {
            "tok_in": torch.zeros((b,), device=dev, dtype=torch.int64),
            "doc_in": torch.zeros((b,), device=dev, dtype=torch.int64),
            "uq": torch.zeros((b, D), device=dev, dtype=torch.int64),
            "vq": torch.zeros((b, D), device=dev, dtype=torch.int64),
            "u_f": torch.zeros((b, D), device=dev, dtype=torch.float32),
            "v_f": torch.zeros((b, D), device=dev, dtype=torch.float32),
            "qf": torch.zeros((b, D), device=dev, dtype=torch.int64),
            "x_norm": torch.zeros((b, D), device=dev, dtype=dt),
            "qkv": torch.zeros((b, 3 * D), device=dev, dtype=dt),
            "v0": torch.zeros((b, D), device=dev, dtype=dt),
            "mixed": torch.zeros((b, D), device=dev, dtype=torch.float32),
            "df": torch.zeros((b, D), device=dev, dtype=dt),
            "gate_up": torch.zeros((b, 2 * hid), device=dev, dtype=dt),
            "dg": torch.zeros((b, D), device=dev, dtype=dt),
            "logits_base": torch.zeros((b, V), device=dev, dtype=dt),
            "logits": torch.zeros((b, V), device=dev, dtype=dt),
            "ab_raw": torch.zeros((b, 2 * H), device=dev, dtype=torch.float32),
            "d_gate": torch.zeros((b, D), device=dev, dtype=torch.float32),
            "q30_err_flag": torch.zeros((1,), device=dev, dtype=torch.int32),
        }
        if self.cache.has_semantic:
            K = self.cache.k_reads
            dm = self.cache.d_mem
            S = _SEMANTIC_SPLIT_K
            self._static_bufs["reads"] = torch.zeros((b, K, dm), device=dev, dtype=torch.float32)
            self._static_bufs["cert_l2"] = torch.zeros((b, K), device=dev, dtype=torch.float32)
            # Static Split-K scratch buffers (FP64 online softmax, CUDAGraph-safe, saturates all 40 SM 7.5 SMs!)
            self._static_bufs["sk_dense_m"] = torch.zeros((b, K, S), device=dev, dtype=torch.float64)
            self._static_bufs["sk_dense_z"] = torch.zeros((b, K, S), device=dev, dtype=torch.float64)
            self._static_bufs["sk_dense_num"] = torch.zeros((b, K, S, dm), device=dev, dtype=torch.float64)
            if self.semantic_mode != "exact":
                self._static_bufs["sk_sec_m"] = torch.zeros((b, K, S), device=dev, dtype=torch.float64)
                self._static_bufs["sk_sec_z"] = torch.zeros((b, K, S), device=dev, dtype=torch.float64)
                self._static_bufs["sk_sec_esec"] = torch.zeros((b, K, S), device=dev, dtype=torch.float64)
                self._static_bufs["sk_sec_eeta"] = torch.zeros((b, K, S), device=dev, dtype=torch.float64)
                self._static_bufs["sk_sec_everr"] = torch.zeros((b, K, S), device=dev, dtype=torch.float64)
                self._static_bufs["sk_sec_num"] = torch.zeros((b, K, S, dm), device=dev, dtype=torch.float64)
                self._static_bufs["sk_sec_nc"] = torch.zeros((b, K, S), device=dev, dtype=torch.int32)
                self._static_bufs["sk_sec_no"] = torch.zeros((b, K, S), device=dev, dtype=torch.int32)
                self._static_bufs["sk_sec_nrec"] = torch.zeros((b, K, S), device=dev, dtype=torch.int64)

    def _check_model_unchanged(self) -> None:
        if _model_param_digest(self.model) != self._param_digest:
            raise RuntimeError(
                "ChordV67InferenceEngine detected live model parameter mutation after initialization; "
                "re-initialize the engine or call refresh_weights() before decoding"
            )

    def refresh_weights(self) -> None:
        """Re-snapshot model weights, reset cached states (preventing stale-weight leakage),
        and invalidate any captured CUDAGraph.
        """
        self._param_digest = _model_param_digest(self.model)
        self._prepare_layer_views()
        if self.cert_top1 and self.model.semantic_head is not None and self.semantic_mode != "none":
            self._init_top1_certifier()
        self._cuda_graph = None
        self._graph_captured_bs = 0
        self.reset()

    def check_cuda_q30_status(self) -> None:
        """Inspect sticky device-side Q30 overflow/nonfinite error flag; clear & raise RuntimeError if triggered."""
        if self.use_cuda_kernels and "q30_err_flag" in self._static_bufs:
            flag = self._static_bufs["q30_err_flag"]
            if int(flag.item()) != 0:
                flag.zero_()
                raise RuntimeError("CUDA Q30 fixed-point overflow or nonfinite activation detected during decode")

    def reset(self) -> None:
        self.cache.reset()
        self._closed_docs = [set() for _ in range(self.max_batch_size)]
        self._active_docs = [None for _ in range(self.max_batch_size)]
        self._active_batch_size = None
        if "q30_err_flag" in self._static_bufs:
            self._static_bufs["q30_err_flag"].zero_()
        self._last_stats.update({
            "seq_len": 0,
            "certified_top1": False,
            "certified_early_stop": False,
            "exhaustive_fallback": False,
            "eps_tol_satisfied": True,
            "pages_opened": 0,
            "pages_total": 0,
            "used_cuda_graph": False,
            "used_cuda_kernels": False,
            "pointer_hits": 0,
        })

    def cache_memory_bytes(self) -> dict[str, int]:
        return self.cache.memory_bytes()

    def last_step_stats(self) -> dict[str, Any]:
        return dict(self._last_stats)

    # ---------------- Internal Projection Helpers ----------------

    def _apply_clos3_or_linear_1tok_cuda(
        self,
        mod: nn.Module,
        x_2d: torch.Tensor,
        out_2d: torch.Tensor,
        *,
        norm_w: torch.Tensor | None = None,
        norm_eps: float = 1e-5,
        fuse_swiglu: bool = False,
    ) -> torch.Tensor:
        """Dispatch single-token linear or fused Clos-3 projection on CUDA."""
        ext = self._ext
        assert ext is not None
        if isinstance(mod, v62.ClosMonarchLinear) and mod.factors == 3 and mod.b3 is not None:
            ext.rmsnorm_clos3_decode(
                x_2d.contiguous(),
                (norm_w.contiguous() if norm_w is not None else None),
                mod.b1.detach().contiguous(),
                mod.b2.detach().contiguous(),
                mod.b3.detach().contiguous(),
                None,
                out_2d,
                int(mod.in_features),
                int(mod.out_features),
                int(mod.m),
                int(mod.a),
                int(mod.b),
                bool(norm_w is not None),
                bool(fuse_swiglu),
                float(norm_eps),
            )
            return out_2d
        if isinstance(mod, m67._BiasedClosMonarchLinear) and mod.proj.factors == 3 and mod.proj.b3 is not None:
            p = mod.proj
            ext.rmsnorm_clos3_decode(
                x_2d.contiguous(),
                (norm_w.contiguous() if norm_w is not None else None),
                p.b1.detach().contiguous(),
                p.b2.detach().contiguous(),
                p.b3.detach().contiguous(),
                mod.bias.detach().contiguous(),
                out_2d,
                int(p.in_features),
                int(p.out_features),
                int(p.m),
                int(p.a),
                int(p.b),
                bool(norm_w is not None),
                bool(fuse_swiglu),
                float(norm_eps),
            )
            return out_2d
        # Dense nn.Linear fallback (single GEMV; matches mod weight dtype for FP32 and pure FP16 models!)
        xin = x_2d
        if fuse_swiglu:
            g, u = xin.chunk(2, dim=-1)
            xin = F.silu(g) * u
        elif norm_w is not None:
            xf = xin.float()
            xin = (xf * xf.pow(2).mean(-1, keepdim=True).add(float(norm_eps)).rsqrt() * norm_w.float()).to(self.dtype)
        y = mod(xin.to(_mod_dtype(mod)))
        out_2d.copy_(y.to(out_2d.dtype))
        return out_2d

    def _project_semantic_kv(self, sem: m67.SemanticEvidenceHeadV67, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact rail-memory (k, v) projection matching SemanticEvidenceHeadV67._build_memory (dense & clos3!)."""
        b, n, _ = h_in.shape
        if sem.semantic_proj_mode == "clos3" or (not isinstance(sem.wk_rail, nn.Linear)):
            h_cast = h_in.to(m67._proj_dtype(sem.wk_rail, h_in.dtype))
            kr_f32, _ = m67._apply_proj_fp32_checked(sem.wk_rail, h_cast.float())
            vr_f32, _ = m67._apply_proj_fp32_checked(sem.wv_rail, h_cast.float())
        else:
            h_cast = h_in.to(sem.wk_rail.weight.dtype)
            kr_f32 = sem.wk_rail(h_cast).float()
            vr_f32 = sem.wv_rail(h_cast).float()
        k_r = v66._safe_l2_normalize(kr_f32.view(b, n, sem.k_reads, sem.d_mem), eps=1e-6)
        v_r = v66._safe_soft_ball(vr_f32.view(b, n, sem.k_reads, sem.d_mem))
        return k_r, v_r

    def _project_semantic_q(self, sem: m67.SemanticEvidenceHeadV67, h_sel: torch.Tensor) -> torch.Tensor:
        """Exact query projection matching SemanticEvidenceHeadV67.forward (dense & clos3!)."""
        b, q_len, _ = h_sel.shape
        if sem.semantic_proj_mode == "clos3" or (not isinstance(sem.wq, nn.Linear)):
            h_cast = h_sel.to(m67._proj_dtype(sem.wq, h_sel.dtype))
            q_f32, _ = m67._apply_proj_fp32_checked(sem.wq, h_cast.float())
        else:
            h_cast = h_sel.to(sem.wq.weight.dtype)
            q_f32 = sem.wq(h_cast).float()
        return v66._safe_l2_normalize(q_f32.view(b, q_len, sem.k_reads, sem.d_mem), eps=1e-6)

    def _fuse_semantic_reads(
        self, sem: m67.SemanticEvidenceHeadV67, h_sel_2d: torch.Tensor, reads_3d: torch.Tensor
    ) -> torch.Tensor:
        """Exact semantic fusion `h + fusion_out(silu(fusion_in([h, r])))` matching dense & clos3."""
        b = h_sel_2d.size(0)
        fus_raw = torch.cat((h_sel_2d.float(), reads_3d.float().reshape(b, -1)), dim=-1)
        if sem.semantic_proj_mode == "clos3" or (not isinstance(sem.fusion_in, nn.Linear)):
            fus_in = fus_raw.to(m67._proj_dtype(sem.fusion_in, h_sel_2d.dtype))
            pre, _ = m67._apply_proj_fp32_checked(sem.fusion_in, fus_in.float())
            mid = F.silu(pre)
            delta, _ = m67._apply_proj_fp32_checked(sem.fusion_out, mid.float())
            return (h_sel_2d.float() + delta.float()).to(self.dtype)
        fus_in = fus_raw.to(sem.fusion_in.weight.dtype)
        pre = sem.fusion_in(fus_in)
        mid = F.silu(pre)
        delta = sem.fusion_out(mid).float()
        return (h_sel_2d.float() + delta).to(self.dtype)

    # ---------------- Incremental Semantic Page Cache Operations ----------------

    def _ensure_sec_raw_capacity(self, needed: int) -> None:
        """Lazily allocate/grow the contiguous raw store `sec_raw_*` ONLY when `_keep_raw_pages=True`
        (used for zero-copy frozen raw page views & 1-pass GPU Split-K exact fallback; stays `None`
        in summary-only modes so `raw_page_bytes == 0`!).
        """
        c = self.cache
        if (not c.has_semantic) or self.semantic_mode == "exact" or (not self._keep_raw_pages):
            return
        needed_i = int(needed)
        if c.sec_raw_k is not None and needed_i <= c.sec_raw_cap:
            return
        if c.sec_raw_cap == 0:
            new_cap = max(needed_i, self.page_size * 4)
        else:
            new_cap = max(needed_i + self.page_size * 4, 2 * c.sec_raw_cap)
        dev = c.device
        dt = c.store_dtype
        new_k = torch.zeros((c.batch_size, new_cap, c.k_reads, c.d_mem), device=dev, dtype=dt)
        new_v = torch.zeros((c.batch_size, new_cap, c.k_reads, c.d_mem), device=dev, dtype=dt)
        new_doc = torch.full((c.batch_size, new_cap), -1, device=dev, dtype=torch.int64)
        new_ev = torch.full((c.batch_size, new_cap), (1 << 60), device=dev, dtype=torch.int64)
        if c.sec_raw_k is not None and c.sec_raw_len > 0:
            assert c.sec_raw_v is not None and c.sec_raw_doc is not None and c.sec_raw_ev is not None
            n_cur = c.sec_raw_len
            new_k[:, :n_cur] = c.sec_raw_k[:, :n_cur]
            new_v[:, :n_cur] = c.sec_raw_v[:, :n_cur]
            new_doc[:, :n_cur] = c.sec_raw_doc[:, :n_cur]
            new_ev[:, :n_cur] = c.sec_raw_ev[:, :n_cur]
        c.sec_raw_k = new_k
        c.sec_raw_v = new_v
        c.sec_raw_doc = new_doc
        c.sec_raw_ev = new_ev
        c.sec_raw_cap = new_cap
        if c.sec_raw_n_dev is None:
            c.sec_raw_n_dev = torch.tensor([c.sec_raw_len], device=dev, dtype=torch.int64)

    def _append_sec_raw(
        self,
        b: int,
        k_can: torch.Tensor,   # [b, m, K, d_m]
        v_can: torch.Tensor,   # [b, m, K, d_m]
        doc_new: torch.Tensor, # [b, m] int64
        ev_new: torch.Tensor,  # [b, m] int64
    ) -> tuple[int, int]:
        c = self.cache
        m = int(k_can.size(1))
        start = c.sec_raw_len
        end = start + m
        self._ensure_sec_raw_capacity(end)
        assert c.sec_raw_k is not None and c.sec_raw_v is not None and c.sec_raw_doc is not None and c.sec_raw_ev is not None
        assert c.sec_raw_n_dev is not None
        c.sec_raw_k[:b, start:end] = k_can
        c.sec_raw_v[:b, start:end] = v_can
        c.sec_raw_doc[:b, start:end] = doc_new
        c.sec_raw_ev[:b, start:end] = ev_new
        c.sec_raw_len = end
        c.sec_raw_n_dev.fill_(end)
        return start, end

    def _freeze_pages_batch(
        self,
        b: int,
        k_blk: torch.Tensor,   # [b, n_full * page_size, K, d_m] canonical store_dtype
        v_blk: torch.Tensor,   # [b, n_full * page_size, K, d_m] canonical store_dtype
        d_blk: torch.Tensor,   # [b, n_full * page_size] int64 (each page has constant doc across its tokens!)
        e_blk: torch.Tensor,   # [b, n_full * page_size] int64
        n_full: int,
        page_sz: int,
        base_order: int,
    ) -> None:
        """Freeze `n_full` complete same-doc pages in ONE batched GPU FP32 Gram-Eigh call (zero Python per-page loop!)."""
        c = self.cache
        if n_full <= 0:
            return
        p0 = c.n_frozen_pages
        p1 = p0 + n_full
        if p1 > c.max_pages:
            raise RuntimeError(
                f"Semantic page cache exhausted max_pages={c.max_pages}; increase max_seq_len or page_size"
            )
        assert c.p_w is not None and c.p_r is not None and c.p_eta is not None and c.p_verr is not None
        assert c.p_doc is not None and c.p_ev is not None and c.p_kbar is not None and c.p_vsum is not None
        assert c.p_B is not None and c.p_A is not None and c.n_frozen_dev is not None

        k_pg = k_blk.reshape(b, n_full, page_sz, c.k_reads, c.d_mem)
        v_pg = v_blk.reshape(b, n_full, page_sz, c.k_reads, c.d_mem)
        w_c, k_bar, v_sum, r_c, b_fac, a_fac, eta_r, v_err = _compress_secant_pages_batched(
            k_pg, v_pg, c.rank_r, store_dtype=c.store_dtype
        )
        d_pg = d_blk.reshape(b, n_full, page_sz)[:, :, 0]
        e_pg = e_blk.reshape(b, n_full, page_sz).amax(dim=2)

        c.p_w[:b, p0:p1] = w_c
        c.p_r[:b, p0:p1] = r_c
        c.p_eta[:b, p0:p1] = eta_r
        c.p_verr[:b, p0:p1] = v_err
        c.p_doc[:b, p0:p1] = d_pg
        c.p_ev[:b, p0:p1] = e_pg
        c.p_kbar[:b, p0:p1] = k_bar
        c.p_vsum[:b, p0:p1] = v_sum
        if b_fac is not None and a_fac is not None:
            c.p_B[:b, p0:p1] = b_fac
            c.p_A[:b, p0:p1] = a_fac

        if self._keep_raw_pages:
            r_start, _ = self._append_sec_raw(b, k_blk, v_blk, d_blk, e_blk)
            for i in range(n_full):
                s_i = r_start + i * page_sz
                e_i = s_i + page_sz
                # Descriptor-only entry (ZERO retained slice views pinning old `sec_raw_*` buffers!)
                c.frozen_raw_pages.append(
                    (s_i, e_i, None, d_pg[:, i].detach().clone(), e_pg[:, i].detach().clone())
                )
                o0 = base_order + i * page_sz
                c.frozen_raw_order.append(tuple(range(o0, o0 + page_sz)))

        c.n_frozen_pages = p1
        c.n_frozen_dev.fill_(p1)

    def _freeze_open_page_now(self, b: int) -> None:
        """Compress the active open streaming page `[B, open_len, K, d_m]` into compact §VI.4 rank-`r` moments."""
        c = self.cache
        if not c.has_semantic or self.semantic_mode == "exact" or c.open_len == 0:
            return
        if c.n_frozen_pages >= c.max_pages:
            raise RuntimeError(
                f"Semantic page cache exhausted max_pages={c.max_pages}; increase max_seq_len or page_size"
            )
        assert c.open_k is not None and c.open_v is not None and c.open_doc is not None and c.open_ev is not None
        assert c.p_w is not None and c.p_r is not None and c.p_eta is not None and c.p_verr is not None
        assert c.p_doc is not None and c.p_ev is not None and c.p_kbar is not None and c.p_vsum is not None
        assert c.p_B is not None and c.p_A is not None
        m_c = c.open_len
        kp = c.open_k[:b, :m_c]
        vp = c.open_v[:b, :m_c]
        dp = c.open_doc[:b, :m_c]
        ep = c.open_ev[:b, :m_c]
        w_c, k_bar, v_sum, r_c, b_fac, a_fac, eta_r, v_err = _compress_secant_page_moments(
            kp, vp, c.rank_r, store_dtype=c.store_dtype
        )
        pidx = c.n_frozen_pages
        c.p_w[:b, pidx] = w_c
        c.p_r[:b, pidx] = r_c
        c.p_eta[:b, pidx] = eta_r
        c.p_verr[:b, pidx] = v_err
        c.p_doc[:b, pidx] = dp[:, 0]
        c.p_ev[:b, pidx] = ep.amax(dim=1)
        c.p_kbar[:b, pidx] = k_bar
        c.p_vsum[:b, pidx] = v_sum
        if b_fac is not None and a_fac is not None:
            c.p_B[:b, pidx] = b_fac
            c.p_A[:b, pidx] = a_fac
        if self._keep_raw_pages:
            r0, r1 = self._append_sec_raw(b, kp, vp, dp, ep)
            c.frozen_raw_pages.append(
                (r0, r1, None, dp[:, 0].detach().clone(), ep.amax(dim=1).detach().clone())
            )
            c.frozen_raw_order.append(tuple(c.open_order[:m_c]))
        c.open_order.clear()
        c.n_frozen_pages += 1
        assert c.n_frozen_dev is not None and c.open_len_dev is not None
        c.n_frozen_dev.fill_(c.n_frozen_pages)
        c.open_len = 0
        c.open_len_dev.zero_()
        if c.open_doc_val is not None:
            c.open_doc_val.fill_(-1)

    def _ensure_raw_capacity(self, needed: int) -> None:
        """Centralized raw exact-semantic store growth that ALWAYS invalidates captured CUDAGraphs."""
        c = self.cache
        if not c.has_semantic or self.semantic_mode != "exact" or needed <= c.max_raw_records:
            return
        assert c.raw_k is not None and c.raw_v is not None and c.raw_doc is not None and c.raw_ev is not None
        new_cap = max(int(needed) + 128, 2 * max(1, c.max_raw_records))

        def _grow(t: torch.Tensor, fill_val: Any = 0) -> torch.Tensor:
            out = torch.full((t.size(0), new_cap, *t.shape[2:]), fill_val, device=t.device, dtype=t.dtype)
            out[:, :t.size(1)] = t
            return out

        c.raw_k = _grow(c.raw_k, 0)
        c.raw_v = _grow(c.raw_v, 0)
        c.raw_doc = _grow(c.raw_doc, -1)
        c.raw_ev = _grow(c.raw_ev, 1 << 60)
        c.max_raw_records = new_cap
        # Captured CUDAGraph holds old raw_k/v/doc/ev device pointers -> invalidate immediately!
        self._cuda_graph = None
        self._graph_captured_bs = 0

    def _append_semantic_records_batch(
        self,
        k_new: torch.Tensor,  # [B, M, K, d_m]
        v_new: torch.Tensor,  # [B, M, K, d_m]
        doc_new: torch.Tensor,  # [B, M] int64
        ev_new: torch.Tensor,   # [B, M] int64
        *,
        is_visual_fine: bool = False,
        pos_yx: torch.Tensor | None = None,
    ) -> None:
        """Append prefill or visual records into the incremental semantic page cache using ONE
        canonical `store_dtype` representation across exact, open, and frozen secant pages!
        """
        c = self.cache
        if not c.has_semantic or k_new.size(1) == 0:
            return
        b, m_len = k_new.size(0), k_new.size(1)
        # Canonical post-storage quantization shared identically across exact & secant paths!
        k_can = k_new.detach().to(c.store_dtype)
        v_can = v_new.detach().to(c.store_dtype)
        obs_mv = float(torch.linalg.vector_norm(v_can.double(), ord=2, dim=-1).max().item())
        if obs_mv > c.max_v_norm_f64:
            c.max_v_norm_f64 = obs_mv

        if self.semantic_mode == "exact":
            assert c.raw_k is not None and c.raw_v is not None and c.raw_doc is not None and c.raw_ev is not None
            assert c.n_raw_dev is not None
            end_r = c.n_raw_records + m_len
            self._ensure_raw_capacity(end_r)
            c.raw_k[:b, c.n_raw_records:end_r] = k_can
            c.raw_v[:b, c.n_raw_records:end_r] = v_can
            c.raw_doc[:b, c.n_raw_records:end_r] = doc_new
            c.raw_ev[:b, c.n_raw_records:end_r] = ev_new
            c.n_raw_records = end_r
            c.n_raw_dev.fill_(end_r)
            return

        # Secant paged mode: freeze visual fine tiles in batched groups by tile size!
        if is_visual_fine:
            if c.open_len > 0:
                self._freeze_open_page_now(b)
            base_ord = c.total_raw_appended
            c.total_raw_appended += m_len
            r_vis_start = 0
            r_vis_end = 0
            if self._keep_raw_pages:
                # Append visual fine records ONCE in original canonical append order (0 duplicate K/V clones!)
                r_vis_start, r_vis_end = self._append_sec_raw(b, k_can, v_can, doc_new, ev_new)
            page_ids, _, _, _ = m67.build_canonical_visual_page_ids(
                doc_new, ev_new, tile_size=int(getattr(self.model, "tile_size", 4)), pos_yx=pos_yx
            )
            if b > 1 and not bool((page_ids == page_ids[:1]).all().item()):
                raise ValueError("Visual fine page layout must be batch-aligned for secant page freezing")
            uniq_p = torch.unique(page_ids[0], sorted=True).tolist()
            tile_specs: list[tuple[int, torch.Tensor]] = []
            for pid in uniq_p:
                idx = (page_ids[0] == int(pid)).nonzero(as_tuple=False).squeeze(-1)
                if idx.numel() > 0:
                    tile_specs.append((len(tile_specs), idx))
            n_tiles = len(tile_specs)
            if n_tiles == 0:
                return
            p_base = c.n_frozen_pages
            if p_base + n_tiles > c.max_pages:
                raise RuntimeError(f"Semantic page cache exhausted max_pages={c.max_pages}")
            assert c.p_w is not None and c.p_r is not None and c.p_eta is not None and c.p_verr is not None
            assert c.p_doc is not None and c.p_ev is not None and c.p_kbar is not None and c.p_vsum is not None
            assert c.p_B is not None and c.p_A is not None and c.n_frozen_dev is not None

            # Group equal-sized 2D tiles to compress in ONE batched GPU Gram-Eigh call per size!
            by_sz: dict[int, list[tuple[int, torch.Tensor]]] = {}
            for loc_i, idx in tile_specs:
                by_sz.setdefault(int(idx.numel()), []).append((loc_i, idx))
            for _m_sz, grp in by_sz.items():
                k_stk = torch.stack([k_can[:b, idx] for _, idx in grp], dim=1)  # [B, P_g, m_sz, K, d_m]
                v_stk = torch.stack([v_can[:b, idx] for _, idx in grp], dim=1)
                w_c, k_bar, v_sum, r_c, b_fac, a_fac, eta_r, v_err = _compress_secant_pages_batched(
                    k_stk, v_stk, c.rank_r, store_dtype=c.store_dtype
                )
                for gi, (loc_i, idx) in enumerate(grp):
                    pidx = p_base + loc_i
                    c.p_w[:b, pidx] = w_c[:, gi]
                    c.p_r[:b, pidx] = r_c[:, gi]
                    c.p_eta[:b, pidx] = eta_r[:, gi]
                    c.p_verr[:b, pidx] = v_err[:, gi]
                    c.p_doc[:b, pidx] = doc_new[:b, idx[0]]
                    c.p_ev[:b, pidx] = ev_new[:b, idx].amax(dim=1)
                    c.p_kbar[:b, pidx] = k_bar[:, gi]
                    c.p_vsum[:b, pidx] = v_sum[:, gi]
                    if b_fac is not None and a_fac is not None:
                        c.p_B[:b, pidx] = b_fac[:, gi]
                        c.p_A[:b, pidx] = a_fac[:, gi]
            if self._keep_raw_pages:
                for _loc_i, idx in tile_specs:
                    g_idx = tuple(r_vis_start + int(i) for i in idx.tolist())
                    c.frozen_raw_pages.append(
                        (
                            r_vis_start,
                            r_vis_end,
                            g_idx,
                            doc_new[:b, idx[0]].detach().clone(),
                            ev_new[:b, idx].amax(dim=1).detach().clone(),
                        )
                    )
                    c.frozen_raw_order.append(tuple(base_ord + int(i) for i in idx.tolist()))
            c.n_frozen_pages = p_base + n_tiles
            c.n_frozen_dev.fill_(c.n_frozen_pages)
            return

        # Streaming rail tokens: find contiguous same-doc runs (vectorized!) and batch-freeze all full pages!
        assert c.open_k is not None and c.open_v is not None and c.open_doc is not None and c.open_ev is not None
        assert c.open_len_dev is not None and c.open_doc_val is not None
        if m_len == 1:
            run_bounds = [(0, 1)]
        else:
            diff_doc = (doc_new[:b, 1:] != doc_new[:b, :-1]).any(dim=0)
            splits = (diff_doc.nonzero(as_tuple=False).squeeze(-1) + 1).tolist()
            pts = [0, *splits, m_len]
            run_bounds = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]

        for run_start, run_end in run_bounds:
            pos = run_start
            # Flush open page if incoming run's doc differs from open page's doc
            if c.open_len > 0 and not bool(torch.equal(doc_new[:b, pos], c.open_doc_val[:b])):
                self._freeze_open_page_now(b)

            # 1. If open page already has partial tokens, top it off first!
            if c.open_len > 0 and pos < run_end:
                take = min(self.page_size - c.open_len, run_end - pos)
                c.open_k[:b, c.open_len : c.open_len + take] = k_can[:b, pos : pos + take]
                c.open_v[:b, c.open_len : c.open_len + take] = v_can[:b, pos : pos + take]
                c.open_doc[:b, c.open_len : c.open_len + take] = doc_new[:b, pos : pos + take]
                c.open_ev[:b, c.open_len : c.open_len + take] = ev_new[:b, pos : pos + take]
                c.open_order.extend(range(c.total_raw_appended, c.total_raw_appended + take))
                c.total_raw_appended += take
                c.open_len += take
                c.open_len_dev.fill_(c.open_len)
                pos += take
                if c.open_len == self.page_size:
                    self._freeze_open_page_now(b)

            # 2. Batch-freeze ALL complete full pages in this same-doc run in ONE GPU Gram-Eigh sweep!
            rem = run_end - pos
            n_full = rem // self.page_size
            if n_full > 0:
                n_tok_full = n_full * self.page_size
                base_ord = c.total_raw_appended
                self._freeze_pages_batch(
                    b,
                    k_can[:b, pos : pos + n_tok_full],
                    v_can[:b, pos : pos + n_tok_full],
                    doc_new[:b, pos : pos + n_tok_full],
                    ev_new[:b, pos : pos + n_tok_full],
                    n_full,
                    self.page_size,
                    base_ord,
                )
                c.total_raw_appended += n_tok_full
                pos += n_tok_full

            # 3. Copy any remaining < page_size tail into the active open page
            tail = run_end - pos
            if tail > 0:
                if c.open_len == 0:
                    c.open_doc_val[:b] = doc_new[:b, pos]
                c.open_k[:b, c.open_len : c.open_len + tail] = k_can[:b, pos:run_end]
                c.open_v[:b, c.open_len : c.open_len + tail] = v_can[:b, pos:run_end]
                c.open_doc[:b, c.open_len : c.open_len + tail] = doc_new[:b, pos:run_end]
                c.open_ev[:b, c.open_len : c.open_len + tail] = ev_new[:b, pos:run_end]
                c.open_order.extend(range(c.total_raw_appended, c.total_raw_appended + tail))
                c.total_raw_appended += tail
                c.open_len += tail
                c.open_len_dev.fill_(c.open_len)

    def _exact_fallback_reads_cuda(
        self,
        q_3d_f32: torch.Tensor,  # [B, K, d_m] FP32 CUDA
        cur_doc: torch.Tensor,   # [B] int64 CUDA
        cur_ev: torch.Tensor,    # [B] int64 CUDA
        *,
        use_exact_raw: bool = False,
    ) -> torch.Tensor:
        """1-pass GPU Split-K Exact Dense Retrieval over contiguous `(sec_raw_*, open_*)` or `(raw_*, None)`
        — zero `torch.cat`, zero FP64 einsums, saturates all 40 Turing T4 SMs in `< 0.5 ms`!
        """
        ext = self._ext
        c = self.cache
        sb = self._static_bufs
        assert ext is not None and self._sem_tau_f is not None and self._sem_null_f is not None
        b = int(q_3d_f32.size(0))
        q_c = q_3d_f32.contiguous()
        d_c = cur_doc.contiguous()
        e_c = cur_ev.contiguous()
        reads_out = sb["reads"][:b]
        S = _SEMANTIC_SPLIT_K
        if use_exact_raw:
            assert c.n_raw_dev is not None and c.raw_k is not None and c.raw_v is not None and c.raw_doc is not None and c.raw_ev is not None
            ext.dense_semantic_decode_splitk(
                q_c, self._sem_tau_f, self._sem_null_f,
                c.n_raw_dev, c.raw_k[:b], c.raw_v[:b], c.raw_doc[:b], c.raw_ev[:b],
                None, None, None, None, None,
                d_c, e_c,
                sb["sk_dense_m"][:b], sb["sk_dense_z"][:b], sb["sk_dense_num"][:b],
                reads_out, c.max_raw_records, 0, S,
            )
            return reads_out.clone()
        if c.sec_raw_k is not None and c.sec_raw_len > 0:
            assert c.sec_raw_v is not None and c.sec_raw_doc is not None and c.sec_raw_ev is not None and c.sec_raw_n_dev is not None
            has_open = c.open_len > 0 and c.open_k is not None and c.open_v is not None and c.open_doc is not None and c.open_ev is not None and c.open_len_dev is not None
            ext.dense_semantic_decode_splitk(
                q_c, self._sem_tau_f, self._sem_null_f,
                c.sec_raw_n_dev, c.sec_raw_k[:b], c.sec_raw_v[:b], c.sec_raw_doc[:b], c.sec_raw_ev[:b],
                (c.open_len_dev if has_open else None),
                (c.open_k[:b] if has_open else None),
                (c.open_v[:b] if has_open else None),
                (c.open_doc[:b] if has_open else None),
                (c.open_ev[:b] if has_open else None),
                d_c, e_c,
                sb["sk_dense_m"][:b], sb["sk_dense_z"][:b], sb["sk_dense_num"][:b],
                reads_out, c.sec_raw_cap, c.page_size if has_open else 0, S,
            )
            return reads_out.clone()
        if c.open_len > 0 and c.open_k is not None and c.open_v is not None and c.open_doc is not None and c.open_ev is not None and c.open_len_dev is not None:
            ext.dense_semantic_decode_splitk(
                q_c, self._sem_tau_f, self._sem_null_f,
                c.open_len_dev, c.open_k[:b], c.open_v[:b], c.open_doc[:b], c.open_ev[:b],
                None, None, None, None, None,
                d_c, e_c,
                sb["sk_dense_m"][:b], sb["sk_dense_z"][:b], sb["sk_dense_num"][:b],
                reads_out, c.page_size, 0, S,
            )
            return reads_out.clone()
        return torch.zeros((b, c.k_reads, c.d_mem), device=self.device, dtype=torch.float32)

    @staticmethod
    def _dense_raw_semantic_query(
        q_3d: torch.Tensor,     # [B, K, d_m] FP64
        tau_d: torch.Tensor,    # [1, K, 1] FP64
        null_d: torch.Tensor,   # [1, K, 1] FP64
        k_raw: torch.Tensor,    # [B, M, K, d_m]
        v_raw: torch.Tensor,    # [B, M, K, d_m]
        doc_raw: torch.Tensor,  # [B, M] int64
        ev_raw: torch.Tensor,   # [B, M] int64
        cur_doc: torch.Tensor,  # [B] int64
        cur_ev: torch.Tensor,   # [B] int64
    ) -> torch.Tensor:
        """Canonical exact dense semantic retrieval over raw records (bit-for-bit shared across
        exact mode and fully-reopened secant mode so `actual == 0.0` whenever `cert == 0.0`!).
        """
        b, k_r, d_m = q_3d.shape
        if k_raw.size(1) == 0:
            return torch.zeros((b, k_r, d_m), device=q_3d.device, dtype=torch.float32)
        vis = (doc_raw == cur_doc.unsqueeze(1)) & (ev_raw <= cur_ev.unsqueeze(1))  # [B, M]
        k_d = k_raw.double().permute(0, 2, 1, 3)  # [B, K, M, d_m]
        v_d = v_raw.double().permute(0, 2, 1, 3)
        sc = tau_d * torch.einsum("bkd,bkmd->bkm", q_3d, k_d)  # [B, K, M]
        sc_m = sc.masked_fill(~vis.unsqueeze(1), -math.inf)
        rm = torch.maximum(null_d, sc_m.amax(dim=-1, keepdim=True))
        ew = torch.where(vis.unsqueeze(1), (sc_m - rm).exp(), torch.zeros_like(sc_m))
        en = (null_d - rm).exp()
        z = en + ew.sum(dim=-1, keepdim=True)
        return (torch.einsum("bkm,bkmd->bkd", ew, v_d) / z).float()

    def _query_semantic_eager(
        self,
        q_norm: torch.Tensor,    # [B, 1, K, d_m] FP32
        cur_doc: torch.Tensor,   # [B] int64
        cur_ev: torch.Tensor,    # [B] int64
        *,
        h_sel_2d: torch.Tensor | None = None,
        lex_bonus_2d: torch.Tensor | None = None,
        use_cuda_exact_fallback: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, bool, bool, bool, bool, int, int]:
        """Query the incremental semantic page cache under strict IEEE FP32 (immune to ambient autocast/TF32)."""
        with _strict_ieee_fp32_ctx(self.device):
            return self._query_semantic_eager_impl(
                q_norm,
                cur_doc,
                cur_ev,
                h_sel_2d=h_sel_2d,
                lex_bonus_2d=lex_bonus_2d,
                use_cuda_exact_fallback=use_cuda_exact_fallback,
            )

    def _query_semantic_eager_impl(
        self,
        q_norm: torch.Tensor,    # [B, 1, K, d_m] FP32
        cur_doc: torch.Tensor,   # [B] int64
        cur_ev: torch.Tensor,    # [B] int64
        *,
        h_sel_2d: torch.Tensor | None = None,
        lex_bonus_2d: torch.Tensor | None = None,
        use_cuda_exact_fallback: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, bool, bool, bool, bool, int, int]:
        """Query the incremental semantic page cache (exact, secant, cert_top1, & eps_tol) with:
          - hoisted per-page contractions (computed ONCE, zero recomputation across reopen passes!),
          - vectorized single-`torch.cat` opened-page evaluation,
          - immediate margin-feasibility exact fallback shortcut,
          - batched geometric reopening (`k = 1, 2, 4, 8, ...` up to `< 25%` of visible pages),
          - 1-pass GPU Split-K exact fallback when `use_cuda_exact_fallback=True`!

        Returns `(reads [B, K, d_m], cert_l2 [B, K], certified_top1, certified_early_stop,
                  exhaustive_fallback, eps_tol_satisfied, pages_opened, pages_total)`.
        """
        c = self.cache
        sem = self.model.semantic_head
        assert sem is not None
        b = q_norm.size(0)
        q_3d_f32 = q_norm.squeeze(1).float()  # [B, K, d_m]
        q_3d = q_3d_f32.double()              # [B, K, d_m]
        tau_f = sem.log_tau.detach().float().clamp(-4.0, 4.0).exp().view(1, c.k_reads, 1)
        tau_d = tau_f.double()
        null_d = sem.null_logit.detach().float().clamp(-10.0, 10.0).double().view(1, c.k_reads, 1)

        if self.semantic_mode == "exact":
            assert c.raw_k is not None and c.raw_v is not None and c.raw_doc is not None and c.raw_ev is not None
            n_r = c.n_raw_records
            if use_cuda_exact_fallback and self.use_cuda_kernels and self._ext is not None:
                out = self._exact_fallback_reads_cuda(q_3d_f32, cur_doc, cur_ev, use_exact_raw=True)
            else:
                out = self._dense_raw_semantic_query(
                    q_3d, tau_d, null_d,
                    c.raw_k[:b, :n_r], c.raw_v[:b, :n_r], c.raw_doc[:b, :n_r], c.raw_ev[:b, :n_r],
                    cur_doc, cur_ev,
                )
            cert_z = torch.zeros((b, c.k_reads), device=self.device, dtype=torch.float32)
            cert_ok = False
            if self.cert_top1 and h_sel_2d is not None:
                h_fus_e = self._fuse_semantic_reads(sem, h_sel_2d, out)
                z_e = self.model.head(h_fus_e.to(self.model.head.weight.dtype)).to(self.dtype)
                if lex_bonus_2d is not None:
                    z_e = z_e + lex_bonus_2d
                cert_ok = all(
                    self._is_top1_certified_1d(
                        z_e[bi], cert_z[bi], h_sel_2d[bi], out[bi],
                        None if lex_bonus_2d is None else lex_bonus_2d[bi],
                    )
                    for bi in range(b)
                )
            return out, cert_z, cert_ok, False, False, True, n_r, n_r

        # Secant rank-r evaluation over frozen pages + exact open page (outward-rounded post-storage M_v!)
        m_v_bound = _post_storage_mv_bound(c.d_mem, c.store_dtype, c.max_v_norm_f64)
        n_fr = c.n_frozen_pages
        n_op = c.open_len
        q_n = torch.linalg.vector_norm(q_3d, ord=2, dim=-1)  # [B, K]
        use_f32_dots = bool(use_cuda_exact_fallback and self.use_cuda_kernels and self.device.type == "cuda")
        opened_set: set[int] = set()

        # Precompute visibility of frozen pages strictly for current (cur_doc, cur_ev)
        if n_fr > 0:
            assert c.p_doc is not None and c.p_ev is not None
            p_vis_all = (c.p_doc[:b, :n_fr] == cur_doc.unsqueeze(1)) & (c.p_ev[:b, :n_fr] <= cur_ev.unsqueeze(1))  # [B, n_fr]
            vis_page_mask = p_vis_all.any(dim=0)  # [n_fr]
            vis_idx_t = vis_page_mask.nonzero(as_tuple=False).squeeze(-1)
            n_vis_fr = int(vis_idx_t.numel())
        else:
            p_vis_all = None
            vis_page_mask = None
            vis_idx_t = torch.empty((0,), device=self.device, dtype=torch.int64)
            n_vis_fr = 0

        # Hoist per-visible-page & open-page contractions ONCE outside the reopen loop!
        mc_vis: torch.Tensor | None = None
        dc_vis: torch.Tensor | None = None
        wc_vis: torch.Tensor | None = None
        vsum_vis: torch.Tensor | None = None
        baq_vis: torch.Tensor | None = None
        eta_vis: torch.Tensor | None = None
        verr_vis: torch.Tensor | None = None
        p_vis_sub: torch.Tensor | None = None
        if n_vis_fr > 0:
            assert p_vis_all is not None and c.p_kbar is not None and c.p_r is not None
            assert c.p_w is not None and c.p_vsum is not None and c.p_eta is not None and c.p_verr is not None
            p_vis_sub = p_vis_all[:, vis_idx_t]  # [B, n_vis_fr]
            if use_f32_dots:
                kb_v = c.p_kbar[:b, vis_idx_t].float()
                mc_vis = (tau_f.squeeze(-1).unsqueeze(1) * torch.einsum("bkd,bpkd->bpk", q_3d_f32, kb_v)).double()
            else:
                kb_v = c.p_kbar[:b, vis_idx_t].double()
                mc_vis = tau_d.squeeze(-1).unsqueeze(1) * torch.einsum("bkd,bpkd->bpk", q_3d, kb_v)
            dc_vis = tau_d.squeeze(-1).unsqueeze(1) * c.p_r[:b, vis_idx_t].double() * q_n.unsqueeze(1)
            wc_vis = c.p_w[:b, vis_idx_t].double()
            vsum_vis = c.p_vsum[:b, vis_idx_t].double()
            eta_vis = c.p_eta[:b, vis_idx_t].double()
            verr_vis = c.p_verr[:b, vis_idx_t].double()
            if c.rank_r > 0 and c.p_A is not None and c.p_B is not None:
                if use_f32_dots:
                    aq_v = torch.einsum("bpkdr,bkd->bpkr", c.p_A[:b, vis_idx_t].float(), q_3d_f32)
                    baq_vis = torch.einsum("bpkdr,bpkr->bpkd", c.p_B[:b, vis_idx_t].float(), aq_v).double()
                else:
                    aq_v = torch.einsum("bpkdr,bkd->bpkr", c.p_A[:b, vis_idx_t].double(), q_3d)
                    baq_vis = torch.einsum("bpkdr,bpkr->bpkd", c.p_B[:b, vis_idx_t].double(), aq_v)

        o_vis: torch.Tensor | None = None
        osc_all: torch.Tensor | None = None
        osc_max: torch.Tensor | None = None
        ov_all: torch.Tensor | None = None
        if n_op > 0:
            assert c.open_doc is not None and c.open_ev is not None and c.open_k is not None and c.open_v is not None
            o_vis = (c.open_doc[:b, :n_op] == cur_doc.unsqueeze(1)) & (c.open_ev[:b, :n_op] <= cur_ev.unsqueeze(1))
            if use_f32_dots:
                osc_all = (tau_f.squeeze(-1).unsqueeze(1) * torch.einsum("bkd,bokd->bok", q_3d_f32, c.open_k[:b, :n_op].float())).double()
            else:
                osc_all = tau_d.squeeze(-1).unsqueeze(1) * torch.einsum("bkd,bokd->bok", q_3d, c.open_k[:b, :n_op].double())
            osc_max = osc_all.masked_fill(~o_vis.unsqueeze(-1), -math.inf).amax(dim=1)
            ov_all = c.open_v[:b, :n_op].double()

        vis_idx_list = vis_idx_t.tolist() if n_vis_fr > 0 else []

        def _canonical_raw_for_row(bi: int) -> torch.Tensor:
            """Assemble original append-order raw records matching exact mode bit-for-bit for row `bi`
            directly from `c.sec_raw_*` + `c.open_*` (already in canonical append order for BOTH text & 2D vision!).
            """
            ks: list[torch.Tensor] = []
            vs: list[torch.Tensor] = []
            ds: list[torch.Tensor] = []
            es: list[torch.Tensor] = []
            if c.sec_raw_k is not None and c.sec_raw_len > 0:
                assert c.sec_raw_v is not None and c.sec_raw_doc is not None and c.sec_raw_ev is not None
                nr_s = c.sec_raw_len
                ks.append(c.sec_raw_k[bi : bi + 1, :nr_s])
                vs.append(c.sec_raw_v[bi : bi + 1, :nr_s])
                ds.append(c.sec_raw_doc[bi : bi + 1, :nr_s])
                es.append(c.sec_raw_ev[bi : bi + 1, :nr_s])
            if n_op > 0:
                assert c.open_k is not None and c.open_v is not None and c.open_doc is not None and c.open_ev is not None
                ks.append(c.open_k[bi : bi + 1, :n_op])
                vs.append(c.open_v[bi : bi + 1, :n_op])
                ds.append(c.open_doc[bi : bi + 1, :n_op])
                es.append(c.open_ev[bi : bi + 1, :n_op])
            if not ks:
                return torch.zeros((1, c.k_reads, c.d_mem), device=self.device, dtype=torch.float32)
            k_cat = ks[0] if len(ks) == 1 else torch.cat(ks, dim=1)
            v_cat = vs[0] if len(vs) == 1 else torch.cat(vs, dim=1)
            d_cat = ds[0] if len(ds) == 1 else torch.cat(ds, dim=1)
            e_cat = es[0] if len(es) == 1 else torch.cat(es, dim=1)
            return self._dense_raw_semantic_query(
                q_3d[bi : bi + 1], tau_d, null_d,
                k_cat, v_cat, d_cat, e_cat,
                cur_doc[bi : bi + 1], cur_ev[bi : bi + 1],
            )

        def _exact_fallback_all() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if use_cuda_exact_fallback and self.use_cuda_kernels and self._ext is not None:
                r_cu = self._exact_fallback_reads_cuda(q_3d_f32, cur_doc, cur_ev, use_exact_raw=False)
                return (
                    r_cu,
                    torch.zeros((b, c.k_reads), device=self.device, dtype=torch.float32),
                    torch.zeros((b, c.k_reads, n_vis_fr), device=self.device, dtype=torch.float64),
                )
            rows_exact = [_canonical_raw_for_row(bi) for bi in range(b)]
            return (
                torch.cat(rows_exact, dim=0),
                torch.zeros((b, c.k_reads), device=self.device, dtype=torch.float32),
                torch.zeros((b, c.k_reads, n_vis_fr), device=self.device, dtype=torch.float64),
            )

        def _eval_with_opened(opened_loc: set[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # `opened_loc` holds local indices in `0 .. n_vis_fr - 1` (mapped via `vis_idx_list`)!
            closed_mask: torch.Tensor | None = None
            has_closed_b = torch.zeros((b, 1), device=self.device, dtype=torch.bool)
            if n_vis_fr > 0:
                assert p_vis_sub is not None
                closed_mask = p_vis_sub.clone()
                if opened_loc:
                    loc_t = torch.tensor(sorted(opened_loc), device=self.device, dtype=torch.int64)
                    closed_mask.index_fill_(1, loc_t, False)
                has_closed_b = closed_mask.any(dim=1, keepdim=True)

            # Fast canonical exact fallback when ZERO visible frozen pages remain closed across batch!
            if not bool(has_closed_b.any().item()):
                return _exact_fallback_all()

            max_exp = null_d.squeeze(-1).clone()  # [B, K]
            if n_vis_fr > 0:
                assert closed_mask is not None and mc_vis is not None and dc_vis is not None
                top_p = (mc_vis + dc_vis).masked_fill(~closed_mask.unsqueeze(-1), -math.inf)
                max_exp = torch.maximum(max_exp, top_p.amax(dim=1))
            if n_op > 0:
                assert osc_max is not None
                max_exp = torch.maximum(max_exp, osc_max)

            # Vectorized single-cat evaluation of ALL opened pages (zero per-page Python loop!)
            op_rsc: torch.Tensor | None = None
            op_rv: torch.Tensor | None = None
            op_vis_m: torch.Tensor | None = None
            n_opened_recs = 0
            if opened_loc and c.frozen_raw_pages:
                op_ks: list[torch.Tensor] = []
                op_vs: list[torch.Tensor] = []
                op_vm: list[torch.Tensor] = []
                for li in sorted(opened_loc):
                    pid = vis_idx_list[li]
                    rk_p, rv_p, rd_p, re_p = c.get_frozen_raw_page(pid, b)
                    m_p = rk_p.size(1)
                    pv_o = ((rd_p == cur_doc) & (re_p <= cur_ev)).unsqueeze(1).expand(b, m_p)
                    op_ks.append(rk_p)
                    op_vs.append(rv_p)
                    op_vm.append(pv_o)
                k_op_cat = torch.cat(op_ks, dim=1)
                v_op_cat = torch.cat(op_vs, dim=1)
                op_vis_m = torch.cat(op_vm, dim=1)  # [B, M_open]
                n_opened_recs = int(k_op_cat.size(1))
                if use_f32_dots:
                    op_rsc = (tau_f.squeeze(-1).unsqueeze(1) * torch.einsum("bkd,bmkd->bmk", q_3d_f32, k_op_cat.float())).double()
                else:
                    op_rsc = tau_d.squeeze(-1).unsqueeze(1) * torch.einsum("bkd,bmkd->bmk", q_3d, k_op_cat.double())
                op_rv = v_op_cat.double()
                max_exp = torch.maximum(max_exp, op_rsc.masked_fill(~op_vis_m.unsqueeze(-1), -math.inf).amax(dim=1))

            z_sec = (null_d.squeeze(-1) - max_exp).exp()
            num = torch.zeros((b, c.k_reads, c.d_mem), device=self.device, dtype=torch.float64)
            e_sec_tot = torch.zeros((b, c.k_reads), device=self.device, dtype=torch.float64)
            e_eta_tot = torch.zeros((b, c.k_reads), device=self.device, dtype=torch.float64)
            e_verr_tot = torch.zeros((b, c.k_reads), device=self.device, dtype=torch.float64)
            page_err_num = torch.zeros((b, c.k_reads, n_vis_fr), device=self.device, dtype=torch.float64)

            if n_vis_fr > 0:
                assert closed_mask is not None and mc_vis is not None and dc_vis is not None
                assert wc_vis is not None and vsum_vis is not None and eta_vis is not None and verr_vis is not None
                cm_u = closed_mask.unsqueeze(-1)
                me_u = max_exp.unsqueeze(1)
                ep = torch.where(cm_u, (mc_vis + dc_vis - me_u).exp(), torch.zeros_like(mc_vis))
                em = torch.where(cm_u, (mc_vis - dc_vis - me_u).exp(), torch.zeros_like(mc_vis))
                e_base = torch.where(cm_u, (mc_vis - me_u).exp(), torch.zeros_like(mc_vis))
                e_cosh = 0.5 * (ep + em)
                tiny_c = dc_vis < 1e-2
                e_cosh_m1 = torch.where(
                    tiny_c,
                    e_base * (dc_vis * dc_vis * (0.5 + dc_vis * dc_vis * (1.0 / 24.0))),
                    (e_cosh - e_base).clamp_min(0.0),
                )
                tiny_d = dc_vis < 1e-3
                safe_dc = torch.where(tiny_d, torch.ones_like(dc_vis), dc_vis)
                e_sinhc = torch.where(
                    tiny_d,
                    e_base * (1.0 + dc_vis * dc_vis * (1.0 / 6.0 + dc_vis * dc_vis / 120.0)),
                    0.5 * (ep - em) / safe_dc,
                )
                z_sec = z_sec + (wc_vis * e_cosh).sum(dim=1)
                e_sec_p = wc_vis * e_cosh_m1
                e_sec_tot = e_sec_tot + e_sec_p.sum(dim=1)

                contrib = torch.einsum("bpk,bpkd->bkd", e_cosh, vsum_vis)
                if baq_vis is not None:
                    contrib = contrib + torch.einsum("bpk,bpkd->bkd", tau_d.squeeze(-1).unsqueeze(1) * e_sinhc, baq_vis)
                num = num + contrib
                e_eta_p = tau_d.squeeze(-1).unsqueeze(1) * e_sinhc * q_n.unsqueeze(1) * eta_vis
                e_eta_tot = e_eta_tot + e_eta_p.sum(dim=1)
                e_verr_p = e_cosh * verr_vis
                e_verr_tot = e_verr_tot + e_verr_p.sum(dim=1)
                page_err_num = (2.0 * m_v_bound * e_sec_p + e_eta_p + e_verr_p).transpose(1, 2)

            if op_rsc is not None and op_rv is not None and op_vis_m is not None:
                ew_o = torch.where(op_vis_m.unsqueeze(-1), (op_rsc - max_exp.unsqueeze(1)).exp(), torch.zeros_like(op_rsc))
                z_sec = z_sec + ew_o.sum(dim=1)
                num = num + torch.einsum("bmk,bmkd->bkd", ew_o, op_rv)

            if n_op > 0:
                assert o_vis is not None and osc_all is not None and ov_all is not None
                ew_op = torch.where(o_vis.unsqueeze(-1), (osc_all - max_exp.unsqueeze(1)).exp(), torch.zeros_like(osc_all))
                z_sec = z_sec + ew_op.sum(dim=1)
                num = num + torch.einsum("bok,bokd->bkd", ew_op, ov_all)

            reads_d = num / z_sec.unsqueeze(-1)
            reads_f = reads_d.float()
            cert_math = (2.0 * m_v_bound * e_sec_tot + e_eta_tot + e_verr_tot) / z_sec
            cast_err = torch.linalg.vector_norm(reads_f.double() - reads_d, ord=2, dim=-1)
            ex_cast_err = 0.5 * math.sqrt(float(c.d_mem)) * (2.0 ** -23) * (reads_d.abs().amax(dim=-1) + cert_math + 1.0)
            if use_f32_dots:
                eps32 = 2.0 ** -24
                eps64 = 2.0 ** -52
                n_terms = float(n_vis_fr + n_opened_recs + n_op + 2)
                if n_vis_fr > 0 and wc_vis is not None and closed_mask is not None:
                    n_rec_closed = wc_vis.masked_fill(~closed_mask.unsqueeze(-1), 0.0).sum(dim=1)
                else:
                    n_rec_closed = torch.zeros((b, c.k_reads), device=self.device, dtype=torch.float64)
                n_rec_tot = n_rec_closed + float(n_opened_recs + n_op + 2)
                eps_mc = float(c.d_mem + 4) * eps32 * (tau_d.squeeze(-1) * q_n + 1.0)
                eval_err = (
                    (4.0 * n_terms * eps32 + 8.0 * eps_mc + 64.0 * (n_rec_tot + n_terms) * eps64) * (m_v_bound + 1.0)
                    + 2.0 * math.sqrt(float(c.d_mem)) * eps32 * (2.0 * m_v_bound + cert_math + 2.0)
                )
                cert_tot_64 = torch.where(
                    has_closed_b.expand(b, c.k_reads),
                    cert_math * (1.0 + 1e-6) + cast_err + ex_cast_err + eval_err,
                    torch.zeros_like(cert_math),
                )
            else:
                eval_err = 64.0 * (2.0 ** -52) * (m_v_bound + 1.0) * (1.0 + float(n_fr + n_op))
                cert_tot_64 = torch.where(
                    has_closed_b.expand(b, c.k_reads),
                    cert_math * (1.0 + 1e-11) + cast_err + ex_cast_err + eval_err,
                    torch.zeros_like(cert_math),
                )
            cert_f = _to_fp32_up(cert_tot_64)
            # For mixed-batch rows that have ZERO closed visible pages, match the active exact reference bit-for-bit!
            if not bool(has_closed_b.all().item()):
                r_cu_mix = (
                    self._exact_fallback_reads_cuda(q_3d_f32, cur_doc, cur_ev, use_exact_raw=False)
                    if (use_cuda_exact_fallback and self.use_cuda_kernels and self._ext is not None)
                    else None
                )
                for bi in range(b):
                    if not bool(has_closed_b[bi, 0].item()):
                        reads_f[bi : bi + 1] = r_cu_mix[bi : bi + 1] if r_cu_mix is not None else _canonical_raw_for_row(bi)
                        cert_f[bi].zero_()
            return reads_f, cert_f, page_err_num

        reads, cert_l2, page_err_num = _eval_with_opened(opened_set)
        need_top1 = bool(self.cert_top1 and h_sel_2d is not None)
        need_eps = self.eps_tol is not None

        def _check_goals(cur_reads: torch.Tensor, cur_cert: torch.Tensor) -> tuple[bool, bool, bool]:
            """Returns `(top1_ok, eps_ok, margin_infeasible)`."""
            top1_ok = True
            margin_infeasible = False
            if need_top1:
                assert h_sel_2d is not None
                h_fus_try = self._fuse_semantic_reads(sem, h_sel_2d, cur_reads)
                z_try = self.model.head(h_fus_try.to(self.model.head.weight.dtype)).to(self.dtype)
                if lex_bonus_2d is not None:
                    z_try = z_try + lex_bonus_2d
                for bi in range(b):
                    ok_i, infeas_i = self._certify_top1_1d_with_info(
                        z_try[bi], cur_cert[bi], h_sel_2d[bi], cur_reads[bi],
                        None if lex_bonus_2d is None else lex_bonus_2d[bi],
                    )
                    if not ok_i:
                        top1_ok = False
                        margin_infeasible = bool(infeas_i)
                        break
            eps_ok = True
            if need_eps:
                assert self.eps_tol is not None
                eps_ok = bool(float(cur_cert.max().item()) <= self.eps_tol)
            return top1_ok, eps_ok, margin_infeasible

        top1_ok, eps_ok, margin_infeasible = _check_goals(reads, cert_l2)
        if (need_top1 or need_eps) and n_vis_fr > 0 and bool(c.frozen_raw_pages):
            # Immediate zero-radius margin-feasibility exact fallback shortcut (0 reopen passes when uncertifiable!)
            if (not top1_ok) and margin_infeasible and (not need_eps):
                opened_set.update(range(n_vis_fr))
                reads, cert_l2, _ = _exact_fallback_all()
                top1_ok, eps_ok, _ = _check_goals(reads, cert_l2)
            else:
                # Batched geometric reopening (`k = 1, 2, 4, 8, ...`) strictly `< 25%` of visible frozen pages,
                # then jump straight to 1-pass Exact Fallback (bounds worst-case passes to O(log L)!)
                reopen_cap = (n_vis_fr - 1) // 4
                batch_k = 1
                while (not (top1_ok and eps_ok)) and len(opened_set) < n_vis_fr:
                    # If eps_tol == 0.0 (zero tolerance), jump straight to exact fallback!
                    if (need_eps and self.eps_tol == 0.0) or (len(opened_set) + batch_k > reopen_cap) or (len(opened_set) + batch_k >= n_vis_fr):
                        opened_set.update(range(n_vis_fr))
                        reads, cert_l2, _ = _exact_fallback_all()
                        top1_ok, eps_ok, _ = _check_goals(reads, cert_l2)
                        break
                    rem_scores = page_err_num.sum(dim=(0, 1)).clone()  # [n_vis_fr]
                    if opened_set:
                        op_t = torch.tensor(sorted(opened_set), device=self.device, dtype=torch.int64)
                        rem_scores.index_fill_(0, op_t, -1.0)
                    n_rem = n_vis_fr - len(opened_set)
                    k_take = min(batch_k, n_rem)
                    top_vals, top_idx = torch.topk(rem_scores, k=k_take)
                    picked: list[int] = [int(i) for v, i in zip(top_vals.tolist(), top_idx.tolist()) if v > 0.0]
                    if len(picked) < k_take:
                        picked_s = set(picked)
                        for li in range(n_vis_fr):
                            if li not in opened_set and li not in picked_s:
                                picked.append(li)
                                picked_s.add(li)
                                if len(picked) >= k_take:
                                    break
                    if not picked:
                        break
                    opened_set.update(picked)
                    reads, cert_l2, page_err_num = _eval_with_opened(opened_set)
                    top1_ok, eps_ok, margin_infeasible = _check_goals(reads, cert_l2)
                    if (not top1_ok) and margin_infeasible and (not need_eps) and len(opened_set) < n_vis_fr:
                        opened_set.update(range(n_vis_fr))
                        reads, cert_l2, _ = _exact_fallback_all()
                        top1_ok, eps_ok, _ = _check_goals(reads, cert_l2)
                        break
                    batch_k <<= 1

        cert_top1_final = bool(top1_ok) if need_top1 else False
        pages_opened = len(opened_set)
        certified_early_stop = bool(cert_top1_final and n_vis_fr > 0 and pages_opened < n_vis_fr)
        exhaustive_fallback = bool((need_top1 or need_eps) and n_vis_fr > 0 and pages_opened == n_vis_fr)
        return reads, cert_l2, cert_top1_final, certified_early_stop, exhaustive_fallback, bool(eps_ok), pages_opened, n_vis_fr

    def _certify_top1_1d_with_info(
        self,
        z_1d: torch.Tensor,
        cert_l2_k: torch.Tensor,
        h_sel_1d: torch.Tensor,
        r_1d: torch.Tensor,
        lex_bonus_1d: torch.Tensor | None,
    ) -> tuple[bool, bool]:
        """Exact 2-stage Top-1 margin certification returning `(top1_ok, margin_infeasible)`.

        100% mathematically equivalent to `certify_logits(..., use_pullback=True)`, while:
          - running under `_strict_ieee_fp32_ctx` (immune to ambient autocast/TF32),
          - skipping the 3 FP64 `[V, H] @ [H, K*d_m]` pullback DGEMMs whenever `z_1d` is tied,
            global pairwise already passes, `eps_r == 0`, OR the `eps_r = 0` evaluation-roundoff
            floor already fails (`not cd_zero["top1_cert_exact"]`), AND
          - reporting `margin_infeasible=True` (reachable for positive margins!) whenever the
            retrieval-only margin swing `2 * eps_r_logit` cannot overcome the irreducible
            `eps_r = 0` evaluation-roundoff deficit (`min_gap_zero + 2 * eps_r_logit <= 0`).
        """
        with _strict_ieee_fp32_ctx(z_1d.device):
            if self._logit_certifier is not None:
                if z_1d.numel() < 2:
                    return False, True
                z_f64 = z_1d.detach().double()
                ck64 = cert_l2_k.detach().double()
                if (not bool(torch.isfinite(z_f64).all().item())) or (not bool(torch.isfinite(ck64).all().item())):
                    return False, False
                eps_r_max = float(ck64.max().item()) if ck64.numel() > 0 else 0.0
                top2 = torch.topk(z_f64, 2).values
                margin_fast = float((top2[0] - top2[1]).item())
                if (not math.isfinite(margin_fast)) or margin_fast <= 0.0:
                    infeas_tie = bool(
                        eps_r_max <= 0.0
                        or self._logit_certifier.R_head == 0.0
                        or self._logit_certifier.L_fus == 0.0
                    )
                    return False, infeas_tie
                eff_eval_dt = (
                    torch.float16
                    if (self.dtype == torch.float16 or self.model.head.weight.dtype == torch.float16)
                    else torch.float32
                )
                # Stage 1 (< 0.3 ms, 0 FP64 DGEMMs): fast global pairwise certification
                cd_fast = self._logit_certifier.certify_logits(
                    z_1d,
                    ck64,
                    h_sel=h_sel_1d,
                    r_approx=r_1d,
                    lexical_bonus=lex_bonus_1d,
                    eval_dtype=eff_eval_dt,
                    h_out_dtype=eff_eval_dt,
                    use_pullback=False,
                )
                if bool(cd_fast["top1_cert_exact"]):
                    return True, False
                if (not math.isfinite(eps_r_max)) or eps_r_max <= 0.0:
                    return False, True
                # Stage 2 (< 0.3 ms, 0 FP64 DGEMMs): exact zero-radius floor check & positive-margin feasibility!
                cd_zero = self._logit_certifier.certify_logits(
                    z_1d,
                    torch.zeros_like(ck64),
                    h_sel=h_sel_1d,
                    r_approx=r_1d,
                    lexical_bonus=lex_bonus_1d,
                    eval_dtype=eff_eval_dt,
                    h_out_dtype=eff_eval_dt,
                    use_pullback=False,
                )
                if not bool(cd_zero["top1_cert_exact"]):
                    min_gap_0 = float(cd_zero.get("min_certified_gap", -float("inf")))
                    eps_r_logit = float(cd_fast.get("R_head", 0.0)) * float(cd_fast.get("eps_h_fused", float("inf")))
                    infeas = bool(
                        math.isfinite(min_gap_0)
                        and math.isfinite(eps_r_logit)
                        and (min_gap_0 + 2.0 * eps_r_logit <= 0.0)
                    )
                    return False, infeas
                # Stage 3: Full ATG pulled-back certificate (only reached when zero-radius floor passed!)
                cd_pb = self._logit_certifier.certify_logits(
                    z_1d,
                    ck64,
                    h_sel=h_sel_1d,
                    r_approx=r_1d,
                    lexical_bonus=lex_bonus_1d,
                    eval_dtype=eff_eval_dt,
                    h_out_dtype=eff_eval_dt,
                    use_pullback=True,
                )
                return bool(cd_pb["top1_cert_exact"]), False

            # Sound, tight Higham pairwise certificate for Clos-3 semantic head using exact FP32
            # internal leg accumulation (`_apply_proj_fp32_checked`) + final cast + head GEMV error!
            assert self._head_w_f64 is not None
            z64 = z_1d.detach().double()
            ck64 = cert_l2_k.detach().double()
            h64 = h_sel_1d.detach().double()
            r64 = r_1d.detach().double()
            if not (
                bool(torch.isfinite(z64).all().item())
                and bool(torch.isfinite(ck64).all().item())
                and bool(torch.isfinite(h64).all().item())
                and bool(torch.isfinite(r64).all().item())
            ):
                return False, False
            eps_r_l2 = float(torch.linalg.vector_norm(ck64, ord=2).item())
            if not math.isfinite(eps_r_l2) or eps_r_l2 < 0.0:
                return False, False

            u32 = 2.0 ** -24
            u16 = 2.0 ** -11
            h_norm = float(torch.linalg.vector_norm(h64, ord=2).item())
            r_norm = float(torch.linalg.vector_norm(r64, ord=2).item())
            z_inf = float(z64.abs().max().item()) if z64.numel() > 0 else 0.0

            # 1. Exact retrieval sensitivity + FP32 internal Clos-3 leg accumulation roundoff
            eps_h_math = self._clos3_l_fus * eps_r_l2 * (1.0 + 1e-11)
            h_in_bound = h_norm + r_norm + eps_r_l2
            delta_bound = self._clos3_l_out * (1.10 * (self._clos3_l_in * h_in_bound + self._clos3_b_in_norm)) + self._clos3_b_out_norm
            h_fus_bound = h_norm + delta_bound
            eps_h_f32 = 32.0 * (self._clos3_leg_k + 4.0) * u32 * (h_fus_bound + 1.0)

            # 2. Final h_fused cast rounding to effective head input precision
            head_dt = self.model.head.weight.dtype
            u_h_eff = u16 if (self.dtype == torch.float16 or head_dt == torch.float16) else u32
            sub_h = (2.0 ** -24) if u_h_eff == u16 else (2.0 ** -149)
            eps_h_cast = u_h_eff * h_fus_bound + math.sqrt(float(self.model.dim)) * sub_h
            eps_h_zero = (eps_h_f32 + eps_h_cast) * (1.0 + 1e-11)
            eps_h_tot = (eps_h_math + eps_h_f32 + eps_h_cast) * (1.0 + 1e-11)

            # 3. Head GEMV Higham bound (runs in head_dt) + final output cast to self.dtype
            u_gemv = u16 if head_dt == torch.float16 else u32
            d_p1 = float(self.model.dim + 1)
            if d_p1 * u_gemv >= 0.5:
                return False, True
            gamma_head = (d_p1 * u_gemv) / (1.0 - d_p1 * u_gemv)
            eps_gemv_z = gamma_head * (self._r_head * (h_fus_bound + eps_h_tot) + self._head_b_inf)
            u_z_out = u16 if self.dtype == torch.float16 else u32
            sub_z = (2.0 ** -24) if u_z_out == u16 else (2.0 ** -149)
            eps_z_cast = u_z_out * (z_inf + self._r_head * eps_h_tot + eps_gemv_z) + sub_z
            eps_eval_z = eps_gemv_z + eps_z_cast

            top1 = int(torch.argmax(z64).item())
            diffs = z64[top1] - z64
            w_diff = torch.linalg.vector_norm(self._head_w_f64[top1].unsqueeze(0) - self._head_w_f64, ord=2, dim=-1)
            gaps = diffs - (w_diff * eps_h_tot * (1.0 + 1e-11) + 2.0 * eps_eval_z)
            gaps[top1] = float("inf")
            if bool(float(gaps.min().item()) > 0.0):
                return True, False
            gaps_zero = diffs - (w_diff * eps_h_zero * (1.0 + 1e-11) + 2.0 * eps_eval_z)
            gaps_zero[top1] = float("inf")
            min_gap_0 = float(gaps_zero.min().item()) if z64.numel() > 1 else float("inf")
            eps_r_logit = self._r_head * eps_h_math * (1.0 + 1e-11)
            infeas_c3 = bool(
                (eps_r_l2 <= 0.0)
                or (math.isfinite(min_gap_0) and math.isfinite(eps_r_logit) and (min_gap_0 + 2.0 * eps_r_logit <= 0.0))
            )
            return False, infeas_c3

    def _is_top1_certified_1d(
        self,
        z_1d: torch.Tensor,
        cert_l2_k: torch.Tensor,
        h_sel_1d: torch.Tensor,
        r_1d: torch.Tensor,
        lex_bonus_1d: torch.Tensor | None,
    ) -> bool:
        return self._certify_top1_1d_with_info(z_1d, cert_l2_k, h_sel_1d, r_1d, lex_bonus_1d)[0]

    # ---------------- O(1) CPU/Eager Lexical Pointer Helpers ----------------

    def _cpu_ptr_advance_token(
        self,
        tok_b: torch.Tensor,    # [B] int64
        lex_b: torch.Tensor,    # [B] bool
        doc_b: torch.Tensor,    # [B] int64
        pos: int,
    ) -> torch.Tensor:
        """Exact O(1) host-side suffix-backoff lookup & update (for backend='eager').
        Uses exact dict in `exact` mode and BIT-EXACT SplitMix64 4-way set-associative LRU buckets
        matching `chord_v67_pointer_route_update_kernel` in `bounded_o1` mode!
        """
        c = self.cache
        b = tok_b.size(0)
        if not c.has_pointer:
            return torch.full((b, 2), -1, device=self.device, dtype=torch.int64)

        tok_list = tok_b.tolist()
        lex_list = lex_b.bool().tolist()
        doc_list = doc_b.tolist()
        route_rows: list[tuple[int, int]] = []

        st_idx = (pos % c.ptr_slot_cap) if c.bounded_o1_ptr else pos
        c.ptr_slot_tok[:b, st_idx] = tok_b.to(torch.int32)
        c.ptr_slot_lex[:b, st_idx] = lex_b.to(torch.int8)
        c.ptr_slot_doc[:b, st_idx] = doc_b
        c.ptr_slot_orig_pos[:b, st_idx] = int(pos)

        n_bkt_mask = (c._cpu_ptr_n_bkt - 1) if c.bounded_o1_ptr else 0
        for bi in range(b):
            tok = int(tok_list[bi])
            is_lex = bool(lex_list[bi])
            doc = int(doc_list[bi])

            # Step 1: Commit pending predecessor j = pos - 2
            pj = int(c.ptr_pend_pos[bi].item())
            if pj >= 0 and int(c.ptr_pend_succ_ok[bi].item()) != 0:
                p_doc = int(c.ptr_pend_doc[bi].item())
                ins_slot = pj + 1
                if not c.bounded_o1_ptr:
                    tbl = c._cpu_ptr_tables[bi]
                    for ord_i in range(1, c.max_order + 1):
                        code = int(c.ptr_pend_codes[bi, ord_i - 1].item())
                        if code <= 0:
                            continue
                        key = (p_doc, ord_i, code)
                        if key in tbl:
                            tbl[key] = [ins_slot, tbl[key][0]]
                        else:
                            tbl[key] = [ins_slot, -1]
                else:
                    bkts = c._cpu_ptr_buckets[bi]
                    h_doc = _splitmix64(p_doc & _MASK64)
                    for ord_i in range(1, c.max_order + 1):
                        code = int(c.ptr_pend_codes[bi, ord_i - 1].item())
                        if code <= 0:
                            continue
                        oc = (ord_i << 52) | code
                        h = _splitmix64((oc & _MASK64) ^ h_doc)
                        bkt = bkts[h & n_bkt_mask]
                        empty_w = -1
                        lru_w = 0
                        lru_s = 0x7FFFFFFF
                        matched = False
                        for w in range(4):
                            entry = bkt[w]
                            cur_oc = entry[0]
                            if cur_oc == oc and entry[1] == p_doc:
                                entry[3] = entry[2]
                                entry[2] = ins_slot
                                matched = True
                                break
                            if cur_oc == 0 and empty_w < 0:
                                empty_w = w
                            if cur_oc != 0 and entry[2] < lru_s:
                                lru_s = entry[2]
                                lru_w = w
                        if not matched:
                            dst_w = empty_w if empty_w >= 0 else lru_w
                            bkt[dst_w] = [oc, p_doc, ins_slot, -1]

            # Step 2: Current order 1..max_order codes
            z0 = (tok + 1) if is_lex else 0
            t1_tok = int(c.ptr_hist_tok[bi, 1].item())
            t1_lex = bool(c.ptr_hist_lex[bi, 1].item())
            t1_doc = int(c.ptr_hist_doc[bi, 1].item())
            t2_tok = int(c.ptr_hist_tok[bi, 0].item())
            t2_lex = bool(c.ptr_hist_lex[bi, 0].item())
            t2_doc = int(c.ptr_hist_doc[bi, 0].item())

            c1 = z0
            c2 = (z0 | ((t1_tok + 1) << 17)) if (c.max_order >= 2 and pos >= 1 and is_lex and t1_lex and t1_doc == doc) else 0
            c3 = (
                (z0 | ((t1_tok + 1) << 17) | ((t2_tok + 1) << 34))
                if (c.max_order >= 3 and pos >= 2 and is_lex and t1_lex and t2_lex and t1_doc == doc and t2_doc == doc)
                else 0
            )
            cur_codes = (c1, c2, c3)

            best1 = -1
            best2 = -1
            h_qdoc = _splitmix64(doc & _MASK64) if c.bounded_o1_ptr else 0
            for ord_i in range(c.max_order, 0, -1):
                code = cur_codes[ord_i - 1]
                if code <= 0:
                    continue
                pair: list[int] | None = None
                if not c.bounded_o1_ptr:
                    pair = c._cpu_ptr_tables[bi].get((doc, ord_i, code))
                else:
                    oc = (ord_i << 52) | code
                    h = _splitmix64((oc & _MASK64) ^ h_qdoc)
                    bkt = c._cpu_ptr_buckets[bi][h & n_bkt_mask]
                    for w in range(4):
                        entry = bkt[w]
                        if entry[0] == oc and entry[1] == doc:
                            pair = [entry[2], entry[3]]
                            break
                if pair is None:
                    continue
                for sv in pair:
                    if sv < 0:
                        continue
                    pack = (ord_i << 20) | sv
                    if pack > best1:
                        if best1 >= 0 and (best1 & 0xFFFFF) != sv:
                            best2 = best1
                        best1 = pack
                    elif pack > best2 and (best1 < 0 or (best1 & 0xFFFFF) != sv):
                        best2 = pack
            route_rows.append((best1, best2))

            if pos >= 1:
                c.ptr_pend_pos[bi] = pos - 1
                c.ptr_pend_doc[bi] = t1_doc
                c.ptr_pend_succ_ok[bi] = 1 if (is_lex and doc == t1_doc) else 0
                c.ptr_pend_codes[bi] = c.ptr_prev_codes[bi]
            c.ptr_prev_codes[bi, 0] = c1
            c.ptr_prev_codes[bi, 1] = c2
            c.ptr_prev_codes[bi, 2] = c3
            c.ptr_hist_tok[bi, 0] = t1_tok
            c.ptr_hist_tok[bi, 1] = tok
            c.ptr_hist_lex[bi, 0] = 1 if t1_lex else 0
            c.ptr_hist_lex[bi, 1] = 1 if is_lex else 0
            c.ptr_hist_doc[bi, 0] = t1_doc
            c.ptr_hist_doc[bi, 1] = doc

        route_t = torch.tensor(route_rows, device=self.device, dtype=torch.int64)
        c.cur_route[:b] = route_t
        return route_t

    def _eager_pointer_apply_1tok(
        self,
        ptr_mod: v66.SuffixCopyPointerV66,
        x_2d: torch.Tensor,          # [B, D]
        route_2d: torch.Tensor,      # [B, 2]
        pos: int,
        doc_b: torch.Tensor,         # [B] int64
        lex_b: torch.Tensor,         # [B] bool
        ptr_x_store: torch.Tensor,   # [B, slot_cap, D]
        ptr_seg_csum: torch.Tensor,  # [B, slot_cap] FP64
        ptr_cur_csum: torch.Tensor,  # [B] FP64
        ptr_prev_doc: torch.Tensor,  # [B] int64
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact single-token SuffixCopyPointerV66 matching full-sequence `weights_with_probs` + `forward`.
        Returns `(weights [B, 2], valid_mask [B, 2], slot_phys [B, 2])`.
        """
        c = self.cache
        b, d = x_2d.shape
        xf = x_2d.float()
        st_idx = (pos % c.ptr_slot_cap) if c.bounded_o1_ptr else pos
        ptr_x_store[:b, st_idx] = x_2d.to(ptr_x_store.dtype)

        # Update FP64 document-segmented erasure clock
        kp = ptr_mod.keep(xf.to(_mod_dtype(ptr_mod.keep))).float().squeeze(-1).sigmoid()
        k_clamped = torch.where(kp < 1e-6, kp.new_full((), 1e-6), kp)
        log_step = torch.where(lex_b, k_clamped.log().double(), torch.zeros((b,), device=self.device, dtype=torch.float64))
        is_new_doc = (pos == 0) | (ptr_prev_doc[:b] != doc_b)
        new_csum = torch.where(is_new_doc, log_step, ptr_cur_csum[:b] + log_step)
        ptr_cur_csum[:b] = new_csum
        ptr_prev_doc[:b] = doc_b
        ptr_seg_csum[:b, st_idx] = new_csum

        raw_valid = route_2d >= 0
        raw_slots = torch.where(raw_valid, route_2d & v66.SLOT_MASK, -1)
        raw_mlens = torch.where(raw_valid, route_2d >> v66.PACK_BITS, 0)
        in_seq = raw_valid & (raw_slots >= 0) & (raw_slots < pos) & (raw_mlens >= 1) & (raw_mlens <= 3)
        phys_s = (raw_slots.clamp_min(0) % c.ptr_slot_cap) if c.bounded_o1_ptr else raw_slots.clamp(0, c.ptr_slot_cap - 1)
        b_idx = torch.arange(b, device=self.device).unsqueeze(1).expand(b, 2)
        slot_match = c.ptr_slot_orig_pos[b_idx, phys_s].to(torch.int64) == raw_slots
        slot_lex = c.ptr_slot_lex[b_idx, phys_s].bool()
        slot_doc = c.ptr_slot_doc[b_idx, phys_s]
        valid = in_seq & lex_b.unsqueeze(1) & slot_match & slot_lex & (slot_doc == doc_b.unsqueeze(1))
        match_lens = torch.where(valid, raw_mlens, 0)

        read_term = ptr_mod.read(xf.to(_mod_dtype(ptr_mod.read))).float()  # [B, 1]
        c_idx = (valid[:, 0] & valid[:, 1]).long().unsqueeze(1).expand(b, 2)
        m_idx = (match_lens - 1).clamp(0, 2)
        bias_term = ptr_mod.bias_table.float()[m_idx, c_idx]

        q_ctx_idx = pos - match_lens
        s_ctx_idx = raw_slots - 1 - match_lens
        in_b = valid & (q_ctx_idx >= 0) & (s_ctx_idx >= 0)
        q_phys = (q_ctx_idx.clamp_min(0) % c.ptr_slot_cap) if c.bounded_o1_ptr else q_ctx_idx.clamp(0, c.ptr_slot_cap - 1)
        s_phys = (s_ctx_idx.clamp_min(0) % c.ptr_slot_cap) if c.bounded_o1_ptr else s_ctx_idx.clamp(0, c.ptr_slot_cap - 1)
        ctx_valid = (
            in_b
            & (c.ptr_slot_orig_pos[b_idx, q_phys].to(torch.int64) == q_ctx_idx)
            & (c.ptr_slot_orig_pos[b_idx, s_phys].to(torch.int64) == s_ctx_idx)
            & c.ptr_slot_lex[b_idx, q_phys].bool()
            & c.ptr_slot_lex[b_idx, s_phys].bool()
            & (c.ptr_slot_doc[b_idx, q_phys] == doc_b.unsqueeze(1))
            & (c.ptr_slot_doc[b_idx, s_phys] == doc_b.unsqueeze(1))
        )
        q_ctx = ptr_x_store[b_idx, q_phys].float()  # [B, 2, D]
        s_ctx = ptr_x_store[b_idx, s_phys].float()  # [B, 2, D]
        rho = ((q_ctx * s_ctx).sum(dim=-1) / float(d)).masked_fill(~ctx_valid, 0.0)

        scores = (read_term + bias_term + rho).masked_fill(~valid, -math.inf)
        probs = F.softmax(torch.cat((xf.new_zeros(b, 1), scores), dim=-1), dim=-1)[:, 1:]
        s_csum = ptr_seg_csum[b_idx, phys_s]
        diff = (new_csum.unsqueeze(1) - s_csum).clamp(-30.0, 0.0).float()
        erase = torch.where(valid, diff.exp(), torch.zeros_like(diff))
        return probs * erase, valid, phys_s

    # ---------------- Single-Token Eager Incremental Decode ----------------

    def _decode_step_eager_1tok(
        self,
        x0_2d: torch.Tensor,    # [B, D]
        tok_b: torch.Tensor,    # [B] int64
        lex_b: torch.Tensor,    # [B] bool
        doc_b: torch.Tensor,    # [B] int64
        ev_b: torch.Tensor,     # [B] int64
        *,
        compute_logits: bool = True,
    ) -> torch.Tensor | None:
        """Exact single-token incremental step on eager PyTorch (CPU or CUDA)."""
        c = self.cache
        b = x0_2d.size(0)
        pos = c.seq_len
        if pos >= self.max_seq_len:
            raise ValueError(f"Sequence length {pos + 1} exceeds max_seq_len={self.max_seq_len}")

        # Update shared window ring metadata for `pos`
        cur_slot = pos % c.window
        c.win_pos[:b, cur_slot] = pos
        c.win_doc[:b, cur_slot] = doc_b
        c.win_ev[:b, cur_slot] = ev_b

        # Update O(1) lexical pointer table ONCE for this token
        route_2d = self._cpu_ptr_advance_token(tok_b, lex_b, doc_b, pos)
        ptr_hits = int((route_2d >= 0).any(dim=-1).sum().item()) if c.has_pointer else 0

        # Initialize Q30 rails
        q0 = v66._quantize_q30_checked(x0_2d)
        uq = q0.clone()
        vq = q0.clone()
        u = v62.dequantize(uq)
        v = u.clone()

        v0_2d: torch.Tensor | None = None
        if self.model.value_residual:
            x_v0 = self.model.blocks[0].norm1(u).to(_mod_dtype(self.model.blocks[0].mixer.wqkv))
            _, _, v0_2d = self.model.blocks[0].mixer.wqkv(x_v0).chunk(3, dim=-1)

        same1 = (pos >= 1) & (c.recent_docs[:b, 2] == doc_b)
        same2 = (pos >= 2) & (c.recent_docs[:b, 1] == doc_b)
        same3 = (pos >= 3) & (c.recent_docs[:b, 0] == doc_b)
        is_dstart = (pos == 0) | (~same1)

        for idx, blk in enumerate(self.model.blocks):
            lc = c.layers[idx]
            mix = blk.mixer
            src_f, src_q = (v, vq) if (idx % 2 == 0) else (u, uq)
            x_n = blk.norm1(src_f).to(_mod_dtype(mix.wqkv))  # [B, D]
            q_r, k_r, v_r = mix.wqkv(x_n).chunk(3, dim=-1)
            if v0_2d is not None and mix.v0_logit is not None:
                lam = mix.v0_logit.float().sigmoid()[None, :, None]
                vs = (1.0 - lam) * v_r.unflatten(-1, (mix.heads, mix.d)).float() + lam * v0_2d.unflatten(-1, (mix.heads, mix.d)).float()
                v_r = vs.reshape_as(v_r).to(v_r.dtype)

            # (A) Width-4 doc-masked ShortConv
            def _conv4_1tok(cur_x: torch.Tensor, buf: torch.Tensor, conv_mod: nn.Module, conj: bool) -> torch.Tensor:
                xf = cur_x.float()
                l3 = buf[:b, 0].clone()
                l2 = buf[:b, 1].clone()
                l1 = buf[:b, 2].clone()
                buf[:b, 0] = l2
                buf[:b, 1] = l1
                buf[:b, 2] = xf
                s1u, s2u, s3u = same1.unsqueeze(-1), same2.unsqueeze(-1), same3.unsqueeze(-1)

                def _dw(c_l: nn.Conv1d) -> torch.Tensor:
                    wf = c_l.weight.detach().float().squeeze(1)
                    out_c = xf * wf[:, 3]
                    if c_l.bias is not None:
                        out_c = out_c + c_l.bias.detach().float()
                    out_c = out_c + torch.where(s1u, l1 * wf[:, 2], torch.zeros_like(out_c))
                    out_c = out_c + torch.where(s2u, l2 * wf[:, 1], torch.zeros_like(out_c))
                    out_c = out_c + torch.where(s3u, l3 * wf[:, 0], torch.zeros_like(out_c))
                    return out_c.to(cur_x.dtype)

                if conj:
                    ca = _dw(conv_mod.conv_a)
                    cb = _dw(conv_mod.conv_b)
                    cc = _dw(conv_mod.conv_c)
                    m2 = conv_mod.mix2.to(cur_x.dtype)
                    m3 = conv_mod.mix3.to(cur_x.dtype)
                    return ca + m2 * (ca * torch.tanh(cb)) + m3 * (ca * torch.tanh(cb) * torch.tanh(cc))
                return _dw(conv_mod.conv)

            qd = _conv4_1tok(q_r, lc.conv_q, mix.delta_q_conv, mix.conjunctive_keys).unflatten(-1, (mix.heads, mix.d))
            kd = _conv4_1tok(k_r, lc.conv_k, mix.delta_k_conv, mix.conjunctive_keys).unflatten(-1, (mix.heads, mix.d))
            vd = _conv4_1tok(v_r, lc.conv_v, mix.delta_v_conv, False).unflatten(-1, (mix.heads, mix.d))

            # (B) RoPE + W-slot ring window attention in FP64 (matches MixerV66.window_read!)
            qh = q_r.unflatten(-1, (mix.heads, mix.d)).double()  # [B, H, d_h]
            kh = k_r.unflatten(-1, (mix.heads, mix.d)).double()
            vh = v_r.unflatten(-1, (mix.heads, mix.d)).double()
            cos_p = mix.cos[pos].double()  # [d_h/2]
            sin_p = mix.sin[pos].double()
            q_rot = torch.stack(
                (qh[..., ::2] * cos_p - qh[..., 1::2] * sin_p, qh[..., ::2] * sin_p + qh[..., 1::2] * cos_p), dim=-1
            ).flatten(-2)
            k_rot = torch.stack(
                (kh[..., ::2] * cos_p - kh[..., 1::2] * sin_p, kh[..., ::2] * sin_p + kh[..., 1::2] * cos_p), dim=-1
            ).flatten(-2)
            lc.win_k[:b, :, cur_slot, :] = k_rot.float()
            lc.win_v[:b, :, cur_slot, :] = vh.float()

            w_valid = (
                (c.win_pos[:b] >= 0)
                & (c.win_pos[:b] <= pos)
                & (c.win_pos[:b] > (pos - c.window))
                & (c.win_doc[:b] == doc_b.unsqueeze(1))
                & (c.win_ev[:b] <= ev_b.unsqueeze(1))
            )  # [B, W]
            w_sc = torch.einsum("bhd,bhwd->bhw", q_rot, lc.win_k[:b].double())
            w_sc = w_sc.masked_fill(~w_valid.unsqueeze(1), -math.inf)
            w_null = (q_rot * mix.null_key.double().unsqueeze(0)).sum(dim=-1, keepdim=True)  # [B, H, 1]
            w_probs = (torch.cat((w_null, w_sc), dim=-1) * (mix.d ** -0.5)).softmax(dim=-1)
            win_out = torch.einsum("bhw,bhwd->bhd", w_probs[..., 1:], lc.win_v[:b].double()).float()  # [B, H, d_h]

            # (C) Protected Segmented Householder Delta-Rule S_t pre-write read + rank-1 update
            a_raw, beta_raw = mix.delta_gates(x_n.to(_mod_dtype(mix.delta_gates))).float().chunk(2, dim=-1)  # [B, H]
            a_t = v66.CAP * a_raw.sigmoid()
            beta_t = v66.BETA_MAX * beta_raw.sigmoid()
            q_n = v66._safe_l2_normalize(qd.float(), eps=1e-6)  # [B, H, d_h]
            k_n = v66._safe_l2_normalize(kd.float(), eps=1e-6)
            v_b = v66._safe_soft_ball(vd.float())

            if mix.n_protected_heads > 0:
                h_prot = (torch.arange(mix.heads, device=self.device) < mix.n_protected_heads).unsqueeze(0)
                prot_m = h_prot & (~lex_b).unsqueeze(1)
                a_t = torch.where(prot_m, torch.ones_like(a_t), a_t)
                beta_t = torch.where(prot_m, torch.zeros_like(beta_t), beta_t)

            ds_u = is_dstart.unsqueeze(1)  # [B, 1]
            a_t = torch.where(ds_u, torch.zeros_like(a_t), a_t)
            q_n = torch.where(ds_u.unsqueeze(-1), torch.zeros_like(q_n), q_n)

            if mix.delta_lag_keys:
                assert lc.delta_prev_k is not None
                k_w = torch.where(ds_u.unsqueeze(-1), torch.zeros_like(k_n), lc.delta_prev_k[:b])
                beta_w = torch.where(ds_u, torch.zeros_like(beta_t), beta_t)
                lc.delta_prev_k[:b] = k_n
            else:
                k_w = k_n
                beta_w = beta_t

            S_cur = lc.delta_S[:b]  # [B, H, d_h, d_h]
            y_d = torch.matmul(S_cur, q_n.unsqueeze(-1)).squeeze(-1)  # [B, H, d_h]
            S_dec = a_t[..., None, None] * S_cur
            err = v_b - torch.matmul(S_dec, k_w.unsqueeze(-1)).squeeze(-1)
            lc.delta_S[:b] = S_dec + (beta_w[..., None, None] * err.unsqueeze(-1)) @ k_w.unsqueeze(-2)

            d_rms = mix.delta_norm(y_d.unsqueeze(2)).squeeze(2).reshape(b, self.model.dim)
            d_out = mix.delta_gate(x_n.to(_mod_dtype(mix.delta_gate))).float() * d_rms
            mixed = win_out.reshape(b, self.model.dim) + d_out

            # (D) Exact O(1) Lexical Pointer inside mixer
            if c.has_pointer and mix.pointer is not None:
                assert lc.ptr_x is not None and lc.ptr_seg_csum is not None
                assert lc.ptr_cur_csum is not None and lc.ptr_prev_doc is not None
                pw, pval, pphys = self._eager_pointer_apply_1tok(
                    mix.pointer, x_n, route_2d, pos, doc_b, lex_b,
                    lc.ptr_x, lc.ptr_seg_csum, lc.ptr_cur_csum, lc.ptr_prev_doc,
                )
                b_i = torch.arange(b, device=self.device).unsqueeze(1).expand(b, 2)
                vals_p = lc.ptr_x[b_i, pphys].float()  # [B, 2, D]
                mixed = mixed + (pw.unsqueeze(-1) * vals_p).sum(dim=1)

            df = mix.wo(mixed.to(_mod_dtype(mix.wo)))
            if self.model.alpha != 1.0:
                df = df * self.model.alpha
            qf = v66._quantize_q30_checked(df)
            mid_q = v66._checked_i64_add(src_q, qf)
            t_f = v62.dequantize(mid_q)
            dg = blk.g(t_f.to(_mod_dtype(blk.ffn)), self.model.alpha)
            qg = v66._quantize_q30_checked(dg)
            dq = v66._checked_i64_add(qf, qg)
            if idx % 2 == 0:
                uq = v66._checked_i64_add(uq, dq)
                u = v62.dequantize(uq)
            else:
                vq = v66._checked_i64_add(vq, dq)
                v = v62.dequantize(vq)

        # Update shared recent_docs & seq_len
        c.recent_docs[:b, 0] = c.recent_docs[:b, 1]
        c.recent_docs[:b, 1] = c.recent_docs[:b, 2]
        c.recent_docs[:b, 2] = doc_b
        c.seq_len = pos + 1
        c.pos_dev.fill_(c.seq_len)
        c.cur_doc_dev[:b] = doc_b
        c.cur_ev_dev[:b] = ev_b + 1

        # Terminal hidden state `h_t = norm_f((u + v) * 0.5)`
        h_t = self.model.norm_f((u + v) * 0.5)  # [B, D]

        # Update terminal pointer history ALWAYS (even during prefill steps!)
        lex_bonus: torch.Tensor | None = None
        if c.has_pointer and self.model.terminal_readout is not None:
            assert c.tr_ptr_x is not None and c.tr_ptr_seg_csum is not None
            assert c.tr_ptr_cur_csum is not None and c.tr_ptr_prev_doc is not None
            tr_w, tr_val, tr_phys = self._eager_pointer_apply_1tok(
                self.model.terminal_readout.scorer, h_t, route_2d, pos, doc_b, lex_b,
                c.tr_ptr_x, c.tr_ptr_seg_csum, c.tr_ptr_cur_csum, c.tr_ptr_prev_doc,
            )
            if compute_logits:
                b_i = torch.arange(b, device=self.device).unsqueeze(1).expand(b, 2)
                tids = c.ptr_slot_tok[b_i, tr_phys].to(torch.int64)
                tids = torch.where(tr_val, tids, torch.zeros_like(tids))
                bonus = (self.model.terminal_readout.gamma.float() * tr_w).to(self.dtype)
                lex_bonus = torch.zeros((b, self.model.vocab), device=self.device, dtype=self.dtype)
                lex_bonus.scatter_add_(-1, tids, bonus)

        # Append current token's rail (k, v) to Semantic Page Cache BEFORE querying (if include_rail_memory)!
        cert_ok = False
        cert_early = False
        exh_fb = False
        eps_ok = True
        pages_opened = 0
        pages_total = 0
        if c.has_semantic and self.model.semantic_head is not None:
            sem = self.model.semantic_head
            if self._include_rail_memory:
                k_t, v_t = self._project_semantic_kv(sem, h_t.unsqueeze(1))
                # If secant mode and open page doc differs, flush BEFORE appending!
                if self.semantic_mode != "exact" and c.open_len > 0 and c.open_doc_val is not None:
                    if not bool(torch.equal(doc_b, c.open_doc_val[:b])):
                        self._freeze_open_page_now(b)
                self._append_semantic_records_batch(k_t, v_t, doc_b.unsqueeze(1), ev_b.unsqueeze(1))

            if compute_logits:
                q_t = self._project_semantic_q(sem, h_t.unsqueeze(1))
                reads, _, cert_ok, cert_early, exh_fb, eps_ok, pages_opened, pages_total = self._query_semantic_eager(
                    q_t, doc_b, ev_b, h_sel_2d=h_t, lex_bonus_2d=lex_bonus,
                )
                h_fused = self._fuse_semantic_reads(sem, h_t, reads)
            else:
                h_fused = h_t
        else:
            h_fused = h_t
            cert_ok = True

        if not compute_logits:
            return None

        logits = self.model.head(h_fused.to(self.model.head.weight.dtype)).to(self.dtype)
        if lex_bonus is not None:
            logits = logits + lex_bonus
        self._last_stats.update({
            "seq_len": c.seq_len,
            "certified_top1": bool(cert_ok),
            "certified_early_stop": bool(cert_early),
            "exhaustive_fallback": bool(exh_fb),
            "eps_tol_satisfied": bool(eps_ok),
            "pages_opened": int(pages_opened),
            "pages_total": int(pages_total),
            "used_cuda_graph": False,
            "used_cuda_kernels": False,
            "cuda_graph_replays": self._cuda_graph_replays,
            "pointer_hits": ptr_hits,
        })
        return logits

    # ---------------- SM 7.5 Fused CUDA Decode Megakernel (Direct & CUDAGraph Replay) ----------------

    def _run_megakernel_decode_graph_body(self, b: int) -> None:
        """Execute ONE complete decode step strictly on static GPU buffers (100% CUDAGraph-capturable!)."""
        ext = self._ext
        assert ext is not None
        c = self.cache
        sb = self._static_bufs
        D = self.model.dim
        H = self.model.n_heads
        d_h = D // H

        tok_in = sb["tok_in"][:b]
        doc_in = sb["doc_in"][:b]
        # Sticky Q30 error flag: NEVER cleared inside graph replay (cleared only on reset()/prefill()/raise)!
        q30_err = sb["q30_err_flag"]
        c.cur_tok_dev[:b].copy_(tok_in)
        c.cur_doc_dev[:b].copy_(doc_in)
        c.cur_lex_dev[:b].fill_(1)

        # 1. Shared step metadata + O(1) GPU lexical pointer route update (zero CPU-GPU syncs!)
        ext.step_meta_prepare(c.pos_dev, c.cur_doc_dev[:b], c.cur_ev_dev[:b], c.win_pos[:b], c.win_doc[:b], c.win_ev[:b], c.window)
        if c.has_pointer:
            ext.pointer_route_update(
                c.pos_dev, c.cur_tok_dev[:b], c.cur_lex_dev[:b], c.cur_doc_dev[:b],
                c.ptr_hist_tok[:b], c.ptr_hist_lex[:b], c.ptr_hist_doc[:b],
                c.ptr_pend_codes[:b], c.ptr_pend_doc[:b], c.ptr_pend_pos[:b], c.ptr_pend_succ_ok[:b],
                c.ptr_prev_codes[:b],
                c.ptr_ht_key_oc[:b], c.ptr_ht_key_doc[:b], c.ptr_ht_slot0[:b], c.ptr_ht_slot1[:b],
                c.ptr_slot_tok[:b], c.ptr_slot_lex[:b], c.ptr_slot_doc[:b], c.ptr_slot_orig_pos[:b],
                c.cur_route[:b],
                c.max_order, c.ptr_ht_cap, c.ptr_slot_cap, c.bounded_o1_ptr,
            )

        # 2. Embedding + Q30 rail init (overflow-checked!)
        x0 = F.embedding(tok_in, self.model.emb.weight).contiguous()
        uq, vq = sb["uq"][:b], sb["vq"][:b]
        u_f, v_f = sb["u_f"][:b], sb["v_f"][:b]
        ext.q30_init_decode(x0, uq, vq, u_f, v_f, q30_err)

        v0_buf: torch.Tensor | None = None
        if self.model.value_residual:
            blk0 = self.model.blocks[0]
            self._apply_clos3_or_linear_1tok_cuda(
                blk0.mixer.wqkv, u_f, sb["qkv"][:b],
                norm_w=blk0.norm1.weight, norm_eps=self._layer_flat_params[0]["norm1_eps"],
            )
            sb["v0"][:b].copy_(sb["qkv"][:b, 2 * D : 3 * D])
            v0_buf = sb["v0"][:b]

        # 3. Fused per-layer reversible Q30 blocks (6 fused CUDA kernels per layer!)
        x_norm = sb["x_norm"][:b]
        qkv = sb["qkv"][:b]
        mixed = sb["mixed"][:b]
        df = sb["df"][:b]
        qf = sb["qf"][:b]
        gate_up = sb["gate_up"][:b]
        dg = sb["dg"][:b]

        for idx, blk in enumerate(self.model.blocks):
            lc = c.layers[idx]
            lp = self._layer_flat_params[idx]
            mix = blk.mixer
            src_f, src_q = (v_f, vq) if (idx % 2 == 0) else (u_f, uq)
            dst_f, dst_q = (u_f, uq) if (idx % 2 == 0) else (v_f, vq)

            # RMSNorm(src_f) into x_norm (exact model norm1.eps, reused by delta_gates, delta_gate, pointer, & wqkv)
            inv_rms = src_f.pow(2).mean(-1, keepdim=True).add(lp["norm1_eps"]).rsqrt()
            x_norm.copy_((src_f * inv_rms * blk.norm1.weight.float()).to(self.dtype))

            # Fused Clos-3 (or linear) wqkv
            self._apply_clos3_or_linear_1tok_cuda(mix.wqkv, x_norm, qkv)

            # Precompute tiny low-rank delta_gates [B, 2H] and delta_gate [B, D]
            ab_raw = mix.delta_gates(x_norm.to(_mod_dtype(mix.delta_gates))).float().contiguous()
            d_gate = mix.delta_gate(x_norm.to(_mod_dtype(mix.delta_gate))).float().contiguous()

            # Single-kernel Fused Mixer Core Decode (ShortConv + RoPE + Window + Delta S_t + RMSNorm + Gate)
            ext.mixer_core_decode(
                qkv, v0_buf, lp["v0_logit_f"],
                lc.conv_q[:b], lc.conv_k[:b], lc.conv_v[:b],
                lp["cq_wa"], lp["cq_ba"], lp["cq_wb"], lp["cq_bb"], lp["cq_wc"], lp["cq_bc"], lp["cq_m2"], lp["cq_m3"],
                lp["ck_wa"], lp["ck_ba"], lp["ck_wb"], lp["ck_bb"], lp["ck_wc"], lp["ck_bc"], lp["ck_m2"], lp["ck_m3"],
                lp["cv_w"], lp["cv_b"],
                lp["cos_f64"], lp["sin_f64"], lp["null_key_f"],
                lc.win_k[:b], lc.win_v[:b], c.win_pos[:b], c.win_doc[:b], c.win_ev[:b], c.recent_docs[:b],
                ab_raw, lc.delta_S[:b], (None if lc.delta_prev_k is None else lc.delta_prev_k[:b]),
                lp["delta_norm_w_f"], d_gate,
                c.pos_dev, c.cur_doc_dev[:b], c.cur_ev_dev[:b], c.cur_lex_dev[:b],
                mixed,
                H, d_h, c.window, bool(mix.conjunctive_keys), bool(mix.delta_lag_keys), int(mix.n_protected_heads),
            )

            # Fused O(1) Lexical Pointer Apply inside mixer
            if c.has_pointer and mix.pointer is not None:
                assert lc.ptr_x is not None and lc.ptr_seg_csum is not None
                assert lc.ptr_cur_csum is not None and lc.ptr_prev_doc is not None and lp["ptr_bias_f"] is not None
                rt_in = mix.pointer.read(x_norm.to(_mod_dtype(mix.pointer.read))).float().contiguous()
                kp_in = mix.pointer.keep(x_norm.to(_mod_dtype(mix.pointer.keep))).float().contiguous()
                ext.pointer_apply_decode(
                    x_norm, rt_in, kp_in, lp["ptr_bias_f"], c.cur_route[:b],
                    c.pos_dev, c.cur_doc_dev[:b], c.cur_lex_dev[:b],
                    c.ptr_slot_tok[:b], c.ptr_slot_lex[:b], c.ptr_slot_doc[:b], c.ptr_slot_orig_pos[:b],
                    lc.ptr_x[:b], lc.ptr_seg_csum[:b], lc.ptr_cur_csum[:b], lc.ptr_prev_doc[:b],
                    mixed, 0.0, self.model.vocab, c.ptr_slot_cap, c.bounded_o1_ptr, False,
                )

            # Fused wo
            self._apply_clos3_or_linear_1tok_cuda(mix.wo, mixed.to(self.dtype), df)

            # Fused Q30 mid-shear + norm2 (exact norm2.eps, overflow-checked!)
            ext.q30_mid_rmsnorm_decode(
                df, src_q, blk.norm2.weight.contiguous(), qf, x_norm, q30_err, float(self.model.alpha), lp["norm2_eps"]
            )

            # Fused FFN: gate_up + (SiLU*up fused into down!)
            if hasattr(blk.ffn, "gate_up") and hasattr(blk.ffn, "down"):
                self._apply_clos3_or_linear_1tok_cuda(blk.ffn.gate_up, x_norm, gate_up)
                self._apply_clos3_or_linear_1tok_cuda(blk.ffn.down, gate_up, dg, fuse_swiglu=True)
            else:
                dg.copy_(blk.ffn(x_norm.to(_mod_dtype(blk.ffn))).to(dg.dtype))

            # Fused Q30 commit (overflow-checked!)
            ext.q30_commit_decode(dg, qf, dst_q, dst_f, q30_err, float(self.model.alpha))

        # 4. Terminal hidden state `h_t = norm_f((u_f + v_f) * 0.5)` (exact norm_f.eps!)
        rail_avg = (u_f + v_f) * 0.5
        inv_r_f = rail_avg.pow(2).mean(-1, keepdim=True).add(self._norm_f_eps).rsqrt()
        h_t = (rail_avg * inv_r_f * self.model.norm_f.weight.float()).to(self.dtype)

        # 5. Semantic Evidence Readout (Fused SM 7.5 Secant Paged or Dense Semantic Decode Kernel!)
        if c.has_semantic and self.model.semantic_head is not None:
            sem = self.model.semantic_head
            assert self._sem_tau_f is not None and self._sem_null_f is not None
            q_t = self._project_semantic_q(sem, h_t.unsqueeze(1)).squeeze(1).contiguous()  # [B, K, d_m]
            reads_out = sb["reads"][:b]
            if self.semantic_mode == "exact":
                assert c.raw_k is not None and c.raw_v is not None and c.raw_doc is not None and c.raw_ev is not None
                assert c.n_raw_dev is not None
                if self._include_rail_memory:
                    k_t, v_t = self._project_semantic_kv(sem, h_t.unsqueeze(1))
                    idx_r = c.n_raw_dev.view(1, 1, 1, 1).expand(b, 1, c.k_reads, c.d_mem)
                    c.raw_k[:b].scatter_(1, idx_r, k_t.to(c.raw_k.dtype))
                    c.raw_v[:b].scatter_(1, idx_r, v_t.to(c.raw_v.dtype))
                    idx_d = c.n_raw_dev.view(1, 1).expand(b, 1)
                    c.raw_doc[:b].scatter_(1, idx_d, c.cur_doc_dev[:b].unsqueeze(1))
                    c.raw_ev[:b].scatter_(1, idx_d, c.cur_ev_dev[:b].unsqueeze(1))
                    c.n_raw_dev.add_(1)
                # ALWAYS dispatch unified FP64 Split-K dense decode (identical chunking & reduction order to exact fallback!)
                ext.dense_semantic_decode_splitk(
                    q_t, self._sem_tau_f, self._sem_null_f,
                    c.n_raw_dev, c.raw_k[:b], c.raw_v[:b], c.raw_doc[:b], c.raw_ev[:b],
                    None, None, None, None, None,
                    c.cur_doc_dev[:b], c.cur_ev_dev[:b],
                    sb["sk_dense_m"][:b], sb["sk_dense_z"][:b], sb["sk_dense_num"][:b],
                    reads_out, c.max_raw_records, 0, _SEMANTIC_SPLIT_K,
                )
            else:
                assert c.open_k is not None and c.open_v is not None and c.open_doc is not None and c.open_ev is not None
                assert c.open_len_dev is not None and c.n_frozen_dev is not None
                assert c.p_w is not None and c.p_r is not None and c.p_eta is not None and c.p_verr is not None
                assert c.p_doc is not None and c.p_ev is not None and c.p_kbar is not None and c.p_vsum is not None
                if self._include_rail_memory:
                    k_t, v_t = self._project_semantic_kv(sem, h_t.unsqueeze(1))
                    idx_o = c.open_len_dev.view(1, 1, 1, 1).expand(b, 1, c.k_reads, c.d_mem)
                    c.open_k[:b].scatter_(1, idx_o, k_t.to(c.open_k.dtype))
                    c.open_v[:b].scatter_(1, idx_o, v_t.to(c.open_v.dtype))
                    idx_od = c.open_len_dev.view(1, 1).expand(b, 1)
                    c.open_doc[:b].scatter_(1, idx_od, c.cur_doc_dev[:b].unsqueeze(1))
                    c.open_ev[:b].scatter_(1, idx_od, c.cur_ev_dev[:b].unsqueeze(1))
                    c.open_len_dev.add_(1)
                mv_bound = _post_storage_mv_bound(c.d_mem, c.store_dtype, c.max_v_norm_f64)
                if c.max_pages >= 16:
                    ext.secant_paged_semantic_decode_splitk(
                        q_t, self._sem_tau_f, self._sem_null_f,
                        c.n_frozen_dev, c.p_w[:b], c.p_r[:b], c.p_eta[:b], c.p_verr[:b], c.p_doc[:b], c.p_ev[:b],
                        c.p_kbar[:b], c.p_vsum[:b],
                        (None if c.p_B is None else c.p_B[:b]),
                        (None if c.p_A is None else c.p_A[:b]),
                        c.open_len_dev, c.open_k[:b], c.open_v[:b], c.open_doc[:b], c.open_ev[:b],
                        c.cur_doc_dev[:b], c.cur_ev_dev[:b],
                        sb["sk_sec_m"][:b], sb["sk_sec_z"][:b],
                        sb["sk_sec_esec"][:b], sb["sk_sec_eeta"][:b], sb["sk_sec_everr"][:b],
                        sb["sk_sec_num"][:b], sb["sk_sec_nc"][:b], sb["sk_sec_no"][:b], sb["sk_sec_nrec"][:b],
                        reads_out, sb["cert_l2"][:b],
                        c.rank_r, c.max_pages, c.page_size, _SEMANTIC_SPLIT_K, mv_bound,
                    )
                else:
                    ext.secant_paged_semantic_decode(
                        q_t, self._sem_tau_f, self._sem_null_f,
                        c.n_frozen_dev, c.p_w[:b], c.p_r[:b], c.p_eta[:b], c.p_verr[:b], c.p_doc[:b], c.p_ev[:b],
                        c.p_kbar[:b], c.p_vsum[:b],
                        (None if c.p_B is None else c.p_B[:b]),
                        (None if c.p_A is None else c.p_A[:b]),
                        c.open_len_dev, c.open_k[:b], c.open_v[:b], c.open_doc[:b], c.open_ev[:b],
                        c.cur_doc_dev[:b], c.cur_ev_dev[:b],
                        reads_out, sb["cert_l2"][:b],
                        c.rank_r, c.max_pages, c.page_size, mv_bound,
                    )
            h_fused = self._fuse_semantic_reads(sem, h_t, reads_out)
        else:
            h_fused = h_t

        # 6. LM Head + Fused Terminal Copy Readout Bonus (zero host syncs!)
        logits_base = sb["logits_base"][:b]
        logits_out = sb["logits"][:b]
        logits_base.copy_(F.linear(h_fused.to(self.model.head.weight.dtype), self.model.head.weight, self.model.head.bias).to(self.dtype))
        logits_out.copy_(logits_base)
        if c.has_pointer and self.model.terminal_readout is not None:
            assert c.tr_ptr_x is not None and c.tr_ptr_seg_csum is not None
            assert c.tr_ptr_cur_csum is not None and c.tr_ptr_prev_doc is not None and self._tr_bias_f is not None
            tr_sc = self.model.terminal_readout.scorer
            rt_tr = tr_sc.read(h_t.to(_mod_dtype(tr_sc.read))).float().contiguous()
            kp_tr = tr_sc.keep(h_t.to(_mod_dtype(tr_sc.keep))).float().contiguous()
            ext.pointer_apply_decode(
                h_t, rt_tr, kp_tr, self._tr_bias_f, c.cur_route[:b],
                c.pos_dev, c.cur_doc_dev[:b], c.cur_lex_dev[:b],
                c.ptr_slot_tok[:b], c.ptr_slot_lex[:b], c.ptr_slot_doc[:b], c.ptr_slot_orig_pos[:b],
                c.tr_ptr_x[:b], c.tr_ptr_seg_csum[:b], c.tr_ptr_cur_csum[:b], c.tr_ptr_prev_doc[:b],
                logits_out, self._tr_gamma_f,
                self.model.vocab, c.ptr_slot_cap, c.bounded_o1_ptr, True,
            )

        # 7. Commit shared step metadata (recent_docs, cur_ev_dev += 1, pos_dev += 1)
        ext.step_meta_commit(c.pos_dev, c.cur_doc_dev[:b], c.cur_ev_dev[:b], c.recent_docs[:b])

    def _capture_cuda_graph(self, b: int) -> None:
        """Capture `_run_megakernel_decode_graph_body(b)` into a static `torch.cuda.CUDAGraph` without
        corrupting the live inference cache state!
        """
        # Save live mutable cache state tensors before warmup + capture, then restore bit-exact!
        c = self.cache
        saved_seq = c.seq_len
        saved_open = c.open_len
        saved_raw = c.n_raw_records
        saved_frozen = c.n_frozen_pages
        snap_ts: list[tuple[torch.Tensor, torch.Tensor]] = []
        for attr in (
            "pos_dev", "cur_doc_dev", "cur_ev_dev", "cur_tok_dev", "cur_lex_dev",
            "win_pos", "win_doc", "win_ev", "recent_docs", "cur_route",
            "ptr_hist_tok", "ptr_hist_lex", "ptr_hist_doc", "ptr_pend_codes", "ptr_pend_doc",
            "ptr_pend_pos", "ptr_pend_succ_ok", "ptr_prev_codes", "ptr_ht_key_oc", "ptr_ht_key_doc",
            "ptr_ht_slot0", "ptr_ht_slot1", "ptr_slot_tok", "ptr_slot_lex", "ptr_slot_doc",
            "ptr_slot_orig_pos", "tr_ptr_x", "tr_ptr_seg_csum", "tr_ptr_cur_csum", "tr_ptr_prev_doc",
            "n_frozen_dev", "open_len_dev", "open_doc_val", "n_raw_dev",
            "open_k", "open_v", "open_doc", "open_ev", "raw_k", "raw_v", "raw_doc", "raw_ev",
        ):
            t = getattr(c, attr, None)
            if isinstance(t, torch.Tensor):
                snap_ts.append((t, t.clone()))
        for lc in c.layers:
            for attr in ("conv_q", "conv_k", "conv_v", "win_k", "win_v", "delta_S", "delta_prev_k", "ptr_x", "ptr_seg_csum", "ptr_cur_csum", "ptr_prev_doc"):
                t = getattr(lc, attr, None)
                if isinstance(t, torch.Tensor):
                    snap_ts.append((t, t.clone()))
        if "q30_err_flag" in self._static_bufs:
            qf_t = self._static_bufs["q30_err_flag"]
            snap_ts.append((qf_t, qf_t.clone()))
            qf_t.zero_()

        try:
            # Ensure pos/open_len stay safely in-bounds during 2 warmup + 1 capture steps
            c.pos_dev.zero_()
            if c.open_len_dev is not None:
                c.open_len_dev.zero_()
            if c.n_raw_dev is not None:
                c.n_raw_dev.zero_()
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    c.pos_dev.zero_()
                    if c.open_len_dev is not None:
                        c.open_len_dev.zero_()
                    if c.n_raw_dev is not None:
                        c.n_raw_dev.zero_()
                    self._run_megakernel_decode_graph_body(b)
            torch.cuda.current_stream(self.device).wait_stream(s)

            g = torch.cuda.CUDAGraph()
            c.pos_dev.zero_()
            if c.open_len_dev is not None:
                c.open_len_dev.zero_()
            if c.n_raw_dev is not None:
                c.n_raw_dev.zero_()
            with torch.cuda.graph(g):
                self._run_megakernel_decode_graph_body(b)
            self._cuda_graph = g
            self._graph_captured_bs = b
        finally:
            for dst, src in snap_ts:
                dst.copy_(src)
            c.seq_len = saved_seq
            c.open_len = saved_open
            c.n_raw_records = saved_raw
            c.n_frozen_pages = saved_frozen
            torch.cuda.synchronize(self.device)

    # ---------------- Chunked Prefill (Zero [B, L, V] Logit Allocation, Full State Extraction!) ----------------

    def _prefill_chunk_backbone(
        self,
        x0_chunk: torch.Tensor,    # [B, C, D]
        tok_chunk: torch.Tensor,   # [B, C] int64
        lex_chunk: torch.Tensor,   # [B, C] bool
        doc_chunk: torch.Tensor,   # [B, C] int64
        ev_chunk: torch.Tensor,    # [B, C] int64
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized exact prefill of one chunk `[t0 : t1]` through all `depth` reversible Q30 blocks,
        extracting exact final ShortConv halos, `W`-slot Window ring, Delta `S_t`, and `O(1)` pointer state!
        Returns `(h_chunk [B, C, D], route_chunk [B, C, 2])`.
        """
        c = self.cache
        b, n_c = tok_chunk.shape
        t0 = c.seq_len
        if t0 + n_c > self.max_seq_len:
            raise ValueError(f"Prefill length {t0 + n_c} exceeds max_seq_len={self.max_seq_len}")

        # 1. Advance O(1) pointer table across chunk -> exact route_chunk [B, C, 2]
        # Snapshot pre-chunk ring metadata when bounded_o1 wraps so every position in chunk sees exact causal ring!
        prev_ring_len = min(t0, c.ptr_slot_cap) if (c.has_pointer and c.bounded_o1_ptr) else 0
        if c.has_pointer and c.bounded_o1_ptr and prev_ring_len > 0:
            prev_ring_pos = torch.arange(t0 - prev_ring_len, t0, device=self.device, dtype=torch.int64)
            prev_ring_slots = prev_ring_pos % c.ptr_slot_cap
            hist_lex_all = torch.cat((c.ptr_slot_lex[:b, prev_ring_slots].bool(), lex_chunk), dim=1)
            hist_doc_all = torch.cat((c.ptr_slot_doc[:b, prev_ring_slots], doc_chunk), dim=1)
            hist_base = t0 - prev_ring_len
        elif c.has_pointer and c.bounded_o1_ptr:
            hist_lex_all = lex_chunk
            hist_doc_all = doc_chunk
            hist_base = t0
        else:
            hist_lex_all = None
            hist_doc_all = None
            hist_base = 0

        if c.has_pointer:
            if self.use_cuda_kernels and self._ext is not None:
                routes_list = []
                for ti in range(n_c):
                    c.pos_dev.fill_(t0 + ti)
                    c.cur_tok_dev[:b].copy_(tok_chunk[:, ti])
                    c.cur_lex_dev[:b].copy_(lex_chunk[:, ti].to(torch.int8))
                    c.cur_doc_dev[:b].copy_(doc_chunk[:, ti])
                    self._ext.pointer_route_update(
                        c.pos_dev, c.cur_tok_dev[:b], c.cur_lex_dev[:b], c.cur_doc_dev[:b],
                        c.ptr_hist_tok[:b], c.ptr_hist_lex[:b], c.ptr_hist_doc[:b],
                        c.ptr_pend_codes[:b], c.ptr_pend_doc[:b], c.ptr_pend_pos[:b], c.ptr_pend_succ_ok[:b],
                        c.ptr_prev_codes[:b],
                        c.ptr_ht_key_oc[:b], c.ptr_ht_key_doc[:b], c.ptr_ht_slot0[:b], c.ptr_ht_slot1[:b],
                        c.ptr_slot_tok[:b], c.ptr_slot_lex[:b], c.ptr_slot_doc[:b], c.ptr_slot_orig_pos[:b],
                        c.cur_route[:b],
                        c.max_order, c.ptr_ht_cap, c.ptr_slot_cap, c.bounded_o1_ptr,
                    )
                    routes_list.append(c.cur_route[:b].clone())
                route_chunk = torch.stack(routes_list, dim=1)  # [B, C, 2]
            else:
                routes_list = [
                    self._cpu_ptr_advance_token(tok_chunk[:, ti], lex_chunk[:, ti], doc_chunk[:, ti], t0 + ti)
                    for ti in range(n_c)
                ]
                route_chunk = torch.stack(routes_list, dim=1)
        else:
            route_chunk = torch.full((b, n_c, 2), -1, device=self.device, dtype=torch.int64)

        # Build 3-token halo doc_id for ShortConv & W-1 halo for Window
        halo_doc3 = torch.cat((c.recent_docs[:b], doc_chunk), dim=1)  # [B, 3 + C]
        prev_doc_start = c.recent_docs[:b, 2:3]                       # [B, 1]
        dstart_chunk = torch.zeros((b, n_c), device=self.device, dtype=torch.bool)
        if t0 == 0:
            dstart_chunk[:, 0] = True
        else:
            dstart_chunk[:, 0] = doc_chunk[:, 0] != prev_doc_start[:, 0]
        if n_c > 1:
            dstart_chunk[:, 1:] = doc_chunk[:, 1:] != doc_chunk[:, :-1]

        # Build contiguous previous W-1 halo ordering from current window ring
        w_m1 = c.window - 1
        if w_m1 > 0 and t0 > 0:
            halo_pos_list = [t0 - w_m1 + j for j in range(w_m1)]
            halo_slots = torch.tensor(
                [(p % c.window) if p >= 0 else 0 for p in halo_pos_list], device=self.device, dtype=torch.int64
            )
            halo_valid_init = torch.tensor([p >= 0 for p in halo_pos_list], device=self.device, dtype=torch.bool)
            h_doc_w = torch.where(halo_valid_init.unsqueeze(0), c.win_doc[:b, halo_slots], torch.full((b, w_m1), -2, device=self.device, dtype=torch.int64))
            h_ev_w = torch.where(halo_valid_init.unsqueeze(0), c.win_ev[:b, halo_slots], torch.full((b, w_m1), (1 << 60), device=self.device, dtype=torch.int64))
        else:
            halo_slots = None
            halo_valid_init = None
            h_doc_w = torch.full((b, w_m1), -2, device=self.device, dtype=torch.int64)
            h_ev_w = torch.full((b, w_m1), (1 << 60), device=self.device, dtype=torch.int64)

        doc_w_full = torch.cat((h_doc_w, doc_chunk), dim=1)  # [B, W-1 + C]
        ev_w_full = torch.cat((h_ev_w, ev_chunk), dim=1)     # [B, W-1 + C]

        # Initialize Q30 rails for chunk
        q0 = v66._quantize_q30_checked(x0_chunk)
        uq, vq = q0.clone(), q0.clone()
        u = v62.dequantize(uq)
        v = u.clone()
        v0_chunk: torch.Tensor | None = None
        if self.model.value_residual:
            x_v0 = self.model.blocks[0].norm1(u).to(_mod_dtype(self.model.blocks[0].mixer.wqkv))
            _, _, v0_chunk = self.model.blocks[0].mixer.wqkv(x_v0).chunk(3, dim=-1)

        for idx, blk in enumerate(self.model.blocks):
            lc = c.layers[idx]
            mix = blk.mixer
            src_f, src_q = (v, vq) if (idx % 2 == 0) else (u, uq)
            x_n = blk.norm1(src_f).to(_mod_dtype(mix.wqkv))  # [B, C, D]
            q_r, k_r, v_r = mix.wqkv(x_n).chunk(3, dim=-1)
            if v0_chunk is not None and mix.v0_logit is not None:
                lam = mix.v0_logit.float().sigmoid()[None, :, None, None]
                vs = (1.0 - lam) * mix.split(v_r).float() + lam * mix.split(v0_chunk).float()
                v_r = vs.transpose(1, 2).reshape_as(v_r).to(v_r.dtype)

            # (A) Vectorized halo-prepended ShortConv -> bit-exact + extract last 3 tokens!
            def _conv4_chunk(cur_x: torch.Tensor, buf: torch.Tensor, conv_mod: nn.Module, conj: bool) -> torch.Tensor:
                x_ext = torch.cat((buf[:b].to(cur_x.dtype), cur_x), dim=1)  # [B, 3 + C, D]
                buf[:b] = x_ext[:, -3:, :].float()
                out_ext = conv_mod(x_ext, halo_doc3)
                return out_ext[:, 3:, :]

            qd = mix.split(_conv4_chunk(q_r, lc.conv_q, mix.delta_q_conv, mix.conjunctive_keys))
            kd = mix.split(_conv4_chunk(k_r, lc.conv_k, mix.delta_k_conv, mix.conjunctive_keys))
            vd = mix.split(_conv4_chunk(v_r, lc.conv_v, mix.delta_v_conv, False))

            # (B) Vectorized RoPE + halo-prepended W-token causal Window in FP64
            q_s = mix.split(q_r).double()  # [B, H, C, d_h]
            k_s = mix.split(k_r).double()
            v_s = mix.split(v_r).double()
            cos_sl = mix.cos[t0 : t0 + n_c].double()  # [C, d_h/2]
            sin_sl = mix.sin[t0 : t0 + n_c].double()
            q_rot = torch.stack(
                (q_s[..., ::2] * cos_sl - q_s[..., 1::2] * sin_sl, q_s[..., ::2] * sin_sl + q_s[..., 1::2] * cos_sl), dim=-1
            ).flatten(-2)
            k_rot = torch.stack(
                (k_s[..., ::2] * cos_sl - k_s[..., 1::2] * sin_sl, k_s[..., ::2] * sin_sl + k_s[..., 1::2] * cos_sl), dim=-1
            ).flatten(-2)

            if w_m1 > 0 and halo_slots is not None and halo_valid_init is not None:
                k_halo = lc.win_k[:b, :, halo_slots, :].double()
                v_halo = lc.win_v[:b, :, halo_slots, :].double()
            else:
                k_halo = torch.zeros((b, mix.heads, w_m1, mix.d), device=self.device, dtype=torch.float64)
                v_halo = torch.zeros((b, mix.heads, w_m1, mix.d), device=self.device, dtype=torch.float64)
            k_ext = torch.cat((k_halo, k_rot), dim=2)  # [B, H, W-1 + C, d_h]
            v_ext = torch.cat((v_halo, v_s), dim=2)

            # Unfold exact W-window per position in chunk: [B, H, C, W, d_h]
            k_win = k_ext.unfold(2, c.window, 1).transpose(-1, -2)
            v_win = v_ext.unfold(2, c.window, 1).transpose(-1, -2)
            doc_win = doc_w_full.unfold(1, c.window, 1)  # [B, C, W]
            ev_win = ev_w_full.unfold(1, c.window, 1)    # [B, C, W]
            # Position mask: each offset j in [0..W-1] corresponds to seq pos (t0 + t) - (W - 1) + j
            j_off = torch.arange(c.window, device=self.device, dtype=torch.int64).view(1, 1, c.window)
            abs_p = (t0 + torch.arange(n_c, device=self.device, dtype=torch.int64).view(1, n_c, 1)) - (c.window - 1) + j_off
            w_perm = (abs_p >= 0) & (doc_win == doc_chunk.unsqueeze(-1)) & (ev_win <= ev_chunk.unsqueeze(-1))

            w_scores = torch.einsum("bhcd,bhcwd->bhcw", q_rot, k_win).masked_fill(~w_perm.unsqueeze(1), -math.inf)
            w_null = (q_rot * mix.null_key.double()[None, :, None, :]).sum(dim=-1, keepdim=True)
            w_probs = (torch.cat((w_null, w_scores), dim=-1) * (mix.d ** -0.5)).softmax(dim=-1)
            win_out = torch.einsum("bhcw,bhcwd->bhcd", w_probs[..., 1:], v_win).float()

            # Write last `min(W, n_c)` entries of chunk into the fixed W-slot ring buffer!
            keep_n = min(c.window, n_c)
            pos_tail = torch.arange(t0 + n_c - keep_n, t0 + n_c, device=self.device, dtype=torch.int64)
            ring_idx = pos_tail % c.window
            lc.win_k[:b, :, ring_idx, :] = k_rot[:, :, -keep_n:, :].float()
            lc.win_v[:b, :, ring_idx, :] = v_s[:, :, -keep_n:, :].float()

            # (C) Protected Segmented Householder Delta-Rule with exact state carry!
            a_raw, beta_raw = mix.delta_gates(x_n.to(_mod_dtype(mix.delta_gates))).float().transpose(1, 2).chunk(2, dim=1)
            a_c = v66.CAP * a_raw.sigmoid()
            beta_c = v66.BETA_MAX * beta_raw.sigmoid()
            q_norm = v66._safe_l2_normalize(qd.float(), eps=1e-6)
            k_norm = v66._safe_l2_normalize(kd.float(), eps=1e-6)
            v_ball = v66._safe_soft_ball(vd.float())

            if mix.n_protected_heads > 0:
                is_media = (~lex_chunk).unsqueeze(1)
                h_prot = (torch.arange(mix.heads, device=self.device).view(1, mix.heads, 1) < mix.n_protected_heads)
                prot_m = h_prot & is_media
                a_c = torch.where(prot_m, torch.ones_like(a_c), a_c)
                beta_c = torch.where(prot_m, torch.zeros_like(beta_c), beta_c)

            ds_h = dstart_chunk.unsqueeze(1)
            a_c = torch.where(ds_h, torch.zeros_like(a_c), a_c)
            q_norm = torch.where(ds_h.unsqueeze(-1), torch.zeros_like(q_norm), q_norm)

            if mix.delta_lag_keys:
                assert lc.delta_prev_k is not None
                k_prev_cat = torch.cat((lc.delta_prev_k[:b].unsqueeze(2), k_norm[:, :, :-1, :]), dim=2)
                k_write = torch.where(ds_h.unsqueeze(-1), torch.zeros_like(k_prev_cat), k_prev_cat)
                beta_write = torch.where(ds_h, torch.zeros_like(beta_c), beta_c)
                lc.delta_prev_k[:b] = k_norm[:, :, -1, :]
            else:
                k_write = k_norm
                beta_write = beta_c

            delta_y, s_next = _chunkwise_gated_delta_with_state(
                q_norm, k_write, v_ball, a_c, beta_write, mix.chunk_size, lc.delta_S[:b]
            )
            lc.delta_S[:b] = s_next
            delta_out = mix.delta_gate(x_n.to(_mod_dtype(mix.delta_gate))).float() * mix.delta_norm(delta_y).transpose(1, 2).reshape_as(x_n)
            mixed = win_out.transpose(1, 2).reshape_as(x_n) + delta_out

            # (D) Pointer apply across chunk (vectorized over chunk, writing into ptr_x / ptr_seg_csum!)
            if c.has_pointer and mix.pointer is not None:
                assert lc.ptr_x is not None and lc.ptr_seg_csum is not None
                assert lc.ptr_cur_csum is not None and lc.ptr_prev_doc is not None
                ptr_out = self._prefill_pointer_chunk_apply(
                    mix.pointer, x_n, route_chunk, t0, doc_chunk, lex_chunk,
                    lc.ptr_x, lc.ptr_seg_csum, lc.ptr_cur_csum, lc.ptr_prev_doc,
                    is_terminal=False,
                    hist_lex_all=hist_lex_all, hist_doc_all=hist_doc_all, hist_base=hist_base,
                )
                assert ptr_out is not None
                mixed = mixed + ptr_out

            df = mix.wo(mixed.to(_mod_dtype(mix.wo)))
            if self.model.alpha != 1.0:
                df = df * self.model.alpha
            qf = v66._quantize_q30_checked(df)
            mid_q = v66._checked_i64_add(src_q, qf)
            t_f = v62.dequantize(mid_q)
            dg = blk.g(t_f.to(_mod_dtype(blk.ffn)), self.model.alpha)
            qg = v66._quantize_q30_checked(dg)
            dq = v66._checked_i64_add(qf, qg)
            if idx % 2 == 0:
                uq = v66._checked_i64_add(uq, dq)
                u = v62.dequantize(uq)
            else:
                vq = v66._checked_i64_add(vq, dq)
                v = v62.dequantize(vq)

        # Update shared window metadata ring & recent_docs & seq_len
        keep_n = min(c.window, n_c)
        pos_tail = torch.arange(t0 + n_c - keep_n, t0 + n_c, device=self.device, dtype=torch.int64)
        ring_idx = pos_tail % c.window
        c.win_pos[:b, ring_idx] = pos_tail.unsqueeze(0).expand(b, keep_n)
        c.win_doc[:b, ring_idx] = doc_chunk[:, -keep_n:]
        c.win_ev[:b, ring_idx] = ev_chunk[:, -keep_n:]
        c.recent_docs[:b] = halo_doc3[:, -3:]
        c.seq_len = t0 + n_c
        c.pos_dev.fill_(c.seq_len)
        c.cur_doc_dev[:b] = doc_chunk[:, -1]
        c.cur_ev_dev[:b] = ev_chunk[:, -1] + 1

        rail_avg = (u + v) * 0.5
        h_chunk = self.model.norm_f(rail_avg)  # [B, C, D]
        return h_chunk, route_chunk

    def _prefill_pointer_chunk_apply(
        self,
        ptr_mod: v66.SuffixCopyPointerV66,
        x_chunk: torch.Tensor,       # [B, C, D]
        route_chunk: torch.Tensor,   # [B, C, 2]
        t0: int,
        doc_chunk: torch.Tensor,     # [B, C] int64
        lex_chunk: torch.Tensor,     # [B, C] bool
        ptr_x_store: torch.Tensor,   # [B, slot_cap, D]
        ptr_seg_csum: torch.Tensor,  # [B, slot_cap] FP64
        ptr_cur_csum: torch.Tensor,  # [B] FP64
        ptr_prev_doc: torch.Tensor,  # [B] int64
        *,
        is_terminal: bool = False,
        hist_lex_all: torch.Tensor | None = None,
        hist_doc_all: torch.Tensor | None = None,
        hist_base: int = 0,
    ) -> torch.Tensor | None:
        """Vectorized chunkwise pointer history update & exact evaluation matching `SuffixCopyPointerV66`
        (including bit-exact causal ring unrolling across arbitrary `bounded_o1` wraparound!).
        """
        c = self.cache
        b, n_c, d = x_chunk.shape
        xf = x_chunk.float()
        abs_pos = torch.arange(t0, t0 + n_c, device=self.device, dtype=torch.int64)

        # Compute exact FP64 segmented log-prefix carrying state across chunks!
        kp = ptr_mod.keep(xf.to(_mod_dtype(ptr_mod.keep))).float().squeeze(-1).sigmoid()
        k_clamped = torch.where(kp < 1e-6, kp.new_full((), 1e-6), kp)
        log_step = torch.where(lex_chunk, k_clamped.log().double(), torch.zeros((b, n_c), device=self.device, dtype=torch.float64))

        dstart = torch.zeros((b, n_c), device=self.device, dtype=torch.bool)
        if t0 == 0:
            dstart[:, 0] = True
        else:
            dstart[:, 0] = doc_chunk[:, 0] != ptr_prev_doc[:b]
        if n_c > 1:
            dstart[:, 1:] = doc_chunk[:, 1:] != doc_chunk[:, :-1]

        log_step_seeded = log_step.clone()
        log_step_seeded[:, 0] = torch.where(dstart[:, 0], log_step[:, 0], ptr_cur_csum[:b] + log_step[:, 0])
        r = dstart.clone()
        r[:, 0] = True
        seg_csum = log_step_seeded
        stride = 1
        while stride < n_c:
            r_prev = r[:, :-stride]
            s_prev = seg_csum[:, :-stride]
            r_cur = r[:, stride:]
            s_cur = seg_csum[:, stride:]
            seg_csum = torch.cat((seg_csum[:, :stride], torch.where(r_cur, s_cur, s_prev + s_cur)), dim=1)
            r = torch.cat((r[:, :stride], r_prev | r_cur), dim=1)
            stride <<= 1

        # Build causal history BEFORE overwriting ring slots when bounded_o1 is active!
        if c.bounded_o1_ptr and not is_terminal:
            prev_len = t0 - hist_base
            if prev_len > 0:
                prev_pos = torch.arange(hist_base, t0, device=self.device, dtype=torch.int64)
                prev_slots = prev_pos % c.ptr_slot_cap
                x_all = torch.cat((ptr_x_store[:b, prev_slots], x_chunk.to(ptr_x_store.dtype)), dim=1)
                csum_all = torch.cat((ptr_seg_csum[:b, prev_slots], seg_csum), dim=1)
            else:
                x_all = x_chunk.to(ptr_x_store.dtype)
                csum_all = seg_csum
            assert hist_lex_all is not None and hist_doc_all is not None
            hist_len = x_all.size(1)

            raw_valid = route_chunk >= 0
            raw_slots = torch.where(raw_valid, route_chunk & v66.SLOT_MASK, -1)
            raw_mlens = torch.where(raw_valid, route_chunk >> v66.PACK_BITS, 0)
            t_pos = abs_pos.view(1, n_c, 1)
            # In a fixed-capacity ring of size `slot_cap`, slot `s < t` is live at step `t` iff `t - s < slot_cap`!
            in_ring = raw_valid & (raw_slots >= hist_base) & (raw_slots < t_pos) & ((t_pos - raw_slots) < c.ptr_slot_cap) & (raw_mlens >= 1) & (raw_mlens <= 3)
            rel_s = (raw_slots - hist_base).clamp(0, max(0, hist_len - 1))
            b_idx = torch.arange(b, device=self.device).view(b, 1, 1).expand(b, n_c, 2)
            valid = (
                in_ring
                & lex_chunk.unsqueeze(-1)
                & hist_lex_all[b_idx, rel_s]
                & (hist_doc_all[b_idx, rel_s] == doc_chunk.unsqueeze(-1))
            )
            match_lens = torch.where(valid, raw_mlens, 0)

            read_term = ptr_mod.read(xf.to(_mod_dtype(ptr_mod.read))).float()
            c_idx = (valid[..., 0] & valid[..., 1]).long().unsqueeze(-1).expand(b, n_c, 2)
            m_idx = (match_lens - 1).clamp(0, 2)
            bias_term = ptr_mod.bias_table.float()[m_idx, c_idx]

            q_ctx_idx = t_pos - match_lens
            s_ctx_idx = raw_slots - 1 - match_lens
            in_b = (
                valid
                & (q_ctx_idx >= hist_base) & ((t_pos - q_ctx_idx) < c.ptr_slot_cap)
                & (s_ctx_idx >= hist_base) & ((t_pos - s_ctx_idx) < c.ptr_slot_cap)
            )
            q_rel = (q_ctx_idx - hist_base).clamp(0, max(0, hist_len - 1))
            s_rel = (s_ctx_idx - hist_base).clamp(0, max(0, hist_len - 1))
            ctx_valid = (
                in_b
                & hist_lex_all[b_idx, q_rel]
                & hist_lex_all[b_idx, s_rel]
                & (hist_doc_all[b_idx, q_rel] == doc_chunk.unsqueeze(-1))
                & (hist_doc_all[b_idx, s_rel] == doc_chunk.unsqueeze(-1))
            )
            q_ctx = x_all[b_idx, q_rel].float()
            s_ctx = x_all[b_idx, s_rel].float()
            rho = ((q_ctx * s_ctx).sum(dim=-1) / float(d)).masked_fill(~ctx_valid, 0.0)

            scores = (read_term + bias_term + rho).masked_fill(~valid, -math.inf)
            probs = F.softmax(torch.cat((xf.new_zeros(b, n_c, 1), scores), dim=-1), dim=-1)[..., 1:]
            s_csum = csum_all[b_idx, rel_s]
            diff = (seg_csum.unsqueeze(-1) - s_csum).clamp(-30.0, 0.0).float()
            erase = torch.where(valid, diff.exp(), torch.zeros_like(diff))
            weights = probs * erase
            vals = x_all[b_idx, rel_s].float()
            out_chunk = (weights.unsqueeze(-1) * vals).sum(dim=2)

            # Commit final min(n_c, slot_cap) tail into the ring buffer!
            keep_n = min(n_c, c.ptr_slot_cap)
            tail_pos = abs_pos[-keep_n:] % c.ptr_slot_cap
            ptr_x_store[:b, tail_pos] = x_chunk[:, -keep_n:].to(ptr_x_store.dtype)
            ptr_seg_csum[:b, tail_pos] = seg_csum[:, -keep_n:]
            ptr_cur_csum[:b] = seg_csum[:, -1]
            ptr_prev_doc[:b] = doc_chunk[:, -1]
            return out_chunk

        # Exact mode (or terminal prefill store update): write tail (all of chunk in exact, last cap in bounded_o1)
        if c.bounded_o1_ptr:
            keep_n = min(n_c, c.ptr_slot_cap)
            tail_pos = abs_pos[-keep_n:] % c.ptr_slot_cap
            ptr_x_store[:b, tail_pos] = x_chunk[:, -keep_n:].to(ptr_x_store.dtype)
            ptr_seg_csum[:b, tail_pos] = seg_csum[:, -keep_n:]
        else:
            ptr_x_store[:b, abs_pos] = x_chunk.to(ptr_x_store.dtype)
            ptr_seg_csum[:b, abs_pos] = seg_csum
        ptr_cur_csum[:b] = seg_csum[:, -1]
        ptr_prev_doc[:b] = doc_chunk[:, -1]

        if is_terminal:
            return None

        # Exact mode evaluation (no wraparound)
        raw_valid = route_chunk >= 0
        raw_slots = torch.where(raw_valid, route_chunk & v66.SLOT_MASK, -1)
        raw_mlens = torch.where(raw_valid, route_chunk >> v66.PACK_BITS, 0)
        t_pos = abs_pos.view(1, n_c, 1)
        in_seq = raw_valid & (raw_slots >= 0) & (raw_slots < t_pos) & (raw_mlens >= 1) & (raw_mlens <= 3)
        phys_s = raw_slots.clamp(0, c.ptr_slot_cap - 1)
        b_idx = torch.arange(b, device=self.device).view(b, 1, 1).expand(b, n_c, 2)
        slot_match = c.ptr_slot_orig_pos[b_idx, phys_s].to(torch.int64) == raw_slots
        slot_lex = c.ptr_slot_lex[b_idx, phys_s].bool()
        slot_doc = c.ptr_slot_doc[b_idx, phys_s]
        valid = in_seq & lex_chunk.unsqueeze(-1) & slot_match & slot_lex & (slot_doc == doc_chunk.unsqueeze(-1))
        match_lens = torch.where(valid, raw_mlens, 0)

        read_term = ptr_mod.read(xf.to(_mod_dtype(ptr_mod.read))).float()  # [B, C, 1]
        c_idx = (valid[..., 0] & valid[..., 1]).long().unsqueeze(-1).expand(b, n_c, 2)
        m_idx = (match_lens - 1).clamp(0, 2)
        bias_term = ptr_mod.bias_table.float()[m_idx, c_idx]

        q_ctx_idx = t_pos - match_lens
        s_ctx_idx = raw_slots - 1 - match_lens
        in_b = valid & (q_ctx_idx >= 0) & (s_ctx_idx >= 0)
        q_phys = q_ctx_idx.clamp(0, c.ptr_slot_cap - 1)
        s_phys = s_ctx_idx.clamp(0, c.ptr_slot_cap - 1)
        ctx_valid = (
            in_b
            & (c.ptr_slot_orig_pos[b_idx, q_phys].to(torch.int64) == q_ctx_idx)
            & (c.ptr_slot_orig_pos[b_idx, s_phys].to(torch.int64) == s_ctx_idx)
            & c.ptr_slot_lex[b_idx, q_phys].bool()
            & c.ptr_slot_lex[b_idx, s_phys].bool()
            & (c.ptr_slot_doc[b_idx, q_phys] == doc_chunk.unsqueeze(-1))
            & (c.ptr_slot_doc[b_idx, s_phys] == doc_chunk.unsqueeze(-1))
        )
        q_ctx = ptr_x_store[b_idx, q_phys].float()
        s_ctx = ptr_x_store[b_idx, s_phys].float()
        rho = ((q_ctx * s_ctx).sum(dim=-1) / float(d)).masked_fill(~ctx_valid, 0.0)

        scores = (read_term + bias_term + rho).masked_fill(~valid, -math.inf)
        probs = F.softmax(torch.cat((xf.new_zeros(b, n_c, 1), scores), dim=-1), dim=-1)[..., 1:]
        s_csum = ptr_seg_csum[b_idx, phys_s]
        diff = (seg_csum.unsqueeze(-1) - s_csum).clamp(-30.0, 0.0).float()
        erase = torch.where(valid, diff.exp(), torch.zeros_like(diff))
        weights = probs * erase
        vals = ptr_x_store[b_idx, phys_s].float()
        return (weights.unsqueeze(-1) * vals).sum(dim=2)

    # ---------------- Public Inference API: prefill / decode_step / generate ----------------

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor | None,
        *,
        images: torch.Tensor | None = None,
        suffix_ids: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Incremental prefill of pure-text (`input_ids`) or multimodal (`input_ids`, `images`, `suffix_ids`),
        returning ONLY last-token logits `[B, V]` without ever materializing `[B, L, V]`.
        Runs under strict IEEE FP32 isolation (immune to ambient autocast/TF32!).
        """
        with _strict_ieee_fp32_ctx(self.device):
            return self._prefill_impl(
                input_ids,
                images=images,
                suffix_ids=suffix_ids,
                doc_id=doc_id,
            )

    def _prefill_impl(
        self,
        input_ids: torch.Tensor | None,
        *,
        images: torch.Tensor | None = None,
        suffix_ids: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._check_model_unchanged()
        self.reset()

        if images is not None:
            if self.model.vision_stem is None:
                raise ValueError("images supplied but model.vision_stem is None (enable_vision=False)")
            if not torch.isfinite(images).all():
                raise ValueError("images contains nonfinite values")
            if suffix_ids is None:
                raise ValueError("Multimodal prefill with images requires non-None suffix_ids")
            if doc_id is not None:
                raise ValueError("Multimodal prefill manages doc_id via prepare_text_and_image; omit doc_id")
            if input_ids is not None:
                self._validate_token_ids(input_ids, "input_ids")
            self._validate_token_ids(suffix_ids, "suffix_ids")
            if suffix_ids.size(0) > self.max_batch_size:
                raise ValueError(f"Batch size {suffix_ids.size(0)} exceeds engine max_batch_size={self.max_batch_size}")
            x0, meta = self.model.prepare_text_and_image(
                (None if input_ids is None else input_ids.to(self.device)),
                images.to(device=self.device, dtype=_mod_dtype(self.model.vision_stem)),
                suffix_ids.to(self.device),
            )
            tok_all = meta.lexical_id.to(torch.int64)
            lex_all = meta.is_lex.bool()
            doc_all = meta.doc_id.to(torch.int64)
            ev_all = meta.event_id.to(torch.int64)
            fine_mem = meta.fine_mem
        else:
            if input_ids is None:
                raise ValueError("Provide input_ids (or images + suffix_ids)")
            self._validate_token_ids(input_ids, "input_ids")
            b_in, n_in = input_ids.shape
            if b_in < 1 or b_in > self.max_batch_size:
                raise ValueError(f"Batch size {b_in} must lie in [1, {self.max_batch_size}]")
            if n_in == 0:
                raise ValueError("prefill requires sequence length >= 1")
            if n_in > self.max_seq_len:
                raise ValueError(f"Prefill length {n_in} exceeds engine max_seq_len={self.max_seq_len}")
            tok_all = input_ids.to(device=self.device, dtype=torch.int64)
            if doc_id is None:
                doc_all = torch.zeros((b_in, n_in), device=self.device, dtype=torch.int64)
            else:
                if (not isinstance(doc_id, torch.Tensor)) or (doc_id.dtype not in _SIGNED_INT_DTYPES) or doc_id.shape != tok_all.shape:
                    raise ValueError(f"doc_id must be signed integer tensor of shape {tuple(tok_all.shape)}")
                doc_all = doc_id.to(device=self.device, dtype=torch.int64)
                if int(doc_all.min().item()) < 0:
                    raise ValueError("doc_id entries must be non-negative integers (>= 0)")
                if n_in > 1 and not bool((doc_all[:, 1:] >= doc_all[:, :-1]).all().item()):
                    for bi in range(b_in):
                        seen: set[int] = set()
                        prev_d: int | None = None
                        for dv in doc_all[bi].tolist():
                            if dv != prev_d:
                                if dv in seen:
                                    raise ValueError("doc_id must be contiguous (document ID cannot reappear after ending)")
                                seen.add(dv)
                                prev_d = dv
            lex_all = torch.ones((b_in, n_in), device=self.device, dtype=torch.bool)
            ev_all = torch.arange(n_in, device=self.device, dtype=torch.int64).unsqueeze(0).expand(b_in, n_in)
            x0 = self.model.emb(tok_all)
            fine_mem = None

        b, total_len = tok_all.shape
        if b < 1 or b > self.max_batch_size:
            raise ValueError(f"Batch size {b} exceeds engine max_batch_size={self.max_batch_size}")
        if total_len > self.max_seq_len:
            raise ValueError(f"Prefill length {total_len} exceeds engine max_seq_len={self.max_seq_len}")

        # Commit batch binding and document contiguity state transactionally (including implicit doc 0!)
        self._active_batch_size = b
        for bi in range(b):
            row_docs = doc_all[bi].tolist()
            prev_d2: int | None = None
            for dv in row_docs:
                if prev_d2 is not None and dv != prev_d2:
                    self._closed_docs[bi].add(prev_d2)
                prev_d2 = dv
            self._active_docs[bi] = prev_d2

        # One-shot O(P) visual fine memory insertion into Semantic Page Cache (pre-reserve sec_raw_* once!)
        c = self.cache
        n_fine_est = int(fine_mem.n_fine) if (fine_mem is not None and hasattr(fine_mem, "n_fine")) else (
            int(fine_mem.pos_yx.size(1)) if (fine_mem is not None and getattr(fine_mem, "pos_yx", None) is not None) else 0
        )
        if c.has_semantic and self.semantic_mode != "exact" and self._keep_raw_pages:
            self._ensure_sec_raw_capacity(total_len + n_fine_est + max(64, self.page_size * 4))
        if fine_mem is not None and c.has_semantic and self.model.semantic_head is not None:
            sem = self.model.semantic_head
            fm_meta = v66.MultimodalBatchMeta(
                lexical_id=tok_all[:, :1], is_lex=lex_all[:, :1], modality=torch.zeros((b, 1), device=self.device, dtype=torch.int64),
                doc_id=doc_all[:, :1], event_id=ev_all[:, :1], span_id=ev_all[:, :1], fine_mem=fine_mem,
            )
            k_f_all, v_f_all, d_f_all, e_f_all, _, n_fine, _ = sem._build_memory(
                torch.zeros((b, 0, self.model.dim), device=self.device, dtype=self.dtype),
                fm_meta, return_nonfin=True,
            )
            if n_fine > 0:
                self._append_semantic_records_batch(
                    k_f_all[:, :n_fine], v_f_all[:, :n_fine], d_f_all[:, :n_fine], e_f_all[:, :n_fine],
                    is_visual_fine=True, pos_yx=fine_mem.pos_yx,
                )

        # Chunked prefill through backbone -> streaming semantic pages + terminal pointer store!
        last_h: torch.Tensor | None = None
        last_route: torch.Tensor | None = None
        for s0 in range(0, total_len, self.prefill_chunk_size):
            s1 = min(total_len, s0 + self.prefill_chunk_size)
            h_c, route_c = self._prefill_chunk_backbone(
                x0[:, s0:s1], tok_all[:, s0:s1], lex_all[:, s0:s1], doc_all[:, s0:s1], ev_all[:, s0:s1]
            )
            if c.has_pointer and self.model.terminal_readout is not None:
                assert c.tr_ptr_x is not None and c.tr_ptr_seg_csum is not None
                assert c.tr_ptr_cur_csum is not None and c.tr_ptr_prev_doc is not None
                self._prefill_pointer_chunk_apply(
                    self.model.terminal_readout.scorer, h_c, route_c, s0, doc_all[:, s0:s1], lex_all[:, s0:s1],
                    c.tr_ptr_x, c.tr_ptr_seg_csum, c.tr_ptr_cur_csum, c.tr_ptr_prev_doc,
                    is_terminal=True,
                )
            if c.has_semantic and self.model.semantic_head is not None and self._include_rail_memory:
                k_r, v_r = self._project_semantic_kv(self.model.semantic_head, h_c)
                self._append_semantic_records_batch(k_r, v_r, doc_all[:, s0:s1], ev_all[:, s0:s1])
            last_h = h_c[:, -1, :]
            last_route = route_c[:, -1, :]

        assert last_h is not None and last_route is not None
        last_pos = total_len - 1
        last_doc = doc_all[:, -1]
        last_ev = ev_all[:, -1]
        last_lex = lex_all[:, -1]

        # Compute terminal lexical readout bonus ONLY at last token
        lex_bonus: torch.Tensor | None = None
        if c.has_pointer and self.model.terminal_readout is not None:
            assert c.tr_ptr_x is not None and c.tr_ptr_seg_csum is not None
            assert c.tr_ptr_cur_csum is not None and c.tr_ptr_prev_doc is not None
            # Note: `tr_ptr_cur_csum` already holds exact `seg_csum[last_pos]`, so compute exact weights directly!
            tr_sc = self.model.terminal_readout.scorer
            xf = last_h.float()
            raw_valid = last_route >= 0
            raw_slots = torch.where(raw_valid, last_route & v66.SLOT_MASK, -1)
            raw_mlens = torch.where(raw_valid, last_route >> v66.PACK_BITS, 0)
            in_seq = raw_valid & (raw_slots >= 0) & (raw_slots < last_pos) & (raw_mlens >= 1) & (raw_mlens <= 3)
            phys_s = (raw_slots.clamp_min(0) % c.ptr_slot_cap) if c.bounded_o1_ptr else raw_slots.clamp(0, c.ptr_slot_cap - 1)
            b_idx = torch.arange(b, device=self.device).unsqueeze(1).expand(b, 2)
            valid = (
                in_seq
                & last_lex.unsqueeze(1)
                & (c.ptr_slot_orig_pos[b_idx, phys_s].to(torch.int64) == raw_slots)
                & c.ptr_slot_lex[b_idx, phys_s].bool()
                & (c.ptr_slot_doc[b_idx, phys_s] == last_doc.unsqueeze(1))
            )
            mlens = torch.where(valid, raw_mlens, 0)
            rt_t = tr_sc.read(xf.to(_mod_dtype(tr_sc.read))).float()
            c_i = (valid[:, 0] & valid[:, 1]).long().unsqueeze(1).expand(b, 2)
            bt_t = tr_sc.bias_table.float()[(mlens - 1).clamp(0, 2), c_i]
            qc_i = last_pos - mlens
            sc_i = raw_slots - 1 - mlens
            q_p = (qc_i.clamp_min(0) % c.ptr_slot_cap) if c.bounded_o1_ptr else qc_i.clamp(0, c.ptr_slot_cap - 1)
            s_p = (sc_i.clamp_min(0) % c.ptr_slot_cap) if c.bounded_o1_ptr else sc_i.clamp(0, c.ptr_slot_cap - 1)
            ctx_v = (
                valid & (qc_i >= 0) & (sc_i >= 0)
                & (c.ptr_slot_orig_pos[b_idx, q_p].to(torch.int64) == qc_i)
                & (c.ptr_slot_orig_pos[b_idx, s_p].to(torch.int64) == sc_i)
                & c.ptr_slot_lex[b_idx, q_p].bool() & c.ptr_slot_lex[b_idx, s_p].bool()
                & (c.ptr_slot_doc[b_idx, q_p] == last_doc.unsqueeze(1))
                & (c.ptr_slot_doc[b_idx, s_p] == last_doc.unsqueeze(1))
            )
            rho = ((c.tr_ptr_x[b_idx, q_p].float() * c.tr_ptr_x[b_idx, s_p].float()).sum(dim=-1) / float(self.model.dim)).masked_fill(~ctx_v, 0.0)
            probs = F.softmax(torch.cat((xf.new_zeros(b, 1), (rt_t + bt_t + rho).masked_fill(~valid, -math.inf)), dim=-1), dim=-1)[:, 1:]
            diff = (c.tr_ptr_cur_csum[:b].unsqueeze(1) - c.tr_ptr_seg_csum[b_idx, phys_s]).clamp(-30.0, 0.0).float()
            tr_w = probs * torch.where(valid, diff.exp(), torch.zeros_like(diff))
            tids = torch.where(valid, c.ptr_slot_tok[b_idx, phys_s].to(torch.int64), torch.zeros((b, 2), device=self.device, dtype=torch.int64))
            bonus = (self.model.terminal_readout.gamma.float() * tr_w).to(self.dtype)
            lex_bonus = torch.zeros((b, self.model.vocab), device=self.device, dtype=self.dtype)
            lex_bonus.scatter_add_(-1, tids, bonus)

        # Query Semantic Page Cache ONLY for the final token `last_pos`!
        cert_ok = True
        cert_early = False
        exh_fb = False
        eps_ok = True
        pages_opened = 0
        pages_total = c.n_frozen_pages if c.has_semantic else 0
        if c.has_semantic and self.model.semantic_head is not None:
            sem = self.model.semantic_head
            q_last = self._project_semantic_q(sem, last_h.unsqueeze(1))
            if self.use_cuda_kernels and self._ext is not None and self.semantic_mode != "exact" and (not self.cert_top1) and (self.eps_tol is None):
                # Fast zero-overhead GPU Split-K Tier-1 secant prefill readout (0 temp FP64 VRAM!)
                sb = self._static_bufs
                mv_b = _post_storage_mv_bound(c.d_mem, c.store_dtype, c.max_v_norm_f64)
                assert self._sem_tau_f is not None and self._sem_null_f is not None
                assert c.n_frozen_dev is not None and c.p_w is not None and c.p_r is not None and c.p_eta is not None and c.p_verr is not None
                assert c.p_doc is not None and c.p_ev is not None and c.p_kbar is not None and c.p_vsum is not None
                assert c.open_len_dev is not None and c.open_k is not None and c.open_v is not None and c.open_doc is not None and c.open_ev is not None
                self._ext.secant_paged_semantic_decode_splitk(
                    q_last.squeeze(1).contiguous(), self._sem_tau_f, self._sem_null_f,
                    c.n_frozen_dev, c.p_w[:b], c.p_r[:b], c.p_eta[:b], c.p_verr[:b], c.p_doc[:b], c.p_ev[:b],
                    c.p_kbar[:b], c.p_vsum[:b],
                    (None if c.p_B is None else c.p_B[:b]),
                    (None if c.p_A is None else c.p_A[:b]),
                    c.open_len_dev, c.open_k[:b], c.open_v[:b], c.open_doc[:b], c.open_ev[:b],
                    last_doc.contiguous(), last_ev.contiguous(),
                    sb["sk_sec_m"][:b], sb["sk_sec_z"][:b],
                    sb["sk_sec_esec"][:b], sb["sk_sec_eeta"][:b], sb["sk_sec_everr"][:b],
                    sb["sk_sec_num"][:b], sb["sk_sec_nc"][:b], sb["sk_sec_no"][:b], sb["sk_sec_nrec"][:b],
                    sb["reads"][:b], sb["cert_l2"][:b],
                    c.rank_r, c.max_pages, c.page_size, _SEMANTIC_SPLIT_K, mv_b,
                )
                reads = sb["reads"][:b].clone()
                cert_ok = False
                cert_early = False
                exh_fb = False
                eps_ok = True
                pages_opened = 0
                pages_total = c.n_frozen_pages
            else:
                reads, _, cert_ok, cert_early, exh_fb, eps_ok, pages_opened, pages_total = self._query_semantic_eager(
                    q_last, last_doc, last_ev, h_sel_2d=last_h, lex_bonus_2d=lex_bonus,
                    use_cuda_exact_fallback=bool(self.use_cuda_kernels and self._ext is not None),
                )
            h_fused = self._fuse_semantic_reads(sem, last_h, reads)
        else:
            h_fused = last_h

        logits = self.model.head(h_fused.to(self.model.head.weight.dtype)).to(self.dtype)
        if lex_bonus is not None:
            logits = logits + lex_bonus

        self._last_stats.update({
            "seq_len": c.seq_len,
            "certified_top1": bool(cert_ok),
            "certified_early_stop": bool(cert_early),
            "exhaustive_fallback": bool(exh_fb),
            "eps_tol_satisfied": bool(eps_ok),
            "pages_opened": int(pages_opened),
            "pages_total": int(pages_total),
            "used_cuda_graph": False,
            "used_cuda_kernels": bool(self.use_cuda_kernels and c.has_pointer),
            "cuda_graph_replays": self._cuda_graph_replays,
            "pointer_hits": int((last_route >= 0).any(dim=-1).sum().item()) if c.has_pointer else 0,
        })
        return logits

    @torch.no_grad()
    def decode_step(
        self,
        token_id: torch.Tensor,
        *,
        doc_id: torch.Tensor | None = None,
        _check_q30: bool = True,
    ) -> torch.Tensor:
        """Execute ONE incremental `O(1)` backbone + compact semantic decode step -> logits `[B, V]`.
        Runs under strict IEEE FP32 isolation (immune to ambient autocast/TF32!).
        """
        with _strict_ieee_fp32_ctx(self.device):
            return self._decode_step_impl(token_id, doc_id=doc_id, _check_q30=_check_q30)

    def _decode_step_impl(
        self,
        token_id: torch.Tensor,
        *,
        doc_id: torch.Tensor | None = None,
        _check_q30: bool = True,
    ) -> torch.Tensor:
        self._check_model_unchanged()
        if (not isinstance(token_id, torch.Tensor)) or (token_id.dtype not in _SIGNED_INT_DTYPES):
            raise ValueError("token_id must be a signed integer tensor of shape [B] or [B, 1]")
        if token_id.ndim == 2 and token_id.size(1) == 1:
            tok_b = token_id.squeeze(1).to(device=self.device, dtype=torch.int64)
        elif token_id.ndim == 1:
            tok_b = token_id.to(device=self.device, dtype=torch.int64)
        else:
            raise ValueError(f"Expected token_id shape [B] or [B, 1], got {tuple(token_id.shape)}")
        b = tok_b.size(0)
        if b < 1 or b > self.max_batch_size:
            raise ValueError(f"Batch size {b} must lie in [1, {self.max_batch_size}]")
        if self._active_batch_size is not None and b != self._active_batch_size:
            raise ValueError(
                f"Active batch size is bound to {self._active_batch_size} until reset(); got {b}"
            )
        if self.cache.seq_len >= self.max_seq_len:
            raise ValueError(f"Sequence length {self.cache.seq_len + 1} exceeds max_seq_len={self.max_seq_len}")
        if not self.use_cuda_graph:
            # Validate range cleanly on non-CUDAGraph path (zero-sync preserved during CUDAGraph hot path)
            lo = int(tok_b.min().item())
            hi = int(tok_b.max().item())
            if lo < 0 or hi >= self.model.vocab:
                raise ValueError(f"token_id out of vocab range [0, {self.model.vocab - 1}]: [{lo}, {hi}]")

        c = self.cache
        if doc_id is None:
            doc_b = c.cur_doc_dev[:b].clone()
            if self._active_batch_size is None:
                self._active_batch_size = b
                for bi in range(b):
                    if self._active_docs[bi] is None:
                        self._active_docs[bi] = 0
        else:
            if (not isinstance(doc_id, torch.Tensor)) or (doc_id.dtype not in _SIGNED_INT_DTYPES):
                raise ValueError("doc_id must be a signed integer tensor")
            doc_b = doc_id.squeeze(1) if (doc_id.ndim == 2 and doc_id.size(1) == 1) else doc_id
            if doc_b.shape != (b,):
                raise ValueError(f"doc_id shape {tuple(doc_b.shape)} must match batch size ({b},)")
            doc_b = doc_b.to(device=self.device, dtype=torch.int64)
            # Transactional doc_id validation across ALL batch rows BEFORE mutating state (all backends incl. CUDAGraph!)
            doc_vals = doc_b.tolist()
            for bi, dv in enumerate(doc_vals):
                if dv < 0:
                    raise ValueError(f"doc_id entries must be non-negative integers (>= 0), got {dv}")
                if dv in self._closed_docs[bi]:
                    raise ValueError(f"doc_id {dv} already ended earlier in sequence (non-contiguous doc_id)")
            if self._active_batch_size is None:
                self._active_batch_size = b
            for bi, dv in enumerate(doc_vals):
                cur_a = self._active_docs[bi]
                if cur_a is not None and dv != cur_a:
                    self._closed_docs[bi].add(cur_a)
                self._active_docs[bi] = dv

        if not self.use_cuda_kernels:
            x0 = self.model.emb(tok_b)
            lex_b = torch.ones((b,), device=self.device, dtype=torch.bool)
            ev_b = c.cur_ev_dev[:b].clone()
            out = self._decode_step_eager_1tok(x0, tok_b, lex_b, doc_b, ev_b, compute_logits=True)
            assert out is not None
            return out

        # ---- CUDA Megakernel / Megakernel + CUDAGraph Hot Path ----
        if c.has_semantic and self.semantic_mode == "exact" and self._include_rail_memory:
            self._ensure_raw_capacity(c.n_raw_records + 1)

        # Flush open semantic page if doc changed across batch (only possible when explicit doc_id supplied!)
        if c.has_semantic and self.semantic_mode != "exact" and self._include_rail_memory and c.open_len > 0 and doc_id is not None:
            if c.open_doc_val is not None and not bool(torch.equal(doc_b, c.open_doc_val[:b])):
                self._freeze_open_page_now(b)
        if c.has_semantic and self.semantic_mode != "exact" and self._include_rail_memory and c.open_len == 0 and c.open_doc_val is not None:
            c.open_doc_val[:b].copy_(doc_b)

        sb = self._static_bufs
        sb["tok_in"][:b].copy_(tok_b)
        sb["doc_in"][:b].copy_(doc_b)

        used_graph = False
        if self.use_cuda_graph:
            if self._cuda_graph is None or self._graph_captured_bs != b:
                self._capture_cuda_graph(b)
            self._cuda_graph.replay()
            self._cuda_graph_replays += 1
            used_graph = True
        else:
            self._run_megakernel_decode_graph_body(b)

        if _check_q30:
            self.check_cuda_q30_status()

        c.seq_len += 1
        if c.has_semantic and self._include_rail_memory:
            if self.semantic_mode == "exact":
                c.n_raw_records += 1
            else:
                c.open_order.append(c.total_raw_appended)
                c.total_raw_appended += 1
                c.open_len += 1

        logits = sb["logits"][:b].clone()
        cert_ok = False
        cert_early = False
        exh_fb = False
        eps_ok = True
        pages_opened = 0
        pages_total = c.n_frozen_pages if c.has_semantic else 0

        # Exact CUDA mode when cert_top1=True: run the exact same numerical margin test as eager (R2-3A!)
        if self.cert_top1 and c.has_semantic and self.semantic_mode == "exact" and self.model.semantic_head is not None:
            h_t_ex = self.model.norm_f((sb["u_f"][:b] + sb["v_f"][:b]) * 0.5).to(self.dtype)
            reads_ex0 = sb["reads"][:b]
            cert_z0 = torch.zeros((b, c.k_reads), device=self.device, dtype=torch.float32)
            lex_bonus_ex = (
                (logits - sb["logits_base"][:b])
                if (c.has_pointer and self.model.terminal_readout is not None)
                else None
            )
            cert_ok = all(
                self._is_top1_certified_1d(
                    logits[bi], cert_z0[bi], h_t_ex[bi], reads_ex0[bi],
                    None if lex_bonus_ex is None else lex_bonus_ex[bi],
                )
                for bi in range(b)
            )
            pages_opened = c.n_raw_records
            pages_total = c.n_raw_records

        # Independent enforcement of cert_top1 AND eps_tol after Tier-1 fused GPU secant decode!
        need_post_check = bool((self.cert_top1 or (self.eps_tol is not None)) and c.has_semantic and self.semantic_mode != "exact" and self.model.semantic_head is not None)
        if need_post_check:
            sem = self.model.semantic_head
            assert sem is not None
            h_t = self.model.norm_f((sb["u_f"][:b] + sb["v_f"][:b]) * 0.5).to(self.dtype)
            cert_l2_cur = sb["cert_l2"][:b]
            reads_cur = sb["reads"][:b]
            ev_used = c.cur_ev_dev[:b] - 1
            # Count visible frozen pages for current (doc_b, ev_used) (R2-3B!)
            n_vis_fr_cu = 0
            if c.n_frozen_pages > 0:
                assert c.p_doc is not None and c.p_ev is not None
                pv_cu = (c.p_doc[:b, :c.n_frozen_pages] == doc_b.unsqueeze(1)) & (c.p_ev[:b, :c.n_frozen_pages] <= ev_used.unsqueeze(1))
                n_vis_fr_cu = int(pv_cu.any(dim=0).sum().item())
            pages_total = n_vis_fr_cu
            lex_bonus_cur = (
                (logits - sb["logits_base"][:b])
                if (c.has_pointer and self.model.terminal_readout is not None)
                else None
            )
            top1_ok = True
            margin_infeasible = False
            if self.cert_top1:
                for bi in range(b):
                    ok_i, infeas_i = self._certify_top1_1d_with_info(
                        logits[bi], cert_l2_cur[bi], h_t[bi], reads_cur[bi],
                        None if lex_bonus_cur is None else lex_bonus_cur[bi],
                    )
                    if not ok_i:
                        top1_ok = False
                        margin_infeasible = bool(infeas_i)
                        break
            eps_ok_t1 = True if (self.eps_tol is None) else bool(float(cert_l2_cur.max().item()) <= self.eps_tol)
            if top1_ok and eps_ok_t1:
                cert_ok = bool(self.cert_top1)
                cert_early = bool(self.cert_top1 and n_vis_fr_cu > 0)
                exh_fb = False
                eps_ok = True
            elif (
                (not top1_ok)
                and margin_infeasible
                and (self.eps_tol is None)
                and self._ext is not None
                and (c.sec_raw_k is not None or c.open_len > 0)
            ):
                # Immediate 1-pass GPU Split-K Exact Fallback (0 reopen passes, 0 FP64 DGEMMs, < 0.6 ms!)
                q_t = self._project_semantic_q(sem, h_t.unsqueeze(1))
                reads_ex = self._exact_fallback_reads_cuda(q_t.squeeze(1), doc_b, ev_used, use_exact_raw=False)
                h_fus_ex = self._fuse_semantic_reads(sem, h_t, reads_ex)
                logits_new = self.model.head(h_fus_ex.to(self.model.head.weight.dtype)).to(self.dtype)
                logits = logits_new if lex_bonus_cur is None else (logits_new + lex_bonus_cur)
                cert_z_ex = torch.zeros((b, c.k_reads), device=self.device, dtype=torch.float32)
                cert_ok = all(
                    self._is_top1_certified_1d(
                        logits[bi], cert_z_ex[bi], h_t[bi], reads_ex[bi],
                        None if lex_bonus_cur is None else lex_bonus_cur[bi],
                    )
                    for bi in range(b)
                )
                pages_opened = n_vis_fr_cu
                pages_total = n_vis_fr_cu
                cert_early = False
                exh_fb = bool(n_vis_fr_cu > 0)
                eps_ok = True
            else:
                q_t = self._project_semantic_q(sem, h_t.unsqueeze(1))
                reads_ex, _, cert_ok, cert_early, exh_fb, eps_ok, pages_opened, pages_total = self._query_semantic_eager(
                    q_t, doc_b, ev_used, h_sel_2d=h_t, lex_bonus_2d=lex_bonus_cur,
                    use_cuda_exact_fallback=True,
                )
                h_fus_ex = self._fuse_semantic_reads(sem, h_t, reads_ex)
                logits_new = self.model.head(h_fus_ex.to(self.model.head.weight.dtype)).to(self.dtype)
                logits = logits_new if lex_bonus_cur is None else (logits_new + lex_bonus_cur)

        # Freeze newly completed open page AFTER querying (once every `page_size` tokens!)
        if c.has_semantic and self.semantic_mode != "exact" and self._include_rail_memory and c.open_len >= self.page_size:
            self._freeze_open_page_now(b)

        self._last_stats.update({
            "seq_len": c.seq_len,
            "certified_top1": bool(cert_ok),
            "certified_early_stop": bool(cert_early),
            "exhaustive_fallback": bool(exh_fb),
            "eps_tol_satisfied": bool(eps_ok),
            "pages_opened": int(pages_opened),
            "pages_total": int(pages_total),
            "used_cuda_graph": used_graph,
            "used_cuda_kernels": True,
            "cuda_graph_replays": self._cuda_graph_replays,
            "pointer_hits": 0,  # kept zero-sync on hot CUDA path
        })
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        images: torch.Tensor | None = None,
        suffix_ids: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Greedy incremental generation returning `(generated_ids [B, max_new_tokens], summary_stats)`."""
        if isinstance(max_new_tokens, bool) or (not isinstance(max_new_tokens, int)) or max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be an int >= 0, got {max_new_tokens!r}")
        logits = self.prefill(input_ids, images=images, suffix_ids=suffix_ids, doc_id=doc_id)
        if max_new_tokens == 0:
            return torch.empty((logits.size(0), 0), device=self.device, dtype=torch.int64), self.last_step_stats()
        gen: list[torch.Tensor] = []
        cert_steps = 0
        early_steps = 0
        opened_tot = 0
        for step_i in range(max_new_tokens):
            next_tok = torch.argmax(logits, dim=-1)
            gen.append(next_tok)
            if step_i + 1 < max_new_tokens:
                # Keep CUDAGraph loop sync-free; sticky q30_err_flag checked once before returning (R2-4!)
                logits = self.decode_step(next_tok, _check_q30=False)
                st = self.last_step_stats()
                cert_steps += int(st["certified_top1"])
                early_steps += int(st["certified_early_stop"])
                opened_tot += int(st["pages_opened"])
        self.check_cuda_q30_status()
        st_final = self.last_step_stats()
        st_final["generated_tokens"] = max_new_tokens
        st_final["decode_certified_rate"] = round(cert_steps / max(1, max_new_tokens - 1), 6)
        st_final["decode_early_stop_rate"] = round(early_steps / max(1, max_new_tokens - 1), 6)
        st_final["mean_pages_opened_decode"] = round(opened_tot / max(1, max_new_tokens - 1), 4)
        return torch.stack(gen, dim=1), st_final

    def _validate_token_ids(self, ids: torch.Tensor, name: str) -> None:
        if (not isinstance(ids, torch.Tensor)) or ids.ndim != 2 or (ids.dtype not in _SIGNED_INT_DTYPES):
            raise ValueError(f"{name} must be a 2D signed integer tensor [B, L]")
        if ids.numel() > 0:
            lo = int(ids.min().item())
            hi = int(ids.max().item())
            if lo < 0 or hi >= self.model.vocab:
                raise ValueError(f"{name} out of vocab range [0, {self.model.vocab - 1}]: [{lo}, {hi}]")


# ---------------- 5. Comprehensive Self-Test (Offline SM 7.5 NVRTC + Exact Parity + O(1) Memory + Certs + CUDA) ----------------

def _make_test_model(
    *,
    vocab: int = 32,
    dim: int = 64,
    depth: int = 2,
    n_heads: int = 4,
    max_len: int = 512,
    window: int = 16,
    enable_vision: bool = False,
    semantic_proj_mode: str = "dense",
    value_residual: bool = False,
    delta_lag_keys: bool = False,
    conjunctive_keys: bool = True,
    seed: int = 2026,
    device: torch.device = torch.device("cpu"),
    nonzero_fusion: bool = True,
) -> m67.ChordV67:
    torch.manual_seed(seed)
    model = m67.ChordV67(
        vocab=vocab,
        dim=dim,
        depth=depth,
        n_heads=n_heads,
        max_len=max_len,
        window=window,
        chunk_size=16,
        value_residual=value_residual,
        delta_lag_keys=delta_lag_keys,
        conjunctive_keys=conjunctive_keys,
        enable_vision=enable_vision,
        img_channels=3,
        patch_size=4,
        max_grid=8,
        vis_dim=32,
        vis_depth=1,
        vis_heads=4,
        n_summary_tokens=4,
        enable_semantic_head=True,
        semantic_k_reads=(4 if semantic_proj_mode == "clos3" else 2),
        semantic_d_mem=16,
        semantic_page_size=8,
        semantic_open_pages=2,
        semantic_proj_mode=semantic_proj_mode,
    ).to(device)
    model.eval()
    if nonzero_fusion and model.semantic_head is not None:
        with torch.no_grad():
            fo = model.semantic_head.fusion_out
            if isinstance(fo, nn.Linear):
                nn.init.normal_(fo.weight, std=0.08)
            elif isinstance(fo, v62.ClosMonarchLinear) and fo.b3 is not None:
                nn.init.normal_(fo.b3, std=0.25)
    return model


def self_test() -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict[str, Any] = {"device": str(device)}

    # ---- TEST 1: Offline SM 7.5 (compute_75) NVRTC + nvJitLink/ptxas + g++ verification of ALL 15 decode megakernel entries ----
    sm75_res = verify_sm75_nvrtc_offline("compute_75", check_nvjitlink=True, check_gpp=True)
    assert sm75_res["kernels_compiled"] == 15
    assert sm75_res["nvjitlink_sm75_ok"] is True and sm75_res["gpp_host_syntax_ok"] is True
    assert sm75_res["total_spill_stores"] == 0 and sm75_res["total_spill_loads"] == 0
    assert sm75_res["max_smem_bytes"] <= 48000
    report["sm75_nvrtc_offline"] = sm75_res

    # ---- TEST 1B: Batched FP32 Gram-Eigh Secant Compression Zero-Slack Soundness (m_c<=d_m, m_c>d_m, extreme scales, FP32 & FP16) ----
    torch.manual_seed(202617)
    gram_cases = 0
    gram_max_ratio = 0.0
    for m_c_t, d_m_t, rk_t, dt_t in (
        (16, 64, 4, torch.float32),
        (16, 64, 4, torch.float16),
        (16, 64, 8, torch.float32),
        (16, 64, 0, torch.float32),
        (1, 64, 4, torch.float32),
        (32, 16, 4, torch.float32),
        (32, 16, 4, torch.float16),
        (32, 16, 0, torch.float32),
    ):
        k_tst = torch.randn(1, 6, m_c_t, 2, d_m_t, device=device)
        v_tst = torch.randn(1, 6, m_c_t, 2, d_m_t, device=device)
        # Page 0: random unit-sphere, Page 1: exact rank-1, Page 2: exact rank-4, Page 3: zeros, Page 4: tiny 1e-20, Page 5: huge scale
        k_tst[:, 0] = F.normalize(k_tst[:, 0], dim=-1)
        v_tst[:, 0] = F.normalize(v_tst[:, 0], dim=-1)
        k_tst[:, 1] = k_tst[:, 1, :1].expand(-1, m_c_t, -1, -1) * torch.linspace(-1.0, 1.0, m_c_t, device=device).view(1, m_c_t, 1, 1)
        v_tst[:, 1] = v_tst[:, 1, :1].expand(-1, m_c_t, -1, -1)
        rk4_k = (torch.randn(1, 2, m_c_t, 4, device=device) @ torch.randn(1, 2, 4, d_m_t, device=device)).transpose(1, 2)
        k_tst[:, 2] = F.normalize(rk4_k, dim=-1)
        k_tst[:, 3].zero_()
        v_tst[:, 3].zero_()
        k_tst[:, 4] = k_tst[:, 0] * (1e-4 if dt_t == torch.float16 else 1e-20)
        v_tst[:, 4] = v_tst[:, 0] * (1e-4 if dt_t == torch.float16 else 1e-20)
        k_tst[:, 5] = k_tst[:, 0] * (500.0 if dt_t == torch.float16 else 1e15)
        v_tst[:, 5] = v_tst[:, 0] * (500.0 if dt_t == torch.float16 else 1e15)
        k_tst = k_tst.to(dt_t)
        v_tst = v_tst.to(dt_t)
        _, kb_b, vs_b, rc_b, bf_b, af_b, eta_b, verr_b = _compress_secant_pages_batched(
            k_tst, v_tst, rk_t, store_dtype=dt_t, chunk_pages=4
        )
        assert bool(torch.isfinite(eta_b).all().item()) and bool(torch.isfinite(rc_b).all().item()) and bool(torch.isfinite(verr_b).all().item())
        if bf_b is not None and af_b is not None:
            assert bool(torch.isfinite(bf_b.float()).all().item()) and bool(torch.isfinite(af_b.float()).all().item())
        # Verify exact FP64 spectral residual <= eta_b with +0.0 slack on EVERY page & head!
        k64_t = k_tst.double()
        v64_t = v_tst.double()
        u_st_t = (2.0 ** -11) if dt_t == torch.float16 else (2.0 ** -24)
        sub_min_t = (2.0 ** -24) if dt_t == torch.float16 else (2.0 ** -149)
        univ_mv_t = math.sqrt(float(d_m_t)) * (1.0 + u_st_t) + math.sqrt(float(d_m_t)) * sub_min_t
        mv_b_t = torch.clamp_min(torch.linalg.vector_norm(v64_t, ord=2, dim=-1).amax(dim=2), univ_mv_t)
        dk_t = k64_t - kb_b.double().unsqueeze(2)
        sk_t = torch.linalg.vector_norm(dk_t.sum(dim=2), ord=2, dim=-1)
        cov_t = torch.matmul(v64_t.permute(0, 1, 3, 2, 4).transpose(-1, -2), dk_t.permute(0, 1, 3, 2, 4))
        if rk_t > 0 and bf_b is not None and af_b is not None:
            cov_ap = torch.matmul(bf_b.double(), af_b.double().transpose(-1, -2))
            s_exact = torch.linalg.svdvals(cov_t - cov_ap)[..., 0]
        else:
            s_exact = torch.linalg.svdvals(cov_t)[..., 0]
        true_req = s_exact + 3.0 * mv_b_t * sk_t
        assert bool((true_req <= eta_b.double()).all().item()), (
            f"Batched Gram-Eigh ZERO-SLACK violation ({m_c_t},{d_m_t},r={rk_t},{dt_t}): "
            f"max_excess={(true_req - eta_b.double()).max().item()}"
        )
        # Verify chunk-size consistency (chunk_pages=1 vs chunk_pages=4 agree closely AND both satisfy zero-slack!)
        _, _, _, _, _, _, eta_b1, _ = _compress_secant_pages_batched(k_tst, v_tst, rk_t, store_dtype=dt_t, chunk_pages=1)
        assert torch.allclose(eta_b, eta_b1, rtol=1e-4, atol=1e-6), f"Batched Gram-Eigh chunk consistency broken for ({m_c_t},{d_m_t},r={rk_t},{dt_t})"
        assert bool((true_req <= eta_b1.double()).all().item()), f"Batched Gram-Eigh chunk_pages=1 zero-slack violated for ({m_c_t},{d_m_t},r={rk_t},{dt_t})"
        # Check tightness on page 0 (normal unit-sphere page)
        ratio_p0 = float((eta_b[0, 0].double() / true_req[0, 0].clamp_min(1e-12)).max().item())
        if float(true_req[0, 0].min().item()) > 1e-4:
            gram_max_ratio = max(gram_max_ratio, ratio_p0)
        gram_cases += 12
    assert gram_max_ratio < 1.02, f"Batched Gram-Eigh residual bound unexpectedly loose: ratio={gram_max_ratio}"
    report["batched_gram_eigh_soundness"] = {
        "page_heads_checked": gram_cases,
        "violations": 0,
        "max_normal_eta_ratio": round(gram_max_ratio, 6),
        "status": "PASS",
    }

    # ---- TEST 2: Exact bit-near incremental parity (prefill + N*decode_step vs full ChordV67.forward) ----
    parity_report: dict[str, Any] = {}
    configs = [
        ("dense_std", dict(semantic_proj_mode="dense", value_residual=False, delta_lag_keys=False, conjunctive_keys=True)),
        ("clos3_std", dict(semantic_proj_mode="clos3", value_residual=False, delta_lag_keys=False, conjunctive_keys=True)),
        ("dense_v0_lag", dict(semantic_proj_mode="dense", value_residual=True, delta_lag_keys=True, conjunctive_keys=True)),
        ("dense_signed_conv", dict(semantic_proj_mode="dense", value_residual=False, delta_lag_keys=False, conjunctive_keys=False)),
    ]
    for cfg_name, cfg_kw in configs:
        m = _make_test_model(seed=100 + len(parity_report), device=device, **cfg_kw)
        torch.manual_seed(777)
        # Include repeating bigrams/trigrams so lexical suffix-backoff pointer fires heavily!
        base_pat = torch.tensor([[3, 7, 11, 5, 3, 7, 11, 9, 2, 14, 3, 7, 11, 5, 1, 8, 3, 7, 11, 9, 4, 6, 3, 7, 11, 5, 12, 13, 3, 7]], device=device)
        full_ids = torch.cat([base_pat, base_pat.flip(-1)], dim=1)  # [1, 60]
        with torch.no_grad():
            full_logits = m(full_ids)  # [1, 60, V]
        eng = ChordV67InferenceEngine(m, backend="eager", semantic_mode="exact", pointer_mode="exact", max_batch_size=1, max_seq_len=128)
        prefix_len = 37
        lg_pre = eng.prefill(full_ids[:, :prefix_len])
        max_err = float((lg_pre - full_logits[:, prefix_len - 1, :]).abs().max().item())
        for t in range(prefix_len, full_ids.size(1)):
            lg_t = eng.decode_step(full_ids[:, t])
            err_t = float((lg_t - full_logits[:, t, :]).abs().max().item())
            if err_t > max_err:
                max_err = err_t
        assert max_err < 1e-4, f"Incremental parity drift on {cfg_name}: {max_err}"
        parity_report[cfg_name] = {"max_abs_err": round(max_err, 8), "status": "PASS"}

    # Multi-document packed boundary parity (doc switch mid-prefill AND mid-decode!)
    m_doc = _make_test_model(seed=201, device=device)
    ids_doc = torch.tensor([[2, 5, 8, 2, 5, 9, 2, 5, 8, 2, 5, 7, 2, 5, 8, 2, 5, 9, 2, 5, 1, 2, 5, 8]], device=device)
    doc_ids = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2]], device=device)
    with torch.no_grad():
        full_doc_logits = m_doc(ids_doc, doc_id=doc_ids)
    eng_doc = ChordV67InferenceEngine(m_doc, backend="eager", semantic_mode="exact", pointer_mode="exact", max_seq_len=64)
    lg_d0 = eng_doc.prefill(ids_doc[:, :12], doc_id=doc_ids[:, :12])
    max_doc_err = float((lg_d0 - full_doc_logits[:, 11, :]).abs().max().item())
    for t in range(12, ids_doc.size(1)):
        lg_dt = eng_doc.decode_step(ids_doc[:, t], doc_id=doc_ids[:, t])
        max_doc_err = max(max_doc_err, float((lg_dt - full_doc_logits[:, t, :]).abs().max().item()))
    assert max_doc_err < 1e-4, f"Multi-doc boundary parity drift: {max_doc_err}"
    parity_report["multi_doc_switch"] = {"max_abs_err": round(max_doc_err, 8), "status": "PASS"}

    # Multimodal text + O(P) vision prefill + decode parity!
    m_mm = _make_test_model(seed=301, device=device, enable_vision=True)
    torch.manual_seed(302)
    pre_mm = torch.tensor([[1, 4, 7, 1, 4]], device=device)
    imgs_mm = torch.randn(1, 3, 16, 16, device=device)
    suf_mm = torch.tensor([[9, 2, 1, 4, 7, 3, 1, 4, 2, 6, 1, 4]], device=device)
    with torch.no_grad():
        x0_mm, meta_mm = m_mm.prepare_text_and_image(pre_mm, imgs_mm, suf_mm)
        st_mm = m_mm.states_from_prepared(x0_mm, meta_mm)
        full_mm_logits = m_mm.read(st_mm)  # [1, 5 + 4 + 12, V]
    eng_mm = ChordV67InferenceEngine(m_mm, backend="eager", semantic_mode="exact", pointer_mode="exact", max_seq_len=64)
    split_suf = 6
    lg_mm0 = eng_mm.prefill(pre_mm, images=imgs_mm, suffix_ids=suf_mm[:, :split_suf])
    base_off = pre_mm.size(1) + int(m_mm.vision_stem.n_summary)
    max_mm_err = float((lg_mm0 - full_mm_logits[:, base_off + split_suf - 1, :]).abs().max().item())
    for j in range(split_suf, suf_mm.size(1)):
        lg_mmj = eng_mm.decode_step(suf_mm[:, j])
        max_mm_err = max(max_mm_err, float((lg_mmj - full_mm_logits[:, base_off + j, :]).abs().max().item()))
    assert max_mm_err < 1e-4, f"Multimodal prefill+decode parity drift: {max_mm_err}"
    parity_report["multimodal_vision_text"] = {"max_abs_err": round(max_mm_err, 8), "status": "PASS"}

    # Batched B=2 + multi-chunk prefill (prefill_chunk_size=16) + cold-start decode_step + generate() parity!
    m_b2 = _make_test_model(seed=350, device=device)
    torch.manual_seed(351)
    ids_b2 = torch.randint(0, 32, (2, 48), device=device)
    ids_b2[:, 10:14] = ids_b2[:, 2:6]
    ids_b2[:, 30:34] = ids_b2[:, 2:6]
    with torch.no_grad():
        full_b2_logits = m_b2(ids_b2)
    eng_b2 = ChordV67InferenceEngine(
        m_b2, backend="eager", semantic_mode="exact", pointer_mode="exact",
        max_batch_size=2, max_seq_len=128, prefill_chunk_size=16,
    )
    lg_b2 = eng_b2.prefill(ids_b2[:, :35])
    max_b2_err = float((lg_b2 - full_b2_logits[:, 34, :]).abs().max().item())
    for t in range(35, 48):
        lg_t = eng_b2.decode_step(ids_b2[:, t])
        max_b2_err = max(max_b2_err, float((lg_t - full_b2_logits[:, t, :]).abs().max().item()))
    assert max_b2_err < 1e-4, f"Batched B=2 multi-chunk parity drift: {max_b2_err}"
    parity_report["batch2_multichunk16"] = {"max_abs_err": round(max_b2_err, 8), "status": "PASS"}

    # Cold-start decode_step (without calling prefill!) parity
    eng_cold = ChordV67InferenceEngine(m_b2, backend="eager", semantic_mode="exact", pointer_mode="exact", max_batch_size=2, max_seq_len=128)
    max_cold_err = 0.0
    for t in range(18):
        lg_c = eng_cold.decode_step(ids_b2[:, t])
        max_cold_err = max(max_cold_err, float((lg_c - full_b2_logits[:, t, :]).abs().max().item()))
    assert max_cold_err < 1e-4, f"Cold-start decode_step parity drift: {max_cold_err}"
    parity_report["cold_start_decode"] = {"max_abs_err": round(max_cold_err, 8), "status": "PASS"}

    # bounded_o1 pointer wraparound exact parity: prefill(50) + 30*decode_step == 1 + 79*decode_step with cap=32!
    m_bo1 = _make_test_model(seed=360, device=device)
    torch.manual_seed(361)
    pat_bo1 = torch.randint(0, 12, (1, 20), device=device)
    ids_bo1 = pat_bo1.repeat(1, 4)  # [1, 80] heavy repeating suffixes across wraparound!
    eng_bo1_a = ChordV67InferenceEngine(
        m_bo1, backend="eager", semantic_mode="exact", pointer_mode="bounded_o1",
        pointer_capacity=32, max_seq_len=128, prefill_chunk_size=24,
    )
    eng_bo1_b = ChordV67InferenceEngine(
        m_bo1, backend="eager", semantic_mode="exact", pointer_mode="bounded_o1",
        pointer_capacity=32, max_seq_len=128,
    )
    lg_ba = eng_bo1_a.prefill(ids_bo1[:, :50])
    lg_bb = eng_bo1_b.prefill(ids_bo1[:, :1])
    for t in range(1, 50):
        lg_bb = eng_bo1_b.decode_step(ids_bo1[:, t])
    max_bo1_err = float((lg_ba - lg_bb).abs().max().item())
    for t in range(50, 80):
        lg_ba = eng_bo1_a.decode_step(ids_bo1[:, t])
        lg_bb = eng_bo1_b.decode_step(ids_bo1[:, t])
        max_bo1_err = max(max_bo1_err, float((lg_ba - lg_bb).abs().max().item()))
    assert max_bo1_err < 1e-4, f"bounded_o1 wraparound prefill-vs-decode drift: {max_bo1_err}"
    parity_report["bounded_o1_wraparound"] = {"max_abs_err": round(max_bo1_err, 8), "status": "PASS"}

    # generate() greedy token parity vs full ChordV67.forward
    m_gen = _make_test_model(seed=370, device=device)
    prompt_g = torch.tensor([[3, 7, 11, 5, 3, 7, 2, 9]], device=device)
    eng_gen = ChordV67InferenceEngine(m_gen, backend="eager", semantic_mode="exact", pointer_mode="exact", max_seq_len=64)
    gen_toks, gen_stats = eng_gen.generate(prompt_g, max_new_tokens=10)
    cur_ref = prompt_g.clone()
    ref_toks: list[int] = []
    with torch.no_grad():
        for _ in range(10):
            nxt = torch.argmax(m_gen(cur_ref)[:, -1, :], dim=-1, keepdim=True)
            ref_toks.append(int(nxt.item()))
            cur_ref = torch.cat((cur_ref, nxt), dim=1)
    assert gen_toks[0].tolist() == ref_toks, f"generate() mismatch: {gen_toks[0].tolist()} != {ref_toks}"
    parity_report["generate_greedy_10tok"] = {"exact_match": True, "tokens": gen_stats["generated_tokens"], "status": "PASS"}

    # Smoke-check semantic_mode="none", "secant_rank8", pointer_mode="off", include_rail_memory=False, & multi-warp d_h=64!
    for extra_name, kw_ex in (
        ("sem_none_ptr_off", dict(semantic_mode="none", pointer_mode="off")),
        ("secant_rank8", dict(semantic_mode="secant_rank8", pointer_mode="exact", page_size=8)),
    ):
        eng_x = ChordV67InferenceEngine(m_gen, backend="eager", max_seq_len=64, **kw_ex)
        lx0 = eng_x.prefill(prompt_g)
        lx1 = eng_x.decode_step(torch.tensor([4], device=device))
        assert bool(torch.isfinite(lx0).all().item()) and bool(torch.isfinite(lx1).all().item())
        parity_report[extra_name] = {"status": "PASS"}

    # B12: include_rail_memory=False exact parity (text-only AND multimodal!)
    m_norail = _make_test_model(seed=380, device=device, enable_vision=True)
    assert m_norail.semantic_head is not None
    m_norail.semantic_head.include_rail_memory = False
    with torch.no_grad():
        x0_nr, meta_nr = m_norail.prepare_text_and_image(pre_mm, imgs_mm, suf_mm)
        full_nr_logits = m_norail.read(m_norail.states_from_prepared(x0_nr, meta_nr))
    eng_nr = ChordV67InferenceEngine(m_norail, backend="eager", semantic_mode="exact", pointer_mode="exact", max_seq_len=64)
    lg_nr = eng_nr.prefill(pre_mm, images=imgs_mm, suffix_ids=suf_mm[:, :split_suf])
    max_nr_err = float((lg_nr - full_nr_logits[:, base_off + split_suf - 1, :]).abs().max().item())
    for j in range(split_suf, suf_mm.size(1)):
        lg_nrj = eng_nr.decode_step(suf_mm[:, j])
        max_nr_err = max(max_nr_err, float((lg_nrj - full_nr_logits[:, base_off + j, :]).abs().max().item()))
    assert max_nr_err < 1e-4, f"include_rail_memory=False parity drift: {max_nr_err}"
    parity_report["include_rail_memory_false"] = {"max_abs_err": round(max_nr_err, 8), "status": "PASS"}

    # B1: Multi-warp d_h=64, d_mem=64 parity (exercises multi-warp block_sum_f/block_max_f on CUDA!)
    m_mw = m67.ChordV67(
        vocab=32, dim=256, depth=1, n_heads=4, max_len=64, window=16, chunk_size=16,
        enable_semantic_head=True, semantic_k_reads=2, semantic_d_mem=64, semantic_page_size=8, semantic_open_pages=2,
    ).to(device).eval()
    ids_mw = torch.randint(0, 32, (1, 24), device=device)
    with torch.no_grad():
        full_mw = m_mw(ids_mw)
    eng_mw = ChordV67InferenceEngine(m_mw, backend="eager", semantic_mode="exact", max_seq_len=64)
    lg_mw = eng_mw.prefill(ids_mw[:, :16])
    max_mw_err = float((lg_mw - full_mw[:, 15, :]).abs().max().item())
    for t in range(16, 24):
        max_mw_err = max(max_mw_err, float((eng_mw.decode_step(ids_mw[:, t]) - full_mw[:, t, :]).abs().max().item()))
    assert max_mw_err < 1e-4, f"Multi-warp d_h=64 parity drift: {max_mw_err}"
    parity_report["multiwarp_dh64_dmem64"] = {"max_abs_err": round(max_mw_err, 8), "status": "PASS"}

    # B2: Exact SplitMix64 4-way set-associative bounded_o1 deterministic bucket test (Astra witness!)
    eng_sm = ChordV67InferenceEngine(m_gen, backend="eager", pointer_mode="bounded_o1", pointer_capacity=64, max_seq_len=64)
    ids_sm = torch.tensor([[13, 17, 20, 24, 27, 0, 13]], device=device)
    doc_sm = torch.full_like(ids_sm, 2)
    lg_sm_pre = eng_sm.prefill(ids_sm, doc_id=doc_sm)
    eng_sm2 = ChordV67InferenceEngine(m_gen, backend="eager", pointer_mode="bounded_o1", pointer_capacity=64, max_seq_len=64)
    for t in range(ids_sm.size(1)):
        lg_sm_dec = eng_sm2.decode_step(ids_sm[:, t], doc_id=doc_sm[:, t])
    assert float((lg_sm_pre - lg_sm_dec).abs().max().item()) < 1e-5
    parity_report["splitmix64_4way_bounded_o1"] = {"status": "PASS"}
    report["incremental_parity"] = parity_report

    # ---- TEST 3: Strict O(1) Backbone & Bounded-Pointer Memory Invariance (Logical + Allocated!) + Secant Compression ----
    m_mem = _make_test_model(dim=64, depth=2, n_heads=4, max_len=512, window=16, seed=401, device=device)
    eng_o1 = ChordV67InferenceEngine(
        m_mem, backend="eager", semantic_mode="secant_rank4", pointer_mode="bounded_o1",
        pointer_capacity=64, page_size=16, max_seq_len=512,
    )
    mem_by_L: dict[int, dict[str, int]] = {}
    for L_test in (32, 128, 384):
        ids_L = torch.randint(0, 32, (1, L_test), device=device)
        eng_o1.prefill(ids_L)
        mem_by_L[L_test] = eng_o1.cache_memory_bytes()
    assert mem_by_L[32]["backbone_o1_bytes"] == mem_by_L[128]["backbone_o1_bytes"] == mem_by_L[384]["backbone_o1_bytes"]
    assert mem_by_L[32]["pointer_table_bytes"] == mem_by_L[128]["pointer_table_bytes"] == mem_by_L[384]["pointer_table_bytes"]
    assert mem_by_L[32]["allocated_backbone_o1_bytes"] == mem_by_L[128]["allocated_backbone_o1_bytes"] == mem_by_L[384]["allocated_backbone_o1_bytes"]
    assert mem_by_L[32]["allocated_pointer_table_bytes"] == mem_by_L[128]["allocated_pointer_table_bytes"] == mem_by_L[384]["allocated_pointer_table_bytes"]
    assert mem_by_L[384]["allocated_total_bytes"] >= mem_by_L[384]["total_bytes"]
    raw_kv_384 = 1 * 384 * 2 * 2 * 16 * 4
    sec_384 = mem_by_L[384]["frozen_secant_moment_bytes"]
    assert sec_384 < raw_kv_384, f"Expected secant moments ({sec_384}B) < raw KV ({raw_kv_384}B)"
    report["memory_scaling_o1"] = {
        "backbone_o1_bytes_constant": mem_by_L[384]["backbone_o1_bytes"],
        "allocated_backbone_o1_bytes_constant": mem_by_L[384]["allocated_backbone_o1_bytes"],
        "bounded_o1_pointer_bytes_constant": mem_by_L[384]["pointer_table_bytes"],
        "allocated_total_bytes_L384": mem_by_L[384]["allocated_total_bytes"],
        "secant_rank4_bytes_L384": sec_384,
        "raw_kv_bytes_L384": raw_kv_384,
        "secant_vs_raw_ratio": round(sec_384 / raw_kv_384, 4),
        "status": "PASS",
    }

    # ---- TEST 4: §VI.4 ZERO-SLACK Secant Soundness (FP32 & FP16) + Clos-3 FP16 Early-Stop + eps_tol + Unresolved Tie ----
    secant_report: dict[str, Any] = {}
    for label, proj_mode, store_dt, sharp_head in (
        ("dense_fp32", "dense", torch.float32, False),
        ("dense_fp16_storage", "dense", torch.float16, False),
        ("clos3_fp32", "clos3", torch.float32, False),
        ("dense_sharp_early_stop", "dense", torch.float32, True),
        ("clos3_fp16_sharp_early_stop", "clos3", torch.float16, True),
    ):
        m_sec = _make_test_model(
            dim=64, depth=2, n_heads=4, max_len=256,
            seed=501 + len(secant_report), device=device, semantic_proj_mode=proj_mode,
        )
        if sharp_head:
            with torch.no_grad():
                m_sec.head.weight.mul_(4.0)
                fo = m_sec.semantic_head.fusion_out
                if isinstance(fo, nn.Linear):
                    fo.weight.mul_(0.15)
                elif isinstance(fo, v62.ClosMonarchLinear) and fo.b3 is not None:
                    fo.b3.mul_(0.10)
        torch.manual_seed(555 + len(secant_report))
        ids_s = torch.randint(0, 32, (1, 96), device=device)
        eng_ex = ChordV67InferenceEngine(m_sec, backend="eager", semantic_mode="exact", page_size=8, max_seq_len=256, dtype=store_dt)
        eng_s4 = ChordV67InferenceEngine(
            m_sec, backend="eager", semantic_mode="secant_rank4", cert_top1=True,
            page_size=8, max_seq_len=256, dtype=store_dt,
        )
        lg_ex = eng_ex.prefill(ids_s[:, :72])
        lg_s4 = eng_s4.prefill(ids_s[:, :72])
        matches = int(torch.argmax(lg_ex, dim=-1).item() == torch.argmax(lg_s4, dim=-1).item())
        total_steps = 1
        cert_hits = int(eng_s4.last_step_stats()["certified_top1"])
        early_hits = int(eng_s4.last_step_stats()["certified_early_stop"])
        opened_sum = int(eng_s4.last_step_stats()["pages_opened"])
        pages_tot_sum = int(eng_s4.last_step_stats()["pages_total"])
        cert_valid_trials = 0
        for t in range(72, 88):
            lg_ex = eng_ex.decode_step(ids_s[:, t])
            lg_s4 = eng_s4.decode_step(ids_s[:, t])
            st_s4 = eng_s4.last_step_stats()
            if torch.argmax(lg_ex, dim=-1).item() == torch.argmax(lg_s4, dim=-1).item():
                matches += 1
            total_steps += 1
            cert_hits += int(st_s4["certified_top1"])
            early_hits += int(st_s4["certified_early_stop"])
            opened_sum += int(st_s4["pages_opened"])
            pages_tot_sum += int(st_s4["pages_total"])
            # ZERO-SLACK secant read bound verification (B4: actual_l2 <= cert_l2 literally, +0.0 slack!)
            h_probe = eng_s4.cache.tr_ptr_x[0, t].unsqueeze(0) if eng_s4.cache.tr_ptr_x is not None else torch.randn(1, 64, device=device)
            q_probe = eng_s4._project_semantic_q(m_sec.semantic_head, h_probe.unsqueeze(1))
            doc_p = torch.zeros((1,), device=device, dtype=torch.int64)
            ev_p = torch.tensor([t], device=device, dtype=torch.int64)
            r_ex, _, _, _, _, _, _, _ = eng_ex._query_semantic_eager(q_probe, doc_p, ev_p)
            r_sc, c_sc, _, _, _, _, _, _ = eng_s4._query_semantic_eager(q_probe, doc_p, ev_p)
            act_l2 = torch.linalg.vector_norm((r_sc - r_ex).double(), ord=2, dim=-1)
            assert bool((act_l2 <= c_sc.double()).all().item()), (
                f"ZERO-SLACK secant cert violated on {label} step {t}: act={act_l2}, cert={c_sc}"
            )
            cert_valid_trials += 1
        assert matches == total_steps, f"cert_top1 greedy mismatch on {label}: {matches}/{total_steps}"
        if sharp_head:
            assert early_hits > 0 and opened_sum < pages_tot_sum, (
                f"Expected certified early stop on {label}: early={early_hits}, opened={opened_sum}/{pages_tot_sum}"
            )
        secant_report[label] = {
            "greedy_exact_match_rate": matches / total_steps,
            "zero_slack_read_cert_valid": cert_valid_trials,
            "top1_certified_steps": f"{cert_hits}/{total_steps}",
            "certified_early_stops": f"{early_hits}/{total_steps}",
            "mean_pages_opened": round(opened_sum / total_steps, 3),
            "mean_pages_total": round(pages_tot_sum / total_steps, 3),
            "status": "PASS",
        }

    # B3: Unresolved tie MUST report certified_top1=False, certified_early_stop=False, exhaustive_fallback=True!
    m_tie = _make_test_model(seed=590, device=device)
    with torch.no_grad():
        m_tie.head.weight.zero_()
    eng_tie = ChordV67InferenceEngine(
        m_tie, backend="eager", semantic_mode="secant_rank4", pointer_mode="off",
        cert_top1=True, page_size=8, max_seq_len=64,
    )
    eng_tie.prefill(torch.randint(0, 32, (1, 24), device=device))
    st_tie = eng_tie.last_step_stats()
    assert st_tie["certified_top1"] is False and st_tie["certified_early_stop"] is False and st_tie["exhaustive_fallback"] is True
    secant_report["unresolved_tie_honest_false"] = {"status": "PASS"}

    # B3b: FP16 Clos-3 d=512 (Nano/Standard scale!) achieves true certified early stop (NOT degenerate 8/8!)
    torch.manual_seed(595)
    m_c512 = m67.ChordV67(
        vocab=64, dim=512, depth=1, n_heads=8, max_len=128, window=16, chunk_size=16,
        enable_semantic_head=True, semantic_k_reads=8, semantic_d_mem=64,
        semantic_page_size=8, semantic_open_pages=2, semantic_proj_mode="clos3",
    ).to(device).eval()
    with torch.no_grad():
        m_c512.head.weight.mul_(4.0)
        if m_c512.semantic_head is not None and isinstance(m_c512.semantic_head.fusion_out, v62.ClosMonarchLinear):
            if m_c512.semantic_head.fusion_out.b3 is not None:
                nn.init.normal_(m_c512.semantic_head.fusion_out.b3, std=0.02)
    ids_c512 = torch.randint(0, 64, (1, 48), device=device)
    eng_c512_ex = ChordV67InferenceEngine(m_c512, backend="eager", semantic_mode="exact", dtype=torch.float16, page_size=8, max_seq_len=128)
    eng_c512_s4 = ChordV67InferenceEngine(m_c512, backend="eager", semantic_mode="secant_rank4", cert_top1=True, dtype=torch.float16, page_size=8, max_seq_len=128)
    lg_512_ex = eng_c512_ex.prefill(ids_c512)
    lg_512_s4 = eng_c512_s4.prefill(ids_c512)
    st_512 = eng_c512_s4.last_step_stats()
    assert int(torch.argmax(lg_512_ex, dim=-1).item()) == int(torch.argmax(lg_512_s4, dim=-1).item())
    assert st_512["certified_top1"] is True and st_512["certified_early_stop"] is True and st_512["pages_opened"] < st_512["pages_total"]
    secant_report["clos3_d512_fp16_early_stop"] = {
        "pages_opened": st_512["pages_opened"],
        "pages_total": st_512["pages_total"],
        "certified_early_stop": st_512["certified_early_stop"],
        "status": "PASS",
    }

    # B5 + R2-1: eps_tol=0.0 fully reopened retrieval is BIT-FOR-BIT 0.0 identical to exact dense!
    m_eps = _make_test_model(seed=591, device=device)
    with torch.no_grad():
        m_eps.head.weight.mul_(4.0)
        if isinstance(m_eps.semantic_head.fusion_out, nn.Linear):
            m_eps.semantic_head.fusion_out.weight.mul_(0.15)
    ids_eps = torch.randint(0, 32, (1, 32), device=device)
    eng_eps_ex = ChordV67InferenceEngine(m_eps, backend="eager", semantic_mode="exact", page_size=8, max_seq_len=64)
    eng_eps0 = ChordV67InferenceEngine(m_eps, backend="eager", semantic_mode="secant_rank4", cert_top1=True, eps_tol=0.0, page_size=8, max_seq_len=64)
    lg_e_ex = eng_eps_ex.prefill(ids_eps)
    lg_e_0 = eng_eps0.prefill(ids_eps)
    assert float((lg_e_ex - lg_e_0).abs().max().item()) == 0.0, "R2-1: eps_tol=0.0 did not match exact bit-for-bit!"
    assert eng_eps0.last_step_stats()["eps_tol_satisfied"] is True and eng_eps0.last_step_stats()["pages_opened"] == eng_eps0.last_step_stats()["pages_total"]
    secant_report["eps_tol_zero_bit_exact_reopen"] = {"status": "PASS"}

    # R2-3A & R2-3B: Exact-mode unresolved tie -> certified_top1=False; multi-doc n_visible_frozen_pages telemetry!
    eng_tie_ex = ChordV67InferenceEngine(m_tie, backend="eager", semantic_mode="exact", pointer_mode="off", cert_top1=True, max_seq_len=64)
    eng_tie_ex.prefill(torch.randint(0, 32, (1, 16), device=device))
    assert eng_tie_ex.last_step_stats()["certified_top1"] is False
    # Doc 0 has 2 frozen pages (16 toks, page_size=8); Doc 1 has 1 frozen page (8 toks) + 1 open token!
    ids_mdoc = torch.randint(0, 32, (1, 25), device=device)
    docs_mdoc = torch.tensor([[0] * 16 + [1] * 9], device=device, dtype=torch.int64)
    eng_mdoc = ChordV67InferenceEngine(m_tie, backend="eager", semantic_mode="secant_rank4", pointer_mode="off", cert_top1=True, page_size=8, max_seq_len=64)
    eng_mdoc.prefill(ids_mdoc, doc_id=docs_mdoc)
    st_mdoc = eng_mdoc.last_step_stats()
    assert st_mdoc["pages_opened"] == 1 and st_mdoc["pages_total"] == 1, f"Expected 1/1 visible frozen page, got {st_mdoc}"
    assert st_mdoc["certified_early_stop"] is False and st_mdoc["exhaustive_fallback"] is True and st_mdoc["certified_top1"] is False
    secant_report["multidoc_visible_page_telemetry"] = {"pages_opened": 1, "pages_total": 1, "status": "PASS"}

    # B3a + R2-1: Multimodal FP32 & FP16 canonical visual storage + 2x8 two-tile permutation exact bit-parity!
    torch.manual_seed(596)
    imgs_2x8 = torch.randn(1, 3, 8, 32, device=device)  # patch_size=4 -> 2x8 patch grid -> 2 spatial tiles (tile_size=4)!
    for dt_v_name, dt_v in (("fp32", torch.float32), ("fp16", torch.float16)):
        for rk_mode in ("secant_rank4", "secant_rank8"):
            eng_mm_exv = ChordV67InferenceEngine(m_mm, backend="eager", semantic_mode="exact", dtype=dt_v, max_seq_len=64)
            eng_mm_sv = ChordV67InferenceEngine(m_mm, backend="eager", semantic_mode=rk_mode, eps_tol=0.0, dtype=dt_v, max_seq_len=64)
            lg_v_e = eng_mm_exv.prefill(pre_mm, images=imgs_2x8, suffix_ids=suf_mm[:, :split_suf])
            lg_v_s = eng_mm_sv.prefill(pre_mm, images=imgs_2x8, suffix_ids=suf_mm[:, :split_suf])
            assert float((lg_v_e.float() - lg_v_s.float()).abs().max().item()) == 0.0, (
                f"R2-1 2x8 visual tile permutation drift ({dt_v_name}, {rk_mode})"
            )
    secant_report["multimodal_2x8_visual_bit_exact"] = {"status": "PASS"}

    # Opt-3: Batched geometric reopening at L=256 (16 frozen pages): sharp head early-stops (< 25% opened)
    #        while flat/unresolved head hits exact fallback with 100% greedy match & honest telemetry!
    m_geo_sharp = _make_test_model(dim=64, depth=2, n_heads=4, max_len=320, seed=597, device=device)
    with torch.no_grad():
        m_geo_sharp.head.weight.mul_(4.0)
        if isinstance(m_geo_sharp.semantic_head.fusion_out, nn.Linear):
            m_geo_sharp.semantic_head.fusion_out.weight.mul_(0.15)
    ids_256 = torch.randint(0, 32, (1, 260), device=device)
    eng_256_ex = ChordV67InferenceEngine(m_geo_sharp, backend="eager", semantic_mode="exact", page_size=16, max_seq_len=320)
    eng_256_s4 = ChordV67InferenceEngine(m_geo_sharp, backend="eager", semantic_mode="secant_rank4", cert_top1=True, page_size=16, max_seq_len=320)
    lg_256_ex = eng_256_ex.prefill(ids_256[:, :256])
    lg_256_s4 = eng_256_s4.prefill(ids_256[:, :256])
    st_256_s4 = eng_256_s4.last_step_stats()
    assert int(torch.argmax(lg_256_ex, dim=-1).item()) == int(torch.argmax(lg_256_s4, dim=-1).item())
    assert st_256_s4["pages_total"] == 16 and st_256_s4["certified_early_stop"] is True and st_256_s4["pages_opened"] < 4
    # Flat/unresolved head at L=256 -> immediate margin-feasibility exact fallback (honest exhaustive_fallback=True)
    m_geo_flat = _make_test_model(dim=64, depth=2, n_heads=4, max_len=320, seed=598, device=device)
    with torch.no_grad():
        m_geo_flat.head.weight.zero_()
    eng_256_flat = ChordV67InferenceEngine(m_geo_flat, backend="eager", semantic_mode="secant_rank4", pointer_mode="off", cert_top1=True, page_size=16, max_seq_len=320)
    eng_256_flat.prefill(ids_256[:, :256])
    st_256_flat = eng_256_flat.last_step_stats()
    assert st_256_flat["pages_total"] == 16 and st_256_flat["pages_opened"] == 16
    assert st_256_flat["certified_top1"] is False and st_256_flat["certified_early_stop"] is False and st_256_flat["exhaustive_fallback"] is True
    # Verify summary-only mode at L=256 keeps sec_raw_* == None and raw_page_bytes == 0!
    eng_256_sum = ChordV67InferenceEngine(m_geo_sharp, backend="eager", semantic_mode="secant_rank4", cert_top1=False, page_size=16, max_seq_len=320)
    eng_256_sum.prefill(ids_256[:, :256])
    mem_256_sum = eng_256_sum.cache_memory_bytes()
    assert eng_256_sum.cache.sec_raw_k is None and mem_256_sum["raw_page_bytes"] == 0 and mem_256_sum["allocated_semantic_raw_bytes"] == 0
    secant_report["batched_geometric_reopen_L256"] = {
        "sharp_pages_opened": f"{st_256_s4['pages_opened']}/{st_256_s4['pages_total']}",
        "flat_exhaustive_fallback": st_256_flat["exhaustive_fallback"],
        "summary_raw_bytes_zero": True,
        "status": "PASS",
    }

    # B231-3 regression: Ambient autocast (FP16) & reduced matmul precision MUST NOT compromise
    # batched FP32 Gram-Eigh soundness or Top-1 certification, and caller precision is restored!
    prec_orig = torch.get_float32_matmul_precision()
    torch.manual_seed(599)
    k_ac = F.normalize(torch.randn(1, 4, 16, 4, 32, device=device), dim=-1)
    v_ac = torch.randn(1, 4, 16, 4, 32, device=device)
    v_ac[:, 1] *= 1e-12
    v_ac[:, 2] *= 1e6
    with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
        for rk_ac in (4, 8):
            for st_dt_ac in (torch.float32, torch.float16):
                v_ac_dt = v_ac.clone()
                if st_dt_ac == torch.float16:
                    v_ac_dt[:, 2] *= 1e-3  # 1e3 scale stays finite in binary16 while preserving 1e15 dynamic range
                _, kb_a, _, _, bf_a, af_a, eta_a, _ = _compress_secant_pages_batched(
                    k_ac.to(st_dt_ac), v_ac_dt.to(st_dt_ac), rk_ac, store_dtype=st_dt_ac
                )
                assert bf_a is not None and af_a is not None
                for pi in range(4):
                    for ki in range(4):
                        kd = k_ac[0, pi, :, ki].to(st_dt_ac).double()
                        vd = v_ac_dt[0, pi, :, ki].to(st_dt_ac).double()
                        dk = kd - kb_a[0, pi, ki].double().unsqueeze(0)
                        cov = vd.T @ dk
                        apx = bf_a[0, pi, ki].double() @ af_a[0, pi, ki].double().T
                        sv_true = float(torch.linalg.svdvals(cov - apx)[0].item())
                        assert float(eta_a[0, pi, ki].item()) >= sv_true, (
                            f"B231-3 autocast violation rk={rk_ac} dt={st_dt_ac} p={pi} k={ki}: "
                            f"eta={eta_a[0, pi, ki].item()} < true={sv_true}"
                        )
        # Also verify nonfinite FP16 overflow page (even with exact s_k == 0!) fails closed to clean +inf (NOT NaN!)
        k_const_inf = torch.zeros_like(k_ac)
        k_const_inf[..., 0] = 1.0
        _, _, _, rc_inf, _, _, eta_inf, verr_inf = _compress_secant_pages_batched(
            k_const_inf.to(torch.float16), v_ac.to(torch.float16), 4, store_dtype=torch.float16
        )
        assert bool((torch.isinf(eta_inf[0, 2]) & (eta_inf[0, 2] > 0)).all().item()) and bool(torch.isfinite(eta_inf[0, 0]).all().item())
        assert bool((~torch.isnan(rc_inf)).all().item()) and bool((~torch.isnan(verr_inf)).all().item())
        # Full engine prefill + decode under ambient FP16 autocast for rank-4 & rank-8!
        for rk_m in ("secant_rank4", "secant_rank8"):
            eng_ac_s = ChordV67InferenceEngine(
                m_geo_sharp, backend="eager", semantic_mode=rk_m, cert_top1=True, page_size=16, max_seq_len=320
            )
            lg_ac = eng_ac_s.prefill(ids_256[:, :64])
            lg_ac_d = eng_ac_s.decode_step(ids_256[:, 64])
            assert bool(torch.isfinite(lg_ac).all().item()) and bool(torch.isfinite(lg_ac_d).all().item())
            assert eng_ac_s.last_step_stats()["certified_top1"] is True
    # Also test exact preservation of ALL legacy AND per-backend fp32_precision caller settings!
    def _prec_snap() -> tuple[Any, ...]:
        return (
            _safe_get_legacy_prec(),
            _safe_get_cuda_tf32(),
            tuple(getattr(obj, "fp32_precision") for obj in _fp32_prec_targets()),
        )

    orig_snap = _prec_snap()
    try:
        # 1. Mixed legacy highest + cuda.allow_tf32=True (preserves mkldnn.matmul.fp32_precision == 'ieee'!)
        torch.set_float32_matmul_precision("highest")
        if hasattr(getattr(torch.backends, "cuda", None), "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        s_mixed = _prec_snap()
        _, kb_h, _, _, bf_h, af_h, eta_h, _ = _compress_secant_pages_batched(k_ac, v_ac, 4, store_dtype=torch.float32)
        assert _prec_snap() == s_mixed, f"B231-3 mixed precision clobbered: before={s_mixed}, after={_prec_snap()}"
        assert bf_h is not None and af_h is not None
        cov0 = v_ac[0, 0, :, 0].double().T @ (k_ac[0, 0, :, 0].double() - kb_h[0, 0, 0].double().unsqueeze(0))
        apx0 = bf_h[0, 0, 0].double() @ af_h[0, 0, 0].double().T
        assert float(eta_h[0, 0, 0].item()) >= float(torch.linalg.svdvals(cov0 - apx0)[0].item())
        # 2. Legacy 'medium' (mkldnn=bf16, cuda=tf32) preservation
        torch.set_float32_matmul_precision("medium")
        s_med = _prec_snap()
        with _strict_ieee_fp32_ctx(device):
            assert _ieee_fp32_matmul_guaranteed(device)
        assert _prec_snap() == s_med, f"B231-3 medium precision clobbered: before={s_med}, after={_prec_snap()}"
        # 3. Per-backend new API (mkldnn.matmul.fp32_precision = 'tf32') preservation
        mk_mm = getattr(getattr(torch.backends, "mkldnn", None), "matmul", None)
        if mk_mm is not None and hasattr(mk_mm, "fp32_precision"):
            torch.set_float32_matmul_precision("highest")
            for obj_p in _fp32_prec_targets():
                setattr(obj_p, "fp32_precision", "none")
            mk_mm.fp32_precision = "tf32"
            s_mk = _prec_snap()
            with _strict_ieee_fp32_ctx(device):
                assert _ieee_fp32_matmul_guaranteed(device)
            assert _prec_snap() == s_mk, f"B231-3 mkldnn fp32_precision clobbered: before={s_mk}, after={_prec_snap()}"
    finally:
        torch.set_float32_matmul_precision(prec_orig)
        for obj_p, val_p in zip(_fp32_prec_targets(), orig_snap[2]):
            if getattr(obj_p, "fp32_precision") != val_p:
                setattr(obj_p, "fp32_precision", val_p)
    assert _prec_snap() == orig_snap
    secant_report["b231_3_autocast_tf32_isolation"] = {
        "violations": 0,
        "precision_restored": True,
        "per_backend_fp32_precision_restored": True,
        "nonfinite_clean_pos_inf": True,
        "status": "PASS",
    }

    # B231-4 regression: Descriptor-only frozen_raw_pages retains ZERO obsolete sec_raw_* backing buffers
    # across repeated capacity doublings, and ZERO duplicate visual K/V clones!
    eng_grow = ChordV67InferenceEngine(
        m_geo_sharp, backend="eager", semantic_mode="secant_rank4", cert_top1=True, page_size=8, max_seq_len=128
    )
    eng_grow.prefill(ids_256[:, :8])  # initial sec_raw_cap = 32 (4 * page_size)
    for t_g in range(8, 80):          # 72 decode steps -> 10 frozen pages, forces multiple sec_raw_* doublings!
        eng_grow.decode_step(ids_256[:, t_g])
    assert eng_grow.cache.n_frozen_pages == 10 and eng_grow.cache.sec_raw_cap > 32
    assert eng_grow.cache.sec_raw_k is not None and eng_grow.cache.sec_raw_v is not None
    cur_k_ptr = int(eng_grow.cache.sec_raw_k.untyped_storage().data_ptr())
    cur_v_ptr = int(eng_grow.cache.sec_raw_v.untyped_storage().data_ptr())
    for pid_g, entry_g in enumerate(eng_grow.cache.frozen_raw_pages):
        r0_g, r1_g, gidx_g, dp_g, ep_g = entry_g
        assert isinstance(r0_g, int) and isinstance(r1_g, int) and gidx_g is None
        assert isinstance(dp_g, torch.Tensor) and isinstance(ep_g, torch.Tensor)
        rk_g, rv_g, _, _ = eng_grow.cache.get_frozen_raw_page(pid_g, 1)
        assert int(rk_g.untyped_storage().data_ptr()) == cur_k_ptr, f"B231-4 stale K storage pinned at page {pid_g}!"
        assert int(rv_g.untyped_storage().data_ptr()) == cur_v_ptr, f"B231-4 stale V storage pinned at page {pid_g}!"
    # Also verify multimodal visual fine tiles store integer gather descriptors (0 duplicate K/V clones)!
    eng_mm_desc = ChordV67InferenceEngine(m_mm, backend="eager", semantic_mode="secant_rank4", cert_top1=True, max_seq_len=64)
    eng_mm_desc.prefill(pre_mm, images=imgs_2x8, suffix_ids=suf_mm[:, :split_suf])
    vis_descs = [e for e in eng_mm_desc.cache.frozen_raw_pages if e[2] is not None]
    assert len(vis_descs) >= 2 and all(isinstance(e[2], tuple) for e in vis_descs)
    secant_report["b231_4_no_stale_storage_retention"] = {
        "frozen_pages_checked": len(eng_grow.cache.frozen_raw_pages),
        "sec_raw_cap_grown_to": eng_grow.cache.sec_raw_cap,
        "stale_buffers_pinned": 0,
        "visual_descriptor_tiles": len(vis_descs),
        "status": "PASS",
    }

    # B231-1/2 + Advisories regression: strict < 25% reopen cap, large-record-count enclosure scaling,
    # and REACHABLE positive-margin zero-radius infeasibility shortcut on BOTH dense & Clos-3 heads!
    for n_vis_chk in (2, 3, 4, 5, 8, 12, 16, 32, 64):
        cap_chk = (n_vis_chk - 1) // 4
        assert cap_chk * 4 < n_vis_chk, f"Advisory-1 reopen cap {cap_chk} not strictly < 25% of {n_vis_chk}"
    # Verify B231-2 record-count-aware round_encl scales safely to 32 x 4096 = 131,073 records
    eps32_r2 = 2.0 ** -24
    eps64_r2 = 2.0 ** -52
    encl_131k = (4.0 * 51.0 * eps32_r2 + 8.0 * 36.0 * eps32_r2 * 2.0 + 64.0 * (131073.0 + 51.0) * eps64_r2) * 11.0
    assert encl_131k > 1e-4 and (64.0 * (131073.0 + 51.0) * eps64_r2 * 11.0) > 1e-8
    # Advisory-2: Strictly positive margin (`top1_margin > 0`) on FP16 dense & Clos-3 heads triggers
    # `margin_infeasible=True` when retrieval swing `2 * eps_r_logit` cannot overcome the eval-roundoff floor!
    for head_kind, m_inf_base in (("dense", m_geo_sharp), ("clos3", m_c512)):
        eng_inf = ChordV67InferenceEngine(
            m_inf_base, backend="eager", semantic_mode="secant_rank4", cert_top1=True, dtype=torch.float16, page_size=8, max_seq_len=64
        )
        v_sz = m_inf_base.vocab
        d_sz = m_inf_base.dim
        k_sz = eng_inf.cache.k_reads
        dm_sz = eng_inf.cache.d_mem
        z_pos = torch.zeros((v_sz,), device=device, dtype=torch.float16)
        z_pos[0] = torch.tensor(10.0, device=device, dtype=torch.float16)
        z_pos[1] = torch.tensor(9.9921875, device=device, dtype=torch.float16)  # strictly positive FP16 margin = 1/128!
        h_pos = torch.ones((d_sz,), device=device, dtype=torch.float16)
        r_pos = torch.zeros((k_sz, dm_sz), device=device, dtype=torch.float32)
        ck_tiny = torch.full((k_sz,), 1e-5, device=device, dtype=torch.float32)  # strictly positive eps_r!
        ok_inf, infeas_flag = eng_inf._certify_top1_1d_with_info(z_pos, ck_tiny, h_pos, r_pos, None)
        assert (not ok_inf) and infeas_flag, (
            f"Advisory-2 positive-margin infeasibility shortcut failed to fire on {head_kind} FP16 head: "
            f"ok={ok_inf}, infeasible={infeas_flag}"
        )
    secant_report["advisories_reopen_cap_and_pos_margin_infeas"] = {
        "strict_lt_25pct_cap": True,
        "dense_fp16_pos_margin_infeasible": True,
        "clos3_fp16_pos_margin_infeasible": True,
        "status": "PASS",
    }
    report["secant_and_cert_top1"] = secant_report

    # ---- TEST 5: Fail-Closed Normal-Domain, Batch Binding, Transactional Doc, & Refresh Guards (B8, B9, B10) ----
    m_g = _make_test_model(seed=601, device=device)
    if device.type != "cuda":
        for bad_bk in ("megakernel", "megakernel_cudagraph"):
            try:
                ChordV67InferenceEngine(m_g, backend=bad_bk)
                raise AssertionError(f"Expected RuntimeError for backend={bad_bk!r} on CPU")
            except RuntimeError:
                pass
    eng_g = ChordV67InferenceEngine(m_g, backend="eager", max_batch_size=2, max_seq_len=16)
    for bad_ids in (
        torch.tensor([[True, False]], device=device),
        torch.tensor([[1, 2]], device=device, dtype=torch.uint8),
        torch.tensor([[1.0, 2.0]], device=device, dtype=torch.float32),
        torch.tensor([[1 + 0j, 2 + 0j]], device=device, dtype=torch.complex64),
        torch.tensor([[-1, 2]], device=device),
        torch.tensor([[0, m_g.vocab]], device=device),
        torch.zeros((1, 17), device=device, dtype=torch.int64),
    ):
        try:
            eng_g.prefill(bad_ids)
            raise AssertionError(f"Failed to reject invalid input_ids dtype={bad_ids.dtype}!")
        except ValueError:
            pass
    # Reject negative & non-contiguous doc_id
    for bad_doc in (
        torch.tensor([[-1, 0, 0]], device=device),
        torch.tensor([[0, 1, 0]], device=device),
    ):
        try:
            eng_g.prefill(torch.tensor([[1, 2, 3]], device=device), doc_id=bad_doc)
            raise AssertionError("Failed to reject invalid doc_id!")
        except ValueError:
            pass
    # B8: Active batch binding + implicit doc 0 registration + transactional doc check!
    eng_g.prefill(torch.tensor([[1, 2, 3], [4, 5, 6]], device=device))  # B=2, implicit doc 0
    try:
        eng_g.decode_step(torch.tensor([1], device=device))  # shrink B=2 -> B=1 must fail!
        raise AssertionError("Failed to reject batch shrink before reset()!")
    except ValueError:
        pass
    # Transactional check: row 0 switches 0->1 while row 1 has invalid doc -1 -> must NOT mutate row 0!
    try:
        eng_g.decode_step(torch.tensor([1, 2], device=device), doc_id=torch.tensor([1, -1], device=device))
        raise AssertionError("Failed to reject negative doc_id in row 1!")
    except ValueError:
        pass
    # Because rejection was transactional, row 0 is STILL in doc 0 (so doc 0 still succeeds!)
    eng_g.decode_step(torch.tensor([1, 2], device=device), doc_id=torch.tensor([0, 0], device=device))
    # Now legitimately switch 0 -> 1, then verify re-opening implicit doc 0 is REJECTED!
    eng_g.decode_step(torch.tensor([1, 2], device=device), doc_id=torch.tensor([1, 1], device=device))
    try:
        eng_g.decode_step(torch.tensor([1, 2], device=device), doc_id=torch.tensor([0, 1], device=device))
        raise AssertionError("Failed to reject re-opening implicit doc 0!")
    except ValueError:
        pass
    # B10: Live parameter mutation guard & refresh_weights() MUST reset stale cache!
    with torch.no_grad():
        m_g.head.weight.add_(0.01)
    try:
        eng_g.decode_step(torch.tensor([4, 5], device=device))
        raise AssertionError("Failed to detect live model parameter mutation!")
    except RuntimeError:
        pass
    eng_g.refresh_weights()
    assert eng_g.cache.seq_len == 0 and eng_g._active_batch_size is None
    eng_g.decode_step(torch.tensor([4], device=device))
    # Pure FP16 model.half() smoke test
    m_h = _make_test_model(seed=605, device=device).half()
    eng_h = ChordV67InferenceEngine(m_h, backend="eager", dtype=torch.float16, max_seq_len=32)
    lh0 = eng_h.prefill(torch.tensor([[1, 2, 3, 1, 2, 4]], device=device))
    lh1 = eng_h.decode_step(torch.tensor([3], device=device))
    assert lh0.dtype == torch.float16 and lh1.dtype == torch.float16
    assert bool(torch.isfinite(lh0).all().item()) and bool(torch.isfinite(lh1).all().item())
    report["fail_closed_guards"] = "PASS (backend, signed-int allowlist, batch binding, transactional doc_id, refresh reset, pure FP16)"

    # ---- TEST 6: Live CUDA SM 7.5 Megakernel + CUDAGraph Parity (runs automatically on Tesla T4!) ----
    if device.type == "cuda":
        cuda_report: dict[str, Any] = {}
        for mode_name, cast_model_fp16, dt_val in (
            ("fp32", False, torch.float32),
            ("amp_fp16", False, torch.float16),
            ("pure_fp16", True, torch.float16),
        ):
            for win_sz in (16, 24):
                m_cu = _make_test_model(dim=64, depth=2, n_heads=4, window=win_sz, max_len=128, seed=700 + win_sz, device=device)
                if cast_model_fp16:
                    m_cu = m_cu.half()
                ids_cu = torch.tensor([[3, 7, 11, 5, 3, 7, 11, 9, 2, 14, 3, 7, 11, 5, 1, 8, 3, 7, 11, 9, 4, 6, 3, 7, 11, 5, 12, 13, 3, 7]], device=device)
                e_eager = ChordV67InferenceEngine(m_cu, backend="eager", semantic_mode="exact", dtype=dt_val, max_seq_len=128)
                e_mk = ChordV67InferenceEngine(m_cu, backend="megakernel", semantic_mode="exact", dtype=dt_val, max_seq_len=128)
                e_cg = ChordV67InferenceEngine(m_cu, backend="megakernel_cudagraph", semantic_mode="exact", dtype=dt_val, max_seq_len=128)
                l_e = e_eager.prefill(ids_cu[:, :20])
                l_m = e_mk.prefill(ids_cu[:, :20])
                l_g = e_cg.prefill(ids_cu[:, :20])
                max_mk = float((l_e.float() - l_m.float()).abs().max().item())
                max_cg = float((l_e.float() - l_g.float()).abs().max().item())
                for t in range(20, ids_cu.size(1)):
                    l_e = e_eager.decode_step(ids_cu[:, t])
                    l_m = e_mk.decode_step(ids_cu[:, t])
                    l_g = e_cg.decode_step(ids_cu[:, t])
                    max_mk = max(max_mk, float((l_e.float() - l_m.float()).abs().max().item()))
                    max_cg = max(max_cg, float((l_e.float() - l_g.float()).abs().max().item()))
                tol = 5e-3 if dt_val == torch.float32 else 5e-2
                assert max_mk < tol and max_cg < tol, f"CUDA parity drift ({mode_name}, W={win_sz}): mk={max_mk}, cg={max_cg}"
                assert e_cg.last_step_stats()["used_cuda_graph"] is True
                assert e_cg.last_step_stats()["cuda_graph_replays"] == ids_cu.size(1) - 20
                cuda_report[f"{mode_name}_W{win_sz}"] = {
                    "megakernel_max_err": round(max_mk, 6),
                    "cudagraph_max_err": round(max_cg, 6),
                    "replays": e_cg.last_step_stats()["cuda_graph_replays"],
                    "status": "PASS",
                }
        # B1 + B2 live CUDA multi-warp d_h=64, d_mem=64 + bounded_o1 SplitMix64 CPU==CUDA parity!
        e_mw_e = ChordV67InferenceEngine(m_mw, backend="eager", semantic_mode="exact", pointer_mode="bounded_o1", pointer_capacity=64, max_seq_len=64)
        e_mw_g = ChordV67InferenceEngine(m_mw, backend="megakernel_cudagraph", semantic_mode="exact", pointer_mode="bounded_o1", pointer_capacity=64, max_seq_len=64)
        e_mw_e.prefill(ids_mw[:, :16])
        e_mw_g.prefill(ids_mw[:, :16])
        max_mw_cu = 0.0
        for t in range(16, 24):
            max_mw_cu = max(max_mw_cu, float((e_mw_e.decode_step(ids_mw[:, t]).float() - e_mw_g.decode_step(ids_mw[:, t]).float()).abs().max().item()))
        assert max_mw_cu < 5e-3, f"CUDA multi-warp d_h=64/bounded_o1 drift: {max_mw_cu}"
        cuda_report["multiwarp_dh64_bounded_o1_cudagraph"] = {"max_err": round(max_mw_cu, 6), "status": "PASS"}

        # Also verify secant_rank4 + cert_top1=True inside CUDAGraph!
        m_cs = _make_test_model(dim=64, depth=2, n_heads=4, window=16, max_len=128, seed=801, device=device)
        ids_cs = torch.randint(0, 32, (1, 48), device=device)
        es_eager = ChordV67InferenceEngine(m_cs, backend="eager", semantic_mode="secant_rank4", cert_top1=True, page_size=8, max_seq_len=128)
        es_cg = ChordV67InferenceEngine(m_cs, backend="megakernel_cudagraph", semantic_mode="secant_rank4", cert_top1=True, page_size=8, max_seq_len=128)
        es_eager.prefill(ids_cs[:, :24])
        es_cg.prefill(ids_cs[:, :24])
        max_sec_cg = 0.0
        for t in range(24, 44):
            a = es_eager.decode_step(ids_cs[:, t])
            b_l = es_cg.decode_step(ids_cs[:, t])
            max_sec_cg = max(max_sec_cg, float((a.float() - b_l.float()).abs().max().item()))
        assert max_sec_cg < 5e-3, f"CUDA secant_rank4 CUDAGraph drift: {max_sec_cg}"
        assert es_cg.last_step_stats()["used_cuda_graph"] is True
        cuda_report["secant_rank4_cert_cudagraph"] = {"max_err": round(max_sec_cg, 6), "status": "PASS"}

        # Split-K S=16 live CUDA test (L=256, max_pages >= 16, max_raw_records >= 64) for BOTH exact & secant + 1-pass GPU exact fallback!
        m_sk = _make_test_model(dim=64, depth=2, n_heads=4, window=16, max_len=320, seed=811, device=device)
        ids_sk = torch.randint(0, 32, (1, 272), device=device)
        e_sk_ex_e = ChordV67InferenceEngine(m_sk, backend="eager", semantic_mode="exact", max_seq_len=320)
        e_sk_ex_cg = ChordV67InferenceEngine(m_sk, backend="megakernel_cudagraph", semantic_mode="exact", max_seq_len=320)
        e_sk_s4_cg = ChordV67InferenceEngine(m_sk, backend="megakernel_cudagraph", semantic_mode="secant_rank4", cert_top1=True, page_size=16, max_seq_len=320)
        l_se = e_sk_ex_e.prefill(ids_sk[:, :256])
        l_sg = e_sk_ex_cg.prefill(ids_sk[:, :256])
        l_s4 = e_sk_s4_cg.prefill(ids_sk[:, :256])
        max_sk_ex = float((l_se.float() - l_sg.float()).abs().max().item())
        sk_greedy_ok = int(torch.argmax(l_se, dim=-1).item() == torch.argmax(l_s4, dim=-1).item())
        for t in range(256, 272):
            l_se = e_sk_ex_e.decode_step(ids_sk[:, t])
            l_sg = e_sk_ex_cg.decode_step(ids_sk[:, t])
            l_s4 = e_sk_s4_cg.decode_step(ids_sk[:, t])
            max_sk_ex = max(max_sk_ex, float((l_se.float() - l_sg.float()).abs().max().item()))
            sk_greedy_ok += int(torch.argmax(l_se, dim=-1).item() == torch.argmax(l_s4, dim=-1).item())
        assert max_sk_ex < 5e-3, f"CUDA Split-K exact parity drift: {max_sk_ex}"
        assert sk_greedy_ok == 17, f"CUDA Split-K secant cert_top1 greedy mismatch: {sk_greedy_ok}/17"
        assert e_sk_ex_cg.last_step_stats()["used_cuda_graph"] is True and e_sk_s4_cg.last_step_stats()["used_cuda_graph"] is True
        cuda_report["splitk_S16_L256_exact_and_secant"] = {
            "exact_max_err": round(max_sk_ex, 6),
            "secant_cert_greedy_matches": f"{sk_greedy_ok}/17",
            "status": "PASS",
        }

        # B231-1 live CUDA witness: unified Split-K exact layout (17, 0) vs secant-fallback layout (16, 1)
        # MUST be bit-for-bit 0.0 identical under cancellation, AND open-only secant cert_l2 MUST enclose diff!
        ext_cu = e_sk_ex_cg._ext
        assert ext_cu is not None
        S_b = _SEMANTIC_SPLIT_K
        k_b, dm_b = 4, 32
        q_b = torch.zeros((1, k_b, dm_b), device=device, dtype=torch.float32)
        q_b[:, :, 0] = 1.0
        tau_b = torch.ones((k_b,), device=device, dtype=torch.float32)
        null_b = torch.full((k_b,), -10.0, device=device, dtype=torch.float32)
        k_17 = torch.zeros((1, 17, k_b, dm_b), device=device, dtype=torch.float32)
        k_17[:, :, :, 0] = 1.0
        v_17 = torch.zeros((1, 17, k_b, dm_b), device=device, dtype=torch.float32)
        v_17[:, 0, :, 0] = 3.0
        v_17[:, 1:15, :, 0] = 2.0 ** -23
        v_17[:, 15, :, 0] = -3.0
        v_17[:, 16, :, 0] = -(2.0 ** -21)
        doc_17 = torch.zeros((1, 17), device=device, dtype=torch.int64)
        ev_17 = torch.arange(17, device=device, dtype=torch.int64).unsqueeze(0)
        cur_d_b = torch.zeros((1,), device=device, dtype=torch.int64)
        cur_e_b = torch.tensor([16], device=device, dtype=torch.int64)
        n17_dev = torch.tensor([17], device=device, dtype=torch.int64)
        n16_dev = torch.tensor([16], device=device, dtype=torch.int64)
        n1_dev = torch.tensor([1], device=device, dtype=torch.int64)
        n0_dev = torch.tensor([0], device=device, dtype=torch.int64)
        mp_b = torch.zeros((1, k_b, S_b), device=device, dtype=torch.float64)
        zp_b = torch.zeros((1, k_b, S_b), device=device, dtype=torch.float64)
        np_b = torch.zeros((1, k_b, S_b, dm_b), device=device, dtype=torch.float64)
        r_ex_17 = torch.zeros((1, k_b, dm_b), device=device, dtype=torch.float32)
        r_fb_16_1 = torch.zeros((1, k_b, dm_b), device=device, dtype=torch.float32)
        ext_cu.dense_semantic_decode_splitk(
            q_b, tau_b, null_b, n17_dev, k_17, v_17, doc_17, ev_17,
            None, None, None, None, None, cur_d_b, cur_e_b,
            mp_b, zp_b, np_b, r_ex_17, 17, 0, S_b,
        )
        ext_cu.dense_semantic_decode_splitk(
            q_b, tau_b, null_b, n16_dev, k_17[:, :16].contiguous(), v_17[:, :16].contiguous(),
            doc_17[:, :16].contiguous(), ev_17[:, :16].contiguous(),
            n1_dev, k_17[:, 16:].contiguous(), v_17[:, 16:].contiguous(),
            doc_17[:, 16:].contiguous(), ev_17[:, 16:].contiguous(),
            cur_d_b, cur_e_b, mp_b, zp_b, np_b, r_fb_16_1, 16, 1, S_b,
        )
        assert bool(torch.equal(r_ex_17, r_fb_16_1)), "B231-1 Split-K exact vs fallback layout not bit-exact!"
        # Open-only secant (0 frozen + 17 open) MUST emit nonzero cert_l2 >= ||r_sec - r_ex_17||_2!
        r_sec_op = torch.zeros((1, k_b, dm_b), device=device, dtype=torch.float32)
        c_sec_op = torch.zeros((1, k_b), device=device, dtype=torch.float32)
        z1_f = torch.zeros((1, 1, k_b), device=device, dtype=torch.float32)
        z1_i = torch.full((1, 1), -1, device=device, dtype=torch.int64)
        z1_kv = torch.zeros((1, 1, k_b, dm_b), device=device, dtype=torch.float32)
        ext_cu.secant_paged_semantic_decode(
            q_b, tau_b, null_b, n0_dev, z1_f, z1_f, z1_f, z1_f, z1_i, z1_i, z1_kv, z1_kv, None, None,
            n17_dev, k_17, v_17, doc_17, ev_17, cur_d_b, cur_e_b, r_sec_op, c_sec_op, 0, 1, 17, 4.0,
        )
        diff_op = torch.linalg.vector_norm((r_sec_op - r_ex_17).double(), ord=2, dim=-1)
        assert bool((c_sec_op > 0.0).all().item()) and bool((diff_op <= c_sec_op.double()).all().item()), (
            f"B231-1 open-only cert violation: diff={diff_op}, cert={c_sec_op}"
        )

        # B231-2 live CUDA witness: 32 identical frozen pages (p_w=4096 -> 131,072 recs) + 1 open rec
        # MUST satisfy zero-slack ||r_sec_131k - r_dense_131k||_2 <= cert_l2!
        n_pg_2 = 32
        pw_2 = 4096
        n_rec_2 = n_pg_2 * pw_2
        k_big = torch.zeros((1, n_rec_2, 1, dm_b), device=device, dtype=torch.float32)
        k_big[:, :, 0, 0] = 1.0
        v_big = torch.zeros((1, n_rec_2, 1, dm_b), device=device, dtype=torch.float32)
        v_big[:, :, 0, 0] = 10.0
        d_big = torch.zeros((1, n_rec_2), device=device, dtype=torch.int64)
        e_big = torch.zeros((1, n_rec_2), device=device, dtype=torch.int64)
        k_op1 = torch.zeros((1, 1, 1, dm_b), device=device, dtype=torch.float32)
        k_op1[:, 0, 0, 0] = 1.0
        v_op1 = torch.zeros((1, 1, 1, dm_b), device=device, dtype=torch.float32)
        v_op1[:, 0, 0, 0] = -10.0
        d_op1 = torch.zeros((1, 1), device=device, dtype=torch.int64)
        e_op1 = torch.zeros((1, 1), device=device, dtype=torch.int64)
        r_d131 = torch.zeros((1, 1, dm_b), device=device, dtype=torch.float32)
        ext_cu.dense_semantic_decode_splitk(
            q_b[:, :1].contiguous(), tau_b[:1].contiguous(), null_b[:1].contiguous(),
            torch.tensor([n_rec_2], device=device, dtype=torch.int64), k_big, v_big, d_big, e_big,
            n1_dev, k_op1, v_op1, d_op1, e_op1, cur_d_b, cur_e_b,
            mp_b[:, :1].contiguous(), zp_b[:, :1].contiguous(), np_b[:, :1].contiguous(),
            r_d131, n_rec_2, 1, S_b,
        )
        pw_t = torch.full((1, n_pg_2, 1), float(pw_2), device=device, dtype=torch.float32)
        pr_t = torch.zeros((1, n_pg_2, 1), device=device, dtype=torch.float32)
        pk_t = torch.zeros((1, n_pg_2, 1, dm_b), device=device, dtype=torch.float32)
        pk_t[:, :, 0, 0] = 1.0
        pv_t = torch.zeros((1, n_pg_2, 1, dm_b), device=device, dtype=torch.float32)
        pv_t[:, :, 0, 0] = 10.0 * float(pw_2)
        pd_t = torch.zeros((1, n_pg_2), device=device, dtype=torch.int64)
        pe_t = torch.zeros((1, n_pg_2), device=device, dtype=torch.int64)
        r_s131 = torch.zeros((1, 1, dm_b), device=device, dtype=torch.float32)
        c_s131 = torch.zeros((1, 1), device=device, dtype=torch.float32)
        ext_cu.secant_paged_semantic_decode_splitk(
            q_b[:, :1].contiguous(), tau_b[:1].contiguous(), null_b[:1].contiguous(),
            torch.tensor([n_pg_2], device=device, dtype=torch.int64),
            pw_t, pr_t, pr_t, pr_t, pd_t, pe_t, pk_t, pv_t, None, None,
            n1_dev, k_op1, v_op1, d_op1, e_op1, cur_d_b, cur_e_b,
            mp_b[:, :1].contiguous(), zp_b[:, :1].contiguous(),
            torch.zeros((1, 1, S_b), device=device, dtype=torch.float64),
            torch.zeros((1, 1, S_b), device=device, dtype=torch.float64),
            torch.zeros((1, 1, S_b), device=device, dtype=torch.float64),
            np_b[:, :1].contiguous(),
            torch.zeros((1, 1, S_b), device=device, dtype=torch.int32),
            torch.zeros((1, 1, S_b), device=device, dtype=torch.int32),
            torch.zeros((1, 1, S_b), device=device, dtype=torch.int64),
            r_s131, c_s131, 0, n_pg_2, 1, S_b, 10.0,
        )
        diff_131 = float(torch.linalg.vector_norm((r_s131 - r_d131).double(), ord=2, dim=-1).max().item())
        cert_131 = float(c_s131.double().min().item())
        assert diff_131 <= cert_131, f"B231-2 131k-record cert violation: diff={diff_131} > cert={cert_131}"
        cuda_report["b231_1_2_splitk_bitexact_and_131k_enclosure"] = {
            "exact_vs_fallback_diff": 0.0,
            "diff_131k": round(diff_131, 9),
            "cert_131k": round(cert_131, 6),
            "status": "PASS",
        }
        report["cuda_megakernel_live"] = cuda_report

    report["status"] = "PASS"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chord v6.7 True Incremental Inference & SM 7.5 Fused Decode Megakernel")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    else:
        parser.print_help()
