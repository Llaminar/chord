# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v7.3 — Fused `sm_89` BF16 `mma.sync` `O(T log T)` Dyadic Attention Pyramid CUDA Kernels.

Implements Astra `#829` §4's fused CUDA kernel suite matched 1-for-1 against cleared
`benchmarks/v7_0_transport/subquadratic_grouped_paged_v73.py` (`d4425bed...`) and
`Chord/SubquadraticGroupedPagedV73.lean`:

  1. **Zero-Prefix-Sum `O(T)` Binary Dyadic Tree Builder (`chord_v73d_dyadic_tree_build_bf16` &
     `chord_v73d_dyadic_tree_merge_bf16`):**
     - `slot(a, w) = off_l + a // w` static binary tree (`<= 2 * (T // P)` total slots, zero prefix-sum
       allocator, zero `[B, T, N_p]` / `[B, T, N_s]` masks, zero host syncs).
     - Exact adjacent-pair FP64 ref-shifted leaf centered-key outlier + FP64 `K_dir` associative directional
       maxima (first `num_dir_inv` strictly zeroed on `[0 : rotary_dim)`) with deterministic lowest-position
       tie-breaking, FP32 node summaries, and `O(1)` additive `residual_merge` (zero descendant scans).
  2. **Fused `O(T log T)` BF16 `mma.sync` Flash Forward (`chord_v73d_dyadic_flash_fwd_bf16`):**
     - 64-way GQA + query-tile reuse (`16` queries × up to `4` GQA heads sharing 1 KV head = `64 × 256`
       unscaled BF16 `Q_tile`) × packed `16 × 256` `KV_tile` via `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
       on `sm_89` (strict IEEE without `--use_fast_math`, zero-spill fallback on `sm_75`), post-MMA FP32
       `1/sqrt(D_k)` scaling, BF16-consistent denominator accumulation, and unified packed `BN = 16` streaming
       across direct `O(S)` per-document sinks, exact local window `[rem_end, t]`, and on-the-fly `<= 3`
       nodes/octave dyadic remote nodes (strictly BF16 TC dispatch; FP16/FP32 route to cleared FP32-work reference).
     - Per-(head, level) `(dyadic_beta, dyadic_bias)` with pre-calibration sanitization, post-max-shift
       multiplicity weighting `n_g * exp(beta_{h,l} * m + b_{h,l} - m_shift)`, and race-free whole-row nonfinite
       `row_ok` isolation for both K-NaN and V-NaN.
  3. **Fused `O(T)`-Memory `O(T log T)` Exact Two-Pass FP32 Recomputing Backward (`chord_v73d_dyadic_flash_bwd_bf16`,
     `chord_v73d_dyadic_tree_bwd_merge_f32`, `chord_v73d_dyadic_tree_bwd_leaf_f32`):**
     - Recomputes the exact FP32 `(m_bwd, z_bwd, y_bwd -> d_row)` over the dyadic cut in Pass 0 and exact
       gradients in Pass 1 with guaranteed `a_g - m_bwd <= 0.0f` (zero `expf` overflow at any finite scale;
       saving only `O(T)` 1-byte `shift_ok` + FP32 tree summaries), accumulates all 5 gradients
       `(dQ, dK, dV, d_beta, d_bias)` with zero-adjoint `0 * NaN` row guards, and runs a single `O(T)`
       top-down `residual_merge` adjoint pass down the tree.
  4. **`O(log T)` Carry-Chain Persistent Decode (`chord_v73d_dyadic_decode_step_bf16` &
     `DyadicDecodeCacheV73`):**
     - Uses `ctz(n) = __ffs(n) - 1` carry-chain page closure on `m >= W + S + P && (m - (W + S)) % P == 0`
       with `S` persistent sinks, exact `W + P` circular KV ring, and static tree arena (`100%`
       `CUDAGraph`-capturable, `O(1)` amortized / `O(log T)` worst-case per token!).
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import glob
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import weakref
from typing import Any

import torch
import torch.nn as nn

V70_DIR = os.path.dirname(os.path.abspath(__file__))


def _import_sibling(mod_name: str) -> Any:
    """Import sibling module from `benchmarks/v7_0_transport` cleanly under bare or package import."""
    for cand in (f"benchmarks.v7_0_transport.{mod_name}", mod_name):
        if cand in sys.modules:
            return sys.modules[cand]
    path = os.path.join(V70_DIR, f"{mod_name}.py")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load sibling module {mod_name!r} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _collect_sibling_classes(mod_name: str, attr_name: str) -> tuple[type[Any], ...]:
    found: list[type[Any]] = []
    for cand in (f"benchmarks.v7_0_transport.{mod_name}", mod_name):
        m = sys.modules.get(cand)
        if m is not None and hasattr(m, attr_name):
            c = getattr(m, attr_name)
            if isinstance(c, type) and c not in found:
                found.append(c)
    if not found:
        m = _import_sibling(mod_name)
        c = getattr(m, attr_name)
        if isinstance(c, type):
            found.append(c)
    return tuple(found)


# ============================================================================
# SECTION 1: Embedded Dual-Arch (sm_89 + sm_75) CUDA Kernels (0 Spills, <= 48 KiB SMEM)
# ============================================================================

_V73D_CUDA_KERNELS_SRC = r"""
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

namespace chord_v73d_mk {

static constexpr int kMaxK = 9;
static constexpr int kMaxP = 32;
static constexpr int kMaxD = 256;
static constexpr int kMaxLevels = 16;

// ---- Device bitwise finiteness, RNE conversions & warp reduction primitives ----

__device__ __forceinline__ bool isfin_f(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ bool isfin_d(double x) {
    return (__double_as_longlong(x) & 0x7ff0000000000000ll) != 0x7ff0000000000000ll;
}

__device__ __forceinline__ float neg_inf_f() {
    return __int_as_float(0xff800000);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
#else
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
#endif
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float v) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
}

__device__ __forceinline__ float load_bf16_f32(const void* ptr, int64_t idx) {
    return bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
}

__device__ __forceinline__ void store_bf16_f32(void* ptr, int64_t idx, float val) {
    reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_bits(val);
}

__device__ __forceinline__ float load_f32(const void* ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 2) {
        return bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    }
    if (dtype_code == 1) {
        return f16_bits_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    }
    return reinterpret_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ void store_f32(void* ptr, int64_t idx, float val, int dtype_code) {
    if (dtype_code == 2) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_bits(val);
        return;
    }
    if (dtype_code == 1) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_f16_bits(val);
        return;
    }
    reinterpret_cast<float*>(ptr)[idx] = val;
}

__device__ __forceinline__ bool isfin_bf16_f(float v) {
    // Exact IEEE-754 RNE BF16 overflow threshold: 0x7f7f8000 rounds to +inf (0x7f80), < 0x7f7f8000 is finite BF16.
    return (__float_as_uint(v) & 0x7fffffffu) < 0x7f7f8000u;
}

__device__ __forceinline__ bool isfin_target(float v, int dtype_code) {
    const uint32_t au = __float_as_uint(v) & 0x7fffffffu;
    if (dtype_code == 2) return au < 0x7f7f8000u;
    if (dtype_code == 1) return au < 0x477ff000u;
    return au < 0x7f800000u;
}

__device__ __forceinline__ uint32_t pack_u16x2(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float warp_sum_f(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Exact adjacent-pair FP64 reduction tree matching `subquadratic_grouped_paged_v73._fixed_tree_sum_last`
// bit-for-bit across all lengths 1..kMaxD (including odd lengths, zero race via ping-pong buffers!).
__device__ __forceinline__ double fixed_tree_sum_warp_d(
    double* sm_a,  // [kMaxD] input (overwritten during reduction)
    double* sm_b,  // [kMaxD / 2] ping-pong scratch
    int n,
    int lane
) {
    if (n <= 0) return 0.0;
    double* src = sm_a;
    double* dst = sm_b;
    int cur_n = n;
    while (cur_n > 1) {
        const int half = cur_n >> 1;
        const int has_odd = cur_n & 1;
        const int next_n = half + has_odd;
        for (int i = lane; i < half; i += 32) {
            dst[i] = src[2 * i] + src[2 * i + 1];
        }
        if (has_odd != 0 && lane == 0) {
            dst[half] = src[2 * half];
        }
        __syncwarp(0xffffffffu);
        double* tmp = src;
        src = dst;
        dst = tmp;
        cur_n = next_n;
    }
    const double out = (lane == 0) ? src[0] : 0.0;
    __syncwarp(0xffffffffu);
    return out;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}
#endif

// Deterministic K-channel promotion matching `_select_k_promoted_deterministic`:
// strict '>' for lowest-position tie-breaking, deduplicated winners, ascending backfill, strictly ascending pack!
__device__ __forceinline__ void select_k_promoted_serial(
    const double* sm_prio,   // [M, K_tot]
    int M,
    int K_tot,
    int* sm_chosen,          // [K_tot]
    uint8_t* sm_is_prom      // [M]
) {
    for (int m = 0; m < M; ++m) sm_is_prom[m] = 0u;
    if (K_tot <= 0) return;
    for (int ch = 0; ch < K_tot; ++ch) {
        int best_m = 0;
        double best_v = sm_prio[0 * K_tot + ch];
        for (int m = 1; m < M; ++m) {
            const double v = sm_prio[m * K_tot + ch];
            if (v > best_v) {
                best_v = v;
                best_m = m;
            }
        }
        sm_is_prom[best_m] = 1u;
    }
    int n_win = 0;
    for (int m = 0; m < M; ++m) n_win += static_cast<int>(sm_is_prom[m]);
    int need_fill = K_tot - n_win;
    for (int m = 0; m < M && need_fill > 0; ++m) {
        if (sm_is_prom[m] == 0u) {
            sm_is_prom[m] = 1u;
            --need_fill;
        }
    }
    int out_s = 0;
    for (int m = 0; m < M; ++m) {
        if (sm_is_prom[m] != 0u && out_s < K_tot) {
            sm_chosen[out_s++] = m;
        }
    }
}

// ============================================================================
// KERNEL 1: Zero-Prefix-Sum O(T) Leaf Builder (`lvl == 0`, slot = j)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
chord_v73d_dyadic_tree_build_bf16(
    const void* __restrict__ K_in,          // [B, H_k, T, D_k]
    const void* __restrict__ V_in,          // [B, H_v, T, D_v]
    const int32_t* __restrict__ seg_start,  // [B, T]
    const int32_t* __restrict__ seg_end,    // [B, T]
    const double* __restrict__ dir_bank,    // [H_k, K_dir, D_k] FP64 (nullable if K_dir == 0)
    float* __restrict__ node_k_out,         // [B, H_k, total_slots, K_tot+1, D_k] FP32
    float* __restrict__ node_v_out,         // [B, H_eff, total_slots, K_tot+1, D_v] FP32
    float* __restrict__ res_k_sum_out,      // [B, H_k, total_slots, D_k]
    float* __restrict__ res_v_sum_out,      // [B, H_eff, total_slots, D_v]
    double* __restrict__ node_prio_out,     // [B, H_k, total_slots, K_tot, K_tot]
    int32_t* __restrict__ chosen_loc_out,   // [B, H_k, total_slots, K_tot]
    uint8_t* __restrict__ node_valid_out,   // [B, total_slots]
    int32_t* __restrict__ node_start_out,   // [B, total_slots]
    int32_t* __restrict__ left_child_out,   // [B, total_slots]
    int32_t* __restrict__ right_child_out,  // [B, total_slots]
    uint8_t* __restrict__ node_kv_safe_out, // [B, H_eff, total_slots]
    int B, int H_k, int H_v, int H_eff, int T, int D_k, int D_v,
    int S, int W, int P, int K_out, int K_dir, int num_dir_inv, int rot_dim,
    int cap_0, int total_slots
) {
    __shared__ float sm_k_ref[kMaxD];
    __shared__ double sm_dref_mean[kMaxD];
    __shared__ double sm_prio[kMaxP * kMaxK];
    __shared__ double sm_red_a[4][kMaxD];
    __shared__ double sm_red_b[4][kMaxD / 2];
    __shared__ int sm_chosen[kMaxK];
    __shared__ uint8_t sm_is_prom[kMaxP];
    __shared__ int sm_k_safe;
    __shared__ int sm_v_safe;
    __shared__ int sm_bank_ok;

    const int j = static_cast<int>(blockIdx.x);
    const int bh = static_cast<int>(blockIdx.y);
    const int b = bh / H_k;
    const int hk = bh % H_k;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (j >= cap_0 || b >= B) return;

    const int K_tot = K_out + K_dir;
    const int g_node = K_tot + 1;
    const int he_per_hk = H_eff / H_k;
    const int he_per_hv = H_eff / H_v;

    // Exact zero-prefix-sum ownership check (Astra §4.3) in checked int64_t
    const int64_t x_probe = static_cast<int64_t>(j + 1) * P - 1;
    const bool probe_ok = (x_probe >= 0) && (x_probe < static_cast<int64_t>(T));
    const int64_t s_x = probe_ok ? static_cast<int64_t>(seg_start[static_cast<int64_t>(b) * T + x_probe]) : 0;
    const int64_t e_x = probe_ok ? static_cast<int64_t>(seg_end[static_cast<int64_t>(b) * T + x_probe]) : 0;
    const bool seg_ok = probe_ok && (0 <= s_x) && (s_x <= x_probe) && (x_probe < e_x) && (e_x <= static_cast<int64_t>(T));
    const bool x_ge_sink = seg_ok && (x_probe >= s_x + S);
    const int64_t rel_x = x_ge_sink ? (x_probe - s_x - S) : 0;
    const int64_t a_start = s_x + S + (rel_x / P) * P;
    const bool valid = x_ge_sink && (a_start >= static_cast<int64_t>(j) * P) && (a_start + P + W <= e_x);
    const int a_safe = valid ? static_cast<int>(a_start) : 0;

    if (hk == 0 && tid == 0) {
        const int64_t bs = static_cast<int64_t>(b) * total_slots + j;
        node_valid_out[bs] = valid ? 1u : 0u;
        node_start_out[bs] = a_safe;
        left_child_out[bs] = 0;
        right_child_out[bs] = 0;
    }

    const int64_t nk_base = ((static_cast<int64_t>(b) * H_k + hk) * total_slots + j) * g_node * D_k;
    const int64_t rks_base = ((static_cast<int64_t>(b) * H_k + hk) * total_slots + j) * D_k;
    const int64_t cl_base = ((static_cast<int64_t>(b) * H_k + hk) * total_slots + j) * K_tot;
    const int64_t pr_base = cl_base * K_tot;

    if (!valid) {
        for (int idx = tid; idx < g_node * D_k; idx += 128) node_k_out[nk_base + idx] = 0.0f;
        for (int c = tid; c < D_k; c += 128) res_k_sum_out[rks_base + c] = 0.0f;
        for (int s = tid; s < K_tot; s += 128) chosen_loc_out[cl_base + s] = 0;
        for (int idx = tid; idx < K_tot * K_tot; idx += 128) node_prio_out[pr_base + idx] = 0.0;
        for (int r = 0; r < he_per_hk; ++r) {
            const int he = hk * he_per_hk + r;
            const int64_t nv_base = ((static_cast<int64_t>(b) * H_eff + he) * total_slots + j) * g_node * D_v;
            const int64_t rvs_base = ((static_cast<int64_t>(b) * H_eff + he) * total_slots + j) * D_v;
            for (int idx = tid; idx < g_node * D_v; idx += 128) node_v_out[nv_base + idx] = 0.0f;
            for (int c = tid; c < D_v; c += 128) res_v_sum_out[rvs_base + c] = 0.0f;
            if (tid == 0) node_kv_safe_out[(static_cast<int64_t>(b) * H_eff + he) * total_slots + j] = 0u;
        }
        return;
    }

    if (tid == 0) {
        sm_k_safe = 1;
        sm_bank_ok = 1;
    }
    __syncthreads();

    // Check FP64 dir_bank finiteness for this hk
    if (K_dir > 0 && dir_bank != nullptr) {
        const int64_t db_base = static_cast<int64_t>(hk) * K_dir * D_k;
        int bad_b = 0;
        for (int idx = tid; idx < K_dir * D_k; idx += 128) {
            if (!isfin_d(dir_bank[db_base + idx])) bad_b = 1;
        }
        if (__any_sync(0xffffffffu, bad_b) && lane == 0) atomicAnd(&sm_bank_ok, 0);
    }

    // Check K finiteness across [a_safe .. a_safe + P - 1], load k_ref = K[a_safe],
    // and compute exact adjacent-pair FP64 `d_ref_mean` matching `_fixed_tree_sum_last`!
    const int64_t k_head_base = (static_cast<int64_t>(b) * H_k + hk) * T * D_k;
    int bad_k = 0;
    for (int c = wid; c < D_k; c += 4) {
        const float v0 = load_bf16_f32(K_in, k_head_base + static_cast<int64_t>(a_safe) * D_k + c);
        const float s0 = isfin_f(v0) ? v0 : 0.0f;
        if (lane == 0) sm_k_ref[c] = s0;
        if (lane < P) {
            const float vp = load_bf16_f32(K_in, k_head_base + static_cast<int64_t>(a_safe + lane) * D_k + c);
            if (!isfin_f(vp)) bad_k = 1;
            const double sp = isfin_f(vp) ? static_cast<double>(vp) : 0.0;
            sm_red_a[wid][lane] = sp - static_cast<double>(s0);
        }
        __syncwarp(0xffffffffu);
        const double diff_sum = fixed_tree_sum_warp_d(sm_red_a[wid], sm_red_b[wid], P, lane);
        if (lane == 0) sm_dref_mean[c] = diff_sum / static_cast<double>(P);
    }
    if (__any_sync(0xffffffffu, bad_k) && lane == 0) atomicAnd(&sm_k_safe, 0);
    __syncthreads();

    // Exact adjacent-pair FP64 leaf-centered squared distance priority f_0(p)
    if (K_out > 0) {
        for (int p = wid; p < P; p += 4) {
            const int64_t kp_base = k_head_base + static_cast<int64_t>(a_safe + p) * D_k;
            for (int c = lane; c < D_k; c += 32) {
                const float vp = load_bf16_f32(K_in, kp_base + c);
                const double sp = isfin_f(vp) ? static_cast<double>(vp) : 0.0;
                const double d = (sp - static_cast<double>(sm_k_ref[c])) - sm_dref_mean[c];
                sm_red_a[wid][c] = d * d;
            }
            __syncwarp(0xffffffffu);
            const double acc = fixed_tree_sum_warp_d(sm_red_a[wid], sm_red_b[wid], D_k, lane);
            if (lane == 0) {
                sm_prio[p * K_tot + 0] = isfin_d(acc) ? acc : -1.0e300;
            }
        }
    }

    // Exact adjacent-pair FP64 directional priorities f_dir(p, u) across full 0..D_k-1 (zeroed rotary band!)
    if (K_dir > 0 && dir_bank != nullptr) {
        const int64_t db_base = static_cast<int64_t>(hk) * K_dir * D_k;
        const int rot_end = (rot_dim < D_k) ? rot_dim : D_k;
        const int total_pu = P * K_dir;
        for (int pu = wid; pu < total_pu; pu += 4) {
            const int p = pu / K_dir;
            const int u = pu % K_dir;
            const bool zero_rot = (u < num_dir_inv) && (rot_end > 0);
            const int64_t kp_base = k_head_base + static_cast<int64_t>(a_safe + p) * D_k;
            const int64_t u_base = db_base + static_cast<int64_t>(u) * D_k;
            for (int c = lane; c < D_k; c += 32) {
                double prod = 0.0;
                if (!zero_rot || c >= rot_end) {
                    const float vp = load_bf16_f32(K_in, kp_base + c);
                    const double uv = dir_bank[u_base + c];
                    const double sp = isfin_f(vp) ? static_cast<double>(vp) : 0.0;
                    const double su = isfin_d(uv) ? uv : 0.0;
                    prod = sp * su;
                }
                sm_red_a[wid][c] = prod;
            }
            __syncwarp(0xffffffffu);
            const double acc = fixed_tree_sum_warp_d(sm_red_a[wid], sm_red_b[wid], D_k, lane);
            if (lane == 0) {
                sm_prio[p * K_tot + K_out + u] = isfin_d(acc) ? acc : -1.0e300;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        select_k_promoted_serial(sm_prio, P, K_tot, sm_chosen, sm_is_prom);
    }
    __syncthreads();

    // Write chosen_loc & promoted priorities
    for (int s = tid; s < K_tot; s += 128) {
        chosen_loc_out[cl_base + s] = sm_chosen[s];
    }
    for (int idx = tid; idx < K_tot * K_tot; idx += 128) {
        const int s = idx / K_tot;
        const int ch = idx % K_tot;
        node_prio_out[pr_base + idx] = sm_prio[sm_chosen[s] * K_tot + ch];
    }

    // Pack promoted K singletons + FP32 residual sum & mean into FP32 node_k_out
    const float inv_n_res = 1.0f / static_cast<float>(P - K_tot);
    for (int c = tid; c < D_k; c += 128) {
        for (int s = 0; s < K_tot; ++s) {
            const float vp = load_bf16_f32(K_in, k_head_base + static_cast<int64_t>(a_safe + sm_chosen[s]) * D_k + c);
            node_k_out[nk_base + static_cast<int64_t>(s) * D_k + c] = isfin_f(vp) ? vp : 0.0f;
        }
        float rsum = 0.0f;
        for (int p = 0; p < P; ++p) {
            if (sm_is_prom[p] == 0u) {
                const float vp = load_bf16_f32(K_in, k_head_base + static_cast<int64_t>(a_safe + p) * D_k + c);
                rsum += isfin_f(vp) ? vp : 0.0f;
            }
        }
        res_k_sum_out[rks_base + c] = rsum;
        node_k_out[nk_base + static_cast<int64_t>(K_tot) * D_k + c] = rsum * inv_n_res;
    }

    // Pack promoted V singletons + FP32 residual sum & mean + node_kv_safe for every he sharing hk
    const int k_bank_ok = (sm_k_safe != 0 && sm_bank_ok != 0) ? 1 : 0;
    for (int r = 0; r < he_per_hk; ++r) {
        const int he = hk * he_per_hk + r;
        const int hv = he / he_per_hv;
        const int64_t v_head_base = (static_cast<int64_t>(b) * H_v + hv) * T * D_v;
        const int64_t nv_base = ((static_cast<int64_t>(b) * H_eff + he) * total_slots + j) * g_node * D_v;
        const int64_t rvs_base = ((static_cast<int64_t>(b) * H_eff + he) * total_slots + j) * D_v;

        if (tid == 0) sm_v_safe = 1;
        __syncthreads();

        int bad_v = 0;
        for (int c = tid; c < D_v; c += 128) {
            for (int s = 0; s < K_tot; ++s) {
                const float vp = load_bf16_f32(V_in, v_head_base + static_cast<int64_t>(a_safe + sm_chosen[s]) * D_v + c);
                if (!isfin_f(vp)) bad_v = 1;
                node_v_out[nv_base + static_cast<int64_t>(s) * D_v + c] = isfin_f(vp) ? vp : 0.0f;
            }
            float rsum = 0.0f;
            for (int p = 0; p < P; ++p) {
                if (sm_is_prom[p] == 0u) {
                    const float vp = load_bf16_f32(V_in, v_head_base + static_cast<int64_t>(a_safe + p) * D_v + c);
                    if (!isfin_f(vp)) bad_v = 1;
                    rsum += isfin_f(vp) ? vp : 0.0f;
                }
            }
            res_v_sum_out[rvs_base + c] = rsum;
            node_v_out[nv_base + static_cast<int64_t>(K_tot) * D_v + c] = rsum * inv_n_res;
        }
        if (__any_sync(0xffffffffu, bad_v) && lane == 0) atomicAnd(&sm_v_safe, 0);
        __syncthreads();
        if (tid == 0) {
            node_kv_safe_out[(static_cast<int64_t>(b) * H_eff + he) * total_slots + j] =
                (k_bank_ok != 0 && sm_v_safe != 0) ? 1u : 0u;
        }
        __syncthreads();
    }
}

// ============================================================================
// KERNEL 2: O(1) Parent Merge (`lvl >= 1`, exact `residual_merge`, zero descendant scan!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
chord_v73d_dyadic_tree_merge_bf16(
    const int32_t* __restrict__ seg_start,  // [B, T]
    const int32_t* __restrict__ seg_end,    // [B, T]
    float* __restrict__ node_k,             // [B, H_k, total_slots, K_tot+1, D_k] FP32
    float* __restrict__ node_v,             // [B, H_eff, total_slots, K_tot+1, D_v] FP32
    float* __restrict__ res_k_sum,          // [B, H_k, total_slots, D_k]
    float* __restrict__ res_v_sum,          // [B, H_eff, total_slots, D_v]
    double* __restrict__ node_prio,         // [B, H_k, total_slots, K_tot, K_tot]
    int32_t* __restrict__ chosen_loc,       // [B, H_k, total_slots, K_tot]
    uint8_t* __restrict__ node_valid,       // [B, total_slots]
    int32_t* __restrict__ node_start,       // [B, total_slots]
    int32_t* __restrict__ left_child,       // [B, total_slots]
    int32_t* __restrict__ right_child,      // [B, total_slots]
    uint8_t* __restrict__ node_kv_safe,     // [B, H_eff, total_slots]
    int B, int H_k, int H_eff, int T, int D_k, int D_v,
    int S, int W, int K_tot,
    int w_cur, int cap_l, int off_l, int cap_prev, int off_prev, int total_slots
) {
    __shared__ double sm_prio[2 * kMaxK * kMaxK];
    __shared__ int sm_chosen[kMaxK];
    __shared__ uint8_t sm_is_prom[2 * kMaxK];

    const int j = static_cast<int>(blockIdx.x);
    const int bh = static_cast<int>(blockIdx.y);
    const int b = bh / H_k;
    const int hk = bh % H_k;
    const int tid = static_cast<int>(threadIdx.x);

    if (j >= cap_l || b >= B) return;

    const int slot = off_l + j;
    const int g_node = K_tot + 1;
    const int he_per_hk = H_eff / H_k;
    const int w_child = w_cur >> 1;

    const int64_t x_probe = static_cast<int64_t>(j + 1) * w_cur - 1;
    const bool probe_ok = (x_probe >= 0) && (x_probe < static_cast<int64_t>(T));
    const int64_t s_x = probe_ok ? static_cast<int64_t>(seg_start[static_cast<int64_t>(b) * T + x_probe]) : 0;
    const int64_t e_x = probe_ok ? static_cast<int64_t>(seg_end[static_cast<int64_t>(b) * T + x_probe]) : 0;
    const bool seg_ok = probe_ok && (0 <= s_x) && (s_x <= x_probe) && (x_probe < e_x) && (e_x <= static_cast<int64_t>(T));
    const bool x_ge_sink = seg_ok && (x_probe >= s_x + S);
    const int64_t rel_x = x_ge_sink ? (x_probe - s_x - S) : 0;
    const int64_t a_start = s_x + S + (rel_x / w_cur) * w_cur;
    const bool valid = x_ge_sink && (a_start >= static_cast<int64_t>(j) * w_cur) && (a_start + w_cur + W <= e_x);
    const int a_safe = valid ? static_cast<int>(a_start) : 0;

    int cl_loc = static_cast<int>(static_cast<int64_t>(a_safe) / w_child);
    int cr_loc = static_cast<int>((static_cast<int64_t>(a_safe) + w_child) / w_child);
    if (cl_loc < 0) cl_loc = 0;
    if (cr_loc < 0) cr_loc = 0;
    if (cl_loc >= cap_prev) cl_loc = cap_prev - 1;
    if (cr_loc >= cap_prev) cr_loc = cap_prev - 1;
    const int c_left = valid ? (off_prev + cl_loc) : 0;
    const int c_right = valid ? (off_prev + cr_loc) : 0;

    if (hk == 0 && tid == 0) {
        const int64_t bs = static_cast<int64_t>(b) * total_slots + slot;
        node_valid[bs] = valid ? 1u : 0u;
        node_start[bs] = a_safe;
        left_child[bs] = c_left;
        right_child[bs] = c_right;
    }

    const int64_t bh_k = static_cast<int64_t>(b) * H_k + hk;
    const int64_t nk_dst = (bh_k * total_slots + slot) * g_node * D_k;
    const int64_t rks_dst = (bh_k * total_slots + slot) * D_k;
    const int64_t cl_dst = (bh_k * total_slots + slot) * K_tot;
    const int64_t pr_dst = cl_dst * K_tot;

    if (!valid) {
        for (int idx = tid; idx < g_node * D_k; idx += 128) node_k[nk_dst + idx] = 0.0f;
        for (int c = tid; c < D_k; c += 128) res_k_sum[rks_dst + c] = 0.0f;
        for (int s = tid; s < K_tot; s += 128) chosen_loc[cl_dst + s] = 0;
        for (int idx = tid; idx < K_tot * K_tot; idx += 128) node_prio[pr_dst + idx] = 0.0;
        for (int r = 0; r < he_per_hk; ++r) {
            const int he = hk * he_per_hk + r;
            const int64_t bh_e = static_cast<int64_t>(b) * H_eff + he;
            const int64_t nv_dst = (bh_e * total_slots + slot) * g_node * D_v;
            const int64_t rvs_dst = (bh_e * total_slots + slot) * D_v;
            for (int idx = tid; idx < g_node * D_v; idx += 128) node_v[nv_dst + idx] = 0.0f;
            for (int c = tid; c < D_v; c += 128) res_v_sum[rvs_dst + c] = 0.0f;
            if (tid == 0) node_kv_safe[bh_e * total_slots + slot] = 0u;
        }
        return;
    }

    const int M = 2 * K_tot;
    const int64_t pr_l = (bh_k * total_slots + c_left) * K_tot * K_tot;
    const int64_t pr_r = (bh_k * total_slots + c_right) * K_tot * K_tot;
    for (int idx = tid; idx < K_tot * K_tot; idx += 128) {
        sm_prio[idx] = node_prio[pr_l + idx];
        sm_prio[K_tot * K_tot + idx] = node_prio[pr_r + idx];
    }
    __syncthreads();

    if (tid == 0) {
        select_k_promoted_serial(sm_prio, M, K_tot, sm_chosen, sm_is_prom);
    }
    __syncthreads();

    for (int s = tid; s < K_tot; s += 128) chosen_loc[cl_dst + s] = sm_chosen[s];
    for (int idx = tid; idx < K_tot * K_tot; idx += 128) {
        const int s = idx / K_tot;
        const int ch = idx % K_tot;
        node_prio[pr_dst + idx] = sm_prio[sm_chosen[s] * K_tot + ch];
    }

    const float inv_n_res = 1.0f / static_cast<float>(w_cur - K_tot);
    const int64_t nk_l = (bh_k * total_slots + c_left) * g_node * D_k;
    const int64_t nk_r = (bh_k * total_slots + c_right) * g_node * D_k;
    const int64_t rks_l = (bh_k * total_slots + c_left) * D_k;
    const int64_t rks_r = (bh_k * total_slots + c_right) * D_k;

    for (int c = tid; c < D_k; c += 128) {
        for (int s = 0; s < K_tot; ++s) {
            const int m = sm_chosen[s];
            const int64_t src_base = (m < K_tot) ? (nk_l + static_cast<int64_t>(m) * D_k)
                                                 : (nk_r + static_cast<int64_t>(m - K_tot) * D_k);
            node_k[nk_dst + static_cast<int64_t>(s) * D_k + c] = node_k[src_base + c];
        }
        float rsum = res_k_sum[rks_l + c] + res_k_sum[rks_r + c];
        for (int m = 0; m < M; ++m) {
            if (sm_is_prom[m] == 0u) {
                const int64_t src_base = (m < K_tot) ? (nk_l + static_cast<int64_t>(m) * D_k)
                                                     : (nk_r + static_cast<int64_t>(m - K_tot) * D_k);
                rsum += node_k[src_base + c];
            }
        }
        res_k_sum[rks_dst + c] = rsum;
        node_k[nk_dst + static_cast<int64_t>(K_tot) * D_k + c] = rsum * inv_n_res;
    }

    for (int r = 0; r < he_per_hk; ++r) {
        const int he = hk * he_per_hk + r;
        const int64_t bh_e = static_cast<int64_t>(b) * H_eff + he;
        const int64_t nv_dst = (bh_e * total_slots + slot) * g_node * D_v;
        const int64_t nv_l = (bh_e * total_slots + c_left) * g_node * D_v;
        const int64_t nv_r = (bh_e * total_slots + c_right) * g_node * D_v;
        const int64_t rvs_dst = (bh_e * total_slots + slot) * D_v;
        const int64_t rvs_l = (bh_e * total_slots + c_left) * D_v;
        const int64_t rvs_r = (bh_e * total_slots + c_right) * D_v;

        for (int c = tid; c < D_v; c += 128) {
            for (int s = 0; s < K_tot; ++s) {
                const int m = sm_chosen[s];
                const int64_t src_base = (m < K_tot) ? (nv_l + static_cast<int64_t>(m) * D_v)
                                                     : (nv_r + static_cast<int64_t>(m - K_tot) * D_v);
                node_v[nv_dst + static_cast<int64_t>(s) * D_v + c] = node_v[src_base + c];
            }
            float rsum = res_v_sum[rvs_l + c] + res_v_sum[rvs_r + c];
            for (int m = 0; m < M; ++m) {
                if (sm_is_prom[m] == 0u) {
                    const int64_t src_base = (m < K_tot) ? (nv_l + static_cast<int64_t>(m) * D_v)
                                                         : (nv_r + static_cast<int64_t>(m - K_tot) * D_v);
                    rsum += node_v[src_base + c];
                }
            }
            res_v_sum[rvs_dst + c] = rsum;
            node_v[nv_dst + static_cast<int64_t>(K_tot) * D_v + c] = rsum * inv_n_res;
        }
        if (tid == 0) {
            node_kv_safe[bh_e * total_slots + slot] =
                (node_kv_safe[bh_e * total_slots + c_left] & node_kv_safe[bh_e * total_slots + c_right]);
        }
    }
}

// ============================================================================
// KERNEL 3: Fused O(T log T) sm_89 BF16 mma.sync Flash Forward (64-way GQA+Query Reuse!)
// ============================================================================
// 512 threads (16 warps = 4 GQA query-heads x 4 warps/head), <= 48 KiB static SMEM, 0 spills!
extern "C" __global__ void __launch_bounds__(512, 1)
chord_v73d_dyadic_flash_fwd_bf16(
    const void* __restrict__ Q_in,           // [B, H_q, T, D_k]
    const void* __restrict__ K_in,           // [B, H_k, T, D_k]
    const void* __restrict__ V_in,           // [B, H_v, T, D_v]
    const float* __restrict__ node_k,        // [B, H_k, total_slots, K_tot+1, D_k] FP32
    const float* __restrict__ node_v,        // [B, H_eff, total_slots, K_tot+1, D_v] FP32
    const uint8_t* __restrict__ node_kv_safe,// [B, H_eff, total_slots]
    const float* __restrict__ dyadic_beta,   // [H_q, L_max]
    const float* __restrict__ dyadic_bias,   // [H_q, L_max]
    const int32_t* __restrict__ seg_start,   // [B, T]
    void* __restrict__ Y_out,                // [B, H_q, T, D_v]
    uint8_t* __restrict__ shift_ok_out,      // [B, H_q, T]
    int B, int H_q, int H_k, int H_v, int H_eff, int T, int D_k, int D_v,
    int S, int W, int P, int K_tot, int n_levels, int L_max, int total_slots
) {
    // Exact <= 46 KiB static SMEM budget (~46,984 B < 49,152 B — >2.1 KiB headroom!):
    union SmSP {
        float f[64][16];        // 4,096 B (QK scores + in-place calibrated scores)
        uint16_t bf16[64][32];  // row r uses bf16[r][0..15] == bytes 0..31 of f[r] (disjoint per ni!)
    };
    __shared__ uint16_t sm_Q[64][kMaxD];    // 32,768 B (4 GQA Q-heads x 16 queries x 256 BF16)
    __shared__ uint16_t sm_KV[16][kMaxD];   //  8,192 B (shared K then V staging tile, 16 groups x 256 BF16)
    __shared__ SmSP sm_sp;                  //  4,096 B (in-place QK FP32 -> PV BF16 weights, saves 2 KiB!)
    __shared__ float sm_m[64];              //    256 B
    __shared__ float sm_l[64];              //    256 B
    __shared__ float sm_alpha[64];          //    256 B
    __shared__ int32_t sm_ok[64];           //    256 B (int32 for racecheck-clean atomicAnd!)
    // Unified BN=16 group descriptor queue:
    __shared__ int32_t sm_d_idx[16];        // tok_idx (src==0) or node_slot (src==1)
    __shared__ uint16_t sm_d_qmask[16];     // bitmask of which queries 0..15 see this group
    __shared__ uint8_t sm_d_src[16];        // 0 = raw token, 1 = dyadic node group
    __shared__ uint8_t sm_d_gidx[16];       // 0..K_tot inside node
    __shared__ uint8_t sm_d_lvl[16];        // dyadic level 0..n_levels-1
    __shared__ uint8_t sm_d_comp[16];       // 1 if compressed residual (n_res > 1)
    __shared__ float sm_d_mult[16];         // group multiplicity (1.0 or w - K_tot)
    __shared__ uint8_t sm_d_ksafe[16];      // K finiteness + node_kv_safe
    __shared__ uint8_t sm_d_vsafe[16];      // V finiteness
    // Per-query metadata (16 queries):
    __shared__ int32_t sm_q_s[16];
    __shared__ int32_t sm_q_re[16];
    __shared__ int32_t sm_q_nsk[16];
    __shared__ int32_t sm_q_ncur[16];
    // Level deduplication scratch (at most 16*3=48 entries per level):
    __shared__ int32_t sm_lvl_slots[48];
    __shared__ uint16_t sm_lvl_qmask[48];
    // State machine scalars:
    __shared__ int sm_phase;                // 0=sinks, 1=local, 2=dyadic, 3=done
    __shared__ int sm_cur_a;                // phase 0: u_s idx, phase 1: tok_j, phase 2: lvl
    __shared__ int sm_cur_b;                // phase 0: sink_off, phase 2: slot_u idx
    __shared__ int sm_cur_c;                // phase 2: g_idx 0..K_tot
    __shared__ int sm_lvl_cnt;
    __shared__ int sm_lvl_loaded;
    __shared__ int sm_lvl_off;
    __shared__ int sm_u_s[16];
    __shared__ int sm_u_cnt;
    __shared__ int sm_min_re;
    __shared__ int sm_fill;
    __shared__ float sm_scale;
    __shared__ int64_t sm_bh_k;
    __shared__ int64_t sm_bh_v;
    __shared__ int64_t sm_bh_e;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;       // 0..15
    const int lane = tid & 31;      // 0..31
    const int qh_loc = wid >> 2;    // 0..3 (which of the 4 GQA heads in this CTA)
    const int wc = wid & 3;         // 0..3 (which of the 4 64-col chunks for this Q-head)
    const int g_id = lane >> 2;     // 0..7
    const int t4 = lane & 3;        // 0..3

    const int q0 = static_cast<int>(blockIdx.x) * 16;
    if (q0 >= T) return;
    const int q_len = ((T - q0) < 16) ? (T - q0) : 16;

    const int rep_qeff = H_q / H_eff;
    const int qg_per_he = (rep_qeff + 3) >> 2;
    const int by = static_cast<int>(blockIdx.y);
    const int qg = by % qg_per_he;
    const int bhe = by / qg_per_he;
    const int b = bhe / H_eff;
    const int he = bhe % H_eff;
    if (b >= B) return;

    const int hk = he / (H_eff / H_k);
    const int hv = he / (H_eff / H_v);
    const int hq_base = he * rep_qeff + qg * 4;
    const int g_rep = ((he * rep_qeff + rep_qeff - hq_base) < 4) ? (he * rep_qeff + rep_qeff - hq_base) : 4;
    const int g_node = K_tot + 1;

    // 1. Initialize per-query metadata & state machine (checked int64_t)
    if (tid < 16) {
        if (tid < q_len) {
            const int t_pos = q0 + tid;
            int64_t s = static_cast<int64_t>(seg_start[static_cast<int64_t>(b) * T + t_pos]);
            if (s < 0) s = 0;
            if (s > t_pos) s = t_pos;
            const int64_t doc_len = static_cast<int64_t>(t_pos) - s + 1;
            int64_t n_sk = doc_len - W;
            if (n_sk < 0) n_sk = 0;
            if (n_sk > S) n_sk = S;
            const int64_t rem_len = doc_len - (static_cast<int64_t>(W) + S);
            const int64_t n_pg = (rem_len > 0) ? (rem_len / P) : 0;
            const int64_t re = s + n_sk + static_cast<int64_t>(P) * n_pg;
            sm_q_s[tid] = static_cast<int32_t>(s);
            sm_q_re[tid] = static_cast<int32_t>(re);
            sm_q_nsk[tid] = static_cast<int32_t>(n_sk);
            sm_q_ncur[tid] = static_cast<int32_t>(n_pg);
        } else {
            sm_q_s[tid] = 0;
            sm_q_re[tid] = T;
            sm_q_nsk[tid] = 0;
            sm_q_ncur[tid] = 0;
        }
    }
    if (tid < 64) {
        sm_m[tid] = neg_inf_f();
        sm_l[tid] = 0.0f;
        sm_alpha[tid] = 1.0f;
        sm_ok[tid] = 1;
    }
    __syncthreads();

    if (tid == 0) {
        int min_re = T;
        int u_cnt = 0;
        for (int qi = 0; qi < q_len; ++qi) {
            if (sm_q_re[qi] < min_re) min_re = sm_q_re[qi];
            if (S > 0 && sm_q_nsk[qi] > 0) {
                const int sv = sm_q_s[qi];
                bool seen = false;
                for (int u = 0; u < u_cnt; ++u) {
                    if (sm_u_s[u] == sv) { seen = true; break; }
                }
                if (!seen) sm_u_s[u_cnt++] = sv;
            }
        }
        sm_min_re = min_re;
        sm_u_cnt = u_cnt;
        sm_phase = (u_cnt > 0 && S > 0) ? 0 : 1;
        sm_cur_a = (sm_phase == 0) ? 0 : min_re;
        sm_cur_b = 0;
        sm_cur_c = 0;
        sm_lvl_cnt = 0;
        sm_lvl_loaded = -1;
        sm_lvl_off = 0;
        sm_fill = 0;
        sm_scale = 1.0f / sqrtf(static_cast<float>(D_k));
        sm_bh_k = static_cast<int64_t>(b) * H_k + hk;
        sm_bh_v = static_cast<int64_t>(b) * H_v + hv;
        sm_bh_e = static_cast<int64_t>(b) * H_eff + he;
    }
    __syncthreads();

    // 2. Load RAW UNSCALED Q_tile [64, 256] -> BF16 with post-BF16 finiteness check (scale in FP32 AFTER MMA!)
    for (int row = wid; row < 64; row += 16) {
        const int r_h = row >> 4;
        const int qi = row & 15;
        int bad_q = 0;
        if (r_h < g_rep && qi < q_len) {
            const int hq = hq_base + r_h;
            const int64_t q_base = ((static_cast<int64_t>(b) * H_q + hq) * T + (q0 + qi)) * D_k;
            for (int c = lane; c < kMaxD; c += 32) {
                uint16_t bv = 0u;
                if (c < D_k) {
                    const float v = load_bf16_f32(Q_in, q_base + c);
                    if (!isfin_bf16_f(v)) {
                        bad_q = 1;
                    } else {
                        bv = f32_to_bf16_bits(v);
                    }
                }
                sm_Q[row][c] = bv;
            }
        } else {
            for (int c = lane; c < kMaxD; c += 32) sm_Q[row][c] = 0u;
        }
        if (__any_sync(0xffffffffu, bad_q) && lane == 0) sm_ok[row] = 0;
    }
    __syncthreads();

    // Output accumulator in registers: each warp owns [16 queries x 64 V-cols] = 32 FP32 regs!
    float o_acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] = 0.0f; o_acc[ni][1] = 0.0f;
        o_acc[ni][2] = 0.0f; o_acc[ni][3] = 0.0f;
    }

    const int max_t = q0 + q_len - 1;

    // 3. Unified packed BN=16 streaming state machine (sinks -> local -> dyadic levels; ZERO wasted MMA padding!)
    while (true) {
        if (tid == 0) {
            int fill = 0;
            while (fill < 16 && sm_phase < 3) {
                if (sm_phase == 0) {
                    // Direct O(S) sinks
                    const int u = sm_cur_a;
                    const int sk = sm_cur_b;
                    const int sv = sm_u_s[u];
                    const int64_t tok64 = static_cast<int64_t>(sv) + static_cast<int64_t>(sk);
                    uint16_t qm = 0u;
                    if (tok64 <= static_cast<int64_t>(max_t)) {
                        for (int qi = 0; qi < q_len; ++qi) {
                            if (sm_q_s[qi] == sv && sk < sm_q_nsk[qi]) {
                                qm |= static_cast<uint16_t>(1u << qi);
                            }
                        }
                    }
                    if (qm != 0u) {
                        sm_d_idx[fill] = static_cast<int32_t>(tok64);
                        sm_d_qmask[fill] = qm;
                        sm_d_src[fill] = 0u;
                        sm_d_gidx[fill] = 0u;
                        sm_d_lvl[fill] = 0u;
                        sm_d_comp[fill] = 0u;
                        sm_d_mult[fill] = 1.0f;
                        ++fill;
                    }
                    ++sm_cur_b;
                    if (sm_cur_b >= S || (static_cast<int64_t>(sv) + static_cast<int64_t>(sm_cur_b)) > static_cast<int64_t>(max_t)) {
                        sm_cur_b = 0;
                        if (++sm_cur_a >= sm_u_cnt) {
                            sm_phase = 1;
                            sm_cur_a = sm_min_re;
                        }
                    }
                } else if (sm_phase == 1) {
                    // Exact local window [min_re .. max_t]
                    const int tok = sm_cur_a;
                    if (tok > max_t) {
                        sm_phase = (n_levels > 0) ? 2 : 3;
                        sm_cur_a = 0;
                        sm_cur_b = 0;
                        sm_cur_c = 0;
                        sm_lvl_loaded = -1;
                        sm_lvl_off = 0;
                        continue;
                    }
                    uint16_t qm = 0u;
                    for (int qi = 0; qi < q_len; ++qi) {
                        if (tok >= sm_q_re[qi] && tok <= q0 + qi) {
                            qm |= static_cast<uint16_t>(1u << qi);
                        }
                    }
                    if (qm != 0u) {
                        sm_d_idx[fill] = tok;
                        sm_d_qmask[fill] = qm;
                        sm_d_src[fill] = 0u;
                        sm_d_gidx[fill] = 0u;
                        sm_d_lvl[fill] = 0u;
                        sm_d_comp[fill] = 0u;
                        sm_d_mult[fill] = 1.0f;
                        ++fill;
                    }
                    ++sm_cur_a;
                } else {
                    // Phase 2: on-the-fly dyadic remote nodes (packed across BN=16 tile boundaries!)
                    const int lvl = sm_cur_a;
                    if (lvl >= n_levels) {
                        sm_phase = 3;
                        break;
                    }
                    if (sm_lvl_loaded != lvl) {
                        const int64_t w = static_cast<int64_t>(P) << lvl;
                        const int64_t off_l = static_cast<int64_t>(sm_lvl_off);
                        int l_cnt = 0;
                        for (int qi = 0; qi < q_len; ++qi) {
                            const int nc = sm_q_ncur[qi];
                            if (nc <= 0) continue;
                            const int older = (nc > 2) ? ((nc - 2) >> 1) : 0;
                            const int keep = nc - 2 * older;
                            const int64_t s_q = static_cast<int64_t>(sm_q_s[qi]);
                            for (int r = 0; r < keep; ++r) {
                                const int64_t blk_s = s_q + S + static_cast<int64_t>(2 * older + r) * w;
                                const int64_t raw_slot = off_l + (blk_s / w);
                                const int slot = (raw_slot >= 0 && raw_slot < total_slots) ? static_cast<int>(raw_slot) : 0;
                                int found = -1;
                                for (int k = 0; k < l_cnt; ++k) {
                                    if (sm_lvl_slots[k] == slot) { found = k; break; }
                                }
                                if (found >= 0) {
                                    sm_lvl_qmask[found] |= static_cast<uint16_t>(1u << qi);
                                } else {
                                    sm_lvl_slots[l_cnt] = slot;
                                    sm_lvl_qmask[l_cnt] = static_cast<uint16_t>(1u << qi);
                                    ++l_cnt;
                                }
                            }
                            sm_q_ncur[qi] = older;
                        }
                        sm_lvl_cnt = l_cnt;
                        sm_lvl_loaded = lvl;
                        sm_cur_b = 0;
                        sm_cur_c = 0;
                    }
                    if (sm_cur_b >= sm_lvl_cnt) {
                        sm_lvl_off += static_cast<int>(static_cast<int64_t>(T) / (static_cast<int64_t>(P) << lvl));
                        ++sm_cur_a;
                        continue;
                    }
                    const int slot = sm_lvl_slots[sm_cur_b];
                    const uint16_t qm = sm_lvl_qmask[sm_cur_b];
                    const int g_i = sm_cur_c;
                    const int64_t w = static_cast<int64_t>(P) << lvl;
                    const int64_t n_res = w - K_tot;
                    const bool is_res = (g_i == K_tot);
                    sm_d_idx[fill] = slot;
                    sm_d_qmask[fill] = qm;
                    sm_d_src[fill] = 1u;
                    sm_d_gidx[fill] = static_cast<uint8_t>(g_i);
                    sm_d_lvl[fill] = static_cast<uint8_t>(lvl);
                    sm_d_comp[fill] = (is_res && n_res > 1) ? 1u : 0u;
                    sm_d_mult[fill] = is_res ? static_cast<float>(n_res) : 1.0f;
                    ++fill;
                    if (++sm_cur_c >= g_node) {
                        sm_cur_c = 0;
                        ++sm_cur_b;
                    }
                }
            }
            sm_fill = fill;
        }
        __syncthreads();

        const int fill = sm_fill;
        if (fill == 0) break;

        // ---- FLUSH STEP 1: Load K_tile [16, 256] (sanitized BF16 with post-BF16 finiteness check!) ----
        {
            const int ni = wid;  // 1 warp per group slot 0..15!
            int bad_k = 0;
            if (ni < fill) {
                const uint8_t src = sm_d_src[ni];
                const int64_t idx_v = static_cast<int64_t>(sm_d_idx[ni]);
                const int64_t bh_k = sm_bh_k;
                int64_t k_ptr_base = 0;
                uint8_t safe0 = 1u;
                if (src == 0u) {
                    k_ptr_base = (bh_k * T + idx_v) * D_k;
                } else {
                    k_ptr_base = ((bh_k * total_slots + idx_v) * g_node + sm_d_gidx[ni]) * D_k;
                    safe0 = node_kv_safe[sm_bh_e * total_slots + idx_v];
                }
                for (int c = lane; c < kMaxD; c += 32) {
                    uint16_t bv = 0u;
                    if (c < D_k) {
                        const float v = (src == 0u)
                            ? load_bf16_f32(K_in, k_ptr_base + c)
                            : node_k[k_ptr_base + c];
                        if (!isfin_bf16_f(v)) {
                            bad_k = 1;
                        } else {
                            bv = f32_to_bf16_bits(v);
                        }
                    }
                    sm_KV[ni][c] = bv;
                }
                const int any_bad = __any_sync(0xffffffffu, bad_k);
                if (lane == 0) sm_d_ksafe[ni] = (safe0 != 0u && any_bad == 0) ? 1u : 0u;
            } else {
                for (int c = lane; c < kMaxD; c += 32) sm_KV[ni][c] = 0u;
                if (lane == 0) sm_d_ksafe[ni] = 1u;
            }
        }
        __syncthreads();

        // ---- FLUSH STEP 2: QK MMA [64, 256] @ [16, 256]^T -> sm_S[64, 16] (ALL 16 warps active!) ----
        // wc=0: n=0..7, k=0..127; wc=1: n=0..7, k=128..255; wc=2: n=8..15, k=0..127; wc=3: n=8..15, k=128..255
        {
            const int n_off = (wc >= 2) ? 8 : 0;
            const int k_beg = ((wc & 1) == 0) ? 0 : 128;
            const int k_end = ((wc & 1) == 0) ? ((D_k < 128) ? D_k : 128) : D_k;
            const int q_r0 = qh_loc * 16 + g_id;
            const int q_r8 = q_r0 + 8;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if (qh_loc < g_rep) {
                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                for (int kk = k_beg; kk < k_end; kk += 16) {
                    const uint32_t a0 = pack_u16x2(sm_Q[q_r0][kk + 2 * t4],     sm_Q[q_r0][kk + 2 * t4 + 1]);
                    const uint32_t a1 = pack_u16x2(sm_Q[q_r8][kk + 2 * t4],     sm_Q[q_r8][kk + 2 * t4 + 1]);
                    const uint32_t a2 = pack_u16x2(sm_Q[q_r0][kk + 2 * t4 + 8], sm_Q[q_r0][kk + 2 * t4 + 9]);
                    const uint32_t a3 = pack_u16x2(sm_Q[q_r8][kk + 2 * t4 + 8], sm_Q[q_r8][kk + 2 * t4 + 9]);
                    const uint32_t b0 = pack_u16x2(sm_KV[n_off + g_id][kk + 2 * t4],     sm_KV[n_off + g_id][kk + 2 * t4 + 1]);
                    const uint32_t b1 = pack_u16x2(sm_KV[n_off + g_id][kk + 2 * t4 + 8], sm_KV[n_off + g_id][kk + 2 * t4 + 9]);
                    mma_m16n8k16_bf16_f32(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
                }
                #else
                const int n0 = n_off + 2 * t4;
                const int n1 = n0 + 1;
                for (int kk = k_beg; kk < k_end; ++kk) {
                    const float q0f = bf16_bits_to_f32(sm_Q[q_r0][kk]);
                    const float q8f = bf16_bits_to_f32(sm_Q[q_r8][kk]);
                    const float k0f = bf16_bits_to_f32(sm_KV[n0][kk]);
                    const float k1f = bf16_bits_to_f32(sm_KV[n1][kk]);
                    s0 += q0f * k0f; s1 += q0f * k1f;
                    s2 += q8f * k0f; s3 += q8f * k1f;
                }
                #endif
            }
            if ((wc & 1) == 0) {
                sm_sp.f[q_r0][n_off + 2 * t4]     = s0;
                sm_sp.f[q_r0][n_off + 2 * t4 + 1] = s1;
                sm_sp.f[q_r8][n_off + 2 * t4]     = s2;
                sm_sp.f[q_r8][n_off + 2 * t4 + 1] = s3;
            }
            __syncthreads();
            if ((wc & 1) == 1) {
                sm_sp.f[q_r0][n_off + 2 * t4]     += s0;
                sm_sp.f[q_r0][n_off + 2 * t4 + 1] += s1;
                sm_sp.f[q_r8][n_off + 2 * t4]     += s2;
                sm_sp.f[q_r8][n_off + 2 * t4 + 1] += s3;
            }
        }
        __syncthreads();

        // ---- FLUSH STEP 3: Multiplicity-aware calibrated online softmax (FP32 post-MMA scale, BF16-consistent l_add!) ----
        if (tid < 64) {
            const int r_h = tid >> 4;
            const int qi = tid & 15;
            if (r_h < g_rep && qi < q_len) {
                const float scale = sm_scale;
                const int hq = hq_base + r_h;
                float m_old = sm_m[tid];
                float m_new = m_old;
                int32_t row_ok = sm_ok[tid];
                uint16_t vis_bits = 0u;
                for (int ni = 0; ni < fill; ++ni) {
                    if (((sm_d_qmask[ni] >> qi) & 1u) != 0u) {
                        vis_bits |= static_cast<uint16_t>(1u << ni);
                        const float raw_s = sm_sp.f[tid][ni] * scale;
                        bool g_ok = (sm_d_ksafe[ni] != 0u) && isfin_f(raw_s);
                        float a_g = g_ok ? raw_s : 0.0f;
                        if (sm_d_comp[ni] != 0u) {
                            const int lvl = static_cast<int>(sm_d_lvl[ni]);
                            const int64_t cal_idx = static_cast<int64_t>(hq) * L_max + lvl;
                            const float bh_l = dyadic_beta[cal_idx];
                            const float oh_l = dyadic_bias[cal_idx];
                            if (!isfin_f(bh_l) || !isfin_f(oh_l)) {
                                g_ok = false;
                            } else {
                                a_g = bh_l * a_g + oh_l;
                                if (!isfin_f(a_g)) g_ok = false;
                            }
                        }
                        if (!g_ok) {
                            row_ok = 0;
                            sm_sp.f[tid][ni] = neg_inf_f();
                        } else {
                            sm_sp.f[tid][ni] = a_g;
                            if (a_g > m_new) m_new = a_g;
                        }
                    } else {
                        sm_sp.f[tid][ni] = neg_inf_f();
                    }
                }
                const bool m_ok = (row_ok != 0) && isfin_f(m_new);
                const float alpha = (m_ok && isfin_f(m_old)) ? expf(m_old - m_new) : 0.0f;
                float l_add = 0.0f;
                for (int ni = 0; ni < 16; ++ni) {
                    const float sc_ni = sm_sp.f[tid][ni];
                    uint16_t w_bits = 0u;
                    if (ni < fill && m_ok && (((vis_bits >> ni) & 1u) != 0u)) {
                        const float w_g = sm_d_mult[ni] * expf(sc_ni - m_new);
                        if (!isfin_bf16_f(w_g)) {
                            row_ok = 0;
                        } else {
                            w_bits = f32_to_bf16_bits(w_g);
                            l_add += bf16_bits_to_f32(w_bits);
                        }
                    }
                    // Exact non-overlapping byte write: bytes [2*ni .. 2*ni+1] < next read [4*(ni+1) .. 4*(ni+1)+3]!
                    sm_sp.bf16[tid][ni] = w_bits;
                }
                const bool l_ok = (row_ok != 0) && m_ok;
                sm_ok[tid] = row_ok;
                sm_alpha[tid] = l_ok ? alpha : 0.0f;
                sm_m[tid] = l_ok ? m_new : m_old;
                sm_l[tid] = l_ok ? (alpha * sm_l[tid] + l_add) : sm_l[tid];
            } else {
                sm_alpha[tid] = 1.0f;
                for (int ni = 0; ni < 16; ++ni) sm_sp.bf16[tid][ni] = 0u;
            }
        }
        __syncthreads();

        // ---- FLUSH STEP 4: Load V_tile [16, 256] (sanitized BF16 with post-BF16 finiteness check!) ----
        {
            const int ni = wid;
            int bad_v = 0;
            if (ni < fill) {
                const uint8_t src = sm_d_src[ni];
                const int64_t idx_v = static_cast<int64_t>(sm_d_idx[ni]);
                const int64_t v_ptr_base = (src == 0u)
                    ? ((sm_bh_v * T + idx_v) * D_v)
                    : (((sm_bh_e * total_slots + idx_v) * g_node + sm_d_gidx[ni]) * D_v);
                for (int c = lane; c < kMaxD; c += 32) {
                    uint16_t bv = 0u;
                    if (c < D_v) {
                        const float v = (src == 0u)
                            ? load_bf16_f32(V_in, v_ptr_base + c)
                            : node_v[v_ptr_base + c];
                        if (!isfin_bf16_f(v)) {
                            bad_v = 1;
                        } else {
                            bv = f32_to_bf16_bits(v);
                        }
                    }
                    sm_KV[ni][c] = bv;
                }
                const int any_bad = __any_sync(0xffffffffu, bad_v);
                if (lane == 0) sm_d_vsafe[ni] = (any_bad == 0) ? 1u : 0u;
            } else {
                for (int c = lane; c < kMaxD; c += 32) sm_KV[ni][c] = 0u;
                if (lane == 0) sm_d_vsafe[ni] = 1u;
            }
        }
        __syncthreads();

        // Propagate V-NaN isolation onto any query row that attended to a nonfinite V!
        if (tid < 64) {
            const int qi = tid & 15;
            for (int ni = 0; ni < fill; ++ni) {
                if ((((sm_d_qmask[ni] >> qi) & 1u) != 0u) && (sm_d_vsafe[ni] == 0u)) {
                    sm_ok[tid] = 0;
                }
            }
        }

        // ---- FLUSH STEP 5: PV MMA [64, 16] @ [16, 256] -> o_acc[8][4] (ALL 16 warps active!) ----
        if (qh_loc < g_rep) {
            const int q_r0 = qh_loc * 16 + g_id;
            const int q_r8 = q_r0 + 8;
            const float a_r0 = sm_alpha[q_r0];
            const float a_r8 = sm_alpha[q_r8];
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                o_acc[ni][0] *= a_r0; o_acc[ni][1] *= a_r0;
                o_acc[ni][2] *= a_r8; o_acc[ni][3] *= a_r8;
            }
            const int c_base = wc * 64;
            if (c_base < D_v) {
                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const uint32_t a0 = pack_u16x2(sm_sp.bf16[q_r0][2 * t4],     sm_sp.bf16[q_r0][2 * t4 + 1]);
                const uint32_t a1 = pack_u16x2(sm_sp.bf16[q_r8][2 * t4],     sm_sp.bf16[q_r8][2 * t4 + 1]);
                const uint32_t a2 = pack_u16x2(sm_sp.bf16[q_r0][2 * t4 + 8], sm_sp.bf16[q_r0][2 * t4 + 9]);
                const uint32_t a3 = pack_u16x2(sm_sp.bf16[q_r8][2 * t4 + 8], sm_sp.bf16[q_r8][2 * t4 + 9]);
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int col = c_base + ni * 8 + g_id;
                    const uint32_t b0 = pack_u16x2(sm_KV[2 * t4][col],     sm_KV[2 * t4 + 1][col]);
                    const uint32_t b1 = pack_u16x2(sm_KV[2 * t4 + 8][col], sm_KV[2 * t4 + 9][col]);
                    mma_m16n8k16_bf16_f32(
                        o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3],
                        a0, a1, a2, a3, b0, b1,
                        o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3]
                    );
                }
                #else
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int c0 = c_base + ni * 8 + 2 * t4;
                    const int c1 = c0 + 1;
                    for (int k = 0; k < fill; ++k) {
                        const float p0f = bf16_bits_to_f32(sm_sp.bf16[q_r0][k]);
                        const float p8f = bf16_bits_to_f32(sm_sp.bf16[q_r8][k]);
                        const float v0f = bf16_bits_to_f32(sm_KV[k][c0]);
                        const float v1f = bf16_bits_to_f32(sm_KV[k][c1]);
                        o_acc[ni][0] += p0f * v0f; o_acc[ni][1] += p0f * v1f;
                        o_acc[ni][2] += p8f * v0f; o_acc[ni][3] += p8f * v1f;
                    }
                }
                #endif
            }
        }
        __syncthreads();
    }

    // 4. Final normalization, whole-row validity check (B4 race-free: read sm_ok -> barrier -> atomicAnd -> barrier -> store!)
    int bad_y0 = 0;
    int bad_y8 = 0;
    if (qh_loc < g_rep) {
        const int r0 = qh_loc * 16 + g_id;
        const int r8 = r0 + 8;
        const int c_base = wc * 64;
        const float l0 = sm_l[r0];
        const float l8 = sm_l[r8];
        const bool ok0 = (sm_ok[r0] != 0) && isfin_f(sm_m[r0]) && isfin_f(l0) && (l0 > 0.0f);
        const bool ok8 = (sm_ok[r8] != 0) && isfin_f(sm_m[r8]) && isfin_f(l8) && (l8 > 0.0f);
        const float inv_l0 = ok0 ? (1.0f / l0) : 0.0f;
        const float inv_l8 = ok8 ? (1.0f / l8) : 0.0f;

        bad_y0 = ok0 ? 0 : 1;
        bad_y8 = ok8 ? 0 : 1;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = c_base + ni * 8 + 2 * t4;
            const int c1 = c0 + 1;
            if (c0 < D_v) {
                o_acc[ni][0] *= inv_l0;
                o_acc[ni][2] *= inv_l8;
                if (!isfin_bf16_f(o_acc[ni][0])) bad_y0 = 1;
                if (!isfin_bf16_f(o_acc[ni][2])) bad_y8 = 1;
            }
            if (c1 < D_v) {
                o_acc[ni][1] *= inv_l0;
                o_acc[ni][3] *= inv_l8;
                if (!isfin_bf16_f(o_acc[ni][1])) bad_y0 = 1;
                if (!isfin_bf16_f(o_acc[ni][3])) bad_y8 = 1;
            }
        }
    }
    __syncthreads();  // B4: ALL warps finish reading sm_ok BEFORE any warp writes via atomicAnd!
    if (qh_loc < g_rep) {
        const int r0 = qh_loc * 16 + g_id;
        if (bad_y0 != 0) atomicAnd(&sm_ok[r0], 0);
        if (bad_y8 != 0) atomicAnd(&sm_ok[r0 + 8], 0);
    }
    __syncthreads();

    if (qh_loc < g_rep) {
        const int hq = hq_base + qh_loc;
        const int r0 = qh_loc * 16 + g_id;
        const int r8 = r0 + 8;
        const int c_base = wc * 64;
        const bool fin0 = (sm_ok[r0] != 0) && isfin_f(sm_m[r0]) && isfin_f(sm_l[r0]) && (sm_l[r0] > 0.0f);
        const bool fin8 = (sm_ok[r8] != 0) && isfin_f(sm_m[r8]) && isfin_f(sm_l[r8]) && (sm_l[r8] > 0.0f);
        const float nan_v = __int_as_float(0x7fc00000);

        if (g_id < q_len) {
            const int64_t y_base = ((static_cast<int64_t>(b) * H_q + hq) * T + (q0 + g_id)) * D_v;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c0 = c_base + ni * 8 + 2 * t4;
                const int c1 = c0 + 1;
                if (c0 < D_v) store_bf16_f32(Y_out, y_base + c0, fin0 ? o_acc[ni][0] : nan_v);
                if (c1 < D_v) store_bf16_f32(Y_out, y_base + c1, fin0 ? o_acc[ni][1] : nan_v);
            }
            if (wc == 0 && t4 == 0) {
                const int64_t ms_idx = (static_cast<int64_t>(b) * H_q + hq) * T + (q0 + g_id);
                shift_ok_out[ms_idx] = fin0 ? 1u : 0u;
            }
        }
        if (g_id + 8 < q_len) {
            const int64_t y_base = ((static_cast<int64_t>(b) * H_q + hq) * T + (q0 + g_id + 8)) * D_v;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c0 = c_base + ni * 8 + 2 * t4;
                const int c1 = c0 + 1;
                if (c0 < D_v) store_bf16_f32(Y_out, y_base + c0, fin8 ? o_acc[ni][2] : nan_v);
                if (c1 < D_v) store_bf16_f32(Y_out, y_base + c1, fin8 ? o_acc[ni][3] : nan_v);
            }
            if (wc == 0 && t4 == 0) {
                const int64_t ms_idx = (static_cast<int64_t>(b) * H_q + hq) * T + (q0 + g_id + 8);
                shift_ok_out[ms_idx] = fin8 ? 1u : 0u;
            }
        }
    }
}

// ============================================================================
// KERNEL 4: Fused O(T log T) Exact Two-Pass FP32 Recomputing Flash Backward
// ============================================================================
// Pass 0 recomputes exact FP32 (m_bwd, z_bwd, y_bwd -> d_row) into sm_dq[wid] (0 extra SMEM);
// Pass 1 computes exact FP32 gradients with guaranteed `a_g - m_bwd <= 0.0f` (ZERO expf overflow at ANY scale!).
__device__ __forceinline__ void bwd_visit_group_warp(
    int bwd_pass,
    const float* sm_q_row,
    const float* sm_dy_row,
    float* sm_buf_row,          // Pass 0: y_num[0..D_v-1]; Pass 1: dq_acc[0..D_k-1] (nullable if !need_q)
    const void* K_tok,
    const float* K_node,
    int64_t k_off,
    const void* V_tok,
    const float* V_node,
    int64_t v_off,
    float* dK_dst,
    float* dV_dst,
    int D_k, int D_v, float scale,
    float& m_bwd, float& z_bwd, bool& p1_ok,
    float inv_z, float d_row,
    bool is_comp, float mult_f, float beta_hl, float bias_hl, bool cal_ok,
    float* sm_dbeta_slot, float* sm_dbias_slot,
    int lane
) {
    float dot = 0.0f;
    int bad_kv = 0;
    for (int c = lane; c < D_k; c += 32) {
        const float kv = (K_node != nullptr) ? K_node[k_off + c] : load_bf16_f32(K_tok, k_off + c);
        if (!isfin_f(kv)) bad_kv = 1;
        dot += sm_q_row[c] * (isfin_f(kv) ? kv : 0.0f);
    }
    dot = warp_sum_f(dot);
    const float raw_s = dot * scale;
    bool g_ok = (__any_sync(0xffffffffu, bad_kv) == 0) && isfin_f(raw_s) && (!is_comp || cal_ok);
    const float raw_safe = g_ok ? raw_s : 0.0f;
    float a_g = raw_safe;
    if (is_comp) {
        a_g = beta_hl * raw_safe + bias_hl;
        if (!isfin_f(a_g)) g_ok = false;
    }

    if (bwd_pass == 0) {
        int bad_v = 0;
        for (int c = lane; c < D_v; c += 32) {
            const float vv = (V_node != nullptr) ? V_node[v_off + c] : load_bf16_f32(V_tok, v_off + c);
            if (!isfin_f(vv)) bad_v = 1;
        }
        if (!g_ok || (__any_sync(0xffffffffu, bad_v) != 0)) {
            p1_ok = false;
            return;
        }
    }

    // Single shared IEEE expf() across Pass 0 and Pass 1 (cuts reg pressure & halves Pass-0 expf ops!):
    const bool m_fin = isfin_f(m_bwd);
    const bool gt_m = (bwd_pass == 0) && (!m_fin || (a_g > m_bwd));
    float exp_v = 1.0f;
    if (bwd_pass == 0) {
        if (m_fin) exp_v = expf(gt_m ? (m_bwd - a_g) : (a_g - m_bwd));
    } else {
        // Guaranteed `a_g <= m_bwd` from identical Pass-0 FP32 recompute -> ZERO expf overflow!
        exp_v = expf(a_g - m_bwd);
    }

    if (bwd_pass == 0) {
        const float alpha = (!m_fin) ? 0.0f : (gt_m ? exp_v : 1.0f);
        const float w_g = gt_m ? mult_f : (mult_f * exp_v);
        z_bwd = alpha * z_bwd + w_g;
        if (gt_m) m_bwd = a_g;
        for (int c = lane; c < D_v; c += 32) {
            const float vv = (V_node != nullptr) ? V_node[v_off + c] : load_bf16_f32(V_tok, v_off + c);
            sm_buf_row[c] = alpha * sm_buf_row[c] + w_g * (isfin_f(vv) ? vv : 0.0f);
        }
        return;
    }

    float dp = 0.0f;
    for (int c = lane; c < D_v; c += 32) {
        const float vv = (V_node != nullptr) ? V_node[v_off + c] : load_bf16_f32(V_tok, v_off + c);
        dp += sm_dy_row[c] * (isfin_f(vv) ? vv : 0.0f);
    }
    dp = warp_sum_f(dp);

    // R2-B1a: Correctly rounded IEEE division (`__fdiv_rn`) instead of `rcp * mul` so constant-V rows get exact 0 dQ/d_beta!
    // Contract: assumes BF16 TC operand domain (`|V| << FLT_MAX`, so online numerator stays within finite FP32).
    const float p_g = __fdiv_rn(mult_f * exp_v, inv_z);
    const float da_g = p_g * (dp - d_row);
    const float ds_g = is_comp ? (beta_hl * da_g) : da_g;

    if (is_comp && lane == 0) {
        if (sm_dbeta_slot != nullptr) atomicAdd(sm_dbeta_slot, da_g * raw_safe);
        if (sm_dbias_slot != nullptr) atomicAdd(sm_dbias_slot, da_g);
    }
    if (sm_buf_row != nullptr && ds_g != 0.0f) {
        for (int c = lane; c < D_k; c += 32) {
            const float kv = (K_node != nullptr) ? K_node[k_off + c] : load_bf16_f32(K_tok, k_off + c);
            sm_buf_row[c] += ds_g * (isfin_f(kv) ? kv : 0.0f);
        }
    }
    if (dK_dst != nullptr && ds_g != 0.0f) {
        const float ds_sc = ds_g * scale;
        for (int c = lane; c < D_k; c += 32) {
            atomicAdd(dK_dst + k_off + c, ds_sc * sm_q_row[c]);
        }
    }
    if (dV_dst != nullptr && p_g != 0.0f) {
        for (int c = lane; c < D_v; c += 32) {
            atomicAdd(dV_dst + v_off + c, p_g * sm_dy_row[c]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 3)
chord_v73d_dyadic_flash_bwd_bf16(
    const void* __restrict__ dY_in,          // [B, H_q, T, D_v]
    const void* __restrict__ Q_in,           // [B, H_q, T, D_k]
    const void* __restrict__ K_in,           // [B, H_k, T, D_k]
    const void* __restrict__ V_in,           // [B, H_v, T, D_v]
    const float* __restrict__ node_k,        // [B, H_k, total_slots, K_tot+1, D_k] FP32
    const float* __restrict__ node_v,        // [B, H_eff, total_slots, K_tot+1, D_v] FP32
    const uint8_t* __restrict__ shift_ok_in, // [B, H_q, T]
    const float* __restrict__ dyadic_beta,   // [H_q, L_max]
    const float* __restrict__ dyadic_bias,   // [H_q, L_max]
    const int32_t* __restrict__ seg_start,   // [B, T]
    float* __restrict__ dQ_out,              // [B, H_q, T, D_k] (nullable)
    float* __restrict__ dK_tok_out,          // [B, H_k, T, D_k] (nullable, zero-init)
    float* __restrict__ dV_tok_out,          // [B, H_v, T, D_v] (nullable, zero-init)
    float* __restrict__ d_node_k_out,        // [B, H_k, total_slots, K_tot+1, D_k] (nullable, zero-init)
    float* __restrict__ d_node_v_out,        // [B, H_eff, total_slots, K_tot+1, D_v] (nullable, zero-init)
    float* __restrict__ d_beta_out,          // [H_q, L_max] (nullable, zero-init)
    float* __restrict__ d_bias_out,          // [H_q, L_max] (nullable, zero-init)
    int B, int H_q, int H_k, int H_v, int H_eff, int T, int D_k, int D_v,
    int S, int W, int P, int K_tot, int n_levels, int L_max, int total_slots
) {
    // 12.1 KiB static SMEM (4 warps x (q[256] + dy[256] + dq/ynum[256]) + 2x16 calib accumulators)
    __shared__ float sm_q[4][kMaxD];
    __shared__ float sm_dy[4][kMaxD];
    __shared__ float sm_dq[4][kMaxD];
    __shared__ float sm_dbeta[kMaxLevels];
    __shared__ float sm_dbias[kMaxLevels];
    __shared__ float sm_scale;
    __shared__ float sm_w_invz[4];
    __shared__ float sm_w_drow[4];
    __shared__ int64_t sm_bwd_bhk;
    __shared__ int64_t sm_bwd_bhv;
    __shared__ int64_t sm_bwd_bhe;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int t0 = static_cast<int>(blockIdx.x) * 16;
    const int bh = static_cast<int>(blockIdx.y);
    const int b = bh / H_q;
    const int hq = bh % H_q;
    if (t0 >= T || b >= B) return;

    const int hk = hq / (H_q / H_k);
    const int hv = hq / (H_q / H_v);
    const int he = hq / (H_q / H_eff);
    if (tid < kMaxLevels) {
        sm_dbeta[tid] = 0.0f;
        sm_dbias[tid] = 0.0f;
    }
    if (tid == 0) {
        sm_scale = 1.0f / sqrtf(static_cast<float>(D_k));
        sm_bwd_bhk = static_cast<int64_t>(b) * H_k + hk;
        sm_bwd_bhv = static_cast<int64_t>(b) * H_v + hv;
        sm_bwd_bhe = static_cast<int64_t>(b) * H_eff + he;
    }
    __syncthreads();

    const int g_node = K_tot + 1;

    for (int qi = wid; qi < 16; qi += 4) {
        const int t = t0 + qi;
        if (t >= T) continue;

        const int64_t q_idx = (static_cast<int64_t>(b) * H_q + hq) * T + t;
        const int64_t q_off = q_idx * D_k;
        const int64_t y_off = q_idx * D_v;
        const bool row_ok = (shift_ok_in[q_idx] != 0u);

        // Zero-adjoint / invalid-row guard: write exact 0.0f to dQ and skip ALL group updates!
        int dy_nz = 0;
        if (row_ok) {
            for (int c = lane; c < D_v; c += 32) {
                const float dv = load_bf16_f32(dY_in, y_off + c);
                sm_dy[wid][c] = dv;
                if (dv != 0.0f) dy_nz = 1;
            }
        }
        if (!row_ok || (__any_sync(0xffffffffu, dy_nz) == 0)) {
            if (dQ_out != nullptr) {
                for (int c = lane; c < D_k; c += 32) dQ_out[q_off + c] = 0.0f;
            }
            continue;
        }

        int bad_q = 0;
        for (int c = lane; c < D_k; c += 32) {
            const float qv = load_bf16_f32(Q_in, q_off + c);
            if (!isfin_f(qv)) bad_q = 1;
            sm_q[wid][c] = isfin_f(qv) ? qv : 0.0f;
        }
        if (__any_sync(0xffffffffu, bad_q) != 0) {
            if (dQ_out != nullptr) {
                for (int c = lane; c < D_k; c += 32) dQ_out[q_off + c] = 0.0f;
            }
            continue;
        }
        for (int c = lane; c < D_v; c += 32) sm_dq[wid][c] = 0.0f;

        int64_t s64 = static_cast<int64_t>(seg_start[static_cast<int64_t>(b) * T + t]);
        if (s64 < 0) s64 = 0;
        if (s64 > t) s64 = t;
        const int64_t doc_len = static_cast<int64_t>(t) - s64 + 1;
        int64_t n_sk64 = doc_len - W;
        if (n_sk64 < 0) n_sk64 = 0;
        if (n_sk64 > S) n_sk64 = S;
        const int64_t rem_len = doc_len - (static_cast<int64_t>(W) + S);
        const int s = static_cast<int>(s64);
        const int n_sk = static_cast<int>(n_sk64);
        const int n_pg = (rem_len > 0) ? static_cast<int>(rem_len / P) : 0;
        const int rem_end = static_cast<int>(s64 + n_sk64 + static_cast<int64_t>(P) * n_pg);

        float m_bwd = neg_inf_f();
        float z_bwd = 0.0f;
        bool p1_ok = true;
        bool row_valid = true;
        if (lane == 0) {
            sm_w_invz[wid] = 0.0f;
            sm_w_drow[wid] = 0.0f;
        }
        __syncwarp(0xffffffffu);

        for (int bwd_pass = 0; bwd_pass < 2; ++bwd_pass) {
            float* buf_ptr = (bwd_pass == 0) ? sm_dq[wid] : ((dQ_out != nullptr) ? sm_dq[wid] : nullptr);

            // Unified 1-call-site warp-uniform iterator over sinks (0), local (1), and dyadic cut (2)
            // -> 1 single inlined copy of bwd_visit_group_warp & 1 single IEEE expf() (0 spills on sm_89 & sm_75!)
            int phase = (n_sk > 0) ? 0 : 1;
            int j_cur = (phase == 0) ? s : rem_end;
            int n_cur = n_pg;
            int off_l = 0;
            int lvl = 0;
            int r_idx = 0;
            int g_i = 0;
            int older = 0;
            int keep = 0;
            bool lvl_ready = false;

            while (phase < 3) {
                bool is_node = false;
                int64_t k_off = 0;
                int64_t v_off = 0;
                bool is_comp = false;
                float mult_f = 1.0f;
                float bh_c = 1.0f;
                float oh_c = 0.0f;
                bool cal_ok = true;
                int cur_lvl = 0;

                if (phase == 0) {
                    if (j_cur >= s + n_sk) {
                        phase = 1;
                        j_cur = rem_end;
                        continue;
                    }
                    k_off = (sm_bwd_bhk * T + j_cur) * D_k;
                    v_off = (sm_bwd_bhv * T + j_cur) * D_v;
                    ++j_cur;
                } else if (phase == 1) {
                    if (j_cur > t) {
                        phase = (n_levels > 0 && n_pg > 0) ? 2 : 3;
                        continue;
                    }
                    k_off = (sm_bwd_bhk * T + j_cur) * D_k;
                    v_off = (sm_bwd_bhv * T + j_cur) * D_v;
                    ++j_cur;
                } else {
                    if (lvl >= n_levels || n_cur <= 0) {
                        phase = 3;
                        break;
                    }
                    const int64_t w = static_cast<int64_t>(P) << lvl;
                    if (!lvl_ready) {
                        older = (n_cur > 2) ? ((n_cur - 2) >> 1) : 0;
                        keep = n_cur - 2 * older;
                        r_idx = 0;
                        g_i = 0;
                        lvl_ready = true;
                    }
                    if (r_idx >= keep) {
                        off_l += static_cast<int>(static_cast<int64_t>(T) / w);
                        n_cur = older;
                        ++lvl;
                        lvl_ready = false;
                        continue;
                    }
                    const int64_t blk_s = static_cast<int64_t>(s) + S + static_cast<int64_t>(2 * older + r_idx) * w;
                    const int64_t raw_slot = static_cast<int64_t>(off_l) + (blk_s / w);
                    const int g_cur = g_i;
                    if (++g_i >= g_node) {
                        g_i = 0;
                        ++r_idx;
                    }
                    if (raw_slot < 0 || raw_slot >= total_slots) continue;

                    is_node = true;
                    cur_lvl = lvl;
                    const int64_t n_res = w - K_tot;
                    const bool is_res = (g_cur == K_tot);
                    is_comp = is_res && (n_res > 1);
                    mult_f = is_res ? static_cast<float>(n_res) : 1.0f;
                    if (is_comp) {
                        const int64_t cal_idx = static_cast<int64_t>(hq) * L_max + lvl;
                        const float bh_raw = dyadic_beta[cal_idx];
                        const float oh_raw = dyadic_bias[cal_idx];
                        cal_ok = isfin_f(bh_raw) && isfin_f(oh_raw);
                        bh_c = cal_ok ? bh_raw : 1.0f;
                        oh_c = cal_ok ? oh_raw : 0.0f;
                    }
                    k_off = ((sm_bwd_bhk * total_slots + raw_slot) * g_node + g_cur) * D_k;
                    v_off = ((sm_bwd_bhe * total_slots + raw_slot) * g_node + g_cur) * D_v;
                }

                bwd_visit_group_warp(
                    bwd_pass, sm_q[wid], sm_dy[wid], buf_ptr,
                    is_node ? nullptr : K_in, is_node ? node_k : nullptr, k_off,
                    is_node ? nullptr : V_in, is_node ? node_v : nullptr, v_off,
                    is_node ? d_node_k_out : dK_tok_out,
                    is_node ? d_node_v_out : dV_tok_out,
                    D_k, D_v, sm_scale,
                    m_bwd, z_bwd, p1_ok, sm_w_invz[wid], sm_w_drow[wid],
                    is_comp, mult_f, bh_c, oh_c, cal_ok,
                    (is_comp && d_beta_out != nullptr) ? (sm_dbeta + cur_lvl) : nullptr,
                    (is_comp && d_bias_out != nullptr) ? (sm_dbias + cur_lvl) : nullptr,
                    lane
                );
            }

            if (bwd_pass == 0) {
                const bool z_ok = p1_ok && isfin_f(m_bwd) && isfin_f(z_bwd) && (z_bwd > 0.0f);
                const float z_safe = z_ok ? z_bwd : 1.0f;
                int bad_y = z_ok ? 0 : 1;
                float dr = 0.0f;
                for (int c = lane; c < D_v; c += 32) {
                    const float yv = z_ok ? __fdiv_rn(sm_dq[wid][c], z_safe) : 0.0f;
                    if (!isfin_f(yv)) bad_y = 1;
                    dr += sm_dy[wid][c] * yv;
                }
                if (__any_sync(0xffffffffu, bad_y) != 0) {
                    row_valid = false;
                    break;
                }
                dr = warp_sum_f(dr);
                if (lane == 0) {
                    sm_w_invz[wid] = z_safe;
                    sm_w_drow[wid] = dr;
                }
                __syncwarp(0xffffffffu);
                for (int c = lane; c < D_k; c += 32) sm_dq[wid][c] = 0.0f;
            }
        }

        if (dQ_out != nullptr) {
            const float sc_q = sm_scale;
            for (int c = lane; c < D_k; c += 32) {
                const float qv = load_bf16_f32(Q_in, q_off + c);
                dQ_out[q_off + c] = (row_valid && isfin_f(qv)) ? (sm_dq[wid][c] * sc_q) : 0.0f;
            }
        }
    }

    __syncthreads();
    if (tid < n_levels) {
        const int64_t cal_out_idx = static_cast<int64_t>(hq) * L_max + tid;
        if (d_beta_out != nullptr && sm_dbeta[tid] != 0.0f) atomicAdd(d_beta_out + cal_out_idx, sm_dbeta[tid]);
        if (d_bias_out != nullptr && sm_dbias[tid] != 0.0f) atomicAdd(d_bias_out + cal_out_idx, sm_dbias[tid]);
    }
}

// ============================================================================
// KERNEL 5: O(T) Top-Down Tree Adjoint Merge (`lvl = n_levels - 1 .. 1`)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
chord_v73d_dyadic_tree_bwd_merge_f32(
    const uint8_t* __restrict__ node_valid,   // [B, total_slots]
    const int32_t* __restrict__ left_child,   // [B, total_slots]
    const int32_t* __restrict__ right_child,  // [B, total_slots]
    const int32_t* __restrict__ chosen_loc,   // [B, H_k, total_slots, K_tot]
    const float* __restrict__ d_node_k,       // [B, H_k, total_slots, K_tot+1, D_k] (nullable)
    const float* __restrict__ d_node_v,       // [B, H_eff, total_slots, K_tot+1, D_v] (nullable)
    float* __restrict__ carry_prom_k,         // [B, H_k, total_slots, K_tot, D_k] (nullable)
    float* __restrict__ carry_res_k,          // [B, H_k, total_slots, D_k] (nullable)
    float* __restrict__ carry_prom_v,         // [B, H_eff, total_slots, K_tot, D_v] (nullable)
    float* __restrict__ carry_res_v,          // [B, H_eff, total_slots, D_v] (nullable)
    int B, int H_k, int H_eff, int D_k, int D_v, int K_tot,
    int w_cur, int cap_l, int off_l, int total_slots
) {
    __shared__ int sm_chosen[kMaxK];
    __shared__ uint8_t sm_is_prom[2 * kMaxK];

    const int j = static_cast<int>(blockIdx.x);
    const int bh = static_cast<int>(blockIdx.y);
    const int b = bh / H_k;
    const int hk = bh % H_k;
    const int tid = static_cast<int>(threadIdx.x);
    if (j >= cap_l || b >= B) return;

    const int slot = off_l + j;
    const int64_t bs = static_cast<int64_t>(b) * total_slots + slot;
    if (node_valid[bs] == 0u) return;

    const int c_left = left_child[bs];
    const int c_right = right_child[bs];
    if (c_left < 0 || c_left >= total_slots || c_right < 0 || c_right >= total_slots) return;
    const int g_node = K_tot + 1;
    const int M = 2 * K_tot;
    const float inv_n_res = 1.0f / static_cast<float>(w_cur - K_tot);
    const int64_t bh_k = static_cast<int64_t>(b) * H_k + hk;

    if (tid == 0) {
        for (int m = 0; m < M; ++m) sm_is_prom[m] = 0u;
        const int64_t cl_off = (bh_k * total_slots + slot) * K_tot;
        for (int s = 0; s < K_tot; ++s) {
            const int m = chosen_loc[cl_off + s];
            sm_chosen[s] = m;
            if (m >= 0 && m < M) sm_is_prom[m] = 1u;
        }
    }
    __syncthreads();

    if (d_node_k != nullptr && carry_res_k != nullptr) {
        const int64_t dnk_off = (bh_k * total_slots + slot) * g_node * D_k;
        const int64_t cpk_off = (bh_k * total_slots + slot) * K_tot * D_k;
        const int64_t crk_off = (bh_k * total_slots + slot) * D_k;
        const int64_t cpk_l = (bh_k * total_slots + c_left) * K_tot * D_k;
        const int64_t cpk_r = (bh_k * total_slots + c_right) * K_tot * D_k;
        const int64_t crk_l = (bh_k * total_slots + c_left) * D_k;
        const int64_t crk_r = (bh_k * total_slots + c_right) * D_k;

        for (int c = tid; c < D_k; c += 128) {
            const float g_res = d_node_k[dnk_off + static_cast<int64_t>(K_tot) * D_k + c] * inv_n_res + carry_res_k[crk_off + c];
            carry_res_k[crk_l + c] += g_res;
            carry_res_k[crk_r + c] += g_res;
            if (K_tot > 0 && carry_prom_k != nullptr) {
                for (int s = 0; s < K_tot; ++s) {
                    const int m = sm_chosen[s];
                    if (m >= 0 && m < M) {
                        const float g_p = d_node_k[dnk_off + static_cast<int64_t>(s) * D_k + c] + carry_prom_k[cpk_off + static_cast<int64_t>(s) * D_k + c];
                        if (m < K_tot) carry_prom_k[cpk_l + static_cast<int64_t>(m) * D_k + c] += g_p;
                        else carry_prom_k[cpk_r + static_cast<int64_t>(m - K_tot) * D_k + c] += g_p;
                    }
                }
                for (int m = 0; m < M; ++m) {
                    if (sm_is_prom[m] == 0u) {
                        if (m < K_tot) carry_prom_k[cpk_l + static_cast<int64_t>(m) * D_k + c] += g_res;
                        else carry_prom_k[cpk_r + static_cast<int64_t>(m - K_tot) * D_k + c] += g_res;
                    }
                }
            }
        }
    }

    if (d_node_v != nullptr && carry_res_v != nullptr) {
        const int he_per_hk = H_eff / H_k;
        for (int r = 0; r < he_per_hk; ++r) {
            const int he = hk * he_per_hk + r;
            const int64_t bh_e = static_cast<int64_t>(b) * H_eff + he;
            const int64_t dnv_off = (bh_e * total_slots + slot) * g_node * D_v;
            const int64_t cpv_off = (bh_e * total_slots + slot) * K_tot * D_v;
            const int64_t crv_off = (bh_e * total_slots + slot) * D_v;
            const int64_t cpv_l = (bh_e * total_slots + c_left) * K_tot * D_v;
            const int64_t cpv_r = (bh_e * total_slots + c_right) * K_tot * D_v;
            const int64_t crv_l = (bh_e * total_slots + c_left) * D_v;
            const int64_t crv_r = (bh_e * total_slots + c_right) * D_v;

            for (int c = tid; c < D_v; c += 128) {
                const float g_res = d_node_v[dnv_off + static_cast<int64_t>(K_tot) * D_v + c] * inv_n_res + carry_res_v[crv_off + c];
                carry_res_v[crv_l + c] += g_res;
                carry_res_v[crv_r + c] += g_res;
                if (K_tot > 0 && carry_prom_v != nullptr) {
                    for (int s = 0; s < K_tot; ++s) {
                        const int m = sm_chosen[s];
                        if (m >= 0 && m < M) {
                            const float g_p = d_node_v[dnv_off + static_cast<int64_t>(s) * D_v + c] + carry_prom_v[cpv_off + static_cast<int64_t>(s) * D_v + c];
                            if (m < K_tot) carry_prom_v[cpv_l + static_cast<int64_t>(m) * D_v + c] += g_p;
                            else carry_prom_v[cpv_r + static_cast<int64_t>(m - K_tot) * D_v + c] += g_p;
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        if (sm_is_prom[m] == 0u) {
                            if (m < K_tot) carry_prom_v[cpv_l + static_cast<int64_t>(m) * D_v + c] += g_res;
                            else carry_prom_v[cpv_r + static_cast<int64_t>(m - K_tot) * D_v + c] += g_res;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 6: O(T) Leaf Adjoint Scatter (`lvl == 0` -> dK_tok / dV_tok)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
chord_v73d_dyadic_tree_bwd_leaf_f32(
    const uint8_t* __restrict__ node_valid,   // [B, total_slots]
    const int32_t* __restrict__ node_start,   // [B, total_slots]
    const int32_t* __restrict__ chosen_loc,   // [B, H_k, total_slots, K_tot]
    const float* __restrict__ d_node_k,       // [B, H_k, total_slots, K_tot+1, D_k] (nullable)
    const float* __restrict__ d_node_v,       // [B, H_eff, total_slots, K_tot+1, D_v] (nullable)
    const float* __restrict__ carry_prom_k,   // [B, H_k, total_slots, K_tot, D_k] (nullable)
    const float* __restrict__ carry_res_k,    // [B, H_k, total_slots, D_k] (nullable)
    const float* __restrict__ carry_prom_v,   // [B, H_eff, total_slots, K_tot, D_v] (nullable)
    const float* __restrict__ carry_res_v,    // [B, H_eff, total_slots, D_v] (nullable)
    float* __restrict__ dK_tok,               // [B, H_k, T, D_k] (nullable)
    float* __restrict__ dV_tok,               // [B, H_v, T, D_v] (nullable)
    int B, int H_k, int H_v, int H_eff, int T, int D_k, int D_v,
    int P, int K_tot, int cap_0, int total_slots
) {
    __shared__ int sm_chosen[kMaxK];
    __shared__ uint8_t sm_is_prom[kMaxP];

    const int j = static_cast<int>(blockIdx.x);
    const int bh = static_cast<int>(blockIdx.y);
    const int b = bh / H_k;
    const int hk = bh % H_k;
    const int tid = static_cast<int>(threadIdx.x);
    if (j >= cap_0 || b >= B) return;

    const int64_t bs = static_cast<int64_t>(b) * total_slots + j;
    if (node_valid[bs] == 0u) return;

    const int a_safe = node_start[bs];
    if (a_safe < 0 || static_cast<int64_t>(a_safe) + P > T) return;
    const int g_node = K_tot + 1;
    const float inv_n_res = 1.0f / static_cast<float>(P - K_tot);
    const int64_t bh_k = static_cast<int64_t>(b) * H_k + hk;

    if (tid == 0) {
        for (int p = 0; p < P; ++p) sm_is_prom[p] = 0u;
        const int64_t cl_off = (bh_k * total_slots + j) * K_tot;
        for (int s = 0; s < K_tot; ++s) {
            const int p = chosen_loc[cl_off + s];
            sm_chosen[s] = p;
            if (p >= 0 && p < P) sm_is_prom[p] = 1u;
        }
    }
    __syncthreads();

    if (dK_tok != nullptr && d_node_k != nullptr && carry_res_k != nullptr) {
        const int64_t dnk_off = (bh_k * total_slots + j) * g_node * D_k;
        const int64_t cpk_off = (bh_k * total_slots + j) * K_tot * D_k;
        const int64_t crk_off = (bh_k * total_slots + j) * D_k;
        const int64_t dk_base = bh_k * T * D_k;
        for (int c = tid; c < D_k; c += 128) {
            const float g_res = d_node_k[dnk_off + static_cast<int64_t>(K_tot) * D_k + c] * inv_n_res + carry_res_k[crk_off + c];
            if (K_tot > 0 && carry_prom_k != nullptr) {
                for (int s = 0; s < K_tot; ++s) {
                    const int p_loc = sm_chosen[s];
                    if (p_loc >= 0 && p_loc < P) {
                        const float g_p = d_node_k[dnk_off + static_cast<int64_t>(s) * D_k + c] + carry_prom_k[cpk_off + static_cast<int64_t>(s) * D_k + c];
                        if (g_p != 0.0f) atomicAdd(dK_tok + dk_base + static_cast<int64_t>(a_safe + p_loc) * D_k + c, g_p);
                    }
                }
            }
            if (g_res != 0.0f) {
                for (int p = 0; p < P; ++p) {
                    if (sm_is_prom[p] == 0u) {
                        atomicAdd(dK_tok + dk_base + static_cast<int64_t>(a_safe + p) * D_k + c, g_res);
                    }
                }
            }
        }
    }

    if (dV_tok != nullptr && d_node_v != nullptr && carry_res_v != nullptr) {
        const int he_per_hk = H_eff / H_k;
        const int he_per_hv = H_eff / H_v;
        for (int r = 0; r < he_per_hk; ++r) {
            const int he = hk * he_per_hk + r;
            const int hv = he / he_per_hv;
            const int64_t bh_e = static_cast<int64_t>(b) * H_eff + he;
            const int64_t dnv_off = (bh_e * total_slots + j) * g_node * D_v;
            const int64_t cpv_off = (bh_e * total_slots + j) * K_tot * D_v;
            const int64_t crv_off = (bh_e * total_slots + j) * D_v;
            const int64_t dv_base = (static_cast<int64_t>(b) * H_v + hv) * T * D_v;
            for (int c = tid; c < D_v; c += 128) {
                const float g_res = d_node_v[dnv_off + static_cast<int64_t>(K_tot) * D_v + c] * inv_n_res + carry_res_v[crv_off + c];
                if (K_tot > 0 && carry_prom_v != nullptr) {
                    for (int s = 0; s < K_tot; ++s) {
                        const int p_loc = sm_chosen[s];
                        if (p_loc >= 0 && p_loc < P) {
                            const float g_p = d_node_v[dnv_off + static_cast<int64_t>(s) * D_v + c] + carry_prom_v[cpv_off + static_cast<int64_t>(s) * D_v + c];
                            if (g_p != 0.0f) atomicAdd(dV_tok + dv_base + static_cast<int64_t>(a_safe + p_loc) * D_v + c, g_p);
                        }
                    }
                }
                if (g_res != 0.0f) {
                    for (int p = 0; p < P; ++p) {
                        if (sm_is_prom[p] == 0u) {
                            atomicAdd(dV_tok + dv_base + static_cast<int64_t>(a_safe + p) * D_v + c, g_res);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 7: O(log T) Carry-Chain Persistent Decode Step (`ctz(n) = __ffs(n) - 1`)
// ============================================================================
// Single launch per decode token! 1 CTA per (b, hk), 128 threads (4 warps), 0 spills, CUDAGraph-safe!
extern "C" __global__ void __launch_bounds__(128, 3)
chord_v73d_dyadic_decode_step_bf16(
    const void* __restrict__ q_t,            // [B, H_q, D_k]
    const void* __restrict__ k_t,            // [B, H_k, D_k]
    const void* __restrict__ v_t,            // [B, H_v, D_v]
    const int32_t* __restrict__ step_pos,    // [1] device scalar 0-based position `t`
    const double* __restrict__ dir_bank,     // [H_k, K_dir, D_k] FP64 (nullable if K_dir == 0)
    const float* __restrict__ dyadic_beta,   // [H_q, L_max]
    const float* __restrict__ dyadic_bias,   // [H_q, L_max]
    void* __restrict__ sink_k,               // [B, H_k, S, D_k] (nullable if S == 0)
    void* __restrict__ sink_v,               // [B, H_eff, S, D_v] (nullable if S == 0; H_eff makes CTAs 100% disjoint!)
    uint8_t* __restrict__ sink_kv_safe,      // [B, H_eff, S] (nullable if S == 0)
    void* __restrict__ ring_k,               // [B, H_k, ring_cap, D_k]
    void* __restrict__ ring_v,               // [B, H_eff, ring_cap, D_v] (100% CTA-disjoint across all H_k/H_v!)
    uint8_t* __restrict__ ring_kv_safe,      // [B, H_eff, ring_cap]
    float* __restrict__ tree_k,              // [B, H_k, max_slots, K_tot+1, D_k] FP32
    float* __restrict__ tree_v,              // [B, H_eff, max_slots, K_tot+1, D_v] FP32
    float* __restrict__ tree_res_k_sum,      // [B, H_k, max_slots, D_k]
    float* __restrict__ tree_res_v_sum,      // [B, H_eff, max_slots, D_v]
    double* __restrict__ tree_prio,          // [B, H_k, max_slots, K_tot, K_tot]
    uint8_t* __restrict__ tree_kv_safe,      // [B, H_eff, max_slots]
    void* __restrict__ y_out,                // [B, H_q, D_v]
    int B, int H_q, int H_k, int H_v, int H_eff, int D_k, int D_v,
    int S, int W, int P, int K_out, int K_dir, int num_dir_inv, int rot_dim,
    int ring_cap, int max_seq, int max_levels, int L_max, int max_slots, int dtype_code
) {
    union SmDecWork {
        struct {
            double a[4][kMaxD];
            double b[4][kMaxD / 2];
        } red;
        struct {
            float q[4][kMaxD];
            float o[4][kMaxD];
        } dec;
    };
    __shared__ float sm_k_ref[kMaxD];
    __shared__ double sm_dref_mean[kMaxD];
    __shared__ double sm_prio[kMaxP * kMaxK];  // also reused for 2*kMaxK * kMaxK <= 162 < 288!
    __shared__ SmDecWork sm_work;              // 12,288 B: Phase-2a FP64 tree-sum / Phase-3 per-warp Q&O
    __shared__ int sm_chosen[kMaxK];
    __shared__ uint8_t sm_is_prom[kMaxP];
    __shared__ int sm_k_safe;                  // B5: dedicated K-safety flag (never overwritten in V loop!)
    __shared__ int sm_v_safe;                  // B5: dedicated V-safety flag (zero WAR hazard!)
    __shared__ int sm_bank_ok;
    __shared__ float sm_dec_scale;

    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / H_k;
    const int hk = bh % H_k;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (b >= B) return;

    const int t = step_pos[0];
    if (t < 0 || t >= max_seq) return;
    const int m = t + 1;
    const int K_tot = K_out + K_dir;
    const int g_node = K_tot + 1;
    const int he_per_hk = H_eff / H_k;
    const int he_per_hv = H_eff / H_v;
    const int r_slot = t % ring_cap;

    const int64_t bh_k = static_cast<int64_t>(b) * H_k + hk;
    const int64_t kt_base = bh_k * D_k;
    const int64_t rk_base = (bh_k * ring_cap + r_slot) * D_k;
    const int64_t sk_base = (bh_k * S + t) * D_k;

    if (tid == 0) {
        sm_k_safe = 1;
        sm_bank_ok = 1;
        sm_dec_scale = 1.0f / sqrtf(static_cast<float>(D_k));
    }
    __syncthreads();

    // 1. Write current token K to ring (and sink if t < S), checking K finiteness
    int bad_k = 0;
    for (int c = tid; c < D_k; c += 128) {
        const float kv = load_f32(k_t, kt_base + c, dtype_code);
        if (!isfin_f(kv)) bad_k = 1;
        const float ks = isfin_f(kv) ? kv : 0.0f;
        store_f32(ring_k, rk_base + c, ks, dtype_code);
        if (t < S && sink_k != nullptr) store_f32(sink_k, sk_base + c, ks, dtype_code);
    }
    if (__any_sync(0xffffffffu, bad_k) && lane == 0) atomicAnd(&sm_k_safe, 0);
    if (K_dir > 0 && dir_bank != nullptr) {
        const int64_t db_base = static_cast<int64_t>(hk) * K_dir * D_k;
        int bad_b = 0;
        for (int idx = tid; idx < K_dir * D_k; idx += 128) {
            if (!isfin_d(dir_bank[db_base + idx])) bad_b = 1;
        }
        if (__any_sync(0xffffffffu, bad_b) && lane == 0) atomicAnd(&sm_bank_ok, 0);
    }
    __syncthreads();
    const int cur_k_ok = sm_k_safe;
    const int bank_ok = sm_bank_ok;

    // Write current token V to CTA-disjoint [B, H_eff, ...] ring (and sink if t < S)
    for (int r = 0; r < he_per_hk; ++r) {
        const int he = hk * he_per_hk + r;
        const int hv = he / he_per_hv;
        const int64_t bh_v = static_cast<int64_t>(b) * H_v + hv;
        const int64_t bh_e = static_cast<int64_t>(b) * H_eff + he;
        const int64_t vt_base = bh_v * D_v;
        const int64_t rv_base = (bh_e * ring_cap + r_slot) * D_v;
        const int64_t sv_base = (bh_e * S + t) * D_v;

        if (tid == 0) sm_v_safe = 1;
        __syncthreads();
        int bad_v = 0;
        for (int c = tid; c < D_v; c += 128) {
            const float vv = load_f32(v_t, vt_base + c, dtype_code);
            if (!isfin_f(vv)) bad_v = 1;
            const float vs = isfin_f(vv) ? vv : 0.0f;
            store_f32(ring_v, rv_base + c, vs, dtype_code);
            if (t < S && sink_v != nullptr) store_f32(sink_v, sv_base + c, vs, dtype_code);
        }
        if (__any_sync(0xffffffffu, bad_v) && lane == 0) atomicAnd(&sm_v_safe, 0);
        __syncthreads();
        if (tid == 0) {
            const uint8_t ok_u = (cur_k_ok != 0 && sm_v_safe != 0) ? 1u : 0u;
            ring_kv_safe[bh_e * ring_cap + r_slot] = ok_u;
            if (t < S && sink_kv_safe != nullptr) sink_kv_safe[bh_e * S + t] = ok_u;
        }
        __syncthreads();
    }

    // 2. O(log T) carry-chain page closure: `ctz(n) = __ffs(n) - 1` (Astra §4.8!)
    const int64_t ws_sum = static_cast<int64_t>(W) + S;
    const int64_t wsp_sum = ws_sum + P;
    const int max_pages = (static_cast<int64_t>(max_seq) > ws_sum)
        ? static_cast<int>((static_cast<int64_t>(max_seq) - ws_sum) / P)
        : 0;
    if (max_levels > 0 && max_slots > 0 && static_cast<int64_t>(m) >= wsp_sum && ((static_cast<int64_t>(m) - ws_sum) % P) == 0) {
        const int n = static_cast<int>((static_cast<int64_t>(m) - ws_sum) / P);
        const int leaf_j = n - 1;
        const int64_t leaf_a = static_cast<int64_t>(S) + static_cast<int64_t>(leaf_j) * P;
        const int leaf_slot = leaf_j;  // off_0 == 0 always!
        if (leaf_slot >= 0 && leaf_slot < max_slots) {
            // 2a. Build new leaf `leaf_slot` directly from ring buffer [leaf_a .. leaf_a + P - 1]
            // Exact adjacent-pair FP64 `d_ref_mean` matching `_fixed_tree_sum_last`!
            for (int c = wid; c < D_k; c += 4) {
                const int r0 = static_cast<int>(leaf_a % ring_cap);
                const float s0 = load_f32(ring_k, (bh_k * ring_cap + r0) * D_k + c, dtype_code);
                if (lane == 0) sm_k_ref[c] = s0;
                if (lane < P) {
                    const int rp = static_cast<int>((leaf_a + lane) % ring_cap);
                    const float sp = load_f32(ring_k, (bh_k * ring_cap + rp) * D_k + c, dtype_code);
                    sm_work.red.a[wid][lane] = static_cast<double>(sp) - static_cast<double>(s0);
                }
                __syncwarp(0xffffffffu);
                const double dsum = fixed_tree_sum_warp_d(sm_work.red.a[wid], sm_work.red.b[wid], P, lane);
                if (lane == 0) sm_dref_mean[c] = dsum / static_cast<double>(P);
            }
            __syncthreads();

            if (K_out > 0) {
                for (int p = wid; p < P; p += 4) {
                    const int rp = static_cast<int>((leaf_a + p) % ring_cap);
                    const int64_t kp_base = (bh_k * ring_cap + rp) * D_k;
                    for (int c = lane; c < D_k; c += 32) {
                        const double sp = static_cast<double>(load_f32(ring_k, kp_base + c, dtype_code));
                        const double d = (sp - static_cast<double>(sm_k_ref[c])) - sm_dref_mean[c];
                        sm_work.red.a[wid][c] = d * d;
                    }
                    __syncwarp(0xffffffffu);
                    const double acc = fixed_tree_sum_warp_d(sm_work.red.a[wid], sm_work.red.b[wid], D_k, lane);
                    if (lane == 0) sm_prio[p * K_tot + 0] = isfin_d(acc) ? acc : -1.0e300;
                }
            }
            if (K_dir > 0 && dir_bank != nullptr) {
                const int64_t db_base = static_cast<int64_t>(hk) * K_dir * D_k;
                const int rot_end = (rot_dim < D_k) ? rot_dim : D_k;
                const int total_pu = P * K_dir;
                for (int pu = wid; pu < total_pu; pu += 4) {
                    const int p = pu / K_dir;
                    const int u = pu % K_dir;
                    const bool zero_rot = (u < num_dir_inv) && (rot_end > 0);
                    const int rp = static_cast<int>((leaf_a + p) % ring_cap);
                    const int64_t kp_base = (bh_k * ring_cap + rp) * D_k;
                    const int64_t u_base = db_base + static_cast<int64_t>(u) * D_k;
                    for (int c = lane; c < D_k; c += 32) {
                        double prod = 0.0;
                        if (!zero_rot || c >= rot_end) {
                            const double sp = static_cast<double>(load_f32(ring_k, kp_base + c, dtype_code));
                            const double uv = dir_bank[u_base + c];
                            const double su = isfin_d(uv) ? uv : 0.0;
                            prod = sp * su;
                        }
                        sm_work.red.a[wid][c] = prod;
                    }
                    __syncwarp(0xffffffffu);
                    const double acc = fixed_tree_sum_warp_d(sm_work.red.a[wid], sm_work.red.b[wid], D_k, lane);
                    if (lane == 0) sm_prio[p * K_tot + K_out + u] = isfin_d(acc) ? acc : -1.0e300;
                }
            }
            __syncthreads();

            if (tid == 0) select_k_promoted_serial(sm_prio, P, K_tot, sm_chosen, sm_is_prom);
            __syncthreads();

            if (K_tot > 0 && tree_prio != nullptr) {
                const int64_t pr_dst0 = (bh_k * max_slots + leaf_slot) * K_tot * K_tot;
                for (int idx = tid; idx < K_tot * K_tot; idx += 128) {
                    const int s_i = idx / K_tot;
                    const int ch = idx % K_tot;
                    tree_prio[pr_dst0 + idx] = sm_prio[sm_chosen[s_i] * K_tot + ch];
                }
            }
            const float inv_n0 = 1.0f / static_cast<float>(P - K_tot);
            const int64_t tk_dst0 = (bh_k * max_slots + leaf_slot) * g_node * D_k;
            const int64_t trk_dst0 = (bh_k * max_slots + leaf_slot) * D_k;
            for (int c = tid; c < D_k; c += 128) {
                for (int s_i = 0; s_i < K_tot; ++s_i) {
                    const int rp = static_cast<int>((leaf_a + sm_chosen[s_i]) % ring_cap);
                    tree_k[tk_dst0 + static_cast<int64_t>(s_i) * D_k + c] =
                        load_f32(ring_k, (bh_k * ring_cap + rp) * D_k + c, dtype_code);
                }
                float rsum = 0.0f;
                for (int p = 0; p < P; ++p) {
                    if (sm_is_prom[p] == 0u) {
                        const int rp = static_cast<int>((leaf_a + p) % ring_cap);
                        rsum += load_f32(ring_k, (bh_k * ring_cap + rp) * D_k + c, dtype_code);
                    }
                }
                tree_res_k_sum[trk_dst0 + c] = rsum;
                tree_k[tk_dst0 + static_cast<int64_t>(K_tot) * D_k + c] = rsum * inv_n0;
            }
            for (int r = 0; r < he_per_hk; ++r) {
                const int he = hk * he_per_hk + r;
                const int64_t bh_e = static_cast<int64_t>(b) * H_eff + he;
                const int64_t tv_dst0 = (bh_e * max_slots + leaf_slot) * g_node * D_v;
                const int64_t trv_dst0 = (bh_e * max_slots + leaf_slot) * D_v;
                for (int c = tid; c < D_v; c += 128) {
                    for (int s_i = 0; s_i < K_tot; ++s_i) {
                        const int rp = static_cast<int>((leaf_a + sm_chosen[s_i]) % ring_cap);
                        tree_v[tv_dst0 + static_cast<int64_t>(s_i) * D_v + c] =
                            load_f32(ring_v, (bh_e * ring_cap + rp) * D_v + c, dtype_code);
                    }
                    float rsum = 0.0f;
                    for (int p = 0; p < P; ++p) {
                        if (sm_is_prom[p] == 0u) {
                            const int rp = static_cast<int>((leaf_a + p) % ring_cap);
                            rsum += load_f32(ring_v, (bh_e * ring_cap + rp) * D_v + c, dtype_code);
                        }
                    }
                    tree_res_v_sum[trv_dst0 + c] = rsum;
                    tree_v[tv_dst0 + static_cast<int64_t>(K_tot) * D_v + c] = rsum * inv_n0;
                }
                if (tid == 0) {
                    uint8_t lf_ok = (bank_ok != 0) ? 1u : 0u;
                    for (int p = 0; p < P; ++p) {
                        lf_ok &= ring_kv_safe[bh_e * ring_cap + static_cast<int>((leaf_a + p) % ring_cap)];
                    }
                    tree_kv_safe[bh_e * max_slots + leaf_slot] = lf_ok;
                }
            }
            __syncthreads();

            // 2b. Binary carry chain: `ctz(n) = __ffs(n) - 1` completed parent merges!
            const int carry = __ffs(n) - 1;
            const int max_l = (carry < (max_levels - 1)) ? carry : (max_levels - 1);
            int off_prev = 0;
            int off_cur = max_pages;
            for (int l = 1; l <= max_l; ++l) {
                const int par_j = (n >> l) - 1;
                const int par_slot = off_cur + par_j;
                const int c_left = off_prev + 2 * par_j;
                const int c_right = c_left + 1;
                off_prev = off_cur;
                off_cur += (max_pages >> l);
                if (par_slot < 0 || par_slot >= max_slots || c_left < 0 || c_right >= max_slots) break;
                const int w_cur = P << l;
                const int M = 2 * K_tot;
                const float inv_nl = 1.0f / static_cast<float>(w_cur - K_tot);

                if (K_tot > 0 && tree_prio != nullptr) {
                    const int64_t pr_l = (bh_k * max_slots + c_left) * K_tot * K_tot;
                    const int64_t pr_r = (bh_k * max_slots + c_right) * K_tot * K_tot;
                    const int64_t pr_d = (bh_k * max_slots + par_slot) * K_tot * K_tot;
                    for (int idx = tid; idx < K_tot * K_tot; idx += 128) {
                        sm_prio[idx] = tree_prio[pr_l + idx];
                        sm_prio[K_tot * K_tot + idx] = tree_prio[pr_r + idx];
                    }
                    __syncthreads();
                    if (tid == 0) select_k_promoted_serial(sm_prio, M, K_tot, sm_chosen, sm_is_prom);
                    __syncthreads();
                    for (int idx = tid; idx < K_tot * K_tot; idx += 128) {
                        const int s_i = idx / K_tot;
                        const int ch = idx % K_tot;
                        tree_prio[pr_d + idx] = sm_prio[sm_chosen[s_i] * K_tot + ch];
                    }
                } else {
                    if (tid == 0) select_k_promoted_serial(sm_prio, M, K_tot, sm_chosen, sm_is_prom);
                    __syncthreads();
                }

                const int64_t tk_d = (bh_k * max_slots + par_slot) * g_node * D_k;
                const int64_t tk_l = (bh_k * max_slots + c_left) * g_node * D_k;
                const int64_t tk_r = (bh_k * max_slots + c_right) * g_node * D_k;
                const int64_t trk_d = (bh_k * max_slots + par_slot) * D_k;
                const int64_t trk_l = (bh_k * max_slots + c_left) * D_k;
                const int64_t trk_r = (bh_k * max_slots + c_right) * D_k;
                for (int c = tid; c < D_k; c += 128) {
                    for (int s_i = 0; s_i < K_tot; ++s_i) {
                        const int mm = sm_chosen[s_i];
                        const int64_t src_b = (mm < K_tot) ? (tk_l + static_cast<int64_t>(mm) * D_k)
                                                           : (tk_r + static_cast<int64_t>(mm - K_tot) * D_k);
                        tree_k[tk_d + static_cast<int64_t>(s_i) * D_k + c] = tree_k[src_b + c];
                    }
                    float rsum = tree_res_k_sum[trk_l + c] + tree_res_k_sum[trk_r + c];
                    for (int mm = 0; mm < M; ++mm) {
                        if (sm_is_prom[mm] == 0u) {
                            const int64_t src_b = (mm < K_tot) ? (tk_l + static_cast<int64_t>(mm) * D_k)
                                                               : (tk_r + static_cast<int64_t>(mm - K_tot) * D_k);
                            rsum += tree_k[src_b + c];
                        }
                    }
                    tree_res_k_sum[trk_d + c] = rsum;
                    tree_k[tk_d + static_cast<int64_t>(K_tot) * D_k + c] = rsum * inv_nl;
                }

                for (int r = 0; r < he_per_hk; ++r) {
                    const int he = hk * he_per_hk + r;
                    const int64_t bh_e = static_cast<int64_t>(b) * H_eff + he;
                    const int64_t tv_d = (bh_e * max_slots + par_slot) * g_node * D_v;
                    const int64_t tv_l = (bh_e * max_slots + c_left) * g_node * D_v;
                    const int64_t tv_r = (bh_e * max_slots + c_right) * g_node * D_v;
                    const int64_t trv_d = (bh_e * max_slots + par_slot) * D_v;
                    const int64_t trv_l = (bh_e * max_slots + c_left) * D_v;
                    const int64_t trv_r = (bh_e * max_slots + c_right) * D_v;
                    for (int c = tid; c < D_v; c += 128) {
                        for (int s_i = 0; s_i < K_tot; ++s_i) {
                            const int mm = sm_chosen[s_i];
                            const int64_t src_b = (mm < K_tot) ? (tv_l + static_cast<int64_t>(mm) * D_v)
                                                               : (tv_r + static_cast<int64_t>(mm - K_tot) * D_v);
                            tree_v[tv_d + static_cast<int64_t>(s_i) * D_v + c] = tree_v[src_b + c];
                        }
                        float rsum = tree_res_v_sum[trv_l + c] + tree_res_v_sum[trv_r + c];
                        for (int mm = 0; mm < M; ++mm) {
                            if (sm_is_prom[mm] == 0u) {
                                const int64_t src_b = (mm < K_tot) ? (tv_l + static_cast<int64_t>(mm) * D_v)
                                                                   : (tv_r + static_cast<int64_t>(mm - K_tot) * D_v);
                                rsum += tree_v[src_b + c];
                            }
                        }
                        tree_res_v_sum[trv_d + c] = rsum;
                        tree_v[tv_d + static_cast<int64_t>(K_tot) * D_v + c] = rsum * inv_nl;
                    }
                    if (tid == 0) {
                        tree_kv_safe[bh_e * max_slots + par_slot] =
                            (tree_kv_safe[bh_e * max_slots + c_left] & tree_kv_safe[bh_e * max_slots + c_right]);
                    }
                }
                __syncthreads();
            }
        }
    }

    // 3. O(log T) online softmax decode across ALL rep_qk query heads sharing hk (1 warp per Q-head!)
    const int rep_qk = H_q / H_k;
    int64_t n_sk64 = static_cast<int64_t>(m) - W;
    if (n_sk64 < 0) n_sk64 = 0;
    if (n_sk64 > S) n_sk64 = S;
    const int n_sk = static_cast<int>(n_sk64);
    const int64_t rem_len64 = static_cast<int64_t>(m) - ws_sum;
    const int n_pg = (rem_len64 > 0) ? static_cast<int>(rem_len64 / P) : 0;
    const int rem_end = n_sk + P * n_pg;

    for (int r = wid; r < rep_qk; r += 4) {
        const int hq = hk * rep_qk + r;
        const int he = hq / (H_q / H_eff);
        const int64_t bh_e = static_cast<int64_t>(b) * H_eff + he;
        const int64_t q_off = (static_cast<int64_t>(b) * H_q + hq) * D_k;
        const int64_t y_off = (static_cast<int64_t>(b) * H_q + hq) * D_v;

        int bad_q = 0;
        for (int c = lane; c < D_k; c += 32) {
            const float qv = load_f32(q_t, q_off + c, dtype_code);
            if (!isfin_f(qv)) { bad_q = 1; sm_work.dec.q[wid][c] = 0.0f; }
            else sm_work.dec.q[wid][c] = qv;
        }
        for (int c = lane; c < D_v; c += 32) sm_work.dec.o[wid][c] = 0.0f;
        bool row_ok = (__any_sync(0xffffffffu, bad_q) == 0);
        float m_cur = neg_inf_f();
        float l_cur = 0.0f;

        auto attend_group = [&](const void* k_tok, const float* k_node, int64_t k_off,
                                const void* v_tok, const float* v_node, int64_t v_off,
                                uint8_t kv_ok, bool is_comp, float mult_f, float beta_hl, float bias_hl) {
            float dot = 0.0f;
            for (int c = lane; c < D_k; c += 32) {
                const float kv = (k_node != nullptr) ? k_node[k_off + c] : load_f32(k_tok, k_off + c, dtype_code);
                dot += sm_work.dec.q[wid][c] * kv;
            }
            dot = warp_sum_f(dot);
            const float raw_s = dot * sm_dec_scale;
            bool g_ok = (kv_ok != 0u) && isfin_f(raw_s);
            float a_g = g_ok ? raw_s : 0.0f;
            if (is_comp) {
                if (!isfin_f(beta_hl) || !isfin_f(bias_hl)) g_ok = false;
                else {
                    a_g = beta_hl * a_g + bias_hl;
                    if (!isfin_f(a_g)) g_ok = false;
                }
            }
            if (!g_ok) { row_ok = false; return; }
            const bool m_fin = isfin_f(m_cur);
            const bool gt_m = !m_fin || (a_g > m_cur);
            const float exp_v = m_fin ? expf(gt_m ? (m_cur - a_g) : (a_g - m_cur)) : 1.0f;
            const float alpha = (!m_fin) ? 0.0f : (gt_m ? exp_v : 1.0f);
            const float w_g = gt_m ? mult_f : (mult_f * exp_v);
            l_cur = alpha * l_cur + w_g;
            if (gt_m) m_cur = a_g;
            for (int c = lane; c < D_v; c += 32) {
                const float vv = (v_node != nullptr) ? v_node[v_off + c] : load_f32(v_tok, v_off + c, dtype_code);
                sm_work.dec.o[wid][c] = alpha * sm_work.dec.o[wid][c] + w_g * vv;
            }
        };

        // 3a/3b/3c. Unified 1-call-site iterator over sinks (0), local ring (1), and O(log T) dyadic tree (2)!
        int phase = (n_sk > 0) ? 0 : 1;
        int j_cur = (phase == 0) ? 0 : rem_end;
        int n_cur = n_pg;
        int off_l = 0;
        int l_cur_lvl = 0;
        int kk_idx = 0;
        int gi_idx = 0;
        int older = 0;
        int keep = 0;
        bool lvl_ready = false;

        while (phase < 3) {
            const void* k_tok = nullptr;
            const float* k_node = nullptr;
            int64_t k_off = 0;
            const void* v_tok = nullptr;
            const float* v_node = nullptr;
            int64_t v_off = 0;
            uint8_t kv_ok = 1u;
            bool is_comp = false;
            float mult_f = 1.0f;
            float bh_l = 1.0f;
            float oh_l = 0.0f;

            if (phase == 0) {
                if (j_cur >= n_sk) {
                    phase = 1;
                    j_cur = rem_end;
                    continue;
                }
                k_tok = sink_k;
                v_tok = sink_v;
                k_off = (bh_k * S + j_cur) * D_k;
                v_off = (bh_e * S + j_cur) * D_v;
                kv_ok = sink_kv_safe[bh_e * S + j_cur];
                ++j_cur;
            } else if (phase == 1) {
                if (j_cur > t) {
                    phase = (max_levels > 0 && n_pg > 0) ? 2 : 3;
                    continue;
                }
                const int slot_p = j_cur % ring_cap;
                k_tok = ring_k;
                v_tok = ring_v;
                k_off = (bh_k * ring_cap + slot_p) * D_k;
                v_off = (bh_e * ring_cap + slot_p) * D_v;
                kv_ok = ring_kv_safe[bh_e * ring_cap + slot_p];
                ++j_cur;
            } else {
                if (l_cur_lvl >= max_levels || n_cur <= 0) {
                    phase = 3;
                    break;
                }
                if (!lvl_ready) {
                    older = (n_cur > 2) ? ((n_cur - 2) >> 1) : 0;
                    keep = n_cur - 2 * older;
                    kk_idx = 0;
                    gi_idx = 0;
                    lvl_ready = true;
                }
                if (kk_idx >= keep) {
                    off_l += (max_pages >> l_cur_lvl);
                    n_cur = older;
                    ++l_cur_lvl;
                    lvl_ready = false;
                    continue;
                }
                const int slot = off_l + (2 * older + kk_idx);
                const int gi = gi_idx;
                if (++gi_idx >= g_node) {
                    gi_idx = 0;
                    ++kk_idx;
                }
                if (slot < 0 || slot >= max_slots) continue;

                const int w = P << l_cur_lvl;
                const int n_res = w - K_tot;
                const bool is_res = (gi == K_tot);
                is_comp = is_res && (n_res > 1);
                mult_f = is_res ? static_cast<float>(n_res) : 1.0f;
                if (is_comp) {
                    const int l_eff = (l_cur_lvl < L_max) ? l_cur_lvl : (L_max - 1);
                    const int64_t cal_idx = static_cast<int64_t>(hq) * L_max + l_eff;
                    bh_l = dyadic_beta[cal_idx];
                    oh_l = dyadic_bias[cal_idx];
                }
                k_node = tree_k;
                v_node = tree_v;
                k_off = ((bh_k * max_slots + slot) * g_node + gi) * D_k;
                v_off = ((bh_e * max_slots + slot) * g_node + gi) * D_v;
                kv_ok = tree_kv_safe[bh_e * max_slots + slot];
            }

            attend_group(k_tok, k_node, k_off, v_tok, v_node, v_off, kv_ok, is_comp, mult_f, bh_l, oh_l);
        }

        const bool z_ok = row_ok && isfin_f(m_cur) && isfin_f(l_cur) && (l_cur > 0.0f);
        const float inv_l = z_ok ? (1.0f / l_cur) : 0.0f;
        int bad_y = z_ok ? 0 : 1;
        for (int c = lane; c < D_v; c += 32) {
            const float ov = sm_work.dec.o[wid][c] * inv_l;
            sm_work.dec.o[wid][c] = ov;
            if (!isfin_target(ov, dtype_code)) bad_y = 1;
        }
        const bool y_ok = (__any_sync(0xffffffffu, bad_y) == 0);
        const float nan_v = __int_as_float(0x7fc00000);
        for (int c = lane; c < D_v; c += 32) {
            store_f32(y_out, y_off + c, y_ok ? sm_work.dec.o[wid][c] : nan_v, dtype_code);
        }
    }
}

}  // namespace chord_v73d_mk
"""


# ============================================================================
# SECTION 2: C++20 PyTorch Bindings (Strict Checks, Dispatch Counters, Zero Sync)
# ============================================================================

_V73D_CUDA_BINDINGS_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <atomic>
#include <cstdint>
#include <limits>
#include <numeric>
#include <tuple>
#include <vector>

namespace {

static int dtype_to_code(const torch::Tensor& t, const char* name) {
    const auto st = t.scalar_type();
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, name, ": expected float32/float16/bfloat16, got ", t.dtype());
}

static void check_plain_cuda(const torch::Tensor& t, const char* name, const torch::Device& dev) {
    TORCH_CHECK(t.defined(), name, ": undefined tensor");
    TORCH_CHECK(t.layout() == torch::kStrided, name, ": must be strided");
    TORCH_CHECK(t.is_cuda() && t.device() == dev, name, ": device mismatch");
    TORCH_CHECK(t.is_contiguous(), name, ": must be contiguous");
    TORCH_CHECK(!t.is_conj() && !t.is_neg(), name, ": conj/neg views unsupported");
}

static void check_writable_cuda(const torch::Tensor& t, const char* name, const torch::Device& dev) {
    check_plain_cuda(t, name, dev);
    TORCH_CHECK(!t.is_inference(), name, ": inference-mode tensor cannot be written in place");
}

static int check_i32_dim(int64_t v, const char* name, int64_t lo, int64_t hi = std::numeric_limits<int32_t>::max()) {
    TORCH_CHECK(v >= lo && v <= hi, name, " (", v, ") out of range [", lo, ", ", hi, "]");
    return static_cast<int>(v);
}

static int64_t checked_mul_i64(int64_t a, int64_t b, const char* ctx) {
    TORCH_CHECK(a >= 0 && b >= 0, ctx, ": negative size");
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
        TORCH_CHECK(false, ctx, ": int64 overflow");
    }
    return a * b;
}

static int64_t checked_add_i64(int64_t a, int64_t b, const char* ctx) {
    if ((b > 0 && a > std::numeric_limits<int64_t>::max() - b) ||
        (b < 0 && a < std::numeric_limits<int64_t>::min() - b)) {
        TORCH_CHECK(false, ctx, ": int64 overflow");
    }
    return a + b;
}

static int expected_dyadic_levels(int64_t seqlen, int64_t S, int64_t W, int64_t P) {
    const int64_t ws = checked_add_i64(W, S, "W+S");
    const int64_t rem = (seqlen > ws) ? (seqlen - ws) : 0;
    int64_t n_pages = rem / P;
    int n_levels = 0;
    while (n_pages > 0) {
        ++n_levels;
        n_pages = (n_pages > 2) ? ((n_pages - 2) / 2) : 0;
    }
    return n_levels;
}

static bool spans_overlap(const torch::Tensor& a, const torch::Tensor& b) {
    if (!a.defined() || !b.defined() || a.numel() == 0 || b.numel() == 0) return false;
    if (a.device() != b.device()) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a.data_ptr());
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b.data_ptr());
    const uintptr_t a1 = a0 + static_cast<uintptr_t>(a.numel()) * static_cast<uintptr_t>(a.element_size());
    const uintptr_t b1 = b0 + static_cast<uintptr_t>(b.numel()) * static_cast<uintptr_t>(b.element_size());
    return (a0 < b1) && (b0 < a1);
}

struct DyadicDispatchCounters {
    std::atomic<int64_t> tree_leaf{0};
    std::atomic<int64_t> tree_merge{0};
    std::atomic<int64_t> flash_fwd{0};
    std::atomic<int64_t> flash_bwd{0};
    std::atomic<int64_t> tree_bwd_merge{0};
    std::atomic<int64_t> tree_bwd_leaf{0};
    std::atomic<int64_t> decode_step{0};
};

static DyadicDispatchCounters& g_dyadic_dispatch() {
    static DyadicDispatchCounters c;
    return c;
}

static void check_pairwise_no_overlap(
    const std::vector<std::pair<const char*, const torch::Tensor*>>& writables,
    const std::vector<std::pair<const char*, const torch::Tensor*>>& readables
) {
    for (size_t i = 0; i < writables.size(); ++i) {
        for (size_t j = i + 1; j < writables.size(); ++j) {
            TORCH_CHECK(
                !spans_overlap(*writables[i].second, *writables[j].second),
                "Writable tensors ", writables[i].first, " and ", writables[j].first, " overlap!"
            );
        }
        for (size_t j = 0; j < readables.size(); ++j) {
            TORCH_CHECK(
                !spans_overlap(*writables[i].second, *readables[j].second),
                "Writable tensor ", writables[i].first, " overlaps input tensor ", readables[j].first, "!"
            );
        }
    }
}

}  // namespace

py::dict v73d_get_dispatch_counts_binding() {
    auto& c = g_dyadic_dispatch();
    py::dict d;
    d["tree_leaf"] = c.tree_leaf.load(std::memory_order_relaxed);
    d["tree_merge"] = c.tree_merge.load(std::memory_order_relaxed);
    d["flash_fwd"] = c.flash_fwd.load(std::memory_order_relaxed);
    d["flash_bwd"] = c.flash_bwd.load(std::memory_order_relaxed);
    d["tree_bwd_merge"] = c.tree_bwd_merge.load(std::memory_order_relaxed);
    d["tree_bwd_leaf"] = c.tree_bwd_leaf.load(std::memory_order_relaxed);
    d["decode_step"] = c.decode_step.load(std::memory_order_relaxed);
    return d;
}

std::tuple<
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor
> v73d_dyadic_tree_build_binding(
    const torch::Tensor& K_in,
    const torch::Tensor& V_in,
    const torch::Tensor& seg_start,
    const torch::Tensor& seg_end,
    const c10::optional<torch::Tensor>& dir_bank_opt,
    int64_t S_64, int64_t W_64, int64_t P_64,
    int64_t K_out_64, int64_t K_dir_64, int64_t num_dir_inv_64, int64_t rot_dim_64,
    const std::vector<int64_t>& level_widths,
    const std::vector<int64_t>& level_caps,
    const std::vector<int64_t>& level_offs,
    int64_t total_slots_64
) {
    const auto dev = K_in.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(K_in, "K_in", dev);
    check_plain_cuda(V_in, "V_in", dev);
    check_plain_cuda(seg_start, "seg_start", dev);
    check_plain_cuda(seg_end, "seg_end", dev);

    TORCH_CHECK(K_in.dim() == 4 && V_in.dim() == 4, "K_in and V_in must be 4D [B, H, T, D]");
    TORCH_CHECK(K_in.scalar_type() == torch::kBFloat16 && V_in.scalar_type() == torch::kBFloat16,
                "K_in and V_in must be bfloat16 for fused BF16 TC path");
    const int B = check_i32_dim(K_in.size(0), "B", 0);
    const int H_k = check_i32_dim(K_in.size(1), "H_k", 1);
    const int T = check_i32_dim(K_in.size(2), "T", 0);
    const int D_k = check_i32_dim(K_in.size(3), "D_k", 1, chord_v73d_mk::kMaxD);
    const int H_v = check_i32_dim(V_in.size(1), "H_v", 1);
    const int D_v = check_i32_dim(V_in.size(3), "D_v", 1, chord_v73d_mk::kMaxD);
    TORCH_CHECK(V_in.size(0) == B && V_in.size(2) == T, "V_in shape mismatch");
    TORCH_CHECK(seg_start.scalar_type() == torch::kInt32 && seg_start.sizes() == torch::IntArrayRef({B, T}), "seg_start int32 [B, T]");
    TORCH_CHECK(seg_end.scalar_type() == torch::kInt32 && seg_end.sizes() == torch::IntArrayRef({B, T}), "seg_end int32 [B, T]");

    const int S = check_i32_dim(S_64, "S", 0);
    const int W = check_i32_dim(W_64, "W", 1);
    const int P = check_i32_dim(P_64, "P", 2, chord_v73d_mk::kMaxP);
    const int K_out = check_i32_dim(K_out_64, "K_out", 0, 1);
    const int K_dir = check_i32_dim(K_dir_64, "K_dir", 0, chord_v73d_mk::kMaxK);
    const int K_tot = check_i32_dim(checked_add_i64(K_out, K_dir, "K_tot"), "K_tot", 0, chord_v73d_mk::kMaxK);
    TORCH_CHECK(K_tot < P, "K_tot must be < P");
    const int num_dir_inv = check_i32_dim(num_dir_inv_64, "num_dir_inv", 0, K_dir);
    const int rot_dim_in = check_i32_dim(rot_dim_64, "rot_dim", 0);
    TORCH_CHECK(num_dir_inv == 0 || rot_dim_in < D_k, "num_dir_inv > 0 requires rot_dim (", rot_dim_in, ") < D_k (", D_k, ")");
    const int eff_rot_dim = (num_dir_inv > 0) ? rot_dim_in : 0;
    const int total_slots = check_i32_dim(total_slots_64, "total_slots", 0);
    const int H_eff = check_i32_dim(std::lcm(static_cast<int64_t>(H_k), static_cast<int64_t>(H_v)), "H_eff", 1);
    const int n_levels = check_i32_dim(static_cast<int64_t>(level_widths.size()), "n_levels", 0, chord_v73d_mk::kMaxLevels);
    const int exp_levels = expected_dyadic_levels(T, S, W, P);
    TORCH_CHECK(n_levels == exp_levels, "n_levels (", n_levels, ") != expected (", exp_levels, ")");
    TORCH_CHECK(static_cast<int>(level_caps.size()) == n_levels && static_cast<int>(level_offs.size()) == n_levels, "level metadata size mismatch");
    int64_t exp_off = 0;
    for (int l = 0; l < n_levels; ++l) {
        const int64_t w_exp = static_cast<int64_t>(P) << l;
        const int64_t c_exp = T / w_exp;
        TORCH_CHECK(level_widths[l] == w_exp, "level_widths[", l, "] mismatch");
        TORCH_CHECK(level_caps[l] == c_exp, "level_caps[", l, "] mismatch");
        TORCH_CHECK(level_offs[l] == exp_off, "level_offs[", l, "] mismatch");
        exp_off = checked_add_i64(exp_off, c_exp, "exp_off");
    }
    TORCH_CHECK(total_slots == exp_off, "total_slots (", total_slots, ") != required (", exp_off, ")");

    const double* db_ptr = nullptr;
    if (K_dir > 0) {
        TORCH_CHECK(dir_bank_opt.has_value(), "dir_bank required when K_dir > 0");
        check_plain_cuda(*dir_bank_opt, "dir_bank", dev);
        TORCH_CHECK(dir_bank_opt->scalar_type() == torch::kFloat64 &&
                    dir_bank_opt->sizes() == torch::IntArrayRef({H_k, K_dir, D_k}), "dir_bank float64 [H_k, K_dir, D_k]");
        db_ptr = dir_bank_opt->data_ptr<double>();
    }

    const auto opts_f32 = K_in.options().dtype(torch::kFloat32);
    const auto opts_f64 = K_in.options().dtype(torch::kFloat64);
    const auto opts_i32 = K_in.options().dtype(torch::kInt32);
    const auto opts_u8 = K_in.options().dtype(torch::kUInt8);

    const int g_node = K_tot + 1;
    auto node_k = torch::empty({B, H_k, total_slots, g_node, D_k}, opts_f32);
    auto node_v = torch::empty({B, H_eff, total_slots, g_node, D_v}, opts_f32);
    auto chosen_loc = torch::empty({B, H_k, total_slots, K_tot}, opts_i32);
    auto node_valid = torch::empty({B, total_slots}, opts_u8);
    auto node_start = torch::empty({B, total_slots}, opts_i32);
    auto left_child = torch::empty({B, total_slots}, opts_i32);
    auto right_child = torch::empty({B, total_slots}, opts_i32);
    auto node_kv_safe = torch::empty({B, H_eff, total_slots}, opts_u8);

    if (B > 0 && n_levels > 0 && total_slots > 0) {
        auto res_k_sum = torch::empty({B, H_k, total_slots, D_k}, opts_f32);
        auto res_v_sum = torch::empty({B, H_eff, total_slots, D_v}, opts_f32);
        auto node_prio = torch::empty({B, H_k, total_slots, K_tot, K_tot}, opts_f64);

        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        const int64_t bh_grid = checked_mul_i64(B, H_k, "grid0");
        TORCH_CHECK(bh_grid <= 65535, "B * H_k (", bh_grid, ") exceeds CUDA gridDim.y limit 65535");
        const int cap_0 = check_i32_dim(level_caps[0], "cap_0", 0);
        if (cap_0 > 0) {
            dim3 grid0(static_cast<unsigned int>(cap_0), static_cast<unsigned int>(bh_grid), 1u);
            chord_v73d_mk::chord_v73d_dyadic_tree_build_bf16<<<grid0, 128, 0, stream>>>(
                K_in.data_ptr(), V_in.data_ptr(),
                seg_start.data_ptr<int32_t>(), seg_end.data_ptr<int32_t>(), db_ptr,
                node_k.data_ptr<float>(), node_v.data_ptr<float>(),
                res_k_sum.data_ptr<float>(), res_v_sum.data_ptr<float>(),
                node_prio.data_ptr<double>(), chosen_loc.data_ptr<int32_t>(),
                node_valid.data_ptr<uint8_t>(), node_start.data_ptr<int32_t>(),
                left_child.data_ptr<int32_t>(), right_child.data_ptr<int32_t>(),
                node_kv_safe.data_ptr<uint8_t>(),
                B, H_k, H_v, H_eff, T, D_k, D_v,
                S, W, P, K_out, K_dir, num_dir_inv, eff_rot_dim,
                cap_0, total_slots
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            g_dyadic_dispatch().tree_leaf.fetch_add(1, std::memory_order_relaxed);
        }
        for (int l = 1; l < n_levels; ++l) {
            const int w_cur = check_i32_dim(level_widths[l], "w_cur", 2);
            const int cap_l = check_i32_dim(level_caps[l], "cap_l", 0);
            const int off_l = check_i32_dim(level_offs[l], "off_l", 0);
            const int cap_prev = check_i32_dim(level_caps[l - 1], "cap_prev", 1);
            const int off_prev = check_i32_dim(level_offs[l - 1], "off_prev", 0);
            if (cap_l <= 0) continue;
            dim3 gridl(static_cast<unsigned int>(cap_l), static_cast<unsigned int>(bh_grid), 1u);
            chord_v73d_mk::chord_v73d_dyadic_tree_merge_bf16<<<gridl, 128, 0, stream>>>(
                seg_start.data_ptr<int32_t>(), seg_end.data_ptr<int32_t>(),
                node_k.data_ptr<float>(), node_v.data_ptr<float>(),
                res_k_sum.data_ptr<float>(), res_v_sum.data_ptr<float>(),
                node_prio.data_ptr<double>(), chosen_loc.data_ptr<int32_t>(),
                node_valid.data_ptr<uint8_t>(), node_start.data_ptr<int32_t>(),
                left_child.data_ptr<int32_t>(), right_child.data_ptr<int32_t>(),
                node_kv_safe.data_ptr<uint8_t>(),
                B, H_k, H_eff, T, D_k, D_v,
                S, W, K_tot, w_cur, cap_l, off_l, cap_prev, off_prev, total_slots
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            g_dyadic_dispatch().tree_merge.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return std::make_tuple(node_k, node_v, chosen_loc, node_valid, node_start, left_child, right_child, node_kv_safe);
}

std::tuple<torch::Tensor, torch::Tensor> v73d_dyadic_flash_fwd_binding(
    const torch::Tensor& Q_in,
    const torch::Tensor& K_in,
    const torch::Tensor& V_in,
    const torch::Tensor& node_k,
    const torch::Tensor& node_v,
    const torch::Tensor& node_kv_safe,
    const torch::Tensor& dyadic_beta,
    const torch::Tensor& dyadic_bias,
    const torch::Tensor& seg_start,
    int64_t S_64, int64_t W_64, int64_t P_64, int64_t K_tot_64, int64_t n_levels_64
) {
    const auto dev = Q_in.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(Q_in, "Q_in", dev);
    check_plain_cuda(K_in, "K_in", dev);
    check_plain_cuda(V_in, "V_in", dev);
    check_plain_cuda(node_k, "node_k", dev);
    check_plain_cuda(node_v, "node_v", dev);
    check_plain_cuda(node_kv_safe, "node_kv_safe", dev);
    check_plain_cuda(dyadic_beta, "dyadic_beta", dev);
    check_plain_cuda(dyadic_bias, "dyadic_bias", dev);
    check_plain_cuda(seg_start, "seg_start", dev);

    TORCH_CHECK(Q_in.dim() == 4 && K_in.dim() == 4 && V_in.dim() == 4, "Q/K/V must be 4D [B, H, T, D]");
    TORCH_CHECK(node_k.dim() == 5 && node_v.dim() == 5 && node_kv_safe.dim() == 3, "node tensors rank mismatch");
    TORCH_CHECK(dyadic_beta.dim() == 2 && dyadic_bias.dim() == 2 && seg_start.dim() == 2, "calib/seg_start rank mismatch");
    TORCH_CHECK(Q_in.scalar_type() == torch::kBFloat16 && K_in.scalar_type() == torch::kBFloat16 && V_in.scalar_type() == torch::kBFloat16,
                "Q/K/V must be bfloat16 for fused BF16 TC path");
    TORCH_CHECK(node_k.scalar_type() == torch::kFloat32 && node_v.scalar_type() == torch::kFloat32, "node_k/node_v must be float32");
    TORCH_CHECK(node_kv_safe.scalar_type() == torch::kUInt8, "node_kv_safe must be uint8");

    const int B = check_i32_dim(Q_in.size(0), "B", 0);
    const int H_q = check_i32_dim(Q_in.size(1), "H_q", 1);
    const int T = check_i32_dim(Q_in.size(2), "T", 0);
    const int D_k = check_i32_dim(Q_in.size(3), "D_k", 1, chord_v73d_mk::kMaxD);
    const int H_k = check_i32_dim(K_in.size(1), "H_k", 1);
    const int H_v = check_i32_dim(V_in.size(1), "H_v", 1);
    const int D_v = check_i32_dim(V_in.size(3), "D_v", 1, chord_v73d_mk::kMaxD);
    TORCH_CHECK(K_in.sizes() == torch::IntArrayRef({B, H_k, T, D_k}), "K_in shape mismatch");
    TORCH_CHECK(V_in.sizes() == torch::IntArrayRef({B, H_v, T, D_v}), "V_in shape mismatch");
    TORCH_CHECK(seg_start.scalar_type() == torch::kInt32 && seg_start.sizes() == torch::IntArrayRef({B, T}), "seg_start int32 [B, T]");
    TORCH_CHECK((H_q % H_k) == 0 && (H_q % H_v) == 0, "H_q must be divisible by H_k and H_v");
    const int H_eff = check_i32_dim(std::lcm(static_cast<int64_t>(H_k), static_cast<int64_t>(H_v)), "H_eff", 1);
    TORCH_CHECK((H_q % H_eff) == 0, "H_q must be divisible by lcm(H_k, H_v)");
    const int S = check_i32_dim(S_64, "S", 0);
    const int W = check_i32_dim(W_64, "W", 1);
    const int P = check_i32_dim(P_64, "P", 2, chord_v73d_mk::kMaxP);
    const int K_tot = check_i32_dim(K_tot_64, "K_tot", 0, chord_v73d_mk::kMaxK);
    TORCH_CHECK(K_tot < P, "K_tot must be < P");
    const int n_levels = check_i32_dim(n_levels_64, "n_levels", 0, chord_v73d_mk::kMaxLevels);
    const int exp_levels = expected_dyadic_levels(T, S, W, P);
    TORCH_CHECK(n_levels == exp_levels, "flash_fwd n_levels (", n_levels, ") != expected (", exp_levels, ")");
    const int L_max = check_i32_dim(dyadic_beta.size(1), "L_max", std::max(1, n_levels));
    const int total_slots = check_i32_dim(node_k.size(2), "total_slots", 0);
    const int g_node = K_tot + 1;
    TORCH_CHECK(node_k.sizes() == torch::IntArrayRef({B, H_k, total_slots, g_node, D_k}), "node_k shape mismatch");
    TORCH_CHECK(node_v.sizes() == torch::IntArrayRef({B, H_eff, total_slots, g_node, D_v}), "node_v shape mismatch");
    TORCH_CHECK(node_kv_safe.sizes() == torch::IntArrayRef({B, H_eff, total_slots}), "node_kv_safe shape mismatch");
    TORCH_CHECK(dyadic_beta.scalar_type() == torch::kFloat32 && dyadic_beta.size(0) == H_q, "dyadic_beta float32 [H_q, L_max]");
    TORCH_CHECK(dyadic_bias.scalar_type() == torch::kFloat32 && dyadic_bias.sizes() == dyadic_beta.sizes(), "dyadic_bias mismatch");
    int64_t req_slots = 0;
    for (int l = 0; l < n_levels; ++l) {
        req_slots = checked_add_i64(req_slots, static_cast<int64_t>(T) / (static_cast<int64_t>(P) << l), "req_slots");
    }
    TORCH_CHECK(total_slots == req_slots, "total_slots (", total_slots, ") != required (", req_slots, ")");

    auto Y_out = torch::empty({B, H_q, T, D_v}, Q_in.options());
    auto shift_ok = torch::empty({B, H_q, T}, Q_in.options().dtype(torch::kUInt8));

    if (B > 0 && T > 0) {
        const int64_t q_tiles = checked_add_i64(T, 15, "q_tiles") / 16;
        TORCH_CHECK(q_tiles <= 2147483647LL, "flash_fwd gridDim.x (", q_tiles, ") exceeds CUDA limit");
        const int64_t rep_qeff = static_cast<int64_t>(H_q) / H_eff;
        const int64_t qg_per_he = checked_add_i64(rep_qeff, 3, "qg_per_he") / 4;
        const int64_t gy = checked_mul_i64(checked_mul_i64(B, H_eff, "gy0"), qg_per_he, "gy1");
        TORCH_CHECK(gy <= 65535, "flash_fwd gridDim.y (", gy, ") exceeds CUDA limit 65535");
        dim3 grid(static_cast<unsigned int>(q_tiles), static_cast<unsigned int>(gy), 1u);
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        chord_v73d_mk::chord_v73d_dyadic_flash_fwd_bf16<<<grid, 512, 0, stream>>>(
            Q_in.data_ptr(), K_in.data_ptr(), V_in.data_ptr(),
            node_k.data_ptr<float>(), node_v.data_ptr<float>(), node_kv_safe.data_ptr<uint8_t>(),
            dyadic_beta.data_ptr<float>(), dyadic_bias.data_ptr<float>(),
            seg_start.data_ptr<int32_t>(),
            Y_out.data_ptr(), shift_ok.data_ptr<uint8_t>(),
            B, H_q, H_k, H_v, H_eff, T, D_k, D_v,
            S, W, P, K_tot, n_levels, L_max, total_slots
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        g_dyadic_dispatch().flash_fwd.fetch_add(1, std::memory_order_relaxed);
    }
    return std::make_tuple(Y_out, shift_ok);
}

std::tuple<
    c10::optional<torch::Tensor>, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>,
    c10::optional<torch::Tensor>, c10::optional<torch::Tensor>
> v73d_dyadic_flash_bwd_binding(
    const torch::Tensor& dY_in,
    const torch::Tensor& Q_in,
    const torch::Tensor& K_in,
    const torch::Tensor& V_in,
    const torch::Tensor& node_k,
    const torch::Tensor& node_v,
    const torch::Tensor& node_valid,
    const torch::Tensor& node_start,
    const torch::Tensor& left_child,
    const torch::Tensor& right_child,
    const torch::Tensor& chosen_loc,
    const torch::Tensor& shift_ok,
    const torch::Tensor& dyadic_beta,
    const torch::Tensor& dyadic_bias,
    const torch::Tensor& seg_start,
    const std::vector<int64_t>& level_widths,
    const std::vector<int64_t>& level_caps,
    const std::vector<int64_t>& level_offs,
    int64_t S_64, int64_t W_64, int64_t P_64, int64_t K_tot_64,
    bool need_q, bool need_k, bool need_v, bool need_beta, bool need_bias
) {
    const auto dev = Q_in.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(dY_in, "dY_in", dev);
    check_plain_cuda(Q_in, "Q_in", dev);
    check_plain_cuda(K_in, "K_in", dev);
    check_plain_cuda(V_in, "V_in", dev);
    check_plain_cuda(node_k, "node_k", dev);
    check_plain_cuda(node_v, "node_v", dev);
    check_plain_cuda(node_valid, "node_valid", dev);
    check_plain_cuda(node_start, "node_start", dev);
    check_plain_cuda(left_child, "left_child", dev);
    check_plain_cuda(right_child, "right_child", dev);
    check_plain_cuda(chosen_loc, "chosen_loc", dev);
    check_plain_cuda(shift_ok, "shift_ok", dev);
    check_plain_cuda(dyadic_beta, "dyadic_beta", dev);
    check_plain_cuda(dyadic_bias, "dyadic_bias", dev);
    check_plain_cuda(seg_start, "seg_start", dev);

    TORCH_CHECK(dY_in.dim() == 4 && Q_in.dim() == 4 && K_in.dim() == 4 && V_in.dim() == 4, "bwd 4D rank mismatch");
    TORCH_CHECK(dY_in.scalar_type() == torch::kBFloat16 && Q_in.scalar_type() == torch::kBFloat16 &&
                K_in.scalar_type() == torch::kBFloat16 && V_in.scalar_type() == torch::kBFloat16,
                "bwd Q/K/V/dY must be bfloat16");
    TORCH_CHECK(node_k.scalar_type() == torch::kFloat32 && node_v.scalar_type() == torch::kFloat32, "bwd node_k/node_v must be float32");
    const int B = check_i32_dim(Q_in.size(0), "B", 0);
    const int H_q = check_i32_dim(Q_in.size(1), "H_q", 1);
    const int T = check_i32_dim(Q_in.size(2), "T", 0);
    const int D_k = check_i32_dim(Q_in.size(3), "D_k", 1, chord_v73d_mk::kMaxD);
    const int H_k = check_i32_dim(K_in.size(1), "H_k", 1);
    const int H_v = check_i32_dim(V_in.size(1), "H_v", 1);
    const int D_v = check_i32_dim(V_in.size(3), "D_v", 1, chord_v73d_mk::kMaxD);
    TORCH_CHECK((H_q % H_k) == 0 && (H_q % H_v) == 0, "H_q must be divisible by H_k and H_v");
    const int H_eff = check_i32_dim(std::lcm(static_cast<int64_t>(H_k), static_cast<int64_t>(H_v)), "H_eff", 1);
    TORCH_CHECK((H_q % H_eff) == 0, "H_q must be divisible by H_eff");
    const int S = check_i32_dim(S_64, "S", 0);
    const int W = check_i32_dim(W_64, "W", 1);
    const int P = check_i32_dim(P_64, "P", 2, chord_v73d_mk::kMaxP);
    const int K_tot = check_i32_dim(K_tot_64, "K_tot", 0, chord_v73d_mk::kMaxK);
    TORCH_CHECK(K_tot < P, "K_tot must be < P");
    const int n_levels = check_i32_dim(static_cast<int64_t>(level_widths.size()), "n_levels", 0, chord_v73d_mk::kMaxLevels);
    const int exp_levels = expected_dyadic_levels(T, S, W, P);
    TORCH_CHECK(n_levels == exp_levels, "bwd n_levels (", n_levels, ") != expected (", exp_levels, ")");
    TORCH_CHECK(static_cast<int>(level_caps.size()) == n_levels && static_cast<int>(level_offs.size()) == n_levels, "bwd level metadata mismatch");
    const int L_max = check_i32_dim(dyadic_beta.size(1), "L_max", std::max(1, n_levels));
    const int total_slots = check_i32_dim(node_k.size(2), "total_slots", 0);
    const int g_node = K_tot + 1;
    TORCH_CHECK(dY_in.sizes() == torch::IntArrayRef({B, H_q, T, D_v}), "dY_in shape mismatch");
    TORCH_CHECK(K_in.sizes() == torch::IntArrayRef({B, H_k, T, D_k}) && V_in.sizes() == torch::IntArrayRef({B, H_v, T, D_v}), "K/V shape mismatch");
    TORCH_CHECK(node_k.sizes() == torch::IntArrayRef({B, H_k, total_slots, g_node, D_k}), "node_k shape mismatch");
    TORCH_CHECK(node_v.sizes() == torch::IntArrayRef({B, H_eff, total_slots, g_node, D_v}), "node_v shape mismatch");
    TORCH_CHECK(node_valid.scalar_type() == torch::kUInt8 && node_valid.sizes() == torch::IntArrayRef({B, total_slots}), "node_valid mismatch");
    TORCH_CHECK(node_start.scalar_type() == torch::kInt32 && node_start.sizes() == torch::IntArrayRef({B, total_slots}), "node_start mismatch");
    TORCH_CHECK(left_child.scalar_type() == torch::kInt32 && left_child.sizes() == torch::IntArrayRef({B, total_slots}), "left_child mismatch");
    TORCH_CHECK(right_child.scalar_type() == torch::kInt32 && right_child.sizes() == torch::IntArrayRef({B, total_slots}), "right_child mismatch");
    TORCH_CHECK(chosen_loc.scalar_type() == torch::kInt32 && chosen_loc.sizes() == torch::IntArrayRef({B, H_k, total_slots, K_tot}), "chosen_loc mismatch");
    TORCH_CHECK(shift_ok.scalar_type() == torch::kUInt8 && shift_ok.sizes() == torch::IntArrayRef({B, H_q, T}), "shift_ok mismatch");
    TORCH_CHECK(dyadic_beta.scalar_type() == torch::kFloat32 && dyadic_beta.sizes() == torch::IntArrayRef({H_q, L_max}), "dyadic_beta mismatch");
    TORCH_CHECK(dyadic_bias.scalar_type() == torch::kFloat32 && dyadic_bias.sizes() == torch::IntArrayRef({H_q, L_max}), "dyadic_bias mismatch");
    TORCH_CHECK(seg_start.scalar_type() == torch::kInt32 && seg_start.sizes() == torch::IntArrayRef({B, T}), "seg_start mismatch");
    int64_t exp_off_b = 0;
    for (int l = 0; l < n_levels; ++l) {
        const int64_t w_exp = static_cast<int64_t>(P) << l;
        const int64_t c_exp = T / w_exp;
        TORCH_CHECK(level_widths[l] == w_exp && level_caps[l] == c_exp && level_offs[l] == exp_off_b, "bwd level metadata mismatch at l=", l);
        exp_off_b = checked_add_i64(exp_off_b, c_exp, "exp_off_b");
    }
    TORCH_CHECK(total_slots == exp_off_b, "bwd total_slots (", total_slots, ") != required (", exp_off_b, ")");

    const auto opts_f32 = Q_in.options().dtype(torch::kFloat32);
    c10::optional<torch::Tensor> dq_opt, dk_opt, dv_opt, db_opt, do_opt;
    if (need_q) dq_opt = torch::zeros({B, H_q, T, D_k}, opts_f32);
    if (need_k) dk_opt = torch::zeros({B, H_k, T, D_k}, opts_f32);
    if (need_v) dv_opt = torch::zeros({B, H_v, T, D_v}, opts_f32);
    if (need_beta) db_opt = torch::zeros({H_q, L_max}, opts_f32);
    if (need_bias) do_opt = torch::zeros({H_q, L_max}, opts_f32);

    if (B > 0 && T > 0) {
        c10::optional<torch::Tensor> d_node_k, d_node_v;
        if (need_k && n_levels > 0 && total_slots > 0) d_node_k = torch::zeros({B, H_k, total_slots, g_node, D_k}, opts_f32);
        if (need_v && n_levels > 0 && total_slots > 0) d_node_v = torch::zeros({B, H_eff, total_slots, g_node, D_v}, opts_f32);

        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        const int64_t q_tiles = checked_add_i64(T, 15, "q_tiles_bwd") / 16;
        TORCH_CHECK(q_tiles <= 2147483647LL, "flash_bwd gridDim.x exceeds CUDA limit");
        const int64_t bhq_grid = checked_mul_i64(B, H_q, "grid_bwd");
        TORCH_CHECK(bhq_grid <= 65535, "flash_bwd gridDim.y (", bhq_grid, ") exceeds CUDA limit 65535");
        dim3 grid_bwd(static_cast<unsigned int>(q_tiles), static_cast<unsigned int>(bhq_grid), 1u);
        chord_v73d_mk::chord_v73d_dyadic_flash_bwd_bf16<<<grid_bwd, 128, 0, stream>>>(
            dY_in.data_ptr(), Q_in.data_ptr(), K_in.data_ptr(), V_in.data_ptr(),
            node_k.data_ptr<float>(), node_v.data_ptr<float>(),
            shift_ok.data_ptr<uint8_t>(),
            dyadic_beta.data_ptr<float>(), dyadic_bias.data_ptr<float>(),
            seg_start.data_ptr<int32_t>(),
            dq_opt.has_value() ? dq_opt->data_ptr<float>() : nullptr,
            dk_opt.has_value() ? dk_opt->data_ptr<float>() : nullptr,
            dv_opt.has_value() ? dv_opt->data_ptr<float>() : nullptr,
            d_node_k.has_value() ? d_node_k->data_ptr<float>() : nullptr,
            d_node_v.has_value() ? d_node_v->data_ptr<float>() : nullptr,
            db_opt.has_value() ? db_opt->data_ptr<float>() : nullptr,
            do_opt.has_value() ? do_opt->data_ptr<float>() : nullptr,
            B, H_q, H_k, H_v, H_eff, T, D_k, D_v,
            S, W, P, K_tot, n_levels, L_max, total_slots
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        g_dyadic_dispatch().flash_bwd.fetch_add(1, std::memory_order_relaxed);

        // Single O(T) top-down tree adjoint pass
        if (n_levels > 0 && total_slots > 0 && (d_node_k.has_value() || d_node_v.has_value())) {
            const int64_t bhk_grid = checked_mul_i64(B, H_k, "grid_bwd_k");
            TORCH_CHECK(bhk_grid <= 65535, "tree_bwd gridDim.y (", bhk_grid, ") exceeds CUDA limit 65535");
            c10::optional<torch::Tensor> cpk, crk, cpv, crv;
            if (d_node_k.has_value()) {
                if (K_tot > 0) cpk = torch::zeros({B, H_k, total_slots, K_tot, D_k}, opts_f32);
                crk = torch::zeros({B, H_k, total_slots, D_k}, opts_f32);
            }
            if (d_node_v.has_value()) {
                if (K_tot > 0) cpv = torch::zeros({B, H_eff, total_slots, K_tot, D_v}, opts_f32);
                crv = torch::zeros({B, H_eff, total_slots, D_v}, opts_f32);
            }
            for (int l = n_levels - 1; l >= 1; --l) {
                const int w_cur = check_i32_dim(level_widths[l], "w_cur", 2);
                const int cap_l = check_i32_dim(level_caps[l], "cap_l", 0);
                const int off_l = check_i32_dim(level_offs[l], "off_l", 0);
                if (cap_l <= 0) continue;
                dim3 gridm(static_cast<unsigned int>(cap_l), static_cast<unsigned int>(bhk_grid), 1u);
                chord_v73d_mk::chord_v73d_dyadic_tree_bwd_merge_f32<<<gridm, 128, 0, stream>>>(
                    node_valid.data_ptr<uint8_t>(), left_child.data_ptr<int32_t>(), right_child.data_ptr<int32_t>(),
                    chosen_loc.data_ptr<int32_t>(),
                    d_node_k.has_value() ? d_node_k->data_ptr<float>() : nullptr,
                    d_node_v.has_value() ? d_node_v->data_ptr<float>() : nullptr,
                    cpk.has_value() ? cpk->data_ptr<float>() : nullptr,
                    crk.has_value() ? crk->data_ptr<float>() : nullptr,
                    cpv.has_value() ? cpv->data_ptr<float>() : nullptr,
                    crv.has_value() ? crv->data_ptr<float>() : nullptr,
                    B, H_k, H_eff, D_k, D_v, K_tot, w_cur, cap_l, off_l, total_slots
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                g_dyadic_dispatch().tree_bwd_merge.fetch_add(1, std::memory_order_relaxed);
            }
            const int cap_0 = check_i32_dim(level_caps[0], "cap_0", 0);
            if (cap_0 > 0) {
                dim3 grid0(static_cast<unsigned int>(cap_0), static_cast<unsigned int>(bhk_grid), 1u);
                chord_v73d_mk::chord_v73d_dyadic_tree_bwd_leaf_f32<<<grid0, 128, 0, stream>>>(
                    node_valid.data_ptr<uint8_t>(), node_start.data_ptr<int32_t>(), chosen_loc.data_ptr<int32_t>(),
                    d_node_k.has_value() ? d_node_k->data_ptr<float>() : nullptr,
                    d_node_v.has_value() ? d_node_v->data_ptr<float>() : nullptr,
                    cpk.has_value() ? cpk->data_ptr<float>() : nullptr,
                    crk.has_value() ? crk->data_ptr<float>() : nullptr,
                    cpv.has_value() ? cpv->data_ptr<float>() : nullptr,
                    crv.has_value() ? crv->data_ptr<float>() : nullptr,
                    dk_opt.has_value() ? dk_opt->data_ptr<float>() : nullptr,
                    dv_opt.has_value() ? dv_opt->data_ptr<float>() : nullptr,
                    B, H_k, H_v, H_eff, T, D_k, D_v, P, K_tot, cap_0, total_slots
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                g_dyadic_dispatch().tree_bwd_leaf.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    return std::make_tuple(dq_opt, dk_opt, dv_opt, db_opt, do_opt);
}

void v73d_dyadic_decode_step_binding(
    const torch::Tensor& q_t,
    const torch::Tensor& k_t,
    const torch::Tensor& v_t,
    const torch::Tensor& step_pos,
    const c10::optional<torch::Tensor>& dir_bank_opt,
    const torch::Tensor& dyadic_beta,
    const torch::Tensor& dyadic_bias,
    const c10::optional<torch::Tensor>& sink_k_opt,
    const c10::optional<torch::Tensor>& sink_v_opt,
    const c10::optional<torch::Tensor>& sink_kv_safe_opt,
    torch::Tensor ring_k,
    torch::Tensor ring_v,
    torch::Tensor ring_kv_safe,
    torch::Tensor tree_k,
    torch::Tensor tree_v,
    torch::Tensor tree_res_k_sum,
    torch::Tensor tree_res_v_sum,
    torch::Tensor tree_prio,
    torch::Tensor tree_kv_safe,
    torch::Tensor y_out,
    int64_t S_64, int64_t W_64, int64_t P_64,
    int64_t K_out_64, int64_t K_dir_64, int64_t num_dir_inv_64, int64_t rot_dim_64,
    int64_t max_seq_64, int64_t max_levels_64
) {
    const auto dev = q_t.device();
    c10::cuda::CUDAGuard guard(dev);
    check_plain_cuda(q_t, "q_t", dev);
    check_plain_cuda(k_t, "k_t", dev);
    check_plain_cuda(v_t, "v_t", dev);
    check_plain_cuda(step_pos, "step_pos", dev);
    check_plain_cuda(dyadic_beta, "dyadic_beta", dev);
    check_plain_cuda(dyadic_bias, "dyadic_bias", dev);
    check_writable_cuda(ring_k, "ring_k", dev);
    check_writable_cuda(ring_v, "ring_v", dev);
    check_writable_cuda(ring_kv_safe, "ring_kv_safe", dev);
    check_writable_cuda(tree_k, "tree_k", dev);
    check_writable_cuda(tree_v, "tree_v", dev);
    check_writable_cuda(tree_res_k_sum, "tree_res_k_sum", dev);
    check_writable_cuda(tree_res_v_sum, "tree_res_v_sum", dev);
    check_writable_cuda(tree_prio, "tree_prio", dev);
    check_writable_cuda(tree_kv_safe, "tree_kv_safe", dev);
    check_writable_cuda(y_out, "y_out", dev);

    TORCH_CHECK(q_t.dim() == 3 && k_t.dim() == 3 && v_t.dim() == 3 && y_out.dim() == 3, "q/k/v/y_out must be 3D [B, H, D]");
    const int dc = dtype_to_code(q_t, "q_t");
    TORCH_CHECK(dtype_to_code(k_t, "k_t") == dc && dtype_to_code(v_t, "v_t") == dc && dtype_to_code(y_out, "y_out") == dc, "decode dtype mismatch");
    TORCH_CHECK(dtype_to_code(ring_k, "ring_k") == dc && dtype_to_code(ring_v, "ring_v") == dc, "ring dtype mismatch");
    TORCH_CHECK(tree_k.scalar_type() == torch::kFloat32 && tree_v.scalar_type() == torch::kFloat32, "tree_k/tree_v must be float32");

    const int B = check_i32_dim(q_t.size(0), "B", 1);
    const int H_q = check_i32_dim(q_t.size(1), "H_q", 1);
    const int D_k = check_i32_dim(q_t.size(2), "D_k", 1, chord_v73d_mk::kMaxD);
    const int H_k = check_i32_dim(k_t.size(1), "H_k", 1);
    const int H_v = check_i32_dim(v_t.size(1), "H_v", 1);
    const int D_v = check_i32_dim(v_t.size(2), "D_v", 1, chord_v73d_mk::kMaxD);
    TORCH_CHECK(k_t.sizes() == torch::IntArrayRef({B, H_k, D_k}) && v_t.sizes() == torch::IntArrayRef({B, H_v, D_v}), "k_t/v_t shape mismatch");
    TORCH_CHECK(y_out.sizes() == torch::IntArrayRef({B, H_q, D_v}), "y_out shape mismatch");
    TORCH_CHECK((H_q % H_k) == 0 && (H_q % H_v) == 0, "H_q divisibility");
    const int H_eff = check_i32_dim(std::lcm(static_cast<int64_t>(H_k), static_cast<int64_t>(H_v)), "H_eff", 1);
    TORCH_CHECK((H_q % H_eff) == 0, "H_q % lcm(H_k, H_v) == 0 required");
    const int S = check_i32_dim(S_64, "S", 0);
    const int W = check_i32_dim(W_64, "W", 1);
    const int P = check_i32_dim(P_64, "P", 2, chord_v73d_mk::kMaxP);
    const int K_out = check_i32_dim(K_out_64, "K_out", 0, 1);
    const int K_dir = check_i32_dim(K_dir_64, "K_dir", 0, chord_v73d_mk::kMaxK);
    const int K_tot = check_i32_dim(checked_add_i64(K_out, K_dir, "K_tot"), "K_tot", 0, chord_v73d_mk::kMaxK);
    TORCH_CHECK(K_tot < P, "K_tot < P");
    const int num_dir_inv = check_i32_dim(num_dir_inv_64, "num_dir_inv", 0, K_dir);
    const int rot_dim_in = check_i32_dim(rot_dim_64, "rot_dim", 0);
    TORCH_CHECK(num_dir_inv == 0 || rot_dim_in < D_k, "num_dir_inv > 0 requires rot_dim (", rot_dim_in, ") < D_k (", D_k, ")");
    const int eff_rot_dim = (num_dir_inv > 0) ? rot_dim_in : 0;
    const int64_t wp_min = checked_add_i64(W, P, "W+P");
    const int ring_cap = check_i32_dim(ring_k.size(2), "ring_cap", wp_min);
    const int max_seq = check_i32_dim(max_seq_64, "max_seq", 1);
    const int max_levels = check_i32_dim(max_levels_64, "max_levels", 0, chord_v73d_mk::kMaxLevels);
    const int exp_dec_levels = expected_dyadic_levels(max_seq, S, W, P);
    TORCH_CHECK(max_levels == exp_dec_levels, "decode max_levels (", max_levels, ") != required (", exp_dec_levels, ")");
    const int L_max = check_i32_dim(dyadic_beta.size(1), "L_max", std::max(1, max_levels));
    const int max_slots = check_i32_dim(tree_k.size(2), "max_slots", 0);
    const int g_node = K_tot + 1;
    TORCH_CHECK(step_pos.scalar_type() == torch::kInt32 && step_pos.numel() >= 1, "step_pos int32 [1]");
    TORCH_CHECK(dyadic_beta.scalar_type() == torch::kFloat32 && dyadic_beta.sizes() == torch::IntArrayRef({H_q, L_max}), "dyadic_beta mismatch");
    TORCH_CHECK(dyadic_bias.scalar_type() == torch::kFloat32 && dyadic_bias.sizes() == torch::IntArrayRef({H_q, L_max}), "dyadic_bias mismatch");
    TORCH_CHECK(ring_k.sizes() == torch::IntArrayRef({B, H_k, ring_cap, D_k}), "ring_k shape mismatch");
    TORCH_CHECK(ring_v.sizes() == torch::IntArrayRef({B, H_eff, ring_cap, D_v}), "ring_v shape mismatch");
    TORCH_CHECK(ring_kv_safe.scalar_type() == torch::kUInt8 && ring_kv_safe.sizes() == torch::IntArrayRef({B, H_eff, ring_cap}), "ring_kv_safe mismatch");
    TORCH_CHECK(tree_k.sizes() == torch::IntArrayRef({B, H_k, max_slots, g_node, D_k}), "tree_k shape mismatch");
    TORCH_CHECK(tree_v.sizes() == torch::IntArrayRef({B, H_eff, max_slots, g_node, D_v}), "tree_v shape mismatch");
    TORCH_CHECK(tree_res_k_sum.scalar_type() == torch::kFloat32 && tree_res_k_sum.sizes() == torch::IntArrayRef({B, H_k, max_slots, D_k}), "tree_res_k_sum mismatch");
    TORCH_CHECK(tree_res_v_sum.scalar_type() == torch::kFloat32 && tree_res_v_sum.sizes() == torch::IntArrayRef({B, H_eff, max_slots, D_v}), "tree_res_v_sum mismatch");
    TORCH_CHECK(tree_prio.scalar_type() == torch::kFloat64 && tree_prio.sizes() == torch::IntArrayRef({B, H_k, max_slots, K_tot, K_tot}), "tree_prio mismatch");
    TORCH_CHECK(tree_kv_safe.scalar_type() == torch::kUInt8 && tree_kv_safe.sizes() == torch::IntArrayRef({B, H_eff, max_slots}), "tree_kv_safe mismatch");
    const int64_t ws_d = checked_add_i64(W, S, "W+S");
    const int64_t max_pages_d = (static_cast<int64_t>(max_seq) > ws_d) ? ((static_cast<int64_t>(max_seq) - ws_d) / P) : 0;
    int64_t req_dec_slots = 0;
    for (int l = 0; l < max_levels; ++l) {
        req_dec_slots = checked_add_i64(req_dec_slots, max_pages_d >> l, "req_dec_slots");
    }
    TORCH_CHECK(max_slots == req_dec_slots, "decode max_slots (", max_slots, ") != required (", req_dec_slots, ")");

    std::vector<std::pair<const char*, const torch::Tensor*>> writables = {
        {"ring_k", &ring_k}, {"ring_v", &ring_v}, {"ring_kv_safe", &ring_kv_safe},
        {"tree_k", &tree_k}, {"tree_v", &tree_v},
        {"tree_res_k_sum", &tree_res_k_sum}, {"tree_res_v_sum", &tree_res_v_sum},
        {"tree_prio", &tree_prio}, {"tree_kv_safe", &tree_kv_safe}, {"y_out", &y_out},
    };
    std::vector<std::pair<const char*, const torch::Tensor*>> readables = {
        {"q_t", &q_t}, {"k_t", &k_t}, {"v_t", &v_t},
        {"step_pos", &step_pos}, {"dyadic_beta", &dyadic_beta}, {"dyadic_bias", &dyadic_bias},
    };

    const double* db_ptr = nullptr;
    if (K_dir > 0) {
        TORCH_CHECK(dir_bank_opt.has_value(), "dir_bank required when K_dir > 0");
        check_plain_cuda(*dir_bank_opt, "dir_bank", dev);
        TORCH_CHECK(dir_bank_opt->scalar_type() == torch::kFloat64 &&
                    dir_bank_opt->sizes() == torch::IntArrayRef({H_k, K_dir, D_k}), "dir_bank float64 [H_k, K_dir, D_k]");
        db_ptr = dir_bank_opt->data_ptr<double>();
        readables.push_back({"dir_bank", &(*dir_bank_opt)});
    }
    void* sk_ptr = nullptr;
    void* sv_ptr = nullptr;
    uint8_t* ss_ptr = nullptr;
    if (S > 0) {
        TORCH_CHECK(sink_k_opt.has_value() && sink_v_opt.has_value() && sink_kv_safe_opt.has_value(), "sink buffers required when S > 0");
        check_writable_cuda(*sink_k_opt, "sink_k", dev);
        check_writable_cuda(*sink_v_opt, "sink_v", dev);
        check_writable_cuda(*sink_kv_safe_opt, "sink_kv_safe", dev);
        TORCH_CHECK(dtype_to_code(*sink_k_opt, "sink_k") == dc && dtype_to_code(*sink_v_opt, "sink_v") == dc, "sink dtype mismatch");
        TORCH_CHECK(sink_k_opt->sizes() == torch::IntArrayRef({B, H_k, S, D_k}), "sink_k shape mismatch");
        TORCH_CHECK(sink_v_opt->sizes() == torch::IntArrayRef({B, H_eff, S, D_v}), "sink_v shape mismatch");
        TORCH_CHECK(sink_kv_safe_opt->scalar_type() == torch::kUInt8 && sink_kv_safe_opt->sizes() == torch::IntArrayRef({B, H_eff, S}), "sink_kv_safe mismatch");
        sk_ptr = sink_k_opt->data_ptr();
        sv_ptr = sink_v_opt->data_ptr();
        ss_ptr = sink_kv_safe_opt->data_ptr<uint8_t>();
        writables.push_back({"sink_k", &(*sink_k_opt)});
        writables.push_back({"sink_v", &(*sink_v_opt)});
        writables.push_back({"sink_kv_safe", &(*sink_kv_safe_opt)});
    }
    check_pairwise_no_overlap(writables, readables);

    const int64_t dec_grid = checked_mul_i64(B, H_k, "dec_grid");
    TORCH_CHECK(dec_grid <= 2147483647LL, "decode gridDim.x (", dec_grid, ") exceeds CUDA limit");
    dim3 grid(static_cast<unsigned int>(dec_grid), 1u, 1u);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    chord_v73d_mk::chord_v73d_dyadic_decode_step_bf16<<<grid, 128, 0, stream>>>(
        q_t.data_ptr(), k_t.data_ptr(), v_t.data_ptr(),
        step_pos.data_ptr<int32_t>(), db_ptr,
        dyadic_beta.data_ptr<float>(), dyadic_bias.data_ptr<float>(),
        sk_ptr, sv_ptr, ss_ptr,
        ring_k.data_ptr(), ring_v.data_ptr(), ring_kv_safe.data_ptr<uint8_t>(),
        tree_k.data_ptr<float>(), tree_v.data_ptr<float>(),
        tree_res_k_sum.data_ptr<float>(), tree_res_v_sum.data_ptr<float>(),
        (K_tot > 0 && max_slots > 0) ? tree_prio.data_ptr<double>() : nullptr,
        tree_kv_safe.data_ptr<uint8_t>(),
        y_out.data_ptr(),
        B, H_q, H_k, H_v, H_eff, D_k, D_v,
        S, W, P, K_out, K_dir, num_dir_inv, eff_rot_dim,
        ring_cap, max_seq, max_levels, L_max, max_slots, dc
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    g_dyadic_dispatch().decode_step.fetch_add(1, std::memory_order_relaxed);
    ring_k.unsafeGetTensorImpl()->bump_version();
    ring_v.unsafeGetTensorImpl()->bump_version();
    ring_kv_safe.unsafeGetTensorImpl()->bump_version();
    tree_k.unsafeGetTensorImpl()->bump_version();
    tree_v.unsafeGetTensorImpl()->bump_version();
    tree_res_k_sum.unsafeGetTensorImpl()->bump_version();
    tree_res_v_sum.unsafeGetTensorImpl()->bump_version();
    tree_prio.unsafeGetTensorImpl()->bump_version();
    tree_kv_safe.unsafeGetTensorImpl()->bump_version();
    if (S > 0) {
        sink_k_opt->unsafeGetTensorImpl()->bump_version();
        sink_v_opt->unsafeGetTensorImpl()->bump_version();
        sink_kv_safe_opt->unsafeGetTensorImpl()->bump_version();
    }
    y_out.unsafeGetTensorImpl()->bump_version();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("v73d_get_dispatch_counts", &v73d_get_dispatch_counts_binding, "Read fused dyadic flash CUDA dispatch counts");
    m.def("v73d_dyadic_tree_build", &v73d_dyadic_tree_build_binding, "Zero-prefix-sum O(T) dyadic tree builder");
    m.def("v73d_dyadic_flash_fwd", &v73d_dyadic_flash_fwd_binding, "Fused O(T log T) BF16 mma.sync dyadic flash forward");
    m.def("v73d_dyadic_flash_bwd", &v73d_dyadic_flash_bwd_binding, "Fused O(T)-mem O(T log T) dyadic flash backward");
    m.def("v73d_dyadic_decode_step", &v73d_dyadic_decode_step_binding, "O(log T) carry-chain persistent dyadic decode step");
}
"""


# ============================================================================
# SECTION 3: Offline Dual-Arch (sm_89 + sm_75) SASS Verifier & Extension Builder
# ============================================================================

EXPECTED_V73D_KERNEL_NAMES: tuple[str, ...] = (
    "chord_v73d_dyadic_tree_build_bf16",
    "chord_v73d_dyadic_tree_merge_bf16",
    "chord_v73d_dyadic_flash_fwd_bf16",
    "chord_v73d_dyadic_flash_bwd_bf16",
    "chord_v73d_dyadic_tree_bwd_merge_f32",
    "chord_v73d_dyadic_tree_bwd_leaf_f32",
    "chord_v73d_dyadic_decode_step_bf16",
)

V73D_KERNEL_SM89_REG_CAPS: dict[str, int] = {
    "chord_v73d_dyadic_tree_build_bf16": 128,
    "chord_v73d_dyadic_tree_merge_bf16": 128,
    "chord_v73d_dyadic_flash_fwd_bf16": 128,
    "chord_v73d_dyadic_flash_bwd_bf16": 168,
    "chord_v73d_dyadic_tree_bwd_merge_f32": 128,
    "chord_v73d_dyadic_tree_bwd_leaf_f32": 128,
    "chord_v73d_dyadic_decode_step_bf16": 168,
}

_V73D_EXT: Any = None
_V73D_EXT_TRIED: bool = False
_V73D_EXT_ERROR: str | None = None
_V73D_EXT_LOCK = threading.Lock()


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
    """Disassemble linked CUBIN via `nvdisasm` (in-memory `memfd_create`) and verify 0 LDL/STL + exact HMMA count."""
    nvdisasm_bin = _find_nvdisasm()
    if nvdisasm_bin is None:
        return {"nvdisasm_checked": False, "sass_ldl_stl": -1, "sass_hmma_bf16": -1, "cubin_bytes": len(cubin_bytes)}

    sass_txt = ""
    used_memfd = False
    if hasattr(os, "memfd_create"):
        fd = -1
        try:
            fd = os.memfd_create("v73d_cubin", 0)
            os.write(fd, cubin_bytes)
            os.lseek(fd, 0, os.SEEK_SET)
            proc = subprocess.run(
                [nvdisasm_bin, f"/proc/self/fd/{fd}"],
                pass_fds=(fd,),
                capture_output=True,
                text=True,
                check=False,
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
    if ldl_stl_hits:
        raise RuntimeError(f"SASS sm_{arch} contains {len(ldl_stl_hits)} LDL/STL local-memory spills: {ldl_stl_hits[:8]}")
    if arch == "89" and len(hmma_hits) < 15:
        raise RuntimeError(f"Expected >= 15 SASS HMMA.16816.F32.BF16 instructions on sm_89, found {len(hmma_hits)}")
    if arch == "75" and len(hmma_hits) != 0:
        raise RuntimeError(f"Unexpected BF16 HMMA instructions on sm_75: {len(hmma_hits)}")
    return {
        "nvdisasm_checked": True,
        "sass_ldl_stl": len(ldl_stl_hits),
        "sass_hmma_bf16": len(hmma_hits),
        "cubin_bytes": len(cubin_bytes),
    }


def _parse_and_validate_ptxas_info_v73d(info: str, err_log: str, *, arch: str) -> dict[str, dict[str, int]]:
    """Strictly parse ptxas/nvJitLink diagnostics (CUDA 12.x & 13.x): 0 warnings, 0/0/0 spills, <= 48 KiB SMEM."""
    combined = err_log + "\n" + info
    diag_hits = [
        ln.strip()
        for ln in combined.splitlines()
        if re.search(r"\b(warning|error)\b", ln, flags=re.IGNORECASE)
    ]
    if diag_hits:
        raise RuntimeError(f"nvJitLink/ptxas sm_{arch} emitted warnings/errors:\n" + "\n".join(diag_hits))

    stats: dict[str, dict[str, int]] = {}
    cur: str | None = None
    for line in combined.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line) or re.search(
            r"Function properties for\s+([^\s:]+)", line
        )
        if m_fn:
            cur = m_fn.group(1)
            stats.setdefault(
                cur, {"regs": -1, "smem_bytes": -1, "stack_bytes": -1, "spill_stores": -1, "spill_loads": -1}
            )
            continue
        if cur is None:
            continue
        m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m_sp:
            stats[cur]["stack_bytes"] = int(m_sp.group(1))
            stats[cur]["spill_stores"] = int(m_sp.group(2))
            stats[cur]["spill_loads"] = int(m_sp.group(3))
        m_reg = re.search(r"Used (\d+) registers", line)
        if m_reg:
            stats[cur]["regs"] = int(m_reg.group(1))
            if stats[cur]["smem_bytes"] < 0 and "bytes smem" not in line:
                stats[cur]["smem_bytes"] = 0
        m_sm = re.search(r"(\d+) bytes smem", line)
        if m_sm:
            stats[cur]["smem_bytes"] = int(m_sm.group(1))

    missing = [k for k in EXPECTED_V73D_KERNEL_NAMES if k not in stats]
    if missing:
        raise RuntimeError(f"Missing compiled kernels on sm_{arch}: {missing}")
    for k in EXPECTED_V73D_KERNEL_NAMES:
        st = stats[k]
        if st["regs"] <= 0 or st["stack_bytes"] < 0 or st["spill_stores"] < 0 or st["spill_loads"] < 0:
            raise RuntimeError(f"Incomplete ptxas diagnostics for {k} on sm_{arch}: {st}")
        if st["smem_bytes"] < 0:
            raise RuntimeError(f"Missing static SMEM diagnostic for {k} on sm_{arch}: {st}")
        if st["stack_bytes"] != 0 or st["spill_stores"] != 0 or st["spill_loads"] != 0:
            raise RuntimeError(f"Kernel {k} spilled on sm_{arch}: {st}")
        smem_limit = 48128 if arch == "89" else 49152
        if st["smem_bytes"] > smem_limit:
            raise RuntimeError(
                f"Kernel {k} exceeded static SMEM ceiling on sm_{arch} (limit {smem_limit} B incl. Ada 1 KiB reserved): {st['smem_bytes']} B"
            )
        if arch == "89":
            cap = V73D_KERNEL_SM89_REG_CAPS[k]
            if st["regs"] > cap:
                raise RuntimeError(f"Kernel {k} exceeded sm_89 register cap {cap}: used {st['regs']}")
    return stats


def _compile_and_verify_v73d_arch_offline(arch: str) -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    """Compile all 7 Dyadic Flash kernels via NVRTC + nvJitLink + nvdisasm for `sm_{arch}` (0 warnings, 0 .local, 0 spills)."""
    nvrtc = ctypes.CDLL(_find_nvidia_shared_lib("nvrtc"))
    jitlink = ctypes.CDLL(_find_nvidia_shared_lib("nvJitLink"))

    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(
        ctypes.byref(prog), _V73D_CUDA_KERNELS_SRC.encode("utf-8"), b"v73d.cu", 0, None, None
    )
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed with rc={rc}")
    try:
        opts = [
            f"--gpu-architecture=compute_{arch}".encode("utf-8"),
            b"--std=c++20",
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
    if arch == "89":
        mma_hits = re.findall(r"mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.bf16\.bf16\.f32", ptx_str)
        if len(mma_hits) < 2:
            raise RuntimeError(f"Expected >= 2 sm_89 BF16 mma.sync instructions in PTX, found {len(mma_hits)}")

    handle = ctypes.c_void_p()
    lopts = [f"-arch=sm_{arch}".encode("utf-8"), b"-Xptxas=-v"]
    c_lopts = (ctypes.c_char_p * len(lopts))(*lopts)
    rc = jitlink.nvJitLinkCreate(ctypes.byref(handle), len(lopts), c_lopts)
    if rc != 0:
        raise RuntimeError(f"nvJitLinkCreate sm_{arch} failed rc={rc}")
    cubin_bytes = b""
    try:
        rc = jitlink.nvJitLinkAddData(handle, 2, ptx_buf, int(ptx_sz.value) - 1, b"v73d.ptx")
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
        rc_c = jitlink.nvJitLinkGetLinkedCubinSize(handle, ctypes.byref(csz))
        if rc_c != 0 or int(csz.value) <= 0:
            raise RuntimeError(f"nvJitLinkGetLinkedCubinSize sm_{arch} failed (rc={rc_c}, sz={csz.value})")
        cbuf = ctypes.create_string_buffer(int(csz.value))
        rc_c = jitlink.nvJitLinkGetLinkedCubin(handle, cbuf)
        if rc_c != 0:
            raise RuntimeError(f"nvJitLinkGetLinkedCubin sm_{arch} failed (rc={rc_c})")
        cubin_bytes = cbuf.raw
    finally:
        jitlink.nvJitLinkDestroy(ctypes.byref(handle))

    stats = _parse_and_validate_ptxas_info_v73d(info, err_log, arch=arch)
    sass_audit = _audit_cubin_with_nvdisasm(cubin_bytes, arch=arch)
    return stats, sass_audit


def verify_sm89_sm75_v73d_offline(*, check_gpp: bool = True, check_sm75: bool = True) -> dict[str, Any]:
    """Dual-arch `sm_89` (L4) + `sm_75` (T4) NVRTC + nvJitLink + nvdisasm + `g++ -std=c++20 -Wall -Wextra -Werror` gate."""
    unguarded_arch = [
        (i + 1, ln.strip())
        for i, ln in enumerate(_V73D_CUDA_KERNELS_SRC.splitlines())
        if "__CUDA_ARCH__" in ln and "defined(__CUDA_ARCH__)" not in ln
    ]
    if unguarded_arch:
        raise RuntimeError(f"Found unguarded __CUDA_ARCH__ (breaks nvcc host pass): {unguarded_arch}")
    sm89_stats, sm89_sass = _compile_and_verify_v73d_arch_offline("89")
    if check_sm75:
        sm75_stats, sm75_sass = _compile_and_verify_v73d_arch_offline("75")
    else:
        sm75_stats, sm75_sass = {}, {}

    gpp_ok = False
    if check_gpp:
        import sysconfig
        from torch.utils.cpp_extension import include_paths

        py_inc = sysconfig.get_path("include")
        cu_incs = [p for b in sys.path for p in glob.glob(os.path.join(b, "nvidia", "*", "include"))]
        src_nocomment = re.sub(r"//[^\n]*", "", _V73D_CUDA_KERNELS_SRC)
        decl_lines = [
            "#include <cstdint>",
            "namespace chord_v73d_mk {",
            "static constexpr int kMaxK = 9;",
            "static constexpr int kMaxP = 32;",
            "static constexpr int kMaxD = 256;",
            "static constexpr int kMaxLevels = 16;",
            "template <typename... LArgs> inline void _chk_launch(LArgs&&...) {}",
        ]
        extracted: set[str] = set()
        for m_sig in re.finditer(
            r'extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\((?:[^()]+|\([^()]*\))*\)\s*)?(\w+)\s*(\([^)]*\))\s*\{',
            src_nocomment,
            flags=re.DOTALL,
        ):
            k_name = m_sig.group(1)
            raw_params = m_sig.group(2)[1:-1].replace("__restrict__", "")
            anon_params = [
                re.sub(r"\s*\b[A-Za-z_]\w*\s*$", "", p.strip())
                for p in raw_params.split(",")
                if p.strip()
            ]
            extracted.add(k_name)
            decl_lines.append(f"inline void {k_name}({', '.join(anon_params)}) {{}}")
        missing = [k for k in EXPECTED_V73D_KERNEL_NAMES if k not in extracted]
        if missing:
            raise RuntimeError(f"Failed to extract host-check decls for: {missing}")
        decl_lines.append("}")
        stub_bindings = re.sub(
            r"(chord_v73d_mk::\w+)<<<(.*?)>>>\s*\(",
            r"chord_v73d_mk::_chk_launch(\2); \1(",
            _V73D_CUDA_BINDINGS_SRC,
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
            cpp_path = os.path.join(td, "v73d_bindings_check.cpp")
            with open(cpp_path, "w", encoding="utf-8") as fh:
                fh.write(host_cpp)
            cmd = [
                "g++", "-fsyntax-only", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                "-DTORCH_EXTENSION_NAME=chord_v73d_mk_check",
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
        "sm89_sass_audit": sm89_sass,
        "sm75_sass_audit": sm75_sass,
        "max_smem_bytes": max(int(v["smem_bytes"]) for v in sm89_stats.values()),
        "sm89_kernels": sm89_stats,
        "sm75_kernels": sm75_stats,
    }


def build_v73d_cuda_extension(*, strict: bool = False, verbose: bool = False) -> Any:
    """Lazy-compile the Chord v7.3 Dyadic Flash CUDA extension on CUDA."""
    global _V73D_EXT, _V73D_EXT_TRIED, _V73D_EXT_ERROR
    with _V73D_EXT_LOCK:
        if _V73D_EXT is not None:
            return _V73D_EXT
        if _V73D_EXT_TRIED and not strict:
            return None
        if not torch.cuda.is_available():
            _V73D_EXT_TRIED = True
            _V73D_EXT_ERROR = "CUDA not available"
            if strict:
                raise RuntimeError(_V73D_EXT_ERROR)
            return None
        _V73D_EXT_TRIED = True
        try:
            from torch.utils.cpp_extension import load_inline

            full_cu = _V73D_CUDA_KERNELS_SRC + "\n" + _V73D_CUDA_BINDINGS_SRC
            h = hashlib.sha256(full_cu.encode("utf-8")).hexdigest()[:16]
            mod_name = f"chord_v73d_flash_{h}"
            build_dir = os.path.join(tempfile.gettempdir(), f"torch_ext_{mod_name}")
            os.makedirs(build_dir, exist_ok=True)
            _V73D_EXT = load_inline(
                name=mod_name,
                cpp_sources="",
                cuda_sources=full_cu,
                extra_cuda_cflags=["-O3", "-lineinfo"],
                extra_cflags=["-O3", "-std=c++20"],
                build_directory=build_dir,
                with_cuda=True,
                verbose=verbose,
            )
            return _V73D_EXT
        except Exception as exc:
            _V73D_EXT_ERROR = f"{type(exc).__name__}: {exc}"
            if strict:
                raise
            return None


def dyadic_flash_cuda_available() -> bool:
    return torch.cuda.is_available() and (build_v73d_cuda_extension(strict=False) is not None)


# ============================================================================
# SECTION 4: Fused O(T log T) Autograd Function & Public API
# ============================================================================

def _apply_safe_output_gate(y: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Apply `y * sigmoid(gate)` with `0 * NaN` isolation for BOTH nonfinite `y` AND nonfinite `gate` (`R2-B7`)."""
    y_fin = torch.isfinite(y)
    g_cast = gate.to(device=y.device, dtype=y.dtype)
    g_fin = torch.isfinite(g_cast)
    y_safe = torch.where(y_fin, y, torch.zeros_like(y))
    g_safe = torch.where(g_fin, g_cast, torch.zeros_like(g_cast))
    y_clean = y_safe * torch.sigmoid(g_safe)
    row_ok = y_fin & g_fin
    return torch.where(row_ok, y_clean, torch.full_like(y_clean, float("nan")))


class _V73DDyadicFlashFn(torch.autograd.Function):
    """Fused CUDA `O(T log T)` Dyadic Flash Forward + Exact Two-Pass FP32 Recomputing `O(T log T)` Backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        dyadic_beta: torch.Tensor,
        dyadic_bias: torch.Tensor,
        dir_bank: torch.Tensor | None,
        seg_start: torch.Tensor,
        seg_end: torch.Tensor,
        cfg: Any,
    ) -> torch.Tensor:
        ext = build_v73d_cuda_extension(strict=True)
        sq = _import_sibling("subquadratic_grouped_paged_v73")
        bsz, seqlen, h_q, d_k = q.shape
        d_v = int(v.size(3))
        dev = q.device
        orig_dtype = q.dtype

        if seqlen == 0 or bsz == 0:
            ctx.cfg = cfg
            ctx.layout = sq.dyadic_tree_layout(0, cfg)
            ctx.bsz = bsz
            ctx.seqlen = seqlen
            ctx.orig_dtype = orig_dtype
            ctx.beta_dtype = dyadic_beta.dtype
            ctx.bias_dtype = dyadic_bias.dtype
            ctx.beta_device = dyadic_beta.device
            ctx.bias_device = dyadic_bias.device
            empty_t = torch.empty((0,), device=dev, dtype=orig_dtype)
            ctx.save_for_backward(
                q, k, v, dyadic_beta.detach().clone(), dyadic_bias.detach().clone(),
                seg_start, empty_t, empty_t, empty_t, empty_t, empty_t, empty_t, empty_t, empty_t,
            )
            return torch.empty((bsz, seqlen, h_q, d_v), device=dev, dtype=orig_dtype)

        layout = sq.dyadic_tree_layout(seqlen, cfg)
        q_c = q.detach().permute(0, 2, 1, 3).contiguous()
        k_c = k.detach().permute(0, 2, 1, 3).contiguous()
        v_c = v.detach().permute(0, 2, 1, 3).contiguous()
        s_i32 = seg_start.detach().to(device=dev, dtype=torch.int32).contiguous()
        e_i32 = seg_end.detach().to(device=dev, dtype=torch.int32).contiguous()
        beta_f = dyadic_beta.detach().to(device=dev, dtype=torch.float32).contiguous()
        bias_f = dyadic_bias.detach().to(device=dev, dtype=torch.float32).contiguous()
        db_f64 = (
            None
            if (dir_bank is None or cfg.k_dir == 0)
            else dir_bank.detach().to(device=dev, dtype=torch.float64).contiguous()
        )
        eff_rot = int(cfg.rotary_dim) if int(cfg.num_dir_inv) > 0 else 0
        offs_list = [int(o) for o in layout.level_offsets]

        node_k, node_v, chosen_loc, node_valid, node_start, left_child, right_child, node_kv_safe = (
            ext.v73d_dyadic_tree_build(
                k_c, v_c, s_i32, e_i32, db_f64,
                int(cfg.sink_tokens), int(cfg.window_size), int(cfg.page_size),
                int(cfg.k_out), int(cfg.k_dir), int(cfg.num_dir_inv), eff_rot,
                list(layout.level_widths), list(layout.level_caps), offs_list,
                int(layout.total_slots),
            )
        )

        y_out, shift_ok = ext.v73d_dyadic_flash_fwd(
            q_c, k_c, v_c, node_k, node_v, node_kv_safe, beta_f, bias_f, s_i32,
            int(cfg.sink_tokens), int(cfg.window_size), int(cfg.page_size),
            int(cfg.k_total), int(layout.n_levels),
        )

        ctx.cfg = cfg
        ctx.layout = layout
        ctx.bsz = bsz
        ctx.seqlen = seqlen
        ctx.orig_dtype = orig_dtype
        ctx.beta_dtype = dyadic_beta.dtype
        ctx.bias_dtype = dyadic_bias.dtype
        ctx.beta_device = dyadic_beta.device
        ctx.bias_device = dyadic_bias.device
        ctx.save_for_backward(
            q_c, k_c, v_c, beta_f.clone(), bias_f.clone(), s_i32,
            node_k, node_v, node_valid, node_start, left_child, right_child, chosen_loc, shift_ok,
        )
        return y_out.permute(0, 2, 1, 3).contiguous()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        need_q, need_k, need_v, need_beta, need_bias = ctx.needs_input_grad[:5]
        (
            q_c, k_c, v_c, beta_f, bias_f, s_i32,
            node_k, node_v, node_valid, node_start, left_child, right_child, chosen_loc, shift_ok,
        ) = ctx.saved_tensors
        if ctx.seqlen == 0 or ctx.bsz == 0:
            return (
                torch.zeros_like(q_c) if need_q else None,
                torch.zeros_like(k_c) if need_k else None,
                torch.zeros_like(v_c) if need_v else None,
                torch.zeros(beta_f.shape, device=ctx.beta_device, dtype=ctx.beta_dtype) if need_beta else None,
                torch.zeros(bias_f.shape, device=ctx.bias_device, dtype=ctx.bias_dtype) if need_bias else None,
                None, None, None, None,
            )
        ext = build_v73d_cuda_extension(strict=True)
        cfg = ctx.cfg
        layout = ctx.layout
        dy_c = grad_output.detach().permute(0, 2, 1, 3).to(dtype=ctx.orig_dtype).contiguous()
        dq, dk, dv, db, do = ext.v73d_dyadic_flash_bwd(
            dy_c, q_c, k_c, v_c, node_k, node_v,
            node_valid, node_start, left_child, right_child, chosen_loc,
            shift_ok, beta_f, bias_f, s_i32,
            list(layout.level_widths), list(layout.level_caps), list(layout.level_offsets),
            int(cfg.sink_tokens), int(cfg.window_size), int(cfg.page_size), int(cfg.k_total),
            bool(need_q), bool(need_k), bool(need_v), bool(need_beta), bool(need_bias),
        )
        out_dq = None if dq is None else dq.permute(0, 2, 1, 3).to(dtype=ctx.orig_dtype).contiguous()
        out_dk = (
            None
            if dk is None
            else torch.where(torch.isfinite(k_c), dk, torch.zeros_like(dk)).permute(0, 2, 1, 3).to(dtype=ctx.orig_dtype).contiguous()
        )
        out_dv = (
            None
            if dv is None
            else torch.where(torch.isfinite(v_c), dv, torch.zeros_like(dv)).permute(0, 2, 1, 3).to(dtype=ctx.orig_dtype).contiguous()
        )
        out_db = (
            None
            if db is None
            else torch.where(torch.isfinite(beta_f), db, torch.zeros_like(db)).to(device=ctx.beta_device, dtype=ctx.beta_dtype)
        )
        out_do = (
            None
            if do is None
            else torch.where(torch.isfinite(bias_f), do, torch.zeros_like(bias_f)).to(device=ctx.bias_device, dtype=ctx.bias_dtype)
        )
        return out_dq, out_dk, out_dv, out_db, out_do, None, None, None, None


def _can_dispatch_v73d_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cfg: Any,
) -> bool:
    if not (q.is_cuda and k.is_cuda and v.is_cuda and q.device == k.device == v.device):
        return False
    # B2: Fused BF16 MMA TC path strictly dispatches BF16; FP16/FP32 route to cleared FP32-work reference.
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False
    bsz, _seqlen, h_q, d_k = (int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3)))
    h_k = int(k.size(2))
    h_v = int(v.size(2))
    d_v = int(v.size(3))
    if d_k < 1 or d_k > 256 or d_v < 1 or d_v > 256:
        return False
    if h_k < 1 or h_v < 1 or (h_q % h_k) != 0 or (h_q % h_v) != 0:
        return False
    h_eff = math.lcm(h_k, h_v)
    if (h_q % h_eff) != 0:
        return False
    rep_qeff = h_q // h_eff
    qg_per_he = (rep_qeff + 3) // 4
    if (bsz * h_q) > 65535 or (bsz * h_eff * qg_per_he) > 65535:
        return False
    if int(cfg.page_size) < 2 or int(cfg.page_size) > 32 or int(cfg.k_total) > 9 or int(cfg.max_levels) > 16:
        return False
    if int(cfg.num_dir_inv) > 0 and int(cfg.rotary_dim) >= d_k:
        return False
    if str(getattr(cfg, "routing_mode", "static_dyadic")) != "static_dyadic":
        return False
    return dyadic_flash_cuda_available()


def v73d_dyadic_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    dyadic_beta: torch.Tensor | None = None,
    dyadic_bias: torch.Tensor | None = None,
    dir_bank: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
    cfg: Any | None = None,
    gate: torch.Tensor | None = None,
    use_cuda_kernel: bool = True,
) -> torch.Tensor:
    """Fused `sm_89` BF16 `mma.sync` `O(T log T)` Dyadic Flash Attention with exact cleared-reference fallback.

    Args:
      q: `[B, T, H_q, d_k]`, k: `[B, T, H_k, d_k]`, v: `[B, T, H_v, d_v]`
      dyadic_beta, dyadic_bias: optional `[H_q, L_max]` (`L_max >= cfg.max_levels`, default `1.0` / `0.0`)
      dir_bank: optional `[H_k, K_dir, d_k]` (`>= FP32`, preserved in FP64 on CUDA, default deterministic bank)
      doc_ids: optional `[B, T]` packed document IDs (arbitrary labels including reused IDs!)
      cfg: `SubquadraticDyadicConfig` (default: `S=4, W=256, P=16, K_dir=8, K_out=1`)
      gate: optional `[B, T, H_q, d_v]` pre-sigmoid output gate (`0 * NaN`-safe)
    """
    sq = _import_sibling("subquadratic_grouped_paged_v73")
    if cfg is None:
        cfg = sq.SubquadraticDyadicConfig()
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be 4D [B, T, H, D]")
    bsz, seqlen, h_q, d_k = (int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3)))
    h_k = int(k.size(2))
    h_v = int(v.size(2))
    d_v = int(v.size(3))
    if k.shape[:2] != (bsz, seqlen) or int(k.size(3)) != d_k:
        raise ValueError(f"k shape {tuple(k.shape)} incompatible with q shape {tuple(q.shape)}")
    if v.shape[:2] != (bsz, seqlen) or d_v <= 0 or d_k <= 0:
        raise ValueError(f"v shape {tuple(v.shape)} incompatible with q shape {tuple(q.shape)}")
    if h_k <= 0 or h_v <= 0 or (h_q % h_k) != 0 or (h_q % h_v) != 0:
        raise ValueError(f"Incompatible GQA head counts: H_q={h_q}, H_k={h_k}, H_v={h_v}")
    if (h_q % math.lcm(h_k, h_v)) != 0:
        raise ValueError(f"H_q={h_q} must be divisible by lcm(H_k, H_v)={math.lcm(h_k, h_v)}")
    if int(cfg.num_dir_inv) > 0 and int(cfg.rotary_dim) >= d_k:
        raise ValueError(f"num_dir_inv={cfg.num_dir_inv} requires head_dim ({d_k}) > rotary_dim ({cfg.rotary_dim})")
    dev = q.device
    if gate is not None and tuple(gate.shape) != (bsz, seqlen, h_q, d_v):
        raise ValueError(f"gate shape mismatch: expected {(bsz, seqlen, h_q, d_v)}, got {tuple(gate.shape)}")

    # B7: Calibration width must be >= cfg.max_levels; if only one is supplied, default the other to match its width.
    if dyadic_beta is not None:
        if dyadic_beta.ndim != 2 or int(dyadic_beta.size(0)) != h_q or int(dyadic_beta.size(1)) < int(cfg.max_levels):
            raise ValueError(
                f"dyadic_beta must have shape ({h_q}, >={cfg.max_levels}), got {tuple(dyadic_beta.shape)}"
            )
    if dyadic_bias is not None:
        if dyadic_bias.ndim != 2 or int(dyadic_bias.size(0)) != h_q or int(dyadic_bias.size(1)) < int(cfg.max_levels):
            raise ValueError(
                f"dyadic_bias must have shape ({h_q}, >={cfg.max_levels}), got {tuple(dyadic_bias.shape)}"
            )
    if dyadic_beta is None and dyadic_bias is None:
        dyadic_beta = torch.ones((h_q, int(cfg.max_levels)), device=dev, dtype=torch.float32)
        dyadic_bias = torch.zeros((h_q, int(cfg.max_levels)), device=dev, dtype=torch.float32)
    elif dyadic_beta is None:
        assert dyadic_bias is not None
        dyadic_beta = torch.ones((h_q, int(dyadic_bias.size(1))), device=dev, dtype=torch.float32)
    elif dyadic_bias is None:
        dyadic_bias = torch.zeros((h_q, int(dyadic_beta.size(1))), device=dev, dtype=torch.float32)
    elif tuple(dyadic_bias.shape) != tuple(dyadic_beta.shape):
        raise ValueError(f"dyadic_bias shape {tuple(dyadic_bias.shape)} must match dyadic_beta {tuple(dyadic_beta.shape)}")

    if dir_bank is None:
        if cfg.k_dir > 0:
            dir_bank = sq._default_direction_bank(h_k, d_k, cfg, device=dev, dtype=torch.float64)
        else:
            dir_bank = torch.empty((h_k, 0, d_k), device=dev, dtype=torch.float64)
    elif tuple(dir_bank.shape) != (h_k, cfg.k_dir, d_k):
        raise ValueError(f"dir_bank shape mismatch: expected {(h_k, cfg.k_dir, d_k)}, got {tuple(dir_bank.shape)}")

    if use_cuda_kernel and _can_dispatch_v73d_cuda(q, k, v, cfg):
        seg_start, seg_end, _ = sq.compute_segment_bounds(doc_ids, bsz, seqlen, dev)
        y = _V73DDyadicFlashFn.apply(
            q, k, v, dyadic_beta, dyadic_bias, dir_bank, seg_start, seg_end, cfg
        )
    else:
        y, _ = sq.subquadratic_dyadic_attention(
            q, k, v,
            dyadic_beta=dyadic_beta,
            dyadic_bias=dyadic_bias,
            dir_bank=dir_bank,
            doc_ids=doc_ids,
            cfg=cfg,
            need_cert=False,
        )

    if gate is not None:
        y = _apply_safe_output_gate(y, gate)
    return y


# ============================================================================
# SECTION 5: O(log T) Carry-Chain Persistent Decode Engine (CUDAGraph-Capturable!)
# ============================================================================

class DyadicDecodeCacheV73:
    """`O(log T)` Carry-Chain Persistent Dyadic Decode Engine (`ctz(n) = __ffs(n) - 1`).

    Maintains `S` persistent sinks, an exact `W + P` circular KV ring buffer, and a preallocated
    FP32 static dyadic tree arena (`<= 2 * (max_seq // P)` slots) for single-launch `CUDAGraph`-capturable
    decode with bit-faithful parity against full-sequence `subquadratic_dyadic_attention`!
    """

    def __init__(
        self,
        *,
        batch_size: int,
        num_q_heads: int,
        num_k_heads: int,
        num_v_heads: int | None = None,
        head_dim: int,
        value_dim: int | None = None,
        max_seq: int,
        cfg: Any | None = None,
        dir_bank: torch.Tensor | None = None,
        dyadic_beta: torch.Tensor | None = None,
        dyadic_bias: torch.Tensor | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        sq = _import_sibling("subquadratic_grouped_paged_v73")
        self.cfg = cfg if cfg is not None else sq.SubquadraticDyadicConfig()
        # B6: Reject unsupported routing modes & insufficient max_levels up front!
        if str(getattr(self.cfg, "routing_mode", "static_dyadic")) != "static_dyadic":
            raise ValueError(
                f"DyadicDecodeCacheV73 supports only routing_mode='static_dyadic', got {self.cfg.routing_mode!r}"
            )
        self.B = int(batch_size)
        self.H_q = int(num_q_heads)
        self.H_k = int(num_k_heads)
        self.H_v = int(num_k_heads if num_v_heads is None else num_v_heads)
        if self.B <= 0 or self.H_q <= 0 or self.H_k <= 0 or self.H_v <= 0:
            raise ValueError("batch_size, num_q_heads, num_k_heads, num_v_heads must all be > 0")
        if self.H_q % self.H_k != 0 or self.H_q % self.H_v != 0:
            raise ValueError(f"H_q={self.H_q} must be divisible by H_k={self.H_k} and H_v={self.H_v}")
        self.H_eff = math.lcm(self.H_k, self.H_v)
        if self.H_q % self.H_eff != 0:
            raise ValueError(f"H_q={self.H_q} must be divisible by lcm(H_k, H_v)={self.H_eff}")
        self.D_k = int(head_dim)
        self.D_v = int(head_dim if value_dim is None else value_dim)
        self.max_seq = int(max_seq)
        if self.D_k <= 0 or self.D_v <= 0 or self.max_seq <= 0:
            raise ValueError("head_dim, value_dim, and max_seq must all be > 0")
        if int(self.cfg.num_dir_inv) > 0 and int(self.cfg.rotary_dim) >= self.D_k:
            raise ValueError(
                f"num_dir_inv={self.cfg.num_dir_inv} requires head_dim ({self.D_k}) > rotary_dim ({self.cfg.rotary_dim})"
            )
        self.device = torch.device(device)
        self.dtype = dtype

        self.S = int(self.cfg.sink_tokens)
        self.W = int(self.cfg.window_size)
        self.P = int(self.cfg.page_size)
        self.K_out = int(self.cfg.k_out)
        self.K_dir = int(self.cfg.k_dir)
        self.K_tot = int(self.cfg.k_total)
        self.g_node = self.K_tot + 1
        self.ring_cap = self.W + self.P

        # B6: Validate exact required dyadic tree depth against cfg.max_levels!
        layout = sq.dyadic_tree_layout(self.max_seq, self.cfg)
        self.max_levels = int(layout.n_levels)

        # Static single-stream decode arena capacities: cap_l = max_pages >> l for l in 0..max_levels-1
        max_pages = max(0, self.max_seq - self.W - self.S) // self.P
        caps: list[int] = []
        offs: list[int] = []
        off = 0
        for lvl in range(self.max_levels):
            c_lvl = max_pages >> lvl
            caps.append(c_lvl)
            offs.append(off)
            off += c_lvl
        self.level_caps = tuple(caps)
        self.level_offs = tuple(offs)
        self.max_slots = off

        # B6 & B8: Validate 32-bit CUDA dimension ceilings BEFORE any tensor allocations!
        if self.S > 2147483647 or (self.W + self.P) > 2147483647 or (self.W + self.S) > 2147483647 or self.ring_cap > 2147483647:
            raise ValueError(
                f"DyadicDecodeCacheV73 exceeds 32-bit index bounds: S={self.S}, W={self.W}, P={self.P}, ring_cap={self.ring_cap}"
            )
        # B6 & B9: On CUDA, validate kernel ceilings and fail closed if compiled CUDA extension is unavailable!
        if self.device.type == "cuda":
            if self.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                raise ValueError(f"CUDA DyadicDecodeCacheV73 requires float32/float16/bfloat16, got {self.dtype}")
            if self.D_k > 256 or self.D_v > 256:
                raise ValueError(f"CUDA DyadicDecodeCacheV73 requires D_k/D_v <= 256, got ({self.D_k}, {self.D_v})")
            if self.P > 32 or self.K_tot > 9 or self.max_levels > 16:
                raise ValueError(
                    f"CUDA DyadicDecodeCacheV73 exceeds kernel ceilings (P<=32, K_tot<=9, max_levels<=16): "
                    f"got P={self.P}, K_tot={self.K_tot}, max_levels={self.max_levels}"
                )
            if self.B * self.H_k > 2147483647:
                raise ValueError(f"CUDA DyadicDecodeCacheV73 B*H_k={self.B * self.H_k} exceeds CUDA gridDim.x limit")
            self._ext: Any = build_v73d_cuda_extension(strict=True)
        elif self.device.type == "cpu":
            self._ext = None
        else:
            raise ValueError(f"DyadicDecodeCacheV73 supports only 'cpu' and 'cuda' devices, got {self.device}")

        with torch.inference_mode(False):
            self.step_pos_dev = torch.zeros((1,), device=self.device, dtype=torch.int32)
            # B7: Calibration width >= cfg.max_levels; single-arg defaults match supplied width!
            if dyadic_beta is not None:
                if dyadic_beta.ndim != 2 or int(dyadic_beta.size(0)) != self.H_q or int(dyadic_beta.size(1)) < int(self.cfg.max_levels):
                    raise ValueError(
                        f"dyadic_beta shape mismatch: expected ({self.H_q}, >={self.cfg.max_levels}), got {tuple(dyadic_beta.shape)}"
                    )
            if dyadic_bias is not None:
                if dyadic_bias.ndim != 2 or int(dyadic_bias.size(0)) != self.H_q or int(dyadic_bias.size(1)) < int(self.cfg.max_levels):
                    raise ValueError(
                        f"dyadic_bias shape mismatch: expected ({self.H_q}, >={self.cfg.max_levels}), got {tuple(dyadic_bias.shape)}"
                    )
            if dyadic_beta is None and dyadic_bias is None:
                self.dyadic_beta = torch.ones((self.H_q, int(self.cfg.max_levels)), device=self.device, dtype=torch.float32)
                self.dyadic_bias = torch.zeros((self.H_q, int(self.cfg.max_levels)), device=self.device, dtype=torch.float32)
            elif dyadic_beta is None:
                assert dyadic_bias is not None
                self.dyadic_beta = torch.ones((self.H_q, int(dyadic_bias.size(1))), device=self.device, dtype=torch.float32)
                self.dyadic_bias = dyadic_bias.detach().to(device=self.device, dtype=torch.float32).contiguous().clone()
            elif dyadic_bias is None:
                self.dyadic_beta = dyadic_beta.detach().to(device=self.device, dtype=torch.float32).contiguous().clone()
                self.dyadic_bias = torch.zeros_like(self.dyadic_beta)
            else:
                if tuple(dyadic_bias.shape) != tuple(dyadic_beta.shape):
                    raise ValueError(
                        f"dyadic_bias shape {tuple(dyadic_bias.shape)} must match dyadic_beta {tuple(dyadic_beta.shape)}"
                    )
                self.dyadic_beta = dyadic_beta.detach().to(device=self.device, dtype=torch.float32).contiguous().clone()
                self.dyadic_bias = dyadic_bias.detach().to(device=self.device, dtype=torch.float32).contiguous().clone()

            if self.K_dir > 0:
                if dir_bank is None:
                    self.dir_bank: torch.Tensor | None = sq._default_direction_bank(
                        self.H_k, self.D_k, self.cfg, device=self.device, dtype=torch.float64
                    ).contiguous()
                else:
                    if tuple(dir_bank.shape) != (self.H_k, self.K_dir, self.D_k):
                        raise ValueError(
                            f"dir_bank shape mismatch: expected {(self.H_k, self.K_dir, self.D_k)}, got {tuple(dir_bank.shape)}"
                        )
                    self.dir_bank = dir_bank.detach().to(device=self.device, dtype=torch.float64).contiguous().clone()
            else:
                self.dir_bank = None

            self.sink_k = torch.zeros((self.B, self.H_k, self.S, self.D_k), device=self.device, dtype=self.dtype) if self.S > 0 else None
            self.sink_v = torch.zeros((self.B, self.H_eff, self.S, self.D_v), device=self.device, dtype=self.dtype) if self.S > 0 else None
            self.sink_kv_safe = torch.zeros((self.B, self.H_eff, self.S), device=self.device, dtype=torch.uint8) if self.S > 0 else None

            self.ring_k = torch.zeros((self.B, self.H_k, self.ring_cap, self.D_k), device=self.device, dtype=self.dtype)
            self.ring_v = torch.zeros((self.B, self.H_eff, self.ring_cap, self.D_v), device=self.device, dtype=self.dtype)
            self.ring_kv_safe = torch.zeros((self.B, self.H_eff, self.ring_cap), device=self.device, dtype=torch.uint8)

            # B1/B2: Store tree summaries in exact FP32 matching cleared `subquadratic_grouped_paged_v73.py`!
            self.tree_k = torch.zeros((self.B, self.H_k, self.max_slots, self.g_node, self.D_k), device=self.device, dtype=torch.float32)
            self.tree_v = torch.zeros((self.B, self.H_eff, self.max_slots, self.g_node, self.D_v), device=self.device, dtype=torch.float32)
            self.tree_res_k_sum = torch.zeros((self.B, self.H_k, self.max_slots, self.D_k), device=self.device, dtype=torch.float32)
            self.tree_res_v_sum = torch.zeros((self.B, self.H_eff, self.max_slots, self.D_v), device=self.device, dtype=torch.float32)
            self.tree_prio = torch.zeros((self.B, self.H_k, self.max_slots, self.K_tot, self.K_tot), device=self.device, dtype=torch.float64)
            self.tree_kv_safe = torch.zeros((self.B, self.H_eff, self.max_slots), device=self.device, dtype=torch.uint8)

            self.static_q = torch.zeros((self.B, self.H_q, self.D_k), device=self.device, dtype=self.dtype)
            self.static_k = torch.zeros((self.B, self.H_k, self.D_k), device=self.device, dtype=self.dtype)
            self.static_v = torch.zeros((self.B, self.H_v, self.D_v), device=self.device, dtype=self.dtype)
            self.y_out = torch.zeros((self.B, self.H_q, self.D_v), device=self.device, dtype=self.dtype)

        self._cur_pos: int = 0
        self._closures_count: int = 0
        self._replay_lock = threading.RLock()
        self._graph: Any = None
        self._captured_key: tuple[Any, ...] | None = None
        self._captured_refs: list[torch.Tensor] = []
        self._last_stream_id: int | None = None
        self._last_event: Any = None
        with self._replay_lock:
            self._record_stream_event_locked()

    def _is_live_cuda_runtime(self) -> bool:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return False
        return not type(self.y_out).__name__.endswith("FakeTensor")

    def _sync_cross_stream_before_locked(self) -> None:
        if not self._is_live_cuda_runtime():
            return
        cur_s = torch.cuda.current_stream(self.device)
        if self._last_event is not None and self._last_stream_id != int(cur_s.cuda_stream):
            cur_s.wait_event(self._last_event)

    def _record_stream_event_locked(self) -> None:
        if not self._is_live_cuda_runtime():
            return
        cur_s = torch.cuda.current_stream(self.device)
        ev = torch.cuda.Event()
        ev.record(cur_s)
        self._last_event = ev
        self._last_stream_id = int(cur_s.cuda_stream)

    @staticmethod
    def _tensor_id_key(t: torch.Tensor | None) -> tuple[Any, ...]:
        if t is None:
            return (None,)
        st = t.untyped_storage()
        return (
            int(st.data_ptr()), int(st.nbytes()), int(t.data_ptr()), int(t.storage_offset()),
            tuple(int(s) for s in t.shape), tuple(int(s) for s in t.stride()),
            str(t.dtype), str(t.device),
            bool(t.is_conj()), bool(t.is_neg()), bool(t.is_contiguous()),
        )

    def _collect_storage_state(self) -> tuple[tuple[Any, ...], list[torch.Tensor]]:
        ts: list[torch.Tensor | None] = [
            self.step_pos_dev, self.dyadic_beta, self.dyadic_bias, self.dir_bank,
            self.sink_k, self.sink_v, self.sink_kv_safe,
            self.ring_k, self.ring_v, self.ring_kv_safe,
            self.tree_k, self.tree_v, self.tree_res_k_sum, self.tree_res_v_sum, self.tree_prio, self.tree_kv_safe,
            self.static_q, self.static_k, self.static_v, self.y_out,
        ]
        scalar_key = (
            int(self.B), int(self.H_q), int(self.H_k), int(self.H_v), int(self.H_eff),
            int(self.D_k), int(self.D_v), int(self.S), int(self.W), int(self.P),
            int(self.K_out), int(self.K_dir), int(self.max_seq), int(self.max_levels), int(self.max_slots),
            int(self.cfg.num_dir_inv), int(self.cfg.rotary_dim), str(self.dtype), str(self.device),
        )
        return (scalar_key, tuple(self._tensor_id_key(t) for t in ts)), [t.detach() for t in ts if t is not None]

    def verify_captured_storage(self) -> None:
        if self._graph is None:
            return
        cur_k, _ = self._collect_storage_state()
        if cur_k != self._captured_key:
            raise RuntimeError("Captured DyadicDecodeCacheV73 storage or scalar configuration changed; recapture before replay")

    @torch.no_grad()
    def reset_cache(self) -> None:
        with self._replay_lock:
            self._sync_cross_stream_before_locked()
            self._cur_pos = 0
            self._closures_count = 0
            self.step_pos_dev.zero_()
            if self.sink_k is not None:
                self.sink_k.zero_()
            if self.sink_v is not None:
                self.sink_v.zero_()
            if self.sink_kv_safe is not None:
                self.sink_kv_safe.zero_()
            self.ring_k.zero_()
            self.ring_v.zero_()
            self.ring_kv_safe.zero_()
            self.tree_k.zero_()
            self.tree_v.zero_()
            self.tree_res_k_sum.zero_()
            self.tree_res_v_sum.zero_()
            self.tree_prio.zero_()
            self.tree_kv_safe.zero_()
            self.y_out.zero_()
            self._record_stream_event_locked()

    @torch.no_grad()
    def _launch_cuda_once(self) -> None:
        if self._ext is None:
            raise RuntimeError("DyadicDecodeCacheV73 CUDA extension is not loaded")
        eff_rot = int(self.cfg.rotary_dim) if int(self.cfg.num_dir_inv) > 0 else 0
        self._ext.v73d_dyadic_decode_step(
            self.static_q, self.static_k, self.static_v, self.step_pos_dev,
            self.dir_bank, self.dyadic_beta, self.dyadic_bias,
            self.sink_k, self.sink_v, self.sink_kv_safe,
            self.ring_k, self.ring_v, self.ring_kv_safe,
            self.tree_k, self.tree_v, self.tree_res_k_sum, self.tree_res_v_sum,
            self.tree_prio, self.tree_kv_safe, self.y_out,
            self.S, self.W, self.P, self.K_out, self.K_dir,
            int(self.cfg.num_dir_inv), eff_rot, self.max_seq, self.max_levels,
        )

    @torch.no_grad()
    def capture_cuda_graph(self, *, warmup: int = 2, reset_before_capture: bool = False) -> bool:
        """Capture the single-launch `O(log T)` carry-chain decode step into a static `torch.cuda.CUDAGraph`."""
        with self._replay_lock:
            if self._cur_pos != 0 and not reset_before_capture:
                raise RuntimeError(
                    f"DyadicDecodeCacheV73.capture_cuda_graph() refused mid-document at pos={self._cur_pos}; "
                    "pass reset_before_capture=True or call reset_cache() explicitly first"
                )
            if self.device.type != "cuda" or not torch.cuda.is_available():
                return False
            if self._ext is None:
                raise RuntimeError("DyadicDecodeCacheV73.capture_cuda_graph() requires compiled CUDA extension")
            self.reset_cache()
            s: Any = None
            cap_s: Any = None
            g: Any = None
            captured_ok = False
            try:
                with torch.cuda.device(self.device):
                    cur_s = torch.cuda.current_stream(self.device)
                    self._sync_cross_stream_before_locked()
                    s = torch.cuda.Stream(device=self.device)
                    s.wait_stream(cur_s)
                    with torch.cuda.stream(s):
                        for _ in range(max(1, int(warmup))):
                            self.step_pos_dev.zero_()
                            self._launch_cuda_once()
                    cur_s.wait_stream(s)
                    s = None
                    self.reset_cache()
                    cap_s = torch.cuda.Stream(device=self.device)
                    cap_s.wait_stream(cur_s)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=cap_s):
                        self._launch_cuda_once()
                    cur_s.wait_stream(cap_s)
                    cap_s = None
                self._captured_key, self._captured_refs = self._collect_storage_state()
                captured_ok = True
            finally:
                with torch.cuda.device(self.device):
                    cur_s = torch.cuda.current_stream(self.device)
                    if s is not None:
                        cur_s.wait_stream(s)
                    if cap_s is not None:
                        cur_s.wait_stream(cap_s)
                self.reset_cache()
            if captured_ok:
                self._graph = g
            return captured_ok

    @staticmethod
    def _select_k_serial_cpu(prio_2d: torch.Tensor, k_tot: int) -> tuple[list[int], list[bool]]:
        m_cnt = int(prio_2d.size(0))
        is_prom = [False] * m_cnt
        if k_tot <= 0:
            return [], is_prom
        for ch in range(k_tot):
            best_m = 0
            best_v = float(prio_2d[0, ch].item())
            for m in range(1, m_cnt):
                v = float(prio_2d[m, ch].item())
                if v > best_v:
                    best_v = v
                    best_m = m
            is_prom[best_m] = True
        need_fill = k_tot - sum(is_prom)
        for m in range(m_cnt):
            if need_fill <= 0:
                break
            if not is_prom[m]:
                is_prom[m] = True
                need_fill -= 1
        chosen = [m for m in range(m_cnt) if is_prom[m]]
        return chosen, is_prom

    @torch.no_grad()
    def _step_cpu_ref(self, q_t: torch.Tensor, k_t: torch.Tensor, v_t: torch.Tensor, pos: int) -> torch.Tensor:
        """Exact CPU mirror of `chord_v73d_dyadic_decode_step_bf16` (carry-chain `ctz(n)` closure + `O(log T)` decode)."""
        if self.device.type != "cpu":
            raise RuntimeError(f"DyadicDecodeCacheV73._step_cpu_ref is strictly CPU-only, got device={self.device}")
        sq = _import_sibling("subquadratic_grouped_paged_v73")
        m = pos + 1
        r_slot = pos % self.ring_cap
        he_per_hk = self.H_eff // self.H_k
        he_per_hv = self.H_eff // self.H_v
        rep_qk = self.H_q // self.H_k
        scale = 1.0 / math.sqrt(float(self.D_k))

        k_fin = torch.isfinite(k_t)
        v_fin = torch.isfinite(v_t)
        k_clean = torch.where(k_fin, k_t, torch.zeros_like(k_t))
        v_clean = torch.where(v_fin, v_t, torch.zeros_like(v_t))

        v_eff = v_clean.repeat_interleave(he_per_hv, dim=1)
        self.ring_k[:, :, r_slot, :].copy_(k_clean)
        self.ring_v[:, :, r_slot, :].copy_(v_eff)
        if pos < self.S and self.sink_k is not None and self.sink_v is not None:
            self.sink_k[:, :, pos, :].copy_(k_clean)
            self.sink_v[:, :, pos, :].copy_(v_eff)

        k_tok_ok = k_fin.all(dim=-1)  # [B, H_k]
        v_tok_ok = v_fin.all(dim=-1)  # [B, H_v]
        for b in range(self.B):
            for he in range(self.H_eff):
                hk = he // he_per_hk
                hv = he // he_per_hv
                ok_u = 1 if (bool(k_tok_ok[b, hk].item()) and bool(v_tok_ok[b, hv].item())) else 0
                self.ring_kv_safe[b, he, r_slot] = ok_u
                if pos < self.S and self.sink_kv_safe is not None:
                    self.sink_kv_safe[b, he, pos] = ok_u

        bank_ok_h = [True] * self.H_k
        dir64: torch.Tensor | None = None
        if self.K_dir > 0 and self.dir_bank is not None:
            d_raw = self.dir_bank.double()
            for hk in range(self.H_k):
                bank_ok_h[hk] = bool(torch.isfinite(d_raw[hk]).all().item())
            dir64 = torch.where(torch.isfinite(d_raw), d_raw, torch.zeros_like(d_raw))
            rot_end = min(int(self.cfg.rotary_dim), self.D_k)
            if int(self.cfg.num_dir_inv) > 0 and rot_end > 0:
                dir64[:, : int(self.cfg.num_dir_inv), :rot_end] = 0.0

        # Carry-chain `ctz(n)` page closure
        if self.max_levels > 0 and self.max_slots > 0 and m >= self.W + self.S + self.P and ((m - (self.W + self.S)) % self.P) == 0:
            n = (m - (self.W + self.S)) // self.P
            leaf_j = n - 1
            leaf_a = self.S + leaf_j * self.P
            leaf_slot = self.level_offs[0] + leaf_j
            r_idxs = [(leaf_a + p) % self.ring_cap for p in range(self.P)]
            inv_n0 = 1.0 / float(self.P - self.K_tot)
            self._closures_count += 1

            for b in range(self.B):
                for hk in range(self.H_k):
                    k_win = self.ring_k[b, hk, r_idxs, :].float()  # [P, D_k]
                    k_win64 = k_win.double()
                    prio = torch.empty((self.P, self.K_tot), device=self.device, dtype=torch.float64)
                    if self.K_out > 0:
                        k_ref = k_win64[0:1]
                        d_ref = k_win64 - k_ref  # [P, D_k]
                        # B3: Exact adjacent-pair FP64 reduction matching `subquadratic_grouped_paged_v73._fixed_tree_sum_last`!
                        d_ref_mean = sq._fixed_tree_sum_last(d_ref.transpose(-2, -1)) / float(self.P)
                        d_cent = d_ref - d_ref_mean.unsqueeze(0)
                        f0 = sq._fixed_tree_sum_last(d_cent * d_cent)
                        prio[:, 0] = torch.where(torch.isfinite(f0), f0, torch.full_like(f0, -1.0e300))
                    if self.K_dir > 0 and dir64 is not None:
                        fd = sq._fixed_tree_sum_last(k_win64.unsqueeze(-2) * dir64[hk].unsqueeze(0))
                        prio[:, self.K_out :] = torch.where(torch.isfinite(fd), fd, torch.full_like(fd, -1.0e300))
                    chosen, is_prom = self._select_k_serial_cpu(prio, self.K_tot)
                    if self.K_tot > 0:
                        self.tree_prio[b, hk, leaf_slot].copy_(prio[chosen])
                        self.tree_k[b, hk, leaf_slot, : self.K_tot].copy_(k_win[chosen])
                    dem = [p for p in range(self.P) if not is_prom[p]]
                    rsum_k = k_win[dem].sum(dim=0)
                    self.tree_res_k_sum[b, hk, leaf_slot].copy_(rsum_k)
                    self.tree_k[b, hk, leaf_slot, self.K_tot].copy_(rsum_k * inv_n0)

                    for r in range(he_per_hk):
                        he = hk * he_per_hk + r
                        v_win = self.ring_v[b, he, r_idxs, :].float()
                        if self.K_tot > 0:
                            self.tree_v[b, he, leaf_slot, : self.K_tot].copy_(v_win[chosen])
                        rsum_v = v_win[dem].sum(dim=0)
                        self.tree_res_v_sum[b, he, leaf_slot].copy_(rsum_v)
                        self.tree_v[b, he, leaf_slot, self.K_tot].copy_(rsum_v * inv_n0)
                        lf_ok = 1 if (bank_ok_h[hk] and all(int(self.ring_kv_safe[b, he, ri].item()) != 0 for ri in r_idxs)) else 0
                        self.tree_kv_safe[b, he, leaf_slot] = lf_ok

            # Binary carry chain: ctz(n) = (n & -n).bit_length() - 1
            carry = (n & -n).bit_length() - 1
            for l in range(1, min(carry + 1, self.max_levels)):
                self._closures_count += 1
                par_j = (n >> l) - 1
                par_slot = self.level_offs[l] + par_j
                c_l = self.level_offs[l - 1] + 2 * par_j
                c_r = c_l + 1
                w_cur = self.P << l
                inv_nl = 1.0 / float(w_cur - self.K_tot)
                for b in range(self.B):
                    for hk in range(self.H_k):
                        cand_p = torch.cat((self.tree_prio[b, hk, c_l], self.tree_prio[b, hk, c_r]), dim=0)
                        chosen, is_prom = self._select_k_serial_cpu(cand_p, self.K_tot)
                        cand_k = torch.cat((self.tree_k[b, hk, c_l, : self.K_tot], self.tree_k[b, hk, c_r, : self.K_tot]), dim=0).float()
                        if self.K_tot > 0:
                            self.tree_prio[b, hk, par_slot].copy_(cand_p[chosen])
                            self.tree_k[b, hk, par_slot, : self.K_tot].copy_(cand_k[chosen])
                        dem = [mm for mm in range(2 * self.K_tot) if not is_prom[mm]]
                        rsum_k = self.tree_res_k_sum[b, hk, c_l] + self.tree_res_k_sum[b, hk, c_r] + (cand_k[dem].sum(dim=0) if dem else 0.0)
                        self.tree_res_k_sum[b, hk, par_slot].copy_(rsum_k)
                        self.tree_k[b, hk, par_slot, self.K_tot].copy_(rsum_k * inv_nl)
                        for r in range(he_per_hk):
                            he = hk * he_per_hk + r
                            cand_v = torch.cat((self.tree_v[b, he, c_l, : self.K_tot], self.tree_v[b, he, c_r, : self.K_tot]), dim=0).float()
                            if self.K_tot > 0:
                                self.tree_v[b, he, par_slot, : self.K_tot].copy_(cand_v[chosen])
                            rsum_v = self.tree_res_v_sum[b, he, c_l] + self.tree_res_v_sum[b, he, c_r] + (cand_v[dem].sum(dim=0) if dem else 0.0)
                            self.tree_res_v_sum[b, he, par_slot].copy_(rsum_v)
                            self.tree_v[b, he, par_slot, self.K_tot].copy_(rsum_v * inv_nl)
                            self.tree_kv_safe[b, he, par_slot] = (
                                int(self.tree_kv_safe[b, he, c_l].item()) & int(self.tree_kv_safe[b, he, c_r].item())
                            )

        # O(log T) attention scoring
        n_sk = min(self.S, max(0, m - self.W))
        n_pg = max(0, m - (self.W + self.S)) // self.P
        rem_end = n_sk + self.P * n_pg

        for b in range(self.B):
            for hq in range(self.H_q):
                hk = hq // rep_qk
                he = hq // (self.H_q // self.H_eff)
                qv = q_t[b, hq].float()
                row_ok = bool(torch.isfinite(qv).all().item())
                q_raw = torch.where(torch.isfinite(qv), qv, torch.zeros_like(qv))
                scores: list[float] = []
                mults: list[float] = []
                vals: list[torch.Tensor] = []

                for sk in range(n_sk):
                    if self.sink_k is None or self.sink_v is None or self.sink_kv_safe is None:
                        raise RuntimeError("Missing sink buffers when n_sk > 0")
                    if int(self.sink_kv_safe[b, he, sk].item()) == 0:
                        row_ok = False
                    sc = float((q_raw * self.sink_k[b, hk, sk].float()).sum().item()) * scale
                    if not math.isfinite(sc):
                        row_ok = False
                    scores.append(sc)
                    mults.append(1.0)
                    vals.append(self.sink_v[b, he, sk].float())

                for j in range(rem_end, pos + 1):
                    rj = j % self.ring_cap
                    if int(self.ring_kv_safe[b, he, rj].item()) == 0:
                        row_ok = False
                    sc = float((q_raw * self.ring_k[b, hk, rj].float()).sum().item()) * scale
                    if not math.isfinite(sc):
                        row_ok = False
                    scores.append(sc)
                    mults.append(1.0)
                    vals.append(self.ring_v[b, he, rj].float())

                n_cur = n_pg
                for l in range(self.max_levels):
                    if n_cur <= 0:
                        break
                    w = self.P << l
                    off_l = self.level_offs[l]
                    older = max(0, n_cur - 2) // 2
                    keep = n_cur - 2 * older
                    n_res = w - self.K_tot
                    bh_l = float(self.dyadic_beta[hq, l].item())
                    oh_l = float(self.dyadic_bias[hq, l].item())
                    for kk in range(keep):
                        slot = off_l + (2 * older + kk)
                        ns = int(self.tree_kv_safe[b, he, slot].item())
                        for gi in range(self.g_node):
                            is_res = (gi == self.K_tot)
                            if ns == 0:
                                row_ok = False
                            sc = float((q_raw * self.tree_k[b, hk, slot, gi].float()).sum().item()) * scale
                            if not math.isfinite(sc):
                                row_ok = False
                                sc = 0.0
                            if is_res and n_res > 1:
                                if (not math.isfinite(bh_l)) or (not math.isfinite(oh_l)):
                                    row_ok = False
                                else:
                                    sc = bh_l * sc + oh_l
                                    if not math.isfinite(sc):
                                        row_ok = False
                            scores.append(sc)
                            mults.append(float(n_res) if is_res else 1.0)
                            vals.append(self.tree_v[b, he, slot, gi].float())
                    n_cur = older

                if row_ok and scores:
                    m_max = max(scores)
                    if math.isfinite(m_max):
                        ws = [mt * math.exp(sc - m_max) for sc, mt in zip(scores, mults)]
                        z_tot = sum(ws)
                        if math.isfinite(z_tot) and z_tot > 0.0:
                            o_vec = torch.zeros((self.D_v,), device=self.device, dtype=torch.float32)
                            for w_i, v_i in zip(ws, vals):
                                o_vec.add_(v_i, alpha=w_i)
                            o_vec.div_(z_tot)
                            o_cast = o_vec.to(dtype=self.dtype)
                            if bool(torch.isfinite(o_vec).all().item()) and bool(torch.isfinite(o_cast).all().item()):
                                self.y_out[b, hq].copy_(o_cast)
                                continue
                self.y_out[b, hq].fill_(float("nan"))
        return self.y_out

    @torch.no_grad()
    def step_token(
        self,
        q_t: torch.Tensor,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        *,
        gate_t: torch.Tensor | None = None,
        return_view: bool = False,
    ) -> torch.Tensor:
        """Execute ONE `O(log T)` carry-chain decode step (thread-safe, cross-stream ordered, `CUDAGraph`-replayable).

        Returns an independent cloned tensor by default (`return_view=False`) so subsequent calls never silently
        overwrite previously returned outputs; pass `return_view=True` for opt-in zero-copy access to `self.y_out`.
        """
        if tuple(q_t.shape) != (self.B, self.H_q, self.D_k):
            raise ValueError(f"q_t shape mismatch: expected {(self.B, self.H_q, self.D_k)}, got {tuple(q_t.shape)}")
        if tuple(k_t.shape) != (self.B, self.H_k, self.D_k):
            raise ValueError(f"k_t shape mismatch: expected {(self.B, self.H_k, self.D_k)}, got {tuple(k_t.shape)}")
        if tuple(v_t.shape) != (self.B, self.H_v, self.D_v):
            raise ValueError(f"v_t shape mismatch: expected {(self.B, self.H_v, self.D_v)}, got {tuple(v_t.shape)}")
        if gate_t is not None and tuple(gate_t.shape) != (self.B, self.H_q, self.D_v):
            raise ValueError(f"gate_t shape mismatch: expected {(self.B, self.H_q, self.D_v)}, got {tuple(gate_t.shape)}")
        with self._replay_lock:
            if self._cur_pos >= self.max_seq:
                raise IndexError(f"DyadicDecodeCacheV73 exhausted at position {self._cur_pos} (max_seq={self.max_seq})")
            pos = self._cur_pos
            if self.device.type == "cuda":
                if self._ext is None:
                    raise RuntimeError("CUDA DyadicDecodeCacheV73 requires compiled CUDA extension")
                self._sync_cross_stream_before_locked()
                if self._graph is not None:
                    self.verify_captured_storage()
                self.static_q.copy_(q_t.to(device=self.device, dtype=self.dtype))
                self.static_k.copy_(k_t.to(device=self.device, dtype=self.dtype))
                self.static_v.copy_(v_t.to(device=self.device, dtype=self.dtype))
                self.step_pos_dev.fill_(int(pos))
                if self._graph is not None:
                    self._graph.replay()
                else:
                    self._launch_cuda_once()
                out = self.y_out
            else:
                out = self._step_cpu_ref(
                    q_t.to(device=self.device, dtype=self.dtype),
                    k_t.to(device=self.device, dtype=self.dtype),
                    v_t.to(device=self.device, dtype=self.dtype),
                    pos,
                )
            self._cur_pos += 1
            if gate_t is not None:
                res = _apply_safe_output_gate(out, gate_t)
            else:
                res = out if return_view else out.clone()
            # R2-B10: Record stream completion event AFTER reading `self.y_out` (clone/gate) so cross-stream
            # consumers cannot race with the next step's overwrite of `self.y_out`!
            if self.device.type == "cuda":
                self._record_stream_event_locked()
            return res


# ============================================================================
# SECTION 6: Reversible, Idempotent, Thread-Safe, Weakref GC-Clean Model Hooks
# ============================================================================

_V73D_HOOK_LOCK = threading.RLock()
_V73D_HOOK_STATE: weakref.WeakKeyDictionary[nn.Module, dict[str, Any]] = weakref.WeakKeyDictionary()


def _restore_hook_refs(mod_refs: list[weakref.ReferenceType[nn.Module]]) -> None:
    """Restore any still-alive hooked submodules when their owning container is GC'd or rollback triggers."""
    with _V73D_HOOK_LOCK:
        for wr in mod_refs:
            mod = wr()
            if mod is None:
                continue
            meta = mod.__dict__.get("_v73d_dyadic_hooks")
            if not isinstance(meta, dict):
                continue
            cur_fwd = mod.__dict__.get("forward")
            if getattr(cur_fwd, "__func__", None) is not meta.get("wrapper_fn"):
                continue
            mod.__dict__.pop("_v73d_dyadic_hooks", None)
            if meta["had_dict"]:
                mod.__dict__["forward"] = meta["prev_in_dict"]
            else:
                mod.__dict__.pop("forward", None)


def enable_chord_v73_dyadic_flash(model: nn.Module) -> dict[str, int]:
    """Attach fused `O(T log T)` Dyadic Flash CUDA hooks to `SubquadraticDyadicGroupedPagedAttention` modules."""
    with _V73D_HOOK_LOCK:
        existing = _V73D_HOOK_STATE.get(model)
        if existing is not None:
            return dict(existing["counts"])

        dyadic_cls = _collect_sibling_classes("subquadratic_grouped_paged_v73", "SubquadraticDyadicGroupedPagedAttention")
        mod_refs: list[weakref.ReferenceType[nn.Module]] = []
        counts = {"dyadic_flash": 0}

        # Transactional preflight: check no target submodule is already hooked before mutating ANY module!
        targets: list[nn.Module] = []
        for sub in model.modules():
            if "_v73d_dyadic_hooks" in sub.__dict__:
                raise RuntimeError(f"Submodule {type(sub).__name__} already has active v7.3 dyadic flash hooks")
            if isinstance(sub, dyadic_cls):
                targets.append(sub)

        try:
            for sub in targets:
                had_dict = "forward" in sub.__dict__
                prev_in_dict = sub.__dict__.get("forward") if had_dict else None

                def _make_wrapper(orig_had: bool, orig_fn: Any) -> Any:
                    def _dyadic_flash_fwd(
                        self_m: Any,
                        q: torch.Tensor,
                        k: torch.Tensor,
                        v: torch.Tensor,
                        *,
                        doc_ids: torch.Tensor | None = None,
                        seg_ids: torch.Tensor | None = None,
                        need_cert: bool = False,
                        page_open_tol: float | None = None,
                        sync_diagnostics: bool = False,
                    ) -> Any:
                        if (
                            need_cert
                            or seg_ids is not None
                            or page_open_tol is not None
                            or sync_diagnostics
                            or (not _can_dispatch_v73d_cuda(q, k, v, self_m.cfg))
                        ):
                            if orig_had and orig_fn is not None:
                                return orig_fn(
                                    q, k, v,
                                    doc_ids=doc_ids, seg_ids=seg_ids, need_cert=need_cert,
                                    page_open_tol=page_open_tol, sync_diagnostics=sync_diagnostics,
                                )
                            return type(self_m).forward(
                                self_m, q, k, v,
                                doc_ids=doc_ids, seg_ids=seg_ids, need_cert=need_cert,
                                page_open_tol=page_open_tol, sync_diagnostics=sync_diagnostics,
                            )
                        sq_m = _import_sibling("subquadratic_grouped_paged_v73")
                        layout = sq_m.dyadic_tree_layout(int(q.size(1)), self_m.cfg)
                        y = v73d_dyadic_flash_attention(
                            q, k, v,
                            dyadic_beta=self_m.dyadic_beta,
                            dyadic_bias=self_m.dyadic_bias,
                            dir_bank=self_m.dir_bank,
                            doc_ids=doc_ids,
                            cfg=self_m.cfg,
                            use_cuda_kernel=True,
                        )
                        # N3: Return full compatible diagnostics keys matching SubquadraticDyadicGroupedPagedAttention!
                        return y, {
                            "mode": "subquadratic_dyadic",
                            "routing_mode": str(self_m.cfg.routing_mode),
                            "beam_width": int(self_m.cfg.beam_width),
                            "n_levels": int(layout.n_levels),
                            "total_slots": int(layout.total_slots),
                            "opened_pages": 0,
                            "k_total": int(self_m.cfg.k_total),
                            "backend": "dyadic_flash_cuda",
                        }

                    return _dyadic_flash_fwd

                wrapper_fn = _make_wrapper(had_dict, prev_in_dict)
                mod_refs.append(weakref.ref(sub))
                sub.__dict__["_v73d_dyadic_hooks"] = {
                    "had_dict": bool(had_dict),
                    "prev_in_dict": prev_in_dict,
                    "wrapper_fn": wrapper_fn,
                }
                sub.__dict__["forward"] = types.MethodType(wrapper_fn, sub)
                counts["dyadic_flash"] += 1

            fin = weakref.finalize(model, _restore_hook_refs, mod_refs)
            _V73D_HOOK_STATE[model] = {"mod_refs": mod_refs, "counts": counts, "finalizer": fin}
        except Exception:
            _restore_hook_refs(mod_refs)
            raise
        return dict(counts)


def disable_chord_v73_dyadic_flash(model: nn.Module) -> bool:
    """Cleanly restore all patched `SubquadraticDyadicGroupedPagedAttention` modules."""
    with _V73D_HOOK_LOCK:
        rec = _V73D_HOOK_STATE.get(model)
        if rec is None:
            return False
        for wr in rec["mod_refs"]:
            mod = wr()
            if mod is None:
                continue
            meta = mod.__dict__.get("_v73d_dyadic_hooks")
            if not isinstance(meta, dict):
                continue
            cur_fwd = mod.__dict__.get("forward")
            if getattr(cur_fwd, "__func__", None) is not meta.get("wrapper_fn"):
                raise RuntimeError(f"Cannot disable dyadic flash hook on {type(mod).__name__}: forward wrapped externally")
        fin = rec.get("finalizer")
        if fin is not None:
            fin.detach()
        for wr in rec["mod_refs"]:
            mod = wr()
            if mod is None:
                continue
            meta = mod.__dict__.pop("_v73d_dyadic_hooks", None)
            if isinstance(meta, dict):
                if meta["had_dict"]:
                    mod.__dict__["forward"] = meta["prev_in_dict"]
                else:
                    mod.__dict__.pop("forward", None)
        _V73D_HOOK_STATE.pop(model, None)
        return True


# ============================================================================
# SECTION 7: Live L4 Benchmark Harness (Dyadic Flash vs PyTorch SDPA / FA2)
# ============================================================================

@torch.no_grad()
def benchmark_dyadic_flash_vs_sdpa(
    seq_lens: tuple[int, ...] = (1024, 4096, 8192, 16384, 32768),
    *,
    batch_size: int = 1,
    h_q: int = 8,
    h_kv: int = 2,
    head_dim: int = 256,
    warmup: int = 3,
    iters: int = 10,
) -> dict[str, Any]:
    """Head-to-head CUDA benchmark: Fused `sm_89` BF16 `mma.sync` Dyadic Flash (`K=9` & `K=1`) vs PyTorch SDPA/FA2.

    Reports BOTH apples-to-apples end-to-end `[B, T, H, D]` timings AND pre-transposed `[B, H, T, D]`
    kernel-only timings, plus active SDPA backend capability flags (`N2`).
    """
    if not torch.cuda.is_available():
        return {"skipped": True, "reason": "No CUDA device available"}
    sq = _import_sibling("subquadratic_grouped_paged_v73")
    dev = torch.device("cuda")
    ext = build_v73d_cuda_extension(strict=True)
    cfg_k9 = sq.SubquadraticDyadicConfig(sink_tokens=4, window_size=256, page_size=16, num_dir_inv=4, num_dir_full=4, use_centered_outlier=True)
    cfg_k1 = sq.SubquadraticDyadicConfig(sink_tokens=4, window_size=256, page_size=16, num_dir_inv=0, num_dir_full=0, use_centered_outlier=True)
    sdpa_flags = {
        "flash_sdp_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
        "mem_efficient_sdp_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        "math_sdp_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
    }
    rows: list[dict[str, Any]] = []
    for t_len in seq_lens:
        q = torch.randn(batch_size, t_len, h_q, head_dim, device=dev, dtype=torch.bfloat16)
        k = torch.randn(batch_size, t_len, h_kv, head_dim, device=dev, dtype=torch.bfloat16)
        v = torch.randn(batch_size, t_len, h_kv, head_dim, device=dev, dtype=torch.bfloat16)
        db9 = sq._default_direction_bank(h_kv, head_dim, cfg_k9, device=dev, dtype=torch.float64)
        beta = torch.ones((h_q, cfg_k9.max_levels), device=dev, dtype=torch.float32)
        bias = torch.zeros((h_q, cfg_k9.max_levels), device=dev, dtype=torch.float32)
        seg_s = torch.zeros((batch_size, t_len), device=dev, dtype=torch.int32)
        seg_e = torch.full((batch_size, t_len), t_len, device=dev, dtype=torch.int32)
        lay9 = sq.dyadic_tree_layout(t_len, cfg_k9)
        lay1 = sq.dyadic_tree_layout(t_len, cfg_k1)

        def _time_fn(fn: Any) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                fn()
            ev1.record()
            torch.cuda.synchronize(dev)
            return float(ev0.elapsed_time(ev1)) / float(iters)

        # Apples-to-apples end-to-end `[B, T, H, D] -> [B, T, H, D]` timings (including layout transpose!)
        ms_k9_e2e = _time_fn(lambda: v73d_dyadic_flash_attention(q, k, v, dyadic_beta=beta, dyadic_bias=bias, dir_bank=db9, cfg=cfg_k9))
        ms_k1_e2e = _time_fn(lambda: v73d_dyadic_flash_attention(q, k, v, dyadic_beta=beta, dyadic_bias=bias, dir_bank=None, cfg=cfg_k1))

        def _sdpa_e2e() -> torch.Tensor:
            q_p = q.permute(0, 2, 1, 3)
            k_p = k.permute(0, 2, 1, 3)
            v_p = v.permute(0, 2, 1, 3)
            try:
                y_p = torch.nn.functional.scaled_dot_product_attention(q_p, k_p, v_p, is_causal=True, enable_gqa=(h_q != h_kv))
            except TypeError:
                y_p = torch.nn.functional.scaled_dot_product_attention(
                    q_p.contiguous(),
                    k_p.repeat_interleave(h_q // h_kv, dim=1).contiguous(),
                    v_p.repeat_interleave(h_q // h_kv, dim=1).contiguous(),
                    is_causal=True,
                )
            return y_p.permute(0, 2, 1, 3).contiguous()

        ms_sdpa_e2e = _time_fn(_sdpa_e2e)

        # Pre-transposed `[B, H, T, D]` kernel-only timings (zero layout transpose overhead on either side!)
        qt = q.permute(0, 2, 1, 3).contiguous()
        kt_raw = k.permute(0, 2, 1, 3).contiguous()
        vt_raw = v.permute(0, 2, 1, 3).contiguous()
        kt_rep = kt_raw.repeat_interleave(h_q // h_kv, dim=1).contiguous()
        vt_rep = vt_raw.repeat_interleave(h_q // h_kv, dim=1).contiguous()

        def _dyadic_kern(cfg_x: Any, lay_x: Any, db_x: torch.Tensor | None) -> torch.Tensor:
            nk, nv, _cl, _nval, _ns, _lc, _rc, nks = ext.v73d_dyadic_tree_build(
                kt_raw, vt_raw, seg_s, seg_e, db_x,
                int(cfg_x.sink_tokens), int(cfg_x.window_size), int(cfg_x.page_size),
                int(cfg_x.k_out), int(cfg_x.k_dir), int(cfg_x.num_dir_inv),
                int(cfg_x.rotary_dim) if int(cfg_x.num_dir_inv) > 0 else 0,
                list(lay_x.level_widths), list(lay_x.level_caps), [int(o) for o in lay_x.level_offsets],
                int(lay_x.total_slots),
            )
            y_o, _ = ext.v73d_dyadic_flash_fwd(
                qt, kt_raw, vt_raw, nk, nv, nks, beta, bias, seg_s,
                int(cfg_x.sink_tokens), int(cfg_x.window_size), int(cfg_x.page_size),
                int(cfg_x.k_total), int(lay_x.n_levels),
            )
            return y_o

        ms_k9_kern = _time_fn(lambda: _dyadic_kern(cfg_k9, lay9, db9))
        ms_k1_kern = _time_fn(lambda: _dyadic_kern(cfg_k1, lay1, None))
        ms_sdpa_kern = _time_fn(lambda: torch.nn.functional.scaled_dot_product_attention(qt, kt_rep, vt_rep, is_causal=True))
        rows.append({
            "T": int(t_len),
            "dyadic_k9_ms": ms_k9_e2e,
            "dyadic_k1_ms": ms_k1_e2e,
            "sdpa_fa2_ms": ms_sdpa_e2e,
            "dyadic_k9_kernel_ms": ms_k9_kern,
            "dyadic_k1_kernel_ms": ms_k1_kern,
            "sdpa_fa2_kernel_ms": ms_sdpa_kern,
            "speedup_k9_vs_sdpa": ms_sdpa_e2e / max(ms_k9_e2e, 1e-9),
            "speedup_k1_vs_sdpa": ms_sdpa_e2e / max(ms_k1_e2e, 1e-9),
            "speedup_k9_kernel_vs_sdpa": ms_sdpa_kern / max(ms_k9_kern, 1e-9),
            "speedup_k1_kernel_vs_sdpa": ms_sdpa_kern / max(ms_k1_kern, 1e-9),
        })
    return {"skipped": False, "device": torch.cuda.get_device_name(dev), "sdpa_backends": sdpa_flags, "results": rows}


# ============================================================================
# SECTION 8: Comprehensive Offline + CPU Parity + Fake CUDA + Live CUDA Tests
# ============================================================================

def _require(cond: bool, msg: str) -> None:
    """Explicit runtime gate check (N5: immune to `python -O` assert stripping)."""
    if not cond:
        raise RuntimeError(msg)


def _walk_tensors(obj: Any) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            out.extend(_walk_tensors(x))
    elif isinstance(obj, dict):
        for x in obj.values():
            out.extend(_walk_tensors(x))
    return out


class _PurityTrap(torch.utils._python_dispatch.TorchDispatchMode):
    """#666 zero-sync / zero-bool-index / zero-cross-device / zero-quadratic-alloc dispatch trap (`B11`)."""

    _FORBIDDEN_SCHEMAS = frozenset({
        "aten::_local_scalar_dense",
        "aten::_linalg_check_errors",
        "aten::nonzero",
        "aten::_unique",
        "aten::_unique2",
        "aten::unique_consecutive",
        "aten::linalg_svd",
        "aten::svd",
        "aten::linalg_qr",
        "aten::geqrf",
        "aten::lift_fresh",
        "aten::item",
    })
    _INDEX_SCHEMAS = frozenset({
        "aten::index",
        "aten::index_put",
        "aten::index_put_",
        "aten::masked_select",
    })
    _VIEW_SCHEMAS = frozenset({
        "aten::expand",
        "aten::view",
        "aten::reshape",
        "aten::_reshape_alias",
        "aten::permute",
        "aten::transpose",
        "aten::slice",
        "aten::select",
        "aten::as_strided",
        "aten::t",
        "aten::unsqueeze",
        "aten::squeeze",
        "aten::alias",
        "aten::_unsafe_view",
    })

    def __init__(self, quad_thresh: int) -> None:
        self.quad_thresh = int(quad_thresh)
        self.forbidden: list[str] = []
        self.cross_device: list[str] = []
        self.quad_allocs: list[tuple[str, tuple[int, ...], int]] = []
        self._orig_numpy: Any = None
        self._orig_tolist: Any = None

    def __enter__(self) -> _PurityTrap:
        super().__enter__()
        trap_self = self
        self._orig_numpy = torch.Tensor.numpy
        self._orig_tolist = torch.Tensor.tolist

        def _trapped_numpy(t_self: torch.Tensor, *a: Any, **kw: Any) -> Any:
            trap_self.forbidden.append("Tensor.numpy")
            return trap_self._orig_numpy(t_self, *a, **kw)

        def _trapped_tolist(t_self: torch.Tensor, *a: Any, **kw: Any) -> Any:
            trap_self.forbidden.append("Tensor.tolist")
            return trap_self._orig_tolist(t_self, *a, **kw)

        torch.Tensor.numpy = _trapped_numpy  # type: ignore[method-assign]
        torch.Tensor.tolist = _trapped_tolist  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        if self._orig_numpy is not None:
            torch.Tensor.numpy = self._orig_numpy  # type: ignore[method-assign]
            self._orig_numpy = None
        if self._orig_tolist is not None:
            torch.Tensor.tolist = self._orig_tolist  # type: ignore[method-assign]
            self._orig_tolist = None
        return super().__exit__(exc_type, exc_val, exc_tb)

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kw = kwargs or {}
        sch = getattr(getattr(func, "_schema", None), "name", str(func))
        if sch in self._FORBIDDEN_SCHEMAS:
            self.forbidden.append(sch)
        in_all = _walk_tensors((args, kw))
        if sch in self._INDEX_SCHEMAS:
            for t_in in in_all:
                if t_in.dtype == torch.bool:
                    self.forbidden.append(f"{sch}[bool]")
                    break
        if sch in ("aten::_to_copy", "aten::copy_"):
            in_ts = _walk_tensors(args)
            dst_dev = kw.get("device")
            if sch == "aten::copy_" and len(in_ts) >= 2:
                if in_ts[0].device != in_ts[1].device:
                    self.cross_device.append(f"{sch}({in_ts[1].device}->{in_ts[0].device})")
            elif sch == "aten::_to_copy" and in_ts and dst_dev is not None:
                d_full = torch.device(dst_dev)
                if in_ts[0].device != d_full:
                    self.cross_device.append(f"{sch}({in_ts[0].device}->{d_full})")

        in_storages: set[int] = set()
        in_storage_cdatas: set[int] = set()
        for t_in in in_all:
            try:
                st_in = t_in.untyped_storage()
                in_storage_cdatas.add(int(st_in._cdata))
                st_ptr_in = int(st_in.data_ptr())
                if st_ptr_in != 0:
                    in_storages.add(st_ptr_in)
            except Exception:
                pass

        res = func(*args, **kw)
        if sch not in self._VIEW_SCHEMAS:
            for t_o in _walk_tensors(res):
                try:
                    st_o = t_o.untyped_storage()
                    st_ptr = int(st_o.data_ptr())
                    if (st_ptr != 0 and st_ptr in in_storages) or (int(st_o._cdata) in in_storage_cdatas):
                        continue
                    backing_elems = int(st_o.nbytes()) // max(1, int(t_o.element_size()))
                except Exception:
                    backing_elems = int(t_o.numel())
                if backing_elems >= self.quad_thresh:
                    self.quad_allocs.append((sch, tuple(int(s) for s in t_o.shape), backing_elems))
        return res


def _self_test_cpu_parity_and_purity() -> dict[str, Any]:
    """Verify exact CPU parity against cleared `subquadratic_grouped_paged_v73.py` (`d4425bed...`),
    `O(log T)` carry-chain decode parity, `B3`/`B6`/`B7`/`B9`/`B10`/`N1`/`N3` regressions,
    strict `_PurityTrap`, and simulated-CUDA `FakeTensorMode` fused dispatch trace!"""
    torch.manual_seed(7373)
    sq = _import_sibling("subquadratic_grouped_paged_v73")

    # 1. Exact prefill vs O(log T) carry-chain decode parity across K=9 (Arm C) AND K=1 (Arm A) + GQA!
    max_dec_err_k9 = 0.0
    max_dec_err_k1 = 0.0
    closures_k9 = 0
    for arm_nm, cfg_a in (
        ("ArmC_K9", sq.SubquadraticDyadicConfig(sink_tokens=2, window_size=8, page_size=12, num_dir_inv=4, num_dir_full=4, use_centered_outlier=True, rotary_dim=8)),
        ("ArmA_K1", sq.SubquadraticDyadicConfig(sink_tokens=2, window_size=8, page_size=8, num_dir_inv=0, num_dir_full=0, use_centered_outlier=True, rotary_dim=8)),
    ):
        bsz, seqlen, h_q, h_k, h_v, d_k, d_v = 2, 74, 6, 2, 3, 16, 16
        q = torch.randn(bsz, seqlen, h_q, d_k, dtype=torch.float32)
        k = torch.randn(bsz, seqlen, h_k, d_k, dtype=torch.float32)
        v = torch.randn(bsz, seqlen, h_v, d_v, dtype=torch.float32)
        beta = 1.0 + 0.1 * torch.randn(h_q, cfg_a.max_levels, dtype=torch.float32)
        bias = 0.05 * torch.randn(h_q, cfg_a.max_levels, dtype=torch.float32)
        db = (
            sq._default_direction_bank(h_k, d_k, cfg_a, dtype=torch.float64)
            if cfg_a.k_dir > 0
            else torch.empty((h_k, 0, d_k), dtype=torch.float64)
        )

        y_prefill = v73d_dyadic_flash_attention(
            q, k, v, dyadic_beta=beta, dyadic_bias=bias, dir_bank=db, cfg=cfg_a, use_cuda_kernel=False
        )
        y_ref, _ = sq.subquadratic_dyadic_attention(
            q, k, v, dyadic_beta=beta, dyadic_bias=bias, dir_bank=db, cfg=cfg_a, need_cert=False
        )
        _require(torch.equal(y_prefill, y_ref), f"{arm_nm}: wrapper diverged from cleared reference!")

        dec = DyadicDecodeCacheV73(
            batch_size=bsz, num_q_heads=h_q, num_k_heads=h_k, num_v_heads=h_v,
            head_dim=d_k, value_dim=d_v, max_seq=seqlen + 4, cfg=cfg_a,
            dir_bank=db, dyadic_beta=beta, dyadic_bias=bias, device="cpu", dtype=torch.float32,
        )
        # B10: Do NOT manually .clone() here — verify step_token() returns independent cloned outputs by default!
        ys_dec = [dec.step_token(q[:, t], k[:, t], v[:, t]) for t in range(seqlen)]
        y_dec = torch.stack(ys_dec, dim=1)
        err = float((y_dec - y_prefill).abs().max().item())
        _require(err <= 1e-5, f"{arm_nm}: carry-chain decode vs prefill mismatch: {err}")
        n_pages_built = max(0, seqlen - cfg_a.window_size - cfg_a.sink_tokens) // cfg_a.page_size
        _require(
            dec._closures_count <= 2 * n_pages_built,
            f"{arm_nm}: carry-chain closures {dec._closures_count} > 2 * {n_pages_built}",
        )
        if arm_nm == "ArmC_K9":
            max_dec_err_k9 = err
            closures_k9 = dec._closures_count
        else:
            max_dec_err_k1 = err

        # B10: Mid-document capture_cuda_graph must refuse without explicit reset_before_capture=True!
        mid_rejected = False
        try:
            dec.capture_cuda_graph(warmup=1)
        except RuntimeError:
            mid_rejected = True
        _require(mid_rejected, f"{arm_nm}: mid-document capture_cuda_graph() failed to reject!")

        dec.reset_cache()
        y0_again = dec.step_token(q[:, 0], k[:, 0], v[:, 0])
        _require(torch.equal(y0_again, ys_dec[0]), f"{arm_nm}: reset_cache() did not reproduce bit-identical step 0!")
        # B10: Verify opt-in return_view=True aliases self.y_out while default does not!
        y1_view = dec.step_token(q[:, 1], k[:, 1], v[:, 1], return_view=True)
        _require(y1_view.data_ptr() == dec.y_out.data_ptr(), f"{arm_nm}: return_view=True did not alias y_out")
        _require(y0_again.data_ptr() != dec.y_out.data_ptr(), f"{arm_nm}: default step_token() aliased y_out")

    # 2. B3 exact adjacent-pair FP64 cancellation & FP64 dir_bank tie-breaking parity!
    cfg_b3 = sq.SubquadraticDyadicConfig(sink_tokens=0, window_size=2, page_size=4, num_dir_inv=0, num_dir_full=1, use_centered_outlier=True, rotary_dim=0)
    k_b3 = torch.zeros((1, 8, 1, 4), dtype=torch.float32)
    # A = 2^27 cancellation along D_k=4 + FP64 directional bank distinguishing 1.0 + 1e-12 vs 1.0
    k_b3[0, 0, 0] = torch.tensor([1.0, 2.0 ** 27, -(2.0 ** 27), 0.5])
    k_b3[0, 1, 0] = torch.tensor([1.0, 2.0 ** 27, -(2.0 ** 27), 0.25])
    k_b3[0, 2, 0] = torch.tensor([1.0, -(2.0 ** 27), 2.0 ** 27, 0.75])
    k_b3[0, 3, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    k_b3[0, 4:, 0] = torch.randn(4, 4)
    q_b3 = torch.randn(1, 8, 1, 4)
    v_b3 = torch.arange(32, dtype=torch.float32).view(1, 8, 1, 4)
    db_b3 = torch.tensor([[[1.0, 1.0 + 1e-12, 1.0, 1.0 - 1e-12]]], dtype=torch.float64)
    y_b3_ref, _ = sq.subquadratic_dyadic_attention(
        q_b3, k_b3, v_b3,
        dyadic_beta=torch.ones(1, cfg_b3.max_levels),
        dyadic_bias=torch.zeros(1, cfg_b3.max_levels),
        dir_bank=db_b3, cfg=cfg_b3, need_cert=False,
    )
    dec_b3 = DyadicDecodeCacheV73(
        batch_size=1, num_q_heads=1, num_k_heads=1, head_dim=4, max_seq=8, cfg=cfg_b3, dir_bank=db_b3
    )
    _require(dec_b3.dir_bank is not None and dec_b3.dir_bank.dtype == torch.float64, "B3: dir_bank downcast from float64!")
    y_b3_dec = torch.stack([dec_b3.step_token(q_b3[:, t], k_b3[:, t], v_b3[:, t]) for t in range(8)], dim=1)
    _require(float((y_b3_dec - y_b3_ref).abs().max().item()) <= 1e-5, "B3: FP64 tree-sum / dir_bank parity failed!")

    # 3. B6 & B7 validation checks (beam_dyadic reject, insufficient max_levels reject, rotary_dim rule, calib width, 0*NaN gate)
    for bad_cfg, bad_max_seq, label in (
        (sq.SubquadraticDyadicConfig(sink_tokens=0, window_size=2, page_size=4, num_dir_inv=0, num_dir_full=0, routing_mode="beam_dyadic"), 16, "beam_dyadic"),
        (sq.SubquadraticDyadicConfig(sink_tokens=0, window_size=1, page_size=2, num_dir_inv=0, num_dir_full=0, max_levels=1), 9, "insufficient_max_levels"),
    ):
        rejected = False
        try:
            DyadicDecodeCacheV73(batch_size=1, num_q_heads=2, num_k_heads=1, head_dim=8, max_seq=bad_max_seq, cfg=bad_cfg)
        except ValueError:
            rejected = True
        _require(rejected, f"B6: DyadicDecodeCacheV73 failed to reject {label}!")

    # B7: rotary_dim >= d_k allowed when num_dir_inv == 0, rejected when num_dir_inv > 0
    cfg_r_ok = sq.SubquadraticDyadicConfig(sink_tokens=0, window_size=4, page_size=4, num_dir_inv=0, num_dir_full=1, rotary_dim=64)
    y_r_ok = v73d_dyadic_flash_attention(torch.randn(1, 12, 2, 8), torch.randn(1, 12, 1, 8), torch.randn(1, 12, 1, 8), cfg=cfg_r_ok, use_cuda_kernel=False)
    _require(bool(torch.isfinite(y_r_ok).all().item()), "B7: rotary_dim >= d_k with num_dir_inv=0 failed!")
    cfg_r_bad = sq.SubquadraticDyadicConfig(sink_tokens=0, window_size=4, page_size=4, num_dir_inv=1, num_dir_full=0, rotary_dim=8)
    r_bad_ok = False
    try:
        v73d_dyadic_flash_attention(torch.randn(1, 12, 2, 8), torch.randn(1, 12, 1, 8), torch.randn(1, 12, 1, 8), cfg=cfg_r_bad, use_cuda_kernel=False)
    except ValueError:
        r_bad_ok = True
    _require(r_bad_ok, "B7: num_dir_inv>0 with rotary_dim>=d_k failed to reject!")

    # B7: calibration width < cfg.max_levels rejected; single-arg width > max_levels matched cleanly
    cal_short_rej = False
    try:
        v73d_dyadic_flash_attention(
            torch.randn(1, 8, 2, 8), torch.randn(1, 8, 1, 8), torch.randn(1, 8, 1, 8),
            dyadic_beta=torch.ones(2, 2), cfg=cfg_r_ok, use_cuda_kernel=False,
        )
    except ValueError:
        cal_short_rej = True
    _require(cal_short_rej, "B7: dyadic_beta width < cfg.max_levels failed to reject!")
    _ = v73d_dyadic_flash_attention(
        torch.randn(1, 8, 2, 8), torch.randn(1, 8, 1, 8), torch.randn(1, 8, 1, 8),
        dyadic_beta=torch.ones(2, cfg_r_ok.max_levels + 4), cfg=cfg_r_ok, use_cuda_kernel=False,
    )

    # B7: Optional gate `0 * NaN` isolation (gate=-1000 -> sigmoid=0 MUST NOT turn NaN output into 0.0!)
    q_gn = torch.randn(1, 6, 2, 8)
    k_gn = torch.randn(1, 6, 1, 8)
    v_gn = torch.randn(1, 6, 1, 8)
    v_gn[0, 2, 0, 0] = float("nan")
    gate_zero = torch.full((1, 6, 2, 8), -1000.0, requires_grad=True)
    y_gn = v73d_dyadic_flash_attention(q_gn, k_gn, v_gn, cfg=cfg_r_ok, gate=gate_zero, use_cuda_kernel=False)
    _require(bool(torch.isnan(y_gn[0, 2:]).all().item()), "B7: sigmoid(-1000) masked NaN output to 0.0!")
    _require(bool(torch.isfinite(y_gn[0, :2]).all().item()), "B7: gate NaN leaked backwards!")
    y_gn[0, :2].sum().backward()
    _require(gate_zero.grad is not None and bool(torch.isfinite(gate_zero.grad).all().item()), "B7: gate grad nonfinite!")
    # R2-B7: NaN inside `gate` on an unused row must NOT leak `0 * d(sigmoid(NaN))` into shared dK/dV/dQ!
    q_gn2 = torch.randn(1, 6, 2, 8, requires_grad=True)
    k_gn2 = torch.randn(1, 6, 1, 8, requires_grad=True)
    v_gn2 = torch.randn(1, 6, 1, 8, requires_grad=True)
    gate_nan = torch.zeros((1, 6, 2, 8), requires_grad=True)
    with torch.no_grad():
        gate_nan[0, 3, :, :] = float("nan")
    y_gn2 = v73d_dyadic_flash_attention(q_gn2, k_gn2, v_gn2, cfg=cfg_r_ok, gate=gate_nan, use_cuda_kernel=False)
    _require(bool(torch.isnan(y_gn2[0, 3]).all().item()) and bool(torch.isfinite(y_gn2[0, :3]).all().item()), "R2-B7: gate NaN isolation failed!")
    y_gn2[0, :3].sum().backward()
    for nm, tg in (("q", q_gn2), ("k", k_gn2), ("v", v_gn2), ("gate", gate_nan)):
        _require(tg.grad is not None and bool(torch.isfinite(tg.grad).all().item()), f"R2-B7: gate NaN leaked into {nm}.grad!")

    # 4. Decode NaN isolation + gate 0*NaN isolation + capture fingerprint scalar/view tamper detection!
    cfg_nan = sq.SubquadraticDyadicConfig(sink_tokens=2, window_size=4, page_size=4, num_dir_inv=0, num_dir_full=0, use_centered_outlier=True, rotary_dim=4)
    dec_n = DyadicDecodeCacheV73(batch_size=1, num_q_heads=4, num_k_heads=2, head_dim=8, max_seq=32, cfg=cfg_nan)
    k_snap0, _ = dec_n._collect_storage_state()
    dec_n._captured_key = k_snap0
    dec_n._graph = object()
    dec_n.max_seq += 1
    scalar_tamper_caught = False
    try:
        dec_n.verify_captured_storage()
    except RuntimeError:
        scalar_tamper_caught = True
    dec_n.max_seq -= 1
    dec_n._graph = None
    _require(scalar_tamper_caught, "B10: scalar mutation not caught by verify_captured_storage()!")

    q_n = torch.randn(1, 20, 4, 8)
    k_n = torch.randn(1, 20, 2, 8)
    v_n = torch.randn(1, 20, 2, 8)
    v_n[0, 10, 0, 0] = float("nan")
    g_n = torch.full((1, 4, 8), -1000.0)
    ys_n = [dec_n.step_token(q_n[:, t], k_n[:, t], v_n[:, t], gate_t=g_n) for t in range(20)]
    for t in range(10):
        _require(bool(torch.isfinite(ys_n[t]).all().item()), f"Decode NaN leaked backwards into t={t}!")
    _require(
        bool(torch.isnan(ys_n[10][0, :2]).all().item()) and bool(torch.isfinite(ys_n[10][0, 2:]).all().item()),
        "Decode NaN failed per-KV-head or 0*NaN gate isolation!",
    )

    # 5. B11 upgraded _PurityTrap positive AND negative controls + CPU purity trace!
    with _PurityTrap(16) as pt_ctrl:
        _ = float(torch.ones(1).item())
        _ = torch.ones(4)[torch.tensor([True, False, True, False])]
        _ = torch.empty((1, 1, 4, 4))
    _require("aten::_local_scalar_dense" in pt_ctrl.forbidden, f"PurityTrap missed .item(): {pt_ctrl.forbidden}")
    _require("aten::index[bool]" in pt_ctrl.forbidden, f"PurityTrap missed bool-mask index: {pt_ctrl.forbidden}")
    _require(len(pt_ctrl.quad_allocs) >= 1, "PurityTrap missed [1,1,4,4] real alloc!")
    with _PurityTrap(16) as pt_neg:
        base_1 = torch.ones((1, 1, 1, 1))
        _ = base_1.expand(1, 1, 4, 4)
    _require(not pt_neg.quad_allocs, f"PurityTrap false-positive on .expand(): {pt_neg.quad_allocs}")

    cfg_p = sq.SubquadraticDyadicConfig(sink_tokens=2, window_size=16, page_size=12, num_dir_inv=4, num_dir_full=4, use_centered_outlier=True, rotary_dim=8, query_chunk_size=16)
    t_p = 512
    qp = torch.randn(1, t_p, 4, 16, requires_grad=True)
    kp = torch.randn(1, t_p, 2, 16, requires_grad=True)
    vp = torch.randn(1, t_p, 2, 16, requires_grad=True)
    bp = torch.ones(4, cfg_p.max_levels, requires_grad=True)
    op = torch.zeros(4, cfg_p.max_levels, requires_grad=True)
    dbp = sq._default_direction_bank(2, 16, cfg_p, dtype=torch.float64)
    dids = torch.tensor([[7] * 200 + [3] * 112 + [7] * 200], dtype=torch.int64)
    with _PurityTrap(t_p * t_p) as pt:
        yp = v73d_dyadic_flash_attention(qp, kp, vp, dyadic_beta=bp, dyadic_bias=op, dir_bank=dbp, doc_ids=dids, cfg=cfg_p, use_cuda_kernel=False)
        yp.pow(2).mean().backward()
    _require(not pt.forbidden, f"#666 purity violation: {pt.forbidden}")
    _require(not pt.cross_device, f"#666 cross-device violation: {pt.cross_device}")
    _require(not pt.quad_allocs, f"Quadratic alloc detected (>= T^2): {pt.quad_allocs}")
    for nm, t_g in (("q", qp), ("k", kp), ("v", vp), ("beta", bp), ("bias", op)):
        _require(t_g.grad is not None and bool(torch.isfinite(t_g.grad).all().item()), f"Nonfinite {nm}.grad!")

    # 6. B11 FakeTensorMode simulated-CUDA fused dispatch purity + schema contract test!
    from torch._subclasses.fake_tensor import FakeTensorMode

    global _V73D_EXT, _V73D_EXT_TRIED, dyadic_flash_cuda_available
    fake_calls: list[str] = []

    class _MockV73DExt:
        @staticmethod
        def v73d_dyadic_tree_build(k_c, v_c, s_i32, e_i32, db_f64, *rest):
            _require(k_c.dtype == torch.bfloat16 and v_c.dtype == torch.bfloat16, "FakeCUDA tree_build requires BF16 K/V")
            _require(db_f64 is None or db_f64.dtype == torch.float64, "FakeCUDA tree_build requires FP64 dir_bank")
            bsz_f, hk_f, _t_f, dk_f = k_c.shape
            hv_f, dv_f = int(v_c.size(1)), int(v_c.size(3))
            he_f = math.lcm(hk_f, hv_f)
            k_tot_f = int(rest[3]) + int(rest[4])
            tot_s = int(rest[-1])
            dev_f = k_c.device
            fake_calls.append("tree_build")
            return (
                torch.empty((bsz_f, hk_f, tot_s, k_tot_f + 1, dk_f), device=dev_f, dtype=torch.float32),
                torch.empty((bsz_f, he_f, tot_s, k_tot_f + 1, dv_f), device=dev_f, dtype=torch.float32),
                torch.empty((bsz_f, hk_f, tot_s, k_tot_f), device=dev_f, dtype=torch.int32),
                torch.empty((bsz_f, tot_s), device=dev_f, dtype=torch.uint8),
                torch.empty((bsz_f, tot_s), device=dev_f, dtype=torch.int32),
                torch.empty((bsz_f, tot_s), device=dev_f, dtype=torch.int32),
                torch.empty((bsz_f, tot_s), device=dev_f, dtype=torch.int32),
                torch.empty((bsz_f, he_f, tot_s), device=dev_f, dtype=torch.uint8),
            )

        @staticmethod
        def v73d_dyadic_flash_fwd(q_c, k_c, v_c, nk, nv, nks, beta_f, bias_f, s_i32, *rest):
            _require(q_c.dtype == torch.bfloat16 and nk.dtype == torch.float32 and nv.dtype == torch.float32, "FakeCUDA flash_fwd dtype contract")
            bsz_f, hq_f, t_f, _ = q_c.shape
            dv_f = int(v_c.size(3))
            dev_f = q_c.device
            fake_calls.append("flash_fwd")
            return (
                torch.empty((bsz_f, hq_f, t_f, dv_f), device=dev_f, dtype=q_c.dtype),
                torch.empty((bsz_f, hq_f, t_f), device=dev_f, dtype=torch.uint8),
            )

        @staticmethod
        def v73d_dyadic_flash_bwd(dy_c, q_c, k_c, v_c, nk, nv, nval, ns, lc, rc, cl, sok, beta_f, bias_f, s_i32, *rest):
            _require(dy_c.dtype == torch.bfloat16 and nk.dtype == torch.float32 and nv.dtype == torch.float32, "FakeCUDA flash_bwd dtype contract")
            need_q, need_k, need_v, need_b, need_o = rest[-5:]
            dev_f = q_c.device
            fake_calls.append("flash_bwd")
            return (
                torch.zeros_like(q_c, dtype=torch.float32) if need_q else None,
                torch.zeros_like(k_c, dtype=torch.float32) if need_k else None,
                torch.zeros_like(v_c, dtype=torch.float32) if need_v else None,
                torch.zeros_like(beta_f, dtype=torch.float32) if need_b else None,
                torch.zeros_like(bias_f, dtype=torch.float32) if need_o else None,
            )

        @staticmethod
        def v73d_dyadic_decode_step(sq_t, sk_t, sv_t, sp_t, db_t, beta_t, bias_t, *rest):
            _require(db_t is None or db_t.dtype == torch.float64, "FakeCUDA decode dir_bank must be FP64")
            tree_k_t = rest[6]
            tree_v_t = rest[7]
            _require(tree_k_t.dtype == torch.float32 and tree_v_t.dtype == torch.float32, "FakeCUDA decode tree_k/v must be FP32")
            fake_calls.append("decode_step")

    orig_ext, orig_tried = _V73D_EXT, _V73D_EXT_TRIED
    orig_avail = dyadic_flash_cuda_available
    try:
        _V73D_EXT = _MockV73DExt()
        _V73D_EXT_TRIED = True
        dyadic_flash_cuda_available = lambda: True  # type: ignore[assignment]
        with FakeTensorMode():
            t_f = 128
            qf = torch.empty((1, t_f, 4, 16), device="cuda", dtype=torch.bfloat16)
            kf = torch.empty((1, t_f, 2, 16), device="cuda", dtype=torch.bfloat16)
            vf = torch.empty((1, t_f, 2, 16), device="cuda", dtype=torch.bfloat16)
            bf = torch.ones((4, cfg_p.max_levels), device="cuda", dtype=torch.float32)
            of = torch.zeros((4, cfg_p.max_levels), device="cuda", dtype=torch.float32)
            # B2: Verify FP16 & FP32 do NOT dispatch into BF16 TC path!
            _require(
                not _can_dispatch_v73d_cuda(qf.float(), kf.float(), vf.float(), cfg_p),
                "B2: FP32 incorrectly dispatched to BF16 TC path!",
            )
            _require(
                not _can_dispatch_v73d_cuda(qf.half(), kf.half(), vf.half(), cfg_p),
                "B2: FP16 incorrectly dispatched to BF16 TC path!",
            )
            _require(_can_dispatch_v73d_cuda(qf, kf, vf, cfg_p), "BF16 failed to dispatch to fused TC path!")

            class _FakeCtx:
                needs_input_grad = (True, True, True, True, True, False, False, False, False)

                def save_for_backward(self, *tensors: torch.Tensor) -> None:
                    self.saved_tensors = tensors

            with _PurityTrap(t_f * t_f) as pt_fc:
                yf = v73d_dyadic_flash_attention(qf, kf, vf, dyadic_beta=bf, dyadic_bias=of, cfg=cfg_p, use_cuda_kernel=True)
                _require(yf.shape == qf.shape and yf.dtype == torch.bfloat16, "FakeCUDA forward shape/dtype mismatch")
                # Exercise _V73DDyadicFlashFn.forward + .backward directly on FakeTensors (GPU-less safe: no AccumulateGrad CUDA stream init)
                fctx = _FakeCtx()
                s_f = torch.zeros((1, t_f), device="cuda", dtype=torch.int32)
                e_f = torch.full((1, t_f), t_f, device="cuda", dtype=torch.int32)
                yf2 = _V73DDyadicFlashFn.forward(fctx, qf, kf, vf, bf, of, None, s_f, e_f, cfg_p)
                grads_f = _V73DDyadicFlashFn.backward(fctx, torch.ones_like(yf2))
                _require(
                    all(g is not None for g in grads_f[:5]) and grads_f[0].dtype == torch.bfloat16,
                    "FakeCUDA backward grad contract mismatch",
                )
                dec_fc = DyadicDecodeCacheV73(
                    batch_size=1, num_q_heads=4, num_k_heads=2, head_dim=16, max_seq=t_f,
                    cfg=cfg_p, device="cuda", dtype=torch.bfloat16,
                )
                _ = dec_fc.step_token(qf[:, 0], kf[:, 0], vf[:, 0])
            _require(not pt_fc.forbidden, f"FakeCUDA forbidden ops: {pt_fc.forbidden}")
            _require(not pt_fc.cross_device, f"FakeCUDA cross-device ops: {pt_fc.cross_device}")
            _require(not pt_fc.quad_allocs, f"FakeCUDA quadratic allocs: {pt_fc.quad_allocs}")
            _require(
                set(fake_calls) == {"tree_build", "flash_fwd", "flash_bwd", "decode_step"},
                f"FakeCUDA missing expected fused calls: {fake_calls}",
            )
    finally:
        dyadic_flash_cuda_available = orig_avail  # type: ignore[assignment]
        _V73D_EXT = orig_ext
        _V73D_EXT_TRIED = orig_tried

    # 7. Reversible, idempotent, transactional, weakref GC-clean model hooks (incl. N1 parent GC restoring child!)
    mod = sq.SubquadraticDyadicGroupedPagedAttention(num_q_heads=4, num_kv_heads=2, head_dim=16, cfg=cfg_p)
    with torch.no_grad():
        base_y, _ = mod(qp.detach(), kp.detach(), vp.detach(), doc_ids=dids)
    c1 = enable_chord_v73_dyadic_flash(mod)
    c2 = enable_chord_v73_dyadic_flash(mod)
    _require(c1 == c2 and c1["dyadic_flash"] == 1, "Idempotent hook install count mismatch")
    with torch.no_grad():
        hook_y, _ = mod(qp.detach(), kp.detach(), vp.detach(), doc_ids=dids)
    _require(torch.equal(base_y, hook_y), "Hooked CPU forward diverged from baseline")
    sib = sq.SubquadraticDyadicGroupedPagedAttention(num_q_heads=4, num_kv_heads=2, head_dim=16, cfg=cfg_p)
    parent = nn.ModuleList([sib, mod])
    tx_rejected = False
    try:
        enable_chord_v73_dyadic_flash(parent)
    except RuntimeError:
        tx_rejected = True
    _require(tx_rejected, "Expected RuntimeError when child already hooked!")
    _require("_v73d_dyadic_hooks" not in sib.__dict__, "Transactional preflight leaked hook onto sibling!")
    _require(disable_chord_v73_dyadic_flash(mod) is True, "disable_chord_v73_dyadic_flash returned False")
    _require(disable_chord_v73_dyadic_flash(mod) is False, "Second disable_chord_v73_dyadic_flash returned True")
    # N1: Hooking parent container then GC'ing parent restores surviving child submodule cleanly!
    enable_chord_v73_dyadic_flash(parent)
    _require("_v73d_dyadic_hooks" in mod.__dict__ and "_v73d_dyadic_hooks" in sib.__dict__, "Parent hook did not attach children")
    del parent
    gc.collect()
    _require("_v73d_dyadic_hooks" not in mod.__dict__ and "_v73d_dyadic_hooks" not in sib.__dict__, "N1: Parent GC left orphaned child hooks!")
    enable_chord_v73_dyadic_flash(mod)
    wref = weakref.ref(mod)
    del sib, mod
    gc.collect()
    _require(wref() is None, "Weakref leak detected in _V73D_HOOK_STATE!")

    # 8. Edge-case parity: K=0, S=0, odd D_k!=D_v, H_q=6/H_k=2/H_v=3, overflow IndexError, B=0/T=0 autograd!
    cfg_k0 = sq.SubquadraticDyadicConfig(sink_tokens=0, window_size=8, page_size=8, num_dir_inv=0, num_dir_full=0, use_centered_outlier=False, rotary_dim=4)
    q0, k0, v0 = torch.randn(2, 48, 6, 13), torch.randn(2, 48, 2, 13), torch.randn(2, 48, 3, 19)
    y0_pre = v73d_dyadic_flash_attention(q0, k0, v0, cfg=cfg_k0, use_cuda_kernel=False)
    dec0 = DyadicDecodeCacheV73(batch_size=2, num_q_heads=6, num_k_heads=2, num_v_heads=3, head_dim=13, value_dim=19, max_seq=48, cfg=cfg_k0)
    y0_dec = torch.stack([dec0.step_token(q0[:, t], k0[:, t], v0[:, t]) for t in range(48)], dim=1)
    k0_err = float((y0_dec - y0_pre).abs().max().item())
    _require(k0_err <= 1e-5, f"K=0/S=0/Dk!=Dv decode mismatch: {k0_err}")
    ovf_caught = False
    try:
        dec0.step_token(q0[:, 0], k0[:, 0], v0[:, 0])
    except IndexError:
        ovf_caught = True
    _require(ovf_caught, "Expected IndexError on decode cache overflow!")
    for b_e, t_e in ((0, 8), (1, 0)):
        qe = torch.randn(b_e, t_e, 4, 16, requires_grad=True)
        ke = torch.randn(b_e, t_e, 2, 16, requires_grad=True)
        ve = torch.randn(b_e, t_e, 2, 20, requires_grad=True)
        ge = torch.randn(b_e, t_e, 4, 20, requires_grad=True)
        ye = v73d_dyadic_flash_attention(qe, ke, ve, cfg=cfg_p, gate=ge, use_cuda_kernel=False)
        ye.sum().backward()
        _require(qe.grad is not None and ke.grad is not None and ve.grad is not None and ge.grad is not None, "Empty B/T grad missing")

    return {
        "decode_vs_prefill_max_err_k9": max_dec_err_k9,
        "decode_vs_prefill_max_err_k1": max_dec_err_k1,
        "decode_vs_prefill_max_err_k0_s0_odd": k0_err,
        "carry_chain_closures_k9": closures_k9,
        "b3_b6_b7_b10_n1_regressions_ok": True,
        "fake_cuda_purity_ok": True,
        "purity_zero_forbidden_zero_quad_ok": True,
        "edge_cases_and_hooks_ok": True,
        "weakref_gc_clean": True,
    }


def _self_test_live_cuda() -> dict[str, Any]:
    """Live GPU numerical oracle vs cleared `subquadratic_grouped_paged_v73.py`, deep Level-1+ 5-input backward parity,
    Astra B1/B2/B3 live reproducers, edge shapes (K=0/S=0, 6x2x3, 13x19, D=128/256), active+inactive NaN isolation,
    alternating-stream CUDAGraph capture/replay, and dispatch counter verification (`B11`)."""
    if not torch.cuda.is_available():
        return {"live_cuda_status": "skipped", "skipped": True, "reason": "No CUDA device available"}
    ext = build_v73d_cuda_extension(strict=True)
    sq = _import_sibling("subquadratic_grouped_paged_v73")
    dev = torch.device("cuda")
    torch.manual_seed(7399)

    def _cnt_snap() -> dict[str, int]:
        return {k: int(v) for k, v in dict(ext.v73d_get_dispatch_counts()).items()}

    c0 = _cnt_snap()
    fwd_errs: dict[str, float] = {}
    bwd_errs: dict[str, float] = {}

    # 1. Deep multi-doc Level-1+ packed test (144 + 112 = 256 tokens -> >=6 remote pages per doc -> exercises tree_merge & tree_bwd_merge!)
    for arm_nm, cfg_a in (
        ("ArmC_K9_BF16_L1plus", sq.SubquadraticDyadicConfig(sink_tokens=4, window_size=32, page_size=16, num_dir_inv=4, num_dir_full=4, use_centered_outlier=True, rotary_dim=16)),
        ("ArmA_K1_BF16_L1plus", sq.SubquadraticDyadicConfig(sink_tokens=4, window_size=32, page_size=16, num_dir_inv=0, num_dir_full=0, use_centered_outlier=True, rotary_dim=16)),
    ):
        bsz, seqlen, h_q, h_kv, d_h = 2, 256, 8, 2, 64
        q = torch.randn(bsz, seqlen, h_q, d_h, device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(bsz, seqlen, h_kv, d_h, device=dev, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(bsz, seqlen, h_kv, d_h, device=dev, dtype=torch.bfloat16, requires_grad=True)
        beta = (1.0 + 0.1 * torch.randn(h_q, cfg_a.max_levels, device=dev, dtype=torch.float32)).requires_grad_(True)
        bias = (0.05 * torch.randn(h_q, cfg_a.max_levels, device=dev, dtype=torch.float32)).requires_grad_(True)
        db = (
            sq._default_direction_bank(h_kv, d_h, cfg_a, device=dev, dtype=torch.float64)
            if cfg_a.k_dir > 0
            else torch.empty((h_kv, 0, d_h), device=dev, dtype=torch.float64)
        )
        dids = torch.zeros((bsz, seqlen), device=dev, dtype=torch.int64)
        dids[0, 144:] = 1
        dids[1, 112:144] = 3
        dids[1, 144:] = 0  # reused label + >=6 remote pages on both ends!

        y_cu = v73d_dyadic_flash_attention(q, k, v, dyadic_beta=beta, dyadic_bias=bias, dir_bank=db, doc_ids=dids, cfg=cfg_a, use_cuda_kernel=True)
        qr, kr, vr = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
        br, or_ = beta.detach().clone().requires_grad_(True), bias.detach().clone().requires_grad_(True)
        y_ref, _ = sq.subquadratic_dyadic_attention(qr, kr, vr, dyadic_beta=br, dyadic_bias=or_, dir_bank=db, doc_ids=dids, cfg=cfg_a, need_cert=False)

        f_err = float((y_cu.detach().float() - y_ref.detach().float()).abs().max().item())
        fwd_errs[arm_nm] = f_err
        _require(f_err <= 2.5e-2, f"Live CUDA {arm_nm} fwd mismatch: {f_err}")

        dy = torch.randn_like(y_cu)
        y_cu.backward(dy)
        y_ref.backward(dy)
        worst_b = 0.0
        for g_nm, g1, g2 in (("dq", q.grad, qr.grad), ("dk", k.grad, kr.grad), ("dv", v.grad, vr.grad), ("dbeta", beta.grad, br.grad), ("dbias", bias.grad, or_.grad)):
            _require(g1 is not None and g2 is not None, f"Live CUDA {arm_nm} missing {g_nm}")
            ge = float((g1.float() - g2.float()).abs().max().item())
            worst_b = max(worst_b, ge)
            _require(ge <= 5e-2 + 5e-2 * float(g2.float().abs().max().item()), f"Live CUDA {arm_nm} {g_nm} mismatch: {ge}")
        bwd_errs[arm_nm] = worst_b

    # 2. Edge shapes: K=0/S=0, unequal (H_k,H_v)=(2,3), odd/unequal (D_k,D_v)=(13,19), D=128, D=256!
    for label, b_e, t_e, hq_e, hk_e, hv_e, dk_e, dv_e, cfg_e in (
        ("K0_S0_6x2x3_13x19", 2, 64, 6, 2, 3, 13, 19, sq.SubquadraticDyadicConfig(sink_tokens=0, window_size=8, page_size=8, num_dir_inv=0, num_dir_full=0, use_centered_outlier=False, rotary_dim=4)),
        ("D128", 1, 96, 4, 2, 2, 128, 128, sq.SubquadraticDyadicConfig(sink_tokens=2, window_size=16, page_size=16, num_dir_inv=2, num_dir_full=2, use_centered_outlier=True, rotary_dim=32)),
        ("D256", 1, 96, 4, 2, 2, 256, 256, sq.SubquadraticDyadicConfig(sink_tokens=2, window_size=16, page_size=16, num_dir_inv=2, num_dir_full=2, use_centered_outlier=True, rotary_dim=64)),
    ):
        qe = torch.randn(b_e, t_e, hq_e, dk_e, device=dev, dtype=torch.bfloat16, requires_grad=True)
        ke = torch.randn(b_e, t_e, hk_e, dk_e, device=dev, dtype=torch.bfloat16, requires_grad=True)
        ve = torch.randn(b_e, t_e, hv_e, dv_e, device=dev, dtype=torch.bfloat16, requires_grad=True)
        ye_cu = v73d_dyadic_flash_attention(qe, ke, ve, cfg=cfg_e, use_cuda_kernel=True)
        ye_ref = v73d_dyadic_flash_attention(qe.detach(), ke.detach(), ve.detach(), cfg=cfg_e, use_cuda_kernel=False)
        e_err = float((ye_cu.detach().float() - ye_ref.float()).abs().max().item())
        fwd_errs[label] = e_err
        _require(e_err <= 3.5e-2, f"Live CUDA {label} fwd mismatch: {e_err}")
        ye_cu.float().sum().backward()
        _require(
            qe.grad is not None and ke.grad is not None and ve.grad is not None
            and bool(torch.isfinite(qe.grad).all().item())
            and bool(torch.isfinite(ke.grad).all().item())
            and bool(torch.isfinite(ve.grad).all().item()),
            f"Live CUDA {label} nonfinite grads!",
        )

    # 3. Live GPU Astra B1, B2, B3 reproducers!
    # B1 / R2-B1a: Non-power-of-2 D_k=24 + large-scale K=2^21 + constant V=7 -> 0 expf overflow & EXACT dQ=0, d_beta=0!
    cfg_sm = sq.SubquadraticDyadicConfig(sink_tokens=0, window_size=8, page_size=4, num_dir_inv=0, num_dir_full=0, use_centered_outlier=False, rotary_dim=0)
    q_b1 = torch.ones((1, 20, 2, 24), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k_b1 = torch.full((1, 20, 1, 24), 2.0 ** 21, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v_b1 = torch.full((1, 20, 1, 24), 7.0, device=dev, dtype=torch.bfloat16, requires_grad=True)
    beta_b1 = torch.ones((2, cfg_sm.max_levels), device=dev, dtype=torch.float32, requires_grad=True)
    y_b1 = v73d_dyadic_flash_attention(q_b1, k_b1, v_b1, dyadic_beta=beta_b1, cfg=cfg_sm, use_cuda_kernel=True)
    _require(bool(torch.isfinite(y_b1).all().item()), "Live CUDA B1 K=2^21 forward nonfinite!")
    y_b1.float().sum().backward()
    _require(
        q_b1.grad is not None and k_b1.grad is not None and v_b1.grad is not None and beta_b1.grad is not None
        and bool(torch.isfinite(q_b1.grad).all().item())
        and bool(torch.isfinite(k_b1.grad).all().item())
        and bool(torch.isfinite(v_b1.grad).all().item())
        and bool(torch.isfinite(beta_b1.grad).all().item()),
        "Live CUDA B1 K=2^21 backward overflowed to NaN/Inf!",
    )
    _require(
        float(q_b1.grad.float().abs().max().item()) == 0.0 and float(beta_b1.grad.float().abs().max().item()) == 0.0,
        f"R2-B1a: constant-V=7, K=2^21 gave spurious dQ={float(q_b1.grad.float().abs().max().item())}, d_beta={float(beta_b1.grad.float().abs().max().item())}!",
    )

    # B2: Unscaled Q post-MMA scale (q=[1,1.5], k=[[-3072,2048],[0,0]] -> 0.5000, NOT 0.9820!) + FP16(65504) fallback
    q_b2 = torch.tensor([[[[1.0, 1.5]], [[1.0, 1.5]]]], device=dev, dtype=torch.bfloat16)
    k_b2 = torch.tensor([[[[-3072.0, 2048.0]], [[0.0, 0.0]]]], device=dev, dtype=torch.bfloat16)
    v_b2 = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]], device=dev, dtype=torch.bfloat16)
    y_b2 = v73d_dyadic_flash_attention(q_b2, k_b2, v_b2, cfg=cfg_sm, use_cuda_kernel=True)
    _require(abs(float(y_b2[0, 1, 0, 0].float().item()) - 0.5) <= 1e-2, f"Live CUDA B2 scale accuracy failed: {y_b2[0, 1, 0].tolist()}")
    q_f16 = torch.ones((1, 4, 1, 4), device=dev, dtype=torch.float16)
    k_f16 = torch.ones((1, 4, 1, 4), device=dev, dtype=torch.float16)
    v_f16 = torch.full((1, 4, 1, 4), 65504.0, device=dev, dtype=torch.float16)
    y_f16 = v73d_dyadic_flash_attention(q_f16, k_f16, v_f16, cfg=cfg_sm, use_cuda_kernel=True)
    _require(bool(torch.isfinite(y_f16).all().item()), "Live CUDA B2 FP16(65504) overflowed!")

    # B3: Live CUDA FP64 tree-sum A=2^27 cancellation + 1e-12 FP64 dir_bank tie-break parity!
    cfg_b3_cu = sq.SubquadraticDyadicConfig(sink_tokens=0, window_size=2, page_size=4, num_dir_inv=0, num_dir_full=1, use_centered_outlier=True, rotary_dim=0)
    k_b3_cu = torch.zeros((1, 12, 1, 4), device=dev, dtype=torch.bfloat16)
    k_b3_cu[0, 0, 0] = torch.tensor([1.0, 2.0 ** 27, -(2.0 ** 27), 0.5], device=dev, dtype=torch.bfloat16)
    k_b3_cu[0, 1, 0] = torch.tensor([1.0, 2.0 ** 27, -(2.0 ** 27), 0.25], device=dev, dtype=torch.bfloat16)
    k_b3_cu[0, 2, 0] = torch.tensor([1.0, -(2.0 ** 27), 2.0 ** 27, 0.75], device=dev, dtype=torch.bfloat16)
    k_b3_cu[0, 3, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.bfloat16)
    k_b3_cu[0, 4:, 0] = torch.randn((8, 4), device=dev, dtype=torch.bfloat16)
    q_b3_cu = torch.randn((1, 12, 1, 4), device=dev, dtype=torch.bfloat16)
    v_b3_cu = torch.arange(48, device=dev, dtype=torch.bfloat16).view(1, 12, 1, 4)
    db_b3_cu = torch.tensor([[[1.0, 1.0 + 1e-12, 1.0, 1.0 - 1e-12]]], device=dev, dtype=torch.float64)
    y_b3_cu = v73d_dyadic_flash_attention(q_b3_cu, k_b3_cu, v_b3_cu, dir_bank=db_b3_cu, cfg=cfg_b3_cu, use_cuda_kernel=True)
    y_b3_r, _ = sq.subquadratic_dyadic_attention(
        q_b3_cu.float(),
        k_b3_cu.float(),
        v_b3_cu.float(),
        dyadic_beta=torch.ones((1, cfg_b3_cu.max_levels), device=dev),
        dyadic_bias=torch.zeros((1, cfg_b3_cu.max_levels), device=dev),
        dir_bank=db_b3_cu,
        cfg=cfg_b3_cu,
        need_cert=False,
    )
    _require(float((y_b3_cu.float() - y_b3_r).abs().max().item()) <= 5e-2, "Live CUDA B3 A=2^27/FP64 dir_bank parity failed!")

    # 4. Live CUDA O(log T) carry-chain decode + CUDAGraph capture & replay + alternating CUDA streams!
    cfg_d = sq.SubquadraticDyadicConfig(sink_tokens=4, window_size=16, page_size=16, num_dir_inv=4, num_dir_full=4, use_centered_outlier=True, rotary_dim=16)
    qd = torch.randn(1, 96, 8, 64, device=dev, dtype=torch.bfloat16)
    kd = torch.randn(1, 96, 2, 64, device=dev, dtype=torch.bfloat16)
    vd = torch.randn(1, 96, 2, 64, device=dev, dtype=torch.bfloat16)
    dbd = sq._default_direction_bank(2, 64, cfg_d, device=dev, dtype=torch.float64)
    y_pre_d = v73d_dyadic_flash_attention(qd, kd, vd, dir_bank=dbd, cfg=cfg_d, use_cuda_kernel=True)
    dec_cu = DyadicDecodeCacheV73(batch_size=1, num_q_heads=8, num_k_heads=2, head_dim=64, max_seq=128, cfg=cfg_d, dir_bank=dbd, device=dev, dtype=torch.bfloat16)
    _require(dec_cu.capture_cuda_graph(warmup=2) is True, "Live CUDA capture_cuda_graph() returned False!")
    s_alt = torch.cuda.Stream(device=dev)
    y_dec_steps: list[torch.Tensor] = []
    for t in range(96):
        if (t & 1) == 1:
            with torch.cuda.stream(s_alt):
                y_dec_steps.append(dec_cu.step_token(qd[:, t], kd[:, t], vd[:, t]))
        else:
            y_dec_steps.append(dec_cu.step_token(qd[:, t], kd[:, t], vd[:, t]))
    torch.cuda.synchronize(dev)
    y_dec_cu = torch.stack(y_dec_steps, dim=1)
    dec_err = float((y_dec_cu.float() - y_pre_d.float()).abs().max().item())
    _require(dec_err <= 2.5e-2, f"Live CUDA CUDAGraph alternating-stream decode mismatch: {dec_err}")

    # 5. Live CUDA active + inactive NaN isolation across Q, K, V, beta, and dir_bank (T_doc=48 >= 36 so remote pages are active!)
    for fault in ("Q", "K", "V", "beta", "dir_bank"):
        q_n = torch.randn(1, 96, 8, 64, device=dev, dtype=torch.bfloat16)
        k_n = torch.randn(1, 96, 2, 64, device=dev, dtype=torch.bfloat16)
        v_n = torch.randn(1, 96, 2, 64, device=dev, dtype=torch.bfloat16)
        beta_n = torch.ones((8, cfg_d.max_levels), device=dev, dtype=torch.float32)
        db_n = dbd.clone()
        d_n = torch.tensor([[0] * 48 + [1] * 48], device=dev, dtype=torch.int64)
        if fault == "Q":
            q_n[0, 5, 0, 0] = float("nan")
        elif fault == "K":
            k_n[0, 5, 0, 0] = float("nan")
        elif fault == "V":
            v_n[0, 5, 0, 0] = float("nan")
        elif fault == "beta":
            beta_n[0, 0] = float("nan")
        elif fault == "dir_bank":
            db_n[0, 0, 0] = float("nan")
        q_nr, k_nr, v_nr = [t.clone().requires_grad_(True) for t in (q_n, k_n, v_n)]
        y_n = v73d_dyadic_flash_attention(q_nr, k_nr, v_nr, dyadic_beta=beta_n, dir_bank=db_n, doc_ids=d_n, cfg=cfg_d, use_cuda_kernel=True)
        if fault in ("Q", "K", "V"):
            _require(bool(torch.isfinite(y_n[0, 48:]).all().item()), f"Live CUDA Doc-0 {fault}-NaN leaked into Doc-1!")
            y_n[0, 48:].float().sum().backward()
            _require(
                q_nr.grad is not None and k_nr.grad is not None and v_nr.grad is not None
                and bool(torch.isfinite(q_nr.grad[0, 48:]).all().item())
                and bool(torch.isfinite(k_nr.grad[0, 48:]).all().item())
                and bool(torch.isfinite(v_nr.grad[0, 48:]).all().item()),
                f"Live CUDA Doc-0 {fault}-NaN leaked backward into Doc-1!",
            )
        else:
            # beta/dir_bank NaN on head 0 must poison active remote rows on head 0 AND NOT contaminate heads 4..7!
            _require(bool(torch.isnan(y_n[0, 36:48, 0]).all().item()), f"Live CUDA {fault}-NaN did not trigger on active remote rows!")
            _require(bool(torch.isfinite(y_n[0, :, 4:]).all().item()), f"Live CUDA {fault}-NaN leaked across KV heads!")

    c1 = _cnt_snap()
    deltas = {k: c1[k] - c0[k] for k in c0}
    for req_k in ("tree_leaf", "tree_merge", "flash_fwd", "flash_bwd", "tree_bwd_merge", "tree_bwd_leaf", "decode_step"):
        _require(deltas.get(req_k, 0) >= 1, f"Missing live CUDA kernel dispatch for {req_k!r}: {deltas}")

    return {
        "live_cuda_status": "passed",
        "skipped": False,
        "device": torch.cuda.get_device_name(dev),
        "fwd_max_errs": fwd_errs,
        "bwd_max_errs": bwd_errs,
        "cudagraph_decode_max_err": dec_err,
        "b1_b2_nan_isolation_ok": True,
        "dispatch_deltas": deltas,
    }


def run_self_test(*, skip_offline_nvrtc: bool = False) -> dict[str, Any]:
    """Run independent offline dual-arch SASS + nvdisasm + g++ C++20, CPU parity/purity + Fake CUDA, and live CUDA gates."""
    res: dict[str, Any] = {}
    if skip_offline_nvrtc:
        offline_status = "skipped"
        res["offline_sm89_sm75_gpp"] = {"status": "skipped"}
    else:
        try:
            res["offline_sm89_sm75_gpp"] = verify_sm89_sm75_v73d_offline(check_gpp=True, check_sm75=True)
            offline_status = "passed"
        except Exception as exc:
            offline_status = "failed"
            res["offline_sm89_sm75_gpp"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    cpu_status = "passed"
    try:
        res["cpu_parity_and_purity"] = _self_test_cpu_parity_and_purity()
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
    parser = argparse.ArgumentParser(description="Chord v7.3 Fused sm_89 BF16 mma.sync O(T log T) Dyadic Flash Suite")
    parser.add_argument("--self-test", action="store_true", help="Run dual-arch offline SASS + CPU parity + live CUDA tests")
    parser.add_argument("--skip-offline-nvrtc", action="store_true", help="Skip NVRTC/nvJitLink/g++ offline gate")
    parser.add_argument("--require-all-gates", action="store_true", help="Return non-zero unless offline, CPU, AND live CUDA all pass")
    parser.add_argument("--bench-sdpa", action="store_true", help="Run live CUDA Dyadic Flash vs SDPA/FA2 benchmark")
    args = parser.parse_args(argv)

    if args.require_all_gates and not args.self_test:
        parser.error("--require-all-gates requires --self-test")
    if args.self_test:
        out = run_self_test(skip_offline_nvrtc=bool(args.skip_offline_nvrtc))
        summary = {
            k: ({sk: sv for sk, sv in v.items() if not sk.endswith("_kernels")} if isinstance(v, dict) else v)
            for k, v in out.items()
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        if args.require_all_gates:
            return 0 if bool(out.get("all_passed", False)) else 1
        any_failed = any(out.get(k) == "failed" for k in ("offline_status", "cpu_status", "live_cuda_status"))
        return 1 if any_failed else 0
    if args.bench_sdpa:
        print(json.dumps(benchmark_dyadic_flash_vs_sdpa(), indent=2, sort_keys=True))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
