# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Fused CUDA C++ Stage A + Stage B Chunked Triangular Gated Delta for Chord v6.5.

Eliminates ALL ~20 eager PyTorch ops, `torch.linalg.solve_triangular`, `cumprod`,
and intermediate HBM materializations (`decay`, `lhs`, `rhs`, `wy`, `end_keys`,
`through`) for `v61.chunkwise_gated_delta` in pure IEEE FP32 (`-O3`, no
`--use_fast_math`) across Tesla T4 (`sm_75`), RTX 3090 (`sm_86`), and newer GPUs.

Key architectural & mathematical guarantees:
  1. Single unified forward kernel `delta_fused_fwd_kernel<C, D, SAVE_FOR_BWD>`:
     - Computes exact zero-reset-safe `prefix`, `decay`, `through`, `end_keys`,
       and strictly lower `L` (`4 KiB` in shared memory) — NEVER divides by `a`.
     - Solves `(I + L) [U | W] = [beta*V | (beta*prefix)*K]` via exact backward-
       stable forward substitution in registers (1 thread/column, `C` registers,
       zero `__syncthreads()`, hardware-broadcast `L` — zero bank conflicts).
     - Keeps the ENTIRE `[D, D]` associative state `S` resident in registers
       (`16` regs/thread for `D=64`, `4` regs/thread for `D=32`), reading
       `Q, K, V` ONCE per chunk (eliminating 4x re-reads from value-column tiling).
     - `SAVE_FOR_BWD=false` (automatically used during reversible no-grad forward
       and eval/invert) fuses Stage A + Stage B into ONE single kernel launch with
       ZERO `U, W, L, S_hist, E_hist` HBM allocations or stores (~6x lower HBM traffic).
     - `SAVE_FOR_BWD=true` executes the IDENTICAL FP32 instruction order while saving
       `U, W, L, S_hist, E_hist`, guaranteeing bit-exact `torch.equal(y_nohist, y_grad)`
       between no-grad and grad forward modes for 0-bit-flip reversible Q30 lattice
       replay (whereas differently reassociated FP32 eager/sequential references agree
       within standard IEEE FP32 rounding / condition-number tolerance).
  2. Two-pass fused exact backward (zero `solve_triangular`, zero division by `a`):
     - Pass B-bwd (`grid = (BH,)`): reverse chunk loop keeping `dS` in registers
       (`16` regs/thread), reusing dead `E_s` in shared memory so `dU` is written to
       HBM only ONCE per chunk, propagating exact `dQ, dK_B, dU, dW, da_B` (with exact
       zero-reset-safe prefix/suffix product differentiation for `da`!).
     - Pass A-bwd (`grid = (BH * NC,)`): exact backward substitution `(I + L)^T dB = dX`
       in-place in bank-padded shared memory, exact `dL = -dB @ X^T`, and exact
       zero-reset-safe chain rule accumulating into `dK, dV, da, dbeta`.
  3. All 3 kernels use `D+1` / `C+1` bank-padded shared memory (resolving the
     31-/32-way row-dot and 2-way `wred` bank conflicts), stay strictly `< 48 KiB`
     static shared memory (`37.0 / 45.3 / 41.4 KiB`) with 0 local-memory spills,
     and support `(C=32, D=64)`, `(C=32, D=32)`, `(C=16, D=64)`, `(C=16, D=32)`.
  4. Per-instance ownership-tracked patching (`enable_cuda_delta_fused`,
     `enable_chord_v65_full_accelerated`) reusing `triton_chord_v65`'s replay guard.

Usage:
  python3 -B cuda_delta_fused.py --self-test
  python3 -B cuda_delta_fused.py --benchmark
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
import models_chord_v65 as v65  # noqa: E402
import models_dense as md  # noqa: E402
import triton_chord_v65 as tc65  # noqa: E402
import cuda_clos3_wmma as wmma65  # noqa: E402


CUDA_DELTA_FUSED_SRC = r"""
#include <climits>
#include <torch/extension.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace {

constexpr int FWD_THREADS = 256;
constexpr int BWD_B_THREADS = 256;
constexpr int BWD_A_THREADS = 128;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    return val;
}

// Compute exact zero-reset-safe prefix[i] = prod_{p=0..i} a[p] and
// dec_s[i][j] = prod_{p=j+1..i} a[p] for 0 <= j < i < C (and 1.0 on diagonal i == j).
// Runs cooperatively across tid < C (1 thread per column j).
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
        for (int i = 0; i < j; ++i) {
            dec_s[i][j] = 0.0f;
        }
        float d = 1.0f;
        dec_s[j][j] = 1.0f;
        for (int i = j + 1; i < C; ++i) {
            d *= a_s[i];
            dec_s[i][j] = d;
        }
    }
}

// Exact zero-reset-safe derivative accumulation for arbitrary weighted sub-range
// products W_a[l][r] on prod_{p=l..r} a[p] (0 <= l <= r < C).
// For each l in 0..C-1:
//   suf(l, p) = sum_{r=p..C-1} W_a[l][r] * prod_{q=p+1..r} a[q]
//   da[p] += sum_{l=0..p} (prod_{q=l..p-1} a[q]) * suf(l, p)
// Zero divisions by a[p]: exact even when arbitrary a[p] == 0.
// Uses CP = C + 1 stride for bank-conflict-free row sweeps & zero local-memory spills.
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
        for (int p = 0; p < l; ++p) {
            tmp_mat[l][p] = 0.0f;
        }
        // Forward sweep storing pre[p] = prod_{q=l..p-1} a[q] directly in tmp_mat[l][p]
        float prod = 1.0f;
        for (int p = l; p < C; ++p) {
            tmp_mat[l][p] = prod;
            prod *= a_s[p];
        }
        // Reverse sweep p = C-1 down to l multiplying by suf(l, p)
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
        for (int l = 0; l <= p; ++l) {
            sum += tmp_mat[l][p];
        }
        if (add_to_existing) {
            da_out[p] += sum;
        } else {
            da_out[p] = sum;
        }
    }
    __syncthreads();
}

// ============================================================================
// KERNEL 1: Unified Fused Stage A + Stage B Forward (`SAVE_FOR_BWD` constexpr)
// Static shared memory (C=32, D=64): 37.0 KiB (< 48 KiB), S in 16 regs/thread.
// Exact bit-identity between SAVE_FOR_BWD=false (reversible no-grad fwd) and
// SAVE_FOR_BWD=true (grad-enabled replay).
// ============================================================================
template <int C, int D, bool SAVE_FOR_BWD>
__global__ void delta_fused_fwd_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ A_in,
    const float* __restrict__ BETA_in,
    float* __restrict__ Y_out,
    float* __restrict__ S_final_out,
    float* __restrict__ U_save,
    float* __restrict__ W_save,
    float* __restrict__ L_save,
    float* __restrict__ S_hist_save,
    float* __restrict__ E_hist_save,
    int N, int NC
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    static_assert(C == 16 || C == 32, "C must be 16 or 32");
    constexpr int DP = D + 1;                       // bank-conflict-free row stride
    constexpr int CP = C + 1;
    constexpr int R_GROUPS = FWD_THREADS / D;       // 4 for D=64, 8 for D=32
    constexpr int R_PER_THREAD = D / R_GROUPS;      // 16 for D=64, 4 for D=32
    constexpr int ROW_STEP = 4;

    const int pid_bh = blockIdx.x;
    const int tid = threadIdx.x;
    const int r_grp = tid / D;
    const int col = tid % D;
    const int r_base = r_grp * R_PER_THREAD;

    const int64_t bh_nd = static_cast<int64_t>(pid_bh) * N * D;
    const int64_t bh_n = static_cast<int64_t>(pid_bh) * N;
    const int64_t bh_nc_cd = static_cast<int64_t>(pid_bh) * NC * C * D;
    const int64_t bh_nc_cc = static_cast<int64_t>(pid_bh) * NC * C * C;
    const int64_t bh_nc_dd = static_cast<int64_t>(pid_bh) * NC * D * D;

    __shared__ float K_s[C][DP];
    __shared__ float U_s[C][DP];      // Stage A U -> Stage B E
    __shared__ float W_s[C][DP];      // Stage A W -> reused for Stage B Q
    __shared__ float M_s[C][CP];      // Stage A L -> reused for Stage B QK_thr
    __shared__ float dec_s[C][CP];    // exact zero-reset-safe decay[i][j]
    __shared__ float red_s[R_GROUPS][ROW_STEP][D];  // 4 KiB deterministic reduction
    __shared__ float a_s[C];
    __shared__ float beta_s[C];
    __shared__ float pref_s[C];

    // Entire [D, D] associative state S held in registers!
    float S_reg[R_PER_THREAD];
    #pragma unroll
    for (int rr = 0; rr < R_PER_THREAD; ++rr) {
        S_reg[rr] = 0.0f;
    }

    for (int c = 0; c < NC; ++c) {
        const int t0 = c * C;

        // Optional: save S_c before chunk c update
        if constexpr (SAVE_FOR_BWD) {
            float* sh_dst = S_hist_save + bh_nc_dd + static_cast<int64_t>(c) * D * D;
            #pragma unroll
            for (int rr = 0; rr < R_PER_THREAD; ++rr) {
                sh_dst[(r_base + rr) * D + col] = S_reg[rr];
            }
        }

        // Load K_c, V_c (into U_s), a_c, beta_c with exact neutral padding
        for (int idx = tid; idx < C * D; idx += FWD_THREADS) {
            int i = idx / D;
            int j = idx % D;
            int t = t0 + i;
            bool valid = (t < N);
            K_s[i][j] = valid ? K[bh_nd + static_cast<int64_t>(t) * D + j] : 0.0f;
            U_s[i][j] = valid ? V[bh_nd + static_cast<int64_t>(t) * D + j] : 0.0f;
        }
        if (tid < C) {
            int t = t0 + tid;
            a_s[tid] = (t < N) ? A_in[bh_n + t] : 1.0f;
            beta_s[tid] = (t < N) ? BETA_in[bh_n + t] : 0.0f;
        }
        __syncthreads();

        // --------------------------------------------------------------------
        // STAGE A: Exact prefix, decay, strictly-lower L, and forward subst.
        // --------------------------------------------------------------------
        compute_decay_and_prefix<C, CP>(a_s, pref_s, dec_s, tid);
        __syncthreads();

        // Build strictly lower L[i][j] = beta[i] * dec_s[i][j] * dot(K[i], K[j])
        for (int idx = tid; idx < C * C; idx += FWD_THREADS) {
            int i = idx / C;
            int j = idx % C;
            if (j < i) {
                float dot = 0.0f;
                #pragma unroll
                for (int d_i = 0; d_i < D; ++d_i) {
                    dot += K_s[i][d_i] * K_s[j][d_i];
                }
                M_s[i][j] = beta_s[i] * dec_s[i][j] * dot;
            } else {
                M_s[i][j] = 0.0f;
            }
        }
        __syncthreads();

        if constexpr (SAVE_FOR_BWD) {
            float* l_dst = L_save + bh_nc_cc + static_cast<int64_t>(c) * C * C;
            for (int idx = tid; idx < C * C; idx += FWD_THREADS) {
                l_dst[idx] = M_s[idx / C][idx % C];
            }
        }

        // Exact backward-stable unit-lower forward substitution in-place in shared memory:
        //   (I + L) U = beta * V
        //   (I + L) W = (beta * prefix) * K
        // 1 thread per column of [U | W] (2*D <= 128 threads), 0 barriers inside solve,
        // 0 local-memory spills, and 0 bank conflicts (M_s broadcast, U_s/W_s 32-bank aligned).
        if (tid < 2 * D) {
            const bool is_w = (tid >= D);
            const int d_col = is_w ? (tid - D) : tid;
            if (is_w) {
                for (int i = 0; i < C; ++i) {
                    float rhs = beta_s[i] * pref_s[i] * K_s[i][d_col];
                    for (int j = 0; j < i; ++j) {
                        rhs -= M_s[i][j] * W_s[j][d_col];
                    }
                    W_s[i][d_col] = rhs;
                }
            } else {
                for (int i = 0; i < C; ++i) {
                    float rhs = beta_s[i] * U_s[i][d_col];
                    for (int j = 0; j < i; ++j) {
                        rhs -= M_s[i][j] * U_s[j][d_col];
                    }
                    U_s[i][d_col] = rhs;
                }
            }
        }
        __syncthreads();

        if constexpr (SAVE_FOR_BWD) {
            float* u_dst = U_save + bh_nc_cd + static_cast<int64_t>(c) * C * D;
            float* w_dst = W_save + bh_nc_cd + static_cast<int64_t>(c) * C * D;
            for (int idx = tid; idx < C * D; idx += FWD_THREADS) {
                int i = idx / D;
                int j = idx % D;
                u_dst[idx] = U_s[i][j];
                w_dst[idx] = W_s[i][j];
            }
        }

        // --------------------------------------------------------------------
        // STAGE B: E = U - W @ S; Y = (Q*before)@S + ((Q@K^T)*through)@E;
        //          S <- pref[C-1]*S + (end_keys)@E
        // --------------------------------------------------------------------
        // Step B1: E = U - W @ S (overwrite U_s in-place with E_s)
        for (int i0 = 0; i0 < C; i0 += ROW_STEP) {
            #pragma unroll
            for (int dr = 0; dr < ROW_STEP; ++dr) {
                int i = i0 + dr;
                float part = 0.0f;
                #pragma unroll
                for (int rr = 0; rr < R_PER_THREAD; ++rr) {
                    part += W_s[i][r_base + rr] * S_reg[rr];
                }
                red_s[r_grp][dr][col] = part;
            }
            __syncthreads();
            if (r_grp == 0) {
                #pragma unroll
                for (int dr = 0; dr < ROW_STEP; ++dr) {
                    int i = i0 + dr;
                    float ws = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < R_GROUPS; ++g) {
                        ws += red_s[g][dr][col];
                    }
                    U_s[i][col] = U_s[i][col] - ws;
                }
            }
            __syncthreads();
        }

        if constexpr (SAVE_FOR_BWD) {
            float* e_dst = E_hist_save + bh_nc_cd + static_cast<int64_t>(c) * C * D;
            for (int idx = tid; idx < C * D; idx += FWD_THREADS) {
                e_dst[idx] = U_s[idx / D][idx % D];
            }
        }

        // W_s is now dead: reuse W_s to load Q_c!
        for (int idx = tid; idx < C * D; idx += FWD_THREADS) {
            int i = idx / D;
            int j = idx % D;
            int t = t0 + i;
            W_s[i][j] = (t < N) ? Q[bh_nd + static_cast<int64_t>(t) * D + j] : 0.0f;
        }
        __syncthreads();

        // Compute intra-chunk attention matrix M_s[i][j] = (Q[i] . K[j]) * through[i][j]
        // Note: through[i][j] = dec_s[i - 1][j] for j < i (and 0 for j >= i)
        for (int idx = tid; idx < C * C; idx += FWD_THREADS) {
            int i = idx / C;
            int j = idx % C;
            if (j < i) {
                float dot = 0.0f;
                #pragma unroll
                for (int d_i = 0; d_i < D; ++d_i) {
                    dot += W_s[i][d_i] * K_s[j][d_i];
                }
                M_s[i][j] = dot * dec_s[i - 1][j];
            } else {
                M_s[i][j] = 0.0f;
            }
        }
        __syncthreads();

        // Step B2: Y[i, col] = (before[i] * Q[i]) @ S[:, col] + sum_{j<i} M_s[i][j] * E[j, col]
        for (int i0 = 0; i0 < C; i0 += ROW_STEP) {
            #pragma unroll
            for (int dr = 0; dr < ROW_STEP; ++dr) {
                int i = i0 + dr;
                float bef = (i == 0) ? 1.0f : pref_s[i - 1];
                float part = 0.0f;
                #pragma unroll
                for (int rr = 0; rr < R_PER_THREAD; ++rr) {
                    part += (W_s[i][r_base + rr] * bef) * S_reg[rr];
                }
                red_s[r_grp][dr][col] = part;
            }
            __syncthreads();
            if (r_grp == 0) {
                #pragma unroll
                for (int dr = 0; dr < ROW_STEP; ++dr) {
                    int i = i0 + dr;
                    int t = t0 + i;
                    if (t < N) {
                        float y_val = 0.0f;
                        #pragma unroll
                        for (int g = 0; g < R_GROUPS; ++g) {
                            y_val += red_s[g][dr][col];
                        }
                        for (int j = 0; j < i; ++j) {
                            y_val += M_s[i][j] * U_s[j][col];
                        }
                        Y_out[bh_nd + static_cast<int64_t>(t) * D + col] = y_val;
                    }
                }
            }
            __syncthreads();
        }

        // Step B3: S <- pref[C-1] * S + sum_{j=0..C-1} (dec_s[C-1][j] * K[j]) * E[j]^T
        // Outer loop on j reuses E[j][col] and dec_s[C-1][j] across all R_PER_THREAD rows
        // with hardware broadcast on K_s[j][r_base + rr] (0 bank conflicts, 0 barriers).
        const float dec_end = pref_s[C - 1];
        #pragma unroll
        for (int rr = 0; rr < R_PER_THREAD; ++rr) {
            S_reg[rr] *= dec_end;
        }
        for (int j = 0; j < C; ++j) {
            const float de_j = dec_s[C - 1][j] * U_s[j][col];
            #pragma unroll
            for (int rr = 0; rr < R_PER_THREAD; ++rr) {
                S_reg[rr] += K_s[j][r_base + rr] * de_j;
            }
        }
        __syncthreads();
    }

    // Store final state S_final [BH, D, D] (internal [key, val] orientation)
    float* sf_dst = S_final_out + static_cast<int64_t>(pid_bh) * D * D;
    #pragma unroll
    for (int rr = 0; rr < R_PER_THREAD; ++rr) {
        sf_dst[(r_base + rr) * D + col] = S_reg[rr];
    }
}

// ============================================================================
// KERNEL 2: Fused Stage B Backward (`grid = (BH,)`, `dS` resident in registers)
// Static shared memory (C=32, D=64): 45.3 KiB (< 48 KiB), 0 local spills.
// Uses DP=D+1 / CP=C+1 bank-conflict-free padding, reuses dead E_s to accumulate
// dE in shared memory (single coalesced DU_out write per chunk), and batches 8
// rows per barrier in Steps 2, 5c, 7 with exact zero-reset-safe da.
// ============================================================================
template <int C, int D, bool HAS_DY, bool HAS_DS_FINAL>
__global__ void delta_stage_b_bwd_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ A_in,
    const float* __restrict__ W_save,
    const float* __restrict__ S_hist_save,
    const float* __restrict__ E_hist_save,
    const float* __restrict__ DY_in,
    const float* __restrict__ DS_final_in,
    float* __restrict__ DQ_out,
    float* __restrict__ DK_out,
    float* __restrict__ DU_out,
    float* __restrict__ DW_out,
    float* __restrict__ DA_out,
    int N, int NC
) {
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    static_assert(C == 16 || C == 32, "C must be 16 or 32");
    constexpr int DP = D + 1;
    constexpr int CP = C + 1;
    constexpr int R_GROUPS = BWD_B_THREADS / D;
    constexpr int R_PER_THREAD = D / R_GROUPS;
    constexpr int WARPS_PER_RGRP = D / 32;  // 2 for D=64, 1 for D=32
    constexpr int ROW_STEP = 4;
    constexpr int WRED_BATCH = 8;  // matches BWD_B_THREADS / 32 = 8 warps; divides C=16,32

    const int pid_bh = blockIdx.x;
    const int tid = threadIdx.x;
    const int r_grp = tid / D;
    const int col = tid % D;
    const int r_base = r_grp * R_PER_THREAD;
    const int lane = tid & 31;
    const int sub_warp = col >> 5;  // 0 or 1 for D=64; 0 for D=32

    const int64_t bh_nd = static_cast<int64_t>(pid_bh) * N * D;
    const int64_t bh_n = static_cast<int64_t>(pid_bh) * N;
    const int64_t bh_nc_cd = static_cast<int64_t>(pid_bh) * NC * C * D;
    const int64_t bh_nc_dd = static_cast<int64_t>(pid_bh) * NC * D * D;

    __shared__ float Q_s[C][DP];      // 8.125 KiB: Q_c -> reused for W_c
    __shared__ float K_s[C][DP];      // 8.125 KiB: K_c
    __shared__ float E_s[C][DP];      // 8.125 KiB: E_c -> reused in-place for dE_c (= dU_c)!
    __shared__ float DY_s[C][DP];     // 8.125 KiB: dY_c (if HAS_DY)
    __shared__ float dec_s[C][CP];    // 4.125 KiB: exact decay[i][j]
    __shared__ float W_a[C][CP];      // 4.125 KiB: weighted sub-range product grads for da
    // Strictly disjoint lifetimes guarded by __syncthreads() -> 4.125 KiB (45.28 KiB total)
    __shared__ union {
        float M_s[C][CP];                              // Steps 3a-3c, 5a-5b, 9
        float red_s[R_GROUPS][ROW_STEP][D];            // Step 4
        float wred[WRED_BATCH][WARPS_PER_RGRP][D];     // Steps 2, 5c, 7 (bank-conflict-free)
    } scratch;
    __shared__ float scalar_red[8];
    __shared__ float a_s[C];
    __shared__ float pref_s[C];
    __shared__ float da_s[C];

    float dS_reg[R_PER_THREAD];
    if constexpr (HAS_DS_FINAL) {
        const float* dsf = DS_final_in + static_cast<int64_t>(pid_bh) * D * D;
        #pragma unroll
        for (int rr = 0; rr < R_PER_THREAD; ++rr) {
            dS_reg[rr] = dsf[(r_base + rr) * D + col];
        }
    } else {
        #pragma unroll
        for (int rr = 0; rr < R_PER_THREAD; ++rr) {
            dS_reg[rr] = 0.0f;
        }
    }

    for (int rev = 0; rev < NC; ++rev) {
        const int c = NC - 1 - rev;
        const int t0 = c * C;

        // Load S_c into registers (16 regs/thread for D=64)
        float Sc_reg[R_PER_THREAD];
        const float* sh_src = S_hist_save + bh_nc_dd + static_cast<int64_t>(c) * D * D;
        #pragma unroll
        for (int rr = 0; rr < R_PER_THREAD; ++rr) {
            Sc_reg[rr] = sh_src[(r_base + rr) * D + col];
        }

        // Load chunk tensors & zero W_a
        const float* e_src = E_hist_save + bh_nc_cd + static_cast<int64_t>(c) * C * D;
        for (int idx = tid; idx < C * D; idx += BWD_B_THREADS) {
            int i = idx / D;
            int j = idx % D;
            int t = t0 + i;
            bool valid = (t < N);
            K_s[i][j] = valid ? K[bh_nd + static_cast<int64_t>(t) * D + j] : 0.0f;
            E_s[i][j] = e_src[idx];
            if constexpr (HAS_DY) {
                Q_s[i][j] = valid ? Q[bh_nd + static_cast<int64_t>(t) * D + j] : 0.0f;
                DY_s[i][j] = valid ? DY_in[bh_nd + static_cast<int64_t>(t) * D + j] : 0.0f;
            }
        }
        if (tid < C) {
            int t = t0 + tid;
            a_s[tid] = (t < N) ? A_in[bh_n + t] : 1.0f;
        }
        for (int idx = tid; idx < C * C; idx += BWD_B_THREADS) {
            W_a[idx / C][idx % C] = 0.0f;
        }
        __syncthreads();

        compute_decay_and_prefix<C, CP>(a_s, pref_s, dec_s, tid);
        __syncthreads();

        // 1) dP_end = sum(dS * S_c) -> W_a[0][C-1]
        {
            float local_sum = 0.0f;
            #pragma unroll
            for (int rr = 0; rr < R_PER_THREAD; ++rr) {
                local_sum += dS_reg[rr] * Sc_reg[rr];
            }
            float wsum = warp_reduce_sum(local_sum);
            if (lane == 0) {
                scalar_red[tid >> 5] = wsum;
            }
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    tot += scalar_red[w];
                }
                W_a[0][C - 1] += tot;
            }
            __syncthreads();
        }

        // 2) Adjoint of end_keys @ E -> dK_from_end (coalesced to DK_out) & W_a[j+1][C-1]
        // dEK[r, j] = sum_{col} dS[r, col] * E[j, col], batched 8 rows per barrier!
        for (int j0 = 0; j0 < C; j0 += WRED_BATCH) {
            #pragma unroll
            for (int b = 0; b < WRED_BATCH; ++b) {
                const float e_val = E_s[j0 + b][col];
                #pragma unroll
                for (int rr = 0; rr < R_PER_THREAD; ++rr) {
                    float part = warp_reduce_sum(dS_reg[rr] * e_val);
                    if (lane == 0) {
                        scratch.wred[b][sub_warp][r_base + rr] = part;
                    }
                }
            }
            __syncthreads();
            {
                const int b = tid >> 5;  // 1 warp per row j in batch
                const int j = j0 + b;
                const int t = t0 + j;
                const float dec_j = dec_s[C - 1][j];
                float dot_acc = 0.0f;
                #pragma unroll
                for (int r = lane; r < D; r += 32) {
                    float dek_rj = scratch.wred[b][0][r];
                    if constexpr (WARPS_PER_RGRP == 2) {
                        dek_rj += scratch.wred[b][1][r];
                    }
                    if (t < N) {
                        DK_out[bh_nd + static_cast<int64_t>(t) * D + r] = dec_j * dek_rj;
                    }
                    dot_acc += dek_rj * K_s[j][r];
                }
                float d_edec = warp_reduce_sum(dot_acc);
                if (lane == 0 && j < C - 1) {
                    W_a[j + 1][C - 1] += d_edec;
                }
            }
            __syncthreads();
        }

        // 3) Intra-chunk dQK -> dK_from_y, dQ_intra (last consumer of forward E_s!)
        if constexpr (HAS_DY) {
            // 3a: Build QK_raw & dA -> dT (into W_a[j+1][i-1]) & dQK (into scratch.M_s[i][j])
            for (int idx = tid; idx < C * C; idx += BWD_B_THREADS) {
                int i = idx / C;
                int j = idx % C;
                if (j < i) {
                    float qk = 0.0f;
                    float da_ij = 0.0f;
                    #pragma unroll
                    for (int d_i = 0; d_i < D; ++d_i) {
                        qk += Q_s[i][d_i] * K_s[j][d_i];
                        da_ij += DY_s[i][d_i] * E_s[j][d_i];
                    }
                    float thr = dec_s[i - 1][j];
                    scratch.M_s[i][j] = da_ij * thr;   // dQK[i][j]
                    if (i >= j + 2) {
                        W_a[j + 1][i - 1] += da_ij * qk;  // dT[i][j]
                    }
                } else {
                    scratch.M_s[i][j] = 0.0f;
                }
            }
            __syncthreads();

            // 3b: dK_from_y[j, d] += sum_{i>j} dQK[i, j] * Q[i, d]
            for (int idx = tid; idx < C * D; idx += BWD_B_THREADS) {
                int j = idx / D;
                int d_i = idx % D;
                int t = t0 + j;
                if (t < N) {
                    float dk_y = 0.0f;
                    for (int i = j + 1; i < C; ++i) {
                        dk_y += scratch.M_s[i][j] * Q_s[i][d_i];
                    }
                    DK_out[bh_nd + static_cast<int64_t>(t) * D + d_i] += dk_y;
                }
            }

            // 3c: dQ_intra[i, d] = sum_{j<i} dQK[i, j] * K[j, d] -> write to DQ_out
            for (int idx = tid; idx < C * D; idx += BWD_B_THREADS) {
                int i = idx / D;
                int d_i = idx % D;
                int t = t0 + i;
                if (t < N) {
                    float dq_in = 0.0f;
                    for (int j = 0; j < i; ++j) {
                        dq_in += scratch.M_s[i][j] * K_s[j][d_i];
                    }
                    DQ_out[bh_nd + static_cast<int64_t>(t) * D + d_i] = dq_in;
                }
            }
            __syncthreads();
        }

        // 4) Forward E_s is now dead: write dE_from_s directly into E_s (zero HBM store yet!)
        for (int j0 = 0; j0 < C; j0 += ROW_STEP) {
            #pragma unroll
            for (int dr = 0; dr < ROW_STEP; ++dr) {
                int j = j0 + dr;
                float dec_j = dec_s[C - 1][j];
                float part = 0.0f;
                #pragma unroll
                for (int rr = 0; rr < R_PER_THREAD; ++rr) {
                    part += (dec_j * K_s[j][r_base + rr]) * dS_reg[rr];
                }
                scratch.red_s[r_grp][dr][col] = part;
            }
            __syncthreads();
            if (r_grp == 0) {
                #pragma unroll
                for (int dr = 0; dr < ROW_STEP; ++dr) {
                    int j = j0 + dr;
                    float sum = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < R_GROUPS; ++g) {
                        sum += scratch.red_s[g][dr][col];
                    }
                    E_s[j][col] = sum;
                }
            }
            __syncthreads();
        }

        // 5) Remaining adjoints of Y (ONLY when HAS_DY): dE_from_y -> E_s, dQ_pre -> DQ_out
        if constexpr (HAS_DY) {
            // 5a: Compute A_intra[i][j] = (Q[i].K[j]) * dec_s[i-1][j] -> scratch.M_s[i][j]
            for (int idx = tid; idx < C * C; idx += BWD_B_THREADS) {
                int i = idx / C;
                int j = idx % C;
                if (j < i) {
                    float qk = 0.0f;
                    #pragma unroll
                    for (int d_i = 0; d_i < D; ++d_i) {
                        qk += Q_s[i][d_i] * K_s[j][d_i];
                    }
                    scratch.M_s[i][j] = qk * dec_s[i - 1][j];
                } else {
                    scratch.M_s[i][j] = 0.0f;
                }
            }
            __syncthreads();

            // 5b: Accumulate dE_from_y[j, d] = sum_{i>j} A_intra[i][j] * DY[i, d] directly into E_s!
            for (int idx = tid; idx < C * D; idx += BWD_B_THREADS) {
                int j = idx / D;
                int d_i = idx % D;
                float de_y = 0.0f;
                for (int i = j + 1; i < C; ++i) {
                    de_y += scratch.M_s[i][j] * DY_s[i][d_i];
                }
                E_s[j][d_i] += de_y;
            }
            __syncthreads();

            // 5c: dQ_pre[i, r] = sum_{col} DY[i, col] * S_c[r, col] -> add bef[i]*dQ_pre to DQ_out,
            // and d_bef[i] = sum_r dQ_pre[i, r] * Q[i, r] -> W_a[0][i-1] (batched 8 rows/barrier)!
            for (int i0 = 0; i0 < C; i0 += WRED_BATCH) {
                #pragma unroll
                for (int b = 0; b < WRED_BATCH; ++b) {
                    const float dy_val = DY_s[i0 + b][col];
                    #pragma unroll
                    for (int rr = 0; rr < R_PER_THREAD; ++rr) {
                        float part = warp_reduce_sum(dy_val * Sc_reg[rr]);
                        if (lane == 0) {
                            scratch.wred[b][sub_warp][r_base + rr] = part;
                        }
                    }
                }
                __syncthreads();
                {
                    const int b = tid >> 5;
                    const int i = i0 + b;
                    const int t = t0 + i;
                    const float bef = (i == 0) ? 1.0f : pref_s[i - 1];
                    float dot_acc = 0.0f;
                    #pragma unroll
                    for (int r = lane; r < D; r += 32) {
                        float dqp_ir = scratch.wred[b][0][r];
                        if constexpr (WARPS_PER_RGRP == 2) {
                            dqp_ir += scratch.wred[b][1][r];
                        }
                        if (t < N) {
                            DQ_out[bh_nd + static_cast<int64_t>(t) * D + r] += bef * dqp_ir;
                        }
                        dot_acc += dqp_ir * Q_s[i][r];
                    }
                    float dbef = warp_reduce_sum(dot_acc);
                    if (lane == 0 && i >= 1) {
                        W_a[0][i - 1] += dbef;
                    }
                }
                __syncthreads();
            }
        }

        // 6) Propagate dS <- pref[C-1]*dS + sum_i (bef[i]*Q[i]) * DY[i]^T before overwriting Q_s!
        const float dec_end = pref_s[C - 1];
        #pragma unroll
        for (int rr = 0; rr < R_PER_THREAD; ++rr) {
            dS_reg[rr] *= dec_end;
        }
        if constexpr (HAS_DY) {
            for (int i = 0; i < C; ++i) {
                const float bef = (i == 0) ? 1.0f : pref_s[i - 1];
                const float bdy = bef * DY_s[i][col];
                #pragma unroll
                for (int rr = 0; rr < R_PER_THREAD; ++rr) {
                    dS_reg[rr] += Q_s[i][r_base + rr] * bdy;
                }
            }
        }
        __syncthreads();

        // Write completed dE_c (= dU_c, already in E_s) ONCE to DU_out & load W_c into dead Q_s!
        float* du_dst = DU_out + bh_nc_cd + static_cast<int64_t>(c) * C * D;
        const float* w_src = W_save + bh_nc_cd + static_cast<int64_t>(c) * C * D;
        for (int idx = tid; idx < C * D; idx += BWD_B_THREADS) {
            int i = idx / D;
            int j = idx % D;
            du_dst[idx] = E_s[i][j];
            Q_s[i][j] = w_src[idx];
        }
        __syncthreads();

        // 7) dW[i, r] = -sum_{col} dE[i, col] * S_c[r, col] -> DW_out (batched 8 rows/barrier)
        float* dw_dst = DW_out + bh_nc_cd + static_cast<int64_t>(c) * C * D;
        for (int i0 = 0; i0 < C; i0 += WRED_BATCH) {
            #pragma unroll
            for (int b = 0; b < WRED_BATCH; ++b) {
                const float de_val = E_s[i0 + b][col];
                #pragma unroll
                for (int rr = 0; rr < R_PER_THREAD; ++rr) {
                    float part = warp_reduce_sum(de_val * Sc_reg[rr]);
                    if (lane == 0) {
                        scratch.wred[b][sub_warp][r_base + rr] = part;
                    }
                }
            }
            __syncthreads();
            {
                const int b = tid >> 5;
                const int i = i0 + b;
                #pragma unroll
                for (int r = lane; r < D; r += 32) {
                    float dw_ir = scratch.wred[b][0][r];
                    if constexpr (WARPS_PER_RGRP == 2) {
                        dw_ir += scratch.wred[b][1][r];
                    }
                    dw_dst[i * D + r] = -dw_ir;
                }
            }
            __syncthreads();
        }

        // 8) Finish propagating dS: dS -= W_c^T @ dE_c
        for (int i = 0; i < C; ++i) {
            const float de_i = E_s[i][col];
            #pragma unroll
            for (int rr = 0; rr < R_PER_THREAD; ++rr) {
                dS_reg[rr] -= Q_s[i][r_base + rr] * de_i;
            }
        }
        __syncthreads();

        // 9) Convert W_a[l][r] into exact zero-reset-safe da_stageB -> DA_out
        accumulate_subrange_da<C, CP>(a_s, W_a, scratch.M_s, da_s, tid, false);
        if (tid < C) {
            int t = t0 + tid;
            if (t < N) {
                DA_out[bh_n + t] = da_s[tid];
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// KERNEL 3: Fused Stage A Backward (`grid = (BH * NC,)`, 128 threads = 4 warps)
// Static shared memory (C=32, D=64): 41.4 KiB (< 48 KiB), 0 local spills.
// Exact in-place backward substitution `(I+L)^T dB = dX` + exact dL +
// exact zero-reset-safe chain rule into dK, dV, da, dbeta.
// ============================================================================
template <int C, int D>
__global__ void delta_stage_a_bwd_kernel(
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
    static_assert(D == 32 || D == 64, "D must be 32 or 64");
    static_assert(C == 16 || C == 32, "C must be 16 or 32");
    constexpr int DP = D + 1;
    constexpr int CP = C + 1;

    const int pid = blockIdx.x;
    const int pid_bh = pid / NC;
    const int c = pid % NC;
    const int tid = threadIdx.x;
    const int t0 = c * C;

    const int64_t bh_nd = static_cast<int64_t>(pid_bh) * N * D;
    const int64_t bh_n = static_cast<int64_t>(pid_bh) * N;
    const int64_t chunk_cd = (static_cast<int64_t>(pid_bh) * NC + c) * C * D;
    const int64_t chunk_cc = (static_cast<int64_t>(pid_bh) * NC + c) * C * C;

    __shared__ float dBU_s[C][DP];    // 8.125 KiB
    __shared__ float dBW_s[C][DP];    // 8.125 KiB
    __shared__ float tmp_s[C][DP];    // 8.125 KiB: U -> W -> V -> K
    __shared__ float L_s[C][CP];      // 4.125 KiB: saved L -> reused for tmp_mat in da
    __shared__ float dL_s[C][CP];     // 4.125 KiB: exact dL
    __shared__ float W_a[C][CP];      // 4.125 KiB: sub-range grads for da
    __shared__ float dec_s[C][CP];    // 4.125 KiB: exact decay[i][j] (total = 41.375 KiB < 48 KiB)
    __shared__ float a_s[C];
    __shared__ float beta_s[C];
    __shared__ float pref_s[C];
    __shared__ float da_s[C];

    // Load L_c, a_c, beta_c, dU_c (into dBU_s), dW_c (into dBW_s); zero W_a
    for (int idx = tid; idx < C * C; idx += BWD_A_THREADS) {
        L_s[idx / C][idx % C] = L_save[chunk_cc + idx];
        W_a[idx / C][idx % C] = 0.0f;
    }
    for (int idx = tid; idx < C * D; idx += BWD_A_THREADS) {
        int i = idx / D;
        int j = idx % D;
        dBU_s[i][j] = DU_in[chunk_cd + idx];
        dBW_s[i][j] = DW_in[chunk_cd + idx];
    }
    if (tid < C) {
        int t = t0 + tid;
        a_s[tid] = (t < N) ? A_in[bh_n + t] : 1.0f;
        beta_s[tid] = (t < N) ? BETA_in[bh_n + t] : 0.0f;
        da_s[tid] = (t < N) ? DA_inout[bh_n + t] : 0.0f;
    }
    __syncthreads();

    compute_decay_and_prefix<C, CP>(a_s, pref_s, dec_s, tid);
    __syncthreads();

    // 1) Exact unit-upper backward substitution in-place: (I + L)^T [dBU | dBW] = [dU | dW]
    // 1 thread per column (2*D <= 128 threads), 0 barriers inside solve, 0 local spills!
    if (tid < 2 * D) {
        const bool is_w = (tid >= D);
        const int d_col = is_w ? (tid - D) : tid;
        if (is_w) {
            for (int i = C - 1; i >= 0; --i) {
                float val = dBW_s[i][d_col];
                for (int j = i + 1; j < C; ++j) {
                    val -= L_s[j][i] * dBW_s[j][d_col];
                }
                dBW_s[i][d_col] = val;
            }
        } else {
            for (int i = C - 1; i >= 0; --i) {
                float val = dBU_s[i][d_col];
                for (int j = i + 1; j < C; ++j) {
                    val -= L_s[j][i] * dBU_s[j][d_col];
                }
                dBU_s[i][d_col] = val;
            }
        }
    }
    __syncthreads();

    // 2) Compute strictly-lower dL[i][j] = -(dot(dBU[i], U[j]) + dot(dBW[i], W[j]))
    // 2a: Load U -> tmp_s
    for (int idx = tid; idx < C * D; idx += BWD_A_THREADS) {
        tmp_s[idx / D][idx % D] = U_save[chunk_cd + idx];
    }
    __syncthreads();
    for (int idx = tid; idx < C * C; idx += BWD_A_THREADS) {
        int i = idx / C;
        int j = idx % C;
        if (j < i) {
            float s = 0.0f;
            #pragma unroll
            for (int d_i = 0; d_i < D; ++d_i) {
                s += dBU_s[i][d_i] * tmp_s[j][d_i];
            }
            dL_s[i][j] = -s;
        } else {
            dL_s[i][j] = 0.0f;
        }
    }
    __syncthreads();

    // 2b: Load W -> tmp_s
    for (int idx = tid; idx < C * D; idx += BWD_A_THREADS) {
        tmp_s[idx / D][idx % D] = W_save[chunk_cd + idx];
    }
    __syncthreads();
    for (int idx = tid; idx < C * C; idx += BWD_A_THREADS) {
        int i = idx / C;
        int j = idx % C;
        if (j < i) {
            float s = 0.0f;
            #pragma unroll
            for (int d_i = 0; d_i < D; ++d_i) {
                s += dBW_s[i][d_i] * tmp_s[j][d_i];
            }
            dL_s[i][j] -= s;
        }
    }
    __syncthreads();

    // 3) dV[i] = beta[i] * dBU[i], and dbeta_from_u[i] = dot(dBU[i], V[i])
    // Load V -> tmp_s
    for (int idx = tid; idx < C * D; idx += BWD_A_THREADS) {
        int i = idx / D;
        int j = idx % D;
        int t = t0 + i;
        float vv = (t < N) ? V[bh_nd + static_cast<int64_t>(t) * D + j] : 0.0f;
        tmp_s[i][j] = vv;
        if (t < N) {
            DV_out[bh_nd + static_cast<int64_t>(t) * D + j] = beta_s[i] * dBU_s[i][j];
        }
    }
    __syncthreads();

    // Save dbeta_from_u[i] into DBETA_out temporarily
    if (tid < C) {
        int i = tid;
        int t = t0 + i;
        if (t < N) {
            float db_u = 0.0f;
            #pragma unroll
            for (int d_i = 0; d_i < D; ++d_i) {
                db_u += dBU_s[i][d_i] * tmp_s[i][d_i];
            }
            DBETA_out[bh_n + t] = db_u;
        }
    }
    __syncthreads();

    // 4) Load K -> tmp_s; accumulate dK, dbeta, and W_a!
    for (int idx = tid; idx < C * D; idx += BWD_A_THREADS) {
        int i = idx / D;
        int j = idx % D;
        int t = t0 + i;
        tmp_s[i][j] = (t < N) ? K[bh_nd + static_cast<int64_t>(t) * D + j] : 0.0f;
    }
    __syncthreads();

    // 4a: W_a[0][i] += beta[i] * dot(dBW[i], K[i]); dbeta[i] += pref[i]*dot(dBW[i], K[i]) + sum_{j<i} dL[i,j]*dec[i,j]*dot(K[i],K[j])
    // Also W_a[j+1][i] += dL[i,j] * beta[i] * dot(K[i], K[j])
    for (int idx = tid; idx < C * C; idx += BWD_A_THREADS) {
        int i = idx / C;
        int j = idx % C;
        if (j < i) {
            float kk = 0.0f;
            #pragma unroll
            for (int d_i = 0; d_i < D; ++d_i) {
                kk += tmp_s[i][d_i] * tmp_s[j][d_i];
            }
            W_a[j + 1][i] += dL_s[i][j] * beta_s[i] * kk;
            L_s[i][j] = dL_s[i][j] * dec_s[i][j] * kk;  // temp for dbeta row sum
        } else {
            L_s[i][j] = 0.0f;
        }
    }
    __syncthreads();

    if (tid < C) {
        int i = tid;
        float bw_k = 0.0f;
        #pragma unroll
        for (int d_i = 0; d_i < D; ++d_i) {
            bw_k += dBW_s[i][d_i] * tmp_s[i][d_i];
        }
        W_a[0][i] += beta_s[i] * bw_k;
        int t = t0 + i;
        if (t < N) {
            float db_l = 0.0f;
            for (int j = 0; j < i; ++j) {
                db_l += L_s[i][j];
            }
            DBETA_out[bh_n + t] += pref_s[i] * bw_k + db_l;
        }
    }
    __syncthreads();

    // 4b: Accumulate dK[i, d] += (beta[i]*pref[i])*dBW[i, d]
    //     + sum_{j<i} (dL[i,j]*beta[i]*dec[i,j]) * K[j, d]
    //     + sum_{r>i} (dL[r,i]*beta[r]*dec[r,i]) * K[r, d]
    for (int idx = tid; idx < C * D; idx += BWD_A_THREADS) {
        int i = idx / D;
        int d_i = idx % D;
        int t = t0 + i;
        if (t < N) {
            float dk_add = (beta_s[i] * pref_s[i]) * dBW_s[i][d_i];
            const float bi = beta_s[i];
            for (int j = 0; j < i; ++j) {
                dk_add += (dL_s[i][j] * bi * dec_s[i][j]) * tmp_s[j][d_i];
            }
            for (int r = i + 1; r < C; ++r) {
                dk_add += (dL_s[r][i] * beta_s[r] * dec_s[r][i]) * tmp_s[r][d_i];
            }
            DK_inout[bh_nd + static_cast<int64_t>(t) * D + d_i] += dk_add;
        }
    }
    __syncthreads();

    // 4c: Accumulate Stage A exact zero-reset-safe da onto da_s -> write DA_inout
    accumulate_subrange_da<C, CP>(a_s, W_a, L_s, da_s, tid, true);
    if (tid < C) {
        int t = t0 + tid;
        if (t < N) {
            DA_inout[bh_n + t] = da_s[tid];
        }
    }
}

template <int C, int D, bool SAVE>
void launch_fwd(
    const float* q, const float* k, const float* v, const float* a, const float* beta,
    float* y, float* sf, float* u, float* w, float* l, float* sh, float* eh,
    int bh, int n, int nc, cudaStream_t stream
) {
    delta_fused_fwd_kernel<C, D, SAVE><<<bh, FWD_THREADS, 0, stream>>>(
        q, k, v, a, beta, y, sf, u, w, l, sh, eh, n, nc
    );
}

template <int C, int D>
void launch_bwd(
    const float* q, const float* k, const float* v, const float* a, const float* beta,
    const float* u, const float* w, const float* l, const float* sh, const float* eh,
    const float* dy, const float* dsf,
    float* dq, float* dk, float* dv, float* da, float* dbeta,
    float* du_tmp, float* dw_tmp,
    int bh, int n, int nc, bool has_dy, bool has_dsf, cudaStream_t stream
) {
    if (has_dy && has_dsf) {
        delta_stage_b_bwd_kernel<C, D, true, true><<<bh, BWD_B_THREADS, 0, stream>>>(
            q, k, a, w, sh, eh, dy, dsf, dq, dk, du_tmp, dw_tmp, da, n, nc
        );
    } else if (has_dy && !has_dsf) {
        delta_stage_b_bwd_kernel<C, D, true, false><<<bh, BWD_B_THREADS, 0, stream>>>(
            q, k, a, w, sh, eh, dy, dsf, dq, dk, du_tmp, dw_tmp, da, n, nc
        );
    } else if (!has_dy && has_dsf) {
        delta_stage_b_bwd_kernel<C, D, false, true><<<bh, BWD_B_THREADS, 0, stream>>>(
            q, k, a, w, sh, eh, dy, dsf, dq, dk, du_tmp, dw_tmp, da, n, nc
        );
    } else {
        delta_stage_b_bwd_kernel<C, D, false, false><<<bh, BWD_B_THREADS, 0, stream>>>(
            q, k, a, w, sh, eh, dy, dsf, dq, dk, du_tmp, dw_tmp, da, n, nc
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int total_chunks = bh * nc;
    delta_stage_a_bwd_kernel<C, D><<<total_chunks, BWD_A_THREADS, 0, stream>>>(
        k, v, a, beta, u, w, l, du_tmp, dw_tmp, dk, dv, da, dbeta, n, nc
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

std::vector<torch::Tensor> delta_fused_fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor beta,
    int chunk_size,
    bool save_for_bwd
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && a.is_cuda() && beta.is_cuda(), "Expected CUDA");
    const auto dev = q.device();
    TORCH_CHECK(k.device() == dev && v.device() == dev && a.device() == dev && beta.device() == dev, "Device mismatch");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 && k.scalar_type() == torch::kFloat32 &&
                v.scalar_type() == torch::kFloat32 && a.scalar_type() == torch::kFloat32 &&
                beta.scalar_type() == torch::kFloat32, "Expected FP32 inputs");
    TORCH_CHECK(!q.is_neg() && !k.is_neg() && !v.is_neg() && !a.is_neg() && !beta.is_neg(),
                "Resolve lazy-negative views before invoking delta_fused_fwd");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                a.is_contiguous() && beta.is_contiguous(), "Expected contiguous tensors");
    TORCH_CHECK(q.dim() == 3 && k.sizes() == q.sizes() && v.sizes() == q.sizes(), "Expected [BH, N, D] Q/K/V");
    TORCH_CHECK(a.dim() == 2 && beta.dim() == 2 && a.size(0) == q.size(0) && a.size(1) == q.size(1) &&
                beta.sizes() == a.sizes(), "Expected [BH, N] a/beta");

    const c10::cuda::CUDAGuard device_guard(dev);
    const int64_t bh64 = q.size(0);
    const int64_t n64 = q.size(1);
    const int64_t d64 = q.size(2);
    TORCH_CHECK(chunk_size == 16 || chunk_size == 32, "Supported chunk_size: 16 or 32");
    TORCH_CHECK(d64 == 32 || d64 == 64, "Supported head_dim D: 32 or 64");
    TORCH_CHECK(bh64 >= 1 && bh64 <= INT_MAX && n64 >= 1 && n64 <= INT_MAX - chunk_size, "Invalid BH/N range");

    const int bh = static_cast<int>(bh64);
    const int n = static_cast<int>(n64);
    const int d = static_cast<int>(d64);
    const int64_t nc64 = (n64 + chunk_size - 1) / chunk_size;
    TORCH_CHECK(nc64 <= INT_MAX && bh64 * nc64 <= INT_MAX, "BH*NC exceeds int32 grid range");
    const int nc = static_cast<int>(nc64);

    auto y = torch::empty_like(q);
    auto sf = torch::empty({bh64, d64, d64}, q.options());
    torch::Tensor u_s, w_s, l_s, sh_s, eh_s;
    if (save_for_bwd) {
        u_s = torch::empty({bh64, nc64, chunk_size, d64}, q.options());
        w_s = torch::empty({bh64, nc64, chunk_size, d64}, q.options());
        l_s = torch::empty({bh64, nc64, chunk_size, chunk_size}, q.options());
        sh_s = torch::empty({bh64, nc64, d64, d64}, q.options());
        eh_s = torch::empty({bh64, nc64, chunk_size, d64}, q.options());
    } else {
        u_s = torch::empty({0}, q.options());
        w_s = torch::empty({0}, q.options());
        l_s = torch::empty({0}, q.options());
        sh_s = torch::empty({0}, q.options());
        eh_s = torch::empty({0}, q.options());
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const float* qp = q.data_ptr<float>();
    const float* kp = k.data_ptr<float>();
    const float* vp = v.data_ptr<float>();
    const float* ap = a.data_ptr<float>();
    const float* bp = beta.data_ptr<float>();
    float* yp = y.data_ptr<float>();
    float* sfp = sf.data_ptr<float>();
    float* up = save_for_bwd ? u_s.data_ptr<float>() : nullptr;
    float* wp = save_for_bwd ? w_s.data_ptr<float>() : nullptr;
    float* lp = save_for_bwd ? l_s.data_ptr<float>() : nullptr;
    float* shp = save_for_bwd ? sh_s.data_ptr<float>() : nullptr;
    float* ehp = save_for_bwd ? eh_s.data_ptr<float>() : nullptr;

    if (chunk_size == 32 && d == 64) {
        if (save_for_bwd) launch_fwd<32, 64, true>(qp, kp, vp, ap, bp, yp, sfp, up, wp, lp, shp, ehp, bh, n, nc, stream);
        else launch_fwd<32, 64, false>(qp, kp, vp, ap, bp, yp, sfp, up, wp, lp, shp, ehp, bh, n, nc, stream);
    } else if (chunk_size == 32 && d == 32) {
        if (save_for_bwd) launch_fwd<32, 32, true>(qp, kp, vp, ap, bp, yp, sfp, up, wp, lp, shp, ehp, bh, n, nc, stream);
        else launch_fwd<32, 32, false>(qp, kp, vp, ap, bp, yp, sfp, up, wp, lp, shp, ehp, bh, n, nc, stream);
    } else if (chunk_size == 16 && d == 64) {
        if (save_for_bwd) launch_fwd<16, 64, true>(qp, kp, vp, ap, bp, yp, sfp, up, wp, lp, shp, ehp, bh, n, nc, stream);
        else launch_fwd<16, 64, false>(qp, kp, vp, ap, bp, yp, sfp, up, wp, lp, shp, ehp, bh, n, nc, stream);
    } else {
        if (save_for_bwd) launch_fwd<16, 32, true>(qp, kp, vp, ap, bp, yp, sfp, up, wp, lp, shp, ehp, bh, n, nc, stream);
        else launch_fwd<16, 32, false>(qp, kp, vp, ap, bp, yp, sfp, up, wp, lp, shp, ehp, bh, n, nc, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (save_for_bwd) {
        return {y, sf, u_s, w_s, l_s, sh_s, eh_s};
    }
    return {y, sf};
}

std::vector<torch::Tensor> delta_fused_bwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor beta,
    torch::Tensor u_save,
    torch::Tensor w_save,
    torch::Tensor l_save,
    torch::Tensor sh_save,
    torch::Tensor eh_save,
    torch::Tensor dy,
    torch::Tensor ds_final,
    int chunk_size,
    bool has_dy,
    bool has_ds_final
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && a.is_cuda() && beta.is_cuda(), "Expected CUDA");
    const auto dev = q.device();
    TORCH_CHECK(k.device() == dev && v.device() == dev && a.device() == dev && beta.device() == dev &&
                u_save.device() == dev && w_save.device() == dev && l_save.device() == dev &&
                sh_save.device() == dev && eh_save.device() == dev, "Device mismatch");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 && k.scalar_type() == torch::kFloat32 &&
                v.scalar_type() == torch::kFloat32 && a.scalar_type() == torch::kFloat32 &&
                beta.scalar_type() == torch::kFloat32 && u_save.scalar_type() == torch::kFloat32 &&
                w_save.scalar_type() == torch::kFloat32 && l_save.scalar_type() == torch::kFloat32 &&
                sh_save.scalar_type() == torch::kFloat32 && eh_save.scalar_type() == torch::kFloat32,
                "Expected FP32 tensors");
    TORCH_CHECK(!q.is_neg() && !k.is_neg() && !v.is_neg() && !a.is_neg() && !beta.is_neg() &&
                !u_save.is_neg() && !w_save.is_neg() && !l_save.is_neg() && !sh_save.is_neg() && !eh_save.is_neg(),
                "Resolve lazy-negative views before invoking delta_fused_bwd");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() && a.is_contiguous() &&
                beta.is_contiguous() && u_save.is_contiguous() && w_save.is_contiguous() &&
                l_save.is_contiguous() && sh_save.is_contiguous() && eh_save.is_contiguous(),
                "Expected contiguous tensors");
    TORCH_CHECK(q.dim() == 3 && k.sizes() == q.sizes() && v.sizes() == q.sizes(), "Expected [BH, N, D] Q/K/V");
    TORCH_CHECK(a.dim() == 2 && beta.dim() == 2 && a.size(0) == q.size(0) && a.size(1) == q.size(1) &&
                beta.sizes() == a.sizes(), "Expected [BH, N] a/beta");

    const c10::cuda::CUDAGuard device_guard(dev);
    const int64_t bh64 = q.size(0);
    const int64_t n64 = q.size(1);
    const int64_t d64 = q.size(2);
    TORCH_CHECK(chunk_size == 16 || chunk_size == 32, "Supported chunk_size: 16 or 32");
    TORCH_CHECK(d64 == 32 || d64 == 64, "Supported head_dim D: 32 or 64");
    TORCH_CHECK(bh64 >= 1 && bh64 <= INT_MAX && n64 >= 1 && n64 <= INT_MAX - chunk_size, "Invalid BH/N range");

    const int64_t nc64 = (n64 + chunk_size - 1) / chunk_size;
    TORCH_CHECK(nc64 <= INT_MAX && bh64 * nc64 <= INT_MAX, "BH*NC exceeds int32 grid range");
    TORCH_CHECK(u_save.sizes() == torch::IntArrayRef({bh64, nc64, chunk_size, d64}) &&
                w_save.sizes() == torch::IntArrayRef({bh64, nc64, chunk_size, d64}) &&
                l_save.sizes() == torch::IntArrayRef({bh64, nc64, chunk_size, chunk_size}) &&
                sh_save.sizes() == torch::IntArrayRef({bh64, nc64, d64, d64}) &&
                eh_save.sizes() == torch::IntArrayRef({bh64, nc64, chunk_size, d64}),
                "Saved tensor shape mismatch");

    if (has_dy) {
        TORCH_CHECK(dy.is_cuda() && dy.device() == dev && dy.scalar_type() == torch::kFloat32 &&
                    !dy.is_neg() && dy.is_contiguous() && dy.sizes() == q.sizes(), "Invalid dy");
    }
    if (has_ds_final) {
        TORCH_CHECK(ds_final.is_cuda() && ds_final.device() == dev && ds_final.scalar_type() == torch::kFloat32 &&
                    !ds_final.is_neg() && ds_final.is_contiguous() &&
                    ds_final.sizes() == torch::IntArrayRef({bh64, d64, d64}), "Invalid ds_final");
    }

    const int bh = static_cast<int>(bh64);
    const int n = static_cast<int>(n64);
    const int d = static_cast<int>(d64);
    const int nc = static_cast<int>(nc64);

    auto dq = has_dy ? torch::empty_like(q) : torch::empty({0}, q.options());
    auto dk = torch::empty_like(k);
    auto dv = torch::empty_like(v);
    auto da = torch::empty_like(a);
    auto dbeta = torch::empty_like(beta);
    auto du_tmp = torch::empty({bh64, nc64, chunk_size, d64}, q.options());
    auto dw_tmp = torch::empty({bh64, nc64, chunk_size, d64}, q.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const float* dyp = has_dy ? dy.data_ptr<float>() : nullptr;
    const float* dsfp = has_ds_final ? ds_final.data_ptr<float>() : nullptr;
    float* dqp = has_dy ? dq.data_ptr<float>() : nullptr;

    if (chunk_size == 32 && d == 64) {
        launch_bwd<32, 64>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), a.data_ptr<float>(), beta.data_ptr<float>(),
            u_save.data_ptr<float>(), w_save.data_ptr<float>(), l_save.data_ptr<float>(),
            sh_save.data_ptr<float>(), eh_save.data_ptr<float>(), dyp, dsfp,
            dqp, dk.data_ptr<float>(), dv.data_ptr<float>(), da.data_ptr<float>(), dbeta.data_ptr<float>(),
            du_tmp.data_ptr<float>(), dw_tmp.data_ptr<float>(), bh, n, nc, has_dy, has_ds_final, stream
        );
    } else if (chunk_size == 32 && d == 32) {
        launch_bwd<32, 32>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), a.data_ptr<float>(), beta.data_ptr<float>(),
            u_save.data_ptr<float>(), w_save.data_ptr<float>(), l_save.data_ptr<float>(),
            sh_save.data_ptr<float>(), eh_save.data_ptr<float>(), dyp, dsfp,
            dqp, dk.data_ptr<float>(), dv.data_ptr<float>(), da.data_ptr<float>(), dbeta.data_ptr<float>(),
            du_tmp.data_ptr<float>(), dw_tmp.data_ptr<float>(), bh, n, nc, has_dy, has_ds_final, stream
        );
    } else if (chunk_size == 16 && d == 64) {
        launch_bwd<16, 64>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), a.data_ptr<float>(), beta.data_ptr<float>(),
            u_save.data_ptr<float>(), w_save.data_ptr<float>(), l_save.data_ptr<float>(),
            sh_save.data_ptr<float>(), eh_save.data_ptr<float>(), dyp, dsfp,
            dqp, dk.data_ptr<float>(), dv.data_ptr<float>(), da.data_ptr<float>(), dbeta.data_ptr<float>(),
            du_tmp.data_ptr<float>(), dw_tmp.data_ptr<float>(), bh, n, nc, has_dy, has_ds_final, stream
        );
    } else {
        launch_bwd<16, 32>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), a.data_ptr<float>(), beta.data_ptr<float>(),
            u_save.data_ptr<float>(), w_save.data_ptr<float>(), l_save.data_ptr<float>(),
            sh_save.data_ptr<float>(), eh_save.data_ptr<float>(), dyp, dsfp,
            dqp, dk.data_ptr<float>(), dv.data_ptr<float>(), da.data_ptr<float>(), dbeta.data_ptr<float>(),
            du_tmp.data_ptr<float>(), dw_tmp.data_ptr<float>(), bh, n, nc, has_dy, has_ds_final, stream
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv, da, dbeta};
}
"""

CPP_DECLS = r"""
std::vector<torch::Tensor> delta_fused_fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor beta,
    int chunk_size,
    bool save_for_bwd
);
std::vector<torch::Tensor> delta_fused_bwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor beta,
    torch::Tensor u_save,
    torch::Tensor w_save,
    torch::Tensor l_save,
    torch::Tensor sh_save,
    torch::Tensor eh_save,
    torch::Tensor dy,
    torch::Tensor ds_final,
    int chunk_size,
    bool has_dy,
    bool has_ds_final
);
"""

_DELTA_MODS: dict[tuple[int, int], object] = {}


def _get_delta_ext(device: torch.device | None = None):
    if getattr(torch.version, "hip", None) is not None or not torch.cuda.is_available():
        raise RuntimeError("Fused CUDA Delta extension requires an NVIDIA CUDA GPU")
    dev = device if (device is not None and device.type == "cuda") else torch.device("cuda")
    cap = torch.cuda.get_device_capability(dev)
    if cap in _DELTA_MODS:
        return _DELTA_MODS[cap]
    maj, min_ = cap
    arch_flag = f"-gencode=arch=compute_{maj}{min_},code=sm_{maj}{min_}"
    mod = load_inline(
        name=f"chord_delta_fused_v2_sm{maj}{min_}",
        cpp_sources=CPP_DECLS,
        cuda_sources=CUDA_DELTA_FUSED_SRC,
        functions=["delta_fused_fwd", "delta_fused_bwd"],
        extra_cuda_cflags=["-O3", arch_flag, "--expt-relaxed-constexpr"],
        verbose=False,
    )
    _DELTA_MODS[cap] = mod
    return mod


def _to_fp32_clean(t: torch.Tensor) -> torch.Tensor:
    return t.resolve_neg().resolve_conj().to(torch.float32).contiguous()


def _can_use_cuda_delta(q, k, v, a, beta, chunk_size: int) -> bool:
    if getattr(torch.version, "hip", None) is not None or (not q.is_cuda):
        return False
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        return False
    if a.shape != q.shape[:3] or beta.shape != q.shape[:3]:
        return False
    if not (k.device == q.device and v.device == q.device and a.device == q.device and beta.device == q.device):
        return False
    c, n, d = int(chunk_size), q.size(2), q.size(-1)
    return q.size(0) > 0 and q.size(1) > 0 and n > 0 and c in (16, 32) and d in (32, 64)


class _CudaFusedDeltaFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, a, beta, chunk_size: int):
        bsz, heads, n, d = q.shape
        bh = bsz * heads
        q_f = _to_fp32_clean(q).reshape(bh, n, d)
        k_f = _to_fp32_clean(k).reshape(bh, n, d)
        v_f = _to_fp32_clean(v).reshape(bh, n, d)
        a_f = _to_fp32_clean(a).reshape(bh, n)
        b_f = _to_fp32_clean(beta).reshape(bh, n)

        ext = _get_delta_ext(q.device)
        y_f, sf_f, u_s, w_s, l_s, sh_s, eh_s = ext.delta_fused_fwd(
            q_f, k_f, v_f, a_f, b_f, int(chunk_size), True
        )
        ctx.save_for_backward(q_f, k_f, v_f, a_f, b_f, u_s, w_s, l_s, sh_s, eh_s)
        ctx.shape_info = (bsz, heads, n, d, int(chunk_size))
        ctx.dtypes = (q.dtype, k.dtype, v.dtype, a.dtype, beta.dtype)
        ctx.set_materialize_grads(False)
        return y_f.view(bsz, heads, n, d), sf_f.view(bsz, heads, d, d)

    @staticmethod
    def backward(ctx, dy, ds_final):
        if dy is None and ds_final is None:
            return None, None, None, None, None, None
        q_f, k_f, v_f, a_f, b_f, u_s, w_s, l_s, sh_s, eh_s = ctx.saved_tensors
        bsz, heads, n, d, chunk_size = ctx.shape_info
        bh = bsz * heads
        has_dy = dy is not None
        has_dsf = ds_final is not None
        dummy = torch.empty((0,), device=q_f.device, dtype=torch.float32)
        dy_f = _to_fp32_clean(dy).reshape(bh, n, d) if has_dy else dummy
        dsf_f = _to_fp32_clean(ds_final).reshape(bh, d, d) if has_dsf else dummy

        ext = _get_delta_ext(q_f.device)
        dq_f, dk_f, dv_f, da_f, db_f = ext.delta_fused_bwd(
            q_f, k_f, v_f, a_f, b_f, u_s, w_s, l_s, sh_s, eh_s,
            dy_f, dsf_f, chunk_size, has_dy, has_dsf,
        )
        qt, kt, vt, at, bt = ctx.dtypes
        need = ctx.needs_input_grad
        dq = dq_f.view(bsz, heads, n, d).to(qt) if (has_dy and need[0]) else None
        dk = dk_f.view(bsz, heads, n, d).to(kt) if need[1] else None
        dv = dv_f.view(bsz, heads, n, d).to(vt) if need[2] else None
        da = da_f.view(bsz, heads, n).to(at) if need[3] else None
        db = db_f.view(bsz, heads, n).to(bt) if need[4] else None
        return dq, dk, dv, da, db, None


def cuda_chunkwise_gated_delta(q, k, v, a, beta, chunk_size=32, *, return_state=False):
    """Fused Stage A + Stage B CUDA C++ chunked triangular Gated Delta (exact FP32)."""
    c = int(chunk_size)
    if not _can_use_cuda_delta(q, k, v, a, beta, c):
        return v61.chunkwise_gated_delta(q, k, v, a, beta, chunk_size=c, return_state=return_state)

    with md.autocast_fp16(False):
        need_grad = torch.is_grad_enabled() and any(
            t.requires_grad for t in (q, k, v, a, beta)
        )
        if need_grad:
            y, s_final = _CudaFusedDeltaFunction.apply(q, k, v, a, beta, c)
        else:
            bsz, heads, n, d = q.shape
            bh = bsz * heads
            q_f = _to_fp32_clean(q).reshape(bh, n, d)
            k_f = _to_fp32_clean(k).reshape(bh, n, d)
            v_f = _to_fp32_clean(v).reshape(bh, n, d)
            a_f = _to_fp32_clean(a).reshape(bh, n)
            b_f = _to_fp32_clean(beta).reshape(bh, n)
            ext = _get_delta_ext(q.device)
            y_f, sf_f = ext.delta_fused_fwd(q_f, k_f, v_f, a_f, b_f, c, False)
            y = y_f.view(bsz, heads, n, d)
            s_final = sf_f.view(bsz, heads, d, d)
        if return_state:
            return y, s_final.mT
        return y


# =============================================================================
# Per-Instance Ownership-Tracked Patching (Compatible with WMMA + Triton)
# =============================================================================

def _cuda_delta_mixer_forward(self, x, route, v0=None):
    """Per-instance MixerV65.forward dispatching Delta to fused Stage A+B CUDA C++."""
    if x.size(0) == 0 or x.size(1) == 0:
        return self.wo(x)
    q_raw, k_raw, v_raw = self.wqkv(x).chunk(3, dim=-1)
    if v0 is not None and self.v0_logit is not None:
        lam = self.v0_logit.float().sigmoid()[None, :, None, None]
        v_split = (1.0 - lam) * self.split(v_raw).float() + lam * self.split(v0).float()
        v_raw_eff = v_split.transpose(1, 2).reshape_as(v_raw).to(v_raw.dtype)
    else:
        v_raw_eff = v_raw
    q = self.split(q_raw)
    k = self.split(self.key_conv(k_raw) if self.key_conv is not None else k_raw)
    v = self.split(v_raw_eff)
    window = self.window_read(q, k, v, k_raw)

    if self.delta_q_conv is not None:
        qd = self.split(self.delta_q_conv(q_raw))
        kd = self.split(self.delta_k_conv(k_raw))
        vd = self.split(self.delta_v_conv(v_raw_eff))
    else:
        qd, kd, vd = q, k, v

    with md.autocast_fp16(False):
        a_raw, beta_raw = self.delta_gates(x.float()).transpose(1, 2).chunk(2, dim=1)
        a = v65.CAP * a_raw.sigmoid()
        beta = v65.BETA_MAX * beta_raw.sigmoid()
        q_norm = F.normalize(qd.float(), dim=-1, eps=1e-6)
        k_norm = F.normalize(kd.float(), dim=-1, eps=1e-6)
        v_ball = v62._soft_ball(vd.float())
        if self.delta_lag_keys:
            k_write = F.pad(k_norm[:, :, :-1], (0, 0, 1, 0))
            beta_write = F.pad(beta[:, :, 1:], (1, 0))
        else:
            k_write = k_norm
            beta_write = beta
    if self.delta_solver == "triangular" and _can_use_cuda_delta(
        q_norm, k_write, v_ball, a, beta_write, self.chunk_size
    ):
        delta = cuda_chunkwise_gated_delta(
            q_norm, k_write, v_ball, a, beta_write, chunk_size=self.chunk_size, return_state=False
        )
    else:
        delta = v63.chunkwise_gated_delta_v63(
            q_norm, k_write, v_ball, a, beta_write, self.chunk_size, solver=self.delta_solver
        )
    with md.autocast_fp16(False):
        delta = self.delta_norm(delta).transpose(1, 2).reshape_as(x)
        delta = self.delta_gate(x.float()) * delta
        mixed = window.transpose(1, 2).reshape_as(x) + delta
    if self.pointer is not None and route is not None:
        mixed = mixed + self.pointer(x, route)
    return self.wo(mixed.to(x.dtype))


def enable_cuda_delta_fused(model: nn.Module) -> dict:
    """Patch only Gated Delta on a `ChordV65` model to use fused CUDA Stage A+B."""
    counts = {"delta_cuda": 0}
    for mod in model.modules():
        if isinstance(mod, v65.MixerV65):
            if mod.delta_solver == "triangular" and mod.chunk_size in (16, 32) and mod.d in (32, 64):
                tc65._patch_owned_attr(mod, "forward", types.MethodType(_cuda_delta_mixer_forward, mod))
                counts["delta_cuda"] += 1
    if counts["delta_cuda"] > 0:
        for mod in model.modules():
            if isinstance(mod, v65.ChordV65):
                if "_triton_use_rails" not in mod.__dict__:
                    tc65._patch_owned_attr(mod, "_triton_use_rails", False)
                if "advance" not in mod.__dict__:
                    tc65._patch_owned_attr(mod, "advance", types.MethodType(tc65._chord_bound_advance, mod))
        tc65._bump_replay_dispatch_version(model)
    return counts


def enable_chord_v65_full_accelerated(model: nn.Module, *, window_block: int = 16) -> dict:
    """Enable the full fused stack: CUDA WMMA Clos-3 + Fused CUDA Delta (A+B) +
    Zero-Spill Triton Window + Triton Checked Q30 Rails.

    Order matters: WMMA is installed first (`also_enable_triton_others=False` sets
    `_triton_use_rails=False`), then Triton Window + Checked Q30 Rails sets
    `_triton_use_rails=True` without touching WMMA Clos-3 (`use_clos3=False`), and
    finally Fused CUDA Delta patches `MixerV65.forward` while preserving rails.
    """
    if tc65.HAS_TRITON and window_block not in (16, 32):
        raise ValueError(f"window_block must be 16 or 32, got {window_block}")
    counts = {"clos3_wmma": 0, "delta_cuda": 0, "window": 0, "rails": 0}
    wm_c = wmma65.enable_cuda_clos3_wmma(model, also_enable_triton_others=False)
    counts["clos3_wmma"] = wm_c["clos3_wmma"]
    if tc65.HAS_TRITON:
        tc_c = tc65.enable_triton_v65(
            model,
            use_clos3=False,
            use_window=True,
            use_delta=False,
            use_rails=True,
            window_block=window_block,
        )
        counts["window"] = tc_c["window"]
        counts["rails"] = tc_c["rails"]
    dl_c = enable_cuda_delta_fused(model)
    counts["delta_cuda"] = dl_c["delta_cuda"]
    return counts


disable_chord_v65_accelerated = tc65.disable_triton_v65


# =============================================================================
# Self-Test & Benchmark Suite
# =============================================================================

def _self_test():
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        print(json.dumps({"status": "SKIPPED_NO_NVIDIA_CUDA"}))
        return
    device = torch.device("cuda")
    torch.manual_seed(4099)
    _get_delta_ext(device)

    report = {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(device)),
    }

    delta_res = {}
    for c_sz, d_dim, n_len, resets in (
        (32, 64, 1, ()),
        (32, 64, 31, (0, 14)),
        (32, 64, 32, (0, 31)),
        (32, 64, 33, (31, 32)),
        (32, 64, 77, (0, 15, 31, 32, 64)),
        (32, 32, 77, (0, 31, 32)),
        (16, 64, 49, (0, 15, 16, 48)),
        (16, 32, 37, (0, 15, 16)),
    ):
        q = F.normalize(torch.randn(2, 4, n_len, d_dim, device=device), dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(2, 4, n_len, d_dim, device=device), dim=-1).requires_grad_(True)
        v = torch.randn(2, 4, n_len, d_dim, device=device, requires_grad=True)
        a_raw = 0.9995 * torch.sigmoid(torch.randn(2, 4, n_len, device=device) + 2.0)
        for rp in resets:
            a_raw[:, :, rp] = 0.0
        a = a_raw.detach().requires_grad_(True)
        beta = (1.5 * torch.sigmoid(torch.randn(2, 4, n_len, device=device))).detach().requires_grad_(True)

        q2, k2, v2, a2, b2 = (t.detach().clone().requires_grad_(True) for t in (q, k, v, a, beta))
        go = torch.randn(2, 4, n_len, d_dim, device=device)
        gs = torch.randn(2, 4, d_dim, d_dim, device=device)

        y_ref, sf_ref = v61.chunkwise_gated_delta(q, k, v, a, beta, chunk_size=c_sz, return_state=True)
        (y_ref * go).sum().add((sf_ref * gs).sum()).backward()

        y_cu, sf_cu = cuda_chunkwise_gated_delta(q2, k2, v2, a2, b2, chunk_size=c_sz, return_state=True)
        (y_cu * go).sum().add((sf_cu * gs).sum()).backward()

        fwd_err = max(
            float((y_ref.detach() - y_cu.detach()).abs().max()),
            float((sf_ref.detach() - sf_cu.detach()).abs().max()),
        )
        bwd_err = max(
            float((t1.grad - t2.grad).abs().max())
            for t1, t2 in ((q, q2), (k, k2), (v, v2), (a, a2), (beta, b2))
        )
        assert fwd_err < 1e-5 and bwd_err < 5e-5, (c_sz, d_dim, n_len, fwd_err, bwd_err)

        # Bit-exact parity between SAVE_FOR_BWD=False (no-grad) and SAVE_FOR_BWD=True!
        with torch.no_grad():
            y_ng, sf_ng = cuda_chunkwise_gated_delta(q2, k2, v2, a2, b2, chunk_size=c_sz, return_state=True)
        assert torch.equal(y_cu.detach(), y_ng) and torch.equal(sf_cu.detach(), sf_ng), (
            f"No-grad vs grad forward mismatch at C={c_sz}, D={d_dim}, N={n_len}"
        )

        # State-only loss must leave q.grad == None and match eager k/v/a/beta grads!
        qs, ks, vs, as_, bs = (t.detach().clone().requires_grad_(True) for t in (q, k, v, a, beta))
        qs_r, ks_r, vs_r, as_r, bs_r = (t.detach().clone().requires_grad_(True) for t in (q, k, v, a, beta))
        _, sf_so_r = v61.chunkwise_gated_delta(qs_r, ks_r, vs_r, as_r, bs_r, chunk_size=c_sz, return_state=True)
        (sf_so_r * gs).sum().backward()
        _, sf_so = cuda_chunkwise_gated_delta(qs, ks, vs, as_, bs, chunk_size=c_sz, return_state=True)
        (sf_so * gs).sum().backward()
        assert qs.grad is None, f"Expected qs.grad is None for state-only loss, got {qs.grad}"
        so_err = max(
            float((t1.grad - t2.grad).abs().max())
            for t1, t2 in ((ks_r, ks), (vs_r, vs), (as_r, as_), (bs_r, bs))
        )
        assert so_err < 5e-5, (c_sz, d_dim, n_len, so_err)

        # y-only loss (production MixerV65 path: HAS_DY=True, HAS_DS_FINAL=False)
        qy, ky, vy, ay, by = (t.detach().clone().requires_grad_(True) for t in (q, k, v, a, beta))
        qy_r, ky_r, vy_r, ay_r, by_r = (t.detach().clone().requires_grad_(True) for t in (q, k, v, a, beta))
        y_yo_r = v61.chunkwise_gated_delta(qy_r, ky_r, vy_r, ay_r, by_r, chunk_size=c_sz, return_state=False)
        (y_yo_r * go).sum().backward()
        y_yo = cuda_chunkwise_gated_delta(qy, ky, vy, ay, by, chunk_size=c_sz, return_state=False)
        (y_yo * go).sum().backward()
        yo_err = max(
            float((t1.grad - t2.grad).abs().max())
            for t1, t2 in ((qy_r, qy), (ky_r, ky), (vy_r, vy), (ay_r, ay), (by_r, by))
        )
        assert yo_err < 5e-5, (c_sz, d_dim, n_len, yo_err)

        delta_res[f"C{c_sz}_D{d_dim}_N{n_len}"] = {
            "fwd": round(fwd_err, 7),
            "bwd": round(bwd_err, 7),
            "y_only_bwd": round(yo_err, 7),
            "state_only_bwd": round(so_err, 7),
            "nohist_bit_exact": True,
        }

    # Lazy-negative view test + C=64 eager fallback
    q_n = torch.ops.aten._neg_view.default(torch.randn(1, 2, 40, 64, device=device))
    k_n = F.normalize(torch.randn(1, 2, 40, 64, device=device), dim=-1)
    v_n = torch.randn(1, 2, 40, 64, device=device)
    a_n = 0.99 * torch.sigmoid(torch.randn(1, 2, 40, device=device))
    b_n = torch.sigmoid(torch.randn(1, 2, 40, device=device))
    assert q_n.is_contiguous() and q_n.is_neg()
    assert float((cuda_chunkwise_gated_delta(q_n, k_n, v_n, a_n, b_n, 32) -
                  v61.chunkwise_gated_delta(q_n, k_n, v_n, a_n, b_n, 32)).abs().max()) < 1e-5
    assert torch.equal(
        cuda_chunkwise_gated_delta(k_n, k_n, v_n, a_n, b_n, 64),
        v61.chunkwise_gated_delta(k_n, k_n, v_n, a_n, b_n, 64),
    )
    # Adversarial ill-conditioned collinear-key / alternating-value stress test vs FP64 oracle
    u_dir = F.normalize(torch.randn(1, 2, 1, 64, device=device), dim=-1)
    q_st = u_dir.expand(1, 2, 64, 64).clone().requires_grad_(True)
    k_st = u_dir.expand(1, 2, 64, 64).clone().requires_grad_(True)
    alt = torch.where((torch.arange(64, device=device) % 2) == 0, 1.0, -1.0).view(1, 1, 64, 1)
    v_st = (alt * u_dir).clone().requires_grad_(True)
    a_st = torch.full((1, 2, 64), 0.9995, device=device, requires_grad=True)
    b_st = torch.full((1, 2, 64), 2.0, device=device, requires_grad=True)
    go_st = torch.randn(1, 2, 64, 64, device=device)
    gs_st = torch.randn(1, 2, 64, 64, device=device)
    y_st, sf_st = cuda_chunkwise_gated_delta(q_st, k_st, v_st, a_st, b_st, chunk_size=32, return_state=True)
    (y_st * go_st).sum().add((sf_st * gs_st).sum()).backward()
    q64, k64, v64, a64, b64 = (t.detach().double().requires_grad_(True) for t in (q_st, k_st, v_st, a_st, b_st))
    state64 = q64.new_zeros(1, 2, 64, 64)
    reads64 = []
    for qt, kt, vt, at, bt in zip(*(x.unbind(2) for x in (q64, k64, v64, a64, b64))):
        reads64.append((state64 @ qt.unsqueeze(-1)).squeeze(-1))
        dec64 = at[..., None, None] * state64
        err64 = vt.unsqueeze(-1) - dec64 @ kt.unsqueeze(-1)
        state64 = dec64 + (bt[..., None, None] * err64) @ kt.unsqueeze(-2)
    y64 = torch.stack(reads64, 2)
    (y64 * go_st.double()).sum().add((state64 * gs_st.double()).sum()).backward()
    stress_fwd_rel = max(
        tc65._rel_err(y64.detach(), y_st.detach()),
        tc65._rel_err(state64.detach(), sf_st.detach()),
    )
    stress_bwd_rel = max(
        tc65._rel_err(t64.grad, t32.grad)
        for t64, t32 in ((q64, q_st), (k64, k_st), (v64, v_st), (a64, a_st), (b64, b_st))
    )
    assert stress_fwd_rel < 1e-4 and stress_bwd_rel < 1e-4, (stress_fwd_rel, stress_bwd_rel)
    delta_res["collinear_fp64_stress"] = {
        "fwd_rel": round(stress_fwd_rel, 7),
        "bwd_rel": round(stress_bwd_rel, 7),
    }

    delta_res["guards_neg_c64"] = "PASS"
    report["delta_fused"] = delta_res

    # End-to-end full accelerated ChordV65 AMP FP16 (WMMA + Fused Delta + Triton Window/Rails)
    torch.manual_seed(4099)
    m_ref = v65.ChordV65(256, 256, 2, 4, 256).to(device)
    m_acc = copy.deepcopy(m_ref)
    pinfo = enable_chord_v65_full_accelerated(m_acc)
    assert bool(getattr(m_acc, "_triton_use_rails", False)) is bool(tc65.HAS_TRITON), (
        f"Expected _triton_use_rails=={tc65.HAS_TRITON}, got {getattr(m_acc, '_triton_use_rails', None)}"
    )
    ids = torch.randint(0, 256, (2, 96), device=device)
    targets = torch.randint(0, 256, (2, 96), device=device)
    with md.autocast_fp16(True):
        l_ref = m_ref(ids)
        l_acc = m_acc(ids)
        F.cross_entropy(l_ref.float().reshape(-1, 256), targets.reshape(-1)).backward()
        F.cross_entropy(l_acc.float().reshape(-1, 256), targets.reshape(-1)).backward()
    rev_stats = dict(m_acc.last_reversible_stats)
    assert rev_stats.get("packed_end") is True and rev_stats.get("forward_fallbacks") == 0 and rev_stats.get("backward_fallbacks") == 0
    ref_named = list(m_ref.named_parameters())
    acc_named = list(m_acc.named_parameters())
    assert [n for n, _ in ref_named] == [n for n, _ in acc_named], "Parameter names diverged"
    grad_rels = []
    for (n1, p1), (_, p2) in zip(ref_named, acc_named):
        assert (p1.grad is None) == (p2.grad is None), f"Grad presence mismatch on {n1}"
        if p1.grad is not None:
            grad_rels.append(tc65._rel_err(p1.grad, p2.grad))
    with md.autocast_fp16(True):
        st0_q = v65.quantize_checked(m_acc.emb(ids))
        rt = v65.suffix_backoff_plan(ids)
        st0 = v65.ChordState(v62.dequantize(st0_q), v62.dequantize(st0_q), st0_q.clone(), st0_q.clone(), ids, rt)
        st_end = m_acc.advance(st0)
        u_rec, v_rec = m_acc.invert(st_end.uq, st_end.vq, ids=ids, slots=rt)
    inv_changed = [int((u_rec != st0_q).sum()), int((v_rec != st0_q).sum())]
    e2e_diff = float((l_ref.detach().float() - l_acc.detach().float()).abs().max())
    assert inv_changed == [0, 0] and e2e_diff < 5e-3 and max(grad_rels) < 0.25, (
        e2e_diff, max(grad_rels), inv_changed
    )
    disable_chord_v65_accelerated(m_acc)

    # Mid-graph replay guard checks: (a) disable acceleration, (b) mutate mixer chunk_size, (c) mutate delta_lag_keys
    def _assert_replay_aborts(mutate_fn, label: str):
        m_g = copy.deepcopy(m_ref)
        enable_chord_v65_full_accelerated(m_g)
        with md.autocast_fp16(True):
            lg = m_g(ids)
        mutate_fn(m_g)
        aborted = False
        try:
            F.cross_entropy(lg.float().reshape(-1, 256), targets.reshape(-1)).backward()
        except RuntimeError as exc:
            assert "Reversible replay aborted" in str(exc), f"Unexpected RuntimeError in {label}: {exc}"
            aborted = True
        assert aborted, f"Expected replay guard RuntimeError on {label}"

    _assert_replay_aborts(disable_chord_v65_accelerated, "mid-graph disable")
    _assert_replay_aborts(lambda m: setattr(m.blocks[0].mixer, "chunk_size", 16), "mid-graph chunk_size mutation")
    _assert_replay_aborts(lambda m: setattr(m.blocks[0].mixer, "delta_lag_keys", True), "mid-graph delta_lag_keys mutation")
    report["e2e_full_accelerated_amp"] = {
        "patched": pinfo,
        "triton_use_rails_active": bool(tc65.HAS_TRITON),
        "max_logit_diff": round(e2e_diff, 6),
        "max_param_grad_rel": round(max(grad_rels), 6),
        "grad_tensors_checked": len(grad_rels),
        "invert_changed_ints": inv_changed,
        "packed_end": rev_stats.get("packed_end"),
        "replay_guards": "PASS (disable + chunk_size + delta_lag_keys)",
        "fallbacks": 0,
    }
    print(json.dumps(report, indent=2))


def _benchmark():
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        print("NVIDIA CUDA required for benchmark")
        return
    import run_v65_benchmark as r65

    device = torch.device("cuda")
    _get_delta_ext(device)
    wmma65._get_wmma_ext(device)

    # 1. Isolated Delta micro-benchmark (1 layer: B=32, H=4, N=512, C=32, D=64, FP32)
    q = F.normalize(torch.randn(32, 4, 512, 64, device=device), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(32, 4, 512, 64, device=device), dim=-1).requires_grad_(True)
    v = torch.randn(32, 4, 512, 64, device=device, requires_grad=True)
    a = (0.9995 * torch.sigmoid(torch.randn(32, 4, 512, device=device) + 2.0)).detach().requires_grad_(True)
    beta = (1.5 * torch.sigmoid(torch.randn(32, 4, 512, device=device))).detach().requires_grad_(True)
    go = torch.randn(32, 4, 512, 64, device=device)

    def _time_delta(fn, do_bwd: bool):
        for _ in range(3):
            if do_bwd:
                y = fn(q, k, v, a, beta, chunk_size=32)
                y.backward(go)
                for t in (q, k, v, a, beta):
                    t.grad = None
            else:
                with torch.no_grad():
                    fn(q, k, v, a, beta, chunk_size=32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            if do_bwd:
                y = fn(q, k, v, a, beta, chunk_size=32)
                y.backward(go)
                for t in (q, k, v, a, beta):
                    t.grad = None
            else:
                with torch.no_grad():
                    fn(q, k, v, a, beta, chunk_size=32)
        torch.cuda.synchronize()
        return round(1000.0 * (time.perf_counter() - t0) / 10.0, 2)

    ms_e_ng = _time_delta(v61.chunkwise_gated_delta, False)
    ms_c_ng = _time_delta(cuda_chunkwise_gated_delta, False)
    ms_e_fb = _time_delta(v61.chunkwise_gated_delta, True)
    ms_c_fb = _time_delta(cuda_chunkwise_gated_delta, True)
    micro = {
        "fwd_nograd_eager_ms": ms_e_ng,
        "fwd_nograd_cuda_fused_ms": ms_c_ng,
        "fwd_nograd_speedup_x": round(ms_e_ng / ms_c_ng, 2),
        "fwd_bwd_eager_ms": ms_e_fb,
        "fwd_bwd_cuda_fused_ms": ms_c_fb,
        "fwd_bwd_speedup_x": round(ms_e_fb / ms_c_fb, 2),
    }

    # 2. Full ChordV65 prose-scale benchmark (d=256, L=6, N=512, B=32, AMP FP16, 10 timed steps)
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
        ("ChordV65_wmma_plus_triton", "ChordV65", "wmma_triton"),
        ("ChordV65_full_cuda_wmma_delta_triton", "ChordV65", "full_acc"),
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
        if mode == "wmma_triton":
            pinfo = wmma65.enable_cuda_clos3_wmma(m, also_enable_triton_others=True)
        elif mode == "full_acc":
            pinfo = enable_chord_v65_full_accelerated(m)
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

    print("DELTA_FUSED_BENCHMARK:", json.dumps({"delta_1layer_micro": micro, "e2e_prose_scale": e2e}, indent=2))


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
