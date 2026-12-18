# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v7.0 / v7.2 Standalone KL <= 0.05 Healing Engine (`healing_engine_v70.py`).

Implements a memory-bounded, Tesla-T4-safe (`14.56 GiB`, even at `d = 768` / `896`)
FP16-mixed-precision healing engine built strictly atop the frozen Chord v7.0 stack
(`chord_v70_macroblock.py`, `cuda_v70_megakernel.py`, and `ChunkedVocabO6Optimizer`
from `pilot_qwen35_0p8b_v70.py`) with ZERO modifications to any frozen file:

  1. **SM 7.5 FP16 Mixed Precision & Native FP16 Vocab Weights (`#535`):**
     - Defaults to `amp_dtype="fp16"` and `fp16_vocab_weights=True` on CUDA (`"none"` /
       `False` on CPU): FP32 master core weights + `torch.amp.autocast("cuda", float16)`
       for 65-TFLOPS SM 7.5 Tensor Cores, strictly FP32 `L_hid` MSE and streamed chunked
       vocab log-softmax/KL/CE (zero `exp()` overflow!), and native FP16 `embed_tokens` +
       `lm_head` (`2 B` wt + `2 B` grad + `4 B` FP32 O6 momentum -> `~1.5 GiB` VRAM saved
       on `V = 248,320`!) routed natively through frozen `v70_chunked_vocab_o6_step_cuda`.
     - Bounded dynamic FP16 loss scaler starting at `fp16_init_scale = 512.0`
       (`growth_interval = 200`, `min_scale = 1.0`, `max_consecutive_skips = 8`): scales
       microbatch losses by `scale / grad_accum_steps`, validates buffers preflight once per
       step, tracks `scaler_overflow_skips` separately from `o6_guard_skips`, and logs every
       skip while failing closed on scale collapse (`< min_scale`) or `> 8` consecutive skips.
  2. **Exact Global-Denominator Gradient Accumulation (`grad_accum_steps`, e.g. `32 x 128 = 4,096`
     tokens/step):** Streamed chunked LM-head KL + same-document CE backward (`0` `[B, T, V]`
     materialization on `V = 248,320`) combined with per-token normalized layerwise macro-block
     hidden distillation `L_hid` so `accum=K, bs=1` matches `accum=1, bs=K` algebraically.
  3. **Lightweight Forward-Hook Layerwise Hidden Distillation (`L_hid`):** Captures every
     `teacher.macro_blocks[m]` & `student.macro_blocks[m]` output via `register_forward_hook`
     with `return_trace=False` (ZERO `S_states` retention, SM 7.5 megakernel active, ZERO leaked
     hooks under `BaseException`), smoothly decayed via cosine/linear/constant schedule.
  4. **Warmup + Cosine LR Schedule over Guarded `ChunkedVocabO6Optimizer`:** Exact `4.0 B/param`
     persistent state, `0` AdamW groups, `max_rect_group_params <= 4` T4 VRAM chunking,
     pre-step fail-closed CUDA VRAM budget guard (both megakernel and fallback paths!), and
     caller-safe megakernel hook ownership.
  5. **Target-KL Early Stopping & Atomic Best-Val-KL Checkpointing:** Tracks exact
     `steps_to_target_kl` & `tokens_to_target_kl`, writes atomic best/periodic checkpoints, and
     cleanly restores best-val-KL weights (preserving tied-embedding pointer identity!).
  6. **Diverse Document-Disjoint Streaming Healing Corpus Loader (`load_diverse_healing_stream`):**
     Supports `wikitext2`, `wikitext103` (`~103M` tokens), and streaming `fineweb_edu`
     (`sample-10BT`) with normalized SHA-256 validation-article exclusion and monotonic `doc_ids`.
  7. **Optional Zero-Optimizer-State Low-Rank Hashed N-Gram Residual Corrector
     (`LowRankHashedNGramResidual`, implementing `Chord.V72` `NGramTrainingBoundsV72`):**
     Column-orthonormal rank-`r` basis `U` (`lowrank_variance_projection`), exact closed-form
     Gauss-Seidel KL majorizer refresh with empirical-Bayes shrinkage `n / (n + l)` (`fiber_ridge`,
     `risk_strict`, `refresh`), unscaled dropout `p` + deterministic `(1 - p)` deployment
     (`dropout`, `backbone`, `deploy_le`), and `0 B/param` optimizer moment overhead (`state_split`).
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Mapping
import contextlib
import ctypes
from dataclasses import asdict, dataclass
import gc
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any, Callable, Iterable, Iterator, Sequence
import weakref

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
V70_DIR = Path(__file__).resolve().parent
V67_DIR = REPO_ROOT / "benchmarks" / "v6_7_colab"
V65_DIR = REPO_ROOT / "benchmarks" / "v6_5_colab"
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
for _path in (V70_DIR, V67_DIR, V65_DIR, V61_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import chord_v70_macroblock as mb70  # noqa: E402


# ============================================================================
# SECTION 0: Lazy Sibling Module Loaders (Zero Circular Imports, Dual Import)
# ============================================================================


def _import_sibling_lazy(bare_name: str, pkg_prefix: str = "benchmarks.v7_0_transport") -> Any:
    """Import a sibling v7.0 module cleanly under both bare and package-qualified imports."""
    pkg_name = f"{pkg_prefix}.{bare_name}"
    if bare_name in sys.modules:
        return sys.modules[bare_name]
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    if str(V70_DIR) not in sys.path:
        sys.path.insert(0, str(V70_DIR))
    return importlib.import_module(bare_name)


def _import_pilot_v70() -> Any:
    return _import_sibling_lazy("pilot_qwen35_0p8b_v70")


def _import_megakernel_v70() -> Any:
    return _import_sibling_lazy("cuda_v70_megakernel")


# ============================================================================
# SECTION 0B: Fused BF16->FP32 Chunked KL+CE+Analytic-Grad CUDA Kernel (`#634`)
# ============================================================================

_FUSED_BF16_KL_CE_CUDA_DEV_SRC = r"""
__device__ __forceinline__ float bf16_bits_to_f32(unsigned short u) {
    return __uint_as_float(((unsigned int)u) << 16);
}

__device__ __forceinline__ unsigned short f32_to_bf16_bits(float f) {
    unsigned int x = __float_as_uint(f);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        return (unsigned short)((x >> 16) | 0x0040u);
    }
    unsigned int lsb = (x >> 16) & 1u;
    unsigned int bias = 0x00007FFFu + lsb;
    return (unsigned short)((x + bias) >> 16);
}

__device__ __forceinline__ void neumaier_add_f32(float& sum, float& comp, float x) {
    float t = sum + x;
    if (fabsf(sum) >= fabsf(x)) {
        comp += (sum - t) + x;
    } else {
        comp += (x - t) + sum;
    }
    sum = t;
}

__device__ __forceinline__ void online_push_f32(int& has_val, float& m, float& s, float& c, float x) {
    if (!has_val) {
        has_val = 1;
        m = x;
        s = 1.0f;
        c = 0.0f;
        return;
    }
    if (x > m) {
        float sc = expf(m - x);
        s = s * sc;
        c = c * sc;
        neumaier_add_f32(s, c, 1.0f);
        m = x;
    } else {
        neumaier_add_f32(s, c, expf(x - m));
    }
}

__device__ __forceinline__ void online_merge_f32(float& m1, float& s1, float m2, float s2) {
    if (s2 <= 0.0f) return;
    if (s1 <= 0.0f) {
        m1 = m2;
        s1 = s2;
        return;
    }
    if (m2 > m1) {
        s1 = s1 * expf(m1 - m2) + s2;
        m1 = m2;
    } else {
        s1 = s1 + s2 * expf(m2 - m1);
    }
}

extern "C" __global__ void chord_v70_fused_bf16_kl_ce_grad_kernel(
    const unsigned short* __restrict__ zt_all,
    const unsigned short* __restrict__ zs_all,
    const long long* __restrict__ targets,
    unsigned short* __restrict__ gz_all,
    double* __restrict__ kl_out,
    double* __restrict__ ce_out,
    int* __restrict__ bad_flag,
    long long C,
    long long V,
    float kl_scale,
    float ce_scale,
    float grad_scale,
    int has_kl,
    int has_ce
) {
    constexpr int BLOCK_THREADS = 256;
    constexpr int N_WARPS = BLOCK_THREADS >> 5;
    static_assert(N_WARPS == 8, "Expected 8 warps per block");

    const long long r = (long long)blockIdx.x;
    if (r >= C) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const long long row_off = r * V;
    const unsigned short* zt_row = zt_all + row_off;
    const unsigned short* zs_row = zs_all + row_off;
    unsigned short* gz_row = gz_all + row_off;

    const long long tgt = (has_ce && targets != nullptr) ? targets[r] : -100LL;
    const int valid_ce = (has_ce && tgt != -100LL) ? 1 : 0;
    int local_bad = (valid_ce && (tgt < 0LL || tgt >= V)) ? 1 : 0;

    int has_t = 0, has_s = 0;
    float mt = 0.0f, st = 0.0f, ct = 0.0f;
    float ms = 0.0f, ss = 0.0f, cs = 0.0f;

    const int vec2_ok =
        (((V & 1LL) == 0LL) &&
         ((((unsigned long long)zt_row) & 3ULL) == 0ULL) &&
         ((((unsigned long long)zs_row) & 3ULL) == 0ULL) &&
         ((((unsigned long long)gz_row) & 3ULL) == 0ULL)) ? 1 : 0;

    if (vec2_ok) {
        const long long V2 = V >> 1;
        const unsigned int* zt2 = (const unsigned int*)zt_row;
        const unsigned int* zs2 = (const unsigned int*)zs_row;
        for (long long v2 = (long long)tid; v2 < V2; v2 += (long long)BLOCK_THREADS) {
            unsigned int pt_u = zt2[v2];
            unsigned int ps_u = zs2[v2];
            float zt0 = bf16_bits_to_f32((unsigned short)(pt_u & 0xFFFFu));
            float zt1 = bf16_bits_to_f32((unsigned short)(pt_u >> 16));
            float zs0 = bf16_bits_to_f32((unsigned short)(ps_u & 0xFFFFu));
            float zs1 = bf16_bits_to_f32((unsigned short)(ps_u >> 16));
            if (!isfinite(zt0) || !isfinite(zt1) || !isfinite(zs0) || !isfinite(zs1)) {
                local_bad = 1;
            } else {
                online_push_f32(has_t, mt, st, ct, zt0);
                online_push_f32(has_t, mt, st, ct, zt1);
                online_push_f32(has_s, ms, ss, cs, zs0);
                online_push_f32(has_s, ms, ss, cs, zs1);
            }
        }
    } else {
        for (long long v = (long long)tid; v < V; v += (long long)BLOCK_THREADS) {
            float zt = bf16_bits_to_f32(zt_row[v]);
            float zs = bf16_bits_to_f32(zs_row[v]);
            if (!isfinite(zt) || !isfinite(zs)) {
                local_bad = 1;
            } else {
                online_push_f32(has_t, mt, st, ct, zt);
                online_push_f32(has_s, ms, ss, cs, zs);
            }
        }
    }

    float st_tot = has_t ? (st + ct) : 0.0f;
    float ss_tot = has_s ? (ss + cs) : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
        online_merge_f32(mt, st_tot, __shfl_down_sync(0xFFFFFFFFu, mt, off), __shfl_down_sync(0xFFFFFFFFu, st_tot, off));
        online_merge_f32(ms, ss_tot, __shfl_down_sync(0xFFFFFFFFu, ms, off), __shfl_down_sync(0xFFFFFFFFu, ss_tot, off));
        local_bad |= __shfl_down_sync(0xFFFFFFFFu, local_bad, off);
    }

    __shared__ float sm_mt[N_WARPS], sm_st[N_WARPS], sm_ms[N_WARPS], sm_ss[N_WARPS];
    __shared__ int sm_bad[N_WARPS];
    __shared__ float sm_lse_t, sm_lse_s;
    __shared__ int sm_row_bad;

    if (lane == 0) {
        sm_mt[warp] = mt;
        sm_st[warp] = st_tot;
        sm_ms[warp] = ms;
        sm_ss[warp] = ss_tot;
        sm_bad[warp] = local_bad;
    }
    __syncthreads();

    if (warp == 0) {
        float bm_t = (lane < N_WARPS) ? sm_mt[lane] : 0.0f;
        float bs_t = (lane < N_WARPS) ? sm_st[lane] : 0.0f;
        float bm_s = (lane < N_WARPS) ? sm_ms[lane] : 0.0f;
        float bs_s = (lane < N_WARPS) ? sm_ss[lane] : 0.0f;
        int b_bad = (lane < N_WARPS) ? sm_bad[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            online_merge_f32(bm_t, bs_t, __shfl_down_sync(0xFFFFFFFFu, bm_t, off), __shfl_down_sync(0xFFFFFFFFu, bs_t, off));
            online_merge_f32(bm_s, bs_s, __shfl_down_sync(0xFFFFFFFFu, bm_s, off), __shfl_down_sync(0xFFFFFFFFu, bs_s, off));
            b_bad |= __shfl_down_sync(0xFFFFFFFFu, b_bad, off);
        }
        if (lane == 0) {
            float lse_t = (bs_t > 0.0f) ? (bm_t + logf(bs_t)) : __uint_as_float(0x7FC00000u);
            float lse_s = (bs_s > 0.0f) ? (bm_s + logf(bs_s)) : __uint_as_float(0x7FC00000u);
            if (!isfinite(lse_t) || !isfinite(lse_s)) b_bad = 1;
            sm_lse_t = lse_t;
            sm_lse_s = lse_s;
            sm_row_bad = b_bad;
            if (b_bad) {
                atomicAdd(bad_flag, 1);
                kl_out[r] = 0.0;
                ce_out[r] = 0.0;
            }
        }
    }
    __syncthreads();

    if (sm_row_bad) {
        for (long long v = (long long)tid; v < V; v += (long long)BLOCK_THREADS) {
            gz_row[v] = (unsigned short)0u;
        }
        return;
    }

    const float lse_t = sm_lse_t;
    const float lse_s = sm_lse_s;
    float kl_sum = 0.0f, kl_comp = 0.0f;
    float ce_val = 0.0f;
    int bad2 = 0;

    if (vec2_ok) {
        const long long V2 = V >> 1;
        const unsigned int* zt2 = (const unsigned int*)zt_row;
        const unsigned int* zs2 = (const unsigned int*)zs_row;
        unsigned int* gz2 = (unsigned int*)gz_row;
        for (long long v2 = (long long)tid; v2 < V2; v2 += (long long)BLOCK_THREADS) {
            long long v0 = v2 << 1;
            long long v1 = v0 + 1;
            unsigned int pt_u = zt2[v2];
            unsigned int ps_u = zs2[v2];

            float lpt0 = bf16_bits_to_f32((unsigned short)(pt_u & 0xFFFFu)) - lse_t;
            float lps0 = bf16_bits_to_f32((unsigned short)(ps_u & 0xFFFFu)) - lse_s;
            float ps0 = expf(lps0);
            float g0 = 0.0f;
            if (has_kl) {
                float pt0 = expf(lpt0);
                if (pt0 > 0.0f) neumaier_add_f32(kl_sum, kl_comp, pt0 * (lpt0 - lps0));
                g0 += kl_scale * (ps0 - pt0);
            }
            if (valid_ce) {
                g0 += ce_scale * (ps0 - ((v0 == tgt) ? 1.0f : 0.0f));
                if (v0 == tgt) ce_val = -lps0;
            }
            g0 *= grad_scale;
            if (!isfinite(g0)) { bad2 = 1; g0 = 0.0f; }

            float lpt1 = bf16_bits_to_f32((unsigned short)(pt_u >> 16)) - lse_t;
            float lps1 = bf16_bits_to_f32((unsigned short)(ps_u >> 16)) - lse_s;
            float ps1 = expf(lps1);
            float g1 = 0.0f;
            if (has_kl) {
                float pt1 = expf(lpt1);
                if (pt1 > 0.0f) neumaier_add_f32(kl_sum, kl_comp, pt1 * (lpt1 - lps1));
                g1 += kl_scale * (ps1 - pt1);
            }
            if (valid_ce) {
                g1 += ce_scale * (ps1 - ((v1 == tgt) ? 1.0f : 0.0f));
                if (v1 == tgt) ce_val = -lps1;
            }
            g1 *= grad_scale;
            if (!isfinite(g1)) { bad2 = 1; g1 = 0.0f; }

            unsigned int out_u =
                ((unsigned int)f32_to_bf16_bits(g0)) |
                (((unsigned int)f32_to_bf16_bits(g1)) << 16);
            gz2[v2] = out_u;
        }
    } else {
        for (long long v = (long long)tid; v < V; v += (long long)BLOCK_THREADS) {
            float lpt = bf16_bits_to_f32(zt_row[v]) - lse_t;
            float lps = bf16_bits_to_f32(zs_row[v]) - lse_s;
            float ps = expf(lps);
            float g = 0.0f;
            if (has_kl) {
                float pt = expf(lpt);
                if (pt > 0.0f) neumaier_add_f32(kl_sum, kl_comp, pt * (lpt - lps));
                g += kl_scale * (ps - pt);
            }
            if (valid_ce) {
                g += ce_scale * (ps - ((v == tgt) ? 1.0f : 0.0f));
                if (v == tgt) ce_val = -lps;
            }
            g *= grad_scale;
            if (!isfinite(g)) { bad2 = 1; g = 0.0f; }
            gz_row[v] = f32_to_bf16_bits(g);
        }
    }

    float kl_tot = kl_sum + kl_comp;
    for (int off = 16; off > 0; off >>= 1) {
        kl_tot += __shfl_down_sync(0xFFFFFFFFu, kl_tot, off);
        ce_val += __shfl_down_sync(0xFFFFFFFFu, ce_val, off);
        bad2 |= __shfl_down_sync(0xFFFFFFFFu, bad2, off);
    }
    if (lane == 0) {
        sm_mt[warp] = kl_tot;
        sm_ms[warp] = ce_val;
        sm_bad[warp] = bad2;
    }
    __syncthreads();

    if (warp == 0) {
        float bk = (lane < N_WARPS) ? sm_mt[lane] : 0.0f;
        float bc = (lane < N_WARPS) ? sm_ms[lane] : 0.0f;
        int bb = (lane < N_WARPS) ? sm_bad[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            bk += __shfl_down_sync(0xFFFFFFFFu, bk, off);
            bc += __shfl_down_sync(0xFFFFFFFFu, bc, off);
            bb |= __shfl_down_sync(0xFFFFFFFFu, bb, off);
        }
        if (lane == 0) {
            if (bb || !isfinite(bk) || !isfinite(bc)) {
                atomicAdd(bad_flag, 1);
                kl_out[r] = 0.0;
                ce_out[r] = 0.0;
            } else {
                kl_out[r] = (has_kl && bk > 0.0f) ? (double)bk : 0.0;
                ce_out[r] = valid_ce ? (double)bc : 0.0;
            }
        }
    }
}
"""

_FUSED_BF16_KL_CE_CPP_DECL = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> chord_v70_fused_bf16_kl_ce_grad_cuda(
    torch::Tensor zt,
    torch::Tensor zs,
    torch::Tensor targets,
    double kl_scale,
    double ce_scale,
    double grad_scale,
    bool has_kl,
    bool has_ce
);
"""

_FUSED_BF16_KL_CE_CUDA_HOST_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <vector>

std::vector<torch::Tensor> chord_v70_fused_bf16_kl_ce_grad_cuda(
    torch::Tensor zt,
    torch::Tensor zs,
    torch::Tensor targets,
    double kl_scale,
    double ce_scale,
    double grad_scale,
    bool has_kl,
    bool has_ce
) {
    TORCH_CHECK(zt.is_cuda() && zs.is_cuda(), "zt and zs must be CUDA tensors");
    TORCH_CHECK(zt.device() == zs.device(), "zt and zs must reside on the same CUDA device");
    TORCH_CHECK(zt.scalar_type() == at::kBFloat16 && zs.scalar_type() == at::kBFloat16,
                "zt and zs must have dtype torch.bfloat16");
    TORCH_CHECK(zt.dim() == 2 && zs.sizes() == zt.sizes(), "zt and zs must be matching 2D [C, V] tensors");
    TORCH_CHECK(zt.is_contiguous() && zs.is_contiguous(), "zt and zs must be contiguous");

    const float kl_sc_f = static_cast<float>(kl_scale);
    const float ce_sc_f = static_cast<float>(ce_scale);
    const float gr_sc_f = static_cast<float>(grad_scale);
    TORCH_CHECK(std::isfinite(kl_sc_f) && std::isfinite(ce_sc_f) && std::isfinite(gr_sc_f),
                "kl_scale, ce_scale, and grad_scale must be finite FP32 values");

    const int64_t C = zt.size(0);
    const int64_t V = zt.size(1);
    TORCH_CHECK(V > 0, "Vocab dimension V must be > 0");
    TORCH_CHECK(C <= 2147483647LL, "Chunk size C exceeds CUDA gridDim.x limit");

    const long long* tgt_ptr = nullptr;
    if (has_ce) {
        TORCH_CHECK(targets.is_cuda() && targets.device() == zt.device(),
                    "targets must reside on the same CUDA device as logits");
        TORCH_CHECK(targets.scalar_type() == at::kLong && targets.dim() == 1 && targets.size(0) == C,
                    "targets must be 1D int64 tensor of length C");
        TORCH_CHECK(targets.is_contiguous(), "targets must be contiguous");
        tgt_ptr = reinterpret_cast<const long long*>(targets.data_ptr<int64_t>());
    }

    c10::cuda::CUDAGuard device_guard(zt.device());
    auto opts_bf16 = zt.options();
    auto opts_f64 = zt.options().dtype(torch::kFloat64);
    auto opts_i32 = zt.options().dtype(torch::kInt32);

    auto gz = torch::empty({C, V}, opts_bf16);
    auto kl_out = torch::zeros({C}, opts_f64);
    auto ce_out = torch::zeros({C}, opts_f64);
    auto bad_flag = torch::zeros({1}, opts_i32);

    if (C == 0) {
        return {gz, kl_out, ce_out, bad_flag};
    }

    auto stream = at::cuda::getCurrentCUDAStream(zt.device().index());
    chord_v70_fused_bf16_kl_ce_grad_kernel<<<static_cast<unsigned int>(C), 256, 0, stream>>>(
        reinterpret_cast<const unsigned short*>(zt.data_ptr<at::BFloat16>()),
        reinterpret_cast<const unsigned short*>(zs.data_ptr<at::BFloat16>()),
        tgt_ptr,
        reinterpret_cast<unsigned short*>(gz.data_ptr<at::BFloat16>()),
        kl_out.data_ptr<double>(),
        ce_out.data_ptr<double>(),
        bad_flag.data_ptr<int>(),
        static_cast<long long>(C),
        static_cast<long long>(V),
        kl_sc_f,
        ce_sc_f,
        gr_sc_f,
        has_kl ? 1 : 0,
        has_ce ? 1 : 0
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gz, kl_out, ce_out, bad_flag};
}
"""

_FUSED_KL_CUDA_EXT_CACHE: dict[str, Any] = {"tried": False, "ext": None, "error": None}


def _get_fused_kl_cuda_ext() -> Any | None:
    """Lazy-compile and cache the fused BF16->FP32 KL+CE+grad CUDA kernel once per process."""
    if _FUSED_KL_CUDA_EXT_CACHE["tried"]:
        return _FUSED_KL_CUDA_EXT_CACHE["ext"]
    _FUSED_KL_CUDA_EXT_CACHE["tried"] = True
    if not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        src_full = _FUSED_BF16_KL_CE_CUDA_DEV_SRC + "\n" + _FUSED_BF16_KL_CE_CUDA_HOST_SRC
        digest = hashlib.sha256((_FUSED_BF16_KL_CE_CPP_DECL + src_full).encode("utf-8")).hexdigest()[:12]
        build_dir = Path(tempfile.gettempdir()) / f"chord_v70_fused_kl_ext_{digest}"
        build_dir.mkdir(parents=True, exist_ok=True)
        ext = load_inline(
            name=f"chord_v70_fused_kl_ext_{digest}",
            cpp_sources=_FUSED_BF16_KL_CE_CPP_DECL,
            cuda_sources=src_full,
            functions=["chord_v70_fused_bf16_kl_ce_grad_cuda"],
            extra_cuda_cflags=["-O3"],
            build_directory=str(build_dir),
            verbose=False,
        )
        _FUSED_KL_CUDA_EXT_CACHE["ext"] = ext
        return ext
    except Exception as exc:
        _FUSED_KL_CUDA_EXT_CACHE["error"] = f"{type(exc).__name__}: {exc}"
        return None


def verify_fused_kl_cuda_kernel_offline(arches: Sequence[int] = (75, 89)) -> dict[str, Any]:
    """Offline NVRTC + nvJitLink verification of `chord_v70_fused_bf16_kl_ce_grad_kernel`
    confirming 0 NVRTC warnings, 0 PTX `.local`, and 0 SASS stack/spill bytes on CPU."""
    mk = _import_megakernel_v70()
    nvrtc_path = mk._find_nvidia_lib("libnvrtc.so*", exclude_substr="builtins")
    jl_path = mk._find_nvidia_lib("libnvJitLink.so*")
    if nvrtc_path is None or jl_path is None:
        return {"available": False, "passed": True, "arches": {}}
    nvrtc = ctypes.CDLL(nvrtc_path)
    jl = ctypes.CDLL(jl_path)
    jl.nvJitLinkCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32, ctypes.POINTER(ctypes.c_char_p)]
    jl.nvJitLinkAddData.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    jl.nvJitLinkComplete.argtypes = [ctypes.c_void_p]
    jl.nvJitLinkGetInfoLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    jl.nvJitLinkGetInfoLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    jl.nvJitLinkGetErrorLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    jl.nvJitLinkGetErrorLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    jl.nvJitLinkDestroy.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    src_bytes = _FUSED_BF16_KL_CE_CUDA_DEV_SRC.encode("utf-8")
    arch_reports: dict[str, Any] = {}
    for sm in arches:
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, b"fused_kl.cu", 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed rc={rc}")
        try:
            opts = (ctypes.c_char_p * 2)(f"--gpu-architecture=compute_{int(sm)}".encode("utf-8"), b"--std=c++17")
            crc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
            lsz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
            lbuf = ctypes.create_string_buffer(max(1, lsz.value))
            nvrtc.nvrtcGetProgramLog(prog, lbuf)
            nlog = lbuf.value.decode("utf-8", errors="replace").strip()
            if crc != 0 or nlog:
                raise RuntimeError(f"NVRTC sm_{sm} failed/warned (rc={crc}): {nlog}")
            psz = ctypes.c_size_t()
            nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(psz))
            pbuf = ctypes.create_string_buffer(psz.value)
            nvrtc.nvrtcGetPTX(prog, pbuf)
            ptx_text = pbuf.value.decode("utf-8", errors="replace")
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        if ".entry chord_v70_fused_bf16_kl_ce_grad_kernel" not in ptx_text:
            raise RuntimeError(f"Missing kernel entry in sm_{sm} PTX")
        if re.search(r"^\s*\.local\b", ptx_text, flags=re.MULTILINE):
            raise RuntimeError(f"Unexpected .local stack declaration in sm_{sm} PTX")

        handle = ctypes.c_void_p()
        jopts = (ctypes.c_char_p * 4)(
            f"-arch=sm_{int(sm)}".encode("utf-8"), b"-Xptxas=-v", b"-Xptxas=-Werror", b"-O3"
        )
        rc = jl.nvJitLinkCreate(ctypes.byref(handle), 4, jopts)
        if rc != 0:
            raise RuntimeError(f"nvJitLinkCreate failed rc={rc}")
        try:
            ptx_raw = ptx_text.encode("utf-8")
            rc_a = jl.nvJitLinkAddData(handle, 2, ptx_raw, len(ptx_raw), b"fused_kl.ptx")
            rc_c = jl.nvJitLinkComplete(handle) if rc_a == 0 else rc_a
            esz = ctypes.c_size_t()
            jl.nvJitLinkGetErrorLogSize(handle, ctypes.byref(esz))
            ebuf = ctypes.create_string_buffer(max(1, esz.value))
            if esz.value > 0:
                jl.nvJitLinkGetErrorLog(handle, ebuf)
            if rc_c != 0:
                raise RuntimeError(f"nvJitLink sm_{sm} failed rc={rc_c}: {ebuf.value.decode('utf-8', errors='replace')}")
            isz = ctypes.c_size_t()
            jl.nvJitLinkGetInfoLogSize(handle, ctypes.byref(isz))
            ibuf = ctypes.create_string_buffer(max(1, isz.value))
            if isz.value > 0:
                jl.nvJitLinkGetInfoLog(handle, ibuf)
            info = ibuf.value.decode("utf-8", errors="replace")
        finally:
            jl.nvJitLinkDestroy(ctypes.byref(handle))
        m_sp = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", info)
        m_rg = re.search(r"Used\s+(\d+)\s+registers", info)
        if m_sp is None or tuple(int(g) for g in m_sp.groups()) != (0, 0, 0):
            raise RuntimeError(f"Non-zero stack/spill on sm_{sm}: {info}")
        arch_reports[f"sm_{int(sm)}"] = {
            "registers": int(m_rg.group(1)) if m_rg is not None else -1,
            "stack_bytes": 0,
            "spill_stores": 0,
            "spill_loads": 0,
        }
    return {"available": True, "passed": True, "arches": arch_reports}


@torch.no_grad()
def _analytic_bf16_kl_ce_grad_pytorch(
    zt: torch.Tensor,
    zs: torch.Tensor,
    targets: torch.Tensor | None,
    *,
    kl_scale: float,
    ce_scale: float,
    grad_scale: float = 1.0,
    has_kl: bool = True,
    has_ce: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytic FP32 KL + optional same-doc CE forward & logit gradient (`p_S - p_T`,
    ZERO autograd graph on `[C, V]`, ZERO per-chunk host syncs; CPU & non-CUDA-ext fallback)."""
    if zt.ndim != 2 or zs.shape != zt.shape:
        raise ValueError(f"zt and zs must have matching 2D [C, V] shapes, got {tuple(zt.shape)} vs {tuple(zs.shape)}")
    c_rows, v_dim = int(zt.size(0)), int(zt.size(1))
    if v_dim <= 0:
        raise ValueError(f"Vocab dimension V must be > 0, got {v_dim}")
    dev = zt.device
    out_dt = zt.dtype
    if c_rows == 0:
        return (
            torch.empty_like(zs),
            torch.zeros((0,), device=dev, dtype=torch.float64),
            torch.zeros((0,), device=dev, dtype=torch.float64),
            torch.zeros((1,), device=dev, dtype=torch.int32),
        )

    with _no_autocast_ctx():
        zt_f = zt.to(dtype=torch.float32)
        zs_f = zs.to(dtype=torch.float32)
        row_bad = (~torch.isfinite(zt_f)).any(dim=-1) | (~torch.isfinite(zs_f)).any(dim=-1)

        valid_ce: torch.Tensor | None = None
        tgt_l: torch.Tensor | None = None
        if has_ce:
            if targets is None or targets.ndim != 1 or int(targets.size(0)) != c_rows:
                raise ValueError("targets must be 1D tensor of length C when has_ce=True")
            tgt_l = targets.to(device=dev, dtype=torch.long)
            valid_ce = tgt_l != -100
            oob = valid_ce & ((tgt_l < 0) | (tgt_l >= v_dim))
            row_bad = row_bad | oob

        zt_safe = torch.where(row_bad.unsqueeze(1), torch.zeros_like(zt_f), zt_f)
        del zt_f
        zs_safe = torch.where(row_bad.unsqueeze(1), torch.zeros_like(zs_f), zs_f)
        del zs_f
        log_ps = F.log_softmax(zs_safe, dim=-1)
        del zs_safe
        ps = log_ps.exp()

        if has_kl:
            log_pt = F.log_softmax(zt_safe, dim=-1)
            del zt_safe
            pt = log_pt.exp()
            kl_terms = torch.where(pt > 0.0, pt * (log_pt - log_ps), torch.zeros_like(pt))
            del log_pt
            kl_rows = kl_terms.sum(dim=-1, dtype=torch.float64).clamp_min(0.0)
            del kl_terms
            row_bad = row_bad | (~torch.isfinite(kl_rows))
            grad_z = float(kl_scale) * (ps - pt)
            del pt
        else:
            del zt_safe
            kl_rows = torch.zeros((c_rows,), device=dev, dtype=torch.float64)
            grad_z = torch.zeros_like(ps)

        if has_ce and valid_ce is not None and tgt_l is not None:
            active_ce = valid_ce & (~row_bad)
            safe_tgt = torch.where(active_ce, tgt_l, torch.zeros_like(tgt_l))
            ce_gather = -log_ps.gather(1, safe_tgt.unsqueeze(1)).squeeze(1).to(dtype=torch.float64)
            ce_rows = torch.where(active_ce, ce_gather, torch.zeros_like(ce_gather))
            row_bad = row_bad | (~torch.isfinite(ce_rows))
            ce_mask = active_ce.to(dtype=torch.float32).unsqueeze(1)
            grad_z = grad_z + (float(ce_scale) * ce_mask) * ps
            grad_z.scatter_add_(1, safe_tgt.unsqueeze(1), -float(ce_scale) * ce_mask)
        else:
            ce_rows = torch.zeros((c_rows,), device=dev, dtype=torch.float64)

        if float(grad_scale) != 1.0:
            grad_z = grad_z * float(grad_scale)
        row_bad = row_bad | (~torch.isfinite(grad_z)).any(dim=-1)
        grad_z = torch.where(row_bad.unsqueeze(1), torch.zeros_like(grad_z), grad_z)
        kl_rows = torch.where(row_bad, torch.zeros_like(kl_rows), kl_rows)
        ce_rows = torch.where(row_bad, torch.zeros_like(ce_rows), ce_rows)
        bad_flag = row_bad.sum(dtype=torch.int32).reshape(1)
        return grad_z.to(dtype=out_dt), kl_rows, ce_rows, bad_flag


def _fused_chunked_kl_ce_analytic_grad(
    zt_bf16: torch.Tensor,
    zs_bf16: torch.Tensor,
    targets: torch.Tensor | None,
    *,
    kl_scale: float,
    ce_scale: float,
    grad_scale: float = 1.0,
    has_kl: bool = True,
    has_ce: bool = False,
    cuda_ext: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Dispatch fused BF16->FP32 KL+CE+grad to CUDA kernel when available, else exact PyTorch analytic fallback."""
    if (
        cuda_ext is not None
        and zt_bf16.is_cuda
        and zs_bf16.is_cuda
        and zt_bf16.dtype == torch.bfloat16
        and zs_bf16.dtype == torch.bfloat16
    ):
        zt_c = zt_bf16 if zt_bf16.is_contiguous() else zt_bf16.contiguous()
        zs_c = zs_bf16 if zs_bf16.is_contiguous() else zs_bf16.contiguous()
        if has_ce:
            assert targets is not None
            tgt_c = targets.to(device=zt_c.device, dtype=torch.long).contiguous()
        else:
            tgt_c = torch.empty((0,), device=zt_c.device, dtype=torch.long)
        gz, kl_rows, ce_rows, bad_flag = cuda_ext.chord_v70_fused_bf16_kl_ce_grad_cuda(
            zt_c, zs_c, tgt_c, float(kl_scale), float(ce_scale), float(grad_scale), bool(has_kl), bool(has_ce)
        )
        return gz, kl_rows, ce_rows, bad_flag, True
    gz, kl_rows, ce_rows, bad_flag = _analytic_bf16_kl_ce_grad_pytorch(
        zt_bf16,
        zs_bf16,
        targets,
        kl_scale=kl_scale,
        ce_scale=ce_scale,
        grad_scale=grad_scale,
        has_kl=has_kl,
        has_ce=has_ce,
    )
    return gz, kl_rows, ce_rows, bad_flag, False


# ============================================================================
# SECTION 1: Strict JSON, Atomic Disk I/O, Autocast, & Precision Helpers
# ============================================================================


def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _assert_json_finite(obj: Any, path: str = "$") -> None:
    """Recursively fail closed if any float is non-finite or any dict key is non-string."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Non-string JSON key at {path}: {k!r}")
            _assert_json_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_json_finite(item, f"{path}[{i}]")
        return
    raise TypeError(f"Non-JSON-serializable type at {path}: {type(obj).__name__}")


def _to_jsonable(obj: Any, path: str = "$") -> Any:
    """Convert tensors/numpy/Path values into strict RFC-8259 JSON primitives."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise ValueError(f"Cannot serialize non-finite float at {path}: {fval!r}")
        return fval
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return _to_jsonable(obj.detach().cpu().item(), path)
        return [_to_jsonable(x, f"{path}[{i}]") for i, x in enumerate(obj.detach().cpu().tolist())]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Non-string dict key at {path}: {k!r} ({type(k).__name__})")
            out[k] = _to_jsonable(v, f"{path}.{k}")
        return out
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x, f"{path}[{i}]") for i, x in enumerate(obj)]
    raise TypeError(f"Unsupported value for JSON serialization at {path}: {type(obj).__name__}")


def _drain_atomic_cleanup(dir_fds: list[int], mkstemp_res: list[Any], replaced: bool) -> None:
    """Drain open fds and unreplaced temp file safely even across BaseException interruption."""
    pending_exc: BaseException | None = None
    while dir_fds or mkstemp_res:
        try:
            if dir_fds:
                try:
                    os.close(dir_fds.pop())
                except OSError:
                    pass
            elif len(mkstemp_res) == 2:
                try:
                    os.close(mkstemp_res.pop(0))
                except OSError:
                    pass
            else:
                if replaced:
                    mkstemp_res.pop()
                else:
                    try:
                        os.unlink(mkstemp_res.pop())
                    except OSError:
                        pass
        except BaseException as exc:
            if pending_exc is None:
                pending_exc = exc
    if pending_exc is not None:
        raise pending_exc


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> str:
    """Write strict RFC-8259 JSON atomically with fsync and zero-leak cleanup."""
    clean = _to_jsonable(payload)
    _assert_json_finite(clean)
    text = json.dumps(clean, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    mkstemp_res: list[Any] = []
    dir_fds: list[int] = []
    replaced = False
    try:
        try:
            mkstemp_res.extend(tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)))
            with os.fdopen(mkstemp_res[0], "w", encoding="utf-8", closefd=False) as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(mkstemp_res[1], path)
            replaced = True
            if hasattr(os, "O_DIRECTORY"):
                dir_fds.append(os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY))
                os.fsync(dir_fds[0])
        finally:
            _drain_atomic_cleanup(dir_fds, mkstemp_res, replaced)
    finally:
        if dir_fds or mkstemp_res:
            _drain_atomic_cleanup(dir_fds, mkstemp_res, replaced)
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    _assert_json_finite(reloaded)
    return text


def _save_torch_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write a PyTorch checkpoint atomically with fsync and zero-leak temp cleanup."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mkstemp_res: list[Any] = []
    dir_fds: list[int] = []
    replaced = False
    try:
        try:
            mkstemp_res.extend(tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)))
            with os.fdopen(mkstemp_res[0], "wb", closefd=False) as fh:
                torch.save(payload, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(mkstemp_res[1], path)
            replaced = True
            if hasattr(os, "O_DIRECTORY"):
                dir_fds.append(os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY))
                os.fsync(dir_fds[0])
        finally:
            _drain_atomic_cleanup(dir_fds, mkstemp_res, replaced)
    finally:
        if dir_fds or mkstemp_res:
            _drain_atomic_cleanup(dir_fds, mkstemp_res, replaced)


@contextlib.contextmanager
def _no_autocast_ctx() -> Iterator[None]:
    """Disable BOTH CPU and CUDA ambient autocast so outer callers cannot corrupt FP32/FP64 math."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.amp.autocast(device_type="cpu", enabled=False))
        if torch.cuda.is_available():
            stack.enter_context(torch.amp.autocast(device_type="cuda", enabled=False))
        yield


def _clear_autocast_cache_safe() -> None:
    clear_fn = getattr(torch, "clear_autocast_cache", None)
    if callable(clear_fn):
        clear_fn()


def resolve_amp_and_vocab_precision(
    amp_dtype: str | torch.dtype | None,
    fp16_vocab_weights: bool | None,
    device: torch.device,
) -> tuple[torch.dtype | None, bool]:
    """Resolve effective `(amp_dtype, fp16_vocab_weights)` for `device` (`#535`):
    - CUDA default (`amp_dtype="auto"`, `fp16_vocab_weights=None`): `(torch.float16, True)`.
    - CPU default (`amp_dtype="auto"`, `fp16_vocab_weights=None`): `(None, False)`.
    """
    is_cuda = device.type == "cuda"
    if amp_dtype is None:
        eff_amp: torch.dtype | None = None
    elif isinstance(amp_dtype, torch.dtype):
        if amp_dtype in (torch.float16, torch.bfloat16):
            eff_amp = amp_dtype
        else:
            raise ValueError(f"Unsupported amp_dtype={amp_dtype!r}; expected float16, bfloat16, or None")
    elif isinstance(amp_dtype, str):
        key = amp_dtype.strip().lower()
        if key == "auto":
            eff_amp = torch.float16 if is_cuda else None
        elif key in ("", "none", "off", "fp32", "float32"):
            eff_amp = None
        elif key in ("fp16", "float16"):
            eff_amp = torch.float16
        elif key in ("bf16", "bfloat16"):
            eff_amp = torch.bfloat16
        else:
            raise ValueError(
                f"Unsupported amp_dtype={amp_dtype!r}; expected 'auto', 'none', 'fp16', or 'bf16'"
            )
    else:
        raise ValueError(f"amp_dtype must be str, torch.dtype, or None, got {type(amp_dtype).__name__}")

    if fp16_vocab_weights is None:
        eff_fp16_vocab = bool(is_cuda and (eff_amp == torch.float16))
    elif isinstance(fp16_vocab_weights, bool):
        eff_fp16_vocab = fp16_vocab_weights
    else:
        raise ValueError(f"fp16_vocab_weights must be bool or None, got {fp16_vocab_weights!r}")
    return eff_amp, eff_fp16_vocab


def _cuda_device_supports_native_bf16(dev: torch.device) -> bool:
    """Return True iff `dev` is a CUDA device with native hardware BF16 (SM >= 8.0),
    strictly per-device without `torch.cuda.is_bf16_supported()`'s `including_emulation=True`
    T4 (`sm_75`) false positive (`#641` B1)."""
    if dev.type != "cuda":
        return False
    try:
        major, _minor = torch.cuda.get_device_capability(dev)
        return int(major) >= 8
    except Exception:
        return False


def _gpu_peak_vram_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize(device)
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)


def _reset_gpu_peak_vram(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _cuda_total_vram_bytes(device: torch.device) -> int | None:
    """Fail-closed CUDA VRAM query (returns None on CPU)."""
    if device.type != "cuda":
        return None
    try:
        total_mem = int(torch.cuda.get_device_properties(device).total_memory)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to query CUDA VRAM capacity for {device}; refusing unbudgeted CUDA healing run"
        ) from exc
    if total_mem <= 0:
        raise RuntimeError(f"Invalid CUDA VRAM capacity {total_mem!r} reported for {device}")
    return total_mem


def _safe_exp_ppl(val_nll: float) -> tuple[float | None, bool]:
    if not math.isfinite(val_nll):
        return None, True
    if val_nll > 700.0:
        return None, True
    ppl = math.exp(val_nll)
    if not math.isfinite(ppl):
        return None, True
    return float(ppl), False


def _all_params_finite(model: nn.Module) -> bool:
    for p in model.parameters():
        if not bool(torch.isfinite(p.detach()).all().item()):
            return False
    return True


def _max_abs_rmsnorm_gain(model: nn.Module) -> float:
    max_val = 0.0
    for mod in model.modules():
        if isinstance(mod, (mb70.RMSNormV70, mb70.RMSNormGatedV70)):
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor) and w.numel() > 0:
                val = float(w.detach().abs().max().item())
                if not math.isfinite(val):
                    return float("inf")
                if val > max_val:
                    max_val = val
    return max_val


def _checked_copy_(dst: torch.Tensor, src: torch.Tensor, label: str) -> None:
    if tuple(dst.shape) != tuple(src.shape):
        raise ValueError(f"{label}: shape mismatch dst={tuple(dst.shape)} vs src={tuple(src.shape)}")
    if not bool(torch.isfinite(src).all().item()):
        raise ValueError(f"{label}: source tensor contains non-finite values")
    if dst.dtype == torch.float16:
        f16_max = float(torch.finfo(torch.float16).max)
        if bool((src.detach().float().abs() > f16_max).any().item()):
            raise ValueError(f"{label}: source tensor exceeds FP16 finite range (>{f16_max})")
    cast = src.detach().to(device=dst.device, dtype=dst.dtype, copy=True)
    if not bool(torch.isfinite(cast).all().item()):
        raise ValueError(f"{label}: post-cast tensor contains non-finite values")
    dst.detach().copy_(cast)


@torch.no_grad()
def _cast_student_vocab_weights_inplace(
    student: mb70.ChordV70Model,
    target_dtype: torch.dtype,
) -> tuple[torch.dtype, torch.dtype]:
    """Atomically cast `student.embed_tokens.weight` and `student.lm_head.weight` to `target_dtype`
    (validating & preparing ALL targets BEFORE mutating ANY parameter, B3!), while strictly
    preserving tied-weight pointer identity (`lm_head.weight is embed_tokens.weight`) and
    enforcing pre-conversion FP16 finiteness (`|w| <= 65504.0`). Returns `(orig_emb_dt, orig_head_dt)`."""
    orig_emb_dt = student.embed_tokens.weight.dtype
    orig_head_dt = student.lm_head.weight.dtype
    was_tied = student.lm_head.weight is student.embed_tokens.weight
    targets: list[tuple[str, nn.Parameter]] = [("embed_tokens.weight", student.embed_tokens.weight)]
    if not was_tied:
        targets.append(("lm_head.weight", student.lm_head.weight))

    # Phase 1: Validate ALL targets and prepare ALL converted tensors BEFORE mutating ANY parameter!
    prepared: list[tuple[nn.Parameter, torch.Tensor]] = []
    f16_max = float(torch.finfo(torch.float16).max)
    for label, param in targets:
        if param.dtype == target_dtype:
            continue
        w_det = param.detach()
        if not bool(torch.isfinite(w_det).all().item()):
            raise ValueError(f"{label}: non-finite values before cast to {target_dtype}")
        if target_dtype == torch.float16:
            if bool((w_det.float().abs() > f16_max).any().item()):
                raise ValueError(f"{label}: values exceed FP16 max ({f16_max}) before cast")
        w_new = w_det.to(dtype=target_dtype, copy=True)
        if not bool(torch.isfinite(w_new).all().item()):
            raise ValueError(f"{label}: non-finite values after cast to {target_dtype}")
        prepared.append((param, w_new))

    # Phase 2: Atomic installation ONLY after every target passed validation!
    for param, w_new in prepared:
        param.data = w_new
        if param.grad is not None:
            param.grad = None

    if (student.lm_head.weight is student.embed_tokens.weight) != was_tied:
        raise AssertionError("Vocab dtype cast unexpectedly altered tied-weight pointer identity")
    return orig_emb_dt, orig_head_dt


def _snapshot_unique_params_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot every unique parameter (deduplicated by id, preserving tied weights!) on CPU."""
    seen: set[int] = set()
    snap: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        snap[name] = p.detach().to(device="cpu", copy=True)
    return snap


@torch.no_grad()
def _prepare_unique_params_restore(
    model: nn.Module,
    snap: dict[str, torch.Tensor],
) -> list[tuple[nn.Parameter, torch.Tensor]]:
    """Phase-1 atomic prevalidation for restoring unique parameters (zero mutations on error, B7!)."""
    if not isinstance(snap, Mapping):
        raise ValueError(f"Expected parameter snapshot Mapping, got {type(snap).__name__}")
    seen: set[int] = set()
    expected_names: set[str] = set()
    staged: list[tuple[nn.Parameter, torch.Tensor]] = []
    f16_max = float(torch.finfo(torch.float16).max)
    for name, p in model.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        expected_names.add(name)
        if name not in snap:
            raise KeyError(f"Snapshot missing parameter {name!r}")
        src = snap[name]
        if not isinstance(src, torch.Tensor):
            raise TypeError(f"restore.{name}: expected Tensor, got {type(src).__name__}")
        if tuple(p.shape) != tuple(src.shape):
            raise ValueError(f"restore.{name}: shape mismatch dst={tuple(p.shape)} vs src={tuple(src.shape)}")
        if not bool(torch.isfinite(src).all().item()):
            raise ValueError(f"restore.{name}: source tensor contains non-finite values")
        if p.dtype == torch.float16 and bool((src.detach().float().abs() > f16_max).any().item()):
            raise ValueError(f"restore.{name}: source tensor exceeds FP16 finite range (>{f16_max})")
        cast = src.detach().to(device=p.device, dtype=p.dtype, copy=True)
        if not bool(torch.isfinite(cast).all().item()):
            raise ValueError(f"restore.{name}: post-cast tensor contains non-finite values")
        staged.append((p, cast))
    extra = set(snap.keys()) - expected_names
    if extra:
        raise KeyError(f"Snapshot contains unexpected parameters: {sorted(extra)[:5]}")
    return staged


@torch.no_grad()
def _restore_unique_params_from_cpu(model: nn.Module, snap: dict[str, torch.Tensor]) -> None:
    """Atomically restore every unique parameter from a CPU snapshot (zero partial writes on failure, B7!)."""
    staged = _prepare_unique_params_restore(model, snap)
    for p, cast in staged:
        p.detach().copy_(cast)


class DynamicFP16LossScaler:
    """Bounded dynamic FP16 loss scaler compatible with `ChunkedVocabO6Optimizer` (`#535`).

    Defaults to `init_scale = 512.0` (`growth_interval = 200`, `min_scale = 1.0`,
    `max_consecutive_skips = 8`) so Step 1 stays safely above FP16 subnormals without
    triggering false-positive gradient overflows, and tracks bounded backoff events
    separately from O6 guard skips while failing closed on collapse (`< min_scale`) or
    excessive consecutive skips.
    """

    def __init__(
        self,
        init_scale: float = 512.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 200,
        min_scale: float = 1.0,
        max_scale: float = 32768.0,
        max_consecutive_skips: int = 8,
    ) -> None:
        if not _is_real_number(init_scale) or (not math.isfinite(float(init_scale))) or float(init_scale) <= 0.0:
            raise ValueError(f"init_scale must be finite > 0, got {init_scale!r}")
        if not _is_real_number(growth_factor) or (not math.isfinite(float(growth_factor))) or float(growth_factor) <= 1.0:
            raise ValueError(f"growth_factor must be finite > 1, got {growth_factor!r}")
        if (
            not _is_real_number(backoff_factor)
            or (not math.isfinite(float(backoff_factor)))
            or not (0.0 < float(backoff_factor) < 1.0)
        ):
            raise ValueError(f"backoff_factor must lie in (0, 1), got {backoff_factor!r}")
        if not _is_real_int(growth_interval) or growth_interval <= 0:
            raise ValueError(f"growth_interval must be int > 0, got {growth_interval!r}")
        if not _is_real_number(min_scale) or (not math.isfinite(float(min_scale))) or float(min_scale) <= 0.0:
            raise ValueError(f"min_scale must be finite > 0, got {min_scale!r}")
        if not _is_real_number(max_scale) or (not math.isfinite(float(max_scale))) or float(max_scale) < float(min_scale):
            raise ValueError(f"max_scale must be finite >= min_scale, got {max_scale!r}")
        if float(init_scale) < float(min_scale) or float(init_scale) > float(max_scale):
            raise ValueError(f"init_scale={init_scale} must lie in [min_scale={min_scale}, max_scale={max_scale}]")
        if not _is_real_int(max_consecutive_skips) or max_consecutive_skips < 0:
            raise ValueError(f"max_consecutive_skips must be int >= 0, got {max_consecutive_skips!r}")

        self._scale = float(init_scale)
        self._init_scale = float(init_scale)
        self._growth_factor = float(growth_factor)
        self._backoff_factor = float(backoff_factor)
        self._growth_interval = int(growth_interval)
        self._min_scale = float(min_scale)
        self._max_scale = float(max_scale)
        self._max_consecutive_skips = int(max_consecutive_skips)
        self._growth_tracker = 0
        self.total_overflow_skips = 0
        self.consecutive_overflow_skips = 0
        self.skip_events: list[dict[str, Any]] = []

    def get_scale(self) -> float:
        return self._scale

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss * self._scale

    @torch.no_grad()
    def unscale_and_check_finite(self, opt: Any) -> bool:
        """Run unconditional `opt.validate_buffers_preflight(grads_writable=True)` ONCE per
        optimizer step, unscale every active gradient in-place, and check finiteness."""
        opt.validate_buffers_preflight(grads_writable=True)
        inv_scale = 1.0 / self._scale
        found_inf = False
        seen_ids: set[int] = set()
        for g in opt.param_groups:
            for p in g["params"]:
                pid = id(p)
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                if p.grad is not None:
                    p.grad.mul_(inv_scale)
                    if not bool(torch.isfinite(p.grad).all().item()):
                        found_inf = True
        return found_inf

    def record_overflow_backoff(self, step: int, *, reason: str = "grad_overflow") -> float:
        """Back off scale on overflow, log the event, and fail closed if scale collapses
        below `min_scale` or consecutive overflows exceed `max_consecutive_skips`."""
        old_scale = self._scale
        next_scale = old_scale * self._backoff_factor
        self.total_overflow_skips += 1
        self.consecutive_overflow_skips += 1
        self._growth_tracker = 0
        event = {
            "step": int(step),
            "reason": str(reason),
            "old_scale": float(old_scale),
            "proposed_scale": float(next_scale),
            "consecutive_skips": int(self.consecutive_overflow_skips),
        }
        self.skip_events.append(event)
        if next_scale < self._min_scale:
            raise RuntimeError(
                f"FP16 dynamic loss scale collapsed below min_scale={self._min_scale} at step={step} "
                f"(old_scale={old_scale}, proposed_scale={next_scale}, consecutive_skips={self.consecutive_overflow_skips})"
            )
        if self.consecutive_overflow_skips > self._max_consecutive_skips:
            raise RuntimeError(
                f"FP16 dynamic loss scaler exceeded max_consecutive_skips={self._max_consecutive_skips} "
                f"at step={step} (scale={old_scale}->{next_scale}, total_skips={self.total_overflow_skips})"
            )
        self._scale = next_scale
        return self._scale

    def record_committed_step(self) -> float:
        """Reset consecutive overflow counter and grow scale after `growth_interval` clean steps."""
        self.consecutive_overflow_skips = 0
        self._growth_tracker += 1
        if self._growth_tracker >= self._growth_interval:
            self._scale = min(self._max_scale, self._scale * self._growth_factor)
            self._growth_tracker = 0
        return self._scale

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "init_scale": float(self._init_scale),
            "final_scale": float(self._scale),
            "min_scale": float(self._min_scale),
            "max_scale": float(self._max_scale),
            "growth_interval": int(self._growth_interval),
            "max_consecutive_skips": int(self._max_consecutive_skips),
            "total_overflow_skips": int(self.total_overflow_skips),
            "skip_events": list(self.skip_events),
        }


# ============================================================================
# SECTION 2: HealingEngineConfig, HealingEngineResult, & Exact Schedules
# ============================================================================

VALID_HIDDEN_DECAYS = ("cosine", "linear", "constant")
VALID_HEAL_CORPORA = ("wikitext2", "wikitext103", "fineweb_edu")


@dataclass
class HealingEngineConfig:
    """Configuration for `run_kl005_healing_engine` (with strict fail-closed `.validate()`)."""

    steps: int = 2000
    grad_accum_steps: int = 32
    warmup_steps: int = 50
    lr_max: float = 3.0e-4
    lr_min_ratio: float = 0.02
    weight_decay: float = 0.0
    rms_floor: float = 1.0e-6
    guard_gamma: float = 0.25
    norm_box_bound: float | None = 4.0
    kl_weight: float = 1.0
    ce_weight: float = 0.0
    hidden_distill_weight: float = 0.5
    hidden_distill_decay: str = "cosine"
    hidden_distill_min_ratio: float = 0.0
    hidden_distill_eps: float = 1.0e-6
    target_val_kl: float | None = 0.05
    eval_every: int = 100
    checkpoint_every: int = 250
    checkpoint_dir: str | None = None
    heal_corpus: str = "wikitext103"
    enable_ngram_residual: bool = False
    ngram_rank: int = 64
    ngram_buckets: int = 65536
    ngram_order: int = 3
    ngram_shrinkage: float = 0.1
    ngram_dropout: float = 0.1
    ngram_refresh_every: int = 50
    ngram_max_scale: float = 4.0
    vocab_chunk_size: int = 4096
    kl_chunk_tokens: int = 32
    max_rect_group_params: int = 2
    o6_no_host_sync: bool = True
    o6_ns_cadence: int = 1
    o6_fp32_ns: bool = False
    o6_bf16_ns: bool = False
    o6_ns_iters: int = 7
    bf16_lm_head_kl: bool = False
    bf16_teacher_train: bool = False
    # `#535` FP16 mixed-precision defaults: `"auto"` -> `"fp16"` on CUDA, `"none"` on CPU!
    amp_dtype: str | None = "auto"
    fp16_vocab_weights: bool | None = None
    freeze_vocab_in_healing: bool = False
    keep_fp16_vocab_on_exit: bool = False
    fp16_init_scale: float = 512.0
    fp16_growth_interval: int = 200
    fp16_min_scale: float = 1.0
    fp16_max_consecutive_skips: int = 8
    fail_on_skip: bool = True
    restore_best_val_kl: bool = True
    seed: int = 20260700

    def validate(self) -> None:
        """Fail closed on any malformed, non-finite, boolean-spoofed, or out-of-range field."""
        if not _is_real_int(self.steps) or self.steps < 0:
            raise ValueError(f"steps must be int >= 0, got {self.steps!r}")
        if not _is_real_int(self.grad_accum_steps) or self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be int >= 1, got {self.grad_accum_steps!r}")
        if not _is_real_int(self.warmup_steps) or self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be int >= 0, got {self.warmup_steps!r}")
        if not _is_real_number(self.lr_max) or (not math.isfinite(float(self.lr_max))) or float(self.lr_max) <= 0.0:
            raise ValueError(f"lr_max must be finite > 0, got {self.lr_max!r}")
        if (
            not _is_real_number(self.lr_min_ratio)
            or (not math.isfinite(float(self.lr_min_ratio)))
            or not (0.0 <= float(self.lr_min_ratio) <= 1.0)
        ):
            raise ValueError(f"lr_min_ratio must lie in [0, 1], got {self.lr_min_ratio!r}")
        if (
            not _is_real_number(self.weight_decay)
            or (not math.isfinite(float(self.weight_decay)))
            or float(self.weight_decay) < 0.0
        ):
            raise ValueError(f"weight_decay must be finite >= 0, got {self.weight_decay!r}")
        if (
            not _is_real_number(self.rms_floor)
            or (not math.isfinite(float(self.rms_floor)))
            or float(self.rms_floor) < 0.0
        ):
            raise ValueError(f"rms_floor must be finite >= 0, got {self.rms_floor!r}")
        if (
            not _is_real_number(self.guard_gamma)
            or (not math.isfinite(float(self.guard_gamma)))
            or not (0.0 <= float(self.guard_gamma) < 1.0)
        ):
            raise ValueError(f"guard_gamma must lie in [0, 1), got {self.guard_gamma!r}")
        if self.norm_box_bound is not None:
            if (
                not _is_real_number(self.norm_box_bound)
                or (not math.isfinite(float(self.norm_box_bound)))
                or float(self.norm_box_bound) <= 0.0
            ):
                raise ValueError(f"norm_box_bound must be finite > 0 or None, got {self.norm_box_bound!r}")

        for fname in ("kl_weight", "ce_weight", "hidden_distill_weight"):
            val = getattr(self, fname)
            if not _is_real_number(val) or (not math.isfinite(float(val))) or float(val) < 0.0:
                raise ValueError(f"{fname} must be finite >= 0, got {val!r}")
        if (float(self.kl_weight) + float(self.ce_weight) + float(self.hidden_distill_weight)) <= 0.0:
            raise ValueError("At least one of kl_weight, ce_weight, hidden_distill_weight must be > 0")
        if self.hidden_distill_decay not in VALID_HIDDEN_DECAYS:
            raise ValueError(
                f"hidden_distill_decay must be one of {VALID_HIDDEN_DECAYS}, got {self.hidden_distill_decay!r}"
            )
        if (
            not _is_real_number(self.hidden_distill_min_ratio)
            or (not math.isfinite(float(self.hidden_distill_min_ratio)))
            or not (0.0 <= float(self.hidden_distill_min_ratio) <= 1.0)
        ):
            raise ValueError(
                f"hidden_distill_min_ratio must lie in [0, 1], got {self.hidden_distill_min_ratio!r}"
            )
        if (
            not _is_real_number(self.hidden_distill_eps)
            or (not math.isfinite(float(self.hidden_distill_eps)))
            or float(self.hidden_distill_eps) <= 0.0
        ):
            raise ValueError(f"hidden_distill_eps must be finite > 0, got {self.hidden_distill_eps!r}")

        if self.target_val_kl is not None:
            if (
                not _is_real_number(self.target_val_kl)
                or (not math.isfinite(float(self.target_val_kl)))
                or float(self.target_val_kl) < 0.0
            ):
                raise ValueError(f"target_val_kl must be finite >= 0 or None, got {self.target_val_kl!r}")

        if not _is_real_int(self.eval_every) or self.eval_every < 1:
            raise ValueError(f"eval_every must be int >= 1, got {self.eval_every!r}")
        if not _is_real_int(self.checkpoint_every) or self.checkpoint_every < 0:
            raise ValueError(f"checkpoint_every must be int >= 0, got {self.checkpoint_every!r}")
        if self.checkpoint_dir is not None:
            if not isinstance(self.checkpoint_dir, str) or not self.checkpoint_dir.strip():
                raise ValueError(f"checkpoint_dir must be a non-empty str or None, got {self.checkpoint_dir!r}")

        if self.heal_corpus not in VALID_HEAL_CORPORA:
            raise ValueError(f"heal_corpus must be one of {VALID_HEAL_CORPORA}, got {self.heal_corpus!r}")

        if not isinstance(self.enable_ngram_residual, bool):
            raise ValueError(f"enable_ngram_residual must be bool, got {self.enable_ngram_residual!r}")
        if not _is_real_int(self.ngram_rank) or self.ngram_rank < 1:
            raise ValueError(f"ngram_rank must be int >= 1, got {self.ngram_rank!r}")
        if not _is_real_int(self.ngram_buckets) or self.ngram_buckets < 1:
            raise ValueError(f"ngram_buckets must be int >= 1, got {self.ngram_buckets!r}")
        if not _is_real_int(self.ngram_order) or not (2 <= self.ngram_order <= 8):
            raise ValueError(f"ngram_order must be int in [2, 8], got {self.ngram_order!r}")
        if (
            not _is_real_number(self.ngram_shrinkage)
            or (not math.isfinite(float(self.ngram_shrinkage)))
            or float(self.ngram_shrinkage) < 0.0
        ):
            raise ValueError(f"ngram_shrinkage must be finite >= 0, got {self.ngram_shrinkage!r}")
        if (
            not _is_real_number(self.ngram_dropout)
            or (not math.isfinite(float(self.ngram_dropout)))
            or not (0.0 <= float(self.ngram_dropout) < 1.0)
        ):
            raise ValueError(f"ngram_dropout must lie in [0, 1), got {self.ngram_dropout!r}")
        if not _is_real_int(self.ngram_refresh_every) or self.ngram_refresh_every < 1:
            raise ValueError(f"ngram_refresh_every must be int >= 1, got {self.ngram_refresh_every!r}")
        if (
            not _is_real_number(self.ngram_max_scale)
            or (not math.isfinite(float(self.ngram_max_scale)))
            or float(self.ngram_max_scale) <= 0.0
        ):
            raise ValueError(f"ngram_max_scale must be finite > 0, got {self.ngram_max_scale!r}")

        if not _is_real_int(self.vocab_chunk_size) or self.vocab_chunk_size < 1:
            raise ValueError(f"vocab_chunk_size must be int >= 1, got {self.vocab_chunk_size!r}")
        if not _is_real_int(self.kl_chunk_tokens) or self.kl_chunk_tokens < 1:
            raise ValueError(f"kl_chunk_tokens must be int >= 1, got {self.kl_chunk_tokens!r}")
        if not _is_real_int(self.max_rect_group_params) or self.max_rect_group_params < 1:
            raise ValueError(f"max_rect_group_params must be int >= 1, got {self.max_rect_group_params!r}")
        if not isinstance(self.o6_no_host_sync, bool):
            raise ValueError(f"o6_no_host_sync must be bool, got {self.o6_no_host_sync!r}")
        if not _is_real_int(self.o6_ns_cadence) or self.o6_ns_cadence < 1:
            raise ValueError(f"o6_ns_cadence must be int >= 1, got {self.o6_ns_cadence!r}")
        if not isinstance(self.o6_fp32_ns, bool):
            raise ValueError(f"o6_fp32_ns must be bool, got {self.o6_fp32_ns!r}")
        if not isinstance(self.o6_bf16_ns, bool):
            raise ValueError(f"o6_bf16_ns must be bool, got {self.o6_bf16_ns!r}")
        if not _is_real_int(self.o6_ns_iters) or self.o6_ns_iters < 1:
            raise ValueError(f"o6_ns_iters must be int >= 1, got {self.o6_ns_iters!r}")
        if not isinstance(self.bf16_lm_head_kl, bool):
            raise ValueError(f"bf16_lm_head_kl must be bool, got {self.bf16_lm_head_kl!r}")
        if not isinstance(self.bf16_teacher_train, bool):
            raise ValueError(f"bf16_teacher_train must be bool, got {self.bf16_teacher_train!r}")
        if self.bf16_lm_head_kl and (not self.freeze_vocab_in_healing):
            raise ValueError(
                "bf16_lm_head_kl=True requires freeze_vocab_in_healing=True (cached BF16 lm_head weights are read-only)"
            )
        if self.bf16_lm_head_kl and (self.fp16_vocab_weights is True):
            raise ValueError(
                "bf16_lm_head_kl=True conflicts with fp16_vocab_weights=True; set fp16_vocab_weights=False"
            )

        # Validate FP16 mixed-precision & dynamic scaler parameters
        resolve_amp_and_vocab_precision(self.amp_dtype, self.fp16_vocab_weights, torch.device("cpu"))
        if not isinstance(self.freeze_vocab_in_healing, bool):
            raise ValueError(f"freeze_vocab_in_healing must be bool, got {self.freeze_vocab_in_healing!r}")
        if not isinstance(self.keep_fp16_vocab_on_exit, bool):
            raise ValueError(f"keep_fp16_vocab_on_exit must be bool, got {self.keep_fp16_vocab_on_exit!r}")
        if (
            not _is_real_number(self.fp16_init_scale)
            or (not math.isfinite(float(self.fp16_init_scale)))
            or float(self.fp16_init_scale) <= 0.0
        ):
            raise ValueError(f"fp16_init_scale must be finite > 0, got {self.fp16_init_scale!r}")
        if not _is_real_int(self.fp16_growth_interval) or self.fp16_growth_interval <= 0:
            raise ValueError(f"fp16_growth_interval must be int > 0, got {self.fp16_growth_interval!r}")
        if (
            not _is_real_number(self.fp16_min_scale)
            or (not math.isfinite(float(self.fp16_min_scale)))
            or float(self.fp16_min_scale) <= 0.0
        ):
            raise ValueError(f"fp16_min_scale must be finite > 0, got {self.fp16_min_scale!r}")
        if float(self.fp16_init_scale) < float(self.fp16_min_scale) or float(self.fp16_init_scale) > 32768.0:
            raise ValueError(
                f"fp16_init_scale={self.fp16_init_scale} must lie in [fp16_min_scale={self.fp16_min_scale}, 32768.0]"
            )
        if not _is_real_int(self.fp16_max_consecutive_skips) or self.fp16_max_consecutive_skips < 0:
            raise ValueError(
                f"fp16_max_consecutive_skips must be int >= 0, got {self.fp16_max_consecutive_skips!r}"
            )

        if not isinstance(self.fail_on_skip, bool):
            raise ValueError(f"fail_on_skip must be bool, got {self.fail_on_skip!r}")
        if not isinstance(self.restore_best_val_kl, bool):
            raise ValueError(f"restore_best_val_kl must be bool, got {self.restore_best_val_kl!r}")
        if not _is_real_int(self.seed) or not (0 <= self.seed <= 2**32 - 1):
            raise ValueError(f"seed must be int in [0, 2^32 - 1], got {self.seed!r}")


@dataclass
class HealingEngineResult:
    """Structured output of `run_kl005_healing_engine` (strictly JSON-exportable via `.to_json_dict()`)."""

    student: mb70.ChordV70Model
    ngram_residual: LowRankHashedNGramResidual | None
    config: dict[str, Any]
    attempted_steps: int
    committed_updates: int
    scaler_overflow_skips: int
    o6_guard_skips: int
    tokens_processed: int
    wall_time_s: float
    tokens_per_sec: float
    peak_vram_mb: float
    target_val_kl: float | None
    target_val_kl_reached: bool
    stopped_early: bool
    steps_to_target_kl: int | None
    tokens_to_target_kl: int | None
    best_val_kl: float
    best_val_kl_step: int
    best_val_kl_restored: bool
    best_checkpoint_path: str | None
    initial_eval: dict[str, Any]
    final_eval: dict[str, Any]
    trajectory: list[dict[str, Any]]
    step_losses: list[dict[str, float]]
    precision_audit: dict[str, Any]
    optimizer_audit: dict[str, Any]
    ngram_diagnostics: dict[str, Any] | None
    vram_budget: dict[str, Any]
    megakernel: dict[str, Any] | None
    megakernel_active_runtime: bool
    teacher_zero_grad_verified: bool
    all_finite: bool

    def to_json_dict(self) -> dict[str, Any]:
        payload = {
            "config": self.config,
            "attempted_steps": int(self.attempted_steps),
            "committed_updates": int(self.committed_updates),
            "scaler_overflow_skips": int(self.scaler_overflow_skips),
            "o6_guard_skips": int(self.o6_guard_skips),
            "tokens_processed": int(self.tokens_processed),
            "wall_time_s": float(self.wall_time_s),
            "tokens_per_sec": float(self.tokens_per_sec),
            "peak_vram_mb": float(self.peak_vram_mb),
            "target_val_kl": None if self.target_val_kl is None else float(self.target_val_kl),
            "target_val_kl_reached": bool(self.target_val_kl_reached),
            "stopped_early": bool(self.stopped_early),
            "steps_to_target_kl": self.steps_to_target_kl,
            "tokens_to_target_kl": self.tokens_to_target_kl,
            "best_val_kl": float(self.best_val_kl),
            "best_val_kl_step": int(self.best_val_kl_step),
            "best_val_kl_restored": bool(self.best_val_kl_restored),
            "best_checkpoint_path": self.best_checkpoint_path,
            "initial_eval": self.initial_eval,
            "final_eval": self.final_eval,
            "trajectory": self.trajectory,
            "first_step_loss": self.step_losses[0] if self.step_losses else {},
            "last_step_loss": self.step_losses[-1] if self.step_losses else {},
            "precision_audit": self.precision_audit,
            "optimizer_audit": self.optimizer_audit,
            "ngram_diagnostics": self.ngram_diagnostics,
            "vram_budget": self.vram_budget,
            "megakernel": self.megakernel,
            "megakernel_active_runtime": bool(self.megakernel_active_runtime),
            "teacher_zero_grad_verified": bool(self.teacher_zero_grad_verified),
            "all_finite": bool(self.all_finite),
        }
        clean = _to_jsonable(payload)
        _assert_json_finite(clean)
        return clean


def compute_warmup_cosine_lr(
    step: int,
    total_steps: int,
    lr_max: float,
    warmup_steps: int,
    lr_min_ratio: float = 0.02,
) -> float:
    """1-indexed linear warmup (`1..warmup_steps`) followed by smooth cosine decay to `lr_max * lr_min_ratio`."""
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")
    if total_steps <= 1:
        return float(lr_max)
    if warmup_steps > 0 and step <= warmup_steps:
        return float(lr_max) * (float(step) / float(warmup_steps))
    denom = max(1, int(total_steps) - int(warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(lr_max) * (float(lr_min_ratio) + (1.0 - float(lr_min_ratio)) * cos_val)


def compute_hidden_distill_weight(
    step: int,
    total_steps: int,
    base_weight: float,
    decay: str = "cosine",
    min_ratio: float = 0.0,
) -> float:
    """Schedule for macro-block hidden-state distillation weight at 1-indexed `step`."""
    w0 = float(base_weight)
    if w0 <= 0.0 or decay == "constant" or total_steps <= 1:
        return w0
    prog = min(1.0, max(0.0, float(step - 1) / float(max(1, total_steps - 1))))
    if decay == "cosine":
        factor = float(min_ratio) + (1.0 - float(min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * prog))
    elif decay == "linear":
        factor = float(min_ratio) + (1.0 - float(min_ratio)) * (1.0 - prog)
    else:
        raise ValueError(f"Unsupported hidden_distill_decay={decay!r}")
    return w0 * factor


# ============================================================================
# SECTION 3: Lightweight Forward-Hook Macro-Block Capture & Safe Megakernel Scope
# ============================================================================


class _MacroBlockCaptureContext:
    """Context manager attaching lightweight forward hooks on `model.macro_blocks[m]`
    to capture macro-block outputs WITHOUT `return_trace=True` (`0` `S_states` retention!)
    and guaranteeing unconditional hook removal & tensor release in `finally:`."""

    def __init__(self, model: mb70.QwenHybridTeacher | mb70.ChordV70Model, *, detach: bool) -> None:
        self.model = model
        self.detach = bool(detach)
        self.n_macros = len(model.macro_blocks)
        self.outputs: list[torch.Tensor | None] = [None] * self.n_macros
        self._handles: list[Any] = []

    def clear(self) -> None:
        for i in range(self.n_macros):
            self.outputs[i] = None

    def get_outputs(self) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for idx, t in enumerate(self.outputs):
            if t is None:
                raise RuntimeError(
                    f"Macro-block forward hook did not fire for macro_blocks[{idx}] on {type(self.model).__name__}"
                )
            out.append(t)
        return out

    def __enter__(self) -> _MacroBlockCaptureContext:
        try:
            for m_idx, blk in enumerate(self.model.macro_blocks):

                def _make_hook(idx: int) -> Callable[..., None]:
                    def _hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
                        ten = output[0] if isinstance(output, tuple) else output
                        if not isinstance(ten, torch.Tensor):
                            raise TypeError(
                                f"Expected Tensor from macro_blocks[{idx}], got {type(ten).__name__}"
                            )
                        self.outputs[idx] = ten.detach() if self.detach else ten

                    return _hook

                self._handles.append(blk.register_forward_hook(_make_hook(m_idx)))
        except BaseException:
            self._remove_all()
            raise
        return self

    def _remove_all(self) -> None:
        self.clear()
        while self._handles:
            h = self._handles.pop()
            try:
                h.remove()
            except Exception:
                pass

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._remove_all()


def _forward_pre_lm_head(
    model: mb70.QwenHybridTeacher | mb70.ChordV70Model,
    input_ids: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    attn_mode: str | None = None,
) -> torch.Tensor:
    """Run `embed_tokens -> macro_blocks (return_trace=False) -> final_norm` without
    allocating `[B, T, V]` logits, firing every forward hook registered on `macro_blocks[m]`,
    and cleanly bridging native FP16 `embed_tokens` into FP32 `macro_blocks` (preserving exact
    FP16 `embed_tokens.weight.grad` during backward!)."""
    h = model.embed_tokens(input_ids)
    if len(model.macro_blocks) > 0:
        core_param = next(model.macro_blocks[0].parameters(), None)
        if core_param is not None and h.dtype != core_param.dtype:
            h = h.to(dtype=core_param.dtype)
    is_student = isinstance(model, mb70.ChordV70Model)
    for blk in model.macro_blocks:
        if is_student:
            h = blk(h, doc_ids=doc_ids, attn_mode=attn_mode, return_trace=False)
        else:
            h = blk(h, doc_ids=doc_ids, return_trace=False)
    return model.final_norm(h)


class _MegakernelScope:
    """Caller-safe SM 7.5 megakernel hook scope (`cuda_v70_megakernel.py`, B8!).

    - NEVER passes an already-hooked `student` to `enable_chord_v70_megakernel` so an internal
      exception/interrupt inside `enable_chord_v70_megakernel` can NEVER strip caller-owned
      `_v70_mk_hooks` on `student` (zero edits to frozen `cuda_v70_megakernel.py`!).
    - Tracks pre-existing optimizer/core hook state and unconditionally rolls back ANY newly
      attached optimizer backends on normal exit, `Exception`, OR `BaseException` (`KeyboardInterrupt`).
    """

    def __init__(
        self,
        student: mb70.ChordV70Model,
        optimizer: Any,
        *,
        use_megakernel: bool,
        use_megakernel_explicit: bool,
        device: torch.device,
        _mk_mod_override: Any | None = None,
    ) -> None:
        self.student: mb70.ChordV70Model | None = student
        self.optimizer: Any | None = optimizer
        self.use_megakernel = bool(use_megakernel)
        self.use_megakernel_explicit = bool(use_megakernel_explicit)
        self.device = device
        self.mk_mod: Any | None = _mk_mod_override
        self.info: dict[str, Any] | None = None
        self.active_runtime: bool = False
        self._preexisting_hooked_ids: set[int] = set()
        self._preexisting_opt_hooks: bool = False
        self._preexisting_core_hooks: bool = False
        self._opt_attach_attempted: bool = False

    @staticmethod
    def _count_existing_model_hooks(model: nn.Module) -> dict[str, int]:
        counts = {
            "delta_banks_hooked": 0,
            "qwen_delta_hooked": 0,
            "conj_convs_hooked": 0,
            "rmsnorm_gated_hooked": 0,
        }
        for mod in model.modules():
            if "_v70_mk_hooks" not in mod.__dict__:
                continue
            cname = type(mod).__name__
            if isinstance(mod, mb70.ChordV70DeltaBank) or cname == "ChordV70DeltaBank":
                counts["delta_banks_hooked"] += 1
            elif isinstance(mod, mb70.QwenGatedDeltaNetMixer) or cname == "QwenGatedDeltaNetMixer":
                counts["qwen_delta_hooked"] += 1
            elif isinstance(mod, mb70.SegConjConv4SiLU) or cname == "SegConjConv4SiLU":
                counts["conj_convs_hooked"] += 1
            elif isinstance(mod, mb70.RMSNormGatedV70) or cname == "RMSNormGatedV70":
                counts["rmsnorm_gated_hooked"] += 1
        return counts

    def __enter__(self) -> _MegakernelScope:
        assert self.student is not None and self.optimizer is not None
        self._preexisting_hooked_ids = {
            id(m) for m in self.student.modules() if "_v70_mk_hooks" in m.__dict__
        }
        self._preexisting_opt_hooks = "_v70_mk_opt_hooks" in self.optimizer.__dict__
        core_opt = getattr(self.optimizer, "core_opt", None)
        self._preexisting_core_hooks = (
            core_opt is not None and "_v70_mk_v67_core_hooks" in core_opt.__dict__
        )
        if self.device.type != "cuda" and self.mk_mod is None:
            return self
        if not self.use_megakernel:
            if self.use_megakernel_explicit:
                raise RuntimeError(
                    "Explicit use_megakernel_explicit=True requested with use_megakernel=False on CUDA"
                )
            return self

        if self.mk_mod is None:
            self.mk_mod = _import_megakernel_v70()
        pilot70 = _import_pilot_v70()
        try:
            self._opt_attach_attempted = True
            if self._preexisting_hooked_ids:
                # Caller already installed model hooks on `self.student`: pass a dummy empty module so
                # `enable_chord_v70_megakernel` ONLY attaches optimizer backends and NEVER touches `self.student`!
                info_raw = self.mk_mod.enable_chord_v70_megakernel(
                    nn.Module(),
                    optimizer=self.optimizer,
                    fast_train=True,
                )
                self.info = dict(info_raw) if isinstance(info_raw, Mapping) else {}
                self.info.update(self._count_existing_model_hooks(self.student))
                self.info["reused_caller_model_hooks"] = True
            else:
                self.info = self.mk_mod.enable_chord_v70_megakernel(
                    self.student,
                    optimizer=self.optimizer,
                    fast_train=True,
                )
            self.active_runtime = bool(
                pilot70._verify_megakernel_enable_result(
                    self.info,
                    model=self.student,
                    explicit=self.use_megakernel_explicit,
                    expect_model_hooks=True,
                    expect_optimizer=True,
                    context="KL<=0.05 healing_engine_v70",
                )
            )
        except BaseException:
            self._teardown()
            raise
        return self

    def _teardown(self) -> None:
        try:
            if self.mk_mod is not None:
                if self._opt_attach_attempted and self.optimizer is not None:
                    try:
                        # Clean up ONLY optimizer hooks that were NOT pre-existing before this scope!
                        if (not self._preexisting_opt_hooks) and ("_v70_mk_opt_hooks" in self.optimizer.__dict__):
                            opt_hooks = self.optimizer.__dict__.pop("_v70_mk_opt_hooks", None)
                            if (
                                isinstance(opt_hooks, dict)
                                and getattr(self.optimizer, "_vocab_chunk_backend_fn", None)
                                is opt_hooks.get("installed_vocab_backend")
                            ):
                                self.optimizer._vocab_chunk_backend_fn = opt_hooks.get("prev_vocab_backend")
                        core_opt = getattr(self.optimizer, "core_opt", None)
                        if (
                            core_opt is not None
                            and (not self._preexisting_core_hooks)
                            and ("_v70_mk_v67_core_hooks" in core_opt.__dict__)
                        ):
                            disable_core_fn = getattr(self.mk_mod, "disable_v67_core_o6_megakernel", None)
                            if callable(disable_core_fn):
                                disable_core_fn(core_opt)
                            else:
                                self.mk_mod.disable_chord_v70_megakernel(None, optimizer=self.optimizer)
                    except Exception:
                        pass
                    self._opt_attach_attempted = False
                # Restore ONLY modules hooked by this scope, leaving caller-owned `_v70_mk_hooks` untouched!
                if self.student is not None and not self._preexisting_hooked_ids:
                    restore_fn = getattr(self.mk_mod, "_restore_instance_forward", None)
                    for mod in self.student.modules():
                        if id(mod) not in self._preexisting_hooked_ids and "_v70_mk_hooks" in mod.__dict__:
                            if callable(restore_fn):
                                restore_fn(mod)
                            else:
                                self.mk_mod.disable_chord_v70_megakernel(mod, optimizer=None)
        finally:
            self.optimizer = None
            self.student = None

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._teardown()


# ============================================================================
# SECTION 4: Zero-Optimizer-State Low-Rank Hashed N-Gram Residual (`Chord.V72`)
# ============================================================================


def compute_doc_safe_ngram_buckets(
    input_ids: torch.Tensor,
    doc_ids: torch.Tensor | None,
    *,
    order: int,
    num_buckets: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic vectorized document-boundary-safe `order`-gram hashing on CPU or CUDA.

    Returns `(buckets [B, T] int64 in [0, num_buckets-1], valid_mask [B, T] bool)`.
    Positions with `t < order - 1` or any token in the `order`-token window crossing a
    document boundary receive `valid_mask = False` and bucket `0`.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids [B, T], got {tuple(input_ids.shape)}")
    if not _is_real_int(order) or order < 2:
        raise ValueError(f"order must be int >= 2, got {order!r}")
    if not _is_real_int(num_buckets) or num_buckets < 1:
        raise ValueError(f"num_buckets must be int >= 1, got {num_buckets!r}")

    bsz, seq_len = int(input_ids.size(0)), int(input_ids.size(1))
    dev = input_ids.device
    if seq_len < order:
        return (
            torch.zeros((bsz, seq_len), dtype=torch.long, device=dev),
            torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev),
        )

    ids64 = input_ids.to(dtype=torch.int64)
    if doc_ids is not None:
        if tuple(doc_ids.shape) != (bsz, seq_len):
            raise ValueError(f"doc_ids shape {tuple(doc_ids.shape)} != input_ids shape {(bsz, seq_len)}")
        doc64 = doc_ids.to(device=dev, dtype=torch.int64)
    else:
        doc64 = None

    mul_a = 0x517CC1B727220A95
    mul_b = 0x2545F4914F6CDD1D
    seed_init = 0x6A09E667F3BCC909

    span = seq_len - order + 1
    h = torch.full((bsz, span), seed_init, dtype=torch.int64, device=dev)
    valid = torch.ones((bsz, span), dtype=torch.bool, device=dev)
    cur_doc = doc64[:, order - 1 :] if doc64 is not None else None

    for lag in range(order):
        start = order - 1 - lag
        end = seq_len - lag
        tok_slice = ids64[:, start:end]
        if cur_doc is not None and doc64 is not None and lag > 0:
            valid = valid & doc64[:, start:end].eq(cur_doc)
        x = (tok_slice + (lag + 1) * 0x9E3779B9) * mul_a
        x = x ^ (x >> 30)
        h = (h ^ x) * mul_b
        h = h ^ (h >> 27)

    bucket_valid = torch.remainder(h & 0x7FFFFFFFFFFFFFFF, int(num_buckets))
    buckets = torch.zeros((bsz, seq_len), dtype=torch.long, device=dev)
    valid_full = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
    buckets[:, order - 1 :] = torch.where(valid, bucket_valid, torch.zeros_like(bucket_valid))
    valid_full[:, order - 1 :] = valid
    return buckets, valid_full


class LowRankHashedNGramResidual(nn.Module):
    """Zero-optimizer-state low-rank hashed N-Gram residual corrector (`Chord.V72` `NGramTrainingBoundsV72`).

    Implements every Lean `Chord.V72` contract simultaneously:
      - `state_split`: All state lives in buffers (`0` trainable parameters -> `0 B/param` O6/AdamW
        moment overhead on the external table; backbone stays exact `4.0 B/param`!).
      - `lowrank_variance_projection`: Column-orthonormal basis `U in R^{d_S x r}` (`U^T U = I_r`)
        fitted from the exact top-`r` right singular vectors of `student.lm_head.weight`.
      - `fiber_ridge` & `risk_strict` & `refresh`: Closed-form Gauss-Seidel KL majorizer refresh
        using the exact `[r, r]` majorizer `H_ub = 0.5 * U^T (W_H^S)^T W_H^S U + eps I_r` (valid
        since `lambda_max(diag(p) - p p^T) <= 1/2` universally!) and exact empirical-Bayes
        shrinkage `a_k = n_k / (n_k + l_ridge)`.
      - `dropout` & `backbone` & `deploy_le`: Unscaled training dropout `p` protects backbone
        curvature (`1 - (1 - p) a_k >= p`), while deterministic deployment scales by `(1 - p)`.
    """

    basis_u: torch.Tensor
    table: torch.Tensor
    total_counts: torch.Tensor
    accum_grad: torch.Tensor
    accum_counts: torch.Tensor
    h_ub: torch.Tensor

    def __init__(
        self,
        hidden_size: int,
        *,
        rank: int = 64,
        num_buckets: int = 65536,
        order: int = 3,
        shrinkage: float = 0.1,
        dropout: float = 0.1,
        max_scale: float = 4.0,
        vocab_chunk_size: int = 16384,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if not _is_real_int(hidden_size) or hidden_size < 1:
            raise ValueError(f"hidden_size must be int >= 1, got {hidden_size!r}")
        if not _is_real_int(rank) or rank < 1:
            raise ValueError(f"rank must be int >= 1, got {rank!r}")
        if not _is_real_int(num_buckets) or num_buckets < 1:
            raise ValueError(f"num_buckets must be int >= 1, got {num_buckets!r}")
        if not _is_real_int(order) or not (2 <= order <= 8):
            raise ValueError(f"order must be int in [2, 8], got {order!r}")
        if not _is_real_number(shrinkage) or (not math.isfinite(float(shrinkage))) or float(shrinkage) < 0.0:
            raise ValueError(f"shrinkage must be finite >= 0, got {shrinkage!r}")
        if not _is_real_number(dropout) or (not math.isfinite(float(dropout))) or not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {dropout!r}")
        if not _is_real_number(max_scale) or (not math.isfinite(float(max_scale))) or float(max_scale) <= 0.0:
            raise ValueError(f"max_scale must be finite > 0, got {max_scale!r}")

        self.hidden_size = int(hidden_size)
        self.requested_rank = int(rank)
        self.effective_rank = min(int(rank), int(hidden_size))
        self.num_buckets = int(num_buckets)
        self.order = int(order)
        self.shrinkage = float(shrinkage)
        self.dropout = float(dropout)
        self.max_scale = float(max_scale)
        self.vocab_chunk_size = max(1, int(vocab_chunk_size))
        self.num_refreshes: int = 0
        self.num_refresh_rollbacks: int = 0
        self.last_active_buckets_refreshed: int = 0
        self.last_refresh_mode: str = "none"
        self.basis_ortho_err: float = 0.0
        self._step_staged: list[tuple[torch.Tensor, torch.Tensor]] = []

        dev = device if device is not None else torch.device("cpu")
        u_init = torch.eye(self.hidden_size, self.effective_rank, dtype=torch.float32, device=dev)
        self.register_buffer("basis_u", u_init)
        self.register_buffer("table", torch.zeros((self.num_buckets, self.effective_rank), dtype=torch.float32, device=dev))
        self.register_buffer("total_counts", torch.zeros((self.num_buckets,), dtype=torch.float32, device=dev))
        self.register_buffer("accum_grad", torch.zeros((self.num_buckets, self.effective_rank), dtype=torch.float32, device=dev))
        self.register_buffer("accum_counts", torch.zeros((self.num_buckets,), dtype=torch.float32, device=dev))
        self.register_buffer("h_ub", torch.eye(self.effective_rank, dtype=torch.float32, device=dev))

    def memory_bytes(self) -> int:
        total = 0
        for buf in self.buffers():
            total += int(buf.numel()) * int(buf.element_size())
        return total

    @staticmethod
    @torch.no_grad()
    def _streamed_lm_head_gram_f64(lm_head_weight: torch.Tensor, vocab_chunk_size: int) -> torch.Tensor:
        """Compute exact `[d_S, d_S]` FP64 Gram `W_H^T W_H` in streamed vocab slices (zero `[V, V]` alloc)."""
        with _no_autocast_ctx():
            w = lm_head_weight.detach()
            v_dim, d_dim = int(w.size(0)), int(w.size(1))
            gram = torch.zeros((d_dim, d_dim), dtype=torch.float64, device=w.device)
            chunk = max(1, int(vocab_chunk_size))
            for st in range(0, v_dim, chunk):
                en = min(v_dim, st + chunk)
                wc = w[st:en].to(dtype=torch.float64)
                gram.add_(wc.t() @ wc)
            return 0.5 * (gram + gram.t())

    @torch.no_grad()
    def fit_basis_from_lm_head(self, lm_head_weight: torch.Tensor) -> float:
        """Fit exact column-orthonormal top-`r` right singular vectors `U` of `lm_head_weight`
        and initialize exact `[r, r]` KL quadratic majorizer `H_ub = 0.5 * U^T G_H U + eps I`."""
        with _no_autocast_ctx():
            gram = self._streamed_lm_head_gram_f64(lm_head_weight, self.vocab_chunk_size)
            _evals, evecs = torch.linalg.eigh(gram)
            r = self.effective_rank
            top_vecs = evecs[:, -r:].flip(dims=(1,)).contiguous()
            q_mat, _ = torch.linalg.qr(top_vecs, mode="reduced")
            ortho_err = float((q_mat.t() @ q_mat - torch.eye(r, dtype=torch.float64, device=q_mat.device)).norm().item())
            self.basis_ortho_err = ortho_err
            self.basis_u.copy_(q_mat.to(device=self.basis_u.device, dtype=torch.float32))
            self.update_majorizer_from_lm_head(lm_head_weight)
            return ortho_err

    @torch.no_grad()
    def update_majorizer_from_lm_head(self, lm_head_weight: torch.Tensor, eps: float = 1.0e-5) -> None:
        """Compute exact `[r, r]` quadratic KL majorizer `H_ub = 0.5 * U^T (W_H^T W_H) U + eps I_r`."""
        with _no_autocast_ctx():
            gram = self._streamed_lm_head_gram_f64(lm_head_weight, self.vocab_chunk_size)
            u64 = self.basis_u.detach().to(device=gram.device, dtype=torch.float64)
            proj = u64.t() @ gram @ u64
            proj = 0.5 * (proj + proj.t())
            eye_r = torch.eye(self.effective_rank, dtype=torch.float64, device=gram.device)
            h_mat = 0.5 * proj + float(eps) * eye_r
            self.h_ub.copy_(h_mat.to(device=self.h_ub.device, dtype=torch.float32))

    @torch.no_grad()
    def compute_residual(
        self,
        input_ids: torch.Tensor,
        doc_ids: torch.Tensor | None,
        *,
        training: bool,
        dtype: torch.dtype,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute detached low-rank N-Gram residual `delta_h [B, T, d_S]` plus `(buckets, active_mask)`."""
        dev = self.table.device
        ids_dev = input_ids.to(device=dev)
        doc_dev = None if doc_ids is None else doc_ids.to(device=dev)
        buckets, valid_mask = compute_doc_safe_ngram_buckets(
            ids_dev,
            doc_dev,
            order=self.order,
            num_buckets=self.num_buckets,
        )
        with _no_autocast_ctx():
            v_low = self.table[buckets]
            if training:
                if self.dropout > 0.0:
                    rand_vals = torch.rand(buckets.shape, device=dev, dtype=torch.float32, generator=rng)
                    keep = valid_mask & (rand_vals >= self.dropout)
                else:
                    keep = valid_mask
                v_eff = torch.where(keep.unsqueeze(-1), v_low, torch.zeros_like(v_low))
                active_mask = keep
            else:
                deploy_scale = 1.0 - self.dropout
                v_eff = torch.where(valid_mask.unsqueeze(-1), v_low * deploy_scale, torch.zeros_like(v_low))
                active_mask = valid_mask
            delta_h = torch.matmul(v_eff, self.basis_u.t()).to(dtype=dtype)
        return delta_h, buckets, active_mask

    @torch.no_grad()
    def begin_step_staging(self) -> None:
        """Start a fresh per-step staging buffer (merged into persistent stats ONLY on committed step, B4!)."""
        self._step_staged.clear()

    @torch.no_grad()
    def discard_step_staging(self) -> None:
        """Discard uncommitted per-step staged stats on scaler overflow / O6 guard skip (B4!)."""
        self._step_staged.clear()

    @torch.no_grad()
    def stage_kl_gradient_from_prob_diff(
        self,
        buckets_chunk: torch.Tensor,
        active_mask_chunk: torch.Tensor,
        prob_diff_f32: torch.Tensor,
        lm_head_weight: torch.Tensor,
    ) -> int:
        """Compute exact FP32 `U^T g_h` into transient per-step staging (ZERO writes to persistent buffers, B4!)."""
        with _no_autocast_ctx():
            if not bool(active_mask_chunk.any().item()):
                return 0
            w_h = lm_head_weight.detach()
            if w_h.dtype == torch.float32:
                g_h_c = torch.matmul(prob_diff_f32, w_h)
            else:
                v_dim, d_dim = int(w_h.size(0)), int(w_h.size(1))
                g_h_c = torch.zeros((int(prob_diff_f32.size(0)), d_dim), dtype=torch.float32, device=prob_diff_f32.device)
                v_chunk = max(1, self.vocab_chunk_size)
                for v0 in range(0, v_dim, v_chunk):
                    v1 = min(v_dim, v0 + v_chunk)
                    g_h_c.add_(torch.matmul(prob_diff_f32[:, v0:v1], w_h[v0:v1].to(dtype=torch.float32)))
            idx = buckets_chunk[active_mask_chunk].to(device=self.table.device, dtype=torch.long)
            g_sel = g_h_c[active_mask_chunk].detach().to(device=self.table.device, dtype=torch.float32)
            if not bool(torch.isfinite(g_sel).all().item()):
                return 0
            g_low = torch.matmul(g_sel, self.basis_u)
            self._step_staged.append((idx, g_low))
            return int(idx.numel())

    @torch.no_grad()
    def commit_step_staging(self) -> int:
        """Scatter committed per-step staged gradients/counts into persistent accumulators (B4!)."""
        total = 0
        with _no_autocast_ctx():
            while self._step_staged:
                idx, g_low = self._step_staged.pop()
                self.accum_grad.index_add_(0, idx, g_low)
                ones = torch.ones((idx.numel(),), dtype=torch.float32, device=self.table.device)
                self.accum_counts.index_add_(0, idx, ones)
                total += int(idx.numel())
        return total

    @torch.no_grad()
    def accumulate_kl_gradient(
        self,
        buckets_flat: torch.Tensor,
        active_mask_flat: torch.Tensor,
        grad_h_flat: torch.Tensor,
    ) -> int:
        """Accumulate unscaled per-token KL gradients `U^T g_h` for active (valid & non-dropped) tokens."""
        with _no_autocast_ctx():
            if not bool(active_mask_flat.any().item()):
                return 0
            idx = buckets_flat[active_mask_flat].to(device=self.table.device, dtype=torch.long)
            g_sel = grad_h_flat[active_mask_flat].detach().to(device=self.table.device, dtype=torch.float32)
            if not bool(torch.isfinite(g_sel).all().item()):
                return 0
            g_low = torch.matmul(g_sel, self.basis_u)
            self.accum_grad.index_add_(0, idx, g_low)
            ones = torch.ones((idx.numel(),), dtype=torch.float32, device=self.table.device)
            self.accum_counts.index_add_(0, idx, ones)
            return int(idx.numel())

    @torch.no_grad()
    def accumulate_from_prob_diff_streamed(
        self,
        buckets_chunk: torch.Tensor,
        active_mask_chunk: torch.Tensor,
        prob_diff_f32: torch.Tensor,
        lm_head_weight: torch.Tensor,
    ) -> int:
        """Compute exact FP32 `g_h = (p_S - p_T) @ W_H` in vocab chunks (zero full `[V, d_S]` FP32 copy
        even when `lm_head_weight` is native FP16!) and accumulate into active N-Gram buckets."""
        with _no_autocast_ctx():
            if not bool(active_mask_chunk.any().item()):
                return 0
            w_h = lm_head_weight.detach()
            if w_h.dtype == torch.float32:
                g_h_c = torch.matmul(prob_diff_f32, w_h)
            else:
                v_dim, d_dim = int(w_h.size(0)), int(w_h.size(1))
                g_h_c = torch.zeros((int(prob_diff_f32.size(0)), d_dim), dtype=torch.float32, device=prob_diff_f32.device)
                v_chunk = max(1, self.vocab_chunk_size)
                for v0 in range(0, v_dim, v_chunk):
                    v1 = min(v_dim, v0 + v_chunk)
                    g_h_c.add_(torch.matmul(prob_diff_f32[:, v0:v1], w_h[v0:v1].to(dtype=torch.float32)))
            return self.accumulate_kl_gradient(buckets_chunk, active_mask_chunk, g_h_c)

    @torch.no_grad()
    def refresh_exact_gauss_seidel(
        self,
        teacher: mb70.QwenHybridTeacher,
        student: mb70.ChordV70Model,
        refresh_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
        *,
        kl_chunk_tokens: int = 32,
        attn_mode: str | None = None,
    ) -> dict[str, Any]:
        """Exact zero-staleness post-update Gauss-Seidel majorizer refresh (`Chord.V72.refresh` &
        `fiber_ridge`, closing B5!).

        Recomputes exact unscaled KL gradients `g_h = (W_H^S)^T (p_S(v_k) - p_T)` directly against
        the frozen post-update `(teacher, student, lm_head, table)` over `refresh_batches` (0%
        staleness!), computes the exact matching `[r, r]` majorizer `H_ub = 0.5 U^T (W_H^S)^T W_H^S U
        + eps I_r`, updates active buckets in closed form, and verifies monotonic non-increase of
        the regularized KL objective on `refresh_batches` (rolling back atomically on violation!).
        """
        if not refresh_batches:
            self.last_active_buckets_refreshed = 0
            return {"updated_buckets": 0, "accepted": False, "reason": "empty_refresh_batches"}

        t_device = next(teacher.parameters()).device
        s_device = next(student.parameters()).device
        was_student_training = bool(student.training)
        teacher.eval()
        student.eval()
        chunk_sz = max(1, int(kl_chunk_tokens))

        # Freshly clear accumulators — ZERO stale gradients from prior model weights!
        self.accum_grad.zero_()
        self.accum_counts.zero_()
        self._step_staged.clear()

        try:
            with _no_autocast_ctx():
                t_lm_dt = teacher.lm_head.weight.dtype
                s_lm_dt = student.lm_head.weight.dtype
                self.update_majorizer_from_lm_head(student.lm_head.weight)

                # Pass 1: Exact frozen-model KL & projected gradients at current `self.table` (scale 1.0)
                kl_before_sum = 0.0
                cached_hidden: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
                for inp, doc in refresh_batches:
                    t_h = _forward_pre_lm_head(teacher, inp.to(device=t_device), doc_ids=doc.to(device=t_device))
                    s_in = inp.to(device=s_device)
                    s_doc = doc.to(device=s_device)
                    s_h = _forward_pre_lm_head(student, s_in, doc_ids=s_doc, attn_mode=attn_mode)

                    buckets, valid_mask = compute_doc_safe_ngram_buckets(
                        s_in, s_doc, order=self.order, num_buckets=self.num_buckets
                    )
                    v_cur = torch.where(valid_mask.unsqueeze(-1), self.table[buckets], torch.zeros_like(self.table[buckets]))
                    s_h_eff = s_h + torch.matmul(v_cur, self.basis_u.t()).to(dtype=s_h.dtype)

                    t_flat = t_h.reshape(-1, t_h.size(-1))
                    s_eff_flat = s_h_eff.reshape(-1, s_h_eff.size(-1))
                    bkt_flat = buckets.reshape(-1)
                    val_flat = valid_mask.reshape(-1)
                    n_tok = int(t_flat.size(0))

                    for st in range(0, n_tok, chunk_sz):
                        en = min(n_tok, st + chunk_sz)
                        t_in_c = t_flat[st:en]
                        if t_in_c.dtype != t_lm_dt:
                            t_in_c = t_in_c.to(dtype=t_lm_dt)
                        zt_f = teacher.lm_head(t_in_c).to(device=s_device, dtype=torch.float32)

                        s_in_c = s_eff_flat[st:en]
                        if s_in_c.dtype != s_lm_dt:
                            s_in_c = s_in_c.to(dtype=s_lm_dt)
                        zs_f = student.lm_head(s_in_c).to(dtype=torch.float32)

                        log_pt = F.log_softmax(zt_f, dim=-1)
                        log_ps = F.log_softmax(zs_f, dim=-1)
                        pt = log_pt.exp()
                        kl_tok = (pt * (log_pt - log_ps)).sum(dim=-1).clamp_min(0.0)
                        val_c = val_flat[st:en]
                        if bool(val_c.any().item()):
                            kl_before_sum += float(kl_tok[val_c].sum().item())
                            p_diff = (log_ps.exp() - pt).detach()
                            self.accumulate_from_prob_diff_streamed(
                                bkt_flat[st:en],
                                val_c,
                                p_diff,
                                student.lm_head.weight,
                            )
                        del zt_f, zs_f, log_pt, log_ps, pt, kl_tok

                    cached_hidden.append((
                        t_h.detach().to(device="cpu"),
                        s_h.detach().to(device="cpu"),
                        buckets.detach().to(device="cpu"),
                        valid_mask.detach().to(device="cpu"),
                    ))
                    del t_h, s_h, s_h_eff, v_cur, buckets, valid_mask

                active_idx = torch.nonzero(self.accum_counts > 0.0, as_tuple=False).reshape(-1)
                if active_idx.numel() == 0:
                    self.last_active_buckets_refreshed = 0
                    self.last_refresh_mode = "exact_post_update_gauss_seidel"
                    return {"updated_buckets": 0, "accepted": False, "reason": "no_active_buckets"}

                h64 = self.h_ub.detach().to(dtype=torch.float64)
                h64 = 0.5 * (h64 + h64.t())
                v_prev_active = self.table[active_idx].detach().clone()
                cnt_prev_active = self.total_counts[active_idx].detach().clone()

                # Regularized objective before update: sum_{i in active} KL_i + (l/2) sum_k v_k^T H_ub v_k
                v_prev64 = v_prev_active.to(dtype=torch.float64)
                reg_before = 0.5 * float(self.shrinkage) * float(((v_prev64 @ h64) * v_prev64).sum().item())
                obj_before = kl_before_sum + reg_before

                # Closed-form Gauss-Seidel update using ONLY current-batch exact counts & gradients!
                try:
                    chol = torch.linalg.cholesky(h64)
                except RuntimeError:
                    evals, evecs = torch.linalg.eigh(h64)
                    floor = max(1.0e-5, float(evals.max().item()) * 1.0e-6)
                    h64 = (evecs * evals.clamp_min(floor).unsqueeze(0)) @ evecs.t()
                    chol = torch.linalg.cholesky(h64)

                cnt_win = self.accum_counts[active_idx].to(dtype=torch.float64)
                g_sum = self.accum_grad[active_idx].to(dtype=torch.float64)
                g_mean = g_sum / cnt_win.unsqueeze(1)
                step_dir = torch.cholesky_solve(g_mean.t(), chol).t()
                # Exact majorizer minimizer for the current refresh batch objective `sum_{i in k} KL_i + (l/2) v_k^T H_ub v_k`
                a_shrink = cnt_win / (cnt_win + float(self.shrinkage))
                v_cand = a_shrink.unsqueeze(1) * (v_prev64 - step_dir)

                norms = v_cand.norm(dim=-1, keepdim=True)
                scale = torch.clamp(float(self.max_scale) / norms.clamp_min(1.0e-12), max=1.0)
                v_cand = v_cand * scale
                v_cand32 = v_cand.to(dtype=torch.float32)

                fin_rows = torch.isfinite(v_cand32).all(dim=-1)
                if not bool(fin_rows.all().item()):
                    v_cand32 = torch.where(fin_rows.unsqueeze(-1), v_cand32, v_prev_active)

                table_mutated = False
                accepted = False
                try:
                    self.table[active_idx] = v_cand32
                    table_mutated = True

                    # Pass 2: Verify exact post-refresh regularized KL objective (reuse cached hidden states -> fast!)
                    kl_after_sum = 0.0
                    for t_h_cpu, s_h_cpu, bkt_cpu, val_cpu in cached_hidden:
                        t_h_d = t_h_cpu.to(device=t_device)
                        s_h_d = s_h_cpu.to(device=s_device)
                        bkt_d = bkt_cpu.to(device=s_device)
                        val_d = val_cpu.to(device=s_device)
                        v_new = torch.where(val_d.unsqueeze(-1), self.table[bkt_d], torch.zeros_like(self.table[bkt_d]))
                        s_eff = s_h_d + torch.matmul(v_new, self.basis_u.t()).to(dtype=s_h_d.dtype)
                        t_flat = t_h_d.reshape(-1, t_h_d.size(-1))
                        s_flat = s_eff.reshape(-1, s_eff.size(-1))
                        val_flat = val_d.reshape(-1)
                        n_tok = int(t_flat.size(0))
                        for st in range(0, n_tok, chunk_sz):
                            en = min(n_tok, st + chunk_sz)
                            val_c = val_flat[st:en]
                            if not bool(val_c.any().item()):
                                continue
                            t_in_c = t_flat[st:en]
                            if t_in_c.dtype != t_lm_dt:
                                t_in_c = t_in_c.to(dtype=t_lm_dt)
                            zt_f = teacher.lm_head(t_in_c).to(device=s_device, dtype=torch.float32)
                            s_in_c = s_flat[st:en]
                            if s_in_c.dtype != s_lm_dt:
                                s_in_c = s_in_c.to(dtype=s_lm_dt)
                            zs_f = student.lm_head(s_in_c).to(dtype=torch.float32)
                            log_pt = F.log_softmax(zt_f, dim=-1)
                            log_ps = F.log_softmax(zs_f, dim=-1)
                            kl_tok = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1).clamp_min(0.0)
                            kl_after_sum += float(kl_tok[val_c].sum().item())
                            del zt_f, zs_f, log_pt, log_ps, kl_tok
                        del t_h_d, s_h_d, bkt_d, val_d, v_new, s_eff

                    v_new64 = self.table[active_idx].detach().to(dtype=torch.float64)
                    reg_after = 0.5 * float(self.shrinkage) * float(((v_new64 @ h64) * v_new64).sum().item())
                    obj_after = kl_after_sum + reg_after

                    self.accum_grad.zero_()
                    self.accum_counts.zero_()
                    self.last_refresh_mode = "exact_post_update_gauss_seidel"

                    if (not math.isfinite(obj_after)) or (obj_after > obj_before + 1.0e-5 * max(1.0, obj_before)):
                        self.num_refresh_rollbacks += 1
                        self.last_active_buckets_refreshed = 0
                        return {
                            "updated_buckets": 0,
                            "accepted": False,
                            "obj_before": float(obj_before),
                            "obj_after": float(obj_after),
                        }

                    self.total_counts[active_idx] = (cnt_prev_active.to(dtype=torch.float64) + cnt_win).to(dtype=torch.float32)
                    accepted = True
                    n_updated = int(active_idx.numel())
                    self.num_refreshes += 1
                    self.last_active_buckets_refreshed = n_updated
                    return {
                        "updated_buckets": n_updated,
                        "accepted": True,
                        "obj_before": float(obj_before),
                        "obj_after": float(obj_after),
                        "kl_before": float(kl_before_sum),
                        "kl_after": float(kl_after_sum),
                    }
                finally:
                    # Unconditional rollback on rejection, Exception, OR BaseException (`KeyboardInterrupt`, F2!)
                    if table_mutated and not accepted:
                        self.table[active_idx] = v_prev_active
                        self.total_counts[active_idx] = cnt_prev_active
        finally:
            self.accum_grad.zero_()
            self.accum_counts.zero_()
            if was_student_training:
                student.train()

    @torch.no_grad()
    def refresh_closed_form(self, lm_head_weight: torch.Tensor | None = None) -> int:
        """Direct closed-form majorizer update from explicitly accumulated gradients (for unit/offline callers;
        engine training uses `refresh_exact_gauss_seidel` for exact zero-staleness `NGramTrainingBoundsV72.refresh`!)."""
        with _no_autocast_ctx():
            active_idx = torch.nonzero(self.accum_counts > 0.0, as_tuple=False).reshape(-1)
            if active_idx.numel() == 0:
                self.last_active_buckets_refreshed = 0
                return 0
            if lm_head_weight is not None:
                self.update_majorizer_from_lm_head(lm_head_weight)

            h64 = self.h_ub.detach().to(dtype=torch.float64)
            h64 = 0.5 * (h64 + h64.t())
            try:
                chol = torch.linalg.cholesky(h64)
            except RuntimeError:
                evals, evecs = torch.linalg.eigh(h64)
                floor = max(1.0e-5, float(evals.max().item()) * 1.0e-6)
                h64 = (evecs * evals.clamp_min(floor).unsqueeze(0)) @ evecs.t()
                chol = torch.linalg.cholesky(h64)

            cnt_win = self.accum_counts[active_idx].to(dtype=torch.float64)
            g_sum = self.accum_grad[active_idx].to(dtype=torch.float64)
            g_mean = g_sum / cnt_win.unsqueeze(1)
            step_dir = torch.cholesky_solve(g_mean.t(), chol).t()

            v_old = self.table[active_idx].to(dtype=torch.float64)
            n_eff = self.total_counts[active_idx].to(dtype=torch.float64) + cnt_win
            a_shrink = n_eff / (n_eff + float(self.shrinkage))
            v_cand = a_shrink.unsqueeze(1) * (v_old - step_dir)

            norms = v_cand.norm(dim=-1, keepdim=True)
            scale = torch.clamp(float(self.max_scale) / norms.clamp_min(1.0e-12), max=1.0)
            v_cand = v_cand * scale
            v_cand32 = v_cand.to(dtype=torch.float32)

            fin_rows = torch.isfinite(v_cand32).all(dim=-1)
            if bool(fin_rows.all().item()):
                self.table[active_idx] = v_cand32
                self.total_counts[active_idx] = n_eff.to(dtype=torch.float32)
                n_updated = int(active_idx.numel())
            else:
                good_idx = active_idx[fin_rows]
                if good_idx.numel() > 0:
                    self.table[good_idx] = v_cand32[fin_rows]
                    self.total_counts[good_idx] = n_eff[fin_rows].to(dtype=torch.float32)
                n_updated = int(good_idx.numel())

            self.accum_grad.zero_()
            self.accum_counts.zero_()
            self.num_refreshes += 1
            self.last_active_buckets_refreshed = n_updated
            self.last_refresh_mode = "accumulated_closed_form"
            return n_updated

    def snapshot_cpu(self) -> dict[str, torch.Tensor]:
        return {
            "basis_u": self.basis_u.detach().to(device="cpu", copy=True),
            "table": self.table.detach().to(device="cpu", copy=True),
            "total_counts": self.total_counts.detach().to(device="cpu", copy=True),
            "h_ub": self.h_ub.detach().to(device="cpu", copy=True),
        }

    @torch.no_grad()
    def prepare_restore_from_cpu(self, snap: Mapping[str, Any]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Phase-1 atomic prevalidation for restoring N-Gram buffers (zero mutations on error, B7!)."""
        if not isinstance(snap, Mapping):
            raise ValueError(f"Expected ngram_buffers Mapping, got {type(snap).__name__}")
        req_keys = ("basis_u", "table", "total_counts", "h_ub")
        staged: list[tuple[torch.Tensor, torch.Tensor]] = []
        for key in req_keys:
            if key not in snap:
                raise KeyError(f"NGram snapshot missing key {key!r}")
            src = snap[key]
            if not isinstance(src, torch.Tensor):
                raise TypeError(f"ngram.{key}: expected Tensor, got {type(src).__name__}")
            dst = getattr(self, key)
            if tuple(dst.shape) != tuple(src.shape):
                raise ValueError(f"ngram.{key}: shape mismatch dst={tuple(dst.shape)} vs src={tuple(src.shape)}")
            if not bool(torch.isfinite(src).all().item()):
                raise ValueError(f"ngram.{key}: source tensor contains non-finite values")
            cast = src.detach().to(device=dst.device, dtype=dst.dtype, copy=True)
            if not bool(torch.isfinite(cast).all().item()):
                raise ValueError(f"ngram.{key}: post-cast tensor contains non-finite values")
            staged.append((dst, cast))
        extra = set(snap.keys()) - set(req_keys)
        if extra:
            raise KeyError(f"NGram snapshot contains unexpected keys: {sorted(extra)[:5]}")
        return staged

    @torch.no_grad()
    def restore_from_cpu(self, snap: Mapping[str, Any]) -> None:
        staged = self.prepare_restore_from_cpu(snap)
        for dst, cast in staged:
            dst.detach().copy_(cast)
        self.accum_grad.zero_()
        self.accum_counts.zero_()
        self._step_staged.clear()

    def diagnostics(self) -> dict[str, Any]:
        with torch.no_grad():
            populated = int((self.total_counts > 0.0).sum().item())
            norms = self.table.detach().float().norm(dim=-1)
            max_norm = float(norms.max().item()) if norms.numel() > 0 else 0.0
            mean_pop_norm = float(norms[self.total_counts > 0.0].mean().item()) if populated > 0 else 0.0
        return {
            "enabled": True,
            "trainable_parameters": int(sum(p.numel() for p in self.parameters())),
            "requested_rank": int(self.requested_rank),
            "effective_rank": int(self.effective_rank),
            "num_buckets": int(self.num_buckets),
            "order": int(self.order),
            "shrinkage": float(self.shrinkage),
            "dropout": float(self.dropout),
            "max_scale": float(self.max_scale),
            "basis_ortho_err": float(self.basis_ortho_err),
            "populated_buckets": int(populated),
            "populated_fraction": float(populated) / float(max(1, self.num_buckets)),
            "num_refreshes": int(self.num_refreshes),
            "num_refresh_rollbacks": int(self.num_refresh_rollbacks),
            "last_refresh_mode": str(self.last_refresh_mode),
            "last_active_buckets_refreshed": int(self.last_active_buckets_refreshed),
            "table_max_row_norm": float(max_norm),
            "table_mean_populated_row_norm": float(mean_pop_norm),
            "buffer_memory_mb": float(self.memory_bytes()) / (1024.0 * 1024.0),
        }


# ============================================================================
# SECTION 5: Diverse Document-Disjoint Streaming Healing Corpus Loader
# ============================================================================

_WIKITEXT_HEADER_RE = re.compile(r"^\s*=\s+[^=].*?=\s*$")


def compute_article_hash(text: str) -> str:
    """Canonical SHA-256 of normalized whitespace-collapsed article text for strict doc disjointness."""
    norm = " ".join(text.strip().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def compute_corpus_exclusion_hashes(articles: Iterable[str]) -> set[str]:
    """Build normalized SHA-256 exclusion set from validation/test articles."""
    out: set[str] = set()
    for art in articles:
        if isinstance(art, str) and art.strip():
            out.add(compute_article_hash(art))
    return out


def _iter_wikitext_articles_stream(rows: Iterable[dict[str, Any]]) -> Iterator[str]:
    """Stream full WikiText articles one-by-one on top-level `= Title =` boundaries (O(1) RAM!)."""
    cur: list[str] = []
    for row in rows:
        line = str(row.get("text", ""))
        if _WIKITEXT_HEADER_RE.match(line):
            if cur:
                joined = "".join(cur).strip()
                if joined:
                    yield joined
                cur = []
        if line.strip():
            cur.append(line)
    if cur:
        joined = "".join(cur).strip()
        if joined:
            yield joined


def _tokenize_article_ids(tokenizer: Any, text: str, eos_id: int | None) -> list[int]:
    """Tokenize one article cleanly for HuggingFace `BatchEncoding` (`UserDict`/`Mapping`),
    plain `dict`, attribute-bearing objects, tensors, or raw token lists (B1!)."""
    if not text or not text.strip():
        return []
    encoded = tokenizer(text, add_special_tokens=False)
    if isinstance(encoded, Mapping):
        if "input_ids" not in encoded:
            raise KeyError("Tokenizer mapping output missing 'input_ids'")
        ids_raw = encoded["input_ids"]
    elif hasattr(encoded, "input_ids"):
        ids_raw = encoded.input_ids
    else:
        ids_raw = encoded
    if isinstance(ids_raw, torch.Tensor):
        ids = [int(x) for x in ids_raw.reshape(-1).tolist()]
    elif isinstance(ids_raw, np.ndarray):
        ids = [int(x) for x in ids_raw.reshape(-1).tolist()]
    else:
        ids = [int(x) for x in ids_raw]
    if ids and eos_id is not None and ids[-1] != int(eos_id):
        ids.append(int(eos_id))
    return ids


def _stream_packed_batches_from_articles(
    article_source_fn: Callable[[int], Iterable[str]],
    tokenizer: Any,
    *,
    seq_len: int,
    batch_size: int,
    max_batches: int | None = None,
    excluded_hashes: set[str] | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Pack filtered, document-disjoint articles into `(input_ids [B, T], doc_ids [B, T])` CPU batches,
    incrementing `doc_id` strictly across documents AND across epochs."""
    if not _is_real_int(seq_len) or seq_len < 2:
        raise ValueError(f"seq_len must be int >= 2, got {seq_len!r}")
    if not _is_real_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be int >= 1, got {batch_size!r}")
    if max_batches is not None and (not _is_real_int(max_batches) or max_batches < 1):
        raise ValueError(f"max_batches must be int >= 1 or None, got {max_batches!r}")

    eos_id = getattr(tokenizer, "eos_token_id", None)
    excl = excluded_hashes or set()
    stride = int(batch_size) * int(seq_len)
    tok_buf: list[int] = []
    doc_buf: list[int] = []
    doc_id = 0
    emitted = 0
    epoch = 0

    while True:
        epoch_added_tokens = 0
        for art in article_source_fn(epoch):
            if not isinstance(art, str) or not art.strip():
                continue
            if excl and compute_article_hash(art) in excl:
                continue
            ids = _tokenize_article_ids(tokenizer, art, eos_id)
            if not ids:
                continue
            tok_buf.extend(ids)
            doc_buf.extend([doc_id] * len(ids))
            doc_id += 1
            epoch_added_tokens += len(ids)

            while len(tok_buf) >= stride:
                t_ten = torch.tensor(tok_buf[:stride], dtype=torch.long).view(batch_size, seq_len)
                d_ten = torch.tensor(doc_buf[:stride], dtype=torch.long).view(batch_size, seq_len)
                del tok_buf[:stride]
                del doc_buf[:stride]
                yield t_ten, d_ten
                emitted += 1
                if max_batches is not None and emitted >= max_batches:
                    return
        if epoch_added_tokens == 0:
            raise RuntimeError(
                "Filtered healing corpus stream produced zero usable tokens (all articles empty or excluded)"
            )
        if epoch == 0 and emitted == 0 and len(tok_buf) < stride:
            raise RuntimeError(
                f"Filtered healing corpus stream yielded only {len(tok_buf)} unique tokens (< batch_size*seq_len={stride})"
            )
        epoch += 1


def load_diverse_healing_stream(
    tokenizer: Any,
    *,
    corpus: str = "wikitext103",
    seq_len: int = 128,
    batch_size: int = 1,
    max_batches: int | None = None,
    exclude_article_hashes: set[str] | None = None,
    exclude_val_texts: Sequence[str] | None = None,
    cache_dir: str | None = None,
    seed: int = 20260700,
    shuffle_buffer_size: int = 256,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Load a diverse, document-disjoint streaming healing corpus (`wikitext2`, `wikitext103`,
    or `fineweb_edu` `sample-10BT`) yielding `(input_ids [B, T], doc_ids [B, T])` CPU tensors.

    Automatically excludes normalized SHA-256 hashes of WikiText validation articles (preventing
    validation leakage even when healing on `wikitext103` and validating on `wikitext2`!).
    """
    if corpus not in VALID_HEAL_CORPORA:
        raise ValueError(f"corpus must be one of {VALID_HEAL_CORPORA}, got {corpus!r}")
    if not _is_real_int(seq_len) or seq_len < 2:
        raise ValueError(f"seq_len must be int >= 2, got {seq_len!r}")
    if not _is_real_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be int >= 1, got {batch_size!r}")
    if max_batches is not None and (not _is_real_int(max_batches) or max_batches < 1):
        raise ValueError(f"max_batches must be int >= 1 or None, got {max_batches!r}")
    if not _is_real_int(shuffle_buffer_size) or shuffle_buffer_size < 1:
        raise ValueError(f"shuffle_buffer_size must be int >= 1, got {shuffle_buffer_size!r}")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            f"load_diverse_healing_stream(corpus={corpus!r}) requires HuggingFace `datasets` installed"
        ) from exc

    ds_kwargs: dict[str, Any] = {}
    if cache_dir is not None:
        ds_kwargs["cache_dir"] = cache_dir

    excluded: set[str] = set(exclude_article_hashes or ())
    if exclude_val_texts is not None:
        excluded.update(compute_corpus_exclusion_hashes(exclude_val_texts))

    # Unconditionally exclude WikiText-2 validation articles across ALL corpora (including `fineweb_edu`, B6!)
    wt2_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation", **ds_kwargs)
    excluded.update(compute_corpus_exclusion_hashes(_iter_wikitext_articles_stream(wt2_val)))

    if corpus in ("wikitext2", "wikitext103"):
        cfg_name = "wikitext-2-raw-v1" if corpus == "wikitext2" else "wikitext-103-raw-v1"
        if corpus == "wikitext103":
            wt103_val = load_dataset("Salesforce/wikitext", cfg_name, split="validation", **ds_kwargs)
            excluded.update(compute_corpus_exclusion_hashes(_iter_wikitext_articles_stream(wt103_val)))

        def _wt_source(epoch_idx: int) -> Iterator[str]:
            ds_tr = load_dataset("Salesforce/wikitext", cfg_name, split="train", streaming=True, **ds_kwargs)
            buf: list[str] = []
            rng = random.Random(int(seed) + 1009 * int(epoch_idx))
            for art in _iter_wikitext_articles_stream(ds_tr):
                buf.append(art)
                if len(buf) >= int(shuffle_buffer_size):
                    pick = rng.randrange(len(buf))
                    buf[pick], buf[-1] = buf[-1], buf[pick]
                    yield buf.pop()
            rng.shuffle(buf)
            yield from buf

        return _stream_packed_batches_from_articles(
            _wt_source,
            tokenizer,
            seq_len=seq_len,
            batch_size=batch_size,
            max_batches=max_batches,
            excluded_hashes=excluded,
        )

    def _fineweb_source(epoch_idx: int) -> Iterator[str]:
        ds_fw = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
            **ds_kwargs,
        )
        if hasattr(ds_fw, "shuffle"):
            ds_fw = ds_fw.shuffle(seed=int(seed) + 1009 * int(epoch_idx), buffer_size=int(shuffle_buffer_size))
        for row in ds_fw:
            txt = row.get("text", "")
            if isinstance(txt, str) and txt.strip():
                yield txt

    return _stream_packed_batches_from_articles(
        _fineweb_source,
        tokenizer,
        seq_len=seq_len,
        batch_size=batch_size,
        max_batches=max_batches,
        excluded_hashes=excluded,
    )


def iter_cyclic_batches(
    batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    shuffle: bool = False,
    seed: int = 20260700,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Cycle cleanly over a non-empty finite sequence of `(input_ids, doc_ids)` batches."""
    if not batches:
        raise ValueError("batches sequence cannot be empty")
    n = len(batches)
    rng = random.Random(int(seed))
    order = list(range(n))
    while True:
        if shuffle:
            rng.shuffle(order)
        for idx in order:
            yield batches[idx]


# ============================================================================
# SECTION 6: Streamed Evaluation, Pre-Step VRAM Guard, & Main Healing Engine
# ============================================================================


def _validate_batch_pair(batch: Any, label: str) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(batch, (tuple, list)) or len(batch) != 2:
        raise ValueError(f"{label} must be a 2-tuple (input_ids, doc_ids), got {type(batch).__name__}")
    inp, doc = batch
    if (not isinstance(inp, torch.Tensor)) or (not isinstance(doc, torch.Tensor)):
        raise ValueError(f"{label} elements must be torch.Tensor, got ({type(inp).__name__}, {type(doc).__name__})")
    if inp.ndim != 2 or doc.ndim != 2 or tuple(inp.shape) != tuple(doc.shape):
        raise ValueError(f"{label} must have matching 2D shapes, got {tuple(inp.shape)} vs {tuple(doc.shape)}")
    if inp.numel() == 0:
        raise ValueError(f"{label} cannot be empty")
    return inp, doc


@torch.no_grad()
def evaluate_student_vs_teacher_with_ngram(
    teacher: mb70.QwenHybridTeacher,
    student: mb70.ChordV70Model,
    val_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    uq: torch.Tensor | None = None,
    lam_width: float | None = None,
    ngram_residual: LowRankHashedNGramResidual | None = None,
    attn_mode: str | None = None,
    kl_chunk_tokens: int = 64,
    val_scored_utf8_bytes: int | None = None,
) -> dict[str, Any]:
    """Zero-`S_states`, zero-`[B, T, V]` streamed evaluation of `student` (+ optional deployed
    `ngram_residual` and native FP16 vocab weights) against live `teacher` with exact same-doc
    CE, forward KL, Top-1 agreement, and per-macro-block relative hidden error."""
    if not val_batches:
        raise ValueError("val_batches cannot be empty")
    t_device = next(teacher.parameters()).device
    s_device = next(student.parameters()).device
    was_student_training = bool(student.training)
    teacher.eval()
    student.eval()

    uq_dev = uq.to(device=s_device, dtype=torch.float32) if (uq is not None and lam_width is not None) else None
    n_macros = int(teacher.cfg.n_macro_blocks)
    need_macros = uq_dev is not None

    n_ce_tok = 0
    n_all_tok = 0
    ce_sum = 0.0
    kl_sum = 0.0
    sq_logit_err_sum = 0.0
    n_logit_elems = 0
    top1_hits = 0
    macro_mse_num = [0.0 for _ in range(n_macros)]
    macro_mse_den = [0.0 for _ in range(n_macros)]
    chunk_sz = max(1, int(kl_chunk_tokens))

    try:
        with _no_autocast_ctx():
            with (
                _MacroBlockCaptureContext(teacher, detach=True) as t_cap,
                _MacroBlockCaptureContext(student, detach=True) as s_cap,
            ):
                t_lm_dt = teacher.lm_head.weight.dtype
                s_lm_dt = student.lm_head.weight.dtype
                for b_idx, batch in enumerate(val_batches):
                    full_in, full_doc = _validate_batch_pair(batch, f"val_batches[{b_idx}]")
                    full_bsz, full_seq = int(full_in.size(0)), int(full_in.size(1))
                    row_step = max(1, chunk_sz // max(1, full_seq)) if (full_bsz > 1 and full_bsz * full_seq > max(chunk_sz, full_seq)) else full_bsz
                    for r0 in range(0, full_bsz, row_step):
                        input_ids = full_in[r0 : r0 + row_step]
                        doc_ids = full_doc[r0 : r0 + row_step]
                        t_cap.clear()
                        s_cap.clear()
                        t_in = input_ids.to(device=t_device)
                        t_doc = doc_ids.to(device=t_device)
                        t_h_post = _forward_pre_lm_head(teacher, t_in, doc_ids=t_doc)
                        t_macros = t_cap.get_outputs() if need_macros else []

                        s_in = input_ids.to(device=s_device)
                        s_doc = doc_ids.to(device=s_device)
                        s_h_post = _forward_pre_lm_head(student, s_in, doc_ids=s_doc, attn_mode=attn_mode)
                        s_macros = s_cap.get_outputs() if need_macros else []

                        if ngram_residual is not None:
                            delta_h, _bkt, _act = ngram_residual.compute_residual(
                                s_in,
                                s_doc,
                                training=False,
                                dtype=s_h_post.dtype,
                            )
                            s_h_eff = s_h_post + delta_h
                        else:
                            s_h_eff = s_h_post

                        bsz, seq_len = int(s_in.size(0)), int(s_in.size(1))
                        n_tok_batch = bsz * seq_len
                        n_all_tok += n_tok_batch
                        t_h_flat = t_h_post.reshape(-1, t_h_post.size(-1))
                        s_h_flat = s_h_eff.reshape(-1, s_h_eff.size(-1))

                        targets_full = torch.full((bsz, seq_len), -100, dtype=torch.long, device=s_device)
                        if seq_len > 1:
                            same_doc = s_doc[:, 1:].eq(s_doc[:, :-1])
                            n_ce_tok += int(same_doc.sum().item())
                            targets_full[:, :-1] = s_in[:, 1:].masked_fill(~same_doc, -100)
                        targets_flat = targets_full.reshape(-1)

                        for st_i in range(0, n_tok_batch, chunk_sz):
                            en_i = min(n_tok_batch, st_i + chunk_sz)
                            t_in_c = t_h_flat[st_i:en_i]
                            if t_in_c.dtype != t_lm_dt:
                                t_in_c = t_in_c.to(dtype=t_lm_dt)
                            zt_c = teacher.lm_head(t_in_c).to(device=s_device)
                            if not bool(torch.isfinite(zt_c).all().item()):
                                raise RuntimeError("Teacher produced non-finite logits during evaluation")

                            s_in_c = s_h_flat[st_i:en_i]
                            if s_in_c.dtype != s_lm_dt:
                                s_in_c = s_in_c.to(dtype=s_lm_dt)
                            zs_c = student.lm_head(s_in_c)
                            if not bool(torch.isfinite(zs_c).all().item()):
                                raise RuntimeError("Student produced non-finite logits during evaluation")

                            zt_f = zt_c.to(dtype=torch.float32)
                            zs_f = zs_c.to(dtype=torch.float32)

                            log_pt = F.log_softmax(zt_f, dim=-1)
                            log_ps = F.log_softmax(zs_f, dim=-1)
                            pt = log_pt.exp()
                            kl_sum += float((pt * (log_pt - log_ps)).sum(dim=-1).clamp_min(0.0).sum().item())

                            tgt_c = targets_flat[st_i:en_i]
                            if bool((tgt_c != -100).any().item()):
                                ce_sum += float(F.cross_entropy(zs_f, tgt_c, ignore_index=-100, reduction="sum").item())

                            top1_hits += int((zt_f.argmax(dim=-1) == zs_f.argmax(dim=-1)).sum().item())
                            diff = zs_f - zt_f
                            sq_logit_err_sum += float((diff * diff).sum().item())
                            n_logit_elems += int(diff.numel())
                            del zt_c, zs_c, zt_f, zs_f, log_pt, log_ps, pt, diff

                        if need_macros and uq_dev is not None and lam_width is not None:
                            for m_idx in range(n_macros):
                                ht_m = t_macros[m_idx].to(device=s_device, dtype=torch.float32)
                                hs_m = s_macros[m_idx].to(dtype=torch.float32)
                                tgt_m = float(lam_width) * (ht_m @ uq_dev)
                                diff_m = hs_m - tgt_m
                                macro_mse_num[m_idx] += float((diff_m * diff_m).sum().item())
                                macro_mse_den[m_idx] += float((tgt_m * tgt_m).sum().item())

                        t_cap.clear()
                        s_cap.clear()
                        del t_h_post, s_h_post, s_h_eff, t_h_flat, s_h_flat, targets_full, targets_flat
    finally:
        if was_student_training:
            student.train()

    if n_ce_tok == 0:
        raise RuntimeError("Validation batches yielded zero same-document CE target transitions")

    val_nll = ce_sum / float(n_ce_tok)
    val_ppl, ppl_overflow = _safe_exp_ppl(val_nll)
    out: dict[str, Any] = {
        "val_nll": float(val_nll),
        "val_ppl": val_ppl,
        "val_ppl_overflow": bool(ppl_overflow),
        "val_bits_per_token": float(val_nll / math.log(2.0)),
        "eval_ce_same_doc_targets": int(n_ce_tok),
        "eval_total_tokens": int(n_all_tok),
        "teacher_student_kl_mean": float(kl_sum / max(1, n_all_tok)),
        "top1_agreement": float(top1_hits) / max(1, n_all_tok),
        "logit_rmse": math.sqrt(sq_logit_err_sum / max(1, n_logit_elems)),
        "all_finite": True,
    }
    if val_scored_utf8_bytes is not None and val_scored_utf8_bytes > 0:
        out["val_bpb"] = float((ce_sum / math.log(2.0)) / float(val_scored_utf8_bytes))
        out["val_scored_utf8_bytes"] = int(val_scored_utf8_bytes)
    if need_macros:
        per_macro_rel = [
            math.sqrt(macro_mse_num[m] / max(macro_mse_den[m], 1.0e-12))
            for m in range(n_macros)
        ]
        out["macro_hidden_rel_err"] = per_macro_rel
        out["macro_hidden_rel_err_mean"] = float(sum(per_macro_rel) / max(1, len(per_macro_rel)))
    return out


def check_healing_engine_cuda_vram_budget(
    teacher: mb70.QwenHybridTeacher,
    student: mb70.ChordV70Model,
    *,
    max_microbatch_tokens: int,
    cfg: HealingEngineConfig,
    device: torch.device,
    megakernel_active_runtime: bool,
    amp_dtype: torch.dtype | None = None,
    ngram_residual: LowRankHashedNGramResidual | None = None,
    _total_vram_override: int | None = None,
) -> dict[str, Any]:
    """Pre-step fail-closed CUDA VRAM budget guard covering BOTH Phase-A (accelerated or eager
    fallback forward/backward activations + streamed LM-head) AND Phase-B (cumulative staged
    core proposals + guarded-direction / FP64 Newton-Schulz bucket intermediates + vocab step)
    on T4 `14.56 GiB` even at `d = 768` / `896` (closes B2, `#544`, `#548` B1/B2!)."""
    total_vram = _total_vram_override if _total_vram_override is not None else _cuda_total_vram_bytes(device)
    if total_vram is None:
        return {"vram_checked": False, "device_type": device.type}

    t_vocab_ids = {id(teacher.embed_tokens.weight), id(teacher.lm_head.weight)}
    seen_t: set[int] = set()
    t_param_bytes = 0
    t_core_elems = 0
    for p in teacher.parameters():
        pid = id(p)
        if pid in seen_t:
            continue
        seen_t.add(pid)
        t_param_bytes += int(p.numel()) * int(p.element_size())
        if pid not in t_vocab_ids:
            t_core_elems += int(p.numel())

    vocab_param_ids = {id(student.embed_tokens.weight), id(student.lm_head.weight)}
    seen_s: set[int] = set()
    s_param_bytes = 0
    s_o6_state_bytes = 0
    core_trainable_elems = 0
    vocab_trainable_elems = 0
    core_shape_counts: dict[tuple[int, ...], int] = {}
    for p in student.parameters():
        pid = id(p)
        if pid in seen_s:
            continue
        seen_s.add(pid)
        nb = int(p.numel()) * int(p.element_size())
        s_param_bytes += nb
        if p.requires_grad:
            # Grad (same dtype as param: 2 B for FP16 vocab, 4 B for FP32 core) + exact 4.0 B/param FP32 O6 momentum
            s_o6_state_bytes += nb + int(p.numel()) * 4
            if pid in vocab_param_ids:
                vocab_trainable_elems += int(p.numel())
            else:
                core_trainable_elems += int(p.numel())
                if p.ndim >= 2:
                    shp = tuple(int(x) for x in p.shape)
                    core_shape_counts[shp] = core_shape_counts.get(shp, 0) + 1

    ngram_bytes = int(ngram_residual.memory_bytes()) if ngram_residual is not None else 0
    bf16_lm_head_cache_bytes = 0
    if bool(cfg.bf16_lm_head_kl):
        bf16_lm_head_cache_bytes = (
            int(teacher.lm_head.weight.numel()) + int(student.lm_head.weight.numel())
        ) * 2
        if getattr(teacher.lm_head, "bias", None) is not None:
            bf16_lm_head_cache_bytes += int(teacher.lm_head.bias.numel()) * 2
        if getattr(student.lm_head, "bias", None) is not None:
            bf16_lm_head_cache_bytes += int(student.lm_head.bias.numel()) * 2
    persistent_bytes = t_param_bytes + s_param_bytes + s_o6_state_bytes + ngram_bytes + bf16_lm_head_cache_bytes

    s_cfg = student.cfg
    t_cfg = teacher.cfg
    d_s = int(s_cfg.hidden_size)
    ffn_s = int(s_cfg.ffn_size)
    n_macros = int(s_cfg.n_macro_blocks)
    d_per_m = int(s_cfg.delta_per_macro)
    n_layers = n_macros * (d_per_m + 1)
    hk = int(s_cfg.delta_num_k_heads)
    hv = int(s_cfg.delta_num_v_heads)
    hq = int(s_cfg.attn_num_q_heads)
    hkv = int(s_cfg.attn_num_kv_heads)
    ahd = int(s_cfg.attn_head_dim)

    state_elems_per_tok = 0
    for m_i in range(n_macros):
        rk_m, rv_m = s_cfg.macro_delta_dims(m_i)
        state_elems_per_tok += d_per_m * hv * int(rk_m) * int(rv_m)

    # Phase A: Forward + streamed backward transient (both megakernel-active and fallback!)
    teacher_autocast_cache_bytes = (
        t_core_elems * 2 if (bool(cfg.bf16_teacher_train) and amp_dtype == torch.bfloat16) else 0
    )
    if not megakernel_active_runtime:
        # Measured eager Python Delta autograd saves ~19.83 MiB/tok on 1.77M state elems -> conservative 12.5 B/elem
        act_bytes = int(math.ceil(float(max_microbatch_tokens) * float(state_elems_per_tok) * 12.5))
        autocast_cache_bytes = teacher_autocast_cache_bytes
    else:
        # Realistic mixed FP16+FP32 saved activation footprint (`3 B/elem` under FP16/BF16 amp, `4 B/elem` under FP32)
        act_b = 3 if (amp_dtype in (torch.float16, torch.bfloat16)) else 4
        ffn_act_per_tok = n_layers * (d_s + 3 * ffn_s) * act_b
        delta_act_per_tok = 0
        for m_i in range(n_macros):
            rk_m, rv_m = s_cfg.macro_delta_dims(m_i)
            qkv_dim = 2 * hk * int(rk_m) + hv * int(rv_m)
            v_dim = hv * int(rv_m)
            delta_act_per_tok += d_per_m * (
                (2 * d_s + 5 * qkv_dim + 4 * v_dim) * act_b + ((hv * int(rk_m) * int(rv_m)) // 16) * 4
            )
        attn_act_per_tok = n_macros * (3 * hq * ahd + 2 * hkv * ahd) * act_b
        act_bytes = int(max_microbatch_tokens) * (ffn_act_per_tok + delta_act_per_tok + attn_act_per_tok)
        autocast_cache_bytes = (
            ((core_trainable_elems * 2) if (amp_dtype in (torch.float16, torch.bfloat16)) else 0)
            + teacher_autocast_cache_bytes
        )

    macro_hook_bytes = (
        int(max_microbatch_tokens) * n_macros * (int(t_cfg.hidden_size) + d_s) * 4 * 2
        if float(cfg.hidden_distill_weight) > 0.0
        else 0
    )
    # Streamed KL logit tiles (15.0 tile equivalents for trainable LM-head backward -> ~455 MiB at 32x248320,
    # 7.5 tile equivalents when LM head is frozen; under `bf16_lm_head_kl=True`, fused CUDA uses 1.5 FP32-equiv
    # tiles while the PyTorch analytic fallback auto-subchunks at `max(1, kc // 4)` so peak stays <=
    # `max(4.0 * kc, 13.0 * max(1, kc // 4))` FP32 tiles across ALL `kc >= 1` (`#641` B2)!)
    eff_kl_chunk = min(max_microbatch_tokens, max(1, int(cfg.kl_chunk_tokens)))
    if bool(cfg.bf16_lm_head_kl):
        eff_logit_tile_rows = max(4.0 * float(eff_kl_chunk), 13.0 * float(max(1, eff_kl_chunk // 4)))
        logit_chunk_bytes = int(math.ceil(eff_logit_tile_rows * float(s_cfg.vocab_size) * 4.0))
    else:
        logit_tile_mult = 15.0 if vocab_trainable_elems > 0 else 7.5
        logit_chunk_bytes = int(math.ceil(logit_tile_mult * float(eff_kl_chunk) * float(s_cfg.vocab_size) * 4.0))
    fwd_bwd_transient = act_bytes + autocast_cache_bytes + macro_hook_bytes + logit_chunk_bytes
    phase_a_peak = persistent_bytes + fwd_bwd_transient

    # Phase B: Cumulative staged core proposals (`8 B/elem`: FP32 `p_prop` + FP32 `mom_new`) +
    # simultaneous guarded-direction / Newton-Schulz bucket intermediates (`136 B/elem` on largest
    # `max_rect_group_params`-bounded same-shape bucket, plus dual-probe Cholesky square-Gram peak
    # `80 * elems + 192 * k * min(m, n)^2` when `o6_no_host_sync`, `o6_fp32_ns`, or `o6_bf16_ns` is enabled;
    # `#553`/`#587`/`#619`/`#634`) + vocab step + 256 MiB.
    eff_max_rect = max(1, int(cfg.max_rect_group_params))
    guarded_dir_transient_bytes = 0
    for shp, cnt in core_shape_counts.items():
        k_b = min(cnt, eff_max_rect)
        m_dim = int(shp[0])
        n_dim = int(math.prod(shp[1:]))
        elems_b = k_b * m_dim * n_dim
        bucket_peak_b = elems_b * 136
        if bool(cfg.o6_no_host_sync) or bool(cfg.o6_fp32_ns) or bool(cfg.o6_bf16_ns):
            s_min = min(m_dim, n_dim)
            chol_peak_b = elems_b * 80 + k_b * (s_min * s_min) * 192
            if chol_peak_b > bucket_peak_b:
                bucket_peak_b = chol_peak_b
        if bucket_peak_b > guarded_dir_transient_bytes:
            guarded_dir_transient_bytes = bucket_peak_b
    core_stage_bytes = core_trainable_elems * 8
    vocab_step_bytes = (
        int(cfg.vocab_chunk_size) * d_s * 16
        if vocab_trainable_elems > 0
        else 0
    )
    allocator_cushion_bytes = 256 * 1024 * 1024 if total_vram >= 2 * (1024**3) else 0
    phase_b_transient = core_stage_bytes + guarded_dir_transient_bytes + vocab_step_bytes + allocator_cushion_bytes
    phase_b_peak = persistent_bytes + phase_b_transient

    # Enforce BOTH Phase A and Phase B on BOTH accelerated and fallback paths (`#548` B2!)
    est_total_bytes = max(phase_a_peak, phase_b_peak)
    limit_bytes = int(0.94 * float(total_vram))
    report = {
        "vram_checked": True,
        "device_type": "cuda",
        "megakernel_active_runtime": bool(megakernel_active_runtime),
        "amp_dtype": "none" if amp_dtype is None else str(amp_dtype),
        "freeze_vocab_in_healing": bool(cfg.freeze_vocab_in_healing),
        "o6_no_host_sync": bool(cfg.o6_no_host_sync),
        "o6_ns_cadence": int(cfg.o6_ns_cadence),
        "o6_fp32_ns": bool(cfg.o6_fp32_ns),
        "o6_bf16_ns": bool(cfg.o6_bf16_ns),
        "o6_ns_iters": int(cfg.o6_ns_iters),
        "bf16_lm_head_kl": bool(cfg.bf16_lm_head_kl),
        "bf16_lm_head_cache_mb": float(bf16_lm_head_cache_bytes) / (1024.0 * 1024.0),
        "bf16_teacher_train": bool(cfg.bf16_teacher_train),
        "teacher_bf16_autocast_cache_mb": float(teacher_autocast_cache_bytes) / (1024.0 * 1024.0),
        "max_microbatch_tokens": int(max_microbatch_tokens),
        "gpu_total_vram_mb": float(total_vram) / (1024.0 * 1024.0),
        "est_peak_vram_mb": float(est_total_bytes) / (1024.0 * 1024.0),
        "est_phase_a_peak_mb": float(phase_a_peak) / (1024.0 * 1024.0),
        "est_phase_b_peak_mb": float(phase_b_peak) / (1024.0 * 1024.0),
        "budget_limit_mb": float(limit_bytes) / (1024.0 * 1024.0),
        "persistent_mb": float(persistent_bytes) / (1024.0 * 1024.0),
        "teacher_weights_mb": float(t_param_bytes) / (1024.0 * 1024.0),
        "student_weights_mb": float(s_param_bytes) / (1024.0 * 1024.0),
        "student_grads_and_o6_mb": float(s_o6_state_bytes) / (1024.0 * 1024.0),
        "core_stage_proposals_mb": float(core_stage_bytes) / (1024.0 * 1024.0),
        "guarded_dir_transient_mb": float(guarded_dir_transient_bytes) / (1024.0 * 1024.0),
        "ngram_buffers_mb": float(ngram_bytes) / (1024.0 * 1024.0),
        "fwd_bwd_transient_mb": float(fwd_bwd_transient) / (1024.0 * 1024.0),
        "step_transient_mb": float(max(fwd_bwd_transient, phase_b_transient)) / (1024.0 * 1024.0),
        "fits_budget": bool(est_total_bytes <= limit_bytes),
    }
    if est_total_bytes > limit_bytes:
        bottleneck = "Phase-A fwd/bwd activations" if phase_a_peak >= phase_b_peak else "Phase-B O6 core staging"
        raise ValueError(
            f"KL<=0.05 healing engine estimated peak VRAM ({est_total_bytes / (1024.0 ** 3):.2f} GiB via {bottleneck}; "
            f"persistent={persistent_bytes / (1024.0 ** 3):.2f} GiB, phaseA={phase_a_peak / (1024.0 ** 3):.2f} GiB, "
            f"phaseB={phase_b_peak / (1024.0 ** 3):.2f} GiB, megakernel_active={megakernel_active_runtime}, "
            f"amp_dtype={amp_dtype}, freeze_vocab={cfg.freeze_vocab_in_healing}, max_microbatch_tokens={max_microbatch_tokens}, "
            f"d_S={d_s}, max_rect_group_params={eff_max_rect}) exceeds 94% of "
            f"{total_vram / (1024.0 ** 3):.2f} GiB GPU VRAM ({limit_bytes / (1024.0 ** 3):.2f} GiB limit); "
            f"enable fp16_vocab_weights/amp_dtype='fp16', set freeze_vocab_in_healing=True, "
            f"reduce max_rect_group_params/vocab_chunk_size/microbatch_tokens, or enable SM 7.5 megakernel"
        )
    return report


def _install_core_o6_no_host_sync_wrapper(core_opt: Any) -> bool:
    """Route `ChordATGOptim.step()` legacy matrix direction calls through `no_host_sync=True`
    (zero-sync FP32 dual-probe Cholesky + FP64 Weyl residual certificate) with ZERO edits to
    frozen `optim_chord_v67.py` and ZERO reference cycles (`#587`)."""
    if core_opt is None:
        return False
    cur_fn = getattr(core_opt, "_guarded_matrix_direction", None)
    if cur_fn is None:
        return False
    if (
        getattr(core_opt, "_v70_no_host_sync_wrapped", False)
        or getattr(core_opt, "_v70_fp32_ns", False)
        or getattr(core_opt, "_v70_bf16_ns", False)
        or getattr(cur_fn, "_v70_no_host_sync_wrapped", False)
    ):
        return True
    core_ref = weakref.ref(core_opt)
    unbound_gmd = type(core_opt)._guarded_matrix_direction

    def _gmd_no_host_sync(*args: Any, **kwargs: Any) -> Any:
        owner = core_ref()
        if owner is None:
            raise RuntimeError("ChordATGOptim owner has already been garbage-collected")
        if len(args) < 13 and "no_host_sync" not in kwargs:
            kwargs["no_host_sync"] = True
        return unbound_gmd(owner, *args, **kwargs)

    setattr(_gmd_no_host_sync, "_v70_no_host_sync_wrapped", True)
    core_opt._guarded_matrix_direction = _gmd_no_host_sync
    core_opt._v70_no_host_sync_wrapped = True
    return True


def _save_engine_checkpoint_atomic(
    ckpt_path: Path,
    meta_path: Path,
    *,
    student: mb70.ChordV70Model,
    ngram_residual: LowRankHashedNGramResidual | None,
    meta: dict[str, Any],
) -> None:
    payload: dict[str, Any] = {
        "student_params": _snapshot_unique_params_cpu(student),
        "meta": _to_jsonable(meta),
    }
    if ngram_residual is not None:
        payload["ngram_buffers"] = ngram_residual.snapshot_cpu()
    _save_torch_atomic(ckpt_path, payload)
    _save_json_atomic(meta_path, meta)


@torch.no_grad()
def _commit_staged_restore_atomic(
    staged_params: Sequence[tuple[nn.Parameter, torch.Tensor]],
    *,
    ngram_residual: LowRankHashedNGramResidual | None = None,
    staged_ngram: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
    _on_copy_hook: Callable[[int], None] | None = None,
) -> None:
    """Install prevalidated `(param, tensor)` and `(ngram_buf, tensor)` restores with full
    `BaseException`-safe rollback of every already-overwritten entry if interrupted mid-copy (F3!)."""
    written_params: list[tuple[nn.Parameter, torch.Tensor]] = []
    written_ngram: list[tuple[torch.Tensor, torch.Tensor]] = []
    copy_idx = 0
    try:
        for p, cast in staged_params:
            prev_cpu = p.detach().to(device="cpu", copy=True)
            if _on_copy_hook is not None:
                _on_copy_hook(copy_idx)
            copy_idx += 1
            p.detach().copy_(cast)
            written_params.append((p, prev_cpu))
        if ngram_residual is not None and staged_ngram is not None:
            for dst, cast in staged_ngram:
                prev_cpu = dst.detach().to(device="cpu", copy=True)
                if _on_copy_hook is not None:
                    _on_copy_hook(copy_idx)
                copy_idx += 1
                dst.detach().copy_(cast)
                written_ngram.append((dst, prev_cpu))
            ngram_residual.accum_grad.zero_()
            ngram_residual.accum_counts.zero_()
            ngram_residual._step_staged.clear()
    except BaseException:
        # Roll back every previously overwritten live buffer/parameter in reverse order!
        for dst, prev_cpu in reversed(written_ngram):
            try:
                dst.detach().copy_(prev_cpu.to(device=dst.device, dtype=dst.dtype))
            except Exception:
                pass
        for p, prev_cpu in reversed(written_params):
            try:
                p.detach().copy_(prev_cpu.to(device=p.device, dtype=p.dtype))
            except Exception:
                pass
        raise
    finally:
        written_params.clear()
        written_ngram.clear()


@torch.no_grad()
def _restore_engine_checkpoint(
    ckpt_path: Path,
    *,
    student: mb70.ChordV70Model,
    ngram_residual: LowRankHashedNGramResidual | None,
    _on_copy_hook: Callable[[int], None] | None = None,
) -> None:
    """Atomically prevalidate ALL student params AND required `ngram_buffers` BEFORE mutating
    EITHER live `student` OR live `ngram_residual`, with `BaseException` mid-copy rollback (B7, F3!)."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Expected checkpoint missing at {ckpt_path}")
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(payload, Mapping) or "student_params" not in payload:
        raise RuntimeError(f"Malformed checkpoint at {ckpt_path}")

    # Phase 1: Complete prevalidation BEFORE any live mutation!
    staged_params = _prepare_unique_params_restore(student, payload["student_params"])
    staged_ngram: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    if ngram_residual is not None:
        if "ngram_buffers" not in payload:
            raise RuntimeError(f"Checkpoint at {ckpt_path} missing required 'ngram_buffers'")
        staged_ngram = ngram_residual.prepare_restore_from_cpu(payload["ngram_buffers"])

    # Phase 2: Atomic rollback-protected installation after ALL checks passed!
    _commit_staged_restore_atomic(
        staged_params,
        ngram_residual=ngram_residual,
        staged_ngram=staged_ngram,
        _on_copy_hook=_on_copy_hook,
    )


def run_kl005_healing_engine(
    teacher: mb70.QwenHybridTeacher,
    student: mb70.ChordV70Model,
    uq: torch.Tensor | None,
    lam_width: float | None,
    train_batch_iter: Iterable[tuple[torch.Tensor, torch.Tensor]],
    val_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    cfg: HealingEngineConfig = HealingEngineConfig(),
    use_megakernel: bool = True,
    use_megakernel_explicit: bool = False,
    device: torch.device | str | None = None,
    val_scored_utf8_bytes: int | None = None,
    attn_mode: str | None = None,
    _step_grad_hook: Callable[[int, Any], None] | None = None,
) -> HealingEngineResult:
    """Run the Chord v7.0 / v7.2 `KL <= 0.05` Healing Engine on `student` against live `teacher`.

    Guarantees:
      - CUDA default FP16 mixed precision (`amp_dtype="fp16"`, FP32 master core weights, strictly
        FP32 `L_hid` MSE + streamed log-softmax/KL/CE, native FP16 `embed_tokens`/`lm_head`, and
        bounded `DynamicFP16LossScaler(init_scale=512.0, growth_interval=200, min_scale=1.0)`).
      - Streamed chunked LM-head KL + same-doc CE backward (`0` `[B, T, V]` alloc on `V = 248,320`).
      - Exact global-denominator gradient accumulation across `cfg.grad_accum_steps` microbatches
        before ONE Guarded `ChunkedVocabO6Optimizer.step()` (`accum=K, bs=1` == `accum=1, bs=K`).
      - Lightweight macro-block forward hooks for `L_hid` (`0` `S_states` retention, guaranteed removal).
      - Exact `4.0 B/param` persistent O6 state, `0` AdamW groups, `0` teacher gradients, weakref GC-clean.
      - Optional zero-optimizer-state `LowRankHashedNGramResidual` (`Chord.V72`).
      - Clean `target_val_kl` early stopping + atomic best-val-KL checkpointing & restoration.
    """
    cfg.validate()
    if not val_batches:
        raise ValueError("val_batches cannot be empty")
    if int(teacher.cfg.vocab_size) != int(student.cfg.vocab_size):
        raise ValueError(
            f"Vocab size mismatch: teacher={teacher.cfg.vocab_size} != student={student.cfg.vocab_size}"
        )
    if int(teacher.cfg.n_macro_blocks) != int(student.cfg.n_macro_blocks):
        raise ValueError(
            f"Macro-block count mismatch: teacher={teacher.cfg.n_macro_blocks} != student={student.cfg.n_macro_blocks}"
        )
    if any(p.grad is not None for p in teacher.parameters()):
        raise ValueError("Teacher has pre-existing non-None .grad tensors; refusing dirty teacher state")
    if not _all_params_finite(teacher):
        raise ValueError("Teacher contains non-finite parameters at entry")
    if not _all_params_finite(student):
        raise ValueError("Student contains non-finite parameters at entry")

    need_hid_distill = float(cfg.hidden_distill_weight) > 0.0
    if need_hid_distill and (uq is None or lam_width is None):
        raise ValueError("uq and lam_width are required when hidden_distill_weight > 0")
    if uq is not None:
        exp_uq_shape = (int(teacher.cfg.hidden_size), int(student.cfg.hidden_size))
        if uq.ndim != 2 or tuple(uq.shape) != exp_uq_shape:
            raise ValueError(f"uq must have shape {exp_uq_shape}, got {tuple(uq.shape)}")
        if not bool(torch.isfinite(uq).all().item()):
            raise ValueError("uq contains non-finite values")
    if lam_width is not None:
        if not _is_real_number(lam_width) or (not math.isfinite(float(lam_width))) or float(lam_width) <= 0.0:
            raise ValueError(f"lam_width must be finite > 0, got {lam_width!r}")

    t_device = next(teacher.parameters()).device
    s_device = torch.device(device) if device is not None else next(student.parameters()).device
    if next(student.parameters()).device != s_device:
        student.to(s_device)
    teacher.eval()

    eff_amp_dtype, eff_fp16_vocab = resolve_amp_and_vocab_precision(
        cfg.amp_dtype,
        cfg.fp16_vocab_weights,
        s_device,
    )
    use_amp = (eff_amp_dtype is not None) and (s_device.type == "cuda")
    # Activate bounded FP16 loss scaler whenever CUDA FP16 autocast OR native FP16 vocab weights are enabled!
    use_scaler = (use_amp and (eff_amp_dtype == torch.float16)) or bool(eff_fp16_vocab)
    use_bf16_lm_head_kl = bool(cfg.bf16_lm_head_kl)
    if use_bf16_lm_head_kl:
        if eff_amp_dtype != torch.bfloat16:
            raise ValueError(
                f"bf16_lm_head_kl=True requires amp_dtype='bf16', got resolved amp_dtype={eff_amp_dtype!r}"
            )
        if s_device.type == "cuda" and (not _cuda_device_supports_native_bf16(s_device)):
            raise ValueError(
                f"bf16_lm_head_kl=True requires native hardware BF16 (SM >= 8.0) on student device {s_device}"
            )
        if t_device.type == "cuda" and (not _cuda_device_supports_native_bf16(t_device)):
            raise ValueError(
                f"bf16_lm_head_kl=True requires native hardware BF16 (SM >= 8.0) on teacher device {t_device}"
            )
        if use_scaler:
            raise ValueError("bf16_lm_head_kl=True cannot be combined with FP16 dynamic loss scaling")

    use_bf16_teacher_train = bool(cfg.bf16_teacher_train)
    if use_bf16_teacher_train:
        if eff_amp_dtype != torch.bfloat16:
            raise ValueError(
                f"bf16_teacher_train=True requires amp_dtype='bf16', got resolved amp_dtype={eff_amp_dtype!r}"
            )
        if t_device.type == "cuda" and (not _cuda_device_supports_native_bf16(t_device)):
            raise ValueError(
                f"bf16_teacher_train=True requires native hardware BF16 (SM >= 8.0) on teacher device {t_device}"
            )
        if s_device.type == "cuda" and (not _cuda_device_supports_native_bf16(s_device)):
            raise ValueError(
                f"bf16_teacher_train=True requires native hardware BF16 (SM >= 8.0) on student device {s_device}"
            )

    def _make_fwd_ctx() -> contextlib.AbstractContextManager[Any]:
        if use_amp:
            return torch.amp.autocast(device_type=s_device.type, dtype=eff_amp_dtype, enabled=True)
        return _no_autocast_ctx()

    def _make_teacher_train_ctx() -> contextlib.AbstractContextManager[Any]:
        if use_bf16_teacher_train:
            return torch.amp.autocast(device_type=t_device.type, dtype=torch.bfloat16, enabled=True)
        return _no_autocast_ctx()

    orig_emb_dt = student.embed_tokens.weight.dtype
    orig_head_dt = student.lm_head.weight.dtype
    orig_emb_req = bool(student.embed_tokens.weight.requires_grad)
    orig_head_req = bool(student.lm_head.weight.requires_grad)
    orig_head_bias_req = (
        bool(student.lm_head.bias.requires_grad) if getattr(student.lm_head, "bias", None) is not None else False
    )
    vocab_cast_applied = False
    vocab_frozen_applied = False
    pre_step1_vocab_orig_cpu: dict[str, torch.Tensor] | None = None
    committed_updates = 0
    t_lm_w_bf16: torch.Tensor | None = None
    t_lm_b_bf16: torch.Tensor | None = None
    s_lm_w_bf16: torch.Tensor | None = None
    s_lm_b_bf16: torch.Tensor | None = None
    fused_kl_cuda_active = False

    def _clear_all_student_grads() -> None:
        for p in student.parameters():
            if p.grad is not None:
                p.grad = None

    def _restore_vocab_state_on_exit() -> None:
        nonlocal vocab_cast_applied, vocab_frozen_applied, pre_step1_vocab_orig_cpu
        # Always clear residual grads BEFORE dtype promotion so FP32 params can never hold FP16 grads (B3!)
        _clear_all_student_grads()
        if vocab_cast_applied:
            # Restore exact bit-identical original FP32 vocab weights whenever:
            #  (a) Step 1 never committed (pre-Step-1 abort or zero-step run, B3!), OR
            #  (b) vocab was frozen throughout healing (`freeze_vocab_in_healing=True`, F1!) and not kept in FP16!
            restore_exact_backup = (
                pre_step1_vocab_orig_cpu is not None
                and (
                    committed_updates == 0
                    or (cfg.freeze_vocab_in_healing and (not cfg.keep_fp16_vocab_on_exit))
                )
            )
            if restore_exact_backup:
                assert pre_step1_vocab_orig_cpu is not None
                was_tied = student.lm_head.weight is student.embed_tokens.weight
                student.embed_tokens.weight.data = pre_step1_vocab_orig_cpu["embed_tokens"].to(
                    device=student.embed_tokens.weight.device,
                    dtype=orig_emb_dt,
                    copy=True,
                )
                if not was_tied:
                    student.lm_head.weight.data = pre_step1_vocab_orig_cpu["lm_head"].to(
                        device=student.lm_head.weight.device,
                        dtype=orig_head_dt,
                        copy=True,
                    )
                vocab_cast_applied = False
            elif not cfg.keep_fp16_vocab_on_exit:
                # Lossless promotion of trained FP16 weights back to original entry dtype after optimizer/grads freed
                if student.lm_head.weight is student.embed_tokens.weight:
                    _cast_student_vocab_weights_inplace(student, orig_emb_dt)
                else:
                    if student.embed_tokens.weight.dtype != orig_emb_dt:
                        student.embed_tokens.weight.data = student.embed_tokens.weight.detach().to(
                            dtype=orig_emb_dt, copy=True
                        )
                    if student.lm_head.weight.dtype != orig_head_dt:
                        student.lm_head.weight.data = student.lm_head.weight.detach().to(
                            dtype=orig_head_dt, copy=True
                        )
                vocab_cast_applied = False
        pre_step1_vocab_orig_cpu = None
        if vocab_frozen_applied:
            student.embed_tokens.weight.requires_grad_(orig_emb_req)
            if student.lm_head.weight is not student.embed_tokens.weight:
                student.lm_head.weight.requires_grad_(orig_head_req)
            if getattr(student.lm_head, "bias", None) is not None:
                student.lm_head.bias.requires_grad_(orig_head_bias_req)
            vocab_frozen_applied = False

    opt: Any | None = None
    groups: list[dict[str, Any]] | None = None
    best_state_cpu: dict[str, torch.Tensor] | None = None
    best_ngram_cpu: dict[str, torch.Tensor] | None = None

    try:
        # Optionally freeze vocab (`#549`: saves ~2.6 GiB on Point B T4!) inside `try/finally`
        if cfg.freeze_vocab_in_healing:
            student.embed_tokens.weight.requires_grad_(False)
            student.embed_tokens.weight.grad = None
            if student.lm_head.weight is not student.embed_tokens.weight:
                student.lm_head.weight.requires_grad_(False)
                student.lm_head.weight.grad = None
            if getattr(student.lm_head, "bias", None) is not None:
                student.lm_head.bias.requires_grad_(False)
                student.lm_head.bias.grad = None
            vocab_frozen_applied = True

        # Atomically cast vocab weights inside `try/finally`, keeping exact FP32 backup until Step 1 commits (B3!)
        if eff_fp16_vocab:
            pre_step1_vocab_orig_cpu = {
                "embed_tokens": student.embed_tokens.weight.detach().to(device="cpu", copy=True),
            }
            if student.lm_head.weight is not student.embed_tokens.weight:
                pre_step1_vocab_orig_cpu["lm_head"] = student.lm_head.weight.detach().to(device="cpu", copy=True)
            orig_emb_dt, orig_head_dt = _cast_student_vocab_weights_inplace(student, torch.float16)
            vocab_cast_applied = True

        pilot70 = _import_pilot_v70()
        init_norm_max = _max_abs_rmsnorm_gain(student)
        groups = pilot70.build_v70_atg_param_groups(
            student,
            base_lr=float(cfg.lr_max),
            base_wd=float(cfg.weight_decay),
            norm_box_bound=cfg.norm_box_bound,
            max_rect_group_params=int(cfg.max_rect_group_params),
        )
        o6_ns_cad = int(cfg.o6_ns_cadence)
        o6_no_sync = bool(cfg.o6_no_host_sync)
        o6_fp32_ns = bool(cfg.o6_fp32_ns)
        o6_bf16_ns = bool(cfg.o6_bf16_ns)
        o6_ns_iters = int(cfg.o6_ns_iters)
        opt_kwargs: dict[str, Any] = {
            "lr": float(cfg.lr_max),
            "weight_decay": float(cfg.weight_decay),
            "rms_floor": float(cfg.rms_floor),
            "guard_gamma": float(cfg.guard_gamma),
            "fast_mode": (s_device.type == "cuda"),
            "vocab_row_chunk": int(cfg.vocab_chunk_size),
        }
        try:
            opt_sig_params = set(inspect.signature(pilot70.ChunkedVocabO6Optimizer.__init__).parameters)
        except (TypeError, ValueError):
            opt_sig_params = set()
        if "ns_cadence" in opt_sig_params:
            opt_kwargs["ns_cadence"] = o6_ns_cad
        else:
            for g in groups:
                if g.get("kind") not in ("vocab_row", "head_row", "tied_vocab_row", "pos_row"):
                    g["ns_cadence"] = o6_ns_cad
        if "no_host_sync" in opt_sig_params:
            opt_kwargs["no_host_sync"] = o6_no_sync
        if "fp32_ns" in opt_sig_params:
            opt_kwargs["fp32_ns"] = o6_fp32_ns
        elif o6_fp32_ns:
            raise ValueError(
                "o6_fp32_ns=True requested in HealingEngineConfig, but ChunkedVocabO6Optimizer does not accept fp32_ns"
            )
        if "bf16_ns" in opt_sig_params:
            opt_kwargs["bf16_ns"] = o6_bf16_ns
        elif o6_bf16_ns:
            raise ValueError(
                "o6_bf16_ns=True requested in HealingEngineConfig, but ChunkedVocabO6Optimizer does not accept bf16_ns"
            )
        if "ns_iters" in opt_sig_params:
            opt_kwargs["ns_iters"] = o6_ns_iters
        elif "ns_steps" in opt_sig_params:
            opt_kwargs["ns_steps"] = o6_ns_iters
        else:
            for g in groups:
                if g.get("kind") not in ("vocab_row", "head_row", "tied_vocab_row", "pos_row"):
                    g["ns_steps"] = o6_ns_iters
        opt = pilot70.ChunkedVocabO6Optimizer(groups, **opt_kwargs)
        if o6_no_sync and getattr(opt, "core_opt", None) is not None:
            _install_core_o6_no_host_sync_wrapper(opt.core_opt)

        # Optional zero-optimizer-state Low-Rank Hashed N-Gram Residual Corrector (`Chord.V72`)
        ngram_residual: LowRankHashedNGramResidual | None = None
        ngram_rng: torch.Generator | None = None
        if cfg.enable_ngram_residual:
            ngram_residual = LowRankHashedNGramResidual(
                int(student.cfg.hidden_size),
                rank=int(cfg.ngram_rank),
                num_buckets=int(cfg.ngram_buckets),
                order=int(cfg.ngram_order),
                shrinkage=float(cfg.ngram_shrinkage),
                dropout=float(cfg.ngram_dropout),
                max_scale=float(cfg.ngram_max_scale),
                vocab_chunk_size=int(cfg.vocab_chunk_size),
                device=s_device,
            )
            ngram_residual.fit_basis_from_lm_head(student.lm_head.weight)
            ngram_rng = torch.Generator(device=s_device)
            ngram_rng.manual_seed(int(cfg.seed) + 7201)

        if isinstance(train_batch_iter, Sequence):
            batch_stream: Iterator[tuple[torch.Tensor, torch.Tensor]] = iter_cyclic_batches(
                train_batch_iter,
                shuffle=False,
                seed=int(cfg.seed),
            )
            first_batch_peek: tuple[torch.Tensor, torch.Tensor] | None = None
            probe_max_tok = max(
                int(_validate_batch_pair(b, f"train_batch_iter[{i}]")[0].numel())
                for i, b in enumerate(train_batch_iter)
            )
        else:
            batch_stream = iter(train_batch_iter)
            first_batch_peek = None
            if cfg.steps > 0:
                try:
                    first_batch_peek = _validate_batch_pair(next(batch_stream), "train_batch_iter[0]")
                except StopIteration as exc:
                    raise RuntimeError("train_batch_iter exhausted before Step 1") from exc
                probe_max_tok = int(first_batch_peek[0].numel())
            else:
                probe_max_tok = max(
                    int(_validate_batch_pair(b, f"val_batches[{i}]")[0].numel())
                    for i, b in enumerate(val_batches)
                )

        def _next_train_batch(step_idx: int, micro_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal first_batch_peek
            if first_batch_peek is not None:
                b = first_batch_peek
                first_batch_peek = None
                return b
            try:
                raw = next(batch_stream)
            except StopIteration as exc:
                raise RuntimeError(
                    f"train_batch_iter exhausted mid-accumulation at step={step_idx}, micro={micro_idx}"
                ) from exc
            return _validate_batch_pair(raw, f"train_batch[step={step_idx},micro={micro_idx}]")

        ckpt_dir_path = Path(cfg.checkpoint_dir) if cfg.checkpoint_dir is not None else None
        best_ckpt_path = (ckpt_dir_path / "best_val_kl.pt") if ckpt_dir_path is not None else None
        best_meta_path = (ckpt_dir_path / "best_val_kl_meta.json") if ckpt_dir_path is not None else None

        with _MegakernelScope(
            student,
            opt,
            use_megakernel=use_megakernel,
            use_megakernel_explicit=use_megakernel_explicit,
            device=s_device,
        ) as mk_scope:
            vram_budget = check_healing_engine_cuda_vram_budget(
                teacher,
                student,
                max_microbatch_tokens=probe_max_tok,
                cfg=cfg,
                device=s_device,
                megakernel_active_runtime=mk_scope.active_runtime,
                amp_dtype=eff_amp_dtype if use_amp else None,
                ngram_residual=ngram_residual,
            )

            uq_dev = uq.to(device=s_device, dtype=torch.float32) if uq is not None else None
            n_macros = int(student.cfg.n_macro_blocks)
            scaler = (
                DynamicFP16LossScaler(
                    init_scale=float(cfg.fp16_init_scale),
                    growth_interval=int(cfg.fp16_growth_interval),
                    min_scale=float(cfg.fp16_min_scale),
                    max_consecutive_skips=int(cfg.fp16_max_consecutive_skips),
                )
                if use_scaler
                else None
            )

            _reset_gpu_peak_vram(s_device)
            t_start = time.perf_counter()

            eval0 = evaluate_student_vs_teacher_with_ngram(
                teacher,
                student,
                val_batches,
                uq=uq,
                lam_width=lam_width,
                ngram_residual=ngram_residual,
                attn_mode=attn_mode,
                kl_chunk_tokens=int(cfg.kl_chunk_tokens),
                val_scored_utf8_bytes=val_scored_utf8_bytes,
            )
            best_val_kl = float(eval0["teacher_student_kl_mean"])
            best_val_kl_step = 0
            if cfg.restore_best_val_kl or ckpt_dir_path is not None:
                if best_ckpt_path is not None and best_meta_path is not None:
                    _save_engine_checkpoint_atomic(
                        best_ckpt_path,
                        best_meta_path,
                        student=student,
                        ngram_residual=ngram_residual,
                        meta={"step": 0, "tokens_processed": 0, "val_kl": best_val_kl, "eval": eval0},
                    )
                elif cfg.restore_best_val_kl:
                    best_state_cpu = _snapshot_unique_params_cpu(student)
                    if ngram_residual is not None:
                        best_ngram_cpu = ngram_residual.snapshot_cpu()

            trajectory: list[dict[str, Any]] = [{
                "step": 0,
                "lr": float(cfg.lr_max),
                "hidden_distill_weight": float(cfg.hidden_distill_weight),
                "loss_scale": 1.0 if scaler is None else float(scaler.get_scale()),
                "tokens_processed": 0,
                "val_nll": eval0["val_nll"],
                "val_ppl": eval0["val_ppl"],
                "val_ppl_overflow": eval0["val_ppl_overflow"],
                "teacher_student_kl_mean": eval0["teacher_student_kl_mean"],
                "top1_agreement": eval0["top1_agreement"],
                "macro_hidden_rel_err_mean": eval0.get("macro_hidden_rel_err_mean", 0.0),
            }]

            target_kl = None if cfg.target_val_kl is None else float(cfg.target_val_kl)
            target_reached = (target_kl is not None) and (best_val_kl <= target_kl)
            stopped_early = bool(target_reached and cfg.steps > 0)
            steps_to_target: int | None = 0 if target_reached else None
            tokens_to_target: int | None = 0 if target_reached else None

            attempted_steps = 0
            scaler_overflow_skips = 0
            o6_guard_skips = 0
            o6_skip_events: list[dict[str, Any]] = []
            tokens_processed = 0
            step_losses: list[dict[str, float]] = []
            # Bounded CPU token-ID buffer of ONLY committed training microbatches for exact zero-staleness
            # post-update Gauss-Seidel N-Gram refresh (B4 + B5: 0% staleness, 0 skipped-step contamination!)
            max_refresh_batches = max(int(cfg.grad_accum_steps), 16)
            recent_committed_batches: deque[tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=max_refresh_batches)
            ngram_uncommitted_steps_since_refresh = 0
            last_eval = eval0

            if (not target_reached) and cfg.steps > 0:
                t_lm_dt = teacher.lm_head.weight.dtype
                s_lm_dt = student.lm_head.weight.dtype
                fused_kl_ext: Any | None = None
                if use_bf16_lm_head_kl:
                    with torch.no_grad():
                        t_lm_w_bf16 = teacher.lm_head.weight.detach().to(
                            device=s_device, dtype=torch.bfloat16
                        ).contiguous()
                        t_lm_b_bf16 = (
                            teacher.lm_head.bias.detach().to(device=s_device, dtype=torch.bfloat16).contiguous()
                            if getattr(teacher.lm_head, "bias", None) is not None
                            else None
                        )
                        s_lm_w_bf16 = student.lm_head.weight.detach().to(
                            device=s_device, dtype=torch.bfloat16
                        ).contiguous()
                        s_lm_b_bf16 = (
                            student.lm_head.bias.detach().to(device=s_device, dtype=torch.bfloat16).contiguous()
                            if getattr(student.lm_head, "bias", None) is not None
                            else None
                        )
                    if s_device.type == "cuda":
                        fused_kl_ext = _get_fused_kl_cuda_ext()
                with (
                    _MacroBlockCaptureContext(teacher, detach=True) as t_cap,
                    _MacroBlockCaptureContext(student, detach=False) as s_cap,
                ):
                    for step in range(1, int(cfg.steps) + 1):
                        attempted_steps = step
                        student.train()
                        cur_lr = compute_warmup_cosine_lr(
                            step,
                            int(cfg.steps),
                            float(cfg.lr_max),
                            int(cfg.warmup_steps),
                            float(cfg.lr_min_ratio),
                        )
                        cur_hid_w = compute_hidden_distill_weight(
                            step,
                            int(cfg.steps),
                            float(cfg.hidden_distill_weight),
                            str(cfg.hidden_distill_decay),
                            float(cfg.hidden_distill_min_ratio),
                        )
                        opt.update_scheduled_lr_and_wd(cur_lr)
                        opt.zero_grad(set_to_none=True)

                        step_batches = [
                            _next_train_batch(step, micro_i)
                            for micro_i in range(int(cfg.grad_accum_steps))
                        ]
                        cur_max_tok = max(int(inp.numel()) for inp, _doc in step_batches)
                        if s_device.type == "cuda" and cur_max_tok > int(vram_budget.get("max_microbatch_tokens", 0)):
                            vram_budget = check_healing_engine_cuda_vram_budget(
                                teacher,
                                student,
                                max_microbatch_tokens=cur_max_tok,
                                cfg=cfg,
                                device=s_device,
                                megakernel_active_runtime=mk_scope.active_runtime,
                                amp_dtype=eff_amp_dtype if use_amp else None,
                                ngram_residual=ngram_residual,
                            )
                        window_total_tokens = sum(int(inp.numel()) for inp, _doc in step_batches)
                        if window_total_tokens <= 0:
                            raise RuntimeError(f"Accumulation window at step={step} has zero tokens")
                        window_valid_ce_targets = 0
                        if float(cfg.ce_weight) > 0.0:
                            for _inp_w, doc_w in step_batches:
                                if int(doc_w.size(1)) > 1:
                                    window_valid_ce_targets += int(doc_w[:, 1:].eq(doc_w[:, :-1]).sum().item())
                            if window_valid_ce_targets <= 0:
                                raise RuntimeError(
                                    f"Accumulation window at step={step} has zero valid same-document CE targets"
                                )

                        kl_sum_window = 0.0
                        ce_sum_window = 0.0
                        hid_sum_window = 0.0

                        for input_ids, doc_ids in step_batches:
                            n_tok_m = int(input_ids.numel())
                            tokens_processed += n_tok_m
                            t_cap.clear()
                            s_cap.clear()

                            with torch.no_grad():
                                with _make_teacher_train_ctx():
                                    t_h_post = _forward_pre_lm_head(
                                        teacher,
                                        input_ids.to(device=t_device),
                                        doc_ids=doc_ids.to(device=t_device),
                                    )
                                # Close teacher BF16 autocast BEFORE `@ uq_dev` so hidden distillation targets
                                # stay strictly FP32 (`#641` B3!).
                                with _no_autocast_ctx():
                                    if cur_hid_w > 0.0:
                                        assert uq_dev is not None and lam_width is not None
                                        t_macros = t_cap.get_outputs()
                                        t_macro_targets = [
                                            (
                                                float(lam_width)
                                                * (t_macros[m].to(device=s_device, dtype=torch.float32) @ uq_dev)
                                            ).to(dtype=torch.float32).detach()
                                            for m in range(n_macros)
                                        ]
                                        del t_macros
                                    else:
                                        t_macro_targets = []
                                    t_cap.clear()

                            s_in = input_ids.to(device=s_device)
                            s_doc = doc_ids.to(device=s_device)
                            with _make_fwd_ctx():
                                s_h_post = _forward_pre_lm_head(student, s_in, doc_ids=s_doc, attn_mode=attn_mode)
                            s_macros = s_cap.get_outputs() if cur_hid_w > 0.0 else []
                            s_cap.clear()

                            if ngram_residual is not None:
                                delta_h, _ng_bkt, _ng_act = ngram_residual.compute_residual(
                                    s_in,
                                    s_doc,
                                    training=True,
                                    dtype=s_h_post.dtype,
                                    rng=ngram_rng,
                                )
                                s_h_eff = s_h_post + delta_h
                                del delta_h, _ng_bkt, _ng_act
                            else:
                                s_h_eff = s_h_post

                            # Streamed chunked LM-head KL + same-doc CE backward (`0` `[B, T, V]` alloc;
                            # strictly FP32 log-softmax/KL/CE under `_no_autocast_ctx()`, `#535`!)
                            s_h_grad: torch.Tensor | None = None
                            need_logit_loss = (float(cfg.kl_weight) > 0.0) or (float(cfg.ce_weight) > 0.0)
                            if need_logit_loss:
                                bsz_m, seq_m = int(s_in.size(0)), int(s_in.size(1))
                                targets_flat: torch.Tensor | None = None
                                if float(cfg.ce_weight) > 0.0:
                                    targets_full = torch.full((bsz_m, seq_m), -100, dtype=torch.long, device=s_device)
                                    if seq_m > 1:
                                        same_doc_m = s_doc[:, 1:].eq(s_doc[:, :-1])
                                        targets_full[:, :-1] = s_in[:, 1:].masked_fill(~same_doc_m, -100)
                                    targets_flat = targets_full.reshape(-1)
                                    del targets_full

                                t_h_flat = t_h_post.detach().reshape(-1, t_h_post.size(-1))
                                chunk_sz = max(1, int(cfg.kl_chunk_tokens))

                                if use_bf16_lm_head_kl:
                                    # Fast L4 Tensor-Core BF16 `lm_head` fwd/bwd + fused single-pass FP32 KL/CE+grad
                                    # (ZERO autograd graph on `[C, V]`, ZERO per-chunk GPU->CPU host syncs; `#634`!)
                                    assert t_lm_w_bf16 is not None and s_lm_w_bf16 is not None
                                    s_h_eff_flat = s_h_eff.detach().reshape(-1, s_h_eff.size(-1))
                                    s_h_grad_flat = torch.empty(
                                        (n_tok_m, int(s_h_eff.size(-1))),
                                        device=s_device,
                                        dtype=torch.float32,
                                    )
                                    has_kl_f = float(cfg.kl_weight) > 0.0
                                    has_ce_f = (float(cfg.ce_weight) > 0.0) and (targets_flat is not None)
                                    kl_sc = (float(cfg.kl_weight) / float(window_total_tokens)) if has_kl_f else 0.0
                                    ce_sc = (
                                        (float(cfg.ce_weight) / float(window_valid_ce_targets))
                                        if (has_ce_f and window_valid_ce_targets > 0)
                                        else 0.0
                                    )
                                    kl_dev_acc = torch.zeros((), device=s_device, dtype=torch.float64)
                                    ce_dev_acc = torch.zeros((), device=s_device, dtype=torch.float64)
                                    bad_dev_acc = torch.zeros((1,), device=s_device, dtype=torch.int32)
                                    # Auto-subchunk by 4x on the PyTorch analytic fallback (`fused_kl_ext is None`)
                                    # capping by `min(n_tok_m, chunk_sz)` to match `check_healing_engine_cuda_vram_budget`
                                    # (`eff_kl_chunk = min(max_microbatch_tokens, kl_chunk_tokens)`) so peak FP32
                                    # temporary tiles stay strictly <= 3.25 <= 4.0 tiles (`#641`/`#647` B2!).
                                    bf16_chunk_sz = (
                                        chunk_sz
                                        if (fused_kl_ext is not None)
                                        else max(1, min(n_tok_m, chunk_sz) // 4)
                                    )
                                    with torch.no_grad(), _no_autocast_ctx():
                                        for start in range(0, n_tok_m, bf16_chunk_sz):
                                            end = min(n_tok_m, start + bf16_chunk_sz)
                                            t_in_bf16 = t_h_flat[start:end].to(device=s_device, dtype=torch.bfloat16)
                                            s_in_bf16 = s_h_eff_flat[start:end].to(dtype=torch.bfloat16)
                                            zt_bf16 = F.linear(t_in_bf16, t_lm_w_bf16, t_lm_b_bf16)
                                            zs_bf16 = F.linear(s_in_bf16, s_lm_w_bf16, s_lm_b_bf16)
                                            tgt_c = targets_flat[start:end] if has_ce_f and targets_flat is not None else None
                                            gz_bf16, kl_rows_c, ce_rows_c, bad_c, used_cuda_k = (
                                                _fused_chunked_kl_ce_analytic_grad(
                                                    zt_bf16,
                                                    zs_bf16,
                                                    tgt_c,
                                                    kl_scale=kl_sc,
                                                    ce_scale=ce_sc,
                                                    grad_scale=1.0,
                                                    has_kl=has_kl_f,
                                                    has_ce=has_ce_f,
                                                    cuda_ext=fused_kl_ext,
                                                )
                                            )
                                            if used_cuda_k:
                                                fused_kl_cuda_active = True
                                            if has_kl_f:
                                                kl_dev_acc.add_(kl_rows_c.sum())
                                            if has_ce_f:
                                                ce_dev_acc.add_(ce_rows_c.sum())
                                            bad_dev_acc.add_(bad_c)
                                            grad_h_c = torch.matmul(gz_bf16, s_lm_w_bf16)
                                            s_h_grad_flat[start:end].copy_(grad_h_c.to(dtype=torch.float32))
                                            del t_in_bf16, s_in_bf16, zt_bf16, zs_bf16, gz_bf16, kl_rows_c, ce_rows_c, bad_c, grad_h_c
                                    if int(bad_dev_acc.item()) != 0 or (not bool(torch.isfinite(s_h_grad_flat).all().item())):
                                        raise RuntimeError(
                                            f"Non-finite logit or analytic gradient detected in bf16_lm_head_kl at step={step}"
                                        )
                                    if has_kl_f:
                                        kl_sum_window += float(kl_dev_acc.item())
                                    if has_ce_f:
                                        ce_sum_window += float(ce_dev_acc.item())
                                    s_h_grad = s_h_grad_flat.reshape_as(s_h_eff)
                                    del t_h_flat, s_h_eff_flat, s_h_grad_flat, kl_dev_acc, ce_dev_acc, bad_dev_acc, targets_flat
                                else:
                                    s_h_leaf = s_h_eff.detach().requires_grad_(True)
                                    s_h_leaf_flat = s_h_leaf.reshape(-1, s_h_leaf.size(-1))

                                    for start in range(0, n_tok_m, chunk_sz):
                                        end = min(n_tok_m, start + chunk_sz)
                                        with torch.no_grad(), _no_autocast_ctx():
                                            t_in_c = t_h_flat[start:end]
                                            if t_in_c.dtype != t_lm_dt:
                                                t_in_c = t_in_c.to(dtype=t_lm_dt)
                                            zt_c = teacher.lm_head(t_in_c).to(device=s_device, dtype=torch.float32)

                                        with _make_fwd_ctx():
                                            s_in_c = s_h_leaf_flat[start:end]
                                            if s_in_c.dtype != s_lm_dt:
                                                s_in_c = s_in_c.to(dtype=s_lm_dt)
                                            zs_c = student.lm_head(s_in_c)

                                        with _no_autocast_ctx():
                                            if not bool(torch.isfinite(zt_c).all().item()):
                                                raise RuntimeError(f"Teacher produced non-finite logits at step={step}")
                                            zs_f = zs_c.to(dtype=torch.float32)
                                            if not bool(torch.isfinite(zs_f).all().item()):
                                                raise RuntimeError(f"Student produced non-finite logits at step={step}")
                                            chunk_loss = torch.zeros((), device=s_device, dtype=torch.float32)

                                            if float(cfg.kl_weight) > 0.0:
                                                log_pt = F.log_softmax(zt_c, dim=-1)
                                                log_ps = F.log_softmax(zs_f, dim=-1)
                                                pt = log_pt.exp()
                                                kl_c_sum = (pt * (log_pt - log_ps)).sum(dim=-1).clamp_min(0.0).sum()
                                                chunk_loss = chunk_loss + (float(cfg.kl_weight) / float(window_total_tokens)) * kl_c_sum
                                                kl_sum_window += float(kl_c_sum.detach().item())
                                                del log_pt, log_ps, pt, kl_c_sum

                                            if float(cfg.ce_weight) > 0.0 and targets_flat is not None:
                                                tgt_c = targets_flat[start:end]
                                                if bool((tgt_c != -100).any().item()):
                                                    ce_c_sum = F.cross_entropy(zs_f, tgt_c, ignore_index=-100, reduction="sum")
                                                    chunk_loss = chunk_loss + (float(cfg.ce_weight) / float(window_valid_ce_targets)) * ce_c_sum
                                                    ce_sum_window += float(ce_c_sum.detach().item())
                                                    del ce_c_sum

                                        if not bool(torch.isfinite(chunk_loss).item()):
                                            raise RuntimeError(
                                                f"Non-finite streamed chunk healing loss at step={step}: {chunk_loss.item()!r}"
                                            )
                                        if chunk_loss.requires_grad:
                                            if scaler is not None:
                                                scaler.scale(chunk_loss).backward()
                                            else:
                                                chunk_loss.backward()
                                        del zt_c, zs_c, zs_f, chunk_loss

                                    s_h_grad = s_h_leaf.grad
                                    del t_h_flat, s_h_leaf, s_h_leaf_flat, targets_flat

                            # Strictly FP32 per-token normalized layerwise macro-block hidden distillation `L_hid`
                            with _no_autocast_ctx():
                                if cur_hid_w > 0.0:
                                    eps_h = float(cfg.hidden_distill_eps)
                                    hid_sum_micro_t = torch.zeros((), device=s_device, dtype=torch.float32)
                                    for m_idx in range(n_macros):
                                        hs_m = s_macros[m_idx].to(dtype=torch.float32)
                                        tgt_m = t_macro_targets[m_idx].to(dtype=torch.float32)
                                        diff_m = hs_m - tgt_m
                                        num_bt = (diff_m * diff_m).sum(dim=-1)
                                        den_bt = (tgt_m * tgt_m).sum(dim=-1) + eps_h
                                        hid_sum_micro_t = hid_sum_micro_t + (num_bt / den_bt).sum()
                                    hid_mean_m = hid_sum_micro_t / float(n_macros)
                                    hmse_scaled: torch.Tensor | None = (cur_hid_w / float(window_total_tokens)) * hid_mean_m
                                    hid_sum_window += float(hid_mean_m.detach().item())
                                    if not bool(torch.isfinite(hmse_scaled).item()):
                                        raise RuntimeError(
                                            f"Non-finite hidden distillation loss at step={step}: {hmse_scaled.item()!r}"
                                        )
                                else:
                                    hmse_scaled = None

                            bwd_tensors: list[torch.Tensor] = []
                            bwd_grads: list[torch.Tensor | None] = []
                            if s_h_grad is not None:
                                bwd_tensors.append(s_h_post)
                                bwd_grads.append(
                                    s_h_grad if s_h_grad.dtype == s_h_post.dtype else s_h_grad.to(dtype=s_h_post.dtype)
                                )
                            if hmse_scaled is not None and hmse_scaled.requires_grad:
                                bwd_tensors.append(scaler.scale(hmse_scaled) if scaler is not None else hmse_scaled)
                                bwd_grads.append(None)
                            if bwd_tensors:
                                torch.autograd.backward(bwd_tensors, bwd_grads)

                            del (
                                t_h_post,
                                t_macro_targets,
                                s_h_post,
                                s_h_eff,
                                s_h_grad,
                                s_macros,
                                hmse_scaled,
                                bwd_tensors,
                                bwd_grads,
                            )

                        # Optional internal regression hook (e.g. simulated overflow injection in `--self-test`)
                        if _step_grad_hook is not None:
                            _step_grad_hook(step, opt)

                        # Defragment CUDA allocator on Step 1 and on tight (<18 GiB, e.g. T4) GPUs;
                        # avoid per-step `cudaFree`/`cudaMalloc` sync thrashing on 24–80 GB GPUs (`L4`/`A100`/`H100`).
                        if s_device.type == "cuda" and (
                            step == 1
                            or (
                                int(student.cfg.hidden_size) >= 640
                                and float(vram_budget.get("gpu_total_vram_mb", 0.0)) < 18000.0
                            )
                        ):
                            torch.cuda.empty_cache()

                        # ONE `validate_buffers_preflight` -> `unscale_and_check_finite` -> `opt.step()` per step!
                        step_committed = False
                        if scaler is not None:
                            found_inf = scaler.unscale_and_check_finite(opt)
                            if found_inf:
                                scaler_overflow_skips += 1
                                # Bounded dynamic backoff without tripping `fail_on_skip`; fails closed on
                                # scale < min_scale or consecutive skips > max_consecutive_skips (`#535`!)
                                scaler.record_overflow_backoff(step, reason="fp16_grad_overflow")
                            else:
                                step_committed = bool(opt.step())
                                if not step_committed:
                                    o6_guard_skips += 1
                                    o6_skip_events.append({
                                        "step": int(step),
                                        "scale": float(scaler.get_scale()),
                                    })
                                    if cfg.fail_on_skip:
                                        raise RuntimeError(
                                            f"O6 nonfinite/guard skip at step={step}; refusing unmatched update count"
                                        )
                                    scaler.record_overflow_backoff(step, reason="o6_guard_skip")
                                else:
                                    committed_updates += 1
                                    scaler.record_committed_step()
                        else:
                            step_committed = bool(opt.step())
                            if not step_committed:
                                o6_guard_skips += 1
                                o6_skip_events.append({"step": int(step), "scale": 1.0})
                                if cfg.fail_on_skip:
                                    raise RuntimeError(
                                        f"O6 nonfinite/guard skip at step={step}; refusing unmatched update count"
                                    )
                            else:
                                committed_updates += 1

                        # Free pre-Step-1 FP32 vocab backup the instant Step 1 commits for trainable vocab (B3!),
                        # while retaining exact original FP32 backup when vocab is frozen (`freeze_vocab_in_healing`, F1!)
                        if step_committed and (not cfg.freeze_vocab_in_healing) and pre_step1_vocab_orig_cpu is not None:
                            pre_step1_vocab_orig_cpu = None

                        if use_amp or use_bf16_teacher_train:
                            _clear_autocast_cache_safe()

                        # Clear grads immediately so validation / refresh never overlaps grad VRAM
                        opt.zero_grad(set_to_none=True)

                        # Record committed step batches ONLY after commit (B4: 0 skipped-step contamination!)
                        # and execute exact zero-staleness post-update Gauss-Seidel refresh on schedule (B5!)
                        if ngram_residual is not None and step_committed:
                            for b_in_c, b_doc_c in step_batches:
                                recent_committed_batches.append((
                                    b_in_c.detach().to(device="cpu"),
                                    b_doc_c.detach().to(device="cpu"),
                                ))
                            ngram_uncommitted_steps_since_refresh += 1
                            if (
                                (step % int(cfg.ngram_refresh_every) == 0)
                                or (step == int(cfg.steps))
                            ) and ngram_uncommitted_steps_since_refresh > 0:
                                ngram_residual.refresh_exact_gauss_seidel(
                                    teacher,
                                    student,
                                    list(recent_committed_batches),
                                    kl_chunk_tokens=int(cfg.kl_chunk_tokens),
                                    attn_mode=attn_mode,
                                )
                                ngram_uncommitted_steps_since_refresh = 0

                        kl_step_val = kl_sum_window / float(window_total_tokens) if float(cfg.kl_weight) > 0.0 else 0.0
                        hid_step_val = hid_sum_window / float(window_total_tokens) if cur_hid_w > 0.0 else 0.0
                        ce_step_val = ce_sum_window / float(window_valid_ce_targets) if float(cfg.ce_weight) > 0.0 else 0.0
                        tot_step_val = (
                            float(cfg.kl_weight) * kl_step_val
                            + cur_hid_w * hid_step_val
                            + float(cfg.ce_weight) * ce_step_val
                        )
                        if not math.isfinite(tot_step_val):
                            raise RuntimeError(f"Non-finite step loss summary at step={step}: {tot_step_val!r}")
                        step_losses.append({
                            "step": float(step),
                            "lr": float(cur_lr),
                            "hidden_distill_weight": float(cur_hid_w),
                            "loss_scale": 1.0 if scaler is None else float(scaler.get_scale()),
                            "committed": 1.0 if step_committed else 0.0,
                            "loss": float(tot_step_val),
                            "kl_loss": float(kl_step_val),
                            "hidden_rel_mse": float(hid_step_val),
                            "ce_loss": float(ce_step_val),
                        })

                        if (
                            ckpt_dir_path is not None
                            and int(cfg.checkpoint_every) > 0
                            and (step % int(cfg.checkpoint_every) == 0)
                        ):
                            _save_engine_checkpoint_atomic(
                                ckpt_dir_path / f"step_{step:06d}.pt",
                                ckpt_dir_path / f"step_{step:06d}_meta.json",
                                student=student,
                                ngram_residual=ngram_residual,
                                meta={
                                    "step": int(step),
                                    "tokens_processed": int(tokens_processed),
                                    "lr": float(cur_lr),
                                    "last_step_loss": step_losses[-1],
                                },
                            )

                        if (step % int(cfg.eval_every) == 0) or (step == int(cfg.steps)):
                            ev = evaluate_student_vs_teacher_with_ngram(
                                teacher,
                                student,
                                val_batches,
                                uq=uq,
                                lam_width=lam_width,
                                ngram_residual=ngram_residual,
                                attn_mode=attn_mode,
                                kl_chunk_tokens=int(cfg.kl_chunk_tokens),
                                val_scored_utf8_bytes=val_scored_utf8_bytes,
                            )
                            last_eval = ev
                            cur_val_kl = float(ev["teacher_student_kl_mean"])
                            trajectory.append({
                                "step": int(step),
                                "lr": float(cur_lr),
                                "hidden_distill_weight": float(cur_hid_w),
                                "loss_scale": 1.0 if scaler is None else float(scaler.get_scale()),
                                "tokens_processed": int(tokens_processed),
                                "val_nll": ev["val_nll"],
                                "val_ppl": ev["val_ppl"],
                                "val_ppl_overflow": ev["val_ppl_overflow"],
                                "teacher_student_kl_mean": cur_val_kl,
                                "top1_agreement": ev["top1_agreement"],
                                "macro_hidden_rel_err_mean": ev.get("macro_hidden_rel_err_mean", 0.0),
                            })

                            if cur_val_kl < best_val_kl:
                                best_val_kl = cur_val_kl
                                best_val_kl_step = int(step)
                                if best_ckpt_path is not None and best_meta_path is not None:
                                    _save_engine_checkpoint_atomic(
                                        best_ckpt_path,
                                        best_meta_path,
                                        student=student,
                                        ngram_residual=ngram_residual,
                                        meta={
                                            "step": int(step),
                                            "tokens_processed": int(tokens_processed),
                                            "val_kl": best_val_kl,
                                            "eval": ev,
                                        },
                                    )
                                elif cfg.restore_best_val_kl:
                                    best_state_cpu = _snapshot_unique_params_cpu(student)
                                    if ngram_residual is not None:
                                        best_ngram_cpu = ngram_residual.snapshot_cpu()

                            if (target_kl is not None) and (cur_val_kl <= target_kl):
                                target_reached = True
                                steps_to_target = int(step)
                                tokens_to_target = int(tokens_processed)
                                stopped_early = bool(step < int(cfg.steps))
                                break

            best_restored = False
            final_eval = last_eval
            if cfg.restore_best_val_kl and (best_val_kl_step != attempted_steps):
                if best_ckpt_path is not None:
                    if not best_ckpt_path.exists():
                        raise FileNotFoundError(
                            f"Expected best-val-KL checkpoint (step={best_val_kl_step}) missing at {best_ckpt_path} (B7)"
                        )
                    _restore_engine_checkpoint(
                        best_ckpt_path,
                        student=student,
                        ngram_residual=ngram_residual,
                    )
                    best_restored = True
                else:
                    if best_state_cpu is None:
                        raise RuntimeError(
                            f"Expected in-memory best-val-KL snapshot (step={best_val_kl_step}) missing (B7)"
                        )
                    if ngram_residual is not None and best_ngram_cpu is None:
                        raise RuntimeError(
                            f"Expected in-memory best-val-KL ngram snapshot (step={best_val_kl_step}) missing (B7)"
                        )
                    # Phase 1: Prevalidate BOTH student & ngram snapshots BEFORE mutating EITHER (B7!),
                    # then Phase 2 rollback-protected atomic installation (F3!)
                    staged_p = _prepare_unique_params_restore(student, best_state_cpu)
                    staged_n = (
                        ngram_residual.prepare_restore_from_cpu(best_ngram_cpu)
                        if (ngram_residual is not None and best_ngram_cpu is not None)
                        else None
                    )
                    _commit_staged_restore_atomic(
                        staged_p,
                        ngram_residual=ngram_residual,
                        staged_ngram=staged_n,
                    )
                    best_restored = True
                if best_restored:
                    final_eval = evaluate_student_vs_teacher_with_ngram(
                        teacher,
                        student,
                        val_batches,
                        uq=uq,
                        lam_width=lam_width,
                        ngram_residual=ngram_residual,
                        attn_mode=attn_mode,
                        kl_chunk_tokens=int(cfg.kl_chunk_tokens),
                        val_scored_utf8_bytes=val_scored_utf8_bytes,
                    )

            if s_device.type == "cuda":
                torch.cuda.synchronize(s_device)
            wall_s = time.perf_counter() - t_start
            peak_vram_mb = _gpu_peak_vram_mb(s_device)
            state_audit = opt.persistent_state_bytes()
            core_ns_exec = int(state_audit.get("ns_steps_executed", -1))
            core_off_cad = int(state_audit.get("off_cadence_steps", -1))
            if (core_ns_exec < 0 or core_off_cad < 0) and getattr(opt, "core_opt", None) is not None:
                core_sb = opt.core_opt.persistent_state_bytes()
                core_ns_exec = int(core_sb.get("ns_steps_executed", 0))
                core_off_cad = int(core_sb.get("off_cadence_steps", 0))
            core_ns_exec = max(0, core_ns_exec)
            core_off_cad = max(0, core_off_cad)
            final_norm_max = _max_abs_rmsnorm_gain(student)
            teacher_zero_grad = all(p.grad is None for p in teacher.parameters())
            params_finite = _all_params_finite(student)
            mk_info_out = _to_jsonable(mk_scope.info) if mk_scope.info is not None else None
            mk_active_out = bool(mk_scope.active_runtime)
            vocab_dt_during_healing = str(student.embed_tokens.weight.dtype)
            core_dt_during_healing = str(
                next(student.macro_blocks[0].parameters()).dtype
                if len(student.macro_blocks) > 0
                else student.final_norm.weight.dtype
            )
            scaler_summary = scaler.summary() if scaler is not None else {"enabled": False, "total_overflow_skips": 0, "skip_events": []}

        # Strict post-run invariants
        if int(state_audit["adamw_groups"]) != 0:
            raise AssertionError(f"Expected 0 AdamW groups, got {state_audit['adamw_groups']}")
        if committed_updates > 0:
            if int(state_audit["allocated_params"]) != int(state_audit["total_params"]):
                raise AssertionError(
                    f"Expected all trainable params allocated in O6 state: "
                    f"allocated={state_audit['allocated_params']} != total={state_audit['total_params']}"
                )
            b_per_p = float(state_audit["bytes_per_allocated_param"])
            if abs(b_per_p - 4.0) > 1.0e-9:
                raise AssertionError(f"Expected exact 4.0 B/param O6 persistent state, got {b_per_p}")
            if cfg.norm_box_bound is not None and final_norm_max > float(cfg.norm_box_bound) + 1.0e-4:
                raise AssertionError(
                    f"RMSNorm box bound violated after O6 step: max_abs={final_norm_max} > bound={cfg.norm_box_bound}"
                )
        if not teacher_zero_grad:
            raise AssertionError("Teacher accumulated unexpected gradients during healing!")
        if not params_finite:
            raise AssertionError("Student has non-finite parameters after healing!")

        t_lm_w_bf16 = None
        t_lm_b_bf16 = None
        s_lm_w_bf16 = None
        s_lm_b_bf16 = None
        opt_ref = weakref.ref(opt)
        del opt, groups, best_state_cpu, best_ngram_cpu, mk_scope
        opt = None
        groups = None
        best_state_cpu = None
        best_ngram_cpu = None
        gc.collect()
        if s_device.type == "cuda":
            torch.cuda.empty_cache()
        opt_released = opt_ref() is None
    finally:
        # Release cached BF16 lm_head weights & optimizer/grads first, then unconditionally restore vocab state (B3!)
        t_lm_w_bf16 = None
        t_lm_b_bf16 = None
        s_lm_w_bf16 = None
        s_lm_b_bf16 = None
        try:
            if opt is not None:
                try:
                    opt.zero_grad(set_to_none=True)
                except Exception:
                    pass
        finally:
            _restore_vocab_state_on_exit()

    precision_audit = {
        "effective_amp_dtype": "none" if (not use_amp or eff_amp_dtype is None) else str(eff_amp_dtype),
        "amp_active": bool(use_amp),
        "fp16_vocab_weights_active": bool(eff_fp16_vocab),
        "freeze_vocab_in_healing": bool(cfg.freeze_vocab_in_healing),
        "bf16_lm_head_kl": bool(cfg.bf16_lm_head_kl),
        "bf16_teacher_train": bool(cfg.bf16_teacher_train),
        "fused_kl_cuda_kernel_active": bool(fused_kl_cuda_active),
        "vocab_dtype_during_healing": vocab_dt_during_healing,
        "vocab_dtype_on_exit": str(student.embed_tokens.weight.dtype),
        "core_dtype_during_healing": core_dt_during_healing,
        "loss_scaler": scaler_summary,
        "o6_skip_events": o6_skip_events,
    }
    optimizer_audit = {
        "mode": str(state_audit["mode"]),
        "adamw_groups": int(state_audit["adamw_groups"]),
        "vocab_row_chunk": int(state_audit["vocab_row_chunk"]),
        "max_rect_group_params": int(cfg.max_rect_group_params),
        "o6_no_host_sync": bool(cfg.o6_no_host_sync),
        "o6_ns_cadence": int(cfg.o6_ns_cadence),
        "o6_fp32_ns": bool(state_audit.get("fp32_ns", cfg.o6_fp32_ns)),
        "o6_bf16_ns": bool(state_audit.get("bf16_ns", cfg.o6_bf16_ns)),
        "o6_ns_iters": int(state_audit.get("ns_iters", state_audit.get("ns_steps", cfg.o6_ns_iters))),
        "bf16_lm_head_kl": bool(cfg.bf16_lm_head_kl),
        "bf16_teacher_train": bool(cfg.bf16_teacher_train),
        "fused_kl_cuda_kernel_active": bool(fused_kl_cuda_active),
        "ns_steps_executed": int(core_ns_exec),
        "off_cadence_steps": int(core_off_cad),
        "vocab_megakernel_active": bool(state_audit.get("vocab_megakernel_active", False)),
        "core_megakernel_active": bool(state_audit.get("core_megakernel_active", False)),
        "total_params": int(state_audit["total_params"]),
        "allocated_params": int(state_audit["allocated_params"]),
        "total_persistent_bytes": int(state_audit["total_persistent_bytes"]),
        "adamw_equiv_bytes": int(state_audit["adamw_equiv_bytes"]),
        "bytes_per_allocated_param": float(state_audit["bytes_per_allocated_param"]),
        "savings_vs_adamw_pct": float(state_audit["savings_vs_adamw_pct"]),
        "guard_checks": int(state_audit["guard_checks"]),
        "guard_restarts": int(state_audit["guard_restarts"]),
        "guard_restart_rate": float(state_audit["guard_restart_rate"]),
        "guard_breakdown": state_audit["guard_breakdown"],
        "nonfinite_skips": int(state_audit["nonfinite_skips"]),
        "by_geometry": state_audit["by_geometry"],
        "init_rmsnorm_max_abs": float(init_norm_max),
        "final_rmsnorm_max_abs": float(final_norm_max),
        "norm_box_bound": None if cfg.norm_box_bound is None else float(cfg.norm_box_bound),
        "norm_box_satisfied": bool(
            cfg.norm_box_bound is None or final_norm_max <= float(cfg.norm_box_bound) + 1.0e-4
        ),
        "optimizer_gc_released": bool(opt_released),
    }

    return HealingEngineResult(
        student=student,
        ngram_residual=ngram_residual,
        config=_to_jsonable(asdict(cfg)),
        attempted_steps=int(attempted_steps),
        committed_updates=int(committed_updates),
        scaler_overflow_skips=int(scaler_overflow_skips),
        o6_guard_skips=int(o6_guard_skips),
        tokens_processed=int(tokens_processed),
        wall_time_s=float(wall_s),
        tokens_per_sec=float(tokens_processed) / max(wall_s, 1.0e-9),
        peak_vram_mb=float(peak_vram_mb),
        target_val_kl=target_kl,
        target_val_kl_reached=bool(target_reached),
        stopped_early=bool(stopped_early),
        steps_to_target_kl=steps_to_target,
        tokens_to_target_kl=tokens_to_target,
        best_val_kl=float(best_val_kl),
        best_val_kl_step=int(best_val_kl_step),
        best_val_kl_restored=bool(best_restored),
        best_checkpoint_path=None if best_ckpt_path is None else str(best_ckpt_path),
        initial_eval=eval0,
        final_eval=final_eval,
        trajectory=trajectory,
        step_losses=step_losses,
        precision_audit=precision_audit,
        optimizer_audit=optimizer_audit,
        ngram_diagnostics=None if ngram_residual is None else ngram_residual.diagnostics(),
        vram_budget=vram_budget,
        megakernel=mk_info_out,
        megakernel_active_runtime=mk_active_out,
        teacher_zero_grad_verified=bool(teacher_zero_grad),
        all_finite=bool(params_finite),
    )


# ============================================================================
# SECTION 7: Comprehensive Self-Test (`--self-test`, < 30s on CPU)
# ============================================================================


def _make_tiny_teacher_and_student(
    *,
    d_t: int = 32,
    d_s: int = 24,
    ffn_t: int = 64,
    ffn_s: int = 48,
    vocab_size: int = 64,
    n_macros: int = 2,
    use_clos3: bool = False,
    tie_word_embeddings: bool = False,
    seed: int = 7201,
) -> tuple[mb70.QwenHybridTeacher, mb70.ChordV70Model, torch.Tensor, float]:
    torch.manual_seed(seed)
    t_cfg = mb70.QwenHybridTeacherConfig(
        vocab_size=vocab_size,
        hidden_size=d_t,
        ffn_size=ffn_t,
        n_macro_blocks=n_macros,
        delta_per_macro=2,
        delta_num_k_heads=2,
        delta_num_v_heads=2,
        delta_head_k_dim=8,
        delta_head_v_dim=8,
        attn_num_q_heads=2,
        attn_num_kv_heads=2,
        attn_head_dim=8,
        partial_rotary_factor=0.5,
        conv_kernel_size=4,
        rms_norm_eps=1.0e-6,
        rmsnorm_unit_offset=True,
        tie_word_embeddings=tie_word_embeddings,
    )
    s_cfg = mb70.ChordV70Config(
        vocab_size=vocab_size,
        hidden_size=d_s,
        ffn_size=ffn_s,
        n_macro_blocks=n_macros,
        delta_per_macro=2,
        delta_num_k_heads=2,
        delta_num_v_heads=2,
        delta_head_k_dim=8,
        delta_head_v_dim=8,
        attn_num_q_heads=2,
        attn_num_kv_heads=2,
        attn_head_dim=8,
        partial_rotary_factor=0.5,
        conv_kernel_size=4,
        rms_norm_eps=1.0e-6,
        use_clos3=use_clos3,
        clos_b=4 if use_clos3 else None,
        absorbed_rms_gains=False,
        tie_word_embeddings=tie_word_embeddings,
    )
    teacher = mb70.QwenHybridTeacher(t_cfg).eval()
    student = mb70.ChordV70Model(s_cfg).eval()
    with torch.no_grad():
        for name, p in teacher.named_parameters():
            if p.ndim >= 2:
                if "embed_tokens" in name or "lm_head" in name:
                    p.normal_(mean=0.0, std=0.65)
                else:
                    p.mul_(0.65)
        for name, p in student.named_parameters():
            if p.ndim >= 2:
                if "embed_tokens" in name or "lm_head" in name:
                    p.normal_(mean=0.0, std=0.65)
                else:
                    p.mul_(0.65)
        g = torch.randn(d_t, d_s, dtype=torch.float64)
        uq, _ = torch.linalg.qr(g, mode="reduced")
        uq32 = uq.to(dtype=torch.float32)
        lam = math.sqrt(float(d_s) / float(d_t))
        student.embed_tokens.weight.copy_(lam * (teacher.embed_tokens.weight @ uq32) + 0.08 * torch.randn_like(student.embed_tokens.weight))
        if not tie_word_embeddings:
            student.lm_head.weight.copy_((teacher.lm_head.weight @ uq32) / lam + 0.12 * torch.randn_like(student.lm_head.weight))
    return teacher, student, uq32, lam


def _make_doc_batches(
    n_batches: int,
    bsz: int,
    seq_len: int,
    vocab_size: int,
    *,
    seed: int = 7202,
    start_doc_id: int = 0,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    out: list[tuple[torch.Tensor, torch.Tensor]] = []
    doc_counter = int(start_doc_id)
    for _ in range(n_batches):
        inp = torch.randint(0, vocab_size, (bsz, seq_len), generator=gen, dtype=torch.long)
        doc = torch.empty((bsz, seq_len), dtype=torch.long)
        for b in range(bsz):
            split_pt = max(2, seq_len // 2)
            doc[b, :split_pt] = doc_counter
            doc[b, split_pt:] = doc_counter + 1
            doc_counter += 2
        out.append((inp, doc))
    return out


def _self_test_1_grad_accum_parity() -> dict[str, Any]:
    """Verify exact gradient parity: `accum=4, bs=1` vs `accum=1, bs=4` (< 1e-6) across KL + CE + L_hid!"""
    teacher, base_student, uq, lam = _make_tiny_teacher_and_student(seed=7301, use_clos3=True)
    micro_batches = _make_doc_batches(4, 1, 12, int(teacher.cfg.vocab_size), seed=7302)
    full_batch = (
        torch.cat([x for x, _ in micro_batches], dim=0),
        torch.cat([d for _, d in micro_batches], dim=0),
    )

    def _collect_grads(batches: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[dict[str, torch.Tensor], float]:
        s = mb70.ChordV70Model(base_student.cfg)
        _restore_unique_params_from_cpu(s, _snapshot_unique_params_cpu(base_student))
        s.train()
        s.zero_grad(set_to_none=True)
        n_macros = int(s.cfg.n_macro_blocks)
        window_tok = sum(int(x.numel()) for x, _ in batches)
        window_ce = sum(int(d[:, 1:].eq(d[:, :-1]).sum().item()) for _, d in batches)
        kl_w, ce_w, hid_w, eps_h = 1.0, 0.1, 0.5, 1.0e-6
        tot_loss = 0.0
        with (
            _MacroBlockCaptureContext(teacher, detach=True) as t_cap,
            _MacroBlockCaptureContext(s, detach=False) as s_cap,
        ):
            for x_b, d_b in batches:
                t_cap.clear()
                s_cap.clear()
                with torch.no_grad(), _no_autocast_ctx():
                    t_h = _forward_pre_lm_head(teacher, x_b, doc_ids=d_b)
                    t_m = [lam * (h_m.float() @ uq) for h_m in t_cap.get_outputs()]
                with _no_autocast_ctx():
                    s_h = _forward_pre_lm_head(s, x_b, doc_ids=d_b)
                    s_m = s_cap.get_outputs()

                bsz_m, seq_m = x_b.shape
                tgt_full = torch.full((bsz_m, seq_m), -100, dtype=torch.long)
                same_doc = d_b[:, 1:].eq(d_b[:, :-1])
                tgt_full[:, :-1] = x_b[:, 1:].masked_fill(~same_doc, -100)
                tgt_flat = tgt_full.reshape(-1)

                t_h_flat = t_h.reshape(-1, t_h.size(-1))
                s_h_leaf = s_h.detach().requires_grad_(True)
                s_h_leaf_flat = s_h_leaf.reshape(-1, s_h_leaf.size(-1))
                for st in range(0, int(x_b.numel()), 5):
                    en = min(int(x_b.numel()), st + 5)
                    with torch.no_grad():
                        zt = teacher.lm_head(t_h_flat[st:en]).float()
                    zs = s.lm_head(s_h_leaf_flat[st:en]).float()
                    log_pt = F.log_softmax(zt, dim=-1)
                    log_ps = F.log_softmax(zs, dim=-1)
                    kl_c = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1).clamp_min(0.0).sum()
                    loss_c = (kl_w / float(window_tok)) * kl_c
                    tgt_c = tgt_flat[st:en]
                    if bool((tgt_c != -100).any().item()):
                        ce_c = F.cross_entropy(zs, tgt_c, ignore_index=-100, reduction="sum")
                        loss_c = loss_c + (ce_w / float(window_ce)) * ce_c
                    tot_loss += float(loss_c.detach().item())
                    loss_c.backward()

                hid_sum = torch.zeros(())
                for m_i in range(n_macros):
                    diff_m = s_m[m_i].float() - t_m[m_i]
                    hid_sum = hid_sum + ((diff_m * diff_m).sum(dim=-1) / ((t_m[m_i] * t_m[m_i]).sum(dim=-1) + eps_h)).sum()
                hid_loss = (hid_w / float(n_macros * window_tok)) * hid_sum
                tot_loss += float(hid_loss.detach().item())
                assert s_h_leaf.grad is not None
                torch.autograd.backward([s_h, hid_loss], [s_h_leaf.grad, None])

        for blk in (*teacher.macro_blocks, *s.macro_blocks):
            assert len(blk._forward_hooks) == 0, "Leaked forward hook on macro_block!"
        grads = {name: p.grad.detach().clone() for name, p in s.named_parameters() if p.grad is not None}
        return grads, tot_loss

    g_accum, loss_accum = _collect_grads(micro_batches)
    g_full, loss_full = _collect_grads([full_batch])
    assert set(g_accum.keys()) == set(g_full.keys()), "Gradient parameter key mismatch"
    max_grad_diff = max(float((g_accum[k] - g_full[k]).abs().max().item()) for k in g_accum)
    loss_diff = abs(loss_accum - loss_full)
    assert max_grad_diff < 1.0e-6, f"Grad accum parity failed: max_grad_diff={max_grad_diff:.3e}"
    assert loss_diff < 1.0e-6, f"Loss accum parity failed: loss_diff={loss_diff:.3e}"

    val_b = _make_doc_batches(2, 2, 12, int(teacher.cfg.vocab_size), seed=7303, start_doc_id=100)
    s1 = mb70.ChordV70Model(base_student.cfg)
    s2 = mb70.ChordV70Model(base_student.cfg)
    snap0 = _snapshot_unique_params_cpu(base_student)
    _restore_unique_params_from_cpu(s1, snap0)
    _restore_unique_params_from_cpu(s2, snap0)

    r1 = run_kl005_healing_engine(
        teacher, s1, uq, lam, micro_batches, val_b,
        cfg=HealingEngineConfig(
            steps=1, grad_accum_steps=4, warmup_steps=0, lr_max=1.0e-3,
            kl_weight=1.0, ce_weight=0.1, hidden_distill_weight=0.5,
            target_val_kl=None, eval_every=1, checkpoint_every=0,
            kl_chunk_tokens=5, restore_best_val_kl=False,
        ),
        use_megakernel=False,
    )
    r2 = run_kl005_healing_engine(
        teacher, s2, uq, lam, [full_batch], val_b,
        cfg=HealingEngineConfig(
            steps=1, grad_accum_steps=1, warmup_steps=0, lr_max=1.0e-3,
            kl_weight=1.0, ce_weight=0.1, hidden_distill_weight=0.5,
            target_val_kl=None, eval_every=1, checkpoint_every=0,
            kl_chunk_tokens=5, restore_best_val_kl=False,
        ),
        use_megakernel=False,
    )
    param_diff = max(
        float((p1.detach() - p2.detach()).abs().max().item())
        for p1, p2 in zip(r1.student.parameters(), r2.student.parameters())
    )
    assert param_diff < 1.0e-6, f"1-step engine accum parity failed: param_diff={param_diff:.3e}"
    return {
        "max_grad_diff": max_grad_diff,
        "loss_diff": loss_diff,
        "engine_1step_param_diff": param_diff,
        "passed": True,
    }


def _self_test_2_layerwise_hid_beats_kl_only() -> dict[str, Any]:
    """Verify `L_hid + L_KL` accelerates KL drop strictly faster than `L_KL`-only on matched step budget!"""
    teacher, base_student, _uq, _lam = _make_tiny_teacher_and_student(
        d_t=32, d_s=32, ffn_t=64, ffn_s=64, vocab_size=48, n_macros=2, use_clos3=False, seed=7401
    )
    with torch.no_grad():
        uq_id = torch.eye(32, dtype=torch.float32)
        lam_id = 1.0
        base_student.embed_tokens.weight.copy_(teacher.embed_tokens.weight)
        base_student.lm_head.weight.copy_(teacher.lm_head.weight)
        base_student.final_norm.weight.copy_(1.0 + teacher.final_norm.weight)
    snap0 = _snapshot_unique_params_cpu(base_student)
    train_b = _make_doc_batches(12, 2, 12, 48, seed=7402, start_doc_id=0)
    val_b = _make_doc_batches(4, 2, 12, 48, seed=7403, start_doc_id=500)

    s_hid = mb70.ChordV70Model(base_student.cfg)
    s_kl = mb70.ChordV70Model(base_student.cfg)
    _restore_unique_params_from_cpu(s_hid, snap0)
    _restore_unique_params_from_cpu(s_kl, snap0)

    res_hid = run_kl005_healing_engine(
        teacher, s_hid, uq_id, lam_id, train_b, val_b,
        cfg=HealingEngineConfig(
            steps=10, grad_accum_steps=2, warmup_steps=2, lr_max=8.0e-4,
            kl_weight=1.0, ce_weight=0.0, hidden_distill_weight=1.0,
            hidden_distill_decay="cosine", target_val_kl=None, eval_every=5,
            checkpoint_every=0, restore_best_val_kl=False,
        ),
        use_megakernel=False,
    )
    res_kl = run_kl005_healing_engine(
        teacher, s_kl, uq_id, lam_id, train_b, val_b,
        cfg=HealingEngineConfig(
            steps=10, grad_accum_steps=2, warmup_steps=2, lr_max=8.0e-4,
            kl_weight=1.0, ce_weight=0.0, hidden_distill_weight=0.0,
            hidden_distill_decay="cosine", target_val_kl=None, eval_every=5,
            checkpoint_every=0, restore_best_val_kl=False,
        ),
        use_megakernel=False,
    )
    kl_init = float(res_hid.initial_eval["teacher_student_kl_mean"])
    kl_with_hid = float(res_hid.final_eval["teacher_student_kl_mean"])
    kl_only = float(res_kl.final_eval["teacher_student_kl_mean"])
    hid_err_with = float(res_hid.final_eval["macro_hidden_rel_err_mean"])
    hid_err_only = float(res_kl.final_eval["macro_hidden_rel_err_mean"])
    assert kl_with_hid < kl_init, f"L_hid+L_KL failed to decrease KL: {kl_with_hid} >= {kl_init}"
    assert kl_with_hid < kl_only, f"Expected L_hid+L_KL ({kl_with_hid:.5f}) < L_KL-only ({kl_only:.5f})"
    assert hid_err_with < hid_err_only, f"Expected L_hid hidden err ({hid_err_with:.5f}) < L_KL-only ({hid_err_only:.5f})"
    return {
        "initial_kl": kl_init,
        "kl_with_hid": kl_with_hid,
        "kl_only": kl_only,
        "hid_err_with": hid_err_with,
        "hid_err_only": hid_err_only,
        "passed": True,
    }


def _self_test_3_cosine_o6_monotone_and_audit() -> dict[str, Any]:
    """Verify Warmup+Cosine LR + `ChunkedVocabO6Optimizer` drives KL down monotonically,
    0 skips, exact 4.0 B/param, 0 AdamW groups, weakref GC-clean, ambient-autocast invariant!"""
    teacher, student, uq, lam = _make_tiny_teacher_and_student(seed=7501, use_clos3=False)
    train_b = _make_doc_batches(16, 2, 12, int(teacher.cfg.vocab_size), seed=7502, start_doc_id=0)
    val_b = _make_doc_batches(4, 2, 12, int(teacher.cfg.vocab_size), seed=7503, start_doc_id=500)

    fake_sentinel = {"caller_owned": True}
    student.macro_blocks[0].deltas[0].mixer.__dict__["_v70_mk_hooks"] = fake_sentinel
    try:
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            res = run_kl005_healing_engine(
                teacher, student, uq, lam, train_b, val_b,
                cfg=HealingEngineConfig(
                    steps=10, grad_accum_steps=2, warmup_steps=2, lr_max=6.0e-4, lr_min_ratio=0.05,
                    kl_weight=1.0, ce_weight=0.05, hidden_distill_weight=0.5,
                    target_val_kl=None, eval_every=2, checkpoint_every=0,
                    restore_best_val_kl=False,
                ),
                use_megakernel=False,
            )
        assert student.macro_blocks[0].deltas[0].mixer.__dict__.get("_v70_mk_hooks") is fake_sentinel, (
            "Caller-owned _v70_mk_hooks was unexpectedly mutated/stripped!"
        )
    finally:
        student.macro_blocks[0].deltas[0].mixer.__dict__.pop("_v70_mk_hooks", None)

    assert res.committed_updates == 10
    assert res.scaler_overflow_skips == 0 and res.o6_guard_skips == 0
    assert res.optimizer_audit["adamw_groups"] == 0
    assert abs(float(res.optimizer_audit["bytes_per_allocated_param"]) - 4.0) <= 1.0e-9
    assert res.optimizer_audit["optimizer_gc_released"] is True
    assert res.teacher_zero_grad_verified is True
    assert res.all_finite is True

    kl_seq = [float(row["teacher_student_kl_mean"]) for row in res.trajectory]
    assert len(kl_seq) == 6
    for i in range(1, len(kl_seq)):
        assert kl_seq[i] < kl_seq[i - 1], f"KL not strictly monotone decreasing: {kl_seq}"

    json_str = json.dumps(res.to_json_dict(), allow_nan=False)
    assert len(json_str) > 100
    return {
        "kl_trajectory": kl_seq,
        "bytes_per_param": res.optimizer_audit["bytes_per_allocated_param"],
        "adamw_groups": res.optimizer_audit["adamw_groups"],
        "optimizer_gc_released": res.optimizer_audit["optimizer_gc_released"],
        "passed": True,
    }


def _self_test_4_early_stop_and_best_restore() -> dict[str, Any]:
    """Verify `target_val_kl` early-stop + atomic best-val-KL checkpointing & restoration!"""
    teacher, base_student, uq, lam = _make_tiny_teacher_and_student(seed=7601, tie_word_embeddings=True)
    snap0 = _snapshot_unique_params_cpu(base_student)
    train_b = _make_doc_batches(16, 2, 12, int(teacher.cfg.vocab_size), seed=7602, start_doc_id=0)
    val_b = _make_doc_batches(4, 2, 12, int(teacher.cfg.vocab_size), seed=7603, start_doc_id=500)

    ev0 = evaluate_student_vs_teacher_with_ngram(teacher, base_student, val_b, uq=uq, lam_width=lam)
    init_kl = float(ev0["teacher_student_kl_mean"])
    target_kl = init_kl * 0.85

    with tempfile.TemporaryDirectory(prefix="chord_v70_heal_test_") as tmp_dir:
        s_early = mb70.ChordV70Model(base_student.cfg)
        _restore_unique_params_from_cpu(s_early, snap0)
        res_early = run_kl005_healing_engine(
            teacher, s_early, uq, lam, train_b, val_b,
            cfg=HealingEngineConfig(
                steps=16, grad_accum_steps=2, warmup_steps=1, lr_max=8.0e-4,
                kl_weight=1.0, ce_weight=0.05, hidden_distill_weight=0.5,
                target_val_kl=target_kl, eval_every=2, checkpoint_every=4,
                checkpoint_dir=tmp_dir, restore_best_val_kl=True,
            ),
            use_megakernel=False,
        )
        assert res_early.target_val_kl_reached is True, f"Failed to reach target_kl={target_kl:.4f}; best={res_early.best_val_kl:.4f}"
        assert res_early.stopped_early is True, f"Expected early stop < 16 steps, ran {res_early.attempted_steps}"
        assert res_early.steps_to_target_kl is not None and 0 < res_early.steps_to_target_kl < 16
        assert res_early.tokens_to_target_kl == res_early.steps_to_target_kl * 2 * 2 * 12
        assert res_early.best_checkpoint_path is not None and Path(res_early.best_checkpoint_path).exists()
        assert float(res_early.final_eval["teacher_student_kl_mean"]) <= target_kl
        assert s_early.lm_head.weight is s_early.embed_tokens.weight, "Tied weight pointer identity broken!"

        # Part B: Improve on steps 1-2, then deliberately overshoot on steps 3-5 so restoration MUST
        # reload a non-zero intermediate checkpoint (`0 < best_val_kl_step < attempted_steps`) including N-Gram buffers!
        s_restore = mb70.ChordV70Model(base_student.cfg)
        _restore_unique_params_from_cpu(s_restore, snap0)

        def _degrade_after_step2(step_idx: int, opt_obj: Any) -> None:
            if step_idx >= 3:
                for g in opt_obj.param_groups:
                    g["lr"] = 0.25

        res_restore = run_kl005_healing_engine(
            teacher, s_restore, uq, lam, train_b, val_b,
            cfg=HealingEngineConfig(
                steps=5, grad_accum_steps=2, warmup_steps=0, lr_max=8.0e-4, lr_min_ratio=1.0,
                kl_weight=1.0, ce_weight=0.0, hidden_distill_weight=0.25,
                enable_ngram_residual=True, ngram_rank=8, ngram_buckets=128, ngram_refresh_every=1,
                target_val_kl=None, eval_every=1, checkpoint_every=0,
                checkpoint_dir=str(Path(tmp_dir) / "restore_test"), restore_best_val_kl=True,
            ),
            use_megakernel=False,
            _step_grad_hook=_degrade_after_step2,
        )
        assert 0 < res_restore.best_val_kl_step < res_restore.attempted_steps, (
            f"Expected non-zero intermediate best step, got best_step={res_restore.best_val_kl_step}, attempted={res_restore.attempted_steps}"
        )
        assert res_restore.best_val_kl_restored is True
        assert res_restore.best_val_kl < init_kl
        re_ev = evaluate_student_vs_teacher_with_ngram(
            teacher, s_restore, val_b, uq=uq, lam_width=lam, ngram_residual=res_restore.ngram_residual
        )
        assert abs(float(re_ev["teacher_student_kl_mean"]) - res_restore.best_val_kl) <= 1.0e-6
        assert s_restore.lm_head.weight is s_restore.embed_tokens.weight, "Tied weight pointer identity broken on restore!"

    return {
        "init_kl": init_kl,
        "target_kl": target_kl,
        "steps_to_target_kl": res_early.steps_to_target_kl,
        "tokens_to_target_kl": res_early.tokens_to_target_kl,
        "restore_best_step": res_restore.best_val_kl_step,
        "restore_best_kl": res_restore.best_val_kl,
        "passed": True,
    }


def _self_test_5_ngram_residual_lowers_kl() -> dict[str, Any]:
    """Verify zero-optimizer-state `LowRankHashedNGramResidual` (`Chord.V72`) strictly lowers
    held-out KL on recurring n-gram patterns while preserving 4.0 B/param and doc boundaries!"""
    vocab_size = 48
    teacher, base_student, uq, lam = _make_tiny_teacher_and_student(
        d_t=32, d_s=16, ffn_t=64, ffn_s=32, vocab_size=vocab_size, n_macros=1, seed=7701
    )
    motifs = [
        [3, 11, 27, 5, 19, 41],
        [7, 14, 29, 8, 22, 37],
        [2, 17, 33, 9, 25, 44],
        [4, 13, 31, 6, 21, 39],
    ]

    def _make_motif_batches(n_b: int, start_doc: int, seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        rng = random.Random(seed)
        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        did = start_doc
        for _ in range(n_b):
            toks_b = []
            docs_b = []
            for _row in range(2):
                seq: list[int] = []
                dseq: list[int] = []
                while len(seq) < 24:
                    m = motifs[rng.randrange(len(motifs))]
                    take = min(len(m), 24 - len(seq))
                    seq.extend(m[:take])
                    dseq.extend([did] * take)
                did += 1
                toks_b.append(seq)
                docs_b.append(dseq)
            batches.append((torch.tensor(toks_b, dtype=torch.long), torch.tensor(docs_b, dtype=torch.long)))
        return batches

    train_b = _make_motif_batches(12, start_doc=0, seed=7702)
    val_b = _make_motif_batches(6, start_doc=1000, seed=7703)

    b_inp = torch.tensor([[3, 11, 27, 5, 19, 41]], dtype=torch.long)
    b_doc = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)
    _bkt, vmask = compute_doc_safe_ngram_buckets(b_inp, b_doc, order=3, num_buckets=256)
    assert vmask.tolist() == [[False, False, False, False, True, True]], f"Unexpected doc mask: {vmask.tolist()}"

    snap0 = _snapshot_unique_params_cpu(base_student)
    s_base = mb70.ChordV70Model(base_student.cfg)
    s_ng = mb70.ChordV70Model(base_student.cfg)
    _restore_unique_params_from_cpu(s_base, snap0)
    _restore_unique_params_from_cpu(s_ng, snap0)

    common_kw = dict(
        steps=8,
        grad_accum_steps=2,
        warmup_steps=1,
        lr_max=6.0e-4,
        kl_weight=1.0,
        ce_weight=0.0,
        hidden_distill_weight=0.25,
        target_val_kl=None,
        eval_every=4,
        checkpoint_every=0,
        restore_best_val_kl=False,
    )
    res_base = run_kl005_healing_engine(
        teacher, s_base, uq, lam, train_b, val_b,
        cfg=HealingEngineConfig(**common_kw, enable_ngram_residual=False),
        use_megakernel=False,
    )
    res_ng = run_kl005_healing_engine(
        teacher, s_ng, uq, lam, train_b, val_b,
        cfg=HealingEngineConfig(
            **common_kw,
            enable_ngram_residual=True,
            ngram_rank=12,
            ngram_buckets=512,
            ngram_order=3,
            ngram_shrinkage=0.1,
            ngram_dropout=0.1,
            ngram_refresh_every=2,
        ),
        use_megakernel=False,
    )
    assert res_ng.ngram_residual is not None and res_ng.ngram_diagnostics is not None
    assert res_ng.ngram_diagnostics["trainable_parameters"] == 0
    assert res_ng.ngram_diagnostics["basis_ortho_err"] < 1.0e-12
    assert res_ng.ngram_diagnostics["num_refreshes"] >= 4
    assert res_ng.ngram_diagnostics["populated_buckets"] > 0
    assert abs(float(res_ng.optimizer_audit["bytes_per_allocated_param"]) - 4.0) <= 1.0e-9
    assert res_ng.optimizer_audit["adamw_groups"] == 0

    kl_base = float(res_base.final_eval["teacher_student_kl_mean"])
    kl_ng = float(res_ng.final_eval["teacher_student_kl_mean"])
    ev_ng_ablated = evaluate_student_vs_teacher_with_ngram(
        teacher, s_ng, val_b, uq=uq, lam_width=lam, ngram_residual=None
    )
    kl_ng_ablated = float(ev_ng_ablated["teacher_student_kl_mean"])
    assert kl_ng < kl_base, f"Expected N-Gram residual KL ({kl_ng:.5f}) < baseline ({kl_base:.5f})"
    assert kl_ng < kl_ng_ablated, f"Expected N-Gram table KL ({kl_ng:.5f}) < ablated backbone ({kl_ng_ablated:.5f})"
    return {
        "kl_baseline": kl_base,
        "kl_with_ngram": kl_ng,
        "kl_ngram_ablated": kl_ng_ablated,
        "basis_ortho_err": res_ng.ngram_diagnostics["basis_ortho_err"],
        "populated_buckets": res_ng.ngram_diagnostics["populated_buckets"],
        "passed": True,
    }


def _self_test_6_validation_and_stream_disjointness() -> dict[str, Any]:
    """Verify fail-closed config validation, streaming doc-exclusion hashing, and exception hook cleanup."""
    bad_configs = [
        {"steps": True},
        {"grad_accum_steps": 0},
        {"lr_max": float("nan")},
        {"guard_gamma": 1.0},
        {"kl_weight": 0.0, "ce_weight": 0.0, "hidden_distill_weight": 0.0},
        {"hidden_distill_decay": "exponential"},
        {"heal_corpus": "invalid_corpus"},
        {"ngram_order": 1},
        {"ngram_dropout": 1.0},
        {"amp_dtype": "int8"},
        {"fp16_init_scale": 0.0},
        {"fp16_init_scale": 0.5, "fp16_min_scale": 1.0},
        {"fp16_max_consecutive_skips": -1},
        {"o6_no_host_sync": 1},
        {"o6_ns_cadence": 0},
        {"o6_ns_cadence": True},
        {"o6_fp32_ns": 1},
        {"o6_fp32_ns": "true"},
        {"o6_bf16_ns": 1},
        {"o6_ns_iters": 0},
        {"o6_ns_iters": True},
        {"bf16_lm_head_kl": 1},
        {"bf16_lm_head_kl": True, "freeze_vocab_in_healing": False},
        {"bf16_lm_head_kl": True, "freeze_vocab_in_healing": True, "fp16_vocab_weights": True},
        {"bf16_teacher_train": 1},
    ]
    for kwargs in bad_configs:
        raised = False
        try:
            HealingEngineConfig(**kwargs).validate()  # type: ignore[arg-type]
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid config {kwargs!r}"

    class _ToyTok:
        eos_token_id = 99

        def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
            return {"input_ids": [1 + (ord(ch) % 40) for ch in text]}

    val_art = "SECRET_VALIDATION_ARTICLE_ALPHA_BETA_GAMMA"
    train_arts = [
        val_art,
        "   SECRET_VALIDATION_ARTICLE_ALPHA_BETA_GAMMA   ",
        "train_article_one_with_enough_chars_to_pack",
        "train_article_two_with_enough_chars_to_pack",
    ]
    excl = compute_corpus_exclusion_hashes([val_art])
    batches = list(
        _stream_packed_batches_from_articles(
            lambda _ep: iter(train_arts),
            _ToyTok(),
            seq_len=16,
            batch_size=1,
            max_batches=6,
            excluded_hashes=excl,
        )
    )
    assert len(batches) == 6
    val_toks = _tokenize_article_ids(_ToyTok(), val_art, 99)
    all_toks = [int(t) for inp, _ in batches for t in inp.reshape(-1).tolist()]
    all_docs = [int(d) for _, doc in batches for d in doc.reshape(-1).tolist()]
    for i in range(len(all_toks) - len(val_toks) + 1):
        assert all_toks[i : i + len(val_toks)] != val_toks, "Excluded validation article leaked into stream!"
    assert all(all_docs[i] <= all_docs[i + 1] for i in range(len(all_docs) - 1)), "doc_ids regressed across epochs!"
    assert max(all_docs) >= 2

    teacher, student, uq, lam = _make_tiny_teacher_and_student(seed=7801)
    val_b = _make_doc_batches(1, 1, 8, int(teacher.cfg.vocab_size), seed=7802)

    def _failing_iter() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        yield _make_doc_batches(1, 1, 8, int(teacher.cfg.vocab_size), seed=7803)[0]

    exc_caught = False
    try:
        run_kl005_healing_engine(
            teacher, student, uq, lam, _failing_iter(), val_b,
            cfg=HealingEngineConfig(steps=2, grad_accum_steps=2, target_val_kl=None, eval_every=1, checkpoint_every=0),
            use_megakernel=False,
        )
    except RuntimeError:
        exc_caught = True
    assert exc_caught, "Expected RuntimeError on mid-window stream exhaustion"
    for blk in (*teacher.macro_blocks, *student.macro_blocks):
        assert len(blk._forward_hooks) == 0, "Leaked forward hook after mid-step exception!"

    return {
        "bad_configs_rejected": len(bad_configs),
        "stream_batches_checked": len(batches),
        "max_stream_doc_id": max(all_docs),
        "exception_hook_cleanup_ok": True,
        "passed": True,
    }


def _self_test_7_fp16_mixed_precision_and_scaler_backoff() -> dict[str, Any]:
    """Verify `#535` FP16 mixed-precision contracts on CPU/simulated-CUDA:
      1. Default `fp16_init_scale=512.0`, CUDA `"auto"` -> `(float16, fp16_vocab=True)`, CPU `"auto"` -> `(None, False)`.
      2. Multi-microbatch scaled (`512.0`) grad-accum parity (`accum=4, bs=1` vs `accum=1, bs=4`).
      3. Bounded dynamic scaler backoff recovery (Step-1 overflow -> `512->256`, 0 weight corruption, clean Step 2),
         plus fail-closed collapse (`< min_scale`) and `> max_consecutive_skips` rejection.
      4. Native FP16 vocab weights (`embed_tokens` + `lm_head`, BOTH untied & tied!) + FP32 core mixed
         step through `ChunkedVocabO6Optimizer` (`4.0 B/param`, `0` AdamW groups, KL drops, lossless exit restore!).
    """
    # 1. Default precision & scaler config checks
    default_cfg = HealingEngineConfig()
    assert default_cfg.fp16_init_scale == 512.0
    assert default_cfg.fp16_growth_interval == 200
    assert default_cfg.fp16_min_scale == 1.0
    assert default_cfg.fp16_max_consecutive_skips == 8
    assert resolve_amp_and_vocab_precision("auto", None, torch.device("cuda", 0)) == (torch.float16, True)
    assert resolve_amp_and_vocab_precision("auto", None, torch.device("cpu")) == (None, False)

    # 2. Multi-microbatch scaled grad-accum parity (`fp16_init_scale=512.0`, native FP16 vocab + FP32 core)
    teacher, base_student, uq, lam = _make_tiny_teacher_and_student(seed=7901, tie_word_embeddings=False)
    micro_b = _make_doc_batches(4, 1, 12, int(teacher.cfg.vocab_size), seed=7902)
    full_b = (torch.cat([x for x, _ in micro_b], dim=0), torch.cat([d for _, d in micro_b], dim=0))
    val_b = _make_doc_batches(3, 2, 12, int(teacher.cfg.vocab_size), seed=7903, start_doc_id=300)
    snap0 = _snapshot_unique_params_cpu(base_student)

    s_acc = mb70.ChordV70Model(base_student.cfg)
    s_ful = mb70.ChordV70Model(base_student.cfg)
    _restore_unique_params_from_cpu(s_acc, snap0)
    _restore_unique_params_from_cpu(s_ful, snap0)

    r_acc = run_kl005_healing_engine(
        teacher, s_acc, uq, lam, micro_b, val_b,
        cfg=HealingEngineConfig(
            steps=1, grad_accum_steps=4, warmup_steps=0, lr_max=1.5e-3,
            kl_weight=1.0, ce_weight=0.1, hidden_distill_weight=0.5,
            fp16_vocab_weights=True, keep_fp16_vocab_on_exit=True,
            fp16_init_scale=512.0, target_val_kl=None, eval_every=1,
            checkpoint_every=0, kl_chunk_tokens=5, restore_best_val_kl=False,
        ),
        use_megakernel=False,
    )
    r_ful = run_kl005_healing_engine(
        teacher, s_ful, uq, lam, [full_b], val_b,
        cfg=HealingEngineConfig(
            steps=1, grad_accum_steps=1, warmup_steps=0, lr_max=1.5e-3,
            kl_weight=1.0, ce_weight=0.1, hidden_distill_weight=0.5,
            fp16_vocab_weights=True, keep_fp16_vocab_on_exit=True,
            fp16_init_scale=512.0, target_val_kl=None, eval_every=1,
            checkpoint_every=0, kl_chunk_tokens=5, restore_best_val_kl=False,
        ),
        use_megakernel=False,
    )
    assert s_acc.embed_tokens.weight.dtype == torch.float16
    assert s_acc.lm_head.weight.dtype == torch.float16
    assert next(s_acc.macro_blocks[0].parameters()).dtype == torch.float32
    assert r_acc.precision_audit["fp16_vocab_weights_active"] is True
    assert r_acc.precision_audit["loss_scaler"]["init_scale"] == 512.0
    assert abs(float(r_acc.optimizer_audit["bytes_per_allocated_param"]) - 4.0) <= 1.0e-9
    assert r_acc.optimizer_audit["adamw_groups"] == 0
    scaled_param_diff = max(
        float((p1.detach().float() - p2.detach().float()).abs().max().item())
        for p1, p2 in zip(s_acc.parameters(), s_ful.parameters())
    )
    # FP16 vocab grads accumulate 4 microbatches with 1-ULP FP16 rounding (~1e-3), FP32 core < 1e-5
    assert scaled_param_diff < 5.0e-3, f"FP16-vocab scaled grad-accum parity drifted: {scaled_param_diff:.3e}"

    # 3. Bounded dynamic scaler backoff recovery (0 weight corruption on Step-1 overflow -> clean Step 2!)
    s_bo = mb70.ChordV70Model(base_student.cfg)
    _restore_unique_params_from_cpu(s_bo, snap0)
    pre_step1_fp16_snap: dict[str, torch.Tensor] = {}

    def _inject_step1_overflow(step_idx: int, opt_obj: Any) -> None:
        if step_idx == 1:
            # Record exact weights right before Step-1 overflow skip
            pre_step1_fp16_snap.update(_snapshot_unique_params_cpu(s_bo))
            p_vocab = opt_obj.vocab_groups[0]["params"][0]
            assert p_vocab.grad is not None
            p_vocab.grad[0, 0] = float("inf")
        elif step_idx == 2:
            # Verify Step-1 overflow caused ZERO weight modification!
            for name, p in s_bo.named_parameters():
                if name in pre_step1_fp16_snap:
                    assert torch.equal(p.detach().cpu(), pre_step1_fp16_snap[name]), (
                        f"Scaler overflow skip corrupted parameter {name}!"
                    )

    r_bo = run_kl005_healing_engine(
        teacher, s_bo, uq, lam, micro_b, val_b,
        cfg=HealingEngineConfig(
            steps=3, grad_accum_steps=2, warmup_steps=1, lr_max=6.0e-4,
            kl_weight=1.0, ce_weight=0.05, hidden_distill_weight=0.5,
            fp16_vocab_weights=True, keep_fp16_vocab_on_exit=False,
            fp16_init_scale=512.0, fp16_min_scale=1.0, fp16_max_consecutive_skips=8,
            target_val_kl=None, eval_every=1, checkpoint_every=0,
            fail_on_skip=True, restore_best_val_kl=False,
        ),
        use_megakernel=False,
        _step_grad_hook=_inject_step1_overflow,
    )
    assert r_bo.scaler_overflow_skips == 1
    assert r_bo.o6_guard_skips == 0
    assert r_bo.committed_updates == 2
    assert r_bo.precision_audit["loss_scaler"]["final_scale"] == 256.0
    assert len(r_bo.precision_audit["loss_scaler"]["skip_events"]) == 1
    # Lossless promotion back to FP32 on exit (`keep_fp16_vocab_on_exit=False`)
    assert s_bo.embed_tokens.weight.dtype == torch.float32
    assert s_bo.lm_head.weight.dtype == torch.float32
    assert float(r_bo.final_eval["teacher_student_kl_mean"]) < float(r_bo.initial_eval["teacher_student_kl_mean"])
    # Verify plain `student(x)` works without autocast after exit restore!
    with torch.no_grad():
        logits_check = s_bo(val_b[0][0], doc_ids=val_b[0][1])
        assert bool(torch.isfinite(logits_check).all().item())

    # 3b. Fail-closed checks: scale collapse below `min_scale` AND consecutive skips > `max_consecutive_skips`
    sc_collapse = DynamicFP16LossScaler(init_scale=2.0, min_scale=1.0, max_consecutive_skips=8)
    assert sc_collapse.record_overflow_backoff(1) == 1.0
    collapse_raised = False
    try:
        sc_collapse.record_overflow_backoff(2)
    except RuntimeError:
        collapse_raised = True
    assert collapse_raised, "Expected RuntimeError when scale collapses below min_scale"

    sc_consec = DynamicFP16LossScaler(init_scale=512.0, min_scale=1.0, max_consecutive_skips=2)
    sc_consec.record_overflow_backoff(1)
    sc_consec.record_overflow_backoff(2)
    consec_raised = False
    try:
        sc_consec.record_overflow_backoff(3)
    except RuntimeError:
        consec_raised = True
    assert consec_raised, "Expected RuntimeError when consecutive skips exceed max_consecutive_skips"

    # 4. Tied-embedding native FP16 vocab + FP32 core mixed step (verifies pointer identity preserved!)
    t_tied, s_tied, uq_t, lam_t = _make_tiny_teacher_and_student(seed=7904, tie_word_embeddings=True)
    r_tied = run_kl005_healing_engine(
        t_tied, s_tied, uq_t, lam_t, micro_b, val_b,
        cfg=HealingEngineConfig(
            steps=2, grad_accum_steps=2, warmup_steps=0, lr_max=6.0e-4,
            kl_weight=1.0, ce_weight=0.05, hidden_distill_weight=0.5,
            fp16_vocab_weights=True, keep_fp16_vocab_on_exit=True,
            fp16_init_scale=512.0, target_val_kl=None, eval_every=2,
            checkpoint_every=0, restore_best_val_kl=False,
        ),
        use_megakernel=False,
    )
    assert s_tied.lm_head.weight is s_tied.embed_tokens.weight, "Tied FP16 vocab broke weight sharing!"
    assert s_tied.embed_tokens.weight.dtype == torch.float16
    assert abs(float(r_tied.optimizer_audit["bytes_per_allocated_param"]) - 4.0) <= 1.0e-9
    assert float(r_tied.final_eval["teacher_student_kl_mean"]) < float(r_tied.initial_eval["teacher_student_kl_mean"])

    return {
        "fp16_vocab_scaled_param_diff": scaled_param_diff,
        "backoff_skips": r_bo.scaler_overflow_skips,
        "backoff_final_scale": r_bo.precision_audit["loss_scaler"]["final_scale"],
        "backoff_kl_before": float(r_bo.initial_eval["teacher_student_kl_mean"]),
        "backoff_kl_after": float(r_bo.final_eval["teacher_student_kl_mean"]),
        "tied_fp16_kl_before": float(r_tied.initial_eval["teacher_student_kl_mean"]),
        "tied_fp16_kl_after": float(r_tied.final_eval["teacher_student_kl_mean"]),
        "passed": True,
    }


def _self_test_8_round2_b1_to_b8_and_freeze_vocab() -> dict[str, Any]:
    """Dedicated Round-2 regression suite covering EVERY `#547` finding (`B1`–`B8`), `#544`
    pure-forward-KL defaults, and `#549` `freeze_vocab_in_healing`."""
    from collections import UserDict
    from types import ModuleType, SimpleNamespace

    # --- B1: HuggingFace `BatchEncoding` (`UserDict`/`Mapping`) & attribute/tensor tokenizers ---
    class _FakeBatchEncoding(UserDict):
        pass

    class _HFStyleTok:
        eos_token_id = 99

        def __call__(self, text: str, add_special_tokens: bool = False) -> Any:
            return _FakeBatchEncoding({"input_ids": [2 + (ord(c) % 30) for c in text]})

    tok_ids = _tokenize_article_ids(_HFStyleTok(), "Hello world", eos_id=99)
    assert tok_ids[-1] == 99 and len(tok_ids) == len("Hello world") + 1
    ns_ids = _tokenize_article_ids(
        lambda t, add_special_tokens=False: SimpleNamespace(input_ids=torch.tensor([[5, 6, 7]])),
        "abc",
        eos_id=99,
    )
    assert ns_ids == [5, 6, 7, 99]

    # --- B2 + #544 defaults + #549 `freeze_vocab_in_healing` VRAM budget & live CPU run ---
    d_cfg = HealingEngineConfig()
    assert d_cfg.ce_weight == 0.0
    assert d_cfg.weight_decay == 0.0
    assert d_cfg.max_rect_group_params == 2
    assert d_cfg.vocab_chunk_size == 4096
    assert d_cfg.kl_chunk_tokens == 32
    assert d_cfg.freeze_vocab_in_healing is False

    # Exact meta-device T4 (14.56 GiB) VRAM simulation for Qwen3.5-0.8B -> Point B (896/3072) & Point C (768/2688)
    t4_bytes = int(14.56 * (1024**3))
    with torch.device("meta"):
        t_meta = mb70.QwenHybridTeacher(mb70.qwen35_0p8b_config())
        cfg_b = mb70.ChordV70Config(
            vocab_size=248320, hidden_size=896, ffn_size=3072, n_macro_blocks=6,
            delta_per_macro=3, delta_num_k_heads=16, delta_num_v_heads=16,
            delta_head_k_dim=128, delta_head_v_dim=128,
            attn_num_q_heads=8, attn_num_kv_heads=2, attn_head_dim=256,
            use_clos3=False, clos_b=None, tie_word_embeddings=False,
        )
        cfg_c = mb70.ChordV70Config(
            vocab_size=248320, hidden_size=768, ffn_size=2688, n_macro_blocks=6,
            delta_per_macro=3, delta_num_k_heads=16, delta_num_v_heads=16,
            delta_head_k_dim=128, delta_head_v_dim=128,
            attn_num_q_heads=8, attn_num_kv_heads=2, attn_head_dim=256,
            use_clos3=False, clos_b=None, tie_word_embeddings=False,
        )
        sb_fp16v = mb70.ChordV70Model(cfg_b)
        sb_fp16v.embed_tokens.weight = nn.Parameter(torch.empty_like(sb_fp16v.embed_tokens.weight, dtype=torch.float16))
        sb_fp16v.lm_head.weight = nn.Parameter(torch.empty_like(sb_fp16v.lm_head.weight, dtype=torch.float16))
        sc_fp32 = mb70.ChordV70Model(cfg_c)
        sc_fp16v = mb70.ChordV70Model(cfg_c)
        sc_fp16v.embed_tokens.weight = nn.Parameter(torch.empty_like(sc_fp16v.embed_tokens.weight, dtype=torch.float16))
        sc_fp16v.lm_head.weight = nn.Parameter(torch.empty_like(sc_fp16v.lm_head.weight, dtype=torch.float16))

    # Point B FP16-vocab with rect=4 must FAIL CLOSED on 14.56 GiB T4 (~14.78 GiB)
    b_rej = False
    try:
        check_healing_engine_cuda_vram_budget(
            t_meta, sb_fp16v, max_microbatch_tokens=128,
            cfg=HealingEngineConfig(max_rect_group_params=4, vocab_chunk_size=16384),
            device=torch.device("cpu"), megakernel_active_runtime=True,
            amp_dtype=torch.float16, _total_vram_override=t4_bytes,
        )
    except ValueError:
        b_rej = True
    assert b_rej, "Expected Point B (896/3072, rect=4, unfrozen vocab) to fail T4 14.56 GiB VRAM guard!"

    # Point C FP32 with rect=4 must FAIL CLOSED on 14.56 GiB T4 (~14.06 GiB)
    c32_rej = False
    try:
        check_healing_engine_cuda_vram_budget(
            t_meta, sc_fp32, max_microbatch_tokens=128,
            cfg=HealingEngineConfig(max_rect_group_params=4, vocab_chunk_size=16384),
            device=torch.device("cpu"), megakernel_active_runtime=True,
            amp_dtype=None, _total_vram_override=t4_bytes,
        )
    except ValueError:
        c32_rej = True
    assert c32_rej, "Expected Point C FP32 (768/2688, rect=4) to fail T4 14.56 GiB VRAM guard!"

    # Point C FP16-vocab with default rect=2 must PASS comfortably (~12.26 GiB <= 13.69 GiB)
    c16_rep = check_healing_engine_cuda_vram_budget(
        t_meta, sc_fp16v, max_microbatch_tokens=128,
        cfg=HealingEngineConfig(max_rect_group_params=2, vocab_chunk_size=4096),
        device=torch.device("cpu"), megakernel_active_runtime=True,
        amp_dtype=torch.float16, _total_vram_override=t4_bytes,
    )
    assert c16_rep["fits_budget"] is True

    # Point B FP16-vocab with `freeze_vocab_in_healing=True` + rect=2 must PASS comfortably (~11.74 GiB!)
    sb_fp16v.embed_tokens.weight.requires_grad_(False)
    sb_fp16v.lm_head.weight.requires_grad_(False)
    b_frz_rep = check_healing_engine_cuda_vram_budget(
        t_meta, sb_fp16v, max_microbatch_tokens=128,
        cfg=HealingEngineConfig(max_rect_group_params=2, vocab_chunk_size=4096, freeze_vocab_in_healing=True),
        device=torch.device("cpu"), megakernel_active_runtime=True,
        amp_dtype=torch.float16, _total_vram_override=t4_bytes,
    )
    assert b_frz_rep["fits_budget"] is True

    # Live CPU test of `#549` `freeze_vocab_in_healing=True`
    teacher, s_frz, uq, lam = _make_tiny_teacher_and_student(seed=8001, tie_word_embeddings=False)
    train_b = _make_doc_batches(6, 2, 12, int(teacher.cfg.vocab_size), seed=8002)
    val_b = _make_doc_batches(3, 2, 12, int(teacher.cfg.vocab_size), seed=8003, start_doc_id=400)
    emb_before = s_frz.embed_tokens.weight.detach().clone()
    head_before = s_frz.lm_head.weight.detach().clone()
    res_frz = run_kl005_healing_engine(
        teacher, s_frz, uq, lam, train_b, val_b,
        cfg=HealingEngineConfig(
            steps=4, grad_accum_steps=2, warmup_steps=1, lr_max=8.0e-4,
            freeze_vocab_in_healing=True, target_val_kl=None, eval_every=2,
            checkpoint_every=0, restore_best_val_kl=False,
        ),
        use_megakernel=False,
    )
    assert torch.equal(s_frz.embed_tokens.weight.detach(), emb_before), "Frozen embed_tokens mutated!"
    assert torch.equal(s_frz.lm_head.weight.detach(), head_before), "Frozen lm_head mutated!"
    assert s_frz.embed_tokens.weight.requires_grad is True and s_frz.lm_head.weight.requires_grad is True
    assert abs(float(res_frz.optimizer_audit["bytes_per_allocated_param"]) - 4.0) <= 1.0e-9
    assert float(res_frz.final_eval["teacher_student_kl_mean"]) < float(res_frz.initial_eval["teacher_student_kl_mean"])

    # --- B3: Atomic two-phase vocab cast & exact bit-identical FP32 pre-Step-1 rollback ---
    _, s_b3, _, _ = _make_tiny_teacher_and_student(seed=8010, tie_word_embeddings=False)
    with torch.no_grad():
        s_b3.embed_tokens.weight.fill_(1.0 + 1.0e-6)
        s_b3.lm_head.weight.fill_(1.0 + 2.0e-6)
        s_b3.lm_head.weight[0, 0] = 70000.0  # > FP16 max!
    emb_b3_orig = s_b3.embed_tokens.weight.detach().clone()
    cast_failed = False
    try:
        _cast_student_vocab_weights_inplace(s_b3, torch.float16)
    except ValueError:
        cast_failed = True
    assert cast_failed and s_b3.embed_tokens.weight.dtype == torch.float32
    assert torch.equal(s_b3.embed_tokens.weight.detach(), emb_b3_orig), "Partial FP16 cast mutated embed_tokens!"

    # Pre-Step-1 abort must restore EXACT bit-identical original FP32 mantissa bits!
    with torch.no_grad():
        s_b3.lm_head.weight[0, 0] = 1.0 + 3.0e-6
    head_b3_orig = s_b3.lm_head.weight.detach().clone()

    def _abort_step1_iter() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        yield train_b[0]

    abort_caught = False
    try:
        run_kl005_healing_engine(
            teacher, s_b3, uq, lam, _abort_step1_iter(), val_b,
            cfg=HealingEngineConfig(
                steps=2, grad_accum_steps=2, fp16_vocab_weights=True,
                target_val_kl=None, eval_every=1, checkpoint_every=0,
            ),
            use_megakernel=False,
        )
    except RuntimeError:
        abort_caught = True
    assert abort_caught
    assert s_b3.embed_tokens.weight.dtype == torch.float32 and s_b3.lm_head.weight.dtype == torch.float32
    assert torch.equal(s_b3.embed_tokens.weight.detach(), emb_b3_orig), "Pre-Step-1 rollback lost FP32 mantissa bits!"
    assert torch.equal(s_b3.lm_head.weight.detach(), head_b3_orig), "Pre-Step-1 rollback lost lm_head FP32 bits!"
    assert all(p.grad is None for p in s_b3.parameters())

    # --- B4 + B5: Zero skipped-step N-Gram contamination + Exact 0%-staleness Gauss-Seidel parity ---
    t_ng, s_ng, uq_ng, lam_ng = _make_tiny_teacher_and_student(seed=8020, d_t=32, d_s=16, ffn_t=64, ffn_s=32, n_macros=1)
    ng_seen_step2_cnt = [-1.0]

    def _inject_overflow_b4(step_idx: int, opt_obj: Any) -> None:
        if step_idx == 1:
            p0 = opt_obj.vocab_groups[0]["params"][0]
            assert p0.grad is not None
            p0.grad[0, 0] = float("inf")

    r_b4 = run_kl005_healing_engine(
        t_ng, s_ng, uq_ng, lam_ng, train_b[:2], val_b,
        cfg=HealingEngineConfig(
            steps=2, grad_accum_steps=1, warmup_steps=0, lr_max=6.0e-4,
            fp16_vocab_weights=True, fp16_init_scale=512.0,
            enable_ngram_residual=True, ngram_rank=8, ngram_buckets=128, ngram_refresh_every=1,
            target_val_kl=None, eval_every=1, checkpoint_every=0, restore_best_val_kl=False,
        ),
        use_megakernel=False,
        _step_grad_hook=_inject_overflow_b4,
    )
    assert r_b4.scaler_overflow_skips == 1 and r_b4.committed_updates == 1
    assert r_b4.ngram_residual is not None and r_b4.ngram_diagnostics is not None
    assert r_b4.ngram_diagnostics["last_refresh_mode"] == "exact_post_update_gauss_seidel"
    assert r_b4.ngram_diagnostics["num_refreshes"] == 1
    # Only Step 2's valid 3-gram tokens (NOT Step 1's skipped batch!) may be credited!
    _b2, m2 = compute_doc_safe_ngram_buckets(train_b[1][0], train_b[1][1], order=3, num_buckets=128)
    expected_step2_tok = int(m2.sum().item())
    actual_ng_tok = int(round(float(r_b4.ngram_residual.total_counts.sum().item())))
    assert actual_ng_tok == expected_step2_tok, (
        f"B4 skipped-step contamination: expected {expected_step2_tok} tokens, got {actual_ng_tok}"
    )
    # Direct staging discard verification
    r_b4.ngram_residual.begin_step_staging()
    r_b4.ngram_residual.stage_kl_gradient_from_prob_diff(
        _b2.reshape(-1), m2.reshape(-1), torch.ones((_b2.numel(), int(t_ng.cfg.vocab_size))), s_ng.lm_head.weight
    )
    r_b4.ngram_residual.discard_step_staging()
    assert float(r_b4.ngram_residual.accum_counts.sum().item()) == 0.0

    # B5 exact 0%-staleness Gauss-Seidel check against independent fresh computation
    ng_fresh = LowRankHashedNGramResidual(16, rank=8, num_buckets=128, order=3, shrinkage=0.1, dropout=0.1)
    ng_fresh.fit_basis_from_lm_head(s_ng.lm_head.weight)
    gs_info = ng_fresh.refresh_exact_gauss_seidel(t_ng, s_ng, [train_b[0]], kl_chunk_tokens=8)
    assert gs_info["accepted"] is True and gs_info["obj_after"] <= gs_info["obj_before"] + 1.0e-6
    ng_seen_step2_cnt[0] = float(actual_ng_tok)

    # --- B6: Unconditional WikiText-2 validation SHA-256 exclusion under `corpus="fineweb_edu"` ---
    val_dup_art = "= HeldOutTitle =\nThis exact validation paragraph must never enter fineweb_edu healing."
    clean_fw_art = "Clean distinct FineWeb-Edu training document with plenty of tokens to pack safely."
    fake_datasets = ModuleType("datasets")

    def _fake_load_dataset(path: str, name: str | None = None, split: str = "train", streaming: bool = False, **_kw: Any) -> Any:
        if path == "Salesforce/wikitext" and name == "wikitext-2-raw-v1" and split == "validation":
            return [{"text": "= HeldOutTitle =\n"}, {"text": "This exact validation paragraph must never enter fineweb_edu healing.\n"}]
        if path == "HuggingFaceFW/fineweb-edu":
            return [{"text": val_dup_art}, {"text": clean_fw_art}, {"text": clean_fw_art + " extra"}]
        raise AssertionError(f"Unexpected load_dataset({path!r}, {name!r}, {split!r})")

    fake_datasets.load_dataset = _fake_load_dataset  # type: ignore[attr-defined]
    prev_ds = sys.modules.get("datasets")
    sys.modules["datasets"] = fake_datasets
    try:
        fw_batches = list(
            load_diverse_healing_stream(
                _HFStyleTok(), corpus="fineweb_edu", seq_len=16, batch_size=1, max_batches=2, shuffle_buffer_size=4
            )
        )
    finally:
        if prev_ds is None:
            sys.modules.pop("datasets", None)
        else:
            sys.modules["datasets"] = prev_ds
    assert len(fw_batches) == 2
    dup_toks = _tokenize_article_ids(_HFStyleTok(), val_dup_art, eos_id=99)
    fw_flat = [int(x) for inp, _ in fw_batches for x in inp.reshape(-1).tolist()]
    for i in range(len(fw_flat) - len(dup_toks) + 1):
        assert fw_flat[i : i + len(dup_toks)] != dup_toks, "B6 failed: WikiText-2 val article leaked into fineweb_edu!"

    # --- B7: Atomic checkpoint restore (zero partial mutation on malformed ckpt) + missing ckpt error ---
    with tempfile.TemporaryDirectory(prefix="chord_v70_b7_test_") as tmp_b7:
        bad_ckpt = Path(tmp_b7) / "bad_missing_ngram.pt"
        _save_engine_checkpoint_atomic(
            bad_ckpt, Path(tmp_b7) / "bad_meta.json", student=s_ng, ngram_residual=None, meta={"step": 0}
        )
        # Perturb live student so we can verify ZERO partial copy occurs when `ngram_buffers` is missing!
        with torch.no_grad():
            s_ng.embed_tokens.weight.add_(0.25)
        pre_bad_snap = _snapshot_unique_params_cpu(s_ng)
        b7_err = False
        try:
            _restore_engine_checkpoint(bad_ckpt, student=s_ng, ngram_residual=ng_fresh)
        except RuntimeError:
            b7_err = True
        assert b7_err
        for k, v in pre_bad_snap.items():
            cur_p = dict(s_ng.named_parameters())[k].detach().cpu()
            assert torch.equal(cur_p, v), f"B7 failed: malformed ckpt partially mutated {k}!"

        # Missing best checkpoint on disk MUST raise FileNotFoundError!
        miss_dir = Path(tmp_b7) / "miss_best"
        s_miss = mb70.ChordV70Model(s_ng.cfg)

        def _delete_best_and_degrade(step_idx: int, opt_obj: Any) -> None:
            if step_idx == 2:
                for g in opt_obj.param_groups:
                    g["lr"] = 0.25
                bp = miss_dir / "best_val_kl.pt"
                if bp.exists():
                    bp.unlink()

        miss_caught = False
        try:
            run_kl005_healing_engine(
                t_ng, s_miss, uq_ng, lam_ng, train_b, val_b,
                cfg=HealingEngineConfig(
                    steps=2, grad_accum_steps=1, warmup_steps=0, lr_max=6.0e-4,
                    target_val_kl=None, eval_every=1, checkpoint_every=0,
                    checkpoint_dir=str(miss_dir), restore_best_val_kl=True,
                ),
                use_megakernel=False,
                _step_grad_hook=_delete_best_and_degrade,
            )
        except FileNotFoundError:
            miss_caught = True
        assert miss_caught, "B7 failed: missing best checkpoint did not raise FileNotFoundError!"

    # --- B8: Caller-safe `_MegakernelScope` preserves pre-hooked model & cleans up opt on BaseException ---
    s_b8 = mb70.ChordV70Model(s_ng.cfg)
    sentinel_mods = [
        m for m in s_b8.modules()
        if isinstance(m, (mb70.ChordV70DeltaBank, mb70.SegConjConv4SiLU, mb70.RMSNormGatedV70))
    ]
    assert len(sentinel_mods) >= 4
    sentinels = {id(m): {"caller_hook_id": i} for i, m in enumerate(sentinel_mods)}
    for m in sentinel_mods:
        m.__dict__["_v70_mk_hooks"] = sentinels[id(m)]

    pilot70 = _import_pilot_v70()
    opt_b8 = pilot70.ChunkedVocabO6Optimizer(
        pilot70.build_v70_atg_param_groups(s_b8, base_lr=1.0e-4, base_wd=0.0),
        lr=1.0e-4, weight_decay=0.0, rms_floor=1.0e-6, guard_gamma=0.25, fast_mode=False,
    )

    class _InterruptMockMK:
        def enable_chord_v70_megakernel(self, model: nn.Module, optimizer: Any = None, **_kw: Any) -> dict[str, Any]:
            # If caller passed `s_b8` directly (B8 bug!), stripping its hooks would be detected below!
            for m in model.modules():
                m.__dict__.pop("_v70_mk_hooks", None)
            if optimizer is not None:
                fake_fn = lambda *a, **k: None
                optimizer.__dict__["_v70_mk_opt_hooks"] = {
                    "prev_vocab_backend": optimizer._vocab_chunk_backend_fn,
                    "installed_vocab_backend": fake_fn,
                }
                optimizer._vocab_chunk_backend_fn = fake_fn
            raise KeyboardInterrupt("simulated mid-attach interrupt")

        def disable_chord_v70_megakernel(self, model: nn.Module | None, optimizer: Any = None) -> int:
            return 0

    kb_caught = False
    try:
        with _MegakernelScope(
            s_b8, opt_b8, use_megakernel=True, use_megakernel_explicit=False,
            device=torch.device("cpu"), _mk_mod_override=_InterruptMockMK(),
        ):
            pass
    except KeyboardInterrupt:
        kb_caught = True
    assert kb_caught
    for m in sentinel_mods:
        assert m.__dict__.get("_v70_mk_hooks") is sentinels[id(m)], "B8 failed: caller model hook stripped!"
        m.__dict__.pop("_v70_mk_hooks", None)
    assert "_v70_mk_opt_hooks" not in opt_b8.__dict__, "B8 failed: optimizer hook leaked on KeyboardInterrupt!"
    assert opt_b8._vocab_chunk_backend_fn is None, "B8 failed: optimizer backend fn leaked on KeyboardInterrupt!"

    # --- F1: `freeze_vocab_in_healing=True` + `fp16_vocab_weights=True` restores bit-exact FP32 vocab! ---
    t_f1, s_f1, uq_f1, lam_f1 = _make_tiny_teacher_and_student(seed=8030, tie_word_embeddings=False)
    with torch.no_grad():
        s_f1.embed_tokens.weight.add_(1.0e-6)  # sub-FP16 FP32 mantissa bits!
        s_f1.lm_head.weight.add_(2.0e-6)
    f1_emb_orig = s_f1.embed_tokens.weight.detach().clone()
    f1_head_orig = s_f1.lm_head.weight.detach().clone()
    r_f1 = run_kl005_healing_engine(
        t_f1, s_f1, uq_f1, lam_f1, train_b, val_b,
        cfg=HealingEngineConfig(
            steps=3, grad_accum_steps=1, warmup_steps=0, lr_max=8.0e-4,
            fp16_vocab_weights=True, freeze_vocab_in_healing=True, keep_fp16_vocab_on_exit=False,
            target_val_kl=None, eval_every=1, checkpoint_every=0, restore_best_val_kl=False,
        ),
        use_megakernel=False,
    )
    assert r_f1.committed_updates == 3
    assert s_f1.embed_tokens.weight.dtype == torch.float32 and s_f1.lm_head.weight.dtype == torch.float32
    assert torch.equal(s_f1.embed_tokens.weight.detach(), f1_emb_orig), "F1 failed: frozen FP16 vocab lost FP32 bits on exit!"
    assert torch.equal(s_f1.lm_head.weight.detach(), f1_head_orig), "F1 failed: frozen FP16 lm_head lost FP32 bits on exit!"
    assert s_f1.embed_tokens.weight.requires_grad is True and s_f1.lm_head.weight.requires_grad is True

    # --- F2: `refresh_exact_gauss_seidel` rolls back table on Pass-2 `KeyboardInterrupt` ---
    ng_f2 = LowRankHashedNGramResidual(16, rank=8, num_buckets=128, order=3, shrinkage=0.1, dropout=0.1)
    ng_f2.fit_basis_from_lm_head(s_ng.lm_head.weight)
    pre_f2_table = ng_f2.table.detach().clone()
    pre_f2_counts = ng_f2.total_counts.detach().clone()
    orig_lm_fwd = s_ng.lm_head.forward
    call_cnt_f2 = [0]

    def _interrupt_pass2_lm(x: torch.Tensor) -> torch.Tensor:
        call_cnt_f2[0] += 1
        # Pass 1 finishes first (`train_b[0]` has 24 toks / chunk 24 = 1 call); Pass 2 interrupts on call 2!
        if call_cnt_f2[0] == 2:
            raise KeyboardInterrupt("simulated Pass-2 interrupt")
        return orig_lm_fwd(x)

    f2_caught = False
    s_ng.lm_head.forward = _interrupt_pass2_lm  # type: ignore[method-assign]
    try:
        ng_f2.refresh_exact_gauss_seidel(t_ng, s_ng, [train_b[0]], kl_chunk_tokens=64)
    except KeyboardInterrupt:
        f2_caught = True
    finally:
        s_ng.lm_head.forward = orig_lm_fwd  # type: ignore[method-assign]
    assert f2_caught
    assert torch.equal(ng_f2.table.detach(), pre_f2_table), "F2 failed: Pass-2 KeyboardInterrupt left partial table write!"
    assert torch.equal(ng_f2.total_counts.detach(), pre_f2_counts), "F2 failed: Pass-2 KeyboardInterrupt mutated counts!"

    # --- F3: Mid-copy `KeyboardInterrupt` during checkpoint restore rolls back every prior parameter ---
    with tempfile.TemporaryDirectory(prefix="chord_v70_f3_test_") as tmp_f3:
        ckpt_f3 = Path(tmp_f3) / "good.pt"
        _save_engine_checkpoint_atomic(
            ckpt_f3, Path(tmp_f3) / "good_meta.json", student=s_ng, ngram_residual=ng_fresh, meta={"step": 1}
        )
        with torch.no_grad():
            for p in s_ng.parameters():
                p.add_(0.125)
            ng_fresh.table.add_(0.25)
        pre_f3_params = _snapshot_unique_params_cpu(s_ng)
        pre_f3_table = ng_fresh.table.detach().clone()
        f3_caught = False

        def _interrupt_mid_copy(idx: int) -> None:
            if idx == 3:
                raise KeyboardInterrupt("simulated mid-copy restore interrupt")

        try:
            _restore_engine_checkpoint(
                ckpt_f3, student=s_ng, ngram_residual=ng_fresh, _on_copy_hook=_interrupt_mid_copy
            )
        except KeyboardInterrupt:
            f3_caught = True
        assert f3_caught
        for k, v in pre_f3_params.items():
            cur_p = dict(s_ng.named_parameters())[k].detach().cpu()
            assert torch.equal(cur_p, v), f"F3 failed: mid-copy interrupt left partial restore in {k}!"
        assert torch.equal(ng_fresh.table.detach(), pre_f3_table), "F3 failed: mid-copy interrupt mutated ngram table!"

    # --- #587 Fast-Path: `o6_no_host_sync=True` (0 `eigvalsh` calls + exact parity) & `o6_ns_cadence=4` ---
    t_fp, s_fp_sync, uq_fp, lam_fp = _make_tiny_teacher_and_student(seed=8040, tie_word_embeddings=True)
    s_fp_async = mb70.ChordV70Model(s_fp_sync.cfg)
    s_fp_async.load_state_dict(s_fp_sync.state_dict())
    s_fp_cad4 = mb70.ChordV70Model(s_fp_sync.cfg)
    s_fp_cad4.load_state_dict(s_fp_sync.state_dict())
    s_fp_fp32ns = mb70.ChordV70Model(s_fp_sync.cfg)
    s_fp_fp32ns.load_state_dict(s_fp_sync.state_dict())
    s_fp_init_vec = torch.cat([p.detach().reshape(-1).double() for p in s_fp_sync.parameters()])
    eig_calls = [0]
    orig_eigvalsh = torch.linalg.eigvalsh

    def _spy_eigvalsh(*args: Any, **kwargs: Any) -> Any:
        eig_calls[0] += 1
        return orig_eigvalsh(*args, **kwargs)

    torch.linalg.eigvalsh = _spy_eigvalsh  # type: ignore[assignment]
    try:
        eig_calls[0] = 0
        res_sync = run_kl005_healing_engine(
            t_fp, s_fp_sync, uq_fp, lam_fp, train_b, val_b,
            cfg=HealingEngineConfig(
                steps=3, grad_accum_steps=1, warmup_steps=0, lr_max=8.0e-4,
                o6_no_host_sync=False, o6_ns_cadence=1,
                target_val_kl=None, eval_every=3, checkpoint_every=0, restore_best_val_kl=False,
            ),
            use_megakernel=False,
        )
        eig_sync_cnt = int(eig_calls[0])
        assert eig_sync_cnt > 0, "Expected eigvalsh calls when o6_no_host_sync=False"

        eig_calls[0] = 0
        res_async = run_kl005_healing_engine(
            t_fp, s_fp_async, uq_fp, lam_fp, train_b, val_b,
            cfg=HealingEngineConfig(
                steps=3, grad_accum_steps=1, warmup_steps=0, lr_max=8.0e-4,
                o6_no_host_sync=True, o6_ns_cadence=1,
                target_val_kl=None, eval_every=3, checkpoint_every=0, restore_best_val_kl=False,
            ),
            use_megakernel=False,
        )
        eig_async_cnt = int(eig_calls[0])
        assert eig_async_cnt == 0, f"#587 failed: o6_no_host_sync=True still called eigvalsh {eig_async_cnt} times!"
        fp_max_diff = max(
            float((p_a.detach() - p_b.detach()).abs().max().item())
            for p_a, p_b in zip(s_fp_sync.parameters(), s_fp_async.parameters())
        )
        assert fp_max_diff <= 1.0e-5, f"#587 parity failed: sync vs async max_param_diff={fp_max_diff:.3e}"
        assert res_async.optimizer_audit["o6_no_host_sync"] is True
        assert res_async.optimizer_audit["o6_ns_cadence"] == 1
        assert res_async.optimizer_audit["optimizer_gc_released"] is True
        assert abs(float(res_async.optimizer_audit["bytes_per_allocated_param"]) - 4.0) < 1.0e-9

        eig_calls[0] = 0
        res_cad4 = run_kl005_healing_engine(
            t_fp, s_fp_cad4, uq_fp, lam_fp, train_b, val_b,
            cfg=HealingEngineConfig(
                steps=5, grad_accum_steps=1, warmup_steps=0, lr_max=8.0e-4,
                o6_no_host_sync=True, o6_ns_cadence=4,
                target_val_kl=None, eval_every=5, checkpoint_every=0, restore_best_val_kl=False,
            ),
            use_megakernel=False,
        )
        eig_cad4_cnt = int(eig_calls[0])
        assert eig_cad4_cnt == 0, f"#587 cad4 failed: called eigvalsh {eig_cad4_cnt} times!"
        ns_exec_c4 = int(res_cad4.optimizer_audit["ns_steps_executed"])
        off_cad_c4 = int(res_cad4.optimizer_audit["off_cadence_steps"])
        assert ns_exec_c4 > 0 and off_cad_c4 > 0, f"Expected both on- and off-cadence steps: {ns_exec_c4}/{off_cad_c4}"
        assert off_cad_c4 * 2 == ns_exec_c4 * 3, (
            f"Expected exact 2:3 on:off cadence ratio over 5 steps at cadence=4, got {ns_exec_c4}:{off_cad_c4}"
        )
        assert res_cad4.optimizer_audit["adamw_groups"] == 0
        assert res_cad4.optimizer_audit["optimizer_gc_released"] is True
        assert abs(float(res_cad4.optimizer_audit["bytes_per_allocated_param"]) - 4.0) < 1.0e-9
        assert float(res_cad4.final_eval["teacher_student_kl_mean"]) < float(res_cad4.initial_eval["teacher_student_kl_mean"])

        # --- #619: Certified FP32 Newton-Schulz (`o6_fp32_ns=True`) ---
        eig_calls[0] = 0
        res_fp32ns = run_kl005_healing_engine(
            t_fp, s_fp_fp32ns, uq_fp, lam_fp, train_b, val_b,
            cfg=HealingEngineConfig(
                steps=3, grad_accum_steps=1, warmup_steps=0, lr_max=8.0e-4,
                o6_no_host_sync=True, o6_ns_cadence=1, o6_fp32_ns=True,
                target_val_kl=None, eval_every=3, checkpoint_every=0, restore_best_val_kl=False,
            ),
            use_megakernel=False,
        )
        eig_fp32ns_cnt = int(eig_calls[0])
        assert eig_fp32ns_cnt == 0, f"#619 failed: o6_fp32_ns=True called eigvalsh {eig_fp32ns_cnt} times!"
        assert res_fp32ns.optimizer_audit["o6_fp32_ns"] is True
        assert res_fp32ns.optimizer_audit["adamw_groups"] == 0
        assert res_fp32ns.optimizer_audit["optimizer_gc_released"] is True
        assert abs(float(res_fp32ns.optimizer_audit["bytes_per_allocated_param"]) - 4.0) < 1.0e-9
        assert float(res_fp32ns.final_eval["teacher_student_kl_mean"]) < float(res_fp32ns.initial_eval["teacher_student_kl_mean"])
        d_async = torch.cat([p.detach().reshape(-1).double() for p in s_fp_async.parameters()]) - s_fp_init_vec
        d_fp32ns = torch.cat([p.detach().reshape(-1).double() for p in s_fp_fp32ns.parameters()]) - s_fp_init_vec
        fp32ns_cos = float(F.cosine_similarity(d_async.unsqueeze(0), d_fp32ns.unsqueeze(0)).item())
        assert fp32ns_cos > 0.9999, f"#619 parity failed: delta cosine vs FP64 NS = {fp32ns_cos:.6f}"
    finally:
        torch.linalg.eigvalsh = orig_eigvalsh  # type: ignore[assignment]

    fp32ns_vram = check_healing_engine_cuda_vram_budget(
        t_meta, sc_fp16v, max_microbatch_tokens=128,
        cfg=HealingEngineConfig(
            max_rect_group_params=2, vocab_chunk_size=4096,
            o6_no_host_sync=False, o6_fp32_ns=True,
        ),
        device=torch.device("cpu"), megakernel_active_runtime=True,
        amp_dtype=torch.float16, _total_vram_override=t4_bytes,
    )
    assert fp32ns_vram["o6_fp32_ns"] is True and fp32ns_vram["fits_budget"] is True

    return {
        "b1_batch_encoding_ok": True,
        "b2_point_c_fp16v_mb": round(c16_rep["est_peak_vram_mb"], 1),
        "b2_point_b_frozen_vocab_mb": round(b_frz_rep["est_peak_vram_mb"], 1),
        "b3_atomic_cast_and_fp32_rollback_ok": True,
        "b4_step2_exact_ngram_tokens": int(ng_seen_step2_cnt[0]),
        "b5_exact_gs_obj_before": gs_info["obj_before"],
        "b5_exact_gs_obj_after": gs_info["obj_after"],
        "b6_fineweb_wt2_val_excluded": True,
        "b7_atomic_ckpt_and_missing_err_ok": True,
        "b8_caller_hooks_and_kbint_cleanup_ok": True,
        "f1_frozen_fp16_vocab_bit_exact_fp32_ok": True,
        "f2_gs_pass2_kbint_rollback_ok": True,
        "f3_mid_copy_restore_kbint_rollback_ok": True,
        "o6_fastpath_eig_sync_calls": eig_sync_cnt,
        "o6_fastpath_eig_async_calls": eig_async_cnt,
        "o6_fastpath_max_param_diff": float(fp_max_diff),
        "o6_fastpath_cad4_ns_exec": ns_exec_c4,
        "o6_fastpath_cad4_off_cad": off_cad_c4,
        "o6_fp32_ns_eig_calls": eig_fp32ns_cnt,
        "o6_fp32_ns_delta_cos": round(fp32ns_cos, 7),
        "freeze_vocab_kl_drop": round(
            float(res_frz.initial_eval["teacher_student_kl_mean"]) - float(res_frz.final_eval["teacher_student_kl_mean"]),
            6,
        ),
        "passed": True,
    }


def _self_test_9_bf16_lm_head_kl_and_l4_ceiling() -> dict[str, Any]:
    """Verify `#634` L4 hardware-ceiling acceleration:
      1. Exact FP32 analytic KL+CE vs autograd parity (< 1e-6 KL & grad_h diff).
      2. BF16 `lm_head` + analytic fused KL vs FP32 streamed autograd parity (< 1e-4 KL & < 1e-3 grad_h diff).
      3. Non-finite logit & out-of-range target fail-closed guards.
      4. End-to-end `run_kl005_healing_engine(..., amp_dtype='bf16', freeze_vocab_in_healing=True,
         bf16_lm_head_kl=True, o6_ns_iters=5)` (KL-only, KL+CE, grad-accum parity, bit-exact FP32 vocab exit).
      5. L4 (22.5 GiB) VRAM budget accounting for cached BF16 `lm_head` weights (`+~0.93 GiB`).
      6. Offline NVRTC + nvJitLink `sm_75` & `sm_89` zero-warning/zero-spill SASS verification.
    """
    torch.manual_seed(9001)
    c_n, d_t, d_s, v_n = 16, 32, 24, 257  # odd V tests scalar tail; even V tested below!
    h_t = torch.randn(c_n, d_t, dtype=torch.float32) * 0.5
    h_s = torch.randn(c_n, d_s, dtype=torch.float32) * 0.5
    w_t = torch.randn(v_n, d_t, dtype=torch.float32) * 0.15
    w_s = torch.randn(v_n, d_s, dtype=torch.float32) * 0.15
    tgt = torch.randint(0, v_n, (c_n,), dtype=torch.long)
    tgt[3] = -100
    tgt[11] = -100
    n_valid_ce = int((tgt != -100).sum().item())

    # 1. Exact FP32 analytic vs FP32 autograd (KL + CE)
    h_s_ag = h_s.clone().requires_grad_(True)
    zt_ref = F.linear(h_t, w_t)
    zs_ref = F.linear(h_s_ag, w_s)
    lpt = F.log_softmax(zt_ref, dim=-1)
    lps = F.log_softmax(zs_ref, dim=-1)
    kl_ref = (lpt.exp() * (lpt - lps)).sum(dim=-1).clamp_min(0.0).sum()
    ce_ref = F.cross_entropy(zs_ref, tgt, ignore_index=-100, reduction="sum")
    loss_ref = (1.0 / float(c_n)) * kl_ref + (0.25 / float(n_valid_ce)) * ce_ref
    loss_ref.backward()
    assert h_s_ag.grad is not None

    gz_f32, kl_f32_r, ce_f32_r, bad_f32 = _analytic_bf16_kl_ce_grad_pytorch(
        zt_ref.detach(), zs_ref.detach(), tgt,
        kl_scale=1.0 / float(c_n), ce_scale=0.25 / float(n_valid_ce),
        grad_scale=1.0, has_kl=True, has_ce=True,
    )
    assert int(bad_f32.item()) == 0
    gh_f32 = torch.matmul(gz_f32, w_s)
    f32_kl_diff = abs(float(kl_f32_r.sum().item()) - float(kl_ref.item())) / float(c_n)
    f32_ce_diff = abs(float(ce_f32_r.sum().item()) - float(ce_ref.item())) / float(n_valid_ce)
    f32_gh_diff = float((gh_f32 - h_s_ag.grad).abs().max().item())
    assert f32_kl_diff < 1.0e-6, f"FP32 analytic KL mismatch: {f32_kl_diff:.3e}"
    assert f32_ce_diff < 1.0e-6, f"FP32 analytic CE mismatch: {f32_ce_diff:.3e}"
    assert f32_gh_diff < 1.0e-6, f"FP32 analytic grad_h mismatch: {f32_gh_diff:.3e}"

    # 2. BF16 lm_head + analytic fused KL vs FP32 streamed autograd (KL-only, even V=512)
    v_even = 512
    w_t2 = torch.randn(v_even, d_t, dtype=torch.float32) * 0.12
    w_s2 = torch.randn(v_even, d_s, dtype=torch.float32) * 0.12
    h_s_ag2 = h_s.clone().requires_grad_(True)
    zt2 = F.linear(h_t, w_t2)
    zs2 = F.linear(h_s_ag2, w_s2)
    lpt2 = F.log_softmax(zt2, dim=-1)
    lps2 = F.log_softmax(zs2, dim=-1)
    kl2_ref = (lpt2.exp() * (lpt2 - lps2)).sum(dim=-1).clamp_min(0.0).sum()
    ((1.0 / float(c_n)) * kl2_ref).backward()
    assert h_s_ag2.grad is not None

    zt2_bf = F.linear(h_t.bfloat16(), w_t2.bfloat16())
    zs2_bf = F.linear(h_s.bfloat16(), w_s2.bfloat16())
    gz_bf, kl_bf_r, _ce_bf_r, bad_bf, _used_k = _fused_chunked_kl_ce_analytic_grad(
        zt2_bf, zs2_bf, None,
        kl_scale=1.0 / float(c_n), ce_scale=0.0, grad_scale=1.0,
        has_kl=True, has_ce=False, cuda_ext=None,
    )
    assert int(bad_bf.item()) == 0
    gh_bf = torch.matmul(gz_bf, w_s2.bfloat16()).float()
    bf16_kl_diff = abs(float(kl_bf_r.sum().item()) - float(kl2_ref.item())) / float(c_n)
    bf16_gh_diff = float((gh_bf - h_s_ag2.grad).abs().max().item())
    bf16_gh_cos = float(F.cosine_similarity(gh_bf.reshape(1, -1).double(), h_s_ag2.grad.reshape(1, -1).double()).item())
    assert bf16_kl_diff < 1.0e-4, f"BF16 lm_head KL parity > 1e-4: {bf16_kl_diff:.3e}"
    assert bf16_gh_diff < 1.0e-3, f"BF16 lm_head grad_h max diff > 1e-3: {bf16_gh_diff:.3e}"
    assert bf16_gh_cos > 0.9999, f"BF16 lm_head grad_h cos too low: {bf16_gh_cos:.6f}"

    # 3. Non-finite logit & out-of-range target fail-closed guards
    zt_nan = zt2_bf.clone()
    zt_nan[2, 5] = float("nan")
    gz_nan, kl_nan, _, bad_nan = _analytic_bf16_kl_ce_grad_pytorch(
        zt_nan, zs2_bf, None, kl_scale=1.0 / float(c_n), ce_scale=0.0, has_kl=True, has_ce=False
    )
    assert int(bad_nan.item()) == 1 and float(kl_nan[2].item()) == 0.0 and bool((gz_nan[2] == 0).all().item())
    tgt_oob = torch.zeros((c_n,), dtype=torch.long)
    tgt_oob[1] = v_even
    _, _, _, bad_oob = _analytic_bf16_kl_ce_grad_pytorch(
        zt2_bf, zs2_bf, tgt_oob, kl_scale=1.0 / float(c_n), ce_scale=0.1, has_kl=True, has_ce=True
    )
    assert int(bad_oob.item()) == 1

    # 4. End-to-end `run_kl005_healing_engine(..., amp_dtype="bf16", freeze_vocab_in_healing=True, bf16_lm_head_kl=True)`
    t_m, s_m, uq_m, lam_m = _make_tiny_teacher_and_student(seed=9101, tie_word_embeddings=False)
    s_m_accum = mb70.ChordV70Model(s_m.cfg)
    s_m_accum.load_state_dict(s_m.state_dict())
    s_m_full = mb70.ChordV70Model(s_m.cfg)
    s_m_full.load_state_dict(s_m.state_dict())
    with torch.no_grad():
        s_m.embed_tokens.weight.add_(1.0e-6)
        s_m.lm_head.weight.add_(2.0e-6)
    emb_orig = s_m.embed_tokens.weight.detach().clone()
    head_orig = s_m.lm_head.weight.detach().clone()
    t_snap_orig = _snapshot_unique_params_cpu(t_m)
    tr_b = _make_doc_batches(4, 2, 12, int(t_m.cfg.vocab_size), seed=9102)
    va_b = _make_doc_batches(2, 2, 12, int(t_m.cfg.vocab_size), seed=9103)

    res_bf = run_kl005_healing_engine(
        t_m, s_m, uq_m, lam_m, tr_b, va_b,
        cfg=HealingEngineConfig(
            steps=3, grad_accum_steps=1, warmup_steps=0, lr_max=8.0e-4,
            kl_weight=1.0, ce_weight=0.1, hidden_distill_weight=0.25,
            amp_dtype="bf16", fp16_vocab_weights=False,
            freeze_vocab_in_healing=True, bf16_lm_head_kl=True, bf16_teacher_train=True,
            o6_bf16_ns=True, o6_ns_iters=5, kl_chunk_tokens=8,
            target_val_kl=None, eval_every=3, checkpoint_every=0, restore_best_val_kl=False,
        ),
        use_megakernel=False,
    )
    assert res_bf.committed_updates == 3
    assert res_bf.optimizer_audit["bf16_lm_head_kl"] is True
    assert res_bf.optimizer_audit["bf16_teacher_train"] is True
    assert res_bf.precision_audit["bf16_teacher_train"] is True
    assert res_bf.optimizer_audit["o6_bf16_ns"] is True
    assert res_bf.optimizer_audit["o6_ns_iters"] == 5
    assert res_bf.optimizer_audit["adamw_groups"] == 0
    assert res_bf.optimizer_audit["optimizer_gc_released"] is True
    assert abs(float(res_bf.optimizer_audit["bytes_per_allocated_param"]) - 4.0) < 1.0e-9
    assert float(res_bf.final_eval["teacher_student_kl_mean"]) < float(res_bf.initial_eval["teacher_student_kl_mean"])
    assert torch.equal(s_m.embed_tokens.weight.detach(), emb_orig), "bf16_lm_head_kl mutated frozen embed_tokens!"
    assert torch.equal(s_m.lm_head.weight.detach(), head_orig), "bf16_lm_head_kl mutated frozen lm_head!"
    for tk, tv in t_snap_orig.items():
        tp = dict(t_m.named_parameters())[tk]
        assert tp.dtype == torch.float32 and torch.equal(tp.detach().cpu(), tv), f"Teacher param {tk} mutated!"

    # B1 regression: `_cuda_device_supports_native_bf16` must REJECT SM 7.5 (T4) and ACCEPT SM 8.9 (L4)!
    orig_get_cap = torch.cuda.get_device_capability
    try:
        torch.cuda.get_device_capability = lambda _dev=None: (7, 5)  # type: ignore[assignment]
        assert _cuda_device_supports_native_bf16(torch.device("cuda", 0)) is False, "B1 failed: SM 7.5 accepted!"
        torch.cuda.get_device_capability = lambda _dev=None: (8, 9)  # type: ignore[assignment]
        assert _cuda_device_supports_native_bf16(torch.device("cuda", 0)) is True, "B1 failed: SM 8.9 rejected!"
        assert _cuda_device_supports_native_bf16(torch.device("cpu")) is False
    finally:
        torch.cuda.get_device_capability = orig_get_cap  # type: ignore[assignment]

    # B3 regression: Verify `@ uq_dev` executes with autocast DISABLED (strictly FP32) even under `bf16_teacher_train=True`!
    seen_uq_dtypes: list[torch.dtype] = []
    orig_matmul_t = torch.Tensor.__matmul__

    def _spy_uq_matmul(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        out = orig_matmul_t(lhs, rhs)
        if rhs.shape == uq_m.shape and lhs.shape[-1] == uq_m.shape[0]:
            seen_uq_dtypes.append(out.dtype)
        return out

    torch.Tensor.__matmul__ = _spy_uq_matmul  # type: ignore[method-assign]
    try:
        run_kl005_healing_engine(
            t_m, s_m, uq_m, lam_m, tr_b[:1], va_b,
            cfg=HealingEngineConfig(
                steps=1, grad_accum_steps=1, warmup_steps=0, lr_max=4.0e-4,
                kl_weight=1.0, ce_weight=0.0, hidden_distill_weight=0.5,
                amp_dtype="bf16", fp16_vocab_weights=False,
                freeze_vocab_in_healing=True, bf16_lm_head_kl=True, bf16_teacher_train=True,
                target_val_kl=None, eval_every=1, checkpoint_every=0, restore_best_val_kl=False,
            ),
            use_megakernel=False,
        )
    finally:
        torch.Tensor.__matmul__ = orig_matmul_t  # type: ignore[method-assign]
    assert len(seen_uq_dtypes) > 0 and all(dt == torch.float32 for dt in seen_uq_dtypes), (
        f"B3 failed: teacher @ uq_dev leaked non-FP32 dtype {seen_uq_dtypes}"
    )

    # Exact grad-accum parity under `bf16_lm_head_kl=True`: accum=4,bs=1 == accum=1,bs=4
    micro_b = _make_doc_batches(4, 1, 8, int(t_m.cfg.vocab_size), seed=9110)
    full_b = [(torch.cat([x for x, _ in micro_b], dim=0), torch.cat([d for _, d in micro_b], dim=0))]
    run_kl005_healing_engine(
        t_m, s_m_accum, uq_m, lam_m, micro_b, va_b,
        cfg=HealingEngineConfig(
            steps=1, grad_accum_steps=4, warmup_steps=0, lr_max=8.0e-4,
            kl_weight=1.0, ce_weight=0.1, hidden_distill_weight=0.0,
            amp_dtype="bf16", fp16_vocab_weights=False,
            freeze_vocab_in_healing=True, bf16_lm_head_kl=True, kl_chunk_tokens=4,
            target_val_kl=None, eval_every=1, checkpoint_every=0, restore_best_val_kl=False,
        ),
        use_megakernel=False,
    )
    run_kl005_healing_engine(
        t_m, s_m_full, uq_m, lam_m, full_b, va_b,
        cfg=HealingEngineConfig(
            steps=1, grad_accum_steps=1, warmup_steps=0, lr_max=8.0e-4,
            kl_weight=1.0, ce_weight=0.1, hidden_distill_weight=0.0,
            amp_dtype="bf16", fp16_vocab_weights=False,
            freeze_vocab_in_healing=True, bf16_lm_head_kl=True, kl_chunk_tokens=4,
            target_val_kl=None, eval_every=1, checkpoint_every=0, restore_best_val_kl=False,
        ),
        use_megakernel=False,
    )
    accum_parity_diff = max(
        float((a.detach() - b.detach()).abs().max().item())
        for a, b in zip(s_m_accum.parameters(), s_m_full.parameters())
    )
    assert accum_parity_diff < 1.0e-6, f"bf16_lm_head_kl grad-accum parity diff too large: {accum_parity_diff:.3e}"

    # Reject `bf16_lm_head_kl=True` and `bf16_teacher_train=True` with non-bf16 `amp_dtype`
    for bad_kw in (
        {"bf16_lm_head_kl": True, "bf16_teacher_train": False},
        {"bf16_lm_head_kl": False, "bf16_teacher_train": True},
    ):
        bad_amp_caught = False
        try:
            run_kl005_healing_engine(
                t_m, s_m, uq_m, lam_m, tr_b, va_b,
                cfg=HealingEngineConfig(
                    steps=1, grad_accum_steps=1, amp_dtype="none", fp16_vocab_weights=False,
                    freeze_vocab_in_healing=True, target_val_kl=None, eval_every=1, checkpoint_every=0,
                    **bad_kw,
                ),
                use_megakernel=False,
            )
        except ValueError:
            bad_amp_caught = True
        assert bad_amp_caught, f"Expected ValueError for {bad_kw} with amp_dtype='none'"

    # 5. L4 (22.5 GiB) VRAM budget check on Qwen3.5-0.8B -> Point B (896/3072, frozen vocab + bf16_lm_head_kl=True)
    l4_bytes = int(22.5 * (1024**3))
    with torch.device("meta"):
        t_meta = mb70.QwenHybridTeacher(mb70.qwen35_0p8b_config())
        cfg_b = mb70.ChordV70Config(
            vocab_size=248320, hidden_size=896, ffn_size=3072, n_macro_blocks=6,
            delta_per_macro=3, delta_num_k_heads=16, delta_num_v_heads=16,
            delta_head_k_dim=128, delta_head_v_dim=128,
            attn_num_q_heads=8, attn_num_kv_heads=2, attn_head_dim=256,
            use_clos3=False, clos_b=None, tie_word_embeddings=False,
        )
        sb_frz = mb70.ChordV70Model(cfg_b)
        sb_frz.embed_tokens.weight.requires_grad_(False)
        sb_frz.lm_head.weight.requires_grad_(False)
    l4_rep = check_healing_engine_cuda_vram_budget(
        t_meta, sb_frz, max_microbatch_tokens=2048,
        cfg=HealingEngineConfig(
            max_rect_group_params=8, vocab_chunk_size=4096, kl_chunk_tokens=128,
            amp_dtype="bf16", fp16_vocab_weights=False, freeze_vocab_in_healing=True,
            bf16_lm_head_kl=True, bf16_teacher_train=True, o6_bf16_ns=True, o6_ns_iters=5,
            hidden_distill_weight=0.0,
        ),
        device=torch.device("cpu"), megakernel_active_runtime=True,
        amp_dtype=torch.bfloat16, _total_vram_override=l4_bytes,
    )
    assert l4_rep["fits_budget"] is True
    assert l4_rep["bf16_lm_head_kl"] is True and l4_rep["bf16_lm_head_cache_mb"] > 900.0
    assert l4_rep["bf16_teacher_train"] is True and l4_rep["teacher_bf16_autocast_cache_mb"] > 400.0
    assert l4_rep["o6_bf16_ns"] is True and l4_rep["o6_ns_iters"] == 5

    # B2 regression: verify fallback tile bound covers kc=1..128 soundly
    l4_kc1 = check_healing_engine_cuda_vram_budget(
        t_meta, sb_frz, max_microbatch_tokens=2048,
        cfg=HealingEngineConfig(
            max_rect_group_params=8, vocab_chunk_size=4096, kl_chunk_tokens=1,
            amp_dtype="bf16", fp16_vocab_weights=False, freeze_vocab_in_healing=True,
            bf16_lm_head_kl=True, bf16_teacher_train=True, o6_bf16_ns=True, o6_ns_iters=5,
            hidden_distill_weight=0.0,
        ),
        device=torch.device("cpu"), megakernel_active_runtime=True,
        amp_dtype=torch.bfloat16, _total_vram_override=l4_bytes,
    )
    assert l4_kc1["fits_budget"] is True
    assert l4_rep["est_phase_a_peak_mb"] > l4_kc1["est_phase_a_peak_mb"]

    # #647 B2 regression: fallback sub-chunk caps by `min(n_tok_m, kl_chunk_tokens) // 4` when `kl_chunk_tokens > n_tok_m`
    seen_fb_rows: list[int] = []
    orig_fused_fn = _fused_chunked_kl_ce_analytic_grad

    def _spy_fused_fn(zt_b: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        seen_fb_rows.append(int(zt_b.size(0)))
        return orig_fused_fn(zt_b, *args, **kwargs)

    globals()["_fused_chunked_kl_ce_analytic_grad"] = _spy_fused_fn
    try:
        run_kl005_healing_engine(
            t_m, s_m, uq_m, lam_m, tr_b[:1], va_b,
            cfg=HealingEngineConfig(
                steps=1, grad_accum_steps=1, warmup_steps=0, lr_max=4.0e-4,
                kl_weight=1.0, ce_weight=0.0, hidden_distill_weight=0.0,
                amp_dtype="bf16", fp16_vocab_weights=False,
                freeze_vocab_in_healing=True, bf16_lm_head_kl=True, kl_chunk_tokens=512,
                target_val_kl=None, eval_every=1, checkpoint_every=0, restore_best_val_kl=False,
            ),
            use_megakernel=False,
        )
    finally:
        globals()["_fused_chunked_kl_ce_analytic_grad"] = orig_fused_fn
    exp_fb_cap = max(1, min(int(tr_b[0][0].numel()), 512) // 4)
    assert len(seen_fb_rows) > 0 and max(seen_fb_rows) <= exp_fb_cap, (
        f"#647 B2 failed: fallback chunk rows {seen_fb_rows} exceeded min(n_tok_m, kc)//4 = {exp_fb_cap}"
    )

    # 6. Offline NVRTC + nvJitLink `sm_75` & `sm_89` SASS zero-spill verification
    offline_sass = verify_fused_kl_cuda_kernel_offline((75, 89))
    assert offline_sass["passed"] is True

    return {
        "f32_analytic_kl_diff": f32_kl_diff,
        "f32_analytic_ce_diff": f32_ce_diff,
        "f32_analytic_grad_h_diff": f32_gh_diff,
        "bf16_lm_head_kl_diff": bf16_kl_diff,
        "bf16_lm_head_grad_h_diff": bf16_gh_diff,
        "bf16_lm_head_grad_h_cos": round(bf16_gh_cos, 7),
        "bf16_accum_parity_diff": accum_parity_diff,
        "b1_sm75_rejected_sm89_accepted": True,
        "b2_fallback_subchunk_vram_ok": True,
        "b3_teacher_uq_fp32_count": len(seen_uq_dtypes),
        "l4_point_b_bf16_kl_peak_mb": round(l4_rep["est_peak_vram_mb"], 1),
        "l4_bf16_lm_head_cache_mb": round(l4_rep["bf16_lm_head_cache_mb"], 1),
        "l4_teacher_bf16_autocast_cache_mb": round(l4_rep["teacher_bf16_autocast_cache_mb"], 1),
        "offline_sass_verified": offline_sass,
        "passed": True,
    }


def self_test() -> dict[str, Any]:
    t0 = time.perf_counter()
    report = {
        "test1_grad_accum_parity": _self_test_1_grad_accum_parity(),
        "test2_layerwise_hid_beats_kl_only": _self_test_2_layerwise_hid_beats_kl_only(),
        "test3_cosine_o6_monotone_and_audit": _self_test_3_cosine_o6_monotone_and_audit(),
        "test4_early_stop_and_best_restore": _self_test_4_early_stop_and_best_restore(),
        "test5_ngram_residual_lowers_kl": _self_test_5_ngram_residual_lowers_kl(),
        "test6_validation_and_stream_disjointness": _self_test_6_validation_and_stream_disjointness(),
        "test7_fp16_mixed_precision_and_scaler_backoff": _self_test_7_fp16_mixed_precision_and_scaler_backoff(),
        "test8_round2_b1_to_b8_and_freeze_vocab": _self_test_8_round2_b1_to_b8_and_freeze_vocab(),
        "test9_bf16_lm_head_kl_and_l4_ceiling": _self_test_9_bf16_lm_head_kl_and_l4_ceiling(),
    }
    report["wall_time_s"] = round(time.perf_counter() - t0, 3)
    report["all_passed"] = True
    clean = _to_jsonable(report)
    _assert_json_finite(clean)
    return clean


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Chord v7.0 / v7.2 KL<=0.05 Healing Engine")
    parser.add_argument("--self-test", action="store_true", help="Run full CPU self-test suite")
    args = parser.parse_args(argv)
    if args.self_test:
        res = self_test()
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
        return
    parser.print_help()


if __name__ == "__main__":
    main()
