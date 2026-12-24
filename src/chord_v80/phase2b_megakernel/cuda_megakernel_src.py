# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CUDA C++ Phase 2B Launch B Cooperative MLP Megakernels (Decode 95%+ DRAM + Prefill WMMA Tensor Cores)."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any

import torch

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.phase2b_megakernel.cuda_helpers_src import CUDA_HELPERS_SRC
from chord_v80.phase2b_megakernel.cuda_launch_a_decode_src import CUDA_LAUNCH_A_DECODE_SRC
from chord_v80.phase2b_megakernel.cuda_launch_a_src import CUDA_LAUNCH_A_PREFILL_SRC
from chord_v80.phase2b_megakernel.cuda_m67_m68_src import CUDA_M67_M68_SRC
from chord_v80.phase2b_megakernel.cuda_sparse_m63_src import CUDA_SPARSE_M63_SRC

__all__ = [
    "CUDA_PHASE2B_MEGAKERNEL_SRC",
    "can_use_cuda_megakernel_v80",
    "load_cuda_megakernel_ext_v80",
]

_EXT_CACHE: dict[tuple[str, int], Any] = {}


def can_use_cuda_megakernel_v80(x: Any) -> bool:
    """Return True iff physical CUDA cooperative megakernels can be compiled/launched for ``x``."""
    if _is_fake_mode_active() or not torch.cuda.is_available():
        return False
    if not isinstance(x, torch.Tensor) or (not x.is_cuda):
        return False
    return x.dtype == torch.bfloat16


_CUDA_LAUNCH_B_AND_BINDINGS_SRC: str = r'''
// =================================================================================================
// LAUNCH B (DECODE M==1): Fused In-CTA RMSNorm -> SMEM + Dual Gate/Up + 1-Row/Warp Down-Proj!
// =================================================================================================
__global__ void chord_v80_launch_b_decode_m1_kernel(
    const __nv_bfloat16* __restrict__ h_mid,
    const __nv_bfloat16* __restrict__ rms_w,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ w_down,
    __nv_bfloat16* __restrict__ h_norm_sc,
    __nv_bfloat16* __restrict__ act_sc,
    __nv_bfloat16* __restrict__ x_out,
    int D_model, int D_ff, float rms_eps
) {
    cg::grid_group grid = cg::this_grid();
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_in_cta = tid >> 5;
    const int warps_per_cta = blockDim.x >> 5;
    const int g_warp = blockIdx.x * warps_per_cta + warp_in_cta;
    const int total_warps = gridDim.x * warps_per_cta;

    alignas(16) __shared__ __nv_bfloat16 s_hn_b[4096];
    alignas(16) __shared__ float s_red[8];

    const __nv_bfloat16* hn = s_hn_b;
    if (D_model <= 4096) {
        rmsnorm_m1_to_smem_bf16(h_mid, rms_w, s_hn_b, s_red, D_model, rms_eps, tid, lane, warp_in_cta, warps_per_cta);
    } else {
        if (g_warp == 0) {
            float sq = 0.0f;
            for (int d = lane; d < D_model; d += 32) {
                float v = __bfloat162float(h_mid[d]);
                sq = fmaf(v, v, sq);
            }
            float inv_rms = __shfl_sync(0xffffffffu, rsqrtf(warp_sum_f32(sq) / (float)D_model + rms_eps), 0);
            for (int d = lane; d < D_model; d += 32) {
                h_norm_sc[d] = __float2bfloat16_rn(__bfloat162float(h_mid[d]) * inv_rms * __bfloat162float(rms_w[d]));
            }
        }
        grid.sync();
        hn = h_norm_sc;
    }

    for (int row = g_warp; row < D_ff; row += total_warps) {
        float g_v = 0.0f, u_v = 0.0f;
        dot_bf16_vec8_dual(
            hn, w_gate + (int64_t)row * D_model, w_up + (int64_t)row * D_model, D_model, lane, g_v, u_v
        );
        if (lane == 0) act_sc[row] = __float2bfloat16_rn(silu_f32(g_v) * u_v);
    }
    grid.sync();

    for (int row = g_warp; row < D_model; row += total_warps) {
        float a0 = dot_bf16_vec8(act_sc, w_down + (int64_t)row * D_ff, D_ff, lane);
        if (lane == 0) x_out[row] = __float2bfloat16_rn(__bfloat162float(h_mid[row]) + a0);
    }
}

// =================================================================================================
// LAUNCH B (PREFILL M>1): BF16 Tensor Core 16x16x16 WMMA Fused Gate/Up + SiLU*Up + Down-Proj!
// =================================================================================================
__global__ void chord_v80_launch_b_prefill_kernel(
    const __nv_bfloat16* __restrict__ h_mid,
    const __nv_bfloat16* __restrict__ rms_w,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ w_down,
    __nv_bfloat16* __restrict__ h_norm_sc,
    __nv_bfloat16* __restrict__ act_sc,
    __nv_bfloat16* __restrict__ x_out,
    int M, int D_model, int D_ff, float rms_eps
) {
    cg::grid_group grid = cg::this_grid();
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_in_cta = tid >> 5;
    const int warps_per_cta = blockDim.x >> 5;
    const int g_warp = blockIdx.x * warps_per_cta + warp_in_cta;
    const int total_warps = gridDim.x * warps_per_cta;

    alignas(16) __shared__ float s_g[8][256];
    alignas(16) __shared__ float s_u[8][256];
    alignas(16) __shared__ __nv_bfloat16 sA_b[64 * 16];
    alignas(16) __shared__ __nv_bfloat16 sBg_b[32 * 16];
    alignas(16) __shared__ __nv_bfloat16 sBu_b[32 * 16];
    float* sg = s_g[warp_in_cta & 7];
    float* su = s_u[warp_in_cta & 7];

    // Stage B1a: RMSNorm(h_mid) -> h_norm_sc
    for (int m = g_warp; m < M; m += total_warps) {
        const __nv_bfloat16* hr = h_mid + (int64_t)m * D_model;
        __nv_bfloat16* hn = h_norm_sc + (int64_t)m * D_model;
        float sq = 0.0f;
        for (int d = lane; d < D_model; d += 32) {
            float v = __bfloat162float(hr[d]);
            sq = fmaf(v, v, sq);
        }
        float inv_rms = __shfl_sync(0xffffffffu, rsqrtf(warp_sum_f32(sq) / (float)D_model + rms_eps), 0);
        for (int d = lane; d < D_model; d += 32) {
            hn[d] = __float2bfloat16_rn(__bfloat162float(hr[d]) * inv_rms * __bfloat162float(rms_w[d]));
        }
    }
    grid.sync();

    // Stage B1b: Dual 64x32 CTA SMEM-Tiled WMMA Gate/Up + SiLU*Up -> act_sc
    const bool can_cta_gu = (blockDim.x == 256) && ((D_model & 15) == 0) && ((D_ff & 31) == 0) && (M >= 64);
    const int m_cta_gu = can_cta_gu ? (M & ~63) : 0;
    const bool can_wmma_gu = ((D_model & 15) == 0) && ((D_ff & 15) == 0) && (M >= 16);
    const int m_wmma = can_wmma_gu ? (M & ~15) : 0;
    if (m_cta_gu > 0) {
        const int n_mc = m_cta_gu >> 6, n_nc = D_ff >> 5;
        const int64_t tot_ctas = (int64_t)n_mc * n_nc;
        const int wm = warp_in_cta >> 1, wn = warp_in_cta & 1;
        for (int64_t ct = blockIdx.x; ct < tot_ctas; ct += gridDim.x) {
            const int m0 = ((int)(ct % n_mc)) << 6, n0 = ((int)(ct / n_mc)) << 5;
            wmma_cta_64x32_bf16_dual(
                h_norm_sc, w_gate, w_up, m0, n0, D_model, sA_b, sBg_b, sBu_b, sg, su, tid, warp_in_cta, lane
            );
            const int bm = m0 + (wm << 4), bn = n0 + (wn << 4);
            for (int e = lane; e < 256; e += 32) {
                act_sc[(int64_t)(bm + (e >> 4)) * D_ff + (bn + (e & 15))] =
                    __float2bfloat16_rn(silu_f32(sg[e]) * su[e]);
            }
            __syncthreads();
        }
    }
    if (m_wmma > m_cta_gu) {
        const int n_mt = (m_wmma - m_cta_gu) >> 4, n_nt = D_ff >> 4;
        const int64_t tot_tiles = (int64_t)n_mt * n_nt;
        for (int64_t t_idx = g_warp; t_idx < tot_tiles; t_idx += total_warps) {
            const int mt = (int)(t_idx % n_mt), nt = (int)(t_idx / n_mt);
            const int m0 = m_cta_gu + (mt << 4), n0 = nt << 4;
            wmma_tile_bf16_16x16(h_norm_sc, w_gate, m0, n0, D_model, sg, lane);
            wmma_tile_bf16_16x16(h_norm_sc, w_up, m0, n0, D_model, su, lane);
            for (int e = lane; e < 256; e += 32) {
                act_sc[(int64_t)(m0 + (e >> 4)) * D_ff + (n0 + (e & 15))] =
                    __float2bfloat16_rn(silu_f32(sg[e]) * su[e]);
            }
        }
    }
    const int m_rem = M - m_wmma;
    if (m_rem > 0) {
        const int64_t tot_rem = (int64_t)m_rem * D_ff;
        for (int64_t idx = g_warp; idx < tot_rem; idx += total_warps) {
            const int row = (int)(idx % D_ff);
            const int m = m_wmma + (int)(idx / D_ff);
            float g_v = 0.0f, u_v = 0.0f;
            dot_bf16_vec8_dual(
                h_norm_sc + (int64_t)m * D_model,
                w_gate + (int64_t)row * D_model, w_up + (int64_t)row * D_model, D_model, lane, g_v, u_v
            );
            if (lane == 0) act_sc[(int64_t)m * D_ff + row] = __float2bfloat16_rn(silu_f32(g_v) * u_v);
        }
    }
    grid.sync();

    // Stage B2: 64x32 CTA SMEM-Tiled WMMA Down-Proj + Residual -> x_out
    const bool can_cta_dn = (blockDim.x == 256) && ((D_ff & 15) == 0) && ((D_model & 31) == 0) && (M >= 64);
    const int m_cta_dn = can_cta_dn ? (M & ~63) : 0;
    const bool can_wmma_dn = ((D_ff & 15) == 0) && ((D_model & 15) == 0) && (M >= 16);
    const int m_wmma_dn = can_wmma_dn ? (M & ~15) : 0;
    if (m_cta_dn > 0) {
        const int n_mc = m_cta_dn >> 6, n_nc = D_model >> 5;
        const int64_t tot_ctas = (int64_t)n_mc * n_nc;
        const int wm = warp_in_cta >> 1, wn = warp_in_cta & 1;
        for (int64_t ct = blockIdx.x; ct < tot_ctas; ct += gridDim.x) {
            const int m0 = ((int)(ct % n_mc)) << 6, n0 = ((int)(ct / n_mc)) << 5;
            wmma_cta_64x32_bf16(act_sc, w_down, m0, n0, D_ff, sA_b, sBg_b, sg, tid, warp_in_cta, lane);
            const int bm = m0 + (wm << 4), bn = n0 + (wn << 4);
            for (int e = lane; e < 256; e += 32) {
                const int64_t off = (int64_t)(bm + (e >> 4)) * D_model + (bn + (e & 15));
                x_out[off] = __float2bfloat16_rn(__bfloat162float(h_mid[off]) + sg[e]);
            }
            __syncthreads();
        }
    }
    if (m_wmma_dn > m_cta_dn) {
        const int n_mt = (m_wmma_dn - m_cta_dn) >> 4, n_nt = D_model >> 4;
        const int64_t tot_tiles = (int64_t)n_mt * n_nt;
        for (int64_t t_idx = g_warp; t_idx < tot_tiles; t_idx += total_warps) {
            const int mt = (int)(t_idx % n_mt), nt = (int)(t_idx / n_mt);
            const int m0 = m_cta_dn + (mt << 4), n0 = nt << 4;
            wmma_tile_bf16_16x16(act_sc, w_down, m0, n0, D_ff, sg, lane);
            for (int e = lane; e < 256; e += 32) {
                const int64_t off = (int64_t)(m0 + (e >> 4)) * D_model + (n0 + (e & 15));
                x_out[off] = __float2bfloat16_rn(__bfloat162float(h_mid[off]) + sg[e]);
            }
        }
    }
    const int m_rem_dn = M - m_wmma_dn;
    if (m_rem_dn > 0) {
        const int64_t tot_rem = (int64_t)m_rem_dn * D_model;
        for (int64_t idx = g_warp; idx < tot_rem; idx += total_warps) {
            const int col = (int)(idx % D_model);
            const int m = m_wmma_dn + (int)(idx / D_model);
            float a0 = dot_bf16_vec8(act_sc + (int64_t)m * D_ff, w_down + (int64_t)col * D_ff, D_ff, lane);
            if (lane == 0) {
                const int64_t off = (int64_t)m * D_model + col;
                x_out[off] = __float2bfloat16_rn(__bfloat162float(h_mid[off]) + a0);
            }
        }
    }
}

static int get_coop_grid_x_v80(const void* fn, int dev, int threads_per_block, int slot) {
    static int cached_grid[8][16] = {{0}};
    static int cached_tpb[8][16] = {{0}};
    if (dev >= 0 && dev < 16 && cached_tpb[slot][dev] == threads_per_block && cached_grid[slot][dev] > 0) {
        return cached_grid[slot][dev];
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    int max_blk_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk_sm, fn, threads_per_block, 0);
    int gx = std::max(1, max_blk_sm * prop.multiProcessorCount);
    if (slot <= 1 || slot >= 4) gx = std::min(gx, std::max(1, 2048 / std::max(1, threads_per_block / 32)));
    if (dev >= 0 && dev < 16) {
        cached_grid[slot][dev] = gx;
        cached_tpb[slot][dev] = threads_per_block;
    }
    return gx;
}

static void launch_a_attn_dispatch_v80(
    Phase2BTreeArgsV80& ta, Phase2BM67ArgsV80& m67, bool use_m67,
    torch::Tensor x_in, torch::Tensor rms_w, torch::Tensor w_qkv, torch::Tensor b_qkv,
    torch::Tensor w_o, torch::Tensor cos_tab, torch::Tensor sin_tab, torch::Tensor row_lens,
    torch::Tensor x_norm_sc, torch::Tensor q_rot_sc, torch::Tensor attn_sc, torch::Tensor h_mid_out,
    torch::Tensor kv_tmp_sc, torch::Tensor split_sc, torch::Tensor fr_idx_sc, torch::Tensor fr_ub_sc,
    torch::Tensor head_b_open,
    int64_t B, int64_t T_new, int64_t D_model, int64_t H_q, int64_t b_open, int64_t t_cross,
    int64_t force_sparse, int64_t use_int8, int64_t has_bias,
    double rms_eps, double attn_scale, int64_t threads_per_block
) {
    int dev = x_in.get_device();
    auto p_x = reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr());
    auto p_rw = reinterpret_cast<const __nv_bfloat16*>(rms_w.data_ptr());
    auto p_qkv = reinterpret_cast<const __nv_bfloat16*>(w_qkv.data_ptr());
    auto p_bqkv = has_bias ? reinterpret_cast<const __nv_bfloat16*>(b_qkv.data_ptr()) : nullptr;
    auto p_wo = reinterpret_cast<const __nv_bfloat16*>(w_o.data_ptr());
    auto p_cos = cos_tab.data_ptr<float>();
    auto p_sin = sin_tab.data_ptr<float>();
    auto p_rl = row_lens.data_ptr<int64_t>();
    auto p_xn = reinterpret_cast<__nv_bfloat16*>(x_norm_sc.data_ptr());
    auto p_qr = reinterpret_cast<__nv_bfloat16*>(q_rot_sc.data_ptr());
    auto p_at = reinterpret_cast<__nv_bfloat16*>(attn_sc.data_ptr());
    auto p_hm = reinterpret_cast<__nv_bfloat16*>(h_mid_out.data_ptr());
    auto p_kvt = use_int8 ? kv_tmp_sc.data_ptr<float>() : nullptr;
    auto p_sp = (split_sc.numel() > 0) ? split_sc.data_ptr<float>() : nullptr;
    auto p_fri = fr_idx_sc.data_ptr<int32_t>();
    auto p_fru = fr_ub_sc.data_ptr<float>();
    auto p_hbo = (head_b_open.numel() >= H_q) ? head_b_open.data_ptr<int32_t>() : nullptr;
    int iB = (int)B, iTn = (int)T_new, iDm = (int)D_model, iHq = (int)H_q;
    int iBo = (int)b_open, iTc = (int)t_cross, iFs = (int)force_sparse, iHb = (int)has_bias;
    float fEps = (float)rms_eps, fSc = (float)attn_scale;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    dim3 block((int)threads_per_block, 1, 1);
    cudaError_t err;
    if (B * T_new == 1) {
        const void* fn = use_m67 ? (const void*)chord_v80_launch_a_decode_m1_kernel<true>
                                 : (const void*)chord_v80_launch_a_decode_m1_kernel<false>;
        int gx = get_coop_grid_x_v80(fn, dev, (int)threads_per_block, use_m67 ? 4 : 0);
        dim3 grid(gx, 1, 1);
        void* args[] = {
            &ta, &m67, &p_x, &p_rw, &p_qkv, &p_bqkv, &p_wo, &p_cos, &p_sin,
            &p_rl, &p_xn, &p_qr, &p_at, &p_hm, &p_kvt, &p_sp, &p_fri, &p_fru, &p_hbo,
            &iDm, &iHq, &iBo, &iTc, &iFs, &iHb, &fEps, &fSc
        };
        err = cudaLaunchCooperativeKernel(fn, grid, block, args, 0, stream);
    } else {
        const void* fn = use_m67 ? (const void*)chord_v80_launch_a_prefill_kernel<true>
                                 : (const void*)chord_v80_launch_a_prefill_kernel<false>;
        int gx = get_coop_grid_x_v80(fn, dev, (int)threads_per_block, use_m67 ? 5 : 1);
        dim3 grid(gx, 1, 1);
        void* args[] = {
            &ta, &m67, &p_x, &p_rw, &p_qkv, &p_bqkv, &p_wo, &p_cos, &p_sin,
            &p_rl, &p_xn, &p_qr, &p_at, &p_hm, &p_kvt, &p_fri, &p_fru, &p_hbo,
            &iB, &iTn, &iDm, &iHq, &iBo, &iTc, &iFs, &iHb, &fEps, &fSc
        };
        err = cudaLaunchCooperativeKernel(fn, grid, block, args, 0, stream);
    }
    TORCH_CHECK(err == cudaSuccess, "Launch A cooperative kernel failed: ", cudaGetErrorString(err));
}

static Phase2BTreeArgsV80 fill_tree_args_v80(
    torch::Tensor k_buf_bf16, torch::Tensor v_buf_bf16, torch::Tensor k_buf_i8, torch::Tensor v_buf_i8,
    torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor counts, torch::Tensor k_min, torch::Tensor k_max,
    torch::Tensor k_mean, torch::Tensor v_sum, torch::Tensor radius, torch::Tensor rho_perp, torch::Tensor v_norm_max,
    torch::Tensor kp_min, torch::Tensor kp_max, torch::Tensor r_par, torch::Tensor r_perp, torch::Tensor r_full,
    torch::Tensor r_proj_hi, torch::Tensor u_basis, torch::Tensor w_k_basis, torch::Tensor k_anchor,
    torch::Tensor k_kv_anchor, torch::Tensor v_kv_anchor, torch::Tensor lvl_offsets,
    torch::Tensor slow_mask, torch::Tensor slow_active,
    int64_t H_kv, int64_t D_head, int64_t Max_T, int64_t sink_len, int64_t local_win, int64_t page_sz,
    int64_t num_levels, int64_t n_nodes, int64_t cross_off, int64_t min_cross_lvl, int64_t rank_r,
    int64_t key_rank_r, int64_t beam_width, int64_t max_splits, int64_t use_int8, double proj_err_thresh
) {
    Phase2BTreeArgsV80 ta{};
    ta.k_bf16 = use_int8 ? nullptr : reinterpret_cast<__nv_bfloat16*>(k_buf_bf16.data_ptr());
    ta.v_bf16 = use_int8 ? nullptr : reinterpret_cast<__nv_bfloat16*>(v_buf_bf16.data_ptr());
    ta.k_i8 = use_int8 ? k_buf_i8.data_ptr<int8_t>() : nullptr;
    ta.v_i8 = use_int8 ? v_buf_i8.data_ptr<int8_t>() : nullptr;
    ta.k_sc = use_int8 ? k_scale.data_ptr<float>() : nullptr;
    ta.v_sc = use_int8 ? v_scale.data_ptr<float>() : nullptr;
    ta.counts = counts.data_ptr<float>();
    ta.k_min = reinterpret_cast<__nv_bfloat16*>(k_min.data_ptr());
    ta.k_max = reinterpret_cast<__nv_bfloat16*>(k_max.data_ptr());
    ta.k_mean = k_mean.data_ptr<float>(); ta.v_sum = v_sum.data_ptr<float>();
    ta.radius = radius.data_ptr<float>(); ta.rho_perp = rho_perp.data_ptr<float>();
    ta.v_norm_max = v_norm_max.data_ptr<float>();
    ta.kp_min = (kp_min.numel() > 0) ? reinterpret_cast<__nv_bfloat16*>(kp_min.data_ptr()) : nullptr;
    ta.kp_max = (kp_max.numel() > 0) ? reinterpret_cast<__nv_bfloat16*>(kp_max.data_ptr()) : nullptr;
    ta.r_par = (r_par.numel() > 0) ? r_par.data_ptr<float>() : nullptr;
    ta.r_perp = (r_perp.numel() > 0) ? r_perp.data_ptr<float>() : nullptr;
    ta.r_full = (r_full.numel() > 0) ? r_full.data_ptr<float>() : nullptr;
    ta.r_proj_hi = (r_proj_hi.numel() > 0) ? r_proj_hi.data_ptr<float>() : nullptr;
    ta.u_basis = u_basis.data_ptr<float>();
    ta.w_k_basis = (w_k_basis.numel() > 0) ? w_k_basis.data_ptr<float>() : nullptr;
    ta.k_anchor = (k_anchor.numel() > 0) ? k_anchor.data_ptr<float>() : nullptr;
    ta.k_kv_anchor = (k_kv_anchor.numel() > 0) ? k_kv_anchor.data_ptr<float>() : nullptr;
    ta.v_kv_anchor = (v_kv_anchor.numel() > 0) ? v_kv_anchor.data_ptr<float>() : nullptr;
    ta.lvl_offsets = lvl_offsets.data_ptr<int64_t>();
    ta.slow_mask = (slow_mask.numel() >= num_levels * D_head) ? slow_mask.data_ptr<int8_t>() : nullptr;
    ta.slow_active = (slow_active.numel() >= num_levels) ? slow_active.data_ptr<int8_t>() : nullptr;
    ta.H_kv = (int)H_kv; ta.D_head = (int)D_head; ta.Max_T = (int)Max_T;
    ta.sink_len = (int)sink_len; ta.local_win = (int)local_win; ta.page_sz = (int)page_sz;
    ta.num_levels = (int)num_levels; ta.n_nodes = (int)n_nodes;
    ta.cross_off = (int)cross_off; ta.min_cross_lvl = (int)min_cross_lvl;
    ta.rank_r = (int)rank_r; ta.key_rank_r = (int)key_rank_r;
    ta.beam_width = (int)beam_width; ta.max_splits = (int)max_splits;
    ta.use_int8 = (int)use_int8; ta.proj_err_thresh = (float)proj_err_thresh;
    return ta;
}

void launch_a_attn_v80(
    torch::Tensor x_in, torch::Tensor rms_w, torch::Tensor w_qkv, torch::Tensor b_qkv,
    torch::Tensor w_o, torch::Tensor cos_tab, torch::Tensor sin_tab,
    torch::Tensor k_buf_bf16, torch::Tensor v_buf_bf16,
    torch::Tensor k_buf_i8, torch::Tensor v_buf_i8,
    torch::Tensor k_scale, torch::Tensor v_scale,
    torch::Tensor counts, torch::Tensor k_min, torch::Tensor k_max,
    torch::Tensor k_mean, torch::Tensor v_sum, torch::Tensor radius,
    torch::Tensor rho_perp, torch::Tensor v_norm_max,
    torch::Tensor kp_min, torch::Tensor kp_max, torch::Tensor r_par, torch::Tensor r_perp, torch::Tensor r_full,
    torch::Tensor r_proj_hi, torch::Tensor u_basis, torch::Tensor w_k_basis, torch::Tensor k_anchor,
    torch::Tensor k_kv_anchor, torch::Tensor v_kv_anchor, torch::Tensor lvl_offsets, torch::Tensor row_lens,
    torch::Tensor x_norm_sc, torch::Tensor q_rot_sc, torch::Tensor attn_sc, torch::Tensor h_mid_out,
    torch::Tensor kv_tmp_sc, torch::Tensor split_sc, torch::Tensor fr_idx_sc, torch::Tensor fr_ub_sc,
    torch::Tensor head_b_open, torch::Tensor slow_mask, torch::Tensor slow_active,
    int64_t B, int64_t T_new, int64_t D_model, int64_t H_q, int64_t H_kv, int64_t D_head, int64_t Max_T,
    int64_t sink_len, int64_t local_win, int64_t page_sz, int64_t num_levels, int64_t n_nodes,
    int64_t cross_off, int64_t min_cross_lvl, int64_t rank_r, int64_t key_rank_r,
    int64_t beam_width, int64_t b_open, int64_t max_splits,
    int64_t t_cross, int64_t force_sparse, int64_t use_int8, int64_t has_bias,
    double rms_eps, double attn_scale, double proj_err_thresh, int64_t threads_per_block
) {
    Phase2BTreeArgsV80 ta = fill_tree_args_v80(
        k_buf_bf16, v_buf_bf16, k_buf_i8, v_buf_i8, k_scale, v_scale, counts, k_min, k_max, k_mean, v_sum,
        radius, rho_perp, v_norm_max, kp_min, kp_max, r_par, r_perp, r_full, r_proj_hi, u_basis, w_k_basis,
        k_anchor, k_kv_anchor, v_kv_anchor, lvl_offsets, slow_mask, slow_active,
        H_kv, D_head, Max_T, sink_len, local_win, page_sz, num_levels, n_nodes, cross_off, min_cross_lvl,
        rank_r, key_rank_r, beam_width, max_splits, use_int8, proj_err_thresh
    );
    Phase2BM67ArgsV80 m67{};
    launch_a_attn_dispatch_v80(
        ta, m67, false, x_in, rms_w, w_qkv, b_qkv, w_o, cos_tab, sin_tab, row_lens,
        x_norm_sc, q_rot_sc, attn_sc, h_mid_out, kv_tmp_sc, split_sc, fr_idx_sc, fr_ub_sc, head_b_open,
        B, T_new, D_model, H_q, b_open, t_cross, force_sparse, use_int8, has_bias,
        rms_eps, attn_scale, threads_per_block
    );
}

void launch_a_attn_m67_v80(
    torch::Tensor x_in, torch::Tensor rms_w, torch::Tensor w_qkv, torch::Tensor b_qkv,
    torch::Tensor w_o, torch::Tensor cos_tab, torch::Tensor sin_tab,
    torch::Tensor k_buf_bf16, torch::Tensor v_buf_bf16,
    torch::Tensor k_buf_i8, torch::Tensor v_buf_i8,
    torch::Tensor k_scale, torch::Tensor v_scale,
    torch::Tensor counts, torch::Tensor k_min, torch::Tensor k_max,
    torch::Tensor k_mean, torch::Tensor v_sum, torch::Tensor radius,
    torch::Tensor rho_perp, torch::Tensor v_norm_max,
    torch::Tensor kp_min, torch::Tensor kp_max, torch::Tensor r_par, torch::Tensor r_perp, torch::Tensor r_full,
    torch::Tensor r_proj_hi, torch::Tensor u_basis, torch::Tensor w_k_basis, torch::Tensor k_anchor,
    torch::Tensor k_kv_anchor, torch::Tensor v_kv_anchor, torch::Tensor lvl_offsets, torch::Tensor row_lens,
    torch::Tensor x_norm_sc, torch::Tensor q_rot_sc, torch::Tensor attn_sc, torch::Tensor h_mid_out,
    torch::Tensor kv_tmp_sc, torch::Tensor split_sc, torch::Tensor fr_idx_sc, torch::Tensor fr_ub_sc,
    torch::Tensor head_b_open, torch::Tensor slow_mask, torch::Tensor slow_active,
    torch::Tensor pair_r, torch::Tensor pair_rho, torch::Tensor cov_proj, torch::Tensor var_perp,
    torch::Tensor band_tbl, torch::Tensor band_has_slow,
    int64_t B, int64_t T_new, int64_t D_model, int64_t H_q, int64_t H_kv, int64_t D_head, int64_t Max_T,
    int64_t sink_len, int64_t local_win, int64_t page_sz, int64_t num_levels, int64_t n_nodes,
    int64_t cross_off, int64_t min_cross_lvl, int64_t rank_r, int64_t key_rank_r,
    int64_t beam_width, int64_t b_open, int64_t max_splits,
    int64_t t_cross, int64_t force_sparse, int64_t use_int8, int64_t has_bias,
    double rms_eps, double attn_scale, double proj_err_thresh,
    double tail_eps, int64_t use_bennett, int64_t use_hybrid, int64_t threads_per_block
) {
    Phase2BTreeArgsV80 ta = fill_tree_args_v80(
        k_buf_bf16, v_buf_bf16, k_buf_i8, v_buf_i8, k_scale, v_scale, counts, k_min, k_max, k_mean, v_sum,
        radius, rho_perp, v_norm_max, kp_min, kp_max, r_par, r_perp, r_full, r_proj_hi, u_basis, w_k_basis,
        k_anchor, k_kv_anchor, v_kv_anchor, lvl_offsets, slow_mask, slow_active,
        H_kv, D_head, Max_T, sink_len, local_win, page_sz, num_levels, n_nodes, cross_off, min_cross_lvl,
        rank_r, key_rank_r, beam_width, max_splits, use_int8, proj_err_thresh
    );
    Phase2BM67ArgsV80 m67{};
    m67.pair_r = (pair_r.numel() > 0) ? reinterpret_cast<__nv_bfloat16*>(pair_r.data_ptr()) : nullptr;
    m67.pair_rho = (pair_rho.numel() > 0) ? reinterpret_cast<__nv_bfloat16*>(pair_rho.data_ptr()) : nullptr;
    m67.cov_proj = (cov_proj.numel() > 0) ? cov_proj.data_ptr<float>() : nullptr;
    m67.var_perp = (var_perp.numel() > 0) ? var_perp.data_ptr<float>() : nullptr;
    m67.band_tbl = band_tbl.data_ptr<int8_t>(); m67.band_has_slow = band_has_slow.data_ptr<int8_t>();
    m67.tail_eps = (float)tail_eps; m67.use_bennett = (int)use_bennett; m67.use_hybrid = (int)use_hybrid;
    launch_a_attn_dispatch_v80(
        ta, m67, true, x_in, rms_w, w_qkv, b_qkv, w_o, cos_tab, sin_tab, row_lens,
        x_norm_sc, q_rot_sc, attn_sc, h_mid_out, kv_tmp_sc, split_sc, fr_idx_sc, fr_ub_sc, head_b_open,
        B, T_new, D_model, H_q, b_open, t_cross, force_sparse, use_int8, has_bias,
        rms_eps, attn_scale, threads_per_block
    );
}

void launch_a_tree_only_v80(
    torch::Tensor k_buf_bf16, torch::Tensor v_buf_bf16, torch::Tensor k_buf_i8, torch::Tensor v_buf_i8,
    torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor counts, torch::Tensor k_min, torch::Tensor k_max,
    torch::Tensor k_mean, torch::Tensor v_sum, torch::Tensor radius, torch::Tensor rho_perp, torch::Tensor v_norm_max,
    torch::Tensor kp_min, torch::Tensor kp_max, torch::Tensor r_par, torch::Tensor r_perp, torch::Tensor r_full,
    torch::Tensor r_proj_hi, torch::Tensor u_basis, torch::Tensor w_k_basis, torch::Tensor k_anchor,
    torch::Tensor k_kv_anchor, torch::Tensor v_kv_anchor, torch::Tensor lvl_offsets,
    torch::Tensor slow_mask, torch::Tensor slow_active,
    torch::Tensor pair_r, torch::Tensor pair_rho, torch::Tensor cov_proj, torch::Tensor var_perp,
    torch::Tensor band_tbl, torch::Tensor band_has_slow,
    int64_t B, int64_t old_len0, int64_t new_len0, int64_t H_kv, int64_t D_head, int64_t Max_T,
    int64_t sink_len, int64_t local_win, int64_t page_sz, int64_t num_levels, int64_t n_nodes,
    int64_t cross_off, int64_t min_cross_lvl, int64_t rank_r, int64_t key_rank_r,
    int64_t use_int8, int64_t use_m67, int64_t threads_per_block
) {
    int dev = counts.get_device();
    Phase2BTreeArgsV80 ta = fill_tree_args_v80(
        k_buf_bf16, v_buf_bf16, k_buf_i8, v_buf_i8, k_scale, v_scale, counts, k_min, k_max, k_mean, v_sum,
        radius, rho_perp, v_norm_max, kp_min, kp_max, r_par, r_perp, r_full, r_proj_hi, u_basis, w_k_basis,
        k_anchor, k_kv_anchor, v_kv_anchor, lvl_offsets, slow_mask, slow_active,
        H_kv, D_head, Max_T, sink_len, local_win, page_sz, num_levels, n_nodes, cross_off, min_cross_lvl,
        rank_r, key_rank_r, 4, 0, use_int8, 0.25
    );
    Phase2BM67ArgsV80 m67{};
    if (use_m67) {
        m67.pair_r = (pair_r.numel() > 0) ? reinterpret_cast<__nv_bfloat16*>(pair_r.data_ptr()) : nullptr;
        m67.pair_rho = (pair_rho.numel() > 0) ? reinterpret_cast<__nv_bfloat16*>(pair_rho.data_ptr()) : nullptr;
        m67.cov_proj = (cov_proj.numel() > 0) ? cov_proj.data_ptr<float>() : nullptr;
        m67.var_perp = (var_perp.numel() > 0) ? var_perp.data_ptr<float>() : nullptr;
        m67.band_tbl = band_tbl.data_ptr<int8_t>(); m67.band_has_slow = band_has_slow.data_ptr<int8_t>();
    }
    int iB = (int)B; int64_t iO = old_len0, iN = new_len0;
    const void* fn = use_m67 ? (const void*)chord_v80_update_tree_only_kernel<true>
                             : (const void*)chord_v80_update_tree_only_kernel<false>;
    int gx = get_coop_grid_x_v80(fn, dev, (int)threads_per_block, use_m67 ? 7 : 6);
    dim3 grid(gx, 1, 1), block((int)threads_per_block, 1, 1);
    void* args[] = {&ta, &m67, &iB, &iO, &iN};
    cudaError_t err = cudaLaunchCooperativeKernel(fn, grid, block, args, 0, at::cuda::getCurrentCUDAStream(dev));
    TORCH_CHECK(err == cudaSuccess, "Tree-only cooperative kernel failed: ", cudaGetErrorString(err));
}

void launch_b_mlp_v80(
    torch::Tensor h_mid, torch::Tensor rms_w,
    torch::Tensor w_gate, torch::Tensor w_up, torch::Tensor w_down,
    torch::Tensor h_norm_sc, torch::Tensor act_sc, torch::Tensor x_out,
    int64_t M, int64_t D_model, int64_t D_ff, double rms_eps, int64_t threads_per_block
) {
    int dev = h_mid.get_device();
    auto p_hm = reinterpret_cast<const __nv_bfloat16*>(h_mid.data_ptr());
    auto p_rw = reinterpret_cast<const __nv_bfloat16*>(rms_w.data_ptr());
    auto p_wg = reinterpret_cast<const __nv_bfloat16*>(w_gate.data_ptr());
    auto p_wu = reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr());
    auto p_wd = reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr());
    auto p_hn = reinterpret_cast<__nv_bfloat16*>(h_norm_sc.data_ptr());
    auto p_ac = reinterpret_cast<__nv_bfloat16*>(act_sc.data_ptr());
    auto p_xo = reinterpret_cast<__nv_bfloat16*>(x_out.data_ptr());
    int iM = (int)M, iDm = (int)D_model, iDf = (int)D_ff;
    float fEps = (float)rms_eps;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    dim3 block((int)threads_per_block, 1, 1);
    cudaError_t err;
    if (M == 1) {
        int gx = get_coop_grid_x_v80((const void*)chord_v80_launch_b_decode_m1_kernel, dev, (int)threads_per_block, 2);
        dim3 grid(gx, 1, 1);
        void* args[] = {&p_hm, &p_rw, &p_wg, &p_wu, &p_wd, &p_hn, &p_ac, &p_xo, &iDm, &iDf, &fEps};
        err = cudaLaunchCooperativeKernel((void*)chord_v80_launch_b_decode_m1_kernel, grid, block, args, 0, stream);
    } else {
        int gx = get_coop_grid_x_v80((const void*)chord_v80_launch_b_prefill_kernel, dev, (int)threads_per_block, 3);
        dim3 grid(gx, 1, 1);
        void* args[] = {&p_hm, &p_rw, &p_wg, &p_wu, &p_wd, &p_hn, &p_ac, &p_xo, &iM, &iDm, &iDf, &fEps};
        err = cudaLaunchCooperativeKernel((void*)chord_v80_launch_b_prefill_kernel, grid, block, args, 0, stream);
    }
    TORCH_CHECK(err == cudaSuccess, "Launch B cooperative kernel failed: ", cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_a_attn_v80", &launch_a_attn_v80, "Phase 2B Launch A Cooperative Attention Megakernel");
    m.def("launch_a_attn_m67_v80", &launch_a_attn_m67_v80, "Phase 2B Launch A #67/#68 Attention Megakernel");
    m.def("launch_a_tree_only_v80", &launch_a_tree_only_v80, "Phase 2B Stage A1c Dyadic Tree-Only Kernel");
    m.def("launch_b_mlp_v80", &launch_b_mlp_v80, "Phase 2B Launch B Cooperative SwiGLU MLP Megakernel");
}
'''

CUDA_PHASE2B_MEGAKERNEL_SRC: str = (
    CUDA_HELPERS_SRC
    + CUDA_SPARSE_M63_SRC
    + CUDA_M67_M68_SRC
    + CUDA_LAUNCH_A_DECODE_SRC
    + CUDA_LAUNCH_A_PREFILL_SRC
    + _CUDA_LAUNCH_B_AND_BINDINGS_SRC
)


def load_cuda_megakernel_ext_v80(*, max_regs: int = 80, verbose: bool = False) -> Any | None:
    """JIT-compile & cache the Phase 2B CUDA C++ cooperative megakernels (0 .f64, <= max_regs, 0 spills)."""
    if _is_fake_mode_active() or not torch.cuda.is_available():
        return None
    src_hash = hashlib.sha256(CUDA_PHASE2B_MEGAKERNEL_SRC.encode("utf-8")).hexdigest()[:16]
    key = (src_hash, int(max_regs))
    cached = _EXT_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        from torch.utils.cpp_extension import load_inline
    except Exception:
        return None
    build_dir = Path(tempfile.gettempdir()) / f"chord_v80_p2b_mega_{src_hash}_r{int(max_regs)}"
    build_dir.mkdir(parents=True, exist_ok=True)
    ext = load_inline(
        name=f"chord_v80_p2b_mega_{src_hash}_r{int(max_regs)}",
        cpp_sources="",
        cuda_sources=CUDA_PHASE2B_MEGAKERNEL_SRC,
        extra_cuda_cflags=[
            "-O3",
            f"--maxrregcount={int(max_regs)}",
            "-Xptxas=-v,-warn-spills",
            "--expt-relaxed-constexpr",
        ],
        build_directory=str(build_dir),
        verbose=verbose,
        with_cuda=True,
    )
    _EXT_CACHE[key] = ext
    return ext
