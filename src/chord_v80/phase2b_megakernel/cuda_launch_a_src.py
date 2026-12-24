# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CUDA C++ Phase 2B Launch A Prefill Cooperative Megakernel (M>1, BF16 WMMA Tensor Cores + Stage A1c Tree)."""

from __future__ import annotations

__all__ = [
    "CUDA_LAUNCH_A_PREFILL_SRC",
]

CUDA_LAUNCH_A_PREFILL_SRC: str = r'''
// =================================================================================================
// LAUNCH A (PREFILL M>1): 1 Cooperative Megakernel for ALL of Attention Prefill!
// - __grid_constant__ Phase2BTreeArgsV80 ta replaces 41 params (0 SMEM copy, 0 ABI spills!)
// - BF16 Tensor Core 64x32 CTA SMEM-Tiled WMMA + 16x16 & scalar tails
// - In-Kernel RoPE + BF16/INT8 KV Append + Stage A1c Dyadic Tree Update + Stage A2 Attention!
// =================================================================================================
template <bool USE_M67>
__global__ void chord_v80_launch_a_prefill_kernel(
    const CHORD_GRID_CONST Phase2BTreeArgsV80 ta,
    const CHORD_GRID_CONST Phase2BM67ArgsV80 m67,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ rms_w,
    const __nv_bfloat16* __restrict__ w_qkv,
    const __nv_bfloat16* __restrict__ b_qkv,
    const __nv_bfloat16* __restrict__ w_o,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int64_t* __restrict__ row_lens,
    __nv_bfloat16* __restrict__ x_norm_sc,
    __nv_bfloat16* __restrict__ q_rot_sc,
    __nv_bfloat16* __restrict__ attn_sc,
    __nv_bfloat16* __restrict__ h_mid_out,
    float* __restrict__ kv_tmp_sc,
    int32_t* __restrict__ fr_idx_sc,
    float* __restrict__ fr_ub_sc,
    const int32_t* __restrict__ head_b_open,
    int B, int T_new, int D_model, int H_q, int b_open, int t_cross, int force_sparse, int has_bias,
    float rms_eps, float attn_scale
) {
    cg::grid_group grid = cg::this_grid();
    const int tid = threadIdx.x, lane = tid & 31, warp_in_cta = tid >> 5, warps_per_cta = blockDim.x >> 5;
    const int g_warp = blockIdx.x * warps_per_cta + warp_in_cta, total_warps = gridDim.x * warps_per_cta;
    const int H_kv = ta.H_kv, D_head = ta.D_head, Max_T = ta.Max_T, use_int8 = ta.use_int8;
    const int M = B * T_new, Q_dim = H_q * D_head, KV_dim = H_kv * D_head, QKV_dim = Q_dim + 2 * KV_dim;
    const int half_d = D_head >> 1, g_rep = H_q / H_kv;

    alignas(16) __shared__ float s_wmma[8][256];
    alignas(16) __shared__ __nv_bfloat16 sA_pf[64 * 16];
    alignas(16) __shared__ __nv_bfloat16 sB_pf[32 * 16];
    float* s_tile = s_wmma[warp_in_cta & 7];
    const int64_t old_len0 = ld_coherent_i64(&row_lens[0]);
    const int64_t new_len0 = old_len0 + (int64_t)T_new;

    // ---- Stage A1a: RMSNorm(x_in) -> x_norm_sc ----
    for (int m = g_warp; m < M; m += total_warps) {
        const __nv_bfloat16* xr = x_in + (int64_t)m * D_model;
        __nv_bfloat16* xn = x_norm_sc + (int64_t)m * D_model;
        float sq = 0.0f;
        for (int d = lane; d < D_model; d += 32) {
            float v = __bfloat162float(xr[d]);
            sq = fmaf(v, v, sq);
        }
        float inv_rms = rsqrtf(warp_sum_f32(sq) / (float)D_model + rms_eps);
        for (int d = lane; d < D_model; d += 32) {
            xn[d] = __float2bfloat16_rn(__bfloat162float(xr[d]) * inv_rms * __bfloat162float(rms_w[d]));
        }
    }
    grid.sync();

    // ---- Stage A1b-i: QKV GEMM via 64x32 CTA SMEM-Tiled WMMA (+ 16x16 & scalar tails) ----
    const bool can_cta_qkv = (blockDim.x == 256) && ((D_model & 15) == 0) && ((QKV_dim & 31) == 0) && (M >= 64);
    const int m_cta = can_cta_qkv ? (M & ~63) : 0;
    const bool can_wmma_qkv = ((D_model & 15) == 0) && ((QKV_dim & 15) == 0) && (M >= 16);
    const int m_wmma = can_wmma_qkv ? (M & ~15) : 0;
    const int64_t v_stride = (int64_t)M * KV_dim;
    if (m_cta > 0) {
        const int n_mc = m_cta >> 6, n_nc = QKV_dim >> 5;
        const int64_t tot_ctas = (int64_t)n_mc * n_nc;
        const int wm = warp_in_cta >> 1, wn = warp_in_cta & 1;
        for (int64_t ct = blockIdx.x; ct < tot_ctas; ct += gridDim.x) {
            const int m0 = ((int)(ct % n_mc)) << 6, n0 = ((int)(ct / n_mc)) << 5;
            wmma_cta_64x32_bf16(x_norm_sc, w_qkv, m0, n0, D_model, sA_pf, sB_pf, s_tile, tid, warp_in_cta, lane);
            const int bm = m0 + (wm << 4), bn = n0 + (wn << 4);
            for (int e = lane; e < 256; e += 32) {
                const int m = bm + (e >> 4), col = bn + (e & 15);
                float val = s_tile[e] + (has_bias ? __bfloat162float(b_qkv[col]) : 0.0f);
                if (col < Q_dim) {
                    q_rot_sc[(int64_t)m * Q_dim + col] = __float2bfloat16_rn(val);
                } else if (col < Q_dim + KV_dim) {
                    const int kcol = col - Q_dim;
                    if (!use_int8) {
                        const int b = m / T_new, ti = m % T_new, hkv = kcol / D_head, d = kcol % D_head;
                        const int64_t pos = row_lens[b] + ti;
                        ta.k_bf16[(((int64_t)b * H_kv + hkv) * Max_T + pos) * D_head + d] = __float2bfloat16_rn(val);
                    } else {
                        kv_tmp_sc[(int64_t)m * KV_dim + kcol] = val;
                    }
                } else {
                    const int vcol = col - Q_dim - KV_dim;
                    if (!use_int8) {
                        const int b = m / T_new, ti = m % T_new, hkv = vcol / D_head, d = vcol % D_head;
                        const int64_t pos = row_lens[b] + ti;
                        ta.v_bf16[(((int64_t)b * H_kv + hkv) * Max_T + pos) * D_head + d] = __float2bfloat16_rn(val);
                    } else {
                        kv_tmp_sc[v_stride + (int64_t)m * KV_dim + vcol] = val;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (m_wmma > m_cta) {
        const int n_mt = (m_wmma - m_cta) >> 4, n_nt = QKV_dim >> 4;
        const int64_t tot_tiles = (int64_t)n_mt * n_nt;
        for (int64_t t_idx = g_warp; t_idx < tot_tiles; t_idx += total_warps) {
            const int mt = (int)(t_idx % n_mt), nt = (int)(t_idx / n_mt);
            const int m0 = m_cta + (mt << 4), n0 = nt << 4;
            wmma_tile_bf16_16x16(x_norm_sc, w_qkv, m0, n0, D_model, s_tile, lane);
            for (int e = lane; e < 256; e += 32) {
                const int m = m0 + (e >> 4), col = n0 + (e & 15);
                float val = s_tile[e] + (has_bias ? __bfloat162float(b_qkv[col]) : 0.0f);
                if (col < Q_dim) {
                    q_rot_sc[(int64_t)m * Q_dim + col] = __float2bfloat16_rn(val);
                } else if (col < Q_dim + KV_dim) {
                    const int kcol = col - Q_dim;
                    if (!use_int8) {
                        const int b = m / T_new, ti = m % T_new, hkv = kcol / D_head, d = kcol % D_head;
                        const int64_t pos = row_lens[b] + ti;
                        ta.k_bf16[(((int64_t)b * H_kv + hkv) * Max_T + pos) * D_head + d] = __float2bfloat16_rn(val);
                    } else {
                        kv_tmp_sc[(int64_t)m * KV_dim + kcol] = val;
                    }
                } else {
                    const int vcol = col - Q_dim - KV_dim;
                    if (!use_int8) {
                        const int b = m / T_new, ti = m % T_new, hkv = vcol / D_head, d = vcol % D_head;
                        const int64_t pos = row_lens[b] + ti;
                        ta.v_bf16[(((int64_t)b * H_kv + hkv) * Max_T + pos) * D_head + d] = __float2bfloat16_rn(val);
                    } else {
                        kv_tmp_sc[v_stride + (int64_t)m * KV_dim + vcol] = val;
                    }
                }
            }
        }
    }
    const int m_rem = M - m_wmma;
    if (m_rem > 0) {
        const int64_t tot_rem = (int64_t)m_rem * QKV_dim;
        for (int64_t idx = g_warp; idx < tot_rem; idx += total_warps) {
            const int col = (int)(idx % QKV_dim), m = m_wmma + (int)(idx / QKV_dim);
            float val = dot_bf16_vec8(x_norm_sc + (int64_t)m * D_model, w_qkv + (int64_t)col * D_model, D_model, lane);
            if (lane == 0) {
                if (has_bias) val += __bfloat162float(b_qkv[col]);
                if (col < Q_dim) {
                    q_rot_sc[(int64_t)m * Q_dim + col] = __float2bfloat16_rn(val);
                } else if (col < Q_dim + KV_dim) {
                    const int kcol = col - Q_dim;
                    if (!use_int8) {
                        const int b = m / T_new, ti = m % T_new, hkv = kcol / D_head, d = kcol % D_head;
                        const int64_t pos = row_lens[b] + ti;
                        ta.k_bf16[(((int64_t)b * H_kv + hkv) * Max_T + pos) * D_head + d] = __float2bfloat16_rn(val);
                    } else {
                        kv_tmp_sc[(int64_t)m * KV_dim + kcol] = val;
                    }
                } else {
                    const int vcol = col - Q_dim - KV_dim;
                    if (!use_int8) {
                        const int b = m / T_new, ti = m % T_new, hkv = vcol / D_head, d = vcol % D_head;
                        const int64_t pos = row_lens[b] + ti;
                        ta.v_bf16[(((int64_t)b * H_kv + hkv) * Max_T + pos) * D_head + d] = __float2bfloat16_rn(val);
                    } else {
                        kv_tmp_sc[v_stride + (int64_t)m * KV_dim + vcol] = val;
                    }
                }
            }
        }
    }
    grid.sync();

    // ---- Stage A1b-ii: In-Place Half-Split RoPE on Q & K (+ INT8 Quantize if use_int8) ----
    const int n_q_heads_m = M * H_q;
    for (int idx = g_warp; idx < n_q_heads_m; idx += total_warps) {
        const int hq = idx % H_q, m = idx / H_q;
        __nv_bfloat16* qp = q_rot_sc + (int64_t)m * Q_dim + hq * D_head;
        for (int d0 = lane; d0 < half_d; d0 += 32) {
            const float q0 = __bfloat162float(qp[d0]), q1 = __bfloat162float(qp[d0 + half_d]);
            const float c = cos_tab[(int64_t)m * half_d + d0], s = sin_tab[(int64_t)m * half_d + d0];
            qp[d0] = __float2bfloat16_rn(fmaf(q0, c, -q1 * s));
            qp[d0 + half_d] = __float2bfloat16_rn(fmaf(q1, c, q0 * s));
        }
    }
    const int n_kv_heads_m = M * H_kv;
    for (int idx = g_warp; idx < n_kv_heads_m; idx += total_warps) {
        const int hkv = idx % H_kv, m = idx / H_kv;
        const int b = m / T_new, ti = m % T_new;
        const int64_t pos = row_lens[b] + ti;
        const int64_t kv_off = (((int64_t)b * H_kv + hkv) * Max_T + pos) * D_head;
        const int64_t sc_off = ((int64_t)b * H_kv + hkv) * Max_T + pos;
        const float* ka = (ta.k_kv_anchor != nullptr) ? (ta.k_kv_anchor + (int64_t)hkv * D_head) : nullptr;
        const float* va = (ta.v_kv_anchor != nullptr) ? (ta.v_kv_anchor + (int64_t)hkv * D_head) : nullptr;
        if (!use_int8) {
            __nv_bfloat16* kp = ta.k_bf16 + kv_off;
            for (int d0 = lane; d0 < half_d; d0 += 32) {
                const float k0 = __bfloat162float(kp[d0]), k1 = __bfloat162float(kp[d0 + half_d]);
                const float c = cos_tab[(int64_t)m * half_d + d0], s = sin_tab[(int64_t)m * half_d + d0];
                kp[d0] = __float2bfloat16_rn(fmaf(k0, c, -k1 * s) - (ka ? ka[d0] : 0.0f));
                kp[d0 + half_d] = __float2bfloat16_rn(fmaf(k1, c, k0 * s) - (ka ? ka[d0 + half_d] : 0.0f));
            }
            if (va != nullptr) {
                __nv_bfloat16* vp = ta.v_bf16 + kv_off;
                for (int d = lane; d < D_head; d += 32) vp[d] = __float2bfloat16_rn(__bfloat162float(vp[d]) - va[d]);
            }
        } else {
            const int64_t tmp_base = ((int64_t)m * H_kv + hkv) * D_head;
            for (int d0 = lane; d0 < half_d; d0 += 32) {
                const float k0 = kv_tmp_sc[tmp_base + d0], k1 = kv_tmp_sc[tmp_base + d0 + half_d];
                const float c = cos_tab[(int64_t)m * half_d + d0], s = sin_tab[(int64_t)m * half_d + d0];
                kv_tmp_sc[tmp_base + d0] = fmaf(k0, c, -k1 * s) - (ka ? ka[d0] : 0.0f);
                kv_tmp_sc[tmp_base + d0 + half_d] = fmaf(k1, c, k0 * s) - (ka ? ka[d0 + half_d] : 0.0f);
            }
            if (va != nullptr) {
                for (int d = lane; d < D_head; d += 32) kv_tmp_sc[v_stride + tmp_base + d] -= va[d];
            }
            __syncwarp();
            float kl_max = 0.0f, vl_max = 0.0f;
            for (int d = lane; d < D_head; d += 32) {
                kl_max = fmaxf(kl_max, fabsf(kv_tmp_sc[tmp_base + d]));
                vl_max = fmaxf(vl_max, fabsf(kv_tmp_sc[v_stride + tmp_base + d]));
            }
            const float ks = fmaxf(warp_max_f32(kl_max) / 127.0f, 1.0e-8f);
            const float vs = fmaxf(warp_max_f32(vl_max) / 127.0f, 1.0e-8f);
            if (lane == 0) { ta.k_sc[sc_off] = ks; ta.v_sc[sc_off] = vs; }
            const float iks = 1.0f / ks, ivs = 1.0f / vs;
            for (int d = lane; d < D_head; d += 32) {
                ta.k_i8[kv_off + d] = (int8_t)fminf(127.0f, fmaxf(-127.0f, rintf(kv_tmp_sc[tmp_base + d] * iks)));
                ta.v_i8[kv_off + d] = (int8_t)fminf(
                    127.0f, fmaxf(-127.0f, rintf(kv_tmp_sc[v_stride + tmp_base + d] * ivs))
                );
            }
        }
    }
    grid.sync();

    if (blockIdx.x == 0 && tid < B) st_coherent_i64(&row_lens[tid], ld_coherent_i64(&row_lens[tid]) + T_new);
    grid.sync();

    // ---- Stage A1c: Standalone Leaf Key-Ball + Dyadic Tree Update (0 nested calls -> 0 spills!) ----
    update_leaf_key_env_m66_f32(&ta, g_warp, total_warps, lane, B, old_len0, new_len0);
    update_dyadic_tree_stage_a1c(&ta, g_warp, total_warps, lane, s_tile, B, old_len0, new_len0);
    if constexpr (USE_M67) {
        const int64_t p0_m67 = (old_len0 > ta.sink_len) ? ((old_len0 - ta.sink_len) / ta.page_sz) : 0;
        const int64_t p1_m67 = (new_len0 > ta.sink_len) ? ((new_len0 - ta.sink_len) / ta.page_sz) : 0;
        update_leaves_and_ancestors_m67_f32(grid, &ta, &m67, B, p0_m67, p1_m67, g_warp, total_warps, lane);
    }

    // ---- Stage A2: Causal Attention (Exact T<=T_cross OR O(log T) Lean #66 Quota66 + Secant-Minimax) ----
    const int d4 = lane << 2;
    const bool v4 = (d4 + 3 < D_head);
    const int n_queries = M * H_q;
    for (int qidx = g_warp; qidx < n_queries; qidx += total_warps) {
        const int hq = qidx % H_q, m = qidx / H_q;
        const int b = m / T_new, ti = m % T_new, hkv = hq / g_rep;
        const int64_t new_len = ld_coherent_i64(&row_lens[b]);
        const int64_t q_pos = (new_len - T_new) + ti;
        const __nv_bfloat16* qp = q_rot_sc + (int64_t)m * Q_dim + hq * D_head;
        __nv_bfloat16* op = attn_sc + (int64_t)m * Q_dim + hq * D_head;
        const int64_t kv_base = ((int64_t)b * H_kv + hkv) * Max_T;
        float q0 = v4 ? (__bfloat162float(qp[d4]) * attn_scale) : 0.0f;
        float q1 = v4 ? (__bfloat162float(qp[d4 + 1]) * attn_scale) : 0.0f;
        float q2 = v4 ? (__bfloat162float(qp[d4 + 2]) * attn_scale) : 0.0f;
        float q3 = v4 ? (__bfloat162float(qp[d4 + 3]) * attn_scale) : 0.0f;

        const bool use_exact = (!force_sparse) && (new_len <= (int64_t)t_cross);
        if (use_exact || q_pos < (int64_t)(ta.sink_len + ta.local_win + ta.page_sz)) {
            float m_acc = -INFINITY, z_acc = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            accum_exact_range_vec4_f32(
                0, q_pos + 1, kv_base, D_head, lane, use_int8,
                ta.k_bf16, ta.v_bf16, ta.k_i8, ta.v_i8, ta.k_sc, ta.v_sc,
                q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
            );
            const float inv_z = (z_acc > 0.0f) ? (1.0f / z_acc) : 0.0f;
            const float* va = (ta.v_kv_anchor != nullptr) ? (ta.v_kv_anchor + (int64_t)hkv * D_head) : nullptr;
            if (v4) {
                op[d4] = __float2bfloat16_rn(o0 * inv_z + (va ? va[d4] : 0.0f));
                op[d4 + 1] = __float2bfloat16_rn(o1 * inv_z + (va ? va[d4 + 1] : 0.0f));
                op[d4 + 2] = __float2bfloat16_rn(o2 * inv_z + (va ? va[d4 + 2] : 0.0f));
                op[d4 + 3] = __float2bfloat16_rn(o3 * inv_z + (va ? va[d4 + 3] : 0.0f));
            }
        } else {
            const int64_t bhkv_i = (int64_t)b * H_kv + hkv;
            const int b_op_hq = (head_b_open != nullptr) ? max(0, (int)head_b_open[hq]) : b_open;
            if constexpr (USE_M67) {
                run_m67_m68_sparse_frontier_f32(
                    &ta, &m67, q_pos, bhkv_i, kv_base, hkv, g_warp, b_op_hq, lane, s_tile,
                    fr_idx_sc, fr_ub_sc, qp, op, attn_scale, q0, q1, q2, q3
                );
            } else {
                const int64_t w_slot = (int64_t)(g_warp & 2047) * 1056LL;
                run_lean_m63_sparse_frontier_f32(
                    &ta, q_pos, bhkv_i, kv_base, hkv, b_op_hq, lane, s_tile,
                    fr_idx_sc, fr_ub_sc, w_slot, op, q0, q1, q2, q3
                );
            }
        }
    }
    grid.sync();

    // ---- Stage A3: O-Projection via 64x32 CTA SMEM-Tiled WMMA + Residual Add -> h_mid_out ----
    const bool can_cta_o = (blockDim.x == 256) && ((Q_dim & 15) == 0) && ((D_model & 31) == 0) && (M >= 64);
    const int m_cta_o = can_cta_o ? (M & ~63) : 0;
    const bool can_wmma_o = ((Q_dim & 15) == 0) && ((D_model & 15) == 0) && (M >= 16);
    const int m_wmma_o = can_wmma_o ? (M & ~15) : 0;
    if (m_cta_o > 0) {
        const int n_mc = m_cta_o >> 6, n_nc = D_model >> 5;
        const int64_t tot_ctas = (int64_t)n_mc * n_nc;
        const int wm = warp_in_cta >> 1, wn = warp_in_cta & 1;
        for (int64_t ct = blockIdx.x; ct < tot_ctas; ct += gridDim.x) {
            const int m0 = ((int)(ct % n_mc)) << 6, n0 = ((int)(ct / n_mc)) << 5;
            wmma_cta_64x32_bf16(attn_sc, w_o, m0, n0, Q_dim, sA_pf, sB_pf, s_tile, tid, warp_in_cta, lane);
            const int bm = m0 + (wm << 4), bn = n0 + (wn << 4);
            for (int e = lane; e < 256; e += 32) {
                const int64_t off = (int64_t)(bm + (e >> 4)) * D_model + (bn + (e & 15));
                h_mid_out[off] = __float2bfloat16_rn(__bfloat162float(x_in[off]) + s_tile[e]);
            }
            __syncthreads();
        }
    }
    if (m_wmma_o > m_cta_o) {
        const int n_mt = (m_wmma_o - m_cta_o) >> 4, n_nt = D_model >> 4;
        const int64_t tot_tiles = (int64_t)n_mt * n_nt;
        for (int64_t t_idx = g_warp; t_idx < tot_tiles; t_idx += total_warps) {
            const int mt = (int)(t_idx % n_mt), nt = (int)(t_idx / n_mt);
            const int m0 = m_cta_o + (mt << 4), n0 = nt << 4;
            wmma_tile_bf16_16x16(attn_sc, w_o, m0, n0, Q_dim, s_tile, lane);
            for (int e = lane; e < 256; e += 32) {
                const int64_t off = (int64_t)(m0 + (e >> 4)) * D_model + (n0 + (e & 15));
                h_mid_out[off] = __float2bfloat16_rn(__bfloat162float(x_in[off]) + s_tile[e]);
            }
        }
    }
    const int m_rem_o = M - m_wmma_o;
    if (m_rem_o > 0) {
        const int64_t tot_rem = (int64_t)m_rem_o * D_model;
        for (int64_t idx = g_warp; idx < tot_rem; idx += total_warps) {
            const int col = (int)(idx % D_model), m = m_wmma_o + (int)(idx / D_model);
            float a0 = dot_bf16_vec8(attn_sc + (int64_t)m * Q_dim, w_o + (int64_t)col * Q_dim, Q_dim, lane);
            if (lane == 0) {
                const int64_t off = (int64_t)m * D_model + col;
                h_mid_out[off] = __float2bfloat16_rn(__bfloat162float(x_in[off]) + a0);
            }
        }
    }
}

template <bool USE_M67>
__global__ void chord_v80_update_tree_only_kernel(
    const CHORD_GRID_CONST Phase2BTreeArgsV80 ta,
    const CHORD_GRID_CONST Phase2BM67ArgsV80 m67,
    int B, int64_t old_len0, int64_t new_len0
) {
    cg::grid_group grid = cg::this_grid();
    const int tid = threadIdx.x, lane = tid & 31, warp_in_cta = tid >> 5, warps_per_cta = blockDim.x >> 5;
    const int g_warp = blockIdx.x * warps_per_cta + warp_in_cta, total_warps = gridDim.x * warps_per_cta;
    alignas(16) __shared__ float s_rank[8][16];
    float* s_rk = s_rank[warp_in_cta & 7];
    update_leaf_key_env_m66_f32(&ta, g_warp, total_warps, lane, B, old_len0, new_len0);
    update_dyadic_tree_stage_a1c(&ta, g_warp, total_warps, lane, s_rk, B, old_len0, new_len0);
    if constexpr (USE_M67) {
        const int64_t p0_m67 = (old_len0 > ta.sink_len) ? ((old_len0 - ta.sink_len) / ta.page_sz) : 0;
        const int64_t p1_m67 = (new_len0 > ta.sink_len) ? ((new_len0 - ta.sink_len) / ta.page_sz) : 0;
        update_leaves_and_ancestors_m67_f32(grid, &ta, &m67, B, p0_m67, p1_m67, g_warp, total_warps, lane);
    }
}
'''
