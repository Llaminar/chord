# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CUDA C++ Phase 2B Launch A Decode Megakernel (M==1, 0-Spill Hot Path, 1-Row QKV/O, Split-K S=48)."""

from __future__ import annotations

__all__ = [
    "CUDA_LAUNCH_A_DECODE_SRC",
]

CUDA_LAUNCH_A_DECODE_SRC: str = r'''
// =================================================================================================
// LAUNCH A (DECODE M==1): Laser-Lean 1-Launch Cooperative Attention Megakernel!
// - Coherent __ldcg/__stcg row_lens[0] + by-value old/new_len0 to __noinline__ Stage A1c (0 deadlock!)
// - Fused in-CTA RMSNorm -> 16B-aligned SMEM s_x_a (saves 1 grid.sync() + global R/W!)
// - Unified consecutive 1-row/warp QKV loop (4,608 rows = 3.31 balanced waves, 0 DRAM stride!)
// - L2-Interleaved Flash-Decoding Split-K (S=48 -> 1,344/1,392 = 96.6% perfect 1-wave L4 occupancy!)
// - 1-row/warp O-Projection + Residual (balanced 2.57-wave DRAM saturation!)
// =================================================================================================
__global__ void chord_v80_launch_a_decode_m1_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ rms_w,
    const __nv_bfloat16* __restrict__ w_qkv,
    const __nv_bfloat16* __restrict__ b_qkv,
    const __nv_bfloat16* __restrict__ w_o,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __nv_bfloat16* __restrict__ k_buf_bf16,
    __nv_bfloat16* __restrict__ v_buf_bf16,
    int8_t* __restrict__ k_buf_i8,
    int8_t* __restrict__ v_buf_i8,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    float* __restrict__ counts,
    __nv_bfloat16* __restrict__ k_min,
    __nv_bfloat16* __restrict__ k_max,
    float* __restrict__ k_mean,
    float* __restrict__ v_sum,
    float* __restrict__ radius,
    float* __restrict__ rho_perp,
    float* __restrict__ v_norm_max,
    float* __restrict__ r_proj_hi,
    const float* __restrict__ u_basis,
    const int64_t* __restrict__ lvl_offsets,
    int64_t* __restrict__ row_lens,
    __nv_bfloat16* __restrict__ x_norm_sc,
    __nv_bfloat16* __restrict__ q_rot_sc,
    __nv_bfloat16* __restrict__ attn_sc,
    __nv_bfloat16* __restrict__ h_mid_out,
    float* __restrict__ kv_tmp_sc,
    float* __restrict__ split_sc,
    int32_t* __restrict__ fr_idx_sc,
    float* __restrict__ fr_ub_sc,
    const int32_t* __restrict__ head_b_open,
    const int8_t* __restrict__ slow_mask,
    const int8_t* __restrict__ slow_active,
    int D_model, int H_q, int H_kv, int D_head, int Max_T,
    int sink_len, int local_win, int page_sz, int num_levels, int n_nodes, int cross_off,
    int min_cross_lvl, int rank_r, int b_open, int beam_width,
    int t_cross, int force_sparse, int use_int8, int has_bias,
    float rms_eps, float attn_scale, float proj_err_thresh
) {
    cg::grid_group grid = cg::this_grid();
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_in_cta = tid >> 5;
    const int warps_per_cta = blockDim.x >> 5;
    const int g_warp = blockIdx.x * warps_per_cta + warp_in_cta;
    const int total_warps = gridDim.x * warps_per_cta;
    const int Q_dim = H_q * D_head;
    const int KV_dim = H_kv * D_head;
    const int QKV_dim = Q_dim + 2 * KV_dim;
    const int half_d = D_head >> 1;
    const int g_rep = H_q / H_kv;

    alignas(16) __shared__ __nv_bfloat16 s_x_a[4096];
    alignas(16) __shared__ float s_rank[8][16];
    float* s_rk = s_rank[warp_in_cta & 7];

    // Coherent L2 read of pos0 ONCE before any mutation (identical across all CTAs!)
    const int64_t pos0 = ld_coherent_i64(&row_lens[0]);
    const int64_t new_len0 = pos0 + 1;

    // ---- Stage A1a+b: Fused In-CTA RMSNorm -> s_x_a + Unified Consecutive 1-Row/Warp QKV GEMV ----
    const __nv_bfloat16* xn = s_x_a;
    if (D_model <= 4096) {
        rmsnorm_m1_to_smem_bf16(x_in, rms_w, s_x_a, s_rank[0], D_model, rms_eps, tid, lane, warp_in_cta, warps_per_cta);
    } else {
        if (g_warp == 0) {
            float sq = 0.0f;
            for (int d = lane; d < D_model; d += 32) {
                float v = __bfloat162float(x_in[d]);
                sq = fmaf(v, v, sq);
            }
            float inv_rms = __shfl_sync(0xffffffffu, rsqrtf(warp_sum_f32(sq) / (float)D_model + rms_eps), 0);
            for (int d = lane; d < D_model; d += 32) {
                x_norm_sc[d] = __float2bfloat16_rn(__bfloat162float(x_in[d]) * inv_rms * __bfloat162float(rms_w[d]));
            }
        }
        grid.sync();
        xn = x_norm_sc;
    }

    for (int row = g_warp; row < QKV_dim; row += total_warps) {
        float val = dot_bf16_vec8(xn, w_qkv + (int64_t)row * D_model, D_model, lane);
        if (lane == 0) {
            if (has_bias) val += __bfloat162float(b_qkv[row]);
            if (row < Q_dim) {
                q_rot_sc[row] = __float2bfloat16_rn(val);
            } else if (row < Q_dim + KV_dim) {
                const int kcol = row - Q_dim;
                if (!use_int8) {
                    const int hkv = kcol / D_head, d = kcol % D_head;
                    k_buf_bf16[((int64_t)hkv * Max_T + pos0) * D_head + d] = __float2bfloat16_rn(val);
                } else {
                    kv_tmp_sc[kcol] = val;
                }
            } else {
                const int vcol = row - Q_dim - KV_dim;
                if (!use_int8) {
                    const int hkv = vcol / D_head, d = vcol % D_head;
                    v_buf_bf16[((int64_t)hkv * Max_T + pos0) * D_head + d] = __float2bfloat16_rn(val);
                } else {
                    kv_tmp_sc[KV_dim + vcol] = val;
                }
            }
        }
    }
    if (blockIdx.x == 0 && tid == 0) st_coherent_i64(&row_lens[0], new_len0);
    grid.sync();

    // ---- Stage A1b-ii: In-Place Half-Split RoPE on Q & K (+ INT8 Quantize) (<2 us in L2!) ----
    for (int hq = g_warp; hq < H_q; hq += total_warps) {
        __nv_bfloat16* qp = q_rot_sc + hq * D_head;
        for (int d0 = lane; d0 < half_d; d0 += 32) {
            const float q0 = __bfloat162float(qp[d0]), q1 = __bfloat162float(qp[d0 + half_d]);
            const float c = cos_tab[d0], s = sin_tab[d0];
            qp[d0] = __float2bfloat16_rn(fmaf(q0, c, -q1 * s));
            qp[d0 + half_d] = __float2bfloat16_rn(fmaf(q1, c, q0 * s));
        }
    }
    for (int hkv = g_warp; hkv < H_kv; hkv += total_warps) {
        const int64_t kv_off = ((int64_t)hkv * Max_T + pos0) * D_head;
        const int64_t sc_off = (int64_t)hkv * Max_T + pos0;
        if (!use_int8) {
            __nv_bfloat16* kp = k_buf_bf16 + kv_off;
            for (int d0 = lane; d0 < half_d; d0 += 32) {
                const float k0 = __bfloat162float(kp[d0]), k1 = __bfloat162float(kp[d0 + half_d]);
                const float c = cos_tab[d0], s = sin_tab[d0];
                kp[d0] = __float2bfloat16_rn(fmaf(k0, c, -k1 * s));
                kp[d0 + half_d] = __float2bfloat16_rn(fmaf(k1, c, k0 * s));
            }
        } else {
            const int64_t tmp_base = (int64_t)hkv * D_head;
            for (int d0 = lane; d0 < half_d; d0 += 32) {
                const float k0 = kv_tmp_sc[tmp_base + d0], k1 = kv_tmp_sc[tmp_base + d0 + half_d];
                const float c = cos_tab[d0], s = sin_tab[d0];
                kv_tmp_sc[tmp_base + d0] = fmaf(k0, c, -k1 * s);
                kv_tmp_sc[tmp_base + d0 + half_d] = fmaf(k1, c, k0 * s);
            }
            __syncwarp();
            float kl_max = 0.0f, vl_max = 0.0f;
            for (int d = lane; d < D_head; d += 32) {
                kl_max = fmaxf(kl_max, fabsf(kv_tmp_sc[tmp_base + d]));
                vl_max = fmaxf(vl_max, fabsf(kv_tmp_sc[KV_dim + tmp_base + d]));
            }
            const float ks = fmaxf(__shfl_sync(0xffffffffu, warp_max_f32(kl_max), 0) / 127.0f, 1.0e-8f);
            const float vs = fmaxf(__shfl_sync(0xffffffffu, warp_max_f32(vl_max), 0) / 127.0f, 1.0e-8f);
            if (lane == 0) { k_scale[sc_off] = ks; v_scale[sc_off] = vs; }
            const float iks = 1.0f / ks, ivs = 1.0f / vs;
            for (int d = lane; d < D_head; d += 32) {
                k_buf_i8[kv_off + d] = (int8_t)fminf(127.0f, fmaxf(-127.0f, rintf(kv_tmp_sc[tmp_base + d] * iks)));
                v_buf_i8[kv_off + d] = (int8_t)fminf(
                    127.0f, fmaxf(-127.0f, rintf(kv_tmp_sc[KV_dim + tmp_base + d] * ivs))
                );
            }
        }
    }
    grid.sync();

    // ---- Stage A1c: __noinline__ Dyadic Tree Update ONLY on 16-token leaf crossing (by-value pos0/new_len0!) ----
    const int64_t p0_lv = (pos0 > sink_len) ? ((pos0 - sink_len) / page_sz) : 0;
    const int64_t p1_lv = (new_len0 > sink_len) ? ((new_len0 - sink_len) / page_sz) : 0;
    if (p1_lv > p0_lv) {
        update_dyadic_tree_stage_a1c(
            grid, g_warp, total_warps, lane, s_rk, 1, pos0, new_len0, H_kv, D_head, Max_T,
            sink_len, page_sz, num_levels, n_nodes, cross_off, min_cross_lvl, rank_r, use_int8,
            k_buf_bf16, v_buf_bf16, k_buf_i8, v_buf_i8, k_scale, v_scale,
            counts, k_min, k_max, k_mean, v_sum, radius, rho_perp, v_norm_max, r_proj_hi, u_basis, lvl_offsets
        );
    }

    // ---- Stage A2: L2-Interleaved Split-K (S=48 -> 1,344/1,392 = 96.6% 1-wave!) for BOTH Exact & Sparse ----
    const int d4 = lane << 2;
    const bool v4 = (d4 + 3 < D_head);
    const bool use_exact = (!force_sparse) && (new_len0 <= (int64_t)t_cross);
    const bool use_splitk_ex = use_exact && (new_len0 >= 128) && ((D_head & 3) == 0) && (split_sc != nullptr);
    const bool use_splitk_sp = (!use_exact) && (pos0 >= (int64_t)(sink_len + local_win + page_sz))
        && ((D_head & 3) == 0) && (split_sc != nullptr) && (H_q <= 1024);
    if (use_splitk_ex || use_splitk_sp) {
        const int S = 48;
        const int sp_stride = D_head + 2;
        const int tot_splits = H_q * S;
        if (use_splitk_ex) {
            const int64_t chunk = (new_len0 + S - 1) / S;
            for (int idx = g_warp; idx < tot_splits; idx += total_warps) {
                const int hq = idx % H_q;
                const int sp = idx / H_q;
                const int hkv = hq / g_rep;
                const int64_t t_lo = (int64_t)sp * chunk;
                const int64_t t_hi = (t_lo + chunk < new_len0) ? (t_lo + chunk) : new_len0;
                const __nv_bfloat16* qp = q_rot_sc + hq * D_head;
                float q0 = v4 ? (__bfloat162float(qp[d4]) * attn_scale) : 0.0f;
                float q1 = v4 ? (__bfloat162float(qp[d4 + 1]) * attn_scale) : 0.0f;
                float q2 = v4 ? (__bfloat162float(qp[d4 + 2]) * attn_scale) : 0.0f;
                float q3 = v4 ? (__bfloat162float(qp[d4 + 3]) * attn_scale) : 0.0f;
                float m_acc = -INFINITY, z_acc = 0.0f;
                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                if (t_hi > t_lo) {
                    accum_exact_range_vec4_f32(
                        t_lo, t_hi, (int64_t)hkv * Max_T, D_head, lane, use_int8,
                        k_buf_bf16, v_buf_bf16, k_buf_i8, v_buf_i8, k_scale, v_scale,
                        q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
                    );
                }
                float* dst = split_sc + (int64_t)(hq * S + sp) * sp_stride;
                if (lane == 0) { dst[0] = m_acc; dst[1] = z_acc; }
                if (v4) { dst[2 + d4] = o0; dst[2 + d4 + 1] = o1; dst[2 + d4 + 2] = o2; dst[2 + d4 + 3] = o3; }
            }
        } else {
            // Phase 2a: Vectorized top-down beam>=4 frontier walk (1 warp per Q head -> out_op + out_cl in L2!)
            const int64_t rem_end = pos0 - local_win + 1;
            const int64_t n_rem_pages = (rem_end > sink_len) ? ((rem_end - sink_len) / page_sz) : 0;
            const int64_t loc_start = sink_len + n_rem_pages * page_sz;
            for (int hq = g_warp; hq < H_q; hq += total_warps) {
                const int hkv = hq / g_rep;
                const __nv_bfloat16* qp = q_rot_sc + hq * D_head;
                float q0 = v4 ? (__bfloat162float(qp[d4]) * attn_scale) : 0.0f;
                float q1 = v4 ? (__bfloat162float(qp[d4 + 1]) * attn_scale) : 0.0f;
                float q2 = v4 ? (__bfloat162float(qp[d4 + 2]) * attn_scale) : 0.0f;
                float q3 = v4 ? (__bfloat162float(qp[d4 + 3]) * attn_scale) : 0.0f;
                const int b_op_hq = (head_b_open != nullptr) ? max(0, (int)head_b_open[hq]) : b_open;
                select_lean_m63_frontier_lists_f32(
                    n_rem_pages, (int64_t)hkv * n_nodes, D_head, page_sz, num_levels, b_op_hq, beam_width, lane,
                    fr_idx_sc + (int64_t)hq * 128, fr_idx_sc + (int64_t)(1024 + hq) * 128,
                    fr_ub_sc + (int64_t)hq * 128, fr_ub_sc + (int64_t)(2048 + hq) * 128,
                    fr_idx_sc + (int64_t)(2048 + hq) * 128, fr_idx_sc + (int64_t)(3072 + hq) * 128,
                    k_min, k_max, k_mean, radius, lvl_offsets, slow_mask, slow_active, q0, q1, q2, q3
                );
            }
            grid.sync();
            // Phase 2b: Massively parallel S=48 Split-K Sparse (sp 0..1=sink+loc, 2..33=opened, 34..47=closed!)
            const int64_t loc_mid = loc_start + ((new_len0 - loc_start) >> 1);
            for (int idx = g_warp; idx < tot_splits; idx += total_warps) {
                const int hq = idx % H_q;
                const int sp = idx / H_q;
                const int hkv = hq / g_rep;
                const int64_t kv_base = (int64_t)hkv * Max_T;
                const __nv_bfloat16* qp = q_rot_sc + hq * D_head;
                float q0 = v4 ? (__bfloat162float(qp[d4]) * attn_scale) : 0.0f;
                float q1 = v4 ? (__bfloat162float(qp[d4 + 1]) * attn_scale) : 0.0f;
                float q2 = v4 ? (__bfloat162float(qp[d4 + 2]) * attn_scale) : 0.0f;
                float q3 = v4 ? (__bfloat162float(qp[d4 + 3]) * attn_scale) : 0.0f;
                float m_acc = -INFINITY, z_acc = 0.0f;
                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                if (sp == 0) {
                    accum_exact_range_vec4_f32(
                        0, (int64_t)sink_len, kv_base, D_head, lane, use_int8,
                        k_buf_bf16, v_buf_bf16, k_buf_i8, v_buf_i8, k_scale, v_scale,
                        q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
                    );
                    if (loc_mid > loc_start) {
                        accum_exact_range_vec4_f32(
                            loc_start, loc_mid, kv_base, D_head, lane, use_int8,
                            k_buf_bf16, v_buf_bf16, k_buf_i8, v_buf_i8, k_scale, v_scale,
                            q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
                        );
                    }
                } else if (sp == 1) {
                    if (new_len0 > loc_mid) {
                        accum_exact_range_vec4_f32(
                            loc_mid, new_len0, kv_base, D_head, lane, use_int8,
                            k_buf_bf16, v_buf_bf16, k_buf_i8, v_buf_i8, k_scale, v_scale,
                            q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
                        );
                    }
                } else if (sp < 34) {
                    const int32_t* op_lst = fr_idx_sc + (int64_t)(2048 + hq) * 128;
                    const int n_op = op_lst[0];
                    for (int oi = sp - 2; oi < n_op; oi += 32) {
                        const int64_t t0 = (int64_t)sink_len + (int64_t)op_lst[1 + oi] * page_sz;
                        accum_exact_range_vec4_f32(
                            t0, t0 + page_sz, kv_base, D_head, lane, use_int8,
                            k_buf_bf16, v_buf_bf16, k_buf_i8, v_buf_i8, k_scale, v_scale,
                            q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
                        );
                    }
                } else {
                    const int32_t* cl_lst = fr_idx_sc + (int64_t)(3072 + hq) * 128;
                    accum_lean_m63_closed_slice_f32(
                        cl_lst, sp - 34, 14, cl_lst[0], (int64_t)hkv, (int64_t)hkv * n_nodes,
                        (int64_t)hkv * D_head * rank_r, D_head, n_nodes, cross_off, rank_r,
                        lane, s_rk, proj_err_thresh, counts, k_min, k_max, k_mean, v_sum,
                        radius, rho_perp, v_norm_max, r_proj_hi, u_basis,
                        q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
                    );
                }
                float* dst = split_sc + (int64_t)(hq * S + sp) * sp_stride;
                if (lane == 0) { dst[0] = m_acc; dst[1] = z_acc; }
                if (v4) { dst[2 + d4] = o0; dst[2 + d4 + 1] = o1; dst[2 + d4 + 2] = o2; dst[2 + d4 + 3] = o3; }
            }
        }
        grid.sync();
        for (int hq = g_warp; hq < H_q; hq += total_warps) {
            float m_acc = -INFINITY, z_acc = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (int sp = 0; sp < S; ++sp) {
                const float* src = split_sc + (int64_t)(hq * S + sp) * sp_stride;
                const float ms = src[0], zs = src[1];
                if (zs > 0.0f && isfinite(ms)) {
                    const float m_new = fmaxf(m_acc, ms);
                    const float a_old = isfinite(m_acc) ? __expf(m_acc - m_new) : 0.0f;
                    const float a_s = __expf(ms - m_new);
                    z_acc = fmaf(z_acc, a_old, zs * a_s);
                    if (v4) {
                        o0 = fmaf(o0, a_old, src[2 + d4] * a_s);
                        o1 = fmaf(o1, a_old, src[2 + d4 + 1] * a_s);
                        o2 = fmaf(o2, a_old, src[2 + d4 + 2] * a_s);
                        o3 = fmaf(o3, a_old, src[2 + d4 + 3] * a_s);
                    }
                    m_acc = m_new;
                }
            }
            const float inv_z = (z_acc > 0.0f) ? (1.0f / z_acc) : 0.0f;
            __nv_bfloat16* op = attn_sc + hq * D_head;
            if (v4) {
                op[d4] = __float2bfloat16_rn(o0 * inv_z);
                op[d4 + 1] = __float2bfloat16_rn(o1 * inv_z);
                op[d4 + 2] = __float2bfloat16_rn(o2 * inv_z);
                op[d4 + 3] = __float2bfloat16_rn(o3 * inv_z);
            }
        }
    } else {
        for (int hq = g_warp; hq < H_q; hq += total_warps) {
            const int hkv = hq / g_rep;
            const __nv_bfloat16* qp = q_rot_sc + hq * D_head;
            __nv_bfloat16* op = attn_sc + hq * D_head;
            const int64_t kv_base = (int64_t)hkv * Max_T;
            float q0 = v4 ? (__bfloat162float(qp[d4]) * attn_scale) : 0.0f;
            float q1 = v4 ? (__bfloat162float(qp[d4 + 1]) * attn_scale) : 0.0f;
            float q2 = v4 ? (__bfloat162float(qp[d4 + 2]) * attn_scale) : 0.0f;
            float q3 = v4 ? (__bfloat162float(qp[d4 + 3]) * attn_scale) : 0.0f;
            float m_acc = -INFINITY, z_acc = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

            if (use_exact || pos0 < (int64_t)(sink_len + local_win + page_sz)) {
                accum_exact_range_vec4_f32(
                    0, new_len0, kv_base, D_head, lane, use_int8,
                    k_buf_bf16, v_buf_bf16, k_buf_i8, v_buf_i8, k_scale, v_scale,
                    q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
                );
            } else {
                const int64_t w_slot = (int64_t)(g_warp & 2047) * 128;
                const int b_op_hq = (head_b_open != nullptr) ? max(0, (int)head_b_open[hq]) : b_open;
                run_lean_m63_sparse_frontier_f32(
                    pos0, (int64_t)hkv, kv_base, (int64_t)hkv * n_nodes, (int64_t)hkv * D_head * rank_r,
                    D_head, sink_len, local_win, page_sz, num_levels, n_nodes, cross_off, rank_r,
                    b_op_hq, beam_width, use_int8, lane, s_rk, proj_err_thresh,
                    fr_idx_sc + w_slot, fr_idx_sc + (2048LL * 128LL) + w_slot,
                    fr_ub_sc + w_slot, fr_ub_sc + (2048LL * 128LL) + w_slot,
                    k_buf_bf16, v_buf_bf16, k_buf_i8, v_buf_i8, k_scale, v_scale,
                    counts, k_min, k_max, k_mean, v_sum, radius, rho_perp, v_norm_max, r_proj_hi,
                    u_basis, lvl_offsets, slow_mask, slow_active,
                    q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
                );
            }
            const float inv_z = (z_acc > 0.0f) ? (1.0f / z_acc) : 0.0f;
            if (v4) {
                op[d4] = __float2bfloat16_rn(o0 * inv_z);
                op[d4 + 1] = __float2bfloat16_rn(o1 * inv_z);
                op[d4 + 2] = __float2bfloat16_rn(o2 * inv_z);
                op[d4 + 3] = __float2bfloat16_rn(o3 * inv_z);
            }
        }
    }
    grid.sync();

    // ---- Stage A3: O-Projection (1-row/warp balanced 2.57-wave DRAM saturation!) + Residual Add ----
    const bool use_smem_o = (Q_dim <= 4096);
    if (use_smem_o) {
        for (int d = tid; d < Q_dim; d += blockDim.x) s_x_a[d] = attn_sc[d];
        __syncthreads();
    }
    const __nv_bfloat16* ao = use_smem_o ? s_x_a : attn_sc;
    for (int row = g_warp; row < D_model; row += total_warps) {
        float a0 = dot_bf16_vec8(ao, w_o + (int64_t)row * Q_dim, Q_dim, lane);
        if (lane == 0) h_mid_out[row] = __float2bfloat16_rn(__bfloat162float(x_in[row]) + a0);
    }
}
'''
