# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CUDA C++ Phase 2B Lean Module #63 Sparse Frontier (In-Kernel Beam>=4 + m_cert + beta_u + Radial Clip)."""

from __future__ import annotations

__all__ = [
    "CUDA_SPARSE_M63_SRC",
]

CUDA_SPARSE_M63_SRC: str = r'''
// =================================================================================================
// Lean Modules #63/#64 Closed-Cell Evaluator (Zero-Slack m_cert, Sharp beta_u(1/64), Radial Clip Pi_M)
// - Guarantees m_cert >= bar_x ALWAYS, strictly 0.0 slack on wide cells (w > 1.0)
// - spread64 + b64: a_eff = min(a_raw, (cnt-1)*max(w-a_raw,0)), beta_u = 1/max(1, (64/63)*a_eff) -> w_i >= 1/64
// - Keeps R_g = C_g U active on wide cells (no w_g <= 2.0 kill switch!) with radial ball clip Pi_M
// =================================================================================================
__device__ __forceinline__ void eval_lean_m63_closed_node_f32(
    int64_t nid, int64_t bhkv_idx, int64_t n_base, int64_t u_base,
    int D_head, int n_nodes, int cross_off, int rank_r, int lane, float* s_rk,
    float q_norm, float proj_err_thresh,
    const float* __restrict__ counts, const __nv_bfloat16* __restrict__ k_min,
    const __nv_bfloat16* __restrict__ k_max, const float* __restrict__ k_mean,
    const float* __restrict__ v_sum, const float* __restrict__ radius,
    const float* __restrict__ rho_perp, const float* __restrict__ v_norm_max,
    const float* __restrict__ r_proj_hi, const float* __restrict__ u_basis,
    float q0, float q1, float q2, float q3,
    float& m_acc, float& z_acc, float& o0, float& o1, float& o2, float& o3
) {
    const float cnt_g = counts[n_base + nid];
    if (cnt_g <= 0.0f) return;
    const int d4 = lane << 2;
    const bool v4 = (d4 + 3 < D_head);
    const int64_t v_off = (n_base + nid) * D_head;
    float bx = 0.0f, lo_b = 0.0f, hi_b = 0.0f, abs_b = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    if (v4) {
        const uint2 u_mn = *reinterpret_cast<const uint2*>(k_min + v_off + d4);
        const uint2 u_mx = *reinterpret_cast<const uint2*>(k_max + v_off + d4);
        const __nv_bfloat162* mn2 = reinterpret_cast<const __nv_bfloat162*>(&u_mn);
        const __nv_bfloat162* mx2 = reinterpret_cast<const __nv_bfloat162*>(&u_mx);
        const float2 fmn0 = __bfloat1622float2(mn2[0]), fmn1 = __bfloat1622float2(mn2[1]);
        const float2 fmx0 = __bfloat1622float2(mx2[0]), fmx1 = __bfloat1622float2(mx2[1]);
        const float4 km4 = *reinterpret_cast<const float4*>(k_mean + v_off + d4);
        bx = fmaf(q0, km4.x, fmaf(q1, km4.y, fmaf(q2, km4.z, q3 * km4.w)));
        lo_b = fmaf(q0, (q0 >= 0.0f) ? fmn0.x : fmx0.x,
               fmaf(q1, (q1 >= 0.0f) ? fmn0.y : fmx0.y,
               fmaf(q2, (q2 >= 0.0f) ? fmn1.x : fmx1.x,
                    q3 * ((q3 >= 0.0f) ? fmn1.y : fmx1.y))));
        hi_b = fmaf(q0, (q0 >= 0.0f) ? fmx0.x : fmn0.x,
               fmaf(q1, (q1 >= 0.0f) ? fmx0.y : fmn0.y,
               fmaf(q2, (q2 >= 0.0f) ? fmx1.x : fmn1.x,
                    q3 * ((q3 >= 0.0f) ? fmx1.y : fmn1.y))));
        abs_b = fmaf(fabsf(q0), fmaxf(fabsf(fmn0.x), fabsf(fmx0.x)),
                fmaf(fabsf(q1), fmaxf(fabsf(fmn0.y), fabsf(fmx0.y)),
                fmaf(fabsf(q2), fmaxf(fabsf(fmn1.x), fabsf(fmx1.x)),
                     fabsf(q3) * fmaxf(fabsf(fmn1.y), fabsf(fmx1.y)))));
    }
    const float bar_x = __shfl_sync(0xffffffffu, warp_sum_f32(bx), 0);
    const float abs_s = __shfl_sync(0xffffffffu, warp_sum_f32(abs_b), 0);
    const float dot_eps = ((float)(D_head + 2) * 1.1920929e-7f) * abs_s;
    const float lo_x = __shfl_sync(0xffffffffu, warp_sum_f32(lo_b), 0) - dot_eps;
    const float hi_x = __shfl_sync(0xffffffffu, warp_sum_f32(hi_b), 0) + dot_eps;
    const float w_g = fmaxf(hi_x - lo_x, 0.0f);
    // Lean #63 Zero-Slack Surrogate m_cert (strictly 0.0 slack on wide cells w_g > 1.0!)
    const float narrow_boost = (w_g <= 1.0f) ? (0.0625f * w_g * w_g) : 0.0f;
    const float m_cert = bar_x + narrow_boost;

    // Lean Module #64 Sharp Convex Tilt beta_u(delta=1/64) + dual-endpoint spread64 tightening (w_i >= 1/64 > 0!)
    const float a_raw = fmaxf(bar_x - lo_x, 0.0f);
    const float a_dual = fmaxf(cnt_g - 1.0f, 0.0f) * fmaxf(w_g - a_raw, 0.0f);
    const float a_eff = fminf(a_raw, a_dual);
    const float beta_u = 1.0f / fmaxf(1.0f, (64.0f / 63.0f) * a_eff);
    const float inv_cnt = 1.0f / fmaxf(cnt_g, 1.0f);
    const float delta_b = fminf(w_g, q_norm * radius[n_base + nid]);
    const float err_cert = (beta_u * delta_b * rho_perp[n_base + nid]) * inv_cnt;
    const int64_t c_slot = nid - cross_off;
    const bool use_proj = (c_slot >= 0) && (r_proj_hi != nullptr) && isfinite(err_cert)
        && (err_cert <= proj_err_thresh);

    if (v4) {
        const float4 vs4 = *reinterpret_cast<const float4*>(v_sum + v_off + d4);
        c0 = vs4.x * inv_cnt; c1 = vs4.y * inv_cnt; c2 = vs4.z * inv_cnt; c3 = vs4.w * inv_cnt;
    }

    if (use_proj) {
        const int r_eff = (rank_r <= 8) ? rank_r : 8;
        const int64_t r_base = (bhkv_idx * (int64_t)(n_nodes - cross_off) + c_slot) * D_head * rank_r;
        for (int ri = 0; ri < r_eff; ++ri) {
            float zr = 0.0f;
            if (v4) {
                zr = fmaf(q0, r_proj_hi[r_base + d4 * rank_r + ri], zr);
                zr = fmaf(q1, r_proj_hi[r_base + (d4 + 1) * rank_r + ri], zr);
                zr = fmaf(q2, r_proj_hi[r_base + (d4 + 2) * rank_r + ri], zr);
                zr = fmaf(q3, r_proj_hi[r_base + (d4 + 3) * rank_r + ri], zr);
            }
            zr = warp_sum_f32(zr);
            if (lane == 0) s_rk[ri] = zr;
        }
        __syncwarp();
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        if (v4) {
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            for (int ri = 0; ri < r_eff; ++ri) {
                const float zr = s_rk[ri];
                l0 = fmaf(zr, u_basis[u_base + d4 * rank_r + ri], l0);
                l1 = fmaf(zr, u_basis[u_base + (d4 + 1) * rank_r + ri], l1);
                l2 = fmaf(zr, u_basis[u_base + (d4 + 2) * rank_r + ri], l2);
                l3 = fmaf(zr, u_basis[u_base + (d4 + 3) * rank_r + ri], l3);
            }
            const float s_tot = beta_u * inv_cnt;
            p0 = fmaf(s_tot, l0, c0);
            p1 = fmaf(s_tot, l1, c1);
            p2 = fmaf(s_tot, l2, c2);
            p3 = fmaf(s_tot, l3, c3);
        }
        // Lean #63 Radial Metric-Projection Ball Clipping onto ||o||_2 <= M_u = v_norm_max (all 32 lanes!)
        const float pn2 = fmaf(p0, p0, fmaf(p1, p1, fmaf(p2, p2, p3 * p3)));
        const float pnorm = __shfl_sync(0xffffffffu, sqrtf(fmaxf(warp_sum_f32(pn2), 0.0f)), 0);
        const float m_u = v_norm_max[n_base + nid];
        const float sc = (pnorm > m_u && m_u > 0.0f && pnorm > 0.0f) ? (m_u / pnorm) : 1.0f;
        if (v4 && isfinite(pnorm)) { c0 = p0 * sc; c1 = p1 * sc; c2 = p2 * sc; c3 = p3 * sc; }
    }

    const float m_new = fmaxf(m_acc, m_cert);
    const float alpha = isfinite(m_acc) ? __expf(m_acc - m_new) : 0.0f;
    const float w_cell = cnt_g * __expf(m_cert - m_new);
    z_acc = fmaf(z_acc, alpha, w_cell);
    o0 = fmaf(o0, alpha, w_cell * c0); o1 = fmaf(o1, alpha, w_cell * c1);
    o2 = fmaf(o2, alpha, w_cell * c2); o3 = fmaf(o3, alpha, w_cell * c3);
    m_acc = m_new;
}

// =================================================================================================
// In-Kernel Top-Down Adaptive Beam>=4 Page Opening + Lean #63 Closed-Cell Attention (0 Extra Launches!)
// Uses L2-resident per-warp scratch (fr_idx: 2*128 i32, fr_ub: 128 f32) -> ZERO local-memory stack!
// =================================================================================================
__device__ __noinline__ void run_lean_m63_sparse_frontier_f32(
    int64_t q_pos, int64_t bhkv_idx, int64_t kv_base, int64_t n_base, int64_t u_base,
    int D_head, int sink_len, int local_win, int page_sz, int num_levels, int n_nodes,
    int cross_off, int rank_r, int b_open, int beam_width, int use_int8,
    int lane, float* s_rk, float proj_err_thresh,
    int32_t* __restrict__ fr_cur, int32_t* __restrict__ fr_nxt,
    float* __restrict__ fr_ub, float* __restrict__ fr_ulow,
    const __nv_bfloat16* __restrict__ k_bf16, const __nv_bfloat16* __restrict__ v_bf16,
    const int8_t* __restrict__ k_i8, const int8_t* __restrict__ v_i8,
    const float* __restrict__ k_sc, const float* __restrict__ v_sc,
    const float* __restrict__ counts, const __nv_bfloat16* __restrict__ k_min,
    const __nv_bfloat16* __restrict__ k_max, const float* __restrict__ k_mean,
    const float* __restrict__ v_sum, const float* __restrict__ radius,
    const float* __restrict__ rho_perp, const float* __restrict__ v_norm_max,
    const float* __restrict__ r_proj_hi, const float* __restrict__ u_basis,
    const int64_t* __restrict__ lvl_offsets,
    const int8_t* __restrict__ slow_mask, const int8_t* __restrict__ slow_active,
    float q0, float q1, float q2, float q3,
    float& m_acc, float& z_acc, float& o0, float& o1, float& o2, float& o3
) {
    const int64_t rem_end = q_pos - local_win + 1;
    const int64_t n_rem_pages = (rem_end > sink_len) ? ((rem_end - sink_len) / page_sz) : 0;
    const int64_t loc_start = sink_len + n_rem_pages * page_sz;
    accum_exact_range_vec4_f32(
        0, (int64_t)sink_len, kv_base, D_head, lane, use_int8,
        k_bf16, v_bf16, k_i8, v_i8, k_sc, v_sc, q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
    );
    accum_exact_range_vec4_f32(
        loc_start, q_pos + 1, kv_base, D_head, lane, use_int8,
        k_bf16, v_bf16, k_i8, v_i8, k_sc, v_sc, q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
    );
    if (n_rem_pages <= 0) return;

    const int d4 = lane << 2;
    const bool v4 = (d4 + 3 < D_head);
    const float q_n2 = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
    const float q_norm = __shfl_sync(0xffffffffu, sqrtf(warp_sum_f32(q_n2)), 0);

    int32_t* cur_b = fr_cur;
    int32_t* nxt_b = fr_nxt;
    int cur_n = 0;

    for (int lvl = num_levels - 1; lvl >= 0; --lvl) {
        if (((n_rem_pages >> lvl) & 1LL) != 0LL && cur_n < 128) {
            const int32_t root_idx = (int32_t)((n_rem_pages >> lvl) - 1LL);
            if (lane == 0) cur_b[cur_n] = root_idx;
            cur_n += 1;
        }
        __syncwarp();
        if (cur_n == 0) continue;

        const int k_lim = (b_open <= 0) ? 0 : ((lvl == 0) ? b_open : (beam_width + ((b_open - 1) >> lvl)));
        const int k_sel = (cur_n < k_lim) ? cur_n : k_lim;
        const int64_t l_off = lvl_offsets[lvl];

        if (k_sel > 0 && cur_n > k_sel) {
            // Universal Lean #64: reserve k_low = 1 unspun slow-band slot iff 0 < |S_slow(lvl)| < D (0 -> 1M+!)
            const bool has_slow = (slow_active != nullptr) && (slow_active[lvl] != 0);
            const int k_low = (has_slow && k_sel >= 2) ? 1 : 0;
            const int k_full = k_sel - k_low;
            const int8_t* __restrict__ sm_l = (k_low > 0) ? (slow_mask + (int64_t)lvl * D_head) : nullptr;
            for (int ci = 0; ci < cur_n; ++ci) {
                const int32_t c_idx = __shfl_sync(0xffffffffu, (lane == 0) ? cur_b[ci] : 0, 0);
                const int64_t nid = l_off + (int64_t)c_idx;
                const int64_t v_off = (n_base + nid) * D_head;
                float bx = 0.0f, hi_b = 0.0f, u_lo_b = 0.0f;
                if (v4) {
                    const float qs[4] = {q0, q1, q2, q3};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int d = d4 + k;
                        const float kmn = __bfloat162float(k_min[v_off + d]);
                        const float kmx = __bfloat162float(k_max[v_off + d]);
                        const float uk = qs[k] * ((qs[k] >= 0.0f) ? kmx : kmn);
                        bx = fmaf(qs[k], k_mean[v_off + d], bx);
                        hi_b += uk;
                        if (k_low > 0 && sm_l[d] != 0) u_lo_b += uk;
                    }
                }
                const float bar_x = warp_sum_f32(bx);
                const float hi_x = warp_sum_f32(hi_b);
                const float u_low = (k_low > 0) ? warp_sum_f32(u_lo_b) : 0.0f;
                if (lane == 0) {
                    fr_ub[ci] = fminf(hi_x, bar_x + q_norm * radius[n_base + nid]);
                    if (k_low > 0) fr_ulow[ci] = u_low;
                }
            }
            // Deterministic top-k_full by full ub + protected k_low=1 by slow-band u_low (lower index wins ties!)
            if (lane == 0) {
                for (int ks = 0; ks < k_full; ++ks) {
                    int best_i = -1;
                    float best_v = -INFINITY;
                    for (int ci = 0; ci < cur_n; ++ci) {
                        if (cur_b[ci] >= 0) {
                            const float v = fr_ub[ci];
                            if (best_i < 0 || v > best_v) { best_v = v; best_i = ci; }
                        }
                    }
                    if (best_i >= 0) cur_b[best_i] = ~cur_b[best_i];
                }
                if (k_low > 0) {
                    int best_i = -1;
                    float best_v = -INFINITY;
                    for (int ci = 0; ci < cur_n; ++ci) {
                        if (cur_b[ci] >= 0) {
                            const float v = fr_ulow[ci];
                            if (best_i < 0 || v > best_v) { best_v = v; best_i = ci; }
                        }
                    }
                    if (best_i >= 0) cur_b[best_i] = ~cur_b[best_i];
                }
            }
            __syncwarp();
        } else if (k_sel == cur_n) {
            if (lane == 0) { for (int ci = 0; ci < cur_n; ++ci) cur_b[ci] = ~cur_b[ci]; }
            __syncwarp();
        }

        int nxt_n = 0;
        for (int ci = 0; ci < cur_n; ++ci) {
            const int32_t raw = __shfl_sync(0xffffffffu, (lane == 0) ? cur_b[ci] : 0, 0);
            const bool is_sel = (raw < 0);
            const int32_t idx_l = is_sel ? (~raw) : raw;
            if (is_sel) {
                if (lvl > 0) {
                    if (nxt_n + 2 <= 128) {
                        if (lane == 0) { nxt_b[nxt_n] = idx_l << 1; nxt_b[nxt_n + 1] = (idx_l << 1) + 1; }
                        nxt_n += 2;
                    }
                } else {
                    const int64_t t0 = (int64_t)sink_len + (int64_t)idx_l * page_sz;
                    accum_exact_range_vec4_f32(
                        t0, t0 + page_sz, kv_base, D_head, lane, use_int8,
                        k_bf16, v_bf16, k_i8, v_i8, k_sc, v_sc, q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
                    );
                }
            } else {
                const int64_t nid = l_off + (int64_t)idx_l;
                eval_lean_m63_closed_node_f32(
                    nid, bhkv_idx, n_base, u_base, D_head, n_nodes, cross_off, rank_r, lane, s_rk,
                    q_norm, proj_err_thresh, counts, k_min, k_max, k_mean, v_sum, radius, rho_perp,
                    v_norm_max, r_proj_hi, u_basis, q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
                );
            }
        }
        __syncwarp();
        int32_t* tmp_p = cur_b; cur_b = nxt_b; nxt_b = tmp_p;
        cur_n = nxt_n;
    }
}

// =================================================================================================
// Phase 2a Split-K Sparse Selector: Top-Down Beam>=4 Tree Walk ONLY (LDG.64/LDG.128 Vectorized!)
// Emits out_op[0]=n_open, out_op[1..n_open]=page_ids; out_cl[0]=n_closed, out_cl[1..n_closed]=nids.
// =================================================================================================
__device__ __noinline__ void select_lean_m63_frontier_lists_f32(
    int64_t n_rem_pages, int64_t n_base, int D_head, int page_sz, int num_levels,
    int b_open, int beam_width, int lane,
    int32_t* __restrict__ cur_b, int32_t* __restrict__ nxt_b,
    float* __restrict__ fr_ub, float* __restrict__ fr_ulow,
    int32_t* __restrict__ out_op, int32_t* __restrict__ out_cl,
    const __nv_bfloat16* __restrict__ k_min, const __nv_bfloat16* __restrict__ k_max,
    const float* __restrict__ k_mean, const float* __restrict__ radius,
    const int64_t* __restrict__ lvl_offsets,
    const int8_t* __restrict__ slow_mask, const int8_t* __restrict__ slow_active,
    float q0, float q1, float q2, float q3
) {
    if (n_rem_pages <= 0) {
        if (lane == 0) { out_op[0] = 0; out_cl[0] = 0; }
        return;
    }
    const int d4 = lane << 2;
    const bool v4 = (d4 + 3 < D_head);
    const float q_n2 = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
    const float q_norm = __shfl_sync(0xffffffffu, sqrtf(warp_sum_f32(q_n2)), 0);

    int cur_n = 0, n_op = 0, n_cl = 0;
    for (int lvl = num_levels - 1; lvl >= 0; --lvl) {
        if (((n_rem_pages >> lvl) & 1LL) != 0LL && cur_n < 128) {
            if (lane == 0) cur_b[cur_n] = (int32_t)((n_rem_pages >> lvl) - 1LL);
            cur_n += 1;
        }
        __syncwarp();
        if (cur_n == 0) continue;

        const int k_lim = (b_open <= 0) ? 0 : ((lvl == 0) ? b_open : (beam_width + ((b_open - 1) >> lvl)));
        const int k_sel = (cur_n < k_lim) ? cur_n : k_lim;
        const int64_t l_off = lvl_offsets[lvl];

        if (k_sel > 0 && cur_n > k_sel) {
            const bool has_slow = (slow_active != nullptr) && (slow_active[lvl] != 0);
            const int k_low = (has_slow && k_sel >= 2) ? 1 : 0;
            const int k_full = k_sel - k_low;
            const int8_t* __restrict__ sm_l = (k_low > 0) ? (slow_mask + (int64_t)lvl * D_head) : nullptr;
            for (int ci = 0; ci < cur_n; ++ci) {
                const int32_t c_idx = __shfl_sync(0xffffffffu, (lane == 0) ? cur_b[ci] : 0, 0);
                const int64_t nid = l_off + (int64_t)c_idx;
                const int64_t v_off = (n_base + nid) * D_head;
                float bx = 0.0f, hi_b = 0.0f, u_lo_b = 0.0f;
                if (v4) {
                    const uint2 u_mn = *reinterpret_cast<const uint2*>(k_min + v_off + d4);
                    const uint2 u_mx = *reinterpret_cast<const uint2*>(k_max + v_off + d4);
                    const __nv_bfloat162* mn2 = reinterpret_cast<const __nv_bfloat162*>(&u_mn);
                    const __nv_bfloat162* mx2 = reinterpret_cast<const __nv_bfloat162*>(&u_mx);
                    const float2 fmn0 = __bfloat1622float2(mn2[0]), fmn1 = __bfloat1622float2(mn2[1]);
                    const float2 fmx0 = __bfloat1622float2(mx2[0]), fmx1 = __bfloat1622float2(mx2[1]);
                    const float4 km4 = *reinterpret_cast<const float4*>(k_mean + v_off + d4);
                    bx = fmaf(q0, km4.x, fmaf(q1, km4.y, fmaf(q2, km4.z, q3 * km4.w)));
                    const float u0 = q0 * ((q0 >= 0.0f) ? fmx0.x : fmn0.x);
                    const float u1 = q1 * ((q1 >= 0.0f) ? fmx0.y : fmn0.y);
                    const float u2 = q2 * ((q2 >= 0.0f) ? fmx1.x : fmn1.x);
                    const float u3 = q3 * ((q3 >= 0.0f) ? fmx1.y : fmn1.y);
                    hi_b = (u0 + u1) + (u2 + u3);
                    if (k_low > 0) {
                        u_lo_b = (sm_l[d4] ? u0 : 0.0f) + (sm_l[d4 + 1] ? u1 : 0.0f)
                               + (sm_l[d4 + 2] ? u2 : 0.0f) + (sm_l[d4 + 3] ? u3 : 0.0f);
                    }
                }
                const float bar_x = warp_sum_f32(bx);
                const float hi_x = warp_sum_f32(hi_b);
                const float u_low = (k_low > 0) ? warp_sum_f32(u_lo_b) : 0.0f;
                if (lane == 0) {
                    fr_ub[ci] = fminf(hi_x, bar_x + q_norm * radius[n_base + nid]);
                    if (k_low > 0) fr_ulow[ci] = u_low;
                }
            }
            if (lane == 0) {
                for (int ks = 0; ks < k_full; ++ks) {
                    int best_i = -1;
                    float best_v = -INFINITY;
                    for (int ci = 0; ci < cur_n; ++ci) {
                        if (cur_b[ci] >= 0) {
                            const float v = fr_ub[ci];
                            if (best_i < 0 || v > best_v) { best_v = v; best_i = ci; }
                        }
                    }
                    if (best_i >= 0) cur_b[best_i] = ~cur_b[best_i];
                }
                if (k_low > 0) {
                    int best_i = -1;
                    float best_v = -INFINITY;
                    for (int ci = 0; ci < cur_n; ++ci) {
                        if (cur_b[ci] >= 0) {
                            const float v = fr_ulow[ci];
                            if (best_i < 0 || v > best_v) { best_v = v; best_i = ci; }
                        }
                    }
                    if (best_i >= 0) cur_b[best_i] = ~cur_b[best_i];
                }
            }
        } else if (k_sel == cur_n) {
            if (lane == 0) { for (int ci = 0; ci < cur_n; ++ci) cur_b[ci] = ~cur_b[ci]; }
        }
        __syncwarp();

        int nxt_n = 0;
        if (lane == 0) {
            for (int ci = 0; ci < cur_n; ++ci) {
                const int32_t raw = cur_b[ci];
                const bool is_sel = (raw < 0);
                const int32_t idx_l = is_sel ? (~raw) : raw;
                if (is_sel) {
                    if (lvl > 0) {
                        if (nxt_n + 2 <= 128) {
                            nxt_b[nxt_n] = idx_l << 1;
                            nxt_b[nxt_n + 1] = (idx_l << 1) + 1;
                            nxt_n += 2;
                        }
                    } else if (n_op < 127) {
                        out_op[1 + n_op++] = idx_l;
                    }
                } else if (n_cl < 127) {
                    out_cl[1 + n_cl++] = (int32_t)(l_off + (int64_t)idx_l);
                }
            }
        }
        nxt_n = __shfl_sync(0xffffffffu, nxt_n, 0);
        int32_t* tmp_p = cur_b; cur_b = nxt_b; nxt_b = tmp_p;
        cur_n = nxt_n;
    }
    if (lane == 0) { out_op[0] = n_op; out_cl[0] = n_cl; }
}

// __noinline__ closed-cell split evaluator (keeps Launch A Decode main kernel stack & spills minimal!)
__device__ __noinline__ void accum_lean_m63_closed_slice_f32(
    const int32_t* __restrict__ cl_lst, int start_i, int stride_i, int n_cl,
    int64_t bhkv_idx, int64_t n_base, int64_t u_base, int D_head, int n_nodes,
    int cross_off, int rank_r, int lane, float* s_rk, float proj_err_thresh,
    const float* __restrict__ counts, const __nv_bfloat16* __restrict__ k_min,
    const __nv_bfloat16* __restrict__ k_max, const float* __restrict__ k_mean,
    const float* __restrict__ v_sum, const float* __restrict__ radius,
    const float* __restrict__ rho_perp, const float* __restrict__ v_norm_max,
    const float* __restrict__ r_proj_hi, const float* __restrict__ u_basis,
    float q0, float q1, float q2, float q3,
    float& m_acc, float& z_acc, float& o0, float& o1, float& o2, float& o3
) {
    if (start_i >= n_cl) return;
    const float q_n2 = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
    const float q_norm = __shfl_sync(0xffffffffu, sqrtf(warp_sum_f32(q_n2)), 0);
    for (int ci = start_i; ci < n_cl; ci += stride_i) {
        eval_lean_m63_closed_node_f32(
            (int64_t)cl_lst[1 + ci], bhkv_idx, n_base, u_base, D_head, n_nodes, cross_off, rank_r,
            lane, s_rk, q_norm, proj_err_thresh, counts, k_min, k_max, k_mean, v_sum, radius,
            rho_perp, v_norm_max, r_proj_hi, u_basis, q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
        );
    }
}
'''
