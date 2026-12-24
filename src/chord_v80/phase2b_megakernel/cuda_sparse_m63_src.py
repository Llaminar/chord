# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CUDA C++ Phase 2B Lean #66 Additive Quota66 Beam + Bounded Lvl-1 Run66 Rescue + Secant-Minimax Tilt."""

from __future__ import annotations

__all__ = [
    "CUDA_SPARSE_M63_SRC",
]

CUDA_SPARSE_M63_SRC: str = r'''
// =================================================================================================
// Lean Module #66 Closed-Cell Evaluator (Zero-Slack m_cert, Clipped Secant-Minimax b*, Radial Pi_M)
// - Reads tree pointers from __grid_constant__ Phase2BTreeArgsV80* (0 ABI spills, 0 stack!)
// =================================================================================================
__device__ __forceinline__ void eval_lean_m63_closed_node_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    int64_t nid, int64_t bhkv_idx, int64_t n_base, int64_t u_base,
    int lane, float* s_rk, float q_norm,
    float q0, float q1, float q2, float q3,
    float& m_acc, float& z_acc, float& o0, float& o1, float& o2, float& o3
) {
    const float cnt_g = ta->counts[n_base + nid];
    if (cnt_g <= 0.0f) return;
    const int D_head = ta->D_head, n_nodes = ta->n_nodes, cross_off = ta->cross_off, rank_r = ta->rank_r;
    const int d4 = lane << 2;
    const bool v4 = (d4 + 3 < D_head);
    const int64_t v_off = (n_base + nid) * D_head;
    float bx = 0.0f, lo_b = 0.0f, hi_b = 0.0f, abs_b = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    if (v4) {
        const uint2 u_mn = *reinterpret_cast<const uint2*>(ta->k_min + v_off + d4);
        const uint2 u_mx = *reinterpret_cast<const uint2*>(ta->k_max + v_off + d4);
        const __nv_bfloat162* mn2 = reinterpret_cast<const __nv_bfloat162*>(&u_mn);
        const __nv_bfloat162* mx2 = reinterpret_cast<const __nv_bfloat162*>(&u_mx);
        const float2 fmn0 = __bfloat1622float2(mn2[0]), fmn1 = __bfloat1622float2(mn2[1]);
        const float2 fmx0 = __bfloat1622float2(mx2[0]), fmx1 = __bfloat1622float2(mx2[1]);
        const float4 km4 = *reinterpret_cast<const float4*>(ta->k_mean + v_off + d4);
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
    const float bar_x = warp_sum_f32(bx);
    const float abs_s = warp_sum_f32(abs_b);
    const float dot_eps = ((float)(D_head + 2) * 1.1920929e-7f) * abs_s;
    const float lo_x = warp_sum_f32(lo_b) - dot_eps;
    const float hi_x = warp_sum_f32(hi_b) + dot_eps;
    const float w_g = fmaxf(hi_x - lo_x, 0.0f);
    const float narrow_boost = (w_g <= 1.0f) ? (0.0625f * w_g * w_g) : 0.0f;
    const float m_cert = bar_x + narrow_boost;

    // Lean #66 Clipped Secant-Minimax Tilt b* = min(b64, sec66(-a_eff, h)): w_i >= 1/64, 0 over-tilt!
    const float a_raw = fmaxf(bar_x - lo_x, 0.0f);
    const float h_raw = fmaxf(w_g - a_raw, 0.0f);
    const float a_eff = fminf(a_raw, fmaxf(cnt_g - 1.0f, 0.0f) * h_raw);
    const float b64 = 1.0f / fmaxf(1.0f, (64.0f / 63.0f) * a_eff);
    const float sum_ah = a_eff + h_raw;
    const float e_d = __expf(-sum_ah);
    const float sec_num = (sum_ah > 1.0e-4f) ? (1.0f - e_d) : (sum_ah * (1.0f - 0.5f * sum_ah));
    const float sec_den = fmaxf(fmaf(h_raw, e_d, a_eff), 1.0e-30f);
    const float sec_b = (a_eff > 1.0e-12f && h_raw > 1.0e-12f) ? (sec_num / sec_den) : b64;
    const float beta_u = fminf(b64, sec_b);

    const float inv_cnt = 1.0f / fmaxf(cnt_g, 1.0f);
    const float delta_b = fminf(w_g, q_norm * ta->radius[n_base + nid]);
    const float err_cert = (beta_u * delta_b * ta->rho_perp[n_base + nid]) * inv_cnt;
    const int64_t c_slot = nid - cross_off;
    const bool use_proj = (c_slot >= 0) && (ta->r_proj_hi != nullptr) && isfinite(err_cert)
        && (err_cert <= ta->proj_err_thresh);

    if (v4) {
        const float4 vs4 = *reinterpret_cast<const float4*>(ta->v_sum + v_off + d4);
        c0 = vs4.x * inv_cnt; c1 = vs4.y * inv_cnt; c2 = vs4.z * inv_cnt; c3 = vs4.w * inv_cnt;
    }

    if (use_proj) {
        const int r_eff = (rank_r <= 8) ? rank_r : 8;
        const float* __restrict__ rph = ta->r_proj_hi;
        const float* __restrict__ ub = ta->u_basis;
        const int64_t r_base = (bhkv_idx * (int64_t)(n_nodes - cross_off) + c_slot) * D_head * rank_r;
        for (int ri = 0; ri < r_eff; ++ri) {
            float zr = 0.0f;
            if (v4) {
                zr = fmaf(q0, rph[r_base + d4 * rank_r + ri], zr);
                zr = fmaf(q1, rph[r_base + (d4 + 1) * rank_r + ri], zr);
                zr = fmaf(q2, rph[r_base + (d4 + 2) * rank_r + ri], zr);
                zr = fmaf(q3, rph[r_base + (d4 + 3) * rank_r + ri], zr);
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
                l0 = fmaf(zr, ub[u_base + d4 * rank_r + ri], l0);
                l1 = fmaf(zr, ub[u_base + (d4 + 1) * rank_r + ri], l1);
                l2 = fmaf(zr, ub[u_base + (d4 + 2) * rank_r + ri], l2);
                l3 = fmaf(zr, ub[u_base + (d4 + 3) * rank_r + ri], l3);
            }
            const float s_tot = beta_u * inv_cnt;
            p0 = fmaf(s_tot, l0, c0); p1 = fmaf(s_tot, l1, c1);
            p2 = fmaf(s_tot, l2, c2); p3 = fmaf(s_tot, l3, c3);
        }
        const float pn2 = fmaf(p0, p0, fmaf(p1, p1, fmaf(p2, p2, p3 * p3)));
        const float pnorm = sqrtf(fmaxf(warp_sum_f32(pn2), 0.0f));
        const float m_u = ta->v_norm_max[n_base + nid];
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
// Ultra-Lean Directional Scorer (Stage 1 Additive Quota66 Beam: U_old + U_slow, ~24 regs, 0 spills!)
// =================================================================================================
__device__ __forceinline__ float2 score_node_dir_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    int64_t nid, int lvl, int64_t n_base, int lane,
    float q0, float q1, float q2, float q3, float q_norm
) {
    const int D_head = ta->D_head, d4 = lane << 2;
    const bool v4 = (d4 + 3 < D_head);
    const int64_t v_off = (n_base + nid) * D_head;
    const bool has_sl = (ta->slow_active != nullptr) && (ta->slow_mask != nullptr) && (ta->slow_active[lvl] != 0);
    const int8_t* __restrict__ sm_l = has_sl ? (ta->slow_mask + (int64_t)lvl * D_head) : nullptr;
    float bx = 0.0f, hi_b = 0.0f, ulo_b = 0.0f;
    if (v4) {
        const uint2 u_mn = *reinterpret_cast<const uint2*>(ta->k_min + v_off + d4);
        const uint2 u_mx = *reinterpret_cast<const uint2*>(ta->k_max + v_off + d4);
        const __nv_bfloat162* mn2 = reinterpret_cast<const __nv_bfloat162*>(&u_mn);
        const __nv_bfloat162* mx2 = reinterpret_cast<const __nv_bfloat162*>(&u_mx);
        const float2 fmn0 = __bfloat1622float2(mn2[0]), fmn1 = __bfloat1622float2(mn2[1]);
        const float2 fmx0 = __bfloat1622float2(mx2[0]), fmx1 = __bfloat1622float2(mx2[1]);
        const float4 km4 = *reinterpret_cast<const float4*>(ta->k_mean + v_off + d4);
        bx = fmaf(q0, km4.x, fmaf(q1, km4.y, fmaf(q2, km4.z, q3 * km4.w)));
        const float u0 = q0 * ((q0 >= 0.0f) ? fmx0.x : fmn0.x);
        const float u1 = q1 * ((q1 >= 0.0f) ? fmx0.y : fmn0.y);
        const float u2 = q2 * ((q2 >= 0.0f) ? fmx1.x : fmn1.x);
        const float u3 = q3 * ((q3 >= 0.0f) ? fmx1.y : fmn1.y);
        hi_b = (u0 + u1) + (u2 + u3);
        if (has_sl) {
            ulo_b = (sm_l[d4] ? u0 : 0.0f) + (sm_l[d4 + 1] ? u1 : 0.0f)
                  + (sm_l[d4 + 2] ? u2 : 0.0f) + (sm_l[d4 + 3] ? u3 : 0.0f);
        }
    }
    const float u_old = fminf(warp_sum_f32(hi_b), fmaf(q_norm, ta->radius[n_base + nid], warp_sum_f32(bx)));
    return make_float2(u_old, has_sl ? warp_sum_f32(ulo_b) : u_old);
}

// =================================================================================================
// Lean #66 Coupled Projected-Key-Ball Tightener (Stage 2 Lvl<=1 Rescue, direct residual, 0 spills!)
// =================================================================================================
__device__ __forceinline__ void precompute_query_proj_m66_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    int hkv, int lane, float q0, float q1, float q2, float q3, float q_norm,
    float& qp_l, float& q_anc, float& a_norm, float& b_norm
) {
    const int D_head = ta->D_head, key_rank_r = ta->key_rank_r;
    const int d4 = lane << 2, rk_eff = (key_rank_r <= 16) ? key_rank_r : 16;
    const bool v4 = (d4 + 3 < D_head);
    qp_l = 0.0f; q_anc = 0.0f; a_norm = 0.0f; b_norm = q_norm;
    if (ta->w_k_basis == nullptr || rk_eff <= 0) return;
    const int wk_base = hkv * D_head * key_rank_r, anc_base = hkv * D_head;
    if (ta->k_anchor != nullptr) {
        float anc_p = 0.0f;
        if (v4) {
            const float4 ca = *reinterpret_cast<const float4*>(ta->k_anchor + anc_base + d4);
            anc_p = fmaf(q0, ca.x, fmaf(q1, ca.y, fmaf(q2, ca.z, q3 * ca.w)));
        }
        q_anc = warp_sum_f32(anc_p);
    }
    const float* __restrict__ wk = ta->w_k_basis;
    float a2 = 0.0f, qr0 = 0.0f, qr1 = 0.0f, qr2 = 0.0f, qr3 = 0.0f;
    for (int ri = 0; ri < rk_eff; ++ri) {
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        if (v4) {
            w0 = wk[wk_base + d4 * key_rank_r + ri];
            w1 = wk[wk_base + (d4 + 1) * key_rank_r + ri];
            w2 = wk[wk_base + (d4 + 2) * key_rank_r + ri];
            w3 = wk[wk_base + (d4 + 3) * key_rank_r + ri];
        }
        const float qr = warp_sum_f32(fmaf(q0, w0, fmaf(q1, w1, fmaf(q2, w2, q3 * w3))));
        if (lane == ri) qp_l = qr;
        a2 = fmaf(qr, qr, a2);
        qr0 = fmaf(qr, w0, qr0); qr1 = fmaf(qr, w1, qr1); qr2 = fmaf(qr, w2, qr2); qr3 = fmaf(qr, w3, qr3);
    }
    const float d0 = q0 - qr0, d1 = q1 - qr1, d2 = q2 - qr2, d3 = q3 - qr3;
    a_norm = sqrtf(fmaxf(a2, 0.0f));
    b_norm = sqrtf(fmaxf(warp_sum_f32(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)))), 0.0f));
}

__device__ __forceinline__ float tighten_u66_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    int64_t nid, int64_t n_base, int lane, float u_in,
    float q_norm, float qp_l, float q_anc, float a_norm, float b_norm
) {
    const int key_rank_r = ta->key_rank_r, rk_eff = (key_rank_r <= 16) ? key_rank_r : 16;
    if (ta->kp_min == nullptr || rk_eff <= 0) return u_in;
    const int64_t kp_off = (n_base + nid) * key_rank_r;
    float bp = 0.0f, ap = 0.0f;
    if (lane < rk_eff) {
        const float pmn = __bfloat162float(ta->kp_min[kp_off + lane]);
        const float pmx = __bfloat162float(ta->kp_max[kp_off + lane]);
        bp = qp_l * ((qp_l >= 0.0f) ? pmx : pmn);
        ap = fabsf(qp_l) * fmaxf(fabsf(pmn), fabsf(pmx));
    }
    const float b_proj = warp_sum_f32(bp) + ((float)(rk_eff + 2) * 1.1920929e-7f) * warp_sum_f32(ap);
    const float rf = ta->r_full[n_base + nid];
    const float cap_par = fminf(b_proj, a_norm * ta->r_par[n_base + nid]);
    float u_best = fminf(u_in, fminf(fmaf(q_norm, rf, q_anc), q_anc + cap_par + b_norm * ta->r_perp[n_base + nid]));
    if (a_norm > 1.0e-12f && rf > 0.0f) {
        const float x_cap = cap_par / a_norm;
        if (x_cap < rf) {
            const float y_cap = sqrtf(fmaxf(rf * rf - x_cap * x_cap, 0.0f));
            if (y_cap > 0.0f && b_norm * x_cap <= a_norm * y_cap) {
                u_best = fminf(u_best, q_anc + fmaf(a_norm, x_cap, b_norm * y_cap));
            }
        }
    }
    return u_best;
}

// =================================================================================================
// Unified Lean #66 Frontier Engine (Stage 1 Additive Quota66 Beam + Stage 2 Bounded Lvl-1 Rescue)
// - Emits out_op[0]=n_op, out_op[1..n_op]=page_ids; out_cl[0]=n_cl, out_cl[1..n_cl]=closed_nids
// - Shared by BOTH Split-K Decode (Phase 2a) AND Prefill (__forceinline__, 0 nested __noinline__!)
// =================================================================================================
__device__ __forceinline__ void build_m66_frontier_lists_core_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    int64_t n_rem_pages, int64_t n_base, int hkv, int b_open, int lane, float q_norm,
    int32_t* __restrict__ cur_idx, int32_t* __restrict__ nxt_idx,
    int32_t* __restrict__ out_op, int32_t* __restrict__ out_cl,
    float* __restrict__ cur_ub, float* __restrict__ nxt_ub,
    float* __restrict__ cur_ul, float* __restrict__ cl1_ub,
    float q0, float q1, float q2, float q3
) {
    if (n_rem_pages <= 0) {
        if (lane == 0) { out_op[0] = 0; out_cl[0] = 0; }
        return;
    }
    if (b_open <= 0) {
        if (lane == 0) {
            int n_cl = 0;
            for (int lvl = ta->num_levels - 1; lvl >= 0; --lvl) {
                if (((n_rem_pages >> lvl) & 1LL) != 0LL && n_cl < 128) {
                    out_cl[1 + n_cl] = (int32_t)(ta->lvl_offsets[lvl] + ((n_rem_pages >> lvl) - 1LL));
                    n_cl += 1;
                }
            }
            out_op[0] = 0; out_cl[0] = n_cl;
        }
        __syncwarp();
        return;
    }

    const int num_levels = ta->num_levels, beam_w = ta->beam_width, max_splits = ta->max_splits;
    int32_t* cl1_idx = out_op; // scratch during Stage 1+2 (out_op populated only at the very end!)
    int c_n = 0, n_cl = 0, n_cl1 = 0, splits = 0;

    // Stage 1: Additive Top-Down Beam (Lean #66 quota66: k_sm by directional U_old + additive k_low=1!)
    for (int lvl = num_levels - 1; lvl >= 0; --lvl) {
        if (((n_rem_pages >> lvl) & 1LL) != 0LL && c_n < 128) {
            const int32_t r_idx = (int32_t)((n_rem_pages >> lvl) - 1LL);
            const float2 sc = score_node_dir_f32(
                ta, ta->lvl_offsets[lvl] + (int64_t)r_idx, lvl, n_base, lane, q0, q1, q2, q3, q_norm
            );
            if (lane == 0) { cur_idx[c_n] = r_idx; cur_ub[c_n] = sc.x; cur_ul[c_n] = sc.y; }
            c_n += 1;
        }
        __syncwarp();
        if (c_n == 0 || lvl == 0) continue;

        int k_sm = beam_w;
        if (lvl == 1) k_sm = max(beam_w, (b_open + 1) >> 1);
        else if (lvl == 2) k_sm = max(beam_w, (b_open + 3) >> 2);
        const bool has_sl = (ta->slow_active != nullptr) && (ta->slow_active[lvl] != 0);
        const int max_keep = min(c_n, min(64, max(0, max_splits - splits)));

        // Lane 0 marks chosen parents by swapping them to [0..n_keep-1] in (U_old DESC, idx ASC) + additive k_low=1
        int n_keep = 0;
        if (lane == 0) {
            const int n_u = min(k_sm, max_keep);
            for (int k = 0; k < n_u; ++k) {
                int bi = k;
                for (int i = k + 1; i < c_n; ++i) {
                    if (cur_ub[i] > cur_ub[bi] || (cur_ub[i] == cur_ub[bi] && cur_idx[i] < cur_idx[bi])) bi = i;
                }
                if (bi != k) {
                    int32_t ti = cur_idx[k]; cur_idx[k] = cur_idx[bi]; cur_idx[bi] = ti;
                    float tu = cur_ub[k]; cur_ub[k] = cur_ub[bi]; cur_ub[bi] = tu;
                    float tl = cur_ul[k]; cur_ul[k] = cur_ul[bi]; cur_ul[bi] = tl;
                }
            }
            n_keep = n_u;
            if (has_sl && n_keep < c_n && n_keep < max_keep) {
                int bi = n_keep;
                for (int i = n_keep + 1; i < c_n; ++i) {
                    if (cur_ul[i] > cur_ul[bi] || (cur_ul[i] == cur_ul[bi] && cur_idx[i] < cur_idx[bi])) bi = i;
                }
                if (bi != n_keep) {
                    int32_t ti = cur_idx[n_keep]; cur_idx[n_keep] = cur_idx[bi]; cur_idx[bi] = ti;
                    float tu = cur_ub[n_keep]; cur_ub[n_keep] = cur_ub[bi]; cur_ub[bi] = tu;
                    float tl = cur_ul[n_keep]; cur_ul[n_keep] = cur_ul[bi]; cur_ul[bi] = tl;
                }
                n_keep += 1;
            }
            for (int i = n_keep; i < c_n; ++i) {
                if (lvl == 1) {
                    if (n_cl1 < 128) { cl1_idx[n_cl1] = cur_idx[i]; cl1_ub[n_cl1] = cur_ub[i]; n_cl1 += 1; }
                } else {
                    if (n_cl < 128) { out_cl[1 + n_cl] = (int32_t)(ta->lvl_offsets[lvl] + cur_idx[i]); n_cl += 1; }
                }
            }
        }
        n_keep = __shfl_sync(0xffffffffu, n_keep, 0);
        n_cl = __shfl_sync(0xffffffffu, n_cl, 0);
        n_cl1 = __shfl_sync(0xffffffffu, n_cl1, 0);
        splits += n_keep;

        const int c_lvl = lvl - 1;
        const int64_t c_off = ta->lvl_offsets[c_lvl];
        int n_nxt = 0;
        for (int k = 0; k < n_keep; ++k) {
            const int32_t p_idx = __shfl_sync(0xffffffffu, (lane == 0) ? cur_idx[k] : 0, 0);
            const float p_ub = __shfl_sync(0xffffffffu, (lane == 0) ? cur_ub[k] : 0.0f, 0);
            for (int side = 0; side < 2; ++side) {
                if (n_nxt < 128) {
                    const int32_t ch = (p_idx << 1) + side;
                    const float2 sc = score_node_dir_f32(
                        ta, c_off + (int64_t)ch, c_lvl, n_base, lane, q0, q1, q2, q3, q_norm
                    );
                    if (lane == 0) { nxt_idx[n_nxt] = ch; nxt_ub[n_nxt] = fminf(p_ub, sc.x); cur_ul[n_nxt] = sc.y; }
                    n_nxt += 1;
                }
            }
        }
        __syncwarp();
        int32_t* ti = cur_idx; cur_idx = nxt_idx; nxt_idx = ti;
        float* tu = cur_ub; cur_ub = nxt_ub; nxt_ub = tu;
        c_n = n_nxt;
    }

    // Stage 2: Tighten lvl==0 leaves + bounded Run66 lvl==1 phantom-corner rescue with Lean #66 U_66!
    {
        float qp_l, q_anc, a_norm, b_norm;
        precompute_query_proj_m66_f32(ta, hkv, lane, q0, q1, q2, q3, q_norm, qp_l, q_anc, a_norm, b_norm);
        const int64_t off0 = ta->lvl_offsets[0];
        for (int i = 0; i < c_n; ++i) {
            const int32_t li = __shfl_sync(0xffffffffu, (lane == 0) ? cur_idx[i] : 0, 0);
            const float lu = __shfl_sync(0xffffffffu, (lane == 0) ? cur_ub[i] : 0.0f, 0);
            const float u6 = tighten_u66_f32(
                ta, off0 + (int64_t)li, n_base, lane, lu, q_norm, qp_l, q_anc, a_norm, b_norm
            );
            if (lane == 0) cur_ub[i] = u6;
        }
        if (n_cl1 > 0 && splits < max_splits) {
            const int64_t off1 = ta->lvl_offsets[1];
            for (int i = 0; i < n_cl1; ++i) {
                const int32_t pi = __shfl_sync(0xffffffffu, (lane == 0) ? cl1_idx[i] : 0, 0);
                const float pu = __shfl_sync(0xffffffffu, (lane == 0) ? cl1_ub[i] : 0.0f, 0);
                const float u6 = tighten_u66_f32(
                    ta, off1 + (int64_t)pi, n_base, lane, pu, q_norm, qp_l, q_anc, a_norm, b_norm
                );
                if (lane == 0) cl1_ub[i] = u6;
            }
            __syncwarp();
            int rescue_rem = min(16, max(0, max_splits - splits));
            while (n_cl1 > 0 && rescue_rem > 0 && c_n + 2 <= 128) {
                int best_i = -1;
                if (lane == 0) {
                    float kth_u = -INFINITY;
                    if (c_n >= b_open) {
                        for (int i = 0; i < c_n; ++i) {
                            int gt = 0;
                            const float ui = cur_ub[i];
                            for (int j = 0; j < c_n; ++j) if (cur_ub[j] > ui) gt += 1;
                            if (gt < b_open && (kth_u == -INFINITY || ui < kth_u)) kth_u = ui;
                        }
                    }
                    int bi = 0;
                    for (int i = 1; i < n_cl1; ++i) {
                        if (cl1_ub[i] > cl1_ub[bi] || (cl1_ub[i] == cl1_ub[bi] && cl1_idx[i] < cl1_idx[bi])) bi = i;
                    }
                    if (cl1_ub[bi] > kth_u) best_i = bi;
                }
                best_i = __shfl_sync(0xffffffffu, best_i, 0);
                if (best_i < 0) break;
                const int32_t b_idx = __shfl_sync(0xffffffffu, (lane == 0) ? cl1_idx[best_i] : 0, 0);
                const float b_u6 = __shfl_sync(0xffffffffu, (lane == 0) ? cl1_ub[best_i] : 0.0f, 0);
                n_cl1 -= 1;
                if (lane == 0 && best_i < n_cl1) { cl1_idx[best_i] = cl1_idx[n_cl1]; cl1_ub[best_i] = cl1_ub[n_cl1]; }
                rescue_rem -= 1; splits += 1;
                for (int side = 0; side < 2; ++side) {
                    const int32_t ch = (b_idx << 1) + side;
                    const float2 sc = score_node_dir_f32(
                        ta, off0 + (int64_t)ch, 0, n_base, lane, q0, q1, q2, q3, q_norm
                    );
                    const float u6 = fminf(b_u6, tighten_u66_f32(
                        ta, off0 + (int64_t)ch, n_base, lane, sc.x, q_norm, qp_l, q_anc, a_norm, b_norm
                    ));
                    if (lane == 0) { cur_idx[c_n] = ch; cur_ub[c_n] = u6; cur_ul[c_n] = sc.y; }
                    c_n += 1;
                }
                __syncwarp();
            }
        }
    }

    // Flush remaining cl1 into out_cl, then select top b_open leaves (+ protected64 k_low0=1) into out_op!
    if (lane == 0) {
        const int64_t off0 = ta->lvl_offsets[0];
        const int64_t off1 = (n_cl1 > 0) ? ta->lvl_offsets[1] : 0;
        for (int i = 0; i < n_cl1 && n_cl < 128; ++i) { out_cl[1 + n_cl] = (int32_t)(off1 + cl1_idx[i]); n_cl += 1; }
        const int n_op = min(c_n, min(b_open, 128));
        if (c_n > n_op) {
            const int k_low0 = (n_op >= 2 && ta->slow_active != nullptr && ta->slow_active[0] != 0) ? 1 : 0;
            const int n_u = n_op - k_low0;
            for (int k = 0; k < n_u; ++k) {
                int bi = k;
                for (int i = k + 1; i < c_n; ++i) {
                    if (cur_ub[i] > cur_ub[bi] || (cur_ub[i] == cur_ub[bi] && cur_idx[i] < cur_idx[bi])) bi = i;
                }
                if (bi != k) {
                    int32_t ti = cur_idx[k]; cur_idx[k] = cur_idx[bi]; cur_idx[bi] = ti;
                    float tu = cur_ub[k]; cur_ub[k] = cur_ub[bi]; cur_ub[bi] = tu;
                    float tl = cur_ul[k]; cur_ul[k] = cur_ul[bi]; cur_ul[bi] = tl;
                }
            }
            if (k_low0 > 0) {
                int bi = n_u;
                for (int i = n_u + 1; i < c_n; ++i) {
                    if (cur_ul[i] > cur_ul[bi] || (cur_ul[i] == cur_ul[bi] && cur_idx[i] < cur_idx[bi])) bi = i;
                }
                if (bi != n_u) {
                    int32_t ti = cur_idx[n_u]; cur_idx[n_u] = cur_idx[bi]; cur_idx[bi] = ti;
                }
            }
            for (int i = n_op; i < c_n && n_cl < 128; ++i) {
                out_cl[1 + n_cl] = (int32_t)(off0 + cur_idx[i]); n_cl += 1;
            }
        }
        out_op[0] = n_op;
        for (int i = 0; i < n_op; ++i) out_op[1 + i] = cur_idx[i];
        out_cl[0] = n_cl;
    }
    __syncwarp();
}

// =================================================================================================
// Phase 2a Split-K Sparse Selector (__noinline__, 12 args, 0 nested calls -> 0/0/0 spills!)
// =================================================================================================
__device__ __noinline__ void select_lean_m63_frontier_lists_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    int64_t n_rem_pages, int hkv, int hq, int b_open, int lane,
    int32_t* __restrict__ fr_idx_sc, float* __restrict__ fr_ub_sc,
    float q0, float q1, float q2, float q3
) {
    const float q_norm = sqrtf(fmaxf(warp_sum_f32(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)))), 0.0f));
    const int64_t row_s = 2048LL * 1056LL, h_off = (int64_t)hq * 1056LL;
    build_m66_frontier_lists_core_f32(
        ta, n_rem_pages, (int64_t)hkv * ta->n_nodes, hkv, b_open, lane, q_norm,
        fr_idx_sc + h_off, fr_idx_sc + row_s + h_off,
        fr_idx_sc + 2 * row_s + h_off, fr_idx_sc + 3 * row_s + h_off,
        fr_ub_sc + h_off, fr_ub_sc + row_s + h_off,
        fr_ub_sc + 2 * row_s + h_off, fr_ub_sc + 3 * row_s + h_off,
        q0, q1, q2, q3
    );
}

// =================================================================================================
// Prefill / Non-SplitK Sparse Frontier Attention (__noinline__, 0 nested calls -> 0/0/0 spills!)
// =================================================================================================
__device__ __noinline__ void run_lean_m63_sparse_frontier_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    int64_t q_pos, int64_t bhkv_idx, int64_t kv_base, int hkv, int b_open,
    int lane, float* s_rk, int32_t* __restrict__ fr_idx_sc, float* __restrict__ fr_ub_sc,
    int64_t w_slot, __nv_bfloat16* __restrict__ op,
    float q0, float q1, float q2, float q3
) {
    const int D_head = ta->D_head, sink_len = ta->sink_len, page_sz = ta->page_sz, use_int8 = ta->use_int8;
    const int64_t rem_end = q_pos - ta->local_win + 1;
    const int64_t n_rem_pages = (rem_end > sink_len) ? ((rem_end - sink_len) / page_sz) : 0;
    const int64_t loc_start = sink_len + n_rem_pages * page_sz;
    const int64_t row_s = 2048LL * 1056LL;
    int32_t* __restrict__ out_op = fr_idx_sc + 2 * row_s + w_slot;
    int32_t* __restrict__ out_cl = fr_idx_sc + 3 * row_s + w_slot;
    const float q_norm = sqrtf(fmaxf(warp_sum_f32(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)))), 0.0f));
    const int64_t n_base = bhkv_idx * ta->n_nodes;
    if (n_rem_pages > 0) {
        build_m66_frontier_lists_core_f32(
            ta, n_rem_pages, n_base, hkv, b_open, lane, q_norm,
            fr_idx_sc + w_slot, fr_idx_sc + row_s + w_slot, out_op, out_cl,
            fr_ub_sc + w_slot, fr_ub_sc + row_s + w_slot,
            fr_ub_sc + 2 * row_s + w_slot, fr_ub_sc + 3 * row_s + w_slot,
            q0, q1, q2, q3
        );
    }

    float m_acc = -INFINITY, z_acc = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    accum_exact_range_vec4_f32(
        0, (int64_t)sink_len, kv_base, D_head, lane, use_int8,
        ta->k_bf16, ta->v_bf16, ta->k_i8, ta->v_i8, ta->k_sc, ta->v_sc,
        q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
    );
    accum_exact_range_vec4_f32(
        loc_start, q_pos + 1, kv_base, D_head, lane, use_int8,
        ta->k_bf16, ta->v_bf16, ta->k_i8, ta->v_i8, ta->k_sc, ta->v_sc,
        q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
    );
    if (n_rem_pages > 0) {
        const int n_op = out_op[0], n_cl = out_cl[0];
        for (int oi = 0; oi < n_op; ++oi) {
            const int64_t t0 = (int64_t)sink_len + (int64_t)out_op[1 + oi] * page_sz;
            accum_exact_range_vec4_f32(
                t0, t0 + page_sz, kv_base, D_head, lane, use_int8,
                ta->k_bf16, ta->v_bf16, ta->k_i8, ta->v_i8, ta->k_sc, ta->v_sc,
                q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
            );
        }
        const int64_t u_base = (int64_t)hkv * D_head * ta->rank_r;
        for (int ci = 0; ci < n_cl; ++ci) {
            eval_lean_m63_closed_node_f32(
                ta, (int64_t)out_cl[1 + ci], bhkv_idx, n_base, u_base, lane, s_rk, q_norm,
                q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
            );
        }
    }
    const int d4 = lane << 2;
    const float inv_z = (z_acc > 0.0f) ? (1.0f / z_acc) : 0.0f;
    const float* va = (ta->v_kv_anchor != nullptr) ? (ta->v_kv_anchor + (int64_t)hkv * D_head) : nullptr;
    if (d4 + 3 < D_head) {
        op[d4] = __float2bfloat16_rn(o0 * inv_z + (va ? va[d4] : 0.0f));
        op[d4 + 1] = __float2bfloat16_rn(o1 * inv_z + (va ? va[d4 + 1] : 0.0f));
        op[d4 + 2] = __float2bfloat16_rn(o2 * inv_z + (va ? va[d4 + 2] : 0.0f));
        op[d4 + 3] = __float2bfloat16_rn(o3 * inv_z + (va ? va[d4 + 3] : 0.0f));
    }
}

// __noinline__ closed-cell split evaluator (13 args, constant-bank ta* -> 0/0/0 spills!)
__device__ __noinline__ void accum_lean_m63_closed_slice_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    const int32_t* __restrict__ cl_lst, int start_i, int stride_i, int n_cl,
    int hkv, int lane, float* s_rk, float* __restrict__ dst,
    float q0, float q1, float q2, float q3
) {
    const int D_head = ta->D_head, d4 = lane << 2;
    const bool v4 = (d4 + 3 < D_head);
    float m_acc = -INFINITY, z_acc = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (start_i < n_cl) {
        const int64_t n_base = (int64_t)hkv * ta->n_nodes;
        const int64_t u_base = (int64_t)hkv * D_head * ta->rank_r;
        const float q_norm = sqrtf(fmaxf(warp_sum_f32(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)))), 0.0f));
        for (int ci = start_i; ci < n_cl; ci += stride_i) {
            eval_lean_m63_closed_node_f32(
                ta, (int64_t)cl_lst[1 + ci], (int64_t)hkv, n_base, u_base, lane, s_rk, q_norm,
                q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3
            );
        }
    }
    if (lane == 0) { dst[0] = m_acc; dst[1] = z_acc; }
    if (v4) { dst[2 + d4] = o0; dst[2 + d4 + 1] = o1; dst[2 + d4 + 2] = o2; dst[2 + d4 + 3] = o3; }
}
'''
