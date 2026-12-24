# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CUDA C++ Phase 2B Lean #67 (3-Band U67) & #68 (Tail-Stop + Bennett 2nd-Order Closed Cells)."""

from __future__ import annotations

__all__ = ["CUDA_M67_M68_SRC"]

CUDA_M67_M68_SRC: str = r'''
// Lean Modules #67 + #68 Device Helpers (__grid_constant__ Phase2BM67ArgsV80, 0 local-mem spills!)
struct Phase2BM67ArgsV80 {
    __nv_bfloat16 *pair_r, *pair_rho;
    float *cov_proj, *var_perp;
    const int8_t *band_tbl, *band_has_slow;
    float tail_eps;
    int use_bennett, use_hybrid;
};

__device__ __forceinline__ float phi68_f32(float t) {
    if (t > 80.0f) return INFINITY;
    if (fabsf(t) < 1.0e-3f) return fmaxf(1.0e-30f, 0.5f + t * ((1.0f / 6.0f) + t * (1.0f / 24.0f)));
    return fmaxf(1.0e-30f, (expm1f(t) - t) / (t * t));
}

__device__ __forceinline__ void update_leaves_and_ancestors_m67_f32(
    cg::grid_group& grid,
    const Phase2BTreeArgsV80* __restrict__ ta,
    const Phase2BM67ArgsV80* __restrict__ m67,
    int B, int64_t p0, int64_t p1, int g_warp, int total_warps, int lane
) {
    if (p1 <= p0 || m67->pair_r == nullptr) return;
    const int H_kv = ta->H_kv, D_head = ta->D_head, m_h = D_head >> 1, Max_T = ta->Max_T;
    const int sink_len = ta->sink_len, page_sz = ta->page_sz, num_levels = ta->num_levels;
    const int n_nodes = ta->n_nodes, use_int8 = ta->use_int8, rk = ta->key_rank_r;
    const int rc = (rk < 4) ? rk : 4;
    const int64_t n_p = p1 - p0, tot_l = (int64_t)B * H_kv * n_p;
    for (int64_t idx = g_warp; idx < tot_l; idx += total_warps) {
        const int64_t pg = p0 + (idx % n_p), tmp = idx / n_p;
        const int hkv = (int)(tmp % H_kv), b = (int)(tmp / H_kv);
        const int64_t kv_base = ((int64_t)b * H_kv + hkv) * Max_T;
        const int64_t n_base = ((int64_t)b * H_kv + hkv) * n_nodes;
        const int64_t v_off = (n_base + pg) * D_head, p_off = (n_base + pg) * m_h;
        const int64_t w_base = (int64_t)hkv * D_head * rk;
        const int64_t t0 = (int64_t)sink_len + pg * page_sz;
        for (int j = lane; j < m_h; j += 32) {
            const float kmx = ta->k_mean[v_off + j], kmy = ta->k_mean[v_off + m_h + j];
            float pr_m = 0.0f, rho_m = 0.0f;
            for (int64_t t = t0; t < t0 + page_sz; ++t) {
                const float kx = load_kv_f32(t, j, kv_base, D_head, use_int8, ta->k_bf16, ta->k_i8, ta->k_sc);
                const float ky = load_kv_f32(t, m_h + j, kv_base, D_head, use_int8, ta->k_bf16, ta->k_i8, ta->k_sc);
                pr_m = fmaxf(pr_m, hypotf(kx, ky));
                rho_m = fmaxf(rho_m, hypotf(kx - kmx, ky - kmy));
            }
            m67->pair_r[p_off + j] = __float2bfloat16_ru(pr_m);
            m67->pair_rho[p_off + j] = __float2bfloat16_ru(rho_m);
        }

        float* cp = m67->cov_proj + (n_base + pg) * 10LL;
        if (lane < 10) cp[lane] = 0.0f;
        __syncwarp();
        float vp_acc = 0.0f;
        for (int64_t t = t0; t < t0 + page_sz; ++t) {
            float z0 = 0.f, z1 = 0.f, z2 = 0.f, z3 = 0.f;
            if (ta->w_k_basis != nullptr) {
                for (int d = lane; d < D_head; d += 32) {
                    const float kc = load_kv_f32(t, d, kv_base, D_head, use_int8, ta->k_bf16, ta->k_i8, ta->k_sc)
                        - ta->k_mean[v_off + d];
                    if (rc > 0) z0 = fmaf(kc, ta->w_k_basis[w_base + d * rk + 0], z0);
                    if (rc > 1) z1 = fmaf(kc, ta->w_k_basis[w_base + d * rk + 1], z1);
                    if (rc > 2) z2 = fmaf(kc, ta->w_k_basis[w_base + d * rk + 2], z2);
                    if (rc > 3) z3 = fmaf(kc, ta->w_k_basis[w_base + d * rk + 3], z3);
                }
            }
            z0 = warp_sum_f32(z0); z1 = warp_sum_f32(z1); z2 = warp_sum_f32(z2); z3 = warp_sum_f32(z3);
            float kp_sq = 0.0f;
            for (int d = lane; d < D_head; d += 32) {
                float kr = load_kv_f32(t, d, kv_base, D_head, use_int8, ta->k_bf16, ta->k_i8, ta->k_sc)
                    - ta->k_mean[v_off + d];
                if (ta->w_k_basis != nullptr) {
                    if (rc > 0) kr -= z0 * ta->w_k_basis[w_base + d * rk + 0];
                    if (rc > 1) kr -= z1 * ta->w_k_basis[w_base + d * rk + 1];
                    if (rc > 2) kr -= z2 * ta->w_k_basis[w_base + d * rk + 2];
                    if (rc > 3) kr -= z3 * ta->w_k_basis[w_base + d * rk + 3];
                }
                kp_sq = fmaf(kr, kr, kp_sq);
            }
            vp_acc += warp_sum_f32(kp_sq);
            if (lane == 0) {
                cp[0] = fmaf(z0, z0, cp[0]); cp[1] = fmaf(z0, z1, cp[1]);
                cp[2] = fmaf(z0, z2, cp[2]); cp[3] = fmaf(z0, z3, cp[3]);
                cp[4] = fmaf(z1, z1, cp[4]); cp[5] = fmaf(z1, z2, cp[5]);
                cp[6] = fmaf(z1, z3, cp[6]); cp[7] = fmaf(z2, z2, cp[7]);
                cp[8] = fmaf(z2, z3, cp[8]); cp[9] = fmaf(z3, z3, cp[9]);
            }
        }
        const float inv_s = 1.0f / fmaxf((float)page_sz, 1.0f);
        if (lane < 10) cp[lane] *= inv_s;
        if (lane == 0) m67->var_perp[n_base + pg] = fmaxf(0.0f, vp_acc * inv_s);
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
            const int64_t id_l = c_off + (pa << 1), id_r = id_l + 1, id_p = p_off + pa;
            const float nl = ta->counts[n_base + id_l], nr = ta->counts[n_base + id_r];
            const float inv_np = 1.0f / fmaxf(nl + nr, 1.0f);
            const float wl = nl * inv_np, wr = nr * inv_np;
            const int64_t vl_off = (n_base + id_l) * D_head, vr_off = (n_base + id_r) * D_head;
            const int64_t vp_off = (n_base + id_p) * D_head;
            const int64_t pl_off = (n_base + id_l) * m_h, pr_off = (n_base + id_r) * m_h;
            const int64_t pp_off = (n_base + id_p) * m_h, w_base = (int64_t)hkv * D_head * rk;

            for (int j = lane; j < m_h; j += 32) {
                const float dlx = ta->k_mean[vl_off + j] - ta->k_mean[vp_off + j];
                const float dly = ta->k_mean[vl_off + m_h + j] - ta->k_mean[vp_off + m_h + j];
                const float drx = ta->k_mean[vr_off + j] - ta->k_mean[vp_off + j];
                const float dry = ta->k_mean[vr_off + m_h + j] - ta->k_mean[vp_off + m_h + j];
                m67->pair_r[pp_off + j] = __float2bfloat16_ru(fmaxf(
                    __bfloat162float(m67->pair_r[pl_off + j]), __bfloat162float(m67->pair_r[pr_off + j])));
                m67->pair_rho[pp_off + j] = __float2bfloat16_ru(fmaxf(
                    __bfloat162float(m67->pair_rho[pl_off + j]) + hypotf(dlx, dly),
                    __bfloat162float(m67->pair_rho[pr_off + j]) + hypotf(drx, dry)));
            }
            float l0 = 0.f, l1 = 0.f, l2 = 0.f, l3 = 0.f, r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
            if (ta->w_k_basis != nullptr) {
                for (int d = lane; d < D_head; d += 32) {
                    const float dl = ta->k_mean[vl_off + d] - ta->k_mean[vp_off + d];
                    const float dr = ta->k_mean[vr_off + d] - ta->k_mean[vp_off + d];
                    const float* wp = ta->w_k_basis + w_base + d * rk;
                    if (rc > 0) { l0 = fmaf(dl, wp[0], l0); r0 = fmaf(dr, wp[0], r0); }
                    if (rc > 1) { l1 = fmaf(dl, wp[1], l1); r1 = fmaf(dr, wp[1], r1); }
                    if (rc > 2) { l2 = fmaf(dl, wp[2], l2); r2 = fmaf(dr, wp[2], r2); }
                    if (rc > 3) { l3 = fmaf(dl, wp[3], l3); r3 = fmaf(dr, wp[3], r3); }
                }
            }
            l0 = warp_sum_f32(l0); l1 = warp_sum_f32(l1); l2 = warp_sum_f32(l2); l3 = warp_sum_f32(l3);
            r0 = warp_sum_f32(r0); r1 = warp_sum_f32(r1); r2 = warp_sum_f32(r2); r3 = warp_sum_f32(r3);
            float del_sq = 0.0f, der_sq = 0.0f;
            for (int d = lane; d < D_head; d += 32) {
                float dl = ta->k_mean[vl_off + d] - ta->k_mean[vp_off + d];
                float dr = ta->k_mean[vr_off + d] - ta->k_mean[vp_off + d];
                if (ta->w_k_basis != nullptr) {
                    const float* wp = ta->w_k_basis + w_base + d * rk;
                    if (rc > 0) { dl -= l0 * wp[0]; dr -= r0 * wp[0]; }
                    if (rc > 1) { dl -= l1 * wp[1]; dr -= r1 * wp[1]; }
                    if (rc > 2) { dl -= l2 * wp[2]; dr -= r2 * wp[2]; }
                    if (rc > 3) { dl -= l3 * wp[3]; dr -= r3 * wp[3]; }
                }
                del_sq = fmaf(dl, dl, del_sq); der_sq = fmaf(dr, dr, der_sq);
            }
            del_sq = warp_sum_f32(del_sq); der_sq = warp_sum_f32(der_sq);
            if (lane == 0) {
                const float* cl = m67->cov_proj + (n_base + id_l) * 10LL;
                const float* cr = m67->cov_proj + (n_base + id_r) * 10LL;
                float* cp = m67->cov_proj + (n_base + id_p) * 10LL;
                cp[0] = fmaf(wl, cl[0]+l0*l0, wr*(cr[0]+r0*r0)); cp[1] = fmaf(wl, cl[1]+l0*l1, wr*(cr[1]+r0*r1));
                cp[2] = fmaf(wl, cl[2]+l0*l2, wr*(cr[2]+r0*r2)); cp[3] = fmaf(wl, cl[3]+l0*l3, wr*(cr[3]+r0*r3));
                cp[4] = fmaf(wl, cl[4]+l1*l1, wr*(cr[4]+r1*r1)); cp[5] = fmaf(wl, cl[5]+l1*l2, wr*(cr[5]+r1*r2));
                cp[6] = fmaf(wl, cl[6]+l1*l3, wr*(cr[6]+r1*r3)); cp[7] = fmaf(wl, cl[7]+l2*l2, wr*(cr[7]+r2*r2));
                cp[8] = fmaf(wl, cl[8]+l2*l3, wr*(cr[8]+r2*r3)); cp[9] = fmaf(wl, cl[9]+l3*l3, wr*(cr[9]+r3*r3));
                m67->var_perp[n_base + id_p] = fmaxf(0.0f, fmaf(
                    wl, m67->var_perp[n_base + id_l] + del_sq, wr * (m67->var_perp[n_base + id_r] + der_sq)));
            }
        }
        grid.sync();
    }
}

__device__ __forceinline__ float3 score_node_u67_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    const Phase2BM67ArgsV80* __restrict__ m67,
    int64_t n_base, int64_t nid, int lv, int lane,
    const __nv_bfloat16* __restrict__ qp, float attn_scale, float q_norm
) {
    const int D_head = ta->D_head, m_h = D_head >> 1;
    const int64_t v_off = (n_base + nid) * D_head, p_off = (n_base + nid) * m_h;
    const int8_t* b_lv = m67->band_tbl + (int64_t)lv * m_h;
    const float eps_c = (float)(D_head + 2) * 1.1920929e-7f;
    float u_sum = 0.0f, u_sl = 0.0f, bx_sum = 0.0f;
    for (int j = lane; j < m_h; j += 32) {
        const float qx = __bfloat162float(qp[j]) * attn_scale;
        const float qy = __bfloat162float(qp[m_h + j]) * attn_scale;
        const float qn = hypotf(qx, qy);
        const float kmnx = __bfloat162float(ta->k_min[v_off + j]);
        const float kmxx = __bfloat162float(ta->k_max[v_off + j]);
        const float kmny = __bfloat162float(ta->k_min[v_off + m_h + j]);
        const float kmxy = __bfloat162float(ta->k_max[v_off + m_h + j]);
        const float bx_p = ((qx >= 0.0f) ? qx * kmxx : qx * kmnx) + ((qy >= 0.0f) ? qy * kmxy : qy * kmny);
        const float ab_p = fabsf(qx) * fmaxf(fabsf(kmnx), fabsf(kmxx)) + fabsf(qy) * fmaxf(fabsf(kmny), fabsf(kmxy));
        const float box_j = fmaf(eps_c, ab_p, bx_p);
        const float dot_j = fmaf(qx, ta->k_mean[v_off + j], qy * ta->k_mean[v_off + m_h + j]);
        const float loc_j = fmaf(__bfloat162float(m67->pair_rho[p_off + j]), qn, dot_j);
        const float dsk_j = __bfloat162float(m67->pair_r[p_off + j]) * qn;
        const int8_t bm = b_lv[j];
        float uj = (bm == 0) ? fminf(box_j, loc_j)
                 : ((bm == 1) ? fminf(fminf(box_j, loc_j), dsk_j) : fminf(box_j, dsk_j));
        u_sum += uj;
        if (bm == 0) u_sl += uj;
        bx_sum += dot_j;
    }
    const float bar_x = warp_sum_f32(bx_sum);
    const float u_3b = warp_sum_f32(u_sum);
    const float u_67 = fminf(u_3b, fmaf(q_norm, ta->radius[n_base + nid], bar_x));
    const float u_slow = (m67->band_has_slow[lv] > 0) ? warp_sum_f32(u_sl) : u_67;
    return make_float3(u_67, u_slow, bar_x);
}

__device__ __forceinline__ int node_level_from_id_f32(const int64_t* lvl_offsets, int num_levels, int64_t nid) {
    int lv = 0;
    for (int l = 1; l < num_levels; ++l) if (nid >= lvl_offsets[l]) lv = l;
    return lv;
}

__device__ __forceinline__ void eval_m67_m68_closed_node_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    const Phase2BM67ArgsV80* __restrict__ m67,
    int64_t nid, int lv, int64_t bhkv_idx, int64_t n_base, int64_t u_base, int hkv,
    int lane, float* s_rk, const __nv_bfloat16* __restrict__ qp, float attn_scale, float q_norm,
    float q0, float q1, float q2, float q3,
    float& m_acc, float& z_acc, float& o0, float& o1, float& o2, float& o3
) {
    const float cnt_g = ta->counts[n_base + nid];
    if (cnt_g <= 0.0f) return;
    const int D_head = ta->D_head, n_nodes = ta->n_nodes, cross_off = ta->cross_off, rank_r = ta->rank_r;
    const int rk = ta->key_rank_r, rc = (rk < 4) ? rk : 4;
    const int d4 = lane << 2;
    const bool v4 = (d4 + 3 < D_head);
    const int64_t v_off = (n_base + nid) * D_head;

    float lo_b = 0.0f, hi_b = 0.0f, abs_b = 0.0f, c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    if (v4) {
        const uint2 u_mn = *reinterpret_cast<const uint2*>(ta->k_min + v_off + d4);
        const uint2 u_mx = *reinterpret_cast<const uint2*>(ta->k_max + v_off + d4);
        const __nv_bfloat162* mn2 = reinterpret_cast<const __nv_bfloat162*>(&u_mn);
        const __nv_bfloat162* mx2 = reinterpret_cast<const __nv_bfloat162*>(&u_mx);
        const float2 fmn0 = __bfloat1622float2(mn2[0]), fmn1 = __bfloat1622float2(mn2[1]);
        const float2 fmx0 = __bfloat1622float2(mx2[0]), fmx1 = __bfloat1622float2(mx2[1]);
        lo_b = fmaf(q0, (q0 >= 0.f) ? fmn0.x : fmx0.x, fmaf(q1, (q1 >= 0.f) ? fmn0.y : fmx0.y,
               fmaf(q2, (q2 >= 0.f) ? fmn1.x : fmx1.x, q3 * ((q3 >= 0.f) ? fmn1.y : fmx1.y))));
        hi_b = fmaf(q0, (q0 >= 0.f) ? fmx0.x : fmn0.x, fmaf(q1, (q1 >= 0.f) ? fmx0.y : fmn0.y,
               fmaf(q2, (q2 >= 0.f) ? fmx1.x : fmn1.x, q3 * ((q3 >= 0.f) ? fmx1.y : fmn1.y))));
        abs_b = fmaf(fabsf(q0), fmaxf(fabsf(fmn0.x), fabsf(fmx0.x)),
                fmaf(fabsf(q1), fmaxf(fabsf(fmn0.y), fabsf(fmx0.y)),
                fmaf(fabsf(q2), fmaxf(fabsf(fmn1.x), fabsf(fmx1.x)),
                     fabsf(q3) * fmaxf(fabsf(fmn1.y), fabsf(fmx1.y)))));
    }
    const float3 sc67 = score_node_u67_f32(ta, m67, n_base, nid, lv, lane, qp, attn_scale, q_norm);
    const float bar_x = sc67.z;
    const float dot_eps = ((float)(D_head + 2) * 1.1920929e-7f) * warp_sum_f32(abs_b);
    const float lo_x = warp_sum_f32(lo_b) - dot_eps;
    const float u_cap = fminf(warp_sum_f32(hi_b) + dot_eps, sc67.x);
    const float w_g = fmaxf(u_cap - lo_x, 0.0f);

    float m_cert = bar_x + ((w_g <= 1.0f) ? (0.0625f * w_g * w_g) : 0.0f);
    if (m67->use_bennett != 0) {
        float qz0 = 0.f, qz1 = 0.f, qz2 = 0.f, qz3 = 0.f;
        const float* wp = (ta->w_k_basis != nullptr) ? (ta->w_k_basis + (int64_t)hkv * D_head * rk + d4 * rk) : nullptr;
        if (wp != nullptr && v4) {
            if (rc > 0) qz0 = fmaf(q0, wp[0], fmaf(q1, wp[rk], fmaf(q2, wp[2*rk], q3 * wp[3*rk])));
            if (rc > 1) qz1 = fmaf(q0, wp[1], fmaf(q1, wp[rk+1], fmaf(q2, wp[2*rk+1], q3 * wp[3*rk+1])));
            if (rc > 2) qz2 = fmaf(q0, wp[2], fmaf(q1, wp[rk+2], fmaf(q2, wp[2*rk+2], q3 * wp[3*rk+2])));
            if (rc > 3) qz3 = fmaf(q0, wp[3], fmaf(q1, wp[rk+3], fmaf(q2, wp[2*rk+3], q3 * wp[3*rk+3])));
        }
        qz0 = warp_sum_f32(qz0); qz1 = warp_sum_f32(qz1); qz2 = warp_sum_f32(qz2); qz3 = warp_sum_f32(qz3);
        float qp_sq = 0.0f;
        if (v4) {
            float r0 = q0, r1 = q1, r2 = q2, r3 = q3;
            if (wp != nullptr) {
                if (rc > 0) { r0 -= qz0*wp[0]; r1 -= qz0*wp[rk]; r2 -= qz0*wp[2*rk]; r3 -= qz0*wp[3*rk]; }
                if (rc > 1) { r0 -= qz1*wp[1]; r1 -= qz1*wp[rk+1]; r2 -= qz1*wp[2*rk+1]; r3 -= qz1*wp[3*rk+1]; }
                if (rc > 2) { r0 -= qz2*wp[2]; r1 -= qz2*wp[rk+2]; r2 -= qz2*wp[2*rk+2]; r3 -= qz2*wp[3*rk+2]; }
                if (rc > 3) { r0 -= qz3*wp[3]; r1 -= qz3*wp[rk+3]; r2 -= qz3*wp[2*rk+3]; r3 -= qz3*wp[3*rk+3]; }
            }
            qp_sq = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
        }
        const float q_perp_n = sqrtf(fmaxf(warp_sum_f32(qp_sq), 0.0f));
        const float* cp = m67->cov_proj + (n_base + nid) * 10LL;
        const float vx = qz0*qz0*cp[0] + 2.f*qz0*(qz1*cp[1] + qz2*cp[2] + qz3*cp[3])
            + qz1*qz1*cp[4] + 2.f*qz1*(qz2*cp[5] + qz3*cp[6])
            + qz2*qz2*cp[7] + 2.f*qz2*qz3*cp[8] + qz3*qz3*cp[9];
        const float sig_x = sqrtf(fmaxf(vx, 0.0f));
        const float sig_y = q_perp_n * sqrtf(fmaxf(m67->var_perp[n_base + nid], 0.0f));
        const float a = fmaxf(bar_x - lo_x, 0.0f), b = fmaxf(u_cap - bar_x, 0.0f), ab = a * b;
        const float d_lo = fmaxf(0.0f, sig_x - sig_y);
        const float vlo = fminf(ab, d_lo * d_lo), vhi = fminf(ab, (sig_x + sig_y) * (sig_x + sig_y));
        const float log_lo = bar_x + log1pf(fmaxf(0.0f, phi68_f32(-a) * vlo));
        float ben_hi = (b <= 40.0f) ? log1pf(fmaxf(0.0f, phi68_f32(b) * vhi)) : 0.0f;
        if (b > 40.0f && vhi > 0.0f) {
            const float lh = b + logf(vhi) - 2.f * logf(b); ben_hi = fmaxf(lh, 0.f) + log1pf(expf(-fabsf(lh)));
        }
        const float log_hi = bar_x + fminf(ben_hi, b);
        const float lo_c = fminf(log_lo, log_hi);
        m_cert = ((a + b) <= 1.0f) ? (0.5f * (lo_c + log_hi)) : lo_c;
    }

    const float a_raw = fmaxf(bar_x - lo_x, 0.0f), h_raw = fmaxf(w_g - a_raw, 0.0f);
    const float a_eff = fminf(a_raw, fmaxf(cnt_g - 1.0f, 0.0f) * h_raw);
    const float b64 = 1.0f / fmaxf(1.0f, (64.0f / 63.0f) * a_eff);
    const float sum_ah = a_eff + h_raw, e_d = __expf(-sum_ah);
    const float sec_num = (sum_ah > 1.0e-4f) ? (1.0f - e_d) : (sum_ah * (1.0f - 0.5f * sum_ah));
    const float sec_den = fmaxf(fmaf(h_raw, e_d, a_eff), 1.0e-30f);
    const float beta_u = fminf(b64, (a_eff > 1.0e-12f && h_raw > 1.0e-12f) ? (sec_num / sec_den) : b64);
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
        const float* rph = ta->r_proj_hi + (bhkv_idx * (int64_t)(n_nodes - cross_off) + c_slot) * D_head * rank_r;
        const float* ub = ta->u_basis + u_base;
        for (int ri = 0; ri < r_eff; ++ri) {
            float zr = v4 ? fmaf(q0, rph[d4*rank_r+ri], fmaf(q1, rph[(d4+1)*rank_r+ri],
                            fmaf(q2, rph[(d4+2)*rank_r+ri], q3 * rph[(d4+3)*rank_r+ri]))) : 0.0f;
            zr = warp_sum_f32(zr);
            if (lane == 0) s_rk[ri] = zr;
        }
        __syncwarp();
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
        if (v4) {
            float l0 = 0.f, l1 = 0.f, l2 = 0.f, l3 = 0.f;
            for (int ri = 0; ri < r_eff; ++ri) {
                const float zr = s_rk[ri];
                l0 = fmaf(zr, ub[d4*rank_r+ri], l0); l1 = fmaf(zr, ub[(d4+1)*rank_r+ri], l1);
                l2 = fmaf(zr, ub[(d4+2)*rank_r+ri], l2); l3 = fmaf(zr, ub[(d4+3)*rank_r+ri], l3);
            }
            const float s_tot = beta_u * inv_cnt;
            p0 = fmaf(s_tot, l0, c0); p1 = fmaf(s_tot, l1, c1);
            p2 = fmaf(s_tot, l2, c2); p3 = fmaf(s_tot, l3, c3);
        }
        const float pnorm = sqrtf(fmaxf(warp_sum_f32(fmaf(p0, p0, fmaf(p1, p1, fmaf(p2, p2, p3 * p3)))), 0.0f));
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

__device__ __forceinline__ void select_m67_m68_frontier_lists_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    const Phase2BM67ArgsV80* __restrict__ m67,
    int64_t n_rem_pages, int64_t new_len0, int64_t bhkv_idx, int hq, int b_open, int lane,
    int32_t* __restrict__ fr_idx_sc, float* __restrict__ fr_ub_sc,
    const __nv_bfloat16* __restrict__ qp, float attn_scale,
    float q0, float q1, float q2, float q3
) {
    const int64_t n_base = bhkv_idx * ta->n_nodes, kv_base = bhkv_idx * ta->Max_T;
    const int num_levels = ta->num_levels, b_cap = min(max(b_open, 0), 256);
    const int k_beam = min(max(ta->beam_width, 1), 64), hyb = m67->use_hybrid;
    const float q_norm = sqrtf(fmaxf(warp_sum_f32(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)))), 0.0f));
    float qp_l = 0.0f, q_anc = 0.0f, a_norm = 0.0f, b_norm = q_norm;
    if (hyb) precompute_query_proj_m66_f32(ta, (int)(bhkv_idx % ta->H_kv), lane, q0, q1, q2, q3, q_norm,
        qp_l, q_anc, a_norm, b_norm);
    const int64_t loc_start = (int64_t)ta->sink_len + n_rem_pages * ta->page_sz;
    float m_open_lo = -INFINITY, z_open_lo = 0.0f, dm0 = 0.f, dm1 = 0.f, dm2 = 0.f, dm3 = 0.f;
    accum_exact_range_vec4_f32(0, (int64_t)ta->sink_len, kv_base, ta->D_head, lane, ta->use_int8, ta->k_bf16,
        ta->v_bf16, ta->k_i8, ta->v_i8, ta->k_sc, ta->v_sc, q0, q1, q2, q3, m_open_lo, z_open_lo, dm0, dm1, dm2, dm3);
    accum_exact_range_vec4_f32(loc_start, new_len0, kv_base, ta->D_head, lane, ta->use_int8, ta->k_bf16,
        ta->v_bf16, ta->k_i8, ta->v_i8, ta->k_sc, ta->v_sc, q0, q1, q2, q3, m_open_lo, z_open_lo, dm0, dm1, dm2, dm3);
    int32_t *cur_id = fr_idx_sc + (int64_t)hq * 1056LL, *nxt_id = fr_idx_sc + (int64_t)(2048 + hq) * 1056LL;
    int32_t *op_out = fr_idx_sc + (int64_t)(4096 + hq) * 1056LL, *cl_out = fr_idx_sc + (int64_t)(6144 + hq) * 1056LL;
    float *cur_u = fr_ub_sc + (int64_t)hq * 1056LL, *cur_s = fr_ub_sc + (int64_t)(2048 + hq) * 1056LL;
    float *cl_u = fr_ub_sc + (int64_t)(4096 + hq) * 1056LL, *cl_bx = fr_ub_sc + (int64_t)(6144 + hq) * 1056LL;
    int top_lv = 0, cur_n = 0, cl_n = 0, op_n = 0;
    while ((top_lv + 1) < num_levels && ((int64_t)1 << (top_lv + 1)) <= n_rem_pages) ++top_lv;
    int64_t rem_pos = 0;
    for (int lv = top_lv; lv > 0; --lv) {
        const int64_t sp = (int64_t)1 << lv;
        while (rem_pos + sp <= n_rem_pages) {
            if (cur_n < 544) {
                if (lane == 0) cur_id[cur_n] = (int32_t)(ta->lvl_offsets[lv] + (rem_pos >> lv));
                ++cur_n;
            }
            rem_pos += sp;
        }
        __syncwarp();
        for (int i = 0; i < cur_n; ++i) {
            const int64_t nid = (int64_t)cur_id[i];
            const float3 sc = score_node_u67_f32(ta, m67, n_base, nid, lv, lane, qp, attn_scale, q_norm);
            float ut = sc.x;
            if (hyb) ut = tighten_u66_f32(ta, nid, n_base, lane, sc.x, q_norm, qp_l, q_anc, a_norm, b_norm);
            if (lane == 0) { cur_u[i] = sc.z; cur_s[i] = sc.y; cl_u[i] = ut; }
        }
        __syncwarp();
        const int k_lv = (lv == 1) ? max((b_cap + 1) >> 1, k_beam)
                       : ((lv == 2) ? max((b_cap + 3) >> 2, k_beam) : k_beam);
        const int max_k_s = max(0, min(270, 1024 - cl_n - cur_n - lv));
        const int k_dir = min(min(max(1, k_lv), 128), max_k_s), k_bx = hyb ? max(1, k_dir >> 1) : k_dir;
        const int k_sl = (lv >= 1 && k_dir >= 2 && k_dir < 128 && (k_dir + 1) <= max_k_s
                          && m67->band_has_slow[lv] > 0) ? 1 : 0;
        int nxt_n = 0;
        const int64_t c_off = ta->lvl_offsets[lv - 1], p_off = ta->lvl_offsets[lv];
        if (lane == 0) {
            int kept_cnt = 0;
            for (int pass = 0; pass < k_dir + k_sl && kept_cnt < cur_n; ++pass) {
                int bi_best = -1; float bv = -INFINITY;
                for (int i = 0; i < cur_n; ++i) {
                    const float v = (pass < k_bx) ? cur_u[i] : ((pass < k_dir) ? cl_u[i] : cur_s[i]);
                    if (v > bv) { bv = v; bi_best = i; }
                }
                if (bi_best < 0 || nxt_n + 2 > 540) break;
                const int64_t loc = (int64_t)cur_id[bi_best] - p_off;
                cur_u[bi_best] = -INFINITY; cur_s[bi_best] = -INFINITY; cl_u[bi_best] = -INFINITY;
                const int32_t ch = (int32_t)(c_off + (loc << 1));
                nxt_id[nxt_n] = ch; nxt_id[nxt_n + 1] = ch + 1; nxt_n += 2;
                ++kept_cnt;
            }
            for (int i = 0; i < cur_n; ++i) if (isfinite(cur_u[i]) && cl_n < 1024) cl_out[1 + (cl_n++)] = cur_id[i];
        }
        nxt_n = __shfl_sync(0xffffffffu, nxt_n, 0); cl_n = __shfl_sync(0xffffffffu, cl_n, 0);
        int32_t* tmp_p = cur_id; cur_id = nxt_id; nxt_id = tmp_p; cur_n = nxt_n;
        __syncwarp();
    }
    while (rem_pos < n_rem_pages && cur_n < 544) {
        if (lane == 0) cur_id[cur_n] = (int32_t)(ta->lvl_offsets[0] + rem_pos); ++cur_n; ++rem_pos;
    }
    __syncwarp();
    for (int i = 0; i < cur_n; ++i) {
        const int64_t nid = (int64_t)cur_id[i];
        const float3 sc = score_node_u67_f32(ta, m67, n_base, nid, 0, lane, qp, attn_scale, q_norm);
        const float ut = hyb ? tighten_u66_f32(ta, nid, n_base, lane, sc.x, q_norm, qp_l, q_anc, a_norm, b_norm) : sc.x;
        if (lane == 0) { cur_u[i] = sc.z; cur_s[i] = sc.z; cl_u[i] = ut; }
    }
    __syncwarp();
    if (lane == 0) {
        const int k_bx0 = hyb ? (b_cap >> 1) : b_cap;
        for (int k = 0; k < b_cap && k < cur_n; ++k) {
            int bi_best = -1; float bv = -INFINITY;
            for (int i = 0; i < cur_n; ++i) {
                const float v = (k < k_bx0) ? cur_u[i] : cl_u[i];
                if (v > bv) { bv = v; bi_best = i; }
            }
            if (bi_best < 0) break;
            const float bx_k = cur_s[bi_best], mn = fmaxf(m_open_lo, bx_k);
            const float ao = isfinite(m_open_lo) ? __expf(m_open_lo - mn) : 0.0f;
            z_open_lo = fmaf(z_open_lo, ao, (float)ta->page_sz * __expf(bx_k - mn));
            m_open_lo = mn;
            op_out[1 + (op_n++)] = cur_id[bi_best]; cur_u[bi_best] = -INFINITY; cl_u[bi_best] = -INFINITY;
        }
        for (int i = 0; i < cur_n; ++i) if (isfinite(cur_u[i]) && cl_n < 1024) cl_out[1 + (cl_n++)] = cur_id[i];
    }
    op_n = __shfl_sync(0xffffffffu, op_n, 0); cl_n = __shfl_sync(0xffffffffu, cl_n, 0);
    m_open_lo = __shfl_sync(0xffffffffu, m_open_lo, 0); z_open_lo = __shfl_sync(0xffffffffu, z_open_lo, 0);
    __syncwarp();
    for (int i = 0; i < cl_n; ++i) {
        const int64_t nid = (int64_t)cl_out[1 + i];
        const int lv = node_level_from_id_f32(ta->lvl_offsets, num_levels, nid);
        const float3 sc = score_node_u67_f32(ta, m67, n_base, nid, lv, lane, qp, attn_scale, q_norm);
        const float ut = hyb ? tighten_u66_f32(ta, nid, n_base, lane, sc.x, q_norm, qp_l, q_anc, a_norm, b_norm) : sc.x;
        if (lane == 0) { cl_u[i] = ut; cl_bx[i] = sc.z; }
    }
    __syncwarp();
    for (int step = 0, n_s2 = min(64, max(0, ta->max_splits)); step < n_s2 && op_n < b_cap && cl_n > 0; ++step) {
        int best_i = -1;
        if (lane == 0) {
            float m_cl = -INFINITY;
            for (int i = 0; i < cl_n; ++i) m_cl = fmaxf(m_cl, cl_u[i]);
            const float m_ref = fmaxf(m_open_lo, m_cl);
            if (isfinite(m_ref)) {
                float u_cl_hi = 0.0f;
                for (int i = 0; i < cl_n; ++i) {
                    const float cnt = ta->counts[n_base + (int64_t)cl_out[1 + i]];
                    u_cl_hi = fmaf(cnt, __expf(fminf(0.0f, cl_u[i] - m_ref)), u_cl_hi);
                }
                const float l_op_sc = isfinite(m_open_lo) ? (z_open_lo * __expf(fminf(0.0f, m_open_lo - m_ref))) : 0.0f;
                if (u_cl_hi > m67->tail_eps * l_op_sc) {
                    float bv = -INFINITY;
                    for (int i = 0; i < cl_n; ++i) {
                        const int lv = node_level_from_id_f32(ta->lvl_offsets, num_levels, (int64_t)cl_out[1 + i]);
                        const float v = hyb ? cl_u[i] : cl_bx[i];
                        if ((lv == 0 || cl_n < 1024) && v > bv) { bv = v; best_i = i; }
                    }
                }
            }
        }
        best_i = __shfl_sync(0xffffffffu, best_i, 0);
        if (best_i < 0) break;
        const int64_t nid = (int64_t)cl_out[1 + best_i];
        const int lv = node_level_from_id_f32(ta->lvl_offsets, num_levels, nid);
        if (lv == 0) {
            if (lane == 0) {
                const float bx_k = cl_bx[best_i], mn = fmaxf(m_open_lo, bx_k);
                const float ao = isfinite(m_open_lo) ? __expf(m_open_lo - mn) : 0.0f;
                z_open_lo = fmaf(z_open_lo, ao, (float)ta->page_sz * __expf(bx_k - mn));
                m_open_lo = mn; op_out[1 + op_n] = (int32_t)nid;
                cl_out[1 + best_i] = cl_out[cl_n]; cl_u[best_i] = cl_u[cl_n - 1]; cl_bx[best_i] = cl_bx[cl_n - 1];
            }
            ++op_n; --cl_n; __syncwarp();
        } else {
            const int64_t ch_l = ta->lvl_offsets[lv - 1] + ((nid - ta->lvl_offsets[lv]) << 1), ch_r = ch_l + 1;
            const float3 scl = score_node_u67_f32(ta, m67, n_base, ch_l, lv - 1, lane, qp, attn_scale, q_norm);
            const float3 scr = score_node_u67_f32(ta, m67, n_base, ch_r, lv - 1, lane, qp, attn_scale, q_norm);
            float utl = scl.x, utr = scr.x;
            if (hyb) {
                utl = tighten_u66_f32(ta, ch_l, n_base, lane, scl.x, q_norm, qp_l, q_anc, a_norm, b_norm);
                utr = tighten_u66_f32(ta, ch_r, n_base, lane, scr.x, q_norm, qp_l, q_anc, a_norm, b_norm);
            }
            if (lane == 0) {
                cl_out[1 + best_i] = (int32_t)ch_l; cl_u[best_i] = utl; cl_bx[best_i] = scl.z;
                cl_out[1 + cl_n] = (int32_t)ch_r; cl_u[cl_n] = utr; cl_bx[cl_n] = scr.z;
            }
            ++cl_n; __syncwarp();
        }
    }
    if (lane == 0) { op_out[0] = op_n; cl_out[0] = cl_n; }
    __syncwarp();
}

__device__ __forceinline__ void accum_m67_m68_closed_slice_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    const Phase2BM67ArgsV80* __restrict__ m67,
    const int32_t* __restrict__ cl_lst, int sp_off, int sp_step, int n_cl, int hkv, int lane,
    float* s_rk, float* __restrict__ dst, const __nv_bfloat16* __restrict__ qp, float attn_scale,
    float q0, float q1, float q2, float q3
) {
    const int D_head = ta->D_head, d4 = lane << 2;
    const bool v4 = (d4 + 3 < D_head);
    const int64_t n_base = (int64_t)hkv * ta->n_nodes;
    const int64_t u_base = (int64_t)hkv * D_head * ta->rank_r;
    const float q_norm = sqrtf(fmaxf(warp_sum_f32(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)))), 0.0f));
    float m_acc = -INFINITY, z_acc = 0.0f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    for (int ci = sp_off; ci < n_cl; ci += sp_step) {
        const int64_t nid = (int64_t)cl_lst[1 + ci];
        const int lv = node_level_from_id_f32(ta->lvl_offsets, ta->num_levels, nid);
        eval_m67_m68_closed_node_f32(ta, m67, nid, lv, (int64_t)hkv, n_base, u_base, hkv, lane, s_rk,
            qp, attn_scale, q_norm, q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3);
    }
    if (lane == 0) { dst[0] = m_acc; dst[1] = z_acc; }
    if (v4) { dst[2 + d4] = o0; dst[2 + d4 + 1] = o1; dst[2 + d4 + 2] = o2; dst[2 + d4 + 3] = o3; }
}

__device__ __forceinline__ void run_m67_m68_sparse_frontier_f32(
    const Phase2BTreeArgsV80* __restrict__ ta,
    const Phase2BM67ArgsV80* __restrict__ m67,
    int64_t pos0, int64_t bhkv_idx, int64_t kv_base, int hkv, int hq, int b_open, int lane,
    float* s_rk, int32_t* __restrict__ fr_idx_sc, float* __restrict__ fr_ub_sc,
    const __nv_bfloat16* __restrict__ qp, __nv_bfloat16* __restrict__ op, float attn_scale,
    float q0, float q1, float q2, float q3
) {
    const int D_head = ta->D_head, d4 = lane << 2, sink_len = ta->sink_len, page_sz = ta->page_sz;
    const bool v4 = (d4 + 3 < D_head);
    const int64_t n_rem_pages = max((int64_t)0, (pos0 - (int64_t)ta->local_win + 1 - sink_len) / page_sz);
    const int64_t loc_start = (int64_t)sink_len + n_rem_pages * page_sz, new_len0 = pos0 + 1;
    const int64_t n_base = bhkv_idx * ta->n_nodes, u_base = (int64_t)hkv * D_head * ta->rank_r;
    const float q_norm = sqrtf(fmaxf(warp_sum_f32(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)))), 0.0f));
    const int slot = hq & 2047;
    select_m67_m68_frontier_lists_f32(ta, m67, n_rem_pages, new_len0, bhkv_idx, slot, b_open, lane,
        fr_idx_sc, fr_ub_sc, qp, attn_scale, q0, q1, q2, q3);
    float m_acc = -INFINITY, z_acc = 0.0f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    accum_exact_range_vec4_f32(0, (int64_t)sink_len, kv_base, D_head, lane, ta->use_int8, ta->k_bf16,
        ta->v_bf16, ta->k_i8, ta->v_i8, ta->k_sc, ta->v_sc, q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3);
    accum_exact_range_vec4_f32(loc_start, new_len0, kv_base, D_head, lane, ta->use_int8, ta->k_bf16,
        ta->v_bf16, ta->k_i8, ta->v_i8, ta->k_sc, ta->v_sc, q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3);
    const int32_t* op_lst = fr_idx_sc + (int64_t)(4096 + slot) * 1056LL;
    for (int oi = 0; oi < op_lst[0]; ++oi) {
        const int64_t t0 = (int64_t)sink_len + (int64_t)op_lst[1 + oi] * page_sz;
        accum_exact_range_vec4_f32(t0, t0 + page_sz, kv_base, D_head, lane, ta->use_int8, ta->k_bf16,
            ta->v_bf16, ta->k_i8, ta->v_i8, ta->k_sc, ta->v_sc, q0, q1, q2, q3, m_acc, z_acc, o0, o1, o2, o3);
    }
    const int32_t* cl_lst = fr_idx_sc + (int64_t)(6144 + slot) * 1056LL;
    for (int ci = 0; ci < cl_lst[0]; ++ci) {
        const int64_t nid = (int64_t)cl_lst[1 + ci];
        eval_m67_m68_closed_node_f32(ta, m67, nid, node_level_from_id_f32(ta->lvl_offsets, ta->num_levels, nid),
            bhkv_idx, n_base, u_base, hkv, lane, s_rk, qp, attn_scale, q_norm, q0, q1, q2, q3,
            m_acc, z_acc, o0, o1, o2, o3);
    }
    const float inv_z = (z_acc > 0.0f) ? (1.0f / z_acc) : 0.0f;
    const float* va = (ta->v_kv_anchor != nullptr) ? (ta->v_kv_anchor + (int64_t)hkv * D_head) : nullptr;
    if (v4) {
        const float a0 = va ? va[d4] : 0.f, a1 = va ? va[d4 + 1] : 0.f;
        const float a2 = va ? va[d4 + 2] : 0.f, a3 = va ? va[d4 + 3] : 0.f;
        op[d4] = __float2bfloat16_rn(o0 * inv_z + a0); op[d4 + 1] = __float2bfloat16_rn(o1 * inv_z + a1);
        op[d4 + 2] = __float2bfloat16_rn(o2 * inv_z + a2); op[d4 + 3] = __float2bfloat16_rn(o3 * inv_z + a3);
    }
}
'''
