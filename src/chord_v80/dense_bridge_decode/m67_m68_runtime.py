# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lean #67 & #68 Phase 2A Runtime: Bennett 2nd-Order Closed-Cell Evaluation & Prefill/Decode Orchestration."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_bridge.adaptive_frontier import AdaptiveFrontierV80
from chord_v80.dense_bridge.arms import _lookup_calib_bias_v80
from chord_v80.dense_bridge.minimax_math import PerQueryCoverV80
from chord_v80.dense_bridge_decode.cache import IncrementalLayerTreeStateV80
from chord_v80.dense_bridge_decode.config import BridgeDecodeConfigV80
from chord_v80.dense_bridge_decode.decode_frontier_fast import (
    compute_exact_prefix_bounds_batched_step1_v80,
    compute_exact_prefix_bounds_local_v80,
)
from chord_v80.dense_bridge_decode.frontier_ops import (
    _build_cover_for_state_v80,
    _exact_local_causal_attn_v80,
    _layer_calib_for_config_v80,
    _max_p_hi_for_range_v80,
    _resolve_step1_q_pos_v80,
)
from chord_v80.dense_bridge_decode.m67_m68_frontier import (
    M67M68TreeSidecarV80,
    get_or_create_m67_m68_sidecar_v80,
    select_frontier_m67_m68_v80,
)
from chord_v80.dense_bridge_decode.m67_m68_math import eval_m68_bennett_closed_moments_v80

__all__ = [
    "eval_bridge_attn_m67_m68_core_v80",
    "run_bridge_attn_m67_m68_v80",
]


@torch.no_grad()
def eval_bridge_attn_m67_m68_core_v80(
    q_slice: Tensor,
    state: IncrementalLayerTreeStateV80,
    sidecar: M67M68TreeSidecarV80,
    q_pos: Tensor,
    p_hi_q: Tensor,
    fr: AdaptiveFrontierV80,
    *,
    local_window: int,
    use_cross_moment: bool = True,
    m68_bennett_closed: bool = True,
    calib_log_bias: Tensor | None = None,
    row_slice: slice = slice(None),
) -> dict[str, Tensor]:
    """4-dtype FakeCUDA-pure Minimax Bridge attention with Lean #68 Clipped Bennett 2nd-Order Closed-Cell Moments."""
    b_sz, h_q, q_len, d_h = (int(q_slice.size(s)) for s in range(4))
    h_kv, max_t, g_rep = state.num_kv_heads, state.max_seq_len, h_q // state.num_kv_heads
    dev, dt, scale_f = q_slice.device, state.acc_dtype, 1.0 / math.sqrt(float(d_h))
    p_sz, s_len = state.page_size, state.sink_len
    l_floor = 1.0e-300 if dt == torch.float64 else 1.0e-30
    lim_h = -400.0 if dt == torch.float64 else -60.0

    q_sc = q_slice.to(dt) * scale_f
    k_raw, v_raw, row_lens_s = state.k_buf[row_slice], state.v_buf[row_slice], state.row_lens_t[row_slice]
    row_tlen = row_lens_s.reshape(b_sz, 1, 1, 1, 1)
    q_pos_5d = q_pos.reshape(b_sz, 1, q_len, 1, 1)
    q_valid_3d = (q_pos >= 0) & (q_pos < row_lens_s.unsqueeze(1))
    q_valid_5d = q_valid_3d.reshape(b_sz, 1, q_len, 1, 1)

    has_acc = torch.zeros((b_sz, h_q, q_len), device=dev, dtype=torch.bool)
    m_acc = torch.zeros((b_sz, h_q, q_len), device=dev, dtype=dt)
    l_acc = torch.zeros((b_sz, h_q, q_len), device=dev, dtype=dt)
    o_acc = torch.zeros((b_sz, h_q, q_len, d_h), device=dev, dtype=dt)

    def _safe_exp_sub(a: Tensor, b: Tensor, act: Tensor) -> Tensor:
        fin = act & torch.isfinite(a) & torch.isfinite(b)
        af, bf = torch.where(fin, a, 0.0), torch.where(fin, b, 0.0)
        near = fin & (af <= bf) & ((0.5 * af - 0.5 * bf) >= lim_h)
        an, bn = torch.where(near, af, 0.0), torch.where(near, bf, 0.0)
        return torch.where(near, torch.exp((an - bn).clamp_max(0.0)), torch.where(fin & (af > bf), 1.0, 0.0))

    def _merge_convex(
        ha: Tensor, ma: Tensor, la: Tensor, oa: Tensor, hb: Tensor, mb: Tensor, lb: Tensor, ob: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        both, only_b = ha & hb, (~ha) & hb
        nm = torch.where(both, torch.maximum(ma, mb), torch.where(only_b, mb, ma))
        fin_m = both & torch.isfinite(nm)
        sa = torch.where(
            both, torch.where(fin_m, _safe_exp_sub(ma, nm, fin_m), torch.where(ma == nm, 1.0, 0.0)),
            torch.where(ha, 1.0, 0.0),
        )
        sb = torch.where(
            both, torch.where(fin_m, _safe_exp_sub(mb, nm, fin_m), torch.where(mb == nm, 1.0, 0.0)),
            torch.where(only_b, 1.0, 0.0),
        )
        wa_n = sa * torch.where(ha & (sa > 0.0), la, 0.0)
        wb_n = sb * torch.where(hb & (sb > 0.0), lb, 0.0)
        z_new = wa_n + wb_n
        z_den = z_new.clamp_min(l_floor)
        wa = torch.where(z_new > 0.0, wa_n / z_den, 0.0).unsqueeze(-1)
        wb = torch.where(z_new > 0.0, wb_n / z_den, 0.0).unsqueeze(-1)
        oa_s = torch.where(ha.unsqueeze(-1), oa, 0.0)
        ob_s = torch.where(hb.unsqueeze(-1), ob, 0.0)
        return ha | hb, nm, z_new, wa * oa_s + wb * ob_s

    def _merge_exact_t(
        ha: Tensor, ma: Tensor, la: Tensor, oa: Tensor, sc_t: Tensor, v_t: Tensor, mask_t: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        blk_has = mask_t.any(dim=-1).squeeze(-1)
        blk_m = torch.where(blk_has, torch.where(mask_t, sc_t, -float("inf")).amax(dim=-1).squeeze(-1), 0.0)
        bm_5 = blk_m.unsqueeze(-1).unsqueeze(-1)
        p_t = torch.where(mask_t, _safe_exp_sub(sc_t, bm_5, mask_t & torch.isfinite(bm_5)), 0.0)
        zb = p_t.sum(dim=-1).squeeze(-1)
        zb_5 = zb.clamp_min(l_floor).unsqueeze(-1).unsqueeze(-1)
        p_n = torch.where(mask_t & (zb.unsqueeze(-1).unsqueeze(-1) > 0.0), p_t / zb_5, 0.0)
        ob = torch.matmul(p_n, torch.where(mask_t.squeeze(-2).unsqueeze(-1), v_t, 0.0)).squeeze(3)
        return _merge_convex(ha, ma, la, oa, blk_has, blk_m, zb, ob)

    # Phase 1A: Exact sink [0, S)
    if s_len > 0:
        k_pos_s = torch.arange(s_len, device=dev, dtype=torch.int64)
        s_in = k_pos_s.reshape(1, 1, s_len, 1) < row_lens_s.reshape(b_sz, 1, 1, 1)
        ks = torch.where(s_in, k_raw.index_select(2, k_pos_s.clamp_max(max_t - 1)).to(dt), 0.0)
        vs = torch.where(s_in, v_raw.index_select(2, k_pos_s.clamp_max(max_t - 1)).to(dt), 0.0)
        if g_rep > 1:
            ks, vs = ks.repeat_interleave(g_rep, dim=1), vs.repeat_interleave(g_rep, dim=1)
        sc_s = torch.matmul(q_sc.unsqueeze(3), ks.unsqueeze(2).transpose(-1, -2))
        kp_5 = k_pos_s.reshape(1, 1, 1, 1, s_len)
        m_s = (q_valid_5d & (kp_5 < row_tlen) & (kp_5 <= q_pos_5d)).expand(b_sz, h_q, q_len, 1, s_len)
        has_acc, m_acc, l_acc, o_acc = _merge_exact_t(has_acc, m_acc, l_acc, o_acc, sc_s, vs.unsqueeze(2), m_s)

    # Phase 1B: Exact local + boundary window [S + p_hi * P, q_pos]
    loc_span = int(local_window) + p_sz
    win_start = torch.where(p_hi_q > 0, s_len + p_hi_q * p_sz, torch.full_like(q_pos, s_len))
    offs = torch.arange(loc_span, device=dev, dtype=torch.int64)
    for q0 in range(0, q_len, 32):
        q1 = min(q_len, q0 + 32)
        ql = q1 - q0
        k_idx = win_start[:, q0:q1, None] + offs[None, None, :]
        k_ok = (
            q_valid_3d[:, q0:q1, None]
            & (k_idx < row_lens_s.reshape(b_sz, 1, 1))
            & (k_idx <= q_pos[:, q0:q1, None])
        )
        k_sf = k_idx.clamp(0, max_t - 1).reshape(b_sz, 1, ql * loc_span, 1).expand(b_sz, h_kv, -1, d_h)
        k_ok_5 = k_ok.reshape(b_sz, 1, ql, loc_span, 1)
        kl = torch.where(k_ok_5, torch.gather(k_raw, 2, k_sf).to(dt).reshape(b_sz, h_kv, ql, loc_span, d_h), 0.0)
        vl = torch.where(k_ok_5, torch.gather(v_raw, 2, k_sf).to(dt).reshape(b_sz, h_kv, ql, loc_span, d_h), 0.0)
        if g_rep > 1:
            kl, vl = kl.repeat_interleave(g_rep, dim=1), vl.repeat_interleave(g_rep, dim=1)
        sc_r = torch.matmul(q_sc[:, :, q0:q1, :].unsqueeze(3), kl.transpose(-1, -2))
        m_r = k_ok.reshape(b_sz, 1, ql, 1, loc_span).expand(b_sz, h_q, ql, 1, loc_span)
        nh, nm, nl, no = _merge_exact_t(
            has_acc[:, :, q0:q1], m_acc[:, :, q0:q1], l_acc[:, :, q0:q1], o_acc[:, :, q0:q1, :], sc_r, vl, m_r
        )
        has_acc[:, :, q0:q1], m_acc[:, :, q0:q1], l_acc[:, :, q0:q1], o_acc[:, :, q0:q1, :] = nh, nm, nl, no

    # Phase 2: Exact opened remote pages O_t
    b_op, max_pages = int(fr.open_pages.size(-1)), max(0, max_t - s_len) // p_sz
    p_offs = torch.arange(p_sz, device=dev, dtype=torch.int64)
    for oi in range(b_op):
        pg = fr.open_pages[:, :, :, oi]
        ov = fr.open_valid[:, :, :, oi] & (pg >= 0) & (pg < max_pages)
        pg_c = pg.clamp(0, max(0, max_pages - 1)).unsqueeze(-1).unsqueeze(-1)
        tok_i = s_len + pg_c * p_sz + p_offs.reshape(1, 1, 1, 1, p_sz)
        tok_ok = q_valid_5d & ov.unsqueeze(-1).unsqueeze(-1) & (tok_i < row_tlen) & (tok_i <= q_pos_5d)
        idx_t = tok_i.clamp(0, max_t - 1).reshape(b_sz, h_kv, g_rep * q_len * p_sz, 1).expand(-1, -1, -1, d_h)
        ok_d = tok_ok.squeeze(3).unsqueeze(-1)
        kp = torch.where(ok_d, torch.gather(k_raw, 2, idx_t).to(dt).reshape(b_sz, h_q, q_len, p_sz, d_h), 0.0)
        vp = torch.where(ok_d, torch.gather(v_raw, 2, idx_t).to(dt).reshape(b_sz, h_q, q_len, p_sz, d_h), 0.0)
        has_acc, m_acc, l_acc, o_acc = _merge_exact_t(
            has_acc, m_acc, l_acc, o_acc, torch.matmul(q_sc.unsqueeze(3), kp.transpose(-1, -2)), vp, tok_ok
        )

    # Phase 3: Closed cells C_t with Lean #68 exact var68 + clipped Bennett 2nd-order log-mass & #66 secant tilt
    f_cnt = int(fr.closed_nodes.size(-1))
    cal_all = (
        torch.zeros_like(fr.closed_lo, dtype=torch.float64)
        if calib_log_bias is None
        else calib_log_bias.to(device=dev, dtype=torch.float64)
    )
    low_lvls = [lv for lv in range(min(state.min_cross_level, state.num_levels))]
    q_s_f = torch.where(torch.isfinite(q_sc), q_sc, 0.0)
    q_64 = q_s_f.to(torch.float64)
    counts_s, v_sum_s, k_mean_s = state.counts[row_slice], state.v_sum[row_slice], state.k_mean[row_slice]
    is_const_s = state.is_exact_const[row_slice]
    c_hi_s, k_cov_s = state.c_cent_hi[row_slice], sidecar.k_cov_hi[row_slice]
    q_cstep = max(1, min(16, q_len))

    for fi in range(f_cnt):
        nid = fr.closed_nodes[:, :, :, fi]
        nid_sf = nid.clamp(0, state.n_nodes - 1)
        idx_kv = nid_sf.reshape(b_sz, h_kv, g_rep * q_len)
        n_g = torch.gather(counts_s, 2, idx_kv).reshape(b_sz, h_q, q_len)
        st_g, lvl_g = state.node_start[nid_sf], state.node_level[nid_sf]
        span_n = torch.full_like(lvl_g, p_sz) << lvl_g
        node_end = s_len + st_g * p_sz + span_n
        p_hi_3 = p_hi_q.unsqueeze(1)
        cv = (
            fr.closed_valid[:, :, :, fi] & q_valid_3d.unsqueeze(1) & (nid >= 0) & (nid < state.n_nodes)
            & (st_g >= 0) & (st_g < p_hi_3) & (n_g > 0.0)
            & (node_end <= s_len + p_hi_3 * p_sz) & (node_end <= q_pos.unsqueeze(1) + 1)
            & (node_end <= row_lens_s.reshape(b_sz, 1, 1))
        )
        lo_g, w_raw = fr.closed_lo[:, :, :, fi].to(torch.float64), fr.closed_width[:, :, :, fi].to(torch.float64)
        bx_g, cal_g = fr.closed_bar_x[:, :, :, fi].to(torch.float64), cal_all[:, :, :, fi]
        in_fin = torch.isfinite(lo_g) & torch.isfinite(w_raw) & torch.isfinite(bx_g) & torch.isfinite(cal_g)
        lo_s, d_s = torch.where(in_fin, lo_g, 0.0), torch.where(in_fin, w_raw.clamp_min(0.0), 0.0)
        bx_s, cal_s = torch.where(in_fin, bx_g, 0.0), torch.where(in_fin, cal_g, 0.0)
        v_g = torch.gather(v_sum_s, 2, idx_kv.unsqueeze(-1).expand(-1, -1, -1, d_h)).reshape(b_sz, h_q, q_len, d_h)
        v_bad = ~torch.isfinite(v_g).all(dim=-1)
        o_cell = torch.where(v_bad.unsqueeze(-1), 0.0, v_g / n_g.clamp_min(1.0).unsqueeze(-1))

        a_raw64 = (bx_s - lo_s).clamp_min(0.0)
        h_raw64 = (d_s - a_raw64).clamp_min(0.0)
        a_eff64 = torch.minimum(a_raw64, (n_g.to(torch.float64) - 1.0).clamp_min(0.0) * h_raw64)
        b64_64, sum_ah64 = 1.0 / ((64.0 / 63.0) * a_eff64).clamp_min(1.0), a_eff64 + h_raw64
        sec64 = torch.where(
            (a_eff64 > 1.0e-12) & (h_raw64 > 1.0e-12),
            (-torch.expm1(-sum_ah64)) / (h_raw64 * torch.exp(-sum_ah64) + a_eff64).clamp_min(1.0e-30),
            b64_64,
        )
        s_tot64 = torch.minimum(b64_64, sec64) / n_g.to(torch.float64).clamp_min(1.0)
        is_cst = torch.gather(is_const_s, 2, idx_kv).reshape(b_sz, h_q, q_len)
        need_m = cv & in_fin & (~v_bad) & (~is_cst)

        var68 = torch.zeros((b_sz, h_q, q_len), device=dev, dtype=torch.float64)
        qc_out = torch.zeros((b_sz, h_q, q_len, d_h), device=dev, dtype=dt)
        if m68_bennett_closed or use_cross_moment:
            if state.n_cross_nodes > 0:
                c_slot_raw = nid_sf - state.cross_start_offset
                hi_m = (
                    need_m & (lvl_g >= state.min_cross_level)
                    & (c_slot_raw >= 0) & (c_slot_raw < state.n_cross_nodes)
                )
                c_slot = c_slot_raw.clamp(0, state.n_cross_nodes - 1)
                for q0 in range(0, q_len, q_cstep):
                    q1 = min(q_len, q0 + q_cstep)
                    ql = q1 - q0
                    idx_c = c_slot[:, :, q0:q1].reshape(b_sz, h_kv, g_rep * ql, 1, 1).expand(-1, -1, -1, d_h, d_h)
                    if m68_bennett_closed:
                        cov_g = torch.gather(k_cov_s, 2, idx_c).reshape(b_sz, h_q, ql, d_h, d_h).to(torch.float64)
                        cov_s = torch.where(torch.isfinite(cov_g), cov_g, 0.0)
                        q_sl64 = q_64[:, :, q0:q1, :].unsqueeze(3)
                        v_hi = torch.matmul(torch.matmul(q_sl64, cov_s), q_sl64.transpose(-1, -2)).squeeze(-1)
                        v_hi = v_hi.squeeze(-1)
                        v_ok = hi_m[:, :, q0:q1] & torch.isfinite(v_hi)
                        var68[:, :, q0:q1] = torch.where(v_ok, v_hi.clamp_min(0.0), var68[:, :, q0:q1])
                    if use_cross_moment:
                        c_g = torch.gather(c_hi_s, 2, idx_c).reshape(b_sz, h_q, ql, d_h, d_h).to(dt)
                        c_ok = hi_m[:, :, q0:q1] & torch.isfinite(c_g).all(dim=(-2, -1))
                        c_sf = torch.where(c_ok.unsqueeze(-1).unsqueeze(-1), c_g, 0.0)
                        qc_hi = torch.matmul(q_s_f[:, :, q0:q1, :].unsqueeze(3), c_sf).squeeze(3)
                        qc_out[:, :, q0:q1, :] = torch.where(c_ok.unsqueeze(-1), qc_hi, qc_out[:, :, q0:q1, :])
            if low_lvls:
                km_g = torch.gather(k_mean_s, 2, idx_kv.unsqueeze(-1).expand(-1, -1, -1, d_h)).reshape(
                    b_sz, h_q, q_len, d_h
                )
                for lv in low_lvls:
                    lv_m = need_m & (lvl_g == lv)
                    span_tok = p_sz << lv
                    t_offs = torch.arange(span_tok, device=dev, dtype=torch.int64)
                    for q0 in range(0, q_len, q_cstep):
                        q1 = min(q_len, q0 + q_cstep)
                        ql = q1 - q0
                        tok_i = s_len + st_g[:, :, q0:q1, None] * p_sz + t_offs.reshape(1, 1, 1, span_tok)
                        in_r = (
                            lv_m[:, :, q0:q1, None]
                            & (tok_i < row_lens_s.reshape(b_sz, 1, 1, 1))
                            & (tok_i <= q_pos[:, q0:q1].reshape(b_sz, 1, ql, 1))
                        )
                        idx_t = tok_i.clamp(0, max_t - 1).reshape(b_sz, h_kv, g_rep * ql * span_tok, 1)
                        idx_t = idx_t.expand(-1, -1, -1, d_h)
                        in_d = in_r.unsqueeze(-1)
                        k_lv = torch.where(
                            in_d, torch.gather(k_raw, 2, idx_t).to(dt).reshape(b_sz, h_q, ql, span_tok, d_h), 0.0
                        )
                        kd = torch.where(in_d, k_lv - km_g[:, :, q0:q1, None, :], 0.0)
                        qk_d = torch.where(
                            in_r,
                            torch.matmul(q_s_f[:, :, q0:q1, :].unsqueeze(3), kd.transpose(-1, -2)).squeeze(3),
                            0.0,
                        )
                        if m68_bennett_closed:
                            n_sl = n_g[:, :, q0:q1].to(torch.float64).clamp_min(1.0)
                            v_lv64 = qk_d.to(torch.float64).square().sum(dim=-1) / n_sl
                            var68[:, :, q0:q1] = torch.where(lv_m[:, :, q0:q1], v_lv64, var68[:, :, q0:q1])
                        if use_cross_moment:
                            v_lv = torch.where(
                                in_d, torch.gather(v_raw, 2, idx_t).to(dt).reshape(b_sz, h_q, ql, span_tok, d_h), 0.0
                            )
                            qc_lv = torch.matmul(qk_d.unsqueeze(3), v_lv).squeeze(3)
                            qc_out[:, :, q0:q1, :] = torch.where(
                                lv_m[:, :, q0:q1].unsqueeze(-1), qc_lv, qc_out[:, :, q0:q1, :]
                            )

        if m68_bennett_closed:
            _, _, m_ben = eval_m68_bennett_closed_moments_v80(bx_s, a_raw64, h_raw64, var68)
            m_eff64 = m_ben + cal_s
        else:
            m_eff64 = bx_s + torch.where(d_s <= 1.0, (d_s * d_s) * 0.0625, 0.0) + cal_s

        if use_cross_moment:
            cur64 = torch.where(torch.isfinite(qc_out), qc_out, 0.0).to(torch.float64) * s_tot64.unsqueeze(-1)
            ok_c = need_m & torch.isfinite(cur64).all(dim=-1)
            o_cell = o_cell + torch.where(ok_c.unsqueeze(-1), cur64.to(dt), 0.0)

        use_aff = cv & in_fin & torch.isfinite(m_eff64) & (~v_bad)
        has_acc, m_acc, l_acc, o_acc = _merge_convex(has_acc, m_acc, l_acc, o_acc, use_aff, m_eff64.to(dt), n_g, o_cell)

    l_safe = l_acc.clamp_min(l_floor)
    valid_out = has_acc & q_valid_3d.unsqueeze(1) & (l_acc > 0.0) & torch.isfinite(l_acc) & (~torch.isnan(m_acc))
    o_final = torch.where(valid_out.unsqueeze(-1), o_acc, 0.0)
    m_fin = valid_out & torch.isfinite(m_acc)
    lse_fin = torch.where(m_fin, m_acc.to(torch.float64), 0.0) + torch.log(
        torch.where(m_fin, l_safe.to(torch.float64), 1.0)
    )
    ninf64 = torch.full((b_sz, h_q, q_len), -float("inf"), device=dev, dtype=torch.float64)
    lse_out = torch.where(m_fin, lse_fin, ninf64)
    return {"o_out": o_final, "lse_out": lse_out, "m_out": m_acc, "l_out": l_safe}


def _run_prefill_chunk_m67_m68_v80(
    q_chunk: Tensor,
    state: IncrementalLayerTreeStateV80,
    sidecar: M67M68TreeSidecarV80,
    *,
    q_start: int,
    q_end: int,
    cur_tlen: int,
    n_leaves_valid: int,
    layer_idx: int,
    n_layers: int,
    config: BridgeDecodeConfigV80,
    row_slice: slice = slice(None),
    telemetry: Any = None,
) -> Tensor:
    b_sz, h_q, q_len, d_h = (int(q_chunk.size(s)) for s in range(4))
    dev = q_chunk.device
    cover: PerQueryCoverV80 = _build_cover_for_state_v80(
        state, q_start=q_start, q_end=q_end, local_window=config.local_window,
        n_leaves_valid=n_leaves_valid, device=dev,
    )
    q_sc = q_chunk.to(state.acc_dtype) * (1.0 / math.sqrt(float(d_h)))
    lvl_top = min(state.num_levels, max(1, int(n_leaves_valid).bit_length()) if n_leaves_valid > 0 else 1)
    _, lse_ex_low, rem_ex_max_hi = compute_exact_prefix_bounds_local_v80(q_sc, state.k_buf[row_slice], cover, cur_tlen)
    cur_nodes = cover.init_nodes[None, None, :, :lvl_top].expand(b_sz, h_q, q_len, lvl_top).clone()
    cur_valid = cover.init_valid[None, None, :, :lvl_top].expand(b_sz, h_q, q_len, lvl_top).clone()

    b_op, hb_op = config.layer_head_b_open(layer_idx, n_layers, h_q, device=dev)
    g_al, w_th = config.effective_arm_flags(layer_idx, n_layers)
    fr, cert = select_frontier_m67_m68_v80(
        q_sc, state, sidecar, cur_nodes, cur_valid, lse_ex_low, rem_ex_max_hi,
        q_start=q_start, q_end=q_end, lvl_top=lvl_top, b_open=b_op, beam_width=config.beam_width,
        tau_wake=config.tau_wake, gate_by_alarm=g_al, width_escalate_thresh=w_th,
        tail_eps=config.m68_tail_eps, head_b_open=hb_op if config.head_budgets is not None else None,
        row_slice=row_slice,
    )
    sidecar.last_tail_cert = cert
    if telemetry is not None:
        telemetry.record_frontier(layer_idx, fr)

    c_layer, edges = _layer_calib_for_config_v80(config, layer_idx)
    cal_b = _lookup_calib_bias_v80(fr.closed_width, c_layer, edges)
    q_pos = torch.arange(q_start, q_end, device=dev, dtype=torch.int64).unsqueeze(0).expand(b_sz, q_len)
    p_hi_b = cover.p_hi_q.unsqueeze(0).expand(b_sz, q_len)
    res = eval_bridge_attn_m67_m68_core_v80(
        q_chunk, state, sidecar, q_pos, p_hi_b, fr, local_window=config.local_window,
        use_cross_moment=config.use_cross_moment, m68_bennett_closed=config.m68_bennett_closed,
        calib_log_bias=cal_b, row_slice=row_slice,
    )
    return res["o_out"].to(q_chunk.dtype)


@torch.no_grad()
def run_bridge_attn_m67_m68_v80(
    q_new: Tensor,
    state: IncrementalLayerTreeStateV80,
    old_lens: list[int],
    new_lens: list[int],
    *,
    layer_idx: int,
    n_layers: int,
    config: BridgeDecodeConfigV80,
    valid_mask: Tensor | None = None,
    telemetry: Any = None,
) -> Tensor:
    """Opt-in Lean #67/#68 prefill & single-step decode orchestration (default ``m66`` remains 100% untouched)."""
    b_sz, h_q, t_new, d_h = (int(q_new.size(s)) for s in range(4))
    dev = q_new.device
    sidecar = get_or_create_m67_m68_sidecar_v80(state, config)

    # 1. Single-step decode (uniform or heterogeneous B >= 1)
    if t_new == 1:
        max_n = max(new_lens) if new_lens else 0
        max_lv = max(state.host_row_leaves) if state.host_row_leaves else 0
        if _max_p_hi_for_range_v80(
            max_n - 1, max_lv, sink_len=state.sink_len, local_window=config.local_window, page_size=state.page_size
        ) == 0:
            if max_n == 0:
                return torch.zeros_like(q_new)
            if len(set(old_lens)) == 1 and len(set(new_lens)) == 1 and (new_lens[0] == old_lens[0] + 1):
                return _exact_local_causal_attn_v80(
                    q_new, state.k_buf[:, :, :max_n, :], state.v_buf[:, :, :max_n, :],
                    q_start=old_lens[0], acc_dtype=state.acc_dtype,
                )
            qp0 = _resolve_step1_q_pos_v80(state, old_lens, new_lens, valid_mask)
            return _exact_local_causal_attn_v80(
                q_new, state.k_buf[:, :, :max_n, :], state.v_buf[:, :, :max_n, :],
                q_start=0, acc_dtype=state.acc_dtype, row_lens_t=state.row_lens_t, q_pos=qp0,
            )

        q_pos = _resolve_step1_q_pos_v80(state, old_lens, new_lens, valid_mask)
        q_pos_sf = q_pos.clamp_min(0)
        p_sz, s_len = state.page_size, state.sink_len
        p_hi_q = torch.minimum(
            (q_pos_sf - int(config.local_window) + 1 - s_len).clamp_min(0) // p_sz,
            state.row_leaves_t.unsqueeze(1),
        )
        r_cur = p_hi_q.clone()
        n_cols, v_cols = [], []
        for lvl in range(state.num_levels):
            emit_r = (r_cur > 0) & ((r_cur & 1) == 1)
            r_dec = r_cur - 1
            n_cols.append(torch.where(emit_r, state.level_offsets[lvl] + r_dec, torch.zeros_like(r_cur)))
            v_cols.append(emit_r)
            r_cur = torch.where(emit_r, r_dec, r_cur) >> 1
        cur_nodes = torch.stack(n_cols, dim=-1).unsqueeze(1).expand(b_sz, h_q, 1, state.num_levels).clone()
        cur_valid = torch.stack(v_cols, dim=-1).unsqueeze(1).expand(b_sz, h_q, 1, state.num_levels).clone()
        q_sc = q_new.to(state.acc_dtype) * (1.0 / math.sqrt(float(d_h)))
        _, lse_ex_low, rem_ex_max_hi = compute_exact_prefix_bounds_batched_step1_v80(
            q_sc, state.k_buf, q_pos_sf, p_hi_q, state.row_lens_t,
            sink_len=s_len, local_window=config.local_window, page_size=p_sz,
        )
        b_op, hb_op = config.layer_head_b_open(layer_idx, n_layers, h_q, device=dev)
        g_al, w_th = config.effective_arm_flags(layer_idx, n_layers)
        fr, cert = select_frontier_m67_m68_v80(
            q_sc, state, sidecar, cur_nodes, cur_valid, lse_ex_low, rem_ex_max_hi,
            q_start=0, q_end=1, lvl_top=state.num_levels, b_open=b_op, beam_width=config.beam_width,
            tau_wake=config.tau_wake, gate_by_alarm=g_al, width_escalate_thresh=w_th,
            tail_eps=config.m68_tail_eps, head_b_open=hb_op if config.head_budgets is not None else None,
        )
        sidecar.last_tail_cert = cert
        if telemetry is not None:
            telemetry.record_frontier(layer_idx, fr)
        c_layer, edges = _layer_calib_for_config_v80(config, layer_idx)
        cal_b = _lookup_calib_bias_v80(fr.closed_width, c_layer, edges)
        res = eval_bridge_attn_m67_m68_core_v80(
            q_new, state, sidecar, q_pos, p_hi_q, fr, local_window=config.local_window,
            use_cross_moment=config.use_cross_moment, m68_bennett_closed=config.m68_bennett_closed,
            calib_log_bias=cal_b,
        )
        return res["o_out"].to(q_new.dtype)

    # 2. Uniform prefill
    uniform = len(set(old_lens)) == 1 and len(set(new_lens)) == 1 and (new_lens[0] - old_lens[0] == t_new)
    if uniform:
        o0, n0 = old_lens[0], new_lens[0]
        n_lv = max(state.host_row_leaves) if state.host_row_leaves else 0
        if _max_p_hi_for_range_v80(
            n0 - 1, n_lv, sink_len=state.sink_len, local_window=config.local_window, page_size=state.page_size
        ) == 0:
            return _exact_local_causal_attn_v80(
                q_new, state.k_buf[:, :, :n0, :], state.v_buf[:, :, :n0, :],
                q_start=o0, acc_dtype=state.acc_dtype,
            )
        q_chunk = max(1, min(int(config.prefill_q_chunk), max(16, 128 // max(1, b_sz))))
        out = torch.empty_like(q_new)
        for q0 in range(0, t_new, q_chunk):
            q1 = min(t_new, q0 + q_chunk)
            out[:, :, q0:q1, :] = _run_prefill_chunk_m67_m68_v80(
                q_new[:, :, q0:q1, :], state, sidecar, q_start=o0 + q0, q_end=o0 + q1, cur_tlen=n0,
                n_leaves_valid=n_lv, layer_idx=layer_idx, n_layers=n_layers, config=config, telemetry=telemetry,
            )
        return out

    # 3. Heterogeneous / left-padded prefill
    out = torch.zeros_like(q_new)
    vm_bool = (
        valid_mask.to(device=dev, dtype=torch.bool)
        if valid_mask is not None
        else torch.ones((b_sz, t_new), device=dev, dtype=torch.bool)
    )
    q_chunk = max(1, int(config.prefill_q_chunk))
    for b in range(b_sz):
        o_len, n_len = old_lens[b], new_lens[b]
        n_val = n_len - o_len
        if n_val <= 0:
            continue
        vm_b = vm_bool[b]
        rel_pos = vm_b.to(torch.int64).cumsum(dim=0) - 1
        pos_safe = torch.where(vm_b, rel_pos, torch.full_like(rel_pos, n_val))
        idx_4d = pos_safe.view(1, 1, t_new, 1).expand(1, h_q, t_new, d_h)
        q_ext = torch.zeros((1, h_q, n_val + 1, d_h), device=dev, dtype=q_new.dtype)
        q_ext.scatter_(2, idx_4d, q_new[b : b + 1])
        q_compact = q_ext[:, :, :n_val, :]

        sl = slice(b, b + 1)
        n_lv_b = state.host_row_leaves[b]
        if _max_p_hi_for_range_v80(
            n_len - 1, n_lv_b, sink_len=state.sink_len, local_window=config.local_window, page_size=state.page_size
        ) == 0:
            o_compact = _exact_local_causal_attn_v80(
                q_compact, state.k_buf[sl, :, :n_len, :], state.v_buf[sl, :, :n_len, :],
                q_start=o_len, acc_dtype=state.acc_dtype,
            )
        else:
            o_compact = torch.empty((1, h_q, n_val, d_h), device=dev, dtype=q_new.dtype)
            for q0 in range(0, n_val, q_chunk):
                q1 = min(n_val, q0 + q_chunk)
                o_compact[:, :, q0:q1, :] = _run_prefill_chunk_m67_m68_v80(
                    q_compact[:, :, q0:q1, :], state, sidecar, q_start=o_len + q0, q_end=o_len + q1, cur_tlen=n_len,
                    n_leaves_valid=n_lv_b, layer_idx=layer_idx, n_layers=n_layers, config=config,
                    row_slice=sl, telemetry=telemetry,
                )
        g_idx = rel_pos.clamp(0, n_val - 1).view(1, 1, t_new, 1).expand(1, h_q, t_new, d_h)
        o_scat = torch.gather(o_compact, 2, g_idx)
        out[b : b + 1] = torch.where(vm_b.view(1, 1, t_new, 1), o_scat, torch.zeros_like(o_scat))
    return out
