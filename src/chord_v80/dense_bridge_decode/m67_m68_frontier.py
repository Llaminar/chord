# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lean #67 & #68 Phase 2A Anchor-Frame Sidecar & U67 + Certified Tail-Guard Frontier Selection."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from chord_v80.dense_bridge.adaptive_frontier import AdaptiveFrontierV80
from chord_v80.dense_bridge.minimax_math import (
    _safe_l2_norm_v80,
    higham_gamma_v80,
    logaddexp_safe_v80,
    minimax_alpha_and_gap_v80,
)
from chord_v80.dense_bridge_decode.cache import IncrementalLayerTreeStateV80
from chord_v80.dense_bridge_decode.config import BridgeDecodeConfigV80
from chord_v80.dense_bridge_decode.decode_frontier_fast import (
    _canonicalize_sparse_frontier_v80,
    _compute_cell_enclosures_with_const_v80,
)
from chord_v80.dense_bridge_decode.m67_m68_math import (
    M68TailCertV80,
    RoPEPlaneSpecV80,
    _safe_pair_norm_v80,
    build_m67_level_bands_v80,
    build_rope_plane_spec_v80,
    compute_m68_tail_cert_v80,
    eval_m67_u67_enclosures_v80,
    eval_m68_bennett_closed_moments_v80,
    extract_plane_pairs_v80,
    rotate_plane_pairs_v80,
)
from chord_v80.dense_bridge_decode.phase2a_telemetry_v80 import dual_priority_select_per_head_v80
from chord_v80.dense_bridge_decode.triton_frontier_src import tau_wake_to_thresh_lo_f32_v80

__all__ = [
    "M67M68TreeSidecarV80",
    "get_or_create_m67_m68_sidecar_v80",
    "select_frontier_m67_m68_v80",
]


def _masked_lse64_v80(vals: Tensor, mask: Tensor) -> Tensor:
    """FP64 masked log-sum-exp along last dim returning ``-inf`` on empty masks (0 NaN, FakeCUDA-pure)."""
    ninf = -float("inf")
    has = mask.any(dim=-1)
    v_m = torch.where(mask, vals, torch.full_like(vals, ninf))
    mx = torch.where(has, v_m.amax(dim=-1), torch.zeros_like(vals[..., 0]))
    sm = torch.where(mask, torch.exp((v_m - mx.unsqueeze(-1)).clamp_max(0.0)), 0.0).sum(dim=-1)
    return torch.where(has, mx + torch.log(sm.clamp_min(1.0e-300)), torch.full_like(mx, ninf))


@torch.no_grad()
def _exact_opened_pages_lse_low_v80(
    q_sc: Tensor,
    state: IncrementalLayerTreeStateV80,
    op_pages: Tensor,
    op_valid: Tensor,
    row_slice: slice,
) -> Tensor:
    """Higham-sound exact ``lse(s_i - err_i)`` over opened leaf pages (``O(B_open * P * D)``, FakeCUDA-pure)."""
    b_sz, h_q, q_len, d_h = (int(q_sc.size(s)) for s in range(4))
    h_kv, g_rep, p_sz, s_len = state.num_kv_heads, h_q // state.num_kv_heads, state.page_size, state.sink_len
    dev, dt, k_open, max_t = q_sc.device, state.acc_dtype, int(op_pages.size(-1)), state.max_seq_len
    gamma_d = higham_gamma_v80(d_h, dt)
    lse_out = torch.full((b_sz, h_q, q_len), -float("inf"), device=dev, dtype=torch.float64)
    k_raw, q_w = state.k_buf[row_slice], q_sc.to(dt)
    q_a = q_w.abs()
    p_offs = torch.arange(p_sz, device=dev, dtype=torch.int64).reshape(1, 1, 1, p_sz)
    max_pg = max(1, max(0, max_t - s_len) // p_sz)
    for oi in range(k_open):
        pg = op_pages[:, :, :, oi]
        ov = op_valid[:, :, :, oi] & (pg >= 0) & (pg < max_pg)
        tok_i = (s_len + pg.clamp(0, max_pg - 1).unsqueeze(-1) * p_sz + p_offs).clamp(0, max(0, max_t - 1))
        idx_t = tok_i.reshape(b_sz, h_kv, g_rep * q_len * p_sz, 1).expand(-1, -1, -1, d_h)
        k_pg = torch.gather(k_raw, 2, idx_t).to(dt).reshape(b_sz, h_q, q_len, p_sz, d_h)
        sc = (q_w.unsqueeze(3) * k_pg).to(torch.float64).sum(dim=-1)
        err = gamma_d * (q_a.unsqueeze(3) * k_pg.abs()).to(torch.float64).sum(dim=-1)
        lse_p = _masked_lse64_v80(sc - err, ov.unsqueeze(-1).expand(-1, -1, -1, p_sz))
        lse_out = logaddexp_safe_v80(lse_out, lse_p)
    return lse_out


class M67M68TreeSidecarV80:
    """Lazy anchor-frame #67 & Chan-covariance #68 sidecar synced incrementally to a layer tree state."""

    def __init__(
        self,
        state: IncrementalLayerTreeStateV80,
        *,
        slow_cut_rad: float = 0.5 * math.pi,
        fast_cut_rad: float = math.pi,
    ) -> None:
        rope_inv_freq, prf, interleaved = state._rope_spec
        dev = state.device
        self.slow_cut_rad, self.fast_cut_rad = float(slow_cut_rad), float(fast_cut_rad)
        self.spec: RoPEPlaneSpecV80 = build_rope_plane_spec_v80(
            state.head_dim,
            device=dev,
            rope_theta=state.rope_theta,
            rope_inv_freq=rope_inv_freq,
            partial_rotary_factor=prf,
            rope_interleaved=interleaved,
        )
        self.slow_mask, self.mid_mask, self.fast_mask, self.chord_phi = build_m67_level_bands_v80(
            self.spec,
            state.page_size,
            state.num_levels,
            slow_cut_rad=self.slow_cut_rad,
            fast_cut_rad=self.fast_cut_rad,
        )
        p_sz, n_lv, n_pl = state.page_size, state.num_levels, self.spec.n_planes
        u_off = 0.5 * float(p_sz - 1) - torch.arange(p_sz, device=dev, dtype=torch.float64)
        leaf_ang = u_off.unsqueeze(1) * self.spec.omega.unsqueeze(0)
        self.leaf_cos = torch.cos(leaf_ang).contiguous()
        self.leaf_sin = torch.sin(leaf_ang).contiguous()

        lv_ar = torch.arange(n_lv, device=dev, dtype=torch.float64)
        half_child_span = 0.5 * float(p_sz) * torch.exp2((lv_ar - 1.0).clamp_min(0.0))
        merge_ang = torch.where(lv_ar >= 1.0, half_child_span, 0.0).unsqueeze(1) * self.spec.omega.unsqueeze(0)
        self.merge_cos = torch.cos(merge_ang).contiguous()
        self.merge_sin = torch.sin(merge_ang).contiguous()

        b, hkv, nn, d = state.batch_size, state.num_kv_heads, state.n_nodes, state.head_dim
        self.k_anc_re = torch.zeros((b, hkv, nn, n_pl), device=dev, dtype=state.acc_dtype)
        self.k_anc_im = torch.zeros((b, hkv, nn, n_pl), device=dev, dtype=state.acc_dtype)
        self.pair_r = torch.zeros((b, hkv, nn, n_pl), device=dev, dtype=state.acc_dtype)
        self.pair_rho = torch.zeros((b, hkv, nn, n_pl), device=dev, dtype=state.acc_dtype)
        self.k_m2_norm = torch.zeros((b, hkv, nn), device=dev, dtype=state.acc_dtype)
        self.k_cov_hi = torch.zeros((b, hkv, state.n_cross_nodes, d, d), device=dev, dtype=state.cross_dtype)
        self.synced_leaves: list[int] = [0] * b
        self.epoch: int = -1
        self.last_tail_cert: M68TailCertV80 | None = None

    def nbytes(self) -> int:
        """Exact byte footprint of all #67/#68 sidecar buffers."""
        bufs = (
            self.spec.omega, self.spec.idx_re, self.spec.idx_im, self.slow_mask, self.mid_mask, self.fast_mask,
            self.chord_phi, self.leaf_cos, self.leaf_sin, self.merge_cos, self.merge_sin,
            self.k_anc_re, self.k_anc_im, self.pair_r, self.pair_rho, self.k_m2_norm, self.k_cov_hi,
        )
        return sum(int(t.numel()) * int(t.element_size()) for t in bufs)

    def _reset_buffers(self, state: IncrementalLayerTreeStateV80) -> None:
        for buf in (self.k_anc_re, self.k_anc_im, self.pair_r, self.pair_rho, self.k_m2_norm):
            buf.zero_()
        if state.n_cross_nodes > 0:
            self.k_cov_hi.zero_()
        self.synced_leaves = [0] * state.batch_size
        self.epoch = state._m67_epoch
        self.last_tail_cert = None

    def _compute_leaf_range(self, state: IncrementalLayerTreeStateV80, sl: slice, p0: int, p1: int) -> None:
        n_p, p_sz, d = p1 - p0, state.page_size, state.head_dim
        t0, t1 = state.sink_len + p0 * p_sz, state.sink_len + p1 * p_sz
        k_sub = state.k_buf[sl, :, t0:t1, :]
        b_s, hkv = int(k_sub.size(0)), state.num_kv_heads
        k_l64 = k_sub.to(torch.float64).reshape(b_s, hkv, n_p, p_sz, d)
        k_re, k_im = extract_plane_pairs_v80(k_l64, self.spec)
        a_re, a_im = rotate_plane_pairs_v80(
            k_re, k_im, self.leaf_cos.reshape(1, 1, 1, p_sz, -1), self.leaf_sin.reshape(1, 1, 1, p_sz, -1)
        )
        c_re, c_im = a_re.mean(dim=3), a_im.mean(dim=3)
        pad = 1.0 + 4.0 * float(torch.finfo(state.acc_dtype).eps)
        r_max = _safe_pair_norm_v80(a_re, a_im).amax(dim=3) * pad
        rho_max = _safe_pair_norm_v80(a_re - c_re.unsqueeze(3), a_im - c_im.unsqueeze(3)).amax(dim=3) * pad
        self.k_anc_re[sl, :, p0:p1, :] = c_re.to(state.acc_dtype)
        self.k_anc_im[sl, :, p0:p1, :] = c_im.to(state.acc_dtype)
        self.pair_r[sl, :, p0:p1, :] = r_max.to(state.acc_dtype)
        self.pair_rho[sl, :, p0:p1, :] = rho_max.to(state.acc_dtype)

        km = state.k_mean[sl, :, p0:p1, :].to(torch.float64)
        kd = k_l64 - km.unsqueeze(3)
        self.k_m2_norm[sl, :, p0:p1] = (kd * kd).sum(dim=-1).mean(dim=3).to(state.acc_dtype)
        if state.min_cross_level == 0 and state.n_cross_nodes > 0:
            cov0 = torch.matmul(kd.transpose(-1, -2), kd) / float(p_sz)
            self.k_cov_hi[sl, :, p0:p1, :, :] = cov0.to(state.cross_dtype)

    def _merge_parent_range(self, state: IncrementalLayerTreeStateV80, sl: slice, lvl: int, c0: int, c1: int) -> None:
        n_c, p_sz, d = c1 - c0, state.page_size, state.head_dim
        off_p, off_c = state.level_offsets[lvl], state.level_offsets[lvl - 1]
        ch0, ch1 = off_c + 2 * c0, off_c + 2 * c1
        cr_ch = self.k_anc_re[sl, :, ch0:ch1, :].to(torch.float64)
        ci_ch = self.k_anc_im[sl, :, ch0:ch1, :].to(torch.float64)
        r_ch = self.pair_r[sl, :, ch0:ch1, :].to(torch.float64)
        rho_ch = self.pair_rho[sl, :, ch0:ch1, :].to(torch.float64)
        cos_l = self.merge_cos[lvl].reshape(1, 1, 1, -1)
        sin_l = self.merge_sin[lvl].reshape(1, 1, 1, -1)
        cl_re, cl_im = rotate_plane_pairs_v80(cr_ch[:, :, 0::2, :], ci_ch[:, :, 0::2, :], cos_l, sin_l)
        cr_re, cr_im = rotate_plane_pairs_v80(cr_ch[:, :, 1::2, :], ci_ch[:, :, 1::2, :], cos_l, -sin_l)
        cp_re, cp_im = 0.5 * (cl_re + cr_re), 0.5 * (cl_im + cr_im)
        pad = 1.0 + 4.0 * float(torch.finfo(state.acc_dtype).eps)
        r_p = torch.maximum(r_ch[:, :, 0::2, :], r_ch[:, :, 1::2, :])
        dl = _safe_pair_norm_v80(cl_re - cp_re, cl_im - cp_im)
        dr = _safe_pair_norm_v80(cr_re - cp_re, cr_im - cp_im)
        rho_p = torch.maximum(rho_ch[:, :, 0::2, :] + dl, rho_ch[:, :, 1::2, :] + dr) * pad
        p0, p1 = off_p + c0, off_p + c1
        self.k_anc_re[sl, :, p0:p1, :] = cp_re.to(state.acc_dtype)
        self.k_anc_im[sl, :, p0:p1, :] = cp_im.to(state.acc_dtype)
        self.pair_r[sl, :, p0:p1, :] = r_p.to(state.acc_dtype)
        self.pair_rho[sl, :, p0:p1, :] = rho_p.to(state.acc_dtype)

        m2_ch = self.k_m2_norm[sl, :, ch0:ch1].to(torch.float64)
        km_ch = state.k_mean[sl, :, ch0:ch1, :].to(torch.float64)
        dk = km_ch[:, :, 0::2, :] - km_ch[:, :, 1::2, :]
        m2_p = 0.5 * (m2_ch[:, :, 0::2] + m2_ch[:, :, 1::2]) + 0.25 * (dk * dk).sum(dim=-1)
        self.k_m2_norm[sl, :, p0:p1] = m2_p.to(state.acc_dtype)

        if state.n_cross_nodes > 0 and lvl >= state.min_cross_level:
            s0, s1 = p0 - state.cross_start_offset, p1 - state.cross_start_offset
            if lvl == state.min_cross_level:
                span = p_sz << lvl
                t0, t1 = state.sink_len + c0 * span, state.sink_len + c1 * span
                k_sub = state.k_buf[sl, :, t0:t1, :].to(torch.float64)
                b_s = int(k_sub.size(0))
                k_l = k_sub.reshape(b_s, state.num_kv_heads, n_c, span, d)
                kd = k_l - state.k_mean[sl, :, p0:p1, :].to(torch.float64).unsqueeze(3)
                cov_p = torch.matmul(kd.transpose(-1, -2), kd) / float(span)
            else:
                cs0, cs1 = ch0 - state.cross_start_offset, ch1 - state.cross_start_offset
                cov_ch = self.k_cov_hi[sl, :, cs0:cs1, :, :].to(torch.float64)
                cov_p = 0.5 * (cov_ch[:, :, 0::2] + cov_ch[:, :, 1::2]) + 0.25 * (dk.unsqueeze(-1) * dk.unsqueeze(-2))
            self.k_cov_hi[sl, :, s0:s1, :, :] = cov_p.to(state.cross_dtype)

    def _sync_slice(self, state: IncrementalLayerTreeStateV80, sl: slice, old_lv: int, new_lv: int) -> None:
        self._compute_leaf_range(state, sl, old_lv, new_lv)
        for lvl in range(1, state.num_levels):
            c0, c1 = old_lv >> lvl, new_lv >> lvl
            if c1 > c0:
                self._merge_parent_range(state, sl, lvl, c0, c1)

    @torch.no_grad()
    def sync_with_state(self, state: IncrementalLayerTreeStateV80) -> None:
        """Incrementally sync anchor-frame & covariance metadata with ``state.host_row_leaves`` (0 GPU sync!)."""
        need_reset = (self.epoch != state._m67_epoch) or any(
            cur < old for cur, old in zip(state.host_row_leaves, self.synced_leaves, strict=True)
        )
        if need_reset:
            self._reset_buffers(state)
        cur_lv = state.host_row_leaves
        if len(set(self.synced_leaves)) == 1 and len(set(cur_lv)) == 1:
            if cur_lv[0] > self.synced_leaves[0]:
                self._sync_slice(state, slice(None), self.synced_leaves[0], cur_lv[0])
                self.synced_leaves = list(cur_lv)
            return
        for b, (old_b, new_b) in enumerate(zip(self.synced_leaves, cur_lv, strict=True)):
            if new_b > old_b:
                self._sync_slice(state, slice(b, b + 1), old_b, new_b)
                self.synced_leaves[b] = new_b


@torch.no_grad()
def get_or_create_m67_m68_sidecar_v80(
    state: IncrementalLayerTreeStateV80,
    config: BridgeDecodeConfigV80,
) -> M67M68TreeSidecarV80:
    """Return lazily-attached ``M67M68TreeSidecarV80`` synced to ``state`` (NEVER allocated in default ``m66`` mode)."""
    sc: M67M68TreeSidecarV80 | None = getattr(state, "_m67_m68_sidecar", None)
    if (
        sc is None
        or sc.slow_cut_rad != float(config.m67_slow_cut_rad)
        or sc.fast_cut_rad != float(config.m67_fast_cut_rad)
    ):
        sc = M67M68TreeSidecarV80(
            state,
            slow_cut_rad=config.m67_slow_cut_rad,
            fast_cut_rad=config.m67_fast_cut_rad,
        )
        state._m67_m68_sidecar = sc  # type: ignore[attr-defined]
    sc.sync_with_state(state)
    return sc


@torch.no_grad()
def _compute_enclosures_m67_m68_v80(
    q_sc: Tensor,
    state: IncrementalLayerTreeStateV80,
    sidecar: M67M68TreeSidecarV80,
    node_ids: Tensor,
    *,
    row_slice: slice = slice(None),
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Tightened ``Box ∩ Ball ∩ U67`` enclosures plus Lean #68 certified ``logU2nd68`` upper log-moments."""
    lo66, hi66, _, bar_x, bx_err, ulow66, cst0 = _compute_cell_enclosures_with_const_v80(
        q_sc, state, node_ids, row_slice=row_slice
    )
    b_sz, h_q, q_len, d_h = (int(q_sc.size(s)) for s in range(4))
    h_kv, f_cnt, dt = state.num_kv_heads, int(node_ids.size(-1)), state.acc_dtype
    g_rep, n_pl = h_q // h_kv, sidecar.spec.n_planes
    gamma_d = higham_gamma_v80(d_h, dt)

    n_safe = node_ids.clamp(0, state.n_nodes - 1)
    idx_kv = n_safe.reshape(b_sz, h_kv, g_rep * q_len * f_cnt)
    idx_kv_p = idx_kv.unsqueeze(-1).expand(-1, -1, -1, n_pl)
    c_re = torch.gather(sidecar.k_anc_re[row_slice], 2, idx_kv_p).reshape(b_sz, h_q, q_len, f_cnt, n_pl)
    c_im = torch.gather(sidecar.k_anc_im[row_slice], 2, idx_kv_p).reshape(b_sz, h_q, q_len, f_cnt, n_pl)
    p_r = torch.gather(sidecar.pair_r[row_slice], 2, idx_kv_p).reshape(b_sz, h_q, q_len, f_cnt, n_pl)
    p_rho = torch.gather(sidecar.pair_rho[row_slice], 2, idx_kv_p).reshape(b_sz, h_q, q_len, f_cnt, n_pl)

    q_w = q_sc.to(dt)
    q_re, q_im = extract_plane_pairs_v80(q_w, sidecar.spec)
    nlvl = state.node_level[n_safe]
    lo67, hi67 = eval_m67_u67_enclosures_v80(
        q_re.unsqueeze(3), q_im.unsqueeze(3), c_re, c_im, p_r, p_rho,
        sidecar.slow_mask[nlvl], sidecar.mid_mask[nlvl], sidecar.chord_phi[nlvl],
        gamma_d=gamma_d, out_dtype=dt,
    )

    ok_both = torch.isfinite(lo66) & torch.isfinite(hi66) & torch.isfinite(lo67) & torch.isfinite(hi67)
    lo_int = torch.where(ok_both, torch.maximum(lo66, lo67), lo66)
    hi_int = torch.where(ok_both, torch.minimum(hi66, hi67), hi66)
    lo_out = torch.where(torch.isfinite(bar_x), torch.minimum(lo_int, bar_x), lo66)
    hi_out = torch.where(torch.isfinite(bar_x), torch.maximum(hi_int, bar_x), hi66)
    w_raw = (hi_out - lo_out).clamp_min(0.0)
    w_out = torch.where(
        torch.isfinite(w_raw) & (w_raw > 0.0), torch.nextafter(w_raw, torch.full_like(w_raw, float("inf"))), w_raw
    )
    ulow_out = torch.where(torch.isfinite(ulow66) & torch.isfinite(hi_out), torch.minimum(ulow66, hi_out), hi_out)

    # Certified Lean #68 score-variance upper bound var_hi -> sound logU2nd68 <= hi_out
    q_norm2 = _safe_l2_norm_v80(q_w.to(torch.float64), dim=-1, keepdim=True).square()
    m2_g = torch.gather(sidecar.k_m2_norm[row_slice], 2, idx_kv).reshape(b_sz, h_q, q_len, f_cnt).to(torch.float64)
    var_hi = (q_norm2 * m2_g.clamp_min(0.0)).clamp_min(0.0)
    if state.n_cross_nodes > 0:
        c_slot_raw = n_safe - state.cross_start_offset
        is_hi = (nlvl >= state.min_cross_level) & (c_slot_raw >= 0) & (c_slot_raw < state.n_cross_nodes)
        c_slot = c_slot_raw.clamp(0, state.n_cross_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * f_cnt, 1, 1)
        cov_g = torch.gather(sidecar.k_cov_hi[row_slice], 2, c_slot.expand(-1, -1, -1, d_h, d_h)).reshape(
            b_sz, h_q, q_len, f_cnt, d_h, d_h
        ).to(torch.float64)
        q64 = torch.where(torch.isfinite(q_w), q_w, 0.0).to(torch.float64).unsqueeze(3).unsqueeze(-2)
        q_cov_q = torch.matmul(torch.matmul(q64, cov_g), q64.transpose(-1, -2)).squeeze(-1).squeeze(-1)
        hi_ok = is_hi & torch.isfinite(q_cov_q)
        var_hi = torch.where(hi_ok, q_cov_q.clamp_min(0.0), var_hi)

    bx64 = torch.where(torch.isfinite(bar_x), bar_x.to(torch.float64), 0.0)
    a64 = torch.where(torch.isfinite(lo_out), (bx64 - lo_out.to(torch.float64)).clamp_min(0.0), 0.0)
    b64 = torch.where(torch.isfinite(hi_out), (hi_out.to(torch.float64) - bx64).clamp_min(0.0), 0.0)
    _, log_u2nd, _ = eval_m68_bennett_closed_moments_v80(bx64, a64, b64, var_hi)
    log_u2nd = torch.where(torch.isfinite(hi_out) & torch.isfinite(bar_x), log_u2nd, hi_out.to(torch.float64))
    return lo_out, hi_out, w_out, bar_x, bx_err, ulow_out, cst0, log_u2nd


@torch.no_grad()
def select_frontier_m67_m68_v80(
    q_sc: Tensor,
    state: IncrementalLayerTreeStateV80,
    sidecar: M67M68TreeSidecarV80,
    cur_nodes: Tensor,
    cur_valid: Tensor,
    lse_ex_low: Tensor,
    rem_ex_max_hi: Tensor,
    *,
    q_start: int,
    q_end: int,
    lvl_top: int,
    b_open: int,
    beam_width: int,
    tau_wake: float,
    gate_by_alarm: bool,
    width_escalate_thresh: float | None,
    tail_eps: float = 0.05,
    head_b_open: Tensor | None = None,
    row_slice: slice = slice(None),
) -> tuple[AdaptiveFrontierV80, M68TailCertV80]:
    """Lean #67 (``Box ∩ Ball ∩ U67``) + #68 (Certified Tail Guard & Budget Escalation) ``O(log T)`` frontier."""
    b_sz, h_q, q_len, _ = (int(q_sc.size(s)) for s in range(4))
    h_kv, dt, dev = state.num_kv_heads, state.acc_dtype, q_sc.device
    g_rep, counts_s, f_init = h_q // h_kv, state.counts[row_slice], int(cur_nodes.size(-1))

    lo0, hi0, w0, bar_x0, bx_err0, ulow0, cst0, lu0 = _compute_enclosures_m67_m68_v80(
        q_sc, state, sidecar, cur_nodes, row_slice=row_slice
    )
    idx0_kv = cur_nodes.clamp(0, state.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * f_init)
    cnt0 = torch.gather(counts_s, 2, idx0_kv).reshape(b_sz, h_q, q_len, f_init).to(torch.float64)
    log_cnt0 = torch.log(cnt0.clamp_min(1.0))
    lse_cl_low0 = _masked_lse64_v80(log_cnt0 + bar_x0.to(torch.float64) - bx_err0.to(torch.float64), cur_valid)
    lse_cl_up0 = _masked_lse64_v80(log_cnt0 + lu0, cur_valid)
    z_low_log = logaddexp_safe_v80(lse_ex_low.to(torch.float64), lse_cl_low0)
    cert_init = compute_m68_tail_cert_v80(lse_cl_up0, lse_ex_low.to(torch.float64), eps=tail_eps)

    has_c0 = cur_valid.any(dim=-1)
    hi0_m = torch.where(cur_valid, hi0.to(torch.float64), torch.full_like(hi0, -float("inf"), dtype=torch.float64))
    max_init_u = torch.where(has_c0, hi0_m.amax(dim=-1), torch.full_like(z_low_log, -float("inf")))
    wake_thresh = (
        tau_wake_to_thresh_lo_f32_v80(tau_wake)
        if dt != torch.float64
        else math.nextafter(math.log(float(tau_wake)) - math.log(8.0), -float("inf"))
    )
    nonfin_c0 = (cur_valid & (~(torch.isfinite(lo0) & torch.isfinite(hi0) & torch.isfinite(bar_x0)))).any(dim=-1)
    thr_tot = torch.full_like(z_low_log, -float("inf")) if math.isinf(wake_thresh) else (wake_thresh + z_low_log)
    alarm_closed = (has_c0 & (max_init_u >= thr_tot)) | nonfin_c0
    has_rem_ex = ~torch.isneginf(rem_ex_max_hi)
    alarm_mask = (
        alarm_closed
        | (has_rem_ex & (~torch.isfinite(rem_ex_max_hi)))
        | ((has_c0 | has_rem_ex) & (~torch.isfinite(z_low_log)))
        | (has_rem_ex & (rem_ex_max_hi >= thr_tot))
    )

    b_op = max(0, int(b_open))
    hb_i64 = None if head_b_open is None else head_b_open.to(device=dev, dtype=torch.int64).clamp(0, b_op)
    if b_op == 0:
        emp_p = torch.zeros((b_sz, h_q, q_len, 0), device=dev, dtype=torch.int64)
        emp_v = torch.zeros((b_sz, h_q, q_len, 0), device=dev, dtype=torch.bool)
        cn, cv, cl, cw, cb, op, ov = _canonicalize_sparse_frontier_v80(
            state, cur_nodes, cur_valid, lo0, w0, bar_x0, cst0, emp_p, emp_v
        )
        return (
            AdaptiveFrontierV80(
                q_start=q_start, q_end=q_end, closed_nodes=cn, closed_valid=cv, closed_lo=cl,
                closed_width=cw, closed_bar_x=cb, open_pages=op, open_valid=ov,
                alarm_mask=alarm_mask, alarm_closed=alarm_closed, z_low_log=z_low_log, max_init_u=max_init_u,
            ),
            cert_init,
        )

    if gate_by_alarm:
        max_w0 = torch.where(cur_valid, w0, torch.zeros_like(w0)).amax(dim=-1)
        need_w = (
            (max_w0 > float(width_escalate_thresh))
            if width_escalate_thresh is not None
            else torch.zeros_like(alarm_closed)
        )
        # Lean #68 Tail Guard: never prematurely skip refinement when Z_closed_upper / Z_open_lower > eps!
        refine_q = (alarm_closed | need_w | (~cert_init.certified_stop)).unsqueeze(-1)
    else:
        refine_q = torch.ones((b_sz, h_q, q_len, 1), device=dev, dtype=torch.bool)

    b_beam = max(1, int(beam_width))
    cl_n_l, cl_v_l, cl_lo_l, cl_w_l, cl_bx_l, cl_cst_l, cl_lu_l = [], [], [], [], [], [], []
    carry: tuple[Tensor, ...] | None = None
    desc_nonfin = torch.zeros_like(alarm_closed)
    esc_init = (~cert_init.certified_stop).unsqueeze(-1)

    for lvl in range(lvl_top - 1, 0, -1):
        in_t = (
            cur_nodes[..., lvl : lvl + 1], cur_valid[..., lvl : lvl + 1], lo0[..., lvl : lvl + 1],
            hi0[..., lvl : lvl + 1], w0[..., lvl : lvl + 1], bar_x0[..., lvl : lvl + 1],
            bx_err0[..., lvl : lvl + 1], ulow0[..., lvl : lvl + 1], cst0[..., lvl : lvl + 1],
            lu0[..., lvl : lvl + 1],
        )
        if carry is None:
            c_n, c_v, c_lo, c_hi, c_w, c_bx, _, c_ulow, c_cst, c_lu = in_t
        else:
            c_n, c_v, c_lo, c_hi, c_w, c_bx, _, c_ulow, c_cst, c_lu = (
                torch.cat((a, b), dim=-1) for a, b in zip(in_t, carry, strict=True)
            )
        c_cnt = int(c_n.size(-1))
        lvl_mask = c_v & (state.node_level[c_n] == lvl) & refine_q
        _, gap_c = minimax_alpha_and_gap_v80(c_w)
        idx_kv = c_n.clamp(0, state.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * c_cnt)
        cnt_c = torch.gather(counts_s, 2, idx_kv).reshape(b_sz, h_q, q_len, c_cnt).to(torch.float64)
        log_1m = torch.log((-torch.expm1(-gap_c.to(torch.float64).clamp_min(0.0))).clamp_min(1.0e-300))
        pri_sm = torch.log(cnt_c.clamp_min(1.0)) + c_lu + log_1m
        pri_rt = c_hi.to(torch.float64)

        k_split = min(b_beam + ((b_op - 1) >> lvl), c_cnt)
        c_starts = state.node_start[c_n.clamp(0, state.n_nodes - 1)]
        k_cap_h = torch.full((h_q,), k_split, device=dev, dtype=torch.int64)
        if hb_i64 is not None:
            k_nom_h = torch.where(hb_i64 > 0, b_beam + ((hb_i64 - 1).clamp_min(0) >> lvl), torch.zeros_like(hb_i64))
            sm_n, si_n, so_n = dual_priority_select_per_head_v80(
                pri_sm, pri_rt, lvl_mask, c_starts, k_split, k_nom_h,
                pri_slow=c_ulow.to(torch.float64), slow_active=state.level_slow_active_bool[lvl],
            )
            sm_e, si_e, so_e = dual_priority_select_per_head_v80(
                pri_sm, pri_rt, lvl_mask, c_starts, k_split, k_cap_h,
                pri_slow=c_ulow.to(torch.float64), slow_active=state.level_slow_active_bool[lvl],
            )
            split_mask = torch.where(esc_init, sm_e, sm_n)
            sp_idx = torch.where(esc_init, si_e, si_n)
            sp_ok = torch.where(esc_init, so_e, so_n)
        else:
            split_mask, sp_idx, sp_ok = dual_priority_select_per_head_v80(
                pri_sm, pri_rt, lvl_mask, c_starts, k_split, k_cap_h,
                pri_slow=c_ulow.to(torch.float64), slow_active=state.level_slow_active_bool[lvl],
            )

        cl_n_l.append(c_n)
        cl_v_l.append(c_v & (~split_mask))
        cl_lo_l.append(c_lo)
        cl_w_l.append(c_w)
        cl_bx_l.append(c_bx)
        cl_cst_l.append(c_cst)
        cl_lu_l.append(torch.log(cnt_c.clamp_min(1.0)) + c_lu)

        sp_par = torch.gather(c_n, -1, sp_idx)
        kids = torch.cat((state.left_child[sp_par].clamp_min(0), state.right_child[sp_par].clamp_min(0)), dim=-1)
        k_lo, k_hi, k_w, k_bx, k_be, k_ul, k_cst, k_lu = _compute_enclosures_m67_m68_v80(
            q_sc, state, sidecar, kids, row_slice=row_slice
        )
        k_act = torch.cat((sp_ok, sp_ok), dim=-1)
        k_fin = torch.isfinite(k_lo) & torch.isfinite(k_hi) & torch.isfinite(k_bx)
        desc_nonfin = desc_nonfin | (k_act & (~k_fin)).any(dim=-1)
        carry = (kids, k_act, k_lo, k_hi, k_w, k_bx, k_be, k_ul, k_cst, k_lu)

    in0_t = (
        cur_nodes[..., 0:1], cur_valid[..., 0:1], lo0[..., 0:1], hi0[..., 0:1], w0[..., 0:1],
        bar_x0[..., 0:1], bx_err0[..., 0:1], ulow0[..., 0:1], cst0[..., 0:1], lu0[..., 0:1],
    )
    if carry is None:
        lf_n, lf_v, lf_lo, lf_hi, lf_w, lf_bx, _, lf_ul, lf_cst, lf_lu = in0_t
    else:
        lf_n, lf_v, lf_lo, lf_hi, lf_w, lf_bx, _, lf_ul, lf_cst, lf_lu = (
            torch.cat((a, b), dim=-1) for a, b in zip(in0_t, carry, strict=True)
        )

    c_leaf = int(lf_n.size(-1))
    _, gap_f = minimax_alpha_and_gap_v80(lf_w)
    idx_f = lf_n.clamp(0, state.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * c_leaf)
    cnt_f = torch.gather(counts_s, 2, idx_f).reshape(b_sz, h_q, q_len, c_leaf).to(torch.float64)
    log_cnt_f = torch.log(cnt_f.clamp_min(1.0))
    log_1m_f = torch.log((-torch.expm1(-gap_f.to(torch.float64).clamp_min(0.0))).clamp_min(1.0e-300))
    pri_sm_f = log_cnt_f + lf_lu + log_1m_f
    pri_rt_f = lf_hi.to(torch.float64)

    is_leaf = lf_v & (state.node_level[lf_n] == 0) & refine_q
    k_open = min(b_op, c_leaf)
    f_starts = state.node_start[lf_n.clamp(0, state.n_nodes - 1)]
    k_cap_lf = torch.full((h_q,), k_open, device=dev, dtype=torch.int64)
    k_nom_lf = hb_i64 if hb_i64 is not None else k_cap_lf
    open_mask, op_slots, open_valid = dual_priority_select_per_head_v80(
        pri_sm_f, pri_rt_f, is_leaf, f_starts, k_open, k_nom_lf,
        pri_slow=lf_ul.to(torch.float64), slow_active=state.level_slow_active_bool[0], additive_slow=False,
    )

    # Post-nominal Lean #68 Certified Tail Guard: escalate uncertified heads up to b_open_cap!
    hi_cl_lu = (
        torch.cat(cl_lu_l, dim=-1)
        if cl_lu_l
        else torch.empty((b_sz, h_q, q_len, 0), device=dev, dtype=torch.float64)
    )
    hi_cl_v = (
        torch.cat(cl_v_l, dim=-1)
        if cl_v_l
        else torch.empty((b_sz, h_q, q_len, 0), device=dev, dtype=torch.bool)
    )
    lf_log_up = log_cnt_f + lf_lu

    def _cert_for_open(om: Tensor, sl_o: Tensor, ov_o: Tensor) -> M68TailCertV80:
        pg_o = state.leaf_page[torch.gather(lf_n, -1, sl_o)].clamp_min(0)
        lse_op_pg = _exact_opened_pages_lse_low_v80(q_sc, state, pg_o, ov_o, row_slice)
        lse_op = logaddexp_safe_v80(lse_ex_low.to(torch.float64), lse_op_pg)
        all_cu = torch.cat((hi_cl_lu, lf_log_up), dim=-1)
        all_cv = torch.cat((hi_cl_v, lf_v & (~om)), dim=-1)
        return compute_m68_tail_cert_v80(_masked_lse64_v80(all_cu, all_cv), lse_op, eps=tail_eps)

    cert_final = _cert_for_open(open_mask, op_slots, open_valid)
    if hb_i64 is not None:
        need_esc = (~cert_final.certified_stop) & refine_q.squeeze(-1) & (hb_i64.view(1, h_q, 1) < k_open)
        em, es, ev = dual_priority_select_per_head_v80(
            pri_sm_f, pri_rt_f, is_leaf, f_starts, k_open, k_cap_lf,
            pri_slow=lf_ul.to(torch.float64), slow_active=state.level_slow_active_bool[0], additive_slow=False,
        )
        open_mask = torch.where(need_esc.unsqueeze(-1), em, open_mask)
        op_slots = torch.where(need_esc.unsqueeze(-1), es, op_slots)
        open_valid = torch.where(need_esc.unsqueeze(-1), ev, open_valid)
        cert_final = _cert_for_open(open_mask, op_slots, open_valid)

    open_pages = state.leaf_page[torch.gather(lf_n, -1, op_slots)].clamp_min(0)
    if k_open < b_op:
        op_f = torch.zeros((b_sz, h_q, q_len, b_op), device=dev, dtype=torch.int64)
        ov_f = torch.zeros((b_sz, h_q, q_len, b_op), device=dev, dtype=torch.bool)
        op_f[:, :, :, :k_open], ov_f[:, :, :, :k_open] = open_pages, open_valid
        open_pages, open_valid = op_f, ov_f

    cl_n_l.append(lf_n)
    cl_v_l.append(lf_v & (~open_mask))
    cl_lo_l.append(lf_lo)
    cl_w_l.append(lf_w)
    cl_bx_l.append(lf_bx)
    cl_cst_l.append(lf_cst)
    cn, cv, cl, cw, cb, op, ov = _canonicalize_sparse_frontier_v80(
        state, torch.cat(cl_n_l, dim=-1), torch.cat(cl_v_l, dim=-1),
        torch.cat(cl_lo_l, dim=-1).to(dt), torch.cat(cl_w_l, dim=-1).to(dt),
        torch.cat(cl_bx_l, dim=-1).to(dt), torch.cat(cl_cst_l, dim=-1), open_pages, open_valid,
    )
    fr = AdaptiveFrontierV80(
        q_start=q_start, q_end=q_end, closed_nodes=cn, closed_valid=cv, closed_lo=cl,
        closed_width=cw, closed_bar_x=cb, open_pages=op, open_valid=ov,
        alarm_mask=alarm_mask | desc_nonfin, alarm_closed=alarm_closed | desc_nonfin,
        z_low_log=z_low_log, max_init_u=max_init_u,
    )
    return fr, cert_final
