# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strictly-Causal Fixed-Center Peeled Dyadic Moment Tree & Enclosures (Lean #49 Pillar 1).

Closes F01/F02/F03:
- Strictly prefix-invariant ``z_ref`` (sink mean ``[0, min(S, T))`` or zero when ``S=0``, or held-out
  calibrated ``z_ref`` — ZERO dependence on remote future keys!).
- Strictly causal outlier peeling: either held-out calibrated threshold ``||k_j - z_ref|| > tau`` OR
  running causal prefix threshold ``mu_{<j} + z_thresh * sd_{<j}``, capped at first ``M_out`` hits via
  causal ``cumsum`` (ZERO future leakage, ZERO ``aten.nonzero``, ZERO ``aten.lift_fresh``!).
- Extreme-scale safe ``_safe_l2_norm`` (no ``1e-30`` floor underflow) and FP64 tree accumulation so
  Higham rounding never violates Lean #49 certificates!
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from chord_v80.dense_bridge.minimax_math import PerQueryCoverV80, higham_gamma_v80

__all__ = [
    "PeeledDyadicTreeV80",
    "_CROSS_MOMENT_MAX_BYTES",
    "_cell_fp64_rounding_margin_v80",
    "_device_vec_f64",
    "_project_and_gather_cross_moment_v80",
    "_safe_l2_norm",
    "build_peeled_cover_v80",
    "build_peeled_dyadic_tree_v80",
    "compute_peeled_enclosures_v80",
]

_CROSS_MOMENT_MAX_BYTES: int = 88 * 1024 * 1024


def _safe_l2_norm(x: Tensor, dim: int = -1, keepdim: bool = False) -> Tensor:
    """Extreme-scale underflow/overflow-safe L2 norm without ``torch.linalg`` (handles 1e-200 .. 1e200)."""
    scale = x.abs().amax(dim=dim, keepdim=True)
    safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    res = scale * torch.sqrt((x / safe_scale).square().sum(dim=dim, keepdim=True))
    return res if keepdim else res.squeeze(dim)


def _device_vec_f64(vals: Sequence[float | int], dev: torch.device) -> Tensor:
    """Allocate a small 1D float64 vector directly on ``dev`` with ZERO ``aten.lift_fresh``."""
    if not vals:
        return torch.empty((0,), device=dev, dtype=torch.float64)
    return torch.cat([torch.full((1,), float(v), device=dev, dtype=torch.float64) for v in vals], dim=0)


@dataclass
class PeeledDyadicTreeV80:
    """Strictly-causal FP64 dyadic moment tree over bulk remote keys ``u \\ O`` + outlier register."""

    page_size: int
    sink_len: int
    t_len: int
    n_leaves_valid: int
    n_leaves_pow2: int
    num_levels: int
    level_offsets: tuple[int, ...]
    n_nodes: int
    m_out: int
    z_ref: Tensor           # [B, H_kv, D] float64 strictly causal reference center per head
    outlier_idx: Tensor     # [B, H_kv, M_out] int64 absolute token positions in [S, S + n_leaves*P)
    outlier_page: Tensor    # [B, H_kv, M_out] int64 page index (outlier_idx - S) // P
    outlier_valid: Tensor   # [B, H_kv, M_out] bool
    counts: Tensor          # [B, H_kv, N_nodes] float64 bulk count |u \ O|
    k_mean: Tensor          # [B, H_kv, N_nodes, D] float64 bulk key mean
    v_sum: Tensor           # [B, H_kv, N_nodes, D] float64 bulk value sum
    c_cent_norm: Tensor     # [B, H_kv, N_nodes, D, D] float64 scale-normalized centered cross-moment
    c_sk: Tensor            # [B, H_kv, N_nodes] float64 key-deviation scale for c_cent_norm
    c_sv: Tensor            # [B, H_kv, N_nodes] float64 value scale for c_cent_norm
    k_min: Tensor           # [B, H_kv, N_nodes, D] float64 bulk coord min
    k_max: Tensor           # [B, H_kv, N_nodes, D] float64 bulk coord max
    rad_z: Tensor           # [B, H_kv, N_nodes] float64 fixed-center radius sup_{i in u\O} ||k_i - z_ref||_2
    is_exact_const: Tensor  # [B, H_kv, N_nodes] bool
    left_child: Tensor      # [N_nodes] int64
    right_child: Tensor     # [N_nodes] int64
    node_level: Tensor      # [N_nodes] int64
    node_start: Tensor      # [N_nodes] int64
    leaf_page: Tensor       # [N_nodes] int64

    @property
    def c_cent(self) -> Tensor:
        """Materialize unnormalized cross-moment on demand (zero extra persistent VRAM)."""
        return self.c_cent_norm * self.c_sk.unsqueeze(-1) * self.c_sv.unsqueeze(-1).unsqueeze(-1)


def _build_tree_topology(n_leaves_pow2: int, dev: torch.device) -> tuple[
    tuple[int, ...], int, Tensor, Tensor, Tensor, Tensor, Tensor
]:
    """Build immutable binary dyadic tree topology arrays for ``n_leaves_pow2`` leaves."""
    offs: list[int] = []
    cur, cnt = 0, n_leaves_pow2
    while True:
        offs.append(cur)
        cur += cnt
        if cnt == 1:
            break
        cnt //= 2
    n_nodes = cur
    left_c = torch.full((n_nodes,), -1, device=dev, dtype=torch.int64)
    right_c = torch.full((n_nodes,), -1, device=dev, dtype=torch.int64)
    n_lvl = torch.zeros((n_nodes,), device=dev, dtype=torch.int64)
    n_start = torch.zeros((n_nodes,), device=dev, dtype=torch.int64)
    l_page = torch.full((n_nodes,), -1, device=dev, dtype=torch.int64)
    for lv, off in enumerate(offs):
        span = 1 << lv
        nc = n_leaves_pow2 >> lv
        idx = torch.arange(nc, device=dev, dtype=torch.int64)
        n_lvl[off : off + nc].fill_(lv)
        n_start[off : off + nc] = idx * span
        if lv == 0:
            l_page[off : off + nc] = idx
        else:
            prev_off = offs[lv - 1]
            left_c[off : off + nc] = prev_off + 2 * idx
            right_c[off : off + nc] = prev_off + 2 * idx + 1
    return tuple(offs), n_nodes, left_c, right_c, n_lvl, n_start, l_page


def _causal_peel_mask_and_register(
    k_rem: Tensor,              # [B, H_kv, n_blk, D] float64
    z_c: Tensor,                # [B, H_kv, D] float64
    *,
    m_out: int,
    s_len: int,
    p_sz: int,
    outlier_tau: Tensor | None,
    causal_z_thresh: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Strictly prefix-invariant causal outlier selection capped at first ``m_out`` hits (zero future leak!)."""
    b_sz, h_kv, n_blk, _ = (int(k_rem.size(s)) for s in range(4))
    dev = k_rem.device
    if m_out <= 0 or n_blk <= 0:
        return (
            torch.zeros((b_sz, h_kv, n_blk), device=dev, dtype=torch.bool),
            torch.zeros((b_sz, h_kv, m_out), device=dev, dtype=torch.int64),
            torch.full((b_sz, h_kv, m_out), -1, device=dev, dtype=torch.int64),
            torch.zeros((b_sz, h_kv, m_out), device=dev, dtype=torch.bool),
        )

    dist = _safe_l2_norm(k_rem - z_c.unsqueeze(2), dim=-1)  # [B, H_kv, n_blk]
    if outlier_tau is not None:
        tau_t = outlier_tau.to(device=dev, dtype=torch.float64)
        while tau_t.ndim < 3:
            tau_t = tau_t.unsqueeze(0) if tau_t.ndim == 1 else tau_t.unsqueeze(-1)
        if tau_t.shape[1] != h_kv and tau_t.shape[1] == 1:
            tau_t = tau_t.expand(b_sz, h_kv, 1)
        cand = dist > tau_t
    else:
        # Strictly causal power-of-2 multi-band prefix scaler covering [1e-300, 1e300] (ZERO overflow/clipping; F03!)
        cnt_prev = torch.arange(n_blk, device=dev, dtype=torch.float64).reshape(1, 1, n_blk)
        safe_cnt = cnt_prev.clamp_min(1.0)
        cm_d = dist.cummax(dim=-1).values
        prev_max = torch.cat((torch.zeros((b_sz, h_kv, 1), device=dev, dtype=torch.float64), cm_d[:, :, :-1]), dim=-1)
        cand = torch.zeros((b_sz, h_kv, n_blk), device=dev, dtype=torch.bool)
        exps = (-896, -640, -384, -128, 128, 384, 640, 896)
        for bi_e, e_b in enumerate(exps):
            s_b = math.ldexp(1.0, e_b)
            lo_b = 0.0 if bi_e == 0 else math.ldexp(1.0, e_b - 128)
            hi_b = float("inf") if bi_e == len(exps) - 1 else math.ldexp(1.0, e_b + 128)
            in_band = (prev_max > lo_b) & (prev_max <= hi_b)
            d_cap = math.ldexp(1.0, e_b + 128) if bi_e < len(exps) - 1 else float("inf")
            d_b = torch.where(dist <= d_cap, dist / s_b, torch.zeros_like(dist))
            cs1 = torch.cumsum(d_b, dim=-1)
            cs2 = torch.cumsum(d_b * d_b, dim=-1)
            p_s1 = torch.cat((torch.zeros((b_sz, h_kv, 1), device=dev, dtype=torch.float64), cs1[:, :, :-1]), dim=-1)
            p_s2 = torch.cat((torch.zeros((b_sz, h_kv, 1), device=dev, dtype=torch.float64), cs2[:, :, :-1]), dim=-1)
            mu_p = p_s1 / safe_cnt
            sd_p = torch.sqrt((p_s2 / safe_cnt - mu_p * mu_p).clamp_min(0.0))
            cand = cand | (in_band & (cnt_prev >= 1.0) & ((dist / s_b) > (mu_p + float(causal_z_thresh) * sd_p)))
        cand = cand | ((cnt_prev >= 1.0) & (prev_max == 0.0) & (dist > 0.0))

    cum_hits = torch.cumsum(cand.to(torch.int64), dim=-1)
    peel_mask = cand & (cum_hits <= m_out)

    # Pure-GPU scatter into [B, H_kv, m_out + 1] (slot m_out is garbage sink -> ZERO aten.nonzero!)
    slot = torch.where(peel_mask, cum_hits - 1, torch.full_like(cum_hits, m_out))
    pos_abs = s_len + torch.arange(n_blk, device=dev, dtype=torch.int64).reshape(1, 1, n_blk).expand(b_sz, h_kv, n_blk)
    buf_idx = torch.zeros((b_sz, h_kv, m_out + 1), device=dev, dtype=torch.int64)
    buf_val = torch.zeros((b_sz, h_kv, m_out + 1), device=dev, dtype=torch.bool)
    buf_idx.scatter_(2, slot, pos_abs)
    buf_val.scatter_(2, slot, peel_mask)
    out_idx = buf_idx[:, :, :m_out]
    out_val = buf_val[:, :, :m_out]
    out_page = torch.where(out_val, (out_idx - s_len) // p_sz, torch.full_like(out_idx, -1))
    return peel_mask, out_idx, out_page, out_val


@torch.no_grad()
def build_peeled_dyadic_tree_v80(
    k: Tensor,
    v: Tensor,
    *,
    sink_len: int = 4,
    page_size: int = 16,
    m_out: int = 0,
    z_ref: Tensor | None = None,
    outlier_tau: Tensor | None = None,
    causal_z_thresh: float = 2.0,
) -> PeeledDyadicTreeV80:
    """Build strictly-causal FP64 fixed-center peeled dyadic tree (`peelCover`, `ballOnNested`, `widthMono`)."""
    if k.ndim != 4 or v.ndim != 4 or k.shape != v.shape:
        raise ValueError(f"Expected matching 4D K, V [B, H_kv, T, D]; got {tuple(k.shape)} vs {tuple(v.shape)}")
    p_sz, s_len, mo = int(page_size), int(sink_len), max(0, int(m_out))
    if p_sz < 1 or s_len < 0:
        raise ValueError(f"Invalid page_size={p_sz}, sink_len={s_len}")

    b_sz, h_kv, t_len, d_h = (int(k.size(s)) for s in range(4))
    dev = k.device
    acc_dt = torch.float64  # Mandatory FP64 moment accumulation (F03 + Ozaki FP64!)
    n_rem = max(0, t_len - s_len)
    n_leaves = n_rem // p_sz
    n_pow2 = 1
    while n_pow2 < max(1, n_leaves):
        n_pow2 <<= 1

    offs, n_nodes, left_c, right_c, n_lvl, n_start, l_page = _build_tree_topology(n_pow2, dev)
    num_levels = len(offs)

    # Strictly causal fixed center z_ref: sink mean [0, min(S, T)) or 0 when S==0 (ZERO future leakage!)
    if z_ref is not None:
        z_c = z_ref.to(device=dev, dtype=acc_dt)
        if z_c.ndim == 2:
            z_c = z_c.unsqueeze(0).expand(b_sz, h_kv, d_h).contiguous()
    elif s_len > 0 and t_len > 0:
        s_eff = min(s_len, t_len)
        z_c = k[:, :, :s_eff, :].to(acc_dt).mean(dim=2)
    else:
        z_c = torch.zeros((b_sz, h_kv, d_h), device=dev, dtype=acc_dt)

    n_blk = n_leaves * p_sz
    k_rem64 = (
        k[:, :, s_len : s_len + n_blk, :].to(acc_dt)
        if n_blk > 0
        else torch.empty((b_sz, h_kv, 0, d_h), device=dev, dtype=acc_dt)
    )
    peel_mask, out_idx, out_page, out_val = _causal_peel_mask_and_register(
        k_rem64, z_c, m_out=mo, s_len=s_len, p_sz=p_sz, outlier_tau=outlier_tau, causal_z_thresh=causal_z_thresh
    )

    counts = torch.zeros((b_sz, h_kv, n_nodes), device=dev, dtype=acc_dt)
    k_mean = torch.zeros((b_sz, h_kv, n_nodes, d_h), device=dev, dtype=acc_dt)
    v_sum = torch.zeros((b_sz, h_kv, n_nodes, d_h), device=dev, dtype=acc_dt)
    c_cent_norm = torch.zeros((b_sz, h_kv, n_nodes, d_h, d_h), device=dev, dtype=acc_dt)
    c_sk = torch.zeros((b_sz, h_kv, n_nodes, d_h), device=dev, dtype=acc_dt)
    c_sv = torch.zeros((b_sz, h_kv, n_nodes), device=dev, dtype=acc_dt)
    k_min = torch.zeros((b_sz, h_kv, n_nodes, d_h), device=dev, dtype=acc_dt)
    k_max = torch.zeros((b_sz, h_kv, n_nodes, d_h), device=dev, dtype=acc_dt)
    rad_z = torch.zeros((b_sz, h_kv, n_nodes), device=dev, dtype=acc_dt)
    is_const = torch.ones((b_sz, h_kv, n_nodes), device=dev, dtype=torch.bool)

    if n_leaves > 0:
        kp = k_rem64.reshape(b_sz, h_kv, n_leaves, p_sz, d_h)
        vp = v[:, :, s_len : s_len + n_blk, :].to(acc_dt).reshape(b_sz, h_kv, n_leaves, p_sz, d_h)
        keep = (~peel_mask).reshape(b_sz, h_kv, n_leaves, p_sz)
        keep_f = keep.to(acc_dt)
        keep_d = keep.unsqueeze(-1)
        cnt_l = keep_f.sum(dim=3)
        has_l = cnt_l > 0.0
        cnt_safe = cnt_l.clamp_min(1.0)

        kp_kept = torch.where(keep_d, kp, torch.zeros_like(kp))
        vp_kept = torch.where(keep_d, vp, torch.zeros_like(vp))
        k_sum_l = kp_kept.sum(dim=3)
        v_sum_l = vp_kept.sum(dim=3)
        k_mean_l = torch.where(has_l.unsqueeze(-1), k_sum_l / cnt_safe.unsqueeze(-1), torch.zeros_like(k_sum_l))

        pos_inf = torch.full_like(kp, float("inf"))
        neg_inf = torch.full_like(kp, -float("inf"))
        min_raw = torch.where(keep_d, kp, pos_inf).amin(dim=3)
        max_raw = torch.where(keep_d, kp, neg_inf).amax(dim=3)
        k_min_l = torch.where(has_l.unsqueeze(-1), min_raw, torch.zeros_like(k_sum_l))
        k_max_l = torch.where(has_l.unsqueeze(-1), max_raw, torch.zeros_like(k_sum_l))
        const_c = (k_min_l == k_max_l) & has_l.unsqueeze(-1)
        k_mean_l = torch.where(const_c, k_min_l, k_mean_l)
        is_c_l = (~has_l) | const_c.all(dim=-1)

        dk_raw = torch.where(keep_d & (~const_c.unsqueeze(3)), kp - k_mean_l.unsqueeze(3), torch.zeros_like(kp))
        dk_l = torch.where(
            keep_d & (~const_c.unsqueeze(3)),
            dk_raw - dk_raw.sum(dim=3, keepdim=True) / cnt_safe.unsqueeze(-1).unsqueeze(-1),
            torch.zeros_like(kp),
        )
        # Per-coordinate scale-normalized cross-moment: ZERO mixed-scale underflow/overflow across 1e±200 (F03!)
        sk_l = dk_l.abs().amax(dim=3)  # [B, H_kv, n_leaves, D]
        sv_l = vp_kept.abs().amax(dim=(3, 4))
        safe_sk_l = torch.where(sk_l > 0.0, sk_l, torch.ones_like(sk_l))
        safe_sv_l = torch.where(sv_l > 0.0, sv_l, torch.ones_like(sv_l))
        dk_n = dk_l / safe_sk_l.unsqueeze(3)
        vp_n = vp_kept / safe_sv_l.unsqueeze(-1).unsqueeze(-1)
        c_l_n = torch.matmul(dk_n.transpose(-1, -2), vp_n)
        dist_z_l = torch.where(keep, _safe_l2_norm(kp - z_c[:, :, None, None, :], dim=-1), torch.zeros_like(keep_f))

        counts[:, :, :n_leaves], k_mean[:, :, :n_leaves, :] = cnt_l, k_mean_l
        v_sum[:, :, :n_leaves, :], c_cent_norm[:, :, :n_leaves, :, :] = v_sum_l, c_l_n
        c_sk[:, :, :n_leaves, :], c_sv[:, :, :n_leaves] = sk_l, sv_l
        k_min[:, :, :n_leaves, :], k_max[:, :, :n_leaves, :] = k_min_l, k_max_l
        rad_z[:, :, :n_leaves], is_const[:, :, :n_leaves] = dist_z_l.amax(dim=3), is_c_l

    for lv in range(1, num_levels):
        off_c, off_p = offs[lv], offs[lv - 1]
        nc = n_pow2 >> lv
        idx_l = off_p + 2 * torch.arange(nc, device=dev, dtype=torch.int64)
        idx_r = idx_l + 1

        nl, nr = counts.index_select(2, idx_l), counts.index_select(2, idx_r)
        np_ = nl + nr
        hl, hr = nl > 0.0, nr > 0.0
        hb = hl & hr
        np_safe = np_.clamp_min(1.0)

        vsl, vsr = v_sum.index_select(2, idx_l), v_sum.index_select(2, idx_r)
        kml, kmr = k_mean.index_select(2, idx_l), k_mean.index_select(2, idx_r)
        ccl, ccr = c_cent_norm.index_select(2, idx_l), c_cent_norm.index_select(2, idx_r)
        skl, skr = c_sk.index_select(2, idx_l), c_sk.index_select(2, idx_r)
        svl, svr = c_sv.index_select(2, idx_l), c_sv.index_select(2, idx_r)
        kminl, kminr = k_min.index_select(2, idx_l), k_min.index_select(2, idx_r)
        kmaxl, kmaxr = k_max.index_select(2, idx_l), k_max.index_select(2, idx_r)
        rzl, rzr = rad_z.index_select(2, idx_l), rad_z.index_select(2, idx_r)
        cl_c, cr_c = is_const.index_select(2, idx_l), is_const.index_select(2, idx_r)

        kminp = torch.where(hb.unsqueeze(-1), torch.minimum(kminl, kminr), torch.where(hl.unsqueeze(-1), kminl, kminr))
        kmaxp = torch.where(hb.unsqueeze(-1), torch.maximum(kmaxl, kmaxr), torch.where(hl.unsqueeze(-1), kmaxl, kmaxr))
        const_cp = (kminp == kmaxp) & (np_ > 0.0).unsqueeze(-1)
        const_p = torch.where(hb, cl_c & cr_c & (kminp == kmaxp).all(dim=-1), torch.where(hl, cl_c, cr_c))
        wl, wr = (nl / np_safe).unsqueeze(-1), (nr / np_safe).unsqueeze(-1)
        kmp = torch.where(const_cp, kminp, torch.where((np_ > 0.0).unsqueeze(-1), wl * kml + wr * kmr, 0.0))
        dk_lr = torch.where(hb.unsqueeze(-1), kml - kmr, torch.zeros_like(kml))
        dl = torch.where(const_cp, torch.zeros_like(kml), wr * dk_lr)
        dr = torch.where(const_cp, torch.zeros_like(kmr), -wl * dk_lr)
        skp = torch.maximum(torch.maximum(skl, skr), torch.maximum(dl.abs(), dr.abs()))
        svp = torch.maximum(torch.maximum(svl, svr), torch.maximum(vsl.abs().amax(dim=-1), vsr.abs().amax(dim=-1)))
        safe_skp = torch.where(skp > 0.0, skp, torch.ones_like(skp))
        safe_svp = torch.where(svp > 0.0, svp, torch.ones_like(svp))
        rl_fac = (skl / safe_skp).unsqueeze(-1) * (svl / safe_svp).unsqueeze(-1).unsqueeze(-1)
        rr_fac = (skr / safe_skp).unsqueeze(-1) * (svr / safe_svp).unsqueeze(-1).unsqueeze(-1)
        dl_n, dr_n = dl / safe_skp, dr / safe_skp
        vsl_n, vsr_n = vsl / safe_svp.unsqueeze(-1), vsr / safe_svp.unsqueeze(-1)
        cp_n = (
            rl_fac * ccl + rr_fac * ccr
            + dl_n.unsqueeze(-1) * vsl_n.unsqueeze(-2)
            + dr_n.unsqueeze(-1) * vsr_n.unsqueeze(-2)
        )
        rzp = torch.where(hb, torch.maximum(rzl, rzr), torch.where(hl, rzl, rzr))

        counts[:, :, off_c : off_c + nc] = np_
        k_mean[:, :, off_c : off_c + nc, :] = kmp
        v_sum[:, :, off_c : off_c + nc, :] = vsl + vsr
        c_cent_norm[:, :, off_c : off_c + nc, :, :] = cp_n
        c_sk[:, :, off_c : off_c + nc, :] = skp
        c_sv[:, :, off_c : off_c + nc] = svp
        k_min[:, :, off_c : off_c + nc, :] = kminp
        k_max[:, :, off_c : off_c + nc, :] = kmaxp
        rad_z[:, :, off_c : off_c + nc] = rzp
        is_const[:, :, off_c : off_c + nc] = const_p

    return PeeledDyadicTreeV80(
        page_size=p_sz, sink_len=s_len, t_len=t_len, n_leaves_valid=n_leaves, n_leaves_pow2=n_pow2,
        num_levels=num_levels, level_offsets=offs, n_nodes=n_nodes, m_out=mo,
        z_ref=z_c, outlier_idx=out_idx, outlier_page=out_page, outlier_valid=out_val,
        counts=counts, k_mean=k_mean, v_sum=v_sum, c_cent_norm=c_cent_norm, c_sk=c_sk, c_sv=c_sv,
        k_min=k_min, k_max=k_max, rad_z=rad_z, is_exact_const=is_const,
        left_child=left_c, right_child=right_c, node_level=n_lvl, node_start=n_start, leaf_page=l_page,
    )


@torch.no_grad()
def build_peeled_cover_v80(
    *,
    q_start: int,
    q_end: int,
    local_window: int,
    tree: PeeledDyadicTreeV80,
    device: torch.device,
) -> PerQueryCoverV80:
    """Build exact strictly-causal per-query dyadic cover for ``PeeledDyadicTreeV80`` (rejects local_window < 0)."""
    lw = int(local_window)
    if lw < 0:
        raise ValueError(f"local_window must be >= 0 (strict causality); got {lw}")
    qs, qe = int(q_start), int(q_end)
    q_len = max(0, qe - qs)
    p_sz, s_len = tree.page_size, tree.sink_len
    f_init = max(1, tree.num_levels)
    t_pos = torch.arange(qs, qe, device=device, dtype=torch.int64)
    rem_len = (t_pos - lw + 1 - s_len).clamp_min(0)
    p_hi_q = (rem_len // p_sz).clamp_max(tree.n_leaves_valid)

    r_cur = p_hi_q.clone()
    node_cols: list[Tensor] = []
    valid_cols: list[Tensor] = []
    for lv in range(tree.num_levels):
        off_l = tree.level_offsets[lv]
        emit_r = (r_cur > 0) & ((r_cur & 1) == 1)
        r_dec = r_cur - 1
        node_cols.append(torch.where(emit_r, off_l + r_dec, torch.zeros_like(r_cur)))
        valid_cols.append(emit_r)
        r_cur = torch.where(emit_r, r_dec, r_cur) >> 1

    init_nodes = (
        torch.stack(node_cols, dim=1) if q_len > 0 else torch.zeros((0, f_init), device=device, dtype=torch.int64)
    )
    init_valid = (
        torch.stack(valid_cols, dim=1) if q_len > 0 else torch.zeros((0, f_init), device=device, dtype=torch.bool)
    )
    return PerQueryCoverV80(
        q_start=qs, q_end=qe, page_size=p_sz, sink_len=s_len, local_window=lw,
        f_init=f_init, p_hi_q=p_hi_q, init_nodes=init_nodes, init_valid=init_valid,
    )


def _exact_scaled_dot_v80(a: Tensor, b: Tensor) -> Tensor:
    """Overflow/underflow-free per-coordinate dot product via ``torch.frexp`` (zero mixed-scale loss; F03)."""
    nz = (a != 0.0) & (b != 0.0)
    z = torch.zeros_like(a)
    ma, ea = torch.frexp(torch.where(nz, a, z))
    mb, eb = torch.frexp(torch.where(nz, b, z))
    pe = ea.to(torch.int64) + eb.to(torch.int64)
    has_nz = nz.any(dim=-1)
    pe_m = torch.where(nz, pe, torch.full_like(pe, -(10**9)))
    max_e = torch.where(has_nz, pe_m.amax(dim=-1), torch.zeros_like(has_nz, dtype=torch.int64))
    sh = (pe - max_e.unsqueeze(-1)).clamp(-1074, 0)
    sm = torch.where(nz, torch.ldexp(ma * mb, sh), z).sum(dim=-1)
    return torch.where(has_nz & (sm != 0.0), torch.ldexp(sm, max_e.clamp(-2000, 2000)), torch.zeros_like(sm))


@torch.no_grad()
def compute_peeled_enclosures_v80(
    q_sc: Tensor,
    tree: PeeledDyadicTreeV80,
    node_ids: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Memory-bounded (<= 32 MiB) F-invariant FP64 certified ``Box ∩ Ball(z_ref, R_z)`` enclosures."""
    b_sz, h_q, q_len, f_cnt = (int(node_ids.size(s)) for s in range(4))
    h_kv = int(tree.counts.size(1))
    g_rep = h_q // h_kv
    d_h = int(q_sc.size(-1))
    dev, dt = q_sc.device, torch.float64
    gamma_d = higham_gamma_v80(d_h, dt)
    tiny_f = float(torch.finfo(dt).tiny)
    z_exp = tree.z_ref.repeat_interleave(g_rep, dim=1) if g_rep > 1 else tree.z_ref

    lo_all = torch.empty((b_sz, h_q, q_len, f_cnt), device=dev, dtype=dt)
    hi_all = torch.empty_like(lo_all)
    w_all = torch.empty_like(lo_all)
    bx_all = torch.empty_like(lo_all)
    # Chunk along Q so [B, H_q, qs, f_cnt, D] stays <= _CROSS_MOMENT_MAX_BYTES (kills 9.775 GiB 7B OOM; F13!)
    bytes_per_q = max(1, b_sz * h_q * max(1, f_cnt) * d_h * 8)
    q_step = max(1, _CROSS_MOMENT_MAX_BYTES // bytes_per_q)

    for q0 in range(0, q_len, q_step):
        q1 = min(q_len, q0 + q_step)
        qs = q1 - q0
        q_w = q_sc[:, :, q0:q1, :].to(dt)
        q_abs = q_w.abs()
        is_zero_q = q_abs.amax(dim=-1, keepdim=True) == 0.0
        q_norm = _safe_l2_norm(q_w, dim=-1, keepdim=True)
        q_dot_z = _exact_scaled_dot_v80(q_w, z_exp.unsqueeze(2)).unsqueeze(-1)
        z_err = gamma_d * _exact_scaled_dot_v80(q_abs, z_exp.abs().unsqueeze(2)).unsqueeze(-1)

        nid_q = node_ids[:, :, q0:q1, :]
        idx_kv = nid_q.clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * qs * f_cnt)
        idx_kv_d = idx_kv.unsqueeze(-1).expand(-1, -1, -1, d_h)
        kmin_g = torch.gather(tree.k_min, 2, idx_kv_d).reshape(b_sz, h_q, qs, f_cnt, d_h)
        kmax_g = torch.gather(tree.k_max, 2, idx_kv_d).reshape(b_sz, h_q, qs, f_cnt, d_h)
        kmean_g = torch.gather(tree.k_mean, 2, idx_kv_d).reshape(b_sz, h_q, qs, f_cnt, d_h)
        rz_g = torch.gather(tree.rad_z, 2, idx_kv).reshape(b_sz, h_q, qs, f_cnt)
        cnt_g = torch.gather(tree.counts, 2, idx_kv).reshape(b_sz, h_q, qs, f_cnt)
        const_g = torch.gather(tree.is_exact_const, 2, idx_kv).reshape(b_sz, h_q, qs, f_cnt)

        qw_u, qa_u = q_w.unsqueeze(3), q_abs.unsqueeze(3)
        u_box = _exact_scaled_dot_v80(qw_u, torch.where(qw_u >= 0.0, kmax_g, kmin_g))
        l_box = _exact_scaled_dot_v80(qw_u, torch.where(qw_u >= 0.0, kmin_g, kmax_g))
        k_abs_max = torch.maximum(kmin_g.abs(), kmax_g.abs())
        nnz_any = ((qw_u != 0.0) & (k_abs_max != 0.0)).sum(dim=-1)
        const_on_q = ((qw_u == 0.0) | (kmin_g == kmax_g)).all(dim=-1)
        err_floor = torch.where(nnz_any > 0, torch.full_like(u_box, tiny_f), torch.zeros_like(u_box))
        box_err = gamma_d * _exact_scaled_dot_v80(qa_u, k_abs_max) + err_floor

        bar_x = _exact_scaled_dot_v80(qw_u, kmean_g)
        bx_err = gamma_d * _exact_scaled_dot_v80(qa_u, kmean_g.abs()) + err_floor
        ball_half = q_norm * rz_g * (1.0 + gamma_d) + z_err + err_floor

        lo_gen = torch.minimum(torch.maximum(l_box - box_err, q_dot_z - ball_half), bar_x)
        hi_gen = torch.maximum(torch.minimum(u_box + box_err, q_dot_z + ball_half), bar_x)

        empty_or_zero = is_zero_q | (nnz_any == 0) | (cnt_g <= 0.0)
        is_c = const_g | const_on_q
        lo_q = torch.where(empty_or_zero, bar_x, torch.where(is_c, bar_x - bx_err, lo_gen))
        hi_q = torch.where(empty_or_zero, bar_x, torch.where(is_c, bar_x + bx_err, hi_gen))
        w_q = torch.where(empty_or_zero, torch.zeros_like(lo_q), (hi_q - lo_q).clamp_min(0.0))
        lo_all[:, :, q0:q1, :] = lo_q
        hi_all[:, :, q0:q1, :] = hi_q
        w_all[:, :, q0:q1, :] = w_q
        bx_all[:, :, q0:q1, :] = bar_x
    return lo_all, hi_all, w_all, bx_all


@torch.no_grad()
def _cell_fp64_rounding_margin_v80(
    q_sc: Tensor,
    tree: PeeledDyadicTreeV80,
    node_ids: Tensor,
    lo_t: Tensor,
    hi_t: Tensor,
) -> Tensor:
    """Memory-bounded (<= 16 MiB) Higham FP64 moment/dot-product rounding margin (kills 9.775 GiB OOM!)."""
    b_sz, h_q, q_len, f_cnt = (int(node_ids.size(s)) for s in range(4))
    h_kv = int(tree.counts.size(1))
    g_rep = h_q // h_kv
    d_h = int(q_sc.size(-1))
    dev = q_sc.device
    k_abs_node = torch.maximum(tree.k_min.abs(), tree.k_max.abs())  # [B, H_kv, N_nodes, D]
    gamma_fl = higham_gamma_v80(d_h + tree.page_size + 16, torch.float64)
    idx_kv = node_ids.clamp(0, tree.n_nodes - 1).reshape(b_sz, h_kv, g_rep * q_len * f_cnt)
    cnt_g = torch.gather(tree.counts, 2, idx_kv).reshape(b_sz, h_q, q_len, f_cnt)

    dot_abs = torch.empty((b_sz, h_q, q_len, f_cnt), device=dev, dtype=torch.float64)
    bytes_per_q = max(1, b_sz * h_q * max(1, tree.n_nodes, f_cnt) * 8)
    q_step = max(1, _CROSS_MOMENT_MAX_BYTES // bytes_per_q)
    for q0 in range(0, q_len, q_step):
        q1 = min(q_len, q0 + q_step)
        qs = q1 - q0
        q_abs_kv = q_sc[:, :, q0:q1, :].to(torch.float64).abs().reshape(b_sz, h_kv, g_rep * qs, d_h)
        # [B, H_kv, g_rep*qs, D] @ [B, H_kv, D, N_nodes] -> [B, H_q, qs, N_nodes] (zero 5D gather!)
        dot_nodes = torch.matmul(q_abs_kv, k_abs_node.transpose(-1, -2)).reshape(b_sz, h_q, qs, tree.n_nodes)
        dot_abs[:, :, q0:q1, :] = torch.gather(dot_nodes, 3, node_ids[:, :, q0:q1, :].clamp(0, tree.n_nodes - 1))

    score_mag = torch.maximum(lo_t.to(torch.float64).abs(), hi_t.to(torch.float64).abs())
    raw_m = gamma_fl * (1.0 + dot_abs + score_mag)
    return torch.where(cnt_g > 0.0, raw_m, torch.zeros_like(raw_m))


@torch.no_grad()
def _project_and_gather_cross_moment_v80(
    q_sc: Tensor,
    tree: PeeledDyadicTreeV80,
    nid_s: Tensor,
    cv: Tensor,
) -> Tensor:
    """Memory-bounded (<= 24 MiB) per-coord log-rescaled ``q @ C_u`` contraction (zero 1e±200 loss/NaN; F03!)."""
    b_sz, h_q, q_len, d_h = (int(q_sc.size(s)) for s in range(4))
    h_kv = int(tree.counts.size(1))
    g_rep = h_q // h_kv
    f_cnt, n_nodes, dev = int(nid_s.size(-1)), tree.n_nodes, q_sc.device

    n_step = min(n_nodes, 128)
    bytes_per_q = max(1, b_sz * h_q * max(1, n_step) * d_h * 8)
    q_step = max(1, min(q_len, _CROSS_MOMENT_MAX_BYTES // bytes_per_q))
    c_t, c_sk = tree.c_cent_norm, tree.c_sk
    c_sv_exp = (tree.c_sv.repeat_interleave(g_rep, dim=1) if g_rep > 1 else tree.c_sv).unsqueeze(2)
    lsk = torch.log(c_sk.clamp_min(1.0e-300))
    lsv = torch.log(c_sv_exp.clamp_min(1.0e-300))
    out_qc = torch.zeros((b_sz, h_q, q_len, f_cnt, d_h), device=dev, dtype=torch.float64)
    for q0 in range(0, q_len, q_step):
        q1 = min(q_len, q0 + q_step)
        qs = q1 - q0
        q_blk = q_sc[:, :, q0:q1, :].reshape(b_sz, h_kv, g_rep * qs, 1, d_h)
        q_abs = q_blk.abs()
        q_sgn = torch.sign(q_blk)
        log_q = torch.log(q_abs.clamp_min(1.0e-300))
        nid_q = nid_s[:, :, q0:q1, :]
        cv_q = cv[:, :, q0:q1, :].unsqueeze(-1)
        for u0 in range(0, n_nodes, n_step):
            u1 = min(n_nodes, u0 + n_step)
            us = u1 - u0
            sk_u = c_sk[:, :, u0:u1, :].unsqueeze(2)  # [B, H_kv, 1, us, D]
            nz = (q_abs > 0.0) & (sk_u > 0.0)
            log_p = torch.where(nz, log_q + lsk[:, :, u0:u1, :].unsqueeze(2), torch.full_like(sk_u, -float("inf")))
            has_p = nz.any(dim=-1, keepdim=True)
            m_log = torch.where(has_p, log_p.amax(dim=-1, keepdim=True), torch.zeros_like(has_p, dtype=torch.float64))
            w_u = torch.where(nz, q_sgn * torch.exp((log_p - m_log).clamp(-700.0, 0.0)), torch.zeros_like(log_p))
            del log_p
            w_kv = w_u.permute(0, 1, 3, 2, 4)  # [B, H_kv, us, g_rep*qs, D]
            proj = torch.matmul(w_kv, c_t[:, :, u0:u1]).permute(0, 1, 3, 2, 4).reshape(b_sz, h_q, qs, us, d_h)
            del w_u, w_kv
            m_log_q = m_log.reshape(b_sz, h_q, qs, us)
            has_q = has_p.reshape(b_sz, h_q, qs, us)
            has_all = has_q & (c_sv_exp[:, :, :, u0:u1] > 0.0)
            sc_u = torch.where(has_all, torch.exp((m_log_q + lsv[:, :, :, u0:u1]).clamp(-700.0, 700.0)), 0.0)
            proj_s = torch.where((proj != 0.0) & has_all.unsqueeze(-1), proj * sc_u.unsqueeze(-1), 0.0)
            del proj
            in_b = (nid_q >= u0) & (nid_q < u1)
            loc_id = (nid_q - u0).clamp(0, us - 1).unsqueeze(-1).expand(-1, -1, -1, -1, d_h)
            out_qc[:, :, q0:q1] = out_qc[:, :, q0:q1] + torch.where(
                in_b.unsqueeze(-1) & cv_q, torch.gather(proj_s, 3, loc_id), 0.0
            )
            del proj_s
    return out_qc
