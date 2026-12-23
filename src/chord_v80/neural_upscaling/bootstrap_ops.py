# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device ``O(M)`` chunked 75-limb Kogge-Stone Kulisch exact-LCM & 0-ULP RNE bootstrap (R12-09/R12-10!)."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import torch
from torch import Tensor

from chord_v80.neural_upscaling.spd_solve import _scale_exp2_3way_f64

__all__ = [
    "_INT_DTYPES",
    "_stratified_cluster_bootstrap_device_v80",
    "gpu_stratified_cluster_bootstrap_v80",
    "stratified_cluster_means_device_v80",
]

_INT_DTYPES: tuple[torch.dtype, ...] = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
_LIMB_BITS: int = 30
_LIMB_MASK: int = (1 << _LIMB_BITS) - 1
_LIMB_BASE: int = 1 << _LIMB_BITS
_TILE_LIMBS: int = 15
_NUM_TILES: int = 5
_DIV_LIMBS: int = 7
_MAX_DENOM: int = 1 << 32
_ROW_CHUNK: int = 2048


def _kulisch_extract_3limbs(x_safe: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Bit-exact IEEE-754 binary64 decomposition into 3 consecutive radix-2^30 ``int64`` limbs (0 FP ops)."""
    bits = x_safe.contiguous().view(torch.int64)
    sign_neg = bits < 0
    exp_raw = (bits >> 52) & 0x7FF
    frac = bits & 0xFFFFFFFFFFFFF
    is_sub = exp_raw == 0
    m_int = torch.where(is_sub, frac, frac | (1 << 52))
    bit_pos = torch.where(is_sub, torch.zeros_like(exp_raw), exp_raw - 1)
    q = torch.div(bit_pos, _LIMB_BITS, rounding_mode="floor")
    r = bit_pos - _LIMB_BITS * q
    w0 = m_int & _LIMB_MASK
    w1 = m_int >> _LIMB_BITS
    t0 = w0 << r
    l0 = t0 & _LIMB_MASK
    t1 = (w1 << r) + (t0 >> _LIMB_BITS)
    l1 = t1 & _LIMB_MASK
    l2 = t1 >> _LIMB_BITS
    sgn = torch.where(sign_neg, torch.full_like(m_int, -1), torch.ones_like(m_int))
    return q, l0 * sgn, l1 * sgn, l2 * sgn


def _carry_tile_kogge_stone(tile_acc: Tensor, carry_in: Tensor) -> tuple[Tensor, Tensor]:
    """Exact vectorized 4-step Kogge-Stone carry/borrow normalization on a 15-limb radix-2^30 tile."""
    z1 = torch.zeros_like(carry_in).unsqueeze(-1)
    f1 = torch.zeros_like(carry_in, dtype=torch.bool).unsqueeze(-1)
    x = tile_acc.clone()
    x[..., 0] = x[..., 0] + carry_in
    carry_out = torch.zeros_like(carry_in)
    c = x >> _LIMB_BITS
    carry_out = carry_out + c[..., -1]
    x = (x & _LIMB_MASK) + torch.cat((z1, c[..., :-1]), dim=-1)
    c_final = x >> _LIMB_BITS
    carry_out = carry_out + c_final[..., -1]
    r = x & _LIMB_MASK
    c_in = torch.cat((z1, c_final[..., :-1]), dim=-1)

    s_p = r + c_in.clamp_min(0)
    g_p, p_p = s_p > _LIMB_MASK, s_p == _LIMB_MASK
    for step in (1, 2, 4, 8):
        g_p = torch.cat((g_p[..., :step], g_p[..., step:] | (p_p[..., step:] & g_p[..., :-step])), dim=-1)
        p_p = torch.cat((p_p[..., :step], p_p[..., step:] & p_p[..., :-step]), dim=-1)
    carry_out = carry_out + g_p[..., -1].to(dtype=torch.int64)
    r1 = (s_p + torch.cat((f1, g_p[..., :-1]), dim=-1).to(dtype=torch.int64)) & _LIMB_MASK

    s_n = r1 - (-c_in).clamp_min(0)
    b_n, p_n = s_n < 0, s_n == 0
    for step in (1, 2, 4, 8):
        b_n = torch.cat((b_n[..., :step], b_n[..., step:] | (p_n[..., step:] & b_n[..., :-step])), dim=-1)
        p_n = torch.cat((p_n[..., :step], p_n[..., step:] & p_n[..., :-step]), dim=-1)
    carry_out = carry_out - b_n[..., -1].to(dtype=torch.int64)
    r2 = (s_n - torch.cat((f1, b_n[..., :-1]), dim=-1).to(dtype=torch.int64)) & _LIMB_MASK
    return r2, carry_out


def _update_top_win_rne(
    win: Tensor,
    msb: Tensor,
    below_nz: Tensor,
    prev_tail: Tensor,
    prev_below: Tensor,
    limbs: Tensor,
    base_k: int,
    loc_idx: Tensor,
    buf_idx: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Update MSB-first top-7 limb window + exact ``below_nz`` sticky bit for 0-ULP IEEE-754 RNE."""
    nz = limbs != 0
    has_t = nz.any(dim=-1)
    loc = torch.where(nz, loc_idx, torch.full_like(loc_idx, -1)).amax(dim=-1).clamp_min(0)
    buf = torch.cat((prev_tail, limbs), dim=-1)
    offs = torch.arange(_DIV_LIMBS, device=limbs.device, dtype=torch.long)
    g_idx = ((_DIV_LIMBS - 1) + loc).unsqueeze(-1) - offs.unsqueeze(0)
    cand_win = buf.gather(-1, g_idx)
    buf_below = ((buf != 0) & (buf_idx < loc.unsqueeze(-1))).any(dim=-1)
    new_win = torch.where(has_t.unsqueeze(-1), cand_win, win)
    new_msb = torch.where(has_t, loc + base_k, msb)
    new_below = torch.where(has_t, prev_below | buf_below, below_nz)
    next_tail = limbs[..., -(_DIV_LIMBS - 1) :]
    next_prev_below = prev_below | (buf[..., :_TILE_LIMBS] != 0).any(dim=-1)
    return new_win, new_msb, new_below, next_tail, next_prev_below


def _kulisch_div_exact_rne_f64(
    win: Tensor,
    msb: Tensor,
    below_nz: Tensor,
    is_neg: Tensor,
    denom: Tensor,
) -> Tensor:
    """Bit-exact 0-ULP IEEE-754 binary64 round-to-nearest-even division of top-7 Kulisch limbs by ``denom``."""
    has_nz = msb >= 0
    d_safe = denom.clamp_min(1)
    rem = torch.zeros_like(d_safe)
    q: list[Tensor] = []
    for off in range(_DIV_LIMBS):
        cur = (rem << _LIMB_BITS) + torch.where(has_nz, win[..., off], torch.zeros_like(d_safe))
        q_j = torch.div(cur, d_safe, rounding_mode="floor")
        rem = cur - q_j * d_safe
        q.append(q_j)

    j0 = torch.where(
        q[0] > 0, torch.zeros_like(d_safe), torch.where(q[1] > 0, torch.ones_like(d_safe), torch.full_like(d_safe, 2))
    )
    a0 = torch.where(j0 == 0, q[0], torch.where(j0 == 1, q[1], q[2]))
    a1 = torch.where(j0 == 0, q[1], torch.where(j0 == 1, q[2], q[3]))
    a2 = torch.where(j0 == 0, q[2], torch.where(j0 == 1, q[3], q[4]))
    tail_q_nz = torch.where(
        j0 == 0,
        (q[3] | q[4] | q[5] | q[6]) != 0,
        torch.where(j0 == 1, (q[4] | q[5] | q[6]) != 0, (q[5] | q[6]) != 0),
    )
    tail_nz = tail_q_nz | (rem != 0) | below_nz
    bl0 = torch.floor(torch.log2(a0.clamp_min(1).to(dtype=torch.float64))).to(dtype=torch.int64) + 1
    exp_unb = (msb.clamp_min(0) - j0) * _LIMB_BITS - 1074 + (bl0 - 1)
    is_norm = exp_unb >= -1022
    shift = torch.where(is_norm, bl0 + 7, (bl0 + 7) + (-1022 - exp_unb))
    hi60 = (a0 << _LIMB_BITS) | a1
    one = torch.ones_like(d_safe)

    # Regime 1: 8 <= shift <= 30
    s1 = shift.clamp(1, _LIMB_BITS)
    m1 = (hi60 << (_LIMB_BITS - s1)) | (a2 >> s1)
    rb1 = (a2 >> (s1 - 1)) & 1
    rem1 = (a2 & ((one << (s1 - 1)) - 1)) != 0

    # Regime 2: 31 <= shift <= 60
    s2 = (shift - _LIMB_BITS).clamp(1, _LIMB_BITS)
    m2 = hi60 >> s2
    rb2 = (hi60 >> (s2 - 1)) & 1
    rem2 = ((hi60 & ((one << (s2 - 1)) - 1)) != 0) | (a2 != 0)

    # Regime 3: 61 <= shift <= 90 (tiny subnormals)
    s3 = (shift - 2 * _LIMB_BITS).clamp(1, _LIMB_BITS)
    m3 = a0 >> s3
    rb3 = (a0 >> (s3 - 1)) & 1
    rem3 = ((a0 & ((one << (s3 - 1)) - 1)) != 0) | (a1 != 0) | (a2 != 0)

    in1, in2, in3 = (
        shift <= _LIMB_BITS,
        (shift > _LIMB_BITS) & (shift <= 2 * _LIMB_BITS),
        (shift > 2 * _LIMB_BITS) & (shift <= 3 * _LIMB_BITS),
    )
    z_i = torch.zeros_like(d_safe)
    mant = torch.where(in1, m1, torch.where(in2, m2, torch.where(in3, m3, z_i)))
    rb = torch.where(in1, rb1, torch.where(in2, rb2, torch.where(in3, rb3, z_i)))
    rem_nz = torch.where(in1, rem1, torch.where(in2, rem2, torch.where(in3, rem3, torch.ones_like(tail_nz))))
    sticky = tail_nz | rem_nz
    round_up = (rb == 1) & (sticky | ((mant & 1) == 1))
    mant_rne = mant + round_up.to(dtype=torch.int64)
    exp_sc = torch.where(is_norm, exp_unb - 52, torch.full_like(exp_unb, -1074)).to(dtype=torch.float64)
    sgn_f = torch.where(is_neg, torch.full_like(exp_sc, -1.0), torch.ones_like(exp_sc))
    return torch.where(
        has_nz, _scale_exp2_3way_f64(sgn_f * mant_rne.to(dtype=torch.float64), exp_sc), torch.zeros_like(exp_sc)
    )


def _finalize_tiled_kulisch_rne_f64(tile_accs: list[Tensor], denom: Tensor) -> Tensor:
    """Carry-propagate 5 tiles of 15 radix-2^30 limbs & return exact 0-ULP IEEE-754 RNE quotients."""
    n_groups, dev = int(tile_accs[0].shape[0]), denom.device
    carry = torch.zeros((n_groups,), device=dev, dtype=torch.int64)
    low_nz = torch.zeros((n_groups,), device=dev, dtype=torch.bool)
    p_st = (
        torch.zeros((n_groups, _DIV_LIMBS), device=dev, dtype=torch.int64),
        torch.full((n_groups,), -1, device=dev, dtype=torch.long),
        torch.zeros((n_groups,), device=dev, dtype=torch.bool),
        torch.zeros((n_groups, _DIV_LIMBS - 1), device=dev, dtype=torch.int64),
        torch.zeros((n_groups,), device=dev, dtype=torch.bool),
    )
    n_st = tuple(x.clone() for x in p_st)
    loc_idx = torch.arange(_TILE_LIMBS, device=dev, dtype=torch.long).unsqueeze(0)
    buf_idx = torch.arange(_TILE_LIMBS + _DIV_LIMBS - 1, device=dev, dtype=torch.long).unsqueeze(0)

    for t in range(_NUM_TILES):
        lo = t * _TILE_LIMBS
        limbs, carry = _carry_tile_kogge_stone(tile_accs[t], carry)
        p_st = _update_top_win_rne(*p_st, limbs, lo, loc_idx, buf_idx)
        nz_l = limbs != 0
        cum_nz = nz_l.to(dtype=torch.long).cumsum(dim=-1)
        after_first = low_nz.unsqueeze(-1) | ((cum_nz - nz_l.to(dtype=torch.long)) > 0)
        neg_l = torch.where(
            after_first, _LIMB_MASK - limbs, torch.where(nz_l, _LIMB_BASE - limbs, torch.zeros_like(limbs))
        )
        low_nz = low_nz | nz_l.any(dim=-1)
        n_st = _update_top_win_rne(*n_st, neg_l, lo, loc_idx, buf_idx)

    top_k, is_neg = _NUM_TILES * _TILE_LIMBS, carry < 0
    p_top = carry.clamp_min(0)
    n_top = torch.where(is_neg, -carry - low_nz.to(dtype=torch.int64), torch.zeros_like(carry))
    p_nz, n_nz = p_top > 0, n_top > 0
    p_win = torch.where(p_nz.unsqueeze(-1), torch.cat((p_top.unsqueeze(-1), p_st[3].flip(-1)), dim=-1), p_st[0])
    p_msb = torch.where(p_nz, torch.full_like(p_st[1], top_k), p_st[1])
    p_blw = torch.where(p_nz, p_st[4], p_st[2])
    n_win = torch.where(n_nz.unsqueeze(-1), torch.cat((n_top.unsqueeze(-1), n_st[3].flip(-1)), dim=-1), n_st[0])
    n_msb = torch.where(n_nz, torch.full_like(n_st[1], top_k), n_st[1])
    n_blw = torch.where(n_nz, n_st[4], n_st[2])
    win = torch.where(is_neg.unsqueeze(-1), n_win, p_win)
    msb = torch.where(is_neg, n_msb, p_msb)
    below = torch.where(is_neg, n_blw, p_blw)
    return _kulisch_div_exact_rne_f64(win, msb, below, is_neg, denom)


def _scatter_weighted_tile_acc(
    tile_accs: list[Tensor],
    g_base_1d: Tensor,
    q_1d: Tensor,
    l0_1d: Tensor,
    l1_1d: Tensor,
    l2_1d: Tensor,
    w_1d: Tensor | None,
) -> None:
    """Scatter-accumulate (optionally int64-weighted) 3-limb values into 5 tile accumulators (zero blowup!)."""
    z_q, z_v = torch.zeros_like(q_1d), torch.zeros_like(l0_1d)

    def _add_pair(qi: Tensor, vi: Tensor) -> None:
        for t in range(_NUM_TILES):
            lo = t * _TILE_LIMBS
            in_t = (qi >= lo) & (qi < lo + _TILE_LIMBS)
            tile_accs[t].view(-1).scatter_add_(
                0, g_base_1d + torch.where(in_t, qi - lo, z_q), torch.where(in_t, vi, z_v)
            )

    if w_1d is None:
        for off, lv in ((0, l0_1d), (1, l1_1d), (2, l2_1d)):
            _add_pair(q_1d + off, lv)
        return
    w_lo, w_hi = w_1d & _LIMB_MASK, w_1d >> _LIMB_BITS
    for w_off, wl in ((0, w_lo), (1, w_hi)):
        for l_off, lv in ((0, l0_1d), (1, l1_1d), (2, l2_1d)):
            prod = wl * lv
            p_hi = prod >> _LIMB_BITS
            _add_pair(q_1d + (w_off + l_off), prod - (p_hi << _LIMB_BITS))
            _add_pair(q_1d + (w_off + l_off + 1), p_hi)


def _tree_lcm_device(d_item: Tensor) -> tuple[Tensor, Tensor]:
    """Zero-sync O(log M) exact integer LCM tree over ``d_item`` via ``torch.gcd`` (FakeCUDA-pure)."""
    lcm_cur = d_item.clamp_min(1)
    lcm_ok = torch.ones((), device=d_item.device, dtype=torch.bool)
    while int(lcm_cur.numel()) > 1:
        half = int(lcm_cur.numel()) // 2
        a = lcm_cur[:half]
        b = lcm_cur[half : 2 * half]
        g = torch.gcd(a, b).clamp_min(1)
        q = torch.div(a, g, rounding_mode="floor")
        ov = (q > (_MAX_DENOM // b.clamp_min(1))).any()
        lcm_ok = lcm_ok & (~ov)
        nxt = torch.where(ov, torch.ones_like(q), q * b)
        lcm_cur = torch.cat((nxt, lcm_cur[2 * half :]), dim=0) if (int(lcm_cur.numel()) % 2 == 1) else nxt
    return lcm_cur[0], lcm_ok


def _exact_lcm_boot_eval_f64(
    v_ord: Tensor,
    sp_gid: Tensor,
    m_item: Tensor,
    k_draw: Tensor,
    denom_tot: Tensor,
) -> Tensor:
    """Chunk-streamed O(1)-memory exact-LCM 75-limb Kulisch + 0-ULP RNE bootstrap replicate evaluation (R12-09/10!)."""
    b_sz, n_items = int(k_draw.shape[0]), int(v_ord.numel())
    dev = v_ord.device
    tile_accs = [torch.zeros((b_sz, _TILE_LIMBS), device=dev, dtype=torch.int64) for _ in range(_NUM_TILES)]
    row_base = (torch.arange(b_sz, device=dev, dtype=torch.long) * _TILE_LIMBS).unsqueeze(1)
    r_step = max(1, min(n_items, _ROW_CHUNK // max(1, b_sz)))
    for i0 in range(0, n_items, r_step):
        i1 = min(n_items, i0 + r_step)
        v_sl = v_ord[i0:i1]
        sp_sl = sp_gid[i0:i1]
        m_sl = m_item[i0:i1]
        q_sl, l0_sl, l1_sl, l2_sl = _kulisch_extract_3limbs(v_sl)
        w_sl = (k_draw.index_select(1, sp_sl) * m_sl.unsqueeze(0)).reshape(-1)
        g_sl = row_base.expand(b_sz, i1 - i0).reshape(-1)
        _scatter_weighted_tile_acc(
            tile_accs,
            g_sl,
            q_sl.unsqueeze(0).expand(b_sz, i1 - i0).reshape(-1),
            l0_sl.unsqueeze(0).expand(b_sz, i1 - i0).reshape(-1),
            l1_sl.unsqueeze(0).expand(b_sz, i1 - i0).reshape(-1),
            l2_sl.unsqueeze(0).expand(b_sz, i1 - i0).reshape(-1),
            w_sl,
        )
    return _finalize_tiled_kulisch_rne_f64(tile_accs, denom_tot.expand(b_sz))


@torch.no_grad()
def stratified_cluster_means_device_v80(
    values: Tensor,
    strata_ids: Tensor,
    cluster_ids: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-device ``O(M)`` chunk-streamed 0-ULP RNE Kulisch cluster means (bounded <4 MB Kulisch workspace!)."""
    if values.ndim != 1 or strata_ids.ndim != 1 or cluster_ids.ndim != 1:
        raise ValueError("values, strata_ids, and cluster_ids must be 1D tensors")
    n_items = int(values.numel())
    if n_items == 0 or int(strata_ids.numel()) != n_items or int(cluster_ids.numel()) != n_items:
        raise ValueError("values, strata_ids, and cluster_ids must be non-empty 1D tensors of identical length")
    if strata_ids.dtype not in _INT_DTYPES or cluster_ids.dtype not in _INT_DTYPES:
        raise ValueError(
            f"strata_ids ({strata_ids.dtype}) and cluster_ids ({cluster_ids.dtype}) must have integer dtype"
        )
    dev = values.device
    v64 = values.detach().to(dtype=torch.float64)
    s64 = strata_ids.detach().to(device=dev, dtype=torch.long)
    c64 = cluster_ids.detach().to(device=dev, dtype=torch.long)

    perm1 = torch.argsort(c64, stable=True)
    perm2 = torch.argsort(s64.index_select(0, perm1), stable=True)
    perm = perm1.index_select(0, perm2)
    s_ord = s64.index_select(0, perm)
    c_ord = c64.index_select(0, perm)
    v_ord = v64.index_select(0, perm)
    new_sp = torch.ones((n_items,), device=dev, dtype=torch.bool)
    if n_items > 1:
        new_sp[1:] = (s_ord[1:] != s_ord[:-1]) | (c_ord[1:] != c_ord[:-1])
    sp_gid = torch.cumsum(new_sp.to(dtype=torch.long), dim=0) - 1

    # Stream in chunks of <= 2048 items with 600-byte 75-limb carry-over for straddling boundary clusters (R12-10!)
    group_means = torch.zeros((n_items,), device=dev, dtype=torch.float64)
    carry_tiles = [torch.zeros((_TILE_LIMBS,), device=dev, dtype=torch.int64) for _ in range(_NUM_TILES)]
    carry_cnt = torch.zeros((), device=dev, dtype=torch.int64)
    carry_bad = torch.zeros((), device=dev, dtype=torch.float64)
    carry_gid = torch.full((), -1, device=dev, dtype=torch.long)

    for i0 in range(0, n_items, _ROW_CHUNK):
        i1 = min(n_items, i0 + _ROW_CHUNK)
        ck = i1 - i0
        v_sl = v_ord[i0:i1]
        sp_sl = sp_gid[i0:i1]
        g_start = sp_sl[0]
        loc_gid = sp_sl - g_start
        v_fin = torch.isfinite(v_sl)
        v_safe = torch.where(v_fin, v_sl, torch.zeros_like(v_sl))
        q_sl, l0_sl, l1_sl, l2_sl = _kulisch_extract_3limbs(v_safe)
        tile_accs = [torch.zeros((ck, _TILE_LIMBS), device=dev, dtype=torch.int64) for _ in range(_NUM_TILES)]
        _scatter_weighted_tile_acc(tile_accs, loc_gid * _TILE_LIMBS, q_sl, l0_sl, l1_sl, l2_sl, None)
        loc_cnt = torch.zeros((ck,), device=dev, dtype=torch.int64).scatter_add_(
            0, loc_gid, torch.ones((ck,), device=dev, dtype=torch.int64)
        )
        loc_bad = torch.zeros((ck,), device=dev, dtype=torch.float64).scatter_add_(
            0, loc_gid, torch.where(v_fin, torch.zeros_like(v_sl), v_sl)
        )
        cont = g_start == carry_gid
        for t in range(_NUM_TILES):
            tile_accs[t][0] = tile_accs[t][0] + torch.where(cont, carry_tiles[t], torch.zeros_like(carry_tiles[t]))
        loc_cnt[0] = loc_cnt[0] + torch.where(cont, carry_cnt, torch.zeros_like(carry_cnt))
        loc_bad[0] = loc_bad[0] + torch.where(cont, carry_bad, torch.zeros_like(carry_bad))

        last_idx = loc_gid[-1:].clamp(0, ck - 1)
        carry_tiles = [tile_accs[t].index_select(0, last_idx).squeeze(0).clone() for t in range(_NUM_TILES)]
        carry_cnt = loc_cnt.gather(0, last_idx).squeeze(0).clone()
        carry_bad = loc_bad.gather(0, last_idx).squeeze(0).clone()
        carry_gid = sp_sl[-1].clone()

        loc_means = _finalize_tiled_kulisch_rne_f64(tile_accs, loc_cnt) + loc_bad
        group_means.scatter_(0, sp_sl, loc_means.gather(0, loc_gid))

    means_ord = group_means.gather(0, sp_gid)
    means = torch.empty_like(means_ord).scatter_(0, perm, means_ord)
    is_first = torch.empty_like(new_sp).scatter_(0, perm, new_sp)
    return means, s64, is_first


@torch.no_grad()
def _stratified_cluster_bootstrap_device_v80(
    values: Tensor,
    strata_ids: Tensor,
    cluster_ids: Tensor,
    *,
    n_boot: int,
    alpha: float,
    seed: int,
    chunk_boot: int,
) -> dict[str, Tensor]:
    """100% static-shape, zero-sync, ``O(M)`` exact-LCM 75-limb Kulisch bootstrap kernel (FakeCUDA-pure, R12-09/10!)."""
    n_items = int(values.numel())
    dev = values.device
    v64 = values.detach().to(dtype=torch.float64)
    all_fin = torch.isfinite(v64).all()
    v_clean = torch.where(torch.isfinite(v64), v64, torch.zeros_like(v64))
    s64 = strata_ids.detach().to(device=dev, dtype=torch.long)
    c64 = cluster_ids.detach().to(device=dev, dtype=torch.long)

    perm1 = torch.argsort(c64, stable=True)
    perm2 = torch.argsort(s64.index_select(0, perm1), stable=True)
    perm = perm1.index_select(0, perm2)
    s_ord = s64.index_select(0, perm)
    c_ord = c64.index_select(0, perm)
    v_ord = v_clean.index_select(0, perm)
    new_sp = torch.ones((n_items,), device=dev, dtype=torch.bool)
    new_s = torch.ones((n_items,), device=dev, dtype=torch.bool)
    if n_items > 1:
        diff_s = s_ord[1:] != s_ord[:-1]
        new_s[1:] = diff_s
        new_sp[1:] = diff_s | (c_ord[1:] != c_ord[:-1])
    sp_gid = torch.cumsum(new_sp.to(dtype=torch.long), dim=0) - 1
    s_gid = torch.cumsum(new_s.to(dtype=torch.long), dim=0) - 1

    c_cnts = torch.zeros((n_items,), device=dev, dtype=torch.int64).scatter_add_(
        0, sp_gid, torch.ones((n_items,), device=dev, dtype=torch.int64)
    )
    n_clusters_t = new_sp.to(dtype=torch.long).sum()
    n_strata_t = new_s.to(dtype=torch.long).sum()
    slot = torch.where(new_sp, sp_gid, torch.full_like(sp_gid, n_items))
    c_sgid_pad = torch.zeros((n_items + 1,), device=dev, dtype=torch.long).scatter_(0, slot, s_gid)[:n_items]
    c_act_int = torch.zeros((n_items + 1,), device=dev, dtype=torch.int64).scatter_(
        0, slot, new_sp.to(dtype=torch.int64)
    )[:n_items]
    cnt_per_s = torch.zeros((n_items,), device=dev, dtype=torch.int64).scatter_add_(0, c_sgid_pad, c_act_int)
    start_per_s = torch.cumsum(cnt_per_s, dim=0) - cnt_per_s
    slot_start = start_per_s.gather(0, c_sgid_pad)
    slot_cnt = cnt_per_s.gather(0, c_sgid_pad).clamp_min(1)

    item_c_cnt = c_cnts.gather(0, sp_gid).clamp_min(1)
    item_s_cnt = cnt_per_s.gather(0, s_gid).clamp_min(1)
    ov_d = (item_c_cnt > (_MAX_DENOM // item_s_cnt)).any()
    d_item = torch.where(ov_d, torch.ones_like(item_c_cnt), item_c_cnt * item_s_cnt)
    d_lcm_raw, tree_ok = _tree_lcm_device(d_item)
    lcm_ok = (~ov_d) & tree_ok & (d_lcm_raw <= (_MAX_DENOM // n_strata_t.to(dtype=torch.int64).clamp_min(1)))
    d_lcm = torch.where(lcm_ok, d_lcm_raw, torch.ones_like(d_lcm_raw))
    m_item = torch.where(lcm_ok, torch.div(d_lcm, d_item, rounding_mode="floor"), torch.ones_like(d_item))
    denom_tot = torch.where(lcm_ok, n_strata_t.to(dtype=torch.int64) * d_lcm, torch.ones_like(d_lcm))

    point_t = _exact_lcm_boot_eval_f64(v_ord, sp_gid, m_item, c_act_int.unsqueeze(0), denom_tot).squeeze(0)

    use_gen = (dev.type != "cuda") or torch.cuda.is_available()
    gen = torch.Generator(device=dev).manual_seed(int(seed)) if use_gen else None
    boot_chunks: list[Tensor] = []
    max_cur = max(1, min(64, 16_384 // max(1, n_items)))
    done = 0
    while done < n_boot:
        cur = min(int(chunk_boot), max_cur, n_boot - done)
        u = torch.rand((cur, n_items), device=dev, dtype=torch.float64, generator=gen)
        offset = torch.floor(u * slot_cnt.to(dtype=torch.float64).unsqueeze(0)).to(dtype=torch.long)
        offset = torch.minimum(offset, (slot_cnt - 1).unsqueeze(0))
        draw_idx = (slot_start.unsqueeze(0) + offset).clamp(0, n_items - 1)
        k_draw = torch.zeros((cur, n_items), device=dev, dtype=torch.int64).scatter_add_(
            1, draw_idx, c_act_int.unsqueeze(0).expand(cur, n_items)
        )
        boot_chunks.append(_exact_lcm_boot_eval_f64(v_ord, sp_gid, m_item, k_draw, denom_tot))
        done += cur
    boots = torch.cat(boot_chunks, dim=0)
    sorted_b = torch.sort(boots).values
    lo_idx = max(0, min(n_boot - 1, math.floor(float(alpha) * n_boot)))
    hi_idx = max(0, min(n_boot - 1, math.ceil((1.0 - float(alpha)) * n_boot) - 1))
    all_fin = all_fin & torch.isfinite(point_t) & torch.isfinite(sorted_b).all()
    return {
        "point_mean": point_t,
        "lcb_one_sided": sorted_b[lo_idx],
        "ucb_one_sided": sorted_b[hi_idx],
        "n_strata": n_strata_t,
        "n_clusters": n_clusters_t,
        "all_finite": all_fin,
        "lcm_exact": lcm_ok,
    }


def _fraction_stratified_bootstrap_fallback(
    values: Tensor,
    strata_ids: Tensor,
    cluster_ids: Tensor,
    *,
    n_boot: int,
    alpha: float,
    seed: int,
) -> dict[str, Any]:
    """Exact arbitrary-precision Python ``Fraction`` fallback when ``S * lcm(C_s * n_{s,c}) > 2^32`` (R12-09!)."""
    v_cpu = values.detach().to(device="cpu", dtype=torch.float64).tolist()
    s_cpu = strata_ids.detach().to(device="cpu", dtype=torch.long).tolist()
    c_cpu = cluster_ids.detach().to(device="cpu", dtype=torch.long).tolist()
    if any(not math.isfinite(x) for x in v_cpu):
        raise ValueError("values must contain only finite entries")
    by_sc: dict[tuple[int, int], list[Fraction]] = {}
    for vi, si, ci in zip(v_cpu, s_cpu, c_cpu, strict=True):
        by_sc.setdefault((int(si), int(ci)), []).append(Fraction(vi))
    by_s: dict[int, list[Fraction]] = {}
    for (si, _), lst in sorted(by_sc.items()):
        by_s.setdefault(si, []).append(sum(lst, Fraction(0)) / len(lst))
    strata_lists = [by_s[k] for k in sorted(by_s)]
    n_s = len(strata_lists)
    n_c = sum(len(lst) for lst in strata_lists)
    point_f = sum((sum(lst, Fraction(0)) / len(lst) for lst in strata_lists), Fraction(0)) / n_s
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    boots: list[float] = []
    for _ in range(n_boot):
        acc_s = Fraction(0)
        for lst in strata_lists:
            m_c = len(lst)
            idx = torch.randint(0, m_c, (m_c,), generator=gen).tolist()
            acc_s += sum((lst[j] for j in idx), Fraction(0)) / m_c
        boots.append(float(acc_s / n_s))
    boots.sort()
    lo_idx = max(0, min(n_boot - 1, math.floor(float(alpha) * n_boot)))
    hi_idx = max(0, min(n_boot - 1, math.ceil((1.0 - float(alpha)) * n_boot) - 1))
    point_v = float(point_f)
    if not (math.isfinite(point_v) and math.isfinite(boots[lo_idx]) and math.isfinite(boots[hi_idx])):
        raise ValueError("values must contain only finite entries")
    return {
        "point_mean": point_v,
        "lcb_one_sided": boots[lo_idx],
        "ucb_one_sided": boots[hi_idx],
        "n_boot": int(n_boot),
        "n_strata": int(n_s),
        "n_clusters": int(n_c),
        "alpha": float(alpha),
    }


@torch.no_grad()
def gpu_stratified_cluster_bootstrap_v80(
    values: Tensor,
    strata_ids: Tensor,
    *,
    cluster_ids: Tensor | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 202654,
    chunk_boot: int = 1024,
) -> dict[str, Any]:
    """Stratified cluster-level bootstrap preserving problem/factual-group dependence (§10, ``O(M)`` memory)."""
    if values.ndim != 1 or strata_ids.ndim != 1 or int(values.numel()) != int(strata_ids.numel()):
        raise ValueError("values and strata_ids must be 1D tensors of identical length")
    if strata_ids.dtype not in _INT_DTYPES:
        raise ValueError(f"strata_ids must have integer dtype, got {strata_ids.dtype}")
    n_items = int(values.numel())
    if (
        n_items == 0
        or isinstance(n_boot, bool)
        or not isinstance(n_boot, int)
        or n_boot <= 0
        or isinstance(chunk_boot, bool)
        or not isinstance(chunk_boot, int)
        or chunk_boot <= 0
        or not math.isfinite(float(alpha))
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise ValueError("n_items > 0, positive int n_boot/chunk_boot, and 0 < alpha < 1 required")
    dev = values.device
    if cluster_ids is None:
        c_ids = torch.arange(n_items, device=dev, dtype=torch.long)
    else:
        if cluster_ids.ndim != 1 or int(cluster_ids.numel()) != n_items or cluster_ids.dtype not in _INT_DTYPES:
            raise ValueError("cluster_ids must be a 1D integer tensor matching values length")
        c_ids = cluster_ids.detach().to(device=dev, dtype=torch.long)

    dev_out = _stratified_cluster_bootstrap_device_v80(
        values, strata_ids, c_ids, n_boot=n_boot, alpha=alpha, seed=seed, chunk_boot=chunk_boot
    )
    if not bool(dev_out["lcm_exact"].item()):
        return _fraction_stratified_bootstrap_fallback(values, strata_ids, c_ids, n_boot=n_boot, alpha=alpha, seed=seed)
    if not bool(dev_out["all_finite"].item()):
        raise ValueError("values must contain only finite entries")
    return {
        "point_mean": float(dev_out["point_mean"].item()),
        "lcb_one_sided": float(dev_out["lcb_one_sided"].item()),
        "ucb_one_sided": float(dev_out["ucb_one_sided"].item()),
        "n_boot": int(n_boot),
        "n_strata": int(dev_out["n_strata"].item()),
        "n_clusters": int(dev_out["n_clusters"].item()),
        "alpha": float(alpha),
    }
