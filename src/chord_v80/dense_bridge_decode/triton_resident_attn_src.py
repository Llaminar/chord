# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Resident Zero-FP64 Split GQA Attention Kernels (K2a Exact + K2b Closed + K2c L2 Merge, 0/0/0 spills)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "TRITON_K2_RESIDENT_ATTN_SRC",
    "can_use_triton_k2_v80",
]

_TRITON_K2_MOD_CACHE: dict[tuple[str, bool], Any] = {}


def can_use_triton_k2_v80(q_sc: Tensor, *, acc_dtype: torch.dtype, head_dim: int, page_size: int) -> bool:
    """Return True iff the zero-FP64 K2 split resident attention kernels are admissible."""
    if _is_fake_mode_active() or acc_dtype != torch.float32 or head_dim not in (64, 128, 256) or page_size < 1:
        return False
    interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    is_real_cuda = q_sc.is_cuda and (q_sc.device.type == "cuda") and torch.cuda.is_available()
    if not (is_real_cuda or interpret):
        return False
    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401
    except Exception:
        return False
    return True


TRITON_K2_RESIDENT_ATTN_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _is_fin(x):
    return (x == x) & (tl.abs(x) != float("inf"))


@triton.jit
def _safe_exp_sub(a, b, act):
    """Overflow/NaN-safe exp(min(a - b, 0)) for FP32 inputs."""
    zero, one = tl.full((), 0.0, dtype=tl.float32), tl.full((), 1.0, dtype=tl.float32)
    fin = act & _is_fin(a) & _is_fin(b)
    a_f, b_f = tl.where(fin, a, zero), tl.where(fin, b, zero)
    near = fin & (a_f <= b_f) & ((a_f - b_f) >= -88.0)
    a_n, b_n = tl.where(near, a_f, zero), tl.where(near, b_f, zero)
    return tl.where(near, tl.exp(tl.minimum(a_n - b_n, zero)), tl.where(fin & (a_f > b_f), one, zero))


@triton.jit
def _mask_row_f32(cond_1d, x_2d):
    m = tl.where(cond_1d, -1, 0).to(tl.int32)
    return (x_2d.to(tl.int32, bitcast=True) & m[:, None]).to(tl.float32, bitcast=True)


@triton.jit
def _merge_partial_row(has_a, m_a, z_a, o_a, has_b, m_b, z_b, o_b):
    """Canonical FP32 convex-normalized partial merge (symmetric, bit-identical across N_SHARDS=1/16/32)."""
    zero, one = tl.full((), 0.0, dtype=tl.float32), tl.full((), 1.0, dtype=tl.float32)
    both, only_b = has_a & has_b, (~has_a) & has_b
    m_new = tl.where(both, tl.maximum(m_a, m_b), tl.where(only_b, m_b, m_a))
    fin_m = both & _is_fin(m_new)
    a_fin, b_fin = _safe_exp_sub(m_a, m_new, fin_m), _safe_exp_sub(m_b, m_new, fin_m)
    a_sc = tl.where(both, tl.where(fin_m, a_fin, tl.where(m_a == m_new, one, zero)), tl.where(has_a, one, zero))
    b_sc = tl.where(both, tl.where(fin_m, b_fin, tl.where(m_b == m_new, one, zero)), tl.where(only_b, one, zero))
    wa_n = tl.where(has_a & (a_sc > zero), a_sc * z_a, zero)
    wb_n = tl.where(has_b & (b_sc > zero), b_sc * z_b, zero)
    z_out = wa_n + wb_n
    z_pos = z_out > zero
    z_den = tl.where(z_pos, z_out, one)
    wa, wb = tl.where(z_pos, wa_n / z_den, zero), tl.where(z_pos, wb_n / z_den, zero)
    wa_m = tl.where(has_a & (wa > zero), wa, zero)
    wb_m = tl.where(has_b & (wb > zero), wb, zero)
    o_out = wa_m[:, None] * _mask_row_f32(wa_m > zero, o_a) + wb_m[:, None] * _mask_row_f32(wb_m > zero, o_b)
    return has_a | has_b, m_new, z_out, o_out


@triton.jit
def _dot_k2(a, b, USE_TC_LOWP: tl.constexpr):
    if USE_TC_LOWP:
        return tl.dot(a, b, out_dtype=tl.float32)
    return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")


@triton.jit
def _dot_aff(a, b, USE_TC_AFF: tl.constexpr):
    if USE_TC_AFF:
        return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
    return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")


@triton.jit
def _accum_exact_block_dv(
    has_p, m_p, z_p, o_p, Q_SC_ptr, K_ptr, V_ptr, bh_q_off_m, row_ok, bhkv_kv_base,
    kp_s, in_k, valid_mk, dv_ar, cal_shift, D_HEAD,
    BLOCK_DK: tl.constexpr, USE_TC_LOWP: tl.constexpr,
):
    """Exact online-softmax block into convex-normalized [16, BLOCK_DV] (native BF16/FP16 TC)."""
    zero, one = tl.full((), 0.0, dtype=tl.float32), tl.full((), 1.0, dtype=tl.float32)
    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    sc = tl.zeros((16, 16), dtype=tl.float32)
    dk_ar, k0 = tl.arange(0, BLOCK_DK).to(tl.int64), tl.full((), 0, dtype=tl.int64)
    while k0 < D_HEAD:
        k_c = k0 + dk_ar
        q_sl = tl.load(Q_SC_ptr + bh_q_off_m[:, None] * D_HEAD + k_c[None, :], mask=row_ok[:, None], other=0.0)
        k_sl = tl.load(K_ptr + bhkv_kv_base + kp_s[:, None] * D_HEAD + k_c[None, :], mask=in_k[:, None], other=0.0)
        sc = sc + _dot_k2(q_sl, tl.trans(k_sl), USE_TC_LOWP)
        k0 = k0 + BLOCK_DK
    sc_m = tl.where(valid_mk, sc, ninf)
    has_b = tl.sum(tl.where(valid_mk, 1, 0), axis=1) > 0
    raw_m = tl.where(has_b, tl.max(sc_m, axis=1), zero)
    mb_fin = has_b & _is_fin(raw_m)
    p_fin = _safe_exp_sub(sc, raw_m[:, None], valid_mk & mb_fin[:, None])
    p_w = tl.where(valid_mk, tl.where(mb_fin[:, None], p_fin, tl.where(sc == raw_m[:, None], one, zero)), zero)
    z_b = tl.sum(p_w, axis=1)
    p_n = tl.where(valid_mk & (z_b[:, None] > zero), p_w / tl.where(z_b > zero, z_b, one)[:, None], zero)
    v_sl = tl.load(V_ptr + bhkv_kv_base + kp_s[:, None] * D_HEAD + dv_ar[None, :], mask=in_k[:, None], other=0.0)
    v_fin = _is_fin(v_sl.to(tl.float32))
    p_in = p_n.to(v_sl.dtype) if USE_TC_LOWP else p_n
    v_in = tl.where(v_fin, v_sl, tl.zeros_like(v_sl)) if USE_TC_LOWP else tl.where(v_fin, v_sl.to(tl.float32), zero)
    o_b = tl.where(has_b, one, zero)[:, None] * _dot_k2(p_in, v_in, USE_TC_LOWP)
    if tl.sum(tl.where(~v_fin, 1, 0)) > 0:
        v_f = v_sl.to(tl.float32)
        p_pos = tl.where(valid_mk & (p_n > zero), one, zero)
        tag_pi = tl.where(v_f == float("inf"), one, zero)
        tag_inf = tl.where(v_f == -float("inf"), tl.full((), 32.0, dtype=tl.float32), tag_pi)
        tag_v = tl.where(v_f != v_f, tl.full((), 1024.0, dtype=tl.float32), tag_inf)
        p_t = p_pos.to(v_sl.dtype) if USE_TC_LOWP else p_pos
        t_v = tag_v.to(v_sl.dtype) if USE_TC_LOWP else tag_v
        enc_i = _dot_k2(p_t, t_v, USE_TC_LOWP).to(tl.int32)
        h_pi, h_ni, h_nan = (enc_i & 31) > 0, ((enc_i >> 5) & 31) > 0, (enc_i >> 10) > 0
        o_b = tl.where(
            h_nan | (h_pi & h_ni), float("nan"),
            tl.where(h_pi, float("inf"), tl.where(h_ni, -float("inf"), o_b)),
        )
    m_b = tl.where(has_b, raw_m + cal_shift, zero)
    return _merge_partial_row(has_p, m_p, z_p, o_p, has_b, m_b, z_b, o_b)


@triton.jit
def _ld_part_l2(PV, PM, PZ, PY, sb, m_ar, dv_loc, row_ok, BLOCK_DV: tl.constexpr):
    yp_p = PY + (sb + m_ar)[:, None] * BLOCK_DV + dv_loc[None, :]
    hp = tl.load(PV + sb + m_ar, mask=row_ok, other=0) != 0
    mp = tl.load(PM + sb + m_ar, mask=row_ok, other=-float("inf"))
    zp = tl.load(PZ + sb + m_ar, mask=row_ok, other=0.0)
    yp = tl.load(yp_p, mask=row_ok[:, None], other=0.0)
    return hp, mp, zp, yp


@triton.jit
def _st_part_l2(PV, PM, PZ, PY, sb, m_ar, dv_loc, row_ok, hp, mp, zp, yp, BLOCK_DV: tl.constexpr):
    yp_p = PY + (sb + m_ar)[:, None] * BLOCK_DV + dv_loc[None, :]
    tl.store(PV + sb + m_ar, tl.where(hp, 1, 0).to(tl.int32), mask=row_ok)
    tl.store(PM + sb + m_ar, mp, mask=row_ok)
    tl.store(PZ + sb + m_ar, zp, mask=row_ok)
    tl.store(yp_p, yp, mask=row_ok[:, None])


@triton.jit
def _triton_k2_exact_partial_kernel(
    Q_SC_ptr, K_ptr, V_ptr, Q_POS_ptr, ROW_LENS_ptr, PHI_ptr, HEAD_BOPEN_ptr, OP_ptr, OV_ptr,
    PART_M_ptr, PART_Z_ptr, PART_Y_ptr, PART_V_ptr,
    H_q, H_kv, G_rep, Q_len, N_m_tiles, Max_T, Sink_len, Page_sz, B_OPEN_LEN, D_HEAD,
    BLOCK_DK: tl.constexpr, BLOCK_DV: tl.constexpr, N_SHARDS: tl.constexpr, USE_TC_LOWP: tl.constexpr,
):
    """K2a: Exact sink + opened remote pages + local window into 32 canonical L2 partials (low regs, 0 spills)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    tile_id, shard_id = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    dv_slab = tl.program_id(2).to(tl.int64)
    n_dv_slabs = (z64 + D_HEAD) // BLOCK_DV
    ctr_id = tile_id * n_dv_slabs + dv_slab

    n_mt64, h_kv64, g_rep64, q_len64 = z64 + N_m_tiles, z64 + H_kv, z64 + G_rep, z64 + Q_len
    bhkv_idx, m_tile = tile_id // n_mt64, tile_id % n_mt64
    b_idx, hkv_idx = bhkv_idx // h_kv64, bhkv_idx % h_kv64

    m_ar, dv_loc = tl.arange(0, 16).to(tl.int64), tl.arange(0, BLOCK_DV).to(tl.int64)
    dv_ar = dv_slab * BLOCK_DV + dv_loc
    m_glob = m_tile * 16 + m_ar
    row_ok = m_glob < (g_rep64 * q_len64)
    m_safe = tl.where(row_ok, m_glob, z64)
    hq_rel, qi = m_safe // q_len64, m_safe % q_len64
    hq_idx_m = hkv_idx * g_rep64 + hq_rel
    bh_q_off_m = (b_idx * (z64 + H_q) + hq_idx_m) * q_len64 + qi

    q_pos_raw = tl.load(Q_POS_ptr + b_idx * q_len64 + qi, mask=row_ok, other=-1).to(tl.int64)
    row_tlen = tl.minimum(tl.maximum(tl.load(ROW_LENS_ptr + b_idx).to(tl.int64), z64), z64 + Max_T)
    q_active = row_ok & (q_pos_raw >= 0) & (q_pos_raw < row_tlen)
    q_pos_m = tl.maximum(q_pos_raw, z64)
    p_hi_m = tl.load(PHI_ptr + b_idx * q_len64 + qi, mask=row_ok, other=0).to(tl.int64)
    b_op_r = tl.load(HEAD_BOPEN_ptr + hq_idx_m, mask=row_ok, other=0).to(tl.int32)
    b_op_m = tl.minimum(tl.maximum(b_op_r, 0), B_OPEN_LEN)
    sink64, page64 = z64 + Sink_len, z64 + Page_sz
    win_start_m = tl.where(p_hi_m > 0, sink64 + p_hi_m * page64, tl.minimum(row_tlen, sink64))
    max_pages = tl.maximum(z64 + Max_T - sink64, z64) // page64
    bhkv_kv_base = bhkv_idx * (z64 + Max_T) * D_HEAD
    z_cal, p_ar = tl.zeros((16,), dtype=tl.float32), tl.arange(0, 16).to(tl.int64)
    big_i32 = 1073741824

    n_sub: tl.constexpr = 32 // N_SHARDS
    sub = tl.full((), 0, dtype=tl.int32)
    while sub < n_sub:
        p_idx = shard_id.to(tl.int32) * n_sub + sub
        has_p = tl.zeros((16,), dtype=tl.int1)
        m_p = tl.full((16,), -float("inf"), dtype=tl.float32)
        z_p, y_p = tl.zeros((16,), dtype=tl.float32), tl.zeros((16, BLOCK_DV), dtype=tl.float32)

        # 1. Exact sink tiles where (t_tile & 31) == p_idx
        for t_tile in range(p_idx, (Sink_len + 15) // 16, 32):
            kp = (z64 + t_tile) * 16 + p_ar
            in_s = (kp >= 0) & (kp < sink64) & (kp < row_tlen)
            kp_s = tl.where(in_s, kp, z64)
            valid_mk = q_active[:, None] & in_s[None, :] & (kp[None, :] <= q_pos_m[:, None])
            has_p, m_p, z_p, y_p = _accum_exact_block_dv(
                has_p, m_p, z_p, y_p, Q_SC_ptr, K_ptr, V_ptr, bh_q_off_m, q_active, bhkv_kv_base,
                kp_s, in_s, valid_mk, dv_ar, z_cal, D_HEAD, BLOCK_DK, USE_TC_LOWP,
            )

        # 2. Opened remote pages: flat 16-way k-merge
        if B_OPEN_LEN > 0:
            op_ptr = tl.zeros((16,), dtype=tl.int32)
            in_b0 = q_active & (op_ptr < b_op_m)
            idx_0 = bh_q_off_m * B_OPEN_LEN
            ov0 = in_b0 & (tl.load(OV_ptr + idx_0, mask=in_b0, other=0) != 0)
            op0 = tl.load(OP_ptr + idx_0, mask=ov0, other=-1).to(tl.int64)
            cur_p = tl.where(in_b0, tl.where(ov0 & (op0 >= 0) & (op0 < max_pages), op0.to(tl.int32), -1), big_i32)
            min_p = tl.min(cur_p, axis=0)
            while min_p < big_i32:
                mem_m = q_active & (cur_p == min_p)
                if (min_p >= 0) & ((min_p & 31) == p_idx):
                    p_off = z64
                    while p_off < page64:
                        kp = sink64 + min_p.to(tl.int64) * page64 + p_off + p_ar
                        in_t = (kp >= 0) & ((p_off + p_ar) < page64) & (kp < row_tlen)
                        kp_s = tl.where(in_t, kp, z64)
                        valid_mk = mem_m[:, None] & in_t[None, :] & (kp[None, :] <= q_pos_m[:, None])
                        has_p, m_p, z_p, y_p = _accum_exact_block_dv(
                            has_p, m_p, z_p, y_p, Q_SC_ptr, K_ptr, V_ptr, bh_q_off_m, q_active, bhkv_kv_base,
                            kp_s, in_t, valid_mk, dv_ar, z_cal, D_HEAD, BLOCK_DK, USE_TC_LOWP,
                        )
                        p_off += 16
                op_ptr = tl.where(mem_m, op_ptr + 1, op_ptr)
                in_b = mem_m & (op_ptr < b_op_m)
                idx_n = bh_q_off_m * B_OPEN_LEN + op_ptr.to(tl.int64)
                ov_n = in_b & (tl.load(OV_ptr + idx_n, mask=in_b, other=0) != 0)
                op_n = tl.load(OP_ptr + idx_n, mask=ov_n, other=-1).to(tl.int64)
                op_ok_n = ov_n & (op_n >= 0) & (op_n < max_pages)
                nxt_p = tl.where(in_b, tl.where(op_ok_n, op_n.to(tl.int32), -1), big_i32)
                cur_p = tl.where(mem_m, nxt_p, cur_p)
                min_p = tl.min(cur_p, axis=0)

        # 3. Local + remainder tail pages where (pg & 31) == p_idx
        loc_p_start_m = tl.where(p_hi_m > 0, p_hi_m, z64)
        loc_p_end_m = tl.maximum(q_pos_m - sink64, z64 - 1) // page64
        has_loc_m = q_active & (q_pos_m >= sink64) & (loc_p_end_m >= loc_p_start_m)
        if tl.sum(tl.where(has_loc_m, 1, 0), axis=0) > 0:
            pg_lo = tl.min(tl.where(has_loc_m, loc_p_start_m, z64 + big_i32), axis=0)
            pg_hi = tl.max(tl.where(has_loc_m, loc_p_end_m, z64 - 1), axis=0)
            pg = pg_lo + ((p_idx - (pg_lo & 31)) & 31)
            while pg <= pg_hi:
                p_off = z64
                while p_off < page64:
                    kp = sink64 + pg * page64 + p_off + p_ar
                    in_t = (kp >= 0) & ((p_off + p_ar) < page64) & (kp < row_tlen)
                    kp_s = tl.where(in_t, kp, z64)
                    valid_mk = (
                        has_loc_m[:, None] & in_t[None, :]
                        & (kp[None, :] >= win_start_m[:, None]) & (kp[None, :] <= q_pos_m[:, None])
                    )
                    has_p, m_p, z_p, y_p = _accum_exact_block_dv(
                        has_p, m_p, z_p, y_p, Q_SC_ptr, K_ptr, V_ptr, bh_q_off_m, q_active, bhkv_kv_base,
                        kp_s, in_t, valid_mk, dv_ar, z_cal, D_HEAD, BLOCK_DK, USE_TC_LOWP,
                    )
                    p_off += 16
                pg += 32

        sb = (ctr_id * 32 + p_idx.to(tl.int64)) * 16
        PV, PM, PZ, PY = PART_V_ptr, PART_M_ptr, PART_Z_ptr, PART_Y_ptr
        _st_part_l2(PV, PM, PZ, PY, sb, m_ar, dv_loc, row_ok, has_p, m_p, z_p, y_p, BLOCK_DV)
        sub += 1


@triton.jit
def _triton_k2_closed_partial_kernel(
    Q_SC_ptr, K_ptr, V_ptr, Q_POS_ptr, ROW_LENS_ptr, PHI_ptr,
    CN_ptr, CV_ptr, CLO_ptr, CW_ptr, CBX_ptr, CAL_ptr,
    CNT_ptr, VSUM_ptr, KMEAN_ptr, NODE_START_ptr, C_HI_ptr,
    PART_M_ptr, PART_Z_ptr, PART_Y_ptr, PART_V_ptr,
    H_q, H_kv, G_rep, Q_len, N_m_tiles, Max_T, N_nodes, N_hi_slots, Cross_start_off,
    Sink_len, Page_sz, F_CLOSED_LEN, D_HEAD,
    BLOCK_DK: tl.constexpr, BLOCK_DV: tl.constexpr, N_SHARDS: tl.constexpr,
    HAS_CAL: tl.constexpr, USE_TC_LOWP: tl.constexpr, USE_TC_AFF: tl.constexpr,
):
    """K2b: Closed dyadic cells merged into the 32 canonical L2 partials (wide BLOCK_DV, low regs, 0 spills)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    zero, one = tl.full((), 0.0, dtype=tl.float32), tl.full((), 1.0, dtype=tl.float32)
    tile_id, shard_id = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    dv_slab = tl.program_id(2).to(tl.int64)
    n_dv_slabs = (z64 + D_HEAD) // BLOCK_DV
    ctr_id = tile_id * n_dv_slabs + dv_slab

    n_mt64, h_kv64, g_rep64, q_len64 = z64 + N_m_tiles, z64 + H_kv, z64 + G_rep, z64 + Q_len
    bhkv_idx, m_tile = tile_id // n_mt64, tile_id % n_mt64
    b_idx, hkv_idx = bhkv_idx // h_kv64, bhkv_idx % h_kv64

    m_ar, dv_loc = tl.arange(0, 16).to(tl.int64), tl.arange(0, BLOCK_DV).to(tl.int64)
    dv_ar = dv_slab * BLOCK_DV + dv_loc
    m_glob = m_tile * 16 + m_ar
    row_ok = m_glob < (g_rep64 * q_len64)
    m_safe = tl.where(row_ok, m_glob, z64)
    hq_rel, qi = m_safe // q_len64, m_safe % q_len64
    hq_idx_m = hkv_idx * g_rep64 + hq_rel
    bh_q_off_m = (b_idx * (z64 + H_q) + hq_idx_m) * q_len64 + qi

    q_pos_raw = tl.load(Q_POS_ptr + b_idx * q_len64 + qi, mask=row_ok, other=-1).to(tl.int64)
    row_tlen = tl.minimum(tl.maximum(tl.load(ROW_LENS_ptr + b_idx).to(tl.int64), z64), z64 + Max_T)
    q_active = row_ok & (q_pos_raw >= 0) & (q_pos_raw < row_tlen)
    q_pos_m = tl.maximum(q_pos_raw, z64)
    p_hi_m = tl.load(PHI_ptr + b_idx * q_len64 + qi, mask=row_ok, other=0).to(tl.int64)
    sink64, page64 = z64 + Sink_len, z64 + Page_sz
    n_nodes64, n_hi64 = z64 + N_nodes, z64 + N_hi_slots
    bhkv_kv_base = bhkv_idx * (z64 + Max_T) * D_HEAD
    bhkv_n_base, bhkv_c_base = bhkv_idx * n_nodes64, bhkv_idx * n_hi64
    z_cal, p_ar = tl.zeros((16,), dtype=tl.float32), tl.arange(0, 16).to(tl.int64)
    dk_ar = tl.arange(0, BLOCK_DK).to(tl.int64)
    big_i64 = tl.full((), 4611686018427387904, dtype=tl.int64)
    mask32 = tl.full((), 4294967295, dtype=tl.int64)

    n_sub: tl.constexpr = 32 // N_SHARDS
    sub = tl.full((), 0, dtype=tl.int32)
    while sub < n_sub:
        p_idx = shard_id.to(tl.int32) * n_sub + sub
        has_p = tl.zeros((16,), dtype=tl.int1)
        m_p = tl.full((16,), -float("inf"), dtype=tl.float32)
        z_p, y_p = tl.zeros((16,), dtype=tl.float32), tl.zeros((16, BLOCK_DV), dtype=tl.float32)

        cl_ptr = tl.zeros((16,), dtype=tl.int32)
        idx_c0 = bh_q_off_m * F_CLOSED_LEN
        cv0 = q_active & (tl.load(CV_ptr + idx_c0, mask=q_active, other=0) != 0)
        cn0_raw = tl.load(CN_ptr + idx_c0, mask=cv0, other=-1).to(tl.int64)
        cn0_ok = cv0 & (cn0_raw >= 0) & (cn0_raw < n_nodes64)
        cn0_s = tl.where(cn0_ok, cn0_raw, z64)
        st0 = tl.load(NODE_START_ptr + cn0_s, mask=cn0_ok, other=0).to(tl.int64)
        cur_key = tl.where(q_active, tl.where(cn0_ok, (st0 << 32) | (cn0_s & mask32), z64 - 1), big_i64)
        min_key = tl.min(cur_key, axis=0)
        while min_key < big_i64:
            mem_m = q_active & (cur_key == min_key)
            st_p = min_key >> 32
            if (min_key >= 0) & ((st_p & 31) == p_idx):
                nid = min_key & mask32
                cnt_f = tl.load(CNT_ptr + bhkv_n_base + nid).to(tl.float32)
                cnt_i = cnt_f.to(tl.int64)
                node_end = sink64 + st_p * page64 + cnt_i
                mem_adm = (
                    mem_m & (st_p < p_hi_m)
                    & (node_end <= sink64 + p_hi_m * page64) & (node_end <= q_pos_m + 1)
                )
                if (st_p >= 0) & (cnt_i > 0) & (node_end <= row_tlen) & (tl.sum(tl.where(mem_adm, 1, 0), axis=0) > 0):
                    idx_c = bh_q_off_m * F_CLOSED_LEN + cl_ptr.to(tl.int64)
                    lo_m = tl.load(CLO_ptr + idx_c, mask=mem_adm, other=0.0).to(tl.float32)
                    w_m = tl.load(CW_ptr + idx_c, mask=mem_adm, other=0.0).to(tl.float32)
                    bx_m = tl.load(CBX_ptr + idx_c, mask=mem_adm, other=0.0).to(tl.float32)
                    cal_m = tl.load(CAL_ptr + idx_c, mask=mem_adm, other=0.0).to(tl.float32) if HAS_CAL else z_cal
                    in_fin = _is_fin(lo_m) & _is_fin(w_m) & _is_fin(bx_m) & _is_fin(cal_m)
                    lo_s, w_s = tl.where(in_fin, lo_m, zero), tl.where(in_fin, tl.maximum(w_m, zero), zero)
                    bx_s, cal_s = tl.where(in_fin, bx_m, zero), tl.where(in_fin, cal_m, zero)
                    # Lean Module #63 Zero-Slack Surrogate (0.0 constant slack on wide cells; O(w^2) narrow boost!)
                    narrow_boost = tl.where(w_s <= one, (w_s * w_s) * tl.full((), 0.0625, dtype=tl.float32), zero)
                    m_eff = bx_s + narrow_boost + cal_s
                    vsum_bad, d0_v = tl.full((), 0, dtype=tl.int32), z64
                    while d0_v < D_HEAD:
                        vs_c = tl.load(VSUM_ptr + (bhkv_n_base + nid) * D_HEAD + d0_v + dv_loc).to(tl.float32)
                        vsum_bad = vsum_bad + tl.sum(tl.where(~_is_fin(vs_c), 1, 0), axis=0)
                        d0_v = d0_v + BLOCK_DV
                    u_aff_i = tl.where(mem_adm & in_fin & _is_fin(m_eff) & (vsum_bad == 0), 1, 0).to(tl.int32)
                    nw_i = tl.where(mem_adm, 1, 0).to(tl.int32) - u_aff_i
                    if tl.sum(u_aff_i, axis=0) > 0:
                        # Lean #66 Clipped Secant-Minimax Tilt b* = min(b64, sec66(-a_eff, h)): w_i >= 1/64!
                        a_raw = tl.maximum(bx_s - lo_s, zero)
                        h_raw = tl.maximum(w_s - a_raw, zero)
                        a_eff = tl.minimum(a_raw, tl.maximum(cnt_f - one, zero) * h_raw)
                        b64 = one / tl.maximum(one, tl.full((), 64.0 / 63.0, dtype=tl.float32) * a_eff)
                        sum_ah = a_eff + h_raw
                        e_d = tl.exp(-sum_ah)
                        sec_num = tl.where(
                            sum_ah > tl.full((), 1.0e-4, dtype=tl.float32),
                            one - e_d,
                            sum_ah * (one - tl.full((), 0.5, dtype=tl.float32) * sum_ah),
                        )
                        sec_den = h_raw * e_d + a_eff
                        sec_ok = (a_eff > tl.full((), 1.0e-12, dtype=tl.float32)) & (
                            h_raw > tl.full((), 1.0e-12, dtype=tl.float32)
                        )
                        sec_b = tl.where(
                            sec_ok, sec_num / tl.maximum(sec_den, tl.full((), 1.0e-30, dtype=tl.float32)), b64
                        )
                        beta_u = tl.minimum(b64, sec_b)
                        s_tot = tl.where(u_aff_i != 0, beta_u / tl.maximum(cnt_f, one), zero)
                        ba_act = (u_aff_i != 0) & (s_tot > zero)
                        qc_acc = tl.zeros((16, BLOCK_DV), dtype=tl.float32)
                        if tl.sum(tl.where(ba_act, 1, 0), axis=0) > 0:
                            c_slot = nid - (z64 + Cross_start_off)
                            if (c_slot >= 0) & (c_slot < n_hi64):
                                c_base, k0 = (bhkv_c_base + c_slot) * D_HEAD * D_HEAD, z64
                                while k0 < D_HEAD:
                                    k_c = k0 + dk_ar
                                    c_sl = tl.load(C_HI_ptr + c_base + k_c[:, None] * D_HEAD + dv_ar[None, :])
                                    q_sl = tl.load(
                                        Q_SC_ptr + bh_q_off_m[:, None] * D_HEAD + k_c[None, :],
                                        mask=row_ok[:, None], other=0.0,
                                    )
                                    qc_acc = qc_acc + _mask_row_f32(ba_act, _dot_aff(q_sl, c_sl, USE_TC_AFF))
                                    k0 = k0 + BLOCK_DK
                            else:
                                t_base, t_off = sink64 + st_p * page64, z64
                                while t_off < cnt_i:
                                    kp = t_base + t_off + p_ar
                                    in_c = (kp >= 0) & ((t_off + p_ar) < cnt_i) & (kp < row_tlen)
                                    kp_s = tl.where(in_c, kp, z64)
                                    s_dk, k0 = tl.zeros((16, 16), dtype=tl.float32), z64
                                    while k0 < D_HEAD:
                                        k_c = k0 + dk_ar
                                        km_sl = tl.load(KMEAN_ptr + (bhkv_n_base + nid) * D_HEAD + k_c).to(tl.float32)
                                        q_sl = tl.load(
                                            Q_SC_ptr + bh_q_off_m[:, None] * D_HEAD + k_c[None, :],
                                            mask=row_ok[:, None], other=0.0,
                                        )
                                        k_sl = tl.load(
                                            K_ptr + bhkv_kv_base + kp_s[:, None] * D_HEAD + k_c[None, :],
                                            mask=in_c[:, None], other=0.0,
                                        ).to(tl.float32)
                                        dk_f = _mask_row_f32(in_c, k_sl - km_sl[None, :])
                                        s_dk = s_dk + _dot_aff(q_sl, tl.trans(dk_f), USE_TC_AFF)
                                        k0 = k0 + BLOCK_DK
                                    v_sl = tl.load(
                                        V_ptr + bhkv_kv_base + kp_s[:, None] * D_HEAD + dv_ar[None, :],
                                        mask=in_c[:, None], other=0.0,
                                    )
                                    ic_m = tl.where(in_c, -1, 0).to(tl.int32)
                                    s_c = (s_dk.to(tl.int32, bitcast=True) & ic_m[None, :]).to(tl.float32, bitcast=True)
                                    s_m = _mask_row_f32(ba_act, s_c)
                                    qc_acc = qc_acc + _mask_row_f32(ba_act, _dot_aff(s_m, v_sl, USE_TC_AFF))
                                    t_off += 16
                        vsum = tl.load(VSUM_ptr + (bhkv_n_base + nid) * D_HEAD + dv_ar).to(tl.float32)
                        vmean = vsum * (one / tl.maximum(cnt_f, one))
                        qc_raw = vmean[None, :] + _mask_row_f32(ba_act, qc_acc) * s_tot[:, None]
                        bad_cnt = tl.sum(tl.where(~_is_fin(qc_raw), 1, 0), axis=1) + tl.zeros((16,), dtype=tl.int32)
                        bad_i = tl.where((u_aff_i != 0) & (bad_cnt > 0), 1, 0).to(tl.int32)
                        u_aff_i, nw_i = u_aff_i - bad_i, nw_i + bad_i
                        qc_acc = _mask_row_f32(u_aff_i != 0, qc_raw)
                        z_cell = tl.full((16,), cnt_f, dtype=tl.float32)
                        has_p, m_p, z_p, y_p = _merge_partial_row(
                            has_p, m_p, z_p, y_p, u_aff_i != 0, m_eff, z_cell, qc_acc
                        )
                    if tl.sum(nw_i, axis=0) > 0:
                        need_wide = nw_i != 0
                        cal_w = tl.where(need_wide & _is_fin(cal_m), cal_m, zero)
                        t_base, t_off = sink64 + st_p * page64, z64
                        while t_off < cnt_i:
                            kp = t_base + t_off + p_ar
                            in_c = (kp >= 0) & ((t_off + p_ar) < cnt_i) & (kp < row_tlen)
                            kp_s = tl.where(in_c, kp, z64)
                            valid_mk = need_wide[:, None] & in_c[None, :] & (kp[None, :] <= q_pos_m[:, None])
                            has_p, m_p, z_p, y_p = _accum_exact_block_dv(
                                has_p, m_p, z_p, y_p, Q_SC_ptr, K_ptr, V_ptr, bh_q_off_m, q_active, bhkv_kv_base,
                                kp_s, in_c, valid_mk, dv_ar, cal_w, D_HEAD, BLOCK_DK, USE_TC_LOWP,
                            )
                            t_off += 16
            cl_ptr = tl.where(mem_m, cl_ptr + 1, cl_ptr)
            in_b = mem_m & (cl_ptr < F_CLOSED_LEN)
            idx_cn = bh_q_off_m * F_CLOSED_LEN + cl_ptr.to(tl.int64)
            cv_n = in_b & (tl.load(CV_ptr + idx_cn, mask=in_b, other=0) != 0)
            cn_nr = tl.load(CN_ptr + idx_cn, mask=cv_n, other=-1).to(tl.int64)
            cn_nok = cv_n & (cn_nr >= 0) & (cn_nr < n_nodes64)
            cn_ns = tl.where(cn_nok, cn_nr, z64)
            st_n = tl.load(NODE_START_ptr + cn_ns, mask=cn_nok, other=0).to(tl.int64)
            nxt_k = tl.where(in_b, tl.where(cn_nok, (st_n << 32) | (cn_ns & mask32), z64 - 1), big_i64)
            cur_key = tl.where(mem_m, nxt_k, cur_key)
            min_key = tl.min(cur_key, axis=0)

        if tl.sum(tl.where(has_p, 1, 0), axis=0) > 0:
            sb = (ctr_id * 32 + p_idx.to(tl.int64)) * 16
            PV, PM, PZ, PY = PART_V_ptr, PART_M_ptr, PART_Z_ptr, PART_Y_ptr
            he, me, ze, ye = _ld_part_l2(PV, PM, PZ, PY, sb, m_ar, dv_loc, row_ok, BLOCK_DV)
            he, me, ze, ye = _merge_partial_row(he, me, ze, ye, has_p, m_p, z_p, y_p)
            _st_part_l2(PV, PM, PZ, PY, sb, m_ar, dv_loc, row_ok, he, me, ze, ye, BLOCK_DV)
        sub += 1


@triton.jit
def _triton_k2_merge_partials_kernel(
    Q_POS_ptr, ROW_LENS_ptr, PART_M_ptr, PART_Z_ptr, PART_Y_ptr, PART_V_ptr, O_OUT_ptr, LSE_OUT_ptr,
    H_q, H_kv, G_rep, Q_len, N_m_tiles, Max_T, D_HEAD, BLOCK_DV: tl.constexpr, SUB_DV: tl.constexpr,
):
    """K2c: Zero-atomic canonical L2 merge of all 32 partials -> bit-identical across N_SHARDS=1/16/32."""
    z64, zero = tl.full((), 0, dtype=tl.int64), tl.full((), 0.0, dtype=tl.float32)
    one, ninf = tl.full((), 1.0, dtype=tl.float32), tl.full((), -float("inf"), dtype=tl.float32)
    tile_id, dv_slab = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    dv_sub = tl.program_id(2).to(tl.int64)
    ctr_id = tile_id * ((z64 + D_HEAD) // BLOCK_DV) + dv_slab
    n_mt64, h_kv64, g_rep64, q_len64 = z64 + N_m_tiles, z64 + H_kv, z64 + G_rep, z64 + Q_len
    bhkv_idx, m_tile = tile_id // n_mt64, tile_id % n_mt64
    b_idx, hkv_idx = bhkv_idx // h_kv64, bhkv_idx % h_kv64
    m_ar, dv_loc = tl.arange(0, 16).to(tl.int64), dv_sub * SUB_DV + tl.arange(0, SUB_DV).to(tl.int64)
    dv_ar, m_glob = dv_slab * BLOCK_DV + dv_loc, m_tile * 16 + m_ar
    row_ok = m_glob < (g_rep64 * q_len64)
    m_safe = tl.where(row_ok, m_glob, z64)
    hq_rel, qi = m_safe // q_len64, m_safe % q_len64
    bh_q_off_m = (b_idx * (z64 + H_q) + hkv_idx * g_rep64 + hq_rel) * q_len64 + qi

    q_pos_raw = tl.load(Q_POS_ptr + b_idx * q_len64 + qi, mask=row_ok, other=-1).to(tl.int64)
    row_tlen = tl.minimum(tl.maximum(tl.load(ROW_LENS_ptr + b_idx).to(tl.int64), z64), z64 + Max_T)
    q_active = row_ok & (q_pos_raw >= 0) & (q_pos_raw < row_tlen)

    has_acc = tl.zeros((16,), dtype=tl.int1)
    m_acc = tl.full((16,), -float("inf"), dtype=tl.float32)
    z_acc, y_acc = tl.zeros((16,), dtype=tl.float32), tl.zeros((16, SUB_DV), dtype=tl.float32)
    PV, PM, PZ, PY = PART_V_ptr, PART_M_ptr, PART_Z_ptr, PART_Y_ptr
    pair_k = tl.full((), 0, dtype=tl.int32)
    while pair_k < 16:
        sb0 = (ctr_id * 32 + (z64 + pair_k) * 2) * 16
        h0, m0, z0, y0 = _ld_part_l2(PV, PM, PZ, PY, sb0, m_ar, dv_loc, row_ok, BLOCK_DV)
        h1, m1, z1, y1 = _ld_part_l2(PV, PM, PZ, PY, sb0 + 16, m_ar, dv_loc, row_ok, BLOCK_DV)
        hp, mp, zp, yp = _merge_partial_row(h0, m0, z0, y0, h1, m1, z1, y1)
        if pair_k == 0:
            has_acc, m_acc, z_acc, y_acc = hp, mp, zp, yp
        else:
            has_acc, m_acc, z_acc, y_acc = _merge_partial_row(has_acc, m_acc, z_acc, y_acc, hp, mp, zp, yp)
        pair_k += 1

    valid_out = q_active & has_acc & (z_acc > zero) & _is_fin(z_acc) & (m_acc == m_acc)
    o_p = O_OUT_ptr + bh_q_off_m[:, None] * D_HEAD + dv_ar[None, :]
    tl.store(o_p, _mask_row_f32(valid_out, y_acc), mask=row_ok[:, None])
    if (dv_slab == 0) & (dv_sub == 0):
        ma_fin = valid_out & _is_fin(m_acc)
        lse_f = tl.where(ma_fin, m_acc, zero) + tl.log(tl.where(ma_fin, z_acc, one))
        lse_v = tl.where(ma_fin, lse_f, tl.where(valid_out, m_acc, ninf))
        tl.store(LSE_OUT_ptr + bh_q_off_m, lse_v, mask=row_ok)
'''


def _load_triton_k2_module_v80() -> Any | None:
    """Materialize content-hashed TRITON_K2_RESIDENT_ATTN_SRC on disk so Triton can inspect source."""
    interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    try:
        import triton
    except Exception:
        return None
    tl_sum = getattr(getattr(getattr(triton, "language", None), "standard", None), "sum", None)
    if tl_sum is not None and (type(tl_sum).__name__ == "InterpretedFunction") != interpret:
        return None
    rt_knobs = getattr(getattr(triton, "knobs", None), "runtime", None)
    if rt_knobs is not None:
        rt_knobs.interpret = interpret
    key = hashlib.sha256(TRITON_K2_RESIDENT_ATTN_SRC.encode("utf-8")).hexdigest()[:24]
    cached = _TRITON_K2_MOD_CACHE.get((key, interpret))
    if cached is not None:
        return cached
    cache_dir = Path(tempfile.gettempdir()) / "chord_v80_triton_kernels"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"chord_v80_k2_attn_{key}.py"
    if not mod_path.exists():
        tmp = cache_dir / f".tmp_{os.getpid()}_{key}.py"
        tmp.write_text(TRITON_K2_RESIDENT_ATTN_SRC, encoding="utf-8")
        os.replace(tmp, mod_path)
    mod_name = f"_chord_v80_k2_attn_{key}_{'interp' if interpret else 'jit'}"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_K2_MOD_CACHE[(key, interpret)] = mod
    return mod
