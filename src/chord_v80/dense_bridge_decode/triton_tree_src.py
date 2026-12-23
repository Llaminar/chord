# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Embedded ``sm_89`` Triton KV-append and dyadic tree-update kernels (0/0 register spills)."""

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
    "TRITON_TREE_KERNEL_SRC",
    "can_use_triton_tree_v80",
]

_TRITON_TREE_MOD_CACHE: dict[tuple[str, bool], Any] = {}

TRITON_TREE_KERNEL_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _safe_l2_norm_1d(x, TINY_F32: tl.constexpr):
    has_nan = tl.sum(tl.where(x != x, 1, 0), axis=0) > 0
    has_inf = tl.sum(tl.where(tl.abs(x) == float("inf"), 1, 0), axis=0) > 0
    x_f = tl.where((x == x) & (tl.abs(x) != float("inf")), x, 0.0)
    sc = tl.max(tl.abs(x_f), axis=0)
    nz = sc > 0.0
    sc_s = tl.where(nz, sc, 1.0)
    xs = tl.where(nz, x_f / sc_s, 0.0)
    nrm = tl.where(nz, sc * tl.sqrt(tl.maximum(tl.sum(xs * xs, axis=0), 1.0)), 0.0)
    nrm_u = (nrm.to(tl.int32, bitcast=True) + 1).to(tl.float32, bitcast=True)
    res = tl.where(has_inf, float("inf"), tl.where(nz & (sc < TINY_F32), nrm_u, nrm))
    return tl.where(has_nan, float("nan"), res)


@triton.jit
def _safe_l2_norm_rows(x, TINY_F32: tl.constexpr):
    has_nan = tl.sum(tl.where(x != x, 1, 0), axis=1) > 0
    has_inf = tl.sum(tl.where(tl.abs(x) == float("inf"), 1, 0), axis=1) > 0
    x_f = tl.where((x == x) & (tl.abs(x) != float("inf")), x, 0.0)
    sc = tl.max(tl.abs(x_f), axis=1)
    nz = sc > 0.0
    sc_s = tl.where(nz, sc, 1.0)
    xs = tl.where(nz[:, None], x_f / sc_s[:, None], 0.0)
    nrm = tl.where(nz, sc * tl.sqrt(tl.maximum(tl.sum(xs * xs, axis=1), 1.0)), 0.0)
    nrm_u = (nrm.to(tl.int32, bitcast=True) + 1).to(tl.float32, bitcast=True)
    res = tl.where(has_inf, float("inf"), tl.where(nz & (sc < TINY_F32), nrm_u, nrm))
    return tl.where(has_nan, float("nan"), res)


@triton.jit
def _triton_append_kv_step1_kernel(
    K_NEW_ptr, V_NEW_ptr, K_BUF_ptr, V_BUF_ptr, ROW_LENS_ptr, VM_ptr,
    H_kv, Max_T,
    HAS_VM: tl.constexpr,
    D_HEAD: tl.constexpr,
):
    """Single-CTA per batch row: write 1-token KV across H_kv heads & barrier before row_lens_t += 1 (0 race)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    b_idx = tl.program_id(0).to(tl.int64)
    h_kv64 = z64 + H_kv
    max_t64 = z64 + Max_T
    d_offs = tl.arange(0, D_HEAD).to(tl.int64)
    do_write = True
    if HAS_VM:
        do_write = tl.load(VM_ptr + b_idx) != 0
    p0 = tl.load(ROW_LENS_ptr + b_idx).to(tl.int64)
    in_cap = (p0 >= 0) & (p0 < max_t64)
    can_w = do_write & in_cap
    if can_w:
        for h_idx in range(0, H_kv):
            bh = b_idx * h_kv64 + h_idx
            src_o = bh * D_HEAD + d_offs
            dst_o = (bh * max_t64 + p0) * D_HEAD + d_offs
            k_v = tl.load(K_NEW_ptr + src_o)
            v_v = tl.load(V_NEW_ptr + src_o)
            tl.store(K_BUF_ptr + dst_o, k_v)
            tl.store(V_BUF_ptr + dst_o, v_v)
    tl.debug_barrier()
    if can_w:
        tl.store(ROW_LENS_ptr + b_idx, p0 + 1)


@triton.jit
def _triton_tree_leaf_kernel(
    K_BUF_ptr, V_BUF_ptr,
    CNT_ptr, KMIN_ptr, KMAX_ptr, KMEAN_ptr, VSUM_ptr, RAD_ptr, CONST_ptr,
    row_base, p0, Sink_len, Max_T, H_kv, N_nodes, gamma_r,
    PAGE_SZ: tl.constexpr,
    D_HEAD: tl.constexpr,
    TINY_F32: tl.constexpr,
):
    """Fused leaf-page summary kernel matching ``cache.py:_compute_leaf_range`` (NaN-sound, 0/0 spills)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_p = tl.program_id(1).to(tl.int64)
    h_kv64, max_t64, n_nodes64 = z64 + H_kv, z64 + Max_T, z64 + N_nodes
    b_abs = (z64 + row_base) + (pid_bh // h_kv64)
    h_idx = pid_bh % h_kv64
    bh_abs = b_abs * h_kv64 + h_idx
    p_abs = (z64 + p0) + pid_p
    t_start = (z64 + Sink_len) + p_abs * PAGE_SZ

    p_ar = tl.arange(0, PAGE_SZ).to(tl.int64)
    d_ar = tl.arange(0, D_HEAD).to(tl.int64)
    kv_o = (bh_abs * max_t64 + (t_start + p_ar[:, None])) * D_HEAD + d_ar[None, :]
    k_l = tl.load(K_BUF_ptr + kv_o).to(tl.float32)

    has_nan_d = tl.sum(tl.where(k_l != k_l, 1, 0), axis=0) > 0
    fin_k = (k_l == k_l) & (tl.abs(k_l) != float("inf"))
    has_nonfin_d = tl.sum(tl.where(~fin_k, 1, 0), axis=0) > 0
    nan_f = float("nan")
    k_ls = tl.where(k_l != k_l, 0.0, k_l)
    kmin_l = tl.where(has_nan_d, nan_f, tl.min(k_ls, axis=0))
    kmax_l = tl.where(has_nan_d, nan_f, tl.max(k_ls, axis=0))

    const_c = (kmin_l == kmax_l) & (~has_nonfin_d)
    const_l = tl.sum(tl.where(const_c, 0, 1), axis=0) == 0
    k_fin = tl.where(fin_k, k_l, 0.0)
    km_raw = tl.sum(k_fin * (1.0 / PAGE_SZ), axis=0)
    km_l = tl.where(const_c, kmin_l, tl.where(has_nonfin_d, nan_f, km_raw))
    fin_km = (km_l == km_l) & (tl.abs(km_l) != float("inf"))
    kc_l = tl.where(
        const_c[None, :], 0.0, tl.where(fin_k & fin_km[None, :], k_fin - tl.where(fin_km, km_l, 0.0)[None, :], nan_f)
    )

    kc_nrm = _safe_l2_norm_rows(kc_l, TINY_F32)
    k_nrm = _safe_l2_norm_rows(k_l, TINY_F32)
    kc_nrm_s = tl.where(kc_nrm != kc_nrm, 0.0, kc_nrm)
    k_nrm_s = tl.where(k_nrm != k_nrm, 0.0, k_nrm)
    r_raw = tl.where(tl.sum(tl.where(kc_nrm != kc_nrm, 1, 0), axis=0) > 0, nan_f, tl.max(kc_nrm_s, axis=0))
    k_nrm_max = tl.where(tl.sum(tl.where(k_nrm != k_nrm, 1, 0), axis=0) > 0, nan_f, tl.max(k_nrm_s, axis=0))
    km_nrm = _safe_l2_norm_1d(km_l, TINY_F32)
    r_err = (gamma_r * r_raw) + (gamma_r * k_nrm_max) + (gamma_r * km_nrm)
    r_l = tl.where(const_l, 0.0, r_raw + r_err)

    s_o = bh_abs * n_nodes64 + p_abs
    v_o = s_o * D_HEAD + d_ar
    tl.store(CNT_ptr + s_o, float(PAGE_SZ))
    tl.store(KMIN_ptr + v_o, kmin_l)
    tl.store(KMAX_ptr + v_o, kmax_l)
    tl.store(KMEAN_ptr + v_o, km_l)
    tl.store(RAD_ptr + s_o, r_l)
    tl.store(CONST_ptr + s_o, const_l.to(tl.int8))
    # Defer V load until K tiles are dead -> cuts peak live regs nearly in half (0/0/0 sm_89 spills for P=32 D=128)
    vs_l = tl.sum(tl.load(V_BUF_ptr + kv_o).to(tl.float32), axis=0)
    tl.store(VSUM_ptr + v_o, vs_l)


@triton.jit
def _triton_tree_parent_meta_kernel(
    CNT_ptr, KMIN_ptr, KMAX_ptr, KMEAN_ptr, VSUM_ptr, RAD_ptr, CONST_ptr,
    row_base, c_off, p_off, par0, H_kv, N_nodes, gamma_r,
    D_HEAD: tl.constexpr,
    TINY_F32: tl.constexpr,
):
    """Fused Chan parent-metadata merge matching ``cache.py:_merge_parent_range`` (NaN-sound, 0/0 spills)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_p = tl.program_id(1).to(tl.int64)
    h_kv64, n_nodes64 = z64 + H_kv, z64 + N_nodes
    b_abs = (z64 + row_base) + (pid_bh // h_kv64)
    h_idx = pid_bh % h_kv64
    bh_abs = b_abs * h_kv64 + h_idx
    par = (z64 + par0) + pid_p

    il = (z64 + c_off) + 2 * par
    ir = il + 1
    dst = (z64 + p_off) + par
    d_ar = tl.arange(0, D_HEAD).to(tl.int64)

    sl_o = bh_abs * n_nodes64 + il
    sr_o = bh_abs * n_nodes64 + ir
    sd_o = bh_abs * n_nodes64 + dst
    vl_o = sl_o * D_HEAD + d_ar
    vr_o = sr_o * D_HEAD + d_ar
    vd_o = sd_o * D_HEAD + d_ar

    nl = tl.load(CNT_ptr + sl_o).to(tl.float32)
    nr = tl.load(CNT_ptr + sr_o).to(tl.float32)
    np_ = nl + nr
    has_l = nl > 0.0
    has_r = nr > 0.0
    has_both = has_l & has_r
    np_safe = tl.maximum(np_, 1.0)

    vsl = tl.load(VSUM_ptr + vl_o).to(tl.float32)
    vsr = tl.load(VSUM_ptr + vr_o).to(tl.float32)
    kml = tl.load(KMEAN_ptr + vl_o).to(tl.float32)
    kmr = tl.load(KMEAN_ptr + vr_o).to(tl.float32)
    kminl_f = tl.load(KMIN_ptr + vl_o).to(tl.float32)
    kminr_f = tl.load(KMIN_ptr + vr_o).to(tl.float32)
    kmaxl_f = tl.load(KMAX_ptr + vl_o).to(tl.float32)
    kmaxr_f = tl.load(KMAX_ptr + vr_o).to(tl.float32)
    rl = tl.load(RAD_ptr + sl_o).to(tl.float32)
    rr = tl.load(RAD_ptr + sr_o).to(tl.float32)
    cl_c = tl.load(CONST_ptr + sl_o) != 0
    cr_c = tl.load(CONST_ptr + sr_o) != 0

    nan_f = float("nan")
    vsp = vsl + vsr
    l_k_bad = tl.sum(
        tl.where(
            (kminl_f != kminl_f) | (tl.abs(kminl_f) == float("inf"))
            | (kmaxl_f != kmaxl_f) | (tl.abs(kmaxl_f) == float("inf"))
            | (kml != kml) | (tl.abs(kml) == float("inf")),
            1, 0,
        ),
        axis=0,
    ) > 0
    r_k_bad = tl.sum(
        tl.where(
            (kminr_f != kminr_f) | (tl.abs(kminr_f) == float("inf"))
            | (kmaxr_f != kmaxr_f) | (tl.abs(kmaxr_f) == float("inf"))
            | (kmr != kmr) | (tl.abs(kmr) == float("inf")),
            1, 0,
        ),
        axis=0,
    ) > 0
    l_r_bad = (rl != rl) | (tl.abs(rl) == float("inf"))
    r_r_bad = (rr != rr) | (tl.abs(rr) == float("inf"))
    any_child_nonfin = (has_l & (l_k_bad | l_r_bad)) | (has_r & (r_k_bad | r_r_bad))
    min_b = tl.where((kminl_f != kminl_f) | (kminr_f != kminr_f), nan_f, tl.minimum(kminl_f, kminr_f))
    max_b = tl.where((kmaxl_f != kmaxl_f) | (kmaxr_f != kmaxr_f), nan_f, tl.maximum(kmaxl_f, kmaxr_f))
    kminp = tl.where(has_both, min_b, tl.where(has_l, kminl_f, kminr_f))
    kmaxp = tl.where(has_both, max_b, tl.where(has_l, kmaxl_f, kmaxr_f))
    fin_kv = (kminp == kminp) & (tl.abs(kminp) != float("inf")) & (kmaxp == kmaxp) & (tl.abs(kmaxp) != float("inf"))
    eq_kv = (kminp == kmaxp) & fin_kv
    const_c_p = tl.where((np_ > 0.0) & (~any_child_nonfin), eq_kv, False)
    eq_all = tl.sum(tl.where(eq_kv, 0, 1), axis=0) == 0
    const_p = tl.where(has_both, cl_c & cr_c & eq_all, tl.where(has_l, cl_c, cr_c)) & (~any_child_nonfin)

    wl = nl / np_safe
    wr = nr / np_safe
    fin_l = (kml == kml) & (tl.abs(kml) != float("inf"))
    fin_r = (kmr == kmr) & (tl.abs(kmr) != float("inf"))
    kml_s = tl.where(fin_l, kml, 0.0)
    kmr_s = tl.where(fin_r, kmr, 0.0)
    both_fin_lr = tl.where(has_l, fin_l, True) & tl.where(has_r, fin_r, True)
    kmp_nf = tl.where(
        has_both, tl.where((kml == kml) & (kmr == kmr) & (kml == kmr), kml, nan_f), tl.where(has_l, kml, kmr)
    )
    kmp_v = tl.where(both_fin_lr, wl * kml_s + wr * kmr_s, kmp_nf)
    kmp = tl.where(const_c_p, kminp, tl.where(np_ > 0.0, kmp_v, 0.0))
    fin_p = (kmp == kmp) & (tl.abs(kmp) != float("inf"))
    kmp_s = tl.where(fin_p, kmp, 0.0)
    dl = tl.where(const_c_p, 0.0, tl.where(fin_l & fin_p, kml_s - kmp_s, nan_f))
    dr = tl.where(const_c_p, 0.0, tl.where(fin_r & fin_p, kmr_s - kmp_s, nan_f))

    rl_m = tl.where(has_l, rl + _safe_l2_norm_1d(dl, TINY_F32), 0.0)
    rr_m = tl.where(has_r, rr + _safe_l2_norm_1d(dr, TINY_F32), 0.0)
    rp_raw = tl.where((rl_m != rl_m) | (rr_m != rr_m), nan_f, tl.maximum(rl_m, rr_m))
    rp_err = (
        (gamma_r * rp_raw)
        + (gamma_r * _safe_l2_norm_1d(kml, TINY_F32))
        + (gamma_r * _safe_l2_norm_1d(kmr, TINY_F32))
        + (gamma_r * _safe_l2_norm_1d(kmp, TINY_F32))
    )
    rp = tl.where(any_child_nonfin, nan_f, tl.where(const_p, 0.0, rp_raw + rp_err))

    tl.store(CNT_ptr + sd_o, np_)
    tl.store(KMIN_ptr + vd_o, kminp)
    tl.store(KMAX_ptr + vd_o, kmaxp)
    tl.store(KMEAN_ptr + vd_o, kmp)
    tl.store(VSUM_ptr + vd_o, vsp)
    tl.store(RAD_ptr + sd_o, rp)
    tl.store(CONST_ptr + sd_o, const_p.to(tl.int8))


@triton.jit
def _triton_tree_cross_boundary_kernel(
    K_BUF_ptr, V_BUF_ptr, CNT_ptr, KMIN_ptr, KMAX_ptr, KMEAN_ptr, CCENT_HI_ptr,
    row_base, p_off, par0, cross_off, Sink_len, span_tok, tok_lim, Max_T, H_kv, N_nodes, N_cross,
    D_HEAD: tl.constexpr,
    TILE_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Tiled boundary-level raw ``C_g = sum (k - k_mean) v^T`` (FP32 IEEE precision, 0 allocs, 0/0 spills)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_p = tl.program_id(1).to(tl.int64)
    pid_tile = tl.program_id(2).to(tl.int64)
    h_kv64, max_t64, n_nodes64, n_cross64 = z64 + H_kv, z64 + Max_T, z64 + N_nodes, z64 + N_cross
    b_abs = (z64 + row_base) + (pid_bh // h_kv64)
    h_idx = pid_bh % h_kv64
    bh_abs = b_abs * h_kv64 + h_idx
    par = (z64 + par0) + pid_p
    dst = (z64 + p_off) + par
    c_idx = dst - (z64 + cross_off)

    n_td = D_HEAD // TILE_D
    r_offs = (pid_tile // n_td) * TILE_D + tl.arange(0, TILE_D).to(tl.int64)
    c_offs = (pid_tile % n_td) * TILE_D + tl.arange(0, TILE_D).to(tl.int64)
    t_ar = tl.arange(0, BLOCK_T).to(tl.int64)

    sd_o = bh_abs * n_nodes64 + dst
    np_ = tl.load(CNT_ptr + sd_o).to(tl.float32)
    vr_o = sd_o * D_HEAD + r_offs
    kmin_r = tl.load(KMIN_ptr + vr_o).to(tl.float32)
    kmax_r = tl.load(KMAX_ptr + vr_o).to(tl.float32)
    kmp_r = tl.load(KMEAN_ptr + vr_o).to(tl.float32)
    fin_r = (kmin_r == kmin_r) & (tl.abs(kmin_r) != float("inf")) & (kmax_r == kmax_r)
    const_c_r = tl.where(np_ > 0.0, (kmin_r == kmax_r) & fin_r, False)

    t0 = (z64 + Sink_len) + par * (z64 + span_tok)
    tok_lim64 = z64 + tok_lim
    acc = tl.zeros((TILE_D, TILE_D), dtype=tl.float32)
    for t_rel in range(0, span_tok, BLOCK_T):
        t_pos = t0 + t_rel + t_ar
        t_ok = (t_rel + t_ar < span_tok) & (t_pos < tok_lim64)
        t_safe = tl.where(t_ok, t_pos, 0)
        k_o = (bh_abs * max_t64 + t_safe[:, None]) * D_HEAD + r_offs[None, :]
        v_o = (bh_abs * max_t64 + t_safe[:, None]) * D_HEAD + c_offs[None, :]
        k_t = tl.load(K_BUF_ptr + k_o, mask=t_ok[:, None], other=0.0).to(tl.float32)
        v_t = tl.load(V_BUF_ptr + v_o, mask=t_ok[:, None], other=0.0).to(tl.float32)
        kc_t = tl.where(t_ok[:, None] & (~const_c_r[None, :]), k_t - kmp_r[None, :], 0.0)
        acc += tl.dot(tl.trans(kc_t), v_t, input_precision="ieee")

    acc = tl.where(const_c_r[:, None], 0.0, acc)
    cc_o = ((bh_abs * n_cross64 + c_idx) * D_HEAD + r_offs[:, None]) * D_HEAD + c_offs[None, :]
    tl.store(CCENT_HI_ptr + cc_o, acc)


@triton.jit
def _triton_tree_cross_chan_kernel(
    CNT_ptr, KMIN_ptr, KMAX_ptr, KMEAN_ptr, VSUM_ptr, CCENT_HI_ptr,
    row_base, c_off, p_off, par0, cross_off, H_kv, N_nodes, N_cross,
    D_HEAD: tl.constexpr,
    TILE_D: tl.constexpr,
):
    """Tiled Chan parent ``C_g`` merge ``C_L + C_R + d_L v_L^T + d_R v_R^T`` (0 allocs, 0/0 spills)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_p = tl.program_id(1).to(tl.int64)
    pid_tile = tl.program_id(2).to(tl.int64)
    h_kv64, n_nodes64, n_cross64 = z64 + H_kv, z64 + N_nodes, z64 + N_cross
    b_abs = (z64 + row_base) + (pid_bh // h_kv64)
    h_idx = pid_bh % h_kv64
    bh_abs = b_abs * h_kv64 + h_idx
    par = (z64 + par0) + pid_p

    il = (z64 + c_off) + 2 * par
    ir = il + 1
    dst = (z64 + p_off) + par
    cross64 = z64 + cross_off
    cil = il - cross64
    cir = ir - cross64
    cid = dst - cross64

    n_td = D_HEAD // TILE_D
    r_offs = (pid_tile // n_td) * TILE_D + tl.arange(0, TILE_D).to(tl.int64)
    c_offs = (pid_tile % n_td) * TILE_D + tl.arange(0, TILE_D).to(tl.int64)

    sd_o = bh_abs * n_nodes64 + dst
    sl_o = bh_abs * n_nodes64 + il
    sr_o = bh_abs * n_nodes64 + ir
    np_ = tl.load(CNT_ptr + sd_o).to(tl.float32)

    kmin_r = tl.load(KMIN_ptr + sd_o * D_HEAD + r_offs).to(tl.float32)
    kmax_r = tl.load(KMAX_ptr + sd_o * D_HEAD + r_offs).to(tl.float32)
    kmp_r = tl.load(KMEAN_ptr + sd_o * D_HEAD + r_offs).to(tl.float32)
    kml_r = tl.load(KMEAN_ptr + sl_o * D_HEAD + r_offs).to(tl.float32)
    kmr_r = tl.load(KMEAN_ptr + sr_o * D_HEAD + r_offs).to(tl.float32)
    vsl_c = tl.load(VSUM_ptr + sl_o * D_HEAD + c_offs).to(tl.float32)
    vsr_c = tl.load(VSUM_ptr + sr_o * D_HEAD + c_offs).to(tl.float32)

    fin_r = (kmin_r == kmin_r) & (tl.abs(kmin_r) != float("inf")) & (kmax_r == kmax_r)
    const_c_r = tl.where(np_ > 0.0, (kmin_r == kmax_r) & fin_r, False)
    fl_r = (kml_r == kml_r) & (tl.abs(kml_r) != float("inf"))
    fr_r = (kmr_r == kmr_r) & (tl.abs(kmr_r) != float("inf"))
    fp_r = (kmp_r == kmp_r) & (tl.abs(kmp_r) != float("inf"))
    kml_rs, kmr_rs, kmp_rs = tl.where(fl_r, kml_r, 0.0), tl.where(fr_r, kmr_r, 0.0), tl.where(fp_r, kmp_r, 0.0)
    dl_r = tl.where(const_c_r, 0.0, tl.where(fl_r & fp_r, kml_rs - kmp_rs, float("nan")))
    dr_r = tl.where(const_c_r, 0.0, tl.where(fr_r & fp_r, kmr_rs - kmp_rs, float("nan")))

    ccl_o = ((bh_abs * n_cross64 + cil) * D_HEAD + r_offs[:, None]) * D_HEAD + c_offs[None, :]
    ccr_o = ((bh_abs * n_cross64 + cir) * D_HEAD + r_offs[:, None]) * D_HEAD + c_offs[None, :]
    ccd_o = ((bh_abs * n_cross64 + cid) * D_HEAD + r_offs[:, None]) * D_HEAD + c_offs[None, :]
    ccl = tl.load(CCENT_HI_ptr + ccl_o).to(tl.float32)
    ccr = tl.load(CCENT_HI_ptr + ccr_o).to(tl.float32)
    ccp = ccl + ccr + dl_r[:, None] * vsl_c[None, :] + dr_r[:, None] * vsr_c[None, :]
    ccp = tl.where(const_c_r[:, None], 0.0, ccp)
    tl.store(CCENT_HI_ptr + ccd_o, ccp)
'''


def can_use_triton_tree_v80(
    k_buf: Tensor,
    *,
    acc_dtype: torch.dtype,
    page_size: int,
    head_dim: int,
) -> bool:
    """Return True iff fused Triton tree-update / step-1 KV-append kernels are admissible."""
    if _is_fake_mode_active():
        return False
    if acc_dtype != torch.float32 or int(head_dim) not in (64, 128):
        return False
    if int(page_size) not in (8, 16, 32):
        return False
    if k_buf.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    is_real_cuda = k_buf.is_cuda and (k_buf.device.type == "cuda") and torch.cuda.is_available()
    if not (is_real_cuda or interpret):
        return False
    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401
    except Exception:
        return False
    return True


def _load_triton_tree_module_v80() -> Any | None:
    """Materialize content-hashed ``TRITON_TREE_KERNEL_SRC`` on disk so Triton can inspect source."""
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
    key = hashlib.sha256(TRITON_TREE_KERNEL_SRC.encode("utf-8")).hexdigest()[:24]
    cached = _TRITON_TREE_MOD_CACHE.get((key, interpret))
    if cached is not None:
        return cached
    cache_dir = Path(tempfile.gettempdir()) / "chord_v80_triton_kernels"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"chord_v80_tree_{key}.py"
    if not mod_path.exists():
        tmp = cache_dir / f".tmp_{os.getpid()}_{key}.py"
        tmp.write_text(TRITON_TREE_KERNEL_SRC, encoding="utf-8")
        os.replace(tmp, mod_path)
    mod_name = f"_chord_v80_triton_tree_{key}_{'interp' if interpret else 'jit'}"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_TREE_MOD_CACHE[(key, interpret)] = mod
    return mod
