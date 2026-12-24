# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Embedded ``sm_89`` Tensor-Core Triton decode kernels and content-hashed loader (0/0 register spills)."""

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
    "TRITON_DECODE_KERNEL_SRC",
    "can_use_triton_decode_v80",
]

_TRITON_DECODE_MOD_CACHE: dict[str, Any] = {}

TRITON_DECODE_KERNEL_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _triton_decode_phase1_tc_kernel(
    Q_ptr, K_ptr, V_ptr, PHI_Q_ptr, Q_POS_ptr, ROW_TLEN_ptr,
    O_OUT_ptr, M_OUT_ptr, L_OUT_ptr, HAS_OUT_ptr,
    Q_len, Max_T, H_q, H_kv, G_rep, Sink_len, Page_sz, scale_f,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_HEAD: tl.constexpr,
):
    """Phase 1 Tensor-Core MMA FlashAttention-2 over exact sink + local window with per-row bounds (0/0 spills)."""
    pid_blk = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H_q
    hq_idx = pid_bh % H_q
    bhkv_idx = b_idx * H_kv + (hq_idx // G_rep)

    row_tlen = tl.load(ROW_TLEN_ptr + b_idx)
    m_ar = tl.arange(0, BLOCK_M)
    n_ar = tl.arange(0, BLOCK_N)
    d_offs = tl.arange(0, D_HEAD)
    m_loc = pid_blk * BLOCK_M + m_ar
    m_mask = m_loc < Q_len
    m_pos = tl.load(Q_POS_ptr + b_idx * Q_len + m_loc, mask=m_mask, other=-1)
    m_valid = m_mask & (m_pos >= 0) & (m_pos < row_tlen)

    q_bh_base, kv_base = pid_bh * Q_len * D_HEAD, bhkv_idx * Max_T * D_HEAD
    q_ptrs = Q_ptr + q_bh_base + m_loc[:, None] * D_HEAD + d_offs[None, :]
    q_tile = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0).to(tl.float32) * scale_f
    has_acc = tl.zeros((BLOCK_M,), dtype=tl.int32)
    m_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    l_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    o_acc = tl.zeros((BLOCK_M, D_HEAD), dtype=tl.float32)

    q_blk_max = tl.max(tl.where(m_valid, m_pos + 1, 0), axis=0)
    q_blk_end = tl.minimum(row_tlen, q_blk_max)
    sink_lim = tl.minimum(Sink_len, q_blk_end)
    for k0 in range(0, sink_lim, BLOCK_N):
        n_offs = k0 + n_ar
        n_mask = n_offs < sink_lim
        kv_o = kv_base + n_offs[:, None] * D_HEAD + d_offs[None, :]
        k_tile = tl.load(K_ptr + kv_o, mask=n_mask[:, None], other=0.0).to(tl.float32)
        v_tile = tl.load(V_ptr + kv_o, mask=n_mask[:, None], other=0.0).to(tl.float32)
        scores = tl.dot(q_tile, tl.trans(k_tile))
        causal = (n_offs[None, :] <= m_pos[:, None]) & m_valid[:, None] & n_mask[None, :]
        blk_has = tl.sum(causal.to(tl.int32), axis=1) > 0
        blk_m = tl.where(blk_has, tl.max(tl.where(causal, scores, -float("inf")), axis=1), 0.0)
        new_m = tl.where((has_acc != 0) & blk_has, tl.maximum(m_acc, blk_m), tl.where(blk_has, blk_m, m_acc))
        sc_old = tl.where(has_acc != 0, tl.exp(tl.minimum(m_acc - new_m, 0.0)), 0.0)
        p_t = tl.where(causal, tl.exp(tl.minimum(tl.where(causal, scores - new_m[:, None], 0.0), 0.0)), 0.0)
        l_acc = l_acc * sc_old + tl.sum(p_t, axis=1)
        o_acc = o_acc * sc_old[:, None] + tl.dot(p_t, v_tile)
        m_acc, has_acc = new_m, tl.where((has_acc != 0) | blk_has, 1, 0)

    p_hi_vec = tl.load(PHI_Q_ptr + b_idx * Q_len + m_loc, mask=m_valid, other=0)
    win_vec = tl.where(p_hi_vec > 0, Sink_len + p_hi_vec * Page_sz, tl.minimum(Sink_len, row_tlen))
    win_min = tl.min(tl.where(m_valid, win_vec, row_tlen), axis=0)
    for k0 in range(win_min, q_blk_end, BLOCK_N):
        n_offs = k0 + n_ar
        n_mask = n_offs < q_blk_end
        kv_o = kv_base + n_offs[:, None] * D_HEAD + d_offs[None, :]
        k_tile = tl.load(K_ptr + kv_o, mask=n_mask[:, None], other=0.0).to(tl.float32)
        v_tile = tl.load(V_ptr + kv_o, mask=n_mask[:, None], other=0.0).to(tl.float32)
        scores = tl.dot(q_tile, tl.trans(k_tile))
        c_win = (n_offs[None, :] >= win_vec[:, None]) & (n_offs[None, :] <= m_pos[:, None])
        causal = c_win & m_valid[:, None] & n_mask[None, :]
        blk_has = tl.sum(causal.to(tl.int32), axis=1) > 0
        blk_m = tl.where(blk_has, tl.max(tl.where(causal, scores, -float("inf")), axis=1), 0.0)
        new_m = tl.where((has_acc != 0) & blk_has, tl.maximum(m_acc, blk_m), tl.where(blk_has, blk_m, m_acc))
        sc_old = tl.where(has_acc != 0, tl.exp(tl.minimum(m_acc - new_m, 0.0)), 0.0)
        p_t = tl.where(causal, tl.exp(tl.minimum(tl.where(causal, scores - new_m[:, None], 0.0), 0.0)), 0.0)
        l_acc = l_acc * sc_old + tl.sum(p_t, axis=1)
        o_acc = o_acc * sc_old[:, None] + tl.dot(p_t, v_tile)
        m_acc, has_acc = new_m, tl.where((has_acc != 0) | blk_has, 1, 0)

    tl.store(O_OUT_ptr + q_bh_base + m_loc[:, None] * D_HEAD + d_offs[None, :], o_acc, mask=m_mask[:, None])
    tl.store(M_OUT_ptr + pid_bh * Q_len + m_loc, m_acc, mask=m_mask)
    tl.store(L_OUT_ptr + pid_bh * Q_len + m_loc, l_acc, mask=m_mask)
    tl.store(HAS_OUT_ptr + pid_bh * Q_len + m_loc, has_acc.to(tl.int8), mask=m_mask)


@triton.jit
def _triton_decode_phase23_kernel(
    Q_ptr, K_ptr, V_ptr,
    CNT_ptr, VSUM_ptr, KMEAN_ptr, CONST_ptr, CCENT_HI_ptr,
    NODE_LVL_ptr, NODE_START_ptr,
    CNODES_ptr, CVALID_ptr, CLO_ptr, CWIDTH_ptr, CBARX_ptr, CCAL_ptr,
    OPAGES_ptr, OVALID_ptr, Q_POS_ptr, ROW_TLEN_ptr, HAS_IN_ptr,
    O_OUT_ptr, LSE_OUT_ptr, M_OUT_ptr, L_OUT_ptr,
    Q_len, Max_T, H_q, H_kv, G_rep, N_nodes, N_cross, Cross_start_off, Min_cross_lvl,
    F_closed, B_open, Sink_len, Page_sz,
    scale_f,
    USE_CROSS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    D_HEAD: tl.constexpr,
):
    """Phase 2+3 per-query opened pages + level-thresholded FP64 minimax closed cells (raw KV for lvl < L_c!)."""
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H_q
    hq_idx = pid_bh % H_q
    bhkv_idx = b_idx * H_kv + (hq_idx // G_rep)

    row_tlen = tl.load(ROW_TLEN_ptr + b_idx)
    q_pos = tl.load(Q_POS_ptr + b_idx * Q_len + pid_q)
    d_offs = tl.arange(0, D_HEAD)
    n_ar = tl.arange(0, BLOCK_N)
    q_off = (pid_bh * Q_len + pid_q) * D_HEAD
    kv_base = bhkv_idx * Max_T * D_HEAD

    q_vec = tl.load(Q_ptr + q_off + d_offs).to(tl.float32) * scale_f
    o_acc = tl.load(O_OUT_ptr + q_off + d_offs)
    m_acc = tl.load(M_OUT_ptr + pid_bh * Q_len + pid_q)
    l_acc = tl.load(L_OUT_ptr + pid_bh * Q_len + pid_q)
    has_acc = tl.load(HAS_IN_ptr + pid_bh * Q_len + pid_q).to(tl.int32)
    q_valid = (q_pos >= 0) & (q_pos < row_tlen)

    # Phase 2: Opened sink-aligned remote pages O_t (flat pg_id >= 0 bounds guard, 0/0 spills!)
    op_base = (pid_bh * Q_len + pid_q) * B_open
    for oi in range(0, B_open):
        is_ov = tl.load(OVALID_ptr + op_base + oi)
        pg_id = tl.load(OPAGES_ptr + op_base + oi)
        if q_valid and (is_ov != 0) and (pg_id >= 0):
            n_offs = Sink_len + pg_id * Page_sz + n_ar
            causal = (n_ar < Page_sz) & (n_offs >= 0) & (n_offs < row_tlen) & (n_offs <= q_pos)
            kv_o = kv_base + n_offs[:, None] * D_HEAD + d_offs[None, :]
            k_tile = tl.load(K_ptr + kv_o, mask=causal[:, None], other=0.0)
            v_tile = tl.load(V_ptr + kv_o, mask=causal[:, None], other=0.0)
            scores = tl.sum(q_vec[None, :] * k_tile.to(tl.float32), axis=1)
            if tl.sum(causal.to(tl.int32), axis=0) > 0:
                blk_m = tl.max(tl.where(causal, scores, -float("inf")), axis=0)
                new_m = tl.where(has_acc != 0, tl.maximum(m_acc, blk_m), blk_m)
                sc_old = tl.where(has_acc != 0, tl.exp(tl.minimum(m_acc - new_m, 0.0)), 0.0)
                p_t = tl.where(causal, tl.exp(tl.minimum(tl.where(causal, scores - new_m, 0.0), 0.0)), 0.0)
                l_acc = l_acc * sc_old + tl.sum(p_t, axis=0)
                o_acc = o_acc * sc_old + tl.sum(p_t[:, None] * v_tile.to(tl.float32), axis=0)
                m_acc, has_acc = new_m, 1

    # Phase 3: Closed cells C_t (flat 0 <= nid < N_nodes & c_slot bounds guard, 0/0 spills!)
    cl_base = (pid_bh * Q_len + pid_q) * F_closed
    k_ar = tl.arange(0, BLOCK_K)
    for fi in range(0, F_closed):
        is_cv = tl.load(CVALID_ptr + cl_base + fi)
        nid = tl.load(CNODES_ptr + cl_base + fi)
        if q_valid and (is_cv != 0) and (nid >= 0) and (nid < N_nodes):
            n_g = tl.load(CNT_ptr + bhkv_idx * N_nodes + nid).to(tl.float32)
            v_g = tl.load(VSUM_ptr + (bhkv_idx * N_nodes + nid) * D_HEAD + d_offs).to(tl.float32)
            lo_f = tl.load(CLO_ptr + cl_base + fi).to(tl.float32)
            d_f = tl.maximum(tl.load(CWIDTH_ptr + cl_base + fi).to(tl.float32), 0.0)
            bx_f = tl.load(CBARX_ptr + cl_base + fi).to(tl.float32)
            cal_f = tl.load(CCAL_ptr + cl_base + fi).to(tl.float32)

            # Lean Module #66 Zero-Slack Surrogate + Clipped Secant-Minimax Tilt b* = min(b64, sec66(-a_eff, h))
            narrow_boost = tl.where(d_f <= 1.0, (d_f * d_f) * 0.0625, 0.0)
            m_g = bx_f + narrow_boost + cal_f
            a_raw = tl.maximum(bx_f - lo_f, 0.0)
            h_raw = tl.maximum(d_f - a_raw, 0.0)
            a_eff = tl.minimum(a_raw, tl.maximum(n_g - 1.0, 0.0) * h_raw)
            b64_f = 1.0 / tl.maximum(1.0, (64.0 / 63.0) * a_eff)
            sum_ah = a_eff + h_raw
            e_d = tl.exp(-sum_ah)
            sec_num = tl.where(sum_ah > 1.0e-4, 1.0 - e_d, sum_ah * (1.0 - 0.5 * sum_ah))
            sec_den = h_raw * e_d + a_eff
            sec_f = tl.where((a_eff > 1.0e-12) & (h_raw > 1.0e-12), sec_num / tl.maximum(sec_den, 1.0e-30), b64_f)
            beta_f = tl.minimum(b64_f, sec_f)
            wz_g = n_g
            wv_g = v_g

            if USE_CROSS:
                is_const = tl.load(CONST_ptr + bhkv_idx * N_nodes + nid)
                if is_const == 0:
                    lvl = tl.load(NODE_LVL_ptr + nid)
                    qc_acc = tl.zeros((D_HEAD,), dtype=tl.float32)
                    c_slot = nid - Cross_start_off
                    if (lvl >= Min_cross_lvl) and (c_slot >= 0) and (c_slot < N_cross):
                        c_node_base = (bhkv_idx * N_cross + c_slot) * D_HEAD * D_HEAD
                        for dk in range(0, D_HEAD, BLOCK_K):
                            k_o = dk + k_ar
                            q_sub = tl.load(Q_ptr + q_off + k_o).to(tl.float32) * scale_f
                            c_sub = tl.load(
                                CCENT_HI_ptr + c_node_base + k_o[:, None] * D_HEAD + d_offs[None, :]
                            ).to(tl.float32)
                            qc_acc += tl.sum(q_sub[:, None] * c_sub, axis=0)
                    elif lvl < Min_cross_lvl:
                        pg_st = tl.load(NODE_START_ptr + nid)
                        tok_base = Sink_len + pg_st * Page_sz
                        span_tok = Page_sz << lvl
                        km_vec = tl.load(
                            KMEAN_ptr + (bhkv_idx * N_nodes + nid) * D_HEAD + d_offs
                        ).to(tl.float32)
                        for off_t in range(0, span_tok, BLOCK_N):
                            n_offs = tok_base + off_t + n_ar
                            in_rng = (
                                (off_t + n_ar < span_tok) & (n_offs >= 0) & (n_offs < row_tlen) & (n_offs <= q_pos)
                            )
                            kv_o = kv_base + n_offs[:, None] * D_HEAD + d_offs[None, :]
                            k_t = tl.load(K_ptr + kv_o, mask=in_rng[:, None], other=0.0).to(tl.float32)
                            v_t = tl.load(V_ptr + kv_o, mask=in_rng[:, None], other=0.0).to(tl.float32)
                            qk_d = tl.where(in_rng, tl.sum(q_vec[None, :] * (k_t - km_vec[None, :]), axis=1), 0.0)
                            qc_acc += tl.sum(qk_d[:, None] * v_t, axis=0)
                    wv_g = wv_g + beta_f * qc_acc

            new_m = tl.where(has_acc != 0, tl.maximum(m_acc, m_g), m_g)
            sc_old = tl.where(has_acc != 0, tl.exp(tl.minimum(m_acc - new_m, 0.0)), 0.0)
            sc_new = tl.exp(tl.minimum(m_g - new_m, 0.0))
            l_acc = l_acc * sc_old + wz_g * sc_new
            o_acc = o_acc * sc_old + wv_g * sc_new
            m_acc = new_m
            has_acc = 1

    l_safe = tl.maximum(l_acc, 1.0e-30)
    o_final = tl.where(q_valid and (has_acc != 0), o_acc / l_safe, 0.0)
    lse_f64 = tl.where(
        q_valid and (has_acc != 0), m_acc.to(tl.float64) + tl.math.log(l_safe.to(tl.float64)), -float("inf")
    )
    tl.store(O_OUT_ptr + q_off + d_offs, o_final)
    tl.store(LSE_OUT_ptr + pid_bh * Q_len + pid_q, lse_f64)
    tl.store(M_OUT_ptr + pid_bh * Q_len + pid_q, m_acc)
    tl.store(L_OUT_ptr + pid_bh * Q_len + pid_q, l_safe)
'''


def _load_triton_decode_module_v80(src: str = TRITON_DECODE_KERNEL_SRC) -> Any | None:
    """Compile/load content-hashed Triton decode module on real CUDA; returns ``None`` if unavailable."""
    if _is_fake_mode_active():
        return None
    src_hash = hashlib.sha256(src.encode()).hexdigest()[:16]
    if src_hash in _TRITON_DECODE_MOD_CACHE:
        return _TRITON_DECODE_MOD_CACHE[src_hash]
    try:
        import triton  # noqa: F401
    except ImportError:
        return None
    cache_dir = Path(tempfile.gettempdir()) / "chord_v80_triton"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"dense_bridge_decode_{src_hash}.py"
    if not mod_path.is_file():
        tmp_path = cache_dir / f"dense_bridge_decode_{src_hash}.{os.getpid()}.tmp"
        tmp_path.write_text(src, encoding="utf-8")
        os.replace(tmp_path, mod_path)
    spec = importlib.util.spec_from_file_location(f"chord_v80_decode_{src_hash}", str(mod_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_DECODE_MOD_CACHE[src_hash] = mod
    return mod


def can_use_triton_decode_v80(q: Tensor, page_size: int = 16) -> bool:
    """Return True iff real CUDA BF16/FP16/FP32 with ``D in {64, 128}`` and ``page_size == 16``."""
    if (
        _is_fake_mode_active()
        or (not q.is_cuda)
        or (q.dtype not in (torch.bfloat16, torch.float16, torch.float32))
        or int(q.size(-1)) not in (64, 128)
        or int(page_size) != 16
    ):
        return False
    return _load_triton_decode_module_v80() is not None
