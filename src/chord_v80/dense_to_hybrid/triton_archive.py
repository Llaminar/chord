# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Resident 1-launch Triton streaming ``adaptive_bounded`` archive megakernel + CUDA Graph replay (`#1294`)."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.triton_design_d import (
    _GLOBAL_CUDA_GRAPH_CACHE,
    _load_triton_source_module_v80,
    _next_pow2,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active, _validate_int_strict

TRITON_ADAPTIVE_BOUNDED_KERNEL_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _triton_adaptive_bounded_kernel(
    Q_ptr, K_ptr, V_ptr, KFIN_ptr, KSAL_ptr, SEG_ptr, NEWDOC_ptr,
    ARC_K_ptr, ARC_V_ptr, ARC_VAL_ptr, OUT_ptr,
    T_len,
    W_EFF: tl.constexpr,
    S_EFF: tl.constexpr,
    REM_CAP: tl.constexpr,
    BLOCK_CAP: tl.constexpr,
    H_KV: tl.constexpr,
    G_REP: tl.constexpr,
    D_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INV_SQRT_D: tl.constexpr,
):
    """Resident 1-launch causal bounded archive megakernel across all T tokens (Grid: B * H_KV * G_REP).

    Parallelizes across every query head (B * H_Q blocks for high L4 SM occupancy), keeps
    arc_sal[BLOCK_CAP]/arc_val[BLOCK_CAP] in registers, and fuses tiled BLOCK_C=64 coalesced
    online softmax over local window + document sinks + bounded O(1) archive.
    """
    pid_bhg = tl.program_id(0)
    bh_idx = pid_bhg // G_REP
    b_idx = bh_idx // H_KV
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D_K
    c_offs = tl.arange(0, BLOCK_CAP)
    c_mask = c_offs < REM_CAP
    c_blk = tl.arange(0, 64)

    neg_inf = tl.full((BLOCK_CAP,), float("-inf"), dtype=tl.float32)
    zero_c = tl.zeros((BLOCK_CAP,), dtype=tl.int1)
    arc_sal = neg_inf
    arc_val = zero_c
    arc_base = pid_bhg * REM_CAP * D_K
    arc_vbase = pid_bhg * REM_CAP

    for t in range(0, T_len):
        is_nd = tl.load(NEWDOC_ptr + b_idx * T_len + t) != 0
        if is_nd:
            arc_sal = neg_inf
            arc_val = zero_c
            if REM_CAP > 0:
                tl.store(ARC_VAL_ptr + arc_vbase + c_offs, tl.zeros((BLOCK_CAP,), dtype=tl.int8), mask=c_mask)
        seg_s = tl.load(SEG_ptr + b_idx * T_len + t)

        if REM_CAP > 0:
            j_ev = t - W_EFF
            if j_ev >= 0:
                kf = tl.load(KFIN_ptr + bh_idx * T_len + j_ev)
                if (j_ev >= (seg_s + S_EFF)) & (kf != 0):
                    sal_j = tl.load(KSAL_ptr + bh_idx * T_len + j_ev).to(tl.float32)
                    sal_for_min = tl.where(c_mask, arc_sal, float("inf"))
                    min_idx = tl.argmin(sal_for_min, axis=0)
                    is_min = c_offs == min_idx
                    arc_sal_fin = tl.where(arc_val, arc_sal, 0.0)
                    min_sal = tl.sum(tl.where(is_min, arc_sal_fin, 0.0), axis=0)
                    min_occ = tl.sum(tl.where(is_min, arc_val.to(tl.int32), 0), axis=0) != 0
                    if (~min_occ) | (sal_j > min_sal):
                        kv_off = (bh_idx * T_len + j_ev) * D_K
                        kj = tl.load(K_ptr + kv_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        vj = tl.load(V_ptr + kv_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        slot_off = arc_base + min_idx * D_K + d_offs
                        tl.store(ARC_K_ptr + slot_off, kj, mask=d_mask)
                        tl.store(ARC_V_ptr + slot_off, vj, mask=d_mask)
                        tl.store(ARC_VAL_ptr + arc_vbase + min_idx, tl.full((), 1, dtype=tl.int8))
                        arc_sal = tl.where(is_min, sal_j, arc_sal)
                        arc_val = tl.where(is_min, True, arc_val)

        q_off = (pid_bhg * T_len + t) * D_K + d_offs
        qt = tl.load(Q_ptr + q_off, mask=d_mask, other=0.0).to(tl.float32) * INV_SQRT_D
        m_c = tl.full((), float("-inf"), dtype=tl.float32)
        z_c = tl.zeros((), dtype=tl.float32)
        o_c = tl.zeros((BLOCK_D,), dtype=tl.float32)

        # Tiled coalesced local sliding window [max(seg_s, t - W_EFF + 1) .. t] (BLOCK_C = 64).
        l_start = tl.maximum(seg_s, t - W_EFF + 1)
        for pos0 in range(0, W_EFF, 64):
            p_idx = (t - W_EFF + 1) + pos0 + c_blk
            pm = (p_idx >= l_start) & (p_idx <= t)
            p_safe = tl.where(pm, p_idx, 0)
            kf_blk = tl.load(KFIN_ptr + bh_idx * T_len + p_safe, mask=pm, other=0) != 0
            ok_blk = pm & kf_blk
            if tl.sum(ok_blk.to(tl.int32), axis=0) > 0:
                kv_2d = (bh_idx * T_len + p_safe[:, None]) * D_K + d_offs[None, :]
                k_blk = tl.load(K_ptr + kv_2d, mask=ok_blk[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                v_blk = tl.load(V_ptr + kv_2d, mask=ok_blk[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                sc_blk = tl.sum(k_blk * qt[None, :], axis=1)
                sc_blk = tl.where(ok_blk, sc_blk, float("-inf"))
                mb = tl.max(sc_blk, axis=0)
                m_new = tl.maximum(m_c, mb)
                m_c_s = tl.where(z_c > 0.0, m_c, m_new)
                ac = tl.where(z_c > 0.0, tl.exp(m_c_s - m_new), 0.0)
                sc_s = tl.where(ok_blk, sc_blk, m_new)
                wt_blk = tl.where(ok_blk, tl.exp(sc_s - m_new), 0.0)
                z_c = ac * z_c + tl.sum(wt_blk, axis=0)
                o_c = ac * o_c + tl.sum(wt_blk[:, None] * v_blk, axis=0)
                m_c = m_new

        # Disjoint document sinks [seg_s .. seg_s + S_EFF - 1] with (t - sp) >= W_EFF.
        for si in range(0, S_EFF):
            sp = seg_s + si
            if (sp <= t) & ((t - sp) >= W_EFF):
                kf_s = tl.load(KFIN_ptr + bh_idx * T_len + sp)
                if kf_s != 0:
                    kv_s = (bh_idx * T_len + sp) * D_K + d_offs
                    ks = tl.load(K_ptr + kv_s, mask=d_mask, other=0.0).to(tl.float32)
                    vs = tl.load(V_ptr + kv_s, mask=d_mask, other=0.0).to(tl.float32)
                    sc = tl.sum(qt * ks, axis=0)
                    m_new = tl.maximum(m_c, sc)
                    m_c_s = tl.where(z_c > 0.0, m_c, m_new)
                    ac = tl.where(z_c > 0.0, tl.exp(m_c_s - m_new), 0.0)
                    wt = tl.exp(sc - m_new)
                    z_c = ac * z_c + wt
                    o_c = ac * o_c + wt * vs
                    m_c = m_new

        # Tiled coalesced archive online softmax (BLOCK_C = 64).
        for c0 in range(0, REM_CAP, 64):
            c_idx = c0 + c_blk
            cm = c_idx < REM_CAP
            occ_blk = tl.load(ARC_VAL_ptr + arc_vbase + c_idx, mask=cm, other=0) != 0
            if tl.sum(occ_blk.to(tl.int32), axis=0) > 0:
                slot_2d = arc_base + c_idx[:, None] * D_K + d_offs[None, :]
                k_blk = tl.load(ARC_K_ptr + slot_2d, mask=cm[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                v_blk = tl.load(ARC_V_ptr + slot_2d, mask=cm[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                sc_blk = tl.sum(k_blk * qt[None, :], axis=1)
                sc_blk = tl.where(occ_blk, sc_blk, float("-inf"))
                mb = tl.max(sc_blk, axis=0)
                m_new = tl.maximum(m_c, mb)
                m_c_s = tl.where(z_c > 0.0, m_c, m_new)
                ac = tl.where(z_c > 0.0, tl.exp(m_c_s - m_new), 0.0)
                sc_s = tl.where(occ_blk, sc_blk, m_new)
                wt_blk = tl.where(occ_blk, tl.exp(sc_s - m_new), 0.0)
                z_c = ac * z_c + tl.sum(wt_blk, axis=0)
                o_c = ac * o_c + tl.sum(wt_blk[:, None] * v_blk, axis=0)
                m_c = m_new

        out_vec = tl.where(z_c > 0.0, o_c / tl.maximum(z_c, 1e-38), 0.0)
        tl.store(OUT_ptr + q_off, out_vec, mask=d_mask)
'''


def can_use_triton_adaptive_bounded_v80(q: Tensor, rem_cap: int) -> bool:
    """Return True iff real CUDA FP32/BF16/FP16 execution with Triton is active for bounded archive."""
    if _is_fake_mode_active() or (not q.is_cuda) or (q.dtype == torch.float64) or rem_cap > 2048:
        return False
    return _load_triton_source_module_v80("ab_archive", TRITON_ADAPTIVE_BOUNDED_KERNEL_SRC) is not None


def triton_adaptive_bounded_v80(
    q_safe: Tensor,       # [B, H_kv, G_rep, T, D] FP32 contiguous
    k_safe: Tensor,       # [B, H_kv, T, D] FP32 contiguous
    v_safe: Tensor,       # [B, H_kv, T, D] FP32 contiguous
    k_fin: Tensor,        # [B, H_kv, T] bool contiguous
    k_sal: Tensor,        # [B, H_kv, T] FP32 contiguous
    seg_start: Tensor,    # [B, T] int64 contiguous
    is_new_doc: Tensor,   # [B, T] bool contiguous
    *,
    w_eff: int,
    s_eff: int,
    rem_cap: int,
    inv_sqrt_d: float,
    use_cuda_graph: bool = True,
    triton_mod: Any | None = None,
) -> Tensor:
    """Launch resident 1-kernel Triton ``adaptive_bounded`` megakernel (with CUDA Graph replay on CUDA)."""
    mod = (
        _load_triton_source_module_v80("ab_archive", TRITON_ADAPTIVE_BOUNDED_KERNEL_SRC)
        if triton_mod is None
        else triton_mod
    )
    if mod is None:
        raise RuntimeError("Triton adaptive_bounded kernel module is unavailable on this runtime")
    if q_safe.ndim != 5 or k_safe.ndim != 4 or v_safe.ndim != 4:
        raise ValueError(
            f"Expected 5D q and 4D k/v, got q={tuple(q_safe.shape)}, k={tuple(k_safe.shape)}, v={tuple(v_safe.shape)}"
        )
    bsz, h_kv, g_rep, t_len, d_k = (
        int(q_safe.size(0)),
        int(q_safe.size(1)),
        int(q_safe.size(2)),
        int(q_safe.size(3)),
        int(q_safe.size(4)),
    )
    if q_safe.dtype != k_safe.dtype or q_safe.dtype != v_safe.dtype or q_safe.dtype not in (
        torch.float32,
        torch.bfloat16,
        torch.float16,
    ):
        raise ValueError(
            f"q_safe, k_safe, v_safe must share identical FP32/BF16/FP16 dtype, "
            f"got {q_safe.dtype}, {k_safe.dtype}, {v_safe.dtype}"
        )
    dev = q_safe.device
    if (
        tuple(k_safe.shape) != (bsz, h_kv, t_len, d_k)
        or tuple(v_safe.shape) != (bsz, h_kv, t_len, d_k)
        or tuple(k_fin.shape) != (bsz, h_kv, t_len)
        or tuple(k_sal.shape) != (bsz, h_kv, t_len)
        or tuple(seg_start.shape) != (bsz, t_len)
        or tuple(is_new_doc.shape) != (bsz, t_len)
        or k_safe.device != dev
        or v_safe.device != dev
        or k_fin.device != dev
        or k_sal.device != dev
        or seg_start.device != dev
        or is_new_doc.device != dev
    ):
        raise ValueError("Shape or device mismatch in triton_adaptive_bounded_v80 inputs")
    w_i = _validate_int_strict(w_eff, "w_eff", min_val=0)
    s_i = _validate_int_strict(s_eff, "s_eff", min_val=0)
    rc_i = _validate_int_strict(rem_cap, "rem_cap", min_val=0)

    q_c = q_safe.contiguous()
    k_c = k_safe.contiguous()
    v_c = v_safe.contiguous()
    kf_c = k_fin.to(dtype=torch.int8).contiguous()
    ks_c = k_sal.to(dtype=torch.float32).contiguous()
    seg_c = seg_start.to(dtype=torch.int64).contiguous()
    nd_c = is_new_doc.to(dtype=torch.int8).contiguous()

    block_d = max(16, _next_pow2(d_k))
    block_cap = max(16, _next_pow2(max(1, rc_i)))
    grid = (bsz * h_kv * g_rep,)

    def _run_kernel(
        _q: Tensor, _k: Tensor, _v: Tensor, _kf: Tensor, _ks: Tensor, _seg: Tensor, _nd: Tensor
    ) -> tuple[Tensor]:
        arc_k = torch.zeros((bsz, h_kv, g_rep, max(1, rc_i), d_k), device=dev, dtype=torch.float32)
        arc_v = torch.zeros((bsz, h_kv, g_rep, max(1, rc_i), d_k), device=dev, dtype=torch.float32)
        arc_val = torch.zeros((bsz, h_kv, g_rep, max(1, rc_i)), device=dev, dtype=torch.int8)
        out = torch.empty((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=torch.float32)
        mod._triton_adaptive_bounded_kernel[grid](
            _q, _k, _v, _kf, _ks, _seg, _nd, arc_k, arc_v, arc_val, out,
            t_len,
            W_EFF=w_i,
            S_EFF=s_i,
            REM_CAP=rc_i,
            BLOCK_CAP=block_cap,
            H_KV=h_kv,
            G_REP=g_rep,
            D_K=d_k,
            BLOCK_D=block_d,
            INV_SQRT_D=float(inv_sqrt_d),
            num_warps=1,
        )
        return (out,)

    g_key = ("ab_archive", str(dev), str(q_safe.dtype), bsz, h_kv, g_rep, t_len, d_k, w_i, s_i, rc_i, float(inv_sqrt_d))
    (out_t,) = _GLOBAL_CUDA_GRAPH_CACHE.run_or_capture(
        g_key,
        (q_c, k_c, v_c, kf_c, ks_c, seg_c, nd_c),
        _run_kernel,
        enable_graph=use_cuda_graph and (triton_mod is None),
    )
    return out_t
