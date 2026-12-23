# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Fused 1-Launch RoPE + Masked KV-Append & O(1) Logical-Crop / Optional-Scrub Rollback Kernels."""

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
    "TRITON_ROPE_APPEND_SRC",
    "can_use_triton_rope_append_v80",
]

_TRITON_ROPE_MOD_CACHE: dict[tuple[str, bool], Any] = {}


def can_use_triton_rope_append_v80(q: Tensor, k_buf: Tensor, *, head_dim: int) -> bool:
    """Return True iff fused 1-launch RoPE + masked KV append / rollback Triton kernels are admissible."""
    if _is_fake_mode_active():
        return False
    allowed = (torch.bfloat16, torch.float16, torch.float32)
    if q.dtype not in allowed or k_buf.dtype not in allowed:
        return False
    d_half = int(head_dim) // 2
    if head_dim <= 0 or (head_dim % 2) != 0 or (d_half & (d_half - 1)) != 0 or head_dim > 256:
        return False
    interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    is_real_cuda = q.is_cuda and (q.device.type == "cuda") and torch.cuda.is_available()
    if not (is_real_cuda or interpret):
        return False
    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401
    except Exception:
        return False
    return True


TRITON_ROPE_APPEND_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _triton_fused_rope_append_kv_kernel(
    Q_IN_ptr, K_IN_ptr, V_IN_ptr,
    COS_ptr, SIN_ptr,
    Q_OUT_ptr, K_BUF_ptr, V_BUF_ptr,
    ROW_LENS_ptr, VM_ptr, REL_POS_ptr,
    T_new, H_q, H_kv, Max_T,
    HAS_VM: tl.constexpr,
    SHARED_CS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    D_HALF: tl.constexpr,
):
    """1-launch fused half-rotate RoPE(Q, K) + masked/unmasked KV append (nw=1, 0 st.shared, 0 .f64)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_h = tl.program_id(0).to(tl.int64)
    pid_tb = tl.program_id(1).to(tl.int64)
    hq64, hkv64, t_new64, max_t64 = z64 + H_q, z64 + H_kv, z64 + T_new, z64 + Max_T
    h_tot = hq64 + hkv64
    b_idx = pid_h // h_tot
    h_loc = pid_h % h_tot
    is_q = h_loc < hq64
    d_h64 = z64 + (2 * D_HALF)
    dh_offs = tl.arange(0, D_HALF).to(tl.int64)
    t_base = pid_tb * BLOCK_T

    p0 = z64 if is_q else tl.load(ROW_LENS_ptr + b_idx).to(tl.int64)
    cs_b = z64 if SHARED_CS else b_idx
    for dt in range(0, BLOCK_T):
        t_idx = t_base + dt
        if t_idx < t_new64:
            bt_o = b_idx * t_new64 + t_idx
            do_w = True
            rel = t_idx
            if HAS_VM:
                do_w = tl.load(VM_ptr + bt_o) != 0
                rel = tl.load(REL_POS_ptr + bt_o).to(tl.int64)
            cs_base = (cs_b * t_new64 + t_idx) * d_h64
            c0 = tl.load(COS_ptr + cs_base + dh_offs).to(tl.float32)
            s0 = tl.load(SIN_ptr + cs_base + dh_offs).to(tl.float32)
            c1 = tl.load(COS_ptr + cs_base + D_HALF + dh_offs).to(tl.float32)
            s1 = tl.load(SIN_ptr + cs_base + D_HALF + dh_offs).to(tl.float32)
            if is_q:
                q_base = ((b_idx * hq64 + h_loc) * t_new64 + t_idx) * d_h64
                q0 = tl.load(Q_IN_ptr + q_base + dh_offs).to(tl.float32)
                q1 = tl.load(Q_IN_ptr + q_base + D_HALF + dh_offs).to(tl.float32)
                tl.store(Q_OUT_ptr + q_base + dh_offs, q0 * c0 - q1 * s0)
                tl.store(Q_OUT_ptr + q_base + D_HALF + dh_offs, q1 * c1 + q0 * s1)
            else:
                dst_pos = p0 + rel
                if do_w & (dst_pos >= 0) & (dst_pos < max_t64):
                    bhkv = b_idx * hkv64 + (h_loc - hq64)
                    src_b = (bhkv * t_new64 + t_idx) * d_h64
                    dst_b = (bhkv * max_t64 + dst_pos) * d_h64
                    k0 = tl.load(K_IN_ptr + src_b + dh_offs).to(tl.float32)
                    k1 = tl.load(K_IN_ptr + src_b + D_HALF + dh_offs).to(tl.float32)
                    tl.store(K_BUF_ptr + dst_b + dh_offs, k0 * c0 - k1 * s0)
                    tl.store(K_BUF_ptr + dst_b + D_HALF + dh_offs, k1 * c1 + k0 * s1)
                    tl.store(V_BUF_ptr + dst_b + dh_offs, tl.load(V_IN_ptr + src_b + dh_offs))
                    tl.store(V_BUF_ptr + dst_b + D_HALF + dh_offs, tl.load(V_IN_ptr + src_b + D_HALF + dh_offs))


@triton.jit
def _triton_append_kv_masked_kernel(
    K_NEW_ptr, V_NEW_ptr, K_BUF_ptr, V_BUF_ptr, ROW_LENS_ptr, VM_ptr, REL_POS_ptr,
    T_new, H_kv, Max_T,
    HAS_VM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    D_HEAD: tl.constexpr,
):
    """2D-parallel (B*H_kv, cdiv(T_new, BLOCK_T)) masked/unmasked KV append (nw=1, 0 st.shared, 0 .f64)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_tb = tl.program_id(1).to(tl.int64)
    h_kv64, t_new64, max_t64 = z64 + H_kv, z64 + T_new, z64 + Max_T
    b_idx = pid_bh // h_kv64
    p0 = tl.load(ROW_LENS_ptr + b_idx).to(tl.int64)
    t_base = pid_tb * BLOCK_T
    d_offs = tl.arange(0, D_HEAD).to(tl.int64)
    for dt in range(0, BLOCK_T):
        t_idx = t_base + dt
        if t_idx < t_new64:
            do_w = True
            rel = t_idx
            if HAS_VM:
                vm_o = b_idx * t_new64 + t_idx
                do_w = tl.load(VM_ptr + vm_o) != 0
                rel = tl.load(REL_POS_ptr + vm_o).to(tl.int64)
            dst_pos = p0 + rel
            if do_w & (dst_pos >= 0) & (dst_pos < max_t64):
                src_o = (pid_bh * t_new64 + t_idx) * D_HEAD + d_offs
                dst_o = (pid_bh * max_t64 + dst_pos) * D_HEAD + d_offs
                tl.store(K_BUF_ptr + dst_o, tl.load(K_NEW_ptr + src_o))
                tl.store(V_BUF_ptr + dst_o, tl.load(V_NEW_ptr + src_o))


@triton.jit
def _triton_rollback_kv_tree_kernel(
    K_BUF_ptr, V_BUF_ptr,
    CNT_ptr, KMIN_ptr, KMAX_ptr, KMEAN_ptr, VSUM_ptr, RAD_ptr, CONST_ptr, CCENT_HI_ptr,
    LVL_OFF_ptr, ROW_LENS_ptr, ROW_LEAVES_ptr, TARGET_LENS_ptr,
    Sink_len, Page_sz, Max_T, H_kv, Num_levels, N_nodes, N_cross, Cross_start_off, Min_cross_lvl,
    ZERO_KV: tl.constexpr,
    D_HEAD: tl.constexpr,
):
    """Single-warp per batch row: O(1) logical crop (ZERO_KV=False) or O(Delta_T) full scrub (ZERO_KV=True)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    zero = tl.full((), 0.0, dtype=tl.float32)
    b_idx = tl.program_id(0).to(tl.int64)
    sink64, page64, max_t64 = z64 + Sink_len, z64 + Page_sz, z64 + Max_T
    h_kv64, n_nodes64, n_cross64, cross_off64 = z64 + H_kv, z64 + N_nodes, z64 + N_cross, z64 + Cross_start_off
    d_offs = tl.arange(0, D_HEAD).to(tl.int64)
    z_vec_f32 = tl.zeros((D_HEAD,), dtype=tl.float32)

    cur_len = tl.minimum(tl.maximum(tl.load(ROW_LENS_ptr + b_idx).to(tl.int64), z64), max_t64)
    cur_leaves = tl.load(ROW_LEAVES_ptr + b_idx).to(tl.int64)
    tgt_raw = tl.load(TARGET_LENS_ptr + b_idx).to(tl.int64)
    tgt_len = tl.minimum(tl.maximum(tgt_raw, z64), cur_len)
    new_leaves = tl.minimum(tl.maximum(tgt_len - sink64, z64) // page64, cur_leaves)

    if ZERO_KV:
        n_drop = cur_len - tgt_len
        if n_drop > 0:
            for dt in range(0, n_drop):
                pos = tgt_len + dt
                for h_idx in range(0, H_kv):
                    bh = b_idx * h_kv64 + h_idx
                    kv_o = (bh * max_t64 + pos) * D_HEAD + d_offs
                    tl.store(K_BUF_ptr + kv_o, z_vec_f32)
                    tl.store(V_BUF_ptr + kv_o, z_vec_f32)

        if cur_leaves > new_leaves:
            for lvl in range(0, Num_levels):
                p_start = new_leaves >> lvl
                p_end = cur_leaves >> lvl
                n_clr = p_end - p_start
                if n_clr > 0:
                    l_off = tl.load(LVL_OFF_ptr + lvl).to(tl.int64)
                    for p_rel in range(0, n_clr):
                        nid = l_off + p_start + p_rel
                        if (nid >= 0) & (nid < n_nodes64):
                            c_slot = nid - cross_off64
                            do_cross = (lvl >= Min_cross_lvl) & (n_cross64 > 0) & (c_slot >= 0) & (c_slot < n_cross64)
                            for h_idx in range(0, H_kv):
                                bh = b_idx * h_kv64 + h_idx
                                s_o = bh * n_nodes64 + nid
                                v_o = s_o * D_HEAD + d_offs
                                tl.store(CNT_ptr + s_o, zero)
                                tl.store(KMIN_ptr + v_o, z_vec_f32)
                                tl.store(KMAX_ptr + v_o, z_vec_f32)
                                tl.store(KMEAN_ptr + v_o, z_vec_f32)
                                tl.store(VSUM_ptr + v_o, z_vec_f32)
                                tl.store(RAD_ptr + s_o, zero)
                                tl.store(CONST_ptr + s_o, tl.full((), 1, dtype=tl.int8))
                                if do_cross:
                                    c_base = (bh * n_cross64 + c_slot) * D_HEAD * D_HEAD
                                    for r_i in range(0, D_HEAD):
                                        tl.store(CCENT_HI_ptr + c_base + r_i * D_HEAD + d_offs, z_vec_f32)

    tl.store(ROW_LENS_ptr + b_idx, tgt_len)
    tl.store(ROW_LEAVES_ptr + b_idx, new_leaves)
'''


def _load_triton_rope_append_module_v80() -> Any | None:
    """Materialize content-hashed TRITON_ROPE_APPEND_SRC on disk so Triton can inspect source."""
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
    key = hashlib.sha256(TRITON_ROPE_APPEND_SRC.encode("utf-8")).hexdigest()[:24]
    cached = _TRITON_ROPE_MOD_CACHE.get((key, interpret))
    if cached is not None:
        return cached
    cache_dir = Path(tempfile.gettempdir()) / "chord_v80_triton_kernels"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"chord_v80_rope_append_{key}.py"
    if not mod_path.exists():
        tmp = cache_dir / f".tmp_{os.getpid()}_{key}.py"
        tmp.write_text(TRITON_ROPE_APPEND_SRC, encoding="utf-8")
        os.replace(tmp, mod_path)
    mod_name = f"_chord_v80_rope_append_{key}_{'interp' if interpret else 'jit'}"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_ROPE_MOD_CACHE[(key, interpret)] = mod
    return mod
