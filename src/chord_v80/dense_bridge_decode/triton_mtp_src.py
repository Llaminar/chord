# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Tensor-Core Triton Shared-Basis MTP & Indirect-Gather Vocab-Sliced LM Kernels (0 .f64, 0/0/0 spills)."""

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
    "TRITON_MTP_KERNEL_SRC",
    "can_use_triton_mtp_v80",
]

_TRITON_MTP_MOD_CACHE: dict[tuple[str, bool], Any] = {}

TRITON_MTP_KERNEL_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _triton_mtp_shared_u_kernel(
    H_ptr, LOW_ptr, U_ptr, HPRED_ptr,
    Gamma, R_dim, D_model,
    BLOCK_G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_IEEE: tl.constexpr,
):
    """Fused Tensor-Core H_pred[b, k, d] = h[b, d] + low[b, k, :] @ U[d, :].T (shared U loaded ONCE)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    b_idx = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    pid_g = tl.program_id(2).to(tl.int64)

    g64, r64, d64 = z64 + Gamma, z64 + R_dim, z64 + D_model
    g_offs = pid_g * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    r_ar = tl.arange(0, BLOCK_R).to(tl.int64)
    g_ok, d_ok = g_offs < g64, d_offs < d64

    acc = tl.zeros((BLOCK_G, BLOCK_D), dtype=tl.float32)
    low_base = b_idx * g64 * r64
    for r0 in range(0, R_dim, BLOCK_R):
        r_offs = (z64 + r0) + r_ar
        r_ok = r_offs < r64
        low_tile = tl.load(
            LOW_ptr + low_base + g_offs[:, None] * r64 + r_offs[None, :],
            mask=g_ok[:, None] & r_ok[None, :],
            other=0.0,
        )
        u_tile = tl.load(
            U_ptr + d_offs[:, None] * r64 + r_offs[None, :],
            mask=d_ok[:, None] & r_ok[None, :],
            other=0.0,
        )
        if USE_IEEE:
            acc += tl.dot(low_tile.to(tl.float32), tl.trans(u_tile.to(tl.float32)), input_precision="ieee")
        else:
            acc += tl.dot(low_tile, tl.trans(u_tile))

    h_vec = tl.load(H_ptr + b_idx * d64 + d_offs, mask=d_ok, other=0.0)
    h_out = h_vec[None, :] + acc.to(h_vec.dtype)
    out_ptrs = HPRED_ptr + (b_idx * g64 + g_offs[:, None]) * d64 + d_offs[None, :]
    tl.store(out_ptrs, h_out, mask=g_ok[:, None] & d_ok[None, :])


@triton.jit
def _triton_indirect_vocab_gemm_kernel(
    HPRED_ptr, WLM_ptr, BLM_ptr, SUP_IDX_ptr, SUP_VAL_ptr, OUT_ptr,
    Gamma, D_model, C_cap, V_size,
    HAS_BIAS: tl.constexpr,
    HAS_VALID: tl.constexpr,
    SHARED_IDX: tl.constexpr,
    SHARED_VAL: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_IEEE: tl.constexpr,
):
    """Fused Tensor-Core indirect-gather vocab-sliced LM projection (ZERO [C, d] HBM materialization)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    b_idx = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_g = tl.program_id(2).to(tl.int64)

    g64, d64, c64, v64 = z64 + Gamma, z64 + D_model, z64 + C_cap, z64 + V_size
    g_offs = pid_g * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    d_ar = tl.arange(0, BLOCK_D).to(tl.int64)
    g_ok, c_ok = g_offs < g64, c_offs < c64

    idx_base = z64 if SHARED_IDX else b_idx * c64
    tok_raw = tl.load(SUP_IDX_ptr + idx_base + c_offs, mask=c_ok, other=0).to(tl.int64)
    tok_in_v = c_ok & (tok_raw >= 0) & (tok_raw < v64)
    if HAS_VALID:
        val_base = z64 if SHARED_VAL else b_idx * c64
        sv = tl.load(SUP_VAL_ptr + val_base + c_offs, mask=c_ok, other=0) != 0
        tok_ok = tok_in_v & sv
    else:
        tok_ok = tok_in_v
    tok_safe = tl.where(tok_ok, tok_raw, z64)

    acc = tl.zeros((BLOCK_G, BLOCK_C), dtype=tl.float32)
    h_base = b_idx * g64 * d64
    for d0 in range(0, D_model, BLOCK_D):
        d_offs = (z64 + d0) + d_ar
        d_ok = d_offs < d64
        h_tile = tl.load(
            HPRED_ptr + h_base + g_offs[:, None] * d64 + d_offs[None, :],
            mask=g_ok[:, None] & d_ok[None, :],
            other=0.0,
        )
        w_tile = tl.load(
            WLM_ptr + tok_safe[:, None] * d64 + d_offs[None, :],
            mask=tok_ok[:, None] & d_ok[None, :],
            other=0.0,
        )
        if USE_IEEE:
            acc += tl.dot(h_tile.to(tl.float32), tl.trans(w_tile.to(tl.float32)), input_precision="ieee")
        else:
            acc += tl.dot(h_tile, tl.trans(w_tile.to(h_tile.dtype)))

    if HAS_BIAS:
        b_vec = tl.load(BLM_ptr + tok_safe, mask=tok_ok, other=0.0).to(tl.float32)
        acc = acc + b_vec[None, :]

    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    acc = tl.where(tok_ok[None, :], acc, ninf) if HAS_VALID else tl.where(tok_in_v[None, :], acc, ninf)
    out_ptrs = OUT_ptr + (b_idx * g64 + g_offs[:, None]) * c64 + c_offs[None, :]
    tl.store(out_ptrs, acc, mask=g_ok[:, None] & c_ok[None, :])
'''


def can_use_triton_mtp_v80(h: Tensor, basis_u: Tensor, lm_weight: Tensor) -> bool:
    """Return True iff fused Tensor-Core MTP + indirect-gather LM kernels are admissible."""
    if _is_fake_mode_active():
        return False
    allowed = (torch.bfloat16, torch.float16, torch.float32)
    if h.dtype not in allowed or basis_u.dtype not in allowed or lm_weight.dtype not in allowed:
        return False
    interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    is_real_cuda = h.is_cuda and (h.device.type == "cuda") and torch.cuda.is_available()
    if not (is_real_cuda or interpret):
        return False
    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401
    except Exception:
        return False
    return True


def _load_triton_mtp_module_v80() -> Any | None:
    """Materialize content-hashed TRITON_MTP_KERNEL_SRC on disk so Triton can inspect source."""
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
    key = hashlib.sha256(TRITON_MTP_KERNEL_SRC.encode("utf-8")).hexdigest()[:24]
    cached = _TRITON_MTP_MOD_CACHE.get((key, interpret))
    if cached is not None:
        return cached
    cache_dir = Path(tempfile.gettempdir()) / "chord_v80_triton_kernels"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"chord_v80_mtp_{key}.py"
    if not mod_path.exists():
        tmp = cache_dir / f".tmp_{os.getpid()}_{key}.py"
        tmp.write_text(TRITON_MTP_KERNEL_SRC, encoding="utf-8")
        os.replace(tmp, mod_path)
    mod_name = f"_chord_v80_triton_mtp_{key}_{'interp' if interpret else 'jit'}"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_MTP_MOD_CACHE[(key, interpret)] = mod
    return mod
