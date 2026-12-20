# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Embedded runtime-scalar 64-bit-indexed Triton kernels + SHA-256 verified loader (N01-N03)."""

from __future__ import annotations

import hashlib
import importlib.util
import tempfile
from pathlib import Path
from typing import Any

from chord_v80.hub.json_strict import atomic_write_text

TRITON_BYTE_GKD_KERNEL_SRC = """
import triton
import triton.language as tl


@triton.jit
def _triton_byte_bucket_prob_tile_kernel(
    logits_ptr,
    lse_ptr,
    bucket_ptr,
    out_prob_ptr,
    n_rows,
    v_tile,
    stride_lm,
    stride_pm,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    row64 = row.to(tl.int64)
    slm64 = stride_lm.to(tl.int64)
    spm64 = stride_pm.to(tl.int64)
    lse = tl.load(lse_ptr + row64).to(tl.float64)
    offs = tl.arange(0, BLOCK_V)
    for start in range(0, v_tile, BLOCK_V):
        idx = start + offs
        mask = idx < v_tile
        idx64 = idx.to(tl.int64)
        z = tl.load(logits_ptr + row64 * slm64 + idx64, mask=mask, other=-1.0e30).to(tl.float64)
        bkt_raw = tl.load(bucket_ptr + idx64, mask=mask, other=258).to(tl.int64)
        bkt = tl.where((bkt_raw >= 0) & (bkt_raw < 259), bkt_raw, 258)
        prob = tl.where(mask, tl.exp(z - lse), 0.0)
        tl.atomic_add(out_prob_ptr + row64 * spm64 + bkt, prob, mask=mask)


@triton.jit
def _triton_syntax_margin_tile_kernel(
    z_base_ptr,
    z_edit_ptr,
    win_id_ptr,
    win_base_ptr,
    win_edit_ptr,
    out_min_margin_ptr,
    out_min_rem_ptr,
    n_rows,
    v_tile,
    col_offset,
    stride_zm,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    row64 = row.to(tl.int64)
    szm64 = stride_zm.to(tl.int64)
    wid = tl.load(win_id_ptr + row64).to(tl.int64)
    wb = tl.load(win_base_ptr + row64).to(tl.float64)
    we = tl.load(win_edit_ptr + row64).to(tl.float64)
    offs = tl.arange(0, BLOCK_V)
    best_m = tl.full((), float("inf"), dtype=tl.float64)
    best_r = tl.full((), float("inf"), dtype=tl.float64)
    for start in range(0, v_tile, BLOCK_V):
        idx = start + offs
        idx64 = idx.to(tl.int64)
        g_idx = col_offset.to(tl.int64) + idx64
        mask = (idx < v_tile) & (g_idx != wid)
        zb = tl.load(z_base_ptr + row64 * szm64 + idx64, mask=mask, other=-1.0e30).to(tl.float64)
        ze = tl.load(z_edit_ptr + row64 * szm64 + idx64, mask=mask, other=-1.0e30).to(tl.float64)
        inf64 = tl.full((BLOCK_V,), float("inf"), dtype=tl.float64)
        m_v = tl.where(mask, wb - zb, inf64)
        rem_v = tl.where(mask, we - ze, inf64)
        best_m = tl.minimum(best_m, tl.min(m_v, axis=0))
        best_r = tl.minimum(best_r, tl.min(rem_v, axis=0))
    tl.store(out_min_margin_ptr + row64, best_m)
    tl.store(out_min_rem_ptr + row64, best_r)
"""

_COMPILED_TRITON_MOD: Any = None


def get_triton_byte_gkd_mod_v80() -> Any:
    """Atomically materialize, SHA-256 verify, and load Triton byte-GKD kernels (N03)."""
    global _COMPILED_TRITON_MOD
    if _COMPILED_TRITON_MOD is not None:
        return _COMPILED_TRITON_MOD

    expected_sha = hashlib.sha256(TRITON_BYTE_GKD_KERNEL_SRC.encode("utf-8")).hexdigest()
    tmp_path = Path(tempfile.gettempdir()) / f"chord_v80_byte_gkd_{expected_sha[:16]}.py"
    if not tmp_path.is_file() or hashlib.sha256(tmp_path.read_bytes()).hexdigest() != expected_sha:
        atomic_write_text(tmp_path, TRITON_BYTE_GKD_KERNEL_SRC)
    if hashlib.sha256(tmp_path.read_bytes()).hexdigest() != expected_sha:
        raise RuntimeError(f"Triton kernel source integrity check failed at {tmp_path}")
    spec = importlib.util.spec_from_file_location(f"_chord_v80_byte_gkd_{expected_sha[:16]}", str(tmp_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load Triton module spec from {tmp_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _COMPILED_TRITON_MOD = mod
    return mod
