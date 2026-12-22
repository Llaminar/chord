# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Fused Triton KV-append and dyadic tree-update dispatchers with automatic PyTorch fallback."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from chord_v80.dense_bridge_decode.triton_tree_src import (
    _load_triton_tree_module_v80,
    can_use_triton_tree_v80,
)

if TYPE_CHECKING:
    from chord_v80.dense_bridge_decode.cache import IncrementalLayerTreeStateV80

__all__ = [
    "triton_append_kv_step1_v80",
    "triton_compute_leaf_range_v80",
    "triton_merge_parent_range_v80",
]

_TINY_F32: float = float(torch.finfo(torch.float32).tiny)


def _resolve_row_range_v80(row_slice: slice, batch_size: int) -> tuple[int, int] | None:
    start, stop, step = row_slice.indices(batch_size)
    if step != 1:
        return None
    if stop <= start:
        return start, 0
    return start, stop - start


@torch.no_grad()
def triton_append_kv_step1_v80(
    state: IncrementalLayerTreeStateV80,
    k_kv: Tensor,
    v_kv: Tensor,
    *,
    valid_mask: Tensor | None = None,
) -> bool:
    """Write 1-token KV across all batch rows & increment ``row_lens_t`` in ONE Triton launch."""
    if not can_use_triton_tree_v80(
        state.k_buf, acc_dtype=state.acc_dtype, page_size=state.page_size, head_dim=state.head_dim
    ):
        return False
    mod = _load_triton_tree_module_v80()
    if mod is None:
        return False
    k_c = k_kv.contiguous()
    v_c = v_kv.contiguous()
    has_vm = valid_mask is not None
    vm_i8 = (
        valid_mask.to(device=state.device, dtype=torch.int8).reshape(state.batch_size).contiguous()
        if valid_mask is not None
        else state.row_lens_t
    )
    mod._triton_append_kv_step1_kernel[(state.batch_size,)](
        k_c, v_c, state.k_buf, state.v_buf, state.row_lens_t, vm_i8,
        state.num_kv_heads, state.max_seq_len,
        HAS_VM=has_vm, D_HEAD=state.head_dim, num_warps=4,
    )
    return True


@torch.no_grad()
def triton_compute_leaf_range_v80(
    state: IncrementalLayerTreeStateV80,
    row_slice: slice,
    p0: int,
    p1: int,
) -> bool:
    """Compute exact leaf metadata (and boundary ``c_cent_hi`` if ``min_cross_level == 0``) on GPU."""
    n_p = int(p1) - int(p0)
    if n_p <= 0:
        return True
    if not can_use_triton_tree_v80(
        state.k_buf, acc_dtype=state.acc_dtype, page_size=state.page_size, head_dim=state.head_dim
    ):
        return False
    rr = _resolve_row_range_v80(row_slice, state.batch_size)
    if rr is None:
        return False
    row_base, b_s = rr
    if b_s <= 0:
        return True
    mod = _load_triton_tree_module_v80()
    if mod is None:
        return False
    const_i8 = state.is_exact_const.view(torch.int8)
    mod._triton_tree_leaf_kernel[(b_s * state.num_kv_heads, n_p)](
        state.k_buf, state.v_buf,
        state.counts, state.k_min, state.k_max, state.k_mean, state.v_sum, state.radius, const_i8,
        row_base, int(p0), state.sink_len, state.max_seq_len, state.num_kv_heads, state.n_nodes,
        float(state.gamma_r),
        PAGE_SZ=state.page_size, D_HEAD=state.head_dim, TINY_F32=_TINY_F32, num_warps=8,
    )
    if state.min_cross_level == 0 and state.n_cross_nodes > 0:
        tile_d = 32
        n_tiles = (state.head_dim // tile_d) ** 2
        tok_lim = state.sink_len + int(p1) * state.page_size
        mod._triton_tree_cross_boundary_kernel[(b_s * state.num_kv_heads, n_p, n_tiles)](
            state.k_buf, state.v_buf, state.counts, state.k_min, state.k_max, state.k_mean, state.c_cent_hi,
            row_base, 0, int(p0), state.cross_start_offset, state.sink_len, state.page_size, tok_lim,
            state.max_seq_len, state.num_kv_heads, state.n_nodes, state.n_cross_nodes,
            D_HEAD=state.head_dim, TILE_D=tile_d, BLOCK_T=min(16, state.page_size), num_warps=4,
        )
    return True


@torch.no_grad()
def triton_merge_parent_range_v80(
    state: IncrementalLayerTreeStateV80,
    row_slice: slice,
    lvl: int,
    par0: int,
    par1: int,
    n_valid_leaves: int,
) -> bool:
    """Merge parent range ``[par0, par1)`` at ``lvl >= 1`` (metadata + tiled ``c_cent_hi``) on GPU."""
    n_par = int(par1) - int(par0)
    if n_par <= 0:
        return True
    if not can_use_triton_tree_v80(
        state.k_buf, acc_dtype=state.acc_dtype, page_size=state.page_size, head_dim=state.head_dim
    ):
        return False
    rr = _resolve_row_range_v80(row_slice, state.batch_size)
    if rr is None:
        return False
    row_base, b_s = rr
    if b_s <= 0:
        return True
    mod = _load_triton_tree_module_v80()
    if mod is None:
        return False
    c_off = state.level_offsets[int(lvl) - 1]
    p_off = state.level_offsets[int(lvl)]
    const_i8 = state.is_exact_const.view(torch.int8)
    mod._triton_tree_parent_meta_kernel[(b_s * state.num_kv_heads, n_par)](
        state.counts, state.k_min, state.k_max, state.k_mean, state.v_sum, state.radius, const_i8,
        row_base, c_off, p_off, int(par0), state.num_kv_heads, state.n_nodes, float(state.gamma_r),
        D_HEAD=state.head_dim, TINY_F32=_TINY_F32, num_warps=4,
    )
    if int(lvl) >= state.min_cross_level and state.n_cross_nodes > 0:
        tile_d = 32
        n_tiles = (state.head_dim // tile_d) ** 2
        if int(lvl) == state.min_cross_level:
            span_tok = state.page_size << int(lvl)
            tok_lim = state.sink_len + int(n_valid_leaves) * state.page_size
            mod._triton_tree_cross_boundary_kernel[(b_s * state.num_kv_heads, n_par, n_tiles)](
                state.k_buf, state.v_buf, state.counts, state.k_min, state.k_max, state.k_mean, state.c_cent_hi,
                row_base, p_off, int(par0), state.cross_start_offset, state.sink_len, span_tok, tok_lim,
                state.max_seq_len, state.num_kv_heads, state.n_nodes, state.n_cross_nodes,
                D_HEAD=state.head_dim, TILE_D=tile_d, BLOCK_T=16, num_warps=4,
            )
        else:
            mod._triton_tree_cross_chan_kernel[(b_s * state.num_kv_heads, n_par, n_tiles)](
                state.counts, state.k_min, state.k_max, state.k_mean, state.v_sum, state.c_cent_hi,
                row_base, c_off, p_off, int(par0), state.cross_start_offset,
                state.num_kv_heads, state.n_nodes, state.n_cross_nodes,
                D_HEAD=state.head_dim, TILE_D=tile_d, num_warps=4,
            )
    return True
