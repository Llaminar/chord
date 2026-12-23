# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Resident Zero-FP64 GQA Split Attention Dispatcher (K2a Exact + K2b Closed + K2c L2 Merge)."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from chord_v80.dense_bridge.adaptive_frontier import AdaptiveFrontierV80
from chord_v80.dense_bridge_decode.triton_resident_attn_src import (
    _load_triton_k2_module_v80,
    can_use_triton_k2_v80,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

if TYPE_CHECKING:
    from chord_v80.dense_bridge_decode.cache import IncrementalLayerTreeStateV80

__all__ = [
    "clear_k2_workspace_cache_v80",
    "triton_k2_resident_attn_v80",
]

_K2_WS_LOCK = threading.Lock()
_K2_WS_CACHE: dict[tuple[str, int, int, int, int], tuple[Tensor, Tensor, Tensor, Tensor]] = {}


def _allocate_k2_workspace(
    device: torch.device,
    n_ctrs: int,
    block_dv: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Allocate a fresh 32-canonical-partial L2-resident workspace tuple (0 atomic counters!)."""
    slots = int(n_ctrs) * 32 * 16
    part_m = torch.empty((slots,), device=device, dtype=torch.float32)
    part_z = torch.empty((slots,), device=device, dtype=torch.float32)
    part_y = torch.empty((slots, int(block_dv)), device=device, dtype=torch.float32)
    part_v = torch.empty((slots,), device=device, dtype=torch.int32)
    return (part_m, part_z, part_y, part_v)


def clear_k2_workspace_cache_v80(*, _clear_graphs: bool = True) -> None:
    """Release cached K2 split-reduction buffers and coordinate decode CUDA Graph invalidation."""
    if _clear_graphs:
        from chord_v80.dense_bridge_decode.triton_decode_kernels import clear_decode_cuda_graph_cache_v80

        clear_decode_cuda_graph_cache_v80(_clear_k2_ws=False)
    with _K2_WS_LOCK:
        if _K2_WS_CACHE and (not _is_fake_mode_active()) and torch.cuda.is_available():
            for dev_idx in sorted({k[1] for k in _K2_WS_CACHE if k[0] == "cuda" and k[1] >= 0}):
                torch.cuda.synchronize(dev_idx)
        _K2_WS_CACHE.clear()


def _get_k2_workspace(
    device: torch.device,
    n_ctrs: int,
    block_dv: int,
    *,
    stream_id: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Stream-isolated split-K2 workspace (always allocates graph-private buffers during CUDA Graph capture)."""
    is_cuda = device.type == "cuda" and (not _is_fake_mode_active()) and torch.cuda.is_available()
    if is_cuda and torch.cuda.is_current_stream_capturing():
        return _allocate_k2_workspace(device, n_ctrs, block_dv)
    if stream_id is not None:
        sid = int(stream_id)
    elif is_cuda:
        sid = int(getattr(torch.cuda.current_stream(device=device), "cuda_stream", 0))
    else:
        sid = int(threading.get_ident())
    dev_idx = (
        int(device.index)
        if device.index is not None
        else (int(torch.cuda.current_device()) if is_cuda else -1)
    )
    key = (device.type, dev_idx, sid, int(n_ctrs), int(block_dv))
    with _K2_WS_LOCK:
        cached = _K2_WS_CACHE.get(key)
        if cached is not None:
            return cached
        ws = _allocate_k2_workspace(device, n_ctrs, block_dv)
        _K2_WS_CACHE[key] = ws
        return ws


@torch.no_grad()
def triton_k2_resident_attn_v80(
    q_sc: Tensor,                     # [B_s, H_q, Q_len, D]
    state: IncrementalLayerTreeStateV80,
    q_pos: Tensor,                    # [B_s, Q_len] int64
    p_hi: Tensor,                     # [B_s, Q_len] int64
    frontier: AdaptiveFrontierV80,
    *,
    head_b_open: Tensor | None = None,
    calib_offset: Tensor | None = None,
    n_shards: int | None = None,
    row_idx: int | None = None,
    return_lse: bool = False,
) -> Tensor | tuple[Tensor, Tensor] | None:
    """Launch zero-FP64 K2 split resident attention (K2a Exact + K2b Closed + K2c L2 Merge)."""
    if q_sc.ndim != 4:
        raise ValueError(f"q_sc must be 4D [B, H_q, Q_len, D], got {tuple(q_sc.shape)}")
    b_sz, h_q, q_len, d_h = (int(q_sc.size(s)) for s in range(4))
    if row_idx is not None and not (0 <= int(row_idx) < state.batch_size):
        raise ValueError(f"row_idx={row_idx} out of [0, {state.batch_size})")
    exp_b = 1 if row_idx is not None else state.batch_size
    if b_sz != exp_b:
        raise ValueError(f"q_sc batch={b_sz} != expected {exp_b}")
    if d_h != state.head_dim:
        raise ValueError(f"q_sc head_dim={d_h} != state.head_dim={state.head_dim}")
    if h_q % state.num_kv_heads != 0:
        raise ValueError(f"q_sc num_heads={h_q} not divisible by num_kv_heads={state.num_kv_heads}")
    if q_pos.ndim != 2 or tuple(q_pos.shape) != (b_sz, q_len):
        raise ValueError(f"q_pos shape {tuple(q_pos.shape)} != {(b_sz, q_len)}")
    if p_hi.ndim != 2 or tuple(p_hi.shape) != (b_sz, q_len):
        raise ValueError(f"p_hi shape {tuple(p_hi.shape)} != {(b_sz, q_len)}")
    if head_b_open is not None:
        if head_b_open.ndim != 1 or int(head_b_open.size(0)) != h_q:
            raise ValueError(f"head_b_open shape {tuple(head_b_open.shape)} != {(h_q,)}")
        if head_b_open.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"head_b_open dtype must be int32/int64, got {head_b_open.dtype}")
        if head_b_open.device != q_sc.device:
            raise ValueError(f"head_b_open device {head_b_open.device} != q_sc.device {q_sc.device}")
    if q_len == 0 or b_sz == 0:
        empty_o = torch.empty_like(q_sc)
        if return_lse:
            return empty_o, torch.empty((b_sz, h_q, q_len), device=q_sc.device, dtype=torch.float32)
        return empty_o

    if not can_use_triton_k2_v80(q_sc, acc_dtype=state.acc_dtype, head_dim=d_h, page_size=state.page_size):
        return None
    mod = _load_triton_k2_module_v80()
    if mod is None:
        return None

    h_kv = state.num_kv_heads
    g_rep = h_q // h_kv
    n_m_tiles = (g_rep * q_len + 15) // 16
    n_tiles_tot = b_sz * h_kv * n_m_tiles
    default_ns = 32 if n_tiles_tot <= 16 else (16 if n_tiles_tot <= 32 else 1)
    ns = default_ns if n_shards is None else int(n_shards)
    if ns not in (1, 16, 32):
        raise ValueError(f"n_shards must be in {{1, 16, 32}}, got {ns}")

    b_open_len = int(frontier.open_pages.size(-1))
    f_closed_len = int(frontier.closed_nodes.size(-1))
    exp_op = (b_sz, h_q, q_len, b_open_len)
    exp_cl = (b_sz, h_q, q_len, f_closed_len)
    if tuple(frontier.open_pages.shape) != exp_op or tuple(frontier.open_valid.shape) != exp_op:
        raise ValueError(f"frontier open shapes mismatch: expected {exp_op}")
    for cname, ct in (
        ("closed_nodes", frontier.closed_nodes),
        ("closed_valid", frontier.closed_valid),
        ("closed_lo", frontier.closed_lo),
        ("closed_width", frontier.closed_width),
        ("closed_bar_x", frontier.closed_bar_x),
    ):
        if tuple(ct.shape) != exp_cl:
            raise ValueError(f"frontier.{cname} shape {tuple(ct.shape)} != {exp_cl}")
    if calib_offset is not None and tuple(calib_offset.shape) != exp_cl:
        raise ValueError(f"calib_offset shape {tuple(calib_offset.shape)} != {exp_cl}")

    dev = q_sc.device
    sl = slice(None) if row_idx is None else slice(int(row_idx), int(row_idx) + 1)
    use_tc_lowp = state.kv_dtype in (torch.bfloat16, torch.float16)
    use_tc_aff = state.kv_dtype == torch.bfloat16
    q_sc_c = q_sc.to(state.kv_dtype if use_tc_lowp else torch.float32).contiguous()
    k_buf = state.k_buf[sl].contiguous()
    v_buf = state.v_buf[sl].contiguous()
    q_pos_c = q_pos.to(device=dev, dtype=torch.int64).contiguous()
    row_lens_t = state.row_lens_t[sl].contiguous()
    p_hi_c = p_hi.to(device=dev, dtype=torch.int64).contiguous()
    hb_c = (
        torch.full((h_q,), b_open_len, device=dev, dtype=torch.int32)
        if head_b_open is None
        else head_b_open.to(device=dev, dtype=torch.int64).clamp(0, b_open_len).to(torch.int32).contiguous()
    )

    dummy_i64 = p_hi_c
    dummy_i8 = state.is_exact_const[sl].contiguous().view(torch.int8)
    dummy_f32 = q_sc_c if q_sc_c.dtype == torch.float32 else state.counts[sl]

    op_c = frontier.open_pages.to(device=dev, dtype=torch.int64).contiguous() if b_open_len > 0 else dummy_i64
    ov_c = frontier.open_valid.to(device=dev, dtype=torch.int8).contiguous() if b_open_len > 0 else dummy_i8

    block_dk = 32
    block_dv = 64 if d_h >= 64 else d_h
    if d_h == 128 and use_tc_aff:
        block_dv = 128
    n_dv_slabs = d_h // block_dv
    n_ctrs = n_tiles_tot * n_dv_slabs
    part_m, part_z, part_y, part_v = _get_k2_workspace(dev, n_ctrs, block_dv)

    grid_s = (n_tiles_tot, ns, n_dv_slabs)
    mod._triton_k2_exact_partial_kernel[grid_s](
        q_sc_c, k_buf, v_buf, q_pos_c, row_lens_t, p_hi_c, hb_c, op_c, ov_c,
        part_m, part_z, part_y, part_v,
        h_q, h_kv, g_rep, q_len, n_m_tiles, state.max_seq_len,
        state.sink_len, state.page_size, b_open_len, d_h,
        BLOCK_DK=block_dk, BLOCK_DV=block_dv, N_SHARDS=ns, USE_TC_LOWP=use_tc_lowp,
        num_warps=4, num_stages=1, enable_fp_fusion=False, maxnreg=255,
    )

    if f_closed_len > 0:
        cn_c = frontier.closed_nodes.to(device=dev, dtype=torch.int64).contiguous()
        cv_c = frontier.closed_valid.to(device=dev, dtype=torch.int8).contiguous()
        clo_c = frontier.closed_lo.to(device=dev, dtype=torch.float32).contiguous()
        cw_c = frontier.closed_width.to(device=dev, dtype=torch.float32).contiguous()
        cbx_c = frontier.closed_bar_x.to(device=dev, dtype=torch.float32).contiguous()
        has_cal = calib_offset is not None
        cal_c = calib_offset.to(device=dev, dtype=torch.float32).contiguous() if calib_offset is not None else dummy_f32
        counts_c = state.counts[sl].contiguous()
        v_sum_c = state.v_sum[sl].contiguous()
        k_mean_c = state.k_mean[sl].contiguous()
        c_hi_c = state.c_cent_hi[sl].contiguous() if state.n_cross_nodes > 0 else state.dummy_cross_buf
        n_hi_slots = max(1, int(state.n_cross_nodes))
        mod._triton_k2_closed_partial_kernel[grid_s](
            q_sc_c, k_buf, v_buf, q_pos_c, row_lens_t, p_hi_c,
            cn_c, cv_c, clo_c, cw_c, cbx_c, cal_c,
            counts_c, v_sum_c, k_mean_c, state.node_start, c_hi_c,
            part_m, part_z, part_y, part_v,
            h_q, h_kv, g_rep, q_len, n_m_tiles, state.max_seq_len, state.n_nodes, n_hi_slots, state.cross_start_offset,
            state.sink_len, state.page_size, f_closed_len, d_h,
            BLOCK_DK=16, BLOCK_DV=block_dv, N_SHARDS=ns, HAS_CAL=has_cal,
            USE_TC_LOWP=use_tc_lowp, USE_TC_AFF=use_tc_aff,
            num_warps=4, num_stages=1, enable_fp_fusion=False, maxnreg=255,
        )

    o_out = torch.empty((b_sz, h_q, q_len, d_h), device=dev, dtype=torch.float32)
    lse_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float32)
    sub_dv = 16 if block_dv >= 16 else block_dv
    n_dv_subs = block_dv // sub_dv
    mod._triton_k2_merge_partials_kernel[(n_tiles_tot, n_dv_slabs, n_dv_subs)](
        q_pos_c, row_lens_t, part_m, part_z, part_y, part_v, o_out, lse_out,
        h_q, h_kv, g_rep, q_len, n_m_tiles, state.max_seq_len, d_h,
        BLOCK_DV=block_dv, SUB_DV=sub_dv, num_warps=4, num_stages=1, enable_fp_fusion=False, maxnreg=128,
    )
    o_cast = o_out.to(dtype=q_sc.dtype)
    if return_lse:
        return o_cast, lse_out
    return o_cast
