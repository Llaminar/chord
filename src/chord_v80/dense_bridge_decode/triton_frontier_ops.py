# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Resident Triton dyadic frontier launcher (unified for CUDAGraph step-1 decode & batched prefill)."""

from __future__ import annotations

import math
import struct
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from chord_v80.dense_bridge.adaptive_frontier import AdaptiveFrontierV80
from chord_v80.dense_bridge.minimax_math import higham_gamma_v80
from chord_v80.dense_bridge_decode.triton_frontier_src import (
    _load_triton_frontier_module_v80,
    can_use_triton_frontier_v80,
    frontier_workspace_dims_v80,
)

if TYPE_CHECKING:
    from chord_v80.dense_bridge_decode.cache import IncrementalLayerTreeStateV80

__all__ = [
    "triton_select_frontier_v80",
]

_TINY_F32: float = float(torch.finfo(torch.float32).tiny)


@torch.no_grad()
def triton_select_frontier_v80(
    q_sc: Tensor,                     # [B_s, H_q, Q_len, D]
    state: IncrementalLayerTreeStateV80,
    q_pos: Tensor,                    # [B_s, Q_len] int64
    *,
    q_start: int,
    q_end: int,
    local_window: int,
    lvl_top: int,
    b_open: int,
    beam_width: int = 2,
    tau_wake: float = 0.20,
    gate_by_alarm: bool = False,
    width_escalate_thresh: float | None = None,
    row_idx: int | None = None,
) -> tuple[Tensor, AdaptiveFrontierV80] | None:
    """Launch resident Triton dyadic frontier megakernel; returns ``None`` if PyTorch fallback needed."""
    lt = min(state.num_levels, max(1, int(lvl_top)))
    b_op = max(0, int(b_open))
    bm = max(1, int(beam_width))
    b_sz, h_q, q_len, d_h = (int(q_sc.size(s)) for s in range(4))
    if d_h != state.head_dim:
        raise ValueError(f"q_sc head_dim={d_h} != state.head_dim={state.head_dim}")
    if h_q % state.num_kv_heads != 0:
        raise ValueError(f"q_sc num_heads={h_q} not divisible by num_kv_heads={state.num_kv_heads}")
    if int(q_end) - int(q_start) != q_len:
        raise ValueError(f"q_end - q_start ({int(q_end) - int(q_start)}) != q_len ({q_len})")
    max_lv = (
        state.host_row_leaves[int(row_idx)]
        if row_idx is not None
        else (max(state.host_row_leaves) if state.host_row_leaves else 0)
    )
    max_q_est = state.max_seq_len - 1 if q_len == 1 else int(q_end) - 1
    p_hi_est = min(max(0, max_q_est - int(local_window) + 1 - state.sink_len) // state.page_size, max_lv)
    if p_hi_est >= (1 << lt):
        raise ValueError(f"lvl_top={lt} cannot represent p_hi={p_hi_est} (>= {1 << lt})")

    if not can_use_triton_frontier_v80(
        q_sc, acc_dtype=state.acc_dtype, num_levels=lt, b_open=b_op, beam_width=bm
    ):
        return None
    mod = _load_triton_frontier_module_v80()
    if mod is None:
        return None

    dev = q_sc.device
    h_kv = state.num_kv_heads
    g_rep = h_q // h_kv
    sl = slice(None) if row_idx is None else slice(int(row_idx), int(row_idx) + 1)

    k_buf = state.k_buf[sl].contiguous()
    counts = state.counts[sl].contiguous()
    k_min = state.k_min[sl].contiguous()
    k_max = state.k_max[sl].contiguous()
    k_mean = state.k_mean[sl].contiguous()
    radius = state.radius[sl].contiguous()
    const_i8 = state.is_exact_const[sl].contiguous().view(torch.int8)
    row_lens_t = state.row_lens_t[sl].contiguous()
    row_leaves_t = state.row_leaves_t[sl].contiguous()
    q_sc_c = q_sc.to(torch.float32).contiguous()
    q_pos_c = q_pos.to(device=dev, dtype=torch.int64).contiguous()

    block_c, f_closed, block_f = frontier_workspace_dims_v80(lt, b_op, bm)
    phi_out = torch.empty((b_sz, q_len), device=dev, dtype=torch.int64)
    cn_out = torch.empty((b_sz, h_q, q_len, f_closed), device=dev, dtype=torch.int64)
    cv_i8 = torch.empty((b_sz, h_q, q_len, f_closed), device=dev, dtype=torch.int8)
    clo_out = torch.empty((b_sz, h_q, q_len, f_closed), device=dev, dtype=torch.float32)
    cw_out = torch.empty((b_sz, h_q, q_len, f_closed), device=dev, dtype=torch.float32)
    cbx_out = torch.empty((b_sz, h_q, q_len, f_closed), device=dev, dtype=torch.float32)
    op_alloc = max(1, b_op)
    op_out = torch.empty((b_sz, h_q, q_len, op_alloc), device=dev, dtype=torch.int64)
    ov_i8 = torch.empty((b_sz, h_q, q_len, op_alloc), device=dev, dtype=torch.int8)
    alarm_i8 = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.int8)
    alarm_cl_i8 = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.int8)
    zlow_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float64)
    maxu_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float64)

    gamma_d = float(higham_gamma_v80(d_h, torch.float32))
    wake_thresh = float(math.log(max(float(tau_wake), 1.0e-12)) - math.log(8.0) - 1.0e-12)
    wake_bits_i64 = int(struct.unpack("<q", struct.pack("<d", wake_thresh))[0])
    has_wt = width_escalate_thresh is not None
    wt_val = float(width_escalate_thresh) if width_escalate_thresh is not None else 0.0

    mod._triton_frontier_select_kernel[(b_sz * h_q, q_len)](
        q_sc_c, k_buf,
        counts, k_min, k_max, k_mean, radius, const_i8,
        state.node_start, state.left_child, state.right_child, state.leaf_page, state.level_offsets_t,
        q_pos_c, row_lens_t, row_leaves_t,
        phi_out,
        cn_out, cv_i8, clo_out, cw_out, cbx_out,
        op_out, ov_i8,
        alarm_i8, alarm_cl_i8, zlow_out, maxu_out,
        q_len, state.max_seq_len, h_q, h_kv, g_rep, state.n_nodes,
        state.sink_len, int(local_window), state.page_size,
        gamma_d, wake_bits_i64, wt_val,
        D_HEAD=d_h, BLOCK_K=8, LVL_TOP=lt, B_OPEN=b_op, BEAM_W=bm,
        BLOCK_C=block_c, F_CLOSED=f_closed, BLOCK_F=block_f,
        GATE_BY_ALARM=bool(gate_by_alarm), HAS_WIDTH_THRESH=has_wt, TINY_F32=_TINY_F32,
        num_warps=8, maxnreg=128,
    )

    if b_op == 0:
        op_res = torch.zeros((b_sz, h_q, q_len, 0), device=dev, dtype=torch.int64)
        ov_res = torch.zeros((b_sz, h_q, q_len, 0), device=dev, dtype=torch.bool)
    else:
        op_res = op_out
        ov_res = ov_i8.to(torch.bool)

    fr = AdaptiveFrontierV80(
        q_start=int(q_start),
        q_end=int(q_end),
        closed_nodes=cn_out,
        closed_valid=cv_i8.to(torch.bool),
        closed_lo=clo_out,
        closed_width=cw_out,
        closed_bar_x=cbx_out,
        open_pages=op_res,
        open_valid=ov_res,
        alarm_mask=alarm_i8.to(torch.bool),
        alarm_closed=alarm_cl_i8.to(torch.bool),
        z_low_log=zlow_out,
        max_init_u=maxu_out,
    )
    return phi_out, fr
