# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Resident Zero-FP64 Triton dyadic frontier launcher (K1, #2040/#2043 spec, 0 .f64, 0 st.shared)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from chord_v80.dense_bridge.adaptive_frontier import AdaptiveFrontierV80
from chord_v80.dense_bridge_decode.triton_frontier_src import (
    _load_triton_frontier_module_v80,
    can_use_triton_frontier_v80,
    frontier_workspace_dims_v80,
    tau_wake_to_thresh_lo_f32_v80,
)

if TYPE_CHECKING:
    from chord_v80.dense_bridge_decode.cache import IncrementalLayerTreeStateV80

__all__ = [
    "triton_select_frontier_v80",
]

_F32_U: float = 2.0**-24
_I32_MAX: int = (1 << 31) - 1


@torch.no_grad()
def triton_select_frontier_v80(
    q_sc: Tensor,                     # [B_s, H_q, Q_len, D]
    state: IncrementalLayerTreeStateV80,
    q_pos: Tensor,                    # [B_s, Q_len] int64
    *,
    q_start: int,
    q_end: int,
    local_window: int,
    lvl_top: int | None = None,
    b_open: int,
    beam_width: int = 4,
    tau_wake: float = 0.20,
    compute_alarm: bool = True,
    gate_by_alarm: bool = False,
    width_escalate_thresh: float | None = None,
    head_b_open: Tensor | None = None,
    row_idx: int | None = None,
) -> tuple[Tensor, AdaptiveFrontierV80] | None:
    """Launch 1-warp zero-FP64 Triton dyadic frontier megakernel (K1); returns ``None`` for PyTorch fallback."""
    # Constant LVL_TOP = state.num_levels eliminates mid-run Triton JIT recompiles (#2040/#2043)!
    req_lt = state.num_levels if lvl_top is None else min(state.num_levels, max(1, int(lvl_top)))
    lt = state.num_levels
    b_op = max(0, int(b_open))
    if b_op > _I32_MAX:
        raise ValueError(f"b_open={b_op} exceeds int32 maximum {_I32_MAX}")
    bm = max(1, int(beam_width))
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
    if int(q_end) - int(q_start) != q_len:
        raise ValueError(f"q_end - q_start ({int(q_end) - int(q_start)}) != q_len ({q_len})")
    if head_b_open is not None:
        if head_b_open.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"head_b_open must be int32/int64, got {head_b_open.dtype}")
        if head_b_open.ndim != 1 or int(head_b_open.size(0)) != h_q:
            raise ValueError(f"head_b_open must be 1D [H_q={h_q}], got {tuple(head_b_open.shape)}")
        if head_b_open.device != q_sc.device:
            raise ValueError(f"head_b_open device {head_b_open.device} != q_sc.device {q_sc.device}")
    max_lv = (
        state.host_row_leaves[int(row_idx)]
        if row_idx is not None
        else (max(state.host_row_leaves) if state.host_row_leaves else 0)
    )
    max_q_est = state.max_seq_len - 1 if q_len == 1 else int(q_end) - 1
    p_hi_est = min(max(0, max_q_est - int(local_window) + 1 - state.sink_len) // state.page_size, max_lv)
    if p_hi_est >= (1 << req_lt):
        raise ValueError(f"lvl_top={req_lt} cannot represent p_hi={p_hi_est} (>= {1 << req_lt})")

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
    zlow_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float32)
    maxu_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float32)

    # Certified #2040 §2.2 non-FTZ RN margin (2D+8)u + exact downward FP32 wake threshold!
    gamma_d_safe = float((2 * d_h + 8) * _F32_U)
    do_alarm = bool(compute_alarm or gate_by_alarm)
    wake_thresh_lo = tau_wake_to_thresh_lo_f32_v80(tau_wake) if do_alarm else float("-inf")
    has_wt = width_escalate_thresh is not None
    wt_val = float(width_escalate_thresh) if width_escalate_thresh is not None else 0.0

    if head_b_open is not None:
        # Clamp in int64 BEFORE casting to int32 so values >= 2^31 never wrap around (P1-7).
        hb_i32 = head_b_open.to(device=dev, dtype=torch.int64).clamp(0, b_op).to(torch.int32).contiguous()
    else:
        hb_i32 = torch.full((h_q,), b_op, device=dev, dtype=torch.int32)

    mod._triton_frontier_select_kernel[(b_sz * h_q, q_len)](
        q_sc_c, k_buf,
        counts, k_min, k_max, k_mean, radius, const_i8,
        state.node_start, state.left_child, state.right_child, state.leaf_page, state.level_offsets_t,
        state.level_slow_mask_i8, state.level_slow_active_i8,
        q_pos_c, row_lens_t, row_leaves_t, hb_i32,
        phi_out,
        cn_out, cv_i8, clo_out, cw_out, cbx_out,
        op_out, ov_i8,
        alarm_i8, alarm_cl_i8, zlow_out, maxu_out,
        q_len, state.max_seq_len, h_q, h_kv, g_rep, state.n_nodes,
        state.sink_len, int(local_window), state.page_size,
        gamma_d_safe, wake_thresh_lo, wt_val,
        D_HEAD=d_h, BLOCK_K=8, LVL_TOP=lt, B_OPEN=b_op, BEAM_W=bm,
        BLOCK_C=block_c, F_CLOSED=f_closed, BLOCK_F=block_f,
        COMPUTE_ALARM=do_alarm, GATE_BY_ALARM=bool(gate_by_alarm),
        HAS_WIDTH_THRESH=has_wt,
        num_warps=(4 if (block_c > 64 or block_f > 64) else 1), num_stages=1, enable_fp_fusion=False, maxnreg=168,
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
