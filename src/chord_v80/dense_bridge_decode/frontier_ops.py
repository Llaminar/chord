# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Fast chunked prefill, zero-remote fast-path, and single-CUDAGraph ``O(log T)`` decode orchestration."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.dense_bridge.arms import _lookup_calib_bias_v80
from chord_v80.dense_bridge.minimax_math import PerQueryCoverV80
from chord_v80.dense_bridge_decode.cache import IncrementalLayerTreeStateV80
from chord_v80.dense_bridge_decode.config import RETRIEVAL_MODE_M67_M68_V80, BridgeDecodeConfigV80
from chord_v80.dense_bridge_decode.decode_frontier_fast import (
    select_decode_frontier_ologt_v80,
    select_decode_frontier_step1_batched_v80,
)
from chord_v80.dense_bridge_decode.triton_decode_kernels import (
    _GLOBAL_DECODE_GRAPH_CACHE,
    _bridge_decode_pytorch_fallback_v80,
    _run_triton_decode_pair_v80,
    minimax_decode_bridge_attn_v80,
)
from chord_v80.dense_bridge_decode.triton_decode_src import (
    _load_triton_decode_module_v80,
    can_use_triton_decode_v80,
)
from chord_v80.dense_bridge_decode.triton_frontier_ops import triton_select_frontier_v80
from chord_v80.dense_bridge_decode.triton_resident_attn_ops import triton_k2_resident_attn_v80
from chord_v80.dense_bridge_decode.triton_resident_attn_src import can_use_triton_k2_v80

__all__ = ["run_incremental_bridge_attn_v80"]


def _layer_calib_for_config_v80(
    config: BridgeDecodeConfigV80,
    layer_idx: int,
) -> tuple[Tensor | None, tuple[float, ...]]:
    """Return ``(c_layer, bucket_edges)`` when ``arm == 'A8'`` and a calibration table covers ``layer_idx``."""
    if config.arm != "A8" or config.calib_table is None:
        return None, ()
    tbl = config.calib_table
    if int(layer_idx) not in tbl.c_table:
        return None, ()
    return tbl.c_table[int(layer_idx)], tuple(tbl.bucket_edges)


def _max_p_hi_for_range_v80(
    max_q_pos: int,
    max_leaves: int,
    *,
    sink_len: int,
    local_window: int,
    page_size: int,
) -> int:
    """Pure-host upper bound on ``p_hi_q`` over queries ``<= max_q_pos`` (ZERO GPU->CPU sync!)."""
    rem_len = max(0, int(max_q_pos) - int(local_window) + 1 - int(sink_len))
    return min(rem_len // int(page_size), int(max_leaves))


@torch.no_grad()
def _build_cover_for_state_v80(
    state: IncrementalLayerTreeStateV80,
    *,
    q_start: int,
    q_end: int,
    local_window: int,
    n_leaves_valid: int,
    device: torch.device,
) -> PerQueryCoverV80:
    """Build exact strictly-causal per-query disjoint dyadic cover directly from state (ZERO tree view alloc!)."""
    qs, qe = int(q_start), int(q_end)
    q_len = max(0, qe - qs)
    p_sz, s_len = state.page_size, state.sink_len
    f_init = max(1, state.num_levels)
    t_pos = torch.arange(qs, qe, device=device, dtype=torch.int64)
    rem_len = (t_pos - int(local_window) + 1 - s_len).clamp_min(0)
    p_hi_q = (rem_len // p_sz).clamp_max(int(n_leaves_valid))

    r_cur = p_hi_q.clone()
    node_cols: list[Tensor] = []
    valid_cols: list[Tensor] = []
    for lvl in range(state.num_levels):
        off_l = state.level_offsets[lvl]
        emit_r = (r_cur > 0) & ((r_cur & 1) == 1)
        r_dec = r_cur - 1
        node_cols.append(torch.where(emit_r, off_l + r_dec, torch.zeros_like(r_cur)))
        valid_cols.append(emit_r)
        r_cur = torch.where(emit_r, r_dec, r_cur) >> 1

    init_nodes = (
        torch.stack(node_cols, dim=1) if q_len > 0 else torch.zeros((0, f_init), device=device, dtype=torch.int64)
    )
    init_valid = (
        torch.stack(valid_cols, dim=1) if q_len > 0 else torch.zeros((0, f_init), device=device, dtype=torch.bool)
    )
    return PerQueryCoverV80(
        q_start=qs, q_end=qe, page_size=p_sz, sink_len=s_len, local_window=int(local_window),
        f_init=f_init, p_hi_q=p_hi_q, init_nodes=init_nodes, init_valid=init_valid,
    )


@torch.no_grad()
def _exact_local_causal_attn_v80(
    q_blk: Tensor,
    k_ctx: Tensor,
    v_ctx: Tensor,
    *,
    q_start: int,
    acc_dtype: torch.dtype,
    row_lens_t: Tensor | None = None,
    q_pos: Tensor | None = None,
) -> Tensor:
    """Zero-remote (``p_hi == 0``) exact causal attention (1-kernel Flash SDPA on BF16/FP16/FP32, FP64-exact!)."""
    b_sz, h_q, q_len, d_h = (int(q_blk.size(s)) for s in range(4))
    h_kv, k_len = int(k_ctx.size(1)), int(k_ctx.size(2))
    g_rep = h_q // h_kv
    if q_len == 0 or k_len == 0:
        return torch.zeros_like(q_blk)

    # Fast single-kernel Flash SDPA for non-FP64 uniform OR heterogeneous local-only batches (ZERO B-loop!)
    if acc_dtype != torch.float64 and q_blk.dtype in (torch.bfloat16, torch.float16, torch.float32):
        if row_lens_t is None and q_pos is None:
            if q_len == 1 and int(q_start) == k_len - 1:
                return F.scaled_dot_product_attention(
                    q_blk, k_ctx.to(q_blk.dtype), v_ctx.to(q_blk.dtype), is_causal=False, enable_gqa=(g_rep > 1)
                )
            if int(q_start) == 0 and q_len == k_len:
                return F.scaled_dot_product_attention(
                    q_blk, k_ctx.to(q_blk.dtype), v_ctx.to(q_blk.dtype), is_causal=True, enable_gqa=(g_rep > 1)
                )
        elif row_lens_t is not None and q_pos is not None:
            k_pos_f = torch.arange(k_len, device=q_blk.device, dtype=torch.int64)
            kv_in_f = k_pos_f.reshape(1, 1, k_len, 1) < row_lens_t.reshape(b_sz, 1, 1, 1)
            k_s = torch.where(kv_in_f, k_ctx.to(q_blk.dtype), torch.zeros_like(k_ctx, dtype=q_blk.dtype))
            v_s = torch.where(kv_in_f, v_ctx.to(q_blk.dtype), torch.zeros_like(v_ctx, dtype=q_blk.dtype))
            qv_f = (q_pos >= 0) & (q_pos < row_lens_t.unsqueeze(1))
            m_c_f = (
                qv_f.unsqueeze(-1)
                & (k_pos_f.reshape(1, 1, k_len) < row_lens_t.reshape(b_sz, 1, 1))
                & (k_pos_f.reshape(1, 1, k_len) <= q_pos.unsqueeze(-1))
            )
            has_f = m_c_f.any(dim=-1)
            m_safe = (m_c_f | ((~has_f).unsqueeze(-1) & (k_pos_f.reshape(1, 1, k_len) == 0))).unsqueeze(1)
            o_sdpa = F.scaled_dot_product_attention(
                q_blk, k_s, v_s, attn_mask=m_safe, is_causal=False, enable_gqa=(g_rep > 1),
            )
            return torch.where(has_f.reshape(b_sz, 1, q_len, 1), o_sdpa, torch.zeros_like(o_sdpa))

    dev = q_blk.device
    scale_f = 1.0 / math.sqrt(float(d_h))
    k_dt = k_ctx.to(acc_dtype)
    v_dt = v_ctx.to(acc_dtype)
    k_pos = torch.arange(k_len, device=dev, dtype=torch.int64)
    if row_lens_t is not None:
        kv_in = k_pos.reshape(1, 1, k_len, 1) < row_lens_t.reshape(b_sz, 1, 1, 1)
        k_dt = torch.where(kv_in, k_dt, torch.zeros_like(k_dt))
        v_dt = torch.where(kv_in, v_dt, torch.zeros_like(v_dt))
    out = torch.empty((b_sz, h_q, q_len, d_h), device=dev, dtype=acc_dtype)
    q_step = 32
    for q0 in range(0, q_len, q_step):
        q1 = min(q_len, q0 + q_step)
        ql = q1 - q0
        q_s = q_blk[:, :, q0:q1, :].to(acc_dtype) * scale_f
        q_g = q_s.reshape(b_sz, h_kv, g_rep, ql, d_h)
        sc = torch.matmul(q_g, k_dt.unsqueeze(2).transpose(-1, -2)).reshape(b_sz, h_q, ql, k_len)
        if q_pos is not None and row_lens_t is not None:
            qp_s = q_pos[:, q0:q1]  # [B, ql]
            qv = (qp_s >= 0) & (qp_s < row_lens_t.unsqueeze(1))
            m_c = (
                qv.unsqueeze(-1)
                & (k_pos.reshape(1, 1, k_len) < row_lens_t.reshape(b_sz, 1, 1))
                & (k_pos.reshape(1, 1, k_len) <= qp_s.unsqueeze(-1))
            ).unsqueeze(1)
        else:
            qp_1d = torch.arange(int(q_start) + q0, int(q_start) + q1, device=dev, dtype=torch.int64)
            m_c = (k_pos.reshape(1, 1, 1, k_len) <= qp_1d.reshape(1, 1, ql, 1))
        has = m_c.any(dim=-1)
        sc_m = torch.where(m_c, sc, torch.full_like(sc, -float("inf")))
        mx = torch.where(has, sc_m.amax(dim=-1), torch.zeros_like(sc[..., 0]))
        w = torch.where(m_c, torch.exp((sc_m - mx.unsqueeze(-1)).clamp_max(0.0)), 0.0)
        l_den = w.sum(dim=-1, keepdim=True).clamp_min(1.0e-300 if acc_dtype == torch.float64 else 1.0e-30)
        p = w / l_den
        o_s = torch.matmul(p.reshape(b_sz, h_kv, g_rep, ql, k_len), v_dt.unsqueeze(2)).reshape(b_sz, h_q, ql, d_h)
        out[:, :, q0:q1, :] = torch.where(has.unsqueeze(-1), o_s, torch.zeros_like(o_s))
    return out.to(q_blk.dtype)


def _resolve_step1_q_pos_v80(
    state: IncrementalLayerTreeStateV80,
    old_lens: list[int],
    new_lens: list[int],
    valid_mask: Tensor | None,
) -> Tensor:
    """Resolve ``q_pos [B, 1]`` int64 on GPU without host-list ``aten.lift_fresh`` on active decode steps."""
    b_sz = state.batch_size
    dev = state.device
    all_adv = all(nl > ol for ol, nl in zip(old_lens, new_lens, strict=True))
    if all_adv:
        return (state.row_lens_t - 1).clamp_min(0).unsqueeze(1)
    if valid_mask is not None:
        vm_b = valid_mask.to(device=dev, dtype=torch.bool).reshape(b_sz, 1)
    else:
        vm_b = torch.tensor([nl > ol for ol, nl in zip(old_lens, new_lens, strict=True)], dtype=torch.bool).to(
            device=dev
        ).unsqueeze(1)
    neg1 = torch.full((b_sz, 1), -1, device=dev, dtype=torch.int64)
    return torch.where(vm_b, (state.row_lens_t - 1).clamp_min(0).unsqueeze(1), neg1)


@torch.no_grad()
def _run_step1_fused_v80(
    q_step: Tensor, state: IncrementalLayerTreeStateV80, old_lens: list[int], new_lens: list[int], *,
    layer_idx: int, n_layers: int, config: BridgeDecodeConfigV80, valid_mask: Tensor | None = None,
    telemetry: Any = None,
) -> Tensor:
    """Unified single-step ``O(log T)`` decode (0-remote fast-path OR 1 single CUDAGraph for cover+frontier+attn!)."""
    b_sz, h_q, _, d_h = (int(q_step.size(s)) for s in range(4))
    dev = q_step.device
    max_n = max(new_lens) if new_lens else 0
    max_lv = max(state.host_row_leaves) if state.host_row_leaves else 0
    max_p_hi = _max_p_hi_for_range_v80(
        max_n - 1, max_lv, sink_len=state.sink_len, local_window=config.local_window, page_size=state.page_size
    )

    # Zero-remote fast-path: p_hi == 0 for ALL rows -> skip cover + frontier completely!
    if max_p_hi == 0:
        if max_n == 0:
            return torch.zeros_like(q_step)
        uniform_all = len(set(old_lens)) == 1 and len(set(new_lens)) == 1 and (new_lens[0] == old_lens[0] + 1)
        if uniform_all:
            return _exact_local_causal_attn_v80(
                q_step, state.k_buf[:, :, :max_n, :], state.v_buf[:, :, :max_n, :],
                q_start=old_lens[0], acc_dtype=state.acc_dtype,
            )
        q_pos = _resolve_step1_q_pos_v80(state, old_lens, new_lens, valid_mask)
        return _exact_local_causal_attn_v80(
            q_step, state.k_buf[:, :, :max_n, :], state.v_buf[:, :, :max_n, :],
            q_start=0, acc_dtype=state.acc_dtype, row_lens_t=state.row_lens_t, q_pos=q_pos,
        )

    q_pos = _resolve_step1_q_pos_v80(state, old_lens, new_lens, valid_mask)
    scale_f = 1.0 / math.sqrt(float(d_h))
    b_open, head_b_open = config.layer_head_b_open(layer_idx, n_layers, h_q, device=dev)
    gate_by_alarm, width_thresh = config.effective_arm_flags(layer_idx, n_layers)
    c_layer, edges = _layer_calib_for_config_v80(config, layer_idx)
    c_layer_dev = None if c_layer is None else c_layer.to(device=dev, dtype=state.acc_dtype).contiguous()

    use_k2 = (
        bool(config.use_resident_k2)
        and bool(config.use_cross_moment)
        and can_use_triton_k2_v80(q_step, acc_dtype=state.acc_dtype, head_dim=d_h, page_size=state.page_size)
    )
    use_triton = (
        (not use_k2)
        and can_use_triton_decode_v80(q_step, state.page_size)
        and (d_h in (64, 128))
        and (q_step.dtype in (torch.bfloat16, torch.float16, torch.float32))
    )
    mod = _load_triton_decode_module_v80() if use_triton else None
    use_triton_eff = bool(use_triton and (mod is not None))

    c_hi_buf = state.c_cent_hi if state.n_cross_nodes > 0 else state.dummy_cross_buf
    tele_bufs: tuple[Tensor, ...] = telemetry.tensors_tuple() if telemetry is not None else ()
    persistent: tuple[Tensor, ...] = (
        state.k_buf, state.v_buf, state.counts, state.k_min, state.k_max,
        state.k_mean, state.v_sum, state.radius, state.is_exact_const, c_hi_buf,
        state.node_level, state.node_start, state.left_child, state.right_child, state.leaf_page,
        state.level_offsets_t, state.level_slow_mask_i8, state.level_slow_active_i8,
        state.row_lens_t, state.row_leaves_t,
        *tele_bufs,
    )
    has_cal = c_layer_dev is not None
    n_p = len(persistent)
    dynamic: tuple[Tensor, ...] = (q_step.contiguous(), q_pos.to(torch.int64).contiguous(), head_b_open)
    if c_layer_dev is not None:
        dynamic = (*dynamic, c_layer_dev)

    def _fused_step1_body(*args: Tensor) -> tuple[Tensor]:
        _q_in, _qpos_in, _hb_in = args[n_p], args[n_p + 1], args[n_p + 2]
        _cal_tbl = args[n_p + 3] if has_cal else None
        q_sc = _q_in.to(state.acc_dtype) * scale_f
        p_hi_q, fr = select_decode_frontier_step1_batched_v80(
            q_sc, state, _qpos_in, local_window=config.local_window, b_open=b_open,
            head_b_open=_hb_in, beam_width=config.beam_width, tau_wake=config.tau_wake,
            compute_alarm=gate_by_alarm, gate_by_alarm=gate_by_alarm, width_escalate_thresh=width_thresh,
        )
        if telemetry is not None:
            telemetry.record_frontier(layer_idx, fr)
        cal_bias = _lookup_calib_bias_v80(fr.closed_width, _cal_tbl, edges)
        if use_k2:
            o_k2 = triton_k2_resident_attn_v80(
                q_sc, state, _qpos_in, p_hi_q, fr, head_b_open=_hb_in, calib_offset=cal_bias
            )
            if o_k2 is not None and isinstance(o_k2, Tensor):
                return (o_k2.to(_q_in.dtype),)
        if use_triton_eff and mod is not None:
            cal_t = (
                torch.zeros_like(fr.closed_lo, dtype=torch.float32)
                if cal_bias is None
                else cal_bias.to(device=dev, dtype=torch.float32)
            )
            o_f32, _, _, _ = _run_triton_decode_pair_v80(
                mod, state, _q_in, fr.closed_nodes, fr.closed_valid, fr.closed_lo,
                fr.closed_width, fr.closed_bar_x, cal_t, fr.open_pages, fr.open_valid,
                p_hi_q, _qpos_in, use_cross_moment=config.use_cross_moment,
            )
            return (o_f32.to(_q_in.dtype),)
        in_cap = _q_in.is_cuda and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        res = _bridge_decode_pytorch_fallback_v80(
            _q_in, state, _qpos_in, p_hi_q, fr.closed_nodes, fr.closed_valid,
            fr.closed_lo, fr.closed_width, fr.closed_bar_x, fr.open_pages, fr.open_valid,
            local_window=config.local_window, use_cross_moment=config.use_cross_moment,
            calib_log_bias=cal_bias, allow_exact_fallback_sync=not in_cap,
        )
        return (res["o_out"].to(_q_in.dtype),)

    g_key = (
        "bridge_fused_step1_v80", str(dev), str(q_step.dtype), str(state.acc_dtype),
        b_sz, h_q, state.num_kv_heads, d_h, state.max_seq_len, state.sink_len, state.page_size,
        state.num_levels, state.n_nodes, state.n_cross_nodes, state.cross_start_offset, state.min_cross_level,
        int(config.local_window), int(b_open), int(config.beam_width), float(config.tau_wake),
        bool(gate_by_alarm), None if width_thresh is None else float(width_thresh),
        bool(config.use_cross_moment), use_k2, use_triton_eff, edges, str(config.budget_policy),
        telemetry is not None,
    )
    if telemetry is not None:
        (o_out,) = _GLOBAL_DECODE_GRAPH_CACHE.run_or_capture(
            g_key, persistent, dynamic, _fused_step1_body, enable_graph=config.use_cuda_graph,
            pre_warmup=telemetry.snapshot_device, post_warmup=telemetry.restore_device, owned_refs=(telemetry,),
        )
    else:
        (o_out,) = _GLOBAL_DECODE_GRAPH_CACHE.run_or_capture(
            g_key, persistent, dynamic, _fused_step1_body, enable_graph=config.use_cuda_graph
        )
    return o_out


@torch.no_grad()
def _run_prefill_chunk_v80(
    q_blk: Tensor, state: IncrementalLayerTreeStateV80, attn_state: IncrementalLayerTreeStateV80, *,
    q_start: int, q_end: int, cur_tlen: int, n_leaves_valid: int, layer_idx: int, n_layers: int,
    config: BridgeDecodeConfigV80, row_idx: int | None = None, telemetry: Any = None,
) -> Tensor:
    """Fast chunked prefill block: 0-remote fast-path OR active-level ``O(log T)`` frontier + K2/Triton."""
    b_sz, h_q, ql, d_h = (int(q_blk.size(s)) for s in range(4))
    dev = q_blk.device
    chunk_p_hi = _max_p_hi_for_range_v80(
        q_end - 1, n_leaves_valid, sink_len=state.sink_len, local_window=config.local_window, page_size=state.page_size
    )
    if chunk_p_hi == 0:
        return _exact_local_causal_attn_v80(
            q_blk, attn_state.k_buf[:, :, :q_end, :], attn_state.v_buf[:, :, :q_end, :],
            q_start=q_start, acc_dtype=state.acc_dtype,
        )

    q_sc = q_blk.to(state.acc_dtype) * (1.0 / math.sqrt(float(d_h)))
    b_open, head_b_open = config.layer_head_b_open(layer_idx, n_layers, h_q, device=dev)
    gate_by_alarm, width_thresh = config.effective_arm_flags(layer_idx, n_layers)
    q_pos = torch.arange(q_start, q_end, device=dev, dtype=torch.int64).unsqueeze(0).expand(b_sz, ql).contiguous()
    act_lvls = state.num_levels if ql == 1 else max(1, int(chunk_p_hi).bit_length())
    tri_pf = triton_select_frontier_v80(
        q_sc, state, q_pos, q_start=q_start, q_end=q_end, local_window=config.local_window,
        lvl_top=act_lvls, b_open=b_open, head_b_open=head_b_open, beam_width=config.beam_width,
        tau_wake=config.tau_wake, compute_alarm=gate_by_alarm, gate_by_alarm=gate_by_alarm,
        width_escalate_thresh=width_thresh, row_idx=row_idx,
    )
    if tri_pf is not None:
        p_hi_q, fr = tri_pf
    else:
        cover = _build_cover_for_state_v80(
            state, q_start=q_start, q_end=q_end, local_window=config.local_window,
            n_leaves_valid=n_leaves_valid, device=dev,
        )
        fr = select_decode_frontier_ologt_v80(
            q_sc, state, cover, cur_tlen=cur_tlen, b_open=b_open, head_b_open=head_b_open,
            beam_width=config.beam_width, tau_wake=config.tau_wake, gate_by_alarm=gate_by_alarm,
            width_escalate_thresh=width_thresh, row_idx=row_idx, active_levels=act_lvls,
        )
        p_hi_q = cover.p_hi_q.unsqueeze(0).expand(b_sz, ql).contiguous()
    if telemetry is not None:
        telemetry.record_frontier(layer_idx, fr)
    c_layer, edges = _layer_calib_for_config_v80(config, layer_idx)
    cal_bias = _lookup_calib_bias_v80(fr.closed_width, c_layer, edges)
    if (
        bool(config.use_resident_k2)
        and bool(config.use_cross_moment)
        and can_use_triton_k2_v80(q_blk, acc_dtype=state.acc_dtype, head_dim=d_h, page_size=state.page_size)
    ):
        o_k2 = triton_k2_resident_attn_v80(
            q_sc, state, q_pos, p_hi_q, fr, head_b_open=head_b_open, calib_offset=cal_bias, row_idx=row_idx,
        )
        if o_k2 is not None and isinstance(o_k2, Tensor):
            return o_k2.to(q_blk.dtype)
    res = minimax_decode_bridge_attn_v80(
        q_blk, attn_state, q_pos, p_hi_q, fr.closed_nodes, fr.closed_valid, fr.closed_lo, fr.closed_width,
        fr.closed_bar_x, fr.open_pages, fr.open_valid, local_window=config.local_window,
        use_cross_moment=config.use_cross_moment, calib_log_bias=cal_bias, use_cuda_graph=False,
    )
    return res["o_out"].to(q_blk.dtype)


class _SingleRowStateProxyV80:
    """Zero-copy single-row view of ``IncrementalLayerTreeStateV80`` for heterogeneous left-padded prefill."""

    def __init__(self, state: IncrementalLayerTreeStateV80, row_idx: int) -> None:
        sl = slice(int(row_idx), int(row_idx) + 1)
        self.batch_size, self.num_kv_heads, self.head_dim = 1, state.num_kv_heads, state.head_dim
        self.max_seq_len, self.sink_len, self.page_size = state.max_seq_len, state.sink_len, state.page_size
        self.min_cross_level, self.num_levels = state.min_cross_level, state.num_levels
        self.level_sizes, self.level_offsets = state.level_sizes, state.level_offsets
        self.n_nodes, self.n_cross_nodes = state.n_nodes, state.n_cross_nodes
        self.cross_start_offset, self.acc_dtype, self.cross_dtype = (
            state.cross_start_offset, state.acc_dtype, state.cross_dtype,
        )
        self.k_buf, self.v_buf, self.counts = state.k_buf[sl], state.v_buf[sl], state.counts[sl]
        self.k_min, self.k_max, self.k_mean = state.k_min[sl], state.k_max[sl], state.k_mean[sl]
        self.v_sum, self.radius = state.v_sum[sl], state.radius[sl]
        self.is_exact_const, self.c_cent_hi = state.is_exact_const[sl], state.c_cent_hi[sl]
        self.node_level, self.node_start = state.node_level, state.node_start
        self.left_child, self.right_child, self.leaf_page = state.left_child, state.right_child, state.leaf_page
        self.row_lens_t, self.row_leaves_t = state.row_lens_t[sl], state.row_leaves_t[sl]
        self.dummy_cross_buf = state.dummy_cross_buf


def _single_row_state_view_v80(state: IncrementalLayerTreeStateV80, row_idx: int) -> IncrementalLayerTreeStateV80:
    return _SingleRowStateProxyV80(state, row_idx)  # type: ignore[return-value]


@torch.no_grad()
def _run_heterogeneous_prefill_v80(
    q_new: Tensor, state: IncrementalLayerTreeStateV80, old_lens: list[int], new_lens: list[int],
    valid_mask: Tensor | None, *, layer_idx: int, n_layers: int, config: BridgeDecodeConfigV80,
    telemetry: Any = None,
) -> Tensor:
    """Chunked prefill for left-padded / unequal-length batches (ZERO ``aten.nonzero``, exact per-row parity!)."""
    b_sz, h_q, t_new, d_h = (int(q_new.size(s)) for s in range(4))
    dev = q_new.device
    out = torch.zeros_like(q_new)
    vm_bool = (
        valid_mask.to(device=dev, dtype=torch.bool)
        if valid_mask is not None
        else torch.ones((b_sz, t_new), device=dev, dtype=torch.bool)
    )
    max_n = max(new_lens) if new_lens else 0
    if max_n == 0:
        return out
    max_lv = max(state.host_row_leaves) if state.host_row_leaves else 0
    vm_i64 = vm_bool.to(torch.int64)
    old_lens_t = state.row_lens_t.unsqueeze(1) - vm_i64.sum(dim=1, keepdim=True)
    q_pos_full = torch.where(vm_bool, old_lens_t + vm_i64.cumsum(dim=1) - 1, torch.full_like(vm_i64, -1))
    # Fast-path 1: vectorized 1-kernel local SDPA when EVERY row has p_hi == 0 (ZERO B-loop!)
    if _max_p_hi_for_range_v80(
        max_n - 1, max_lv, sink_len=state.sink_len, local_window=config.local_window, page_size=state.page_size
    ) == 0:
        return _exact_local_causal_attn_v80(
            q_new, state.k_buf[:, :, :max_n, :], state.v_buf[:, :, :max_n, :],
            q_start=0, acc_dtype=state.acc_dtype, row_lens_t=state.row_lens_t, q_pos=q_pos_full,
        )
    # Fast-path 2: vectorized B-batched Triton K1+K2 with per-row q_pos (-1 masked) & row_idx=None (ZERO B-loop!)
    if (
        telemetry is None
        and bool(config.use_resident_k2)
        and bool(config.use_cross_moment)
        and can_use_triton_k2_v80(q_new, acc_dtype=state.acc_dtype, head_dim=d_h, page_size=state.page_size)
    ):
        b_op, hb_op = config.layer_head_b_open(layer_idx, n_layers, h_q, device=dev)
        g_al, w_th = config.effective_arm_flags(layer_idx, n_layers)
        c_lay, edges = _layer_calib_for_config_v80(config, layer_idx)
        qc_v = max(1, min(int(config.prefill_q_chunk), max(16, 128 // max(1, b_sz))))
        q_sc_all = q_new.to(state.acc_dtype) * (1.0 / math.sqrt(float(d_h)))
        ok_vec = True
        for q0 in range(0, t_new, qc_v):
            q1 = min(t_new, q0 + qc_v)
            qp_c = q_pos_full[:, q0:q1].contiguous()
            q_s = max(0, max_n - (q1 - q0))
            tri = triton_select_frontier_v80(
                q_sc_all[:, :, q0:q1, :], state, qp_c, q_start=q_s, q_end=q_s + (q1 - q0),
                local_window=config.local_window, lvl_top=state.num_levels, b_open=b_op, head_b_open=hb_op,
                beam_width=config.beam_width, tau_wake=config.tau_wake, compute_alarm=g_al,
                gate_by_alarm=g_al, width_escalate_thresh=w_th, row_idx=None,
            )
            if tri is None:
                ok_vec = False
                break
            cal_b = _lookup_calib_bias_v80(tri[1].closed_width, c_lay, edges)
            o_k2 = triton_k2_resident_attn_v80(
                q_sc_all[:, :, q0:q1, :], state, qp_c, tri[0], tri[1],
                head_b_open=hb_op, calib_offset=cal_b, row_idx=None,
            )
            if not isinstance(o_k2, Tensor):
                ok_vec = False
                break
            o_dt = o_k2.to(q_new.dtype)
            out[:, :, q0:q1, :] = torch.where(vm_bool[:, None, q0:q1, None], o_dt, torch.zeros_like(o_dt))
        if ok_vec:
            return out
    q_chunk = max(1, int(config.prefill_q_chunk))

    for b in range(b_sz):
        o_len, n_len = old_lens[b], new_lens[b]
        n_val = n_len - o_len
        if n_val <= 0:
            continue
        vm_b = vm_bool[b]
        rel_pos = vm_b.to(torch.int64).cumsum(dim=0) - 1
        pos_safe = torch.where(vm_b, rel_pos, torch.full_like(rel_pos, n_val))
        idx_4d = pos_safe.view(1, 1, t_new, 1).expand(1, h_q, t_new, d_h)
        q_ext = torch.zeros((1, h_q, n_val + 1, d_h), device=dev, dtype=q_new.dtype)
        q_ext.scatter_(2, idx_4d, q_new[b : b + 1])
        q_compact = q_ext[:, :, :n_val, :]

        state_b = _single_row_state_view_v80(state, b)
        n_lv_b = state.host_row_leaves[b]
        if _max_p_hi_for_range_v80(
            n_len - 1, n_lv_b, sink_len=state.sink_len, local_window=config.local_window, page_size=state.page_size
        ) == 0:
            o_compact = _exact_local_causal_attn_v80(
                q_compact, state_b.k_buf[:, :, :n_len, :], state_b.v_buf[:, :, :n_len, :],
                q_start=o_len, acc_dtype=state.acc_dtype,
            )
        else:
            o_compact = torch.empty((1, h_q, n_val, d_h), device=dev, dtype=q_new.dtype)
            for q0 in range(0, n_val, q_chunk):
                q1 = min(n_val, q0 + q_chunk)
                o_compact[:, :, q0:q1, :] = _run_prefill_chunk_v80(
                    q_compact[:, :, q0:q1, :], state, state_b, q_start=o_len + q0, q_end=o_len + q1,
                    cur_tlen=n_len, n_leaves_valid=n_lv_b, layer_idx=layer_idx, n_layers=n_layers,
                    config=config, row_idx=b, telemetry=telemetry,
                )

        g_idx = rel_pos.clamp(0, n_val - 1).view(1, 1, t_new, 1).expand(1, h_q, t_new, d_h)
        o_scattered = torch.gather(o_compact, 2, g_idx)
        out[b : b + 1] = torch.where(vm_b.view(1, 1, t_new, 1), o_scattered, torch.zeros_like(o_scattered))
    return out


@torch.no_grad()
def run_incremental_bridge_attn_v80(
    q_new: Tensor, state: IncrementalLayerTreeStateV80, old_lens: list[int], new_lens: list[int], *,
    layer_idx: int, n_layers: int, config: BridgeDecodeConfigV80, valid_mask: Tensor | None = None,
    telemetry: Any = None,
) -> Tensor:
    """Run fast chunked prefill or unified single-CUDAGraph ``O(log T)`` decode on an updated layer state."""
    t_new = int(q_new.size(2))
    if t_new == 0:
        return torch.empty_like(q_new)
    if config.retrieval_mode == RETRIEVAL_MODE_M67_M68_V80:
        from chord_v80.dense_bridge_decode.m67_m68_runtime import run_bridge_attn_m67_m68_v80

        return run_bridge_attn_m67_m68_v80(
            q_new, state, old_lens, new_lens, layer_idx=layer_idx, n_layers=n_layers,
            config=config, valid_mask=valid_mask, telemetry=telemetry,
        )

    # Single-step decode (BOTH uniform B=1/B>1 AND heterogeneous B>1 unified in 1 vectorized CUDAGraph path!)
    if t_new == 1:
        return _run_step1_fused_v80(
            q_new, state, old_lens, new_lens, layer_idx=layer_idx, n_layers=n_layers,
            config=config, valid_mask=valid_mask, telemetry=telemetry,
        )

    uniform = (
        len(set(old_lens)) == 1
        and len(set(new_lens)) == 1
        and (new_lens[0] - old_lens[0] == t_new)
    )
    if uniform:
        o0, n0 = old_lens[0], new_lens[0]
        n_lv = max(state.host_row_leaves) if state.host_row_leaves else 0
        if _max_p_hi_for_range_v80(
            n0 - 1, n_lv, sink_len=state.sink_len, local_window=config.local_window, page_size=state.page_size
        ) == 0:
            return _exact_local_causal_attn_v80(
                q_new, state.k_buf[:, :, :n0, :], state.v_buf[:, :, :n0, :],
                q_start=o0, acc_dtype=state.acc_dtype,
            )
        b_sz = int(q_new.size(0))
        q_chunk = max(1, min(int(config.prefill_q_chunk), max(16, 128 // max(1, b_sz))))
        out = torch.empty_like(q_new)
        for q0 in range(0, t_new, q_chunk):
            q1 = min(t_new, q0 + q_chunk)
            out[:, :, q0:q1, :] = _run_prefill_chunk_v80(
                q_new[:, :, q0:q1, :], state, state, q_start=o0 + q0, q_end=o0 + q1, cur_tlen=n0,
                n_leaves_valid=n_lv, layer_idx=layer_idx, n_layers=n_layers, config=config,
                row_idx=None, telemetry=telemetry,
            )
        return out

    return _run_heterogeneous_prefill_v80(
        q_new, state, old_lens, new_lens, valid_mask, layer_idx=layer_idx, n_layers=n_layers,
        config=config, telemetry=telemetry,
    )
