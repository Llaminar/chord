# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Zero-clone pointer-bound ``CUDAGraph`` cache, Triton launcher, and exact PyTorch fallback for 32K decode."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_bridge.minimax_math import minimax_alpha_and_gap_v80
from chord_v80.dense_bridge_decode.cache import IncrementalLayerTreeStateV80
from chord_v80.dense_bridge_decode.triton_decode_src import (
    TRITON_DECODE_KERNEL_SRC,
    _load_triton_decode_module_v80,
    can_use_triton_decode_v80,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "TRITON_DECODE_KERNEL_SRC",
    "can_use_triton_decode_v80",
    "clear_decode_cuda_graph_cache_v80",
    "minimax_decode_bridge_attn_v80",
]


def _tensors_nbytes(tensors: tuple[Tensor, ...]) -> int:
    return sum(int(t.numel()) * int(t.element_size()) for t in tensors)


class _CUDAGraphDecodeCacheV80:
    """Zero-clone persistent-pointer + dynamic-copy LRU ``torch.cuda.CUDAGraph`` cache (default-stream safe)."""

    def __init__(self, max_entries: int = 64, max_bytes: int = 256 * 1024 * 1024) -> None:
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self._lock = threading.Lock()
        self._total_bytes = 0
        self.hits = 0
        self.misses = 0
        self._slots: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._shared_pools: dict[tuple[int, int], Any] = {}
        self._capture_streams: dict[int, Any] = {}

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def clear(self) -> None:
        with self._lock:
            if (self._slots or self._shared_pools) and torch.cuda.is_available():
                for dev_idx in sorted({k[0] for k in self._shared_pools}):
                    torch.cuda.synchronize(dev_idx)
            self._slots.clear()
            self._shared_pools.clear()
            self._capture_streams.clear()
            self._total_bytes = 0
            self.hits = 0
            self.misses = 0

    def run_or_capture(
        self,
        key: tuple[Any, ...],
        persistent_bufs: tuple[Tensor, ...],
        dynamic_inputs: tuple[Tensor, ...],
        fn: Callable[..., tuple[Tensor, ...]],
        *,
        enable_graph: bool = True,
    ) -> tuple[Tensor, ...]:
        """Capture once binding ``persistent_bufs`` by fixed GPU address (0 clone!) copying only ``dynamic_inputs``."""
        if (
            (not enable_graph)
            or _is_fake_mode_active()
            or (not dynamic_inputs)
            or (not dynamic_inputs[0].is_cuda)
            or (not hasattr(torch.cuda, "CUDAGraph"))
            or torch.cuda.is_current_stream_capturing()
        ):
            return fn(*persistent_bufs, *dynamic_inputs)

        base_dev = dynamic_inputs[0].device
        cur_s = torch.cuda.current_stream(device=base_dev)
        stream_id = int(getattr(cur_s, "cuda_stream", 0))
        p_sig = tuple(
            (int(x.data_ptr()), tuple(x.shape), tuple(x.stride()), str(x.dtype)) for x in persistent_bufs
        )
        d_sig = tuple((tuple(x.shape), tuple(x.stride()), str(x.dtype), str(x.device)) for x in dynamic_inputs)
        slot_key = (key, stream_id, p_sig, d_sig)

        with self._lock, torch.inference_mode(False), torch.no_grad():
            entry = self._slots.get(slot_key)
            if entry is not None:
                self._slots.move_to_end(slot_key)
                for dst, src in zip(entry["dyn_in"], dynamic_inputs, strict=True):
                    dst.copy_(src)
                entry["graph"].replay()
                self.hits += 1
                return tuple(o.clone() for o in entry["out"])

            self.misses += 1
            dyn_bytes = _tensors_nbytes(dynamic_inputs)
            if dyn_bytes > self.max_bytes:
                return fn(*persistent_bufs, *dynamic_inputs)

            static_dyn = tuple(x.detach().contiguous().clone() for x in dynamic_inputs)
            _ = fn(*persistent_bufs, *static_dyn)
            torch.cuda.synchronize(base_dev)

            graph = torch.cuda.CUDAGraph()
            dev_idx = (
                int(base_dev.index)
                if base_dev.index is not None
                else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
            )
            pool_key = (dev_idx, stream_id)
            pool: Any = self._shared_pools.get(pool_key)
            if pool is None:
                pool = torch.cuda.graph_pool_handle()
                self._shared_pools[pool_key] = pool
            is_default = (stream_id == 0) or (cur_s == torch.cuda.default_stream(base_dev))
            if is_default:
                cap_s = self._capture_streams.get(dev_idx)
                if cap_s is None:
                    cap_s = torch.cuda.Stream(device=base_dev)
                    self._capture_streams[dev_idx] = cap_s
            else:
                cap_s = cur_s
            with torch.cuda.graph(graph, pool=pool, stream=cap_s):
                static_out = fn(*persistent_bufs, *static_dyn)
            graph.replay()
            out_clones = tuple(o.clone() for o in static_out)

            entry_bytes = _tensors_nbytes(static_dyn) + _tensors_nbytes(static_out)
            if entry_bytes <= self.max_bytes:
                while self._slots and (
                    len(self._slots) >= self.max_entries or (self._total_bytes + entry_bytes) > self.max_bytes
                ):
                    _, ev = self._slots.popitem(last=False)
                    self._total_bytes = max(0, self._total_bytes - int(ev["bytes"]))
                self._slots[slot_key] = {
                    "graph": graph,
                    "pool": pool,
                    "dyn_in": static_dyn,
                    "out": static_out,
                    "bytes": entry_bytes,
                }
                self._total_bytes += entry_bytes
            return out_clones


_GLOBAL_DECODE_GRAPH_CACHE = _CUDAGraphDecodeCacheV80(max_entries=64, max_bytes=256 * 1024 * 1024)


def clear_decode_cuda_graph_cache_v80() -> None:
    """Release all cached decode CUDA Graphs and static dynamic-I/O buffers."""
    _GLOBAL_DECODE_GRAPH_CACHE.clear()


@torch.no_grad()
def _bridge_decode_pytorch_fallback_v80(
    q_slice: Tensor,                     # [B, H_q, Q_len, D]
    state: IncrementalLayerTreeStateV80,
    q_pos: Tensor,                       # [B, Q_len] int64 (-1 for pad queries)
    p_hi_q: Tensor,                      # [B, Q_len] int64
    closed_nodes: Tensor,                # [B, H_q, Q_len, F_closed] int64
    closed_valid: Tensor,                # [B, H_q, Q_len, F_closed] bool
    closed_lo: Tensor,                   # [B, H_q, Q_len, F_closed]
    closed_width: Tensor,                # [B, H_q, Q_len, F_closed]
    closed_bar_x: Tensor,                # [B, H_q, Q_len, F_closed]
    open_pages: Tensor,                  # [B, H_q, Q_len, B_open] int64
    open_valid: Tensor,                  # [B, H_q, Q_len, B_open] bool
    *,
    local_window: int,
    use_cross_moment: bool = True,
    calib_log_bias: Tensor | None = None,
) -> dict[str, Tensor]:
    """Exact pure-PyTorch level-thresholded Minimax Bridge (FP64-exact, 4-dtype FakeCUDA pure, 0 ``[B,H,T,T]``)."""
    b_sz, h_q, q_len, d_h = (int(q_slice.size(s)) for s in range(4))
    h_kv, max_t = state.num_kv_heads, state.max_seq_len
    g_rep = h_q // h_kv
    dev = q_slice.device
    dt = state.acc_dtype
    scale_f = 1.0 / math.sqrt(float(d_h))
    p_sz, s_len = state.page_size, state.sink_len

    q_sc = q_slice.to(dt) * scale_f
    k_raw = state.k_buf
    v_raw = state.v_buf
    row_tlen = state.row_lens_t.reshape(b_sz, 1, 1, 1, 1)
    q_pos_5d = q_pos.reshape(b_sz, 1, q_len, 1, 1)
    q_valid_3d = (q_pos >= 0) & (q_pos < state.row_lens_t.unsqueeze(1))
    q_valid_5d = q_valid_3d.reshape(b_sz, 1, q_len, 1, 1)

    has_acc = torch.zeros((b_sz, h_q, q_len), device=dev, dtype=torch.bool)
    m_acc = torch.zeros((b_sz, h_q, q_len), device=dev, dtype=dt)
    l_acc = torch.zeros((b_sz, h_q, q_len), device=dev, dtype=dt)
    o_acc = torch.zeros((b_sz, h_q, q_len, d_h), device=dev, dtype=dt)

    def _merge_exact(sc_t: Tensor, v_t: Tensor, mask_t: Tensor) -> None:
        nonlocal has_acc, m_acc, l_acc, o_acc
        blk_has = mask_t.any(dim=-1).squeeze(-1)
        sc_m = torch.where(mask_t, sc_t, torch.full_like(sc_t, -float("inf")))
        blk_m = torch.where(blk_has, sc_m.amax(dim=-1).squeeze(-1), torch.zeros_like(m_acc))
        new_has = has_acc | blk_has
        new_m = torch.where(has_acc & blk_has, torch.maximum(m_acc, blk_m), torch.where(blk_has, blk_m, m_acc))
        sc_old = torch.where(has_acc, torch.exp((m_acc - new_m).clamp_max(0.0)), torch.zeros_like(m_acc))
        p_t = torch.where(
            mask_t, torch.exp((sc_t - new_m.unsqueeze(-1).unsqueeze(-1)).clamp_max(0.0)), torch.zeros_like(sc_t)
        )
        l_acc = l_acc * sc_old + p_t.sum(dim=-1).squeeze(-1)
        v_clean = torch.where(mask_t.squeeze(-2).unsqueeze(-1), v_t, torch.zeros_like(v_t))
        o_acc = o_acc * sc_old.unsqueeze(-1) + torch.matmul(p_t, v_clean).squeeze(3)
        m_acc = new_m
        has_acc = new_has

    # Phase 1A: Exact sink tokens [0, S) (mask stale K/V past row_lens_t before matmul -> 0 stale-NaN bleed!)
    if s_len > 0 and q_len > 0 and max_t > 0:
        k_pos_s = torch.arange(s_len, device=dev, dtype=torch.int64)
        k_safe_s = k_pos_s.clamp_max(max_t - 1)
        s_in = (k_pos_s.reshape(1, 1, s_len, 1) < state.row_lens_t.reshape(b_sz, 1, 1, 1))
        ks = torch.where(s_in, k_raw.index_select(2, k_safe_s).to(dt), torch.zeros((), device=dev, dtype=dt))
        vs = torch.where(s_in, v_raw.index_select(2, k_safe_s).to(dt), torch.zeros((), device=dev, dtype=dt))
        if g_rep > 1:
            ks = ks.repeat_interleave(g_rep, dim=1)
            vs = vs.repeat_interleave(g_rep, dim=1)
        sc_s = torch.matmul(q_sc.unsqueeze(3), ks.unsqueeze(2).transpose(-1, -2))
        kp_5d = k_pos_s.reshape(1, 1, 1, 1, s_len)
        m_s = (q_valid_5d & (kp_5d < row_tlen) & (kp_5d <= q_pos_5d)).expand(b_sz, h_q, q_len, 1, s_len)
        _merge_exact(sc_s, vs.unsqueeze(2), m_s)
        del ks, vs, sc_s, m_s

    # Phase 1B: Exact local + boundary window [S + p_hi(b, q)*P, q_pos] (constant extent W + P)
    loc_span = int(local_window) + p_sz
    if loc_span > 0 and q_len > 0 and max_t > 0:
        win_start = torch.where(p_hi_q > 0, s_len + p_hi_q * p_sz, torch.full_like(q_pos, s_len))
        offs = torch.arange(loc_span, device=dev, dtype=torch.int64)
        q_step = 32
        for q0 in range(0, q_len, q_step):
            q1 = min(q_len, q0 + q_step)
            ql = q1 - q0
            k_idx = win_start[:, q0:q1, None] + offs[None, None, :]
            qp_s = q_pos[:, q0:q1, None]
            qv_s = q_valid_3d[:, q0:q1, None]
            rt_s = state.row_lens_t.reshape(b_sz, 1, 1)
            k_ok = qv_s & (k_idx < rt_s) & (k_idx <= qp_s)
            k_safe = k_idx.clamp(0, max_t - 1).reshape(b_sz, 1, ql * loc_span, 1).expand(b_sz, h_kv, -1, d_h)
            k_ok_5 = k_ok.reshape(b_sz, 1, ql, loc_span, 1)
            k_g_5 = torch.gather(k_raw, 2, k_safe).to(dt).reshape(b_sz, h_kv, ql, loc_span, d_h)
            v_g_5 = torch.gather(v_raw, 2, k_safe).to(dt).reshape(b_sz, h_kv, ql, loc_span, d_h)
            kl_kv, vl_kv = torch.where(k_ok_5, k_g_5, 0.0), torch.where(k_ok_5, v_g_5, 0.0)
            kl = kl_kv.repeat_interleave(g_rep, dim=1) if g_rep > 1 else kl_kv
            vl = vl_kv.repeat_interleave(g_rep, dim=1) if g_rep > 1 else vl_kv
            sc_r = torch.matmul(q_sc[:, :, q0:q1, :].unsqueeze(3), kl.transpose(-1, -2))
            m_r = k_ok.reshape(b_sz, 1, ql, 1, loc_span).expand(b_sz, h_q, ql, 1, loc_span)
            ha_s, ma_s, la_s, oa_s = has_acc[:, :, q0:q1], m_acc[:, :, q0:q1], l_acc[:, :, q0:q1], o_acc[:, :, q0:q1, :]
            bh_s = m_r.any(dim=-1).squeeze(-1)
            bm_s = torch.where(
                bh_s, torch.where(m_r, sc_r, torch.full_like(sc_r, -float("inf"))).amax(dim=-1).squeeze(-1), 0.0
            )
            nm_s = torch.where(ha_s & bh_s, torch.maximum(ma_s, bm_s), torch.where(bh_s, bm_s, ma_s))
            so_s = torch.where(ha_s, torch.exp((ma_s - nm_s).clamp_max(0.0)), torch.zeros_like(ma_s))
            pt_s = torch.where(m_r, torch.exp((sc_r - nm_s.unsqueeze(-1).unsqueeze(-1)).clamp_max(0.0)), 0.0)
            l_acc[:, :, q0:q1] = la_s * so_s + pt_s.sum(dim=-1).squeeze(-1)
            o_acc[:, :, q0:q1, :] = oa_s * so_s.unsqueeze(-1) + torch.matmul(pt_s, vl).squeeze(3)
            m_acc[:, :, q0:q1] = nm_s
            has_acc[:, :, q0:q1] = ha_s | bh_s

    # Phase 2: Opened remote pages O_t (explicit 0 <= pg < max_pages bounds guard matching Triton!)
    b_op = int(open_pages.size(-1))
    max_pages = max(0, max_t - s_len) // p_sz
    p_offs = torch.arange(p_sz, device=dev, dtype=torch.int64)
    for oi in range(b_op):
        pg = open_pages[:, :, :, oi]
        ov = open_valid[:, :, :, oi] & (pg >= 0) & (pg < max_pages)
        pg_safe = pg.clamp(0, max(0, max_pages - 1))
        tok_idx = s_len + pg_safe.unsqueeze(-1).unsqueeze(-1) * p_sz + p_offs.reshape(1, 1, 1, 1, p_sz)
        tok_ok = (
            q_valid_5d & ov.unsqueeze(-1).unsqueeze(-1) & (tok_idx >= 0) & (tok_idx < row_tlen) & (tok_idx <= q_pos_5d)
        )
        tok_safe = tok_idx.clamp(0, max(0, max_t - 1))
        idx_kv = tok_safe.reshape(b_sz, h_kv, g_rep * q_len * p_sz).unsqueeze(-1).expand(-1, -1, -1, d_h)
        tok_ok_d = tok_ok.squeeze(3).unsqueeze(-1)
        k_pg = torch.where(tok_ok_d, torch.gather(k_raw, 2, idx_kv).to(dt).reshape(b_sz, h_q, q_len, p_sz, d_h), 0.0)
        v_pg = torch.where(tok_ok_d, torch.gather(v_raw, 2, idx_kv).to(dt).reshape(b_sz, h_q, q_len, p_sz, d_h), 0.0)
        sc_p = torch.matmul(q_sc.unsqueeze(3), k_pg.transpose(-1, -2))
        _merge_exact(sc_p, v_pg, tok_ok)

    # Phase 3: Closed cells C_t (raw (K, V) cross-moment for lvl < min_cross_level; stored C_g for lvl >= L_c!)
    f_cnt = int(closed_nodes.size(-1))
    cal_all = (
        torch.zeros_like(closed_lo, dtype=torch.float64)
        if calib_log_bias is None
        else calib_log_bias.to(device=dev, dtype=torch.float64)
    )
    q_cstep = max(1, min(16, q_len))
    low_lvls = [lv for lv in range(min(state.min_cross_level, state.num_levels))]
    for fi in range(f_cnt):
        nid = closed_nodes[:, :, :, fi]
        cv = closed_valid[:, :, :, fi] & q_valid_3d.unsqueeze(1) & (nid >= 0) & (nid < state.n_nodes)
        lo_g = closed_lo[:, :, :, fi].to(torch.float64)
        d_g = closed_width[:, :, :, fi].to(torch.float64).clamp_min(0.0)
        bx_g = closed_bar_x[:, :, :, fi].to(torch.float64)
        cal_g = cal_all[:, :, :, fi]

        nid_safe = nid.clamp(0, state.n_nodes - 1)
        idx_kv = nid_safe.reshape(b_sz, h_kv, g_rep * q_len)
        n_g = torch.gather(state.counts, 2, idx_kv).reshape(b_sz, h_q, q_len)
        v_g = torch.gather(state.v_sum, 2, idx_kv.unsqueeze(-1).expand(-1, -1, -1, d_h)).reshape(b_sz, h_q, q_len, d_h)

        alpha64, gap64 = minimax_alpha_and_gap_v80(d_g)
        m_g = ((lo_g + d_g) - 0.5 * gap64 + cal_g).to(dt)
        dx64 = (bx_g - lo_g).clamp_min(0.0)
        base_w = (torch.exp(-d_g) + alpha64 * dx64).to(dt)
        alpha_dt = alpha64.to(dt)
        wz_g = n_g * base_w
        wv_g = base_w.unsqueeze(-1) * v_g

        if use_cross_moment and q_len > 0:
            qc_out = torch.zeros((b_sz, h_q, q_len, d_h), device=dev, dtype=dt)
            lvl_g = state.node_level[nid_safe]
            is_const_g = torch.gather(state.is_exact_const, 2, idx_kv).reshape(b_sz, h_q, q_len)
            need_c = cv & (~is_const_g)

            if state.n_cross_nodes > 0:
                c_slot_raw = nid_safe - state.cross_start_offset
                hi_mask = (
                    need_c
                    & (lvl_g >= state.min_cross_level)
                    & (c_slot_raw >= 0)
                    & (c_slot_raw < state.n_cross_nodes)
                )
                c_slot = c_slot_raw.clamp(0, state.n_cross_nodes - 1)
                for q0 in range(0, q_len, q_cstep):
                    q1 = min(q_len, q0 + q_cstep)
                    ql = q1 - q0
                    idx_c = c_slot[:, :, q0:q1].reshape(b_sz, h_kv, g_rep * ql, 1, 1).expand(-1, -1, -1, d_h, d_h)
                    c_g = torch.gather(state.c_cent_hi, 2, idx_c).reshape(b_sz, h_q, ql, d_h, d_h).to(dt)
                    qc_hi = torch.matmul(q_sc[:, :, q0:q1, :].unsqueeze(3), c_g).squeeze(3)
                    qc_out[:, :, q0:q1, :] = torch.where(
                        hi_mask[:, :, q0:q1].unsqueeze(-1), qc_hi, qc_out[:, :, q0:q1, :]
                    )

            if low_lvls:
                km_g = torch.gather(state.k_mean, 2, idx_kv.unsqueeze(-1).expand(-1, -1, -1, d_h)).reshape(
                    b_sz, h_q, q_len, d_h
                )
                pg_st = state.node_start[nid_safe]
                for lv in low_lvls:
                    lv_mask = need_c & (lvl_g == lv)
                    span_tok = p_sz << lv
                    t_offs = torch.arange(span_tok, device=dev, dtype=torch.int64)
                    for q0 in range(0, q_len, q_cstep):
                        q1 = min(q_len, q0 + q_cstep)
                        ql = q1 - q0
                        tok_i = s_len + pg_st[:, :, q0:q1, None] * p_sz + t_offs.reshape(1, 1, 1, span_tok)
                        in_r = (
                            lv_mask[:, :, q0:q1, None]
                            & (tok_i < state.row_lens_t.reshape(b_sz, 1, 1, 1))
                            & (tok_i <= q_pos[:, q0:q1].reshape(b_sz, 1, ql, 1))
                        )
                        tok_sf = tok_i.clamp(0, max(0, max_t - 1))
                        idx_t = tok_sf.reshape(b_sz, h_kv, g_rep * ql * span_tok, 1).expand(-1, -1, -1, d_h)
                        in_r_d = in_r.unsqueeze(-1)
                        k_lv = torch.where(
                            in_r_d, torch.gather(k_raw, 2, idx_t).to(dt).reshape(b_sz, h_q, ql, span_tok, d_h), 0.0
                        )
                        v_lv = torch.where(
                            in_r_d, torch.gather(v_raw, 2, idx_t).to(dt).reshape(b_sz, h_q, ql, span_tok, d_h), 0.0
                        )
                        kd = torch.where(in_r_d, k_lv - km_g[:, :, q0:q1, None, :], 0.0)
                        qk_d = torch.where(
                            in_r, torch.matmul(q_sc[:, :, q0:q1, :].unsqueeze(3), kd.transpose(-1, -2)).squeeze(3), 0.0
                        )
                        qc_lv = torch.matmul(qk_d.unsqueeze(3), v_lv).squeeze(3)
                        qc_out[:, :, q0:q1, :] = torch.where(
                            lv_mask[:, :, q0:q1].unsqueeze(-1), qc_lv, qc_out[:, :, q0:q1, :]
                        )
            wv_g = wv_g + alpha_dt.unsqueeze(-1) * qc_out

        new_has = has_acc | cv
        new_m = torch.where(has_acc & cv, torch.maximum(m_acc, m_g), torch.where(cv, m_g, m_acc))
        sc_old = torch.where(has_acc, torch.exp((m_acc - new_m).clamp_max(0.0)), torch.zeros_like(m_acc))
        sc_new = torch.where(cv, torch.exp((m_g - new_m).clamp_max(0.0)), torch.zeros_like(m_acc))
        l_acc = l_acc * sc_old + wz_g * sc_new
        o_acc = o_acc * sc_old.unsqueeze(-1) + wv_g * sc_new.unsqueeze(-1)
        m_acc = new_m
        has_acc = new_has

    l_floor = 1.0e-300 if dt == torch.float64 else 1.0e-30
    l_safe = l_acc.clamp_min(l_floor)
    o_final = torch.where((has_acc & q_valid_3d.unsqueeze(1)).unsqueeze(-1), o_acc / l_safe.unsqueeze(-1), 0.0)
    lse_out = torch.where(
        has_acc & q_valid_3d.unsqueeze(1),
        m_acc.to(torch.float64) + torch.log(l_safe.to(torch.float64)),
        torch.full((b_sz, h_q, q_len), -float("inf"), device=dev, dtype=torch.float64),
    )
    return {"o_out": o_final, "lse_out": lse_out, "m_out": m_acc, "l_out": l_safe}


def _run_triton_decode_pair_v80(
    mod: Any,
    state: IncrementalLayerTreeStateV80,
    q_slice: Tensor,
    closed_nodes: Tensor,
    closed_valid: Tensor,
    closed_lo: Tensor,
    closed_width: Tensor,
    closed_bar_x: Tensor,
    cal_t: Tensor,
    open_pages: Tensor,
    open_valid: Tensor,
    p_hi_q: Tensor,
    q_pos: Tensor,
    *,
    use_cross_moment: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Launch Phase 1 TC + Phase 23 Triton decode kernels directly (safe inside an outer CUDAGraph!)."""
    b_sz, h_q, q_len, d_h = (int(q_slice.size(s)) for s in range(4))
    h_kv = state.num_kv_heads
    g_rep = h_q // h_kv
    dev = q_slice.device
    scale_f = 1.0 / math.sqrt(float(d_h))
    f_closed = int(closed_nodes.size(-1))
    b_open = int(open_pages.size(-1))
    c_hi_buf = state.c_cent_hi if state.n_cross_nodes > 0 else state.dummy_cross_buf
    n_cross_eff = max(1, state.n_cross_nodes)

    o_out = torch.empty((b_sz, h_q, q_len, d_h), device=dev, dtype=torch.float32)
    lse_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float64)
    m_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float32)
    l_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float32)
    has_buf = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.int8)

    n_mblk = (q_len + 15) // 16
    mod._triton_decode_phase1_tc_kernel[(n_mblk, b_sz * h_q)](
        q_slice.contiguous(), state.k_buf, state.v_buf, p_hi_q.to(torch.int64).contiguous(),
        q_pos.to(torch.int64).contiguous(), state.row_lens_t, o_out, m_out, l_out, has_buf,
        q_len, state.max_seq_len, h_q, h_kv, g_rep, state.sink_len, state.page_size, scale_f,
        BLOCK_M=16, BLOCK_N=16, D_HEAD=d_h, num_warps=4,
    )
    block_k = 8 if d_h == 64 else 16
    mod._triton_decode_phase23_kernel[(q_len, b_sz * h_q)](
        q_slice.contiguous(), state.k_buf, state.v_buf, state.counts, state.v_sum, state.k_mean,
        state.is_exact_const, c_hi_buf, state.node_level, state.node_start,
        closed_nodes.to(torch.int64).contiguous(), closed_valid.to(torch.int8).contiguous(),
        closed_lo.to(torch.float32).contiguous(), closed_width.to(torch.float32).contiguous(),
        closed_bar_x.to(torch.float32).contiguous(), cal_t.contiguous(),
        open_pages.to(torch.int64).contiguous(), open_valid.to(torch.int8).contiguous(),
        q_pos.to(torch.int64).contiguous(), state.row_lens_t, has_buf,
        o_out, lse_out, m_out, l_out,
        q_len, state.max_seq_len, h_q, h_kv, g_rep, state.n_nodes, n_cross_eff,
        state.cross_start_offset, state.min_cross_level, f_closed, b_open,
        state.sink_len, state.page_size, scale_f,
        USE_CROSS=bool(use_cross_moment), BLOCK_N=16, BLOCK_K=block_k, D_HEAD=d_h, num_warps=4,
    )
    return (o_out, lse_out, m_out, l_out)


@torch.no_grad()
def minimax_decode_bridge_attn_v80(
    q_slice: Tensor,
    state: IncrementalLayerTreeStateV80,
    q_pos: Tensor,
    p_hi_q: Tensor,
    closed_nodes: Tensor,
    closed_valid: Tensor,
    closed_lo: Tensor,
    closed_width: Tensor,
    closed_bar_x: Tensor,
    open_pages: Tensor,
    open_valid: Tensor,
    *,
    local_window: int,
    use_cross_moment: bool = True,
    calib_log_bias: Tensor | None = None,
    use_cuda_graph: bool = True,
    triton_mod: Any | None = None,
) -> dict[str, Tensor]:
    """Execute 2-Stage Tensor-Core Triton Minimax Bridge on static incremental cache (reusable zero-clone CUDAGraph)."""
    b_sz, h_q, q_len, d_h = (int(q_slice.size(s)) for s in range(4))
    h_kv = state.num_kv_heads
    g_rep = h_q // h_kv
    use_triton = (triton_mod is not None) or can_use_triton_decode_v80(q_slice, state.page_size)
    if (
        (not use_triton)
        or (d_h not in (64, 128))
        or (state.page_size != 16)
        or (q_slice.dtype not in (torch.bfloat16, torch.float16, torch.float32))
    ):
        return _bridge_decode_pytorch_fallback_v80(
            q_slice, state, q_pos, p_hi_q, closed_nodes, closed_valid, closed_lo, closed_width,
            closed_bar_x, open_pages, open_valid, local_window=local_window,
            use_cross_moment=use_cross_moment, calib_log_bias=calib_log_bias,
        )

    mod = _load_triton_decode_module_v80() if triton_mod is None else triton_mod
    if mod is None:
        raise RuntimeError("Triton decode bridge module unavailable")

    dev = q_slice.device
    scale_f = 1.0 / math.sqrt(float(d_h))
    f_closed = int(closed_nodes.size(-1))
    b_open = int(open_pages.size(-1))
    cal_t = (
        torch.zeros_like(closed_lo, dtype=torch.float32)
        if calib_log_bias is None
        else calib_log_bias.to(device=dev, dtype=torch.float32)
    )
    c_hi_buf = state.c_cent_hi if state.n_cross_nodes > 0 else state.dummy_cross_buf
    n_cross_eff = max(1, state.n_cross_nodes)
    persistent = (
        state.k_buf, state.v_buf, state.counts, state.v_sum, state.k_mean,
        state.is_exact_const, c_hi_buf, state.node_level, state.node_start, state.row_lens_t,
    )
    dynamic = (
        q_slice.contiguous(),
        closed_nodes.to(torch.int64).contiguous(),
        closed_valid.to(torch.int8).contiguous(),
        closed_lo.to(torch.float32).contiguous(),
        closed_width.to(torch.float32).contiguous(),
        closed_bar_x.to(torch.float32).contiguous(),
        cal_t.contiguous(),
        open_pages.to(torch.int64).contiguous(),
        open_valid.to(torch.int8).contiguous(),
        p_hi_q.to(torch.int64).contiguous(),
        q_pos.to(torch.int64).contiguous(),
    )

    def _run(*args: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        _k, _v, _cnt, _vs, _km, _cst, _chi, _nlv, _nst, _rlen = args[:10]
        _q, _cn, _cv, _cl, _cw, _cb, _cca, _op, _ov, _phi, _qpos = args[10:]
        o_out = torch.empty((b_sz, h_q, q_len, d_h), device=dev, dtype=torch.float32)
        lse_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float64)
        m_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float32)
        l_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float32)
        has_buf = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.int8)

        n_mblk = (q_len + 15) // 16
        mod._triton_decode_phase1_tc_kernel[(n_mblk, b_sz * h_q)](
            _q, _k, _v, _phi, _qpos, _rlen, o_out, m_out, l_out, has_buf,
            q_len, state.max_seq_len, h_q, h_kv, g_rep, state.sink_len, state.page_size, scale_f,
            BLOCK_M=16, BLOCK_N=16, D_HEAD=d_h, num_warps=4,
        )
        block_k = 8 if d_h == 64 else 16
        mod._triton_decode_phase23_kernel[(q_len, b_sz * h_q)](
            _q, _k, _v, _cnt, _vs, _km, _cst, _chi, _nlv, _nst,
            _cn, _cv, _cl, _cw, _cb, _cca, _op, _ov, _qpos, _rlen, has_buf,
            o_out, lse_out, m_out, l_out,
            q_len, state.max_seq_len, h_q, h_kv, g_rep, state.n_nodes, n_cross_eff,
            state.cross_start_offset, state.min_cross_level, f_closed, b_open,
            state.sink_len, state.page_size, scale_f,
            USE_CROSS=bool(use_cross_moment), BLOCK_N=16, BLOCK_K=block_k, D_HEAD=d_h, num_warps=4,
        )
        return (o_out, lse_out, m_out, l_out)

    g_key = (
        "bridge_decode_tc2", str(dev), str(q_slice.dtype), b_sz, h_q, h_kv, q_len, state.max_seq_len,
        d_h, state.n_nodes, f_closed, b_open, state.sink_len, state.min_cross_level, bool(use_cross_moment),
    )
    o_out, lse_out, m_out, l_out = _GLOBAL_DECODE_GRAPH_CACHE.run_or_capture(
        g_key, persistent, dynamic, _run, enable_graph=use_cuda_graph and (triton_mod is None)
    )
    return {"o_out": o_out, "lse_out": lse_out, "m_out": m_out, "l_out": l_out}
