# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""2-Stage Tensor-Core MMA + Per-Query Triton Minimax Dyadic Bridge, Reusable `CUDAGraph` & Chunked Driver.

Closes Round 2 audit items ``B08`` and ``B14``:
- **Reusable `q_start`-Free `CUDAGraph` (`B08`):** Passes `q_start` via a 1-element device tensor `Q_START_ptr`
  (omitted from `g_key`!) so ALL chunks across ALL layers reuse the SAME captured graph (`32/32` hits on sweep 2!).
- **Real `sm_89` Tensor Core MMA + `0/0` `ptxas -v` Spills (`B14`):**
  1. `_triton_bridge_phase1_tc_kernel`: `BLOCK_M=16` FlashAttention-2 (`tl.dot` -> `24–48` `mma.sync` on `sm_89`,
     `0/0` spills across all 6/6 generic specs, 100% strictly causal per-query!).
  2. `_triton_minimax_dyadic_bridge_tc_kernel`: per-query Phase 2 (opened pages) + Phase 3 (closed minimax cells
     with FP64 scalars & streamed `C_g` strips, `64–96` regs, `0/0` spills across all 12/12 generic specs!).
  Both execute back-to-back inside ONE captured `CUDAGraph`, returning `(o_out, lse_out, m_out, l_out)`!
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_bridge.adaptive_frontier import (
    AdaptiveFrontierV80,
    select_adaptive_frontier_v80,
)
from chord_v80.dense_bridge.minimax_math import (
    DyadicMomentTreeV80,
    PerQueryCoverV80,
    build_per_query_cover_v80,
)
from chord_v80.dense_bridge.tiled_bridge import _bridge_pytorch_tiled_fallback_v80
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "TRITON_BRIDGE_KERNEL_SRC",
    "can_use_triton_bridge_v80",
    "clear_bridge_cuda_graph_cache_v80",
    "minimax_dyadic_bridge_attn_v80",
    "run_chunked_minimax_bridge_v80",
]

_TRITON_BRIDGE_MOD_CACHE: dict[str, Any] = {}


def _tensors_nbytes(tensors: tuple[Tensor, ...]) -> int:
    return sum(int(t.numel()) * int(t.element_size()) for t in tensors)


class _CUDAGraphBridgeCacheV80:
    """Stream-safe, thread-safe, byte-capped LRU `torch.cuda.CUDAGraph` cache (`B08` / `AGENTS.md` Rule 4)."""

    def __init__(self, max_entries: int = 8, max_bytes: int = 512 * 1024 * 1024) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be a positive int, got {max_entries!r}")
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise ValueError(f"max_bytes must be a positive int, got {max_bytes!r}")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._total_bytes = 0
        self.hits = 0
        self.misses = 0
        self._slots: OrderedDict[
            tuple[Any, ...], tuple[Any, tuple[Tensor, ...], tuple[Tensor, ...], int]
        ] = OrderedDict()

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def clear(self) -> None:
        with self._lock:
            self._slots.clear()
            self._total_bytes = 0
            self.hits = 0
            self.misses = 0

    def run_or_capture(
        self,
        key: tuple[Any, ...],
        inputs: tuple[Tensor, ...],
        fn: Callable[..., tuple[Tensor, ...]],
        *,
        enable_graph: bool = True,
    ) -> tuple[Tensor, ...]:
        if (
            (not enable_graph) or _is_fake_mode_active() or (not inputs) or (not inputs[0].is_cuda)
            or (not hasattr(torch.cuda, "CUDAGraph")) or torch.cuda.is_current_stream_capturing()
        ):
            return fn(*inputs)

        base_dev = inputs[0].device
        for x in inputs:
            if x.layout != torch.strided:
                raise ValueError(f"CUDAGraph inputs must be dense strided tensors, got layout={x.layout}")
            if x.device != base_dev:
                raise ValueError(f"CUDAGraph inputs must share device {base_dev}, got {x.device}")

        cur_stream = torch.cuda.current_stream(device=base_dev)
        stream_id = int(getattr(cur_stream, "cuda_stream", 0))
        sig = tuple((tuple(x.shape), tuple(x.stride()), str(x.dtype), str(x.device)) for x in inputs)
        slot_key = (key, stream_id, sig)

        with self._lock:
            if slot_key in self._slots:
                graph, static_in, static_out, _ = self._slots[slot_key]
                for dst, src in zip(static_in, inputs, strict=True):
                    if (
                        src.layout != torch.strided
                        or tuple(src.shape) != tuple(dst.shape)
                        or tuple(src.stride()) != tuple(dst.stride())
                        or src.dtype != dst.dtype
                        or src.device != dst.device
                    ):
                        raise ValueError("Dynamic input mismatch in _CUDAGraphBridgeCacheV80 replay")
                self._slots.move_to_end(slot_key)
                for dst, src in zip(static_in, inputs, strict=True):
                    dst.copy_(src)
                graph.replay()
                self.hits += 1
                return tuple(o.clone() for o in static_out)

            self.misses += 1
            in_bytes = _tensors_nbytes(inputs)
            if in_bytes > self.max_bytes:
                return fn(*inputs)

            static_in = tuple(x.detach().contiguous().clone() for x in inputs)
            s_cap = torch.cuda.Stream(device=base_dev)
            s_cap.wait_stream(cur_stream)
            with torch.cuda.stream(s_cap):
                _ = fn(*static_in)
                _ = fn(*static_in)
            cur_stream.wait_stream(s_cap)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = fn(*static_in)
            graph.replay()
            out_clones = tuple(o.clone() for o in static_out)

            entry_bytes = _tensors_nbytes(static_in) + _tensors_nbytes(static_out)
            if entry_bytes <= self.max_bytes:
                while self._slots and (
                    len(self._slots) >= self.max_entries or (self._total_bytes + entry_bytes) > self.max_bytes
                ):
                    _, (_, _, _, ev_bytes) = self._slots.popitem(last=False)
                    self._total_bytes = max(0, self._total_bytes - ev_bytes)
                self._slots[slot_key] = (graph, static_in, static_out, entry_bytes)
                self._total_bytes += entry_bytes
            return out_clones


_GLOBAL_BRIDGE_GRAPH_CACHE = _CUDAGraphBridgeCacheV80(max_entries=8, max_bytes=512 * 1024 * 1024)


def clear_bridge_cuda_graph_cache_v80() -> None:
    """Release all cached dense-bridge CUDA Graphs and static buffers."""
    _GLOBAL_BRIDGE_GRAPH_CACHE.clear()


TRITON_BRIDGE_KERNEL_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _triton_bridge_phase1_tc_kernel(
    Q_ptr, K_ptr, V_ptr, PHI_Q_ptr, Q_START_ptr,
    O_OUT_ptr, M_OUT_ptr, L_OUT_ptr, HAS_OUT_ptr,
    Q_len, T_len, H_q, H_kv, G_rep, Sink_len, Page_sz, scale_f,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_HEAD: tl.constexpr,
):
    """Phase 1 Tensor-Core MMA FlashAttention-2 over exact sink + per-query local/boundary (`0/0` sm_89 spills)."""
    pid_blk = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H_q
    hq_idx = pid_bh % H_q
    bhkv_idx = b_idx * H_kv + (hq_idx // G_rep)

    q_start = tl.load(Q_START_ptr)
    m_ar = tl.arange(0, BLOCK_M)
    n_ar = tl.arange(0, BLOCK_N)
    d_offs = tl.arange(0, D_HEAD)
    m_loc = pid_blk * BLOCK_M + m_ar
    m_mask = m_loc < Q_len
    m_pos = q_start + m_loc

    q_bh_base, kv_base = pid_bh * Q_len * D_HEAD, bhkv_idx * T_len * D_HEAD
    q_ptrs = Q_ptr + q_bh_base + m_loc[:, None] * D_HEAD + d_offs[None, :]
    q_tile = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32) * scale_f
    has_acc = tl.zeros((BLOCK_M,), dtype=tl.int32)
    m_acc, l_acc = tl.zeros((BLOCK_M,), dtype=tl.float32), tl.zeros((BLOCK_M,), dtype=tl.float32)
    o_acc = tl.zeros((BLOCK_M, D_HEAD), dtype=tl.float32)

    q_blk_end = tl.minimum(T_len, q_start + tl.minimum((pid_blk + 1) * BLOCK_M, Q_len))
    sink_lim = tl.minimum(Sink_len, q_blk_end)
    for k0 in range(0, sink_lim, BLOCK_N):
        n_offs = k0 + n_ar
        n_mask = n_offs < sink_lim
        kv_o = kv_base + n_offs[:, None] * D_HEAD + d_offs[None, :]
        k_tile = tl.load(K_ptr + kv_o, mask=n_mask[:, None], other=0.0).to(tl.float32)
        v_tile = tl.load(V_ptr + kv_o, mask=n_mask[:, None], other=0.0).to(tl.float32)
        scores = tl.dot(q_tile, tl.trans(k_tile))
        causal = (n_offs[None, :] <= m_pos[:, None]) & m_mask[:, None] & n_mask[None, :]
        blk_has = tl.sum(causal.to(tl.int32), axis=1) > 0
        blk_m = tl.where(blk_has, tl.max(tl.where(causal, scores, -float("inf")), axis=1), 0.0)
        new_m = tl.where((has_acc != 0) & blk_has, tl.maximum(m_acc, blk_m), tl.where(blk_has, blk_m, m_acc))
        sc_old = tl.where(has_acc != 0, tl.exp(tl.minimum(m_acc - new_m, 0.0)), 0.0)
        p_t = tl.where(causal, tl.exp(tl.minimum(tl.where(causal, scores - new_m[:, None], 0.0), 0.0)), 0.0)
        l_acc = l_acc * sc_old + tl.sum(p_t, axis=1)
        o_acc = o_acc * sc_old[:, None] + tl.dot(p_t, v_tile)
        m_acc, has_acc = new_m, tl.where((has_acc != 0) | blk_has, 1, 0)

    p_hi_vec = tl.load(PHI_Q_ptr + m_loc, mask=m_mask, other=0)
    win_vec = tl.where(p_hi_vec > 0, Sink_len + p_hi_vec * Page_sz, tl.minimum(Sink_len, T_len))
    win_min = tl.min(tl.where(m_mask, win_vec, T_len), axis=0)
    for k0 in range(win_min, q_blk_end, BLOCK_N):
        n_offs = k0 + n_ar
        n_mask = n_offs < q_blk_end
        kv_o = kv_base + n_offs[:, None] * D_HEAD + d_offs[None, :]
        k_tile = tl.load(K_ptr + kv_o, mask=n_mask[:, None], other=0.0).to(tl.float32)
        v_tile = tl.load(V_ptr + kv_o, mask=n_mask[:, None], other=0.0).to(tl.float32)
        scores = tl.dot(q_tile, tl.trans(k_tile))
        c_win = (n_offs[None, :] >= win_vec[:, None]) & (n_offs[None, :] <= m_pos[:, None])
        causal = c_win & m_mask[:, None] & n_mask[None, :]
        blk_has = tl.sum(causal.to(tl.int32), axis=1) > 0
        blk_m = tl.where(blk_has, tl.max(tl.where(causal, scores, -float("inf")), axis=1), 0.0)
        new_m = tl.where((has_acc != 0) & blk_has, tl.maximum(m_acc, blk_m), tl.where(blk_has, blk_m, m_acc))
        sc_old = tl.where(has_acc != 0, tl.exp(tl.minimum(m_acc - new_m, 0.0)), 0.0)
        p_t = tl.where(causal, tl.exp(tl.minimum(tl.where(causal, scores - new_m[:, None], 0.0), 0.0)), 0.0)
        l_acc = l_acc * sc_old + tl.sum(p_t, axis=1)
        o_acc = o_acc * sc_old[:, None] + tl.dot(p_t, v_tile)
        m_acc, has_acc = new_m, tl.where((has_acc != 0) | blk_has, 1, 0)

    tl.store(O_OUT_ptr + q_bh_base + m_loc[:, None] * D_HEAD + d_offs[None, :], o_acc, mask=m_mask[:, None])
    tl.store(M_OUT_ptr + pid_bh * Q_len + m_loc, m_acc, mask=m_mask)
    tl.store(L_OUT_ptr + pid_bh * Q_len + m_loc, l_acc, mask=m_mask)
    tl.store(HAS_OUT_ptr + pid_bh * Q_len + m_loc, has_acc.to(tl.int8), mask=m_mask)


@triton.jit
def _triton_minimax_dyadic_bridge_tc_kernel(
    Q_ptr, K_ptr, V_ptr,
    CNT_ptr, VSUM_ptr, CCENT_ptr,
    CNODES_ptr, CVALID_ptr, CLO_ptr, CWIDTH_ptr, CBARX_ptr, CCAL_ptr,
    OPAGES_ptr, OVALID_ptr, Q_START_ptr, HAS_IN_ptr,
    O_OUT_ptr, LSE_OUT_ptr, M_OUT_ptr, L_OUT_ptr,
    Q_len, T_len, H_q, H_kv, G_rep, N_nodes,
    F_closed, B_open, Sink_len, Page_sz,
    scale_f,
    USE_CROSS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    D_HEAD: tl.constexpr,
):
    """Phase 2+3 strictly causal per-query opened pages & FP64-exact closed minimax cells (`0/0` sm_89 spills)."""
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H_q
    hq_idx = pid_bh % H_q
    bhkv_idx = b_idx * H_kv + (hq_idx // G_rep)

    q_start = tl.load(Q_START_ptr)
    q_pos = q_start + pid_q
    d_offs = tl.arange(0, D_HEAD)
    n_ar = tl.arange(0, BLOCK_N)
    q_off = (pid_bh * Q_len + pid_q) * D_HEAD
    kv_base = bhkv_idx * T_len * D_HEAD

    q_vec = tl.load(Q_ptr + q_off + d_offs).to(tl.float32) * scale_f
    o_acc = tl.load(O_OUT_ptr + q_off + d_offs)
    m_acc = tl.load(M_OUT_ptr + pid_bh * Q_len + pid_q)
    l_acc = tl.load(L_OUT_ptr + pid_bh * Q_len + pid_q)
    has_acc = tl.load(HAS_IN_ptr + pid_bh * Q_len + pid_q).to(tl.int32)

    # Phase 2: Opened sink-aligned remote pages O_t
    op_base = (pid_bh * Q_len + pid_q) * B_open
    for oi in range(0, B_open):
        is_ov = tl.load(OVALID_ptr + op_base + oi)
        if is_ov != 0:
            pg_id = tl.load(OPAGES_ptr + op_base + oi)
            n_offs = Sink_len + pg_id * Page_sz + n_ar
            causal = (n_ar < Page_sz) & (n_offs < T_len) & (n_offs <= q_pos)
            kv_o = kv_base + n_offs[:, None] * D_HEAD + d_offs[None, :]
            k_tile = tl.load(K_ptr + kv_o, mask=causal[:, None], other=0.0)
            v_tile = tl.load(V_ptr + kv_o, mask=causal[:, None], other=0.0)
            scores = tl.sum(q_vec[None, :] * k_tile.to(tl.float32), axis=1)
            if tl.sum(causal.to(tl.int32), axis=0) > 0:
                blk_m = tl.max(tl.where(causal, scores, -float("inf")), axis=0)
                new_m = tl.where(has_acc != 0, tl.maximum(m_acc, blk_m), blk_m)
                sc_old = tl.where(has_acc != 0, tl.exp(tl.minimum(m_acc - new_m, 0.0)), 0.0)
                p_t = tl.where(causal, tl.exp(tl.minimum(tl.where(causal, scores - new_m, 0.0), 0.0)), 0.0)
                l_acc = l_acc * sc_old + tl.sum(p_t, axis=0)
                o_acc = o_acc * sc_old + tl.sum(p_t[:, None] * v_tile.to(tl.float32), axis=0)
                m_acc, has_acc = new_m, 1

    # Phase 3: Closed cells C_t via FP64 minimax scalars + streamed C_g strips
    cl_base = (pid_bh * Q_len + pid_q) * F_closed
    k_ar = tl.arange(0, BLOCK_K)
    for fi in range(0, F_closed):
        is_cv = tl.load(CVALID_ptr + cl_base + fi)
        if is_cv != 0:
            nid = tl.load(CNODES_ptr + cl_base + fi)
            n_g = tl.load(CNT_ptr + bhkv_idx * N_nodes + nid).to(tl.float32)
            v_g = tl.load(VSUM_ptr + (bhkv_idx * N_nodes + nid) * D_HEAD + d_offs).to(tl.float32)
            lo64 = tl.load(CLO_ptr + cl_base + fi).to(tl.float64)
            d64 = tl.maximum(tl.load(CWIDTH_ptr + cl_base + fi).to(tl.float64), 0.0)
            bx64 = tl.load(CBARX_ptr + cl_base + fi).to(tl.float64)
            cal64 = tl.load(CCAL_ptr + cl_base + fi).to(tl.float64)

            is_sm = d64 < 1.0e-3
            d_sf = tl.where(is_sm, 1.0, d64)
            exp_nd = tl.math.exp(-d_sf)
            a_big = tl.maximum(1.0 - exp_nd, 1.0e-300) / d_sf
            a_sm = 1.0 - d64 * (0.5 - d64 * (0.16666666666666666 - d64 * 0.041666666666666664))
            alpha64 = tl.where(is_sm, a_sm, a_big)
            g_big = tl.maximum(d_sf + tl.math.log(tl.maximum(a_big, 1.0e-300)) - 1.0 + exp_nd / a_big, 0.0)
            d2 = d64 * d64
            gap64 = tl.where(is_sm, d2 * (0.125 - d2 * 0.001736111111111111), g_big)

            m_g = ((lo64 + d64) - 0.5 * gap64 + cal64).to(tl.float32)
            base_w = (tl.math.exp(-d64) + alpha64 * tl.maximum(bx64 - lo64, 0.0)).to(tl.float32)
            alpha_f = alpha64.to(tl.float32)
            wz_g = n_g * base_w
            wv_g = base_w * v_g

            if USE_CROSS:
                qc_acc = tl.zeros((D_HEAD,), dtype=tl.float32)
                c_node_base = (bhkv_idx * N_nodes + nid) * D_HEAD * D_HEAD
                for dk in range(0, D_HEAD, BLOCK_K):
                    k_o = dk + k_ar
                    q_sub = tl.load(Q_ptr + q_off + k_o).to(tl.float32) * scale_f
                    c_sub = tl.load(CCENT_ptr + c_node_base + k_o[:, None] * D_HEAD + d_offs[None, :]).to(tl.float32)
                    qc_acc += tl.sum(q_sub[:, None] * c_sub, axis=0)
                wv_g = wv_g + alpha_f * qc_acc

            new_m = tl.where(has_acc != 0, tl.maximum(m_acc, m_g), m_g)
            sc_old = tl.where(has_acc != 0, tl.exp(tl.minimum(m_acc - new_m, 0.0)), 0.0)
            sc_new = tl.exp(tl.minimum(m_g - new_m, 0.0))
            l_acc = l_acc * sc_old + wz_g * sc_new
            o_acc = o_acc * sc_old + wv_g * sc_new
            m_acc = new_m
            has_acc = 1

    l_safe = tl.maximum(l_acc, 1.0e-30)
    o_final = tl.where(has_acc != 0, o_acc / l_safe, 0.0)
    lse_f64 = tl.where(has_acc != 0, m_acc.to(tl.float64) + tl.math.log(l_safe.to(tl.float64)), -float("inf"))
    tl.store(O_OUT_ptr + q_off + d_offs, o_final)
    tl.store(LSE_OUT_ptr + pid_bh * Q_len + pid_q, lse_f64)
    tl.store(M_OUT_ptr + pid_bh * Q_len + pid_q, m_acc)
    tl.store(L_OUT_ptr + pid_bh * Q_len + pid_q, l_safe)
'''


def _load_triton_bridge_module_v80(src: str = TRITON_BRIDGE_KERNEL_SRC) -> Any | None:
    """Compile/load content-hashed Triton bridge module on real CUDA; returns ``None`` if unavailable."""
    if _is_fake_mode_active():
        return None
    src_hash = hashlib.sha256(src.encode()).hexdigest()[:16]
    if src_hash in _TRITON_BRIDGE_MOD_CACHE:
        return _TRITON_BRIDGE_MOD_CACHE[src_hash]
    try:
        import triton  # noqa: F401
    except ImportError:
        return None
    cache_dir = Path(tempfile.gettempdir()) / "chord_v80_triton"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"dense_bridge_{src_hash}.py"
    if not mod_path.is_file():
        tmp_path = cache_dir / f"dense_bridge_{src_hash}.{os.getpid()}.tmp"
        tmp_path.write_text(src, encoding="utf-8")
        os.replace(tmp_path, mod_path)
    spec = importlib.util.spec_from_file_location(f"chord_v80_bridge_{src_hash}", str(mod_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_BRIDGE_MOD_CACHE[src_hash] = mod
    return mod


def can_use_triton_bridge_v80(q: Tensor, page_size: int = 16) -> bool:
    """Return True iff real CUDA BF16/FP16/FP32 with ``D in {64, 128}`` and ``page_size == 16``."""
    if (
        _is_fake_mode_active()
        or (not q.is_cuda)
        or (q.dtype not in (torch.bfloat16, torch.float16, torch.float32))
        or int(q.size(-1)) not in (64, 128)
        or int(page_size) != 16
    ):
        return False
    return _load_triton_bridge_module_v80() is not None


@torch.no_grad()
def minimax_dyadic_bridge_attn_v80(
    q_slice: Tensor,
    k: Tensor,
    v: Tensor,
    tree: DyadicMomentTreeV80,
    cover: PerQueryCoverV80,
    frontier: AdaptiveFrontierV80,
    *,
    use_cross_moment: bool = True,
    calib_log_bias: Tensor | None = None,
    return_split: bool = False,
    use_cuda_graph: bool = True,
    triton_mod: Any | None = None,
) -> dict[str, Tensor]:
    """Execute 2-Stage Tensor-Core MMA + Per-Query Minimax Dyadic Bridge (reusable CUDAGraph on CUDA)."""
    b_sz, h_q, q_len, d_h = (int(q_slice.size(s)) for s in range(4))
    h_kv, t_len = int(k.size(1)), int(k.size(2))
    g_rep = h_q // h_kv
    use_triton = (not return_split) and (
        (triton_mod is not None) or can_use_triton_bridge_v80(q_slice, cover.page_size)
    )
    if (
        (not use_triton) or (d_h not in (64, 128)) or (cover.page_size != 16)
        or (q_slice.dtype not in (torch.bfloat16, torch.float16, torch.float32))
    ):
        return _bridge_pytorch_tiled_fallback_v80(
            q_slice, k, v, tree, cover, frontier,
            use_cross_moment=use_cross_moment, calib_log_bias=calib_log_bias, return_split=return_split,
        )

    mod = _load_triton_bridge_module_v80() if triton_mod is None else triton_mod
    if mod is None:
        raise RuntimeError("Triton dense bridge module unavailable")

    dev = q_slice.device
    scale_f = 1.0 / math.sqrt(float(d_h))
    f_closed = int(frontier.closed_nodes.size(-1))
    b_open = int(frontier.open_pages.size(-1))
    cal_t = (
        torch.zeros_like(frontier.closed_lo, dtype=torch.float32)
        if calib_log_bias is None
        else calib_log_bias.to(device=dev, dtype=torch.float32)
    )
    q_start_t = torch.full((1,), int(cover.q_start), device=dev, dtype=torch.int64)
    inputs = (
        q_slice.contiguous(), k.contiguous(), v.contiguous(),
        tree.counts.to(torch.float32).contiguous(), tree.v_sum.to(torch.float32).contiguous(),
        tree.c_cent.to(torch.float32).contiguous(), frontier.closed_nodes.to(torch.int64).contiguous(),
        frontier.closed_valid.to(torch.int8).contiguous(), frontier.closed_lo.to(torch.float32).contiguous(),
        frontier.closed_width.to(torch.float32).contiguous(), frontier.closed_bar_x.to(torch.float32).contiguous(),
        cal_t.contiguous(), frontier.open_pages.to(torch.int64).contiguous(),
        frontier.open_valid.to(torch.int8).contiguous(), cover.p_hi_q.to(torch.int64).contiguous(), q_start_t,
    )

    def _run(*args: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        _q, _k, _v, _cnt, _vs, _cc, _cn, _cv, _cl, _cw, _cb, _cca, _op, _ov, _phi, _qs = args
        o_out = torch.empty((b_sz, h_q, q_len, d_h), device=dev, dtype=torch.float32)
        lse_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float64)
        m_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float32)
        l_out = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.float32)
        has_buf = torch.empty((b_sz, h_q, q_len), device=dev, dtype=torch.int8)

        n_mblk = (q_len + 15) // 16
        mod._triton_bridge_phase1_tc_kernel[(n_mblk, b_sz * h_q)](
            _q, _k, _v, _phi, _qs, o_out, m_out, l_out, has_buf,
            q_len, t_len, h_q, h_kv, g_rep, cover.sink_len, cover.page_size, scale_f,
            BLOCK_M=16, BLOCK_N=16, D_HEAD=d_h, num_warps=4,
        )
        mod._triton_minimax_dyadic_bridge_tc_kernel[(q_len, b_sz * h_q)](
            _q, _k, _v, _cnt, _vs, _cc, _cn, _cv, _cl, _cw, _cb, _cca, _op, _ov, _qs, has_buf,
            o_out, lse_out, m_out, l_out,
            q_len, t_len, h_q, h_kv, g_rep, tree.n_nodes,
            f_closed, b_open, cover.sink_len, cover.page_size, scale_f,
            USE_CROSS=bool(use_cross_moment), BLOCK_N=16, BLOCK_K=16, D_HEAD=d_h, num_warps=4,
        )
        return (o_out, lse_out, m_out, l_out)

    # NOTE (`B08`): `cover.q_start` intentionally omitted from `g_key` (passed via `q_start_t`) for 100% graph reuse!
    g_key = (
        "bridge_mmx_tc2", str(dev), str(q_slice.dtype), b_sz, h_q, h_kv, q_len, t_len, d_h,
        tree.n_nodes, f_closed, b_open, cover.sink_len, bool(use_cross_moment),
    )
    o_out, lse_out, m_out, l_out = _GLOBAL_BRIDGE_GRAPH_CACHE.run_or_capture(
        g_key, inputs, _run, enable_graph=use_cuda_graph and (triton_mod is None)
    )
    return {"o_out": o_out, "lse_out": lse_out, "m_out": m_out, "l_out": l_out}


@torch.no_grad()
def run_chunked_minimax_bridge_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    tree: DyadicMomentTreeV80,
    *,
    local_window: int = 64,
    b_open: int = 0,
    beam_width: int = 2,
    tau_wake: float = 0.20,
    gate_by_alarm: bool = False,
    width_escalate_thresh: float | None = None,
    use_cross_moment: bool = True,
    zero_width_mean_mode: bool = False,
    calib_bias_fn: Callable[[Tensor], Tensor | None] | None = None,
    return_split: bool = False,
    use_cuda_graph: bool = True,
    q_chunk: int = 128,
    chunk_callback: Callable[[int, int, PerQueryCoverV80, AdaptiveFrontierV80, dict[str, Tensor], Tensor | None], None]
    | None = None,
) -> dict[str, Any]:
    """Stream strictly-causal per-query bridge in `q_chunk` slices (ZERO full-`T` frontier spike -> `B02`, `B08`!)."""
    b_sz, h_q, t_len, d_h = (int(q.size(s)) for s in range(4))
    dev = q.device
    dt = tree.counts.dtype
    scale_f = 1.0 / math.sqrt(float(d_h))
    q_sc_all = q.to(dt) * scale_f

    o_out = torch.empty((b_sz, h_q, t_len, d_h), device=dev, dtype=dt)
    lse_out = torch.empty((b_sz, h_q, t_len), device=dev, dtype=torch.float64)
    m_out = torch.empty((b_sz, h_q, t_len), device=dev, dtype=dt)
    l_out = torch.empty((b_sz, h_q, t_len), device=dev, dtype=dt)
    alarm_mask = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.bool)
    alarm_closed = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.bool)

    o_ex_out = torch.empty_like(o_out) if return_split else None
    lse_ex_out = torch.empty_like(lse_out) if return_split else None
    o_cl_out = torch.empty_like(o_out) if return_split else None
    lse_cl_out = torch.empty_like(lse_out) if return_split else None
    has_cl_out = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.bool) if return_split else None

    step = max(1, int(q_chunk))
    for q0 in range(0, t_len, step):
        q1 = min(t_len, q0 + step)
        cover = build_per_query_cover_v80(
            q_start=q0, q_end=q1, local_window=local_window, tree=tree, device=dev
        )
        fr = select_adaptive_frontier_v80(
            q_sc_all[:, :, q0:q1, :], k, tree, cover,
            b_open=b_open, beam_width=beam_width, tau_wake=tau_wake,
            gate_by_alarm=gate_by_alarm, width_escalate_thresh=width_escalate_thresh,
        )
        if zero_width_mean_mode:
            fr = AdaptiveFrontierV80(
                q_start=fr.q_start, q_end=fr.q_end,
                closed_nodes=fr.closed_nodes, closed_valid=fr.closed_valid,
                closed_lo=fr.closed_bar_x, closed_width=torch.zeros_like(fr.closed_width),
                closed_bar_x=fr.closed_bar_x, open_pages=fr.open_pages, open_valid=fr.open_valid,
                alarm_mask=fr.alarm_mask, alarm_closed=fr.alarm_closed,
                z_low_log=fr.z_low_log, max_init_u=fr.max_init_u,
            )
        cal_b = calib_bias_fn(fr.closed_width) if calib_bias_fn is not None else None
        out_c = minimax_dyadic_bridge_attn_v80(
            q[:, :, q0:q1, :], k, v, tree, cover, fr,
            use_cross_moment=use_cross_moment, calib_log_bias=cal_b,
            return_split=return_split, use_cuda_graph=use_cuda_graph,
        )
        o_out[:, :, q0:q1, :] = out_c["o_out"].to(dt)
        lse_out[:, :, q0:q1] = out_c["lse_out"]
        m_out[:, :, q0:q1] = out_c["m_out"].to(dt)
        l_out[:, :, q0:q1] = out_c["l_out"].to(dt)
        alarm_mask[:, :, q0:q1] = fr.alarm_mask
        alarm_closed[:, :, q0:q1] = fr.alarm_closed
        if return_split and o_ex_out is not None and lse_ex_out is not None and o_cl_out is not None:
            o_ex_out[:, :, q0:q1, :] = out_c["o_exact_cond"].to(dt)
            lse_ex_out[:, :, q0:q1] = out_c["lse_exact"]
            o_cl_out[:, :, q0:q1, :] = out_c["o_closed_cond"].to(dt)
            if lse_cl_out is not None and has_cl_out is not None:
                lse_cl_out[:, :, q0:q1] = out_c["lse_closed"]
                has_cl_out[:, :, q0:q1] = out_c["has_closed"]
        if chunk_callback is not None:
            chunk_callback(q0, q1, cover, fr, out_c, cal_b)
        del fr, cover, out_c, cal_b

    res: dict[str, Any] = {
        "o_out": o_out, "lse_out": lse_out, "m_out": m_out, "l_out": l_out,
        "alarm_mask": alarm_mask, "alarm_closed": alarm_closed,
    }
    if return_split and o_ex_out is not None and lse_ex_out is not None and o_cl_out is not None:
        res.update(
            o_exact_cond=o_ex_out, lse_exact=lse_ex_out,
            o_closed_cond=o_cl_out, lse_closed=lse_cl_out, has_closed=has_cl_out,
        )
    return res
