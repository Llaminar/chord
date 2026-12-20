# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Tensor-Core-first streaming 4-way attention anatomy Triton megakernel + zero-copy `CUDAGraph` replay.

Implements ``AGENTS.md`` Section 1 Rules 1–5 + `#1396` North Star Spec Stage 1:
- **Zero `[B, H, T, T]` allocations EVER** (safe for `Qwen/Qwen2.5-7B` `15.23 GB` on 24 GiB L4 at `T=4096`!).
- ``_triton_attn_anatomy_4way_tc_kernel``: 2-sweep-inside-1-CTA Flash-style **Tensor Core (`tl.dot` HMMA)**
  megakernel split across `pid_c in {0, 1, 2, 3}` (`grid=(cdiv(T, BLOCK_M), B * H_q, 4)`) with ONE
  `[BLOCK_M, D_HEAD]` accumulator per CTA (**0/0 local spills** across BF16/FP16/FP32 & `D in {64, 128}`!):
  - `pid_c == 0`: exact `lse_all`, 4-way mass `(m_sink, m_loc, m_peak, m_smooth)`, full/remote Rényi,
    remote top-1/top-2 `(s1_rem, s2_rem, idx1_rem)`, plus `o_sink` (`tl.dot`).
  - `pid_c in {1, 2, 3}`: `o_loc`, `o_peak`, `o_smooth` (`tl.dot`) -> sum == `o_dense`!
- ``attn_anatomy_4way_tiled_v80``: unified launcher dispatching to Triton+`CUDAGraph` on real CUDA BF16/FP16/FP32
  and an exact `q_blk x k_blk` tiled pure-GPU fallback on CPU/FakeTensor/FP64 (zero `[B, H, T, T]`, zero traps!).
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import tempfile
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.attention_anatomy.tiled_fallback import (
    _attn_anatomy_4way_pytorch_tiled_v80,
    _enforce_mass_conservation_v80,
    _validate_qkv_inputs_v80,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

_TRITON_ANAT_MOD_CACHE: dict[str, Any] = {}


class _CUDAGraphAnatomyCacheV80:
    """Stream-safe, transactional, bounded LRU `torch.cuda.CUDAGraph` cache (`AGENTS.md` Rule 4)."""

    def __init__(self, max_entries: int = 16) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be a positive int, got {max_entries!r}")
        self.max_entries = max_entries
        self._slots: OrderedDict[tuple[Any, ...], tuple[Any, tuple[Tensor, ...], tuple[Tensor, ...]]] = OrderedDict()

    def clear(self) -> None:
        self._slots.clear()

    def run_or_capture(
        self,
        key: tuple[Any, ...],
        inputs: tuple[Tensor, ...],
        fn: Callable[..., tuple[Tensor, ...]],
        *,
        enable_graph: bool = True,
    ) -> tuple[Tensor, ...]:
        """Execute ``fn(*inputs)`` via 1-launch ``CUDAGraph.replay()`` with transactional pre-copy validation."""
        if (
            (not enable_graph)
            or _is_fake_mode_active()
            or (not inputs)
            or (not inputs[0].is_cuda)
            or (not hasattr(torch.cuda, "CUDAGraph"))
            or torch.cuda.is_current_stream_capturing()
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

        if slot_key in self._slots:
            graph, static_in, static_out = self._slots[slot_key]
            for dst, src in zip(static_in, inputs, strict=True):
                if (
                    src.layout != torch.strided
                    or tuple(src.shape) != tuple(dst.shape)
                    or tuple(src.stride()) != tuple(dst.stride())
                    or src.dtype != dst.dtype
                    or src.device != dst.device
                ):
                    raise ValueError("Dynamic input mismatch in _CUDAGraphAnatomyCacheV80 replay")
            self._slots.move_to_end(slot_key)
            for dst, src in zip(static_in, inputs, strict=True):
                dst.copy_(src)
            graph.replay()
            return tuple(o.clone() for o in static_out)

        static_in = tuple(x.detach().contiguous().clone() for x in inputs)
        s_cap = torch.cuda.Stream(device=inputs[0].device)
        s_cap.wait_stream(cur_stream)
        with torch.cuda.stream(s_cap):
            _ = fn(*static_in)
            _ = fn(*static_in)
        cur_stream.wait_stream(s_cap)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = fn(*static_in)
        graph.replay()

        if len(self._slots) >= self.max_entries:
            self._slots.popitem(last=False)
        self._slots[slot_key] = (graph, static_in, static_out)
        return tuple(o.clone() for o in static_out)


_GLOBAL_ANATOMY_GRAPH_CACHE = _CUDAGraphAnatomyCacheV80(max_entries=16)


def clear_anatomy_cuda_graph_cache_v80() -> None:
    """Release all cached attention-anatomy CUDA Graphs and static buffers."""
    _GLOBAL_ANATOMY_GRAPH_CACHE.clear()


TRITON_ANATOMY_KERNEL_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _triton_attn_anatomy_4way_tc_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_SINK_ptr, O_LOC_ptr, O_PEAK_ptr, O_SMOOTH_ptr,
    LSE_ptr, M_SINK_ptr, M_LOC_ptr, M_PEAK_ptr, M_SMOOTH_ptr,
    H1_ALL_ptr, H2_ALL_ptr, HINF_ALL_ptr,
    H1_REM_ptr, H2_REM_ptr, HINF_REM_ptr,
    S1_REM_ptr, S2_REM_ptr, IDX1_REM_ptr,
    T_len, H_q, H_kv, G_rep,
    S_sink, W_loc, scale_f, tau_peak,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_HEAD: tl.constexpr,
):
    """Streaming Tensor-Core 2-sweep 4-way attention anatomy megakernel (ZERO [B,H,T,T] alloc, 0/0 spills).

    Grid: (cdiv(T_len, BLOCK_M), B * H_q, 4) — ONLY ONE [BLOCK_M, D_HEAD] accumulator per CTA so
    register pressure stays low (0/0 local spills at both D=64 and D=128!) with 4x SM parallelism:
    - pid_c == 0: O_sink + exact LSE, 4-way masses, full & remote Renyi H1/H2/Hinf, remote top-1/top-2.
    - pid_c == 1: O_loc | pid_c == 2: O_peak | pid_c == 3: O_smooth (all via Tensor Core tl.dot).
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_c = tl.program_id(2)

    b_idx = pid_bh // H_q
    hq_idx = pid_bh % H_q
    hkv_idx = hq_idx // G_rep
    bhkv_idx = b_idx * H_kv + hkv_idx

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    d_offs = tl.arange(0, D_HEAD)
    m_mask = m_offs < T_len

    q_base = pid_bh * T_len * D_HEAD
    kv_base = bhkv_idx * T_len * D_HEAD
    q_tile = tl.load(
        Q_ptr + q_base + m_offs[:, None] * D_HEAD + d_offs[None, :],
        mask=m_mask[:, None],
        other=0.0,
    )
    k_limit = tl.minimum((pid_m + 1) * BLOCK_M, T_len)

    # Sweep 1: exact online LSE + remote top-1/top-2 score & argmax index (pure Tensor-Core tl.dot!)
    m_all = tl.full((BLOCK_M,), -1.0e30, dtype=tl.float32)
    l_all = tl.zeros((BLOCK_M,), dtype=tl.float32)
    m_rem = tl.full((BLOCK_M,), -1.0e30, dtype=tl.float32)
    l_rem = tl.zeros((BLOCK_M,), dtype=tl.float32)
    s1_rem = tl.full((BLOCK_M,), -1.0e30, dtype=tl.float32)
    s2_rem = tl.full((BLOCK_M,), -1.0e30, dtype=tl.float32)
    idx1_rem = tl.full((BLOCK_M,), -1, dtype=tl.int64)

    for k0 in range(0, k_limit, BLOCK_N):
        n_offs = k0 + tl.arange(0, BLOCK_N)
        n_mask = n_offs < T_len
        k_tile = tl.load(
            K_ptr + kv_base + n_offs[:, None] * D_HEAD + d_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale_f
        causal = (n_offs[None, :] <= m_offs[:, None]) & m_mask[:, None] & n_mask[None, :]
        s_all = tl.where(causal, scores, -1.0e30)
        blk_m = tl.max(s_all, axis=1)
        new_m = tl.maximum(m_all, blk_m)
        l_all = l_all * tl.exp(tl.where(m_all > -1.0e29, m_all - new_m, -1.0e30)) + tl.sum(
            tl.exp(tl.where(causal, s_all - new_m[:, None], -1.0e30)), axis=1
        )
        m_all = new_m

        loc_start = tl.maximum(S_sink, m_offs - W_loc + 1)
        is_rem = causal & (n_offs[None, :] >= S_sink) & (n_offs[None, :] < loc_start[:, None])
        s_rem = tl.where(is_rem, scores, -1.0e30)
        blk_mr = tl.max(s_rem, axis=1)
        new_mr = tl.maximum(m_rem, blk_mr)
        l_rem = l_rem * tl.exp(tl.where(m_rem > -1.0e29, m_rem - new_mr, -1.0e30)) + tl.sum(
            tl.exp(tl.where(is_rem, s_rem - new_mr[:, None], -1.0e30)), axis=1
        )
        m_rem = new_mr

        if pid_c == 0:
            # Exact remote top-1 and top-2 within tile merged into running (s1_rem, s2_rem, idx1_rem)
            b1_val = blk_mr
            is_b1 = is_rem & (s_rem == b1_val[:, None])
            b1_pos = tl.min(tl.where(is_b1, n_offs[None, :], T_len), axis=1).to(tl.int64)
            is_b1_first = is_rem & (n_offs[None, :] == b1_pos[:, None])
            b2_val = tl.max(tl.where(is_rem & (~is_b1_first), scores, -1.0e30), axis=1)
            has_b1 = b1_pos < T_len
            take_new = has_b1 & (b1_val > s1_rem)
            old_s1 = s1_rem
            s1_rem = tl.where(take_new, b1_val, s1_rem)
            idx1_rem = tl.where(take_new, b1_pos, idx1_rem)
            s2_cand = tl.maximum(s2_rem, tl.where(has_b1, b1_val, -1.0e30))
            s2_rem = tl.where(take_new, tl.maximum(old_s1, b2_val), s2_cand)

    l_all_s = tl.maximum(l_all, 1.0e-30)
    l_rem_s = tl.maximum(l_rem, 1.0e-30)
    inv_l_all = 1.0 / l_all_s
    inv_l_rem = 1.0 / l_rem_s
    has_rem = l_rem > 0.0
    row_base = pid_bh * T_len
    if pid_c == 0:
        lse_all_f64 = m_all.to(tl.float64) + tl.log(l_all_s).to(tl.float64)
        tl.store(LSE_ptr + row_base + m_offs, lse_all_f64, mask=m_mask)
        tl.store(S1_REM_ptr + row_base + m_offs, tl.where(has_rem, s1_rem, -1.0e30), mask=m_mask)
        tl.store(S2_REM_ptr + row_base + m_offs, tl.where(has_rem, s2_rem, -1.0e30), mask=m_mask)
        tl.store(IDX1_REM_ptr + row_base + m_offs, idx1_rem, mask=m_mask)

    # Sweep 2: single-accumulator Tensor-Core value contraction (0/0 spills!) + exact stats on pid_c == 0
    o_acc = tl.zeros((BLOCK_M, D_HEAD), dtype=tl.float32)
    ms_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    ml_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    mp_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    mm_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    h1_all = tl.zeros((BLOCK_M,), dtype=tl.float32)
    p2_all = tl.zeros((BLOCK_M,), dtype=tl.float32)
    pmax_all = tl.zeros((BLOCK_M,), dtype=tl.float32)
    h1_rem = tl.zeros((BLOCK_M,), dtype=tl.float32)
    p2_rem = tl.zeros((BLOCK_M,), dtype=tl.float32)
    pmax_rem = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for k0 in range(0, k_limit, BLOCK_N):
        n_offs = k0 + tl.arange(0, BLOCK_N)
        n_mask = n_offs < T_len
        k_tile = tl.load(
            K_ptr + kv_base + n_offs[:, None] * D_HEAD + d_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        v_tile = tl.load(
            V_ptr + kv_base + n_offs[:, None] * D_HEAD + d_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale_f
        causal = (n_offs[None, :] <= m_offs[:, None]) & m_mask[:, None] & n_mask[None, :]
        d_all = scores - m_all[:, None]
        p_all = tl.exp(tl.where(causal, d_all, -1.0e30)) * inv_l_all[:, None]

        loc_start = tl.maximum(S_sink, m_offs - W_loc + 1)
        is_sink = causal & (n_offs[None, :] < S_sink)
        is_loc = causal & (n_offs[None, :] >= loc_start[:, None])
        is_rem = causal & (~is_sink) & (~is_loc)
        is_peak = is_rem & (p_all >= tau_peak)
        is_smooth = is_rem & (~is_peak)

        if pid_c == 0:
            ms_acc += tl.sum(tl.where(is_sink, p_all, 0.0), axis=1)
            ml_acc += tl.sum(tl.where(is_loc, p_all, 0.0), axis=1)
            mp_acc += tl.sum(tl.where(is_peak, p_all, 0.0), axis=1)
            mm_acc += tl.sum(tl.where(is_smooth, p_all, 0.0), axis=1)
            h1_all += tl.sum(-p_all * tl.where(causal, d_all, 0.0), axis=1)
            p2_all += tl.sum(p_all * p_all, axis=1)
            pmax_all = tl.maximum(pmax_all, tl.max(p_all, axis=1))

            rm_cond = is_rem & has_rem[:, None]
            d_rem = scores - m_rem[:, None]
            p_rem_cond = tl.exp(tl.where(rm_cond, d_rem, -1.0e30)) * inv_l_rem[:, None]
            h1_rem += tl.sum(-p_rem_cond * tl.where(rm_cond, d_rem, 0.0), axis=1)
            p2_rem += tl.sum(p_rem_cond * p_rem_cond, axis=1)
            pmax_rem = tl.maximum(pmax_rem, tl.max(p_rem_cond, axis=1))
            p_sel = tl.where(is_sink, p_all, 0.0)
        elif pid_c == 1:
            p_sel = tl.where(is_loc, p_all, 0.0)
        elif pid_c == 2:
            p_sel = tl.where(is_peak, p_all, 0.0)
        else:
            p_sel = tl.where(is_smooth, p_all, 0.0)

        o_acc = tl.dot(p_sel.to(v_tile.dtype), v_tile, o_acc)

    out_ptrs = q_base + m_offs[:, None] * D_HEAD + d_offs[None, :]
    if pid_c == 0:
        tl.store(O_SINK_ptr + out_ptrs, o_acc, mask=m_mask[:, None])
        tl.store(M_SINK_ptr + row_base + m_offs, ms_acc, mask=m_mask)
        tl.store(M_LOC_ptr + row_base + m_offs, ml_acc, mask=m_mask)
        tl.store(M_PEAK_ptr + row_base + m_offs, mp_acc, mask=m_mask)
        tl.store(M_SMOOTH_ptr + row_base + m_offs, mm_acc, mask=m_mask)
        h1a_v = tl.maximum(h1_all - tl.log(tl.maximum(inv_l_all, 1.0e-30)), 0.0)
        tl.store(H1_ALL_ptr + row_base + m_offs, h1a_v, mask=m_mask)
        tl.store(H2_ALL_ptr + row_base + m_offs, tl.maximum(-tl.log(tl.maximum(p2_all, 1.0e-30)), 0.0), mask=m_mask)
        tl.store(HINF_ALL_ptr + row_base + m_offs, tl.maximum(-tl.log(tl.maximum(pmax_all, 1.0e-30)), 0.0), mask=m_mask)
        h1r_v = tl.maximum(h1_rem - tl.log(tl.maximum(inv_l_rem, 1.0e-30)), 0.0)
        tl.store(H1_REM_ptr + row_base + m_offs, tl.where(has_rem, h1r_v, 0.0), mask=m_mask)
        h2r_v = tl.maximum(-tl.log(tl.maximum(p2_rem, 1.0e-30)), 0.0)
        hir_v = tl.maximum(-tl.log(tl.maximum(pmax_rem, 1.0e-30)), 0.0)
        tl.store(H2_REM_ptr + row_base + m_offs, tl.where(has_rem, h2r_v, 0.0), mask=m_mask)
        tl.store(HINF_REM_ptr + row_base + m_offs, tl.where(has_rem, hir_v, 0.0), mask=m_mask)
    elif pid_c == 1:
        tl.store(O_LOC_ptr + out_ptrs, o_acc, mask=m_mask[:, None])
    elif pid_c == 2:
        tl.store(O_PEAK_ptr + out_ptrs, o_acc, mask=m_mask[:, None])
    else:
        tl.store(O_SMOOTH_ptr + out_ptrs, o_acc, mask=m_mask[:, None])
'''


def _load_triton_anatomy_module_v80(src: str = TRITON_ANATOMY_KERNEL_SRC) -> Any | None:
    """Compile/load content-hashed Triton anatomy module on real CUDA; returns ``None`` if unavailable."""
    if _is_fake_mode_active():
        return None
    src_hash = hashlib.sha256(src.encode()).hexdigest()[:16]
    if src_hash in _TRITON_ANAT_MOD_CACHE:
        return _TRITON_ANAT_MOD_CACHE[src_hash]
    try:
        import triton  # noqa: F401
    except ImportError:
        return None
    cache_dir = Path(tempfile.gettempdir()) / "chord_v80_triton"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"attn_anatomy_{src_hash}.py"
    if not mod_path.is_file():
        tmp_path = cache_dir / f"attn_anatomy_{src_hash}.{os.getpid()}.tmp"
        tmp_path.write_text(src, encoding="utf-8")
        os.replace(tmp_path, mod_path)
    spec = importlib.util.spec_from_file_location(f"chord_v80_anat_{src_hash}", str(mod_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_ANAT_MOD_CACHE[src_hash] = mod
    return mod


def can_use_triton_anatomy_v80(q: Tensor) -> bool:
    """Return True iff real CUDA BF16/FP16/FP32 with head dim in {64, 128} (`32x64`/`32x32` TC tiles)."""
    if (
        _is_fake_mode_active()
        or (not q.is_cuda)
        or (q.dtype not in (torch.bfloat16, torch.float16, torch.float32))
        or int(q.size(-1)) not in (64, 128)
    ):
        return False
    return _load_triton_anatomy_module_v80() is not None


@torch.no_grad()
def attn_anatomy_4way_tiled_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    sink_len: int = 4,
    local_window: int = 64,
    tau_peak: float = 0.01,
    use_cuda_graph: bool = True,
    triton_mod: Any | None = None,
) -> dict[str, Tensor]:
    """Streaming 4-way attention anatomy (Triton Tensor-Core + `CUDAGraph` on CUDA, exact tiled fallback otherwise)."""
    b_sz, h_q, h_kv, g_rep, t_len, d_h = _validate_qkv_inputs_v80(
        q, k, v, sink_len=sink_len, local_window=local_window, tau_peak=tau_peak
    )
    use_triton = (triton_mod is not None) or can_use_triton_anatomy_v80(q)
    if (not use_triton) or (d_h not in (64, 128)) or (q.dtype not in (torch.bfloat16, torch.float16, torch.float32)):
        return _attn_anatomy_4way_pytorch_tiled_v80(
            q, k, v, sink_len=sink_len, local_window=local_window, tau_peak=tau_peak
        )

    mod = _load_triton_anatomy_module_v80() if triton_mod is None else triton_mod
    if mod is None:
        raise RuntimeError("Triton attention anatomy module unavailable")

    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    dev = q_c.device
    scale_f = 1.0 / math.sqrt(float(d_h))
    bm = 32
    bn = 32 if q_c.dtype == torch.float32 else 64
    nw = 4

    def _run(_q: Tensor, _k: Tensor, _v: Tensor) -> tuple[Tensor, ...]:
        out_s, sc_s = (b_sz, h_q, t_len, d_h), (b_sz, h_q, t_len)
        o_s, o_l, o_p, o_m = (torch.empty(out_s, device=dev, dtype=torch.float32) for _ in range(4))
        lse = torch.empty(sc_s, device=dev, dtype=torch.float64)
        ms, ml, mp, mm, h1a, h2a, hia, h1r, h2r, hir, s1r, s2r = (
            torch.empty(sc_s, device=dev, dtype=torch.float32) for _ in range(12)
        )
        i1r = torch.empty(sc_s, device=dev, dtype=torch.int64)
        grid = ((t_len + bm - 1) // bm, b_sz * h_q, 4)
        mod._triton_attn_anatomy_4way_tc_kernel[grid](
            _q, _k, _v, o_s, o_l, o_p, o_m, lse, ms, ml, mp, mm, h1a, h2a, hia, h1r, h2r, hir, s1r, s2r, i1r,
            t_len, h_q, h_kv, g_rep, sink_len, local_window, scale_f, float(tau_peak),
            BLOCK_M=bm, BLOCK_N=bn, D_HEAD=d_h, num_warps=nw,
        )
        return (o_s, o_l, o_p, o_m, lse, ms, ml, mp, mm, h1a, h2a, hia, h1r, h2r, hir, s1r, s2r, i1r)

    g_key = ("anat4", str(dev), str(q_c.dtype), b_sz, h_q, h_kv, t_len, d_h, sink_len, local_window, float(tau_peak))
    outs = _GLOBAL_ANATOMY_GRAPH_CACHE.run_or_capture(
        g_key, (q_c, k_c, v_c), _run, enable_graph=use_cuda_graph and (triton_mod is None)
    )
    keys = (
        "o_sink", "o_loc", "o_peak", "o_smooth", "lse_all", "m_sink", "m_loc", "m_peak", "m_smooth",
        "h1_all", "h2_all", "hinf_all", "h1_rem", "h2_rem", "hinf_rem", "s1_rem", "s2_rem", "idx1_rem",
    )
    res = dict(zip(keys, outs, strict=True))
    _enforce_mass_conservation_v80(res, input_dtype=q.dtype)
    return res
