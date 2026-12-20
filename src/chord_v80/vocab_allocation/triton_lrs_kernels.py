# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Tensor-Core-first resident Triton megakernels + zero-copy CUDA Graph replay for `E ≈ U V^T + S` (`VAS03`).

Complies strictly with ``AGENTS.md`` Section 1 Rules 1–5 + `#1373` live L4 Nsight tuning:
- ``_triton_lrs_embed_tc_kernel``: fused row-gather of ``U[ids]`` + BF16/FP16/TF32 Tensor-Core ``tl.dot``
  (`BLOCK_M=64, BLOCK_N=64, BLOCK_K=32`, real `mma.sync`/`HMMA`, `0/0` spills, `0` `[N, r]` intermediate!).
- ``_triton_lrs_csr_embed_add_kernel``: resident 1-launch CSR sparse scatter-add via hardware ``tl.atomic_add``
  (`num_warps=1`, handles duplicate columns identically to LM-head, `0/0` spills!).
- ``_triton_lrs_csr_lmhead_add_kernel``: resident 1-launch coalesced ``H_T[col, m:m+128]`` CSR sparse LM-head add
  (`BLOCK_M=128, BLOCK_E=8, num_warps=4`) — contiguous 256B L2 vector loads eliminating uncoalesced gather stalls!
- ``_CUDAGraphLrsCacheV80``: binds constant factor/CSR buffers by data_ptr (holding strong refs, **ZERO D2D
  constant copies on replay**, eliminating the `1.36 GB` replay overhead from `#1372`/`#1373`!), copying ONLY
  dynamic activation/ID buffers on 1-launch ``CUDAGraph.replay()``!
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

_TRITON_LRS_MOD_CACHE: dict[str, Any] = {}
_VALID_RP_DTYPES = (torch.int32, torch.int64)
_VALID_CI_DTYPES = (torch.uint16, torch.int32, torch.int64)


class _CUDAGraphLrsCacheV80:
    """Stream-safe, zero-copy-const, nested-capture-guarded bounded LRU `CUDAGraph` cache (`AGENTS.md` Rule 4)."""

    def __init__(self, max_entries: int = 32) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be a positive int, got {max_entries!r}")
        self.max_entries = max_entries
        self._slots: OrderedDict[
            tuple[Any, ...], tuple[Any, tuple[Tensor, ...], tuple[Tensor, ...], tuple[Tensor, ...]]
        ] = OrderedDict()

    def clear(self) -> None:
        self._slots.clear()

    def run_or_capture(
        self,
        key: tuple[Any, ...],
        dynamic_inputs: tuple[Tensor, ...],
        const_inputs: tuple[Tensor, ...],
        fn: Callable[..., tuple[Tensor, ...]],
        *,
        enable_graph: bool = True,
    ) -> tuple[Tensor, ...]:
        """Run ``fn(*dynamic_inputs, *const_inputs)`` via 1-launch ``CUDAGraph.replay()`` (dynamic copies only)."""
        if (
            (not enable_graph)
            or _is_fake_mode_active()
            or (not dynamic_inputs)
            or (not dynamic_inputs[0].is_cuda)
            or (not hasattr(torch.cuda, "CUDAGraph"))
            or torch.cuda.is_current_stream_capturing()
        ):
            return fn(*dynamic_inputs, *const_inputs)

        cur_stream = torch.cuda.current_stream(device=dynamic_inputs[0].device)
        stream_id = int(getattr(cur_stream, "cuda_stream", 0))
        dyn_sig = tuple((tuple(x.shape), str(x.dtype), str(x.device)) for x in dynamic_inputs)
        const_sig = tuple((int(x.data_ptr()), tuple(x.shape), str(x.dtype), str(x.device)) for x in const_inputs)
        slot_key = (key, stream_id, dyn_sig, const_sig)

        if slot_key in self._slots:
            graph, static_dyn, _pinned_consts, static_out = self._slots[slot_key]
            # B13: transactional validation of ALL dynamic inputs BEFORE mutating any static buffer!
            for dst, src in zip(static_dyn, dynamic_inputs, strict=True):
                if (
                    getattr(src, "is_sparse", False)
                    or tuple(src.shape) != tuple(dst.shape)
                    or src.dtype != dst.dtype
                    or src.device != dst.device
                ):
                    raise ValueError("Dynamic input mismatch in _CUDAGraphLrsCacheV80 replay")
            self._slots.move_to_end(slot_key)
            for dst, src in zip(static_dyn, dynamic_inputs, strict=True):
                dst.copy_(src)
            graph.replay()
            return tuple(o.clone() for o in static_out)

        static_dyn = tuple(x.detach().clone() for x in dynamic_inputs)
        pinned_consts = tuple(const_inputs)
        s_cap = torch.cuda.Stream(device=dynamic_inputs[0].device)
        s_cap.wait_stream(cur_stream)
        with torch.cuda.stream(s_cap):
            _ = fn(*static_dyn, *pinned_consts)
            _ = fn(*static_dyn, *pinned_consts)
        cur_stream.wait_stream(s_cap)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = fn(*static_dyn, *pinned_consts)
        graph.replay()

        if len(self._slots) >= self.max_entries:
            self._slots.popitem(last=False)
        self._slots[slot_key] = (graph, static_dyn, pinned_consts, static_out)
        return tuple(o.clone() for o in static_out)


_GLOBAL_LRS_GRAPH_CACHE = _CUDAGraphLrsCacheV80(max_entries=32)


def clear_lrs_cuda_graph_cache_v80() -> None:
    """Release all cached LRS CUDA Graphs and static replay buffers."""
    _GLOBAL_LRS_GRAPH_CACHE.clear()


TRITON_LRS_KERNEL_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _triton_lrs_embed_tc_kernel(
    IDS_ptr, U_ptr, VT_ptr, OUT_ptr,
    N_tok, V_rows, R_dim, D_dim,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused row-gather U[ids] + BF16/FP16/TF32 Tensor Core tl.dot(U[ids], V^T) -> OUT[N, D]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < N_tok
    n_mask = n_offs < D_dim

    raw_ids = tl.load(IDS_ptr + m_offs, mask=m_mask, other=0).to(tl.int64)
    in_bounds = m_mask & (raw_ids >= 0) & (raw_ids < V_rows)
    row_ids = tl.where(in_bounds, raw_ids, 0)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, R_dim, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < R_dim
        u_ptrs = U_ptr + row_ids[:, None] * R_dim + k_offs[None, :]
        vt_ptrs = VT_ptr + k_offs[:, None] * D_dim + n_offs[None, :]
        u_tile = tl.load(u_ptrs, mask=in_bounds[:, None] & k_mask[None, :], other=0.0)
        vt_tile = tl.load(vt_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(u_tile, vt_tile, acc)

    out_ptrs = OUT_ptr + m_offs[:, None] * D_dim + n_offs[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _triton_lrs_csr_embed_add_kernel(
    IDS_ptr, ROWPTR_ptr, COLIDX_ptr, VALS_ptr, OUT_ptr,
    N_tok, V_rows, D_dim,
    BLOCK_E: tl.constexpr,
):
    """Resident 1-launch CSR sparse embedding correction: OUT[m, col] += val via tl.atomic_add.

    Grid: (N_tok,), num_warps=1. Using tl.atomic_add preserves exact summation even if a caller
    passes duplicate columns in a CSR row, matching LM-head semantics with 0 register spills.
    """
    pid_m = tl.program_id(0)
    if pid_m >= N_tok:
        return
    row_id = tl.load(IDS_ptr + pid_m).to(tl.int64)
    if row_id < 0 or row_id >= V_rows:
        return
    r_start = tl.load(ROWPTR_ptr + row_id).to(tl.int64)
    r_end = tl.load(ROWPTR_ptr + row_id + 1).to(tl.int64)
    e_offs = tl.arange(0, BLOCK_E)
    out_base = pid_m * D_dim

    pos = r_start
    while pos < r_end:
        idx = pos + e_offs
        em = idx < r_end
        cols = tl.load(COLIDX_ptr + idx, mask=em, other=0).to(tl.int64)
        col_ok = em & (cols >= 0) & (cols < D_dim)
        safe_cols = tl.where(col_ok, cols, 0)
        vals = tl.load(VALS_ptr + idx, mask=col_ok, other=0.0).to(tl.float32)
        tl.atomic_add(OUT_ptr + out_base + safe_cols, vals, mask=col_ok)
        pos += BLOCK_E


@triton.jit
def _triton_lrs_csr_lmhead_add_kernel(
    HT_ptr, ROWPTR_ptr, COLIDX_ptr, VALS_ptr, LOGITS_ptr,
    M_tok, V_tile, D_dim, V_row_offset,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Resident 1-launch coalesced CSR sparse LM-head add using H_T [D_dim, M_tok] layout.

    Grid: (V_tile, cdiv(M_tok, BLOCK_M)). Reads contiguous 128-token slices HT[col, m:m+BLOCK_M]
    (coalesced 256B L2 vector loads, eliminating uncoalesced stride-D gather stalls!).
    """
    pid_v = tl.program_id(0)
    pid_m = tl.program_id(1)
    if pid_v >= V_tile:
        return

    v_global = pid_v + V_row_offset
    r_start = tl.load(ROWPTR_ptr + v_global).to(tl.int64)
    r_end = tl.load(ROWPTR_ptr + v_global + 1).to(tl.int64)
    if r_start >= r_end:
        return

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M_tok
    e_offs = tl.arange(0, BLOCK_E)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    pos = r_start
    while pos < r_end:
        idx = pos + e_offs
        em = idx < r_end
        cols = tl.load(COLIDX_ptr + idx, mask=em, other=0).to(tl.int64)
        col_ok = em & (cols >= 0) & (cols < D_dim)
        safe_cols = tl.where(col_ok, cols, 0)
        vals = tl.load(VALS_ptr + idx, mask=col_ok, other=0.0).to(tl.float32)
        ht_tile = tl.load(
            HT_ptr + safe_cols[:, None] * M_tok + m_offs[None, :],
            mask=col_ok[:, None] & m_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(ht_tile * vals[:, None], axis=0)
        pos += BLOCK_E

    l_ptrs = LOGITS_ptr + m_offs * V_tile + pid_v
    cur = tl.load(l_ptrs, mask=m_mask, other=0.0).to(tl.float32)
    tl.store(l_ptrs, cur + acc, mask=m_mask)
'''


def _load_triton_lrs_module_v80(src: str = TRITON_LRS_KERNEL_SRC) -> Any | None:
    """Compile/load content-hashed Triton LRS module on real CUDA; returns ``None`` if unavailable."""
    if _is_fake_mode_active():
        return None
    src_hash = hashlib.sha256(src.encode()).hexdigest()[:16]
    if src_hash in _TRITON_LRS_MOD_CACHE:
        return _TRITON_LRS_MOD_CACHE[src_hash]
    try:
        import triton  # noqa: F401
    except ImportError:
        return None
    cache_dir = Path(tempfile.gettempdir()) / "chord_v80_triton"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"lrs_vocab_{src_hash}.py"
    if not mod_path.is_file():
        tmp_path = cache_dir / f"lrs_vocab_{src_hash}.{os.getpid()}.tmp"
        tmp_path.write_text(src, encoding="utf-8")
        os.replace(tmp_path, mod_path)
    spec = importlib.util.spec_from_file_location(f"chord_v80_lrs_{src_hash}", str(mod_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_LRS_MOD_CACHE[src_hash] = mod
    return mod


def can_use_triton_lrs_v80(t: Tensor) -> bool:
    """Return True iff real CUDA BF16/FP16/FP32 execution with Triton is active (never FakeTensor/FP64)."""
    if _is_fake_mode_active() or (not t.is_cuda) or (t.dtype not in (torch.bfloat16, torch.float16, torch.float32)):
        return False
    return _load_triton_lrs_module_v80() is not None


def _validate_csr_buffers_v80(
    row_ptr: Tensor,
    col_idx: Tensor,
    vals: Tensor,
    *,
    expected_dt: torch.dtype,
    expected_dev: torch.device,
    min_row_ptr_len: int,
    d_dim: int | None = None,
    exact_row_ptr_len: int | None = None,
    check_monotonic: bool = True,
) -> None:
    if row_ptr.ndim != 1 or col_idx.ndim != 1 or vals.ndim != 1:
        raise ValueError("row_ptr, col_idx, and vals must all be 1D tensors")
    if row_ptr.dtype not in _VALID_RP_DTYPES or col_idx.dtype not in _VALID_CI_DTYPES:
        raise ValueError(f"Invalid CSR index dtypes: row_ptr={row_ptr.dtype}, col_idx={col_idx.dtype}")
    if exact_row_ptr_len is not None and int(row_ptr.size(0)) != exact_row_ptr_len:
        raise ValueError(f"row_ptr length {int(row_ptr.size(0))} != {exact_row_ptr_len}")
    if int(row_ptr.size(0)) < min_row_ptr_len:
        raise ValueError(f"row_ptr length {int(row_ptr.size(0))} < {min_row_ptr_len}")
    k_nnz = int(vals.size(0))
    if int(col_idx.size(0)) != k_nnz:
        raise ValueError(f"col_idx length {int(col_idx.size(0))} != vals length {k_nnz}")
    if vals.dtype != expected_dt:
        raise ValueError(f"vals dtype {vals.dtype} != {expected_dt}")
    if row_ptr.device != expected_dev or col_idx.device != expected_dev or vals.device != expected_dev:
        raise ValueError("CSR buffers must reside on the same device as factor tensors")
    if check_monotonic and not _is_fake_mode_active() and row_ptr.device.type != "meta":
        rp64 = row_ptr.to(torch.int64)
        ok_mono = (rp64[0] >= 0) & (rp64[-1] <= k_nnz) & (rp64[1:] >= rp64[:-1]).all()
        if not bool(ok_mono.item()):
            raise ValueError("Malformed CSR row_ptr: must satisfy 0 <= rp[0] <= ... <= rp[-1] <= k_nnz")
        if d_dim is not None and k_nnz > 0:
            ci64 = col_idx.to(torch.int64)
            if not bool(((ci64 >= 0) & (ci64 < int(d_dim))).all().item()):
                raise ValueError(f"Malformed CSR col_idx: entries must lie in [0, {int(d_dim)})")


def triton_lrs_embed_lookup_v80(
    row_ids: Tensor,      # [N_tok] int64 contiguous (in [0, V_rows))
    u_mat: Tensor,        # [V_rows, R] BF16/FP16/FP32 contiguous
    vt_mat: Tensor,       # [R, D] same dtype contiguous
    row_ptr: Tensor,      # [V_rows + 1] int32/int64 contiguous
    col_idx: Tensor,      # [k_nnz] uint16/int32/int64 contiguous
    vals: Tensor,         # [k_nnz] same dtype contiguous
    *,
    use_cuda_graph: bool = True,
    validate_csr: bool = True,
    triton_mod: Any | None = None,
) -> Tensor:
    """1-replay zero-copy-const CUDA Graph Tensor-Core ``U[ids] @ V^T + S_csr[ids]`` lookup (`VAS03`)."""
    mod = _load_triton_lrs_module_v80() if triton_mod is None else triton_mod
    if mod is None:
        raise RuntimeError("Triton LRS kernel module is unavailable on this runtime")
    if row_ids.ndim != 1 or u_mat.ndim != 2 or vt_mat.ndim != 2:
        raise ValueError("Expected 1D row_ids and 2D u_mat/vt_mat")
    if row_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"row_ids must be int32/int64, got {row_ids.dtype}")
    n_tok = int(row_ids.size(0))
    v_rows, r_dim = int(u_mat.size(0)), int(u_mat.size(1))
    d_dim = int(vt_mat.size(1))
    dev = u_mat.device
    dt = u_mat.dtype
    if (
        int(vt_mat.size(0)) != r_dim
        or vt_mat.dtype != dt
        or dt not in (torch.bfloat16, torch.float16, torch.float32)
        or row_ids.device != dev
        or vt_mat.device != dev
    ):
        raise ValueError("Shape, dtype, or device mismatch in triton_lrs_embed_lookup_v80")
    _validate_csr_buffers_v80(
        row_ptr, col_idx, vals,
        expected_dt=dt, expected_dev=dev, min_row_ptr_len=v_rows + 1, d_dim=d_dim, exact_row_ptr_len=v_rows + 1,
        check_monotonic=validate_csr,
    )
    if n_tok == 0:
        return torch.empty((0, d_dim), device=dev, dtype=dt)

    ids_c = row_ids.to(dtype=torch.int64).contiguous()
    u_c = u_mat.contiguous()
    vt_c = vt_mat.contiguous()
    rp_c = row_ptr.contiguous()
    ci_c = col_idx.contiguous()
    va_c = vals.contiguous()
    k_nnz = int(va_c.size(0))
    bm, bn, bk = 64, 64, 32

    def _run(_ids: Tensor, _u: Tensor, _vt: Tensor, _rp: Tensor, _ci: Tensor, _va: Tensor) -> tuple[Tensor]:
        out_f32 = torch.empty((n_tok, d_dim), device=dev, dtype=torch.float32)
        grid_tc = ((n_tok + bm - 1) // bm, (d_dim + bn - 1) // bn)
        mod._triton_lrs_embed_tc_kernel[grid_tc](
            _ids, _u, _vt, out_f32, n_tok, v_rows, r_dim, d_dim,
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=4,
        )
        if k_nnz > 0:
            mod._triton_lrs_csr_embed_add_kernel[(n_tok,)](
                _ids, _rp, _ci, _va, out_f32, n_tok, v_rows, d_dim, BLOCK_E=32, num_warps=1,
            )
        return (out_f32.to(dtype=dt),)

    g_key = ("lrs_embed", str(dev), str(dt), n_tok, v_rows, r_dim, d_dim, k_nnz)
    (out_t,) = _GLOBAL_LRS_GRAPH_CACHE.run_or_capture(
        g_key, (ids_c,), (u_c, vt_c, rp_c, ci_c, va_c), _run, enable_graph=use_cuda_graph and (triton_mod is None)
    )
    return out_t


def triton_lrs_lmhead_tile_v80(
    h_in: Tensor,         # [M_tok, D] BF16/FP16/FP32 (or pre-transposed h_t passed via h_t_cache)
    z_proj: Tensor,       # [M_tok, R] = h_in @ V contiguous
    u_tile: Tensor,       # [V_tile, R] same dtype contiguous
    row_ptr: Tensor,      # [V_total + 1] int32/int64 contiguous
    col_idx: Tensor,      # [k_nnz] uint16/int32/int64 contiguous
    vals: Tensor,         # [k_nnz] same dtype contiguous
    *,
    v_row_offset: int = 0,
    h_t_cache: Tensor | None = None,
    use_cuda_graph: bool = True,
    validate_csr: bool = True,
    triton_mod: Any | None = None,
) -> Tensor:
    """1-replay zero-copy-const CUDA Graph Tensor-Core ``Z @ U_tile^T + H @ S_tile^T`` LM-head tile (`VAS03`)."""
    mod = _load_triton_lrs_module_v80() if triton_mod is None else triton_mod
    if mod is None:
        raise RuntimeError("Triton LRS kernel module is unavailable on this runtime")
    if h_in.ndim != 2 or z_proj.ndim != 2 or u_tile.ndim != 2:
        raise ValueError("Expected 2D h_in, z_proj, u_tile tensors")
    m_tok, d_dim = int(h_in.size(0)), int(h_in.size(1))
    r_dim = int(z_proj.size(1))
    v_tile = int(u_tile.size(0))
    dev = h_in.device
    dt = h_in.dtype
    v_off = int(v_row_offset)
    if (
        v_off < 0
        or int(z_proj.size(0)) != m_tok
        or int(u_tile.size(1)) != r_dim
        or z_proj.dtype != dt
        or u_tile.dtype != dt
        or dt not in (torch.bfloat16, torch.float16, torch.float32)
        or z_proj.device != dev
        or u_tile.device != dev
    ):
        raise ValueError("Shape, offset, dtype, or device mismatch in triton_lrs_lmhead_tile_v80")
    _validate_csr_buffers_v80(
        row_ptr, col_idx, vals,
        expected_dt=dt, expected_dev=dev, min_row_ptr_len=v_off + v_tile + 1, d_dim=d_dim,
        check_monotonic=validate_csr,
    )
    if m_tok == 0 or v_tile == 0:
        return torch.empty((m_tok, v_tile), device=dev, dtype=torch.float32)

    if h_t_cache is not None:
        if tuple(h_t_cache.shape) != (d_dim, m_tok) or h_t_cache.dtype != dt or h_t_cache.device != dev:
            raise ValueError("h_t_cache must have shape [D, M] matching h_in dtype and device")
        ht_c = h_t_cache.contiguous()
    else:
        ht_c = h_in.t().contiguous()
    z_c = z_proj.contiguous()
    ut_c = u_tile.contiguous()
    rp_c = row_ptr.contiguous()
    ci_c = col_idx.contiguous()
    va_c = vals.contiguous()
    k_nnz = int(va_c.size(0))
    bm = 128

    def _run(_ht: Tensor, _z: Tensor, _ut: Tensor, _rp: Tensor, _ci: Tensor, _va: Tensor) -> tuple[Tensor]:
        logits = torch.matmul(_z, _ut.t()).to(dtype=torch.float32).contiguous()
        if k_nnz > 0:
            grid_sp = (v_tile, (m_tok + bm - 1) // bm)
            mod._triton_lrs_csr_lmhead_add_kernel[grid_sp](
                _ht, _rp, _ci, _va, logits, m_tok, v_tile, d_dim, v_off,
                BLOCK_M=bm, BLOCK_E=8, num_warps=4,
            )
        return (logits,)

    g_key = ("lrs_lmhead", str(dev), str(dt), m_tok, v_tile, r_dim, d_dim, v_off, k_nnz)
    (out_l,) = _GLOBAL_LRS_GRAPH_CACHE.run_or_capture(
        g_key, (ht_c, z_c), (ut_c, rp_c, ci_c, va_c), _run, enable_graph=use_cuda_graph and (triton_mod is None)
    )
    return out_l
