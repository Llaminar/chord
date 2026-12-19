# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 — Optimal Out-of-Core RAM/SSD-to-GPU Streaming Transpiler.

Implements the complete Astra 6.3 / Lean 4 (``Chord/OutOfCoreStreamingTranspilerV80.lean``,
``OOC01``–``OOC55``) optimal 3-tier ``SSD -> pinned host RAM -> double-buffered 3-stream GPU``
out-of-core zero-backpropagation transpiler for models exceeding available VRAM and/or host RAM:

  1. **Exact 3-Tier Memory Hierarchy, I/O Cut, & Six-Model Single-L4 Hardware Ledger
     (``OOC01``–``OOC22``, ``OOC35``–``OOC46``, ``OOC53``–``OOC55``):**
     Exact integer accounting for ``arena(slots, i, o, live, work, overhead)``, 4 KiB ``pageSlot``,
     cache-aware ``reads(W, k, C) = W + k * max(0, W - C)``, activation-spill vs token-group
     re-streaming crossover ``2 L A_spill < k W``, exact 3-machine & 5-machine flow-shop
     schedules (including the ``(1,10,10)+(1,1,1) = 22 > 13`` non-uniform counterexample and
     double-buffered slot non-overlap), full-duplex & shared-bus operational intensity criteria,
     and byte-for-byte parity with all six L4 hardware models (``Qwen2.5-14B``, ``32B``, ``72B``,
     ``NemoChonk-Nano-95B``, ``Qwen3.8-Flash-Next-180B``, and ``DeepSeek-v4.1-748B``).
  2. **Zero-Dependency Lazy ``safetensors`` Shard Reader & Writer (``preadv``/``pwritev``):**
     NEVER calls ``safetensors.torch.load_file`` or ``AutoModelForCausalLM.from_pretrained`` on
     the full model! Strictly validates headers (unique keys, no NaN/Inf, exact contiguous offsets,
     zero gaps/overlaps/unindexed trailing bytes, path traversal guard), streams exact 1D/2D/3D
     rectangular & strided-column slices directly into preallocated pinned host staging views via
     looping ``os.preadv`` (short-read safe), provides a strictly byte-capped host weight cache
     realizing ``reads(W, k, C)``, and streams compiled Chord shards directly to SSD via looping
     ``os.pwritev`` with 1x direct planned offsets.
  3. **``TileBudgetPlannerV80`` & ``DoubleBufferedGPUStreamerV80`` (3 CUDA Streams + Events):**
     Selects the globally minimum-makespan feasible ``(m, f_tile, e_tile, c_v, slots)`` under
     exact ``(vram_cap, ram_cap)`` via pure-device 5-machine pipeline scoring; manages ``slots``
     independent input/output pinned host & GPU arenas with 3 CUDA streams (``H2D``, ``Compute``,
     ``D2H``) and per-slot CUDA events (zero ``cudaDeviceSynchronize`` in hot loops).
  4. **100% Pure-GPU Low-Memory Exact Solvers (``#666`` Hard Rule, ``O(1)`` VRAM in ``L, E, V``):**
     Equilibrated Cholesky SPD solver, exact tiled Dual Ridge (``OOC48``) & Woodbury OBS diagonal
     (``OOC51``) in ``O(N_cal^2)`` VRAM (never forming ``f x f``), exact Block-Schur compensation
     (``OOC52``), scale-normalized Brent–Luk cyclic Jacobi symmetric eigensolver (zero
     ``svd``/``qr``/``eigh``/``solve``), strictly tiled ``< T`` causal GQA with ``doc_ids`` &
     future-``NaN`` isolation, pure-GPU ``argsort`` MoE expert-tile streaming (``OOC25``), vocab
     row-tile streaming (``c_v < V``, zero ``[M, V]`` allocations!) + shift-invariant FP64 4-pass
     ``OOC29`` teacher-vs-monolithic-vs-streamed KLD perturbation sandwich, pure-GPU global Bellman
     DP FFN width allocator, exact centered diagonal vocabulary Fisher (avoiding the 3.52 PB
     dense Fisher trap, ``OOC42``), and streamed damped diagonal Fisher-Newton terminal RMSNorm
     gain with deployed-head atomic rollback.
  5. **1-Pass Causal & 2-Pass Globally Coupled Schedules + Production ``--hf-model`` CLI:**
     Verified by an explicitly labeled synthetic ``--self-test`` (exact out-of-core vs monolithic
     equivalence ``max_weight_diff < 1e-5``, ``kld_diff < 1e-6``, ``OOC29`` sandwich, 1-pass &
     2-pass, MoE, vocab tiling, SSD activation spill, hardened ``FakeTensorMode(device="cuda")``
     ``0``-trap audit) and a real-checkpoint ``--hf-model`` CLI ready for live Colab L4 runs on
     ``Qwen/Qwen2.5-14B`` and ``Qwen/Qwen2.5-32B``.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor

_THIS_FILE = Path(__file__).resolve()
_V70_DIR = _THIS_FILE.parent
_REPO_ROOT = _THIS_FILE.parents[2]
_LEAN_COMPANION_FILE = _REPO_ROOT / "Chord" / "OutOfCoreStreamingTranspilerV80.lean"

if __package__:
    from . import eval_suite_v73 as eval73  # noqa: E402
else:
    for _p in (str(_REPO_ROOT), str(_V70_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import eval_suite_v73 as eval73  # noqa: E402


# ============================================================================
# SECTION 1: Canonical Constants, Strict Validators & Exact Lean OOC01-OOC55 Math
# ============================================================================

SCHEMA_VERSION_V80: str = "chord.v8_0.streaming_ooc_transpiler.v1"

GIB: int = 1 << 30
MIB: int = 1 << 20
KIB: int = 1 << 10
PAGE_ALIGN_BYTES: int = 4096

# Exact hardware capacities from Lean OOC35 (Single Colab L4: 22.5 GiB VRAM / 53 GiB RAM / 235 GiB SSD)
L4_GPU_CAP_BYTES: int = 24_159_191_040
COLAB_RAM_CAP_BYTES: int = 56_908_316_672
COLAB_DISK_CAP_BYTES: int = 252_329_328_640

HOST_OS_OVERHEAD_BYTES: int = 1 * GIB
CUDA_RUNTIME_OVERHEAD_BYTES: int = 2 * GIB
GPU_SOLVER_BASE_BYTES: int = 4 * GIB
L4_BF16_TFLOPS: float = 121.0

DEFAULT_MAX_HEADER_BYTES: int = 100 * MIB
SAFETENSORS_DTYPE_INFO: dict[str, tuple[torch.dtype | None, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
    "I64": (torch.int64, 8),
    "I32": (torch.int32, 4),
    "I16": (torch.int16, 2),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "BOOL": (torch.bool, 1),
}
TORCH_TO_SAFETENSORS_DTYPE: dict[torch.dtype, str] = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.float64: "F64",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}
FLOAT_SAFETENSORS_DTYPES: frozenset[str] = frozenset({"BF16", "F16", "F32", "F64"})


def _validate_int(
    val: Any, name: str, *, min_val: int = 0, max_val: int | None = None
) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be int >= {min_val} (not bool/float), got {val!r}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val!r}")
    return int(val)


def _validate_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be bool, got {val!r}")
    return val


def _validate_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be finite float, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and not (f > min_val):
            raise ValueError(f"{name} must be > {min_val}, got {f!r}")
        if (not strict_min) and not (f >= min_val):
            raise ValueError(f"{name} must be >= {min_val}, got {f!r}")
    if max_val is not None and not (f <= max_val):
        raise ValueError(f"{name} must be <= {max_val}, got {f!r}")
    return f


def _validate_str(val: Any, name: str, *, non_empty: bool = True) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{name} must be str, got {val!r}")
    if non_empty and not val:
        raise ValueError(f"{name} must be non-empty str")
    return val


def _is_fake_mode_active() -> bool:
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

        return any(isinstance(m, FakeTensorMode) for m in _get_current_dispatch_mode_stack())
    except Exception:
        return False


def _select_compute_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    key = dtype_name.strip().lower()
    if key == "auto":
        if device.type == "cuda" and torch.cuda.is_available():
            major = torch.cuda.get_device_capability(device)[0]
            bf16_native = major >= 8 and torch.cuda.is_bf16_supported()
            return torch.bfloat16 if bf16_native else torch.float16
        return torch.float32
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp64": torch.float64,
        "float64": torch.float64,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {dtype_name!r}; expected one of auto/bf16/fp16/fp32/fp64")
    return mapping[key]


def page_align_bytes(n_bytes: int, align: int = PAGE_ALIGN_BYTES) -> int:
    n = _validate_int(n_bytes, "n_bytes", min_val=0)
    a = _validate_int(align, "align", min_val=1)
    return ((n + a - 1) // a) * a


def frame_bytes(n_cal: int, d: int, rails: int = 1, act_elem_bytes: int = 2) -> int:
    """Exact BF16/configurable activation frame size: act_elem_bytes * N_cal * d * rails."""
    return (
        _validate_int(act_elem_bytes, "act_elem_bytes", min_val=1)
        * _validate_int(n_cal, "n_cal", min_val=1)
        * _validate_int(d, "d", min_val=1)
        * _validate_int(rails, "rails", min_val=1)
    )


def arena_bytes(
    slots: int,
    in_slot_bytes: int,
    out_slot_bytes: int,
    live_bytes: int,
    work_bytes: int,
    overhead_bytes: int,
) -> int:
    """Exact Lean OOC12 independent input/output slot arena reservation formula."""
    return (
        _validate_int(slots, "slots", min_val=1)
        * (
            _validate_int(in_slot_bytes, "in_slot_bytes", min_val=0)
            + _validate_int(out_slot_bytes, "out_slot_bytes", min_val=0)
        )
        + _validate_int(live_bytes, "live_bytes", min_val=0)
        + _validate_int(work_bytes, "work_bytes", min_val=0)
        + _validate_int(overhead_bytes, "overhead_bytes", min_val=0)
    )


def cache_aware_reads(w_in_bytes: int, extra_passes: int, cache_cap_bytes: int) -> int:
    """Exact Lean OOC03-OOC05/OOC44 compulsory SSD read volume: W + k * max(0, W - C)."""
    w = _validate_int(w_in_bytes, "w_in_bytes", min_val=0)
    k = _validate_int(extra_passes, "extra_passes", min_val=0)
    c = _validate_int(cache_cap_bytes, "cache_cap_bytes", min_val=0)
    return w + k * max(0, w - c)


def spill_beats_re_stream(
    num_layers: int,
    a_spill_bytes: int,
    extra_groups: int,
    w_in_bytes: int,
    *,
    aux_spill_bytes: int = 0,
    aux_replay_bytes: int = 0,
) -> bool:
    """Exact Lean OOC10-OOC11 iff crossover: 2 * L * A_spill + aux_spill < k * W_in + aux_replay."""
    lhs = (
        2
        * _validate_int(num_layers, "num_layers", min_val=1)
        * _validate_int(a_spill_bytes, "a_spill_bytes", min_val=0)
        + _validate_int(aux_spill_bytes, "aux_spill_bytes", min_val=0)
    )
    rhs = (
        _validate_int(extra_groups, "extra_groups", min_val=0)
        * _validate_int(w_in_bytes, "w_in_bytes", min_val=0)
        + _validate_int(aux_replay_bytes, "aux_replay_bytes", min_val=0)
    )
    return lhs < rhs


def dense_fisher_bytes(n_cal: int, d: int, elem_bytes: int = 8) -> int:
    """Exact Lean OOC42 dense token-coupled terminal Fisher size: elem_bytes * (N_cal * d)^2."""
    n = _validate_int(n_cal, "n_cal", min_val=1)
    dim = _validate_int(d, "d", min_val=1)
    eb = _validate_int(elem_bytes, "elem_bytes", min_val=1)
    return eb * (n * dim) * (n * dim)


def zero_stall_full_duplex_ok(
    w_in_bytes: int,
    w_out_bytes: int,
    flops: int,
    b_in_bps: int,
    b_out_bps: int,
    c_gpu_fps: int,
) -> bool:
    """Exact Lean OOC22 full-duplex zero-stall operational intensity iff."""
    wi = _validate_int(w_in_bytes, "w_in_bytes", min_val=0)
    wo = _validate_int(w_out_bytes, "w_out_bytes", min_val=0)
    fl = _validate_int(flops, "flops", min_val=0)
    bi = _validate_int(b_in_bps, "b_in_bps", min_val=1)
    bo = _validate_int(b_out_bps, "b_out_bps", min_val=1)
    cg = _validate_int(c_gpu_fps, "c_gpu_fps", min_val=1)
    return (wi * cg <= fl * bi) and (wo * cg <= fl * bo)


def zero_stall_shared_bus_ok(
    w_in_bytes: int,
    w_out_bytes: int,
    flops: int,
    b_bus_bps: int,
    c_gpu_fps: int,
) -> bool:
    """Exact Lean OOC55 shared/half-duplex bus zero-stall operational intensity iff."""
    wi = _validate_int(w_in_bytes, "w_in_bytes", min_val=0)
    wo = _validate_int(w_out_bytes, "w_out_bytes", min_val=0)
    fl = _validate_int(flops, "flops", min_val=0)
    bb = _validate_int(b_bus_bps, "b_bus_bps", min_val=1)
    cg = _validate_int(c_gpu_fps, "c_gpu_fps", min_val=1)
    return (wi + wo) * cg <= fl * bb


def three_machine_schedule_exact(
    tiles: Sequence[tuple[int, int, int]],
) -> tuple[int, int, int]:
    """Exact Lean OOC14-OOC19 greedy 3-machine (H2D, Compute, D2H) flow-shop recurrence."""
    if len(tiles) == 0:
        return (0, 0, 0)
    x = 0
    y = 0
    z = 0
    for idx, triple in enumerate(tiles):
        if len(triple) != 3:
            raise ValueError(f"tiles[{idx}] must be 3-tuple, got {triple!r}")
        a = _validate_int(triple[0], f"tiles[{idx}][0]", min_val=0)
        b = _validate_int(triple[1], f"tiles[{idx}][1]", min_val=0)
        c = _validate_int(triple[2], f"tiles[{idx}][2]", min_val=0)
        x = x + a
        y = max(x, y) + b
        z = max(y, z) + c
    return (x, y, z)


def verify_double_buffered_non_overlap_ooc46(a: int, b: int, c: int, n_tiles: int) -> bool:
    """Verify Lean OOC46 5-inequality non-overlap certificate for 2-slot double buffering."""
    a_v = _validate_int(a, "a", min_val=0)
    b_v = _validate_int(b, "b", min_val=0)
    c_v = _validate_int(c, "c", min_val=0)
    n_v = _validate_int(n_tiles, "n_tiles", min_val=1)
    m = max(a_v, b_v, c_v)
    for i in range(n_v):
        h2d_s, h2d_e = i * m, i * m + a_v
        cmp_s, cmp_e = i * m + a_v, i * m + a_v + b_v
        d2h_s, d2h_e = i * m + a_v + b_v, i * m + a_v + b_v + c_v
        if i + 1 < n_v:
            if h2d_e > (i + 1) * m:
                return False
            if cmp_e > (i + 1) * m + a_v:
                return False
            if d2h_e > (i + 1) * m + a_v + b_v:
                return False
        if i + 2 < n_v:
            # Input slot i%2 released after Compute(i) <= H2D start of tile i+2
            if cmp_e > (i + 2) * m:
                return False
            # Output slot i%2 released after D2H(i) <= Compute start of tile i+2
            if d2h_e > (i + 2) * m + a_v:
                return False
        if h2d_s > h2d_e or cmp_s > cmp_e or d2h_s > d2h_e:
            return False
    return True


def five_machine_schedule_exact(
    tiles: Sequence[tuple[float, float, float, float, float]],
    *,
    slots: int = 2,
) -> float:
    """Exact 5-machine (SSD_read, H2D, GPU_compute, D2H, SSD_write) makespan with slot backpressure."""
    s_cnt = _validate_int(slots, "slots", min_val=1, max_val=2)
    if len(tiles) == 0:
        return 0.0
    prev = [0.0, 0.0, 0.0, 0.0, 0.0]
    h2d_hist: list[float] = []
    gpu_hist: list[float] = []
    d2h_hist: list[float] = []
    ssdw_hist: list[float] = []
    for idx, t in enumerate(tiles):
        if len(t) != 5:
            raise ValueError(f"tiles[{idx}] must have 5 stage durations")
        d0, d1, d2, d3, d4 = (_validate_float(v, f"tiles[{idx}][{j}]", min_val=0.0) for j, v in enumerate(t))
        back_h2d = h2d_hist[idx - s_cnt] if idx >= s_cnt else 0.0
        back_gpu = gpu_hist[idx - s_cnt] if idx >= s_cnt else 0.0
        back_d2h = d2h_hist[idx - s_cnt] if idx >= s_cnt else 0.0
        back_ssdw = ssdw_hist[idx - s_cnt] if idx >= s_cnt else 0.0

        e0 = max(prev[0], back_h2d) + d0
        e1 = max(e0, prev[1], back_gpu) + d1
        e2 = max(e1, prev[2], back_d2h) + d2
        e3 = max(e2, prev[3], back_ssdw) + d3
        e4 = max(e3, prev[4]) + d4

        prev = [e0, e1, e2, e3, e4]
        h2d_hist.append(e1)
        gpu_hist.append(e2)
        d2h_hist.append(e3)
        ssdw_hist.append(e4)
    return prev[4]


def score_five_machine_pipeline_device_v80(
    stage_times: Tensor,
    *,
    slots: int = 2,
    return_ok: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Pure-device batched 5-machine pipeline makespan scorer (ZERO host syncs, #666 pure).

    Rejects nonfinite or negative stage durations fail-closed (returning ``NaN`` makespan and
    ``ok=False`` when ``return_ok=True``).
    """
    s_cnt = _validate_int(slots, "slots", min_val=1, max_val=2)
    if stage_times.ndim != 3 or stage_times.shape[2] != 5:
        raise ValueError(f"stage_times must have shape [P, K, 5], got {tuple(stage_times.shape)}")
    st = stage_times.to(dtype=torch.float64)
    p_cnt, k_cnt, _ = st.shape
    dev = st.device
    valid_row = (torch.isfinite(st) & (st >= 0.0)).all(dim=(1, 2))
    st_safe = torch.where(valid_row.view(p_cnt, 1, 1), st, torch.zeros_like(st))
    zero_p = torch.zeros((p_cnt,), dtype=torch.float64, device=dev)
    if k_cnt == 0:
        out_empty = torch.where(valid_row, zero_p, torch.full_like(zero_p, float("nan")))
        return (out_empty, valid_row.all()) if return_ok else out_empty
    p0 = zero_p
    p1 = zero_p
    p2 = zero_p
    p3 = zero_p
    p4 = zero_p
    h1: list[Tensor] = [zero_p for _ in range(s_cnt)]
    h2: list[Tensor] = [zero_p for _ in range(s_cnt)]
    h3: list[Tensor] = [zero_p for _ in range(s_cnt)]
    h4: list[Tensor] = [zero_p for _ in range(s_cnt)]
    for t in range(k_cnt):
        slot_idx = t % s_cnt
        d0 = st_safe[:, t, 0]
        d1 = st_safe[:, t, 1]
        d2 = st_safe[:, t, 2]
        d3 = st_safe[:, t, 3]
        d4 = st_safe[:, t, 4]

        e0 = torch.maximum(p0, h1[slot_idx]) + d0
        e1 = torch.maximum(torch.maximum(e0, p1), h2[slot_idx]) + d1
        e2 = torch.maximum(torch.maximum(e1, p2), h3[slot_idx]) + d2
        e3 = torch.maximum(torch.maximum(e2, p3), h4[slot_idx]) + d3
        e4 = torch.maximum(e3, p4) + d4

        p0, p1, p2, p3, p4 = e0, e1, e2, e3, e4
        h1[slot_idx] = e1
        h2[slot_idx] = e2
        h3[slot_idx] = e3
        h4[slot_idx] = e4
    out = torch.where(valid_row, p4, torch.full_like(p4, float("nan")))
    return (out, valid_row.all()) if return_ok else out


@dataclass(frozen=True)
class HardwareLedgerEntryV80:
    model_name: str
    lean_theorem: str
    exact_params: int
    bf16_w_in_bytes: int
    hidden_dim: int
    rails: int
    slot_p_bytes: int
    peak_gpu_bytes: int
    pinned_ram_bytes: int
    host_res_bytes: int
    host_cache_cap_bytes: int
    two_pass_ssd_reads_bytes: int
    ssd_read_multiplier: float
    fits_l4_vram: bool
    fits_colab_ram: bool
    fits_colab_235gib_raw: bool


def canonical_six_model_l4_ledger_v80() -> list[HardwareLedgerEntryV80]:
    """Exact byte-for-byte companion to Lean OOC35-OOC41 single-L4 hardware ledger."""
    specs: tuple[tuple[str, str, int, int, int, int], ...] = (
        ("Qwen2.5-14B", "OOC36", 14_770_033_664, 5120, 1, 125_865_984),
        ("Qwen2.5-32B", "OOC37", 32_763_876_352, 5120, 1, 125_865_984),
        ("Qwen2.5-72B", "OOC38", 72_706_203_648, 8192, 1, 302_043_136),
        ("NemoChonk-Nano-95B", "OOC39", 95_192_439_007, 3072, 3, 123_412_480),
        ("Qwen3.8-Flash-Next-180B", "OOC40", 179_999_981_424, 2560, 4, 115_920_896),
        ("DeepSeek-v4.1-748B", "OOC41", 748_000_000_000, 5120, 1, 134_217_728),
    )
    entries: list[HardwareLedgerEntryV80] = []
    for name, thm, params, d, rails, p in specs:
        w_in = 2 * params
        fr = frame_bytes(4096, d, rails, act_elem_bytes=2)
        pinned = arena_bytes(2, p, p, 2 * fr, 0, 0)
        vram = arena_bytes(2, p, p, 4 * fr, 96 * d * d + GPU_SOLVER_BASE_BYTES, CUDA_RUNTIME_OVERHEAD_BYTES)
        host_res = pinned + HOST_OS_OVERHEAD_BYTES
        cache_cap = max(0, COLAB_RAM_CAP_BYTES - host_res)
        two_pass_reads = cache_aware_reads(w_in, 1, cache_cap)
        entries.append(
            HardwareLedgerEntryV80(
                model_name=name,
                lean_theorem=thm,
                exact_params=params,
                bf16_w_in_bytes=w_in,
                hidden_dim=d,
                rails=rails,
                slot_p_bytes=p,
                peak_gpu_bytes=vram,
                pinned_ram_bytes=pinned,
                host_res_bytes=host_res,
                host_cache_cap_bytes=cache_cap,
                two_pass_ssd_reads_bytes=two_pass_reads,
                ssd_read_multiplier=two_pass_reads / float(w_in),
                fits_l4_vram=(vram <= L4_GPU_CAP_BYTES),
                fits_colab_ram=(host_res <= COLAB_RAM_CAP_BYTES),
                fits_colab_235gib_raw=(w_in <= COLAB_DISK_CAP_BYTES),
            )
        )
    return entries


# ============================================================================
# SECTION 2: Zero-Dependency Lazy Safetensors Reader & Writer (preadv/pwritev)
# ============================================================================


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key in safetensors metadata/header: {k!r}")
        out[k] = v
    return out


def _reject_json_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")


def _pread_exact(
    fd: int,
    n_bytes: int,
    offset: int,
    pread_fn: Callable[[int, int, int], bytes] = os.pread,
) -> bytes:
    if n_bytes == 0:
        return b""
    chunks: list[bytes] = []
    remaining = n_bytes
    cur_off = offset
    while remaining > 0:
        chunk = pread_fn(fd, remaining, cur_off)
        if not chunk:
            raise EOFError(
                f"Unexpected EOF during pread at offset={cur_off}, remaining={remaining}"
            )
        chunks.append(chunk)
        n = len(chunk)
        remaining -= n
        cur_off += n
    return b"".join(chunks) if len(chunks) > 1 else chunks[0]


def _preadv_exact(
    fd: int,
    buffers: Sequence[memoryview],
    offset: int,
    preadv_fn: Callable[[int, Sequence[Any], int], int] = os.preadv,
    call_counter: list[int] | None = None,
) -> int:
    """Looping POSIX preadv handling arbitrary short reads and counting actual syscalls (B05)."""
    active: list[memoryview] = [mv for mv in buffers if len(mv) > 0]
    total_expected = sum(len(mv) for mv in active)
    if total_expected == 0:
        return 0
    cur_off = offset
    total_read = 0
    idx = 0
    cur_pos = 0
    while idx < len(active):
        iovs: list[memoryview] = []
        if cur_pos > 0:
            iovs.append(active[idx][cur_pos:])
            iovs.extend(active[idx + 1 :])
        else:
            iovs.extend(active[idx:])
        n = preadv_fn(fd, iovs, cur_off)
        if call_counter is not None:
            call_counter[0] += 1
        if n <= 0:
            raise EOFError(
                f"Unexpected EOF during preadv at offset={cur_off} "
                f"(read {total_read}/{total_expected} bytes)"
            )
        total_read += n
        cur_off += n
        rem = n
        while rem > 0 and idx < len(active):
            avail = len(active[idx]) - cur_pos
            if rem < avail:
                cur_pos += rem
                rem = 0
            else:
                rem -= avail
                idx += 1
                cur_pos = 0
    return total_read


def _pwritev_exact(
    fd: int,
    buffers: Sequence[memoryview | bytes],
    offset: int,
    pwritev_fn: Callable[[int, Sequence[Any], int], int] = os.pwritev,
    call_counter: list[int] | None = None,
) -> int:
    """Looping POSIX pwritev handling arbitrary short writes and counting actual syscalls (B05)."""
    active: list[memoryview] = [
        (b if isinstance(b, memoryview) else memoryview(b)) for b in buffers if len(b) > 0
    ]
    total_expected = sum(len(mv) for mv in active)
    if total_expected == 0:
        return 0
    cur_off = offset
    total_written = 0
    idx = 0
    cur_pos = 0
    while idx < len(active):
        iovs: list[memoryview] = []
        if cur_pos > 0:
            iovs.append(active[idx][cur_pos:])
            iovs.extend(active[idx + 1 :])
        else:
            iovs.extend(active[idx:])
        n = pwritev_fn(fd, iovs, cur_off)
        if call_counter is not None:
            call_counter[0] += 1
        if n <= 0:
            raise OSError(
                f"Short/zero write during pwritev at offset={cur_off} "
                f"(wrote {total_written}/{total_expected} bytes)"
            )
        total_written += n
        cur_off += n
        rem = n
        while rem > 0 and idx < len(active):
            avail = len(active[idx]) - cur_pos
            if rem < avail:
                cur_pos += rem
                rem = 0
            else:
                rem -= avail
                idx += 1
                cur_pos = 0
    return total_written


def _tensor_byte_memoryview(buf: Tensor, n_bytes: int) -> memoryview:
    """Zero-copy writable byte memoryview into a contiguous CPU uint8 tensor (pinned or pageable)."""
    if buf.device.type != "cpu" or buf.dtype != torch.uint8 or not buf.is_contiguous():
        raise ValueError("Staging buffer must be a contiguous CPU uint8 tensor")
    if n_bytes < 0 or n_bytes > buf.numel():
        raise ValueError(f"Requested {n_bytes} bytes exceeds staging buffer capacity {buf.numel()}")
    if n_bytes == 0:
        return memoryview(bytearray(0))
    arr_t = ctypes.c_ubyte * n_bytes
    return memoryview(arr_t.from_address(buf.data_ptr())).cast("B")


@dataclass(frozen=True)
class TensorEntryMetaV80:
    name: str
    shard_path: Path
    dtype_str: str
    torch_dtype: torch.dtype
    elem_bytes: int
    shape: tuple[int, ...]
    data_base_offset: int
    start_offset: int
    end_offset: int

    @property
    def nbytes(self) -> int:
        return self.end_offset - self.start_offset

    @property
    def numel(self) -> int:
        return math.prod(self.shape) if len(self.shape) > 0 else 1


def parse_safetensors_header_v80(
    shard_path: Path,
    *,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    pread_fn: Callable[[int, int, int], bytes] = os.pread,
) -> tuple[dict[str, TensorEntryMetaV80], dict[str, str], int]:
    """Fail-closed safetensors header parser: unique keys, exact contiguous layout, zero gaps/overlaps."""
    max_hdr = _validate_int(max_header_bytes, "max_header_bytes", min_val=2)
    path = Path(shard_path)
    if not path.is_file():
        raise FileNotFoundError(f"Safetensors shard not found: {path}")
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Safetensors shard truncated (< 8 bytes): {path}")

    fd = os.open(path, os.O_RDONLY)
    try:
        hdr_len_raw = _pread_exact(fd, 8, 0, pread_fn=pread_fn)
        (header_len,) = struct.unpack("<Q", hdr_len_raw)
        if header_len == 0:
            raise ValueError(f"Safetensors header length is 0: {path}")
        if header_len > max_hdr:
            raise ValueError(
                f"Safetensors header length {header_len} exceeds max_header_bytes={max_hdr}: {path}"
            )
        data_base = 8 + header_len
        if data_base > file_size:
            raise ValueError(
                f"Safetensors header extends past EOF ({data_base} > {file_size}): {path}"
            )
        hdr_bytes = _pread_exact(fd, header_len, 8, pread_fn=pread_fn)
    finally:
        os.close(fd)

    try:
        hdr_obj = json.loads(
            hdr_bytes.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_nonfinite,
        )
    except Exception as exc:
        raise ValueError(f"Invalid safetensors JSON header in {path}: {exc}") from exc

    if not isinstance(hdr_obj, dict):
        raise ValueError(f"Safetensors header must be JSON object: {path}")

    metadata: dict[str, str] = {}
    if "__metadata__" in hdr_obj:
        raw_meta = hdr_obj.pop("__metadata__")
        if not isinstance(raw_meta, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in raw_meta.items()
        ):
            raise ValueError(f"Safetensors __metadata__ must be dict[str, str]: {path}")
        metadata = dict(raw_meta)

    data_size = file_size - data_base
    entries: dict[str, TensorEntryMetaV80] = {}
    intervals: list[tuple[int, int, str]] = []

    for name, spec in hdr_obj.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"Invalid tensor name in {path}: {name!r}")
        if not isinstance(spec, dict):
            raise ValueError(f"Tensor entry {name!r} must be JSON object in {path}")
        dtype_str = spec.get("dtype")
        if not isinstance(dtype_str, str) or dtype_str not in SAFETENSORS_DTYPE_INFO:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {name!r} in {path}")
        torch_dt, elem_b = SAFETENSORS_DTYPE_INFO[dtype_str]
        assert torch_dt is not None

        raw_shape = spec.get("shape")
        if not isinstance(raw_shape, list):
            raise ValueError(f"Tensor {name!r} shape must be list in {path}")
        shape = tuple(_validate_int(dim, f"{name}.shape", min_val=0) for dim in raw_shape)

        raw_off = spec.get("data_offsets")
        if not isinstance(raw_off, list) or len(raw_off) != 2:
            raise ValueError(f"Tensor {name!r} data_offsets must be [start, end] in {path}")
        start_off = _validate_int(raw_off[0], f"{name}.data_offsets[0]", min_val=0)
        end_off = _validate_int(raw_off[1], f"{name}.data_offsets[1]", min_val=start_off)
        if end_off > data_size:
            raise ValueError(
                f"Tensor {name!r} end offset {end_off} > data_size {data_size} in {path}"
            )
        expected_bytes = (math.prod(shape) if len(shape) > 0 else 1) * elem_b
        if end_off - start_off != expected_bytes:
            raise ValueError(
                f"Tensor {name!r} byte length {end_off - start_off} != expected {expected_bytes} "
                f"(shape={shape}, dtype={dtype_str}) in {path}"
            )
        entries[name] = TensorEntryMetaV80(
            name=name,
            shard_path=path,
            dtype_str=dtype_str,
            torch_dtype=torch_dt,
            elem_bytes=elem_b,
            shape=shape,
            data_base_offset=data_base,
            start_offset=start_off,
            end_offset=end_off,
        )
        intervals.append((start_off, end_off, name))

    # Strict contiguity: zero gaps, zero overlaps, zero unindexed trailing bytes!
    intervals.sort(key=lambda t: (t[0], t[1]))
    cursor = 0
    for s_off, e_off, name in intervals:
        if s_off < cursor:
            raise ValueError(
                f"Overlapping data_offsets for tensor {name!r} ({s_off} < {cursor}) in {path}"
            )
        if s_off > cursor:
            raise ValueError(
                f"Unindexed gap before tensor {name!r} ({cursor}..{s_off}) in {path}"
            )
        cursor = e_off
    if cursor != data_size:
        raise ValueError(
            f"Unindexed trailing bytes in {path}: covered={cursor}, data_size={data_size}"
        )

    return entries, metadata, file_size


class HostWeightCacheV80:
    """Strictly byte-capped host-RAM cache with sequential-scan optimal retention (OOC03/B05).

    Supports ``policy="sequential_mru"`` (default): during a repeated sequential scan, once
    capacity ``C`` is reached, replaces the most-recently-inserted entry only when doing so
    strictly increases retained bytes (maximizing retained suffix bytes up to ``C``) and
    Bounded-RAM greedy smallest-eviction host weight cache (OOC05/B03/B05).

    Supports ``freeze()`` between passes so Pass 2+ never thrashes retained entries — attaining
    exact ``1.000x`` physical SSD reads when ``C >= W_in`` and optimal retention on uniform tiles
    and small witnesses (``[3, 3, 4], C=4 -> 16 B``; ``[2, 3, 3], C=6 -> 10 B``; note that general
    non-uniform subset-sum instances like ``[2, 3, 4], C=6`` are greedy heuristic rather than NP-hard
    offline knapsack).
    """

    def __init__(self, max_bytes: int, *, policy: Literal["sequential_mru", "lru"] = "sequential_mru") -> None:
        self.max_bytes: int = _validate_int(max_bytes, "max_bytes", min_val=0)
        if policy not in ("sequential_mru", "lru"):
            raise ValueError(f"Unsupported cache policy {policy!r}")
        self.policy = policy
        self._store: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
        self._used_bytes: int = 0
        self._frozen: bool = False
        self.hits: int = 0
        self.misses: int = 0
        self.hit_bytes: int = 0
        self.miss_bytes: int = 0

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def freeze(self) -> None:
        """Freeze retained entries before Pass 2+ so repeated sequential scans never thrash."""
        self._frozen = True

    def unfreeze(self) -> None:
        self._frozen = False

    def get(self, key: tuple[Any, ...]) -> bytes | None:
        if self.max_bytes == 0:
            self.misses += 1
            return None
        val = self._store.get(key)
        if val is not None:
            if self.policy == "lru":
                self._store.move_to_end(key)
            self.hits += 1
            self.hit_bytes += len(val)
            return val
        self.misses += 1
        return None

    def put(self, key: tuple[Any, ...], payload: bytes) -> None:
        self.put_from_view(key, memoryview(payload))

    def put_from_view(self, key: tuple[Any, ...], mv: memoryview) -> bool:
        """Evict/check BEFORE materializing bytes so temporary peak never exceeds max_bytes (B03/B05)!"""
        n = len(mv)
        self.miss_bytes += n
        if self.max_bytes == 0 or n > self.max_bytes or self._frozen:
            return False
        if key in self._store:
            old = self._store.pop(key)
            self._used_bytes -= len(old)
        if self.policy == "sequential_mru":
            if self._used_bytes + n <= self.max_bytes:
                self._store[key] = bytes(mv)
                self._used_bytes += n
                return True
            # Evict smallest existing entries first so [2,3,3], C=6 evicts 2 -> retains 3+3=6 (B05!),
            # and [3,3,4], C=4 evicts 3 -> retains 4! Never materialize bytes(mv) unless accepted (B03)!
            evict_keys: list[tuple[Any, ...]] = []
            freed = 0
            for ek in sorted(self._store.keys(), key=lambda k: len(self._store[k])):
                evict_keys.append(ek)
                freed += len(self._store[ek])
                if self._used_bytes - freed + n <= self.max_bytes:
                    break
            new_used = self._used_bytes - freed + n
            if new_used <= self.max_bytes and new_used > self._used_bytes:
                for ek in evict_keys:
                    # Drop evicted bytes reference immediately BEFORE allocating bytes(mv) (B03)!
                    self._used_bytes -= len(self._store.pop(ek))
                self._store[key] = bytes(mv)
                self._used_bytes += n
                return True
            return False
        else:
            while self._used_bytes + n > self.max_bytes and self._store:
                self._used_bytes -= len(self._store.popitem(last=False)[1])
            self._store[key] = bytes(mv)
            self._used_bytes += n
            return True

    def clear(self) -> None:
        self._store.clear()
        self._used_bytes = 0
        self._frozen = False


class LazySafetensorsReaderV80:
    """Lazy multi-shard safetensors reader using POSIX preadv directly into pinned staging views.

    Never loads a full model or full unrequested tensor into RAM/VRAM.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
        host_cache_bytes: int = 0,
        pread_fn: Callable[[int, int, int], bytes] = os.pread,
        preadv_fn: Callable[[int, Sequence[Any], int], int] = os.preadv,
    ) -> None:
        self.root_path = Path(checkpoint_path).resolve()
        self._pread_fn = pread_fn
        self._preadv_fn = preadv_fn
        self.cache = HostWeightCacheV80(host_cache_bytes)
        self.entries: dict[str, TensorEntryMetaV80] = {}
        self.shard_paths: list[Path] = []
        self._fds: dict[Path, int] = {}
        self.total_weight_bytes: int = 0
        self.bytes_read_ssd: int = 0
        self.bytes_served_cache: int = 0
        self.preadv_calls: int = 0

        if self.root_path.is_file():
            shard_files = [self.root_path]
            expected_map: dict[str, Path] | None = None
        elif self.root_path.is_dir():
            idx_path = self.root_path / "model.safetensors.index.json"
            single_path = self.root_path / "model.safetensors"
            if idx_path.is_file():
                idx_obj = json.loads(
                    idx_path.read_text(encoding="utf-8"),
                    object_pairs_hook=_reject_duplicate_json_keys,
                    parse_constant=_reject_json_nonfinite,
                )
                if not isinstance(idx_obj, dict) or not isinstance(idx_obj.get("weight_map"), dict):
                    raise ValueError(f"Malformed safetensors index JSON: {idx_path}")
                weight_map = idx_obj["weight_map"]
                if len(weight_map) == 0:
                    raise ValueError(f"Empty weight_map in {idx_path}")
                expected_map = {}
                seen_shards: list[Path] = []
                seen_set: set[Path] = set()
                for tname, rel_shard in weight_map.items():
                    _validate_str(tname, "weight_map key")
                    _validate_str(rel_shard, f"weight_map[{tname}]")
                    rel_p = Path(rel_shard)
                    if rel_p.is_absolute() or ".." in rel_p.parts:
                        raise ValueError(f"Path traversal rejected in weight_map: {rel_shard!r}")
                    cand_raw = self.root_path / rel_p
                    cand = cand_raw.resolve()
                    # Allow strictly inside root_path OR official HF Hub cache snapshot -> ../../blobs/<sha> symlink!
                    in_root = False
                    try:
                        cand.relative_to(self.root_path)
                        in_root = True
                    except ValueError:
                        in_root = False
                    if not in_root:
                        hf_blobs_ok = (
                            cand_raw.is_symlink()
                            and self.root_path.parent.name == "snapshots"
                            and cand.parent == (self.root_path.parent.parent / "blobs").resolve()
                        )
                        if not hf_blobs_ok:
                            raise ValueError(
                                f"Path traversal rejected in weight_map: {rel_shard!r}"
                            )
                    if not cand.is_file():
                        raise FileNotFoundError(f"Missing shard referenced in index: {cand}")
                    expected_map[tname] = cand
                    if cand not in seen_set:
                        seen_set.add(cand)
                        seen_shards.append(cand)
                shard_files = seen_shards
            elif single_path.is_file():
                # Apply the EXACT same blob-containment policy to single-file model.safetensors (B14)!
                cand_single = single_path.resolve()
                in_root_s = False
                try:
                    cand_single.relative_to(self.root_path)
                    in_root_s = True
                except ValueError:
                    in_root_s = False
                if not in_root_s:
                    hf_blobs_s = (
                        single_path.is_symlink()
                        and self.root_path.parent.name == "snapshots"
                        and cand_single.parent == (self.root_path.parent.parent / "blobs").resolve()
                    )
                    if not hf_blobs_s:
                        raise ValueError(
                            f"Path traversal/untrusted symlink rejected for single-file checkpoint: {single_path}"
                        )
                shard_files = [cand_single]
                expected_map = None
            else:
                raise FileNotFoundError(
                    f"No model.safetensors or model.safetensors.index.json found in {self.root_path}"
                )
        else:
            raise FileNotFoundError(f"Checkpoint path not found: {self.root_path}")

        self.shard_paths = shard_files
        for sp in shard_files:
            shard_entries, _, _ = parse_safetensors_header_v80(
                sp, max_header_bytes=max_header_bytes, pread_fn=pread_fn
            )
            for tname, meta in shard_entries.items():
                if tname in self.entries:
                    raise ValueError(f"Duplicate tensor {tname!r} across shards")
                self.entries[tname] = meta
                self.total_weight_bytes += meta.nbytes

        if expected_map is not None:
            for tname, exp_shard in expected_map.items():
                if tname not in self.entries:
                    raise ValueError(f"Tensor {tname!r} in weight_map missing from shard {exp_shard}")
                if self.entries[tname].shard_path != exp_shard:
                    raise ValueError(
                        f"Tensor {tname!r} shard mismatch: index={exp_shard}, actual={self.entries[tname].shard_path}"
                    )
            # Fail closed on extra unindexed tensors omitted from weight_map (B16)
            extra_tensors = set(self.entries.keys()) - set(expected_map.keys())
            if extra_tensors:
                raise ValueError(
                    f"Shard(s) contain extra tensors omitted from weight_map: {sorted(extra_tensors)[:5]}"
                )

    def __enter__(self) -> LazySafetensorsReaderV80:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
        self.cache.clear()

    def _get_fd(self, shard_path: Path) -> int:
        fd = self._fds.get(shard_path)
        if fd is None:
            fd = os.open(shard_path, os.O_RDONLY)
            self._fds[shard_path] = fd
        return fd

    def has_tensor(self, name: str) -> bool:
        return name in self.entries

    def meta(self, name: str) -> TensorEntryMetaV80:
        if name not in self.entries:
            raise KeyError(f"Tensor {name!r} not found in checkpoint {self.root_path}")
        return self.entries[name]

    def reset_io_counters(self) -> None:
        self.bytes_read_ssd = 0
        self.bytes_served_cache = 0
        self.preadv_calls = 0

    def read_tensor_into_buffer(
        self,
        name: str,
        staging_u8: Tensor,
        *,
        allow_cache: bool = True,
    ) -> Tensor:
        """Stream a full single tensor into caller-owned contiguous CPU uint8 staging buffer."""
        m = self.meta(name)
        nbytes = m.nbytes
        if nbytes > staging_u8.numel():
            raise ValueError(
                f"Tensor {name!r} ({nbytes} B) exceeds staging buffer ({staging_u8.numel()} B)"
            )
        mv = _tensor_byte_memoryview(staging_u8, nbytes)
        cache_key = (name, "full")
        if allow_cache and self.cache.max_bytes > 0:
            cached = self.cache.get(cache_key)
            if cached is not None:
                mv[:] = cached
                self.bytes_served_cache += nbytes
                return staging_u8[:nbytes].view(m.torch_dtype).view(m.shape)

        fd = self._get_fd(m.shard_path)
        file_off = m.data_base_offset + m.start_offset
        if nbytes > 0:
            cnt = [0]
            _preadv_exact(fd, [mv], file_off, preadv_fn=self._preadv_fn, call_counter=cnt)
            self.preadv_calls += cnt[0]
            self.bytes_read_ssd += nbytes
            if allow_cache and self.cache.max_bytes > 0:
                self.cache.put_from_view(cache_key, mv)
        return staging_u8[:nbytes].view(m.torch_dtype).view(m.shape)

    def read_slice_2d_into_buffer(
        self,
        name: str,
        row_start: int,
        num_rows: int,
        col_start: int,
        num_cols: int,
        staging_u8: Tensor,
        *,
        allow_cache: bool = True,
    ) -> Tensor:
        """Stream exact 2D rectangular slice [row_start:row_start+num_rows, col_start:col_start+num_cols].

        Supports both contiguous row tiles (1 preadv) and strided column tiles (row-by-row preadv
        directly into contiguous staging view without reading discarded columns!).
        """
        m = self.meta(name)
        if len(m.shape) != 2:
            raise ValueError(f"read_slice_2d requires 2D tensor, got {name!r} shape={m.shape}")
        rows, cols = m.shape
        r0 = _validate_int(row_start, "row_start", min_val=0, max_val=rows)
        nr = _validate_int(num_rows, "num_rows", min_val=0, max_val=rows - r0)
        c0 = _validate_int(col_start, "col_start", min_val=0, max_val=cols)
        nc = _validate_int(num_cols, "num_cols", min_val=0, max_val=cols - c0)
        eb = m.elem_bytes
        slice_bytes = nr * nc * eb
        if slice_bytes > staging_u8.numel():
            raise ValueError(
                f"2D slice of {name!r} ({slice_bytes} B) exceeds staging buffer ({staging_u8.numel()} B)"
            )
        mv = _tensor_byte_memoryview(staging_u8, slice_bytes)
        cache_key = (name, "2d", r0, nr, c0, nc)
        if allow_cache and self.cache.max_bytes > 0:
            cached = self.cache.get(cache_key)
            if cached is not None:
                mv[:] = cached
                self.bytes_served_cache += slice_bytes
                return staging_u8[:slice_bytes].view(m.torch_dtype).view((nr, nc))

        if slice_bytes > 0:
            fd = self._get_fd(m.shard_path)
            base_off = m.data_base_offset + m.start_offset
            row_stride = cols * eb
            cnt = [0]
            if c0 == 0 and nc == cols:
                off = base_off + r0 * row_stride
                _preadv_exact(fd, [mv], off, preadv_fn=self._preadv_fn, call_counter=cnt)
            else:
                col_bytes = nc * eb
                col_off = c0 * eb
                for r_idx in range(nr):
                    dst_mv = mv[r_idx * col_bytes : (r_idx + 1) * col_bytes]
                    off = base_off + (r0 + r_idx) * row_stride + col_off
                    _preadv_exact(fd, [dst_mv], off, preadv_fn=self._preadv_fn, call_counter=cnt)
            self.preadv_calls += cnt[0]
            self.bytes_read_ssd += slice_bytes
            if allow_cache and self.cache.max_bytes > 0:
                self.cache.put_from_view(cache_key, mv)
        return staging_u8[:slice_bytes].view(m.torch_dtype).view((nr, nc))

    def read_slice_1d_into_buffer(
        self,
        name: str,
        start: int,
        length: int,
        staging_u8: Tensor,
        *,
        allow_cache: bool = True,
    ) -> Tensor:
        """Stream exact 1D slice [start:start+length] directly into pinned staging view."""
        m = self.meta(name)
        if len(m.shape) != 1:
            raise ValueError(f"read_slice_1d requires 1D tensor, got {name!r} shape={m.shape}")
        n_total = m.shape[0]
        s0 = _validate_int(start, "start", min_val=0, max_val=n_total)
        ln = _validate_int(length, "length", min_val=0, max_val=n_total - s0)
        eb = m.elem_bytes
        slice_bytes = ln * eb
        if slice_bytes > staging_u8.numel():
            raise ValueError(
                f"1D slice of {name!r} ({slice_bytes} B) exceeds staging buffer ({staging_u8.numel()} B)"
            )
        mv = _tensor_byte_memoryview(staging_u8, slice_bytes)
        cache_key = (name, "1d", s0, ln)
        if allow_cache and self.cache.max_bytes > 0:
            cached = self.cache.get(cache_key)
            if cached is not None:
                mv[:] = cached
                self.bytes_served_cache += slice_bytes
                return staging_u8[:slice_bytes].view(m.torch_dtype).view((ln,))
        if slice_bytes > 0:
            fd = self._get_fd(m.shard_path)
            off = m.data_base_offset + m.start_offset + s0 * eb
            cnt = [0]
            _preadv_exact(fd, [mv], off, preadv_fn=self._preadv_fn, call_counter=cnt)
            self.preadv_calls += cnt[0]
            self.bytes_read_ssd += slice_bytes
            if allow_cache and self.cache.max_bytes > 0:
                self.cache.put_from_view(cache_key, mv)
        return staging_u8[:slice_bytes].view(m.torch_dtype).view((ln,))

    def read_slice_3d_first_dim_into_buffer(
        self,
        name: str,
        e_start: int,
        num_e: int,
        staging_u8: Tensor,
        *,
        allow_cache: bool = True,
    ) -> Tensor:
        """Stream exact contiguous leading-dimension slice [e_start:e_start+num_e, :, :] (MoE experts)."""
        m = self.meta(name)
        if len(m.shape) != 3:
            raise ValueError(f"read_slice_3d requires 3D tensor, got {name!r} shape={m.shape}")
        e_total, d1, d2 = m.shape
        e0 = _validate_int(e_start, "e_start", min_val=0, max_val=e_total)
        ne = _validate_int(num_e, "num_e", min_val=0, max_val=e_total - e0)
        eb = m.elem_bytes
        expert_bytes = d1 * d2 * eb
        slice_bytes = ne * expert_bytes
        if slice_bytes > staging_u8.numel():
            raise ValueError(
                f"3D slice of {name!r} ({slice_bytes} B) exceeds staging buffer ({staging_u8.numel()} B)"
            )
        mv = _tensor_byte_memoryview(staging_u8, slice_bytes)
        cache_key = (name, "3d", e0, ne)
        if allow_cache and self.cache.max_bytes > 0:
            cached = self.cache.get(cache_key)
            if cached is not None:
                mv[:] = cached
                self.bytes_served_cache += slice_bytes
                return staging_u8[:slice_bytes].view(m.torch_dtype).view((ne, d1, d2))
        if slice_bytes > 0:
            fd = self._get_fd(m.shard_path)
            off = m.data_base_offset + m.start_offset + e0 * expert_bytes
            cnt = [0]
            _preadv_exact(fd, [mv], off, preadv_fn=self._preadv_fn, call_counter=cnt)
            self.preadv_calls += cnt[0]
            self.bytes_read_ssd += slice_bytes
            if allow_cache and self.cache.max_bytes > 0:
                self.cache.put_from_view(cache_key, mv)
        return staging_u8[:slice_bytes].view(m.torch_dtype).view((ne, d1, d2))


class StreamingSafetensorsWriterV80:
    """Direct 1x-write streaming multi-shard safetensors writer using POSIX pwritev.

    Enforces exact non-overlapping byte-interval coverage for every declared tensor (B16),
    validates string metadata and rejects ``__metadata__`` tensor names, supports 0-D scalars,
    enforces ``max_disk_bytes`` before writing (B17), and supports staging-dir isolation.
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        max_shard_bytes: int = 4 * GIB,
        max_disk_bytes: int | None = None,
        metadata: Mapping[str, str] | None = None,
        pwritev_fn: Callable[[int, Sequence[Any], int], int] = os.pwritev,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = _validate_int(max_shard_bytes, "max_shard_bytes", min_val=1)
        self.max_disk_bytes: int | None = (
            _validate_int(max_disk_bytes, "max_disk_bytes", min_val=1)
            if max_disk_bytes is not None
            else None
        )
        self.metadata: dict[str, str] = {}
        if metadata is not None:
            for mk, mv in metadata.items():
                if not isinstance(mk, str) or not isinstance(mv, str):
                    raise ValueError(
                        f"Safetensors __metadata__ entries must be str->str, got {mk!r}: {mv!r}"
                    )
                self.metadata[mk] = mv
        self._pwritev_fn = pwritev_fn
        self._entries: dict[str, TensorEntryMetaV80] = {}
        self._fds: dict[Path, int] = {}
        self._created_files: list[Path] = []
        self._written_intervals: dict[str, list[tuple[int, int]]] = {}
        self._unaligned_float_tensors: set[str] = set()
        self.weight_map: dict[str, str] = {}
        self.shard_files: list[str] = []
        self.bytes_written_payload: int = 0
        self.bytes_written_headers: int = 0
        self.pwritev_calls: int = 0
        self._planned: bool = False
        self._finalized: bool = False

    def prepare_planned_shards(
        self,
        tensor_specs: Sequence[tuple[str, torch.dtype, tuple[int, ...]]],
    ) -> None:
        """Partition declared output tensors into shards, pre-check disk cap, & pre-write headers."""
        if self._planned:
            raise RuntimeError("prepare_planned_shards already called")
        if len(tensor_specs) == 0:
            raise ValueError("tensor_specs must be non-empty")

        seen: set[str] = set()
        shards: list[list[tuple[str, str, torch.dtype, int, tuple[int, ...], int]]] = []
        cur_shard: list[tuple[str, str, torch.dtype, int, tuple[int, ...], int]] = []
        cur_bytes = 0

        for name, dt, shape in tensor_specs:
            _validate_str(name, "tensor name")
            if name == "__metadata__":
                raise ValueError("Tensor name '__metadata__' is reserved in safetensors format")
            if name in seen:
                raise ValueError(f"Duplicate output tensor spec: {name!r}")
            seen.add(name)
            if dt not in TORCH_TO_SAFETENSORS_DTYPE:
                raise ValueError(f"Unsupported output dtype {dt!r} for {name!r}")
            dt_str = TORCH_TO_SAFETENSORS_DTYPE[dt]
            eb = SAFETENSORS_DTYPE_INFO[dt_str][1]
            clean_shape = tuple(_validate_int(d, f"{name}.shape", min_val=0) for d in shape)
            nbytes = (math.prod(clean_shape) if len(clean_shape) > 0 else 1) * eb
            if cur_shard and (cur_bytes + nbytes > self.max_shard_bytes):
                shards.append(cur_shard)
                cur_shard = []
                cur_bytes = 0
            cur_shard.append((name, dt_str, dt, eb, clean_shape, nbytes))
            cur_bytes += nbytes
        if cur_shard:
            shards.append(cur_shard)

        # Precompute exact headers & enforce max_disk_bytes BEFORE opening/truncating any file (B17)!
        n_shards = len(shards)
        planned_shard_blobs: list[tuple[str, bytes, bytes, int, list[tuple[str, str, torch.dtype, int, tuple[int, ...], int]]]] = []
        total_disk_needed = 0
        for s_idx, shard_items in enumerate(shards):
            fname = (
                "model.safetensors"
                if n_shards == 1
                else f"model-{s_idx + 1:05d}-of-{n_shards:05d}.safetensors"
            )
            hdr: dict[str, Any] = {}
            if self.metadata:
                hdr["__metadata__"] = dict(self.metadata)
            cursor = 0
            for name, dt_str, _, _, clean_shape, nbytes in shard_items:
                hdr[name] = {
                    "dtype": dt_str,
                    "shape": list(clean_shape),
                    "data_offsets": [cursor, cursor + nbytes],
                }
                cursor += nbytes
            hdr_bytes = json.dumps(hdr, separators=(",", ":"), allow_nan=False).encode("utf-8")
            prefix = struct.pack("<Q", len(hdr_bytes))
            total_disk_needed += 8 + len(hdr_bytes) + cursor
            planned_shard_blobs.append((fname, prefix, hdr_bytes, cursor, shard_items))

        if self.max_disk_bytes is not None and total_disk_needed > self.max_disk_bytes:
            raise OSError(
                f"Planned safetensors output ({total_disk_needed} B) exceeds max_disk_bytes={self.max_disk_bytes} B"
            )

        for fname, prefix, hdr_bytes, payload_len, shard_items in planned_shard_blobs:
            shard_path = self.output_dir / fname
            self.shard_files.append(fname)
            data_base = 8 + len(hdr_bytes)

            fd = os.open(shard_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
            self._fds[shard_path] = fd
            self._created_files.append(shard_path)
            w_cnt = [0]
            _pwritev_exact(fd, [prefix, hdr_bytes], 0, pwritev_fn=self._pwritev_fn, call_counter=w_cnt)
            self.pwritev_calls += w_cnt[0]
            self.bytes_written_headers += data_base
            os.ftruncate(fd, data_base + payload_len)

            cursor = 0
            for name, dt_str, dt, eb, clean_shape, nbytes in shard_items:
                self._entries[name] = TensorEntryMetaV80(
                    name=name,
                    shard_path=shard_path,
                    dtype_str=dt_str,
                    torch_dtype=dt,
                    elem_bytes=eb,
                    shape=clean_shape,
                    data_base_offset=data_base,
                    start_offset=cursor,
                    end_offset=cursor + nbytes,
                )
                self._written_intervals[name] = []
                self.weight_map[name] = fname
                cursor += nbytes

        self._planned = True

    def write_tensor_bytes_from_staging(
        self,
        name: str,
        staging_u8: Tensor,
        n_bytes: int,
        *,
        byte_offset_in_tensor: int = 0,
    ) -> None:
        """Stream raw tensor (or contiguous tile) bytes directly to SSD via looping os.pwritev."""
        if not self._planned or self._finalized:
            raise RuntimeError("Writer must be prepared and not yet finalized")
        if name not in self._entries:
            raise KeyError(f"Undeclared output tensor {name!r}")
        m = self._entries[name]
        off_in = _validate_int(byte_offset_in_tensor, "byte_offset_in_tensor", min_val=0)
        nb = _validate_int(n_bytes, "n_bytes", min_val=0)
        if off_in + nb > m.nbytes:
            raise ValueError(
                f"Write out of bounds for {name!r}: {off_in}+{nb} > {m.nbytes}"
            )
        if nb > 0:
            # Verify every floating-point element being published is finite (B10/B03)!
            # Uses zero-extra-buffer scalar amin/amax reduction (catches NaN/+Inf/-Inf across BF16/FP16/FP32/FP64);
            # unaligned chunks (e.g. 3-byte staging on FP32) are deferred to an aligned shard scan in finalize()!
            if m.dtype_str in FLOAT_SAFETENSORS_DTYPES:
                if (off_in % m.elem_bytes == 0) and (nb % m.elem_bytes == 0):
                    t_view = staging_u8[:nb].view(m.torch_dtype)
                    lo_v = float(t_view.amin().item())
                    hi_v = float(t_view.amax().item())
                    if not (math.isfinite(lo_v) and math.isfinite(hi_v)):
                        raise ValueError(f"Non-finite floating-point value detected while writing tensor {name!r} (B10)")
                else:
                    self._unaligned_float_tensors.add(name)
            # Reject overlapping duplicate byte ranges immediately (B16)!
            end_in = off_in + nb
            for prev_s, prev_e in self._written_intervals[name]:
                if not (end_in <= prev_s or off_in >= prev_e):
                    raise ValueError(
                        f"Overlapping write for {name!r}: [{off_in},{end_in}) overlaps [{prev_s},{prev_e})"
                    )
            mv = _tensor_byte_memoryview(staging_u8, nb)
            fd = self._fds[m.shard_path]
            file_off = m.data_base_offset + m.start_offset + off_in
            w_cnt = [0]
            _pwritev_exact(fd, [mv], file_off, pwritev_fn=self._pwritev_fn, call_counter=w_cnt)
            self.pwritev_calls += w_cnt[0]
            self.bytes_written_payload += nb
            self._written_intervals[name].append((off_in, end_in))

    def write_tensor_from_cpu_tensor(
        self,
        name: str,
        tensor: Tensor,
        staging_u8: Tensor,
        *,
        byte_offset_in_tensor: int = 0,
    ) -> None:
        """Copy contiguous CPU tensor payload (incl. 0-D scalars!) into staging view and pwritev."""
        if tensor.device.type != "cpu":
            raise ValueError("write_tensor_from_cpu_tensor expects a CPU staging tensor")
        t_contig = tensor.contiguous()
        # Reshape to 1D BEFORE .view(torch.uint8) so 0-D scalar tensors work cleanly (B16)!
        raw_u8 = t_contig.reshape(-1).view(torch.uint8)
        total = raw_u8.numel()
        cap = staging_u8.numel()
        if cap <= 0:
            raise ValueError("staging_u8 must be non-empty")
        eb = t_contig.element_size()
        step_cap = (cap // eb) * eb if cap >= eb else cap
        pos = 0
        while pos < total:
            chunk = min(step_cap, total - pos)
            staging_u8[:chunk].copy_(raw_u8[pos : pos + chunk])
            self.write_tensor_bytes_from_staging(
                name,
                staging_u8,
                chunk,
                byte_offset_in_tensor=byte_offset_in_tensor + pos,
            )
            pos += chunk

    def finalize(self, *, write_index_always: bool = True) -> dict[str, Any]:
        """Verify 100% exact contiguous byte-interval coverage & full float finiteness (B10/B16)."""
        if self._finalized:
            raise RuntimeError("Writer already finalized")
        if not self._planned:
            raise RuntimeError("Writer was never prepared")
        for name, m in self._entries.items():
            ivs = sorted(self._written_intervals[name])
            cursor = 0
            for s_off, e_off in ivs:
                if s_off != cursor:
                    raise RuntimeError(
                        f"Incomplete/non-contiguous write coverage for {name!r}: expected offset {cursor}, got [{s_off},{e_off})"
                    )
                cursor = e_off
            if cursor != m.nbytes:
                raise RuntimeError(
                    f"Incomplete write coverage for {name!r}: covered {cursor}/{m.nbytes} bytes"
                )
        # Scan any unaligned-chunk float tensors in aligned <= 4096-byte pieces so 3-byte staging can never bypass B10!
        if self._unaligned_float_tensors:
            scan_buf = torch.empty((4096,), dtype=torch.uint8)
            for name in sorted(self._unaligned_float_tensors):
                m = self._entries[name]
                fd = self._fds[m.shard_path]
                eb = m.elem_bytes
                step_b = (4096 // eb) * eb
                pos = 0
                while pos < m.nbytes:
                    nb = min(step_b, m.nbytes - pos)
                    mv = _tensor_byte_memoryview(scan_buf, nb)
                    _preadv_exact(fd, [mv], m.data_base_offset + m.start_offset + pos)
                    tv = scan_buf[:nb].view(m.torch_dtype)
                    if not (math.isfinite(float(tv.amin().item())) and math.isfinite(float(tv.amax().item()))):
                        raise ValueError(
                            f"Non-finite floating-point value detected in unaligned-written tensor {name!r} (B10)"
                        )
                    pos += nb
            self._unaligned_float_tensors.clear()
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        self._finalized = True

        index_path: Path | None = None
        if len(self.shard_files) > 1 or write_index_always:
            index_obj = {
                "metadata": {
                    "total_size": self.bytes_written_payload,
                    "schema_version": SCHEMA_VERSION_V80,
                },
                "weight_map": self.weight_map,
            }
            index_path = self.output_dir / "model.safetensors.index.json"
            index_path.write_text(
                json.dumps(index_obj, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        return {
            "output_dir": str(self.output_dir),
            "shard_files": list(self.shard_files),
            "index_path": str(index_path) if index_path is not None else None,
            "bytes_written_payload": self.bytes_written_payload,
            "bytes_written_headers": self.bytes_written_headers,
            "pwritev_calls": self.pwritev_calls,
        }

    def close_abort(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
        for fpath in self._created_files:
            try:
                if fpath.exists():
                    fpath.unlink()
            except OSError:
                pass
        self._created_files.clear()


def write_checkpoint_safetensors_v80(
    output_dir: str | Path,
    tensors: Mapping[str, Tensor],
    *,
    max_shard_bytes: int = 4 * GIB,
    metadata: Mapping[str, str] | None = None,
    pwritev_fn: Callable[[int, Sequence[Any], int], int] = os.pwritev,
) -> dict[str, Any]:
    """Convenience multi-shard safetensors writer using StreamingSafetensorsWriterV80."""
    specs = [(k, v.dtype, tuple(v.shape)) for k, v in tensors.items()]
    writer = StreamingSafetensorsWriterV80(
        output_dir, max_shard_bytes=max_shard_bytes, metadata=metadata, pwritev_fn=pwritev_fn
    )
    staging = torch.empty((min(4 * MIB, max(4096, max(v.numel() * v.element_size() for v in tensors.values()))),), dtype=torch.uint8)
    try:
        writer.prepare_planned_shards(specs)
        for name, t in tensors.items():
            writer.write_tensor_from_cpu_tensor(name, t.detach().cpu(), staging)
        return writer.finalize()
    except Exception:
        writer.close_abort()
        raise


# ============================================================================
# SECTION 3: TileBudgetPlannerV80 & DoubleBufferedGPUStreamerV80
# ============================================================================


@dataclass(frozen=True)
class HardwareProfileV80:
    vram_cap_bytes: int
    ram_cap_bytes: int
    disk_cap_bytes: int
    ssd_read_bps: float = 3.0e9
    ssd_write_bps: float = 2.0e9
    pcie_h2d_bps: float = 16.0e9
    pcie_d2h_bps: float = 16.0e9
    gpu_bf16_flops: float = 121.0e12
    host_os_overhead_bytes: int = HOST_OS_OVERHEAD_BYTES
    cuda_runtime_overhead_bytes: int = CUDA_RUNTIME_OVERHEAD_BYTES
    gpu_solver_base_bytes: int = GPU_SOLVER_BASE_BYTES

    def validate(self) -> None:
        _validate_int(self.vram_cap_bytes, "vram_cap_bytes", min_val=4096)
        _validate_int(self.ram_cap_bytes, "ram_cap_bytes", min_val=4096)
        _validate_int(self.disk_cap_bytes, "disk_cap_bytes", min_val=4096)
        _validate_float(self.ssd_read_bps, "ssd_read_bps", min_val=0.0, strict_min=True)
        _validate_float(self.ssd_write_bps, "ssd_write_bps", min_val=0.0, strict_min=True)
        _validate_float(self.pcie_h2d_bps, "pcie_h2d_bps", min_val=0.0, strict_min=True)
        _validate_float(self.pcie_d2h_bps, "pcie_d2h_bps", min_val=0.0, strict_min=True)
        _validate_float(self.gpu_bf16_flops, "gpu_bf16_flops", min_val=0.0, strict_min=True)
        _validate_int(self.host_os_overhead_bytes, "host_os_overhead_bytes", min_val=0)
        _validate_int(self.cuda_runtime_overhead_bytes, "cuda_runtime_overhead_bytes", min_val=0)
        _validate_int(self.gpu_solver_base_bytes, "gpu_solver_base_bytes", min_val=0)


@dataclass(frozen=True)
class ModelProfileV80:
    num_layers: int
    hidden_dim: int
    ffn_dim: int
    vocab_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    num_experts: int = 0
    moe_topk: int = 0
    expert_ffn_dim: int = 0
    rails: int = 1
    weight_elem_bytes: int = 2
    act_elem_bytes: int = 2
    out_elem_bytes: int = 0
    total_w_in_bytes: int = 0

    def effective_out_elem_bytes(self) -> int:
        return self.out_elem_bytes if self.out_elem_bytes > 0 else self.weight_elem_bytes

    def max_slot_elem_bytes(self) -> int:
        return max(self.weight_elem_bytes, self.effective_out_elem_bytes())

    def validate(self) -> None:
        _validate_int(self.num_layers, "num_layers", min_val=1)
        _validate_int(self.hidden_dim, "hidden_dim", min_val=1)
        _validate_int(self.ffn_dim, "ffn_dim", min_val=1)
        _validate_int(self.vocab_size, "vocab_size", min_val=2)
        _validate_int(self.num_heads, "num_heads", min_val=1)
        _validate_int(self.num_kv_heads, "num_kv_heads", min_val=1)
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        _validate_int(self.head_dim, "head_dim", min_val=1)
        _validate_int(self.num_experts, "num_experts", min_val=0)
        _validate_int(self.moe_topk, "moe_topk", min_val=0)
        if self.num_experts > 0:
            if self.moe_topk < 1 or self.moe_topk > self.num_experts:
                raise ValueError("moe_topk must satisfy 1 <= moe_topk <= num_experts")
            _validate_int(self.expert_ffn_dim, "expert_ffn_dim", min_val=1)
        _validate_int(self.rails, "rails", min_val=1)
        _validate_int(self.weight_elem_bytes, "weight_elem_bytes", min_val=1)
        _validate_int(self.act_elem_bytes, "act_elem_bytes", min_val=1)
        _validate_int(self.out_elem_bytes, "out_elem_bytes", min_val=0)
        _validate_int(self.total_w_in_bytes, "total_w_in_bytes", min_val=0)

    def mixer_bytes(self, elem_bytes: int | None = None) -> int:
        eb = elem_bytes if elem_bytes is not None else self.max_slot_elem_bytes()
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        w_elems = (
            q_dim * self.hidden_dim
            + 2 * kv_dim * self.hidden_dim
            + self.hidden_dim * q_dim
            + q_dim
            + 2 * kv_dim
            + 2 * self.hidden_dim
        )
        return w_elems * eb

    def expert_bytes(self, elem_bytes: int | None = None) -> int:
        if self.num_experts == 0:
            return 0
        eb = elem_bytes if elem_bytes is not None else self.max_slot_elem_bytes()
        return 3 * self.hidden_dim * self.expert_ffn_dim * eb

    def ffn_tile_bytes(self, f_tile: int, elem_bytes: int | None = None) -> int:
        eb = elem_bytes if elem_bytes is not None else self.max_slot_elem_bytes()
        return 3 * self.hidden_dim * f_tile * eb

    def vocab_tile_bytes(self, c_v: int, elem_bytes: int | None = None) -> int:
        eb = elem_bytes if elem_bytes is not None else self.max_slot_elem_bytes()
        return c_v * self.hidden_dim * eb

    def estimated_w_in_bytes(self) -> int:
        if self.total_w_in_bytes > 0:
            return self.total_w_in_bytes
        per_layer_ffn = (
            self.num_experts * self.expert_bytes() + self.num_experts * self.hidden_dim * self.weight_elem_bytes
            if self.num_experts > 0
            else 3 * self.hidden_dim * self.ffn_dim * self.weight_elem_bytes
        )
        vocab = 2 * self.vocab_size * self.hidden_dim * self.weight_elem_bytes
        return self.num_layers * (self.mixer_bytes() + per_layer_ffn) + vocab


@dataclass(frozen=True)
class TilePlanV80:
    microbatch_m: int
    f_tile: int
    e_tile: int
    c_v: int
    slots: int
    slot_p_bytes: int
    vram_bytes: int
    pinned_ram_bytes: int
    host_res_bytes: int
    host_cache_cap_bytes: int
    activation_spill_needed: bool
    spill_beats_replay: bool
    predicted_makespan_s: float
    predicted_two_pass_ssd_reads: int


def discover_live_hardware_profile_v80(
    *,
    max_vram_bytes: int | None = None,
    max_ram_bytes: int | None = None,
    max_disk_bytes: int | None = None,
    device: torch.device | None = None,
    low_overhead_sim: bool = False,
) -> HardwareProfileV80:
    """Discover real CUDA/RAM/SSD limits on Linux, honoring explicit override caps."""
    low_ovh = _validate_bool(low_overhead_sim, "low_overhead_sim")
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if max_vram_bytes is not None:
        vram_cap = _validate_int(max_vram_bytes, "max_vram_bytes", min_val=4096)
    elif dev.type == "cuda" and torch.cuda.is_available() and not _is_fake_mode_active():
        free_b, _ = torch.cuda.mem_get_info(dev)
        vram_cap = max(4096, int(free_b * 0.92))
    else:
        vram_cap = L4_GPU_CAP_BYTES

    if max_ram_bytes is not None:
        ram_cap = _validate_int(max_ram_bytes, "max_ram_bytes", min_val=4096)
    else:
        ram_cap = COLAB_RAM_CAP_BYTES
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        ram_cap = max(4096, int(parts[1]) * 1024)
                    break

    if max_disk_bytes is not None:
        disk_cap = _validate_int(max_disk_bytes, "max_disk_bytes", min_val=4096)
    else:
        try:
            st = os.statvfs(".")
            disk_cap = max(4096, int(st.f_bavail * st.f_frsize))
        except OSError:
            disk_cap = COLAB_DISK_CAP_BYTES

    if low_ovh:
        return HardwareProfileV80(
            vram_cap_bytes=vram_cap,
            ram_cap_bytes=ram_cap,
            disk_cap_bytes=disk_cap,
            host_os_overhead_bytes=0,
            cuda_runtime_overhead_bytes=0,
            gpu_solver_base_bytes=0,
        )
    return HardwareProfileV80(
        vram_cap_bytes=vram_cap,
        ram_cap_bytes=ram_cap,
        disk_cap_bytes=disk_cap,
    )


class TileBudgetPlannerV80:
    """Exact finite-grid optimal tile planner (Lean OOC12, OOC13, OOC03, OOC10)."""

    @staticmethod
    def _candidate_powers(limit: int, *, strict_lt: bool = False, min_v: int = 1) -> list[int]:
        upper = limit - 1 if strict_lt else limit
        if upper < min_v:
            raise ValueError(f"Cannot build tile grid: upper={upper} < min_v={min_v}")
        cands: set[int] = set()
        v = min_v
        while v <= upper:
            cands.add(v)
            v *= 2
        cands.add(upper)
        for std in (16, 32, 64, 128, 256, 512, 1024, 2048):
            if min_v <= std <= upper:
                cands.add(std)
        return sorted(cands)

    def plan(
        self,
        model: ModelProfileV80,
        hw: HardwareProfileV80,
        *,
        n_cal: int,
        min_microbatch: int = 1,
        device: torch.device | None = None,
        require_double_buffer: bool = False,
        work_bytes_override: int | None = None,
    ) -> TilePlanV80:
        model.validate()
        hw.validate()
        n_c = _validate_int(n_cal, "n_cal", min_val=1)
        min_m = _validate_int(min_microbatch, "min_microbatch", min_val=1, max_val=n_c)
        req_db = _validate_bool(require_double_buffer, "require_double_buffer")

        m_grid = self._candidate_powers(n_c, strict_lt=False, min_v=min_m)
        f_grid = self._candidate_powers(model.ffn_dim, strict_lt=False, min_v=1)
        e_grid = (
            self._candidate_powers(model.num_experts, strict_lt=False, min_v=1)
            if model.num_experts > 0
            else [1]
        )
        # Strict < V guarantees ZERO [M, V] allocation (#666 / #786)!
        cv_grid = self._candidate_powers(model.vocab_size, strict_lt=True, min_v=1)
        slots_grid = [2] if req_db else [2, 1]

        fr = frame_bytes(n_c, model.hidden_dim, model.rails, model.act_elem_bytes)
        w_in = model.estimated_w_in_bytes()
        # Account for ALL simultaneously live FP64 dual solver matrices, activation tiles + in-place gather,
        # and kept FFN projection buffers (B03: strictly upper-bounds peak GPU storage for any N_cal & f_dim)!
        dual_solver_work = (
            8 * (12 * n_c * n_c + 4 * n_c * model.hidden_dim + 4 * n_c * model.ffn_dim)
            + 3 * model.ffn_dim * model.hidden_dim * model.max_slot_elem_bytes()
        )
        work_b = (
            max(_validate_int(work_bytes_override, "work_bytes_override", min_val=0), dual_solver_work)
            if work_bytes_override is not None
            else (96 * model.hidden_dim * model.hidden_dim + hw.gpu_solver_base_bytes + dual_solver_work)
        )

        feasible: list[tuple[TilePlanV80, tuple[float, float, float, float, float], int]] = []
        for slots in slots_grid:
            for e_tile in e_grid:
                for f_tile in f_grid:
                    for c_v in cv_grid:
                        raw_slot = max(
                            model.mixer_bytes(),
                            e_tile * model.expert_bytes() if model.num_experts > 0 else 0,
                            model.ffn_tile_bytes(f_tile),
                            model.vocab_tile_bytes(c_v),
                        )
                        p_slot = page_align_bytes(raw_slot)
                        for m in m_grid:
                            m_frame = frame_bytes(m, model.hidden_dim, model.rails, model.act_elem_bytes)
                            live_gpu = max(4 * m_frame, min(4 * fr, 4 * m_frame + 2 * fr))
                            vram_b = arena_bytes(
                                slots, p_slot, p_slot, live_gpu, work_b, hw.cuda_runtime_overhead_bytes
                            )
                            pinned_b = arena_bytes(slots, p_slot, p_slot, 2 * fr, 0, 0)
                            host_res = pinned_b + hw.host_os_overhead_bytes
                            act_spill = False
                            if host_res > hw.ram_cap_bytes:
                                pinned_spill = arena_bytes(slots, p_slot, p_slot, 2 * m_frame, 0, 0)
                                host_res_spill = pinned_spill + hw.host_os_overhead_bytes
                                if host_res_spill > hw.ram_cap_bytes:
                                    continue
                                pinned_b = pinned_spill
                                host_res = host_res_spill
                                act_spill = True
                            if vram_b > hw.vram_cap_bytes:
                                continue

                            cache_cap = max(0, hw.ram_cap_bytes - host_res)
                            two_pass_rd = cache_aware_reads(w_in, 1, cache_cap)
                            extra_groups = max(1, (n_c + m - 1) // m - 1)
                            sp_wins = spill_beats_re_stream(
                                model.num_layers, fr, extra_groups, w_in
                            )

                            n_ffn_tiles = max(1, (model.ffn_dim + f_tile - 1) // f_tile)
                            n_exp_tiles = (
                                max(1, (model.num_experts + e_tile - 1) // e_tile)
                                if model.num_experts > 0
                                else 0
                            )
                            n_v_tiles = max(1, (model.vocab_size + c_v - 1) // c_v)
                            n_tiles = model.num_layers * (1 + n_ffn_tiles + n_exp_tiles) + n_v_tiles

                            tile_w = float(p_slot)
                            tile_flops = float(2 * n_c * (p_slot // max(1, model.max_slot_elem_bytes())))
                            d0 = tile_w / hw.ssd_read_bps
                            d1 = tile_w / hw.pcie_h2d_bps
                            d2 = tile_flops / hw.gpu_bf16_flops
                            d3 = tile_w / hw.pcie_d2h_bps
                            d4 = tile_w / hw.ssd_write_bps

                            plan_stub = TilePlanV80(
                                microbatch_m=m,
                                f_tile=f_tile,
                                e_tile=e_tile,
                                c_v=c_v,
                                slots=slots,
                                slot_p_bytes=p_slot,
                                vram_bytes=vram_b,
                                pinned_ram_bytes=pinned_b,
                                host_res_bytes=host_res,
                                host_cache_cap_bytes=cache_cap,
                                activation_spill_needed=act_spill,
                                spill_beats_replay=sp_wins,
                                predicted_makespan_s=0.0,
                                predicted_two_pass_ssd_reads=two_pass_rd,
                            )
                            feasible.append((plan_stub, (d0, d1, d2, d3, d4), n_tiles))

        if not feasible:
            raise ValueError(
                f"No feasible tile plan exists for VRAM cap={hw.vram_cap_bytes} B, "
                f"RAM cap={hw.ram_cap_bytes} B"
            )

        # Pure-integer/scalar host scheduling (ZERO CPU PyTorch tensor dispatches -> #666 clean!)
        best_plan: TilePlanV80 | None = None
        best_key: tuple[float, int, int] | None = None
        k_probe = 4
        for p, d5, nt in feasible:
            if nt <= k_probe:
                mk = five_machine_schedule_exact([d5] * nt, slots=p.slots)
            else:
                mk4 = five_machine_schedule_exact([d5] * k_probe, slots=p.slots)
                mk3 = five_machine_schedule_exact([d5] * (k_probe - 1), slots=p.slots)
                mk = mk4 + float(nt - k_probe) * (mk4 - mk3)
            if p.activation_spill_needed:
                mk += (2.0 * model.num_layers * fr) / min(hw.ssd_read_bps, hw.ssd_write_bps)
            cand_plan = TilePlanV80(
                microbatch_m=p.microbatch_m,
                f_tile=p.f_tile,
                e_tile=p.e_tile,
                c_v=p.c_v,
                slots=p.slots,
                slot_p_bytes=p.slot_p_bytes,
                vram_bytes=p.vram_bytes,
                pinned_ram_bytes=p.pinned_ram_bytes,
                host_res_bytes=p.host_res_bytes,
                host_cache_cap_bytes=p.host_cache_cap_bytes,
                activation_spill_needed=p.activation_spill_needed,
                spill_beats_replay=p.spill_beats_replay,
                predicted_makespan_s=mk,
                predicted_two_pass_ssd_reads=p.predicted_two_pass_ssd_reads,
            )
            key = (mk, cand_plan.vram_bytes, -cand_plan.slots)
            if best_key is None or key < best_key:
                best_key = key
                best_plan = cand_plan

        assert best_plan is not None
        return best_plan


class DoubleBufferedGPUStreamerV80:
    """Reusable pinned-host + double-buffered 3-stream GPU (H2D, Compute, D2H) arena manager.

    Enforces independent host-source lifetime (``ev_h2d_done``) and GPU-slot lifetime
    (``ev_compute_in_done`` / ``ev_compute_out_done`` / ``ev_d2h_done``) on exact producer/consumer
    streams (B02), and validates integer caps + tracks concurrent live bytes strictly (B03/B18).
    """

    def __init__(
        self,
        slot_bytes: int,
        device: torch.device,
        *,
        slots: int = 2,
        vram_cap_bytes: int | None = None,
        ram_cap_bytes: int | None = None,
    ) -> None:
        self.slot_bytes = _validate_int(slot_bytes, "slot_bytes", min_val=64)
        self.slots = _validate_int(slots, "slots", min_val=1, max_val=2)
        self.device = device
        self.vram_cap_bytes: int | None = (
            _validate_int(vram_cap_bytes, "vram_cap_bytes", min_val=1)
            if vram_cap_bytes is not None
            else None
        )
        self.ram_cap_bytes: int | None = (
            _validate_int(ram_cap_bytes, "ram_cap_bytes", min_val=1)
            if ram_cap_bytes is not None
            else None
        )

        self._use_real_cuda_streams: bool = (
            device.type == "cuda"
            and torch.cuda.is_available()
            and not _is_fake_mode_active()
        )

        pin_flag = self._use_real_cuda_streams
        self.host_in: list[Tensor] = [
            torch.empty((self.slot_bytes,), dtype=torch.uint8, pin_memory=pin_flag)
            for _ in range(self.slots)
        ]
        self.host_out: list[Tensor] = [
            torch.empty((self.slot_bytes,), dtype=torch.uint8, pin_memory=pin_flag)
            for _ in range(self.slots)
        ]
        self.gpu_in: list[Tensor] = [
            torch.empty((self.slot_bytes,), dtype=torch.uint8, device=device)
            for _ in range(self.slots)
        ]
        self.gpu_out: list[Tensor] = [
            torch.empty((self.slot_bytes,), dtype=torch.uint8, device=device)
            for _ in range(self.slots)
        ]

        self.arena_gpu_bytes: int = 2 * self.slots * self.slot_bytes
        self.arena_pinned_bytes: int = 2 * self.slots * self.slot_bytes
        self.peak_gpu_bytes: int = self.arena_gpu_bytes
        self.peak_pinned_bytes: int = self.arena_pinned_bytes
        self._check_caps(self.arena_gpu_bytes, self.arena_pinned_bytes)

        self.stream_h2d: Any = None
        self.stream_compute: Any = None
        self.stream_d2h: Any = None
        self.ev_h2d_done: list[Any] = [None] * self.slots
        self.ev_compute_in_done: list[Any] = [None] * self.slots
        self.ev_compute_out_done: list[Any] = [None] * self.slots
        self.ev_d2h_done: list[Any] = [None] * self.slots
        self._host_in_h2d_inflight: list[bool] = [False] * self.slots
        self._gpu_in_compute_recorded: list[bool] = [False] * self.slots
        self._gpu_in_unreleased: list[bool] = [False] * self.slots
        self._pending_writes: list[Callable[[], None] | None] = [None] * self.slots

        if self._use_real_cuda_streams:
            self.stream_h2d = torch.cuda.Stream(device=device)
            self.stream_compute = torch.cuda.Stream(device=device)
            self.stream_d2h = torch.cuda.Stream(device=device)
            for s in range(self.slots):
                self.ev_h2d_done[s] = torch.cuda.Event()
                self.ev_compute_in_done[s] = torch.cuda.Event()
                self.ev_compute_out_done[s] = torch.cuda.Event()
                self.ev_d2h_done[s] = torch.cuda.Event()

    def _check_caps(self, gpu_b: int, pinned_b: int) -> None:
        if gpu_b > self.peak_gpu_bytes:
            self.peak_gpu_bytes = gpu_b
        if pinned_b > self.peak_pinned_bytes:
            self.peak_pinned_bytes = pinned_b
        if self.vram_cap_bytes is not None and gpu_b > self.vram_cap_bytes:
            raise MemoryError(
                f"GPU arena+live usage {gpu_b} B exceeds vram_cap_bytes={self.vram_cap_bytes} B"
            )
        if self.ram_cap_bytes is not None and pinned_b > self.ram_cap_bytes:
            raise MemoryError(
                f"Host usage {pinned_b} B exceeds ram_cap_bytes={self.ram_cap_bytes} B"
            )

    def record_live_bytes(self, extra_gpu_bytes: int, extra_host_bytes: int = 0) -> None:
        self._check_caps(
            self.arena_gpu_bytes + max(0, extra_gpu_bytes),
            self.arena_pinned_bytes + max(0, extra_host_bytes),
        )

    def acquire_host_in_slot(self, slot_idx: int) -> Tensor:
        """Wait for any prior async H2D from host_in[s] before CPU preadv overwrites it (B02)!"""
        s = slot_idx % self.slots
        if self._use_real_cuda_streams and self._host_in_h2d_inflight[s]:
            self.ev_h2d_done[s].synchronize()
            self._host_in_h2d_inflight[s] = False
        return self.host_in[s]

    def load_tensor_to_slot(
        self,
        slot_idx: int,
        host_view: Tensor,
    ) -> Tensor:
        """Async H2D copy of a typed view backed by host_in[s] into gpu_in[s] with strict events (B02)."""
        s = slot_idx % self.slots
        nbytes = host_view.numel() * host_view.element_size()
        if nbytes > self.slot_bytes:
            raise ValueError(f"Tile size {nbytes} B exceeds slot_bytes={self.slot_bytes} B")
        if self._use_real_cuda_streams:
            if self._gpu_in_unreleased[s]:
                # Defensive guard: never overwrite an unreleased GPU input slot before compute finishes!
                self.mark_compute_in_done(s)
            with torch.cuda.stream(self.stream_h2d):
                if self._gpu_in_compute_recorded[s]:
                    self.stream_h2d.wait_event(self.ev_compute_in_done[s])
                if nbytes > 0:
                    self.gpu_in[s][:nbytes].copy_(self.host_in[s][:nbytes], non_blocking=True)
                self.ev_h2d_done[s].record(self.stream_h2d)
            self._host_in_h2d_inflight[s] = True
            self.stream_compute.wait_event(self.ev_h2d_done[s])
            self._gpu_in_unreleased[s] = True
            return self.gpu_in[s][:nbytes].view(host_view.dtype).view(host_view.shape)
        if nbytes > 0:
            self.gpu_in[s][:nbytes].copy_(self.host_in[s][:nbytes])
        return self.gpu_in[s][:nbytes].view(host_view.dtype).view(host_view.shape)

    def mark_compute_in_done(self, slot_idx: int) -> None:
        """Record GPU input-slot consumption completion on stream_compute (B02)."""
        s = slot_idx % self.slots
        if self._use_real_cuda_streams:
            self.ev_compute_in_done[s].record(self.stream_compute)
            self._gpu_in_compute_recorded[s] = True
            self._gpu_in_unreleased[s] = False

    @contextlib.contextmanager
    def use_input_slot(self, slot_idx: int, host_view: Tensor) -> Iterator[Tensor]:
        """Safe scoped H2D -> compute_stream view -> guaranteed ev_compute_in_done record (B02)."""
        g_view = self.load_tensor_to_slot(slot_idx, host_view)
        with self.compute_context():
            try:
                yield g_view
            finally:
                self.mark_compute_in_done(slot_idx)

    def synchronize_compute_to_current(self) -> None:
        """Join stream_compute into caller's current CUDA stream when crossing stream boundaries (B02)."""
        if self._use_real_cuda_streams:
            cur = torch.cuda.current_stream(self.device)
            if cur != self.stream_compute:
                cur.wait_stream(self.stream_compute)

    def enqueue_output_write(
        self,
        slot_idx: int,
        gpu_tensor: Tensor,
        write_fn: Callable[[Tensor, int], None],
    ) -> None:
        """Async D2H copy of compiled GPU tensor into host_out[s] and schedule SSD pwritev."""
        s = slot_idx % self.slots
        t_c = gpu_tensor.contiguous()
        nbytes = t_c.numel() * t_c.element_size()
        if nbytes > self.slot_bytes:
            raise ValueError(f"Output tile {nbytes} B exceeds slot_bytes={self.slot_bytes} B")
        if self._pending_writes[s] is not None:
            if self._use_real_cuda_streams:
                self.ev_d2h_done[s].synchronize()
            fn = self._pending_writes[s]
            self._pending_writes[s] = None
            assert fn is not None
            fn()

        if self._use_real_cuda_streams:
            # Ensure producer on caller's current stream finished writing gpu_tensor before stream_compute copies it (B02)!
            cur = torch.cuda.current_stream(self.device)
            if cur != self.stream_compute:
                self.stream_compute.wait_stream(cur)
            with torch.cuda.stream(self.stream_compute):
                if nbytes > 0:
                    self.gpu_out[s][:nbytes].copy_(t_c.reshape(-1).view(torch.uint8))
                self.ev_compute_out_done[s].record(self.stream_compute)
            with torch.cuda.stream(self.stream_d2h):
                self.stream_d2h.wait_event(self.ev_compute_out_done[s])
                if nbytes > 0:
                    self.host_out[s][:nbytes].copy_(self.gpu_out[s][:nbytes], non_blocking=True)
                self.ev_d2h_done[s].record(self.stream_d2h)
            self._pending_writes[s] = lambda _s=s, _nb=nbytes, _fn=write_fn: _fn(
                self.host_out[_s], _nb
            )
        else:
            if nbytes > 0:
                self.gpu_out[s][:nbytes].copy_(t_c.reshape(-1).view(torch.uint8))
                self.host_out[s][:nbytes].copy_(self.gpu_out[s][:nbytes])
            write_fn(self.host_out[s], nbytes)

    def drain_outputs(self) -> None:
        """Flush all pending async D2H -> SSD pwritev writes cleanly."""
        for s in range(self.slots):
            if self._pending_writes[s] is not None:
                if self._use_real_cuda_streams:
                    self.ev_d2h_done[s].synchronize()
                fn = self._pending_writes[s]
                self._pending_writes[s] = None
                assert fn is not None
                fn()

    @contextlib.contextmanager
    def compute_context(self) -> Iterator[None]:
        if self._use_real_cuda_streams:
            # Establish caller->compute stream dependency BEFORE first consumption on stream_compute (B02)!
            cur = torch.cuda.current_stream(self.device)
            if cur != self.stream_compute:
                self.stream_compute.wait_stream(cur)
            with torch.cuda.stream(self.stream_compute):
                yield
        else:
            yield


# ============================================================================
# SECTION 4: 100% Pure-GPU Low-Memory Exact Solvers (#666 Hard Rule)
# ============================================================================

_EPS64: float = float(torch.finfo(torch.float64).eps)


def _rms_norm_device_v80(
    x: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
    *,
    cast_before_gain: bool = True,
) -> Tensor:
    """Exact Qwen2-compatible RMSNorm purely on device (zero host syncs)."""
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    normed = x_f32 * inv_rms
    if cast_before_gain:
        return normed.to(orig_dtype) * weight.to(orig_dtype)
    return (normed * weight.to(torch.float32)).to(orig_dtype)


def _device_spd_cholesky_solve_f64(
    mat: Tensor,
    rhs: Tensor,
    *,
    min_pivot: float = 1e-5,
    rel_tol: float = 1e-6,
    sym_tol: float = 1e-6,
    max_eq_cond: float = 1e10,
) -> tuple[Tensor, Tensor]:
    """Fail-closed overflow/underflow-safe equilibrated SPD Cholesky solver in FP64 (B03/B06, 0 syncs).

    Pre-normalizes by ``m_scale = |M|_max`` and ``b_scale = |B|_max`` BEFORE taking Frobenius norms
    so neither ``2^520 * [[2,4],[-4,2]]`` (overflow) nor ``2^-125 * [[2,4],[-4,2]]`` (underflow)
    can produce ``inf <= inf`` or absolute-floor false certification, and immediately releases dead
    ``[N, N]`` temporaries to bound concurrent GPU working memory (B03).
    """
    m64 = mat.to(torch.float64)
    b64 = rhs.to(torch.float64)
    if m64.ndim != 2 or m64.shape[0] != m64.shape[1]:
        raise ValueError(f"mat must be square 2D, got {tuple(m64.shape)}")
    n = m64.shape[0]
    if b64.ndim != 2 or b64.shape[0] != n:
        raise ValueError(f"rhs must have shape [{n}, K], got {tuple(b64.shape)}")
    dev = m64.device
    finite_in = torch.isfinite(m64).all() & torch.isfinite(b64).all()
    eye = torch.eye(n, dtype=torch.float64, device=dev)
    m64_safe = torch.where(finite_in, m64, eye)
    b64_safe = torch.where(finite_in, b64, torch.zeros_like(b64))

    # Overflow/underflow-proof scale normalization BEFORE squaring/Frobenius norms (B06!)
    m_scale = m64_safe.abs().amax()
    scale_ok = finite_in & torch.isfinite(m_scale) & (m_scale > 0.0)
    safe_m_scale = torch.where(scale_ok, m_scale, torch.ones_like(m_scale))
    m_unit = m64_safe / safe_m_scale
    del m64_safe

    b_scale = b64_safe.abs().amax()
    b_nonzero = b_scale > 0.0
    safe_b_scale = torch.where(b_nonzero & torch.isfinite(b_scale), b_scale, torch.ones_like(b_scale))
    b_unit = torch.where(b_nonzero, b64_safe / safe_b_scale, torch.zeros_like(b64_safe))
    del b64_safe

    # Pure scale-relative symmetry verification on unit-scaled matrix (ZERO overflow & ZERO 1e-30 floor, B06!)
    asym_norm = torch.linalg.vector_norm(m_unit - m_unit.transpose(0, 1))
    m_norm_raw = torch.linalg.vector_norm(m_unit)
    sym_ok = (
        scale_ok
        & torch.isfinite(asym_norm)
        & torch.isfinite(m_norm_raw)
        & (m_norm_raw > 0.0)
        & (asym_norm <= float(sym_tol) * m_norm_raw)
    )
    m_sym = 0.5 * (m_unit + m_unit.transpose(0, 1))

    diag = torch.diagonal(m_sym)
    diag_pos = (diag > 0.0).all()
    safe_diag = torch.where(sym_ok & (diag > 0.0), diag, torch.ones_like(diag))
    inv_sd = torch.rsqrt(safe_diag)
    m_eq = m_sym * inv_sd.unsqueeze(1) * inv_sd.unsqueeze(0)
    m_eq = torch.where(sym_ok & diag_pos, 0.5 * (m_eq + m_eq.transpose(0, 1)), eye)
    m_eq_norm = torch.linalg.vector_norm(m_eq)

    l_eq, info_eq = torch.linalg.cholesky_ex(m_eq)
    del m_eq
    l_eq_ok = (
        sym_ok
        & diag_pos
        & (info_eq == 0)
        & torch.isfinite(l_eq).all()
        & (torch.diagonal(l_eq).amin() >= float(min_pivot))
    )
    l_eq = torch.where(l_eq_ok, l_eq, eye)
    m_eq_inv = torch.cholesky_solve(eye, l_eq)
    del l_eq
    cond_eq_est = torch.linalg.vector_norm(m_eq_inv) * m_eq_norm
    eq_ok = l_eq_ok & torch.isfinite(m_eq_inv).all() & torch.isfinite(cond_eq_est) & (cond_eq_est <= float(max_eq_cond))
    del m_eq_inv

    m_sym = torch.where(eq_ok, m_sym, eye)
    b_u_safe = torch.where(eq_ok, b_unit, torch.zeros_like(b_unit))
    l_mat, info = torch.linalg.cholesky_ex(m_sym)
    del m_sym
    chol_ok = eq_ok & (info == 0) & torch.isfinite(l_mat).all() & (torch.diagonal(l_mat).amin() > 0.0)
    l_mat = torch.where(chol_ok, l_mat, eye)
    del eye
    x_unit = torch.cholesky_solve(b_u_safe, l_mat)
    del l_mat

    # Pure unit-scale RHS-only residual check against unsymmetrized m_unit (ZERO overflow on 2^520, B06!)
    res_unit = torch.linalg.vector_norm(m_unit @ x_unit - b_u_safe)
    b_u_norm = torch.linalg.vector_norm(b_u_safe)
    del m_unit, b_unit, b_u_safe
    rel_ok = (
        torch.isfinite(res_unit)
        & torch.isfinite(b_u_norm)
        & torch.where(b_nonzero, res_unit <= float(rel_tol) * b_u_norm, res_unit == 0.0)
    )
    x = torch.where(b_nonzero, x_unit * (safe_b_scale / safe_m_scale), torch.zeros_like(x_unit))
    ok = chol_ok & torch.isfinite(x_unit).all() & torch.isfinite(x).all() & rel_ok
    return torch.where(ok, x, torch.zeros_like(b64)), ok


def tiled_dual_ridge_and_woodbury_obs_v80(
    a_tiles: Sequence[Tensor],
    y_target: Tensor,
    *,
    ridge_mu: float,
    w_down_tiles: Sequence[Tensor] | None = None,
    w_down_norm_sq_tiles: Sequence[Tensor] | None = None,
    fisher_diag: Tensor | None = None,
    min_pivot: float = 1e-5,
    compute_w_ridge: bool = True,
    woodbury_cancel_tol: float = 1e-10,
) -> dict[str, Any]:
    """Exact tiled Dual Ridge (OOC48) & Woodbury OBS diagonal (OOC51) in O(N_cal^2) VRAM.

    Never materializes an ``f x f`` Gram matrix or inverse! Fails closed on severe Woodbury
    cancellation ``1 - a^T K a <= woodbury_cancel_tol`` or nonfinite down-projection / Fisher
    inputs (B08), and skips allocating ``w_ridge_tiles`` when ``compute_w_ridge=False`` (B04).
    """
    mu = _validate_float(ridge_mu, "ridge_mu", min_val=0.0, strict_min=True)
    if len(a_tiles) == 0:
        raise ValueError("a_tiles must be non-empty")
    if y_target.ndim != 2:
        raise ValueError(f"y_target must be 2D [N_cal, d_out], got {tuple(y_target.shape)}")
    n_cal, d_out = y_target.shape
    dev = y_target.device
    if w_down_tiles is not None and len(w_down_tiles) != len(a_tiles):
        raise ValueError("w_down_tiles length must match a_tiles length")
    if w_down_norm_sq_tiles is not None and len(w_down_norm_sq_tiles) != len(a_tiles):
        raise ValueError("w_down_norm_sq_tiles length must match a_tiles length")

    g_dual = torch.zeros((n_cal, n_cal), dtype=torch.float64, device=dev)
    inputs_finite = torch.isfinite(y_target).all()
    for t_idx, a_t in enumerate(a_tiles):
        if a_t.ndim != 2 or a_t.shape[0] != n_cal:
            raise ValueError(
                f"a_tiles[{t_idx}] must have shape [{n_cal}, f_t], got {tuple(a_t.shape)}"
            )
        a64 = a_t.to(torch.float64)
        inputs_finite = inputs_finite & torch.isfinite(a64).all()
        g_dual = g_dual + (a64 @ a64.transpose(0, 1))

    eye_n = torch.eye(n_cal, dtype=torch.float64, device=dev)
    m_dual = g_dual + mu * eye_n
    del g_dual
    y64 = y_target.to(torch.float64)
    if compute_w_ridge:
        rhs_cat = torch.cat([y64, eye_n], dim=1)
        sol_cat, solve_ok = _device_spd_cholesky_solve_f64(m_dual, rhs_cat, min_pivot=min_pivot)
        del rhs_cat
        dual_u = sol_cat[:, :d_out].clone()
        dual_k = sol_cat[:, d_out:].clone()
        del sol_cat
    else:
        dual_k, solve_ok = _device_spd_cholesky_solve_f64(m_dual, eye_n, min_pivot=min_pivot)
        dual_u = torch.zeros((n_cal, d_out), dtype=torch.float64, device=dev)

    ok = inputs_finite & solve_ok
    if fisher_diag is not None:
        if fisher_diag.ndim != 1 or fisher_diag.shape[0] != d_out:
            raise ValueError(f"fisher_diag must have shape [{d_out}], got {tuple(fisher_diag.shape)}")
        fw_raw = fisher_diag.to(torch.float64)
        ok = ok & torch.isfinite(fw_raw).all() & (fw_raw >= 0.0).all()
        fw = fw_raw.clamp_min(0.0)
    else:
        fw = torch.ones((d_out,), dtype=torch.float64, device=dev)

    w_ridge_tiles: list[Tensor] = []
    h_inv_diag_tiles: list[Tensor] = []
    salience_tiles: list[Tensor] = []
    inv_mu = 1.0 / mu
    ok = ok & math.isfinite(inv_mu)
    # Scale-aware Woodbury cancellation floor: reject 1 - a^T K a whenever condition-scaled FP64
    # rounding dominates (catches A=[[1,0],[1,0]], mu=1e-8 49% error & mu=1e-310 Inf, B08!)
    cond_k_est = torch.linalg.vector_norm(dual_k) * torch.linalg.vector_norm(m_dual)
    cancel_thresh = torch.maximum(
        torch.full((), float(woodbury_cancel_tol), dtype=torch.float64, device=dev),
        1e5 * _EPS64 * cond_k_est,
    )
    ok = ok & torch.isfinite(cond_k_est)
    for t_idx, a_t in enumerate(a_tiles):
        a64 = a_t.to(torch.float64)
        ka_t = dual_k @ a64
        quad_t = (a64 * ka_t).sum(dim=0)
        one_minus_q = 1.0 - quad_t
        cancel_ok = torch.isfinite(one_minus_q).all() & (one_minus_q > cancel_thresh).all()
        # No arbitrary 1e-30 / 1e-300 clamp distorting large-mu saliences (e.g. mu=2^115, B08!)
        h_inv_t = one_minus_q * inv_mu
        h_inv_ok = cancel_ok & torch.isfinite(h_inv_t).all() & (h_inv_t > 0.0).all()
        ok = ok & h_inv_ok
        safe_h_inv = torch.where(h_inv_t > 0.0, h_inv_t, torch.ones_like(h_inv_t))
        h_inv_diag_tiles.append(h_inv_t)

        if compute_w_ridge:
            w_t = dual_u.transpose(0, 1) @ a64
            ok = ok & torch.isfinite(w_t).all()
            w_ridge_tiles.append(w_t)

        if w_down_tiles is not None:
            wd_t = w_down_tiles[t_idx].to(torch.float64)
            if wd_t.shape != (d_out, a64.shape[1]):
                raise ValueError(
                    f"w_down_tiles[{t_idx}] shape {tuple(wd_t.shape)} != ({d_out}, {a64.shape[1]})"
                )
            norm_sq = (wd_t.pow(2) * fw.unsqueeze(1)).sum(dim=0)
            sal_t = norm_sq / safe_h_inv
            ok = ok & torch.isfinite(wd_t).all() & torch.isfinite(sal_t).all()
            salience_tiles.append(sal_t)
        elif w_down_norm_sq_tiles is not None:
            norm_sq = w_down_norm_sq_tiles[t_idx].to(torch.float64)
            sal_t = norm_sq / safe_h_inv
            ok = ok & torch.isfinite(norm_sq).all() & (norm_sq >= 0.0).all() & torch.isfinite(sal_t).all()
            salience_tiles.append(sal_t)

    # Mask outputs deterministically on any failure (pure device, zero host sync!)
    w_ridge_out = [torch.where(ok, wt, torch.zeros_like(wt)) for wt in w_ridge_tiles] if compute_w_ridge else None
    h_inv_out = [torch.where(ok, ht, torch.full_like(ht, inv_mu)) for ht in h_inv_diag_tiles]
    sal_out = (
        [torch.where(ok, st, torch.zeros_like(st)) for st in salience_tiles]
        if (w_down_tiles is not None or w_down_norm_sq_tiles is not None)
        else None
    )
    return {
        "w_ridge_tiles": w_ridge_out,
        "h_inv_diag_tiles": h_inv_out,
        "salience_tiles": sal_out,
        "dual_u": torch.where(ok, dual_u, torch.zeros_like(dual_u)),
        "dual_k": torch.where(ok, dual_k, torch.zeros_like(dual_k)),
        "ok": ok,
    }


def block_schur_solve_v80(
    p_block: Tensor,
    q_block: Tensor,
    d_block: Tensor,
    u_rhs: Tensor,
    v_rhs: Tensor,
    *,
    min_pivot: float = 1e-5,
    min_schur_diag_ratio: float = 1e-8,
    rel_tol: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact Block-Schur elimination solver (Lean OOC52) in FP64 (100% pure device, B07).

    Solves ``[[P, Q], [Q^T, D]] [X; Y] = [U; V]`` via Schur complement ``S = D - Q^T P^{-1} Q``,
    verifies Schur diagonal scale relative to ``D``, and certifies BOTH original coupled block
    equations ``||P X + Q Y - U||_F`` and ``||Q^T X + D Y - V||_F`` fail-closed!
    """
    p64 = p_block.to(torch.float64)
    q64 = q_block.to(torch.float64)
    d64 = d_block.to(torch.float64)
    u64 = u_rhs.to(torch.float64)
    v64 = v_rhs.to(torch.float64)
    n_p = p64.shape[0]
    n_d = d64.shape[0]
    k_rhs = u64.shape[1]
    if q64.shape != (n_p, n_d) or d64.shape != (n_d, n_d) or u64.shape[0] != n_p or v64.shape != (n_d, k_rhs):
        raise ValueError("Incompatible block_schur_solve_v80 dimensions")

    eye_p = torch.eye(n_p, dtype=torch.float64, device=p64.device)
    rhs_p = torch.cat([q64, u64, eye_p], dim=1)
    sol_p, ok_p = _device_spd_cholesky_solve_f64(p64, rhs_p, min_pivot=min_pivot, rel_tol=rel_tol)
    p_inv_q = sol_p[:, :n_d]
    p_inv_u = sol_p[:, n_d : n_d + k_rhs]
    p_inv = sol_p[:, n_d + k_rhs :]

    d_diag = torch.diagonal(d64)
    d_norm = torch.linalg.vector_norm(d64)
    d_asym = torch.linalg.vector_norm(d64 - d64.transpose(0, 1))
    d_sym_ok = torch.isfinite(d64).all() & (d_norm > 0.0) & (d_asym <= 1e-6 * d_norm) & (d_diag > 0.0).all()

    # Scale Schur diagonal & raw Cholesky pivot floor by cond(P) * (||D|| + ||Q||^2 / min_diag(P))
    # (catches BOTH b=8192 singular witness AND rank-1 Schur S = delta * [[1,1],[1,1]], B07!)
    p_norm = torch.linalg.vector_norm(p64)
    q_norm = torch.linalg.vector_norm(q64)
    cond_p_est = torch.linalg.vector_norm(p_inv) * p_norm
    blk_scale = torch.maximum(torch.maximum(p_norm, q_norm), d_norm)
    p_min_diag = torch.diagonal(p64).amin().clamp_min(1e-300)
    schur_pert_scale = d_norm + (q_norm * q_norm) / p_min_diag
    schur_noise_floor = 1e3 * _EPS64 * cond_p_est * blk_scale
    schur_eig_floor = 1e4 * _EPS64 * cond_p_est * torch.maximum(blk_scale, schur_pert_scale)

    schur = d64 - q64.transpose(0, 1) @ p_inv_q
    schur_sym = 0.5 * (schur + schur.transpose(0, 1))
    l_s_raw, info_s_raw = torch.linalg.cholesky_ex(schur_sym)
    min_piv_sq = torch.diagonal(l_s_raw).amin().pow(2)
    schur_min_req = torch.maximum(float(min_schur_diag_ratio) * d_diag, schur_noise_floor)
    schur_rank_ok = (
        (info_s_raw == 0)
        & torch.isfinite(min_piv_sq)
        & torch.isfinite(schur_eig_floor)
        & (min_piv_sq > schur_eig_floor)
        & (min_piv_sq > float(min_schur_diag_ratio) * d_diag.amin())
    )
    schur_scale_ok = (
        d_sym_ok
        & torch.isfinite(p_norm)
        & torch.isfinite(q_norm)
        & torch.isfinite(d_norm)
        & torch.isfinite(cond_p_est)
        & (torch.diagonal(schur) >= schur_min_req).all()
        & schur_rank_ok
    )
    schur_rhs = v64 - q64.transpose(0, 1) @ p_inv_u
    y_sol, ok_s = _device_spd_cholesky_solve_f64(schur, schur_rhs, min_pivot=min_pivot, rel_tol=rel_tol)
    x_sol = p_inv_u - p_inv_q @ y_sol

    # Certify BOTH original coupled block equations (overflow-safe finite RHS-only residual!)
    res1 = torch.linalg.vector_norm(p64 @ x_sol + q64 @ y_sol - u64)
    res2 = torch.linalg.vector_norm(q64.transpose(0, 1) @ x_sol + d64 @ y_sol - v64)
    rhs_norm = torch.linalg.vector_norm(u64) + torch.linalg.vector_norm(v64)
    coupled_ok = (
        torch.isfinite(res1)
        & torch.isfinite(res2)
        & torch.isfinite(rhs_norm)
        & torch.where(
            rhs_norm > 0.0,
            (res1 <= float(rel_tol) * rhs_norm) & (res2 <= float(rel_tol) * rhs_norm),
            (res1 == 0.0) & (res2 == 0.0),
        )
    )

    ok = ok_p & schur_scale_ok & ok_s & coupled_ok & torch.isfinite(x_sol).all() & torch.isfinite(y_sol).all()
    return (
        torch.where(ok, x_sol, torch.zeros_like(u64)),
        torch.where(ok, y_sol, torch.zeros_like(v64)),
        ok,
    )


def _sym_eig_jacobi_device_f64(
    mat: Tensor,
    *,
    sweeps: int = 12,
) -> tuple[Tensor, Tensor, Tensor]:
    """Scale-normalized parallel Brent-Luk cyclic Jacobi symmetric eigensolver (100% pure device).

    Zero ``linalg.eigh`` / ``svd`` / ``qr`` calls and zero host syncs (#666 pure).
    Returns ``(eigvals_desc [n], eigvecs [n, n], ok_bool_tensor)``.
    """
    n_sw = _validate_int(sweeps, "sweeps", min_val=1)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"mat must be square 2D, got {tuple(mat.shape)}")
    n = mat.shape[0]
    dev = mat.device
    a_in = 0.5 * (mat.to(torch.float64) + mat.to(torch.float64).transpose(0, 1))
    finite_in = torch.isfinite(a_in).all()
    if n == 0:
        return (
            torch.empty((0,), dtype=torch.float64, device=dev),
            torch.empty((0, 0), dtype=torch.float64, device=dev),
            finite_in,
        )
    if n == 1:
        val = torch.where(finite_in, a_in[0, 0:1], torch.zeros((1,), dtype=torch.float64, device=dev))
        vec = torch.ones((1, 1), dtype=torch.float64, device=dev)
        return val, vec, finite_in

    a_clean = torch.where(finite_in, a_in, torch.zeros_like(a_in))
    scale = a_clean.abs().amax()
    nonzero = scale > 0.0
    safe_scale = torch.where(nonzero, scale, torch.ones_like(scale))
    a_scaled = a_clean / safe_scale

    # Pad to even dimension m for round-robin disjoint pairs
    m = n + (n & 1)
    if m > n:
        a = torch.zeros((m, m), dtype=torch.float64, device=dev)
        a[:n, :n] = a_scaled
    else:
        a = a_scaled.clone()
    v = torch.eye(m, dtype=torch.float64, device=dev)

    half = m // 2
    # Pure-device round-robin disjoint-pair schedule (zero Python-list H2D transfers!)
    ring = torch.arange(m, dtype=torch.long, device=dev)
    round_tensors: list[tuple[Tensor, Tensor]] = []
    for _ in range(m - 1):
        left = ring[:half]
        right = torch.flip(ring[half:], dims=(0,))
        p_idx = torch.minimum(left, right)
        q_idx = torch.maximum(left, right)
        round_tensors.append((p_idx, q_idx))
        ring = torch.cat([ring[:1], ring[-1:], ring[1:-1]], dim=0)

    for _ in range(n_sw):
        for p_idx, q_idx in round_tensors:
            app = a[p_idx, p_idx]
            aqq = a[q_idx, q_idx]
            apq = a[p_idx, q_idx]
            # Mask out dummy padded index if m > n
            active = (p_idx < n) & (q_idx < n) & (apq.abs() > 1e-15)
            safe_apq = torch.where(active, apq, torch.ones_like(apq))
            tau = (aqq - app) / (2.0 * safe_apq)
            t_rot = torch.where(
                tau >= 0.0,
                1.0 / (tau + torch.sqrt(1.0 + tau * tau)),
                -1.0 / (-tau + torch.sqrt(1.0 + tau * tau)),
            )
            t_rot = torch.where(active, t_rot, torch.zeros_like(t_rot))
            c = torch.rsqrt(1.0 + t_rot * t_rot)
            s = t_rot * c

            # Vectorized row & column Givens updates across all half disjoint pairs!
            a_p_rows = a.index_select(0, p_idx)
            a_q_rows = a.index_select(0, q_idx)
            new_p_rows = c.unsqueeze(1) * a_p_rows - s.unsqueeze(1) * a_q_rows
            new_q_rows = s.unsqueeze(1) * a_p_rows + c.unsqueeze(1) * a_q_rows
            a.index_copy_(0, p_idx, new_p_rows)
            a.index_copy_(0, q_idx, new_q_rows)

            a_p_cols = a.index_select(1, p_idx)
            a_q_cols = a.index_select(1, q_idx)
            new_p_cols = a_p_cols * c.unsqueeze(0) - a_q_cols * s.unsqueeze(0)
            new_q_cols = a_p_cols * s.unsqueeze(0) + a_q_cols * c.unsqueeze(0)
            a.index_copy_(1, p_idx, new_p_cols)
            a.index_copy_(1, q_idx, new_q_cols)

            # Enforce exact symmetry and zero off-diagonal pivot pairs
            a[p_idx, q_idx] = 0.0
            a[q_idx, p_idx] = 0.0

            v_p = v.index_select(1, p_idx)
            v_q = v.index_select(1, q_idx)
            v.index_copy_(1, p_idx, v_p * c.unsqueeze(0) - v_q * s.unsqueeze(0))
            v.index_copy_(1, q_idx, v_p * s.unsqueeze(0) + v_q * c.unsqueeze(0))

    a_sub = a[:n, :n]
    v_sub = v[:n, :n]
    eigvals = torch.diagonal(a_sub) * torch.where(nonzero, scale, torch.zeros_like(scale))
    order = torch.argsort(eigvals, descending=True)
    eigvals = eigvals.index_select(0, order)
    eigvecs = v_sub.index_select(1, order)
    # Verify orthogonality & residual purely on device
    off_norm = torch.linalg.vector_norm(a_sub - torch.diag(torch.diagonal(a_sub)))
    orth_err = torch.linalg.vector_norm(
        eigvecs.transpose(0, 1) @ eigvecs - torch.eye(n, dtype=torch.float64, device=dev)
    )
    ok = (
        finite_in
        & torch.isfinite(eigvals).all()
        & torch.isfinite(eigvecs).all()
        & (off_norm <= 1e-6 * float(n))
        & (orth_err <= 1e-6 * float(n))
    )
    return eigvals, eigvecs, ok


def _apply_rope_device_v80(
    q: Tensor,
    k: Tensor,
    *,
    rope_theta: float = 1_000_000.0,
    rope_linear_factor: float = 1.0,
    positions: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Standard NeoX half-split RoPE purely on device with linear scaling support (B14)."""
    bsz, _, seq_len, head_dim = q.shape
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    lin_fac = _validate_float(rope_linear_factor, "rope_linear_factor", min_val=0.0, strict_min=True)
    dev = q.device
    half = head_dim // 2
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=dev) / float(head_dim))
    )
    if positions is None:
        pos = torch.arange(seq_len, dtype=torch.float32, device=dev).unsqueeze(0).expand(bsz, -1)
    else:
        pos = positions.to(dtype=torch.float32, device=dev)
    if lin_fac != 1.0:
        pos = pos / float(lin_fac)
    freqs = pos.unsqueeze(-1) * inv_freq.view(1, 1, half)
    cos = torch.cos(freqs).unsqueeze(1)
    sin = torch.sin(freqs).unsqueeze(1)

    def _rot(t: Tensor) -> Tensor:
        t32 = t.to(torch.float32)
        t1 = t32[..., :half]
        t2 = t32[..., half:]
        out = torch.cat([t1 * cos - t2 * sin, t2 * cos + t1 * sin], dim=-1)
        return out.to(t.dtype)

    return _rot(q), _rot(k)


def _tiled_causal_gqa_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    q_chunk: int = 16,
    k_chunk: int = 16,
    doc_ids: Tensor | None = None,
) -> Tensor:
    """Strictly sub-quadratic tiled causal GQA with online FP64 softmax & future-NaN isolation.

    Guarantees ``q_chunk < T`` and ``k_chunk < T`` when ``T > 1`` so ``[B, H, T, T]`` is NEVER
    allocated (#666 / #786), and zeroes masked V entries BEFORE matmul so future/foreign-doc NaNs
    never leak across FP16/BF16/FP32/FP64.
    """
    bsz, n_heads, seq_len, head_dim = q.shape
    n_kv = k.shape[1]
    if n_heads % n_kv != 0:
        raise ValueError(f"n_heads={n_heads} not divisible by n_kv={n_kv}")
    repeat_factor = n_heads // n_kv
    orig_dtype = q.dtype
    dev = q.device

    if seq_len > 1:
        qc = min(_validate_int(q_chunk, "q_chunk", min_val=1), seq_len - 1)
        kc = min(_validate_int(k_chunk, "k_chunk", min_val=1), seq_len - 1)
    else:
        qc = 1
        kc = 1

    scale = 1.0 / math.sqrt(float(head_dim))
    if repeat_factor > 1:
        k_exp = k.unsqueeze(2).expand(bsz, n_kv, repeat_factor, seq_len, head_dim).reshape(
            bsz, n_heads, seq_len, head_dim
        )
        v_exp = v.unsqueeze(2).expand(bsz, n_kv, repeat_factor, seq_len, head_dim).reshape(
            bsz, n_heads, seq_len, head_dim
        )
    else:
        k_exp = k
        v_exp = v

    out_chunks: list[Tensor] = []
    for qs in range(0, seq_len, qc):
        qe = min(seq_len, qs + qc)
        q_len = qe - qs
        q_blk = q[:, :, qs:qe, :].to(torch.float64)
        q_pos = torch.arange(qs, qe, device=dev).view(1, 1, q_len, 1)
        q_doc = doc_ids[:, qs:qe].view(bsz, 1, q_len, 1) if doc_ids is not None else None

        m_running = torch.full((bsz, n_heads, q_len, 1), -float("inf"), dtype=torch.float64, device=dev)
        l_running = torch.zeros((bsz, n_heads, q_len, 1), dtype=torch.float64, device=dev)
        acc = torch.zeros((bsz, n_heads, q_len, head_dim), dtype=torch.float64, device=dev)
        row_has_nan = torch.zeros((bsz, n_heads, q_len, 1), dtype=torch.bool, device=dev)

        for ks in range(0, qe, kc):
            ke = min(qe, ks + kc)
            k_len = ke - ks
            k_pos = torch.arange(ks, ke, device=dev).view(1, 1, 1, k_len)
            valid = k_pos <= q_pos
            if q_doc is not None and doc_ids is not None:
                k_doc = doc_ids[:, ks:ke].view(bsz, 1, 1, k_len)
                valid = valid & (q_doc == k_doc)

            # Pure-GEMM NaN-isolated K/V handling (zero 0*NaN cross-doc/future leak, zero 5D allocs!):
            k_blk_raw = k_exp[:, :, ks:ke, :].to(torch.float64)
            v_blk_raw = v_exp[:, :, ks:ke, :].to(torch.float64)
            k_finite = torch.isfinite(k_blk_raw)
            v_finite = torch.isfinite(v_blk_raw)
            k_clean = torch.where(k_finite, k_blk_raw, torch.zeros_like(k_blk_raw))
            v_clean = torch.where(v_finite, v_blk_raw, torch.zeros_like(v_blk_raw))

            scores = torch.matmul(q_blk, k_clean.transpose(-1, -2)) * scale
            k_bad_tok = (~k_finite).any(dim=-1).unsqueeze(2)  # [B, H, 1, k_len]
            row_has_nan = row_has_nan | (valid & (k_bad_tok | torch.isnan(scores))).any(dim=-1, keepdim=True)
            scores = torch.where(valid & k_bad_tok, torch.full_like(scores, float("nan")), scores)
            scores = torch.where(valid, scores, torch.full_like(scores, -float("inf")))

            blk_max = scores.amax(dim=-1, keepdim=True)
            has_valid = torch.isfinite(blk_max)
            m_new = torch.where(has_valid, torch.maximum(m_running, blk_max), m_running)

            exp_old = torch.where(
                torch.isfinite(m_running) & torch.isfinite(m_new),
                torch.exp(m_running - m_new),
                torch.zeros_like(m_running),
            )
            p_blk = torch.where(
                valid & torch.isfinite(m_new),
                torch.exp(scores - torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))),
                torch.zeros_like(scores),
            )
            # Propagate NaN strictly by causal+doc valid mask (tile-partition independent, B11!)
            v_blk_acc = torch.matmul(p_blk, v_clean)
            attended_bad_v = (
                torch.matmul(valid.to(torch.float64), (~v_finite).to(torch.float64)) > 0.0
            )
            v_blk_acc = torch.where(attended_bad_v, torch.full_like(v_blk_acc, float("nan")), v_blk_acc)

            l_running = l_running * exp_old + p_blk.sum(dim=-1, keepdim=True)
            acc = acc * exp_old + v_blk_acc
            m_running = m_new

        out_blk = acc / l_running.clamp_min(1e-30)
        out_blk = torch.where(row_has_nan, torch.full_like(out_blk, float("nan")), out_blk)
        out_chunks.append(out_blk.to(orig_dtype))

    return torch.cat(out_chunks, dim=2)


def _deterministic_topk_merge_device_v80(
    top_vals: Tensor,
    top_idx: Tensor,
    new_vals: Tensor,
    new_idx: Tensor,
    k_act: int,
) -> tuple[Tensor, Tensor]:
    """Deterministic partition-independent top-k merge breaking ties by smallest expert_id (B13).

    Sorts candidates by ``expert_id`` ASC first, then stable-sorts by ``score`` DESC so exact ties
    ALWAYS select the smallest ``expert_id`` regardless of ``E_tile = 1, 2, ..., E``!
    """
    cand_v = torch.cat([top_vals, new_vals], dim=-1)
    cand_i = torch.cat([top_idx, new_idx], dim=-1)
    ord_id = torch.argsort(cand_i, dim=-1, stable=True)
    v_by_id = torch.gather(cand_v, 1, ord_id)
    i_by_id = torch.gather(cand_i, 1, ord_id)
    v_sorted, ord_v = torch.sort(v_by_id, dim=-1, descending=True, stable=True)
    i_sorted = torch.gather(i_by_id, 1, ord_v)
    return v_sorted[:, :k_act], i_sorted[:, :k_act]


def moe_expert_tile_forward_device_v80(
    x: Tensor,
    router_weight: Tensor | Callable[[], Iterator[tuple[int, int, Tensor]]],
    expert_tiles: Iterable[tuple[int, int, Tensor, Tensor, Tensor]],
    *,
    topk: int,
    router_tile_e: int | None = None,
    num_experts: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Pure-GPU O(E_tile) VRAM MoE expert-tile forward with deterministic tie-breaking (OOC25/B13).

    Accepts either a ``[E, d]`` tensor or a lazy router-tile generator ``() -> Iterator[(e0, e1, rw_tile)]``
    (strictly ``O(E_tile * d)`` router weight memory!), breaks exact router ties deterministically by
    smallest ``expert_id`` (partition-independent across all ``E_tile``!), rejects empty expert
    iterators fail-closed, and masks unrouted outputs BEFORE weighting (zero unrouted NaN leak!).
    """
    k_act = _validate_int(topk, "topk", min_val=1)
    orig_dtype = x.dtype
    m_tok = x.shape[0]
    dev = x.device
    x64 = x.to(torch.float64)

    top_vals = torch.full((m_tok, k_act), -float("inf"), dtype=torch.float64, device=dev)
    top_idx = torch.full((m_tok, k_act), 1 << 60, dtype=torch.long, device=dev)

    if isinstance(router_weight, Tensor):
        n_exp = router_weight.shape[0]
        if k_act > n_exp:
            raise ValueError(f"topk={k_act} exceeds num_experts={n_exp}")
        r_tile = (
            _validate_int(router_tile_e, "router_tile_e", min_val=1, max_val=n_exp)
            if router_tile_e is not None
            else min(n_exp, max(k_act, 16))
        )
        for e0 in range(0, n_exp, r_tile):
            e1 = min(n_exp, e0 + r_tile)
            rw_t = router_weight[e0:e1].to(torch.float64)
            logits_t = x64 @ rw_t.transpose(0, 1)
            idx_t = torch.arange(e0, e1, dtype=torch.long, device=dev).unsqueeze(0).expand(m_tok, -1)
            top_vals, top_idx = _deterministic_topk_merge_device_v80(top_vals, top_idx, logits_t, idx_t, k_act)
    else:
        seen_e = 0
        for e0, e1, rw_tile in router_weight():
            seen_e += (e1 - e0)
            logits_t = x64 @ rw_tile.to(torch.float64).transpose(0, 1)
            idx_t = torch.arange(e0, e1, dtype=torch.long, device=dev).unsqueeze(0).expand(m_tok, -1)
            top_vals, top_idx = _deterministic_topk_merge_device_v80(top_vals, top_idx, logits_t, idx_t, k_act)
        if seen_e < k_act:
            raise ValueError(f"Router tile iterator yielded {seen_e} experts < topk={k_act}")

    top_w = F.softmax(top_vals, dim=-1)
    expert_sorted_perm = torch.argsort(top_idx.reshape(-1), stable=True)

    out64 = torch.zeros_like(x64)
    saw_any = False
    for e_start, e_end, wg_tile, wu_tile, wd_tile in expert_tiles:
        saw_any = True
        n_e = e_end - e_start
        for local_e in range(n_e):
            eid = e_start + local_e
            mask_e = top_idx == eid
            has_route = mask_e.any(dim=-1, keepdim=True)  # [M, 1]
            w_tok = torch.where(mask_e, top_w, torch.zeros_like(top_w)).sum(dim=-1, keepdim=True)
            wg = wg_tile[local_e].to(torch.float64)
            wu = wu_tile[local_e].to(torch.float64)
            wd = wd_tile[local_e].to(torch.float64)
            h_gate = x64 @ wg.transpose(0, 1)
            h_up = x64 @ wu.transpose(0, 1)
            h_act = F.silu(h_gate) * h_up
            y_e = h_act @ wd.transpose(0, 1)
            # Zero unrouted tokens BEFORE multiplying by w_tok so unrouted NaN never leaks (B13)!
            y_safe = torch.where(has_route, y_e, torch.zeros_like(y_e))
            out64 = out64 + torch.where(has_route, w_tok * y_safe, torch.zeros_like(y_safe))
    if not saw_any:
        raise ValueError("expert_tiles yielded zero tiles")
    return out64.to(orig_dtype), expert_sorted_perm


def vocab_row_tile_svd_and_compile_v80(
    vocab_tile_iter_fn: Callable[[], Iterator[tuple[int, int, Tensor]]],
    *,
    vocab_size: int,
    hidden_dim: int,
    head_size: int,
    tail_rank: int,
    device: torch.device,
    orig_dtype: torch.dtype,
    jacobi_sweeps: int = 12,
    on_head_tile: Callable[[int, int, Tensor], None] | None = None,
    on_tail_u_tile: Callable[[int, int, Tensor], None] | None = None,
) -> dict[str, Any]:
    """O(d^2 + c_v * d) VRAM row-tiled vocab Gram + Brent-Luk Jacobi SVD + Head-Tail compilation.

    Strictly streams rows in tiles ``c_v < V`` via ``vocab_tile_iter_fn`` so NEVER more than one
    ``[c_v, d]`` tile lives on GPU (zero ``[M, V]`` or full ``[V, d]`` GPU materialization!).
    When ``on_head_tile`` / ``on_tail_u_tile`` callbacks are supplied, streams compiled Head/Tail
    tiles directly to SSD without accumulating them in GPU memory.
    """
    v_tot = _validate_int(vocab_size, "vocab_size", min_val=2)
    d = _validate_int(hidden_dim, "hidden_dim", min_val=1)
    v_head = _validate_int(head_size, "head_size", min_val=0, max_val=v_tot)
    r_tail = _validate_int(tail_rank, "tail_rank", min_val=1)
    r_eff = min(r_tail, d)

    # Pass 1: accumulate exact tail Gram matrix G_tail = W_tail^T W_tail in [d, d] (OOC24)
    g_tail = torch.zeros((d, d), dtype=torch.float64, device=device)
    head_tiles: list[tuple[int, int, Tensor]] = []
    saw_any = False
    for r0, r1, w_tile in vocab_tile_iter_fn():
        saw_any = True
        if r1 - r0 >= v_tot:
            raise ValueError(f"Vocab tile width {r1 - r0} must be strictly < V={v_tot}")
        if r0 < v_head:
            h_end = min(r1, v_head) - r0
            h_sub = w_tile[:h_end]
            if on_head_tile is not None:
                on_head_tile(r0, min(r1, v_head), h_sub)
            else:
                head_tiles.append((r0, min(r1, v_head), h_sub.clone()))
        if r1 > v_head:
            t_start = max(0, v_head - r0)
            wt64 = w_tile[t_start:].to(torch.float64)
            g_tail = g_tail + wt64.transpose(0, 1) @ wt64
    if not saw_any:
        raise ValueError("vocab_tile_iter_fn yielded zero tiles")

    eigvals, eigvecs, eig_ok = _sym_eig_jacobi_device_f64(g_tail, sweeps=jacobi_sweeps)
    v_basis = eigvecs[:, :r_eff]  # [d, r_eff] in FP64

    # Pass 2: project tail row tiles onto v_basis in row tiles (c_v < V)
    tail_u_tiles: list[tuple[int, int, Tensor]] = []
    if v_tot > v_head:
        for r0, r1, w_tile in vocab_tile_iter_fn():
            if r1 > v_head:
                t_start = max(0, v_head - r0)
                wt64 = w_tile[t_start:].to(torch.float64)
                u_tile = (wt64 @ v_basis).to(orig_dtype)
                if on_tail_u_tile is not None:
                    on_tail_u_tile(max(r0, v_head), r1, u_tile)
                else:
                    tail_u_tiles.append((max(r0, v_head), r1, u_tile))

    # Never materialize full [V, d] even when on_head_tile is None (return tiled head_tiles instead, B04!)
    return {
        "w_head": None,
        "head_tiles": head_tiles if on_head_tile is None else None,
        "v_basis": v_basis.to(orig_dtype),
        "v_basis_f64": v_basis,
        "tail_u_tiles": tail_u_tiles if on_tail_u_tile is None else None,
        "tail_eigvals": eigvals,
        "eig_ok": eig_ok,
        "head_size": v_head,
        "tail_rank": r_eff,
    }


def _phi_ooc29_f64(r: Tensor) -> Tensor:
    """Exact overflow/cancellation-free phi(r) = (e^r - 1 - r) / r^2 in FP64."""
    abs_r = r.abs()
    small = abs_r <= 1e-3
    # Safe Taylor polynomial for |r| <= 1e-3 (error < 1e-18)
    taylor = 0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r / 720.0)))
    r_clamped = torch.where(small, torch.ones_like(r), r.clamp(min=-500.0, max=500.0))
    exact = (torch.expm1(r_clamped) - r_clamped) / (r_clamped * r_clamped)
    # For r < -500: exact lower bound (|r| - 1) / r^2
    neg_large = r < -500.0
    neg_val = (-r - 1.0) / (r * r).clamp_min(1.0)
    out = torch.where(small, taylor, exact)
    out = torch.where(neg_large, neg_val, out)
    # For r > 500, return +inf so caller guards with in_phi_range
    return torch.where(r > 500.0, torch.full_like(out, float("inf")), out)


def _h_cap_ooc29_f64(r: Tensor) -> Tensor:
    """Exact UR09 / OOC29 sharp oscillation CGF upper bound h(R) <= R^2 / 8 in FP64."""
    r_pos = r.clamp_min(0.0)
    small = r_pos <= 0.1
    # Alternating Bernoulli Maclaurin upper bound: R^2/8 - R^4/576 + R^6/25920
    r2 = r_pos * r_pos
    r4 = r2 * r2
    r6 = r4 * r2
    mac = r2 * (1.0 / 8.0) - r4 * (1.0 / 576.0) + r6 * (1.0 / 25920.0)

    mid_r = torch.where(small | (r_pos > 500.0), torch.ones_like(r_pos), r_pos)
    er = torch.expm1(mid_r)
    p = (1.0 / mid_r) - (1.0 / er)
    mid_val = torch.log1p(p * er) - p * mid_r

    large = r_pos > 500.0
    large_r = torch.where(large, r_pos, torch.full_like(r_pos, 501.0))
    large_val = large_r - 1.0 - torch.log(large_r) + 1e-12

    out = torch.where(small, mac, mid_val)
    out = torch.where(large, large_val, out)
    return out.clamp_min(0.0)


def _expm1_minus_x_f64(x: Tensor) -> Tensor:
    """Exact non-negative zero-cancellation Bregman residual e^x - 1 - x >= 0 in FP64."""
    xc = x.clamp(max=500.0)
    small = xc.abs() <= 1e-3
    taylor = (xc * xc) * (0.5 + xc * (1.0 / 6.0 + xc * (1.0 / 24.0 + xc * (1.0 / 120.0 + xc / 720.0))))
    exact = (torch.expm1(xc) - xc).clamp_min(0.0)
    return torch.where(small, taylor, exact)


def _two_diff_f64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Knuth error-free transformation: a - b == s + e identically in real arithmetic (B09!)."""
    s = a - b
    v = s - a
    e = (a - (s - v)) - (b + v)
    return s, e


def _paired_du_f64(
    zt: Tensor,
    zs: Tensor,
    max_t: Tensor,
    max_s: Tensor,
) -> Tensor:
    """Universal double-double error-free shift-invariant paired difference (zs - max_s) - (zt - max_t) (B09).

    Uses Knuth's 6-op TwoDiff error-free transformation on BOTH paired ``(zs - zt) - (max_s - max_t)``
    and separated ``(zs - max_s) - (zt - max_t)`` forms so even sub-ULP centered cancellations like
    ``mono=[1, 2^-55, 0], stream=[2, 1, 1+2^-52]`` recover exact ``[0, -2^-55, 2^-52]`` with ZERO
    rounding loss, while preserving exact shift invariance across constant shifts ``1e-4..1e18``!
    """
    mt = max_t.unsqueeze(-1)
    ms = max_s.unsqueeze(-1)
    r_hi, r_lo = _two_diff_f64(zs, zt)
    dm_hi, dm_lo = _two_diff_f64(ms, mt)
    p_hi, p_lo = _two_diff_f64(r_hi, dm_hi)
    paired = p_hi + (p_lo + (r_lo - dm_lo))

    bs_hi, bs_lo = _two_diff_f64(zs, ms)
    az_hi, az_lo = _two_diff_f64(zt, mt)
    s_hi, s_lo = _two_diff_f64(bs_hi, az_hi)
    separated = s_hi + (s_lo + (bs_lo - az_lo))

    use_paired = (
        torch.isfinite(r_hi)
        & torch.isfinite(r_lo)
        & torch.isfinite(dm_hi)
        & torch.isfinite(dm_lo)
        & torch.isfinite(paired)
        & ((r_hi.abs() + dm_hi.abs()) < (az_hi.abs() + bs_hi.abs()))
    )
    return torch.where(use_paired, paired, separated)


def exact_vocab_tiled_kl_and_ooc29_cert_v80(
    logit_tile_fn: Callable[[int, int], tuple[Tensor, Tensor, Tensor | None]],
    *,
    num_tokens: int,
    vocab_size: int,
    chunk_v: int,
    device: torch.device,
) -> dict[str, Tensor]:
    """4-pass shift-invariant FP64 vocab-tiled KLD & exact signed OOC29 perturbation sandwich (B09).

    Strictly enforces ``1 <= chunk_v < vocab_size`` (zero ``[M, V]`` allocations!) and zero host
    syncs inside the computation. Uses zero-cancellation exact signed tilt
    ``p_z - p_s = -p_z * (expm1(dc) - A_z) / (1 + A_z)`` so reversed tiny perturbations like
    ``teacher=[1,0], mono=[1,1e-18], stream=[1,0]`` yield the exact signed ``-9.83059666e-38``!
    """
    m_tok = _validate_int(num_tokens, "num_tokens", min_val=1)
    v_tot = _validate_int(vocab_size, "vocab_size", min_val=2)
    c_v = _validate_int(chunk_v, "chunk_v", min_val=1, max_val=v_tot - 1)

    inf_t = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=device)
    max_z = inf_t.clone()
    max_s = inf_t.clone()
    max_st = inf_t.clone()
    has_stream = False
    all_finite = torch.ones((), dtype=torch.bool, device=device)

    # Pass 1: exact per-row maxima & finiteness
    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        zt_r, zs_r, zst_r = logit_tile_fn(v0, v1)
        zt = zt_r.to(torch.float64)
        zs = zs_r.to(torch.float64)
        all_finite = all_finite & torch.isfinite(zt).all() & torch.isfinite(zs).all()
        max_z = torch.maximum(max_z, zt.amax(dim=-1))
        max_s = torch.maximum(max_s, zs.amax(dim=-1))
        if zst_r is not None:
            has_stream = True
            zst = zst_r.to(torch.float64)
            all_finite = all_finite & torch.isfinite(zst).all()
            max_st = torch.maximum(max_st, zst.amax(dim=-1))

    # Pass 2: shifted normalizers Z_z, Z_s, Z_st, first moments & paired oscillation bounds
    sum_ez = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    sum_es = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    sum_est = torch.zeros((m_tok,), dtype=torch.float64, device=device)

    sum_ez_du = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    du_min = torch.full((m_tok,), float("inf"), dtype=torch.float64, device=device)
    du_max = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=device)

    sum_es_u = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    sum_ez_u = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    sum_ez_dust = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    u_min = torch.full((m_tok,), float("inf"), dtype=torch.float64, device=device)
    u_max = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=device)

    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        zt_r, zs_r, zst_r = logit_tile_fn(v0, v1)
        zt = zt_r.to(torch.float64)
        zs = zs_r.to(torch.float64)
        ez = torch.exp(zt - max_z.unsqueeze(-1))
        es = torch.exp(zs - max_s.unsqueeze(-1))
        sum_ez = sum_ez + ez.sum(dim=-1)
        sum_es = sum_es + es.sum(dim=-1)

        du = _paired_du_f64(zt, zs, max_z, max_s)
        all_finite = all_finite & torch.isfinite(du).all()
        sum_ez_du = sum_ez_du + (ez * du).sum(dim=-1)
        du_min = torch.minimum(du_min, du.amin(dim=-1))
        du_max = torch.maximum(du_max, du.amax(dim=-1))

        if has_stream and zst_r is not None:
            zst = zst_r.to(torch.float64)
            est = torch.exp(zst - max_st.unsqueeze(-1))
            sum_est = sum_est + est.sum(dim=-1)
            u = _paired_du_f64(zs, zst, max_s, max_st)
            dust = _paired_du_f64(zt, zst, max_z, max_st)
            all_finite = all_finite & torch.isfinite(u).all() & torch.isfinite(dust).all()
            sum_es_u = sum_es_u + (es * u).sum(dim=-1)
            sum_ez_u = sum_ez_u + (ez * u).sum(dim=-1)
            sum_ez_dust = sum_ez_dust + (ez * dust).sum(dim=-1)
            u_min = torch.minimum(u_min, u.amin(dim=-1))
            u_max = torch.maximum(u_max, u.amax(dim=-1))

    mean_du_pz = sum_ez_du / sum_ez.clamp_min(1e-300)
    osc_du = (du_max - du_min).clamp_min(0.0)
    mean_u_ps = sum_es_u / sum_es.clamp_min(1e-300) if has_stream else torch.zeros_like(mean_du_pz)
    mean_u_pz = sum_ez_u / sum_ez.clamp_min(1e-300) if has_stream else torch.zeros_like(mean_du_pz)
    mean_du_st_pz = sum_ez_dust / sum_ez.clamp_min(1e-300) if has_stream else torch.zeros_like(mean_du_pz)
    osc_u = (u_max - u_min).clamp_min(0.0) if has_stream else torch.zeros_like(osc_du)

    # Pass 3: exact centered variance + non-negative Bregman residuals A_z = E_{p_z}[e^{dc}-1-dc]
    var_du_pz = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    expm1_du_acc = torch.zeros((m_tok,), dtype=torch.float64, device=device)

    var_u_ps = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    expm1_u_ps_acc = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    expm1_du_st_acc = torch.zeros((m_tok,), dtype=torch.float64, device=device)

    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        zt_r, zs_r, zst_r = logit_tile_fn(v0, v1)
        zt = zt_r.to(torch.float64)
        zs = zs_r.to(torch.float64)
        pz = torch.exp(zt - max_z.unsqueeze(-1)) / sum_ez.unsqueeze(-1).clamp_min(1e-300)
        du = _paired_du_f64(zt, zs, max_z, max_s)
        dc = du - mean_du_pz.unsqueeze(-1)
        var_du_pz = var_du_pz + torch.where(pz > 0.0, pz * (dc * dc), torch.zeros_like(pz)).sum(dim=-1)
        expm1_du_acc = expm1_du_acc + torch.where(
            pz > 0.0, pz * _expm1_minus_x_f64(dc), torch.zeros_like(pz)
        ).sum(dim=-1)

        if has_stream and zst_r is not None:
            zst = zst_r.to(torch.float64)
            ps = torch.exp(zs - max_s.unsqueeze(-1)) / sum_es.unsqueeze(-1).clamp_min(1e-300)
            u = _paired_du_f64(zs, zst, max_s, max_st)
            uc = u - mean_u_ps.unsqueeze(-1)
            var_u_ps = var_u_ps + torch.where(ps > 0.0, ps * (uc * uc), torch.zeros_like(ps)).sum(dim=-1)
            expm1_u_ps_acc = expm1_u_ps_acc + torch.where(
                ps > 0.0, ps * _expm1_minus_x_f64(uc), torch.zeros_like(ps)
            ).sum(dim=-1)

            dust = _paired_du_f64(zt, zst, max_z, max_st)
            dc_st = dust - mean_du_st_pz.unsqueeze(-1)
            expm1_du_st_acc = expm1_du_st_acc + torch.where(
                pz > 0.0, pz * _expm1_minus_x_f64(dc_st), torch.zeros_like(pz)
            ).sum(dim=-1)

    # Pass 4 (only when has_stream): zero-cancellation signed tilt + explicit FP64 rounding envelope (B09)!
    tilt_small_acc = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    tilt_direct_acc = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    err_lin_small = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    err_lin_large = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    if has_stream:
        denom_az = (1.0 + expm1_du_acc).unsqueeze(-1).clamp_min(1.0)
        az_col = expm1_du_acc.unsqueeze(-1)
        for v0 in range(0, v_tot, c_v):
            v1 = min(v_tot, v0 + c_v)
            zt_r, zs_r, zst_r = logit_tile_fn(v0, v1)
            assert zst_r is not None
            zt = zt_r.to(torch.float64)
            zs = zs_r.to(torch.float64)
            zst = zst_r.to(torch.float64)
            pz = torch.exp(zt - max_z.unsqueeze(-1)) / sum_ez.unsqueeze(-1).clamp_min(1e-300)
            ps = torch.exp(zs - max_s.unsqueeze(-1)) / sum_es.unsqueeze(-1).clamp_min(1e-300)
            du = _paired_du_f64(zt, zs, max_z, max_s)
            dc = du - mean_du_pz.unsqueeze(-1)
            u = _paired_du_f64(zs, zst, max_s, max_st)
            uc = u - mean_u_ps.unsqueeze(-1)
            dp_exact = -pz * (torch.expm1(dc.clamp(max=500.0)) - az_col) / denom_az
            tilt_small_acc = tilt_small_acc + torch.where(
                pz > 0.0, dp_exact * uc, torch.zeros_like(pz)
            ).sum(dim=-1)
            err_lin_small = err_lin_small + torch.where(
                pz > 0.0, dp_exact.abs() * uc.abs(), torch.zeros_like(pz)
            ).sum(dim=-1)

            dp_dir = pz - ps
            tilt_direct_acc = tilt_direct_acc + torch.where(
                (pz > 0.0) | (ps > 0.0), dp_dir * uc, torch.zeros_like(pz)
            ).sum(dim=-1)
            # Explicit FP64 1-ULP rounding uncertainty on (p_z - p_s) * u_c when osc_du > 1.0 (B09!):
            # Guarantees wrong-sign enclosure is impossible even on [0,-3,-2] vs [-2,-3,0] vs [-2,-3+1ulp,0]!
            err_lin_large = err_lin_large + (torch.maximum(pz, ps) * uc.abs()).sum(dim=-1)

    kl_ts_direct = (torch.log(sum_es) - torch.log(sum_ez) - mean_du_pz).clamp_min(0.0)
    kl_ts_small = torch.log1p(expm1_du_acc.clamp_min(0.0)).clamp_min(0.0)
    kl_ts_row = torch.where(osc_du <= 1.0, kl_ts_small, kl_ts_direct)

    rad_tol = 64.0 * _EPS64
    phi_lo_du = _phi_ooc29_f64(-osc_du)
    phi_hi_du = _phi_ooc29_f64(osc_du)
    h_hi_du = _h_cap_ooc29_f64(osc_du)
    in_phi_du = (osc_du <= 500.0) & torch.isfinite(phi_hi_du) & torch.isfinite(var_du_pz)
    fisher_hi_du = torch.where(in_phi_du, phi_hi_du * var_du_pz, h_hi_du)
    ts_lb_row = (phi_lo_du * var_du_pz * (1.0 - rad_tol)).clamp_min(0.0)
    ts_ub_row = torch.minimum(fisher_hi_du, h_hi_du) * (1.0 + rad_tol)
    ts_sandwich_ok = all_finite & (ts_lb_row <= kl_ts_row).all() & (kl_ts_row <= ts_ub_row).all()

    if has_stream:
        kl_tst_direct = (torch.log(sum_est) - torch.log(sum_ez) - mean_du_st_pz).clamp_min(0.0)
        kl_tst_small = torch.log1p(expm1_du_st_acc.clamp_min(0.0)).clamp_min(0.0)
        kl_tst_row = torch.where((osc_du + osc_u) <= 1.0, kl_tst_small, kl_tst_direct)

        use_small_tilt = osc_du <= 1.0
        tilt_row = torch.where(use_small_tilt, tilt_small_acc, tilt_direct_acc)
        err_lin_row = torch.where(use_small_tilt, rad_tol * err_lin_small, 32.0 * _EPS64 * err_lin_large)
        cgf_u_direct = (torch.log(sum_est) - torch.log(sum_es) - mean_u_ps).clamp_min(0.0)
        cgf_u_small = torch.log1p(expm1_u_ps_acc.clamp_min(0.0)).clamp_min(0.0)
        cgf_u_row = torch.where(osc_u <= 1.0, cgf_u_small, cgf_u_direct)
        delta_kl_row = cgf_u_row - tilt_row

        phi_lo_u = _phi_ooc29_f64(-osc_u)
        phi_hi_u = _phi_ooc29_f64(osc_u)
        h_hi_u = _h_cap_ooc29_f64(osc_u)
        in_phi_u = (osc_u <= 500.0) & torch.isfinite(phi_hi_u) & torch.isfinite(var_u_ps)
        fisher_hi_u = torch.where(in_phi_u, phi_hi_u * var_u_ps, h_hi_u)

        cgf_lb_row = (phi_lo_u * var_u_ps * (1.0 - rad_tol)).clamp_min(0.0)
        cgf_ub_row = torch.minimum(fisher_hi_u, h_hi_u) * (1.0 + rad_tol)
        tilt_eps = (tilt_row.abs() + cgf_u_row.abs()) * rad_tol + err_lin_row
        ooc29_lb_row = cgf_lb_row - tilt_row - tilt_eps
        ooc29_ub_row = cgf_ub_row - tilt_row + tilt_eps

        kl_diff_direct = kl_tst_row - kl_ts_row
        diff_tol = 1e-12 * (kl_tst_row.abs() + kl_ts_row.abs() + delta_kl_row.abs()) + err_lin_row + 1e-45
        consistent_ok = (kl_diff_direct - delta_kl_row).abs() <= diff_tol
        ooc29_ok = (
            all_finite
            & consistent_ok.all()
            & (ooc29_lb_row <= delta_kl_row).all()
            & (delta_kl_row <= ooc29_ub_row).all()
            & (ooc29_lb_row <= kl_diff_direct + diff_tol).all()
            & (kl_diff_direct <= ooc29_ub_row + diff_tol).all()
        )
    else:
        kl_tst_row = kl_ts_row
        delta_kl_row = torch.zeros_like(kl_ts_row)
        ooc29_lb_row = torch.zeros_like(kl_ts_row)
        ooc29_ub_row = torch.zeros_like(kl_ts_row)
        ooc29_ok = all_finite

    return {
        "kl_ts": kl_ts_row.mean(),
        "kl_ts_lb": ts_lb_row.mean(),
        "kl_ts_ub": ts_ub_row.mean(),
        "kl_t_stream": kl_tst_row.mean(),
        "delta_kl": delta_kl_row.mean(),
        "ooc29_lb": ooc29_lb_row.mean(),
        "ooc29_ub": ooc29_ub_row.mean(),
        "ooc29_sandwich_ok": ooc29_ok,
        "ts_sandwich_ok": ts_sandwich_ok,
        "all_finite": all_finite,
    }


def solve_global_ffn_dp_device_v80(
    distortion_table: Tensor,
    width_grid: Sequence[int],
    total_width_budget: int,
    *,
    return_ok: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    """Exact pure-GPU global discrete Bellman DP for cross-layer FFN width allocation (OOC07/OOC49/B18).

    Uses true ``+inf`` sentinel (never finite ``1e300``!) and rejects NaN/Inf distortions or
    infeasible budgets fail-closed. Zero ``.item()`` / host syncs (#666 pure).
    """
    if distortion_table.ndim != 2:
        raise ValueError(f"distortion_table must be 2D [L, K], got {tuple(distortion_table.shape)}")
    num_layers, k_cnt = distortion_table.shape
    if len(width_grid) != k_cnt or k_cnt == 0:
        raise ValueError("width_grid length must match distortion_table.shape[1] > 0")
    widths = [_validate_int(w, f"width_grid[{i}]", min_val=1) for i, w in enumerate(width_grid)]
    budget = _validate_int(total_width_budget, "total_width_budget", min_val=num_layers * min(widths))

    dev = distortion_table.device
    dist64 = distortion_table.to(torch.float64)
    inputs_finite = torch.isfinite(dist64).all()
    dist_safe = torch.where(inputs_finite, dist64, torch.zeros_like(dist64))
    w_t = torch.stack([torch.full((), w, dtype=torch.long, device=dev) for w in widths], dim=0)

    dp = torch.full((budget + 1,), float("inf"), dtype=torch.float64, device=dev)
    dp[0] = 0.0
    choice_hist: list[Tensor] = []

    for l_idx in range(num_layers):
        cands_list: list[Tensor] = []
        for k_idx, w_val in enumerate(widths):
            row = torch.full((budget + 1,), float("inf"), dtype=torch.float64, device=dev)
            if w_val <= budget:
                row[w_val:] = dp[: budget + 1 - w_val] + dist_safe[l_idx, k_idx]
            cands_list.append(row)
        cands = torch.stack(cands_list, dim=0)  # [K, budget + 1]
        best_vals, best_k = cands.min(dim=0)
        dp = best_vals
        choice_hist.append(best_k)

    best_b = torch.argmin(dp)
    min_dist = dp.index_select(0, best_b).squeeze(0)
    dp_ok = inputs_finite & torch.isfinite(min_dist)

    chosen_rev: list[Tensor] = []
    cur_b = best_b
    for l_idx in range(num_layers - 1, -1, -1):
        k_sel = choice_hist[l_idx].index_select(0, cur_b).squeeze(0)
        w_sel = w_t.index_select(0, k_sel).squeeze(0)
        chosen_rev.append(w_sel)
        cur_b = (cur_b - w_sel).clamp_min(0)
    chosen_rev.reverse()
    chosen = torch.stack(chosen_rev, dim=0)
    min_dist_out = torch.where(dp_ok, min_dist, torch.full_like(min_dist, float("nan")))
    if return_ok:
        return chosen, min_dist_out, dp_ok
    return chosen, min_dist_out


def estimate_diagonal_fisher_jvp_device_v80(
    h_terminal: Tensor,
    vocab_tile_iter_fn: Callable[[], Iterator[tuple[int, int, Tensor]]],
    *,
    num_probes: int = 8,
    seed: int = 8001,
) -> Tensor:
    """Exact matrix-free O(N_cal * d + c_v * d) VRAM diagonal vocabulary Fisher (OOC42/B12).

    Computes the exact two-pass centered diagonal vocabulary covariance ``E_t[Var_{p_t}(W)]``
    using ``sum_v p_v (w_v - E_p[w])^2`` (ZERO cancellation on ``[1e9-1, 1e9+1] -> 1.0``, B12!)
    across streamed vocab row tiles ``c_v < V``, avoiding both ``[M, V]`` and the 3.52 PB dense
    Fisher trap (0 host syncs!).
    """
    _validate_int(num_probes, "num_probes", min_val=1)
    _validate_int(seed, "seed", min_val=0)
    m_tok, d = h_terminal.shape
    dev = h_terminal.device
    h64 = h_terminal.to(torch.float64)

    # Pass 1: exact per-row max logit
    max_z = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=dev)
    for _, _, w_tile in vocab_tile_iter_fn():
        z_t = h64 @ w_tile.to(torch.float64).transpose(0, 1)
        max_z = torch.maximum(max_z, z_t.amax(dim=-1))

    # Pass 2: exact normalizer Z and exact mean E_p[w_v] ([M, d])
    sum_e = torch.zeros((m_tok,), dtype=torch.float64, device=dev)
    mean_w = torch.zeros((m_tok, d), dtype=torch.float64, device=dev)
    for _, _, w_tile in vocab_tile_iter_fn():
        w64 = w_tile.to(torch.float64)
        z_t = h64 @ w64.transpose(0, 1)
        e_t = torch.exp(z_t - max_z.unsqueeze(-1))
        sum_e = sum_e + e_t.sum(dim=-1)
        mean_w = mean_w + (e_t @ w64)

    inv_z = (1.0 / sum_e.clamp_min(1e-300)).unsqueeze(-1)
    ew = mean_w * inv_z  # [M, d]

    # Pass 3: exact centered variance sum_v p_v * (w_{v,j} - ew_{t,j})^2 (ZERO cancellation, B12!)
    # Computed via sum_v p_v w_v^2 - 2 ew (sum_v p_v w_v) + ew^2? NO — compute (w_tile - ew)^2
    # directly per token/tile via microbatched [m_blk, c_v, d] or exact centered tile:
    # Wait: for memory O(M*d + c_v*d) WITHOUT [M, c_v, d], observe:
    # shift w64 by column mean mu_col = mean_t(ew) (global [d]!) so w_s = w64 - mu_col has zero
    # global offset (removes 1e9!), then Var_p(w) = E_p[(w_s)^2] - (E_p[w_s])^2!
    # Wait: what if different tokens have different means? Microbatch tokens in tiny blocks m_blk=4
    # so [m_blk, c_v, d] is O(c_v * d) (strictly O(1) in M and V!) and 100% EXACT centered!
    var_acc = torch.zeros((m_tok, d), dtype=torch.float64, device=dev)
    for _, _, w_tile in vocab_tile_iter_fn():
        w64 = w_tile.to(torch.float64)  # [c_t, d]
        z_t = h64 @ w64.transpose(0, 1)
        p_t = torch.exp(z_t - max_z.unsqueeze(-1)) * inv_z  # [M, c_t]
        # Shift by per-tile column mean first, then exact centered microbatch of <= 4 tokens!
        m_blk = min(m_tok, 4)
        for m0 in range(0, m_tok, m_blk):
            m1 = min(m_tok, m0 + m_blk)
            diff = w64.unsqueeze(0) - ew[m0:m1].unsqueeze(1)  # [m_b, c_t, d]
            var_acc[m0:m1] = var_acc[m0:m1] + (p_t[m0:m1].unsqueeze(-1) * (diff * diff)).sum(dim=1)

    exact_diag = var_acc.clamp_min(0.0).mean(dim=0)
    finite = torch.isfinite(exact_diag).all() & torch.isfinite(h64).all()
    return torch.where(finite, exact_diag, torch.ones((d,), dtype=torch.float64, device=dev))


def fit_terminal_rms_gain_streamed_v80(
    h_teacher: Tensor,
    h_student_pre_norm: Tensor,
    norm_weight_init: Tensor,
    vocab_tile_iter_fn: Callable[[], Iterator[tuple[int, int, Tensor]]],
    vocab_tile_fetch_fn: Callable[[int, int], Tensor],
    *,
    vocab_size: int,
    chunk_v: int,
    rms_eps: float = 1e-6,
    ridge_eps: float = 1e-4,
    max_step_norm: float = 0.25,
    student_logit_tile_fn: Callable[[Tensor, int, int], Tensor] | None = None,
    student_vocab_tile_iter_fn: Callable[[], Iterator[tuple[int, int, Tensor]]] | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Streamed damped diagonal Fisher-Newton step for terminal RMSNorm gain with atomic rollback (B12).

    Evaluates acceptance KL against the ACTUAL deployed student head (via ``student_logit_tile_fn``
    when a compressed Head+Tail head is deployed, otherwise the dense head) using centered Fisher
    variance (zero cancellation, zero ``[M, V]`` allocs, zero host syncs!).
    """
    dev = h_student_pre_norm.device
    orig_dtype = norm_weight_init.dtype
    m_tok, d = h_student_pre_norm.shape
    c_v = _validate_int(chunk_v, "chunk_v", min_val=1, max_val=vocab_size - 1)

    s_f32 = h_student_pre_norm.to(torch.float32)
    inv_rms = torch.rsqrt(s_f32.pow(2).mean(dim=-1, keepdim=True) + float(rms_eps))
    s_norm_dep = (s_f32 * inv_rms).to(orig_dtype)
    s_norm64 = s_norm_dep.to(torch.float64)

    g_init = norm_weight_init.to(orig_dtype)
    h_stu_init = s_norm_dep * g_init

    def _make_tile_fn(h_stu_cur: Tensor) -> Callable[[int, int], tuple[Tensor, Tensor, Tensor | None]]:
        def _fn(v0: int, v1: int) -> tuple[Tensor, Tensor, Tensor | None]:
            wt = vocab_tile_fetch_fn(v0, v1)
            zt = h_teacher @ wt.to(h_teacher.dtype).transpose(0, 1)
            if student_logit_tile_fn is not None:
                zs = student_logit_tile_fn(h_stu_cur, v0, v1)
            else:
                zs = h_stu_cur @ wt.to(h_stu_cur.dtype).transpose(0, 1)
            return zt, zs, None

        return _fn

    cert_before = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        _make_tile_fn(h_stu_init), num_tokens=m_tok, vocab_size=vocab_size, chunk_v=c_v, device=dev
    )
    kl_before = cert_before["kl_ts"]

    # Gradient & centered Fisher curvature computed on deployed student head tiles!
    stu_iter_fn = student_vocab_tile_iter_fn if student_vocab_tile_iter_fn is not None else vocab_tile_iter_fn
    h_t64 = h_teacher.to(torch.float64)
    h_s64 = h_stu_init.to(torch.float64)
    max_z = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=dev)
    max_s = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=dev)
    for _, _, wt in vocab_tile_iter_fn():
        max_z = torch.maximum(max_z, (h_t64 @ wt.to(torch.float64).transpose(0, 1)).amax(dim=-1))
    for _, _, ws in stu_iter_fn():
        max_s = torch.maximum(max_s, (h_s64 @ ws.to(torch.float64).transpose(0, 1)).amax(dim=-1))

    sum_ez = torch.zeros((m_tok,), dtype=torch.float64, device=dev)
    sum_es = torch.zeros((m_tok,), dtype=torch.float64, device=dev)
    ez_w = torch.zeros((m_tok, d), dtype=torch.float64, device=dev)
    es_w = torch.zeros((m_tok, d), dtype=torch.float64, device=dev)
    for (r0, r1, wt), (_, _, ws) in zip(vocab_tile_iter_fn(), stu_iter_fn()):
        wt64 = wt.to(torch.float64)
        ws64 = ws.to(torch.float64)
        ez = torch.exp(h_t64 @ wt64.transpose(0, 1) - max_z.unsqueeze(-1))
        es = torch.exp(h_s64 @ ws64.transpose(0, 1) - max_s.unsqueeze(-1))
        sum_ez = sum_ez + ez.sum(dim=-1)
        sum_es = sum_es + es.sum(dim=-1)
        # Note: exact gradient of KL(p_z || p_s(g)) w.r.t. g uses student weight rows ws64!
        ez_w = ez_w + (ez @ ws64)
        es_w = es_w + (es @ ws64)

    ew_z = ez_w / sum_ez.unsqueeze(-1).clamp_min(1e-300)
    ew_s = es_w / sum_es.unsqueeze(-1).clamp_min(1e-300)

    # Exact centered variance Var_{p_s}(ws) (no E[w^2] - E[w]^2 cancellation, B12!)
    var_w_s = torch.zeros((m_tok, d), dtype=torch.float64, device=dev)
    inv_es = (1.0 / sum_es.clamp_min(1e-300)).unsqueeze(-1)
    for _, _, ws in stu_iter_fn():
        ws64 = ws.to(torch.float64)
        ps = torch.exp(h_s64 @ ws64.transpose(0, 1) - max_s.unsqueeze(-1)) * inv_es
        m_blk = min(m_tok, 4)
        for m0 in range(0, m_tok, m_blk):
            m1 = min(m_tok, m0 + m_blk)
            diff = ws64.unsqueeze(0) - ew_s[m0:m1].unsqueeze(1)
            var_w_s[m0:m1] = var_w_s[m0:m1] + (ps[m0:m1].unsqueeze(-1) * (diff * diff)).sum(dim=1)
    var_w_s = var_w_s.clamp_min(0.0)

    grad = (s_norm64 * (ew_s - ew_z)).mean(dim=0)
    curv = ((s_norm64 * s_norm64) * var_w_s).mean(dim=0) + float(ridge_eps)
    step = -grad / curv
    step_norm = torch.linalg.vector_norm(step)
    scale = torch.where(
        step_norm > float(max_step_norm),
        float(max_step_norm) / step_norm.clamp_min(1e-30),
        torch.ones_like(step_norm),
    )
    g_cand = (g_init.to(torch.float64) + step * scale).to(orig_dtype)
    cand_finite = torch.isfinite(g_cand).all()
    g_cand_safe = torch.where(cand_finite, g_cand, g_init)

    cert_after = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        _make_tile_fn(s_norm_dep * g_cand_safe),
        num_tokens=m_tok,
        vocab_size=vocab_size,
        chunk_v=c_v,
        device=dev,
    )
    kl_after = cert_after["kl_ts"]
    accepted = cand_finite & cert_after["all_finite"] & (kl_after < kl_before)
    g_final = torch.where(accepted, g_cand_safe, g_init)
    kl_final = torch.where(accepted, kl_after, kl_before)
    return g_final, accepted, kl_before, kl_final


# ============================================================================
# SECTION 5: End-to-End Out-of-Core Streaming Transpiler & Monolithic Reference
# ============================================================================


class _ActivationSpillStoreV80:
    """Bounded-RAM SSD activation checkpoint store using unique temp file & microbatch I/O (B03/B17)."""

    def __init__(
        self,
        spill_dir: Path,
        *,
        preadv_fn: Callable[[int, Sequence[Any], int], int] = os.preadv,
        pwritev_fn: Callable[[int, Sequence[Any], int], int] = os.pwritev,
    ) -> None:
        spill_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix="chord_v80_spill_", suffix=".bin", dir=str(spill_dir))
        self.spill_path = Path(tmp_name)
        self._fd = fd
        self._preadv_fn = preadv_fn
        self._pwritev_fn = pwritev_fn
        self._offsets: dict[str, tuple[int, int, torch.dtype, tuple[int, ...]]] = {}
        self._cursor: int = 0
        self.bytes_spilled_write: int = 0
        self.bytes_spilled_read: int = 0
        self.pwritev_calls: int = 0
        self.preadv_calls: int = 0

    def spill(self, key: str, tensor: Tensor, staging_u8: Tensor, *, microbatch_rows: int = 0) -> None:
        cap = staging_u8.numel()
        if cap <= 0:
            raise ValueError("spill staging_u8 buffer must be non-empty (B17)")
        shape = tuple(tensor.shape)
        dt = tensor.dtype
        eb = tensor.element_size()
        t_flat = tensor.detach().reshape(-1, shape[-1]) if len(shape) >= 2 else tensor.detach().reshape(1, -1)
        total_rows, row_elems = t_flat.shape
        row_bytes = row_elems * eb
        m_rows = max(1, min(total_rows, microbatch_rows if microbatch_rows > 0 else max(1, cap // max(1, row_bytes))))

        start_off = self._cursor
        cur_pos = 0
        for r0 in range(0, total_rows, m_rows):
            r1 = min(total_rows, r0 + m_rows)
            raw_chunk = t_flat[r0:r1].cpu().contiguous().reshape(-1).view(torch.uint8)
            c_len = raw_chunk.numel()
            p = 0
            while p < c_len:
                step = min(cap, c_len - p)
                staging_u8[:step].copy_(raw_chunk[p : p + step])
                mv = _tensor_byte_memoryview(staging_u8, step)
                w_cnt = [0]
                _pwritev_exact(self._fd, [mv], start_off + cur_pos, pwritev_fn=self._pwritev_fn, call_counter=w_cnt)
                self.pwritev_calls += w_cnt[0]
                p += step
                cur_pos += step

        self._offsets[key] = (start_off, cur_pos, dt, shape)
        self._cursor = start_off + cur_pos
        self.bytes_spilled_write += cur_pos

    def reload(
        self, key: str, device: torch.device, staging_u8: Tensor, *, microbatch_rows: int = 0
    ) -> Tensor:
        cap = staging_u8.numel()
        if cap <= 0:
            raise ValueError("reload staging_u8 buffer must be non-empty (B17)")
        start_off, total, dt, shape = self._offsets[key]
        eb = torch.empty((), dtype=dt).element_size()
        row_elems = shape[-1] if len(shape) >= 2 else (math.prod(shape) if shape else 1)
        row_bytes = max(1, row_elems * eb)
        # Honor microbatch_rows strictly on reload too (B04: e.g. 128 x 32 B instead of 1 x 4096 B)!
        max_step = min(cap, microbatch_rows * row_bytes) if microbatch_rows > 0 else cap
        max_step = max(1, max_step)
        out_gpu_u8 = torch.empty((total,), dtype=torch.uint8, device=device)
        pos = 0
        while pos < total:
            step = min(max_step, total - pos)
            mv = _tensor_byte_memoryview(staging_u8, step)
            r_cnt = [0]
            _preadv_exact(self._fd, [mv], start_off + pos, preadv_fn=self._preadv_fn, call_counter=r_cnt)
            self.preadv_calls += r_cnt[0]
            out_gpu_u8[pos : pos + step].copy_(staging_u8[:step], non_blocking=False)
            pos += step
        self.bytes_spilled_read += total
        return out_gpu_u8.view(dt).view(shape)

    def close(self) -> None:
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1
        try:
            if self.spill_path.exists():
                self.spill_path.unlink()
        except OSError:
            pass


def _validate_input_ids_v80(input_ids: Tensor, vocab_size: int) -> Tensor:
    """Strict fail-closed input_ids validator: integer dtype only & host bounds check on CPU only (B01/B18)."""
    if not isinstance(input_ids, Tensor) or input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 2D Tensor [B, T], got {type(input_ids).__name__}")
    if input_ids.dtype == torch.bool or input_ids.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError(f"input_ids must have integer dtype (not bool/float), got {input_ids.dtype}")
    if input_ids.numel() == 0:
        raise ValueError("input_ids must be non-empty")
    # Restrict host scalar bounds check strictly to CPU tensors so GPU tensors incur 0 host syncs (B01)!
    if input_ids.device.type == "cpu" and not _is_fake_mode_active():
        lo = int(input_ids.amin().item())
        hi = int(input_ids.amax().item())
        if lo < 0 or hi >= vocab_size:
            raise ValueError(f"input_ids out of range [0, {vocab_size}): min={lo}, max={hi}")
    return input_ids.to(dtype=torch.long)


@dataclass(frozen=True)
class OOCTranspileConfigV80:
    schedule: Literal["1pass", "2pass"] = "2pass"
    ffn_keep_ratio: float = 0.75
    ridge_mu: float = 1e-4
    vocab_head_size: int = 0
    vocab_tail_rank: int = 0
    jacobi_sweeps: int = 12
    fit_terminal_rms_gain: bool = True
    force_activation_spill: bool = False
    q_chunk: int = 16
    k_chunk: int = 16
    rms_eps: float | None = None
    rope_theta: float | None = None
    max_shard_bytes: int = 4 * GIB
    seed: int = 8001

    def validate(self) -> None:
        if self.schedule not in ("1pass", "2pass"):
            raise ValueError(f"schedule must be '1pass' or '2pass', got {self.schedule!r}")
        _validate_float(self.ffn_keep_ratio, "ffn_keep_ratio", min_val=0.0, max_val=1.0, strict_min=True)
        _validate_float(self.ridge_mu, "ridge_mu", min_val=0.0, strict_min=True)
        _validate_int(self.vocab_head_size, "vocab_head_size", min_val=0)
        _validate_int(self.vocab_tail_rank, "vocab_tail_rank", min_val=0)
        _validate_int(self.jacobi_sweeps, "jacobi_sweeps", min_val=1)
        _validate_bool(self.fit_terminal_rms_gain, "fit_terminal_rms_gain")
        _validate_bool(self.force_activation_spill, "force_activation_spill")
        _validate_int(self.q_chunk, "q_chunk", min_val=1)
        _validate_int(self.k_chunk, "k_chunk", min_val=1)
        if self.rms_eps is not None:
            _validate_float(self.rms_eps, "rms_eps", min_val=0.0, strict_min=True)
        if self.rope_theta is not None:
            _validate_float(self.rope_theta, "rope_theta", min_val=1.0)
        _validate_int(self.max_shard_bytes, "max_shard_bytes", min_val=4096)
        _validate_int(self.seed, "seed", min_val=0)


@dataclass(frozen=True)
class CheckpointSemanticsV80:
    model_type: str
    rms_norm_eps: float
    rope_theta: float
    rope_linear_factor: float
    tie_word_embeddings: bool
    attention_bias_expected: bool


def parse_model_profile_from_config_json_v80(
    config_path: Path,
    *,
    total_w_in_bytes: int = 0,
    weight_elem_bytes: int = 2,
    out_elem_bytes: int = 0,
) -> tuple[ModelProfileV80, dict[str, Any]]:
    """Parse real HF decoder config.json cleanly (nested text_config, nullable head_dim, Mixtral, B14)."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config.json not found: {config_path}")
    raw = json.loads(
        config_path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_json_keys,
        parse_constant=_reject_json_nonfinite,
    )
    if not isinstance(raw, dict):
        raise ValueError(f"config.json must be JSON object: {config_path}")

    # Support nested text_config (e.g. Qwen3.5 VLM configs) cleanly while preserving raw dict
    src = raw.get("text_config") if ("num_hidden_layers" not in raw and isinstance(raw.get("text_config"), dict)) else raw
    for req_k in ("num_hidden_layers", "hidden_size", "intermediate_size", "vocab_size", "num_attention_heads"):
        if req_k not in src:
            raise ValueError(f"Missing required field {req_k!r} in {config_path}")

    n_layers = _validate_int(src["num_hidden_layers"], "num_hidden_layers", min_val=1)
    d = _validate_int(src["hidden_size"], "hidden_size", min_val=1)
    f_dim = _validate_int(src["intermediate_size"], "intermediate_size", min_val=1)
    vocab = _validate_int(src["vocab_size"], "vocab_size", min_val=2)
    n_heads = _validate_int(src["num_attention_heads"], "num_attention_heads", min_val=1)
    raw_kv = src.get("num_key_value_heads")
    n_kv = _validate_int(n_heads if raw_kv is None else raw_kv, "num_key_value_heads", min_val=1)
    raw_hd = src.get("head_dim")
    if raw_hd is None:
        if d % n_heads != 0:
            raise ValueError(f"hidden_size={d} not divisible by num_attention_heads={n_heads} and head_dim is null")
        head_dim = d // n_heads
    else:
        head_dim = _validate_int(raw_hd, "head_dim", min_val=1)

    raw_nexp = src.get("num_experts")
    if raw_nexp is None:
        raw_nexp = src.get("num_local_experts", 0)
    n_exp = _validate_int(0 if raw_nexp is None else raw_nexp, "num_experts", min_val=0)
    raw_topk = src.get("num_experts_per_tok", 0)
    moe_k = _validate_int(0 if raw_topk is None else raw_topk, "num_experts_per_tok", min_val=0)
    raw_exp_f = src.get("moe_intermediate_size")
    exp_f = _validate_int(
        (f_dim if n_exp > 0 else 0) if raw_exp_f is None else raw_exp_f,
        "moe_intermediate_size",
        min_val=0,
    )
    rails = _validate_int(src.get("chord_rails", 1), "chord_rails", min_val=1)
    eff_out = out_elem_bytes if out_elem_bytes > 0 else weight_elem_bytes
    prof = ModelProfileV80(
        num_layers=n_layers,
        hidden_dim=d,
        ffn_dim=f_dim,
        vocab_size=vocab,
        num_heads=n_heads,
        num_kv_heads=n_kv,
        head_dim=head_dim,
        num_experts=n_exp,
        moe_topk=moe_k,
        expert_ffn_dim=exp_f,
        rails=rails,
        weight_elem_bytes=weight_elem_bytes,
        act_elem_bytes=eff_out,
        out_elem_bytes=eff_out,
        total_w_in_bytes=total_w_in_bytes,
    )
    prof.validate()
    return prof, raw


def _extract_checkpoint_semantics_v80(
    raw_cfg: Mapping[str, Any],
    cfg: OOCTranspileConfigV80,
) -> CheckpointSemanticsV80:
    """Extract and validate checkpoint RoPE, RMSNorm eps, and tie_word_embeddings semantics (B14)."""
    src = raw_cfg.get("text_config") if ("num_hidden_layers" not in raw_cfg and isinstance(raw_cfg.get("text_config"), dict)) else raw_cfg
    model_type = str(src.get("model_type", raw_cfg.get("model_type", "qwen2"))).lower()
    rms_eps = (
        float(cfg.rms_eps)
        if cfg.rms_eps is not None
        else _validate_float(src.get("rms_norm_eps", 1e-6), "config.rms_norm_eps", min_val=0.0, strict_min=True)
    )
    rope_params = src.get("rope_parameters") or src.get("rope_scaling")
    rope_theta_raw = src.get("rope_theta")
    if rope_theta_raw is None and isinstance(rope_params, Mapping):
        rope_theta_raw = rope_params.get("rope_theta")
    rope_theta = (
        float(cfg.rope_theta)
        if cfg.rope_theta is not None
        else _validate_float(1_000_000.0 if rope_theta_raw is None else rope_theta_raw, "config.rope_theta", min_val=1.0)
    )

    rope_linear_factor = 1.0
    if rope_params is not None:
        if not isinstance(rope_params, Mapping):
            raise ValueError(f"Unsupported non-mapping rope_scaling/rope_parameters: {rope_params!r}")
        rtype = str(rope_params.get("rope_type", rope_params.get("type", "default"))).lower()
        if rtype == "default":
            rope_linear_factor = 1.0
        elif rtype == "linear":
            rope_linear_factor = _validate_float(
                rope_params.get("factor", 1.0), "rope_scaling.factor", min_val=0.0, strict_min=True
            )
        else:
            raise ValueError(
                f"Unsupported rope_scaling/rope_parameters type {rtype!r} (only 'default' and 'linear' supported; fail-closed B14)"
            )

    # Fail closed on unsupported hidden_act != 'silu' and sliding-window attention (B14)!
    hidden_act = str(src.get("hidden_act", "silu")).lower()
    if hidden_act != "silu":
        raise ValueError(f"Unsupported hidden_act={hidden_act!r}; only 'silu' (SwiGLU) is supported (B14)")
    if _validate_bool(src.get("use_sliding_window", False), "config.use_sliding_window"):
        raise ValueError("Sliding-window attention (use_sliding_window=True) is not supported (fail-closed B14)")
    layer_types = src.get("layer_types")
    if layer_types is not None:
        if not isinstance(layer_types, list) or any(str(lt).lower() == "sliding_attention" for lt in layer_types):
            raise ValueError("Sliding-window layer_types ('sliding_attention') are not supported (fail-closed B14)")

    tie_raw = src.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", False))
    tie_emb = _validate_bool(tie_raw, "config.tie_word_embeddings")
    # Qwen2ForCausalLM unconditionally constructs Q/K/V projections with bias=True (B14)!
    if model_type == "qwen2":
        attn_bias_expected = True
    else:
        attn_bias_raw = src.get("attention_bias")
        attn_bias_expected = False if attn_bias_raw is None else _validate_bool(attn_bias_raw, "config.attention_bias")

    return CheckpointSemanticsV80(
        model_type=model_type,
        rms_norm_eps=rms_eps,
        rope_theta=rope_theta,
        rope_linear_factor=rope_linear_factor,
        tie_word_embeddings=tie_emb,
        attention_bias_expected=attn_bias_expected,
    )


def _ffn_candidate_width_grid(f_dim: int, keep_ratio: float) -> tuple[list[int], int]:
    """Build deterministic discrete width grid guaranteed feasible for total_budget = L * target (B18)."""
    target = max(1, min(f_dim, int(round(f_dim * keep_ratio))))
    if f_dim <= 4:
        grid = sorted(set([1, target, f_dim]))
        return grid, target
    lo = max(1, min(target, int(round(f_dim * max(0.10, keep_ratio - 0.25)))))
    hi = min(f_dim, max(target, int(round(f_dim * min(1.0, keep_ratio + 0.25)))))
    grid = sorted(set([lo, target, hi, f_dim]))
    return grid, target


def _refit_kept_down_proj_device_v80(
    a_kept: Tensor,
    y_target: Tensor,
    w_down_kept_init: Tensor,
    *,
    ridge_mu: float,
    orig_dtype: torch.dtype,
    min_pivot: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    """Exact O(N_cal^2) dual-ridge refit for kept FFN neurons (OOC48/B04: NEVER forms [f, f]!).

    By OOC48, ``(A A^T + mu I) U = Y => W^* = U^T A`` satisfies the exact primal normal equation
    ``(A^T A + mu I) W^{*T} = A^T Y`` for ALL ``(N_cal, f_keep)`` without ever materializing an
    ``f_keep x f_keep`` Gram or Cholesky matrix! Rolls back fail-closed if non-SPD or nonfinite.
    """
    n_cal, _ = a_kept.shape
    dev = a_kept.device
    a64 = a_kept.to(torch.float64)
    y64 = y_target.to(torch.float64)
    mu = float(ridge_mu)

    m_dual = a64 @ a64.transpose(0, 1) + mu * torch.eye(n_cal, dtype=torch.float64, device=dev)
    u_sol, ok = _device_spd_cholesky_solve_f64(m_dual, y64, min_pivot=min_pivot)
    w_new_64 = u_sol.transpose(0, 1) @ a64  # [d_out, f_keep]

    w_cand = w_new_64.to(orig_dtype)
    ok_final = ok & torch.isfinite(w_cand).all()
    return torch.where(ok_final, w_cand, w_down_kept_init.to(orig_dtype)), ok_final


def _compute_obs_distortion_curve_from_salience_v80(
    salience: Tensor,
    width_grid: Sequence[int],
) -> Tensor:
    """Compute exact per-layer cumulative OBS pruning distortion for each width in width_grid."""
    f_dim = salience.shape[0]
    dev = salience.device
    sorted_sal, _ = torch.sort(salience.to(torch.float64), descending=False)
    cumsum_drop = torch.cat(
        [torch.zeros((1,), dtype=torch.float64, device=dev), torch.cumsum(sorted_sal, dim=0)],
        dim=0,
    )
    vals: list[Tensor] = []
    for w in width_grid:
        n_drop = max(0, min(f_dim, f_dim - int(w)))
        vals.append(cumsum_drop[n_drop])
    return torch.stack(vals, dim=0)



def _compress_moe_expert_device_v80(
    x_t64: Tensor,
    x_s64: Tensor,
    w_tok_t: Tensor,
    w_tok_s: Tensor,
    has_route_t: Tensor,
    has_route_s: Tensor,
    wg: Tensor,
    wu: Tensor,
    wd: Tensor,
    *,
    f_exp_keep: int,
    ridge_mu: float,
    compute_dtype: torch.dtype,
    fisher_diag: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compress one MoE expert on GPU via weighted Dual Ridge + Woodbury OBS (B13, 0 host syncs!).

    Masks unrouted tokens BEFORE multiplication so unrouted NaNs never contaminate finite outputs.
    Returns ``(y_t_contrib, y_s_contrib, wg_k, wu_k, wd_k, ok_bool_tensor)``.
    """
    wg64 = wg.to(torch.float64)
    wu64 = wu.to(torch.float64)
    wd64 = wd.to(torch.float64)
    f_exp = wg64.shape[0]
    d = wd64.shape[0]
    dev = x_t64.device

    act_t_raw = F.silu(x_t64 @ wg64.transpose(0, 1)) * (x_t64 @ wu64.transpose(0, 1))
    act_s_raw = F.silu(x_s64 @ wg64.transpose(0, 1)) * (x_s64 @ wu64.transpose(0, 1))
    y_t_raw = act_t_raw @ wd64.transpose(0, 1)
    y_t_safe = torch.where(has_route_t, y_t_raw, torch.zeros_like(y_t_raw))
    y_t_contrib = torch.where(has_route_t, w_tok_t * y_t_safe, torch.zeros_like(y_t_safe))

    if f_exp_keep >= f_exp:
        y_s_raw = act_s_raw @ wd64.transpose(0, 1)
        y_s_safe = torch.where(has_route_s, y_s_raw, torch.zeros_like(y_s_raw))
        y_s_contrib = torch.where(has_route_s, w_tok_s * y_s_safe, torch.zeros_like(y_s_safe))
        ok = torch.isfinite(wg).all() & torch.isfinite(wu).all() & torch.isfinite(wd).all()
        return y_t_contrib, y_s_contrib, wg.to(compute_dtype), wu.to(compute_dtype), wd.to(compute_dtype), ok

    # Weight activations by sqrt(routed_weight) on routed tokens (zero on unrouted -> exact weighted OBS!)
    sw_t = torch.where(has_route_t, torch.sqrt(w_tok_t.clamp_min(0.0)), torch.zeros_like(w_tok_t))
    sw_s = torch.where(has_route_s, torch.sqrt(w_tok_s.clamp_min(0.0)), torch.zeros_like(w_tok_s))
    a_t_w = torch.where(has_route_t, sw_t * act_t_raw, torch.zeros_like(act_t_raw))
    a_s_w = torch.where(has_route_s, sw_s * act_s_raw, torch.zeros_like(act_s_raw))
    y_t_w = torch.where(has_route_t, sw_t * y_t_safe, torch.zeros_like(y_t_safe))

    obs_e = tiled_dual_ridge_and_woodbury_obs_v80(
        [a_t_w],
        y_t_w,
        ridge_mu=ridge_mu,
        w_down_tiles=[wd64],
        fisher_diag=fisher_diag,
        compute_w_ridge=False,
    )
    sal_e = obs_e["salience_tiles"][0]
    _, top_i = torch.topk(sal_e, f_exp_keep, largest=True, sorted=True)
    keep_i, _ = torch.sort(top_i)

    wg_k = wg.to(compute_dtype).index_select(0, keep_i)
    wu_k = wu.to(compute_dtype).index_select(0, keep_i)
    wd_k_init = wd.to(compute_dtype).index_select(1, keep_i)
    a_s_k_w = a_s_w.index_select(1, keep_i)
    wd_k, refit_ok = _refit_kept_down_proj_device_v80(
        a_s_k_w, y_t_w, wd_k_init, ridge_mu=ridge_mu, orig_dtype=compute_dtype
    )
    ok_all = obs_e["ok"] & refit_ok & torch.isfinite(wg_k).all() & torch.isfinite(wu_k).all() & torch.isfinite(wd_k).all()

    act_s_k = act_s_raw.index_select(1, keep_i)
    y_s_k_raw = act_s_k @ wd_k.to(torch.float64).transpose(0, 1)
    y_s_k_safe = torch.where(has_route_s, y_s_k_raw, torch.zeros_like(y_s_k_raw))
    y_s_contrib = torch.where(has_route_s, w_tok_s * y_s_k_safe, torch.zeros_like(y_s_k_safe))
    return y_t_contrib, y_s_contrib, wg_k, wu_k, wd_k, ok_all


def _run_mixer_microbatched_device_v80(
    h_in: Tensor,
    in_norm_w: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    bq: Tensor | None,
    bk: Tensor | None,
    bv: Tensor | None,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_eps: float,
    rope_theta: float,
    rope_linear_factor: float,
    q_chunk: int,
    k_chunk: int,
    microbatch_m: int,
    doc_ids: Tensor | None,
) -> Tensor:
    """Microbatched pure-GPU mixer forward honoring planner ``microbatch_m`` (B04, 0 host syncs!)."""
    bsz, seq_len, _ = h_in.shape
    seq_step = max(1, min(bsz, microbatch_m // max(1, seq_len)))
    if seq_step >= bsz:
        xn = _rms_norm_device_v80(h_in, in_norm_w, eps=rms_eps)
        q = F.linear(xn, wq, bq).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
        k = F.linear(xn, wk, bk).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        v = F.linear(xn, wv, bv).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        q, k = _apply_rope_device_v80(q, k, rope_theta=rope_theta, rope_linear_factor=rope_linear_factor)
        attn = _tiled_causal_gqa_v80(q, k, v, q_chunk=q_chunk, k_chunk=k_chunk, doc_ids=doc_ids)
        attn_f = attn.transpose(1, 2).contiguous().view(bsz, seq_len, num_heads * head_dim)
        return h_in + F.linear(attn_f, wo)

    out_chunks: list[Tensor] = []
    for b0 in range(0, bsz, seq_step):
        b1 = min(bsz, b0 + seq_step)
        hb = h_in[b0:b1]
        db = doc_ids[b0:b1] if doc_ids is not None else None
        cur_b = b1 - b0
        xn = _rms_norm_device_v80(hb, in_norm_w, eps=rms_eps)
        q = F.linear(xn, wq, bq).view(cur_b, seq_len, num_heads, head_dim).transpose(1, 2)
        k = F.linear(xn, wk, bk).view(cur_b, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        v = F.linear(xn, wv, bv).view(cur_b, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        q, k = _apply_rope_device_v80(q, k, rope_theta=rope_theta, rope_linear_factor=rope_linear_factor)
        attn = _tiled_causal_gqa_v80(q, k, v, q_chunk=q_chunk, k_chunk=k_chunk, doc_ids=db)
        attn_f = attn.transpose(1, 2).contiguous().view(cur_b, seq_len, num_heads * head_dim)
        out_chunks.append(hb + F.linear(attn_f, wo))
    return torch.cat(out_chunks, dim=0)


def _gather_kept_ffn_weights_pure_device_v80(
    tile_iter_fn: Callable[[], Iterator[tuple[int, int, Tensor, Tensor, Tensor]]],
    keep_idx: Tensor,
    *,
    d: int,
    compute_dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-GPU tiled gather of kept FFN neurons (ZERO CPU dicts/cat/index_select, B01!)."""
    f_keep = keep_idx.shape[0]
    wg_kept = torch.zeros((f_keep, d), dtype=compute_dtype, device=device)
    wu_kept = torch.zeros((f_keep, d), dtype=compute_dtype, device=device)
    wd_kept = torch.zeros((d, f_keep), dtype=compute_dtype, device=device)
    for f0, f1, g_wg, g_wu, g_wd in tile_iter_fn():
        in_tile = (keep_idx >= f0) & (keep_idx < f1)
        loc = torch.where(in_tile, keep_idx - f0, torch.zeros_like(keep_idx))
        m_row = in_tile.unsqueeze(1)
        m_col = in_tile.unsqueeze(0)
        wg_kept = wg_kept + torch.where(m_row, g_wg.index_select(0, loc), torch.zeros_like(wg_kept))
        wu_kept = wu_kept + torch.where(m_row, g_wu.index_select(0, loc), torch.zeros_like(wu_kept))
        wd_kept = wd_kept + torch.where(m_col, g_wd.index_select(1, loc), torch.zeros_like(wd_kept))
    return wg_kept, wu_kept, wd_kept


def _validate_checkpoint_tensor_inventory_v80(
    tensor_names: set[str],
    prof: ModelProfileV80,
    sem: CheckpointSemanticsV80,
) -> tuple[bool, str]:
    """Fail-closed validation of EVERY tensor in a checkpoint against supported semantics (B14)."""
    expected_required: set[str] = {"model.embed_tokens.weight", "model.norm.weight"}
    expected_optional: set[str] = set()
    if sem.tie_word_embeddings:
        expected_optional.add("lm_head.weight")
    else:
        expected_required.add("lm_head.weight")

    is_moe = prof.num_experts > 0
    for l_i in range(prof.num_layers):
        pfx = f"model.layers.{l_i}"
        expected_required.update(
            {
                f"{pfx}.input_layernorm.weight",
                f"{pfx}.self_attn.q_proj.weight",
                f"{pfx}.self_attn.k_proj.weight",
                f"{pfx}.self_attn.v_proj.weight",
                f"{pfx}.self_attn.o_proj.weight",
                f"{pfx}.post_attention_layernorm.weight",
            }
        )
        bias_names = {
            f"{pfx}.self_attn.q_proj.bias",
            f"{pfx}.self_attn.k_proj.bias",
            f"{pfx}.self_attn.v_proj.bias",
        }
        if sem.attention_bias_expected:
            expected_required.update(bias_names)
        else:
            expected_optional.update(bias_names)
        if is_moe:
            expected_required.update(
                {
                    f"{pfx}.mlp.router.weight",
                    f"{pfx}.mlp.experts.gate_proj.weight",
                    f"{pfx}.mlp.experts.up_proj.weight",
                    f"{pfx}.mlp.experts.down_proj.weight",
                }
            )
        else:
            expected_required.update(
                {
                    f"{pfx}.mlp.gate_proj.weight",
                    f"{pfx}.mlp.up_proj.weight",
                    f"{pfx}.mlp.down_proj.weight",
                }
            )

    missing = sorted(expected_required - tensor_names)
    if missing:
        raise ValueError(
            f"Checkpoint missing required tensors for {sem.model_type!r} "
            f"(tie_word_embeddings={sem.tie_word_embeddings}, attention_bias={sem.attention_bias_expected}): "
            f"{missing[:8]}"
        )
    allowed = expected_required | expected_optional
    unsupported = sorted(tensor_names - allowed)
    if unsupported:
        raise ValueError(
            f"Checkpoint contains unsupported/unhandled tensors (fail-closed B14 — e.g. QK-norm, "
            f"o_proj.bias, lm_head.bias, or non-Chord MoE naming): {unsupported[:8]}"
        )
    has_lm_head = "lm_head.weight" in tensor_names
    lm_head_name = "lm_head.weight" if has_lm_head else "model.embed_tokens.weight"
    return has_lm_head, lm_head_name


def _run_full_schedule_pure_device_v80(
    weights: Mapping[str, Tensor],
    prof: ModelProfileV80,
    sem: CheckpointSemanticsV80,
    input_ids: Tensor,
    *,
    cfg: OOCTranspileConfigV80,
    f_tile: int,
    e_tile: int,
    c_v: int,
    microbatch_m: int,
    compute_dtype: torch.dtype,
    doc_ids: Tensor | None = None,
) -> dict[str, Any]:
    """Complete 1-pass / 2-pass transpilation schedule running 100% purely on device (B01/B19).

    Executes EVERY numerical stage (microbatched mixer, tiled dual/Woodbury OBS, pure-GPU tile
    gathering, global Bellman DP, MoE expert compression, vocab row-tile SVD, deployed-head
    damped diagonal Fisher-Newton RMSNorm rollback, and 4-pass KLD cert) with ZERO `.item()`,
    ZERO CPU tensors, ZERO host syncs, ZERO `[M, V]` allocs, ZERO `[B, H, T, T]` allocs, and
    ZERO `[f, f]` allocs — directly auditable under ``FakeTensorMode(allow_non_fake_inputs=False)``!
    """
    dev = input_ids.device
    bsz, seq_len = input_ids.shape
    n_cal = bsz * seq_len
    d = prof.hidden_dim
    is_moe = prof.num_experts > 0
    has_lm_head = "lm_head.weight" in weights
    lm_key = "lm_head.weight" if has_lm_head else "model.embed_tokens.weight"
    width_grid, default_keep = _ffn_candidate_width_grid(prof.ffn_dim, cfg.ffn_keep_ratio)
    f_exp_keep = max(1, min(prof.expert_ffn_dim, int(round(prof.expert_ffn_dim * cfg.ffn_keep_ratio)))) if is_moe else 0

    all_ok = torch.ones((), dtype=torch.bool, device=dev)

    # 1. Row-tiled embedding lookup (strictly c_v < V) + deferred pure-device ID validity (B18!)
    flat_ids = input_ids.reshape(-1)
    all_ok = all_ok & (flat_ids >= 0).all() & (flat_ids < prof.vocab_size).all()
    emb_w = weights["model.embed_tokens.weight"]
    h_emb = torch.zeros((n_cal, d), dtype=compute_dtype, device=dev)
    for r0 in range(0, prof.vocab_size, c_v):
        r1 = min(prof.vocab_size, r0 + c_v)
        wt = emb_w[r0:r1].to(compute_dtype)
        in_rng = (flat_ids >= r0) & (flat_ids < r1)
        loc = torch.where(in_rng, flat_ids - r0, torch.zeros_like(flat_ids))
        g = wt.index_select(0, loc)
        h_emb = h_emb + torch.where(in_rng.unsqueeze(-1), g, torch.zeros_like(g))
    h_emb = h_emb.view(bsz, seq_len, d)

    def _lm_iter() -> Iterator[tuple[int, int, Tensor]]:
        lm_w = weights[lm_key]
        for r0 in range(0, prof.vocab_size, c_v):
            r1 = min(prof.vocab_size, r0 + c_v)
            yield (r0, r1, lm_w[r0:r1].to(compute_dtype))

    def _lm_fetch(v0: int, v1: int) -> Tensor:
        return weights[lm_key][v0:v1].to(compute_dtype)

    def _run_mixer(l_i: int, h_in: Tensor) -> Tensor:
        pfx = f"model.layers.{l_i}"
        return _run_mixer_microbatched_device_v80(
            h_in,
            weights[f"{pfx}.input_layernorm.weight"].to(compute_dtype),
            weights[f"{pfx}.self_attn.q_proj.weight"].to(compute_dtype),
            weights[f"{pfx}.self_attn.k_proj.weight"].to(compute_dtype),
            weights[f"{pfx}.self_attn.v_proj.weight"].to(compute_dtype),
            weights[f"{pfx}.self_attn.o_proj.weight"].to(compute_dtype),
            weights[f"{pfx}.self_attn.q_proj.bias"].to(compute_dtype) if f"{pfx}.self_attn.q_proj.bias" in weights else None,
            weights[f"{pfx}.self_attn.k_proj.bias"].to(compute_dtype) if f"{pfx}.self_attn.k_proj.bias" in weights else None,
            weights[f"{pfx}.self_attn.v_proj.bias"].to(compute_dtype) if f"{pfx}.self_attn.v_proj.bias" in weights else None,
            num_heads=prof.num_heads,
            num_kv_heads=prof.num_kv_heads,
            head_dim=prof.head_dim,
            rms_eps=sem.rms_norm_eps,
            rope_theta=sem.rope_theta,
            rope_linear_factor=sem.rope_linear_factor,
            q_chunk=cfg.q_chunk,
            k_chunk=cfg.k_chunk,
            microbatch_m=microbatch_m,
            doc_ids=doc_ids,
        )

    fisher_diag: Tensor | None = None
    chosen_widths_t = torch.full((prof.num_layers,), f_exp_keep if is_moe else default_keep, dtype=torch.long, device=dev)

    if cfg.schedule == "2pass":
        h_t = h_emb
        dist_rows: list[Tensor] = []
        for l_i in range(prof.num_layers):
            h_mid = _run_mixer(l_i, h_t)
            pfx = f"model.layers.{l_i}"
            xm = _rms_norm_device_v80(
                h_mid, weights[f"{pfx}.post_attention_layernorm.weight"].to(compute_dtype), eps=sem.rms_norm_eps
            ).reshape(n_cal, d)
            if is_moe:
                rw = weights[f"{pfx}.mlp.router.weight"].to(compute_dtype)
                etiles = [
                    (
                        e0,
                        min(prof.num_experts, e0 + e_tile),
                        weights[f"{pfx}.mlp.experts.gate_proj.weight"][e0 : min(prof.num_experts, e0 + e_tile)].to(compute_dtype),
                        weights[f"{pfx}.mlp.experts.up_proj.weight"][e0 : min(prof.num_experts, e0 + e_tile)].to(compute_dtype),
                        weights[f"{pfx}.mlp.experts.down_proj.weight"][e0 : min(prof.num_experts, e0 + e_tile)].to(compute_dtype),
                    )
                    for e0 in range(0, prof.num_experts, e_tile)
                ]
                ym, _ = moe_expert_tile_forward_device_v80(xm, rw, etiles, topk=prof.moe_topk, router_tile_e=e_tile)
                h_t = h_mid + ym.view(bsz, seq_len, d)
            else:
                x64 = xm.to(torch.float64)
                y_acc = torch.zeros((n_cal, d), dtype=torch.float64, device=dev)
                a_tiles: list[Tensor] = []
                nsq_tiles: list[Tensor] = []
                for f0 in range(0, prof.ffn_dim, f_tile):
                    f1 = min(prof.ffn_dim, f0 + f_tile)
                    wg = weights[f"{pfx}.mlp.gate_proj.weight"][f0:f1].to(compute_dtype)
                    wu = weights[f"{pfx}.mlp.up_proj.weight"][f0:f1].to(compute_dtype)
                    wd = weights[f"{pfx}.mlp.down_proj.weight"][:, f0:f1].to(compute_dtype)
                    at = F.silu(x64 @ wg.to(torch.float64).transpose(0, 1)) * (x64 @ wu.to(torch.float64).transpose(0, 1))
                    wd64 = wd.to(torch.float64)
                    y_acc = y_acc + at @ wd64.transpose(0, 1)
                    a_tiles.append(at)
                    nsq_tiles.append(wd64.pow(2).sum(dim=0))
                obs1 = tiled_dual_ridge_and_woodbury_obs_v80(
                    a_tiles, y_acc, ridge_mu=cfg.ridge_mu, w_down_norm_sq_tiles=nsq_tiles, compute_w_ridge=False
                )
                all_ok = all_ok & obs1["ok"]
                sal_all = torch.cat(obs1["salience_tiles"], dim=0)
                dist_rows.append(_compute_obs_distortion_curve_from_salience_v80(sal_all, width_grid))
                h_t = h_mid + y_acc.to(compute_dtype).view(bsz, seq_len, d)

        h_t_fin = _rms_norm_device_v80(h_t, weights["model.norm.weight"].to(compute_dtype), eps=sem.rms_norm_eps).reshape(n_cal, d)
        fisher_diag = estimate_diagonal_fisher_jvp_device_v80(h_t_fin, _lm_iter, seed=cfg.seed)
        if not is_moe:
            chosen_widths_t, _, dp_ok = solve_global_ffn_dp_device_v80(
                torch.stack(dist_rows, dim=0), width_grid, prof.num_layers * default_keep, return_ok=True
            )
            all_ok = all_ok & dp_ok

    # Commit pass (pure device — uses static default_keep shape under FakeCUDA so no dynamic shapes!)
    h_tea = h_emb
    h_stu = h_emb.clone()
    compiled_out: dict[str, Tensor] = {}
    for l_i in range(prof.num_layers):
        pfx = f"model.layers.{l_i}"
        h_mid_t = _run_mixer(l_i, h_tea)
        h_mid_s = h_mid_t.clone() if l_i == 0 else _run_mixer(l_i, h_stu)
        pnw = weights[f"{pfx}.post_attention_layernorm.weight"].to(compute_dtype)
        xt = _rms_norm_device_v80(h_mid_t, pnw, eps=sem.rms_norm_eps).reshape(n_cal, d)
        xs = _rms_norm_device_v80(h_mid_s, pnw, eps=sem.rms_norm_eps).reshape(n_cal, d)
        if is_moe:
            rw = weights[f"{pfx}.mlp.router.weight"].to(compute_dtype)
            xt64, xs64, rw64 = xt.to(torch.float64), xs.to(torch.float64), rw.to(torch.float64)
            # Deterministic smallest-expert-ID tiled top-k merge (B13!)
            tv_t = torch.full((n_cal, prof.moe_topk), -float("inf"), dtype=torch.float64, device=dev)
            ti_t = torch.full((n_cal, prof.moe_topk), 1 << 60, dtype=torch.long, device=dev)
            tv_s = tv_t.clone()
            ti_s = ti_t.clone()
            for e0 in range(0, prof.num_experts, e_tile):
                e1 = min(prof.num_experts, e0 + e_tile)
                idx_t = torch.arange(e0, e1, dtype=torch.long, device=dev).unsqueeze(0).expand(n_cal, -1)
                lt = xt64 @ rw64[e0:e1].transpose(0, 1)
                ls = xs64 @ rw64[e0:e1].transpose(0, 1)
                tv_t, ti_t = _deterministic_topk_merge_device_v80(tv_t, ti_t, lt, idx_t, prof.moe_topk)
                tv_s, ti_s = _deterministic_topk_merge_device_v80(tv_s, ti_s, ls, idx_t, prof.moe_topk)
            tw_t, tw_s = F.softmax(tv_t, dim=-1), F.softmax(tv_s, dim=-1)
            out_t64 = torch.zeros_like(xt64)
            out_s64 = torch.zeros_like(xs64)
            for e0 in range(0, prof.num_experts, e_tile):
                e1 = min(prof.num_experts, e0 + e_tile)
                wg_t = weights[f"{pfx}.mlp.experts.gate_proj.weight"][e0:e1].to(compute_dtype)
                wu_t = weights[f"{pfx}.mlp.experts.up_proj.weight"][e0:e1].to(compute_dtype)
                wd_t = weights[f"{pfx}.mlp.experts.down_proj.weight"][e0:e1].to(compute_dtype)
                for le in range(e1 - e0):
                    eid = e0 + le
                    mt = ti_t == eid
                    ms = ti_s == eid
                    wt_t = torch.where(mt, tw_t, torch.zeros_like(tw_t)).sum(dim=-1, keepdim=True)
                    wt_s = torch.where(ms, tw_s, torch.zeros_like(tw_s)).sum(dim=-1, keepdim=True)
                    yt_c, ys_c, _, _, _, e_ok = _compress_moe_expert_device_v80(
                        xt64, xs64, wt_t, wt_s, mt.any(dim=-1, keepdim=True), ms.any(dim=-1, keepdim=True),
                        wg_t[le], wu_t[le], wd_t[le],
                        f_exp_keep=f_exp_keep, ridge_mu=cfg.ridge_mu, compute_dtype=compute_dtype,
                        fisher_diag=fisher_diag if cfg.schedule == "2pass" else None,
                    )
                    all_ok = all_ok & e_ok
                    out_t64 = out_t64 + yt_c
                    out_s64 = out_s64 + ys_c
            h_tea = h_mid_t + out_t64.to(compute_dtype).view(bsz, seq_len, d)
            h_stu = h_mid_s + out_s64.to(compute_dtype).view(bsz, seq_len, d)
        elif cfg.schedule == "1pass" and cfg.ffn_keep_ratio == 1.0:
            # Exact 1-pass passthrough matching production StreamingOOCTranspilerV80 (B01!)
            xt64, xs64 = xt.to(torch.float64), xs.to(torch.float64)
            y_t64 = torch.zeros((n_cal, d), dtype=torch.float64, device=dev)
            y_s64 = torch.zeros((n_cal, d), dtype=torch.float64, device=dev)
            for f0 in range(0, prof.ffn_dim, f_tile):
                f1 = min(prof.ffn_dim, f0 + f_tile)
                wg = weights[f"{pfx}.mlp.gate_proj.weight"][f0:f1].to(compute_dtype)
                wu = weights[f"{pfx}.mlp.up_proj.weight"][f0:f1].to(compute_dtype)
                wd = weights[f"{pfx}.mlp.down_proj.weight"][:, f0:f1].to(compute_dtype)
                wg64, wu64, wd64 = wg.to(torch.float64), wu.to(torch.float64), wd.to(torch.float64)
                y_t64 = y_t64 + (F.silu(xt64 @ wg64.transpose(0, 1)) * (xt64 @ wu64.transpose(0, 1))) @ wd64.transpose(0, 1)
                y_s64 = y_s64 + (F.silu(xs64 @ wg64.transpose(0, 1)) * (xs64 @ wu64.transpose(0, 1))) @ wd64.transpose(0, 1)
            h_tea = h_mid_t + y_t64.to(compute_dtype).view(bsz, seq_len, d)
            h_stu = h_mid_s + y_s64.to(compute_dtype).view(bsz, seq_len, d)
        else:
            xt64, xs64 = xt.to(torch.float64), xs.to(torch.float64)
            fw_vec = fisher_diag.clamp_min(0.0) if (cfg.schedule == "2pass" and fisher_diag is not None) else torch.ones((d,), dtype=torch.float64, device=dev)
            y_acc = torch.zeros((n_cal, d), dtype=torch.float64, device=dev)
            a_t_tiles: list[Tensor] = []
            a_s_tiles: list[Tensor] = []
            nsq_tiles: list[Tensor] = []
            for f0 in range(0, prof.ffn_dim, f_tile):
                f1 = min(prof.ffn_dim, f0 + f_tile)
                wg = weights[f"{pfx}.mlp.gate_proj.weight"][f0:f1].to(compute_dtype)
                wu = weights[f"{pfx}.mlp.up_proj.weight"][f0:f1].to(compute_dtype)
                wd = weights[f"{pfx}.mlp.down_proj.weight"][:, f0:f1].to(compute_dtype)
                att = F.silu(xt64 @ wg.to(torch.float64).transpose(0, 1)) * (xt64 @ wu.to(torch.float64).transpose(0, 1))
                ass = F.silu(xs64 @ wg.to(torch.float64).transpose(0, 1)) * (xs64 @ wu.to(torch.float64).transpose(0, 1))
                wd64 = wd.to(torch.float64)
                y_acc = y_acc + att @ wd64.transpose(0, 1)
                a_t_tiles.append(att)
                a_s_tiles.append(ass)
                nsq_tiles.append((wd64.pow(2) * fw_vec.unsqueeze(1)).sum(dim=0))
            obs_c = tiled_dual_ridge_and_woodbury_obs_v80(
                a_t_tiles, y_acc, ridge_mu=cfg.ridge_mu, w_down_norm_sq_tiles=nsq_tiles,
                fisher_diag=fisher_diag if cfg.schedule == "2pass" else None, compute_w_ridge=False
            )
            all_ok = all_ok & obs_c["ok"]
            sal_all = torch.cat(obs_c["salience_tiles"], dim=0)
            # Execute the ACTUAL DP-selected per-layer width chosen_widths_t[l_i] purely on device
            # via exact zero-masking of pruned columns (ZERO .item(), ZERO dynamic shapes, B01/B19!)
            _, sal_order = torch.sort(sal_all, descending=True, stable=True)
            w_l = chosen_widths_t[l_i]
            keep_rank_mask = torch.arange(prof.ffn_dim, dtype=torch.long, device=dev) < w_l
            a_s_ordered = torch.cat(a_s_tiles, dim=1).index_select(1, sal_order)
            a_s_masked = torch.where(keep_rank_mask.unsqueeze(0), a_s_ordered, torch.zeros_like(a_s_ordered))

            # Stream down_proj init in tiles & mask pruned columns purely on device
            wd_init_ordered = torch.zeros((d, prof.ffn_dim), dtype=compute_dtype, device=dev)
            for f0 in range(0, prof.ffn_dim, f_tile):
                f1 = min(prof.ffn_dim, f0 + f_tile)
                wd_tile = weights[f"{pfx}.mlp.down_proj.weight"][:, f0:f1].to(compute_dtype)
                in_t = (sal_order >= f0) & (sal_order < f1) & keep_rank_mask
                loc = torch.where(in_t, sal_order - f0, torch.zeros_like(sal_order))
                wd_init_ordered = wd_init_ordered + torch.where(
                    in_t.unsqueeze(0), wd_tile.index_select(1, loc), torch.zeros_like(wd_init_ordered)
                )

            y_tgt = (
                (h_mid_t.reshape(n_cal, d).to(torch.float64) + y_acc - h_mid_s.reshape(n_cal, d).to(torch.float64))
                if cfg.schedule == "2pass"
                else y_acc
            )
            wd_k, r_ok = _refit_kept_down_proj_device_v80(
                a_s_masked, y_tgt, wd_init_ordered, ridge_mu=cfg.ridge_mu, orig_dtype=compute_dtype
            )
            wd_k = torch.where(keep_rank_mask.unsqueeze(0), wd_k, torch.zeros_like(wd_k))
            all_ok = all_ok & r_ok
            compiled_out[f"{pfx}.mlp.down_proj.weight"] = wd_k
            h_tea = h_mid_t + y_acc.to(compute_dtype).view(bsz, seq_len, d)
            h_stu = h_mid_s + (a_s_masked @ wd_k.to(torch.float64).transpose(0, 1)).to(compute_dtype).view(bsz, seq_len, d)

    norm_w = weights["model.norm.weight"].to(compute_dtype)
    h_tea_fin = _rms_norm_device_v80(h_tea, norm_w, eps=sem.rms_norm_eps).reshape(n_cal, d)
    h_stu_pre = h_stu.reshape(n_cal, d)

    # Compile Head+Tail vocab BEFORE terminal RMSNorm without storing full-vocab dicts on GPU (B04/B12)!
    stu_logit_fn: Callable[[Tensor, int, int], Tensor] | None = None
    stu_iter_fn: Callable[[], Iterator[tuple[int, int, Tensor]]] | None = None
    if cfg.vocab_tail_rank > 0:
        v_head = min(cfg.vocab_head_size, prof.vocab_size)
        vc = vocab_row_tile_svd_and_compile_v80(
            _lm_iter,
            vocab_size=prof.vocab_size,
            hidden_dim=d,
            head_size=v_head,
            tail_rank=cfg.vocab_tail_rank,
            device=dev,
            orig_dtype=compute_dtype,
            jacobi_sweeps=cfg.jacobi_sweeps,
            on_head_tile=lambda r0, r1, t: None,
            on_tail_u_tile=lambda r0, r1, t: None,
        )
        all_ok = all_ok & vc["eig_ok"]
        v_basis = vc["v_basis"]
        v_basis_f64 = vc["v_basis_f64"]

        def _dep_logit_fn(h_s: Tensor, v0: int, v1: int) -> Tensor:
            # Exact deployed factorized path matching production: project via FP64 basis -> compute_dtype (B01/B12)!
            wt = _lm_fetch(v0, v1)
            parts: list[Tensor] = []
            if v0 < v_head:
                he = min(v1, v_head)
                parts.append(h_s @ wt[: he - v0].transpose(0, 1))
            if v1 > v_head:
                ts = max(v0, v_head)
                u_tile = (wt[ts - v0 :].to(torch.float64) @ v_basis_f64).to(compute_dtype)
                parts.append((h_s @ v_basis) @ u_tile.transpose(0, 1))
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

        def _dep_iter_fn() -> Iterator[tuple[int, int, Tensor]]:
            for r0, r1, wt in _lm_iter():
                parts: list[Tensor] = []
                if r0 < v_head:
                    he = min(r1, v_head)
                    parts.append(wt[: he - r0])
                if r1 > v_head:
                    ts = max(r0, v_head)
                    u_tile = (wt[ts - r0 :].to(torch.float64) @ v_basis_f64).to(compute_dtype)
                    parts.append(u_tile @ v_basis.transpose(0, 1))
                yield (r0, r1, parts[0] if len(parts) == 1 else torch.cat(parts, dim=0))

        stu_logit_fn = _dep_logit_fn
        stu_iter_fn = _dep_iter_fn

    norm_out = norm_w
    if cfg.fit_terminal_rms_gain:
        norm_out, _, _, _ = fit_terminal_rms_gain_streamed_v80(
            h_tea_fin,
            h_stu_pre,
            norm_w,
            _lm_iter,
            _lm_fetch,
            vocab_size=prof.vocab_size,
            chunk_v=c_v,
            rms_eps=sem.rms_norm_eps,
            student_logit_tile_fn=stu_logit_fn,
            student_vocab_tile_iter_fn=stu_iter_fn,
        )
    h_stu_fin = _rms_norm_device_v80(h_stu_pre, norm_out, eps=sem.rms_norm_eps)
    cert = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (
            h_tea_fin @ _lm_fetch(v0, v1).transpose(0, 1),
            stu_logit_fn(h_stu_fin, v0, v1) if stu_logit_fn is not None else (h_stu_fin @ _lm_fetch(v0, v1).transpose(0, 1)),
            None,
        ),
        num_tokens=n_cal,
        vocab_size=prof.vocab_size,
        chunk_v=c_v,
        device=dev,
    )
    all_ok = all_ok & cert["all_finite"] & cert["ts_sandwich_ok"]
    return {
        "all_ok": all_ok,
        "kl_ts": cert["kl_ts"],
        "chosen_widths_t": chosen_widths_t,
        "h_tea_fin": h_tea_fin,
        "h_stu_fin": h_stu_fin,
        "norm_out": norm_out,
    }


def _publish_staged_checkpoint_atomically_v80(stage_dir: Path, final_dir: Path) -> None:
    """Transactional backup-and-restore checkpoint publication (B17).

    Moves all existing checkpoint artifacts in ``final_dir`` into a sibling backup directory BEFORE
    installing new staged files; on ANY exception during replacement, removes every newly placed
    file and restores ALL backed-up files intact so previous checkpoints are NEVER corrupted!
    """
    final_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(tempfile.mkdtemp(prefix=".chord_v80_bak_", dir=str(final_dir.parent)))
    moved_to_backup: list[str] = []
    placed_in_final: list[str] = []

    def _is_ckpt_file(name: str) -> bool:
        return name.endswith(".safetensors") or name in (
            "model.safetensors.index.json",
            "config.json",
            "chord_manifest.json",
        )

    restore_ok = True
    try:
        # Step 1: back up all existing checkpoint files from final_dir -> backup_dir
        for existing in sorted(final_dir.iterdir(), key=lambda p: p.name):
            if existing.is_file() and _is_ckpt_file(existing.name):
                os.replace(existing, backup_dir / existing.name)
                moved_to_backup.append(existing.name)

        # Step 2: move all newly staged files from stage_dir -> final_dir
        for src in sorted(stage_dir.iterdir(), key=lambda p: p.name):
            if src.is_file():
                os.replace(src, final_dir / src.name)
                placed_in_final.append(src.name)
    except Exception as pub_exc:
        # Transactional rollback: remove partially placed new files & restore EVERY backed-up file!
        # If ANY restoration step fails, PRESERVE backup_dir on disk and report its path (B17)!
        for fname in placed_in_final:
            try:
                p = final_dir / fname
                if p.exists():
                    p.unlink()
            except OSError:
                restore_ok = False
        for fname in moved_to_backup:
            try:
                src_b = backup_dir / fname
                if src_b.exists():
                    os.replace(src_b, final_dir / fname)
            except OSError:
                restore_ok = False
        if not restore_ok:
            raise OSError(
                f"Checkpoint publication AND rollback failed; original backup preserved at {backup_dir} (B17)"
            ) from pub_exc
        raise
    finally:
        if restore_ok:
            shutil.rmtree(backup_dir, ignore_errors=True)


class StreamingOOCTranspilerV80:
    """Optimal 3-tier SSD -> pinned RAM -> double-buffered 3-stream GPU streaming transpiler.

    Implements 1-pass causal (exact ``1.00x W_in + 1.00x W_out`` in passthrough) and 2-pass globally
    coupled DP + terminal-Fisher schedules with strict CUDA event lifetimes & single compute-stream
    ownership (B02), mechanical VRAM/RAM/disk enforcement (B03/B17), microbatch execution &
    streaming vocab/MoE compilation (B04/B13), exact physical I/O tracking & frozen sequential
    cache (B05), deployed-head factorized terminal Fisher-Newton rollback (B12), faithful HF
    checkpoint semantics (B14/B15), and transactional atomic staged publication with complete
    ``eval_suite_v73`` provenance (B10/B17/B19).
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        output_dir: str | Path,
        *,
        cfg: OOCTranspileConfigV80,
        hw: HardwareProfileV80,
        device: torch.device,
        compute_dtype: torch.dtype | None = None,
        pread_fn: Callable[[int, int, int], bytes] = os.pread,
        preadv_fn: Callable[[int, Sequence[Any], int], int] = os.preadv,
        pwritev_fn: Callable[[int, Sequence[Any], int], int] = os.pwritev,
    ) -> None:
        cfg.validate()
        hw.validate()
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        # Reject source/destination collision (B17)!
        if (
            self.checkpoint_dir == self.output_dir
            or self.checkpoint_dir in self.output_dir.parents
            or self.output_dir in self.checkpoint_dir.parents
        ):
            raise ValueError(
                f"output_dir ({self.output_dir}) must not equal or overlap checkpoint_dir ({self.checkpoint_dir})"
            )
        self.cfg = cfg
        self.hw = hw
        self.device = device
        self.compute_dtype = compute_dtype
        self._pread_fn = pread_fn
        self._preadv_fn = preadv_fn
        self._pwritev_fn = pwritev_fn

    def _stream_tensor_to_gpu(
        self,
        reader: LazySafetensorsReaderV80,
        streamer: DoubleBufferedGPUStreamerV80,
        name: str,
        slot_idx: int,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        """Safe H2D -> compute-stream clone -> input-slot release + caller-stream join (B02)."""
        host_buf = streamer.acquire_host_in_slot(slot_idx)
        h_t = reader.read_tensor_into_buffer(name, host_buf)
        with streamer.use_input_slot(slot_idx, h_t) as g_t:
            out = g_t.to(compute_dtype).clone()
        streamer.synchronize_compute_to_current()
        return out

    def _run_layer_mixer_gpu(
        self,
        reader: LazySafetensorsReaderV80,
        streamer: DoubleBufferedGPUStreamerV80,
        layer_idx: int,
        h_in: Tensor,
        prof: ModelProfileV80,
        sem: CheckpointSemanticsV80,
        compute_dtype: torch.dtype,
        microbatch_m: int,
        doc_ids: Tensor | None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Stream one layer's mixer safely via use_input_slot & run microbatched GQA (B02/B04/B14)."""
        pfx = f"model.layers.{layer_idx}"
        in_norm_w = self._stream_tensor_to_gpu(reader, streamer, f"{pfx}.input_layernorm.weight", 0, compute_dtype)
        wq = self._stream_tensor_to_gpu(reader, streamer, f"{pfx}.self_attn.q_proj.weight", 1, compute_dtype)
        wk = self._stream_tensor_to_gpu(reader, streamer, f"{pfx}.self_attn.k_proj.weight", 0, compute_dtype)
        wv = self._stream_tensor_to_gpu(reader, streamer, f"{pfx}.self_attn.v_proj.weight", 1, compute_dtype)
        wo = self._stream_tensor_to_gpu(reader, streamer, f"{pfx}.self_attn.o_proj.weight", 0, compute_dtype)
        bq = (
            self._stream_tensor_to_gpu(reader, streamer, f"{pfx}.self_attn.q_proj.bias", 1, compute_dtype)
            if reader.has_tensor(f"{pfx}.self_attn.q_proj.bias")
            else None
        )
        bk = (
            self._stream_tensor_to_gpu(reader, streamer, f"{pfx}.self_attn.k_proj.bias", 0, compute_dtype)
            if reader.has_tensor(f"{pfx}.self_attn.k_proj.bias")
            else None
        )
        bv = (
            self._stream_tensor_to_gpu(reader, streamer, f"{pfx}.self_attn.v_proj.bias", 1, compute_dtype)
            if reader.has_tensor(f"{pfx}.self_attn.v_proj.bias")
            else None
        )
        post_norm_w = self._stream_tensor_to_gpu(
            reader, streamer, f"{pfx}.post_attention_layernorm.weight", 0, compute_dtype
        )

        with streamer.compute_context():
            h_mid = _run_mixer_microbatched_device_v80(
                h_in,
                in_norm_w,
                wq,
                wk,
                wv,
                wo,
                bq,
                bk,
                bv,
                num_heads=prof.num_heads,
                num_kv_heads=prof.num_kv_heads,
                head_dim=prof.head_dim,
                rms_eps=sem.rms_norm_eps,
                rope_theta=sem.rope_theta,
                rope_linear_factor=sem.rope_linear_factor,
                q_chunk=self.cfg.q_chunk,
                k_chunk=self.cfg.k_chunk,
                microbatch_m=microbatch_m,
                doc_ids=doc_ids,
            )

        mixer_tensors: dict[str, Tensor] = {
            f"{pfx}.input_layernorm.weight": in_norm_w,
            f"{pfx}.self_attn.q_proj.weight": wq,
            f"{pfx}.self_attn.k_proj.weight": wk,
            f"{pfx}.self_attn.v_proj.weight": wv,
            f"{pfx}.self_attn.o_proj.weight": wo,
            f"{pfx}.post_attention_layernorm.weight": post_norm_w,
        }
        if bq is not None:
            mixer_tensors[f"{pfx}.self_attn.q_proj.bias"] = bq
        if bk is not None:
            mixer_tensors[f"{pfx}.self_attn.k_proj.bias"] = bk
        if bv is not None:
            mixer_tensors[f"{pfx}.self_attn.v_proj.bias"] = bv
        streamer.synchronize_compute_to_current()
        return h_mid, mixer_tensors

    def _stream_embed_lookup(
        self,
        reader: LazySafetensorsReaderV80,
        streamer: DoubleBufferedGPUStreamerV80,
        input_ids: Tensor,
        *,
        c_v: int,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        """Stream embed_tokens.weight in row tiles c_v < V on GPU with strict slot lifetimes (B02)."""
        emb_meta = reader.meta("model.embed_tokens.weight")
        v_tot, d = emb_meta.shape
        bsz, seq_len = input_ids.shape
        flat_ids = input_ids.reshape(-1).to(device=self.device, dtype=torch.long)
        out = torch.zeros((bsz * seq_len, d), dtype=compute_dtype, device=self.device)
        for slot_step, r0 in enumerate(range(0, v_tot, c_v)):
            nr = min(c_v, v_tot - r0)
            host_buf = streamer.acquire_host_in_slot(slot_step)
            h_tile = reader.read_slice_2d_into_buffer(
                "model.embed_tokens.weight", r0, nr, 0, d, host_buf
            )
            with streamer.use_input_slot(slot_step, h_tile) as g_tile:
                gt = g_tile.to(compute_dtype)
                in_rng = (flat_ids >= r0) & (flat_ids < r0 + nr)
                local_idx = torch.where(in_rng, flat_ids - r0, torch.zeros_like(flat_ids))
                gathered = gt.index_select(0, local_idx)
                out = out + torch.where(in_rng.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        streamer.synchronize_compute_to_current()
        return out.view(bsz, seq_len, d)

    def _stream_dense_ffn_pass1_obs(
        self,
        reader: LazySafetensorsReaderV80,
        streamer: DoubleBufferedGPUStreamerV80,
        layer_idx: int,
        x_mlp_2d: Tensor,
        *,
        f_dim: int,
        f_tile: int,
        compute_dtype: torch.dtype,
        base_live_gpu: int,
        base_live_host: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Pass 1 tiled dense FFN: strictly O(f_tile) weight VRAM & exact dual/Woodbury OBS (B03/B04)."""
        pfx = f"model.layers.{layer_idx}.mlp"
        n_cal, d = x_mlp_2d.shape
        x64 = x_mlp_2d.to(torch.float64)
        y_acc = torch.zeros((n_cal, d), dtype=torch.float64, device=self.device)
        a_tiles: list[Tensor] = []
        norm_sq_tiles: list[Tensor] = []

        # Account for ALL concurrent FP64 dual solver matrices + activations + kept weights (B03)!
        dual_work_bytes = (
            8 * (12 * n_cal * n_cal + 4 * n_cal * d + 4 * n_cal * f_dim)
            + 3 * f_dim * d * compute_dtype.itemsize
        )
        streamer.record_live_bytes(base_live_gpu + dual_work_bytes, base_live_host + reader.cache.used_bytes)

        slot_step = 0
        for f0 in range(0, f_dim, f_tile):
            nf = min(f_tile, f_dim - f0)
            hb0 = streamer.acquire_host_in_slot(slot_step)
            h_wg = reader.read_slice_2d_into_buffer(f"{pfx}.gate_proj.weight", f0, nf, 0, d, hb0)
            with streamer.use_input_slot(slot_step, h_wg) as g_wg_v:
                g_wg = g_wg_v.to(compute_dtype).clone()
            slot_step += 1

            hb1 = streamer.acquire_host_in_slot(slot_step)
            h_wu = reader.read_slice_2d_into_buffer(f"{pfx}.up_proj.weight", f0, nf, 0, d, hb1)
            with streamer.use_input_slot(slot_step, h_wu) as g_wu_v:
                g_wu = g_wu_v.to(compute_dtype).clone()
            slot_step += 1

            hb2 = streamer.acquire_host_in_slot(slot_step)
            h_wd = reader.read_slice_2d_into_buffer(f"{pfx}.down_proj.weight", 0, d, f0, nf, hb2)
            with streamer.use_input_slot(slot_step, h_wd) as g_wd_v:
                g_wd = g_wd_v.to(compute_dtype).clone()
            slot_step += 1

            with streamer.compute_context():
                a_t = F.silu(x64 @ g_wg.to(torch.float64).transpose(0, 1)) * (
                    x64 @ g_wu.to(torch.float64).transpose(0, 1)
                )
                wd64 = g_wd.to(torch.float64)
                y_acc = y_acc + a_t @ wd64.transpose(0, 1)
                a_tiles.append(a_t)
                norm_sq_tiles.append(wd64.pow(2).sum(dim=0))

        obs_out = tiled_dual_ridge_and_woodbury_obs_v80(
            a_tiles,
            y_acc,
            ridge_mu=self.cfg.ridge_mu,
            w_down_norm_sq_tiles=norm_sq_tiles,
            compute_w_ridge=False,
        )
        sal_all = torch.cat(obs_out["salience_tiles"], dim=0)
        return y_acc.to(compute_dtype), sal_all, obs_out["ok"]

    def _stream_moe_pass1_gpu(
        self,
        reader: LazySafetensorsReaderV80,
        streamer: DoubleBufferedGPUStreamerV80,
        layer_idx: int,
        x_mlp_2d: Tensor,
        prof: ModelProfileV80,
        *,
        e_tile: int,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        """Pass 1 lazy O(E_tile) MoE forward with streamed [E_tile, d] router tiles (B02/B13)."""
        pfx = f"model.layers.{layer_idx}.mlp"

        def _gen_router_tiles() -> Iterator[tuple[int, int, Tensor]]:
            r_slot = 0
            for e0 in range(0, prof.num_experts, e_tile):
                ne = min(e_tile, prof.num_experts - e0)
                hb = streamer.acquire_host_in_slot(r_slot)
                h_rw = reader.read_slice_2d_into_buffer(
                    f"{pfx}.router.weight", e0, ne, 0, prof.hidden_dim, hb
                )
                with streamer.use_input_slot(r_slot, h_rw) as gv:
                    g_rw = gv.to(compute_dtype).clone()
                r_slot += 1
                yield (e0, e0 + ne, g_rw)

        def _gen_expert_tiles() -> Iterator[tuple[int, int, Tensor, Tensor, Tensor]]:
            slot_step = 0
            for e0 in range(0, prof.num_experts, e_tile):
                ne = min(e_tile, prof.num_experts - e0)
                hb0 = streamer.acquire_host_in_slot(slot_step)
                h_wg = reader.read_slice_3d_first_dim_into_buffer(f"{pfx}.experts.gate_proj.weight", e0, ne, hb0)
                with streamer.use_input_slot(slot_step, h_wg) as gv:
                    g_wg = gv.to(compute_dtype).clone()
                slot_step += 1

                hb1 = streamer.acquire_host_in_slot(slot_step)
                h_wu = reader.read_slice_3d_first_dim_into_buffer(f"{pfx}.experts.up_proj.weight", e0, ne, hb1)
                with streamer.use_input_slot(slot_step, h_wu) as gv:
                    g_wu = gv.to(compute_dtype).clone()
                slot_step += 1

                hb2 = streamer.acquire_host_in_slot(slot_step)
                h_wd = reader.read_slice_3d_first_dim_into_buffer(f"{pfx}.experts.down_proj.weight", e0, ne, hb2)
                with streamer.use_input_slot(slot_step, h_wd) as gv:
                    g_wd = gv.to(compute_dtype).clone()
                slot_step += 1

                yield (e0, e0 + ne, g_wg, g_wu, g_wd)

        with streamer.compute_context():
            y_moe, _ = moe_expert_tile_forward_device_v80(
                x_mlp_2d, _gen_router_tiles, _gen_expert_tiles(), topk=prof.moe_topk, router_tile_e=e_tile
            )
        streamer.synchronize_compute_to_current()
        return y_moe

    def run(
        self,
        input_ids: Tensor,
        *,
        doc_ids: Tensor | None = None,
        work_bytes_override: int | None = None,
        cache_cap_override: int | None = None,
        slot_bytes_override: int | None = None,
        f_tile_override: int | None = None,
        e_tile_override: int | None = None,
        c_v_override: int | None = None,
        calibration_source: str = "caller_tensor",
        hf_model_label: str | None = None,
        mode_label: str = "ooc_transpile",
    ) -> dict[str, Any]:
        """Execute full out-of-core streaming transpilation with atomic staged publication."""
        t0 = time.perf_counter()

        # 1. Inspect metadata ONLY (zero payload weight reads!)
        with LazySafetensorsReaderV80(
            self.checkpoint_dir,
            host_cache_bytes=0,
            pread_fn=self._pread_fn,
            preadv_fn=self._preadv_fn,
        ) as probe_reader:
            total_w_in = probe_reader.total_weight_bytes
            emb_meta = probe_reader.meta("model.embed_tokens.weight")
            raw_dtype = emb_meta.torch_dtype
            elem_b = emb_meta.elem_bytes
            tensor_names = set(probe_reader.entries.keys())

        compute_dtype = self.compute_dtype or raw_dtype
        out_elem_b = compute_dtype.itemsize
        prof, raw_cfg = parse_model_profile_from_config_json_v80(
            self.checkpoint_dir / "config.json",
            total_w_in_bytes=total_w_in,
            weight_elem_bytes=elem_b,
            out_elem_bytes=out_elem_b,
        )
        sem = _extract_checkpoint_semantics_v80(raw_cfg, self.cfg)
        has_lm_head, lm_head_name = _validate_checkpoint_tensor_inventory_v80(tensor_names, prof, sem)

        # Strict input_ids validation (no bool/float/OOB, B18)!
        clean_input_ids = _validate_input_ids_v80(input_ids, prof.vocab_size)
        bsz, seq_len = clean_input_ids.shape
        n_cal = bsz * seq_len

        # 2. Pure-host optimal tile planning under exact (VRAM, RAM) caps (B01/B03/B04/B15)
        planner = TileBudgetPlannerV80()
        plan = planner.plan(
            prof,
            self.hw,
            n_cal=n_cal,
            min_microbatch=seq_len,
            work_bytes_override=work_bytes_override,
        )
        f_tile = _validate_int(f_tile_override, "f_tile_override", min_val=1, max_val=prof.ffn_dim) if f_tile_override is not None else plan.f_tile
        e_tile = _validate_int(e_tile_override, "e_tile_override", min_val=1, max_val=max(1, prof.num_experts)) if e_tile_override is not None else plan.e_tile
        c_v = _validate_int(c_v_override, "c_v_override", min_val=1, max_val=prof.vocab_size - 1) if c_v_override is not None else plan.c_v
        slots = plan.slots
        microbatch_m = plan.microbatch_m

        # Size slot arena for BOTH input source dtype AND expanded compute/output dtype (B15)!
        max_eb = max(elem_b, out_elem_b)
        max_single_tile = max(
            prof.mixer_bytes(max_eb),
            prof.ffn_tile_bytes(f_tile, max_eb) // 3,
            prof.vocab_tile_bytes(c_v, max_eb),
            (e_tile * prof.expert_bytes(max_eb) // 3) if prof.num_experts > 0 else 0,
            prof.hidden_dim * prof.hidden_dim * max_eb,
            4096,
        )
        slot_bytes = (
            _validate_int(slot_bytes_override, "slot_bytes_override", min_val=max_single_tile)
            if slot_bytes_override is not None
            else page_align_bytes(max(plan.slot_p_bytes, max_single_tile))
        )

        # Mechanically validate cache_cap_override against remaining host RAM budget (B03/B18)!
        arena_host_bytes = 2 * slots * slot_bytes
        max_legal_cache = max(0, self.hw.ram_cap_bytes - arena_host_bytes - self.hw.host_os_overhead_bytes)
        if cache_cap_override is not None:
            cache_cap = _validate_int(cache_cap_override, "cache_cap_override", min_val=0)
            if cache_cap > max_legal_cache:
                raise ValueError(
                    f"cache_cap_override={cache_cap} B exceeds remaining host RAM budget {max_legal_cache} B "
                    f"(ram_cap={self.hw.ram_cap_bytes}, host_arenas={arena_host_bytes}, os_ovh={self.hw.host_os_overhead_bytes})"
                )
        else:
            cache_cap = min(plan.host_cache_cap_bytes, max_legal_cache)

        use_spill = self.cfg.force_activation_spill or plan.activation_spill_needed

        streamer = DoubleBufferedGPUStreamerV80(
            slot_bytes=slot_bytes,
            device=self.device,
            slots=slots,
            vram_cap_bytes=self.hw.vram_cap_bytes,
            ram_cap_bytes=self.hw.ram_cap_bytes,
        )

        doc_dev = doc_ids.to(device=self.device) if doc_ids is not None else None
        width_grid, default_keep = _ffn_candidate_width_grid(prof.ffn_dim, self.cfg.ffn_keep_ratio)
        is_moe = prof.num_experts > 0
        f_exp_keep = max(1, min(prof.expert_ffn_dim, int(round(prof.expert_ffn_dim * self.cfg.ffn_keep_ratio)))) if is_moe else 0
        r_eff_vocab = min(self.cfg.vocab_tail_rank, prof.hidden_dim) if self.cfg.vocab_tail_rank > 0 else 0
        v_head_eff = min(self.cfg.vocab_head_size, prof.vocab_size) if self.cfg.vocab_tail_rank > 0 else prof.vocab_size

        # Upfront mechanical disk preflight BEFORE creating spill or shard files (B17)!
        act_frame_b_pre = n_cal * prof.hidden_dim * compute_dtype.itemsize
        est_spill_bytes = (act_frame_b_pre * (prof.num_layers if self.cfg.schedule == "1pass" else 1)) if use_spill else 0
        est_meta_bytes = len(json.dumps(raw_cfg, indent=2, sort_keys=True).encode("utf-8")) + 128 * len(tensor_names) + 10_240
        if est_spill_bytes + est_meta_bytes >= self.hw.disk_cap_bytes:
            raise OSError(
                f"Estimated metadata+spill disk overhead ({est_spill_bytes + est_meta_bytes} B) "
                f"exceeds disk_cap_bytes ({self.hw.disk_cap_bytes} B) before staging (B17)"
            )
        shard_disk_cap = self.hw.disk_cap_bytes - est_spill_bytes - est_meta_bytes

        # Create fresh atomic staging directory (NEVER touch destination output_dir until 100% valid, B10/B17!)
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=".chord_v80_stage_", dir=str(self.output_dir.parent)))
        spill_store: _ActivationSpillStoreV80 | None = None
        reader: LazySafetensorsReaderV80 | None = None
        writer: StreamingSafetensorsWriterV80 | None = None
        staged_vocab_reader: LazySafetensorsReaderV80 | None = None
        compute_stack = contextlib.ExitStack()

        def _build_output_specs(chosen_widths: list[int]) -> list[tuple[str, torch.dtype, tuple[int, ...]]]:
            specs: list[tuple[str, torch.dtype, tuple[int, ...]]] = [
                ("model.embed_tokens.weight", compute_dtype, (prof.vocab_size, prof.hidden_dim))
            ]
            for l_i in range(prof.num_layers):
                pfx = f"model.layers.{l_i}"
                q_dim = prof.num_heads * prof.head_dim
                kv_dim = prof.num_kv_heads * prof.head_dim
                specs.extend(
                    [
                        (f"{pfx}.input_layernorm.weight", compute_dtype, (prof.hidden_dim,)),
                        (f"{pfx}.self_attn.q_proj.weight", compute_dtype, (q_dim, prof.hidden_dim)),
                        (f"{pfx}.self_attn.k_proj.weight", compute_dtype, (kv_dim, prof.hidden_dim)),
                        (f"{pfx}.self_attn.v_proj.weight", compute_dtype, (kv_dim, prof.hidden_dim)),
                        (f"{pfx}.self_attn.o_proj.weight", compute_dtype, (prof.hidden_dim, q_dim)),
                        (f"{pfx}.post_attention_layernorm.weight", compute_dtype, (prof.hidden_dim,)),
                    ]
                )
                for bname, bdim in (
                    (f"{pfx}.self_attn.q_proj.bias", q_dim),
                    (f"{pfx}.self_attn.k_proj.bias", kv_dim),
                    (f"{pfx}.self_attn.v_proj.bias", kv_dim),
                ):
                    if bname in tensor_names:
                        specs.append((bname, compute_dtype, (bdim,)))
                if is_moe:
                    ew = chosen_widths[l_i]
                    specs.extend(
                        [
                            (f"{pfx}.mlp.router.weight", compute_dtype, (prof.num_experts, prof.hidden_dim)),
                            (f"{pfx}.mlp.experts.gate_proj.weight", compute_dtype, (prof.num_experts, ew, prof.hidden_dim)),
                            (f"{pfx}.mlp.experts.up_proj.weight", compute_dtype, (prof.num_experts, ew, prof.hidden_dim)),
                            (f"{pfx}.mlp.experts.down_proj.weight", compute_dtype, (prof.num_experts, prof.hidden_dim, ew)),
                        ]
                    )
                else:
                    fw = chosen_widths[l_i]
                    specs.extend(
                        [
                            (f"{pfx}.mlp.gate_proj.weight", compute_dtype, (fw, prof.hidden_dim)),
                            (f"{pfx}.mlp.up_proj.weight", compute_dtype, (fw, prof.hidden_dim)),
                            (f"{pfx}.mlp.down_proj.weight", compute_dtype, (prof.hidden_dim, fw)),
                        ]
                    )
            specs.append(("model.norm.weight", compute_dtype, (prof.hidden_dim,)))
            if r_eff_vocab > 0:
                if v_head_eff > 0:
                    specs.append(("chord_lm_head.w_head", compute_dtype, (v_head_eff, prof.hidden_dim)))
                if prof.vocab_size > v_head_eff:
                    specs.append(("chord_lm_head.v_basis", compute_dtype, (prof.hidden_dim, r_eff_vocab)))
                    specs.append(("chord_lm_head.u_tail", compute_dtype, (prof.vocab_size - v_head_eff, r_eff_vocab)))
            elif has_lm_head:
                specs.append(("lm_head.weight", compute_dtype, (prof.vocab_size, prof.hidden_dim)))
            return specs

        try:
            # Single consistent compute-stream owner for ALL numerical work in run() (B02)!
            compute_stack.enter_context(streamer.compute_context())
            reader = LazySafetensorsReaderV80(
                self.checkpoint_dir,
                host_cache_bytes=cache_cap,
                pread_fn=self._pread_fn,
                preadv_fn=self._preadv_fn,
            )
            if use_spill:
                spill_store = _ActivationSpillStoreV80(
                    stage_dir, preadv_fn=self._preadv_fn, pwritev_fn=self._pwritev_fn
                )
            writer = StreamingSafetensorsWriterV80(
                stage_dir,
                max_shard_bytes=self.cfg.max_shard_bytes,
                max_disk_bytes=shard_disk_cap,
                metadata={"schema_version": SCHEMA_VERSION_V80, "schedule": self.cfg.schedule},
                pwritev_fn=self._pwritev_fn,
            )

            def _write_tensor_chunked_via_streamer(name: str, gpu_t: Tensor) -> None:
                assert writer is not None
                t_c = gpu_t.contiguous()
                raw_u8 = t_c.reshape(-1).view(torch.uint8)
                total_b = raw_u8.numel()
                pos = 0
                chunk_idx = 0
                while pos < total_b:
                    ch = min(streamer.slot_bytes, total_b - pos)
                    sub = raw_u8[pos : pos + ch]
                    off_cur = pos
                    streamer.enqueue_output_write(
                        chunk_idx,
                        sub,
                        lambda host_buf, nb, _n=name, _off=off_cur: writer.write_tensor_bytes_from_staging(
                            _n, host_buf, nb, byte_offset_in_tensor=_off
                        ),
                    )
                    pos += ch
                    chunk_idx += 1
                streamer.drain_outputs()

            def _iter_lm_head_tiles(*, allow_cache: bool = True) -> Iterator[tuple[int, int, Tensor]]:
                assert reader is not None
                for slot_lm, r0 in enumerate(range(0, prof.vocab_size, c_v)):
                    nr = min(c_v, prof.vocab_size - r0)
                    hb = streamer.acquire_host_in_slot(slot_lm)
                    h_lm = reader.read_slice_2d_into_buffer(
                        lm_head_name, r0, nr, 0, prof.hidden_dim, hb, allow_cache=allow_cache
                    )
                    with streamer.use_input_slot(slot_lm, h_lm) as g_lm:
                        g_tile = g_lm.to(compute_dtype).clone()
                    streamer.synchronize_compute_to_current()
                    yield (r0, r0 + nr, g_tile)

            def _fetch_lm_head_tile(v0: int, v1: int) -> Tensor:
                assert reader is not None
                hb = streamer.acquire_host_in_slot(0)
                h_lm = reader.read_slice_2d_into_buffer(
                    lm_head_name, v0, v1 - v0, 0, prof.hidden_dim, hb
                )
                with streamer.use_input_slot(0, h_lm) as g_lm:
                    g_tile = g_lm.to(compute_dtype).clone()
                streamer.synchronize_compute_to_current()
                return g_tile

            def _stream_moe_and_compress_layer(
                l_idx: int,
                x_t: Tensor,
                x_s: Tensor,
                ew: int,
                f_diag: Tensor | None,
            ) -> tuple[Tensor, Tensor, Tensor]:
                """O(E_tile) VRAM MoE router+expert streaming compression & direct pwritev (B02/B13)."""
                assert reader is not None and writer is not None
                pfx = f"model.layers.{l_idx}.mlp"
                xt64, xs64 = x_t.to(torch.float64), x_s.to(torch.float64)

                # Stream router weights in [E_tile, d] slices (O(E_tile * d) VRAM, O(1) in E!)
                # with deterministic smallest-expert-ID tie-breaking (B13!)
                tv_t = torch.full((n_cal, prof.moe_topk), -float("inf"), dtype=torch.float64, device=self.device)
                ti_t = torch.full((n_cal, prof.moe_topk), 1 << 60, dtype=torch.long, device=self.device)
                tv_s = tv_t.clone()
                ti_s = ti_t.clone()
                r_slot = 0
                r_off = 0
                for e0 in range(0, prof.num_experts, e_tile):
                    ne = min(e_tile, prof.num_experts - e0)
                    hb = streamer.acquire_host_in_slot(r_slot)
                    h_rw = reader.read_slice_2d_into_buffer(
                        f"{pfx}.router.weight", e0, ne, 0, prof.hidden_dim, hb
                    )
                    with streamer.use_input_slot(r_slot, h_rw) as gv:
                        g_rw = gv.to(compute_dtype).clone()
                    r_slot += 1
                    cur_r_off = r_off
                    streamer.enqueue_output_write(
                        r_slot,
                        g_rw,
                        lambda hb_o, nb_o, _ov=cur_r_off: writer.write_tensor_bytes_from_staging(
                            f"{pfx}.router.weight", hb_o, nb_o, byte_offset_in_tensor=_ov
                        ),
                    )
                    r_off += g_rw.numel() * g_rw.element_size()
                    r_slot += 1
                    rw_t64 = g_rw.to(torch.float64)
                    idx_t = torch.arange(e0, e0 + ne, dtype=torch.long, device=self.device).unsqueeze(0).expand(n_cal, -1)
                    tv_t, ti_t = _deterministic_topk_merge_device_v80(
                        tv_t, ti_t, xt64 @ rw_t64.transpose(0, 1), idx_t, prof.moe_topk
                    )
                    tv_s, ti_s = _deterministic_topk_merge_device_v80(
                        tv_s, ti_s, xs64 @ rw_t64.transpose(0, 1), idx_t, prof.moe_topk
                    )
                streamer.drain_outputs()
                tw_t, tw_s = F.softmax(tv_t, dim=-1), F.softmax(tv_s, dim=-1)
                out_t64 = torch.zeros_like(xt64)
                out_s64 = torch.zeros_like(xs64)
                layer_ok = torch.ones((), dtype=torch.bool, device=self.device)

                e_slot = 0
                g_off, u_off, d_off = 0, 0, 0
                for e0 in range(0, prof.num_experts, e_tile):
                    ne = min(e_tile, prof.num_experts - e0)
                    hb0 = streamer.acquire_host_in_slot(e_slot)
                    h_wg = reader.read_slice_3d_first_dim_into_buffer(f"{pfx}.experts.gate_proj.weight", e0, ne, hb0)
                    with streamer.use_input_slot(e_slot, h_wg) as gv:
                        g_wg = gv.to(compute_dtype).clone()
                    e_slot += 1

                    hb1 = streamer.acquire_host_in_slot(e_slot)
                    h_wu = reader.read_slice_3d_first_dim_into_buffer(f"{pfx}.experts.up_proj.weight", e0, ne, hb1)
                    with streamer.use_input_slot(e_slot, h_wu) as gv:
                        g_wu = gv.to(compute_dtype).clone()
                    e_slot += 1

                    hb2 = streamer.acquire_host_in_slot(e_slot)
                    h_wd = reader.read_slice_3d_first_dim_into_buffer(f"{pfx}.experts.down_proj.weight", e0, ne, hb2)
                    with streamer.use_input_slot(e_slot, h_wd) as gv:
                        g_wd = gv.to(compute_dtype).clone()
                    e_slot += 1

                    wg_k_list: list[Tensor] = []
                    wu_k_list: list[Tensor] = []
                    wd_k_list: list[Tensor] = []
                    with streamer.compute_context():
                        for le in range(ne):
                            eid = e0 + le
                            mt = ti_t == eid
                            ms = ti_s == eid
                            wt_t = torch.where(mt, tw_t, torch.zeros_like(tw_t)).sum(dim=-1, keepdim=True)
                            wt_s = torch.where(ms, tw_s, torch.zeros_like(tw_s)).sum(dim=-1, keepdim=True)
                            yt_c, ys_c, wgk, wuk, wdk, e_ok = _compress_moe_expert_device_v80(
                                xt64, xs64, wt_t, wt_s, mt.any(dim=-1, keepdim=True), ms.any(dim=-1, keepdim=True),
                                g_wg[le], g_wu[le], g_wd[le],
                                f_exp_keep=ew, ridge_mu=self.cfg.ridge_mu, compute_dtype=compute_dtype,
                                fisher_diag=f_diag,
                            )
                            layer_ok = layer_ok & e_ok
                            out_t64 = out_t64 + yt_c
                            out_s64 = out_s64 + ys_c
                            wg_k_list.append(wgk)
                            wu_k_list.append(wuk)
                            wd_k_list.append(wdk)

                    wg_tile_out = torch.stack(wg_k_list, dim=0)
                    wu_tile_out = torch.stack(wu_k_list, dim=0)
                    wd_tile_out = torch.stack(wd_k_list, dim=0)
                    for ename, gt, off_v in (
                        (f"{pfx}.experts.gate_proj.weight", wg_tile_out, g_off),
                        (f"{pfx}.experts.up_proj.weight", wu_tile_out, u_off),
                        (f"{pfx}.experts.down_proj.weight", wd_tile_out, d_off),
                    ):
                        streamer.enqueue_output_write(
                            e_slot,
                            gt,
                            lambda hb, _nb, _en=ename, _ov=off_v: writer.write_tensor_bytes_from_staging(
                                _en, hb, _nb, byte_offset_in_tensor=_ov
                            ),
                        )
                        e_slot += 1
                    streamer.drain_outputs()
                    g_off += wg_tile_out.numel() * wg_tile_out.element_size()
                    u_off += wu_tile_out.numel() * wu_tile_out.element_size()
                    d_off += wd_tile_out.numel() * wd_tile_out.element_size()

                return out_t64.to(compute_dtype), out_s64.to(compute_dtype), layer_ok

            def _compile_dense_ffn_commit_layer(
                l_idx: int,
                h_mid_t: Tensor,
                h_mid_s: Tensor,
                x_t: Tensor,
                x_s: Tensor,
                fw: int,
                f_diag: Tensor | None,
                coupled_target: bool,
                base_live_gpu: int,
                base_live_host: int,
            ) -> tuple[Tensor, Tensor, Tensor]:
                """Commit dense FFN with O(f_tile) GPU weight VRAM & pure-GPU tiled gather (B01/B03/B04)."""
                assert reader is not None
                pfx = f"model.layers.{l_idx}.mlp"
                x_t64 = x_t.to(torch.float64)
                x_s64 = x_s.to(torch.float64)
                fw_vec = (
                    f_diag.to(torch.float64).clamp_min(0.0)
                    if f_diag is not None
                    else torch.ones((prof.hidden_dim,), dtype=torch.float64, device=self.device)
                )
                dual_work_bytes = (
                    8 * (12 * n_cal * n_cal + 4 * n_cal * prof.hidden_dim + 4 * n_cal * prof.ffn_dim)
                    + 3 * prof.ffn_dim * prof.hidden_dim * compute_dtype.itemsize
                )
                streamer.record_live_bytes(base_live_gpu + dual_work_bytes, base_live_host + reader.cache.used_bytes)

                y_acc_t = torch.zeros((n_cal, prof.hidden_dim), dtype=torch.float64, device=self.device)
                a_t_tiles: list[Tensor] = []
                a_s_tiles_off: list[tuple[int, Tensor]] = []
                norm_sq_tiles: list[Tensor] = []
                single_tile_weights: tuple[Tensor, Tensor, Tensor] | None = None

                # Pass A over neuron tiles: exact forward + dual/Woodbury OBS (O(f_tile) GPU weight VRAM!)
                slot_f = 0
                for f0 in range(0, prof.ffn_dim, f_tile):
                    nf = min(f_tile, prof.ffn_dim - f0)
                    hb0 = streamer.acquire_host_in_slot(slot_f)
                    h_wg = reader.read_slice_2d_into_buffer(f"{pfx}.gate_proj.weight", f0, nf, 0, prof.hidden_dim, hb0)
                    with streamer.use_input_slot(slot_f, h_wg) as gv:
                        g_wg = gv.to(compute_dtype).clone()
                    slot_f += 1

                    hb1 = streamer.acquire_host_in_slot(slot_f)
                    h_wu = reader.read_slice_2d_into_buffer(f"{pfx}.up_proj.weight", f0, nf, 0, prof.hidden_dim, hb1)
                    with streamer.use_input_slot(slot_f, h_wu) as gv:
                        g_wu = gv.to(compute_dtype).clone()
                    slot_f += 1

                    hb2 = streamer.acquire_host_in_slot(slot_f)
                    h_wd = reader.read_slice_2d_into_buffer(f"{pfx}.down_proj.weight", 0, prof.hidden_dim, f0, nf, hb2)
                    with streamer.use_input_slot(slot_f, h_wd) as gv:
                        g_wd = gv.to(compute_dtype).clone()
                    slot_f += 1

                    if f0 == 0 and nf == prof.ffn_dim:
                        single_tile_weights = (g_wg, g_wu, g_wd)

                    with streamer.compute_context():
                        a_tt = F.silu(x_t64 @ g_wg.to(torch.float64).transpose(0, 1)) * (
                            x_t64 @ g_wu.to(torch.float64).transpose(0, 1)
                        )
                        a_ss = F.silu(x_s64 @ g_wg.to(torch.float64).transpose(0, 1)) * (
                            x_s64 @ g_wu.to(torch.float64).transpose(0, 1)
                        )
                        wd64 = g_wd.to(torch.float64)
                        y_acc_t = y_acc_t + a_tt @ wd64.transpose(0, 1)
                        a_t_tiles.append(a_tt)
                        a_s_tiles_off.append((f0, a_ss))
                        norm_sq_tiles.append((wd64.pow(2) * fw_vec.unsqueeze(1)).sum(dim=0))

                obs_res = tiled_dual_ridge_and_woodbury_obs_v80(
                    a_t_tiles,
                    y_acc_t,
                    ridge_mu=self.cfg.ridge_mu,
                    w_down_norm_sq_tiles=norm_sq_tiles,
                    fisher_diag=f_diag,
                    compute_w_ridge=False,
                )
                obs_ok = obs_res["ok"]
                sal_all = torch.cat(obs_res["salience_tiles"], dim=0)
                del a_t_tiles, norm_sq_tiles, obs_res
                _, top_idx = torch.topk(sal_all, fw, largest=True, sorted=True)
                keep_idx, _ = torch.sort(top_idx)

                # Build a_s_kept in-place tile-by-tile, freeing each tile immediately (at most 2 [N,fw] buffers, B03/B04!)
                a_s_kept = torch.zeros((n_cal, fw), dtype=torch.float64, device=self.device)
                while a_s_tiles_off:
                    f0, a_ss = a_s_tiles_off.pop()
                    f1 = f0 + a_ss.shape[1]
                    in_t = (keep_idx >= f0) & (keep_idx < f1)
                    loc = torch.where(in_t, keep_idx - f0, torch.zeros_like(keep_idx))
                    sel = a_ss.index_select(1, loc)
                    del a_ss
                    sel.mul_(in_t.to(torch.float64).unsqueeze(0))
                    a_s_kept.add_(sel)
                    del sel

                # Pure-GPU tiled gather (reuse single tile directly when f_tile >= f_dim -> 1.00x reads!)
                if single_tile_weights is not None:
                    sw_g, sw_u, sw_d = single_tile_weights
                    wg_kept = sw_g.index_select(0, keep_idx)
                    wu_kept = sw_u.index_select(0, keep_idx)
                    wd_kept_init = sw_d.index_select(1, keep_idx)
                else:
                    def _stream_ffn_tiles_for_gather() -> Iterator[tuple[int, int, Tensor, Tensor, Tensor]]:
                        sf = 0
                        for f0 in range(0, prof.ffn_dim, f_tile):
                            nf = min(f_tile, prof.ffn_dim - f0)
                            hb0 = streamer.acquire_host_in_slot(sf)
                            h_wg = reader.read_slice_2d_into_buffer(f"{pfx}.gate_proj.weight", f0, nf, 0, prof.hidden_dim, hb0)
                            with streamer.use_input_slot(sf, h_wg) as gv:
                                g_wg = gv.to(compute_dtype).clone()
                            sf += 1

                            hb1 = streamer.acquire_host_in_slot(sf)
                            h_wu = reader.read_slice_2d_into_buffer(f"{pfx}.up_proj.weight", f0, nf, 0, prof.hidden_dim, hb1)
                            with streamer.use_input_slot(sf, h_wu) as gv:
                                g_wu = gv.to(compute_dtype).clone()
                            sf += 1

                            hb2 = streamer.acquire_host_in_slot(sf)
                            h_wd = reader.read_slice_2d_into_buffer(f"{pfx}.down_proj.weight", 0, prof.hidden_dim, f0, nf, hb2)
                            with streamer.use_input_slot(sf, h_wd) as gv:
                                g_wd = gv.to(compute_dtype).clone()
                            sf += 1
                            yield (f0, f0 + nf, g_wg, g_wu, g_wd)

                    wg_kept, wu_kept, wd_kept_init = _gather_kept_ffn_weights_pure_device_v80(
                        _stream_ffn_tiles_for_gather,
                        keep_idx,
                        d=prof.hidden_dim,
                        compute_dtype=compute_dtype,
                        device=self.device,
                    )
                y_tgt = (
                    (
                        h_mid_t.reshape(n_cal, prof.hidden_dim).to(torch.float64)
                        + y_acc_t
                        - h_mid_s.reshape(n_cal, prof.hidden_dim).to(torch.float64)
                    )
                    if coupled_target
                    else y_acc_t
                )
                wd_kept, refit_ok = _refit_kept_down_proj_device_v80(
                    a_s_kept,
                    y_tgt,
                    wd_kept_init,
                    ridge_mu=self.cfg.ridge_mu,
                    orig_dtype=compute_dtype,
                )
                _write_tensor_chunked_via_streamer(f"{pfx}.gate_proj.weight", wg_kept)
                _write_tensor_chunked_via_streamer(f"{pfx}.up_proj.weight", wu_kept)
                _write_tensor_chunked_via_streamer(f"{pfx}.down_proj.weight", wd_kept)

                y_stu_mlp = (a_s_kept @ wd_kept.to(torch.float64).transpose(0, 1)).to(compute_dtype)
                return y_acc_t.to(compute_dtype), y_stu_mlp, (obs_ok & refit_ok)

            chosen_widths: list[int] = [f_exp_keep if is_moe else default_keep] * prof.num_layers
            min_dist_t = torch.zeros((), dtype=torch.float64, device=self.device)
            dp_ok_t = torch.ones((), dtype=torch.bool, device=self.device)
            # Deferred pure-device input_ids bounds check (0 .item() syncs for GPU tensors, fail-closed at gate, B18!)
            ids_chk_dev = clean_input_ids.to(device=self.device, dtype=torch.long)
            obs_all_ok_t = (ids_chk_dev >= 0).all() & (ids_chk_dev < prof.vocab_size).all()
            eig_ok_t = torch.ones((), dtype=torch.bool, device=self.device)
            fisher_diag: Tensor | None = None
            rms_gain_accepted_t = torch.zeros((), dtype=torch.bool, device=self.device)
            rms_kl_before_t = torch.zeros((), dtype=torch.float64, device=self.device)
            rms_kl_after_t = torch.zeros((), dtype=torch.float64, device=self.device)

            act_frame_b = n_cal * prof.hidden_dim * compute_dtype.itemsize

            if self.cfg.schedule == "1pass":
                # 1-PASS CAUSAL: ZERO counter resets! Fuse embed lookup + embed write from byte 0 (B05)!
                writer.prepare_planned_shards(_build_output_specs(chosen_widths))
                flat_ids = clean_input_ids.reshape(-1).to(device=self.device, dtype=torch.long)
                h_emb_flat = torch.zeros((n_cal, prof.hidden_dim), dtype=compute_dtype, device=self.device)
                byte_off = 0
                for slot_step, r0 in enumerate(range(0, prof.vocab_size, c_v)):
                    nr = min(c_v, prof.vocab_size - r0)
                    hb = streamer.acquire_host_in_slot(slot_step)
                    h_tile = reader.read_slice_2d_into_buffer(
                        "model.embed_tokens.weight", r0, nr, 0, prof.hidden_dim, hb
                    )
                    with streamer.use_input_slot(slot_step, h_tile) as g_tile_v:
                        g_tile = g_tile_v.to(compute_dtype)
                        in_rng = (flat_ids >= r0) & (flat_ids < r0 + nr)
                        local_idx = torch.where(in_rng, flat_ids - r0, torch.zeros_like(flat_ids))
                        gathered = g_tile.index_select(0, local_idx)
                        h_emb_flat = h_emb_flat + torch.where(
                            in_rng.unsqueeze(-1), gathered, torch.zeros_like(gathered)
                        )
                        tile_bytes = g_tile.numel() * g_tile.element_size()
                        cur_off = byte_off
                        streamer.enqueue_output_write(
                            slot_step,
                            g_tile,
                            lambda hb_out, nb, _off=cur_off: writer.write_tensor_bytes_from_staging(
                                "model.embed_tokens.weight", hb_out, nb, byte_offset_in_tensor=_off
                            ),
                        )
                    byte_off += tile_bytes
                streamer.drain_outputs()
                h_tea = h_emb_flat.view(bsz, seq_len, prof.hidden_dim)
                h_stu = h_tea.clone()
                streamer.record_live_bytes(2 * act_frame_b, reader.cache.used_bytes)

                for l_i in range(prof.num_layers):
                    if spill_store is not None:
                        spill_store.spill(f"1p_in_{l_i}", h_stu, streamer.host_out[0], microbatch_rows=microbatch_m)
                        h_stu = spill_store.reload(f"1p_in_{l_i}", self.device, streamer.host_in[0], microbatch_rows=microbatch_m)
                    h_mid_t, mixer_t = self._run_layer_mixer_gpu(
                        reader, streamer, l_i, h_tea, prof, sem, compute_dtype, microbatch_m, doc_dev
                    )
                    pfx = f"model.layers.{l_i}"
                    if l_i == 0:
                        h_mid_s = h_mid_t.clone()
                    else:
                        with streamer.compute_context():
                            h_mid_s = _run_mixer_microbatched_device_v80(
                                h_stu,
                                mixer_t[f"{pfx}.input_layernorm.weight"],
                                mixer_t[f"{pfx}.self_attn.q_proj.weight"],
                                mixer_t[f"{pfx}.self_attn.k_proj.weight"],
                                mixer_t[f"{pfx}.self_attn.v_proj.weight"],
                                mixer_t[f"{pfx}.self_attn.o_proj.weight"],
                                mixer_t.get(f"{pfx}.self_attn.q_proj.bias"),
                                mixer_t.get(f"{pfx}.self_attn.k_proj.bias"),
                                mixer_t.get(f"{pfx}.self_attn.v_proj.bias"),
                                num_heads=prof.num_heads,
                                num_kv_heads=prof.num_kv_heads,
                                head_dim=prof.head_dim,
                                rms_eps=sem.rms_norm_eps,
                                rope_theta=sem.rope_theta,
                                rope_linear_factor=sem.rope_linear_factor,
                                q_chunk=self.cfg.q_chunk,
                                k_chunk=self.cfg.k_chunk,
                                microbatch_m=microbatch_m,
                                doc_ids=doc_dev,
                            )

                    for mname, mt in mixer_t.items():
                        _write_tensor_chunked_via_streamer(mname, mt)
                    post_nw = mixer_t[f"{pfx}.post_attention_layernorm.weight"]
                    x_mlp_t = _rms_norm_device_v80(h_mid_t, post_nw, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
                    x_mlp_s = _rms_norm_device_v80(h_mid_s, post_nw, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)

                    if is_moe:
                        y_moe_t, y_moe_s, moe_ok = _stream_moe_and_compress_layer(
                            l_i, x_mlp_t, x_mlp_s, chosen_widths[l_i], None
                        )
                        obs_all_ok_t = obs_all_ok_t & moe_ok
                        h_tea = h_mid_t + y_moe_t.view(bsz, seq_len, prof.hidden_dim)
                        h_stu = h_mid_s + y_moe_s.view(bsz, seq_len, prof.hidden_dim)
                    elif chosen_widths[l_i] == prof.ffn_dim and self.cfg.ffn_keep_ratio == 1.0:
                        # Exact 1.00x passthrough dense FFN (reads each tile ONCE, writes ONCE!)
                        x_t64, x_s64 = x_mlp_t.to(torch.float64), x_mlp_s.to(torch.float64)
                        y_t64 = torch.zeros((n_cal, prof.hidden_dim), dtype=torch.float64, device=self.device)
                        y_s64 = torch.zeros((n_cal, prof.hidden_dim), dtype=torch.float64, device=self.device)
                        g_off = u_off = d_off = 0
                        sf = 0
                        for f0 in range(0, prof.ffn_dim, f_tile):
                            nf = min(f_tile, prof.ffn_dim - f0)
                            hb0 = streamer.acquire_host_in_slot(sf)
                            h_wg = reader.read_slice_2d_into_buffer(f"{pfx}.mlp.gate_proj.weight", f0, nf, 0, prof.hidden_dim, hb0)
                            with streamer.use_input_slot(sf, h_wg) as gv:
                                g_wg = gv.to(compute_dtype).clone()
                            sf += 1
                            hb1 = streamer.acquire_host_in_slot(sf)
                            h_wu = reader.read_slice_2d_into_buffer(f"{pfx}.mlp.up_proj.weight", f0, nf, 0, prof.hidden_dim, hb1)
                            with streamer.use_input_slot(sf, h_wu) as gv:
                                g_wu = gv.to(compute_dtype).clone()
                            sf += 1
                            hb2 = streamer.acquire_host_in_slot(sf)
                            h_wd = reader.read_slice_2d_into_buffer(f"{pfx}.mlp.down_proj.weight", 0, prof.hidden_dim, f0, nf, hb2)
                            with streamer.use_input_slot(sf, h_wd) as gv:
                                g_wd = gv.to(compute_dtype).clone()
                            sf += 1
                            y_t64 = y_t64 + (F.silu(x_t64 @ g_wg.to(torch.float64).transpose(0, 1)) * (x_t64 @ g_wu.to(torch.float64).transpose(0, 1))) @ g_wd.to(torch.float64).transpose(0, 1)
                            y_s64 = y_s64 + (F.silu(x_s64 @ g_wg.to(torch.float64).transpose(0, 1)) * (x_s64 @ g_wu.to(torch.float64).transpose(0, 1))) @ g_wd.to(torch.float64).transpose(0, 1)
                            # Write gate & up row tiles and strided down_proj column tile directly (ZERO re-read = 1.000x!)
                            for ename, gt, ov in (
                                (f"{pfx}.mlp.gate_proj.weight", g_wg, g_off),
                                (f"{pfx}.mlp.up_proj.weight", g_wu, u_off),
                            ):
                                streamer.enqueue_output_write(
                                    sf, gt, lambda hb, nb, _en=ename, _ov=ov: writer.write_tensor_bytes_from_staging(_en, hb, nb, byte_offset_in_tensor=_ov)
                                )
                                sf += 1
                            eb_d = g_wd.element_size()
                            for r_i in range(prof.hidden_dim):
                                row_slice = g_wd[r_i : r_i + 1, :].contiguous()
                                row_off = (r_i * prof.ffn_dim + f0) * eb_d
                                streamer.enqueue_output_write(
                                    sf,
                                    row_slice,
                                    lambda hb, nb, _ov=row_off: writer.write_tensor_bytes_from_staging(
                                        f"{pfx}.mlp.down_proj.weight", hb, nb, byte_offset_in_tensor=_ov
                                    ),
                                )
                                sf += 1
                            streamer.drain_outputs()
                            g_off += g_wg.numel() * g_wg.element_size()
                            u_off += g_wu.numel() * g_wu.element_size()
                        h_tea = h_mid_t + y_t64.to(compute_dtype).view(bsz, seq_len, prof.hidden_dim)
                        h_stu = h_mid_s + y_s64.to(compute_dtype).view(bsz, seq_len, prof.hidden_dim)
                    else:
                        y_tea_m, y_stu_m, l_ok = _compile_dense_ffn_commit_layer(
                            l_i, h_mid_t, h_mid_s, x_mlp_t, x_mlp_s, chosen_widths[l_i], None, False, 2 * act_frame_b, 0
                        )
                        obs_all_ok_t = obs_all_ok_t & l_ok
                        h_tea = h_mid_t + y_tea_m.view(bsz, seq_len, prof.hidden_dim)
                        h_stu = h_mid_s + y_stu_m.view(bsz, seq_len, prof.hidden_dim)

                norm_w = self._stream_tensor_to_gpu(reader, streamer, "model.norm.weight", 0, compute_dtype)
                h_tea_final = _rms_norm_device_v80(h_tea, norm_w, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
                h_stu_pre = h_stu.reshape(n_cal, prof.hidden_dim)

            else:
                # ================================================================
                # 2-PASS GLOBALLY COUPLED DP + TERMINAL-FISHER STREAMING SCHEDULE
                # ================================================================
                h_emb = self._stream_embed_lookup(
                    reader, streamer, clean_input_ids, c_v=c_v, compute_dtype=compute_dtype
                )
                streamer.record_live_bytes(act_frame_b, reader.cache.used_bytes)
                h_tea = h_emb
                if spill_store is not None:
                    spill_store.spill("p1_emb", h_tea, streamer.host_out[0], microbatch_rows=microbatch_m)
                layer_dist_rows: list[Tensor] = []

                for l_i in range(prof.num_layers):
                    h_mid_t, mixer_t = self._run_layer_mixer_gpu(
                        reader, streamer, l_i, h_tea, prof, sem, compute_dtype, microbatch_m, doc_dev
                    )
                    pfx = f"model.layers.{l_i}"
                    post_nw = mixer_t[f"{pfx}.post_attention_layernorm.weight"]
                    x_mlp_t = _rms_norm_device_v80(h_mid_t, post_nw, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
                    if is_moe:
                        y_moe_t = self._stream_moe_pass1_gpu(
                            reader, streamer, l_i, x_mlp_t, prof, e_tile=e_tile, compute_dtype=compute_dtype
                        )
                        h_tea = h_mid_t + y_moe_t.view(bsz, seq_len, prof.hidden_dim)
                    else:
                        y_mlp_t, sal_all, ok_l = self._stream_dense_ffn_pass1_obs(
                            reader,
                            streamer,
                            l_i,
                            x_mlp_t,
                            f_dim=prof.ffn_dim,
                            f_tile=f_tile,
                            compute_dtype=compute_dtype,
                            base_live_gpu=act_frame_b,
                            base_live_host=0,
                        )
                        obs_all_ok_t = obs_all_ok_t & ok_l
                        layer_dist_rows.append(_compute_obs_distortion_curve_from_salience_v80(sal_all, width_grid))
                        h_tea = h_mid_t + y_mlp_t.view(bsz, seq_len, prof.hidden_dim)

                norm_w = self._stream_tensor_to_gpu(reader, streamer, "model.norm.weight", 0, compute_dtype)
                h_tea_final = _rms_norm_device_v80(h_tea, norm_w, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)

                # Exact centered matrix-free diagonal vocabulary Fisher (O(N_cal * d + c_v * d) VRAM, B12!)
                # Runs BEFORE reader.cache.freeze() so Pass-1 lm_head tiles enter the cache (C=W_in -> 1.000x reads, B05!)
                fisher_diag = estimate_diagonal_fisher_jvp_device_v80(
                    h_tea_final, _iter_lm_head_tiles, num_probes=8, seed=self.cfg.seed
                )

                # Freeze sequential host cache AFTER Pass-1 lm_head sweep so retained entries never thrash (B05)!
                reader.cache.freeze()

                if not is_moe:
                    dist_tbl = torch.stack(layer_dist_rows, dim=0)
                    total_budget = prof.num_layers * default_keep
                    chosen_t, min_dist_t, dp_ok_t = solve_global_ffn_dp_device_v80(
                        dist_tbl, width_grid, total_budget, return_ok=True
                    )
                    # Note: dp_ok_t and min_dist_t stay on device until post-pipeline verification (B01!).
                    # chosen_t is the sole [L]-int safetensors shape vector required to size output shard headers.
                    chosen_widths = [int(v) for v in chosen_t.detach().cpu().tolist()]

                # Prepare direct 1.00x planned output shards now that exact DP widths are known!
                writer.prepare_planned_shards(_build_output_specs(chosen_widths))

                # Stream embed_tokens output
                emb_off = 0
                for t_i, r0 in enumerate(range(0, prof.vocab_size, c_v)):
                    nr = min(c_v, prof.vocab_size - r0)
                    hb = streamer.acquire_host_in_slot(t_i)
                    h_e = reader.read_slice_2d_into_buffer("model.embed_tokens.weight", r0, nr, 0, prof.hidden_dim, hb)
                    with streamer.use_input_slot(t_i, h_e) as g_ev:
                        g_e = g_ev.to(compute_dtype)
                        nb = g_e.numel() * g_e.element_size()
                        cur_off = emb_off
                        streamer.enqueue_output_write(
                            t_i,
                            g_e,
                            lambda hb_o, _nb, _ov=cur_off: writer.write_tensor_bytes_from_staging(
                                "model.embed_tokens.weight", hb_o, _nb, byte_offset_in_tensor=_ov
                            ),
                        )
                    emb_off += nb
                streamer.drain_outputs()

                # PASS 2: Coupled commit 0 -> L-1
                h_tea_p2 = (
                    spill_store.reload("p1_emb", self.device, streamer.host_in[0], microbatch_rows=microbatch_m)
                    if spill_store is not None
                    else h_emb
                )
                h_stu = h_tea_p2.clone()
                streamer.record_live_bytes(2 * act_frame_b, reader.cache.used_bytes)

                for l_i in range(prof.num_layers):
                    h_mid_t, mixer_t = self._run_layer_mixer_gpu(
                        reader, streamer, l_i, h_tea_p2, prof, sem, compute_dtype, microbatch_m, doc_dev
                    )
                    pfx = f"model.layers.{l_i}"
                    if l_i == 0:
                        h_mid_s = h_mid_t.clone()
                    else:
                        with streamer.compute_context():
                            h_mid_s = _run_mixer_microbatched_device_v80(
                                h_stu,
                                mixer_t[f"{pfx}.input_layernorm.weight"],
                                mixer_t[f"{pfx}.self_attn.q_proj.weight"],
                                mixer_t[f"{pfx}.self_attn.k_proj.weight"],
                                mixer_t[f"{pfx}.self_attn.v_proj.weight"],
                                mixer_t[f"{pfx}.self_attn.o_proj.weight"],
                                mixer_t.get(f"{pfx}.self_attn.q_proj.bias"),
                                mixer_t.get(f"{pfx}.self_attn.k_proj.bias"),
                                mixer_t.get(f"{pfx}.self_attn.v_proj.bias"),
                                num_heads=prof.num_heads,
                                num_kv_heads=prof.num_kv_heads,
                                head_dim=prof.head_dim,
                                rms_eps=sem.rms_norm_eps,
                                rope_theta=sem.rope_theta,
                                rope_linear_factor=sem.rope_linear_factor,
                                q_chunk=self.cfg.q_chunk,
                                k_chunk=self.cfg.k_chunk,
                                microbatch_m=microbatch_m,
                                doc_ids=doc_dev,
                            )

                    for mname, mt in mixer_t.items():
                        _write_tensor_chunked_via_streamer(mname, mt)
                    post_nw = mixer_t[f"{pfx}.post_attention_layernorm.weight"]
                    x_mlp_t = _rms_norm_device_v80(h_mid_t, post_nw, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
                    x_mlp_s = _rms_norm_device_v80(h_mid_s, post_nw, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)

                    if is_moe:
                        y_moe_t, y_moe_s, moe_ok = _stream_moe_and_compress_layer(
                            l_i, x_mlp_t, x_mlp_s, chosen_widths[l_i], fisher_diag
                        )
                        obs_all_ok_t = obs_all_ok_t & moe_ok
                        h_tea_p2 = h_mid_t + y_moe_t.view(bsz, seq_len, prof.hidden_dim)
                        h_stu = h_mid_s + y_moe_s.view(bsz, seq_len, prof.hidden_dim)
                    else:
                        y_tea_m, y_stu_m, l_ok = _compile_dense_ffn_commit_layer(
                            l_i, h_mid_t, h_mid_s, x_mlp_t, x_mlp_s, chosen_widths[l_i], fisher_diag, True, 2 * act_frame_b, 0
                        )
                        obs_all_ok_t = obs_all_ok_t & l_ok
                        h_tea_p2 = h_mid_t + y_tea_m.view(bsz, seq_len, prof.hidden_dim)
                        h_stu = h_mid_s + y_stu_m.view(bsz, seq_len, prof.hidden_dim)

                h_stu_pre = h_stu.reshape(n_cal, prof.hidden_dim)

            # --- COMPILE VOCAB HEAD FIRST WITH DIRECT STREAMING CALLBACKS (B04/B12)! ---
            # Compiling Head+Tail BEFORE terminal RMSNorm ensures Newton rollback evaluates the
            # ACTUAL DEPLOYED HEAD (B12) and never accumulates full [V, d] in GPU memory (B04)!
            v_basis_compiled: Tensor | None = None
            head_tiles_written: dict[tuple[int, int], Tensor] = {}
            tail_u_written: dict[tuple[int, int], Tensor] = {}
            head_byte_off = 0
            tail_u_byte_off = 0
            vocab_tile_step = 0

            if r_eff_vocab > 0:
                def _on_head_tile(r0: int, r1: int, h_sub: Tensor) -> None:
                    nonlocal head_byte_off, vocab_tile_step
                    assert writer is not None
                    nb = h_sub.numel() * h_sub.element_size()
                    cur_off = head_byte_off
                    streamer.enqueue_output_write(
                        vocab_tile_step,
                        h_sub,
                        lambda hb, _nb, _ov=cur_off: writer.write_tensor_bytes_from_staging(
                            "chord_lm_head.w_head", hb, _nb, byte_offset_in_tensor=_ov
                        ),
                    )
                    streamer.drain_outputs()
                    head_byte_off += nb
                    vocab_tile_step += 1

                def _on_tail_u_tile(r0: int, r1: int, u_sub: Tensor) -> None:
                    nonlocal tail_u_byte_off, vocab_tile_step
                    assert writer is not None
                    nb = u_sub.numel() * u_sub.element_size()
                    cur_off = tail_u_byte_off
                    streamer.enqueue_output_write(
                        vocab_tile_step,
                        u_sub,
                        lambda hb, _nb, _ov=cur_off: writer.write_tensor_bytes_from_staging(
                            "chord_lm_head.u_tail", hb, _nb, byte_offset_in_tensor=_ov
                        ),
                    )
                    streamer.drain_outputs()
                    tail_u_byte_off += nb
                    vocab_tile_step += 1

                vocab_compiled = vocab_row_tile_svd_and_compile_v80(
                    _iter_lm_head_tiles,
                    vocab_size=prof.vocab_size,
                    hidden_dim=prof.hidden_dim,
                    head_size=v_head_eff,
                    tail_rank=r_eff_vocab,
                    device=self.device,
                    orig_dtype=compute_dtype,
                    jacobi_sweeps=self.cfg.jacobi_sweeps,
                    on_head_tile=_on_head_tile if v_head_eff > 0 else None,
                    on_tail_u_tile=_on_tail_u_tile if prof.vocab_size > v_head_eff else None,
                )
                eig_ok_t = vocab_compiled["eig_ok"]
                if prof.vocab_size > v_head_eff:
                    v_basis_compiled = vocab_compiled["v_basis"]
                    _write_tensor_chunked_via_streamer("chord_lm_head.v_basis", v_basis_compiled)
            elif has_lm_head:
                lm_off = 0
                for t_idx, (_, _, g_lm) in enumerate(_iter_lm_head_tiles()):
                    nb = g_lm.numel() * g_lm.element_size()
                    cur_off = lm_off
                    streamer.enqueue_output_write(
                        t_idx,
                        g_lm,
                        lambda hb, _nb, _ov=cur_off: writer.write_tensor_bytes_from_staging(
                            "lm_head.weight", hb, _nb, byte_offset_in_tensor=_ov
                        ),
                    )
                    lm_off += nb
                streamer.drain_outputs()

            # Build strictly O(c_v * d) deployed-head tile reader directly over staged output shards (B04/B05/B12)!
            staged_head_bytes_read: list[int] = [0]
            staged_head_preadv_calls: list[int] = [0]

            def _read_staged_head_rows(v0: int, he: int) -> Tensor:
                assert writer is not None
                nr = he - v0
                m_h = writer._entries["chord_lm_head.w_head"]
                fd_h = writer._fds[m_h.shard_path]
                nb = nr * prof.hidden_dim * compute_dtype.itemsize
                hb = streamer.acquire_host_in_slot(0)
                mv = _tensor_byte_memoryview(hb, nb)
                cnt = [0]
                _preadv_exact(
                    fd_h,
                    [mv],
                    m_h.data_base_offset + m_h.start_offset + v0 * prof.hidden_dim * compute_dtype.itemsize,
                    preadv_fn=self._preadv_fn,
                    call_counter=cnt,
                )
                staged_head_bytes_read[0] += nb
                staged_head_preadv_calls[0] += cnt[0]
                h_view = hb[:nb].view(compute_dtype).view((nr, prof.hidden_dim))
                with streamer.use_input_slot(0, h_view) as gv:
                    out = gv.clone()
                streamer.synchronize_compute_to_current()
                return out

            def _read_staged_tail_u_rows(ts: int, v1: int) -> Tensor:
                assert writer is not None
                nr = v1 - ts
                m_u = writer._entries["chord_lm_head.u_tail"]
                fd_u = writer._fds[m_u.shard_path]
                nb = nr * r_eff_vocab * compute_dtype.itemsize
                hb = streamer.acquire_host_in_slot(0)
                mv = _tensor_byte_memoryview(hb, nb)
                cnt = [0]
                _preadv_exact(
                    fd_u,
                    [mv],
                    m_u.data_base_offset + m_u.start_offset + (ts - v_head_eff) * r_eff_vocab * compute_dtype.itemsize,
                    preadv_fn=self._preadv_fn,
                    call_counter=cnt,
                )
                staged_head_bytes_read[0] += nb
                staged_head_preadv_calls[0] += cnt[0]
                u_view = hb[:nb].view(compute_dtype).view((nr, r_eff_vocab))
                with streamer.use_input_slot(0, u_view) as gv:
                    out = gv.clone()
                streamer.synchronize_compute_to_current()
                return out

            def _deployed_head_tile_from_stage(v0: int, v1: int) -> Tensor:
                if r_eff_vocab == 0:
                    return _fetch_lm_head_tile(v0, v1)
                parts: list[Tensor] = []
                if v0 < v_head_eff:
                    parts.append(_read_staged_head_rows(v0, min(v1, v_head_eff)))
                if v1 > v_head_eff:
                    assert v_basis_compiled is not None
                    g_u = _read_staged_tail_u_rows(max(v0, v_head_eff), v1)
                    parts.append(g_u @ v_basis_compiled.transpose(0, 1))
                return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

            def _iter_deployed_head_tiles() -> Iterator[tuple[int, int, Tensor]]:
                for r0 in range(0, prof.vocab_size, c_v):
                    r1 = min(prof.vocab_size, r0 + c_v)
                    yield (r0, r1, _deployed_head_tile_from_stage(r0, r1))

            def _deployed_logit_fn(h_s: Tensor, v0: int, v1: int) -> Tensor:
                """Exact deployed factorized path: h @ W_head^T for head, (h @ B) @ U^T for tail (B12!)."""
                if r_eff_vocab == 0:
                    return h_s @ _fetch_lm_head_tile(v0, v1).transpose(0, 1)
                parts: list[Tensor] = []
                if v0 < v_head_eff:
                    g_h = _read_staged_head_rows(v0, min(v1, v_head_eff))
                    parts.append(h_s @ g_h.transpose(0, 1))
                if v1 > v_head_eff:
                    assert v_basis_compiled is not None
                    g_u = _read_staged_tail_u_rows(max(v0, v_head_eff), v1)
                    parts.append((h_s @ v_basis_compiled) @ g_u.transpose(0, 1))
                return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

            # Terminal RMSNorm damped diagonal Fisher-Newton with DEPLOYED-HEAD atomic rollback (B12)!
            norm_w_out = norm_w
            if self.cfg.fit_terminal_rms_gain:
                norm_w_out, rms_gain_accepted_t, rms_kl_before_t, rms_kl_after_t = fit_terminal_rms_gain_streamed_v80(
                    h_tea_final,
                    h_stu_pre,
                    norm_w,
                    _iter_lm_head_tiles,
                    _fetch_lm_head_tile,
                    vocab_size=prof.vocab_size,
                    chunk_v=c_v,
                    rms_eps=sem.rms_norm_eps,
                    student_logit_tile_fn=_deployed_logit_fn if r_eff_vocab > 0 else None,
                    student_vocab_tile_iter_fn=_iter_deployed_head_tiles if r_eff_vocab > 0 else None,
                )
            _write_tensor_chunked_via_streamer("model.norm.weight", norm_w_out)
            h_stu_final = _rms_norm_device_v80(h_stu_pre, norm_w_out, eps=sem.rms_norm_eps)

            # Exact physical compile SSD reads (incl. staged-head & spill preadv!) recorded BEFORE post-compile KLD pass (B05)
            spill_rd_calls = spill_store.preadv_calls if spill_store is not None else 0
            spill_wr_calls = spill_store.pwritev_calls if spill_store is not None else 0
            compile_bytes_read_ssd = reader.bytes_read_ssd + staged_head_bytes_read[0]
            compile_bytes_served_cache = reader.bytes_served_cache
            compile_preadv_calls = reader.preadv_calls + staged_head_preadv_calls[0] + spill_rd_calls

            # 4-pass shift-invariant vocab-tiled KLD certificate on ACTUAL DEPLOYED HEAD!
            kld_cert = exact_vocab_tiled_kl_and_ooc29_cert_v80(
                lambda v0, v1: (
                    h_tea_final @ _fetch_lm_head_tile(v0, v1).transpose(0, 1),
                    _deployed_logit_fn(h_stu_final, v0, v1),
                    None,
                ),
                num_tokens=n_cal,
                vocab_size=prof.vocab_size,
                chunk_v=c_v,
                device=self.device,
            )

            # Single post-pipeline host scalar extraction (B01!) & fail-closed publication gate (B10)!
            obs_all_ok = bool(obs_all_ok_t.detach().cpu().item())
            eig_ok = bool(eig_ok_t.detach().cpu().item())
            dp_ok = bool(dp_ok_t.detach().cpu().item())
            dp_min_distortion = float(min_dist_t.detach().cpu().item()) if dp_ok else 0.0
            kld_all_finite = bool(kld_cert["all_finite"].detach().cpu().item())
            kld_sandwich_ok = bool(kld_cert["ts_sandwich_ok"].detach().cpu().item())

            if not (obs_all_ok and eig_ok and dp_ok and kld_all_finite and kld_sandwich_ok):
                raise RuntimeError(
                    f"Fail-closed checkpoint publication aborted due to numerical verification failure: "
                    f"obs_all_ok={obs_all_ok}, eig_ok={eig_ok}, dp_ok={dp_ok}, "
                    f"kld_all_finite={kld_all_finite}, kld_sandwich_ok={kld_sandwich_ok}"
                )

            write_info = writer.finalize(write_index_always=True)

            # Write faithful compiled config.json with EFFECTIVE clamped r_eff_vocab (B14)!
            out_cfg = dict(raw_cfg)
            out_cfg["chord_v80_transpiled"] = True
            out_cfg["chord_v80_schedule"] = self.cfg.schedule
            out_cfg["chord_v80_ffn_widths"] = chosen_widths
            out_cfg["chord_v80_vocab_head_size"] = v_head_eff
            out_cfg["chord_v80_vocab_tail_rank"] = r_eff_vocab
            out_cfg["chord_v80_rms_norm_eps"] = sem.rms_norm_eps
            out_cfg["chord_v80_rope_theta"] = sem.rope_theta
            out_cfg["chord_v80_rope_linear_factor"] = sem.rope_linear_factor
            (stage_dir / "config.json").write_text(
                json.dumps(out_cfg, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )

            ds_prov = eval73.DatasetProvenanceV73(
                name=calibration_source,
                split="calibration",
                domain="ooc_transpilation",
                token_count=n_cal,
                n_docs=bsz,
            )
            full_provenance = eval73.build_provenance_metadata(
                device=self.device,
                datasets=[ds_prov],
                teacher_config=raw_cfg,
                student_config=out_cfg,
                seeds={"transpile_seed": self.cfg.seed},
                student_path_label=f"ooc_v80_{self.cfg.schedule}",
                extra_dependency_files=[_THIS_FILE] + ([_LEAN_COMPANION_FILE] if _LEAN_COMPANION_FILE.is_file() else []),
            )

            write_info_published = dict(write_info)
            write_info_published["output_dir"] = str(self.output_dir)
            if write_info_published["index_path"] is not None:
                write_info_published["index_path"] = str(self.output_dir / "model.safetensors.index.json")

            report: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION_V80,
                "mode": mode_label,
                "hf_model": hf_model_label,
                "resolved_checkpoint_dir": str(self.checkpoint_dir),
                "calibration_source": calibration_source,
                "schedule": self.cfg.schedule,
                "device": str(self.device),
                "compute_dtype": str(compute_dtype),
                "checkpoint_semantics": asdict(sem),
                "model_profile": asdict(prof),
                "tile_plan": asdict(plan),
                "effective_tiles": {
                    "microbatch_m": microbatch_m,
                    "f_tile": f_tile,
                    "e_tile": e_tile,
                    "c_v": c_v,
                    "slots": slots,
                    "slot_bytes": slot_bytes,
                    "cache_cap_bytes": cache_cap,
                    "activation_spill_used": spill_store is not None,
                },
                "chosen_ffn_widths": chosen_widths,
                "dp_min_distortion": dp_min_distortion,
                "obs_all_ok": obs_all_ok,
                "eig_ok": eig_ok,
                "dp_ok": dp_ok,
                "terminal_rms_gain": {
                    "accepted": bool(rms_gain_accepted_t.detach().cpu().item()),
                    "kl_before": float(rms_kl_before_t.detach().cpu().item()),
                    "kl_after": float(rms_kl_after_t.detach().cpu().item()),
                },
                "kld_cert": {
                    "kl_ts": float(kld_cert["kl_ts"].detach().cpu().item()),
                    "kl_ts_lb": float(kld_cert["kl_ts_lb"].detach().cpu().item()),
                    "kl_ts_ub": float(kld_cert["kl_ts_ub"].detach().cpu().item()),
                    "ts_sandwich_ok": kld_sandwich_ok,
                    "all_finite": kld_all_finite,
                },
                "io_accounting": {
                    "total_w_in_bytes": total_w_in,
                    "compile_bytes_read_ssd": compile_bytes_read_ssd,
                    "compile_bytes_served_cache": compile_bytes_served_cache,
                    "compile_preadv_calls": compile_preadv_calls,
                    "compile_ssd_read_ratio": compile_bytes_read_ssd / float(max(1, total_w_in)),
                    "total_bytes_read_ssd_incl_eval": reader.bytes_read_ssd + staged_head_bytes_read[0],
                    "staged_head_bytes_read_ssd": staged_head_bytes_read[0],
                    "bytes_served_cache": reader.bytes_served_cache,
                    "preadv_calls": reader.preadv_calls + staged_head_preadv_calls[0] + spill_rd_calls,
                    "staged_head_preadv_calls": staged_head_preadv_calls[0],
                    "bytes_written_payload": write_info["bytes_written_payload"],
                    "bytes_written_headers": write_info["bytes_written_headers"],
                    "pwritev_calls": write_info["pwritev_calls"] + spill_wr_calls,
                    "activation_spill_write_bytes": spill_store.bytes_spilled_write if spill_store is not None else 0,
                    "activation_spill_read_bytes": spill_store.bytes_spilled_read if spill_store is not None else 0,
                    "activation_spill_pwritev_calls": spill_wr_calls,
                    "activation_spill_preadv_calls": spill_rd_calls,
                    "peak_gpu_bytes": streamer.peak_gpu_bytes,
                    "peak_pinned_bytes": streamer.peak_pinned_bytes,
                    "vram_cap_bytes": self.hw.vram_cap_bytes,
                    "ram_cap_bytes": self.hw.ram_cap_bytes,
                    "disk_cap_bytes": self.hw.disk_cap_bytes,
                },
                "output_checkpoint": write_info_published,
                "elapsed_seconds": time.perf_counter() - t0,
                "provenance": full_provenance,
            }
            # Validate strict RFC-8259 JSON BEFORE publishing a single file to self.output_dir (B10/B19)!
            eval73.assert_strict_rfc8259_json(report)
            eval73.save_json_atomic(stage_dir / "chord_manifest.json", report)

            # Enforce total disk cap over ALL concurrently staged artifacts (shards + index + config + manifest + spill, B17)!
            total_staged_disk_bytes = sum(p.stat().st_size for p in stage_dir.iterdir() if p.is_file())
            if total_staged_disk_bytes > self.hw.disk_cap_bytes:
                raise OSError(
                    f"Total staged checkpoint + spill bytes ({total_staged_disk_bytes} B) exceeds "
                    f"disk_cap_bytes ({self.hw.disk_cap_bytes} B) (B17)"
                )

            # Close spill file BEFORE publishing so spill file is never copied into final_dir
            if spill_store is not None:
                spill_store.close()
                spill_store = None

            _publish_staged_checkpoint_atomically_v80(stage_dir, self.output_dir)
            return report
        except Exception:
            if writer is not None:
                writer.close_abort()
            raise
        finally:
            compute_stack.close()
            if reader is not None:
                reader.close()
            if staged_vocab_reader is not None:
                staged_vocab_reader.close()
            if spill_store is not None:
                spill_store.close()
            shutil.rmtree(stage_dir, ignore_errors=True)


def evaluate_compiled_checkpoint_dense_fp64_v80(
    compiled_weights: Mapping[str, Tensor],
    prof: ModelProfileV80,
    sem: CheckpointSemanticsV80,
    input_ids: Tensor,
    *,
    device: torch.device,
    doc_ids: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Independent dense FP64 forward pass on a reloaded compiled checkpoint for genuine OOC eval (B19).

    Computes the compiled student's OWN hidden states and full-vocab FP64 logits directly from the
    reloaded safetensors weights (never reusing monolithic hidden states or production tiled GQA!).
    """
    bsz, seq_len = input_ids.shape
    n_tok = bsz * seq_len
    w = {k: v.to(device=device, dtype=torch.float64) for k, v in compiled_weights.items()}
    ids = input_ids.to(device=device, dtype=torch.long)
    doc = doc_ids.to(device=device, dtype=torch.long) if doc_ids is not None else None
    is_moe = prof.num_experts > 0

    def _rms(x: Tensor, nw: Tensor) -> Tensor:
        inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + float(sem.rms_norm_eps))
        return x * inv * nw

    h = F.embedding(ids, w["model.embed_tokens.weight"])
    pos = torch.arange(seq_len, dtype=torch.float64, device=device) / float(sem.rope_linear_factor)
    half = prof.head_dim // 2
    inv_f = 1.0 / (float(sem.rope_theta) ** (torch.arange(0, prof.head_dim, 2, dtype=torch.float64, device=device) / float(prof.head_dim)))
    freqs = pos.unsqueeze(-1) * inv_f.unsqueeze(0)
    cos = torch.cos(freqs).view(1, 1, seq_len, half)
    sin = torch.sin(freqs).view(1, 1, seq_len, half)

    def _rot(t: Tensor) -> Tensor:
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t2 * cos + t1 * sin], dim=-1)

    q_pos = torch.arange(seq_len, device=device).view(1, 1, seq_len, 1)
    k_pos = torch.arange(seq_len, device=device).view(1, 1, 1, seq_len)
    causal = k_pos <= q_pos
    if doc is not None:
        causal = causal & (doc.view(bsz, 1, seq_len, 1) == doc.view(bsz, 1, 1, seq_len))

    for l_i in range(prof.num_layers):
        pfx = f"model.layers.{l_i}"
        xn = _rms(h, w[f"{pfx}.input_layernorm.weight"])
        q = F.linear(xn, w[f"{pfx}.self_attn.q_proj.weight"], w.get(f"{pfx}.self_attn.q_proj.bias")).view(bsz, seq_len, prof.num_heads, prof.head_dim).transpose(1, 2)
        k = F.linear(xn, w[f"{pfx}.self_attn.k_proj.weight"], w.get(f"{pfx}.self_attn.k_proj.bias")).view(bsz, seq_len, prof.num_kv_heads, prof.head_dim).transpose(1, 2)
        v = F.linear(xn, w[f"{pfx}.self_attn.v_proj.weight"], w.get(f"{pfx}.self_attn.v_proj.bias")).view(bsz, seq_len, prof.num_kv_heads, prof.head_dim).transpose(1, 2)
        q, k = _rot(q), _rot(k)
        rep = prof.num_heads // prof.num_kv_heads
        if rep > 1:
            k = k.unsqueeze(2).expand(bsz, prof.num_kv_heads, rep, seq_len, prof.head_dim).reshape(bsz, prof.num_heads, seq_len, prof.head_dim)
            v = v.unsqueeze(2).expand(bsz, prof.num_kv_heads, rep, seq_len, prof.head_dim).reshape(bsz, prof.num_heads, seq_len, prof.head_dim)
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(float(prof.head_dim))
        sc = sc.masked_fill(~causal, -float("inf"))
        p = F.softmax(sc, dim=-1)
        a = (p @ v).transpose(1, 2).contiguous().view(bsz, seq_len, prof.num_heads * prof.head_dim)
        h_mid = h + F.linear(a, w[f"{pfx}.self_attn.o_proj.weight"])

        xm = _rms(h_mid, w[f"{pfx}.post_attention_layernorm.weight"]).reshape(n_tok, prof.hidden_dim)
        if is_moe:
            logits_r = xm @ w[f"{pfx}.mlp.router.weight"].transpose(0, 1)
            idx_all = torch.arange(prof.num_experts, dtype=torch.long, device=device).unsqueeze(0).expand(n_tok, -1)
            empty_v = torch.full((n_tok, prof.moe_topk), -float("inf"), dtype=torch.float64, device=device)
            empty_i = torch.full((n_tok, prof.moe_topk), 1 << 60, dtype=torch.long, device=device)
            tv, ti = _deterministic_topk_merge_device_v80(empty_v, empty_i, logits_r, idx_all, prof.moe_topk)
            tw = F.softmax(tv, dim=-1)
            wg = w[f"{pfx}.mlp.experts.gate_proj.weight"]
            wu = w[f"{pfx}.mlp.experts.up_proj.weight"]
            wd = w[f"{pfx}.mlp.experts.down_proj.weight"]
            ym = torch.zeros_like(xm)
            for eid in range(prof.num_experts):
                wt = torch.where(ti == eid, tw, torch.zeros_like(tw)).sum(dim=-1, keepdim=True)
                ym = ym + wt * ((F.silu(xm @ wg[eid].transpose(0, 1)) * (xm @ wu[eid].transpose(0, 1))) @ wd[eid].transpose(0, 1))
            h = h_mid + ym.view(bsz, seq_len, prof.hidden_dim)
        else:
            act = F.silu(xm @ w[f"{pfx}.mlp.gate_proj.weight"].transpose(0, 1)) * (xm @ w[f"{pfx}.mlp.up_proj.weight"].transpose(0, 1))
            h = h_mid + (act @ w[f"{pfx}.mlp.down_proj.weight"].transpose(0, 1)).view(bsz, seq_len, prof.hidden_dim)

    h_fin = _rms(h, w["model.norm.weight"]).reshape(n_tok, prof.hidden_dim)
    if "chord_lm_head.u_tail" in w or "chord_lm_head.w_head" in w:
        parts: list[Tensor] = []
        if "chord_lm_head.w_head" in w:
            parts.append(h_fin @ w["chord_lm_head.w_head"].transpose(0, 1))
        if "chord_lm_head.u_tail" in w:
            parts.append((h_fin @ w["chord_lm_head.v_basis"]) @ w["chord_lm_head.u_tail"].transpose(0, 1))
        logits = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
    else:
        lm_k = "lm_head.weight" if "lm_head.weight" in w else "model.embed_tokens.weight"
        logits = h_fin @ w[lm_k].transpose(0, 1)
    return h_fin, logits


def monolithic_incore_transpile_reference_v80(
    weights: Mapping[str, Tensor],
    prof: ModelProfileV80,
    input_ids: Tensor,
    *,
    cfg: OOCTranspileConfigV80,
    device: torch.device,
    compute_dtype: torch.dtype,
    doc_ids: Tensor | None = None,
    sem: CheckpointSemanticsV80 | None = None,
) -> tuple[dict[str, Tensor], Tensor, Tensor, list[int]]:
    """Infinite-VRAM monolithic in-core GPU reference transpiler (matching B12/B13/B14 semantics)."""
    cfg.validate()
    eff_sem = sem or CheckpointSemanticsV80(
        model_type="qwen2",
        rms_norm_eps=cfg.rms_eps if cfg.rms_eps is not None else 1e-6,
        rope_theta=cfg.rope_theta if cfg.rope_theta is not None else 1_000_000.0,
        rope_linear_factor=1.0,
        tie_word_embeddings=("lm_head.weight" not in weights),
        attention_bias_expected=False,
    )
    w = {k: v.to(device=device, dtype=compute_dtype) for k, v in weights.items()}
    ids_clean = _validate_input_ids_v80(input_ids, prof.vocab_size).to(device=device)
    bsz, seq_len = ids_clean.shape
    n_cal = bsz * seq_len
    doc_dev = doc_ids.to(device=device) if doc_ids is not None else None
    is_moe = prof.num_experts > 0
    width_grid, default_keep = _ffn_candidate_width_grid(prof.ffn_dim, cfg.ffn_keep_ratio)
    f_exp_keep = max(1, min(prof.expert_ffn_dim, int(round(prof.expert_ffn_dim * cfg.ffn_keep_ratio)))) if is_moe else 0
    has_lm_head = "lm_head.weight" in w
    lm_key = "lm_head.weight" if has_lm_head else "model.embed_tokens.weight"

    def _run_mixer(l_i: int, h_in: Tensor) -> Tensor:
        pfx = f"model.layers.{l_i}"
        return _run_mixer_microbatched_device_v80(
            h_in,
            w[f"{pfx}.input_layernorm.weight"],
            w[f"{pfx}.self_attn.q_proj.weight"],
            w[f"{pfx}.self_attn.k_proj.weight"],
            w[f"{pfx}.self_attn.v_proj.weight"],
            w[f"{pfx}.self_attn.o_proj.weight"],
            w.get(f"{pfx}.self_attn.q_proj.bias"),
            w.get(f"{pfx}.self_attn.k_proj.bias"),
            w.get(f"{pfx}.self_attn.v_proj.bias"),
            num_heads=prof.num_heads,
            num_kv_heads=prof.num_kv_heads,
            head_dim=prof.head_dim,
            rms_eps=eff_sem.rms_norm_eps,
            rope_theta=eff_sem.rope_theta,
            rope_linear_factor=eff_sem.rope_linear_factor,
            q_chunk=cfg.q_chunk,
            k_chunk=cfg.k_chunk,
            microbatch_m=n_cal,
            doc_ids=doc_dev,
        )

    def _monolithic_obs_salience(a64: Tensor, wd64: Tensor, fisher_w: Tensor | None) -> Tensor:
        f_d = a64.shape[1]
        d_o = wd64.shape[0]
        g = a64.transpose(0, 1) @ a64 + float(cfg.ridge_mu) * torch.eye(f_d, dtype=torch.float64, device=device)
        g_inv, _ = _device_spd_cholesky_solve_f64(g, torch.eye(f_d, dtype=torch.float64, device=device))
        h_inv_diag = torch.diagonal(g_inv).clamp_min(1e-30)
        fw = fisher_w.to(torch.float64).clamp_min(0.0) if fisher_w is not None else torch.ones((d_o,), dtype=torch.float64, device=device)
        return (wd64.pow(2) * fw.unsqueeze(1)).sum(dim=0) / h_inv_diag

    h_emb = F.embedding(ids_clean, w["model.embed_tokens.weight"])
    compiled: dict[str, Tensor] = {"model.embed_tokens.weight": w["model.embed_tokens.weight"].clone()}
    chosen_widths = [f_exp_keep if is_moe else default_keep] * prof.num_layers
    fisher_diag: Tensor | None = None

    if cfg.schedule == "2pass":
        h_t = h_emb
        dist_rows: list[Tensor] = []
        for l_i in range(prof.num_layers):
            h_mid = _run_mixer(l_i, h_t)
            pfx = f"model.layers.{l_i}"
            xm = _rms_norm_device_v80(h_mid, w[f"{pfx}.post_attention_layernorm.weight"], eps=eff_sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
            if is_moe:
                x64 = xm.to(torch.float64)
                idx_all = torch.arange(prof.num_experts, dtype=torch.long, device=device).unsqueeze(0).expand(n_cal, -1)
                empty_v = torch.full((n_cal, prof.moe_topk), -float("inf"), dtype=torch.float64, device=device)
                empty_i = torch.full((n_cal, prof.moe_topk), 1 << 60, dtype=torch.long, device=device)
                tv, ti = _deterministic_topk_merge_device_v80(
                    empty_v, empty_i, x64 @ w[f"{pfx}.mlp.router.weight"].to(torch.float64).transpose(0, 1), idx_all, prof.moe_topk
                )
                tw = F.softmax(tv, dim=-1)
                ym = torch.zeros_like(x64)
                for eid in range(prof.num_experts):
                    wt = torch.where(ti == eid, tw, torch.zeros_like(tw)).sum(dim=-1, keepdim=True)
                    act = F.silu(x64 @ w[f"{pfx}.mlp.experts.gate_proj.weight"][eid].to(torch.float64).transpose(0, 1)) * (
                        x64 @ w[f"{pfx}.mlp.experts.up_proj.weight"][eid].to(torch.float64).transpose(0, 1)
                    )
                    ym = ym + wt * (act @ w[f"{pfx}.mlp.experts.down_proj.weight"][eid].to(torch.float64).transpose(0, 1))
                h_t = h_mid + ym.to(compute_dtype).view(bsz, seq_len, prof.hidden_dim)
            else:
                x64 = xm.to(torch.float64)
                a64 = F.silu(x64 @ w[f"{pfx}.mlp.gate_proj.weight"].to(torch.float64).transpose(0, 1)) * (
                    x64 @ w[f"{pfx}.mlp.up_proj.weight"].to(torch.float64).transpose(0, 1)
                )
                wd64 = w[f"{pfx}.mlp.down_proj.weight"].to(torch.float64)
                sal = _monolithic_obs_salience(a64, wd64, None)
                dist_rows.append(_compute_obs_distortion_curve_from_salience_v80(sal, width_grid))
                h_t = h_mid + (a64 @ wd64.transpose(0, 1)).to(compute_dtype).view(bsz, seq_len, prof.hidden_dim)

        h_t_fin = _rms_norm_device_v80(h_t, w["model.norm.weight"], eps=eff_sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
        lm64 = w[lm_key].to(torch.float64)
        p_t = F.softmax(h_t_fin.to(torch.float64) @ lm64.transpose(0, 1), dim=-1)
        ew = p_t @ lm64
        var_c = (p_t.unsqueeze(-1) * (lm64.unsqueeze(0) - ew.unsqueeze(1)).pow(2)).sum(dim=1)
        fisher_diag = var_c.clamp_min(0.0).mean(dim=0)

        if not is_moe:
            chosen_t, _ = solve_global_ffn_dp_device_v80(
                torch.stack(dist_rows, dim=0), width_grid, prof.num_layers * default_keep
            )
            chosen_widths = [int(v) for v in chosen_t.detach().cpu().tolist()]

    h_tea = h_emb
    h_stu = h_emb.clone()
    for l_i in range(prof.num_layers):
        pfx = f"model.layers.{l_i}"
        h_mid_t = _run_mixer(l_i, h_tea)
        h_mid_s = h_mid_t.clone() if l_i == 0 else _run_mixer(l_i, h_stu)
        for suf in (
            "input_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_proj.bias",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.bias",
            "post_attention_layernorm.weight",
        ):
            key = f"{pfx}.{suf}"
            if key in w:
                compiled[key] = w[key].clone()
        pnw = w[f"{pfx}.post_attention_layernorm.weight"]
        x_t = _rms_norm_device_v80(h_mid_t, pnw, eps=eff_sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
        x_s = _rms_norm_device_v80(h_mid_s, pnw, eps=eff_sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
        if is_moe:
            rw = w[f"{pfx}.mlp.router.weight"]
            compiled[f"{pfx}.mlp.router.weight"] = rw.clone()
            xt64, xs64, rw64 = x_t.to(torch.float64), x_s.to(torch.float64), rw.to(torch.float64)
            idx_all = torch.arange(prof.num_experts, dtype=torch.long, device=device).unsqueeze(0).expand(n_cal, -1)
            empty_v = torch.full((n_cal, prof.moe_topk), -float("inf"), dtype=torch.float64, device=device)
            empty_i = torch.full((n_cal, prof.moe_topk), 1 << 60, dtype=torch.long, device=device)
            tv_t, ti_t = _deterministic_topk_merge_device_v80(
                empty_v, empty_i, xt64 @ rw64.transpose(0, 1), idx_all, prof.moe_topk
            )
            tw_t = F.softmax(tv_t, dim=-1)
            tv_s, ti_s = _deterministic_topk_merge_device_v80(
                empty_v, empty_i, xs64 @ rw64.transpose(0, 1), idx_all, prof.moe_topk
            )
            tw_s = F.softmax(tv_s, dim=-1)
            out_t64, out_s64 = torch.zeros_like(xt64), torch.zeros_like(xs64)
            wg_l, wu_l, wd_l = [], [], []
            for eid in range(prof.num_experts):
                mt, ms = ti_t == eid, ti_s == eid
                wt_t = torch.where(mt, tw_t, torch.zeros_like(tw_t)).sum(dim=-1, keepdim=True)
                wt_s = torch.where(ms, tw_s, torch.zeros_like(tw_s)).sum(dim=-1, keepdim=True)
                yt_c, ys_c, wgk, wuk, wdk, _ = _compress_moe_expert_device_v80(
                    xt64, xs64, wt_t, wt_s, mt.any(dim=-1, keepdim=True), ms.any(dim=-1, keepdim=True),
                    w[f"{pfx}.mlp.experts.gate_proj.weight"][eid],
                    w[f"{pfx}.mlp.experts.up_proj.weight"][eid],
                    w[f"{pfx}.mlp.experts.down_proj.weight"][eid],
                    f_exp_keep=chosen_widths[l_i], ridge_mu=cfg.ridge_mu, compute_dtype=compute_dtype,
                    fisher_diag=fisher_diag if cfg.schedule == "2pass" else None,
                )
                out_t64 = out_t64 + yt_c
                out_s64 = out_s64 + ys_c
                wg_l.append(wgk)
                wu_l.append(wuk)
                wd_l.append(wdk)
            compiled[f"{pfx}.mlp.experts.gate_proj.weight"] = torch.stack(wg_l, dim=0)
            compiled[f"{pfx}.mlp.experts.up_proj.weight"] = torch.stack(wu_l, dim=0)
            compiled[f"{pfx}.mlp.experts.down_proj.weight"] = torch.stack(wd_l, dim=0)
            h_tea = h_mid_t + out_t64.to(compute_dtype).view(bsz, seq_len, prof.hidden_dim)
            h_stu = h_mid_s + out_s64.to(compute_dtype).view(bsz, seq_len, prof.hidden_dim)
        else:
            x_t64, x_s64 = x_t.to(torch.float64), x_s.to(torch.float64)
            wg_full = w[f"{pfx}.mlp.gate_proj.weight"]
            wu_full = w[f"{pfx}.mlp.up_proj.weight"]
            wd_full = w[f"{pfx}.mlp.down_proj.weight"]
            a_t64 = F.silu(x_t64 @ wg_full.to(torch.float64).transpose(0, 1)) * (x_t64 @ wu_full.to(torch.float64).transpose(0, 1))
            a_s64 = F.silu(x_s64 @ wg_full.to(torch.float64).transpose(0, 1)) * (x_s64 @ wu_full.to(torch.float64).transpose(0, 1))
            y_t64 = a_t64 @ wd_full.to(torch.float64).transpose(0, 1)
            fw = chosen_widths[l_i]
            if cfg.schedule == "1pass" and fw == prof.ffn_dim and cfg.ffn_keep_ratio == 1.0:
                wg_k, wu_k, wd_k = wg_full.clone(), wu_full.clone(), wd_full.clone()
                a_s_k = a_s64
            else:
                sal = _monolithic_obs_salience(a_t64, wd_full.to(torch.float64), fisher_diag if cfg.schedule == "2pass" else None)
                _, top_i = torch.topk(sal, fw, largest=True, sorted=True)
                keep_i, _ = torch.sort(top_i)
                a_s_k = a_s64.index_select(1, keep_i)
                wg_k = wg_full.index_select(0, keep_i)
                wu_k = wu_full.index_select(0, keep_i)
                wd_k_init = wd_full.index_select(1, keep_i)
                y_target = (
                    (h_mid_t.reshape(n_cal, prof.hidden_dim).to(torch.float64) + y_t64 - h_mid_s.reshape(n_cal, prof.hidden_dim).to(torch.float64))
                    if cfg.schedule == "2pass"
                    else y_t64
                )
                wd_k, _ = _refit_kept_down_proj_device_v80(
                    a_s_k, y_target, wd_k_init, ridge_mu=cfg.ridge_mu, orig_dtype=compute_dtype
                )
            compiled[f"{pfx}.mlp.gate_proj.weight"] = wg_k
            compiled[f"{pfx}.mlp.up_proj.weight"] = wu_k
            compiled[f"{pfx}.mlp.down_proj.weight"] = wd_k
            h_tea = h_mid_t + y_t64.to(compute_dtype).view(bsz, seq_len, prof.hidden_dim)
            h_stu = h_mid_s + (a_s_k @ wd_k.to(torch.float64).transpose(0, 1)).to(compute_dtype).view(bsz, seq_len, prof.hidden_dim)

    h_tea_fin = _rms_norm_device_v80(h_tea, w["model.norm.weight"], eps=eff_sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
    h_stu_pre = h_stu.reshape(n_cal, prof.hidden_dim)
    lm_w = w[lm_key]
    c_v_ref = max(1, prof.vocab_size // 4)

    # Compile vocab BEFORE terminal RMSNorm so rollback evaluates exact deployed factorized head (B12)!
    dep_lm_eff: Tensor = lm_w
    v_head_ref = min(cfg.vocab_head_size, prof.vocab_size) if cfg.vocab_tail_rank > 0 else prof.vocab_size
    if cfg.vocab_tail_rank > 0:
        v_head = v_head_ref
        r_eff = min(cfg.vocab_tail_rank, prof.hidden_dim)
        parts_dep: list[Tensor] = []
        if v_head > 0:
            compiled["chord_lm_head.w_head"] = lm_w[:v_head].clone()
            parts_dep.append(compiled["chord_lm_head.w_head"])
        if prof.vocab_size > v_head:
            wt64 = lm_w[v_head:].to(torch.float64)
            g_tail = wt64.transpose(0, 1) @ wt64
            _, eigvecs, _ = _sym_eig_jacobi_device_f64(g_tail, sweeps=cfg.jacobi_sweeps)
            v_basis = eigvecs[:, :r_eff]
            compiled["chord_lm_head.v_basis"] = v_basis.to(compute_dtype)
            compiled["chord_lm_head.u_tail"] = (wt64 @ v_basis).to(compute_dtype)
            parts_dep.append(compiled["chord_lm_head.u_tail"] @ compiled["chord_lm_head.v_basis"].transpose(0, 1))
        dep_lm_eff = parts_dep[0] if len(parts_dep) == 1 else torch.cat(parts_dep, dim=0)
    elif has_lm_head:
        compiled["lm_head.weight"] = lm_w.clone()

    norm_out = w["model.norm.weight"].clone()
    if cfg.fit_terminal_rms_gain:
        def _ref_iter() -> Iterator[tuple[int, int, Tensor]]:
            for r0 in range(0, prof.vocab_size, c_v_ref):
                r1 = min(prof.vocab_size, r0 + c_v_ref)
                yield (r0, r1, lm_w[r0:r1])

        def _ref_stu_iter() -> Iterator[tuple[int, int, Tensor]]:
            for r0 in range(0, prof.vocab_size, c_v_ref):
                r1 = min(prof.vocab_size, r0 + c_v_ref)
                yield (r0, r1, dep_lm_eff[r0:r1])

        def _ref_dep_logit_fn(hs: Tensor, v0: int, v1: int) -> Tensor:
            parts_l: list[Tensor] = []
            if v0 < v_head_ref:
                he = min(v1, v_head_ref)
                parts_l.append(hs @ compiled["chord_lm_head.w_head"][v0:he].transpose(0, 1))
            if v1 > v_head_ref:
                ts = max(v0, v_head_ref)
                u_sl = compiled["chord_lm_head.u_tail"][ts - v_head_ref : v1 - v_head_ref]
                parts_l.append((hs @ compiled["chord_lm_head.v_basis"]) @ u_sl.transpose(0, 1))
            return parts_l[0] if len(parts_l) == 1 else torch.cat(parts_l, dim=-1)

        norm_out, _, _, _ = fit_terminal_rms_gain_streamed_v80(
            h_tea_fin,
            h_stu_pre,
            norm_out,
            _ref_iter,
            lambda v0, v1: lm_w[v0:v1],
            vocab_size=prof.vocab_size,
            chunk_v=c_v_ref,
            rms_eps=eff_sem.rms_norm_eps,
            student_logit_tile_fn=_ref_dep_logit_fn if cfg.vocab_tail_rank > 0 else None,
            student_vocab_tile_iter_fn=_ref_stu_iter if cfg.vocab_tail_rank > 0 else None,
        )
    compiled["model.norm.weight"] = norm_out
    h_stu_fin = _rms_norm_device_v80(h_stu_pre, norm_out, eps=eff_sem.rms_norm_eps)
    return compiled, h_tea_fin, h_stu_fin, chosen_widths


def resolve_hf_checkpoint_dir_v80(model_ref: str) -> Path:
    """Resolve a local checkpoint directory OR HF Hub repo ID without loading weights into RAM."""
    ref = _validate_str(model_ref, "hf_model")
    p = Path(ref)
    if p.exists():
        if not p.is_dir():
            raise FileNotFoundError(f"Local --hf-model path is not a directory: {p}")
        return p.resolve()
    if ref.startswith(("/", "./", "../", "~")) or (os.sep in ref and ref.count("/") > 1):
        raise FileNotFoundError(f"Local --hf-model directory not found: {ref}")
    if "/" not in ref:
        raise FileNotFoundError(f"Local --hf-model directory not found (and not an org/repo ID): {ref}")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            f"huggingface_hub is required to download Hub repo {ref!r} (or pass a local checkpoint directory)"
        ) from exc
    local_dir = snapshot_download(
        repo_id=ref,
        allow_patterns=[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "model-*.safetensors",
        ],
    )
    return Path(local_dir).resolve()


# ============================================================================
# SECTION 6: Hardened #666 FakeCUDA Purity Spy, Synthetic Self-Test, Smoke & CLI
# ============================================================================


class _HardenedOOCFakeCudaSpyV80(torch.utils._python_dispatch.TorchDispatchMode):
    """Hardened #666/#786 FakeTensorMode CUDA purity spy inspecting BOTH inputs & outputs (B19).

    Traps:
      - Host-sync & dynamic-shape ops (``_local_scalar_dense``, ``nonzero``, boolean-mask
        ``aten.index.Tensor``, ``bincount``, ``unique``, ``_linalg_check_errors``),
      - Forbidden black-box linear algebra (``linalg_svd``, ``linalg_qr``, ``geqrf``,
        ``orgqr``, ``ormqr``, ``linalg_eigh``, ``_linalg_eigh``, ``linalg_solve``),
      - ANY CPU / wrong-device tensor on EITHER inputs OR outputs (catching CPU->CUDA ``copy_``!),
      - ANY ``[M, V]`` or ``[V, M]`` vocabulary allocation (size ``>= mv_cap``),
      - ANY quadratic ``[B, H, T, T]`` attention score allocation (``quad_seq_len``),
      - ANY dense ``[f, f]`` FFN Gram allocation (``forbidden_sq_dims``).
    """

    FORBIDDEN_OP_SUBSTRS: tuple[str, ...] = (
        "_local_scalar_dense",
        "nonzero",
        "bincount",
        "unique",
        "_linalg_check_errors",
        "linalg_svd",
        "linalg_qr",
        "geqrf",
        "orgqr",
        "ormqr",
        "linalg_eigh",
        "_linalg_eigh",
        "linalg_solve",
    )

    def __init__(
        self,
        *,
        expected_device: str = "cuda:0",
        mv_elem_cap: int | None = None,
        quad_seq_len: int | None = None,
        forbidden_sq_dims: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.expected_device = torch.device(expected_device)
        self.mv_elem_cap = mv_elem_cap
        self.quad_seq_len = quad_seq_len
        self.forbidden_sq_dims = frozenset(int(x) for x in forbidden_sq_dims)
        self.op_count: int = 0
        self.violations: list[str] = []

    def _check_tensor(self, t: Tensor, op_name: str, role: str) -> None:
        if t.device != self.expected_device:
            self.violations.append(f"{op_name}({role}): wrong device {t.device} != {self.expected_device}")
        if self.mv_elem_cap is not None and t.numel() >= self.mv_elem_cap:
            self.violations.append(
                f"{op_name}({role}): tensor numel {t.numel()} >= mv_elem_cap {self.mv_elem_cap} shape={tuple(t.shape)}"
            )
        if self.quad_seq_len is not None and t.ndim >= 2:
            if t.shape[-1] == self.quad_seq_len and t.shape[-2] == self.quad_seq_len:
                self.violations.append(
                    f"{op_name}({role}): quadratic attention shape {tuple(t.shape)} (T={self.quad_seq_len})"
                )
        if self.forbidden_sq_dims and t.ndim == 2 and t.shape[0] == t.shape[1] and t.shape[0] in self.forbidden_sq_dims:
            self.violations.append(f"{op_name}({role}): forbidden square [f,f] shape {tuple(t.shape)}")

    def _visit_tree(self, obj: Any, op_name: str, role: str) -> None:
        if isinstance(obj, Tensor):
            self._check_tensor(obj, op_name, role)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                self._visit_tree(item, op_name, role)
        elif isinstance(obj, dict):
            for item in obj.values():
                self._visit_tree(item, op_name, role)

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        self.op_count += 1
        op_name = str(func)
        kw = kwargs or {}
        for bad in self.FORBIDDEN_OP_SUBSTRS:
            if bad in op_name:
                self.violations.append(f"forbidden_op:{op_name}")
                break
        if "aten.index.Tensor" in op_name and len(args) >= 2:
            idx_list = args[1]
            if isinstance(idx_list, (list, tuple)):
                for idx_t in idx_list:
                    if isinstance(idx_t, Tensor) and idx_t.dtype == torch.bool:
                        self.violations.append(f"boolean_mask_index:{op_name}")
        if "device" in kw and kw["device"] is not None:
            d_arg = torch.device(kw["device"])
            if d_arg != self.expected_device:
                self.violations.append(f"{op_name}: factory device {d_arg} != {self.expected_device}")
        # Inspect ALL inputs (catches CPU->CUDA copy_ into existing CUDA dst, B19!)
        self._visit_tree(args, op_name, "in")
        self._visit_tree(kw, op_name, "kw")
        out = func(*args, **kw)
        self._visit_tree(out, op_name, "out")
        return out


def _run_hardened_fake_cuda_purity_audit_v80() -> dict[str, Any]:
    """Hardened 4-dtype (BF16/FP16/FP32/FP64) FakeCUDA audit covering isolated kernels + FULL schedules (B01/B19)."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    cuda0 = torch.device("cuda:0")
    pos_controls: dict[str, bool] = {}

    with FakeTensorMode(allow_non_fake_inputs=False):
        def _probe(name: str, fn: Callable[[], Any], **spy_kw: Any) -> None:
            s = _HardenedOOCFakeCudaSpyV80(expected_device="cuda:0", **spy_kw)
            with s:
                try:
                    fn()
                except Exception:
                    pass
            pos_controls[name] = len(s.violations) > 0

        _probe("nonzero_trapped", lambda: torch.ones((4,), device=cuda0).nonzero())
        _probe("bool_index_trapped", lambda: (lambda x: x[x > 0])(torch.ones((4,), device=cuda0)))
        _probe("bincount_trapped", lambda: torch.bincount(torch.zeros((4,), dtype=torch.long, device=cuda0), minlength=4))
        _probe("linalg_qr_trapped", lambda: torch.linalg.qr(torch.eye(4, device=cuda0)))
        _probe("linalg_svd_trapped", lambda: torch.linalg.svd(torch.eye(4, device=cuda0)))
        _probe("cpu_factory_trapped", lambda: torch.zeros((4,), device="cpu"))
        # B19: explicit CPU->CUDA copy_ into existing CUDA destination MUST be trapped!
        cpu_src = torch.ones((4,), device="cpu")
        cuda_dst = torch.zeros((4,), device=cuda0)
        _probe("cpu_to_cuda_copy_trapped", lambda: cuda_dst.copy_(cpu_src))
        _probe("mv_cap_trapped", lambda: torch.zeros((16, 128), device=cuda0), mv_elem_cap=16 * 128)
        _probe("quad_attn_trapped", lambda: torch.zeros((1, 2, 19, 19), device=cuda0), quad_seq_len=19)
        _probe("ff_gram_trapped", lambda: torch.zeros((36, 36), device=cuda0), forbidden_sq_dims=(36,))

    if not all(pos_controls.values()):
        raise AssertionError(f"FakeCUDA spy positive control failed: {pos_controls}")

    total_ops = 0
    per_dtype_ops: dict[str, int] = {}
    t_len = 13
    bsz_f = 2
    m_tok = bsz_f * t_len
    v_tot = 64
    c_v = 16
    mv_cap = m_tok * v_tot  # 1664; every vocab tile is 26*16=416 << 1664!
    f_dim_f = 24
    f_keep_f = 18

    for dt_name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32), ("fp64", torch.float64)):
        with FakeTensorMode(allow_non_fake_inputs=False):
            # 1. Isolated numerical kernels (forbidding [24,24], [18,18], [13,13], and >= M*V!)
            spy = _HardenedOOCFakeCudaSpyV80(
                expected_device="cuda:0",
                mv_elem_cap=mv_cap,
                quad_seq_len=t_len,
                forbidden_sq_dims=(f_dim_f, f_keep_f),
            )
            with spy:
                st = torch.ones((4, 6, 5), dtype=dt, device=cuda0)
                _ = score_five_machine_pipeline_device_v80(st, slots=2, return_ok=True)
                _ = score_five_machine_pipeline_device_v80(st, slots=1, return_ok=True)

                d = 8
                x_seq = torch.randn((1, t_len, d), dtype=dt, device=cuda0)
                nw = torch.ones((d,), dtype=dt, device=cuda0)
                xn = _rms_norm_device_v80(x_seq, nw)
                q = xn.view(1, t_len, 2, 4).transpose(1, 2)
                k = xn[..., :4].contiguous().view(1, t_len, 1, 4).transpose(1, 2)
                v = xn[..., 4:].contiguous().view(1, t_len, 1, 4).transpose(1, 2)
                q, k = _apply_rope_device_v80(q, k, rope_linear_factor=2.0)
                doc = torch.zeros((bsz_f, t_len), dtype=torch.long, device=cuda0)
                _ = _tiled_causal_gqa_v80(q, k, v, q_chunk=4, k_chunk=5, doc_ids=doc[:1])

                a_tiles = [torch.randn((8, 8), dtype=dt, device=cuda0) for _ in range(3)]
                wd_tiles = [torch.randn((d, 8), dtype=dt, device=cuda0) for _ in range(3)]
                y_tgt = torch.randn((8, d), dtype=dt, device=cuda0)
                _ = tiled_dual_ridge_and_woodbury_obs_v80(a_tiles, y_tgt, ridge_mu=1e-2, w_down_tiles=wd_tiles)
                _ = block_schur_solve_v80(
                    torch.eye(4, dtype=dt, device=cuda0) * 2.0,
                    torch.zeros((4, 4), dtype=dt, device=cuda0),
                    torch.eye(4, dtype=dt, device=cuda0) * 3.0,
                    torch.ones((4, 2), dtype=dt, device=cuda0),
                    torch.ones((4, 2), dtype=dt, device=cuda0),
                )
                _ = _sym_eig_jacobi_device_f64(torch.eye(6, dtype=dt, device=cuda0), sweeps=4)

                x2d = torch.randn((m_tok, d), dtype=dt, device=cuda0)
                rw = torch.randn((6, d), dtype=dt, device=cuda0)
                e_tiles = [
                    (
                        e0, e0 + 2,
                        torch.randn((2, 8, d), dtype=dt, device=cuda0),
                        torch.randn((2, 8, d), dtype=dt, device=cuda0),
                        torch.randn((2, d, 8), dtype=dt, device=cuda0),
                    )
                    for e0 in range(0, 6, 2)
                ]
                _ = moe_expert_tile_forward_device_v80(x2d, rw, e_tiles, topk=2, router_tile_e=2)

                # Standalone vocab_row_tile_svd_and_compile_v80 with head_size=V & no callbacks (0 [V,d], B04!)
                v_tiles_f = [
                    (r0, min(v_tot, r0 + c_v), torch.randn((min(v_tot, r0 + c_v) - r0, d), dtype=dt, device=cuda0))
                    for r0 in range(0, v_tot, c_v)
                ]
                _ = vocab_row_tile_svd_and_compile_v80(
                    lambda _vt=v_tiles_f: iter(_vt),
                    vocab_size=v_tot, hidden_dim=d, head_size=v_tot, tail_rank=4,
                    device=cuda0, orig_dtype=dt, jacobi_sweeps=4,
                )

                # Full 1-pass AND 2-pass schedules purely on CUDA (B01/B19)!
                prof_f = ModelProfileV80(
                    num_layers=2, hidden_dim=d, ffn_dim=f_dim_f, vocab_size=v_tot,
                    num_heads=2, num_kv_heads=1, head_dim=4,
                    weight_elem_bytes=dt.itemsize, act_elem_bytes=dt.itemsize, out_elem_bytes=dt.itemsize,
                )
                sem_f = CheckpointSemanticsV80(
                    model_type="qwen2", rms_norm_eps=1e-6, rope_theta=1e6,
                    rope_linear_factor=1.0, tie_word_embeddings=False, attention_bias_expected=False,
                )
                w_fake: dict[str, Tensor] = {
                    "model.embed_tokens.weight": torch.randn((v_tot, d), dtype=dt, device=cuda0),
                    "model.norm.weight": torch.ones((d,), dtype=dt, device=cuda0),
                    "lm_head.weight": torch.randn((v_tot, d), dtype=dt, device=cuda0),
                }
                for li in range(2):
                    pfx = f"model.layers.{li}"
                    w_fake[f"{pfx}.input_layernorm.weight"] = torch.ones((d,), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.self_attn.q_proj.weight"] = torch.randn((8, d), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.self_attn.k_proj.weight"] = torch.randn((4, d), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.self_attn.v_proj.weight"] = torch.randn((4, d), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.self_attn.o_proj.weight"] = torch.randn((d, 8), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.post_attention_layernorm.weight"] = torch.ones((d,), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.mlp.gate_proj.weight"] = torch.randn((f_dim_f, d), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.mlp.up_proj.weight"] = torch.randn((f_dim_f, d), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.mlp.down_proj.weight"] = torch.randn((d, f_dim_f), dtype=dt, device=cuda0)
                ids_f = torch.zeros((bsz_f, t_len), dtype=torch.long, device=cuda0)
                for sched in ("1pass", "2pass"):
                    cfg_f = OOCTranspileConfigV80(
                        schedule=sched, ffn_keep_ratio=0.75, ridge_mu=1e-2,
                        vocab_head_size=16, vocab_tail_rank=4, jacobi_sweeps=4,
                        fit_terminal_rms_gain=True, q_chunk=4, k_chunk=5,
                    )
                    _ = _run_full_schedule_pure_device_v80(
                        w_fake, prof_f, sem_f, ids_f,
                        cfg=cfg_f, f_tile=8, e_tile=2, c_v=c_v, microbatch_m=t_len, compute_dtype=dt, doc_ids=doc,
                    )

            if spy.violations:
                raise AssertionError(f"FakeCUDA purity violation ({dt_name}): {spy.violations[:5]}")
            per_dtype_ops[dt_name] = spy.op_count
            total_ops += spy.op_count

    return {
        "fake_cuda_purity_passed": True,
        "positive_controls_10_of_10": pos_controls,
        "per_dtype_dispatched_ops": per_dtype_ops,
        "total_dispatched_ops": total_ops,
        "full_schedules_1pass_and_2pass_audited_4dtypes": True,
        "violations": 0,
    }


def _build_synthetic_miniature_checkpoint_v80(
    ckpt_dir: Path,
    prof: ModelProfileV80,
    *,
    dtype: torch.dtype = torch.float64,
    seed: int = 8001,
    max_shard_bytes: int = 64 * KIB,
    pwritev_fn: Callable[[int, Sequence[Any], int], int] = os.pwritev,
    rms_norm_eps: float = 1e-6,
    rope_theta: float = 1_000_000.0,
    rope_scaling: Mapping[str, Any] | None = None,
    tie_word_embeddings: bool = False,
) -> dict[str, Tensor]:
    """Create a deterministic multi-shard .safetensors miniature Dense or MoE checkpoint on disk."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    d = prof.hidden_dim
    q_dim = prof.num_heads * prof.head_dim
    kv_dim = prof.num_kv_heads * prof.head_dim
    scale = 1.0 / math.sqrt(float(d))

    def _r(shape: tuple[int, ...], s: float = scale) -> Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float64) * s).to(dtype)

    tensors: dict[str, Tensor] = {"model.embed_tokens.weight": _r((prof.vocab_size, d), 0.35)}
    for l_i in range(prof.num_layers):
        pfx = f"model.layers.{l_i}"
        tensors[f"{pfx}.input_layernorm.weight"] = torch.ones((d,), dtype=dtype)
        tensors[f"{pfx}.self_attn.q_proj.weight"] = _r((q_dim, d))
        tensors[f"{pfx}.self_attn.q_proj.bias"] = _r((q_dim,), 0.02)
        tensors[f"{pfx}.self_attn.k_proj.weight"] = _r((kv_dim, d))
        tensors[f"{pfx}.self_attn.k_proj.bias"] = _r((kv_dim,), 0.02)
        tensors[f"{pfx}.self_attn.v_proj.weight"] = _r((kv_dim, d))
        tensors[f"{pfx}.self_attn.v_proj.bias"] = _r((kv_dim,), 0.02)
        tensors[f"{pfx}.self_attn.o_proj.weight"] = _r((d, q_dim))
        tensors[f"{pfx}.post_attention_layernorm.weight"] = torch.ones((d,), dtype=dtype)
        if prof.num_experts > 0:
            tensors[f"{pfx}.mlp.router.weight"] = _r((prof.num_experts, d), 0.25)
            tensors[f"{pfx}.mlp.experts.gate_proj.weight"] = _r((prof.num_experts, prof.expert_ffn_dim, d))
            tensors[f"{pfx}.mlp.experts.up_proj.weight"] = _r((prof.num_experts, prof.expert_ffn_dim, d))
            tensors[f"{pfx}.mlp.experts.down_proj.weight"] = _r((prof.num_experts, d, prof.expert_ffn_dim))
        else:
            layer_mult = 0.5 + 0.5 * float(l_i + 1)
            tensors[f"{pfx}.mlp.gate_proj.weight"] = _r((prof.ffn_dim, d), scale * layer_mult)
            tensors[f"{pfx}.mlp.up_proj.weight"] = _r((prof.ffn_dim, d), scale)
            tensors[f"{pfx}.mlp.down_proj.weight"] = _r((d, prof.ffn_dim), scale * layer_mult)

    tensors["model.norm.weight"] = torch.ones((d,), dtype=dtype)
    if not tie_word_embeddings:
        tensors["lm_head.weight"] = _r((prof.vocab_size, d), 0.25)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg_json: dict[str, Any] = {
        "model_type": "qwen2",
        "num_hidden_layers": prof.num_layers,
        "hidden_size": prof.hidden_dim,
        "intermediate_size": prof.ffn_dim,
        "vocab_size": prof.vocab_size,
        "num_attention_heads": prof.num_heads,
        "num_key_value_heads": prof.num_kv_heads,
        "head_dim": prof.head_dim,
        "num_experts": prof.num_experts,
        "num_experts_per_tok": prof.moe_topk,
        "moe_intermediate_size": prof.expert_ffn_dim,
        "rms_norm_eps": rms_norm_eps,
        "rope_theta": rope_theta,
        "tie_word_embeddings": tie_word_embeddings,
        "attention_bias": True,
    }
    if rope_scaling is not None:
        cfg_json["rope_scaling"] = dict(rope_scaling)
    (ckpt_dir / "config.json").write_text(
        json.dumps(cfg_json, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_checkpoint_safetensors_v80(
        ckpt_dir, tensors, max_shard_bytes=max_shard_bytes, pwritev_fn=pwritev_fn
    )
    return tensors


def _read_all_tensors_via_lazy_reader(ckpt_dir: Path) -> dict[str, Tensor]:
    """Helper used ONLY in synthetic equivalence test to inspect compiled output tensors."""
    out: dict[str, Tensor] = {}
    with LazySafetensorsReaderV80(ckpt_dir) as r:
        max_b = max((m.nbytes for m in r.entries.values()), default=64)
        buf = torch.empty((max(64, max_b),), dtype=torch.uint8)
        for name in r.entries:
            out[name] = r.read_tensor_into_buffer(name, buf, allow_cache=False).clone()
    return out


def _test_delayed_dma_stream_safety_v80() -> bool:
    """Reproduce Astra B02 delayed-DMA simulation (11 -> 22) proving host/GPU slot safety!"""
    for slots in (1, 2):
        # Simulate async H2D stream with explicit host-sync check on acquire_host_in_slot
        streamer = DoubleBufferedGPUStreamerV80(128, torch.device("cpu"), slots=slots)
        observed_dma: list[int] = []
        pending_dma: dict[int, tuple[Tensor, Tensor]] = {}

        class _FakeEvent:
            def __init__(self) -> None:
                self.recorded = 0
                self.synced = 0

            def record(self, _stream: Any = None) -> None:
                self.recorded += 1

            def synchronize(self) -> None:
                self.synced += 1
                # Flush any pending delayed DMA tied to this host slot when host synchronizes!
                for k in list(pending_dma.keys()):
                    src_h, dst_g = pending_dma.pop(k)
                    dst_g.copy_(src_h)
                    observed_dma.append(int(dst_g[0].item()))

        class _FakeStream:
            def __init__(self) -> None:
                self.waited_streams: int = 0

            def __enter__(self) -> _FakeStream:
                return self

            def __exit__(self, *a: Any) -> None:
                pass

            def wait_event(self, ev: Any) -> None:
                assert ev.recorded > 0, "Waited on an unrecorded CUDA event (B02)!"

            def wait_stream(self, _other: Any) -> None:
                self.waited_streams += 1

        caller_stream = _FakeStream()
        streamer._use_real_cuda_streams = True
        streamer.stream_h2d = _FakeStream()
        streamer.stream_compute = _FakeStream()
        streamer.stream_d2h = _FakeStream()
        streamer.ev_h2d_done = [_FakeEvent() for _ in range(slots)]
        streamer.ev_compute_in_done = [_FakeEvent() for _ in range(slots)]
        streamer.ev_compute_out_done = [_FakeEvent() for _ in range(slots)]
        streamer.ev_d2h_done = [_FakeEvent() for _ in range(slots)]

        orig_stream_ctx = torch.cuda.stream
        orig_cur_stream = torch.cuda.current_stream
        torch.cuda.stream = lambda s: s  # type: ignore[assignment]
        torch.cuda.current_stream = lambda _d=None: caller_stream  # type: ignore[assignment]
        try:
            # Transfer 1 (payload 11) -> slot 0, then Transfer 2 (payload 22) -> slot 0!
            hb0 = streamer.acquire_host_in_slot(0)
            hb0[:16].fill_(11)
            # Defer actual copy into pending_dma until ev_h2d_done[0].synchronize() runs
            pending_dma[0] = (hb0[:16], streamer.gpu_in[0][:16])
            with streamer.use_input_slot(0, hb0[:16]):
                pass
            assert streamer.ev_compute_in_done[0].recorded == 1
            assert streamer.stream_compute.waited_streams >= 1, "compute_context did not join caller stream on entry (B02)!"

            # Now acquire same slot 0 for payload 22: MUST synchronize ev_h2d_done[0] BEFORE overwrite!
            hb0_next = streamer.acquire_host_in_slot(0)
            assert streamer.ev_h2d_done[0].synced == 1, "acquire_host_in_slot did not wait on ev_h2d_done!"
            hb0_next[:16].fill_(22)
            pending_dma[0] = (hb0_next[:16], streamer.gpu_in[0][:16])
            with streamer.use_input_slot(0, hb0_next[:16]):
                pass
            streamer.ev_h2d_done[0].synchronize()
            assert observed_dma == [11, 22], f"Delayed DMA race observed {observed_dma} != [11, 22]"
        finally:
            torch.cuda.stream = orig_stream_ctx  # type: ignore[assignment]
            torch.cuda.current_stream = orig_cur_stream  # type: ignore[assignment]
    return True


def run_self_test_v80(device: torch.device | None = None) -> dict[str, Any]:
    """Explicitly labeled synthetic verification suite covering ALL OOC01-OOC65 & B01-B19 regressions."""
    t0 = time.perf_counter()
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    results: dict[str, Any] = {
        "mode": "synthetic_self_test",
        "schema_version": SCHEMA_VERSION_V80,
        "device": str(dev),
    }

    # --- TEST 1: Exact Lean OOC01-OOC65 Theorem & 6-Model L4 Hardware Ledger Parity ---
    ledger = canonical_six_model_l4_ledger_v80()
    expected_ledger = {
        "Qwen2.5-14B": (125_865_984, 9_630_269_440, 587_350_016, 29_540_067_328),
        "Qwen2.5-32B": (125_865_984, 9_630_269_440, 587_350_016, 75_808_280_576),
        "Qwen2.5-72B": (302_043_136, 14_361_509_888, 1_342_390_272, 236_332_630_016),
        "NemoChonk-Nano-95B": (123_412_480, 8_144_060_416, 644_644_864, 325_579_826_044),
        "Qwen3.8-Flash-Next-180B": (115_920_896, 7_870_824_448, 631_455_744, 664_796_806_592),
        "DeepSeek-v4.1-748B": (134_217_728, 9_663_676_416, 620_756_992, 2_936_786_182_144),
    }
    for e in ledger:
        exp_p, exp_v, exp_pin, exp_rd = expected_ledger[e.model_name]
        assert e.slot_p_bytes == exp_p and e.peak_gpu_bytes == exp_v
        assert e.pinned_ram_bytes == exp_pin and e.two_pass_ssd_reads_bytes == exp_rd
        assert e.fits_l4_vram and e.fits_colab_ram

    assert cache_aware_reads(10, 1, 4) == 16 < 20
    # Verify B05 sequential_mru cache achieves exact 16 B on [3, 3, 4], C=4 AND exact 10 B on [2, 3, 3], C=6!
    c_seq = HostWeightCacheV80(4, policy="sequential_mru")
    seq_reads = 0
    for pass_i in range(2):
        for kname, payload in (("a", bytearray(b"123")), ("b", bytearray(b"456")), ("c", bytearray(b"7890"))):
            if c_seq.get((kname,)) is None:
                seq_reads += len(payload)
                c_seq.put_from_view((kname,), memoryview(payload))
        if pass_i == 0:
            c_seq.freeze()
    assert seq_reads == 16, f"Sequential cache read {seq_reads} != optimal 16 (B05)"

    c_seq2 = HostWeightCacheV80(6, policy="sequential_mru")
    seq_reads2 = 0
    for pass_i in range(2):
        for kname, payload in (("a", bytearray(b"12")), ("b", bytearray(b"345")), ("c", bytearray(b"678"))):
            if c_seq2.get((kname,)) is None:
                seq_reads2 += len(payload)
                c_seq2.put_from_view((kname,), memoryview(payload))
        if pass_i == 0:
            c_seq2.freeze()
    assert seq_reads2 == 10 and c_seq2.used_bytes == 6, f"Sequential cache [2,3,3] C=6 read {seq_reads2} != 10 (B05)"

    assert three_machine_schedule_exact([(1, 10, 10), (1, 1, 1)])[2] == 22 > 13
    assert verify_double_buffered_non_overlap_ooc46(3, 5, 4, 12)
    assert dense_fisher_bytes(4096, 5120, 8) == 3_518_437_208_883_200
    assert spill_beats_re_stream(10, 100, 3, 1000) is True
    assert spill_beats_re_stream(10, 200, 3, 1000) is False
    assert zero_stall_full_duplex_ok(100, 50, 200, 10, 10, 15) is True
    assert zero_stall_shared_bus_ok(100, 50, 200, 10, 15) is False

    # OOC07/OOC49 DP adversary + B18 huge-cost / NaN DP fail-closed checks
    w_false, _, ok_f = solve_global_ffn_dp_device_v80(
        torch.tensor([[4.0, 0.0], [1.0, 0.0]], dtype=torch.float64, device=dev), [1, 2], 3, return_ok=True
    )
    w_true, _, ok_t = solve_global_ffn_dp_device_v80(
        torch.tensor([[4.0, 0.0], [9.0, 0.0]], dtype=torch.float64, device=dev), [1, 2], 3, return_ok=True
    )
    assert bool(ok_f.item()) and bool(ok_t.item()) and int(w_false[0].item()) == 2 and int(w_true[0].item()) == 1
    w_huge, c_huge, ok_huge = solve_global_ffn_dp_device_v80(
        torch.tensor([[2e300, 1.1e300]], dtype=torch.float64, device=dev), [1, 2], 2, return_ok=True
    )
    assert bool(ok_huge.item()) and int(w_huge[0].item()) == 2 and abs(float(c_huge.item()) - 1.1e300) < 1e290
    _, _, ok_nan_dp = solve_global_ffn_dp_device_v80(
        torch.tensor([[float("nan"), 1.0]], dtype=torch.float64, device=dev), [1, 2], 2, return_ok=True
    )
    assert not bool(ok_nan_dp.item())

    # Delayed-DMA CUDA stream safety test (B02)
    assert _test_delayed_dma_stream_safety_v80()

    # 5-machine scorer parity + NaN/negative stage rejection (B18)
    test_tiles_5 = [(1.0, 2.0, 5.0, 1.5, 2.5), (3.0, 1.0, 2.0, 4.0, 1.0), (0.5, 3.0, 1.0, 0.5, 3.0)]
    st_dev = torch.tensor([test_tiles_5], dtype=torch.float64, device=dev)
    for sl in (1, 2):
        ref_mk = five_machine_schedule_exact(test_tiles_5, slots=sl)
        dev_mk, ok_5 = score_five_machine_pipeline_device_v80(st_dev, slots=sl, return_ok=True)
        assert bool(ok_5.item()) and abs(ref_mk - float(dev_mk[0].item())) < 1e-12
    _, ok_bad_5 = score_five_machine_pipeline_device_v80(
        torch.tensor([[[1.0, -1.0, 1.0, 1.0, 1.0]]], dtype=torch.float64, device=dev), slots=2, return_ok=True
    )
    assert not bool(ok_bad_5.item())

    results["1_lean_ooc01_ooc65_and_stream_safety"] = {
        "six_model_l4_ledger_exact": True,
        "b05_sequential_mru_exact_16b": True,
        "b02_delayed_dma_race_free": True,
        "b18_dp_inf_sentinel_and_nan_fail_closed": True,
        "models": [asdict(e) for e in ledger],
    }

    # --- TEST 2: Lazy Safetensors I/O, HF Hub Blob Symlink, Interval Coverage, 0-D Scalar (B14/B16/B17) ---
    def _chunked_preadv(fd: int, iovs: Sequence[Any], offset: int) -> int:
        first = iovs[0]
        data = os.pread(fd, min(13, len(first)), offset)
        if not data:
            return 0
        first[: len(data)] = data
        return len(data)

    def _chunked_pwritev(fd: int, iovs: Sequence[Any], offset: int) -> int:
        first = iovs[0]
        return os.pwrite(fd, bytes(first[: min(17, len(first))]), offset)

    with tempfile.TemporaryDirectory(prefix="chord_ooc_io_") as td:
        td_p = Path(td)
        io_tensors: dict[str, Tensor] = {"scalar_f32": torch.tensor(3.5, dtype=torch.float32)}
        for dt_name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32), ("fp64", torch.float64)):
            io_tensors[f"t1d_{dt_name}"] = torch.arange(19, dtype=torch.float64).to(dt)
            io_tensors[f"t2d_{dt_name}"] = torch.arange(11 * 13, dtype=torch.float64).view(11, 13).to(dt)
            io_tensors[f"t3d_{dt_name}"] = torch.arange(5 * 3 * 7, dtype=torch.float64).view(5, 3, 7).to(dt)
        write_checkpoint_safetensors_v80(td_p / "shards", io_tensors, max_shard_bytes=1024, pwritev_fn=_chunked_pwritev)
        with LazySafetensorsReaderV80(td_p / "shards", host_cache_bytes=0, preadv_fn=_chunked_preadv) as r:
            buf = torch.empty((8192,), dtype=torch.uint8)
            assert torch.equal(r.read_tensor_into_buffer("scalar_f32", buf).clone(), io_tensors["scalar_f32"])
            for dt_name in ("bf16", "fp16", "fp32", "fp64"):
                assert torch.equal(r.read_slice_1d_into_buffer(f"t1d_{dt_name}", 3, 11, buf).clone(), io_tensors[f"t1d_{dt_name}"][3:14])
                assert torch.equal(r.read_slice_2d_into_buffer(f"t2d_{dt_name}", 2, 7, 4, 6, buf).clone(), io_tensors[f"t2d_{dt_name}"][2:9, 4:10])
                assert torch.equal(r.read_slice_3d_first_dim_into_buffer(f"t3d_{dt_name}", 1, 3, buf).clone(), io_tensors[f"t3d_{dt_name}"][1:4])

        # B14: Verify official HF Hub cache snapshots/<rev>/ -> ../../blobs/<sha> symlink is ACCEPTED!
        hub_root = td_p / "models--demo"
        blobs_dir = hub_root / "blobs"
        snap_dir = hub_root / "snapshots" / "rev123"
        blobs_dir.mkdir(parents=True)
        snap_dir.mkdir(parents=True)
        write_checkpoint_safetensors_v80(td_p / "blob_src", {"w": torch.ones((4, 4), dtype=torch.float32)})
        blob_file = blobs_dir / "deadbeef"
        shutil.copy2(td_p / "blob_src" / "model.safetensors", blob_file)
        os.symlink(os.path.relpath(blob_file, snap_dir), snap_dir / "model-00001-of-00001.safetensors")
        (snap_dir / "model.safetensors.index.json").write_text(
            '{"weight_map":{"w":"model-00001-of-00001.safetensors"}}', encoding="utf-8"
        )
        with LazySafetensorsReaderV80(snap_dir) as r_hub:
            assert r_hub.has_tensor("w")

        # B16: Overlapping duplicate write at offset 0 MUST be rejected!
        w_ovl = StreamingSafetensorsWriterV80(td_p / "ovl_w")
        w_ovl.prepare_planned_shards([("u", torch.uint8, (8,))])
        st_4 = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
        w_ovl.write_tensor_bytes_from_staging("u", st_4, 4, byte_offset_in_tensor=0)
        ovl_rejected = False
        try:
            w_ovl.write_tensor_bytes_from_staging("u", st_4, 4, byte_offset_in_tensor=0)
        except ValueError:
            ovl_rejected = True
        w_ovl.close_abort()
        assert ovl_rejected, "B16 duplicate offset-0 write was NOT rejected!"

        # B17: Empty spill staging buffer rejected & disk cap enforced BEFORE writing!
        sp_test = _ActivationSpillStoreV80(td_p)
        empty_sp_rejected = False
        try:
            sp_test.spill("k", torch.ones((2, 2)), torch.empty((0,), dtype=torch.uint8))
        except ValueError:
            empty_sp_rejected = True
        sp_test.close()
        assert empty_sp_rejected and not sp_test.spill_path.exists()

    results["2_lazy_safetensors_io_b14_b16_b17"] = {
        "short_io_4dtypes_and_0d_scalar_passed": True,
        "hf_hub_blob_symlink_accepted": True,
        "b16_overlapping_write_rejected": True,
        "b17_empty_spill_rejected_and_cleaned": True,
    }

    # --- TEST 3: All B06, B07, B08, B09, B11, B12 Numerical Adversaries! ---
    # B06: Exact singular 3x3, nonsymmetric, AND scaled 2^-125 nonsymmetric rejected!
    u_sing = 1_000_006.0
    h_b06 = torch.tensor([[u_sing, u_sing, 0.0], [u_sing, u_sing + 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=torch.float64, device=dev)
    _, ok_b06_sing = _device_spd_cholesky_solve_f64(h_b06, torch.eye(3, dtype=torch.float64, device=dev))
    assert not bool(ok_b06_sing.item()), "B06 exact singular 3x3 was falsely certified!"
    _, ok_b06_asym = _device_spd_cholesky_solve_f64(
        torch.tensor([[2.0, 4.0], [-4.0, 2.0]], dtype=torch.float64, device=dev),
        torch.eye(2, dtype=torch.float64, device=dev),
    )
    assert not bool(ok_b06_asym.item()), "B06 nonsymmetric matrix was falsely certified!"
    k_small = 2.0 ** -125
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        _, ok_b06_tiny = _device_spd_cholesky_solve_f64(
            torch.tensor([[2.0 * k_small, 4.0 * k_small], [-4.0 * k_small, 2.0 * k_small]], dtype=dt, device=dev),
            torch.tensor([[k_small], [0.0]], dtype=dt, device=dev),
        )
        assert not bool(ok_b06_tiny.item()), f"B06 2^-125 nonsymmetric passed in {dt}!"
    a_big = 2.0 ** 520
    _, ok_b06_big = _device_spd_cholesky_solve_f64(
        torch.tensor([[2.0 * a_big, 4.0 * a_big], [-4.0 * a_big, 2.0 * a_big]], dtype=torch.float64, device=dev),
        torch.tensor([[2.0 * a_big], [0.0]], dtype=torch.float64, device=dev),
    )
    assert not bool(ok_b06_big.item()), "B06 2^520 overflow nonsymmetric falsely certified!"
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        _, ok_r1 = _device_spd_cholesky_solve_f64(
            torch.tensor([[2.0, 256.0], [256.0, 32768.0]], dtype=dt, device=dev),
            torch.tensor([[1.0], [128.0]], dtype=dt, device=dev),
        )
        assert not bool(ok_r1.item())

    # B07: Singular Block-Schur (scalar + b=8192 ill-conditioned coupled nullspace) rejected!
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        two = torch.tensor([[2.0]], dtype=dt, device=dev)
        _, _, ok_b07 = block_schur_solve_v80(
            two, two, two, torch.tensor([[1.0]], dtype=dt, device=dev), torch.tensor([[0.0]], dtype=dt, device=dev)
        )
        assert not bool(ok_b07.item()), f"B07 singular Schur falsely certified in {dt}!"
    b_sch = 8192.0
    _, _, ok_b07_big = block_schur_solve_v80(
        torch.tensor([[2.0, 2.0 * b_sch], [2.0 * b_sch, 2.0 * (b_sch * b_sch + 1.0)]], dtype=torch.float64, device=dev),
        torch.tensor([[0.0], [2.0]], dtype=torch.float64, device=dev),
        torch.tensor([[2.0]], dtype=torch.float64, device=dev),
        torch.tensor([[2.0], [2.0 * b_sch]], dtype=torch.float64, device=dev),
        torch.tensor([[0.0]], dtype=torch.float64, device=dev),
    )
    assert not bool(ok_b07_big.item()), "B07 b=8192 singular coupled witness falsely certified!"
    d_r1 = 2.0 ** -20
    _, _, ok_b07_r1 = block_schur_solve_v80(
        torch.tensor([[2.0]], dtype=torch.float64, device=dev),
        torch.tensor([[2.0, 4.0]], dtype=torch.float64, device=dev),
        torch.tensor([[2.0 + d_r1, 4.0 + d_r1], [4.0 + d_r1, 8.0 + d_r1]], dtype=torch.float64, device=dev),
        torch.tensor([[2.0]], dtype=torch.float64, device=dev),
        torch.tensor([[2.0], [4.0]], dtype=torch.float64, device=dev),
    )
    assert not bool(ok_b07_r1.item()), "B07 rank-1 Schur witness falsely certified!"

    # B08: Woodbury cancellation (A=[[32768,0]], A=[[1,0],[1,0]] mu=1e-8, mu=1e-310) & NaN down_proj fail closed!
    b08_out = tiled_dual_ridge_and_woodbury_obs_v80(
        [torch.tensor([[32768.0, 0.0]], dtype=torch.float64, device=dev)],
        torch.tensor([[1.0]], dtype=torch.float64, device=dev),
        ridge_mu=1e-8,
    )
    assert not bool(b08_out["ok"].item()), "B08 Woodbury cancellation falsely certified!"
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        b08_49 = tiled_dual_ridge_and_woodbury_obs_v80(
            [torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=dt, device=dev)],
            torch.tensor([[1.0], [1.0]], dtype=dt, device=dev),
            ridge_mu=1e-8,
        )
        assert not bool(b08_49["ok"].item()), f"B08 49%-error witness falsely certified in {dt}!"
    b08_310 = tiled_dual_ridge_and_woodbury_obs_v80(
        [torch.tensor([[1.0, 1.0]], dtype=torch.float64, device=dev)],
        torch.tensor([[1.0]], dtype=torch.float64, device=dev),
        ridge_mu=1e-310,
    )
    assert not bool(b08_310["ok"].item()), "B08 mu=1e-310 Inf diagonal falsely certified!"
    b08_nan = tiled_dual_ridge_and_woodbury_obs_v80(
        [torch.tensor([[1.0, 2.0]], dtype=torch.float64, device=dev)],
        torch.tensor([[1.0]], dtype=torch.float64, device=dev),
        ridge_mu=1e-2,
        w_down_tiles=[torch.tensor([[float("nan"), 1.0]], dtype=torch.float64, device=dev)],
    )
    assert not bool(b08_nan["ok"].item()), "B08 NaN down_proj falsely certified!"
    mu_huge = float(2 ** 115)
    b08_huge = tiled_dual_ridge_and_woodbury_obs_v80(
        [torch.tensor([[0.0, 0.0]], dtype=torch.float64, device=dev)],
        torch.tensor([[1.0]], dtype=torch.float64, device=dev),
        ridge_mu=mu_huge,
        w_down_tiles=[torch.tensor([[1.0, 1.0]], dtype=torch.float64, device=dev)],
    )
    assert bool(b08_huge["ok"].item()) and float((b08_huge["salience_tiles"][0] - mu_huge).abs().amax().item()) / mu_huge < 1e-14

    # B09: Reversed tiny perturbation + [0,-3,-2] permutation witness (encloses +3.968e-33, NO wrong sign!)
    z_b09 = torch.tensor([[1.0, 0.0]], dtype=torch.float64, device=dev)
    s_b09 = torch.tensor([[1.0, 1e-18]], dtype=torch.float64, device=dev)
    c_rev = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (z_b09[:, v0:v1], s_b09[:, v0:v1], z_b09[:, v0:v1]),
        num_tokens=1, vocab_size=2, chunk_v=1, device=dev,
    )
    assert bool(c_rev["ooc29_sandwich_ok"].item())
    assert float(c_rev["delta_kl"].item()) < -9.8e-38 and float(c_rev["ooc29_ub"].item()) < 0.0

    z_p9 = torch.tensor([[0.0, -3.0, -2.0]], dtype=torch.float64, device=dev)
    s_p9 = torch.tensor([[-2.0, -3.0, 0.0]], dtype=torch.float64, device=dev)
    st_p9 = torch.tensor([[-2.0, -2.9999999999999996, 0.0]], dtype=torch.float64, device=dev)
    c_p9 = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (z_p9[:, v0:v1], s_p9[:, v0:v1], st_p9[:, v0:v1]),
        num_tokens=1, vocab_size=3, chunk_v=1, device=dev,
    )
    assert bool(c_p9["ooc29_sandwich_ok"].item())
    assert float(c_p9["ooc29_lb"].item()) <= 3.9684851320852581e-33 <= float(c_p9["ooc29_ub"].item())
    z_sub = torch.tensor([[0.0, 1.0, 2.0 ** -7]], dtype=torch.float64, device=dev)
    s_sub = torch.tensor([[1.0, 2.0 ** -55, 0.0]], dtype=torch.float64, device=dev)
    st_sub = torch.tensor([[2.0, 1.0, 1.0 + 2.0 ** -52]], dtype=torch.float64, device=dev)
    c_sub = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (z_sub[:, v0:v1], s_sub[:, v0:v1], st_sub[:, v0:v1]),
        num_tokens=1, vocab_size=3, chunk_v=1, device=dev,
    )
    assert bool(c_sub["ooc29_sandwich_ok"].item())
    assert float(c_sub["ooc29_lb"].item()) <= 9.7909697588118192e-18 <= float(c_sub["ooc29_ub"].item())

    # B09: Continuous shift invariance across [0,0], [1e5,1e5], [1e6,1e6], [1e7,1e7] for teacher=[0, 1e-12]!
    z_sh = torch.tensor([[0.0, 1e-12]], dtype=torch.float64, device=dev)
    for sh in (0.0, 1e5, 1e6, 1e7):
        s_sh = torch.tensor([[sh, sh]], dtype=torch.float64, device=dev)
        r_sh = exact_vocab_tiled_kl_and_ooc29_cert_v80(
            lambda v0, v1, _s=s_sh: (z_sh[:, v0:v1], _s[:, v0:v1], None),
            num_tokens=1, vocab_size=2, chunk_v=1, device=dev,
        )
        assert bool(r_sh["ts_sandwich_ok"].item()) and abs(float(r_sh["kl_ts"].item()) - 1.25e-25) < 1e-29

    # B11: Tile-partition-independent GQA NaN propagation on Q=[1,1,1], K=[-1000,0,0], V=[NaN,1,1]!
    q_b11 = torch.ones((1, 1, 3, 1), dtype=torch.float64, device=dev)
    k_b11 = torch.tensor([[[[-1000.0], [0.0], [0.0]]]], dtype=torch.float64, device=dev)
    v_b11 = torch.tensor([[[[float("nan")], [1.0], [1.0]]]], dtype=torch.float64, device=dev)
    o_k1 = _tiled_causal_gqa_v80(q_b11, k_b11, v_b11, q_chunk=2, k_chunk=1)
    o_k2 = _tiled_causal_gqa_v80(q_b11, k_b11, v_b11, q_chunk=2, k_chunk=2)
    assert torch.isnan(o_k1).all() and torch.isnan(o_k2).all(), "B11 GQA NaN depended on k_chunk!"

    # B12: Centered Fisher variance on [1e9-1, 1e9+1] -> exact 1.0!
    f_b12 = estimate_diagonal_fisher_jvp_device_v80(
        torch.zeros((1, 1), dtype=torch.float64, device=dev),
        lambda: iter([(0, 1, torch.tensor([[1e9 - 1.0]], dtype=torch.float64, device=dev)),
                      (1, 2, torch.tensor([[1e9 + 1.0]], dtype=torch.float64, device=dev))]),
    )
    assert abs(float(f_b12[0].item()) - 1.0) < 1e-12, f"B12 Fisher cancelled to {f_b12[0].item()}"

    # B13: Unrouted MoE expert NaN isolation + partition-independent deterministic tie-breaking across E_tile=1..5!
    x_m = torch.tensor([[1.0, 0.0]], dtype=torch.float64, device=dev)
    rw_m = torch.tensor([[10.0, 0.0], [-10.0, 0.0]], dtype=torch.float64, device=dev)
    y_m_ok, _ = moe_expert_tile_forward_device_v80(
        x_m, rw_m,
        [
            (0, 1, torch.ones((1, 2, 2), dtype=torch.float64, device=dev), torch.ones((1, 2, 2), dtype=torch.float64, device=dev), torch.ones((1, 2, 2), dtype=torch.float64, device=dev)),
            (1, 2, torch.full((1, 2, 2), float("nan"), dtype=torch.float64, device=dev), torch.ones((1, 2, 2), dtype=torch.float64, device=dev), torch.ones((1, 2, 2), dtype=torch.float64, device=dev)),
        ],
        topk=1, router_tile_e=1,
    )
    assert torch.isfinite(y_m_ok).all(), "B13 unrouted MoE NaN leaked into routed token!"
    tie_outs: list[float] = []
    for et_t in range(1, 6):
        etiles_t = [
            (e0, min(5, e0 + et_t),
             torch.ones((min(5, e0 + et_t) - e0, 1, 1), dtype=torch.float64, device=dev),
             torch.ones((min(5, e0 + et_t) - e0, 1, 1), dtype=torch.float64, device=dev),
             torch.arange(e0 + 1, min(5, e0 + et_t) + 1, dtype=torch.float64, device=dev).view(-1, 1, 1))
            for e0 in range(0, 5, et_t)
        ]
        yt_tie, _ = moe_expert_tile_forward_device_v80(
            torch.ones((1, 1), dtype=torch.float64, device=dev),
            torch.zeros((5, 1), dtype=torch.float64, device=dev),
            etiles_t, topk=1, router_tile_e=et_t,
        )
        tie_outs.append(float(yt_tie.item()))
    assert all(abs(v - tie_outs[0]) < 1e-12 for v in tie_outs), f"B13 tied MoE varied by E_tile: {tie_outs}"

    # B14/B18: Unsupported HF semantics & non-bool flags fail closed!
    for bad_hf in ({"hidden_act": "gelu"}, {"use_sliding_window": True}, {"layer_types": ["sliding_attention"]}):
        rej_hf = False
        try:
            _extract_checkpoint_semantics_v80({"model_type": "qwen2", **bad_hf}, OOCTranspileConfigV80())
        except ValueError:
            rej_hf = True
        assert rej_hf
    assert _extract_checkpoint_semantics_v80({"model_type": "qwen2", "attention_bias": False}, OOCTranspileConfigV80()).attention_bias_expected is True
    for bad_b_fn in (
        lambda: discover_live_hardware_profile_v80(low_overhead_sim=1),  # type: ignore[arg-type]
        lambda: _build_real_calibration_ids_v80(Path("/tmp"), vocab_size=10, n_cal=4, seq_len=2, seed=1, allow_synthetic_cal=1),  # type: ignore[arg-type]
    ):
        rej_b = False
        try:
            bad_b_fn()
        except ValueError:
            rej_b = True
        assert rej_b

    results["3_all_b06_to_b13_adversaries"] = {
        "b06_singular_3x3_and_nonsym_rejected": True,
        "b07_singular_schur_4dtypes_rejected": True,
        "b08_woodbury_cancel_and_nan_rejected": True,
        "b09_reversed_tiny_delta_kl": float(c_rev["delta_kl"].item()),
        "b09_continuous_shift_invariance_ok": True,
        "b11_gqa_nan_tile_independent": True,
        "b12_centered_fisher_1e9_exact": float(f_b12[0].item()),
        "b13_unrouted_moe_nan_isolated": True,
    }

    # --- TEST 4: Genuine Held-Out OOC vs Monolithic Equivalence (1pass, 2pass, MoE compression, BF16->FP32 slot expansion, B03/B10/B15/B19) ---
    gen = torch.Generator(device="cpu").manual_seed(8010)
    equiv_summary: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="chord_ooc_equiv_") as td:
        td_p = Path(td)
        prof_dense = ModelProfileV80(
            num_layers=3, hidden_dim=16, ffn_dim=32, vocab_size=128,
            num_heads=4, num_kv_heads=2, head_dim=4, weight_elem_bytes=8, act_elem_bytes=8, out_elem_bytes=8,
        )
        raw_dense = _build_synthetic_miniature_checkpoint_v80(
            td_p / "dense_in", prof_dense, dtype=torch.float64, seed=8010, max_shard_bytes=32 * KIB,
            rms_norm_eps=1e-4, rope_theta=50_000.0, rope_scaling={"type": "linear", "factor": 2.0},
        )
        inp_cal = torch.randint(0, prof_dense.vocab_size, (2, 8), generator=gen, dtype=torch.long)
        inp_heldout = torch.randint(0, prof_dense.vocab_size, (2, 8), generator=gen, dtype=torch.long)
        doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 2, 2, 2]], dtype=torch.long)
        sem_dense = CheckpointSemanticsV80(
            model_type="qwen2", rms_norm_eps=1e-4, rope_theta=50_000.0, rope_linear_factor=2.0,
            tie_word_embeddings=False, attention_bias_expected=True,
        )
        tight_hw = discover_live_hardware_profile_v80(
            max_vram_bytes=4 * MIB, max_ram_bytes=4 * MIB, max_disk_bytes=100 * MIB, device=dev, low_overhead_sim=True
        )

        # (A) 1-Pass passthrough exact 1.000x physical SSD read verified from byte 0 (B05)!
        total_w_dense = sum(t.numel() * t.element_size() for t in raw_dense.values())
        cfg_1p = OOCTranspileConfigV80(
            schedule="1pass", ffn_keep_ratio=1.0, ridge_mu=1e-3, vocab_head_size=0, vocab_tail_rank=0,
            fit_terminal_rms_gain=False, q_chunk=4, k_chunk=4, max_shard_bytes=32 * KIB,
        )
        rep_1p = StreamingOOCTranspilerV80(
            td_p / "dense_in", td_p / "dense_1p_out", cfg=cfg_1p, hw=tight_hw, device=dev, compute_dtype=torch.float64
        ).run(inp_cal, doc_ids=doc_ids, cache_cap_override=0, f_tile_override=16, c_v_override=32)
        assert rep_1p["io_accounting"]["compile_bytes_read_ssd"] == total_w_dense
        equiv_summary["dense_1pass_exact_1x_physical_reads"] = True

        # (B) 2-Pass DP + Fisher + Head-Tail Vocab + Deployed-Head Newton + Spill + Genuine Held-Out OOC Forward (B12/B19)!
        cfg_2p = OOCTranspileConfigV80(
            schedule="2pass", ffn_keep_ratio=0.75, ridge_mu=1e-3, vocab_head_size=32, vocab_tail_rank=8,
            jacobi_sweeps=14, fit_terminal_rms_gain=True, force_activation_spill=True,
            q_chunk=4, k_chunk=4, max_shard_bytes=32 * KIB,
        )
        rep_2p = StreamingOOCTranspilerV80(
            td_p / "dense_in", td_p / "dense_2p_out", cfg=cfg_2p, hw=tight_hw, device=dev, compute_dtype=torch.float64
        ).run(inp_cal, doc_ids=doc_ids, cache_cap_override=total_w_dense // 2, f_tile_override=16, c_v_override=32)
        mono_2p, _, _, w_2p_mono = monolithic_incore_transpile_reference_v80(
            raw_dense, prof_dense, inp_cal, cfg=cfg_2p, device=dev, compute_dtype=torch.float64, doc_ids=doc_ids, sem=sem_dense
        )
        comp_2p_ooc = _read_all_tensors_via_lazy_reader(td_p / "dense_2p_out")
        assert rep_2p["chosen_ffn_widths"] == w_2p_mono
        max_w_diff_2p = max(float((comp_2p_ooc[k].to(dev) - mono_2p[k]).abs().amax().item()) for k in mono_2p)
        assert max_w_diff_2p < 1e-10

        # B19: Evaluate BOTH monolithic AND reloaded OOC checkpoints independently on HELD-OUT tokens!
        _, logits_tea_ho = evaluate_compiled_checkpoint_dense_fp64_v80(raw_dense, prof_dense, sem_dense, inp_heldout, device=dev, doc_ids=doc_ids)
        h_mono_ho, logits_mono_ho = evaluate_compiled_checkpoint_dense_fp64_v80(mono_2p, prof_dense, sem_dense, inp_heldout, device=dev, doc_ids=doc_ids)
        h_ooc_ho, logits_ooc_ho = evaluate_compiled_checkpoint_dense_fp64_v80(comp_2p_ooc, prof_dense, sem_dense, inp_heldout, device=dev, doc_ids=doc_ids)
        h_ho_diff = float((h_ooc_ho - h_mono_ho).abs().amax().item())
        ooc29_ho = exact_vocab_tiled_kl_and_ooc29_cert_v80(
            lambda v0, v1: (logits_tea_ho[:, v0:v1], logits_mono_ho[:, v0:v1], logits_ooc_ho[:, v0:v1]),
            num_tokens=inp_heldout.numel(), vocab_size=prof_dense.vocab_size, chunk_v=32, device=dev,
        )
        assert h_ho_diff < 1e-10 and abs(float(ooc29_ho["delta_kl"].item())) < 1e-10 and bool(ooc29_ho["ooc29_sandwich_ok"].item())
        # Verify manifest contains full provenance (B19)!
        manifest_2p = json.loads((td_p / "dense_2p_out" / "chord_manifest.json").read_text(encoding="utf-8"))
        assert "provenance" in manifest_2p and len(manifest_2p["provenance"]["evaluation_config"]["datasets"]) == 1

        equiv_summary["dense_2pass_heldout_ooc_vs_mono"] = {
            "max_weight_diff": max_w_diff_2p,
            "heldout_hidden_diff": h_ho_diff,
            "heldout_kld_diff": abs(float(ooc29_ho["delta_kl"].item())),
            "ooc29_sandwich_ok": True,
            "manifest_has_full_provenance": True,
        }

        # (C) True MoE Expert Compression (E=6, E_tile=2, keep_ratio=0.5 -> compresses 16 -> 8!) (B13)!
        prof_moe = ModelProfileV80(
            num_layers=2, hidden_dim=16, ffn_dim=16, vocab_size=64,
            num_heads=4, num_kv_heads=2, head_dim=4, num_experts=6, moe_topk=2, expert_ffn_dim=16,
            weight_elem_bytes=8, act_elem_bytes=8, out_elem_bytes=8,
        )
        raw_moe = _build_synthetic_miniature_checkpoint_v80(td_p / "moe_in", prof_moe, dtype=torch.float64, seed=8012)
        inp_moe = torch.randint(0, prof_moe.vocab_size, (2, 8), generator=gen, dtype=torch.long)
        cfg_moe = OOCTranspileConfigV80(
            schedule="2pass", ffn_keep_ratio=0.5, ridge_mu=1e-2, vocab_head_size=16, vocab_tail_rank=4,
            fit_terminal_rms_gain=True, q_chunk=4, k_chunk=4, max_shard_bytes=32 * KIB,
        )
        rep_moe = StreamingOOCTranspilerV80(
            td_p / "moe_in", td_p / "moe_out", cfg=cfg_moe, hw=tight_hw, device=dev, compute_dtype=torch.float64
        ).run(inp_moe, cache_cap_override=0, e_tile_override=2, c_v_override=16)
        comp_moe = _read_all_tensors_via_lazy_reader(td_p / "moe_out")
        assert comp_moe["model.layers.0.mlp.experts.gate_proj.weight"].shape == (6, 8, 16)
        assert rep_moe["chosen_ffn_widths"] == [8, 8]
        equiv_summary["moe_expert_compression_16_to_8"] = {"passed": True, "kl_ts": rep_moe["kld_cert"]["kl_ts"]}

        # (D) B15: BF16 checkpoint compiled in FP32/FP64 succeeds cleanly (output slot expanded)!
        prof_bf = ModelProfileV80(
            num_layers=1, hidden_dim=16, ffn_dim=32, vocab_size=64,
            num_heads=4, num_kv_heads=2, head_dim=4, weight_elem_bytes=2, act_elem_bytes=2,
        )
        _build_synthetic_miniature_checkpoint_v80(td_p / "bf16_in", prof_bf, dtype=torch.bfloat16, seed=8013)
        inp_bf = torch.randint(0, 64, (1, 8), generator=gen, dtype=torch.long)
        cfg_bf = OOCTranspileConfigV80(schedule="1pass", ffn_keep_ratio=0.75, ridge_mu=1e-2, fit_terminal_rms_gain=False, q_chunk=4, k_chunk=4)
        for exp_dt in (torch.float32, torch.float64):
            _ = StreamingOOCTranspilerV80(
                td_p / "bf16_in", td_p / f"bf16_out_{exp_dt}", cfg=cfg_bf, hw=tight_hw, device=dev, compute_dtype=exp_dt
            ).run(inp_bf)
        equiv_summary["b15_bf16_to_fp32_fp64_slot_expansion"] = True

        # (E) B03 & B10 & B17: Tight VRAM cap rejects oversized dual matrix; failed publish leaves existing output untouched!
        existing_out = td_p / "protected_out"
        existing_out.mkdir()
        sentinel_file = existing_out / "model.safetensors"
        sentinel_file.write_bytes(b"previous")
        failed_pub_caught = False
        try:
            bad_cfg = OOCTranspileConfigV80(schedule="1pass", ffn_keep_ratio=0.75, ridge_mu=1e-2, vocab_head_size=8, vocab_tail_rank=4, jacobi_sweeps=1, fit_terminal_rms_gain=False, q_chunk=4, k_chunk=4)
            StreamingOOCTranspilerV80(
                td_p / "dense_in", existing_out, cfg=bad_cfg, hw=tight_hw, device=dev, compute_dtype=torch.float64
            ).run(inp_cal, f_tile_override=16, c_v_override=32)
        except RuntimeError:
            failed_pub_caught = True
        assert failed_pub_caught and sentinel_file.read_bytes() == b"previous", "B10/B17 failed publish corrupted existing output!"

        tiny_vram_rejected = False
        try:
            tiny_hw = discover_live_hardware_profile_v80(
                max_vram_bytes=40_000, max_ram_bytes=4 * MIB, max_disk_bytes=100 * MIB, device=dev, low_overhead_sim=True
            )
            StreamingOOCTranspilerV80(
                td_p / "bf16_in", td_p / "should_fail_vram", cfg=cfg_bf, hw=tiny_hw, device=dev, compute_dtype=torch.float32
            ).run(torch.randint(0, 64, (4, 32), generator=gen, dtype=torch.long))
        except (ValueError, MemoryError):
            tiny_vram_rejected = True
        assert tiny_vram_rejected, "B03 40 KB VRAM cap failed to reject 131 KB dual matrix!"

        # (F) B01/B19 + B05 + B12 + 4-dtype held-out regression checks!
        prof_r2 = ModelProfileV80(
            num_layers=2, hidden_dim=8, ffn_dim=16, vocab_size=43,
            num_heads=2, num_kv_heads=1, head_dim=4, weight_elem_bytes=8, act_elem_bytes=8, out_elem_bytes=8,
        )
        ids_r2 = torch.arange(10, dtype=torch.long).reshape(2, 5)
        ids_r2_ho = (torch.arange(10, dtype=torch.long) * 3 + 5).remainder(43).reshape(2, 5)
        raw_r2 = _build_synthetic_miniature_checkpoint_v80(td_p / "r2_dp_in", prof_r2, dtype=torch.float64, seed=3)
        sem_r2 = CheckpointSemanticsV80("qwen2", 1e-6, 1e6, 1.0, False, True)
        cfg_r2 = OOCTranspileConfigV80(
            schedule="2pass", ffn_keep_ratio=0.5, ridge_mu=1.0,
            vocab_head_size=0, vocab_tail_rank=0, fit_terminal_rms_gain=False, q_chunk=2, k_chunk=2,
        )
        w_in_r2 = sum(t.numel() * t.element_size() for t in raw_r2.values())
        rep_r2 = StreamingOOCTranspilerV80(
            td_p / "r2_dp_in", td_p / "r2_dp_out", cfg=cfg_r2, hw=tight_hw, device=dev, compute_dtype=torch.float64
        ).run(ids_r2, cache_cap_override=w_in_r2, f_tile_override=5, c_v_override=7)
        dev_r2 = _run_full_schedule_pure_device_v80(
            raw_r2, prof_r2, sem_r2, ids_r2, cfg=cfg_r2, f_tile=5, e_tile=1, c_v=7, microbatch_m=5, compute_dtype=torch.float64
        )
        assert rep_r2["chosen_ffn_widths"] == [int(x) for x in dev_r2["chosen_widths_t"].tolist()]
        assert abs(rep_r2["kld_cert"]["kl_ts"] - float(dev_r2["kl_ts"].item())) < 1e-12
        assert rep_r2["io_accounting"]["compile_bytes_read_ssd"] == w_in_r2

        # 4-dtype (BF16/FP16/FP32/FP64) held-out OOC vs monolithic parity (Dense + Compressed Head + Newton)!
        for dt_k, dt_v in (("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32), ("fp64", torch.float64)):
            p_dt = ModelProfileV80(
                num_layers=2, hidden_dim=8, ffn_dim=18, vocab_size=43,
                num_heads=2, num_kv_heads=1, head_dim=4,
                weight_elem_bytes=dt_v.itemsize, act_elem_bytes=dt_v.itemsize, out_elem_bytes=dt_v.itemsize,
            )
            raw_dt = _build_synthetic_miniature_checkpoint_v80(td_p / f"dt_in_{dt_k}", p_dt, dtype=dt_v, seed=1126)
            cfg_dt = OOCTranspileConfigV80(
                schedule="2pass", ffn_keep_ratio=0.5, ridge_mu=1e-2,
                vocab_head_size=11, vocab_tail_rank=3, jacobi_sweeps=10,
                fit_terminal_rms_gain=True, q_chunk=2, k_chunk=2,
            )
            StreamingOOCTranspilerV80(
                td_p / f"dt_in_{dt_k}", td_p / f"dt_out_{dt_k}", cfg=cfg_dt, hw=tight_hw, device=dev, compute_dtype=dt_v
            ).run(ids_r2, f_tile_override=5, c_v_override=7)
            mono_dt, _, _, _ = monolithic_incore_transpile_reference_v80(
                raw_dt, p_dt, ids_r2, cfg=cfg_dt, device=dev, compute_dtype=dt_v, sem=sem_r2
            )
            ooc_dt = _read_all_tensors_via_lazy_reader(td_p / f"dt_out_{dt_k}")
            _, zt_dt = evaluate_compiled_checkpoint_dense_fp64_v80(raw_dt, p_dt, sem_r2, ids_r2_ho, device=dev)
            hm_dt, zm_dt = evaluate_compiled_checkpoint_dense_fp64_v80(mono_dt, p_dt, sem_r2, ids_r2_ho, device=dev)
            ho_dt, zo_dt = evaluate_compiled_checkpoint_dense_fp64_v80(ooc_dt, p_dt, sem_r2, ids_r2_ho, device=dev)
            c_dt = exact_vocab_tiled_kl_and_ooc29_cert_v80(
                lambda v0, v1, _zt=zt_dt, _zm=zm_dt, _zo=zo_dt: (_zt[:, v0:v1], _zm[:, v0:v1], _zo[:, v0:v1]),
                num_tokens=ids_r2_ho.numel(), vocab_size=43, chunk_v=7, device=dev,
            )
            assert bool(c_dt["ooc29_sandwich_ok"].item()) and float((ho_dt - hm_dt).abs().amax().item()) < 1e-10

        equiv_summary["b03_b10_b17_fail_closed_and_atomic_preservation"] = True
        equiv_summary["b01_b05_b12_b19_r2_regressions_and_4dtype_heldout"] = True

    results["4_ooc_vs_monolithic_and_guards"] = equiv_summary

    # --- TEST 5: Hardened 4-Dtype (BF16/FP16/FP32/FP64) FakeCUDA Purity Audit incl. FULL Schedules (B01/B19) ---
    results["5_fake_cuda_purity_666"] = _run_hardened_fake_cuda_purity_audit_v80()
    results["self_test_passed"] = True
    results["elapsed_seconds"] = time.perf_counter() - t0
    results["provenance"] = eval73.build_provenance_metadata(
        device=dev,
        datasets=[eval73.DatasetProvenanceV73(name="synthetic_self_test_v80", split="test", domain="synthetic_ooc", token_count=64)],
        seeds={"self_test": 8010},
        student_path_label="synthetic_self_test_ooc_v80",
        extra_dependency_files=[_THIS_FILE] + ([_LEAN_COMPANION_FILE] if _LEAN_COMPANION_FILE.is_file() else []),
    )
    eval73.assert_strict_rfc8259_json(results)
    return results


def run_smoke_v80(device: torch.device | None = None) -> dict[str, Any]:
    """Fast synthetic multi-shard 2-pass out-of-core transpilation smoke + L4 6-model ledger."""
    t0 = time.perf_counter()
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    prof = ModelProfileV80(
        num_layers=2, hidden_dim=16, ffn_dim=32, vocab_size=128,
        num_heads=4, num_kv_heads=2, head_dim=4, weight_elem_bytes=4, act_elem_bytes=4, out_elem_bytes=4,
    )
    hw = discover_live_hardware_profile_v80(
        max_vram_bytes=4 * MIB, max_ram_bytes=4 * MIB, max_disk_bytes=100 * MIB, device=dev, low_overhead_sim=True
    )
    cfg = OOCTranspileConfigV80(
        schedule="2pass", ffn_keep_ratio=0.75, ridge_mu=1e-2, vocab_head_size=32, vocab_tail_rank=8,
        jacobi_sweeps=10, fit_terminal_rms_gain=True, q_chunk=4, k_chunk=4, max_shard_bytes=32 * KIB,
    )
    gen = torch.Generator(device="cpu").manual_seed(8080)
    inp = torch.randint(0, prof.vocab_size, (2, 8), generator=gen, dtype=torch.long)

    with tempfile.TemporaryDirectory(prefix="chord_ooc_smoke_") as td:
        td_p = Path(td)
        _build_synthetic_miniature_checkpoint_v80(td_p / "in", prof, dtype=torch.float32, seed=8080, max_shard_bytes=32 * KIB)
        rep = StreamingOOCTranspilerV80(
            td_p / "in", td_p / "out", cfg=cfg, hw=hw, device=dev, compute_dtype=torch.float32
        ).run(
            inp, f_tile_override=16, c_v_override=32,
            calibration_source="synthetic_smoke_uniform_seed_8080", mode_label="synthetic_smoke",
        )

    out = {
        "mode": "synthetic_smoke",
        "smoke_passed": bool(rep["obs_all_ok"] and rep["eig_ok"] and rep["kld_cert"]["ts_sandwich_ok"]),
        "schema_version": SCHEMA_VERSION_V80,
        "transpile_report": rep,
        "l4_six_model_ledger": [asdict(e) for e in canonical_six_model_l4_ledger_v80()],
        "elapsed_seconds": time.perf_counter() - t0,
        "provenance": eval73.build_provenance_metadata(
            device=dev,
            datasets=[eval73.DatasetProvenanceV73(name="synthetic_smoke_v80", split="calibration", domain="synthetic_ooc", token_count=16)],
            seeds={"smoke": 8080},
            student_path_label="synthetic_smoke_ooc_v80",
            extra_dependency_files=[_THIS_FILE] + ([_LEAN_COMPANION_FILE] if _LEAN_COMPANION_FILE.is_file() else []),
        ),
    }
    eval73.assert_strict_rfc8259_json(out)
    return out


def _build_real_calibration_ids_v80(
    ckpt_dir: Path,
    *,
    vocab_size: int,
    n_cal: int,
    seq_len: int,
    seed: int,
    cal_tokens_file: str | None = None,
    allow_synthetic_cal: bool = False,
) -> tuple[Tensor, str]:
    """Fail-closed calibration token loader (strict int & bool check, no silent wrap/fallback on broken tokenizer, B18)."""
    allow_syn = _validate_bool(allow_synthetic_cal, "allow_synthetic_cal")
    n_c = _validate_int(n_cal, "n_cal", min_val=1)
    s_len = _validate_int(seq_len, "seq_len", min_val=1)
    bsz = max(1, (n_c + s_len - 1) // s_len)
    need = bsz * s_len

    if cal_tokens_file is not None:
        p = Path(cal_tokens_file)
        if not p.is_file():
            raise FileNotFoundError(f"--cal-tokens-file not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite)
        if not isinstance(data, list) or len(data) < need:
            raise ValueError(f"--cal-tokens-file must contain JSON list of >= {need} int token IDs")
        ids: list[int] = []
        for idx, v in enumerate(data[:need]):
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"--cal-tokens-file[{idx}] must be int (not bool/float/str), got {v!r}")
            if v < 0 or v >= vocab_size:
                raise ValueError(f"--cal-tokens-file[{idx}]={v} out of range [0, {vocab_size})")
            ids.append(v)
        return torch.tensor(ids, dtype=torch.long).view(bsz, s_len), f"file:{p}"

    has_tokenizer_files = any(
        (ckpt_dir / fn).is_file()
        for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "tokenizer.model")
    )
    if has_tokenizer_files:
        # Fail closed if tokenizer files exist and tokenizer fails or emits OOB IDs (B18)!
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
        passages = [
            "In numerical linear algebra, the Woodbury matrix identity expresses the inverse of a low-rank update in terms of the original inverse, enabling exact out-of-core optimal brain surgeon pruning without forming an f-by-f Hessian matrix.\n",
            "def solve_schur_complement(p_mat, q_mat, d_mat, rhs):\n    return d_mat - q_mat.T @ p_mat.inverse() @ q_mat\n",
            "A three-stage double-buffered GPU pipeline overlaps host-to-device DMA transfers, tensor-core matrix multiplication, and device-to-host writeback across independent input and output weight arenas.\n",
        ]
        buf: list[int] = []
        rep_i = 0
        while len(buf) < need:
            text = f"Passage {rep_i}: " + passages[rep_i % len(passages)]
            encoded = tok.encode(text, add_special_tokens=False)
            if not encoded:
                raise ValueError("Tokenizer returned empty token sequence for non-empty calibration passage")
            for t in encoded:
                if isinstance(t, bool) or not isinstance(t, int) or t < 0 or t >= vocab_size:
                    raise ValueError(f"Tokenizer produced out-of-range token ID {t!r} for vocab_size={vocab_size} (B18)")
                buf.append(t)
            rep_i += 1
        return torch.tensor(buf[:need], dtype=torch.long).view(bsz, s_len), "hf_local_tokenizer_passages"

    if not allow_syn:
        raise FileNotFoundError(
            f"No tokenizer files found in {ckpt_dir} and no --cal-tokens-file provided "
            f"(pass --allow-synthetic-cal to permit deterministic synthetic token IDs)"
        )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randint(0, vocab_size, (bsz, s_len), generator=gen, dtype=torch.long),
        f"synthetic_uniform_seed_{seed}",
    )


def run_hf_model_ooc_v80(args: argparse.Namespace) -> dict[str, Any]:
    """Production --hf-model driver: streams real safetensors shards without loading full model."""
    dev = (
        torch.device(args.device)
        if args.device
        else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    )
    ckpt_dir = resolve_hf_checkpoint_dir_v80(args.hf_model)
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (Path.cwd() / "chord_v80_ooc_compiled")

    with LazySafetensorsReaderV80(ckpt_dir) as r_probe:
        total_w = r_probe.total_weight_bytes
        emb_m = r_probe.meta("model.embed_tokens.weight")
        compute_dtype = _select_compute_dtype(args.dtype, dev)
        prof, _ = parse_model_profile_from_config_json_v80(
            ckpt_dir / "config.json",
            total_w_in_bytes=total_w,
            weight_elem_bytes=emb_m.elem_bytes,
            out_elem_bytes=compute_dtype.itemsize,
        )

    hw = discover_live_hardware_profile_v80(
        max_vram_bytes=args.max_vram_bytes,
        max_ram_bytes=args.max_ram_bytes,
        max_disk_bytes=args.max_disk_bytes,
        device=dev,
    )
    cfg = OOCTranspileConfigV80(
        schedule=args.schedule,
        ffn_keep_ratio=args.ffn_keep_ratio,
        ridge_mu=args.ridge_mu,
        vocab_head_size=args.vocab_head_size,
        vocab_tail_rank=args.vocab_tail_rank,
        fit_terminal_rms_gain=not args.no_terminal_rms_gain,
        force_activation_spill=args.force_activation_spill,
        seed=args.seed,
    )
    cal_ids, cal_source = _build_real_calibration_ids_v80(
        ckpt_dir,
        vocab_size=prof.vocab_size,
        n_cal=args.n_cal,
        seq_len=args.seq_len,
        seed=args.seed,
        cal_tokens_file=args.cal_tokens_file,
        allow_synthetic_cal=getattr(args, "allow_synthetic_cal", False),
    )
    return StreamingOOCTranspilerV80(
        ckpt_dir, out_dir, cfg=cfg, hw=hw, device=dev, compute_dtype=compute_dtype
    ).run(
        cal_ids,
        calibration_source=cal_source,
        hf_model_label=args.hf_model,
        mode_label="hf_model_ooc_transpile",
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Chord v8.0 Optimal Out-of-Core RAM/SSD-to-GPU Streaming Transpiler"
    )
    p.add_argument("--self-test", action="store_true", help="Run synthetic OOC vs monolithic & FakeCUDA verification suite")
    p.add_argument("--smoke", action="store_true", help="Run fast synthetic multi-shard 2-pass smoke + L4 6-model ledger")
    p.add_argument("--hf-model", type=str, default=None, help="Local checkpoint directory or HF repo ID (e.g. Qwen/Qwen2.5-14B)")
    p.add_argument("--output-dir", type=str, default=None, help="Output directory for compiled Chord safetensors shards")
    p.add_argument("--schedule", type=str, choices=("1pass", "2pass"), default="2pass")
    p.add_argument("--ffn-keep-ratio", type=float, default=0.75)
    p.add_argument("--ridge-mu", type=float, default=1e-4)
    p.add_argument("--vocab-head-size", type=int, default=8192)
    p.add_argument("--vocab-tail-rank", type=int, default=0, help="0 = keep dense lm_head; >0 = Head+Tail SVD rank")
    p.add_argument("--no-terminal-rms-gain", action="store_true")
    p.add_argument("--force-activation-spill", action="store_true")
    p.add_argument("--n-cal", type=int, default=512)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--cal-tokens-file", type=str, default=None)
    p.add_argument("--allow-synthetic-cal", action="store_true", help="Explicitly permit synthetic calibration tokens when no tokenizer/file exists")
    p.add_argument("--max-vram-bytes", type=int, default=None)
    p.add_argument("--max-ram-bytes", type=int, default=None)
    p.add_argument("--max-disk-bytes", type=int, default=None)
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=8001)
    p.add_argument("--out-json", type=str, default=None, help="Write strict RFC-8259 JSON report atomically")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    modes_selected = sum(bool(x) for x in (args.self_test, args.smoke, args.hf_model is not None))
    if modes_selected == 0:
        parser.error("Specify exactly one of --self-test, --smoke, or --hf-model")
    if modes_selected > 1:
        parser.error("--self-test, --smoke, and --hf-model are mutually exclusive")

    dev = torch.device(args.device) if args.device else None
    if args.self_test:
        out = run_self_test_v80(device=dev)
    elif args.smoke:
        out = run_smoke_v80(device=dev)
    else:
        out = run_hf_model_ooc_v80(args)

    if args.out_json is not None:
        eval73.save_json_atomic(Path(args.out_json), out)
    sys.stdout.write(eval73.dump_strict_json(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
