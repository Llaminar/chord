# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Canonical OOC constants, validators, and exact Lean OOC01-OOC55 scheduling & hardware ledger."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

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
SAFETENSORS_DTYPE_INFO: dict[str, tuple[torch.dtype, int]] = {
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
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    return any(isinstance(m, FakeTensorMode) for m in _get_current_dispatch_mode_stack())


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
    """Exact BF16/configurable activation frame size: ``act_elem_bytes * N_cal * d * rails``."""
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
    """Exact Lean OOC03-OOC05/OOC44 compulsory SSD read volume: ``W + k * max(0, W - C)``."""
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
    """Exact Lean OOC10-OOC11 iff crossover: ``2 * L * A_spill + aux_spill < k * W_in + aux_replay``."""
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
    """Exact Lean OOC42 dense token-coupled terminal Fisher size: ``elem_bytes * (N_cal * d)^2``."""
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
        h2d_e = i * m + a_v
        cmp_e = i * m + a_v + b_v
        d2h_e = i * m + a_v + b_v + c_v
        if i + 1 < n_v and (h2d_e > (i + 1) * m or cmp_e > (i + 1) * m + a_v or d2h_e > (i + 1) * m + a_v + b_v):
            return False
        if i + 2 < n_v and (cmp_e > (i + 2) * m or d2h_e > (i + 2) * m + a_v):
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
    """Pure-device batched 5-machine pipeline makespan scorer (ZERO host syncs, #666 pure)."""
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
    p0 = p1 = p2 = p3 = p4 = zero_p
    h1: list[Tensor] = [zero_p for _ in range(s_cnt)]
    h2: list[Tensor] = [zero_p for _ in range(s_cnt)]
    h3: list[Tensor] = [zero_p for _ in range(s_cnt)]
    h4: list[Tensor] = [zero_p for _ in range(s_cnt)]
    for t in range(k_cnt):
        slot_idx = t % s_cnt
        d0, d1, d2, d3, d4 = (st_safe[:, t, j] for j in range(5))
        e0 = torch.maximum(p0, h1[slot_idx]) + d0
        e1 = torch.maximum(torch.maximum(e0, p1), h2[slot_idx]) + d1
        e2 = torch.maximum(torch.maximum(e1, p2), h3[slot_idx]) + d2
        e3 = torch.maximum(torch.maximum(e2, p3), h4[slot_idx]) + d3
        e4 = torch.maximum(e3, p4) + d4
        p0, p1, p2, p3, p4 = e0, e1, e2, e3, e4
        h1[slot_idx], h2[slot_idx], h3[slot_idx], h4[slot_idx] = e1, e2, e3, e4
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
