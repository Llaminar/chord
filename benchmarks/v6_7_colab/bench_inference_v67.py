# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Head-to-Head Inference Scaling Benchmark for Chord v6.7 vs Parameter-Matched Dense Transformer.

Directly benchmarks Part VII true incremental stateful inference (`inference_chord_v67.py`)
against a strong, parameter-matched Standard Dense Transformer baseline
(`RoPE + SwiGLU + SDPA/FlashAttention + pre-allocated static KV cache`) across long context
lengths (`L = 256, 1024, 2048, 4096, 8192, 16384, 32768`, handling Dense OOM gracefully on
15 GB Tesla T4 while recording exact latency & memory crossover points).

Covers all three Chord v6.7 inference regimes across both `dense` and Part V `clos3` semantic
projections and exact vs lazy certified rank-4/8 secant semantic page caches:
  1. `eager_incremental` (`backend="eager"`): exact CPU/CUDA incremental reference.
  2. `fused_megakernel` (`backend="megakernel"`): SM 7.5 fused CUDA decode & prefill megakernel.
  3. `fused_megakernel_cudagraph` (`backend="megakernel_cudagraph"`): fused megakernel wrapped in
     static-buffer `torch.cuda.CUDAGraph` replay.

Measured & audited invariants:
  - Prefill latency (`ms`, median across runs) & throughput (`tok/s`), never materializing `[B, L, V]`.
  - Per-token decode latency (`p50`, `p95`, `p99`, `mean` `ms/tok`) & throughput (`tok/s`).
  - Peak inference VRAM (`prefill_peak_vram_mb`, `overall_peak_vram_mb`) and exact KV / page cache
    byte breakdowns (`total_bytes`, `backbone_o1_bytes`, `semantic_page_cache_bytes`, `bytes/tok`),
    explicitly verifying strict `O(1)` backbone state invariance across all context lengths `L`.
  - Non-vacuous parity audit (with non-zero excited `semantic_head.fusion_out` and repeated-motif
    lexical sequences triggering real n-gram pointer hits):
      * 100% greedy token parity vs full `ChordV67.forward(full_seq)` (both teacher-forced and
        free-running autoregressive greedy rollout),
      * Max/mean absolute logit diff & `megakernel` vs `eager` parity,
      * Certified Top-1 match rate & lazy page-opening statistics for rank-4 / rank-8 secant caches.
  - Atomic per-variant/per-length JSON checkpointing with strict fingerprint-checked resume.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import gc
import hashlib
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

V67_DIR = Path(__file__).resolve().parent
REPO_ROOT = V67_DIR.parents[1]
for _d in (
    REPO_ROOT / "benchmarks" / "v6_1_colab",
    REPO_ROOT / "benchmarks" / "v6_4_colab",
    REPO_ROOT / "benchmarks" / "v6_5_colab",
    REPO_ROOT / "benchmarks" / "v6_6_colab",
    V67_DIR,
):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v62 as v62  # noqa: E402
import models_chord_v66 as v66  # noqa: E402
import models_chord_v67 as m67  # noqa: E402

SCHEMA_VERSION = "chord_v67_inference_benchmark_v1"
DEFAULT_OUT_PATH = V67_DIR / "t4_inference_evidence.json"
DEFAULT_T4_LENGTHS = (256, 1024, 2048, 4096, 8192, 16384, 32768)
DEFAULT_SMOKE_LENGTHS = (32, 64, 128)


# ---------------------------------------------------------------------------
# 1. Strict Utilities: Validation, Seeding, Device Sync, Memory, Atomic JSON
# ---------------------------------------------------------------------------

def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def _is_finite_real(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _require_pos_int(val: Any, name: str) -> int:
    if not _is_strict_int(val) or val <= 0:
        raise ValueError(f"{name} must be a positive int, got {val!r}")
    return int(val)


def _require_nonneg_int(val: Any, name: str) -> int:
    if not _is_strict_int(val) or val < 0:
        raise ValueError(f"{name} must be a non-negative int, got {val!r}")
    return int(val)


def _require_nonneg_finite(val: Any, name: str) -> float:
    if not _is_finite_real(val) or float(val) < 0.0:
        raise ValueError(f"{name} must be a finite non-negative float, got {val!r}")
    return float(val)


def seed_all(seed: int) -> None:
    s = _require_nonneg_int(seed, "seed")
    random.seed(s)
    np.random.seed(s % (2 ** 32))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_mem(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def reset_peak_mem_stats_only(device: torch.device) -> None:
    """Reset CUDA peak memory counter WITHOUT clearing allocator caches or active graphs."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def measure_unique_tensor_storage_bytes(root: Any) -> int:
    """Sum exact `untyped_storage().nbytes()` over all unique live `torch.Tensor` storages under `root`."""
    seen_objs: set[int] = set()
    seen_storages: set[tuple[str, int, int]] = set()
    total = 0
    stack: list[Any] = [root]
    while stack:
        obj = stack.pop()
        if obj is None or isinstance(obj, (bool, int, float, str, bytes, torch.dtype, torch.device)):
            continue
        oid = id(obj)
        if oid in seen_objs:
            continue
        seen_objs.add(oid)
        if isinstance(obj, torch.Tensor):
            st = obj.untyped_storage()
            key = (str(obj.device), int(st.data_ptr()), int(st.nbytes()))
            if key not in seen_storages:
                seen_storages.add(key)
                total += int(st.nbytes())
        elif isinstance(obj, dict):
            for v in obj.values():
                stack.append(v)
        elif isinstance(obj, (list, tuple, set)):
            for v in obj:
                stack.append(v)
        elif hasattr(obj, "__dict__"):
            for k, v in obj.__dict__.items():
                if not k.startswith("__"):
                    stack.append(v)
    return int(total)


def peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    return 0.0


def peak_reserved_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0))
    return 0.0


def current_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.memory_allocated(device) / (1024.0 * 1024.0))
    return 0.0


def is_cuda_oom(exc: BaseException) -> bool:
    """Detect genuine CUDA/accelerator OOM without swallowing logic or shape bugs."""
    if hasattr(torch.cuda, "OutOfMemoryError") and isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return (
            "cuda out of memory" in msg
            or "cublas_status_alloc_failed" in msg
            or "cuda error: out of memory" in msg
            or ("out of memory" in msg and "cuda" in msg)
        )
    return False


def resolve_dtype(dtype_spec: str, device: torch.device) -> torch.dtype:
    spec = str(dtype_spec).strip().lower()
    if spec == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    if spec in ("fp32", "float32"):
        return torch.float32
    if spec in ("fp16", "float16"):
        if device.type != "cuda":
            raise ValueError("dtype='fp16' requires CUDA device; use 'fp32' or 'auto' on CPU")
        return torch.float16
    if spec in ("bf16", "bfloat16"):
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("dtype='bf16' is not natively supported on this CUDA GPU (use 'fp16' on T4)")
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype {dtype_spec!r}; expected 'auto', 'fp32', 'fp16', or 'bf16'")


def dtype_name(dt: torch.dtype) -> str:
    if dt == torch.float32:
        return "fp32"
    if dt == torch.float16:
        return "fp16"
    if dt == torch.bfloat16:
        return "bf16"
    return str(dt)


def dtype_elem_bytes(dt: torch.dtype) -> int:
    return int(torch.tensor([], dtype=dt).element_size())


def percentile_ms(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("Cannot compute percentile of empty latency list")
    if any(not _is_finite_real(v) or float(v) < 0.0 for v in values):
        raise ValueError(f"Non-finite or negative latency values encountered: {values[:5]!r}")
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _sanitize_json_check(obj: Any, path: str = "$") -> None:
    """Fail-closed check ensuring every JSON leaf is finite and JSON-native."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"Non-string JSON dict key at {path}: {k!r}")
            _sanitize_json_check(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _sanitize_json_check(v, f"{path}[{i}]")
        return
    raise TypeError(f"Non-JSON-serializable type at {path}: {type(obj).__name__}")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Validate finiteness and atomically persist JSON report."""
    _sanitize_json_check(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def count_unique_params(model: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        pid = id(p)
        if pid not in seen:
            seen.add(pid)
            total += int(p.numel())
    return total


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 2. Presets, Variant Registry & Parameter-Matched Dense Transformer Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InferencePreset:
    name: str
    vocab: int
    dim: int
    depth: int
    n_heads: int
    window: int
    chunk_size: int
    semantic_k_reads: int
    semantic_d_mem: int
    semantic_page_size: int
    vis_dim: int
    lengths: tuple[int, ...]
    n_warmup: int
    n_decode: int
    prefill_runs: int
    parity_prefix_len: int
    parity_decode_steps: int
    batch_size: int = 1
    pointer_capacity: int = 2048
    notes: str = ""


INFERENCE_PRESETS: dict[str, InferencePreset] = {
    "smoke": InferencePreset(
        name="smoke",
        vocab=256,
        dim=128,
        depth=2,
        n_heads=4,
        window=16,
        chunk_size=32,
        semantic_k_reads=4,
        semantic_d_mem=32,
        semantic_page_size=16,
        vis_dim=64,
        lengths=DEFAULT_SMOKE_LENGTHS,
        n_warmup=2,
        n_decode=8,
        prefill_runs=1,
        parity_prefix_len=48,
        parity_decode_steps=8,
        batch_size=1,
        pointer_capacity=512,
        notes="Fast CPU/CUDA smoke preset verifying all parity, O(1) state, and secant invariants.",
    ),
    "t4_standard": InferencePreset(
        name="t4_standard",
        vocab=4096,
        dim=512,
        depth=8,
        n_heads=8,
        window=16,
        chunk_size=32,
        semantic_k_reads=8,
        semantic_d_mem=64,
        semantic_page_size=16,
        vis_dim=128,
        lengths=DEFAULT_T4_LENGTHS,
        n_warmup=8,
        n_decode=32,
        prefill_runs=3,
        parity_prefix_len=128,
        parity_decode_steps=16,
        batch_size=1,
        pointer_capacity=2048,
        notes="Primary Tesla T4 long-context scaling preset (7.65M dense-sem / 6.17M clos3-sem; L=256..32768).",
    ),
    "t4_nano": InferencePreset(
        name="t4_nano",
        vocab=16000,
        dim=512,
        depth=8,
        n_heads=8,
        window=16,
        chunk_size=32,
        semantic_k_reads=8,
        semantic_d_mem=64,
        semantic_page_size=16,
        vis_dim=128,
        lengths=DEFAULT_T4_LENGTHS,
        n_warmup=8,
        n_decode=32,
        prefill_runs=3,
        parity_prefix_len=128,
        parity_decode_steps=16,
        batch_size=1,
        pointer_capacity=2048,
        notes="Matches eval_lm_harness_v67 `nano_t4` scale (~13.7M dense-sem / ~12.3M clos3-sem; V=16000).",
    ),
}


@dataclass(frozen=True)
class VariantSpec:
    name: str
    family: str               # "dense" | "chord_v67"
    semantic_proj_mode: str   # "none" | "dense" | "clos3"
    backend: str              # "sdpa_kv" | "eager" | "megakernel" | "megakernel_cudagraph"
    semantic_mode: str        # "none" | "exact" | "secant_rank4" | "secant_rank8"
    pointer_mode: str         # "none" | "exact" | "bounded_o1" | "off"
    cert_top1: bool
    requires_cuda: bool
    description: str


VARIANT_SPECS: dict[str, VariantSpec] = {
    "dense_sdpa_kv": VariantSpec(
        name="dense_sdpa_kv",
        family="dense",
        semantic_proj_mode="none",
        backend="sdpa_kv",
        semantic_mode="none",
        pointer_mode="none",
        cert_top1=False,
        requires_cuda=False,
        description="Parameter-matched Standard Dense Transformer (RoPE + SwiGLU + SDPA + static KV cache).",
    ),
    "chord_dense_eager_exact": VariantSpec(
        name="chord_dense_eager_exact",
        family="chord_v67",
        semantic_proj_mode="dense",
        backend="eager",
        semantic_mode="exact",
        pointer_mode="exact",
        cert_top1=False,
        requires_cuda=False,
        description="Chord v6.7 (dense semantic proj, eager incremental, exact semantic cache, exact pointer).",
    ),
    "chord_dense_eager_secant_r4": VariantSpec(
        name="chord_dense_eager_secant_r4",
        family="chord_v67",
        semantic_proj_mode="dense",
        backend="eager",
        semantic_mode="secant_rank4",
        pointer_mode="bounded_o1",
        cert_top1=True,
        requires_cuda=False,
        description="Chord v6.7 (dense semantic proj, eager incremental, lazy rank-4 secant + Top-1 cert, O(1) pointer).",
    ),
    "chord_dense_eager_secant_r8": VariantSpec(
        name="chord_dense_eager_secant_r8",
        family="chord_v67",
        semantic_proj_mode="dense",
        backend="eager",
        semantic_mode="secant_rank8",
        pointer_mode="bounded_o1",
        cert_top1=True,
        requires_cuda=False,
        description="Chord v6.7 (dense semantic proj, eager incremental, lazy rank-8 secant + Top-1 cert, O(1) pointer).",
    ),
    "chord_dense_megakernel_exact": VariantSpec(
        name="chord_dense_megakernel_exact",
        family="chord_v67",
        semantic_proj_mode="dense",
        backend="megakernel",
        semantic_mode="exact",
        pointer_mode="exact",
        cert_top1=False,
        requires_cuda=True,
        description="Chord v6.7 (dense semantic proj, SM 7.5 fused megakernel, exact semantic cache, exact pointer).",
    ),
    "chord_dense_megakernel_cg_exact": VariantSpec(
        name="chord_dense_megakernel_cg_exact",
        family="chord_v67",
        semantic_proj_mode="dense",
        backend="megakernel_cudagraph",
        semantic_mode="exact",
        pointer_mode="exact",
        cert_top1=False,
        requires_cuda=True,
        description="Chord v6.7 (dense semantic proj, fused megakernel + CUDAGraph, exact semantic cache).",
    ),
    "chord_dense_megakernel_cg_secant_r4": VariantSpec(
        name="chord_dense_megakernel_cg_secant_r4",
        family="chord_v67",
        semantic_proj_mode="dense",
        backend="megakernel_cudagraph",
        semantic_mode="secant_rank4",
        pointer_mode="bounded_o1",
        cert_top1=True,
        requires_cuda=True,
        description="Chord v6.7 (dense semantic proj, fused megakernel + CUDAGraph, lazy rank-4 secant + Top-1 cert).",
    ),
    "chord_dense_megakernel_cg_secant_r4_summary": VariantSpec(
        name="chord_dense_megakernel_cg_secant_r4_summary",
        family="chord_v67",
        semantic_proj_mode="dense",
        backend="megakernel_cudagraph",
        semantic_mode="secant_rank4",
        pointer_mode="bounded_o1",
        cert_top1=False,
        requires_cuda=True,
        description="Chord v6.7 (dense semantic proj, fused megakernel + CUDAGraph, compact summary-only rank-4 secant, 0 raw KV).",
    ),
    "chord_dense_megakernel_cg_secant_r8": VariantSpec(
        name="chord_dense_megakernel_cg_secant_r8",
        family="chord_v67",
        semantic_proj_mode="dense",
        backend="megakernel_cudagraph",
        semantic_mode="secant_rank8",
        pointer_mode="bounded_o1",
        cert_top1=True,
        requires_cuda=True,
        description="Chord v6.7 (dense semantic proj, fused megakernel + CUDAGraph, lazy rank-8 secant + Top-1 cert).",
    ),
    "chord_clos3_eager_exact": VariantSpec(
        name="chord_clos3_eager_exact",
        family="chord_v67",
        semantic_proj_mode="clos3",
        backend="eager",
        semantic_mode="exact",
        pointer_mode="exact",
        cert_top1=False,
        requires_cuda=False,
        description="Chord v6.7 (Part V Clos-3 semantic proj, eager incremental, exact semantic cache, exact pointer).",
    ),
    "chord_clos3_eager_secant_r4": VariantSpec(
        name="chord_clos3_eager_secant_r4",
        family="chord_v67",
        semantic_proj_mode="clos3",
        backend="eager",
        semantic_mode="secant_rank4",
        pointer_mode="bounded_o1",
        cert_top1=True,
        requires_cuda=False,
        description="Chord v6.7 (Clos-3 semantic proj, eager incremental, lazy rank-4 secant + Top-1 cert, O(1) pointer).",
    ),
    "chord_clos3_eager_secant_r4_summary": VariantSpec(
        name="chord_clos3_eager_secant_r4_summary",
        family="chord_v67",
        semantic_proj_mode="clos3",
        backend="eager",
        semantic_mode="secant_rank4",
        pointer_mode="bounded_o1",
        cert_top1=False,
        requires_cuda=False,
        description="Chord v6.7 (Clos-3 semantic proj, eager incremental, compact summary-only rank-4 secant, 0 raw KV).",
    ),
    "chord_clos3_eager_backbone_o1": VariantSpec(
        name="chord_clos3_eager_backbone_o1",
        family="chord_v67",
        semantic_proj_mode="clos3",
        backend="eager",
        semantic_mode="none",
        pointer_mode="bounded_o1",
        cert_top1=False,
        requires_cuda=False,
        description="Chord v6.7 (Clos-3, eager incremental, pure O(1) backbone without semantic page cache).",
    ),
    "chord_clos3_megakernel_exact": VariantSpec(
        name="chord_clos3_megakernel_exact",
        family="chord_v67",
        semantic_proj_mode="clos3",
        backend="megakernel",
        semantic_mode="exact",
        pointer_mode="exact",
        cert_top1=False,
        requires_cuda=True,
        description="Chord v6.7 (Clos-3 semantic proj, SM 7.5 fused megakernel, exact semantic cache).",
    ),
    "chord_clos3_megakernel_cg_exact": VariantSpec(
        name="chord_clos3_megakernel_cg_exact",
        family="chord_v67",
        semantic_proj_mode="clos3",
        backend="megakernel_cudagraph",
        semantic_mode="exact",
        pointer_mode="exact",
        cert_top1=False,
        requires_cuda=True,
        description="Chord v6.7 (Clos-3 semantic proj, fused megakernel + CUDAGraph, exact semantic cache).",
    ),
    "chord_clos3_megakernel_cg_secant_r4": VariantSpec(
        name="chord_clos3_megakernel_cg_secant_r4",
        family="chord_v67",
        semantic_proj_mode="clos3",
        backend="megakernel_cudagraph",
        semantic_mode="secant_rank4",
        pointer_mode="bounded_o1",
        cert_top1=True,
        requires_cuda=True,
        description="Chord v6.7 (Clos-3 semantic proj, fused megakernel + CUDAGraph, lazy rank-4 secant + Top-1 cert).",
    ),
    "chord_clos3_megakernel_cg_secant_r4_summary": VariantSpec(
        name="chord_clos3_megakernel_cg_secant_r4_summary",
        family="chord_v67",
        semantic_proj_mode="clos3",
        backend="megakernel_cudagraph",
        semantic_mode="secant_rank4",
        pointer_mode="bounded_o1",
        cert_top1=False,
        requires_cuda=True,
        description="Chord v6.7 (Clos-3 semantic proj, fused megakernel + CUDAGraph, compact summary-only rank-4 secant, 0 raw KV).",
    ),
    "chord_clos3_megakernel_cg_secant_r8": VariantSpec(
        name="chord_clos3_megakernel_cg_secant_r8",
        family="chord_v67",
        semantic_proj_mode="clos3",
        backend="megakernel_cudagraph",
        semantic_mode="secant_rank8",
        pointer_mode="bounded_o1",
        cert_top1=True,
        requires_cuda=True,
        description="Chord v6.7 (Clos-3 semantic proj, fused megakernel + CUDAGraph, lazy rank-8 secant + Top-1 cert).",
    ),
    "chord_clos3_megakernel_cg_backbone_o1": VariantSpec(
        name="chord_clos3_megakernel_cg_backbone_o1",
        family="chord_v67",
        semantic_proj_mode="clos3",
        backend="megakernel_cudagraph",
        semantic_mode="none",
        pointer_mode="bounded_o1",
        cert_top1=False,
        requires_cuda=True,
        description="Chord v6.7 (Clos-3, fused megakernel + CUDAGraph, pure O(1) backbone without semantic cache).",
    ),
}

DEFAULT_CUDA_FULL_VARIANTS: tuple[str, ...] = (
    "dense_sdpa_kv",
    "chord_dense_eager_exact",
    "chord_dense_megakernel_exact",
    "chord_dense_megakernel_cg_exact",
    "chord_dense_megakernel_cg_secant_r4",
    "chord_dense_megakernel_cg_secant_r4_summary",
    "chord_dense_megakernel_cg_secant_r8",
    "chord_clos3_eager_exact",
    "chord_clos3_megakernel_exact",
    "chord_clos3_megakernel_cg_exact",
    "chord_clos3_megakernel_cg_secant_r4",
    "chord_clos3_megakernel_cg_secant_r4_summary",
    "chord_clos3_megakernel_cg_secant_r8",
    "chord_clos3_megakernel_cg_backbone_o1",
)

DEFAULT_CPU_VARIANTS: tuple[str, ...] = (
    "dense_sdpa_kv",
    "chord_dense_eager_exact",
    "chord_dense_eager_secant_r4",
    "chord_dense_eager_secant_r8",
    "chord_clos3_eager_exact",
    "chord_clos3_eager_secant_r4",
    "chord_clos3_eager_secant_r4_summary",
    "chord_clos3_eager_backbone_o1",
)

DEFAULT_CUDA_SMOKE_VARIANTS: tuple[str, ...] = (
    "dense_sdpa_kv",
    "chord_dense_eager_exact",
    "chord_dense_megakernel_exact",
    "chord_dense_megakernel_cg_exact",
    "chord_dense_megakernel_cg_secant_r4",
    "chord_clos3_eager_exact",
    "chord_clos3_megakernel_cg_secant_r4",
    "chord_clos3_megakernel_cg_secant_r4_summary",
    "chord_clos3_megakernel_cg_backbone_o1",
)


def dense_transformer_param_count(
    vocab: int,
    dim: int,
    depth: int,
    hidden_dim: int,
    tie_embeddings: bool = True,
) -> int:
    """Exact unique parameter count for `DenseTransformerInferenceLM`."""
    emb_mult = 1 if tie_embeddings else 2
    per_layer = 4 * dim * dim + 3 * dim * hidden_dim + 2 * dim
    return int(emb_mult * vocab * dim + dim + depth * per_layer)


def match_dense_config_to_chord(
    target_params: int,
    *,
    vocab: int,
    chord_dim: int,
    chord_depth: int,
    chord_n_heads: int,
    match_mode: str = "param_matched",
    tie_embeddings: bool = True,
) -> dict[str, Any]:
    """Build a fair Standard Dense Transformer architecture matched to `ChordV67`.

    - `match_mode="param_matched"` (default): matches `ChordV67` unique parameters within a tight
      relative tolerance while preserving layer `depth`, Tensor-Core-aligned `hidden_dim` (multiple
      of 32), and even head width `d_head` (`chord_dim // chord_n_heads`).
    - `match_mode="same_width"`: exact same `(dim, depth, n_heads)` with standard `3 * dim` SwiGLU
      width (matching `StdDenseMM`), useful as an auxiliary architectural-width comparison.
    """
    d_head = chord_dim // chord_n_heads
    if chord_dim % chord_n_heads != 0 or d_head % 2 != 0:
        raise ValueError(f"Invalid chord_dim={chord_dim} / chord_n_heads={chord_n_heads}")

    if match_mode == "same_width":
        hid = int(3 * chord_dim)
        p_dense = dense_transformer_param_count(vocab, chord_dim, chord_depth, hid, tie_embeddings)
        return {
            "match_mode": "same_width",
            "vocab": int(vocab),
            "dim": int(chord_dim),
            "depth": int(chord_depth),
            "n_heads": int(chord_n_heads),
            "d_head": int(d_head),
            "hidden_dim": hid,
            "tie_embeddings": bool(tie_embeddings),
            "target_chord_params": int(target_params),
            "dense_params": int(p_dense),
            "param_ratio_dense_over_chord": round(float(p_dense) / float(max(1, target_params)), 6),
            "rel_param_diff": round(abs(float(p_dense - target_params)) / float(max(1, target_params)), 6),
        }

    if match_mode != "param_matched":
        raise ValueError(f"Unsupported dense match_mode {match_mode!r}; expected 'param_matched' or 'same_width'")

    emb_mult = 1 if tie_embeddings else 2
    best: tuple[float, float, int, dict[str, int]] | None = None
    step_dim = max(32, d_head)
    max_dim = max(chord_dim, step_dim)
    for dim in range(step_dim, max_dim + 1, step_dim):
        if dim % d_head != 0:
            continue
        n_heads = dim // d_head
        base = emb_mult * vocab * dim + dim + chord_depth * (4 * dim * dim + 2 * dim)
        rem = target_params - base
        if rem <= 0:
            continue
        raw_h = rem / float(3 * chord_depth * dim)
        h_grid = max(32, int(round(raw_h / 32.0)) * 32)
        for delta in (-64, -32, 0, 32, 64):
            h_cand = h_grid + delta
            if h_cand < max(32, dim) or h_cand > 6 * dim:
                continue
            p = dense_transformer_param_count(vocab, dim, chord_depth, h_cand, tie_embeddings)
            rel = abs(float(p - target_params)) / float(max(1, target_params))
            # Mild tie-breaker preferring canonical SwiGLU ratio ~8/3 when param matches are comparable
            score = rel + 0.004 * abs((float(h_cand) / float(dim)) - (8.0 / 3.0))
            if best is None or score < best[0]:
                best = (score, rel, p, {"dim": dim, "depth": chord_depth, "n_heads": n_heads, "hidden_dim": h_cand})

    # Fallback: allow smaller even d_head if tiny smoke config couldn't match at full d_head
    if best is None:
        for dim in range(32, max_dim + 1, 32):
            for n_heads in (chord_n_heads, max(1, chord_n_heads // 2), 2, 1):
                if dim % (2 * n_heads) != 0:
                    continue
                base = emb_mult * vocab * dim + dim + chord_depth * (4 * dim * dim + 2 * dim)
                rem = target_params - base
                if rem <= 0:
                    continue
                h_cand = max(32, int(round((rem / float(3 * chord_depth * dim)) / 32.0)) * 32)
                p = dense_transformer_param_count(vocab, dim, chord_depth, h_cand, tie_embeddings)
                rel = abs(float(p - target_params)) / float(max(1, target_params))
                if best is None or rel < best[1]:
                    best = (rel, rel, p, {"dim": dim, "depth": chord_depth, "n_heads": n_heads, "hidden_dim": h_cand})

    if best is None:
        raise RuntimeError(f"Could not find a parameter-matched Dense Transformer for target_params={target_params}")

    _, rel, p_dense, cfg = best
    return {
        "match_mode": "param_matched",
        "vocab": int(vocab),
        "dim": int(cfg["dim"]),
        "depth": int(cfg["depth"]),
        "n_heads": int(cfg["n_heads"]),
        "d_head": int(cfg["dim"] // cfg["n_heads"]),
        "hidden_dim": int(cfg["hidden_dim"]),
        "tie_embeddings": bool(tie_embeddings),
        "target_chord_params": int(target_params),
        "dense_params": int(p_dense),
        "param_ratio_dense_over_chord": round(float(p_dense) / float(max(1, target_params)), 6),
        "rel_param_diff": round(float(rel), 6),
    }


# ---------------------------------------------------------------------------
# 3. Standard Dense Transformer Baseline (RoPE + SwiGLU + SDPA + Static KV Cache)
# ---------------------------------------------------------------------------

class DenseRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def apply_rope_offset(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_offset: int,
) -> torch.Tensor:
    """Apply rotary position embeddings to `[B, H, T, D_h]` starting at `pos_offset`."""
    t_len = int(x.size(-2))
    end = int(pos_offset) + t_len
    if pos_offset < 0 or end > int(cos.size(0)):
        raise ValueError(f"RoPE range [{pos_offset}, {end}) exceeds table size {cos.size(0)}")
    c = cos[pos_offset:end].to(dtype=x.dtype)  # [T, D_h // 2]
    s = sin[pos_offset:end].to(dtype=x.dtype)
    a = x[..., ::2]
    b = x[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)


class DenseSwiGLUFFN(nn.Module):
    """Fused gate+up SwiGLU FFN (`3 * dim * hidden_dim` parameters)."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.w_gate_up = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class DenseKVCache:
    """Pre-allocated static KV cache `[B, n_heads, max_cache_len, d_head]` per layer."""

    def __init__(
        self,
        *,
        depth: int,
        batch_size: int,
        n_heads: int,
        max_cache_len: int,
        d_head: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        self.depth = _require_pos_int(depth, "depth")
        self.batch_size = _require_pos_int(batch_size, "batch_size")
        self.n_heads = _require_pos_int(n_heads, "n_heads")
        self.max_cache_len = _require_pos_int(max_cache_len, "max_cache_len")
        self.d_head = _require_pos_int(d_head, "d_head")
        self.dtype = dtype
        self.device = device
        self.seq_len = 0
        self.k_layers: list[torch.Tensor] = [
            torch.empty((batch_size, n_heads, max_cache_len, d_head), dtype=dtype, device=device)
            for _ in range(depth)
        ]
        self.v_layers: list[torch.Tensor] = [
            torch.empty((batch_size, n_heads, max_cache_len, d_head), dtype=dtype, device=device)
            for _ in range(depth)
        ]

    def reset(self) -> None:
        self.seq_len = 0

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, pos_offset: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_len = int(k.size(2))
        end = int(pos_offset) + t_len
        if end > self.max_cache_len:
            raise ValueError(
                f"DenseKVCache overflow: requested end={end} > max_cache_len={self.max_cache_len}"
            )
        k_buf = self.k_layers[layer_idx]
        v_buf = self.v_layers[layer_idx]
        k_buf[: k.size(0), :, pos_offset:end, :].copy_(k)
        v_buf[: v.size(0), :, pos_offset:end, :].copy_(v)
        return k_buf[: k.size(0), :, :end, :], v_buf[: v.size(0), :, :end, :]

    def memory_bytes(self) -> dict[str, int]:
        alloc_bytes = measure_unique_tensor_storage_bytes((self.k_layers, self.v_layers))
        elem_b = dtype_elem_bytes(self.dtype)
        per_tok = int(2 * self.depth * self.batch_size * self.n_heads * self.d_head * elem_b)
        active_bytes = int(per_tok * self.seq_len)
        return {
            "total_bytes": active_bytes,
            "allocated_total_bytes": alloc_bytes,
            "allocated_kv_bytes": alloc_bytes,
            "active_kv_bytes": active_bytes,
            "kv_bytes_per_token": per_tok,
            "backbone_o1_bytes": 0,
            "conv_bytes": 0,
            "window_ring_bytes": 0,
            "delta_state_bytes": 0,
            "pointer_table_bytes": 0,
            "semantic_page_cache_bytes": 0,
            "frozen_secant_moment_bytes": 0,
            "raw_page_bytes": 0,
            "allocated_backbone_o1_bytes": 0,
            "allocated_pointer_table_bytes": 0,
            "allocated_semantic_bytes": 0,
        }


class DenseAttentionBlock(nn.Module):
    """Standard pre-norm Dense Transformer block (RoPE + SDPA + SwiGLU)."""

    def __init__(self, dim: int, n_heads: int, hidden_dim: int):
        super().__init__()
        if dim % (2 * n_heads) != 0:
            raise ValueError(f"dim={dim} must be divisible by 2 * n_heads={2 * n_heads}")
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.d_head = int(dim // n_heads)
        self.norm1 = DenseRMSNorm(dim)
        self.wqkv = nn.Linear(dim, 3 * dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.norm2 = DenseRMSNorm(dim)
        self.ffn = DenseSwiGLUFFN(dim, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: DenseKVCache | None = None,
        layer_idx: int = 0,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        b, t_len, d = x.shape
        h = self.norm1(x)
        q, k, v = self.wqkv(h).chunk(3, dim=-1)
        q = q.view(b, t_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, t_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, t_len, self.n_heads, self.d_head).transpose(1, 2)
        q = apply_rope_offset(q, cos, sin, pos_offset)
        k = apply_rope_offset(k, cos, sin, pos_offset)

        if kv_cache is None:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            k_ctx, v_ctx = kv_cache.update(layer_idx, k, v, pos_offset)
            if pos_offset == 0 and t_len > 1:
                attn_out = F.scaled_dot_product_attention(q, k_ctx, v_ctx, is_causal=True)
            elif t_len == 1:
                attn_out = F.scaled_dot_product_attention(q, k_ctx, v_ctx, is_causal=False)
            else:
                total_k = pos_offset + t_len
                q_pos = torch.arange(pos_offset, total_k, device=x.device).unsqueeze(1)
                k_pos = torch.arange(0, total_k, device=x.device).unsqueeze(0)
                mask = k_pos <= q_pos
                attn_out = F.scaled_dot_product_attention(q, k_ctx, v_ctx, attn_mask=mask, is_causal=False)

        x = x + self.wo(attn_out.transpose(1, 2).reshape(b, t_len, d))
        return x + self.ffn(self.norm2(x))


class DenseTransformerInferenceLM(nn.Module):
    """Parameter-matched Standard Dense Transformer LM with shared RoPE table and SDPA."""

    def __init__(
        self,
        *,
        vocab: int,
        dim: int,
        depth: int,
        n_heads: int,
        max_len: int,
        hidden_dim: int,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        self.vocab = _require_pos_int(vocab, "vocab")
        self.dim = _require_pos_int(dim, "dim")
        self.depth = _require_pos_int(depth, "depth")
        self.n_heads = _require_pos_int(n_heads, "n_heads")
        self.max_len = _require_pos_int(max_len, "max_len")
        self.hidden_dim = _require_pos_int(hidden_dim, "hidden_dim")
        self.tie_embeddings = bool(tie_embeddings)
        if self.dim % (2 * self.n_heads) != 0:
            raise ValueError(f"dim={dim} must be divisible by 2 * n_heads={2 * n_heads}")
        self.d_head = self.dim // self.n_heads

        self.emb = nn.Embedding(self.vocab, self.dim)
        self.blocks = nn.ModuleList(
            [DenseAttentionBlock(self.dim, self.n_heads, self.hidden_dim) for _ in range(self.depth)]
        )
        self.norm_f = DenseRMSNorm(self.dim)
        self.head = nn.Linear(self.dim, self.vocab, bias=False)
        if self.tie_embeddings:
            self.head.weight = self.emb.weight

        # Single shared RoPE cos/sin table across all layers (avoids depth-fold buffer bloat at 32K!)
        freq = 10000.0 ** (-torch.arange(0, self.d_head, 2, dtype=torch.float64) / float(self.d_head))
        angles = torch.outer(torch.arange(self.max_len, dtype=torch.float64), freq)
        self.register_buffer("rope_cos", angles.cos().to(torch.float32), persistent=False)
        self.register_buffer("rope_sin", angles.sin().to(torch.float32), persistent=False)

        with torch.no_grad():
            nn.init.normal_(self.emb.weight, std=0.02)
            if not self.tie_embeddings:
                nn.init.normal_(self.head.weight, std=0.02)
            out_std = 0.02 / math.sqrt(2.0 * self.depth)
            for blk in self.blocks:
                nn.init.normal_(blk.wqkv.weight, std=0.02)
                nn.init.normal_(blk.wo.weight, std=out_std)
                nn.init.normal_(blk.ffn.w_gate_up.weight, std=0.02)
                nn.init.normal_(blk.ffn.w_down.weight, std=out_std)

    def cast_weights_to(self, *, device: torch.device, dtype: torch.dtype) -> "DenseTransformerInferenceLM":
        """Move model to `device` and cast weights to `dtype` while preserving FP32 RoPE tables and tied weights."""
        self.to(device=device)
        with torch.no_grad():
            for p in self.parameters():
                p.data = p.data.to(device=device, dtype=dtype)
        self.rope_cos = self.rope_cos.to(device=device, dtype=torch.float32)
        self.rope_sin = self.rope_sin.to(device=device, dtype=torch.float32)
        if self.tie_embeddings and (self.head.weight is not self.emb.weight):
            raise AssertionError("DenseTransformerInferenceLM lost weight tying during cast_weights_to()")
        return self

    def forward(self, ids: torch.Tensor, *, last_only: bool = False) -> torch.Tensor:
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        if last_only:
            x = x[:, -1:, :]
        return self.head(self.norm_f(x))


class DenseTransformerInferenceEngine:
    """Stateful incremental engine for `DenseTransformerInferenceLM` matching `ChordV67InferenceEngine`."""

    def __init__(
        self,
        model: DenseTransformerInferenceLM,
        *,
        max_batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype | None = None,
    ):
        self.model = model
        self.model.eval()
        self.max_batch_size = _require_pos_int(max_batch_size, "max_batch_size")
        self.max_seq_len = _require_pos_int(
            model.max_len if max_seq_len is None else max_seq_len, "max_seq_len"
        )
        if self.max_seq_len > model.max_len:
            raise ValueError(f"max_seq_len={self.max_seq_len} exceeds model.max_len={model.max_len}")
        self.device = model.emb.weight.device
        self.dtype = model.emb.weight.dtype if dtype is None else dtype
        self.cache = DenseKVCache(
            depth=model.depth,
            batch_size=self.max_batch_size,
            n_heads=model.n_heads,
            max_cache_len=self.max_seq_len,
            d_head=model.d_head,
            dtype=self.dtype,
            device=self.device,
        )
        self._last_stats: dict[str, Any] = {
            "seq_len": 0,
            "backend": "sdpa_kv",
            "semantic_mode": "none",
            "pointer_mode": "none",
            "certified_top1": False,
            "pages_opened": 0,
            "pages_total": 0,
            "used_cuda_graph": False,
            "used_cuda_kernels": False,
            "cuda_graph_replays": 0,
            "pointer_hits": 0,
        }

    def reset(self) -> None:
        self.cache.reset()
        self._last_stats["seq_len"] = 0

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError(f"prefill expects 2D [B, L] tensor, got shape {tuple(input_ids.shape)}")
        b, seq_len = int(input_ids.size(0)), int(input_ids.size(1))
        if b > self.max_batch_size:
            raise ValueError(f"Batch size {b} exceeds max_batch_size={self.max_batch_size}")
        if seq_len <= 0 or seq_len > self.max_seq_len:
            raise ValueError(f"Prefill length {seq_len} out of bounds [1, {self.max_seq_len}]")
        self.reset()
        x = self.model.emb(input_ids).to(dtype=self.dtype)
        for li, blk in enumerate(self.model.blocks):
            x = blk(x, self.model.rope_cos, self.model.rope_sin, kv_cache=self.cache, layer_idx=li, pos_offset=0)
        self.cache.seq_len = seq_len
        self._last_stats["seq_len"] = seq_len
        # Compute LM head strictly on the last token to avoid allocating [B, L, V]!
        last_h = self.model.norm_f(x[:, -1, :])
        return self.model.head(last_h)

    @torch.inference_mode()
    def decode_step(self, token_id: torch.Tensor) -> torch.Tensor:
        if token_id.ndim == 1:
            ids = token_id.unsqueeze(1)
        elif token_id.ndim == 2 and token_id.size(1) == 1:
            ids = token_id
        else:
            raise ValueError(f"decode_step expects [B] or [B, 1], got shape {tuple(token_id.shape)}")
        b = int(ids.size(0))
        if b > self.max_batch_size:
            raise ValueError(f"Batch size {b} exceeds max_batch_size={self.max_batch_size}")
        pos = int(self.cache.seq_len)
        if pos >= self.max_seq_len:
            raise ValueError(f"decode_step pos={pos} reached max_seq_len={self.max_seq_len}")
        x = self.model.emb(ids).to(dtype=self.dtype)
        for li, blk in enumerate(self.model.blocks):
            x = blk(
                x,
                self.model.rope_cos,
                self.model.rope_sin,
                kv_cache=self.cache,
                layer_idx=li,
                pos_offset=pos,
            )
        self.cache.seq_len = pos + 1
        self._last_stats["seq_len"] = pos + 1
        return self.model.head(self.model.norm_f(x[:, 0, :]))

    def cache_memory_bytes(self) -> dict[str, int]:
        return self.cache.memory_bytes()

    def last_step_stats(self) -> dict[str, Any]:
        return dict(self._last_stats)


# ---------------------------------------------------------------------------
# 4. Chord v6.7 Model Builder (Non-Vacuous Semantic Excitation) & Engine Loader
# ---------------------------------------------------------------------------

def _import_chord_inference_module():
    try:
        import inference_chord_v67 as inf67  # type: ignore[import-not-found]
        return inf67
    except ImportError as exc:
        raise ImportError(
            "Chord v6.7 inference variants require `benchmarks/v6_7_colab/inference_chord_v67.py` "
            f"(defining `ChordV67InferenceEngine` and `ChordV67InferenceCache`). Error: {exc}"
        ) from exc


def excite_chord_semantic_head_nonvacuous(
    model: m67.ChordV67,
    *,
    seed: int,
    std: float = 0.0075,
    head_margin_scale: float = 3.0,
) -> dict[str, float]:
    """Deterministically calibrate `ChordV67` to realistic trained-LLM logit margins (~2–5 nats)
    and non-zero `semantic_head.fusion_out` so semantic retrieval and lazy certified Top-1 opening
    are strictly non-vacuous and never collapse to degenerate untrained ~0.005-nat ties.
    """
    with torch.no_grad():
        if head_margin_scale != 1.0:
            model.emb.weight.mul_(float(head_margin_scale))
            if not model.tie_embeddings:
                model.head.weight.mul_(float(head_margin_scale))
    sh = getattr(model, "semantic_head", None)
    if sh is None:
        return {"excited": 0.0, "fusion_out_norm": 0.0, "head_margin_scale": float(head_margin_scale)}
    fo = sh.fusion_out
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 7919)
    with torch.no_grad():
        if isinstance(fo, nn.Linear):
            w_init = torch.empty(fo.weight.shape, dtype=torch.float32).normal_(mean=0.0, std=std, generator=gen)
            fo.weight.copy_(w_init.to(device=fo.weight.device, dtype=fo.weight.dtype))
            norm_val = float(fo.weight.float().norm().item())
        elif isinstance(fo, v62.ClosMonarchLinear):
            if fo.b3 is None:
                raise RuntimeError("ClosMonarchLinear fusion_out unexpectedly missing b3 leg")
            b3_init = torch.empty(fo.b3.shape, dtype=torch.float32).normal_(mean=0.0, std=std, generator=gen)
            fo.b3.copy_(b3_init.to(device=fo.b3.device, dtype=fo.b3.dtype))
            norm_val = float(fo.b3.float().norm().item())
        else:
            raise TypeError(f"Unsupported semantic_head.fusion_out type: {type(fo).__name__}")
    if not (math.isfinite(norm_val) and norm_val > 0.0):
        raise RuntimeError(f"Non-vacuous semantic_head.fusion_out excitation failed (norm={norm_val})")
    return {
        "excited": 1.0,
        "fusion_out_std": float(std),
        "fusion_out_norm": round(norm_val, 6),
        "head_margin_scale": float(head_margin_scale),
    }


def build_chord_v67_model(
    *,
    vocab: int,
    dim: int,
    depth: int,
    n_heads: int,
    max_len: int,
    window: int,
    chunk_size: int,
    semantic_k_reads: int,
    semantic_d_mem: int,
    semantic_page_size: int,
    vis_dim: int,
    semantic_proj_mode: str,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[m67.ChordV67, dict[str, float]]:
    seed_all(seed)
    model = m67.ChordV67(
        vocab=vocab,
        dim=dim,
        depth=depth,
        n_heads=n_heads,
        max_len=max_len,
        tie_embeddings=True,
        window=window,
        chunk_size=chunk_size,
        enable_vision=False,
        vis_dim=vis_dim,
        enable_semantic_head=True,
        semantic_k_reads=semantic_k_reads,
        semantic_d_mem=semantic_d_mem,
        semantic_page_size=semantic_page_size,
        semantic_mode="dense",
        semantic_proj_mode=semantic_proj_mode,
    )
    exc_info = excite_chord_semantic_head_nonvacuous(model, seed=seed)
    # CRITICAL: Keep ChordV67 master parameters in FP32 and RoPE cos/sin buffers in FP64
    # (ChordV67.to(torch.float16) corrupts FP64 RoPE tables and breaks ChordV67.forward!).
    # Working inference precision `dtype` (fp16/fp32) is passed directly to `ChordV67InferenceEngine`.
    del dtype
    model = model.to(device=device)
    model.eval()
    return model, exc_info


def build_dense_model(
    dense_cfg: dict[str, Any],
    *,
    max_len: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> DenseTransformerInferenceLM:
    seed_all(seed)
    model = DenseTransformerInferenceLM(
        vocab=int(dense_cfg["vocab"]),
        dim=int(dense_cfg["dim"]),
        depth=int(dense_cfg["depth"]),
        n_heads=int(dense_cfg["n_heads"]),
        max_len=int(max_len),
        hidden_dim=int(dense_cfg["hidden_dim"]),
        tie_embeddings=bool(dense_cfg["tie_embeddings"]),
    )
    model.cast_weights_to(device=device, dtype=dtype)
    model.eval()
    return model


def build_chord_engine(
    model: m67.ChordV67,
    spec: VariantSpec,
    *,
    max_batch_size: int,
    max_seq_len: int,
    pointer_capacity: int,
    eps_tol: float | None,
    dtype: torch.dtype,
):
    inf67 = _import_chord_inference_module()
    page_sz = int(model.semantic_head.page_size) if model.semantic_head is not None else 16
    # Summary-only and exact/backbone modes disable L2 tolerance opening (`eps_tol=None`);
    # certified secant modes pass explicit `eps_tol` only when requested (None => pure Top-1 margin!).
    eff_eps_tol = (
        float(eps_tol)
        if (eps_tol is not None and spec.cert_top1 and spec.semantic_mode in ("secant_rank4", "secant_rank8"))
        else None
    )
    return inf67.ChordV67InferenceEngine(
        model,
        backend=spec.backend,
        semantic_mode=spec.semantic_mode,
        pointer_mode=spec.pointer_mode,
        pointer_capacity=int(pointer_capacity),
        cert_top1=bool(spec.cert_top1),
        eps_tol=eff_eps_tol,
        page_size=page_sz,
        max_batch_size=int(max_batch_size),
        max_seq_len=int(max_seq_len),
        dtype=dtype,
    )


def make_structured_token_stream(
    batch_size: int,
    total_len: int,
    vocab: int,
    *,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate deterministic token sequences with realistic repeated n-gram motifs + fresh tokens.

    Guarantees non-vacuous suffix-copy pointer hits (1/2/3-gram matches) and structured semantic
    page clusters rather than pure uniform noise.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    # Build a small pool of 6-token motifs plus random filler (~45% motif reuse, ~55% random)
    n_motifs = min(16, max(4, vocab // 16))
    motif_len = 6
    motifs = torch.randint(0, vocab, (n_motifs, motif_len), generator=gen, dtype=torch.int64)
    out = torch.randint(0, vocab, (batch_size, total_len), generator=gen, dtype=torch.int64)
    for b in range(batch_size):
        pos = 0
        while pos + motif_len <= total_len:
            r = int(torch.randint(0, 10, (1,), generator=gen).item())
            if r < 4:
                mi = int(torch.randint(0, n_motifs, (1,), generator=gen).item())
                out[b, pos : pos + motif_len] = motifs[mi]
                pos += motif_len
            else:
                pos += 4
    return out.to(device=device)


def make_parity_token_stream(
    batch_size: int,
    prefix_len: int,
    n_decode: int,
    vocab: int,
    *,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Deterministic parity sequence with a guaranteed repeated 4-token suffix motif across
    prefix and decode steps so lexical suffix-copy pointer hits are ALWAYS strictly > 0 (Adv 3).
    """
    total_len = prefix_len + n_decode
    seq = make_structured_token_stream(batch_size, total_len, vocab, seed=seed, device=torch.device("cpu"))
    if prefix_len >= 12 and n_decode >= 4:
        motif = seq[:, 2:6].clone()
        # Plant exact 4-token motif at the tail of prefix AND again inside decode steps
        seq[:, prefix_len - 4 : prefix_len] = motif
        seq[:, prefix_len : prefix_len + 4] = motif
    return seq.to(device=device)


# ---------------------------------------------------------------------------
# 5. Strict Telemetry Validation, Parity Audit, and Per-Length Timing Runner
# ---------------------------------------------------------------------------

_REQUIRED_CACHE_BYTE_KEYS = (
    "total_bytes",
    "backbone_o1_bytes",
    "conv_bytes",
    "window_ring_bytes",
    "delta_state_bytes",
    "pointer_table_bytes",
    "semantic_page_cache_bytes",
    "frozen_secant_moment_bytes",
    "raw_page_bytes",
    "allocated_total_bytes",
    "allocated_backbone_o1_bytes",
    "allocated_pointer_table_bytes",
    "allocated_semantic_bytes",
)


def validate_cache_memory_bytes(mem: Any, spec: VariantSpec) -> dict[str, int]:
    """Fail-closed audit of `engine.cache_memory_bytes()` exact integer invariants (logical + allocated)."""
    if not isinstance(mem, dict):
        raise TypeError(f"cache_memory_bytes() must return dict[str, int], got {type(mem).__name__}")
    out: dict[str, int] = {}
    for k in _REQUIRED_CACHE_BYTE_KEYS:
        if k not in mem:
            raise KeyError(f"cache_memory_bytes() missing required key {k!r} for {spec.name}")
        v = mem[k]
        if not _is_strict_int(v) or v < 0:
            raise ValueError(f"cache_memory_bytes()[{k!r}] must be non-negative int, got {v!r}")
        out[k] = int(v)
    for k, v in mem.items():
        if k not in out:
            if not _is_strict_int(v) or v < 0:
                raise ValueError(f"Extra cache_memory_bytes()[{k!r}] must be non-negative int, got {v!r}")
            out[k] = int(v)

    if spec.family == "chord_v67":
        bb_sum = out["conv_bytes"] + out["window_ring_bytes"] + out["delta_state_bytes"]
        if out["backbone_o1_bytes"] != bb_sum:
            raise ValueError(
                f"{spec.name}: backbone_o1_bytes={out['backbone_o1_bytes']} != "
                f"conv + window_ring + delta ({bb_sum})"
            )
        open_b = out.get("open_page_bytes", 0)
        sem_sum = out["frozen_secant_moment_bytes"] + open_b + out["raw_page_bytes"]
        if out["semantic_page_cache_bytes"] != sem_sum:
            raise ValueError(
                f"{spec.name}: semantic_page_cache_bytes={out['semantic_page_cache_bytes']} != "
                f"frozen_secant_moment + open_page + raw_page ({sem_sum})"
            )
        tot_sum = out["backbone_o1_bytes"] + out["pointer_table_bytes"] + out["semantic_page_cache_bytes"]
        if out["total_bytes"] != tot_sum:
            raise ValueError(
                f"{spec.name}: total_bytes={out['total_bytes']} != "
                f"backbone_o1 + pointer_table + semantic_page_cache ({tot_sum})"
            )
        if spec.semantic_mode == "none" and out["semantic_page_cache_bytes"] != 0:
            raise ValueError(
                f"{spec.name}: semantic_mode='none' must have 0 semantic_page_cache_bytes, "
                f"got {out['semantic_page_cache_bytes']}"
            )
        if out["backbone_o1_bytes"] <= 0:
            raise ValueError(f"{spec.name}: backbone_o1_bytes must be strictly positive, got {out['backbone_o1_bytes']}")
        if out["allocated_total_bytes"] <= 0 or out["allocated_backbone_o1_bytes"] <= 0:
            raise ValueError(
                f"{spec.name}: allocated cache bytes must be > 0, got "
                f"total={out['allocated_total_bytes']}, backbone={out['allocated_backbone_o1_bytes']}"
            )
        if out["allocated_total_bytes"] < max(
            out["allocated_backbone_o1_bytes"],
            out["allocated_pointer_table_bytes"],
            out["allocated_semantic_bytes"],
        ):
            raise ValueError(f"{spec.name}: allocated_total_bytes smaller than a component bucket: {out}")
    else:
        if out["allocated_total_bytes"] <= 0 or out["total_bytes"] <= 0:
            raise ValueError(
                f"{spec.name}: Dense KV cache active/allocated bytes must be > 0, got "
                f"active={out['total_bytes']}, allocated={out['allocated_total_bytes']}"
            )
        if out["allocated_total_bytes"] < out["total_bytes"]:
            raise ValueError(
                f"{spec.name}: Dense allocated_total_bytes={out['allocated_total_bytes']} < "
                f"active total_bytes={out['total_bytes']}"
            )
    return out


def _summarize_cert_telemetry(step_stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize certified Top-1 telemetry distinguishing true early stops from exhaustive exact fallback (B5)."""
    n_steps = len(step_stats_list)
    if n_steps == 0:
        return {
            "certified_top1_steps": 0,
            "certified_top1_rate": 0.0,
            "steps_with_frozen_pages": 0,
            "certified_early_stop_steps": 0,
            "certified_early_stop_rate": 0.0,
            "exhaustive_exact_fallback_steps": 0,
            "exhaustive_exact_fallback_rate": 0.0,
            "mean_pages_opened": 0.0,
            "mean_pages_total": 0.0,
            "page_skip_rate": 0.0,
        }

    cert_steps = 0
    frozen_steps = 0
    early_stop_steps = 0
    exh_fallback_steps = 0
    opened_sum = 0
    total_sum = 0
    for st in step_stats_list:
        is_cert = bool(st.get("certified_top1", False))
        p_open = int(st.get("pages_opened", 0))
        p_tot = int(st.get("pages_total", 0))
        if p_open < 0 or p_tot < 0 or p_open > p_tot:
            raise ValueError(f"Invalid page telemetry in step_stats: pages_opened={p_open}, pages_total={p_tot}")
        if is_cert:
            cert_steps += 1
        opened_sum += p_open
        total_sum += p_tot
        if p_tot > 0:
            frozen_steps += 1
            has_early_flag = "certified_early_stop" in st
            has_exh_flag = "exhaustive_fallback" in st
            is_early = bool(st["certified_early_stop"]) if has_early_flag else (is_cert and p_open < p_tot)
            is_exh = bool(st["exhaustive_fallback"]) if has_exh_flag else (p_open == p_tot)
            if is_early and is_exh:
                raise ValueError(f"Contradictory step_stats: both certified_early_stop and exhaustive_fallback True ({st})")
            if is_early and p_open >= p_tot:
                raise ValueError(f"Contradictory step_stats: certified_early_stop=True with pages_opened={p_open} >= {p_tot}")
            if is_early:
                early_stop_steps += 1
            if is_exh:
                exh_fallback_steps += 1

    mean_opened = float(opened_sum) / float(n_steps)
    mean_total = float(total_sum) / float(n_steps)
    skip_rate = float(1.0 - (mean_opened / mean_total)) if mean_total > 0.0 else 0.0
    early_rate = float(early_stop_steps) / float(frozen_steps) if frozen_steps > 0 else 0.0
    exh_rate = float(exh_fallback_steps) / float(frozen_steps) if frozen_steps > 0 else 0.0
    return {
        "certified_top1_steps": int(cert_steps),
        "certified_top1_rate": round(float(cert_steps) / float(n_steps), 6),
        "steps_with_frozen_pages": int(frozen_steps),
        "certified_early_stop_steps": int(early_stop_steps),
        "certified_early_stop_rate": round(early_rate, 6),
        "exhaustive_exact_fallback_steps": int(exh_fallback_steps),
        "exhaustive_exact_fallback_rate": round(exh_rate, 6),
        "mean_pages_opened": round(mean_opened, 4),
        "mean_pages_total": round(mean_total, 4),
        "page_skip_rate": round(skip_rate, 6),
    }


def _hot_summary_bytes_for_spec(cache_bytes: dict[str, int], spec: VariantSpec) -> int | None:
    """Return hot summary-only cache bytes strictly for secant variants; None for dense/exact/backbone-only (B2)."""
    if spec.family == "chord_v67" and spec.semantic_mode in ("secant_rank4", "secant_rank8"):
        return int(max(0, cache_bytes["total_bytes"] - cache_bytes["raw_page_bytes"]))
    return None


def validate_step_stats(
    stats: Any,
    spec: VariantSpec,
    *,
    expected_seq_len: int | None = None,
    is_decode: bool = False,
    require_graph_active: bool = False,
) -> dict[str, Any]:
    """Fail-closed audit verifying no silent backend downgrade occurred."""
    if not isinstance(stats, dict):
        raise TypeError(f"last_step_stats() must return dict, got {type(stats).__name__}")
    if expected_seq_len is not None and "seq_len" in stats:
        sl = stats["seq_len"]
        if not _is_strict_int(sl) or sl != expected_seq_len:
            raise ValueError(f"{spec.name}: stats['seq_len']={sl!r} != expected {expected_seq_len}")
    if spec.family == "chord_v67":
        used_k = bool(stats.get("used_cuda_kernels", False))
        used_g = bool(stats.get("used_cuda_graph", False))
        if spec.backend == "eager" and (used_k or used_g):
            raise RuntimeError(f"{spec.name}: eager backend unexpectedly used CUDA kernels/graph ({stats})")
        if spec.backend == "megakernel":
            if used_g:
                raise RuntimeError(f"{spec.name}: megakernel backend unexpectedly set used_cuda_graph=True ({stats})")
            if (is_decode or spec.pointer_mode != "off") and not used_k:
                raise RuntimeError(
                    f"{spec.name}: megakernel backend must set used_cuda_kernels=True (no silent fallback! stats={stats})"
                )
        if spec.backend == "megakernel_cudagraph":
            if (is_decode or spec.pointer_mode != "off") and not used_k:
                raise RuntimeError(
                    f"{spec.name}: megakernel_cudagraph backend must set used_cuda_kernels=True "
                    f"(no silent fallback! stats={stats})"
                )
            if is_decode and require_graph_active and not used_g:
                raise RuntimeError(
                    f"{spec.name}: megakernel_cudagraph decode must set used_cuda_graph=True "
                    f"(no silent fallback! stats={stats})"
                )
    return stats


def _time_prefill_once(engine: Any, prefix_ids: torch.Tensor, device: torch.device) -> tuple[float, torch.Tensor]:
    engine.reset()
    if device.type == "cuda":
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            sync_device(device)
            ev0.record(stream)
            logits = engine.prefill(prefix_ids)
            ev1.record(stream)
            sync_device(device)
            return float(ev0.elapsed_time(ev1)), logits
    t0 = time.perf_counter()
    logits = engine.prefill(prefix_ids)
    t1 = time.perf_counter()
    return float((t1 - t0) * 1000.0), logits


def _time_decode_steps(
    engine: Any,
    decode_tokens: torch.Tensor,
    device: torch.device,
) -> tuple[list[float], float, list[dict[str, Any]], torch.Tensor]:
    """Time each decode step individually (for p50/p95/p99) and record amortized wall time."""
    n_steps = int(decode_tokens.size(1))
    step_ms: list[float] = []
    step_stats: list[dict[str, Any]] = []
    last_logits: torch.Tensor | None = None

    if device.type == "cuda":
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device)
            ev_pairs = [
                (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                for _ in range(n_steps)
            ]
            ev_tot0 = torch.cuda.Event(enable_timing=True)
            ev_tot1 = torch.cuda.Event(enable_timing=True)
            sync_device(device)
            ev_tot0.record(stream)
            for i in range(n_steps):
                tok = decode_tokens[:, i]
                ev_pairs[i][0].record(stream)
                last_logits = engine.decode_step(tok)
                ev_pairs[i][1].record(stream)
                step_stats.append(engine.last_step_stats())
            ev_tot1.record(stream)
            sync_device(device)
            for e0, e1 in ev_pairs:
                step_ms.append(float(e0.elapsed_time(e1)))
            total_ms = float(ev_tot0.elapsed_time(ev_tot1))
    else:
        t_all0 = time.perf_counter()
        for i in range(n_steps):
            tok = decode_tokens[:, i]
            t0 = time.perf_counter()
            last_logits = engine.decode_step(tok)
            t1 = time.perf_counter()
            step_ms.append(float((t1 - t0) * 1000.0))
            step_stats.append(engine.last_step_stats())
        total_ms = float((time.perf_counter() - t_all0) * 1000.0)

    assert last_logits is not None
    return step_ms, total_ms, step_stats, last_logits


def _evaluate_parity_policy(
    spec: VariantSpec,
    *,
    dtype_str: str,
    max_abs_diff: float,
    greedy_match_rate: float,
    ar_greedy_match_rate: float,
    cert_top1_violations: int,
) -> tuple[str, bool, bool, str]:
    """Single canonical parity-regime policy shared by `run_parity_audit` and `validate_loaded_report` (B3).

    Returns `(parity_regime, exact_parity_certified, passed, reason)`.
    """
    is_exact_mode = (
        spec.family == "dense"
        or (spec.semantic_mode in ("exact", "none") and spec.pointer_mode == "exact")
    )
    if is_exact_mode:
        parity_regime = "exact_fp32" if dtype_str == "fp32" else "exact_reduced_precision"
    elif spec.family == "chord_v67" and spec.cert_top1 and spec.semantic_mode in ("secant_rank4", "secant_rank8"):
        parity_regime = "certified_lazy_secant"
    elif spec.family == "chord_v67" and spec.semantic_mode in ("secant_rank4", "secant_rank8"):
        parity_regime = "approximate_summary_only"
    else:
        parity_regime = "bounded_pointer_exact_sem"

    if parity_regime == "exact_fp32":
        max_tol, min_greedy, min_ar = 5e-4, 1.0, 1.0
        ok = bool(
            math.isfinite(max_abs_diff)
            and (max_abs_diff <= max_tol)
            and (greedy_match_rate >= min_greedy)
            and (ar_greedy_match_rate >= min_ar)
            and (cert_top1_violations == 0)
        )
        reason = (
            f"max_abs_diff={max_abs_diff:.6e} (tol={max_tol:.1e}), "
            f"greedy={greedy_match_rate:.4f} (min={min_greedy}), ar_rollout={ar_greedy_match_rate:.4f} (min={min_ar})"
        )
        return parity_regime, ok, ok, reason

    if parity_regime == "exact_reduced_precision":
        max_tol, min_greedy, min_ar = 2.5e-2, 0.95, 0.75
        ok = bool(
            math.isfinite(max_abs_diff)
            and (max_abs_diff <= max_tol)
            and (greedy_match_rate >= min_greedy)
            and (ar_greedy_match_rate >= min_ar)
            and (cert_top1_violations == 0)
        )
        reason = (
            f"max_abs_diff={max_abs_diff:.6e} (tol={max_tol:.1e}), "
            f"greedy={greedy_match_rate:.4f} (min={min_greedy}), ar_rollout={ar_greedy_match_rate:.4f} (min={min_ar})"
        )
        return parity_regime, ok, ok, reason

    if parity_regime == "certified_lazy_secant":
        # Approximate semantic/bounded-pointer mode: NEVER conflate with exact full-sequence parity!
        exact_ptr_fp32_ok = (
            spec.pointer_mode != "exact"
            or dtype_str != "fp32"
            or (greedy_match_rate == 1.0 and ar_greedy_match_rate == 1.0)
        )
        ok = bool(
            math.isfinite(max_abs_diff)
            and (cert_top1_violations == 0)
            and exact_ptr_fp32_ok
            and (greedy_match_rate >= 0.85)
            and (ar_greedy_match_rate >= 0.50)
        )
        reason = (
            f"cert_violations={cert_top1_violations}, greedy={greedy_match_rate:.4f} (min=0.85), "
            f"ar_rollout={ar_greedy_match_rate:.4f} (min=0.50)"
        )
        return parity_regime, False, ok, reason

    # approximate_summary_only or bounded_pointer_exact_sem
    ok = bool(
        math.isfinite(max_abs_diff)
        and (cert_top1_violations == 0)
        and (greedy_match_rate >= 0.85)
        and (ar_greedy_match_rate >= 0.50)
    )
    reason = (
        f"max_abs_diff={max_abs_diff:.6e}, greedy={greedy_match_rate:.4f} (min=0.85), "
        f"ar_rollout={ar_greedy_match_rate:.4f} (min=0.50)"
    )
    return parity_regime, False, ok, reason


def run_parity_audit(
    model: nn.Module,
    spec: VariantSpec,
    *,
    prefix_len: int,
    n_decode: int,
    batch_size: int,
    vocab: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    pointer_capacity: int,
    eps_tol: float | None,
    eager_ref_logits: torch.Tensor | None = None,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Verify exact prefill + decode_step parity against full `model.forward(full_seq)`.

    Tests BOTH:
      1. Teacher-forced full trajectory (`prefix_len` prefill + `n_decode` steps vs `model(full_seq)`):
         measures max/mean abs logit diff, greedy argmax match rate, certified Top-1 early-stop vs
         exhaustive-fallback rates, page openings, guaranteed pointer hits, and megakernel-vs-eager diff.
      2. Free-running autoregressive greedy rollout (`min(4, n_decode)` steps feeding `argmax` back in)
         comparing generated tokens directly against iterative full `model(seq_so_far)`!

    Returns `(audit_dict, teacher_forced_logits [B, n_decode + 1, V] float32 CPU)`.
    """
    total_len = prefix_len + n_decode
    full_seq = make_parity_token_stream(
        batch_size, prefix_len, n_decode, vocab, seed=seed + 31337, device=device
    )
    prefix = full_seq[:, :prefix_len]
    decode_toks = full_seq[:, prefix_len:]

    # 1. Full reference forward pass on the exact same model weights & dtype
    with torch.inference_mode():
        if spec.family == "dense":
            assert isinstance(model, DenseTransformerInferenceLM)
            ref_all = model(full_seq)  # [B, total_len, V]
            ref_slice = ref_all[:, prefix_len - 1 : total_len, :].float()
        else:
            assert isinstance(model, m67.ChordV67)
            positions = slice(prefix_len - 1, total_len)
            # For semantic_mode="none" (pure backbone O(1)), compare against ChordV67 without semantic head
            if spec.semantic_mode == "none":
                st = model.states(full_seq)
                rail_avg = (st.u + st.v) * 0.5
                h_full = model.norm_f(rail_avg)
                h_sel = v66._select_v66(h_full, positions)
                ref_slice = model.head(h_sel)
                if model.terminal_readout is not None and st.meta.route is not None:
                    ref_slice = model.terminal_readout(ref_slice, h_full, st.meta, positions=positions)
                ref_slice = ref_slice.float()
            else:
                ref_slice = model(full_seq, positions=positions).float()

    # 2. Construct engine and run incremental prefill + decode_step
    if spec.family == "dense":
        assert isinstance(model, DenseTransformerInferenceLM)
        engine: Any = DenseTransformerInferenceEngine(
            model, max_batch_size=batch_size, max_seq_len=total_len + 8, dtype=dtype
        )
    else:
        assert isinstance(model, m67.ChordV67)
        engine = build_chord_engine(
            model,
            spec,
            max_batch_size=batch_size,
            max_seq_len=total_len + 8,
            pointer_capacity=pointer_capacity,
            eps_tol=eps_tol,
            dtype=dtype,
        )

    inc_logits_list: list[torch.Tensor] = []
    decode_step_stats: list[dict[str, Any]] = []
    pointer_hits_total = 0

    try:
        l0 = engine.prefill(prefix)
        if l0.shape != (batch_size, vocab):
            raise ValueError(f"{spec.name}: prefill returned shape {tuple(l0.shape)}, expected {(batch_size, vocab)}")
        if not bool(torch.isfinite(l0).all().item()):
            raise RuntimeError(f"{spec.name}: non-finite logits produced by prefill()")
        inc_logits_list.append(l0.float().clone())
        st0 = validate_step_stats(
            engine.last_step_stats(), spec, expected_seq_len=prefix_len, is_decode=False
        )
        pointer_hits_total += int(st0.get("pointer_hits", 0))

        for step in range(n_decode):
            lt = engine.decode_step(decode_toks[:, step])
            if lt.shape != (batch_size, vocab):
                raise ValueError(
                    f"{spec.name}: decode_step returned shape {tuple(lt.shape)}, expected {(batch_size, vocab)}"
                )
            if not bool(torch.isfinite(lt).all().item()):
                raise RuntimeError(f"{spec.name}: non-finite logits produced by decode_step() at step={step}")
            inc_logits_list.append(lt.float().clone())
            stt = validate_step_stats(
                engine.last_step_stats(),
                spec,
                expected_seq_len=prefix_len + step + 1,
                is_decode=True,
                require_graph_active=(step >= 1),
            )
            decode_step_stats.append(stt)
            pointer_hits_total += int(stt.get("pointer_hits", 0))

        inc_stack = torch.stack(inc_logits_list, dim=1)  # [B, n_decode + 1, V]
        diff = (inc_stack - ref_slice).abs()
        max_abs_diff = float(diff.max().item())
        mean_abs_diff = float(diff.mean().item())
        greedy_matches = (inc_stack.argmax(dim=-1) == ref_slice.argmax(dim=-1))
        greedy_match_rate = float(greedy_matches.float().mean().item())

        # Megakernel vs eager reference parity (on identical weights & inputs)
        vs_eager_max_diff: float | None = None
        vs_eager_greedy_rate: float | None = None
        if eager_ref_logits is not None:
            e_ref = eager_ref_logits.to(device=inc_stack.device, dtype=torch.float32)
            vs_eager_max_diff = float((inc_stack - e_ref).abs().max().item())
            vs_eager_greedy_rate = float((inc_stack.argmax(dim=-1) == e_ref.argmax(dim=-1)).float().mean().item())

        cert_summary = _summarize_cert_telemetry(decode_step_stats)
        cert_flags = [bool(s.get("certified_top1", False)) for s in decode_step_stats]
        cert_top1_steps = int(cert_summary["certified_top1_steps"])
        cert_top1_violations = 0
        cert_top1_soundness_rate: float | None = None
        # B4: Preserve the tested `backend` for same-pointer exact-semantic Top-1 soundness verification!
        if spec.family == "chord_v67" and spec.cert_top1 and spec.semantic_mode != "exact":
            assert isinstance(model, m67.ChordV67)
            exact_same_ptr_spec = dataclasses.replace(
                spec,
                name=f"{spec.name}__exact_sem_ref",
                backend=spec.backend,
                semantic_mode="exact",
                cert_top1=False,
            )
            ref_eng = build_chord_engine(
                model,
                exact_same_ptr_spec,
                max_batch_size=batch_size,
                max_seq_len=total_len + 8,
                pointer_capacity=pointer_capacity,
                eps_tol=None,
                dtype=dtype,
            )
            try:
                _ = ref_eng.prefill(prefix)
                exact_dec_logits: list[torch.Tensor] = []
                for step in range(n_decode):
                    exact_dec_logits.append(ref_eng.decode_step(decode_toks[:, step]).float().clone())
                exact_dec_stack = torch.stack(exact_dec_logits, dim=1)  # [B, n_decode, V]
            finally:
                del ref_eng
            inc_dec_arg = inc_stack[:, 1:, :].argmax(dim=-1)     # [B, n_decode]
            ref_dec_arg = exact_dec_stack.argmax(dim=-1)         # [B, n_decode]
            for step, is_cert in enumerate(cert_flags):
                if is_cert and not bool((inc_dec_arg[:, step] == ref_dec_arg[:, step]).all().item()):
                    cert_top1_violations += 1
            cert_top1_soundness_rate = (
                1.0
                if cert_top1_steps == 0
                else float(cert_top1_steps - cert_top1_violations) / float(cert_top1_steps)
            )
            if cert_top1_violations > 0:
                raise AssertionError(
                    f"{spec.name}: certified Top-1 soundness violated on {cert_top1_violations}/{cert_top1_steps} "
                    f"certified decode steps!"
                )

        # 3. Free-running autoregressive greedy rollout parity (4 steps)
        n_rollout = min(4, n_decode)
        engine.reset()
        ar_prefix = prefix.clone()
        rollout_inc_toks: list[torch.Tensor] = []
        rollout_ref_toks: list[torch.Tensor] = []
        lt_ar = engine.prefill(ar_prefix)
        seq_ref = ar_prefix.clone()
        with torch.inference_mode():
            for _ in range(n_rollout):
                tok_inc = lt_ar.argmax(dim=-1)  # [B]
                rollout_inc_toks.append(tok_inc.clone())
                if spec.family == "dense":
                    assert isinstance(model, DenseTransformerInferenceLM)
                    ref_l = model(seq_ref, last_only=True)[:, 0, :]
                else:
                    assert isinstance(model, m67.ChordV67)
                    if spec.semantic_mode == "none":
                        st = model.states(seq_ref)
                        h_full = model.norm_f((st.u + st.v) * 0.5)
                        ref_l = model.head(v66._select_v66(h_full, -1))
                        if model.terminal_readout is not None and st.meta.route is not None:
                            ref_l = model.terminal_readout(ref_l, h_full, st.meta, positions=-1)
                    else:
                        ref_l = model(seq_ref, positions=-1)
                tok_ref = ref_l.argmax(dim=-1)
                rollout_ref_toks.append(tok_ref.clone())
                seq_ref = torch.cat((seq_ref, tok_ref.unsqueeze(1)), dim=1)
                lt_ar = engine.decode_step(tok_inc)

        rollout_inc_t = torch.stack(rollout_inc_toks, dim=1)
        rollout_ref_t = torch.stack(rollout_ref_toks, dim=1)
        ar_greedy_match_rate = float((rollout_inc_t == rollout_ref_t).float().mean().item())

        mem_after = validate_cache_memory_bytes(engine.cache_memory_bytes(), spec)
    finally:
        del engine
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Adv 3: Guarantee non-vacuous suffix-copy pointer hits whenever pointer is enabled
    if spec.family == "chord_v67" and spec.pointer_mode != "off" and prefix_len >= 12 and n_decode >= 4:
        if pointer_hits_total <= 0:
            raise AssertionError(
                f"{spec.name}: expected pointer_hits_total > 0 on repeated-motif parity sequence, got 0"
            )

    # B3: Explicit parity regime classification & strict acceptance thresholds (incl. AR rollout on ALL regimes!)
    is_exact_mode = (
        spec.family == "dense"
        or (spec.semantic_mode in ("exact", "none") and spec.pointer_mode == "exact")
    )
    parity_regime, exact_parity_certified, passed, policy_reason = _evaluate_parity_policy(
        spec,
        dtype_str=dtype_name(dtype),
        max_abs_diff=max_abs_diff,
        greedy_match_rate=greedy_match_rate,
        ar_greedy_match_rate=ar_greedy_match_rate,
        cert_top1_violations=cert_top1_violations,
    )
    if not passed:
        raise AssertionError(f"{spec.name} [{parity_regime}]: parity/agreement gate failed! {policy_reason}")

    audit = {
        "prefix_len": int(prefix_len),
        "n_decode_steps": int(n_decode),
        "n_rollout_steps": int(n_rollout),
        "dtype": dtype_name(dtype),
        "parity_regime": parity_regime,
        "max_logit_abs_diff": round(max_abs_diff, 8),
        "mean_logit_abs_diff": round(mean_abs_diff, 8),
        "greedy_token_match_rate": round(greedy_match_rate, 6),
        "autoregressive_rollout_match_rate": round(ar_greedy_match_rate, 6),
        "vs_eager_max_logit_abs_diff": None if vs_eager_max_diff is None else round(vs_eager_max_diff, 8),
        "vs_eager_greedy_match_rate": None if vs_eager_greedy_rate is None else round(vs_eager_greedy_rate, 6),
        "certified_top1_rate": cert_summary["certified_top1_rate"],
        "certified_top1_steps": int(cert_top1_steps),
        "certified_top1_violations": int(cert_top1_violations),
        "certified_top1_soundness_rate": None if cert_top1_soundness_rate is None else round(cert_top1_soundness_rate, 6),
        "certified_early_stop_steps": cert_summary["certified_early_stop_steps"],
        "certified_early_stop_rate": cert_summary["certified_early_stop_rate"],
        "exhaustive_exact_fallback_steps": cert_summary["exhaustive_exact_fallback_steps"],
        "exhaustive_exact_fallback_rate": cert_summary["exhaustive_exact_fallback_rate"],
        "steps_with_frozen_pages": cert_summary["steps_with_frozen_pages"],
        "mean_pages_opened": cert_summary["mean_pages_opened"],
        "mean_pages_total": cert_summary["mean_pages_total"],
        "page_skip_rate": cert_summary["page_skip_rate"],
        "pointer_hits_total": int(pointer_hits_total),
        "cache_memory_bytes_at_parity": mem_after,
        "exact_parity_checked": bool(is_exact_mode),
        "exact_parity_certified": bool(exact_parity_certified),
        "passed": bool(passed),
    }
    return audit, inc_stack.detach().cpu()


def run_length_benchmark(
    model: nn.Module,
    spec: VariantSpec,
    *,
    seq_len: int,
    batch_size: int,
    n_warmup: int,
    n_decode: int,
    prefill_runs: int,
    vocab: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    pointer_capacity: int,
    eps_tol: float | None,
) -> dict[str, Any]:
    """Benchmark one `(variant, seq_len)` cell: prefill ms & tok/s, decode p50/p95 & tok/s,
    prefill / capture / steady-state peak VRAM, exact logical vs allocated cache bytes, and telemetry.
    Handles CUDA OOM gracefully!
    """
    total_len = seq_len + n_warmup + n_decode
    total_tokens = batch_size * total_len
    engine: Any = None
    tokens: torch.Tensor | None = None
    try:
        reset_peak_mem(device)
        base_vram_mb = current_mem_mb(device)

        tokens = make_structured_token_stream(
            batch_size, total_len, vocab, seed=seed + seq_len * 17, device=device
        )
        prefix = tokens[:, :seq_len]
        warmup_toks = tokens[:, seq_len : seq_len + n_warmup]
        decode_toks = tokens[:, seq_len + n_warmup : total_len]

        if spec.family == "dense":
            assert isinstance(model, DenseTransformerInferenceLM)
            engine = DenseTransformerInferenceEngine(
                model, max_batch_size=batch_size, max_seq_len=total_len, dtype=dtype
            )
        else:
            assert isinstance(model, m67.ChordV67)
            engine = build_chord_engine(
                model,
                spec,
                max_batch_size=batch_size,
                max_seq_len=total_len,
                pointer_capacity=pointer_capacity,
                eps_tol=eps_tol,
                dtype=dtype,
            )

        # Warmup prefill (populates allocator & JIT/cuBLAS workspaces)
        _ = engine.prefill(prefix)
        sync_device(device)

        # Clean peak-VRAM + timed prefill measurement
        reset_peak_mem(device)
        eff_prefill_runs = max(1, prefill_runs if seq_len <= 8192 else min(prefill_runs, 2))
        prefill_ms_runs: list[float] = []
        last_pre_logits: torch.Tensor | None = None
        for _ in range(eff_prefill_runs):
            p_ms, last_pre_logits = _time_prefill_once(engine, prefix, device)
            prefill_ms_runs.append(p_ms)
        assert last_pre_logits is not None
        if not bool(torch.isfinite(last_pre_logits).all().item()):
            raise RuntimeError(f"{spec.name} L={seq_len}: non-finite prefill logits")
        prefill_peak_mb = peak_mem_mb(device)
        prefill_reserved_mb = peak_reserved_mb(device)
        validate_step_stats(engine.last_step_stats(), spec, expected_seq_len=seq_len, is_decode=False)

        # Adv 5: Warmup decode steps (captures CUDAGraph on first step; isolate capture peak VRAM)
        reset_peak_mem_stats_only(device)
        for i in range(n_warmup):
            w_logits = engine.decode_step(warmup_toks[:, i])
            if not bool(torch.isfinite(w_logits).all().item()):
                raise RuntimeError(f"{spec.name} L={seq_len}: non-finite warmup decode logits at i={i}")
        sync_device(device)
        warmup_capture_peak_mb = peak_mem_mb(device)
        warmup_reserved_mb = peak_reserved_mb(device)

        # Adv 5: Reset peak counter ONLY (keeping active graphs/caches!) to measure steady-state decode VRAM
        reset_peak_mem_stats_only(device)
        step_ms_list, total_decode_ms, step_stats_list, last_dec_logits = _time_decode_steps(
            engine, decode_toks, device
        )
        if not bool(torch.isfinite(last_dec_logits).all().item()):
            raise RuntimeError(f"{spec.name} L={seq_len}: non-finite timed decode logits")

        steady_decode_peak_mb = peak_mem_mb(device)
        steady_reserved_mb = peak_reserved_mb(device)
        overall_peak_mb = max(prefill_peak_mb, warmup_capture_peak_mb, steady_decode_peak_mb)
        overall_reserved_mb = max(prefill_reserved_mb, warmup_reserved_mb, steady_reserved_mb)

        final_stats = validate_step_stats(
            step_stats_list[-1],
            spec,
            expected_seq_len=total_len,
            is_decode=True,
            require_graph_active=(n_warmup >= 1 or n_decode >= 2),
        )
        if spec.backend == "megakernel_cudagraph":
            replays = int(final_stats.get("cuda_graph_replays", 0))
            min_expected_replays = n_decode if n_warmup >= 1 else max(0, n_decode - 1)
            if replays < min_expected_replays:
                raise RuntimeError(
                    f"{spec.name} L={seq_len}: expected cuda_graph_replays >= {min_expected_replays}, got {replays}"
                )

        cache_bytes = validate_cache_memory_bytes(engine.cache_memory_bytes(), spec)
        cert_summary = _summarize_cert_telemetry(step_stats_list)

        prefill_med_ms = percentile_ms(prefill_ms_runs, 50.0)
        prefill_tok_s = float((batch_size * seq_len) / max(1e-9, prefill_med_ms / 1000.0))

        dec_p50_ms = percentile_ms(step_ms_list, 50.0)
        dec_p95_ms = percentile_ms(step_ms_list, 95.0)
        dec_p99_ms = percentile_ms(step_ms_list, 99.0)
        dec_mean_ms = float(sum(step_ms_list) / float(len(step_ms_list)))
        dec_amortized_ms = float(total_decode_ms / float(n_decode))
        dec_tok_s_p50 = float(batch_size / max(1e-9, dec_p50_ms / 1000.0))
        dec_tok_s_mean = float((batch_size * n_decode) / max(1e-9, total_decode_ms / 1000.0))

        # B2 + Adv 1: Explicit 3-tier memory breakdown normalized by `batch_size * total_len`
        logical_occ_bytes = int(cache_bytes["total_bytes"])
        allocated_res_bytes = int(cache_bytes["allocated_total_bytes"])
        hot_summary_bytes = _hot_summary_bytes_for_spec(cache_bytes, spec)

        logical_bpt = float(logical_occ_bytes) / float(max(1, total_tokens))
        allocated_bpt = float(allocated_res_bytes) / float(max(1, total_tokens))
        sem_bpt = float(cache_bytes["semantic_page_cache_bytes"]) / float(max(1, total_tokens))
        hot_summary_bpt = (
            None if hot_summary_bytes is None else round(float(hot_summary_bytes) / float(max(1, total_tokens)), 4)
        )
        secant_moment_comp = (
            round(
                float(cache_bytes["raw_page_bytes"]) / float(cache_bytes["frozen_secant_moment_bytes"]), 4
            )
            if cache_bytes["raw_page_bytes"] > 0 and cache_bytes["frozen_secant_moment_bytes"] > 0
            else None
        )

        return {
            "status": "ok",
            "oom": False,
            "length": int(seq_len),
            "total_seq_len_after_decode": int(total_len),
            "batch_size": int(batch_size),
            "n_warmup": int(n_warmup),
            "n_decode": int(n_decode),
            "prefill_runs": int(eff_prefill_runs),
            "prefill_ms": round(prefill_med_ms, 4),
            "prefill_ms_all": [round(x, 4) for x in prefill_ms_runs],
            "prefill_tok_per_s": round(prefill_tok_s, 2),
            "decode_ms_per_tok_p50": round(dec_p50_ms, 4),
            "decode_ms_per_tok_p95": round(dec_p95_ms, 4),
            "decode_ms_per_tok_p99": round(dec_p99_ms, 4),
            "decode_ms_per_tok_mean": round(dec_mean_ms, 4),
            "decode_ms_per_tok_amortized": round(dec_amortized_ms, 4),
            "decode_tok_per_s_p50": round(dec_tok_s_p50, 2),
            "decode_tok_per_s_mean": round(dec_tok_s_mean, 2),
            "base_model_vram_mb": round(base_vram_mb, 3),
            "prefill_peak_vram_mb": round(prefill_peak_mb, 3),
            "warmup_capture_peak_vram_mb": round(warmup_capture_peak_mb, 3),
            "steady_decode_peak_vram_mb": round(steady_decode_peak_mb, 3),
            "overall_peak_vram_mb": round(overall_peak_mb, 3),
            "overall_peak_reserved_vram_mb": round(overall_reserved_mb, 3),
            "cache_memory_bytes": cache_bytes,
            "logical_occupancy_bytes": logical_occ_bytes,
            "allocated_resident_bytes": allocated_res_bytes,
            "hot_summary_bytes": hot_summary_bytes,
            "logical_bytes_per_token": round(logical_bpt, 4),
            "allocated_bytes_per_token": round(allocated_bpt, 4),
            "hot_summary_bytes_per_token": hot_summary_bpt,
            "semantic_cache_bytes_per_token": round(sem_bpt, 4),
            "secant_moment_compression_vs_raw": secant_moment_comp,
            "certified_top1_rate": cert_summary["certified_top1_rate"],
            "certified_early_stop_rate": cert_summary["certified_early_stop_rate"],
            "exhaustive_exact_fallback_rate": cert_summary["exhaustive_exact_fallback_rate"],
            "steps_with_frozen_pages": cert_summary["steps_with_frozen_pages"],
            "mean_pages_opened": cert_summary["mean_pages_opened"],
            "mean_pages_total": cert_summary["mean_pages_total"],
            "page_skip_rate": cert_summary["page_skip_rate"],
            "used_cuda_kernels": bool(final_stats.get("used_cuda_kernels", False)),
            "used_cuda_graph": bool(final_stats.get("used_cuda_graph", False)),
            "cuda_graph_replays": int(final_stats.get("cuda_graph_replays", 0)),
        }
    except Exception as exc:
        if not is_cuda_oom(exc):
            raise
        return {
            "status": "oom",
            "oom": True,
            "length": int(seq_len),
            "total_seq_len_after_decode": int(total_len),
            "batch_size": int(batch_size),
            "error": str(exc)[:500],
        }
    finally:
        del engine
        del tokens
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 6. Backbone O(1) Invariance Audit, Crossover Analytics & Summary Table
# ---------------------------------------------------------------------------

def audit_o1_backbone_invariance(variant_name: str, spec: VariantSpec, rows_by_len: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Verify strict `O(1)` backbone state byte invariance across all completed context lengths `L`."""
    ok_rows = sorted(
        (int(k), r) for k, r in rows_by_len.items() if isinstance(r, dict) and r.get("status") == "ok"
    )
    if spec.family != "chord_v67" or not ok_rows:
        return {
            "applicable": False,
            "n_lengths": len(ok_rows),
            "core_recurrent_o1_invariant": None,
            "backbone_o1_invariant": None,
        }

    core_vals = [
        int(r["cache_memory_bytes"]["conv_bytes"])
        + int(r["cache_memory_bytes"]["window_ring_bytes"])
        + int(r["cache_memory_bytes"]["delta_state_bytes"])
        for _, r in ok_rows
    ]
    bb_vals = [int(r["cache_memory_bytes"]["backbone_o1_bytes"]) for _, r in ok_rows]
    ptr_vals = [int(r["cache_memory_bytes"]["pointer_table_bytes"]) for _, r in ok_rows]

    core_inv = (min(core_vals) == max(core_vals))
    bb_inv = (min(bb_vals) == max(bb_vals))
    ptr_inv = (min(ptr_vals) == max(ptr_vals))

    # Core conv + window_ring + delta_state (= backbone_o1_bytes) MUST ALWAYS be strictly O(1)!
    if not core_inv or not bb_inv:
        raise AssertionError(
            f"{variant_name}: backbone_o1_bytes (conv + window_ring + delta) is NOT O(1) across L! "
            f"values={dict(zip([l for l, _ in ok_rows], bb_vals))}"
        )
    # Under bounded_o1 / off pointer mode, pointer_table_bytes MUST ALSO be strictly O(1)!
    if spec.pointer_mode in ("bounded_o1", "off") and not ptr_inv:
        raise AssertionError(
            f"{variant_name} (pointer_mode={spec.pointer_mode}): pointer_table_bytes is NOT O(1) across L! "
            f"values={dict(zip([l for l, _ in ok_rows], ptr_vals))}"
        )

    l_min, r_min = ok_rows[0]
    l_max, r_max = ok_rows[-1]
    decode_slope_ratio = (
        float(r_max["decode_ms_per_tok_p50"]) / max(1e-9, float(r_min["decode_ms_per_tok_p50"]))
    )

    return {
        "applicable": True,
        "n_lengths": len(ok_rows),
        "min_length": int(l_min),
        "max_length": int(l_max),
        "core_recurrent_bytes": int(core_vals[0]),
        "core_recurrent_o1_invariant": bool(core_inv),
        "backbone_o1_bytes_min": int(min(bb_vals)),
        "backbone_o1_bytes_max": int(max(bb_vals)),
        "backbone_o1_invariant": bool(bb_inv),
        "pointer_table_bytes_min": int(min(ptr_vals)),
        "pointer_table_bytes_max": int(max(ptr_vals)),
        "pointer_table_o1_invariant": bool(ptr_inv),
        "decode_p50_ratio_lmax_over_lmin": round(decode_slope_ratio, 4),
    }


def build_crossover_summary(
    lengths: list[int],
    variants_data: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact latency, memory, and OOM crossover points vs `dense_sdpa_kv` plus
    megakernel / CUDAGraph speedups over `eager_incremental`.
    """
    dense_entry = variants_data.get("dense_sdpa_kv")
    dense_rows = dense_entry.get("by_length", {}) if isinstance(dense_entry, dict) else {}

    dense_oom_len: int | None = None
    for seq_len in lengths:
        r = dense_rows.get(str(seq_len))
        if isinstance(r, dict) and r.get("status") == "oom":
            dense_oom_len = int(seq_len)
            break

    vs_dense: dict[str, Any] = {}
    for vname, ventry in variants_data.items():
        if vname == "dense_sdpa_kv":
            continue
        spec = VARIANT_SPECS.get(vname)
        is_secant = bool(spec is not None and spec.semantic_mode in ("secant_rank4", "secant_rank8"))
        c_rows = ventry.get("by_length", {})
        per_len: dict[str, Any] = {}
        # B1: Compute ALL numerical crossovers STRICTLY from paired successful (`status == "ok"`) rows!
        # Dense OOM is tracked separately via `first_dense_oom_survival_length` and NEVER injects
        # fictitious numerical crossovers (e.g., peak_vram_crossover_length on CPU!).
        prefill_cross: int | None = None
        decode_cross: int | None = None
        resident_cache_cross: int | None = None
        logical_cache_cross: int | None = None
        hot_summary_cross: int | None = None
        vram_cross: int | None = None
        first_oom_survival: int | None = None

        for seq_len in lengths:
            sk = str(seq_len)
            cr = c_rows.get(sk)
            dr = dense_rows.get(sk)
            if not isinstance(cr, dict) or cr.get("status") != "ok":
                per_len[sk] = {"chord_status": cr.get("status") if isinstance(cr, dict) else "missing"}
                continue
            if not isinstance(dr, dict):
                per_len[sk] = {"chord_status": "ok", "dense_status": "missing"}
                continue
            if dr.get("status") in ("oom", "skipped_after_oom"):
                per_len[sk] = {
                    "chord_status": "ok",
                    "dense_status": dr.get("status"),
                    "chord_survives_dense_oom": True,
                }
                if first_oom_survival is None:
                    first_oom_survival = int(seq_len)
                continue
            if dr.get("status") != "ok":
                per_len[sk] = {"chord_status": "ok", "dense_status": dr.get("status")}
                continue

            pre_sp = float(dr["prefill_ms"]) / max(1e-9, float(cr["prefill_ms"]))
            dec_sp = float(dr["decode_ms_per_tok_p50"]) / max(1e-9, float(cr["decode_ms_per_tok_p50"]))
            dec_mean_sp = float(dr["decode_ms_per_tok_amortized"]) / max(1e-9, float(cr["decode_ms_per_tok_amortized"]))

            # B2: Base primary resident-cache crossover STRICTLY on allocated_resident_bytes!
            d_alloc = int(
                dr.get("allocated_resident_bytes", dr["cache_memory_bytes"].get("allocated_total_bytes", dr["cache_memory_bytes"]["total_bytes"]))
            )
            c_alloc = int(
                cr.get("allocated_resident_bytes", cr["cache_memory_bytes"].get("allocated_total_bytes", cr["cache_memory_bytes"]["total_bytes"]))
            )
            d_log = int(dr.get("logical_occupancy_bytes", dr["cache_memory_bytes"]["total_bytes"]))
            c_log = int(cr.get("logical_occupancy_bytes", cr["cache_memory_bytes"]["total_bytes"]))

            res_cache_rat = float(d_alloc) / max(1.0, float(c_alloc))
            log_cache_rat = float(d_log) / max(1.0, float(c_log))

            c_hot = cr.get("hot_summary_bytes")
            hot_cache_rat: float | None = None
            if is_secant and _is_strict_int(c_hot) and int(c_hot) > 0:
                hot_cache_rat = float(d_alloc) / float(int(c_hot))

            vram_rat = (
                float(dr["overall_peak_vram_mb"]) / max(1e-9, float(cr["overall_peak_vram_mb"]))
                if float(dr["overall_peak_vram_mb"]) > 0.0 and float(cr["overall_peak_vram_mb"]) > 0.0
                else None
            )

            if prefill_cross is None and pre_sp >= 1.0:
                prefill_cross = int(seq_len)
            if decode_cross is None and dec_sp >= 1.0:
                decode_cross = int(seq_len)
            if resident_cache_cross is None and res_cache_rat >= 1.0:
                resident_cache_cross = int(seq_len)
            if logical_cache_cross is None and log_cache_rat >= 1.0:
                logical_cache_cross = int(seq_len)
            if hot_summary_cross is None and hot_cache_rat is not None and hot_cache_rat >= 1.0:
                hot_summary_cross = int(seq_len)
            if vram_cross is None and vram_rat is not None and vram_rat >= 1.0:
                vram_cross = int(seq_len)

            per_len[sk] = {
                "chord_status": "ok",
                "dense_status": "ok",
                "prefill_speedup_vs_dense": round(pre_sp, 4),
                "decode_p50_speedup_vs_dense": round(dec_sp, 4),
                "decode_amortized_speedup_vs_dense": round(dec_mean_sp, 4),
                "resident_cache_compression_vs_dense": round(res_cache_rat, 4),
                "logical_cache_compression_vs_dense": round(log_cache_rat, 4),
                "hot_summary_compression_vs_dense": None if hot_cache_rat is None else round(hot_cache_rat, 4),
                "peak_vram_ratio_dense_over_chord": None if vram_rat is None else round(vram_rat, 4),
            }

        vs_dense[vname] = {
            "prefill_crossover_length": prefill_cross,
            "decode_crossover_length": decode_cross,
            "resident_cache_crossover_length": resident_cache_cross,
            "logical_cache_crossover_length": logical_cache_cross,
            "hot_summary_crossover_length": hot_summary_cross,
            "peak_vram_crossover_length": vram_cross,
            "first_dense_oom_survival_length": first_oom_survival,
            "by_length": per_len,
        }

    # Megakernel & CUDAGraph speedups vs Eager Incremental (explicitly requested in #183!)
    regime_speedups: dict[str, Any] = {}
    regime_pairs = (
        ("dense_exact_megakernel_vs_eager", "chord_dense_eager_exact", "chord_dense_megakernel_exact"),
        ("dense_exact_megakernel_cg_vs_eager", "chord_dense_eager_exact", "chord_dense_megakernel_cg_exact"),
        ("dense_exact_cg_vs_megakernel", "chord_dense_megakernel_exact", "chord_dense_megakernel_cg_exact"),
        ("clos3_exact_megakernel_vs_eager", "chord_clos3_eager_exact", "chord_clos3_megakernel_exact"),
        ("clos3_exact_megakernel_cg_vs_eager", "chord_clos3_eager_exact", "chord_clos3_megakernel_cg_exact"),
        ("clos3_exact_cg_vs_megakernel", "chord_clos3_megakernel_exact", "chord_clos3_megakernel_cg_exact"),
    )
    for label, base_v, fast_v in regime_pairs:
        if base_v not in variants_data or fast_v not in variants_data:
            continue
        b_rows = variants_data[base_v].get("by_length", {})
        f_rows = variants_data[fast_v].get("by_length", {})
        per_l: dict[str, Any] = {}
        for seq_len in lengths:
            sk = str(seq_len)
            br, fr = b_rows.get(sk), f_rows.get(sk)
            if isinstance(br, dict) and isinstance(fr, dict) and br.get("status") == "ok" and fr.get("status") == "ok":
                per_l[sk] = {
                    "prefill_speedup": round(float(br["prefill_ms"]) / max(1e-9, float(fr["prefill_ms"])), 4),
                    "decode_p50_speedup": round(
                        float(br["decode_ms_per_tok_p50"]) / max(1e-9, float(fr["decode_ms_per_tok_p50"])), 4
                    ),
                    "decode_amortized_speedup": round(
                        float(br["decode_ms_per_tok_amortized"]) / max(1e-9, float(fr["decode_ms_per_tok_amortized"])),
                        4,
                    ),
                }
        if per_l:
            regime_speedups[label] = per_l

    return {
        "dense_oom_length": dense_oom_len,
        "vs_dense": vs_dense,
        "regime_speedups": regime_speedups,
    }


def format_summary_table(report: dict[str, Any]) -> str:
    """Render a concise Markdown head-to-head summary table for stdout logging."""
    lengths = report["config"]["lengths"]
    variants = report["variants"]
    lines = [
        f"=== Chord v6.7 Inference Scaling Benchmark ({report['config']['preset']}, "
        f"{report['environment']['device_name']}, dtype={report['config']['dtype']}) ===",
        "| Variant | Params | Greedy Parity | Max Logit Diff | L | Prefill ms (tok/s) | Decode p50/p95 ms (tok/s) | Alloc/Log Cache KB (Alloc B/tok) | Peak VRAM MB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vname, ventry in variants.items():
        params = ventry["param_count"]
        pa = ventry.get("parity_audit") if isinstance(ventry.get("parity_audit"), dict) else {}
        g_raw = pa.get("greedy_token_match_rate")
        m_raw = pa.get("max_logit_abs_diff")
        g_str = f"{float(g_raw):.4f}" if _is_finite_real(g_raw) else "—"
        m_str = f"{float(m_raw):.2e}" if _is_finite_real(m_raw) else "—"
        by_len = ventry.get("by_length", {})
        for seq_len in lengths:
            r = by_len.get(str(seq_len), {})
            st = r.get("status", "missing")
            if st != "ok":
                lines.append(
                    f"| {vname} | {params:,} | {g_str} | {m_str} | {seq_len} | {st.upper()} | — | — | — |"
                )
            else:
                alloc_kb = float(r["allocated_resident_bytes"]) / 1024.0
                log_kb = float(r["logical_occupancy_bytes"]) / 1024.0
                bpt = float(r["allocated_bytes_per_token"])
                lines.append(
                    f"| {vname} | {params:,} | {g_str} | {m_str} | {seq_len} | "
                    f"{r['prefill_ms']:.2f} ({r['prefill_tok_per_s']:,.0f}) | "
                    f"{r['decode_ms_per_tok_p50']:.3f}/{r['decode_ms_per_tok_p95']:.3f} "
                    f"({r['decode_tok_per_s_p50']:,.0f}) | "
                    f"{alloc_kb:,.1f}/{log_kb:,.1f} ({bpt:.1f}) | {r['overall_peak_vram_mb']:.1f} |"
                )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 7. Strict Resume / Fingerprint & Tamper Validation
# ---------------------------------------------------------------------------

_ENV_RESUME_MATCH_KEYS = (
    "device",
    "device_name",
    "cuda_available",
    "torch",
    "bench_script_sha256",
    "models_chord_v67_sha256",
    "inference_chord_v67_sha256",
)


def _config_fingerprint(cfg: dict[str, Any]) -> str:
    stable = copy.deepcopy(cfg)
    stable.pop("out_path", None)
    blob = json.dumps(stable, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _expected_param_count_for_variant(spec: VariantSpec, expected_models: dict[str, Any]) -> int | None:
    if not expected_models:
        return None
    if spec.family == "dense":
        dm = expected_models.get("dense_transformer")
        return int(dm["dense_params"]) if isinstance(dm, dict) and "dense_params" in dm else None
    key = "chord_v67_clos3_sem" if spec.semantic_proj_mode == "clos3" else "chord_v67_dense_sem"
    cm = expected_models.get(key)
    return int(cm["params"]) if isinstance(cm, dict) and "params" in cm else None


def validate_loaded_report(
    raw: dict[str, Any],
    *,
    config: dict[str, Any],
    environment: dict[str, Any],
    expected_models: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed deep structural, environment/hash, & invariant validation of a resumed JSON report (B6)."""
    fp = _config_fingerprint(config)
    if not isinstance(raw, dict):
        raise ValueError("Corrupt report: root must be a JSON object")
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Cannot resume report: schema_version={raw.get('schema_version')!r} != {SCHEMA_VERSION!r}"
        )
    if raw.get("config_fingerprint") != fp:
        raise ValueError(
            "Cannot resume report: config fingerprint mismatch (different preset/lengths/seed/dtype/variants)"
        )
    raw_cfg = raw.get("config")
    if not isinstance(raw_cfg, dict) or _config_fingerprint(raw_cfg) != fp:
        raise ValueError("Cannot resume report: stored config does not match config_fingerprint")

    # B6: Validate environment identity & source-file SHA-256 hashes on resume!
    raw_env = raw.get("environment")
    if not isinstance(raw_env, dict):
        raise ValueError("Cannot resume report: missing or invalid 'environment' dict")
    env_keys = list(_ENV_RESUME_MATCH_KEYS)
    if environment.get("cuda_available"):
        env_keys.append("cuda_capability")
    for ek in env_keys:
        if raw_env.get(ek) != environment.get(ek):
            raise ValueError(
                f"Cannot resume report: environment[{ek!r}] mismatch "
                f"(cached={raw_env.get(ek)!r} != current={environment.get(ek)!r}). Pass --overwrite to start fresh."
            )

    if expected_models:
        raw_models = raw.get("models")
        if raw_models and raw_models != expected_models:
            raise ValueError("Cannot resume report: stored 'models' metadata differs from expected architecture")

    raw_variants = raw.get("variants")
    if not isinstance(raw_variants, dict):
        raise ValueError("Corrupt report: missing 'variants' dict")

    allowed_variants = set(config.get("variants", []))
    allowed_lengths = [int(x) for x in config.get("lengths", [])]
    allowed_len_keys = {str(x) for x in allowed_lengths}
    cfg_n_warmup = int(config.get("n_warmup", 0))
    cfg_n_decode = int(config.get("n_decode", 1))
    cfg_batch = int(config.get("batch_size", 1))
    cfg_dtype = str(config.get("dtype", "fp32"))

    for vname, ventry in raw_variants.items():
        if vname not in allowed_variants or vname not in VARIANT_SPECS:
            raise ValueError(f"Cannot resume report: unexpected variant {vname!r}")
        if not isinstance(ventry, dict):
            raise ValueError(f"Corrupt report: variant {vname!r} entry must be dict")
        spec = VARIANT_SPECS[vname]
        if ventry.get("spec") != dataclasses.asdict(spec):
            raise ValueError(f"Cannot resume report: variant {vname!r} spec tampered/mismatched")
        pc = ventry.get("param_count")
        if not _is_strict_int(pc) or pc <= 0:
            raise ValueError(f"Corrupt report: variant {vname!r} invalid param_count={pc!r}")
        exp_pc = _expected_param_count_for_variant(spec, expected_models or {})
        if exp_pc is not None and pc != exp_pc:
            raise ValueError(
                f"Cannot resume report: variant {vname!r} param_count={pc} != expected {exp_pc}"
            )

        # Validate cached parity_audit (B3 + B5)
        pa = ventry.get("parity_audit")
        if pa is not None:
            if not isinstance(pa, dict):
                raise ValueError(f"Corrupt report: variant {vname!r} parity_audit must be dict or None")
            if pa.get("passed") is not True:
                raise ValueError(f"Cannot resume report: variant {vname!r} cached parity_audit did not pass")
            for k in ("max_logit_abs_diff", "mean_logit_abs_diff"):
                if not _is_finite_real(pa.get(k)) or float(pa[k]) < 0.0:
                    raise ValueError(f"Corrupt report: {vname} parity_audit[{k!r}] invalid: {pa.get(k)!r}")
            if float(pa["mean_logit_abs_diff"]) > float(pa["max_logit_abs_diff"]) + 1e-9:
                raise ValueError(f"Corrupt report: {vname} mean_logit_abs_diff > max_logit_abs_diff")
            for rk in (
                "greedy_token_match_rate",
                "autoregressive_rollout_match_rate",
                "certified_top1_rate",
                "certified_early_stop_rate",
                "exhaustive_exact_fallback_rate",
                "page_skip_rate",
            ):
                rv = pa.get(rk)
                if not _is_finite_real(rv) or not (0.0 <= float(rv) <= 1.0):
                    raise ValueError(f"Corrupt report: {vname} parity_audit[{rk!r}] out of [0,1]: {rv!r}")
            if float(pa["certified_early_stop_rate"]) + float(pa["exhaustive_exact_fallback_rate"]) > 1.0 + 1e-5:
                raise ValueError(
                    f"Corrupt report: {vname} parity_audit early_stop + exhaustive_fallback > 1.0"
                )
            if not _is_strict_int(pa.get("certified_top1_violations", 0)) or int(pa.get("certified_top1_violations", 0)) != 0:
                raise ValueError(f"Cannot resume report: {vname} has certified_top1_violations != 0")
            # Enforce canonical parity-regime policy symmetrically on ALL cached variants (B3)
            exp_regime, exp_exact_cert, exp_passed, policy_reason = _evaluate_parity_policy(
                spec,
                dtype_str=cfg_dtype,
                max_abs_diff=float(pa["max_logit_abs_diff"]),
                greedy_match_rate=float(pa["greedy_token_match_rate"]),
                ar_greedy_match_rate=float(pa["autoregressive_rollout_match_rate"]),
                cert_top1_violations=int(pa.get("certified_top1_violations", 0)),
            )
            if pa.get("parity_regime") != exp_regime:
                raise ValueError(
                    f"Corrupt report: {vname} parity_regime={pa.get('parity_regime')!r} != expected {exp_regime!r}"
                )
            if pa.get("exact_parity_certified") is not exp_exact_cert:
                raise ValueError(
                    f"Corrupt report: {vname} exact_parity_certified={pa.get('exact_parity_certified')!r} != "
                    f"expected {exp_exact_cert!r}"
                )
            if not exp_passed:
                raise ValueError(
                    f"Cannot resume report: {vname} [{exp_regime}] cached parity violates thresholds ({policy_reason})"
                )
            validate_cache_memory_bytes(pa.get("cache_memory_bytes_at_parity"), spec)

        # Validate cached by_length entries
        by_len = ventry.get("by_length")
        if not isinstance(by_len, dict):
            raise ValueError(f"Corrupt report: variant {vname!r} missing 'by_length' dict")
        for sk in by_len:
            if sk not in allowed_len_keys:
                raise ValueError(f"Cannot resume report: unexpected length key {sk!r} in {vname}")
        for seq_len in allowed_lengths:
            sk = str(seq_len)
            if sk not in by_len:
                continue
            row = by_len[sk]
            if not isinstance(row, dict):
                raise ValueError(f"Corrupt report: {vname}[{sk}] must be dict")
            st = row.get("status")
            if st not in ("ok", "oom", "skipped_after_oom"):
                raise ValueError(f"Corrupt report: {vname}[{sk}] invalid status={st!r}")
            if row.get("length") != seq_len:
                raise ValueError(f"Corrupt report: {vname}[{sk}] length field {row.get('length')!r} != {seq_len}")
            if st == "oom":
                if row.get("oom") is not True:
                    raise ValueError(f"Corrupt report: {vname}[{sk}] status='oom' requires oom=True")
            elif st == "skipped_after_oom":
                if row.get("oom") is not True:
                    raise ValueError(f"Corrupt report: {vname}[{sk}] skipped_after_oom requires oom=True")
                thr = row.get("oom_threshold_length")
                if not _is_strict_int(thr) or thr >= seq_len or by_len.get(str(thr), {}).get("status") != "oom":
                    raise ValueError(
                        f"Corrupt report: {vname}[{sk}] skipped_after_oom references invalid threshold {thr!r}"
                    )
            else:
                if row.get("oom") is not False:
                    raise ValueError(f"Corrupt report: {vname}[{sk}] status='ok' requires oom=False")
                if row.get("batch_size") != cfg_batch or row.get("n_decode") != cfg_n_decode:
                    raise ValueError(f"Corrupt report: {vname}[{sk}] batch_size/n_decode mismatch")
                for mk in (
                    "prefill_ms",
                    "prefill_tok_per_s",
                    "decode_ms_per_tok_p50",
                    "decode_ms_per_tok_p95",
                    "decode_ms_per_tok_p99",
                    "decode_ms_per_tok_mean",
                    "decode_ms_per_tok_amortized",
                    "decode_tok_per_s_p50",
                    "decode_tok_per_s_mean",
                ):
                    if not _is_finite_real(row.get(mk)) or float(row[mk]) <= 0.0:
                        raise ValueError(f"Corrupt report: {vname}[{sk}][{mk!r}] must be > 0, got {row.get(mk)!r}")
                p50 = float(row["decode_ms_per_tok_p50"])
                p95 = float(row["decode_ms_per_tok_p95"])
                p99 = float(row["decode_ms_per_tok_p99"])
                if not (p50 <= p95 + 1e-4 and p95 <= p99 + 1e-4):
                    raise ValueError(
                        f"Corrupt report: {vname}[{sk}] non-monotone decode percentiles p50={p50}, p95={p95}, p99={p99}"
                    )
                for vk in (
                    "base_model_vram_mb",
                    "prefill_peak_vram_mb",
                    "warmup_capture_peak_vram_mb",
                    "steady_decode_peak_vram_mb",
                    "overall_peak_vram_mb",
                    "overall_peak_reserved_vram_mb",
                ):
                    if not _is_finite_real(row.get(vk)) or float(row[vk]) < 0.0:
                        raise ValueError(f"Corrupt report: {vname}[{sk}][{vk!r}] invalid: {row.get(vk)!r}")
                cb = validate_cache_memory_bytes(row.get("cache_memory_bytes"), spec)
                if row.get("logical_occupancy_bytes") != cb["total_bytes"]:
                    raise ValueError(f"Corrupt report: {vname}[{sk}] logical_occupancy_bytes mismatch")
                if row.get("allocated_resident_bytes") != cb["allocated_total_bytes"]:
                    raise ValueError(f"Corrupt report: {vname}[{sk}] allocated_resident_bytes mismatch")
                exp_hot = _hot_summary_bytes_for_spec(cb, spec)
                if row.get("hot_summary_bytes") != exp_hot:
                    raise ValueError(
                        f"Corrupt report: {vname}[{sk}] hot_summary_bytes={row.get('hot_summary_bytes')!r} != {exp_hot!r}"
                    )
                for rk in ("certified_top1_rate", "certified_early_stop_rate", "exhaustive_exact_fallback_rate", "page_skip_rate"):
                    rv = row.get(rk)
                    if not _is_finite_real(rv) or not (0.0 <= float(rv) <= 1.0):
                        raise ValueError(f"Corrupt report: {vname}[{sk}][{rk!r}] out of [0,1]: {rv!r}")
                if float(row["certified_early_stop_rate"]) + float(row["exhaustive_exact_fallback_rate"]) > 1.0 + 1e-5:
                    raise ValueError(f"Corrupt report: {vname}[{sk}] early_stop + exhaustive_fallback > 1.0")
                if not _is_finite_real(row.get("mean_pages_opened")) or not _is_finite_real(row.get("mean_pages_total")):
                    raise ValueError(f"Corrupt report: {vname}[{sk}] invalid page telemetry")
                if float(row["mean_pages_opened"]) < 0.0 or float(row["mean_pages_opened"]) > float(row["mean_pages_total"]) + 1e-4:
                    raise ValueError(f"Corrupt report: {vname}[{sk}] mean_pages_opened > mean_pages_total")
                if spec.family == "chord_v67":
                    uk = bool(row.get("used_cuda_kernels", False))
                    ug = bool(row.get("used_cuda_graph", False))
                    if spec.backend == "eager" and (uk or ug):
                        raise ValueError(f"Corrupt report: {vname}[{sk}] eager row has CUDA flags set")
                    if spec.backend == "megakernel" and (not uk or ug):
                        raise ValueError(f"Corrupt report: {vname}[{sk}] megakernel row has invalid backend flags")
                    if spec.backend == "megakernel_cudagraph":
                        min_rep = cfg_n_decode if cfg_n_warmup >= 1 else max(0, cfg_n_decode - 1)
                        if (not uk) or (not ug) or int(row.get("cuda_graph_replays", 0)) < min_rep:
                            raise ValueError(
                                f"Corrupt report: {vname}[{sk}] megakernel_cudagraph row failed CUDA graph checks"
                            )

        # Verify O(1) backbone audit consistency whenever present
        if ventry.get("o1_backbone_audit") is not None:
            recomputed = audit_o1_backbone_invariance(vname, spec, by_len)
            if ventry["o1_backbone_audit"] != recomputed:
                raise ValueError(f"Corrupt report: {vname} o1_backbone_audit mismatches by_length rows")

    return raw


def load_or_init_report(
    out_path: Path,
    *,
    config: dict[str, Any],
    environment: dict[str, Any],
    overwrite: bool,
    expected_models: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fp = _config_fingerprint(config)
    if out_path.exists() and not overwrite:
        raw = json.loads(out_path.read_text(encoding="utf-8"))
        return validate_loaded_report(
            raw, config=config, environment=environment, expected_models=expected_models
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "config_fingerprint": fp,
        "config": config,
        "environment": environment,
        "models": expected_models or {},
        "variants": {},
        "crossover_summary": {},
        "completed": False,
    }


def _collect_environment(device: torch.device) -> dict[str, Any]:
    env: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "device_name": "CPU",
        "cuda_available": bool(torch.cuda.is_available()),
        "bench_script_sha256": file_sha256(Path(__file__).resolve()),
        "models_chord_v67_sha256": file_sha256(V67_DIR / "models_chord_v67.py"),
        "inference_chord_v67_sha256": file_sha256(V67_DIR / "inference_chord_v67.py"),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env["device_name"] = str(props.name)
        env["cuda_capability"] = f"{props.major}.{props.minor}"
        env["total_vram_mb"] = round(float(props.total_memory) / (1024.0 * 1024.0), 2)
    return env


# ---------------------------------------------------------------------------
# 8. Main Benchmark Orchestrator
# ---------------------------------------------------------------------------

def parse_lengths(spec: str | None, default_lengths: tuple[int, ...]) -> list[int]:
    if spec is None or not str(spec).strip():
        return list(default_lengths)
    parts = [p.strip() for p in str(spec).split(",") if p.strip()]
    if not parts:
        raise ValueError("lengths cannot be empty")
    vals: list[int] = []
    for p in parts:
        try:
            iv = int(p)
        except ValueError as exc:
            raise ValueError(f"Invalid integer length {p!r}") from exc
        if iv <= 0:
            raise ValueError(f"Length must be positive, got {iv}")
        vals.append(iv)
    if len(set(vals)) != len(vals):
        raise ValueError(f"Duplicate context lengths in {vals}")
    return sorted(vals)


def parse_variants(spec: str | None, *, device: torch.device, smoke: bool) -> list[str]:
    if spec is None or str(spec).strip().lower() in ("", "auto", "default"):
        if device.type == "cuda":
            return list(DEFAULT_CUDA_SMOKE_VARIANTS if smoke else DEFAULT_CUDA_FULL_VARIANTS)
        return list(DEFAULT_CPU_VARIANTS)
    if str(spec).strip().lower() == "all":
        return [name for name, vs in VARIANT_SPECS.items() if (device.type == "cuda" or not vs.requires_cuda)]
    names = [p.strip() for p in str(spec).split(",") if p.strip()]
    if not names:
        raise ValueError("variants cannot be empty")
    seen: set[str] = set()
    out: list[str] = []
    for n in names:
        if n not in VARIANT_SPECS:
            raise ValueError(f"Unknown variant {n!r}; valid choices: {sorted(VARIANT_SPECS)}")
        if n in seen:
            raise ValueError(f"Duplicate variant {n!r}")
        if VARIANT_SPECS[n].requires_cuda and device.type != "cuda":
            raise ValueError(f"Variant {n!r} requires CUDA, but active device is {device}")
        seen.add(n)
        out.append(n)
    return out


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device explicitly requested, but torch.cuda.is_available() is False")

    preset_name = "smoke" if args.smoke else str(args.preset)
    if preset_name not in INFERENCE_PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; expected one of {tuple(INFERENCE_PRESETS)}")
    preset = INFERENCE_PRESETS[preset_name]

    dtype = resolve_dtype(args.dtype, device)
    lengths = parse_lengths(args.lengths, preset.lengths)
    variant_names = parse_variants(args.variants, device=device, smoke=bool(args.smoke))

    vocab = _require_pos_int(preset.vocab if args.vocab is None else args.vocab, "vocab")
    dim = _require_pos_int(preset.dim if args.dim is None else args.dim, "dim")
    depth = _require_pos_int(preset.depth if args.depth is None else args.depth, "depth")
    n_heads = _require_pos_int(preset.n_heads if args.n_heads is None else args.n_heads, "n_heads")
    window = _require_pos_int(preset.window if args.window is None else args.window, "window")
    batch_size = _require_pos_int(preset.batch_size if args.batch_size is None else args.batch_size, "batch_size")
    n_warmup = _require_nonneg_int(preset.n_warmup if args.n_warmup is None else args.n_warmup, "n_warmup")
    n_decode = _require_pos_int(preset.n_decode if args.n_decode is None else args.n_decode, "n_decode")
    prefill_runs = _require_pos_int(
        preset.prefill_runs if args.prefill_runs is None else args.prefill_runs, "prefill_runs"
    )
    seed = _require_nonneg_int(args.seed, "seed")
    eps_tol: float | None = None if args.eps_tol is None else _require_nonneg_finite(args.eps_tol, "eps_tol")
    pointer_capacity = _require_pos_int(
        preset.pointer_capacity if args.pointer_capacity is None else args.pointer_capacity,
        "pointer_capacity",
    )

    # Adv 4: Fail-closed upfront parameter & dtype compatibility validation
    if pointer_capacity < 16:
        raise ValueError(f"pointer_capacity must be >= 16 (matching ChordV67InferenceEngine), got {pointer_capacity}")
    has_chord_variants = any(VARIANT_SPECS[vn].family == "chord_v67" for vn in variant_names)
    has_mk_variants = any(VARIANT_SPECS[vn].backend in ("megakernel", "megakernel_cudagraph") for vn in variant_names)
    if has_chord_variants and dtype == torch.bfloat16:
        raise ValueError("ChordV67InferenceEngine supports 'fp32' and 'fp16' (not 'bf16'); pass --dtype fp16 or fp32")
    if has_mk_variants and window > 64:
        raise ValueError(f"SM 7.5 fused megakernel variants require window <= 64, got window={window}")
    if vocab > int(v66.MAX_VOCAB):
        raise ValueError(f"vocab={vocab} exceeds v66.MAX_VOCAB={v66.MAX_VOCAB}")
    if dim % n_heads != 0 or (dim // n_heads) % 2 != 0:
        raise ValueError(f"dim={dim} must be divisible by 2 * n_heads={2 * n_heads}")

    parity_prefix_len = min(int(preset.parity_prefix_len), max(lengths))
    parity_decode_steps = int(preset.parity_decode_steps)
    required_max_len = max(
        max(lengths) + n_warmup + n_decode + 32,
        parity_prefix_len + parity_decode_steps + 16,
    )
    if required_max_len >= int(v66.MAX_SEQ_LEN):
        raise ValueError(f"required_max_len={required_max_len} >= v66.MAX_SEQ_LEN={v66.MAX_SEQ_LEN}")

    # Determine semantic head dims cleanly when dim is overridden
    sem_d_mem = min(int(preset.semantic_d_mem), dim // n_heads)
    if dim % sem_d_mem != 0:
        sem_d_mem = dim // n_heads
    sem_k_reads = dim // sem_d_mem
    vis_dim = min(int(preset.vis_dim), dim)

    # Exact meta-device param counts for ChordV67 (dense-sem & clos3-sem) and parameter-matched Dense
    with torch.device("meta"):
        meta_dense_sem = m67.ChordV67(
            vocab=vocab,
            dim=dim,
            depth=depth,
            n_heads=n_heads,
            max_len=required_max_len,
            tie_embeddings=True,
            window=window,
            chunk_size=preset.chunk_size,
            enable_vision=False,
            vis_dim=vis_dim,
            enable_semantic_head=True,
            semantic_k_reads=sem_k_reads,
            semantic_d_mem=sem_d_mem,
            semantic_page_size=preset.semantic_page_size,
            semantic_proj_mode="dense",
        )
        meta_clos3_sem = m67.ChordV67(
            vocab=vocab,
            dim=dim,
            depth=depth,
            n_heads=n_heads,
            max_len=required_max_len,
            tie_embeddings=True,
            window=window,
            chunk_size=preset.chunk_size,
            enable_vision=False,
            vis_dim=vis_dim,
            enable_semantic_head=True,
            semantic_k_reads=sem_k_reads,
            semantic_d_mem=sem_d_mem,
            semantic_page_size=preset.semantic_page_size,
            semantic_proj_mode="clos3",
        )
        chord_dense_params = count_unique_params(meta_dense_sem)
        chord_clos3_params = count_unique_params(meta_clos3_sem)

    dense_cfg = match_dense_config_to_chord(
        chord_dense_params,
        vocab=vocab,
        chord_dim=dim,
        chord_depth=depth,
        chord_n_heads=n_heads,
        match_mode=str(args.dense_match_mode),
        tie_embeddings=True,
    )

    config: dict[str, Any] = {
        "preset": preset_name,
        "smoke": bool(args.smoke),
        "dtype": dtype_name(dtype),
        "device_type": device.type,
        "seed": seed,
        "vocab": vocab,
        "dim": dim,
        "depth": depth,
        "n_heads": n_heads,
        "window": window,
        "chunk_size": int(preset.chunk_size),
        "semantic_k_reads": sem_k_reads,
        "semantic_d_mem": sem_d_mem,
        "semantic_page_size": int(preset.semantic_page_size),
        "vis_dim": vis_dim,
        "required_max_len": required_max_len,
        "lengths": lengths,
        "batch_size": batch_size,
        "n_warmup": n_warmup,
        "n_decode": n_decode,
        "prefill_runs": prefill_runs,
        "parity_prefix_len": parity_prefix_len,
        "parity_decode_steps": parity_decode_steps,
        "pointer_capacity": pointer_capacity,
        "eps_tol": eps_tol,
        "dense_match_mode": str(args.dense_match_mode),
        "variants": variant_names,
        "out_path": str(args.out),
    }

    environment = _collect_environment(device)
    expected_models = {
        "chord_v67_dense_sem": {
            "params": chord_dense_params,
            "dim": dim,
            "depth": depth,
            "n_heads": n_heads,
            "window": window,
            "semantic_proj_mode": "dense",
            "semantic_k_reads": sem_k_reads,
            "semantic_d_mem": sem_d_mem,
            "semantic_page_size": int(preset.semantic_page_size),
        },
        "chord_v67_clos3_sem": {
            "params": chord_clos3_params,
            "dim": dim,
            "depth": depth,
            "n_heads": n_heads,
            "window": window,
            "semantic_proj_mode": "clos3",
            "semantic_k_reads": sem_k_reads,
            "semantic_d_mem": sem_d_mem,
            "semantic_page_size": int(preset.semantic_page_size),
        },
        "dense_transformer": dense_cfg,
    }
    out_path = Path(args.out).resolve()
    report = load_or_init_report(
        out_path,
        config=config,
        environment=environment,
        overwrite=bool(args.overwrite),
        expected_models=expected_models,
    )
    report["models"] = expected_models

    # Group variants by underlying model weights so identical weights are built once and shared for
    # eager-vs-megakernel parity while keeping peak VRAM clean across model families!
    family_groups: list[tuple[str, list[str]]] = []
    for grp_key in ("dense", "chord_dense", "chord_clos3"):
        grp_vars = [
            vn for vn in variant_names
            if (
                (grp_key == "dense" and VARIANT_SPECS[vn].family == "dense")
                or (grp_key == "chord_dense" and VARIANT_SPECS[vn].family == "chord_v67" and VARIANT_SPECS[vn].semantic_proj_mode == "dense")
                or (grp_key == "chord_clos3" and VARIANT_SPECS[vn].family == "chord_v67" and VARIANT_SPECS[vn].semantic_proj_mode == "clos3")
            )
        ]
        if grp_vars:
            family_groups.append((grp_key, grp_vars))

    for grp_key, grp_vars in family_groups:
        # B6: Recompute missing `o1_backbone_audit` on resumed completed variants before skipping group!
        for vn in grp_vars:
            if vn in report["variants"]:
                ve = report["variants"][vn]
                if (
                    isinstance(ve.get("parity_audit"), dict)
                    and all(str(l) in ve.get("by_length", {}) for l in lengths)
                    and ve.get("o1_backbone_audit") is None
                ):
                    ve["o1_backbone_audit"] = audit_o1_backbone_invariance(
                        vn, VARIANT_SPECS[vn], ve["by_length"]
                    )
                    atomic_write_json(out_path, report)

        # Check if all variants in this group are already complete from a valid resume checkpoint
        all_group_done = all(
            (vn in report["variants"])
            and isinstance(report["variants"][vn].get("parity_audit"), dict)
            and isinstance(report["variants"][vn].get("o1_backbone_audit"), dict)
            and all(str(l) in report["variants"][vn].get("by_length", {}) for l in lengths)
            for vn in grp_vars
        )
        if all_group_done:
            continue

        # Construct model for this group
        model: nn.Module
        exc_info: dict[str, float] = {}
        if grp_key == "dense":
            model = build_dense_model(
                dense_cfg, max_len=required_max_len, seed=seed, device=device, dtype=dtype
            )
            model_params = count_unique_params(model)
            if model_params != int(dense_cfg["dense_params"]):
                raise AssertionError(f"Dense param mismatch: {model_params} != {dense_cfg['dense_params']}")
        elif grp_key == "chord_dense":
            model, exc_info = build_chord_v67_model(
                vocab=vocab,
                dim=dim,
                depth=depth,
                n_heads=n_heads,
                max_len=required_max_len,
                window=window,
                chunk_size=int(preset.chunk_size),
                semantic_k_reads=sem_k_reads,
                semantic_d_mem=sem_d_mem,
                semantic_page_size=int(preset.semantic_page_size),
                vis_dim=vis_dim,
                semantic_proj_mode="dense",
                seed=seed + 17,
                device=device,
                dtype=dtype,
            )
            model_params = count_unique_params(model)
        else:
            model, exc_info = build_chord_v67_model(
                vocab=vocab,
                dim=dim,
                depth=depth,
                n_heads=n_heads,
                max_len=required_max_len,
                window=window,
                chunk_size=int(preset.chunk_size),
                semantic_k_reads=sem_k_reads,
                semantic_d_mem=sem_d_mem,
                semantic_page_size=int(preset.semantic_page_size),
                vis_dim=vis_dim,
                semantic_proj_mode="clos3",
                seed=seed + 101,
                device=device,
                dtype=dtype,
            )
            model_params = count_unique_params(model)

        # Ensure eager exact runs first within a Chord group so megakernel parity has eager_ref_logits
        ordered_vars = sorted(
            grp_vars,
            key=lambda vn: (0 if (VARIANT_SPECS[vn].backend == "eager" and VARIANT_SPECS[vn].semantic_mode == "exact") else 1),
        )
        eager_exact_logits: torch.Tensor | None = None

        try:
            for vname in ordered_vars:
                spec = VARIANT_SPECS[vname]
                ventry = report["variants"].setdefault(
                    vname,
                    {
                        "spec": dataclasses.asdict(spec),
                        "param_count": int(model_params),
                        "semantic_excitation": exc_info,
                        "parity_audit": None,
                        "o1_backbone_audit": None,
                        "by_length": {},
                    },
                )

                # Parity audit (always run if not cached, or if we need eager_exact_logits for megakernel comparison)
                need_eager_logits = (
                    spec.family == "chord_v67"
                    and spec.backend == "eager"
                    and spec.semantic_mode == "exact"
                    and any(VARIANT_SPECS[ov].backend != "eager" for ov in ordered_vars)
                )
                if ventry.get("parity_audit") is None or (need_eager_logits and eager_exact_logits is None):
                    ref_for_this = (
                        eager_exact_logits
                        if (spec.family == "chord_v67" and spec.semantic_mode == "exact" and spec.backend != "eager")
                        else None
                    )
                    audit, inc_logits = run_parity_audit(
                        model,
                        spec,
                        prefix_len=parity_prefix_len,
                        n_decode=parity_decode_steps,
                        batch_size=batch_size,
                        vocab=vocab,
                        seed=seed,
                        device=device,
                        dtype=dtype,
                        pointer_capacity=pointer_capacity,
                        eps_tol=eps_tol,
                        eager_ref_logits=ref_for_this,
                    )
                    ventry["parity_audit"] = audit
                    if spec.family == "chord_v67" and spec.backend == "eager" and spec.semantic_mode == "exact":
                        eager_exact_logits = inc_logits
                    atomic_write_json(out_path, report)

                # Length scaling sweep (handles OOM gracefully and checkpoints after EVERY length!)
                oom_hit_len: int | None = None
                for seq_len in lengths:
                    sk = str(seq_len)
                    if sk in ventry["by_length"]:
                        if ventry["by_length"][sk].get("status") == "oom":
                            oom_hit_len = seq_len
                        continue
                    if oom_hit_len is not None:
                        ventry["by_length"][sk] = {
                            "status": "skipped_after_oom",
                            "oom": True,
                            "oom_threshold_length": int(oom_hit_len),
                            "length": int(seq_len),
                        }
                        atomic_write_json(out_path, report)
                        continue

                    row = run_length_benchmark(
                        model,
                        spec,
                        seq_len=seq_len,
                        batch_size=batch_size,
                        n_warmup=n_warmup,
                        n_decode=n_decode,
                        prefill_runs=prefill_runs,
                        vocab=vocab,
                        seed=seed,
                        device=device,
                        dtype=dtype,
                        pointer_capacity=pointer_capacity,
                        eps_tol=eps_tol,
                    )
                    ventry["by_length"][sk] = row
                    if row.get("status") == "oom":
                        oom_hit_len = seq_len
                    atomic_write_json(out_path, report)

                ventry["o1_backbone_audit"] = audit_o1_backbone_invariance(vname, spec, ventry["by_length"])
                atomic_write_json(out_path, report)
        finally:
            del model
            del eager_exact_logits
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # B6: Final fail-closed completeness check before setting completed=True!
    for vn in variant_names:
        ve = report["variants"].get(vn)
        if (
            not isinstance(ve, dict)
            or not isinstance(ve.get("parity_audit"), dict)
            or ve["parity_audit"].get("passed") is not True
            or not isinstance(ve.get("o1_backbone_audit"), dict)
            or not all(str(l) in ve.get("by_length", {}) for l in lengths)
        ):
            raise RuntimeError(f"Incomplete benchmark report for variant {vn!r} before finalization")
    report["crossover_summary"] = build_crossover_summary(lengths, report["variants"])
    report["completed"] = True
    atomic_write_json(out_path, report)
    return report


# ---------------------------------------------------------------------------
# 9. Comprehensive Self-Test (Dense Parity, Matcher, Crossover, OOM, Resume, + Chord E2E)
# ---------------------------------------------------------------------------

def run_self_test(*, dense_only: bool = False) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    results: dict[str, Any] = {"device": str(device), "dense_only": bool(dense_only)}

    # 1. Exact Dense parameter matching verification across all presets
    for pname in ("smoke", "t4_standard", "t4_nano"):
        p = INFERENCE_PRESETS[pname]
        with torch.device("meta"):
            mc = m67.ChordV67(
                vocab=p.vocab,
                dim=p.dim,
                depth=p.depth,
                n_heads=p.n_heads,
                max_len=max(p.lengths) + 128,
                window=p.window,
                chunk_size=p.chunk_size,
                enable_vision=False,
                vis_dim=p.vis_dim,
                enable_semantic_head=True,
                semantic_k_reads=p.semantic_k_reads,
                semantic_d_mem=p.semantic_d_mem,
                semantic_page_size=p.semantic_page_size,
                semantic_proj_mode="dense",
            )
            c_params = count_unique_params(mc)
        dcfg = match_dense_config_to_chord(
            c_params,
            vocab=p.vocab,
            chord_dim=p.dim,
            chord_depth=p.depth,
            chord_n_heads=p.n_heads,
        )
        tol_rel = 0.05 if pname == "smoke" else 0.02
        if float(dcfg["rel_param_diff"]) > tol_rel:
            raise AssertionError(f"Preset {pname}: dense rel_param_diff={dcfg['rel_param_diff']} > {tol_rel}")
    results["param_matching_passed"] = True

    # 2. DenseTransformerInferenceEngine exact parity + cache byte accounting
    dcfg_sm = {
        "vocab": 128,
        "dim": 64,
        "depth": 2,
        "n_heads": 4,
        "hidden_dim": 128,
        "tie_embeddings": True,
        "dense_params": dense_transformer_param_count(128, 64, 2, 128, True),
    }
    d_model = build_dense_model(dcfg_sm, max_len=128, seed=2026, device=device, dtype=dtype)
    assert count_unique_params(d_model) == dcfg_sm["dense_params"]
    d_audit, _ = run_parity_audit(
        d_model,
        VARIANT_SPECS["dense_sdpa_kv"],
        prefix_len=32,
        n_decode=8,
        batch_size=1,
        vocab=128,
        seed=2026,
        device=device,
        dtype=dtype,
        pointer_capacity=256,
        eps_tol=None,
    )
    assert d_audit["passed"] and d_audit["exact_parity_certified"] is True
    assert d_audit["greedy_token_match_rate"] == 1.0
    assert d_audit["autoregressive_rollout_match_rate"] == 1.0
    assert d_audit["max_logit_abs_diff"] < 1e-4
    # Exact analytical KV bytes check:
    # - allocated_total_bytes = 2 * depth(2) * B(1) * dim(64) * max_cache_len(48) * 4 B = 49,152 B
    # - active total_bytes after 4-step rollout (seq_len=36) = 2 * 2 * 1 * 64 * 36 * 4 = 36,864 B
    assert d_audit["cache_memory_bytes_at_parity"]["allocated_total_bytes"] == 2 * 2 * 1 * 64 * 48 * 4
    assert d_audit["cache_memory_bytes_at_parity"]["total_bytes"] == 2 * 2 * 1 * 64 * 36 * 4
    results["dense_parity"] = {
        "max_logit_abs_diff": d_audit["max_logit_abs_diff"],
        "greedy_match_rate": d_audit["greedy_token_match_rate"],
        "ar_rollout_match_rate": d_audit["autoregressive_rollout_match_rate"],
    }

    # 2b. Verify DenseTransformerInferenceLM.cast_weights_to preserves tying & FP32 RoPE under bf16
    d_model_bf16 = build_dense_model(dcfg_sm, max_len=128, seed=2026, device=device, dtype=torch.bfloat16)
    assert d_model_bf16.emb.weight.dtype == torch.bfloat16
    assert d_model_bf16.head.weight is d_model_bf16.emb.weight
    assert d_model_bf16.rope_cos.dtype == torch.float32 and d_model_bf16.rope_sin.dtype == torch.float32
    del d_model_bf16

    # 3. Non-vacuous semantic excitation check (both dense & clos3) + FP64 RoPE buffer preservation
    for proj_mode in ("dense", "clos3"):
        cm, exc = build_chord_v67_model(
            vocab=128,
            dim=64,
            depth=2,
            n_heads=4,
            max_len=128,
            window=16,
            chunk_size=32,
            semantic_k_reads=4,
            semantic_d_mem=16,
            semantic_page_size=16,
            vis_dim=32,
            semantic_proj_mode=proj_mode,
            seed=2026,
            device=device,
            dtype=torch.float16,  # must NOT corrupt ChordV67 master FP32 weights or FP64 RoPE!
        )
        assert cm.emb.weight.dtype == torch.float32
        assert cm.blocks[0].mixer.cos.dtype == torch.float64
        assert exc["fusion_out_norm"] > 0.0
        # Verify semantic head actually alters terminal logits vs semantic_head=None
        ids = make_structured_token_stream(1, 32, 128, seed=7, device=device)
        with torch.inference_mode():
            l_sem = cm(ids, positions=-1)
            st = cm.states(ids)
            h_f = cm.norm_f((st.u + st.v) * 0.5)
            l_no_sem = cm.head(v66._select_v66(h_f, -1))
            if cm.terminal_readout is not None and st.meta.route is not None:
                l_no_sem = cm.terminal_readout(l_no_sem, h_f, st.meta, positions=-1)
            sem_delta = float((l_sem - l_no_sem).abs().max().item())
        assert sem_delta > 1e-5, f"Vacuous semantic head for {proj_mode}: delta={sem_delta}"
        del cm
    results["nonvacuous_semantic_excitation_passed"] = True

    # 4. B1 + B2 Crossover & graceful OOM summary unit check (verifies OOM NEVER injects fictitious crossovers!)
    synth_variants = {
        "dense_sdpa_kv": {
            "by_length": {
                "256": {
                    "status": "ok",
                    "prefill_ms": 1.0,
                    "decode_ms_per_tok_p50": 0.5,
                    "decode_ms_per_tok_amortized": 0.5,
                    "overall_peak_vram_mb": 0.0,  # CPU zero VRAM -> peak_vram_crossover MUST stay None!
                    "logical_occupancy_bytes": 1_000_000,
                    "allocated_resident_bytes": 1_000_000,
                    "hot_summary_bytes": None,
                    "cache_memory_bytes": {"total_bytes": 1_000_000, "allocated_total_bytes": 1_000_000},
                },
                "4096": {
                    "status": "ok",
                    "prefill_ms": 40.0,
                    "decode_ms_per_tok_p50": 2.0,
                    "decode_ms_per_tok_amortized": 2.0,
                    "overall_peak_vram_mb": 0.0,
                    "logical_occupancy_bytes": 16_000_000,
                    "allocated_resident_bytes": 16_000_000,
                    "hot_summary_bytes": None,
                    "cache_memory_bytes": {"total_bytes": 16_000_000, "allocated_total_bytes": 16_000_000},
                },
                "32768": {"status": "oom", "oom": True, "error": "CUDA out of memory"},
            }
        },
        "chord_clos3_megakernel_cg_secant_r4": {
            "by_length": {
                "256": {
                    "status": "ok",
                    "prefill_ms": 2.0,
                    "decode_ms_per_tok_p50": 0.8,
                    "decode_ms_per_tok_amortized": 0.8,
                    "overall_peak_vram_mb": 0.0,
                    "logical_occupancy_bytes": 2_000_000,
                    "allocated_resident_bytes": 2_500_000,
                    "hot_summary_bytes": 1_500_000,
                    "cache_memory_bytes": {"total_bytes": 2_000_000, "allocated_total_bytes": 2_500_000},
                },
                "4096": {
                    "status": "ok",
                    "prefill_ms": 10.0,
                    "decode_ms_per_tok_p50": 2.5,  # still slower than Dense at 4096 -> decode crossover MUST stay None!
                    "decode_ms_per_tok_amortized": 2.5,
                    "overall_peak_vram_mb": 0.0,
                    "logical_occupancy_bytes": 15_000_000,    # logical < 16M -> logical crossover = 4096
                    "allocated_resident_bytes": 17_000_000,   # allocated > 16M -> resident crossover MUST stay None!
                    "hot_summary_bytes": 4_000_000,           # hot summary < 16M -> hot crossover = 4096
                    "cache_memory_bytes": {"total_bytes": 15_000_000, "allocated_total_bytes": 17_000_000},
                },
                "32768": {
                    "status": "ok",
                    "prefill_ms": 80.0,
                    "decode_ms_per_tok_p50": 2.6,
                    "decode_ms_per_tok_amortized": 2.6,
                    "overall_peak_vram_mb": 0.0,
                    "logical_occupancy_bytes": 30_000_000,
                    "allocated_resident_bytes": 32_000_000,
                    "hot_summary_bytes": 12_000_000,
                    "cache_memory_bytes": {"total_bytes": 30_000_000, "allocated_total_bytes": 32_000_000},
                },
            }
        },
        "chord_clos3_eager_exact": {
            "by_length": {
                "256": {
                    "status": "ok",
                    "prefill_ms": 2.0,
                    "decode_ms_per_tok_p50": 0.8,
                    "decode_ms_per_tok_amortized": 0.8,
                    "overall_peak_vram_mb": 0.0,
                    "logical_occupancy_bytes": 2_000_000,
                    "allocated_resident_bytes": 2_500_000,
                    "hot_summary_bytes": None,
                    "cache_memory_bytes": {"total_bytes": 2_000_000, "allocated_total_bytes": 2_500_000},
                },
            }
        },
    }
    cx = build_crossover_summary([256, 4096, 32768], synth_variants)
    assert cx["dense_oom_length"] == 32768
    c_vs = cx["vs_dense"]["chord_clos3_megakernel_cg_secant_r4"]
    assert c_vs["prefill_crossover_length"] == 4096
    assert c_vs["decode_crossover_length"] is None, "B1: Dense OOM must NEVER inject decode_crossover_length!"
    assert c_vs["resident_cache_crossover_length"] is None, "B1+B2: allocated > dense must NOT cross over via OOM or logical!"
    assert c_vs["logical_cache_crossover_length"] == 4096
    assert c_vs["hot_summary_crossover_length"] == 4096
    assert c_vs["peak_vram_crossover_length"] is None, "B1: CPU 0 VRAM + Dense OOM must NEVER inject peak_vram_crossover_length!"
    assert c_vs["first_dense_oom_survival_length"] == 32768
    assert c_vs["by_length"]["32768"]["chord_survives_dense_oom"] is True
    # B2: Exact mode must have hot_summary_compression_vs_dense == None!
    assert cx["vs_dense"]["chord_clos3_eager_exact"]["by_length"]["256"]["hot_summary_compression_vs_dense"] is None
    assert cx["vs_dense"]["chord_clos3_eager_exact"]["hot_summary_crossover_length"] is None
    results["crossover_and_oom_logic_passed"] = True

    # 5. Strict resume mismatch, env/hash tamper rejection, missing o1_backbone_audit recovery & atomic JSON validation
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "test_resume.json"
        cfg_a = {
            "preset": "smoke",
            "dtype": "fp32",
            "lengths": [32, 64],
            "batch_size": 1,
            "n_warmup": 2,
            "n_decode": 8,
            "variants": ["dense_sdpa_kv"],
            "seed": 1,
            "out_path": str(tp),
        }
        cfg_b = {**cfg_a, "lengths": [32, 128]}
        test_env = _collect_environment(torch.device("cpu"))
        exp_models = {"dense_transformer": {"dense_params": dcfg_sm["dense_params"]}}
        rep = load_or_init_report(
            tp, config=cfg_a, environment=test_env, overwrite=True, expected_models=exp_models
        )
        valid_row_32 = {
            "status": "ok",
            "oom": False,
            "length": 32,
            "total_seq_len_after_decode": 42,
            "batch_size": 1,
            "n_warmup": 2,
            "n_decode": 8,
            "prefill_runs": 1,
            "prefill_ms": 1.2,
            "prefill_ms_all": [1.2],
            "prefill_tok_per_s": 26666.67,
            "decode_ms_per_tok_p50": 0.4,
            "decode_ms_per_tok_p95": 0.5,
            "decode_ms_per_tok_p99": 0.6,
            "decode_ms_per_tok_mean": 0.42,
            "decode_ms_per_tok_amortized": 0.43,
            "decode_tok_per_s_p50": 2500.0,
            "decode_tok_per_s_mean": 2325.58,
            "base_model_vram_mb": 0.0,
            "prefill_peak_vram_mb": 0.0,
            "warmup_capture_peak_vram_mb": 0.0,
            "steady_decode_peak_vram_mb": 0.0,
            "overall_peak_vram_mb": 0.0,
            "overall_peak_reserved_vram_mb": 0.0,
            "cache_memory_bytes": d_audit["cache_memory_bytes_at_parity"],
            "logical_occupancy_bytes": d_audit["cache_memory_bytes_at_parity"]["total_bytes"],
            "allocated_resident_bytes": d_audit["cache_memory_bytes_at_parity"]["allocated_total_bytes"],
            "hot_summary_bytes": None,
            "logical_bytes_per_token": 877.7143,
            "allocated_bytes_per_token": 1170.2857,
            "hot_summary_bytes_per_token": None,
            "semantic_cache_bytes_per_token": 0.0,
            "secant_moment_compression_vs_raw": None,
            "certified_top1_rate": 0.0,
            "certified_early_stop_rate": 0.0,
            "exhaustive_exact_fallback_rate": 0.0,
            "steps_with_frozen_pages": 0,
            "mean_pages_opened": 0.0,
            "mean_pages_total": 0.0,
            "page_skip_rate": 0.0,
            "used_cuda_kernels": False,
            "used_cuda_graph": False,
            "cuda_graph_replays": 0,
        }
        rep["variants"]["dense_sdpa_kv"] = {
            "spec": dataclasses.asdict(VARIANT_SPECS["dense_sdpa_kv"]),
            "param_count": dcfg_sm["dense_params"],
            "semantic_excitation": {},
            "parity_audit": d_audit,
            "o1_backbone_audit": audit_o1_backbone_invariance(
                "dense_sdpa_kv", VARIANT_SPECS["dense_sdpa_kv"], {"32": valid_row_32}
            ),
            "by_length": {"32": valid_row_32},
        }
        atomic_write_json(tp, rep)
        # Same config & env resumes cleanly
        rep_resumed = load_or_init_report(
            tp, config=cfg_a, environment=test_env, overwrite=False, expected_models=exp_models
        )
        assert rep_resumed["config_fingerprint"] == rep["config_fingerprint"]

        def _expect_reject(
            mutated_doc: dict[str, Any],
            label: str,
            *,
            cfg: dict[str, Any] = cfg_a,
            env: dict[str, Any] = test_env,
        ) -> None:
            tp.write_text(json.dumps(mutated_doc), encoding="utf-8")
            failed = False
            try:
                load_or_init_report(
                    tp, config=cfg, environment=env, overwrite=False, expected_models=exp_models
                )
            except ValueError:
                failed = True
            if not failed:
                raise AssertionError(f"Resume validation failed to reject tampered case: {label}")

        # Config mismatch
        _expect_reject(rep, "config_mismatch", cfg=cfg_b)
        # B6: Environment / code SHA-256 mismatch
        env_bad_hash = {**test_env, "bench_script_sha256": "0" * 64}
        _expect_reject(rep, "env_bench_sha256_mismatch", env=env_bad_hash)
        env_bad_torch = {**test_env, "torch": "0.0.0-fake"}
        _expect_reject(rep, "env_torch_mismatch", env=env_bad_torch)
        env_bad_dev = {**test_env, "device_name": "FakeGPU"}
        _expect_reject(rep, "env_device_name_mismatch", env=env_bad_dev)
        # Tampered param_count
        m1 = copy.deepcopy(rep)
        m1["variants"]["dense_sdpa_kv"]["param_count"] += 1
        _expect_reject(m1, "tampered_param_count")
        # Failed parity_audit & B3 rollout mismatch on exact FP32
        m2 = copy.deepcopy(rep)
        m2["variants"]["dense_sdpa_kv"]["parity_audit"]["passed"] = False
        _expect_reject(m2, "failed_parity_audit")
        m2b = copy.deepcopy(rep)
        m2b["variants"]["dense_sdpa_kv"]["parity_audit"]["autoregressive_rollout_match_rate"] = 0.25
        _expect_reject(m2b, "b3_ar_rollout_mismatch")
        # Non-monotone decode percentiles p50 > p95
        m3 = copy.deepcopy(rep)
        m3["variants"]["dense_sdpa_kv"]["by_length"]["32"]["decode_ms_per_tok_p50"] = 0.9
        _expect_reject(m3, "non_monotone_percentiles")
        # B2: hot_summary_bytes non-null on Dense
        m3b = copy.deepcopy(rep)
        m3b["variants"]["dense_sdpa_kv"]["by_length"]["32"]["hot_summary_bytes"] = 1234
        _expect_reject(m3b, "b2_hot_summary_nonnull_on_dense")
        # Bogus skipped_after_oom without prior oom
        m4 = copy.deepcopy(rep)
        m4["variants"]["dense_sdpa_kv"]["by_length"]["64"] = {
            "status": "skipped_after_oom",
            "oom": True,
            "oom_threshold_length": 32,
            "length": 64,
        }
        _expect_reject(m4, "bogus_skipped_after_oom")
        # Tampered spec
        m5 = copy.deepcopy(rep)
        m5["variants"]["dense_sdpa_kv"]["spec"]["backend"] = "fake"
        _expect_reject(m5, "tampered_spec")
        # B3: Direct policy & resume regression for certified_lazy_secant AR rollout < 0.50!
        s4_spec = VARIANT_SPECS["chord_clos3_eager_secant_r4"]
        pol_reg, pol_ex, pol_pass, _ = _evaluate_parity_policy(
            s4_spec,
            dtype_str="fp32",
            max_abs_diff=1e-3,
            greedy_match_rate=1.0,
            ar_greedy_match_rate=0.25,
            cert_top1_violations=0,
        )
        assert pol_reg == "certified_lazy_secant" and (pol_ex is False) and (pol_pass is False), (
            "B3: certified_lazy_secant must reject ar_greedy_match_rate=0.25!"
        )
        pol_reg_ok, pol_ex_ok, pol_pass_ok, _ = _evaluate_parity_policy(
            s4_spec,
            dtype_str="fp32",
            max_abs_diff=1e-3,
            greedy_match_rate=1.0,
            ar_greedy_match_rate=0.50,
            cert_top1_violations=0,
        )
        assert pol_reg_ok == "certified_lazy_secant" and (pol_ex_ok is False) and (pol_pass_ok is True)
        # Resume rejection of cached certified_lazy_secant with ar_rollout=0.25
        cfg_s4 = {**cfg_a, "variants": ["chord_clos3_eager_secant_r4"]}
        rep_s4 = load_or_init_report(
            tp, config=cfg_s4, environment=test_env, overwrite=True, expected_models={}
        )
        s4_cache_sample = {
            "total_bytes": 4096,
            "backbone_o1_bytes": 1024,
            "conv_bytes": 256,
            "window_ring_bytes": 512,
            "delta_state_bytes": 256,
            "pointer_table_bytes": 1024,
            "semantic_page_cache_bytes": 2048,
            "frozen_secant_moment_bytes": 512,
            "open_page_bytes": 512,
            "raw_page_bytes": 1024,
            "allocated_total_bytes": 4096,
            "allocated_backbone_o1_bytes": 1024,
            "allocated_pointer_table_bytes": 1024,
            "allocated_semantic_bytes": 2048,
        }
        rep_s4["variants"]["chord_clos3_eager_secant_r4"] = {
            "spec": dataclasses.asdict(s4_spec),
            "param_count": 192814,
            "semantic_excitation": {},
            "parity_audit": {
                **d_audit,
                "parity_regime": "certified_lazy_secant",
                "exact_parity_certified": False,
                "autoregressive_rollout_match_rate": 0.25,
                "cache_memory_bytes_at_parity": s4_cache_sample,
                "passed": True,
            },
            "o1_backbone_audit": None,
            "by_length": {},
        }
        tp.write_text(json.dumps(rep_s4), encoding="utf-8")
        s4_resume_rejected = False
        try:
            load_or_init_report(
                tp, config=cfg_s4, environment=test_env, overwrite=False, expected_models={}
            )
        except ValueError:
            s4_resume_rejected = True
        assert s4_resume_rejected, "B3: resume must reject cached certified_lazy_secant with ar_rollout=0.25"

        # Non-finite JSON rejected
        nan_rejected = False
        try:
            atomic_write_json(tp, {"bad": float("nan")})
        except ValueError:
            nan_rejected = True
        assert nan_rejected, "Non-finite float must be rejected by atomic_write_json"

        # Adv 4: Upfront rejection of pointer_capacity < 16 and bf16 with Chord variants
        bad_ptr_rejected = False
        try:
            run_benchmark(
                build_arg_parser().parse_args(
                    ["--smoke", "--overwrite", "--variants", "dense_sdpa_kv", "--pointer-capacity", "8", "--out", str(Path(td) / "bad_ptr.json")]
                )
            )
        except ValueError:
            bad_ptr_rejected = True
        assert bad_ptr_rejected, "Adv 4: pointer_capacity < 16 must raise ValueError upfront"
        bad_bf16_rejected = False
        try:
            run_benchmark(
                build_arg_parser().parse_args(
                    ["--smoke", "--overwrite", "--variants", "chord_dense_eager_exact", "--dtype", "bf16", "--device", "cpu", "--out", str(Path(td) / "bad_bf16.json")]
                )
            )
        except ValueError:
            bad_bf16_rejected = True
        assert bad_bf16_rejected, "Adv 4: bf16 with Chord variant must raise ValueError upfront"

        # B6: Interrupting right before `o1_backbone_audit` recovers cleanly on resume (never null!)
        tp_o1 = Path(td) / "test_resume_o1.json"
        r_args = build_arg_parser().parse_args(
            ["--smoke", "--overwrite", "--variants", "dense_sdpa_kv", "--lengths", "32", "--device", "cpu", "--out", str(tp_o1)]
        )
        rep_full = run_benchmark(r_args)
        assert rep_full["variants"]["dense_sdpa_kv"]["o1_backbone_audit"] is not None
        rep_interrupted = copy.deepcopy(rep_full)
        rep_interrupted["variants"]["dense_sdpa_kv"]["o1_backbone_audit"] = None
        rep_interrupted["completed"] = False
        atomic_write_json(tp_o1, rep_interrupted)
        r_resume_args = build_arg_parser().parse_args(
            ["--smoke", "--variants", "dense_sdpa_kv", "--lengths", "32", "--device", "cpu", "--out", str(tp_o1)]
        )
        rep_recovered = run_benchmark(r_resume_args)
        assert rep_recovered["completed"] is True
        assert isinstance(rep_recovered["variants"]["dense_sdpa_kv"]["o1_backbone_audit"], dict)
    results["resume_and_json_guards_passed"] = True

    # 6. Full end-to-end ChordV67InferenceEngine smoke (unless --dense-only)
    if not dense_only:
        with tempfile.TemporaryDirectory() as td:
            out_sm = Path(td) / "smoke_e2e.json"
            sm_args = build_arg_parser().parse_args(
                ["--smoke", "--overwrite", "--out", str(out_sm), "--device", str(device)]
            )
            sm_report = run_benchmark(sm_args)
            assert sm_report["completed"] is True
            assert "dense_sdpa_kv" in sm_report["variants"]
            assert "chord_dense_eager_exact" in sm_report["variants"]
            assert sm_report["variants"]["chord_dense_eager_exact"]["parity_audit"]["passed"] is True
            assert sm_report["variants"]["chord_dense_eager_exact"]["parity_audit"]["exact_parity_certified"] is True
            assert sm_report["variants"]["chord_dense_eager_exact"]["parity_audit"]["pointer_hits_total"] > 0
            assert sm_report["variants"]["chord_dense_eager_exact"]["o1_backbone_audit"]["core_recurrent_o1_invariant"] is True
            # B2: exact mode must have hot_summary_bytes == None
            for row in sm_report["variants"]["chord_dense_eager_exact"]["by_length"].values():
                if row.get("status") == "ok":
                    assert row["hot_summary_bytes"] is None
                    assert row["allocated_resident_bytes"] >= row["logical_occupancy_bytes"]
            # B5: Verify lazy certified Top-1 early stop achieves true early stopping (NOT exhaustive fallback!)
            s4_var = (
                "chord_clos3_megakernel_cg_secant_r4"
                if "chord_clos3_megakernel_cg_secant_r4" in sm_report["variants"]
                else "chord_clos3_eager_secant_r4"
            )
            s4_pa = sm_report["variants"][s4_var]["parity_audit"]
            assert s4_pa["certified_top1_violations"] == 0
            assert s4_pa["certified_early_stop_rate"] > 0.0
            assert s4_pa["exhaustive_exact_fallback_rate"] < 1.0
            assert s4_pa["exact_parity_certified"] is False
            # Verify summary-only secant variant keeps raw_page_bytes == 0 and reports hot_summary_bytes!
            s4_sum = (
                "chord_clos3_megakernel_cg_secant_r4_summary"
                if "chord_clos3_megakernel_cg_secant_r4_summary" in sm_report["variants"]
                else "chord_clos3_eager_secant_r4_summary"
            )
            for row in sm_report["variants"][s4_sum]["by_length"].values():
                if row.get("status") == "ok":
                    assert row["cache_memory_bytes"]["raw_page_bytes"] == 0
                    assert _is_strict_int(row["hot_summary_bytes"]) and row["hot_summary_bytes"] > 0
            results["chord_e2e_smoke_variants"] = list(sm_report["variants"].keys())
            results["chord_e2e_smoke_passed"] = True

    results["all_passed"] = True
    return results


# ---------------------------------------------------------------------------
# 10. CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Chord v6.7 vs Parameter-Matched Dense Transformer Inference Scaling Benchmark."
    )
    p.add_argument(
        "--preset",
        choices=tuple(INFERENCE_PRESETS.keys()),
        default="t4_standard",
        help="Model/scaling preset (overridden to 'smoke' when --smoke is set).",
    )
    p.add_argument("--smoke", action="store_true", help="Fast CPU/CUDA smoke run (<20s).")
    p.add_argument("--self-test", action="store_true", help="Run comprehensive self-test suite and exit.")
    p.add_argument(
        "--dense-only",
        action="store_true",
        help="Used with --self-test to validate Dense baseline/math/guards without inference_chord_v67.",
    )
    p.add_argument(
        "--variants",
        default="auto",
        help="Comma-separated variant names, 'auto', or 'all'.",
    )
    p.add_argument(
        "--lengths",
        default=None,
        help="Comma-separated context lengths (e.g. '256,1024,2048,4096,8192,16384,32768').",
    )
    p.add_argument("--batch-size", type=int, default=None, help="Inference batch size.")
    p.add_argument("--n-warmup", type=int, default=None, help="Number of untimed warmup decode steps.")
    p.add_argument("--n-decode", type=int, default=None, help="Number of timed autoregressive decode steps.")
    p.add_argument("--prefill-runs", type=int, default=None, help="Number of timed prefill repetitions.")
    p.add_argument("--dtype", default="auto", choices=("auto", "fp32", "fp16", "bf16"), help="Inference dtype.")
    p.add_argument("--device", default="auto", help="Target device ('auto', 'cpu', 'cuda', 'cuda:0').")
    p.add_argument("--vocab", type=int, default=None, help="Override preset vocabulary size.")
    p.add_argument("--dim", type=int, default=None, help="Override preset model dim.")
    p.add_argument("--depth", type=int, default=None, help="Override preset layer depth.")
    p.add_argument("--n-heads", type=int, default=None, help="Override preset attention/delta heads.")
    p.add_argument("--window", type=int, default=None, help="Override preset sliding window size W.")
    p.add_argument("--pointer-capacity", type=int, default=None, help="Fixed O(1) pointer capacity for bounded_o1.")
    p.add_argument(
        "--eps-tol",
        type=float,
        default=None,
        help="Optional L2 semantic page tolerance for certified secant modes (default: None / disabled).",
    )
    p.add_argument(
        "--dense-match-mode",
        choices=("param_matched", "same_width"),
        default="param_matched",
        help="How the Dense Transformer baseline is sized against ChordV67.",
    )
    p.add_argument("--seed", type=int, default=2026, help="Deterministic random seed.")
    p.add_argument("--out", default=str(DEFAULT_OUT_PATH), help="Output JSON report path.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing output report instead of resuming.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        res = run_self_test(dense_only=bool(args.dense_only))
        print(json.dumps(res, indent=2))
        return 0
    report = run_benchmark(args)
    print(format_summary_table(report))
    print(f"\nSaved inference benchmark report -> {Path(args.out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
