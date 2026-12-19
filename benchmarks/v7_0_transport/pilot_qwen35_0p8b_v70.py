# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Live GPU & CPU-Smoke Pilot Harness for Chord v7.3 Canonical ATG Weight Transport (<= v7.2 Legacy Deprecated).

End-to-end empirical verification of `Qwen3.5-0.8B` (or planted synthetic hybrid teacher in
`--smoke`) -> **Chord v7.3** macro-block compilation (Group-OBS `obs_hybrid` + exact-budget GPU DP
nonuniform FFN widths + adaptive Tier-1 zero-backprop alignment + unified `grouped_paged` Track C
calibration) + **Guarded `O6` Healing** (`4.0 B/param`, 100% AdamW-free, chunked vocab-row guarded
updates) + **Lean v7.1 §4 SSD-Backed N-Gram Tier Micro-Benchmark**.

Canonical Chord v7.3 Default vs. Deprecated <= v7.2 Legacy Paths:
  - **Chord v7.3 (`--chord-v73`) is ON by default**, with default `--attn-mode grouped_paged`,
    `--swiglu-compress-mode obs_hybrid`, `--enable-nonuniform-ffn-dp`, adaptive Tier-1 alignment,
    Track C `grouped_paged` log-MGF calibration + `W_V` proximal ridge, BF16 O6/KL healing, and
    hashed N-gram residual.
  - **DEPRECATED (`<= v7.2` archival/ablation only):** Legacy versions `v6.7`, `v7.0`, `v7.2`,
    `--legacy-v72` / `--no-chord-v73`, `--swiglu-compress-mode ward_legacy`, and
    `--attn-mode paged_secant` are explicitly deprecated and retained strictly for archival
    reproduction/ablation controls.

Memory & Correctness Guarantees (Round 2 Hardened):
  - **Zero `S_states` retention** during evaluation, healing, paged-secant/grouped-paged audit, and
    streamed certification (Delta recurrence state sequences are materialized ONLY inside
    `collect_s2_sketch`).
  - **Row-chunked Guarded `O6` vocab updates (`ChunkedVocabO6Optimizer`):** reuses `ChordATGOptim`'s
    exact `_guarded_vector_direction` in `16,384`-row slices (~`0.6 GiB` scratch vs `~9 GiB` unchunked
    on `V=248,320`), preserving exact `4.0 B/param` persistent state, `0` AdamW groups, and strict
    two-phase atomic transaction semantics across ALL parameters.
  - **Vocab-row streamed a posteriori transport certification (`certify_transport_v70_streamed`):**
    matches `tr70.certify_transport_v70` Higham rounding enclosures & zero-tolerance checks in
    `< 0.15 GiB` host RAM instead of `16–21 GiB` for full `Qwen3.5-0.8B`.
  - **Fail-closed HF provenance (`output_loading_info=True`), strict precision preflight (FP32 master
    weights + `none`/`fp16`/`bf16` autocast), same-document masked CE, exact non-clamped PPL, matched
    resolved configs across all arms, active 3rd-order `SegConjConv4SiLU` branch, strict grouped-paged
    and paged-secant certification, frozen FP-enclosed `O6` healing diagnostic, and exact
    FFN-residual + cancellation-free Lean v7.1 §4 SSD verification.**
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
from dataclasses import asdict, fields as dc_fields, replace as dc_replace
import gc
import hashlib
import inspect
import io
import json
import math
import numbers
import os
from pathlib import Path
import platform
import random
import re
import sys
import tempfile
import threading
import time
import types
from typing import Any, Iterable, Iterator, Mapping, Sequence
import warnings
import weakref

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
V70_DIR = Path(__file__).resolve().parent
V67_DIR = REPO_ROOT / "benchmarks" / "v6_7_colab"
V65_DIR = REPO_ROOT / "benchmarks" / "v6_5_colab"
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
for _path in (V70_DIR, V67_DIR, V65_DIR, V61_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import atg_transport_v70 as tr70  # noqa: E402
import chord_v70_macroblock as mb70  # noqa: E402
import models_chord_v65 as v65  # noqa: E402
import optim_chord_v67 as opt67  # noqa: E402
import vision_chord_v67 as vis67  # noqa: E402


# ============================================================================
# SECTION 1: Canonical Version / Legacy Deprecation & Strict JSON Helpers
# ============================================================================

CHORD_CANONICAL_VERSION: str = "7.3"
LEGACY_DEPRECATED_VERSIONS: tuple[str, ...] = ("v6.7", "v7.0", "v7.2")
LEGACY_DEPRECATED_SWIGLU_MODES: frozenset[str] = frozenset({"ward_legacy"})
LEGACY_DEPRECATED_ATTN_MODES: frozenset[str] = frozenset({"paged_secant"})


def _collect_legacy_deprecation_reasons(
    args: argparse.Namespace,
    v73_opts: Mapping[str, Any],
) -> list[str]:
    """Collect explicit deprecation reasons for any active <= v7.2 legacy preset or mode."""
    reasons: list[str] = []
    if not bool(v73_opts.get("chord_v73", True)):
        reasons.append(
            "Chord <=v7.2 legacy preset (--legacy-v72 / --no-chord-v73) is DEPRECATED; "
            f"Chord {CHORD_CANONICAL_VERSION} (--chord-v73) is the canonical default"
        )
    attn_m = str(getattr(args, "attn_mode", ""))
    if attn_m in LEGACY_DEPRECATED_ATTN_MODES:
        reasons.append(
            "--attn-mode paged_secant is DEPRECATED (<=v7.2); canonical Chord v7.3 default is --attn-mode grouped_paged"
        )
    sw_m = str(v73_opts.get("transport_kwargs", {}).get("swiglu_compress_mode", ""))
    if sw_m in LEGACY_DEPRECATED_SWIGLU_MODES:
        reasons.append(
            "--swiglu-compress-mode ward_legacy is DEPRECATED (<=v7.2); canonical Chord v7.3 default is obs_hybrid"
        )
    enable_tier1 = bool(getattr(args, "enable_tier1", True))
    t1_adaptive_eta = bool(v73_opts.get("tier1_kwargs", {}).get("adaptive_drift_eta", True))
    if enable_tier1 and (not t1_adaptive_eta):
        reasons.append(
            "fixed-eta Tier-1 sequential ridge (--no-tier1-adaptive-drift-eta / adaptive_drift_eta=False) "
            "is DEPRECATED (<=v7.2); canonical Chord v7.3 uses adaptive_drift_eta=True"
        )
    return reasons


def _emit_legacy_deprecation_stderr(reasons: Sequence[str]) -> None:
    """Emit a single structured stderr deprecation banner when any <= v7.2 legacy path is active."""
    if not reasons:
        return
    print(
        f"[DEPRECATED <=v7.2] Chord {CHORD_CANONICAL_VERSION} is the canonical default "
        f"(deprecated versions: {', '.join(LEGACY_DEPRECATED_VERSIONS)}): "
        + "; ".join(reasons),
        file=sys.stderr,
    )


def _maybe_warn_legacy_cli_preset(args: argparse.Namespace) -> None:
    """Emit Python `DeprecationWarning` ONLY when CLI explicitly selects `--legacy-v72` /
    `--no-chord-v73` without `--suppress-legacy-deprecation-warning`."""
    if bool(getattr(args, "chord_v73", True)):
        return
    if bool(getattr(args, "suppress_legacy_deprecation_warning", False)):
        return
    warnings.warn(
        f"Chord <=v7.2 legacy preset (--legacy-v72 / --no-chord-v73) is DEPRECATED; "
        f"Chord {CHORD_CANONICAL_VERSION} is canonical. Pass --suppress-legacy-deprecation-warning "
        f"for archival reproduction under -Werror.",
        DeprecationWarning,
        stacklevel=2,
    )


def _assert_json_finite(obj: Any, path: str = "$") -> None:
    """Recursively fail closed if any float is NaN/Inf or any dict key is non-string."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Non-string JSON key at {path}: {k!r}")
            _assert_json_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_json_finite(item, f"{path}[{i}]")
        return
    raise TypeError(f"Non-JSON-serializable type at {path}: {type(obj).__name__}")


def _to_jsonable(obj: Any, path: str = "$") -> Any:
    """Convert numpy/torch scalars and tuples into strict RFC-8259 JSON primitives.

    Rejects non-string dict keys BEFORE conversion so distinct keys like `{1: 2, '1': 3}`
    can never silently collide (B13).
    """
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise ValueError(f"Cannot serialize non-finite float at {path}: {fval!r}")
        return fval
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return _to_jsonable(obj.detach().cpu().item(), path)
        return [_to_jsonable(x, f"{path}[{i}]") for i, x in enumerate(obj.detach().cpu().tolist())]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Non-string dict key at {path}: {k!r} ({type(k).__name__})")
            out[k] = _to_jsonable(v, f"{path}.{k}")
        return out
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x, f"{path}[{i}]") for i, x in enumerate(obj)]
    raise TypeError(f"Unsupported value for JSON serialization at {path}: {type(obj).__name__}")


def _drain_atomic_cleanup(
    dir_fds: list[int],
    mkstemp_res: list[Any],
    replaced: bool,
) -> None:
    """Drain outstanding raw descriptors and unreplaced temp path even if interrupted mid-cleanup (B13!).

    Each item is popped and released in a single expression so an interrupted syscall can never
    cause a recycled-descriptor double-close, while any `BaseException` during cleanup is recorded
    and re-raised only after ALL remaining items are drained. Note: the paired outer `try/finally`
    guarantees zero leaks across every single-interruption boundary; multiple independent
    interruptions across both primary and fallback cleanup lie outside that single-interruption scope.
    """
    pending_exc: BaseException | None = None
    while dir_fds or mkstemp_res:
        try:
            if dir_fds:
                try:
                    os.close(dir_fds.pop())
                except OSError:
                    pass
            elif len(mkstemp_res) == 2:
                try:
                    os.close(mkstemp_res.pop(0))
                except OSError:
                    pass
            else:
                if replaced:
                    mkstemp_res.pop()
                else:
                    try:
                        os.unlink(mkstemp_res.pop())
                    except OSError:
                        pass
        except BaseException as exc:
            if pending_exc is None:
                pending_exc = exc
    if pending_exc is not None:
        raise pending_exc


def save_json_atomic(path: Path, payload: dict[str, Any]) -> str:
    """Validate strict RFC-8259 finiteness, write atomically with zero-window BaseException-safe
    cleanup (including interruptions inside `finally:`) and parent-directory fsync, and verify
    round-trip parse from disk (B13, A8)."""
    clean = _to_jsonable(payload)
    _assert_json_finite(clean)
    text = json.dumps(clean, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    mkstemp_res: list[Any] = []
    dir_fds: list[int] = []
    replaced = False
    # Outer `try/finally` wraps the inner `finally:` itself so EVERY bytecode boundary of
    # primary cleanup (including its first instruction and `_drain_atomic_cleanup`'s loop header)
    # is covered by a fallback drain; when the outer `finally:` is reached on normal/error paths,
    # primary cleanup has already drained both lists completely (B13!).
    try:
        try:
            # Single-statement capture: `mkstemp_res` becomes `[fd, tmp_name]` atomically with
            # zero statement boundary between `mkstemp` returning and recording both resources.
            mkstemp_res.extend(tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)))
            # `closefd=False` ensures `fh` never owns or closes the raw descriptor (B13!).
            with os.fdopen(mkstemp_res[0], "w", encoding="utf-8", closefd=False) as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(mkstemp_res[1], path)
            replaced = True
            if hasattr(os, "O_DIRECTORY"):
                dir_fds.append(os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY))
                os.fsync(dir_fds[0])
        finally:
            _drain_atomic_cleanup(dir_fds, mkstemp_res, replaced)
    finally:
        if dir_fds or mkstemp_res:
            _drain_atomic_cleanup(dir_fds, mkstemp_res, replaced)
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    _assert_json_finite(reloaded)
    return text


def _parse_dtype(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float64": torch.float64,
        "fp64": torch.float64,
    }
    key = name.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype={name!r}; expected one of {sorted(mapping)}")
    return mapping[key]


def _seed_everything(seed: int) -> None:
    if isinstance(seed, bool) or (not isinstance(seed, int)) or not (0 <= seed <= 2**32 - 1):
        raise ValueError(f"seed must be int in [0, 2^32 - 1], got {seed!r}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _gpu_peak_vram_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize(device)
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)


def _reset_gpu_peak_vram(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _import_v70_megakernel() -> Any:
    """Lazy import of `benchmarks/v7_0_transport/cuda_v70_megakernel.py`."""
    import cuda_v70_megakernel as mk70  # noqa: E402

    return mk70


def _import_tier1_alignment() -> Any:
    """Lazy import of `benchmarks/v7_0_transport/tier1_zero_backprop_v70.py`."""
    import tier1_zero_backprop_v70 as t1  # noqa: E402

    return t1


def _import_healing_engine() -> Any:
    """Lazy import of `benchmarks/v7_0_transport/healing_engine_v70.py`."""
    import healing_engine_v70 as he  # noqa: E402

    return he


def _expected_delta_layer_count(model: nn.Module | None) -> int:
    """Count expected DeltaNet modules in `model` (`ChordV70DeltaBank` / `QwenGatedDeltaNetMixer`)."""
    if model is None:
        return 0
    return sum(
        1
        for mod in model.modules()
        if isinstance(mod, (mb70.ChordV70DeltaBank, mb70.QwenGatedDeltaNetMixer))
    )


def _verify_megakernel_enable_result(
    info: dict[str, Any] | None,
    *,
    model: nn.Module | None = None,
    explicit: bool,
    expect_model_hooks: bool,
    expect_optimizer: bool,
    context: str,
) -> bool:
    """Inspect `enable_chord_v70_megakernel(...)` telemetry with independent Delta-layer coverage;
    fail closed when `--use-megakernel` was explicitly requested on CUDA and extension/Delta-hooks/
    optimizer did not activate (B6b!)."""
    if not isinstance(info, dict):
        if explicit:
            raise RuntimeError(
                f"Explicit --use-megakernel requested for {context}, but enable_chord_v70_megakernel returned {info!r} (B6)"
            )
        return False
    ext_loaded = bool(info.get("extension_loaded", False))
    delta_hooked = int(info.get("delta_banks_hooked", 0)) + int(info.get("qwen_delta_hooked", 0))
    expected_delta = _expected_delta_layer_count(model) if model is not None else (1 if expect_model_hooks else 0)
    delta_ok = (not expect_model_hooks) or (delta_hooked >= expected_delta and (expected_delta == 0 or delta_hooked > 0))
    model_hooks = delta_hooked + int(info.get("conj_convs_hooked", 0)) + int(info.get("rmsnorm_gated_hooked", 0))
    model_ok = (not expect_model_hooks) or (delta_ok and model_hooks > 0)
    opt_ok = (not expect_optimizer) or (
        bool(info.get("vocab_o6_attached", False)) and bool(info.get("core_o6_attached", False))
    )
    active_runtime = bool(ext_loaded and model_ok and opt_ok)
    if explicit and not active_runtime:
        raise RuntimeError(
            f"Explicit --use-megakernel requested for {context}, but SM 7.5 CUDA megakernel did not fully activate: "
            f"extension_loaded={ext_loaded}, extension_error={info.get('extension_error')!r}, "
            f"delta_hooked={delta_hooked}/{expected_delta}, model_hooks={model_hooks}, "
            f"vocab_o6_attached={info.get('vocab_o6_attached')}, "
            f"core_o6_attached={info.get('core_o6_attached')}, core_o6_error={info.get('core_o6_error')!r} (B6)"
        )
    return active_runtime


def _cuda_total_vram_bytes(device: torch.device) -> int | None:
    """Return total VRAM bytes for a CUDA device (failing closed if CUDA capacity cannot be queried, B6a!),
    or None when running on CPU."""
    if device.type != "cuda":
        return None
    try:
        total_mem = int(torch.cuda.get_device_properties(device).total_memory)
    except Exception as exc:
        raise RuntimeError(f"Failed to query CUDA VRAM capacity for {device}; refusing unbudgeted CUDA run (B6a)") from exc
    if total_mem <= 0:
        raise RuntimeError(f"Invalid CUDA VRAM capacity {total_mem!r} reported for {device} (B6a)")
    return total_mem


def _max_adjacent_batch_tokens(batches: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> int:
    """Maximum token sum across any two consecutive batches (bounds adjacent trace lifetime in Stage 2, B1!)."""
    if not batches:
        return 0
    if len(batches) == 1:
        return int(batches[0][0].numel())
    return max(int(batches[i][0].numel()) + int(batches[i + 1][0].numel()) for i in range(len(batches) - 1))


def _prepare_s2_calib_batches_for_cuda_vram(
    teacher: mb70.QwenHybridTeacher,
    calib_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
    """Enforce GPU VRAM safety for Stage 2 `collect_s2_sketch` (budgeting consecutive adjacent batch
    FP32 Delta `S_states` trace overlap across all Delta banks, B1!).

    Splits `B > 1` batches along the batch dimension (100% bit-exact recurrent & document semantics)
    when needed to fit safely inside GPU VRAM, and fails closed if even `B = 1` exceeds safe headroom.
    """
    batches_list = list(calib_batches)
    total_vram_bytes = _cuda_total_vram_bytes(device)
    if total_vram_bytes is None or not batches_list:
        return batches_list, {"vram_checked": False, "batches_split": False}

    t_cfg = teacher.cfg
    n_delta_layers = int(t_cfg.n_macro_blocks) * int(t_cfg.delta_per_macro)
    s_states_bytes_per_tok = (
        n_delta_layers
        * int(t_cfg.delta_num_v_heads)
        * int(t_cfg.delta_head_k_dim)
        * int(t_cfg.delta_head_v_dim)
        * 4
    )
    teacher_weight_bytes = int(mb70.count_parameters(teacher)) * 4
    # Reserve safe headroom for activations, covariance accumulators, and allocator fragmentation
    s2_split_budget_bytes = int(0.72 * float(total_vram_bytes)) - teacher_weight_bytes
    s2_hard_budget_bytes = int(0.78 * float(total_vram_bytes)) - teacher_weight_bytes

    max_adj_orig = _max_adjacent_batch_tokens(batches_list)
    est_s_orig = max_adj_orig * s_states_bytes_per_tok
    was_split = False
    eff_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    if est_s_orig > s2_split_budget_bytes and s_states_bytes_per_tok > 0:
        # Splitting a B>1 batch yields >=2 adjacent batches, so budget 2x trace lifetime per microbatch!
        max_safe_tok_per_batch = max(1, s2_split_budget_bytes // (2 * s_states_bytes_per_tok))
        for inp, doc in batches_list:
            bsz_b, seq_b = int(inp.size(0)), int(inp.size(1))
            if bsz_b > 1 and (bsz_b * seq_b) > max_safe_tok_per_batch:
                sub_bsz = max(1, max_safe_tok_per_batch // max(1, seq_b))
                for b0 in range(0, bsz_b, sub_bsz):
                    eff_batches.append((inp[b0 : b0 + sub_bsz], doc[b0 : b0 + sub_bsz]))
                was_split = True
            else:
                eff_batches.append((inp, doc))
    else:
        eff_batches = batches_list

    max_tok_eff = max(int(inp.numel()) for inp, _doc in eff_batches)
    max_adj_eff = _max_adjacent_batch_tokens(eff_batches)
    est_s_eff = max_adj_eff * s_states_bytes_per_tok
    if est_s_eff > s2_hard_budget_bytes:
        adj_mult = 2 if len(eff_batches) >= 2 else 1
        max_seq_safe = max(0, s2_hard_budget_bytes // max(1, adj_mult * s_states_bytes_per_tok))
        raise ValueError(
            f"Stage 2 collect_s2_sketch adjacent-batch trace budget ({max_adj_eff} tokens across "
            f"{adj_mult} concurrent trace(s), max_batch={max_tok_eff}) requires "
            f"{est_s_eff / (1024.0 ** 3):.2f} GiB of FP32 Delta S_states on top of "
            f"{teacher_weight_bytes / (1024.0 ** 3):.2f} GiB teacher weights on a "
            f"{total_vram_bytes / (1024.0 ** 3):.2f} GiB GPU (exceeds safe budget "
            f"{max(0, s2_hard_budget_bytes) / (1024.0 ** 3):.2f} GiB; max safe B=1 --seq-len is ~{max_seq_safe}) (B1)"
        )
    return eff_batches, {
        "vram_checked": True,
        "batches_split": bool(was_split),
        "orig_num_batches": int(len(batches_list)),
        "effective_num_batches": int(len(eff_batches)),
        "effective_max_batch_tokens": int(max_tok_eff),
        "effective_max_adjacent_tokens": int(max_adj_eff),
        "est_s_states_mb": float(est_s_eff) / (1024.0 * 1024.0),
        "gpu_total_vram_mb": float(total_vram_bytes) / (1024.0 * 1024.0),
    }


def _check_cuda_healing_fallback_vram(
    teacher: mb70.QwenHybridTeacher,
    student: mb70.ChordV70Model,
    heal_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    *,
    megakernel_active_runtime: bool,
    kl_chunk_tokens: int = 64,
    vocab_row_chunk: int = 16384,
    amp_dtype: torch.dtype | None = None,
    fp16_vocab_weights: bool = False,
    freeze_vocab_in_healing: bool = False,
    max_rect_group_params: int | None = None,
    param_groups: Sequence[dict[str, Any]] | None = None,
) -> None:
    """Fail-closed CUDA VRAM budget guard for Stage 6 healing covering BOTH Phase A and Phase B
    on BOTH accelerated and unaccelerated paths (closes B1, B2, #549!):
    1. Persistent footprint: FP32 teacher + core weights/grads/O6 mom (`12 B/trainable`) +
       vocab weights/grads/O6 mom (`8 B` FP16 trainable / `12 B` FP32 trainable / `2 B` FP16 frozen /
       `4 B` FP32 frozen) + CUDA runtime/cuBLAS reserve (`<= 512 MiB`).
    2. Phase A (forward + streamed backward):
       - Unaccelerated fallback (`megakernel_active_runtime=False`): eager Python `for t in range(T)`
         autograd saves `~12.5 B/Delta state elem/tok` (`~21.09 MiB/tok` at full width, B6a!) plus
         streamed LM-head tiles and optional autocast weight cache.
       - Accelerated SM 7.5 megakernel (`megakernel_active_runtime=True`): realistic mixed
         FP16+FP32 saved activations (FP16 Linear/SwiGLU + FP32 RMSNorm/SegConj/Delta recurrence
         & chunk checkpoints), autocast FP16 weight cache (`2 B/core param`), and `8.0` FP32
         LM-head tile equivalents under FP16 KL+CE (`7.5` under FP32, covering exact `7.5` tiles!).
    3. Phase B (ALWAYS checked on BOTH accelerated and fallback paths!): exact cumulative walk
       over `ChordATGOptim.step()` execution-order core groups (`max_g (cum_proposals_before_g +
       bucket_transient_g)`), accounting for simultaneous staged `(p_prop, mom_prop)` (`8 B/param`)
       and active bucket working buffers (`156 B/elem` + Gram buffers in guarded `rect_matrix`)."""
    total_vram_bytes = _cuda_total_vram_bytes(device)
    if total_vram_bytes is None or not heal_batches:
        return
    s_cfg = student.cfg
    max_tok = max(int(inp.numel()) for inp, _doc in heal_batches)
    n_delta_layers = int(s_cfg.n_macro_blocks) * int(s_cfg.delta_per_macro)
    state_elems_per_tok = 0
    for m_i in range(int(s_cfg.n_macro_blocks)):
        rk_m, rv_m = s_cfg.macro_delta_dims(m_i)
        state_elems_per_tok += int(s_cfg.delta_per_macro) * int(s_cfg.delta_num_v_heads) * int(rk_m) * int(rv_m)

    # 1. Exact persistent footprint (deduplicating tied embed_tokens/lm_head & honoring frozen vocab)
    teacher_bytes = int(mb70.count_parameters(teacher)) * 4
    vocab_param_ids: set[int] = set()
    vocab_bytes = 0
    vocab_trainable_params = 0
    for p_v in (student.embed_tokens.weight, student.lm_head.weight):
        if id(p_v) in vocab_param_ids:
            continue
        vocab_param_ids.add(id(p_v))
        n_v = int(p_v.numel())
        is_fp16_v = bool(fp16_vocab_weights) or (p_v.dtype == torch.float16)
        is_frozen_v = bool(freeze_vocab_in_healing) or (not bool(p_v.requires_grad))
        if is_frozen_v:
            vocab_bytes += n_v * (2 if is_fp16_v else 4)
        else:
            vocab_trainable_params += n_v
            vocab_bytes += n_v * (8 if is_fp16_v else 12)  # FP16(2+2+4) vs FP32(4+4+4)

    core_trainable_params = 0
    core_frozen_params = 0
    seen_core_ids: set[int] = set()
    for p in student.parameters():
        pid = id(p)
        if pid in vocab_param_ids or pid in seen_core_ids:
            continue
        seen_core_ids.add(pid)
        if p.requires_grad:
            core_trainable_params += int(p.numel())
        else:
            core_frozen_params += int(p.numel())
    core_total_params = core_trainable_params + core_frozen_params
    core_bytes = core_trainable_params * 12 + core_frozen_params * 4
    persistent_bytes = teacher_bytes + core_bytes + vocab_bytes
    cuda_reserve_bytes = min(512 * 1024 * 1024, int(0.035 * float(total_vram_bytes)))

    # 2. Phase A: Forward + streamed LM-head KL+CE backward peak
    is_fp16_amp = (amp_dtype == torch.float16)
    d_s = int(s_cfg.hidden_size)
    ffn_s = max(s_cfg.resolved_per_layer_ffn_sizes())
    n_macros = int(s_cfg.n_macro_blocks)
    d_per_m = int(s_cfg.delta_per_macro)
    n_layers = n_macros * (d_per_m + 1)
    hk = int(s_cfg.delta_num_k_heads)
    hv = int(s_cfg.delta_num_v_heads)
    hq = int(s_cfg.attn_num_q_heads)
    hkv = int(s_cfg.attn_num_kv_heads)
    ahd = int(s_cfg.attn_head_dim)
    autocast_weight_cache = (core_total_params * 2) if is_fp16_amp else 0
    lm_tile_mult = 8.0 if is_fp16_amp else 7.5
    lm_chunk_bytes = int(math.ceil(lm_tile_mult * float(min(max_tok, max(1, int(kl_chunk_tokens)))) * float(int(s_cfg.vocab_size)) * 4.0))

    if not megakernel_active_runtime:
        # Measured eager Python Delta autograd saves ~19.83 MiB/tok on 1.77M state elems -> conservative 12.5 B/elem (B6a!)
        act_per_tok = int(math.ceil(float(state_elems_per_tok) * 12.5))
    elif is_fp16_amp:
        # Realistic mixed FP16+FP32 saved activations: FP16 Linear/SwiGLU + FP32 RMSNorm/SegConjConv4SiLU/Delta recurrence & checkpoints (B2!)
        ffn_act_per_tok = n_layers * ((d_s + 3 * ffn_s) * 2 + 2 * d_s * 4)
        delta_act_per_tok = 0
        for m_i in range(n_macros):
            rk_m, rv_m = s_cfg.macro_delta_dims(m_i)
            qkv_dim = 2 * hk * int(rk_m) + hv * int(rv_m)
            v_dim = hv * int(rv_m)
            delta_act_per_tok += d_per_m * (
                (2 * d_s + 5 * qkv_dim + 4 * v_dim) * 4
                + ((hv * int(rk_m) * int(rv_m)) // 16) * 4
            )
        attn_act_per_tok = n_macros * ((3 * hq * ahd + 2 * hkv * ahd) * 3 + 2 * d_s * 4)
        act_per_tok = ffn_act_per_tok + delta_act_per_tok + attn_act_per_tok
    else:
        ffn_act_per_tok = n_layers * (d_s + 3 * ffn_s) * 4
        delta_act_per_tok = 0
        for m_i in range(n_macros):
            rk_m, rv_m = s_cfg.macro_delta_dims(m_i)
            qkv_dim = 2 * hk * int(rk_m) + hv * int(rv_m)
            v_dim = hv * int(rv_m)
            delta_act_per_tok += d_per_m * (
                (2 * d_s + 5 * qkv_dim + 4 * v_dim) * 4
                + ((hv * int(rk_m) * int(rv_m)) // 16) * 4
            )
        attn_act_per_tok = n_macros * (3 * hq * ahd + 2 * hkv * ahd) * 4
        act_per_tok = ffn_act_per_tok + delta_act_per_tok + attn_act_per_tok
    phase_a_peak = persistent_bytes + max_tok * act_per_tok + lm_chunk_bytes + autocast_weight_cache + cuda_reserve_bytes

    # 3. Phase B: Exact cumulative `ChordATGOptim.step()` staging + active bucket transient peak (B1, B2!)
    # ALWAYS evaluated on BOTH accelerated AND unaccelerated fallback paths!
    if param_groups is None:
        eval_groups = build_v70_atg_param_groups(
            student,
            base_lr=1.0e-4,
            base_wd=0.0,
            max_rect_group_params=max_rect_group_params,
        )
    else:
        eval_groups = list(param_groups)
    vocab_kinds = set(opt67.VOCAB_ROW_KINDS)
    cum_proposals_bytes = 0
    peak_b_extra = 0
    for g in eval_groups:
        kind = str(g["kind"])
        if kind in vocab_kinds:
            continue
        if kind == "rect_matrix":
            buckets: dict[tuple[int, int], list[nn.Parameter]] = {}
            for p in g["params"]:
                if not p.requires_grad:
                    continue
                m = int(p.size(0))
                n = int(p.numel() // max(1, m))
                buckets.setdefault((m, n), []).append(p)
            for (m, n), items in buckets.items():
                b_el = len(items) * m * n
                s_min = min(m, n)
                # Matches exact live tensors in `ChordATGOptim._guarded_matrix_direction` (fast_mode=True, use_guard=True:
                # Moment 2 at L1919 = 156 B/elem + Gram headroom; Moment 1 dual-probe Cholesky with no_host_sync=True = 80 B/elem + 96 B * 2*N*s_min^2)
                bucket_trans = max(
                    b_el * 156 + 2 * len(items) * s_min * s_min * 32,
                    b_el * 80 + 2 * len(items) * s_min * s_min * 96,
                )
                if (cum_proposals_bytes + bucket_trans) > peak_b_extra:
                    peak_b_extra = cum_proposals_bytes + bucket_trans
                cum_proposals_bytes += b_el * 8  # Staged FP32 p_prop (4 B) + mom_prop (4 B)
        elif kind == "clos3_block":
            for p in g["params"]:
                if not p.requires_grad:
                    continue
                el = int(p.numel())
                k_dim = int(p.size(-1)) if p.ndim >= 2 else 0
                trans = el * (24 if (megakernel_active_runtime and k_dim in (8, 16)) else 156)
                if (cum_proposals_bytes + trans) > peak_b_extra:
                    peak_b_extra = cum_proposals_bytes + trans
                cum_proposals_bytes += el * 8
        else:
            for p in g["params"]:
                if not p.requires_grad:
                    continue
                el = int(p.numel())
                trans = el * 32
                if (cum_proposals_bytes + trans) > peak_b_extra:
                    peak_b_extra = cum_proposals_bytes + trans
                cum_proposals_bytes += el * 8

    vocab_chunk_scratch_bytes = 0
    if vocab_trainable_params > 0:
        eff_v_chunk = min(int(s_cfg.vocab_size), max(1, int(vocab_row_chunk)))
        vocab_chunk_scratch_bytes = eff_v_chunk * int(s_cfg.hidden_size) * (4 if megakernel_active_runtime else 76)
    phase_b_core_peak = persistent_bytes + peak_b_extra + cuda_reserve_bytes
    phase_b_vocab_peak = persistent_bytes + vocab_chunk_scratch_bytes + cuda_reserve_bytes
    phase_b_peak = max(phase_b_core_peak, phase_b_vocab_peak)
    est_peak = max(phase_a_peak, phase_b_peak)
    hard_limit = int(0.95 * float(total_vram_bytes))
    if est_peak > hard_limit:
        mode_tag = "Accelerated" if megakernel_active_runtime else f"Unaccelerated fallback ({n_delta_layers} Delta banks)"
        vocab_phase_b_dom = (phase_b_peak > phase_a_peak) and (phase_b_vocab_peak > phase_b_core_peak)
        if phase_a_peak >= phase_b_peak:
            phase_tag = "forward/backward activations"
        elif vocab_phase_b_dom:
            phase_tag = "O6 unfused vocab chunk staging"
        else:
            phase_tag = "O6 core optimizer staging"
        if vocab_phase_b_dom:
            hint = "reduce --vocab-row-chunk, enable --freeze-vocab-in-healing, or build the CUDA megakernel (F2)"
        elif not megakernel_active_runtime and phase_a_peak >= phase_b_peak:
            hint = "reduce --batch-size/--seq-len or build the CUDA megakernel (B6)"
        elif (not is_fp16_amp) or (not fp16_vocab_weights):
            hint = "enable --amp-dtype fp16 --fp16-vocab-weights (and/or --freeze-vocab-in-healing) or reduce --batch-size/--seq-len"
        elif (phase_b_peak >= phase_a_peak) and (not freeze_vocab_in_healing):
            hint = "enable --freeze-vocab-in-healing (frees ~2.5 GiB vocab grad+O6 state) or reduce student width"
        else:
            hint = "reduce --batch-size/--seq-len/--kl-chunk-tokens or student width"
        raise ValueError(
            f"{mode_tag} Stage 6 VRAM guard ({phase_tag}): persistent={persistent_bytes / (1024.0 ** 3):.2f} GiB, "
            f"phaseA_fwd_bwd={phase_a_peak / (1024.0 ** 3):.2f} GiB ({max_tok} tok/microbatch, "
            f"{act_per_tok / (1024.0 * 1024.0):.2f} MiB/tok, lm_chunk={lm_chunk_bytes / (1024.0 * 1024.0):.1f} MiB), "
            f"phaseB_o6_step={phase_b_peak / (1024.0 ** 3):.2f} GiB (core_extra={peak_b_extra / (1024.0 ** 3):.2f} GiB, "
            f"vocab_scratch={vocab_chunk_scratch_bytes / (1024.0 ** 3):.2f} GiB) "
            f"exceeds 95% budget ({hard_limit / (1024.0 ** 3):.2f} GiB on a {total_vram_bytes / (1024.0 ** 3):.2f} GiB GPU); "
            f"{hint} (B1/B2/F2)"
        )


def _checked_copy_(dst: torch.Tensor, src: torch.Tensor, label: str) -> None:
    """Copy `src` into `dst` with strict shape, source finiteness, and post-cast finiteness checks."""
    if tuple(dst.shape) != tuple(src.shape):
        raise ValueError(f"{label}: shape mismatch dst={tuple(dst.shape)} vs src={tuple(src.shape)}")
    if not bool(torch.isfinite(src).all().item()):
        raise ValueError(f"{label}: source tensor contains non-finite values")
    cast = src.detach().to(device=dst.device, dtype=dst.dtype, copy=True)
    if not bool(torch.isfinite(cast).all().item()):
        raise ValueError(f"{label}: tensor became non-finite after cast to {dst.dtype}")
    dst.copy_(cast)


def _all_params_finite(model: nn.Module) -> bool:
    for p in model.parameters():
        if not bool(torch.isfinite(p.detach()).all().item()):
            return False
    return True


def _delta_state_elements(cfg: mb70.QwenHybridTeacherConfig | mb70.ChordV70Config) -> int:
    """Exact total recurrent Delta state scalars `sum_m delta_per_macro * n_v_heads * r_k * r_v`."""
    total = 0
    for m in range(int(cfg.n_macro_blocks)):
        if isinstance(cfg, mb70.ChordV70Config):
            rk, rv = cfg.macro_delta_dims(m)
        else:
            rk, rv = int(cfg.delta_head_k_dim), int(cfg.delta_head_v_dim)
        total += int(cfg.delta_per_macro) * int(cfg.delta_num_v_heads) * int(rk) * int(rv)
    return total


def count_core_and_total_parameters(model: nn.Module) -> dict[str, int]:
    """Count exact unique `(core_params, vocab_params, total_params)` deduplicated by parameter
    identity (`id(p)`), handling both tied and untied `embed_tokens` / `lm_head` cleanly."""
    vocab_seen: set[int] = set()
    vocab_params = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding) or (
            isinstance(mod, nn.Linear) and (name in ("head", "lm_head") or name.endswith(".lm_head"))
        ):
            for p in mod.parameters(recurse=False):
                pid = id(p)
                if pid not in vocab_seen:
                    vocab_seen.add(pid)
                    vocab_params += int(p.numel())
    seen: set[int] = set()
    total_params = 0
    for p in model.parameters():
        pid = id(p)
        if pid not in seen:
            seen.add(pid)
            total_params += int(p.numel())
    core_params = total_params - vocab_params
    return {
        "core_params": int(core_params),
        "vocab_params": int(vocab_params),
        "total_params": int(total_params),
    }


def estimate_chord_v70_forward_flops_per_tok(
    cfg: mb70.QwenHybridTeacherConfig | mb70.ChordV70Config,
) -> dict[str, Any]:
    """Exact per-token decode/linear-projection forward FLOPs (`2 * MACs`) for `QwenHybridTeacherConfig`
    or `ChordV70Config` (covering all projections, depthwise convs, DeltaNet `3 * H_v * r_k * r_v`
    recurrence MACs, Dense or Clos-3 `out_proj`/`o_proj`, SwiGLU FFNs, and `lm_head`; excludes
    sequence-length-dependent quadratic `QK^T` attention score FLOPs)."""
    d = int(cfg.hidden_size)
    v_size = int(cfg.vocab_size)
    n_macros = int(cfg.n_macro_blocks)
    d_per_m = int(cfg.delta_per_macro)
    ffn = int(cfg.ffn_size)
    hk = int(cfg.delta_num_k_heads)
    hv = int(cfg.delta_num_v_heads)
    k_conv = int(cfg.conv_kernel_size)
    hq = int(cfg.attn_num_q_heads)
    hkv = int(cfg.attn_num_kv_heads)
    ahd = int(cfg.attn_head_dim)
    is_student = isinstance(cfg, mb70.ChordV70Config)
    uses_clos3 = bool(is_student and cfg.use_clos3)

    def _proj_macs(out_f: int, in_f: int) -> int:
        if not uses_clos3:
            return out_f * in_f
        assert isinstance(cfg, mb70.ChordV70Config) and cfg.clos_b is not None
        b = int(cfg.clos_b)
        if (out_f % b != 0) or (in_f % b != 0):
            return out_f * in_f
        a_in = in_f // b
        a_out = out_f // b
        # Clos3LinearV70 defaults `a_mid = a_in` (NOT min(a_in, a_out), B1!)
        a_mid = int(cfg.clos_a_mid) if cfg.clos_a_mid is not None else a_in
        # b1 [b, a_mid, a_in] + b2 [a_mid, b, b] + b3 [b, a_out, a_mid]
        return b * a_mid * a_in + a_mid * b * b + b * a_out * a_mid

    core_macs = 0
    delta_rec_macs = 0
    q_dim = hq * ahd
    kv_dim = hkv * ahd

    for m_i in range(n_macros):
        rk, rv = cfg.macro_delta_dims(m_i) if is_student else (int(cfg.delta_head_k_dim), int(cfg.delta_head_v_dim))
        k_dim = hk * int(rk)
        v_dim = hv * int(rv)
        qkv_dim = 2 * k_dim + v_dim
        # Per-Delta-layer MACs: in_proj_{qkv,z,a,b} + causal conv + Delta recurrence + out_proj + SwiGLU FFN
        delta_in_macs = (qkv_dim + v_dim + 2 * hv) * d
        delta_conv_macs = qkv_dim * (3 * k_conv if is_student else k_conv)
        rec_macs = 3 * hv * int(rk) * int(rv)
        delta_out_macs = _proj_macs(d, v_dim)
        delta_ffn_macs_sum = (
            sum(3 * cfg.ffn_size_for_layer(m_i, j_i) * d for j_i in range(d_per_m))
            if is_student
            else d_per_m * (3 * ffn * d)
        )
        core_macs += d_per_m * (delta_in_macs + delta_conv_macs + rec_macs + delta_out_macs) + delta_ffn_macs_sum
        delta_rec_macs += d_per_m * rec_macs

        # Per-Attn-layer MACs: q_proj (q + gate = 2*q_dim) + k_proj + v_proj + o_proj + SwiGLU FFN
        attn_qkv_macs = (2 * q_dim + 2 * kv_dim) * d
        attn_o_macs = _proj_macs(d, q_dim)
        attn_ffn_w = cfg.ffn_size_for_layer(m_i, d_per_m) if is_student else ffn
        attn_ffn_macs = 3 * attn_ffn_w * d
        if is_student and bool(cfg.use_reversible_rails):
            attn_ffn_macs += int(cfg.ffn_stages_per_rail) * 3 * attn_ffn_w * d
        core_macs += attn_qkv_macs + attn_o_macs + attn_ffn_macs

    lm_macs = v_size * d
    core_flops = 2 * core_macs
    lm_flops = 2 * lm_macs
    total_flops = core_flops + lm_flops
    return {
        "core_flops_per_tok": int(core_flops),
        "lm_head_flops_per_tok": int(lm_flops),
        "total_flops_per_tok": int(total_flops),
        "core_gflops_per_tok": float(core_flops) / 1.0e9,
        "total_gflops_per_tok": float(total_flops) / 1.0e9,
        "delta_recurrence_flops_per_tok": int(2 * delta_rec_macs),
        "uses_clos3": bool(uses_clos3),
    }


def _safe_exp_ppl(val_nll: float) -> tuple[float | None, bool]:
    """Compute exact `exp(val_nll)` without silent clamping; return `(None, True)` on overflow (B5)."""
    if not math.isfinite(val_nll):
        return None, True
    try:
        ppl = math.exp(val_nll)
    except OverflowError:
        return None, True
    if not math.isfinite(ppl):
        return None, True
    return ppl, False


def _fmt_ppl(val_ppl: float | None) -> str:
    """Format perplexity safely when `val_ppl` is `None` (overflow) or non-finite (B5)."""
    if val_ppl is None or (not math.isfinite(float(val_ppl))):
        return "overflow"
    return f"{float(val_ppl):.2f}"


def _batches_sha256(batches: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> str:
    """Deterministic SHA-256 fingerprint of packed `(input_ids, doc_ids)` batches (A8)."""
    h = hashlib.sha256()
    for x, d in batches:
        xc = x.detach().to(device="cpu", dtype=torch.int64).contiguous()
        dc = d.detach().to(device="cpu", dtype=torch.int64).contiguous()
        h.update(str(tuple(xc.shape)).encode("ascii"))
        h.update(xc.numpy().tobytes())
        h.update(dc.numpy().tobytes())
    return h.hexdigest()


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a local source dependency file (A8)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _environment_metadata(device: torch.device) -> dict[str, Any]:
    """Collect reproducible library versions, dependency SHA-256s, and backend settings (A8)."""
    dep_paths = {
        "pilot_qwen35_0p8b_v70.py": Path(__file__).resolve(),
        "atg_transport_v70.py": Path(tr70.__file__).resolve(),
        "chord_v70_macroblock.py": Path(mb70.__file__).resolve(),
        "optim_chord_v67.py": Path(opt67.__file__).resolve(),
        "cuda_v70_megakernel.py": V70_DIR / "cuda_v70_megakernel.py",
        "tier1_zero_backprop_v70.py": V70_DIR / "tier1_zero_backprop_v70.py",
        "healing_engine_v70.py": V70_DIR / "healing_engine_v70.py",
    }
    macroblock_pkg_dir = V70_DIR / "macroblock_v73"
    if macroblock_pkg_dir.is_dir():
        for mb_py in sorted(macroblock_pkg_dir.glob("*.py")):
            dep_paths[f"macroblock_v73/{mb_py.name}"] = mb_py.resolve()
    meta: dict[str, Any] = {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "torch_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "torch_num_threads": int(torch.get_num_threads()),
        "cuda_available": bool(torch.cuda.is_available()),
        "dependency_sha256": {
            name: _file_sha256(p) for name, p in dep_paths.items() if p.is_file()
        },
    }
    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        meta.update({
            "cuda_device_name": str(torch.cuda.get_device_name(device)),
            "cuda_compute_capability": f"{major}.{minor}",
            "cuda_total_vram_mb": float(torch.cuda.get_device_properties(device).total_memory) / (1024.0 * 1024.0),
            "cuda_allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        })
    for pkg in ("transformers", "datasets"):
        mod = sys.modules.get(pkg)
        if mod is not None and hasattr(mod, "__version__"):
            meta[f"{pkg}_version"] = str(mod.__version__)
    return meta


# ============================================================================
# SECTION 2: Zero-S_states Lightweight Forward Helpers (B1, B9, B11)
# ============================================================================


def _forward_hidden_and_macro_outs(
    model: mb70.QwenHybridTeacher | mb70.ChordV70Model,
    input_ids: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    attn_mode: str | None = None,
    need_macro_outs: bool = True,
    certified_attn_trace: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Lightweight forward stopping right before `lm_head`, returning
    `(h_final_post, macro_outs, h_embed, h_final_pre)` with ZERO `[B, T, V]` logit allocation
    and ZERO `S_states` memory retention (B1, B2-pilot!).

    When `certified_attn_trace=True` on a `ChordV70Model`, Delta banks still run with
    `return_trace=False` (0 `S_states` retention) while attention executes its certified
    FP64-accumulated path (`return_trace=True`, discarding trace tensors immediately).
    """
    h = model.embed_tokens(input_ids)
    h_embed = h
    # Align mixed FP16-vocab + FP32-core hidden dtype when autocast is disabled (e.g. validation eval!)
    if len(model.macro_blocks) > 0:
        is_ac = bool(torch.is_autocast_enabled(h.device.type)) if hasattr(torch, "is_autocast_enabled") else False
        if not is_ac:
            core_dt = model.macro_blocks[0].deltas[0].mixer.in_proj_qkv.weight.dtype
            if h.dtype != core_dt:
                h = h.to(dtype=core_dt)
    macro_outs: list[torch.Tensor] = []
    is_student = isinstance(model, mb70.ChordV70Model)
    for blk in model.macro_blocks:
        if is_student:
            if certified_attn_trace:
                for d_layer in blk.deltas:
                    h = d_layer(h, doc_ids=doc_ids, return_trace=False)
                h, a_tr = blk.attn(h, doc_ids=doc_ids, attn_mode=attn_mode, return_trace=True)
                del a_tr
            else:
                h = blk(h, doc_ids=doc_ids, attn_mode=attn_mode, return_trace=False)
        else:
            h = blk(h, doc_ids=doc_ids, return_trace=False)
        if need_macro_outs:
            macro_outs.append(h)
    h_final_pre = h
    h_final_post = model.final_norm(h)
    return h_final_post, macro_outs, h_embed, h_final_pre


def _forward_logits_and_macro_outs(
    model: mb70.QwenHybridTeacher | mb70.ChordV70Model,
    input_ids: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    attn_mode: str | None = None,
    need_macro_outs: bool = True,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lightweight forward returning `(logits, macro_outs, h_embed, h_final_pre, h_final_post)`
    with `return_trace=False` on EVERY Delta bank -> ZERO `S_states` memory allocation (B1!)."""
    h_final_post, macro_outs, h_embed, h_final_pre = _forward_hidden_and_macro_outs(
        model,
        input_ids,
        doc_ids=doc_ids,
        attn_mode=attn_mode,
        need_macro_outs=need_macro_outs,
    )
    logits = model.lm_head(h_final_post)
    return logits, macro_outs, h_embed, h_final_pre, h_final_post


@torch.no_grad()
def _forward_student_for_cert_zero_s_states(
    student: mb70.ChordV70Model,
    input_ids: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    attn_mode: str | None = None,
) -> dict[str, Any]:
    """Run `ChordV70Model` collecting macro inputs/outputs, final norms, logits, AND attention
    retrieval cert dicts while running EVERY Delta sublayer with `return_trace=False` (ZERO `S_states`!)."""
    h = student.embed_tokens(input_ids)
    h_embed = h
    macro_records: list[dict[str, Any]] = []
    for blk in student.macro_blocks:
        h_in = h
        for d_layer in blk.deltas:
            h = d_layer(h, doc_ids=doc_ids, return_trace=False)
        h_attn_out, a_tr = blk.attn(h, doc_ids=doc_ids, attn_mode=attn_mode, return_trace=True)
        # Keep ONLY the cert dict from attn_trace, releasing large attention activation tensors immediately!
        cert_d = a_tr.get("cert", None) if isinstance(a_tr, dict) else None
        del a_tr
        macro_records.append({
            "h_in": h_in,
            "h_out": h_attn_out,
            "attn_cert": cert_d,
        })
        h = h_attn_out
    h_final_pre = h
    h_final_post = student.final_norm(h)
    logits = student.lm_head(h_final_post)
    return {
        "h_embed": h_embed,
        "macro_records": macro_records,
        "h_final_pre_norm": h_final_pre,
        "h_final_post_norm": h_final_post,
        "logits": logits,
    }


@torch.no_grad()
def _forward_last_attn_ffn_and_hout(
    model: mb70.QwenHybridTeacher | mb70.ChordV70Model,
    input_ids: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(last_attn_ffn_out, last_macro_h_out)` with ZERO `S_states` retention (B1, B11)."""
    h = model.embed_tokens(input_ids)
    n_macros = len(model.macro_blocks)
    for m_idx, blk in enumerate(model.macro_blocks):
        if m_idx < n_macros - 1:
            h = blk(h, doc_ids=doc_ids, return_trace=False)
        else:
            for d_layer in blk.deltas:
                h = d_layer(h, doc_ids=doc_ids, return_trace=False)
            h_out, a_tr = blk.attn(h, doc_ids=doc_ids, return_trace=True)
            ffn_out = a_tr["ffn_out"].detach()
            del a_tr
            return ffn_out, h_out.detach()
    raise RuntimeError("Model has zero macro blocks")


# ============================================================================
# SECTION 3: Canonical Qwen3.5 / HF Teacher Loader (Fail-Closed + B3 Provenance)
# ============================================================================


@torch.no_grad()
def build_teacher_from_canonical(
    canonical: mb70.CanonicalTeacherWeights,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device = torch.device("cpu"),
) -> mb70.QwenHybridTeacher:
    """Instantiate `QwenHybridTeacher` from validated `CanonicalTeacherWeights`.

    Because `extract_qwen35_or_38_macroblocks` already resolved Qwen3.5's `1 + w` RMSNorm
    gains into explicit multiplicative gains, the constructed `QwenHybridTeacher` uses
    `rmsnorm_unit_offset=False` so every norm gain is loaded directly with zero offset loss.
    """
    cfg_direct = dc_replace(canonical.config, rmsnorm_unit_offset=False)
    with torch.device(device):
        teacher = mb70.QwenHybridTeacher(cfg_direct)
    if dtype != torch.float32:
        teacher = teacher.to(dtype=dtype)
    _checked_copy_(teacher.embed_tokens.weight, canonical.embed_tokens, "embed_tokens.weight")
    _checked_copy_(teacher.final_norm.weight, canonical.final_norm_gain, "final_norm.weight")
    if not cfg_direct.tie_word_embeddings:
        _checked_copy_(teacher.lm_head.weight, canonical.lm_head, "lm_head.weight")
    else:
        if not bool(torch.equal(canonical.lm_head, canonical.embed_tokens)):
            raise ValueError("tie_word_embeddings=True but canonical.lm_head != canonical.embed_tokens")

    for m_idx, (blk, c_blk) in enumerate(zip(teacher.macro_blocks, canonical.macro_blocks)):
        for j, (dl, c_dl) in enumerate(zip(blk.deltas, c_blk.deltas)):
            pfx = f"macro[{m_idx}].delta[{j}]"
            _checked_copy_(dl.input_norm.weight, c_dl.input_norm_gain, f"{pfx}.input_norm")
            _checked_copy_(dl.mixer.in_proj_qkv.weight, c_dl.in_proj_qkv, f"{pfx}.in_proj_qkv")
            _checked_copy_(dl.mixer.in_proj_z.weight, c_dl.in_proj_z, f"{pfx}.in_proj_z")
            _checked_copy_(dl.mixer.in_proj_a.weight, c_dl.in_proj_a, f"{pfx}.in_proj_a")
            _checked_copy_(dl.mixer.in_proj_b.weight, c_dl.in_proj_b, f"{pfx}.in_proj_b")
            _checked_copy_(dl.mixer.conv1d.weight, c_dl.conv1d_weight, f"{pfx}.conv1d.weight")
            if c_dl.conv1d_bias is not None:
                if dl.mixer.conv1d.bias is None:
                    if float(c_dl.conv1d_bias.abs().max().item()) > 0.0:
                        raise ValueError(
                            f"{pfx}: checkpoint provides nonzero conv1d.bias but QwenGatedDeltaNetMixer has bias=False"
                        )
                else:
                    _checked_copy_(dl.mixer.conv1d.bias, c_dl.conv1d_bias, f"{pfx}.conv1d.bias")
            _checked_copy_(dl.mixer.A_log, c_dl.A_log, f"{pfx}.A_log")
            _checked_copy_(dl.mixer.dt_bias, c_dl.dt_bias, f"{pfx}.dt_bias")
            _checked_copy_(dl.mixer.norm.weight, c_dl.norm_weight, f"{pfx}.norm.weight")
            _checked_copy_(dl.mixer.out_proj.weight, c_dl.out_proj, f"{pfx}.out_proj")
            _checked_copy_(dl.post_attn_norm.weight, c_dl.post_attn_norm_gain, f"{pfx}.post_attn_norm")
            _checked_copy_(dl.mlp.gate_proj.weight, c_dl.gate_proj, f"{pfx}.mlp.gate_proj")
            _checked_copy_(dl.mlp.up_proj.weight, c_dl.up_proj, f"{pfx}.mlp.up_proj")
            _checked_copy_(dl.mlp.down_proj.weight, c_dl.down_proj, f"{pfx}.mlp.down_proj")

        al = blk.attn
        c_al = c_blk.attn
        apfx = f"macro[{m_idx}].attn"
        _checked_copy_(al.input_norm.weight, c_al.input_norm_gain, f"{apfx}.input_norm")
        _checked_copy_(al.mixer.q_proj.weight, c_al.q_proj, f"{apfx}.q_proj")
        _checked_copy_(al.mixer.k_proj.weight, c_al.k_proj, f"{apfx}.k_proj")
        _checked_copy_(al.mixer.v_proj.weight, c_al.v_proj, f"{apfx}.v_proj")
        _checked_copy_(al.mixer.q_norm.weight, c_al.q_norm_gain, f"{apfx}.q_norm")
        _checked_copy_(al.mixer.k_norm.weight, c_al.k_norm_gain, f"{apfx}.k_norm")
        _checked_copy_(al.mixer.o_proj.weight, c_al.o_proj, f"{apfx}.o_proj")
        _checked_copy_(al.post_attn_norm.weight, c_al.post_attn_norm_gain, f"{apfx}.post_attn_norm")
        _checked_copy_(al.mlp.gate_proj.weight, c_al.gate_proj, f"{apfx}.mlp.gate_proj")
        _checked_copy_(al.mlp.up_proj.weight, c_al.up_proj, f"{apfx}.mlp.up_proj")
        _checked_copy_(al.mlp.down_proj.weight, c_al.down_proj, f"{apfx}.mlp.down_proj")

    teacher.eval()
    return teacher


def _is_immutable_git_commit_sha(rev: object) -> bool:
    """Return True iff `rev` is an exact, unpadded 40- or 64-character lowercase hex Git commit SHA (B3).

    Rejects non-`str` values (e.g. `int`), whitespace-padded strings (e.g. `sha + "\\u00a0"`),
    abbreviated hex strings (e.g. `"deadbee"`), and branch/tag refs so mutable Hub references
    are ALWAYS resolved through `model_info` to a full canonical commit SHA.
    """
    return (
        isinstance(rev, str)
        and (len(rev) in (40, 64))
        and all(c in "0123456789abcdef" for c in rev)
    )


def resolve_immutable_hf_checkpoint_dir(
    model_id: str,
    *,
    cache_dir: str | None = None,
    revision: str | None = None,
) -> tuple[str, str | None]:
    """Resolve a Hub model ID to ONE immutable commit-pinned local snapshot directory BEFORE
    loading config, inspecting raw headers, loading weights, or loading the tokenizer (B3!).

    For local directories, returns `(str(local_dir), None)`. For Hub repo IDs, resolves an
    immutable commit SHA via `HfApi().model_info` (failing closed if no immutable commit SHA can
    be established) and downloads/resolves that exact immutable snapshot via `snapshot_download`.
    """
    local_dir = Path(model_id)
    if local_dir.is_dir():
        return str(local_dir), None

    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Resolving an immutable Hub checkpoint snapshot requires `huggingface_hub` (B3)"
        ) from exc

    commit_sha: str
    if _is_immutable_git_commit_sha(revision):
        assert isinstance(revision, str)
        commit_sha = revision
    else:
        try:
            info = HfApi().model_info(repo_id=model_id, revision=revision)
            raw_sha = getattr(info, "sha", None)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to resolve immutable Hub commit SHA for {model_id!r} (revision={revision!r}); "
                f"refusing unpinned Hub load (B3)"
            ) from exc
        if not _is_immutable_git_commit_sha(raw_sha):
            raise RuntimeError(
                f"Hub model_info for {model_id!r} did not return a valid immutable commit SHA "
                f"(got {raw_sha!r}); refusing unpinned Hub load (B3)"
            )
        assert isinstance(raw_sha, str)
        commit_sha = raw_sha

    snap_kw: dict[str, Any] = {"repo_id": model_id, "revision": commit_sha}
    if cache_dir is not None:
        snap_kw["cache_dir"] = cache_dir
    try:
        snap_dir = snapshot_download(**snap_kw)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to resolve immutable snapshot for {model_id!r}@{commit_sha} (B3)"
        ) from exc
    if (not snap_dir) or (not Path(snap_dir).is_dir()):
        raise RuntimeError(
            f"snapshot_download returned invalid snapshot directory {snap_dir!r} for {model_id!r}@{commit_sha} (B3)"
        )
    return str(Path(snap_dir)), commit_sha


def inspect_raw_hf_checkpoint_keys(
    model_id_or_dir: str,
    *,
    cache_dir: str | None = None,
    revision: str | None = None,
    explicit_filename: str | None = None,
) -> set[str]:
    """Read ACTUAL serialized tensor keys from the exact checkpoint file(s) selected by
    HuggingFace `transformers` BEFORE `from_pretrained()` reconciles tied aliases (B3!).

    Matches `transformers.modeling_utils._get_resolved_checkpoint_files` precedence
    (`explicit_filename` -> single `model.safetensors` -> sharded `model.safetensors.index.json`
    -> single `pytorch_model.bin` -> sharded `pytorch_model.bin.index.json`), verifies EXACT
    per-shard key agreement AND pairwise disjointness across shards (rejecting omitted keys,
    undeclared extra keys, and duplicate cross-shard tensor ownership), and continues Hub
    candidate fallback ONLY on confirmed file absence (never on download/timeout errors!).
    """
    local_dir = Path(model_id_or_dir)

    def _read_serialized_file_keys(fp: Path, *, logical_name: str | None = None) -> set[str]:
        fmt_name = logical_name if logical_name is not None else fp.name
        if fmt_name.endswith(".safetensors"):
            from safetensors import safe_open
            with safe_open(str(fp), framework="pt") as sf:
                return {str(k) for k in sf.keys()}
        sd_meta = torch.load(str(fp), map_location="meta", weights_only=True)
        if not isinstance(sd_meta, dict):
            raise RuntimeError(f"Expected dict checkpoint payload in {fp}, got {type(sd_meta).__name__}")
        return {str(k) for k in sd_meta.keys()}

    def _safe_local_child(base_dir: Path, rel_name: str) -> Path:
        if (
            (not isinstance(rel_name, str))
            or (not rel_name)
            or Path(rel_name).is_absolute()
            or (".." in Path(rel_name).parts)
        ):
            raise RuntimeError(f"Unsafe shard/checkpoint filename {rel_name!r} in {base_dir} (B3)")

        # 1. Enforce strict lexical containment inside `base_dir` (preserving logical filename!)
        base_abs = os.path.abspath(str(base_dir))
        logical_abs = os.path.normpath(os.path.join(base_abs, rel_name))
        try:
            if os.path.commonpath([base_abs, logical_abs]) != base_abs or logical_abs == base_abs:
                raise RuntimeError(f"Checkpoint filename {rel_name!r} escapes directory {base_dir} (B3)")
        except ValueError as exc:
            raise RuntimeError(f"Checkpoint filename {rel_name!r} escapes directory {base_dir} (B3)") from exc

        logical_path = Path(logical_abs)
        if not logical_path.exists():
            raise RuntimeError(f"Declared checkpoint shard {rel_name!r} does not exist in {base_dir} (B3)")

        # 2. Validate resolved target containment: allow either inside `base_dir` itself,
        #    standard HF Hub cache symlinks `snapshots/<commit>/<file> -> ../../blobs/<hash>`,
        #    OR `huggingface_hub >= 1.x` shared Hub-level deduplicated blob chains where hop-1
        #    lands inside `models--.../blobs/` and hop-2 resolves inside `<hub_root>/blobs/` (B3.2!).
        base_res = base_dir.resolve()
        target_res = logical_path.resolve()
        allowed_roots = [base_res]
        if (
            logical_path.is_symlink()
            and base_res.parent.name == "snapshots"
            and os.path.commonpath([str(base_res), str(logical_path.parent.resolve())]) == str(base_res)
        ):
            repo_dir_res = base_res.parent.parent
            repo_blobs_cand = (repo_dir_res / "blobs").resolve()
            if repo_blobs_cand.is_dir():
                allowed_roots.append(repo_blobs_cand)
                if repo_dir_res.name.startswith("models--"):
                    hop1_raw = os.readlink(str(logical_path))
                    hop1_abs = os.path.normpath(
                        hop1_raw
                        if os.path.isabs(hop1_raw)
                        else os.path.join(str(logical_path.parent.resolve()), hop1_raw)
                    )
                    hop1_path = Path(hop1_abs)
                    hop1_parent_res = hop1_path.parent.resolve()
                    try:
                        hop1_in_repo_blobs = (
                            hop1_path.name not in ("", ".", "..")
                            and os.path.commonpath([str(repo_blobs_cand), str(hop1_parent_res)]) == str(repo_blobs_cand)
                            and hop1_path.is_symlink()
                        )
                    except ValueError:
                        hop1_in_repo_blobs = False
                    if hop1_in_repo_blobs:
                        hub_blobs_cand = (repo_dir_res.parent / "blobs").resolve()
                        if hub_blobs_cand.is_dir():
                            allowed_roots.append(hub_blobs_cand)

        contained = False
        for root_p in allowed_roots:
            try:
                if os.path.commonpath([str(root_p), str(target_res)]) == str(root_p) and target_res != root_p:
                    contained = True
                    break
            except ValueError:
                continue
        if not contained:
            raise RuntimeError(f"Checkpoint filename {rel_name!r} escapes directory {base_dir} (B3)")
        if not target_res.is_file():
            raise RuntimeError(f"Declared checkpoint shard {rel_name!r} is not a regular file in {base_dir} (B3)")
        return logical_path

    def _read_and_verify_sharded_index(
        idx_path: Path,
        resolve_shard: Callable[[str], Path],
    ) -> set[str]:
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = idx_data.get("weight_map") if isinstance(idx_data, dict) else None
        if not isinstance(wmap, dict) or not wmap:
            raise RuntimeError(f"Checkpoint index {idx_path} has missing or empty weight_map (B3)")
        shard_to_expected: dict[str, set[str]] = {}
        for k_raw, shard_raw in wmap.items():
            if not isinstance(k_raw, str) or not isinstance(shard_raw, str) or not shard_raw:
                raise RuntimeError(f"Malformed weight_map entry in {idx_path}: {k_raw!r} -> {shard_raw!r} (B3)")
            shard_to_expected.setdefault(shard_raw, set()).add(k_raw)

        actual_union: set[str] = set()
        for shard_fname in sorted(shard_to_expected.keys()):
            shard_fp = resolve_shard(shard_fname)
            actual_shard_keys = _read_serialized_file_keys(shard_fp, logical_name=shard_fname)
            expected_shard_keys = shard_to_expected[shard_fname]
            missing_in_shard = sorted(expected_shard_keys - actual_shard_keys)
            if missing_in_shard:
                raise RuntimeError(
                    f"Inconsistent sharded checkpoint manifest {idx_path.name}: index claims keys "
                    f"{missing_in_shard[:10]} in shard {shard_fname!r}, but actual serialized shard header "
                    f"omits them (B3)"
                )
            extra_in_shard = sorted(actual_shard_keys - expected_shard_keys)
            if extra_in_shard:
                raise RuntimeError(
                    f"Inconsistent sharded checkpoint manifest {idx_path.name}: shard {shard_fname!r} "
                    f"contains undeclared extra tensor keys {extra_in_shard[:10]} not mapped to it in weight_map (B3)"
                )
            dup_across_shards = sorted(actual_union.intersection(actual_shard_keys))
            if dup_across_shards:
                raise RuntimeError(
                    f"Conflicting duplicate tensor ownership across shards in {idx_path.name}: "
                    f"keys {dup_across_shards[:10]} appear in multiple shards (B3)"
                )
            actual_union.update(actual_shard_keys)
        if actual_union != set(wmap.keys()):
            raise RuntimeError(
                f"Sharded checkpoint {idx_path.name} actual union keys diverge from weight_map keys (B3)"
            )
        return actual_union

    if local_dir.is_dir():
        if explicit_filename is not None:
            exp_name = str(explicit_filename)
            exp_fp = _safe_local_child(local_dir, exp_name)
            if exp_name.endswith(".index.json"):
                return _read_and_verify_sharded_index(exp_fp, lambda s: _safe_local_child(local_dir, s))
            return _read_serialized_file_keys(exp_fp, logical_name=exp_name)
        # Exact `transformers` precedence: single `model.safetensors` FIRST, then sharded index, then `.bin`!
        for cand_name in (
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        ):
            if (local_dir / cand_name).exists():
                cand_fp = _safe_local_child(local_dir, cand_name)
                if cand_name.endswith(".index.json"):
                    return _read_and_verify_sharded_index(cand_fp, lambda s: _safe_local_child(local_dir, s))
                return _read_serialized_file_keys(cand_fp, logical_name=cand_name)
        raise RuntimeError(f"Could not find safetensors/bin checkpoint files inside local dir {local_dir} (B3)")

    # Hub model ID: require immutable commit revision & fall back ONLY on confirmed file absence (B3.1/B3.2!)
    try:
        from huggingface_hub import HfApi, hf_hub_download
        from huggingface_hub import errors as hf_hub_errors
    except ImportError as exc:
        raise RuntimeError(
            "Inspecting raw Hub checkpoint headers requires `huggingface_hub` (B3)"
        ) from exc

    if _is_immutable_git_commit_sha(revision):
        assert isinstance(revision, str)
        pinned_rev = revision
    else:
        try:
            info = HfApi().model_info(repo_id=model_id_or_dir, revision=revision)
            raw_sha = getattr(info, "sha", None)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to resolve immutable Hub commit SHA for {model_id_or_dir!r} (B3)"
            ) from exc
        if not _is_immutable_git_commit_sha(raw_sha):
            raise RuntimeError(
                f"Hub model_info for {model_id_or_dir!r} returned non-immutable revision {raw_sha!r} (B3)"
            )
        assert isinstance(raw_sha, str)
        pinned_rev = raw_sha

    dl_kw: dict[str, Any] = {"revision": pinned_rev}
    if cache_dir is not None:
        dl_kw["cache_dir"] = cache_dir

    local_not_found_cls = getattr(hf_hub_errors, "LocalEntryNotFoundError", None)
    confirmed_absent_types: tuple[type[BaseException], ...] = tuple(
        c for c in (
            getattr(hf_hub_errors, "RemoteEntryNotFoundError", None),
            getattr(hf_hub_errors, "EntryNotFoundError", None),
            FileNotFoundError,
        )
        if c is not None
    )

    def _hub_download_or_none(fname: str) -> Path | None:
        try:
            return Path(hf_hub_download(repo_id=model_id_or_dir, filename=fname, **dl_kw))
        except Exception as exc:
            # NEVER fall back to lower-priority candidates on transient network/cache/timeout errors!
            if local_not_found_cls is not None and isinstance(exc, local_not_found_cls):
                raise RuntimeError(
                    f"Hub lookup for {fname!r} on {model_id_or_dir!r}@{pinned_rev} failed with "
                    f"{type(exc).__name__} (not confirmed file absence; refusing fallback, B3)"
                ) from exc
            if isinstance(exc, confirmed_absent_types):
                return None
            raise RuntimeError(
                f"Hub download error for {fname!r} on {model_id_or_dir!r}@{pinned_rev}: "
                f"{type(exc).__name__}: {exc} (refusing fallback to lower-priority checkpoint, B3)"
            ) from exc

    def _hub_require_shard(shard_fname: str) -> Path:
        if (not isinstance(shard_fname, str)) or (not shard_fname) or Path(shard_fname).is_absolute() or ".." in Path(shard_fname).parts:
            raise RuntimeError(f"Unsafe Hub shard filename {shard_fname!r} for {model_id_or_dir!r} (B3)")
        try:
            return Path(hf_hub_download(repo_id=model_id_or_dir, filename=shard_fname, **dl_kw))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to resolve declared shard {shard_fname!r} for {model_id_or_dir!r}@{pinned_rev} (B3)"
            ) from exc

    if explicit_filename is not None:
        ef = str(explicit_filename)
        if Path(ef).is_absolute() or ".." in Path(ef).parts:
            raise RuntimeError(f"Unsafe explicit checkpoint filename {ef!r} (B3)")
        fp = _hub_download_or_none(ef)
        if fp is None:
            raise RuntimeError(f"Explicit checkpoint {ef!r} not found for {model_id_or_dir!r}@{pinned_rev} (B3)")
        if ef.endswith(".index.json"):
            return _read_and_verify_sharded_index(fp, _hub_require_shard)
        return _read_serialized_file_keys(fp, logical_name=ef)

    for cand_name in (
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
    ):
        fp = _hub_download_or_none(cand_name)
        if fp is None:
            continue
        if cand_name.endswith(".index.json"):
            return _read_and_verify_sharded_index(fp, _hub_require_shard)
        return _read_serialized_file_keys(fp, logical_name=cand_name)
    raise RuntimeError(f"Unable to locate serialized checkpoint headers for {model_id_or_dir!r}@{pinned_rev} (B3)")


def prevalidate_raw_hf_checkpoint_keys(
    raw_checkpoint_keys: set[str],
    hf_cfg_dict: dict[str, Any],
) -> None:
    """Fail closed BEFORE `from_pretrained()` if raw serialized checkpoint headers omit
    `embed_tokens.weight` or ANY required language-backbone tensor (B3!)."""
    if "model.language_model.embed_tokens.weight" in raw_checkpoint_keys:
        vlm_prefix = True
    elif "model.embed_tokens.weight" in raw_checkpoint_keys:
        vlm_prefix = False
    else:
        raise RuntimeError(
            "Raw serialized checkpoint headers are MISSING required embedding tensor "
            "('model.language_model.embed_tokens.weight' or 'model.embed_tokens.weight'); "
            "refusing from_pretrained() reverse tied-alias restoration from lm_head.weight (B3)"
        )
    resolved_cfg = mb70._resolve_teacher_config(hf_cfg_dict)
    required_keys = set(mb70.expected_hf_qwen_tensor_shapes(resolved_cfg, vlm_prefix=vlm_prefix).keys())
    if not resolved_cfg.tie_word_embeddings:
        required_keys.add("lm_head.weight")
    missing_in_raw = sorted(
        k for k in required_keys
        if (k not in raw_checkpoint_keys) and not (resolved_cfg.tie_word_embeddings and k == "lm_head.weight")
    )
    if missing_in_raw:
        raise RuntimeError(
            f"Raw serialized checkpoint headers are MISSING required language-backbone tensors "
            f"before model loading: {missing_in_raw[:10]} (B3)"
        )


def validate_hf_loading_info(
    loading_info: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
    hf_cfg_dict: dict[str, Any],
    *,
    raw_checkpoint_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Fail closed if HuggingFace `from_pretrained(..., output_loading_info=True)` silently
    initialized ANY required language-backbone or LM-head tensor OR reverse-aliased a missing
    `embed_tokens.weight` from `lm_head.weight` (B3!)."""
    if not isinstance(loading_info, dict):
        raise RuntimeError(f"Expected dict loading_info from from_pretrained, got {type(loading_info).__name__}")

    error_msgs = list(loading_info.get("error_msgs") or [])
    if error_msgs:
        raise RuntimeError(f"HF checkpoint loading reported errors: {error_msgs[:5]}")

    if "model.language_model.embed_tokens.weight" in state_dict:
        vlm_prefix = True
        base = "model.language_model"
    elif "model.embed_tokens.weight" in state_dict:
        vlm_prefix = False
        base = "model"
    else:
        raise RuntimeError("HF state_dict missing both 'model.language_model.embed_tokens.weight' and 'model.embed_tokens.weight'")

    resolved_cfg = mb70._resolve_teacher_config(hf_cfg_dict)
    required_keys = set(mb70.expected_hf_qwen_tensor_shapes(resolved_cfg, vlm_prefix=vlm_prefix).keys())
    if not resolved_cfg.tie_word_embeddings:
        required_keys.add("lm_head.weight")
    emb_key = f"{base}.embed_tokens.weight"

    # One-way raw manifest check BEFORE tied-alias reconciliation: `embed_tokens.weight` MUST exist
    # in the raw serialized checkpoint; ONLY tied `lm_head.weight` may be omitted (B3!).
    raw_manifest_verified = False
    if raw_checkpoint_keys is not None:
        raw_manifest_verified = True
        if emb_key not in raw_checkpoint_keys:
            raise RuntimeError(
                f"Raw checkpoint manifest is MISSING required embedding tensor {emb_key!r} "
                f"(refusing reverse tied-alias restoration from lm_head.weight, B3)"
            )
        missing_in_raw = sorted(
            k for k in required_keys
            if (k not in raw_checkpoint_keys) and not (resolved_cfg.tie_word_embeddings and k == "lm_head.weight")
        )
        if missing_in_raw:
            raise RuntimeError(
                f"Raw checkpoint manifest is MISSING required language-backbone tensors: {missing_in_raw[:10]} (B3)"
            )

    missing_keys = [str(k) for k in (loading_info.get("missing_keys") or [])]
    mismatched_raw = list(loading_info.get("mismatched_keys") or [])
    mismatched_keys = [str(item[0] if isinstance(item, (tuple, list)) else item) for item in mismatched_raw]

    bad_mismatched = [k for k in mismatched_keys if (k in required_keys or k.startswith(f"{base}.") or k == "lm_head.weight")]
    if bad_mismatched:
        raise RuntimeError(
            f"HF checkpoint has mismatched required language-backbone tensors (refusing fabricated weights): {bad_mismatched[:10]}"
        )

    allowed_tied_missing: set[str] = set()
    if resolved_cfg.tie_word_embeddings and (emb_key not in missing_keys) and (
        raw_checkpoint_keys is None or emb_key in raw_checkpoint_keys
    ):
        allowed_tied_missing.add("lm_head.weight")

    bad_missing = [
        k for k in missing_keys
        if (k in required_keys or k.startswith(f"{base}.") or k == "lm_head.weight")
        and (k not in allowed_tied_missing)
    ]
    if bad_missing:
        raise RuntimeError(
            f"HF checkpoint is MISSING required language-backbone tensors (refusing silently random-initialized weights): {bad_missing[:10]}"
        )

    return {
        "vlm_prefix": bool(vlm_prefix),
        "raw_manifest_verified": bool(raw_manifest_verified),
        "required_backbone_key_count": int(len(required_keys)),
        "total_missing_keys": int(len(missing_keys)),
        "backbone_missing_keys": 0,
        "backbone_mismatched_keys": 0,
        "allowed_tied_missing_keys": sorted(k for k in missing_keys if k in allowed_tied_missing),
    }


def _from_pretrained_dtype_kwarg(loader_fn: Any, dtype: torch.dtype) -> dict[str, Any]:
    """Use `dtype=` when supported by `transformers` to avoid `torch_dtype` deprecation warnings."""
    try:
        sig = inspect.signature(loader_fn)
        if "dtype" in sig.parameters:
            return {"dtype": dtype}
    except (TypeError, ValueError):
        pass
    return {"torch_dtype": dtype}


def load_hf_qwen35_teacher(
    model_id: str,
    *,
    device: torch.device,
    teacher_dtype: torch.dtype,
    verify_hf_parity: bool = True,
    hf_parity_tol: float = 5.0e-3,
    cache_dir: str | None = None,
) -> tuple[mb70.QwenHybridTeacher, Any, dict[str, Any]]:
    """Fail-closed HuggingFace `Qwen/Qwen3.5-0.8B` loader with strict `output_loading_info=True`
    provenance validation and live logit-parity verification (B3)."""
    try:
        import transformers
        from transformers import AutoConfig, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Real t4_pilot mode requires `transformers` installed; refusing to fall back to synthetic weights"
        ) from exc

    t0 = time.perf_counter()
    # Resolve Hub model ID to ONE immutable commit-pinned local snapshot directory BEFORE config,
    # header inspection, model loading, and tokenizer loading (eliminates Commit A->B TOCTOU, B3.1!).
    resolved_source, pinned_commit = resolve_immutable_hf_checkpoint_dir(
        model_id,
        cache_dir=cache_dir,
    )

    local_only_kw: dict[str, Any] = {"local_files_only": True}
    hf_cfg = AutoConfig.from_pretrained(resolved_source, **local_only_kw)
    hf_cfg_dict = hf_cfg.to_dict()
    archs = list(hf_cfg_dict.get("architectures") or [])

    # Validate resolved architecture against known Qwen3.5-0.8B preset if targeting official model ID
    resolved_cfg = mb70._resolve_teacher_config(hf_cfg_dict)
    if str(model_id).strip().lower() == "qwen/qwen3.5-0.8b":
        expected_08 = mb70.qwen35_0p8b_config()
        if asdict(resolved_cfg) != asdict(expected_08):
            raise RuntimeError(
                f"Loaded config for {model_id!r} diverges from verified Qwen3.5-0.8B architecture: "
                f"got {asdict(resolved_cfg)} vs expected {asdict(expected_08)}"
            )

    model_cls: Any = None
    for cand_name in (
        "Qwen3_5ForConditionalGeneration",
        "AutoModelForImageTextToText",
        "AutoModelForCausalLM",
    ):
        cand = getattr(transformers, cand_name, None)
        if cand is not None:
            if cand_name == "Qwen3_5ForConditionalGeneration" and "Qwen3_5ForConditionalGeneration" not in archs:
                continue
            model_cls = cand
            break
    if model_cls is None:
        raise RuntimeError(f"Could not resolve a transformers loader class for {model_id!r} (archs={archs})")

    # Inspect ACTUAL serialized headers from the immutable snapshot BEFORE `from_pretrained()` (B3!).
    raw_keys = inspect_raw_hf_checkpoint_keys(
        resolved_source,
        explicit_filename=hf_cfg_dict.get("transformers_weights"),
    )
    prevalidate_raw_hf_checkpoint_keys(raw_keys, hf_cfg_dict)

    load_kwargs: dict[str, Any] = {
        "low_cpu_mem_usage": True,
        "output_loading_info": True,
        "local_files_only": True,
    }
    load_kwargs.update(_from_pretrained_dtype_kwarg(model_cls.from_pretrained, torch.float32))

    loaded = model_cls.from_pretrained(resolved_source, **load_kwargs)
    if not (isinstance(loaded, tuple) and len(loaded) == 2):
        raise RuntimeError("Expected `(model, loading_info)` tuple from `from_pretrained(output_loading_info=True)`")
    hf_model, loading_info = loaded
    del loaded
    hf_model.eval()
    tokenizer = AutoTokenizer.from_pretrained(resolved_source, **local_only_kw)

    # Post-load provenance gate verifying `loading_info` + raw pre-checked shard headers!
    hf_sd = hf_model.state_dict()
    prov_summary = validate_hf_loading_info(loading_info, hf_sd, hf_cfg_dict, raw_checkpoint_keys=raw_keys)
    del loading_info

    # Extract canonical language backbone weights & run live HF vs Chord parity on GPU when VRAM permits (`#666`/`#679`!)
    canonical = mb70.extract_qwen35_or_38_macroblocks(hf_sd, hf_cfg_dict)
    parity_info: dict[str, Any] = {
        "verified": False,
        "source_format": canonical.source_format,
        "hf_model_class": model_cls.__name__,
        "hf_commit_hash": str(pinned_commit or getattr(hf_cfg, "_commit_hash", "") or ""),
        "loading_provenance": prov_summary,
    }
    if verify_hf_parity:
        probe_text = "The Chord architecture compresses Qwen3.5 hybrid macro-blocks with exact guarantees."
        enc = tokenizer(probe_text, return_tensors="pt", add_special_tokens=True)
        probe_ids = enc["input_ids"][:, :24].to(dtype=torch.long)
        if int(probe_ids.numel()) < 4:
            raise RuntimeError(
                f"Tokenizer for {model_id!r} produced only {int(probe_ids.numel())} tokens (< 4) on parity probe; "
                f"refusing synthetic token fallback (B3)"
            )
        use_gpu_parity = False
        if device.type == "cuda":
            free_vram, _ = torch.cuda.mem_get_info(device)
            hf_bytes = sum(p.numel() * p.element_size() for p in hf_model.parameters()) + sum(
                b.numel() * b.element_size() for b in hf_model.buffers()
            )
            # Sequential GPU parity needs only 1 model in FP32 + 2 GiB activation/workspace headroom
            use_gpu_parity = bool(free_vram >= hf_bytes + (2 * 1024**3))
        if use_gpu_parity:
            parity_dev = device
            with torch.no_grad():
                probe_ids_dev = probe_ids.to(device=device)
                attn_mask_dev = torch.ones_like(probe_ids_dev)
                hf_out = None
                try:
                    hf_model.to(device=device)
                    hf_out = hf_model(input_ids=probe_ids_dev, attention_mask=attn_mask_dev, use_cache=False)
                    hf_logits = hf_out.logits.float()
                finally:
                    del hf_out, hf_model
                    gc.collect()
                    torch.cuda.empty_cache()
                teacher = build_teacher_from_canonical(canonical, dtype=torch.float32, device=device)
                del hf_sd, canonical
                gc.collect()
                ch_logits = teacher(probe_ids_dev).float()
                diff = (hf_logits - ch_logits).abs()
                max_abs = float(diff.max().item())
                mean_abs = float(diff.mean().item())
                top1_match = float((hf_logits.argmax(dim=-1) == ch_logits.argmax(dim=-1)).float().mean().item())
                del hf_logits, ch_logits, diff, probe_ids_dev, attn_mask_dev
            if teacher_dtype != torch.float32:
                teacher = teacher.to(dtype=teacher_dtype)
            torch.cuda.empty_cache()
        else:
            parity_dev = torch.device("cpu")
            teacher_cpu_f32 = build_teacher_from_canonical(canonical, dtype=torch.float32, device=torch.device("cpu"))
            with torch.no_grad():
                attn_mask = torch.ones_like(probe_ids)
                hf_out = hf_model(input_ids=probe_ids, attention_mask=attn_mask, use_cache=False)
                hf_logits = hf_out.logits.float()
                ch_logits = teacher_cpu_f32(probe_ids).float()
                diff = (hf_logits - ch_logits).abs()
                max_abs = float(diff.max().item())
                mean_abs = float(diff.mean().item())
                top1_match = float((hf_logits.argmax(dim=-1) == ch_logits.argmax(dim=-1)).float().mean().item())
                del hf_out, hf_logits, ch_logits, diff
            del hf_model, hf_sd, canonical
            gc.collect()
            teacher = teacher_cpu_f32.to(device=device, dtype=teacher_dtype)
            del teacher_cpu_f32
            gc.collect()
        if (not math.isfinite(max_abs)) or max_abs > hf_parity_tol:
            raise RuntimeError(
                f"Live HF vs QwenHybridTeacher logit parity failed: max_abs={max_abs:.3e} > tol={hf_parity_tol:.3e}"
            )
        parity_info.update({
            "verified": True,
            "parity_device": str(parity_dev),
            "probe_tokens": int(probe_ids.numel()),
            "max_abs_logit_diff": max_abs,
            "mean_abs_logit_diff": mean_abs,
            "top1_match_rate": top1_match,
        })
    else:
        del hf_model
        gc.collect()
        teacher = build_teacher_from_canonical(canonical, dtype=teacher_dtype, device=device)
        del hf_sd, canonical
        gc.collect()
    if not _all_params_finite(teacher):
        raise ValueError(f"Teacher parameters overflowed or became non-finite after cast to {teacher_dtype}")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    parity_info["load_time_s"] = time.perf_counter() - t0
    parity_info["teacher_params"] = mb70.count_parameters(teacher)
    return teacher, tokenizer, parity_info


# ============================================================================
# SECTION 4: Dataset Builders (Planted Smoke vs Real Article-Level WikiText-2)
# ============================================================================


def _random_clos3_dense(
    out_dim: int,
    in_dim: int,
    b: int,
    gen: torch.Generator,
    scale: float = 0.25,
) -> torch.Tensor:
    """Construct a dense matrix with exact Clos-3 structure (`b` blocks)."""
    a_in = in_dim // b
    a_out = out_dim // b
    a_mid = min(a_in, a_out)
    b1 = torch.randn((b, a_mid, a_in), generator=gen, dtype=torch.float64) * (1.0 / math.sqrt(a_in))
    b2 = torch.randn((a_mid, b, b), generator=gen, dtype=torch.float64) * (1.0 / math.sqrt(b))
    b3 = torch.randn((b, a_out, a_mid), generator=gen, dtype=torch.float64) * (scale / math.sqrt(a_mid))
    return tr70.clos_dense(b1, b2, b3)


def build_smoke_planted_teacher_and_data(
    *,
    seed: int = 2026,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    use_clos3: bool = True,
    attn_mode: str = "anchor_exact",
    window_size: int = 4,
    page_size: int = 4,
    sink_tokens: int = 4,
    page_outliers: int = 1,
    secant_rank: int = 2,
    page_open_tol: float | None = None,
    per_layer_ffn_sizes: tuple[int, ...] | None = None,
    tie_word_embeddings: bool | None = None,
    n_calib: int = 8,
    n_heal: int = 12,
    n_val: int = 4,
) -> tuple[
    mb70.QwenHybridTeacher,
    mb70.ChordV70Config,
    list[tuple[torch.Tensor, torch.Tensor]],
    list[tuple[torch.Tensor, torch.Tensor]],
    list[tuple[torch.Tensor, torch.Tensor]],
    dict[str, Any],
]:
    """Construct a tiny, fast (`< 20s` CPU) planted-subspace hybrid teacher (`d_T=32 -> d_S=16`)
    with structured multi-document token streams for deterministic `--smoke` testing."""
    if tie_word_embeddings is True:
        raise ValueError(
            "--tie-word-embeddings is incompatible with --smoke (smoke planted teacher has "
            "tie_word_embeddings=False and d_S=16 != d_T=32)"
        )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    vocab_size = 64
    d_t = 32
    d_s = 16
    n_macros = 2
    n_deltas = 2
    d_ff_t = 64
    d_ff_s = 32
    n_k_h = 2
    n_v_h = 2
    d_k_t = 8
    d_v_t = 8
    r_k_s = 6
    r_v_s = 8
    attn_q_h = 2
    attn_kv_h = 2
    attn_hd = 16
    clos_b = 4

    t_cfg = mb70.QwenHybridTeacherConfig(
        vocab_size=vocab_size,
        hidden_size=d_t,
        n_macro_blocks=n_macros,
        delta_per_macro=n_deltas,
        ffn_size=d_ff_t,
        delta_num_k_heads=n_k_h,
        delta_num_v_heads=n_v_h,
        delta_head_k_dim=d_k_t,
        delta_head_v_dim=d_v_t,
        conv_kernel_size=4,
        attn_num_q_heads=attn_q_h,
        attn_num_kv_heads=attn_kv_h,
        attn_head_dim=attn_hd,
        partial_rotary_factor=0.25,
        rope_theta=1.0e4,
        rms_norm_eps=1.0e-6,
        rmsnorm_unit_offset=True,
        tie_word_embeddings=False,
    )
    s_cfg = mb70.ChordV70Config(
        vocab_size=vocab_size,
        hidden_size=d_s,
        n_macro_blocks=n_macros,
        delta_per_macro=n_deltas,
        ffn_size=d_ff_s,
        delta_num_k_heads=n_k_h,
        delta_num_v_heads=n_v_h,
        delta_head_k_dim=r_k_s,
        delta_head_v_dim=r_v_s,
        conv_kernel_size=4,
        attn_num_q_heads=attn_q_h,
        attn_num_kv_heads=attn_kv_h,
        attn_head_dim=attn_hd,
        partial_rotary_factor=0.25,
        rope_theta=1.0e4,
        rms_norm_eps=1.0e-6,
        clos_b=clos_b,
        use_clos3=bool(use_clos3),
        strict_clos3=bool(use_clos3),
        attn_mode=str(attn_mode),
        window_size=int(window_size),
        page_size=int(page_size),
        secant_rank=int(secant_rank),
        page_open_tol=page_open_tol,
        sink_tokens=int(sink_tokens),
        page_outliers=int(page_outliers),
        tie_word_embeddings=False,
        absorbed_rms_gains=True,
        per_layer_ffn_sizes=per_layer_ffn_sizes,
    )

    teacher = mb70.QwenHybridTeacher(t_cfg).double()
    raw_u = torch.randn((d_t, d_t), generator=gen, dtype=torch.float64)
    q_full, _ = torch.linalg.qr(raw_u)
    uq_true = q_full[:, :d_s]
    u_perp = q_full[:, d_s:]
    lam = math.sqrt(float(d_s) / float(d_t))
    inv_lam = 1.0 / lam
    inv_scale_in = math.sqrt(float(d_s) / float(d_t))

    with torch.no_grad():
        e_sig = torch.randn((vocab_size, d_s), generator=gen, dtype=torch.float64) * 0.65
        e_nuis = torch.randn((vocab_size, d_t - d_s), generator=gen, dtype=torch.float64) * 0.06
        e_nuis[40:] = torch.randn((vocab_size - 40, d_t - d_s), generator=gen, dtype=torch.float64) * 3.5
        teacher.embed_tokens.weight.copy_(inv_lam * (e_sig @ uq_true.T) + e_nuis @ u_perp.T)

        fn_off = torch.randn(d_t, generator=gen, dtype=torch.float64) * 0.10
        teacher.final_norm.weight.copy_(fn_off)
        eff_fn = 1.0 + fn_off
        w_head_s = torch.randn((vocab_size, d_s), generator=gen, dtype=torch.float64) * 0.70
        w_head_nuis = torch.randn((vocab_size, d_t - d_s), generator=gen, dtype=torch.float64) * 0.04
        w_head_nuis[40:] = torch.randn((vocab_size - 40, d_t - d_s), generator=gen, dtype=torch.float64) * 3.0
        teacher.lm_head.weight.copy_(
            ((inv_scale_in * (w_head_s @ uq_true.T)) + (w_head_nuis @ u_perp.T)) / eff_fn.unsqueeze(0)
        )

        for blk in teacher.macro_blocks:
            for dl in blk.deltas:
                in_off = torch.randn(d_t, generator=gen, dtype=torch.float64) * 0.10
                post_off = torch.randn(d_t, generator=gen, dtype=torch.float64) * 0.10
                dl.input_norm.weight.copy_(in_off)
                dl.post_attn_norm.weight.copy_(post_off)
                eff_in = 1.0 + in_off
                eff_post = 1.0 + post_off

                dm = dl.mixer
                qkv_s = torch.randn((dm.qkv_dim, d_s), generator=gen, dtype=torch.float64) * 0.30
                qkv_s[: n_k_h * d_k_t].view(n_k_h, d_k_t, d_s)[:, r_k_s:, :] *= 0.08
                qkv_s[n_k_h * d_k_t : 2 * n_k_h * d_k_t].view(n_k_h, d_k_t, d_s)[:, r_k_s:, :] *= 0.08
                qkv_nuis = torch.randn((dm.qkv_dim, d_t - d_s), generator=gen, dtype=torch.float64) * 0.06
                dm.in_proj_qkv.weight.copy_(
                    (inv_scale_in * (qkv_s @ uq_true.T) + qkv_nuis @ u_perp.T) / eff_in.unsqueeze(0)
                )

                z_s = torch.randn((dm.value_dim, d_s), generator=gen, dtype=torch.float64) * 0.28
                dm.in_proj_z.weight.copy_((inv_scale_in * (z_s @ uq_true.T)) / eff_in.unsqueeze(0))
                a_s = torch.randn((n_v_h, d_s), generator=gen, dtype=torch.float64) * 0.20
                b_s = torch.randn((n_v_h, d_s), generator=gen, dtype=torch.float64) * 0.20
                dm.in_proj_a.weight.copy_((inv_scale_in * (a_s @ uq_true.T)) / eff_in.unsqueeze(0))
                dm.in_proj_b.weight.copy_((inv_scale_in * (b_s @ uq_true.T)) / eff_in.unsqueeze(0))
                dm.A_log.copy_(torch.full((n_v_h,), -0.6, dtype=torch.float64))
                dm.dt_bias.copy_(torch.full((n_v_h,), -0.3, dtype=torch.float64))
                dm.conv1d.weight.copy_(torch.randn(dm.conv1d.weight.shape, generator=gen, dtype=torch.float64) * 0.35)
                dm.norm.weight.copy_(
                    torch.ones(d_v_t, dtype=torch.float64) + 0.05 * torch.randn(d_v_t, generator=gen, dtype=torch.float64)
                )

                wo_s = _random_clos3_dense(d_s, dm.value_dim, clos_b, gen, scale=0.35)
                wo_nuis = torch.randn((d_t - d_s, dm.value_dim), generator=gen, dtype=torch.float64) * 0.05
                dm.out_proj.weight.copy_(inv_lam * (uq_true @ wo_s) + u_perp @ wo_nuis)

                wg_s = torch.randn((d_ff_s, d_s), generator=gen, dtype=torch.float64) * 0.30
                wu_s = torch.randn((d_ff_s, d_s), generator=gen, dtype=torch.float64) * 0.30
                wd_s = torch.randn((d_s, d_ff_s), generator=gen, dtype=torch.float64) * 0.25
                c_g = torch.exp(torch.randn(d_ff_s, generator=gen, dtype=torch.float64) * 0.35)
                g_eps = 0.02 * torch.randn(wg_s.shape, generator=gen, dtype=torch.float64)
                wg_dup = torch.cat([wg_s, wg_s + g_eps], dim=0)
                wu_dup = torch.cat([0.6 * wu_s * c_g.unsqueeze(1), 0.4 * wu_s / c_g.unsqueeze(1)], dim=0)
                wd_dup = torch.cat([wd_s / c_g.unsqueeze(0), wd_s * c_g.unsqueeze(0)], dim=1)
                dl.mlp.gate_proj.weight.copy_((inv_scale_in * (wg_dup @ uq_true.T)) / eff_post.unsqueeze(0))
                dl.mlp.up_proj.weight.copy_((inv_scale_in * (wu_dup @ uq_true.T)) / eff_post.unsqueeze(0))
                dl.mlp.down_proj.weight.copy_(inv_lam * (uq_true @ wd_dup))

            al = blk.attn
            in_a = torch.randn(d_t, generator=gen, dtype=torch.float64) * 0.10
            post_a = torch.randn(d_t, generator=gen, dtype=torch.float64) * 0.10
            al.input_norm.weight.copy_(in_a)
            al.post_attn_norm.weight.copy_(post_a)
            eff_ina = 1.0 + in_a
            eff_posta = 1.0 + post_a
            am = al.mixer
            q_s = torch.randn((am.q_proj.weight.shape[0], d_s), generator=gen, dtype=torch.float64) * 0.28
            k_s = torch.randn((am.k_proj.weight.shape[0], d_s), generator=gen, dtype=torch.float64) * 0.28
            v_s = torch.randn((am.v_proj.weight.shape[0], d_s), generator=gen, dtype=torch.float64) * 0.28
            o_s = _random_clos3_dense(d_s, am.o_proj.weight.shape[1], clos_b, gen, scale=0.35)
            am.q_proj.weight.copy_((inv_scale_in * (q_s @ uq_true.T)) / eff_ina.unsqueeze(0))
            am.k_proj.weight.copy_((inv_scale_in * (k_s @ uq_true.T)) / eff_ina.unsqueeze(0))
            am.v_proj.weight.copy_((inv_scale_in * (v_s @ uq_true.T)) / eff_ina.unsqueeze(0))
            am.o_proj.weight.copy_(inv_lam * (uq_true @ o_s))
            am.q_norm.weight.copy_(torch.randn(attn_hd, generator=gen, dtype=torch.float64) * 0.08)
            am.k_norm.weight.copy_(torch.randn(attn_hd, generator=gen, dtype=torch.float64) * 0.08)

            wg_a = torch.randn((d_ff_s, d_s), generator=gen, dtype=torch.float64) * 0.30
            wu_a = torch.randn((d_ff_s, d_s), generator=gen, dtype=torch.float64) * 0.30
            wd_a = torch.randn((d_s, d_ff_s), generator=gen, dtype=torch.float64) * 0.25
            c_ga = torch.exp(torch.randn(d_ff_s, generator=gen, dtype=torch.float64) * 0.35)
            g_ea = 0.02 * torch.randn(wg_a.shape, generator=gen, dtype=torch.float64)
            wg_adup = torch.cat([wg_a, wg_a + g_ea], dim=0)
            wu_adup = torch.cat([0.55 * wu_a * c_ga.unsqueeze(1), 0.45 * wu_a / c_ga.unsqueeze(1)], dim=0)
            wd_adup = torch.cat([wd_a / c_ga.unsqueeze(0), wd_a * c_ga.unsqueeze(0)], dim=1)
            al.mlp.gate_proj.weight.copy_((inv_scale_in * (wg_adup @ uq_true.T)) / eff_posta.unsqueeze(0))
            al.mlp.up_proj.weight.copy_((inv_scale_in * (wu_adup @ uq_true.T)) / eff_posta.unsqueeze(0))
            al.mlp.down_proj.weight.copy_(inv_lam * (uq_true @ wd_adup))

    teacher = teacher.to(device=device, dtype=dtype)
    teacher.eval()

    active_vocab = 40
    ranks = torch.arange(1, active_vocab + 1, dtype=torch.float64)
    unigram_p = ranks.pow(-1.05)
    unigram_p = unigram_p / unigram_p.sum()

    # Ensure BOTH Doc 0 AND held-out Doc 1 span genuine remote compressed pages under grouped_paged
    # (`>= W + (p_sinks + 1) * P + 1` tokens per doc) while keeping non-grouped_paged smoke sequences
    # bit-identical (`seq_len=16, split_base=9`)!
    if str(attn_mode) == "grouped_paged":
        p_sinks = (int(sink_tokens) + int(page_size) - 1) // max(1, int(page_size)) if int(sink_tokens) > 0 else 0
        doc_min = max(13, int(window_size) + (p_sinks + 1) * int(page_size) + 1)
        smoke_seq_len = max(27, 2 * doc_min + 1)
        split_base = doc_min
    else:
        smoke_seq_len = max(16, int(window_size) + int(page_size) + 8)
        split_base = max(9, int(window_size) + int(page_size) + 1)

    @torch.no_grad()
    def _sample_teacher_batches(n_batches: int, bsz: int = 2, seq_len: int = smoke_seq_len) -> list[tuple[torch.Tensor, torch.Tensor]]:
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(n_batches):
            toks = torch.zeros((bsz, seq_len), dtype=torch.long)
            docs = torch.zeros((bsz, seq_len), dtype=torch.long)
            for b_i in range(bsz):
                # Keep first doc long enough for genuine remote & compressed pages!
                split_pt = min(seq_len - 2, split_base + (b_i % 2))
                docs[b_i, split_pt:] = 1
                toks[b_i, 0] = int(torch.multinomial(unigram_p, 1, generator=gen).item())
            for t in range(1, seq_len):
                logits_t = teacher(toks[:, :t].to(device=device), doc_ids=docs[:, :t].to(device=device))[:, -1, :].detach().double().cpu()
                logits_active = logits_t[:, :active_vocab] / 0.85
                probs_t = F.softmax(logits_active, dim=-1)
                for b_i in range(bsz):
                    split_pt = min(seq_len - 2, split_base + (b_i % 2))
                    if t == split_pt:
                        toks[b_i, t] = int(torch.multinomial(unigram_p, 1, generator=gen).item())
                    else:
                        toks[b_i, t] = int(torch.multinomial(probs_t[b_i], 1, generator=gen).item())
            out.append((toks, docs))
        return out

    calib_batches = _sample_teacher_batches(int(n_calib), bsz=2, seq_len=smoke_seq_len)
    heal_batches = _sample_teacher_batches(int(n_heal), bsz=2, seq_len=smoke_seq_len)
    val_batches = _sample_teacher_batches(int(n_val), bsz=2, seq_len=smoke_seq_len)
    meta = {
        "dataset": "synthetic_planted_teacher_sampled_smoke",
        "calib_tokens": sum(int(x.numel()) for x, _ in calib_batches),
        "heal_pool_tokens": sum(int(x.numel()) for x, _ in heal_batches),
        "val_tokens": sum(int(x.numel()) for x, _ in val_batches),
        "vocab_size": vocab_size,
    }
    return teacher, s_cfg, calib_batches, heal_batches, val_batches, meta


# Matches single-char or multi-char top-level WikiText article headings (`= A =`, `= Title =`)
# while strictly excluding nested headings (`== Sub ==`, `=== Sub ===`) and bare `= =` (B4!).
_WIKITEXT_ARTICLE_HEADER_RE = re.compile(r"^\s*=\s+([^=\s](?:.*[^=\s])?)\s+=\s*$")


def _reconstruct_wikitext_articles(rows: Iterable[dict[str, Any]]) -> list[str]:
    """Reconstruct full WikiText-2 articles using top-level `= Title =` headings (B4)."""
    articles: list[str] = []
    cur_lines: list[str] = []
    for row in rows:
        txt = row.get("text", "")
        if not isinstance(txt, str):
            continue
        stripped = txt.strip()
        if not stripped:
            continue
        if _WIKITEXT_ARTICLE_HEADER_RE.match(stripped) and cur_lines:
            articles.append("\n".join(cur_lines))
            cur_lines = [stripped]
        else:
            cur_lines.append(stripped)
    if cur_lines:
        articles.append("\n".join(cur_lines))
    return articles


def _build_gpt2_byte_level_char_to_byte() -> dict[str, int]:
    """Exact GPT-2 / HuggingFace `ByteLevel` Unicode-symbol -> raw-byte bijection (256 entries)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_BYTE_LEVEL_CHAR_TO_BYTE: dict[str, int] = _build_gpt2_byte_level_char_to_byte()


def _tokenize_with_exact_utf8_byte_spans(
    tokenizer: Any,
    text: str,
    *,
    eos_id: int | None = None,
) -> tuple[list[int], list[int] | None]:
    """Tokenize `text` preserving provably exact per-token UTF-8 source byte spans (B5!).

    Returns `(token_ids, byte_spans)` where `byte_spans[k]` is the exact UTF-8 byte count
    attributed to token `k` (counting `0` source bytes for synthetic appended EOS tokens):
      - Path A (Exact per-token raw-byte reconstruction, e.g. Qwen3.5 / Qwen2 / GPT-2 / Llama-3,
        including ByteLevel BPE merges AND added Unicode tokens): decodes each token ID directly
        to raw bytes (via `added_tokens_decoder` or GPT-2 `ByteLevel` bijection) and verifies
        bit-exact concatenation equality against `sub_txt.encode("utf-8")`.
      - Path B (Strict unambiguous `offset_mapping` partition): accepts ONLY strictly
        contiguous, non-overlapping, non-empty per-token UTF-8 spans covering the exact
        entire byte length of `sub_txt` (ZERO heuristic `divmod` splitting!).
      - Fail-closed: returns `byte_spans = None` whenever shared/overlapping offsets or
        missing byte provenance occur, so callers omit `val_bpb` rather than fabricating bytes.
    """
    ids: list[int] = []
    spans: list[int] = []
    offsets_exact = True
    added_decoder = getattr(tokenizer, "added_tokens_decoder", None)
    if not isinstance(added_decoder, dict):
        added_decoder = {}

    for ch_start in range(0, len(text), 16384):
        sub_txt = text[ch_start : ch_start + 16384]
        try:
            enc = tokenizer(
                sub_txt,
                add_special_tokens=False,
                truncation=False,
                return_offsets_mapping=True,
            )
            sub_ids = [int(t) for t in enc["input_ids"]]
            sub_offs = enc.get("offset_mapping")
        except (TypeError, ValueError, NotImplementedError):
            enc = tokenizer(sub_txt, add_special_tokens=False, truncation=False)
            sub_ids = [int(t) for t in enc["input_ids"]]
            sub_offs = None

        ids.extend(sub_ids)
        if not offsets_exact:
            continue

        expected_utf8 = sub_txt.encode("utf-8")

        # Path A: Verify bit-exact per-token raw-byte reconstruction (ByteLevel + added Unicode tokens)
        byte_level_spans: list[int] | None = None
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            try:
                tok_strs = tokenizer.convert_ids_to_tokens(sub_ids)
            except Exception:
                tok_strs = None
            if isinstance(tok_strs, list) and len(tok_strs) == len(sub_ids):
                raw_chunks: list[bytes] = []
                cand_spans: list[int] = []
                all_provable = True
                for tid, ts in zip(sub_ids, tok_strs):
                    if tid in added_decoder:
                        added_obj = added_decoder[tid]
                        content_str = str(getattr(added_obj, "content", added_obj))
                        raw_b = content_str.encode("utf-8")
                        raw_chunks.append(raw_b)
                        cand_spans.append(len(raw_b))
                        continue
                    if not isinstance(ts, str):
                        all_provable = False
                        break
                    bs_tok: list[int] = []
                    for ch in ts:
                        b_val = _GPT2_BYTE_LEVEL_CHAR_TO_BYTE.get(ch)
                        if b_val is None:
                            all_provable = False
                            break
                        bs_tok.append(b_val)
                    if not all_provable:
                        break
                    raw_chunks.append(bytes(bs_tok))
                    cand_spans.append(len(bs_tok))
                if all_provable and b"".join(raw_chunks) == expected_utf8:
                    byte_level_spans = cand_spans

        if byte_level_spans is not None:
            spans.extend(byte_level_spans)
        elif sub_offs is not None and len(sub_offs) == len(sub_ids):
            # Path B: Strict contiguous non-overlapping UTF-8 offset partition ONLY (fail closed on ambiguity, B5!)
            char_byte_pos = [0] * (len(sub_txt) + 1)
            acc = 0
            for ci, ch in enumerate(sub_txt):
                acc += len(ch.encode("utf-8"))
                char_byte_pos[ci + 1] = acc
            cursor_b = 0
            sub_spans: list[int] = []
            for c0, c1 in sub_offs:
                c0_i = int(c0)
                c1_i = int(c1)
                if c0_i < 0 or c1_i > len(sub_txt) or c1_i <= c0_i:
                    offsets_exact = False
                    break
                b0 = char_byte_pos[c0_i]
                b1 = char_byte_pos[c1_i]
                # Reject ANY shared, overlapping, or gapped offset span!
                if b0 != cursor_b or b1 <= b0:
                    offsets_exact = False
                    break
                sub_spans.append(b1 - b0)
                cursor_b = b1
            if offsets_exact and cursor_b != len(expected_utf8):
                offsets_exact = False
            if offsets_exact:
                spans.extend(sub_spans)
        else:
            offsets_exact = False

    if eos_id is not None and ids:
        ids.append(int(eos_id))
        if offsets_exact:
            # Explicit policy: synthetic EOS delimiter contributes 0 source-text UTF-8 bytes!
            spans.append(0)

    return ids, (spans if offsets_exact else None)


def _allocate_balanced_article_quotas(lengths: Sequence[int], needed_tokens: int) -> list[int]:
    """Deterministic integer water-filling token quota allocator across calibration articles.

    Guarantees `0 <= quotas[i] <= lengths[i]` for every article and `sum(quotas) == min(needed_tokens, sum(lengths))`,
    ensuring every non-empty article contributes a balanced contiguous prefix rather than letting
    a single long article monopolize the entire calibration budget.
    """
    n_art = len(lengths)
    if n_art == 0 or needed_tokens <= 0:
        return [0] * n_art
    total_avail = sum(max(0, int(ln)) for ln in lengths)
    if total_avail <= needed_tokens:
        return [max(0, int(ln)) for ln in lengths]

    caps = [max(0, int(ln)) for ln in lengths]
    quotas = [0] * n_art
    remaining = int(needed_tokens)
    active = [i for i, ln in enumerate(caps) if ln > 0]
    while remaining > 0 and active:
        k = len(active)
        base = remaining // k
        if base == 0:
            for idx in active:
                if remaining <= 0:
                    break
                quotas[idx] += 1
                remaining -= 1
            break
        capped_any = False
        next_active: list[int] = []
        for idx in active:
            rem_cap = caps[idx] - quotas[idx]
            if rem_cap <= base:
                quotas[idx] += rem_cap
                remaining -= rem_cap
                capped_any = True
            else:
                next_active.append(idx)
        if capped_any:
            active = next_active
            continue
        extra = remaining - base * k
        for pos, idx in enumerate(active):
            add = base + (1 if pos < extra else 0)
            quotas[idx] += add
            remaining -= add
        break
    return quotas


def load_wikitext2_batches(
    tokenizer: Any,
    *,
    seq_len: int,
    batch_size: int,
    calib_batches_n: int,
    heal_batches_n: int,
    val_batches_n: int,
    calib_articles_n: int = 32,
    cache_dir: str | None = None,
) -> tuple[
    list[tuple[torch.Tensor, torch.Tensor]],
    list[tuple[torch.Tensor, torch.Tensor]],
    list[tuple[torch.Tensor, torch.Tensor]],
    dict[str, Any],
]:
    """Fail-closed real HuggingFace `wikitext-2-raw-v1` loader with article-level document
    boundaries (B4), diverse multi-article evenly-spaced S2 calibration (`calib_articles_n`),
    strict document-disjoint calib/healing splits (A4), and exact token-to-byte source spans
    for scored same-doc targets (B5)."""
    if int(calib_articles_n) <= 0:
        raise ValueError(f"calib_articles_n must be >= 1, got {calib_articles_n}")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Real t4_pilot mode requires `datasets` installed for WikiText-2; refusing synthetic fallback"
        ) from exc

    ds_kwargs: dict[str, Any] = {}
    if cache_dir is not None:
        ds_kwargs["cache_dir"] = cache_dir
    ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train", **ds_kwargs)
    ds_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation", **ds_kwargs)

    eos_id = getattr(tokenizer, "eos_token_id", None)

    def _pack_articles(
        articles: Sequence[str],
        max_batches: int,
        start_doc_id: int = 0,
        track_bytes: bool = False,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int, int, int | None]:
        needed_tokens = max_batches * batch_size * seq_len
        tok_buf: list[int] = []
        doc_buf: list[int] = []
        byte_buf: list[int] | None = [] if track_bytes else None
        doc_idx = int(start_doc_id)
        used_articles = 0
        for art in articles:
            ids, spans = _tokenize_with_exact_utf8_byte_spans(tokenizer, art, eos_id=eos_id)
            used_articles += 1
            if not ids:
                continue
            tok_buf.extend(ids)
            doc_buf.extend([doc_idx] * len(ids))
            if byte_buf is not None:
                if spans is None or len(spans) != len(ids):
                    byte_buf = None
                else:
                    byte_buf.extend(spans)
            doc_idx += 1
            if len(tok_buf) >= needed_tokens:
                break

        stride = batch_size * seq_len
        usable_batches = min(max_batches, len(tok_buf) // stride)
        if usable_batches == 0:
            raise RuntimeError(
                f"WikiText-2 split yielded only {len(tok_buf)} tokens (< batch_size*seq_len={stride})"
            )
        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        scored_utf8_bytes: int | None = 0 if byte_buf is not None else None
        for bi in range(usable_batches):
            s = bi * stride
            e = s + stride
            t_ten = torch.tensor(tok_buf[s:e], dtype=torch.long).view(batch_size, seq_len)
            d_ten = torch.tensor(doc_buf[s:e], dtype=torch.long).view(batch_size, seq_len)
            batches.append((t_ten, d_ten))
            if byte_buf is not None and scored_utf8_bytes is not None:
                b_ten = torch.tensor(byte_buf[s:e], dtype=torch.long).view(batch_size, seq_len)
                same_doc = d_ten[:, 1:].eq(d_ten[:, :-1])
                scored_utf8_bytes += int(b_ten[:, 1:][same_doc].sum().item())
        return batches, used_articles, doc_idx, scored_utf8_bytes

    def _pack_diverse_calib(
        articles: Sequence[str],
        max_batches: int,
        target_articles: int,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], set[int], int, int, int]:
        n_art = len(articles)
        if n_art < 2:
            raise RuntimeError(
                f"WikiText-2 train yielded only {n_art} article(s); need >= 2 for doc-disjoint calib/heal splits"
            )
        stride = batch_size * seq_len
        needed_tokens = max_batches * stride
        # Avoid fragmenting sequences into tiny sub-sentence slivers while maximizing article diversity
        min_tok_per_art = min(64, max(16, int(seq_len)))
        max_diverse = max(1, needed_tokens // min_tok_per_art)
        eff_target = min(int(target_articles), max_diverse, n_art - 1)
        if eff_target == 1:
            selected_indices = [0]
        else:
            selected_indices = [(i * (n_art - 1)) // (eff_target - 1) for i in range(eff_target)]

        chosen_set: set[int] = set()
        tokenized_pool: list[tuple[int, list[int]]] = []
        avail_tokens = 0
        for idx in selected_indices:
            chosen_set.add(idx)
            ids, _ = _tokenize_with_exact_utf8_byte_spans(tokenizer, articles[idx], eos_id=eos_id)
            if ids:
                tokenized_pool.append((idx, ids))
                avail_tokens += len(ids)

        # Deterministic top-up ONLY if evenly-spaced articles fell short of `needed_tokens`
        # (always reserving >= 1 train article for strict doc-disjoint healing!)
        if avail_tokens < needed_tokens:
            for idx in range(n_art):
                if idx in chosen_set:
                    continue
                if len(chosen_set) >= n_art - 1:
                    break
                chosen_set.add(idx)
                ids, _ = _tokenize_with_exact_utf8_byte_spans(tokenizer, articles[idx], eos_id=eos_id)
                if ids:
                    tokenized_pool.append((idx, ids))
                    avail_tokens += len(ids)
                    if avail_tokens >= needed_tokens:
                        break

        tokenized_pool.sort(key=lambda pair: pair[0])
        quotas = _allocate_balanced_article_quotas([len(ids) for _, ids in tokenized_pool], needed_tokens)

        tok_buf: list[int] = []
        doc_buf: list[int] = []
        doc_idx = 0
        used_art_indices: set[int] = set()
        for (art_idx, ids), q_i in zip(tokenized_pool, quotas):
            if q_i <= 0:
                continue
            tok_buf.extend(ids[:q_i])
            doc_buf.extend([doc_idx] * q_i)
            doc_idx += 1
            used_art_indices.add(art_idx)

        usable_batches = min(max_batches, len(tok_buf) // stride)
        if usable_batches == 0:
            raise RuntimeError(
                f"WikiText-2 diverse calibration yielded only {len(tok_buf)} tokens (< batch_size*seq_len={stride})"
            )
        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        actual_doc_ids: set[int] = set()
        for bi in range(usable_batches):
            s = bi * stride
            e = s + stride
            t_ten = torch.tensor(tok_buf[s:e], dtype=torch.long).view(batch_size, seq_len)
            d_ten = torch.tensor(doc_buf[s:e], dtype=torch.long).view(batch_size, seq_len)
            actual_doc_ids.update(d_ten.reshape(-1).tolist())
            batches.append((t_ten, d_ten))
        return batches, used_art_indices, doc_idx, len(actual_doc_ids), eff_target

    train_articles = _reconstruct_wikitext_articles(ds_train)
    val_articles = _reconstruct_wikitext_articles(ds_val)

    calib_batches, calib_art_indices, next_doc_id, calib_actual_articles, calib_eff_target = _pack_diverse_calib(
        train_articles,
        calib_batches_n,
        int(calib_articles_n),
    )
    remaining_train_articles = [art for idx, art in enumerate(train_articles) if idx not in calib_art_indices]
    if not remaining_train_articles:
        raise RuntimeError(
            f"WikiText-2 train exhausted all {len(train_articles)} articles during calibration ({calib_batches_n} batches)"
        )
    heal_batches, heal_art_used, _, _ = _pack_articles(remaining_train_articles, heal_batches_n, start_doc_id=next_doc_id, track_bytes=False)
    val_batches, val_art_used, _, val_scored_bytes = _pack_articles(val_articles, val_batches_n, start_doc_id=0, track_bytes=True)

    calib_article_hashes = sorted({
        hashlib.sha256(" ".join(train_articles[idx].strip().split()).encode("utf-8")).hexdigest()
        for idx in calib_art_indices
        if train_articles[idx].strip()
    })
    val_article_hashes = sorted({
        hashlib.sha256(" ".join(art.strip().split()).encode("utf-8")).hexdigest()
        for art in val_articles
        if art.strip()
    })
    meta = {
        "dataset": "Salesforce/wikitext/wikitext-2-raw-v1",
        "article_level_doc_ids": True,
        "calib_heal_document_disjoint": True,
        "calib_sampling_strategy": "evenly_spaced_balanced_waterfill",
        "bpb_eos_byte_policy": "synthetic_eos_counts_0_source_bytes",
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "calib_batches": len(calib_batches),
        "calib_articles_requested": int(calib_articles_n),
        "calib_articles_target": int(calib_eff_target),
        "calib_articles": int(calib_actual_articles),
        "calib_article_indices_count": int(len(calib_art_indices)),
        "calib_article_hashes": calib_article_hashes,
        "val_article_hashes": val_article_hashes,
        "calib_train_total_articles": int(len(train_articles)),
        "calib_tokens": sum(int(x.numel()) for x, _ in calib_batches),
        "heal_pool_batches": len(heal_batches),
        "heal_pool_articles": int(heal_art_used),
        "heal_pool_tokens": sum(int(x.numel()) for x, _ in heal_batches),
        "val_batches": len(val_batches),
        "val_articles": int(val_art_used),
        "val_tokens": sum(int(x.numel()) for x, _ in val_batches),
        "val_scored_utf8_bytes": None if val_scored_bytes is None else int(val_scored_bytes),
    }
    return calib_batches, heal_batches, val_batches, meta


# ============================================================================
# SECTION 5: Chord v7.0 -> Chunked-Vocab Guarded O6 Optimizer (B1, B6, A1, A2)
# ============================================================================


def build_v70_atg_param_groups(
    model: mb70.ChordV70Model,
    *,
    base_lr: float,
    base_wd: float = 0.01,
    norm_box_bound: float | None = 4.0,
    max_rect_group_params: int | None = None,
    ns_cadence: int | None = None,
) -> list[dict[str, Any]]:
    """Classify EVERY trainable parameter of `ChordV70Model` into the 4 Lean-verified ATG
    geometries (`clos3_block`, `rect_matrix`, `{tied_vocab,vocab,head}_row`, `filter_dw`,
    `scalar_softsign`) with ZERO AdamW fallback groups and exact `4.0 B/param` O6 state.

    Note on rectangular Clos-3 legs (e.g. `[b, a_mid, a_in]` with `a_mid != a_in`):
    these are explicitly routed to `rect_matrix` with `monarch_factors=3` and balanced
    3-leg weight decay `exact_k_factor_wd`, while square `[..., k, k]` legs receive
    batched `clos3_block` updates.

    Memory safety on 16 GB Tesla T4: `rect_matrix` parameters are split in original mixed
    `model.parameters()` order into chunks of at most `max_rect_group_params` (default `2` when
    `hidden_size >= 640` for Point B/C/D VRAM safety, `8` when `hidden_size < 640`) and then
    sorted descending by largest same-shape bucket footprint so `ChordATGOptim.step()` never
    stacks 4+ wide `[6144, d_S]` matrices into a single multi-GiB FP64 transient batch while
    still running the widest buckets before cumulative staging accumulates (100% bit-identical
    math, `-700+ MiB` lower Point-C Step-2 peak VRAM, B1!).
    """
    eff_max_rect = (
        int(max_rect_group_params)
        if max_rect_group_params is not None
        else (2 if int(model.cfg.hidden_size) >= 640 else 8)
    )
    if eff_max_rect <= 0:
        raise ValueError(f"max_rect_group_params must be > 0, got {eff_max_rect}")
    if ns_cadence is not None:
        if isinstance(ns_cadence, bool) or (not isinstance(ns_cadence, int)) or ns_cadence < 1:
            raise ValueError(f"ns_cadence must be int >= 1 or None, got {ns_cadence!r}")
    if norm_box_bound is not None:
        if isinstance(norm_box_bound, bool) or (not math.isfinite(float(norm_box_bound))) or float(norm_box_bound) <= 0.0:
            raise ValueError(f"norm_box_bound must be positive finite float or None, got {norm_box_bound!r}")
        nb_f: float | None = float(norm_box_bound)
    else:
        nb_f = None

    assigned: set[int] = set()
    groups: list[dict[str, Any]] = []

    def _add_group(
        params: list[nn.Parameter],
        kind: str,
        *,
        lr_mult: float = 1.0,
        monarch_factors: int = 1,
        wd: float = 0.0,
        base_wd_val: float = 0.0,
        box_bounds: tuple[float, float] | None = None,
    ) -> None:
        if not params:
            return
        if kind == "rect_matrix":
            # Preserve mixed `model.parameters()` slicing (NEVER pre-group identical wide shapes!)
            # so `core_gs.sort(key=_group_peak_key, reverse=True)` achieves minimum cumulative Step-2 peak (B1!)
            for st_i in range(0, len(params), eff_max_rect):
                sub_params = params[st_i : st_i + eff_max_rect]
                groups.append({
                    "params": sub_params,
                    "kind": kind,
                    "lr": float(base_lr) * float(lr_mult),
                    "weight_decay": float(wd),
                    "lr_mult": float(lr_mult),
                    "monarch_factors": int(monarch_factors),
                    "base_wd": float(base_wd_val),
                    "use_mup": False,
                    "box_bounds": box_bounds,
                })
            return
        groups.append({
            "params": params,
            "kind": kind,
            "lr": float(base_lr) * float(lr_mult),
            "weight_decay": float(wd),
            "lr_mult": float(lr_mult),
            "monarch_factors": int(monarch_factors),
            "base_wd": float(base_wd_val),
            "use_mup": False,
            "box_bounds": box_bounds,
        })

    # 1. Geometry A (`clos3_block`) + rectangular legs of `Clos3LinearV70` (balanced 3-leg WD!)
    clos_sq_ps: list[nn.Parameter] = []
    clos_rect_ps: list[nn.Parameter] = []
    wd_clos3 = v65.exact_k_factor_wd(base_lr, base_wd, 3, 1.0) if (base_wd > 0.0 and base_lr > 0.0) else 0.0
    for mod in model.modules():
        if isinstance(mod, mb70.Clos3LinearV70):
            for leg in (mod.b1, mod.b2, mod.b3):
                if (not leg.requires_grad) or (id(leg) in assigned):
                    continue
                assigned.add(id(leg))
                if leg.ndim >= 2 and leg.size(-1) == leg.size(-2):
                    clos_sq_ps.append(leg)
                else:
                    clos_rect_ps.append(leg)
    _add_group(clos_sq_ps, "clos3_block", monarch_factors=3, wd=wd_clos3, base_wd_val=base_wd)
    _add_group(clos_rect_ps, "rect_matrix", monarch_factors=3, wd=wd_clos3, base_wd_val=base_wd)

    # 2. Geometry C (`tied_vocab_row`, `vocab_row`, `head_row`, WD=0.0)
    emb_map: dict[int, nn.Parameter] = {}
    head_map: dict[int, nn.Parameter] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding):
            w = mod.weight
            if w.requires_grad and id(w) not in assigned:
                emb_map[id(w)] = w
        elif isinstance(mod, nn.Linear) and (name in ("head", "lm_head") or name.endswith(".lm_head")):
            w = mod.weight
            if w.requires_grad and id(w) not in assigned:
                head_map[id(w)] = w
    tied_ids = set(emb_map) & set(head_map)
    tied_ps = [emb_map[pid] for pid in emb_map if pid in tied_ids]
    vocab_ps = [emb_map[pid] for pid in emb_map if pid not in tied_ids]
    head_ps = [head_map[pid] for pid in head_map if pid not in tied_ids]
    for p in (*tied_ps, *vocab_ps, *head_ps):
        assigned.add(id(p))
    _add_group(tied_ps, "tied_vocab_row", wd=0.0, base_wd_val=0.0)
    _add_group(vocab_ps, "vocab_row", wd=0.0, base_wd_val=0.0)
    _add_group(head_ps, "head_row", wd=0.0, base_wd_val=0.0)

    # 3. Geometry D1 (`filter_dw`): SegConjConv4SiLU lag filters `[C, K]` & depthwise Conv1d/Conv2d
    dw_ps: list[nn.Parameter] = []
    for mod in model.modules():
        if isinstance(mod, mb70.SegConjConv4SiLU):
            for p in (mod.w_a, mod.w_b, mod.w_c):
                if p.requires_grad and id(p) not in assigned:
                    assigned.add(id(p))
                    dw_ps.append(p)
        elif isinstance(mod, (nn.Conv1d, nn.Conv2d)) and mod.groups == mod.in_channels == mod.out_channels:
            w = mod.weight
            if w.requires_grad and id(w) not in assigned:
                assigned.add(id(w))
                dw_ps.append(w)
    _add_group(dw_ps, "filter_dw", wd=base_wd, base_wd_val=base_wd)

    # 4. Geometry D2 (`scalar_softsign`): RMSNormV70 / RMSNormGatedV70 with Lean Part V.4 box bounds!
    norm_gain_ps: list[nn.Parameter] = []
    for mod in model.modules():
        if isinstance(mod, (mb70.RMSNormV70, mb70.RMSNormGatedV70)):
            w = getattr(mod, "weight", None)
            if isinstance(w, nn.Parameter) and w.requires_grad and id(w) not in assigned:
                assigned.add(id(w))
                norm_gain_ps.append(w)
    _add_group(
        norm_gain_ps,
        "scalar_softsign",
        wd=0.0,
        base_wd_val=0.0,
        box_bounds=None if nb_f is None else (-nb_f, nb_f),
    )

    # 5. Remaining parameters: 2D+ -> Geometry B (`rect_matrix`), 0D/1D -> Geometry D2 (`scalar_softsign`)
    rect_ps: list[nn.Parameter] = []
    scalar_ps: list[nn.Parameter] = []
    for p in model.parameters():
        if (not p.requires_grad) or (id(p) in assigned):
            continue
        assigned.add(id(p))
        if p.ndim >= 2:
            rect_ps.append(p)
        else:
            scalar_ps.append(p)
    _add_group(rect_ps, "rect_matrix", wd=base_wd, base_wd_val=base_wd)
    _add_group(scalar_ps, "scalar_softsign", wd=0.0, base_wd_val=0.0)

    # Order non-vocab groups by descending largest same-shape bucket footprint so the widest FP64
    # Newton-Schulz transients execute BEFORE `ChordATGOptim.step()` staging accumulates (bit-identical,
    # saves +430 MiB peak VRAM on Point C `768/2688`!)
    vocab_kinds = {"tied_vocab_row", "vocab_row", "head_row", "pos_row"}
    core_gs = [g for g in groups if str(g["kind"]) not in vocab_kinds]
    vocab_gs = [g for g in groups if str(g["kind"]) in vocab_kinds]

    def _group_peak_key(g: dict[str, Any]) -> tuple[int, int, int]:
        by_shp: dict[tuple[int, ...], int] = {}
        max_one = 0
        tot_el = 0
        for p in g["params"]:
            n = int(p.numel())
            tot_el += n
            if n > max_one:
                max_one = n
            shp = tuple(int(x) for x in p.shape)
            by_shp[shp] = by_shp.get(shp, 0) + n
        largest_same_shape = max(by_shp.values(), default=0)
        return (largest_same_shape, max_one, tot_el)

    core_gs.sort(key=_group_peak_key, reverse=True)
    if ns_cadence is not None:
        for g in core_gs:
            g["ns_cadence"] = int(ns_cadence)
    groups = core_gs + vocab_gs

    expected_ids = {id(p) for p in model.parameters() if p.requires_grad}
    covered_ids = [id(p) for g in groups for p in g["params"]]
    if len(covered_ids) != len(set(covered_ids)):
        raise AssertionError("Duplicate trainable parameter across v7.0 ATG optimizer groups")
    if set(covered_ids) != expected_ids:
        raise AssertionError("Missing trainable parameter in v7.0 ATG optimizer groups")
    if not all(g["kind"] in opt67.VALID_KINDS for g in groups):
        raise AssertionError("Invalid ATG optimizer kind in v7.0 groups")
    return groups


def _tensor_storage_abs_byte_span(t: torch.Tensor) -> tuple[str, int, int] | None:
    """Return exact `(device_str, abs_byte_lo, abs_byte_hi)` for a non-empty tensor (handles negative/zero strides)."""
    if t.numel() == 0 or t.is_sparse:
        return None
    ptr = int(t.untyped_storage().data_ptr())
    elem = int(t.element_size())
    base_off = int(t.storage_offset()) * elem
    lo_off = base_off
    hi_off = base_off
    for sz, st in zip(t.shape, t.stride()):
        if sz > 1:
            span = (int(sz) - 1) * int(st) * elem
            if span >= 0:
                hi_off += span
            else:
                lo_off += span
    return (str(t.device), ptr + lo_off, ptr + hi_off + elem)


def _has_internal_storage_overlap(t: torch.Tensor) -> bool:
    """Return True iff two distinct logical indices of `t` map to the same memory offset."""
    if t.numel() <= 1 or t.is_contiguous():
        return False
    dims = [(abs(int(st)), int(sz)) for sz, st in zip(t.shape, t.stride()) if int(sz) > 1]
    dims.sort(key=lambda pair: pair[0])
    max_reach = 0
    for abs_st, sz in dims:
        if abs_st == 0 or abs_st <= max_reach:
            return True
        max_reach += (sz - 1) * abs_st
    return False


def _validate_o6_step_buffers_disjoint_and_writable(
    vocab_groups: Sequence[dict[str, Any]],
    active_vocab: Sequence[tuple[dict[str, Any], nn.Parameter]],
    vocab_state: dict[nn.Parameter, dict[str, Any]],
    core_opt: opt67.ChordATGOptim | None,
    *,
    grads_writable: bool = False,
) -> None:
    """Fail-closed preflight BEFORE unscaling, Phase 1, or Phase 2A (`core_opt.step()`) verifying:
    1. Every existing `vocab_state` entry has valid structure (`dict`, int `step >= 0`, dense FP32
       writable `momentum` matching `p.shape` and `p.device` for active vocab params, B4!).
    2. Every active writable parameter/state tensor (and active grad when `grads_writable=True`, B5!)
       is writable, non-sparse, non-inference, non-conj/neg, and free of internal storage overlap.
    3. ALL parameters and ALL state tensors — INCLUDING inactive (`grad is None`) params/state and
       orphan state entries (B3!) — are registered so NO active writable buffer overlaps ANY other
       writable buffer, gradient, or inactive/orphan storage!"""
    by_dev: dict[str, list[tuple[int, int, bool, str]]] = {}

    def _register(t: torch.Tensor, *, writable: bool, label: str) -> None:
        if t.is_sparse:
            raise ValueError(f"Sparse tensor {label} is not supported in ChunkedVocabO6Optimizer (B4-pilot)")
        if writable:
            if t.is_inference():
                raise ValueError(f"Writable buffer {label} is an inference tensor (B4-pilot)")
            if t.is_conj() or t.is_neg():
                raise ValueError(f"Writable buffer {label} has conjugate/negative view flag (B4-pilot)")
            if _has_internal_storage_overlap(t):
                raise ValueError(f"Writable buffer {label} has internal storage overlap (B4-pilot)")
        span = _tensor_storage_abs_byte_span(t)
        if span is None:
            return
        dev_str, lo_b, hi_b = span
        by_dev.setdefault(dev_str, []).append((lo_b, hi_b, writable, label))

    # 1. Strictly validate EVERY existing `vocab_state` entry schema (active, inactive, AND orphan, B3/B4/B5!)
    allowed_vocab_state_keys = {"step", "momentum"}
    for st_idx, (st_p, st) in enumerate(vocab_state.items()):
        if not isinstance(st_p, torch.Tensor):
            raise ValueError(
                f"Malformed vocab_state[{st_idx}] key: expected Tensor parameter, got {type(st_p).__name__} (B4)"
            )
        if not isinstance(st, dict):
            raise ValueError(f"Malformed vocab_state[{st_idx}]: expected dict, got {type(st).__name__} (B4)")
        st_keys = set(st.keys())
        if st_keys != allowed_vocab_state_keys:
            raise ValueError(
                f"Malformed vocab_state[{st_idx}]: expected exact keys {sorted(allowed_vocab_state_keys)}, "
                f"got {sorted(st_keys)} (B4)"
            )
        step_val = st["step"]
        if isinstance(step_val, bool) or (not isinstance(step_val, int)) or step_val < 0:
            raise ValueError(f"Malformed vocab_state[{st_idx}]['step']: expected non-negative int, got {step_val!r} (B4)")
        mom = st["momentum"]
        if not isinstance(mom, torch.Tensor):
            raise ValueError(f"Malformed vocab_state[{st_idx}]['momentum']: expected Tensor, got {type(mom).__name__} (B4)")
        if mom.is_sparse:
            raise ValueError(f"Malformed vocab_state[{st_idx}]['momentum']: sparse tensor unsupported (B4)")
        if tuple(mom.shape) != tuple(st_p.shape):
            raise ValueError(
                f"Malformed vocab_state[{st_idx}]['momentum'] shape {tuple(mom.shape)} != param shape {tuple(st_p.shape)} (B4)"
            )
        if mom.device != st_p.device:
            raise ValueError(
                f"Malformed vocab_state[{st_idx}]['momentum'] device {mom.device} != param device {st_p.device} (B4)"
            )
        if mom.dtype != torch.float32:
            raise ValueError(
                f"Malformed vocab_state[{st_idx}]['momentum'] dtype {mom.dtype} != torch.float32 (B4)"
            )
        if mom.is_inference() or mom.is_conj() or mom.is_neg() or _has_internal_storage_overlap(mom):
            raise ValueError(
                f"Malformed vocab_state[{st_idx}]['momentum']: non-writable or internally overlapping storage (B4)"
            )

    # 2. Register ALL vocab params (active writable + inactive protected) & ALL vocab_state entries (incl. orphans, B3!)
    seen_vocab_state_keys: set[int] = set()
    idx_v = 0
    for g in vocab_groups:
        for p in g["params"]:
            is_act = p.grad is not None
            _register(p, writable=is_act, label=f"vocab_param[{idx_v}]")
            if is_act and p.grad is not None:
                _register(p.grad, writable=bool(grads_writable), label=f"vocab_grad[{idx_v}]")
            st = vocab_state.get(p)
            if st is not None:
                seen_vocab_state_keys.add(id(p))
                _register(st["momentum"], writable=is_act, label=f"vocab_mom[{idx_v}]")
            idx_v += 1
    for orph_i, (st_p, st) in enumerate(vocab_state.items()):
        if id(st_p) not in seen_vocab_state_keys:
            _register(st["momentum"], writable=False, label=f"vocab_orphan_mom[{orph_i}]")
            _register(st_p, writable=False, label=f"vocab_orphan_param[{orph_i}]")

    # 3. Register ALL core_opt params (active writable + inactive protected) & ALL core_opt.state entries (incl. orphans, B3/B4!)
    if core_opt is not None:
        seen_core_state_keys: set[int] = set()
        idx_c = 0
        for g in core_opt.param_groups:
            for p in g["params"]:
                is_act = p.grad is not None
                _register(p, writable=is_act, label=f"core_param[{idx_c}]")
                if is_act and p.grad is not None:
                    _register(p.grad, writable=bool(grads_writable), label=f"core_grad[{idx_c}]")
                st_c = core_opt.state.get(p)
                if st_c is not None:
                    seen_core_state_keys.add(id(p))
                    if not isinstance(st_c, dict):
                        raise ValueError(f"Malformed core_opt.state for core_param[{idx_c}]: expected dict (B4)")
                    for skey, sv in st_c.items():
                        if isinstance(sv, torch.Tensor):
                            _register(sv, writable=is_act, label=f"core_{skey}[{idx_c}]")
                idx_c += 1
        for orph_c, (st_p, st_c) in enumerate(core_opt.state.items()):
            if id(st_p) not in seen_core_state_keys:
                if not isinstance(st_c, dict):
                    raise ValueError(
                        f"Malformed orphan core_opt.state[{orph_c}]: expected dict, got {type(st_c).__name__} (B4)"
                    )
                for skey, sv in st_c.items():
                    if isinstance(sv, torch.Tensor):
                        _register(sv, writable=False, label=f"core_orphan_{skey}[{orph_c}]")
                if isinstance(st_p, torch.Tensor):
                    _register(st_p, writable=False, label=f"core_orphan_param[{orph_c}]")

    # 4. O(N log N) sweep-line per device catches EVERY overlapping writable<->writable, writable<->grad,
    #    and writable<->inactive/orphan interval!
    for dev_str, intervals in by_dev.items():
        if len(intervals) <= 1:
            continue
        intervals.sort(key=lambda item: (item[0], item[1]))
        active: list[tuple[int, int, bool, str]] = []
        for lo_b, hi_b, w_cur, lbl_cur in intervals:
            active = [it for it in active if it[1] > lo_b]
            for _a_lo, _a_hi, w_prev, lbl_prev in active:
                if w_cur or w_prev:
                    raise ValueError(
                        f"Overlapping optimizer buffers on {dev_str}: {lbl_prev} overlaps {lbl_cur}; "
                        f"aborting before mutation to preserve strict atomicity (B3/B4/B5)"
                    )
            active.append((lo_b, hi_b, w_cur, lbl_cur))


_V70_F32_UNIT: float = float(2.0 ** -24)
_V70_F64_UNIT: float = float(2.0 ** -53)
_V70_F32_MIN_NORMAL: float = float(torch.finfo(torch.float32).tiny)
_V70_F64_MIN_SUB: float = float(math.nextafter(0.0, 1.0))


def _higham_gamma_f32(k: int) -> float:
    """Outward-safe IEEE-754 binary32 Higham factor `gamma_k = (k*u)/(1 - k*u)`."""
    ku = float(k) * _V70_F32_UNIT
    if ku >= 0.5:
        return float("inf")
    return (ku / (1.0 - ku)) * (1.0 + 4.0 * _V70_F64_UNIT)


_V70_REDUCE_BLK: int = 64
_V70_GAMMA_BLK64: float = _higham_gamma_f32(_V70_REDUCE_BLK)


def _blocked_f32_sum_f64(x_f32: torch.Tensor) -> torch.Tensor:
    """Two-stage blocked-64 FP32 -> FP64 row reduction (`64x` fewer FP64 ops on `1/64`-rate FP64 GPUs, `#637`)."""
    n_blk = int(x_f32.size(0))
    flat = x_f32.reshape(n_blk, -1)
    d_elem = int(flat.size(1))
    if d_elem == 0:
        return torch.zeros((n_blk,), device=flat.device, dtype=torch.float64)
    if d_elem <= _V70_REDUCE_BLK:
        return flat.sum(dim=-1, dtype=torch.float64)
    q = d_elem // _V70_REDUCE_BLK
    full_d = q * _V70_REDUCE_BLK
    out = flat[:, :full_d].reshape(n_blk, q, _V70_REDUCE_BLK).sum(dim=-1).sum(dim=-1, dtype=torch.float64)
    if full_d < d_elem:
        out = out + flat[:, full_d:].sum(dim=-1, dtype=torch.float64)
    return out


def _f32_sq_sum_ub_f64(t_f32: torch.Tensor) -> torch.Tensor:
    """Unconditional 1D FP64 upper bound on `||t_f32||_F^2` via blocked-64 FP32 -> FP64 reduction
    (covers FP32 squaring, blocked-64 FP32 sum, FTZ, and outer FP64 sum; `#623`, `#637`)."""
    p = int(t_f32.size(-2)) * int(t_f32.size(-1))
    sq_sum_d = _blocked_f32_sum_f64(t_f32 * t_f32)
    p_u64 = float(p + 16) * _V70_F64_UNIT
    inv_f32 = (1.0 / (1.0 - _V70_F32_UNIT)) * (1.0 / (1.0 - _V70_GAMMA_BLK64))
    scale_d = inv_f32 * (1.0 / (1.0 - p_u64)) * (1.0 + 16.0 * _V70_F64_UNIT)
    add_d = (2.0 * float(p) * _V70_F32_MIN_NORMAL) * inv_f32 * (1.0 + 16.0 * _V70_F64_UNIT)
    return sq_sum_d * scale_d + add_d


def _device_supports_bf16_ns(device: torch.device) -> bool:
    """True on native BF16 Tensor-Core CUDA (`SM >= 8.0`) and CPU; pre-SM80 CUDA falls back to IEEE FP32 NS (`#634`)."""
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        major, _minor = torch.cuda.get_device_capability(device)
        return int(major) >= 8
    if device.type == "cpu":
        return True
    return False


def _run_ns_iters_bf16(y_f32: torch.Tensor, steps: int, order: str) -> torch.Tensor:
    """BF16 Tensor-Core Newton-Schulz iterations (`121 TFLOPS` on `sm_89` L4 = `2.8–3.9x` faster than FP32)
    with exact dyadic coefficients (`1.5, -0.5` / `1.875, -1.25, 0.375`), promoted to FP32 for Higham certification (`#634`)."""
    if isinstance(steps, bool) or (not isinstance(steps, int)) or steps < 1:
        raise ValueError(f"steps must be int >= 1, got {steps!r}")
    if order not in opt67.VALID_NS_ORDERS:
        raise ValueError(f"Unknown ns_order={order!r}; expected one of {sorted(opt67.VALID_NS_ORDERS)}")
    n_blk, m, n = y_f32.shape
    s_min = min(m, n)
    if s_min <= 1 or n_blk == 0:
        return y_f32.float()
    y = y_f32.to(dtype=torch.bfloat16)
    tall = m >= n
    if order == "cubic":
        eye15_2 = opt67._get_eye_cached(s_min, y.device, torch.bfloat16, 1.5).expand(n_blk, s_min, s_min)
        if tall:
            for _ in range(int(steps)):
                poly = torch.baddbmm(eye15_2, y.transpose(-1, -2), y, beta=1.0, alpha=-0.5)
                y = torch.bmm(y, poly)
        else:
            for _ in range(int(steps)):
                poly = torch.baddbmm(eye15_2, y, y.transpose(-1, -2), beta=1.0, alpha=-0.5)
                y = torch.bmm(poly, y)
    else:
        eye15_8 = opt67._get_eye_cached(s_min, y.device, torch.bfloat16, 1.875).expand(n_blk, s_min, s_min)
        if tall:
            for _ in range(int(steps)):
                g = torch.bmm(y.transpose(-1, -2), y)
                poly = torch.baddbmm(eye15_8, g, g, beta=1.0, alpha=0.375).add_(g, alpha=-1.25)
                y = torch.bmm(y, poly)
        else:
            for _ in range(int(steps)):
                g = torch.bmm(y, y.transpose(-1, -2))
                poly = torch.baddbmm(eye15_8, g, g, beta=1.0, alpha=0.375).add_(g, alpha=-1.25)
                y = torch.bmm(poly, y)
    return y.float()


@contextlib.contextmanager
def _strict_ieee_fp32_matmul() -> Iterator[None]:
    """Ensure strict IEEE-754 FP32 CUDA matmul (no TF32) without touching global/mkldnn state (`#623`/`#627` B2)."""
    cuda_mm = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    if cuda_mm is None:
        yield
        return
    try:
        prev_global_mm = torch.get_float32_matmul_precision()
    except RuntimeError:
        prev_global_mm = None
    if prev_global_mm == "medium":
        mkldnn_be = getattr(torch.backends, "mkldnn", None)
        mk_before = getattr(mkldnn_be, "fp32_precision", None) if mkldnn_be is not None else None
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.set_float32_matmul_precision("medium")
            if (
                mkldnn_be is not None
                and mk_before is not None
                and getattr(mkldnn_be, "fp32_precision", None) != mk_before
            ):
                mkldnn_be.fp32_precision = mk_before
        return
    try:
        prev_allow = bool(cuda_mm.allow_tf32)
    except RuntimeError:
        prev_prec = str(cuda_mm.fp32_precision)
        if prev_prec == "ieee":
            yield
            return
        cuda_mm.fp32_precision = "ieee"
        try:
            yield
        finally:
            cuda_mm.fp32_precision = prev_prec
        return
    if prev_allow:
        cuda_mm.allow_tf32 = False
        try:
            yield
        finally:
            cuda_mm.allow_tf32 = prev_allow
        return
    global_prec = getattr(torch.backends, "fp32_precision", "none")
    cuda_prec = getattr(cuda_mm, "fp32_precision", "none")
    if cuda_prec not in ("ieee", "none") or (cuda_prec == "none" and global_prec not in ("ieee", "none")):
        cuda_mm.fp32_precision = "ieee"
        try:
            yield
        finally:
            cuda_mm.fp32_precision = cuda_prec
        return
    yield


def _fp32_safe_frob_norm_stats(
    flat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Overflow/underflow-proof FP32 Frobenius normalization with blocked-64 FP32 -> FP64 scalar norm reduction
    (ZERO full-size FP64 buffers, ZERO FP64 GEMMs, `#619`, `#637`)."""
    max_abs = flat.abs().amax(dim=-1)
    all_fin = torch.isfinite(flat).all(dim=-1)
    nz = all_fin & (max_abs > 0.0) & torch.isfinite(max_abs)
    safe_scale_f32 = torch.where(nz, max_abs, 1.0)
    scaled_f32 = torch.where(nz[:, None], flat / safe_scale_f32[:, None], 0.0)
    frob_scaled_d = torch.sqrt(_blocked_f32_sum_f64(scaled_f32 * scaled_f32).clamp_min(0.0))
    frob_d = torch.where(nz, frob_scaled_d * safe_scale_f32.double(), 0.0)
    return frob_d, safe_scale_f32, scaled_f32, frob_scaled_d, nz, all_fin


def _fp32_inward_unit_vectors(
    scaled_f32: torch.Tensor,
    frob_scaled_d: torch.Tensor,
    active: torch.Tensor,
) -> torch.Tensor:
    """Outward-safe FP32 Frobenius unit vector normalization guaranteeing `||u||_F <= 1.0` strictly."""
    d_elem = int(scaled_f32.size(-1))
    margin = _higham_gamma_f32(72) + float(d_elem + 16) * _V70_F64_UNIT
    denom_f32 = torch.where(active, frob_scaled_d * (1.0 + margin), 1.0).float()
    return torch.where(active[:, None], scaled_f32 / denom_f32[:, None], 0.0)


def _fp32_inward_unit_matrices(
    y_f32: torch.Tensor,
    active: torch.Tensor,
) -> torch.Tensor:
    """Zero-FP64-GEMM, zero-`eigvalsh`, strict-IEEE-FP32 early-exit 3-probe Cholesky spectral certificate
    with unconditional Higham Gram + Weyl-Cholesky rounding bounds guaranteeing `opNormRect(Y_out) <= 1.0`
    strictly across every valid IEEE-754 FP32 accumulation order & FTZ mode (`#619`, `#623` B1, `#637`)."""
    n_blk, m, n = y_f32.shape
    if n_blk == 0 or m == 0 or n == 0:
        return y_f32
    dev = y_f32.device
    s_min = min(m, n)
    s_max = max(m, n)
    mn = m * n
    allow_early_exit = not opt67._in_special_dispatch_mode()
    y = torch.where(active[:, None, None], y_f32.float(), 0.0)
    # Integer bit-test is immune to FTZ (`torch.set_flush_denormal(True)`), preventing subnormal off-diagonals
    # from being misclassified as zero (`#627`).
    nz_mask = (y.contiguous().view(torch.int32) & 0x7FFFFFFF) != 0
    is_diag_like = (nz_mask.sum(dim=-1).amax(dim=-1) <= 1) & (nz_mask.sum(dim=-2).amax(dim=-1) <= 1)
    del nz_mask
    max_abs = y.abs().amax(dim=(-2, -1))
    all_fin = torch.isfinite(y).all(dim=(-2, -1))
    nz = active & all_fin & (max_abs > 0.0) & torch.isfinite(max_abs)
    safe_sy_f32 = torch.where(nz, max_abs, 1.0)
    safe_sy_d = safe_sy_f32.double()
    y_u = torch.where(nz[:, None, None], y / safe_sy_f32[:, None, None], 0.0)

    # Blocked-64 FP32 -> FP64 Frobenius upper bound on Y_u (ZERO FP64 GEMMs; |Y_u| <= 1 so never overflows)
    frob_y_u_sq_ub_d = _f32_sq_sum_ub_f64(y_u)
    frob_y_u_ub_d = torch.sqrt(frob_y_u_sq_ub_d.clamp_min(0.0)) * (1.0 + 4.0 * _V70_F64_UNIT)
    err_yu_div_d = (
        (_V70_F32_UNIT / (1.0 - _V70_F32_UNIT)) * frob_y_u_ub_d
        + (math.sqrt(float(mn)) / (1.0 - _V70_F32_UNIT)) * _V70_F32_MIN_NORMAL
    )

    # Fast exit #0: if every active non-diagonal matrix is ALREADY certified `<= 1.0` by `||Y||_2 <= ||Y||_F`,
    # skip Gram GEMM, Cholesky, and `L @ L^T` completely!
    frob_op_ub_d = safe_sy_d * (frob_y_u_ub_d + err_yu_div_d) * (1.0 + 8.0 * _V70_F64_UNIT)
    need_gram = nz & (~is_diag_like) & (frob_op_ub_d > 1.0)
    if allow_early_exit and not bool(need_gram.any().item()):
        over_diag = nz & is_diag_like & (max_abs.double() > 1.0)
        if not bool(over_diag.any().item()):
            return y
        numer_d = 1.0 - 4.0 * _V70_F32_UNIT - math.sqrt(float(mn)) * _V70_F32_MIN_NORMAL
        ratio_diag = torch.where(over_diag, (numer_d / (1.0 + 4.0 * _V70_F32_UNIT)), 1.0).float()
        return torch.where(over_diag[:, None, None], y_u * ratio_diag[:, None, None], y)

    gamma_gram = _higham_gamma_f32(s_max + 2)
    gamma_chol = _higham_gamma_f32(s_min + 2)
    if math.isfinite(gamma_gram):
        err_gram_d = (
            gamma_gram * frob_y_u_sq_ub_d + 2.0 * float(s_min * (s_max + 2)) * _V70_F32_MIN_NORMAL
        ) * (1.0 + 8.0 * _V70_F64_UNIT)
    else:
        err_gram_d = torch.full_like(frob_y_u_sq_ub_d, float("inf"))

    with _strict_ieee_fp32_matmul():
        # 1. Strict IEEE-754 FP32 Gram matrix (ZERO FP64 GEMMs!)
        gram = torch.bmm(y_u.transpose(-1, -2), y_u) if m >= n else torch.bmm(y_u, y_u.transpose(-1, -2))
        g_sym = 0.5 * (gram + gram.transpose(-1, -2))
        del gram
        gram_fin = all_fin & torch.isfinite(g_sym).all(dim=(-2, -1))

        # 1D [N] FP64 scalar scale tracking prevents overflow/underflow at 1e+-30 with 0 FP64 GEMMs
        sc = g_sym.abs().amax(dim=(-2, -1))
        nz_g = need_gram & gram_fin & (sc > 0.0) & torch.isfinite(sc)
        safe_sc_f32 = torch.where(nz_g, sc, 1.0)
        safe_sc_d = safe_sc_f32.double()
        g_u = torch.where(nz_g[:, None, None], g_sym / safe_sc_f32[:, None, None], 0.0)
        del g_sym

        frob_g_u_sq_ub_d = _f32_sq_sum_ub_f64(g_u)
        frob_g_u_ub_d = torch.sqrt(frob_g_u_sq_ub_d.clamp_min(0.0)) * (1.0 + 4.0 * _V70_F64_UNIT)
        # Pure FP32 row sum with unconditional Higham row-sum bound (0 FP64 matrix reductions!)
        row_abs_max_d = g_u.abs().sum(dim=-1).amax(dim=-1).double()
        if math.isfinite(gamma_chol):
            gersh_u_d = (
                (row_abs_max_d + float(s_min) * _V70_F32_MIN_NORMAL) / (1.0 - gamma_chol)
            ) * (1.0 + 8.0 * _V70_F64_UNIT)
        else:
            gersh_u_d = torch.full_like(row_abs_max_d, float("inf"))
        ub_u_d = torch.where(nz_g, torch.minimum(gersh_u_d, frob_g_u_ub_d), 0.0)
        err_gu_scale_d = (
            (_V70_F32_UNIT / (1.0 - _V70_F32_UNIT)) * frob_g_u_ub_d
            + (float(s_min) / (1.0 - _V70_F32_UNIT)) * _V70_F32_MIN_NORMAL
        ) * (1.0 + 8.0 * _V70_F64_UNIT)

        # 2. Early-exit 3-probe sequential FP32 Cholesky:
        #    Shot 1 certifies <= 1.0 with zero shrinkage (~95%+ of cubic NS buckets exit here, skipping Shot 2 & 3!);
        #    Shot 2 tightly certifies typical quintic/BF16 NS outputs (pays err_gram_d only once!);
        #    Shot 3 absorbs worst-case adversarial +err_gram_u_d Gram round-up (never falls back to Gershgorin).
        scale_prod_d = (safe_sy_d * safe_sy_d * safe_sc_d).clamp_min(1.0e-300)
        c_base_u_d = 1.0 / scale_prod_d
        err_gram_u_d = err_gram_d / safe_sc_d
        m1 = max(2.0e-3, float(8 * s_min + 32) * _V70_F32_UNIT)
        m2 = max(2.0e-2, float(4 * s_min + 32) * _V70_F32_UNIT)
        c1_denom = (1.0 + gamma_chol * float(s_min) + m1) if math.isfinite(gamma_chol) else float("inf")
        c1_u = torch.minimum(
            ub_u_d,
            ((c_base_u_d - err_gram_u_d - err_gu_scale_d) / c1_denom).clamp_min(0.0),
        ).float()
        c2_u = torch.minimum(ub_u_d, (c_base_u_d * (1.0 + m2) + err_gu_scale_d).clamp_min(0.0)).float()
        c3_u = torch.minimum(
            ub_u_d,
            ((1.05 * c_base_u_d + err_gram_u_d + err_gu_scale_d) * (1.0 + m2)).clamp_min(0.0),
        ).float()

        eye_f32 = opt67._get_eye_cached(s_min, dev, torch.float32)
        a_tmp = torch.where(nz_g[:, None, None], c1_u[:, None, None] * eye_f32 - g_u, eye_f32)
        l_win, info1 = torch.linalg.cholesky_ex(a_tmp, check_errors=False)
        ok_win = nz_g & info1.eq(0) & torch.isfinite(l_win).all(dim=(-2, -1))
        c_win = c1_u.clone() if allow_early_exit else c1_u
        del a_tmp, info1

        need2 = nz_g & (~ok_win)
        if allow_early_exit:
            any_need2, any_ok_win = torch.stack((need2.any(), ok_win.any())).tolist()
            if bool(any_need2):
                idx2 = need2.nonzero(as_tuple=False).squeeze(-1)
                a2 = c2_u[idx2, None, None] * eye_f32 - g_u[idx2]
                l2, info2 = torch.linalg.cholesky_ex(a2, check_errors=False)
                ok2 = info2.eq(0) & torch.isfinite(l2).all(dim=(-2, -1))
                if bool(ok2.any().item()):
                    win2 = idx2[ok2]
                    l_win[win2] = l2[ok2]
                    c_win[win2] = c2_u[win2]
                    ok_win[win2] = True
                    any_ok_win = True
                del a2, l2, info2, ok2, idx2
                need3 = nz_g & (~ok_win)
                if bool(need3.any().item()):
                    idx3 = need3.nonzero(as_tuple=False).squeeze(-1)
                    a3 = c3_u[idx3, None, None] * eye_f32 - g_u[idx3]
                    l3, info3 = torch.linalg.cholesky_ex(a3, check_errors=False)
                    ok3 = info3.eq(0) & torch.isfinite(l3).all(dim=(-2, -1))
                    if bool(ok3.any().item()):
                        win3 = idx3[ok3]
                        l_win[win3] = l3[ok3]
                        c_win[win3] = c3_u[win3]
                        ok_win[win3] = True
                        any_ok_win = True
                    del a3, l3, info3, ok3, idx3
                del need3
            run_res = bool(any_ok_win)
        else:
            a_tmp = torch.where(need2[:, None, None], c2_u[:, None, None] * eye_f32 - g_u, eye_f32)
            l_cur, info2 = torch.linalg.cholesky_ex(a_tmp, check_errors=False)
            ok2 = need2 & info2.eq(0) & torch.isfinite(l_cur).all(dim=(-2, -1))
            l_win = torch.where(ok2[:, None, None], l_cur, l_win)
            c_win = torch.where(ok2, c2_u, c_win)
            ok_win = ok_win | ok2
            del a_tmp, l_cur, info2, ok2
            need3 = nz_g & (~ok_win)
            a_tmp = torch.where(need3[:, None, None], c3_u[:, None, None] * eye_f32 - g_u, eye_f32)
            l_cur, info3 = torch.linalg.cholesky_ex(a_tmp, check_errors=False)
            ok3 = need3 & info3.eq(0) & torch.isfinite(l_cur).all(dim=(-2, -1))
            l_win = torch.where(ok3[:, None, None], l_cur, l_win)
            c_win = torch.where(ok3, c3_u, c_win)
            ok_win = ok_win | ok3
            del a_tmp, l_cur, info3, ok3, need3
            run_res = True
        del need2

        # 3. A posteriori pure-FP32 Weyl-Cholesky residual (ZERO FP64 GEMMs!)
        if run_res:
            a_win = torch.where(ok_win[:, None, None], c_win[:, None, None] * eye_f32 - g_u, 0.0)
            l_tril = torch.where(ok_win[:, None, None], torch.tril(l_win), 0.0)
            del l_win, g_u
            p_mat = torch.bmm(l_tril, l_tril.transpose(-2, -1))
            r_mat = a_win - p_mat
            del a_win, p_mat
        else:
            del l_win, g_u

    if run_res:
        frob_r_ub_d = torch.sqrt(_f32_sq_sum_ub_f64(r_mat).clamp_min(0.0)) * (1.0 + 4.0 * _V70_F64_UNIT)
        l_frob_sq_ub_d = _f32_sq_sum_ub_f64(l_tril)
        del r_mat, l_tril
        if math.isfinite(gamma_chol):
            err_chol_u_d = (
                (1.0 / (1.0 - _V70_F32_UNIT)) * frob_r_ub_d
                + gamma_chol * l_frob_sq_ub_d
                + _V70_F32_UNIT * (c_win.double() + 1.0)
                + float(2 * s_min * s_min + 2 * s_min + 2) * _V70_F32_MIN_NORMAL
            ) * (1.0 + 16.0 * _V70_F64_UNIT)
        else:
            err_chol_u_d = torch.full_like(frob_r_ub_d, float("inf"))
        chol_valid = ok_win & torch.isfinite(frob_r_ub_d) & torch.isfinite(l_frob_sq_ub_d) & torch.isfinite(err_chol_u_d)
        lam_gu_ub_d = torch.where(
            chol_valid,
            torch.minimum(ub_u_d, (c_win.double() + err_chol_u_d) * (1.0 + 4.0 * _V70_F64_UNIT)),
            ub_u_d,
        )
    else:
        lam_gu_ub_d = ub_u_d

    lam_yu_from_gram_d = (safe_sc_d * (lam_gu_ub_d + err_gu_scale_d) + err_gram_d) * (1.0 + 8.0 * _V70_F64_UNIT)
    lam_yu_ub_d = torch.where(
        need_gram & gram_fin & torch.isfinite(lam_yu_from_gram_d),
        torch.minimum(frob_y_u_sq_ub_d, lam_yu_from_gram_d),
        frob_y_u_sq_ub_d,
    )
    op_y_u_ub_d = torch.sqrt(lam_yu_ub_d.clamp_min(0.0)) * (1.0 + 4.0 * _V70_F64_UNIT)

    op_ub_d = safe_sy_d * (op_y_u_ub_d + err_yu_div_d) * (1.0 + 8.0 * _V70_F64_UNIT)
    op_ub_d = torch.where(is_diag_like, max_abs.double(), op_ub_d)
    op_ub_d = torch.where(nz, op_ub_d, 0.0)

    over = nz & (op_ub_d > 1.0)
    denom_y_u_d = (op_y_u_ub_d + _V70_F32_UNIT * frob_y_u_ub_d) * (1.0 + 4.0 * _V70_F32_UNIT)
    denom_y_u_d = torch.where(is_diag_like, 1.0 + 4.0 * _V70_F32_UNIT, denom_y_u_d)
    numer_d = 1.0 - 4.0 * _V70_F32_UNIT - math.sqrt(float(mn)) * _V70_F32_MIN_NORMAL
    # Scale-safe shrinkage directly on normalized `y_u` (overflow/underflow-proof at 1e+-35!)
    ratio_f32 = torch.where(over, (numer_d / denom_y_u_d.clamp_min(1.0)).float(), 1.0)
    return torch.where(over[:, None, None], y_u * ratio_f32[:, None, None], y)


def _fp32_ip_and_abs_f64(a_f32: torch.Tensor, b_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(sum(a*b), sum(|a*b|))` via blocked-64 FP32 -> FP64 reduction (zero full-matrix FP64 reductions, `#637`)."""
    prod = a_f32 * b_f32
    return _blocked_f32_sum_f64(prod), _blocked_f32_sum_f64(prod.abs())


class _FastCoreChordATGOptim(opt67.ChordATGOptim):
    """Thin `ChordATGOptim` subclass that:
    1. When `use_no_host_sync=True` (`#587`), forwards `no_host_sync=True` into
       `_guarded_matrix_direction` to engage v6.7's zero-sync dual-probe Cholesky certificate.
    2. When `use_fp32_ns=True` (`#619`) or `use_bf16_ns=True` (`#634`), runs strict-IEEE-FP32
       or BF16 Tensor-Core (`SM >= 8.0`, clean FP32 fallback on pre-SM80) Newton-Schulz +
       zero-FP64-GEMM early-exit Higham FP32 Cholesky spectral capping + lazy `g_mat` fallback +
       blocked-64 FP32->FP64 exact `O6` alignment guard (`0` `eigvalsh` calls, `0` FP64 GEMMs)
       without modifying frozen `optim_chord_v67.py`."""

    def __init__(
        self,
        *args: Any,
        use_no_host_sync: bool = False,
        use_fp32_ns: bool = False,
        use_bf16_ns: bool = False,
        **kwargs: Any,
    ) -> None:
        if not isinstance(use_no_host_sync, bool):
            raise ValueError(f"use_no_host_sync must be bool, got {use_no_host_sync!r}")
        if not isinstance(use_fp32_ns, bool):
            raise ValueError(f"use_fp32_ns must be bool, got {use_fp32_ns!r}")
        if not isinstance(use_bf16_ns, bool):
            raise ValueError(f"use_bf16_ns must be bool, got {use_bf16_ns!r}")
        self._v70_no_host_sync = bool(use_no_host_sync)
        self._v70_fp32_ns = bool(use_fp32_ns)
        self._v70_bf16_ns = bool(use_bf16_ns)
        self._v70_bf16_ns_blocks: int = 0
        self._v70_no_host_sync_wrapped = bool(use_no_host_sync or use_fp32_ns or use_bf16_ns)
        super().__init__(*args, **kwargs)

    def _run_fast_ns_and_cert(
        self,
        scaled_f32: torch.Tensor,
        frob_scaled_d: torch.Tensor,
        active: torch.Tensor,
        m_dim: int,
        n_dim: int,
        ns_steps: int,
        ns_order: str,
        use_bf16_now: bool,
    ) -> torch.Tensor:
        """Run BF16 (SM >= 8.0 / CPU) or strict-IEEE FP32 NS iterations + unconditional Higham FP32 certificate."""
        n_cur = int(scaled_f32.size(0))
        safe_fs_f32 = torch.where(active, frob_scaled_d, 1.0).float()
        y0 = torch.where(
            active[:, None, None],
            (scaled_f32 / safe_fs_f32.unsqueeze(-1)).reshape(n_cur, m_dim, n_dim),
            0.0,
        )
        if use_bf16_now:
            y_raw = _run_ns_iters_bf16(y0, ns_steps, ns_order)
            self._v70_bf16_ns_blocks += n_cur
        else:
            with _strict_ieee_fp32_matmul():
                y_raw = opt67._run_ns_iters_f32(y0, ns_steps, ns_order)
        return _fp32_inward_unit_matrices(y_raw, active)

    def _fp32_guarded_matrix_direction(
        self,
        g_mat: torch.Tensor,
        g_eff: torch.Tensor,
        ns_steps: int,
        ns_order: str,
        eps: float,
        frob_floor: float | torch.Tensor,
        guard_gamma: float | torch.Tensor,
        step_scale: float | torch.Tensor = 1.0,
        on_cadence: bool | torch.Tensor = True,
        *,
        has_guard: bool | None = None,
        has_frob_floor: bool | None = None,
        step_scale_positive: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]:
        """Certified BF16/FP32 Newton-Schulz + zero-FP64-GEMM Higham spectral cap + lazy-fallback exact `O6` guard."""
        n_blk = int(g_mat.size(0))
        m_dim = int(g_mat.size(-2))
        n_dim = int(g_mat.size(-1))
        d_elem = m_dim * n_dim
        s_min = min(m_dim, n_dim)
        dev = g_mat.device
        f32_max = float(torch.finfo(torch.float32).max)
        zero_i64 = torch.zeros((), device=dev, dtype=torch.int64)
        if n_blk == 0 or m_dim == 0 or n_dim == 0:
            z = g_mat.new_zeros((n_blk, m_dim, n_dim), dtype=torch.float32)
            return z, z, 0, zero_i64, torch.ones((), device=dev, dtype=torch.bool)

        with opt67._autocast_disabled(dev):
            allow_early_exit = not opt67._in_special_dispatch_mode()
            use_bf16_now = bool(self._v70_bf16_ns and _device_supports_bf16_ns(dev))
            on_cad_is_tensor = isinstance(on_cadence, torch.Tensor)
            s_is_tensor = isinstance(step_scale, torch.Tensor)
            s_d: float | torch.Tensor = step_scale.to(device=dev, dtype=torch.float64) if s_is_tensor else float(step_scale)
            s_pos = bool(step_scale_positive) if step_scale_positive is not None else (
                bool((s_d > 0.0).all().item()) if s_is_tensor else (float(s_d) > 0.0)
            )
            fl_is_tensor = isinstance(frob_floor, torch.Tensor)
            fl_val: float | torch.Tensor = frob_floor.to(device=dev, dtype=torch.float64) if fl_is_tensor else float(frob_floor)
            use_frob_floor = bool(has_frob_floor) if has_frob_floor is not None else (
                True if fl_is_tensor else (float(fl_val) > 0.0)
            )
            gg_is_tensor = isinstance(guard_gamma, torch.Tensor)
            gg_val: float | torch.Tensor = guard_gamma.to(device=dev, dtype=torch.float64) if gg_is_tensor else float(guard_gamma)
            use_guard = bool(has_guard) if has_guard is not None else (
                True if gg_is_tensor else (float(gg_val) > 0.0)
            )

            g_eff_f32 = g_eff.float()
            g_mat_f32 = g_mat.float()
            frob_eff_d, _safe_se_f32, scaled_eff_f32, frob_se_d, nz_eff, all_fin_eff = _fp32_safe_frob_norm_stats(
                g_eff_f32.reshape(n_blk, d_elem)
            )
            frob_gd, safe_sg_f32, scaled_g_f32, frob_sg_d, nz_g, all_fin_g = _fp32_safe_frob_norm_stats(
                g_mat_f32.reshape(n_blk, d_elem)
            )
            safe_sg_d = safe_sg_f32.double()
            all_fin_both = all_fin_eff & all_fin_g
            active_eff = nz_eff if float(eps) == 0.0 else (nz_eff & (frob_eff_d > float(eps)))
            do_ns = (s_min > 1) and (on_cad_is_tensor or bool(on_cadence))

            # 1. Primary candidate `u_cand` ONLY on `[N, m, n]` (`g_eff` ONLY — cuts NS + Higham cert nearly 2x!)
            if not do_ns:
                u_cand = _fp32_inward_unit_vectors(scaled_eff_f32, frob_se_d, active_eff).reshape(n_blk, m_dim, n_dim)
            else:
                u_ns_c = self._run_fast_ns_and_cert(
                    scaled_eff_f32, frob_se_d, active_eff, m_dim, n_dim, ns_steps, ns_order, use_bf16_now
                )
                if on_cad_is_tensor:
                    u_frob_e = _fp32_inward_unit_vectors(scaled_eff_f32, frob_se_d, active_eff).reshape(n_blk, m_dim, n_dim)
                    oc_m = on_cadence.to(device=dev, dtype=torch.bool)[:, None, None]
                    u_cand = torch.where(oc_m, u_ns_c, u_frob_e)
                else:
                    u_cand = u_ns_c

            if use_frob_floor:
                h_cand_d = opt67._rms_trust_f64(frob_eff_d, fl_val)
                h_g_d = opt67._rms_trust_f64(frob_gd, fl_val)
                h_cand_d = torch.minimum(h_cand_d, h_g_d).clamp_min(0.0)
                eff_step_cand_f = (h_cand_d * s_d).clamp_max(f32_max).float()
                delta_cand = u_cand * eff_step_cand_f[:, None, None]
            else:
                h_cand_d = torch.ones((n_blk,), device=dev, dtype=torch.float64)
                h_g_d = h_cand_d
                if s_is_tensor:
                    eff_step_f = s_d.clamp_max(f32_max).float()
                    delta_cand = u_cand * eff_step_f[:, None, None]
                else:
                    eff_s_f = min(float(s_d), f32_max)
                    delta_cand = u_cand * eff_s_f

            if not use_guard:
                return delta_cand, u_cand, 0, zero_i64, all_fin_both.all()

            # 2. Certified outward-safe O6 alignment enclosure (blocked-64 FP32->FP64, FTZ-immune, ZERO full-matrix FP64!)
            nnz_g = ((g_mat_f32.reshape(n_blk, d_elem).contiguous().view(torch.int32) & 0x7FFFFFFF) != 0).sum(dim=-1)
            frob_sg_ub = torch.where(
                nnz_g <= 1,
                torch.where(nz_g, 1.0, 0.0),
                frob_sg_d * (1.0 + _higham_gamma_f32(68) + float(d_elem + 16) * _V70_F64_UNIT)
                + math.sqrt(float(d_elem)) * _V70_F32_MIN_NORMAL,
            )
            if use_frob_floor:
                frob_gd_ub = torch.where(nnz_g <= 1, safe_sg_d, (frob_sg_ub * safe_sg_d) * (1.0 + 4.0 * _V70_F64_UNIT))
                if fl_is_tensor:
                    h_g_ub: float | torch.Tensor = torch.where(
                        fl_val > 0.0,
                        ((frob_gd_ub / fl_val.clamp_min(1.0e-300)) * (1.0 + 4.0 * _V70_F64_UNIT)).clamp(0.0, 1.0),
                        1.0,
                    )
                else:
                    h_g_ub = ((frob_gd_ub / float(fl_val)) * (1.0 + 4.0 * _V70_F64_UNIT)).clamp(0.0, 1.0)
            else:
                h_g_ub = 1.0

            gamma_ip = _higham_gamma_f32(68)
            ip_err_coeff = ((gamma_ip + float(d_elem + 32) * _V70_F64_UNIT) / (1.0 - gamma_ip)) * (
                1.0 + 16.0 * _V70_F64_UNIT
            )
            base_ip_abs = 4.0 * float(d_elem + 2) * _V70_F32_MIN_NORMAL
            if s_pos:
                eff_step_g_ub = (h_g_ub * s_d) * (1.0 + 8.0 * _V70_F64_UNIT) + 4.0 * _V70_F64_MIN_SUB
                lhs_ub = (gg_val * eff_step_g_ub * frob_sg_ub) * (1.0 + 16.0 * _V70_F64_UNIT) + 4.0 * _V70_F64_MIN_SUB
                ip_err_abs_v = base_ip_abs * (1.0 + eff_step_g_ub)
                ip_c, abs_c = _fp32_ip_and_abs_f64(scaled_g_f32, delta_cand.reshape(n_blk, d_elem))
                rhs_lb_c = ip_c - ip_err_coeff * abs_c - ip_err_abs_v
                h_c_ok: bool | torch.Tensor = (h_cand_d >= 0.0) if use_frob_floor else True
            else:
                lhs_ub = (gg_val * h_g_ub * frob_sg_ub) * (1.0 + 16.0 * _V70_F64_UNIT) + 4.0 * _V70_F64_MIN_SUB
                ip_err_abs_v = base_ip_abs * 2.0
                ip_c, abs_c = _fp32_ip_and_abs_f64(scaled_g_f32, u_cand.reshape(n_blk, d_elem))
                ip_lb_c = ip_c - ip_err_coeff * abs_c - ip_err_abs_v
                hc_fd = h_cand_d.float().double()
                rhs_lb_c = hc_fd * ip_lb_c - 4.0 * _V70_F64_UNIT * (hc_fd * ip_lb_c).abs() - 4.0 * _V70_F64_MIN_SUB
                h_c_ok = h_cand_d >= 0.0

            ok = (~nz_g) | (h_c_ok & torch.isfinite(rhs_lb_c) & torch.isfinite(lhs_ub) & (rhs_lb_c >= lhs_ub))
            failed = ~ok
            n_fail_t = failed.sum(dtype=torch.int64)

            # 3. Lazy `g_mat` fallback: ONLY compute NS/Higham/guard on `failed` blocks (~5-12% of blocks)!
            if allow_early_exit and not bool(failed.any().item()):
                return delta_cand, u_cand, n_blk, n_fail_t, all_fin_both.all()

            if allow_early_exit:
                idx_f = failed.nonzero(as_tuple=False).squeeze(-1)
                k_f = int(idx_f.numel())
                sc_g_f = scaled_g_f32[idx_f]
                frob_sg_f = frob_sg_d[idx_f]
                nz_g_f = nz_g[idx_f]
                h_g_f = h_g_d[idx_f]
                s_f: float | torch.Tensor = s_d[idx_f] if s_is_tensor else s_d
                lhs_ub_f = lhs_ub[idx_f]
                ip_abs_f: float | torch.Tensor = ip_err_abs_v[idx_f] if isinstance(ip_err_abs_v, torch.Tensor) else ip_err_abs_v
            else:
                k_f = n_blk
                sc_g_f = scaled_g_f32
                frob_sg_f = frob_sg_d
                nz_g_f = nz_g
                h_g_f = h_g_d
                s_f = s_d
                lhs_ub_f = lhs_ub
                ip_abs_f = ip_err_abs_v

            u_frob_f = _fp32_inward_unit_vectors(sc_g_f, frob_sg_f, nz_g_f).reshape(k_f, m_dim, n_dim)
            if not do_ns:
                u_fb_f = u_frob_f
            else:
                u_ns_f = self._run_fast_ns_and_cert(
                    sc_g_f, frob_sg_f, nz_g_f, m_dim, n_dim, ns_steps, "cubic", use_bf16_now
                )
                if on_cad_is_tensor:
                    oc_f = (on_cadence[idx_f] if allow_early_exit else on_cadence).to(device=dev, dtype=torch.bool)[:, None, None]
                    u_fb_f = torch.where(oc_f, u_ns_f, u_frob_f)
                else:
                    u_fb_f = u_ns_f

            if use_frob_floor:
                eff_step_g_sub = (h_g_f * s_f).clamp_max(f32_max).float()
                delta_fb_f = u_fb_f * eff_step_g_sub[:, None, None]
                delta_frob_f = u_frob_f * eff_step_g_sub[:, None, None]
            elif s_is_tensor:
                eff_step_sub = s_f.clamp_max(f32_max).float()
                delta_fb_f = u_fb_f * eff_step_sub[:, None, None]
                delta_frob_f = u_frob_f * eff_step_sub[:, None, None]
            else:
                eff_s_sub = min(float(s_f), f32_max)
                delta_fb_f = u_fb_f * eff_s_sub
                delta_frob_f = u_frob_f * eff_s_sub

            if s_pos:
                ip_fb, abs_fb = _fp32_ip_and_abs_f64(sc_g_f, delta_fb_f.reshape(k_f, d_elem))
                ip_fr, abs_fr = _fp32_ip_and_abs_f64(sc_g_f, delta_frob_f.reshape(k_f, d_elem))
                rhs_lb_fb = ip_fb - ip_err_coeff * abs_fb - ip_abs_f
                rhs_lb_fr = ip_fr - ip_err_coeff * abs_fr - ip_abs_f
                h_g_ok: bool | torch.Tensor = (h_g_f >= 0.0) if use_frob_floor else True
            else:
                ip_fb, abs_fb = _fp32_ip_and_abs_f64(sc_g_f, u_fb_f.reshape(k_f, d_elem))
                ip_fr, abs_fr = _fp32_ip_and_abs_f64(sc_g_f, u_frob_f.reshape(k_f, d_elem))
                ip_lb_fb = ip_fb - ip_err_coeff * abs_fb - ip_abs_f
                ip_lb_fr = ip_fr - ip_err_coeff * abs_fr - ip_abs_f
                hg_fd = h_g_f.float().double()
                rhs_lb_fb = hg_fd * ip_lb_fb - 4.0 * _V70_F64_UNIT * (hg_fd * ip_lb_fb).abs() - 4.0 * _V70_F64_MIN_SUB
                rhs_lb_fr = hg_fd * ip_lb_fr - 4.0 * _V70_F64_UNIT * (hg_fd * ip_lb_fr).abs() - 4.0 * _V70_F64_MIN_SUB
                h_g_ok = h_g_f >= 0.0

            fb_ok_f = (~nz_g_f) | (h_g_ok & torch.isfinite(rhs_lb_fb) & torch.isfinite(lhs_ub_f) & (rhs_lb_fb >= lhs_ub_f))
            frob_ok_f = (~nz_g_f) | (h_g_ok & torch.isfinite(rhs_lb_fr) & torch.isfinite(lhs_ub_f) & (rhs_lb_fr >= lhs_ub_f))

            # Exact full-FP64 rescue ONLY on rare fallback blocks failing the blocked-64 margin (e.g. guard_gamma -> 1;
            # 0 overhead on normal steps, 0 FP64 GEMMs, eliminates false transaction aborts, `#645` B2!).
            still_bad = ~(fb_ok_f | frob_ok_f)
            if allow_early_exit and bool(still_bad.any().item()):
                sub_pos = still_bad.nonzero(as_tuple=False).squeeze(-1)
                orig_pos = idx_f[sub_pos]
                k_b = int(sub_pos.numel())
                g_sub_d = g_mat_f32.reshape(n_blk, d_elem)[orig_pos].double()
                safe_sg_sub_d = safe_sg_d[orig_pos]
                nz_sub = nz_g[orig_pos]
                nnz_sub = nnz_g[orig_pos]
                s_sub: float | torch.Tensor = s_d[orig_pos] if s_is_tensor else s_d
                gg_sub: float | torch.Tensor = gg_val[orig_pos] if gg_is_tensor else gg_val
                fl_sub: float | torch.Tensor = fl_val[orig_pos] if fl_is_tensor else fl_val

                scaled_g_d = torch.where(nz_sub[:, None], g_sub_d / safe_sg_sub_d[:, None], 0.0)
                exact_frob_sg_d = torch.linalg.vector_norm(scaled_g_d, ord=2, dim=-1)
                frob_sg_ub_ex = torch.where(
                    nnz_sub <= 1,
                    torch.where(nz_sub, 1.0, 0.0),
                    exact_frob_sg_d * (1.0 + float(d_elem + 16) * _V70_F64_UNIT)
                    + math.sqrt(float(d_elem)) * _V70_F64_MIN_SUB,
                )
                denom_ex = torch.where(
                    nz_sub,
                    exact_frob_sg_d * (1.0 + 4.0 * _V70_F32_UNIT + float(d_elem + 16) * _V70_F64_UNIT),
                    1.0,
                )
                u_frob_ex = torch.where(nz_sub[:, None], scaled_g_d / denom_ex[:, None], 0.0).float().reshape(k_b, m_dim, n_dim)
                if use_frob_floor:
                    frob_gd_ex = torch.where(nz_sub, exact_frob_sg_d * safe_sg_sub_d, 0.0)
                    h_g_ex = opt67._rms_trust_f64(frob_gd_ex, fl_sub)
                    frob_gd_ub_ex = torch.where(
                        nnz_sub <= 1, safe_sg_sub_d, (frob_sg_ub_ex * safe_sg_sub_d) * (1.0 + 4.0 * _V70_F64_UNIT)
                    )
                    if fl_is_tensor:
                        h_g_ub_ex: float | torch.Tensor = torch.where(
                            fl_sub > 0.0,
                            ((frob_gd_ub_ex / fl_sub.clamp_min(1.0e-300)) * (1.0 + 4.0 * _V70_F64_UNIT)).clamp(0.0, 1.0),
                            1.0,
                        )
                    else:
                        h_g_ub_ex = ((frob_gd_ub_ex / float(fl_sub)) * (1.0 + 4.0 * _V70_F64_UNIT)).clamp(0.0, 1.0)
                    eff_step_ex = (h_g_ex * s_sub).clamp_max(f32_max).float()
                    delta_frob_ex = u_frob_ex * eff_step_ex[:, None, None]
                else:
                    h_g_ex = torch.ones((k_b,), device=dev, dtype=torch.float64)
                    h_g_ub_ex = 1.0
                    if s_is_tensor:
                        delta_frob_ex = u_frob_ex * s_sub.clamp_max(f32_max).float()[:, None, None]
                    else:
                        delta_frob_ex = u_frob_ex * min(float(s_sub), f32_max)

                ex_ip_coeff = float(d_elem + 32) * _V70_F64_UNIT
                ex_base_abs = 4.0 * float(d_elem + 2) * _V70_F64_MIN_SUB
                if s_pos:
                    eff_step_g_ub_ex = (h_g_ub_ex * s_sub) * (1.0 + 8.0 * _V70_F64_UNIT) + 4.0 * _V70_F64_MIN_SUB
                    lhs_ub_ex = (gg_sub * eff_step_g_ub_ex * frob_sg_ub_ex) * (1.0 + 16.0 * _V70_F64_UNIT) + 4.0 * _V70_F64_MIN_SUB
                    ex_ip_abs = ex_base_abs * (1.0 + eff_step_g_ub_ex)
                    p_fb_d = scaled_g_d * delta_fb_f[sub_pos].reshape(k_b, d_elem).double()
                    p_fr_d = scaled_g_d * delta_frob_ex.reshape(k_b, d_elem).double()
                    rhs_fb_ex = p_fb_d.sum(dim=-1) - ex_ip_coeff * p_fb_d.abs().sum(dim=-1) - ex_ip_abs
                    rhs_fr_ex = p_fr_d.sum(dim=-1) - ex_ip_coeff * p_fr_d.abs().sum(dim=-1) - ex_ip_abs
                    h_ok_fb_ex: bool | torch.Tensor = (h_g_f[sub_pos] >= 0.0) if use_frob_floor else True
                    h_ok_fr_ex: bool | torch.Tensor = (h_g_ex >= 0.0) if use_frob_floor else True
                else:
                    lhs_ub_ex = (gg_sub * h_g_ub_ex * frob_sg_ub_ex) * (1.0 + 16.0 * _V70_F64_UNIT) + 4.0 * _V70_F64_MIN_SUB
                    ex_ip_abs = ex_base_abs * 2.0
                    p_fb_d = scaled_g_d * u_fb_f[sub_pos].reshape(k_b, d_elem).double()
                    p_fr_d = scaled_g_d * u_frob_ex.reshape(k_b, d_elem).double()
                    ip_fb_lb = p_fb_d.sum(dim=-1) - ex_ip_coeff * p_fb_d.abs().sum(dim=-1) - ex_ip_abs
                    ip_fr_lb = p_fr_d.sum(dim=-1) - ex_ip_coeff * p_fr_d.abs().sum(dim=-1) - ex_ip_abs
                    h_fb_fd = h_g_f[sub_pos].float().double()
                    h_fr_fd = h_g_ex.float().double()
                    rhs_fb_ex = h_fb_fd * ip_fb_lb - 4.0 * _V70_F64_UNIT * (h_fb_fd * ip_fb_lb).abs() - 4.0 * _V70_F64_MIN_SUB
                    rhs_fr_ex = h_fr_fd * ip_fr_lb - 4.0 * _V70_F64_UNIT * (h_fr_fd * ip_fr_lb).abs() - 4.0 * _V70_F64_MIN_SUB
                    h_ok_fb_ex = h_g_f[sub_pos] >= 0.0
                    h_ok_fr_ex = h_g_ex >= 0.0

                fb_ok_ex = (~nz_sub) | (h_ok_fb_ex & torch.isfinite(rhs_fb_ex) & torch.isfinite(lhs_ub_ex) & (rhs_fb_ex >= lhs_ub_ex))
                fr_ok_ex = (~nz_sub) | (h_ok_fr_ex & torch.isfinite(rhs_fr_ex) & torch.isfinite(lhs_ub_ex) & (rhs_fr_ex >= lhs_ub_ex))
                fb_ok_f = fb_ok_f.clone()
                frob_ok_f = frob_ok_f.clone()
                u_frob_f = u_frob_f.clone()
                delta_frob_f = delta_frob_f.clone()
                fb_ok_f[sub_pos] = fb_ok_ex
                frob_ok_f[sub_pos] = fr_ok_ex
                u_frob_f[sub_pos] = u_frob_ex
                delta_frob_f[sub_pos] = delta_frob_ex

            need_frob_f = ~fb_ok_f
            u_fb_sel = torch.where(need_frob_f[:, None, None], u_frob_f, u_fb_f)
            delta_fb_sel = torch.where(need_frob_f[:, None, None], delta_frob_f, delta_fb_f)

            if allow_early_exit:
                u_eff = u_cand.clone()
                delta_eff = delta_cand.clone()
                u_eff[idx_f] = u_fb_sel
                delta_eff[idx_f] = delta_fb_sel
                guard_ok = all_fin_both.all() & (fb_ok_f | frob_ok_f).all()
            else:
                u_eff = torch.where(failed[:, None, None], u_fb_sel, u_cand)
                delta_eff = torch.where(failed[:, None, None], delta_fb_sel, delta_cand)
                guard_ok = (all_fin_both & (ok | fb_ok_f | frob_ok_f)).all()
            return delta_eff, u_eff, n_blk, n_fail_t, guard_ok

    def _guarded_matrix_direction(self, *args: Any, **kwargs: Any):
        if self._v70_fp32_ns or self._v70_bf16_ns:
            # Bind positional/keyword arguments matching `ChordATGOptim._guarded_matrix_direction`
            rect_block_size = kwargs.get("rect_block_size", args[9] if len(args) > 9 else None)
            if rect_block_size is None:
                g_mat = args[0] if len(args) > 0 else kwargs["g_mat"]
                g_eff = args[1] if len(args) > 1 else kwargs["g_eff"]
                ns_steps = args[2] if len(args) > 2 else kwargs["ns_steps"]
                ns_order = args[3] if len(args) > 3 else kwargs["ns_order"]
                eps = args[4] if len(args) > 4 else kwargs["eps"]
                frob_floor = args[5] if len(args) > 5 else kwargs["frob_floor"]
                guard_gamma = args[6] if len(args) > 6 else kwargs["guard_gamma"]
                step_scale = args[7] if len(args) > 7 else kwargs.get("step_scale", 1.0)
                on_cadence = args[10] if len(args) > 10 else kwargs.get("on_cadence", True)
                return self._fp32_guarded_matrix_direction(
                    g_mat,
                    g_eff,
                    ns_steps,
                    ns_order,
                    eps,
                    frob_floor,
                    guard_gamma,
                    step_scale=step_scale,
                    on_cadence=on_cadence,
                    has_guard=kwargs.get("has_guard"),
                    has_frob_floor=kwargs.get("has_frob_floor"),
                    step_scale_positive=kwargs.get("step_scale_positive"),
                )
        if self._v70_no_host_sync and len(args) < 13 and "no_host_sync" not in kwargs:
            kwargs["no_host_sync"] = True
        return super()._guarded_matrix_direction(*args, **kwargs)


class ChunkedVocabO6Optimizer:
    """Memory-bounded exact Guarded `O6` optimizer wrapper (`4.0 B/param`, `0` AdamW groups,
    strict two-phase atomic numerical commit across ALL parameters) without modifying v6.7
    `optim_chord_v67.py` (B1!).

    Routes non-vocabulary geometries into `ChordATGOptim(mode="O6")` and executes rowwise
    vocabulary/head updates (`vocab_row`, `head_row`, `tied_vocab_row`) in `vocab_row_chunk`-row
    slices via `ChordATGOptim._guarded_vector_direction` (bit-exact math, `~15x` lower peak
    temporary VRAM on `V = 248,320`: `~0.6 GiB` instead of `~9.0 GiB`).

    Host staging note: Phase 1 stages validated `(p_prop, mom_new)` vocabulary slices on CPU
    (`~1,940 MiB` host RAM for two untied FP32 `[248,320, 512]` matrices + momentum buffers at
    full width) so Phase 2B installs them with zero recomputation; numerical rollback covers all
    Phase 1 finiteness/guard checks, while arbitrary host/device OOM during Phase 2B copy lies
    outside that rollback scope.
    """

    def __init__(
        self,
        groups: list[dict[str, Any]],
        *,
        lr: float,
        weight_decay: float,
        rms_floor: float,
        guard_gamma: float,
        fast_mode: bool = False,
        vocab_row_chunk: int = 16384,
        no_host_sync: bool | None = None,
        ns_cadence: int = 1,
        fp32_ns: bool = False,
        bf16_ns: bool = False,
        ns_iters: int = 7,
    ) -> None:
        if vocab_row_chunk <= 0:
            raise ValueError(f"vocab_row_chunk must be > 0, got {vocab_row_chunk}")
        if no_host_sync is not None and (not isinstance(no_host_sync, bool)):
            raise ValueError(f"no_host_sync must be bool or None, got {no_host_sync!r}")
        if isinstance(ns_cadence, bool) or (not isinstance(ns_cadence, int)) or ns_cadence < 1:
            raise ValueError(f"ns_cadence must be int >= 1, got {ns_cadence!r}")
        if not isinstance(fp32_ns, bool):
            raise ValueError(f"fp32_ns must be bool, got {fp32_ns!r}")
        if not isinstance(bf16_ns, bool):
            raise ValueError(f"bf16_ns must be bool, got {bf16_ns!r}")
        if isinstance(ns_iters, bool) or (not isinstance(ns_iters, int)) or ns_iters < 1:
            raise ValueError(f"ns_iters must be int >= 1, got {ns_iters!r}")
        self.vocab_row_chunk = int(vocab_row_chunk)
        self.fast_mode = bool(fast_mode)
        self.no_host_sync = bool(fast_mode) if no_host_sync is None else bool(no_host_sync)
        self.ns_cadence = int(ns_cadence)
        self.fp32_ns = bool(fp32_ns)
        self.bf16_ns = bool(bf16_ns)
        self.ns_iters = int(ns_iters)
        self.mode = "O6"

        core_groups: list[dict[str, Any]] = []
        self.vocab_groups: list[dict[str, Any]] = []
        for g in groups:
            if g["kind"] in opt67.VOCAB_ROW_KINDS:
                vg = dict(g)
                vg.setdefault("beta", 0.9)
                vg.setdefault("eps", 1.0e-12)
                vg.setdefault("nesterov", True)
                vg.setdefault("emb_lr_scale", 2.0)
                vg.setdefault("head_logit_scale", 256.0)
                vg.setdefault("rms_floor", float(rms_floor))
                vg.setdefault("guard_gamma", float(guard_gamma))
                self.vocab_groups.append(vg)
            else:
                core_groups.append(g)

        self.core_opt: opt67.ChordATGOptim | None = (
            _FastCoreChordATGOptim(
                core_groups,
                lr=lr,
                weight_decay=weight_decay,
                mode="O6",
                rms_floor=rms_floor,
                guard_gamma=guard_gamma,
                fast_mode=fast_mode,
                ns_steps=self.ns_iters,
                ns_cadence=self.ns_cadence,
                use_no_host_sync=self.no_host_sync,
                use_fp32_ns=self.fp32_ns,
                use_bf16_ns=self.bf16_ns,
            )
            if core_groups
            else None
        )
        if self.core_opt is not None:
            # Disable cross-group steady-state CUDA re-bucketing so `rect_matrix <= 8` per-group
            # chunking stays honored on Step 2+ (prevents 72x[512,1792] -> 17 GiB OOM on T4, B2!)
            # while keeping all 5 independently attached v6.7 SM 7.5 CUDA backend kernels active.
            self.core_opt._use_batched_cuda_dispatcher = False
        # Keep a lightweight helper reference to `_guarded_vector_direction` even if core_groups is empty
        self._vec_helper_opt: opt67.ChordATGOptim = (
            self.core_opt
            if self.core_opt is not None
            else opt67.ChordATGOptim(
                [{"params": [torch.zeros(1, requires_grad=True)], "kind": "scalar_softsign", "lr": lr, "weight_decay": 0.0}],
                lr=lr,
                weight_decay=0.0,
                mode="O6",
                rms_floor=rms_floor,
                guard_gamma=guard_gamma,
                fast_mode=fast_mode,
            )
        )
        self.vocab_state: dict[nn.Parameter, dict[str, Any]] = {}
        self.vocab_guard_checks_by_kind: dict[str, int] = {}
        self.vocab_guard_restarts_by_kind: dict[str, int] = {}
        self.nonfinite_skips: int = 0
        self.committed_steps: int = 0
        self._vocab_chunk_backend_fn: Any | None = None

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        out = list(self.core_opt.param_groups) if self.core_opt is not None else []
        out.extend(self.vocab_groups)
        return out

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.core_opt is not None:
            self.core_opt.zero_grad(set_to_none=set_to_none)
        for g in self.vocab_groups:
            for p in g["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.detach_()
                        p.grad.zero_()

    def update_scheduled_lr_and_wd(self, base_lr: float) -> None:
        if self.core_opt is not None:
            opt67.update_atg_scheduled_lr_and_wd(self.core_opt, base_lr)
        for g in self.vocab_groups:
            lr_mult = float(g.get("lr_mult", 1.0))
            g["lr"] = float(base_lr) * lr_mult
            g["weight_decay"] = float(g.get("base_wd", 0.0))

    def _vocab_group_step_scalars(
        self,
        p: nn.Parameter,
        g: dict[str, Any],
    ) -> tuple[float, float, float | None, float | None]:
        """Compute exact per-group O6 rowwise step scalars `(r_star, frob_floor, box_lo, box_hi)`."""
        d_row = int(p.size(-1))
        sqrt_d = math.sqrt(float(d_row))
        rms_floor = float(g["rms_floor"])
        frob_floor = sqrt_d * rms_floor if rms_floor > 0.0 else 0.0
        lr = float(g["lr"])
        b_in = lr * float(g["emb_lr_scale"])
        b_out = lr * float(g["head_logit_scale"])
        kind = str(g["kind"])
        if kind in ("vocab_row", "pos_row"):
            r_star = b_in * sqrt_d
        elif kind == "head_row":
            r_star = b_out / sqrt_d
        else:
            r_star = min(b_in * sqrt_d, b_out / sqrt_d)
        box_bounds = g.get("box_bounds")
        if box_bounds is not None:
            lo_in, hi_in = vis67.inward_box_bounds(box_bounds[0], box_bounds[1], p.dtype)
            box_lo, box_hi = float(lo_in), float(hi_in)
        else:
            box_lo, box_hi = None, None
        return r_star, frob_floor, box_lo, box_hi

    @torch.no_grad()
    def _eval_vocab_chunk(
        self,
        p_c: torch.Tensor,
        g_c: torch.Tensor,
        mom_c: torch.Tensor,
        *,
        kind: str,
        lr: float,
        wd: float,
        beta: float,
        eps: float,
        nesterov: bool,
        emb_lr_scale: float,
        head_logit_scale: float,
        rms_floor: float,
        guard_gamma: float,
        box_bounds: tuple[float, float] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, bool]:
        """Execute exact `ChordATGOptim` rowwise O6 update on one `[chunk, D]` slice."""
        d_row = int(p_c.size(-1))
        sqrt_d = math.sqrt(float(d_row))
        frob_floor = sqrt_d * rms_floor if rms_floor > 0.0 else 0.0
        b_in = lr * emb_lr_scale
        b_out = lr * head_logit_scale
        if kind in ("vocab_row", "pos_row"):
            r_star = b_in * sqrt_d
        elif kind == "head_row":
            r_star = b_out / sqrt_d
        else:
            r_star = min(b_in * sqrt_d, b_out / sqrt_d)

        g_rows = g_c.detach().resolve_conj().resolve_neg().float()
        g_scaled = g_rows * (1.0 - beta)
        mom_new = mom_c * beta + g_scaled
        g_eff = (mom_new * beta + g_scaled) if nesterov else mom_new

        deltas, _u_eff, _frob_eff, d_chk, d_rst, g_ok = self._vec_helper_opt._guarded_vector_direction(
            g_rows,
            g_eff,
            eps,
            frob_floor,
            guard_gamma,
            step_scale=r_star,
            fast_mode=self.fast_mode,
        )
        p_old = p_c.detach()
        p_f32 = p_old.float()
        if wd != 0.0:
            p_f32 = p_f32 * (1.0 - lr * wd)
        p_f32 = p_f32 - deltas.reshape_as(p_f32)
        if box_bounds is not None:
            lo_in, hi_in = vis67.inward_box_bounds(box_bounds[0], box_bounds[1], p_c.dtype)
            p_f32 = p_f32.clamp(lo_in, hi_in)
        p_prop = p_f32.to(p_c.dtype)
        ok_chunk = bool(
            bool(g_ok.item())
            and bool(torch.isfinite(p_old).all().item())
            and bool(torch.isfinite(g_rows).all().item())
            and bool(torch.isfinite(mom_c).all().item())
            and bool(torch.isfinite(mom_new).all().item())
            and bool(torch.isfinite(p_prop).all().item())
        )
        return p_prop, mom_new, int(d_chk), int(d_rst.item()), ok_chunk

    def validate_buffers_preflight(self, *, grads_writable: bool = False) -> None:
        """Run unconditional disjointness, writability, and state-integrity preflight across ALL
        vocab & core parameters, gradients, and state entries (active, inactive, and orphan; B3/B4/B5)."""
        active_vocab: list[tuple[dict[str, Any], nn.Parameter]] = []
        for g in self.vocab_groups:
            for p in g["params"]:
                if p.grad is not None:
                    active_vocab.append((g, p))
        _validate_o6_step_buffers_disjoint_and_writable(
            self.vocab_groups,
            active_vocab,
            self.vocab_state,
            self.core_opt,
            grads_writable=grads_writable,
        )

    @torch.no_grad()
    def step(self) -> bool:
        """Strictly atomic two-phase step across ALL vocab and non-vocab parameters.

        Returns `True` iff the update committed atomically to every parameter; `False` if
        any parameter/grad/momentum/proposed update failed finiteness or guard verification
        (in which case ZERO weights and ZERO momentum tensors are modified).
        """
        active_vocab: list[tuple[dict[str, Any], nn.Parameter]] = []
        for g in self.vocab_groups:
            for p in g["params"]:
                if p.grad is not None:
                    active_vocab.append((g, p))

        # Unconditional immutable overlap, writability, & existing-state structural preflight across
        # ALL vocab AND core buffers (active, inactive, and orphan) BEFORE Phase 1 or Phase 2A (B3/B4!)
        _validate_o6_step_buffers_disjoint_and_writable(
            self.vocab_groups,
            active_vocab,
            self.vocab_state,
            self.core_opt,
            grads_writable=False,
        )

        # Fused GPU Megakernel Path (`v70_chunked_vocab_o6_step_cuda`):
        # Phase 1 runs `commit=False` preflight on GPU (0 CPU staging, 0 extra VRAM beyond Step-1 zero slice,
        # ONE shared `[n_vocab, 2]` GPU stats buffer -> 1 host sync total across ALL vocab params!) ->
        # Phase 2A `core_opt.step()` -> Phase 2B `commit=True` in-place (`bump_version()`, 0 host syncs,
        # exact 4.0 B/param, 100% two-phase B1.2 atomicity!).
        backend_fn = self._vocab_chunk_backend_fn
        use_fused_vocab = (
            backend_fn is not None
            and bool(active_vocab)
            and all(
                p.dtype in (torch.float32, torch.float16)
                and p.ndim == 2
                and p.numel() > 0
                and p.is_contiguous()
                and p.grad is not None
                and (not p.grad.is_sparse)
                and p.grad.device == p.device
                and (
                    self.vocab_state.get(p) is None
                    or (
                        self.vocab_state[p]["momentum"].device == p.device
                        and self.vocab_state[p]["momentum"].dtype == torch.float32
                        and self.vocab_state[p]["momentum"].is_contiguous()
                    )
                )
                for _, p in active_vocab
            )
        )
        if use_fused_vocab:
            assert backend_fn is not None
            # Allocate ONE shared `[n_on_dev, 2]` int32 stats buffer per device (1 host sync total on T4, A14!)
            dev_counts: dict[torch.device, int] = {}
            for _g, p in active_vocab:
                dev_counts[p.device] = dev_counts.get(p.device, 0) + 1
            dev_stats: dict[torch.device, torch.Tensor] = {
                d: torch.zeros((cnt, 2), dtype=torch.int32, device=d) for d, cnt in dev_counts.items()
            }
            dev_cursor: dict[torch.device, int] = {d: 0 for d in dev_counts}

            preflight_specs: list[
                tuple[str, dict[str, Any], nn.Parameter, float, float, float | None, float | None, int, torch.device, int]
            ] = []
            for g, p in active_vocab:
                kind = str(g["kind"])
                lr_v = float(g["lr"])
                wd_v = float(g["weight_decay"])
                beta_v = float(g["beta"])
                eps_v = float(g["eps"])
                guard_v = float(g["guard_gamma"])
                r_star, frob_floor, box_lo, box_hi = self._vocab_group_step_scalars(p, g)
                if not all(
                    math.isfinite(val)
                    for val in (lr_v, wd_v, beta_v, eps_v, guard_v, r_star, frob_floor)
                ):
                    self.nonfinite_skips += 1
                    return False
                if box_lo is not None and box_hi is not None:
                    if (not math.isfinite(box_lo)) or (not math.isfinite(box_hi)) or (box_lo > box_hi):
                        self.nonfinite_skips += 1
                        return False
                st = self.vocab_state.get(p)
                mom_full = st["momentum"] if st is not None else None
                n_rows = int(p.size(0))
                d_row = int(p.size(1))
                slot_idx = dev_cursor[p.device]
                dev_cursor[p.device] = slot_idx + 1
                stats_p = dev_stats[p.device][slot_idx]
                zero_mom_buf = (
                    torch.zeros((min(n_rows, self.vocab_row_chunk), d_row), dtype=torch.float32, device=p.device)
                    if mom_full is None
                    else None
                )
                try:
                    for r0 in range(0, n_rows, self.vocab_row_chunk):
                        r1 = min(n_rows, r0 + self.vocab_row_chunk)
                        # Preserve contiguous FP16/BF16/FP32 gradient dtype natively into CUDA kernel (A14!)
                        g_c = p.grad[r0:r1].detach().resolve_conj().resolve_neg()
                        if g_c.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                            g_c = g_c.to(dtype=torch.float32)
                        if not g_c.is_contiguous():
                            g_c = g_c.contiguous()
                        mom_c = mom_full[r0:r1] if mom_full is not None else zero_mom_buf[: r1 - r0]
                        backend_fn(
                            p[r0:r1],
                            g_c,
                            mom_c,
                            lr=lr_v,
                            wd=wd_v,
                            beta=beta_v,
                            eps=eps_v,
                            nesterov=bool(g["nesterov"]),
                            r_star=r_star,
                            frob_floor=frob_floor,
                            guard_gamma=guard_v,
                            box_lo=box_lo,
                            box_hi=box_hi,
                            commit=False,
                            stats_out=stats_p,
                        )
                finally:
                    del zero_mom_buf
                preflight_specs.append((kind, g, p, r_star, frob_floor, box_lo, box_hi, n_rows, p.device, slot_idx))

            # Single GPU->CPU sync per device across ALL vocab params (1 sync total on single-GPU T4, A14!)
            dev_stats_host: dict[torch.device, list[list[int]]] = {
                d: t.detach().cpu().tolist() for d, t in dev_stats.items()
            }
            del dev_stats
            validated_vocab: list[
                tuple[str, dict[str, Any], nn.Parameter, float, float, float | None, float | None, int, int]
            ] = []
            any_bad = False
            for kind, g, p, r_star, frob_floor, box_lo, box_hi, n_rows, p_dev, slot_idx in preflight_specs:
                row_st = dev_stats_host[p_dev][slot_idx]
                bad_cnt = int(row_st[0])
                rst_cnt = int(row_st[1])
                if bad_cnt != 0:
                    any_bad = True
                validated_vocab.append((kind, g, p, r_star, frob_floor, box_lo, box_hi, n_rows, rst_cnt))
            del preflight_specs, dev_stats_host
            if any_bad:
                self.nonfinite_skips += 1
                return False

            # Phase 2A: Execute atomic non-vocab `ChordATGOptim.step()` (with v6.7 batched megakernel if attached)
            if self.core_opt is not None:
                core_skips_before = int(self.core_opt.nonfinite_skips)
                self.core_opt.step()
                core_skips_after = int(self.core_opt.nonfinite_skips)
                if core_skips_after > core_skips_before:
                    self.nonfinite_skips += 1
                    return False

            # Phase 2B: Fused in-place GPU commit (0 CPU staging, 0 extra VRAM, 0 host syncs, bump_version())
            for kind, g, p, r_star, frob_floor, box_lo, box_hi, n_rows, rst_cnt in validated_vocab:
                st = self.vocab_state.get(p)
                if st is None:
                    st = {"step": 0, "momentum": torch.zeros(p.shape, device=p.device, dtype=torch.float32)}
                    self.vocab_state[p] = st
                mom_full = st["momentum"]
                lr_v = float(g["lr"])
                wd_v = float(g["weight_decay"])
                beta_v = float(g["beta"])
                eps_v = float(g["eps"])
                guard_v = float(g["guard_gamma"])
                nesterov_v = bool(g["nesterov"])
                for r0 in range(0, n_rows, self.vocab_row_chunk):
                    r1 = min(n_rows, r0 + self.vocab_row_chunk)
                    g_c = p.grad[r0:r1].detach().resolve_conj().resolve_neg()
                    if g_c.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                        g_c = g_c.to(dtype=torch.float32)
                    if not g_c.is_contiguous():
                        g_c = g_c.contiguous()
                    backend_fn(
                        p[r0:r1],
                        g_c,
                        mom_full[r0:r1],
                        lr=lr_v,
                        wd=wd_v,
                        beta=beta_v,
                        eps=eps_v,
                        nesterov=nesterov_v,
                        r_star=r_star,
                        frob_floor=frob_floor,
                        guard_gamma=guard_v,
                        box_lo=box_lo,
                        box_hi=box_hi,
                        commit=True,
                        stats_out=None,
                    )
                d_chk = n_rows if guard_v > 0.0 else 0
                self.vocab_guard_checks_by_kind[kind] = self.vocab_guard_checks_by_kind.get(kind, 0) + d_chk
                self.vocab_guard_restarts_by_kind[kind] = self.vocab_guard_restarts_by_kind.get(kind, 0) + rst_cnt
                st["step"] = int(st["step"]) + 1

            self.committed_steps += 1
            return True

        # Phase 1 (Reference CPU-staged path): Compute AND validate EVERY vocab chunk ONCE (0.0 extra GPU VRAM beyond one chunk!),
        # staging the validated `(p_prop, mom_new)` slices on host CPU so Phase 2B NEVER recomputes
        # and CANNOT diverge after `core_opt.step()` commits (B1.2!).
        staged_vocab: list[tuple[str, nn.Parameter, list[tuple[int, int, torch.Tensor, torch.Tensor, int, int]]]] = []
        for g, p in active_vocab:
            kind = str(g["kind"])
            st = self.vocab_state.get(p)
            mom_full = st["momentum"] if st is not None else None
            n_rows = int(p.size(0))
            chunk_entries: list[tuple[int, int, torch.Tensor, torch.Tensor, int, int]] = []
            for r0 in range(0, n_rows, self.vocab_row_chunk):
                r1 = min(n_rows, r0 + self.vocab_row_chunk)
                p_c = p[r0:r1]
                g_c = p.grad[r0:r1]
                mom_c = mom_full[r0:r1] if mom_full is not None else torch.zeros_like(p_c, dtype=torch.float32)
                p_prop, mom_new, d_chk, d_rst, ok_c = self._eval_vocab_chunk(
                    p_c,
                    g_c,
                    mom_c,
                    kind=kind,
                    lr=float(g["lr"]),
                    wd=float(g["weight_decay"]),
                    beta=float(g["beta"]),
                    eps=float(g["eps"]),
                    nesterov=bool(g["nesterov"]),
                    emb_lr_scale=float(g["emb_lr_scale"]),
                    head_logit_scale=float(g["head_logit_scale"]),
                    rms_floor=float(g["rms_floor"]),
                    guard_gamma=float(g["guard_gamma"]),
                    box_bounds=g.get("box_bounds"),
                )
                del mom_c
                if not ok_c:
                    del p_prop, mom_new, chunk_entries, staged_vocab
                    self.nonfinite_skips += 1
                    return False
                # Offload validated proposal slice to CPU immediately (keeps GPU scratch strictly at 1 chunk!)
                p_stage = p_prop.detach().to(device="cpu", copy=(p_prop.device.type == "cpu"))
                m_stage = mom_new.detach().to(device="cpu", copy=(mom_new.device.type == "cpu"))
                del p_prop, mom_new
                chunk_entries.append((r0, r1, p_stage, m_stage, d_chk, d_rst))
            staged_vocab.append((kind, p, chunk_entries))

        # Phase 2A: Execute atomic non-vocab `ChordATGOptim.step()`
        if self.core_opt is not None:
            core_skips_before = int(self.core_opt.nonfinite_skips)
            self.core_opt.step()
            core_skips_after = int(self.core_opt.nonfinite_skips)
            if core_skips_after > core_skips_before:
                del staged_vocab
                self.nonfinite_skips += 1
                return False

        # Phase 2B: Copy already-validated finite vocab proposals in-place (ZERO recomputation!)
        for kind, p, chunk_entries in staged_vocab:
            st = self.vocab_state.get(p)
            if st is None:
                st = {"step": 0, "momentum": torch.zeros(p.shape, device=p.device, dtype=torch.float32)}
                self.vocab_state[p] = st
            mom_full = st["momentum"]
            for r0, r1, p_stage, m_stage, d_chk, d_rst in chunk_entries:
                p[r0:r1].copy_(p_stage.to(device=p.device, non_blocking=False))
                mom_full[r0:r1].copy_(m_stage.to(device=mom_full.device, non_blocking=False))
                self.vocab_guard_checks_by_kind[kind] = self.vocab_guard_checks_by_kind.get(kind, 0) + d_chk
                self.vocab_guard_restarts_by_kind[kind] = self.vocab_guard_restarts_by_kind.get(kind, 0) + d_rst
            st["step"] = int(st["step"]) + 1
        del staged_vocab

        self.committed_steps += 1
        return True

    def persistent_state_bytes(self) -> dict[str, Any]:
        core_audit = self.core_opt.persistent_state_bytes() if self.core_opt is not None else {
            "total_params": 0,
            "allocated_params": 0,
            "total_persistent_bytes": 0,
            "by_geometry": {},
            "guard_checks": 0,
            "guard_restarts": 0,
            "nonfinite_skips": 0,
        }
        total_params = int(core_audit["total_params"])
        alloc_params = int(core_audit["allocated_params"])
        total_bytes = int(core_audit["total_persistent_bytes"])
        by_geom: dict[str, dict[str, int]] = {
            k: {"params": int(v["params"]), "state_bytes": int(v["state_bytes"])}
            for k, v in core_audit["by_geometry"].items()
        }

        for g in self.vocab_groups:
            kind = str(g["kind"])
            rec = by_geom.setdefault(kind, {"params": 0, "state_bytes": 0})
            for p in g["params"]:
                n = int(p.numel())
                total_params += n
                rec["params"] += n
                st = self.vocab_state.get(p)
                if st is not None:
                    b = int(st["momentum"].numel() * st["momentum"].element_size())
                    alloc_params += n
                    total_bytes += b
                    rec["state_bytes"] += b

        vocab_checks = sum(self.vocab_guard_checks_by_kind.values())
        vocab_restarts = sum(self.vocab_guard_restarts_by_kind.values())
        core_checks = int(core_audit["guard_checks"])
        core_restarts = int(core_audit["guard_restarts"])
        tot_checks = core_checks + vocab_checks
        tot_restarts = core_restarts + vocab_restarts

        guard_breakdown: dict[str, dict[str, Any]] = {
            "core_non_vocab": {
                "checks": core_checks,
                "restarts": core_restarts,
                "restart_rate": float(core_restarts) / float(core_checks) if core_checks > 0 else 0.0,
            }
        }
        for kind in sorted(set(self.vocab_guard_checks_by_kind) | set(self.vocab_guard_restarts_by_kind)):
            ck = int(self.vocab_guard_checks_by_kind.get(kind, 0))
            rs = int(self.vocab_guard_restarts_by_kind.get(kind, 0))
            guard_breakdown[kind] = {
                "checks": ck,
                "restarts": rs,
                "restart_rate": float(rs) / float(ck) if ck > 0 else 0.0,
            }

        adamw_equiv = 8 * total_params
        adamw_alloc = 8 * alloc_params
        return {
            "mode": "O6",
            "adamw_groups": 0,
            "vocab_row_chunk": int(self.vocab_row_chunk),
            "total_params": int(total_params),
            "allocated_params": int(alloc_params),
            "total_persistent_bytes": int(total_bytes),
            "adamw_equiv_bytes": int(adamw_equiv),
            "bytes_per_allocated_param": (float(total_bytes) / float(alloc_params)) if alloc_params > 0 else 0.0,
            "savings_vs_adamw_pct": (100.0 * (1.0 - float(total_bytes) / float(adamw_alloc))) if adamw_alloc > 0 else 0.0,
            "by_geometry": by_geom,
            "guard_checks": int(tot_checks),
            "guard_restarts": int(tot_restarts),
            "guard_restart_rate": float(tot_restarts) / float(tot_checks) if tot_checks > 0 else 0.0,
            "guard_breakdown": guard_breakdown,
            "nonfinite_skips": int(self.nonfinite_skips),
            "committed_steps": int(self.committed_steps),
            "vocab_megakernel_active": bool(self._vocab_chunk_backend_fn is not None),
            "core_megakernel_active": bool(
                self.core_opt is not None and getattr(self.core_opt, "_commit_step_backend_fn", None) is not None
            ),
            "no_host_sync": bool(self.no_host_sync),
            "ns_cadence": int(self.ns_cadence),
            "fp32_ns": bool(self.fp32_ns),
            "bf16_ns": bool(self.bf16_ns),
            "bf16_ns_active": bool(
                self.bf16_ns
                and self.core_opt is not None
                and any(_device_supports_bf16_ns(p.device) for g in self.core_opt.param_groups for p in g["params"])
            ),
            "ns_iters": int(self.ns_iters),
            "ns_steps_executed": int(core_audit.get("ns_steps_executed", 0)),
            "off_cadence_steps": int(core_audit.get("off_cadence_steps", 0)),
            "core_no_host_sync": bool(self.no_host_sync),
            "core_ns_cadence": int(self.ns_cadence),
            "core_fp32_ns": bool(self.fp32_ns),
            "core_bf16_ns": bool(self.bf16_ns),
            "core_bf16_ns_active": bool(
                self.bf16_ns
                and self.core_opt is not None
                and any(_device_supports_bf16_ns(p.device) for g in self.core_opt.param_groups for p in g["params"])
            ),
            "core_bf16_ns_blocks": int(getattr(self.core_opt, "_v70_bf16_ns_blocks", 0)) if self.core_opt is not None else 0,
            "core_ns_iters": int(self.ns_iters),
            "core_ns_steps_executed": int(core_audit.get("ns_steps_executed", 0)),
            "core_off_cadence_steps": int(core_audit.get("off_cadence_steps", 0)),
        }


def _max_abs_rmsnorm_gain(model: nn.Module) -> float:
    max_val = 0.0
    for mod in model.modules():
        if isinstance(mod, (mb70.RMSNormV70, mb70.RMSNormGatedV70)):
            w = getattr(mod, "weight", None)
            if isinstance(w, nn.Parameter) and w.numel() > 0:
                val = float(w.detach().abs().max().item())
                if not math.isfinite(val):
                    return float("inf")
                if val > max_val:
                    max_val = val
    return max_val


@torch.no_grad()
def activate_segconj_third_branch_inplace(model: mb70.ChordV70Model) -> int:
    """Activate `w_c = w_a, b_c = b_a` while keeping `m3 = 0` on all `SegConjConv4SiLU` modules
    (matching `load_from_silu_conv1d(..., activate_third_branch=True)`). Leaves zero-shot outputs
    bit-identical (`m3 == 0`) while ensuring nonzero Step-1 `m3` gradients during healing (B8!)."""
    n_updated = 0
    for mod in model.modules():
        if isinstance(mod, mb70.SegConjConv4SiLU):
            mod.w_c.copy_(mod.w_a)
            mod.b_c.copy_(mod.b_a)
            mod.m3.zero_()
            n_updated += 1
    return n_updated


@torch.no_grad()
def build_scale_matched_random_student(
    student_cfg: mb70.ChordV70Config,
    reference_student: mb70.ChordV70Model,
    *,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> mb70.ChordV70Model:
    """Construct a random-direction control matching the per-parameter RMS scale of `reference_student`
    (A5: isolates genuine transport structure from parameter-scale differences)."""
    _seed_everything(seed)
    with torch.device(device):
        ctrl = mb70.ChordV70Model(student_cfg)
    if dtype != torch.float32:
        ctrl = ctrl.to(dtype=dtype)
    for (n_c, p_c), (n_r, p_r) in zip(ctrl.named_parameters(), reference_student.named_parameters()):
        if n_c != n_r or tuple(p_c.shape) != tuple(p_r.shape):
            raise AssertionError(f"Parameter mismatch in scale-matched control: {n_c} vs {n_r}")
        rms_r = float(p_r.detach().float().pow(2).mean().sqrt().item())
        rms_c = float(p_c.detach().float().pow(2).mean().sqrt().item())
        if rms_r == 0.0:
            p_c.zero_()
        else:
            if rms_c == 0.0:
                # Reproducible nonzero random direction for zero-init tensors like `A_log` / `dt_bias` (A5!)
                rand_dir = torch.randn(p_c.shape, device=p_c.device, dtype=torch.float32)
                rms_dir = float(rand_dir.pow(2).mean().sqrt().item())
                p_c.copy_((rand_dir * (rms_r / max(rms_dir, 1.0e-12))).to(dtype=p_c.dtype))
            else:
                p_c.mul_(rms_r / rms_c)
    ctrl.eval()
    return ctrl


# ============================================================================
# SECTION 6: Vocab-Row Streamed Master Certificate (B1 Host RAM + B9 Paged Cert)
# ============================================================================


def _slice_ieee_subnormal_or_nonfinite_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Flush-independent raw integer bit-view check matching `tr70._has_ieee_subnormal_or_nonfinite`,
    returning a 0-D `torch.bool` tensor on `tensor.device` with ZERO host syncs (`#679`)."""
    dev = tensor.device
    if tensor.numel() == 0:
        return torch.zeros((), dtype=torch.bool, device=dev)
    dt = tensor.dtype
    t = tensor.detach().contiguous()
    if dt == torch.float64:
        bits = t.view(torch.int64)
        exp = (bits >> 52) & 0x7FF
        mant = bits & 0xFFFFFFFFFFFFF
        return (((exp == 0) & (mant != 0)) | (exp == 0x7FF)).any()
    if dt == torch.float32:
        bits = t.view(torch.int32)
        exp = (bits >> 23) & 0xFF
        mant = bits & 0x7FFFFF
        return (((exp == 0) & (mant != 0)) | (exp == 0xFF)).any()
    if dt == torch.bfloat16:
        bits = t.view(torch.int16).to(torch.int32) & 0xFFFF
        exp = (bits >> 7) & 0xFF
        mant = bits & 0x7F
        return (((exp == 0) & (mant != 0)) | (exp == 0xFF)).any()
    if dt == torch.float16:
        bits = t.view(torch.int16).to(torch.int32) & 0xFFFF
        exp = (bits >> 10) & 0x1F
        mant = bits & 0x3FF
        return (((exp == 0) & (mant != 0)) | (exp == 0x1F)).any()
    return ~torch.isfinite(t).all()


def _chunked_finite_and_subnormal_check_tensors(
    tensor: torch.Tensor,
    *,
    row_chunk: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate `(all_finite_t, any_subnormal_or_nonfinite_t)` as 0-D bool tensors on `tensor.device`
    in bounded `O(row_chunk)` working memory with ZERO per-chunk host syncs (`B1.4`, `#679`!)."""
    dev = tensor.device
    if tensor.numel() == 0:
        return torch.ones((), dtype=torch.bool, device=dev), torch.zeros((), dtype=torch.bool, device=dev)
    if tensor.ndim == 0:
        return torch.isfinite(tensor), _slice_ieee_subnormal_or_nonfinite_tensor(tensor)
    n0 = int(tensor.shape[0])
    step = max(1, int(row_chunk))
    all_fin_t = torch.ones((), dtype=torch.bool, device=dev)
    any_sub_t = torch.zeros((), dtype=torch.bool, device=dev)
    for start in range(0, n0, step):
        sl = tensor[start : min(n0, start + step)]
        all_fin_t = all_fin_t & torch.isfinite(sl).all()
        any_sub_t = any_sub_t | _slice_ieee_subnormal_or_nonfinite_tensor(sl)
        del sl
    return all_fin_t, any_sub_t


def _chunked_finite_and_subnormal_check(
    tensor: torch.Tensor,
    *,
    row_chunk: int = 1024,
) -> tuple[bool, bool]:
    """Return `(all_finite, any_subnormal_or_nonfinite)` in bounded `O(row_chunk)` working memory
    with a single batched host sync (`B1.4`, `#679`!)."""
    all_fin_t, any_sub_t = _chunked_finite_and_subnormal_check_tensors(tensor, row_chunk=row_chunk)
    fin_ok, sub_any = torch.stack((all_fin_t, any_sub_t)).tolist()
    return bool(fin_ok), bool(sub_any)


def _validate_pilot_retrieval_cert_dict(
    cert_d: Any,
    *,
    expected_mode: str | None,
    page_open_tol: float | None,
    expected_grid_shape: tuple[int, int, int] | None = None,
    expected_device: torch.device | None = None,
) -> tuple[bool, float, dict[str, Any] | None]:
    """Strict wrapper around `tr70._validate_retrieval_cert_dict` adding fail-closed
    mode, device/FP64-grid, `opened_pages == 0`, `total_remote_pages >= 0`, and dual-certificate
    (`eps_r_closed_pages` / `eps_r_ratio_cert`) verification for `attn_mode == "grouped_paged"`
    with ZERO `.cpu()` / `nonzero` / bool-mask indexing."""
    ok_base, eps_val = tr70._validate_retrieval_cert_dict(
        cert_d,
        expected_mode=expected_mode,
        page_open_tol=page_open_tol,
        expected_grid_shape=expected_grid_shape,
    )
    if not ok_base or (not isinstance(cert_d, dict)):
        return False, float("inf"), None
    if expected_mode != "grouped_paged":
        return True, float(eps_val), None

    if cert_d.get("mode") != "grouped_paged":
        return False, float("inf"), None
    if "tol_satisfied" not in cert_d or (not isinstance(cert_d["tol_satisfied"], (bool, np.bool_))) or (not bool(cert_d["tol_satisfied"])):
        return False, float("inf"), None
    op_raw = cert_d.get("opened_pages", None)
    if isinstance(op_raw, (bool, np.bool_)) or (not isinstance(op_raw, (int, np.integer))) or int(op_raw) != 0:
        return False, float("inf"), None
    rem_raw = cert_d.get("total_remote_pages", None)
    if isinstance(rem_raw, (bool, np.bool_)) or (not isinstance(rem_raw, (int, np.integer))) or int(rem_raw) < 0:
        return False, float("inf"), None
    eps_grid = cert_d.get("eps_r", None)
    closed_grid = cert_d.get("eps_r_closed_pages", None)
    ratio_grid = cert_d.get("eps_r_ratio_cert", None)
    if not (
        isinstance(eps_grid, torch.Tensor)
        and isinstance(closed_grid, torch.Tensor)
        and isinstance(ratio_grid, torch.Tensor)
        and eps_grid.dtype == torch.float64
        and closed_grid.dtype == torch.float64
        and ratio_grid.dtype == torch.float64
    ):
        return False, float("inf"), None
    if expected_device is not None and (
        eps_grid.device != expected_device
        or closed_grid.device != expected_device
        or ratio_grid.device != expected_device
    ):
        return False, float("inf"), None
    if tuple(closed_grid.shape) != tuple(eps_grid.shape) or tuple(ratio_grid.shape) != tuple(eps_grid.shape):
        return False, float("inf"), None
    if expected_grid_shape is not None and tuple(eps_grid.shape) != expected_grid_shape:
        return False, float("inf"), None
    with torch.no_grad():
        eps_64 = eps_grid.detach()
        cl_64 = closed_grid.detach()
        rc_64 = ratio_grid.detach()
        if eps_64.numel() == 0:
            return True, float(eps_val), {
                "eps_r_closed_pages_max": 0.0,
                "eps_r_ratio_cert_max_finite": 0.0,
                "ratio_cert_finite_count": 0,
                "ratio_cert_total_count": 0,
                "total_remote_pages": int(rem_raw),
            }
        # Strictly verify non-NaN, nonnegative, and exact eps_r == min(closedPages, ratioCert) on-device
        # with a single batched host readout (4 -> 1 sync per macro block)!
        bad_dual = (
            torch.isnan(eps_64).any()
            | torch.isnan(cl_64).any()
            | torch.isnan(rc_64).any()
            | (eps_64 < 0.0).any()
            | (cl_64 < 0.0).any()
            | (rc_64 < 0.0).any()
            | (eps_64 != torch.minimum(cl_64, rc_64)).any()
        )
        zero_0 = torch.zeros((), device=eps_64.device, dtype=torch.float64)
        cl_max_t = cl_64.amax()
        rc_fin_mask = torch.isfinite(rc_64)
        rc_fin_cnt_t = rc_fin_mask.to(dtype=torch.float64).sum()
        rc_max_fin_t = torch.where(rc_fin_mask, rc_64, zero_0).amax()
        bad_f, cl_max, rc_fin_f, rc_max_raw = torch.stack(
            [bad_dual.to(dtype=torch.float64), cl_max_t, rc_fin_cnt_t, rc_max_fin_t]
        ).tolist()
        if bad_f != 0.0:
            return False, float("inf"), None
        rc_fin_cnt = int(round(rc_fin_f))
        rc_tot_cnt = int(rc_64.numel())
        rc_max_fin: float | None = float(rc_max_raw) if rc_fin_cnt > 0 else None
    return True, float(eps_val), {
        "eps_r_closed_pages_max": (float(cl_max) if math.isfinite(float(cl_max)) else None),
        "eps_r_ratio_cert_max_finite": (rc_max_fin if (rc_max_fin is not None and math.isfinite(rc_max_fin)) else None),
        "ratio_cert_finite_count": int(rc_fin_cnt),
        "ratio_cert_total_count": int(rc_tot_cnt),
        "total_remote_pages": int(rem_raw),
    }


@torch.no_grad()
def _assert_default_grouped_paged_calib_buffers(student: mb70.ChordV70Model) -> None:
    """Fail-closed verification that freshly compiled `ChordV70Model` calibration buffers are
    deterministically initialized to exact `(1.0, 0.0)` with shape `(attn_num_q_heads,)` and
    precision `>= FP32` (catches any uninitialized `to_empty()` buffer regressions, `#812`/`#813`)."""
    exp_shape = (int(student.cfg.attn_num_q_heads),)
    for m_idx, blk in enumerate(student.macro_blocks):
        mixer = blk.attn.mixer
        beta_t = getattr(mixer, "grouped_page_beta", None)
        bias_t = getattr(mixer, "grouped_page_bias", None)
        if not (isinstance(beta_t, torch.Tensor) and isinstance(bias_t, torch.Tensor)):
            raise RuntimeError(f"macro_blocks[{m_idx}] missing grouped_page_beta/grouped_page_bias buffers")
        if tuple(beta_t.shape) != exp_shape or tuple(bias_t.shape) != exp_shape:
            raise RuntimeError(
                f"macro_blocks[{m_idx}] grouped_page buffer shape mismatch: "
                f"beta={tuple(beta_t.shape)}, bias={tuple(bias_t.shape)}, expected={exp_shape}"
            )
        if (not beta_t.is_floating_point()) or beta_t.element_size() < 4 or (not bias_t.is_floating_point()) or bias_t.element_size() < 4:
            raise RuntimeError(
                f"macro_blocks[{m_idx}] grouped_page buffers must be >= FP32 floating tensors, "
                f"got beta={beta_t.dtype}, bias={bias_t.dtype}"
            )
        ok_def = (
            torch.isfinite(beta_t).all()
            & torch.isfinite(bias_t).all()
            & beta_t.eq(1.0).all()
            & bias_t.eq(0.0).all()
        )
        if not bool(ok_def.item()):
            raise RuntimeError(
                f"macro_blocks[{m_idx}] compiled student has non-default grouped_page calibration buffers "
                f"(possible uninitialized to_empty() memory): beta={beta_t.detach().cpu().tolist()}, "
                f"bias={bias_t.detach().cpu().tolist()}"
            )


@torch.no_grad()
def _extract_grouped_paged_calib_stats(student: mb70.ChordV70Model) -> dict[str, Any]:
    """Summarize calibrated `grouped_page_beta` / `grouped_page_bias` buffers across macro blocks
    in strict RFC-8259 JSON format (verifying exact shape `(attn_num_q_heads,)`, `>= FP32` precision,
    and finiteness)."""
    exp_shape = (int(student.cfg.attn_num_q_heads),)
    per_macro: list[dict[str, Any]] = []
    all_beta_vals: list[float] = []
    all_bias_vals: list[float] = []
    all_ge_fp32 = True
    all_finite = True
    all_shape_ok = True
    for m_idx, blk in enumerate(student.macro_blocks):
        mixer = blk.attn.mixer
        beta_t = getattr(mixer, "grouped_page_beta", None)
        bias_t = getattr(mixer, "grouped_page_bias", None)
        if not (isinstance(beta_t, torch.Tensor) and isinstance(bias_t, torch.Tensor)):
            all_ge_fp32 = False
            all_finite = False
            all_shape_ok = False
            per_macro.append({"macro_idx": int(m_idx), "present": False})
            continue
        shape_ok_m = bool(tuple(beta_t.shape) == exp_shape and tuple(bias_t.shape) == exp_shape)
        all_shape_ok = all_shape_ok and shape_ok_m
        ge_fp32_m = bool(beta_t.is_floating_point() and beta_t.element_size() >= 4 and bias_t.is_floating_point() and bias_t.element_size() >= 4)
        all_ge_fp32 = all_ge_fp32 and ge_fp32_m
        b64 = beta_t.detach().to(dtype=torch.float64)
        o64 = bias_t.detach().to(dtype=torch.float64)
        fin_m = bool(torch.isfinite(b64).all().item() and torch.isfinite(o64).all().item())
        all_finite = all_finite and fin_m
        if fin_m and b64.numel() > 0:
            b_list = [float(x) for x in b64.reshape(-1).tolist()]
            o_list = [float(x) for x in o64.reshape(-1).tolist()]
            all_beta_vals.extend(b_list)
            all_bias_vals.extend(o_list)
            per_macro.append({
                "macro_idx": int(m_idx),
                "beta_dtype": str(beta_t.dtype),
                "bias_dtype": str(bias_t.dtype),
                "beta_shape": list(beta_t.shape),
                "bias_shape": list(bias_t.shape),
                "shape_ok": bool(shape_ok_m),
                "beta_min": float(min(b_list)),
                "beta_max": float(max(b_list)),
                "beta_mean": float(sum(b_list) / float(len(b_list))),
                "bias_min": float(min(o_list)),
                "bias_max": float(max(o_list)),
                "bias_mean": float(sum(o_list) / float(len(o_list))),
                "beta_per_head": b_list,
                "bias_per_head": o_list,
            })
        else:
            per_macro.append({
                "macro_idx": int(m_idx),
                "beta_dtype": str(beta_t.dtype),
                "bias_dtype": str(bias_t.dtype),
                "beta_shape": list(beta_t.shape),
                "bias_shape": list(bias_t.shape),
                "shape_ok": bool(shape_ok_m),
                "finite": False,
            })
    summary: dict[str, Any] = {
        "sink_tokens": int(student.cfg.sink_tokens),
        "page_outliers": int(student.cfg.page_outliers),
        "window_size": int(student.cfg.window_size),
        "page_size": int(student.cfg.page_size),
        "expected_head_shape": list(exp_shape),
        "all_shape_ok": bool(all_shape_ok),
        "all_ge_fp32": bool(all_ge_fp32),
        "all_finite": bool(all_finite),
        "per_macro": per_macro,
    }
    if all_finite and all_beta_vals and all_bias_vals:
        summary.update({
            "beta_min": float(min(all_beta_vals)),
            "beta_max": float(max(all_beta_vals)),
            "beta_mean": float(sum(all_beta_vals) / float(len(all_beta_vals))),
            "bias_min": float(min(all_bias_vals)),
            "bias_max": float(max(all_bias_vals)),
            "bias_mean": float(sum(all_bias_vals) / float(len(all_bias_vals))),
        })
    return summary


def _assert_compatible_student_configs(
    cfg_primary: mb70.ChordV70Config,
    cfg_companion: mb70.ChordV70Config,
    *,
    context: str,
    exc_cls: type[Exception] = RuntimeError,
) -> None:
    """Fail-closed structural architecture compatibility check between two `ChordV70Config`
    objects (e.g. primary checkpoint vs `--resume-transport-ckpt` companion, B9c)."""
    p_delta = [cfg_primary.macro_delta_dims(m_i) for m_i in range(int(cfg_primary.n_macro_blocks))]
    c_delta = [cfg_companion.macro_delta_dims(m_i) for m_i in range(int(cfg_companion.n_macro_blocks))]
    checks: list[tuple[str, Any, Any]] = [
        ("vocab_size", int(cfg_primary.vocab_size), int(cfg_companion.vocab_size)),
        ("hidden_size", int(cfg_primary.hidden_size), int(cfg_companion.hidden_size)),
        ("n_macro_blocks", int(cfg_primary.n_macro_blocks), int(cfg_companion.n_macro_blocks)),
        ("delta_per_macro", int(cfg_primary.delta_per_macro), int(cfg_companion.delta_per_macro)),
        ("per_layer_ffn_sizes", cfg_primary.resolved_per_layer_ffn_sizes(), cfg_companion.resolved_per_layer_ffn_sizes()),
        ("delta_num_k_heads", int(cfg_primary.delta_num_k_heads), int(cfg_companion.delta_num_k_heads)),
        ("delta_num_v_heads", int(cfg_primary.delta_num_v_heads), int(cfg_companion.delta_num_v_heads)),
        ("macro_delta_dims", p_delta, c_delta),
        ("conv_kernel_size", int(cfg_primary.conv_kernel_size), int(cfg_companion.conv_kernel_size)),
        ("attn_num_q_heads", int(cfg_primary.attn_num_q_heads), int(cfg_companion.attn_num_q_heads)),
        ("attn_num_kv_heads", int(cfg_primary.attn_num_kv_heads), int(cfg_companion.attn_num_kv_heads)),
        ("attn_head_dim", int(cfg_primary.attn_head_dim), int(cfg_companion.attn_head_dim)),
        ("rotary_dim", int(cfg_primary.rotary_dim), int(cfg_companion.rotary_dim)),
        ("rope_theta", float(cfg_primary.rope_theta), float(cfg_companion.rope_theta)),
        ("rms_norm_eps", float(cfg_primary.rms_norm_eps), float(cfg_companion.rms_norm_eps)),
        ("use_clos3", bool(cfg_primary.use_clos3), bool(cfg_companion.use_clos3)),
        ("strict_clos3", bool(cfg_primary.strict_clos3), bool(cfg_companion.strict_clos3)),
        ("clos_b", cfg_primary.clos_b, cfg_companion.clos_b),
        ("clos_a_mid", cfg_primary.clos_a_mid, cfg_companion.clos_a_mid),
        ("tie_word_embeddings", bool(cfg_primary.tie_word_embeddings), bool(cfg_companion.tie_word_embeddings)),
        ("absorbed_rms_gains", bool(cfg_primary.absorbed_rms_gains), bool(cfg_companion.absorbed_rms_gains)),
        ("use_reversible_rails", bool(cfg_primary.use_reversible_rails), bool(cfg_companion.use_reversible_rails)),
        ("ffn_stages_per_rail", int(cfg_primary.ffn_stages_per_rail), int(cfg_companion.ffn_stages_per_rail)),
    ]
    mismatches = [f"{k}: primary={v1!r} vs companion={v2!r}" for k, v1, v2 in checks if v1 != v2]
    if mismatches:
        raise exc_cls(
            f"Incompatible student configurations ({context}): {'; '.join(mismatches[:6])}"
        )


def save_student_checkpoint_atomic(
    path: Path | str,
    student: mb70.ChordV70Model,
    *,
    uq: torch.Tensor | None = None,
    lam_width: float | None = None,
    ngram_residual: Any | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> str:
    """Atomically save a `ChordV70Model` checkpoint with full `ChordV70Config.to_dict()`,
    exact `(attn_num_q_heads,)` `>= FP32` `grouped_page_beta`/`grouped_page_bias` buffers,
    optional `ngram_residual` state, and zero-window `mkstemp` + parent-directory `fsync`
    (strictly compatible with `torch.load(..., weights_only=True)`)."""
    ckpt_path = Path(path).resolve()
    calib_stats = _extract_grouped_paged_calib_stats(student)
    if (not calib_stats["all_shape_ok"]) or (not calib_stats["all_ge_fp32"]) or (not calib_stats["all_finite"]):
        raise RuntimeError(
            f"Refusing to save student checkpoint with invalid grouped_paged buffers: {calib_stats}"
        )
    if not _all_params_finite(student):
        raise RuntimeError("Refusing to save student checkpoint containing non-finite parameters")
    if bool(student.cfg.tie_word_embeddings) and (
        (student.lm_head.weight is not student.embed_tokens.weight)
        and (not bool(torch.equal(student.lm_head.weight.detach(), student.embed_tokens.weight.detach())))
    ):
        raise RuntimeError("Refusing to save tied-embedding student checkpoint with diverged embed_tokens/lm_head weights")

    sd_cpu = {k: v.detach().to(device="cpu").clone() for k, v in student.state_dict().items()}
    # B3a/B3b: Validate the ACTUAL serialized state_dict against the canonical `ChordV70Model(student.cfg)`
    # keyset, exact tensor shapes (including tied aliases), dtypes, and finiteness BEFORE any filesystem touch!
    with torch.device("meta"):
        ref_student = mb70.ChordV70Model(student.cfg)
    ref_sd = ref_student.state_dict()
    ref_param_names = {pname for pname, _ in ref_student.named_parameters()}
    exp_cal_shape = (int(student.cfg.attn_num_q_heads),)
    expected_cal_keys = {
        f"macro_blocks.{m_i}.attn.mixer.{cal_n}"
        for m_i in range(int(student.cfg.n_macro_blocks))
        for cal_n in ("grouped_page_beta", "grouped_page_bias")
    }
    missing_sd_cal = sorted(expected_cal_keys - set(sd_cpu.keys()))
    if missing_sd_cal:
        raise RuntimeError(
            f"Refusing to save student checkpoint: serialized state_dict missing required grouped_paged "
            f"calibration buffer(s) (non-persistent buffer?): {missing_sd_cal[:6]}"
        )
    missing_sd_keys = sorted(set(ref_sd.keys()) - set(sd_cpu.keys()))
    if missing_sd_keys:
        raise RuntimeError(
            f"Refusing to save student checkpoint: serialized state_dict missing canonical key(s): {missing_sd_keys[:6]}"
        )
    extra_sd_keys = sorted(set(sd_cpu.keys()) - set(ref_sd.keys()))
    if extra_sd_keys:
        raise RuntimeError(
            f"Refusing to save student checkpoint: serialized state_dict contains unexpected key(s): {extra_sd_keys[:6]}"
        )
    for k_ref, v_ref in ref_sd.items():
        v_sd = sd_cpu[k_ref]
        if (not isinstance(v_sd, torch.Tensor)) or tuple(v_sd.shape) != tuple(v_ref.shape):
            raise RuntimeError(
                f"Refusing to save student checkpoint: serialized tensor {k_ref!r} shape mismatch "
                f"(got {getattr(v_sd, 'shape', None)} vs canonical {tuple(v_ref.shape)})"
            )
        if k_ref in expected_cal_keys:
            if (
                (not v_sd.is_floating_point())
                or v_sd.element_size() < 4
                or tuple(v_sd.shape) != exp_cal_shape
                or (not bool(torch.isfinite(v_sd).all().item()))
            ):
                raise RuntimeError(
                    f"Refusing to save student checkpoint: serialized calibration buffer {k_ref!r} is invalid "
                    f"(dtype={v_sd.dtype}, shape={tuple(v_sd.shape)}, expected={exp_cal_shape})"
                )
        elif (k_ref in ref_param_names) or v_ref.is_floating_point():
            if (not v_sd.is_floating_point()) or (not bool(torch.isfinite(v_sd).all().item())):
                raise RuntimeError(
                    f"Refusing to save student checkpoint: serialized tensor {k_ref!r} must be finite floating-point"
                )
    del ref_sd, ref_student
    if bool(student.cfg.tie_word_embeddings):
        emb_sd = sd_cpu.get("embed_tokens.weight")
        lm_sd = sd_cpu.get("lm_head.weight")
        if (not isinstance(emb_sd, torch.Tensor)) or (not isinstance(lm_sd, torch.Tensor)) or (not bool(torch.equal(emb_sd, lm_sd))):
            raise RuntimeError("Refusing to save tied-embedding student checkpoint with missing/diverged serialized vocab weights")

    payload: dict[str, Any] = {
        "schema_version": "chord_v73_student_ckpt_v1",
        "student_config": student.cfg.to_dict(),
        "model_state_dict": sd_cpu,
        "grouped_paged_calib_stats": calib_stats,
    }
    if uq is not None:
        if (not isinstance(uq, torch.Tensor)) or (not uq.is_floating_point()) or uq.ndim != 2:
            raise ValueError(
                f"Refusing to save invalid uq tensor in student checkpoint: expected 2D floating tensor, got {type(uq).__name__}/{getattr(uq, 'dtype', None)}"
            )
        if int(uq.shape[1]) != int(student.cfg.hidden_size) or int(uq.shape[0]) < int(student.cfg.hidden_size):
            raise ValueError(
                f"Refusing to save uq with shape {tuple(uq.shape)} incompatible with student hidden_size={student.cfg.hidden_size}"
            )
        uq_cpu = uq.detach().to(device="cpu").clone()
        tr70._validate_orthonormal_frame(uq_cpu, (int(uq_cpu.shape[0]), int(student.cfg.hidden_size)), "save_checkpoint.uq")
        payload["uq"] = uq_cpu
    if lam_width is not None:
        if isinstance(lam_width, bool) or (not math.isfinite(float(lam_width))) or float(lam_width) <= 0.0:
            raise ValueError(f"lam_width must be finite > 0, got {lam_width!r}")
        payload["lam_width"] = float(lam_width)
    if ngram_residual is not None:
        # B3c: Pre-validate N-gram config, hidden_size match, and snapshot buffers against the frozen engine's
        # exact restoration checks BEFORE creating any parent directory or temp file!
        he = _import_healing_engine()
        try:
            ng_probe = he.LowRankHashedNGramResidual(
                hidden_size=ngram_residual.hidden_size,
                rank=ngram_residual.requested_rank,
                num_buckets=ngram_residual.num_buckets,
                order=ngram_residual.order,
                shrinkage=ngram_residual.shrinkage,
                dropout=ngram_residual.dropout,
                max_scale=ngram_residual.max_scale,
                vocab_chunk_size=ngram_residual.vocab_chunk_size,
                device=torch.device("meta"),
            )
        except Exception as exc:
            raise RuntimeError(f"Refusing to save student checkpoint with invalid ngram_residual config: {exc}") from exc
        if int(ng_probe.hidden_size) != int(student.cfg.hidden_size):
            raise RuntimeError(
                f"Refusing to save student checkpoint: ngram_residual.hidden_size ({int(ng_probe.hidden_size)}) "
                f"!= student.cfg.hidden_size ({int(student.cfg.hidden_size)})"
            )
        ng_bufs = ngram_residual.snapshot_cpu()
        if not isinstance(ng_bufs, Mapping):
            raise RuntimeError(
                f"Refusing to save student checkpoint: ngram_residual.snapshot_cpu() must return Mapping, "
                f"got {type(ng_bufs).__name__}"
            )
        req_ng_keys = ("basis_u", "table", "total_counts", "h_ub")
        extra_ng_keys = sorted(set(ng_bufs.keys()) - set(req_ng_keys))
        if extra_ng_keys:
            raise RuntimeError(
                f"Refusing to save student checkpoint: ngram_buffers contains unexpected keys {extra_ng_keys[:5]}"
            )
        for ng_k in req_ng_keys:
            if ng_k not in ng_bufs:
                raise RuntimeError(f"Refusing to save student checkpoint: ngram_buffers missing key {ng_k!r}")
            ng_src = ng_bufs[ng_k]
            ng_ref = getattr(ng_probe, ng_k)
            if (not isinstance(ng_src, torch.Tensor)) or (not ng_src.is_floating_point()):
                raise RuntimeError(
                    f"Refusing to save student checkpoint: ngram_buffers[{ng_k!r}] must be floating Tensor, "
                    f"got {type(ng_src).__name__}/{getattr(ng_src, 'dtype', None)}"
                )
            if tuple(ng_src.shape) != tuple(ng_ref.shape):
                raise RuntimeError(
                    f"Refusing to save student checkpoint: ngram_buffers[{ng_k!r}] shape mismatch "
                    f"(got {tuple(ng_src.shape)} vs expected {tuple(ng_ref.shape)})"
                )
            if not bool(torch.isfinite(ng_src).all().item()):
                raise RuntimeError(
                    f"Refusing to save student checkpoint: ngram_buffers[{ng_k!r}] contains non-finite values"
                )
            ng_cast = ng_src.detach().to(dtype=ng_ref.dtype)
            if not bool(torch.isfinite(ng_cast).all().item()):
                raise RuntimeError(
                    f"Refusing to save student checkpoint: ngram_buffers[{ng_k!r}] overflows {ng_ref.dtype}"
                )
        del ng_probe
        payload["ngram_config"] = {
            "hidden_size": int(ngram_residual.hidden_size),
            "rank": int(ngram_residual.requested_rank),
            "num_buckets": int(ngram_residual.num_buckets),
            "order": int(ngram_residual.order),
            "shrinkage": float(ngram_residual.shrinkage),
            "dropout": float(ngram_residual.dropout),
            "max_scale": float(ngram_residual.max_scale),
            "vocab_chunk_size": int(ngram_residual.vocab_chunk_size),
        }
        payload["ngram_buffers"] = ng_bufs
    meta_dict = dict(_to_jsonable(extra_meta)) if extra_meta is not None else {}
    meta_dict["ngram_residual_included"] = bool(ngram_residual is not None)
    payload["meta"] = meta_dict

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    mkstemp_res: list[Any] = []
    dir_fds: list[int] = []
    replaced = False
    try:
        try:
            mkstemp_res.extend(
                tempfile.mkstemp(prefix=f".{ckpt_path.name}.", suffix=".tmp", dir=str(ckpt_path.parent))
            )
            with os.fdopen(mkstemp_res[0], "wb", closefd=False) as fh:
                torch.save(payload, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(mkstemp_res[1], ckpt_path)
            replaced = True
            if hasattr(os, "O_DIRECTORY"):
                dir_fds.append(os.open(str(ckpt_path.parent), os.O_RDONLY | os.O_DIRECTORY))
                os.fsync(dir_fds[0])
        finally:
            _drain_atomic_cleanup(dir_fds, mkstemp_res, replaced)
    finally:
        if dir_fds or mkstemp_res:
            _drain_atomic_cleanup(dir_fds, mkstemp_res, replaced)
    return str(ckpt_path)


def _peek_student_checkpoint_meta(path: Path | str) -> dict[str, Any] | None:
    """Strictly inspect lightweight metadata (`student_config`, checkpoint format, `uq`/`lam_width`/
    `ngram_buffers` presence) via `weights_only=True` without loading tensor data into RAM."""
    ckpt_path = Path(path).resolve()
    if not ckpt_path.is_file():
        return None
    try:
        payload = torch.load(ckpt_path, map_location="meta", weights_only=True)
    except Exception:
        try:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except Exception:
            return None
    if not isinstance(payload, dict):
        return None
    cfg_valid: dict[str, Any] | None = None
    if isinstance(payload.get("student_config"), dict):
        try:
            cfg_valid = mb70.ChordV70Config.from_dict(dict(payload["student_config"])).to_dict()
        except Exception:
            cfg_valid = None
    fmt = (
        "model_state_dict"
        if "model_state_dict" in payload
        else (
            "state_dict"
            if "state_dict" in payload
            else ("student_params_legacy" if "student_params" in payload else "unknown")
        )
    )
    has_ng_buf = isinstance(payload.get("ngram_buffers"), dict)
    has_ng_cfg = isinstance(payload.get("ngram_config"), dict)
    return {
        "student_config": cfg_valid,
        "checkpoint_format": fmt,
        "schema_version": str(payload.get("schema_version", "unknown")),
        "has_uq": isinstance(payload.get("uq"), torch.Tensor),
        "has_lam_width": payload.get("lam_width") is not None,
        "has_ngram_buffers": bool(has_ng_buf),
        "has_ngram_config": bool(has_ng_cfg),
        "has_ngram_residual": bool(has_ng_buf and has_ng_cfg),
    }


def _restore_ngram_residual_from_payload(
    payload: dict[str, Any],
    *,
    expected_hidden_size: int,
    device: torch.device,
    companion_payload: dict[str, Any] | None = None,
    is_v73_schema: bool = False,
) -> tuple[Any | None, dict[str, Any] | None]:
    """Restore a `LowRankHashedNGramResidual` persisted in a v7.3 or frozen legacy
    `healing_engine_v70` checkpoint payload, validating `meta.ngram_residual_included`
    consistency (`B5`) and inheriting verified companion `ngram_config` for legacy
    `student_params + ngram_buffers` checkpoints (`B9a`)."""
    meta_d = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    meta_inc = meta_d.get("ngram_residual_included", None)
    if meta_inc is not None and (not isinstance(meta_inc, (bool, np.bool_))):
        raise RuntimeError(
            f"Malformed checkpoint meta.ngram_residual_included: expected bool, got {type(meta_inc).__name__}"
        )
    has_buf = ("ngram_buffers" in payload) and (payload["ngram_buffers"] is not None)
    has_primary_cfg = ("ngram_config" in payload) and (payload["ngram_config"] is not None)
    has_comp_cfg = (
        companion_payload is not None
        and ("ngram_config" in companion_payload)
        and (companion_payload["ngram_config"] is not None)
    )

    if meta_inc is True and (not has_buf):
        raise RuntimeError(
            "Damaged checkpoint: meta.ngram_residual_included=True but 'ngram_buffers' is missing"
        )
    if meta_inc is False and (has_buf or has_primary_cfg):
        raise RuntimeError(
            "Damaged checkpoint: meta.ngram_residual_included=False contradicts present N-gram keys"
        )
    if (not has_buf) and (not has_primary_cfg):
        return None, None
    if has_primary_cfg and (not has_buf):
        raise RuntimeError(
            "Damaged checkpoint: 'ngram_config' is present without 'ngram_buffers'"
        )
    if has_primary_cfg:
        ng_cfg = payload["ngram_config"]
    elif (not is_v73_schema) and has_comp_cfg:
        assert companion_payload is not None
        ng_cfg = companion_payload["ngram_config"]
    else:
        raise RuntimeError(
            "Damaged or incomplete checkpoint: 'ngram_buffers' is present without 'ngram_config' "
            "(for frozen healing_engine_v70 checkpoints, supply --resume-transport-ckpt carrying 'ngram_config')"
        )
    if not isinstance(ng_cfg, dict):
        raise RuntimeError(f"Malformed checkpoint 'ngram_config': expected dict, got {type(ng_cfg).__name__}")
    if int(ng_cfg.get("hidden_size", -1)) != int(expected_hidden_size):
        raise RuntimeError(
            f"Checkpoint ngram_config.hidden_size ({ng_cfg.get('hidden_size')}) != student hidden_size ({expected_hidden_size})"
        )
    he = _import_healing_engine()
    try:
        ng = he.LowRankHashedNGramResidual(
            hidden_size=int(ng_cfg["hidden_size"]),
            rank=int(ng_cfg["rank"]),
            num_buckets=int(ng_cfg["num_buckets"]),
            order=int(ng_cfg["order"]),
            shrinkage=float(ng_cfg["shrinkage"]),
            dropout=float(ng_cfg["dropout"]),
            max_scale=float(ng_cfg["max_scale"]),
            vocab_chunk_size=int(ng_cfg.get("vocab_chunk_size", 16384)),
            device=device,
        )
        ng.restore_from_cpu(payload["ngram_buffers"])
    except Exception as exc:
        raise RuntimeError(f"Failed to restore checkpoint N-gram residual: {exc}") from exc
    return ng, _to_jsonable(ng_cfg)


def load_student_checkpoint(
    path: Path | str,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    fallback_cfg: mb70.ChordV70Config | None = None,
    transport_ckpt_path: Path | str | None = None,
    attn_mode_override: str | None = None,
    window_size_override: int | None = None,
    page_size_override: int | None = None,
    sink_tokens_override: int | None = None,
    page_outliers_override: int | None = None,
    secant_rank_override: int | None = None,
    page_open_tol_override: float | None = None,
    return_ngram: bool = False,
) -> tuple[Any, ...]:
    """Load a saved `ChordV70Model` checkpoint (v7.3 `model_state_dict`, legacy pre-v7.3 `state_dict`,
    OR legacy `healing_engine_v70` `student_params` with optional companion `transport_ckpt_path`),
    strictly enforcing `weights_only=True`, `ChordV70Config.from_dict`, companion structural
    compatibility (`B9c`), floating-point weights and orthonormal `uq` (`B9c`), complete/exact-shape
    `(attn_num_q_heads,)` `>= FP32` finite calibration buffers (`B3`/`B9b`), FP64 precision
    preservation (`N6`), finite parameters, and tied-embedding alias integrity."""
    ckpt_path = Path(path).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Student checkpoint not found: {ckpt_path}")
    # Fail closed: NEVER retry torch.load without weights_only=True (N5)!
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise RuntimeError(f"Malformed student checkpoint at {ckpt_path}: expected dict, got {type(payload).__name__}")

    tr_payload: dict[str, Any] | None = None
    tr_path_str: str | None = None
    tr_cfg_obj: mb70.ChordV70Config | None = None
    if transport_ckpt_path is not None:
        tr_p = Path(transport_ckpt_path).resolve()
        if not tr_p.is_file():
            raise FileNotFoundError(f"Companion transport checkpoint not found: {tr_p}")
        loaded_tr = torch.load(tr_p, map_location="cpu", weights_only=True)
        if not isinstance(loaded_tr, dict):
            raise RuntimeError(f"Malformed companion transport checkpoint at {tr_p}: expected dict")
        tr_payload = loaded_tr
        tr_path_str = str(tr_p)
        if "student_config" in tr_payload and tr_payload["student_config"] is not None:
            if not isinstance(tr_payload["student_config"], dict):
                raise RuntimeError(f"Malformed companion transport checkpoint 'student_config' at {tr_p}: expected dict")
            try:
                tr_cfg_obj = mb70.ChordV70Config.from_dict(dict(tr_payload["student_config"]))
            except Exception as exc:
                raise RuntimeError(f"Invalid companion transport checkpoint 'student_config' at {tr_p}: {exc}") from exc

    primary_cfg_obj: mb70.ChordV70Config | None = None
    if "student_config" in payload and payload["student_config"] is not None:
        if not isinstance(payload["student_config"], dict):
            raise RuntimeError(f"Malformed checkpoint 'student_config' at {ckpt_path}: expected dict")
        try:
            primary_cfg_obj = mb70.ChordV70Config.from_dict(dict(payload["student_config"]))
        except Exception as exc:
            raise RuntimeError(f"Invalid checkpoint 'student_config' at {ckpt_path}: {exc}") from exc

    # B9c: Always validate companion structural compatibility BEFORE selecting any companion field!
    if primary_cfg_obj is not None and tr_cfg_obj is not None:
        _assert_compatible_student_configs(
            primary_cfg_obj,
            tr_cfg_obj,
            context=f"{ckpt_path.name} vs {Path(tr_path_str).name if tr_path_str else 'companion'}",
            exc_cls=RuntimeError,
        )

    if primary_cfg_obj is not None:
        cfg_dict = primary_cfg_obj.to_dict()
    elif tr_cfg_obj is not None:
        cfg_dict = tr_cfg_obj.to_dict()
    elif fallback_cfg is not None:
        cfg_dict = fallback_cfg.to_dict()
    else:
        raise RuntimeError(
            f"Checkpoint {ckpt_path} does not contain 'student_config' and no companion transport checkpoint "
            f"or fallback_cfg was provided"
        )

    if attn_mode_override is not None:
        cfg_dict["attn_mode"] = str(attn_mode_override)
    if window_size_override is not None:
        cfg_dict["window_size"] = int(window_size_override)
    if page_size_override is not None:
        cfg_dict["page_size"] = int(page_size_override)
    if sink_tokens_override is not None:
        cfg_dict["sink_tokens"] = int(sink_tokens_override)
    if page_outliers_override is not None:
        cfg_dict["page_outliers"] = int(page_outliers_override)
    if secant_rank_override is not None:
        cfg_dict["secant_rank"] = int(secant_rank_override)
    if page_open_tol_override is not None:
        cfg_dict["page_open_tol"] = float(page_open_tol_override)

    cfg = mb70.ChordV70Config.from_dict(cfg_dict)
    # N6: Cast destination model to requested `dtype` BEFORE loading so `dtype=torch.float64`
    # preserves full FP64 parameter and calibration buffer precision (zero FP32 rounding!).
    student = mb70.ChordV70Model(cfg).to(dtype=dtype)
    exp_cal_shape = (int(cfg.attn_num_q_heads),)
    expected_cal_keys = {
        f"macro_blocks.{m_i}.attn.mixer.{cal_n}"
        for m_i in range(int(cfg.n_macro_blocks))
        for cal_n in ("grouped_page_beta", "grouped_page_bias")
    }
    schema_v = str(payload.get("schema_version", ""))
    is_v73_schema = schema_v.startswith("chord_v73_")

    # B9: Apply modern v7.3 schema, state_dict, and calibration-keyset validation to the companion
    # transport checkpoint BEFORE extracting ANY field from it (preventing silent default_reset!).
    tr_sd: dict[str, Any] | None = None
    tr_cal_present: set[str] = set()
    if tr_payload is not None:
        tr_schema_v = str(tr_payload.get("schema_version", ""))
        tr_is_v73_schema = tr_schema_v.startswith("chord_v73_")
        if tr_is_v73_schema and tr_cfg_obj is None:
            raise RuntimeError(
                f"Damaged modern v7.3 companion transport checkpoint {tr_path_str} ({tr_schema_v!r}) "
                f"missing required 'student_config'"
            )
        tr_sd_key = (
            "model_state_dict"
            if "model_state_dict" in tr_payload
            else ("state_dict" if "state_dict" in tr_payload else None)
        )
        if tr_is_v73_schema and tr_sd_key is None:
            raise RuntimeError(
                f"Damaged modern v7.3 companion transport checkpoint {tr_path_str} ({tr_schema_v!r}) "
                f"missing required 'model_state_dict'/'state_dict'"
            )
        if tr_sd_key is not None:
            cand_tr_sd = tr_payload[tr_sd_key]
            if not isinstance(cand_tr_sd, dict):
                raise RuntimeError(f"Companion transport checkpoint key {tr_sd_key!r} must be dict")
            tr_sd = cand_tr_sd
            for pname, p in student.named_parameters():
                tr_v = tr_sd.get(pname)
                if (
                    (not isinstance(tr_v, torch.Tensor))
                    or (not tr_v.is_floating_point())
                    or tuple(tr_v.shape) != tuple(p.shape)
                ):
                    raise RuntimeError(
                        f"Companion transport checkpoint parameter {pname!r} incompatible with student "
                        f"(dtype={getattr(tr_v, 'dtype', None)}, shape={getattr(tr_v, 'shape', None)} vs {tuple(p.shape)})"
                    )
            tr_cal_present = expected_cal_keys & set(tr_sd.keys())
            tr_cal_missing = sorted(expected_cal_keys - tr_cal_present)
            if tr_is_v73_schema and tr_cal_missing:
                raise RuntimeError(
                    f"Damaged modern v7.3 companion transport checkpoint {tr_path_str} ({tr_schema_v!r}) "
                    f"missing required grouped_paged calibration buffers: {tr_cal_missing[:6]}"
                )
            if (not tr_is_v73_schema) and (0 < len(tr_cal_present) < len(expected_cal_keys)):
                raise RuntimeError(
                    f"Damaged companion transport checkpoint {tr_path_str} has partial grouped_paged "
                    f"calibration buffers ({len(tr_cal_present)}/{len(expected_cal_keys)}; missing {tr_cal_missing[:6]})"
                )
            for k_c in sorted(tr_cal_present):
                v_c = tr_sd[k_c]
                if (
                    (not isinstance(v_c, torch.Tensor))
                    or (not v_c.is_floating_point())
                    or v_c.element_size() < 4
                    or tuple(v_c.shape) != exp_cal_shape
                    or (not bool(torch.isfinite(v_c.detach()).all().item()))
                ):
                    raise RuntimeError(
                        f"Companion calibration buffer {k_c!r} must be finite >= FP32 tensor with shape {exp_cal_shape}"
                    )

    sd_key = "model_state_dict" if "model_state_dict" in payload else ("state_dict" if "state_dict" in payload else None)
    # B3b: Modern v7.3 schemas MUST contain a full state_dict (never slip into legacy student_params fallback!).
    if is_v73_schema and sd_key is None:
        raise RuntimeError(
            f"Damaged modern v7.3 checkpoint {ckpt_path} ({schema_v!r}) missing required 'model_state_dict'/'state_dict'"
        )
    calib_source = "checkpoint_state_dict"
    if sd_key is not None:
        raw_sd = payload[sd_key]
        if not isinstance(raw_sd, dict):
            raise RuntimeError(f"Checkpoint {ckpt_path} key {sd_key!r} must be dict, got {type(raw_sd).__name__}")
        # B3: Enforce complete calibration buffer keyset on v7.3 checkpoints, reject partial sets everywhere,
        # and validate exact shape (attn_num_q_heads,), >= FP32 floating dtype, and finiteness!
        present_cal_keys = expected_cal_keys & set(raw_sd.keys())
        missing_cal_keys = sorted(expected_cal_keys - present_cal_keys)
        if is_v73_schema and missing_cal_keys:
            raise RuntimeError(
                f"Damaged v7.3 checkpoint {ckpt_path} ({schema_v!r}) missing required grouped_paged "
                f"calibration buffers: {missing_cal_keys[:6]}"
            )
        if (not is_v73_schema) and (0 < len(present_cal_keys) < len(expected_cal_keys)):
            raise RuntimeError(
                f"Damaged checkpoint {ckpt_path} has partial grouped_paged calibration buffers "
                f"({len(present_cal_keys)}/{len(expected_cal_keys)}; missing {missing_cal_keys[:6]})"
            )
        for k_sd in sorted(present_cal_keys):
            v_sd = raw_sd[k_sd]
            if (
                (not isinstance(v_sd, torch.Tensor))
                or (not v_sd.is_floating_point())
                or v_sd.element_size() < 4
                or tuple(v_sd.shape) != exp_cal_shape
            ):
                raise RuntimeError(
                    f"Checkpoint {ckpt_path} calibration buffer {k_sd!r} must be >= FP32 tensor with "
                    f"shape {exp_cal_shape}, got {type(v_sd).__name__} / {getattr(v_sd, 'dtype', None)} / {getattr(v_sd, 'shape', None)}"
                )
            if not bool(torch.isfinite(v_sd.detach()).all().item()):
                raise RuntimeError(f"Checkpoint {ckpt_path} calibration buffer {k_sd!r} contains NaN/Inf")
        if not present_cal_keys:
            calib_source = "default_reset"
        # B9c: Require floating-point tensors for EVERY model parameter (reject integer embeddings/weights)!
        for pname, p in student.named_parameters():
            v_p = raw_sd.get(pname)
            if (not isinstance(v_p, torch.Tensor)) or (not v_p.is_floating_point()):
                raise RuntimeError(
                    f"Checkpoint {ckpt_path} parameter {pname!r} must be a floating-point tensor, "
                    f"got {type(v_p).__name__} / {getattr(v_p, 'dtype', None)}"
                )
            if tuple(v_p.shape) != tuple(p.shape):
                raise RuntimeError(
                    f"Checkpoint {ckpt_path} parameter {pname!r} shape mismatch: {tuple(v_p.shape)} vs {tuple(p.shape)}"
                )
        # N6: Reject diverged tied embeddings before load!
        if bool(cfg.tie_word_embeddings) and ("embed_tokens.weight" in raw_sd) and ("lm_head.weight" in raw_sd):
            emb_w = raw_sd["embed_tokens.weight"]
            lm_w = raw_sd["lm_head.weight"]
            if (not isinstance(emb_w, torch.Tensor)) or (not isinstance(lm_w, torch.Tensor)) or (not bool(torch.equal(emb_w, lm_w))):
                raise RuntimeError(
                    f"Checkpoint {ckpt_path} has tie_word_embeddings=True but diverged embed_tokens.weight vs lm_head.weight"
                )
        student.load_state_dict(raw_sd, strict=True)
        ckpt_format = sd_key
    elif (not is_v73_schema) and ("student_params" in payload) and isinstance(payload["student_params"], dict):
        # Legacy healing_engine_v70.py checkpoint saving unique parameters only; restore floating-point
        # params strictly and inherit verified companion grouped_paged calibration buffers when present (B9b)!
        p_map = payload["student_params"]
        named_p = dict(student.named_parameters())
        seen_ids: set[int] = set()
        expected_names: list[str] = []
        for pname, p in named_p.items():
            if id(p) not in seen_ids:
                seen_ids.add(id(p))
                expected_names.append(pname)
        missing_p = [n for n in expected_names if n not in p_map]
        if missing_p:
            raise RuntimeError(f"Legacy student_params checkpoint missing parameters: {missing_p[:8]}")
        extra_p = sorted(set(p_map.keys()) - set(expected_names))
        if extra_p:
            raise RuntimeError(f"Legacy student_params checkpoint contains unexpected parameters: {extra_p[:8]}")
        with torch.no_grad():
            for pname in expected_names:
                p = named_p[pname]
                src = p_map[pname]
                if (
                    (not isinstance(src, torch.Tensor))
                    or (not src.is_floating_point())
                    or tuple(src.shape) != tuple(p.shape)
                ):
                    raise RuntimeError(
                        f"Invalid parameter {pname!r} in legacy checkpoint: expected floating tensor of shape "
                        f"{tuple(p.shape)}, got {type(src).__name__}/{getattr(src, 'dtype', None)}/{getattr(src, 'shape', None)}"
                    )
                _checked_copy_(p, src.to(device=p.device, dtype=p.dtype), f"resume.{pname}")
            # B9b: Inherit complete, pre-validated >= FP32 calibration buffers from companion when available;
            # default_reset is reachable ONLY for genuine legacy companions/checkpoints without calibration!
            if tr_sd is not None and tr_cal_present:
                for m_i, blk in enumerate(student.macro_blocks):
                    for cal_n in ("grouped_page_beta", "grouped_page_bias"):
                        k_c = f"macro_blocks.{m_i}.attn.mixer.{cal_n}"
                        v_c = tr_sd[k_c]
                        dst_b = getattr(blk.attn.mixer, cal_n)
                        _checked_copy_(dst_b, v_c.detach().to(device=dst_b.device, dtype=dst_b.dtype), f"companion.{k_c}")
                calib_source = "companion_transport_checkpoint"
            else:
                for blk in student.macro_blocks:
                    blk.attn.mixer.grouped_page_beta.fill_(1.0)
                    blk.attn.mixer.grouped_page_bias.zero_()
                calib_source = "default_reset"
        ckpt_format = "student_params_legacy"
    else:
        raise RuntimeError(
            f"Unsupported checkpoint format at {ckpt_path}: expected 'model_state_dict', 'state_dict', or 'student_params'"
        )

    student = student.to(device=device)
    student.eval()
    if not _all_params_finite(student):
        raise RuntimeError(f"Restored student checkpoint {ckpt_path} contains non-finite parameters")
    if bool(cfg.tie_word_embeddings) and (
        (student.lm_head.weight is not student.embed_tokens.weight)
        or (not bool(torch.equal(student.lm_head.weight.detach(), student.embed_tokens.weight.detach())))
    ):
        raise RuntimeError(f"Restored student checkpoint {ckpt_path} violated tie_word_embeddings alias invariant")
    calib_stats = _extract_grouped_paged_calib_stats(student)
    if (not calib_stats["all_shape_ok"]) or (not calib_stats["all_ge_fp32"]) or (not calib_stats["all_finite"]):
        raise RuntimeError(f"Restored student checkpoint failed shape / >= FP32 / finiteness calibration guard: {calib_stats}")

    # B9c: Strictly validate floating-point dtype, 2D shape, finiteness, AND column orthonormality on `uq`!
    if ("uq" in payload) and (payload["uq"] is not None):
        uq_src: Any = payload["uq"]
        uq_lbl = f"{ckpt_path.name}.uq"
    elif tr_payload is not None and ("uq" in tr_payload) and (tr_payload["uq"] is not None):
        uq_src = tr_payload["uq"]
        uq_lbl = f"{Path(tr_path_str).name}.uq" if tr_path_str else "companion.uq"
    else:
        uq_src = None
        uq_lbl = "uq"
    uq_out: torch.Tensor | None = None
    if uq_src is not None:
        if (not isinstance(uq_src, torch.Tensor)) or (not uq_src.is_floating_point()):
            raise RuntimeError(
                f"Invalid {uq_lbl}: expected floating-point 2D tensor, got {type(uq_src).__name__}/{getattr(uq_src, 'dtype', None)}"
            )
        if uq_src.ndim != 2 or int(uq_src.shape[1]) != int(cfg.hidden_size) or int(uq_src.shape[0]) < int(cfg.hidden_size):
            raise RuntimeError(
                f"Invalid {uq_lbl} shape {tuple(uq_src.shape)}: expected (d_T >= {int(cfg.hidden_size)}, {int(cfg.hidden_size)})"
            )
        uq_out = uq_src.detach().to(device=device, dtype=torch.float64)
        try:
            tr70._validate_orthonormal_frame(uq_out, (int(uq_out.shape[0]), int(cfg.hidden_size)), uq_lbl)
        except Exception as exc:
            raise RuntimeError(f"Invalid {uq_lbl} orthonormal frame: {exc}") from exc

    if ("lam_width" in payload) and (payload["lam_width"] is not None):
        lam_raw: Any = payload["lam_width"]
    elif tr_payload is not None and ("lam_width" in tr_payload) and (tr_payload["lam_width"] is not None):
        lam_raw = tr_payload["lam_width"]
    else:
        lam_raw = None
    lam_out: float | None = None
    if lam_raw is not None:
        if isinstance(lam_raw, bool):
            raise RuntimeError(f"Invalid bool lam_width in checkpoint {ckpt_path}: {lam_raw!r}")
        lam_out = float(lam_raw)
        if (not math.isfinite(lam_out)) or lam_out <= 0.0:
            raise RuntimeError(f"Invalid lam_width in checkpoint {ckpt_path}: {lam_out!r}")

    restored_ngram, resolved_ngram_cfg = _restore_ngram_residual_from_payload(
        payload,
        expected_hidden_size=int(cfg.hidden_size),
        device=device,
        companion_payload=tr_payload,
        is_v73_schema=is_v73_schema,
    )
    meta_out: dict[str, Any] = {
        "checkpoint_path": str(ckpt_path),
        "companion_transport_checkpoint_path": tr_path_str,
        "checkpoint_format": ckpt_format,
        "schema_version": str(payload.get("schema_version", "unknown")),
        "grouped_paged_calib_source": calib_source,
        "grouped_paged_calib_stats": calib_stats,
        "ngram_residual_included": bool(restored_ngram is not None),
        "ngram_config": resolved_ngram_cfg,
    }
    if return_ngram:
        return student, uq_out, lam_out, meta_out, restored_ngram
    return student, uq_out, lam_out, meta_out


def _resolve_attn_eval_path(
    attn_mode: str,
    *,
    src_dtype: torch.dtype,
    page_open_tol: float | None = None,
    certified_attn_trace: bool = False,
) -> tuple[str, str]:
    """Resolve `(eval_path, retrieval_accum_dtype)` from the exact Track B dispatch rules
    in `chord_v70_macroblock.py` (`_compute_grouped_paged`, `_compute_paged_secant`,
    `_compute_anchor_exact`, and `exact` forward) so reported labels match actual arithmetic."""
    mode = str(attn_mode)
    is_f64 = src_dtype == torch.float64
    if mode == "grouped_paged":
        if (not certified_attn_trace) and (not is_f64):
            return "deployed_fast_fp32", "float32"
        return ("certified_fp64_trace" if certified_attn_trace else "deployed_fp64"), "float64"
    if mode == "paged_secant":
        if (not certified_attn_trace) and (page_open_tol is None) and (not is_f64):
            return "deployed_fast_fp32", "float32"
        if certified_attn_trace:
            return "certified_fp64_trace", "float64"
        return ("deployed_fp64_tol" if page_open_tol is not None else "deployed_fp64"), "float64"
    if mode == "anchor_exact":
        if is_f64:
            return ("anchor_exact_fp64_trace" if certified_attn_trace else "anchor_exact_fp64"), "float64"
        return ("anchor_exact_fp32_trace" if certified_attn_trace else "anchor_exact_fp32"), "float32"
    if mode == "exact":
        if is_f64:
            return ("exact_fp64_trace" if certified_attn_trace else "exact_fp64"), "float64"
        return ("exact_fp32_trace" if certified_attn_trace else "exact_fp32"), "float32"
    return ("certified_trace" if certified_attn_trace else "deployed"), ("float64" if is_f64 else "float32")


@torch.no_grad()
def certify_transport_v70_streamed(
    teacher: mb70.QwenHybridTeacher,
    student: mb70.ChordV70Model,
    probe_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    uq: torch.Tensor,
    lam_width: float,
    *,
    attn_mode: str | None = None,
    vocab_row_chunk: int = 1024,
    osc_token_strip: int = 2,
) -> tr70.MasterTransportCertificate:
    """Memory-bounded vocab-row- and token-strip-streamed implementation of `tr70.certify_transport_v70`
    executing 100% on `work_dev = s_device` (CUDA GPU when available, `#666`/`#674`; `~100 MiB` peak
    additional working memory at `V = 248,320`, `vocab_row_chunk=1024`, `osc_token_strip=2` vs
    `16–21 GiB` for unstreamed `tr70.certify_transport_v70`, ZERO `S_states` retention, B1.3/B1.4/B9!).

    Mirrors `tr70.certify_transport_v70` verbatim on:
      - Shared projection normal-envelope predicate & bounds (`tr70._outside_safe_normal_envelope`
        and `tr70._scalar_is_ieee_subnormal_or_nonfinite`) propagated through all embedding,
        macro-block, local-output, and LM-head gates,
      - Higham FP64 projection/subtraction/cast enclosures (`_project_with_fp64_enclosure`),
      - Chunked bit-view IEEE subnormal/nonfinite checks on embeddings, macro-block intermediates,
        projected inputs, local outputs, and raw LM-head tensors,
      - `local_diag_ok` finiteness gate and conditional `discharged_obligations` /
        `unverified_obligations` population,
      - Exact vocab-row-streamed LM-head FP + operand-conversion enclosures
        (`tr70._lm_head_fp_enclosure`), zero-tolerance single & pairwise margin checks,
      - Token-strip-streamed `tr70.eval_logit_oscillation_certs` aggregation without ever
        concatenating full `[N_tok, V]` FP64 logit matrices (numerically equivalent to unstreamed
        oscillation summaries within FP64 reduction rounding `~1e-15`, with identical bounds &
        acceptance decisions),
      - Strict retrieval validation (`tr70._validate_retrieval_cert_dict`) on BOTH end-to-end
        and independent local macro-block executions.
    """
    if tr70._scalar_is_ieee_subnormal_or_nonfinite(lam_width):
        raise ValueError(
            f"lam_width must be a finite normal positive scalar (no IEEE subnormals/Inf/NaN), got {lam_width!r}"
        )
    lam_f = tr70._validate_finite_scalar(lam_width, "lam_width", min_val=0.0, strict_min=True)
    if bool(student.cfg.use_reversible_rails):
        raise ValueError("certify_transport_v70_streamed does not support use_reversible_rails=True")
    t_device = next(teacher.parameters()).device
    s_device = next(student.parameters()).device
    work_dev = s_device
    s_dtype = next(student.parameters()).dtype
    was_t_train = teacher.training
    was_s_train = student.training
    teacher.eval()
    student.eval()

    t_cfg = teacher.cfg
    s_cfg = student.cfg
    d_t = int(t_cfg.hidden_size)
    d_s = int(s_cfg.hidden_size)
    n_macros = int(s_cfg.n_macro_blocks)
    if int(t_cfg.n_macro_blocks) != n_macros:
        raise ValueError(f"Macro-block count mismatch: teacher={t_cfg.n_macro_blocks} vs student={n_macros}")
    v_size = int(student.lm_head.weight.shape[0])
    if int(teacher.lm_head.weight.shape[0]) != v_size:
        raise ValueError(f"LM head vocab mismatch: teacher={teacher.lm_head.weight.shape[0]} vs student={v_size}")
    if int(teacher.lm_head.weight.shape[1]) != d_t or int(student.lm_head.weight.shape[1]) != d_s:
        raise ValueError(
            f"LM head hidden mismatch: teacher={tuple(teacher.lm_head.weight.shape)} vs student={tuple(student.lm_head.weight.shape)}"
        )

    env_lo = float(tr70.CERT_PROJ_ENVELOPE_LO)
    env_hi = float(tr70.CERT_PROJ_ENVELOPE_HI)
    uq_raw_dev = uq.detach().to(device=work_dev)
    uq64 = tr70._to_f64(uq_raw_dev)
    if uq64.ndim != 2 or tuple(uq64.shape) != (d_t, d_s):
        raise ValueError(f"uq must have shape ({d_t}, {d_s}), got {tuple(uq64.shape)}")
    tr70._validate_finite(uq64, "uq")
    uq_env_bad = bool(tr70._cert_projection_envelope_invalid(uq_raw_dev, uq64, lam_f))
    del uq_raw_dev

    eff_fin_t = (
        mb70._resolve_norm_gain(teacher.final_norm.weight.detach(), teacher.final_norm.unit_offset).to(
            device=work_dev, dtype=torch.float64
        )
        if teacher.final_norm.weight is not None
        else torch.ones(d_t, dtype=torch.float64, device=work_dev)
    )
    tr70._validate_finite(eff_fin_t, "teacher.final_norm.effective_gain")

    # Chunked upfront finiteness + raw IEEE bit-view checks on LM-head weights/biases (bounded O(chunk) memory, B1.4!)
    chunk_sz = max(1, int(vocab_row_chunk))
    w_t_param = teacher.lm_head.weight.detach()
    w_s_param = student.lm_head.weight.detach()
    b_t_param = None if teacher.lm_head.bias is None else teacher.lm_head.bias.detach()
    b_s_param = None if student.lm_head.bias is None else student.lm_head.bias.detach()

    # Single batched host sync across ALL chunked LM-head finiteness & raw IEEE bit-view checks (`B1.4`, `#679`: 972 -> 1 sync!)
    w_s_fin_t, w_s_sub_t = _chunked_finite_and_subnormal_check_tensors(w_s_param, row_chunk=chunk_sz)
    w_t_fin_t, w_t_sub_t = _chunked_finite_and_subnormal_check_tensors(w_t_param, row_chunk=chunk_sz)
    check_flags = [
        w_s_fin_t.to(device=work_dev),
        w_s_sub_t.to(device=work_dev),
        w_t_fin_t.to(device=work_dev),
        w_t_sub_t.to(device=work_dev),
    ]
    if b_s_param is not None:
        b_s_fin_t, b_s_sub_t = _chunked_finite_and_subnormal_check_tensors(b_s_param, row_chunk=chunk_sz)
        check_flags.extend([b_s_fin_t.to(device=work_dev), b_s_sub_t.to(device=work_dev)])
    if b_t_param is not None:
        b_t_fin_t, b_t_sub_t = _chunked_finite_and_subnormal_check_tensors(b_t_param, row_chunk=chunk_sz)
        check_flags.extend([b_t_fin_t.to(device=work_dev), b_t_sub_t.to(device=work_dev)])
    flags_host = torch.stack(check_flags).tolist()
    w_s_fin, w_s_sub, w_t_fin, w_t_sub = bool(flags_host[0]), bool(flags_host[1]), bool(flags_host[2]), bool(flags_host[3])
    flag_cursor = 4
    b_s_fin, b_s_sub = True, False
    if b_s_param is not None:
        b_s_fin, b_s_sub = bool(flags_host[flag_cursor]), bool(flags_host[flag_cursor + 1])
        flag_cursor += 2
    b_t_fin, b_t_sub = True, False
    if b_t_param is not None:
        b_t_fin, b_t_sub = bool(flags_host[flag_cursor]), bool(flags_host[flag_cursor + 1])
    if not w_s_fin:
        raise ValueError("student.lm_head.weight contains non-finite values")
    if not w_t_fin:
        raise ValueError("teacher.lm_head.weight contains non-finite values")
    if not b_s_fin:
        raise ValueError("student.lm_head.bias contains non-finite values")
    if not b_t_fin:
        raise ValueError("teacher.lm_head.bias contains non-finite values")

    scale_in = math.sqrt(float(d_t) / float(d_s))
    u64 = tr70._dtype_unit_roundoff(torch.float64)
    tiny64 = tr70._dtype_tiny(torch.float64)
    g_decomp_f64 = tr70._gamma_dtype(2 * d_t + 2 * d_s + 16, torch.float64)
    g_proj_dt = tr70._gamma_dtype(d_t + 2, torch.float64)
    g_ds_norm = tr70._gamma_dtype(d_s + 4, torch.float64)
    abs_uq64 = uq64.abs()
    eff_mode = str(attn_mode) if attn_mode is not None else str(s_cfg.attn_mode)

    def _project_with_fp64_enclosure(h_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `lam * (h @ UQ)` plus Higham FP64 projection & scaling error norm per token on `work_dev` (B1.3!)."""
        proj = lam_f * (h_2d @ uq64)
        if uq_env_bad or tr70._outside_safe_normal_envelope(h_2d, lo=env_lo, hi=env_hi):
            return proj, torch.full((h_2d.shape[0],), float("inf"), dtype=torch.float64, device=work_dev)
        abs_raw = h_2d.abs() @ abs_uq64
        abs_scaled = abs_raw * lam_f
        underflowed = (abs_raw > 0.0) & (abs_scaled == 0.0)
        err_comp = torch.where(
            underflowed,
            torch.full_like(abs_scaled, float("inf")),
            g_proj_dt * abs_scaled + float(d_t + 2) * tiny64,
        )
        eta_proj = tr70._safe_vec_norm(err_comp, dim=1)
        return proj, eta_proj

    # Precompute FP64 o_proj operator norms BEFORE contraction (stays on `work_dev`)
    n_q_h = int(s_cfg.attn_num_q_heads)
    attn_o_proj_norms: list[float] = []
    for m_idx in range(n_macros):
        o_dense = tr70._clos3_installed_dense_f64(student.macro_blocks[m_idx].attn.mixer.o_proj)
        if o_dense.device != work_dev:
            o_dense = o_dense.to(device=work_dev)
        attn_o_proj_norms.append(tr70._op_norm(o_dense))
        del o_dense

    # Propagate FULL `uq`/`lam_width` envelope failure + chunked raw LM-head subnormal flags (TR 8245, B1.3/B1.4!)
    raw_weights_bad = bool(uq_env_bad or w_t_sub or w_s_sub or b_t_sub or b_s_sub)

    e0_max = 0.0
    macro_local_b_max = [0.0 for _ in range(n_macros)]
    macro_cast_err_max = [0.0 for _ in range(n_macros)]
    macro_obs_err_max = [0.0 for _ in range(n_macros)]
    macro_ret_eps_r = [0.0 for _ in range(n_macros)]
    macro_ret_out_bounds = [0.0 for _ in range(n_macros)]
    macro_gp_closed_max: list[float | None] = [0.0 for _ in range(n_macros)]
    macro_gp_ratio_max: list[float | None] = [None for _ in range(n_macros)]
    gp_ratio_fin_total = 0
    gp_ratio_elem_total = 0
    gp_total_remote_pages = 0
    actual_h_depth_err_max = 0.0
    actual_h_norm_err_max = 0.0
    eps_r_max = 0.0
    retrieval_all_certified = True
    eps_logit_max = 0.0

    # Streaming exact oscillation-certificate accumulators (B1.4: zero `[N_tok, V]` FP64 concat!)
    osc_max_keys = (
        "oscillation_D_max",
        "logit_linf_max",
        "ce_diff_max",
        "tv_l1_max",
        "tv_bound_osc_max",
        "kl_T_to_S_max",
        "kl_S_to_T_max",
        "kl_bound_max",
    )
    osc_mean_keys = (
        "oscillation_D_mean",
        "logit_linf_mean",
        "ce_diff_target_mean",
        "tv_l1_mean",
        "kl_T_to_S_mean",
        "kl_S_to_T_mean",
    )
    osc_max_acc: dict[str, float] = {k: 0.0 for k in osc_max_keys}
    osc_weighted_sum: dict[str, float] = {k: 0.0 for k in osc_mean_keys}
    osc_strip_rmses: list[tuple[int, float]] = []
    osc_tokens_acc = 0
    osc_violations_acc = 0

    n_tok_total = 0
    n_top1_match = 0
    n_top1_cert = 0
    single_violations_total = 0
    pair_violations_total = 0
    top1_violations_total = 0
    retrieval_violations_total = 0
    total_violations = 0
    any_nonfinite_logits = False
    strip_sz = max(1, int(osc_token_strip))

    try:
        for input_ids, doc_ids in probe_batches:
            bsz, seqlen = int(input_ids.shape[0]), int(input_ids.shape[1])
            if bsz * seqlen == 0:
                continue
            t_in = input_ids.to(device=t_device)
            t_doc = doc_ids.to(device=t_device)
            s_in = input_ids.to(device=s_device)
            s_doc = doc_ids.to(device=s_device)

            # ZERO-S_states teacher forward collecting macro_ins/outs, final norms, logits
            t_logits, t_macro_outs, t_h_embed, t_h_pre, t_h_post = _forward_logits_and_macro_outs(
                teacher, t_in, doc_ids=t_doc, need_macro_outs=True
            )
            t_macro_ins = [t_h_embed] + t_macro_outs[:-1]

            s_info = _forward_student_for_cert_zero_s_states(student, s_in, doc_ids=s_doc, attn_mode=eff_mode)

            # Embedding intertwining defect e_0 with Higham FP64 projection + envelope checks on `work_dev` (B1.3!)
            with tr70._no_autocast_ctx():
                emb_sub_bad = (
                    uq_env_bad
                    or tr70._has_ieee_subnormal_or_nonfinite(t_h_embed)
                    or tr70._has_ieee_subnormal_or_nonfinite(s_info["h_embed"])
                )
                ht0 = tr70._to_f64(t_h_embed).to(device=work_dev).reshape(-1, d_t)
                hs0 = tr70._to_f64(s_info["h_embed"]).to(device=work_dev).reshape(-1, d_s)
                if (
                    emb_sub_bad
                    or tr70._outside_safe_normal_envelope(ht0, lo=env_lo, hi=env_hi)
                    or tr70._outside_safe_normal_envelope(hs0, lo=env_lo, hi=env_hi)
                    or (not math.isfinite(g_proj_dt))
                    or (not math.isfinite(g_ds_norm))
                ):
                    e0_vec = torch.full((ht0.shape[0],), float("inf"), dtype=torch.float64, device=work_dev)
                else:
                    ht0_proj, eta_proj_0 = _project_with_fp64_enclosure(ht0)
                    raw_e0 = tr70._safe_vec_norm(hs0 - ht0_proj, dim=1)
                    sub_e0 = u64 * tr70._safe_vec_norm(hs0.abs() + ht0_proj.abs(), dim=1)
                    e0_vec = (raw_e0 + eta_proj_0 + sub_e0) * (1.0 + g_ds_norm) + float(d_s + 4) * tiny64
                e0_max = tr70._nan_safe_max(e0_max, float(e0_vec.max().item()))

            e_last = e0_vec
            grid_shape = (bsz, seqlen, n_q_h)
            for m_idx in range(n_macros):
                ht_in_m = t_macro_ins[m_idx]
                ht_out_m = t_macro_outs[m_idx]
                hs_out_m = s_info["macro_records"][m_idx]["h_out"]
                with tr70._no_autocast_ctx():
                    ht_in_64 = tr70._to_f64(ht_in_m).to(device=work_dev)
                    ht_out_2d = tr70._to_f64(ht_out_m).to(device=work_dev).reshape(-1, d_t)
                    hs_out_2d = tr70._to_f64(hs_out_m).to(device=work_dev).reshape(-1, d_s)
                    tr_sub_bad = (
                        uq_env_bad
                        or tr70._has_ieee_subnormal_or_nonfinite(ht_in_m)
                        or tr70._has_ieee_subnormal_or_nonfinite(ht_out_m)
                        or tr70._has_ieee_subnormal_or_nonfinite(hs_out_m)
                        or tr70._outside_safe_normal_envelope(ht_in_64, lo=env_lo, hi=env_hi)
                        or tr70._outside_safe_normal_envelope(ht_out_2d, lo=env_lo, hi=env_hi)
                        or tr70._outside_safe_normal_envelope(hs_out_2d, lo=env_lo, hi=env_hi)
                        or (not math.isfinite(g_proj_dt))
                        or (not math.isfinite(g_ds_norm))
                    )
                    target_out, eta_proj_out = _project_with_fp64_enclosure(ht_out_2d)

                    if tr_sub_bad:
                        e_next = torch.full((ht_out_2d.shape[0],), float("inf"), dtype=torch.float64, device=work_dev)
                    else:
                        raw_e_next = tr70._safe_vec_norm(hs_out_2d - target_out, dim=1)
                        sub_e_next = u64 * tr70._safe_vec_norm(hs_out_2d.abs() + target_out.abs(), dim=1)
                        e_next = (raw_e_next + eta_proj_out + sub_e_next) * (1.0 + g_ds_norm) + float(d_s + 4) * tiny64
                    macro_obs_err_max[m_idx] = tr70._nan_safe_max(macro_obs_err_max[m_idx], float(e_next.max().item()))
                    e_last = e_next

                    # FP64 projected teacher input + Higham projection AND cast perturbation norm on `work_dev` (B1.3!)
                    ht_in_proj_2d, eta_proj_in = _project_with_fp64_enclosure(ht_in_64.reshape(-1, d_t))
                    ht_in_proj_64 = ht_in_proj_2d.reshape(*ht_in_64.shape[:-1], d_s)
                    ht_in_proj_s = ht_in_proj_64.to(device=s_device, dtype=s_dtype)
                    if tr_sub_bad or tr70._has_ieee_subnormal_or_nonfinite(ht_in_proj_s):
                        cast_err_vec = torch.full((ht_out_2d.shape[0],), float("inf"), dtype=torch.float64, device=work_dev)
                    else:
                        cast_diff = (tr70._to_f64(ht_in_proj_s).to(device=work_dev) - ht_in_proj_64).reshape(-1, d_s)
                        cast_err_vec = (tr70._safe_vec_norm(cast_diff, dim=1) + eta_proj_in) * (1.0 + g_ds_norm) + float(d_s + 4) * tiny64
                    macro_cast_err_max[m_idx] = tr70._nan_safe_max(
                        macro_cast_err_max[m_idx], float(cast_err_vec.max().item())
                    )

                # Independent local macro-block intertwining defect + local retrieval cert validation!
                blk_s = student.macro_blocks[m_idx]
                h_loc = ht_in_proj_s
                for d_layer in blk_s.deltas:
                    h_loc = d_layer(h_loc, doc_ids=s_doc, return_trace=False)
                hs_local_out, loc_a_tr = blk_s.attn(h_loc, doc_ids=s_doc, attn_mode=eff_mode, return_trace=True)
                loc_cert = loc_a_tr.get("cert", None) if isinstance(loc_a_tr, dict) else None
                del loc_a_tr
                with tr70._no_autocast_ctx():
                    hs_local_2d = tr70._to_f64(hs_local_out).to(device=work_dev).reshape(-1, d_s)
                    if (
                        tr_sub_bad
                        or tr70._has_ieee_subnormal_or_nonfinite(hs_local_out)
                        or tr70._outside_safe_normal_envelope(hs_local_2d, lo=env_lo, hi=env_hi)
                    ):
                        local_b_vec = torch.full((ht_out_2d.shape[0],), float("inf"), dtype=torch.float64, device=work_dev)
                    else:
                        raw_local_b = tr70._safe_vec_norm(hs_local_2d - target_out, dim=1)
                        sub_local_b = u64 * tr70._safe_vec_norm(hs_local_2d.abs() + target_out.abs(), dim=1)
                        local_b_vec = (raw_local_b + eta_proj_out + sub_local_b) * (1.0 + g_ds_norm) + float(d_s + 4) * tiny64
                    macro_local_b_max[m_idx] = tr70._nan_safe_max(macro_local_b_max[m_idx], float(local_b_vec.max().item()))

                # Strict retrieval cert validation on BOTH end-to-end AND local runs (verbatim `tr70` + grouped_paged dual cert!)
                ok_ord, eps_ord, gp_ord = _validate_pilot_retrieval_cert_dict(
                    s_info["macro_records"][m_idx]["attn_cert"],
                    expected_mode=eff_mode,
                    page_open_tol=s_cfg.page_open_tol,
                    expected_grid_shape=grid_shape,
                    expected_device=s_device,
                )
                ok_loc, eps_loc, gp_loc = _validate_pilot_retrieval_cert_dict(
                    loc_cert,
                    expected_mode=eff_mode,
                    page_open_tol=s_cfg.page_open_tol,
                    expected_grid_shape=grid_shape,
                    expected_device=s_device,
                )
                if eff_mode == "grouped_paged":
                    for gp_i, gp_d in enumerate((gp_ord, gp_loc)):
                        if isinstance(gp_d, dict):
                            cl_v = gp_d.get("eps_r_closed_pages_max")
                            rc_v = gp_d.get("eps_r_ratio_cert_max_finite")
                            if cl_v is None or macro_gp_closed_max[m_idx] is None:
                                macro_gp_closed_max[m_idx] = None
                            else:
                                macro_gp_closed_max[m_idx] = max(float(macro_gp_closed_max[m_idx]), float(cl_v))
                            if rc_v is not None:
                                cur_rc = macro_gp_ratio_max[m_idx]
                                macro_gp_ratio_max[m_idx] = float(rc_v) if cur_rc is None else max(float(cur_rc), float(rc_v))
                            gp_ratio_fin_total += int(gp_d.get("ratio_cert_finite_count", 0))
                            gp_ratio_elem_total += int(gp_d.get("ratio_cert_total_count", 0))
                            if gp_i == 0:
                                gp_total_remote_pages += int(gp_d.get("total_remote_pages", 0))
                        else:
                            macro_gp_closed_max[m_idx] = None
                eps_r_val = tr70._nan_safe_max(eps_ord, eps_loc) if (ok_ord and ok_loc) else float("inf")
                out_pert = (
                    attn_o_proj_norms[m_idx] * math.sqrt(float(n_q_h)) * eps_r_val
                    if (ok_ord and ok_loc and math.isfinite(eps_r_val) and math.isfinite(attn_o_proj_norms[m_idx]))
                    else float("inf")
                )
                if (not ok_ord) or (not ok_loc) or (not math.isfinite(eps_r_val)) or (not math.isfinite(out_pert)):
                    retrieval_all_certified = False
                    retrieval_violations_total += 1
                    total_violations += 1
                    eps_r_val = float("inf")
                    out_pert = float("inf")
                macro_ret_eps_r[m_idx] = tr70._nan_safe_max(macro_ret_eps_r[m_idx], eps_r_val)
                eps_r_max = tr70._nan_safe_max(eps_r_max, eps_r_val)
                macro_ret_out_bounds[m_idx] = tr70._nan_safe_max(macro_ret_out_bounds[m_idx], out_pert)

            actual_h_depth_err_max = tr70._nan_safe_max(actual_h_depth_err_max, float(e_last.max().item()))

            with tr70._no_autocast_ctx():
                zt_raw = t_logits
                zs_raw = s_info["logits"]
                t_dtype = zt_raw.dtype
                s_out_dtype = zs_raw.dtype
                zt_raw_2d = zt_raw.reshape(-1, v_size)
                zs_raw_2d = zs_raw.reshape(-1, v_size)
                n_tok_b = int(zt_raw_2d.shape[0])

                zt_fin, zt_sub = _chunked_finite_and_subnormal_check(zt_raw_2d, row_chunk=strip_sz)
                zs_fin, zs_sub = _chunked_finite_and_subnormal_check(zs_raw_2d, row_chunk=strip_sz)
                raw_bad = raw_weights_bad or zt_sub or zs_sub or any(
                    tr70._has_ieee_subnormal_or_nonfinite(rt)
                    for rt in (t_h_post, s_info["h_final_post_norm"])
                )
                ht_pre = tr70._to_f64(t_h_pre).to(device=work_dev).reshape(-1, d_t)
                ht_norm = tr70.rms_norm_exact(ht_pre, eps=float(t_cfg.rms_norm_eps))
                ht_post_actual = tr70._to_f64(t_h_post).to(device=work_dev).reshape(-1, d_t)
                hs_post_actual = tr70._to_f64(s_info["h_final_post_norm"]).to(device=work_dev).reshape(-1, d_s)

                batch_fin_dev = (
                    torch.isfinite(ht_pre).all()
                    & torch.isfinite(ht_norm).all()
                    & torch.isfinite(ht_post_actual).all()
                    & torch.isfinite(hs_post_actual).all()
                )
                batch_finite = bool(
                    (not raw_bad)
                    and zt_fin
                    and zs_fin
                    and math.isfinite(g_decomp_f64)
                    and bool(batch_fin_dev.item())
                )
                if not batch_finite:
                    any_nonfinite_logits = True
                    eps_logit_max = float("inf")
                    single_violations_total += n_tok_b
                    pair_violations_total += n_tok_b
                    total_violations += n_tok_b
                    n_tok_total += n_tok_b
                    del t_logits, t_macro_outs, t_macro_ins, t_h_embed, t_h_pre, t_h_post, s_info
                    continue

                # Stream exact oscillation certificates on `work_dev` in tiny `[osc_token_strip, V]` slices (`#666`/`#674`, B1.4!)
                for s0 in range(0, n_tok_b, strip_sz):
                    s1 = min(n_tok_b, s0 + strip_sz)
                    n_strip = s1 - s0
                    sc = tr70.eval_logit_oscillation_certs(
                        zt_raw_2d[s0:s1].to(device=work_dev),
                        zs_raw_2d[s0:s1].to(device=work_dev),
                    )
                    for mk in osc_max_keys:
                        osc_max_acc[mk] = tr70._nan_safe_max(osc_max_acc[mk], float(sc[mk]))
                    for mnk in osc_mean_keys:
                        osc_weighted_sum[mnk] += float(sc[mnk]) * float(n_strip)
                    osc_strip_rmses.append((n_strip, float(sc["logit_rmse"])))
                    osc_tokens_acc += n_strip
                    osc_violations_acc += int(sc["violations"])

                ht_post_ideal = ht_norm * eff_fin_t.unsqueeze(0)
                delta_t_post = ht_post_actual - ht_post_ideal
                ht_norm_in = (1.0 / scale_in) * (ht_norm @ uq64)
                ht_norm_perp = ht_norm - (ht_norm @ uq64) @ uq64.transpose(0, 1)

                err_h_norm = tr70._safe_vec_norm(hs_post_actual - ht_norm_in, dim=1)
                norm_ht_in = tr70._safe_vec_norm(ht_norm_in, dim=1)
                norm_ht_perp = tr70._safe_vec_norm(ht_norm_perp, dim=1)
                norm_delta_t_post = tr70._safe_vec_norm(delta_t_post, dim=1)

                # IEEE float-to-FP64 conversion is strictly order-preserving on finite tensors (stays on `work_dev`)
                v_stars = torch.argmax(zs_raw_2d, dim=1).to(device=work_dev)
                v_teachers = torch.argmax(zt_raw_2d, dim=1).to(device=work_dev)
                n_tok_total += n_tok_b
                n_top1_match_t = (v_stars == v_teachers).sum(dtype=torch.int64)

                # Exact top-1 anchor logits & rows on `work_dev` (`N_tok` scalars / rows -> negligible memory!)
                vs_idx = v_stars.to(dtype=torch.long)
                zs_vs = tr70._to_f64(
                    zs_raw_2d.gather(1, vs_idx.to(device=zs_raw_2d.device).unsqueeze(1)).squeeze(1)
                ).to(device=work_dev)
                zt_vs = tr70._to_f64(
                    zt_raw_2d.gather(1, vs_idx.to(device=zt_raw_2d.device).unsqueeze(1)).squeeze(1)
                ).to(device=work_dev)
                w_t_vs = tr70._to_f64(w_t_param[vs_idx.to(device=w_t_param.device)]).to(device=work_dev)
                w_s_vs = tr70._to_f64(w_s_param[vs_idx.to(device=w_s_param.device)]).to(device=work_dev)
                b_t_vs = (
                    tr70._to_f64(b_t_param[vs_idx.to(device=b_t_param.device)]).to(device=work_dev)
                    if b_t_param is not None
                    else torch.zeros(n_tok_b, dtype=torch.float64, device=work_dev)
                )
                b_s_vs = (
                    tr70._to_f64(b_s_param[vs_idx.to(device=b_s_param.device)]).to(device=work_dev)
                    if b_s_param is not None
                    else torch.zeros(n_tok_b, dtype=torch.float64, device=work_dev)
                )
                b_diff_vs = b_t_vs - b_s_vs
                w_t_abs_vs = w_t_vs * eff_fin_t.unsqueeze(0)
                w_t_proj_vs = scale_in * (w_t_abs_vs @ uq64)
                w_t_rem_vs = w_t_abs_vs - (1.0 / scale_in) * (w_t_proj_vs @ uq64.transpose(0, 1))
                m_in_vs = w_t_proj_vs + scale_in * (w_t_rem_vs @ uq64)

                # Zero-sync FP enclosure (`return_inf_on_invalid=True`, #666 B8!)
                err_fp_t_vs_mat = tr70._lm_head_fp_enclosure(
                    ht_post_actual, w_t_vs, b_t_vs, t_dtype, d_t, return_inf_on_invalid=True
                )
                err_fp_s_vs_mat = tr70._lm_head_fp_enclosure(
                    hs_post_actual, w_s_vs, b_s_vs, s_out_dtype, d_s, return_inf_on_invalid=True
                )
                assert err_fp_t_vs_mat is not None and err_fp_s_vs_mat is not None
                diag_ar = torch.arange(n_tok_b, device=work_dev)
                err_fp_t_vs = err_fp_t_vs_mat[diag_ar, diag_ar]
                err_fp_s_vs = err_fp_s_vs_mat[diag_ar, diag_ar]
                vs_fp_bad = (~torch.isfinite(err_fp_t_vs)) | (~torch.isfinite(err_fp_s_vs))
                err_decomp_vs = g_decomp_f64 * (
                    (ht_norm.abs() * w_t_abs_vs.abs()).sum(dim=1)
                    + (ht_norm_in.abs() * (m_in_vs.abs() + w_s_vs.abs())).sum(dim=1)
                    + (ht_norm_perp.abs() * w_t_rem_vs.abs()).sum(dim=1)
                    + (hs_post_actual.abs() * w_s_vs.abs()).sum(dim=1)
                )

                tok_top1_cert_ok = ~vs_fp_bad
                tok_pair_bad = vs_fp_bad.to(dtype=torch.int64)
                single_violations_t = vs_fp_bad.sum(dtype=torch.int64)
                eps_logit_max_t = torch.where(
                    vs_fp_bad.any(),
                    torch.full((), float("inf"), dtype=torch.float64, device=work_dev),
                    torch.zeros((), dtype=torch.float64, device=work_dev),
                )
                nan_scalar_f64 = torch.full((), float("nan"), dtype=torch.float64, device=work_dev)

                # Stream LM-head vocab rows AND sliced FP64 logits on `work_dev` (`#666`/`#674`, 0 `.cpu()`, 0 per-chunk `.item()`!)
                for v0 in range(0, v_size, chunk_sz):
                    v1 = min(v_size, v0 + chunk_sz)
                    zt_c = tr70._to_f64(zt_raw_2d[:, v0:v1]).to(device=work_dev)
                    zs_c = tr70._to_f64(zs_raw_2d[:, v0:v1]).to(device=work_dev)
                    w_t_c = tr70._to_f64(w_t_param[v0:v1]).to(device=work_dev)
                    w_s_c = tr70._to_f64(w_s_param[v0:v1]).to(device=work_dev)
                    b_t_c = (
                        tr70._to_f64(b_t_param[v0:v1]).to(device=work_dev)
                        if b_t_param is not None
                        else torch.zeros(v1 - v0, dtype=torch.float64, device=work_dev)
                    )
                    b_s_c = (
                        tr70._to_f64(b_s_param[v0:v1]).to(device=work_dev)
                        if b_s_param is not None
                        else torch.zeros(v1 - v0, dtype=torch.float64, device=work_dev)
                    )
                    b_diff_c = b_t_c - b_s_c

                    w_t_abs_c = w_t_c * eff_fin_t.unsqueeze(0)
                    w_t_proj_c = scale_in * (w_t_abs_c @ uq64)
                    w_t_rem_c = w_t_abs_c - (1.0 / scale_in) * (w_t_proj_c @ uq64.transpose(0, 1))
                    m_in_c = w_t_proj_c + scale_in * (w_t_rem_c @ uq64)

                    # Zero per-chunk host syncs: `return_inf_on_invalid=True` propagates +inf strictly on-device (`#666` B8!)
                    err_fp_t_c = tr70._lm_head_fp_enclosure(
                        ht_post_actual, w_t_c, b_t_c, t_dtype, d_t, return_inf_on_invalid=True
                    )
                    err_fp_s_c = tr70._lm_head_fp_enclosure(
                        hs_post_actual, w_s_c, b_s_c, s_out_dtype, d_s, return_inf_on_invalid=True
                    )
                    assert err_fp_t_c is not None and err_fp_s_c is not None

                    err_decomp_c = g_decomp_f64 * (
                        ht_norm.abs() @ w_t_abs_c.abs().transpose(0, 1)
                        + ht_norm_in.abs() @ (m_in_c.abs() + w_s_c.abs()).transpose(0, 1)
                        + ht_norm_perp.abs() @ w_t_rem_c.abs().transpose(0, 1)
                        + hs_post_actual.abs() @ w_s_c.abs().transpose(0, 1)
                    )
                    del w_t_abs_c, w_t_proj_c, b_t_c, b_s_c

                    single_alg_c = (
                        err_h_norm.unsqueeze(1) * tr70._safe_vec_norm(w_s_c, dim=1).unsqueeze(0)
                        + norm_ht_in.unsqueeze(1) * tr70._safe_vec_norm(m_in_c - w_s_c, dim=1).unsqueeze(0)
                        + norm_ht_perp.unsqueeze(1) * tr70._safe_vec_norm(w_t_rem_c, dim=1).unsqueeze(0)
                        + norm_delta_t_post.unsqueeze(1) * tr70._safe_vec_norm(w_t_c, dim=1).unsqueeze(0)
                        + b_diff_c.abs().unsqueeze(0)
                    )
                    single_bounds_c = (single_alg_c + err_fp_t_c + err_fp_s_c + err_decomp_c) * (1.0 + 64.0 * u64) + 64.0 * tiny64
                    actual_err_c = (zs_c - zt_c).abs()
                    bad_single_c = (~torch.isfinite(single_bounds_c)) | (~torch.isfinite(actual_err_c)) | (actual_err_c > single_bounds_c)
                    single_violations_t = single_violations_t + bad_single_c.sum(dtype=torch.int64)
                    chunk_max = single_bounds_c.max()
                    eps_logit_max_t = torch.where(
                        torch.isnan(chunk_max) | torch.isnan(eps_logit_max_t),
                        nan_scalar_f64,
                        torch.maximum(eps_logit_max_t, chunk_max),
                    )
                    del single_alg_c, single_bounds_c, actual_err_c, bad_single_c, chunk_max

                    # Stream pairwise margin bounds on `work_dev` (bounded O(chunk_sz * d) VRAM, 0 per-token `.item()`!)
                    chunk_ids = torch.arange(v0, v1, dtype=torch.long, device=work_dev)
                    for idx in range(n_tok_b):
                        w_diff_s = w_s_vs[idx].unsqueeze(0) - w_s_c
                        w_diff_in = (m_in_vs[idx].unsqueeze(0) - m_in_c) - w_diff_s
                        w_diff_rem = w_t_rem_vs[idx].unsqueeze(0) - w_t_rem_c
                        w_diff_t_raw = w_t_vs[idx].unsqueeze(0) - w_t_c
                        b_diff_pair = (b_diff_vs[idx] - b_diff_c).abs()
                        pair_alg = (
                            err_h_norm[idx] * tr70._safe_vec_norm(w_diff_s, dim=1)
                            + norm_ht_in[idx] * tr70._safe_vec_norm(w_diff_in, dim=1)
                            + norm_ht_perp[idx] * tr70._safe_vec_norm(w_diff_rem, dim=1)
                            + norm_delta_t_post[idx] * tr70._safe_vec_norm(w_diff_t_raw, dim=1)
                            + b_diff_pair
                        )
                        del w_diff_s, w_diff_in, w_diff_rem, w_diff_t_raw, b_diff_pair
                        pair_fp = (
                            err_fp_t_vs[idx] + err_fp_t_c[idx]
                            + err_fp_s_vs[idx] + err_fp_s_c[idx]
                            + err_decomp_vs[idx] + err_decomp_c[idx]
                        )
                        pair_b = (pair_alg + pair_fp) * (1.0 + 64.0 * u64) + 64.0 * tiny64
                        margins_s = zs_vs[idx] - zs_c[idx]
                        margins_t = zt_vs[idx] - zt_c[idx]
                        actual_pair_err = (margins_s - margins_t).abs()
                        mask = chunk_ids != v_stars[idx]
                        bad_p = mask & (
                            (~torch.isfinite(pair_b)) | (~torch.isfinite(actual_pair_err)) | (actual_pair_err > pair_b)
                        )
                        tok_pair_bad[idx] = tok_pair_bad[idx] + bad_p.sum(dtype=torch.int64)
                        margin_sub_err = 2.0 * u64 * (zs_vs[idx].abs() + zs_c[idx].abs())
                        ok_chunk_idx = (
                            (~mask) | ((~bad_p) & torch.isfinite(pair_b) & ((pair_b + margin_sub_err) < margins_s))
                        ).all()
                        tok_top1_cert_ok[idx] = tok_top1_cert_ok[idx] & ok_chunk_idx
                        del pair_alg, pair_fp, pair_b, margins_s, margins_t, actual_pair_err, mask, bad_p, margin_sub_err, ok_chunk_idx

                    del zt_c, zs_c, w_t_c, w_s_c, b_diff_c, w_t_rem_c, m_in_c, err_fp_t_c, err_fp_s_c, err_decomp_c, chunk_ids

                # Batched end-of-batch readout of aggregated GPU certification counters (`#666` B8!)
                cert_mask = tok_top1_cert_ok & tok_pair_bad.eq(0)
                n_s_batch, pair_v_batch, n_t1_cert_b, top1_v_batch, n_t1_match_b = torch.stack([
                    single_violations_t,
                    tok_pair_bad.sum(dtype=torch.int64),
                    cert_mask.sum(dtype=torch.int64),
                    (cert_mask & (v_teachers != v_stars)).sum(dtype=torch.int64),
                    n_top1_match_t,
                ]).tolist()
                eps_logit_b, err_h_norm_b = torch.stack([eps_logit_max_t, err_h_norm.max()]).tolist()
                single_violations_total += int(n_s_batch)
                pair_violations_total += int(pair_v_batch)
                n_top1_cert += int(n_t1_cert_b)
                top1_violations_total += int(top1_v_batch)
                n_top1_match += int(n_t1_match_b)
                total_violations += int(n_s_batch) + int(pair_v_batch) + int(top1_v_batch)
                eps_logit_max = tr70._nan_safe_max(eps_logit_max, float(eps_logit_b))
                actual_h_norm_err_max = tr70._nan_safe_max(actual_h_norm_err_max, float(err_h_norm_b))

            del t_logits, t_macro_outs, t_macro_ins, t_h_embed, t_h_pre, t_h_post, s_info
    finally:
        if was_t_train:
            teacher.train()
        if was_s_train:
            student.train()

    if n_tok_total == 0:
        raise ValueError("probe_batches yielded zero tokens")

    if any_nonfinite_logits or osc_tokens_acc != n_tok_total:
        osc_certs: dict[str, Any] = {
            "oscillation_D_mean": float("inf"),
            "oscillation_D_max": float("inf"),
            "logit_linf_mean": float("inf"),
            "logit_linf_max": float("inf"),
            "logit_rmse": float("inf"),
            "ce_diff_max": float("inf"),
            "ce_diff_target_mean": float("inf"),
            "tv_l1_mean": float("inf"),
            "tv_l1_max": float("inf"),
            "tv_bound_osc_max": float("inf"),
            "kl_T_to_S_mean": float("inf"),
            "kl_T_to_S_max": float("inf"),
            "kl_S_to_T_mean": float("inf"),
            "kl_S_to_T_max": float("inf"),
            "kl_bound_max": float("inf"),
            "violations": max(1, osc_violations_acc),
        }
        total_violations += max(1, osc_violations_acc)
    else:
        # Overflow-safe exact global RMSE aggregation across streamed token strips (B1.4!)
        if any(not math.isfinite(r) for _, r in osc_strip_rmses):
            agg_rmse = float("inf")
        else:
            agg_rmse = math.hypot(*(math.sqrt(float(ns) / float(osc_tokens_acc)) * r for ns, r in osc_strip_rmses))
        osc_certs = {
            "oscillation_D_mean": float(osc_weighted_sum["oscillation_D_mean"] / float(osc_tokens_acc)),
            "oscillation_D_max": float(osc_max_acc["oscillation_D_max"]),
            "logit_linf_mean": float(osc_weighted_sum["logit_linf_mean"] / float(osc_tokens_acc)),
            "logit_linf_max": float(osc_max_acc["logit_linf_max"]),
            "logit_rmse": float(agg_rmse),
            "ce_diff_max": float(osc_max_acc["ce_diff_max"]),
            "ce_diff_target_mean": float(osc_weighted_sum["ce_diff_target_mean"] / float(osc_tokens_acc)),
            "tv_l1_mean": float(osc_weighted_sum["tv_l1_mean"] / float(osc_tokens_acc)),
            "tv_l1_max": float(osc_max_acc["tv_l1_max"]),
            "tv_bound_osc_max": float(osc_max_acc["tv_bound_osc_max"]),
            "kl_T_to_S_mean": float(osc_weighted_sum["kl_T_to_S_mean"] / float(osc_tokens_acc)),
            "kl_T_to_S_max": float(osc_max_acc["kl_T_to_S_max"]),
            "kl_S_to_T_mean": float(osc_weighted_sum["kl_S_to_T_mean"] / float(osc_tokens_acc)),
            "kl_S_to_T_max": float(osc_max_acc["kl_S_to_T_max"]),
            "kl_bound_max": float(osc_max_acc["kl_bound_max"]),
            "violations": int(osc_violations_acc),
        }
        total_violations += int(osc_violations_acc)

    # Exact `tr70.certify_transport_v70` local diagnostics & conditional obligation discharge (B1.3!)
    local_diag_ok = (
        math.isfinite(e0_max)
        and all(math.isfinite(b) for b in macro_local_b_max)
        and all(math.isfinite(c) for c in macro_cast_err_max)
        and all(math.isfinite(e) for e in macro_obs_err_max)
        and math.isfinite(actual_h_depth_err_max)
        and math.isfinite(actual_h_norm_err_max)
    )
    if not local_diag_ok:
        total_violations += 1

    single_ok = (not any_nonfinite_logits) and (single_violations_total == 0) and math.isfinite(eps_logit_max)
    pair_top1_ok = (not any_nonfinite_logits) and (pair_violations_total == 0) and (top1_violations_total == 0)
    osc_ok = (not any_nonfinite_logits) and (int(osc_certs["violations"]) == 0)
    retrieval_ok = (
        retrieval_all_certified
        and (retrieval_violations_total == 0)
        and math.isfinite(eps_r_max)
        and all(math.isfinite(v) for v in macro_ret_eps_r)
        and all(math.isfinite(v) for v in macro_ret_out_bounds)
    )

    discharged: list[str] = []
    unverified: list[str] = []
    for flag, obl_name in (
        (single_ok, "a_posteriori_single_logit_bounds_fp_enclosed_streamed"),
        (single_ok, "a_posteriori_uniform_eps_logit_fp_enclosed_streamed"),
        (pair_top1_ok, "a_posteriori_top1_margin_preservation_streamed"),
        (osc_ok, "a_posteriori_oscillation_ce_tv_kl"),
        (local_diag_ok, "independent_local_macro_intertwining_diagnostics"),
        (retrieval_ok, "paged_retrieval_all_certified_and_o_proj_bounds"),
        (False, "compositional_lipschitz_unroll"),
    ):
        if flag:
            discharged.append(obl_name)
        else:
            unverified.append(obl_name)
    unverified.extend([
        "o6_healing_drift_budget",
        "fp16_q30_box_safety_and_integer_rails",
    ])
    all_valid = (
        (total_violations == 0)
        and single_ok
        and pair_top1_ok
        and osc_ok
        and local_diag_ok
        and retrieval_ok
    )
    cert_out = tr70.MasterTransportCertificate(
        e0_embed=e0_max,
        macro_defects=macro_local_b_max,
        macro_observed_errors=macro_obs_err_max,
        macro_lipschitz=None,
        eps_h_unrolled=None,
        compositional_budget_verified=False,
        actual_h_err_max=actual_h_depth_err_max,
        actual_h_norm_err_max=actual_h_norm_err_max,
        eps_r_max=eps_r_max,
        retrieval_all_certified=retrieval_all_certified,
        macro_retrieval_eps_r=macro_ret_eps_r,
        macro_retrieval_out_bounds=macro_ret_out_bounds,
        eps_logit_max=eps_logit_max,
        oscillation_certs=osc_certs,
        top1_agreement=float(n_top1_match) / max(1, n_tok_total),
        top1_certified_fraction=float(n_top1_cert) / max(1, n_tok_total),
        all_certificates_valid=all_valid,
        total_violations=total_violations,
        discharged_obligations=discharged,
        unverified_obligations=unverified,
    )
    eff_cert_src_dtype = (
        student.macro_blocks[0].attn.mixer.q_proj.weight.dtype if len(student.macro_blocks) > 0 else s_dtype
    )
    eff_cert_tol = (
        student.macro_blocks[0].attn.mixer.page_open_tol if len(student.macro_blocks) > 0 else student.cfg.page_open_tol
    )
    cert_eval_path, cert_accum_dtype = _resolve_attn_eval_path(
        str(eff_mode),
        src_dtype=eff_cert_src_dtype,
        page_open_tol=eff_cert_tol,
        certified_attn_trace=True,
    )
    setattr(cert_out, "_certified_attn_mode", str(eff_mode))
    setattr(cert_out, "_certified_eval_path", cert_eval_path)
    setattr(cert_out, "_certified_retrieval_accum_dtype", cert_accum_dtype)
    if eff_mode == "grouped_paged":
        cl_fin_vals = [float(v) for v in macro_gp_closed_max if v is not None and math.isfinite(float(v))]
        rc_fin_vals = [float(v) for v in macro_gp_ratio_max if v is not None and math.isfinite(float(v))]
        gp_closed_all_fin = all(v is not None and math.isfinite(float(v)) for v in macro_gp_closed_max)
        setattr(
            cert_out,
            "_grouped_paged_details",
            {
                "eps_r_closed_pages_max": (max(cl_fin_vals) if (gp_closed_all_fin and cl_fin_vals) else None),
                "eps_r_ratio_cert_max_finite": (max(rc_fin_vals) if rc_fin_vals else None),
                "ratio_cert_all_finite": bool(gp_ratio_elem_total > 0 and gp_ratio_fin_total == gp_ratio_elem_total),
                "ratio_cert_finite_fraction": (
                    float(gp_ratio_fin_total) / float(gp_ratio_elem_total) if gp_ratio_elem_total > 0 else 1.0
                ),
                "macro_eps_r_closed_pages_max": [
                    (None if (v is None or not math.isfinite(float(v))) else float(v)) for v in macro_gp_closed_max
                ],
                "macro_eps_r_ratio_cert_max_finite": [
                    (None if (v is None or not math.isfinite(float(v))) else float(v)) for v in macro_gp_ratio_max
                ],
                "total_remote_pages": int(gp_total_remote_pages),
                "calib_stats": _extract_grouped_paged_calib_stats(student),
            },
        )
    return cert_out


# ============================================================================
# SECTION 7: Evaluation, Same-Doc CE, Paged Audit, & Frozen FP-Enclosed O6 Diag
# ============================================================================


def _chunked_kl_loss(
    t_logits: torch.Tensor,
    s_logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    chunk_tokens: int = 64,
) -> torch.Tensor:
    """Memory-safe exact FP32 forward KL `KL(p_T || p_S)` over ALL flattened tokens (A4)."""
    t_flat = t_logits.reshape(-1, t_logits.size(-1))
    s_flat = s_logits.reshape(-1, s_logits.size(-1))
    n_tok = int(t_flat.size(0))
    if n_tok == 0:
        raise ValueError("Empty token batch in _chunked_kl_loss")
    inv_t = 1.0 / float(temperature)
    t_sq = float(temperature) * float(temperature)
    kl_sum = torch.zeros((), device=s_logits.device, dtype=torch.float32)
    with torch.amp.autocast(device_type=s_logits.device.type, enabled=False):
        for start in range(0, n_tok, max(1, int(chunk_tokens))):
            end = min(n_tok, start + max(1, int(chunk_tokens)))
            zt = t_flat[start:end].detach().to(dtype=torch.float32) * inv_t
            zs = s_flat[start:end].to(dtype=torch.float32) * inv_t
            log_pt = F.log_softmax(zt, dim=-1)
            log_ps = F.log_softmax(zs, dim=-1)
            pt = log_pt.exp()
            kl_sum = kl_sum + (pt * (log_pt - log_ps)).sum(dim=-1).clamp_min(0.0).sum() * t_sq
    return kl_sum / float(n_tok)


def _same_doc_masked_ce_sum_and_count(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    doc_ids: torch.Tensor,
    *,
    chunk_tokens: int = 64,
) -> tuple[torch.Tensor, int]:
    """Summed FP32 next-token CE strictly over same-document transitions `doc[t+1] == doc[t]` (B4!)."""
    if input_ids.size(1) <= 1:
        return torch.zeros((), device=logits.device, dtype=torch.float32), 0
    same_doc = doc_ids[:, 1:].eq(doc_ids[:, :-1])
    valid_cnt = int(same_doc.sum().item())
    if valid_cnt == 0:
        return torch.zeros((), device=logits.device, dtype=torch.float32), 0
    targets = input_ids[:, 1:].masked_fill(~same_doc, -100).reshape(-1)
    log_flat = logits[:, :-1, :].reshape(-1, logits.size(-1))
    n_tok = int(log_flat.size(0))
    ce_sum = torch.zeros((), device=logits.device, dtype=torch.float32)
    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        for start in range(0, n_tok, max(1, int(chunk_tokens))):
            end = min(n_tok, start + max(1, int(chunk_tokens)))
            ce_sum = ce_sum + F.cross_entropy(
                log_flat[start:end].to(dtype=torch.float32),
                targets[start:end],
                ignore_index=-100,
                reduction="sum",
            )
    return ce_sum, valid_cnt


@torch.no_grad()
def evaluate_model_vs_teacher(
    teacher: mb70.QwenHybridTeacher,
    student: mb70.ChordV70Model | None,
    val_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    uq: torch.Tensor | None = None,
    lam_width: float | None = None,
    attn_mode: str | None = None,
    kl_chunk_tokens: int = 64,
    val_scored_utf8_bytes: int | None = None,
    logit_scale: float | None = None,
    logit_bias: torch.Tensor | None = None,
    certified_attn_trace: bool = False,
    ngram_residual: Any | None = None,
) -> dict[str, Any]:
    """Zero-`S_states`, single-host-sync evaluation of teacher or student vs live teacher with
    same-doc CE (B1, B4, B5, `#666` B8).

    Supports:
      - Optional streamed affine logit calibration `z_eff = logit_scale * z_S + logit_bias`
        applied per `[kl_chunk_tokens, V]` slice with ZERO `[B, T, V]` tensor allocation,
      - Optional `certified_attn_trace=True` executing the exact certified FP64-trace attention
        path while keeping `return_trace=False` on all Delta banks (0 `S_states`),
      - Optional `ngram_residual` (`LowRankHashedNGramResidual`) adding deployed residual
        `delta_h` before `lm_head` identically to `healing_engine_v70.py`.
    """
    if student is None and (logit_scale is not None or logit_bias is not None or ngram_residual is not None):
        raise ValueError("logit_scale, logit_bias, and ngram_residual require a non-None student")
    scale_f: float | None = None
    if logit_scale is not None:
        if isinstance(logit_scale, bool) or (not math.isfinite(float(logit_scale))) or float(logit_scale) < 0.0:
            raise ValueError(f"logit_scale must be finite >= 0, got {logit_scale!r}")
        scale_f = float(logit_scale)

    t_device = next(teacher.parameters()).device
    teacher.eval()
    if student is not None:
        s_device = next(student.parameters()).device
        student.eval()
    else:
        s_device = t_device
    acc_dev = t_device if student is None else s_device

    bias_dev: torch.Tensor | None = None
    all_bias_fin_t = torch.ones((), dtype=torch.bool, device=acc_dev)
    if logit_bias is not None:
        assert student is not None
        if logit_bias.ndim != 1 or int(logit_bias.size(0)) != int(student.cfg.vocab_size):
            raise ValueError(
                f"logit_bias must have shape ({int(student.cfg.vocab_size)},), got {tuple(logit_bias.shape)}"
            )
        bias_src_dev = logit_bias.detach().to(device=s_device)
        bias_dev = bias_src_dev.to(dtype=torch.float32)
        # B8: Fold bias finiteness on-device (0 pilot `.item()` syncs even on Tier-1 prior eval!).
        all_bias_fin_t = torch.isfinite(bias_src_dev).all() & torch.isfinite(bias_dev).all()
        del bias_src_dev

    uq_dev = uq.to(device=s_device, dtype=torch.float32) if (uq is not None and lam_width is not None) else None
    n_macros = int(teacher.cfg.n_macro_blocks)
    need_macros = (student is not None) and (uq_dev is not None)

    # Pure on-device scalar accumulators -> ZERO per-chunk / per-batch `.item()` host syncs (`#666` B8!)
    n_all_tok = 0
    n_logit_elems = 0
    n_ce_tok_t = torch.zeros((), dtype=torch.int64, device=acc_dev)
    top1_hits_t = torch.zeros((), dtype=torch.int64, device=acc_dev)
    ce_sum_t = torch.zeros((), dtype=torch.float64, device=acc_dev)
    kl_sum_t = torch.zeros((), dtype=torch.float64, device=acc_dev)
    sq_err_t = torch.zeros((), dtype=torch.float64, device=acc_dev)
    all_t_fin_t = torch.ones((), dtype=torch.bool, device=acc_dev)
    all_s_fin_t = torch.ones((), dtype=torch.bool, device=acc_dev)
    all_aff_fin_t = torch.ones((), dtype=torch.bool, device=acc_dev)
    macro_mse_num_t = torch.zeros((n_macros,), dtype=torch.float64, device=acc_dev)
    macro_mse_den_t = torch.zeros((n_macros,), dtype=torch.float64, device=acc_dev)

    chunk_sz = max(1, int(kl_chunk_tokens))
    for input_ids, doc_ids in val_batches:
        t_in = input_ids.to(device=t_device)
        t_doc = doc_ids.to(device=t_device)
        t_h_post, t_macros, _t_e, _t_p = _forward_hidden_and_macro_outs(
            teacher, t_in, doc_ids=t_doc, need_macro_outs=need_macros
        )

        bsz, seq_len = t_in.shape
        n_tok_batch = int(bsz * seq_len)
        n_all_tok += n_tok_batch
        t_h_flat = t_h_post.reshape(-1, t_h_post.size(-1))

        # Aligned same-doc next-token target tensor `[B*T]` with `-100` at sequence/doc boundaries (B4!)
        targets_full = torch.full((bsz, seq_len), -100, dtype=torch.long, device=acc_dev)
        if seq_len > 1:
            in_ce = t_in if student is None else input_ids.to(device=s_device)
            doc_ce = t_doc if student is None else doc_ids.to(device=s_device)
            same_doc = doc_ce[:, 1:].eq(doc_ce[:, :-1])
            n_ce_tok_t = n_ce_tok_t + same_doc.sum(dtype=torch.int64)
            targets_full[:, :-1] = in_ce[:, 1:].masked_fill(~same_doc, -100)
        targets_flat = targets_full.reshape(-1)

        if student is None:
            with torch.amp.autocast(device_type=t_device.type, enabled=False):
                for st_i in range(0, n_tok_batch, chunk_sz):
                    en_i = min(n_tok_batch, st_i + chunk_sz)
                    zt_c = teacher.lm_head(t_h_flat[st_i:en_i])
                    all_t_fin_t = all_t_fin_t & torch.isfinite(zt_c).all()
                    tgt_c = targets_flat[st_i:en_i]
                    ce_sum_t = ce_sum_t + F.cross_entropy(
                        zt_c.to(dtype=torch.float32), tgt_c, ignore_index=-100, reduction="sum"
                    ).to(dtype=torch.float64)
                    del zt_c
            del t_h_post, t_h_flat, t_macros, _t_e, _t_p, targets_full, targets_flat
            continue

        s_in = input_ids.to(device=s_device)
        s_doc = doc_ids.to(device=s_device)
        s_h_post, s_macros, _s_e, _s_p = _forward_hidden_and_macro_outs(
            student,
            s_in,
            doc_ids=s_doc,
            attn_mode=attn_mode,
            need_macro_outs=need_macros,
            certified_attn_trace=certified_attn_trace,
        )
        if ngram_residual is not None:
            delta_h, _ng_bkt, _ng_act = ngram_residual.compute_residual(
                s_in,
                s_doc,
                training=False,
                dtype=s_h_post.dtype,
            )
            s_h_eff = s_h_post + delta_h
        else:
            s_h_eff = s_h_post
        s_h_flat = s_h_eff.reshape(-1, s_h_eff.size(-1))

        # Stream LM-head logits in `[chunk_sz, V]` slices -> ZERO `[B, T, V]` peak allocation & ZERO per-chunk syncs!
        with torch.amp.autocast(device_type=s_device.type, enabled=False):
            for st_i in range(0, n_tok_batch, chunk_sz):
                en_i = min(n_tok_batch, st_i + chunk_sz)
                zt_c = teacher.lm_head(t_h_flat[st_i:en_i]).to(device=s_device)
                all_t_fin_t = all_t_fin_t & torch.isfinite(zt_c).all()
                s_h_slice = s_h_flat[st_i:en_i]
                if s_h_slice.dtype != student.lm_head.weight.dtype:
                    s_h_slice = s_h_slice.to(dtype=student.lm_head.weight.dtype)
                zs_c = student.lm_head(s_h_slice)
                all_s_fin_t = all_s_fin_t & torch.isfinite(zs_c).all()

                zt_f = zt_c.to(dtype=torch.float32)
                zs_f = zs_c.to(dtype=torch.float32)
                if scale_f is not None:
                    zs_f = zs_f * scale_f
                if bias_dev is not None:
                    zs_f = zs_f + bias_dev.unsqueeze(0)
                if scale_f is not None or bias_dev is not None:
                    all_aff_fin_t = all_aff_fin_t & torch.isfinite(zs_f).all()
                log_pt = F.log_softmax(zt_f, dim=-1)
                log_ps = F.log_softmax(zs_f, dim=-1)
                pt = log_pt.exp()
                kl_sum_t = kl_sum_t + (pt * (log_pt - log_ps)).sum(dim=-1).clamp_min(0.0).sum(dtype=torch.float64)

                tgt_c = targets_flat[st_i:en_i]
                ce_sum_t = ce_sum_t + F.cross_entropy(
                    zs_f, tgt_c, ignore_index=-100, reduction="sum"
                ).to(dtype=torch.float64)

                top1_hits_t = top1_hits_t + (zt_f.argmax(dim=-1) == zs_f.argmax(dim=-1)).sum(dtype=torch.int64)
                diff = zs_f - zt_f
                sq_err_t = sq_err_t + (diff * diff).sum(dtype=torch.float64)
                n_logit_elems += int(diff.numel())
                del zt_c, zs_c, zt_f, zs_f, log_pt, log_ps, pt, diff

            if need_macros and uq_dev is not None and lam_width is not None:
                for m_idx in range(n_macros):
                    ht_m = t_macros[m_idx].to(device=s_device, dtype=torch.float32)
                    hs_m = s_macros[m_idx].to(dtype=torch.float32)
                    tgt_m = float(lam_width) * (ht_m @ uq_dev)
                    diff_m = hs_m - tgt_m
                    macro_mse_num_t[m_idx] = macro_mse_num_t[m_idx] + (diff_m * diff_m).sum(dtype=torch.float64)
                    macro_mse_den_t[m_idx] = macro_mse_den_t[m_idx] + (tgt_m * tgt_m).sum(dtype=torch.float64)

        del t_h_post, t_h_flat, t_macros, s_h_post, s_h_eff, s_h_flat, s_macros, _t_e, _t_p, _s_e, _s_p, targets_full, targets_flat

    # Single batched host readout at reporting boundary (`#666` B8: 1 sync total per call!)
    packed_f64 = torch.cat([
        torch.stack([
            ce_sum_t,
            kl_sum_t,
            sq_err_t,
            n_ce_tok_t.to(dtype=torch.float64),
            top1_hits_t.to(dtype=torch.float64),
            all_t_fin_t.to(dtype=torch.float64),
            all_s_fin_t.to(dtype=torch.float64),
            all_aff_fin_t.to(dtype=torch.float64),
            all_bias_fin_t.to(dtype=torch.float64),
        ]),
        macro_mse_num_t,
        macro_mse_den_t,
    ]).tolist()
    ce_sum = float(packed_f64[0])
    kl_sum = float(packed_f64[1])
    sq_logit_err_sum = float(packed_f64[2])
    n_ce_tok = int(round(packed_f64[3]))
    top1_hits = int(round(packed_f64[4]))
    all_t_fin = bool(packed_f64[5] != 0.0)
    all_s_fin = bool(packed_f64[6] != 0.0)
    all_aff_fin = bool(packed_f64[7] != 0.0)
    all_bias_fin = bool(packed_f64[8] != 0.0)
    macro_mse_num = [float(x) for x in packed_f64[9 : 9 + n_macros]]
    macro_mse_den = [float(x) for x in packed_f64[9 + n_macros : 9 + 2 * n_macros]]

    del bias_dev, uq_dev
    if not all_bias_fin:
        raise ValueError("logit_bias contains non-finite values")
    if not all_t_fin:
        raise RuntimeError("Teacher produced non-finite logits during evaluation")
    if not all_s_fin:
        raise RuntimeError("Student produced non-finite logits during evaluation")
    if not all_aff_fin:
        raise RuntimeError("Student produced non-finite affine-calibrated logits during evaluation")
    if n_ce_tok == 0:
        raise RuntimeError("Validation batches yielded zero same-document CE target transitions")

    val_nll = ce_sum / float(n_ce_tok)
    val_ppl, ppl_overflow = _safe_exp_ppl(val_nll)
    out: dict[str, Any] = {
        "val_nll": float(val_nll),
        "val_ppl": val_ppl,
        "val_ppl_overflow": bool(ppl_overflow),
        "val_bits_per_token": float(val_nll / math.log(2.0)),
        "eval_ce_same_doc_targets": int(n_ce_tok),
        "eval_total_tokens": int(n_all_tok),
        "all_finite": True,
    }
    if val_scored_utf8_bytes is not None and val_scored_utf8_bytes > 0:
        out["val_bpb"] = float((ce_sum / math.log(2.0)) / float(val_scored_utf8_bytes))
        out["val_scored_utf8_bytes"] = int(val_scored_utf8_bytes)

    if student is not None:
        eff_eval_mode = str(student.cfg.attn_mode if attn_mode is None else attn_mode)
        eff_eval_src_dtype = (
            student.macro_blocks[0].attn.mixer.q_proj.weight.dtype
            if len(student.macro_blocks) > 0
            else next(student.parameters()).dtype
        )
        eff_eval_tol = (
            student.macro_blocks[0].attn.mixer.page_open_tol
            if len(student.macro_blocks) > 0
            else student.cfg.page_open_tol
        )
        ev_path, ev_accum_dtype = _resolve_attn_eval_path(
            eff_eval_mode,
            src_dtype=eff_eval_src_dtype,
            page_open_tol=eff_eval_tol,
            certified_attn_trace=bool(certified_attn_trace),
        )
        out["eval_path"] = ev_path
        out["retrieval_accum_dtype"] = ev_accum_dtype
        out["attn_mode"] = eff_eval_mode
        out["teacher_student_kl_mean"] = float(kl_sum / max(1, n_all_tok))
        out["top1_agreement"] = float(top1_hits) / max(1, n_all_tok)
        out["logit_rmse"] = math.sqrt(sq_logit_err_sum / max(1, n_logit_elems))
        if need_macros:
            per_macro_rel = [
                math.sqrt(macro_mse_num[m] / max(macro_mse_den[m], 1.0e-12))
                for m in range(n_macros)
            ]
            out["macro_hidden_rel_err"] = per_macro_rel
            out["macro_hidden_rel_err_mean"] = float(sum(per_macro_rel) / max(1, len(per_macro_rel)))
    return out


@torch.no_grad()
def run_strict_paged_secant_audit(
    teacher: mb70.QwenHybridTeacher,
    student: mb70.ChordV70Model,
    probe_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    uq: torch.Tensor,
    lam_width: float,
    *,
    kl_chunk_tokens: int = 64,
) -> dict[str, Any]:
    """Strict paged-secant retrieval audit reusing `tr70._validate_retrieval_cert_dict` AND
    running full end-to-end `certify_transport_v70_streamed(..., attn_mode='paged_secant')` (B9!)."""
    s_device = next(student.parameters()).device
    n_q_h = int(student.cfg.attn_num_q_heads)
    total_opened = 0
    total_remote = 0
    max_eps_r = 0.0
    all_strict_ok = True

    for input_ids, doc_ids in probe_batches:
        bsz, seqlen = input_ids.shape
        grid_shape = (int(bsz), int(seqlen), n_q_h)
        s_info = _forward_student_for_cert_zero_s_states(
            student,
            input_ids.to(device=s_device),
            doc_ids=doc_ids.to(device=s_device),
            attn_mode="paged_secant",
        )
        for rec in s_info["macro_records"]:
            cert_d = rec["attn_cert"]
            if isinstance(cert_d, dict):
                total_opened += int(cert_d.get("opened_pages", 0))
                total_remote += int(cert_d.get("total_remote_pages", 0))
            ok_m, eps_m = tr70._validate_retrieval_cert_dict(
                cert_d,
                expected_mode="paged_secant",
                page_open_tol=student.cfg.page_open_tol,
                expected_grid_shape=grid_shape,
            )
            if not ok_m:
                all_strict_ok = False
                max_eps_r = float("inf")
            else:
                if eps_m > max_eps_r:
                    max_eps_r = eps_m
        del s_info

    if not all_strict_ok or (not math.isfinite(max_eps_r)):
        raise AssertionError(
            f"Strict paged-secant retrieval certificate FAILED "
            f"(page_open_tol={student.cfg.page_open_tol}, eps_r_max={max_eps_r}, "
            f"opened_pages={total_opened}, total_remote_pages={total_remote})"
        )
    if total_remote <= 0:
        raise AssertionError(
            f"Paged-secant audit exercised 0 remote pages (window_size={student.cfg.window_size}, "
            f"page_size={student.cfg.page_size}); probe sequences must span > window_size same-doc tokens (B9)"
        )

    paged_eval = evaluate_model_vs_teacher(
        teacher,
        student,
        probe_batches,
        uq=uq,
        lam_width=lam_width,
        attn_mode="paged_secant",
        kl_chunk_tokens=kl_chunk_tokens,
    )
    paged_cert = certify_transport_v70_streamed(
        teacher,
        student,
        probe_batches,
        uq,
        lam_width,
        attn_mode="paged_secant",
    )
    if not paged_cert.all_certificates_valid:
        raise AssertionError(
            f"End-to-end paged-secant master certificate FAILED with {paged_cert.total_violations} violations"
        )
    return {
        "strict_retrieval_validator_passed": True,
        "all_certificates_valid": bool(paged_cert.all_certificates_valid),
        "total_violations": int(paged_cert.total_violations),
        "page_open_tol": student.cfg.page_open_tol,
        "opened_pages": int(total_opened),
        "total_remote_pages": int(total_remote),
        "opened_page_fraction": float(total_opened) / float(total_remote),
        "eps_r_max": float(paged_cert.eps_r_max),
        "macro_retrieval_eps_r": [float(x) for x in paged_cert.macro_retrieval_eps_r],
        "macro_retrieval_out_bounds": [float(x) for x in paged_cert.macro_retrieval_out_bounds],
        "eps_logit_max": float(paged_cert.eps_logit_max),
        "eval": paged_eval,
    }


@torch.no_grad()
def run_strict_grouped_paged_audit(
    teacher: mb70.QwenHybridTeacher,
    student: mb70.ChordV70Model,
    probe_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    uq: torch.Tensor,
    lam_width: float,
    *,
    kl_chunk_tokens: int = 64,
) -> dict[str, Any]:
    """Strict Chord v7.3 `grouped_paged` retrieval audit verifying:
      - `closedPages` + `ratioCert` dual-certificate enclosures (`opened_pages == 0`, `total_remote_pages > 0`),
      - Exact empirical verification against FP64 dense causal reference that certified retrieval satisfies
        `||y_cert - y_exact||_2 <= eps_r` at 100% of positions (`B2`),
      - Explicit fast-FP32 vs certified-FP64 discrepancy enclosure (`eps_r_fast_enclosure_max`) plus
        clearly separated certified-path (`eval`) and deployed-fast-path (`eval_deployed_fast_path`) metrics,
      - Full end-to-end `certify_transport_v70_streamed(..., attn_mode='grouped_paged')` (`0` `S_states`).
    """
    s_device = next(student.parameters()).device
    n_q_h = int(student.cfg.attn_num_q_heads)
    total_opened = 0
    total_remote = 0
    max_eps_r = 0.0
    all_strict_ok = True

    cert_vs_exact_max_t = torch.zeros((), dtype=torch.float64, device=s_device)
    fast_vs_cert_max_t = torch.zeros((), dtype=torch.float64, device=s_device)
    fast_vs_exact_max_t = torch.zeros((), dtype=torch.float64, device=s_device)
    eps_r_fast_max_t = torch.zeros((), dtype=torch.float64, device=s_device)
    cert_encl_bad_t = torch.zeros((), dtype=torch.bool, device=s_device)
    fast_encl_bad_t = torch.zeros((), dtype=torch.bool, device=s_device)
    deployed_cert_all_ok = True

    def _dense_causal_ref64(
        mx_mod: Any,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        rep_k = int(mx_mod.num_q_heads) // int(k_in.size(2))
        rep_v = int(mx_mod.num_q_heads) // int(v_in.size(2))
        k_full = k_in.repeat_interleave(rep_k, dim=2) if rep_k > 1 else k_in
        v_full = v_in.repeat_interleave(rep_v, dim=2) if rep_v > 1 else v_in
        with tr70._no_autocast_ctx():
            qh64 = q_in.detach().permute(0, 2, 1, 3).to(dtype=torch.float64)
            kh64 = k_full.detach().permute(0, 2, 1, 3).to(dtype=torch.float64)
            vh64 = v_full.detach().permute(0, 2, 1, 3).to(dtype=torch.float64)
            sc64 = torch.matmul(qh64, kh64.transpose(-1, -2)) * (1.0 / math.sqrt(float(mx_mod.head_dim)))
            sc64 = sc64.masked_fill(~valid_mask, float("-inf"))
            return torch.matmul(torch.softmax(sc64, dim=-1), vh64).permute(0, 2, 1, 3)

    for input_ids, doc_ids in probe_batches:
        bsz, seqlen = int(input_ids.shape[0]), int(input_ids.shape[1])
        grid_shape = (bsz, seqlen, n_q_h)
        s_in = input_ids.to(device=s_device)
        s_doc = doc_ids.to(device=s_device)
        seg_ids = mb70._compute_doc_segment_ids(s_doc, (bsz, seqlen))
        causal_m = torch.tril(torch.ones((seqlen, seqlen), device=s_device, dtype=torch.bool))
        valid_m_base = causal_m.unsqueeze(0).unsqueeze(0).expand(bsz, n_q_h, seqlen, seqlen)
        if seg_ids is not None:
            valid_m_base = valid_m_base & (seg_ids.unsqueeze(2) == seg_ids.unsqueeze(1)).unsqueeze(1)

        # B2: Maintain TWO separate hidden-state trajectories across macro blocks:
        #   - `h_cert`: certified FP64-trace trajectory (matching `certify_transport_v70_streamed`),
        #   - `h_fast`: actual deployed fast-FP32 trajectory (advancing via `return_trace=False`!).
        h_cert = student.embed_tokens(s_in)
        h_fast = h_cert
        for m_i, blk in enumerate(student.macro_blocks):
            for d_layer in blk.deltas:
                h_cert = d_layer(h_cert, doc_ids=s_doc, return_trace=False)
            if m_i == 0:
                h_fast_pre = h_cert
            else:
                for d_layer in blk.deltas:
                    h_fast = d_layer(h_fast, doc_ids=s_doc, return_trace=False)
                h_fast_pre = h_fast

            h_cert_out, a_tr_c = blk.attn(h_cert, doc_ids=s_doc, attn_mode="grouped_paged", return_trace=True)
            cert_c = a_tr_c.get("cert", None) if isinstance(a_tr_c, dict) else None
            y_cert_c = a_tr_c["attn_out"]
            q_c = a_tr_c["q"]
            k_c = a_tr_c["k_rope"]
            v_c = a_tr_c["v"]
            del a_tr_c

            ok_c, eps_c, det_c = _validate_pilot_retrieval_cert_dict(
                cert_c,
                expected_mode="grouped_paged",
                page_open_tol=student.cfg.page_open_tol,
                expected_grid_shape=grid_shape,
                expected_device=s_device,
            )
            mx = blk.attn.mixer
            y_exact_c64: torch.Tensor | None = None
            if ok_c and isinstance(cert_c, dict) and isinstance(det_c, dict):
                total_opened += int(cert_c.get("opened_pages", 0))
                total_remote += int(det_c["total_remote_pages"])
                if eps_c > max_eps_r:
                    max_eps_r = eps_c
                y_exact_c64 = _dense_causal_ref64(mx, q_c, k_c, v_c, valid_m_base)
                with tr70._no_autocast_ctx():
                    y_cert_c64 = y_cert_c.detach().to(dtype=torch.float64)
                    eps_grid_c64 = cert_c["eps_r"].detach()
                    err_cert_c64 = torch.linalg.vector_norm(y_cert_c64 - y_exact_c64, dim=-1)
                    cert_vs_exact_max_t = torch.maximum(cert_vs_exact_max_t, err_cert_c64.amax())
                    # Zero additive fudge: Track B's FP64 eps_r already encloses output-cast rounding!
                    cert_encl_bad_t = cert_encl_bad_t | (err_cert_c64 > eps_grid_c64).any()
                    del y_cert_c64, err_cert_c64
            else:
                all_strict_ok = False
                max_eps_r = float("inf")

            # B2 deployed trajectory: extract actual deployed (q_f, k_f, v_f) on `h_fast_pre`,
            # evaluate BOTH certified reference + `eps_r` AND fast FP32 + FP64 dense reference on
            # those exact deployed inputs, then advance `h_fast` via its own fast output!
            if m_i == 0:
                q_f, k_f, v_f = q_c, k_c, v_c
                y_cert_f, cert_f, ok_f = y_cert_c, cert_c, ok_c
                y_exact_f64 = y_exact_c64
            else:
                _h_f_unused, a_tr_f = blk.attn(h_fast_pre, doc_ids=s_doc, attn_mode="grouped_paged", return_trace=True)
                del _h_f_unused
                cert_f = a_tr_f.get("cert", None) if isinstance(a_tr_f, dict) else None
                y_cert_f = a_tr_f["attn_out"]
                q_f = a_tr_f["q"]
                k_f = a_tr_f["k_rope"]
                v_f = a_tr_f["v"]
                del a_tr_f
                ok_f, _eps_f, _det_f = _validate_pilot_retrieval_cert_dict(
                    cert_f,
                    expected_mode="grouped_paged",
                    page_open_tol=student.cfg.page_open_tol,
                    expected_grid_shape=grid_shape,
                    expected_device=s_device,
                )
                y_exact_f64 = None

            if ok_f and isinstance(cert_f, dict):
                y_fast_f, _ = mx._compute_grouped_paged(q_f, k_f, v_f, seg_ids, need_cert=False)
                if y_exact_f64 is None:
                    y_exact_f64 = _dense_causal_ref64(mx, q_f, k_f, v_f, valid_m_base)
                with tr70._no_autocast_ctx():
                    y_cert_f64 = y_cert_f.detach().to(dtype=torch.float64)
                    y_fast_f64 = y_fast_f.detach().to(dtype=torch.float64)
                    eps_grid_f64 = cert_f["eps_r"].detach()
                    err_cert_f64 = torch.linalg.vector_norm(y_cert_f64 - y_exact_f64, dim=-1)
                    fast_vs_cert_f64 = torch.linalg.vector_norm(y_fast_f64 - y_cert_f64, dim=-1)
                    err_fast_f64 = torch.linalg.vector_norm(y_fast_f64 - y_exact_f64, dim=-1)
                    eps_fast_f64 = eps_grid_f64 + fast_vs_cert_f64
                    cert_vs_exact_max_t = torch.maximum(cert_vs_exact_max_t, err_cert_f64.amax())
                    fast_vs_cert_max_t = torch.maximum(fast_vs_cert_max_t, fast_vs_cert_f64.amax())
                    fast_vs_exact_max_t = torch.maximum(fast_vs_exact_max_t, err_fast_f64.amax())
                    eps_r_fast_max_t = torch.maximum(eps_r_fast_max_t, eps_fast_f64.amax())
                    # Zero additive fudge on both certified and deployed-trajectory fast enclosures!
                    cert_encl_bad_t = cert_encl_bad_t | (err_cert_f64 > eps_grid_f64).any()
                    fast_encl_bad_t = fast_encl_bad_t | (err_fast_f64 > eps_fast_f64).any()
                    del y_cert_f64, y_fast_f64, err_cert_f64, fast_vs_cert_f64, err_fast_f64, eps_fast_f64
                del y_fast_f
            else:
                deployed_cert_all_ok = False

            # Advance deployed fast trajectory using its own fast output (independent of h_cert!).
            h_fast = blk.attn(h_fast_pre, doc_ids=s_doc, attn_mode="grouped_paged", return_trace=False)
            h_cert = h_cert_out
            del y_exact_c64, y_exact_f64, y_cert_c, q_c, k_c, v_c, y_cert_f, q_f, k_f, v_f, h_fast_pre
        del h_cert, h_fast, seg_ids, causal_m, valid_m_base

    cert_vs_ex_max, fast_vs_cert_max, fast_vs_ex_max, eps_r_fast_max, cert_bad_f, fast_bad_f = torch.stack([
        cert_vs_exact_max_t,
        fast_vs_cert_max_t,
        fast_vs_exact_max_t,
        eps_r_fast_max_t,
        cert_encl_bad_t.to(dtype=torch.float64),
        fast_encl_bad_t.to(dtype=torch.float64),
    ]).tolist()

    if (not all_strict_ok) or (not deployed_cert_all_ok) or (not math.isfinite(max_eps_r)):
        raise AssertionError(
            f"Strict grouped_paged retrieval certificate FAILED "
            f"(page_open_tol={student.cfg.page_open_tol}, eps_r_max={max_eps_r}, "
            f"certified_ok={all_strict_ok}, deployed_ok={deployed_cert_all_ok}, "
            f"opened_pages={total_opened}, total_remote_pages={total_remote})"
        )
    if cert_bad_f != 0.0:
        raise AssertionError(
            f"Certified grouped_paged retrieval exceeded reported eps_r bound "
            f"(certified_vs_exact_max_l2={cert_vs_ex_max:.3e}, eps_r_max={max_eps_r:.3e})"
        )
    if fast_bad_f != 0.0:
        raise AssertionError(
            f"Fast FP32 grouped_paged retrieval exceeded fast-path enclosure "
            f"(fast_vs_exact_max_l2={fast_vs_ex_max:.3e}, eps_r_fast_enclosure_max={eps_r_fast_max:.3e})"
        )
    if total_opened != 0:
        raise AssertionError(f"grouped_paged audit expected opened_pages == 0, got {total_opened}")
    if total_remote <= 0:
        raise AssertionError(
            f"grouped_paged audit exercised 0 remote pages (window_size={student.cfg.window_size}, "
            f"page_size={student.cfg.page_size}, sink_tokens={student.cfg.sink_tokens}); "
            f"probe sequences must span > window_size + page_size same-doc tokens"
        )

    # B2: Evaluate BOTH certified FP64-trace path (matching reported eps_r!) AND deployed fast FP32 path!
    gp_eval_certified = evaluate_model_vs_teacher(
        teacher,
        student,
        probe_batches,
        uq=uq,
        lam_width=lam_width,
        attn_mode="grouped_paged",
        kl_chunk_tokens=kl_chunk_tokens,
        certified_attn_trace=True,
    )
    gp_eval_fast = evaluate_model_vs_teacher(
        teacher,
        student,
        probe_batches,
        uq=uq,
        lam_width=lam_width,
        attn_mode="grouped_paged",
        kl_chunk_tokens=kl_chunk_tokens,
        certified_attn_trace=False,
    )
    gp_cert = certify_transport_v70_streamed(
        teacher,
        student,
        probe_batches,
        uq,
        lam_width,
        attn_mode="grouped_paged",
    )
    if not gp_cert.all_certificates_valid:
        raise AssertionError(
            f"End-to-end grouped_paged master certificate FAILED with {gp_cert.total_violations} violations"
        )
    gp_details = getattr(gp_cert, "_grouped_paged_details", None)
    return {
        "mode": "grouped_paged",
        "strict_retrieval_validator_passed": True,
        "all_certificates_valid": bool(gp_cert.all_certificates_valid),
        "total_violations": int(gp_cert.total_violations),
        "sink_tokens": int(student.cfg.sink_tokens),
        "page_outliers": int(student.cfg.page_outliers),
        "window_size": int(student.cfg.window_size),
        "page_size": int(student.cfg.page_size),
        "page_open_tol": student.cfg.page_open_tol,
        "opened_pages": int(total_opened),
        "total_remote_pages": int(total_remote),
        "eps_r_max": float(gp_cert.eps_r_max),
        "eps_r_encloses_certified_path": True,
        "certified_path_vs_exact_max_l2": float(cert_vs_ex_max),
        "fast_vs_certified_max_l2": float(fast_vs_cert_max),
        "fast_path_vs_exact_max_l2": float(fast_vs_ex_max),
        "eps_r_fast_enclosure_max": float(eps_r_fast_max),
        "eps_r_fast_enclosure_valid": True,
        "deployed_trajectory_tracked": True,
        "macro_retrieval_eps_r": [float(x) for x in gp_cert.macro_retrieval_eps_r],
        "macro_retrieval_out_bounds": [float(x) for x in gp_cert.macro_retrieval_out_bounds],
        "eps_logit_max": float(gp_cert.eps_logit_max),
        "grouped_paged_cert": _to_jsonable(gp_details),
        "eval": gp_eval_certified,
        "eval_deployed_fast_path": gp_eval_fast,
    }


@torch.no_grad()
def run_o6_primal_dual_healing_diagnostic(
    teacher: mb70.QwenHybridTeacher,
    student: mb70.ChordV70Model,
    probe_batch: tuple[torch.Tensor, torch.Tensor],
    uq: torch.Tensor,
    lam_width: float,
    *,
    trust_budget_scale: float = 0.05,
    max_probe_tokens: int = 8,
    max_proj_dim: int = 16,
    max_ffn_cols: int = 16,
    frozen_spec: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Lean `o6_primal_dual_healing_lower_cert` on the final macro-block's `attn.mlp.down_proj`
    subspace using the ACTUAL executed `down_proj` input activation (captured via pre-hook),
    a validated finite-precision Higham rounding remainder enclosure `r2_fp_enclosure`, and
    frozen `(top_cols, budget)` across pre/post diagnostics (B10!)."""
    if bool(student.cfg.use_reversible_rails):
        raise ValueError(
            "run_o6_primal_dual_healing_diagnostic does not support use_reversible_rails=True because "
            "auxiliary reversible rails introduce post-down_proj nonlinearity (B10)"
        )

    t_device = next(teacher.parameters()).device
    s_device = next(student.parameters()).device
    teacher.eval()
    student.eval()

    input_ids, doc_ids = probe_batch
    t_logits, t_macros, *_ = _forward_logits_and_macro_outs(
        teacher, input_ids.to(device=t_device), doc_ids=doc_ids.to(device=t_device), need_macro_outs=True
    )
    del t_logits

    # Capture ACTUAL executed input tensor entering `student.macro_blocks[-1].attn.mlp.down_proj`!
    captured_down_in: list[torch.Tensor] = []
    down_mod = student.macro_blocks[-1].attn.mlp.down_proj

    def _pre_hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        captured_down_in.append(inp[0].detach().clone())

    handle = down_mod.register_forward_pre_hook(_pre_hook)
    try:
        s_logits, s_macros, *_ = _forward_logits_and_macro_outs(
            student, input_ids.to(device=s_device), doc_ids=doc_ids.to(device=s_device), need_macro_outs=True
        )
        del s_logits
    finally:
        handle.remove()

    if not captured_down_in:
        raise RuntimeError("Failed to capture actual down_proj input tensor via pre-hook")

    down_in_raw = captured_down_in[0]
    exec_dtype = down_mod.weight.dtype
    d_s = int(student.cfg.hidden_size)
    d_ff_s = int(
        student.cfg.ffn_size_for_layer(
            int(student.cfg.n_macro_blocks) - 1,
            int(student.cfg.delta_per_macro),
        )
    )
    if int(down_mod.weight.size(1)) != d_ff_s:
        raise AssertionError(
            f"O6 diagnostic final-layer down_proj in_features ({int(down_mod.weight.size(1))}) != "
            f"cfg.ffn_size_for_layer({int(student.cfg.n_macro_blocks) - 1}, "
            f"{int(student.cfg.delta_per_macro)}) ({d_ff_s})"
        )
    d_t = int(teacher.cfg.hidden_size)
    n_tok_all = int(s_macros[-1].numel()) // d_s
    n_tok = min(int(max_probe_tokens), n_tok_all)
    d_sub = min(int(max_proj_dim), d_s)

    with tr70._no_autocast_ctx():
        ht_tok = t_macros[-1].detach().reshape(-1, d_t)[:n_tok].to(device=s_device, dtype=torch.float64)
        hs_tok = s_macros[-1].detach().reshape(-1, d_s)[:n_tok].to(device=s_device, dtype=torch.float64)
        act_ffn = down_in_raw.detach().reshape(-1, d_ff_s)[:n_tok].to(device=s_device, dtype=torch.float64)
        uq64 = uq.detach().to(device=s_device, dtype=torch.float64)

        target_sub = (float(lam_width) * (ht_tok @ uq64))[:, :d_sub]
        hs_sub = hs_tok[:, :d_sub]
        residual_mat = hs_sub - target_sub
        residual_vec = residual_mat.reshape(-1)

        if frozen_spec is not None:
            top_cols = torch.tensor(frozen_spec["top_cols"], dtype=torch.long, device=s_device)
            budget_spec = float(frozen_spec["trust_budget_spectral"])
            k_cols = int(top_cols.numel())
        else:
            col_energy = (act_ffn * act_ffn).sum(dim=0)
            k_cols = min(int(max_ffn_cols), d_ff_s)
            top_cols = torch.topk(col_energy, k=k_cols, largest=True).indices
            w_down_sub = down_mod.weight.detach()[:d_sub, top_cols].to(device=s_device, dtype=torch.float64)
            w_op = float(torch.linalg.svdvals(w_down_sub).max().item()) if w_down_sub.numel() > 0 else 1.0
            budget_spec = max(1.0e-3, float(trust_budget_scale) * max(w_op, 1.0))

        act_sub = act_ffn[:, top_cols]  # [n_tok, k_cols]
        m_dim = n_tok * d_sub
        n_param = d_sub * k_cols
        j_blocks = torch.zeros((n_tok, d_sub, d_sub, k_cols), dtype=torch.float64, device=s_device)
        diag_r = torch.arange(d_sub, device=s_device)
        j_blocks[:, diag_r, diag_r, :] = act_sub.unsqueeze(1)
        j_mat = j_blocks.reshape(m_dim, n_param)

        # Sound Higham finite-precision rounding enclosure for `fl_exec(h_mid + (W + Delta) @ act) - (fl_exec(h_mid + W @ act) + J @ Delta)`!
        # Enforces conservative no-overflow over the ENTIRE spectral trust region `||Delta||_2 <= budget_spec` (B10!).
        g_dot = tr70._gamma_dtype(d_ff_s + 4, exec_dtype)
        u_exec = tr70._dtype_unit_roundoff(exec_dtype)
        tiny_exec = tr70._dtype_tiny(exec_dtype)
        if not math.isfinite(g_dot):
            raise ValueError(f"Unsupported exec_dtype={exec_dtype} for O6 finite-precision remainder enclosure")
        if (not math.isfinite(budget_spec)) or budget_spec <= 0.0:
            raise ValueError(f"O6 trust budget must be finite > 0, got {budget_spec!r}")
        if (
            (not bool(torch.isfinite(down_mod.weight.detach()).all().item()))
            or (not bool(torch.isfinite(down_in_raw).all().item()))
            or (not bool(torch.isfinite(hs_sub).all().item()))
            or (not bool(torch.isfinite(target_sub).all().item()))
        ):
            raise ValueError("Non-finite weights, activations, or residuals in O6 primal-dual diagnostic (B10)")

        fmax_exec = float(torch.finfo(exec_dtype).max)
        safe_max = 0.25 * fmax_exec

        w_rows_full = down_mod.weight.detach()[:d_sub, :].to(device=s_device, dtype=torch.float64)
        max_abs_w = float(w_rows_full.abs().max().item()) if w_rows_full.numel() > 0 else 0.0
        max_abs_act = float(act_ffn.abs().max().item()) if act_ffn.numel() > 0 else 0.0
        max_abs_hs = float(hs_sub.abs().max().item()) if hs_sub.numel() > 0 else 0.0
        # Worst-case partial-sum dot magnitude for ANY `||Delta||_2 <= budget_spec` via Cauchy-Schwarz per row/token:
        # `sum_c |Delta_{r,c}| * |act_{t,c}| <= ||Delta_r||_2 * ||act_sub[t]||_2 <= budget_spec * max_t ||act_sub[t]||_2`
        base_dot_abs_max = float((w_rows_full.abs() @ act_ffn.abs().transpose(0, 1)).max().item()) if (w_rows_full.numel() > 0 and act_ffn.numel() > 0) else 0.0
        max_act_sub_l2 = float(tr70._safe_vec_norm(act_sub, dim=1).max().item()) if act_sub.numel() > 0 else 0.0
        delta_dot_abs_ub = budget_spec * max_act_sub_l2
        max_perturbed_w_ub = max_abs_w + budget_spec
        max_perturbed_dot_ub = base_dot_abs_max + delta_dot_abs_ub
        # Residual sum `h_mid + (W + Delta) @ act` where `|h_mid| <= |hs_last| + |W| @ |act|`
        max_perturbed_resid_ub = max_abs_hs + 2.0 * base_dot_abs_max + delta_dot_abs_ub

        w_abs_norm_f = float(torch.linalg.matrix_norm(w_rows_full.abs(), ord="fro").item())
        act_full_norm_f = float(torch.linalg.matrix_norm(act_ffn.abs(), ord="fro").item())
        act_sub_norm_f = float(torch.linalg.matrix_norm(act_sub.abs(), ord="fro").item())
        hs_sub_norm_f = float(torch.linalg.vector_norm(hs_sub).item())
        delta_frob_ub = math.sqrt(float(min(d_sub, k_cols))) * budget_spec

        # Outward-enclosed rounding remainder covering both pre-perturbation & post-perturbation FP contraction + cast + residual sum
        r2_fp_enclosure = (
            2.0 * g_dot * (w_abs_norm_f * act_full_norm_f)
            + (g_dot + 2.0 * u_exec) * (delta_frob_ub * act_sub_norm_f)
            + 4.0 * u_exec * (hs_sub_norm_f + budget_spec * act_sub_norm_f)
            + float(n_tok * d_sub * (d_ff_s + 4)) * tiny_exec
        ) * (1.0 + 16.0 * tr70._dtype_unit_roundoff(torch.float64))

        no_overflow_checks = (
            ("max_perturbed_weight_ub", max_perturbed_w_ub),
            ("max_abs_act", max_abs_act),
            ("max_perturbed_dot_ub", max_perturbed_dot_ub),
            ("max_perturbed_resid_ub", max_perturbed_resid_ub),
            ("r2_fp_enclosure", r2_fp_enclosure),
        )
        for chk_name, chk_val in no_overflow_checks:
            if (not math.isfinite(chk_val)) or chk_val > safe_max:
                raise ValueError(
                    f"O6 trust region fails conservative no-overflow check for {exec_dtype}: "
                    f"{chk_name}={chk_val:.3e} > 0.25*fmax={safe_max:.3e} "
                    f"(budget_spec={budget_spec:.3e}); reduce --o6-trust-budget-scale (B10)"
                )

        groups = [
            tr70.HealingGroupSpec(
                name="last_macro_attn_mlp_down_proj_sub",
                jacobian=j_mat,
                budget=budget_spec,
                norm_type="spectral",
                block_shape=(d_sub, k_cols),
            )
        ]
        diag = tr70.certify_o6_primal_dual_healing(
            residual_vec,
            groups,
            r2_remainder=r2_fp_enclosure,
            n_dual_steps=100,
            n_primal_fw_steps=60,
        )
    eps_tol = 1.0e-9 * max(1.0, diag.current_residual_l2)
    if diag.dual_lower_lin > diag.primal_upper_lin + eps_tol:
        raise AssertionError(
            f"O6 primal-dual violation: dual_lower_lin={diag.dual_lower_lin} > primal_upper_lin={diag.primal_upper_lin}"
        )
    if diag.primal_upper_lin > diag.current_residual_l2 + eps_tol:
        raise AssertionError(
            f"O6 primal-dual violation: primal_upper_lin={diag.primal_upper_lin} > current={diag.current_residual_l2}"
        )

    out_spec = {
        "top_cols": [int(c) for c in top_cols.detach().cpu().tolist()],
        "trust_budget_spectral": float(budget_spec),
    }
    out_report = {
        "scope": "frozen_input_last_macro_down_proj_subspace_fp_enclosed",
        "compute_device": str(s_device),
        "diagnosis": str(diag.diagnosis),
        "current_residual_l2": float(diag.current_residual_l2),
        "dual_lower_lin": float(diag.dual_lower_lin),
        "dual_lower_nl": float(diag.dual_lower_nl),
        "primal_upper_lin": float(diag.primal_upper_lin),
        "primal_upper_nl": float(diag.primal_upper_nl),
        "primal_dual_gap": float(diag.primal_dual_gap),
        "r2_fp_enclosure": float(r2_fp_enclosure),
        "trust_budget_spectral": float(budget_spec),
        "no_overflow_trust_region_verified": True,
        "max_perturbed_accum_ub": float(max_perturbed_resid_ub),
        "exec_dtype_safe_max": float(safe_max),
        "frozen_subspace_reused": bool(frozen_spec is not None),
        "probe_tokens": int(n_tok),
        "proj_dim": int(d_sub),
        "ffn_cols": int(k_cols),
        "primal_dual_bracket_valid": True,
    }
    del t_macros, s_macros, captured_down_in, down_in_raw, ht_tok, hs_tok, act_ffn, uq64
    del target_sub, hs_sub, residual_mat, residual_vec, top_cols, act_sub, j_blocks, j_mat, w_rows_full, groups, diag
    return out_report, out_spec


# ============================================================================
# SECTION 8: Matched Guarded O6 Healing Loop (B1, B4, B6, B8, A1, A4)
# ============================================================================


_FP16_SCALER_MIN_SCALE: float = 1.0
_FP16_SCALER_MAX_SCALE: float = float(2**24)


class _DynamicFP16LossScaler:
    """Self-contained dynamic FP16 loss scaler compatible with `ChunkedVocabO6Optimizer` (B2!).

    Avoids PyTorch `GradScaler.unscale_`/`update()` optimizer-registration assertion failures
    while providing exact dynamic scaling, full-group unscaling & finiteness checks, and
    backoff/growth updates.
    """

    def __init__(
        self,
        init_scale: float = 512.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 200,
        min_scale: float = _FP16_SCALER_MIN_SCALE,
        max_scale: float = _FP16_SCALER_MAX_SCALE,
    ) -> None:
        if isinstance(min_scale, bool) or (not math.isfinite(float(min_scale))) or float(min_scale) <= 0.0:
            raise ValueError(f"min_scale must be finite > 0, got {min_scale!r}")
        if isinstance(max_scale, bool) or (not math.isfinite(float(max_scale))) or float(max_scale) < float(min_scale):
            raise ValueError(f"max_scale must be finite >= min_scale ({min_scale!r}), got {max_scale!r}")
        if (
            isinstance(init_scale, bool)
            or (not math.isfinite(float(init_scale)))
            or not (float(min_scale) <= float(init_scale) <= float(max_scale))
        ):
            raise ValueError(
                f"init_scale must satisfy min_scale ({min_scale!r}) <= init_scale <= max_scale ({max_scale!r}), got {init_scale!r} (B5)"
            )
        if isinstance(growth_factor, bool) or (not math.isfinite(float(growth_factor))) or float(growth_factor) <= 1.0:
            raise ValueError(f"growth_factor must be finite > 1, got {growth_factor!r}")
        if isinstance(backoff_factor, bool) or (not math.isfinite(float(backoff_factor))) or not (0.0 < float(backoff_factor) < 1.0):
            raise ValueError(f"backoff_factor must lie in (0, 1), got {backoff_factor!r}")
        if isinstance(growth_interval, bool) or (not isinstance(growth_interval, int)) or growth_interval <= 0:
            raise ValueError(f"growth_interval must be an int > 0, got {growth_interval!r}")
        self._scale = float(init_scale)
        self._growth_factor = float(growth_factor)
        self._backoff_factor = float(backoff_factor)
        self._growth_interval = int(growth_interval)
        self._min_scale = float(min_scale)
        self._max_scale = float(max_scale)
        self._growth_tracker = 0

    def get_scale(self) -> float:
        return self._scale

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss * self._scale

    @torch.no_grad()
    def unscale_and_check_finite(self, opt: ChunkedVocabO6Optimizer) -> bool:
        # Validate ALL optimizer buffers (treating active grads as writable) BEFORE in-place unscaling (B5!)
        opt.validate_buffers_preflight(grads_writable=True)
        inv_scale = 1.0 / self._scale
        found_inf = False
        for g in opt.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    p.grad.mul_(inv_scale)
                    if not bool(torch.isfinite(p.grad).all().item()):
                        found_inf = True
        return found_inf

    def update(self, found_inf: bool) -> None:
        if found_inf:
            self._scale = max(self._min_scale, self._scale * self._backoff_factor)
            self._growth_tracker = 0
        else:
            self._growth_tracker += 1
            if self._growth_tracker >= self._growth_interval:
                self._scale = min(self._max_scale, self._scale * self._growth_factor)
                self._growth_tracker = 0


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return float(base_lr)
    if warmup_steps > 0 and step < warmup_steps:
        return float(base_lr) * float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(base_lr) * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_val)


def run_guarded_o6_healing(
    *,
    arm_name: str,
    teacher: mb70.QwenHybridTeacher,
    student: mb70.ChordV70Model,
    uq: torch.Tensor,
    lam_width: float,
    heal_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    val_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    heal_steps: int,
    base_lr: float,
    base_wd: float,
    rms_floor: float,
    guard_gamma: float,
    norm_box_bound: float,
    kl_weight: float,
    hidden_mse_weight: float,
    ce_weight: float,
    grad_accum: int,
    eval_every: int,
    kl_chunk_tokens: int,
    vocab_row_chunk: int,
    amp_dtype: torch.dtype | None,
    fp16_vocab_weights: bool = False,
    freeze_vocab_in_healing: bool = False,
    o6_no_host_sync: bool | None = None,
    o6_ns_cadence: int = 1,
    o6_fp32_ns: bool = False,
    o6_bf16_ns: bool = False,
    o6_ns_iters: int = 7,
    fp16_init_scale: float = 512.0,
    max_consecutive_scaler_skips: int = 8,
    val_scored_utf8_bytes: int | None = None,
    fail_on_skip: bool = True,
    use_megakernel: bool = False,
    use_megakernel_explicit: bool = False,
    detach_model_on_exit: bool = True,
) -> dict[str, Any]:
    """Run Guarded `ChunkedVocabO6Optimizer` healing on `student` against live `teacher`
    with ZERO `S_states` retention, streamed LM-head KL+CE backward, same-doc masked CE,
    optional CUDA FP16 Tensor-Core mixed precision + native FP16 vocab weights (`#535`) +
    optional `--freeze-vocab-in-healing` (`#549`), bounded dynamic scaler backoff (`init_scale=512.0`),
    exact `4.0 B/param` state, and `0` AdamW groups."""
    if (
        isinstance(fp16_init_scale, bool)
        or (not math.isfinite(float(fp16_init_scale)))
        or not (_FP16_SCALER_MIN_SCALE <= float(fp16_init_scale) <= _FP16_SCALER_MAX_SCALE)
    ):
        raise ValueError(
            f"arm={arm_name}: fp16_init_scale must lie in [{_FP16_SCALER_MIN_SCALE}, {_FP16_SCALER_MAX_SCALE}], got {fp16_init_scale!r} (B5)"
        )
    if o6_no_host_sync is not None and (not isinstance(o6_no_host_sync, bool)):
        raise ValueError(f"arm={arm_name}: o6_no_host_sync must be bool or None, got {o6_no_host_sync!r}")
    if isinstance(o6_ns_cadence, bool) or (not isinstance(o6_ns_cadence, int)) or o6_ns_cadence < 1:
        raise ValueError(f"arm={arm_name}: o6_ns_cadence must be int >= 1, got {o6_ns_cadence!r}")
    if not isinstance(o6_fp32_ns, bool):
        raise ValueError(f"arm={arm_name}: o6_fp32_ns must be bool, got {o6_fp32_ns!r}")
    if not isinstance(o6_bf16_ns, bool):
        raise ValueError(f"arm={arm_name}: o6_bf16_ns must be bool, got {o6_bf16_ns!r}")
    if isinstance(o6_ns_iters, bool) or (not isinstance(o6_ns_iters, int)) or o6_ns_iters < 1:
        raise ValueError(f"arm={arm_name}: o6_ns_iters must be int >= 1, got {o6_ns_iters!r}")
    t_device = next(teacher.parameters()).device
    s_device = next(student.parameters()).device
    teacher.eval()

    init_norm_max = _max_abs_rmsnorm_gain(student)
    casted_vocab_orig: list[tuple[nn.Parameter, torch.dtype]] = []
    pre_step1_vocab_orig_cpu: dict[int, torch.Tensor] = {}
    frozen_vocab_orig: list[tuple[nn.Parameter, bool]] = []
    opt: ChunkedVocabO6Optimizer | None = None
    groups: list[dict[str, Any]] | None = None
    mk70_mod: Any | None = None
    mk_heal_info: dict[str, Any] | None = None
    mk_heal_attached = False
    mk_heal_active_runtime = False
    opt_ref_local: Any | None = None

    try:
        # 1. Atomic native FP16 vocab weight cast INSIDE outermost try/finally (validate & stage ALL before mutating ANY, B4/F1!)
        # Retain deduplicated CPU FP32 backups throughout frozen healing (and until Step 1 commits for trainable vocab)
        # so frozen healing and any pre-Step-1 abort restore bit-exact original FP32 mantissa bits (F1!).
        if bool(fp16_vocab_weights):
            seen_vp: set[int] = set()
            staged_casts: list[tuple[nn.Parameter, torch.dtype, torch.Tensor, torch.Tensor]] = []
            with torch.no_grad():
                for p_v in (student.embed_tokens.weight, student.lm_head.weight):
                    if id(p_v) in seen_vp:
                        continue
                    seen_vp.add(id(p_v))
                    if p_v.dtype != torch.float16:
                        max_abs_v = float(p_v.detach().abs().max().item()) if p_v.numel() > 0 else 0.0
                        if (not math.isfinite(max_abs_v)) or max_abs_v > 65504.0:
                            raise ValueError(
                                f"arm={arm_name}: cannot cast vocab weight to FP16 safely (max_abs={max_abs_v!r} > 65504.0)"
                            )
                        cast_v = p_v.detach().to(dtype=torch.float16)
                        if not bool(torch.isfinite(cast_v).all().item()):
                            raise ValueError(f"arm={arm_name}: vocab weight became non-finite after cast to FP16")
                        orig_cpu = p_v.detach().to(device="cpu", copy=True)
                        staged_casts.append((p_v, p_v.dtype, cast_v, orig_cpu))
                for p_v, orig_dt, cast_v, orig_cpu in staged_casts:
                    pre_step1_vocab_orig_cpu[id(p_v)] = orig_cpu
                    p_v.grad = None
                    p_v.data = cast_v
                    casted_vocab_orig.append((p_v, orig_dt))
            del staged_casts
            if s_device.type == "cuda":
                torch.cuda.empty_cache()

        # 2. Optional vocab freeze INSIDE outermost try/finally (`#549`, frees ~2.5 GiB vocab grad+O6 state on T4!)
        if bool(freeze_vocab_in_healing):
            seen_frz: set[int] = set()
            for p_v in (student.embed_tokens.weight, student.lm_head.weight):
                if id(p_v) in seen_frz:
                    continue
                seen_frz.add(id(p_v))
                frozen_vocab_orig.append((p_v, bool(p_v.requires_grad)))
                p_v.grad = None
                p_v.requires_grad_(False)

        groups = build_v70_atg_param_groups(
            student,
            base_lr=base_lr,
            base_wd=base_wd,
            norm_box_bound=norm_box_bound,
        )
        opt = ChunkedVocabO6Optimizer(
            groups,
            lr=base_lr,
            weight_decay=base_wd,
            rms_floor=rms_floor,
            guard_gamma=guard_gamma,
            fast_mode=(s_device.type == "cuda"),
            vocab_row_chunk=vocab_row_chunk,
            no_host_sync=o6_no_host_sync,
            ns_cadence=int(o6_ns_cadence),
            fp32_ns=bool(o6_fp32_ns),
            bf16_ns=bool(o6_bf16_ns),
            ns_iters=int(o6_ns_iters),
        )
        if bool(use_megakernel) and s_device.type == "cuda":
            mk70_mod = _import_v70_megakernel()
            mk_heal_info = mk70_mod.enable_chord_v70_megakernel(student, optimizer=opt, fast_train=True)
            mk_heal_attached = True
        elif bool(use_megakernel_explicit) and s_device.type == "cuda":
            raise RuntimeError(
                f"Explicit --use-megakernel requested for Stage 6 healing ({arm_name}) with use_megakernel=False (B6)"
            )

        if mk_heal_attached:
            mk_heal_active_runtime = _verify_megakernel_enable_result(
                mk_heal_info,
                model=student,
                explicit=bool(use_megakernel_explicit),
                expect_model_hooks=True,
                expect_optimizer=True,
                context=f"Stage 6 healing ({arm_name})",
            )
        # Full CUDA VRAM budget check covering Phase A & cumulative Phase B on BOTH accelerated and fallback paths (B1, B2, F2!)
        _check_cuda_healing_fallback_vram(
            teacher,
            student,
            heal_batches,
            s_device,
            megakernel_active_runtime=mk_heal_active_runtime,
            kl_chunk_tokens=kl_chunk_tokens,
            vocab_row_chunk=vocab_row_chunk,
            amp_dtype=amp_dtype,
            fp16_vocab_weights=bool(fp16_vocab_weights),
            freeze_vocab_in_healing=bool(freeze_vocab_in_healing),
            param_groups=groups,
        )
        uq_dev = uq.to(device=s_device, dtype=torch.float32)
        n_macros = int(student.cfg.n_macro_blocks)
        n_pool = len(heal_batches)
        if n_pool == 0:
            raise ValueError("heal_batches cannot be empty")
        warmup_steps = max(1, heal_steps // 10) if heal_steps >= 10 else 0

        _reset_gpu_peak_vram(s_device)
        t_start = time.perf_counter()

        eval0 = evaluate_model_vs_teacher(
            teacher,
            student,
            val_batches,
            uq=uq,
            lam_width=lam_width,
            kl_chunk_tokens=kl_chunk_tokens,
            val_scored_utf8_bytes=val_scored_utf8_bytes,
        )
        trajectory: list[dict[str, Any]] = [{
            "step": 0,
            "lr": float(base_lr),
            "val_nll": eval0["val_nll"],
            "val_ppl": eval0["val_ppl"],
            "val_ppl_overflow": eval0["val_ppl_overflow"],
            "teacher_student_kl_mean": eval0["teacher_student_kl_mean"],
            "top1_agreement": eval0["top1_agreement"],
            "macro_hidden_rel_err_mean": eval0.get("macro_hidden_rel_err_mean", 0.0),
        }]

        tokens_processed = 0
        step_losses: list[dict[str, float]] = []
        consumed_batch_indices: list[int] = []
        committed_updates = 0
        scaler_skips = 0
        o6_skips = 0
        step1_segconj_m3_grad_count = 0
        step1_segconj_m3_grad_min = 0.0
        step1_segconj_m3_grad_max = 0.0

        use_amp = (amp_dtype is not None) and (s_device.type == "cuda")
        use_scaler = use_amp and (amp_dtype == torch.float16)
        scaler = (
            _DynamicFP16LossScaler(
                init_scale=float(fp16_init_scale),
                growth_interval=200,
                min_scale=_FP16_SCALER_MIN_SCALE,
                max_scale=_FP16_SCALER_MAX_SCALE,
            )
            if use_scaler
            else None
        )

        for step in range(1, heal_steps + 1):
            student.train()
            cur_lr = _cosine_lr(step - 1, heal_steps, base_lr, warmup_steps)
            opt.update_scheduled_lr_and_wd(cur_lr)

            step_batch_indices = [((step - 1) * grad_accum + micro) % n_pool for micro in range(grad_accum)]
            window_total_tokens = sum(int(heal_batches[b_i][0].numel()) for b_i in step_batch_indices)
            if window_total_tokens <= 0:
                raise RuntimeError(f"Healing accumulation window at arm={arm_name} step={step} has zero tokens")
            window_valid_ce_targets = 0
            if ce_weight > 0.0:
                for b_i in step_batch_indices:
                    _in_w, doc_w = heal_batches[b_i]
                    if doc_w.size(1) > 1:
                        window_valid_ce_targets += int(doc_w[:, 1:].eq(doc_w[:, :-1]).sum().item())
                if window_valid_ce_targets <= 0:
                    raise RuntimeError(
                        f"Healing accumulation window at arm={arm_name} step={step} has zero valid same-doc CE targets (B4)"
                    )

            consec_scaler_skips = 0
            while True:
                opt.zero_grad(set_to_none=True)
                kl_acc = 0.0
                hmse_acc = 0.0
                ce_acc = 0.0
                tot_acc = 0.0

                for b_idx in step_batch_indices:
                    input_ids, doc_ids = heal_batches[b_idx]
                    n_tok_m = int(input_ids.numel())
                    tok_weight = float(n_tok_m) / float(window_total_tokens)

                    with torch.no_grad():
                        t_h_post, t_macros, *_ = _forward_hidden_and_macro_outs(
                            teacher,
                            input_ids.to(device=t_device),
                            doc_ids=doc_ids.to(device=t_device),
                            need_macro_outs=(hidden_mse_weight > 0.0),
                        )
                        t_macro_targets = [
                            (float(lam_width) * (t_macros[m].to(device=s_device, dtype=torch.float32) @ uq_dev)).detach()
                            for m in range(n_macros)
                        ] if hidden_mse_weight > 0.0 else []
                        del t_macros

                    s_in = input_ids.to(device=s_device)
                    s_doc = doc_ids.to(device=s_device)
                    amp_ctx = (
                        torch.amp.autocast(device_type=s_device.type, dtype=amp_dtype, enabled=True)
                        if use_amp
                        else contextlib.nullcontext()
                    )
                    with amp_ctx:
                        s_h_post, s_macros, *_ = _forward_hidden_and_macro_outs(
                            student,
                            s_in,
                            doc_ids=s_doc,
                            need_macro_outs=(hidden_mse_weight > 0.0),
                        )

                    # Streamed chunked LM-head KL + same-doc CE backward (B2-pilot!):
                    # NEVER materializes `[B, T, V]` logits or retains per-chunk `log_softmax` activations
                    # across chunks -> constant `O(kl_chunk_tokens * V)` VRAM even at `B=4, T=512, V=248,320`!
                    kl_sum_micro = 0.0
                    ce_sum_micro = 0.0
                    s_h_grad: torch.Tensor | None = None
                    need_logit_loss = (kl_weight > 0.0) or (ce_weight > 0.0)
                    if need_logit_loss:
                        bsz_m, seq_m = int(s_in.size(0)), int(s_in.size(1))
                        targets_flat: torch.Tensor | None = None
                        if ce_weight > 0.0:
                            targets_full = torch.full((bsz_m, seq_m), -100, dtype=torch.long, device=s_device)
                            if seq_m > 1:
                                same_doc_m = s_doc[:, 1:].eq(s_doc[:, :-1])
                                targets_full[:, :-1] = s_in[:, 1:].masked_fill(~same_doc_m, -100)
                            targets_flat = targets_full.reshape(-1)
                            del targets_full

                        t_h_flat = t_h_post.detach().reshape(-1, t_h_post.size(-1))
                        s_h_leaf = s_h_post.detach().requires_grad_(True)
                        s_h_leaf_flat = s_h_leaf.reshape(-1, s_h_leaf.size(-1))
                        chunk_sz = max(1, int(kl_chunk_tokens))

                        for start in range(0, n_tok_m, chunk_sz):
                            end = min(n_tok_m, start + chunk_sz)
                            with torch.no_grad():
                                zt_c = teacher.lm_head(t_h_flat[start:end]).to(device=s_device, dtype=torch.float32)
                            with amp_ctx:
                                h_lm_in = s_h_leaf_flat[start:end]
                                if (not use_amp) and h_lm_in.dtype != student.lm_head.weight.dtype:
                                    h_lm_in = h_lm_in.to(dtype=student.lm_head.weight.dtype)
                                zs_c = student.lm_head(h_lm_in)

                            with torch.amp.autocast(device_type=s_device.type, enabled=False):
                                zs_f = zs_c.to(dtype=torch.float32)
                                chunk_loss = torch.zeros((), device=s_device, dtype=torch.float32)
                                if kl_weight > 0.0:
                                    # KL ALWAYS computed over ALL [B, T] tokens (decoupled from ce_weight, A4!)
                                    log_pt = F.log_softmax(zt_c, dim=-1)
                                    log_ps = F.log_softmax(zs_f, dim=-1)
                                    pt = log_pt.exp()
                                    kl_c_sum = (pt * (log_pt - log_ps)).sum(dim=-1).clamp_min(0.0).sum()
                                    chunk_loss = chunk_loss + (tok_weight * float(kl_weight) / float(n_tok_m)) * kl_c_sum
                                    kl_sum_micro += float(kl_c_sum.detach().item())
                                    del log_pt, log_ps, pt, kl_c_sum
                                if ce_weight > 0.0 and targets_flat is not None:
                                    tgt_c = targets_flat[start:end]
                                    if bool((tgt_c != -100).any().item()):
                                        # Global accumulation-window denominator (B4!)
                                        ce_c_sum = F.cross_entropy(zs_f, tgt_c, ignore_index=-100, reduction="sum")
                                        chunk_loss = chunk_loss + (float(ce_weight) / float(window_valid_ce_targets)) * ce_c_sum
                                        ce_sum_micro += float(ce_c_sum.detach().item())
                                        del ce_c_sum

                            if not bool(torch.isfinite(chunk_loss).item()):
                                raise RuntimeError(
                                    f"Non-finite streamed chunk healing loss at arm={arm_name} step={step}: {chunk_loss.item()!r}"
                                )
                            if chunk_loss.requires_grad:
                                if scaler is not None:
                                    scaler.scale(chunk_loss).backward()
                                else:
                                    chunk_loss.backward()
                            del zt_c, zs_c, zs_f, chunk_loss

                        s_h_grad = s_h_leaf.grad
                        del t_h_flat, s_h_leaf, s_h_leaf_flat, targets_flat

                    kl_loss_val = (kl_sum_micro / float(n_tok_m)) if kl_weight > 0.0 else 0.0
                    ce_contrib_val = (ce_sum_micro / float(window_valid_ce_targets)) if ce_weight > 0.0 else 0.0

                    with torch.amp.autocast(device_type=s_device.type, enabled=False):
                        if hidden_mse_weight > 0.0:
                            h_mse_terms = []
                            for m in range(n_macros):
                                hs_m = s_macros[m].float()
                                tgt_m = t_macro_targets[m]
                                denom = (tgt_m * tgt_m).mean().clamp_min(1.0e-6)
                                h_mse_terms.append(F.mse_loss(hs_m, tgt_m) / denom)
                            h_mse = torch.stack(h_mse_terms).mean()
                            hmse_scaled: torch.Tensor | None = tok_weight * float(hidden_mse_weight) * h_mse
                            hmse_val = float(h_mse.detach().item())
                            if not bool(torch.isfinite(hmse_scaled).item()):
                                raise RuntimeError(
                                    f"Non-finite hidden MSE healing loss at arm={arm_name} step={step}: {hmse_scaled.item()!r}"
                                )
                        else:
                            hmse_scaled = None
                            hmse_val = 0.0

                    tot_micro_val = (
                        tok_weight * float(kl_weight) * kl_loss_val
                        + tok_weight * float(hidden_mse_weight) * hmse_val
                        + float(ce_weight) * ce_contrib_val
                    )
                    if not math.isfinite(tot_micro_val):
                        raise RuntimeError(f"Non-finite total healing loss at arm={arm_name} step={step}: {tot_micro_val!r}")

                    # Single combined backbone backward pass (`s_h_grad` already scaled ONCE by `scaler` if active!)
                    bwd_tensors: list[torch.Tensor] = []
                    bwd_grads: list[torch.Tensor | None] = []
                    if s_h_grad is not None:
                        bwd_tensors.append(s_h_post)
                        bwd_grads.append(s_h_grad)
                    if hmse_scaled is not None and hmse_scaled.requires_grad:
                        bwd_tensors.append(scaler.scale(hmse_scaled) if scaler is not None else hmse_scaled)
                        bwd_grads.append(None)
                    if bwd_tensors:
                        torch.autograd.backward(bwd_tensors, bwd_grads)

                    kl_acc += tok_weight * kl_loss_val
                    hmse_acc += tok_weight * hmse_val
                    ce_acc += ce_contrib_val
                    tot_acc += tot_micro_val

                    # Release per-microbatch activations & teacher targets immediately (B1, B2-pilot!)
                    del t_h_post, t_macro_targets, s_h_post, s_h_grad, s_macros, hmse_scaled, bwd_tensors, bwd_grads

                # Defragment cached backward blocks before permanent O6 momentum / wide Point C/D `core_opt.step()`
                if s_device.type == "cuda" and (step == 1 or int(student.cfg.hidden_size) >= 640):
                    torch.cuda.empty_cache()

                # Track FP16 scaler overflow backoffs separately from O6 nonfinite skips (#535!)
                if scaler is not None:
                    found_inf = scaler.unscale_and_check_finite(opt)
                    if found_inf:
                        scaler_skips += 1
                        consec_scaler_skips += 1
                        prev_sc = scaler.get_scale()
                        scaler.update(found_inf=True)
                        opt.zero_grad(set_to_none=True)
                        if consec_scaler_skips > int(max_consecutive_scaler_skips) or prev_sc <= scaler._min_scale:
                            raise RuntimeError(
                                f"FP16 loss-scaler overflow did not recover after {consec_scaler_skips} consecutive backoff(s) "
                                f"(scale={prev_sc:.1f} -> {scaler.get_scale():.1f}) at arm={arm_name} step={step} (#535)"
                            )
                        # Retry this exact step at backed-off scale (logged in scaler_skips, 0 weight corruption!)
                        continue
                break

            # Record committed batch sequence & Step-1 SegConjConv4SiLU m3 gradient audit (B8!)
            for b_idx in step_batch_indices:
                consumed_batch_indices.append(int(b_idx))
                tokens_processed += int(heal_batches[b_idx][0].numel())

            if step == 1:
                seg_grads: list[float] = []
                for mod in student.modules():
                    if isinstance(mod, mb70.SegConjConv4SiLU):
                        gm = 0.0 if mod.m3.grad is None else float(mod.m3.grad.detach().abs().max().item())
                        seg_grads.append(gm)
                step1_segconj_m3_grad_count = len(seg_grads)
                step1_segconj_m3_grad_min = min(seg_grads) if seg_grads else 0.0
                step1_segconj_m3_grad_max = max(seg_grads) if seg_grads else 0.0

            step_committed = opt.step()
            if not step_committed:
                o6_skips += 1
                if scaler is not None:
                    scaler.update(found_inf=True)
                if fail_on_skip:
                    raise RuntimeError(
                        f"O6 nonfinite skip at arm={arm_name} step={step}; refusing unmatched update count (B6)"
                    )
            else:
                committed_updates += 1
                if committed_updates == 1 and pre_step1_vocab_orig_cpu and (not bool(freeze_vocab_in_healing)):
                    # Release pre-Step-1 CPU backup once trainable vocab has committed an update;
                    # retain throughout frozen healing so exit restores bit-exact original FP32 bits (F1!).
                    pre_step1_vocab_orig_cpu.clear()
                if scaler is not None:
                    scaler.update(found_inf=False)

            step_losses.append({
                "step": float(step),
                "loss": tot_acc,
                "kl_loss": kl_acc,
                "hidden_rel_mse": hmse_acc,
                "ce_loss": ce_acc,
            })

            # Clear gradients BEFORE entering validation so grad buffers + val tensors never overlap (B1!)
            opt.zero_grad(set_to_none=True)

            if (step % max(1, int(eval_every)) == 0) or (step == heal_steps):
                ev = evaluate_model_vs_teacher(
                    teacher,
                    student,
                    val_batches,
                    uq=uq,
                    lam_width=lam_width,
                    kl_chunk_tokens=kl_chunk_tokens,
                    val_scored_utf8_bytes=val_scored_utf8_bytes,
                )
                trajectory.append({
                    "step": int(step),
                    "lr": float(cur_lr),
                    "val_nll": ev["val_nll"],
                    "val_ppl": ev["val_ppl"],
                    "val_ppl_overflow": ev["val_ppl_overflow"],
                    "teacher_student_kl_mean": ev["teacher_student_kl_mean"],
                    "top1_agreement": ev["top1_agreement"],
                    "macro_hidden_rel_err_mean": ev.get("macro_hidden_rel_err_mean", 0.0),
                })

        if s_device.type == "cuda":
            torch.cuda.synchronize(s_device)
        wall_s = time.perf_counter() - t_start
        peak_vram_mb = _gpu_peak_vram_mb(s_device)
        state_audit = opt.persistent_state_bytes()
        final_norm_max = _max_abs_rmsnorm_gain(student)
        teacher_zero_grad = all(p.grad is None for p in teacher.parameters())
        params_finite = _all_params_finite(student)
        scaler_final_scale = None if scaler is None else float(scaler.get_scale())
    finally:
        try:
            if mk_heal_attached and mk70_mod is not None:
                # Preserve caller's student hook ownership when `detach_model_on_exit=False` (A2!),
                # while ALWAYS detaching optimizer hooks so `opt_ref() is None` stays leak-free!
                mk70_mod.disable_chord_v70_megakernel(student if detach_model_on_exit else None, optimizer=opt)
        finally:
            # Unconditionally clear all student `.grad` buffers BEFORE restoring FP32 vocab weights
            # so exceptional exit NEVER leaves FP32 params holding FP16 grads (B4!)
            for p_s in student.parameters():
                p_s.grad = None
            opt_ref_local = weakref.ref(opt) if opt is not None else None
            opt = None
            groups = None
            gc.collect()
            if s_device.type == "cuda":
                torch.cuda.empty_cache()
            # Unconditionally restore native FP16 vocab weights & frozen requires_grad AFTER freeing O6 state (B4, F1, #549!)
            try:
                if casted_vocab_orig:
                    with torch.no_grad():
                        for p_v, orig_dt in casted_vocab_orig:
                            p_v.grad = None
                            orig_cpu = pre_step1_vocab_orig_cpu.get(id(p_v))
                            if orig_cpu is not None:
                                # Bit-exact original FP32 mantissa restoration for frozen vocab or pre-Step-1 abort (F1!)
                                p_v.data = orig_cpu.to(device=p_v.device, dtype=orig_dt, copy=True)
                            else:
                                p_v.data = p_v.detach().to(dtype=orig_dt)
                    if s_device.type == "cuda":
                        torch.cuda.empty_cache()
            finally:
                pre_step1_vocab_orig_cpu.clear()
                for p_v, orig_rg in frozen_vocab_orig:
                    p_v.requires_grad_(orig_rg)

    if int(state_audit["adamw_groups"]) != 0:
        raise AssertionError(f"Expected 0 AdamW groups, got {state_audit['adamw_groups']}")
    if heal_steps > 0:
        if committed_updates != heal_steps:
            raise AssertionError(f"arm={arm_name}: committed_updates={committed_updates} != heal_steps={heal_steps}")
        if int(state_audit["allocated_params"]) != int(state_audit["total_params"]):
            raise AssertionError(
                f"Expected all trainable params allocated in O6 state: "
                f"allocated={state_audit['allocated_params']} != total={state_audit['total_params']}"
            )
        b_per_p = float(state_audit["bytes_per_allocated_param"])
        if abs(b_per_p - 4.0) > 1.0e-9:
            raise AssertionError(f"Expected exact 4.0 B/param O6 persistent state, got {b_per_p}")
        if final_norm_max > float(norm_box_bound) + 1.0e-4:
            raise AssertionError(
                f"RMSNorm box bound violated after O6 step: max_abs={final_norm_max} > bound={norm_box_bound}"
            )
        if (
            step1_segconj_m3_grad_count <= 0
            or (not math.isfinite(step1_segconj_m3_grad_min))
            or step1_segconj_m3_grad_min <= 0.0
        ):
            raise AssertionError(
                f"arm={arm_name}: SegConjConv4SiLU 3rd branch m3 grad was zero/nonfinite on >=1 bank at Step 1 "
                f"(count={step1_segconj_m3_grad_count}, min={step1_segconj_m3_grad_min:.3e}, max={step1_segconj_m3_grad_max:.3e}, B8)!"
            )
    if not teacher_zero_grad:
        raise AssertionError("Teacher accumulated unexpected gradients during healing!")
    if not params_finite:
        raise AssertionError(f"Student arm={arm_name} has non-finite parameters after healing!")

    opt_released = True if opt_ref_local is None else (opt_ref_local() is None)

    return {
        "arm": arm_name,
        "attempted_steps": int(heal_steps),
        "committed_updates": int(committed_updates),
        "scaler_skips": int(scaler_skips),
        "scaler_init_scale": float(fp16_init_scale) if use_scaler else None,
        "scaler_final_scale": scaler_final_scale,
        "amp_dtype": "none" if amp_dtype is None else str(amp_dtype),
        "fp16_vocab_weights": bool(fp16_vocab_weights),
        "freeze_vocab_in_healing": bool(freeze_vocab_in_healing),
        "o6_nonfinite_skips": int(o6_skips),
        "consumed_batch_indices": consumed_batch_indices,
        "step1_segconj_m3_grad_count": int(step1_segconj_m3_grad_count),
        "step1_segconj_m3_grad_min": float(step1_segconj_m3_grad_min),
        "step1_segconj_m3_grad_max": float(step1_segconj_m3_grad_max),
        "grad_accum": int(grad_accum),
        "wall_time_s": float(wall_s),
        "tokens_processed": int(tokens_processed),
        "tokens_per_sec": float(tokens_processed) / max(wall_s, 1.0e-9),
        "peak_vram_mb": float(peak_vram_mb),
        "initial_eval": trajectory[0],
        "final_eval": trajectory[-1],
        "trajectory": trajectory,
        "first_step_loss": step_losses[0] if step_losses else {},
        "last_step_loss": step_losses[-1] if step_losses else {},
        "megakernel": _to_jsonable(mk_heal_info),
        "megakernel_active_runtime": bool(mk_heal_active_runtime),
        "optimizer_audit": {
            "mode": state_audit["mode"],
            "adamw_groups": int(state_audit["adamw_groups"]),
            "vocab_row_chunk": int(state_audit["vocab_row_chunk"]),
            "vocab_megakernel_active": bool(state_audit.get("vocab_megakernel_active", False)),
            "core_megakernel_active": bool(state_audit.get("core_megakernel_active", False)),
            "core_no_host_sync": bool(state_audit.get("core_no_host_sync", False)),
            "core_ns_cadence": int(state_audit.get("core_ns_cadence", 1)),
            "fp32_ns": bool(state_audit.get("fp32_ns", False)),
            "bf16_ns": bool(state_audit.get("bf16_ns", False)),
            "bf16_ns_active": bool(state_audit.get("bf16_ns_active", False)),
            "ns_iters": int(state_audit.get("ns_iters", 7)),
            "core_fp32_ns": bool(state_audit.get("core_fp32_ns", False)),
            "core_bf16_ns": bool(state_audit.get("core_bf16_ns", False)),
            "core_bf16_ns_active": bool(state_audit.get("core_bf16_ns_active", False)),
            "core_bf16_ns_blocks": int(state_audit.get("core_bf16_ns_blocks", 0)),
            "core_ns_iters": int(state_audit.get("core_ns_iters", 7)),
            "core_ns_steps_executed": int(state_audit.get("core_ns_steps_executed", 0)),
            "core_off_cadence_steps": int(state_audit.get("core_off_cadence_steps", 0)),
            "total_params": int(state_audit["total_params"]),
            "allocated_params": int(state_audit["allocated_params"]),
            "total_persistent_bytes": int(state_audit["total_persistent_bytes"]),
            "adamw_equiv_bytes": int(state_audit["adamw_equiv_bytes"]),
            "bytes_per_allocated_param": float(state_audit["bytes_per_allocated_param"]),
            "savings_vs_adamw_pct": float(state_audit["savings_vs_adamw_pct"]),
            "guard_checks": int(state_audit["guard_checks"]),
            "guard_restarts": int(state_audit["guard_restarts"]),
            "guard_restart_rate": float(state_audit["guard_restart_rate"]),
            "guard_breakdown": state_audit["guard_breakdown"],
            "nonfinite_skips": int(state_audit["nonfinite_skips"]),
            "by_geometry": state_audit["by_geometry"],
            "init_rmsnorm_max_abs": float(init_norm_max),
            "final_rmsnorm_max_abs": float(final_norm_max),
            "norm_box_bound": float(norm_box_bound),
            "norm_box_satisfied": bool(final_norm_max <= float(norm_box_bound) + 1.0e-4),
            "optimizer_gc_released": bool(opt_released),
        },
        "teacher_zero_grad_verified": bool(teacher_zero_grad),
        "all_finite": bool(params_finite),
    }


# ============================================================================
# SECTION 9: Lean v7.1 §4 SSD-Backed N-Gram Tier Micro-Benchmark (B11, B12)
# ============================================================================


def _ssd_ceil(a: int, b: int) -> int:
    """Exact integer ceiling matching Lean `ssdCeil a b = (a + b - 1) / b`."""
    if b <= 0:
        raise ValueError(f"ssdCeil divisor must be > 0, got {b}")
    if a <= 0:
        return 0
    return (a + b - 1) // b


def _zipf_integral_diff(alpha: float, a: float, b: float) -> float:
    """Cancellation-free exact evaluation of `integral_a^b x^(-alpha) dx` for ALL `alpha > 0`
    (including near-1 values like `alpha = 1 + 1.1e-12`, B12!).

    Uses `a^(1-alpha) * expm1((1-alpha) * log(b/a)) / (1-alpha)` when `alpha != 1` and
    `log(b/a)` when `alpha == 1` (or `|u| < 1e-15` where `expm1(u)/u == 1 + u/2`).
    """
    if a <= 0.0 or b < a or (not math.isfinite(alpha)) or alpha <= 0.0:
        raise ValueError(f"Invalid Zipf integral args: alpha={alpha}, a={a}, b={b}")
    if b == a:
        return 0.0
    log_ratio = math.log(b / a)
    one_m_a = 1.0 - float(alpha)
    if one_m_a == 0.0:
        return log_ratio
    u = one_m_a * log_ratio
    a_pow = math.exp(one_m_a * math.log(a))
    if abs(u) < 1.0e-12:
        # Exact Taylor series `expm1(u)/u = 1 + u/2 + u^2/6 + u^3/24` avoids 0/0 cancellation!
        series = 1.0 + u * (0.5 + u * (1.0 / 6.0 + u / 24.0))
        return a_pow * log_ratio * series
    return a_pow * (math.expm1(u) / one_m_a)


def _is_tmpfs_path(path: Path) -> bool:
    """Best-effort check whether `path` resides on a memory-backed filesystem (`tmpfs`/`ramfs`)."""
    try:
        target = str(path.resolve())
        best_mp = ""
        best_fs = ""
        with open("/proc/mounts", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 3:
                    mp, fs_type = parts[1], parts[2]
                    if target == mp or target.startswith(mp.rstrip("/") + "/"):
                        if len(mp) > len(best_mp):
                            best_mp = mp
                            best_fs = fs_type
        return best_fs in ("tmpfs", "ramfs", "devtmpfs")
    except OSError:
        return False


def _evaluate_bigram_fiber_offloading(
    calib_fibers: dict[tuple[int, int], list[torch.Tensor]],
    val_fibers: dict[tuple[int, int], list[torch.Tensor]],
    d_s: int,
) -> dict[str, Any]:
    """Verify exact Lean `ssd_fiber_projection` Pythagorean decomposition + held-out shrinkage."""
    fiber_means: dict[tuple[int, int], torch.Tensor] = {}
    fiber_counts: dict[tuple[int, int], int] = {}
    loss_before = 0.0
    loss_after = 0.0
    mu_energy_sum = 0.0
    pyth_max_fiber_err = 0.0
    n_cal_tok = 0
    for key_f, vecs in calib_fibers.items():
        mat = torch.stack(vecs, dim=0)
        w_cnt = int(mat.size(0))
        mu_s = mat.mean(dim=0)
        fiber_means[key_f] = mu_s
        fiber_counts[key_f] = w_cnt
        l0_f = float((mat * mat).sum().item())
        lm_f = float(((mat - mu_s.unsqueeze(0)) ** 2).sum().item())
        gain_f = float(w_cnt) * float((mu_s * mu_s).sum().item())
        err_f = abs((l0_f - lm_f) - gain_f)
        if err_f > pyth_max_fiber_err:
            pyth_max_fiber_err = err_f
        loss_before += l0_f
        loss_after += lm_f
        mu_energy_sum += gain_f
        n_cal_tok += w_cnt

    pyth_global_err = abs((loss_before - loss_after) - mu_energy_sum)
    if pyth_global_err > 1.0e-9 * max(1.0, loss_before):
        raise AssertionError(f"ssd_fiber_projection Pythagorean identity violated: err={pyth_global_err:.3e}")

    val_sq_before = 0.0
    val_sq_after_raw = 0.0
    val_sq_after_shrunk = 0.0
    val_hits = 0
    val_shrunk_hits = 0
    val_total = 0
    shrink_lambda = 4.0
    for key_f, vecs in val_fibers.items():
        mat = torch.stack(vecs, dim=0)
        base_sq = float((mat * mat).sum().item())
        val_sq_before += base_sq
        if key_f in fiber_means:
            val_hits += int(mat.size(0))
            mu_k = fiber_means[key_f].unsqueeze(0)
            val_sq_after_raw += float(((mat - mu_k) ** 2).sum().item())
            w_k = fiber_counts[key_f]
            if w_k >= 2:
                val_shrunk_hits += int(mat.size(0))
                alpha_k = float(w_k) / (float(w_k) + shrink_lambda)
                val_sq_after_shrunk += float(((mat - alpha_k * mu_k) ** 2).sum().item())
            else:
                val_sq_after_shrunk += base_sq
        else:
            val_sq_after_raw += base_sq
            val_sq_after_shrunk += base_sq
        val_total += int(mat.size(0))

    cal_mse_before = loss_before / max(1, n_cal_tok * d_s)
    cal_mse_after = loss_after / max(1, n_cal_tok * d_s)
    val_mse_before = val_sq_before / max(1, val_total * d_s)
    val_mse_after_raw = val_sq_after_raw / max(1, val_total * d_s)
    val_mse_after_shrunk = val_sq_after_shrunk / max(1, val_total * d_s)
    return {
        "n_unique_calib_bigram_fibers": int(len(calib_fibers)),
        "calib_tokens": int(n_cal_tok),
        "calib_mse_before_offload": float(cal_mse_before),
        "calib_mse_after_offload": float(cal_mse_after),
        "calib_mse_reduction_pct": 100.0 * (1.0 - cal_mse_after / max(cal_mse_before, 1.0e-15)),
        "pythagorean_global_err": float(pyth_global_err),
        "pythagorean_max_fiber_err": float(pyth_max_fiber_err),
        "pythagorean_identity_verified": bool(pyth_global_err <= 1.0e-9 * max(1.0, loss_before)),
        "val_tokens": int(val_total),
        "val_bigram_hit_rate": float(val_hits) / max(1, val_total),
        "val_shrunk_hit_rate": float(val_shrunk_hits) / max(1, val_total),
        "val_mse_before_offload": float(val_mse_before),
        "val_mse_after_offload_raw": float(val_mse_after_raw),
        "val_mse_after_offload_shrunk": float(val_mse_after_shrunk),
        "val_mse_reduction_shrunk_pct": 100.0 * (1.0 - val_mse_after_shrunk / max(val_mse_before, 1.0e-15)),
    }


def _evaluate_bigram_fiber_offloading_tensor(
    calib_keys: Sequence[tuple[int, int]],
    calib_res: torch.Tensor,
    val_keys: Sequence[tuple[int, int]],
    val_res: torch.Tensor,
    d_s: int,
) -> dict[str, Any]:
    """Vectorized device-native (GPU when on CUDA) verification of Lean `ssd_fiber_projection`
    Pythagorean decomposition + held-out shrinkage in exact FP64."""
    dev = calib_res.device
    with tr70._no_autocast_ctx():
        cal_r = calib_res.detach().to(device=dev, dtype=torch.float64)
        val_r = val_res.detach().to(device=dev, dtype=torch.float64)
        n_cal_tok = int(cal_r.size(0))
        n_val_tok = int(val_r.size(0))

        key_to_id: dict[tuple[int, int], int] = {}
        cal_fids_list: list[int] = []
        cal_counts_list: list[int] = []
        for k in calib_keys:
            fid = key_to_id.get(k)
            if fid is None:
                fid = len(cal_counts_list)
                key_to_id[k] = fid
                cal_counts_list.append(1)
            else:
                cal_counts_list[fid] += 1
            cal_fids_list.append(fid)

        n_fibers = len(cal_counts_list)
        if n_cal_tok > 0 and n_fibers > 0:
            cal_fid = torch.tensor(cal_fids_list, dtype=torch.long, device=dev)
            cal_counts = torch.tensor(cal_counts_list, dtype=torch.float64, device=dev)
            fiber_sums = torch.zeros((n_fibers, d_s), dtype=torch.float64, device=dev)
            fiber_sums.index_add_(0, cal_fid, cal_r)
            fiber_means = fiber_sums / cal_counts.unsqueeze(1)

            tok_sq = (cal_r * cal_r).sum(dim=1)
            diff_cal = cal_r - fiber_means[cal_fid]
            tok_res_sq = (diff_cal * diff_cal).sum(dim=1)

            l0_per_f = torch.zeros((n_fibers,), dtype=torch.float64, device=dev)
            lm_per_f = torch.zeros((n_fibers,), dtype=torch.float64, device=dev)
            l0_per_f.index_add_(0, cal_fid, tok_sq)
            lm_per_f.index_add_(0, cal_fid, tok_res_sq)
            gain_per_f = cal_counts * (fiber_means * fiber_means).sum(dim=1)

            pyth_max_fiber_err = float(((l0_per_f - lm_per_f) - gain_per_f).abs().max().item())
            loss_before = float(l0_per_f.sum().item())
            loss_after = float(lm_per_f.sum().item())
            mu_energy_sum = float(gain_per_f.sum().item())
        else:
            cal_counts = torch.zeros((0,), dtype=torch.float64, device=dev)
            fiber_means = torch.zeros((0, d_s), dtype=torch.float64, device=dev)
            pyth_max_fiber_err = 0.0
            loss_before = 0.0
            loss_after = 0.0
            mu_energy_sum = 0.0

        pyth_global_err = abs((loss_before - loss_after) - mu_energy_sum)
        if pyth_global_err > 1.0e-9 * max(1.0, loss_before):
            raise AssertionError(f"ssd_fiber_projection Pythagorean identity violated: err={pyth_global_err:.3e}")

        shrink_lambda = 4.0
        if n_val_tok > 0:
            val_sq_before = float((val_r * val_r).sum().item())
            if n_fibers > 0:
                val_fids_list = [key_to_id.get(k, -1) for k in val_keys]
                val_fid = torch.tensor(val_fids_list, dtype=torch.long, device=dev)
                hit_mask = val_fid >= 0
                val_hits = int(hit_mask.sum().item())
                safe_fid = val_fid.clamp_min(0)
                mu_val = torch.where(hit_mask.unsqueeze(1), fiber_means[safe_fid], torch.zeros_like(val_r))
                val_sq_after_raw = float(((val_r - mu_val) ** 2).sum().item())

                cnt_val = torch.where(
                    hit_mask,
                    cal_counts[safe_fid],
                    torch.zeros((n_val_tok,), dtype=torch.float64, device=dev),
                )
                shrunk_mask = hit_mask & (cnt_val >= 2.0)
                val_shrunk_hits = int(shrunk_mask.sum().item())
                alpha_val = torch.where(
                    shrunk_mask,
                    cnt_val / (cnt_val + shrink_lambda),
                    torch.zeros((n_val_tok,), dtype=torch.float64, device=dev),
                )
                val_sq_after_shrunk = float(((val_r - alpha_val.unsqueeze(1) * mu_val) ** 2).sum().item())
            else:
                val_hits = 0
                val_shrunk_hits = 0
                val_sq_after_raw = val_sq_before
                val_sq_after_shrunk = val_sq_before
        else:
            val_hits = 0
            val_shrunk_hits = 0
            val_sq_before = 0.0
            val_sq_after_raw = 0.0
            val_sq_after_shrunk = 0.0

    cal_mse_before = loss_before / max(1, n_cal_tok * d_s)
    cal_mse_after = loss_after / max(1, n_cal_tok * d_s)
    val_mse_before = val_sq_before / max(1, n_val_tok * d_s)
    val_mse_after_raw = val_sq_after_raw / max(1, n_val_tok * d_s)
    val_mse_after_shrunk = val_sq_after_shrunk / max(1, n_val_tok * d_s)
    return {
        "compute_device": str(dev),
        "n_unique_calib_bigram_fibers": int(n_fibers),
        "calib_tokens": int(n_cal_tok),
        "calib_mse_before_offload": float(cal_mse_before),
        "calib_mse_after_offload": float(cal_mse_after),
        "calib_mse_reduction_pct": 100.0 * (1.0 - cal_mse_after / max(cal_mse_before, 1.0e-15)),
        "pythagorean_global_err": float(pyth_global_err),
        "pythagorean_max_fiber_err": float(pyth_max_fiber_err),
        "pythagorean_identity_verified": bool(pyth_global_err <= 1.0e-9 * max(1.0, loss_before)),
        "val_tokens": int(n_val_tok),
        "val_bigram_hit_rate": float(val_hits) / max(1, n_val_tok),
        "val_shrunk_hit_rate": float(val_shrunk_hits) / max(1, n_val_tok),
        "val_mse_before_offload": float(val_mse_before),
        "val_mse_after_offload_raw": float(val_mse_after_raw),
        "val_mse_after_offload_shrunk": float(val_mse_after_shrunk),
        "val_mse_reduction_shrunk_pct": 100.0 * (1.0 - val_mse_after_shrunk / max(val_mse_before, 1.0e-15)),
    }


@torch.no_grad()
def run_ssd_ngram_tier_benchmark(
    *,
    teacher: mb70.QwenHybridTeacher,
    student: mb70.ChordV70Model,
    uq: torch.Tensor,
    lam_width: float,
    calib_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    val_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    table_entries: int = 4096,
    cache_entries: int = 512,
    entry_dim: int = 64,
    zipf_alpha: float = 1.05,
    n_queries: int = 2048,
    batch_queries: int = 64,
    queue_depth: int = 4,
    seed: int = 2026,
) -> dict[str, Any]:
    """Verify and benchmark all 5 Lean v7.1 §4 SSD-backed N-gram theorems with cancellation-free
    Zipf integrals, deterministic static-subset optimality, verified cold-page `os.pread`
    coverage & matched-concurrency overlap, and true FFN-output residual offloading (B11, B12)."""
    if not (1 <= cache_entries < table_entries):
        raise ValueError(f"Expected 1 <= cache_entries ({cache_entries}) < table_entries ({table_entries})")
    if entry_dim <= 0 or entry_dim * 2 > 4096:
        raise ValueError(f"entry_dim={entry_dim} must satisfy 1 <= 2*entry_dim <= 4096")
    if (not math.isfinite(zipf_alpha)) or zipf_alpha <= 0.0:
        raise ValueError(f"zipf_alpha must be finite > 0, got {zipf_alpha!r}")

    rng = np.random.default_rng(seed)

    # --- Theorem 1: `ssd_static_topC` (Universal monotonicity + sorted domination + cancellation-free bounds, B12!) ---
    ranks = np.arange(1, table_entries + 1, dtype=np.float64)
    weights = np.power(ranks, -float(zipf_alpha))
    weights_nonneg = bool(np.all(weights >= 0.0))
    weights_monotone_nonincreasing = bool(np.all(weights[:-1] >= weights[1:]))
    if not (weights_nonneg and weights_monotone_nonincreasing):
        raise AssertionError("ssd_static_topC weight sequence failed universal nonneg/monotone ordering!")
    z_total = float(weights.sum())
    prefix_exact = float(weights[:cache_entries].sum())
    tail_exact = float(weights[cache_entries:].sum())
    partition_err = abs((prefix_exact + tail_exact) - z_total)
    if partition_err > 1.0e-12 * max(1.0, z_total):
        raise AssertionError(f"ssd_static_topC prefix+tail != total: err={partition_err:.3e}")

    tail_lower = _zipf_integral_diff(zipf_alpha, float(cache_entries + 1), float(table_entries + 1))
    tail_upper = _zipf_integral_diff(zipf_alpha, float(cache_entries), float(table_entries))
    tol_zipf = 1.0e-11 * max(1.0, abs(tail_exact))
    zipf_bounds_ok = (tail_lower - tol_zipf <= tail_exact <= tail_upper + tol_zipf)
    if not zipf_bounds_ok:
        raise AssertionError(
            f"ssd_static_topC integral bound violated: {tail_lower} <= {tail_exact} <= {tail_upper}"
        )

    # Verify Lean's sorted-index pointwise domination & mass inequality across ALL cardinalities |K| <= C (B12!)
    half_c = max(1, cache_entries // 2)
    static_subsets: list[np.ndarray] = [
        np.array([], dtype=np.int64),                                             # |K| = 0 (empty)
        np.array([0], dtype=np.int64),                                            # |K| = 1 (top singleton)
        np.array([table_entries - 1], dtype=np.int64),                            # |K| = 1 (tail singleton)
        np.arange(0, half_c, dtype=np.int64),                                     # |K| = C//2 (top half)
        np.arange(table_entries - half_c, table_entries, dtype=np.int64),         # |K| = C//2 (bottom half)
        np.arange(table_entries - cache_entries, table_entries, dtype=np.int64),  # |K| = C (bottom-C)
        np.arange(1, min(table_entries, cache_entries + 1), dtype=np.int64),      # |K| = C (shifted-by-1)
        np.linspace(0, table_entries - 1, num=cache_entries, dtype=np.int64),     # |K| = C (strided-C)
    ]
    for sz_k in (1, half_c, cache_entries):
        for _ in range(12):
            static_subsets.append(rng.choice(table_entries, size=int(sz_k), replace=False))
    static_opt_ok = weights_nonneg and weights_monotone_nonincreasing
    min_mass_advantage = float("inf")
    for sub_k in static_subsets:
        k_sorted = np.sort(np.unique(sub_k))
        if len(k_sorted) > cache_entries:
            static_opt_ok = False
        if len(k_sorted) > 0:
            idx_range = np.arange(len(k_sorted), dtype=np.int64)
            if not (bool(np.all(k_sorted >= idx_range)) and bool(np.all(weights[k_sorted] <= weights[idx_range]))):
                static_opt_ok = False
        w_sub = float(weights[k_sorted].sum()) if len(k_sorted) > 0 else 0.0
        adv = prefix_exact - w_sub
        if adv < -1.0e-12 * max(1.0, prefix_exact):
            static_opt_ok = False
        if adv < min_mass_advantage:
            min_mass_advantage = adv
    if not static_opt_ok:
        raise AssertionError("ssd_static_topC deterministic static-subset optimality violated!")

    # Empirical Zipf query sampling + LRU simulation (labeled separately from deterministic theorem)
    probs = weights / z_total
    query_keys = rng.choice(table_entries, size=int(n_queries), replace=True, p=probs).astype(np.int64)
    static_hits = int(np.sum(query_keys < cache_entries))
    static_miss_rate = 1.0 - float(static_hits) / float(n_queries)
    theoretical_miss_rate = tail_exact / z_total

    lru_map: dict[int, None] = {}
    lru_hits = 0
    for key in query_keys.tolist():
        if key in lru_map:
            lru_hits += 1
            lru_map.pop(key)
            lru_map[key] = None
        else:
            if len(lru_map) >= cache_entries:
                lru_map.pop(next(iter(lru_map)))
            lru_map[key] = None
    lru_miss_rate = 1.0 - float(lru_hits) / float(n_queries)

    # --- Theorem 2: `ssd_page_reads` (Real 4 KiB file, genuine cold pages, orthogonal Q & isometric U passthrough, B12!) ---
    page_bytes = 4096
    entry_bytes = int(entry_dim) * 2
    entries_per_page = page_bytes // entry_bytes
    n_pages = _ssd_ceil(table_entries, entries_per_page)
    first_cold_page = _ssd_ceil(cache_entries, entries_per_page)
    if first_cold_page >= n_pages:
        raise ValueError(
            f"ssd_page_reads requires at least one fully cold 4 KiB page "
            f"(first_cold_page={first_cold_page} >= n_pages={n_pages}; "
            f"table_entries={table_entries}, cache_entries={cache_entries}, "
            f"entries_per_page={entries_per_page}); increase table_entries or decrease cache_entries (B12)"
        )

    # Nontrivial orthogonal gauge Q ([D, D]), retained-width orthonormal basis U ([2D, D]),
    # AND ambient-space orthogonal rotation Q_amb ([2D, 2D]) for Lean L71 596-598!
    q_orth, _ = np.linalg.qr(rng.standard_normal((entry_dim, entry_dim)))
    u_isom, _ = np.linalg.qr(rng.standard_normal((2 * entry_dim, entry_dim)), mode="reduced")
    q_amb, _ = np.linalg.qr(rng.standard_normal((2 * entry_dim, 2 * entry_dim)))
    u_amb_rot = q_amb @ u_isom  # [2D, D] rotated retained-width frame: U_rot^T Q_amb U == I_D
    q_orth_err = float(np.max(np.abs(q_orth.T @ q_orth - np.eye(entry_dim))))
    u_isom_err = float(np.max(np.abs(u_isom.T @ u_isom - np.eye(entry_dim))))
    q_amb_err = float(np.max(np.abs(q_amb.T @ q_amb - np.eye(2 * entry_dim))))
    if q_orth_err > 1.0e-12 or u_isom_err > 1.0e-12 or q_amb_err > 1.0e-12:
        raise AssertionError(
            f"Failed to build orthonormal Q/U/Q_amb witnesses: q={q_orth_err}, u={u_isom_err}, q_amb={q_amb_err}"
        )

    gt_table = rng.standard_normal((table_entries, entry_dim)).astype(np.float16)
    ram_hot_cache = gt_table[:cache_entries].copy()

    page_bounds_ok = True
    max_hot_err = 0.0
    max_cold_err = 0.0
    max_hot_orth_err = 0.0
    max_cold_orth_err = 0.0
    max_hot_isom_err = 0.0
    max_cold_isom_err = 0.0
    max_orth_norm_err = 0.0
    max_isom_norm_err = 0.0
    max_ambient_rot_recovery_err = 0.0
    max_ambient_rot_norm_err = 0.0
    total_hot_lookups = 0
    total_cold_keys = 0
    total_unique_pages = 0
    lookup_pread_calls = 0
    demo_pread_calls = 0
    pread_lock = threading.Lock()
    total_read_us = 0.0
    posix_fadvise_attempted = False
    is_tmpfs = False

    with tempfile.TemporaryDirectory(prefix="chord_v71_ssd_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        is_tmpfs = _is_tmpfs_path(tmp_root)
        table_path = tmp_root / "ngram_table_4k.bin"
        padded = np.zeros((n_pages * entries_per_page, entry_dim), dtype=np.float16)
        padded[:table_entries] = gt_table
        raw_bytes = padded.tobytes()
        if len(raw_bytes) != n_pages * page_bytes:
            chunks = []
            pad_tail = b"\x00" * (page_bytes - entries_per_page * entry_bytes)
            for p_i in range(n_pages):
                s = p_i * entries_per_page
                e = s + entries_per_page
                chunks.append(padded[s:e].tobytes() + pad_tail)
            raw_bytes = b"".join(chunks)
        with open(table_path, "wb") as fh:
            fh.write(raw_bytes)
            fh.flush()
            os.fsync(fh.fileno())

        fd = os.open(str(table_path), os.O_RDONLY)
        try:
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                with contextlib.suppress(OSError):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    posix_fadvise_attempted = True

            def _read_page(page_id: int, *, is_demo: bool = False) -> bytes:
                nonlocal lookup_pread_calls, demo_pread_calls
                buf = os.pread(fd, page_bytes, page_id * page_bytes)
                if len(buf) != page_bytes:
                    raise IOError(f"Short pread on page {page_id}: {len(buf)} != {page_bytes}")
                with pread_lock:
                    if is_demo:
                        demo_pread_calls += 1
                    else:
                        lookup_pread_calls += 1
                return buf

            def _hybrid_lookup(
                keys_batch: np.ndarray,
                executor: concurrent.futures.ThreadPoolExecutor,
            ) -> tuple[np.ndarray, list[int], list[int], int, float]:
                out = np.empty((len(keys_batch), entry_dim), dtype=np.float16)
                hot_positions: list[int] = []
                cold_positions: list[int] = []
                cold_keys: list[int] = []
                for idx, k in enumerate(keys_batch.tolist()):
                    if k < cache_entries:
                        out[idx] = ram_hot_cache[k]
                        hot_positions.append(idx)
                    else:
                        cold_positions.append(idx)
                        cold_keys.append(k)
                if not cold_keys:
                    return out, hot_positions, cold_positions, 0, 0.0
                unique_pages = sorted({k // entries_per_page for k in cold_keys})
                t0_p = time.perf_counter()
                if len(unique_pages) == 1 or queue_depth <= 1:
                    page_data = {pid: _read_page(pid, is_demo=False) for pid in unique_pages}
                else:
                    futs = {pid: executor.submit(_read_page, pid, is_demo=False) for pid in unique_pages}
                    page_data = {pid: fut.result() for pid, fut in futs.items()}
                dt_us = (time.perf_counter() - t0_p) * 1.0e6
                for pos, k in zip(cold_positions, cold_keys):
                    pid = k // entries_per_page
                    slot = k % entries_per_page
                    off = slot * entry_bytes
                    out[pos] = np.frombuffer(page_data[pid], dtype=np.float16, count=entry_dim, offset=off)
                return out, hot_positions, cold_positions, len(unique_pages), dt_us

            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(queue_depth))) as pool:
                for st_i in range(0, len(query_keys), max(1, int(batch_queries))):
                    kb = query_keys[st_i : st_i + max(1, int(batch_queries))]
                    got, hot_pos, cold_pos, n_up, dt_us = _hybrid_lookup(kb, pool)
                    ref = gt_table[kb]
                    got64 = got.astype(np.float64)
                    ref64 = ref.astype(np.float64)
                    got_q = got64 @ q_orth
                    ref_q = ref64 @ q_orth
                    got_lifted = got64 @ u_isom.T
                    got_proj = got_lifted @ u_isom
                    got_amb_rot = got_lifted @ q_amb.T
                    got_amb_rec = got_amb_rot @ u_amb_rot
                    ref_norms = np.linalg.norm(ref64, axis=1)
                    orth_norm_d = float(np.max(np.abs(np.linalg.norm(got_q, axis=1) - ref_norms)))
                    isom_norm_d = float(np.max(np.abs(np.linalg.norm(got_lifted, axis=1) - ref_norms)))
                    amb_norm_d = float(np.max(np.abs(np.linalg.norm(got_amb_rot, axis=1) - ref_norms)))
                    amb_rec_d = float(np.max(np.abs(got_amb_rec - ref64)))
                    max_orth_norm_err = max(max_orth_norm_err, orth_norm_d)
                    max_isom_norm_err = max(max_isom_norm_err, isom_norm_d)
                    max_ambient_rot_norm_err = max(max_ambient_rot_norm_err, amb_norm_d)
                    max_ambient_rot_recovery_err = max(max_ambient_rot_recovery_err, amb_rec_d)
                    if hot_pos:
                        total_hot_lookups += len(hot_pos)
                        h_err = float(np.max(np.abs(got64[hot_pos] - ref64[hot_pos])))
                        h_q_err = float(np.max(np.abs(got_q[hot_pos] - ref_q[hot_pos])))
                        h_u_err = float(np.max(np.abs(got_proj[hot_pos] - ref64[hot_pos])))
                        max_hot_err = max(max_hot_err, h_err)
                        max_hot_orth_err = max(max_hot_orth_err, h_q_err)
                        max_hot_isom_err = max(max_hot_isom_err, h_u_err)
                    if cold_pos:
                        c_err = float(np.max(np.abs(got64[cold_pos] - ref64[cold_pos])))
                        c_q_err = float(np.max(np.abs(got_q[cold_pos] - ref_q[cold_pos])))
                        c_u_err = float(np.max(np.abs(got_proj[cold_pos] - ref64[cold_pos])))
                        max_cold_err = max(max_cold_err, c_err)
                        max_cold_orth_err = max(max_cold_orth_err, c_q_err)
                        max_cold_isom_err = max(max_cold_isom_err, c_u_err)
                    uniq_cold = len({int(k) for k in kb.tolist() if int(k) >= cache_entries})
                    if not (n_up <= uniq_cold <= entries_per_page * n_up):
                        page_bounds_ok = False
                    total_cold_keys += uniq_cold
                    total_unique_pages += n_up
                    total_read_us += dt_us

                # Matched-concurrency overlap timing strictly on FULLY COLD pages `>= first_cold_page` (B12!)
                cold_page_pool = list(range(first_cold_page, n_pages))
                demo_pages = cold_page_pool[: min(len(cold_page_pool), max(4, int(queue_depth) * 2))]
                if (not demo_pages) or any(pid * entries_per_page < cache_entries for pid in demo_pages):
                    raise RuntimeError("No fully cold disk pages available for prefetch overlap test (B12)")

                t0_io = time.perf_counter()
                futs_io = [pool.submit(_read_page, pid, is_demo=True) for pid in demo_pages]
                _ = [f.result() for f in futs_io]
                io_only_us = (time.perf_counter() - t0_io) * 1.0e6

                compute_work_n = 20000
                t0_cmp = time.perf_counter()
                _ = float(np.sin(np.linspace(0.0, 10.0, compute_work_n)).sum())
                compute_only_us = (time.perf_counter() - t0_cmp) * 1.0e6

                t0_ov = time.perf_counter()
                futs_ov = [pool.submit(_read_page, pid, is_demo=True) for pid in demo_pages]
                _ = float(np.sin(np.linspace(0.0, 10.0, compute_work_n)).sum())
                _ = [f.result() for f in futs_ov]
                overlapped_us = (time.perf_counter() - t0_ov) * 1.0e6
        finally:
            os.close(fd)

    # Require BOTH genuine hot AND cold lookup coverage + exact independent pread count (B12!)
    if (
        total_hot_lookups < 1
        or total_cold_keys < 1
        or total_unique_pages < 1
        or lookup_pread_calls != total_unique_pages
        or demo_pread_calls != 2 * len(demo_pages)
    ):
        raise RuntimeError(
            f"ssd_page_reads requires >= 1 hot lookup, >= 1 cold disk read, and exact syscall count "
            f"(hot={total_hot_lookups}, cold_keys={total_cold_keys}, unique_pages={total_unique_pages}, "
            f"lookup_preads={lookup_pread_calls}, demo_preads={demo_pread_calls}); increase --ssd-queries (B12)"
        )
    max_passthrough_err = max(max_hot_err, max_cold_err)
    max_isometric_err = max(
        max_hot_orth_err,
        max_cold_orth_err,
        max_hot_isom_err,
        max_cold_isom_err,
        max_orth_norm_err,
        max_isom_norm_err,
        max_ambient_rot_recovery_err,
        max_ambient_rot_norm_err,
    )
    if (not page_bounds_ok) or max_passthrough_err != 0.0 or max_isometric_err > 1.0e-12:
        raise AssertionError(
            f"ssd_page_reads failed: page_bounds_ok={page_bounds_ok}, "
            f"hot_err={max_hot_err}, cold_err={max_cold_err}, isometric_err={max_isometric_err:.3e}"
        )

    # --- Theorem 3: `ssd_prefetch_iff` (Exact zero-stall scheduling & k_max boundary check) ---
    a_fixed_us = 20
    tau_page_us = 40
    q_depth_int = max(1, int(queue_depth))
    g_block_us = 250
    prefetch_iff_ok = True
    for m_min in (0, 1, 2):
        for j_layer in range(0, 6):
            for k_cold in (0, 1, 4, 8, 12, 24, 48):
                p_lat = a_fixed_us + _ssd_ceil(k_cold, q_depth_int) * tau_page_us
                lhs_zero_stall = (m_min <= j_layer) and (max(j_layer * g_block_us, p_lat) == j_layer * g_block_us)
                rhs_cond = max(m_min, _ssd_ceil(p_lat, g_block_us)) <= j_layer
                if lhs_zero_stall != rhs_cond:
                    prefetch_iff_ok = False
    j_witness = 2
    budget_us = j_witness * g_block_us
    k_max_zero_stall = ((budget_us - a_fixed_us) // tau_page_us) * q_depth_int if budget_us >= a_fixed_us else 0
    p_at_kmax = a_fixed_us + _ssd_ceil(k_max_zero_stall, q_depth_int) * tau_page_us
    p_at_kmax_p1 = a_fixed_us + _ssd_ceil(k_max_zero_stall + 1, q_depth_int) * tau_page_us
    k_max_tight_ok = (p_at_kmax <= budget_us) and (p_at_kmax_p1 > budget_us)
    if not (prefetch_iff_ok and k_max_tight_ok):
        raise AssertionError(f"ssd_prefetch_iff failed: iff_ok={prefetch_iff_ok}, k_max_tight_ok={k_max_tight_ok}")

    # --- Theorem 4: `ssd_head_centered_variance_suppression` (`1 / H` exact + empirical) ---
    sigma = 0.25
    n_mc = 4096
    head_var_rows: list[dict[str, float]] = []
    exact_suppression_ok = True
    for h_heads in (1, 2, 4, 8):
        n_states = 1 << h_heads
        bits = ((np.arange(n_states, dtype=np.int64)[:, None] >> np.arange(h_heads, dtype=np.int64)[None, :]) & 1)
        signs = np.where(bits == 1, sigma, -sigma)
        exact_var = float(np.mean(np.square(signs.mean(axis=1))))
        theo_bound = (sigma * sigma) / float(h_heads)
        if abs(exact_var - theo_bound) > 1.0e-14:
            exact_suppression_ok = False
        errs = rng.uniform(-sigma * math.sqrt(3.0), sigma * math.sqrt(3.0), size=(n_mc, h_heads))
        errs = errs - errs.mean(axis=0, keepdims=True)
        avg_err = errs.mean(axis=1)
        emp_var = float(np.mean(avg_err * avg_err))
        head_var_rows.append({
            "H": float(h_heads),
            "exact_discrete_variance": exact_var,
            "empirical_variance": emp_var,
            "theoretical_sigma2_over_H": theo_bound,
            "exact_abs_err": abs(exact_var - theo_bound),
            "ratio_emp_to_theory": emp_var / max(theo_bound, 1.0e-15),
        })
    if not exact_suppression_ok:
        raise AssertionError("ssd_head_centered_variance_suppression exact 1/H identity failed!")

    # --- Theorem 5: `ssd_fiber_projection` on ACTUAL FFN output residuals `attn_trace["ffn_out"]` (B11!) ---
    # Keep projection `lam * (t_ffn @ uq) - s_ffn` and fiber decomposition natively on `s_device` (GPU on CUDA)!
    t_device = next(teacher.parameters()).device
    s_device = next(student.parameters()).device
    teacher.eval()
    student.eval()
    d_s = int(student.cfg.hidden_size)
    uq_dev = uq.detach().to(device=s_device, dtype=torch.float64)

    def _collect_ffn_and_hout_fibers(
        batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[list[tuple[int, int]], torch.Tensor, torch.Tensor]:
        keys_all: list[tuple[int, int]] = []
        ffn_chunks: list[torch.Tensor] = []
        hout_chunks: list[torch.Tensor] = []
        with tr70._no_autocast_ctx():
            for input_ids, doc_ids in batches:
                t_ffn, t_hout = _forward_last_attn_ffn_and_hout(
                    teacher, input_ids.to(device=t_device), doc_ids=doc_ids.to(device=t_device)
                )
                s_ffn, s_hout = _forward_last_attn_ffn_and_hout(
                    student, input_ids.to(device=s_device), doc_ids=doc_ids.to(device=s_device)
                )
                t_ffn_d = t_ffn.detach().to(device=s_device, dtype=torch.float64)
                t_hout_d = t_hout.detach().to(device=s_device, dtype=torch.float64)
                s_ffn_d = s_ffn.detach().to(device=s_device, dtype=torch.float64)
                s_hout_d = s_hout.detach().to(device=s_device, dtype=torch.float64)
                res_ffn = (float(lam_width) * (t_ffn_d @ uq_dev) - s_ffn_d).reshape(-1, d_s)
                res_hout = (float(lam_width) * (t_hout_d @ uq_dev) - s_hout_d).reshape(-1, d_s)
                del t_ffn, t_hout, s_ffn, s_hout, t_ffn_d, t_hout_d, s_ffn_d, s_hout_d
                ffn_chunks.append(res_ffn)
                hout_chunks.append(res_hout)
                in_list = input_ids.detach().cpu().tolist()
                doc_list = doc_ids.detach().cpu().tolist()
                for row_in, row_doc in zip(in_list, doc_list):
                    for t_i, cur_tok in enumerate(row_in):
                        prev_tok = -1 if (t_i == 0 or row_doc[t_i] != row_doc[t_i - 1]) else int(row_in[t_i - 1])
                        keys_all.append((prev_tok, int(cur_tok)))
        if ffn_chunks:
            return keys_all, torch.cat(ffn_chunks, dim=0), torch.cat(hout_chunks, dim=0)
        empty = torch.zeros((0, d_s), dtype=torch.float64, device=s_device)
        return keys_all, empty, empty.clone()

    cal_keys, cal_ffn_res, cal_hout_res = _collect_ffn_and_hout_fibers(calib_batches)
    val_keys, val_ffn_res, val_hout_res = _collect_ffn_and_hout_fibers(val_batches)
    ffn_fiber_report = _evaluate_bigram_fiber_offloading_tensor(cal_keys, cal_ffn_res, val_keys, val_ffn_res, d_s)
    hout_fiber_report = _evaluate_bigram_fiber_offloading_tensor(cal_keys, cal_hout_res, val_keys, val_hout_res, d_s)
    del uq_dev, cal_ffn_res, cal_hout_res, val_ffn_res, val_hout_res

    return {
        "ssd_static_topC": {
            "table_entries_M": int(table_entries),
            "cache_entries_C": int(cache_entries),
            "zipf_alpha": float(zipf_alpha),
            "prefix_tail_partition_err": float(partition_err),
            "weights_universal_monotone_nonincreasing_verified": bool(weights_nonneg and weights_monotone_nonincreasing),
            "deterministic_static_subset_optimality_verified": bool(static_opt_ok),
            "deterministic_subsets_tested": int(len(static_subsets)),
            "min_deterministic_mass_advantage": float(min_mass_advantage),
            "tail_mass_exact": float(tail_exact),
            "integral_lower": float(tail_lower),
            "integral_upper": float(tail_upper),
            "integral_bounds_verified": bool(zipf_bounds_ok),
            "theoretical_miss_rate": float(theoretical_miss_rate),
            "empirical_static_topC_miss_rate": float(static_miss_rate),
            "empirical_lru_miss_rate": float(lru_miss_rate),
        },
        "ssd_page_reads": {
            "storage_timing_caveat": "buffered_os_pread_after_fadvise_dontneed" if posix_fadvise_attempted else "buffered_os_pread",
            "posix_fadvise_dontneed_attempted": bool(posix_fadvise_attempted),
            "backing_filesystem_is_tmpfs": bool(is_tmpfs),
            "page_bytes": int(page_bytes),
            "entry_dim": int(entry_dim),
            "entry_bytes_fp16": int(entry_bytes),
            "entries_per_page_p": int(entries_per_page),
            "total_disk_pages": int(n_pages),
            "first_cold_page_id": int(first_cold_page),
            "total_hot_lookups": int(total_hot_lookups),
            "total_unique_cold_keys": int(total_cold_keys),
            "total_disk_pages_read": int(total_unique_pages),
            "actual_lookup_pread_calls": int(lookup_pread_calls),
            "actual_demo_pread_calls": int(demo_pread_calls),
            "coalescing_factor": float(total_cold_keys) / float(total_unique_pages),
            "page_bounds_verified": bool(page_bounds_ok),
            "raw_hot_passthrough_max_abs_err": float(max_hot_err),
            "raw_cold_passthrough_max_abs_err": float(max_cold_err),
            "orthogonal_Q_hot_passthrough_max_abs_err": float(max_hot_orth_err),
            "orthogonal_Q_cold_passthrough_max_abs_err": float(max_cold_orth_err),
            "isometric_U_hot_passthrough_max_abs_err": float(max_hot_isom_err),
            "isometric_U_cold_passthrough_max_abs_err": float(max_cold_isom_err),
            "orthogonal_Q_norm_preservation_max_abs_err": float(max_orth_norm_err),
            "isometric_U_norm_preservation_max_abs_err": float(max_isom_norm_err),
            "ambient_Q_amb_U_rot_recovery_max_abs_err": float(max_ambient_rot_recovery_err),
            "ambient_Q_amb_norm_preservation_max_abs_err": float(max_ambient_rot_norm_err),
            "passthrough_max_abs_err": float(max_passthrough_err),
            "isometric_passthrough_verified": bool(max_isometric_err <= 1.0e-12),
            "weighted_mean_disk_read_us_per_page": float(total_read_us) / float(total_unique_pages),
            "async_demo_cold_page_ids": [int(pid) for pid in demo_pages],
            "async_demo_matched_concurrency_workers": int(q_depth_int),
            "async_demo_io_only_us": float(io_only_us),
            "async_demo_compute_only_us": float(compute_only_us),
            "async_demo_sequential_sum_us": float(io_only_us + compute_only_us),
            "async_demo_overlapped_us": float(overlapped_us),
        },
        "ssd_prefetch_iff": {
            "A_fixed_us": int(a_fixed_us),
            "tau_page_us": int(tau_page_us),
            "Q_queue_depth": int(q_depth_int),
            "g_block_us": int(g_block_us),
            "j_witness_layer": int(j_witness),
            "k_max_zero_stall_pages": int(k_max_zero_stall),
            "grid_iff_verified": bool(prefetch_iff_ok),
            "k_max_boundary_tight_verified": bool(k_max_tight_ok),
        },
        "ssd_head_centered_variance_suppression": {
            "sigma": float(sigma),
            "n_mc_samples": int(n_mc),
            "exact_discrete_suppression_verified": bool(exact_suppression_ok),
            "by_head_count": head_var_rows,
        },
        "ssd_fiber_projection": {
            "residual_source": "last_macro_attn_ffn_out",
            **ffn_fiber_report,
        },
        "whole_block_h_out_diagnostic": {
            "residual_source": "last_macro_h_out",
            **hout_fiber_report,
        },
    }


# ============================================================================
# SECTION 10: Master Pilot Orchestrator & Strict CLI Validation
# ============================================================================


def _finite_float_or_none(val: Any) -> float | None:
    """Convert numeric scalar to finite JSON float, or `None` if non-finite (RFC-8259 safe, N3)."""
    if val is None or isinstance(val, bool):
        return None
    fv = float(val)
    return fv if math.isfinite(fv) else None


def _sanitize_json_nonfinite(obj: Any) -> Any:
    """Recursively replace non-finite floats with `None` for fail-closed RFC-8259 cert serialization (N3)."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_nonfinite(x) for x in obj]
    return _to_jsonable(obj)


def _certificate_to_json(cert: tr70.MasterTransportCertificate) -> dict[str, Any]:
    out: dict[str, Any] = {
        "all_certificates_valid": bool(cert.all_certificates_valid),
        "total_violations": int(cert.total_violations),
        "certified_eval_path": str(getattr(cert, "_certified_eval_path", "certified_fp64_trace")),
        "e0_embed": _finite_float_or_none(cert.e0_embed),
        "macro_defects": [_finite_float_or_none(x) for x in cert.macro_defects],
        "macro_observed_errors": [_finite_float_or_none(x) for x in cert.macro_observed_errors],
        "compositional_budget_verified": bool(cert.compositional_budget_verified),
        "eps_h_unrolled": _finite_float_or_none(cert.eps_h_unrolled),
        "actual_h_err_max": _finite_float_or_none(cert.actual_h_err_max),
        "actual_h_norm_err_max": _finite_float_or_none(cert.actual_h_norm_err_max),
        "eps_r_max": _finite_float_or_none(cert.eps_r_max),
        "retrieval_all_certified": bool(cert.retrieval_all_certified),
        "macro_retrieval_eps_r": [_finite_float_or_none(x) for x in cert.macro_retrieval_eps_r],
        "macro_retrieval_out_bounds": [_finite_float_or_none(x) for x in cert.macro_retrieval_out_bounds],
        "eps_logit_max": _finite_float_or_none(cert.eps_logit_max),
        "top1_agreement": _finite_float_or_none(cert.top1_agreement),
        "top1_certified_fraction": _finite_float_or_none(cert.top1_certified_fraction),
        "oscillation_certs": _sanitize_json_nonfinite(cert.oscillation_certs),
        "discharged_obligations": list(cert.discharged_obligations),
        "unverified_obligations": list(cert.unverified_obligations),
    }
    cert_attn_mode = getattr(cert, "_certified_attn_mode", None)
    if cert_attn_mode is not None:
        out["attn_mode"] = str(cert_attn_mode)
    cert_accum_dtype = getattr(cert, "_certified_retrieval_accum_dtype", None)
    if cert_accum_dtype is not None:
        out["retrieval_accum_dtype"] = str(cert_accum_dtype)
    gp_details = getattr(cert, "_grouped_paged_details", None)
    if gp_details is not None:
        out["grouped_paged_cert"] = _sanitize_json_nonfinite(gp_details)
    return out


def build_t4_student_config(
    teacher_cfg: mb70.QwenHybridTeacherConfig,
    args: argparse.Namespace,
) -> mb70.ChordV70Config:
    """Build a RoPE-exact, strict Clos-3-aligned `ChordV70Config` for `Qwen/Qwen3.5-0.8B` (B7)."""
    d_s = int(args.student_hidden_size)
    ffn_s = int(args.student_ffn_size)
    rk = int(args.student_delta_k_dim)
    rv = int(args.student_delta_v_dim)
    attn_hd = int(args.student_attn_head_dim)
    t_rot_dim = int(teacher_cfg.rotary_dim)
    if attn_hd < t_rot_dim:
        raise ValueError(
            f"--student-attn-head-dim ({attn_hd}) < teacher rotary_dim ({t_rot_dim}); "
            f"increase --student-attn-head-dim to preserve RoPE frequencies exactly"
        )
    s_partial_rotary = float(t_rot_dim) / float(attn_hd)
    clos_b = int(args.clos_b)
    is_v73 = bool(getattr(args, "chord_v73", True))
    no_clos3_raw = getattr(args, "no_clos3", None)
    use_clos3 = not (is_v73 if no_clos3_raw is None else bool(no_clos3_raw))
    if use_clos3:
        if d_s % clos_b != 0:
            raise ValueError(f"--student-hidden-size ({d_s}) must be divisible by --clos-b ({clos_b})")
        delta_val_dim = int(teacher_cfg.delta_num_v_heads) * rv
        attn_q_dim = int(teacher_cfg.attn_num_q_heads) * attn_hd
        if delta_val_dim % clos_b != 0:
            raise ValueError(
                f"strict_clos3=True requires delta_value_dim ({delta_val_dim}) divisible by --clos-b ({clos_b})"
            )
        if attn_q_dim % clos_b != 0:
            raise ValueError(
                f"strict_clos3=True requires attn_q_dim ({attn_q_dim}) divisible by --clos-b ({clos_b})"
            )

    per_layer_ffn = _parse_csv_ints(getattr(args, "per_layer_ffn_sizes", None), "--per-layer-ffn-sizes", min_val=1)
    tie_opt = getattr(args, "tie_word_embeddings", None)
    if tie_opt is None:
        tie_emb = bool(is_v73 and d_s == int(teacher_cfg.hidden_size) and bool(teacher_cfg.tie_word_embeddings))
    else:
        tie_emb = bool(tie_opt)
        if tie_emb:
            if d_s != int(teacher_cfg.hidden_size):
                raise ValueError(
                    f"--tie-word-embeddings requires --student-hidden-size ({d_s}) == teacher hidden_size ({teacher_cfg.hidden_size})"
                )
            if not bool(teacher_cfg.tie_word_embeddings):
                raise ValueError("--tie-word-embeddings requested, but teacher has tie_word_embeddings=False")
    absorbed_gains = not tie_emb
    eff_attn_mode = (
        str(args.attn_mode)
        if getattr(args, "attn_mode", None) is not None
        else ("grouped_paged" if is_v73 else "anchor_exact")
    )

    return mb70.ChordV70Config(
        vocab_size=int(teacher_cfg.vocab_size),
        hidden_size=d_s,
        n_macro_blocks=int(teacher_cfg.n_macro_blocks),
        delta_per_macro=int(teacher_cfg.delta_per_macro),
        ffn_size=ffn_s,
        delta_num_k_heads=int(teacher_cfg.delta_num_k_heads),
        delta_num_v_heads=int(teacher_cfg.delta_num_v_heads),
        delta_head_k_dim=rk,
        delta_head_v_dim=rv,
        conv_kernel_size=int(teacher_cfg.conv_kernel_size),
        attn_num_q_heads=int(teacher_cfg.attn_num_q_heads),
        attn_num_kv_heads=int(teacher_cfg.attn_num_kv_heads),
        attn_head_dim=attn_hd,
        partial_rotary_factor=s_partial_rotary,
        rope_theta=float(teacher_cfg.rope_theta),
        rms_norm_eps=float(teacher_cfg.rms_norm_eps),
        clos_b=(clos_b if use_clos3 else None),
        use_clos3=use_clos3,
        strict_clos3=use_clos3,
        attn_mode=eff_attn_mode,
        window_size=int(args.window_size),
        page_size=int(args.page_size),
        secant_rank=int(args.secant_rank),
        page_open_tol=args.page_open_tol,
        sink_tokens=int(getattr(args, "sink_tokens", 4)),
        page_outliers=int(getattr(args, "page_outliers", 1)),
        tie_word_embeddings=tie_emb,
        absorbed_rms_gains=absorbed_gains,
        per_layer_ffn_sizes=per_layer_ffn,
    )


def _tensor_streamed_sha256(t: torch.Tensor, row_chunk: int = 16384) -> str:
    """Compute bit-exact SHA-256 of a 2D weight tensor in bounded row chunks (0 GiB peak RAM/VRAM)."""
    h = hashlib.sha256()
    h.update(f"{tuple(t.shape)}:{t.dtype}".encode("ascii"))
    if t.ndim == 0 or t.numel() == 0:
        return h.hexdigest()
    step = max(1, int(row_chunk))
    n_rows = int(t.size(0))
    for r0 in range(0, n_rows, step):
        r1 = min(n_rows, r0 + step)
        chunk = t[r0:r1].detach().to(device="cpu").contiguous()
        # View raw storage bytes (handles float16/bfloat16/float32/float64 without numpy dtype loss)
        h.update(chunk.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def _compile_identity_transplant_low_ram(
    teacher: mb70.QwenHybridTeacher,
    id_cfg: mb70.ChordV70Config,
    *,
    dtype: torch.dtype,
    target_device: torch.device,
    vocab_row_chunk: int = 4096,
    use_compile_megakernel: bool = False,
) -> tr70.TransportResult:
    """Low-RAM (`<= 160 MiB` scratch vs `22.73 GiB` full-vocab FP64) exact identity transplant
    (`d_S == d_T`, `oracle_uq = I`, Dense, unit width scale, B2/B3!).

    Directly copies/absorbs core macro-block weights in exact FP64 and copies + verifies
    tied/untied `embed_tokens` and `lm_head` strictly in bounded chunks (`<= 4,096` rows,
    `<= 200 MiB` simultaneous 5-matrix FP64 verification peak) with fail-closed rounding checks.
    """
    t_cfg = teacher.cfg
    if (
        int(id_cfg.hidden_size) != int(t_cfg.hidden_size)
        or int(id_cfg.vocab_size) != int(t_cfg.vocab_size)
        or int(id_cfg.n_macro_blocks) != int(t_cfg.n_macro_blocks)
        or int(id_cfg.delta_per_macro) != int(t_cfg.delta_per_macro)
        or int(id_cfg.ffn_size) != int(t_cfg.ffn_size)
        or any(w != int(t_cfg.ffn_size) for w in id_cfg.resolved_per_layer_ffn_sizes())
        or int(id_cfg.delta_num_k_heads) != int(t_cfg.delta_num_k_heads)
        or int(id_cfg.delta_num_v_heads) != int(t_cfg.delta_num_v_heads)
        or int(id_cfg.conv_kernel_size) != int(t_cfg.conv_kernel_size)
        or int(id_cfg.attn_num_q_heads) != int(t_cfg.attn_num_q_heads)
        or int(id_cfg.attn_num_kv_heads) != int(t_cfg.attn_num_kv_heads)
        or int(id_cfg.attn_head_dim) != int(t_cfg.attn_head_dim)
        or int(id_cfg.rotary_dim) != int(t_cfg.rotary_dim)
        or bool(id_cfg.use_clos3)
    ):
        raise ValueError("_compile_identity_transplant_low_ram requires exact Dense identity config matching teacher")
    for m_i in range(int(id_cfg.n_macro_blocks)):
        rk_m, rv_m = id_cfg.macro_delta_dims(m_i)
        if int(rk_m) != int(t_cfg.delta_head_k_dim) or int(rv_m) != int(t_cfg.delta_head_v_dim):
            raise ValueError(f"Identity macro[{m_i}] delta dims ({rk_m}, {rv_m}) != teacher ({t_cfg.delta_head_k_dim}, {t_cfg.delta_head_v_dim})")
    if teacher.lm_head.bias is not None:
        raise ValueError("Identity low-RAM transplant does not support non-None teacher.lm_head.bias")

    d_t = int(t_cfg.hidden_size)
    v_size = int(t_cfg.vocab_size)
    # Cap verification chunk to <= 4,096 rows AND <= 200 MiB across 5 simultaneous FP64 matrices on `work_dev` (B3, #666!)
    max_rows_200mb = max(1, (200 * 1024 * 1024) // max(1, 5 * d_t * 8))
    v_step = min(max(1, int(vocab_row_chunk)), 4096, max_rows_200mb)
    work_dev = target_device
    with torch.device(work_dev):
        student = mb70.ChordV70Model(id_cfg)
    if dtype != torch.float32:
        student = student.to(dtype=dtype)
    student.eval()

    def _eff_norm_gain_f64(norm_mod: nn.Module, label: str) -> torch.Tensor:
        w_n = getattr(norm_mod, "weight", None)
        if w_n is None:
            return torch.ones(d_t, dtype=torch.float64, device=work_dev)
        w64 = w_n.detach().to(device=work_dev, dtype=torch.float64)
        u_off = bool(getattr(norm_mod, "unit_offset", False))
        eff = (1.0 + w64) if u_off else w64
        if not bool(torch.isfinite(eff).all().item()):
            raise ValueError(f"{label}: non-finite RMSNorm gain")
        return eff

    def _copy_or_absorb_norm(
        t_norm: nn.Module,
        s_norm: nn.Module,
        consumers: Sequence[tuple[nn.Linear, nn.Linear, str]],
        norm_label: str,
    ) -> None:
        eff_g = _eff_norm_gain_f64(t_norm, norm_label)
        if id_cfg.absorbed_rms_gains:
            for t_lin, s_lin, lbl in consumers:
                g_dev = eff_g.to(device=t_lin.weight.device)
                w_abs = t_lin.weight.detach().double() * g_dev.unsqueeze(0)
                _checked_copy_(s_lin.weight, w_abs, lbl)
                del w_abs, g_dev
        else:
            s_wn = getattr(s_norm, "weight", None)
            if s_wn is None:
                raise ValueError(f"{norm_label}: student norm has no weight while absorbed_rms_gains=False")
            s_uoff = bool(getattr(s_norm, "unit_offset", False))
            target_wn = (eff_g - 1.0) if s_uoff else eff_g
            _checked_copy_(s_wn, target_wn, f"{norm_label}.weight")
            for t_lin, s_lin, lbl in consumers:
                _checked_copy_(s_lin.weight, t_lin.weight.detach(), lbl)

    # 1. Chunked vocab + final_norm copy & exact effective-head verification on `work_dev` (<= 160 MiB working memory, B3, #666!)
    eff_fin_t = _eff_norm_gain_f64(teacher.final_norm, "teacher.final_norm")
    t_emb_w = teacher.embed_tokens.weight.detach()
    t_head_w = teacher.lm_head.weight.detach()
    u_dst = 0.5 * float(torch.finfo(dtype).eps)

    def _checked_copy_accum_(dst: torch.Tensor, src: torch.Tensor, label: str, ok_t: torch.Tensor) -> torch.Tensor:
        if tuple(dst.shape) != tuple(src.shape):
            raise ValueError(f"{label}: shape mismatch dst={tuple(dst.shape)} vs src={tuple(src.shape)}")
        cast = src.detach().to(device=dst.device, dtype=dst.dtype, copy=True)
        ok_t = ok_t & torch.isfinite(src).all().to(device=work_dev) & torch.isfinite(cast).all().to(device=work_dev)
        dst.copy_(cast)
        del cast
        return ok_t

    def _verify_effective_head_chunk_accum(
        v0: int, v1: int, eff_fin_s_vec: torch.Tensor, ok_t: torch.Tensor
    ) -> torch.Tensor:
        # Bounded <= 4,096-row FP64 verification directly on `work_dev` (0 `.cpu()`, 0 per-chunk syncs, <= 160 MiB peak, B3, #666/#679!)
        tgt_eff = t_head_w[v0:v1].to(device=work_dev, dtype=torch.float64) * eff_fin_t.unsqueeze(0)
        act_eff = student.lm_head.weight[v0:v1].detach().to(device=work_dev, dtype=torch.float64) * eff_fin_s_vec.unsqueeze(0)
        fin_ok_t = torch.isfinite(tgt_eff).all() & torch.isfinite(act_eff).all()
        no_zero_loss_t = ((act_eff == 0.0) == (tgt_eff == 0.0)).all()
        rel_ok_t = ((act_eff - tgt_eff).abs() <= (4.0 * u_dst) * tgt_eff.abs()).all()
        ok_t = ok_t & fin_ok_t & no_zero_loss_t & rel_ok_t
        del tgt_eff, act_eff, fin_ok_t, no_zero_loss_t, rel_ok_t
        return ok_t

    tied_eq_ok_t = torch.ones((), dtype=torch.bool, device=work_dev)
    vocab_copy_ok_t = torch.ones((), dtype=torch.bool, device=work_dev)
    head_verify_ok_t = torch.ones((), dtype=torch.bool, device=work_dev)
    verify_tag = "tied"

    if id_cfg.tie_word_embeddings:
        same_ptr = (t_emb_w.data_ptr() == t_head_w.data_ptr()) and (t_emb_w.shape == t_head_w.shape)
        if not same_ptr:
            for v0 in range(0, v_size, v_step):
                v1 = min(v_size, v0 + v_step)
                tied_eq_ok_t = tied_eq_ok_t & (
                    t_emb_w[v0:v1].to(device=work_dev) == t_head_w[v0:v1].to(device=work_dev)
                ).all()
        if id_cfg.absorbed_rms_gains:
            if not bool(torch.equal(eff_fin_t, torch.ones_like(eff_fin_t))):
                raise ValueError("Tied A_identity with non-unit final_norm requires absorbed_rms_gains=False")
            eff_fin_s = torch.ones_like(eff_fin_t)
            tied_resolution = "tied_exact_coincident"
        else:
            s_fin_w = student.final_norm.weight
            assert s_fin_w is not None
            s_fin_uoff = bool(getattr(student.final_norm, "unit_offset", False))
            _checked_copy_(s_fin_w, (eff_fin_t - 1.0) if s_fin_uoff else eff_fin_t, "id.final_norm.weight")
            eff_fin_s = _eff_norm_gain_f64(student.final_norm, "student.final_norm")
            tied_resolution = "tied_exact_via_final_norm_gain"

        for v0 in range(0, v_size, v_step):
            v1 = min(v_size, v0 + v_step)
            vocab_copy_ok_t = _checked_copy_accum_(
                student.embed_tokens.weight[v0:v1], t_emb_w[v0:v1], f"id.embed[{v0}:{v1}]", vocab_copy_ok_t
            )
            head_verify_ok_t = _verify_effective_head_chunk_accum(v0, v1, eff_fin_s, head_verify_ok_t)
    else:
        for v0 in range(0, v_size, v_step):
            v1 = min(v_size, v0 + v_step)
            vocab_copy_ok_t = _checked_copy_accum_(
                student.embed_tokens.weight[v0:v1], t_emb_w[v0:v1], f"id.embed[{v0}:{v1}]", vocab_copy_ok_t
            )
        if id_cfg.absorbed_rms_gains:
            verify_tag = "untied_absorbed"
            eff_fin_s = torch.ones_like(eff_fin_t)
            for v0 in range(0, v_size, v_step):
                v1 = min(v_size, v0 + v_step)
                w_abs_c = t_head_w[v0:v1].to(device=work_dev, dtype=torch.float64) * eff_fin_t.unsqueeze(0)
                vocab_copy_ok_t = _checked_copy_accum_(
                    student.lm_head.weight[v0:v1], w_abs_c, f"id.lm_head[{v0}:{v1}]", vocab_copy_ok_t
                )
                del w_abs_c
                head_verify_ok_t = _verify_effective_head_chunk_accum(v0, v1, eff_fin_s, head_verify_ok_t)
            tied_resolution = "untied_exact_chunked_absorbed"
        else:
            verify_tag = "untied_direct"
            s_fin_w = student.final_norm.weight
            assert s_fin_w is not None
            s_fin_uoff = bool(getattr(student.final_norm, "unit_offset", False))
            _checked_copy_(s_fin_w, (eff_fin_t - 1.0) if s_fin_uoff else eff_fin_t, "id.final_norm.weight")
            eff_fin_s = _eff_norm_gain_f64(student.final_norm, "student.final_norm")
            for v0 in range(0, v_size, v_step):
                v1 = min(v_size, v0 + v_step)
                vocab_copy_ok_t = _checked_copy_accum_(
                    student.lm_head.weight[v0:v1], t_head_w[v0:v1], f"id.lm_head[{v0}:{v1}]", vocab_copy_ok_t
                )
                head_verify_ok_t = _verify_effective_head_chunk_accum(v0, v1, eff_fin_s, head_verify_ok_t)
            tied_resolution = "untied_exact_chunked_direct"

    # Single batched host sync for all chunked vocab equality, finiteness, and effective-head checks (`#679`!)
    tied_eq_ok, vocab_copy_ok, head_verify_ok = torch.stack((tied_eq_ok_t, vocab_copy_ok_t, head_verify_ok_t)).tolist()
    if not bool(tied_eq_ok):
        raise ValueError("Cannot build tied A_identity: teacher embed_tokens != lm_head")
    if not bool(vocab_copy_ok):
        raise ValueError("Chunked A_identity vocab copy detected non-finite source or post-cast values")
    if not bool(head_verify_ok):
        raise ValueError(f"Chunked {verify_tag} A_identity effective-head verification failed")

    # 2. Macro-block exact identity transplant (tiny core tensors only!)
    for m_i in range(int(id_cfg.n_macro_blocks)):
        t_blk = teacher.macro_blocks[m_i]
        s_blk = student.macro_blocks[m_i]
        for d_i in range(int(id_cfg.delta_per_macro)):
            t_dl = t_blk.deltas[d_i]
            s_dl = s_blk.deltas[d_i]
            t_dm = t_dl.mixer
            s_dm = s_dl.mixer
            _copy_or_absorb_norm(
                t_dl.input_norm,
                s_dl.input_norm,
                [
                    (t_dm.in_proj_qkv, s_dm.in_proj_qkv, f"id.m{m_i}.d{d_i}.in_proj_qkv"),
                    (t_dm.in_proj_z, s_dm.in_proj_z, f"id.m{m_i}.d{d_i}.in_proj_z"),
                    (t_dm.in_proj_a, s_dm.in_proj_a, f"id.m{m_i}.d{d_i}.in_proj_a"),
                    (t_dm.in_proj_b, s_dm.in_proj_b, f"id.m{m_i}.d{d_i}.in_proj_b"),
                ],
                f"id.m{m_i}.d{d_i}.input_norm",
            )
            s_dm.conv.load_from_silu_conv1d(
                t_dm.conv1d.weight.detach(),
                t_dm.conv1d.bias.detach() if t_dm.conv1d.bias is not None else None,
                activate_third_branch=False,
            )
            _checked_copy_(s_dm.A_log, t_dm.A_log.detach(), f"id.m{m_i}.d{d_i}.A_log")
            _checked_copy_(s_dm.dt_bias, t_dm.dt_bias.detach(), f"id.m{m_i}.d{d_i}.dt_bias")
            eff_dn = _eff_norm_gain_f64(t_dm.norm, f"id.m{m_i}.d{d_i}.norm")
            s_dn_uoff = bool(getattr(s_dm.norm, "unit_offset", False))
            _checked_copy_(s_dm.norm.weight, (eff_dn - 1.0) if s_dn_uoff else eff_dn, f"id.m{m_i}.d{d_i}.norm")
            assert isinstance(s_dm.out_proj, nn.Linear)
            _checked_copy_(s_dm.out_proj.weight, t_dm.out_proj.weight.detach(), f"id.m{m_i}.d{d_i}.out_proj")
            _copy_or_absorb_norm(
                t_dl.post_attn_norm,
                s_dl.post_attn_norm,
                [
                    (t_dl.mlp.gate_proj, s_dl.mlp.gate_proj, f"id.m{m_i}.d{d_i}.mlp.gate_proj"),
                    (t_dl.mlp.up_proj, s_dl.mlp.up_proj, f"id.m{m_i}.d{d_i}.mlp.up_proj"),
                ],
                f"id.m{m_i}.d{d_i}.post_attn_norm",
            )
            _checked_copy_(s_dl.mlp.down_proj.weight, t_dl.mlp.down_proj.weight.detach(), f"id.m{m_i}.d{d_i}.mlp.down_proj")

        t_al = t_blk.attn
        s_al = s_blk.attn
        t_am = t_al.mixer
        s_am = s_al.mixer
        _copy_or_absorb_norm(
            t_al.input_norm,
            s_al.input_norm,
            [
                (t_am.q_proj, s_am.q_proj, f"id.m{m_i}.attn.q_proj"),
                (t_am.k_proj, s_am.k_proj, f"id.m{m_i}.attn.k_proj"),
                (t_am.v_proj, s_am.v_proj, f"id.m{m_i}.attn.v_proj"),
            ],
            f"id.m{m_i}.attn.input_norm",
        )
        assert isinstance(s_am.o_proj, nn.Linear)
        _checked_copy_(s_am.o_proj.weight, t_am.o_proj.weight.detach(), f"id.m{m_i}.attn.o_proj")
        eff_qn = _eff_norm_gain_f64(t_am.q_norm, f"id.m{m_i}.attn.q_norm")
        eff_kn = _eff_norm_gain_f64(t_am.k_norm, f"id.m{m_i}.attn.k_norm")
        assert s_am.q_norm.weight is not None and s_am.k_norm.weight is not None
        _checked_copy_(s_am.q_norm.weight, (eff_qn - 1.0) if bool(s_am.q_norm.unit_offset) else eff_qn, f"id.m{m_i}.attn.q_norm")
        _checked_copy_(s_am.k_norm.weight, (eff_kn - 1.0) if bool(s_am.k_norm.unit_offset) else eff_kn, f"id.m{m_i}.attn.k_norm")
        _copy_or_absorb_norm(
            t_al.post_attn_norm,
            s_al.post_attn_norm,
            [
                (t_al.mlp.gate_proj, s_al.mlp.gate_proj, f"id.m{m_i}.attn.mlp.gate_proj"),
                (t_al.mlp.up_proj, s_al.mlp.up_proj, f"id.m{m_i}.attn.mlp.up_proj"),
            ],
            f"id.m{m_i}.attn.post_attn_norm",
        )
        _checked_copy_(s_al.mlp.down_proj.weight, t_al.mlp.down_proj.weight.detach(), f"id.m{m_i}.attn.mlp.down_proj")

    mk_avail = False
    if use_compile_megakernel:
        mk70_chk = _import_v70_megakernel()
        mk_avail = bool(mk70_chk.megakernel_available())

    eye_d = torch.eye(d_t, device=work_dev, dtype=torch.float64)
    return tr70.TransportResult(
        student=student,
        mode="identity_chunked_low_ram",
        u_subspace=eye_d,
        q_gauge=eye_d,
        uq=eye_d,
        lam_width=1.0,
        diagnostics={
            "mode": "identity_chunked_low_ram",
            "compute_device": str(target_device),
            "solver_dtype": str(torch.float64),
            "megakernel_active": bool(mk_avail),
            "tied_embedding_resolution": tied_resolution,
            "vocab_row_chunk": int(v_step),
            "total_swiglu_truncation_cert": 0.0,
            "gauge_info": None,
        },
    )


def run_identity_transplant_check(
    teacher: mb70.QwenHybridTeacher,
    probe_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    dtype: torch.dtype,
    device: torch.device,
    compile_device: torch.device | None = None,
    use_megakernel: bool = False,
    use_megakernel_explicit: bool = False,
    vocab_row_chunk: int = 16384,
) -> dict[str, Any]:
    """Verify numerical identity transplant within FP tolerance (`d_S == d_T`, `oracle_uq = I`, A5, B2)."""
    eff_compile_device = device if compile_device is None else compile_device
    use_compile_mk = bool(use_megakernel and eff_compile_device.type == "cuda")
    use_student_mk = bool(use_megakernel and device.type == "cuda")
    t_cfg = teacher.cfg
    id_cfg = mb70.ChordV70Config(
        vocab_size=int(t_cfg.vocab_size),
        hidden_size=int(t_cfg.hidden_size),
        n_macro_blocks=int(t_cfg.n_macro_blocks),
        delta_per_macro=int(t_cfg.delta_per_macro),
        ffn_size=int(t_cfg.ffn_size),
        delta_num_k_heads=int(t_cfg.delta_num_k_heads),
        delta_num_v_heads=int(t_cfg.delta_num_v_heads),
        delta_head_k_dim=int(t_cfg.delta_head_k_dim),
        delta_head_v_dim=int(t_cfg.delta_head_v_dim),
        conv_kernel_size=int(t_cfg.conv_kernel_size),
        attn_num_q_heads=int(t_cfg.attn_num_q_heads),
        attn_num_kv_heads=int(t_cfg.attn_num_kv_heads),
        attn_head_dim=int(t_cfg.attn_head_dim),
        partial_rotary_factor=float(t_cfg.partial_rotary_factor),
        rope_theta=float(t_cfg.rope_theta),
        rms_norm_eps=float(t_cfg.rms_norm_eps),
        use_clos3=False,
        strict_clos3=False,
        attn_mode="anchor_exact",
        tie_word_embeddings=bool(t_cfg.tie_word_embeddings),
        absorbed_rms_gains=not bool(t_cfg.tie_word_embeddings),
    )
    t0 = time.perf_counter()
    res = _compile_identity_transplant_low_ram(
        teacher,
        id_cfg,
        dtype=dtype,
        target_device=device,
        vocab_row_chunk=int(vocab_row_chunk),
        use_compile_megakernel=use_compile_mk,
    )
    if eff_compile_device.type == "cuda":
        torch.cuda.empty_cache()
    mk70_mod: Any | None = None
    id_mk_attached = False
    id_mk_info: dict[str, Any] | None = None
    if use_student_mk:
        mk70_mod = _import_v70_megakernel()
        id_mk_info = mk70_mod.enable_chord_v70_megakernel(res.student, fast_train=True)
        id_mk_attached = True
    try:
        if id_mk_attached:
            _verify_megakernel_enable_result(
                id_mk_info,
                model=res.student,
                explicit=bool(use_megakernel_explicit),
                expect_model_hooks=True,
                expect_optimizer=False,
                context="Stage 1 identity transplant student",
            )
        cert = certify_transport_v70_streamed(
            teacher,
            res.student,
            probe_batches[:1],
            res.uq,
            res.lam_width,
        )
    finally:
        if id_mk_attached and mk70_mod is not None:
            mk70_mod.disable_chord_v70_megakernel(res.student)
    dt_s = time.perf_counter() - t0
    tol = 5.0e-3
    linf = float(cert.oscillation_certs["logit_linf_max"])
    if (not cert.all_certificates_valid) or cert.total_violations != 0 or linf > tol:
        raise AssertionError(
            f"Numerical identity transplant check failed: valid={cert.all_certificates_valid}, "
            f"violations={cert.total_violations}, logit_linf_max={linf:.3e} > tol={tol:.3e}"
        )
    summary = {
        "kind": "numerical_identity_within_tol",
        "tolerance_logit_linf": float(tol),
        "passed": True,
        "time_s": float(dt_s),
        "compute_device": str(res.diagnostics.get("compute_device", eff_compile_device)),
        "solver_dtype": str(res.diagnostics.get("solver_dtype", torch.float64)),
        "tied_embedding_resolution": str(res.diagnostics.get("tied_embedding_resolution", "")),
        "logit_linf_max": linf,
        "kl_T_to_S_max": float(cert.oscillation_certs["kl_T_to_S_max"]),
        "top1_agreement": float(cert.top1_agreement),
        "all_certificates_valid": bool(cert.all_certificates_valid),
        "total_violations": int(cert.total_violations),
    }
    del res, cert
    gc.collect()
    if device.type == "cuda" or eff_compile_device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def _resolve_compile_and_megakernel_options(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.device, torch.dtype, bool]:
    """Fail-closed resolution of `--compile-device`, `--compile-solver-dtype`, and `--use-megakernel`."""
    cdev_attr = getattr(args, "compile_device", "auto")
    cdev_raw = "auto" if cdev_attr is None else str(cdev_attr).strip().lower()
    if cdev_raw == "auto":
        compile_device = device
    elif cdev_raw == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--compile-device cuda requested but CUDA is not available")
        compile_device = device if device.type == "cuda" else torch.device("cuda")
    elif cdev_raw == "cpu":
        compile_device = torch.device("cpu")
    else:
        raise ValueError(
            f"Unsupported --compile-device={cdev_attr!r}; expected 'auto', 'cuda', or 'cpu'"
        )

    csdt_attr = getattr(args, "compile_solver_dtype", "auto")
    csdt_raw = "auto" if csdt_attr is None else str(csdt_attr).strip().lower()
    if csdt_raw == "auto":
        compile_solver_dtype = torch.float32 if compile_device.type == "cuda" else torch.float64
    elif csdt_raw in ("fp32", "float32"):
        compile_solver_dtype = torch.float32
    elif csdt_raw in ("fp64", "float64"):
        compile_solver_dtype = torch.float64
    else:
        raise ValueError(
            f"Unsupported --compile-solver-dtype={csdt_attr!r}; expected 'auto', 'fp32', or 'fp64'"
        )

    mk_attr = getattr(args, "use_megakernel", None)
    has_cuda_target = (device.type == "cuda") or (compile_device.type == "cuda")
    if mk_attr is None:
        use_megakernel = bool(has_cuda_target)
    elif bool(mk_attr):
        if not has_cuda_target:
            raise ValueError(
                "--use-megakernel requires a CUDA target (--device cuda or --compile-device cuda)"
            )
        use_megakernel = True
    else:
        use_megakernel = False

    return compile_device, compile_solver_dtype, use_megakernel


_VALID_SWIGLU_COMPRESS_MODES: tuple[str, ...] = (
    "ward_legacy",
    "ward_exact",
    "energy_prune",
    "obs_prune",
    "obs_hybrid",
)

_V73_SKETCH_DEFAULTS: dict[str, Any] = {
    "max_ffn_x_samples": 0,
}

_V73_TRANSPORT_DEFAULTS: dict[str, Any] = {
    "swiglu_compress_mode": "ward_legacy",
    "obs_damping_alpha": 0.03,
    "obs_damping_grid": None,
    "obs_block_rounds": 1,
    "obs_val_frac": 0.15,
    "obs_merge_cos_thresh": 0.98,
    "obs_merge_max_rms_ratio": 1.5,
    "obs_merge_topk": 8,
    "obs_rare_neff_min": 8.0,
    "enable_nonuniform_ffn_dp": False,
    "ffn_dp_quantum": 128,
    "ffn_dp_min_width": None,
    "ffn_dp_max_width": None,
    "ffn_dp_candidate_widths": None,
}

_V73_TIER1_DEFAULTS: dict[str, Any] = {
    "adaptive_drift_eta": False,
    "fit_terminal_norm_gamma": False,
    "terminal_gamma_ridge": 1e-2,
    "terminal_gamma_newton_iters": 3,
    "terminal_gamma_cg_iters": 4,
    "terminal_gamma_max_rel_step": 0.25,
    "enable_varproj_gate_lm": False,
    "varproj_top_q": 256,
    "varproj_subspace_r": 16,
    "varproj_pcg_iters": 6,
    "varproj_lm_damping_grid": (0.1, 0.5),
    "varproj_gate_rms_trust": 0.08,
    "fit_grouped_paged_calib": False,
    "grouped_paged_calib_ridge": 1e-2,
    "grouped_paged_calib_beta_bounds": (0.25, 4.0),
    "grouped_paged_calib_bias_max": 8.0,
    "fit_attn_v_proj_ridge": False,
    "attn_v_proj_ridge_grid": None,
}


def _parse_csv_floats(
    raw: Any,
    flag_name: str,
    *,
    min_val: float | None = None,
    strict_min: bool = False,
    max_val: float | None = None,
) -> tuple[float, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = [tok.strip() for tok in raw.split(",")]
        if not parts or any(tok == "" for tok in parts):
            raise ValueError(f"{flag_name} must be a non-empty comma-separated list of floats, got {raw!r}")
        seq_raw: list[Any] = parts
    elif isinstance(raw, (tuple, list)):
        if len(raw) == 0:
            raise ValueError(f"{flag_name} cannot be empty")
        seq_raw = list(raw)
    else:
        raise ValueError(f"{flag_name} must be a comma-separated string or sequence of floats, got {raw!r}")
    out: list[float] = []
    for item in seq_raw:
        if isinstance(item, (bool, np.bool_)):
            raise ValueError(f"{flag_name} contains invalid bool value {item!r}")
        try:
            fval = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{flag_name} contains non-numeric entry {item!r}") from exc
        if not math.isfinite(fval):
            raise ValueError(f"{flag_name} must contain finite values, got {fval!r}")
        if min_val is not None:
            if strict_min and not (fval > min_val):
                raise ValueError(f"{flag_name} entries must be > {min_val}, got {fval!r}")
            if (not strict_min) and not (fval >= min_val):
                raise ValueError(f"{flag_name} entries must be >= {min_val}, got {fval!r}")
        if max_val is not None and not (fval <= max_val):
            raise ValueError(f"{flag_name} entries must be <= {max_val}, got {fval!r}")
        out.append(fval)
    return tuple(out)


def _parse_csv_ints(
    raw: Any,
    flag_name: str,
    *,
    min_val: int = 1,
) -> tuple[int, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = [tok.strip() for tok in raw.split(",")]
        if not parts or any(tok == "" for tok in parts):
            raise ValueError(f"{flag_name} must be a non-empty comma-separated list of ints, got {raw!r}")
        seq_raw: list[Any] = parts
    elif isinstance(raw, (tuple, list)):
        if len(raw) == 0:
            raise ValueError(f"{flag_name} cannot be empty")
        seq_raw = list(raw)
    else:
        raise ValueError(f"{flag_name} must be a comma-separated string or sequence of ints, got {raw!r}")
    out: list[int] = []
    for item in seq_raw:
        if isinstance(item, (bool, np.bool_)):
            raise ValueError(f"{flag_name} contains invalid bool value {item!r}")
        if isinstance(item, str):
            if not re.fullmatch(r"[+-]?\d+", item):
                raise ValueError(f"{flag_name} requires integer entries, got {item!r}")
            ival = int(item)
        elif isinstance(item, numbers.Integral):
            ival = int(item)
        elif isinstance(item, numbers.Real):
            f_item = float(item)
            if (not math.isfinite(f_item)) or (not f_item.is_integer()):
                raise ValueError(f"{flag_name} requires integer entries, got {item!r}")
            ival = int(f_item)
        else:
            raise ValueError(f"{flag_name} contains non-integer entry {item!r}")
        if ival < min_val:
            raise ValueError(f"{flag_name} entries must be >= {min_val}, got {ival!r}")
        out.append(ival)
    return tuple(out)


def _apply_chord_v73_preset(args: argparse.Namespace, device: torch.device) -> argparse.Namespace:
    """Return a resolved copy of `args` applying canonical Chord v7.3 preset defaults (ON by default)
    without overwriting explicit user overrides; `--legacy-v72` / `--no-chord-v73` selects archival
    <= v7.2 defaults (DEPRECATED, `#718`/`#722`)."""
    eff = argparse.Namespace(**vars(args))
    is_v73 = bool(getattr(eff, "chord_v73", True))
    is_pareto = bool(getattr(eff, "pareto_sweep", False))
    bf16_ok = (device.type == "cpu") or (device.type == "cuda" and _device_supports_bf16_ns(device))

    # Normalize optional sentinel flags so downstream code always sees clean concrete values
    if getattr(eff, "attn_mode", None) is None:
        eff.attn_mode = "grouped_paged" if is_v73 else "anchor_exact"
    if getattr(eff, "no_clos3", None) is None:
        eff.no_clos3 = bool(is_v73)
    if getattr(eff, "healing_engine", None) is None:
        eff.healing_engine = bool(is_v73 and (not is_pareto))
    if getattr(eff, "enable_ngram_residual", None) is None:
        eff.enable_ngram_residual = bool(is_v73 and bool(eff.healing_engine))
    if getattr(eff, "freeze_vocab_in_healing", None) is None:
        eff.freeze_vocab_in_healing = bool(is_v73 and bool(eff.healing_engine))

    # B3: Respect explicit --o6-fp32-ns / --o6-bf16-ns overrides mutually exclusively!
    o6_bf16_raw = getattr(eff, "o6_bf16_ns", None)
    o6_fp32_raw = getattr(eff, "o6_fp32_ns", None)
    if o6_bf16_raw is None:
        eff.o6_bf16_ns = bool(is_v73 and (not is_pareto) and bf16_ok and (o6_fp32_raw is not True))
    if o6_fp32_raw is None:
        eff.o6_fp32_ns = bool(
            is_v73 and (not is_pareto) and (not bf16_ok) and device.type == "cuda" and (o6_bf16_raw is not True)
        )

    # B4: Resolve AMP first and gate BF16 healing defaults on non-conflicting effective overrides!
    amp_raw = "auto" if getattr(eff, "amp_dtype", None) is None else str(eff.amp_dtype).strip().lower()
    if is_v73 and amp_raw == "auto" and bool(eff.healing_engine) and bf16_ok:
        eff.amp_dtype = "bf16"
        amp_raw = "bf16"
    eff_amp_is_bf16 = (amp_raw in ("bf16", "bfloat16")) and bf16_ok
    fp16_vocab_explicit_true = getattr(eff, "fp16_vocab_weights", None) is True
    if getattr(eff, "bf16_lm_head_kl", None) is None:
        eff.bf16_lm_head_kl = bool(
            is_v73
            and bool(eff.healing_engine)
            and eff_amp_is_bf16
            and bool(eff.freeze_vocab_in_healing)
            and (not fp16_vocab_explicit_true)
        )
    if getattr(eff, "bf16_teacher_train", None) is None:
        eff.bf16_teacher_train = bool(is_v73 and bool(eff.healing_engine) and eff_amp_is_bf16)
    return eff


def _resolve_v73_compile_and_tier1_options(
    args: argparse.Namespace,
    *,
    is_smoke: bool = False,
) -> dict[str, Any]:
    """Fail-closed validation and resolution of all Track 3 (`#721`) and Track 4 (`#720`)
    Chord v7.3 compile-optimality & Tier-1 CLI options."""
    is_v73 = bool(getattr(args, "chord_v73", True))

    mode_raw = getattr(args, "swiglu_compress_mode", None)
    swiglu_mode = ("obs_hybrid" if is_v73 else "ward_legacy") if mode_raw is None else str(mode_raw).strip()
    if swiglu_mode not in _VALID_SWIGLU_COMPRESS_MODES:
        raise ValueError(
            f"--swiglu-compress-mode must be one of {_VALID_SWIGLU_COMPRESS_MODES}, got {swiglu_mode!r}"
        )

    per_layer_ffn = _parse_csv_ints(getattr(args, "per_layer_ffn_sizes", None), "--per-layer-ffn-sizes", min_val=1)
    dp_raw = getattr(args, "enable_nonuniform_ffn_dp", None)
    if per_layer_ffn is not None:
        if dp_raw is True:
            raise ValueError(
                "--per-layer-ffn-sizes cannot be combined with explicit --enable-nonuniform-ffn-dp"
            )
        enable_dp = False
    else:
        enable_dp = bool(is_v73) if dp_raw is None else bool(dp_raw)

    needs_ffn_x = bool(swiglu_mode in ("ward_exact", "obs_prune", "obs_hybrid") or enable_dp)
    mfx_raw = getattr(args, "max_ffn_x_samples", None)
    if mfx_raw is None:
        max_ffn_x_samples = 4096 if (is_v73 or needs_ffn_x) else 0
    else:
        if isinstance(mfx_raw, (bool, np.bool_)) or (not isinstance(mfx_raw, int)) or mfx_raw < 0:
            raise ValueError(f"--max-ffn-x-samples must be int >= 0, got {mfx_raw!r}")
        max_ffn_x_samples = int(mfx_raw)
    if needs_ffn_x and max_ffn_x_samples <= 0:
        raise ValueError(
            f"--max-ffn-x-samples must be > 0 when --swiglu-compress-mode={swiglu_mode!r} or "
            f"--enable-nonuniform-ffn-dp={enable_dp}, got {max_ffn_x_samples}"
        )

    def _req_int_ge(name: str, default_val: int, min_v: int) -> int:
        raw_v = getattr(args, name, default_val)
        if isinstance(raw_v, (bool, np.bool_)) or (not isinstance(raw_v, int)) or raw_v < min_v:
            raise ValueError(f"--{name.replace('_', '-')} must be int >= {min_v}, got {raw_v!r}")
        return int(raw_v)

    def _req_float(name: str, default_val: float) -> float:
        raw_v = getattr(args, name, default_val)
        if isinstance(raw_v, (bool, np.bool_)):
            raise ValueError(f"--{name.replace('_', '-')} must be a real float, got {raw_v!r}")
        return float(raw_v)

    obs_alpha = _req_float("obs_damping_alpha", 0.03)
    if (not math.isfinite(obs_alpha)) or obs_alpha <= 0.0:
        raise ValueError(f"--obs-damping-alpha must be finite > 0, got {obs_alpha!r}")
    obs_grid = _parse_csv_floats(getattr(args, "obs_damping_grid", None), "--obs-damping-grid", min_val=0.0, strict_min=True)
    obs_rounds = _req_int_ge("obs_block_rounds", 1, 1)
    obs_val_frac = _req_float("obs_val_frac", 0.15)
    if (not math.isfinite(obs_val_frac)) or not (0.0 <= obs_val_frac <= 0.5):
        raise ValueError(f"--obs-val-frac must be finite in [0, 0.5], got {obs_val_frac!r}")
    obs_cos = _req_float("obs_merge_cos_thresh", 0.98)
    if (not math.isfinite(obs_cos)) or not (0.0 < obs_cos <= 1.0):
        raise ValueError(f"--obs-merge-cos-thresh must be finite in (0, 1], got {obs_cos!r}")
    obs_rms = _req_float("obs_merge_max_rms_ratio", 1.5)
    if (not math.isfinite(obs_rms)) or obs_rms < 1.0:
        raise ValueError(f"--obs-merge-max-rms-ratio must be finite >= 1.0, got {obs_rms!r}")
    obs_topk = _req_int_ge("obs_merge_topk", 8, 1)
    obs_rare = _req_float("obs_rare_neff_min", 8.0)
    if (not math.isfinite(obs_rare)) or obs_rare < 0.0:
        raise ValueError(f"--obs-rare-neff-min must be finite >= 0, got {obs_rare!r}")

    dp_q_raw = getattr(args, "ffn_dp_quantum", None)
    if dp_q_raw is None:
        dp_quantum = 8 if (is_smoke and enable_dp) else 128
    else:
        if isinstance(dp_q_raw, (bool, np.bool_)) or (not isinstance(dp_q_raw, int)) or dp_q_raw < 1:
            raise ValueError(f"--ffn-dp-quantum must be int >= 1, got {dp_q_raw!r}")
        dp_quantum = int(dp_q_raw)
    dp_min = getattr(args, "ffn_dp_min_width", None)
    if dp_min is not None:
        if isinstance(dp_min, (bool, np.bool_)) or (not isinstance(dp_min, int)) or dp_min < 1:
            raise ValueError(f"--ffn-dp-min-width must be int >= 1, got {dp_min!r}")
        dp_min = int(dp_min)
    dp_max = getattr(args, "ffn_dp_max_width", None)
    if dp_max is not None:
        if isinstance(dp_max, (bool, np.bool_)) or (not isinstance(dp_max, int)) or dp_max < 1:
            raise ValueError(f"--ffn-dp-max-width must be int >= 1, got {dp_max!r}")
        dp_max = int(dp_max)
    if dp_min is not None and dp_max is not None and dp_min > dp_max:
        raise ValueError(f"--ffn-dp-min-width ({dp_min}) must be <= --ffn-dp-max-width ({dp_max})")
    dp_cands = _parse_csv_ints(getattr(args, "ffn_dp_candidate_widths", None), "--ffn-dp-candidate-widths", min_val=1)
    if dp_cands is not None:
        if dp_min is not None and any(w < dp_min for w in dp_cands):
            raise ValueError(
                f"--ffn-dp-candidate-widths ({dp_cands}) contains width < --ffn-dp-min-width ({dp_min})"
            )
        if dp_max is not None and any(w > dp_max for w in dp_cands):
            raise ValueError(
                f"--ffn-dp-candidate-widths ({dp_cands}) contains width > --ffn-dp-max-width ({dp_max})"
            )
    if enable_dp or (dp_q_raw is not None):
        if dp_min is not None and (dp_min % dp_quantum != 0):
            raise ValueError(
                f"--ffn-dp-min-width ({dp_min}) must be a multiple of --ffn-dp-quantum ({dp_quantum})"
            )
        if dp_max is not None and (dp_max % dp_quantum != 0):
            raise ValueError(
                f"--ffn-dp-max-width ({dp_max}) must be a multiple of --ffn-dp-quantum ({dp_quantum})"
            )
        if dp_cands is not None:
            for wc in dp_cands:
                if wc % dp_quantum != 0:
                    raise ValueError(
                        f"--ffn-dp-candidate-widths entry {wc} is not divisible by --ffn-dp-quantum ({dp_quantum})"
                    )

    # Track 4 Tier-1 options (`#720`)
    t1_eta_raw = getattr(args, "tier1_adaptive_drift_eta", None)
    t1_adaptive_eta = bool(is_v73) if t1_eta_raw is None else bool(t1_eta_raw)
    t1_gam_raw = getattr(args, "tier1_fit_terminal_norm_gamma", None)
    t1_fit_gamma = bool(is_v73) if t1_gam_raw is None else bool(t1_gam_raw)
    t1_gam_ridge = _req_float("tier1_terminal_gamma_ridge", 1e-2)
    if (not math.isfinite(t1_gam_ridge)) or t1_gam_ridge <= 0.0:
        raise ValueError(f"--tier1-terminal-gamma-ridge must be finite > 0, got {t1_gam_ridge!r}")
    t1_gam_ni = _req_int_ge("tier1_terminal_gamma_newton_iters", 3, 1)
    t1_gam_ci = _req_int_ge("tier1_terminal_gamma_cg_iters", 4, 1)
    t1_gam_step = _req_float("tier1_terminal_gamma_max_rel_step", 0.25)
    if (not math.isfinite(t1_gam_step)) or t1_gam_step <= 0.0:
        raise ValueError(f"--tier1-terminal-gamma-max-rel-step must be finite > 0, got {t1_gam_step!r}")

    t1_vp_raw = getattr(args, "tier1_enable_varproj_gate_lm", None)
    t1_varproj = bool(is_v73) if t1_vp_raw is None else bool(t1_vp_raw)
    t1_vp_q = _req_int_ge("tier1_varproj_top_q", 256, 1)
    t1_vp_r = _req_int_ge("tier1_varproj_subspace_r", 16, 1)
    t1_vp_pcg = _req_int_ge("tier1_varproj_pcg_iters", 6, 1)
    t1_vp_grid_raw = getattr(args, "tier1_varproj_lm_damping_grid", None)
    t1_vp_grid = (
        (0.1, 0.5)
        if t1_vp_grid_raw is None
        else _parse_csv_floats(t1_vp_grid_raw, "--tier1-varproj-lm-damping-grid", min_val=0.0, strict_min=True)
    )
    assert t1_vp_grid is not None
    t1_vp_trust = _req_float("tier1_varproj_gate_rms_trust", 0.08)
    if (not math.isfinite(t1_vp_trust)) or t1_vp_trust <= 0.0:
        raise ValueError(f"--tier1-varproj-gate-rms-trust must be finite > 0, got {t1_vp_trust!r}")

    # Track C Tier-1 grouped_paged options (`#788`, `#801`, `#806`):
    # Canonical Chord v7.3 defaults `--attn-mode` to `grouped_paged` and auto-enables both
    # `fit_grouped_paged_calib` and `fit_attn_v_proj_ridge` whenever effective `attn_mode == "grouped_paged"`.
    eff_attn_mode_raw = getattr(args, "attn_mode", None)
    eff_attn_mode = (
        str(eff_attn_mode_raw)
        if eff_attn_mode_raw is not None
        else ("grouped_paged" if is_v73 else "anchor_exact")
    )
    auto_gp_t1 = bool(is_v73 and eff_attn_mode == "grouped_paged")

    t1_gp_cal_raw = getattr(args, "fit_grouped_paged_calib", None)
    t1_fit_gp_calib = auto_gp_t1 if t1_gp_cal_raw is None else bool(t1_gp_cal_raw)
    t1_gp_ridge = _req_float("grouped_paged_calib_ridge", 1e-2)
    if (not math.isfinite(t1_gp_ridge)) or t1_gp_ridge <= 0.0:
        raise ValueError(f"--grouped-paged-calib-ridge must be finite > 0, got {t1_gp_ridge!r}")
    t1_gp_bounds_raw = getattr(args, "grouped_paged_calib_beta_bounds", None)
    if t1_gp_bounds_raw is None:
        t1_gp_bounds: tuple[float, float] = (0.25, 4.0)
    else:
        parsed_b = _parse_csv_floats(
            t1_gp_bounds_raw,
            "--grouped-paged-calib-beta-bounds",
            min_val=0.0,
            strict_min=True,
        )
        if parsed_b is None or len(parsed_b) != 2:
            raise ValueError(
                f"--grouped-paged-calib-beta-bounds must contain exactly 2 positive finite floats 'min,max', got {t1_gp_bounds_raw!r}"
            )
        b_lo, b_hi = float(parsed_b[0]), float(parsed_b[1])
        if not (0.0 < b_lo <= 1.0 <= b_hi):
            raise ValueError(
                f"--grouped-paged-calib-beta-bounds must satisfy 0 < min <= 1.0 <= max, got ({b_lo}, {b_hi})"
            )
        t1_gp_bounds = (b_lo, b_hi)
    t1_gp_bias_max = _req_float("grouped_paged_calib_bias_max", 8.0)
    if (not math.isfinite(t1_gp_bias_max)) or t1_gp_bias_max < 0.0:
        raise ValueError(f"--grouped-paged-calib-bias-max must be finite >= 0, got {t1_gp_bias_max!r}")

    t1_wv_raw = getattr(args, "fit_attn_v_proj_ridge", None)
    t1_fit_wv_ridge = auto_gp_t1 if t1_wv_raw is None else bool(t1_wv_raw)
    t1_wv_grid = _parse_csv_floats(
        getattr(args, "attn_v_proj_ridge_grid", None),
        "--attn-v-proj-ridge-grid",
        min_val=0.0,
        strict_min=True,
    )

    sketch_kwargs = {"max_ffn_x_samples": int(max_ffn_x_samples)}
    transport_kwargs = {
        "swiglu_compress_mode": str(swiglu_mode),
        "obs_damping_alpha": float(obs_alpha),
        "obs_damping_grid": obs_grid,
        "obs_block_rounds": int(obs_rounds),
        "obs_val_frac": float(obs_val_frac),
        "obs_merge_cos_thresh": float(obs_cos),
        "obs_merge_max_rms_ratio": float(obs_rms),
        "obs_merge_topk": int(obs_topk),
        "obs_rare_neff_min": float(obs_rare),
        "enable_nonuniform_ffn_dp": bool(enable_dp),
        "ffn_dp_quantum": int(dp_quantum),
        "ffn_dp_min_width": dp_min,
        "ffn_dp_max_width": dp_max,
        "ffn_dp_candidate_widths": dp_cands,
    }
    tier1_kwargs = {
        "adaptive_drift_eta": bool(t1_adaptive_eta),
        "fit_terminal_norm_gamma": bool(t1_fit_gamma),
        "terminal_gamma_ridge": float(t1_gam_ridge),
        "terminal_gamma_newton_iters": int(t1_gam_ni),
        "terminal_gamma_cg_iters": int(t1_gam_ci),
        "terminal_gamma_max_rel_step": float(t1_gam_step),
        "enable_varproj_gate_lm": bool(t1_varproj),
        "varproj_top_q": int(t1_vp_q),
        "varproj_subspace_r": int(t1_vp_r),
        "varproj_pcg_iters": int(t1_vp_pcg),
        "varproj_lm_damping_grid": tuple(t1_vp_grid),
        "varproj_gate_rms_trust": float(t1_vp_trust),
        "fit_grouped_paged_calib": bool(t1_fit_gp_calib),
        "grouped_paged_calib_ridge": float(t1_gp_ridge),
        "grouped_paged_calib_beta_bounds": tuple(t1_gp_bounds),
        "grouped_paged_calib_bias_max": float(t1_gp_bias_max),
        "fit_attn_v_proj_ridge": bool(t1_fit_wv_ridge),
        "attn_v_proj_ridge_grid": t1_wv_grid,
    }
    return {
        "chord_v73": bool(is_v73),
        "sketch_kwargs": sketch_kwargs,
        "transport_kwargs": transport_kwargs,
        "tier1_kwargs": tier1_kwargs,
        "per_layer_ffn_sizes": per_layer_ffn,
    }


def _filter_supported_v73_kwargs(
    target: Any,
    kwargs: dict[str, Any],
    defaults: dict[str, Any],
    *,
    context: str,
) -> dict[str, Any]:
    """Pass all supported v7.3 kwargs to `target` (function or dataclass); fail closed with
    `ValueError` if any non-default v7.3 option is requested but unsupported by `target`."""
    accepts_var_kw = False
    try:
        sig_params = tuple(inspect.signature(target).parameters.values())
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params)
        supported = {
            p.name
            for p in sig_params
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
    except (TypeError, ValueError):
        supported = {f.name for f in dc_fields(target)}
    if accepts_var_kw:
        return dict(kwargs)
    filtered: dict[str, Any] = {}
    missing_active: list[str] = []
    for k, v in kwargs.items():
        if k in supported:
            filtered[k] = v
        elif v != defaults.get(k):
            missing_active.append(f"{k}={v!r}")
    if missing_active:
        raise ValueError(
            f"{context} does not expose requested Chord v7.3 field(s): {', '.join(missing_active)}"
        )
    return filtered


def _validate_cli_args(
    args: argparse.Namespace,
) -> tuple[str, torch.device, torch.dtype, torch.dtype, torch.dtype | None, torch.device, torch.dtype, bool]:
    """Comprehensive fail-closed preflight validation of mode, precision, seed, architecture,
    loss weights, and SSD arguments BEFORE loading any checkpoint or dataset (B2, B6, B13)."""
    # Mutually exclusive `--mode t4_pilot` vs `--smoke` (B13!)
    if bool(args.smoke) and args.mode is not None and str(args.mode).strip().lower() != "smoke":
        raise ValueError(
            f"Conflicting mode flags: --mode {args.mode!r} cannot be combined with --smoke"
        )
    run_mode = "smoke" if bool(args.smoke) else (str(args.mode).strip().lower() if args.mode is not None else "t4_pilot")
    if run_mode not in ("smoke", "t4_pilot"):
        raise ValueError(f"Unsupported --mode={run_mode!r}; expected 'smoke' or 't4_pilot'")

    # Seed bounds ensuring `seed + 101` and `seed + 202` stay within NumPy's [0, 2^32 - 1] range (B13!)
    seed_i = int(args.seed)
    if not (0 <= seed_i <= 2**32 - 300):
        raise ValueError(f"--seed must lie in [0, 2^32 - 300] so derived arm seeds stay valid, got {seed_i}")

    if args.device == "auto":
        device = torch.device("cuda" if (torch.cuda.is_available() and run_mode != "smoke") else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")

    # Capture raw pre-preset CLI flags before `_apply_chord_v73_preset` mutates defaults (B4, N8!)
    orig_attn_mode_raw = getattr(args, "attn_mode", None)
    orig_no_clos3_raw = getattr(args, "no_clos3", None)
    orig_tie_emb_raw = getattr(args, "tie_word_embeddings", None)
    orig_per_layer_ffn_raw = getattr(args, "per_layer_ffn_sizes", None)
    orig_delta_budget_raw = getattr(args, "delta_state_budget", None)
    orig_fit_gp_raw = getattr(args, "fit_grouped_paged_calib", None)
    orig_fit_wv_raw = getattr(args, "fit_attn_v_proj_ridge", None)
    explicit_cli_args = set(getattr(args, "_explicit_cli_args", ()))

    # B7 / B9: Validate checkpoint path collisions & companion transport checkpoint BEFORE any work!
    is_pareto_raw = bool(getattr(args, "pareto_sweep", False))
    out_resolved = Path(str(args.out)).resolve()
    save_ckpt_raw = getattr(args, "save_student_ckpt", None)
    resume_ckpt_raw = getattr(args, "resume_student_ckpt", None)
    resume_tr_raw = getattr(args, "resume_transport_ckpt", None)
    if save_ckpt_raw is not None:
        if is_pareto_raw:
            raise ValueError("--save-student-ckpt cannot be combined with --pareto-sweep (zero-shot multi-point sweep)")
        if Path(str(save_ckpt_raw)).resolve() == out_resolved:
            raise ValueError(
                f"--save-student-ckpt ({save_ckpt_raw!r}) collides with --out ({args.out!r}); "
                "use distinct paths so Stage 0 JSON does not overwrite the binary checkpoint"
            )
    if resume_tr_raw is not None:
        if resume_ckpt_raw is None:
            raise ValueError("--resume-transport-ckpt requires --resume-student-ckpt")
        if not Path(str(resume_tr_raw)).is_file():
            raise FileNotFoundError(f"--resume-transport-ckpt file not found: {resume_tr_raw!r}")
        if Path(str(resume_tr_raw)).resolve() == out_resolved:
            raise ValueError(
                f"--resume-transport-ckpt ({resume_tr_raw!r}) collides with --out ({args.out!r})"
            )
    ckpt_peek_meta: dict[str, Any] | None = None
    tr_peek_meta: dict[str, Any] | None = None
    ckpt_cfg_peek: dict[str, Any] | None = None
    if resume_ckpt_raw is not None:
        if not Path(str(resume_ckpt_raw)).is_file():
            raise FileNotFoundError(f"--resume-student-ckpt file not found: {resume_ckpt_raw!r}")
        if is_pareto_raw:
            raise ValueError("--resume-student-ckpt cannot be combined with --pareto-sweep")
        if Path(str(resume_ckpt_raw)).resolve() == out_resolved:
            raise ValueError(
                f"--resume-student-ckpt ({resume_ckpt_raw!r}) collides with --out ({args.out!r}); "
                "refusing to overwrite binary checkpoint with JSON report"
            )
        ckpt_peek_meta = _peek_student_checkpoint_meta(resume_ckpt_raw)
        if resume_tr_raw is not None:
            tr_peek_meta = _peek_student_checkpoint_meta(resume_tr_raw)
        if ckpt_peek_meta is not None and ckpt_peek_meta.get("student_config") is not None:
            ckpt_cfg_peek = dict(ckpt_peek_meta["student_config"])
        elif tr_peek_meta is not None and tr_peek_meta.get("student_config") is not None:
            ckpt_cfg_peek = dict(tr_peek_meta["student_config"])
        # Propagate checkpoint attn_mode into pre-preset args when --attn-mode was not explicitly passed
        if orig_attn_mode_raw is None and ckpt_cfg_peek is not None and isinstance(ckpt_cfg_peek.get("attn_mode"), str):
            args = argparse.Namespace(**vars(args))
            args.attn_mode = str(ckpt_cfg_peek["attn_mode"])

    args = _apply_chord_v73_preset(args, device)
    _ = _resolve_v73_compile_and_tier1_options(args, is_smoke=(run_mode == "smoke"))

    # N8: Reject contradictory explicit Track C flags!
    if orig_fit_gp_raw is True and str(args.attn_mode) != "grouped_paged":
        raise ValueError(
            f"--fit-grouped-paged-calib requires effective attn_mode='grouped_paged', got {args.attn_mode!r}"
        )
    if orig_fit_wv_raw is True and str(args.attn_mode) not in ("grouped_paged", "paged_secant"):
        raise ValueError(
            f"--fit-attn-v-proj-ridge requires effective attn_mode in ('grouped_paged', 'paged_secant'), got {args.attn_mode!r}"
        )
    if (not bool(getattr(args, "enable_tier1", True))) and (orig_fit_gp_raw is True or orig_fit_wv_raw is True):
        raise ValueError(
            "Explicit --fit-grouped-paged-calib / --fit-attn-v-proj-ridge cannot be combined with --no-tier1"
        )

    # B4 / B9c: Reject conflicting explicit structural flags against restored checkpoint architecture
    # (handling per-macro tuple Delta dims cleanly!) and conflicting companion configs!
    if resume_ckpt_raw is not None:
        if orig_delta_budget_raw is not None:
            raise ValueError("--delta-state-budget cannot be combined with --resume-student-ckpt")
        if (
            ckpt_peek_meta is not None
            and tr_peek_meta is not None
            and ckpt_peek_meta.get("student_config") is not None
            and tr_peek_meta.get("student_config") is not None
        ):
            _assert_compatible_student_configs(
                mb70.ChordV70Config.from_dict(dict(ckpt_peek_meta["student_config"])),
                mb70.ChordV70Config.from_dict(dict(tr_peek_meta["student_config"])),
                context="--resume-student-ckpt vs --resume-transport-ckpt",
                exc_cls=ValueError,
            )
        if ckpt_cfg_peek is not None:
            ckpt_cfg_obj = mb70.ChordV70Config.from_dict(ckpt_cfg_peek)
            for cli_attr, cfg_attr in (
                ("student_hidden_size", "hidden_size"),
                ("student_ffn_size", "ffn_size"),
                ("student_attn_head_dim", "attn_head_dim"),
            ):
                if cli_attr in explicit_cli_args and int(getattr(args, cli_attr)) != int(getattr(ckpt_cfg_obj, cfg_attr)):
                    raise ValueError(
                        f"Conflicting structural flag --{cli_attr.replace('_', '-')}={getattr(args, cli_attr)} "
                        f"vs checkpoint {cfg_attr}={getattr(ckpt_cfg_obj, cfg_attr)}"
                    )
            saved_delta_dims = [ckpt_cfg_obj.macro_delta_dims(m_i) for m_i in range(int(ckpt_cfg_obj.n_macro_blocks))]
            saved_rk_tuple = tuple(int(rk_m) for rk_m, _ in saved_delta_dims)
            saved_rv_tuple = tuple(int(rv_m) for _, rv_m in saved_delta_dims)
            if "student_delta_k_dim" in explicit_cli_args:
                req_rk = int(args.student_delta_k_dim)
                if any(rk_m != req_rk for rk_m in saved_rk_tuple):
                    raise ValueError(
                        f"Conflicting structural flag --student-delta-k-dim={req_rk} "
                        f"vs checkpoint per-macro delta_head_k_dim={saved_rk_tuple}"
                    )
            if "student_delta_v_dim" in explicit_cli_args:
                req_rv = int(args.student_delta_v_dim)
                if any(rv_m != req_rv for rv_m in saved_rv_tuple):
                    raise ValueError(
                        f"Conflicting structural flag --student-delta-v-dim={req_rv} "
                        f"vs checkpoint per-macro delta_head_v_dim={saved_rv_tuple}"
                    )
            if "clos_b" in explicit_cli_args and ckpt_cfg_obj.clos_b is not None and int(args.clos_b) != int(ckpt_cfg_obj.clos_b):
                raise ValueError(
                    f"Conflicting structural flag --clos-b={args.clos_b} vs checkpoint clos_b={ckpt_cfg_obj.clos_b}"
                )
            if orig_no_clos3_raw is not None and (bool(orig_no_clos3_raw) == bool(ckpt_cfg_obj.use_clos3)):
                raise ValueError(
                    f"Conflicting structural flag --{'no-clos3' if orig_no_clos3_raw else 'use-clos3'} "
                    f"vs checkpoint use_clos3={ckpt_cfg_obj.use_clos3}"
                )
            if orig_tie_emb_raw is not None and (bool(orig_tie_emb_raw) != bool(ckpt_cfg_obj.tie_word_embeddings)):
                raise ValueError(
                    f"Conflicting structural flag --{'tie-word-embeddings' if orig_tie_emb_raw else 'no-tie-word-embeddings'} "
                    f"vs checkpoint tie_word_embeddings={ckpt_cfg_obj.tie_word_embeddings}"
                )
            if orig_per_layer_ffn_raw is not None:
                req_ffn = _parse_csv_ints(orig_per_layer_ffn_raw, "--per-layer-ffn-sizes", min_val=1)
                if req_ffn != ckpt_cfg_obj.resolved_per_layer_ffn_sizes():
                    raise ValueError(
                        f"Conflicting structural flag --per-layer-ffn-sizes={req_ffn} vs checkpoint "
                        f"per_layer_ffn_sizes={ckpt_cfg_obj.resolved_per_layer_ffn_sizes()}"
                    )
        # B9: Preflight actionable error for legacy student_params-only compressed checkpoints missing uq!
        if ckpt_peek_meta is not None and ckpt_peek_meta.get("checkpoint_format") == "student_params_legacy":
            has_uq_any = bool(ckpt_peek_meta.get("has_uq", False)) or bool(
                tr_peek_meta is not None and tr_peek_meta.get("has_uq", False)
            )
            if not has_uq_any:
                if run_mode == "smoke":
                    d_s_eff = int(ckpt_cfg_peek["hidden_size"]) if ckpt_cfg_peek is not None else 16
                    d_t_eff = 32
                elif str(args.model_id).strip().lower() == "qwen/qwen3.5-0.8b":
                    d_s_eff = int(ckpt_cfg_peek["hidden_size"]) if ckpt_cfg_peek is not None else int(args.student_hidden_size)
                    d_t_eff = int(mb70.qwen35_0p8b_config().hidden_size)
                else:
                    d_s_eff, d_t_eff = 0, 0
                if d_s_eff != d_t_eff:
                    raise ValueError(
                        f"Legacy student_params-only checkpoint {resume_ckpt_raw!r} has compressed hidden width "
                        f"(d_S={d_s_eff} != d_T={d_t_eff}) and no 'uq' projection matrix; supply "
                        f"--resume-transport-ckpt <transport_ckpt.pt> (saved by --save-student-ckpt) to resume cleanly"
                    )

    compile_device, compile_solver_dtype, use_megakernel = _resolve_compile_and_megakernel_options(args, device)

    # Strict B2 precision preflight: FP32 master student & teacher weights; CUDA autocast in {none, fp16}!
    teacher_dtype = _parse_dtype(args.teacher_dtype)
    student_dtype = _parse_dtype(args.student_dtype)
    if teacher_dtype != torch.float32:
        raise ValueError(
            f"--teacher-dtype must be float32 for exact HF parity and sound LM-head rounding certificates "
            f"(got {args.teacher_dtype!r}, B2)"
        )
    if student_dtype != torch.float32:
        raise ValueError(
            f"--student-dtype must be float32 for O6 master weights, GradScaler compatibility, and LM-head "
            f"certificates (got {args.student_dtype!r}, B2)"
        )
    use_he_flag = bool(getattr(args, "healing_engine", False))
    amp_raw = "auto" if args.amp_dtype is None else str(args.amp_dtype).strip().lower()
    if amp_raw == "auto":
        amp_dtype: torch.dtype | None = torch.float16 if device.type == "cuda" else None
    elif amp_raw == "none":
        amp_dtype = None
    elif amp_raw in ("fp16", "float16"):
        if device.type != "cuda":
            raise ValueError("--amp-dtype fp16 requires a CUDA device (B2)")
        amp_dtype = torch.float16
    elif amp_raw in ("bf16", "bfloat16"):
        if not use_he_flag:
            raise ValueError(
                "--amp-dtype bf16 is only supported with --healing-engine (legacy non-healing-engine "
                "pilot AMP contract strictly restricts autocast to {auto, none, fp16}; B2)"
            )
        if device.type == "cuda":
            if not _device_supports_bf16_ns(device):
                raise ValueError(
                    "--amp-dtype bf16 requires native BF16 CUDA hardware (SM >= 8.0; rejected on SM < 8.0 / T4)"
                )
        elif device.type != "cpu":
            raise ValueError(f"--amp-dtype bf16 is unsupported on device {device!r}")
        amp_dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported --amp-dtype={args.amp_dtype!r}; expected 'auto', 'none', 'fp16', or 'bf16'")

    eff_fp16_vocab = _resolve_fp16_vocab_weights(args, device, amp_dtype)
    fp16_sc_raw = getattr(args, "fp16_init_scale", 512.0)
    fp16_sc_max = 32768.0 if use_he_flag else _FP16_SCALER_MAX_SCALE
    if isinstance(fp16_sc_raw, bool):
        raise ValueError(
            f"--fp16-init-scale must be a real float in [{_FP16_SCALER_MIN_SCALE}, {fp16_sc_max}], got {fp16_sc_raw!r} (B5)"
        )
    fp16_sc = float(fp16_sc_raw)
    if (not math.isfinite(fp16_sc)) or not (_FP16_SCALER_MIN_SCALE <= fp16_sc <= fp16_sc_max):
        raise ValueError(
            f"--fp16-init-scale must lie in [{_FP16_SCALER_MIN_SCALE}, {fp16_sc_max}], got {fp16_sc!r} (B5)"
        )

    # Structural positive integer checks
    o6_cad_raw = getattr(args, "o6_ns_cadence", 1)
    if isinstance(o6_cad_raw, bool) or (not isinstance(o6_cad_raw, int)) or o6_cad_raw < 1:
        raise ValueError(f"--o6-ns-cadence must be int >= 1, got {o6_cad_raw!r}")
    o6_iters_raw = getattr(args, "o6_ns_iters", 7)
    if isinstance(o6_iters_raw, bool) or (not isinstance(o6_iters_raw, int)) or o6_iters_raw < 1:
        raise ValueError(f"--o6-ns-iters must be int >= 1, got {o6_iters_raw!r}")
    if bool(getattr(args, "o6_bf16_ns", False)) and bool(getattr(args, "o6_fp32_ns", False)):
        raise ValueError("--o6-bf16-ns and --o6-fp32-ns are mutually exclusive")
    eff_freeze_vocab = bool(getattr(args, "freeze_vocab_in_healing", False))
    if bool(getattr(args, "bf16_lm_head_kl", False)):
        if not use_he_flag:
            raise ValueError("--bf16-lm-head-kl requires --healing-engine")
        if amp_dtype != torch.bfloat16:
            raise ValueError(
                f"--bf16-lm-head-kl requires --amp-dtype bf16, got resolved amp_dtype={amp_dtype!r}"
            )
        if not eff_freeze_vocab:
            raise ValueError("--bf16-lm-head-kl requires --freeze-vocab-in-healing")
        if eff_fp16_vocab:
            raise ValueError("--bf16-lm-head-kl conflicts with --fp16-vocab-weights")
    if bool(getattr(args, "bf16_teacher_train", False)):
        if not use_he_flag:
            raise ValueError("--bf16-teacher-train requires --healing-engine")
        if amp_dtype != torch.bfloat16:
            raise ValueError(
                f"--bf16-teacher-train requires --amp-dtype bf16, got resolved amp_dtype={amp_dtype!r}"
            )
    if int(args.seq_len) < 2:
        raise ValueError(f"--seq-len must be >= 2, got {args.seq_len}")
    for flag in (
        "batch_size", "calib_batches", "calib_articles", "heal_pool_batches", "val_batches",
        "grad_accum", "kl_chunk_tokens", "vocab_row_chunk", "clos_b",
        "student_hidden_size", "student_ffn_size", "student_delta_k_dim",
        "student_delta_v_dim", "student_attn_head_dim", "window_size", "page_size",
    ):
        val = int(getattr(args, flag))
        if val <= 0:
            raise ValueError(f"--{flag.replace('_', '-')} must be > 0, got {val}")
    if int(args.secant_rank) < 0:
        raise ValueError(f"--secant-rank must be >= 0, got {args.secant_rank}")
    for flag_ge0 in ("sink_tokens", "page_outliers"):
        raw_ge0 = getattr(args, flag_ge0, 0)
        if isinstance(raw_ge0, (bool, np.bool_)) or (not isinstance(raw_ge0, int)) or raw_ge0 < 0:
            raise ValueError(f"--{flag_ge0.replace('_', '-')} must be int >= 0, got {raw_ge0!r}")
    if str(args.attn_mode) not in ("anchor_exact", "exact", "paged_secant", "grouped_paged"):
        raise ValueError(f"Unsupported --attn-mode={args.attn_mode!r}")

    # Optional compiler & budget args
    if args.delta_state_budget is not None and int(args.delta_state_budget) <= 0:
        raise ValueError(f"--delta-state-budget must be > 0 when specified, got {args.delta_state_budget}")
    for flag in ("clos_gauge_outer_iters", "clos_als_iters", "clos_random_restarts"):
        v = getattr(args, flag)
        if v is not None and int(v) < 0:
            raise ValueError(f"--{flag.replace('_', '-')} must be >= 0, got {v}")
    if args.page_open_tol is not None:
        ptol = float(args.page_open_tol)
        if (not math.isfinite(ptol)) or ptol < 0.0:
            raise ValueError(f"--page-open-tol must be finite >= 0, got {args.page_open_tol!r}")

    # Healing & loss checks (B6, B13! Skipped in --pareto-sweep zero-shot mode)
    is_pareto = bool(getattr(args, "pareto_sweep", False))
    use_healing_engine = bool(getattr(args, "healing_engine", False))
    if run_mode == "smoke" and getattr(args, "tie_word_embeddings", None) is True:
        raise ValueError(
            "--tie-word-embeddings is incompatible with --smoke (smoke planted teacher has "
            "tie_word_embeddings=False and d_S=16 != d_T=32)"
        )
    if is_pareto and args.delta_state_budget is not None:
        raise ValueError(
            "--delta-state-budget cannot be combined with --pareto-sweep "
            "(each Pareto operating point specifies its exact architecture)"
        )
    if is_pareto and getattr(args, "per_layer_ffn_sizes", None) is not None:
        raise ValueError(
            "--per-layer-ffn-sizes cannot be combined with --pareto-sweep "
            "(each Pareto operating point specifies its exact architecture)"
        )
    if is_pareto and use_healing_engine:
        raise ValueError("--healing-engine cannot be combined with --pareto-sweep (zero-shot mode)")
    eff_heal_steps = 0 if is_pareto else (int(args.heal_steps) if args.heal_steps is not None else (6 if run_mode == "smoke" else 400))
    if eff_heal_steps < 0:
        raise ValueError(f"--heal-steps must be >= 0, got {eff_heal_steps}")
    if (
        resume_ckpt_raw is not None
        and eff_heal_steps > 0
        and ckpt_peek_meta is not None
        and (bool(ckpt_peek_meta.get("has_ngram_residual", False)) or bool(ckpt_peek_meta.get("has_ngram_buffers", False)))
        and (not bool(getattr(args, "reset_resumed_ngram_on_heal", False)))
    ):
        raise ValueError(
            f"Resumed checkpoint {resume_ckpt_raw!r} includes a deployed N-gram residual that cannot be continued "
            f"in-place during Stage 6 healing (--heal-steps={eff_heal_steps} > 0); pass --heal-steps 0 to preserve "
            f"and re-export it, or pass --reset-resumed-ngram-on-heal to explicitly discard/reinitialize it"
        )
    if args.eval_every is not None and int(args.eval_every) <= 0:
        raise ValueError(f"--eval-every must be > 0, got {args.eval_every}")
    for flag in ("heal_lr", "heal_wd", "rms_floor", "kl_weight", "hidden_mse_weight", "ce_weight"):
        fval = float(getattr(args, flag))
        if (not math.isfinite(fval)) or fval < 0.0:
            raise ValueError(f"--{flag.replace('_', '-')} must be finite >= 0, got {fval!r}")
    hdw_raw = getattr(args, "hidden_distill_weight", None)
    if hdw_raw is not None:
        hdw_f = float(hdw_raw)
        if (not math.isfinite(hdw_f)) or hdw_f < 0.0:
            raise ValueError(f"--hidden-distill-weight must be finite >= 0, got {hdw_raw!r}")
    tvk_raw = getattr(args, "target_val_kl", None)
    if tvk_raw is not None:
        tvk_f = float(tvk_raw)
        if (not math.isfinite(tvk_f)) or tvk_f < 0.0:
            raise ValueError(f"--target-val-kl must be finite >= 0 or None, got {tvk_raw!r}")
    hw_raw = getattr(args, "healing_warmup_steps", None)
    if hw_raw is not None and int(hw_raw) < 0:
        raise ValueError(f"--healing-warmup-steps must be >= 0, got {hw_raw!r}")
    hlmr_f = float(getattr(args, "healing_lr_min_ratio", 0.02))
    if (not math.isfinite(hlmr_f)) or not (0.0 <= hlmr_f <= 1.0):
        raise ValueError(f"--healing-lr-min-ratio must lie in [0, 1], got {hlmr_f!r}")
    hce_i = int(getattr(args, "healing_checkpoint_every", 250))
    if hce_i < 0:
        raise ValueError(f"--healing-checkpoint-every must be >= 0, got {hce_i!r}")
    if int(getattr(args, "ngram_rank", 64)) < 1:
        raise ValueError("--ngram-rank must be >= 1")
    if int(getattr(args, "ngram_buckets", 65536)) < 1:
        raise ValueError("--ngram-buckets must be >= 1")
    if not (2 <= int(getattr(args, "ngram_order", 3)) <= 8):
        raise ValueError("--ngram-order must lie in [2, 8]")
    ng_sh = float(getattr(args, "ngram_shrinkage", 0.1))
    if (not math.isfinite(ng_sh)) or ng_sh < 0.0:
        raise ValueError(f"--ngram-shrinkage must be finite >= 0, got {ng_sh!r}")
    eff_hid_w = (
        float(args.hidden_mse_weight)
        if (not use_healing_engine or hdw_raw is None)
        else float(hdw_raw)
    )
    if eff_heal_steps > 0:
        if float(args.heal_lr) <= 0.0:
            raise ValueError(f"--heal-lr must be > 0 when --heal-steps={eff_heal_steps} > 0 (refusing no-op healing, B6)")
        if float(args.kl_weight) + eff_hid_w + float(args.ce_weight) <= 0.0:
            raise ValueError("At least one of --kl-weight, --hidden-mse-weight/--hidden-distill-weight, --ce-weight must be > 0 when healing (B6)")
        if float(args.kl_weight) + float(args.ce_weight) <= 0.0:
            raise ValueError(
                "At least one of --kl-weight or --ce-weight must be > 0 when healing so lm_head receives gradients "
                "and full O6 persistent state allocation (A1)"
            )
        if float(args.heal_lr) * float(args.heal_wd) >= 0.5:
            raise ValueError(
                f"--heal-lr * --heal-wd ({float(args.heal_lr) * float(args.heal_wd):.4g}) must be < 0.5 for exact_k_factor_wd (B13)"
            )
    for flag in ("norm_box_bound", "o6_trust_budget_scale", "ssd_zipf_alpha"):
        fval = float(getattr(args, flag))
        if (not math.isfinite(fval)) or fval <= 0.0:
            raise ValueError(f"--{flag.replace('_', '-')} must be finite > 0, got {fval!r}")
    gg = float(args.guard_gamma)
    if (not math.isfinite(gg)) or (not (0.0 <= gg <= opt67.MAX_GUARD_GAMMA)):
        raise ValueError(f"--guard-gamma must lie in [0, {opt67.MAX_GUARD_GAMMA}], got {gg!r}")

    if not (1 <= int(args.ssd_cache_entries) < int(args.ssd_table_entries)):
        raise ValueError(
            f"Expected 1 <= --ssd-cache-entries ({args.ssd_cache_entries}) < --ssd-table-entries ({args.ssd_table_entries})"
        )
    if int(args.ssd_queries) <= 0:
        raise ValueError(f"--ssd-queries must be > 0, got {args.ssd_queries}")

    # Preflight architecture & Stage-2 S2 VRAM check for default Qwen3.5-0.8B if in t4_pilot (B7, B1, B4, N4!)
    # Skip unused CLI-default student config build AND Stage-2 S2 VRAM guard when resuming a student checkpoint!
    if (
        run_mode == "t4_pilot"
        and str(args.model_id).strip().lower() == "qwen/qwen3.5-0.8b"
        and resume_ckpt_raw is None
    ):
        q_cfg = mb70.qwen35_0p8b_config()
        if not is_pareto:
            _ = build_t4_student_config(q_cfg, args)
        else:
            for pt in _pareto_operating_points(q_cfg, is_smoke=False):
                _ = _build_pareto_student_config(q_cfg, pt, args)
        total_vram_b = _cuda_total_vram_bytes(device)
        if total_vram_b is not None:
            s_per_tok = (
                int(q_cfg.n_macro_blocks)
                * int(q_cfg.delta_per_macro)
                * int(q_cfg.delta_num_v_heads)
                * int(q_cfg.delta_head_k_dim)
                * int(q_cfg.delta_head_v_dim)
                * 4
            )
            teacher_w_est = 753_000_000 * 4
            hard_s2_budget = int(0.78 * float(total_vram_b)) - teacher_w_est
            adj_mult = 2 if int(args.calib_batches) >= 2 else 1
            min_s2_b1_bytes = adj_mult * int(args.seq_len) * s_per_tok
            if min_s2_b1_bytes > hard_s2_budget:
                max_seq_safe = max(0, hard_s2_budget // max(1, adj_mult * s_per_tok))
                raise ValueError(
                    f"Preflight Stage-2 S2 VRAM guard: --seq-len={args.seq_len} with --calib-batches={args.calib_batches} "
                    f"({adj_mult} concurrent trace(s)) on Qwen3.5-0.8B requires "
                    f"{min_s2_b1_bytes / (1024.0 ** 3):.2f} GiB FP32 S_states even at B=1 on a "
                    f"{total_vram_b / (1024.0 ** 3):.2f} GiB GPU (max safe --seq-len ~{max_seq_safe}) (B1)"
                )

    return run_mode, device, teacher_dtype, student_dtype, amp_dtype, compile_device, compile_solver_dtype, use_megakernel


def _apply_and_evaluate_tier1_alignment(
    *,
    teacher: mb70.QwenHybridTeacher,
    student: mb70.ChordV70Model,
    uq: torch.Tensor,
    lam_width: float,
    calib_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    val_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    cert_probe_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    teacher_eval: dict[str, Any],
    eval_pre_tier1: dict[str, Any],
    kl_chunk_tokens: int,
    vocab_row_chunk: int,
    val_scored_utf8_bytes: int | None,
    device: torch.device,
    label: str,
    tier1_v73_kwargs: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], tr70.MasterTransportCertificate, dict[str, Any]]:
    """Run Tier-1 zero-backprop alignment in-place on `student` (preserving pilot-owned
    megakernel hooks), verify strict zero-backprop on teacher & student, evaluate BOTH
    pure scale-folded `beta*` (0 extra params) and `beta* + b_v` marginal prior on held-out
    validation, log held-out validation Block-0 sublayer drift before & after, re-certify
    via `certify_transport_v70_streamed`, and release temporary `logit_bias` cleanly."""
    t1 = _import_tier1_alignment()
    val_drift_batches = list(val_batches[:2])
    drift_before_val = t1.diagnose_per_sublayer_drift(
        teacher,
        student,
        uq,
        lam_width,
        val_drift_batches,
        device=device,
        use_megakernel=False,
    )

    t1_extra = (
        _filter_supported_v73_kwargs(
            t1.Tier1AlignmentConfig,
            tier1_v73_kwargs,
            _V73_TIER1_DEFAULTS,
            context="Tier1AlignmentConfig",
        )
        if tier1_v73_kwargs
        else {}
    )
    t1_cfg = t1.Tier1AlignmentConfig(
        vocab_chunk_size=int(vocab_row_chunk),
        val_split_frac=0.15,
        **t1_extra,
    )
    t0_t1 = time.perf_counter()
    # Pilot owns teacher/student megakernel hooks; pass use_megakernel=False so hooks remain intact.
    t1_res = t1.apply_tier1_zero_backprop_alignment(
        teacher,
        student,
        uq,
        lam_width,
        calib_batches,
        cfg=t1_cfg,
        device=device,
        use_megakernel=False,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t1_wall_s = time.perf_counter() - t0_t1

    zero_bp_ok = bool(
        bool(t1_res.zero_backprop_verified)
        and all(p.grad is None for p in teacher.parameters())
        and all(p.grad is None for p in student.parameters())
    )
    if not zero_bp_ok:
        raise AssertionError(f"Tier-1 zero-backprop invariant violated on {label!r}!")

    beta_star = float(t1_res.beta_star)
    beta_prior = float(t1_res.beta_prior)
    alpha_prior = float(t1_res.alpha_prior)
    prior_logit_scale = float(t1_res.prior_logit_scale)
    has_logit_bias = t1_res.logit_bias is not None
    t1_diag = dict(t1_res.diagnostics)

    # Mode 1: Pure scale-folded `beta*` deployed directly in weights (ZERO extra params -> Stage 4/5/6!)
    eval_post_beta = evaluate_model_vs_teacher(
        teacher,
        student,
        val_batches,
        uq=uq,
        lam_width=lam_width,
        kl_chunk_tokens=int(kl_chunk_tokens),
        val_scored_utf8_bytes=val_scored_utf8_bytes,
    )
    eval_post_beta["val_nll_gap_vs_teacher"] = abs(
        float(eval_post_beta["val_nll"]) - float(teacher_eval["val_nll"])
    )

    # Mode 2: Scale-folded `beta*` + marginal prior `b_v` (applied cleanly via `prior_logit_scale = beta_prior / beta_star`)
    try:
        if has_logit_bias or abs(prior_logit_scale - 1.0) > 1.0e-12:
            eval_post_prior = evaluate_model_vs_teacher(
                teacher,
                student,
                val_batches,
                uq=uq,
                lam_width=lam_width,
                kl_chunk_tokens=int(kl_chunk_tokens),
                val_scored_utf8_bytes=val_scored_utf8_bytes,
                logit_scale=prior_logit_scale,
                logit_bias=t1_res.logit_bias,
            )
            eval_post_prior["val_nll_gap_vs_teacher"] = abs(
                float(eval_post_prior["val_nll"]) - float(teacher_eval["val_nll"])
            )
        else:
            eval_post_prior = dict(eval_post_beta)
    finally:
        # Release `[V]` marginal prior bias immediately so ZERO extra GPU/CPU tensor lingers before Stage 6!
        t1_res.logit_bias = None
        del t1_res

    drift_after_val = t1.diagnose_per_sublayer_drift(
        teacher,
        student,
        uq,
        lam_width,
        val_drift_batches,
        device=device,
        use_megakernel=False,
    )

    cert_post = certify_transport_v70_streamed(
        teacher,
        student,
        cert_probe_batches,
        uq,
        lam_width,
    )
    if not cert_post.all_certificates_valid:
        raise AssertionError(
            f"Post-Tier-1 student on {label!r} failed transport certification with {cert_post.total_violations} violations!"
        )

    tier1_summary: dict[str, Any] = {
        "enabled": True,
        "wall_time_s": float(t1_wall_s),
        "zero_backprop_verified": bool(zero_bp_ok),
        "beta_star": float(beta_star),
        "beta_prior": float(beta_prior),
        "alpha_prior": float(alpha_prior),
        "prior_logit_scale": float(prior_logit_scale),
        "has_logit_bias": bool(has_logit_bias),
        "calib_split": _to_jsonable(t1_diag.get("calib_split")),
        "grouped_paged_calib": _to_jsonable(t1_diag.get("grouped_paged_calib")),
        "attn_v_proj_ridge": _to_jsonable(t1_diag.get("attn_v_proj_ridge")),
        "grouped_paged_calib_buffers": (
            _extract_grouped_paged_calib_stats(student)
            if str(student.cfg.attn_mode) == "grouped_paged"
            else None
        ),
        "sequential_ridge": _to_jsonable(t1_diag.get("sequential_ridge")),
        "lm_head_lift": _to_jsonable(t1_diag.get("lm_head_lift")),
        "logit_calibration": _to_jsonable(t1_diag.get("logit_calibration")),
        "drift_before_calib_val": _to_jsonable(t1_diag.get("drift_before")),
        "drift_after_calib_val": _to_jsonable(t1_diag.get("drift_after")),
        "drift_before_val": _to_jsonable(drift_before_val),
        "drift_after_val": _to_jsonable(drift_after_val),
        "val_kl_pre_tier1": float(eval_pre_tier1["teacher_student_kl_mean"]),
        "val_kl_post_tier1_beta_only": float(eval_post_beta["teacher_student_kl_mean"]),
        "val_kl_post_tier1_beta_plus_prior": float(eval_post_prior["teacher_student_kl_mean"]),
        "val_ppl_pre_tier1": eval_pre_tier1["val_ppl"],
        "val_ppl_post_tier1_beta_only": eval_post_beta["val_ppl"],
        "val_ppl_post_tier1_beta_plus_prior": eval_post_prior["val_ppl"],
    }
    return eval_post_beta, eval_post_prior, cert_post, tier1_summary


def _resolve_fp16_vocab_weights(
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> bool:
    """Resolve optional native FP16 vocab weights (`#535`): default True on CUDA FP16, False on CPU."""
    raw = getattr(args, "fp16_vocab_weights", None)
    if raw is None:
        return bool(device.type == "cuda" and amp_dtype == torch.float16)
    if bool(raw) and device.type != "cuda":
        raise ValueError("--fp16-vocab-weights requires a CUDA device (#535)")
    return bool(raw)


def _pareto_operating_points(
    teacher_cfg: mb70.QwenHybridTeacherConfig,
    *,
    is_smoke: bool,
) -> list[dict[str, Any]]:
    """Return the validated zero-shot Pareto sweep operating points for `t4_pilot` (6 points
    including `B_near_lossless` `896/3072`, #533!) or `--smoke` (3 fast CPU points)."""
    if is_smoke:
        d_t = int(teacher_cfg.hidden_size)
        ffn_t = int(teacher_cfg.ffn_size)
        return [
            {
                "name": "A_identity",
                "description": f"Exact identity control ({d_t}/{ffn_t}/{teacher_cfg.delta_head_k_dim}/{teacher_cfg.delta_head_v_dim}/{teacher_cfg.attn_head_dim} Dense)",
                "hidden_size": d_t,
                "ffn_size": ffn_t,
                "delta_head_k_dim": int(teacher_cfg.delta_head_k_dim),
                "delta_head_v_dim": int(teacher_cfg.delta_head_v_dim),
                "attn_head_dim": int(teacher_cfg.attn_head_dim),
                "use_clos3": False,
                "clos_b": None,
                "is_identity": True,
            },
            {
                "name": "B_near_lossless",
                "description": f"Near-lossless Dense ({max(8, (d_t * 3) // 4)}/{max(16, (ffn_t * 3) // 4)}/{teacher_cfg.delta_head_k_dim}/{teacher_cfg.delta_head_v_dim}/{teacher_cfg.attn_head_dim} Dense)",
                "hidden_size": max(8, (d_t * 3) // 4),
                "ffn_size": max(16, (ffn_t * 3) // 4),
                "delta_head_k_dim": int(teacher_cfg.delta_head_k_dim),
                "delta_head_v_dim": int(teacher_cfg.delta_head_v_dim),
                "attn_head_dim": int(teacher_cfg.attn_head_dim),
                "use_clos3": False,
                "clos_b": None,
                "is_identity": False,
            },
            {
                "name": "F_aggressive_clos3",
                "description": f"Aggressive Clos-3 b=4 ({max(4, d_t // 2)}/{max(8, ffn_t // 2)}/{max(4, (int(teacher_cfg.delta_head_k_dim) * 3) // 4)}/{teacher_cfg.delta_head_v_dim}/{teacher_cfg.attn_head_dim} Clos-3)",
                "hidden_size": max(4, d_t // 2),
                "ffn_size": max(8, ffn_t // 2),
                "delta_head_k_dim": max(4, (int(teacher_cfg.delta_head_k_dim) * 3) // 4),
                "delta_head_v_dim": int(teacher_cfg.delta_head_v_dim),
                "attn_head_dim": int(teacher_cfg.attn_head_dim),
                "use_clos3": True,
                "clos_b": 4,
                "is_identity": False,
            },
        ]

    # Full 6-point Astra Pareto frontier for Qwen3.5-0.8B (1024/3584/128/128/256, #533!)
    points = [
        {
            "name": "A_identity",
            "description": "Exact tied-embedding identity control (1024/3584/128/128/256 Dense)",
            "hidden_size": int(teacher_cfg.hidden_size),
            "ffn_size": int(teacher_cfg.ffn_size),
            "delta_head_k_dim": int(teacher_cfg.delta_head_k_dim),
            "delta_head_v_dim": int(teacher_cfg.delta_head_v_dim),
            "attn_head_dim": int(teacher_cfg.attn_head_dim),
            "use_clos3": False,
            "clos_b": None,
            "is_identity": True,
        },
        {
            "name": "B_near_lossless",
            "description": "Near-lossless Dense with 100% Delta/Attn (896/3072/128/128/256 Dense)",
            "hidden_size": 896,
            "ffn_size": 3072,
            "delta_head_k_dim": 128,
            "delta_head_v_dim": 128,
            "attn_head_dim": 256,
            "use_clos3": False,
            "clos_b": None,
            "is_identity": False,
        },
        {
            "name": "C_fidelity_sweet_spot",
            "description": "Fidelity sweet-spot Dense with 100% Delta/Attn (768/2688/128/128/256 Dense)",
            "hidden_size": 768,
            "ffn_size": 2688,
            "delta_head_k_dim": 128,
            "delta_head_v_dim": 128,
            "attn_head_dim": 256,
            "use_clos3": False,
            "clos_b": None,
            "is_identity": False,
        },
        {
            "name": "D_2x_core_sweet_spot",
            "description": "~2x core sweet-spot Dense (640/2688/128/96/256 Dense)",
            "hidden_size": 640,
            "ffn_size": 2688,
            "delta_head_k_dim": 128,
            "delta_head_v_dim": 96,
            "attn_head_dim": 256,
            "use_clos3": False,
            "clos_b": None,
            "is_identity": False,
        },
        {
            "name": "E_aggressive_dense",
            "description": "Aggressive Dense compression (512/1792/64/96/128 Dense)",
            "hidden_size": 512,
            "ffn_size": 1792,
            "delta_head_k_dim": 64,
            "delta_head_v_dim": 96,
            "attn_head_dim": 128,
            "use_clos3": False,
            "clos_b": None,
            "is_identity": False,
        },
        {
            "name": "F_aggressive_clos3",
            "description": "Aggressive Clos-3 b=16 compression (512/1792/64/96/128 Clos-3)",
            "hidden_size": 512,
            "ffn_size": 1792,
            "delta_head_k_dim": 64,
            "delta_head_v_dim": 96,
            "attn_head_dim": 128,
            "use_clos3": True,
            "clos_b": 16,
            "is_identity": False,
        },
    ]
    t_rot_dim = int(teacher_cfg.rotary_dim)
    for pt in points:
        if (
            int(pt["hidden_size"]) > int(teacher_cfg.hidden_size)
            or int(pt["ffn_size"]) > int(teacher_cfg.ffn_size)
            or int(pt["delta_head_k_dim"]) > int(teacher_cfg.delta_head_k_dim)
            or int(pt["delta_head_v_dim"]) > int(teacher_cfg.delta_head_v_dim)
            or int(pt["attn_head_dim"]) < t_rot_dim
        ):
            raise ValueError(
                f"Pareto operating point {pt['name']!r} is incompatible with teacher config "
                f"(d={teacher_cfg.hidden_size}, ffn={teacher_cfg.ffn_size}, "
                f"rk={teacher_cfg.delta_head_k_dim}, rv={teacher_cfg.delta_head_v_dim}, "
                f"rot_dim={t_rot_dim})"
            )
    return points


def _build_pareto_student_config(
    teacher_cfg: mb70.QwenHybridTeacherConfig,
    pt: dict[str, Any],
    args: argparse.Namespace,
) -> mb70.ChordV70Config:
    """Build exact RoPE-aligned `ChordV70Config` for one Pareto operating point."""
    d_s = int(pt["hidden_size"])
    ffn_s = int(pt["ffn_size"])
    rk = int(pt["delta_head_k_dim"])
    rv = int(pt["delta_head_v_dim"])
    attn_hd = int(pt["attn_head_dim"])
    use_clos3 = bool(pt["use_clos3"])
    clos_b = int(pt["clos_b"]) if (use_clos3 and pt["clos_b"] is not None) else None
    is_identity = bool(pt.get("is_identity", False))
    t_rot_dim = int(teacher_cfg.rotary_dim)
    if attn_hd < t_rot_dim:
        raise ValueError(f"Pareto point {pt['name']!r}: attn_head_dim ({attn_hd}) < teacher rotary_dim ({t_rot_dim})")
    s_partial_rotary = float(t_rot_dim) / float(attn_hd)
    is_v73 = bool(getattr(args, "chord_v73", True))
    tie_opt = getattr(args, "tie_word_embeddings", None)
    if is_identity:
        if tie_opt is False and bool(teacher_cfg.tie_word_embeddings):
            raise ValueError(
                f"Pareto point {pt['name']!r}: --no-tie-word-embeddings conflicts with tied teacher identity control"
            )
        if tie_opt is True and (not bool(teacher_cfg.tie_word_embeddings)):
            raise ValueError(
                f"Pareto point {pt['name']!r}: --tie-word-embeddings requested, but teacher has tie_word_embeddings=False"
            )
        tie_emb = bool(teacher_cfg.tie_word_embeddings)
    elif tie_opt is None:
        tie_emb = bool(is_v73 and d_s == int(teacher_cfg.hidden_size) and bool(teacher_cfg.tie_word_embeddings))
    else:
        tie_emb = bool(tie_opt)
        if tie_emb:
            if d_s != int(teacher_cfg.hidden_size):
                raise ValueError(
                    f"Pareto point {pt['name']!r}: --tie-word-embeddings requires point hidden_size ({d_s}) == "
                    f"teacher hidden_size ({teacher_cfg.hidden_size})"
                )
            if not bool(teacher_cfg.tie_word_embeddings):
                raise ValueError(
                    f"Pareto point {pt['name']!r}: --tie-word-embeddings requested, but teacher has tie_word_embeddings=False"
                )
    absorbed_gains = not tie_emb
    eff_attn_mode = (
        str(args.attn_mode)
        if getattr(args, "attn_mode", None) is not None
        else ("grouped_paged" if is_v73 else "anchor_exact")
    )
    return mb70.ChordV70Config(
        vocab_size=int(teacher_cfg.vocab_size),
        hidden_size=d_s,
        n_macro_blocks=int(teacher_cfg.n_macro_blocks),
        delta_per_macro=int(teacher_cfg.delta_per_macro),
        ffn_size=ffn_s,
        delta_num_k_heads=int(teacher_cfg.delta_num_k_heads),
        delta_num_v_heads=int(teacher_cfg.delta_num_v_heads),
        delta_head_k_dim=rk,
        delta_head_v_dim=rv,
        conv_kernel_size=int(teacher_cfg.conv_kernel_size),
        attn_num_q_heads=int(teacher_cfg.attn_num_q_heads),
        attn_num_kv_heads=int(teacher_cfg.attn_num_kv_heads),
        attn_head_dim=attn_hd,
        partial_rotary_factor=s_partial_rotary,
        rope_theta=float(teacher_cfg.rope_theta),
        rms_norm_eps=float(teacher_cfg.rms_norm_eps),
        clos_b=clos_b,
        use_clos3=use_clos3,
        strict_clos3=use_clos3,
        # Force exact anchor attention on A_identity control regardless of --attn-mode (B3!)
        attn_mode=("anchor_exact" if is_identity else eff_attn_mode),
        window_size=int(args.window_size),
        page_size=int(args.page_size),
        secant_rank=int(args.secant_rank),
        page_open_tol=args.page_open_tol,
        sink_tokens=int(getattr(args, "sink_tokens", 4)),
        page_outliers=int(getattr(args, "page_outliers", 1)),
        tie_word_embeddings=tie_emb,
        absorbed_rms_gains=absorbed_gains,
    )


def run_pilot(args: argparse.Namespace) -> dict[str, Any]:
    (
        run_mode,
        device,
        teacher_dtype,
        student_dtype,
        amp_dtype,
        compile_device,
        compile_solver_dtype,
        use_megakernel,
    ) = _validate_cli_args(args)
    orig_attn_mode_arg = getattr(args, "attn_mode", None)
    explicit_cli_args = set(getattr(args, "_explicit_cli_args", ()))
    resume_ckpt_path = getattr(args, "resume_student_ckpt", None)
    resume_tr_path = getattr(args, "resume_transport_ckpt", None)
    save_ckpt_path = getattr(args, "save_student_ckpt", None)
    ckpt_peek_meta = _peek_student_checkpoint_meta(resume_ckpt_path) if resume_ckpt_path is not None else None
    tr_peek_meta = _peek_student_checkpoint_meta(resume_tr_path) if resume_tr_path is not None else None
    ckpt_cfg_peek: dict[str, Any] | None = None
    if ckpt_peek_meta is not None and ckpt_peek_meta.get("student_config") is not None:
        ckpt_cfg_peek = dict(ckpt_peek_meta["student_config"])
    elif tr_peek_meta is not None and tr_peek_meta.get("student_config") is not None:
        ckpt_cfg_peek = dict(tr_peek_meta["student_config"])
    if ckpt_cfg_peek is not None and orig_attn_mode_arg is None and isinstance(ckpt_cfg_peek.get("attn_mode"), str):
        args = argparse.Namespace(**vars(args))
        args.attn_mode = str(ckpt_cfg_peek["attn_mode"])
    args = _apply_chord_v73_preset(args, device)
    is_smoke = (run_mode == "smoke")
    v73_opts = _resolve_v73_compile_and_tier1_options(args, is_smoke=is_smoke)
    legacy_deprecation_reasons = _collect_legacy_deprecation_reasons(args, v73_opts)
    _emit_legacy_deprecation_stderr(legacy_deprecation_reasons)
    use_megakernel_explicit = bool(getattr(args, "use_megakernel", None) is True)
    use_model_megakernel = bool(use_megakernel and device.type == "cuda")
    use_compile_megakernel = bool(use_megakernel and compile_device.type == "cuda")
    fp16_vocab_weights = _resolve_fp16_vocab_weights(args, device, amp_dtype)
    fp16_init_scale = float(getattr(args, "fp16_init_scale", 512.0))
    freeze_vocab_in_healing = bool(getattr(args, "freeze_vocab_in_healing", False))
    o6_no_host_sync_arg = getattr(args, "o6_no_host_sync", None)
    o6_no_host_sync = (device.type == "cuda") if o6_no_host_sync_arg is None else bool(o6_no_host_sync_arg)
    o6_ns_cadence = int(getattr(args, "o6_ns_cadence", 1))
    o6_fp32_ns = bool(getattr(args, "o6_fp32_ns", False))
    o6_bf16_ns = bool(getattr(args, "o6_bf16_ns", False))
    o6_ns_iters = int(getattr(args, "o6_ns_iters", 7))
    bf16_lm_head_kl = bool(getattr(args, "bf16_lm_head_kl", False))
    bf16_teacher_train = bool(getattr(args, "bf16_teacher_train", False))
    _seed_everything(int(args.seed))
    out_path = Path(args.out).resolve()

    t_global = time.perf_counter()
    report: dict[str, Any] = {
        "schema_version": "chord_v70_pilot_v2",
        "chord_version": CHORD_CANONICAL_VERSION,
        "legacy_deprecated_versions": list(LEGACY_DEPRECATED_VERSIONS),
        "legacy_deprecated_mode": bool(legacy_deprecation_reasons),
        "legacy_deprecation_reasons": list(legacy_deprecation_reasons),
        "mode": run_mode,
        "seed": int(args.seed),
        "device": str(device),
        "compile_device": str(compile_device),
        "compile_solver_dtype": str(compile_solver_dtype),
        "use_megakernel": bool(use_megakernel),
        "teacher_dtype": str(teacher_dtype),
        "student_dtype": str(student_dtype),
        "amp_dtype": "none" if amp_dtype is None else str(amp_dtype),
        "cli_args": _to_jsonable({k: v for k, v in vars(args).items() if not k.startswith("_")}),
        "environment": _environment_metadata(device),
        "megakernel_status": {
            "requested": bool(use_megakernel),
            "explicit": bool(use_megakernel_explicit),
            "model_megakernel_enabled": bool(use_model_megakernel),
            "compile_megakernel_enabled": bool(use_compile_megakernel),
            "extension_loaded": False,
            "megakernel_active_runtime": False,
        },
        "stages_completed": [],
        "stage_peak_vram_mb": {},
    }

    # --- Stage 0: Load Teacher & Datasets ---
    _reset_gpu_peak_vram(device)
    if is_smoke:
        smoke_win = (
            int(args.window_size)
            if "window_size" in explicit_cli_args
            else (int(ckpt_cfg_peek["window_size"]) if (ckpt_cfg_peek is not None and "window_size" in ckpt_cfg_peek) else 4)
        )
        smoke_pg = (
            int(args.page_size)
            if "page_size" in explicit_cli_args
            else (int(ckpt_cfg_peek["page_size"]) if (ckpt_cfg_peek is not None and "page_size" in ckpt_cfg_peek) else 4)
        )
        smoke_sink = (
            int(args.sink_tokens)
            if "sink_tokens" in explicit_cli_args
            else (
                int(ckpt_cfg_peek["sink_tokens"])
                if (ckpt_cfg_peek is not None and "sink_tokens" in ckpt_cfg_peek)
                else int(getattr(args, "sink_tokens", 4))
            )
        )
        smoke_out = (
            int(args.page_outliers)
            if "page_outliers" in explicit_cli_args
            else (
                int(ckpt_cfg_peek["page_outliers"])
                if (ckpt_cfg_peek is not None and "page_outliers" in ckpt_cfg_peek)
                else int(getattr(args, "page_outliers", 1))
            )
        )
        smoke_secant_rank = (
            int(args.secant_rank)
            if "secant_rank" in explicit_cli_args
            else (
                int(ckpt_cfg_peek["secant_rank"])
                if (ckpt_cfg_peek is not None and "secant_rank" in ckpt_cfg_peek)
                else 2
            )
        )
        teacher, base_student_cfg, calib_batches, heal_batches, val_batches, data_meta = (
            build_smoke_planted_teacher_and_data(
                seed=int(args.seed),
                device=device,
                dtype=teacher_dtype,
                use_clos3=not bool(args.no_clos3),
                attn_mode=str(args.attn_mode),
                window_size=smoke_win,
                page_size=smoke_pg,
                sink_tokens=smoke_sink,
                page_outliers=smoke_out,
                secant_rank=smoke_secant_rank,
                page_open_tol=args.page_open_tol,
                per_layer_ffn_sizes=v73_opts["per_layer_ffn_sizes"],
                tie_word_embeddings=getattr(args, "tie_word_embeddings", None),
            )
        )
        teacher_meta: dict[str, Any] = {
            "source": "synthetic_planted_32_to_16_smoke",
            "teacher_params": mb70.count_parameters(teacher),
            "param_counts": count_core_and_total_parameters(teacher),
            "forward_flops": estimate_chord_v70_forward_flops_per_tok(teacher.cfg),
            "teacher_config": asdict(teacher.cfg),
        }
        val_scored_utf8_bytes = None
        do_identity_check = (resume_ckpt_path is None) if args.identity_check is None else bool(args.identity_check)
        heal_steps = int(args.heal_steps) if args.heal_steps is not None else 6
        eval_every = int(args.eval_every) if args.eval_every is not None else 3
        gauge_outer = int(args.clos_gauge_outer_iters) if args.clos_gauge_outer_iters is not None else 3
        clos_als = int(args.clos_als_iters) if args.clos_als_iters is not None else 6
        clos_restarts = int(args.clos_random_restarts) if args.clos_random_restarts is not None else 1
        cert_probe_batches = val_batches[:2]
        run_ssd = bool(args.ssd_ngram_bench) or is_smoke
        ssd_table_n = 2048 if args.ssd_table_entries == 16384 else int(args.ssd_table_entries)
        ssd_cache_n = min(ssd_table_n - 1, 256 if args.ssd_cache_entries == 2048 else int(args.ssd_cache_entries))
        ssd_queries_n = 1024 if args.ssd_queries == 4096 else int(args.ssd_queries)
        report["smoke_overrides"] = {
            "heal_steps": heal_steps,
            "eval_every": eval_every,
            "ssd_table_entries": ssd_table_n,
            "ssd_cache_entries": ssd_cache_n,
            "ssd_queries": ssd_queries_n,
        }
    else:
        teacher, tokenizer, hf_meta = load_hf_qwen35_teacher(
            args.model_id,
            device=device,
            teacher_dtype=teacher_dtype,
            verify_hf_parity=not bool(args.skip_hf_parity),
            cache_dir=args.cache_dir,
        )
        teacher_meta = {
            "source": str(args.model_id),
            **hf_meta,
            "param_counts": count_core_and_total_parameters(teacher),
            "forward_flops": estimate_chord_v70_forward_flops_per_tok(teacher.cfg),
            "teacher_config": asdict(teacher.cfg),
        }
        if resume_ckpt_path is not None and ckpt_cfg_peek is not None:
            base_student_cfg = mb70.ChordV70Config.from_dict(ckpt_cfg_peek)
        else:
            base_student_cfg = build_t4_student_config(teacher.cfg, args)
        calib_batches, heal_batches, val_batches, data_meta = load_wikitext2_batches(
            tokenizer,
            seq_len=int(args.seq_len),
            batch_size=int(args.batch_size),
            calib_batches_n=int(args.calib_batches),
            heal_batches_n=int(args.heal_pool_batches),
            val_batches_n=int(args.val_batches),
            calib_articles_n=int(args.calib_articles),
            cache_dir=args.cache_dir,
        )
        val_scored_utf8_bytes = data_meta["val_scored_utf8_bytes"]
        do_identity_check = False if args.identity_check is None else bool(args.identity_check)
        heal_steps = int(args.heal_steps) if args.heal_steps is not None else 400
        eval_every = int(args.eval_every) if args.eval_every is not None else 50
        gauge_outer = int(args.clos_gauge_outer_iters) if args.clos_gauge_outer_iters is not None else 4
        clos_als = int(args.clos_als_iters) if args.clos_als_iters is not None else 10
        clos_restarts = int(args.clos_random_restarts) if args.clos_random_restarts is not None else 1
        # Keep probe seq >= window_size + 2 * page_size + sink_tokens so paged_secant & grouped_paged always exercise genuine remote pages (B9)!
        probe_len = min(
            int(val_batches[0][0].size(1)),
            max(
                32,
                int(base_student_cfg.window_size)
                + 2 * int(base_student_cfg.page_size)
                + int(base_student_cfg.sink_tokens),
            ),
        )
        cert_probe_batches = [(val_batches[0][0][:1, :probe_len], val_batches[0][1][:1, :probe_len])]
        run_ssd = bool(args.ssd_ngram_bench)
        ssd_table_n = int(args.ssd_table_entries)
        ssd_cache_n = int(args.ssd_cache_entries)
        ssd_queries_n = int(args.ssd_queries)

    enable_tier1 = bool(getattr(args, "enable_tier1", True))
    # Refresh environment metadata AFTER lazy `transformers`/`datasets` imports & record resolved runtime config (A8!)
    report["environment"] = _environment_metadata(device)
    report["resolved_runtime_config"] = {
        "compile_device": str(compile_device),
        "compile_solver_dtype": str(compile_solver_dtype),
        "use_megakernel": bool(use_megakernel),
        "use_model_megakernel": bool(use_model_megakernel),
        "use_compile_megakernel": bool(use_compile_megakernel),
        "amp_dtype": "none" if amp_dtype is None else str(amp_dtype),
        "fp16_vocab_weights": bool(fp16_vocab_weights),
        "fp16_init_scale": float(fp16_init_scale),
        "freeze_vocab_in_healing": bool(freeze_vocab_in_healing),
        "o6_no_host_sync": bool(o6_no_host_sync),
        "o6_ns_cadence": int(o6_ns_cadence),
        "o6_fp32_ns": bool(o6_fp32_ns),
        "o6_bf16_ns": bool(o6_bf16_ns),
        "o6_ns_iters": int(o6_ns_iters),
        "bf16_lm_head_kl": bool(bf16_lm_head_kl),
        "bf16_teacher_train": bool(bf16_teacher_train),
        "enable_tier1": bool(enable_tier1),
        "calib_batches": int(args.calib_batches),
        "calib_articles": int(args.calib_articles),
        "heal_steps": int(heal_steps),
        "eval_every": int(eval_every),
        "clos_gauge_outer_iters": int(gauge_outer),
        "clos_als_iters": int(clos_als),
        "clos_random_restarts": int(clos_restarts),
        "identity_check": bool(do_identity_check),
        "run_ssd_ngram_bench": bool(run_ssd),
        "attn_mode": str(args.attn_mode),
        "window_size": int(base_student_cfg.window_size),
        "page_size": int(base_student_cfg.page_size),
        "sink_tokens": int(base_student_cfg.sink_tokens),
        "page_outliers": int(base_student_cfg.page_outliers),
        "secant_rank": int(base_student_cfg.secant_rank),
        "page_open_tol": base_student_cfg.page_open_tol,
        "save_student_ckpt": (None if save_ckpt_path is None else str(Path(save_ckpt_path).resolve())),
        "resume_student_ckpt": (None if resume_ckpt_path is None else str(Path(resume_ckpt_path).resolve())),
        "resume_transport_ckpt": (None if resume_tr_path is None else str(Path(resume_tr_path).resolve())),
        "reset_resumed_ngram_on_heal": bool(getattr(args, "reset_resumed_ngram_on_heal", False)),
        "chord_version": CHORD_CANONICAL_VERSION,
        "legacy_deprecated_versions": list(LEGACY_DEPRECATED_VERSIONS),
        "legacy_deprecated_mode": bool(legacy_deprecation_reasons),
        "legacy_deprecation_reasons": list(legacy_deprecation_reasons),
        "chord_v73_preset": bool(v73_opts["chord_v73"]),
        "chord_v73_options": _to_jsonable(v73_opts),
    }
    data_meta = dict(data_meta)
    data_meta["token_fingerprints_sha256"] = {
        "calib": _batches_sha256(calib_batches),
        "heal_pool": _batches_sha256(heal_batches),
        "val": _batches_sha256(val_batches),
    }
    report["teacher"] = teacher_meta
    report["base_student_config"] = asdict(base_student_cfg)
    report["dataset"] = data_meta

    mk70_mod: Any | None = _import_v70_megakernel() if use_model_megakernel else None
    teacher_mk_attached = False
    teacher_mk_active_runtime = False
    s2_atg_result: tr70.TransportResult | None = None
    rand_student: mb70.ChordV70Model | None = None
    active_ngram_residual: Any | None = None

    try:
        if mk70_mod is not None:
            teacher_mk_info = mk70_mod.enable_chord_v70_megakernel(teacher, fast_train=True)
            teacher_mk_attached = True
            teacher_mk_active_runtime = _verify_megakernel_enable_result(
                teacher_mk_info,
                model=teacher,
                explicit=use_megakernel_explicit,
                expect_model_hooks=True,
                expect_optimizer=False,
                context="Stage 0 teacher",
            )
            report["megakernel_status"]["teacher"] = _to_jsonable(teacher_mk_info)
            report["megakernel_status"]["teacher_active_runtime"] = bool(teacher_mk_active_runtime)
            report["megakernel_status"]["extension_loaded"] = bool(teacher_mk_info.get("extension_loaded", False))
            report["megakernel_status"]["megakernel_active_runtime"] = bool(teacher_mk_active_runtime)
        elif use_compile_megakernel and use_megakernel_explicit:
            # Explicit --use-megakernel with --device cpu --compile-device cuda: pre-verify CUDA extension loads!
            mk70_chk = _import_v70_megakernel()
            if not bool(mk70_chk.megakernel_available()):
                raise RuntimeError(
                    "Explicit --use-megakernel requested for CUDA compilation, but CUDA megakernel extension is unavailable (B6)"
                )
            report["megakernel_status"]["extension_loaded"] = True
            report["megakernel_status"]["megakernel_active_runtime"] = True

        teacher_eval = evaluate_model_vs_teacher(
            teacher,
            None,
            val_batches,
            kl_chunk_tokens=int(args.kl_chunk_tokens),
            val_scored_utf8_bytes=val_scored_utf8_bytes,
        )
        report["teacher_eval"] = teacher_eval
        report["stage_peak_vram_mb"]["stage0"] = _gpu_peak_vram_mb(device)
        report["stages_completed"].append("stage0_load_and_teacher_eval")
        save_json_atomic(out_path, report)

        # --- Stage 1: Optional Numerical Identity Transplant Check ---
        if do_identity_check:
            _reset_gpu_peak_vram(device if device.type == "cuda" else compile_device)
            report["identity_transplant_check"] = run_identity_transplant_check(
                teacher,
                cert_probe_batches,
                dtype=student_dtype,
                device=device,
                compile_device=compile_device,
                use_megakernel=use_megakernel,
                use_megakernel_explicit=use_megakernel_explicit,
                vocab_row_chunk=int(args.vocab_row_chunk),
            )
            report["stage_peak_vram_mb"]["stage1"] = _gpu_peak_vram_mb(device if device.type == "cuda" else compile_device)
            report["stages_completed"].append("stage1_identity_check")
            save_json_atomic(out_path, report)

        # --- Stage 2: Forward-Only S2 Calibration Sketch (0 Teacher Backprop!) ---
        # N4: Skip S2 trace VRAM guard when resuming a checkpoint (resume never builds S2 traces!).
        student_cfg = base_student_cfg
        pre_alloc_info: dict[str, Any] | None = None
        sketch: tr70.S2CalibrationSketch | None = None
        if resume_ckpt_path is None:
            s2_calib_batches, s2_vram_guard = _prepare_s2_calib_batches_for_cuda_vram(teacher, calib_batches, device)
            s2_sketch_v73_kw = _filter_supported_v73_kwargs(
                tr70.collect_s2_sketch,
                v73_opts["sketch_kwargs"],
                _V73_SKETCH_DEFAULTS,
                context="collect_s2_sketch",
            )
            _reset_gpu_peak_vram(device)
            t0_s2 = time.perf_counter()
            sketch = tr70.collect_s2_sketch(teacher, s2_calib_batches, device=device, **s2_sketch_v73_kw)
            s2_time_s = time.perf_counter() - t0_s2
            if (not sketch.zero_backprop_verified) or any(p.grad is not None for p in teacher.parameters()):
                raise AssertionError("collect_s2_sketch failed zero-teacher-backprop invariant!")

            # Resolve dynamic `--delta-state-budget` ONCE right here so ALL 4 arms share an identical architecture (B7!)
            if args.delta_state_budget is not None:
                student_cfg, pre_alloc_info = tr70.allocate_student_delta_config(
                    teacher.cfg,
                    sketch,
                    int(args.delta_state_budget),
                    base_student_cfg=base_student_cfg,
                )
                # Re-check strict_clos3 divisibility on dynamically allocated per-macro r_v!
                if student_cfg.use_clos3 and student_cfg.strict_clos3:
                    assert student_cfg.clos_b is not None
                    for m_i in range(int(student_cfg.n_macro_blocks)):
                        _, rv_m = student_cfg.macro_delta_dims(m_i)
                        v_dim_m = int(student_cfg.delta_num_v_heads) * int(rv_m)
                        if v_dim_m % int(student_cfg.clos_b) != 0:
                            raise ValueError(
                                f"Allocated macro[{m_i}] delta_value_dim={v_dim_m} not divisible by clos_b={student_cfg.clos_b}"
                            )

            report["student_config"] = asdict(student_cfg)
            report["delta_rank_allocation_resolved"] = _to_jsonable(pre_alloc_info)
            report["s2_calibration_sketch"] = {
                "wall_time_s": float(s2_time_s),
                "peak_vram_mb": _gpu_peak_vram_mb(device),
                "zero_backprop_verified": bool(sketch.zero_backprop_verified),
                "total_tokens": int(sketch.n_tokens),
                "vram_guard": s2_vram_guard,
                "calibration_metadata": _to_jsonable(sketch.calibration_metadata),
            }
            report["stage_peak_vram_mb"]["stage2"] = _gpu_peak_vram_mb(device)
            report["stages_completed"].append("stage2_s2_sketch")
            save_json_atomic(out_path, report)
        else:
            s2_calib_batches = calib_batches
            s2_vram_guard = {"skipped_for_resume": True}

        # --- Stage 3: 4-Arm Zero-Shot Compilation (or Student Checkpoint Resume) & Streamed Master Certificates ---
        teacher_param_counts = count_core_and_total_parameters(teacher)
        teacher_params = int(teacher_param_counts["total_params"])
        teacher_core_params = int(teacher_param_counts["core_params"])
        teacher_delta_state = _delta_state_elements(teacher.cfg)

        zero_shot_arms: dict[str, dict[str, Any]] = {}
        stage3_vram_dev = device if device.type == "cuda" else compile_device
        stage3_peak_vram_mb = 0.0
        stage3_students_mk_active_all = bool(use_model_megakernel)
        stage3_compile_mk_active_all = bool(use_compile_megakernel and (resume_ckpt_path is None))
        rand_params = 0
        expected_student_cfg_dict: dict[str, Any] = {}
        expected_student_delta_state = 0
        compiled_specs: list[tuple[str, tr70.S2CalibrationSketch | None, tr70.TransportConfig]] = []

        if resume_ckpt_path is not None:
            _reset_gpu_peak_vram(stage3_vram_dev)
            t0_res = time.perf_counter()
            resumed_student, resumed_uq, resumed_lam, resume_meta, resumed_ngram = load_student_checkpoint(
                resume_ckpt_path,
                device=device,
                dtype=student_dtype,
                fallback_cfg=base_student_cfg,
                transport_ckpt_path=resume_tr_path,
                attn_mode_override=(str(orig_attn_mode_arg) if orig_attn_mode_arg is not None else None),
                window_size_override=(int(args.window_size) if "window_size" in explicit_cli_args else None),
                page_size_override=(int(args.page_size) if "page_size" in explicit_cli_args else None),
                sink_tokens_override=(int(args.sink_tokens) if "sink_tokens" in explicit_cli_args else None),
                page_outliers_override=(int(args.page_outliers) if "page_outliers" in explicit_cli_args else None),
                secant_rank_override=(int(args.secant_rank) if "secant_rank" in explicit_cli_args else None),
                page_open_tol_override=(float(args.page_open_tol) if args.page_open_tol is not None else None),
                return_ngram=True,
            )
            student_cfg = resumed_student.cfg
            if (
                int(student_cfg.vocab_size) != int(teacher.cfg.vocab_size)
                or int(student_cfg.n_macro_blocks) != int(teacher.cfg.n_macro_blocks)
                or int(student_cfg.delta_per_macro) != int(teacher.cfg.delta_per_macro)
            ):
                raise ValueError(
                    f"Resumed student checkpoint {resume_ckpt_path!r} is incompatible with teacher: "
                    f"student(V={student_cfg.vocab_size}, M={student_cfg.n_macro_blocks}, D={student_cfg.delta_per_macro}) vs "
                    f"teacher(V={teacher.cfg.vocab_size}, M={teacher.cfg.n_macro_blocks}, D={teacher.cfg.delta_per_macro})"
                )
            if resumed_uq is None:
                if int(student_cfg.hidden_size) == int(teacher.cfg.hidden_size):
                    resumed_uq = torch.eye(int(teacher.cfg.hidden_size), dtype=torch.float64, device=device)
                else:
                    raise ValueError(
                        f"Resumed student checkpoint {resume_ckpt_path!r} has compressed hidden width "
                        f"(d_S={student_cfg.hidden_size} != d_T={teacher.cfg.hidden_size}) and does not contain "
                        f"'uq'; pass --resume-transport-ckpt <transport_ckpt.pt> to supply transport metadata (B9)"
                    )
            if resumed_uq.ndim != 2 or tuple(resumed_uq.shape) != (
                int(teacher.cfg.hidden_size),
                int(student_cfg.hidden_size),
            ):
                raise ValueError(
                    f"Resumed checkpoint 'uq' has shape {tuple(resumed_uq.shape)}, expected "
                    f"({int(teacher.cfg.hidden_size)}, {int(student_cfg.hidden_size)})"
                )
            tr70._validate_orthonormal_frame(
                resumed_uq,
                (int(teacher.cfg.hidden_size), int(student_cfg.hidden_size)),
                "resumed_checkpoint.uq",
            )
            if resumed_lam is None:
                resumed_lam = float(
                    tr70.retained_width_lambda(
                        int(student_cfg.hidden_size),
                        float(student_cfg.rms_norm_eps),
                        int(teacher.cfg.hidden_size),
                        float(teacher.cfg.rms_norm_eps),
                    )
                )
            # B4: Refresh resolved_runtime_config geometry & mode from actual restored student_cfg!
            report["resolved_runtime_config"]["attn_mode"] = str(student_cfg.attn_mode)
            report["resolved_runtime_config"]["window_size"] = int(student_cfg.window_size)
            report["resolved_runtime_config"]["page_size"] = int(student_cfg.page_size)
            report["resolved_runtime_config"]["sink_tokens"] = int(student_cfg.sink_tokens)
            report["resolved_runtime_config"]["page_outliers"] = int(student_cfg.page_outliers)
            report["resolved_runtime_config"]["secant_rank"] = int(student_cfg.secant_rank)
            report["resolved_runtime_config"]["page_open_tol"] = student_cfg.page_open_tol
            if not is_smoke:
                probe_len = min(
                    int(val_batches[0][0].size(1)),
                    max(
                        32,
                        int(student_cfg.window_size)
                        + 2 * int(student_cfg.page_size)
                        + int(student_cfg.sink_tokens),
                    ),
                )
                cert_probe_batches = [(val_batches[0][0][:1, :probe_len], val_batches[0][1][:1, :probe_len])]
            if stage3_vram_dev.type == "cuda":
                torch.cuda.synchronize(stage3_vram_dev)
            resume_load_s = time.perf_counter() - t0_res

            # Bind `s2_atg_result` BEFORE attaching megakernel AND drop local `resumed_student` reference
            # immediately so Stage 6 weakref GC release verification always succeeds (`B1`)!
            s2_atg_result = types.SimpleNamespace(
                student=resumed_student,
                uq=resumed_uq,
                lam_width=float(resumed_lam),
                mode="resumed_checkpoint",
                diagnostics={"resumed_checkpoint": resume_meta},
            )
            del resumed_student, resumed_uq
            res_mk_info: dict[str, Any] | None = None
            res_mk_active = False
            if mk70_mod is not None:
                res_mk_info = mk70_mod.enable_chord_v70_megakernel(s2_atg_result.student, fast_train=True)
                res_mk_active = _verify_megakernel_enable_result(
                    res_mk_info,
                    model=s2_atg_result.student,
                    explicit=use_megakernel_explicit,
                    expect_model_hooks=True,
                    expect_optimizer=False,
                    context="Stage 3 resumed student checkpoint",
                )
                stage3_students_mk_active_all = stage3_students_mk_active_all and res_mk_active

            ev_pre = evaluate_model_vs_teacher(
                teacher,
                s2_atg_result.student,
                val_batches,
                uq=s2_atg_result.uq,
                lam_width=s2_atg_result.lam_width,
                kl_chunk_tokens=int(args.kl_chunk_tokens),
                val_scored_utf8_bytes=val_scored_utf8_bytes,
            )
            ev_pre["val_nll_gap_vs_teacher"] = abs(float(ev_pre["val_nll"]) - float(teacher_eval["val_nll"]))
            ev_pre_with_ngram: dict[str, Any] | None = None
            if resumed_ngram is not None:
                ev_pre_with_ngram = evaluate_model_vs_teacher(
                    teacher,
                    s2_atg_result.student,
                    val_batches,
                    uq=s2_atg_result.uq,
                    lam_width=s2_atg_result.lam_width,
                    kl_chunk_tokens=int(args.kl_chunk_tokens),
                    val_scored_utf8_bytes=val_scored_utf8_bytes,
                    ngram_residual=resumed_ngram,
                )
                ev_pre_with_ngram["val_nll_gap_vs_teacher"] = abs(
                    float(ev_pre_with_ngram["val_nll"]) - float(teacher_eval["val_nll"])
                )
                # B5: Retain restored N-gram residual through Stage 3 checkpoint save (do NOT silently drop it!).
                active_ngram_residual = resumed_ngram
                del resumed_ngram
            else:
                active_ngram_residual = None
            cert_pre = certify_transport_v70_streamed(
                teacher,
                s2_atg_result.student,
                cert_probe_batches,
                s2_atg_result.uq,
                s2_atg_result.lam_width,
            )
            if not cert_pre.all_certificates_valid:
                raise AssertionError(
                    f"Resumed student checkpoint failed transport certification with {cert_pre.total_violations} violations!"
                )
            ev_deployed = ev_pre
            ev_with_ngram: dict[str, Any] | None = ev_pre_with_ngram
            cert_deployed = cert_pre
            eval_tier1_prior: dict[str, Any] | None = None
            tier1_summary: dict[str, Any] | None = None
            if enable_tier1:
                ev_deployed, eval_tier1_prior, cert_deployed, tier1_summary = _apply_and_evaluate_tier1_alignment(
                    teacher=teacher,
                    student=s2_atg_result.student,
                    uq=s2_atg_result.uq,
                    lam_width=s2_atg_result.lam_width,
                    calib_batches=s2_calib_batches,
                    val_batches=val_batches,
                    cert_probe_batches=cert_probe_batches,
                    teacher_eval=teacher_eval,
                    eval_pre_tier1=ev_pre,
                    kl_chunk_tokens=int(args.kl_chunk_tokens),
                    vocab_row_chunk=int(args.vocab_row_chunk),
                    val_scored_utf8_bytes=val_scored_utf8_bytes,
                    device=device,
                    label="Stage 3 resumed_checkpoint",
                    tier1_v73_kwargs=v73_opts["tier1_kwargs"],
                )
                # R3-1: Re-evaluate post-Tier-1 student + preserved N-gram residual so eval_with_ngram_residual
                # matches the exported checkpoint exactly (while keeping eval_pre_tier1_with_ngram_residual)!
                if active_ngram_residual is not None:
                    ev_with_ngram = evaluate_model_vs_teacher(
                        teacher,
                        s2_atg_result.student,
                        val_batches,
                        uq=s2_atg_result.uq,
                        lam_width=s2_atg_result.lam_width,
                        kl_chunk_tokens=int(args.kl_chunk_tokens),
                        val_scored_utf8_bytes=val_scored_utf8_bytes,
                        ngram_residual=active_ngram_residual,
                    )
                    ev_with_ngram["val_nll_gap_vs_teacher"] = abs(
                        float(ev_with_ngram["val_nll"]) - float(teacher_eval["val_nll"])
                    )
            else:
                tier1_summary = {"enabled": False}

            s_param_counts = count_core_and_total_parameters(s2_atg_result.student)
            s_params = int(s_param_counts["total_params"])
            s_delta_elems = _delta_state_elements(student_cfg)
            arm_flops = estimate_chord_v70_forward_flops_per_tok(student_cfg)
            arm_peak_mb = _gpu_peak_vram_mb(stage3_vram_dev)
            stage3_peak_vram_mb = max(stage3_peak_vram_mb, arm_peak_mb)
            arm_rec: dict[str, Any] = {
                "compile_time_s": float(resume_load_s),
                "peak_vram_mb": float(arm_peak_mb),
                "param_count": int(s_params),
                "param_counts": s_param_counts,
                "forward_flops": arm_flops,
                "per_layer_ffn_sizes": _to_jsonable(student_cfg.per_layer_ffn_sizes),
                "delta_state_elements": int(s_delta_elems),
                "compression_ratio_vs_teacher": float(teacher_params) / max(1.0, float(s_params)),
                "core_compression_ratio_vs_teacher": float(teacher_core_params) / max(1.0, float(s_param_counts["core_params"])),
                "delta_state_ratio_vs_teacher": float(s_delta_elems) / max(1.0, float(teacher_delta_state)),
                "lam_width": float(s2_atg_result.lam_width),
                "eval": ev_deployed,
                "certificate": _certificate_to_json(cert_deployed),
                "eval_pre_tier1": ev_pre,
                "certificate_pre_tier1": _certificate_to_json(cert_pre),
                "tier1_alignment": tier1_summary,
                "paged_secant_audit": run_strict_paged_secant_audit(
                    teacher,
                    s2_atg_result.student,
                    cert_probe_batches,
                    s2_atg_result.uq,
                    s2_atg_result.lam_width,
                    kl_chunk_tokens=int(args.kl_chunk_tokens),
                ),
                "compiler_diagnostics": {
                    "mode": "resumed_checkpoint",
                    "resumed_checkpoint": resume_meta,
                    "student_megakernel": _to_jsonable(res_mk_info),
                    "student_megakernel_active_runtime": bool(res_mk_active),
                },
            }
            if ev_with_ngram is not None:
                arm_rec["eval_with_ngram_residual"] = ev_with_ngram
            if ev_pre_with_ngram is not None:
                arm_rec["eval_pre_tier1_with_ngram_residual"] = ev_pre_with_ngram
            if eval_tier1_prior is not None:
                arm_rec["eval_tier1_prior"] = eval_tier1_prior
            if str(student_cfg.attn_mode) == "grouped_paged":
                arm_rec["grouped_paged_audit"] = run_strict_grouped_paged_audit(
                    teacher,
                    s2_atg_result.student,
                    cert_probe_batches,
                    s2_atg_result.uq,
                    s2_atg_result.lam_width,
                    kl_chunk_tokens=int(args.kl_chunk_tokens),
                )
                arm_rec["grouped_paged_calib_buffers"] = _extract_grouped_paged_calib_stats(s2_atg_result.student)
            zero_shot_arms["s2_atg_full"] = arm_rec
            report["resumed_student_checkpoint"] = resume_meta

            if heal_steps > 0 and (not bool(getattr(args, "healing_engine", False))):
                _seed_everything(int(args.seed) + 101)
                with torch.device("cpu"):
                    rand_student = mb70.ChordV70Model(student_cfg)
                if student_dtype != torch.float32:
                    rand_student = rand_student.to(dtype=student_dtype)
                rand_student.eval()
        else:
            student_flops = estimate_chord_v70_forward_flops_per_tok(student_cfg)
            expected_student_cfg_dict = asdict(student_cfg)
            expected_student_delta_state = _delta_state_elements(student_cfg)

            # Arm (a): Matched random-init control (timing excludes validation, A5!)
            _reset_gpu_peak_vram(stage3_vram_dev)
            _seed_everything(int(args.seed) + 101)
            t0_r = time.perf_counter()
            with torch.device(device):
                rand_student = mb70.ChordV70Model(student_cfg)
            if student_dtype != torch.float32:
                rand_student = rand_student.to(dtype=student_dtype)
            rand_student.eval()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            rand_init_s = time.perf_counter() - t0_r
            rand_params = mb70.count_parameters(rand_student)
            rand_mk_info: dict[str, Any] | None = None
            if mk70_mod is not None:
                rand_mk_info = mk70_mod.enable_chord_v70_megakernel(rand_student, fast_train=True)
            try:
                if mk70_mod is not None:
                    rand_mk_active = _verify_megakernel_enable_result(
                        rand_mk_info,
                        model=rand_student,
                        explicit=use_megakernel_explicit,
                        expect_model_hooks=True,
                        expect_optimizer=False,
                        context="Stage 3 random_init student",
                    )
                    stage3_students_mk_active_all = stage3_students_mk_active_all and rand_mk_active
                rand_eval = evaluate_model_vs_teacher(
                    teacher,
                    rand_student,
                    val_batches,
                    kl_chunk_tokens=int(args.kl_chunk_tokens),
                    val_scored_utf8_bytes=val_scored_utf8_bytes,
                )
            finally:
                if mk70_mod is not None:
                    mk70_mod.disable_chord_v70_megakernel(rand_student)
            rand_eval["val_nll_gap_vs_teacher"] = abs(float(rand_eval["val_nll"]) - float(teacher_eval["val_nll"]))
            rand_peak_mb = _gpu_peak_vram_mb(stage3_vram_dev)
            stage3_peak_vram_mb = max(stage3_peak_vram_mb, rand_peak_mb)
            rand_param_counts = count_core_and_total_parameters(rand_student)
            zero_shot_arms["random_init"] = {
                "compile_time_s": float(rand_init_s),
                "peak_vram_mb": float(rand_peak_mb),
                "param_count": int(rand_params),
                "param_counts": rand_param_counts,
                "forward_flops": student_flops,
                "delta_state_elements": int(_delta_state_elements(rand_student.cfg)),
                "compression_ratio_vs_teacher": float(teacher_params) / max(1.0, float(rand_params)),
                "core_compression_ratio_vs_teacher": float(teacher_core_params) / max(1.0, float(rand_param_counts["core_params"])),
                "delta_state_ratio_vs_teacher": float(_delta_state_elements(rand_student.cfg)) / max(1.0, float(teacher_delta_state)),
                "eval": rand_eval,
            }
            if device.type == "cuda":
                rand_student.to(device="cpu")
                torch.cuda.empty_cache()

            s2_transport_v73_kw = _filter_supported_v73_kwargs(
                tr70.TransportConfig,
                v73_opts["transport_kwargs"],
                _V73_TRANSPORT_DEFAULTS,
                context="TransportConfig",
            )
            compiled_specs = [
                (
                    "weight_only_pca",
                    None,
                    tr70.TransportConfig(
                        mode="weight_only_pca",
                        optimize_clos_gauge=False,
                        clos_als_iters=clos_als,
                        compute_device=compile_device,
                        solver_dtype=compile_solver_dtype,
                        use_megakernel=use_compile_megakernel,
                        seed=int(args.seed),
                    ),
                ),
                (
                    "s2_pca",
                    sketch,
                    tr70.TransportConfig(
                        mode="s2_pca",
                        optimize_clos_gauge=False,
                        clos_als_iters=clos_als,
                        compute_device=compile_device,
                        solver_dtype=compile_solver_dtype,
                        use_megakernel=use_compile_megakernel,
                        seed=int(args.seed),
                    ),
                ),
                (
                    "s2_atg_full",
                    sketch,
                    tr70.TransportConfig(
                        mode="s2_atg_full",
                        optimize_clos_gauge=bool(student_cfg.use_clos3 and (not student_cfg.tie_word_embeddings)),
                        clos_gauge_outer_iters=gauge_outer,
                        clos_als_iters=clos_als,
                        clos_random_restarts=clos_restarts,
                        delta_state_budget=None,  # Already resolved uniformly into `student_cfg` (B7!)
                        compute_device=compile_device,
                        solver_dtype=compile_solver_dtype,
                        use_megakernel=use_compile_megakernel,
                        seed=int(args.seed),
                        **s2_transport_v73_kw,
                    ),
                ),
            ]

        for arm_key, arm_sketch, arm_tcfg in compiled_specs:
            _reset_gpu_peak_vram(stage3_vram_dev)
            if stage3_vram_dev.type == "cuda":
                torch.cuda.empty_cache()
            t0_c = time.perf_counter()
            res = tr70.compile_atg_transport_v70(
                teacher,
                student_cfg,
                sketch=arm_sketch,
                transport_cfg=arm_tcfg,
                dtype=student_dtype,
                compute_device=compile_device,
                solver_dtype=compile_solver_dtype,
                use_megakernel=use_compile_megakernel,
            )
            _assert_default_grouped_paged_calib_buffers(res.student)
            if stage3_vram_dev.type == "cuda":
                torch.cuda.empty_cache()
            res.student.to(device=device)
            res.student.eval()
            if stage3_vram_dev.type == "cuda":
                torch.cuda.synchronize(stage3_vram_dev)
            compile_s = time.perf_counter() - t0_c

            if use_compile_megakernel and use_megakernel_explicit and (not bool(res.diagnostics.get("megakernel_active", False))):
                raise RuntimeError(
                    f"Explicit --use-megakernel requested for Stage 3 arm {arm_key!r}, but compiler reported "
                    f"megakernel_active=False (B6)"
                )
            if use_compile_megakernel:
                stage3_compile_mk_active_all = stage3_compile_mk_active_all and bool(
                    res.diagnostics.get("megakernel_active", False)
                )

            arm_mk_info: dict[str, Any] | None = None
            arm_mk_attached = False
            arm_mk_active = False
            keep_arm_student_hooked = False
            if mk70_mod is not None:
                arm_mk_info = mk70_mod.enable_chord_v70_megakernel(res.student, fast_train=True)
                arm_mk_attached = True

            try:
                if arm_mk_attached:
                    arm_mk_active = _verify_megakernel_enable_result(
                        arm_mk_info,
                        model=res.student,
                        explicit=use_megakernel_explicit,
                        expect_model_hooks=True,
                        expect_optimizer=False,
                        context=f"Stage 3 arm {arm_key!r} student",
                    )
                    stage3_students_mk_active_all = stage3_students_mk_active_all and arm_mk_active
                # Verify bit-identical matched architecture across ALL arms (B7; allows exact-budget DP per-layer widths on s2_atg_full!)
                s_params = mb70.count_parameters(res.student)
                s_delta_elems = _delta_state_elements(res.student.cfg)
                arm_cfg_dict = asdict(res.student.cfg)
                dp_nonunif_active = bool(
                    arm_key == "s2_atg_full" and v73_opts["transport_kwargs"]["enable_nonuniform_ffn_dp"]
                )
                if dp_nonunif_active:
                    cfg_cmp_a = {k: v for k, v in arm_cfg_dict.items() if k != "per_layer_ffn_sizes"}
                    cfg_cmp_b = {k: v for k, v in expected_student_cfg_dict.items() if k != "per_layer_ffn_sizes"}
                    ffn_budget_ok = (
                        sum(res.student.cfg.resolved_per_layer_ffn_sizes())
                        == sum(student_cfg.resolved_per_layer_ffn_sizes())
                    )
                    cfg_match_ok = (cfg_cmp_a == cfg_cmp_b) and ffn_budget_ok
                else:
                    cfg_match_ok = (arm_cfg_dict == expected_student_cfg_dict)
                if (not cfg_match_ok) or s_params != rand_params or s_delta_elems != expected_student_delta_state:
                    raise AssertionError(
                        f"Matched-architecture invariant violated on arm {arm_key!r}: "
                        f"params={s_params} vs {rand_params}, delta_state={s_delta_elems} vs {expected_student_delta_state}"
                    )
                arm_flops = estimate_chord_v70_forward_flops_per_tok(res.student.cfg)

                # Activate 3rd-order SegConjConv4SiLU branch (keeping m3=0) and verify ZERO output change (B8!)
                probe_in0, probe_doc0 = cert_probe_batches[0]
                with torch.no_grad():
                    z_before = res.student(probe_in0.to(device=device), doc_ids=probe_doc0.to(device=device))
                n_conv_act = activate_segconj_third_branch_inplace(res.student)
                with torch.no_grad():
                    z_after = res.student(probe_in0.to(device=device), doc_ids=probe_doc0.to(device=device))
                    act_diff = float((z_before - z_after).abs().max().item())
                del z_before, z_after
                if act_diff != 0.0:
                    raise AssertionError(f"Activating SegConjConv4SiLU 3rd branch with m3=0 altered logits by {act_diff:.3e} (B8)")

                ev_pre = evaluate_model_vs_teacher(
                    teacher,
                    res.student,
                    val_batches,
                    uq=res.uq,
                    lam_width=res.lam_width,
                    kl_chunk_tokens=int(args.kl_chunk_tokens),
                    val_scored_utf8_bytes=val_scored_utf8_bytes,
                )
                ev_pre["val_nll_gap_vs_teacher"] = abs(float(ev_pre["val_nll"]) - float(teacher_eval["val_nll"]))
                cert_pre = certify_transport_v70_streamed(
                    teacher,
                    res.student,
                    cert_probe_batches,
                    res.uq,
                    res.lam_width,
                )
                if not cert_pre.all_certificates_valid:
                    raise AssertionError(
                        f"Arm {arm_key!r} failed transport certification with {cert_pre.total_violations} violations!"
                    )

                s_param_counts = count_core_and_total_parameters(res.student)
                ev_deployed = ev_pre
                cert_deployed = cert_pre
                eval_tier1_prior: dict[str, Any] | None = None
                tier1_summary: dict[str, Any] | None = None
                if arm_key == "s2_atg_full":
                    if enable_tier1:
                        ev_deployed, eval_tier1_prior, cert_deployed, tier1_summary = _apply_and_evaluate_tier1_alignment(
                            teacher=teacher,
                            student=res.student,
                            uq=res.uq,
                            lam_width=res.lam_width,
                            calib_batches=s2_calib_batches,
                            val_batches=val_batches,
                            cert_probe_batches=cert_probe_batches,
                            teacher_eval=teacher_eval,
                            eval_pre_tier1=ev_pre,
                            kl_chunk_tokens=int(args.kl_chunk_tokens),
                            vocab_row_chunk=int(args.vocab_row_chunk),
                            val_scored_utf8_bytes=val_scored_utf8_bytes,
                            device=device,
                            label=f"Stage 3 {arm_key}",
                            tier1_v73_kwargs=v73_opts["tier1_kwargs"],
                        )
                    else:
                        tier1_summary = {"enabled": False}

                arm_peak_mb = _gpu_peak_vram_mb(stage3_vram_dev)
                stage3_peak_vram_mb = max(stage3_peak_vram_mb, arm_peak_mb)
                arm_rec: dict[str, Any] = {
                    "compile_time_s": float(compile_s),
                    "peak_vram_mb": float(arm_peak_mb),
                    "param_count": int(s_params),
                    "param_counts": s_param_counts,
                    "forward_flops": arm_flops,
                    "per_layer_ffn_sizes": _to_jsonable(res.student.cfg.per_layer_ffn_sizes),
                    "delta_state_elements": int(s_delta_elems),
                    "segconj_third_branch_activated_modules": int(n_conv_act),
                    "compression_ratio_vs_teacher": float(teacher_params) / max(1.0, float(s_params)),
                    "core_compression_ratio_vs_teacher": float(teacher_core_params) / max(1.0, float(s_param_counts["core_params"])),
                    "delta_state_ratio_vs_teacher": float(s_delta_elems) / max(1.0, float(teacher_delta_state)),
                    "lam_width": float(res.lam_width),
                    "eval": ev_deployed,
                    "certificate": _certificate_to_json(cert_deployed),
                    "compiler_diagnostics": {
                        "mode": str(res.mode),
                        "compute_device": str(res.diagnostics.get("compute_device", compile_device)),
                        "solver_dtype": str(res.diagnostics.get("solver_dtype", compile_solver_dtype)),
                        "megakernel_active": bool(res.diagnostics.get("megakernel_active", False)),
                        "student_megakernel": _to_jsonable(arm_mk_info),
                        "student_megakernel_active_runtime": bool(arm_mk_active),
                        "tied_embedding_resolution": str(res.diagnostics.get("tied_embedding_resolution", "")),
                        "total_swiglu_truncation_cert": float(res.diagnostics.get("total_swiglu_truncation_cert", 0.0)),
                        "delta_rank_allocation": _to_jsonable(pre_alloc_info),
                        "gauge_info": _to_jsonable(res.diagnostics.get("gauge_info")),
                    },
                }
                if arm_key == "s2_atg_full":
                    arm_rec["eval_pre_tier1"] = ev_pre
                    arm_rec["certificate_pre_tier1"] = _certificate_to_json(cert_pre)
                    if eval_tier1_prior is not None:
                        arm_rec["eval_tier1_prior"] = eval_tier1_prior
                    arm_rec["tier1_alignment"] = tier1_summary
                    arm_rec["paged_secant_audit"] = run_strict_paged_secant_audit(
                        teacher,
                        res.student,
                        cert_probe_batches,
                        res.uq,
                        res.lam_width,
                        kl_chunk_tokens=int(args.kl_chunk_tokens),
                    )
                    if str(res.student.cfg.attn_mode) == "grouped_paged":
                        arm_rec["grouped_paged_audit"] = run_strict_grouped_paged_audit(
                            teacher,
                            res.student,
                            cert_probe_batches,
                            res.uq,
                            res.lam_width,
                            kl_chunk_tokens=int(args.kl_chunk_tokens),
                        )
                        arm_rec["grouped_paged_calib_buffers"] = _extract_grouped_paged_calib_stats(res.student)
                    # Also evaluate a scale-matched random zero-shot control (A5; B1: use compiled res.student.cfg for DP widths!)
                    t0_sm = time.perf_counter()
                    sm_ctrl = build_scale_matched_random_student(
                        res.student.cfg,
                        res.student,
                        seed=int(args.seed) + 202,
                        device=device,
                        dtype=student_dtype,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    sm_init_s = time.perf_counter() - t0_sm
                    sm_params = mb70.count_parameters(sm_ctrl)
                    sm_delta_elems = _delta_state_elements(sm_ctrl.cfg)
                    if (
                        asdict(sm_ctrl.cfg) != arm_cfg_dict
                        or sm_params != rand_params
                        or sm_delta_elems != expected_student_delta_state
                    ):
                        raise AssertionError(
                            f"Matched-architecture invariant violated on arm 'random_init_scale_matched': "
                            f"params={sm_params} vs {rand_params}, delta_state={sm_delta_elems} vs {expected_student_delta_state}"
                        )
                    sm_mk_attached = False
                    sm_mk_info: dict[str, Any] | None = None
                    if mk70_mod is not None:
                        sm_mk_info = mk70_mod.enable_chord_v70_megakernel(sm_ctrl, fast_train=True)
                        sm_mk_attached = True
                    try:
                        if sm_mk_attached:
                            sm_mk_active = _verify_megakernel_enable_result(
                                sm_mk_info,
                                model=sm_ctrl,
                                explicit=use_megakernel_explicit,
                                expect_model_hooks=True,
                                expect_optimizer=False,
                                context="Stage 3 random_init_scale_matched student",
                            )
                            stage3_students_mk_active_all = stage3_students_mk_active_all and sm_mk_active
                        sm_eval = evaluate_model_vs_teacher(
                            teacher,
                            sm_ctrl,
                            val_batches,
                            kl_chunk_tokens=int(args.kl_chunk_tokens),
                            val_scored_utf8_bytes=val_scored_utf8_bytes,
                        )
                    finally:
                        if sm_mk_attached and mk70_mod is not None:
                            mk70_mod.disable_chord_v70_megakernel(sm_ctrl)
                    sm_eval["val_nll_gap_vs_teacher"] = abs(float(sm_eval["val_nll"]) - float(teacher_eval["val_nll"]))
                    sm_param_counts = count_core_and_total_parameters(sm_ctrl)
                    zero_shot_arms["random_init_scale_matched"] = {
                        "compile_time_s": float(sm_init_s),
                        "param_count": int(sm_params),
                        "param_counts": sm_param_counts,
                        "forward_flops": arm_flops,
                        "per_layer_ffn_sizes": _to_jsonable(sm_ctrl.cfg.per_layer_ffn_sizes),
                        "delta_state_elements": int(sm_delta_elems),
                        "compression_ratio_vs_teacher": float(teacher_params) / max(1.0, float(sm_params)),
                        "core_compression_ratio_vs_teacher": float(teacher_core_params) / max(1.0, float(sm_param_counts["core_params"])),
                        "delta_state_ratio_vs_teacher": float(sm_delta_elems) / max(1.0, float(teacher_delta_state)),
                        "eval": sm_eval,
                    }
                    del sm_ctrl
                    gc.collect()
                    if stage3_vram_dev.type == "cuda":
                        torch.cuda.empty_cache()

                    s2_atg_result = res
                    keep_arm_student_hooked = True
                zero_shot_arms[arm_key] = arm_rec
            finally:
                # Arm-local teardown ensures zero leaked hooks on exception or non-retained arms (A3!)
                if arm_mk_attached and (not keep_arm_student_hooked) and mk70_mod is not None:
                    mk70_mod.disable_chord_v70_megakernel(res.student)
                del res
                gc.collect()
                if stage3_vram_dev.type == "cuda":
                    torch.cuda.empty_cache()

        assert s2_atg_result is not None
        student_cfg = s2_atg_result.student.cfg
        # B7: Reflect post-DP / resumed student config faithfully in top-level report metadata!
        report["student_config"] = asdict(student_cfg)
        report["zero_shot_4arm"] = zero_shot_arms
        report["megakernel_status"]["stage3_students_active_runtime"] = bool(stage3_students_mk_active_all)
        report["megakernel_status"]["stage3_compile_active_runtime"] = bool(stage3_compile_mk_active_all)
        s03_mk_parts: list[bool] = []
        if use_model_megakernel:
            s03_mk_parts.extend([teacher_mk_active_runtime, stage3_students_mk_active_all])
        if use_compile_megakernel and (resume_ckpt_path is None):
            s03_mk_parts.append(stage3_compile_mk_active_all)
        s03_mk_active = bool(s03_mk_parts) and all(s03_mk_parts)
        report["megakernel_status"]["megakernel_active_runtime"] = bool(s03_mk_active)
        cuda_dev_name = str(torch.cuda.get_device_name(device)) if device.type == "cuda" else ""
        s2_param_counts = count_core_and_total_parameters(s2_atg_result.student)
        s2_params = int(s2_param_counts["total_params"])
        core_p_s = int(s2_param_counts["core_params"])
        vocab_p_s = int(s2_param_counts["vocab_params"])
        vocab_wt_b_s = 2 if fp16_vocab_weights else 4
        vocab_grad_b_s = 0 if freeze_vocab_in_healing else (2 if fp16_vocab_weights else 4)
        vocab_mom_b_s = 0 if freeze_vocab_in_healing else 4
        eff_student_wt_bytes = core_p_s * 4 + vocab_p_s * vocab_wt_b_s
        eff_student_grad_bytes = core_p_s * 4 + vocab_p_s * vocab_grad_b_s
        eff_o6_mom_bytes = core_p_s * 4 + vocab_p_s * vocab_mom_b_s
        report["memory_budget_summary"] = {
            "teacher_weights_fp32_mb": float(teacher_params * 4) / (1024.0 * 1024.0),
            "student_weights_fp32_mb": float(s2_params * 4) / (1024.0 * 1024.0),
            "student_weights_resolved_mb": float(eff_student_wt_bytes) / (1024.0 * 1024.0),
            "student_grads_resolved_mb": float(eff_student_grad_bytes) / (1024.0 * 1024.0),
            "o6_momentum_resolved_mb": float(eff_o6_mom_bytes) / (1024.0 * 1024.0),
            "resolved_persistent_healing_mb": float(
                teacher_params * 4 + eff_student_wt_bytes + eff_student_grad_bytes + eff_o6_mom_bytes
            ) / (1024.0 * 1024.0),
            "amp_dtype": "none" if amp_dtype is None else str(amp_dtype),
            "fp16_vocab_weights": bool(fp16_vocab_weights),
            "freeze_vocab_in_healing": bool(freeze_vocab_in_healing),
            "student_core_params": core_p_s,
            "student_vocab_params": vocab_p_s,
            "student_total_params": int(s2_param_counts["total_params"]),
            "student_rect_matrix_chunk_limit": 2 if int(student_cfg.hidden_size) >= 640 else 8,
            "student_forward_gflops_per_tok": float(zero_shot_arms["s2_atg_full"]["forward_flops"]["total_gflops_per_tok"]),
            "vocab_row_chunk": int(args.vocab_row_chunk),
            "est_vocab_chunk_scratch_mb": (
                0.0
                if freeze_vocab_in_healing
                else (
                    float(min(int(student_cfg.vocab_size), int(args.vocab_row_chunk)) * int(student_cfg.hidden_size) * 4) / (1024.0 * 1024.0)
                    if s03_mk_active
                    else float(min(int(student_cfg.vocab_size), int(args.vocab_row_chunk)) * int(student_cfg.hidden_size) * 76) / (1024.0 * 1024.0)
                )
            ),
            "megakernel_active_runtime": bool(s03_mk_active),
            "s_states_retained_during_heal_eval": False,
            "cuda_measured": bool(device.type == "cuda"),
            "live_t4_measured": bool(device.type == "cuda" and ("t4" in cuda_dev_name.lower())),
        }
        # B5: Fail closed BEFORE touching save_ckpt_path if Stage 6 healing would discard a restored N-gram residual!
        if heal_steps > 0 and active_ngram_residual is not None:
            if not bool(getattr(args, "reset_resumed_ngram_on_heal", False)):
                raise ValueError(
                    f"Resumed checkpoint includes a deployed N-gram residual that cannot be continued in-place "
                    f"during Stage 6 healing (--heal-steps={heal_steps} > 0); pass --heal-steps 0 to preserve "
                    f"and re-export it, or pass --reset-resumed-ngram-on-heal to explicitly discard/reinitialize it"
                )
        if save_ckpt_path is not None:
            saved_stage3_stage = "post_stage3_tier1" if enable_tier1 else "post_stage3_compile"
            saved_p = save_student_checkpoint_atomic(
                save_ckpt_path,
                s2_atg_result.student,
                uq=s2_atg_result.uq,
                lam_width=s2_atg_result.lam_width,
                ngram_residual=active_ngram_residual,
                extra_meta={
                    "stage": saved_stage3_stage,
                    "mode": run_mode,
                    "seed": int(args.seed),
                    "attn_mode": str(student_cfg.attn_mode),
                    "ngram_residual_included": bool(active_ngram_residual is not None),
                },
            )
            report["saved_student_checkpoint"] = {
                "path": saved_p,
                "stage": saved_stage3_stage,
                "attn_mode": str(student_cfg.attn_mode),
                "ngram_residual_included": bool(active_ngram_residual is not None),
                "grouped_paged_calib_buffers": (
                    _extract_grouped_paged_calib_stats(s2_atg_result.student)
                    if str(student_cfg.attn_mode) == "grouped_paged"
                    else None
                ),
            }
        # B5: If Stage 6 healing proceeds with explicit --reset-resumed-ngram-on-heal, release & record reset now!
        if heal_steps > 0 and active_ngram_residual is not None:
            active_ngram_residual = None
            report["resumed_ngram_residual_reset_for_reheal"] = True
        elif heal_steps == 0 and active_ngram_residual is not None:
            active_ngram_residual = None
        report["stage_peak_vram_mb"]["stage3"] = float(stage3_peak_vram_mb)
        report["stages_completed"].append(
            "stage3_resumed_student_checkpoint" if resume_ckpt_path is not None else "stage3_zero_shot_4arm"
        )
        save_json_atomic(out_path, report)

        # --- Stage 4: O6 Primal-Dual Local Healing Diagnostic (BEFORE Healing, Frozen Spec for B10!) ---
        _reset_gpu_peak_vram(device)
        o6_diag_before, o6_frozen_spec = run_o6_primal_dual_healing_diagnostic(
            teacher,
            s2_atg_result.student,
            cert_probe_batches[0],
            s2_atg_result.uq,
            s2_atg_result.lam_width,
            trust_budget_scale=float(args.o6_trust_budget_scale),
            frozen_spec=None,
        )
        report["o6_primal_dual_diagnostic_before_healing"] = o6_diag_before
        report["stage_peak_vram_mb"]["stage4"] = _gpu_peak_vram_mb(device)
        report["stages_completed"].append("stage4_o6_diagnostic_pre")
        save_json_atomic(out_path, report)

        # --- Stage 5 (Optional / Smoke): SSD-Backed N-Gram Tier Micro-Benchmark ---
        if run_ssd:
            _reset_gpu_peak_vram(device)
            ssd_report = run_ssd_ngram_tier_benchmark(
                teacher=teacher,
                student=s2_atg_result.student,
                uq=s2_atg_result.uq,
                lam_width=s2_atg_result.lam_width,
                calib_batches=calib_batches[:4],
                val_batches=val_batches[:4],
                table_entries=ssd_table_n,
                cache_entries=ssd_cache_n,
                entry_dim=64,
                zipf_alpha=float(args.ssd_zipf_alpha),
                n_queries=ssd_queries_n,
                batch_queries=64,
                queue_depth=4,
                seed=int(args.seed),
            )
            report["ssd_ngram_tier_benchmark"] = ssd_report
            report["stage_peak_vram_mb"]["stage5"] = _gpu_peak_vram_mb(device)
            report["stages_completed"].append("stage5_ssd_ngram_bench")
            save_json_atomic(out_path, report)

        # --- Stage 6: Standalone KL<=0.05 Healing Engine (`--healing-engine`) OR Matched Guarded O6 Healing ---
        if heal_steps > 0 and bool(getattr(args, "healing_engine", False)):
            he = _import_healing_engine()
            # Release random_init control immediately so full GPU/CPU RAM serves the KL<=0.05 healing engine
            if rand_student is not None:
                rand_student = None
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if is_smoke:
                train_iter = he.iter_cyclic_batches(heal_batches, shuffle=False, seed=int(args.seed))
            else:
                exclude_hashes = set(data_meta.get("calib_article_hashes", ())) | set(data_meta.get("val_article_hashes", ()))
                train_iter = he.load_diverse_healing_stream(
                    tokenizer,
                    corpus=str(args.heal_corpus),
                    seq_len=int(args.seq_len),
                    batch_size=int(args.batch_size),
                    exclude_article_hashes=exclude_hashes,
                    cache_dir=args.cache_dir,
                    seed=int(args.seed),
                )
            eff_hid_weight = (
                float(args.hidden_mse_weight)
                if getattr(args, "hidden_distill_weight", None) is None
                else float(args.hidden_distill_weight)
            )
            eff_warmup = (
                int(args.healing_warmup_steps)
                if getattr(args, "healing_warmup_steps", None) is not None
                else (min(50, max(1, heal_steps // 10)) if heal_steps >= 10 else 0)
            )
            he_cfg_kwargs: dict[str, Any] = {
                "steps": int(heal_steps),
                "grad_accum_steps": int(args.grad_accum),
                "warmup_steps": int(eff_warmup),
                "lr_max": float(args.heal_lr),
                "lr_min_ratio": float(getattr(args, "healing_lr_min_ratio", 0.02)),
                "weight_decay": float(args.heal_wd),
                "rms_floor": float(args.rms_floor),
                "guard_gamma": float(args.guard_gamma),
                "norm_box_bound": float(args.norm_box_bound),
                "kl_weight": float(args.kl_weight),
                "ce_weight": float(args.ce_weight),
                "hidden_distill_weight": float(eff_hid_weight),
                "hidden_distill_decay": str(getattr(args, "hidden_distill_decay", "cosine")),
                "target_val_kl": (
                    None
                    if getattr(args, "target_val_kl", None) is None
                    else float(args.target_val_kl)
                ),
                "eval_every": int(eval_every),
                "checkpoint_every": (
                    0
                    if getattr(args, "healing_checkpoint_dir", None) is None
                    else int(getattr(args, "healing_checkpoint_every", 250))
                ),
                "checkpoint_dir": getattr(args, "healing_checkpoint_dir", None),
                "heal_corpus": str(getattr(args, "heal_corpus", "wikitext103")),
                "enable_ngram_residual": bool(getattr(args, "enable_ngram_residual", False)),
                "ngram_rank": int(getattr(args, "ngram_rank", 64)),
                "ngram_buckets": int(getattr(args, "ngram_buckets", 65536)),
                "ngram_order": int(getattr(args, "ngram_order", 3)),
                "ngram_shrinkage": float(getattr(args, "ngram_shrinkage", 0.1)),
                "vocab_chunk_size": int(args.vocab_row_chunk),
                "kl_chunk_tokens": int(args.kl_chunk_tokens),
                "max_rect_group_params": 2 if int(student_cfg.hidden_size) >= 640 else 8,
                "amp_dtype": (
                    "fp16"
                    if amp_dtype == torch.float16
                    else ("bf16" if amp_dtype == torch.bfloat16 else None)
                ),
                "fail_on_skip": True,
                "seed": int(args.seed),
            }
            he_field_names = {f.name for f in dc_fields(he.HealingEngineConfig)}
            if "fp16_vocab_weights" in he_field_names:
                he_cfg_kwargs["fp16_vocab_weights"] = bool(fp16_vocab_weights)
            if "fp16_init_scale" in he_field_names:
                he_cfg_kwargs["fp16_init_scale"] = float(fp16_init_scale)
            if "freeze_vocab_in_healing" in he_field_names:
                he_cfg_kwargs["freeze_vocab_in_healing"] = bool(freeze_vocab_in_healing)
            elif bool(freeze_vocab_in_healing):
                raise ValueError(
                    "--freeze-vocab-in-healing requested with --healing-engine, but HealingEngineConfig does not expose freeze_vocab_in_healing"
                )
            if "o6_no_host_sync" in he_field_names:
                he_cfg_kwargs["o6_no_host_sync"] = bool(o6_no_host_sync)
            elif o6_no_host_sync_arg is not None:
                raise ValueError(
                    "--o6-no-host-sync explicitly set with --healing-engine, but HealingEngineConfig does not expose o6_no_host_sync"
                )
            if "o6_ns_cadence" in he_field_names:
                he_cfg_kwargs["o6_ns_cadence"] = int(o6_ns_cadence)
            elif int(o6_ns_cadence) != 1:
                raise ValueError(
                    "--o6-ns-cadence > 1 requested with --healing-engine, but HealingEngineConfig does not expose o6_ns_cadence"
                )
            if "o6_fp32_ns" in he_field_names:
                he_cfg_kwargs["o6_fp32_ns"] = bool(o6_fp32_ns)
            elif bool(o6_fp32_ns):
                raise ValueError(
                    "--o6-fp32-ns requested with --healing-engine, but HealingEngineConfig does not expose o6_fp32_ns"
                )
            if "o6_bf16_ns" in he_field_names:
                he_cfg_kwargs["o6_bf16_ns"] = bool(o6_bf16_ns)
            elif bool(o6_bf16_ns):
                raise ValueError(
                    "--o6-bf16-ns requested with --healing-engine, but HealingEngineConfig does not expose o6_bf16_ns"
                )
            if "o6_ns_iters" in he_field_names:
                he_cfg_kwargs["o6_ns_iters"] = int(o6_ns_iters)
            elif int(o6_ns_iters) != 7:
                raise ValueError(
                    "--o6-ns-iters != 7 requested with --healing-engine, but HealingEngineConfig does not expose o6_ns_iters"
                )
            if "bf16_lm_head_kl" in he_field_names:
                he_cfg_kwargs["bf16_lm_head_kl"] = bool(bf16_lm_head_kl)
            elif bool(bf16_lm_head_kl):
                raise ValueError(
                    "--bf16-lm-head-kl requested with --healing-engine, but HealingEngineConfig does not expose bf16_lm_head_kl"
                )
            if "bf16_teacher_train" in he_field_names:
                he_cfg_kwargs["bf16_teacher_train"] = bool(bf16_teacher_train)
            elif bool(bf16_teacher_train):
                raise ValueError(
                    "--bf16-teacher-train requested with --healing-engine, but HealingEngineConfig does not expose bf16_teacher_train"
                )
            he_cfg = he.HealingEngineConfig(**he_cfg_kwargs)
            he_res = he.run_kl005_healing_engine(
                teacher,
                s2_atg_result.student,
                s2_atg_result.uq,
                s2_atg_result.lam_width,
                train_iter,
                val_batches,
                cfg=he_cfg,
                use_megakernel=use_model_megakernel,
                use_megakernel_explicit=use_megakernel_explicit,
                device=device,
                val_scored_utf8_bytes=val_scored_utf8_bytes,
            )
            he_json = he_res.to_json_dict()
            he_mk_active = bool(he_res.megakernel_active_runtime)
            he_peak_mb = float(he_res.peak_vram_mb)
            he_ngram = he_res.ngram_residual
            # Release `he_res` (which holds `.student` reference!) BEFORE checking student GC release!
            del he_res
            try:
                o6_diag_after, _ = run_o6_primal_dual_healing_diagnostic(
                    teacher,
                    s2_atg_result.student,
                    cert_probe_batches[0],
                    s2_atg_result.uq,
                    s2_atg_result.lam_width,
                    trust_budget_scale=float(args.o6_trust_budget_scale),
                    frozen_spec=o6_frozen_spec,
                )
            finally:
                if mk70_mod is not None:
                    mk70_mod.disable_chord_v70_megakernel(s2_atg_result.student)
            if save_ckpt_path is not None:
                saved_p = save_student_checkpoint_atomic(
                    save_ckpt_path,
                    s2_atg_result.student,
                    uq=s2_atg_result.uq,
                    lam_width=s2_atg_result.lam_width,
                    ngram_residual=he_ngram,
                    extra_meta={
                        "stage": "post_stage6_healing",
                        "mode": run_mode,
                        "seed": int(args.seed),
                        "attn_mode": str(s2_atg_result.student.cfg.attn_mode),
                        "heal_steps": int(heal_steps),
                        "ngram_residual_included": bool(he_ngram is not None),
                    },
                )
                report["saved_student_checkpoint"] = {
                    "path": saved_p,
                    "stage": "post_stage6_healing",
                    "attn_mode": str(s2_atg_result.student.cfg.attn_mode),
                    "ngram_residual_included": bool(he_ngram is not None),
                    "grouped_paged_calib_buffers": (
                        _extract_grouped_paged_calib_stats(s2_atg_result.student)
                        if str(s2_atg_result.student.cfg.attn_mode) == "grouped_paged"
                        else None
                    ),
                }
            he_ngram = None
            s2_student_ref = weakref.ref(s2_atg_result.student)
            s2_atg_result = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if s2_student_ref() is not None:
                raise AssertionError("Reference leak: s2_atg_full student was not GC-released after healing_engine_v70")
            he_json["student_gc_released"] = True
            report["o6_primal_dual_diagnostic_after_healing"] = o6_diag_after
            report["healing_engine"] = he_json
            report["megakernel_status"]["stage6_healing_active_runtime"] = bool(he_mk_active)
            all_mk_active = bool(s03_mk_active and he_mk_active) if use_model_megakernel else bool(s03_mk_active)
            report["megakernel_status"]["megakernel_active_runtime"] = bool(all_mk_active)
            report["memory_budget_summary"]["megakernel_active_runtime"] = bool(all_mk_active)
            report["stage_peak_vram_mb"]["stage6_healing_engine"] = float(he_peak_mb)
            report["stages_completed"].append("stage6_healing_engine")
        elif heal_steps > 0:
            heal_s2 = run_guarded_o6_healing(
                arm_name="s2_atg_full",
                teacher=teacher,
                student=s2_atg_result.student,
                uq=s2_atg_result.uq,
                lam_width=s2_atg_result.lam_width,
                heal_batches=heal_batches,
                val_batches=val_batches,
                heal_steps=heal_steps,
                base_lr=float(args.heal_lr),
                base_wd=float(args.heal_wd),
                rms_floor=float(args.rms_floor),
                guard_gamma=float(args.guard_gamma),
                norm_box_bound=float(args.norm_box_bound),
                kl_weight=float(args.kl_weight),
                hidden_mse_weight=float(args.hidden_mse_weight),
                ce_weight=float(args.ce_weight),
                grad_accum=int(args.grad_accum),
                eval_every=eval_every,
                kl_chunk_tokens=int(args.kl_chunk_tokens),
                vocab_row_chunk=int(args.vocab_row_chunk),
                amp_dtype=amp_dtype,
                fp16_vocab_weights=fp16_vocab_weights,
                freeze_vocab_in_healing=freeze_vocab_in_healing,
                o6_no_host_sync=o6_no_host_sync,
                o6_ns_cadence=o6_ns_cadence,
                o6_fp32_ns=o6_fp32_ns,
                o6_bf16_ns=o6_bf16_ns,
                o6_ns_iters=o6_ns_iters,
                fp16_init_scale=fp16_init_scale,
                val_scored_utf8_bytes=val_scored_utf8_bytes,
                fail_on_skip=True,
                use_megakernel=use_model_megakernel,
                use_megakernel_explicit=use_megakernel_explicit,
                detach_model_on_exit=False,
            )
            try:
                o6_diag_after, _ = run_o6_primal_dual_healing_diagnostic(
                    teacher,
                    s2_atg_result.student,
                    cert_probe_batches[0],
                    s2_atg_result.uq,
                    s2_atg_result.lam_width,
                    trust_budget_scale=float(args.o6_trust_budget_scale),
                    frozen_spec=o6_frozen_spec,
                )
            finally:
                if mk70_mod is not None:
                    mk70_mod.disable_chord_v70_megakernel(s2_atg_result.student)
            if save_ckpt_path is not None:
                saved_p = save_student_checkpoint_atomic(
                    save_ckpt_path,
                    s2_atg_result.student,
                    uq=s2_atg_result.uq,
                    lam_width=s2_atg_result.lam_width,
                    extra_meta={
                        "stage": "post_stage6_healing",
                        "mode": run_mode,
                        "seed": int(args.seed),
                        "attn_mode": str(s2_atg_result.student.cfg.attn_mode),
                        "heal_steps": int(heal_steps),
                        "ngram_residual_included": False,
                    },
                )
                report["saved_student_checkpoint"] = {
                    "path": saved_p,
                    "stage": "post_stage6_healing",
                    "attn_mode": str(s2_atg_result.student.cfg.attn_mode),
                    "ngram_residual_included": False,
                    "grouped_paged_calib_buffers": (
                        _extract_grouped_paged_calib_stats(s2_atg_result.student)
                        if str(s2_atg_result.student.cfg.attn_mode) == "grouped_paged"
                        else None
                    ),
                }
            s2_uq_cpu = s2_atg_result.uq.detach().cpu()
            s2_lam = float(s2_atg_result.lam_width)
            s2_student_ref = weakref.ref(s2_atg_result.student)
            s2_atg_result = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if s2_student_ref() is not None:
                raise AssertionError("Reference leak: s2_atg_full student was not GC-released before random_init healing")

            assert rand_student is not None
            rand_student.to(device=device)
            heal_rand = run_guarded_o6_healing(
                arm_name="random_init",
                teacher=teacher,
                student=rand_student,
                uq=s2_uq_cpu,
                lam_width=s2_lam,
                heal_batches=heal_batches,
                val_batches=val_batches,
                heal_steps=heal_steps,
                base_lr=float(args.heal_lr),
                base_wd=float(args.heal_wd),
                rms_floor=float(args.rms_floor),
                guard_gamma=float(args.guard_gamma),
                norm_box_bound=float(args.norm_box_bound),
                kl_weight=float(args.kl_weight),
                hidden_mse_weight=float(args.hidden_mse_weight),
                ce_weight=float(args.ce_weight),
                grad_accum=int(args.grad_accum),
                eval_every=eval_every,
                kl_chunk_tokens=int(args.kl_chunk_tokens),
                vocab_row_chunk=int(args.vocab_row_chunk),
                amp_dtype=amp_dtype,
                fp16_vocab_weights=fp16_vocab_weights,
                freeze_vocab_in_healing=freeze_vocab_in_healing,
                o6_no_host_sync=o6_no_host_sync,
                o6_ns_cadence=o6_ns_cadence,
                o6_fp32_ns=o6_fp32_ns,
                o6_bf16_ns=o6_bf16_ns,
                o6_ns_iters=o6_ns_iters,
                fp16_init_scale=fp16_init_scale,
                val_scored_utf8_bytes=val_scored_utf8_bytes,
                fail_on_skip=True,
                use_megakernel=use_model_megakernel,
                use_megakernel_explicit=use_megakernel_explicit,
                detach_model_on_exit=True,
            )
            rand_student_ref = weakref.ref(rand_student)
            rand_student = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if rand_student_ref() is not None:
                raise AssertionError("Reference leak: random_init student was not GC-released after healing")

            # Enforce strict equal committed updates and matched batch sequence across both arms (B6, #535!)
            if heal_s2["committed_updates"] != heal_steps or heal_rand["committed_updates"] != heal_steps:
                raise AssertionError(
                    f"Unequal committed updates: s2={heal_s2['committed_updates']}, rand={heal_rand['committed_updates']}, expected={heal_steps}"
                )
            if heal_s2["consumed_batch_indices"] != heal_rand["consumed_batch_indices"]:
                raise AssertionError("Matched healing arms did not consume identical batch sequence!")
            if heal_s2["o6_nonfinite_skips"] != 0 or heal_rand["o6_nonfinite_skips"] != 0:
                raise AssertionError("Nonzero O6 nonfinite skipped healing updates detected!")

            rand_final_kl = float(heal_rand["final_eval"]["teacher_student_kl_mean"])
            rand_final_nll = float(heal_rand["final_eval"]["val_nll"])
            rand_final_ppl = heal_rand["final_eval"]["val_ppl"]
            s2_final_ppl = heal_s2["final_eval"]["val_ppl"]
            s2_step_beats_rand_kl: int | None = None
            for pt in heal_s2["trajectory"]:
                if float(pt["teacher_student_kl_mean"]) <= rand_final_kl:
                    s2_step_beats_rand_kl = int(pt["step"])
                    break
            s2_step_beats_rand_nll: int | None = None
            for pt in heal_s2["trajectory"]:
                if float(pt["val_nll"]) <= rand_final_nll:
                    s2_step_beats_rand_nll = int(pt["step"])
                    break

            report["o6_primal_dual_diagnostic_after_healing"] = o6_diag_after
            report["guarded_o6_healing"] = {
                "s2_atg_full": heal_s2,
                "random_init": heal_rand,
                "comparison": {
                    "equal_committed_updates_verified": True,
                    "matched_batch_order_verified": True,
                    "s2_final_kl": float(heal_s2["final_eval"]["teacher_student_kl_mean"]),
                    "rand_final_kl": rand_final_kl,
                    "kl_advantage_ratio": rand_final_kl / max(float(heal_s2["final_eval"]["teacher_student_kl_mean"]), 1.0e-12),
                    "s2_final_nll": float(heal_s2["final_eval"]["val_nll"]),
                    "rand_final_nll": rand_final_nll,
                    "s2_final_ppl": s2_final_ppl,
                    "rand_final_ppl": rand_final_ppl,
                    "s2_zero_shot_beats_rand_healed_kl": bool(
                        float(heal_s2["initial_eval"]["teacher_student_kl_mean"]) <= rand_final_kl
                    ),
                    "s2_earliest_step_matching_rand_final_kl": s2_step_beats_rand_kl,
                    "s2_earliest_step_matching_rand_final_nll": s2_step_beats_rand_nll,
                    "s2_student_gc_released": bool(s2_student_ref() is None),
                    "rand_student_gc_released": bool(rand_student_ref() is None),
                },
            }
            stage6_mk_active = bool(heal_s2["megakernel_active_runtime"] and heal_rand["megakernel_active_runtime"])
            report["megakernel_status"]["stage6_healing_active_runtime"] = bool(stage6_mk_active)
            all_mk_active = bool(s03_mk_active and stage6_mk_active) if use_model_megakernel else bool(s03_mk_active)
            report["megakernel_status"]["megakernel_active_runtime"] = bool(all_mk_active)
            report["memory_budget_summary"]["megakernel_active_runtime"] = bool(all_mk_active)
            report["memory_budget_summary"]["est_vocab_chunk_scratch_mb"] = (
                0.0
                if freeze_vocab_in_healing
                else (
                    float(min(int(student_cfg.vocab_size), int(args.vocab_row_chunk)) * int(student_cfg.hidden_size) * 4) / (1024.0 * 1024.0)
                    if stage6_mk_active
                    else float(min(int(student_cfg.vocab_size), int(args.vocab_row_chunk)) * int(student_cfg.hidden_size) * 76) / (1024.0 * 1024.0)
                )
            )
            report["stage_peak_vram_mb"]["stage6_s2"] = float(heal_s2["peak_vram_mb"])
            report["stage_peak_vram_mb"]["stage6_rand"] = float(heal_rand["peak_vram_mb"])
            report["stages_completed"].append("stage6_guarded_o6_healing")
    finally:
        active_ngram_residual = None
        if mk70_mod is not None:
            if s2_atg_result is not None:
                mk70_mod.disable_chord_v70_megakernel(s2_atg_result.student)
            if rand_student is not None:
                mk70_mod.disable_chord_v70_megakernel(rand_student)
            if teacher_mk_attached:
                mk70_mod.disable_chord_v70_megakernel(teacher)

    # Smoke-mode end-to-end separation assertions
    if is_smoke:
        zs = report["zero_shot_4arm"]
        if resume_ckpt_path is None:
            kl_rand = float(zs["random_init"]["eval"]["teacher_student_kl_mean"])
            kl_sm = float(zs["random_init_scale_matched"]["eval"]["teacher_student_kl_mean"])
            kl_w = float(zs["weight_only_pca"]["eval"]["teacher_student_kl_mean"])
            kl_s2 = float(zs["s2_pca"]["eval"]["teacher_student_kl_mean"])
            kl_atg_pre = float(zs["s2_atg_full"]["eval_pre_tier1"]["teacher_student_kl_mean"])
            kl_atg = float(zs["s2_atg_full"]["eval"]["teacher_student_kl_mean"])
            if not (kl_atg_pre < kl_s2 < kl_w and kl_atg < kl_s2 and kl_atg < kl_rand and kl_atg < kl_sm):
                raise AssertionError(
                    f"Smoke zero-shot KL separation failed: rand={kl_rand:.4f}, rand_sm={kl_sm:.4f}, "
                    f"weight_only={kl_w:.4f}, s2_pca={kl_s2:.4f}, s2_atg_pre={kl_atg_pre:.4f}, s2_atg_full={kl_atg:.4f}"
                )
        else:
            if not bool(zs["s2_atg_full"]["certificate"]["all_certificates_valid"]):
                raise AssertionError("Smoke resumed checkpoint failed certificate validation!")
        if str(report["student_config"]["attn_mode"]) == "grouped_paged":
            gp_aud = zs["s2_atg_full"].get("grouped_paged_audit")
            if (
                (not isinstance(gp_aud, dict))
                or (not bool(gp_aud.get("all_certificates_valid", False)))
                or int(gp_aud.get("opened_pages", -1)) != 0
                or int(gp_aud.get("total_remote_pages", 0)) <= 0
            ):
                raise AssertionError(f"Smoke grouped_paged audit failed: {gp_aud}")
        if heal_steps > 0:
            if "healing_engine" in report:
                he_r = report["healing_engine"]
                if (
                    int(he_r["committed_updates"]) < 1
                    or (not bool(he_r["all_finite"]))
                    or (not bool(he_r["teacher_zero_grad_verified"]))
                    or (not bool(he_r.get("student_gc_released", False)))
                ):
                    raise AssertionError(f"Smoke healing_engine check failed: {he_r}")
            else:
                comp = report["guarded_o6_healing"]["comparison"]
                if not (comp["s2_final_kl"] < comp["rand_final_kl"] and comp["s2_final_nll"] < comp["rand_final_nll"]):
                    raise AssertionError(
                        f"Smoke healing failed: s2=(KL {comp['s2_final_kl']:.4f}, NLL {comp['s2_final_nll']:.4f}) vs "
                        f"rand=(KL {comp['rand_final_kl']:.4f}, NLL {comp['rand_final_nll']:.4f})"
                    )

    report["total_wall_time_s"] = float(time.perf_counter() - t_global)
    report["all_gates_passed"] = True
    save_json_atomic(out_path, report)
    return report


def run_pareto_sweep(args: argparse.Namespace) -> dict[str, Any]:
    """Empirical Zero-Shot Pareto Sweep (`--pareto-sweep`): load teacher ONCE, enable SM 7.5
    megakernel ONCE, evaluate teacher ONCE, collect diverse multi-article S2 sketch ONCE, then
    compile + Tier-1 align + evaluate + stream-certify all Pareto operating points cleanly in
    one pass with per-point atomic JSON checkpointing and zero VRAM leakage."""
    (
        run_mode,
        device,
        teacher_dtype,
        student_dtype,
        amp_dtype,
        compile_device,
        compile_solver_dtype,
        use_megakernel,
    ) = _validate_cli_args(args)
    args = _apply_chord_v73_preset(args, device)
    is_smoke = (run_mode == "smoke")
    v73_opts = _resolve_v73_compile_and_tier1_options(args, is_smoke=is_smoke)
    legacy_deprecation_reasons = _collect_legacy_deprecation_reasons(args, v73_opts)
    _emit_legacy_deprecation_stderr(legacy_deprecation_reasons)
    use_megakernel_explicit = bool(getattr(args, "use_megakernel", None) is True)
    use_model_megakernel = bool(use_megakernel and device.type == "cuda")
    use_compile_megakernel = bool(use_megakernel and compile_device.type == "cuda")
    fp16_vocab_weights = _resolve_fp16_vocab_weights(args, device, amp_dtype)
    fp16_init_scale = float(getattr(args, "fp16_init_scale", 512.0))
    freeze_vocab_in_healing = bool(getattr(args, "freeze_vocab_in_healing", False))
    enable_tier1 = bool(getattr(args, "enable_tier1", True))
    _seed_everything(int(args.seed))
    out_path = Path(args.out).resolve()

    t_global = time.perf_counter()
    report: dict[str, Any] = {
        "schema_version": "chord_v70_pareto_sweep_v1",
        "chord_version": CHORD_CANONICAL_VERSION,
        "legacy_deprecated_versions": list(LEGACY_DEPRECATED_VERSIONS),
        "legacy_deprecated_mode": bool(legacy_deprecation_reasons),
        "legacy_deprecation_reasons": list(legacy_deprecation_reasons),
        "mode": run_mode,
        "pareto_sweep": True,
        "seed": int(args.seed),
        "device": str(device),
        "compile_device": str(compile_device),
        "compile_solver_dtype": str(compile_solver_dtype),
        "use_megakernel": bool(use_megakernel),
        "enable_tier1": bool(enable_tier1),
        "teacher_dtype": str(teacher_dtype),
        "student_dtype": str(student_dtype),
        "amp_dtype": "none" if amp_dtype is None else str(amp_dtype),
        "cli_args": _to_jsonable({k: v for k, v in vars(args).items() if not k.startswith("_")}),
        "environment": _environment_metadata(device),
        "megakernel_status": {
            "requested": bool(use_megakernel),
            "explicit": bool(use_megakernel_explicit),
            "model_megakernel_enabled": bool(use_model_megakernel),
            "compile_megakernel_enabled": bool(use_compile_megakernel),
            "extension_loaded": False,
            "megakernel_active_runtime": False,
        },
        "stages_completed": [],
        "stage_peak_vram_mb": {},
        "pareto_points": {},
        "pareto_summary_table": [],
    }

    # --- Stage 0: Load Teacher & Diverse Multi-Article Datasets ONCE ---
    _reset_gpu_peak_vram(device)
    if is_smoke:
        teacher, _unused_scfg, calib_batches, heal_batches, val_batches, data_meta = (
            build_smoke_planted_teacher_and_data(
                seed=int(args.seed),
                device=device,
                dtype=teacher_dtype,
                use_clos3=True,
                attn_mode=str(args.attn_mode),
                window_size=int(args.window_size),
                page_size=int(args.page_size),
                sink_tokens=int(getattr(args, "sink_tokens", 4)),
                page_outliers=int(getattr(args, "page_outliers", 1)),
                page_open_tol=args.page_open_tol,
                tie_word_embeddings=getattr(args, "tie_word_embeddings", None),
            )
        )
        teacher_meta: dict[str, Any] = {
            "source": "synthetic_planted_32_to_16_smoke",
            "teacher_params": mb70.count_parameters(teacher),
            "param_counts": count_core_and_total_parameters(teacher),
            "forward_flops": estimate_chord_v70_forward_flops_per_tok(teacher.cfg),
            "teacher_config": asdict(teacher.cfg),
        }
        val_scored_utf8_bytes = None
        gauge_outer = int(args.clos_gauge_outer_iters) if args.clos_gauge_outer_iters is not None else 3
        clos_als = int(args.clos_als_iters) if args.clos_als_iters is not None else 6
        clos_restarts = int(args.clos_random_restarts) if args.clos_random_restarts is not None else 1
        cert_probe_batches = val_batches[:2]
    else:
        teacher, tokenizer, hf_meta = load_hf_qwen35_teacher(
            args.model_id,
            device=device,
            teacher_dtype=teacher_dtype,
            verify_hf_parity=not bool(args.skip_hf_parity),
            cache_dir=args.cache_dir,
        )
        teacher_meta = {
            "source": str(args.model_id),
            **hf_meta,
            "param_counts": count_core_and_total_parameters(teacher),
            "forward_flops": estimate_chord_v70_forward_flops_per_tok(teacher.cfg),
            "teacher_config": asdict(teacher.cfg),
        }
        calib_batches, heal_batches, val_batches, data_meta = load_wikitext2_batches(
            tokenizer,
            seq_len=int(args.seq_len),
            batch_size=int(args.batch_size),
            calib_batches_n=int(args.calib_batches),
            heal_batches_n=max(1, min(int(args.heal_pool_batches), 4)),
            val_batches_n=int(args.val_batches),
            calib_articles_n=int(args.calib_articles),
            cache_dir=args.cache_dir,
        )
        val_scored_utf8_bytes = data_meta["val_scored_utf8_bytes"]
        gauge_outer = int(args.clos_gauge_outer_iters) if args.clos_gauge_outer_iters is not None else 4
        clos_als = int(args.clos_als_iters) if args.clos_als_iters is not None else 10
        clos_restarts = int(args.clos_random_restarts) if args.clos_random_restarts is not None else 1
        probe_len = min(
            int(val_batches[0][0].size(1)),
            max(
                32,
                int(args.window_size)
                + 2 * int(args.page_size)
                + int(getattr(args, "sink_tokens", 4)),
            ),
        )
        cert_probe_batches = [(val_batches[0][0][:1, :probe_len], val_batches[0][1][:1, :probe_len])]

    pareto_specs = _pareto_operating_points(teacher.cfg, is_smoke=is_smoke)
    report["environment"] = _environment_metadata(device)
    report["resolved_runtime_config"] = {
        "compile_device": str(compile_device),
        "compile_solver_dtype": str(compile_solver_dtype),
        "use_megakernel": bool(use_megakernel),
        "use_model_megakernel": bool(use_model_megakernel),
        "use_compile_megakernel": bool(use_compile_megakernel),
        "amp_dtype": "none" if amp_dtype is None else str(amp_dtype),
        "fp16_vocab_weights": bool(fp16_vocab_weights),
        "fp16_init_scale": float(fp16_init_scale),
        "freeze_vocab_in_healing": bool(freeze_vocab_in_healing),
        "enable_tier1": bool(enable_tier1),
        "calib_batches": int(args.calib_batches),
        "calib_articles": int(args.calib_articles),
        "clos_gauge_outer_iters": int(gauge_outer),
        "clos_als_iters": int(clos_als),
        "clos_random_restarts": int(clos_restarts),
        "pareto_point_names": [str(pt["name"]) for pt in pareto_specs],
        "attn_mode": str(args.attn_mode),
        "window_size": int(args.window_size),
        "page_size": int(args.page_size),
        "sink_tokens": int(getattr(args, "sink_tokens", 4)),
        "page_outliers": int(getattr(args, "page_outliers", 1)),
        "secant_rank": int(args.secant_rank),
        "page_open_tol": args.page_open_tol,
        "chord_version": CHORD_CANONICAL_VERSION,
        "legacy_deprecated_versions": list(LEGACY_DEPRECATED_VERSIONS),
        "legacy_deprecated_mode": bool(legacy_deprecation_reasons),
        "legacy_deprecation_reasons": list(legacy_deprecation_reasons),
        "chord_v73_preset": bool(v73_opts["chord_v73"]),
        "chord_v73_options": _to_jsonable(v73_opts),
    }
    data_meta = dict(data_meta)
    data_meta["token_fingerprints_sha256"] = {
        "calib": _batches_sha256(calib_batches),
        "heal_pool": _batches_sha256(heal_batches),
        "val": _batches_sha256(val_batches),
    }
    report["teacher"] = teacher_meta
    report["dataset"] = data_meta

    teacher_param_counts = count_core_and_total_parameters(teacher)
    teacher_params = int(teacher_param_counts["total_params"])
    teacher_core_params = int(teacher_param_counts["core_params"])
    teacher_flops = estimate_chord_v70_forward_flops_per_tok(teacher.cfg)
    teacher_delta_state = _delta_state_elements(teacher.cfg)

    mk70_mod: Any | None = _import_v70_megakernel() if use_model_megakernel else None
    teacher_mk_attached = False
    teacher_mk_active_runtime = False
    pareto_students_mk_active_all = bool(use_model_megakernel)
    pareto_compile_mk_active_all = bool(use_compile_megakernel)
    sweep_vram_dev = device if device.type == "cuda" else compile_device

    try:
        if mk70_mod is not None:
            teacher_mk_info = mk70_mod.enable_chord_v70_megakernel(teacher, fast_train=True)
            teacher_mk_attached = True
            teacher_mk_active_runtime = _verify_megakernel_enable_result(
                teacher_mk_info,
                model=teacher,
                explicit=use_megakernel_explicit,
                expect_model_hooks=True,
                expect_optimizer=False,
                context="Pareto Stage 0 teacher",
            )
            report["megakernel_status"]["teacher"] = _to_jsonable(teacher_mk_info)
            report["megakernel_status"]["teacher_active_runtime"] = bool(teacher_mk_active_runtime)
            report["megakernel_status"]["extension_loaded"] = bool(teacher_mk_info.get("extension_loaded", False))
            report["megakernel_status"]["megakernel_active_runtime"] = bool(teacher_mk_active_runtime)
        elif use_compile_megakernel and use_megakernel_explicit:
            mk70_chk = _import_v70_megakernel()
            if not bool(mk70_chk.megakernel_available()):
                raise RuntimeError(
                    "Explicit --use-megakernel requested for CUDA compilation, but CUDA megakernel extension is unavailable (B6)"
                )
            report["megakernel_status"]["extension_loaded"] = True
            report["megakernel_status"]["megakernel_active_runtime"] = True

        teacher_eval = evaluate_model_vs_teacher(
            teacher,
            None,
            val_batches,
            kl_chunk_tokens=int(args.kl_chunk_tokens),
            val_scored_utf8_bytes=val_scored_utf8_bytes,
        )
        report["teacher_eval"] = teacher_eval
        report["stage_peak_vram_mb"]["stage0"] = _gpu_peak_vram_mb(device)
        report["stages_completed"].append("stage0_load_and_teacher_eval")
        save_json_atomic(out_path, report)

        # --- Stage 2: Single Diverse Multi-Article S2 Calibration Sketch (0 Teacher Backprop!) ---
        s2_calib_batches, s2_vram_guard = _prepare_s2_calib_batches_for_cuda_vram(teacher, calib_batches, device)
        s2_sketch_v73_kw = _filter_supported_v73_kwargs(
            tr70.collect_s2_sketch,
            v73_opts["sketch_kwargs"],
            _V73_SKETCH_DEFAULTS,
            context="collect_s2_sketch",
        )
        pt_transport_v73_kw = _filter_supported_v73_kwargs(
            tr70.TransportConfig,
            v73_opts["transport_kwargs"],
            _V73_TRANSPORT_DEFAULTS,
            context="TransportConfig",
        )
        _reset_gpu_peak_vram(device)
        t0_s2 = time.perf_counter()
        sketch = tr70.collect_s2_sketch(teacher, s2_calib_batches, device=device, **s2_sketch_v73_kw)
        s2_time_s = time.perf_counter() - t0_s2
        if (not sketch.zero_backprop_verified) or any(p.grad is not None for p in teacher.parameters()):
            raise AssertionError("collect_s2_sketch failed zero-teacher-backprop invariant!")
        report["s2_calibration_sketch"] = {
            "wall_time_s": float(s2_time_s),
            "peak_vram_mb": _gpu_peak_vram_mb(device),
            "zero_backprop_verified": bool(sketch.zero_backprop_verified),
            "total_tokens": int(sketch.n_tokens),
            "vram_guard": s2_vram_guard,
            "calibration_metadata": _to_jsonable(sketch.calibration_metadata),
        }
        report["stage_peak_vram_mb"]["stage2"] = _gpu_peak_vram_mb(device)
        report["stages_completed"].append("stage2_s2_sketch")
        save_json_atomic(out_path, report)

        # --- Stage 3: Multi-Point Zero-Shot Pareto Sweep ---
        for pt in pareto_specs:
            pt_name = str(pt["name"])
            is_identity = bool(pt.get("is_identity", False))
            pt_cfg = _build_pareto_student_config(teacher.cfg, pt, args)
            pt_flops = estimate_chord_v70_forward_flops_per_tok(pt_cfg)
            pt_delta_elems = _delta_state_elements(pt_cfg)

            _reset_gpu_peak_vram(sweep_vram_dev)
            if sweep_vram_dev.type == "cuda":
                torch.cuda.empty_cache()

            t0_c = time.perf_counter()
            if is_identity:
                pt_solver_dtype = torch.float64
                # Low-RAM (< 200 MiB) chunked exact identity transplant avoids 22.73 GiB FP64 host RAM spike (B2!)
                res = _compile_identity_transplant_low_ram(
                    teacher,
                    pt_cfg,
                    dtype=student_dtype,
                    target_device=device,
                    vocab_row_chunk=int(args.vocab_row_chunk),
                    use_compile_megakernel=use_compile_megakernel,
                )
            else:
                pt_solver_dtype = compile_solver_dtype
                pt_tcfg = tr70.TransportConfig(
                    mode="s2_atg_full",
                    optimize_clos_gauge=bool(pt_cfg.use_clos3 and (not pt_cfg.tie_word_embeddings)),
                    clos_gauge_outer_iters=gauge_outer,
                    clos_als_iters=clos_als,
                    clos_random_restarts=clos_restarts,
                    compute_device=compile_device,
                    solver_dtype=pt_solver_dtype,
                    use_megakernel=use_compile_megakernel,
                    seed=int(args.seed),
                    **pt_transport_v73_kw,
                )
                res = tr70.compile_atg_transport_v70(
                    teacher,
                    pt_cfg,
                    sketch=sketch,
                    transport_cfg=pt_tcfg,
                    dtype=student_dtype,
                    compute_device=compile_device,
                    solver_dtype=pt_solver_dtype,
                    use_megakernel=use_compile_megakernel,
                )
                _assert_default_grouped_paged_calib_buffers(res.student)
                pt_flops = estimate_chord_v70_forward_flops_per_tok(res.student.cfg)

            if sweep_vram_dev.type == "cuda":
                torch.cuda.empty_cache()
            res.student.to(device=device)
            res.student.eval()
            if sweep_vram_dev.type == "cuda":
                torch.cuda.synchronize(sweep_vram_dev)
            compile_s = time.perf_counter() - t0_c

            if use_compile_megakernel and use_megakernel_explicit and (not bool(res.diagnostics.get("megakernel_active", False))):
                raise RuntimeError(
                    f"Explicit --use-megakernel requested for Pareto point {pt_name!r}, but compiler reported "
                    f"megakernel_active=False (B6)"
                )
            if use_compile_megakernel:
                pareto_compile_mk_active_all = pareto_compile_mk_active_all and bool(
                    res.diagnostics.get("megakernel_active", False)
                )

            pt_mk_info: dict[str, Any] | None = None
            pt_mk_attached = False
            pt_mk_active = False
            pt_student_ref = weakref.ref(res.student)
            if mk70_mod is not None:
                pt_mk_info = mk70_mod.enable_chord_v70_megakernel(res.student, fast_train=True)
                pt_mk_attached = True

            try:
                if pt_mk_attached:
                    pt_mk_active = _verify_megakernel_enable_result(
                        pt_mk_info,
                        model=res.student,
                        explicit=use_megakernel_explicit,
                        expect_model_hooks=True,
                        expect_optimizer=False,
                        context=f"Pareto point {pt_name!r} student",
                    )
                    pareto_students_mk_active_all = pareto_students_mk_active_all and pt_mk_active

                # Activate 3rd-order SegConjConv4SiLU branch (m3=0) and verify exact zero change (B8!)
                probe_in0, probe_doc0 = cert_probe_batches[0]
                with torch.no_grad():
                    z_b = res.student(probe_in0.to(device=device), doc_ids=probe_doc0.to(device=device))
                n_conv_act = activate_segconj_third_branch_inplace(res.student)
                with torch.no_grad():
                    z_a = res.student(probe_in0.to(device=device), doc_ids=probe_doc0.to(device=device))
                    act_diff = float((z_b - z_a).abs().max().item())
                del z_b, z_a
                if act_diff != 0.0:
                    raise AssertionError(
                        f"Pareto point {pt_name!r}: activating SegConjConv4SiLU 3rd branch altered logits by {act_diff:.3e}"
                    )

                pt_param_counts = count_core_and_total_parameters(res.student)
                ev_pre = evaluate_model_vs_teacher(
                    teacher,
                    res.student,
                    val_batches,
                    uq=res.uq,
                    lam_width=res.lam_width,
                    kl_chunk_tokens=int(args.kl_chunk_tokens),
                    val_scored_utf8_bytes=val_scored_utf8_bytes,
                )
                ev_pre["val_nll_gap_vs_teacher"] = abs(float(ev_pre["val_nll"]) - float(teacher_eval["val_nll"]))
                cert_pre = certify_transport_v70_streamed(
                    teacher,
                    res.student,
                    cert_probe_batches,
                    res.uq,
                    res.lam_width,
                )
                if not cert_pre.all_certificates_valid:
                    raise AssertionError(
                        f"Pareto point {pt_name!r} failed pre-Tier-1 certification with {cert_pre.total_violations} violations!"
                    )
                if is_identity:
                    id_linf = float(cert_pre.oscillation_certs["logit_linf_max"])
                    if id_linf > 5.0e-3 or float(ev_pre["teacher_student_kl_mean"]) > 1.0e-4:
                        raise AssertionError(
                            f"Pareto A_identity pre-Tier-1 control check failed: logit_linf_max={id_linf:.3e}, "
                            f"KL={ev_pre['teacher_student_kl_mean']:.3e}"
                        )
                id_emb_sha_before: str | None = (
                    _tensor_streamed_sha256(res.student.embed_tokens.weight, int(args.vocab_row_chunk))
                    if (is_identity and bool(res.student.cfg.tie_word_embeddings))
                    else None
                )

                if enable_tier1:
                    ev_post_beta, ev_post_prior, cert_post, tier1_summary = _apply_and_evaluate_tier1_alignment(
                        teacher=teacher,
                        student=res.student,
                        uq=res.uq,
                        lam_width=res.lam_width,
                        calib_batches=s2_calib_batches,
                        val_batches=val_batches,
                        cert_probe_batches=cert_probe_batches,
                        teacher_eval=teacher_eval,
                        eval_pre_tier1=ev_pre,
                        kl_chunk_tokens=int(args.kl_chunk_tokens),
                        vocab_row_chunk=int(args.vocab_row_chunk),
                        val_scored_utf8_bytes=val_scored_utf8_bytes,
                        device=device,
                        label=f"Pareto {pt_name}",
                        tier1_v73_kwargs=v73_opts["tier1_kwargs"],
                    )
                    tier1_wall_s = float(tier1_summary["wall_time_s"])
                    # Re-assert A_identity control integrity AFTER Tier-1 (B3!)
                    if is_identity:
                        id_post_linf = float(cert_post.oscillation_certs["logit_linf_max"])
                        if id_post_linf > 5.0e-3 or float(ev_post_beta["teacher_student_kl_mean"]) > 1.0e-4:
                            raise AssertionError(
                                f"Pareto A_identity post-Tier-1 control check failed: logit_linf_max={id_post_linf:.3e}, "
                                f"KL={ev_post_beta['teacher_student_kl_mean']:.3e} (B3)"
                            )
                        if id_emb_sha_before is not None:
                            id_emb_sha_after = _tensor_streamed_sha256(
                                res.student.embed_tokens.weight, int(args.vocab_row_chunk)
                            )
                            if id_emb_sha_after != id_emb_sha_before:
                                raise AssertionError(
                                    "Pareto A_identity tied embed_tokens.weight was mutated during Tier-1 alignment (B3)!"
                                )
                else:
                    ev_post_beta = ev_pre
                    ev_post_prior = ev_pre
                    cert_post = cert_pre
                    tier1_summary = {"enabled": False}
                    tier1_wall_s = 0.0

                if (not is_identity) and str(res.student.cfg.attn_mode) == "grouped_paged":
                    gp_d_pt = getattr(cert_post, "_grouped_paged_details", None)
                    if (not isinstance(gp_d_pt, dict)) or int(gp_d_pt.get("total_remote_pages", 0)) <= 0:
                        raise AssertionError(
                            f"Pareto point {pt_name!r} in grouped_paged mode exercised 0 remote pages "
                            f"(window_size={res.student.cfg.window_size}, page_size={res.student.cfg.page_size}, "
                            f"sink_tokens={res.student.cfg.sink_tokens}, details={gp_d_pt}) (B6)"
                        )
                pt_peak_mb = _gpu_peak_vram_mb(sweep_vram_dev)
                pt_rec: dict[str, Any] = {
                    "name": pt_name,
                    "description": str(pt["description"]),
                    "is_identity": bool(is_identity),
                    "student_config": asdict(res.student.cfg),
                    "per_layer_ffn_sizes": _to_jsonable(res.student.cfg.per_layer_ffn_sizes),
                    "compile_time_s": float(compile_s),
                    "tier1_wall_time_s": float(tier1_wall_s),
                    "peak_vram_mb": float(pt_peak_mb),
                    "param_counts": pt_param_counts,
                    "core_compression_ratio_vs_teacher": float(teacher_core_params) / max(1.0, float(pt_param_counts["core_params"])),
                    "total_compression_ratio_vs_teacher": float(teacher_params) / max(1.0, float(pt_param_counts["total_params"])),
                    "forward_flops": pt_flops,
                    "flops_speedup_vs_teacher": float(teacher_flops["total_flops_per_tok"]) / max(1.0, float(pt_flops["total_flops_per_tok"])),
                    "core_flops_speedup_vs_teacher": float(teacher_flops["core_flops_per_tok"]) / max(1.0, float(pt_flops["core_flops_per_tok"])),
                    "delta_state_elements": int(pt_delta_elems),
                    "delta_state_ratio_vs_teacher": float(pt_delta_elems) / max(1.0, float(teacher_delta_state)),
                    "segconj_third_branch_activated_modules": int(n_conv_act),
                    "lam_width": float(res.lam_width),
                    "eval_pre_tier1": ev_pre,
                    "eval": ev_post_beta,
                    "eval_tier1_prior": ev_post_prior,
                    "certificate_pre_tier1": _certificate_to_json(cert_pre),
                    "certificate": _certificate_to_json(cert_post),
                    "tier1_alignment": tier1_summary,
                    "grouped_paged_calib_buffers": (
                        _extract_grouped_paged_calib_stats(res.student)
                        if str(res.student.cfg.attn_mode) == "grouped_paged"
                        else None
                    ),
                    "compiler_diagnostics": {
                        "mode": str(res.mode),
                        "compute_device": str(res.diagnostics.get("compute_device", compile_device)),
                        "solver_dtype": str(res.diagnostics.get("solver_dtype", pt_solver_dtype)),
                        "megakernel_active": bool(res.diagnostics.get("megakernel_active", False)),
                        "student_megakernel": _to_jsonable(pt_mk_info),
                        "student_megakernel_active_runtime": bool(pt_mk_active),
                        "tied_embedding_resolution": str(res.diagnostics.get("tied_embedding_resolution", "")),
                        "total_swiglu_truncation_cert": float(res.diagnostics.get("total_swiglu_truncation_cert", 0.0)),
                        "gauge_info": _to_jsonable(res.diagnostics.get("gauge_info")),
                    },
                }
            finally:
                if pt_mk_attached and mk70_mod is not None:
                    mk70_mod.disable_chord_v70_megakernel(res.student)
                del res
                gc.collect()
                if sweep_vram_dev.type == "cuda":
                    torch.cuda.empty_cache()

            gc_released = bool(pt_student_ref() is None)
            if not gc_released:
                raise AssertionError(f"Reference leak: Pareto point {pt_name!r} student was not GC-released!")
            pt_rec["student_gc_released"] = True

            report["pareto_points"][pt_name] = pt_rec
            report["pareto_summary_table"].append({
                "name": pt_name,
                "core_params": int(pt_param_counts["core_params"]),
                "total_params": int(pt_param_counts["total_params"]),
                "core_compression_ratio": float(pt_rec["core_compression_ratio_vs_teacher"]),
                "total_gflops_per_tok": float(pt_flops["total_gflops_per_tok"]),
                "core_gflops_per_tok": float(pt_flops["core_gflops_per_tok"]),
                "compile_time_s": float(compile_s),
                "tier1_wall_time_s": float(tier1_wall_s),
                "pre_tier1_kl": float(ev_pre["teacher_student_kl_mean"]),
                "pre_tier1_ppl": ev_pre["val_ppl"],
                "pre_tier1_top1": float(ev_pre["top1_agreement"]),
                "post_tier1_beta_kl": float(ev_post_beta["teacher_student_kl_mean"]),
                "post_tier1_beta_ppl": ev_post_beta["val_ppl"],
                "post_tier1_beta_top1": float(ev_post_beta["top1_agreement"]),
                "post_tier1_prior_kl": float(ev_post_prior["teacher_student_kl_mean"]),
                "post_tier1_prior_ppl": ev_post_prior["val_ppl"],
                "post_tier1_prior_top1": float(ev_post_prior["top1_agreement"]),
                "all_certificates_valid": bool(cert_post.all_certificates_valid),
                "peak_vram_mb": float(pt_peak_mb),
            })
            report["stage_peak_vram_mb"][f"pareto_{pt_name}"] = float(pt_peak_mb)
            report["stages_completed"].append(f"pareto_{pt_name}")
            # Refresh aggregate megakernel_status BEFORE every incremental JSON checkpoint!
            report["megakernel_status"]["pareto_students_active_runtime"] = bool(pareto_students_mk_active_all)
            report["megakernel_status"]["pareto_compile_active_runtime"] = bool(pareto_compile_mk_active_all)
            mk_parts_cur: list[bool] = []
            if use_model_megakernel:
                mk_parts_cur.extend([teacher_mk_active_runtime, pareto_students_mk_active_all])
            if use_compile_megakernel:
                mk_parts_cur.append(pareto_compile_mk_active_all)
            report["megakernel_status"]["megakernel_active_runtime"] = bool(mk_parts_cur) and all(mk_parts_cur)
            save_json_atomic(out_path, report)

        report["megakernel_status"]["pareto_students_active_runtime"] = bool(pareto_students_mk_active_all)
        report["megakernel_status"]["pareto_compile_active_runtime"] = bool(pareto_compile_mk_active_all)
        mk_parts: list[bool] = []
        if use_model_megakernel:
            mk_parts.extend([teacher_mk_active_runtime, pareto_students_mk_active_all])
        if use_compile_megakernel:
            mk_parts.append(pareto_compile_mk_active_all)
        report["megakernel_status"]["megakernel_active_runtime"] = bool(mk_parts) and all(mk_parts)
    finally:
        if mk70_mod is not None and teacher_mk_attached:
            mk70_mod.disable_chord_v70_megakernel(teacher)

    report["total_wall_time_s"] = float(time.perf_counter() - t_global)
    report["all_gates_passed"] = True
    save_json_atomic(out_path, report)
    return report


class _StoreAndMarkExplicit(argparse.Action):
    """Store a CLI option while recording its dest in `namespace._explicit_cli_args` so
    `--resume-student-ckpt` honors explicit CLI geometry overrides while preserving saved
    checkpoint defaults when flags are omitted."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        cur = list(getattr(namespace, "_explicit_cli_args", []))
        if self.dest not in cur:
            cur.append(self.dest)
        setattr(namespace, "_explicit_cli_args", cur)


class _StrictBooleanOptionalAction(argparse.BooleanOptionalAction):
    """`BooleanOptionalAction` that fails closed with `ValueError` when opposing positive and
    negative spellings (e.g. `--fit-attn-v-proj-ridge --no-fit-attn-v-proj-ridge`) are both
    passed on the same command line (`N8`)."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        super().__call__(parser, namespace, values, option_string)
        new_val = getattr(namespace, self.dest, None)
        seen = dict(getattr(namespace, "_strict_bool_seen", {}))
        if self.dest in seen and seen[self.dest] != new_val:
            raise ValueError(
                f"Conflicting opposing boolean CLI flags for --{self.dest.replace('_', '-')} "
                f"(saw both {seen[self.dest]} and {new_val} via {option_string!r})"
            )
        seen[self.dest] = new_val
        setattr(namespace, "_strict_bool_seen", seen)


class _StrictBoolConstAction(argparse.Action):
    """Store a boolean constant (`const=True` or `const=False`) while failing closed via
    `parser.error(...)` when opposing spellings (e.g. `--chord-v73` and `--legacy-v72`/`--no-chord-v73`)
    are both passed on the same command line."""

    def __init__(self, option_strings: Sequence[str], dest: str, const: bool, **kwargs: Any) -> None:
        super().__init__(option_strings=option_strings, dest=dest, nargs=0, const=bool(const), **kwargs)

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        new_val = bool(self.const)
        seen = dict(getattr(namespace, "_strict_bool_seen", {}))
        if self.dest in seen and seen[self.dest] != new_val:
            parser.error(
                f"Conflicting opposing boolean CLI flags for --{self.dest.replace('_', '-')} "
                f"(saw both {seen[self.dest]} and {new_val} via {option_string!r})"
            )
        seen[self.dest] = new_val
        setattr(namespace, "_strict_bool_seen", seen)
        setattr(namespace, self.dest, new_val)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Chord v7.3 Canonical Live Qwen3.5-0.8B Weight-Transport + Tier-1 Alignment + "
            "Guarded O6 Healing + SSD N-Gram Pilot (<= v7.2 legacy presets deprecated)"
        )
    )
    p.add_argument("--mode", choices=("smoke", "t4_pilot"), default=None, help="Execution mode (default: t4_pilot unless --smoke)")
    p.add_argument("--smoke", action="store_true", help="Fast deterministic CPU smoke test (< 30s, 0 network)")
    p.add_argument("--self-test", action="store_true", help="Run Chord v7.3 grouped_paged pilot CLI, checkpoint, cert & smoke self-test")
    p.add_argument("--out", type=str, default=str(V70_DIR / "t4_qwen35_0p8b_v70_pilot.json"), help="Output JSON path")
    p.add_argument("--seed", type=int, default=2026, help="Global RNG seed in [0, 2^32 - 300]")
    p.add_argument("--device", type=str, default="auto", help="Device: auto | cpu | cuda")
    p.add_argument(
        "--compile-device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Device for Stage 3 ATG compilation linear algebra: auto (matches --device) | cuda | cpu",
    )
    p.add_argument(
        "--compile-solver-dtype",
        choices=("auto", "fp32", "fp64"),
        default="auto",
        help="Solver precision for Stage 3 ATG compilation: auto (fp32 on CUDA, fp64 on CPU) | fp32 | fp64",
    )
    p.add_argument(
        "--use-megakernel",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable unified SM 7.5 Chord v7.0 CUDA megakernels for compilation, models, and O6 healing (default: True on CUDA, False on CPU)",
    )
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-0.8B", help="HF model ID for t4_pilot")
    p.add_argument("--cache-dir", type=str, default=None, help="Optional HF cache directory")
    p.add_argument("--skip-hf-parity", action="store_true", help="Skip live HF vs QwenHybridTeacher parity check")
    p.add_argument(
        "--identity-check",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run numerical identity d_S == d_T check (default: True in smoke, False in t4_pilot)",
    )

    # Precision & Student Architecture (t4_pilot)
    p.add_argument("--teacher-dtype", type=str, default="float32", help="Teacher master dtype (must be float32)")
    p.add_argument("--student-dtype", type=str, default="float32", help="Student master dtype (must be float32)")
    p.add_argument(
        "--amp-dtype",
        type=str,
        default="auto",
        help="CUDA/CPU autocast dtype during healing: auto (fp16 on CUDA, none on CPU) | fp16 | bf16 (with --healing-engine on SM >= 8.0 / CPU) | none (#535, #645)",
    )
    p.add_argument(
        "--fp16-vocab-weights",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Cast embed_tokens & lm_head to native FP16 during CUDA healing (default: True on CUDA FP16, False on CPU; saves ~1.5 GiB VRAM, #535)",
    )
    p.add_argument(
        "--fp16-init-scale",
        type=float,
        default=512.0,
        help="Initial dynamic FP16 loss scale for healing (default: 512.0, avoids Step-1 overflow trap, #535)",
    )
    p.add_argument(
        "--freeze-vocab-in-healing",
        dest="freeze_vocab_in_healing",
        action="store_true",
        default=None,
        help="Freeze embed_tokens and lm_head during Stage 6 healing (omits vocab grads & O6 momentum, saving ~2.5 GiB on T4 for Point B 896/3072, #549)",
    )
    p.add_argument(
        "--no-freeze-vocab-in-healing",
        dest="freeze_vocab_in_healing",
        action="store_false",
        help="Keep embed_tokens and lm_head unfrozen during Stage 6 healing (overrides --chord-v73)",
    )
    p.add_argument("--student-hidden-size", type=int, default=512, action=_StoreAndMarkExplicit, help="Compressed student hidden width d_S")
    p.add_argument("--student-ffn-size", type=int, default=1792, action=_StoreAndMarkExplicit, help="Compressed student SwiGLU FFN width")
    p.add_argument(
        "--per-layer-ffn-sizes",
        type=str,
        default=None,
        help="Optional comma-separated explicit per-layer SwiGLU FFN widths of length n_macros*(delta_per_macro+1) (#718)",
    )
    p.add_argument(
        "--tie-word-embeddings",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Tie student embed_tokens and lm_head with explicit final_norm.weight when d_S == d_T (default: True under --chord-v73 if d_S == d_T and teacher is tied, else False)",
    )
    p.add_argument("--student-delta-k-dim", type=int, default=64, action=_StoreAndMarkExplicit, help="Compressed student Delta head key dim r_k")
    p.add_argument("--student-delta-v-dim", type=int, default=96, action=_StoreAndMarkExplicit, help="Compressed student Delta head value dim r_v")
    p.add_argument("--student-attn-head-dim", type=int, default=128, action=_StoreAndMarkExplicit, help="Compressed student attention head dim")
    p.add_argument("--clos-b", type=int, default=16, action=_StoreAndMarkExplicit, help="Clos-3 block count b dividing student hidden/out dims")
    p.add_argument(
        "--no-clos3",
        dest="no_clos3",
        action="store_true",
        default=None,
        help="Disable Clos-3 factorization (dense control; default under --chord-v73)",
    )
    p.add_argument(
        "--use-clos3",
        dest="no_clos3",
        action="store_false",
        help="Enable Clos-3 factorization (overrides --chord-v73)",
    )
    p.add_argument("--delta-state-budget", type=int, default=None, help="Optional dynamic Hankel Delta state budget")
    p.add_argument(
        "--attn-mode",
        choices=("anchor_exact", "exact", "paged_secant", "grouped_paged"),
        default=None,
        help=(
            "Attention mode (default: grouped_paged under canonical Chord v7.3; anchor_exact under "
            "DEPRECATED --legacy-v72; paged_secant is DEPRECATED <= v7.2)"
        ),
    )
    p.add_argument("--window-size", type=int, default=16, action=_StoreAndMarkExplicit, help="Local exact window size W > 0 (paged_secant / grouped_paged)")
    p.add_argument("--page-size", type=int, default=8, action=_StoreAndMarkExplicit, help="Remote page size P > 0 (paged_secant / grouped_paged)")
    p.add_argument("--sink-tokens", type=int, default=4, action=_StoreAndMarkExplicit, help="Protected per-document remote sink prefix length S >= 0 for grouped_paged (default: 4)")
    p.add_argument("--page-outliers", type=int, default=1, action=_StoreAndMarkExplicit, help="Static centered-key outliers per remote page K >= 0 for grouped_paged (default: 1)")
    p.add_argument("--secant-rank", type=int, default=4, action=_StoreAndMarkExplicit, help="Paged-secant low-rank secant order")
    p.add_argument("--page-open-tol", type=float, default=None, help="Optional adaptive page-opening tolerance")
    p.add_argument("--save-student-ckpt", type=str, default=None, help="Optional atomic output path to save compiled/calibrated ChordV70Model checkpoint (with ChordV70Config + >=FP32 grouped_paged buffers + optional ngram_residual)")
    p.add_argument("--resume-student-ckpt", type=str, default=None, help="Optional existing student checkpoint path to load/resume (restores ChordV70Config via from_dict & >=FP32 grouped_page_beta/bias)")
    p.add_argument("--resume-transport-ckpt", type=str, default=None, help="Optional companion v7.3 transport checkpoint supplying student_config/uq/lam_width/calib/ngram_config when resuming a legacy healing_engine_v70 student_params-only checkpoint")
    p.add_argument(
        "--reset-resumed-ngram-on-heal",
        action="store_true",
        default=False,
        help="Explicitly allow Stage 6 healing (--heal-steps > 0) to discard/reinitialize a restored checkpoint's N-gram residual (required when re-healing a checkpoint containing an N-gram residual)",
    )

    # Compiler & Data Budget (t4_pilot)
    p.add_argument("--seq-len", type=int, default=128, help="Sequence length for WikiText-2 packing")
    p.add_argument("--batch-size", type=int, default=1, help="Micro-batch size for WikiText-2")
    p.add_argument("--calib-batches", type=int, default=64, help="Number of WikiText-2 train batches for S2 sketch (default: 64 -> 8,192 toks)")
    p.add_argument("--calib-articles", type=int, default=32, help="Target distinct evenly-spaced WikiText-2 train articles for S2 calibration (default: 32)")
    p.add_argument("--heal-pool-batches", type=int, default=256, help="Number of doc-disjoint WikiText-2 train batches for healing")
    p.add_argument("--val-batches", type=int, default=16, help="Number of WikiText-2 validation batches")
    p.add_argument("--clos-gauge-outer-iters", type=int, default=None, help="Clos-3 orthogonal gauge outer iterations")
    p.add_argument("--clos-als-iters", type=int, default=None, help="Clos-3 ALS iterations")
    p.add_argument("--clos-random-restarts", type=int, default=None, help="Clos-3 gauge random restarts")
    p.add_argument(
        "--enable-tier1",
        dest="enable_tier1",
        action="store_true",
        default=True,
        help="Run Tier-1 zero-backprop alignment after ATG compilation (default: True)",
    )
    p.add_argument(
        "--no-tier1",
        "--no-enable-tier1",
        dest="enable_tier1",
        action="store_false",
        help="Disable Tier-1 zero-backprop alignment",
    )
    p.add_argument(
        "--pareto-sweep",
        action="store_true",
        help="Run empirical zero-shot Pareto sweep across all operating points in one pass (skips Stage 6 healing)",
    )

    # Guarded O6 Healing
    p.add_argument("--heal-steps", type=int, default=None, help="Guarded O6 healing steps (default: 6 smoke / 400 t4_pilot)")
    p.add_argument("--eval-every", type=int, default=None, help="Validation evaluation cadence during healing")
    p.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation micro-steps per optimizer step")
    p.add_argument("--heal-lr", "--lr", dest="heal_lr", type=float, default=3.0e-4, help="Base LR for Guarded O6 healing (> 0)")
    p.add_argument("--heal-wd", "--weight-decay", dest="heal_wd", type=float, default=0.01, help="Base decoupled weight decay for O6 healing")
    p.add_argument("--rms-floor", type=float, default=1.0e-4, help="O6 RMS regularization floor")
    p.add_argument("--guard-gamma", type=float, default=0.1, help="O6 internal per-atom alignment safeguard gamma")
    p.add_argument("--norm-box-bound", type=float, default=4.0, help="Lean Part V.4 hard box bound on RMSNorm gains")
    p.add_argument("--o6-trust-budget-scale", type=float, default=0.05, help="O6 primal-dual diagnostic trust-region scale")
    p.add_argument("--kl-weight", type=float, default=1.0, help="Weight on forward teacher->student logit KL")
    p.add_argument("--hidden-mse-weight", type=float, default=0.5, help="Weight on projected macro-block hidden MSE")
    p.add_argument("--ce-weight", type=float, default=0.1, help="Weight on same-document next-token cross-entropy")
    p.add_argument("--kl-chunk-tokens", type=int, default=64, help="Token chunk size for memory-safe FP32 KL")
    p.add_argument("--vocab-row-chunk", type=int, default=16384, help="Row chunk size for Guarded O6 vocab updates")
    p.add_argument(
        "--o6-no-host-sync",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use Lean-verified zero-sync dual-probe FP32 Cholesky spectral certificate in ChordATGOptim (default: True on CUDA, False on CPU; eliminates ~180 FP64 eigvalsh syncs/step on T4, #587)",
    )
    p.add_argument(
        "--o6-ns-cadence",
        type=int,
        default=1,
        help="Newton-Schulz polar orthogonalization cadence K >= 1 for Guarded O6 core matrices (default: 1; pass 4 for Lean v6.7 cadence-4 ~5x healing speedup, #587)",
    )
    p.add_argument(
        "--o6-fp32-ns",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run strict-IEEE FP32 Newton-Schulz + zero-FP64-GEMM certified FP32 Cholesky spectral cap + exact O6 guard (default: False; auto-enabled on SM < 8.0 under --chord-v73, #619)",
    )
    p.add_argument(
        "--o6-bf16-ns",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run BF16 Tensor-Core Newton-Schulz (SM >= 8.0 / CPU; automatic FP32 fallback on pre-SM80) + strict-IEEE FP32 Higham Cholesky spectral cap + exact O6 guard (default: True on BF16 hw under --chord-v73, else False, #634)",
    )
    p.add_argument(
        "--o6-ns-iters",
        type=int,
        default=7,
        help="Newton-Schulz polar iteration count >= 1 for Guarded O6 core matrices (default: 7; opt-in 5 Muon-style, #634)",
    )
    p.add_argument(
        "--bf16-lm-head-kl",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable cached BF16 248K lm_head GEMMs + fused FP32 chunked KL in --healing-engine (default: True on BF16 hw under --chord-v73, else False, #634)",
    )
    p.add_argument(
        "--bf16-teacher-train",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run training teacher backbone forward under BF16 autocast in --healing-engine while keeping validation strictly FP32 (default: True on BF16 hw under --chord-v73, else False, #637)",
    )

    # Standalone KL <= 0.05 Healing Engine (`healing_engine_v70.py`, #533!)
    p.add_argument(
        "--healing-engine",
        dest="healing_engine",
        action="store_true",
        default=None,
        help="Delegate Stage 6 healing to standalone KL<=0.05 `healing_engine_v70.py` (cosine LR, layerwise L_hid, diverse corpus, early-stop, optional N-gram residual)",
    )
    p.add_argument(
        "--no-healing-engine",
        dest="healing_engine",
        action="store_false",
        help="Disable standalone --healing-engine (overrides --chord-v73)",
    )
    p.add_argument(
        "--hidden-distill-weight",
        type=float,
        default=None,
        help="Layerwise macro-block hidden distillation weight for --healing-engine (defaults to --hidden-mse-weight)",
    )
    p.add_argument(
        "--hidden-distill-decay",
        choices=("cosine", "linear", "constant"),
        default="cosine",
        help="Decay schedule for --healing-engine layerwise hidden distillation weight",
    )
    p.add_argument(
        "--heal-corpus",
        choices=("wikitext2", "wikitext103", "fineweb_edu"),
        default="wikitext103",
        help="Diverse doc-disjoint streaming healing corpus for --healing-engine in t4_pilot mode",
    )
    p.add_argument(
        "--target-val-kl",
        type=float,
        default=0.05,
        help="Early-stop target held-out validation KL for --healing-engine (default: 0.05)",
    )
    p.add_argument(
        "--enable-ngram-residual",
        dest="enable_ngram_residual",
        action="store_true",
        default=None,
        help="Enable zero-optimizer-state low-rank hashed N-gram residual corrector in --healing-engine",
    )
    p.add_argument(
        "--no-enable-ngram-residual",
        dest="enable_ngram_residual",
        action="store_false",
        help="Disable low-rank hashed N-gram residual corrector (overrides --chord-v73)",
    )
    p.add_argument("--ngram-rank", type=int, default=64, help="Low-rank N-gram basis rank r")
    p.add_argument("--ngram-buckets", type=int, default=65536, help="Hashed N-gram bucket count")
    p.add_argument("--ngram-order", type=int, default=3, help="Hashed N-gram context order in [2, 8]")
    p.add_argument("--ngram-shrinkage", type=float, default=0.1, help="Empirical-Bayes N-gram shrinkage lambda")
    p.add_argument("--healing-warmup-steps", type=int, default=None, help="Warmup steps for --healing-engine")
    p.add_argument("--healing-lr-min-ratio", type=float, default=0.02, help="Cosine min LR ratio for --healing-engine")
    p.add_argument("--healing-checkpoint-dir", type=str, default=None, help="Atomic checkpoint directory for --healing-engine")
    p.add_argument("--healing-checkpoint-every", type=int, default=250, help="Periodic checkpoint interval for --healing-engine")

    # Chord v7.3 Canonical Default Preset + Archival <= v7.2 Legacy Opt-In Flags (`#718`, `#720`, `#721`, `#722`)
    p.add_argument(
        "--chord-v73",
        dest="chord_v73",
        action=_StrictBoolConstAction,
        const=True,
        default=True,
        help=(
            "Canonical Chord v7.3 preset (ENABLED BY DEFAULT: Group OBS obs_hybrid + nonuniform FFN DP + "
            "adaptive eta* drift + terminal gamma Newton-CG + VarProj gate/up LM + grouped_paged attention + "
            "Track C log-MGF calib & W_V ridge + tied vocab + BF16 O6/KL + N-gram; any explicit flag overrides)"
        ),
    )
    p.add_argument(
        "--legacy-v72",
        "--no-chord-v73",
        dest="chord_v73",
        action=_StrictBoolConstAction,
        const=False,
        help=(
            "[DEPRECATED <=v7.2] Revert to archival <= v7.2 legacy defaults (anchor_exact, Clos-3, ward_legacy, "
            "non-adaptive fixed-eta Tier-1, non-healing-engine O6). Emits DeprecationWarning unless "
            "--suppress-legacy-deprecation-warning is passed."
        ),
    )
    p.add_argument(
        "--suppress-legacy-deprecation-warning",
        action="store_true",
        default=False,
        help="Suppress Python DeprecationWarning when explicitly invoking archival --legacy-v72 / --no-chord-v73 under -Werror (still logs stderr banner & JSON metadata)",
    )
    p.add_argument(
        "--max-ffn-x-samples",
        type=int,
        default=None,
        help="Max FFN input activation samples stored per layer in collect_s2_sketch (default: 4096 under canonical Chord v7.3 / OBS / ward_exact / DP, else 0 under --legacy-v72)",
    )
    p.add_argument(
        "--swiglu-compress-mode",
        choices=_VALID_SWIGLU_COMPRESS_MODES,
        default=None,
        help=(
            "SwiGLU FFN compression algorithm: obs_hybrid (canonical v7.3 default) | obs_prune | energy_prune | "
            "ward_exact | ward_legacy (DEPRECATED <=v7.2 default under --legacy-v72)"
        ),
    )
    p.add_argument("--obs-damping-alpha", type=float, default=0.03, help="Group OBS Gram ridge damping alpha > 0")
    p.add_argument("--obs-damping-grid", type=str, default=None, help="Optional comma-separated OBS damping grid floats")
    p.add_argument("--obs-block-rounds", type=int, default=1, help="Iterative block-OBS rounds >= 1")
    p.add_argument("--obs-val-frac", type=float, default=0.15, help="Held-out calibration fraction in [0, 0.5] for OBS/hybrid selection")
    p.add_argument("--obs-merge-cos-thresh", type=float, default=0.98, help="Cosine gate similarity threshold in (0, 1] for obs_hybrid merges")
    p.add_argument("--obs-merge-max-rms-ratio", type=float, default=1.5, help="Max gate RMS ratio >= 1.0 for obs_hybrid merges")
    p.add_argument("--obs-merge-topk", type=int, default=8, help="Top-k candidate merge neighbors per neuron >= 1")
    p.add_argument("--obs-rare-neff-min", type=float, default=8.0, help="Min effective activation count >= 0 protecting rare neurons")
    p.add_argument(
        "--enable-nonuniform-ffn-dp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable exact-budget GPU DP allocation of per_layer_ffn_sizes (default: True under canonical Chord v7.3, False under --legacy-v72)",
    )
    p.add_argument(
        "--ffn-dp-quantum",
        type=int,
        default=None,
        help="Neuron width quantum >= 1 for nonuniform FFN DP (default: 128 in t4_pilot, 8 in smoke when DP enabled)",
    )
    p.add_argument("--ffn-dp-min-width", type=int, default=None, help="Optional minimum per-layer FFN width >= 1 for DP")
    p.add_argument("--ffn-dp-max-width", type=int, default=None, help="Optional maximum per-layer FFN width >= 1 for DP")
    p.add_argument(
        "--ffn-dp-candidate-widths",
        type=str,
        default=None,
        help="Optional comma-separated positive int candidate widths for nonuniform FFN DP",
    )
    p.add_argument(
        "--tier1-adaptive-drift-eta",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable single-Cholesky 2-RHS adaptive drift eta* ridge in Tier-1 (default: True under canonical Chord v7.3, False under DEPRECATED --legacy-v72)",
    )
    p.add_argument(
        "--tier1-fit-terminal-norm-gamma",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable convex Newton-CG optimization of explicit tied final_norm.weight vector gamma in Tier-1 (default: True under canonical Chord v7.3, False under --legacy-v72)",
    )
    p.add_argument("--tier1-terminal-gamma-ridge", type=float, default=1e-2, help="Ridge regularization > 0 for terminal gamma Newton-CG")
    p.add_argument("--tier1-terminal-gamma-newton-iters", type=int, default=3, help="Outer Newton iterations >= 1 for terminal gamma")
    p.add_argument("--tier1-terminal-gamma-cg-iters", type=int, default=4, help="Inner CG iterations >= 1 for terminal gamma")
    p.add_argument("--tier1-terminal-gamma-max-rel-step", type=float, default=0.25, help="Max relative step > 0 for terminal gamma")
    p.add_argument(
        "--tier1-enable-varproj-gate-lm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable restricted Variable-Projection gate/up Levenberg-Marquardt PCG in Tier-1 (default: True under canonical Chord v7.3, False under --legacy-v72)",
    )
    p.add_argument("--tier1-varproj-top-q", type=int, default=256, help="Top-q active SwiGLU neurons >= 1 for VarProj gate/up LM")
    p.add_argument("--tier1-varproj-subspace-r", type=int, default=16, help="Input subspace rank r >= 1 for VarProj gate/up LM")
    p.add_argument("--tier1-varproj-pcg-iters", type=int, default=6, help="Fixed PCG iterations >= 1 for VarProj gate/up LM")
    p.add_argument(
        "--tier1-varproj-lm-damping-grid",
        type=str,
        default=None,
        help="Comma-separated positive LM damping grid floats for VarProj gate/up LM (default: 0.1,0.5)",
    )
    p.add_argument("--tier1-varproj-gate-rms-trust", type=float, default=0.08, help="Gate RMS trust-region radius > 0 for VarProj LM")
    p.add_argument(
        "--fit-grouped-paged-calib",
        action=_StrictBooleanOptionalAction,
        default=None,
        help="Enable closed-form 2x2 log-MGF grouped_paged (beta_h, bias_h) calibration in Tier-1 (default: True under canonical Chord v7.3 grouped_paged, else False)",
    )
    p.add_argument(
        "--grouped-paged-calib-ridge",
        type=float,
        default=1e-2,
        help="Ridge regularization > 0 for grouped_paged 2x2 log-MGF calibration (default: 1e-2)",
    )
    p.add_argument(
        "--grouped-paged-calib-beta-bounds",
        type=str,
        default="0.25,4.0",
        help="Comma-separated 'min,max' bounds (0 < min <= 1.0 <= max) for grouped_paged beta_h (default: 0.25,4.0)",
    )
    p.add_argument(
        "--grouped-paged-calib-bias-max",
        type=float,
        default=8.0,
        help="Maximum absolute grouped_paged bias_h >= 0 (default: 8.0)",
    )
    p.add_argument(
        "--fit-attn-v-proj-ridge",
        action=_StrictBooleanOptionalAction,
        default=None,
        help="Enable shared-KV attention v_proj proximal ridge recompilation in Tier-1 (default: True under canonical Chord v7.3 grouped_paged, else False)",
    )
    p.add_argument(
        "--attn-v-proj-ridge-grid",
        type=str,
        default=None,
        help="Optional comma-separated positive finite ridge grid floats for shared-KV attention v_proj proximal ridge",
    )

    # Lean v7.1 §4 SSD-Backed N-Gram Tier Micro-Benchmark
    p.add_argument("--ssd-ngram-bench", action="store_true", help="Run real-disk 4 KiB SSD N-gram tier benchmark")
    p.add_argument("--ssd-table-entries", type=int, default=16384, help="Total N-gram table entries M on disk")
    p.add_argument("--ssd-cache-entries", type=int, default=2048, help="Hot top-C RAM cache capacity")
    p.add_argument("--ssd-queries", type=int, default=4096, help="Number of Zipf queries to issue")
    p.add_argument("--ssd-zipf-alpha", type=float, default=1.05, help="Zipf exponent alpha > 0")
    return p


def run_grouped_paged_pilot_self_test() -> dict[str, Any]:
    """Comprehensive CPU self-test for Chord v7.3 `grouped_paged` pilot wiring:
      1. CLI/preset resolution (`--chord-v73 --attn-mode grouped_paged`, backwards-compatibility on
         `paged_secant`/`anchor_exact`, `--no-fit-*` overrides, Qwen3.5-0.8B `S=4, W=16, P=4, K=1`
         and `S=4, W=32, P=16, K=1` student configs, fail-closed invalid CLI guards).
      2. Atomic checkpoint save/load (`ChordV70Config.from_dict` with `sink_tokens`/`page_outliers`,
         bit-exact `>= FP32` `grouped_page_beta`/`grouped_page_bias` round-trip, legacy
         `student_params` fallback reset, fail-closed NaN & `< FP32` corruption checks).
      3. End-to-end `--smoke --chord-v73 --attn-mode grouped_paged --enable-tier1 --save-student-ckpt`
         plus `--resume-student-ckpt`, strict RFC-8259 JSON verification (`allow_nan=False`), AND
         `#666` `TorchDispatchMode` purity check (`0` `aten::nonzero`, `0` bool-mask `aten::index.Tensor`,
         `0` `svd`/`qr` in `evaluate_model_vs_teacher` and `0` `nonzero`/bool-mask/`qr` in
         `certify_transport_v70_streamed`).
    """
    from torch.utils._python_dispatch import TorchDispatchMode

    t0 = time.perf_counter()
    parser = build_arg_parser()
    cpu_dev = torch.device("cpu")

    # 1. CLI & Preset Resolution (`#722`: Chord v7.3 + grouped_paged canonical default; <= v7.2 legacy opt-in)
    assert CHORD_CANONICAL_VERSION == "7.3"
    assert LEGACY_DEPRECATED_VERSIONS == ("v6.7", "v7.0", "v7.2")
    for default_argv in (
        ["--smoke"],
        ["--smoke", "--chord-v73"],
        ["--smoke", "--chord-v73", "--attn-mode", "grouped_paged"],
    ):
        args_v73_gp = _apply_chord_v73_preset(parser.parse_args(default_argv), cpu_dev)
        opts_v73_gp = _resolve_v73_compile_and_tier1_options(args_v73_gp, is_smoke=True)
        assert args_v73_gp.chord_v73 is True
        assert args_v73_gp.attn_mode == "grouped_paged"
        assert int(args_v73_gp.sink_tokens) == 4 and int(args_v73_gp.page_outliers) == 1
        assert opts_v73_gp["transport_kwargs"]["swiglu_compress_mode"] == "obs_hybrid"
        assert opts_v73_gp["transport_kwargs"]["enable_nonuniform_ffn_dp"] is True
        assert opts_v73_gp["tier1_kwargs"]["adaptive_drift_eta"] is True
        assert opts_v73_gp["tier1_kwargs"]["fit_grouped_paged_calib"] is True
        assert opts_v73_gp["tier1_kwargs"]["fit_attn_v_proj_ridge"] is True
        assert opts_v73_gp["tier1_kwargs"]["grouped_paged_calib_beta_bounds"] == (0.25, 4.0)
        assert opts_v73_gp["tier1_kwargs"]["grouped_paged_calib_ridge"] == 1e-2
        assert opts_v73_gp["tier1_kwargs"]["grouped_paged_calib_bias_max"] == 8.0
        assert _collect_legacy_deprecation_reasons(args_v73_gp, opts_v73_gp) == []

    # Explicit non-grouped_paged modes, fixed-eta Tier-1, & archival <= v7.2 opt-in stamp legacy deprecation accurately
    for alt_argv, exp_v73, exp_mode, exp_sw, exp_legacy_dep in (
        (["--smoke", "--attn-mode", "paged_secant"], True, "paged_secant", "obs_hybrid", True),
        (["--smoke", "--chord-v73", "--attn-mode", "anchor_exact"], True, "anchor_exact", "obs_hybrid", False),
        (["--smoke", "--no-tier1-adaptive-drift-eta"], True, "grouped_paged", "obs_hybrid", True),
        (["--smoke", "--pareto-sweep", "--no-tier1-adaptive-drift-eta"], True, "grouped_paged", "obs_hybrid", True),
        (["--smoke", "--no-tier1", "--no-tier1-adaptive-drift-eta"], True, "grouped_paged", "obs_hybrid", False),
        (["--smoke", "--legacy-v72"], False, "anchor_exact", "ward_legacy", True),
        (["--smoke", "--no-chord-v73"], False, "anchor_exact", "ward_legacy", True),
    ):
        a_leg = _apply_chord_v73_preset(parser.parse_args(alt_argv), cpu_dev)
        o_leg = _resolve_v73_compile_and_tier1_options(a_leg, is_smoke=True)
        assert a_leg.chord_v73 is exp_v73
        assert a_leg.attn_mode == exp_mode
        assert o_leg["transport_kwargs"]["swiglu_compress_mode"] == exp_sw
        exp_track_c = bool(exp_v73 and exp_mode == "grouped_paged")
        assert o_leg["tier1_kwargs"]["fit_grouped_paged_calib"] is exp_track_c
        assert o_leg["tier1_kwargs"]["fit_attn_v_proj_ridge"] is exp_track_c
        reasons_leg = _collect_legacy_deprecation_reasons(a_leg, o_leg)
        assert bool(reasons_leg) is exp_legacy_dep
        if "--no-tier1-adaptive-drift-eta" in alt_argv and "--no-tier1" not in alt_argv:
            assert any("adaptive_drift_eta" in r for r in reasons_leg), f"Missing fixed-eta reason: {reasons_leg}"

    # Verify standalone _environment_metadata hashes chord_v70_macroblock.py + all 6 macroblock_v73/*.py modules!
    env_deps_chk = _environment_metadata(cpu_dev)["dependency_sha256"]
    expected_mb_dep_keys = (
        "chord_v70_macroblock.py",
        "macroblock_v73/__init__.py",
        "macroblock_v73/config_and_norms.py",
        "macroblock_v73/delta_net.py",
        "macroblock_v73/grouped_paged.py",
        "macroblock_v73/model.py",
        "macroblock_v73/selftest.py",
    )
    for mb_k in expected_mb_dep_keys:
        assert mb_k in env_deps_chk and len(env_deps_chk[mb_k]) == 64, f"Missing macroblock provenance key {mb_k!r}"

    # Verify CLI DeprecationWarning fires ONLY on --legacy-v72 / --no-chord-v73 without --suppress-legacy-deprecation-warning
    for w_argv, expect_warn in (
        (["--smoke"], False),
        (["--smoke", "--legacy-v72"], True),
        (["--smoke", "--no-chord-v73"], True),
        (["--smoke", "--legacy-v72", "--suppress-legacy-deprecation-warning"], False),
        (["--smoke", "--no-chord-v73", "--suppress-legacy-deprecation-warning"], False),
    ):
        a_w = parser.parse_args(w_argv)
        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always", DeprecationWarning)
            _maybe_warn_legacy_cli_preset(a_w)
        dep_w = [w for w in w_rec if issubclass(w.category, DeprecationWarning)]
        assert bool(dep_w) is expect_warn, f"Unexpected DeprecationWarning state for {w_argv!r}: {dep_w}"

    # Explicit overrides under --chord-v73 --attn-mode grouped_paged
    a_ovr = _apply_chord_v73_preset(
        parser.parse_args([
            "--smoke",
            "--chord-v73",
            "--attn-mode",
            "grouped_paged",
            "--no-fit-grouped-paged-calib",
            "--no-fit-attn-v-proj-ridge",
            "--grouped-paged-calib-ridge",
            "0.05",
            "--grouped-paged-calib-beta-bounds",
            "0.5,2.0",
            "--grouped-paged-calib-bias-max",
            "4.0",
            "--attn-v-proj-ridge-grid",
            "1e-4,1e-2,1.0",
        ]),
        cpu_dev,
    )
    o_ovr = _resolve_v73_compile_and_tier1_options(a_ovr, is_smoke=True)
    assert o_ovr["tier1_kwargs"]["fit_grouped_paged_calib"] is False
    assert o_ovr["tier1_kwargs"]["fit_attn_v_proj_ridge"] is False
    assert math.isclose(o_ovr["tier1_kwargs"]["grouped_paged_calib_ridge"], 0.05)
    assert o_ovr["tier1_kwargs"]["grouped_paged_calib_beta_bounds"] == (0.5, 2.0)
    assert math.isclose(o_ovr["tier1_kwargs"]["grouped_paged_calib_bias_max"], 4.0)
    assert o_ovr["tier1_kwargs"]["attn_v_proj_ridge_grid"] == (1e-4, 1e-2, 1.0)

    # Qwen3.5-0.8B target grouped_paged operating points: (S=4, W=16, P=4, K=1) & (S=4, W=32, P=16, K=1)
    qwen_t_cfg = mb70.qwen35_0p8b_config()
    qwen_target_cfgs: list[dict[str, Any]] = []
    for s_tok, win_sz, pg_sz, k_out in ((4, 16, 4, 1), (4, 32, 16, 1)):
        a_q = _apply_chord_v73_preset(
            parser.parse_args([
                "--chord-v73",
                "--attn-mode",
                "grouped_paged",
                "--sink-tokens",
                str(s_tok),
                "--window-size",
                str(win_sz),
                "--page-size",
                str(pg_sz),
                "--page-outliers",
                str(k_out),
            ]),
            cpu_dev,
        )
        _validate_cli_args(a_q)
        s_cfg_q = build_t4_student_config(qwen_t_cfg, a_q)
        assert s_cfg_q.attn_mode == "grouped_paged"
        assert s_cfg_q.sink_tokens == s_tok
        assert s_cfg_q.window_size == win_sz
        assert s_cfg_q.page_size == pg_sz
        assert s_cfg_q.page_outliers == k_out
        qwen_target_cfgs.append({
            "sink_tokens": int(s_cfg_q.sink_tokens),
            "window_size": int(s_cfg_q.window_size),
            "page_size": int(s_cfg_q.page_size),
            "page_outliers": int(s_cfg_q.page_outliers),
            "attn_mode": str(s_cfg_q.attn_mode),
        })

    # Fail-closed CLI validation checks (including N8 contradictory Track C flags and B7 Pareto save rejection!)
    for bad_argv in (
        ["--smoke", "--sink-tokens", "-1"],
        ["--smoke", "--page-outliers", "-1"],
        ["--smoke", "--grouped-paged-calib-beta-bounds", "2.0,4.0"],
        ["--smoke", "--grouped-paged-calib-ridge", "0.0"],
        ["--smoke", "--grouped-paged-calib-bias-max", "-0.1"],
        ["--smoke", "--attn-v-proj-ridge-grid", "1e-2,-1.0"],
        ["--smoke", "--resume-student-ckpt", "/nonexistent_chord_v73_ckpt_404.pt"],
        ["--smoke", "--resume-transport-ckpt", "/nonexistent_chord_v73_tr_404.pt"],
        ["--smoke", "--pareto-sweep", "--save-student-ckpt", "/tmp/bad_pareto_save.pt"],
        ["--smoke", "--attn-mode", "exact", "--fit-grouped-paged-calib"],
        ["--smoke", "--attn-mode", "exact", "--fit-attn-v-proj-ridge"],
        ["--smoke", "--attn-mode", "anchor_exact", "--fit-attn-v-proj-ridge"],
        ["--smoke", "--attn-mode", "grouped_paged", "--no-tier1", "--fit-attn-v-proj-ridge"],
        ["--smoke", "--attn-mode", "grouped_paged", "--fit-attn-v-proj-ridge", "--no-fit-attn-v-proj-ridge"],
        ["--smoke", "--attn-mode", "grouped_paged", "--fit-grouped-paged-calib", "--no-fit-grouped-paged-calib"],
        ["--smoke", "--save-student-ckpt", "/tmp/collide_out.pt", "--out", "/tmp/collide_out.pt"],
    ):
        raised = False
        try:
            a_bad = parser.parse_args(bad_argv)
            _validate_cli_args(a_bad)
            _resolve_v73_compile_and_tier1_options(_apply_chord_v73_preset(a_bad, cpu_dev), is_smoke=True)
        except (ValueError, FileNotFoundError):
            raised = True
        assert raised, f"Expected ValueError/FileNotFoundError for invalid CLI args: {bad_argv!r}"

    # Opposing --chord-v73 vs --legacy-v72 / --no-chord-v73 emit clean argparse usage error (SystemExit(2))!
    for opposing_argv in (
        ["--smoke", "--chord-v73", "--legacy-v72"],
        ["--smoke", "--chord-v73", "--no-chord-v73"],
    ):
        err_buf = io.StringIO()
        exit_code: int | str | None = None
        with contextlib.redirect_stderr(err_buf):
            try:
                parser.parse_args(opposing_argv)
            except SystemExit as exc:
                exit_code = exc.code
        assert exit_code == 2 and "--chord-v73" in err_buf.getvalue(), (
            f"Expected clean parser.error SystemExit(2) for {opposing_argv!r}, got code={exit_code!r}, stderr={err_buf.getvalue()!r}"
        )

    # 2. Checkpoint Save/Load Round-Trip, Legacy Student-Params Reset, & Corrupt Buffer Guards
    with tempfile.TemporaryDirectory(prefix="chord_v73_gp_selftest_") as tmp_dir_s:
        tmp_dir = Path(tmp_dir_s)
        teacher_chk, s_cfg_chk, _cal_b, _hl_b, val_b_chk, _meta_chk = build_smoke_planted_teacher_and_data(
            seed=2026,
            device=cpu_dev,
            dtype=torch.float32,
            use_clos3=False,
            attn_mode="grouped_paged",
            window_size=4,
            page_size=4,
            sink_tokens=4,
            page_outliers=1,
        )
        m_orig = mb70.ChordV70Model(s_cfg_chk).eval()
        with torch.no_grad():
            for m_i, blk in enumerate(m_orig.macro_blocks):
                blk.attn.mixer.grouped_page_beta.copy_(
                    torch.tensor([1.15 + 0.1 * m_i, 0.87 - 0.05 * m_i], dtype=torch.float32)
                )
                blk.attn.mixer.grouped_page_bias.copy_(
                    torch.tensor([-0.23 - 0.04 * m_i, 0.41 + 0.07 * m_i], dtype=torch.float32)
                )
        uq_dummy = torch.zeros((teacher_chk.cfg.hidden_size, s_cfg_chk.hidden_size), dtype=torch.float64)
        uq_dummy[: s_cfg_chk.hidden_size, :] = torch.eye(s_cfg_chk.hidden_size, dtype=torch.float64)
        lam_dummy = math.sqrt(float(s_cfg_chk.hidden_size) / float(teacher_chk.cfg.hidden_size))
        ckpt_unit = tmp_dir / "unit_student.pt"
        save_student_checkpoint_atomic(ckpt_unit, m_orig, uq=uq_dummy, lam_width=lam_dummy)

        m_loaded, uq_l, lam_l, meta_l = load_student_checkpoint(ckpt_unit, device=cpu_dev, dtype=torch.float32)
        assert asdict(m_loaded.cfg) == asdict(m_orig.cfg)
        assert uq_l is not None and torch.equal(uq_l, uq_dummy)
        assert lam_l is not None and math.isclose(lam_l, lam_dummy)
        assert meta_l["checkpoint_format"] == "model_state_dict"
        for blk_a, blk_b in zip(m_orig.macro_blocks, m_loaded.macro_blocks):
            assert blk_b.attn.mixer.grouped_page_beta.element_size() >= 4
            assert blk_b.attn.mixer.grouped_page_bias.element_size() >= 4
            assert torch.equal(blk_a.attn.mixer.grouped_page_beta, blk_b.attn.mixer.grouped_page_beta)
            assert torch.equal(blk_a.attn.mixer.grouped_page_bias, blk_b.attn.mixer.grouped_page_bias)
        with torch.no_grad():
            z_a = m_orig(val_b_chk[0][0], doc_ids=val_b_chk[0][1])
            z_b = m_loaded(val_b_chk[0][0], doc_ids=val_b_chk[0][1])
            assert float((z_a - z_b).abs().max().item()) == 0.0

        # Legacy student_params checkpoint resets grouped_page_beta/bias cleanly to 1.0/0.0 at >= FP32
        legacy_ckpt = tmp_dir / "legacy_student_params.pt"
        seen_p: set[int] = set()
        leg_params: dict[str, torch.Tensor] = {}
        for pname, p in m_orig.named_parameters():
            if id(p) not in seen_p:
                seen_p.add(id(p))
                leg_params[pname] = p.detach().cpu().clone()
        torch.save({"student_params": leg_params}, legacy_ckpt)
        m_leg, _uq_leg, _lam_leg, meta_leg = load_student_checkpoint(
            legacy_ckpt, device=cpu_dev, dtype=torch.float32, fallback_cfg=s_cfg_chk
        )
        assert meta_leg["checkpoint_format"] == "student_params_legacy"
        for blk_l in m_leg.macro_blocks:
            assert blk_l.attn.mixer.grouped_page_beta.element_size() >= 4
            assert torch.all(blk_l.attn.mixer.grouped_page_beta == 1.0)
            assert torch.all(blk_l.attn.mixer.grouped_page_bias == 0.0)

        # Legacy v7.2 model_state_dict (without grouped_page_beta/bias) restores cleanly to 1.0/0.0 >= FP32
        raw_payload = torch.load(ckpt_unit, map_location="cpu", weights_only=True)
        v72_sd = {
            k: v.clone()
            for k, v in raw_payload["model_state_dict"].items()
            if not (k.endswith(".grouped_page_beta") or k.endswith(".grouped_page_bias"))
        }
        v72_ckpt = tmp_dir / "legacy_v72_state_dict.pt"
        torch.save({"student_config": raw_payload["student_config"], "model_state_dict": v72_sd}, v72_ckpt)
        m_v72, _, _, meta_v72 = load_student_checkpoint(v72_ckpt, device=cpu_dev, dtype=torch.float32)
        assert meta_v72["checkpoint_format"] == "model_state_dict"
        for blk_v in m_v72.macro_blocks:
            assert blk_v.attn.mixer.grouped_page_beta.element_size() >= 4
            assert torch.all(blk_v.attn.mixer.grouped_page_beta == 1.0)
            assert torch.all(blk_v.attn.mixer.grouped_page_bias == 0.0)

        # B3: Reject damaged v7.3 checkpoints (missing 1 or all calibration keys), partial legacy sets,
        # bad [H_q, 1] buffer shapes (on BOTH save and load!), NaN, and < FP32 bfloat16!
        for corrupt_kind in ("nan", "bf16", "bad_shape", "v73_missing_one", "v73_missing_all", "legacy_partial"):
            bad_sd = {k: v.clone() for k, v in raw_payload["model_state_dict"].items()}
            bad_payload: dict[str, Any] = {
                "student_config": raw_payload["student_config"],
                "model_state_dict": bad_sd,
            }
            if corrupt_kind == "nan":
                bad_sd["macro_blocks.0.attn.mixer.grouped_page_beta"][0] = float("nan")
            elif corrupt_kind == "bf16":
                bad_sd["macro_blocks.0.attn.mixer.grouped_page_bias"] = bad_sd[
                    "macro_blocks.0.attn.mixer.grouped_page_bias"
                ].to(dtype=torch.bfloat16)
            elif corrupt_kind == "bad_shape":
                bad_sd["macro_blocks.0.attn.mixer.grouped_page_beta"] = bad_sd[
                    "macro_blocks.0.attn.mixer.grouped_page_beta"
                ].unsqueeze(-1)
            elif corrupt_kind == "v73_missing_one":
                bad_payload["schema_version"] = "chord_v73_student_ckpt_v1"
                del bad_sd["macro_blocks.0.attn.mixer.grouped_page_beta"]
            elif corrupt_kind == "v73_missing_all":
                bad_payload["schema_version"] = "chord_v73_student_ckpt_v1"
                for k_del in list(bad_sd.keys()):
                    if k_del.endswith(".grouped_page_beta") or k_del.endswith(".grouped_page_bias"):
                        del bad_sd[k_del]
            elif corrupt_kind == "legacy_partial":
                del bad_sd["macro_blocks.0.attn.mixer.grouped_page_beta"]
            bad_p = tmp_dir / f"corrupt_{corrupt_kind}.pt"
            torch.save(bad_payload, bad_p)
            bad_raised = False
            try:
                load_student_checkpoint(bad_p, device=cpu_dev, dtype=torch.float32)
            except RuntimeError:
                bad_raised = True
            assert bad_raised, f"Expected RuntimeError for corrupt checkpoint ({corrupt_kind})"

        # B3 save-side shape & non-persistent buffer rejections: fail closed BEFORE writing file!
        m_bad_shape = mb70.ChordV70Model(s_cfg_chk).eval()
        m_bad_shape.macro_blocks[0].attn.mixer._buffers["grouped_page_beta"] = torch.ones((2, 1), dtype=torch.float32)
        bad_save_raised = False
        try:
            save_student_checkpoint_atomic(tmp_dir / "bad_shape_save.pt", m_bad_shape)
        except RuntimeError:
            bad_save_raised = True
        assert bad_save_raised, "Expected save_student_checkpoint_atomic to reject [H_q, 1] calibration buffer shape"
        del m_bad_shape

        m_nonpers = mb70.ChordV70Model(s_cfg_chk).eval()
        mx_np = m_nonpers.macro_blocks[0].attn.mixer
        mx_np.register_buffer("grouped_page_beta", mx_np.grouped_page_beta.clone(), persistent=False)
        nonpers_p = tmp_dir / "nonpers_save.pt"
        nonpers_raised = False
        try:
            save_student_checkpoint_atomic(nonpers_p, m_nonpers)
        except RuntimeError:
            nonpers_raised = True
        assert nonpers_raised and (not nonpers_p.exists()), "B3a: Expected save_student_checkpoint_atomic to reject non-persistent calibration buffer"
        del m_nonpers

        # B3b: Modern chord_v73 schema with student_params (no model_state_dict) MUST fail closed!
        bad_v73_params_p = tmp_dir / "bad_v73_student_params.pt"
        torch.save(
            {"schema_version": "chord_v73_student_ckpt_v1", "student_config": raw_payload["student_config"], "student_params": leg_params},
            bad_v73_params_p,
        )
        v73_params_raised = False
        try:
            load_student_checkpoint(bad_v73_params_p, device=cpu_dev, dtype=torch.float32)
        except RuntimeError:
            v73_params_raised = True
        assert v73_params_raised, "B3b: Expected RuntimeError for modern v7.3 schema carrying only student_params"

        # N6: FP64 checkpoint save & reload preserves exact FP64 calibration & weight precision (no FP32 rounding)!
        m_fp64 = mb70.ChordV70Model(s_cfg_chk).to(dtype=torch.float64).eval()
        fp64_val = 1.0000000001
        with torch.no_grad():
            m_fp64.macro_blocks[0].attn.mixer.grouped_page_beta.fill_(fp64_val)
            m_fp64.embed_tokens.weight[0, 0] = fp64_val
        fp64_ckpt_p = tmp_dir / "unit_fp64.pt"
        save_student_checkpoint_atomic(fp64_ckpt_p, m_fp64, uq=uq_dummy, lam_width=lam_dummy)
        m_fp64_l, _, _, _ = load_student_checkpoint(fp64_ckpt_p, device=cpu_dev, dtype=torch.float64)
        assert float(m_fp64_l.macro_blocks[0].attn.mixer.grouped_page_beta[0].item()) == fp64_val, "N6: FP64 beta truncated!"
        assert float(m_fp64_l.embed_tokens.weight[0, 0].item()) == fp64_val, "N6: FP64 weight truncated!"
        del m_fp64, m_fp64_l

        # B9c: Reject integer uq, all-zero uq, integer embedding snapshot, and conflicting companion FFN config!
        bad_uq_int_p = tmp_dir / "bad_uq_int.pt"
        p_int_uq = dict(raw_payload)
        p_int_uq["uq"] = torch.ones((teacher_chk.cfg.hidden_size, s_cfg_chk.hidden_size), dtype=torch.int64)
        torch.save(p_int_uq, bad_uq_int_p)
        bad_uq_zero_p = tmp_dir / "bad_uq_zero.pt"
        p_zero_uq = dict(raw_payload)
        p_zero_uq["uq"] = torch.zeros((teacher_chk.cfg.hidden_size, s_cfg_chk.hidden_size), dtype=torch.float64)
        torch.save(p_zero_uq, bad_uq_zero_p)
        bad_emb_int_p = tmp_dir / "bad_emb_int.pt"
        bad_sd_int = {k: v.clone() for k, v in raw_payload["model_state_dict"].items()}
        bad_sd_int["embed_tokens.weight"] = bad_sd_int["embed_tokens.weight"].to(dtype=torch.int64)
        torch.save({"schema_version": "chord_v73_student_ckpt_v1", "student_config": raw_payload["student_config"], "model_state_dict": bad_sd_int}, bad_emb_int_p)
        bad_leg_int_p = tmp_dir / "bad_leg_emb_int.pt"
        bad_leg_p = {k: v.clone() for k, v in leg_params.items()}
        bad_leg_p["embed_tokens.weight"] = bad_leg_p["embed_tokens.weight"].to(dtype=torch.int64)
        torch.save({"student_params": bad_leg_p}, bad_leg_int_p)
        for bad_b9_p, b9_lbl in (
            (bad_uq_int_p, "integer_uq"),
            (bad_uq_zero_p, "zero_uq"),
            (bad_emb_int_p, "integer_embed_sd"),
            (bad_leg_int_p, "integer_embed_legacy"),
        ):
            b9c_raised = False
            try:
                load_student_checkpoint(bad_b9_p, device=cpu_dev, dtype=torch.float32, fallback_cfg=s_cfg_chk)
            except RuntimeError:
                b9c_raised = True
            assert b9c_raised, f"B9c: Expected RuntimeError for {b9_lbl}"
        bad_comp_cfg_d = dict(raw_payload["student_config"])
        bad_comp_cfg_d["ffn_size"] = int(bad_comp_cfg_d["ffn_size"]) + 8
        bad_comp_p = tmp_dir / "bad_companion_ffn.pt"
        torch.save({"student_config": bad_comp_cfg_d, "uq": uq_dummy, "lam_width": lam_dummy}, bad_comp_p)
        b9c_comp_raised = False
        try:
            load_student_checkpoint(ckpt_unit, device=cpu_dev, dtype=torch.float32, transport_ckpt_path=bad_comp_p)
        except RuntimeError:
            b9c_comp_raised = True
        assert b9c_comp_raised, "B9c: Expected RuntimeError for companion transport ckpt with conflicting FFN config"

        # B4: Per-macro tuple Delta dims accept matching scalar override and raise ValueError (never TypeError!) on conflict!
        tuple_cfg_d = s_cfg_chk.to_dict()
        tuple_cfg_d["delta_head_k_dim"] = [6, 6]
        tuple_cfg_d["delta_head_v_dim"] = [8, 8]
        tuple_cfg = mb70.ChordV70Config.from_dict(tuple_cfg_d)
        m_tup = mb70.ChordV70Model(tuple_cfg).eval()
        tup_ckpt_p = tmp_dir / "tuple_delta_ckpt.pt"
        save_student_checkpoint_atomic(tup_ckpt_p, m_tup, uq=uq_dummy, lam_width=lam_dummy)
        _validate_cli_args(parser.parse_args([
            "--smoke", "--resume-student-ckpt", str(tup_ckpt_p),
            "--student-delta-k-dim", "6", "--student-delta-v-dim", "8",
            "--out", str(tmp_dir / "tup_ok.json"),
        ]))
        for bad_tup_flag in (["--student-delta-k-dim", "4"], ["--student-delta-v-dim", "7"]):
            tup_conflict_ok = False
            try:
                _validate_cli_args(parser.parse_args([
                    "--smoke", "--resume-student-ckpt", str(tup_ckpt_p), *bad_tup_flag,
                    "--out", str(tmp_dir / "tup_bad.json"),
                ]))
            except ValueError:
                tup_conflict_ok = True
            assert tup_conflict_ok, f"B4: Expected ValueError (not TypeError) for tuple Delta conflict {bad_tup_flag!r}"
        del m_tup

        # B2: Exact multi-macro deployed trajectory enclosure regression (seed=2027, W=4, P=4, S=3, K=3)!
        _t_b2, s_cfg_b2, _, _, _, _ = build_smoke_planted_teacher_and_data(
            seed=2026,
            device=cpu_dev,
            dtype=torch.float32,
            use_clos3=False,
            attn_mode="grouped_paged",
            window_size=4,
            page_size=4,
            sink_tokens=3,
            page_outliers=3,
            n_calib=1,
            n_heal=0,
            n_val=1,
        )
        torch.manual_seed(2027)
        m_b2 = mb70.ChordV70Model(s_cfg_b2).eval()
        b2_toks = torch.randint(0, int(s_cfg_b2.vocab_size), (2, 20), dtype=torch.long)
        b2_docs = torch.zeros_like(b2_toks)
        b2_aud = run_strict_grouped_paged_audit(
            _t_b2, m_b2, [(b2_toks, b2_docs)], uq_dummy, lam_dummy, kl_chunk_tokens=16
        )
        assert b2_aud["deployed_trajectory_tracked"] is True
        assert b2_aud["eps_r_encloses_certified_path"] is True
        assert b2_aud["eps_r_fast_enclosure_valid"] is True
        assert b2_aud["certified_path_vs_exact_max_l2"] <= b2_aud["eps_r_max"]
        assert b2_aud["fast_path_vs_exact_max_l2"] <= b2_aud["eps_r_fast_enclosure_max"]
        # Independently verify macro-1 actual deployed Q/K/V dense FP64 error <= pilot fast_path_vs_exact_max_l2!
        with torch.no_grad():
            h_dep = m_b2.embed_tokens(b2_toks)
            for b2_m_i, b2_blk in enumerate(m_b2.macro_blocks):
                for b2_dl in b2_blk.deltas:
                    h_dep = b2_dl(h_dep, doc_ids=b2_docs, return_trace=False)
                if b2_m_i == 1:
                    _, tr_m1 = b2_blk.attn(h_dep, doc_ids=b2_docs, attn_mode="grouped_paged", return_trace=True)
                    mx1 = b2_blk.attn.mixer
                    seg1 = mb70._compute_doc_segment_ids(b2_docs, (2, 20))
                    yf1, _ = mx1._compute_grouped_paged(tr_m1["q"], tr_m1["k_rope"], tr_m1["v"], seg1, need_cert=False)
                    rep1 = mx1.num_q_heads // mx1.num_kv_heads
                    kf1 = tr_m1["k_rope"].repeat_interleave(rep1, dim=2) if rep1 > 1 else tr_m1["k_rope"]
                    vf1 = tr_m1["v"].repeat_interleave(rep1, dim=2) if rep1 > 1 else tr_m1["v"]
                    cm1 = torch.tril(torch.ones((20, 20), dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
                    sc1 = torch.matmul(tr_m1["q"].permute(0, 2, 1, 3).double(), kf1.permute(0, 2, 1, 3).double().transpose(-1, -2)) / math.sqrt(float(mx1.head_dim))
                    sc1 = sc1.masked_fill(~cm1, float("-inf"))
                    yex1 = torch.matmul(torch.softmax(sc1, dim=-1), vf1.permute(0, 2, 1, 3).double()).permute(0, 2, 1, 3)
                    m1_dep_err = float(torch.linalg.vector_norm(yf1.double() - yex1, dim=-1).amax().item())
                    assert m1_dep_err <= b2_aud["fast_path_vs_exact_max_l2"] + 1.0e-15
                    assert m1_dep_err <= b2_aud["eps_r_fast_enclosure_max"], (
                        f"B2 macro-1 deployed error {m1_dep_err:.3e} exceeded enclosure {b2_aud['eps_r_fast_enclosure_max']:.3e}"
                    )
                h_dep = b2_blk.attn(h_dep, doc_ids=b2_docs, attn_mode="grouped_paged", return_trace=False)
        del _t_b2, m_b2

        # B6: Verify BOTH Doc 0 and held-out Doc 1 span >= S + W + P + 1 tokens even at default W=16, P=8!
        _t_b6, _s_b6, _cal_b6, _hl_b6, val_b6, _ = build_smoke_planted_teacher_and_data(
            seed=2026,
            device=cpu_dev,
            dtype=torch.float32,
            use_clos3=False,
            attn_mode="grouped_paged",
            window_size=16,
            page_size=8,
            sink_tokens=4,
            page_outliers=1,
            n_calib=1,
            n_heal=0,
            n_val=1,
        )
        for _toks6, docs6 in val_b6[:1]:
            for b_i6 in range(docs6.size(0)):
                d0_len = int((docs6[b_i6] == 0).sum().item())
                d1_len = int((docs6[b_i6] == 1).sum().item())
                assert d0_len >= 16 + 8 + 4 + 1 and d1_len >= 16 + 8 + 4 + 1, f"B6 doc lengths too short: {d0_len}, {d1_len}"
        del _t_b6, _s_b6, _cal_b6, _hl_b6, val_b6

        # 3. End-to-End Smoke Run (Healing Engine + N-Gram Residual, B5!) + Save + Resume + B1/B2/B4/B7/B8/B9
        out_smoke_1 = tmp_dir / "smoke_gp_v73.json"
        ckpt_smoke = tmp_dir / "smoke_gp_v73_student.pt"
        args_run1 = parser.parse_args([
            "--smoke",
            "--chord-v73",
            "--attn-mode",
            "grouped_paged",
            "--sink-tokens",
            "4",
            "--page-outliers",
            "1",
            "--enable-tier1",
            "--heal-steps",
            "2",
            "--eval-every",
            "2",
            "--no-identity-check",
            "--save-student-ckpt",
            str(ckpt_smoke),
            "--out",
            str(out_smoke_1),
        ])
        rep1 = run_pilot(args_run1)
        assert rep1["all_gates_passed"] is True
        json.dumps(rep1, allow_nan=False)
        parsed_disk_1 = json.loads(out_smoke_1.read_text(encoding="utf-8"))
        assert parsed_disk_1["chord_version"] == CHORD_CANONICAL_VERSION
        assert parsed_disk_1["legacy_deprecated_versions"] == list(LEGACY_DEPRECATED_VERSIONS)
        assert parsed_disk_1["legacy_deprecated_mode"] is False
        assert parsed_disk_1["legacy_deprecation_reasons"] == []
        disk_deps_1 = parsed_disk_1["environment"]["dependency_sha256"]
        for mb_k in expected_mb_dep_keys:
            assert mb_k in disk_deps_1 and len(disk_deps_1[mb_k]) == 64, f"Missing disk provenance key {mb_k!r}"
        atg1 = parsed_disk_1["zero_shot_4arm"]["s2_atg_full"]
        assert atg1["certificate"]["all_certificates_valid"] is True
        gp_cert1 = atg1["certificate"]["grouped_paged_cert"]
        assert isinstance(gp_cert1, dict)
        assert gp_cert1["eps_r_closed_pages_max"] is not None
        assert gp_cert1["calib_stats"]["all_shape_ok"] is True
        assert gp_cert1["calib_stats"]["all_ge_fp32"] is True
        assert gp_cert1["calib_stats"]["all_finite"] is True
        gp_aud1 = atg1["grouped_paged_audit"]
        assert gp_aud1["all_certificates_valid"] is True
        assert int(gp_aud1["opened_pages"]) == 0
        assert int(gp_aud1["total_remote_pages"]) > 0
        # B2 assertions: certified path <= eps_r, fast path enclosed (zero fudge!), and clear path labels everywhere!
        assert gp_aud1["deployed_trajectory_tracked"] is True
        assert gp_aud1["eps_r_encloses_certified_path"] is True
        assert gp_aud1["eps_r_fast_enclosure_valid"] is True
        assert gp_aud1["certified_path_vs_exact_max_l2"] <= gp_aud1["eps_r_max"]
        assert gp_aud1["fast_path_vs_exact_max_l2"] <= gp_aud1["eps_r_fast_enclosure_max"]
        assert gp_aud1["eval"]["eval_path"] == "certified_fp64_trace"
        assert gp_aud1["eval_deployed_fast_path"]["eval_path"] == "deployed_fast_fp32"
        assert atg1["eval"]["eval_path"] == "deployed_fast_fp32"
        assert atg1["certificate"]["certified_eval_path"] == "certified_fp64_trace"
        t1_rep1 = atg1["tier1_alignment"]
        assert t1_rep1["enabled"] is True and t1_rep1["zero_backprop_verified"] is True
        assert isinstance(t1_rep1["grouped_paged_calib"], dict)
        assert isinstance(t1_rep1["attn_v_proj_ridge"], dict)
        assert parsed_disk_1["saved_student_checkpoint"]["stage"] == "post_stage6_healing"
        assert parsed_disk_1["saved_student_checkpoint"]["ngram_residual_included"] is True

        # B7: Verify --out == --resume-student-ckpt fails closed WITHOUT mutating binary checkpoint!
        ckpt_sha_before = hashlib.sha256(ckpt_smoke.read_bytes()).hexdigest()
        b7_raised = False
        try:
            run_pilot(parser.parse_args([
                "--smoke", "--resume-student-ckpt", str(ckpt_smoke), "--out", str(ckpt_smoke)
            ]))
        except ValueError:
            b7_raised = True
        assert b7_raised, "B7: Expected ValueError when --out collides with --resume-student-ckpt"
        assert hashlib.sha256(ckpt_smoke.read_bytes()).hexdigest() == ckpt_sha_before

        # B4: Verify conflicting explicit structural flags fail closed on resume!
        for conflict_argv in (
            ["--smoke", "--resume-student-ckpt", str(ckpt_smoke), "--student-hidden-size", "8", "--out", str(tmp_dir / "c1.json")],
            ["--smoke", "--resume-student-ckpt", str(ckpt_smoke), "--use-clos3", "--out", str(tmp_dir / "c2.json")],
            ["--smoke", "--resume-student-ckpt", str(ckpt_smoke), "--tie-word-embeddings", "--out", str(tmp_dir / "c3.json")],
            ["--smoke", "--resume-student-ckpt", str(ckpt_smoke), "--per-layer-ffn-sizes", "16,16,16,16,16,16", "--out", str(tmp_dir / "c4.json")],
            ["--smoke", "--resume-student-ckpt", str(ckpt_smoke), "--delta-state-budget", "128", "--out", str(tmp_dir / "c5.json")],
        ):
            c_raised = False
            try:
                _validate_cli_args(parser.parse_args(conflict_argv))
            except ValueError:
                c_raised = True
            assert c_raised, f"B4: Expected ValueError for conflicting structural flag on resume: {conflict_argv!r}"

        # B5 Reproduction A + N4: In-place --resume-student-ckpt s.pt --save-student-ckpt s.pt --no-tier1 --heal-steps 0
        # MUST preserve ngram_config + ngram_buffers bit-identically AND skip _prepare_s2_calib_batches_for_cuda_vram!
        ckpt_inplace = tmp_dir / "smoke_inplace_b5.pt"
        ckpt_inplace.write_bytes(ckpt_smoke.read_bytes())
        orig_s2_guard_fn = globals()["_prepare_s2_calib_batches_for_cuda_vram"]
        def _boom_s2_guard(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("N4: _prepare_s2_calib_batches_for_cuda_vram must NOT run on resume!")
        globals()["_prepare_s2_calib_batches_for_cuda_vram"] = _boom_s2_guard
        try:
            rep_b5_inplace = run_pilot(parser.parse_args([
                "--smoke",
                "--chord-v73",
                "--resume-student-ckpt",
                str(ckpt_inplace),
                "--save-student-ckpt",
                str(ckpt_inplace),
                "--no-tier1",
                "--heal-steps",
                "0",
                "--out",
                str(tmp_dir / "smoke_b5_inplace.json"),
            ]))
        finally:
            globals()["_prepare_s2_calib_batches_for_cuda_vram"] = orig_s2_guard_fn
        assert rep_b5_inplace["all_gates_passed"] is True
        assert rep_b5_inplace["saved_student_checkpoint"]["ngram_residual_included"] is True
        p_before_b5 = torch.load(ckpt_smoke, map_location="cpu", weights_only=True)
        p_after_b5 = torch.load(ckpt_inplace, map_location="cpu", weights_only=True)
        assert p_after_b5["ngram_config"] == p_before_b5["ngram_config"], "B5: ngram_config lost/changed on in-place save!"
        for k_nb, v_nb in p_before_b5["ngram_buffers"].items():
            assert torch.equal(p_after_b5["ngram_buffers"][k_nb], v_nb), f"B5: ngram_buffers[{k_nb!r}] changed on in-place save!"

        # B5 metadata tamper check: stripping both ngram_config & ngram_buffers while keeping meta.ngram_residual_included=True MUST fail!
        tampered_b5_p = tmp_dir / "tampered_b5_meta.pt"
        p_tamp = dict(p_before_b5)
        del p_tamp["ngram_config"]
        del p_tamp["ngram_buffers"]
        torch.save(p_tamp, tampered_b5_p)
        tamp_raised = False
        try:
            load_student_checkpoint(tampered_b5_p, device=cpu_dev, dtype=torch.float32, return_ngram=True)
        except RuntimeError:
            tamp_raised = True
        assert tamp_raised, "B5: Expected RuntimeError when meta.ngram_residual_included=True but N-gram fields stripped"

        # B5 re-heal opt-in check: re-healing a checkpoint with N-gram residual WITHOUT --reset-resumed-ngram-on-heal fails closed!
        b5_reheal_blocked = False
        try:
            run_pilot(parser.parse_args([
                "--smoke",
                "--chord-v73",
                "--resume-student-ckpt",
                str(ckpt_smoke),
                "--no-tier1",
                "--heal-steps",
                "1",
                "--eval-every",
                "1",
                "--out",
                str(tmp_dir / "smoke_b5_blocked.json"),
            ]))
        except ValueError:
            b5_reheal_blocked = True
        assert b5_reheal_blocked, "B5: Expected ValueError re-healing checkpoint with N-gram residual without --reset-resumed-ngram-on-heal"
        assert hashlib.sha256(ckpt_smoke.read_bytes()).hexdigest() == ckpt_sha_before

        # B5 + B1 (healing_engine): Resume saved checkpoint with --heal-steps 1 & --reset-resumed-ngram-on-heal!
        out_smoke_2 = tmp_dir / "smoke_gp_v73_resumed_he.json"
        args_run2 = parser.parse_args([
            "--smoke",
            "--chord-v73",
            "--resume-student-ckpt",
            str(ckpt_smoke),
            "--reset-resumed-ngram-on-heal",
            "--no-tier1",
            "--heal-steps",
            "1",
            "--eval-every",
            "1",
            "--out",
            str(out_smoke_2),
        ])
        rep2 = run_pilot(args_run2)
        assert rep2["all_gates_passed"] is True
        assert rep2["resumed_ngram_residual_reset_for_reheal"] is True
        assert rep2["healing_engine"]["student_gc_released"] is True
        json.dumps(rep2, allow_nan=False)
        assert rep2["student_config"]["attn_mode"] == "grouped_paged"
        assert int(rep2["student_config"]["sink_tokens"]) == 4
        assert int(rep2["student_config"]["page_outliers"]) == 1
        atg2 = rep2["zero_shot_4arm"]["s2_atg_full"]
        assert atg2["certificate"]["all_certificates_valid"] is True
        assert atg2["grouped_paged_audit"]["opened_pages"] == 0
        assert atg2["grouped_paged_audit"]["total_remote_pages"] > 0
        # B5: Exact parity between healing_engine final_eval and resumed eval_with_ngram_residual!
        assert "eval_with_ngram_residual" in atg2
        he_kl_saved = float(rep1["healing_engine"]["final_eval"]["teacher_student_kl_mean"])
        resumed_ng_kl = float(atg2["eval_with_ngram_residual"]["teacher_student_kl_mean"])
        assert abs(resumed_ng_kl - he_kl_saved) < 1.0e-5, (
            f"B5 N-gram residual parity mismatch: saved={he_kl_saved:.6f} vs resumed={resumed_ng_kl:.6f}"
        )

        # B1 (legacy guarded O6) + B4 (explicit geometry override reflected in resolved_runtime_config!):
        out_smoke_3 = tmp_dir / "smoke_gp_v73_resumed_ovr.json"
        args_run3 = parser.parse_args([
            "--smoke",
            "--chord-v73",
            "--resume-student-ckpt",
            str(ckpt_smoke),
            "--reset-resumed-ngram-on-heal",
            "--attn-mode",
            "grouped_paged",
            "--window-size",
            "6",
            "--page-size",
            "3",
            "--sink-tokens",
            "2",
            "--page-outliers",
            "1",
            "--no-tier1",
            "--no-healing-engine",
            "--heal-steps",
            "1",
            "--eval-every",
            "1",
            "--out",
            str(out_smoke_3),
        ])
        rep3 = run_pilot(args_run3)
        assert rep3["all_gates_passed"] is True
        assert rep3["guarded_o6_healing"]["comparison"]["s2_student_gc_released"] is True
        json.dumps(rep3, allow_nan=False)
        for k_g, v_g in (("window_size", 6), ("page_size", 3), ("sink_tokens", 2), ("page_outliers", 1)):
            assert int(rep3["student_config"][k_g]) == v_g
            assert int(rep3["resolved_runtime_config"][k_g]) == v_g
        assert rep3["zero_shot_4arm"]["s2_atg_full"]["grouped_paged_audit"]["all_certificates_valid"] is True

        # B9a + B9b: End-to-end resume of REAL frozen healing_engine_v70 format (`student_params + meta + ngram_buffers`,
        # NO `ngram_config`!) with verified companion carrying non-default calibration buffers + `ngram_config`!
        resumed_s_for_leg, uq_for_leg, lam_for_leg, _, ng_for_leg = load_student_checkpoint(
            ckpt_smoke, device=cpu_dev, dtype=torch.float32, return_ngram=True
        )
        assert uq_for_leg is not None and lam_for_leg is not None and ng_for_leg is not None
        # Build companion with distinct non-default calibration buffers (0.91 / 0.04) + ngram_config!
        comp_cal_ckpt = tmp_dir / "companion_cal_b9.pt"
        with torch.no_grad():
            for blk_c in resumed_s_for_leg.macro_blocks:
                blk_c.attn.mixer.grouped_page_beta.fill_(0.91)
                blk_c.attn.mixer.grouped_page_bias.fill_(0.04)
        save_student_checkpoint_atomic(
            comp_cal_ckpt, resumed_s_for_leg, uq=uq_for_leg, lam_width=lam_for_leg, ngram_residual=ng_for_leg
        )
        seen_leg2: set[int] = set()
        leg_p_map2: dict[str, torch.Tensor] = {}
        for pn, pv in resumed_s_for_leg.named_parameters():
            if id(pv) not in seen_leg2:
                seen_leg2.add(id(pv))
                leg_p_map2[pn] = pv.detach().cpu().clone()
        leg_smoke_ckpt = tmp_dir / "legacy_he_smoke.pt"
        torch.save(
            {
                "student_params": leg_p_map2,
                "meta": {"step": 2, "tokens_processed": 128},
                "ngram_buffers": ng_for_leg.snapshot_cpu(),
            },
            leg_smoke_ckpt,
        )
        b9_missing_raised = False
        try:
            _validate_cli_args(parser.parse_args([
                "--smoke", "--resume-student-ckpt", str(leg_smoke_ckpt), "--heal-steps", "0", "--out", str(tmp_dir / "b9_fail.json")
            ]))
        except ValueError:
            b9_missing_raised = True
        assert b9_missing_raised, "B9: Expected ValueError resuming compressed student_params-only ckpt without --resume-transport-ckpt"
        # Companion without ngram_config MUST fail closed when primary has ngram_buffers!
        comp_no_ng_ckpt = tmp_dir / "companion_no_ng_b9.pt"
        save_student_checkpoint_atomic(comp_no_ng_ckpt, resumed_s_for_leg, uq=uq_for_leg, lam_width=lam_for_leg)
        b9a_missing_ngcfg_raised = False
        try:
            load_student_checkpoint(
                leg_smoke_ckpt, device=cpu_dev, dtype=torch.float32, transport_ckpt_path=comp_no_ng_ckpt, return_ngram=True
            )
        except RuntimeError:
            b9a_missing_ngcfg_raised = True
        assert b9a_missing_ngcfg_raised, "B9a: Expected RuntimeError when frozen ngram_buffers lacks ngram_config in both payloads"

        out_smoke_b9 = tmp_dir / "smoke_gp_v73_resumed_legacy_b9.json"
        rep_b9 = run_pilot(parser.parse_args([
            "--smoke",
            "--chord-v73",
            "--resume-student-ckpt",
            str(leg_smoke_ckpt),
            "--resume-transport-ckpt",
            str(comp_cal_ckpt),
            "--no-tier1",
            "--heal-steps",
            "0",
            "--out",
            str(out_smoke_b9),
        ]))
        assert rep_b9["all_gates_passed"] is True
        assert rep_b9["resumed_student_checkpoint"]["checkpoint_format"] == "student_params_legacy"
        assert rep_b9["resumed_student_checkpoint"]["grouped_paged_calib_source"] == "companion_transport_checkpoint"
        assert rep_b9["resumed_student_checkpoint"]["ngram_residual_included"] is True
        cal_b9 = rep_b9["resumed_student_checkpoint"]["grouped_paged_calib_stats"]
        assert abs(float(cal_b9["beta_min"]) - 0.91) < 1.0e-6 and abs(float(cal_b9["bias_min"]) - 0.04) < 1.0e-6, (
            f"B9b: Companion calibration buffers were not inherited: {cal_b9}"
        )
        assert "eval_with_ngram_residual" in rep_b9["zero_shot_4arm"]["s2_atg_full"]
        json.dumps(rep_b9, allow_nan=False)
        del resumed_s_for_leg, ng_for_leg

        # Dual-cert validator unit checks (N1, N2, N3): accept +inf ratioCert cleanly as None; reject tampered/bad-dtype/bad-remote!
        g_cl = torch.tensor([[[0.5, 1.0]]], dtype=torch.float64)
        g_rc_inf = torch.tensor([[[float("inf"), 0.8]]], dtype=torch.float64)
        g_rc_all_inf = torch.tensor([[[float("inf"), float("inf")]]], dtype=torch.float64)
        g_eps_ok = torch.minimum(g_cl, g_rc_inf)
        ok_inf, eps_inf_v, det_inf = _validate_pilot_retrieval_cert_dict(
            {
                "mode": "grouped_paged",
                "all_certified": True,
                "tol_satisfied": True,
                "opened_pages": 0,
                "total_remote_pages": 2,
                "eps_r_max": float(g_eps_ok.amax().item()),
                "eps_r": g_eps_ok,
                "eps_r_closed_pages": g_cl,
                "eps_r_ratio_cert": g_rc_inf,
            },
            expected_mode="grouped_paged",
            page_open_tol=None,
            expected_grid_shape=(1, 1, 2),
            expected_device=cpu_dev,
        )
        assert ok_inf and math.isclose(eps_inf_v, 0.8)
        assert det_inf is not None and det_inf["ratio_cert_finite_count"] == 1 and det_inf["ratio_cert_total_count"] == 2
        assert math.isclose(det_inf["eps_r_ratio_cert_max_finite"], 0.8)
        json.dumps(det_inf, allow_nan=False)
        ok_all_inf, _, det_all_inf = _validate_pilot_retrieval_cert_dict(
            {
                "mode": "grouped_paged",
                "all_certified": True,
                "tol_satisfied": True,
                "opened_pages": 0,
                "total_remote_pages": 2,
                "eps_r_max": 1.0,
                "eps_r": g_cl,
                "eps_r_closed_pages": g_cl,
                "eps_r_ratio_cert": g_rc_all_inf,
            },
            expected_mode="grouped_paged",
            page_open_tol=None,
            expected_grid_shape=(1, 1, 2),
            expected_device=cpu_dev,
        )
        assert ok_all_inf and det_all_inf is not None and det_all_inf["eps_r_ratio_cert_max_finite"] is None
        for bad_cert in (
            {
                "mode": "grouped_paged", "all_certified": True, "tol_satisfied": True, "opened_pages": 1, "total_remote_pages": 2,
                "eps_r_max": 0.8, "eps_r": g_eps_ok, "eps_r_closed_pages": g_cl, "eps_r_ratio_cert": g_rc_inf,
            },
            {
                "mode": "grouped_paged", "all_certified": True, "tol_satisfied": True, "opened_pages": 0, "total_remote_pages": -1,
                "eps_r_max": 0.8, "eps_r": g_eps_ok, "eps_r_closed_pages": g_cl, "eps_r_ratio_cert": g_rc_inf,
            },
            {
                "mode": "grouped_paged", "all_certified": True, "tol_satisfied": True, "opened_pages": 0, "total_remote_pages": 2,
                "eps_r_max": 0.8, "eps_r": g_eps_ok.float(), "eps_r_closed_pages": g_cl, "eps_r_ratio_cert": g_rc_inf,
            },
            {
                "mode": "grouped_paged", "all_certified": True, "tol_satisfied": True, "opened_pages": 0, "total_remote_pages": 2,
                "eps_r_max": 1.0, "eps_r": g_cl, "eps_r_closed_pages": g_cl, "eps_r_ratio_cert": g_rc_inf,
            },
        ):
            ok_b, _, _ = _validate_pilot_retrieval_cert_dict(
                bad_cert, expected_mode="grouped_paged", page_open_tol=None, expected_grid_shape=(1, 1, 2), expected_device=cpu_dev
            )
            assert not ok_b, f"Expected dual-cert validator to reject tampered cert: {bad_cert}"

        # N3: Failed MasterTransportCertificate with inf values serializes cleanly under allow_nan=False!
        failed_cert_mock = tr70.MasterTransportCertificate(
            e0_embed=float("inf"),
            macro_defects=[float("inf")],
            macro_observed_errors=[0.1],
            macro_lipschitz=None,
            eps_h_unrolled=None,
            compositional_budget_verified=False,
            actual_h_err_max=float("inf"),
            actual_h_norm_err_max=float("inf"),
            eps_r_max=float("inf"),
            retrieval_all_certified=False,
            macro_retrieval_eps_r=[float("inf")],
            macro_retrieval_out_bounds=[float("inf")],
            eps_logit_max=float("inf"),
            oscillation_certs={"logit_linf_max": float("inf"), "violations": 1},
            top1_agreement=0.0,
            top1_certified_fraction=0.0,
            all_certificates_valid=False,
            total_violations=1,
            discharged_obligations=[],
            unverified_obligations=["all"],
        )
        fc_json = _certificate_to_json(failed_cert_mock)
        json.dumps(fc_json, allow_nan=False)
        assert fc_json["eps_r_max"] is None and fc_json["oscillation_certs"]["logit_linf_max"] is None

        # #666 B8 TorchDispatchMode purity + sync-count verification!
        import traceback as _tb

        class _PurityTracer(TorchDispatchMode):
            def __init__(self) -> None:
                super().__init__()
                self.nonzero_calls = 0
                self.bool_index_calls = 0
                self.svd_calls = 0
                self.qr_calls = 0
                self.scalar_sync_calls = 0
                self.pilot_scalar_sync_calls = 0

            def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
                kwargs = kwargs or {}
                name = str(func)
                if "aten.nonzero" in name:
                    self.nonzero_calls += 1
                elif "aten.index.Tensor" in name:
                    if len(args) >= 2 and isinstance(args[1], (list, tuple)):
                        for idx_t in args[1]:
                            if isinstance(idx_t, torch.Tensor) and idx_t.dtype == torch.bool:
                                self.bool_index_calls += 1
                elif "linalg_svd" in name or "aten.svd" in name:
                    self.svd_calls += 1
                elif "linalg_qr" in name or "aten.qr" in name or "geqrf" in name:
                    self.qr_calls += 1
                elif "_local_scalar_dense" in name:
                    self.scalar_sync_calls += 1
                    for fr in reversed(_tb.extract_stack(limit=16)):
                        if fr.name == "__torch_dispatch__":
                            continue
                        if "v7_0_transport" in fr.filename:
                            if fr.filename.endswith("pilot_qwen35_0p8b_v70.py"):
                                self.pilot_scalar_sync_calls += 1
                            break
                return func(*args, **kwargs)

        resumed_s, resumed_uq, resumed_lam, _ = load_student_checkpoint(ckpt_smoke, device=cpu_dev, dtype=torch.float32)
        assert resumed_uq is not None and resumed_lam is not None
        with _PurityTracer() as tr_eval:
            ev_pure = evaluate_model_vs_teacher(
                teacher_chk,
                resumed_s,
                val_b_chk[:2],
                uq=resumed_uq,
                lam_width=resumed_lam,
                attn_mode="grouped_paged",
                kl_chunk_tokens=8,
            )
        with _PurityTracer() as tr_eval_64:
            _ = evaluate_model_vs_teacher(
                teacher_chk,
                resumed_s,
                val_b_chk[:2],
                uq=resumed_uq,
                lam_width=resumed_lam,
                attn_mode="grouped_paged",
                kl_chunk_tokens=64,
            )
        assert tr_eval.nonzero_calls == 0, f"evaluate_model_vs_teacher invoked nonzero ({tr_eval.nonzero_calls})"
        assert tr_eval.bool_index_calls == 0, f"evaluate_model_vs_teacher invoked bool-mask index ({tr_eval.bool_index_calls})"
        assert tr_eval.svd_calls == 0, f"evaluate_model_vs_teacher invoked svd ({tr_eval.svd_calls})"
        assert tr_eval.qr_calls == 0, f"evaluate_model_vs_teacher invoked qr ({tr_eval.qr_calls})"
        assert tr_eval.pilot_scalar_sync_calls == 0, (
            f"B8: pilot evaluate_model_vs_teacher invoked _local_scalar_dense ({tr_eval.pilot_scalar_sync_calls}); expected 0"
        )
        assert tr_eval.scalar_sync_calls == tr_eval_64.scalar_sync_calls, (
            f"B8: token chunking introduced per-chunk scalar syncs: chunk8={tr_eval.scalar_sync_calls} vs chunk64={tr_eval_64.scalar_sync_calls}"
        )
        # B8: Verify evaluate_model_vs_teacher WITH logit_bias ALSO has 0 pilot _local_scalar_dense syncs,
        # and still raises ValueError on non-finite logit_bias!
        bias_ok = torch.linspace(-0.1, 0.1, int(resumed_s.cfg.vocab_size), dtype=torch.float32)
        with _PurityTracer() as tr_eval_bias:
            _ = evaluate_model_vs_teacher(
                teacher_chk,
                resumed_s,
                val_b_chk[:2],
                uq=resumed_uq,
                lam_width=resumed_lam,
                attn_mode="grouped_paged",
                kl_chunk_tokens=8,
                logit_scale=1.05,
                logit_bias=bias_ok,
            )
        assert tr_eval_bias.pilot_scalar_sync_calls == 0, (
            f"B8: pilot evaluate_model_vs_teacher(logit_bias=...) invoked _local_scalar_dense ({tr_eval_bias.pilot_scalar_sync_calls}); expected 0"
        )
        bias_nan = bias_ok.clone()
        bias_nan[0] = float("nan")
        bias_nan_raised = False
        try:
            evaluate_model_vs_teacher(
                teacher_chk, resumed_s, val_b_chk[:1], logit_bias=bias_nan, kl_chunk_tokens=8
            )
        except ValueError:
            bias_nan_raised = True
        assert bias_nan_raised, "B8: Expected ValueError on NaN logit_bias"

        # B8: Verify certify_transport_v70_streamed has ZERO additional scalar syncs when increasing vocab chunks 1 -> 4!
        with _PurityTracer() as tr_cert_1:
            cert_pure_1 = certify_transport_v70_streamed(
                teacher_chk,
                resumed_s,
                val_b_chk[:1],
                resumed_uq,
                resumed_lam,
                attn_mode="grouped_paged",
                vocab_row_chunk=64,
            )
        with _PurityTracer() as tr_cert_4:
            cert_pure = certify_transport_v70_streamed(
                teacher_chk,
                resumed_s,
                val_b_chk[:1],
                resumed_uq,
                resumed_lam,
                attn_mode="grouped_paged",
                vocab_row_chunk=16,
            )
        assert cert_pure_1.all_certificates_valid is True and cert_pure.all_certificates_valid is True
        assert tr_cert_4.nonzero_calls == 0, f"certify_transport_v70_streamed invoked nonzero ({tr_cert_4.nonzero_calls})"
        assert tr_cert_4.bool_index_calls == 0, f"certify_transport_v70_streamed invoked bool-mask index ({tr_cert_4.bool_index_calls})"
        assert tr_cert_4.qr_calls == 0, f"certify_transport_v70_streamed invoked qr ({tr_cert_4.qr_calls})"
        assert tr_cert_4.scalar_sync_calls == tr_cert_1.scalar_sync_calls, (
            f"B8: vocab chunking introduced per-chunk scalar syncs: 1-chunk={tr_cert_1.scalar_sync_calls} vs "
            f"4-chunk={tr_cert_4.scalar_sync_calls}"
        )
        tr_cert = tr_cert_4

        # R3-1: Resume healed checkpoint with DEFAULT Tier-1 enabled & export; verify eval_pre_tier1_with_ngram_residual
        # matches input checkpoint AND eval_with_ngram_residual matches the newly exported post-Tier-1 checkpoint!
        ckpt_r31_exp = tmp_dir / "smoke_r31_tier1_exported.pt"
        rep_r31_t1 = run_pilot(parser.parse_args([
            "--smoke",
            "--chord-v73",
            "--resume-student-ckpt",
            str(ckpt_smoke),
            "--save-student-ckpt",
            str(ckpt_r31_exp),
            "--heal-steps",
            "0",
            "--out",
            str(tmp_dir / "smoke_r31_tier1.json"),
        ]))
        assert rep_r31_t1["all_gates_passed"] is True
        atg_r31 = rep_r31_t1["zero_shot_4arm"]["s2_atg_full"]
        assert "eval_pre_tier1_with_ngram_residual" in atg_r31
        assert "eval_with_ngram_residual" in atg_r31
        pre_t1_ng_kl = float(atg_r31["eval_pre_tier1_with_ngram_residual"]["teacher_student_kl_mean"])
        post_t1_ng_kl = float(atg_r31["eval_with_ngram_residual"]["teacher_student_kl_mean"])
        assert abs(pre_t1_ng_kl - he_kl_saved) < 1.0e-5, (
            f"R3-1 pre-Tier-1 residual mismatch: {pre_t1_ng_kl:.6f} vs {he_kl_saved:.6f}"
        )
        rep_r31_reload = run_pilot(parser.parse_args([
            "--smoke",
            "--chord-v73",
            "--resume-student-ckpt",
            str(ckpt_r31_exp),
            "--no-tier1",
            "--heal-steps",
            "0",
            "--out",
            str(tmp_dir / "smoke_r31_reload.json"),
        ]))
        assert rep_r31_reload["all_gates_passed"] is True
        reloaded_post_ng_kl = float(
            rep_r31_reload["zero_shot_4arm"]["s2_atg_full"]["eval_with_ngram_residual"]["teacher_student_kl_mean"]
        )
        assert abs(post_t1_ng_kl - reloaded_post_ng_kl) < 1.0e-5, (
            f"R3-1 post-Tier-1 exported residual mismatch: reported={post_t1_ng_kl:.6f} vs reloaded={reloaded_post_ng_kl:.6f}"
        )

        # B3a/B3b/B3c + zero-mkdir prevalidation: transposed serialized weight, extra persistent buffer,
        # NaN N-gram buffer, and hidden-size-mismatched N-gram MUST fail BEFORE mkdir/mkstemp/replace!
        resumed_s_b3, uq_b3, lam_b3, _, ng_b3 = load_student_checkpoint(
            ckpt_smoke, device=cpu_dev, dtype=torch.float32, return_ngram=True
        )
        assert uq_b3 is not None and lam_b3 is not None and ng_b3 is not None
        # B3a: State-dict hook transposing an ordinary parameter
        def _bad_sd_hook(_mod: Any, state_dict: dict[str, Any], _prefix: str, _local_meta: Any) -> dict[str, Any]:
            k_tr = "macro_blocks.0.deltas.0.mixer.in_proj_qkv.weight"
            state_dict[k_tr] = state_dict[k_tr].T.contiguous()
            return state_dict

        h_b3a = resumed_s_b3.register_state_dict_post_hook(_bad_sd_hook)
        dir_b3a = tmp_dir / "must_not_create_b3a"
        b3a_raised = False
        try:
            save_student_checkpoint_atomic(dir_b3a / "bad.pt", resumed_s_b3, uq=uq_b3, lam_width=lam_b3)
        except RuntimeError:
            b3a_raised = True
        finally:
            h_b3a.remove()
        assert b3a_raised and (not dir_b3a.exists()), "B3a: transposed serialized weight must fail before mkdir"

        # B3b: Extra unexpected persistent buffer
        resumed_s_b3.macro_blocks[0].attn.mixer.register_buffer("activation_max", torch.zeros(2))
        dir_b3b = tmp_dir / "must_not_create_b3b"
        b3b_raised = False
        try:
            save_student_checkpoint_atomic(dir_b3b / "bad.pt", resumed_s_b3, uq=uq_b3, lam_width=lam_b3)
        except RuntimeError:
            b3b_raised = True
        finally:
            delattr(resumed_s_b3.macro_blocks[0].attn.mixer, "activation_max")
        assert b3b_raised and (not dir_b3b.exists()), "B3b: unexpected persistent buffer must fail before mkdir"

        # B3c: NaN N-gram table & mismatched hidden_size N-gram
        ng_b3.table.detach()[0, 0] = float("nan")
        dir_b3c_nan = tmp_dir / "must_not_create_b3c_nan"
        b3c_nan_raised = False
        try:
            save_student_checkpoint_atomic(
                dir_b3c_nan / "bad.pt", resumed_s_b3, uq=uq_b3, lam_width=lam_b3, ngram_residual=ng_b3
            )
        except RuntimeError:
            b3c_nan_raised = True
        assert b3c_nan_raised and (not dir_b3c_nan.exists()), "B3c: NaN N-gram table must fail before mkdir"
        he_b3c = _import_healing_engine()
        ng_wrong_h = he_b3c.LowRankHashedNGramResidual(
            hidden_size=int(resumed_s_b3.cfg.hidden_size) * 2, rank=4, num_buckets=16, order=3, device=cpu_dev
        )
        dir_b3c_h = tmp_dir / "must_not_create_b3c_h"
        b3c_h_raised = False
        try:
            save_student_checkpoint_atomic(
                dir_b3c_h / "bad.pt", resumed_s_b3, uq=uq_b3, lam_width=lam_b3, ngram_residual=ng_wrong_h
            )
        except RuntimeError:
            b3c_h_raised = True
        assert b3c_h_raised and (not dir_b3c_h.exists()), "B3c: mismatched N-gram hidden_size must fail before mkdir"
        del resumed_s_b3, ng_b3, ng_wrong_h

        # B9: Damaged modern chord_v73_* companion (all calibration keys removed OR entire state_dict removed)
        # MUST fail closed instead of silently resetting calibration to (1.0, 0.0)!
        comp_ok_pl = torch.load(comp_cal_ckpt, map_location="cpu", weights_only=True)
        comp_nocal_pl = dict(comp_ok_pl)
        comp_nocal_pl["model_state_dict"] = {
            k: v
            for k, v in comp_ok_pl["model_state_dict"].items()
            if not (k.endswith(".grouped_page_beta") or k.endswith(".grouped_page_bias"))
        }
        comp_nocal_p = tmp_dir / "comp_modern_nocal.pt"
        torch.save(comp_nocal_pl, comp_nocal_p)
        b9_nocal_raised = False
        try:
            load_student_checkpoint(
                leg_smoke_ckpt, device=cpu_dev, dtype=torch.float32, transport_ckpt_path=comp_nocal_p, return_ngram=True
            )
        except RuntimeError:
            b9_nocal_raised = True
        assert b9_nocal_raised, "B9: modern companion with all calibration keys removed must fail closed"

        comp_nosd_pl = {k: v for k, v in comp_ok_pl.items() if k not in ("model_state_dict", "state_dict")}
        comp_nosd_p = tmp_dir / "comp_modern_nosd.pt"
        torch.save(comp_nosd_pl, comp_nosd_p)
        b9_nosd_raised = False
        try:
            load_student_checkpoint(
                leg_smoke_ckpt, device=cpu_dev, dtype=torch.float32, transport_ckpt_path=comp_nosd_p, return_ngram=True
            )
        except RuntimeError:
            b9_nosd_raised = True
        assert b9_nosd_raised, "B9: modern companion missing model_state_dict must fail closed"

        # B2 cross-mode execution-path labels & explicit fresh smoke --secant-rank
        cert_ae = certify_transport_v70_streamed(
            teacher_chk, resumed_s, val_b_chk[:1], resumed_uq, resumed_lam, attn_mode="anchor_exact", vocab_row_chunk=64
        )
        cert_ae_j = _certificate_to_json(cert_ae)
        assert cert_ae_j["certified_eval_path"] == "anchor_exact_fp32_trace"
        assert cert_ae_j["retrieval_accum_dtype"] == "float32"
        cert_ex = certify_transport_v70_streamed(
            teacher_chk, resumed_s, val_b_chk[:1], resumed_uq, resumed_lam, attn_mode="exact", vocab_row_chunk=64
        )
        cert_ex_j = _certificate_to_json(cert_ex)
        assert cert_ex_j["certified_eval_path"] == "exact_fp32_trace"
        assert cert_ex_j["retrieval_accum_dtype"] == "float32"
        ev_ps_none = evaluate_model_vs_teacher(
            teacher_chk, resumed_s, val_b_chk[:1], attn_mode="paged_secant", kl_chunk_tokens=8
        )
        assert ev_ps_none["eval_path"] == "deployed_fast_fp32" and ev_ps_none["retrieval_accum_dtype"] == "float32"
        old_tols = [blk.attn.mixer.page_open_tol for blk in resumed_s.macro_blocks]
        try:
            for blk in resumed_s.macro_blocks:
                blk.attn.mixer.page_open_tol = 1.0
            ev_ps_tol = evaluate_model_vs_teacher(
                teacher_chk, resumed_s, val_b_chk[:1], attn_mode="paged_secant", kl_chunk_tokens=8
            )
        finally:
            for blk, ot in zip(resumed_s.macro_blocks, old_tols):
                blk.attn.mixer.page_open_tol = ot
        assert ev_ps_tol["eval_path"] == "deployed_fp64_tol" and ev_ps_tol["retrieval_accum_dtype"] == "float64"
        assert _resolve_attn_eval_path("grouped_paged", src_dtype=torch.float64, certified_attn_trace=False) == (
            "deployed_fp64",
            "float64",
        )
        _t_sr, cfg_sr, _, _, _, _ = build_smoke_planted_teacher_and_data(attn_mode="paged_secant", secant_rank=1)
        assert int(cfg_sr.secant_rank) == 1
        del _t_sr

    return {
        "self_test_passed": True,
        "wall_time_s": float(time.perf_counter() - t0),
        "qwen35_0p8b_target_configs_verified": qwen_target_cfgs,
        "smoke_grouped_paged_val_kl": float(atg1["eval"]["teacher_student_kl_mean"]),
        "smoke_grouped_paged_eps_r_max": float(gp_aud1["eps_r_max"]),
        "smoke_grouped_paged_eps_r_closed_pages_max": gp_cert1["eps_r_closed_pages_max"],
        "smoke_grouped_paged_eps_r_ratio_cert_max_finite": gp_cert1["eps_r_ratio_cert_max_finite"],
        "smoke_grouped_paged_fast_vs_cert_max_l2": float(gp_aud1["fast_vs_certified_max_l2"]),
        "smoke_grouped_paged_eps_r_fast_enclosure_max": float(gp_aud1["eps_r_fast_enclosure_max"]),
        "smoke_resumed_val_kl": float(atg2["eval"]["teacher_student_kl_mean"]),
        "smoke_resumed_ngram_kl_parity_err": float(abs(resumed_ng_kl - he_kl_saved)),
        "purity_eval_nonzero_bool_svd_qr_pilot_sync": [
            int(tr_eval.nonzero_calls),
            int(tr_eval.bool_index_calls),
            int(tr_eval.svd_calls),
            int(tr_eval.qr_calls),
            int(tr_eval.pilot_scalar_sync_calls),
        ],
        "purity_cert_nonzero_bool_qr_sync_1chk_4chk": [
            int(tr_cert.nonzero_calls),
            int(tr_cert.bool_index_calls),
            int(tr_cert.qr_calls),
            int(tr_cert_1.scalar_sync_calls),
            int(tr_cert_4.scalar_sync_calls),
        ],
        "eval_pure_val_kl": float(ev_pure["teacher_student_kl_mean"]),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if bool(getattr(args, "self_test", False)):
        st = run_grouped_paged_pilot_self_test()
        print(json.dumps(st, indent=2, allow_nan=False))
        return
    _maybe_warn_legacy_cli_preset(args)
    if bool(getattr(args, "pareto_sweep", False)):
        report = run_pareto_sweep(args)
        mk_rt = bool(report.get("megakernel_status", {}).get("megakernel_active_runtime", False))
        t_ev = report["teacher_eval"]
        dep_tag = " [LEGACY <=v7.2 DEPRECATED]" if bool(report.get("legacy_deprecated_mode", False)) else ""
        print(
            f"[PASS] Chord v7.3 Zero-Shot Pareto Sweep{dep_tag} ({report['mode']}, dev={report['device']}, "
            f"compile={report['compile_device']}/{report['compile_solver_dtype']}, "
            f"tier1={report['enable_tier1']}, mk_active={mk_rt}, {report['total_wall_time_s']:.2f}s) -> {args.out}\n"
            f"  Teacher: PPL={_fmt_ppl(t_ev['val_ppl'])} | NLL={t_ev['val_nll']:.4f} | "
            f"core_P={report['teacher']['param_counts']['core_params'] / 1e6:.2f}M | "
            f"tot_P={report['teacher']['param_counts']['total_params'] / 1e6:.2f}M | "
            f"GFLOPs/tok={report['teacher']['forward_flops']['total_gflops_per_tok']:.3f}"
        )
        for row in report["pareto_summary_table"]:
            print(
                f"  {row['name']:22s} | core={row['core_params'] / 1e6:6.2f}M ({row['core_compression_ratio']:.2f}x) | "
                f"GF/tok={row['total_gflops_per_tok']:.3f} | "
                f"pre KL={row['pre_tier1_kl']:.4f} PPL={_fmt_ppl(row['pre_tier1_ppl'])} | "
                f"T1-beta KL={row['post_tier1_beta_kl']:.4f} PPL={_fmt_ppl(row['post_tier1_beta_ppl'])} | "
                f"T1+prior KL={row['post_tier1_prior_kl']:.4f} PPL={_fmt_ppl(row['post_tier1_prior_ppl'])} | "
                f"top1={100.0 * row['post_tier1_beta_top1']:.1f}% | cert={row['all_certificates_valid']} | "
                f"t={row['compile_time_s']:.1f}+{row['tier1_wall_time_s']:.1f}s"
            )
        return

    report = run_pilot(args)

    zs = report["zero_shot_4arm"]
    mk_rt = bool(report.get("megakernel_status", {}).get("megakernel_active_runtime", False))
    atg_arm = zs["s2_atg_full"]
    t1_info = atg_arm.get("tier1_alignment", {})
    t1_line = ""
    if isinstance(t1_info, dict) and t1_info.get("enabled"):
        t1_line = (
            f"  Tier-1 Zero-Backprop ({t1_info['wall_time_s']:.2f}s, beta*={t1_info['beta_star']:.4f}, "
            f"zero_bp={t1_info['zero_backprop_verified']}): "
            f"pre KL={t1_info['val_kl_pre_tier1']:.4f} (PPL={_fmt_ppl(t1_info['val_ppl_pre_tier1'])}) -> "
            f"beta* KL={t1_info['val_kl_post_tier1_beta_only']:.4f} (PPL={_fmt_ppl(t1_info['val_ppl_post_tier1_beta_only'])}) | "
            f"beta*+prior KL={t1_info['val_kl_post_tier1_beta_plus_prior']:.4f} "
            f"(PPL={_fmt_ppl(t1_info['val_ppl_post_tier1_beta_plus_prior'])})\n"
        )
    gp_line = ""
    gp_aud = atg_arm.get("grouped_paged_audit")
    if isinstance(gp_aud, dict):
        gp_c = gp_aud.get("grouped_paged_cert") or {}
        gp_line = (
            f"  Grouped-Paged Audit (S={gp_aud['sink_tokens']}, W={gp_aud['window_size']}, "
            f"P={gp_aud['page_size']}, K={gp_aud['page_outliers']}): "
            f"valid={gp_aud['all_certificates_valid']}, opened={gp_aud['opened_pages']}/{gp_aud['total_remote_pages']}, "
            f"eps_r={gp_aud['eps_r_max']:.3e}, closed={gp_c.get('eps_r_closed_pages_max')}, "
            f"ratio_fin={gp_c.get('eps_r_ratio_cert_max_finite')}\n"
        )
    if "random_init" in zs:
        zs_line = (
            f"  Zero-Shot KL(T||S): random={zs['random_init']['eval']['teacher_student_kl_mean']:.4f} | "
            f"rand_sm={zs['random_init_scale_matched']['eval']['teacher_student_kl_mean']:.4f} | "
            f"weight_only={zs['weight_only_pca']['eval']['teacher_student_kl_mean']:.4f} | "
            f"s2_pca={zs['s2_pca']['eval']['teacher_student_kl_mean']:.4f} | "
            f"s2_atg_full={atg_arm['eval']['teacher_student_kl_mean']:.4f}\n"
        )
    else:
        zs_line = (
            f"  Resumed Student KL(T||S): s2_atg_full={atg_arm['eval']['teacher_student_kl_mean']:.4f} "
            f"(PPL={_fmt_ppl(atg_arm['eval']['val_ppl'])})\n"
        )
    dep_tag = " [LEGACY <=v7.2 DEPRECATED]" if bool(report.get("legacy_deprecated_mode", False)) else ""
    print(
        f"[PASS] Chord v7.3 Pilot{dep_tag} ({report['mode']}, dev={report['device']}, "
        f"compile={report['compile_device']}/{report['compile_solver_dtype']}, "
        f"mk_active={mk_rt}, {report['total_wall_time_s']:.2f}s) -> {args.out}\n"
        f"{zs_line}"
        f"{t1_line}"
        f"{gp_line}"
        f"  O6 Primal-Dual Diagnostic (pre-heal): {report['o6_primal_dual_diagnostic_before_healing']['diagnosis']} "
        f"(r={report['o6_primal_dual_diagnostic_before_healing']['current_residual_l2']:.4f}, "
        f"L_nl={report['o6_primal_dual_diagnostic_before_healing']['dual_lower_nl']:.4f}, "
        f"U_nl={report['o6_primal_dual_diagnostic_before_healing']['primal_upper_nl']:.4f}, "
        f"r2_fp={report['o6_primal_dual_diagnostic_before_healing']['r2_fp_enclosure']:.2e})"
    )
    if "healing_engine" in report:
        he_r = report["healing_engine"]
        oa = he_r["optimizer_audit"]
        sc_skips = int(he_r.get("scaler_overflow_skips", he_r.get("scaler_skips", 0)))
        o6_sk = int(he_r.get("o6_guard_skips", he_r.get("o6_nonfinite_skips", 0)))
        print(
            f"  KL<=0.05 Healing Engine ({he_r['committed_updates']}/{he_r['attempted_steps']} committed, "
            f"target_reached={he_r['target_val_kl_reached']}, steps_to_target={he_r['steps_to_target_kl']}): "
            f"KL {he_r['initial_eval']['teacher_student_kl_mean']:.4f} -> {he_r['final_eval']['teacher_student_kl_mean']:.4f} "
            f"(best={he_r['best_val_kl']:.4f}@step{he_r['best_val_kl_step']}, PPL={_fmt_ppl(he_r['final_eval']['val_ppl'])}) | "
            f"state={oa['bytes_per_allocated_param']:.1f} B/param (adamw_groups={oa['adamw_groups']}, "
            f"scaler_overflow_skips={sc_skips}, o6_guard_skips={o6_sk})"
        )
    if "guarded_o6_healing" in report:
        hs = report["guarded_o6_healing"]["s2_atg_full"]
        hr = report["guarded_o6_healing"]["random_init"]
        oa = hs["optimizer_audit"]
        print(
            f"  Guarded O6 Healing ({hs['committed_updates']}/{hs['attempted_steps']} committed): "
            f"s2_atg_full KL={hs['final_eval']['teacher_student_kl_mean']:.4f} (PPL={_fmt_ppl(hs['final_eval']['val_ppl'])}) vs "
            f"random_init KL={hr['final_eval']['teacher_student_kl_mean']:.4f} (PPL={_fmt_ppl(hr['final_eval']['val_ppl'])}) | "
            f"state={oa['bytes_per_allocated_param']:.1f} B/param (adamw_groups={oa['adamw_groups']}, "
            f"restart_rate={100.0 * oa['guard_restart_rate']:.2f}%, norm_max={oa['final_rmsnorm_max_abs']:.3f})"
        )
    if "ssd_ngram_tier_benchmark" in report:
        ssd = report["ssd_ngram_tier_benchmark"]
        fp = ssd["ssd_fiber_projection"]
        print(
            f"  SSD N-Gram Tier (Lean v7.1 §4): "
            f"static_opt={ssd['ssd_static_topC']['deterministic_static_subset_optimality_verified']} "
            f"(topC_miss={ssd['ssd_static_topC']['empirical_static_topC_miss_rate']:.3f} vs "
            f"LRU={ssd['ssd_static_topC']['empirical_lru_miss_rate']:.3f}) | "
            f"coalesce={ssd['ssd_page_reads']['coalescing_factor']:.2f}x (err={ssd['ssd_page_reads']['passthrough_max_abs_err']:.1e}) | "
            f"k_max={ssd['ssd_prefetch_iff']['k_max_zero_stall_pages']} pages | "
            f"FFN offload calib_mse_drop={fp['calib_mse_reduction_pct']:.1f}% (pyth_err={fp['pythagorean_global_err']:.2e})"
        )


if __name__ == "__main__":
    main()
