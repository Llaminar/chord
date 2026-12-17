# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.7 Empirical Tesla T4 & CPU Smoke Benchmark Suite (`V1`–`V6`).

Validates every Chord v6.7 architectural, geometric, and optimization contribution head-to-head
against Chord v6.6 with BOTH models running at full fused CUDA Megakernel speed on GPU, matched
shared initial weights, pre-timing untimed warmup, verified backend dispatch, fail-closed real
datasets, disjoint train/val splits with SHA-256 hashes, and atomic per-arm JSON checkpointing:

  - **Stage V1 (`O(P)` Vision Scaling & Fused CUDA Scan):**
      `ChordVisionStemV67` (`172,032` T2b params) vs `BidirectionalVisionStemV66` (`536,576` T2b params)
      across `P in {64 (32x32), 256 (64x64), 1024 (128x128), 4096 (256x256)}`: exact parameter counts,
      `estimate_forward_macs_v67(..., query_len=1)` MAC breakdown, forward+backward latency (ms),
      peak VRAM (MB), and verified fused CUDA `NormalizedBiExpScan2D` speedup vs eager scan.
  - **Stage V2 (Certified Low-Rank Page Moments & Unified 3-Tier Adaptive Visual Memory):**
      - `V2a`: `Adaptive3TierVisualMemory` on `dK = dV = 64, m = 16` pages across `zero_order`,
        `first_order_full` (`4,096` scalars), `first_order_rank8` (`1,024` scalars), and
        `first_order_rank4` (`512` scalars) vs raw `2,048` scalars, `eps in (0.5, 0.25, 0.1, 0.05, 0.0)`.
      - `V2b`: Live `SemanticEvidenceHeadV67.evaluate_3tier_and_lowrank` on `ChordV67` (`64x64, m=16`).
      - `V2c`: Independent coarse `k_v8 != kbar_v7` cross-tier evaluation (`delta_c > 0`, genuine
        Tier 0 -> Tier 1 V8 -> Tier 2 V7 adaptive refinement against common exact V7 target).
      - `V2d`: Lazy `build_index` + `query` latency benchmark with offline dense-oracle certification.
  - **Stage V3 (Swapped-Chart T2b Head-to-Head, 1,600 steps full / 12 steps smoke):**
      Identical T2b episodes & bit-identical shared initial weights comparing:
        1. `ChordV67_ATG_O6_Unguarded` (`1,364,556` params, `5,458,224 B` O6, `rms_floor=0, guard_gamma=0`,
           Lean Part V.4 `norm_box_bound=4.0`)
        2. `ChordV67_ATG_O6_Guarded` (positive `rms_floor=1e-4, guard_gamma=0.1` exercising Lean
           `atgGuardedGroupStep` with guard checks, restarts, and throughput overhead telemetry)
        3. `ChordV67_ATG_O6_GAT_Guarded` (+ Workstream A1 `compute_compactness_loss` weight `0.05`,
           `rms_floor=1e-4, guard_gamma=0.1`, `return_stats=False` in training for zero per-step GPU->CPU sync)
        4. `ChordV66_Polar` (`1,729,100` params, matched `polar_lr_scale=1.0`, Megakernel V4.1)
      plus ceteris paribus Guarded GAT vs Guarded No-GAT `evaluate_3tier_and_lowrank` & page-radius audit.
  - **Stage V4 (Real HF `uoft-cs/cifar10` 2x2 Mosaic T2c, 1,200 steps full / 12 steps smoke):**
      `ChordV67_ATG_O6_Unguarded` vs `ChordV66_Polar` on real CIFAR-10 2x2 mosaics (fail-closed in
      real runs; synthetic offline fallback restricted to `--smoke` or `--allow-synthetic-fallback`).
  - **Stage V5 (TinyStories T3 1,500 steps + MQAR Recall Sanity, full / 12 steps smoke):**
      `ChordV67_ATG_O6_Unguarded` (`rms_floor=0.0`) vs `ChordV66_Polar` (bit-identical initial weights,
      matched `polar_lr_scale=1.0`) on official TinyStories `train`/`validation` whole-document
      deduplicated byte splits + collision-free disjoint-filler MQAR.
  - **Stage V6 (Part V Width-Scaled NS & §VI.4 Secant Exponential Page Moments):**
      - `V6a`: Analytical + eager synthetic-grad NS scaling (`dense` vs `clos3` semantic head, `d=256..2048`).
      - `V6b`: Part V T2b ablation (`DenseSem_Cadence1`, `Clos3Sem_Cadence1`, fast SM 7.5
        `DenseSem_BlockPolar` with `rect_block_size=64, block_polar_method="ns"`, `Clos3Sem_Cadence4`).
      - `V6c`: §VI.4 Secant vs Tangent Exponential Page Moments (+ Remote-Tail Omission).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import weakref
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

V67_DIR = Path(__file__).resolve().parent
REPO_ROOT = V67_DIR.parents[1]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V64_DIR = REPO_ROOT / "benchmarks" / "v6_4_colab"
V65_DIR = REPO_ROOT / "benchmarks" / "v6_5_colab"
V66_DIR = REPO_ROOT / "benchmarks" / "v6_6_colab"
for _d in (V61_DIR, V64_DIR, V65_DIR, V66_DIR, V67_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v66 as v66  # noqa: E402
import models_chord_v67 as v67  # noqa: E402
import optim_chord_v66 as opt66  # noqa: E402
import optim_chord_v67 as opt67  # noqa: E402
import vision_chord_v67 as vis67  # noqa: E402

ALL_STAGES = ("V1", "V2", "V3", "V4", "V5", "V6")
STAGE_CODE_TO_KEY = {
    "V1": "V1_vision_scaling",
    "V2": "V2_lowrank_3tier_memory",
    "V3": "V3_swapped_chart_t2b",
    "V4": "V4_cifar10_mosaic_t2c",
    "V5": "V5_tinystories_and_mqar",
    "V6": "V6_part5_and_secant_moments",
}
SCHEMA_VERSION = 4
_RESUME_IDENTITY_KEYS = (
    "schema_version",
    "device",
    "gpu_name",
    "torch_version",
    "cuda_version",
    "seed",
    "use_megakernel",
    "smoke",
    "allow_synthetic_fallback",
)


# ---------------------------------------------------------------------------
# Utilities: determinism, AMP, H2D, timing, VRAM, megakernels, accounting
# ---------------------------------------------------------------------------

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_mem(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    return 0.0


def to_device_async(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Use pinned host memory + non_blocking DMA transfer when moving CPU batches to CUDA."""
    if device.type == "cuda" and t.device.type == "cpu":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def amp_autocast(device: torch.device, enabled: bool):
    """Warning-free AMP autocast context (avoids CUDA-unavailable UserWarning under -Werror)."""
    if enabled and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    return contextlib.nullcontext()


def make_grad_scaler(device: torch.device, enabled: bool) -> torch.amp.GradScaler | None:
    if enabled and device.type == "cuda":
        return torch.amp.GradScaler("cuda", enabled=True)
    return None


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Nonstandard JSON constant {val!r} is forbidden in evidence files")


def _parse_finite_float(val: str) -> float:
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Nonfinite JSON float {val!r} is forbidden in evidence files")
    return x


def _assert_all_json_numbers_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Nonfinite JSON float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_json_numbers_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_json_numbers_finite(item, f"{path}[{idx}]")


def _canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_json_strict(path: Path) -> dict[str, Any]:
    """Strict RFC-8259 JSON read rejecting malformed files, NaN/Infinity literals, AND overflowed floats (`1e999`)."""
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw, parse_constant=_reject_json_constant, parse_float=_parse_finite_float)
    if not isinstance(data, dict):
        raise RuntimeError(f"Checkpoint {path} root must be a JSON object")
    _assert_all_json_numbers_finite(data)
    return data


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Strict RFC-8259 atomic JSON write (`allow_nan=False` rejects NaN/Inf before touching disk)."""
    payload = json.dumps(data, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(payload)
    os.replace(tmp, path)


def tensor_sha256(t: torch.Tensor) -> str:
    """Return full 64-hex SHA-256 digest of a tensor's contiguous raw bytes."""
    arr = t.detach().cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _bytes_set_sha256(items: set[bytes]) -> str:
    """Deterministic full 64-hex SHA-256 digest of a set of episode/grid byte payloads."""
    h = hashlib.sha256()
    for b in sorted(items):
        h.update(len(b).to_bytes(4, "little"))
        h.update(b)
    return h.hexdigest()


def _safe_diff_l2_f64(out_t: torch.Tensor, exact_t: torch.Tensor) -> float:
    """Overflow/underflow-safe FP64 L2 discrepancy propagating NaN/Inf cleanly (closes #7)."""
    a = out_t.detach().double().reshape(-1)
    b = exact_t.detach().double().reshape(-1)
    if (not bool(torch.isfinite(a).all().item())) or (not bool(torch.isfinite(b).all().item())):
        return float("nan")
    diff = a - b
    if not bool(torch.isfinite(diff).all().item()):
        return float("inf")
    safe_fn = getattr(vis67, "_safe_vec_norm_f64", None)
    if callable(safe_fn):
        val = float(safe_fn(diff.unsqueeze(0)).item())
        return val
    # Fallback exact max-prescaled FP64 L2 norm
    max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
    if not math.isfinite(max_abs):
        return max_abs
    if max_abs == 0.0:
        return 0.0
    scaled = diff / max_abs
    return float(max_abs * math.sqrt(float(scaled.square().sum().item())))


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def set_scheduled_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    if isinstance(optimizer, opt67.ChordATGOptim):
        opt67.update_atg_scheduled_lr_and_wd(optimizer, lr)
    elif isinstance(optimizer, opt66.ChordClosPolarOptim):
        opt66.update_scheduled_lr_and_wd(optimizer, lr)
    else:
        for g in optimizer.param_groups:
            g["lr"] = float(lr)


def copy_shared_initial_weights(src_model: nn.Module, dst_model: nn.Module) -> dict[str, int]:
    """Copy bit-identical initial tensors for every shared `(name, shape)` parameter across compared arms."""
    src_params = dict(src_model.named_parameters())
    copied_tensors = 0
    copied_params = 0
    unshared_params = 0
    seen_dst_ids: set[int] = set()
    with torch.no_grad():
        for name, p_dst in dst_model.named_parameters():
            if id(p_dst) in seen_dst_ids:
                continue
            seen_dst_ids.add(id(p_dst))
            p_src = src_params.get(name)
            if p_src is not None and tuple(p_src.shape) == tuple(p_dst.shape):
                p_dst.copy_(p_src.to(device=p_dst.device, dtype=p_dst.dtype))
                copied_tensors += 1
                copied_params += int(p_dst.numel())
            else:
                unshared_params += int(p_dst.numel())
    # Preserve tied embedding/head identity if tied
    if (
        getattr(dst_model, "emb", None) is not None
        and getattr(dst_model, "head", None) is not None
        and getattr(dst_model, "tie_embeddings", False)
    ):
        assert dst_model.head.weight is dst_model.emb.weight, "Tied embedding/head broken after weight copy!"
    return {
        "shared_tensors_copied": copied_tensors,
        "shared_params_copied": copied_params,
        "unshared_params_in_arm": unshared_params,
    }


def call_estimate_macs_v67(
    model: nn.Module,
    *,
    seq_len: int,
    img_hw: tuple[int, int] | None,
    query_len: int | None = None,
) -> dict[str, Any]:
    """Call `estimate_forward_macs_v67` with exact `query_len` (`1` for `positions=-1`, `seq_len` for dense LM)."""
    return v67.estimate_forward_macs_v67(model, seq_len=seq_len, img_hw=img_hw, query_len=query_len)


def _unwrap_backend_dispatch_counter(optimizer: torch.optim.Optimizer | None) -> None:
    """Restore exact pre-wrapper backend functions so megakernel disable matches identity cleanly."""
    if optimizer is None:
        return
    saved = optimizer.__dict__.pop("_bench_dispatch_orig_backends", None)
    if not isinstance(saved, dict):
        return
    for attr_name, (wrapped_fn, orig_fn) in saved.items():
        if getattr(optimizer, attr_name, None) is wrapped_fn:
            setattr(optimizer, attr_name, orig_fn)


def _wrap_backend_dispatch_counter(
    optimizer: torch.optim.Optimizer,
    attr_map: dict[str, str],
) -> dict[str, int]:
    """Attach lightweight call counters to fused CUDA optimizer backends to verify actual dispatch."""
    _unwrap_backend_dispatch_counter(optimizer)
    dispatch: dict[str, int] = {label: 0 for label in attr_map.values()}
    saved: dict[str, tuple[Any, Any]] = {}
    for attr_name, label in attr_map.items():
        fn = getattr(optimizer, attr_name, None)
        if fn is None:
            continue

        def _make_wrapper(orig_fn, key: str):
            def _wrapped(*args, **kwargs):
                dispatch[key] += 1
                return orig_fn(*args, **kwargs)
            return _wrapped

        wrapped = _make_wrapper(fn, label)
        saved[attr_name] = (wrapped, fn)
        setattr(optimizer, attr_name, wrapped)
    if saved:
        optimizer.__dict__["_bench_dispatch_orig_backends"] = saved
    return dispatch


def enable_megakernel(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    *,
    use_mk: bool,
    device: torch.device,
    fast_train: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Transactionally attach & verify the matching fused CUDA megakernel for `ChordV67` or `ChordV66`.

    Precompiles strict CUDA scan extensions before mutating modules and rolls back all patches
    automatically if any post-attachment verification raises.
    """
    if (not use_mk) or device.type != "cuda":
        return False, {}
    if isinstance(model, v67.ChordV67) or isinstance(model, vis67.ChordVisionStemV67):
        import cuda_chord_v67_megakernel as mk67
        opt_arg = optimizer if isinstance(optimizer, opt67.ChordATGOptim) else None
        has_vision = (getattr(model, "vision_stem", None) is not None) or isinstance(model, vis67.ChordVisionStemV67)
        if has_vision:
            # Precompile & verify strict CUDA scan extension BEFORE mutating model/optimizer!
            vis67._get_biexp_cuda_ext(strict=True)
        attached = False
        try:
            counts = mk67.enable_chord_v67_megakernel(model, optimizer=opt_arg, fast_train=fast_train)
            attached = True
            if opt_arg is not None and not bool(counts.get("atg_optim_fused", False)):
                raise RuntimeError(f"Requested Megakernel v6.7 ATG optimizer fusion did not attach: {counts}")
            if has_vision:
                if int(counts.get("vision_cuda_scans", 0)) <= 0:
                    raise RuntimeError(f"Requested Megakernel v6.7 vision CUDA scans did not attach: {counts}")
                vis67._get_biexp_cuda_ext(strict=True)
            if opt_arg is not None:
                disp_counts = _wrap_backend_dispatch_counter(
                    opt_arg,
                    {
                        "_clos3_backend_fn": "atg_clos3_cuda_calls",
                        "_rowwise_backend_fn": "atg_rowwise_cuda_calls",
                        "_softsign_backend_fn": "atg_softsign_cuda_calls",
                        "_frob_active_backend_fn": "atg_frob_active_cuda_calls",
                        "_commit_step_backend_fn": "atg_commit_step_cuda_calls",
                    },
                )
                disp_counts["atg_batched_cuda_steps"] = 0
                disp_counts["atg_hybrid_batched_cuda_steps"] = 0
                disp_counts["atg_batched_cuda_launches"] = 0
                counts["backend_dispatch_counts"] = disp_counts
            return True, counts
        except Exception:
            if opt_arg is not None:
                _unwrap_backend_dispatch_counter(opt_arg)
            if attached:
                try:
                    mk67.disable_chord_v67_megakernel(model, optimizer=opt_arg)
                except Exception:
                    pass
            raise
    if isinstance(model, v66.ChordV66) or isinstance(model, v66.BidirectionalVisionStemV66):
        import cuda_chord_v66_megakernel_v4 as mk4
        opt_arg = optimizer if isinstance(optimizer, opt66.ChordClosPolarOptim) else None
        attached = False
        try:
            counts = mk4.enable_chord_v66_megakernel(model, optimizer=opt_arg, fast_train=fast_train)
            attached = True
            if opt_arg is not None and int(counts.get("polar_optim_v4", 0)) <= 0:
                raise RuntimeError(f"Requested Megakernel V4.1 Polar optimizer fusion did not attach: {counts}")
            if opt_arg is not None:
                counts["backend_dispatch_counts"] = _wrap_backend_dispatch_counter(
                    opt_arg,
                    {"_polar_backend_fn": "polar_v4_cuda_calls"},
                )
            return True, counts
        except Exception:
            if opt_arg is not None:
                _unwrap_backend_dispatch_counter(opt_arg)
            if attached:
                try:
                    mk4.disable_chord_v66_megakernel(model, optimizer=opt_arg)
                except Exception:
                    pass
            raise
    return False, {}


def disable_megakernel(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    mk_active: bool,
) -> None:
    if not mk_active:
        return
    _unwrap_backend_dispatch_counter(optimizer)
    if isinstance(model, v67.ChordV67) or isinstance(model, vis67.ChordVisionStemV67):
        import cuda_chord_v67_megakernel as mk67
        opt_arg = optimizer if isinstance(optimizer, opt67.ChordATGOptim) else None
        mk67.disable_chord_v67_megakernel(model, optimizer=opt_arg)
    elif isinstance(model, v66.ChordV66) or isinstance(model, v66.BidirectionalVisionStemV66):
        import cuda_chord_v66_megakernel_v4 as mk4
        opt_arg = optimizer if isinstance(optimizer, opt66.ChordClosPolarOptim) else None
        mk4.disable_chord_v66_megakernel(model, optimizer=opt_arg)


def warmup_cuda_arm(
    build_fn: Callable[[], tuple[nn.Module, torch.optim.Optimizer]],
    one_step_fn: Callable[[nn.Module, torch.optim.Optimizer, torch.amp.GradScaler | None], None],
    *,
    device: torch.device,
    use_mk: bool,
    use_amp: bool,
    warmup_steps: int = 2,
) -> None:
    """Precompile lazy CUDA extensions & warm cuBLAS/cuDNN caches on a throwaway instance BEFORE timing."""
    if device.type != "cuda" or warmup_steps <= 0:
        return

    def _run_throwaway() -> tuple[weakref.ref[nn.Module], weakref.ref[torch.optim.Optimizer]]:
        tmp_model, tmp_opt = build_fn()
        m_ref = weakref.ref(tmp_model)
        o_ref = weakref.ref(tmp_opt)
        mk_on = False
        try:
            mk_on, _ = enable_megakernel(tmp_model, tmp_opt, use_mk=use_mk, device=device, fast_train=True)
            tmp_scaler = make_grad_scaler(device, use_amp)
            for _ in range(warmup_steps):
                one_step_fn(tmp_model, tmp_opt, tmp_scaler)
            sync_device(device)
        finally:
            disable_megakernel(tmp_model, tmp_opt, mk_on)
        return m_ref, o_ref

    m_ref, o_ref = _run_throwaway()
    reset_peak_mem(device)
    assert o_ref() is None, "Warmup throwaway optimizer leaked past cleanup!"
    assert m_ref() is None, "Warmup throwaway model leaked past cleanup!"


def count_model_params(model: nn.Module, *, multimodal: bool = True) -> dict[str, int]:
    """Separate total capacity, structurally connected active params, and module breakdown."""
    total = sum(p.numel() for p in model.parameters())
    vis_p = sum(p.numel() for p in model.vision_stem.parameters()) if getattr(model, "vision_stem", None) is not None else 0
    sem_p = sum(p.numel() for p in model.semantic_head.parameters()) if getattr(model, "semantic_head", None) is not None else 0
    inactive = 0
    if not multimodal:
        inactive += vis_p
        sh = getattr(model, "semantic_head", None)
        if sh is not None:
            for attr in ("wk_fine", "wv_fine", "fine_pos_proj"):
                sub = getattr(sh, attr, None)
                if isinstance(sub, nn.Module):
                    inactive += sum(p.numel() for p in sub.parameters())
    return {
        "total_params": int(total),
        "structurally_active_params": int(total - inactive),
        "structurally_inactive_params": int(inactive),
        "vision_stem_params": int(vis_p),
        "semantic_head_params": int(sem_p),
        "backbone_params": int(total - vis_p - sem_p),
    }


def count_final_step_grad_activity(model: nn.Module) -> dict[str, int]:
    """Distinguish gradient-connected tensors from numerically nonzero gradient entries on final step."""
    grad_connected = 0
    nonzero_grad_entries = 0
    missing_grad_params = 0
    with torch.no_grad():
        for p in model.parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                missing_grad_params += int(p.numel())
            else:
                grad_connected += int(p.numel())
                nonzero_grad_entries += int((p.grad != 0).sum().item())
    return {
        "grad_connected_params": grad_connected,
        "nonzero_grad_entries": nonzero_grad_entries,
        "missing_grad_params": missing_grad_params,
    }


class _StepCallCounter:
    """Count exact `optimizer.step()` entries & batched SM 7.5 dispatches without syncs or ref cycles."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        dispatch_counts: dict[str, int] | None = None,
    ):
        self._optimizer: torch.optim.Optimizer | None = optimizer
        self._dispatch_counts: dict[str, int] | None = dispatch_counts
        self.calls: int = 0
        self._had_instance_step: bool = False
        self._orig_instance_step: Any = None
        self._installed_wrapper: Any = None

    def __enter__(self) -> "_StepCallCounter":
        opt = self._optimizer
        if opt is None:
            raise RuntimeError("_StepCallCounter cannot be re-entered after exit")
        self._had_instance_step = "step" in opt.__dict__
        self._orig_instance_step = opt.__dict__.get("step", None)
        base_step = opt.step
        counter = self

        def _counted_step(*args, **kwargs):
            dc = counter._dispatch_counts
            opt_live = counter._optimizer
            prev_tel = getattr(opt_live, "_last_step_telemetry", None) if (dc is not None and opt_live is not None) else None
            counter.calls += 1
            out = base_step(*args, **kwargs)
            if dc is not None and opt_live is not None:
                cur_tel = getattr(opt_live, "_last_step_telemetry", None)
                if cur_tel is not prev_tel and isinstance(cur_tel, dict):
                    n_launch = int(cur_tel.get("cuda_launches", 0))
                    if n_launch > 0:
                        backend = str(cur_tel.get("backend", ""))
                        if backend == "cuda_batched":
                            dc["atg_batched_cuda_steps"] = dc.get("atg_batched_cuda_steps", 0) + 1
                        elif backend == "cuda_hybrid_batched":
                            dc["atg_hybrid_batched_cuda_steps"] = dc.get("atg_hybrid_batched_cuda_steps", 0) + 1
                        dc["atg_batched_cuda_launches"] = dc.get("atg_batched_cuda_launches", 0) + n_launch
            return out

        self._installed_wrapper = _counted_step
        opt.__dict__["step"] = _counted_step
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        opt = self._optimizer
        if opt is not None and opt.__dict__.get("step") is self._installed_wrapper:
            if self._had_instance_step:
                opt.__dict__["step"] = self._orig_instance_step
            else:
                opt.__dict__.pop("step", None)
        self._optimizer = None
        self._dispatch_counts = None
        self._orig_instance_step = None
        self._installed_wrapper = None


def collect_step_accounting(
    optimizer: torch.optim.Optimizer,
    attempted_steps: int,
    optimizer_step_calls: int,
) -> dict[str, Any]:
    """Independently report AMP skips, optimizer nonfinite rejections, and committed updates."""
    # Read `nonfinite_skips` FIRST to flush any deferred fast-CUDA transactional step counters
    opt_nf_skips = int(getattr(optimizer, "nonfinite_skips", 0))
    step_vals: list[int] = []
    for st in optimizer.state.values():
        if "step" in st:
            sv = st["step"]
            step_vals.append(int(sv.item()) if isinstance(sv, torch.Tensor) else int(sv))
    committed_min = min(step_vals) if step_vals else 0
    committed_max = max(step_vals) if step_vals else 0
    amp_skips = int(attempted_steps - optimizer_step_calls)
    return {
        "attempted_steps": int(attempted_steps),
        "optimizer_step_calls": int(optimizer_step_calls),
        "amp_skipped_steps": amp_skips,
        "optimizer_nonfinite_skips": opt_nf_skips,
        "optimizer_committed_steps": int(committed_min),
        "optimizer_committed_steps_min": int(committed_min),
        "optimizer_committed_steps_max": int(committed_max),
        "optimizer_partial_step_mismatch": bool(committed_min != committed_max),
    }


def collect_effective_group_lrs(optimizer: torch.optim.Optimizer, base_lr: float) -> list[dict[str, Any]]:
    """Transparently publish every parameter group's effective LR, WD, and geometric scale multipliers."""
    out: list[dict[str, Any]] = []
    for g in optimizer.param_groups:
        n_p = sum(int(p.numel()) for p in g["params"])
        entry: dict[str, Any] = {
            "kind": str(g.get("kind", "default")),
            "num_params": n_p,
            "base_lr": float(base_lr),
            "lr_mult": float(g.get("lr_mult", 1.0)),
            "effective_initial_lr": round(float(base_lr) * float(g.get("lr_mult", 1.0)), 8),
            "weight_decay": round(float(g.get("weight_decay", 0.0)), 8),
            "monarch_factors": int(g.get("monarch_factors", 1)),
        }
        if isinstance(optimizer, opt67.ChordATGOptim):
            entry.update({
                "polar_lr_scale": float(g.get("polar_lr_scale", 1.0)),
                "rect_lr_scale": float(g.get("rect_lr_scale", 4.0)),
                "emb_lr_scale": float(g.get("emb_lr_scale", 2.0)),
                "head_logit_scale": float(g.get("head_logit_scale", 256.0)),
                "dw_lr_scale": float(g.get("dw_lr_scale", 4.0)),
                "scalar_lr_scale": float(g.get("scalar_lr_scale", 1.0)),
                "rms_floor": float(g.get("rms_floor", 0.0)),
                "guard_gamma": float(g.get("guard_gamma", 0.0)),
                "box_bounds": list(g["box_bounds"]) if g.get("box_bounds") is not None else None,
                "rect_block_size": int(g["rect_block_size"]) if g.get("rect_block_size") is not None else None,
                "ns_cadence": int(g.get("ns_cadence", 1)),
                "block_polar_method": str(g.get("block_polar_method", "svd")),
            })
        elif isinstance(optimizer, opt66.ChordClosPolarOptim):
            entry.update({
                "uses_polar": bool(optimizer._group_uses_polar(g)),
                "polar_lr_scale": float(g.get("polar_lr_scale", 1.0)),
                "polar_rms_floor": float(g.get("polar_rms_floor", 0.0)),
            })
        out.append(entry)
    return out


def collect_optimizer_state_stats(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """Uniform exact persistent FP32 state-byte accounting across `ChordATGOptim` & `ChordClosPolarOptim`."""
    if isinstance(optimizer, opt67.ChordATGOptim):
        st = optimizer.persistent_state_bytes()
        tot_b = int(st["total_persistent_bytes"])
        extra_ctr_bytes = int(st.get("telemetry_counter_bytes", 0))
        g_checks = int(st["guard_checks"])
        g_restarts = int(st["guard_restarts"])
        return {
            "optimizer_type": f"ChordATGOptim_{st['mode']}",
            "adamw_groups": int(st["adamw_groups"]),
            "total_params": int(st["total_params"]),
            "allocated_params": int(st["allocated_params"]),
            "total_persistent_bytes": tot_b,
            "telemetry_counter_bytes": extra_ctr_bytes,
            "adamw_equiv_bytes": int(st["adamw_equiv_bytes"]),
            "bytes_per_allocated_param": round(float(st["bytes_per_allocated_param"]), 4),
            "savings_vs_adamw_pct": round(float(st["savings_vs_adamw_pct"]), 4),
            "opt_state_kb": round(tot_b / 1024.0, 2),
            "opt_state_mb": round(tot_b / (1024.0 * 1024.0), 4),
            "guard_checks": g_checks,
            "guard_restarts": g_restarts,
            "guard_restart_rate": round(g_restarts / g_checks, 6) if g_checks > 0 else 0.0,
            "nonfinite_skips": int(st.get("nonfinite_skips", 0)),
        }
    if isinstance(optimizer, opt66.ChordClosPolarOptim):
        st = optimizer.persistent_state_bytes()
        tot_b = int(st["total_persistent_bytes"])
        total_p = sum(p.numel() for g in optimizer.param_groups for p in g["params"])
        alloc_p = sum(
            p.numel()
            for g in optimizer.param_groups
            for p in g["params"]
            if any(isinstance(v, torch.Tensor) for v in optimizer.state.get(p, {}).values())
        )
        adamw_groups = sum(1 for g in optimizer.param_groups if not optimizer._group_uses_polar(g))
        adamw_alloc_equiv = 8 * alloc_p
        savings = 100.0 * (1.0 - tot_b / adamw_alloc_equiv) if adamw_alloc_equiv > 0 else 0.0
        return {
            "optimizer_type": "ChordClosPolarOptim_v66",
            "adamw_groups": int(adamw_groups),
            "total_params": int(total_p),
            "allocated_params": int(alloc_p),
            "total_persistent_bytes": tot_b,
            "telemetry_counter_bytes": 0,
            "adamw_equiv_bytes": int(8 * total_p),
            "bytes_per_allocated_param": round(tot_b / alloc_p, 4) if alloc_p > 0 else 0.0,
            "savings_vs_adamw_pct": round(savings, 4),
            "opt_state_kb": round(tot_b / 1024.0, 2),
            "opt_state_mb": round(tot_b / (1024.0 * 1024.0), 4),
            "leg_state_bytes": int(st["leg_state_bytes"]),
            "non_leg_adamw_bytes": int(st["non_leg_adamw_bytes"]),
        }
    tot_b = 0
    for st in optimizer.state.values():
        for v in st.values():
            if isinstance(v, torch.Tensor):
                tot_b += v.numel() * v.element_size()
    return {
        "optimizer_type": type(optimizer).__name__,
        "total_persistent_bytes": int(tot_b),
        "opt_state_kb": round(tot_b / 1024.0, 2),
        "opt_state_mb": round(tot_b / (1024.0 * 1024.0), 4),
    }


def rail_norm_max_abs(model: nn.Module) -> float | None:
    """Return exact unrounded max |rail_norm.weight| in FP64 (zero rounding slack for cap checks)."""
    vs = getattr(model, "vision_stem", None)
    if vs is None or getattr(vs, "rail_norm", None) is None:
        return None
    return float(vs.rail_norm.weight.detach().double().abs().max().item())


def non_rail_norm_gain_max_abs(model: nn.Module) -> float | None:
    """Return exact unrounded max |gain| across all non-rail RMSNorm/PerHeadRMSNorm layers (Lean Part V.4)."""
    vs = getattr(model, "vision_stem", None)
    rail_mod = getattr(vs, "rail_norm", None) if vs is not None else None
    norm_types: tuple[type, ...] = (opt67.md.RMSNorm, opt67.v63.PerHeadRMSNorm)
    if hasattr(nn, "RMSNorm"):
        norm_types = norm_types + (nn.RMSNorm,)
    max_val: float | None = None
    for mod in model.modules():
        if mod is rail_mod or (not isinstance(mod, norm_types)):
            continue
        w = getattr(mod, "weight", None)
        if isinstance(w, torch.Tensor) and w.numel() > 0:
            v = float(w.detach().double().abs().max().item())
            max_val = v if (max_val is None or v > max_val) else max_val
    return max_val


def check_all_finite(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *scalar_losses: float | None,
    all_train_losses_finite: bool = True,
) -> dict[str, bool]:
    """Verify finiteness across ALL model params, ALL optimizer state tensors, EVERY train step loss, and eval losses."""
    with torch.no_grad():
        params_ok = all(bool(torch.isfinite(p).all().item()) for p in model.parameters())
        opt_ok = True
        for st in optimizer.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor) and (v.is_floating_point() or v.is_complex()):
                    if not bool(torch.isfinite(v).all().item()):
                        opt_ok = False
                        break
            if not opt_ok:
                break
    eval_losses_ok = all(math.isfinite(float(x)) for x in scalar_losses if x is not None)
    losses_ok = bool(all_train_losses_finite and eval_losses_ok)
    return {
        "params_finite": params_ok,
        "optim_state_finite": opt_ok,
        "all_train_losses_finite": bool(all_train_losses_finite),
        "eval_losses_finite": eval_losses_ok,
        "losses_finite": losses_ok,
        "all_finite": bool(params_ok and opt_ok and losses_ok),
    }


def compute_evidence_metrics_batch(
    aux: dict[str, Any] | None,
    gt_patch_mask: torch.Tensor,  # [B, n_fine] bool
    ok_pred: torch.Tensor,        # [B] bool
) -> dict[str, Any] | None:
    """Compute transparent best-head, mean-head, per-head, and full-visible-memory evidence metrics.

    Uses the FULL visible memory distribution `aux["weights"][:, :, 0, :]` (`[B, K, M_total]` over
    `[fine_patches | rail_tokens]`, normalized with null mass), so rail-mass dominance is never hidden!
    """
    if aux is None or "weights" not in aux or int(aux.get("n_fine", 0)) <= 0:
        return None
    n_f = int(aux["n_fine"])
    w_full = aux["weights"][:, :, 0, :].float()  # [B, K, M_total]
    b, k_heads, m_tot = w_full.shape
    w_fine = w_full[:, :, :n_f]                  # [B, K, n_fine]

    # Full-memory top-1 landing inside GT fine patch mask: index must be < n_f AND masked True
    top_idx_full = w_full.argmax(dim=-1)         # [B, K]
    in_fine = top_idx_full < n_f                 # [B, K]
    safe_idx = top_idx_full.clamp_max(n_f - 1)
    hit_per_head = in_fine & gt_patch_mask.gather(1, safe_idx)  # [B, K]
    best_head_hit = hit_per_head.any(dim=-1)     # [B]

    cmask = gt_patch_mask.float().unsqueeze(1)   # [B, 1, n_fine]
    gt_mass_per_head = (w_fine * cmask).sum(dim=-1)  # [B, K]
    best_head_mass = gt_mass_per_head.max(dim=-1).values  # [B]
    mean_head_mass = gt_mass_per_head.mean(dim=-1)        # [B]
    fine_mass_frac = w_fine.sum(dim=-1).mean(dim=-1)      # [B]

    return {
        "n_samples": b,
        "k_heads": k_heads,
        "best_head_hits": int(best_head_hit.sum().item()),
        "best_head_hit_corr": int((best_head_hit & ok_pred).sum().item()),
        "best_head_mass_sum": float(best_head_mass.sum().item()),
        "mean_head_hits_sum": float(hit_per_head.float().mean(dim=-1).sum().item()),
        "mean_head_mass_sum": float(mean_head_mass.sum().item()),
        "per_head_hits": [int(hit_per_head[:, h].sum().item()) for h in range(k_heads)],
        "fine_mass_frac_sum": float(fine_mass_frac.sum().item()),
    }


def aggregate_evidence_metrics(accum: list[dict[str, Any]], label_region: str) -> dict[str, Any]:
    if not accum:
        return {}
    tot = sum(x["n_samples"] for x in accum)
    k_heads = accum[0]["k_heads"]
    best_hits = sum(x["best_head_hits"] for x in accum)
    best_hit_corr = sum(x["best_head_hit_corr"] for x in accum)
    per_head_hits = [sum(x["per_head_hits"][h] for x in accum) for h in range(k_heads)]
    return {
        "evidence_best_head_recall_top1": round(best_hits / max(1, tot), 4),
        "evidence_best_head_cond_acc_given_hit": round(best_hit_corr / max(1, best_hits), 4) if best_hits > 0 else 0.0,
        f"evidence_best_head_gt_{label_region}_mass": round(sum(x["best_head_mass_sum"] for x in accum) / max(1, tot), 4),
        "evidence_mean_head_recall_top1": round(sum(x["mean_head_hits_sum"] for x in accum) / max(1, tot), 4),
        f"evidence_mean_head_gt_{label_region}_mass": round(sum(x["mean_head_mass_sum"] for x in accum) / max(1, tot), 4),
        "evidence_per_head_recall_top1": [round(h / max(1, tot), 4) for h in per_head_hits],
        "evidence_mean_fine_mass_fraction": round(sum(x["fine_mass_frac_sum"] for x in accum) / max(1, tot), 4),
    }


# ---------------------------------------------------------------------------
# Task Generators & Dataset Loaders (fail-closed, zero leakage, async H2D)
# ---------------------------------------------------------------------------

def _make_chart_palette() -> torch.Tensor:
    return torch.tensor([
        [1.0, -1.0, -1.0],   # 0: red
        [-1.0, 1.0, -1.0],   # 1: green
        [-1.0, -1.0, 1.0],   # 2: blue
        [1.0, 1.0, -1.0],    # 3: yellow
        [1.0, -1.0, 1.0],    # 4: magenta
        [-1.0, 1.0, 1.0],    # 5: cyan
        [1.0, 0.2, -0.8],    # 6: orange
        [0.9, 0.9, 0.9],     # 7: white
    ], dtype=torch.float32)


def sample_swapped_chart_batch(
    batch_size: int,
    grid_n: int,
    cell_px: int,
    device: torch.device,
    rng: torch.Generator,
    *,
    include_eval_fields: bool = False,
    record_hashes: set[bytes] | None = None,
) -> dict[str, Any]:
    """Synthesize a `grid_n x grid_n` spatial chart.

    - Uniformly resamples swap-partner collision from the `n_cls - 1` distinct classes (zero bias).
    - Skips allocating/painting/transferring counterfactual `imgs_swap`, `tgt_swap`, and
      `cell_patch_mask` when `include_eval_fields=False` (training fast path).
    """
    n_cls = 8
    pal = _make_chart_palette()
    img_sz = grid_n * cell_px
    patch_sz = 4
    p_per_side = img_sz // patch_sz
    p_per_cell = cell_px // patch_sz

    imgs = torch.full((batch_size, 3, img_sz, img_sz), -0.6, dtype=torch.float32)
    imgs_swap = imgs.clone() if include_eval_fields else None
    row_off = 2
    col_off = row_off + grid_n + 1
    cls_off = col_off + grid_n + 1
    suf = torch.zeros((batch_size, 5), dtype=torch.long)
    tgt = torch.zeros((batch_size,), dtype=torch.long)
    tgt_swap = torch.zeros((batch_size,), dtype=torch.long) if include_eval_fields else None
    cell_patch_mask = (
        torch.zeros((batch_size, p_per_side * p_per_side), dtype=torch.bool)
        if include_eval_fields
        else None
    )

    for b in range(batch_size):
        grid_cls = torch.randint(0, n_cls, (grid_n, grid_n), generator=rng)
        qr = int(torch.randint(0, grid_n, (1,), generator=rng).item())
        qc = int(torch.randint(0, grid_n, (1,), generator=rng).item())
        sr, sc = (qr + 1) % grid_n, (qc + 1) % grid_n
        if int(grid_cls[sr, sc].item()) == int(grid_cls[qr, qc].item()):
            # Uniformly sample from the (n_cls - 1) strictly different classes (unbiased!)
            offset = int(torch.randint(1, n_cls, (1,), generator=rng).item())
            grid_cls[sr, sc] = (grid_cls[qr, qc] + offset) % n_cls

        if record_hashes is not None:
            record_hashes.add(bytes(grid_cls.reshape(-1).tolist()))

        for r in range(grid_n):
            for c in range(grid_n):
                col_vec = pal[int(grid_cls[r, c].item())].view(3, 1, 1)
                y0, x0 = r * cell_px + 1, c * cell_px + 1
                y1, x1 = (r + 1) * cell_px - 1, (c + 1) * cell_px - 1
                imgs[b, :, y0:y1, x0:x1] = col_vec

        suf[b, 0] = 0
        suf[b, 1] = 1
        suf[b, 2] = row_off + qr
        suf[b, 3] = row_off + grid_n
        suf[b, 4] = col_off + qc
        tgt[b] = cls_off + int(grid_cls[qr, qc].item())

        if include_eval_fields and imgs_swap is not None and tgt_swap is not None and cell_patch_mask is not None:
            grid_swap = grid_cls.clone()
            grid_swap[qr, qc], grid_swap[sr, sc] = grid_cls[sr, sc].item(), grid_cls[qr, qc].item()
            for r in range(grid_n):
                for c in range(grid_n):
                    col_vec = pal[int(grid_swap[r, c].item())].view(3, 1, 1)
                    y0, x0 = r * cell_px + 1, c * cell_px + 1
                    y1, x1 = (r + 1) * cell_px - 1, (c + 1) * cell_px - 1
                    imgs_swap[b, :, y0:y1, x0:x1] = col_vec
            for pr in range(qr * p_per_cell, (qr + 1) * p_per_cell):
                for pc in range(qc * p_per_cell, (qc + 1) * p_per_cell):
                    cell_patch_mask[b, pr * p_per_side + pc] = True
            tgt_swap[b] = cls_off + int(grid_swap[qr, qc].item())

    out: dict[str, Any] = {
        "imgs": to_device_async(imgs, device),
        "suf": to_device_async(suf, device),
        "tgt": to_device_async(tgt, device),
        "vocab": cls_off + n_cls,
        "cls_off": cls_off,
        "n_cls": n_cls,
    }
    if include_eval_fields and imgs_swap is not None and tgt_swap is not None and cell_patch_mask is not None:
        out["imgs_swap"] = to_device_async(imgs_swap, device)
        out["tgt_swap"] = to_device_async(tgt_swap, device)
        out["cell_patch_mask"] = to_device_async(cell_patch_mask, device)
    return out


def _audit_t2b_split_overlap(
    steps: int,
    eval_batches: int,
    batch_size: int,
    grid_n: int,
    seed: int,
) -> dict[str, int]:
    """Offline exact RNG replay of T2b train/eval grid hashes completely OUTSIDE timed training loops."""
    n_cls = 8

    def _collect(rng_seed: int, n_batches: int) -> set[bytes]:
        rng = torch.Generator().manual_seed(rng_seed)
        seen: set[bytes] = set()
        for _ in range(n_batches):
            for _b in range(batch_size):
                grid_cls = torch.randint(0, n_cls, (grid_n, grid_n), generator=rng)
                qr = int(torch.randint(0, grid_n, (1,), generator=rng).item())
                qc = int(torch.randint(0, grid_n, (1,), generator=rng).item())
                sr, sc = (qr + 1) % grid_n, (qc + 1) % grid_n
                if int(grid_cls[sr, sc].item()) == int(grid_cls[qr, qc].item()):
                    offset = int(torch.randint(1, n_cls, (1,), generator=rng).item())
                    grid_cls[sr, sc] = (grid_cls[qr, qc] + offset) % n_cls
                seen.add(bytes(grid_cls.reshape(-1).tolist()))
        return seen

    tr_h = _collect(seed + 3001, steps)
    ev_h = _collect(seed + 7777, eval_batches)
    return {
        "unique_train_grids": len(tr_h),
        "unique_eval_grids": len(ev_h),
        "train_eval_grid_overlap": len(tr_h & ev_h),
        "train_grids_sha256": _bytes_set_sha256(tr_h),
        "eval_grids_sha256": _bytes_set_sha256(ev_h),
    }


def _audit_mqar_split_overlap(
    mq_steps: int,
    mq_eval_batches: int,
    mq_bs: int,
    mq_len: int,
    mq_kv: int,
    mq_vocab: int,
    seed: int,
) -> dict[str, int]:
    """Offline exact RNG replay of MQAR episode hashes & filler collision check OUTSIDE timed loops."""
    n_band = mq_vocab // 3
    key_lo, key_hi = 1, 1 + n_band
    val_lo, val_hi = key_hi, key_hi + n_band
    filler_lo = val_hi
    q_start = mq_len - 2 * mq_kv

    def _collect(rng_seed: int, n_batches: int) -> tuple[set[bytes], int]:
        rng = torch.Generator().manual_seed(rng_seed)
        seen: set[bytes] = set()
        collisions = 0
        for _ in range(n_batches):
            ids = torch.randint(filler_lo, mq_vocab, (mq_bs, mq_len), generator=rng)
            for _b in range(mq_bs):
                keys = torch.randperm(n_band, generator=rng)[:mq_kv] + key_lo
                vals = torch.randint(val_lo, val_hi, (mq_kv,), generator=rng)
                _ = torch.randperm(mq_kv, generator=rng)
                pairs = sorted(zip(keys.tolist(), vals.tolist()))
                seen.add(bytes(x for kv in pairs for x in kv))
            filler = ids[:, 2 * mq_kv : q_start]
            collisions += int(((filler >= key_lo) & (filler < key_hi)).sum().item())
        return seen, collisions

    tr_h, fc_tr = _collect(seed + 5151, mq_steps)
    va_h, fc_va = _collect(seed + 9191, mq_eval_batches)
    overlap = len(tr_h & va_h)
    tot_fc = fc_tr + fc_va
    assert overlap == 0, f"MQAR train/val episode overlap detected: {overlap}"
    assert tot_fc == 0, f"MQAR filler key collision detected: {tot_fc}"
    return {
        "unique_train_episodes": len(tr_h),
        "unique_val_episodes": len(va_h),
        "train_val_episode_overlap": overlap,
        "filler_key_collisions": tot_fc,
        "train_episodes_sha256": _bytes_set_sha256(tr_h),
        "val_episodes_sha256": _bytes_set_sha256(va_h),
    }


def _make_synthetic_cifar10(
    tile_sz: int,
    n_tr: int,
    n_te: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(seed)
    pal = torch.randn(10, 3, tile_sz, tile_sz, generator=rng) * 0.8
    tr_y = (torch.arange(n_tr, dtype=torch.long) % 10)[torch.randperm(n_tr, generator=rng)]
    te_y = (torch.arange(n_te, dtype=torch.long) % 10)[torch.randperm(n_te, generator=rng)]
    tr_x = (pal[tr_y] + 0.15 * torch.randn(n_tr, 3, tile_sz, tile_sz, generator=rng)).clamp(-1.0, 1.0)
    te_x = (pal[te_y] + 0.15 * torch.randn(n_te, 3, tile_sz, tile_sz, generator=rng)).clamp(-1.0, 1.0)
    return tr_x, tr_y, te_x, te_y


def load_cifar10_tensors(
    data_dir: Path,
    *,
    smoke: bool,
    seed: int,
    allow_synthetic_fallback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str, dict[str, Any]]:
    """Load real HF `uoft-cs/cifar10` (torchvision fallback). Fails closed unless `--smoke` or opt-in fallback."""
    if smoke:
        tr_x, tr_y, te_x, te_y = _make_synthetic_cifar10(tile_sz=16, n_tr=200, n_te=80, seed=seed + 314)
        meta = {
            "n_train": int(tr_y.numel()),
            "n_test": int(te_y.numel()),
            "train_sha256": tensor_sha256(tr_x),
            "test_sha256": tensor_sha256(te_x),
            "train_labels_sha256": tensor_sha256(tr_y),
            "test_labels_sha256": tensor_sha256(te_y),
        }
        return tr_x, tr_y, te_x, te_y, "synthetic_smoke_cifar10", meta

    errors: list[str] = []
    try:
        from datasets import load_dataset
        t0 = time.perf_counter()
        ds = load_dataset("uoft-cs/cifar10")

        def _conv(split):
            imgs = [np.asarray(ex["img"].convert("RGB"), dtype=np.uint8) for ex in split]
            lbls = [int(ex["label"]) for ex in split]
            x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            return x, torch.tensor(lbls, dtype=torch.long)

        tr_x, tr_y = _conv(ds["train"])
        te_x, te_y = _conv(ds["test"])
        print(
            f"  Loaded HF uoft-cs/cifar10 in {time.perf_counter() - t0:.1f}s "
            f"({tr_x.shape[0]} train / {te_x.shape[0]} test)",
            flush=True,
        )
        meta = {
            "n_train": int(tr_y.numel()),
            "n_test": int(te_y.numel()),
            "train_sha256": tensor_sha256(tr_x),
            "test_sha256": tensor_sha256(te_x),
            "train_labels_sha256": tensor_sha256(tr_y),
            "test_labels_sha256": tensor_sha256(te_y),
        }
        return tr_x, tr_y, te_x, te_y, "hf_uoft_cs_cifar10", meta
    except Exception as exc_hf:
        errors.append(f"HF uoft-cs/cifar10: {exc_hf}")
        print(f"  [WARN] HF uoft-cs/cifar10 unavailable ({exc_hf}); trying torchvision...", flush=True)

    try:
        from torchvision.datasets import CIFAR10
        tr = CIFAR10(root=str(data_dir), train=True, download=True)
        te = CIFAR10(root=str(data_dir), train=False, download=True)
        tr_x = torch.from_numpy(tr.data).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        tr_y = torch.tensor(tr.targets, dtype=torch.long)
        te_x = torch.from_numpy(te.data).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        te_y = torch.tensor(te.targets, dtype=torch.long)
        meta = {
            "n_train": int(tr_y.numel()),
            "n_test": int(te_y.numel()),
            "train_sha256": tensor_sha256(tr_x),
            "test_sha256": tensor_sha256(te_x),
            "train_labels_sha256": tensor_sha256(tr_y),
            "test_labels_sha256": tensor_sha256(te_y),
        }
        return tr_x, tr_y, te_x, te_y, "torchvision_cifar10", meta
    except Exception as exc_tv:
        errors.append(f"torchvision CIFAR10: {exc_tv}")

    if not allow_synthetic_fallback:
        raise RuntimeError(
            "Real CIFAR-10 dataset unavailable (pass --allow-synthetic-fallback only for offline debugging): "
            + " | ".join(errors)
        )
    print(f"  [WARN] Falling back to synthetic 32x32 CIFAR-10 (--allow-synthetic-fallback set): {errors}", flush=True)
    tr_x, tr_y, te_x, te_y = _make_synthetic_cifar10(tile_sz=32, n_tr=2000, n_te=400, seed=seed + 314)
    meta = {
        "n_train": int(tr_y.numel()),
        "n_test": int(te_y.numel()),
        "train_sha256": tensor_sha256(tr_x),
        "test_sha256": tensor_sha256(te_x),
        "train_labels_sha256": tensor_sha256(tr_y),
        "test_labels_sha256": tensor_sha256(te_y),
    }
    return tr_x, tr_y, te_x, te_y, "synthetic_fallback_cifar10", meta


def _build_class_index(labels: torch.Tensor, n_classes: int = 10) -> list[torch.Tensor]:
    return [(labels == c).nonzero(as_tuple=False).squeeze(1) for c in range(n_classes)]


def _augment_tile(tile: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    out = tile
    if int(torch.randint(0, 2, (1,), generator=rng).item()) == 1:
        out = torch.flip(out, dims=(-1,))
    dy = int(torch.randint(-2, 3, (1,), generator=rng).item())
    dx = int(torch.randint(-2, 3, (1,), generator=rng).item())
    if dy != 0 or dx != 0:
        padded = F.pad(out.unsqueeze(0), (2, 2, 2, 2), mode="reflect").squeeze(0)
        h, w = out.shape[1], out.shape[2]
        out = padded[:, 2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
    return out


def sample_cifar_mosaic_batch(
    imgs_pool: torch.Tensor,
    cls_idx: list[torch.Tensor],
    batch_size: int,
    device: torch.device,
    rng: torch.Generator,
    *,
    augment: bool = False,
    include_eval_fields: bool = False,
) -> dict[str, torch.Tensor]:
    """2x2 distinct-class CIFAR-10 mosaic VQA (skips unused eval tensors during training)."""
    tile_sz = imgs_pool.size(2)
    img_sz = 2 * tile_sz
    p_side = img_sz // 4
    p_quad = tile_sz // 4
    quad_off, cls_off = 3, 7

    mosaic = torch.empty((batch_size, 3, img_sz, img_sz), dtype=torch.float32)
    suf = torch.zeros((batch_size, 3), dtype=torch.long)
    tgt = torch.zeros((batch_size,), dtype=torch.long)
    qtype = torch.zeros((batch_size,), dtype=torch.long) if include_eval_fields else None
    quad_patch_mask = (
        torch.zeros((batch_size, p_side * p_side), dtype=torch.bool)
        if include_eval_fields
        else None
    )

    for b in range(batch_size):
        four_cls = torch.randperm(10, generator=rng)[:4]
        for q in range(4):
            c = int(four_cls[q].item())
            pool = cls_idx[c]
            pick = int(pool[int(torch.randint(0, pool.numel(), (1,), generator=rng).item())].item())
            tile = imgs_pool[pick]
            if augment:
                tile = _augment_tile(tile, rng)
            qr, qc = q // 2, q % 2
            mosaic[b, :, qr * tile_sz : (qr + 1) * tile_sz, qc * tile_sz : (qc + 1) * tile_sz] = tile

        qt = int(torch.randint(0, 2, (1,), generator=rng).item())
        target_q = int(torch.randint(0, 4, (1,), generator=rng).item())
        target_c = int(four_cls[target_q].item())
        suf[b, 0] = 0
        if qt == 0:
            suf[b, 1] = 1
            suf[b, 2] = quad_off + target_q
            tgt[b] = cls_off + target_c
        else:
            suf[b, 1] = 2
            suf[b, 2] = cls_off + target_c
            tgt[b] = quad_off + target_q

        if include_eval_fields and qtype is not None and quad_patch_mask is not None:
            qtype[b] = qt
            qr, qc = target_q // 2, target_q % 2
            for pr in range(qr * p_quad, (qr + 1) * p_quad):
                for pc in range(qc * p_quad, (qc + 1) * p_quad):
                    quad_patch_mask[b, pr * p_side + pc] = True

    out: dict[str, torch.Tensor] = {
        "imgs": to_device_async(mosaic, device),
        "suf": to_device_async(suf, device),
        "tgt": to_device_async(tgt, device),
    }
    if include_eval_fields and qtype is not None and quad_patch_mask is not None:
        out["qtype"] = to_device_async(qtype, device)
        out["quad_patch_mask"] = to_device_async(quad_patch_mask, device)
    return out


def sample_mqar_batch(
    batch_size: int,
    seq_len: int,
    n_kv: int,
    vocab: int,
    device: torch.device,
    rng: torch.Generator,
    *,
    record_hashes: set[bytes] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Collision-free MQAR with 3 strictly disjoint token bands (keys | values | reserved filler).

    Layout:
      - `0`: reserved BOS/PAD
      - `1 .. n_band`: keys
      - `n_band + 1 .. 2 * n_band`: values
      - `2 * n_band + 1 .. vocab - 1`: filler tokens (ZERO key/value collisions in filler span!)
    Returns `(ids, tgt, filler_key_collisions)` where `filler_key_collisions == 0` always.
    """
    n_band = vocab // 3
    key_lo, key_hi = 1, 1 + n_band
    val_lo, val_hi = key_hi, key_hi + n_band
    filler_lo = val_hi
    if n_kv > n_band or filler_lo >= vocab:
        raise ValueError(f"Invalid MQAR vocab={vocab} for n_kv={n_kv} (n_band={n_band})")
    q_start = seq_len - 2 * n_kv
    if q_start < 2 * n_kv:
        raise ValueError(f"MQAR seq_len={seq_len} too short for n_kv={n_kv}")

    ids = torch.randint(filler_lo, vocab, (batch_size, seq_len), generator=rng)
    tgt = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    for b in range(batch_size):
        keys = torch.randperm(n_band, generator=rng)[:n_kv] + key_lo
        vals = torch.randint(val_lo, val_hi, (n_kv,), generator=rng)
        ids[b, 0 : 2 * n_kv : 2] = keys
        ids[b, 1 : 2 * n_kv : 2] = vals
        perm = torch.randperm(n_kv, generator=rng)
        for j in range(n_kv):
            pos = q_start + 2 * j
            ids[b, pos] = keys[perm[j]]
            ids[b, pos + 1] = vals[perm[j]]
            tgt[b, pos] = vals[perm[j]]
        if record_hashes is not None:
            pairs = sorted(zip(keys.tolist(), vals.tolist()))
            record_hashes.add(bytes(x for kv in pairs for x in kv))

    filler_region = ids[:, 2 * n_kv : q_start]
    filler_collisions = int(((filler_region >= key_lo) & (filler_region < key_hi)).sum().item())
    assert filler_collisions == 0, f"MQAR filler key collision detected: {filler_collisions}"
    return to_device_async(ids, device), to_device_async(tgt, device), filler_collisions


def _make_disjoint_synthetic_prose(
    seq_len: int,
    n_train_seqs: int,
    n_val_seqs: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Build strictly document-disjoint synthetic byte sequences with verified SHA-256 non-overlap."""
    rng_tr = torch.Generator().manual_seed(seed + 606)
    rng_va = torch.Generator().manual_seed(seed + 9606)
    tr_docs: list[bytes] = []
    va_docs: list[bytes] = []
    tr_hashes: set[str] = set()
    va_hashes: set[str] = set()
    row_len = seq_len + 1

    # Distinct synthetic stories (prefix marker + random printable ASCII) guaranteed non-overlapping
    for i in range(n_train_seqs):
        body = torch.randint(33, 122, (row_len - 1,), generator=rng_tr, dtype=torch.uint8).numpy().tobytes()
        doc = b"T" + body
        h = hashlib.sha256(doc).hexdigest()
        tr_hashes.add(h)
        tr_docs.append(doc)
    for i in range(n_val_seqs):
        body = torch.randint(33, 122, (row_len - 1,), generator=rng_va, dtype=torch.uint8).numpy().tobytes()
        doc = b"V" + body
        h = hashlib.sha256(doc).hexdigest()
        assert h not in tr_hashes
        va_hashes.add(h)
        va_docs.append(doc)

    tr_arr = torch.from_numpy(np.frombuffer(b"".join(tr_docs), dtype=np.uint8).copy()).long().view(n_train_seqs, row_len)
    va_arr = torch.from_numpy(np.frombuffer(b"".join(va_docs), dtype=np.uint8).copy()).long().view(n_val_seqs, row_len)
    meta = {
        "train_docs_used": len(tr_docs),
        "val_docs_used": len(va_docs),
        "val_docs_dedup_skipped": 0,
        "doc_overlap_count": len(tr_hashes & va_hashes),
        "train_split_sha256": tensor_sha256(tr_arr),
        "val_split_sha256": tensor_sha256(va_arr),
    }
    assert meta["doc_overlap_count"] == 0
    return tr_arr, va_arr, meta


def load_tinystories_bytes(
    *,
    smoke: bool,
    seq_len: int,
    n_train_seqs: int,
    n_val_seqs: int,
    seed: int,
    allow_synthetic_fallback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, str, dict[str, Any]]:
    """Load HF `roneneldan/TinyStories` official `train` & `validation` whole-document deduplicated bytes."""
    if smoke:
        tr, va, meta = _make_disjoint_synthetic_prose(seq_len, n_train_seqs, n_val_seqs, seed)
        return tr, va, "synthetic_smoke_prose", meta

    try:
        from datasets import load_dataset
        t0 = time.perf_counter()
        row_len = seq_len + 1
        need_tr = n_train_seqs * row_len
        need_va = n_val_seqs * row_len

        tr_buf = bytearray()
        tr_hashes: set[str] = set()
        tr_docs = 0
        ds_tr = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        for ex in ds_tr:
            txt = (ex.get("text") or "").strip()
            if not txt:
                continue
            raw = txt.encode("utf-8", errors="ignore") + b"\n"
            h = hashlib.sha256(raw).hexdigest()
            if h in tr_hashes:
                continue
            tr_hashes.add(h)
            tr_buf.extend(raw)
            tr_docs += 1
            if len(tr_buf) >= need_tr:
                break
        if len(tr_buf) < need_tr:
            raise RuntimeError(f"TinyStories train split yielded only {len(tr_buf)} < {need_tr} bytes")

        va_buf = bytearray()
        va_hashes: set[str] = set()
        va_docs = 0
        va_skipped = 0
        ds_va = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
        for ex in ds_va:
            txt = (ex.get("text") or "").strip()
            if not txt:
                continue
            raw = txt.encode("utf-8", errors="ignore") + b"\n"
            h = hashlib.sha256(raw).hexdigest()
            if h in tr_hashes or h in va_hashes:
                va_skipped += 1
                continue
            va_hashes.add(h)
            va_buf.extend(raw)
            va_docs += 1
            if len(va_buf) >= need_va:
                break
        if len(va_buf) < need_va:
            raise RuntimeError(f"TinyStories validation split yielded only {len(va_buf)} < {need_va} bytes")

        overlap = len(tr_hashes & va_hashes)
        assert overlap == 0, f"TinyStories train/val document overlap: {overlap}"
        tr_arr = torch.from_numpy(np.frombuffer(bytes(tr_buf[:need_tr]), dtype=np.uint8).copy()).long().view(n_train_seqs, row_len)
        va_arr = torch.from_numpy(np.frombuffer(bytes(va_buf[:need_va]), dtype=np.uint8).copy()).long().view(n_val_seqs, row_len)
        meta = {
            "official_validation_split": True,
            "train_docs_used": tr_docs,
            "val_docs_used": va_docs,
            "val_docs_dedup_skipped": va_skipped,
            "doc_overlap_count": overlap,
            "train_split_sha256": tensor_sha256(tr_arr),
            "val_split_sha256": tensor_sha256(va_arr),
        }
        print(
            f"  Loaded HF roneneldan/TinyStories (train+validation, dedup={va_skipped}, overlap=0) "
            f"in {time.perf_counter() - t0:.1f}s ({n_train_seqs} train / {n_val_seqs} val @ N={seq_len})",
            flush=True,
        )
        return tr_arr, va_arr, "hf_roneneldan_TinyStories_official_splits", meta
    except Exception as exc:
        if not allow_synthetic_fallback:
            raise RuntimeError(
                f"Real HF TinyStories dataset unavailable (pass --allow-synthetic-fallback only for offline debugging): {exc}"
            ) from exc
        print(f"  [WARN] HF TinyStories unavailable ({exc}); using synthetic fallback (--allow-synthetic-fallback set)", flush=True)
        tr, va, meta = _make_disjoint_synthetic_prose(seq_len, n_train_seqs, n_val_seqs, seed)
        return tr, va, "synthetic_fallback_prose", meta


# ---------------------------------------------------------------------------
# Stage V1: O(P) Vision Scaling & Fused CUDA Scan
# ---------------------------------------------------------------------------

def _time_stem_fwd_bwd(
    stem: nn.Module,
    batch_size: int,
    img_sz: int,
    device: torch.device,
    use_amp: bool,
    warmup: int,
    iters: int,
    seed: int,
) -> dict[str, Any]:
    seed_all(seed)
    reset_peak_mem(device)
    try:
        x = torch.randn(batch_size, 3, img_sz, img_sz, device=device)

        def _one():
            stem.zero_grad(set_to_none=True)
            with amp_autocast(device, use_amp):
                sums, fine, _ = stem(x)
                loss = sums.float().square().mean() + fine.float().square().mean()
            loss.backward()

        for _ in range(warmup):
            _one()
        sync_device(device)
        reset_peak_mem(device)

        t0 = time.perf_counter()
        for _ in range(iters):
            _one()
        sync_device(device)
        ms = 1e3 * (time.perf_counter() - t0) / max(1, iters)
        vram = peak_mem_mb(device)
        return {
            "fwd_bwd_ms": round(ms, 3),
            "imgs_per_sec": round(batch_size / max(1e-6, ms / 1e3), 1),
            "peak_vram_mb": round(vram, 2),
            "stem_params_at_grid": int(sum(p.numel() for p in stem.parameters())),
            "oom": False,
        }
    except torch.OutOfMemoryError:
        reset_peak_mem(device)
        return {"oom": True, "stem_params_at_grid": int(sum(p.numel() for p in stem.parameters()))}


def _time_biexp_scan_2d(
    batch_size: int,
    dim: int,
    hp: int,
    wp: int,
    device: torch.device,
    use_mk: bool,
    warmup: int,
    iters: int,
    seed: int,
) -> dict[str, Any]:
    seed_all(seed)
    cuda_avail = (device.type == "cuda")
    if cuda_avail and use_mk:
        cuda_ext = vis67._get_biexp_cuda_ext(strict=True)
    else:
        cuda_ext = vis67._get_biexp_cuda_ext(strict=False) if cuda_avail else None
    cuda_ext_loaded = (cuda_ext is not None)

    out: dict[str, Any] = {
        "H": hp,
        "W": wp,
        "P": hp * wp,
        "cuda_available": cuda_avail,
        "cuda_ext_loaded": cuda_ext_loaded,
    }
    for label, use_cuda_ext in (("eager_ref", False), ("cuda_fused", True)):
        if use_cuda_ext and (not cuda_avail or not cuda_ext_loaded):
            out[f"{label}_ms"] = None
            continue
        scan = vis67.NormalizedBiExpScan2D(dim=dim, use_cuda_ext=use_cuda_ext).to(device)
        x_base = torch.randn(batch_size, dim, hp, wp, device=device, dtype=torch.float32)

        def _one():
            x_in = x_base.detach().clone().requires_grad_(True)
            y = scan(x_in)
            y.square().mean().backward()

        for _ in range(warmup):
            _one()
        sync_device(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _one()
        sync_device(device)
        out[f"{label}_ms"] = round(1e3 * (time.perf_counter() - t0) / max(1, iters), 3)

    if out.get("cuda_fused_ms") and out.get("eager_ref_ms"):
        out["cuda_scan_speedup"] = round(out["eager_ref_ms"] / max(1e-6, out["cuda_fused_ms"]), 2)
    else:
        out["cuda_scan_speedup"] = None
    return out


def run_stage_v1(
    device: torch.device,
    *,
    smoke: bool,
    use_mk: bool,
    seed: int,
    checkpoint_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    print("\n=== STAGE V1: O(P) Vision Scaling & Fused CUDA Scan ===", flush=True)
    use_amp = (device.type == "cuda")

    m67_ref = v67.ChordV67(
        vocab=20, dim=256, depth=4, n_heads=4, max_len=256,
        tie_embeddings=True, window=24, chunk_size=32,
        enable_vision=True, img_channels=3, patch_size=4, max_grid=32,
        vis_dim=128, vis_depth=2, vis_heads=4, n_summary_tokens=8,
        enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
    )
    m66_ref = v66.ChordV66(
        vocab=20, dim=256, depth=4, n_heads=4, max_len=256,
        tie_embeddings=True, window=24, chunk_size=32,
        enable_vision=True, img_channels=3, patch_size=4,
        vis_dim=128, vis_depth=2, vis_heads=4, n_summary_tokens=8,
        enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
    )
    v67_stem_params = sum(p.numel() for p in m67_ref.vision_stem.parameters())
    v66_stem_params = sum(p.numel() for p in m66_ref.vision_stem.parameters())
    v67_total_params = sum(p.numel() for p in m67_ref.parameters())
    v66_total_params = sum(p.numel() for p in m66_ref.parameters())
    assert v67_stem_params == 172032, f"Expected ChordVisionStemV67=172032, got {v67_stem_params}"
    assert v66_stem_params == 536576, f"Expected BidirectionalVisionStemV66=536576, got {v66_stem_params}"
    assert v67_total_params == 1364556, f"Expected ChordV67=1364556, got {v67_total_params}"
    assert v66_total_params == 1729100, f"Expected ChordV66=1729100, got {v66_total_params}"

    all_resolutions = [(32, 64), (64, 256), (128, 1024), (256, 4096)]
    timed_resolutions = [(32, 64), (64, 256)] if smoke else all_resolutions
    batch_size = 1 if smoke else 4
    warmup = 1 if smoke else 5
    iters = 1 if smoke else 15

    res_table: dict[str, Any] = {}
    stage_out: dict[str, Any] = {
        "config": {
            "batch_size": batch_size,
            "warmup": warmup,
            "iters": iters,
            "use_amp": use_amp,
            "use_megakernel": use_mk,
            "smoke": smoke,
        },
        "canonical_t2b_params": {
            "v67_vision_stem_params": v67_stem_params,
            "v66_vision_stem_params": v66_stem_params,
            "stem_param_savings_abs": v66_stem_params - v67_stem_params,
            "stem_param_savings_pct": round(100.0 * (1.0 - v67_stem_params / v66_stem_params), 2),
            "v67_full_t2b_params": v67_total_params,
            "v66_full_t2b_params": v66_total_params,
            "full_param_savings_abs": v66_total_params - v67_total_params,
        },
        "scaling": res_table,
    }

    for img_sz, p_cnt in all_resolutions:
        hp = wp = img_sz // 4
        assert hp * wp == p_cnt
        mac67 = call_estimate_macs_v67(m67_ref, seq_len=13, img_hw=(img_sz, img_sz), query_len=1)
        mac66 = call_estimate_macs_v67(m66_ref, seq_len=13, img_hw=(img_sz, img_sz), query_len=1)
        row: dict[str, Any] = {
            "img_size": img_sz,
            "grid_hw": [hp, wp],
            "n_patches": p_cnt,
            "v67_vision_macs": mac67["vision_stem_macs"],
            "v67_vision_lean_dominant_macs": mac67["vision_lean_dominant_macs"],
            "v67_vision_scan_macs": mac67["vision_scan_macs"],
            "v66_vision_macs": mac66["vision_stem_macs"],
            "vision_mac_reduction_x": round(mac66["vision_stem_macs"] / max(1, mac67["vision_stem_macs"]), 3),
            "v67_total_forward_macs_t2b_q1": mac67["total_forward_macs"],
            "v66_total_forward_macs_t2b_q1": mac66["total_forward_macs"],
            "total_mac_reduction_x": round(mac66["total_forward_macs"] / max(1, mac67["total_forward_macs"]), 3),
        }

        if (img_sz, p_cnt) in timed_resolutions:
            grid_cap = max(32, hp)

            def _run_v1_stem(build_stem: Callable[[], nn.Module]) -> tuple[dict[str, Any], weakref.ref[nn.Module]]:
                st_m = build_stem()
                st_ref = weakref.ref(st_m)
                mk_on, mk_counts = False, {}
                try:
                    mk_on, mk_counts = enable_megakernel(st_m, None, use_mk=use_mk, device=device, fast_train=True)
                    res_t = _time_stem_fwd_bwd(st_m, batch_size, img_sz, device, use_amp, warmup, iters, seed + p_cnt)
                    res_t["megakernel_enabled"] = mk_on
                    res_t["megakernel_patch_counts"] = mk_counts
                finally:
                    disable_megakernel(st_m, None, mk_on)
                return res_t, st_ref

            t67, ref67 = _run_v1_stem(
                lambda: vis67.ChordVisionStemV67(
                    in_channels=3, patch_size=4, max_grid=grid_cap, vis_dim=128, vis_depth=2,
                    vis_heads=4, rail_dim=256, fine_dim=128, n_summary=8, use_cuda_scan=use_mk,
                ).to(device)
            )
            reset_peak_mem(device)
            assert ref67() is None, f"V1 ChordVisionStemV67 (P={p_cnt}) leaked past cleanup!"

            t66, ref66 = _run_v1_stem(
                lambda: v66.BidirectionalVisionStemV66(
                    in_channels=3, patch_size=4, max_grid=grid_cap, vis_dim=128, vis_depth=2,
                    vis_heads=4, rail_dim=256, fine_dim=128, n_summary=8,
                ).to(device)
            )
            reset_peak_mem(device)
            assert ref66() is None, f"V1 BidirectionalVisionStemV66 (P={p_cnt}) leaked past cleanup!"

            scan_bench = _time_biexp_scan_2d(batch_size, 128, hp, wp, device, use_mk, warmup, iters, seed + p_cnt + 17)
            row["v67_stem_timing"] = t67
            row["v66_stem_timing"] = t66
            row["biexp_scan_2d"] = scan_bench
            if (not t67.get("oom")) and (not t66.get("oom")):
                row["stem_speedup_v67_vs_v66"] = round(t66["fwd_bwd_ms"] / max(1e-6, t67["fwd_bwd_ms"]), 3)
                row["stem_vram_ratio_v66_over_v67"] = (
                    round(t66["peak_vram_mb"] / max(1e-6, t67["peak_vram_mb"]), 3)
                    if t67["peak_vram_mb"] > 0 else None
                )
            scan_str = f"{scan_bench['cuda_scan_speedup']}x" if scan_bench["cuda_scan_speedup"] is not None else "n/a"
            print(
                f"  P={p_cnt:4d} ({img_sz:3d}x{img_sz:3d}) | MACs v67={row['v67_vision_macs']/1e6:7.2f}M vs "
                f"v66={row['v66_vision_macs']/1e6:8.2f}M ({row['vision_mac_reduction_x']:5.2f}x) | "
                f"ms v67={t67.get('fwd_bwd_ms','OOM')} vs v66={t66.get('fwd_bwd_ms','OOM')} "
                f"(speedup={row.get('stem_speedup_v67_vs_v66','n/a')}x) | scan_cuda={scan_str}",
                flush=True,
            )
        else:
            row["timing_skipped_in_smoke"] = True
            print(
                f"  P={p_cnt:4d} ({img_sz:3d}x{img_sz:3d}) | MACs v67={row['v67_vision_macs']/1e6:7.2f}M vs "
                f"v66={row['v66_vision_macs']/1e6:8.2f}M ({row['vision_mac_reduction_x']:5.2f}x) [analytical in --smoke]",
                flush=True,
            )
        res_table[f"P_{p_cnt}"] = row
        if checkpoint_cb is not None:
            checkpoint_cb(stage_out)

    del m67_ref, m66_ref
    reset_peak_mem(device)
    return stage_out


# ---------------------------------------------------------------------------
# Stage V2: Certified Low-Rank Page Moments, Independent V8 & Lazy 3-Tier Timing
# ---------------------------------------------------------------------------

def _validate_raw_3tier_query_result(
    *,
    cert_l2: float,
    actual_l2: float,
    eps_tol: float,
    tier: Any,
    n_tiles_opened: Any,
    n_records_read: Any,
    n_tiles_total: int,
    records_per_tile: int,
    out_finite: bool,
    ref_finite: bool,
    cert_valid_flag: bool = True,
    tol_sat_flag: bool = True,
    reported_actual_l2: float | None = None,
    n_tiles_total_reported: Any = None,
    ctx: str,
) -> tuple[int, int, int]:
    """Fail-closed pre-rounding validation of one canonical equal-sized 3-tier retrieval query (R8-3 / R8-4 / R9-4)."""
    if not (out_finite and ref_finite and math.isfinite(actual_l2) and math.isfinite(cert_l2)):
        raise ValueError(
            f"{ctx}: nonfinite retrieval output/oracle/cert "
            f"(out_fin={out_finite}, ref_fin={ref_finite}, act={actual_l2}, cert={cert_l2})"
        )
    if actual_l2 < 0.0 or cert_l2 < 0.0:
        raise ValueError(f"{ctx}: negative error or certificate (act={actual_l2}, cert={cert_l2})")
    if reported_actual_l2 is not None:
        if not math.isfinite(reported_actual_l2) or reported_actual_l2 < 0.0:
            raise ValueError(f"{ctx}: invalid reported actual_l2={reported_actual_l2!r}")
        if reported_actual_l2 > cert_l2 or reported_actual_l2 > float(eps_tol):
            raise ValueError(
                f"{ctx}: reported actual_l2={reported_actual_l2} violates cert={cert_l2} or eps={eps_tol}"
            )
    if not cert_valid_flag or actual_l2 > cert_l2:
        raise ValueError(f"{ctx}: certificate violation (act={actual_l2} > cert={cert_l2}, flag={cert_valid_flag})")
    if cert_l2 > float(eps_tol):
        raise ValueError(f"{ctx}: certificate exceeds tolerance (cert={cert_l2} > eps={eps_tol})")
    if not tol_sat_flag or actual_l2 > float(eps_tol):
        raise ValueError(f"{ctx}: tolerance violation (act={actual_l2} > eps={eps_tol}, flag={tol_sat_flag})")
    # R9-4B: Enforce strict Python `int` telemetry BEFORE any conversion (rejects float 2.5 / bool!)
    if type(tier) is not int:
        raise ValueError(f"{ctx}: tier must be strict int, got {type(tier).__name__}: {tier!r}")
    if type(n_tiles_opened) is not int:
        raise ValueError(f"{ctx}: n_tiles_opened must be strict int, got {type(n_tiles_opened).__name__}: {n_tiles_opened!r}")
    if type(n_records_read) is not int:
        raise ValueError(f"{ctx}: n_records_read must be strict int, got {type(n_records_read).__name__}: {n_records_read!r}")
    if n_tiles_total_reported is not None:
        if type(n_tiles_total_reported) is not int or n_tiles_total_reported != n_tiles_total:
            raise ValueError(
                f"{ctx}: reported n_tiles_total={n_tiles_total_reported!r} != expected {n_tiles_total}"
            )
    if tier not in (0, 1, 2):
        raise ValueError(f"{ctx}: invalid tier={tier!r}")
    if not (0 <= n_tiles_opened <= n_tiles_total):
        raise ValueError(f"{ctx}: invalid n_tiles_opened={n_tiles_opened} (n_tiles_total={n_tiles_total})")
    if n_records_read != n_tiles_opened * records_per_tile:
        raise ValueError(
            f"{ctx}: n_records_read={n_records_read} != {records_per_tile} * n_tiles_opened({n_tiles_opened})"
        )
    if tier in (0, 1) and (n_tiles_opened != 0 or n_records_read != 0):
        raise ValueError(
            f"{ctx}: Tier-{tier} query must open 0 tiles / 0 records, got tiles={n_tiles_opened}, recs={n_records_read}"
        )
    if tier == 2 and n_tiles_opened <= 0:
        raise ValueError(f"{ctx}: Tier-2 query must open > 0 tiles, got {n_tiles_opened}")
    rep_nonzero = (reported_actual_l2 is not None and reported_actual_l2 != 0.0)
    if n_tiles_opened == n_tiles_total and (cert_l2 != 0.0 or actual_l2 != 0.0 or rep_nonzero):
        raise ValueError(
            f"{ctx}: canonical full opening ({n_tiles_opened}/{n_tiles_total} tiles) must yield exact zero cert/error, "
            f"got cert={cert_l2!r}, actual={actual_l2!r}, rep_actual={reported_actual_l2!r}"
        )
    if float(eps_tol) == 0.0:
        exp_recs = n_tiles_total * records_per_tile
        if (
            cert_l2 != 0.0
            or actual_l2 != 0.0
            or rep_nonzero
            or tier != 2
            or n_tiles_opened != n_tiles_total
            or n_records_read != exp_recs
        ):
            raise ValueError(
                f"{ctx}: exact zero-tolerance opening violated before rounding: "
                f"cert={cert_l2!r}, actual={actual_l2!r}, rep_actual={reported_actual_l2!r}, "
                f"tier={tier}, tiles={n_tiles_opened}/{n_tiles_total}, recs={n_records_read}/{exp_recs}"
            )
    return tier, n_tiles_opened, n_records_read


def _bench_lazy_3tier_memory(
    instances: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    k_v8_list: list[torch.Tensor | None],
    tids_256: torch.Tensor,
    tau_val: float,
    u_val: float,
    m_bound: float,
    eps_list: tuple[float, ...],
    device: torch.device,
    smoke: bool,
) -> dict[str, Any]:
    """Benchmark true lazy `build_index` + `query` latency with explicit CUDA sync boundaries."""
    inst_idx = 1 if len(instances) > 1 else 0
    q_vec, k_v7, v_mat = instances[inst_idx]
    k_v8 = k_v8_list[inst_idx]
    reps = 2 if smoke else 10
    modes_lazy = [
        ("zero_order", False, None, None),
        ("first_order_full", True, None, None),
        ("first_order_rank8", True, 8, None),
        ("first_order_rank4", True, 4, None),
        ("independent_v8", False, None, k_v8),
    ]
    out: dict[str, Any] = {"lazy_api_available": True, "modes": {}}

    # Compute offline dense oracle ONCE outside timed loops
    ref_idx = vis67.Adaptive3TierVisualMemory.build_index(
        k_v7=k_v7, v=v_mat, tile_ids=tids_256, use_first_order=False, m_bound=m_bound,
    )
    y_exact64 = vis67.Adaptive3TierVisualMemory.dense_oracle(
        ref_idx, q=q_vec, tau=tau_val, u=u_val,
    )

    for label, use_fo, lr_val, kv8_use in modes_lazy:
        # Untimed warmup call before synchronized build timer
        idx_obj = vis67.Adaptive3TierVisualMemory.build_index(
            k_v7=k_v7, v=v_mat, tile_ids=tids_256,
            k_v8=kv8_use, use_first_order=use_fo, low_rank=lr_val, m_bound=m_bound,
        )
        sync_device(device)
        t0 = time.perf_counter()
        for _ in range(reps):
            idx_obj = vis67.Adaptive3TierVisualMemory.build_index(
                k_v7=k_v7, v=v_mat, tile_ids=tids_256,
                k_v8=kv8_use, use_first_order=use_fo, low_rank=lr_val, m_bound=m_bound,
            )
        sync_device(device)
        build_ms = 1e3 * (time.perf_counter() - t0) / reps

        by_eps: dict[str, Any] = {}
        for eps in eps_list:
            # Untimed warmup call before synchronized query timer
            warmup_res = vis67.Adaptive3TierVisualMemory.query(
                idx_obj, q=q_vec, tau=tau_val, u=u_val, m_bound=m_bound, eps_tol=eps, allow_tier0=True,
            )
            timed_results: list[dict[str, Any]] = []
            sync_device(device)
            tq0 = time.perf_counter()
            for _ in range(reps):
                timed_results.append(
                    vis67.Adaptive3TierVisualMemory.query(
                        idx_obj, q=q_vec, tau=tau_val, u=u_val, m_bound=m_bound, eps_tol=eps, allow_tier0=True,
                    )
                )
            sync_device(device)
            query_ms = 1e3 * (time.perf_counter() - tq0) / reps
            # Zero-slack offline dense-oracle validation on warmup AND EVERY timed query BEFORE rounding (R8-3 / R9-4!)
            oracle_finite = bool(torch.isfinite(y_exact64).all().item())
            act_l2 = 0.0
            cert_l2 = 0.0
            t_val_q = 0
            n_op_q = 0
            n_rc_q = 0
            for call_idx, q_item in enumerate([warmup_res, *timed_results]):
                out_finite = bool(torch.isfinite(q_item["output"]).all().item())
                act_l2 = _safe_diff_l2_f64(q_item["output"], y_exact64)
                cert_l2 = float(q_item["cert_l2"])
                t_val_q, n_op_q, n_rc_q = _validate_raw_3tier_query_result(
                    cert_l2=cert_l2,
                    actual_l2=act_l2,
                    eps_tol=eps,
                    tier=q_item["tier"],
                    n_tiles_opened=q_item["n_tiles_opened"],
                    n_records_read=q_item["n_records_read"],
                    n_tiles_total=16,
                    records_per_tile=16,
                    out_finite=out_finite,
                    ref_finite=oracle_finite,
                    n_tiles_total_reported=q_item.get("n_tiles_total"),
                    ctx=f"V2d.{label}.eps_{eps}[call={call_idx}]",
                )
            cert_valid = True
            tol_sat = True
            by_eps[f"eps_{eps}"] = {
                "query_ms": round(query_ms, 4),
                "tier": t_val_q,
                "n_tiles_opened": n_op_q,
                "n_records_read": n_rc_q,
                "cert_l2": round(cert_l2, 6),
                "offline_actual_l2": round(act_l2, 6),
                "cert_valid": cert_valid,
                "tol_satisfied": tol_sat,
            }
        tiles_idx = idx_obj.get("tiles", [])
        k_pages = max(1, len(tiles_idx))
        uniq_fac = int(idx_obj.get("unique_factor_storage_scalars", 0))
        uniq_cov = sum(
            int(t["cov"].untyped_storage().nbytes()) // t["cov"].element_size()
            for t in tiles_idx
            if t.get("cov") is not None
        )
        uniq_mom = uniq_fac + uniq_cov
        if label == "first_order_full":
            assert uniq_mom == k_pages * 4096, f"Unexpected full cov storage: {uniq_mom}"
        elif label == "first_order_rank8":
            assert uniq_fac == k_pages * 1024 and uniq_mom == k_pages * 1024, f"Unexpected rank8 storage: {uniq_fac}"
        elif label == "first_order_rank4":
            assert uniq_fac == k_pages * 512 and uniq_mom == k_pages * 512, f"Unexpected rank4 storage: {uniq_fac}"
        else:
            assert uniq_mom == 0, f"Unexpected zero-order moment storage: {uniq_mom}"
        out["modes"][label] = {
            "build_index_ms": round(build_ms, 4),
            "unique_moment_storage_scalars_total": uniq_mom,
            "unique_moment_storage_scalars_per_page": uniq_mom // k_pages,
            "by_eps": by_eps,
        }
    return out


def run_stage_v2(
    device: torch.device,
    *,
    smoke: bool,
    seed: int,
    checkpoint_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    print("\n=== STAGE V2: Certified Low-Rank Page Moments, Independent V8 & Lazy 3-Tier Memory ===", flush=True)
    seed_all(seed + 200)
    dk = dv = 64
    m_per_page = 16
    k_tiles = 16
    p_cnt = k_tiles * m_per_page  # 256 patches (64x64 @ patch 4 -> 16 tiles of 16 records)
    raw_kv_scalars = m_per_page * (dk + dv)  # 2048
    full_cov_scalars = dk * dv               # 4096
    assert raw_kv_scalars == 2048 and full_cov_scalars == 4096

    eps_list = (0.5, 0.25, 0.1, 0.05, 0.0)
    modes: list[tuple[str, bool, int | None, int, int]] = [
        ("zero_order", False, None, 0, (dk + dv) + 2),
        ("first_order_full", True, None, dk * dv, (dk + dv) + dk * dv + 2),
        ("first_order_rank8", True, 8, 8 * (dk + dv), 9 * (dk + dv) + 3),
        ("first_order_rank4", True, 4, 4 * (dk + dv), 5 * (dk + dv) + 3),
    ]
    storage_economics = {}
    for label, _, _, mom_sc, tot_sc in modes:
        storage_economics[label] = {
            "moment_scalars_per_page": mom_sc,
            "total_summary_scalars_per_page": tot_sc,
            "raw_page_kv_scalars": raw_kv_scalars,
            "moment_ratio_vs_raw_kv": round(mom_sc / raw_kv_scalars, 4),
            "storage_ratio_vs_raw_kv": round(tot_sc / raw_kv_scalars, 4),
            "moment_compression_vs_full": round(full_cov_scalars / mom_sc, 2) if mom_sc > 0 else None,
        }
    assert storage_economics["first_order_full"]["moment_scalars_per_page"] == 4096
    assert storage_economics["first_order_rank8"]["moment_scalars_per_page"] == 1024
    assert storage_economics["first_order_rank4"]["moment_scalars_per_page"] == 512

    # --- V2a: Controlled dK=dV=64, m=16 structured visual tiles across Tier 0 / Tier 1 / Tier 2 ---
    n_instances = 2 if smoke else 16
    tau_val = 4.0
    u_val = 1.0
    m_bound = 1.0
    _, tids_256 = vis67.centered_simplex_coords_2d(16, 16, tile_size=4, device=device)

    rng = torch.Generator(device="cpu").manual_seed(seed + 202)
    instances: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    k_v8_list: list[torch.Tensor] = []
    tids_cpu = tids_256.cpu()

    for inst in range(n_instances):
        if inst % 4 == 0:
            global_c = F.normalize(torch.randn(1, dk, generator=rng), dim=-1)
            k_v7 = F.normalize(global_c + 0.015 * torch.randn(p_cnt, dk, generator=rng), dim=-1)
            v_mat = F.normalize(torch.randn(p_cnt, dv, generator=rng), dim=-1) * 0.85
            q_vec = F.normalize(global_c.squeeze(0) + 0.01 * torch.randn(dk, generator=rng), dim=-1)
            # Independent coarse V8 keys perturbed cleanly away from exact V7 centroids (nonzero delta_c!)
            k_v8 = F.normalize(global_c.expand(k_tiles, dk) + 0.04 * torch.randn(k_tiles, dk, generator=rng), dim=-1)
        else:
            tile_centers = F.normalize(torch.randn(k_tiles, dk, generator=rng), dim=-1)
            k_list, v_list = [], []
            for tid in range(k_tiles):
                z_lat = torch.randn(m_per_page, 4, generator=rng)
                u_k = F.normalize(torch.randn(4, dk, generator=rng), dim=-1)
                u_v = F.normalize(torch.randn(4, dv, generator=rng), dim=-1)
                dk_loc = 0.055 * (z_lat @ u_k) + (0.04 / math.sqrt(dk)) * torch.randn(m_per_page, dk, generator=rng)
                k_tile = F.normalize(tile_centers[tid].unsqueeze(0) + dk_loc, dim=-1)
                v_raw = 0.65 * (z_lat @ u_v) + (0.20 / math.sqrt(dv)) * torch.randn(m_per_page, dv, generator=rng)
                v_tile = 0.999 * v_raw / v_raw.norm(dim=-1, keepdim=True).clamp_min(1.0)
                k_list.append(k_tile)
                v_list.append(v_tile)
            k_v7 = torch.empty((p_cnt, dk), dtype=torch.float32)
            v_mat = torch.empty((p_cnt, dv), dtype=torch.float32)
            for tid in range(k_tiles):
                mask = (tids_cpu == tid)
                k_v7[mask] = k_list[tid]
                v_mat[mask] = v_list[tid]
            target_tid = inst % k_tiles
            q_vec = F.normalize(tile_centers[target_tid] + 0.05 * torch.randn(dk, generator=rng), dim=-1)
            # Independent coarse spatial V8 encoder keys differing from exact V7 centroids
            k_v8 = F.normalize(tile_centers + 0.06 * torch.randn(k_tiles, dk, generator=rng), dim=-1)
        instances.append((q_vec.to(device), k_v7.to(device), v_mat.to(device)))
        k_v8_list.append(k_v8.to(device))

    controlled_sweep: dict[str, Any] = {}
    for eps in eps_list:
        eps_key = f"eps_{eps}"
        controlled_sweep[eps_key] = {}
        tier1_certs_by_mode: dict[str, list[float]] = {}
        for label, use_fo, lr_val, _, _ in modes:
            certs, actuals, opened_list, tiers, valid_ok, tol_ok, etas, t1_certs = [], [], [], [], [], [], [], []
            for q_idx, (q_vec, k_v7, v_mat) in enumerate(instances):
                res = vis67.Adaptive3TierVisualMemory.retrieve_single(
                    q=q_vec, k_v7=k_v7, v=v_mat, tile_ids=tids_256,
                    tau=tau_val, u=u_val, m_bound=m_bound, eps_tol=eps,
                    allow_tier0=True, use_first_order=use_fo, low_rank=lr_val,
                )
                out_fin = bool(torch.isfinite(res["output"]).all().item())
                ex_fin = bool(torch.isfinite(res["exact_v7"]).all().item())
                act_v = _safe_diff_l2_f64(res["output"], res["exact_v7"])
                rep_act_v = float(res["actual_l2"])
                cert_v = float(res["cert_l2"])
                t_v, op_v, rc_v = _validate_raw_3tier_query_result(
                    cert_l2=cert_v,
                    actual_l2=act_v,
                    eps_tol=eps,
                    tier=res["tier"],
                    n_tiles_opened=res["n_tiles_opened"],
                    n_records_read=res["n_records_read"],
                    n_tiles_total=k_tiles,
                    records_per_tile=m_per_page,
                    out_finite=out_fin,
                    ref_finite=ex_fin,
                    cert_valid_flag=bool(res["cert_valid"]),
                    tol_sat_flag=bool(res["tol_satisfied"]),
                    reported_actual_l2=rep_act_v,
                    n_tiles_total_reported=res.get("n_tiles_total"),
                    ctx=f"V2a.{eps_key}.{label}[{q_idx}]",
                )
                certs.append(cert_v)
                actuals.append(rep_act_v)
                opened_list.append(op_v)
                tiers.append(t_v)
                valid_ok.append(bool(res["cert_valid"]))
                tol_ok.append(bool(res["tol_satisfied"]))
                etas.append(float(res.get("max_eta_r", 0.0)))
                if res["tier1_cert_l2"] is not None:
                    t1_certs.append(float(res["tier1_cert_l2"]))

            n_ev = max(1, len(certs))
            cert_valid_rate = sum(valid_ok) / n_ev
            tol_sat_rate = sum(tol_ok) / n_ev
            assert cert_valid_rate == 1.0, f"Stage V2a cert violation at {eps_key}/{label}"
            assert tol_sat_rate == 1.0, f"Stage V2a tol violation at {eps_key}/{label}"
            tier1_certs_by_mode[label] = t1_certs

            controlled_sweep[eps_key][label] = {
                **storage_economics[label],
                "n_queries_evaluated": len(certs),
                "cert_valid_rate": round(cert_valid_rate, 6),
                "tol_satisfied_rate": round(tol_sat_rate, 6),
                "mean_cert_l2": round(sum(certs) / n_ev, 6),
                "max_cert_l2": round(max(certs, default=0.0), 6),
                "mean_actual_l2": round(sum(actuals) / n_ev, 6),
                "max_actual_l2": round(max(actuals, default=0.0), 6),
                "mean_tier1_cert_l2": round(sum(t1_certs) / max(1, len(t1_certs)), 6) if t1_certs else None,
                "mean_tiles_opened": round(sum(opened_list) / n_ev, 3),
                "mean_open_fraction": round(sum(opened_list) / (n_ev * k_tiles), 4),
                "mean_max_eta_r": round(sum(etas) / n_ev, 6),
                "tier_histogram": {f"tier{t}": tiers.count(t) for t in (0, 1, 2)},
            }

        for c_full, c_r8, c_r4 in zip(
            tier1_certs_by_mode["first_order_full"],
            tier1_certs_by_mode["first_order_rank8"],
            tier1_certs_by_mode["first_order_rank4"],
        ):
            assert c_full <= c_r8 + 1e-11 and c_r8 <= c_r4 + 1e-11, (
                f"Expected full ({c_full}) <= rank8 ({c_r8}) <= rank4 ({c_r4})"
            )

        print(
            f"  [V2a eps={eps:4.2f}] opened: ZO={controlled_sweep[eps_key]['zero_order']['mean_tiles_opened']:5.2f} | "
            f"FO_full={controlled_sweep[eps_key]['first_order_full']['mean_tiles_opened']:5.2f} | "
            f"FO_r8={controlled_sweep[eps_key]['first_order_rank8']['mean_tiles_opened']:5.2f} | "
            f"FO_r4={controlled_sweep[eps_key]['first_order_rank4']['mean_tiles_opened']:5.2f} (cert_valid=1.0)",
            flush=True,
        )

    # --- V2c: Explicit independent k_v8 != kbar_v7 cross-tier evaluation (nonzero delta_c!) ---
    indep_v8_sweep: dict[str, Any] = {}
    delta_c_all: list[float] = []
    for (_, k_v7, _), k_v8 in zip(instances, k_v8_list):
        for tid in range(k_tiles):
            mask = (tids_256 == tid)
            dc = float(torch.linalg.vector_norm(k_v7[mask].double() - k_v8[tid].double().unsqueeze(0), ord=2, dim=-1).max().item())
            delta_c_all.append(dc)
    mean_delta_c = sum(delta_c_all) / max(1, len(delta_c_all))
    max_delta_c = max(delta_c_all, default=0.0)
    assert mean_delta_c > 0.0, "Independent V8 cross-tier discrepancy delta_c must be strictly positive!"

    for eps in eps_list:
        eps_key = f"eps_{eps}"
        certs, actuals, opened_list, tiers, valid_ok, tol_ok = [], [], [], [], [], []
        for q_idx, ((q_vec, k_v7, v_mat), k_v8) in enumerate(zip(instances, k_v8_list)):
            res = vis67.Adaptive3TierVisualMemory.retrieve_single(
                q=q_vec, k_v7=k_v7, v=v_mat, tile_ids=tids_256,
                tau=tau_val, u=u_val, m_bound=m_bound, eps_tol=eps,
                k_v8=k_v8, allow_tier0=True, use_first_order=False,
            )
            out_fin = bool(torch.isfinite(res["output"]).all().item())
            ex_fin = bool(torch.isfinite(res["exact_v7"]).all().item())
            act_v = _safe_diff_l2_f64(res["output"], res["exact_v7"])
            rep_act_v = float(res["actual_l2"])
            cert_v = float(res["cert_l2"])
            t_v, op_v, rc_v = _validate_raw_3tier_query_result(
                cert_l2=cert_v,
                actual_l2=act_v,
                eps_tol=eps,
                tier=res["tier"],
                n_tiles_opened=res["n_tiles_opened"],
                n_records_read=res["n_records_read"],
                n_tiles_total=k_tiles,
                records_per_tile=m_per_page,
                out_finite=out_fin,
                ref_finite=ex_fin,
                cert_valid_flag=bool(res["cert_valid"]),
                tol_sat_flag=bool(res["tol_satisfied"]),
                reported_actual_l2=rep_act_v,
                n_tiles_total_reported=res.get("n_tiles_total"),
                ctx=f"V2c.{eps_key}[{q_idx}]",
            )
            certs.append(cert_v)
            actuals.append(rep_act_v)
            opened_list.append(op_v)
            tiers.append(t_v)
            valid_ok.append(bool(res["cert_valid"]))
            tol_ok.append(bool(res["tol_satisfied"]))
        n_ev = max(1, len(certs))
        assert sum(valid_ok) == n_ev and sum(tol_ok) == n_ev, f"V2c independent V8 cert/tol violation at {eps_key}"
        indep_v8_sweep[eps_key] = {
            "n_queries_evaluated": len(certs),
            "mean_cross_tier_delta_c": round(mean_delta_c, 6),
            "max_cross_tier_delta_c": round(max_delta_c, 6),
            "cert_valid_rate": 1.0,
            "tol_satisfied_rate": 1.0,
            "mean_cert_l2": round(sum(certs) / n_ev, 6),
            "mean_actual_l2": round(sum(actuals) / n_ev, 6),
            "mean_tiles_opened": round(sum(opened_list) / n_ev, 3),
            "tier_histogram": {f"tier{t}": tiers.count(t) for t in (0, 1, 2)},
        }
    print(
        f"  [V2c Indep-V8] mean_delta_c={mean_delta_c:.4f} | eps=0.5 opened={indep_v8_sweep['eps_0.5']['mean_tiles_opened']:.2f} "
        f"| eps=0.25 opened={indep_v8_sweep['eps_0.25']['mean_tiles_opened']:.2f} (all cert_valid=1.0)",
        flush=True,
    )

    # --- V2b: Live `SemanticEvidenceHeadV67.evaluate_3tier_and_lowrank` on `ChordV67` (64x64, dK=dV=64, m=16) ---
    seed_all(seed + 250)
    b_eval = 1 if smoke else 4
    model_v2 = v67.ChordV67(
        vocab=20, dim=64 if smoke else 256, depth=1 if smoke else 4, n_heads=2 if smoke else 4, max_len=128,
        window=16 if smoke else 24, chunk_size=16 if smoke else 32,
        enable_vision=True, patch_size=4, max_grid=32, vis_dim=128, vis_depth=1 if smoke else 2,
        vis_heads=4, n_summary_tokens=8,
        enable_semantic_head=True, semantic_k_reads=1 if smoke else 4, semantic_d_mem=64,
    ).to(device).eval()

    chart_b = sample_swapped_chart_batch(
        b_eval, grid_n=4, cell_px=16, device=device, rng=torch.Generator().manual_seed(seed + 251)
    )
    with torch.no_grad():
        x0, meta = model_v2.prepare_text_and_image(None, chart_b["imgs"], chart_b["suf"])
        state = model_v2.states_from_prepared(x0, meta)
        h_full = model_v2.norm_f((state.u + state.v) * 0.5)
        head_sweep: dict[str, Any] = {}
        for eps in eps_list:
            ev = model_v2.semantic_head.evaluate_3tier_and_lowrank(
                h_full,
                meta,
                query_pos=h_full.size(1) - 1,
                tile_size=4,
                eps_tol=eps,
                ranks=(None, 8, 4),
                include_zero_order=True,
                include_rail=True,
                batch_limit=b_eval,
            )
            assert ev["raw_page_kv_scalars"] == 2048
            assert ev["full_cov_scalars"] == 4096
            assert ev["modes"]["first_order_rank8"]["moment_scalars_per_page"] == 1024
            assert ev["modes"]["first_order_rank4"]["moment_scalars_per_page"] == 512
            for m_name, m_info in ev["modes"].items():
                assert m_info["cert_valid_rate"] == 1.0, f"V2b cert failed at eps={eps}/{m_name}: {m_info}"
                assert m_info["tol_satisfied_rate"] == 1.0, f"V2b tol failed at eps={eps}/{m_name}: {m_info}"
                nq_b = int(m_info["n_queries_evaluated"])
                if eps == 0.0 or m_info["mean_tiles_opened"] == 16.0:
                    if (
                        m_info["mean_cert_l2"] != 0.0
                        or m_info["mean_actual_l2"] != 0.0
                        or m_info["max_actual_l2"] != 0.0
                        or m_info["mean_tiles_opened"] != 16.0
                        or m_info["mean_records_read"] != 256.0
                        or m_info["tier_histogram"] != {"tier0": 0, "tier1": 0, "tier2": nq_b}
                    ):
                        raise ValueError(f"V2b canonical full/zero-tol opening violated at eps={eps}/{m_name}: {m_info}")
            head_sweep[f"eps_{eps}"] = ev
            print(
                f"  [V2b Head eps={eps:4.2f}] opened: ZO={ev['modes']['zero_order']['mean_tiles_opened']:5.2f} | "
                f"FO_full={ev['modes']['first_order_full']['mean_tiles_opened']:5.2f} | "
                f"FO_r8={ev['modes']['first_order_rank8']['mean_tiles_opened']:5.2f} | "
                f"FO_r4={ev['modes']['first_order_rank4']['mean_tiles_opened']:5.2f} (cert_valid=1.0)",
                flush=True,
            )

    # --- V2d: Lazy `build_index` + `query` latency benchmark ---
    lazy_bench = _bench_lazy_3tier_memory(
        instances, k_v8_list, tids_256, tau_val, u_val, m_bound, eps_list, device=device, smoke=smoke
    )

    del model_v2
    reset_peak_mem(device)
    out = {
        "config": {
            "d_k": dk,
            "d_v": dv,
            "records_per_page": m_per_page,
            "n_tiles": k_tiles,
            "n_patches": p_cnt,
            "raw_page_kv_scalars": raw_kv_scalars,
            "full_cov_scalars": full_cov_scalars,
            "eps_tolerances": list(eps_list),
            "n_controlled_instances": n_instances,
            "head_batch_limit": b_eval,
            "head_include_rail": True,
        },
        "storage_economics": storage_economics,
        "V2a_controlled_pages_64x64_m16": controlled_sweep,
        "V2b_semantic_head_v67": head_sweep,
        "V2c_independent_v8_cross_tier": indep_v8_sweep,
        "V2d_lazy_index_and_query_timing": lazy_bench,
    }
    if checkpoint_cb is not None:
        checkpoint_cb(out)
    return out


# ---------------------------------------------------------------------------
# Stage V3: Swapped-Chart T2b Head-to-Head + Guarded Arm + GAT 3-Tier Audit
# ---------------------------------------------------------------------------

def _run_v3_arm(
    *,
    arm_name: str,
    arch: str,
    gat_w: float,
    rms_floor_v: float,
    guard_gamma_v: float,
    template_v67: nn.Module,
    device: torch.device,
    smoke: bool,
    use_mk: bool,
    use_amp: bool,
    seed: int,
    grid_n: int,
    cell_px: int,
    img_sz: int,
    vocab: int,
    dim: int,
    depth: int,
    n_heads: int,
    vis_dim: int,
    vis_depth: int,
    vis_heads: int,
    n_summary: int,
    sem_k: int,
    sem_d: int,
    steps: int,
    batch_size: int,
    eval_batches: int,
    base_lr: float,
    base_wd: float,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, weakref.ref[nn.Module], weakref.ref[torch.optim.Optimizer]]:
    """Execute one isolated Stage V3 arm so all model/optimizer/tensor locals drop before VRAM reset."""
    def _build_arm():
        seed_all(seed + 77)
        if arch == "v67":
            m: nn.Module = v67.ChordV67(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=128,
                tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                n_protected_heads=1,
                enable_vision=True, img_channels=3, patch_size=4, max_grid=32,
                vis_dim=vis_dim, vis_depth=vis_depth, vis_heads=vis_heads, n_summary_tokens=n_summary,
                rail_gain_cap=0.04, tile_size=4, use_cuda_scan=use_mk,
                enable_semantic_head=True, semantic_k_reads=sem_k, semantic_d_mem=sem_d,
                semantic_page_size=16, semantic_open_pages=4,
            ).to(device)
            grps = m.optimizer_param_groups(base_lr=base_lr, base_wd=base_wd, use_mup=True)
            o: torch.optim.Optimizer = opt67.ChordATGOptim(
                grps, lr=base_lr, weight_decay=base_wd, mode="O6",
                polar_lr_scale=1.0, rms_floor=rms_floor_v, guard_gamma=guard_gamma_v,
                fast_mode=(device.type == "cuda" and use_mk),
            )
        else:
            m = v66.ChordV66(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=128,
                tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                n_protected_heads=1,
                enable_vision=True, img_channels=3, patch_size=4,
                vis_dim=vis_dim, vis_depth=vis_depth, vis_heads=vis_heads, n_summary_tokens=n_summary,
                enable_semantic_head=True, semantic_k_reads=sem_k, semantic_d_mem=sem_d,
                semantic_page_size=16, semantic_open_pages=4,
            ).to(device)
            grps = m.optimizer_param_groups(base_lr=base_lr, base_wd=base_wd, use_mup=True, use_polar=True)
            o = opt66.ChordClosPolarOptim(
                grps, lr=base_lr, weight_decay=base_wd, use_polar=True, ns_steps=7,
                polar_lr_scale=1.0, polar_rms_floor=0.0,
            )
        return m, o

    def _warmup_step(m, o, sc):
        wb = sample_swapped_chart_batch(
            batch_size, grid_n, cell_px, device, torch.Generator().manual_seed(seed + 99),
            include_eval_fields=False,
        )
        o.zero_grad(set_to_none=True)
        with amp_autocast(device, use_amp):
            if gat_w > 0.0 and isinstance(m, v67.ChordV67):
                x0w, mw = m.prepare_text_and_image(None, wb["imgs"], wb["suf"])
                sw = m.states_from_prepared(x0w, mw)
                lw = m.read(sw, positions=-1)
                glw, _ = m.semantic_head.compute_compactness_loss(
                    sw.u, mw, tile_size=4, anti_collapse_weight=0.1, return_stats=False,
                )
                loss_w = F.cross_entropy(lw.float(), wb["tgt"]) + gat_w * glw
            else:
                lw = m.forward_multimodal(None, wb["imgs"], wb["suf"], positions=-1)
                loss_w = F.cross_entropy(lw.float(), wb["tgt"])
        if sc is not None:
            sc.scale(loss_w).backward()
            sc.unscale_(o)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            sc.step(o)
            sc.update()
        else:
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            o.step()

    # Untimed precompile & cache warmup on CUDA before arm timing starts!
    warmup_cuda_arm(_build_arm, _warmup_step, device=device, use_mk=use_mk, use_amp=use_amp, warmup_steps=2)

    model, optim = _build_arm()
    model_ref = weakref.ref(model)
    opt_ref = weakref.ref(optim)
    init_sync = copy_shared_initial_weights(template_v67, model)
    eff_groups = collect_effective_group_lrs(optim, base_lr)
    if arch == "v67" and not smoke:
        assert sum(p.numel() for p in model.parameters()) == 1364556
    elif arch == "v66" and not smoke:
        assert sum(p.numel() for p in model.parameters()) == 1729100

    mk_on, mk_counts = False, {}
    scaler = make_grad_scaler(device, use_amp)
    rng = torch.Generator().manual_seed(seed + 3001)
    last_ce_t: torch.Tensor | None = None
    last_gat_t: torch.Tensor | None = None
    train_loss_fin_t = torch.tensor(True, device=device, dtype=torch.bool)
    step_calls = 0

    try:
        mk_on, mk_counts = enable_megakernel(model, optim, use_mk=use_mk, device=device, fast_train=True)
        sync_device(device)
        reset_peak_mem(device)
        t0 = time.perf_counter()

        with _StepCallCounter(optim, dispatch_counts=mk_counts.get("backend_dispatch_counts")) as step_ctr:
            for step in range(steps):
                set_scheduled_lr(optim, cosine_lr(step, steps, base_lr, max(2, steps // 10)))
                batch = sample_swapped_chart_batch(
                    batch_size, grid_n, cell_px, device, rng,
                    include_eval_fields=False,
                )
                optim.zero_grad(set_to_none=True)
                with amp_autocast(device, use_amp):
                    if gat_w > 0.0 and isinstance(model, v67.ChordV67):
                        x0, meta = model.prepare_text_and_image(None, batch["imgs"], batch["suf"])
                        state = model.states_from_prepared(x0, meta)
                        logits = model.read(state, positions=-1)
                        ce_loss = F.cross_entropy(logits.float(), batch["tgt"])
                        gat_loss, _ = model.semantic_head.compute_compactness_loss(
                            state.u, meta, tile_size=4, anti_collapse_weight=0.1, return_stats=False,
                        )
                        loss = ce_loss + gat_w * gat_loss
                        last_gat_t = gat_loss.detach()
                        train_loss_fin_t = train_loss_fin_t & torch.isfinite(ce_loss.detach()) & torch.isfinite(gat_loss.detach())
                    else:
                        logits = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1)
                        ce_loss = F.cross_entropy(logits.float(), batch["tgt"])
                        loss = ce_loss
                        train_loss_fin_t = train_loss_fin_t & torch.isfinite(ce_loss.detach())
                    last_ce_t = ce_loss.detach()
                    train_loss_fin_t = train_loss_fin_t & torch.isfinite(loss.detach())

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optim)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optim)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optim.step()
            step_calls = step_ctr.calls

        sync_device(device)
        train_sec = time.perf_counter() - t0
        vram = peak_mem_mb(device)
    finally:
        disable_megakernel(model, optim, mk_on)

    all_train_losses_finite = bool(train_loss_fin_t.item())
    final_train_ce = float(last_ce_t.item()) if last_ce_t is not None else 0.0
    final_train_gat = float(last_gat_t.item()) if last_gat_t is not None else None
    grad_activity = count_final_step_grad_activity(model)
    step_acct = collect_step_accounting(optim, steps, step_calls)
    if mk_on and step_acct["optimizer_committed_steps"] > 0:
        disp = mk_counts.get("backend_dispatch_counts", {})
        assert sum(disp.values()) > 0, f"Fused CUDA optimizer backend never dispatched: {mk_counts}"
    opt_stats = collect_optimizer_state_stats(optim)
    rn_max = rail_norm_max_abs(model)
    ng_max = non_rail_norm_gain_max_abs(model)

    if arch == "v67":
        assert opt_stats["adamw_groups"] == 0, f"Expected 0 AdamW groups: {opt_stats}"
        assert opt_stats["total_persistent_bytes"] == 4 * opt_stats["allocated_params"], opt_stats
        if not smoke:
            assert opt_stats["allocated_params"] == 1364556, opt_stats
            assert opt_stats["total_persistent_bytes"] == 5458224, opt_stats
        if guard_gamma_v > 0.0:
            assert opt_stats["guard_checks"] > 0, f"Guarded arm executed 0 guard checks: {opt_stats}"
        assert rn_max is not None and rn_max <= 0.04, f"rail_norm cap violated: {rn_max!r} > 0.04"
        assert ng_max is not None and ng_max <= 4.0, f"V3 norm_box_bound cap violated: {ng_max!r} > 4.0"

    # Clean post-training validation (megakernel disabled -> exact FP64 weights & provenance!)
    model.eval()
    erng = torch.Generator().manual_seed(seed + 7777)
    tot = corr = corr_swap = both_flip = 0
    val_ce_sum = 0.0
    ev_accum: list[dict[str, Any]] = []
    with torch.no_grad():
        for _ in range(eval_batches):
            batch = sample_swapped_chart_batch(
                batch_size, grid_n, cell_px, device, erng,
                include_eval_fields=True,
            )
            with amp_autocast(device, use_amp):
                la, aux = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1, return_aux=True)
                lb = model.forward_multimodal(None, batch["imgs_swap"], batch["suf"], positions=-1)
            val_ce_sum += float(F.cross_entropy(la.float(), batch["tgt"], reduction="sum").item())
            ok_a = (la.argmax(dim=-1) == batch["tgt"])
            ok_b = (lb.argmax(dim=-1) == batch["tgt_swap"])
            corr += int(ok_a.sum().item())
            corr_swap += int(ok_b.sum().item())
            both_flip += int((ok_a & ok_b).sum().item())
            tot += int(batch["tgt"].numel())
            ev_m = compute_evidence_metrics_batch(aux, batch["cell_patch_mask"], ok_a)
            if ev_m is not None:
                ev_accum.append(ev_m)

    # Post-training `evaluate_3tier_and_lowrank` & page-radius audit for Guarded No-GAT vs Guarded GAT ChordV67 arms
    post_geom: dict[str, Any] | None = None
    post_3tier: dict[str, Any] | None = None
    if isinstance(model, v67.ChordV67) and arm_name in ("ChordV67_ATG_O6_Guarded", "ChordV67_ATG_O6_GAT_Guarded"):
        audit_rng = torch.Generator().manual_seed(seed + 7999)
        audit_bs = 1 if smoke else 8
        audit_batch = sample_swapped_chart_batch(
            audit_bs, grid_n, cell_px, device, audit_rng, include_eval_fields=False
        )
        with torch.no_grad():
            x0_a, meta_a = model.prepare_text_and_image(None, audit_batch["imgs"], audit_batch["suf"])
            st_a = model.states_from_prepared(x0_a, meta_a)
            h_a = model.norm_f((st_a.u + st_a.v) * 0.5)
            _, geom_stats = model.semantic_head.compute_compactness_loss(
                h_a, meta_a, tile_size=4, anti_collapse_weight=0.1, return_stats=True,
            )
            post_geom = {k: round(float(v), 6) for k, v in geom_stats.items()}
            eps_audit = (0.5, 0.25) if smoke else (0.5, 0.25, 0.1, 0.05)
            arm_3t: dict[str, Any] = {}
            for eps in eps_audit:
                ev3 = model.semantic_head.evaluate_3tier_and_lowrank(
                    h_a, meta_a, query_pos=h_a.size(1) - 1,
                    tile_size=4, eps_tol=eps, ranks=(None, 8, 4),
                    include_zero_order=True, include_rail=True, batch_limit=audit_bs,
                )
                nt_v3 = int(ev3["n_tiles"])
                nr_v3 = nt_v3 * int(ev3["records_per_page"])
                for m_name, m_info in ev3["modes"].items():
                    assert m_info["cert_valid_rate"] == 1.0, f"V3 {arm_name} cert failed: {m_info}"
                    assert m_info["tol_satisfied_rate"] == 1.0, f"V3 {arm_name} tol failed: {m_info}"
                    nq_v3 = int(m_info["n_queries_evaluated"])
                    if eps == 0.0 or m_info["mean_tiles_opened"] == float(nt_v3):
                        if (
                            m_info["mean_cert_l2"] != 0.0
                            or m_info["mean_actual_l2"] != 0.0
                            or m_info["max_actual_l2"] != 0.0
                            or m_info["mean_tiles_opened"] != float(nt_v3)
                            or m_info["mean_records_read"] != float(nr_v3)
                            or m_info["tier_histogram"] != {"tier0": 0, "tier1": 0, "tier2": nq_v3}
                        ):
                            raise ValueError(
                                f"V3 {arm_name} canonical full opening violated at eps={eps}/{m_name}: {m_info}"
                            )
                arm_3t[f"eps_{eps}"] = ev3
            post_3tier = arm_3t

    val_ce_loss = val_ce_sum / max(1, tot)
    fin_report = check_all_finite(
        model, optim, final_train_ce, final_train_gat, val_ce_loss,
        all_train_losses_finite=all_train_losses_finite,
    )
    macs = call_estimate_macs_v67(model, seq_len=n_summary + 5, img_hw=(img_sz, img_sz), query_len=1)
    ms_per_step = train_sec * 1000.0 / max(1, steps)
    samples_per_sec = (batch_size * steps) / max(1e-6, train_sec)
    arm_res: dict[str, Any] = {
        **count_model_params(model, multimodal=True),
        "grad_activity_final_step": grad_activity,
        "shared_init_weights": init_sync,
        "macs": macs,
        "megakernel_enabled": mk_on,
        "megakernel_patch_counts": mk_counts,
        "guard_enabled": bool(guard_gamma_v > 0.0 and rms_floor_v > 0.0),
        "rms_floor": rms_floor_v,
        "guard_gamma": guard_gamma_v,
        "gat_weight": gat_w,
        "effective_optimizer_groups": eff_groups,
        "train_sec": round(train_sec, 2),
        "ms_per_step": round(ms_per_step, 2),
        "samples_per_sec": round(samples_per_sec, 1),
        **step_acct,
        "final_train_ce": round(final_train_ce, 4),
        "final_train_gat": round(final_train_gat, 4) if final_train_gat is not None else None,
        "val_ce_loss": round(val_ce_loss, 4),
        "val_acc": round(corr / max(1, tot), 4),
        "swap_acc": round(corr_swap / max(1, tot), 4),
        "counterfactual_both_acc": round(both_flip / max(1, tot), 4),
        **aggregate_evidence_metrics(ev_accum, "cell"),
        "peak_vram_mb": round(vram, 2),
        "rail_norm_max_abs": rn_max,
        "optimizer_state": opt_stats,
        "finiteness": fin_report,
        "all_finite": fin_report["all_finite"],
    }
    if post_geom is not None and post_3tier is not None:
        arm_res["post_train_page_geometry"] = post_geom
        arm_res["post_train_3tier_lowrank"] = post_3tier
    print(
        f"  {arm_name:30s} | acc={arm_res['val_acc']:.4f} | ce={arm_res['val_ce_loss']:.4f} | "
        f"swap_both={arm_res['counterfactual_both_acc']:.4f} | ms/step={arm_res['ms_per_step']:6.2f} | "
        f"opt_B={opt_stats['total_persistent_bytes']:,} | g_rst={opt_stats.get('guard_restarts', 0)} | "
        f"rail_max={f'{rn_max:.6f}' if rn_max is not None else 'None'} | VRAM={vram:6.1f}MB",
        flush=True,
    )
    return arm_res, post_geom, post_3tier, model_ref, opt_ref


def run_stage_v3(
    device: torch.device,
    *,
    smoke: bool,
    use_mk: bool,
    seed: int,
    checkpoint_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    print("\n=== STAGE V3: Swapped-Chart T2b Head-to-Head (Unguarded O6, Guarded O6, O6+GAT, v6.6 Polar) ===", flush=True)
    grid_n = 4
    cell_px = 8 if smoke else 16
    img_sz = grid_n * cell_px
    n_patches = (img_sz // 4) ** 2
    vocab = 2 + grid_n + 1 + grid_n + 1 + 8  # 20
    dim = 64 if smoke else 256
    depth = 2 if smoke else 4
    n_heads = 2 if smoke else 4
    vis_dim = 64 if smoke else 128
    vis_depth = 1 if smoke else 2
    vis_heads = 2 if smoke else 4
    n_summary = 4 if smoke else 8
    sem_k = 2 if smoke else 4
    sem_d = 32 if smoke else 64
    steps = 12 if smoke else 1600
    batch_size = 2 if smoke else 64
    eval_batches = 1 if smoke else 16
    use_amp = (device.type == "cuda")
    gat_weight_val = 0.05
    base_lr = 1.5e-3
    base_wd = 0.01

    # Canonical shared-weight template so ALL arms start from bit-identical common parameters!
    seed_all(seed + 77)
    template_v67 = v67.ChordV67(
        vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=128,
        tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
        n_protected_heads=1,
        enable_vision=True, img_channels=3, patch_size=4, max_grid=32,
        vis_dim=vis_dim, vis_depth=vis_depth, vis_heads=vis_heads, n_summary_tokens=n_summary,
        rail_gain_cap=0.04, tile_size=4, use_cuda_scan=use_mk,
        enable_semantic_head=True, semantic_k_reads=sem_k, semantic_d_mem=sem_d,
        semantic_page_size=16, semantic_open_pages=4,
    )
    if not smoke:
        assert sum(p.numel() for p in template_v67.parameters()) == 1364556

    # (arm_name, arch, gat_weight, rms_floor, guard_gamma)
    arms = [
        ("ChordV67_ATG_O6_Unguarded", "v67", 0.0, 0.0, 0.0),
        ("ChordV67_ATG_O6_Guarded", "v67", 0.0, 1e-4, 0.1),
        ("ChordV67_ATG_O6_GAT_Guarded", "v67", gat_weight_val, 1e-4, 0.1),
        ("ChordV66_Polar", "v66", 0.0, 0.0, 0.0),
    ]
    out: dict[str, Any] = {
        "config": {
            "grid_n": grid_n,
            "cell_px": cell_px,
            "img_size": img_sz,
            "n_fine_patches": n_patches,
            "n_summary": n_summary,
            "dim": dim,
            "depth": depth,
            "vis_dim": vis_dim,
            "vis_depth": vis_depth,
            "steps": steps,
            "batch_size": batch_size,
            "eval_batches": eval_batches,
            "base_lr": base_lr,
            "base_wd": base_wd,
            "polar_lr_scale_matched": 1.0,
            "gat_weight": gat_weight_val,
            "guarded_rms_floor": 1e-4,
            "guarded_gamma": 0.1,
            "use_megakernel": use_mk,
            "smoke": smoke,
        }
    }

    post_3tier_by_arm: dict[str, Any] = {}
    post_geom_by_arm: dict[str, Any] = {}

    for arm_name, arch, gat_w, rms_floor_v, guard_gamma_v in arms:
        arm_res, post_geom, post_3tier, model_ref, opt_ref = _run_v3_arm(
            arm_name=arm_name, arch=arch, gat_w=gat_w, rms_floor_v=rms_floor_v, guard_gamma_v=guard_gamma_v,
            template_v67=template_v67, device=device, smoke=smoke, use_mk=use_mk, use_amp=use_amp, seed=seed,
            grid_n=grid_n, cell_px=cell_px, img_sz=img_sz, vocab=vocab, dim=dim, depth=depth, n_heads=n_heads,
            vis_dim=vis_dim, vis_depth=vis_depth, vis_heads=vis_heads, n_summary=n_summary,
            sem_k=sem_k, sem_d=sem_d, steps=steps, batch_size=batch_size, eval_batches=eval_batches,
            base_lr=base_lr, base_wd=base_wd,
        )
        reset_peak_mem(device)
        assert opt_ref() is None, f"V3 arm {arm_name!r} optimizer leaked past cleanup!"
        assert model_ref() is None, f"V3 arm {arm_name!r} model leaked past cleanup!"
        out[arm_name] = arm_res
        if post_geom is not None and post_3tier is not None:
            post_geom_by_arm[arm_name] = post_geom
            post_3tier_by_arm[arm_name] = post_3tier
        if checkpoint_cb is not None:
            checkpoint_cb(out)

    del template_v67
    out["split_integrity"] = _audit_t2b_split_overlap(steps, eval_batches, batch_size, grid_n, seed)

    # Guarded vs Unguarded overhead summary
    if "ChordV67_ATG_O6_Unguarded" in out and "ChordV67_ATG_O6_Guarded" in out:
        u_arm = out["ChordV67_ATG_O6_Unguarded"]
        g_arm = out["ChordV67_ATG_O6_Guarded"]
        overhead_pct = 100.0 * (g_arm["ms_per_step"] / max(1e-6, u_arm["ms_per_step"]) - 1.0)
        out["guarded_vs_unguarded_summary"] = {
            "unguarded_ms_per_step": u_arm["ms_per_step"],
            "guarded_ms_per_step": g_arm["ms_per_step"],
            "throughput_overhead_pct": round(overhead_pct, 2),
            "guard_checks": g_arm["optimizer_state"]["guard_checks"],
            "guard_restarts": g_arm["optimizer_state"]["guard_restarts"],
            "guard_restart_rate": g_arm["optimizer_state"]["guard_restart_rate"],
            "unguarded_val_acc": u_arm["val_acc"],
            "guarded_val_acc": g_arm["val_acc"],
        }

    # Side-by-side ceteris paribus Guarded GAT vs Guarded No-GAT post-training page radii & opened tiles
    if "ChordV67_ATG_O6_Guarded" in post_geom_by_arm and "ChordV67_ATG_O6_GAT_Guarded" in post_geom_by_arm:
        g_base = post_geom_by_arm["ChordV67_ATG_O6_Guarded"]
        g_gat = post_geom_by_arm["ChordV67_ATG_O6_GAT_Guarded"]
        t_base = post_3tier_by_arm["ChordV67_ATG_O6_Guarded"]
        t_gat = post_3tier_by_arm["ChordV67_ATG_O6_GAT_Guarded"]
        eps_summary: dict[str, Any] = {}
        for eps_key in t_base:
            eps_summary[eps_key] = {}
            for m_name in t_base[eps_key]["modes"]:
                mb = t_base[eps_key]["modes"][m_name]
                mg = t_gat[eps_key]["modes"][m_name]
                eps_summary[eps_key][m_name] = {
                    "nogat_mean_tiles_opened": mb["mean_tiles_opened"],
                    "gat_mean_tiles_opened": mg["mean_tiles_opened"],
                    "tiles_saved_by_gat": round(mb["mean_tiles_opened"] - mg["mean_tiles_opened"], 3),
                    "nogat_mean_cert_l2": mb["mean_cert_l2"],
                    "gat_mean_cert_l2": mg["mean_cert_l2"],
                }
        out["gat_vs_nogat_comparison"] = {
            "nogat_arm": "ChordV67_ATG_O6_Guarded",
            "gat_arm": "ChordV67_ATG_O6_GAT_Guarded",
            "nogat_mean_page_radius": g_base["mean_page_radius"],
            "gat_mean_page_radius": g_gat["mean_page_radius"],
            "page_radius_reduction_ratio": round(g_base["mean_page_radius"] / max(1e-8, g_gat["mean_page_radius"]), 3),
            "nogat_compact_r2": g_base["compact_r2"],
            "gat_compact_r2": g_gat["compact_r2"],
            "by_eps_and_mode": eps_summary,
        }
        print(
            f"  [V3 GAT Audit] mean_page_radius: {g_base['mean_page_radius']:.4f} -> "
            f"{g_gat['mean_page_radius']:.4f} ({out['gat_vs_nogat_comparison']['page_radius_reduction_ratio']:.2f}x)",
            flush=True,
        )
    if checkpoint_cb is not None:
        checkpoint_cb(out)
    return out


# ---------------------------------------------------------------------------
# Stage V4: Real HF `uoft-cs/cifar10` 2x2 Mosaic T2c (1,200 steps full / 12 smoke)
# ---------------------------------------------------------------------------

def _run_v4_arm(
    *,
    arm_name: str,
    arch: str,
    template_v67: nn.Module,
    tr_x: torch.Tensor,
    tr_idx: list[torch.Tensor],
    te_x: torch.Tensor,
    te_idx: list[torch.Tensor],
    device: torch.device,
    smoke: bool,
    use_mk: bool,
    use_amp: bool,
    seed: int,
    img_sz: int,
    vocab: int,
    dim: int,
    depth: int,
    n_heads: int,
    vis_dim: int,
    vis_depth: int,
    vis_heads: int,
    n_summary: int,
    sem_k: int,
    sem_d: int,
    steps: int,
    batch_size: int,
    eval_batches: int,
    base_lr: float,
    base_wd: float,
) -> tuple[dict[str, Any], weakref.ref[nn.Module], weakref.ref[torch.optim.Optimizer]]:
    """Execute one isolated Stage V4 arm so all model/optimizer/tensor locals drop before VRAM reset."""
    def _build_arm():
        seed_all(seed + 101)
        if arch == "v67":
            m: nn.Module = v67.ChordV67(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=128,
                tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                n_protected_heads=1,
                enable_vision=True, img_channels=3, patch_size=4, max_grid=32,
                vis_dim=vis_dim, vis_depth=vis_depth, vis_heads=vis_heads, n_summary_tokens=n_summary,
                rail_gain_cap=0.04, tile_size=4, use_cuda_scan=use_mk,
                enable_semantic_head=True, semantic_k_reads=sem_k, semantic_d_mem=sem_d,
                semantic_page_size=16, semantic_open_pages=4,
            ).to(device)
            grps = m.optimizer_param_groups(base_lr=base_lr, base_wd=base_wd, use_mup=True)
            o: torch.optim.Optimizer = opt67.ChordATGOptim(
                grps, lr=base_lr, weight_decay=base_wd, mode="O6",
                polar_lr_scale=1.0, rms_floor=0.0, guard_gamma=0.0,
                fast_mode=(device.type == "cuda" and use_mk),
            )
        else:
            m = v66.ChordV66(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=128,
                tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                n_protected_heads=1,
                enable_vision=True, img_channels=3, patch_size=4,
                vis_dim=vis_dim, vis_depth=vis_depth, vis_heads=vis_heads, n_summary_tokens=n_summary,
                enable_semantic_head=True, semantic_k_reads=sem_k, semantic_d_mem=sem_d,
                semantic_page_size=16, semantic_open_pages=4,
            ).to(device)
            grps = m.optimizer_param_groups(base_lr=base_lr, base_wd=base_wd, use_mup=True, use_polar=True)
            o = opt66.ChordClosPolarOptim(
                grps, lr=base_lr, weight_decay=base_wd, use_polar=True, ns_steps=7,
                polar_lr_scale=1.0, polar_rms_floor=0.0,
            )
        return m, o

    def _warmup_step(m, o, sc):
        wb = sample_cifar_mosaic_batch(
            tr_x, tr_idx, batch_size, device, torch.Generator().manual_seed(seed + 44),
            augment=True, include_eval_fields=False,
        )
        o.zero_grad(set_to_none=True)
        with amp_autocast(device, use_amp):
            lw = m.forward_multimodal(None, wb["imgs"], wb["suf"], positions=-1)
            loss_w = F.cross_entropy(lw.float(), wb["tgt"])
        if sc is not None:
            sc.scale(loss_w).backward()
            sc.unscale_(o)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            sc.step(o)
            sc.update()
        else:
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            o.step()

    warmup_cuda_arm(_build_arm, _warmup_step, device=device, use_mk=use_mk, use_amp=use_amp, warmup_steps=2)

    model, optim = _build_arm()
    model_ref = weakref.ref(model)
    opt_ref = weakref.ref(optim)
    init_sync = copy_shared_initial_weights(template_v67, model)
    eff_groups = collect_effective_group_lrs(optim, base_lr)

    mk_on, mk_counts = False, {}
    scaler = make_grad_scaler(device, use_amp)
    rng = torch.Generator().manual_seed(seed + 4001)
    last_loss_t: torch.Tensor | None = None
    train_loss_fin_t = torch.tensor(True, device=device, dtype=torch.bool)
    step_calls = 0

    try:
        mk_on, mk_counts = enable_megakernel(model, optim, use_mk=use_mk, device=device, fast_train=True)
        sync_device(device)
        reset_peak_mem(device)
        t0 = time.perf_counter()

        with _StepCallCounter(optim, dispatch_counts=mk_counts.get("backend_dispatch_counts")) as step_ctr:
            for step in range(steps):
                set_scheduled_lr(optim, cosine_lr(step, steps, base_lr, max(2, steps // 10)))
                batch = sample_cifar_mosaic_batch(
                    tr_x, tr_idx, batch_size, device, rng, augment=True, include_eval_fields=False
                )
                optim.zero_grad(set_to_none=True)
                with amp_autocast(device, use_amp):
                    logits = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1)
                    loss = F.cross_entropy(logits.float(), batch["tgt"])
                    last_loss_t = loss.detach()
                    train_loss_fin_t = train_loss_fin_t & torch.isfinite(last_loss_t)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optim)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optim)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optim.step()
            step_calls = step_ctr.calls

        sync_device(device)
        train_sec = time.perf_counter() - t0
        vram = peak_mem_mb(device)
    finally:
        disable_megakernel(model, optim, mk_on)

    all_train_losses_finite = bool(train_loss_fin_t.item())
    final_train_loss = float(last_loss_t.item()) if last_loss_t is not None else 0.0
    grad_activity = count_final_step_grad_activity(model)
    step_acct = collect_step_accounting(optim, steps, step_calls)
    if mk_on and step_acct["optimizer_committed_steps"] > 0:
        disp = mk_counts.get("backend_dispatch_counts", {})
        assert sum(disp.values()) > 0, f"Fused CUDA optimizer backend never dispatched: {mk_counts}"
    opt_stats = collect_optimizer_state_stats(optim)
    rn_max = rail_norm_max_abs(model)
    ng_max = non_rail_norm_gain_max_abs(model)
    if arch == "v67":
        assert opt_stats["adamw_groups"] == 0, opt_stats
        assert opt_stats["total_persistent_bytes"] == 4 * opt_stats["allocated_params"], opt_stats
        assert rn_max is not None and rn_max <= 0.04, f"rail_norm cap violated: {rn_max!r} > 0.04"
        assert ng_max is not None and ng_max <= 4.0, f"V4 norm_box_bound cap violated: {ng_max!r} > 4.0"

    model.eval()
    erng = torch.Generator().manual_seed(seed + 8888)
    tot = corr = q0_tot = q0_corr = q1_tot = q1_corr = 0
    val_ce_sum = 0.0
    ev_accum: list[dict[str, Any]] = []
    with torch.no_grad():
        for _ in range(eval_batches):
            batch = sample_cifar_mosaic_batch(
                te_x, te_idx, batch_size, device, erng, augment=False, include_eval_fields=True
            )
            with amp_autocast(device, use_amp):
                lg, aux = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1, return_aux=True)
            val_ce_sum += float(F.cross_entropy(lg.float(), batch["tgt"], reduction="sum").item())
            ok = (lg.argmax(dim=-1) == batch["tgt"])
            qt = batch["qtype"]
            corr += int(ok.sum().item())
            tot += int(ok.numel())
            m0, m1 = (qt == 0), (qt == 1)
            q0_corr += int((ok & m0).sum().item())
            q0_tot += int(m0.sum().item())
            q1_corr += int((ok & m1).sum().item())
            q1_tot += int(m1.sum().item())
            ev_m = compute_evidence_metrics_batch(aux, batch["quad_patch_mask"], ok)
            if ev_m is not None:
                ev_accum.append(ev_m)

    val_ce_loss = val_ce_sum / max(1, tot)
    fin_report = check_all_finite(
        model, optim, final_train_loss, val_ce_loss,
        all_train_losses_finite=all_train_losses_finite,
    )
    macs = call_estimate_macs_v67(model, seq_len=n_summary + 3, img_hw=(img_sz, img_sz), query_len=1)
    arm_res = {
        **count_model_params(model, multimodal=True),
        "grad_activity_final_step": grad_activity,
        "shared_init_weights": init_sync,
        "macs": macs,
        "megakernel_enabled": mk_on,
        "megakernel_patch_counts": mk_counts,
        "guard_enabled": False,
        "rms_floor": 0.0,
        "guard_gamma": 0.0,
        "effective_optimizer_groups": eff_groups,
        "train_sec": round(train_sec, 2),
        "ms_per_step": round(train_sec * 1000.0 / max(1, steps), 2),
        "samples_per_sec": round((batch_size * steps) / max(1e-6, train_sec), 1),
        **step_acct,
        "final_train_loss": round(final_train_loss, 4),
        "val_ce_loss": round(val_ce_loss, 4),
        "val_acc": round(corr / max(1, tot), 4),
        "quad2cls_acc": round(q0_corr / max(1, q0_tot), 4),
        "cls2quad_acc": round(q1_corr / max(1, q1_tot), 4),
        **aggregate_evidence_metrics(ev_accum, "quad"),
        "peak_vram_mb": round(vram, 2),
        "rail_norm_max_abs": rn_max,
        "optimizer_state": opt_stats,
        "finiteness": fin_report,
        "all_finite": fin_report["all_finite"],
    }
    print(
        f"  {arm_name:26s} | acc={arm_res['val_acc']:.4f} (Q->C={arm_res['quad2cls_acc']:.3f}, "
        f"C->Q={arm_res['cls2quad_acc']:.3f}) | ce={arm_res['val_ce_loss']:.4f} | "
        f"ms/step={arm_res['ms_per_step']:6.2f} | opt_B={opt_stats['total_persistent_bytes']:,} | VRAM={vram:6.1f}MB",
        flush=True,
    )
    return arm_res, model_ref, opt_ref


def run_stage_v4(
    device: torch.device,
    *,
    smoke: bool,
    use_mk: bool,
    seed: int,
    data_dir: Path,
    allow_synthetic_fallback: bool = False,
    checkpoint_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    print("\n=== STAGE V4: Real CIFAR-10 2x2 Mosaic T2c (ChordV67 O6 vs ChordV66 Polar) ===", flush=True)
    tr_x, tr_y, te_x, te_y, source, split_meta = load_cifar10_tensors(
        data_dir, smoke=smoke, seed=seed, allow_synthetic_fallback=allow_synthetic_fallback
    )
    tr_idx = _build_class_index(tr_y, 10)
    te_idx = _build_class_index(te_y, 10)
    img_sz = 2 * int(tr_x.size(2))
    n_patches = (img_sz // 4) ** 2

    vocab = 17
    dim = 64 if smoke else 256
    depth = 2 if smoke else 4
    n_heads = 2 if smoke else 4
    vis_dim = 64 if smoke else 128
    vis_depth = 1 if smoke else 2
    vis_heads = 2 if smoke else 4
    n_summary = 4 if smoke else 16
    sem_k = 2 if smoke else 4
    sem_d = 32 if smoke else 64
    steps = 12 if smoke else 1200
    batch_size = 2 if smoke else 64
    eval_batches = 1 if smoke else 20
    use_amp = (device.type == "cuda")
    base_lr = 1.5e-3
    base_wd = 0.01

    seed_all(seed + 101)
    template_v67 = v67.ChordV67(
        vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=128,
        tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
        n_protected_heads=1,
        enable_vision=True, img_channels=3, patch_size=4, max_grid=32,
        vis_dim=vis_dim, vis_depth=vis_depth, vis_heads=vis_heads, n_summary_tokens=n_summary,
        rail_gain_cap=0.04, tile_size=4, use_cuda_scan=use_mk,
        enable_semantic_head=True, semantic_k_reads=sem_k, semantic_d_mem=sem_d,
        semantic_page_size=16, semantic_open_pages=4,
    )

    out: dict[str, Any] = {
        "config": {
            "dataset_source": source,
            "split_integrity": split_meta,
            "img_size": img_sz,
            "n_fine_patches": n_patches,
            "n_summary": n_summary,
            "dim": dim,
            "depth": depth,
            "steps": steps,
            "batch_size": batch_size,
            "eval_batches": eval_batches,
            "base_lr": base_lr,
            "base_wd": base_wd,
            "polar_lr_scale_matched": 1.0,
            "augment": True,
            "use_megakernel": use_mk,
            "smoke": smoke,
        }
    }

    for arm_name, arch in (("ChordV67_ATG_O6_Unguarded", "v67"), ("ChordV66_Polar", "v66")):
        arm_res, model_ref, opt_ref = _run_v4_arm(
            arm_name=arm_name, arch=arch, template_v67=template_v67,
            tr_x=tr_x, tr_idx=tr_idx, te_x=te_x, te_idx=te_idx,
            device=device, smoke=smoke, use_mk=use_mk, use_amp=use_amp, seed=seed,
            img_sz=img_sz, vocab=vocab, dim=dim, depth=depth, n_heads=n_heads,
            vis_dim=vis_dim, vis_depth=vis_depth, vis_heads=vis_heads, n_summary=n_summary,
            sem_k=sem_k, sem_d=sem_d, steps=steps, batch_size=batch_size, eval_batches=eval_batches,
            base_lr=base_lr, base_wd=base_wd,
        )
        reset_peak_mem(device)
        assert opt_ref() is None, f"V4 arm {arm_name!r} optimizer leaked past cleanup!"
        assert model_ref() is None, f"V4 arm {arm_name!r} model leaked past cleanup!"
        out[arm_name] = arm_res
        if checkpoint_cb is not None:
            checkpoint_cb(out)

    del template_v67
    return out


# ---------------------------------------------------------------------------
# Stage V5: TinyStories T3 (1,500 steps) + Collision-Free MQAR Recall Sanity
# ---------------------------------------------------------------------------

def _run_v5_tinystories_arm(
    *,
    arm_name: str,
    arch: str,
    template_ts: nn.Module,
    ts_tr: torch.Tensor,
    ts_va: torch.Tensor,
    device: torch.device,
    smoke: bool,
    use_mk: bool,
    use_amp: bool,
    seed: int,
    dim: int,
    depth_ts: int,
    n_heads: int,
    sem_k: int,
    sem_d: int,
    ts_len: int,
    ts_steps: int,
    ts_bs: int,
    base_lr_ts: float,
    base_wd: float,
) -> tuple[dict[str, Any], weakref.ref[nn.Module], weakref.ref[torch.optim.Optimizer]]:
    """Execute one isolated Stage V5 TinyStories arm so all locals drop before VRAM reset."""
    def _build_ts():
        seed_all(seed + 616)
        if arch == "v67":
            m: nn.Module = v67.ChordV67(
                vocab=256, dim=dim, depth=depth_ts, n_heads=n_heads, max_len=ts_len + 16,
                tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                n_protected_heads=1,
                enable_vision=False, enable_semantic_head=True,
                semantic_k_reads=sem_k, semantic_d_mem=sem_d,
            ).to(device)
            grps = m.optimizer_param_groups(base_lr=base_lr_ts, base_wd=base_wd, use_mup=True)
            o: torch.optim.Optimizer = opt67.ChordATGOptim(
                grps, lr=base_lr_ts, weight_decay=base_wd, mode="O6",
                polar_lr_scale=1.0, rms_floor=0.0, guard_gamma=0.0,
                fast_mode=(device.type == "cuda" and use_mk),
            )
        else:
            m = v66.ChordV66(
                vocab=256, dim=dim, depth=depth_ts, n_heads=n_heads, max_len=ts_len + 16,
                tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                n_protected_heads=1,
                enable_vision=False, enable_semantic_head=True,
                semantic_k_reads=sem_k, semantic_d_mem=sem_d,
            ).to(device)
            grps = m.optimizer_param_groups(base_lr=base_lr_ts, base_wd=base_wd, use_mup=True, use_polar=True)
            o = opt66.ChordClosPolarOptim(
                grps, lr=base_lr_ts, weight_decay=base_wd, use_polar=True, ns_steps=7,
                polar_lr_scale=1.0, polar_rms_floor=0.0,
            )
        return m, o

    def _warmup_ts(m, o, sc):
        seq_w = to_device_async(ts_tr[:ts_bs], device)
        o.zero_grad(set_to_none=True)
        with amp_autocast(device, use_amp):
            lgw = m(seq_w[:, :-1])
            loss_w = F.cross_entropy(lgw.float().reshape(-1, 256), seq_w[:, 1:].reshape(-1))
        if sc is not None:
            sc.scale(loss_w).backward()
            sc.unscale_(o)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            sc.step(o)
            sc.update()
        else:
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            o.step()

    warmup_cuda_arm(_build_ts, _warmup_ts, device=device, use_mk=use_mk, use_amp=use_amp, warmup_steps=2)

    model, optim = _build_ts()
    model_ref = weakref.ref(model)
    opt_ref = weakref.ref(optim)
    init_sync = copy_shared_initial_weights(template_ts, model)
    assert init_sync["unshared_params_in_arm"] == 0, f"Pure-text v67/v66 should share 100% initial weights: {init_sync}"
    eff_groups = collect_effective_group_lrs(optim, base_lr_ts)

    mk_on, mk_counts = False, {}
    scaler = make_grad_scaler(device, use_amp)
    rng = torch.Generator().manual_seed(seed + 6161)
    last_loss_t: torch.Tensor | None = None
    train_loss_fin_t = torch.tensor(True, device=device, dtype=torch.bool)
    step_calls = 0

    try:
        mk_on, mk_counts = enable_megakernel(model, optim, use_mk=use_mk, device=device, fast_train=True)
        sync_device(device)
        reset_peak_mem(device)
        t0 = time.perf_counter()

        with _StepCallCounter(optim, dispatch_counts=mk_counts.get("backend_dispatch_counts")) as step_ctr:
            for step in range(ts_steps):
                set_scheduled_lr(optim, cosine_lr(step, ts_steps, base_lr_ts, max(2, ts_steps // 10)))
                ix = torch.randint(0, ts_tr.size(0), (ts_bs,), generator=rng)
                seq = to_device_async(ts_tr[ix], device)
                x_in, y_tg = seq[:, :-1], seq[:, 1:]
                optim.zero_grad(set_to_none=True)
                with amp_autocast(device, use_amp):
                    lg = model(x_in)
                    loss = F.cross_entropy(lg.float().reshape(-1, 256), y_tg.reshape(-1))
                    last_loss_t = loss.detach()
                    train_loss_fin_t = train_loss_fin_t & torch.isfinite(last_loss_t)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optim)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optim)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optim.step()
            step_calls = step_ctr.calls

        sync_device(device)
        train_sec = time.perf_counter() - t0
        vram = peak_mem_mb(device)
    finally:
        disable_megakernel(model, optim, mk_on)

    all_train_losses_finite = bool(train_loss_fin_t.item())
    final_train_loss = float(last_loss_t.item()) if last_loss_t is not None else 0.0
    grad_activity = count_final_step_grad_activity(model)
    step_acct = collect_step_accounting(optim, ts_steps, step_calls)
    if mk_on and step_acct["optimizer_committed_steps"] > 0:
        disp = mk_counts.get("backend_dispatch_counts", {})
        assert sum(disp.values()) > 0, f"Fused CUDA optimizer backend never dispatched: {mk_counts}"
    opt_stats = collect_optimizer_state_stats(optim)
    ng_max = non_rail_norm_gain_max_abs(model)
    if arch == "v67":
        assert opt_stats["adamw_groups"] == 0, opt_stats
        assert opt_stats["total_persistent_bytes"] == 4 * opt_stats["allocated_params"], opt_stats
        assert ng_max is not None and ng_max <= 4.0, f"V5 TinyStories norm_box_bound cap violated: {ng_max!r} > 4.0"

    model.eval()
    val_nll = 0.0
    val_tok = 0
    with torch.no_grad():
        for i in range(0, ts_va.size(0), ts_bs):
            seq = to_device_async(ts_va[i : i + ts_bs], device)
            x_in, y_tg = seq[:, :-1], seq[:, 1:]
            with amp_autocast(device, use_amp):
                lg = model(x_in)
            val_nll += float(F.cross_entropy(lg.float().reshape(-1, 256), y_tg.reshape(-1), reduction="sum").item())
            val_tok += int(y_tg.numel())

    val_nats = val_nll / max(1, val_tok)
    val_bpb = val_nats / math.log(2.0)
    ppl_overflow = (not math.isfinite(val_nats)) or (val_nats > 700.0)
    val_ppl = None if ppl_overflow else round(math.exp(val_nats), 4)
    fin_report = check_all_finite(
        model, optim, final_train_loss, val_nats,
        all_train_losses_finite=all_train_losses_finite,
    )
    macs = call_estimate_macs_v67(model, seq_len=ts_len, img_hw=None, query_len=ts_len)
    arm_res = {
        **count_model_params(model, multimodal=False),
        "grad_activity_final_step": grad_activity,
        "shared_init_weights": init_sync,
        "macs": macs,
        "megakernel_enabled": mk_on,
        "megakernel_patch_counts": mk_counts,
        "guard_enabled": False,
        "rms_floor": 0.0,
        "guard_gamma": 0.0,
        "effective_optimizer_groups": eff_groups,
        "train_sec": round(train_sec, 2),
        "ms_per_step": round(train_sec * 1000.0 / max(1, ts_steps), 2),
        "toks_per_sec": round((ts_steps * ts_bs * ts_len) / max(1e-6, train_sec), 1),
        **step_acct,
        "final_train_loss": round(final_train_loss, 4),
        "val_nll": round(val_nats, 6),
        "val_bpb": round(val_bpb, 6),
        "val_ppl": val_ppl,
        "val_ppl_overflow": ppl_overflow,
        "peak_vram_mb": round(vram, 2),
        "optimizer_state": opt_stats,
        "finiteness": fin_report,
        "all_finite": fin_report["all_finite"],
    }
    print(
        f"  [TinyStories] {arm_name:26s} | bpb={val_bpb:.4f} | ppl={val_ppl} | "
        f"tok/s={arm_res['toks_per_sec']:7.1f} | opt_B={opt_stats['total_persistent_bytes']:,} "
        f"({opt_stats['bytes_per_allocated_param']:.2f} B/p) | VRAM={vram:6.1f}MB",
        flush=True,
    )
    return arm_res, model_ref, opt_ref


def _run_v5_mqar_arm(
    *,
    arm_name: str,
    arch: str,
    template_mq: nn.Module,
    device: torch.device,
    smoke: bool,
    use_mk: bool,
    use_amp: bool,
    seed: int,
    dim: int,
    depth_mq: int,
    n_heads: int,
    sem_k: int,
    sem_d: int,
    mq_len: int,
    mq_kv: int,
    mq_vocab: int,
    mq_steps: int,
    mq_bs: int,
    mq_eval_batches: int,
    base_lr_mq: float,
    base_wd: float,
) -> tuple[dict[str, Any], weakref.ref[nn.Module], weakref.ref[torch.optim.Optimizer]]:
    """Execute one isolated Stage V5 MQAR arm so all locals drop before VRAM reset."""
    def _build_mq():
        seed_all(seed + 515)
        if arch == "v67":
            m: nn.Module = v67.ChordV67(
                vocab=mq_vocab, dim=dim, depth=depth_mq, n_heads=n_heads, max_len=mq_len + 16,
                tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                n_protected_heads=1,
                enable_vision=False, enable_semantic_head=True,
                semantic_k_reads=sem_k, semantic_d_mem=sem_d,
            ).to(device)
            grps = m.optimizer_param_groups(base_lr=base_lr_mq, base_wd=base_wd, use_mup=True)
            o: torch.optim.Optimizer = opt67.ChordATGOptim(
                grps, lr=base_lr_mq, weight_decay=base_wd, mode="O6",
                polar_lr_scale=1.0, rms_floor=0.0, guard_gamma=0.0,
                fast_mode=(device.type == "cuda" and use_mk),
            )
        else:
            m = v66.ChordV66(
                vocab=mq_vocab, dim=dim, depth=depth_mq, n_heads=n_heads, max_len=mq_len + 16,
                tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                n_protected_heads=1,
                enable_vision=False, enable_semantic_head=True,
                semantic_k_reads=sem_k, semantic_d_mem=sem_d,
            ).to(device)
            grps = m.optimizer_param_groups(base_lr=base_lr_mq, base_wd=base_wd, use_mup=True, use_polar=True)
            o = opt66.ChordClosPolarOptim(
                grps, lr=base_lr_mq, weight_decay=base_wd, use_polar=True, ns_steps=7,
                polar_lr_scale=1.0, polar_rms_floor=0.0,
            )
        return m, o

    def _warmup_mq(m, o, sc):
        xw, yw, _ = sample_mqar_batch(mq_bs, mq_len, mq_kv, mq_vocab, device, torch.Generator().manual_seed(seed + 55))
        o.zero_grad(set_to_none=True)
        with amp_autocast(device, use_amp):
            lgw = m(xw)
            loss_w = F.cross_entropy(lgw.float().reshape(-1, mq_vocab), yw.reshape(-1), ignore_index=-100)
        if sc is not None:
            sc.scale(loss_w).backward()
            sc.unscale_(o)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            sc.step(o)
            sc.update()
        else:
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            o.step()

    warmup_cuda_arm(_build_mq, _warmup_mq, device=device, use_mk=use_mk, use_amp=use_amp, warmup_steps=2)

    model, optim = _build_mq()
    model_ref = weakref.ref(model)
    opt_ref = weakref.ref(optim)
    init_sync = copy_shared_initial_weights(template_mq, model)
    assert init_sync["unshared_params_in_arm"] == 0, f"Pure-text MQAR should share 100% initial weights: {init_sync}"
    eff_groups = collect_effective_group_lrs(optim, base_lr_mq)

    mk_on, mk_counts = False, {}
    scaler = make_grad_scaler(device, use_amp)
    rng = torch.Generator().manual_seed(seed + 5151)
    last_loss_t: torch.Tensor | None = None
    train_loss_fin_t = torch.tensor(True, device=device, dtype=torch.bool)
    step_calls = 0

    try:
        mk_on, mk_counts = enable_megakernel(model, optim, use_mk=use_mk, device=device, fast_train=True)
        sync_device(device)
        reset_peak_mem(device)
        t0 = time.perf_counter()

        with _StepCallCounter(optim, dispatch_counts=mk_counts.get("backend_dispatch_counts")) as step_ctr:
            for step in range(mq_steps):
                set_scheduled_lr(optim, cosine_lr(step, mq_steps, base_lr_mq, max(2, mq_steps // 10)))
                x_in, y_tg, _ = sample_mqar_batch(
                    mq_bs, mq_len, mq_kv, mq_vocab, device, rng, record_hashes=None
                )
                optim.zero_grad(set_to_none=True)
                with amp_autocast(device, use_amp):
                    lg = model(x_in)
                    loss = F.cross_entropy(lg.float().reshape(-1, mq_vocab), y_tg.reshape(-1), ignore_index=-100)
                    last_loss_t = loss.detach()
                    train_loss_fin_t = train_loss_fin_t & torch.isfinite(last_loss_t)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optim)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optim)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optim.step()
            step_calls = step_ctr.calls

        sync_device(device)
        train_sec = time.perf_counter() - t0
        vram = peak_mem_mb(device)
    finally:
        disable_megakernel(model, optim, mk_on)

    all_train_losses_finite = bool(train_loss_fin_t.item())
    final_train_loss = float(last_loss_t.item()) if last_loss_t is not None else 0.0
    grad_activity = count_final_step_grad_activity(model)
    step_acct = collect_step_accounting(optim, mq_steps, step_calls)
    if mk_on and step_acct["optimizer_committed_steps"] > 0:
        disp = mk_counts.get("backend_dispatch_counts", {})
        assert sum(disp.values()) > 0, f"Fused CUDA optimizer backend never dispatched: {mk_counts}"
    opt_stats = collect_optimizer_state_stats(optim)
    ng_max = non_rail_norm_gain_max_abs(model)
    if arch == "v67":
        assert opt_stats["adamw_groups"] == 0, opt_stats
        assert opt_stats["total_persistent_bytes"] == 4 * opt_stats["allocated_params"], opt_stats
        assert ng_max is not None and ng_max <= 4.0, f"V5 MQAR norm_box_bound cap violated: {ng_max!r} > 4.0"

    model.eval()
    erng = torch.Generator().manual_seed(seed + 9191)
    corr = tot = 0
    with torch.no_grad():
        for _ in range(mq_eval_batches):
            x_in, y_tg, _ = sample_mqar_batch(
                mq_bs, mq_len, mq_kv, mq_vocab, device, erng, record_hashes=None
            )
            with amp_autocast(device, use_amp):
                lg = model(x_in)
            mask = (y_tg != -100)
            corr += int((lg.argmax(dim=-1)[mask] == y_tg[mask]).sum().item())
            tot += int(mask.sum().item())

    fin_report = check_all_finite(
        model, optim, final_train_loss,
        all_train_losses_finite=all_train_losses_finite,
    )
    arm_res = {
        **count_model_params(model, multimodal=False),
        "grad_activity_final_step": grad_activity,
        "shared_init_weights": init_sync,
        "megakernel_enabled": mk_on,
        "megakernel_patch_counts": mk_counts,
        "guard_enabled": False,
        "rms_floor": 0.0,
        "guard_gamma": 0.0,
        "effective_optimizer_groups": eff_groups,
        "val_acc": round(corr / max(1, tot), 4),
        "final_train_loss": round(final_train_loss, 4),
        "train_sec": round(train_sec, 2),
        "ms_per_step": round(train_sec * 1000.0 / max(1, mq_steps), 2),
        "toks_per_sec": round((mq_steps * mq_bs * mq_len) / max(1e-6, train_sec), 1),
        **step_acct,
        "peak_vram_mb": round(vram, 2),
        "optimizer_state": opt_stats,
        "finiteness": fin_report,
        "all_finite": fin_report["all_finite"],
    }
    print(
        f"  [MQAR]        {arm_name:26s} | acc={arm_res['val_acc']:.4f} | "
        f"tok/s={arm_res['toks_per_sec']:7.1f} | opt_B={opt_stats['total_persistent_bytes']:,} | VRAM={vram:6.1f}MB",
        flush=True,
    )
    return arm_res, model_ref, opt_ref


def run_stage_v5(
    device: torch.device,
    *,
    smoke: bool,
    use_mk: bool,
    seed: int,
    allow_synthetic_fallback: bool = False,
    checkpoint_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    print("\n=== STAGE V5: TinyStories T3 + MQAR Recall Sanity (100% AdamW-Free ATG O6 vs v6.6 Polar) ===", flush=True)
    use_amp = (device.type == "cuda")
    out: dict[str, Any] = {}

    # --- V5a: TinyStories Byte LM ---
    dim = 64 if smoke else 256
    depth_ts = 2 if smoke else 6
    n_heads = 2 if smoke else 4
    sem_k = 2 if smoke else 4
    sem_d = 32 if smoke else 64
    ts_len = 32 if smoke else 512
    ts_steps = 12 if smoke else 1500
    ts_bs = 2 if smoke else 16
    ts_tr, ts_va, ts_src, ts_split_meta = load_tinystories_bytes(
        smoke=smoke,
        seq_len=ts_len,
        n_train_seqs=16 if smoke else 12000,
        n_val_seqs=4 if smoke else 512,
        seed=seed,
        allow_synthetic_fallback=allow_synthetic_fallback,
    )
    ts_out: dict[str, Any] = {
        "config": {
            "source": ts_src,
            "split_integrity": ts_split_meta,
            "seq_len": ts_len,
            "steps": ts_steps,
            "batch_size": ts_bs,
            "total_tokens": ts_steps * ts_bs * ts_len,
            "dim": dim,
            "depth": depth_ts,
            "polar_lr_scale_matched": 1.0,
            "use_megakernel": use_mk,
            "smoke": smoke,
        }
    }
    out["tinystories"] = ts_out

    seed_all(seed + 616)
    template_ts = v67.ChordV67(
        vocab=256, dim=dim, depth=depth_ts, n_heads=n_heads, max_len=ts_len + 16,
        tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
        n_protected_heads=1,
        enable_vision=False, enable_semantic_head=True,
        semantic_k_reads=sem_k, semantic_d_mem=sem_d,
    )

    base_lr_ts = 1.2e-3
    base_wd = 0.01
    for arm_name, arch in (("ChordV67_ATG_O6_Unguarded", "v67"), ("ChordV66_Polar", "v66")):
        arm_res, model_ref, opt_ref = _run_v5_tinystories_arm(
            arm_name=arm_name, arch=arch, template_ts=template_ts, ts_tr=ts_tr, ts_va=ts_va,
            device=device, smoke=smoke, use_mk=use_mk, use_amp=use_amp, seed=seed,
            dim=dim, depth_ts=depth_ts, n_heads=n_heads, sem_k=sem_k, sem_d=sem_d,
            ts_len=ts_len, ts_steps=ts_steps, ts_bs=ts_bs, base_lr_ts=base_lr_ts, base_wd=base_wd,
        )
        reset_peak_mem(device)
        assert opt_ref() is None, f"V5 TinyStories arm {arm_name!r} optimizer leaked past cleanup!"
        assert model_ref() is None, f"V5 TinyStories arm {arm_name!r} model leaked past cleanup!"
        ts_out[arm_name] = arm_res
        if checkpoint_cb is not None:
            checkpoint_cb(out)
    del template_ts

    # --- V5b: Collision-Free Disjoint-Filler MQAR Associative Recall Sanity ---
    depth_mq = 2 if smoke else 4
    mq_len = 32 if smoke else 256
    mq_kv = 4 if smoke else 16
    mq_vocab = 64 if smoke else 128
    mq_steps = 12 if smoke else 500
    mq_bs = 2 if smoke else 32
    mq_eval_batches = 1 if smoke else 12
    base_lr_mq = 1.5e-3
    mq_out: dict[str, Any] = {
        "config": {
            "seq_len": mq_len,
            "n_kv": mq_kv,
            "vocab": mq_vocab,
            "disjoint_filler_band": [2 * (mq_vocab // 3) + 1, mq_vocab - 1],
            "steps": mq_steps,
            "batch_size": mq_bs,
            "eval_batches": mq_eval_batches,
            "dim": dim,
            "depth": depth_mq,
            "polar_lr_scale_matched": 1.0,
            "use_megakernel": use_mk,
            "smoke": smoke,
        }
    }
    out["mqar"] = mq_out

    seed_all(seed + 515)
    template_mq = v67.ChordV67(
        vocab=mq_vocab, dim=dim, depth=depth_mq, n_heads=n_heads, max_len=mq_len + 16,
        tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
        n_protected_heads=1,
        enable_vision=False, enable_semantic_head=True,
        semantic_k_reads=sem_k, semantic_d_mem=sem_d,
    )

    for arm_name, arch in (("ChordV67_ATG_O6_Unguarded", "v67"), ("ChordV66_Polar", "v66")):
        arm_res, model_ref, opt_ref = _run_v5_mqar_arm(
            arm_name=arm_name, arch=arch, template_mq=template_mq,
            device=device, smoke=smoke, use_mk=use_mk, use_amp=use_amp, seed=seed,
            dim=dim, depth_mq=depth_mq, n_heads=n_heads, sem_k=sem_k, sem_d=sem_d,
            mq_len=mq_len, mq_kv=mq_kv, mq_vocab=mq_vocab, mq_steps=mq_steps, mq_bs=mq_bs,
            mq_eval_batches=mq_eval_batches, base_lr_mq=base_lr_mq, base_wd=base_wd,
        )
        reset_peak_mem(device)
        assert opt_ref() is None, f"V5 MQAR arm {arm_name!r} optimizer leaked past cleanup!"
        assert model_ref() is None, f"V5 MQAR arm {arm_name!r} model leaked past cleanup!"
        mq_out[arm_name] = arm_res
        if checkpoint_cb is not None:
            checkpoint_cb(out)

    del template_mq
    mq_out["split_integrity"] = _audit_mqar_split_overlap(
        mq_steps, mq_eval_batches, mq_bs, mq_len, mq_kv, mq_vocab, seed
    )
    if checkpoint_cb is not None:
        checkpoint_cb(out)
    return out


# ---------------------------------------------------------------------------
# Stage V6: Part V Width-Scaled NS (Clos-3 Sem, Blockwise Polar, Cadence-K)
#           & §VI.4 Secant-Enhanced Exponential Page Moments
# ---------------------------------------------------------------------------

def _lean_rect_ns_cubic_flops(m: int, n: int, steps: int = 7) -> int:
    return int(4 * steps * m * n * min(m, n))


def _lean_clos3_ns_flops(m: int, a: int, b: int, steps: int = 7) -> int:
    return int(4 * steps * m * (a * b) * (2 * a * a + b * b))


def _run_v6_t2b_arm(
    *,
    arm_name: str,
    semantic_proj_mode: str,
    rect_block_size: int | None,
    ns_cadence: int,
    block_polar_method: str = "svd",
    template_v67: nn.Module,
    device: torch.device,
    smoke: bool,
    use_mk: bool,
    use_amp: bool,
    seed: int,
    grid_n: int,
    cell_px: int,
    img_sz: int,
    vocab: int,
    dim: int,
    depth: int,
    n_heads: int,
    vis_dim: int,
    vis_depth: int,
    vis_heads: int,
    n_summary: int,
    sem_k: int,
    sem_d: int,
    steps: int,
    batch_size: int,
    eval_batches: int,
    base_lr: float,
    base_wd: float,
) -> tuple[dict[str, Any], weakref.ref[nn.Module], weakref.ref[torch.optim.Optimizer]]:
    """Execute one isolated Stage V6 Part-V T2b arm with live weakref memory cleanup."""
    def _build_arm():
        seed_all(seed + 677)
        m: nn.Module = v67.ChordV67(
            vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=128,
            tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
            n_protected_heads=1,
            enable_vision=True, img_channels=3, patch_size=4, max_grid=32,
            vis_dim=vis_dim, vis_depth=vis_depth, vis_heads=vis_heads, n_summary_tokens=n_summary,
            rail_gain_cap=0.04, tile_size=4, use_cuda_scan=use_mk,
            enable_semantic_head=True, semantic_k_reads=sem_k, semantic_d_mem=sem_d,
            semantic_page_size=16, semantic_open_pages=4,
            semantic_proj_mode=semantic_proj_mode,
        ).to(device)
        grps = m.optimizer_param_groups(base_lr=base_lr, base_wd=base_wd, use_mup=True)
        o: torch.optim.Optimizer = opt67.ChordATGOptim(
            grps, lr=base_lr, weight_decay=base_wd, mode="O6",
            polar_lr_scale=1.0, rms_floor=0.0, guard_gamma=0.0,
            rect_block_size=rect_block_size, ns_cadence=ns_cadence,
            block_polar_method=block_polar_method,
            fast_mode=(device.type == "cuda" and use_mk),
        )
        return m, o

    def _warmup_step(m, o, sc):
        wb = sample_swapped_chart_batch(
            batch_size, grid_n, cell_px, device, torch.Generator().manual_seed(seed + 699),
            include_eval_fields=False,
        )
        o.zero_grad(set_to_none=True)
        with amp_autocast(device, use_amp):
            lw = m.forward_multimodal(None, wb["imgs"], wb["suf"], positions=-1)
            loss_w = F.cross_entropy(lw.float(), wb["tgt"])
        if sc is not None:
            sc.scale(loss_w).backward()
            sc.unscale_(o)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            sc.step(o)
            sc.update()
        else:
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            o.step()

    warmup_cuda_arm(_build_arm, _warmup_step, device=device, use_mk=use_mk, use_amp=use_amp, warmup_steps=2)

    model, optim = _build_arm()
    model_ref = weakref.ref(model)
    opt_ref = weakref.ref(optim)
    init_sync = copy_shared_initial_weights(template_v67, model)
    eff_groups = collect_effective_group_lrs(optim, base_lr)

    mk_on, mk_counts = False, {}
    scaler = make_grad_scaler(device, use_amp)
    rng = torch.Generator().manual_seed(seed + 6001)
    last_ce_t: torch.Tensor | None = None
    train_loss_fin_t = torch.tensor(True, device=device, dtype=torch.bool)
    step_calls = 0

    try:
        mk_on, mk_counts = enable_megakernel(model, optim, use_mk=use_mk, device=device, fast_train=True)
        sync_device(device)
        reset_peak_mem(device)
        t0 = time.perf_counter()

        with _StepCallCounter(optim, dispatch_counts=mk_counts.get("backend_dispatch_counts")) as step_ctr:
            for step in range(steps):
                set_scheduled_lr(optim, cosine_lr(step, steps, base_lr, max(2, steps // 10)))
                batch = sample_swapped_chart_batch(
                    batch_size, grid_n, cell_px, device, rng, include_eval_fields=False,
                )
                optim.zero_grad(set_to_none=True)
                with amp_autocast(device, use_amp):
                    logits = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1)
                    ce_loss = F.cross_entropy(logits.float(), batch["tgt"])
                    last_ce_t = ce_loss.detach()
                    train_loss_fin_t = train_loss_fin_t & torch.isfinite(last_ce_t)
                if scaler is not None:
                    scaler.scale(ce_loss).backward()
                    scaler.unscale_(optim)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optim)
                    scaler.update()
                else:
                    ce_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optim.step()
            step_calls = step_ctr.calls

        sync_device(device)
        train_sec = time.perf_counter() - t0
        vram = peak_mem_mb(device)
    finally:
        disable_megakernel(model, optim, mk_on)

    all_train_losses_finite = bool(train_loss_fin_t.item())
    final_train_ce = float(last_ce_t.item()) if last_ce_t is not None else 0.0
    step_acct = collect_step_accounting(optim, steps, step_calls)
    if mk_on and step_acct["optimizer_committed_steps"] > 0:
        disp = mk_counts.get("backend_dispatch_counts", {})
        assert sum(disp.values()) > 0, f"Fused CUDA optimizer backend never dispatched: {mk_counts}"
    opt_stats = collect_optimizer_state_stats(optim)
    rn_max = rail_norm_max_abs(model)
    ng_max = non_rail_norm_gain_max_abs(model)
    assert opt_stats["adamw_groups"] == 0, opt_stats
    assert opt_stats["total_persistent_bytes"] == 4 * opt_stats["allocated_params"], opt_stats
    assert rn_max is not None and rn_max <= 0.04, f"V6 rail_norm cap violated: {rn_max!r} > 0.04"
    assert ng_max is not None and ng_max <= 4.0, f"V6 norm_box_bound cap violated: {ng_max!r} > 4.0"
    if not smoke and semantic_proj_mode == "clos3":
        sem_p = sum(p.numel() for p in model.semantic_head.parameters())
        assert sem_p == 90888, f"Expected Lean Part V Clos-3 semantic params=90888 at d=256, got {sem_p}"

    model.eval()
    erng = torch.Generator().manual_seed(seed + 7777)
    tot = corr = 0
    val_ce_sum = 0.0
    with torch.no_grad():
        for _ in range(eval_batches):
            batch = sample_swapped_chart_batch(
                batch_size, grid_n, cell_px, device, erng, include_eval_fields=False,
            )
            with amp_autocast(device, use_amp):
                la = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1)
            val_ce_sum += float(F.cross_entropy(la.float(), batch["tgt"], reduction="sum").item())
            corr += int((la.argmax(dim=-1) == batch["tgt"]).sum().item())
            tot += int(batch["tgt"].numel())

    val_ce_loss = val_ce_sum / max(1, tot)
    fin_report = check_all_finite(
        model, optim, final_train_ce, val_ce_loss,
        all_train_losses_finite=all_train_losses_finite,
    )
    arm_res: dict[str, Any] = {
        **count_model_params(model, multimodal=True),
        "shared_init_weights": init_sync,
        "semantic_proj_mode": semantic_proj_mode,
        "rect_block_size": rect_block_size,
        "ns_cadence": int(ns_cadence),
        "block_polar_method": str(block_polar_method),
        "effective_optimizer_groups": eff_groups,
        "megakernel_enabled": mk_on,
        "megakernel_patch_counts": mk_counts,
        "train_sec": round(train_sec, 2),
        "ms_per_step": round(train_sec * 1000.0 / max(1, steps), 2),
        "samples_per_sec": round((batch_size * steps) / max(1e-6, train_sec), 1),
        **step_acct,
        "final_train_ce": round(final_train_ce, 4),
        "val_ce_loss": round(val_ce_loss, 4),
        "val_acc": round(corr / max(1, tot), 4),
        "peak_vram_mb": round(vram, 2),
        "rail_norm_max_abs": rn_max,
        "optimizer_state": opt_stats,
        "finiteness": fin_report,
        "all_finite": fin_report["all_finite"],
    }
    print(
        f"  [V6b] {arm_name:24s} | params={arm_res['total_params']:,} (sem={arm_res['semantic_head_params']:,}) | "
        f"acc={arm_res['val_acc']:.4f} | ce={arm_res['val_ce_loss']:.4f} | ms/step={arm_res['ms_per_step']:6.2f} | "
        f"opt_B={opt_stats['total_persistent_bytes']:,}",
        flush=True,
    )
    return arm_res, model_ref, opt_ref


def run_stage_v6(
    device: torch.device,
    *,
    smoke: bool,
    use_mk: bool,
    seed: int,
    checkpoint_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Stage V6: Part V Width-Scaled NS (Clos-3 Sem, Blockwise Polar, Cadence-K) & §VI.4 Secant Moments."""
    print("\n=== STAGE V6: Part V Width-Scaled NS + §VI.4 Secant-Enhanced Exponential Page Moments ===", flush=True)
    import models_chord_v62 as v62

    # --- V6a: Width-scaled Clos-3 vs Dense Semantic Head across d in {256, 512, 1024, 2048} ---
    widths = (256, 512, 1024, 2048)
    timed_widths = (256,) if smoke else (256, 512, 1024, 2048)
    fine_dim = 128
    af_c = v62.ClosMonarchLinear(fine_dim, fine_dim, factors=3)
    af, bf = int(af_c.a), int(af_c.b)
    del af_c

    width_rows: dict[str, Any] = {}
    for d_w in widths:
        k_reads = d_w // 64
        d_mem = 64
        mf = d_w // fine_dim
        c_ref = v62.ClosMonarchLinear(d_w, d_w, factors=3)
        a_w, b_w = int(c_ref.a), int(c_ref.b)
        del c_ref

        with torch.device("meta"):
            sh_dense = v67.SemanticEvidenceHeadV67(
                rail_dim=d_w, fine_dim=fine_dim, k_reads=k_reads, d_mem=d_mem, semantic_proj_mode="dense",
            )
            sh_clos3 = v67.SemanticEvidenceHeadV67(
                rail_dim=d_w, fine_dim=fine_dim, k_reads=k_reads, d_mem=d_mem, semantic_proj_mode="clos3",
            )
            p_dense = int(sum(p.numel() for p in sh_dense.parameters()))
            p_clos3 = int(sum(p.numel() for p in sh_clos3.parameters()))
            del sh_dense, sh_clos3

        if d_w == 256:
            assert p_dense == 459528, f"Expected dense d=256 sem params=459528, got {p_dense}"
            assert p_clos3 == 90888, f"Expected Clos-3 d=256 sem params=90888, got {p_clos3}"

        ns_dense = (
            4 * _lean_rect_ns_cubic_flops(d_w, d_w, 7)
            + 2 * _lean_rect_ns_cubic_flops(d_w, fine_dim, 7)
            + _lean_rect_ns_cubic_flops(d_w, 2, 7)
            + _lean_rect_ns_cubic_flops(d_w, 2 * d_w, 7)
        )
        ns_clos3 = (
            4 * _lean_clos3_ns_flops(1, a_w, b_w, 7)
            + 2 * _lean_clos3_ns_flops(mf, af, bf, 7)
            + _lean_rect_ns_cubic_flops(d_w, 2, 7)
            + _lean_clos3_ns_flops(2, a_w, b_w, 7)
        )
        ns_speedup = round(ns_dense / max(1, ns_clos3), 2)
        if d_w == 256:
            assert ns_speedup > 79.0, f"Expected >79x NS speedup at d=256, got {ns_speedup}x"

        row: dict[str, Any] = {
            "dim": d_w,
            "k_reads": k_reads,
            "d_mem": d_mem,
            "fine_dim": fine_dim,
            "clos_ab": [a_w, b_w],
            "dense_semantic_params": p_dense,
            "clos3_semantic_params": p_clos3,
            "param_reduction_x": round(p_dense / max(1, p_clos3), 3),
            "dense_ns_cubic_flops_7step": ns_dense,
            "clos3_ns_cubic_flops_7step": ns_clos3,
            "ns_flop_speedup_x": ns_speedup,
        }

        if d_w in timed_widths:
            reps = 1 if smoke else 5
            for mode_lbl in ("dense", "clos3"):
                def _time_sem_opt_step(m_lbl: str = mode_lbl) -> tuple[float, weakref.ref, weakref.ref]:
                    seed_all(seed + 610 + d_w)
                    sh = v67.SemanticEvidenceHeadV67(
                        rail_dim=d_w, fine_dim=fine_dim, k_reads=k_reads, d_mem=d_mem, semantic_proj_mode=m_lbl,
                    ).to(device)
                    grps = opt67.build_atg_param_groups(sh, base_lr=1e-3, base_wd=0.01, use_mup=True)
                    o = opt67.ChordATGOptim(grps, lr=1e-3, weight_decay=0.01, mode="O6")
                    s_ref, o_ref = weakref.ref(sh), weakref.ref(o)
                    params_list = list(sh.parameters())
                    # Pre-generate synthetic unit gradients OUTSIDE the timed optimizer step loop (Adv 3)
                    synth_grads = [torch.randn_like(p) * 0.01 for p in params_list]
                    # Warmup step
                    for p, g in zip(params_list, synth_grads):
                        p.grad = g
                    o.step()
                    sync_device(device)
                    t0 = time.perf_counter()
                    for _ in range(reps):
                        for p, g in zip(params_list, synth_grads):
                            p.grad = g
                        o.step()
                    sync_device(device)
                    ms = 1e3 * (time.perf_counter() - t0) / reps
                    return ms, s_ref, o_ref

                step_ms, s_ref, o_ref = _time_sem_opt_step()
                reset_peak_mem(device)
                assert o_ref() is None and s_ref() is None, f"V6a {mode_lbl} d={d_w} leaked!"
                row[f"{mode_lbl}_opt_step_ms"] = round(step_ms, 3)
            row["measured_opt_step_speedup_x"] = round(
                row["dense_opt_step_ms"] / max(1e-6, row["clos3_opt_step_ms"]), 3
            )
            row["timing_protocol"] = "eager_python_synthetic_grad_optimizer_step"
        else:
            row["timing_skipped_in_smoke"] = True

        width_rows[f"d_{d_w}"] = row
        print(
            f"  [V6a d={d_w:4d}] sem params: {p_dense:>10,} -> {p_clos3:>8,} ({row['param_reduction_x']:5.2f}x) | "
            f"7-step NS FLOPs speedup: {ns_speedup:6.1f}x",
            flush=True,
        )

    # --- V6b: Part V T2b Head-to-Head (Clos-3 Sem, Blockwise Polar, Cadence-K) ---
    grid_n = 4
    cell_px = 8 if smoke else 16
    img_sz = grid_n * cell_px
    vocab = 2 + grid_n + 1 + grid_n + 1 + 8
    dim_b = 64 if smoke else 256
    depth_b = 2 if smoke else 4
    n_heads_b = 2 if smoke else 4
    vis_dim_b = 64 if smoke else 128
    vis_depth_b = 1 if smoke else 2
    vis_heads_b = 2 if smoke else 4
    n_summary_b = 4 if smoke else 8
    sem_k_b = 2 if smoke else 4
    sem_d_b = 32 if smoke else 64
    steps_b = 12 if smoke else 800
    bs_b = 2 if smoke else 64
    eval_b = 1 if smoke else 12
    blk_sz = 32 if smoke else 64
    use_amp = (device.type == "cuda")
    base_lr = 1.5e-3
    base_wd = 0.01

    seed_all(seed + 677)
    template_v6 = v67.ChordV67(
        vocab=vocab, dim=dim_b, depth=depth_b, n_heads=n_heads_b, max_len=128,
        tie_embeddings=True, window=16 if smoke else 24, chunk_size=16 if smoke else 32,
        n_protected_heads=1,
        enable_vision=True, img_channels=3, patch_size=4, max_grid=32,
        vis_dim=vis_dim_b, vis_depth=vis_depth_b, vis_heads=vis_heads_b, n_summary_tokens=n_summary_b,
        rail_gain_cap=0.04, tile_size=4, use_cuda_scan=use_mk,
        enable_semantic_head=True, semantic_k_reads=sem_k_b, semantic_d_mem=sem_d_b,
        semantic_page_size=16, semantic_open_pages=4, semantic_proj_mode="dense",
    )

    v6b_arms = [
        ("DenseSem_Cadence1", "dense", None, 1, "svd"),
        ("Clos3Sem_Cadence1", "clos3", None, 1, "svd"),
        ("DenseSem_BlockPolar", "dense", blk_sz, 1, "ns"),
        ("Clos3Sem_Cadence4", "clos3", None, 4, "svd"),
    ]
    v6b_out: dict[str, Any] = {
        "config": {
            "dim": dim_b,
            "depth": depth_b,
            "steps": steps_b,
            "batch_size": bs_b,
            "eval_batches": eval_b,
            "rect_block_size": blk_sz,
            "block_polar_method": "ns",
            "cadence_k": 4,
            "use_megakernel": use_mk,
            "smoke": smoke,
        }
    }
    stage_out: dict[str, Any] = {
        "config": {"smoke": smoke, "use_megakernel": use_mk, "seed": seed},
        "V6a_width_scaled_clos3_vs_dense": width_rows,
        "V6b_part5_t2b_ablation": v6b_out,
    }
    if checkpoint_cb is not None:
        checkpoint_cb(stage_out)

    for arm_name, sp_mode, rb_sz, cad_k, bp_method in v6b_arms:
        arm_res, m_ref, o_ref = _run_v6_t2b_arm(
            arm_name=arm_name, semantic_proj_mode=sp_mode, rect_block_size=rb_sz, ns_cadence=cad_k,
            block_polar_method=bp_method,
            template_v67=template_v6, device=device, smoke=smoke, use_mk=use_mk, use_amp=use_amp, seed=seed,
            grid_n=grid_n, cell_px=cell_px, img_sz=img_sz, vocab=vocab, dim=dim_b, depth=depth_b,
            n_heads=n_heads_b, vis_dim=vis_dim_b, vis_depth=vis_depth_b, vis_heads=vis_heads_b,
            n_summary=n_summary_b, sem_k=sem_k_b, sem_d=sem_d_b, steps=steps_b, batch_size=bs_b,
            eval_batches=eval_b, base_lr=base_lr, base_wd=base_wd,
        )
        reset_peak_mem(device)
        assert o_ref() is None, f"V6b arm {arm_name!r} optimizer leaked past cleanup!"
        assert m_ref() is None, f"V6b arm {arm_name!r} model leaked past cleanup!"
        v6b_out[arm_name] = arm_res
        if checkpoint_cb is not None:
            checkpoint_cb(stage_out)
    del template_v6

    # --- V6c: §VI.4 Secant vs Tangent Exponential Page Moments (+ Remote-Tail Omission) ---
    seed_all(seed + 680)
    dk = dv = 64
    m_per_page = 16
    k_tiles = 16
    p_cnt = k_tiles * m_per_page
    tau_sec = 8.0  # larger tau -> larger Delta where (1 - sech Delta) << (cosh Delta - 1)!
    u_val = 1.0
    m_bound = 1.0
    eps_list = (0.5, 0.25, 0.1, 0.05, 0.0)
    n_inst = 2 if smoke else 12
    _, tids_256 = vis67.centered_simplex_coords_2d(16, 16, tile_size=4, device=device)
    tids_cpu = tids_256.cpu()
    rng_s = torch.Generator(device="cpu").manual_seed(seed + 681)
    sec_instances: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for inst in range(n_inst):
        tile_centers = F.normalize(torch.randn(k_tiles, dk, generator=rng_s), dim=-1)
        k_v7 = torch.empty((p_cnt, dk), dtype=torch.float32)
        v_mat = torch.empty((p_cnt, dv), dtype=torch.float32)
        for tid in range(k_tiles):
            z_lat = torch.randn(m_per_page, 4, generator=rng_s)
            u_k = F.normalize(torch.randn(4, dk, generator=rng_s), dim=-1)
            u_v = F.normalize(torch.randn(4, dv, generator=rng_s), dim=-1)
            dk_loc = 0.09 * (z_lat @ u_k) + (0.06 / math.sqrt(dk)) * torch.randn(m_per_page, dk, generator=rng_s)
            k_tile = F.normalize(tile_centers[tid].unsqueeze(0) + dk_loc, dim=-1)
            v_raw = 0.65 * (z_lat @ u_v) + (0.20 / math.sqrt(dv)) * torch.randn(m_per_page, dv, generator=rng_s)
            v_tile = 0.999 * v_raw / v_raw.norm(dim=-1, keepdim=True).clamp_min(1.0)
            mask = (tids_cpu == tid)
            k_v7[mask] = k_tile
            v_mat[mask] = v_tile
        q_vec = F.normalize(tile_centers[inst % k_tiles] + 0.05 * torch.randn(dk, generator=rng_s), dim=-1)
        sec_instances.append((q_vec.to(device), k_v7.to(device), v_mat.to(device)))

    # Verify Lean §VI.4 ordered exponential-tail inequality on actual query tile score spreads:
    # For every non-negative score spread Delta = tau * ||q|| * r_t, 1 - sech(Delta) <= cosh(Delta) - 1 (and < 1).
    for q_vec, k_v7, _ in sec_instances:
        q_norm = float(q_vec.detach().double().norm().item())
        for tid in range(k_tiles):
            k_t = k_v7[tids_256 == tid].detach().double()
            c_t = k_t.mean(dim=0, keepdim=True)
            rad_t = float((k_t - c_t).norm(dim=-1).max().item())
            delta_t = tau_sec * q_norm * rad_t
            sec_tail = 1.0 - (1.0 / math.cosh(delta_t)) if delta_t <= 500.0 else 1.0
            tan_tail = math.expm1(delta_t) - (1.0 - math.exp(-delta_t)) * 0.5 if delta_t <= 500.0 else float("inf")
            # Exact cosh(Delta) - 1 = 2 * sinh(Delta / 2)^2 (stable near 0!)
            if delta_t <= 500.0:
                s_half = math.sinh(0.5 * delta_t)
                tan_tail = 2.0 * s_half * s_half
            assert sec_tail <= tan_tail + 1e-15 and sec_tail <= 1.0, (
                f"Lean §VI.4 tail ordering violated at Delta={delta_t}: sec_tail={sec_tail}, tan_tail={tan_tail}"
            )

    v6c_modes = [
        ("first_order_full", None),
        ("first_order_rank8", 8),
        ("first_order_rank4", 4),
    ]
    v6c_out: dict[str, Any] = {
        "config": {"tau": tau_sec, "u": u_val, "m_bound": m_bound, "n_instances": n_inst, "remote_tail_eps": 1e-3},
        "by_eps": {},
    }
    for eps in eps_list:
        ek = f"eps_{eps}"
        v6c_out["by_eps"][ek] = {}
        for m_lbl, lr_val in v6c_modes:
            mode_cmp: dict[str, Any] = {}
            t1_by_mm: dict[str, list[float]] = {}
            for mm_name, mm_arg, tail_arg in (
                ("tangent", "tangent", 0.0),
                ("secant", "secant", 0.0),
                ("secant_remote_tail", "secant", 1e-3),
            ):
                certs, acts, opened, recs_read, tiers, valid_ok, tol_ok, t1_certs = [], [], [], [], [], [], [], []
                for q_idx, (q_vec, k_v7, v_mat) in enumerate(sec_instances):
                    res = vis67.Adaptive3TierVisualMemory.retrieve_single(
                        q=q_vec, k_v7=k_v7, v=v_mat, tile_ids=tids_256,
                        tau=tau_sec, u=u_val, m_bound=m_bound, eps_tol=eps,
                        allow_tier0=True, use_first_order=True, low_rank=lr_val,
                        moment_mode=mm_arg, remote_tail_eps=tail_arg,
                    )
                    out_fin = bool(torch.isfinite(res["output"]).all().item())
                    ex_fin = bool(torch.isfinite(res["exact_v7"]).all().item())
                    act = _safe_diff_l2_f64(res["output"], res["exact_v7"])
                    rep_act = float(res["actual_l2"])
                    cert = float(res["cert_l2"])
                    t_v, op_v, rc_v = _validate_raw_3tier_query_result(
                        cert_l2=cert,
                        actual_l2=act,
                        eps_tol=eps,
                        tier=res["tier"],
                        n_tiles_opened=res["n_tiles_opened"],
                        n_records_read=res["n_records_read"],
                        n_tiles_total=16,
                        records_per_tile=16,
                        out_finite=out_fin,
                        ref_finite=ex_fin,
                        cert_valid_flag=bool(res["cert_valid"]),
                        tol_sat_flag=bool(res["tol_satisfied"]),
                        reported_actual_l2=rep_act,
                        n_tiles_total_reported=res.get("n_tiles_total"),
                        ctx=f"V6c.{ek}.{m_lbl}.{mm_name}[{q_idx}]",
                    )
                    certs.append(cert)
                    acts.append(act)
                    opened.append(op_v)
                    recs_read.append(rc_v)
                    tiers.append(t_v)
                    valid_ok.append(True)
                    tol_ok.append(True)
                    if res["tier1_cert_l2"] is not None:
                        t1_certs.append(float(res["tier1_cert_l2"]))
                n_ev = max(1, len(certs))
                assert sum(valid_ok) == n_ev, f"V6c cert failure in {ek}/{m_lbl}/{mm_name}"
                assert sum(tol_ok) == n_ev, f"V6c tol failure in {ek}/{m_lbl}/{mm_name}"
                t1_by_mm[mm_name] = t1_certs
                mode_cmp[mm_name] = {
                    "cert_valid_rate": 1.0,
                    "tol_satisfied_rate": 1.0,
                    "mean_cert_l2": round(sum(certs) / n_ev, 6),
                    "mean_actual_l2": round(sum(acts) / n_ev, 6),
                    "mean_tier1_cert_l2": round(sum(t1_certs) / max(1, len(t1_certs)), 6) if t1_certs else None,
                    "mean_tiles_opened": round(sum(opened) / n_ev, 3),
                    "mean_records_read": round(sum(recs_read) / n_ev, 2),
                    "tier_histogram": {f"tier{t}": tiers.count(t) for t in (0, 1, 2)},
                }
            # Lean §VI.4 establishes universal ordering of the exponential-tail terms (checked above).
            # Complete numerical Tier-1 certificates also add finite-precision covariance-residual terms
            # whose multipliers differ between secant and tangent even for full covariance (Adv #5),
            # so record complete-certificate dominance as an empirical rate across ALL rank modes.
            n_cmp = min(len(t1_by_mm["tangent"]), len(t1_by_mm["secant"]))
            n_le = sum(1 for c_tan, c_sec in zip(t1_by_mm["tangent"], t1_by_mm["secant"]) if c_sec <= c_tan + 1e-11)
            mode_cmp["empirical_secant_le_tangent_rate"] = round(n_le / max(1, n_cmp), 6) if n_cmp > 0 else None
            t_open = mode_cmp["tangent"]["mean_tiles_opened"]
            s_open = mode_cmp["secant"]["mean_tiles_opened"]
            t_t1 = mode_cmp["tangent"]["mean_tier1_cert_l2"]
            s_t1 = mode_cmp["secant"]["mean_tier1_cert_l2"]
            mode_cmp["tiles_saved_by_secant"] = round(t_open - s_open, 3)
            mode_cmp["tier1_cert_tightening_x"] = (
                round(t_t1 / max(1e-12, s_t1), 3) if (t_t1 is not None and s_t1 is not None and s_t1 > 0.0) else None
            )
            v6c_out["by_eps"][ek][m_lbl] = mode_cmp
        f_tan = v6c_out["by_eps"][ek]["first_order_full"]["tangent"]
        f_sec = v6c_out["by_eps"][ek]["first_order_full"]["secant"]
        print(
            f"  [V6c eps={eps:4.2f}] FO_full opened: tangent={f_tan['mean_tiles_opened']:5.2f} -> "
            f"secant={f_sec['mean_tiles_opened']:5.2f} | Tier1 cert: {f_tan['mean_tier1_cert_l2']} -> "
            f"{f_sec['mean_tier1_cert_l2']} (all cert_valid=1.0)",
            flush=True,
        )

    stage_out["V6c_secant_vs_tangent_moments"] = v6c_out
    if checkpoint_cb is not None:
        checkpoint_cb(stage_out)
    return stage_out


# ---------------------------------------------------------------------------
# Main CLI with Strict Resumable Checkpointing
# ---------------------------------------------------------------------------

def parse_stages(spec: str) -> list[str]:
    raw = spec.strip()
    if not raw or raw.lower() == "all":
        return list(ALL_STAGES)
    chosen: list[str] = []
    for item in raw.split(","):
        st = item.strip().upper()
        if not st:
            continue
        if st not in ALL_STAGES:
            raise ValueError(f"Unknown stage {st!r}; expected 'all' or subset of {list(ALL_STAGES)}")
        if st not in chosen:
            chosen.append(st)
    if not chosen:
        raise ValueError("No valid stages specified")
    return chosen


def _find_synthetic_sources(obj: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            path_k = f"{prefix}.{k}" if prefix else str(k)
            if (k in ("dataset_source", "source") or str(k).endswith("_source")) and isinstance(v, str) and v.lower().startswith("synthetic"):
                found.append(f"{path_k}={v!r}")
            else:
                found.extend(_find_synthetic_sources(v, path_k))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(_find_synthetic_sources(item, f"{prefix}[{idx}]"))
    return found


def _extract_stage_dataset_identity(st_key: str, stage_data: dict[str, Any]) -> dict[str, Any] | None:
    if st_key == "V3_swapped_chart_t2b":
        si = stage_data.get("split_integrity")
        if not isinstance(si, dict):
            return None
        return {
            "unique_train_grids": si.get("unique_train_grids"),
            "unique_eval_grids": si.get("unique_eval_grids"),
            "train_eval_grid_overlap": si.get("train_eval_grid_overlap"),
            "train_grids_sha256": si.get("train_grids_sha256"),
            "eval_grids_sha256": si.get("eval_grids_sha256"),
        }
    if st_key == "V4_cifar10_mosaic_t2c":
        cfg = stage_data.get("config")
        if not isinstance(cfg, dict):
            return None
        si = cfg.get("split_integrity")
        if not isinstance(si, dict):
            return None
        return {
            "dataset_source": cfg.get("dataset_source"),
            "n_train": si.get("n_train"),
            "n_test": si.get("n_test"),
            "train_sha256": si.get("train_sha256"),
            "test_sha256": si.get("test_sha256"),
            "train_labels_sha256": si.get("train_labels_sha256"),
            "test_labels_sha256": si.get("test_labels_sha256"),
        }
    if st_key == "V5_tinystories_and_mqar":
        ts = stage_data.get("tinystories")
        mq = stage_data.get("mqar")
        if not isinstance(ts, dict) or not isinstance(mq, dict):
            return None
        ts_cfg = ts.get("config")
        if not isinstance(ts_cfg, dict):
            return None
        ts_si = ts_cfg.get("split_integrity")
        mq_si = mq.get("split_integrity")
        if not isinstance(ts_si, dict) or not isinstance(mq_si, dict):
            return None
        return {
            "tinystories_source": ts_cfg.get("source"),
            "train_docs_used": ts_si.get("train_docs_used"),
            "val_docs_used": ts_si.get("val_docs_used"),
            "doc_overlap_count": ts_si.get("doc_overlap_count"),
            "train_split_sha256": ts_si.get("train_split_sha256"),
            "val_split_sha256": ts_si.get("val_split_sha256"),
            "mqar_unique_train_episodes": mq_si.get("unique_train_episodes"),
            "mqar_unique_val_episodes": mq_si.get("unique_val_episodes"),
            "mqar_train_val_episode_overlap": mq_si.get("train_val_episode_overlap"),
            "mqar_filler_key_collisions": mq_si.get("filler_key_collisions"),
            "mqar_train_episodes_sha256": mq_si.get("train_episodes_sha256"),
            "mqar_val_episodes_sha256": mq_si.get("val_episodes_sha256"),
        }
    return None


def _require_nonempty_str(val: Any, ctx: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Missing or invalid non-empty string at {ctx}: {val!r}")
    return val


def _require_sha256_hex(val: Any, ctx: str) -> str:
    if not isinstance(val, str) or len(val) != 64 or any(c not in "0123456789abcdef" for c in val):
        raise ValueError(f"Invalid 64-hex SHA-256 digest at {ctx}: {val!r}")
    return val


def _require_bool(val: Any, ctx: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Expected strict bool at {ctx}, got {type(val).__name__}: {val!r}")
    return val


def _require_int(val: Any, ctx: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Expected strict int at {ctx}, got {type(val).__name__}: {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"Integer at {ctx} below minimum {min_val}: {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"Integer at {ctx} above maximum {max_val}: {val}")
    return val


def _require_float(val: Any, ctx: str, *, min_val: float | None = None, max_val: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected finite number at {ctx}, got {type(val).__name__}: {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Nonfinite number at {ctx}: {val!r}")
    if min_val is not None and f < min_val:
        raise ValueError(f"Number at {ctx} below minimum {min_val}: {f}")
    if max_val is not None and f > max_val:
        raise ValueError(f"Number at {ctx} above maximum {max_val}: {f}")
    return f


_V1_MACS_CACHE: dict[str, dict[str, Any]] | None = None
_V6A_SPEC_CACHE: dict[int, dict[str, Any]] = {}
_ARM_PARAM_PROFILE_CACHE: dict[tuple[str, str, bool], dict[str, Any]] = {}


def _require_float_close(val: Any, expected: float, ctx: str, *, atol: float = 1e-9) -> float:
    f = _require_float(val, ctx)
    if abs(f - expected) > atol:
        raise ValueError(f"Value mismatch at {ctx}: got {f!r}, expected {expected!r} (atol={atol})")
    return f


def _check_rounded_cert_and_error(
    m_cert: float,
    m_act: float,
    eps_val: float,
    ctx: str,
) -> None:
    """Enforce exact zero-tolerance error & monotonic rounded cert/error ordering (R7-5)."""
    if eps_val == 0.0:
        if m_cert != 0.0 or m_act != 0.0:
            raise ValueError(
                f"Invalid zero-tolerance evidence at {ctx}: expected exact cert=0.0 and actual=0.0, "
                f"got cert={m_cert}, actual={m_act}"
            )
    else:
        if m_cert > eps_val + 1e-12:
            raise ValueError(f"{ctx}: cert({m_cert}) exceeds tolerance eps={eps_val}")
        if m_act > eps_val + 1e-12:
            raise ValueError(f"{ctx}: actual({m_act}) exceeds tolerance eps={eps_val}")
        # Rounding to 6 decimals is monotone non-decreasing, so actual <= cert implies rounded_actual <= rounded_cert!
        if m_act > m_cert + 1e-12:
            raise ValueError(f"{ctx}: actual({m_act}) > cert({m_cert})")


def _expected_v1_macs_table() -> dict[str, dict[str, Any]]:
    """Recompute immutable analytical V1 vision & T2b MACs across P in {64, 256, 1024, 4096} (R7-6)."""
    global _V1_MACS_CACHE
    if _V1_MACS_CACHE is not None:
        return _V1_MACS_CACHE
    with torch.random.fork_rng(devices=[]):
        m67_ref = v67.ChordV67(
            vocab=20, dim=256, depth=4, n_heads=4, max_len=256,
            tie_embeddings=True, window=24, chunk_size=32,
            enable_vision=True, img_channels=3, patch_size=4, max_grid=32,
            vis_dim=128, vis_depth=2, vis_heads=4, n_summary_tokens=8,
            enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
        )
        m66_ref = v66.ChordV66(
            vocab=20, dim=256, depth=4, n_heads=4, max_len=256,
            tie_embeddings=True, window=24, chunk_size=32,
            enable_vision=True, img_channels=3, patch_size=4,
            vis_dim=128, vis_depth=2, vis_heads=4, n_summary_tokens=8,
            enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
        )
    table: dict[str, dict[str, Any]] = {}
    for img_sz, p_cnt in ((32, 64), (64, 256), (128, 1024), (256, 4096)):
        hp = wp = img_sz // 4
        mac67 = call_estimate_macs_v67(m67_ref, seq_len=13, img_hw=(img_sz, img_sz), query_len=1)
        mac66 = call_estimate_macs_v67(m66_ref, seq_len=13, img_hw=(img_sz, img_sz), query_len=1)
        table[f"P_{p_cnt}"] = {
            "img_size": img_sz,
            "grid_hw": [hp, wp],
            "n_patches": p_cnt,
            "v67_vision_macs": int(mac67["vision_stem_macs"]),
            "v67_vision_lean_dominant_macs": int(mac67["vision_lean_dominant_macs"]),
            "v67_vision_scan_macs": int(mac67["vision_scan_macs"]),
            "v66_vision_macs": int(mac66["vision_stem_macs"]),
            "vision_mac_reduction_x": round(mac66["vision_stem_macs"] / max(1, mac67["vision_stem_macs"]), 3),
            "v67_total_forward_macs_t2b_q1": int(mac67["total_forward_macs"]),
            "v66_total_forward_macs_t2b_q1": int(mac66["total_forward_macs"]),
            "total_mac_reduction_x": round(mac66["total_forward_macs"] / max(1, mac67["total_forward_macs"]), 3),
        }
    del m67_ref, m66_ref
    _V1_MACS_CACHE = table
    return table


def _expected_v6a_spec(d_w: int) -> dict[str, Any]:
    """Recompute immutable V6a Clos-3 vs Dense parameter counts, NS FLOPs, & ratios from runner formulas."""
    cached = _V6A_SPEC_CACHE.get(d_w)
    if cached is not None:
        return cached
    import models_chord_v62 as v62

    fine_dim = 128
    k_reads = d_w // 64
    d_mem = 64
    mf = d_w // fine_dim
    with torch.device("meta"):
        af_c = v62.ClosMonarchLinear(fine_dim, fine_dim, factors=3)
        af, bf = int(af_c.a), int(af_c.b)
        c_ref = v62.ClosMonarchLinear(d_w, d_w, factors=3)
        a_w, b_w = int(c_ref.a), int(c_ref.b)
        sh_dense = v67.SemanticEvidenceHeadV67(
            rail_dim=d_w, fine_dim=fine_dim, k_reads=k_reads, d_mem=d_mem, semantic_proj_mode="dense",
        )
        sh_clos3 = v67.SemanticEvidenceHeadV67(
            rail_dim=d_w, fine_dim=fine_dim, k_reads=k_reads, d_mem=d_mem, semantic_proj_mode="clos3",
        )
        p_dense = int(sum(p.numel() for p in sh_dense.parameters()))
        p_clos3 = int(sum(p.numel() for p in sh_clos3.parameters()))
        del af_c, c_ref, sh_dense, sh_clos3

    ns_dense = (
        4 * _lean_rect_ns_cubic_flops(d_w, d_w, 7)
        + 2 * _lean_rect_ns_cubic_flops(d_w, fine_dim, 7)
        + _lean_rect_ns_cubic_flops(d_w, 2, 7)
        + _lean_rect_ns_cubic_flops(d_w, 2 * d_w, 7)
    )
    ns_clos3 = (
        4 * _lean_clos3_ns_flops(1, a_w, b_w, 7)
        + 2 * _lean_clos3_ns_flops(mf, af, bf, 7)
        + _lean_rect_ns_cubic_flops(d_w, 2, 7)
        + _lean_clos3_ns_flops(2, a_w, b_w, 7)
    )
    spec = {
        "dim": d_w,
        "k_reads": k_reads,
        "d_mem": d_mem,
        "fine_dim": fine_dim,
        "clos_ab": [a_w, b_w],
        "dense_semantic_params": p_dense,
        "clos3_semantic_params": p_clos3,
        "param_reduction_x": round(p_dense / max(1, p_clos3), 3),
        "dense_ns_cubic_flops_7step": ns_dense,
        "clos3_ns_cubic_flops_7step": ns_clos3,
        "ns_flop_speedup_x": round(ns_dense / max(1, ns_clos3), 2),
    }
    _V6A_SPEC_CACHE[d_w] = spec
    return spec


def _expected_arm_param_profile(stage_code: str, arm_name: str, smoke: bool) -> dict[str, Any]:
    """Compute immutable expected model parameter, optimizer-state byte, & effective-group profile (R7-6 / R8-5)."""
    cache_key = (stage_code, arm_name, bool(smoke))
    cached = _ARM_PARAM_PROFILE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    dim = 64 if smoke else 256
    n_heads = 2 if smoke else 4
    vis_dim = 64 if smoke else 128
    vis_depth = 1 if smoke else 2
    vis_heads = 2 if smoke else 4
    sem_k = 2 if smoke else 4
    sem_d = 32 if smoke else 64
    window = 16 if smoke else 24
    chunk_size = 16 if smoke else 32
    is_v66 = (arm_name == "ChordV66_Polar")

    exp_base_lr: float | None = None
    exp_base_wd = 0.01
    exp_rms_floor = 0.0
    exp_guard_gamma = 0.0
    exp_rect_block_size: int | None = None
    exp_ns_cadence = 1
    exp_block_polar_method = "svd"

    if stage_code == "V3":
        multimodal = True
        vocab, depth, max_len, n_summary, sp_mode = 20, (2 if smoke else 4), 128, (4 if smoke else 8), "dense"
        exp_base_lr = 1.5e-3
        if arm_name in ("ChordV67_ATG_O6_Guarded", "ChordV67_ATG_O6_GAT_Guarded"):
            exp_rms_floor, exp_guard_gamma = 1e-4, 0.1
    elif stage_code == "V4":
        multimodal = True
        vocab, depth, max_len, n_summary, sp_mode = 17, (2 if smoke else 4), 128, (4 if smoke else 16), "dense"
        exp_base_lr = 1.5e-3
    elif stage_code == "V5_TS":
        multimodal = False
        vocab, depth, max_len, n_summary, sp_mode = 256, (2 if smoke else 6), (32 if smoke else 512) + 16, 0, "dense"
        exp_base_lr = 1.2e-3
    elif stage_code == "V5_MQAR":
        multimodal = False
        vocab = 64 if smoke else 128
        depth = 2 if smoke else 4
        max_len = (32 if smoke else 256) + 16
        n_summary, sp_mode = 0, "dense"
        exp_base_lr = 1.5e-3
    elif stage_code == "V6B":
        multimodal = True
        vocab, depth, max_len, n_summary = 20, (2 if smoke else 4), 128, (4 if smoke else 8)
        sp_mode = "clos3" if arm_name in ("Clos3Sem_Cadence1", "Clos3Sem_Cadence4") else "dense"
        exp_base_lr = 1.5e-3
        if arm_name == "DenseSem_BlockPolar":
            exp_rect_block_size = 32 if smoke else 64
            exp_block_polar_method = "ns"
        if arm_name == "Clos3Sem_Cadence4":
            exp_ns_cadence = 4
    else:
        raise ValueError(f"Unknown stage_code for param profile: {stage_code!r}")

    with torch.random.fork_rng(devices=[]):
        if is_v66:
            if multimodal:
                m: nn.Module = v66.ChordV66(
                    vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=max_len,
                    tie_embeddings=True, window=window, chunk_size=chunk_size, n_protected_heads=1,
                    enable_vision=True, img_channels=3, patch_size=4,
                    vis_dim=vis_dim, vis_depth=vis_depth, vis_heads=vis_heads, n_summary_tokens=n_summary,
                    enable_semantic_head=True, semantic_k_reads=sem_k, semantic_d_mem=sem_d,
                    semantic_page_size=16, semantic_open_pages=4,
                )
            else:
                m = v66.ChordV66(
                    vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=max_len,
                    tie_embeddings=True, window=window, chunk_size=chunk_size, n_protected_heads=1,
                    enable_vision=False, enable_semantic_head=True,
                    semantic_k_reads=sem_k, semantic_d_mem=sem_d,
                )
        else:
            if multimodal:
                m = v67.ChordV67(
                    vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=max_len,
                    tie_embeddings=True, window=window, chunk_size=chunk_size, n_protected_heads=1,
                    enable_vision=True, img_channels=3, patch_size=4, max_grid=32,
                    vis_dim=vis_dim, vis_depth=vis_depth, vis_heads=vis_heads, n_summary_tokens=n_summary,
                    rail_gain_cap=0.04, tile_size=4, use_cuda_scan=False,
                    enable_semantic_head=True, semantic_k_reads=sem_k, semantic_d_mem=sem_d,
                    semantic_page_size=16, semantic_open_pages=4, semantic_proj_mode=sp_mode,
                )
            else:
                m = v67.ChordV67(
                    vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=max_len,
                    tie_embeddings=True, window=window, chunk_size=chunk_size, n_protected_heads=1,
                    enable_vision=False, enable_semantic_head=True,
                    semantic_k_reads=sem_k, semantic_d_mem=sem_d,
                )
        profile: dict[str, Any] = dict(count_model_params(m, multimodal=multimodal))
        if is_v66:
            # Reconstruct exact canonical v6.6 Polar leg vs non-leg AdamW state bytes, adamw_groups, & effective groups (R7-6 / R8-5!)
            inactive_ids: set[int] = set()
            if not multimodal:
                vs = getattr(m, "vision_stem", None)
                if vs is not None:
                    inactive_ids.update(id(p) for p in vs.parameters())
                sh = getattr(m, "semantic_head", None)
                if sh is not None:
                    for attr in ("wk_fine", "wv_fine", "fine_pos_proj"):
                        sub = getattr(sh, attr, None)
                        if isinstance(sub, nn.Module):
                            inactive_ids.update(id(p) for p in sub.parameters())
            lr_use = exp_base_lr if exp_base_lr is not None else 1e-3
            grps = m.optimizer_param_groups(base_lr=lr_use, base_wd=exp_base_wd, use_mup=True, use_polar=True)
            o_ref = opt66.ChordClosPolarOptim(
                grps, lr=lr_use, weight_decay=exp_base_wd, use_polar=True, ns_steps=7,
                polar_lr_scale=1.0, polar_rms_floor=0.0,
            )
            exp_leg_b = 0
            exp_non_leg_b = 0
            exp_adamw_g = 0
            for g in o_ref.param_groups:
                is_leg = o_ref._group_uses_polar(g)
                if not is_leg:
                    exp_adamw_g += 1
                for p in g["params"]:
                    if id(p) in inactive_ids:
                        continue
                    if is_leg:
                        k = int(p.size(-1))
                        n_blk = int(p.numel()) // (k * k)
                        exp_leg_b += (int(p.numel()) + n_blk) * 4
                    else:
                        exp_non_leg_b += 8 * int(p.numel())
            profile["v66_expected_adamw_groups"] = int(exp_adamw_g)
            profile["v66_expected_leg_state_bytes"] = int(exp_leg_b)
            profile["v66_expected_non_leg_adamw_bytes"] = int(exp_non_leg_b)
            if exp_base_lr is not None:
                profile["expected_effective_optimizer_groups"] = collect_effective_group_lrs(o_ref, exp_base_lr)
            del o_ref, grps
        elif exp_base_lr is not None:
            # Reconstruct exact canonical ATG O6 effective_optimizer_groups inventory (R8-5 + Part V.4 norm_box_bound=4.0!)
            grps = m.optimizer_param_groups(base_lr=exp_base_lr, base_wd=exp_base_wd, use_mup=True)
            o_ref = opt67.ChordATGOptim(
                grps, lr=exp_base_lr, weight_decay=exp_base_wd, mode="O6",
                polar_lr_scale=1.0, rms_floor=exp_rms_floor, guard_gamma=exp_guard_gamma,
                rect_block_size=exp_rect_block_size, ns_cadence=exp_ns_cadence,
                block_polar_method=exp_block_polar_method,
            )
            eff_ref = collect_effective_group_lrs(o_ref, exp_base_lr)
            if not any(g["kind"] == "scalar_softsign" and g.get("box_bounds") == [-4.0, 4.0] for g in eff_ref):
                raise RuntimeError(
                    f"Canonical ATG O6 profile missing Lean Part V.4 norm_box_bound=[-4.0, 4.0] group for {stage_code}.{arm_name}"
                )
            profile["expected_effective_optimizer_groups"] = eff_ref
            del o_ref, grps
        del m
    _ARM_PARAM_PROFILE_CACHE[cache_key] = profile
    return profile


def _validate_effective_optimizer_groups(
    actual_groups: Any,
    expected_groups: list[dict[str, Any]],
    ctx: str,
) -> None:
    """Strictly reconcile published `effective_optimizer_groups` against canonical geometry & LR/WD spec (R8-5)."""
    if not isinstance(actual_groups, list) or len(actual_groups) != len(expected_groups) or not actual_groups:
        raise ValueError(
            f"Invalid effective_optimizer_groups at {ctx}: expected non-empty list of length "
            f"{len(expected_groups)}, got {type(actual_groups).__name__} "
            f"(len={len(actual_groups) if isinstance(actual_groups, list) else 'n/a'})"
        )
    for g_idx, (act_g, exp_g) in enumerate(zip(actual_groups, expected_groups)):
        g_ctx = f"{ctx}.effective_optimizer_groups[{g_idx}]"
        if not isinstance(act_g, dict) or set(act_g.keys()) != set(exp_g.keys()):
            raise ValueError(
                f"Key mismatch at {g_ctx}: got {sorted(act_g.keys()) if isinstance(act_g, dict) else type(act_g).__name__}, "
                f"expected {sorted(exp_g.keys())}"
            )
        for k, exp_v in exp_g.items():
            act_v = act_g.get(k)
            if isinstance(exp_v, bool):
                if _require_bool(act_v, f"{g_ctx}.{k}") != exp_v:
                    raise ValueError(f"Boolean mismatch at {g_ctx}.{k}: got {act_v!r}, expected {exp_v!r}")
            elif isinstance(exp_v, int):
                _require_int(act_v, f"{g_ctx}.{k}", min_val=exp_v, max_val=exp_v)
            elif isinstance(exp_v, float):
                _require_float_close(act_v, exp_v, f"{g_ctx}.{k}", atol=1e-9)
            elif isinstance(exp_v, str):
                if _require_nonempty_str(act_v, f"{g_ctx}.{k}") != exp_v:
                    raise ValueError(f"String mismatch at {g_ctx}.{k}: got {act_v!r}, expected {exp_v!r}")
            elif exp_v is None:
                if act_v is not None:
                    raise ValueError(f"Expected None at {g_ctx}.{k}, got {act_v!r}")
            elif isinstance(exp_v, list):
                if not isinstance(act_v, list) or len(act_v) != len(exp_v):
                    raise ValueError(f"List mismatch at {g_ctx}.{k}: got {act_v!r}, expected {exp_v!r}")
                for bi, (ab, eb) in enumerate(zip(act_v, exp_v)):
                    _require_float_close(ab, float(eb), f"{g_ctx}.{k}[{bi}]", atol=1e-9)
            else:
                if act_v != exp_v:
                    raise ValueError(f"Mismatch at {g_ctx}.{k}: got {act_v!r}, expected {exp_v!r}")


def _require_trained_arm(
    arm_obj: Any,
    *,
    kind: str,
    ctx: str,
    expected_opt_type: str,
    expected_steps: int,
    expected_param_profile: dict[str, Any],
    expected_guard: tuple[bool, float, float] | None = None,
    expected_opt_guard_active: bool = False,
    expected_gat_weight: float | None = None,
    expected_rail_norm_cap: float | None = None,
    expected_v6b_cfg: tuple[str, int | None, int, str] | None = None,
) -> None:
    """Strict immutable-spec validator for trained arm metrics, optimizer state, step accounting, & finiteness."""
    if not isinstance(arm_obj, dict):
        raise ValueError(f"Expected dict for {ctx}, got {type(arm_obj).__name__}")

    # Step & commitment accounting reconciled against immutable expected_steps & optimizer family!
    att = _require_int(
        arm_obj.get("attempted_steps"),
        f"{ctx}.attempted_steps",
        min_val=expected_steps,
        max_val=expected_steps,
    )
    calls = _require_int(arm_obj.get("optimizer_step_calls"), f"{ctx}.optimizer_step_calls", min_val=0, max_val=att)
    amp_sk = _require_int(arm_obj.get("amp_skipped_steps"), f"{ctx}.amp_skipped_steps", min_val=0, max_val=att)
    nf_sk = _require_int(arm_obj.get("optimizer_nonfinite_skips"), f"{ctx}.optimizer_nonfinite_skips", min_val=0, max_val=calls)
    c_min = _require_int(arm_obj.get("optimizer_committed_steps_min"), f"{ctx}.optimizer_committed_steps_min", min_val=0, max_val=calls)
    c_max = _require_int(arm_obj.get("optimizer_committed_steps_max"), f"{ctx}.optimizer_committed_steps_max", min_val=0, max_val=calls)
    c_rep = _require_int(arm_obj.get("optimizer_committed_steps"), f"{ctx}.optimizer_committed_steps", min_val=0, max_val=calls)
    mismatch = _require_bool(arm_obj.get("optimizer_partial_step_mismatch"), f"{ctx}.optimizer_partial_step_mismatch")
    if calls + amp_sk != att:
        raise ValueError(f"Inconsistent step accounting at {ctx}: calls({calls}) + amp_skips({amp_sk}) != attempted({att})")
    if not (0 <= c_min <= c_rep <= c_max <= calls <= att):
        raise ValueError(
            f"Impossible commitment bounds at {ctx}: min={c_min}, rep={c_rep}, max={c_max}, calls={calls}, attempted={att}"
        )
    if c_rep != c_min or mismatch != (c_min != c_max):
        raise ValueError(f"Inconsistent commit accounting at {ctx}: min={c_min}, max={c_max}, rep={c_rep}, mismatch={mismatch}")

    # Exact model parameter profile verification against immutable architecture spec!
    exp_tot_p = int(expected_param_profile["total_params"])
    exp_act_p = int(expected_param_profile["structurally_active_params"])
    exp_inact_p = int(expected_param_profile["structurally_inactive_params"])
    exp_vis_p = int(expected_param_profile["vision_stem_params"])
    exp_sem_p = int(expected_param_profile["semantic_head_params"])
    exp_bb_p = int(expected_param_profile["backbone_params"])

    arm_total_p = _require_int(arm_obj.get("total_params"), f"{ctx}.total_params", min_val=exp_tot_p, max_val=exp_tot_p)
    _require_int(
        arm_obj.get("structurally_active_params"),
        f"{ctx}.structurally_active_params",
        min_val=exp_act_p,
        max_val=exp_act_p,
    )
    _require_int(
        arm_obj.get("structurally_inactive_params"),
        f"{ctx}.structurally_inactive_params",
        min_val=exp_inact_p,
        max_val=exp_inact_p,
    )
    _require_int(
        arm_obj.get("vision_stem_params"),
        f"{ctx}.vision_stem_params",
        min_val=exp_vis_p,
        max_val=exp_vis_p,
    )
    _require_int(
        arm_obj.get("semantic_head_params"),
        f"{ctx}.semantic_head_params",
        min_val=exp_sem_p,
        max_val=exp_sem_p,
    )
    _require_int(
        arm_obj.get("backbone_params"),
        f"{ctx}.backbone_params",
        min_val=exp_bb_p,
        max_val=exp_bb_p,
    )

    # Optimizer persistent state, exact expected family/mode, exact allocation, & exact byte economics!
    ost = arm_obj.get("optimizer_state")
    if not isinstance(ost, dict):
        raise ValueError(f"Expected dict for {ctx}.optimizer_state, got {type(ost).__name__}")
    opt_type = _require_nonempty_str(ost.get("optimizer_type"), f"{ctx}.optimizer_state.optimizer_type")
    if opt_type != expected_opt_type:
        raise ValueError(
            f"Unexpected optimizer_type at {ctx}.optimizer_state: got {opt_type!r}, expected {expected_opt_type!r}"
        )
    tot_bytes = _require_int(ost.get("total_persistent_bytes"), f"{ctx}.optimizer_state.total_persistent_bytes", min_val=0)
    ost_total_p = _require_int(
        ost.get("total_params"),
        f"{ctx}.optimizer_state.total_params",
        min_val=exp_tot_p,
        max_val=exp_tot_p,
    )
    alloc_p = _require_int(ost.get("allocated_params"), f"{ctx}.optimizer_state.allocated_params", min_val=0, max_val=exp_tot_p)
    adamw_g = _require_int(ost.get("adamw_groups"), f"{ctx}.optimizer_state.adamw_groups", min_val=0)
    _require_int(
        ost.get("adamw_equiv_bytes"),
        f"{ctx}.optimizer_state.adamw_equiv_bytes",
        min_val=8 * exp_tot_p,
        max_val=8 * exp_tot_p,
    )
    bpa = _require_float(ost.get("bytes_per_allocated_param"), f"{ctx}.optimizer_state.bytes_per_allocated_param", min_val=0.0)
    sav_pct = _require_float(ost.get("savings_vs_adamw_pct"), f"{ctx}.optimizer_state.savings_vs_adamw_pct")

    if expected_opt_type == "ChordATGOptim_O6":
        ost_nf = _require_int(ost.get("nonfinite_skips"), f"{ctx}.optimizer_state.nonfinite_skips", min_val=0)
        if ost_nf != nf_sk:
            raise ValueError(
                f"ATG nonfinite_skips mismatch at {ctx}: step_acct={nf_sk} vs optimizer_state={ost_nf}"
            )
        exp_committed = calls - nf_sk
        if c_min != exp_committed or c_max != exp_committed or c_rep != exp_committed or mismatch:
            raise ValueError(
                f"Canonical ATG step reconciliation failed at {ctx}: expected committed={exp_committed} "
                f"(calls={calls} - nf_skips={nf_sk}), got min={c_min}, rep={c_rep}, max={c_max}, mismatch={mismatch}"
            )
        if adamw_g != 0:
            raise ValueError(f"ATG O6 arm {ctx} must have adamw_groups == 0, got {adamw_g}")
        exp_alloc = exp_act_p if exp_committed > 0 else 0
        if alloc_p != exp_alloc:
            raise ValueError(
                f"ATG O6 allocated_params mismatch at {ctx}: got {alloc_p}, expected {exp_alloc} "
                f"(committed={exp_committed}, structurally_active={exp_act_p})"
            )
        exp_bytes = 4 * exp_alloc
        if tot_bytes != exp_bytes:
            raise ValueError(
                f"ATG O6 exact 4N byte invariant violated at {ctx}: bytes={tot_bytes} != 4 * expected_alloc({exp_alloc})"
            )
        exp_bpa = 4.0 if exp_alloc > 0 else 0.0
        exp_sav = 50.0 if exp_alloc > 0 else 0.0
        if abs(bpa - exp_bpa) > 1e-4:
            raise ValueError(f"ATG O6 bytes_per_allocated_param mismatch at {ctx}: got {bpa}, expected {exp_bpa}")
        if abs(sav_pct - exp_sav) > 1e-4:
            raise ValueError(f"ATG O6 savings_vs_adamw_pct mismatch at {ctx}: got {sav_pct}, expected {exp_sav}")
        g_checks = _require_int(ost.get("guard_checks"), f"{ctx}.optimizer_state.guard_checks", min_val=0)
        g_restarts = _require_int(ost.get("guard_restarts"), f"{ctx}.optimizer_state.guard_restarts", min_val=0, max_val=g_checks)
        g_rr = _require_float(ost.get("guard_restart_rate"), f"{ctx}.optimizer_state.guard_restart_rate", min_val=0.0, max_val=1.0)
        exp_rr = round(g_restarts / g_checks, 6) if g_checks > 0 else 0.0
        if abs(g_rr - exp_rr) > 1e-6:
            raise ValueError(
                f"ATG guard_restart_rate mismatch at {ctx}: got {g_rr}, expected {exp_rr} "
                f"(restarts={g_restarts}, checks={g_checks})"
            )
        if expected_opt_guard_active:
            if exp_committed > 0 and g_checks <= 0:
                raise ValueError(f"Guarded ATG arm {ctx} has guard_checks={g_checks} after {exp_committed} committed steps")
        else:
            if g_checks != 0 or g_restarts != 0 or g_rr != 0.0:
                raise ValueError(
                    f"Unguarded ATG arm {ctx} has nonzero guard stats: checks={g_checks}, restarts={g_restarts}, rate={g_rr}"
                )
        if expected_guard is not None:
            exp_g_on, exp_rf, exp_gg = expected_guard
            if _require_bool(arm_obj.get("guard_enabled"), f"{ctx}.guard_enabled") != exp_g_on:
                raise ValueError(f"Unexpected guard_enabled at {ctx}: expected {exp_g_on}")
            _require_float_close(arm_obj.get("rms_floor"), exp_rf, f"{ctx}.rms_floor", atol=1e-12)
            _require_float_close(arm_obj.get("guard_gamma"), exp_gg, f"{ctx}.guard_gamma", atol=1e-12)
    elif expected_opt_type == "ChordClosPolarOptim_v66":
        if nf_sk != 0:
            raise ValueError(f"ChordClosPolarOptim_v66 arm {ctx} cannot report nonfinite_skips={nf_sk}")
        exp_committed = calls
        if c_min != exp_committed or c_max != exp_committed or c_rep != exp_committed or mismatch:
            raise ValueError(
                f"Canonical v6.6 Polar step reconciliation failed at {ctx}: expected committed={exp_committed}, "
                f"got min={c_min}, rep={c_rep}, max={c_max}, mismatch={mismatch}"
            )
        exp_v66_adamw_g = int(expected_param_profile["v66_expected_adamw_groups"])
        if adamw_g != exp_v66_adamw_g:
            raise ValueError(
                f"ChordClosPolarOptim_v66 arm {ctx} adamw_groups mismatch: got {adamw_g}, expected {exp_v66_adamw_g}"
            )
        exp_alloc = exp_act_p if exp_committed > 0 else 0
        if alloc_p != exp_alloc:
            raise ValueError(
                f"v6.6 Polar allocated_params mismatch at {ctx}: got {alloc_p}, expected {exp_alloc} "
                f"(committed={exp_committed}, structurally_active={exp_act_p})"
            )
        exp_leg_b = int(expected_param_profile["v66_expected_leg_state_bytes"]) if exp_alloc > 0 else 0
        exp_non_leg_b = int(expected_param_profile["v66_expected_non_leg_adamw_bytes"]) if exp_alloc > 0 else 0
        exp_tot_v66_b = exp_leg_b + exp_non_leg_b
        leg_b = _require_int(
            ost.get("leg_state_bytes"),
            f"{ctx}.optimizer_state.leg_state_bytes",
            min_val=exp_leg_b,
            max_val=exp_leg_b,
        )
        non_leg_b = _require_int(
            ost.get("non_leg_adamw_bytes"),
            f"{ctx}.optimizer_state.non_leg_adamw_bytes",
            min_val=exp_non_leg_b,
            max_val=exp_non_leg_b,
        )
        if tot_bytes != exp_tot_v66_b or (leg_b + non_leg_b != tot_bytes):
            raise ValueError(
                f"v6.6 Polar state byte breakdown mismatch at {ctx}: leg({leg_b}) + non_leg({non_leg_b}) "
                f"!= expected {exp_leg_b} + {exp_non_leg_b} = {exp_tot_v66_b} (got total={tot_bytes})"
            )
        exp_bpa = round(exp_tot_v66_b / exp_alloc, 4) if exp_alloc > 0 else 0.0
        if abs(bpa - exp_bpa) > 1e-3:
            raise ValueError(f"v6.6 Polar bytes_per_allocated_param mismatch at {ctx}: got {bpa}, expected {exp_bpa}")
        exp_v66_sav = round(100.0 * (1.0 - exp_tot_v66_b / (8 * exp_alloc)), 4) if exp_alloc > 0 else 0.0
        if abs(sav_pct - exp_v66_sav) > 1e-3:
            raise ValueError(f"v6.6 Polar savings_vs_adamw_pct mismatch at {ctx}: got {sav_pct}, expected {exp_v66_sav}")
        if expected_guard is not None:
            exp_g_on, exp_rf, exp_gg = expected_guard
            if _require_bool(arm_obj.get("guard_enabled"), f"{ctx}.guard_enabled") != exp_g_on:
                raise ValueError(f"Unexpected guard_enabled at {ctx}: expected {exp_g_on}")
            _require_float_close(arm_obj.get("rms_floor"), exp_rf, f"{ctx}.rms_floor", atol=1e-12)
            _require_float_close(arm_obj.get("guard_gamma"), exp_gg, f"{ctx}.guard_gamma", atol=1e-12)
    else:
        raise ValueError(f"Unsupported expected_opt_type={expected_opt_type!r} at {ctx}")

    # Optional per-arm GAT weight, final_train_gat bounds/presence, rail_norm cap, & effective_optimizer_groups (R7-6 / R8-5 / R9-6!)
    if expected_gat_weight is not None:
        _require_float_close(arm_obj.get("gat_weight"), expected_gat_weight, f"{ctx}.gat_weight", atol=1e-12)
        if kind == "v3":
            if "final_train_gat" not in arm_obj:
                raise ValueError(f"V3 arm {ctx} missing required key 'final_train_gat'")
            if expected_gat_weight > 0.0:
                _require_float(arm_obj.get("final_train_gat"), f"{ctx}.final_train_gat", min_val=0.0, max_val=5.0 + 1e-6)
            elif arm_obj.get("final_train_gat") is not None:
                raise ValueError(
                    f"Non-GAT arm {ctx} (gat_weight=0.0) must have final_train_gat=None, got {arm_obj.get('final_train_gat')!r}"
                )
    if expected_rail_norm_cap is not None:
        _require_float(
            arm_obj.get("rail_norm_max_abs"),
            f"{ctx}.rail_norm_max_abs",
            min_val=0.0,
            max_val=expected_rail_norm_cap,
        )
    exp_eff_grps = expected_param_profile.get("expected_effective_optimizer_groups")
    if exp_eff_grps is not None:
        _validate_effective_optimizer_groups(arm_obj.get("effective_optimizer_groups"), exp_eff_grps, ctx)

    # Finiteness report + cross-field aggregate reconciliation!
    fin = arm_obj.get("finiteness")
    if not isinstance(fin, dict):
        raise ValueError(f"Expected dict for {ctx}.finiteness, got {type(fin).__name__}")
    for fk in (
        "params_finite",
        "optim_state_finite",
        "all_train_losses_finite",
        "eval_losses_finite",
        "losses_finite",
        "all_finite",
    ):
        _require_bool(fin.get(fk), f"{ctx}.finiteness.{fk}")
    exp_losses_fin = bool(fin["all_train_losses_finite"] and fin["eval_losses_finite"])
    if fin["losses_finite"] != exp_losses_fin:
        raise ValueError(
            f"Contradictory finiteness.losses_finite at {ctx}: got {fin['losses_finite']}, expected {exp_losses_fin}"
        )
    exp_all_fin = bool(fin["params_finite"] and fin["optim_state_finite"] and fin["losses_finite"])
    if fin["all_finite"] != exp_all_fin:
        raise ValueError(
            f"Contradictory finiteness.all_finite at {ctx}: got {fin['all_finite']}, expected {exp_all_fin}"
        )
    all_fin = _require_bool(arm_obj.get("all_finite"), f"{ctx}.all_finite")
    if all_fin != fin["all_finite"]:
        raise ValueError(f"Mismatched all_finite flag at {ctx}: top={all_fin} vs finiteness={fin['all_finite']}")

    # Timing & capacity
    if arm_total_p != ost_total_p:
        raise ValueError(f"Mismatched total_params at {ctx}: arm={arm_total_p} vs optimizer_state={ost_total_p}")
    _require_float(arm_obj.get("train_sec"), f"{ctx}.train_sec", min_val=0.0)
    _require_float(arm_obj.get("ms_per_step"), f"{ctx}.ms_per_step", min_val=0.0)
    _require_float(arm_obj.get("peak_vram_mb"), f"{ctx}.peak_vram_mb", min_val=0.0)

    if kind == "v3":
        _require_float(arm_obj.get("val_acc"), f"{ctx}.val_acc", min_val=0.0, max_val=1.0)
        _require_float(arm_obj.get("swap_acc"), f"{ctx}.swap_acc", min_val=0.0, max_val=1.0)
        _require_float(arm_obj.get("counterfactual_both_acc"), f"{ctx}.counterfactual_both_acc", min_val=0.0, max_val=1.0)
        _require_float(arm_obj.get("val_ce_loss"), f"{ctx}.val_ce_loss", min_val=0.0)
        _require_float(arm_obj.get("final_train_ce"), f"{ctx}.final_train_ce", min_val=0.0)
    elif kind == "v4":
        _require_float(arm_obj.get("val_acc"), f"{ctx}.val_acc", min_val=0.0, max_val=1.0)
        _require_float(arm_obj.get("quad2cls_acc"), f"{ctx}.quad2cls_acc", min_val=0.0, max_val=1.0)
        _require_float(arm_obj.get("cls2quad_acc"), f"{ctx}.cls2quad_acc", min_val=0.0, max_val=1.0)
        _require_float(arm_obj.get("val_ce_loss"), f"{ctx}.val_ce_loss", min_val=0.0)
        _require_float(arm_obj.get("final_train_loss"), f"{ctx}.final_train_loss", min_val=0.0)
    elif kind == "v5_ts":
        _require_float(arm_obj.get("val_nll"), f"{ctx}.val_nll", min_val=0.0)
        _require_float(arm_obj.get("val_bpb"), f"{ctx}.val_bpb", min_val=0.0)
        _require_float(arm_obj.get("final_train_loss"), f"{ctx}.final_train_loss", min_val=0.0)
        _require_float(arm_obj.get("toks_per_sec"), f"{ctx}.toks_per_sec", min_val=0.0)
        ppl_ov = _require_bool(arm_obj.get("val_ppl_overflow"), f"{ctx}.val_ppl_overflow")
        if not ppl_ov:
            _require_float(arm_obj.get("val_ppl"), f"{ctx}.val_ppl", min_val=1.0)
    elif kind == "v5_mqar":
        _require_float(arm_obj.get("val_acc"), f"{ctx}.val_acc", min_val=0.0, max_val=1.0)
        _require_float(arm_obj.get("final_train_loss"), f"{ctx}.final_train_loss", min_val=0.0)
        _require_float(arm_obj.get("toks_per_sec"), f"{ctx}.toks_per_sec", min_val=0.0)
    elif kind == "v6_t2b":
        _require_float(arm_obj.get("val_acc"), f"{ctx}.val_acc", min_val=0.0, max_val=1.0)
        _require_float(arm_obj.get("val_ce_loss"), f"{ctx}.val_ce_loss", min_val=0.0)
        _require_float(arm_obj.get("final_train_ce"), f"{ctx}.final_train_ce", min_val=0.0)
        sp_mode = _require_nonempty_str(arm_obj.get("semantic_proj_mode"), f"{ctx}.semantic_proj_mode")
        cad_val = _require_int(arm_obj.get("ns_cadence"), f"{ctx}.ns_cadence", min_val=1)
        bp_val = _require_nonempty_str(arm_obj.get("block_polar_method"), f"{ctx}.block_polar_method")
        rb_val = arm_obj.get("rect_block_size")
        if rb_val is not None:
            _require_int(rb_val, f"{ctx}.rect_block_size", min_val=1)
        if expected_v6b_cfg is not None:
            exp_sp, exp_rb, exp_cad, exp_bp = expected_v6b_cfg
            if sp_mode != exp_sp or rb_val != exp_rb or cad_val != exp_cad or bp_val != exp_bp:
                raise ValueError(
                    f"V6b arm config mismatch at {ctx}: got (semantic_proj_mode={sp_mode!r}, "
                    f"rect_block_size={rb_val!r}, ns_cadence={cad_val!r}, block_polar_method={bp_val!r}), "
                    f"expected ({exp_sp!r}, {exp_rb!r}, {exp_cad!r}, {exp_bp!r})"
                )


def _require_tier_histogram(
    hist: Any, expected_total: int, ctx: str, *, require_all_tier2: bool = False
) -> tuple[int, int, int]:
    if not isinstance(hist, dict) or set(hist.keys()) != {"tier0", "tier1", "tier2"}:
        raise ValueError(f"Invalid tier_histogram at {ctx}: {hist!r}")
    t0 = _require_int(hist.get("tier0"), f"{ctx}.tier0", min_val=0)
    t1 = _require_int(hist.get("tier1"), f"{ctx}.tier1", min_val=0)
    t2 = _require_int(hist.get("tier2"), f"{ctx}.tier2", min_val=0)
    if t0 + t1 + t2 != expected_total:
        raise ValueError(f"tier_histogram sum {t0}+{t1}+{t2} != expected {expected_total} at {ctx}")
    if require_all_tier2 and (t0 != 0 or t1 != 0 or t2 != expected_total):
        raise ValueError(f"Expected 100% Tier-2 opening at zero tolerance at {ctx}, got {hist!r}")
    return t0, t1, t2


def _validate_aggregate_3tier_opening(
    *,
    hist: Any,
    n_queries: int,
    n_tiles: int,
    records_per_tile: int,
    mean_tiles_opened: float,
    mean_records_read: float | None,
    mean_open_fraction: float | None,
    eps_val: float,
    ctx: str,
) -> tuple[int, int, int, int]:
    """Reconcile tier_histogram, mean_tiles_opened, mean_records_read, & mean_open_fraction on equal-sized tiles (R8-4 / R10-4)."""
    t0, t1, t2 = _require_tier_histogram(
        hist, n_queries, f"{ctx}.tier_histogram", require_all_tier2=(eps_val == 0.0)
    )
    if eps_val == 0.0:
        if mean_tiles_opened != float(n_tiles):
            raise ValueError(f"{ctx}: zero-tol must open all {n_tiles} tiles, got mean_tiles_opened={mean_tiles_opened}")
        if mean_records_read is not None and mean_records_read != float(n_tiles * records_per_tile):
            raise ValueError(
                f"{ctx}: zero-tol must read all {n_tiles * records_per_tile} records, got mean_records_read={mean_records_read}"
            )
        if mean_open_fraction is not None and mean_open_fraction != 1.0:
            raise ValueError(f"{ctx}: zero-tol mean_open_fraction must be 1.0, got {mean_open_fraction}")
        return t0, t1, t2, n_queries * n_tiles

    # Tier 0 / Tier 1 queries open 0 tiles; each Tier 2 query opens an integer in [1, n_tiles].
    # Thus total opened tiles K is an exact integer in [t2, n_tiles * t2] with canonical exact rounded means.
    if t2 == 0 and mean_tiles_opened != 0.0:
        raise ValueError(
            f"{ctx}: tier_histogram has tier2=0 (all queries Tier-0/1), "
            f"so mean_tiles_opened must be 0.0, got {mean_tiles_opened}"
        )
    k_est = int(round(mean_tiles_opened * n_queries))
    if not (t2 <= k_est <= n_tiles * t2) or abs(round(k_est / n_queries, 3) - mean_tiles_opened) > 1e-12:
        raise ValueError(
            f"{ctx}: mean_tiles_opened={mean_tiles_opened} is incompatible with tier2={t2}/{n_queries} "
            f"(valid integer-sum range [{round(t2 / n_queries, 3)}, {round((n_tiles * t2) / n_queries, 3)}], "
            f"nearest integer sum K={k_est} -> {round(k_est / n_queries, 3)})"
        )
    if mean_records_read is not None:
        exp_recs = round((records_per_tile * k_est) / n_queries, 2)
        if abs(mean_records_read - exp_recs) > 1e-12:
            raise ValueError(
                f"{ctx}: mean_records_read={mean_records_read} != expected {exp_recs} "
                f"(from {records_per_tile} * K={k_est} / {n_queries})"
            )
    if mean_open_fraction is not None:
        exp_frac = round(k_est / (n_queries * n_tiles), 4)
        if abs(mean_open_fraction - exp_frac) > 1e-12:
            raise ValueError(
                f"{ctx}: mean_open_fraction={mean_open_fraction} != expected {exp_frac} "
                f"(from K={k_est} / ({n_queries} * {n_tiles}))"
            )
    return t0, t1, t2, k_est


def _validate_v2_storage_economics_row(
    row: dict[str, Any],
    *,
    exp_mom: int,
    exp_tot: int,
    raw_kv: int,
    full_cov: int,
    ctx: str,
    check_full_fields: bool = True,
) -> None:
    """Reconcile moment & total summary scalar storage ratios against canonical dK/dV/m economics (R8-4)."""
    _require_int(row.get("moment_scalars_per_page"), f"{ctx}.moment_scalars_per_page", min_val=exp_mom, max_val=exp_mom)
    _require_int(
        row.get("total_summary_scalars_per_page"),
        f"{ctx}.total_summary_scalars_per_page",
        min_val=exp_tot,
        max_val=exp_tot,
    )
    exp_s_rat = round(exp_tot / raw_kv, 4)
    _require_float_close(row.get("storage_ratio_vs_raw_kv"), exp_s_rat, f"{ctx}.storage_ratio_vs_raw_kv", atol=1e-6)
    if check_full_fields:
        _require_int(row.get("raw_page_kv_scalars"), f"{ctx}.raw_page_kv_scalars", min_val=raw_kv, max_val=raw_kv)
        exp_m_rat = round(exp_mom / raw_kv, 4)
        _require_float_close(row.get("moment_ratio_vs_raw_kv"), exp_m_rat, f"{ctx}.moment_ratio_vs_raw_kv", atol=1e-6)
        comp = row.get("moment_compression_vs_full")
        if exp_mom > 0:
            _require_float_close(comp, round(full_cov / exp_mom, 2), f"{ctx}.moment_compression_vs_full", atol=1e-6)
        elif comp is not None:
            raise ValueError(f"{ctx}.moment_compression_vs_full expected None for zero_order, got {comp!r}")


def _validate_v3_post_train_audit(
    arm_obj: dict[str, Any],
    *,
    smoke_flag: bool,
    ctx: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate post_train_page_geometry physical bounds & full V2b-equivalent post_train_3tier_lowrank inventory (R8-5 / R9-6)."""
    pg = arm_obj.get("post_train_page_geometry")
    if not isinstance(pg, dict) or set(pg.keys()) != {"compact_r2", "mean_page_radius", "anti_collapse"}:
        raise ValueError(f"Invalid or missing {ctx}.post_train_page_geometry: {pg!r}")
    _require_float(pg.get("compact_r2"), f"{ctx}.post_train_page_geometry.compact_r2", min_val=0.0, max_val=4.0 + 1e-6)
    _require_float(pg.get("mean_page_radius"), f"{ctx}.post_train_page_geometry.mean_page_radius", min_val=0.0, max_val=2.0 + 1e-6)
    _require_float(pg.get("anti_collapse"), f"{ctx}.post_train_page_geometry.anti_collapse", min_val=0.0, max_val=1.0 + 1e-6)

    p3 = arm_obj.get("post_train_3tier_lowrank")
    exp_eps = (("eps_0.5", 0.5), ("eps_0.25", 0.25)) if smoke_flag else (
        ("eps_0.5", 0.5), ("eps_0.25", 0.25), ("eps_0.1", 0.1), ("eps_0.05", 0.05)
    )
    exp_eps_keys = {k for k, _ in exp_eps}
    if not isinstance(p3, dict) or set(p3.keys()) != exp_eps_keys:
        raise ValueError(f"Invalid or missing {ctx}.post_train_3tier_lowrank keys: {sorted(p3.keys()) if isinstance(p3, dict) else type(p3).__name__}")
    exp_dk = 32 if smoke_flag else 64
    exp_ntiles = 4 if smoke_flag else 16
    exp_npatches = exp_ntiles * 16
    exp_nq = 2 if smoke_flag else 32
    exp_raw_kv = 16 * (exp_dk + exp_dk)
    exp_full_cov = exp_dk * exp_dk
    exp_modes = (
        ("zero_order", 0, (exp_dk + exp_dk) + 2),
        ("first_order_full", exp_full_cov, (exp_dk + exp_dk) + exp_full_cov + 2),
        ("first_order_rank8", 8 * (exp_dk + exp_dk), 9 * (exp_dk + exp_dk) + 3),
        ("first_order_rank4", 4 * (exp_dk + exp_dk), 5 * (exp_dk + exp_dk) + 3),
    )
    exp_mode_keys = {m for m, _, _ in exp_modes}
    for ek, eps_val in exp_eps:
        ev = p3.get(ek)
        if not isinstance(ev, dict):
            raise ValueError(f"{ctx}.post_train_3tier_lowrank.{ek} invalid")
        _require_int(ev.get("n_patches"), f"{ctx}.post_3tier.{ek}.n_patches", min_val=exp_npatches, max_val=exp_npatches)
        _require_int(ev.get("n_visible_records_mean"), f"{ctx}.post_3tier.{ek}.n_visible_records_mean", min_val=exp_npatches, max_val=exp_npatches)
        _require_int(ev.get("n_spatial_tiles"), f"{ctx}.post_3tier.{ek}.n_spatial_tiles", min_val=exp_ntiles, max_val=exp_ntiles)
        _require_int(ev.get("n_tiles"), f"{ctx}.post_3tier.{ek}.n_tiles", min_val=exp_ntiles, max_val=exp_ntiles)
        _require_int(ev.get("n_pages"), f"{ctx}.post_3tier.{ek}.n_pages", min_val=exp_ntiles, max_val=exp_ntiles)
        _require_int(ev.get("records_per_page"), f"{ctx}.post_3tier.{ek}.records_per_page", min_val=16, max_val=16)
        _require_int(ev.get("d_k"), f"{ctx}.post_3tier.{ek}.d_k", min_val=exp_dk, max_val=exp_dk)
        _require_int(ev.get("d_v"), f"{ctx}.post_3tier.{ek}.d_v", min_val=exp_dk, max_val=exp_dk)
        _require_float_close(ev.get("eps_tol"), eps_val, f"{ctx}.post_3tier.{ek}.eps_tol", atol=1e-12)
        if not _require_bool(ev.get("include_rail"), f"{ctx}.post_3tier.{ek}.include_rail"):
            raise ValueError(f"{ctx}.post_3tier.{ek}.include_rail must be True")
        if _require_bool(ev.get("uses_independent_k_v8"), f"{ctx}.post_3tier.{ek}.uses_independent_k_v8"):
            raise ValueError(f"{ctx}.post_3tier.{ek}.uses_independent_k_v8 must be False")
        _require_int(ev.get("raw_page_kv_scalars"), f"{ctx}.post_3tier.{ek}.raw_page_kv_scalars", min_val=exp_raw_kv, max_val=exp_raw_kv)
        _require_int(ev.get("full_cov_scalars"), f"{ctx}.post_3tier.{ek}.full_cov_scalars", min_val=exp_full_cov, max_val=exp_full_cov)
        m_dict = ev.get("modes")
        if not isinstance(m_dict, dict) or set(m_dict.keys()) != exp_mode_keys:
            raise ValueError(f"{ctx}.post_3tier.{ek}.modes keys invalid")
        for ml, exp_mom, exp_tot in exp_modes:
            mo = m_dict.get(ml)
            if not isinstance(mo, dict):
                raise ValueError(f"{ctx}.post_3tier.{ek}.{ml} invalid")
            _validate_v2_storage_economics_row(
                mo, exp_mom=exp_mom, exp_tot=exp_tot, raw_kv=exp_raw_kv, full_cov=exp_full_cov,
                ctx=f"{ctx}.post_3tier.{ek}.{ml}", check_full_fields=False,
            )
            _require_int(mo.get("n_queries_evaluated"), f"{ctx}.post_3tier.{ek}.{ml}.n_queries_evaluated", min_val=exp_nq, max_val=exp_nq)
            _require_float(mo.get("cert_valid_rate"), f"{ctx}.post_3tier.{ek}.{ml}.cert_valid_rate", min_val=1.0, max_val=1.0)
            _require_float(mo.get("tol_satisfied_rate"), f"{ctx}.post_3tier.{ek}.{ml}.tol_satisfied_rate", min_val=1.0, max_val=1.0)
            mc = _require_float(mo.get("mean_cert_l2"), f"{ctx}.post_3tier.{ek}.{ml}.mean_cert_l2", min_val=0.0)
            ma = _require_float(mo.get("mean_actual_l2"), f"{ctx}.post_3tier.{ek}.{ml}.mean_actual_l2", min_val=0.0)
            xa = _require_float(mo.get("max_actual_l2"), f"{ctx}.post_3tier.{ek}.{ml}.max_actual_l2", min_val=0.0)
            _check_rounded_cert_and_error(mc, ma, eps_val, f"{ctx}.post_3tier.{ek}.{ml}")
            if xa > eps_val + 1e-12 or xa < ma - 1e-12 or xa > exp_nq * ma + 1e-5:
                raise ValueError(f"{ctx}.post_3tier.{ek}.{ml}.max_actual_l2={xa} incompatible with mean={ma}, n={exp_nq}, eps={eps_val}")
            _require_float(mo.get("mean_max_eta_r"), f"{ctx}.post_3tier.{ek}.{ml}.mean_max_eta_r", min_val=0.0)
            m_open = _require_float(mo.get("mean_tiles_opened"), f"{ctx}.post_3tier.{ek}.{ml}.mean_tiles_opened", min_val=0.0, max_val=float(exp_ntiles))
            m_recs = _require_float(mo.get("mean_records_read"), f"{ctx}.post_3tier.{ek}.{ml}.mean_records_read", min_val=0.0, max_val=float(exp_npatches))
            _, _, _, k_est_v3 = _validate_aggregate_3tier_opening(
                hist=mo.get("tier_histogram"),
                n_queries=exp_nq,
                n_tiles=exp_ntiles,
                records_per_tile=16,
                mean_tiles_opened=m_open,
                mean_records_read=m_recs,
                mean_open_fraction=None,
                eps_val=eps_val,
                ctx=f"{ctx}.post_3tier.{ek}.{ml}",
            )
            if k_est_v3 == exp_nq * exp_ntiles and (mc != 0.0 or ma != 0.0 or xa != 0.0):
                raise ValueError(
                    f"{ctx}.post_3tier.{ek}.{ml}: canonical full opening ({m_open}/{exp_ntiles} tiles) "
                    f"must yield exact 0.0 cert/error, got cert={mc}, mean_act={ma}, max_act={xa}"
                )
    return pg, p3


def _validate_stage_structure_and_identity(
    st_key: str,
    stage_data: Any,
    prov_entry: Any,
    meta: dict[str, Any],
    out_path: Path,
) -> None:
    """Strictly verify completion status, identity, content hash, dataset_identity, and immutable runner schema."""
    if not isinstance(stage_data, dict):
        raise ValueError(f"Stage {st_key!r} in {out_path} must be a JSON object")
    if not isinstance(prov_entry, dict):
        raise ValueError(f"Stage {st_key!r} in {out_path} missing provenance object")
    status = prov_entry.get("status")
    if status != "completed":
        raise ValueError(
            f"Refusing non-completed stage {st_key!r} in {out_path} "
            f"(status={status!r}; pass --overwrite to reset)"
        )
    sp_mis = [
        f"{st_key}.{k}: existing={prov_entry.get(k)!r} vs requested={meta.get(k)!r}"
        for k in _RESUME_IDENTITY_KEYS
        if prov_entry.get(k) != meta.get(k)
    ]
    if sp_mis:
        raise ValueError(
            f"Incompatible stage provenance in {out_path} (pass --overwrite to reset): "
            + "; ".join(sp_mis)
        )
    _require_nonempty_str(prov_entry.get("timestamp_utc"), f"stage_provenance.{st_key}.timestamp_utc")

    expected_sha = _require_sha256_hex(
        prov_entry.get("stage_content_sha256"), f"stage_provenance.{st_key}.stage_content_sha256"
    )
    actual_sha = _canonical_json_sha256(stage_data)
    if actual_sha != expected_sha:
        raise ValueError(
            f"Stage {st_key!r} in {out_path} failed content integrity hash "
            f"(expected={expected_sha[:16]}, actual={actual_sha[:16]}; pass --overwrite to reset)"
        )

    smoke_flag = bool(meta.get("smoke", False))
    real_only = (not smoke_flag) and (not bool(meta.get("allow_synthetic_fallback", False)))

    if st_key == "V1_vision_scaling":
        cfg = stage_data.get("config")
        if not isinstance(cfg, dict) or cfg.get("smoke") != smoke_flag or cfg.get("use_megakernel") != meta["use_megakernel"]:
            raise ValueError(f"V1 config invalid/mismatched in {out_path}")
        exp_v1_bs = 1 if smoke_flag else 4
        exp_v1_wu = 1 if smoke_flag else 5
        exp_v1_it = 1 if smoke_flag else 15
        _require_int(cfg.get("batch_size"), "V1.config.batch_size", min_val=exp_v1_bs, max_val=exp_v1_bs)
        _require_int(cfg.get("warmup"), "V1.config.warmup", min_val=exp_v1_wu, max_val=exp_v1_wu)
        _require_int(cfg.get("iters"), "V1.config.iters", min_val=exp_v1_it, max_val=exp_v1_it)
        ctp = stage_data.get("canonical_t2b_params")
        if not isinstance(ctp, dict):
            raise ValueError(f"V1 missing canonical_t2b_params in {out_path}")
        _require_int(ctp.get("v67_vision_stem_params"), "V1.canonical_t2b_params.v67_vision_stem_params", min_val=172032, max_val=172032)
        _require_int(ctp.get("v66_vision_stem_params"), "V1.canonical_t2b_params.v66_vision_stem_params", min_val=536576, max_val=536576)
        _require_int(ctp.get("v67_full_t2b_params"), "V1.canonical_t2b_params.v67_full_t2b_params", min_val=1364556, max_val=1364556)
        _require_int(ctp.get("v66_full_t2b_params"), "V1.canonical_t2b_params.v66_full_t2b_params", min_val=1729100, max_val=1729100)
        _require_int(ctp.get("stem_param_savings_abs"), "V1.canonical_t2b_params.stem_param_savings_abs", min_val=364544, max_val=364544)
        _require_int(ctp.get("full_param_savings_abs"), "V1.canonical_t2b_params.full_param_savings_abs", min_val=364544, max_val=364544)
        scaling = stage_data.get("scaling")
        if not isinstance(scaling, dict) or set(scaling.keys()) != {"P_64", "P_256", "P_1024", "P_4096"}:
            raise ValueError(f"V1 scaling keys invalid/missing in {out_path}")
        exp_macs_tbl = _expected_v1_macs_table()
        for pk in ("P_64", "P_256", "P_1024", "P_4096"):
            row = scaling.get(pk)
            if not isinstance(row, dict):
                raise ValueError(f"V1.scaling.{pk} missing in {out_path}")
            exp_r = exp_macs_tbl[pk]
            _require_int(row.get("img_size"), f"V1.scaling.{pk}.img_size", min_val=exp_r["img_size"], max_val=exp_r["img_size"])
            if row.get("grid_hw") != exp_r["grid_hw"]:
                raise ValueError(f"V1.scaling.{pk}.grid_hw mismatch: got {row.get('grid_hw')!r}, expected {exp_r['grid_hw']!r}")
            _require_int(row.get("n_patches"), f"V1.scaling.{pk}.n_patches", min_val=exp_r["n_patches"], max_val=exp_r["n_patches"])
            _require_int(row.get("v67_vision_macs"), f"V1.scaling.{pk}.v67_vision_macs", min_val=exp_r["v67_vision_macs"], max_val=exp_r["v67_vision_macs"])
            _require_int(
                row.get("v67_vision_lean_dominant_macs"),
                f"V1.scaling.{pk}.v67_vision_lean_dominant_macs",
                min_val=exp_r["v67_vision_lean_dominant_macs"],
                max_val=exp_r["v67_vision_lean_dominant_macs"],
            )
            _require_int(
                row.get("v67_vision_scan_macs"),
                f"V1.scaling.{pk}.v67_vision_scan_macs",
                min_val=exp_r["v67_vision_scan_macs"],
                max_val=exp_r["v67_vision_scan_macs"],
            )
            _require_int(row.get("v66_vision_macs"), f"V1.scaling.{pk}.v66_vision_macs", min_val=exp_r["v66_vision_macs"], max_val=exp_r["v66_vision_macs"])
            _require_float_close(
                row.get("vision_mac_reduction_x"), exp_r["vision_mac_reduction_x"], f"V1.scaling.{pk}.vision_mac_reduction_x", atol=1e-6
            )
            _require_int(
                row.get("v67_total_forward_macs_t2b_q1"),
                f"V1.scaling.{pk}.v67_total_forward_macs_t2b_q1",
                min_val=exp_r["v67_total_forward_macs_t2b_q1"],
                max_val=exp_r["v67_total_forward_macs_t2b_q1"],
            )
            _require_int(
                row.get("v66_total_forward_macs_t2b_q1"),
                f"V1.scaling.{pk}.v66_total_forward_macs_t2b_q1",
                min_val=exp_r["v66_total_forward_macs_t2b_q1"],
                max_val=exp_r["v66_total_forward_macs_t2b_q1"],
            )
            _require_float_close(
                row.get("total_mac_reduction_x"), exp_r["total_mac_reduction_x"], f"V1.scaling.{pk}.total_mac_reduction_x", atol=1e-6
            )

    elif st_key == "V2_lowrank_3tier_memory":
        for rk in (
            "config",
            "storage_economics",
            "V2a_controlled_pages_64x64_m16",
            "V2b_semantic_head_v67",
            "V2c_independent_v8_cross_tier",
            "V2d_lazy_index_and_query_timing",
        ):
            if not isinstance(stage_data.get(rk), dict) or not stage_data[rk]:
                raise ValueError(f"V2 missing required section {rk!r} in {out_path}")
        v2_cfg = stage_data["config"]
        _require_int(v2_cfg.get("d_k"), "V2.config.d_k", min_val=64, max_val=64)
        _require_int(v2_cfg.get("d_v"), "V2.config.d_v", min_val=64, max_val=64)
        _require_int(v2_cfg.get("records_per_page"), "V2.config.records_per_page", min_val=16, max_val=16)
        _require_int(v2_cfg.get("n_tiles"), "V2.config.n_tiles", min_val=16, max_val=16)
        _require_int(v2_cfg.get("n_patches"), "V2.config.n_patches", min_val=256, max_val=256)
        _require_int(v2_cfg.get("raw_page_kv_scalars"), "V2.config.raw_page_kv_scalars", min_val=2048, max_val=2048)
        _require_int(v2_cfg.get("full_cov_scalars"), "V2.config.full_cov_scalars", min_val=4096, max_val=4096)
        if v2_cfg.get("eps_tolerances") != [0.5, 0.25, 0.1, 0.05, 0.0]:
            raise ValueError(f"V2.config.eps_tolerances mismatch: {v2_cfg.get('eps_tolerances')!r}")
        exp_v2_inst = 2 if smoke_flag else 16
        exp_v2_b_lim = 1 if smoke_flag else 4
        exp_v2b_queries = 1 if smoke_flag else 16
        _require_int(v2_cfg.get("n_controlled_instances"), "V2.config.n_controlled_instances", min_val=exp_v2_inst, max_val=exp_v2_inst)
        _require_int(v2_cfg.get("head_batch_limit"), "V2.config.head_batch_limit", min_val=exp_v2_b_lim, max_val=exp_v2_b_lim)
        if not _require_bool(v2_cfg.get("head_include_rail"), "V2.config.head_include_rail"):
            raise ValueError("V2.config.head_include_rail must be True")
        se = stage_data["storage_economics"]
        exp_v2_modes = (
            ("zero_order", 0, 130),
            ("first_order_full", 4096, 4226),
            ("first_order_rank8", 1024, 1155),
            ("first_order_rank4", 512, 643),
        )
        exp_v2_mode_keys = {m for m, _, _ in exp_v2_modes}
        if set(se.keys()) != exp_v2_mode_keys:
            raise ValueError(f"V2.storage_economics mode keys mismatch: got {sorted(se.keys())}")
        for ml, exp_mom, exp_tot in exp_v2_modes:
            se_row = se.get(ml)
            if not isinstance(se_row, dict):
                raise ValueError(f"V2.storage_economics.{ml} missing")
            _validate_v2_storage_economics_row(
                se_row, exp_mom=exp_mom, exp_tot=exp_tot, raw_kv=2048, full_cov=4096,
                ctx=f"V2.storage_economics.{ml}", check_full_fields=True,
            )

        exp_eps_pairs = (("eps_0.5", 0.5), ("eps_0.25", 0.25), ("eps_0.1", 0.1), ("eps_0.05", 0.05), ("eps_0.0", 0.0))
        exp_eps_keys_set = {k for k, _ in exp_eps_pairs}

        # V2a: complete controlled-page metric grid across all 5 eps x 4 modes (R7-5, R7-6, R8-4, R10-4, R10-5!)
        v2a = stage_data["V2a_controlled_pages_64x64_m16"]
        if set(v2a.keys()) != exp_eps_keys_set:
            raise ValueError(f"V2a eps keys mismatch: got {sorted(v2a.keys())}")
        v2a_prev_t0: dict[str, int] = {}
        v2a_t1_by_t0: dict[tuple[str, int], float | None] = {}
        for ek, eps_val in exp_eps_pairs:
            emap = v2a.get(ek)
            if not isinstance(emap, dict) or set(emap.keys()) != exp_v2_mode_keys:
                raise ValueError(f"V2a.{ek} modes invalid")
            for ml, exp_mom, exp_tot in exp_v2_modes:
                mo = emap.get(ml)
                if not isinstance(mo, dict):
                    raise ValueError(f"V2a.{ek}.{ml} invalid")
                _validate_v2_storage_economics_row(
                    mo, exp_mom=exp_mom, exp_tot=exp_tot, raw_kv=2048, full_cov=4096,
                    ctx=f"V2a.{ek}.{ml}", check_full_fields=True,
                )
                _require_int(mo.get("n_queries_evaluated"), f"V2a.{ek}.{ml}.n_queries_evaluated", min_val=exp_v2_inst, max_val=exp_v2_inst)
                _require_float(mo.get("cert_valid_rate"), f"V2a.{ek}.{ml}.cert_valid_rate", min_val=1.0, max_val=1.0)
                _require_float(mo.get("tol_satisfied_rate"), f"V2a.{ek}.{ml}.tol_satisfied_rate", min_val=1.0, max_val=1.0)
                mc = _require_float(mo.get("mean_cert_l2"), f"V2a.{ek}.{ml}.mean_cert_l2", min_val=0.0)
                ma = _require_float(mo.get("mean_actual_l2"), f"V2a.{ek}.{ml}.mean_actual_l2", min_val=0.0)
                xc = _require_float(mo.get("max_cert_l2"), f"V2a.{ek}.{ml}.max_cert_l2", min_val=0.0)
                xa = _require_float(mo.get("max_actual_l2"), f"V2a.{ek}.{ml}.max_actual_l2", min_val=0.0)
                _check_rounded_cert_and_error(mc, ma, eps_val, f"V2a.{ek}.{ml}.mean")
                _check_rounded_cert_and_error(xc, xa, eps_val, f"V2a.{ek}.{ml}.max")
                if xc < mc - 1e-12 or xa < ma - 1e-12:
                    raise ValueError(f"V2a.{ek}.{ml}: max < mean (cert={xc}/{mc}, act={xa}/{ma})")
                if xc > exp_v2_inst * mc + 1e-5 or xa > exp_v2_inst * ma + 1e-5:
                    raise ValueError(f"V2a.{ek}.{ml}: max exceeds n*mean (n={exp_v2_inst}, cert={xc}/{mc}, act={xa}/{ma})")
                if exp_v2_inst == 1 and (abs(xc - mc) > 1e-12 or abs(xa - ma) > 1e-12):
                    raise ValueError(f"V2a.{ek}.{ml}: single-query mean != max (cert={mc}/{xc}, act={ma}/{xa})")
                _require_float(mo.get("mean_max_eta_r"), f"V2a.{ek}.{ml}.mean_max_eta_r", min_val=0.0)
                m_open = _require_float(mo.get("mean_tiles_opened"), f"V2a.{ek}.{ml}.mean_tiles_opened", min_val=0.0, max_val=16.0)
                m_ofrac = _require_float(mo.get("mean_open_fraction"), f"V2a.{ek}.{ml}.mean_open_fraction", min_val=0.0, max_val=1.0)
                t0_cnt, t1_cnt, t2_cnt, k_est_v2a = _validate_aggregate_3tier_opening(
                    hist=mo.get("tier_histogram"),
                    n_queries=exp_v2_inst,
                    n_tiles=16,
                    records_per_tile=16,
                    mean_tiles_opened=m_open,
                    mean_records_read=None,
                    mean_open_fraction=m_ofrac,
                    eps_val=eps_val,
                    ctx=f"V2a.{ek}.{ml}",
                )
                if k_est_v2a == exp_v2_inst * 16 and (mc != 0.0 or ma != 0.0 or xc != 0.0 or xa != 0.0):
                    raise ValueError(
                        f"V2a.{ek}.{ml}: full opening (16/16 tiles) must yield exact 0.0 cert/error, "
                        f"got mean=({mc},{ma}), max=({xc},{xa})"
                    )
                if ml in v2a_prev_t0 and t0_cnt > v2a_prev_t0[ml]:
                    raise ValueError(
                        f"V2a.{ek}.{ml}: tier0 count increased as eps decreased ({v2a_prev_t0[ml]} -> {t0_cnt})"
                    )
                v2a_prev_t0[ml] = t0_cnt
                if "mean_tier1_cert_l2" not in mo:
                    raise ValueError(f"V2a.{ek}.{ml} missing required key 'mean_tier1_cert_l2'")
                t1_v = mo.get("mean_tier1_cert_l2")
                if t1_cnt + t2_cnt > 0:
                    t1_f = _require_float(t1_v, f"V2a.{ek}.{ml}.mean_tier1_cert_l2", min_val=0.0)
                    if t0_cnt == 0 and t2_cnt == 0 and t1_cnt == exp_v2_inst and abs(t1_f - mc) > 1e-12:
                        raise ValueError(
                            f"V2a.{ek}.{ml}: all-Tier-1 row requires mean_tier1_cert_l2 ({t1_f}) == mean_cert_l2 ({mc})"
                        )
                    if eps_val > 0.0:
                        min_t1_lb = (t2_cnt / (t1_cnt + t2_cnt)) * eps_val - 1e-6
                        if t2_cnt > 0 and t1_f < min_t1_lb:
                            raise ValueError(
                                f"V2a.{ek}.{ml}: mean_tier1_cert_l2={t1_f} impossible for tier1={t1_cnt}, "
                                f"tier2={t2_cnt} at eps={eps_val} (must be >= {min_t1_lb:.6f})"
                            )
                        if t2_cnt == 0 and t1_cnt > 0 and t1_f > eps_val + 1e-6:
                            raise ValueError(
                                f"V2a.{ek}.{ml}: mean_tier1_cert_l2={t1_f} exceeds eps={eps_val} despite tier2=0"
                            )
                    t1_key = (ml, t0_cnt)
                    if t1_key in v2a_t1_by_t0:
                        ref_t1 = v2a_t1_by_t0[t1_key]
                        if ref_t1 is None or abs(t1_f - ref_t1) > 1e-12:
                            raise ValueError(
                                f"V2a.{ek}.{ml}: mean_tier1_cert_l2={t1_f} drifted from {ref_t1} across eps rows with identical tier0={t0_cnt}"
                            )
                    else:
                        v2a_t1_by_t0[t1_key] = t1_f
                elif t1_v is not None:
                    raise ValueError(f"V2a.{ek}.{ml}.mean_tier1_cert_l2 expected None when tier1+tier2==0, got {t1_v!r}")
                else:
                    v2a_t1_by_t0.setdefault((ml, t0_cnt), None)

        # V2b: complete live SemanticEvidenceHeadV67 metric grid across all 5 eps x 4 modes (R7-5, R7-6, R8-4!)
        v2b = stage_data["V2b_semantic_head_v67"]
        if set(v2b.keys()) != exp_eps_keys_set:
            raise ValueError(f"V2b eps keys mismatch: got {sorted(v2b.keys())}")
        for ek, eps_val in exp_eps_pairs:
            ev = v2b.get(ek)
            if not isinstance(ev, dict):
                raise ValueError(f"V2b.{ek} invalid")
            _require_int(ev.get("n_patches"), f"V2b.{ek}.n_patches", min_val=256, max_val=256)
            _require_int(ev.get("n_visible_records_mean"), f"V2b.{ek}.n_visible_records_mean", min_val=256, max_val=256)
            _require_int(ev.get("n_spatial_tiles"), f"V2b.{ek}.n_spatial_tiles", min_val=16, max_val=16)
            _require_int(ev.get("n_tiles"), f"V2b.{ek}.n_tiles", min_val=16, max_val=16)
            _require_int(ev.get("n_pages"), f"V2b.{ek}.n_pages", min_val=16, max_val=16)
            _require_int(ev.get("records_per_page"), f"V2b.{ek}.records_per_page", min_val=16, max_val=16)
            _require_int(ev.get("d_k"), f"V2b.{ek}.d_k", min_val=64, max_val=64)
            _require_int(ev.get("d_v"), f"V2b.{ek}.d_v", min_val=64, max_val=64)
            _require_float_close(ev.get("eps_tol"), eps_val, f"V2b.{ek}.eps_tol", atol=1e-12)
            if not _require_bool(ev.get("include_rail"), f"V2b.{ek}.include_rail"):
                raise ValueError(f"V2b.{ek}.include_rail must be True")
            if _require_bool(ev.get("uses_independent_k_v8"), f"V2b.{ek}.uses_independent_k_v8"):
                raise ValueError(f"V2b.{ek}.uses_independent_k_v8 must be False")
            _require_int(ev.get("raw_page_kv_scalars"), f"V2b.{ek}.raw_page_kv_scalars", min_val=2048, max_val=2048)
            _require_int(ev.get("full_cov_scalars"), f"V2b.{ek}.full_cov_scalars", min_val=4096, max_val=4096)
            m_dict = ev.get("modes")
            if not isinstance(m_dict, dict) or set(m_dict.keys()) != exp_v2_mode_keys:
                raise ValueError(f"V2b.{ek}.modes invalid")
            for ml, exp_mom, exp_tot in exp_v2_modes:
                mo = m_dict.get(ml)
                if not isinstance(mo, dict):
                    raise ValueError(f"V2b.{ek}.modes.{ml} invalid")
                _validate_v2_storage_economics_row(
                    mo, exp_mom=exp_mom, exp_tot=exp_tot, raw_kv=2048, full_cov=4096,
                    ctx=f"V2b.{ek}.{ml}", check_full_fields=False,
                )
                _require_int(mo.get("n_queries_evaluated"), f"V2b.{ek}.{ml}.n_queries_evaluated", min_val=exp_v2b_queries, max_val=exp_v2b_queries)
                _require_float(mo.get("cert_valid_rate"), f"V2b.{ek}.{ml}.cert_valid_rate", min_val=1.0, max_val=1.0)
                _require_float(mo.get("tol_satisfied_rate"), f"V2b.{ek}.{ml}.tol_satisfied_rate", min_val=1.0, max_val=1.0)
                mc = _require_float(mo.get("mean_cert_l2"), f"V2b.{ek}.{ml}.mean_cert_l2", min_val=0.0)
                ma = _require_float(mo.get("mean_actual_l2"), f"V2b.{ek}.{ml}.mean_actual_l2", min_val=0.0)
                xa = _require_float(mo.get("max_actual_l2"), f"V2b.{ek}.{ml}.max_actual_l2", min_val=0.0)
                _check_rounded_cert_and_error(mc, ma, eps_val, f"V2b.{ek}.{ml}")
                if eps_val == 0.0:
                    if xa != 0.0:
                        raise ValueError(f"V2b.{ek}.{ml}.max_actual_l2 must be 0.0 at eps=0, got {xa}")
                else:
                    if xa > eps_val + 1e-12 or xa < ma - 1e-12 or xa > exp_v2b_queries * ma + 1e-5:
                        raise ValueError(
                            f"V2b.{ek}.{ml}.max_actual_l2={xa} invalid vs mean={ma}, n={exp_v2b_queries}, eps={eps_val}"
                        )
                    if exp_v2b_queries == 1 and abs(xa - ma) > 1e-12:
                        raise ValueError(f"V2b.{ek}.{ml}: single-query mean_actual_l2={ma} != max_actual_l2={xa}")
                _require_float(mo.get("mean_max_eta_r"), f"V2b.{ek}.{ml}.mean_max_eta_r", min_val=0.0)
                m_open = _require_float(mo.get("mean_tiles_opened"), f"V2b.{ek}.{ml}.mean_tiles_opened", min_val=0.0, max_val=16.0)
                m_recs = _require_float(mo.get("mean_records_read"), f"V2b.{ek}.{ml}.mean_records_read", min_val=0.0, max_val=256.0)
                _, _, _, k_est_v2b = _validate_aggregate_3tier_opening(
                    hist=mo.get("tier_histogram"),
                    n_queries=exp_v2b_queries,
                    n_tiles=16,
                    records_per_tile=16,
                    mean_tiles_opened=m_open,
                    mean_records_read=m_recs,
                    mean_open_fraction=None,
                    eps_val=eps_val,
                    ctx=f"V2b.{ek}.{ml}",
                )
                if k_est_v2b == exp_v2b_queries * 16 and (mc != 0.0 or ma != 0.0 or xa != 0.0):
                    raise ValueError(
                        f"V2b.{ek}.{ml}: canonical full opening (16/16 tiles) must yield exact 0.0 cert/error, "
                        f"got cert={mc}, mean_act={ma}, max_act={xa}"
                    )

        # V2c: complete independent V8 cross-tier metric grid across all 5 eps (R7-5, R7-6, R8-4, R9-5, R10-4, R10-5!)
        v2c = stage_data["V2c_independent_v8_cross_tier"]
        if set(v2c.keys()) != exp_eps_keys_set:
            raise ValueError(f"V2c eps keys mismatch: got {sorted(v2c.keys())}")
        ref_v2c_dc: tuple[float, float] | None = None
        for ek, eps_val in exp_eps_pairs:
            co = v2c.get(ek)
            if not isinstance(co, dict):
                raise ValueError(f"V2c.{ek} invalid")
            _require_int(co.get("n_queries_evaluated"), f"V2c.{ek}.n_queries_evaluated", min_val=exp_v2_inst, max_val=exp_v2_inst)
            m_dc = _require_float(co.get("mean_cross_tier_delta_c"), f"V2c.{ek}.mean_cross_tier_delta_c", min_val=1e-9, max_val=2.0 + 1e-6)
            x_dc = _require_float(co.get("max_cross_tier_delta_c"), f"V2c.{ek}.max_cross_tier_delta_c", min_val=m_dc, max_val=2.0 + 1e-6)
            if ref_v2c_dc is None:
                ref_v2c_dc = (m_dc, x_dc)
            elif abs(m_dc - ref_v2c_dc[0]) > 1e-9 or abs(x_dc - ref_v2c_dc[1]) > 1e-9:
                raise ValueError(
                    f"V2c.{ek} cross-tier delta_c drifted across epsilon rows: got {(m_dc, x_dc)} vs {ref_v2c_dc}"
                )
            _require_float(co.get("cert_valid_rate"), f"V2c.{ek}.cert_valid_rate", min_val=1.0, max_val=1.0)
            _require_float(co.get("tol_satisfied_rate"), f"V2c.{ek}.tol_satisfied_rate", min_val=1.0, max_val=1.0)
            mc = _require_float(co.get("mean_cert_l2"), f"V2c.{ek}.mean_cert_l2", min_val=0.0)
            ma = _require_float(co.get("mean_actual_l2"), f"V2c.{ek}.mean_actual_l2", min_val=0.0)
            _check_rounded_cert_and_error(mc, ma, eps_val, f"V2c.{ek}")
            m_open = _require_float(co.get("mean_tiles_opened"), f"V2c.{ek}.mean_tiles_opened", min_val=0.0, max_val=16.0)
            _, _, _, k_est_v2c = _validate_aggregate_3tier_opening(
                hist=co.get("tier_histogram"),
                n_queries=exp_v2_inst,
                n_tiles=16,
                records_per_tile=16,
                mean_tiles_opened=m_open,
                mean_records_read=None,
                mean_open_fraction=None,
                eps_val=eps_val,
                ctx=f"V2c.{ek}",
            )
            if k_est_v2c == exp_v2_inst * 16 and (mc != 0.0 or ma != 0.0):
                raise ValueError(
                    f"V2c.{ek}: full opening (16/16 tiles) must yield exact 0.0 cert/error, got cert={mc}, act={ma}"
                )

        # V2d: complete lazy index & query timing grid, exact storage economics, & cross-field opening invariants (R7-5 / R8-4!)
        v2d_root = stage_data["V2d_lazy_index_and_query_timing"]
        if not _require_bool(v2d_root.get("lazy_api_available"), "V2d.lazy_api_available"):
            raise ValueError(f"V2d.lazy_api_available must be True in {out_path}")
        v2d_modes = v2d_root.get("modes")
        exp_v2d_mom = {
            "zero_order": 0,
            "first_order_full": 4096,
            "first_order_rank8": 1024,
            "first_order_rank4": 512,
            "independent_v8": 0,
        }
        if not isinstance(v2d_modes, dict) or set(v2d_modes.keys()) != set(exp_v2d_mom.keys()):
            raise ValueError(f"V2d modes dict invalid in {out_path}")
        for mk, exp_per_page in exp_v2d_mom.items():
            m_obj = v2d_modes.get(mk)
            if not isinstance(m_obj, dict):
                raise ValueError(f"V2d.modes.{mk} missing in {out_path}")
            _require_float(m_obj.get("build_index_ms"), f"V2d.modes.{mk}.build_index_ms", min_val=0.0)
            _require_int(
                m_obj.get("unique_moment_storage_scalars_per_page"),
                f"V2d.modes.{mk}.unique_moment_storage_scalars_per_page",
                min_val=exp_per_page,
                max_val=exp_per_page,
            )
            _require_int(
                m_obj.get("unique_moment_storage_scalars_total"),
                f"V2d.modes.{mk}.unique_moment_storage_scalars_total",
                min_val=16 * exp_per_page,
                max_val=16 * exp_per_page,
            )
            by_eps = m_obj.get("by_eps")
            if not isinstance(by_eps, dict) or set(by_eps.keys()) != exp_eps_keys_set:
                raise ValueError(f"V2d.modes.{mk}.by_eps keys invalid in {out_path}")
            for ek, eps_val in exp_eps_pairs:
                e_obj = by_eps.get(ek)
                if not isinstance(e_obj, dict):
                    raise ValueError(f"V2d.modes.{mk}.by_eps.{ek} invalid")
                if not _require_bool(e_obj.get("cert_valid"), f"V2d.modes.{mk}.{ek}.cert_valid"):
                    raise ValueError(f"V2d.modes.{mk}.{ek}.cert_valid is False")
                if not _require_bool(e_obj.get("tol_satisfied"), f"V2d.modes.{mk}.{ek}.tol_satisfied"):
                    raise ValueError(f"V2d.modes.{mk}.{ek}.tol_satisfied is False")
                _require_float(e_obj.get("query_ms"), f"V2d.modes.{mk}.{ek}.query_ms", min_val=0.0)
                t_val = _require_int(e_obj.get("tier"), f"V2d.modes.{mk}.{ek}.tier", min_val=0, max_val=2)
                n_open = _require_int(e_obj.get("n_tiles_opened"), f"V2d.modes.{mk}.{ek}.n_tiles_opened", min_val=0, max_val=16)
                n_recs = _require_int(e_obj.get("n_records_read"), f"V2d.modes.{mk}.{ek}.n_records_read", min_val=0, max_val=256)
                c_l2 = _require_float(e_obj.get("cert_l2"), f"V2d.modes.{mk}.{ek}.cert_l2", min_val=0.0)
                a_l2 = _require_float(e_obj.get("offline_actual_l2"), f"V2d.modes.{mk}.{ek}.offline_actual_l2", min_val=0.0)
                _check_rounded_cert_and_error(c_l2, a_l2, eps_val, f"V2d.modes.{mk}.{ek}")
                if n_recs != 16 * n_open:
                    raise ValueError(
                        f"V2d.modes.{mk}.{ek}: n_records_read={n_recs} != 16 * n_tiles_opened({n_open})"
                    )
                if t_val in (0, 1) and (n_open != 0 or n_recs != 0):
                    raise ValueError(
                        f"V2d.modes.{mk}.{ek}: Tier-{t_val} must open 0 tiles / 0 records, got tiles={n_open}, recs={n_recs}"
                    )
                if t_val == 2 and n_open <= 0:
                    raise ValueError(f"V2d.modes.{mk}.{ek}: Tier-2 must open > 0 tiles, got {n_open}")
                if n_open == 16 and (c_l2 != 0.0 or a_l2 != 0.0):
                    raise ValueError(
                        f"V2d.modes.{mk}.{ek}: canonical full opening (16/16 tiles) must yield exact 0.0 cert/error, "
                        f"got cert={c_l2}, act={a_l2}"
                    )
                if eps_val == 0.0 and (n_open != 16 or n_recs != 256 or t_val != 2):
                    raise ValueError(
                        f"V2d.modes.{mk}.{ek}: zero-tol must open all 16 tiles / 256 records at Tier 2, "
                        f"got tiles={n_open}, records={n_recs}, tier={t_val}"
                    )

    elif st_key == "V3_swapped_chart_t2b":
        cfg = stage_data.get("config")
        if not isinstance(cfg, dict) or cfg.get("smoke") != smoke_flag or cfg.get("use_megakernel") != meta["use_megakernel"]:
            raise ValueError(f"V3 config invalid/mismatched in {out_path}")
        exp_v3_steps = 12 if smoke_flag else 1600
        exp_v3_dim = 64 if smoke_flag else 256
        exp_v3_depth = 2 if smoke_flag else 4
        exp_v3_bs = 2 if smoke_flag else 64
        exp_v3_eb = 1 if smoke_flag else 16
        exp_v3_cell = 8 if smoke_flag else 16
        exp_v3_img = 32 if smoke_flag else 64
        exp_v3_np = 64 if smoke_flag else 256
        exp_v3_nsum = 4 if smoke_flag else 8
        exp_v3_vdim = 64 if smoke_flag else 128
        exp_v3_vdep = 1 if smoke_flag else 2
        _require_int(cfg.get("grid_n"), "V3.config.grid_n", min_val=4, max_val=4)
        _require_int(cfg.get("cell_px"), "V3.config.cell_px", min_val=exp_v3_cell, max_val=exp_v3_cell)
        _require_int(cfg.get("img_size"), "V3.config.img_size", min_val=exp_v3_img, max_val=exp_v3_img)
        _require_int(cfg.get("n_fine_patches"), "V3.config.n_fine_patches", min_val=exp_v3_np, max_val=exp_v3_np)
        _require_int(cfg.get("n_summary"), "V3.config.n_summary", min_val=exp_v3_nsum, max_val=exp_v3_nsum)
        _require_int(cfg.get("dim"), "V3.config.dim", min_val=exp_v3_dim, max_val=exp_v3_dim)
        _require_int(cfg.get("depth"), "V3.config.depth", min_val=exp_v3_depth, max_val=exp_v3_depth)
        _require_int(cfg.get("vis_dim"), "V3.config.vis_dim", min_val=exp_v3_vdim, max_val=exp_v3_vdim)
        _require_int(cfg.get("vis_depth"), "V3.config.vis_depth", min_val=exp_v3_vdep, max_val=exp_v3_vdep)
        _require_int(cfg.get("steps"), "V3.config.steps", min_val=exp_v3_steps, max_val=exp_v3_steps)
        _require_int(cfg.get("batch_size"), "V3.config.batch_size", min_val=exp_v3_bs, max_val=exp_v3_bs)
        _require_int(cfg.get("eval_batches"), "V3.config.eval_batches", min_val=exp_v3_eb, max_val=exp_v3_eb)
        _require_float_close(cfg.get("base_lr"), 1.5e-3, "V3.config.base_lr", atol=1e-12)
        _require_float_close(cfg.get("base_wd"), 0.01, "V3.config.base_wd", atol=1e-12)
        _require_float_close(cfg.get("polar_lr_scale_matched"), 1.0, "V3.config.polar_lr_scale_matched", atol=1e-12)
        _require_float_close(cfg.get("gat_weight"), 0.05, "V3.config.gat_weight", atol=1e-12)
        _require_float_close(cfg.get("guarded_rms_floor"), 1e-4, "V3.config.guarded_rms_floor", atol=1e-12)
        _require_float_close(cfg.get("guarded_gamma"), 0.1, "V3.config.guarded_gamma", atol=1e-12)
        for rk in ("guarded_vs_unguarded_summary", "gat_vs_nogat_comparison"):
            if not isinstance(stage_data.get(rk), dict) or not stage_data[rk]:
                raise ValueError(f"V3 missing required summary {rk!r} in {out_path}")
        si = stage_data.get("split_integrity")
        if not isinstance(si, dict):
            raise ValueError(f"V3 missing split_integrity in {out_path}")
        _require_int(si.get("unique_train_grids"), "V3.split_integrity.unique_train_grids", min_val=1)
        _require_int(si.get("unique_eval_grids"), "V3.split_integrity.unique_eval_grids", min_val=1)
        _require_int(si.get("train_eval_grid_overlap"), "V3.split_integrity.train_eval_grid_overlap", min_val=0)
        _require_sha256_hex(si.get("train_grids_sha256"), "V3.split_integrity.train_grids_sha256")
        _require_sha256_hex(si.get("eval_grids_sha256"), "V3.split_integrity.eval_grids_sha256")
        prov_ds = prov_entry.get("dataset_identity")
        if not isinstance(prov_ds, dict) or _extract_stage_dataset_identity(st_key, stage_data) != prov_ds:
            raise ValueError(f"V3 dataset_identity missing or mismatched in {out_path}")
        # Tuple: (arm_key, expected_opt_type, expected_guard, expected_opt_guard_active, expected_gat_weight, expected_rail_cap)
        v3_arm_specs = (
            ("ChordV67_ATG_O6_Unguarded", "ChordATGOptim_O6", (False, 0.0, 0.0), False, 0.0, 0.04),
            ("ChordV67_ATG_O6_Guarded", "ChordATGOptim_O6", (True, 1e-4, 0.1), True, 0.0, 0.04),
            ("ChordV67_ATG_O6_GAT_Guarded", "ChordATGOptim_O6", (True, 1e-4, 0.1), True, 0.05, 0.04),
            ("ChordV66_Polar", "ChordClosPolarOptim_v66", (False, 0.0, 0.0), False, 0.0, None),
        )
        for ak, exp_opt, exp_guard, exp_g_act, exp_gat_w, exp_rcap in v3_arm_specs:
            _require_trained_arm(
                stage_data.get(ak),
                kind="v3",
                ctx=f"V3.{ak}",
                expected_opt_type=exp_opt,
                expected_steps=exp_v3_steps,
                expected_param_profile=_expected_arm_param_profile("V3", ak, smoke_flag),
                expected_guard=exp_guard,
                expected_opt_guard_active=exp_g_act,
                expected_gat_weight=exp_gat_w,
                expected_rail_norm_cap=exp_rcap,
            )
        # Reconcile ALL fields of V3 guarded_vs_unguarded_summary against underlying arms (R8-5!)
        u_arm = stage_data["ChordV67_ATG_O6_Unguarded"]
        g_arm = stage_data["ChordV67_ATG_O6_Guarded"]
        gat_arm = stage_data["ChordV67_ATG_O6_GAT_Guarded"]
        gsum = stage_data["guarded_vs_unguarded_summary"]
        g_ost = g_arm["optimizer_state"]
        exp_gsum_keys = {
            "unguarded_ms_per_step",
            "guarded_ms_per_step",
            "throughput_overhead_pct",
            "guard_checks",
            "guard_restarts",
            "guard_restart_rate",
            "unguarded_val_acc",
            "guarded_val_acc",
        }
        if set(gsum.keys()) != exp_gsum_keys:
            raise ValueError(f"V3.guarded_vs_unguarded_summary keys mismatch: got {sorted(gsum.keys())}")
        u_ms = float(u_arm["ms_per_step"])
        g_ms = float(g_arm["ms_per_step"])
        exp_ovh_pct = round(100.0 * (g_ms / max(1e-6, u_ms) - 1.0), 2)
        _require_float_close(gsum.get("unguarded_ms_per_step"), u_ms, "V3.guarded_vs_unguarded_summary.unguarded_ms_per_step", atol=1e-9)
        _require_float_close(gsum.get("guarded_ms_per_step"), g_ms, "V3.guarded_vs_unguarded_summary.guarded_ms_per_step", atol=1e-9)
        _require_float_close(gsum.get("throughput_overhead_pct"), exp_ovh_pct, "V3.guarded_vs_unguarded_summary.throughput_overhead_pct", atol=1e-6)
        _require_int(gsum.get("guard_checks"), "V3.guarded_vs_unguarded_summary.guard_checks", min_val=g_ost["guard_checks"], max_val=g_ost["guard_checks"])
        _require_int(gsum.get("guard_restarts"), "V3.guarded_vs_unguarded_summary.guard_restarts", min_val=g_ost["guard_restarts"], max_val=g_ost["guard_restarts"])
        _require_float_close(gsum.get("guard_restart_rate"), float(g_ost["guard_restart_rate"]), "V3.guarded_vs_unguarded_summary.guard_restart_rate", atol=1e-6)
        _require_float_close(gsum.get("unguarded_val_acc"), float(u_arm["val_acc"]), "V3.guarded_vs_unguarded_summary.unguarded_val_acc", atol=1e-9)
        _require_float_close(gsum.get("guarded_val_acc"), float(g_arm["val_acc"]), "V3.guarded_vs_unguarded_summary.guarded_val_acc", atol=1e-9)

        # Validate post-training geometry & 3-tier inventories on Guarded No-GAT + Guarded GAT arms, and reconstruct gat_vs_nogat_comparison (R8-5!)
        pg_base, p3_base = _validate_v3_post_train_audit(g_arm, smoke_flag=smoke_flag, ctx="V3.ChordV67_ATG_O6_Guarded")
        pg_gat, p3_gat = _validate_v3_post_train_audit(gat_arm, smoke_flag=smoke_flag, ctx="V3.ChordV67_ATG_O6_GAT_Guarded")
        gcmp = stage_data["gat_vs_nogat_comparison"]
        exp_gcmp_keys = {
            "nogat_arm",
            "gat_arm",
            "nogat_mean_page_radius",
            "gat_mean_page_radius",
            "page_radius_reduction_ratio",
            "nogat_compact_r2",
            "gat_compact_r2",
            "by_eps_and_mode",
        }
        if set(gcmp.keys()) != exp_gcmp_keys:
            raise ValueError(f"V3.gat_vs_nogat_comparison keys mismatch: got {sorted(gcmp.keys())}")
        if gcmp.get("nogat_arm") != "ChordV67_ATG_O6_Guarded" or gcmp.get("gat_arm") != "ChordV67_ATG_O6_GAT_Guarded":
            raise ValueError(
                f"V3.gat_vs_nogat_comparison arm mismatch: got ({gcmp.get('nogat_arm')!r}, {gcmp.get('gat_arm')!r})"
            )
        base_rad = float(pg_base["mean_page_radius"])
        gat_rad = float(pg_gat["mean_page_radius"])
        exp_rad_ratio = round(base_rad / max(1e-8, gat_rad), 3)
        _require_float_close(gcmp.get("nogat_mean_page_radius"), base_rad, "V3.gat_vs_nogat_comparison.nogat_mean_page_radius", atol=1e-9)
        _require_float_close(gcmp.get("gat_mean_page_radius"), gat_rad, "V3.gat_vs_nogat_comparison.gat_mean_page_radius", atol=1e-9)
        _require_float_close(gcmp.get("page_radius_reduction_ratio"), exp_rad_ratio, "V3.gat_vs_nogat_comparison.page_radius_reduction_ratio", atol=1e-6)
        _require_float_close(gcmp.get("nogat_compact_r2"), float(pg_base["compact_r2"]), "V3.gat_vs_nogat_comparison.nogat_compact_r2", atol=1e-9)
        _require_float_close(gcmp.get("gat_compact_r2"), float(pg_gat["compact_r2"]), "V3.gat_vs_nogat_comparison.gat_compact_r2", atol=1e-9)
        bem = gcmp.get("by_eps_and_mode")
        if not isinstance(bem, dict) or set(bem.keys()) != set(p3_base.keys()):
            raise ValueError(f"V3.gat_vs_nogat_comparison.by_eps_and_mode keys mismatch")
        for ek in p3_base:
            em = bem.get(ek)
            exp_m_keys = set(p3_base[ek]["modes"].keys())
            if not isinstance(em, dict) or set(em.keys()) != exp_m_keys:
                raise ValueError(f"V3.gat_vs_nogat_comparison.by_eps_and_mode.{ek} mode keys mismatch")
            for m_name in exp_m_keys:
                row_cmp = em.get(m_name)
                if not isinstance(row_cmp, dict) or set(row_cmp.keys()) != {
                    "nogat_mean_tiles_opened",
                    "gat_mean_tiles_opened",
                    "tiles_saved_by_gat",
                    "nogat_mean_cert_l2",
                    "gat_mean_cert_l2",
                }:
                    raise ValueError(f"V3.gat_vs_nogat_comparison.by_eps_and_mode.{ek}.{m_name} keys mismatch")
                mb = p3_base[ek]["modes"][m_name]
                mg = p3_gat[ek]["modes"][m_name]
                exp_saved_gat = round(float(mb["mean_tiles_opened"]) - float(mg["mean_tiles_opened"]), 3)
                _require_float_close(row_cmp.get("nogat_mean_tiles_opened"), float(mb["mean_tiles_opened"]), f"V3.gat_cmp.{ek}.{m_name}.nogat_mean_tiles_opened", atol=1e-9)
                _require_float_close(row_cmp.get("gat_mean_tiles_opened"), float(mg["mean_tiles_opened"]), f"V3.gat_cmp.{ek}.{m_name}.gat_mean_tiles_opened", atol=1e-9)
                _require_float_close(row_cmp.get("tiles_saved_by_gat"), exp_saved_gat, f"V3.gat_cmp.{ek}.{m_name}.tiles_saved_by_gat", atol=1e-6)
                _require_float_close(row_cmp.get("nogat_mean_cert_l2"), float(mb["mean_cert_l2"]), f"V3.gat_cmp.{ek}.{m_name}.nogat_mean_cert_l2", atol=1e-9)
                _require_float_close(row_cmp.get("gat_mean_cert_l2"), float(mg["mean_cert_l2"]), f"V3.gat_cmp.{ek}.{m_name}.gat_mean_cert_l2", atol=1e-9)

    elif st_key == "V4_cifar10_mosaic_t2c":
        cfg = stage_data.get("config")
        if not isinstance(cfg, dict) or cfg.get("smoke") != smoke_flag or cfg.get("use_megakernel") != meta["use_megakernel"]:
            raise ValueError(f"V4 config invalid/mismatched in {out_path}")
        exp_v4_steps = 12 if smoke_flag else 1200
        exp_v4_dim = 64 if smoke_flag else 256
        exp_v4_depth = 2 if smoke_flag else 4
        exp_v4_bs = 2 if smoke_flag else 64
        exp_v4_eb = 1 if smoke_flag else 20
        exp_v4_img = 32 if smoke_flag else 64
        exp_v4_np = 64 if smoke_flag else 256
        exp_v4_nsum = 4 if smoke_flag else 16
        _require_int(cfg.get("img_size"), "V4.config.img_size", min_val=exp_v4_img, max_val=exp_v4_img)
        _require_int(cfg.get("n_fine_patches"), "V4.config.n_fine_patches", min_val=exp_v4_np, max_val=exp_v4_np)
        _require_int(cfg.get("n_summary"), "V4.config.n_summary", min_val=exp_v4_nsum, max_val=exp_v4_nsum)
        _require_int(cfg.get("dim"), "V4.config.dim", min_val=exp_v4_dim, max_val=exp_v4_dim)
        _require_int(cfg.get("depth"), "V4.config.depth", min_val=exp_v4_depth, max_val=exp_v4_depth)
        _require_int(cfg.get("steps"), "V4.config.steps", min_val=exp_v4_steps, max_val=exp_v4_steps)
        _require_int(cfg.get("batch_size"), "V4.config.batch_size", min_val=exp_v4_bs, max_val=exp_v4_bs)
        _require_int(cfg.get("eval_batches"), "V4.config.eval_batches", min_val=exp_v4_eb, max_val=exp_v4_eb)
        _require_float_close(cfg.get("base_lr"), 1.5e-3, "V4.config.base_lr", atol=1e-12)
        _require_float_close(cfg.get("base_wd"), 0.01, "V4.config.base_wd", atol=1e-12)
        _require_float_close(cfg.get("polar_lr_scale_matched"), 1.0, "V4.config.polar_lr_scale_matched", atol=1e-12)
        if not _require_bool(cfg.get("augment"), "V4.config.augment"):
            raise ValueError("V4.config.augment must be True")
        for ak, exp_opt, exp_rcap in (
            ("ChordV67_ATG_O6_Unguarded", "ChordATGOptim_O6", 0.04),
            ("ChordV66_Polar", "ChordClosPolarOptim_v66", None),
        ):
            _require_trained_arm(
                stage_data.get(ak),
                kind="v4",
                ctx=f"V4.{ak}",
                expected_opt_type=exp_opt,
                expected_steps=exp_v4_steps,
                expected_param_profile=_expected_arm_param_profile("V4", ak, smoke_flag),
                expected_guard=(False, 0.0, 0.0),
                expected_opt_guard_active=False,
                expected_rail_norm_cap=exp_rcap,
            )
        prov_ds = prov_entry.get("dataset_identity")
        if not isinstance(prov_ds, dict):
            raise ValueError(f"V4 missing required stage_provenance.dataset_identity in {out_path}")
        ds_src = _require_nonempty_str(prov_ds.get("dataset_source"), "V4.dataset_identity.dataset_source")
        _require_int(prov_ds.get("n_train"), "V4.dataset_identity.n_train", min_val=1)
        _require_int(prov_ds.get("n_test"), "V4.dataset_identity.n_test", min_val=1)
        _require_sha256_hex(prov_ds.get("train_sha256"), "V4.dataset_identity.train_sha256")
        _require_sha256_hex(prov_ds.get("test_sha256"), "V4.dataset_identity.test_sha256")
        _require_sha256_hex(prov_ds.get("train_labels_sha256"), "V4.dataset_identity.train_labels_sha256")
        _require_sha256_hex(prov_ds.get("test_labels_sha256"), "V4.dataset_identity.test_labels_sha256")
        stage_ds = _extract_stage_dataset_identity(st_key, stage_data)
        if stage_ds != prov_ds:
            raise ValueError(
                f"V4 dataset_identity mismatch in {out_path}: provenance={prov_ds!r} vs stage_data={stage_ds!r}"
            )
        if real_only and ds_src.lower().startswith("synthetic"):
            raise ValueError(f"V4 contains synthetic dataset_source={ds_src!r} in a real-data run")

    elif st_key == "V5_tinystories_and_mqar":
        ts = stage_data.get("tinystories")
        mq = stage_data.get("mqar")
        if not isinstance(ts, dict) or not isinstance(mq, dict):
            raise ValueError(f"V5 missing tinystories or mqar sub-report in {out_path}")
        ts_cfg = ts.get("config")
        mq_cfg = mq.get("config")
        if not isinstance(ts_cfg, dict) or ts_cfg.get("smoke") != smoke_flag or ts_cfg.get("use_megakernel") != meta["use_megakernel"]:
            raise ValueError(f"V5 tinystories config invalid/mismatched in {out_path}")
        if not isinstance(mq_cfg, dict) or mq_cfg.get("smoke") != smoke_flag or mq_cfg.get("use_megakernel") != meta["use_megakernel"]:
            raise ValueError(f"V5 mqar config invalid/mismatched in {out_path}")
        exp_dim = 64 if smoke_flag else 256
        exp_ts_len = 32 if smoke_flag else 512
        exp_ts_steps = 12 if smoke_flag else 1500
        exp_ts_bs = 2 if smoke_flag else 16
        exp_ts_depth = 2 if smoke_flag else 6
        _require_int(ts_cfg.get("seq_len"), "V5.ts.config.seq_len", min_val=exp_ts_len, max_val=exp_ts_len)
        _require_int(ts_cfg.get("steps"), "V5.ts.config.steps", min_val=exp_ts_steps, max_val=exp_ts_steps)
        _require_int(ts_cfg.get("batch_size"), "V5.ts.config.batch_size", min_val=exp_ts_bs, max_val=exp_ts_bs)
        _require_int(
            ts_cfg.get("total_tokens"),
            "V5.ts.config.total_tokens",
            min_val=exp_ts_steps * exp_ts_bs * exp_ts_len,
            max_val=exp_ts_steps * exp_ts_bs * exp_ts_len,
        )
        _require_int(ts_cfg.get("dim"), "V5.ts.config.dim", min_val=exp_dim, max_val=exp_dim)
        _require_int(ts_cfg.get("depth"), "V5.ts.config.depth", min_val=exp_ts_depth, max_val=exp_ts_depth)
        _require_float_close(ts_cfg.get("polar_lr_scale_matched"), 1.0, "V5.ts.config.polar_lr_scale_matched", atol=1e-12)

        exp_mq_len = 32 if smoke_flag else 256
        exp_mq_kv = 4 if smoke_flag else 16
        exp_mq_vocab = 64 if smoke_flag else 128
        exp_mq_steps = 12 if smoke_flag else 500
        exp_mq_bs = 2 if smoke_flag else 32
        exp_mq_eb = 1 if smoke_flag else 12
        exp_mq_depth = 2 if smoke_flag else 4
        exp_filler_band = [2 * (exp_mq_vocab // 3) + 1, exp_mq_vocab - 1]
        _require_int(mq_cfg.get("seq_len"), "V5.mqar.config.seq_len", min_val=exp_mq_len, max_val=exp_mq_len)
        _require_int(mq_cfg.get("n_kv"), "V5.mqar.config.n_kv", min_val=exp_mq_kv, max_val=exp_mq_kv)
        _require_int(mq_cfg.get("vocab"), "V5.mqar.config.vocab", min_val=exp_mq_vocab, max_val=exp_mq_vocab)
        fb = mq_cfg.get("disjoint_filler_band")
        if not (isinstance(fb, list) and len(fb) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in fb) and fb == exp_filler_band):
            raise ValueError(f"V5.mqar.config.disjoint_filler_band mismatch: got {fb!r}, expected {exp_filler_band!r}")
        _require_int(mq_cfg.get("steps"), "V5.mqar.config.steps", min_val=exp_mq_steps, max_val=exp_mq_steps)
        _require_int(mq_cfg.get("batch_size"), "V5.mqar.config.batch_size", min_val=exp_mq_bs, max_val=exp_mq_bs)
        _require_int(mq_cfg.get("eval_batches"), "V5.mqar.config.eval_batches", min_val=exp_mq_eb, max_val=exp_mq_eb)
        _require_int(mq_cfg.get("dim"), "V5.mqar.config.dim", min_val=exp_dim, max_val=exp_dim)
        _require_int(mq_cfg.get("depth"), "V5.mqar.config.depth", min_val=exp_mq_depth, max_val=exp_mq_depth)
        _require_float_close(mq_cfg.get("polar_lr_scale_matched"), 1.0, "V5.mqar.config.polar_lr_scale_matched", atol=1e-12)

        for ak, exp_opt in (("ChordV67_ATG_O6_Unguarded", "ChordATGOptim_O6"), ("ChordV66_Polar", "ChordClosPolarOptim_v66")):
            _require_trained_arm(
                ts.get(ak),
                kind="v5_ts",
                ctx=f"V5.tinystories.{ak}",
                expected_opt_type=exp_opt,
                expected_steps=exp_ts_steps,
                expected_param_profile=_expected_arm_param_profile("V5_TS", ak, smoke_flag),
                expected_guard=(False, 0.0, 0.0),
                expected_opt_guard_active=False,
            )
            _require_trained_arm(
                mq.get(ak),
                kind="v5_mqar",
                ctx=f"V5.mqar.{ak}",
                expected_opt_type=exp_opt,
                expected_steps=exp_mq_steps,
                expected_param_profile=_expected_arm_param_profile("V5_MQAR", ak, smoke_flag),
                expected_guard=(False, 0.0, 0.0),
                expected_opt_guard_active=False,
            )
        prov_ds = prov_entry.get("dataset_identity")
        if not isinstance(prov_ds, dict):
            raise ValueError(f"V5 missing required stage_provenance.dataset_identity in {out_path}")
        ts_src = _require_nonempty_str(prov_ds.get("tinystories_source"), "V5.dataset_identity.tinystories_source")
        _require_int(prov_ds.get("train_docs_used"), "V5.dataset_identity.train_docs_used", min_val=1)
        _require_int(prov_ds.get("val_docs_used"), "V5.dataset_identity.val_docs_used", min_val=1)
        _require_int(prov_ds.get("doc_overlap_count"), "V5.dataset_identity.doc_overlap_count", min_val=0, max_val=0)
        _require_sha256_hex(prov_ds.get("train_split_sha256"), "V5.dataset_identity.train_split_sha256")
        _require_sha256_hex(prov_ds.get("val_split_sha256"), "V5.dataset_identity.val_split_sha256")
        _require_int(prov_ds.get("mqar_unique_train_episodes"), "V5.dataset_identity.mqar_unique_train_episodes", min_val=1)
        _require_int(prov_ds.get("mqar_unique_val_episodes"), "V5.dataset_identity.mqar_unique_val_episodes", min_val=1)
        _require_int(prov_ds.get("mqar_train_val_episode_overlap"), "V5.dataset_identity.mqar_train_val_episode_overlap", min_val=0, max_val=0)
        _require_int(prov_ds.get("mqar_filler_key_collisions"), "V5.dataset_identity.mqar_filler_key_collisions", min_val=0, max_val=0)
        _require_sha256_hex(prov_ds.get("mqar_train_episodes_sha256"), "V5.dataset_identity.mqar_train_episodes_sha256")
        _require_sha256_hex(prov_ds.get("mqar_val_episodes_sha256"), "V5.dataset_identity.mqar_val_episodes_sha256")
        stage_ds = _extract_stage_dataset_identity(st_key, stage_data)
        if stage_ds != prov_ds:
            raise ValueError(
                f"V5 dataset_identity mismatch in {out_path}: provenance={prov_ds!r} vs stage_data={stage_ds!r}"
            )
        if real_only and ts_src.lower().startswith("synthetic"):
            raise ValueError(f"V5 contains synthetic tinystories_source={ts_src!r} in a real-data run")

    elif st_key == "V6_part5_and_secant_moments":
        cfg = stage_data.get("config")
        if (
            not isinstance(cfg, dict)
            or cfg.get("smoke") != smoke_flag
            or cfg.get("use_megakernel") != meta["use_megakernel"]
            or cfg.get("seed") != meta["seed"]
        ):
            raise ValueError(f"V6 config invalid/mismatched in {out_path}")
        v6a = stage_data.get("V6a_width_scaled_clos3_vs_dense")
        v6b = stage_data.get("V6b_part5_t2b_ablation")
        v6c = stage_data.get("V6c_secant_vs_tangent_moments")
        if not isinstance(v6a, dict) or not isinstance(v6b, dict) or not isinstance(v6c, dict):
            raise ValueError(f"V6 missing required V6a/V6b/V6c sub-reports in {out_path}")

        # V6a: recompute EXACT dimensions, Clos-3 factorizations, parameter counts, NS FLOPs, & ratios!
        expected_v6a_widths = (256, 512, 1024, 2048)
        if set(v6a.keys()) != {f"d_{w}" for w in expected_v6a_widths}:
            raise ValueError(f"V6a width keys mismatch in {out_path}: got {sorted(v6a.keys())}")
        timed_widths_exp = (256,) if smoke_flag else expected_v6a_widths
        for d_w in expected_v6a_widths:
            dk_key = f"d_{d_w}"
            row = v6a.get(dk_key)
            if not isinstance(row, dict):
                raise ValueError(f"V6a.{dk_key} missing in {out_path}")
            exp_s = _expected_v6a_spec(d_w)
            _require_int(row.get("dim"), f"V6a.{dk_key}.dim", min_val=exp_s["dim"], max_val=exp_s["dim"])
            _require_int(row.get("k_reads"), f"V6a.{dk_key}.k_reads", min_val=exp_s["k_reads"], max_val=exp_s["k_reads"])
            _require_int(row.get("d_mem"), f"V6a.{dk_key}.d_mem", min_val=exp_s["d_mem"], max_val=exp_s["d_mem"])
            _require_int(row.get("fine_dim"), f"V6a.{dk_key}.fine_dim", min_val=exp_s["fine_dim"], max_val=exp_s["fine_dim"])
            ab = row.get("clos_ab")
            if not (isinstance(ab, list) and len(ab) == 2):
                raise ValueError(f"V6a.{dk_key}.clos_ab must be a 2-int list, got {ab!r}")
            a_v = _require_int(ab[0], f"V6a.{dk_key}.clos_ab[0]", min_val=exp_s["clos_ab"][0], max_val=exp_s["clos_ab"][0])
            b_v = _require_int(ab[1], f"V6a.{dk_key}.clos_ab[1]", min_val=exp_s["clos_ab"][1], max_val=exp_s["clos_ab"][1])
            if a_v * b_v != d_w:
                raise ValueError(f"V6a.{dk_key}.clos_ab product {a_v}*{b_v} != {d_w}")
            _require_int(
                row.get("dense_semantic_params"),
                f"V6a.{dk_key}.dense_semantic_params",
                min_val=exp_s["dense_semantic_params"],
                max_val=exp_s["dense_semantic_params"],
            )
            _require_int(
                row.get("clos3_semantic_params"),
                f"V6a.{dk_key}.clos3_semantic_params",
                min_val=exp_s["clos3_semantic_params"],
                max_val=exp_s["clos3_semantic_params"],
            )
            _require_float_close(
                row.get("param_reduction_x"), exp_s["param_reduction_x"], f"V6a.{dk_key}.param_reduction_x", atol=1e-6
            )
            _require_int(
                row.get("dense_ns_cubic_flops_7step"),
                f"V6a.{dk_key}.dense_ns_cubic_flops_7step",
                min_val=exp_s["dense_ns_cubic_flops_7step"],
                max_val=exp_s["dense_ns_cubic_flops_7step"],
            )
            _require_int(
                row.get("clos3_ns_cubic_flops_7step"),
                f"V6a.{dk_key}.clos3_ns_cubic_flops_7step",
                min_val=exp_s["clos3_ns_cubic_flops_7step"],
                max_val=exp_s["clos3_ns_cubic_flops_7step"],
            )
            _require_float_close(
                row.get("ns_flop_speedup_x"), exp_s["ns_flop_speedup_x"], f"V6a.{dk_key}.ns_flop_speedup_x", atol=1e-6
            )
            if d_w in timed_widths_exp:
                d_ms = _require_float(row.get("dense_opt_step_ms"), f"V6a.{dk_key}.dense_opt_step_ms", min_val=0.0)
                c_ms = _require_float(row.get("clos3_opt_step_ms"), f"V6a.{dk_key}.clos3_opt_step_ms", min_val=0.0)
                m_sp = _require_float(row.get("measured_opt_step_speedup_x"), f"V6a.{dk_key}.measured_opt_step_speedup_x", min_val=0.0)
                exp_m_sp = round(d_ms / max(1e-6, c_ms), 3)
                if abs(m_sp - exp_m_sp) > 2e-3:
                    raise ValueError(
                        f"V6a.{dk_key}.measured_opt_step_speedup_x mismatch: got {m_sp}, expected {exp_m_sp}"
                    )
                tp = _require_nonempty_str(row.get("timing_protocol"), f"V6a.{dk_key}.timing_protocol")
                if tp != "eager_python_synthetic_grad_optimizer_step":
                    raise ValueError(f"V6a.{dk_key}.timing_protocol unexpected: {tp!r}")
            else:
                if not _require_bool(row.get("timing_skipped_in_smoke"), f"V6a.{dk_key}.timing_skipped_in_smoke"):
                    raise ValueError(f"V6a.{dk_key} expected timing_skipped_in_smoke=True")

        # V6b: enforce IMMUTABLE runner config (by smoke/full) and FIXED cadence-4 & block sizes per arm!
        v6b_cfg = v6b.get("config")
        if not isinstance(v6b_cfg, dict) or v6b_cfg.get("smoke") != smoke_flag or v6b_cfg.get("use_megakernel") != meta["use_megakernel"]:
            raise ValueError(f"V6b config invalid/mismatched in {out_path}")
        exp_v6b_dim = 64 if smoke_flag else 256
        exp_v6b_depth = 2 if smoke_flag else 4
        exp_v6b_steps = 12 if smoke_flag else 800
        exp_v6b_bs = 2 if smoke_flag else 64
        exp_v6b_eb = 1 if smoke_flag else 12
        exp_v6b_blk = 32 if smoke_flag else 64
        exp_v6b_cad = 4
        _require_int(v6b_cfg.get("dim"), "V6b.config.dim", min_val=exp_v6b_dim, max_val=exp_v6b_dim)
        _require_int(v6b_cfg.get("depth"), "V6b.config.depth", min_val=exp_v6b_depth, max_val=exp_v6b_depth)
        _require_int(v6b_cfg.get("steps"), "V6b.config.steps", min_val=exp_v6b_steps, max_val=exp_v6b_steps)
        _require_int(v6b_cfg.get("batch_size"), "V6b.config.batch_size", min_val=exp_v6b_bs, max_val=exp_v6b_bs)
        _require_int(v6b_cfg.get("eval_batches"), "V6b.config.eval_batches", min_val=exp_v6b_eb, max_val=exp_v6b_eb)
        _require_int(v6b_cfg.get("rect_block_size"), "V6b.config.rect_block_size", min_val=exp_v6b_blk, max_val=exp_v6b_blk)
        if _require_nonempty_str(v6b_cfg.get("block_polar_method"), "V6b.config.block_polar_method") != "ns":
            raise ValueError(f"V6b.config.block_polar_method mismatch: got {v6b_cfg.get('block_polar_method')!r}, expected 'ns'")
        _require_int(v6b_cfg.get("cadence_k"), "V6b.config.cadence_k", min_val=exp_v6b_cad, max_val=exp_v6b_cad)
        expected_v6b_arms = {
            "DenseSem_Cadence1": ("dense", None, 1, "svd"),
            "Clos3Sem_Cadence1": ("clos3", None, 1, "svd"),
            "DenseSem_BlockPolar": ("dense", exp_v6b_blk, 1, "ns"),
            "Clos3Sem_Cadence4": ("clos3", None, exp_v6b_cad, "svd"),
        }
        for ak, exp_tuple in expected_v6b_arms.items():
            _require_trained_arm(
                v6b.get(ak),
                kind="v6_t2b",
                ctx=f"V6b.{ak}",
                expected_opt_type="ChordATGOptim_O6",
                expected_steps=exp_v6b_steps,
                expected_param_profile=_expected_arm_param_profile("V6B", ak, smoke_flag),
                expected_opt_guard_active=False,
                expected_rail_norm_cap=0.04,
                expected_v6b_cfg=exp_tuple,
            )
        if v6b["Clos3Sem_Cadence1"]["semantic_head_params"] >= v6b["DenseSem_Cadence1"]["semantic_head_params"]:
            raise ValueError("V6b Clos3Sem_Cadence1 must have fewer semantic_head_params than DenseSem_Cadence1")
        if v6b["Clos3Sem_Cadence4"]["semantic_head_params"] != v6b["Clos3Sem_Cadence1"]["semantic_head_params"]:
            raise ValueError("V6b Clos3Sem_Cadence4 must match Clos3Sem_Cadence1 semantic_head_params")

        # V6c: enforce IMMUTABLE experiment spec, exact zero-tol opening, tolerance agreement, & metric inventory (R7-5!)
        v6c_cfg = v6c.get("config")
        if not isinstance(v6c_cfg, dict):
            raise ValueError(f"V6c missing config in {out_path}")
        exp_v6c_inst = 2 if smoke_flag else 12
        _require_float_close(v6c_cfg.get("tau"), 8.0, "V6c.config.tau", atol=1e-12)
        _require_float_close(v6c_cfg.get("u"), 1.0, "V6c.config.u", atol=1e-12)
        _require_float_close(v6c_cfg.get("m_bound"), 1.0, "V6c.config.m_bound", atol=1e-12)
        _require_int(v6c_cfg.get("n_instances"), "V6c.config.n_instances", min_val=exp_v6c_inst, max_val=exp_v6c_inst)
        _require_float_close(v6c_cfg.get("remote_tail_eps"), 1e-3, "V6c.config.remote_tail_eps", atol=1e-12)
        by_eps = v6c.get("by_eps")
        expected_v6c_eps = (
            ("eps_0.5", 0.5),
            ("eps_0.25", 0.25),
            ("eps_0.1", 0.1),
            ("eps_0.05", 0.05),
            ("eps_0.0", 0.0),
        )
        expected_eps_keys = {ek for ek, _ in expected_v6c_eps}
        if not isinstance(by_eps, dict) or set(by_eps.keys()) != expected_eps_keys:
            raise ValueError(
                f"V6c.by_eps keys mismatch in {out_path}: got {sorted(by_eps.keys()) if isinstance(by_eps, dict) else type(by_eps).__name__}, "
                f"expected {sorted(expected_eps_keys)}"
            )
        expected_modes = ("first_order_full", "first_order_rank8", "first_order_rank4")
        expected_moments = ("tangent", "secant", "secant_remote_tail")
        max_tiles_v6c = 16.0
        v6c_prev_t0: dict[tuple[str, str], int] = {}
        v6c_t1_by_t0: dict[tuple[str, str, int, bool], float | None] = {}
        v6c_cmp_by_t0: dict[tuple[str, int, int], tuple[float | None, float | None]] = {}
        for ek, eps_val in expected_v6c_eps:
            m_map = by_eps.get(ek)
            if not isinstance(m_map, dict) or set(m_map.keys()) != set(expected_modes):
                raise ValueError(f"V6c.by_eps.{ek} mode keys invalid")
            for m_lbl in expected_modes:
                cm = m_map.get(m_lbl)
                if not isinstance(cm, dict):
                    raise ValueError(f"V6c.by_eps.{ek}.{m_lbl} missing")
                for req_k in (
                    "tangent",
                    "secant",
                    "secant_remote_tail",
                    "empirical_secant_le_tangent_rate",
                    "tiles_saved_by_secant",
                    "tier1_cert_tightening_x",
                ):
                    if req_k not in cm:
                        raise ValueError(f"V6c.{ek}.{m_lbl} missing required key {req_k!r}")
                t1_counts_mm: dict[str, int] = {}
                t0_counts_mm: dict[str, int] = {}
                for mm_name in expected_moments:
                    mm_obj = cm.get(mm_name)
                    if not isinstance(mm_obj, dict):
                        raise ValueError(f"V6c.{ek}.{m_lbl}.{mm_name} missing")
                    _require_float(mm_obj.get("cert_valid_rate"), f"V6c.{ek}.{m_lbl}.{mm_name}.cert_valid_rate", min_val=1.0, max_val=1.0)
                    _require_float(mm_obj.get("tol_satisfied_rate"), f"V6c.{ek}.{m_lbl}.{mm_name}.tol_satisfied_rate", min_val=1.0, max_val=1.0)
                    m_cert = _require_float(mm_obj.get("mean_cert_l2"), f"V6c.{ek}.{m_lbl}.{mm_name}.mean_cert_l2", min_val=0.0)
                    m_act = _require_float(mm_obj.get("mean_actual_l2"), f"V6c.{ek}.{m_lbl}.{mm_name}.mean_actual_l2", min_val=0.0)
                    _check_rounded_cert_and_error(m_cert, m_act, eps_val, f"V6c.{ek}.{m_lbl}.{mm_name}")
                    m_open = _require_float(
                        mm_obj.get("mean_tiles_opened"),
                        f"V6c.{ek}.{m_lbl}.{mm_name}.mean_tiles_opened",
                        min_val=0.0,
                        max_val=max_tiles_v6c,
                    )
                    m_recs = _require_float(
                        mm_obj.get("mean_records_read"),
                        f"V6c.{ek}.{m_lbl}.{mm_name}.mean_records_read",
                        min_val=0.0,
                        max_val=256.0,
                    )
                    t0_cnt, t1_cnt, t2_cnt, k_est_v6c = _validate_aggregate_3tier_opening(
                        hist=mm_obj.get("tier_histogram"),
                        n_queries=exp_v6c_inst,
                        n_tiles=16,
                        records_per_tile=16,
                        mean_tiles_opened=m_open,
                        mean_records_read=m_recs,
                        mean_open_fraction=None,
                        eps_val=eps_val,
                        ctx=f"V6c.{ek}.{m_lbl}.{mm_name}",
                    )
                    t0_counts_mm[mm_name] = t0_cnt
                    t1_counts_mm[mm_name] = t1_cnt + t2_cnt
                    p_key = (m_lbl, mm_name)
                    if p_key in v6c_prev_t0 and t0_cnt > v6c_prev_t0[p_key]:
                        raise ValueError(
                            f"V6c.{ek}.{m_lbl}.{mm_name}: tier0 count increased as eps decreased ({v6c_prev_t0[p_key]} -> {t0_cnt})"
                        )
                    v6c_prev_t0[p_key] = t0_cnt
                    if k_est_v6c == exp_v6c_inst * 16 and (m_cert != 0.0 or m_act != 0.0):
                        raise ValueError(
                            f"V6c.{ek}.{m_lbl}.{mm_name}: full opening (16/16 tiles) must yield exact 0.0 cert/error, "
                            f"got cert={m_cert}, act={m_act}"
                        )
                    if "mean_tier1_cert_l2" not in mm_obj:
                        raise ValueError(f"V6c.{ek}.{m_lbl}.{mm_name} missing mean_tier1_cert_l2")
                    t1_v = mm_obj.get("mean_tier1_cert_l2")
                    if t1_cnt + t2_cnt > 0:
                        t1_f = _require_float(t1_v, f"V6c.{ek}.{m_lbl}.{mm_name}.mean_tier1_cert_l2", min_val=0.0)
                        if t0_cnt == 0 and t2_cnt == 0 and t1_cnt == exp_v6c_inst and abs(t1_f - m_cert) > 1e-12:
                            raise ValueError(
                                f"V6c.{ek}.{m_lbl}.{mm_name}: all-Tier-1 row requires mean_tier1_cert_l2 ({t1_f}) == mean_cert_l2 ({m_cert})"
                            )
                        if eps_val > 0.0:
                            min_t1_lb = (t2_cnt / (t1_cnt + t2_cnt)) * eps_val - 1e-6
                            if t2_cnt > 0 and t1_f < min_t1_lb:
                                raise ValueError(
                                    f"V6c.{ek}.{m_lbl}.{mm_name}: mean_tier1_cert_l2={t1_f} impossible for tier1={t1_cnt}, "
                                    f"tier2={t2_cnt} at eps={eps_val} (must be >= {min_t1_lb:.6f})"
                                )
                            if t2_cnt == 0 and t1_cnt > 0 and t1_f > eps_val + 1e-6:
                                raise ValueError(
                                    f"V6c.{ek}.{m_lbl}.{mm_name}: mean_tier1_cert_l2={t1_f} exceeds eps={eps_val} despite tier2=0"
                                )
                        # For `secant_remote_tail`, remote-tail omission is active for eps > 0 and disabled at eps == 0
                        # (where it coincides exactly with plain `secant`), whereas `tangent` & `secant` are invariant across ALL eps!
                        t1_scope = (mm_name == "secant_remote_tail" and eps_val == 0.0)
                        t1_key = (m_lbl, mm_name, t0_cnt, t1_scope)
                        if t1_key in v6c_t1_by_t0:
                            ref_t1 = v6c_t1_by_t0[t1_key]
                            if ref_t1 is None or abs(t1_f - ref_t1) > 1e-12:
                                raise ValueError(
                                    f"V6c.{ek}.{m_lbl}.{mm_name}: mean_tier1_cert_l2={t1_f} drifted from {ref_t1} across eps rows with identical tier0={t0_cnt}"
                                )
                        else:
                            v6c_t1_by_t0[t1_key] = t1_f
                        if t1_scope:
                            sec_ref_t1 = cm["secant"]["mean_tier1_cert_l2"]
                            if sec_ref_t1 is None or abs(t1_f - float(sec_ref_t1)) > 1e-12:
                                raise ValueError(
                                    f"V6c.{ek}.{m_lbl}.{mm_name}: at eps=0.0 remote omission is disabled so "
                                    f"mean_tier1_cert_l2={t1_f} must equal secant={sec_ref_t1}"
                                )
                    elif t1_v is not None:
                        raise ValueError(
                            f"V6c.{ek}.{m_lbl}.{mm_name}: mean_tier1_cert_l2 expected None when tier1+tier2==0, got {t1_v!r}"
                        )
                    else:
                        t1_scope = (mm_name == "secant_remote_tail" and eps_val == 0.0)
                        v6c_t1_by_t0.setdefault((m_lbl, mm_name, t0_cnt, t1_scope), None)
                t_open = float(cm["tangent"]["mean_tiles_opened"])
                s_open = float(cm["secant"]["mean_tiles_opened"])
                saved = _require_float(
                    cm.get("tiles_saved_by_secant"),
                    f"V6c.{ek}.{m_lbl}.tiles_saved_by_secant",
                    min_val=-max_tiles_v6c,
                    max_val=max_tiles_v6c,
                )
                exp_saved = round(t_open - s_open, 3)
                if abs(saved - exp_saved) > 2e-3:
                    raise ValueError(
                        f"V6c.{ek}.{m_lbl}.tiles_saved_by_secant mismatch: got {saved}, expected {exp_saved}"
                    )
                t_t1 = cm["tangent"]["mean_tier1_cert_l2"]
                s_t1 = cm["secant"]["mean_tier1_cert_l2"]
                tight_x = cm.get("tier1_cert_tightening_x")
                tx_norm: float | None = None
                if t_t1 is not None and s_t1 is not None and float(s_t1) > 0.0:
                    tx_norm = _require_float(tight_x, f"V6c.{ek}.{m_lbl}.tier1_cert_tightening_x", min_val=0.0)
                    exp_tx = round(float(t_t1) / max(1e-12, float(s_t1)), 3)
                    if abs(tx_norm - exp_tx) > 2e-3:
                        raise ValueError(
                            f"V6c.{ek}.{m_lbl}.tier1_cert_tightening_x mismatch: got {tx_norm}, expected {exp_tx}"
                        )
                elif tight_x is not None:
                    raise ValueError(f"V6c.{ek}.{m_lbl}.tier1_cert_tightening_x expected None, got {tight_x!r}")
                emp_r = cm.get("empirical_secant_le_tangent_rate")
                n_tan = t1_counts_mm["tangent"]
                n_sec = t1_counts_mm["secant"]
                n_cmp = min(n_tan, n_sec)
                emp_norm: float | None = None
                if n_cmp > 0:
                    emp_norm = _require_float(
                        emp_r, f"V6c.{ek}.{m_lbl}.empirical_secant_le_tangent_rate", min_val=0.0, max_val=1.0
                    )
                    k_dom = int(round(emp_norm * n_cmp))
                    if not (0 <= k_dom <= n_cmp) or abs(round(k_dom / n_cmp, 6) - emp_norm) > 1e-12:
                        raise ValueError(
                            f"V6c.{ek}.{m_lbl}.empirical_secant_le_tangent_rate={emp_norm} is not a canonical "
                            f"6-decimal integer ratio k/{n_cmp} (nearest k={k_dom} -> {round(k_dom / n_cmp, 6)})"
                        )
                    if n_tan == n_sec and t_t1 is not None and s_t1 is not None:
                        # Max rounding drift between two 6-decimal rounded means is 2 * 0.5e-6 = 1e-6 (+ 1e-11 slack).
                        if k_dom == 0 and float(s_t1) < float(t_t1) - 1.0001e-6:
                            raise ValueError(
                                f"V6c.{ek}.{m_lbl}: empirical_secant_le_tangent_rate=0.0 contradicts "
                                f"mean_tier1_cert_l2 secant={s_t1} < tangent={t_t1}"
                            )
                        if k_dom == n_cmp and float(s_t1) > float(t_t1) + 1.0001e-6:
                            raise ValueError(
                                f"V6c.{ek}.{m_lbl}: empirical_secant_le_tangent_rate=1.0 contradicts "
                                f"mean_tier1_cert_l2 secant={s_t1} > tangent={t_t1}"
                            )
                elif emp_r is not None:
                    raise ValueError(
                        f"V6c.{ek}.{m_lbl}.empirical_secant_le_tangent_rate expected None, got {emp_r!r}"
                    )
                cmp_key = (m_lbl, t0_counts_mm["tangent"], t0_counts_mm["secant"])
                if cmp_key in v6c_cmp_by_t0:
                    ref_emp, ref_tx = v6c_cmp_by_t0[cmp_key]
                    if (emp_norm is None) != (ref_emp is None) or (emp_norm is not None and ref_emp is not None and abs(emp_norm - ref_emp) > 1e-12):
                        raise ValueError(
                            f"V6c.{ek}.{m_lbl}: empirical_secant_le_tangent_rate={emp_norm} drifted from {ref_emp} across eps rows"
                        )
                    if (tx_norm is None) != (ref_tx is None) or (tx_norm is not None and ref_tx is not None and abs(tx_norm - ref_tx) > 1e-12):
                        raise ValueError(
                            f"V6c.{ek}.{m_lbl}: tier1_cert_tightening_x={tx_norm} drifted from {ref_tx} across eps rows"
                        )
                else:
                    v6c_cmp_by_t0[cmp_key] = (emp_norm, tx_norm)


def _load_or_validate_resume(
    out_path: Path,
    meta: dict[str, Any],
    *,
    overwrite: bool,
    smoke: bool,
    explicit_out: bool = True,
    requested_stage_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Strictly validate existing checkpoint, stage lifecycle, dataset identity, & schema before resuming."""
    if not out_path.exists() or overwrite:
        return {"meta": meta, "stage_provenance": {}}
    if smoke and not explicit_out:
        # Default scratch path `/tmp/v67_smoke_evidence.json` is safe to reset between smoke runs
        return {"meta": meta, "stage_provenance": {}}
    try:
        prev = load_json_strict(out_path)
    except Exception as exc:
        raise RuntimeError(
            f"Refusing to silently discard malformed/nonfinite checkpoint {out_path} (pass --overwrite to reset): {exc}"
        ) from exc
    if not isinstance(prev.get("meta"), dict):
        raise RuntimeError(f"Checkpoint {out_path} missing valid 'meta' object (pass --overwrite to reset)")
    if "failed_stage" in prev:
        raise ValueError(
            f"Refusing to silently resume failed checkpoint {out_path} (failed_stage={prev['failed_stage']!r}; "
            "pass --overwrite to start clean)"
        )
    prev_meta = prev["meta"]
    mismatches = [
        f"{k}: existing={prev_meta.get(k)!r} vs requested={meta.get(k)!r}"
        for k in _RESUME_IDENTITY_KEYS
        if prev_meta.get(k) != meta.get(k)
    ]
    if mismatches:
        raise ValueError(
            f"Refusing to merge incompatible checkpoint {out_path} (pass --overwrite to reset): "
            + "; ".join(mismatches)
        )
    prev_prov = prev.get("stage_provenance")
    if not isinstance(prev_prov, dict):
        raise ValueError(
            f"Refusing to resume checkpoint {out_path} missing 'stage_provenance' map (pass --overwrite to reset)"
        )
    valid_stage_keys = set(STAGE_CODE_TO_KEY.values())
    for pk, sp in prev_prov.items():
        if pk not in valid_stage_keys:
            raise ValueError(f"Checkpoint {out_path} has unknown stage_provenance key {pk!r} (pass --overwrite to reset)")
        if not isinstance(sp, dict) or sp.get("status") != "completed":
            raise ValueError(
                f"Refusing to resume checkpoint {out_path} with non-completed stage {pk!r} "
                f"(status={sp.get('status') if isinstance(sp, dict) else None!r}; pass --overwrite to reset)"
            )
        if pk not in prev:
            raise ValueError(
                f"Checkpoint {out_path} has dangling provenance for missing stage {pk!r} (pass --overwrite to reset)"
            )

    for sk in STAGE_CODE_TO_KEY.values():
        if sk in prev:
            _validate_stage_structure_and_identity(sk, prev[sk], prev_prov.get(sk), meta, out_path)
    if not smoke and not bool(meta.get("allow_synthetic_fallback", False)):
        synth = _find_synthetic_sources(prev)
        if synth:
            raise ValueError(
                f"Refusing to merge checkpoint {out_path} containing synthetic dataset results into a real-data run "
                f"(pass --overwrite to reset): {', '.join(synth)}"
            )
    prev["meta"] = meta
    return prev


def main() -> None:
    ap = argparse.ArgumentParser(description="Chord v6.7 Empirical Tesla T4 & CPU Smoke Benchmark Suite (V1-V6)")
    ap.add_argument("--stages", type=str, default="all", help="Comma-separated subset of V1,V2,V3,V4,V5,V6 or 'all'")
    ap.add_argument("--smoke", action="store_true", help="Fast CPU/GPU smoke run completing in <20s")
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSON checkpoint path (default: /tmp/v67_smoke_evidence.json in --smoke, "
        "benchmarks/v6_7_colab/t4_v67_evidence.json in full mode)",
    )
    ap.add_argument("--seed", type=int, default=2026, help="Base deterministic RNG seed")
    ap.add_argument(
        "--use-megakernel",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable fused CUDA Megakernel v6.7 & V4.1 (default: True on CUDA, False on CPU)",
    )
    ap.add_argument(
        "--allow-synthetic-fallback",
        action="store_true",
        help="Explicit opt-in to fall back to synthetic CIFAR-10/TinyStories if real datasets fail in non-smoke mode",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing checkpoint file even if its device/seed/config identity differs",
    )
    ap.add_argument("--data-dir", type=str, default="/tmp/chord_v67_data", help="Dataset cache directory")
    args = ap.parse_args()

    stages = parse_stages(args.stages)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke and device.type == "cpu":
        # Avoid OpenMP thread-pool contention on tiny CPU smoke batches
        torch.set_num_threads(1)
    use_mk = (True if args.use_megakernel is None else bool(args.use_megakernel)) and (device.type == "cuda")
    explicit_out = args.out is not None
    out_path = (
        Path(args.out)
        if explicit_out
        else (Path("/tmp/v67_smoke_evidence.json") if args.smoke else (V67_DIR / "t4_v67_evidence.json"))
    )
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "schema_version": SCHEMA_VERSION,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "use_megakernel": bool(use_mk),
        "allow_synthetic_fallback": bool(args.allow_synthetic_fallback),
        "stages_requested": stages,
        "sync_boundaries_note": (
            "Checked Q30 rail safety guards and PyTorch GradScaler retain explicit safety/inf synchronization boundaries."
        ),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    requested_stage_keys = {STAGE_CODE_TO_KEY[st] for st in stages}
    report = _load_or_validate_resume(
        out_path,
        meta,
        overwrite=args.overwrite,
        smoke=args.smoke,
        explicit_out=explicit_out,
        requested_stage_keys=requested_stage_keys,
    )
    last_valid_report = copy.deepcopy(report)

    print(
        f"Running Chord v6.7 Benchmark Suite on {meta['gpu_name']} "
        f"(stages={stages}, smoke={args.smoke}, megakernel={use_mk}, seed={args.seed}, out={out_path})",
        flush=True,
    )
    t_all = time.perf_counter()

    stage_dispatch: list[tuple[str, str, Callable[[Callable[[dict[str, Any]], None]], dict[str, Any]]]] = [
        ("V1", "V1_vision_scaling", lambda cb: run_stage_v1(device, smoke=args.smoke, use_mk=use_mk, seed=args.seed, checkpoint_cb=cb)),
        ("V2", "V2_lowrank_3tier_memory", lambda cb: run_stage_v2(device, smoke=args.smoke, seed=args.seed, checkpoint_cb=cb)),
        ("V3", "V3_swapped_chart_t2b", lambda cb: run_stage_v3(device, smoke=args.smoke, use_mk=use_mk, seed=args.seed, checkpoint_cb=cb)),
        ("V4", "V4_cifar10_mosaic_t2c", lambda cb: run_stage_v4(
            device, smoke=args.smoke, use_mk=use_mk, seed=args.seed, data_dir=data_dir,
            allow_synthetic_fallback=args.allow_synthetic_fallback, checkpoint_cb=cb,
        )),
        ("V5", "V5_tinystories_and_mqar", lambda cb: run_stage_v5(
            device, smoke=args.smoke, use_mk=use_mk, seed=args.seed,
            allow_synthetic_fallback=args.allow_synthetic_fallback, checkpoint_cb=cb,
        )),
        ("V6", "V6_part5_and_secant_moments", lambda cb: run_stage_v6(
            device, smoke=args.smoke, use_mk=use_mk, seed=args.seed, checkpoint_cb=cb,
        )),
    ]

    for st_code, st_key, runner in stage_dispatch:
        if st_code not in stages:
            continue

        running_prov: dict[str, Any] = {
            **{k: meta[k] for k in _RESUME_IDENTITY_KEYS},
            "status": "running",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        def _ckpt(partial: dict[str, Any], key: str = st_key, rprov: dict[str, Any] = running_prov) -> None:
            nonlocal last_valid_report
            report[key] = partial
            # Immediately invalidate any stale `"completed"` provenance BEFORE saving partial rerun data!
            report.setdefault("stage_provenance", {})[key] = dict(rprov)
            save_json(out_path, report)
            last_valid_report = copy.deepcopy(report)

        try:
            stage_result = runner(_ckpt)
            prov_entry: dict[str, Any] = {
                **{k: meta[k] for k in _RESUME_IDENTITY_KEYS},
                "status": "completed",
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            ds_id = _extract_stage_dataset_identity(st_key, stage_result)
            if ds_id is not None:
                prov_entry["dataset_identity"] = ds_id
            prov_entry["stage_content_sha256"] = _canonical_json_sha256(stage_result)
            # Enforce the EXACT same complete typed schema + identity validator BEFORE marking completed!
            _validate_stage_structure_and_identity(st_key, stage_result, prov_entry, meta, out_path)
            report[st_key] = stage_result
            report.setdefault("stage_provenance", {})[st_key] = prov_entry
            save_json(out_path, report)
            last_valid_report = copy.deepcopy(report)
        except Exception as exc:
            failure_report = copy.deepcopy(last_valid_report)
            failure_report.setdefault("stage_provenance", {})[st_key] = {
                **{k: meta[k] for k in _RESUME_IDENTITY_KEYS},
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            failure_report["failed_stage"] = {
                "stage": st_code,
                "stage_key": st_key,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            save_json(out_path, failure_report)
            raise

    report["total_wall_sec"] = round(time.perf_counter() - t_all, 2)
    save_json(out_path, report)
    print(f"\n[DONE] Chord v6.7 stages {stages} completed in {report['total_wall_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
