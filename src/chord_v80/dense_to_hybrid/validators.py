# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strict validators, RFC-8259 JSON guard, sibling-module loader, and doc-start helper."""

from __future__ import annotations

import importlib
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor

from chord_v80.hub.json_strict import (
    dumps_strict_rfc8259,
    loads_strict_rfc8259,
    validate_bool,
    validate_int,
)

DeploymentRegimeV80 = Literal["static_frontier", "adaptive_full", "adaptive_bounded"]
GroupOperatorModeV80 = Literal["exact", "static_dyadic", "adaptive_full", "adaptive_bounded", "design_d"]

_VALID_DEPLOYMENT_REGIMES: tuple[DeploymentRegimeV80, ...] = (
    "static_frontier",
    "adaptive_full",
    "adaptive_bounded",
)
_VALID_GROUP_OPS: tuple[GroupOperatorModeV80, ...] = (
    "exact",
    "static_dyadic",
    "adaptive_full",
    "adaptive_bounded",
    "design_d",
)
_DEFAULT_ANATOMY_WINDOWS: tuple[int, ...] = (16, 32, 64, 128, 256)
_DEFAULT_CANDIDATE_WINDOWS: tuple[int, ...] = (16, 26, 32, 64, 128)
_DEFAULT_BETA_GRID: tuple[float, ...] = (0.0, 2.0**-10, 2.0**-8, 2.0**-6, 2.0**-4, 0.25, 0.5, 0.75)
_DEFAULT_ETA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
_DEFAULT_MU_GRID: tuple[float, ...] = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
_MAX_SAFE_INT: int = (1 << 53) - 1
_MAX_SEED_INT: int = (1 << 63) - 1


def _is_fake_mode_active() -> bool:
    """Return True iff a PyTorch ``FakeTensorMode`` is currently on the dispatch stack."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    return any(isinstance(m, FakeTensorMode) for m in _get_current_dispatch_mode_stack())


def _no_autocast_ctx(device: torch.device) -> Any:
    """Disable autocast cleanly on the target device type."""
    dev_t = device.type if device.type in ("cuda", "cpu", "xpu", "mps") else "cpu"
    return torch.amp.autocast(device_type=dev_t, enabled=False)


def _validate_int_strict(
    val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None
) -> int:
    return validate_int(val, name, min_val=min_val, max_val=max_val)


def _validate_float_strict(
    val: Any, name: str, *, min_val: float | None = None, max_val: float | None = None
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number (not bool), got {type(val).__name__}: {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {f!r}")
    if min_val is not None and f < min_val:
        raise ValueError(f"{name}={f} must be >= {min_val}")
    if max_val is not None and f > max_val:
        raise ValueError(f"{name}={f} must be <= {max_val}")
    return f


def _validate_bool_strict(val: Any, name: str) -> bool:
    return validate_bool(val, name)


def _validate_seed_strict(seed: Any, name: str = "seed") -> int:
    return _validate_int_strict(seed, name, min_val=0, max_val=_MAX_SEED_INT)


def _import_sibling_module(module_name: str) -> Any:
    """Import a sibling v7.0-transport module whether invoked via package, ``sys.path``, or repo root."""
    try:
        return importlib.import_module(f"benchmarks.v7_0_transport.{module_name}")
    except ImportError:
        pass
    try:
        return importlib.import_module(module_name)
    except ImportError:
        pass
    repo_root = Path(__file__).resolve().parents[3]
    mod_path = repo_root / "benchmarks" / "v7_0_transport" / f"{module_name}.py"
    if not mod_path.is_file():
        raise ImportError(f"Sibling module not found: {mod_path}")
    spec = importlib.util.spec_from_file_location(module_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _assert_json_str_keys_v80(obj: Any, path: str = "$") -> None:
    """Recursively reject non-``str`` JSON object keys (parity with ``eval_suite_v73``, ``B13``)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"JSON object key at {path} must be str, got {type(k).__name__}: {k!r}")
            _assert_json_str_keys_v80(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_json_str_keys_v80(v, f"{path}[{i}]")


def assert_strict_rfc8259_json_v80(obj: Any) -> str:
    """Validate and return strict RFC-8259 JSON (str keys only, ``allow_nan=False``, round-trip finite check)."""
    _assert_json_str_keys_v80(obj)
    s = dumps_strict_rfc8259(obj, sort_keys=True)
    loads_strict_rfc8259(s)
    return s


def compute_doc_starts_device_v80(
    bsz: int, seqlen: int, device: torch.device, doc_ids: Tensor | None = None
) -> Tensor:
    """Pure-device ``O(T)`` contiguous document-start indices ``seg_start [B, T]`` (``#666`` pure)."""
    if seqlen == 0:
        return torch.empty((bsz, 0), device=device, dtype=torch.int64)
    if doc_ids is None:
        return torch.zeros((bsz, seqlen), device=device, dtype=torch.int64)
    if doc_ids.ndim != 2 or tuple(doc_ids.shape) != (bsz, seqlen):
        raise ValueError(f"doc_ids must have shape ({bsz}, {seqlen}), got {tuple(doc_ids.shape)}")
    if doc_ids.device != device:
        raise ValueError(f"doc_ids device {doc_ids.device} != {device}")
    if doc_ids.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        raise ValueError(f"doc_ids must be integer tensor (not bool/float), got {doc_ids.dtype}")
    if seqlen == 1:
        return torch.zeros((bsz, 1), device=device, dtype=torch.int64)
    pos = torch.arange(seqlen, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, seqlen)
    is_start = torch.ones((bsz, seqlen), device=device, dtype=torch.bool)
    is_start[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    start_vals = torch.where(is_start, pos, torch.zeros_like(pos))
    return torch.cummax(start_vals, dim=1).values
