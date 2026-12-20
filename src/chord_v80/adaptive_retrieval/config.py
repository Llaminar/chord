# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Configuration, static dyadic tree layout, stats dataclass, and exact histogram p95."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor

V70_DIR = str(Path(__file__).resolve().parents[3] / "benchmarks" / "v7_0_transport")
_MAX_SAFE_INT_CFG: int = 1 << 30
_MAX_SEED_INT: int = (1 << 63) - 1
_VALID_ARMS: tuple[str, ...] = (
    "dense_exact",
    "fixed_dyadic_k1",
    "fixed_dyadic_k9",
    "beam_mean_k9",
    "adaptive_envelope",
)


def _is_fake_mode_active() -> bool:
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

        return any(isinstance(m, FakeTensorMode) for m in _get_current_dispatch_mode_stack())
    except Exception:
        return False


def _import_eval_suite_v73() -> Any:
    for cand in ("benchmarks.v7_0_transport.eval_suite_v73", "eval_suite_v73"):
        if cand in sys.modules:
            return sys.modules[cand]
    path = os.path.join(V70_DIR, "eval_suite_v73.py")
    spec = importlib.util.spec_from_file_location("eval_suite_v73", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load eval_suite_v73 from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_suite_v73"] = mod
    spec.loader.exec_module(mod)
    return mod


def _validate_int_strict(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int (not bool), got {val!r} ({type(val).__name__})")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return int(val)


def _validate_bool_strict(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {val!r} ({type(val).__name__})")
    return val


def _validate_seed_strict(val: Any, name: str = "seed") -> int:
    return _validate_int_strict(val, name, min_val=0, max_val=_MAX_SEED_INT)


@dataclass(frozen=True)
class AdaptiveDyadicConfigV80:
    """Frozen configuration for Chord v8.0 Adaptive Query-Dependent Dyadic Attention."""

    sink_tokens: int = 4
    window_size: int = 256
    page_size: int = 16
    beam_width: int = 2
    extra_page_budget: int = 8
    envelope_mode: Literal["box", "box_ball", "box_ball_pair"] = "box_ball_pair"
    rotary_dim: int = 64
    rope_layout: Literal["split_half", "interleaved"] = "split_half"
    max_levels: int = 16
    query_chunk_size: int = 64
    use_safe_threshold_prune: bool = False
    compute_certificates: bool = True
    routing_mode: Literal[
        "adaptive_envelope",
        "fixed_dyadic_k1",
        "fixed_dyadic_k9",
        "beam_mean_k9",
        "dense_exact",
    ] = "adaptive_envelope"
    num_dir_inv: int = 4
    num_dir_full: int = 4

    def __post_init__(self) -> None:
        _validate_int_strict(self.sink_tokens, "sink_tokens", min_val=0, max_val=_MAX_SAFE_INT_CFG)
        _validate_int_strict(self.window_size, "window_size", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        _validate_int_strict(self.page_size, "page_size", min_val=2, max_val=_MAX_SAFE_INT_CFG)
        _validate_int_strict(self.beam_width, "beam_width", min_val=0, max_val=_MAX_SAFE_INT_CFG)
        _validate_int_strict(self.extra_page_budget, "extra_page_budget", min_val=0, max_val=_MAX_SAFE_INT_CFG)
        _validate_int_strict(self.rotary_dim, "rotary_dim", min_val=0, max_val=_MAX_SAFE_INT_CFG)
        if self.rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim must be even, got {self.rotary_dim}")
        _validate_int_strict(self.max_levels, "max_levels", min_val=1, max_val=30)
        _validate_int_strict(self.query_chunk_size, "query_chunk_size", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        _validate_bool_strict(self.use_safe_threshold_prune, "use_safe_threshold_prune")
        _validate_bool_strict(self.compute_certificates, "compute_certificates")
        _validate_int_strict(self.num_dir_inv, "num_dir_inv", min_val=0, max_val=_MAX_SAFE_INT_CFG)
        _validate_int_strict(self.num_dir_full, "num_dir_full", min_val=0, max_val=_MAX_SAFE_INT_CFG)
        if self.envelope_mode not in ("box", "box_ball", "box_ball_pair"):
            raise ValueError(f"Invalid envelope_mode: {self.envelope_mode!r}")
        if self.rope_layout not in ("split_half", "interleaved"):
            raise ValueError(f"Invalid rope_layout: {self.rope_layout!r}")
        if self.routing_mode not in _VALID_ARMS:
            raise ValueError(f"Invalid routing_mode: {self.routing_mode!r}")
        if self.routing_mode == "adaptive_envelope" and self.extra_page_budget > 0 and self.beam_width < 1:
            raise ValueError("beam_width must be >= 1 when routing_mode='adaptive_envelope' and extra_page_budget > 0")
        if self.routing_mode in ("fixed_dyadic_k9", "beam_mean_k9"):
            k_tot = 1 + self.num_dir_inv + self.num_dir_full
            if k_tot >= self.page_size:
                raise ValueError(f"k_total ({k_tot}) must be < page_size ({self.page_size})")

    def level_quota(self, level: int) -> int:
        """Exact geometric quota `quota(B, b, j)` matching Lean `Chord.V80.AdaptiveRetrieval.quota`."""
        j = _validate_int_strict(level, "level", min_val=0)
        b_open = self.extra_page_budget
        if j == 0:
            return b_open
        if b_open == 0:
            return 0
        return self.beam_width + ((b_open - 1) >> j)

    def policy_dict(self) -> dict[str, Any]:
        return asdict(self)

    def policy_hash(self, extra_identity: dict[str, Any] | None = None) -> str:
        obj = self.policy_dict()
        if extra_identity is not None:
            obj["runtime_identity"] = extra_identity
        payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AdaptiveTreeLayoutV80:
    """Static shape-only layout of the zero-prefix-sum binary dyadic envelope tree (`<= 2*(T//P)`)."""

    seqlen: int
    n_levels: int
    level_widths: tuple[int, ...]
    level_caps: tuple[int, ...]
    level_offsets: tuple[int, ...]
    level_quotas: tuple[int, ...]
    total_slots: int


def compute_adaptive_tree_layout_v80(seqlen: int, cfg: AdaptiveDyadicConfigV80) -> AdaptiveTreeLayoutV80:
    """Compute static binary dyadic tree layout purely from `(seqlen, cfg)` (`0` tensor ops)."""
    t_len = _validate_int_strict(seqlen, "seqlen", min_val=0, max_val=_MAX_SAFE_INT_CFG)
    n_pages_max = max(0, t_len - cfg.window_size - cfg.sink_tokens) // cfg.page_size
    n_levels = 0
    n_tmp = n_pages_max
    while n_tmp > 0:
        n_levels += 1
        n_tmp = max(0, n_tmp - 2) // 2
    if n_levels > cfg.max_levels:
        raise ValueError(f"seqlen={t_len} requires {n_levels} dyadic levels > cfg.max_levels={cfg.max_levels}")
    widths: list[int] = []
    caps: list[int] = []
    offsets: list[int] = []
    quotas: list[int] = []
    off = 0
    for lvl in range(n_levels):
        w = cfg.page_size << lvl
        cap = t_len // w
        widths.append(w)
        caps.append(cap)
        offsets.append(off)
        quotas.append(cfg.level_quota(lvl))
        off += cap
    return AdaptiveTreeLayoutV80(
        seqlen=t_len,
        n_levels=n_levels,
        level_widths=tuple(widths),
        level_caps=tuple(caps),
        level_offsets=tuple(offsets),
        level_quotas=tuple(quotas),
        total_slots=off,
    )


def compute_exact_p95_from_histogram_v80(hist: Tensor) -> float:
    """Exact 95th percentile from integer count histogram `[B+1]` (`ceil(0.95 * N)` bin, fail-closed `B12`)."""
    if not isinstance(hist, Tensor) or hist.ndim != 1 or hist.numel() == 0:
        raise ValueError(
            f"Expected 1D nonempty integer histogram, got {type(hist).__name__} shape={getattr(hist, 'shape', None)}"
        )
    if hist.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        raise ValueError(f"Histogram must have integer dtype (not bool/float), got {hist.dtype}")
    counts = [int(x) for x in hist.detach().to(device="cpu", dtype=torch.int64).tolist()]
    if any(c < 0 for c in counts):
        raise ValueError(f"Histogram contains negative counts: {counts}")
    total = sum(counts)
    if total <= 0:
        return 0.0
    target = (95 * total + 99) // 100
    acc = 0
    for idx, c in enumerate(counts):
        acc += c
        if acc >= target:
            return float(idx)
    return float(len(counts) - 1)


@dataclass
class AdaptiveAttentionStatsV80:
    """Pure-device certificate & opening-cost tensors returned alongside attention output (0 host syncs!)."""

    argmax_certified: Tensor
    row_unresolved: Tensor
    best_exact_raw: Tensor
    max_closed_u: Tensor
    eta_ub: Tensor
    max_closed_spread: Tensor
    tv_bound: Tensor
    kl_bound: Tensor
    opened_pages: Tensor
    opened_histogram: Tensor
    histogram_overflow: Tensor
    total_splits: Tensor
    total_envelope_evals: Tensor
