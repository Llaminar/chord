# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 — GPU-Native Adaptive Query-Dependent Dyadic Retrieval & Same-Config Benchmark.

Clean, standalone implementation of Chord v8.0 Module #41 (`Chord/AdaptiveDyadicRetrievalV80.lean`,
`namespace Chord.V80.AdaptiveRetrieval`, frozen SHA-256
`d1920c73aae7c973fe3df4fc07f36a8c9caf4a70f5a898e730ad3975375fe283`) addressing Technical Review
Gap #2 (`Chord_v7.3_Review_2026-12-19.md` §2 & §10.2):

  - **True `O(T)` Bottom-Up KV-Head Exact-Envelope Dyadic Tree (`H_kv`, NEVER expanded to `H_q`):**
    Level 0 scans `T` once; every parent level `j >= 1` merges strictly from level `j - 1` nodes
    (`O(T / (P * 2^j))` per level -> true `O(T)` total construction work and `<= 2*(T//P)` slots!).
    Stores post-RoPE AABB `(lo, hi)`, FP32/FP64 `(mean_k, mean_v)`, conservative nested Euclidean
    ball radius `rad` (`mergeNested`), and optional 2D rotary-pair circular norm maxima `pair_rho`
    (`pairBound_sound`), with explicit absolute block starts (`node_start`) and strict KV/doc/config
    compatibility validation (`B08`).
  - **Conservative Directed-Rounding Envelopes & Post-Max-Shift Multiplicative Counts:**
    Adds Higham inner-product / outward norm rounding envelopes (`B02`, `B03`) so tied or
    cancelling keys NEVER trigger false strict argmax certification or false pruning; applies cell
    multiplicity `|u|` multiplicatively AFTER max subtraction (`|u| * exp(s - m_max)`, `B06`) so
    multiplicity never vanishes at extreme finite scales; validates ALL visible K/V/outputs (`B05`);
    and never fabricates certified success when `compute_certificates=False` (`B04`).
  - **Query-Dependent Branch-and-Bound Prefill (`O(T log T + T * B_open)`) & True Incremental Decode
    (`O(log T + B_open)` across ALL compressed arms + Multi-Document Run Reset):**
    Geometric frontier quotas `w_0 = B_open`, `w_j = b + (B_open - 1) // 2^j` (`j >= 1`, `0` if
    `B_open == 0`), stable lexicographic selection (`O(C_f log C_f)` via two static-shape stable
    sorts), exact V73 deduplicated-winner + earliest-position K9 promotion parity (`B24`), true
    incremental carry-chain decode for adaptive, fixed K1/K9, and beam K9 arms (`B09`, `B10`), and
    exact fail-closed `0..B_open` opening histogram (`B12`).
  - **100% GPU Numerical Compute (`#666` Hard Rule):**
    Zero host syncs, zero `aten::lift_fresh`, zero `nonzero`, zero boolean-mask indexing, zero
    `[B, H, T, T]` dense materialization, and zero `[B, T, N_p]` visibility masks across ALL 4
    dtypes (`FP32`, `BF16`, `FP16`, `FP64`).
  - **Live 128K HF Shootout (`Qwen3.5` LM/VLM + `Qwen2.5`) with V73 Provenance & Token-Exact Probes:**
    Uses `logits_to_keep=1` (`B21`, eliminating 60.63 GiB logits OOM), `attn_implementation="sdpa"`,
    accurate `num_attention_heads` & `rope_parameters` (`B17`, `B18`), transactional patching (`B20`),
    `attention_mask` + HF cache sync (`B19`), token-exact symmetric-decoy probes (`B22`), strict
    delimiter complete-answer & token-ID first-token scoring (`B23`), strict RFC-8259 JSON with
    `eval_suite_v73.build_provenance_metadata` (`B15`, `B16`), and fair GPU timing (`B25`).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import platform
import random
import sys
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace as _dc_replace
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


V70_DIR = os.path.dirname(os.path.abspath(__file__))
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


# ============================================================================
# SECTION 1: Configuration, Exact Layout & Canonical Policy Hashing
# ============================================================================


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
        raise ValueError(
            f"seqlen={t_len} requires {n_levels} dyadic levels > cfg.max_levels={cfg.max_levels}"
        )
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
        raise ValueError(f"Expected 1D nonempty integer histogram, got {type(hist).__name__} shape={getattr(hist, 'shape', None)}")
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


# ============================================================================
# SECTION 2: Pure-Device Numerics, Conservative Rounding Envelopes & Doc Runs
# ============================================================================


def _rounding_consts(work_dt: torch.dtype, d_k: int) -> tuple[float, float, float]:
    """Return `(c_dot, c_norm_mul, tiny_pad)` conservative outward rounding constants for `work_dt` (`B02`/`B03`)."""
    fi = torch.finfo(work_dt)
    eps = float(fi.eps)
    tiny = float(fi.tiny)
    # Higham dot-product gamma_n <= 2*(d_k + 4)*eps (valid for all d_k <= 65536 in FP32/FP64)
    c_dot = 4.0 * float(d_k + 4) * eps
    c_norm_mul = 1.0 + 8.0 * float(d_k + 4) * eps
    tiny_pad = 16.0 * tiny
    return c_dot, c_norm_mul, tiny_pad


def _validate_qkv_shapes(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    doc_ids: Tensor | None,
    cfg: AdaptiveDyadicConfigV80 | None = None,
) -> tuple[int, int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D [B, T, H, D] tensors for q, k, v; got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if not (q.is_floating_point() and k.is_floating_point() and v.is_floating_point()):
        raise ValueError(f"q, k, v must be floating-point tensors, got {q.dtype}, {k.dtype}, {v.dtype}")
    bsz, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    if int(k.size(0)) != bsz or int(v.size(0)) != bsz:
        raise ValueError("Batch size mismatch across q, k, v")
    if int(k.size(1)) != t_len or int(v.size(1)) != t_len:
        raise ValueError("Sequence length mismatch across q, k, v")
    h_kv = int(k.size(2))
    if int(v.size(2)) != h_kv:
        raise ValueError(f"k and v must share H_kv, got {h_kv} vs {int(v.size(2))}")
    if h_kv <= 0 or h_q <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"H_q ({h_q}) must be a positive multiple of H_kv ({h_kv})")
    if int(k.size(3)) != d_k:
        raise ValueError(f"Head dim mismatch between q ({d_k}) and k ({int(k.size(3))})")
    d_v = int(v.size(3))
    if d_k <= 0 or d_v <= 0:
        raise ValueError(f"Head dims must be > 0, got d_k={d_k}, d_v={d_v}")
    if q.device != k.device or q.device != v.device:
        raise ValueError(f"Device mismatch across q ({q.device}), k ({k.device}), v ({v.device})")
    if cfg is not None and cfg.envelope_mode == "box_ball_pair" and cfg.rotary_dim > 0:
        rot_eff = min(cfg.rotary_dim, d_k)
        if rot_eff % 2 != 0:
            raise ValueError(
                f"Effective rotary_dim=min(cfg.rotary_dim={cfg.rotary_dim}, d_k={d_k})={rot_eff} must be even for box_ball_pair!"
            )
    if doc_ids is not None:
        if doc_ids.ndim != 2 or tuple(doc_ids.shape) != (bsz, t_len):
            raise ValueError(f"doc_ids must have shape ({bsz}, {t_len}), got {tuple(doc_ids.shape)}")
        if doc_ids.device != q.device:
            raise ValueError(f"doc_ids device {doc_ids.device} != q device {q.device}")
        if doc_ids.dtype not in (torch.int32, torch.int64, torch.int16, torch.int8, torch.uint8):
            raise ValueError(f"doc_ids must be an integer tensor (not bool/float), got {doc_ids.dtype}")
    return bsz, t_len, h_q, h_kv, d_k, d_v


_DOC_RUN_PROVENANCE: dict[int, tuple[weakref.ref[Tensor], tuple[Any, ...]]] = {}


def _record_doc_run_provenance(seg_start: Tensor, payload: tuple[Any, ...]) -> None:
    """Register host-sync-free provenance for `seg_start` keyed by `id()` with automatic weakref cleanup (`R3-07`)."""
    tid = id(seg_start)

    def _cleanup(_ref: Any, key: int = tid) -> None:
        entry = _DOC_RUN_PROVENANCE.get(key)
        if entry is not None and entry[0] is _ref:
            _DOC_RUN_PROVENANCE.pop(key, None)

    _DOC_RUN_PROVENANCE[tid] = (weakref.ref(seg_start, _cleanup), payload)


def _lookup_doc_run_provenance(seg_start: Tensor) -> tuple[Any, ...] | None:
    """Look up live provenance for `seg_start` by exact object identity with ZERO tensor ops (`R3-07`)."""
    entry = _DOC_RUN_PROVENANCE.get(id(seg_start))
    if entry is None:
        return None
    ref_obj, payload = entry
    if ref_obj() is not seg_start:
        return None
    return payload


def _tensor_sig(t: Tensor) -> tuple[int, tuple[int, ...], tuple[int, ...], int, int, bool, str, str]:
    """Host-sync-free tensor provenance signature `(ptr, shape, stride, offset, _version, is_inf, dev, dtype)` (`R3-02`, `R3-07`)."""
    ver, is_inf = _tensor_version_safe(t)
    ptr = 0 if _is_fake_mode_active() else int(t.data_ptr())
    return (ptr, tuple(t.shape), tuple(t.stride()), int(t.storage_offset()), ver, is_inf, str(t.device), str(t.dtype))


def _tensor_matches_sig(
    t: Tensor,
    saved_sig: tuple[int, tuple[int, ...], tuple[int, ...], int, int, bool, str, str],
    saved_ref: weakref.ref[Tensor] | None,
) -> bool:
    """Verify `t` matches `saved_sig` with live-object liveness guard and ZERO CUDA host syncs (`R3-07`)."""
    if _tensor_sig(t) != saved_sig:
        return False
    orig = saved_ref() if saved_ref is not None else None
    if orig is None:
        return False
    if orig is t:
        return True
    if _is_fake_mode_active():
        return False
    return _tensor_sig(orig) == saved_sig


def compute_doc_runs_device_v80(
    bsz: int,
    t_len: int,
    device: torch.device,
    doc_ids: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Pure-device `O(T)` contiguous document run boundaries `(seg_start, seg_end)` (`#666` pure)."""
    if t_len == 0:
        empty = torch.empty((bsz, 0), device=device, dtype=torch.int64)
        empty_e = torch.empty((bsz, 0), device=device, dtype=torch.int64)
        ss_sig = _tensor_sig(empty)
        se_sig = _tensor_sig(empty_e)
        if doc_ids is None:
            _record_doc_run_provenance(empty, ("single_doc", bsz, 0, ss_sig, weakref.ref(empty_e), se_sig))
        else:
            _record_doc_run_provenance(empty, ("doc_ids", _tensor_sig(doc_ids), weakref.ref(doc_ids), ss_sig, weakref.ref(empty_e), se_sig))
        return empty, empty_e
    if doc_ids is None:
        seg_start = torch.zeros((bsz, t_len), device=device, dtype=torch.int64)
        seg_end = torch.full((bsz, t_len), t_len, device=device, dtype=torch.int64)
        _record_doc_run_provenance(
            seg_start,
            (
                "single_doc",
                bsz,
                t_len,
                _tensor_sig(seg_start),
                weakref.ref(seg_end),
                _tensor_sig(seg_end),
            ),
        )
        return seg_start, seg_end

    pos = torch.arange(t_len, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, t_len)
    if t_len == 1:
        seg_start = torch.zeros((bsz, 1), device=device, dtype=torch.int64)
        seg_end = torch.ones((bsz, 1), device=device, dtype=torch.int64)
        _record_doc_run_provenance(
            seg_start,
            (
                "doc_ids",
                _tensor_sig(doc_ids),
                weakref.ref(doc_ids),
                _tensor_sig(seg_start),
                weakref.ref(seg_end),
                _tensor_sig(seg_end),
            ),
        )
        return seg_start, seg_end

    is_start = torch.ones((bsz, t_len), device=device, dtype=torch.bool)
    is_start[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    start_vals = torch.where(is_start, pos, torch.zeros_like(pos))
    seg_start = torch.cummax(start_vals, dim=1).values

    is_end = torch.ones((bsz, t_len), device=device, dtype=torch.bool)
    is_end[:, :-1] = doc_ids[:, :-1] != doc_ids[:, 1:]
    end_vals = torch.where(is_end, pos + 1, torch.full_like(pos, t_len))
    seg_end = torch.cummin(end_vals.flip(1), dim=1).values.flip(1)
    _record_doc_run_provenance(
        seg_start,
        (
            "doc_ids",
            _tensor_sig(doc_ids),
            weakref.ref(doc_ids),
            _tensor_sig(seg_start),
            weakref.ref(seg_end),
            _tensor_sig(seg_end),
        ),
    )
    return seg_start, seg_end


def _no_autocast_ctx(device: torch.device) -> Any:
    """Disable AMP autocast inside exact dot-product, norm, and envelope certification kernels (`R2-02`)."""
    dev_t = device.type if device.type in ("cuda", "cpu", "xpu", "mps") else "cpu"
    return torch.amp.autocast(device_type=dev_t, enabled=False)


def _tensor_version_safe(t: Tensor) -> tuple[int, bool]:
    """Read tensor `_version` safely, handling PyTorch inference-mode tensors without raising (`R2-08`)."""
    is_inf = bool(t.is_inference())
    return (-1 if is_inf else int(t._version)), is_inf


def _validate_layout_coverage_v80(layout: AdaptiveTreeLayoutV80, t_len: int, cfg: AdaptiveDyadicConfigV80) -> None:
    """Reject incompatible, under-sized, or overlapping layouts (`R2-01`, `R3-01`)."""
    expected = compute_adaptive_tree_layout_v80(t_len, cfg)
    if layout.seqlen < t_len:
        raise ValueError(f"Incompatible layout seqlen={layout.seqlen} < t_len={t_len} (`R2-01`)")
    if layout.n_levels < expected.n_levels:
        raise ValueError(
            f"Incompatible layout n_levels={layout.n_levels} < required {expected.n_levels} for t_len={t_len} (`R2-01`)"
        )
    if layout.total_slots < expected.total_slots:
        raise ValueError(
            f"Incompatible layout total_slots={layout.total_slots} < required {expected.total_slots} (`R2-01`)"
        )
    if (
        len(layout.level_widths) != layout.n_levels
        or len(layout.level_caps) != layout.n_levels
        or len(layout.level_offsets) != layout.n_levels
        or len(layout.level_quotas) != layout.n_levels
    ):
        raise ValueError("Malformed layout tuple lengths (`R2-01`)")
    # Validate EVERY level's canonical width, non-negative cap, contiguous non-overlapping offset,
    # and exact containment within `[0, layout.total_slots)` (`R3-01`)!
    running_off = 0
    for lvl in range(layout.n_levels):
        w_lvl = layout.level_widths[lvl]
        c_lvl = layout.level_caps[lvl]
        o_lvl = layout.level_offsets[lvl]
        q_lvl = layout.level_quotas[lvl]
        exp_w = cfg.page_size << lvl
        if w_lvl != exp_w:
            raise ValueError(f"Incompatible layout level_widths[{lvl}]={w_lvl} != {exp_w} (`R3-01`)")
        if c_lvl < 0:
            raise ValueError(f"Negative layout level_caps[{lvl}]={c_lvl} (`R3-01`)")
        if o_lvl != running_off:
            raise ValueError(
                f"Overlapping/non-canonical layout level_offsets[{lvl}]={o_lvl} != expected {running_off} (`R3-01`)"
            )
        if o_lvl + c_lvl > layout.total_slots:
            raise ValueError(
                f"Layout level {lvl} interval [{o_lvl}, {o_lvl + c_lvl}) exceeds total_slots={layout.total_slots} (`R3-01`)"
            )
        if lvl < expected.n_levels:
            if c_lvl < expected.level_caps[lvl]:
                raise ValueError(
                    f"Incompatible layout level_caps[{lvl}]={c_lvl} < required {expected.level_caps[lvl]} (`R2-01`)"
                )
            if q_lvl != expected.level_quotas[lvl]:
                raise ValueError(f"Incompatible layout level_quotas[{lvl}] (`R2-01`)")
        elif q_lvl < 0:
            raise ValueError(f"Negative layout level_quotas[{lvl}]={q_lvl} (`R3-01`)")
        running_off += c_lvl
    if running_off != layout.total_slots:
        raise ValueError(
            f"Layout total_slots={layout.total_slots} != sum(level_caps)={running_off} (`R3-01`)"
        )


def _safe_l2_norm_ub(x: Tensor, dim: int = -1) -> Tensor:
    """Overflow/underflow-safe conservative UPPER BOUND on Euclidean norm `||x||_2` (`B02`, `R2-02`)."""
    with _no_autocast_ctx(x.device):
        xf = x.to(dtype=torch.float32) if x.dtype not in (torch.float32, torch.float64) else x
        d_dim = int(xf.size(dim))
        _, c_mul, tiny_pad = _rounding_consts(xf.dtype, max(1, d_dim))
        x_abs = xf.abs()
        m = x_abs.amax(dim=dim, keepdim=True)
        m_pos = (m > 0.0) & torch.isfinite(m)
        m_safe = torch.where(m_pos, m, torch.ones_like(m))
        scaled = torch.where(m_pos, xf / m_safe, torch.zeros_like(xf))
        nrm = m.squeeze(dim) * torch.sqrt((scaled * scaled).sum(dim=dim))
        # Outward rounding factor guarantees `nrm_ub >= exact ||x||_2`!
        nrm_ub = nrm * c_mul + tiny_pad
        all_fin = torch.isfinite(xf).all(dim=dim)
        inf_val = torch.full_like(nrm_ub, float("inf"))
        return torch.where(all_fin, torch.where(m.squeeze(dim) > 0.0, nrm_ub, torch.zeros_like(nrm_ub)), inf_val)


def _rotary_pair_norms_ub(x: Tensor, rotary_dim: int, rope_layout: str) -> Tensor:
    """Conservative UPPER BOUND on 2D rotary-pair Euclidean norms `[..., rotary_dim // 2]` (`B02`, `R2-02`)."""
    with _no_autocast_ctx(x.device):
        half = rotary_dim // 2
        xr = x[..., :rotary_dim]
        if xr.dtype not in (torch.float32, torch.float64):
            xr = xr.to(dtype=torch.float32)
        _, c_mul, tiny_pad = _rounding_consts(xr.dtype, 2)
        if rope_layout == "split_half":
            x0 = xr[..., :half]
            x1 = xr[..., half:rotary_dim]
        else:
            x0 = xr[..., 0:rotary_dim:2]
            x1 = xr[..., 1:rotary_dim:2]
        m = torch.maximum(x0.abs(), x1.abs())
        m_pos = (m > 0.0) & torch.isfinite(m)
        m_safe = torch.where(m_pos, m, torch.ones_like(m))
        s0 = torch.where(m_pos, x0 / m_safe, torch.zeros_like(x0))
        s1 = torch.where(m_pos, x1 / m_safe, torch.zeros_like(x1))
        nrm = m * torch.sqrt(s0 * s0 + s1 * s1)
        nrm_ub = nrm * c_mul + tiny_pad
        fin = torch.isfinite(x0) & torch.isfinite(x1)
        return torch.where(fin, torch.where(m > 0.0, nrm_ub, torch.zeros_like(nrm_ub)), torch.full_like(nrm_ub, float("inf")))


def _build_default_dir_bank_device(
    h_kv: int,
    d_k: int,
    cfg: AdaptiveDyadicConfigV80,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Deterministic unit-norm directional bank `[H_kv, K_dir, D]` for fixed K9 / beam K9 arms (`#666` pure)."""
    k_dir = cfg.num_dir_inv + cfg.num_dir_full
    if k_dir == 0:
        return torch.empty((h_kv, 0, d_k), device=device, dtype=dtype)
    work_dt = torch.float64 if dtype == torch.float64 else torch.float32
    d_ar = torch.arange(d_k, device=device, dtype=work_dt)
    h_ar = torch.arange(h_kv, device=device, dtype=work_dt).view(h_kv, 1, 1)
    k_ar = torch.arange(k_dir, device=device, dtype=work_dt).view(1, k_dir, 1)
    phase = (k_ar + 1.0) * 1.618033988749895 + (h_ar + 1.0) * 0.7320508075688772
    raw = torch.cos(phase * (d_ar.view(1, 1, d_k) + 1.0) + 0.5 * k_ar)
    if cfg.num_dir_inv > 0 and cfg.rotary_dim > 0 and cfg.rotary_dim < d_k:
        inv_mask = (torch.arange(k_dir, device=device) < cfg.num_dir_inv).view(1, k_dir, 1)
        rot_mask = (torch.arange(d_k, device=device) < cfg.rotary_dim).view(1, 1, d_k)
        raw = torch.where(inv_mask & rot_mask, torch.zeros_like(raw), raw)
    nrm = _safe_l2_norm_ub(raw, dim=-1).unsqueeze(-1).clamp_min(1e-12)
    return (raw / nrm).to(dtype=dtype)


# ============================================================================
# SECTION 3: True O(T) Bottom-Up KV-Head Exact-Envelope Tree Builder (`B08`, `B11`)
# ============================================================================


@dataclass
class AdaptiveEnvelopeTreeV80:
    """True `O(T)` KV-head exact-envelope binary dyadic tree with strict compatibility binding (`B08`, `R2-01`)."""

    layout: AdaptiveTreeLayoutV80
    cfg: AdaptiveDyadicConfigV80
    node_lo: Tensor
    node_hi: Tensor
    node_mean_k: Tensor
    node_mean_v: Tensor
    node_rad: Tensor
    node_pair_rho: Tensor | None
    node_fin: Tensor
    node_count: Tensor
    node_start: Tensor
    node_valid: Tensor
    node_left_child: Tensor
    node_right_child: Tensor
    # Provenance & compatibility binding (`B08`, `R2-01`, `R2-06`, `R2-08`)
    built_seqlen: int
    built_bsz: int
    built_h_kv: int
    built_d_k: int
    built_d_v: int
    built_dtype: torch.dtype
    built_device: torch.device
    k_sig: tuple[int, tuple[int, ...], tuple[int, ...], int, int, bool, str, str]
    k_ref: weakref.ref[Tensor]
    v_sig: tuple[int, tuple[int, ...], tuple[int, ...], int, int, bool, str, str]
    v_ref: weakref.ref[Tensor]
    doc_prov: tuple[Any, ...]
    seg_is_inference: bool
    key_valid_sig: tuple[int, tuple[int, ...], tuple[int, ...], int, int, bool, str, str] | None
    key_valid_ref: weakref.ref[Tensor] | None
    policy_hash_str: str


def _validate_external_tree_v80(
    tree: AdaptiveEnvelopeTreeV80,
    k: Tensor,
    v: Tensor,
    seg_start: Tensor,
    seg_end: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    *,
    doc_ids: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    trust_internal_tree: bool = False,
) -> None:
    """Strict fail-closed, ZERO-host-sync compatibility validation for external `tree` (`B08`, `R2-01`, `R3-01`, `R3-02`, `R3-07`, `R4-01`, `R4-02`)."""
    bsz, t_len, h_kv, d_k = int(k.size(0)), int(k.size(1)), int(k.size(2)), int(k.size(3))
    d_v = int(v.size(3))
    if tree.policy_hash_str != cfg.policy_hash():
        raise ValueError(
            f"Incompatible external tree policy_hash ({tree.policy_hash_str[:12]} != {cfg.policy_hash()[:12]})"
        )
    _validate_layout_coverage_v80(tree.layout, t_len, cfg)
    m_cap = tree.layout.total_slots
    rot_eff = min(cfg.rotary_dim, d_k)
    use_pair = (cfg.envelope_mode == "box_ball_pair") and (rot_eff >= 2)
    if (
        tuple(tree.node_lo.shape) != (bsz, h_kv, m_cap, d_k)
        or tuple(tree.node_hi.shape) != (bsz, h_kv, m_cap, d_k)
        or tuple(tree.node_mean_k.shape) != (bsz, h_kv, m_cap, d_k)
        or tuple(tree.node_mean_v.shape) != (bsz, h_kv, m_cap, d_v)
        or tuple(tree.node_rad.shape) != (bsz, h_kv, m_cap)
        or tuple(tree.node_fin.shape) != (bsz, h_kv, m_cap)
        or tuple(tree.node_count.shape) != (bsz, m_cap)
        or tuple(tree.node_start.shape) != (bsz, m_cap)
        or tuple(tree.node_valid.shape) != (bsz, m_cap)
        or tuple(tree.node_left_child.shape) != (bsz, m_cap)
        or tuple(tree.node_right_child.shape) != (bsz, m_cap)
    ):
        raise ValueError(f"External tree storage shapes do not match layout.total_slots={m_cap} (`R3-01`, `R4-01`)")
    if use_pair:
        exp_pair_shape = (bsz, h_kv, m_cap, rot_eff // 2)
        if tree.node_pair_rho is None or tuple(tree.node_pair_rho.shape) != exp_pair_shape:
            got_ps = None if tree.node_pair_rho is None else tuple(tree.node_pair_rho.shape)
            raise ValueError(
                f"External tree node_pair_rho shape {got_ps} != expected {exp_pair_shape} (`R4-01`)"
            )
    elif tree.node_pair_rho is not None:
        exp_pair_shape = (bsz, h_kv, m_cap, rot_eff // 2)
        if tuple(tree.node_pair_rho.shape) != exp_pair_shape:
            raise ValueError(
                f"External tree node_pair_rho shape {tuple(tree.node_pair_rho.shape)} != expected {exp_pair_shape} (`R4-01`)"
            )
    if (tree.built_bsz, tree.built_seqlen, tree.built_h_kv, tree.built_d_k, tree.built_d_v) != (
        bsz,
        t_len,
        h_kv,
        d_k,
        d_v,
    ):
        raise ValueError(
            f"Incompatible external tree shape ({tree.built_bsz},{tree.built_seqlen},{tree.built_h_kv},"
            f"{tree.built_d_k},{tree.built_d_v}) != ({bsz},{t_len},{h_kv},{d_k},{d_v})"
        )
    if tree.built_dtype != k.dtype or tree.built_device != k.device:
        raise ValueError(
            f"Incompatible external tree dtype/device ({tree.built_dtype}/{tree.built_device}) != ({k.dtype}/{k.device})"
        )
    if trust_internal_tree:
        return

    # Public external-tree reuse: reject unversioned torch.inference_mode() tensors fail-closed (`R3-02`, `R4-02`)!
    if (
        k.is_inference()
        or v.is_inference()
        or tree.k_sig[5]
        or tree.v_sig[5]
        or tree.seg_is_inference
        or seg_start.is_inference()
        or seg_end.is_inference()
    ):
        raise ValueError(
            "Cannot safely validate freshness of caller-supplied external tree over torch.inference_mode() tensors "
            "(inference tensors lack _version tracking; omit `tree=` or build outside inference_mode) (`R3-02`, `R4-02`)"
        )
    if not _tensor_matches_sig(k, tree.k_sig, tree.k_ref):
        raise ValueError(
            "External tree stale/mismatched against K tensor (data_ptr, stride, storage_offset, or _version changed!)"
        )
    if not _tensor_matches_sig(v, tree.v_sig, tree.v_ref):
        raise ValueError(
            "External tree stale/mismatched against V tensor (data_ptr, stride, storage_offset, or _version changed!)"
        )

    # Host-sync-free document segmentation verification via provenance signatures (`R3-07`: ZERO `torch.equal`!)
    if doc_ids is None:
        if tree.doc_prov[0] != "single_doc" or tree.doc_prov[1] != bsz or tree.doc_prov[2] != t_len:
            raise ValueError("External tree document segmentation (doc_ids) does not match single-document call (`R3-07`)!")
    else:
        if doc_ids.is_inference():
            raise ValueError("Cannot safely validate external tree with inference_mode doc_ids (`R3-02`, `R3-07`)!")
        if (
            tree.doc_prov[0] != "doc_ids"
            or tree.doc_prov[3] is None
            or tree.doc_prov[3][5]
            or not _tensor_matches_sig(doc_ids, tree.doc_prov[3], tree.doc_prov[4])
        ):
            raise ValueError("External tree document segmentation (doc_ids) does not match current call (`R3-07`)!")

    # Host-sync-free key_valid_mask verification (`R3-07`: ZERO `torch.equal`!)
    if (tree.key_valid_sig is None) != (key_valid_mask is None):
        raise ValueError("External tree key_valid_mask presence does not match current call!")
    if key_valid_mask is not None and tree.key_valid_sig is not None:
        if key_valid_mask.is_inference() or tree.key_valid_sig[5]:
            raise ValueError("Cannot safely validate external tree with inference_mode key_valid_mask (`R3-02`, `R3-07`)!")
        if not _tensor_matches_sig(key_valid_mask, tree.key_valid_sig, tree.key_valid_ref):
            raise ValueError("External tree key_valid_mask does not match current call (`R3-07`)!")


def build_adaptive_envelope_tree_v80(
    k: Tensor,
    v: Tensor,
    seg_start: Tensor,
    seg_end: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    layout: AdaptiveTreeLayoutV80 | None = None,
    *,
    key_valid_mask: Tensor | None = None,
) -> AdaptiveEnvelopeTreeV80:
    """True `O(T)` bottom-up KV-head exact-envelope binary dyadic tree builder (`B11`, `R2-01`, `R2-02`, `R2-06`).

    Level 0 scans `T` once (`cap0 = min(layout.level_caps[0], T // P)`).
    Every parent level `lvl >= 1` inspects ONLY level `lvl - 1`'s `2 * cap_lvl` child slots (ZERO
    full-sequence scans at levels `>= 1` -> strict geometric sum `<= 2*(T//P)` = `O(T)` total work!).
    """
    bsz, t_len, h_kv, d_k = int(k.size(0)), int(k.size(1)), int(k.size(2)), int(k.size(3))
    d_v = int(v.size(3))
    dev = k.device
    orig_dt = k.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    _, c_norm_mul, tiny_pad = _rounding_consts(work_dt, d_k)
    if layout is not None:
        _validate_layout_coverage_v80(layout, t_len, cfg)
        lay = layout
    else:
        lay = compute_adaptive_tree_layout_v80(t_len, cfg)
    m_cap = lay.total_slots
    rot_eff = min(cfg.rotary_dim, d_k)
    use_pair = (cfg.envelope_mode == "box_ball_pair") and (rot_eff >= 2)
    if use_pair and rot_eff % 2 != 0:
        raise ValueError(f"Effective rotary_dim={rot_eff} must be even for box_ball_pair")
    if key_valid_mask is not None:
        if tuple(key_valid_mask.shape) != (bsz, t_len) or key_valid_mask.dtype != torch.bool or key_valid_mask.device != dev:
            raise ValueError(f"key_valid_mask must be bool tensor ({bsz}, {t_len}) on {dev}")

    with _no_autocast_ctx(dev):
        node_lo = torch.zeros((bsz, h_kv, m_cap, d_k), device=dev, dtype=orig_dt)
        node_hi = torch.zeros((bsz, h_kv, m_cap, d_k), device=dev, dtype=orig_dt)
        node_mean_k = torch.zeros((bsz, h_kv, m_cap, d_k), device=dev, dtype=work_dt)
        node_mean_v = torch.zeros((bsz, h_kv, m_cap, d_v), device=dev, dtype=work_dt)
        node_rad = torch.zeros((bsz, h_kv, m_cap), device=dev, dtype=work_dt)
        node_pair_rho = (
            torch.zeros((bsz, h_kv, m_cap, rot_eff // 2), device=dev, dtype=work_dt) if use_pair else None
        )
        node_fin = torch.ones((bsz, h_kv, m_cap), device=dev, dtype=torch.bool)
        node_count = torch.zeros((bsz, m_cap), device=dev, dtype=work_dt)
        node_start = torch.zeros((bsz, m_cap), device=dev, dtype=torch.int64)
        node_valid = torch.zeros((bsz, m_cap), device=dev, dtype=torch.bool)
        node_left = torch.zeros((bsz, m_cap), device=dev, dtype=torch.int64)
        node_right = torch.zeros((bsz, m_cap), device=dev, dtype=torch.int64)

        k_sig = _tensor_sig(k)
        v_sig = _tensor_sig(v)
        k_ref = weakref.ref(k)
        v_ref = weakref.ref(v)
        kv_sig = None if key_valid_mask is None else _tensor_sig(key_valid_mask)
        kv_ref = None if key_valid_mask is None else weakref.ref(key_valid_mask)

        seg_is_inf = bool(seg_start.is_inference() or seg_end.is_inference())
        prov_raw = None if seg_is_inf else _lookup_doc_run_provenance(seg_start)
        if seg_is_inf:
            doc_prov: tuple[Any, ...] = ("inference_segs", bsz, t_len, None, None)
        elif (
            prov_raw is not None
            and prov_raw[0] == "single_doc"
            and prov_raw[1] == bsz
            and prov_raw[2] == t_len
            and _tensor_sig(seg_start) == prov_raw[3]
            and _tensor_matches_sig(seg_end, prov_raw[5], prov_raw[4])
        ):
            doc_prov = ("single_doc", bsz, t_len, None, None)
        elif (
            prov_raw is not None
            and prov_raw[0] == "doc_ids"
            and _tensor_sig(seg_start) == prov_raw[3]
            and _tensor_matches_sig(seg_end, prov_raw[5], prov_raw[4])
        ):
            doc_prov = ("doc_ids", bsz, t_len, prov_raw[1], prov_raw[2])
        else:
            doc_prov = ("custom_segs", bsz, t_len, _tensor_sig(seg_start), _tensor_sig(seg_end))

        if lay.n_levels == 0 or m_cap == 0 or t_len == 0:
            return AdaptiveEnvelopeTreeV80(
                layout=lay,
                cfg=cfg,
                node_lo=node_lo,
                node_hi=node_hi,
                node_mean_k=node_mean_k,
                node_mean_v=node_mean_v,
                node_rad=node_rad,
                node_pair_rho=node_pair_rho,
                node_fin=node_fin,
                node_count=node_count,
                node_start=node_start,
                node_valid=node_valid,
                node_left_child=node_left,
                node_right_child=node_right,
                built_seqlen=t_len,
                built_bsz=bsz,
                built_h_kv=h_kv,
                built_d_k=d_k,
                built_d_v=d_v,
                built_dtype=orig_dt,
                built_device=dev,
                k_sig=k_sig,
                k_ref=k_ref,
                v_sig=v_sig,
                v_ref=v_ref,
                doc_prov=doc_prov,
                seg_is_inference=seg_is_inf,
                key_valid_sig=kv_sig,
                key_valid_ref=kv_ref,
                policy_hash_str=cfg.policy_hash(),
            )

        k_bhtd = k.transpose(1, 2).contiguous()
        v_bhtd = v.transpose(1, 2).contiguous()
        p_sz = cfg.page_size
        s_tok = cfg.sink_tokens

        # LEVEL 0 ONLY: single O(T) scan over tokens to populate leaf pages
        cap0 = min(lay.level_caps[0], t_len // p_sz)
        if cap0 > 0:
            t_trim = cap0 * p_sz
            pos0 = torch.arange(t_trim, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, t_trim)
            rel0 = pos0 - (seg_start[:, :t_trim] + s_tok)
            is_leaf_start = (rel0 >= 0) & ((rel0 % p_sz) == 0) & ((pos0 + p_sz) <= seg_end[:, :t_trim])

            ls_trim = is_leaf_start.view(bsz, cap0, p_sz)
            pos_trim = pos0.view(bsz, cap0, p_sz)
            has_leaf = ls_trim.any(dim=-1)
            leaf_start_idx = torch.where(ls_trim, pos_trim, torch.full_like(pos_trim, t_len)).amin(dim=-1)
            leaf_start_safe = leaf_start_idx.clamp(min=0, max=max(0, t_len - p_sz))

            p_ar = torch.arange(p_sz, device=dev, dtype=torch.int64).view(1, 1, p_sz)
            tok_idx = (leaf_start_safe.unsqueeze(-1) + p_ar).clamp(max=max(0, t_len - 1))
            tok_flat = tok_idx.reshape(bsz, 1, cap0 * p_sz, 1)

            k_leaf = k_bhtd.gather(2, tok_flat.expand(bsz, h_kv, cap0 * p_sz, d_k)).view(bsz, h_kv, cap0, p_sz, d_k)
            v_leaf = v_bhtd.gather(2, tok_flat.expand(bsz, h_kv, cap0 * p_sz, d_v)).view(bsz, h_kv, cap0, p_sz, d_v)

            if key_valid_mask is None:
                k_leaf_fin = torch.isfinite(k_leaf).all(dim=-1).all(dim=-1)
                k_leaf_safe = torch.where(torch.isfinite(k_leaf), k_leaf, torch.zeros_like(k_leaf))
                v_leaf_w = v_leaf.to(dtype=work_dt)
                k_leaf_w = k_leaf_safe.to(dtype=work_dt)
                cnt0 = torch.where(has_leaf, torch.full((bsz, cap0), float(p_sz), device=dev, dtype=work_dt), torch.zeros((bsz, cap0), device=dev, dtype=work_dt))
                lo0 = k_leaf_safe.amin(dim=3)
                hi0 = k_leaf_safe.amax(dim=3)
                mk0 = k_leaf_w.mean(dim=3)
                mv0 = v_leaf_w.mean(dim=3)
                diff0 = k_leaf_w - mk0.unsqueeze(3)
                rad0 = _safe_l2_norm_ub(diff0, dim=-1).amax(dim=3).to(dtype=work_dt)
                rad0 = torch.where(k_leaf_fin, rad0, torch.full_like(rad0, float("inf")))
                rho0_raw = _rotary_pair_norms_ub(k_leaf_w, rot_eff, cfg.rope_layout).amax(dim=3).to(dtype=work_dt) if use_pair else None
            else:
                kv_leaf = key_valid_mask.gather(1, tok_idx.reshape(bsz, cap0 * p_sz)).view(bsz, 1, cap0, p_sz)
                kv_d = kv_leaf.unsqueeze(-1)
                cnt0 = torch.where(has_leaf, kv_leaf.squeeze(1).to(dtype=work_dt).sum(dim=-1), torch.zeros((bsz, cap0), device=dev, dtype=work_dt))
                has_any_v = (cnt0 > 0.0).unsqueeze(1).unsqueeze(-1)
                k_leaf_fin = ((~kv_d) | torch.isfinite(k_leaf)).all(dim=-1).all(dim=-1)
                k_leaf_safe = torch.where(kv_d & torch.isfinite(k_leaf), k_leaf, torch.zeros_like(k_leaf))
                v_leaf_w = torch.where(kv_d, v_leaf.to(dtype=work_dt), torch.zeros_like(v_leaf, dtype=work_dt))
                k_leaf_w = k_leaf_safe.to(dtype=work_dt)
                pos_inf_k = torch.full_like(k_leaf_safe, float("inf"))
                neg_inf_k = torch.full_like(k_leaf_safe, float("-inf"))
                lo0 = torch.where(has_any_v, torch.where(kv_d, k_leaf_safe, pos_inf_k).amin(dim=3), torch.zeros((bsz, h_kv, cap0, d_k), device=dev, dtype=orig_dt))
                hi0 = torch.where(has_any_v, torch.where(kv_d, k_leaf_safe, neg_inf_k).amax(dim=3), torch.zeros((bsz, h_kv, cap0, d_k), device=dev, dtype=orig_dt))
                cnt0_safe = cnt0.unsqueeze(1).unsqueeze(-1).clamp_min(1.0)
                mk0 = k_leaf_w.sum(dim=3) / cnt0_safe
                mv0 = v_leaf_w.sum(dim=3) / cnt0_safe
                diff0 = torch.where(kv_d, k_leaf_w - mk0.unsqueeze(3), torch.zeros_like(k_leaf_w))
                rad0 = _safe_l2_norm_ub(diff0, dim=-1).amax(dim=3).to(dtype=work_dt)
                rad0 = torch.where(k_leaf_fin, rad0, torch.full_like(rad0, float("inf")))
                if use_pair:
                    pr0 = _rotary_pair_norms_ub(k_leaf_w, rot_eff, cfg.rope_layout).to(dtype=work_dt)
                    rho0_raw = torch.where(kv_d, pr0, torch.zeros_like(pr0)).amax(dim=3)
                else:
                    rho0_raw = None

            off0 = lay.level_offsets[0]
            sl0 = slice(off0, off0 + cap0)
            node_lo[:, :, sl0, :] = lo0
            node_hi[:, :, sl0, :] = hi0
            node_mean_k[:, :, sl0, :] = mk0
            node_mean_v[:, :, sl0, :] = mv0
            node_rad[:, :, sl0] = rad0
            node_fin[:, :, sl0] = k_leaf_fin
            node_count[:, sl0] = cnt0
            node_start[:, sl0] = leaf_start_safe
            node_valid[:, sl0] = has_leaf
            if use_pair and node_pair_rho is not None and rho0_raw is not None:
                rho0 = torch.where(k_leaf_fin.unsqueeze(-1), rho0_raw, torch.full_like(rho0_raw, float("inf")))
                node_pair_rho[:, :, sl0, :] = rho0

        # LEVELS >= 1: TRUE O(T / (P * 2^lvl)) bottom-up merge strictly from level `lvl - 1` nodes (`B11`)!
        for lvl in range(1, lay.n_levels):
            w = lay.level_widths[lvl]
            w_half = lay.level_widths[lvl - 1]
            cap = min(lay.level_caps[lvl], t_len // w)
            if cap == 0:
                continue
            off = lay.level_offsets[lvl]
            off_prev = lay.level_offsets[lvl - 1]
            cap_prev = lay.level_caps[lvl - 1]
            max_prev_slot = off_prev + max(0, cap_prev - 1)

            s_ar = torch.arange(cap, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, cap)
            c0 = (off_prev + 2 * s_ar).clamp(max=max_prev_slot)
            c1 = (off_prev + 2 * s_ar + 1).clamp(max=max_prev_slot)

            st0 = node_start.gather(1, c0)
            st1 = node_start.gather(1, c1)
            ss0 = seg_start.gather(1, st0.clamp(max=t_len - 1))
            se0 = seg_end.gather(1, st0.clamp(max=t_len - 1))
            ss1 = seg_start.gather(1, st1.clamp(max=t_len - 1))
            se1 = seg_end.gather(1, st1.clamp(max=t_len - 1))

            ok0 = node_valid.gather(1, c0) & (((st0 - (ss0 + s_tok)) % w) == 0) & ((st0 + w) <= se0)
            ok1 = node_valid.gather(1, c1) & (((st1 - (ss1 + s_tok)) % w) == 0) & ((st1 + w) <= se1)
            has_blk = ok0 | ok1
            l_slot = torch.where(ok0, c0, c1)
            blk_start_safe = torch.where(ok0, st0, st1)
            r_slot = (l_slot + 1).clamp(max=max_prev_slot)

            lv = node_valid.gather(1, l_slot) & (node_start.gather(1, l_slot) == blk_start_safe)
            rv = node_valid.gather(1, r_slot) & (node_start.gather(1, r_slot) == (blk_start_safe + w_half))
            par_valid = has_blk & lv & rv

            l_idx_d = l_slot.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, d_k)
            r_idx_d = r_slot.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, d_k)
            l_idx_dv = l_slot.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, d_v)
            r_idx_dv = r_slot.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, d_v)
            l_idx_1 = l_slot.unsqueeze(1).expand(bsz, h_kv, cap)
            r_idx_1 = r_slot.unsqueeze(1).expand(bsz, h_kv, cap)

            lo_l = node_lo.gather(2, l_idx_d)
            lo_r = node_lo.gather(2, r_idx_d)
            hi_l = node_hi.gather(2, l_idx_d)
            hi_r = node_hi.gather(2, r_idx_d)
            mk_l = node_mean_k.gather(2, l_idx_d)
            mk_r = node_mean_k.gather(2, r_idx_d)
            mv_l = node_mean_v.gather(2, l_idx_dv)
            mv_r = node_mean_v.gather(2, r_idx_dv)
            rad_l = node_rad.gather(2, l_idx_1)
            rad_r = node_rad.gather(2, r_idx_1)
            cnt_l = node_count.gather(1, l_slot)
            cnt_r = node_count.gather(1, r_slot)
            cnt_p = torch.where(par_valid, cnt_l + cnt_r, torch.zeros_like(cnt_l))
            has_l = (cnt_l > 0.0).unsqueeze(1)
            has_r = (cnt_r > 0.0).unsqueeze(1)
            fin_p = ((~has_l) | node_fin.gather(2, l_idx_1)) & ((~has_r) | node_fin.gather(2, r_idx_1))

            cnt_p_safe = (cnt_l + cnt_r).unsqueeze(1).unsqueeze(-1).clamp_min(1.0)
            wl = cnt_l.unsqueeze(1).unsqueeze(-1) / cnt_p_safe
            wr = cnt_r.unsqueeze(1).unsqueeze(-1) / cnt_p_safe
            mk_p = wl * mk_l + wr * mk_r
            mv_p = wl * mv_l + wr * mv_r
            shift_l = _safe_l2_norm_ub(mk_l - mk_p, dim=-1).to(dtype=work_dt)
            shift_r = _safe_l2_norm_ub(mk_r - mk_p, dim=-1).to(dtype=work_dt)
            cand_rl = torch.where(has_l, (rad_l + shift_l) * c_norm_mul + tiny_pad, torch.zeros_like(rad_l))
            cand_rr = torch.where(has_r, (rad_r + shift_r) * c_norm_mul + tiny_pad, torch.zeros_like(rad_r))
            rad_p = torch.maximum(cand_rl, cand_rr)
            rad_p = torch.where(fin_p, rad_p, torch.full_like(rad_p, float("inf")))

            has_l_d = has_l.unsqueeze(-1)
            has_r_d = has_r.unsqueeze(-1)
            lo_p = torch.where(has_l_d & has_r_d, torch.minimum(lo_l, lo_r), torch.where(has_l_d, lo_l, lo_r))
            hi_p = torch.where(has_l_d & has_r_d, torch.maximum(hi_l, hi_r), torch.where(has_l_d, hi_l, hi_r))

            sl = slice(off, off + cap)
            node_lo[:, :, sl, :] = lo_p
            node_hi[:, :, sl, :] = hi_p
            node_mean_k[:, :, sl, :] = mk_p
            node_mean_v[:, :, sl, :] = mv_p
            node_rad[:, :, sl] = rad_p
            node_fin[:, :, sl] = fin_p
            node_count[:, sl] = cnt_p
            node_start[:, sl] = blk_start_safe
            node_valid[:, sl] = par_valid
            node_left[:, sl] = l_slot
            node_right[:, sl] = r_slot

            if use_pair and node_pair_rho is not None:
                half_r = rot_eff // 2
                l_idx_r = l_slot.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, half_r)
                r_idx_r = r_slot.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, half_r)
                rl_p = torch.where(has_l_d, node_pair_rho.gather(2, l_idx_r), torch.zeros((bsz, h_kv, cap, half_r), device=dev, dtype=work_dt))
                rr_p = torch.where(has_r_d, node_pair_rho.gather(2, r_idx_r), torch.zeros((bsz, h_kv, cap, half_r), device=dev, dtype=work_dt))
                rho_p = torch.maximum(rl_p, rr_p)
                rho_p = torch.where(fin_p.unsqueeze(-1), rho_p, torch.full_like(rho_p, float("inf")))
                node_pair_rho[:, :, sl, :] = rho_p

        return AdaptiveEnvelopeTreeV80(
            layout=lay,
            cfg=cfg,
            node_lo=node_lo,
            node_hi=node_hi,
            node_mean_k=node_mean_k,
            node_mean_v=node_mean_v,
            node_rad=node_rad,
            node_pair_rho=node_pair_rho,
            node_fin=node_fin,
            node_count=node_count,
            node_start=node_start,
            node_valid=node_valid,
            node_left_child=node_left,
            node_right_child=node_right,
            built_seqlen=t_len,
            built_bsz=bsz,
            built_h_kv=h_kv,
            built_d_k=d_k,
            built_d_v=d_v,
            built_dtype=orig_dt,
            built_device=dev,
            k_sig=k_sig,
            k_ref=k_ref,
            v_sig=v_sig,
            v_ref=v_ref,
            doc_prov=doc_prov,
            seg_is_inference=seg_is_inf,
            key_valid_sig=kv_sig,
            key_valid_ref=kv_ref,
            policy_hash_str=cfg.policy_hash(),
        )


# ============================================================================
# SECTION 4: Conservative Envelope Scoring, Stable Selection & Prefill Engine
# ============================================================================


def _gather_kv_node_vec(node_x: Tensor, f_idx: Tensor) -> Tensor:
    bsz, h_kv, g_rep, q_len, c_f = f_idx.shape
    dim = int(node_x.size(-1))
    flat_idx = f_idx.reshape(bsz, h_kv, g_rep * q_len * c_f, 1).expand(bsz, h_kv, g_rep * q_len * c_f, dim)
    return node_x.gather(2, flat_idx).reshape(bsz, h_kv, g_rep, q_len, c_f, dim)


def _gather_kv_node_scalar(node_s: Tensor, f_idx: Tensor) -> Tensor:
    bsz, h_kv, g_rep, q_len, c_f = f_idx.shape
    flat_idx = f_idx.reshape(bsz, h_kv, g_rep * q_len * c_f)
    return node_s.gather(2, flat_idx).reshape(bsz, h_kv, g_rep, q_len, c_f)


def score_envelopes_device_v80(
    q_grp: Tensor,
    q_norm_ub: Tensor,
    q_pair_norm_ub: Tensor | None,
    tree: AdaptiveEnvelopeTreeV80,
    f_idx: Tensor,
    f_vis: Tensor,
    parent_l: Tensor | None,
    parent_u: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Evaluate conservative outward-rounded `(L, U, mean_dot, mean_v, valid_fin)` (`B02`, `B03`, `R2-02`, `#666` pure).

    Every upper bound `U` and lower bound `L` includes Higham dot-product / outward norm rounding
    envelopes with autocast explicitly disabled so neither BF16 autocast, downward `sqrt` rounding,
    nor catastrophic cancellation can EVER produce `U < exact_max` or false strict certification!
    """
    with _no_autocast_ctx(q_grp.device):
        cfg = tree.cfg
        work_dt = q_grp.dtype
        d_k = int(q_grp.size(-1))
        c_dot, c_norm_mul, tiny_pad = _rounding_consts(work_dt, d_k)
        rot_eff = min(cfg.rotary_dim, d_k)

        lo_f = _gather_kv_node_vec(tree.node_lo, f_idx).to(dtype=work_dt)
        hi_f = _gather_kv_node_vec(tree.node_hi, f_idx).to(dtype=work_dt)
        mk_f = _gather_kv_node_vec(tree.node_mean_k, f_idx)
        mv_f = _gather_kv_node_vec(tree.node_mean_v, f_idx)
        fin_f = _gather_kv_node_scalar(tree.node_fin, f_idx)
        q_fin = torch.isfinite(q_grp).all(dim=-1, keepdim=True)
        slot_fin = fin_f & q_fin

        q_exp = q_grp.unsqueeze(-2)
        q_abs = q_exp.abs()
        prod_lo = q_exp * lo_f
        prod_hi = q_exp * hi_f
        elem_u = torch.maximum(prod_lo, prod_hi)
        elem_l = torch.minimum(prod_lo, prod_hi)
        elem_abs = q_abs * torch.maximum(lo_f.abs(), hi_f.abs())
        box_err = c_dot * elem_abs.sum(dim=-1) + tiny_pad

        if cfg.envelope_mode == "box_ball_pair" and tree.node_pair_rho is not None and q_pair_norm_ub is not None and rot_eff >= 2:
            half_r = rot_eff // 2
            rho_f = _gather_kv_node_vec(tree.node_pair_rho, f_idx)
            circ_u = q_pair_norm_ub.unsqueeze(-2) * rho_f * c_norm_mul + tiny_pad
            if cfg.rope_layout == "split_half":
                pbox_u = elem_u[..., :half_r] + elem_u[..., half_r:rot_eff]
                pbox_l = elem_l[..., :half_r] + elem_l[..., half_r:rot_eff]
                pabs = elem_abs[..., :half_r] + elem_abs[..., half_r:rot_eff]
            else:
                pbox_u = elem_u[..., 0:rot_eff:2] + elem_u[..., 1:rot_eff:2]
                pbox_l = elem_l[..., 0:rot_eff:2] + elem_l[..., 1:rot_eff:2]
                pabs = elem_abs[..., 0:rot_eff:2] + elem_abs[..., 1:rot_eff:2]
            pbox_err = c_dot * pabs + tiny_pad
            pbox_u_out = pbox_u + pbox_err
            pbox_l_out = pbox_l - pbox_err
            rot_term_u = torch.minimum(pbox_u_out, circ_u)
            rot_term_l = torch.maximum(pbox_l_out, -circ_u)
            rot_err = c_dot * torch.maximum(rot_term_u.abs(), rot_term_l.abs()).sum(dim=-1) + tiny_pad
            rot_u = rot_term_u.sum(dim=-1) + rot_err
            rot_l = rot_term_l.sum(dim=-1) - rot_err
            if rot_eff < d_k:
                nope_abs = elem_abs[..., rot_eff:].sum(dim=-1)
                nope_err = c_dot * nope_abs + tiny_pad
                u_box = rot_u + elem_u[..., rot_eff:].sum(dim=-1) + nope_err + c_dot * (rot_u.abs() + nope_abs)
                l_box = rot_l + elem_l[..., rot_eff:].sum(dim=-1) - nope_err - c_dot * (rot_l.abs() + nope_abs)
            else:
                u_box = rot_u
                l_box = rot_l
        else:
            u_box = elem_u.sum(dim=-1) + box_err
            l_box = elem_l.sum(dim=-1) - box_err

        mean_dot = (q_exp * mk_f).sum(dim=-1)
        mean_err = c_dot * (q_abs * mk_f.abs()).sum(dim=-1) + tiny_pad

        if cfg.envelope_mode in ("box_ball", "box_ball_pair"):
            rad_f = _gather_kv_node_scalar(tree.node_rad, f_idx)
            q_rad = q_norm_ub.unsqueeze(-1) * rad_f * c_norm_mul + tiny_pad
            u_ball = (mean_dot + mean_err) + q_rad + tiny_pad
            l_ball = (mean_dot - mean_err) - q_rad - tiny_pad
            u_comb = torch.minimum(u_box, u_ball)
            l_comb = torch.maximum(l_box, l_ball)
        else:
            u_comb = u_box
            l_comb = l_box

        if parent_u is not None:
            u_comb = torch.minimum(u_comb, parent_u)
        if parent_l is not None:
            l_comb = torch.maximum(l_comb, parent_l)

        l_comb = torch.minimum(l_comb, u_comb)

        neg_inf = torch.full_like(u_comb, float("-inf"))
        pos_inf = torch.full_like(u_comb, float("inf"))
        fin_ok = slot_fin & torch.isfinite(u_comb) & torch.isfinite(l_comb) & torch.isfinite(mean_dot)
        u_out = torch.where(f_vis, torch.where(fin_ok, u_comb, pos_inf), neg_inf)
        l_out = torch.where(f_vis, torch.where(fin_ok, l_comb, neg_inf), pos_inf)
        return u_out, l_out, mean_dot, mv_f, fin_ok


def stable_select_topw_device_v80(
    scores: Tensor,
    tie_key: Tensor,
    eligible: Tensor,
    quota: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Deterministic stable selection of up to `quota` eligible frontier slots (`O(C_f log C_f)`, `#666` pure).

    Orders strictly by `(eligible desc, scores desc, tie_key asc)` using two static-shape stable sorts.
    Note on complexity (`B11`): per-level selection runs in `O(C_f log C_f)` for frontier width
    `C_f <= 2*w_{j+1} + 3`, which is `O(log T)` for fixed `B_open` and `O(log T + B_open log B_open)`
    for growing `B_open`.
    """
    c_f = int(scores.size(-1))
    lead_shape = scores.shape[:-1]
    dev = scores.device
    if quota <= 0 or c_f == 0:
        empty_idx = torch.zeros((*lead_shape, 0), device=dev, dtype=torch.int64)
        empty_val = torch.zeros((*lead_shape, 0), device=dev, dtype=torch.bool)
        return torch.zeros_like(eligible), empty_idx, empty_val

    sc_norm = torch.where(scores == 0.0, torch.zeros_like(scores), scores)
    sc_elig = torch.where(eligible, sc_norm, torch.full_like(sc_norm, float("-inf")))
    big_key = torch.full_like(tie_key, (1 << 62) - 1)
    tk_elig = torch.where(eligible, tie_key, big_key)

    ord1 = torch.argsort(tk_elig, dim=-1, descending=False, stable=True)
    sc1 = sc_elig.gather(-1, ord1)
    el1 = eligible.gather(-1, ord1)
    ord2 = torch.argsort(sc1, dim=-1, descending=True, stable=True)
    perm = ord1.gather(-1, ord2)
    el_sorted = el1.gather(-1, ord2)

    k_take = min(quota, c_f)
    chosen_slots = perm[..., :k_take]
    chosen_valid = el_sorted[..., :k_take]

    rank_pos = torch.arange(c_f, device=dev, dtype=torch.int64).view((1,) * len(lead_shape) + (c_f,))
    sel_sorted = el_sorted & (rank_pos < quota)
    selected_mask = torch.zeros_like(eligible)
    selected_mask.scatter_(-1, perm, sel_sorted)

    if k_take < quota:
        pad_n = quota - k_take
        pad_idx = torch.zeros((*lead_shape, pad_n), device=dev, dtype=torch.int64)
        pad_val = torch.zeros((*lead_shape, pad_n), device=dev, dtype=torch.bool)
        chosen_slots = torch.cat((chosen_slots, pad_idx), dim=-1)
        chosen_valid = torch.cat((chosen_valid, pad_val), dim=-1)

    return selected_mask, chosen_slots, chosen_valid


def _online_softmax_merge(
    m_cur: Tensor,
    z_cur: Tensor,
    o_cur: Tensor,
    logits: Tensor,
    vals: Tensor,
    valid: Tensor,
    *,
    mult_weights: Tensor | float = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact shift-invariant online softmax merge with POST-MAX-SHIFT multiplicative weights (`B06`, `#666` pure).

    Computes `w_g = mult_weights * exp(logit_g - m_blk)` AFTER subtracting `m_blk`, so multiplicity
    counts `|u|` NEVER vanish under float addition at arbitrarily large equal logits!
    """
    if int(logits.size(-1)) == 0:
        return m_cur, z_cur, o_cur
    neg_inf = torch.full_like(logits, float("-inf"))
    lg_safe = torch.where(valid, logits, neg_inf)
    v_safe = torch.where(valid.unsqueeze(-1), vals, torch.zeros_like(vals))

    has_any = valid.any(dim=-1, keepdim=True)
    m_blk = lg_safe.amax(dim=-1, keepdim=True)
    m_blk_fin = torch.where(has_any & torch.isfinite(m_blk), m_blk, torch.zeros_like(m_blk))
    w_blk = torch.where(valid, mult_weights * torch.exp(lg_safe - m_blk_fin), torch.zeros_like(lg_safe))
    z_blk = w_blk.sum(dim=-1, keepdim=True)
    o_blk = torch.einsum("...k,...kd->...d", w_blk, v_safe)

    has_cur = z_cur > 0.0
    m_new = torch.where(
        has_cur & has_any,
        torch.maximum(m_cur, m_blk_fin),
        torch.where(has_any, m_blk_fin, m_cur),
    )
    m_new_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
    alpha_cur = torch.where(has_cur, torch.exp(m_cur - m_new_safe), torch.zeros_like(m_cur))
    alpha_blk = torch.where(has_any, torch.exp(m_blk_fin - m_new_safe), torch.zeros_like(m_blk_fin))
    z_new = alpha_cur * z_cur + alpha_blk * z_blk
    o_new = alpha_cur * o_cur + alpha_blk * o_blk
    return m_new_safe, z_new, o_new


def _exact_dot_and_lb(
    q_sub: Tensor,   # [B, H_kv, G, Q, D]
    k_blk: Tensor,   # [B, H_kv, G, Q, K, D]
    valid: Tensor,   # [B, H_kv, G, Q, K]
    c_dot: float,
    tiny_pad: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute raw dot products `<q, k>`, conservative lower bound `raw_lb`, and finite mask (`B02`, `B03`, `R2-02`)."""
    with _no_autocast_ctx(q_sub.device):
        raw = torch.einsum("bhgqd,bhgqkd->bhgqk", q_sub, k_blk)
        abs_dot = torch.einsum("bhgqd,bhgqkd->bhgqk", q_sub.abs(), k_blk.abs())
        err = c_dot * abs_dot + tiny_pad
        fin = torch.isfinite(raw) & torch.isfinite(abs_dot)
        raw_lb = raw - err
        raw_lb_v = torch.where(valid & fin, raw_lb, torch.full_like(raw_lb, float("-inf")))
        any_bad = (valid & (~fin)).any(dim=-1)
        return raw, raw_lb_v, any_bad


def _compute_static_dyadic_roots_for_chunk(
    seg_start_q: Tensor,
    q_pos: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    layout: AdaptiveTreeLayoutV80,
) -> tuple[list[Tensor], list[Tensor], Tensor, Tensor]:
    """Exact static whole-interval dyadic roots `[B, Q, 3]` per level (`0` Python loop over queries)."""
    bsz, q_len = q_pos.shape
    dev = q_pos.device
    m_len = (q_pos - seg_start_q + 1).clamp_min(1)
    h_sinks = (m_len - cfg.window_size).clamp(min=0, max=cfg.sink_tokens)
    n_pages = (m_len - cfg.window_size - cfg.sink_tokens).clamp_min(0) // cfg.page_size
    rem_base = seg_start_q + h_sinks
    rem_end = rem_base + n_pages * cfg.page_size

    n_cur = n_pages
    slot_ar3 = torch.arange(3, device=dev, dtype=torch.int64).view(1, 1, 3)
    static_idx: list[Tensor] = []
    static_vis: list[Tensor] = []

    for lvl in range(layout.n_levels):
        w = layout.level_widths[lvl]
        off = layout.level_offsets[lvl]
        cap = layout.level_caps[lvl]
        n_older = (n_cur - 2).clamp_min(0) // 2
        k_keep = n_cur - 2 * n_older
        blk_base = rem_base + (2 * n_older) * w
        vis = slot_ar3 < k_keep.unsqueeze(-1)
        blk_start = blk_base.unsqueeze(-1) + slot_ar3 * w
        slot = (off + blk_start // w).clamp(min=off, max=off + max(0, cap - 1))
        slot = torch.where(vis, slot, torch.full_like(slot, off))
        static_idx.append(slot)
        static_vis.append(vis)
        n_cur = n_older

    return static_idx, static_vis, h_sinks, rem_end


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


# ============================================================================
# SECTION 4B: Exact V73 K1 / K9 / Beam-2 K9 Baseline Tree & Attention (`B10`, `B11`, `B24`)
# ============================================================================


def _select_v73_k_prom_exact(
    cand_k: Tensor,       # [..., M_c, D]
    cand_v: Tensor,       # [..., M_c, D_v]
    cand_pos: Tensor,     # [..., M_c] int64 (absolute token positions for tie-breaking!)
    cand_dist: Tensor,    # [..., M_c] work_dt (leaf-centered outlier score)
    total_k_sum: Tensor,  # [..., D]
    total_v_sum: Tensor,  # [..., D_v]
    total_n: int | Tensor,
    k_tot: int,
    dir_bank: Tensor | None,  # [H_kv, K_dir, D]
    cand_valid: Tensor | None = None,  # [..., M_c] bool (`R3-04` masked-token exclusion!)
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exact V73 deduplicated-channel-winner + earliest-position promotion policy with valid-count propagation (`B24`, `R3-04`, `#666` pure).

    Matches `subquadratic_grouped_paged_v73.py` 1-for-1 when unmasked, and excludes masked tokens
    from promotion candidates & residual multiplicities when `cand_valid` is provided (`R3-04`):
      1. Each channel (outlier + `K_dir` directions) picks its global maximum across ALL VALID
         candidates, breaking ties strictly by lowest `cand_pos` (NOT slot order!).
      2. Deduplicates channel winners cleanly on device.
      3. Orders by `(cand_valid desc, is_winner desc, cand_pos asc)` and fills up to `k_tot`.
      4. Assigns `cnt=1` to valid promoted slots, `cnt=0` to empty slots, and `res_n = max(0, total_n_valid - n_prom)`.
    """
    dev = cand_k.device
    work_dt = cand_k.dtype
    m_c = int(cand_k.size(-2))
    d_k = int(cand_k.size(-1))
    d_v = int(cand_v.size(-1))
    lead = cand_pos.shape[:-1]
    big_pos = (1 << 62) - 1
    neg_inf = torch.full_like(cand_dist, float("-inf"))
    slot_ar = torch.arange(m_c, device=dev, dtype=torch.int64).view((1,) * len(lead) + (m_c,))
    c_val = torch.ones((*lead, m_c), device=dev, dtype=torch.bool) if cand_valid is None else cand_valid

    scores_ch: list[Tensor] = [cand_dist]
    if dir_bank is not None and int(dir_bank.size(1)) > 0:
        # cand_k is [B, H_kv, ..., M_c, D]; broadcast dir_bank [1, H_kv, ..., K_dir, D]
        if cand_k.ndim == 5:
            dir_sc = torch.einsum("bhcmd,hkd->bhcmk", cand_k, dir_bank)
        else:
            dir_sc = torch.einsum("bhmd,hkd->bhmk", cand_k, dir_bank)
        for ci in range(int(dir_bank.size(1))):
            scores_ch.append(dir_sc[..., ci])

    # Step 1: Independent global channel winners across VALID candidates with lowest `cand_pos` tie-break!
    winner_mask = torch.zeros((*lead, m_c), device=dev, dtype=torch.bool)
    for sc in scores_ch:
        sc_ok = c_val & torch.isfinite(sc)
        sc_fin = torch.where(sc_ok, sc, neg_inf)
        mx = sc_fin.amax(dim=-1, keepdim=True)
        is_mx = sc_ok & (sc_fin == mx)
        # Lowest `cand_pos` among ties
        min_pos = torch.where(is_mx, cand_pos, torch.full_like(cand_pos, big_pos)).amin(dim=-1, keepdim=True)
        is_win = is_mx & (cand_pos == min_pos)
        # Safety slot tie-break if duplicate cand_pos ever occurred
        win_slot = torch.where(is_win, slot_ar, m_c).amin(dim=-1, keepdim=True)
        has_win = is_win.any(dim=-1, keepdim=True)
        winner_mask = winner_mask | (has_win & (slot_ar == win_slot))

    # Step 2: Order all candidates by `(cand_valid desc, is_winner desc, cand_pos asc)` via two stable sorts!
    ord_pos = torch.argsort(cand_pos, dim=-1, descending=False, stable=True)
    rank_key = c_val.to(dtype=torch.int64) * 2 + (c_val & winner_mask).to(dtype=torch.int64)
    rank_sorted = rank_key.gather(-1, ord_pos)
    ord_rank = torch.argsort(rank_sorted, dim=-1, descending=True, stable=True)
    perm = ord_pos.gather(-1, ord_rank)
    sel = perm[..., :k_tot]  # [..., k_tot]

    sel_d = sel.unsqueeze(-1).expand(*lead, k_tot, d_k)
    sel_dv = sel.unsqueeze(-1).expand(*lead, k_tot, d_v)
    sel_val = c_val.gather(-1, sel)  # [..., k_tot] bool
    sel_cnt = sel_val.to(dtype=work_dt)
    pk = torch.where(sel_val.unsqueeze(-1), cand_k.gather(-2, sel_d), torch.zeros((*lead, k_tot, d_k), device=dev, dtype=work_dt))
    pv = torch.where(sel_val.unsqueeze(-1), cand_v.gather(-2, sel_dv), torch.zeros((*lead, k_tot, d_v), device=dev, dtype=work_dt))
    pp = cand_pos.gather(-1, sel)
    pd = torch.where(sel_val, cand_dist.gather(-1, sel), torch.full((*lead, k_tot), float("-inf"), device=dev, dtype=work_dt))

    if isinstance(total_n, Tensor):
        tot_n_t = total_n.to(device=dev, dtype=work_dt)
        n_prom = sel_cnt.sum(dim=-1)
        res_n_t = (tot_n_t - n_prom).clamp_min(0.0)
        res_has = (res_n_t > 0.0).unsqueeze(-1)
        res_safe = res_n_t.clamp_min(1.0).unsqueeze(-1)
        rk = torch.where(res_has, (total_k_sum - pk.sum(dim=-2)) / res_safe, torch.zeros_like(total_k_sum))
        rv = torch.where(res_has, (total_v_sum - pv.sum(dim=-2)) / res_safe, torch.zeros_like(total_v_sum))
        out_cnt = torch.cat((sel_cnt, res_n_t.unsqueeze(-1)), dim=-1)
    else:
        res_n = max(1, total_n - k_tot)
        rk = (total_k_sum - pk.sum(dim=-2)) / float(res_n)
        rv = (total_v_sum - pv.sum(dim=-2)) / float(res_n)
        out_cnt = torch.ones((*lead, k_tot + 1), device=dev, dtype=work_dt)
        out_cnt[..., k_tot] = float(res_n)
    out_k = torch.cat((pk, rk.unsqueeze(-2)), dim=-2)
    out_v = torch.cat((pv, rv.unsqueeze(-2)), dim=-2)
    return out_k, out_v, out_cnt, pp, pd


@dataclass
class FixedBeamTreeV80:
    """True `O(T)` KV-head K-promoted + residual binary tree for `fixed_dyadic_k1`/`k9`/`beam_mean_k9`."""

    layout: AdaptiveTreeLayoutV80
    cfg: AdaptiveDyadicConfigV80
    k_tot: int
    dir_bank: Tensor | None
    node_k: Tensor
    node_v: Tensor
    node_cnt: Tensor
    node_pidx: Tensor
    node_pdist: Tensor
    node_start: Tensor
    node_valid: Tensor
    node_left: Tensor
    node_right: Tensor


def _build_fixed_beam_tree_v80(
    k: Tensor,
    v: Tensor,
    seg_start: Tensor,
    seg_end: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    layout: AdaptiveTreeLayoutV80 | None = None,
    *,
    dir_bank: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
) -> FixedBeamTreeV80:
    """True `O(T)` bottom-up builder for fixed/beam baselines (`B11`, `B24`, `R2-07`, `#666` pure).

    When `dir_bank` is None, uses `_build_default_dir_bank_device` (deterministic canonical cosine bank;
    for exact V73 K9/Beam-2 parity against `subquadratic_grouped_paged_v73`, pass the shared `dir_bank`).
    """
    bsz, t_len, h_kv, d_k = int(k.size(0)), int(k.size(1)), int(k.size(2)), int(k.size(3))
    d_v = int(v.size(3))
    dev = k.device
    work_dt = torch.float64 if k.dtype == torch.float64 else torch.float32
    is_k9 = cfg.routing_mode in ("fixed_dyadic_k9", "beam_mean_k9")
    k_dir = (cfg.num_dir_inv + cfg.num_dir_full) if is_k9 else 0
    k_tot = 1 + k_dir
    if layout is not None:
        _validate_layout_coverage_v80(layout, t_len, cfg)
        lay = layout
    else:
        lay = compute_adaptive_tree_layout_v80(t_len, cfg)
    m_cap = lay.total_slots
    if k_dir > 0:
        if dir_bank is not None:
            if tuple(dir_bank.shape) != (h_kv, k_dir, d_k) or dir_bank.device != dev:
                raise ValueError(f"dir_bank must have shape ({h_kv}, {k_dir}, {d_k}) on {dev}, got {tuple(dir_bank.shape)}")
            dir_bank_use: Tensor | None = dir_bank.to(dtype=work_dt)
        else:
            dir_bank_use = _build_default_dir_bank_device(h_kv, d_k, cfg, dev, work_dt)
    else:
        dir_bank_use = None

    node_k = torch.zeros((bsz, h_kv, m_cap, k_tot + 1, d_k), device=dev, dtype=work_dt)
    node_v = torch.zeros((bsz, h_kv, m_cap, k_tot + 1, d_v), device=dev, dtype=work_dt)
    node_cnt = torch.ones((bsz, h_kv, m_cap, k_tot + 1), device=dev, dtype=work_dt)
    node_pidx = torch.zeros((bsz, h_kv, m_cap, k_tot), device=dev, dtype=torch.int64)
    node_pdist = torch.zeros((bsz, h_kv, m_cap, k_tot), device=dev, dtype=work_dt)
    node_start = torch.zeros((bsz, m_cap), device=dev, dtype=torch.int64)
    node_valid = torch.zeros((bsz, m_cap), device=dev, dtype=torch.bool)
    node_left = torch.zeros((bsz, m_cap), device=dev, dtype=torch.int64)
    node_right = torch.zeros((bsz, m_cap), device=dev, dtype=torch.int64)

    if lay.n_levels == 0 or m_cap == 0 or t_len == 0:
        return FixedBeamTreeV80(lay, cfg, k_tot, dir_bank_use, node_k, node_v, node_cnt, node_pidx, node_pdist, node_start, node_valid, node_left, node_right)

    k_bhtd = k.transpose(1, 2).contiguous().to(dtype=work_dt)
    v_bhtd = v.transpose(1, 2).contiguous().to(dtype=work_dt)
    if key_valid_mask is not None:
        kv_b = key_valid_mask.view(bsz, 1, t_len, 1)
        k_bhtd = torch.where(kv_b, k_bhtd, torch.zeros_like(k_bhtd))
        v_bhtd = torch.where(kv_b, v_bhtd, torch.zeros_like(v_bhtd))
    p_sz = cfg.page_size
    s_tok = cfg.sink_tokens

    # Level 0: single O(T) scan
    cap0 = min(lay.level_caps[0], t_len // p_sz)
    if cap0 > 0:
        t_trim = cap0 * p_sz
        pos0 = torch.arange(t_trim, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, t_trim)
        rel0 = pos0 - (seg_start[:, :t_trim] + s_tok)
        ls_trim = ((rel0 >= 0) & ((rel0 % p_sz) == 0) & ((pos0 + p_sz) <= seg_end[:, :t_trim])).view(bsz, cap0, p_sz)
        pos_trim = pos0.view(bsz, cap0, p_sz)
        has_leaf = ls_trim.any(dim=-1)
        leaf_start_safe = torch.where(ls_trim, pos_trim, torch.full_like(pos_trim, t_len)).amin(dim=-1).clamp(min=0, max=max(0, t_len - p_sz))
        p_ar = torch.arange(p_sz, device=dev, dtype=torch.int64).view(1, 1, p_sz)
        tok_idx = (leaf_start_safe.unsqueeze(-1) + p_ar).clamp(max=max(0, t_len - 1))
        tok_flat = tok_idx.reshape(bsz, 1, cap0 * p_sz, 1)
        k_leaf = k_bhtd.gather(2, tok_flat.expand(bsz, h_kv, cap0 * p_sz, d_k)).view(bsz, h_kv, cap0, p_sz, d_k)
        v_leaf = v_bhtd.gather(2, tok_flat.expand(bsz, h_kv, cap0 * p_sz, d_v)).view(bsz, h_kv, cap0, p_sz, d_v)
        k_sum = k_leaf.sum(dim=3)
        v_sum = v_leaf.sum(dim=3)
        cpos0 = tok_idx.unsqueeze(1).expand(bsz, h_kv, cap0, p_sz)
        if key_valid_mask is None:
            k_mu = k_sum / float(p_sz)
            dist0 = _safe_l2_norm_ub(k_leaf - k_mu.unsqueeze(3), dim=-1).to(dtype=work_dt)
            ok0, ov0, oc0, pp0, pd0 = _select_v73_k_prom_exact(
                k_leaf, v_leaf, cpos0, dist0, k_sum, v_sum, p_sz, k_tot, dir_bank_use
            )
        else:
            kv_leaf = key_valid_mask.gather(1, tok_idx.reshape(bsz, cap0 * p_sz)).view(bsz, 1, cap0, p_sz).expand(bsz, h_kv, cap0, p_sz)
            n_val0 = kv_leaf.to(dtype=work_dt).sum(dim=-1)  # [B, H_kv, cap0]
            k_mu = torch.where((n_val0 > 0.0).unsqueeze(-1), k_sum / n_val0.clamp_min(1.0).unsqueeze(-1), torch.zeros_like(k_sum))
            dist0 = torch.where(
                kv_leaf,
                _safe_l2_norm_ub(k_leaf - k_mu.unsqueeze(3), dim=-1).to(dtype=work_dt),
                torch.full((bsz, h_kv, cap0, p_sz), float("-inf"), device=dev, dtype=work_dt),
            )
            ok0, ov0, oc0, pp0, pd0 = _select_v73_k_prom_exact(
                k_leaf, v_leaf, cpos0, dist0, k_sum, v_sum, n_val0, k_tot, dir_bank_use, cand_valid=kv_leaf
            )
        off0 = lay.level_offsets[0]
        sl0 = slice(off0, off0 + cap0)
        node_k[:, :, sl0] = ok0
        node_v[:, :, sl0] = ov0
        node_cnt[:, :, sl0] = oc0
        node_pidx[:, :, sl0] = pp0
        node_pdist[:, :, sl0] = pd0
        node_start[:, sl0] = leaf_start_safe
        node_valid[:, sl0] = has_leaf

    # Levels >= 1: true O(T / (P * 2^lvl)) merge strictly from level `lvl - 1` (`B11`)
    for lvl in range(1, lay.n_levels):
        w = lay.level_widths[lvl]
        w_half = lay.level_widths[lvl - 1]
        cap = min(lay.level_caps[lvl], t_len // w)
        if cap == 0:
            continue
        off = lay.level_offsets[lvl]
        off_prev = lay.level_offsets[lvl - 1]
        cap_prev = lay.level_caps[lvl - 1]
        max_prev = off_prev + max(0, cap_prev - 1)
        s_ar = torch.arange(cap, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, cap)
        c0 = (off_prev + 2 * s_ar).clamp(max=max_prev)
        c1 = (off_prev + 2 * s_ar + 1).clamp(max=max_prev)
        st0 = node_start.gather(1, c0)
        st1 = node_start.gather(1, c1)
        ss0 = seg_start.gather(1, st0.clamp(max=t_len - 1))
        se0 = seg_end.gather(1, st0.clamp(max=t_len - 1))
        ss1 = seg_start.gather(1, st1.clamp(max=t_len - 1))
        se1 = seg_end.gather(1, st1.clamp(max=t_len - 1))
        ok0 = node_valid.gather(1, c0) & (((st0 - (ss0 + s_tok)) % w) == 0) & ((st0 + w) <= se0)
        ok1 = node_valid.gather(1, c1) & (((st1 - (ss1 + s_tok)) % w) == 0) & ((st1 + w) <= se1)
        l_slot = torch.where(ok0, c0, c1)
        blk_start_safe = torch.where(ok0, st0, st1)
        r_slot = (l_slot + 1).clamp(max=max_prev)
        par_valid = (
            (ok0 | ok1)
            & node_valid.gather(1, l_slot)
            & node_valid.gather(1, r_slot)
            & (node_start.gather(1, l_slot) == blk_start_safe)
            & (node_start.gather(1, r_slot) == (blk_start_safe + w_half))
        )
        l_kd = l_slot.view(bsz, 1, cap, 1, 1).expand(bsz, h_kv, cap, k_tot + 1, d_k)
        r_kd = r_slot.view(bsz, 1, cap, 1, 1).expand(bsz, h_kv, cap, k_tot + 1, d_k)
        l_vd = l_slot.view(bsz, 1, cap, 1, 1).expand(bsz, h_kv, cap, k_tot + 1, d_v)
        r_vd = r_slot.view(bsz, 1, cap, 1, 1).expand(bsz, h_kv, cap, k_tot + 1, d_v)
        l_c = l_slot.view(bsz, 1, cap, 1).expand(bsz, h_kv, cap, k_tot + 1)
        r_c = r_slot.view(bsz, 1, cap, 1).expand(bsz, h_kv, cap, k_tot + 1)
        l_p = l_slot.view(bsz, 1, cap, 1).expand(bsz, h_kv, cap, k_tot)
        r_p = r_slot.view(bsz, 1, cap, 1).expand(bsz, h_kv, cap, k_tot)

        kl_g = node_k.gather(2, l_kd)
        kr_g = node_k.gather(2, r_kd)
        vl_g = node_v.gather(2, l_vd)
        vr_g = node_v.gather(2, r_vd)
        cl_g = node_cnt.gather(2, l_c)
        cr_g = node_cnt.gather(2, r_c)
        tot_k = (kl_g * cl_g.unsqueeze(-1)).sum(dim=3) + (kr_g * cr_g.unsqueeze(-1)).sum(dim=3)
        tot_v = (vl_g * cl_g.unsqueeze(-1)).sum(dim=3) + (vr_g * cr_g.unsqueeze(-1)).sum(dim=3)
        cand_k = torch.cat((kl_g[:, :, :, :k_tot, :], kr_g[:, :, :, :k_tot, :]), dim=3)
        cand_v = torch.cat((vl_g[:, :, :, :k_tot, :], vr_g[:, :, :, :k_tot, :]), dim=3)
        cand_p = torch.cat((node_pidx.gather(2, l_p), node_pidx.gather(2, r_p)), dim=3)
        cand_d = torch.cat((node_pdist.gather(2, l_p), node_pdist.gather(2, r_p)), dim=3)
        if key_valid_mask is None:
            ok_p, ov_p, oc_p, pp_p, pd_p = _select_v73_k_prom_exact(
                cand_k, cand_v, cand_p, cand_d, tot_k, tot_v, w, k_tot, dir_bank_use
            )
        else:
            cand_val_p = torch.cat((cl_g[:, :, :, :k_tot] > 0.0, cr_g[:, :, :, :k_tot] > 0.0), dim=3)
            tot_n_p = cl_g.sum(dim=3) + cr_g.sum(dim=3)
            ok_p, ov_p, oc_p, pp_p, pd_p = _select_v73_k_prom_exact(
                cand_k, cand_v, cand_p, cand_d, tot_k, tot_v, tot_n_p, k_tot, dir_bank_use, cand_valid=cand_val_p
            )
        sl = slice(off, off + cap)
        node_k[:, :, sl] = ok_p
        node_v[:, :, sl] = ov_p
        node_cnt[:, :, sl] = oc_p
        node_pidx[:, :, sl] = pp_p
        node_pdist[:, :, sl] = pd_p
        node_start[:, sl] = blk_start_safe
        node_valid[:, sl] = par_valid
        node_left[:, sl] = l_slot
        node_right[:, sl] = r_slot

    return FixedBeamTreeV80(lay, cfg, k_tot, dir_bank_use, node_k, node_v, node_cnt, node_pidx, node_pdist, node_start, node_valid, node_left, node_right)


def _dense_causal_attention_tiled_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    seg_start: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    key_valid_mask: Tensor | None = None,
) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    """Exact tiled causal same-document dense attention reference (`B05` finiteness-checked, `#666` pure)."""
    bsz, t_len, h_q, h_kv, d_k, d_v = _validate_qkv_shapes(q, k, v, None, cfg)
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    g_rep = h_q // h_kv
    q_chk = cfg.query_chunk_size
    k_chk = max(cfg.query_chunk_size, 128)

    out = torch.empty((bsz, t_len, h_q, d_v), device=dev, dtype=orig_dt)
    best_raw_all = torch.full((bsz, h_q, t_len), float("-inf"), device=dev, dtype=work_dt)
    row_bad_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.bool)
    k_bhtd = k.transpose(1, 2).contiguous().to(dtype=work_dt)
    v_bhtd = v.transpose(1, 2).contiguous().to(dtype=work_dt)
    if key_valid_mask is not None:
        kv_b = key_valid_mask.view(bsz, 1, t_len, 1)
        k_bhtd = torch.where(kv_b, k_bhtd, torch.zeros_like(k_bhtd))
        v_bhtd = torch.where(kv_b, v_bhtd, torch.zeros_like(v_bhtd))
    q_bhtd = q.transpose(1, 2).contiguous().to(dtype=work_dt)

    for q0 in range(0, t_len, q_chk):
        q1 = min(t_len, q0 + q_chk)
        ql = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).view(1, 1, 1, ql, 1)
        ss_q = seg_start[:, q0:q1].view(bsz, 1, 1, ql, 1)
        q_sub = q_bhtd[:, :, q0:q1, :].view(bsz, h_kv, g_rep, ql, d_k)

        m_cur = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=work_dt)
        z_cur = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=work_dt)
        o_cur = torch.zeros((bsz, h_kv, g_rep, ql, d_v), device=dev, dtype=work_dt)
        best_r = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=work_dt)
        row_v_bad = (~torch.isfinite(q_sub).all(dim=-1, keepdim=True))

        for k0 in range(0, q1, k_chk):
            k1 = min(q1, k0 + k_chk)
            k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64).view(1, 1, 1, 1, k1 - k0)
            valid = (k_pos >= ss_q) & (k_pos <= q_pos)
            if key_valid_mask is not None:
                valid = valid & key_valid_mask[:, k0:k1].view(bsz, 1, 1, 1, k1 - k0)
            k_sub = k_bhtd[:, :, k0:k1, :].unsqueeze(2)
            v_sub = v_bhtd[:, :, k0:k1, :].unsqueeze(2)
            k_fin_mask = torch.isfinite(k_sub).all(dim=-1)
            k_safe = torch.where(torch.isfinite(k_sub), k_sub, torch.zeros_like(k_sub))
            v_fin_mask = torch.isfinite(v_sub).all(dim=-1)
            v_safe = torch.where(torch.isfinite(v_sub), v_sub, torch.zeros_like(v_sub))
            valid_g = valid.expand(bsz, h_kv, g_rep, ql, k1 - k0)
            row_v_bad = row_v_bad | (valid_g & (~v_fin_mask.unsqueeze(3) | ~k_fin_mask.unsqueeze(3))).any(dim=-1, keepdim=True)
            raw = torch.einsum("bhgqd,bhgkd->bhgqk", q_sub, k_safe.expand(-1, -1, g_rep, -1, -1))
            row_v_bad = row_v_bad | (valid_g & (~torch.isfinite(raw))).any(dim=-1, keepdim=True)
            raw_v = torch.where(valid_g & torch.isfinite(raw), raw, torch.full_like(raw, float("-inf")))
            best_r = torch.maximum(best_r, raw_v.amax(dim=-1))
            logits = raw * inv_sqrt_d
            lg_safe = torch.where(valid_g, logits, torch.full_like(logits, float("-inf")))
            has_any = valid_g.any(dim=-1, keepdim=True)
            m_blk = lg_safe.amax(dim=-1, keepdim=True)
            m_blk_fin = torch.where(has_any & torch.isfinite(m_blk), m_blk, torch.zeros_like(m_blk))
            w_blk = torch.where(valid_g, torch.exp(lg_safe - m_blk_fin), torch.zeros_like(lg_safe))
            z_blk = w_blk.sum(dim=-1, keepdim=True)
            o_blk = torch.einsum("bhgqk,bhgkd->bhgqd", w_blk, v_safe.expand(-1, -1, g_rep, -1, -1))
            has_cur = z_cur > 0.0
            m_new = torch.where(has_cur & has_any, torch.maximum(m_cur, m_blk_fin), torch.where(has_any, m_blk_fin, m_cur))
            m_new_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha_cur = torch.where(has_cur, torch.exp(m_cur - m_new_safe), torch.zeros_like(m_cur))
            alpha_blk = torch.where(has_any, torch.exp(m_blk_fin - m_new_safe), torch.zeros_like(m_blk_fin))
            z_cur = alpha_cur * z_cur + alpha_blk * z_blk
            o_cur = alpha_cur * o_cur + alpha_blk * o_blk
            m_cur = m_new_safe

        o_fin = o_cur / z_cur.clamp_min(1e-38)
        o_cast = o_fin.to(dtype=orig_dt)
        out_bad = row_v_bad | (~torch.isfinite(o_fin).all(dim=-1, keepdim=True)) | (~torch.isfinite(o_cast).all(dim=-1, keepdim=True)) | (~torch.isfinite(z_cur)) | (z_cur <= 0.0)
        o_fin = torch.where(row_v_bad, torch.full_like(o_fin, float("nan")), o_fin)
        out[:, q0:q1, :, :] = o_fin.reshape(bsz, h_q, ql, d_v).transpose(1, 2).to(dtype=orig_dt)
        best_r = torch.where(out_bad.squeeze(-1), torch.full_like(best_r, float("nan")), best_r)
        best_raw_all[:, :, q0:q1] = best_r.reshape(bsz, h_q, ql)
        row_bad_all[:, :, q0:q1] = out_bad.squeeze(-1).reshape(bsz, h_q, ql)

    zeros_f = torch.zeros((bsz, h_q, t_len), device=dev, dtype=work_dt)
    zeros_i = torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.int64)
    hist = torch.zeros((cfg.extra_page_budget + 1,), device=dev, dtype=torch.int64)
    hist[0] = bsz * h_q * t_len
    cert = (~row_bad_all) & torch.isfinite(best_raw_all) if cfg.compute_certificates else torch.zeros_like(row_bad_all)
    unres = row_bad_all | (~cert)
    stats = AdaptiveAttentionStatsV80(
        argmax_certified=cert,
        row_unresolved=unres,
        best_exact_raw=best_raw_all,
        max_closed_u=torch.full_like(best_raw_all, float("-inf") if cfg.compute_certificates else float("inf")),
        eta_ub=torch.where(unres, torch.ones_like(zeros_f), zeros_f),
        max_closed_spread=torch.where(unres, torch.full_like(zeros_f, float("inf")), zeros_f),
        tv_bound=torch.where(unres, torch.ones_like(zeros_f), zeros_f),
        kl_bound=torch.where(unres, torch.full_like(zeros_f, float("inf")), zeros_f),
        opened_pages=zeros_i,
        opened_histogram=hist,
        histogram_overflow=torch.zeros((), device=dev, dtype=torch.int64),
        total_splits=torch.zeros((), device=dev, dtype=torch.int64),
        total_envelope_evals=torch.zeros((), device=dev, dtype=torch.int64),
    )
    return out, stats


def _fixed_or_beam_baseline_attention_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    seg_start: Tensor,
    seg_end: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    *,
    fb_tree: FixedBeamTreeV80 | None = None,
    dir_bank: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    """Fixed Dyadic `K=1`, Fixed Dyadic `K=9`, and Beam-2 `K=9` baselines with exact V73 parity (`B24`, `B06`, `R2-07`, `R2-08`)."""
    bsz, t_len, h_q, h_kv, d_k, d_v = _validate_qkv_shapes(q, k, v, None, cfg)
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    g_rep = h_q // h_kv
    p_sz = cfg.page_size
    s_tok = cfg.sink_tokens
    w_sz = cfg.window_size
    q_chk = cfg.query_chunk_size
    bw = cfg.beam_width if cfg.routing_mode == "beam_mean_k9" else 0

    if fb_tree is None:
        fb_tree = _build_fixed_beam_tree_v80(k, v, seg_start, seg_end, cfg, dir_bank=dir_bank, key_valid_mask=key_valid_mask)
    lay = fb_tree.layout
    k_tot = fb_tree.k_tot
    nk_res = fb_tree.node_k[:, :, :, k_tot, :]

    k_bhtd = k.transpose(1, 2).contiguous().to(dtype=work_dt)
    v_bhtd = v.transpose(1, 2).contiguous().to(dtype=work_dt)
    if key_valid_mask is not None:
        kv_b = key_valid_mask.view(bsz, 1, t_len, 1)
        k_bhtd = torch.where(kv_b, k_bhtd, torch.zeros_like(k_bhtd))
        v_bhtd = torch.where(kv_b, v_bhtd, torch.zeros_like(v_bhtd))
    q_bhtd = q.transpose(1, 2).contiguous().to(dtype=work_dt)

    out = torch.empty((bsz, t_len, h_q, d_v), device=dev, dtype=orig_dt)
    best_raw_all = torch.full((bsz, h_q, t_len), float("-inf"), device=dev, dtype=work_dt)
    total_splits = torch.zeros((), device=dev, dtype=torch.int64)
    total_evals = torch.zeros((), device=dev, dtype=torch.int64)

    max_loc = w_sz + p_sz - 1
    loc_ar = torch.arange(max_loc, device=dev, dtype=torch.int64).view(1, 1, max_loc)
    sink_ar = torch.arange(s_tok, device=dev, dtype=torch.int64).view(1, 1, s_tok)

    for q0 in range(0, t_len, q_chk):
        q1 = min(t_len, q0 + q_chk)
        ql = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, ql)
        ss_q = seg_start[:, q0:q1]
        st_idx, st_vis, h_sinks, rem_end = _compute_static_dyadic_roots_for_chunk(ss_q, q_pos, cfg, lay)
        q_sub = q_bhtd[:, :, q0:q1, :].view(bsz, h_kv, g_rep, ql, d_k)

        m_cur = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=work_dt)
        z_cur = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=work_dt)
        o_cur = torch.zeros((bsz, h_kv, g_rep, ql, d_v), device=dev, dtype=work_dt)
        best_r = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=work_dt)

        if s_tok > 0:
            s_vis = sink_ar < h_sinks.unsqueeze(-1)
            s_pos = (ss_q.unsqueeze(-1) + sink_ar).clamp(min=0, max=max(0, t_len - 1))
            if key_valid_mask is not None:
                s_vis = s_vis & key_valid_mask.gather(1, s_pos.reshape(bsz, ql * s_tok)).view(bsz, ql, s_tok)
            s_flat = s_pos.reshape(bsz, 1, ql * s_tok, 1)
            ks = k_bhtd.gather(2, s_flat.expand(bsz, h_kv, ql * s_tok, d_k)).view(bsz, h_kv, 1, ql, s_tok, d_k)
            vs = v_bhtd.gather(2, s_flat.expand(bsz, h_kv, ql * s_tok, d_v)).view(bsz, h_kv, 1, ql, s_tok, d_v)
            raw_s = torch.einsum("bhgqd,bhgqsd->bhgqs", q_sub, ks.expand(-1, -1, g_rep, -1, -1, -1))
            sv_exp = s_vis.view(bsz, 1, 1, ql, s_tok).expand(-1, h_kv, g_rep, -1, -1)
            best_r = torch.maximum(best_r, torch.where(sv_exp, raw_s, torch.full_like(raw_s, float("-inf"))).amax(dim=-1))
            m_cur, z_cur, o_cur = _online_softmax_merge(
                m_cur, z_cur, o_cur, raw_s * inv_sqrt_d, vs.expand(-1, -1, g_rep, -1, -1, -1), sv_exp
            )

        loc_pos = rem_end.unsqueeze(-1) + loc_ar
        loc_vis = loc_pos <= q_pos.unsqueeze(-1)
        loc_safe = loc_pos.clamp(min=0, max=max(0, t_len - 1))
        if key_valid_mask is not None:
            loc_vis = loc_vis & key_valid_mask.gather(1, loc_safe.reshape(bsz, ql * max_loc)).view(bsz, ql, max_loc)
        l_flat = loc_safe.reshape(bsz, 1, ql * max_loc, 1)
        kl_w = k_bhtd.gather(2, l_flat.expand(bsz, h_kv, ql * max_loc, d_k)).view(bsz, h_kv, 1, ql, max_loc, d_k)
        vl_w = v_bhtd.gather(2, l_flat.expand(bsz, h_kv, ql * max_loc, d_v)).view(bsz, h_kv, 1, ql, max_loc, d_v)
        raw_l = torch.einsum("bhgqd,bhgqld->bhgql", q_sub, kl_w.expand(-1, -1, g_rep, -1, -1, -1))
        lv_exp = loc_vis.view(bsz, 1, 1, ql, max_loc).expand(-1, h_kv, g_rep, -1, -1)
        best_r = torch.maximum(best_r, torch.where(lv_exp, raw_l, torch.full_like(raw_l, float("-inf"))).amax(dim=-1))
        m_cur, z_cur, o_cur = _online_softmax_merge(
            m_cur, z_cur, o_cur, raw_l * inv_sqrt_d, vl_w.expand(-1, -1, g_rep, -1, -1, -1), lv_exp
        )

        carry_idx = torch.zeros((bsz, h_kv, g_rep, ql, 2 * bw), device=dev, dtype=torch.int64)
        carry_vis = torch.zeros((bsz, h_kv, g_rep, ql, 2 * bw), device=dev, dtype=torch.bool)
        for lvl in range(lay.n_levels - 1, -1, -1):
            si = st_idx[lvl].view(bsz, 1, 1, ql, 3).expand(bsz, h_kv, g_rep, ql, 3)
            sv = st_vis[lvl].view(bsz, 1, 1, ql, 3).expand(bsz, h_kv, g_rep, ql, 3)
            if bw > 0:
                f_idx = torch.cat((carry_idx, si), dim=-1)
                f_vis = torch.cat((carry_vis, sv), dim=-1)
            else:
                f_idx, f_vis = si, sv

            if lvl > 0 and bw > 0:
                rk_f = _gather_kv_node_vec(nk_res, f_idx)
                r_sc = (q_sub.unsqueeze(-2) * rk_f).sum(dim=-1)
                # Exact V73 Beam-2 lowest-frontier-slot tie-breaking (`R2-07`)!
                slot_tie = torch.arange(int(f_idx.size(-1)), device=dev, dtype=torch.int64).view(1, 1, 1, 1, -1).expand_as(f_idx)
                sel_mask, ch_slots, ch_val = stable_select_topw_device_v80(r_sc, slot_tie, f_vis, bw)
                total_evals = total_evals + f_vis.to(dtype=torch.int64).sum()
                total_splits = total_splits + sel_mask.to(dtype=torch.int64).sum()
                emit_vis = f_vis & (~sel_mask)
                sn_idx = f_idx.gather(-1, ch_slots).reshape(bsz, -1)
                lc = fb_tree.node_left.gather(1, sn_idx).reshape(bsz, h_kv, g_rep, ql, bw)
                rc = fb_tree.node_right.gather(1, sn_idx).reshape(bsz, h_kv, g_rep, ql, bw)
                carry_idx = torch.cat((lc, rc), dim=-1)
                carry_vis = torch.cat((ch_val, ch_val), dim=-1)
            else:
                emit_vis = f_vis

            c_f = int(f_idx.size(-1))
            flat_n = f_idx.reshape(bsz, h_kv, g_rep * ql * c_f)
            gk = fb_tree.node_k.gather(2, flat_n.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, k_tot + 1, d_k)).reshape(
                bsz, h_kv, g_rep, ql, c_f * (k_tot + 1), d_k
            )
            gv = fb_tree.node_v.gather(2, flat_n.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, k_tot + 1, d_v)).reshape(
                bsz, h_kv, g_rep, ql, c_f * (k_tot + 1), d_v
            )
            gc = fb_tree.node_cnt.gather(2, flat_n.unsqueeze(-1).expand(-1, -1, -1, k_tot + 1)).reshape(
                bsz, h_kv, g_rep, ql, c_f * (k_tot + 1)
            )
            gvis = emit_vis.unsqueeze(-1).expand(-1, -1, -1, -1, -1, k_tot + 1).reshape(
                bsz, h_kv, g_rep, ql, c_f * (k_tot + 1)
            ) & (gc > 0.0)
            g_raw = torch.einsum("bhgqd,bhgqcd->bhgqc", q_sub, gk)
            # Post-max-shift multiplicative multiplicity (`B06`, `R3-04`: zero-count masked slots excluded!)
            m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, g_raw * inv_sqrt_d, gv, gvis, mult_weights=gc)

        o_fin = (o_cur / z_cur.clamp_min(1e-38)).reshape(bsz, h_q, ql, d_v).transpose(1, 2)
        out[:, q0:q1, :, :] = o_fin.to(dtype=orig_dt)
        best_raw_all[:, :, q0:q1] = best_r.reshape(bsz, h_q, ql)

    zeros_i = torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.int64)
    hist = torch.zeros((cfg.extra_page_budget + 1,), device=dev, dtype=torch.int64)
    hist[0] = bsz * h_q * t_len
    stats = AdaptiveAttentionStatsV80(
        argmax_certified=torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.bool),
        row_unresolved=torch.ones((bsz, h_q, t_len), device=dev, dtype=torch.bool),
        best_exact_raw=best_raw_all,
        max_closed_u=torch.full_like(best_raw_all, float("inf")),
        eta_ub=torch.ones((bsz, h_q, t_len), device=dev, dtype=work_dt),
        max_closed_spread=torch.full_like(best_raw_all, float("inf")),
        tv_bound=torch.ones((bsz, h_q, t_len), device=dev, dtype=work_dt),
        kl_bound=torch.full_like(best_raw_all, float("inf")),
        opened_pages=zeros_i,
        opened_histogram=hist,
        histogram_overflow=torch.zeros((), device=dev, dtype=torch.int64),
        total_splits=total_splits,
        total_envelope_evals=total_evals,
    )
    return out, stats


def adaptive_dyadic_attention_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    *,
    doc_ids: Tensor | None = None,
    tree: AdaptiveEnvelopeTreeV80 | None = None,
    key_valid_mask: Tensor | None = None,
    dir_bank: Tensor | None = None,
    _internal_segs: tuple[Tensor, Tensor] | None = None,
    _internal_fb_tree: FixedBeamTreeV80 | None = None,
    _trust_internal_tree: bool = False,
) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    """Chord v8.0 GPU-Native Adaptive Query-Dependent Dyadic Attention (`O(T log T + T * B_open)`)."""
    bsz, t_len, h_q, h_kv, d_k, d_v = _validate_qkv_shapes(q, k, v, doc_ids, cfg)
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    if key_valid_mask is not None:
        if tuple(key_valid_mask.shape) != (bsz, t_len) or key_valid_mask.dtype != torch.bool or key_valid_mask.device != dev:
            raise ValueError(f"key_valid_mask must be bool tensor ({bsz}, {t_len}) on {dev}")
    # Preserve document continuity strictly via `doc_ids` (NEVER split documents on interior `key_valid_mask` `R2-06`!)
    if _internal_segs is not None:
        seg_start, seg_end = _internal_segs
    else:
        seg_start, seg_end = compute_doc_runs_device_v80(bsz, t_len, dev, doc_ids)

    if t_len == 0:
        empty_o = torch.empty((bsz, 0, h_q, d_v), device=dev, dtype=orig_dt)
        empty_b = torch.empty((bsz, h_q, 0), device=dev, dtype=torch.bool)
        empty_f = torch.empty((bsz, h_q, 0), device=dev, dtype=work_dt)
        empty_i = torch.empty((bsz, h_q, 0), device=dev, dtype=torch.int64)
        hist = torch.zeros((cfg.extra_page_budget + 1,), device=dev, dtype=torch.int64)
        return empty_o, AdaptiveAttentionStatsV80(
            argmax_certified=empty_b,
            row_unresolved=empty_b,
            best_exact_raw=empty_f,
            max_closed_u=empty_f,
            eta_ub=empty_f,
            max_closed_spread=empty_f,
            tv_bound=empty_f,
            kl_bound=empty_f,
            opened_pages=empty_i,
            opened_histogram=hist,
            histogram_overflow=torch.zeros((), device=dev, dtype=torch.int64),
            total_splits=torch.zeros((), device=dev, dtype=torch.int64),
            total_envelope_evals=torch.zeros((), device=dev, dtype=torch.int64),
        )

    with _no_autocast_ctx(dev):
        if cfg.routing_mode == "dense_exact":
            return _dense_causal_attention_tiled_v80(q, k, v, seg_start, cfg, key_valid_mask=key_valid_mask)
        if cfg.routing_mode in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
            return _fixed_or_beam_baseline_attention_v80(
                q, k, v, seg_start, seg_end, cfg, fb_tree=_internal_fb_tree, dir_bank=dir_bank, key_valid_mask=key_valid_mask
            )

        if tree is not None:
            _validate_external_tree_v80(
                tree,
                k,
                v,
                seg_start,
                seg_end,
                cfg,
                doc_ids=doc_ids,
                key_valid_mask=key_valid_mask,
                trust_internal_tree=_trust_internal_tree,
            )
            env_tree = tree
            lay = tree.layout
        else:
            lay = compute_adaptive_tree_layout_v80(t_len, cfg)
            env_tree = build_adaptive_envelope_tree_v80(k, v, seg_start, seg_end, cfg, lay, key_valid_mask=key_valid_mask)

        return _adaptive_dyadic_attention_body_v80(
            q, k, v, seg_start, cfg, env_tree, lay, key_valid_mask=key_valid_mask
        )


def _adaptive_dyadic_attention_body_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    seg_start: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    env_tree: AdaptiveEnvelopeTreeV80,
    lay: AdaptiveTreeLayoutV80,
    *,
    key_valid_mask: Tensor | None = None,
) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    bsz, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv, d_v = int(k.size(2)), int(v.size(3))
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    eps_w = float(torch.finfo(work_dt).eps)
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    c_dot, _, tiny_pad = _rounding_consts(work_dt, d_k)
    g_rep = h_q // h_kv
    p_sz = cfg.page_size
    s_tok = cfg.sink_tokens
    w_sz = cfg.window_size
    q_chk = cfg.query_chunk_size
    b_open = cfg.extra_page_budget
    rot_eff = min(cfg.rotary_dim, d_k)
    use_pair = (cfg.envelope_mode == "box_ball_pair") and (env_tree.node_pair_rho is not None) and (rot_eff >= 2)

    k_bhtd = k.transpose(1, 2).contiguous().to(dtype=work_dt)
    v_bhtd = v.transpose(1, 2).contiguous().to(dtype=work_dt)
    if key_valid_mask is not None:
        kv_b = key_valid_mask.view(bsz, 1, t_len, 1)
        k_bhtd = torch.where(kv_b, k_bhtd, torch.zeros_like(k_bhtd))
        v_bhtd = torch.where(kv_b, v_bhtd, torch.zeros_like(v_bhtd))
    q_bhtd = q.transpose(1, 2).contiguous().to(dtype=work_dt)

    out = torch.empty((bsz, t_len, h_q, d_v), device=dev, dtype=orig_dt)
    cert_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.bool)
    unres_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.bool)
    best_all = torch.full((bsz, h_q, t_len), float("-inf"), device=dev, dtype=work_dt)
    max_cu_all = torch.full((bsz, h_q, t_len), float("-inf"), device=dev, dtype=work_dt)
    eta_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=work_dt)
    spread_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=work_dt)
    tv_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=work_dt)
    kl_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=work_dt)
    opens_all = torch.zeros((bsz, h_q, t_len), device=dev, dtype=torch.int64)
    hist = torch.zeros((b_open + 1,), device=dev, dtype=torch.int64)
    hist_ovf = torch.zeros((), device=dev, dtype=torch.int64)
    total_splits = torch.zeros((), device=dev, dtype=torch.int64)
    total_evals = torch.zeros((), device=dev, dtype=torch.int64)

    max_loc = w_sz + p_sz - 1
    loc_ar = torch.arange(max_loc, device=dev, dtype=torch.int64).view(1, 1, max_loc)
    sink_ar = torch.arange(s_tok, device=dev, dtype=torch.int64).view(1, 1, s_tok)
    page_ar = torch.arange(p_sz, device=dev, dtype=torch.int64)

    for q0 in range(0, t_len, q_chk):
        q1 = min(t_len, q0 + q_chk)
        ql = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, ql)
        ss_q = seg_start[:, q0:q1]
        st_idx, st_vis, h_sinks, rem_end = _compute_static_dyadic_roots_for_chunk(ss_q, q_pos, cfg, lay)

        q_sub = q_bhtd[:, :, q0:q1, :].view(bsz, h_kv, g_rep, ql, d_k)
        q_norm_ub = _safe_l2_norm_ub(q_sub, dim=-1).to(dtype=work_dt)
        q_pnorm_ub = _rotary_pair_norms_ub(q_sub, rot_eff, cfg.rope_layout).to(dtype=work_dt) if use_pair else None

        m_cur = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=work_dt)
        z_cur = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=work_dt)
        o_cur = torch.zeros((bsz, h_kv, g_rep, ql, d_v), device=dev, dtype=work_dt)

        best_raw_lb = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=work_dt)
        max_closed_u = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=work_dt)
        max_spread = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=work_dt)
        log_h_m = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=work_dt)
        log_h_s = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=work_dt)
        row_bad = ~torch.isfinite(q_sub).all(dim=-1)
        row_opens = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.int64)

        # Step A1: Direct Sinks [seg_start, seg_start + h) (`B02`, `B05`, `R2-06`)
        if s_tok > 0:
            s_vis = sink_ar < h_sinks.unsqueeze(-1)
            s_pos = (ss_q.unsqueeze(-1) + sink_ar).clamp(min=0, max=max(0, t_len - 1))
            if key_valid_mask is not None:
                s_vis = s_vis & key_valid_mask.gather(1, s_pos.reshape(bsz, ql * s_tok)).view(bsz, ql, s_tok)
            s_flat = s_pos.reshape(bsz, 1, ql * s_tok, 1)
            ks = k_bhtd.gather(2, s_flat.expand(bsz, h_kv, ql * s_tok, d_k)).view(bsz, h_kv, 1, ql, s_tok, d_k).expand(-1, -1, g_rep, -1, -1, -1)
            vs = v_bhtd.gather(2, s_flat.expand(bsz, h_kv, ql * s_tok, d_v)).view(bsz, h_kv, 1, ql, s_tok, d_v).expand(-1, -1, g_rep, -1, -1, -1)
            sv_exp = s_vis.view(bsz, 1, 1, ql, s_tok).expand(-1, h_kv, g_rep, -1, -1)
            raw_s, raw_s_lb, s_kbad = _exact_dot_and_lb(q_sub, ks, sv_exp, c_dot, tiny_pad)
            s_vbad = (sv_exp & (~torch.isfinite(vs).all(dim=-1))).any(dim=-1)
            row_bad = row_bad | s_kbad | s_vbad
            best_raw_lb = torch.maximum(best_raw_lb, raw_s_lb.amax(dim=-1))
            m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw_s * inv_sqrt_d, vs, sv_exp)

        # Step A2: Exact Local Window [rem_end, q_pos] (`B02`, `B05`, `R2-06`)
        loc_pos = rem_end.unsqueeze(-1) + loc_ar
        loc_vis = loc_pos <= q_pos.unsqueeze(-1)
        loc_safe = loc_pos.clamp(min=0, max=max(0, t_len - 1))
        if key_valid_mask is not None:
            loc_vis = loc_vis & key_valid_mask.gather(1, loc_safe.reshape(bsz, ql * max_loc)).view(bsz, ql, max_loc)
        l_flat = loc_safe.reshape(bsz, 1, ql * max_loc, 1)
        kl_w = k_bhtd.gather(2, l_flat.expand(bsz, h_kv, ql * max_loc, d_k)).view(bsz, h_kv, 1, ql, max_loc, d_k).expand(-1, -1, g_rep, -1, -1, -1)
        vl_w = v_bhtd.gather(2, l_flat.expand(bsz, h_kv, ql * max_loc, d_v)).view(bsz, h_kv, 1, ql, max_loc, d_v).expand(-1, -1, g_rep, -1, -1, -1)
        lv_exp = loc_vis.view(bsz, 1, 1, ql, max_loc).expand(-1, h_kv, g_rep, -1, -1)
        raw_l, raw_l_lb, l_kbad = _exact_dot_and_lb(q_sub, kl_w, lv_exp, c_dot, tiny_pad)
        l_vbad = (lv_exp & (~torch.isfinite(vl_w).all(dim=-1))).any(dim=-1)
        row_bad = row_bad | l_kbad | l_vbad
        best_raw_lb = torch.maximum(best_raw_lb, raw_l_lb.amax(dim=-1))
        m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw_l * inv_sqrt_d, vl_w, lv_exp)

        # Step B: Top-Down Level-by-Level Exact-Envelope Adaptive Refinement (`j = L-1 .. 0`)
        carry_idx = torch.zeros((bsz, h_kv, g_rep, ql, 0), device=dev, dtype=torch.int64)
        carry_vis = torch.zeros((bsz, h_kv, g_rep, ql, 0), device=dev, dtype=torch.bool)
        carry_l = torch.full((bsz, h_kv, g_rep, ql, 0), float("-inf"), device=dev, dtype=work_dt)
        carry_u = torch.full((bsz, h_kv, g_rep, ql, 0), float("inf"), device=dev, dtype=work_dt)

        for lvl in range(lay.n_levels - 1, -1, -1):
            q_j = lay.level_quotas[lvl]

            si = st_idx[lvl].view(bsz, 1, 1, ql, 3).expand(bsz, h_kv, g_rep, ql, 3)
            sv = st_vis[lvl].view(bsz, 1, 1, ql, 3).expand(bsz, h_kv, g_rep, ql, 3)
            st_l = torch.full((bsz, h_kv, g_rep, ql, 3), float("-inf"), device=dev, dtype=work_dt)
            st_u = torch.full((bsz, h_kv, g_rep, ql, 3), float("inf"), device=dev, dtype=work_dt)

            if int(carry_idx.size(-1)) > 0:
                f_idx = torch.cat((carry_idx, si), dim=-1)
                f_vis = torch.cat((carry_vis, sv), dim=-1)
                p_l = torch.cat((carry_l, st_l), dim=-1)
                p_u = torch.cat((carry_u, st_u), dim=-1)
            else:
                f_idx, f_vis, p_l, p_u = si, sv, st_l, st_u

            cnt_f = env_tree.node_count.gather(1, f_idx.reshape(bsz, -1)).reshape(f_idx.shape)
            f_vis = f_vis & (cnt_f > 0.0)

            u_f, l_f, mdot_f, mv_f, fin_f = score_envelopes_device_v80(
                q_sub, q_norm_ub, q_pnorm_ub, env_tree, f_idx, f_vis, p_l, p_u
            )
            total_evals = total_evals + f_vis.to(dtype=torch.int64).sum()
            row_bad = row_bad | (f_vis & (~fin_f)).any(dim=-1)

            ns_f = env_tree.node_start.gather(1, f_idx.reshape(bsz, -1)).reshape(f_idx.shape)
            # Safe pruning uses conservative `best_raw_lb` (`B02`/`B03`: NEVER prunes tied or superior keys!)
            elig = f_vis & (u_f >= best_raw_lb.unsqueeze(-1)) if cfg.use_safe_threshold_prune else f_vis
            sel_mask, ch_slots, ch_val = stable_select_topw_device_v80(u_f, ns_f, elig, q_j)
            closed_vis = f_vis & (~sel_mask)

            # Finalize closed cells ONCE using POST-MAX-SHIFT multiplicative `cnt_f` (`B06`, `R2-06`)!
            row_bad = row_bad | (closed_vis & (~torch.isfinite(mv_f).all(dim=-1))).any(dim=-1)
            m_cur, z_cur, o_cur = _online_softmax_merge(
                m_cur, z_cur, o_cur, mdot_f * inv_sqrt_d, mv_f, closed_vis, mult_weights=cnt_f
            )

            if cfg.compute_certificates:
                cu_vals = torch.where(closed_vis, u_f, torch.full_like(u_f, float("-inf")))
                max_closed_u = torch.maximum(max_closed_u, cu_vals.amax(dim=-1))
                sp_vals = torch.where(
                    closed_vis & fin_f,
                    (u_f - l_f).clamp_min(0.0) * inv_sqrt_d,
                    torch.where(closed_vis, torch.full_like(u_f, float("inf")), torch.zeros_like(u_f)),
                )
                max_spread = torch.maximum(max_spread, sp_vals.amax(dim=-1))

                # Stable post-max-shift multiplicative accumulation of H = sum_{closed u} |u| * exp(U_u / sqrt(d)) (`B06`)
                uh_scaled = torch.where(closed_vis & fin_f, u_f * inv_sqrt_d, torch.full_like(u_f, float("-inf")))
                has_cl = (closed_vis & fin_f).any(dim=-1)
                uh_mx = uh_scaled.amax(dim=-1)
                uh_mx_safe = torch.where(has_cl & torch.isfinite(uh_mx), uh_mx, torch.zeros_like(uh_mx))
                uh_sum = torch.where(
                    closed_vis & fin_f,
                    cnt_f * torch.exp(uh_scaled - uh_mx_safe.unsqueeze(-1)),
                    torch.zeros_like(uh_scaled),
                ).sum(dim=-1)
                has_prev = log_h_s > 0.0
                hm_new = torch.where(
                    has_prev & has_cl,
                    torch.maximum(log_h_m, uh_mx_safe),
                    torch.where(has_cl, uh_mx_safe, log_h_m),
                )
                hm_safe = torch.where(torch.isfinite(hm_new), hm_new, torch.zeros_like(hm_new))
                log_h_s = (
                    torch.where(has_prev, torch.exp(log_h_m - hm_safe), torch.zeros_like(log_h_m)) * log_h_s
                    + torch.where(has_cl, torch.exp(uh_mx_safe - hm_safe), torch.zeros_like(uh_mx_safe)) * uh_sum
                )
                log_h_m = hm_safe

            if lvl > 0:
                total_splits = total_splits + sel_mask.to(dtype=torch.int64).sum()
                if q_j > 0:
                    sn_idx = f_idx.gather(-1, ch_slots)
                    flat_sn = sn_idx.reshape(bsz, -1)
                    lc = env_tree.node_left_child.gather(1, flat_sn).reshape(bsz, h_kv, g_rep, ql, q_j)
                    rc = env_tree.node_right_child.gather(1, flat_sn).reshape(bsz, h_kv, g_rep, ql, q_j)
                    ch_l = l_f.gather(-1, ch_slots)
                    ch_u = u_f.gather(-1, ch_slots)
                    carry_idx = torch.cat((lc, rc), dim=-1)
                    carry_vis = torch.cat((ch_val, ch_val), dim=-1)
                    carry_l = torch.cat((ch_l, ch_l), dim=-1)
                    carry_u = torch.cat((ch_u, ch_u), dim=-1)
                else:
                    carry_idx = torch.zeros((bsz, h_kv, g_rep, ql, 0), device=dev, dtype=torch.int64)
                    carry_vis = torch.zeros((bsz, h_kv, g_rep, ql, 0), device=dev, dtype=torch.bool)
                    carry_l = torch.full((bsz, h_kv, g_rep, ql, 0), float("-inf"), device=dev, dtype=work_dt)
                    carry_u = torch.full((bsz, h_kv, g_rep, ql, 0), float("inf"), device=dev, dtype=work_dt)
            else:
                row_opens = sel_mask.to(dtype=torch.int64).sum(dim=-1)
                if b_open > 0:
                    op_nodes = f_idx.gather(-1, ch_slots)
                    op_starts = env_tree.node_start.gather(1, op_nodes.reshape(bsz, -1)).reshape(
                        bsz, h_kv, g_rep, ql, b_open
                    )
                    tok_pos = (op_starts.unsqueeze(-1) + page_ar.view(1, 1, 1, 1, 1, p_sz)).clamp(
                        min=0, max=max(0, t_len - 1)
                    )
                    tok_vis = ch_val.unsqueeze(-1).expand(-1, -1, -1, -1, -1, p_sz).reshape(
                        bsz, h_kv, g_rep, ql, b_open * p_sz
                    )
                    if key_valid_mask is not None:
                        kv_op = key_valid_mask.gather(1, tok_pos.reshape(bsz, -1)).reshape(tok_vis.shape)
                        tok_vis = tok_vis & kv_op
                    t_flat = tok_pos.reshape(bsz, h_kv, g_rep * ql * b_open * p_sz, 1)
                    k_op = k_bhtd.gather(2, t_flat.expand(-1, -1, -1, d_k)).reshape(
                        bsz, h_kv, g_rep, ql, b_open * p_sz, d_k
                    )
                    v_op = v_bhtd.gather(2, t_flat.expand(-1, -1, -1, d_v)).reshape(
                        bsz, h_kv, g_rep, ql, b_open * p_sz, d_v
                    )
                    raw_op, raw_op_lb, op_kbad = _exact_dot_and_lb(q_sub, k_op, tok_vis, c_dot, tiny_pad)
                    op_vbad = (tok_vis & (~torch.isfinite(v_op).all(dim=-1))).any(dim=-1)
                    row_bad = row_bad | op_kbad | op_vbad
                    best_raw_lb = torch.maximum(best_raw_lb, raw_op_lb.amax(dim=-1))
                    m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw_op * inv_sqrt_d, v_op, tok_vis)

        # Finalize output & validate output/accumulator finiteness (`B04`, `B05`)
        o_work = o_cur / z_cur.clamp_min(1e-38)
        o_cast = o_work.to(dtype=orig_dt)
        acc_bad = (
            (~torch.isfinite(z_cur.squeeze(-1)))
            | (z_cur.squeeze(-1) <= 0.0)
            | (~torch.isfinite(o_work).all(dim=-1))
            | (~torch.isfinite(o_cast).all(dim=-1))
        )
        row_bad = row_bad | acc_bad
        out[:, q0:q1, :, :] = o_cast.reshape(bsz, h_q, ql, d_v).transpose(1, 2)

        best_h = best_raw_lb.reshape(bsz, h_q, ql)
        bad_h = row_bad.reshape(bsz, h_q, ql)
        opens_h = row_opens.reshape(bsz, h_q, ql)
        best_all[:, :, q0:q1] = best_h
        opens_all[:, :, q0:q1] = opens_h

        # Track overflow explicitly before histogram scatter (`B12`)
        flat_op = opens_h.reshape(-1)
        ovf_mask = (flat_op < 0) | (flat_op > b_open)
        hist_ovf = hist_ovf + ovf_mask.to(dtype=torch.int64).sum()
        in_rng = (~ovf_mask).to(dtype=torch.int64)
        hist.scatter_add_(0, flat_op.clamp(min=0, max=b_open), in_rng)

        if cfg.compute_certificates:
            mcu_h = max_closed_u.reshape(bsz, h_q, ql)
            max_cu_all[:, :, q0:q1] = mcu_h
            cert_h = (~bad_h) & torch.isfinite(best_h) & (mcu_h < best_h)
            cert_all[:, :, q0:q1] = cert_h
            # Uncertified rows MUST remain unresolved (`R2-03`)!
            unres_all[:, :, q0:q1] = bad_h | (~cert_h)

            log_z0 = m_cur.squeeze(-1) + torch.log(z_cur.squeeze(-1).clamp_min(1e-38))
            has_h = log_h_s > 0.0
            log_h_val = log_h_m + torch.log(log_h_s.clamp_min(1e-38))
            eta_raw = torch.where(
                has_h,
                torch.exp((log_h_val - log_z0).clamp(min=-80.0, max=80.0)) * (1.0 + 8.0 * eps_w),
                torch.zeros_like(log_z0),
            )
            eta_c = torch.where(row_bad, torch.ones_like(eta_raw), eta_raw.clamp(min=0.0, max=1.0))
            sp_c = torch.where(row_bad, torch.full_like(max_spread, float("inf")), max_spread * (1.0 + 4.0 * eps_w))
            # Cancellation-free `-expm1(-delta)` with conservative outward rounding (`R2-03`)!
            one_minus_exp = -torch.expm1(-sp_c.clamp(min=0.0, max=80.0))
            tv_raw = (eta_c * one_minus_exp * (1.0 + 4.0 * eps_w)).clamp(min=0.0, max=1.0)
            tv_c = torch.where(row_bad, torch.ones_like(eta_c), tv_raw)
            kl_raw = torch.minimum(eta_c * sp_c, 2.0 * sp_c * tv_c) * (1.0 + 4.0 * eps_w)
            kl_c = torch.where(row_bad, torch.full_like(eta_c, float("inf")), kl_raw)

            eta_all[:, :, q0:q1] = eta_c.reshape(bsz, h_q, ql)
            spread_all[:, :, q0:q1] = sp_c.reshape(bsz, h_q, ql)
            tv_all[:, :, q0:q1] = tv_c.reshape(bsz, h_q, ql)
            kl_all[:, :, q0:q1] = kl_c.reshape(bsz, h_q, ql)
        else:
            # Disabled certificates MUST NEVER report argmax_certified=True or 0 error (`B04`)!
            max_cu_all[:, :, q0:q1] = float("inf")
            unres_all[:, :, q0:q1] = True
            cert_all[:, :, q0:q1] = False
            eta_all[:, :, q0:q1] = 1.0
            spread_all[:, :, q0:q1] = float("inf")
            tv_all[:, :, q0:q1] = 1.0
            kl_all[:, :, q0:q1] = float("inf")

    stats = AdaptiveAttentionStatsV80(
        argmax_certified=cert_all,
        row_unresolved=unres_all,
        best_exact_raw=best_all,
        max_closed_u=max_cu_all,
        eta_ub=eta_all,
        max_closed_spread=spread_all,
        tv_bound=tv_all,
        kl_bound=kl_all,
        opened_pages=opens_all,
        opened_histogram=hist,
        histogram_overflow=hist_ovf,
        total_splits=total_splits,
        total_envelope_evals=total_evals,
    )
    return out, stats


# ============================================================================
# SECTION 5: True Incremental Decode Cache for ALL 5 Arms + Multi-Doc Runs (`B09`, `B10`, `B25`)
# ============================================================================


class AdaptiveDyadicDecodeCacheV80:
    """Preallocated GPU incremental decode cache supporting ALL 5 arms & multi-document resets (`B09`, `B10`, `B25`).

    - Allocates ONLY the buffers required by `cfg.routing_mode` (zero wasted envelope buffers in
      dense/fixed/beam arms!).
    - Transactional pre-mutation validation (invalid calls NEVER mutate `cur_len` or buffers!).
    - Supports multi-document packed runs via `doc_ids` in `prefill_init` and `doc_id` in `decode_step`.
    - True `O(log T)` incremental carry-chain decode for `adaptive_envelope`, `fixed_dyadic_k1`,
      `fixed_dyadic_k9`, and `beam_mean_k9` (ZERO prefix rebuilds!).
    """

    def __init__(
        self,
        bsz: int,
        max_seqlen: int,
        h_q: int,
        h_kv: int,
        d_k: int,
        d_v: int,
        cfg: AdaptiveDyadicConfigV80,
        *,
        device: torch.device,
        dtype: torch.dtype,
        dir_bank: Tensor | None = None,
    ) -> None:
        self.bsz = _validate_int_strict(bsz, "bsz", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        self.max_seqlen = _validate_int_strict(max_seqlen, "max_seqlen", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        self.h_q = _validate_int_strict(h_q, "h_q", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        self.h_kv = _validate_int_strict(h_kv, "h_kv", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        if self.h_q % self.h_kv != 0:
            raise ValueError(f"h_q ({h_q}) must be divisible by h_kv ({h_kv})")
        self.d_k = _validate_int_strict(d_k, "d_k", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        self.d_v = _validate_int_strict(d_v, "d_v", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        if not dtype.is_floating_point:
            raise ValueError(f"dtype must be floating-point, got {dtype}")
        if cfg.envelope_mode == "box_ball_pair" and cfg.rotary_dim > 0 and (min(cfg.rotary_dim, d_k) % 2 != 0):
            raise ValueError(f"Effective rotary_dim must be even, got min({cfg.rotary_dim}, {d_k})")

        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.work_dt = torch.float64 if dtype == torch.float64 else torch.float32
        self.layout = compute_adaptive_tree_layout_v80(max_seqlen, cfg)
        self.cur_len: int = 0
        self._total_closures_t = torch.zeros((), device=device, dtype=torch.int64)
        self.rot_eff = min(cfg.rotary_dim, d_k)
        self.use_pair = (cfg.routing_mode == "adaptive_envelope") and (cfg.envelope_mode == "box_ball_pair") and (self.rot_eff >= 2)

        # Raw KV storage [B, H_kv, max_seq, D] (allocated for all arms)
        self.k_cache = torch.zeros((bsz, h_kv, max_seqlen, d_k), device=device, dtype=dtype)
        self.v_cache = torch.zeros((bsz, h_kv, max_seqlen, d_v), device=device, dtype=dtype)
        self.key_valid_cache = torch.ones((bsz, max_seqlen), device=device, dtype=torch.bool)
        self.has_key_mask: bool = False
        # Per-batch contiguous run state (`B09`: supports multi-document transitions!)
        self.doc_id_cache = torch.zeros((bsz, max_seqlen), device=device, dtype=torch.int64)
        self.run_start = torch.zeros((bsz,), device=device, dtype=torch.int64)
        self.has_doc_state: bool = False
        self.decode_hist = torch.zeros((cfg.extra_page_budget + 1,), device=device, dtype=torch.int64)

        m_cap = self.layout.total_slots
        self.node_start = torch.zeros((bsz, m_cap), device=device, dtype=torch.int64) if cfg.routing_mode != "dense_exact" else None
        self.node_valid = torch.zeros((bsz, m_cap), device=device, dtype=torch.bool) if cfg.routing_mode != "dense_exact" else None
        self.node_left = torch.zeros((bsz, m_cap), device=device, dtype=torch.int64) if cfg.routing_mode != "dense_exact" else None
        self.node_right = torch.zeros((bsz, m_cap), device=device, dtype=torch.int64) if cfg.routing_mode != "dense_exact" else None

        # Arm-specific arena allocation (`B25`: zero wasted envelope storage in nonadaptive arms!)
        self.node_lo: Tensor | None = None
        self.node_hi: Tensor | None = None
        self.node_mean_k: Tensor | None = None
        self.node_mean_v: Tensor | None = None
        self.node_rad: Tensor | None = None
        self.node_pair_rho: Tensor | None = None
        self.node_fin: Tensor | None = None
        self.node_count: Tensor | None = None

        self.fb_k_tot: int = 0
        self.fb_dir_bank: Tensor | None = None
        self.fb_node_k: Tensor | None = None
        self.fb_node_v: Tensor | None = None
        self.fb_node_cnt: Tensor | None = None
        self.fb_node_pidx: Tensor | None = None
        self.fb_node_pdist: Tensor | None = None

        if cfg.routing_mode == "adaptive_envelope":
            self.node_lo = torch.zeros((bsz, h_kv, m_cap, d_k), device=device, dtype=dtype)
            self.node_hi = torch.zeros((bsz, h_kv, m_cap, d_k), device=device, dtype=dtype)
            self.node_mean_k = torch.zeros((bsz, h_kv, m_cap, d_k), device=device, dtype=self.work_dt)
            self.node_mean_v = torch.zeros((bsz, h_kv, m_cap, d_v), device=device, dtype=self.work_dt)
            self.node_rad = torch.zeros((bsz, h_kv, m_cap), device=device, dtype=self.work_dt)
            self.node_pair_rho = (
                torch.zeros((bsz, h_kv, m_cap, self.rot_eff // 2), device=device, dtype=self.work_dt)
                if self.use_pair
                else None
            )
            self.node_fin = torch.ones((bsz, h_kv, m_cap), device=device, dtype=torch.bool)
            self.node_count = torch.zeros((bsz, m_cap), device=device, dtype=self.work_dt)
        elif cfg.routing_mode in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
            is_k9 = cfg.routing_mode in ("fixed_dyadic_k9", "beam_mean_k9")
            k_dir = (cfg.num_dir_inv + cfg.num_dir_full) if is_k9 else 0
            self.fb_k_tot = 1 + k_dir
            if k_dir > 0:
                if dir_bank is not None:
                    if tuple(dir_bank.shape) != (h_kv, k_dir, d_k) or dir_bank.device != device:
                        raise ValueError(f"dir_bank must have shape ({h_kv}, {k_dir}, {d_k}) on {device}")
                    self.fb_dir_bank = dir_bank.to(dtype=self.work_dt)
                else:
                    self.fb_dir_bank = _build_default_dir_bank_device(h_kv, d_k, cfg, device, self.work_dt)
            self.fb_node_k = torch.zeros((bsz, h_kv, m_cap, self.fb_k_tot + 1, d_k), device=device, dtype=self.work_dt)
            self.fb_node_v = torch.zeros((bsz, h_kv, m_cap, self.fb_k_tot + 1, d_v), device=device, dtype=self.work_dt)
            self.fb_node_cnt = torch.ones((bsz, h_kv, m_cap, self.fb_k_tot + 1), device=device, dtype=self.work_dt)
            self.fb_node_pidx = torch.zeros((bsz, h_kv, m_cap, self.fb_k_tot), device=device, dtype=torch.int64)
            self.fb_node_pdist = torch.zeros((bsz, h_kv, m_cap, self.fb_k_tot), device=device, dtype=self.work_dt)

    @property
    def total_closures(self) -> int:
        """Total leaf + parent carry-chain closures executed during decode (`R2-08`, zero sync inside decode!)."""
        return 0 if _is_fake_mode_active() else int(self._total_closures_t.item())

    def _reset_metrics_and_valid(self) -> None:
        self.cur_len = 0
        self._total_closures_t.zero_()
        self.has_doc_state = False
        self.has_key_mask = False
        self.key_valid_cache.fill_(True)
        self.decode_hist.zero_()
        self.run_start.zero_()
        if self.node_valid is not None:
            self.node_valid.zero_()
        if self.node_count is not None:
            self.node_count.zero_()

    def _as_adaptive_tree(self, seg_s: Tensor, seg_e: Tensor, k_ref: Tensor, v_ref: Tensor) -> AdaptiveEnvelopeTreeV80:
        assert self.node_lo is not None and self.node_hi is not None and self.node_mean_k is not None
        assert self.node_mean_v is not None and self.node_rad is not None and self.node_fin is not None and self.node_count is not None
        assert self.node_start is not None and self.node_valid is not None and self.node_left is not None and self.node_right is not None
        return AdaptiveEnvelopeTreeV80(
            layout=self.layout,
            cfg=self.cfg,
            node_lo=self.node_lo,
            node_hi=self.node_hi,
            node_mean_k=self.node_mean_k,
            node_mean_v=self.node_mean_v,
            node_rad=self.node_rad,
            node_pair_rho=self.node_pair_rho,
            node_fin=self.node_fin,
            node_count=self.node_count,
            node_start=self.node_start,
            node_valid=self.node_valid,
            node_left_child=self.node_left,
            node_right_child=self.node_right,
            built_seqlen=int(k_ref.size(1)),
            built_bsz=self.bsz,
            built_h_kv=self.h_kv,
            built_d_k=self.d_k,
            built_d_v=self.d_v,
            built_dtype=self.dtype,
            built_device=self.device,
            k_sig=_tensor_sig(k_ref),
            k_ref=weakref.ref(k_ref),
            v_sig=_tensor_sig(v_ref),
            v_ref=weakref.ref(v_ref),
            doc_prov=("internal_decode", self.bsz, int(k_ref.size(1)), None, None),
            seg_is_inference=bool(seg_s.is_inference() or seg_e.is_inference()),
            key_valid_sig=None,
            key_valid_ref=None,
            policy_hash_str=self.cfg.policy_hash(),
        )

    def _validate_step_tensors(self, q: Tensor, k: Tensor, v: Tensor, expected_t: int | None) -> int:
        b, t, hq, hkv, dk, dv = _validate_qkv_shapes(q, k, v, None, self.cfg)
        if (b, hq, hkv, dk, dv) != (self.bsz, self.h_q, self.h_kv, self.d_k, self.d_v):
            raise ValueError(
                f"Cache tensor shape mismatch: expected ({self.bsz}, T, {self.h_q}/{self.h_kv}, {self.d_k}/{self.d_v}), "
                f"got ({b}, {t}, {hq}/{hkv}, {dk}/{dv})"
            )
        if q.device != self.device or q.dtype != self.dtype or k.dtype != self.dtype or v.dtype != self.dtype:
            raise ValueError(f"Cache device/dtype mismatch: expected {self.device}/{self.dtype}")
        if expected_t is not None and t != expected_t:
            raise ValueError(f"Expected sequence length {expected_t}, got {t}")
        return t

    def prefill_init(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        doc_ids: Tensor | None = None,
        key_valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
        """Transactionally validate, compute & commit cache state from prefill `[B, T_p, H, D]` (`B09`, `R2-05`, `R2-06`, `R2-08`)."""
        t_p = self._validate_step_tensors(q, k, v, expected_t=None)
        if t_p > self.max_seqlen:
            raise ValueError(f"Prefill length {t_p} exceeds max_seqlen {self.max_seqlen}")
        if doc_ids is not None:
            _validate_qkv_shapes(q, k, v, doc_ids, self.cfg)
        if key_valid_mask is not None:
            if tuple(key_valid_mask.shape) != (self.bsz, t_p) or key_valid_mask.dtype != torch.bool or key_valid_mask.device != self.device:
                raise ValueError(f"key_valid_mask must be bool tensor ({self.bsz}, {t_p}) on {self.device}")

        # Compute segments, trees, and prefill outputs FIRST before mutating ANY persistent cache state (`R2-08`)!
        seg_s, seg_e = compute_doc_runs_device_v80(self.bsz, t_p, self.device, doc_ids)
        built: AdaptiveEnvelopeTreeV80 | None = None
        fb: FixedBeamTreeV80 | None = None
        if self.cfg.routing_mode == "adaptive_envelope":
            built = build_adaptive_envelope_tree_v80(
                k, v, seg_s, seg_e, self.cfg, self.layout, key_valid_mask=key_valid_mask
            )
            out, stats = adaptive_dyadic_attention_v80(
                q,
                k,
                v,
                self.cfg,
                doc_ids=doc_ids,
                tree=built,
                key_valid_mask=key_valid_mask,
                _internal_segs=(seg_s, seg_e),
                _trust_internal_tree=True,
            )
        elif self.cfg.routing_mode in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
            fb = _build_fixed_beam_tree_v80(
                k,
                v,
                seg_s,
                seg_e,
                self.cfg,
                self.layout,
                dir_bank=self.fb_dir_bank,
                key_valid_mask=key_valid_mask,
            )
            # Reuse `fb` directly — strictly ONE tree build per prefill (`R2-08`)!
            out, stats = adaptive_dyadic_attention_v80(
                q,
                k,
                v,
                self.cfg,
                doc_ids=doc_ids,
                key_valid_mask=key_valid_mask,
                dir_bank=self.fb_dir_bank,
                _internal_segs=(seg_s, seg_e),
                _internal_fb_tree=fb,
            )
        else:
            out, stats = adaptive_dyadic_attention_v80(
                q,
                k,
                v,
                self.cfg,
                doc_ids=doc_ids,
                key_valid_mask=key_valid_mask,
                _internal_segs=(seg_s, seg_e),
            )

        # Atomic commit AFTER all validations, tree builds, and attention computations succeeded!
        self._reset_metrics_and_valid()
        if t_p > 0:
            self.k_cache[:, :, :t_p, :] = k.transpose(1, 2)
            self.v_cache[:, :, :t_p, :] = v.transpose(1, 2)
            if key_valid_mask is not None:
                self.key_valid_cache[:, :t_p] = key_valid_mask
                self.has_key_mask = True
            if doc_ids is not None:
                self.doc_id_cache[:, :t_p] = doc_ids.to(dtype=torch.int64)
            else:
                self.doc_id_cache[:, :t_p].zero_()
            self.run_start.copy_(seg_s[:, t_p - 1])
            self.has_doc_state = True
        self.cur_len = t_p

        if built is not None:
            assert self.node_lo is not None and self.node_hi is not None and self.node_mean_k is not None
            assert self.node_mean_v is not None and self.node_rad is not None and self.node_fin is not None and self.node_count is not None
            assert self.node_start is not None and self.node_valid is not None and self.node_left is not None and self.node_right is not None
            self.node_lo.copy_(built.node_lo)
            self.node_hi.copy_(built.node_hi)
            self.node_mean_k.copy_(built.node_mean_k)
            self.node_mean_v.copy_(built.node_mean_v)
            self.node_rad.copy_(built.node_rad)
            if self.use_pair and self.node_pair_rho is not None and built.node_pair_rho is not None:
                self.node_pair_rho.copy_(built.node_pair_rho)
            self.node_fin.copy_(built.node_fin)
            self.node_count.copy_(built.node_count)
            self.node_start.copy_(built.node_start)
            self.node_valid.copy_(built.node_valid)
            self.node_left.copy_(built.node_left_child)
            self.node_right.copy_(built.node_right_child)
        elif fb is not None:
            assert self.fb_node_k is not None and self.fb_node_v is not None and self.fb_node_cnt is not None
            assert self.fb_node_pidx is not None and self.fb_node_pdist is not None
            assert self.node_start is not None and self.node_valid is not None and self.node_left is not None and self.node_right is not None
            self.fb_node_k.copy_(fb.node_k)
            self.fb_node_v.copy_(fb.node_v)
            self.fb_node_cnt.copy_(fb.node_cnt)
            self.fb_node_pidx.copy_(fb.node_pidx)
            self.fb_node_pdist.copy_(fb.node_pdist)
            self.node_start.copy_(fb.node_start)
            self.node_valid.copy_(fb.node_valid)
            self.node_left.copy_(fb.node_left)
            self.node_right.copy_(fb.node_right)

        return out, stats

    def _close_carry_chain_batched(self, t_idx: int) -> None:
        """Pure-device batched carry-chain closure supporting arbitrary per-batch `run_start` (`B09`, `B10`)."""
        cfg = self.cfg
        lay = self.layout
        if lay.n_levels == 0:
            return
        dev = self.device
        p_sz = cfg.page_size
        s_tok = cfg.sink_tokens
        w_sz = cfg.window_size
        _, c_norm_mul, tiny_pad = _rounding_consts(self.work_dt, self.d_k)

        # Active run length per batch row: `m_b = t_idx - run_start[b] + 1`
        m_b = (t_idx + 1) - self.run_start  # [B]
        rem_b = m_b - w_sz - s_tok
        do_leaf = (rem_b >= p_sz) & ((rem_b % p_sz) == 0)  # [B] bool
        n_done = (rem_b // p_sz).clamp_min(1)  # [B] 1-based page count
        a0 = (self.run_start + s_tok + (n_done - 1) * p_sz).clamp(min=0, max=max(0, t_idx + 1 - p_sz))  # [B]
        slot0 = (lay.level_offsets[0] + (a0 // p_sz)).clamp(min=lay.level_offsets[0], max=lay.level_offsets[0] + max(0, lay.level_caps[0] - 1))

        # Gather P raw tokens for each batch row's candidate leaf `[B, H_kv, P, D]`
        p_ar = torch.arange(p_sz, device=dev, dtype=torch.int64).view(1, p_sz)
        tok_pos = (a0.unsqueeze(-1) + p_ar).clamp(max=max(0, self.max_seqlen - 1))  # [B, P]
        t_flat = tok_pos.view(self.bsz, 1, p_sz, 1)
        k_pg = self.k_cache.gather(2, t_flat.expand(self.bsz, self.h_kv, p_sz, self.d_k))
        v_pg = self.v_cache.gather(2, t_flat.expand(self.bsz, self.h_kv, p_sz, self.d_v))

        assert self.node_start is not None and self.node_valid is not None and self.node_left is not None and self.node_right is not None
        s0_b1 = slot0.unsqueeze(1)  # [B, 1]
        s0_bhd = slot0.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, self.d_k)
        s0_bhdv = slot0.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, self.d_v)
        s0_bh1 = slot0.view(self.bsz, 1, 1).expand(self.bsz, self.h_kv, 1)
        dl_b1 = do_leaf.unsqueeze(1)
        dl_bh1 = do_leaf.view(self.bsz, 1, 1)
        dl_bhd = do_leaf.view(self.bsz, 1, 1, 1)

        if cfg.routing_mode == "adaptive_envelope":
            assert self.node_lo is not None and self.node_hi is not None and self.node_mean_k is not None
            assert self.node_mean_v is not None and self.node_rad is not None and self.node_fin is not None and self.node_count is not None
            if not self.has_key_mask:
                fin0 = torch.isfinite(k_pg).all(dim=-1).all(dim=-1)  # [B, H_kv]
                k_safe = torch.where(torch.isfinite(k_pg), k_pg, torch.zeros_like(k_pg))
                kw = k_safe.to(dtype=self.work_dt)
                vw = v_pg.to(dtype=self.work_dt)
                cnt0 = torch.full((self.bsz, 1), float(p_sz), device=dev, dtype=self.work_dt)
                mk0 = kw.mean(dim=2)
                mv0 = vw.mean(dim=2)
                rad0 = _safe_l2_norm_ub(kw - mk0.unsqueeze(2), dim=-1).amax(dim=2).to(dtype=self.work_dt)
                rad0 = torch.where(fin0, rad0, torch.full_like(rad0, float("inf")))
                lo0 = k_safe.amin(dim=2)
                hi0 = k_safe.amax(dim=2)
                rho0_raw = _rotary_pair_norms_ub(kw, self.rot_eff, cfg.rope_layout).amax(dim=2).to(dtype=self.work_dt) if self.use_pair else None
            else:
                kv_pg = self.key_valid_cache.gather(1, tok_pos).unsqueeze(1)  # [B, 1, P]
                kv_d = kv_pg.unsqueeze(-1)
                cnt0 = kv_pg.squeeze(1).to(dtype=self.work_dt).sum(dim=-1, keepdim=True)  # [B, 1]
                has_v = (cnt0 > 0.0).unsqueeze(-1)  # [B, 1, 1]
                fin0 = ((~kv_d) | torch.isfinite(k_pg)).all(dim=-1).all(dim=-1)
                k_safe = torch.where(kv_d & torch.isfinite(k_pg), k_pg, torch.zeros_like(k_pg))
                kw = k_safe.to(dtype=self.work_dt)
                vw = torch.where(kv_d, v_pg.to(dtype=self.work_dt), torch.zeros_like(v_pg, dtype=self.work_dt))
                cnt0_safe = cnt0.unsqueeze(-1).clamp_min(1.0)
                mk0 = kw.sum(dim=2) / cnt0_safe
                mv0 = vw.sum(dim=2) / cnt0_safe
                diff0 = torch.where(kv_d, kw - mk0.unsqueeze(2), torch.zeros_like(kw))
                rad0 = _safe_l2_norm_ub(diff0, dim=-1).amax(dim=2).to(dtype=self.work_dt)
                rad0 = torch.where(fin0, rad0, torch.full_like(rad0, float("inf")))
                lo0 = torch.where(has_v, torch.where(kv_d, k_safe, torch.full_like(k_safe, float("inf"))).amin(dim=2), torch.zeros((self.bsz, self.h_kv, self.d_k), device=dev, dtype=self.dtype))
                hi0 = torch.where(has_v, torch.where(kv_d, k_safe, torch.full_like(k_safe, float("-inf"))).amax(dim=2), torch.zeros((self.bsz, self.h_kv, self.d_k), device=dev, dtype=self.dtype))
                if self.use_pair:
                    pr0 = _rotary_pair_norms_ub(kw, self.rot_eff, cfg.rope_layout).to(dtype=self.work_dt)
                    rho0_raw = torch.where(kv_d, pr0, torch.zeros_like(pr0)).amax(dim=2)
                else:
                    rho0_raw = None

            self.node_lo.scatter_(2, s0_bhd, torch.where(dl_bhd, lo0.unsqueeze(2), self.node_lo.gather(2, s0_bhd)))
            self.node_hi.scatter_(2, s0_bhd, torch.where(dl_bhd, hi0.unsqueeze(2), self.node_hi.gather(2, s0_bhd)))
            self.node_mean_k.scatter_(2, s0_bhd, torch.where(dl_bhd, mk0.unsqueeze(2), self.node_mean_k.gather(2, s0_bhd)))
            self.node_mean_v.scatter_(2, s0_bhdv, torch.where(dl_bhd, mv0.unsqueeze(2), self.node_mean_v.gather(2, s0_bhdv)))
            self.node_rad.scatter_(2, s0_bh1, torch.where(dl_bh1, rad0.unsqueeze(2), self.node_rad.gather(2, s0_bh1)))
            self.node_fin.scatter_(2, s0_bh1, torch.where(dl_bh1, fin0.unsqueeze(2), self.node_fin.gather(2, s0_bh1)))
            self.node_count.scatter_(1, s0_b1, torch.where(dl_b1, cnt0, self.node_count.gather(1, s0_b1)))
            if self.use_pair and self.node_pair_rho is not None and rho0_raw is not None:
                half_r = self.rot_eff // 2
                s0_bhr = slot0.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, half_r)
                rho0 = torch.where(fin0.unsqueeze(-1), rho0_raw, torch.full_like(rho0_raw, float("inf")))
                self.node_pair_rho.scatter_(2, s0_bhr, torch.where(dl_bhd, rho0.unsqueeze(2), self.node_pair_rho.gather(2, s0_bhr)))
        else:
            assert self.fb_node_k is not None and self.fb_node_v is not None and self.fb_node_cnt is not None
            assert self.fb_node_pidx is not None and self.fb_node_pdist is not None
            kw = k_pg.to(dtype=self.work_dt)
            vw = v_pg.to(dtype=self.work_dt)
            if self.has_key_mask:
                kv_leaf = self.key_valid_cache.gather(1, tok_pos).unsqueeze(1).expand(self.bsz, self.h_kv, p_sz)
                kv_b = kv_leaf.unsqueeze(-1)
                kw = torch.where(kv_b, kw, torch.zeros_like(kw))
                vw = torch.where(kv_b, vw, torch.zeros_like(vw))
                k_sum = kw.sum(dim=2)
                v_sum = vw.sum(dim=2)
                n_val0 = kv_leaf.to(dtype=self.work_dt).sum(dim=-1)
                k_mu = torch.where((n_val0 > 0.0).unsqueeze(-1), k_sum / n_val0.clamp_min(1.0).unsqueeze(-1), torch.zeros_like(k_sum))
                dist0 = torch.where(
                    kv_leaf,
                    _safe_l2_norm_ub(kw - k_mu.unsqueeze(2), dim=-1).to(dtype=self.work_dt),
                    torch.full((self.bsz, self.h_kv, p_sz), float("-inf"), device=dev, dtype=self.work_dt),
                )
                cpos0 = tok_pos.unsqueeze(1).expand(self.bsz, self.h_kv, p_sz)
                ok0, ov0, oc0, pp0, pd0 = _select_v73_k_prom_exact(
                    kw, vw, cpos0, dist0, k_sum, v_sum, n_val0, self.fb_k_tot, self.fb_dir_bank, cand_valid=kv_leaf
                )
            else:
                k_sum = kw.sum(dim=2)
                v_sum = vw.sum(dim=2)
                dist0 = _safe_l2_norm_ub(kw - (k_sum / float(p_sz)).unsqueeze(2), dim=-1).to(dtype=self.work_dt)
                cpos0 = tok_pos.unsqueeze(1).expand(self.bsz, self.h_kv, p_sz)
                ok0, ov0, oc0, pp0, pd0 = _select_v73_k_prom_exact(
                    kw, vw, cpos0, dist0, k_sum, v_sum, p_sz, self.fb_k_tot, self.fb_dir_bank
                )
            k1 = self.fb_k_tot + 1
            s0_kd = slot0.view(self.bsz, 1, 1, 1, 1).expand(self.bsz, self.h_kv, 1, k1, self.d_k)
            s0_vd = slot0.view(self.bsz, 1, 1, 1, 1).expand(self.bsz, self.h_kv, 1, k1, self.d_v)
            s0_c = slot0.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, k1)
            s0_p = slot0.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, self.fb_k_tot)
            dl_5 = do_leaf.view(self.bsz, 1, 1, 1, 1)
            self.fb_node_k.scatter_(2, s0_kd, torch.where(dl_5, ok0.unsqueeze(2), self.fb_node_k.gather(2, s0_kd)))
            self.fb_node_v.scatter_(2, s0_vd, torch.where(dl_5, ov0.unsqueeze(2), self.fb_node_v.gather(2, s0_vd)))
            self.fb_node_cnt.scatter_(2, s0_c, torch.where(dl_bhd, oc0.unsqueeze(2), self.fb_node_cnt.gather(2, s0_c)))
            self.fb_node_pidx.scatter_(2, s0_p, torch.where(dl_bhd, pp0.unsqueeze(2), self.fb_node_pidx.gather(2, s0_p)))
            self.fb_node_pdist.scatter_(2, s0_p, torch.where(dl_bhd, pd0.unsqueeze(2), self.fb_node_pdist.gather(2, s0_p)))

        self.node_start.scatter_(1, s0_b1, torch.where(dl_b1, a0.unsqueeze(1), self.node_start.gather(1, s0_b1)))
        self.node_valid.scatter_(1, s0_b1, torch.where(dl_b1, torch.ones_like(dl_b1), self.node_valid.gather(1, s0_b1)))
        self._total_closures_t = self._total_closures_t + do_leaf.to(dtype=torch.int64).sum()

        # Carry chain for levels `lvl = 1 .. n_levels - 1` (pure-device masked scatter, 0 host sync!)
        for lvl in range(1, lay.n_levels):
            w = lay.level_widths[lvl]
            w_half = lay.level_widths[lvl - 1]
            cap_l = lay.level_caps[lvl]
            cap_p = lay.level_caps[lvl - 1]
            if cap_l == 0 or cap_p == 0:
                continue
            off_l = lay.level_offsets[lvl]
            off_p = lay.level_offsets[lvl - 1]
            mask_pow = (1 << lvl) - 1
            do_par = do_leaf & ((n_done & mask_pow) == 0)  # [B] bool
            blk_idx = ((n_done >> lvl) - 1).clamp_min(0)
            a_p = (self.run_start + s_tok + blk_idx * w).clamp(min=0, max=max(0, self.max_seqlen - w))
            p_slot = (off_l + (a_p // w)).clamp(min=off_l, max=off_l + cap_l - 1)
            l_slot = (off_p + (a_p // w_half)).clamp(min=off_p, max=off_p + cap_p - 1)
            r_slot = (off_p + ((a_p + w_half) // w_half)).clamp(min=off_p, max=off_p + cap_p - 1)

            ps_b1 = p_slot.unsqueeze(1)
            dp_b1 = do_par.unsqueeze(1)
            dp_bh1 = do_par.view(self.bsz, 1, 1)
            dp_bhd = do_par.view(self.bsz, 1, 1, 1)

            if cfg.routing_mode == "adaptive_envelope":
                assert self.node_lo is not None and self.node_hi is not None and self.node_mean_k is not None
                assert self.node_mean_v is not None and self.node_rad is not None and self.node_fin is not None and self.node_count is not None
                ps_d = p_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, self.d_k)
                ls_d = l_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, self.d_k)
                rs_d = r_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, self.d_k)
                ps_dv = p_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, self.d_v)
                ls_dv = l_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, self.d_v)
                rs_dv = r_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, self.d_v)
                ps_1 = p_slot.view(self.bsz, 1, 1).expand(self.bsz, self.h_kv, 1)
                ls_1 = l_slot.view(self.bsz, 1, 1).expand(self.bsz, self.h_kv, 1)
                rs_1 = r_slot.view(self.bsz, 1, 1).expand(self.bsz, self.h_kv, 1)

                cnt_l = self.node_count.gather(1, l_slot.unsqueeze(1))  # [B, 1]
                cnt_r = self.node_count.gather(1, r_slot.unsqueeze(1))  # [B, 1]
                cnt_p = cnt_l + cnt_r
                has_l = (cnt_l > 0.0).unsqueeze(1)  # [B, 1, 1]
                has_r = (cnt_r > 0.0).unsqueeze(1)
                cnt_p_safe = cnt_p.view(self.bsz, 1, 1, 1).clamp_min(1.0)
                wl = cnt_l.view(self.bsz, 1, 1, 1) / cnt_p_safe
                wr = cnt_r.view(self.bsz, 1, 1, 1) / cnt_p_safe

                mk_l = self.node_mean_k.gather(2, ls_d)
                mk_r = self.node_mean_k.gather(2, rs_d)
                mk_p = wl * mk_l + wr * mk_r
                mv_p = wl * self.node_mean_v.gather(2, ls_dv) + wr * self.node_mean_v.gather(2, rs_dv)
                sh_l = _safe_l2_norm_ub(mk_l - mk_p, dim=-1).to(dtype=self.work_dt)
                sh_r = _safe_l2_norm_ub(mk_r - mk_p, dim=-1).to(dtype=self.work_dt)
                fin_p = ((~has_l) | self.node_fin.gather(2, ls_1)) & ((~has_r) | self.node_fin.gather(2, rs_1))
                cand_rl = torch.where(has_l, (self.node_rad.gather(2, ls_1) + sh_l) * c_norm_mul + tiny_pad, torch.zeros_like(sh_l))
                cand_rr = torch.where(has_r, (self.node_rad.gather(2, rs_1) + sh_r) * c_norm_mul + tiny_pad, torch.zeros_like(sh_r))
                rad_p = torch.maximum(cand_rl, cand_rr)
                rad_p = torch.where(fin_p, rad_p, torch.full_like(rad_p, float("inf")))
                lo_l, lo_r = self.node_lo.gather(2, ls_d), self.node_lo.gather(2, rs_d)
                hi_l, hi_r = self.node_hi.gather(2, ls_d), self.node_hi.gather(2, rs_d)
                hl_d, hr_d = has_l.unsqueeze(-1), has_r.unsqueeze(-1)
                lo_p = torch.where(hl_d & hr_d, torch.minimum(lo_l, lo_r), torch.where(hl_d, lo_l, lo_r))
                hi_p = torch.where(hl_d & hr_d, torch.maximum(hi_l, hi_r), torch.where(hl_d, hi_l, hi_r))

                self.node_lo.scatter_(2, ps_d, torch.where(dp_bhd, lo_p, self.node_lo.gather(2, ps_d)))
                self.node_hi.scatter_(2, ps_d, torch.where(dp_bhd, hi_p, self.node_hi.gather(2, ps_d)))
                self.node_mean_k.scatter_(2, ps_d, torch.where(dp_bhd, mk_p, self.node_mean_k.gather(2, ps_d)))
                self.node_mean_v.scatter_(2, ps_dv, torch.where(dp_bhd, mv_p, self.node_mean_v.gather(2, ps_dv)))
                self.node_rad.scatter_(2, ps_1, torch.where(dp_bh1, rad_p, self.node_rad.gather(2, ps_1)))
                self.node_fin.scatter_(2, ps_1, torch.where(dp_bh1, fin_p, self.node_fin.gather(2, ps_1)))
                self.node_count.scatter_(1, ps_b1, torch.where(dp_b1, cnt_p, self.node_count.gather(1, ps_b1)))
                if self.use_pair and self.node_pair_rho is not None:
                    half_r = self.rot_eff // 2
                    ps_r = p_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, half_r)
                    ls_r = l_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, half_r)
                    rs_r = r_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, half_r)
                    rl_p = torch.where(hl_d, self.node_pair_rho.gather(2, ls_r), torch.zeros((self.bsz, self.h_kv, 1, half_r), device=dev, dtype=self.work_dt))
                    rr_p = torch.where(hr_d, self.node_pair_rho.gather(2, rs_r), torch.zeros((self.bsz, self.h_kv, 1, half_r), device=dev, dtype=self.work_dt))
                    rho_p = torch.maximum(rl_p, rr_p)
                    rho_p = torch.where(fin_p.unsqueeze(-1), rho_p, torch.full_like(rho_p, float("inf")))
                    self.node_pair_rho.scatter_(2, ps_r, torch.where(dp_bhd, rho_p, self.node_pair_rho.gather(2, ps_r)))
            else:
                assert self.fb_node_k is not None and self.fb_node_v is not None and self.fb_node_cnt is not None
                assert self.fb_node_pidx is not None and self.fb_node_pdist is not None
                k1 = self.fb_k_tot + 1
                ps_kd = p_slot.view(self.bsz, 1, 1, 1, 1).expand(self.bsz, self.h_kv, 1, k1, self.d_k)
                ls_kd = l_slot.view(self.bsz, 1, 1, 1, 1).expand(self.bsz, self.h_kv, 1, k1, self.d_k)
                rs_kd = r_slot.view(self.bsz, 1, 1, 1, 1).expand(self.bsz, self.h_kv, 1, k1, self.d_k)
                ps_vd = p_slot.view(self.bsz, 1, 1, 1, 1).expand(self.bsz, self.h_kv, 1, k1, self.d_v)
                ls_vd = l_slot.view(self.bsz, 1, 1, 1, 1).expand(self.bsz, self.h_kv, 1, k1, self.d_v)
                rs_vd = r_slot.view(self.bsz, 1, 1, 1, 1).expand(self.bsz, self.h_kv, 1, k1, self.d_v)
                ps_c = p_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, k1)
                ls_c = l_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, k1)
                rs_c = r_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, k1)
                ps_p = p_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, self.fb_k_tot)
                ls_p = l_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, self.fb_k_tot)
                rs_p = r_slot.view(self.bsz, 1, 1, 1).expand(self.bsz, self.h_kv, 1, self.fb_k_tot)
                kl_g = self.fb_node_k.gather(2, ls_kd).squeeze(2)
                kr_g = self.fb_node_k.gather(2, rs_kd).squeeze(2)
                vl_g = self.fb_node_v.gather(2, ls_vd).squeeze(2)
                vr_g = self.fb_node_v.gather(2, rs_vd).squeeze(2)
                cl_g = self.fb_node_cnt.gather(2, ls_c).squeeze(2)
                cr_g = self.fb_node_cnt.gather(2, rs_c).squeeze(2)
                tot_k = (kl_g * cl_g.unsqueeze(-1)).sum(dim=2) + (kr_g * cr_g.unsqueeze(-1)).sum(dim=2)
                tot_v = (vl_g * cl_g.unsqueeze(-1)).sum(dim=2) + (vr_g * cr_g.unsqueeze(-1)).sum(dim=2)
                cand_k = torch.cat((kl_g[:, :, : self.fb_k_tot, :], kr_g[:, :, : self.fb_k_tot, :]), dim=2)
                cand_v = torch.cat((vl_g[:, :, : self.fb_k_tot, :], vr_g[:, :, : self.fb_k_tot, :]), dim=2)
                cand_p = torch.cat((self.fb_node_pidx.gather(2, ls_p).squeeze(2), self.fb_node_pidx.gather(2, rs_p).squeeze(2)), dim=2)
                cand_d = torch.cat((self.fb_node_pdist.gather(2, ls_p).squeeze(2), self.fb_node_pdist.gather(2, rs_p).squeeze(2)), dim=2)
                if self.has_key_mask:
                    cand_val_p = torch.cat((cl_g[:, :, : self.fb_k_tot] > 0.0, cr_g[:, :, : self.fb_k_tot] > 0.0), dim=2)
                    tot_n_p = cl_g.sum(dim=2) + cr_g.sum(dim=2)
                    ok_p, ov_p, oc_p, pp_p, pd_p = _select_v73_k_prom_exact(
                        cand_k, cand_v, cand_p, cand_d, tot_k, tot_v, tot_n_p, self.fb_k_tot, self.fb_dir_bank, cand_valid=cand_val_p
                    )
                else:
                    ok_p, ov_p, oc_p, pp_p, pd_p = _select_v73_k_prom_exact(
                        cand_k, cand_v, cand_p, cand_d, tot_k, tot_v, w, self.fb_k_tot, self.fb_dir_bank
                    )
                dp_5 = do_par.view(self.bsz, 1, 1, 1, 1)
                self.fb_node_k.scatter_(2, ps_kd, torch.where(dp_5, ok_p.unsqueeze(2), self.fb_node_k.gather(2, ps_kd)))
                self.fb_node_v.scatter_(2, ps_vd, torch.where(dp_5, ov_p.unsqueeze(2), self.fb_node_v.gather(2, ps_vd)))
                self.fb_node_cnt.scatter_(2, ps_c, torch.where(dp_bhd, oc_p.unsqueeze(2), self.fb_node_cnt.gather(2, ps_c)))
                self.fb_node_pidx.scatter_(2, ps_p, torch.where(dp_bhd, pp_p.unsqueeze(2), self.fb_node_pidx.gather(2, ps_p)))
                self.fb_node_pdist.scatter_(2, ps_p, torch.where(dp_bhd, pd_p.unsqueeze(2), self.fb_node_pdist.gather(2, ps_p)))

            self.node_start.scatter_(1, ps_b1, torch.where(dp_b1, a_p.unsqueeze(1), self.node_start.gather(1, ps_b1)))
            self.node_valid.scatter_(1, ps_b1, torch.where(dp_b1, torch.ones_like(dp_b1), self.node_valid.gather(1, ps_b1)))
            self.node_left.scatter_(1, ps_b1, torch.where(dp_b1, l_slot.unsqueeze(1), self.node_left.gather(1, ps_b1)))
            self.node_right.scatter_(1, ps_b1, torch.where(dp_b1, r_slot.unsqueeze(1), self.node_right.gather(1, ps_b1)))
            self._total_closures_t = self._total_closures_t + do_par.to(dtype=torch.int64).sum()

    def decode_step(
        self,
        q_new: Tensor,
        k_new: Tensor,
        v_new: Tensor,
        *,
        doc_id: Tensor | int | None = None,
        key_valid: Tensor | bool | None = None,
    ) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
        """Transactionally append 1 token `[B, 1, H, D]` and run true incremental decode across ALL 5 arms (`B09`, `B10`, `R2-02`, `R2-06`)."""
        # Transactional pre-mutation validation (`B09`)!
        self._validate_step_tensors(q_new, k_new, v_new, expected_t=1)
        if self.cur_len >= self.max_seqlen:
            raise ValueError(f"Decode cache full at cur_len={self.cur_len} == max_seqlen={self.max_seqlen}")
        doc_t: Tensor | None = None
        if doc_id is not None:
            if isinstance(doc_id, int) and not isinstance(doc_id, bool):
                doc_t = torch.full((self.bsz,), doc_id, device=self.device, dtype=torch.int64)
            elif isinstance(doc_id, Tensor):
                if doc_id.shape not in ((self.bsz,), (self.bsz, 1)) or doc_id.device != self.device:
                    raise ValueError(f"doc_id tensor must have shape ({self.bsz},) or ({self.bsz}, 1) on {self.device}")
                if doc_id.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
                    raise ValueError(f"doc_id tensor must be integer (not bool/float), got {doc_id.dtype}")
                doc_t = doc_id.reshape(self.bsz).to(dtype=torch.int64)
            else:
                raise ValueError(f"doc_id must be int or integer Tensor, got {type(doc_id).__name__}")
        kv_t: Tensor | None = None
        if key_valid is not None:
            if isinstance(key_valid, bool):
                kv_t = torch.full((self.bsz,), key_valid, device=self.device, dtype=torch.bool)
            elif isinstance(key_valid, Tensor):
                if key_valid.shape not in ((self.bsz,), (self.bsz, 1)) or key_valid.device != self.device or key_valid.dtype != torch.bool:
                    raise ValueError(f"key_valid tensor must be bool ({self.bsz},) or ({self.bsz}, 1) on {self.device}")
                kv_t = key_valid.reshape(self.bsz)
            else:
                raise ValueError(f"key_valid must be bool or bool Tensor, got {type(key_valid).__name__}")

        t_idx = self.cur_len
        self.k_cache[:, :, t_idx : t_idx + 1, :] = k_new.transpose(1, 2)
        self.v_cache[:, :, t_idx : t_idx + 1, :] = v_new.transpose(1, 2)
        if kv_t is not None:
            self.key_valid_cache[:, t_idx] = kv_t
            self.has_key_mask = True
        else:
            self.key_valid_cache[:, t_idx] = True
        if doc_t is not None:
            self.doc_id_cache[:, t_idx] = doc_t
            if self.has_doc_state:
                prev_doc = self.doc_id_cache[:, t_idx - 1]
                changed = doc_t != prev_doc
                self.run_start.copy_(torch.where(changed, torch.full_like(self.run_start, t_idx), self.run_start))
            else:
                self.run_start.fill_(t_idx)
        else:
            if self.has_doc_state:
                self.doc_id_cache[:, t_idx] = self.doc_id_cache[:, t_idx - 1]
            else:
                self.doc_id_cache[:, t_idx].zero_()
                self.run_start.fill_(t_idx)
        self.has_doc_state = True
        self.cur_len = t_idx + 1
        m_total = self.cur_len

        cfg = self.cfg
        dev = self.device
        work_dt = self.work_dt
        eps_w = float(torch.finfo(work_dt).eps)
        g_rep = self.h_q // self.h_kv
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_k))
        c_dot, _, tiny_pad = _rounding_consts(work_dt, self.d_k)

        with _no_autocast_ctx(dev):
            return self._decode_step_body(
                q_new, k_new, v_new, t_idx, m_total, cfg, dev, work_dt, eps_w, g_rep, inv_sqrt_d, c_dot, tiny_pad
            )

    def _decode_step_body(
        self,
        q_new: Tensor,
        k_new: Tensor,
        v_new: Tensor,
        t_idx: int,
        m_total: int,
        cfg: AdaptiveDyadicConfigV80,
        dev: torch.device,
        work_dt: torch.dtype,
        eps_w: float,
        g_rep: int,
        inv_sqrt_d: float,
        c_dot: float,
        tiny_pad: float,
    ) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
        q_sub = q_new.transpose(1, 2).to(dtype=work_dt).view(self.bsz, self.h_kv, g_rep, 1, self.d_k)

        # ---- Dense exact decode (`B05` finiteness-checked, multi-doc & key_valid_mask aware!) ----
        if cfg.routing_mode == "dense_exact":
            k_pos = torch.arange(m_total, device=dev, dtype=torch.int64).view(1, 1, 1, 1, m_total)
            valid = k_pos >= self.run_start.view(self.bsz, 1, 1, 1, 1)
            if self.has_key_mask:
                valid = valid & self.key_valid_cache[:, :m_total].view(self.bsz, 1, 1, 1, m_total)
            valid = valid.expand(self.bsz, self.h_kv, g_rep, 1, m_total)
            kf = self.k_cache[:, :, :m_total, :].to(dtype=work_dt).unsqueeze(2).unsqueeze(3).expand(-1, -1, g_rep, 1, -1, -1)
            vf = self.v_cache[:, :, :m_total, :].to(dtype=work_dt).unsqueeze(2).unsqueeze(3).expand(-1, -1, g_rep, 1, -1, -1)
            raw, raw_lb, k_bad = _exact_dot_and_lb(q_sub, kf, valid, c_dot, tiny_pad)
            v_bad = (valid & (~torch.isfinite(vf).all(dim=-1))).any(dim=-1)
            m_cur = torch.full((self.bsz, self.h_kv, g_rep, 1, 1), float("-inf"), device=dev, dtype=work_dt)
            z_cur = torch.zeros((self.bsz, self.h_kv, g_rep, 1, 1), device=dev, dtype=work_dt)
            o_cur = torch.zeros((self.bsz, self.h_kv, g_rep, 1, self.d_v), device=dev, dtype=work_dt)
            m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw * inv_sqrt_d, vf, valid)
            o_work = o_cur / z_cur.clamp_min(1e-38)
            o_cast = o_work.to(dtype=self.dtype)
            row_bad = (
                (~torch.isfinite(q_sub).all(dim=-1))
                | k_bad
                | v_bad
                | (~torch.isfinite(z_cur.squeeze(-1)))
                | (z_cur.squeeze(-1) <= 0.0)
                | (~torch.isfinite(o_work).all(dim=-1))
                | (~torch.isfinite(o_cast).all(dim=-1))
            ).reshape(self.bsz, self.h_q, 1)
            br = raw_lb.amax(dim=-1).reshape(self.bsz, self.h_q, 1)
            zf = torch.zeros((self.bsz, self.h_q, 1), device=dev, dtype=work_dt)
            zi = torch.zeros((self.bsz, self.h_q, 1), device=dev, dtype=torch.int64)
            hist = torch.zeros((cfg.extra_page_budget + 1,), device=dev, dtype=torch.int64)
            hist[0] = self.bsz * self.h_q
            self.decode_hist.add_(hist)
            cert = (~row_bad) & torch.isfinite(br) if cfg.compute_certificates else torch.zeros_like(row_bad)
            unres = row_bad | (~cert)
            return o_cast.reshape(self.bsz, self.h_q, 1, self.d_v).transpose(1, 2), AdaptiveAttentionStatsV80(
                argmax_certified=cert,
                row_unresolved=unres,
                best_exact_raw=br,
                max_closed_u=torch.full_like(br, float("-inf") if cfg.compute_certificates else float("inf")),
                eta_ub=torch.where(unres, torch.ones_like(zf), zf),
                max_closed_spread=torch.where(unres, torch.full_like(zf, float("inf")), zf),
                tv_bound=torch.where(unres, torch.ones_like(zf), zf),
                kl_bound=torch.where(unres, torch.full_like(zf, float("inf")), zf),
                opened_pages=zi,
                opened_histogram=hist,
                histogram_overflow=torch.zeros((), device=dev, dtype=torch.int64),
                total_splits=torch.zeros((), device=dev, dtype=torch.int64),
                total_envelope_evals=torch.zeros((), device=dev, dtype=torch.int64),
            )

        # ---- True O(log T) Incremental Carry-Chain Closure (Adaptive + Fixed K1/K9 + Beam K9!) ----
        self._close_carry_chain_batched(t_idx)

        lay = self.layout
        p_sz = cfg.page_size
        s_tok = cfg.sink_tokens
        w_sz = cfg.window_size
        b_open = cfg.extra_page_budget

        q_pos = torch.full((self.bsz, 1), t_idx, device=dev, dtype=torch.int64)
        ss_q = self.run_start.unsqueeze(1)
        st_idx, st_vis, h_sinks, rem_end = _compute_static_dyadic_roots_for_chunk(ss_q, q_pos, cfg, lay)

        m_cur = torch.full((self.bsz, self.h_kv, g_rep, 1, 1), float("-inf"), device=dev, dtype=work_dt)
        z_cur = torch.zeros((self.bsz, self.h_kv, g_rep, 1, 1), device=dev, dtype=work_dt)
        o_cur = torch.zeros((self.bsz, self.h_kv, g_rep, 1, self.d_v), device=dev, dtype=work_dt)
        best_raw_lb = torch.full((self.bsz, self.h_kv, g_rep, 1), float("-inf"), device=dev, dtype=work_dt)
        row_bad = ~torch.isfinite(q_sub).all(dim=-1)
        total_splits = torch.zeros((), device=dev, dtype=torch.int64)
        total_evals = torch.zeros((), device=dev, dtype=torch.int64)

        # 1. Direct Sinks
        if s_tok > 0:
            sink_ar = torch.arange(s_tok, device=dev, dtype=torch.int64).view(1, 1, s_tok)
            s_vis = sink_ar < h_sinks.unsqueeze(-1)
            s_pos = (ss_q.unsqueeze(-1) + sink_ar).clamp(min=0, max=max(0, m_total - 1))
            if self.has_key_mask:
                s_vis = s_vis & self.key_valid_cache.gather(1, s_pos.reshape(self.bsz, s_tok)).view(self.bsz, 1, s_tok)
            s_flat = s_pos.reshape(self.bsz, 1, s_tok, 1)
            ks = self.k_cache.gather(2, s_flat.expand(self.bsz, self.h_kv, s_tok, self.d_k)).to(dtype=work_dt).view(self.bsz, self.h_kv, 1, 1, s_tok, self.d_k).expand(-1, -1, g_rep, -1, -1, -1)
            vs = self.v_cache.gather(2, s_flat.expand(self.bsz, self.h_kv, s_tok, self.d_v)).to(dtype=work_dt).view(self.bsz, self.h_kv, 1, 1, s_tok, self.d_v).expand(-1, -1, g_rep, -1, -1, -1)
            sv_exp = s_vis.view(self.bsz, 1, 1, 1, s_tok).expand(-1, self.h_kv, g_rep, -1, -1)
            raw_s, raw_s_lb, s_kbad = _exact_dot_and_lb(q_sub, ks, sv_exp, c_dot, tiny_pad)
            s_vbad = (sv_exp & (~torch.isfinite(vs).all(dim=-1))).any(dim=-1)
            row_bad = row_bad | s_kbad | s_vbad
            best_raw_lb = torch.maximum(best_raw_lb, raw_s_lb.amax(dim=-1))
            m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw_s * inv_sqrt_d, vs, sv_exp)

        # 2. Exact Local Window [rem_end, t_idx]
        max_loc = min(m_total, w_sz + p_sz - 1)
        loc_ar = torch.arange(max_loc, device=dev, dtype=torch.int64).view(1, 1, max_loc)
        loc_pos = rem_end.unsqueeze(-1) + loc_ar
        loc_vis = loc_pos <= q_pos.unsqueeze(-1)
        loc_safe = loc_pos.clamp(min=0, max=max(0, m_total - 1))
        if self.has_key_mask:
            loc_vis = loc_vis & self.key_valid_cache.gather(1, loc_safe.reshape(self.bsz, max_loc)).view(self.bsz, 1, max_loc)
        l_flat = loc_safe.reshape(self.bsz, 1, max_loc, 1)
        kl = self.k_cache.gather(2, l_flat.expand(self.bsz, self.h_kv, max_loc, self.d_k)).to(dtype=work_dt).view(self.bsz, self.h_kv, 1, 1, max_loc, self.d_k).expand(-1, -1, g_rep, -1, -1, -1)
        vl = self.v_cache.gather(2, l_flat.expand(self.bsz, self.h_kv, max_loc, self.d_v)).to(dtype=work_dt).view(self.bsz, self.h_kv, 1, 1, max_loc, self.d_v).expand(-1, -1, g_rep, -1, -1, -1)
        lv_exp = loc_vis.view(self.bsz, 1, 1, 1, max_loc).expand(-1, self.h_kv, g_rep, -1, -1)
        raw_l, raw_l_lb, l_kbad = _exact_dot_and_lb(q_sub, kl, lv_exp, c_dot, tiny_pad)
        l_vbad = (lv_exp & (~torch.isfinite(vl).all(dim=-1))).any(dim=-1)
        row_bad = row_bad | l_kbad | l_vbad
        best_raw_lb = torch.maximum(best_raw_lb, raw_l_lb.amax(dim=-1))
        m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw_l * inv_sqrt_d, vl, lv_exp)

        # ---- 3A: True Incremental Fixed K1 / K9 / Beam-2 K9 Decode (`B10`, `R2-07`, ZERO prefix rebuild!) ----
        if cfg.routing_mode in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
            assert self.fb_node_k is not None and self.fb_node_v is not None and self.fb_node_cnt is not None
            assert self.node_start is not None and self.node_left is not None and self.node_right is not None
            bw = cfg.beam_width if cfg.routing_mode == "beam_mean_k9" else 0
            k_tot = self.fb_k_tot
            nk_res = self.fb_node_k[:, :, :, k_tot, :]
            carry_idx = torch.zeros((self.bsz, self.h_kv, g_rep, 1, 2 * bw), device=dev, dtype=torch.int64)
            carry_vis = torch.zeros((self.bsz, self.h_kv, g_rep, 1, 2 * bw), device=dev, dtype=torch.bool)
            for lvl in range(lay.n_levels - 1, -1, -1):
                si = st_idx[lvl].view(self.bsz, 1, 1, 1, 3).expand(self.bsz, self.h_kv, g_rep, 1, 3)
                sv = st_vis[lvl].view(self.bsz, 1, 1, 1, 3).expand(self.bsz, self.h_kv, g_rep, 1, 3)
                f_idx = torch.cat((carry_idx, si), dim=-1) if bw > 0 else si
                f_vis = torch.cat((carry_vis, sv), dim=-1) if bw > 0 else sv
                if lvl > 0 and bw > 0:
                    rk_f = _gather_kv_node_vec(nk_res, f_idx)
                    r_sc = (q_sub.unsqueeze(-2) * rk_f).sum(dim=-1)
                    # Exact V73 Beam-2 lowest-frontier-slot tie-breaking (`R2-07`)!
                    slot_tie = torch.arange(int(f_idx.size(-1)), device=dev, dtype=torch.int64).view(1, 1, 1, 1, -1).expand_as(f_idx)
                    sel_mask, ch_slots, ch_val = stable_select_topw_device_v80(r_sc, slot_tie, f_vis, bw)
                    total_evals = total_evals + f_vis.to(dtype=torch.int64).sum()
                    total_splits = total_splits + sel_mask.to(dtype=torch.int64).sum()
                    emit_vis = f_vis & (~sel_mask)
                    sn_idx = f_idx.gather(-1, ch_slots).reshape(self.bsz, -1)
                    lc = self.node_left.gather(1, sn_idx).reshape(self.bsz, self.h_kv, g_rep, 1, bw)
                    rc = self.node_right.gather(1, sn_idx).reshape(self.bsz, self.h_kv, g_rep, 1, bw)
                    carry_idx = torch.cat((lc, rc), dim=-1)
                    carry_vis = torch.cat((ch_val, ch_val), dim=-1)
                else:
                    emit_vis = f_vis

                c_f = int(f_idx.size(-1))
                flat_n = f_idx.reshape(self.bsz, self.h_kv, g_rep * c_f)
                gk = self.fb_node_k.gather(2, flat_n.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, k_tot + 1, self.d_k)).reshape(
                    self.bsz, self.h_kv, g_rep, 1, c_f * (k_tot + 1), self.d_k
                )
                gv = self.fb_node_v.gather(2, flat_n.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, k_tot + 1, self.d_v)).reshape(
                    self.bsz, self.h_kv, g_rep, 1, c_f * (k_tot + 1), self.d_v
                )
                gc = self.fb_node_cnt.gather(2, flat_n.unsqueeze(-1).expand(-1, -1, -1, k_tot + 1)).reshape(
                    self.bsz, self.h_kv, g_rep, 1, c_f * (k_tot + 1)
                )
                gvis = emit_vis.unsqueeze(-1).expand(-1, -1, -1, -1, -1, k_tot + 1).reshape(
                    self.bsz, self.h_kv, g_rep, 1, c_f * (k_tot + 1)
                ) & (gc > 0.0)
                g_raw = torch.einsum("bhgqd,bhgqcd->bhgqc", q_sub, gk)
                m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, g_raw * inv_sqrt_d, gv, gvis, mult_weights=gc)

            o_fin = (o_cur / z_cur.clamp_min(1e-38)).reshape(self.bsz, self.h_q, 1, self.d_v).transpose(1, 2).to(dtype=self.dtype)
            br = best_raw_lb.reshape(self.bsz, self.h_q, 1)
            step_hist = torch.zeros((b_open + 1,), device=dev, dtype=torch.int64)
            step_hist[0] = self.bsz * self.h_q
            self.decode_hist.add_(step_hist)
            return o_fin, AdaptiveAttentionStatsV80(
                argmax_certified=torch.zeros((self.bsz, self.h_q, 1), device=dev, dtype=torch.bool),
                row_unresolved=torch.ones((self.bsz, self.h_q, 1), device=dev, dtype=torch.bool),
                best_exact_raw=br,
                max_closed_u=torch.full_like(br, float("inf")),
                eta_ub=torch.ones((self.bsz, self.h_q, 1), device=dev, dtype=work_dt),
                max_closed_spread=torch.full_like(br, float("inf")),
                tv_bound=torch.ones((self.bsz, self.h_q, 1), device=dev, dtype=work_dt),
                kl_bound=torch.full_like(br, float("inf")),
                opened_pages=torch.zeros((self.bsz, self.h_q, 1), device=dev, dtype=torch.int64),
                opened_histogram=step_hist,
                histogram_overflow=torch.zeros((), device=dev, dtype=torch.int64),
                total_splits=total_splits,
                total_envelope_evals=total_evals,
            )

        # ---- 3B: True Incremental Adaptive Exact-Envelope Decode (`O(log T + B_open)`) ----
        assert self.node_start is not None and self.node_left is not None and self.node_right is not None
        q_norm_ub = _safe_l2_norm_ub(q_sub, dim=-1).to(dtype=work_dt)
        q_pnorm_ub = _rotary_pair_norms_ub(q_sub, self.rot_eff, cfg.rope_layout).to(dtype=work_dt) if self.use_pair else None
        env_tree = self._as_adaptive_tree(self.run_start.unsqueeze(1), q_pos + 1, k_new, v_new)

        max_closed_u = torch.full((self.bsz, self.h_kv, g_rep, 1), float("-inf"), device=dev, dtype=work_dt)
        max_spread = torch.zeros((self.bsz, self.h_kv, g_rep, 1), device=dev, dtype=work_dt)
        log_h_m = torch.full((self.bsz, self.h_kv, g_rep, 1), float("-inf"), device=dev, dtype=work_dt)
        log_h_s = torch.zeros((self.bsz, self.h_kv, g_rep, 1), device=dev, dtype=work_dt)
        row_opens = torch.zeros((self.bsz, self.h_kv, g_rep, 1), device=dev, dtype=torch.int64)

        carry_idx = torch.zeros((self.bsz, self.h_kv, g_rep, 1, 0), device=dev, dtype=torch.int64)
        carry_vis = torch.zeros((self.bsz, self.h_kv, g_rep, 1, 0), device=dev, dtype=torch.bool)
        carry_l = torch.full((self.bsz, self.h_kv, g_rep, 1, 0), float("-inf"), device=dev, dtype=work_dt)
        carry_u = torch.full((self.bsz, self.h_kv, g_rep, 1, 0), float("inf"), device=dev, dtype=work_dt)
        page_ar = torch.arange(p_sz, device=dev, dtype=torch.int64)

        for lvl in range(lay.n_levels - 1, -1, -1):
            q_j = lay.level_quotas[lvl]
            si = st_idx[lvl].view(self.bsz, 1, 1, 1, 3).expand(self.bsz, self.h_kv, g_rep, 1, 3)
            sv = st_vis[lvl].view(self.bsz, 1, 1, 1, 3).expand(self.bsz, self.h_kv, g_rep, 1, 3)
            st_l = torch.full((self.bsz, self.h_kv, g_rep, 1, 3), float("-inf"), device=dev, dtype=work_dt)
            st_u = torch.full((self.bsz, self.h_kv, g_rep, 1, 3), float("inf"), device=dev, dtype=work_dt)
            if int(carry_idx.size(-1)) > 0:
                f_idx = torch.cat((carry_idx, si), dim=-1)
                f_vis = torch.cat((carry_vis, sv), dim=-1)
                p_l = torch.cat((carry_l, st_l), dim=-1)
                p_u = torch.cat((carry_u, st_u), dim=-1)
            else:
                f_idx, f_vis, p_l, p_u = si, sv, st_l, st_u

            assert self.node_count is not None
            cnt_f = self.node_count.gather(1, f_idx.reshape(self.bsz, -1)).reshape(f_idx.shape)
            f_vis = f_vis & (cnt_f > 0.0)

            u_f, l_f, mdot_f, mv_f, fin_f = score_envelopes_device_v80(
                q_sub, q_norm_ub, q_pnorm_ub, env_tree, f_idx, f_vis, p_l, p_u
            )
            total_evals = total_evals + f_vis.to(dtype=torch.int64).sum()
            row_bad = row_bad | (f_vis & (~fin_f)).any(dim=-1)

            ns_f = self.node_start.gather(1, f_idx.reshape(self.bsz, -1)).reshape(f_idx.shape)
            elig = f_vis & (u_f >= best_raw_lb.unsqueeze(-1)) if cfg.use_safe_threshold_prune else f_vis
            sel_mask, ch_slots, ch_val = stable_select_topw_device_v80(u_f, ns_f, elig, q_j)
            closed_vis = f_vis & (~sel_mask)

            row_bad = row_bad | (closed_vis & (~torch.isfinite(mv_f).all(dim=-1))).any(dim=-1)
            m_cur, z_cur, o_cur = _online_softmax_merge(
                m_cur, z_cur, o_cur, mdot_f * inv_sqrt_d, mv_f, closed_vis, mult_weights=cnt_f
            )
            if cfg.compute_certificates:
                cu_vals = torch.where(closed_vis, u_f, torch.full_like(u_f, float("-inf")))
                max_closed_u = torch.maximum(max_closed_u, cu_vals.amax(dim=-1))
                sp_vals = torch.where(
                    closed_vis & fin_f,
                    (u_f - l_f).clamp_min(0.0) * inv_sqrt_d,
                    torch.where(closed_vis, torch.full_like(u_f, float("inf")), torch.zeros_like(u_f)),
                )
                max_spread = torch.maximum(max_spread, sp_vals.amax(dim=-1))
                uh_scaled = torch.where(closed_vis & fin_f, u_f * inv_sqrt_d, torch.full_like(u_f, float("-inf")))
                has_cl = (closed_vis & fin_f).any(dim=-1)
                uh_mx = uh_scaled.amax(dim=-1)
                uh_mx_safe = torch.where(has_cl & torch.isfinite(uh_mx), uh_mx, torch.zeros_like(uh_mx))
                uh_sum = torch.where(
                    closed_vis & fin_f,
                    cnt_f * torch.exp(uh_scaled - uh_mx_safe.unsqueeze(-1)),
                    torch.zeros_like(uh_scaled),
                ).sum(dim=-1)
                has_prev = log_h_s > 0.0
                hm_new = torch.where(
                    has_prev & has_cl,
                    torch.maximum(log_h_m, uh_mx_safe),
                    torch.where(has_cl, uh_mx_safe, log_h_m),
                )
                hm_safe = torch.where(torch.isfinite(hm_new), hm_new, torch.zeros_like(hm_new))
                log_h_s = (
                    torch.where(has_prev, torch.exp(log_h_m - hm_safe), torch.zeros_like(log_h_m)) * log_h_s
                    + torch.where(has_cl, torch.exp(uh_mx_safe - hm_safe), torch.zeros_like(uh_mx_safe)) * uh_sum
                )
                log_h_m = hm_safe

            if lvl > 0:
                total_splits = total_splits + sel_mask.to(dtype=torch.int64).sum()
                if q_j > 0:
                    sn_idx = f_idx.gather(-1, ch_slots).reshape(self.bsz, -1)
                    lc = self.node_left.gather(1, sn_idx).reshape(self.bsz, self.h_kv, g_rep, 1, q_j)
                    rc = self.node_right.gather(1, sn_idx).reshape(self.bsz, self.h_kv, g_rep, 1, q_j)
                    ch_l = l_f.gather(-1, ch_slots)
                    ch_u = u_f.gather(-1, ch_slots)
                    carry_idx = torch.cat((lc, rc), dim=-1)
                    carry_vis = torch.cat((ch_val, ch_val), dim=-1)
                    carry_l = torch.cat((ch_l, ch_l), dim=-1)
                    carry_u = torch.cat((ch_u, ch_u), dim=-1)
                else:
                    carry_idx = torch.zeros((self.bsz, self.h_kv, g_rep, 1, 0), device=dev, dtype=torch.int64)
                    carry_vis = torch.zeros((self.bsz, self.h_kv, g_rep, 1, 0), device=dev, dtype=torch.bool)
                    carry_l = torch.full((self.bsz, self.h_kv, g_rep, 1, 0), float("-inf"), device=dev, dtype=work_dt)
                    carry_u = torch.full((self.bsz, self.h_kv, g_rep, 1, 0), float("inf"), device=dev, dtype=work_dt)
            else:
                row_opens = sel_mask.to(dtype=torch.int64).sum(dim=-1)
                if b_open > 0:
                    op_nodes = f_idx.gather(-1, ch_slots)
                    op_starts = self.node_start.gather(1, op_nodes.reshape(self.bsz, -1)).reshape(
                        self.bsz, self.h_kv, g_rep, 1, b_open
                    )
                    tok_pos = (op_starts.unsqueeze(-1) + page_ar.view(1, 1, 1, 1, 1, p_sz)).clamp(
                        min=0, max=max(0, m_total - 1)
                    )
                    tok_vis = ch_val.unsqueeze(-1).expand(-1, -1, -1, -1, -1, p_sz).reshape(
                        self.bsz, self.h_kv, g_rep, 1, b_open * p_sz
                    )
                    if self.has_key_mask:
                        kv_op = self.key_valid_cache.gather(1, tok_pos.reshape(self.bsz, -1)).reshape(tok_vis.shape)
                        tok_vis = tok_vis & kv_op
                    t_flat = tok_pos.reshape(self.bsz, self.h_kv, g_rep * b_open * p_sz, 1)
                    k_op = self.k_cache.gather(2, t_flat.expand(-1, -1, -1, self.d_k)).to(dtype=work_dt).reshape(
                        self.bsz, self.h_kv, g_rep, 1, b_open * p_sz, self.d_k
                    )
                    v_op = self.v_cache.gather(2, t_flat.expand(-1, -1, -1, self.d_v)).to(dtype=work_dt).reshape(
                        self.bsz, self.h_kv, g_rep, 1, b_open * p_sz, self.d_v
                    )
                    raw_op, raw_op_lb, op_kbad = _exact_dot_and_lb(q_sub, k_op, tok_vis, c_dot, tiny_pad)
                    op_vbad = (tok_vis & (~torch.isfinite(v_op).all(dim=-1))).any(dim=-1)
                    row_bad = row_bad | op_kbad | op_vbad
                    best_raw_lb = torch.maximum(best_raw_lb, raw_op_lb.amax(dim=-1))
                    m_cur, z_cur, o_cur = _online_softmax_merge(m_cur, z_cur, o_cur, raw_op * inv_sqrt_d, v_op, tok_vis)

        o_work = o_cur / z_cur.clamp_min(1e-38)
        o_cast = o_work.to(dtype=self.dtype)
        acc_bad = (
            (~torch.isfinite(z_cur.squeeze(-1)))
            | (z_cur.squeeze(-1) <= 0.0)
            | (~torch.isfinite(o_work).all(dim=-1))
            | (~torch.isfinite(o_cast).all(dim=-1))
        )
        row_bad = row_bad | acc_bad
        best_h = best_raw_lb.reshape(self.bsz, self.h_q, 1)
        bad_h = row_bad.reshape(self.bsz, self.h_q, 1)
        opens_h = row_opens.reshape(self.bsz, self.h_q, 1)

        step_hist = torch.zeros((b_open + 1,), device=dev, dtype=torch.int64)
        flat_op = opens_h.reshape(-1)
        ovf_mask = (flat_op < 0) | (flat_op > b_open)
        hist_ovf = ovf_mask.to(dtype=torch.int64).sum()
        step_hist.scatter_add_(0, flat_op.clamp(min=0, max=b_open), (~ovf_mask).to(dtype=torch.int64))
        self.decode_hist.add_(step_hist)

        if cfg.compute_certificates:
            mcu_h = max_closed_u.reshape(self.bsz, self.h_q, 1)
            cert_h = (~bad_h) & torch.isfinite(best_h) & (mcu_h < best_h)
            # Uncertified rows MUST remain unresolved (`R2-03`)!
            unres_h = bad_h | (~cert_h)
            log_z0 = m_cur.squeeze(-1) + torch.log(z_cur.squeeze(-1).clamp_min(1e-38))
            has_h = log_h_s > 0.0
            log_h_val = log_h_m + torch.log(log_h_s.clamp_min(1e-38))
            eta_raw = torch.where(
                has_h,
                torch.exp((log_h_val - log_z0).clamp(min=-80.0, max=80.0)) * (1.0 + 8.0 * eps_w),
                torch.zeros_like(log_z0),
            )
            eta_c = torch.where(row_bad, torch.ones_like(eta_raw), eta_raw.clamp(min=0.0, max=1.0)).reshape(self.bsz, self.h_q, 1)
            sp_c = torch.where(row_bad, torch.full_like(max_spread, float("inf")), max_spread * (1.0 + 4.0 * eps_w)).reshape(self.bsz, self.h_q, 1)
            one_minus_exp = -torch.expm1(-sp_c.clamp(min=0.0, max=80.0))
            tv_c = torch.where(bad_h, torch.ones_like(eta_c), (eta_c * one_minus_exp * (1.0 + 4.0 * eps_w)).clamp(min=0.0, max=1.0))
            kl_c = torch.where(bad_h, torch.full_like(eta_c, float("inf")), torch.minimum(eta_c * sp_c, 2.0 * sp_c * tv_c) * (1.0 + 4.0 * eps_w))
        else:
            mcu_h = torch.full_like(best_h, float("inf"))
            cert_h = torch.zeros_like(bad_h)
            unres_h = torch.ones_like(bad_h)
            eta_c = torch.ones((self.bsz, self.h_q, 1), device=dev, dtype=work_dt)
            sp_c = torch.full((self.bsz, self.h_q, 1), float("inf"), device=dev, dtype=work_dt)
            tv_c = torch.ones((self.bsz, self.h_q, 1), device=dev, dtype=work_dt)
            kl_c = torch.full((self.bsz, self.h_q, 1), float("inf"), device=dev, dtype=work_dt)

        return o_cast.reshape(self.bsz, self.h_q, 1, self.d_v).transpose(1, 2), AdaptiveAttentionStatsV80(
            argmax_certified=cert_h,
            row_unresolved=unres_h,
            best_exact_raw=best_h,
            max_closed_u=mcu_h,
            eta_ub=eta_c,
            max_closed_spread=sp_c,
            tv_bound=tv_c,
            kl_bound=kl_c,
            opened_pages=opens_h,
            opened_histogram=step_hist,
            histogram_overflow=hist_ovf,
            total_splits=total_splits,
            total_envelope_evals=total_evals,
        )


# ============================================================================
# SECTION 6: Unbounded Exact Best-First Branch-and-Bound Diagnostic Oracle (`B07`)
# ============================================================================


def adaptive_best_first_diagnostic_oracle_v80(
    q_row: Tensor,
    k_seq: Tensor,
    v_seq: Tensor,
    cfg: AdaptiveDyadicConfigV80,
) -> dict[str, Any]:
    """Single-query exact best-first branch-and-bound diagnostic oracle (`B07` hardened, non-timed)."""
    import heapq

    t_len, d_k = int(k_seq.size(0)), int(k_seq.size(1))
    dev = q_row.device
    k4 = k_seq.view(1, t_len, 1, d_k).to(dtype=torch.float64)
    v4 = v_seq.view(1, t_len, 1, int(v_seq.size(1))).to(dtype=torch.float64)
    seg_s = torch.zeros((1, t_len), device=dev, dtype=torch.int64)
    seg_e = torch.full((1, t_len), t_len, device=dev, dtype=torch.int64)
    lay = compute_adaptive_tree_layout_v80(t_len, cfg)
    tree = build_adaptive_envelope_tree_v80(k4, v4, seg_s, seg_e, cfg, lay)

    h_sinks = min(cfg.sink_tokens, max(0, t_len - cfg.window_size))
    n_pages = max(0, t_len - cfg.window_size - cfg.sink_tokens) // cfg.page_size
    rem_end = h_sinks + n_pages * cfg.page_size

    qf = q_row.to(dtype=torch.float64)
    kf = k_seq.to(dtype=torch.float64)
    vf = v_seq.to(dtype=torch.float64)
    inputs_finite = bool(torch.isfinite(qf).all().item() and torch.isfinite(kf).all().item() and torch.isfinite(vf).all().item())
    c_dot, _, tiny_pad = _rounding_consts(torch.float64, d_k)

    with _no_autocast_ctx(dev):
        exact_scores = torch.matmul(kf, qf)
        abs_scores = torch.matmul(kf.abs(), qf.abs())
        score_err = c_dot * abs_scores + tiny_pad
        score_lb = exact_scores - score_err
        score_ub = exact_scores + score_err

    if not inputs_finite or not bool(torch.isfinite(exact_scores).all().item()):
        return {
            "true_argmax": -1,
            "true_max": None,
            "found_tok": -1,
            "found_max": None,
            "exact_argmax_recovered": False,
            "strict_certified": False,
            "inputs_finite": False,
            "max_remaining_closed_u": None,
            "splits": 0,
            "pages_opened": 0,
            "total_remote_pages": n_pages,
        }

    true_argmax = int(exact_scores.argmax().item())
    true_max = float(exact_scores[true_argmax].item())

    evaluated_idx = list(range(0, h_sinks)) + list(range(rem_end, t_len))
    best_exact = max((float(exact_scores[i].item()) for i in evaluated_idx), default=float("-inf"))
    best_exact_lb = max((float(score_lb[i].item()) for i in evaluated_idx), default=float("-inf"))
    best_tok = max(evaluated_idx, key=lambda i: float(exact_scores[i].item())) if evaluated_idx else -1

    q_grp = qf.view(1, 1, 1, 1, d_k)
    q_norm_ub = _safe_l2_norm_ub(q_grp, dim=-1).to(dtype=torch.float64)
    rot_eff = min(cfg.rotary_dim, d_k)
    use_pair = (cfg.envelope_mode == "box_ball_pair") and (tree.node_pair_rho is not None) and (rot_eff >= 2)
    q_pnorm_ub = _rotary_pair_norms_ub(q_grp, rot_eff, cfg.rope_layout).to(dtype=torch.float64) if use_pair else None

    def _bound_node(slot: int, p_l: float, p_u: float) -> tuple[float, float]:
        fi = torch.full((1, 1, 1, 1, 1), slot, device=dev, dtype=torch.int64)
        fv = torch.ones((1, 1, 1, 1, 1), device=dev, dtype=torch.bool)
        pl_t = torch.full((1, 1, 1, 1, 1), p_l, device=dev, dtype=torch.float64)
        pu_t = torch.full((1, 1, 1, 1, 1), p_u, device=dev, dtype=torch.float64)
        u_t, l_t, _, _, _ = score_envelopes_device_v80(q_grp, q_norm_ub, q_pnorm_ub, tree, fi, fv, pl_t, pu_t)
        return float(l_t.item()), float(u_t.item())

    pq: list[tuple[float, int, int, int, int, float, float]] = []
    max_rejected_u = float("-inf")
    n_cur = n_pages
    for lvl in range(lay.n_levels):
        w_blk = lay.level_widths[lvl]
        off = lay.level_offsets[lvl]
        n_older = max(0, n_cur - 2) // 2
        k_keep = n_cur - 2 * n_older
        for r in range(k_keep):
            a_start = h_sinks + (2 * n_older + r) * w_blk
            sl = off + (a_start // w_blk)
            nl, nu = _bound_node(sl, float("-inf"), float("inf"))
            heapq.heappush(pq, (-nu, 0 if lvl > 0 else 1, a_start, lvl, sl, nl, nu))
        n_cur = n_older

    splits = 0
    pages_opened = 0
    while pq and (-pq[0][0]) >= best_exact_lb:
        _neg_u, _is_leaf, a_start, lvl, sl, nl, nu = heapq.heappop(pq)
        if lvl > 0:
            splits += 1
            ls = int(tree.node_left_child[0, sl].item())
            rs = int(tree.node_right_child[0, sl].item())
            la = int(tree.node_start[0, ls].item())
            ra = int(tree.node_start[0, rs].item())
            for cs, ca in ((ls, la), (rs, ra)):
                cl, cu = _bound_node(cs, nl, nu)
                if cu >= best_exact_lb:
                    heapq.heappush(pq, (-cu, 0 if (lvl - 1) > 0 else 1, ca, lvl - 1, cs, cl, cu))
                else:
                    # Track rejected children's upper bounds cleanly (`B07`)!
                    if cu > max_rejected_u:
                        max_rejected_u = cu
        else:
            pages_opened += 1
            for i in range(a_start, a_start + cfg.page_size):
                si_val = float(exact_scores[i].item())
                si_lb = float(score_lb[i].item())
                evaluated_idx.append(i)
                if si_val > best_exact:
                    best_exact = si_val
                    best_tok = i
                if si_lb > best_exact_lb:
                    best_exact_lb = si_lb

    pq_top_u = (-pq[0][0]) if pq else float("-inf")
    max_rem_u = max(max_rejected_u, pq_top_u)
    # Symmetric interval separation guard against FP64 catastrophic cancellation (`R2-03`, `R3-03`):
    # `best_tok` is strictly certified ONLY if `score_lb[best_tok]` strictly exceeds EVERY
    # competing evaluated token's upper bound `score_ub[j]` AND every remaining closed upper bound!
    best_tok_lb = float(score_lb[best_tok].item()) if best_tok >= 0 else float("-inf")
    eval_uncertain_flip = (not math.isfinite(best_tok_lb)) or any(
        float(score_ub[j].item()) >= best_tok_lb
        for j in evaluated_idx
        if j != best_tok
    )
    strict_cert = math.isfinite(best_tok_lb) and (max_rem_u < best_tok_lb) and (not eval_uncertain_flip)
    return {
        "true_argmax": true_argmax,
        "true_max": true_max,
        "found_tok": best_tok,
        "found_max": best_exact,
        "exact_argmax_recovered": (not eval_uncertain_flip) and abs(best_exact - true_max) <= 1e-12,
        "strict_certified": strict_cert,
        "inputs_finite": True,
        "max_remaining_closed_u": max_rem_u if math.isfinite(max_rem_u) else None,
        "splits": splits,
        "pages_opened": pages_opened,
        "total_remote_pages": n_pages,
    }


# ============================================================================
# SECTION 7: Token-Exact Probes, Strict Scoring, Qwen3.5/Qwen2.5 HF Wrappers & Live Runner
# ============================================================================


@dataclass(frozen=True)
class RetrievalProbeV80:
    """Deterministic multi-depth, multi-distractor complete-answer retrieval probe (`B16`, `B22`)."""

    probe_id: str
    context_length: int
    depth_target: float
    depth_actual: float
    num_decoys: int
    decoys_before_target: int
    decoys_after_target: int
    seed: int
    prompt_text: str
    prompt_token_ids: tuple[int, ...] | None
    needle_token_span: tuple[int, int] | None
    page_crossing: bool | None
    target_vault_id: str
    expected_answer: str
    prompt_sha256: str
    decoy_placement_policy: str = "proportional_two_sided"


_FILLER_SENTENCES_V80: tuple[str, ...] = (
    "The archival index records routine meteorological readings across coastal stations throughout the autumn quarter.",
    "Standard maintenance schedules for regional rail corridors follow quarterly inspection timetables without incident.",
    "Municipal water treatment facilities publish weekly turbidity and mineralization logs for public transparency.",
    "Botanical surveys along the northern ridge document gradual seasonal shifts in alpine lichen coverage.",
    "Commercial shipping manifests summarize bulk grain tonnage arriving at port terminals each Tuesday morning.",
    "Observatory calibration logs verify meridian transit alignment prior to scheduled photometric exposures.",
)

_MAX_UNIQUE_DECOYS_V80: int = 899_999  # 100000..999999 = 900,000 IDs minus 1 target (`B14`)


def _sample_unique_vault_records(rng: random.Random, num_decoys: int) -> tuple[str, str, list[tuple[str, str]]]:
    if num_decoys > _MAX_UNIQUE_DECOYS_V80:
        raise ValueError(f"num_decoys={num_decoys} exceeds unique ID space {_MAX_UNIQUE_DECOYS_V80} (`B14`)")
    shared_pfx = f"VX{rng.randint(10, 99)}"
    ans_pfx = f"{rng.randint(10, 99)}"
    used_ids: set[str] = set()
    used_ans: set[str] = set()

    def _uniq_id() -> str:
        while True:
            cand = f"{shared_pfx}-{rng.randint(100000, 999999)}"
            if cand not in used_ids:
                used_ids.add(cand)
                return cand

    def _uniq_ans() -> str:
        while True:
            cand = f"{ans_pfx}{rng.randint(0, 999999):06d}" if num_decoys >= 9000 else f"{ans_pfx}{rng.randint(0, 9999):04d}"
            if cand not in used_ans:
                used_ans.add(cand)
                return cand

    tgt_id = _uniq_id()
    tgt_ans = _uniq_ans()
    decoys = [(_uniq_id(), _uniq_ans()) for _ in range(num_decoys)]
    return tgt_id, tgt_ans, decoys


def generate_multidepth_distractor_probes_v80(
    *,
    context_lengths: Sequence[int] = (2048, 8192),
    depths: Sequence[float] = (0.05, 0.25, 0.50, 0.75, 0.95),
    decoy_counts: Sequence[int] = (0, 8, 64),
    trials_per_cell: int = 1,
    seed: int = 20261219,
    tokenizer: Any | None = None,
    page_size: int = 16,
    chars_per_token_est: float = 4.0,
) -> list[RetrievalProbeV80]:
    """Generate deterministic multi-depth, two-sided-decoy complete-answer passkey probes (`B14`, `B16`, `B22`, `R3-09`).

    When `tokenizer` is provided (always used in live runs!), builds prompts strictly in **exact
    token counts**:
      - Guarantees `len(prompt_ids) <= context_length` with ZERO truncation of `Question:` or needle!
      - Uses proportional two-sided placement (`decoy_placement_policy="proportional_two_sided"`):
        places `n_before = clamp(round(depth * nd), 1, nd - 1)` confusable decoys strictly BEFORE
        the target needle and `n_after = nd - n_before` strictly AFTER the target needle whenever
        `nd >= 2` (guaranteeing distractors on BOTH sides at every depth including `0.05` & `0.95`
        while preserving all requested depth strata without middle collapse; for `nd == 1`, places
        the single decoy on the larger side).
      - Computes exact `needle_token_span`, `depth_actual`, and `page_crossing` on final token IDs!
    """
    seed_i = _validate_seed_strict(seed, "seed")
    tpc = _validate_int_strict(trials_per_cell, "trials_per_cell", min_val=1, max_val=10000)
    p_sz = _validate_int_strict(page_size, "page_size", min_val=2, max_val=_MAX_SAFE_INT_CFG)
    if len(context_lengths) == 0 or len(depths) == 0 or len(decoy_counts) == 0:
        raise ValueError("context_lengths, depths, and decoy_counts must all be nonempty (`B14`)")

    probes: list[RetrievalProbeV80] = []
    probe_counter = 0
    for ctx_len in context_lengths:
        ctx_i = _validate_int_strict(ctx_len, "context_length", min_val=128, max_val=_MAX_SAFE_INT_CFG)
        for depth_raw in depths:
            if isinstance(depth_raw, bool) or not isinstance(depth_raw, (int, float)) or not math.isfinite(float(depth_raw)):
                raise ValueError(f"depth must be finite float in (0, 1), got {depth_raw!r}")
            depth = float(depth_raw)
            if not (0.0 < depth < 1.0):
                raise ValueError(f"depth must be strictly in (0, 1), got {depth}")
            for n_dec in decoy_counts:
                nd = _validate_int_strict(n_dec, "num_decoys", min_val=0, max_val=_MAX_UNIQUE_DECOYS_V80)
                for trial in range(tpc):
                    probe_counter += 1
                    cell_seed = (seed_i ^ (ctx_i * 1000003) ^ (int(round(depth * 1_000_000)) * 9176) ^ (nd * 31337) ^ (trial * 7919)) & _MAX_SEED_INT
                    rng = random.Random(cell_seed)
                    tgt_id, tgt_ans, decoy_pairs = _sample_unique_vault_records(rng, nd)
                    n_digits = len(tgt_ans)
                    tgt_stmt = f"RECORD: The secret passkey for vault {tgt_id} is {tgt_ans}."
                    dec_stmts = [f"RECORD: The secret passkey for vault {did} is {dans}." for did, dans in decoy_pairs]
                    query_suffix = (
                        f"\nQuestion: What is the exact {n_digits}-digit secret passkey for vault {tgt_id}?\n"
                        f"Answer (reply with ONLY the {n_digits}-digit passkey followed by a period):"
                    )
                    # Proportional two-sided decoy split preserves all 5 requested depth strata
                    # `[5%, 25%, 50%, 75%, 95%]` while ALWAYS keeping at least 1 decoy on BOTH sides
                    # whenever `nd >= 2` (`B22`, `R2-08`, `R3-09`)!
                    if nd >= 2:
                        n_before = max(1, min(nd - 1, int(round(depth * float(nd)))))
                    elif nd == 1:
                        n_before = 1 if depth >= 0.5 else 0
                    else:
                        n_before = 0
                    n_after = nd - n_before
                    dec_before = dec_stmts[:n_before]
                    dec_after = dec_stmts[n_before:]

                    if tokenizer is not None:
                        def _tok_ids(txt: str) -> list[int]:
                            out_e = tokenizer(txt, add_special_tokens=False)
                            return [int(x) for x in out_e["input_ids"]]

                        q_ids = _tok_ids(query_suffix)
                        tgt_ids = _tok_ids(" " + tgt_stmt + " ")
                        dec_b_ids = [_tok_ids(" " + s + " ") for s in dec_before]
                        dec_a_ids = [_tok_ids(" " + s + " ") for s in dec_after]
                        filler_pool = [_tok_ids(" " + s) for s in _FILLER_SENTENCES_V80]

                        fixed_cost = len(q_ids) + len(tgt_ids) + sum(len(x) for x in dec_b_ids) + sum(len(x) for x in dec_a_ids)
                        if fixed_cost > ctx_i:
                            raise ValueError(
                                f"context_length={ctx_i} too small for {nd} decoys + needle + question "
                                f"(requires {fixed_cost} tokens; refusing silent Question truncation `B22`!)"
                            )
                        rem_filler = ctx_i - fixed_cost
                        target_body_budget = ctx_i - len(q_ids)
                        # Allocate filler tokens before vs after target to hit requested `depth` cleanly
                        dec_b_tot = sum(len(x) for x in dec_b_ids)
                        desired_before_start = int(round(depth * float(max(1, target_body_budget - len(tgt_ids)))))
                        filler_before_toks = max(0, min(rem_filler, desired_before_start - dec_b_tot))
                        filler_after_toks = rem_filler - filler_before_toks

                        def _build_half_tokens(dec_list: list[list[int]], fill_budget: int) -> list[int]:
                            # Interleave decoys evenly across filler segments
                            n_segs = len(dec_list) + 1
                            base_seg = fill_budget // n_segs
                            extra_seg = fill_budget % n_segs
                            buf: list[int] = []
                            for si in range(n_segs):
                                seg_b = base_seg + (1 if si < extra_seg else 0)
                                taken = 0
                                while taken < seg_b:
                                    f_toks = filler_pool[rng.randrange(len(filler_pool))]
                                    take_n = min(len(f_toks), seg_b - taken)
                                    buf.extend(f_toks[:take_n])
                                    taken += take_n
                                if si < len(dec_list):
                                    buf.extend(dec_list[si])
                            return buf

                        left_ids = _build_half_tokens(dec_b_ids, filler_before_toks)
                        needle_start = len(left_ids)
                        needle_end = needle_start + len(tgt_ids)
                        right_ids = _build_half_tokens(dec_a_ids, filler_after_toks)
                        all_ids = left_ids + tgt_ids + right_ids + q_ids
                        if len(all_ids) != ctx_i:
                            raise AssertionError(f"Token-exact prompt length {len(all_ids)} != {ctx_i}")
                        prompt_text = tokenizer.decode(all_ids, skip_special_tokens=False)
                        depth_actual = float(needle_start) / float(max(1, len(all_ids) - len(q_ids)))
                        page_crossing = (needle_start // p_sz) != (max(needle_start, needle_end - 1) // p_sz)
                        prompt_ids_tup: tuple[int, ...] | None = tuple(all_ids)
                        span_tup: tuple[int, int] | None = (needle_start, needle_end)
                        sha_src = json.dumps(all_ids, separators=(",", ":")).encode("utf-8")
                    else:
                        target_chars = int(ctx_i * chars_per_token_est)
                        fixed_chars = len(query_suffix) + len(tgt_stmt) + sum(len(s) + 1 for s in dec_stmts)
                        body_budget = max(0, target_chars - fixed_chars)
                        before_chars = int(round(depth * body_budget))
                        after_chars = body_budget - before_chars

                        def _build_half_text(dec_list: list[str], char_budget: int) -> str:
                            n_segs = len(dec_list) + 1
                            base_c = char_budget // n_segs
                            parts: list[str] = []
                            for si in range(n_segs):
                                cur = 0
                                while cur < base_c:
                                    s = _FILLER_SENTENCES_V80[rng.randrange(len(_FILLER_SENTENCES_V80))]
                                    parts.append(s)
                                    cur += len(s) + 1
                                if si < len(dec_list):
                                    parts.append(dec_list[si])
                            return " ".join(parts)

                        left_txt = _build_half_text(dec_before, before_chars)
                        right_txt = _build_half_text(dec_after, after_chars)
                        body_txt = " ".join(p for p in (left_txt, tgt_stmt, right_txt) if p)
                        prompt_text = body_txt + query_suffix
                        tgt_pos_c = len(left_txt) + (1 if left_txt else 0)
                        depth_actual = float(tgt_pos_c) / float(max(1, len(body_txt)))
                        prompt_ids_tup = None
                        span_tup = None
                        page_crossing = None
                        sha_src = prompt_text.encode("utf-8")

                    # Collision-free probe_id (`B16`: full 6-decimal depth + sequential counter!)
                    pid = f"p{probe_counter:05d}_L{ctx_i}_d{int(round(depth * 1_000_000)):06d}_dec{nd}_t{trial}"
                    probes.append(
                        RetrievalProbeV80(
                            probe_id=pid,
                            context_length=ctx_i,
                            depth_target=depth,
                            depth_actual=depth_actual,
                            num_decoys=nd,
                            decoys_before_target=n_before,
                            decoys_after_target=n_after,
                            seed=cell_seed,
                            prompt_text=prompt_text,
                            prompt_token_ids=prompt_ids_tup,
                            needle_token_span=span_tup,
                            page_crossing=page_crossing,
                            target_vault_id=tgt_id,
                            expected_answer=tgt_ans,
                            prompt_sha256=hashlib.sha256(sha_src).hexdigest(),
                            decoy_placement_policy="proportional_two_sided",
                        )
                    )
    return probes


def score_complete_answer_v80(
    generated_text: str,
    expected_answer: str,
    *,
    generated_token_ids: Sequence[int] | None = None,
    expected_first_token_id: int | None = None,
    require_period_delimiter: bool = True,
) -> tuple[bool, bool]:
    """Strict complete-answer & token-ID first-token scorer (`B23`).

    - Rejects trailing extra answers/text (`123456. WRONG`, `123456 888888`, `123456/777`, `1234567`).
    - When `require_period_delimiter=True`, requires the exact answer followed by `.` (and optional
      trailing whitespace/newline only — ZERO non-whitespace tokens after the delimiter!).
    - When `generated_token_ids` and `expected_first_token_id` are supplied, scores
      `first_token_exact` strictly on tokenizer token IDs!
    """
    stripped = generated_text.strip()
    if require_period_delimiter:
        complete_ok = stripped == f"{expected_answer}."
    else:
        complete_ok = (stripped == expected_answer) or (stripped == f"{expected_answer}.")

    if generated_token_ids is not None and expected_first_token_id is not None:
        first_ok = len(generated_token_ids) > 0 and int(generated_token_ids[0]) == int(expected_first_token_id)
    else:
        first_ok = len(stripped) > 0 and len(expected_answer) > 0 and stripped[0] == expected_answer[0]
    return complete_ok, first_ok


def _infer_attn_head_geometry(orig_attn: nn.Module) -> tuple[int, int, int]:
    """Safely infer `(num_heads, num_kv_heads, head_dim)` for BOTH Qwen2.5 AND gated Qwen3.5 (`B17`).

    NEVER uses `q_proj.out_features // head_dim` alone (which doubles `num_heads` on Qwen3.5's 2x gated `q_proj`!).
    """
    head_dim = int(getattr(orig_attn, "head_dim"))
    cfg = getattr(orig_attn, "config", None)
    if cfg is not None and hasattr(cfg, "num_attention_heads"):
        num_heads = int(getattr(cfg, "num_attention_heads"))
    elif hasattr(orig_attn, "num_heads"):
        num_heads = int(getattr(orig_attn, "num_heads"))
    elif hasattr(orig_attn, "o_proj"):
        # `o_proj.in_features` is ALWAYS `num_heads * head_dim` even when `q_proj` is 2x gated!
        num_heads = int(orig_attn.o_proj.in_features) // head_dim
    else:
        num_heads = int(orig_attn.q_proj.out_features) // head_dim

    if cfg is not None and hasattr(cfg, "num_key_value_heads"):
        num_kv_heads = int(getattr(cfg, "num_key_value_heads"))
    elif hasattr(orig_attn, "num_key_value_heads"):
        num_kv_heads = int(getattr(orig_attn, "num_key_value_heads"))
    else:
        num_kv_heads = int(orig_attn.k_proj.out_features) // head_dim

    return num_heads, num_kv_heads, head_dim


def _detect_rotary_dim_from_config(model_cfg: Any, head_dim: int) -> int:
    """Extract exact `rotary_dim` inspecting `text_config`, `rope_parameters`, and `partial_rotary_factor` (`B17`)."""
    txt_cfg = getattr(model_cfg, "text_config", model_cfg)
    p_rot: float | None = None
    for attr in ("rope_parameters", "rope_scaling"):
        rp = getattr(txt_cfg, attr, None)
        if isinstance(rp, dict) and rp.get("partial_rotary_factor") is not None:
            p_rot = float(rp["partial_rotary_factor"])
            break
        if rp is not None and getattr(rp, "partial_rotary_factor", None) is not None:
            p_rot = float(getattr(rp, "partial_rotary_factor"))
            break
    if p_rot is None and getattr(txt_cfg, "partial_rotary_factor", None) is not None:
        p_rot = float(getattr(txt_cfg, "partial_rotary_factor"))
    if p_rot is None:
        p_rot = 1.0
    rot_dim = int(round(head_dim * p_rot))
    if rot_dim % 2 != 0:
        rot_dim -= 1
    return max(0, min(head_dim, rot_dim))


def _extract_key_valid_mask_from_attn_mask(attention_mask: Tensor | None, bsz: int, kv_len: int) -> Tensor | None:
    """Validate and convert compact 2D `[B, K]` HF `attention_mask` into key validity `[B, K]` (`B19`, `R3-05`, `#786`).

    Strictly enforces the causal-plus-shared-key-padding contract across ALL backends with ZERO
    CUDA host syncs: rejects 4D / arbitrary query-or-head-specific masks fail-closed (patched HF
    models preserve compact 2D masks automatically before `create_causal_mask` via `R3-08`).
    """
    if attention_mask is None:
        return None
    if not isinstance(attention_mask, Tensor):
        raise ValueError(f"attention_mask must be None or a 2D Tensor, got {type(attention_mask).__name__} (`R3-05`)")
    if attention_mask.ndim != 2:
        raise ValueError(
            f"Unsupported {attention_mask.ndim}D attention_mask (shape {tuple(attention_mask.shape)}): "
            "only None or compact 2D [B, K] causal-plus-key-padding masks are supported across all backends "
            "(query/head-specific 4D masks and quadratic [B, 1, T, T] masks are rejected fail-closed `R3-05`, `#786`)."
        )
    if tuple(attention_mask.shape) != (bsz, kv_len):
        raise ValueError(
            f"2D attention_mask shape {tuple(attention_mask.shape)} != expected ({bsz}, {kv_len}) (`R3-05`)."
        )
    if attention_mask.dtype == torch.bool:
        return attention_mask
    return attention_mask != 0


def _get_hf_cache_seq_len(hf_cache: Any, layer_idx: int) -> int | None:
    """Read current cached sequence length for `layer_idx` from an HF Cache object (`R3-06`)."""
    if hf_cache is None:
        return None
    if hasattr(hf_cache, "layers"):
        try:
            if layer_idx < len(hf_cache.layers):
                lyr = hf_cache.layers[layer_idx]
                return int(lyr.get_seq_length()) if hasattr(lyr, "get_seq_length") else 0
            return 0
        except Exception:
            pass
    if hasattr(hf_cache, "key_cache"):
        try:
            if layer_idx < len(hf_cache.key_cache):
                return int(hf_cache.key_cache[layer_idx].size(-2))
            return 0
        except Exception:
            pass
    if hasattr(hf_cache, "get_seq_length"):
        try:
            return int(hf_cache.get_seq_length(layer_idx))
        except TypeError:
            try:
                return int(hf_cache.get_seq_length())
            except Exception:
                pass
        except Exception:
            pass
    return None


def _invalidate_stats_for_prefix_mismatch(
    st: AdaptiveAttentionStatsV80,
    prefix_changed_b: Tensor,
) -> AdaptiveAttentionStatsV80:
    """Fail-closed device-side certificate invalidation if historical key_valid prefix mutated on CUDA (`R4-04`, `#666` pure)."""
    bad = prefix_changed_b.view(-1, 1, 1).expand_as(st.argmax_certified)
    return _dc_replace(
        st,
        argmax_certified=st.argmax_certified & (~bad),
        row_unresolved=st.row_unresolved | bad,
        best_exact_raw=torch.where(bad, torch.full_like(st.best_exact_raw, float("nan")), st.best_exact_raw),
        max_closed_u=torch.where(bad, torch.full_like(st.max_closed_u, float("inf")), st.max_closed_u),
        eta_ub=torch.where(bad, torch.ones_like(st.eta_ub), st.eta_ub),
        max_closed_spread=torch.where(bad, torch.full_like(st.max_closed_spread, float("inf")), st.max_closed_spread),
        tv_bound=torch.where(bad, torch.ones_like(st.tv_bound), st.tv_bound),
        kl_bound=torch.where(bad, torch.full_like(st.kl_bound, float("inf")), st.kl_bound),
    )


class AdaptiveDyadicHFAttentionWrapperV80(nn.Module):
    """Non-invasive HF self-attention wrapper for Qwen2.5 & Qwen3.5 LM/VLM full-attention layers (`B17`–`B20`, `B25`, `R3-05`, `R3-06`, `R4-04`, `R4-05`)."""

    def __init__(
        self,
        orig_attn: nn.Module,
        layer_idx: int,
        cfg: AdaptiveDyadicConfigV80,
        max_seqlen: int,
    ) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.max_seqlen = max_seqlen
        self._cache: AdaptiveDyadicDecodeCacheV80 | None = None
        self._hf_caches: weakref.WeakKeyDictionary[Any, AdaptiveDyadicDecodeCacheV80] = weakref.WeakKeyDictionary()
        self.last_stats: AdaptiveAttentionStatsV80 | None = None
        self.prefill_stats: list[AdaptiveAttentionStatsV80] = []
        self.decode_stats: list[AdaptiveAttentionStatsV80] = []
        self.backend_actual: str = "adaptive_v80" if cfg.routing_mode == "adaptive_envelope" else cfg.routing_mode

    def reset_cache(self) -> None:
        self._cache = None
        self._hf_caches.clear()
        self.last_stats = None
        self.prefill_stats.clear()
        self.decode_stats.clear()

    def _resolve_hf_cache_state(
        self, q_len: int, bsz: int, hf_cache: Any
    ) -> tuple[bool, AdaptiveDyadicDecodeCacheV80 | None]:
        """Resolve per-HF-cache private KV state with fail-closed lifecycle enforcement (`R3-06`, `R4-05`).

        - Absent `hf_cache is None`: ALWAYS starts a fresh independent prefill (never inherits stale state!).
        - Multiple interleaved `DynamicCache` instances: each owns its own private KV cache in `_hf_caches`.
        - Unowned non-empty `hf_cache` (`hf_len > 0` without a private entry), chunked `q_len > 1` onto
          non-empty cache, or mismatched `hf_len`/`bsz`: fails closed with `ValueError`.
        """
        if hf_cache is None:
            return True, None
        existing = self._hf_caches.get(hf_cache)
        hf_len = _get_hf_cache_seq_len(hf_cache, self.layer_idx)
        if q_len > 1:
            if hf_len is not None and hf_len > 0:
                raise ValueError(
                    f"Unsupported multi-token continuation (q_len={q_len}) onto non-empty HF cache "
                    f"(seq_len={hf_len}) at layer {self.layer_idx} (`R4-05`)."
                )
            return True, None
        # q_len == 1
        if existing is not None:
            if hf_len is not None and hf_len == 0:
                return True, None
            if existing.bsz != bsz or (hf_len is not None and hf_len != existing.cur_len):
                raise ValueError(
                    f"HF cache state mismatch at layer {self.layer_idx}: hf_len={hf_len}, "
                    f"private_len={existing.cur_len}, bsz={bsz}/{existing.bsz} (`R4-05`)."
                )
            return False, existing
        if hf_len is not None and hf_len > 0:
            raise ValueError(
                f"Cannot resume unowned non-empty HF cache (seq_len={hf_len}) at layer {self.layer_idx} "
                "without matching private KV state (`R4-05`)."
            )
        return True, None

    def _bind_private_cache(self, hf_cache: Any, priv_cache: AdaptiveDyadicDecodeCacheV80) -> None:
        self._cache = priv_cache
        if hf_cache is not None:
            self._hf_caches[hf_cache] = priv_cache

    def _apply_rotary_pos_emb(self, q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
        rot_dim = int(cos.size(-1))
        q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
        k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]

        def _rot_half(x: Tensor) -> Tensor:
            h = x.size(-1) // 2
            return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

        c = cos.unsqueeze(1) if cos.ndim == 3 else cos
        s = sin.unsqueeze(1) if sin.ndim == 3 else sin
        q_rot = (q_rot * c) + (_rot_half(q_rot) * s)
        k_rot = (k_rot * c) + (_rot_half(k_rot) * s)
        return torch.cat((q_rot, q_pass), dim=-1), torch.cat((k_rot, k_pass), dim=-1)

    def _sync_hf_cache_length(self, past_key_values: Any, q_len: int, bsz: int, dev: torch.device, dtype: torch.dtype) -> None:
        """Keep HF `DynamicCache`/`Cache` length synchronized purely on-device (`B19`, `R2-05`: ZERO `lift_fresh`!)."""
        if past_key_values is None:
            return
        target_len = self._cache.cur_len if self._cache is not None else q_len
        if target_len <= 0:
            return
        # Transformers >=5.x DynamicCache (`layers` list of DynamicLayer): bypass `torch.tensor([])` lazy_initialization!
        if hasattr(past_key_values, "layers"):
            try:
                rep_cls = getattr(past_key_values, "layer_class_to_replicate", None)
                if rep_cls is not None:
                    while len(past_key_values.layers) <= self.layer_idx:
                        past_key_values.layers.append(rep_cls())
                if self.layer_idx < len(past_key_values.layers):
                    lyr = past_key_values.layers[self.layer_idx]
                    cur_hf = int(lyr.get_seq_length()) if hasattr(lyr, "get_seq_length") else 0
                    if cur_hf < target_len:
                        stub = torch.empty((bsz, 1, target_len, 1), device=dev, dtype=dtype)
                        lyr.device = dev
                        lyr.keys = stub
                        lyr.values = stub
                        lyr.is_initialized = True
                    return
            except Exception:
                pass
        # Transformers 4.x DynamicCache (`key_cache` / `value_cache` lists)
        if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
            try:
                kc = past_key_values.key_cache
                vc = past_key_values.value_cache
                while len(kc) <= self.layer_idx:
                    empty_stub = torch.empty((bsz, 1, 0, 1), device=dev, dtype=dtype)
                    kc.append(empty_stub)
                    vc.append(empty_stub)
                if int(kc[self.layer_idx].size(-2)) < target_len:
                    stub = torch.empty((bsz, 1, target_len, 1), device=dev, dtype=dtype)
                    kc[self.layer_idx] = stub
                    vc[self.layer_idx] = stub
                return
            except Exception:
                pass
        if hasattr(past_key_values, "update") and hasattr(past_key_values, "get_seq_length"):
            try:
                cur_hf = int(past_key_values.get_seq_length(self.layer_idx))
                if cur_hf < target_len:
                    stub = torch.empty((bsz, 1, target_len - cur_hf, 1), device=dev, dtype=dtype)
                    past_key_values.update(stub, stub, self.layer_idx)
            except Exception:
                pass

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        attention_mask: Tensor | None = None,
        past_key_values: Any = None,
        past_key_value: Any = None,
        cache: Any = None,
        cache_position: Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, None]:
        orig = self.orig_attn
        bsz, q_len, _ = hidden_states.shape
        num_heads, num_kv_heads, head_dim = _infer_attn_head_geometry(orig)

        q_raw = orig.q_proj(hidden_states)
        gate: Tensor | None = None
        if int(q_raw.size(-1)) == 2 * num_heads * head_dim:
            q_raw, gate = q_raw.view(bsz, q_len, num_heads, 2 * head_dim).chunk(2, dim=-1)
            gate = gate.reshape(bsz, q_len, num_heads * head_dim)
            q = q_raw
        else:
            q = q_raw.view(bsz, q_len, num_heads, head_dim)
        k = orig.k_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim)
        v = orig.v_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim)

        if hasattr(orig, "q_norm") and orig.q_norm is not None:
            q = orig.q_norm(q)
        if hasattr(orig, "k_norm") and orig.k_norm is not None:
            k = orig.k_norm(k)

        q_bhtd = q.transpose(1, 2)
        k_bhtd = k.transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q_bhtd, k_bhtd = self._apply_rotary_pos_emb(q_bhtd, k_bhtd, cos, sin)

        q_in = q_bhtd.transpose(1, 2).contiguous()
        k_in = k_bhtd.transpose(1, 2).contiguous()
        v_in = v.contiguous()

        hf_cache = (
            cache
            if cache is not None
            else (past_key_values if past_key_values is not None else past_key_value)
        )
        use_cache = bool(kwargs.get("use_cache", hf_cache is not None))
        expected_scale = 1.0 / math.sqrt(float(head_dim))
        orig_scale = float(getattr(orig, "scaling", expected_scale))
        if abs(orig_scale - expected_scale) > 1e-5:
            raise ValueError(
                f"Layer {self.layer_idx}: unsupported custom attention scaling {orig_scale} != 1/sqrt({head_dim})"
            )

        if self.cfg.routing_mode == "dense_exact" and hidden_states.is_cuda:
            # Honest CUDA fused SDPA / FA2 dense baseline with strict capacity check (`B19`), finiteness + empty-row
            # checks (`B05`, `R2-06`), immutable-prefix mask enforcement (`R4-04`), per-HF-cache ownership (`R4-05`),
            # compact 2D mask support (`R3-05`, `R3-08`), and ZERO quadratic math fallback (`R2-05`)!
            import warnings as _warnings
            from torch.nn.attention import SDPBackend, sdpa_kernel

            is_prefill_step = True
            prefix_changed_b: Tensor | None = None
            active_cache: AdaptiveDyadicDecodeCacheV80 | None = None
            if use_cache:
                start_fresh, existing_cache = self._resolve_hf_cache_state(q_len, bsz, hf_cache)
                is_prefill_step = start_fresh
                if start_fresh:
                    if q_len > self.max_seqlen:
                        raise ValueError(f"Dense CUDA prefill length {q_len} exceeds max_seqlen={self.max_seqlen}")
                    kv_pre = _extract_key_valid_mask_from_attn_mask(attention_mask, bsz, q_len)
                    active_cache = AdaptiveDyadicDecodeCacheV80(
                        bsz,
                        self.max_seqlen,
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        head_dim,
                        self.cfg,
                        device=hidden_states.device,
                        dtype=hidden_states.dtype,
                    )
                    active_cache.k_cache[:, :, :q_len, :] = k_bhtd
                    active_cache.v_cache[:, :, :q_len, :] = v_in.transpose(1, 2)
                    if kv_pre is not None:
                        active_cache.key_valid_cache[:, :q_len] = kv_pre
                        active_cache.has_key_mask = True
                    active_cache.cur_len = q_len
                    self._bind_private_cache(hf_cache, active_cache)
                else:
                    assert existing_cache is not None
                    active_cache = existing_cache
                    self._cache = active_cache
                    if active_cache.cur_len >= self.max_seqlen:
                        raise ValueError(
                            f"Dense CUDA decode cache full at cur_len={active_cache.cur_len} == max_seqlen={self.max_seqlen}"
                        )
                    t_idx = active_cache.cur_len
                    kv_all = _extract_key_valid_mask_from_attn_mask(attention_mask, bsz, t_idx + 1)
                    if kv_all is not None:
                        # Immutable-prefix mask contract (`R4-04`): NEVER overwrite historical prefix `[:t_idx]`;
                        # track prefix mismatch purely on-device (0 CUDA host syncs!) and invalidate certs!
                        if t_idx > 0:
                            stored_pfx = (
                                active_cache.key_valid_cache[:, :t_idx]
                                if active_cache.has_key_mask
                                else torch.ones((bsz, t_idx), device=hidden_states.device, dtype=torch.bool)
                            )
                            prefix_changed_b = (kv_all[:, :t_idx] != stored_pfx).any(dim=-1)
                        active_cache.key_valid_cache[:, t_idx] = kv_all[:, t_idx]
                        active_cache.has_key_mask = True
                    else:
                        active_cache.key_valid_cache[:, t_idx] = True
                    active_cache.k_cache[:, :, t_idx : t_idx + 1, :] = k_bhtd
                    active_cache.v_cache[:, :, t_idx : t_idx + 1, :] = v_in.transpose(1, 2)
                    active_cache.cur_len = t_idx + 1
                kv_len_cur = active_cache.cur_len
                k_sdpa = active_cache.k_cache[:, :, :kv_len_cur, :]
                v_sdpa = active_cache.v_cache[:, :, :kv_len_cur, :]
                kv_mask_eff = active_cache.key_valid_cache[:, :kv_len_cur] if active_cache.has_key_mask else None
                self._sync_hf_cache_length(hf_cache, q_len, bsz, hidden_states.device, hidden_states.dtype)
            else:
                kv_len_cur = q_len
                k_sdpa = k_bhtd
                v_sdpa = v_in.transpose(1, 2)
                kv_mask_eff = _extract_key_valid_mask_from_attn_mask(attention_mask, bsz, q_len)

            use_gqa = num_heads != num_kv_heads
            has_2d_mask = kv_mask_eff is not None
            is_c = q_len > 1

            fused_ok = False
            sdpa_out: Tensor | None = None
            if not has_2d_mask:
                try:
                    with _warnings.catch_warnings():
                        _warnings.simplefilter("ignore")
                        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                            try:
                                sdpa_out = F.scaled_dot_product_attention(
                                    q_bhtd, k_sdpa, v_sdpa, attn_mask=None, is_causal=is_c, enable_gqa=use_gqa
                                )
                                self.backend_actual = "sdpa_fused_native_gqa"
                                fused_ok = True
                            except TypeError:
                                rep = num_heads // num_kv_heads
                                sdpa_out = F.scaled_dot_product_attention(
                                    q_bhtd,
                                    k_sdpa.repeat_interleave(rep, dim=1),
                                    v_sdpa.repeat_interleave(rep, dim=1),
                                    attn_mask=None,
                                    is_causal=is_c,
                                )
                                self.backend_actual = "sdpa_fused_repeat_kv"
                                fused_ok = True
                except RuntimeError:
                    fused_ok = False

            if fused_ok and sdpa_out is not None:
                attn_out = sdpa_out.transpose(1, 2).contiguous()
                row_ok = (
                    torch.isfinite(q_bhtd).all(dim=-1)
                    & torch.isfinite(sdpa_out).all(dim=-1)
                    & torch.isfinite(k_sdpa).all(dim=-1).all(dim=-1, keepdim=True).repeat_interleave(num_heads // num_kv_heads, dim=1)
                    & torch.isfinite(v_sdpa).all(dim=-1).all(dim=-1, keepdim=True).repeat_interleave(num_heads // num_kv_heads, dim=1)
                )
                zeros_f = torch.zeros((bsz, num_heads, q_len), device=hidden_states.device, dtype=torch.float32)
                zeros_i = torch.zeros((bsz, num_heads, q_len), device=hidden_states.device, dtype=torch.int64)
                hist = torch.zeros((self.cfg.extra_page_budget + 1,), device=hidden_states.device, dtype=torch.int64)
                hist[0] = bsz * num_heads * q_len
                cert = row_ok if self.cfg.compute_certificates else torch.zeros_like(row_ok)
                unres = ~cert
                st = AdaptiveAttentionStatsV80(
                    argmax_certified=cert,
                    row_unresolved=unres,
                    best_exact_raw=torch.full_like(zeros_f, float("nan")),
                    max_closed_u=torch.full_like(zeros_f, float("-inf") if self.cfg.compute_certificates else float("inf")),
                    eta_ub=torch.where(unres, torch.ones_like(zeros_f), zeros_f),
                    max_closed_spread=torch.where(unres, torch.full_like(zeros_f, float("inf")), zeros_f),
                    tv_bound=torch.where(unres, torch.ones_like(zeros_f), zeros_f),
                    kl_bound=torch.where(unres, torch.full_like(zeros_f, float("inf")), zeros_f),
                    opened_pages=zeros_i,
                    opened_histogram=hist,
                    histogram_overflow=torch.zeros((), device=hidden_states.device, dtype=torch.int64),
                    total_splits=torch.zeros((), device=hidden_states.device, dtype=torch.int64),
                    total_envelope_evals=torch.zeros((), device=hidden_states.device, dtype=torch.int64),
                )
            else:
                # Non-quadratic chunked tiled fallback (NEVER falls back to O(T^2) math SDPA at 128K `R2-05`!)
                self.backend_actual = "sdpa_tiled_fallback"
                tiled_q_chk = min(512, max(64, q_len // 4)) if q_len >= 256 else min(64, max(1, q_len))
                tiled_cfg = _dc_replace(self.cfg, query_chunk_size=tiled_q_chk)
                if q_len == 1 and use_cache and not is_prefill_step and active_cache is not None:
                    # Pure-device tiled single-token decode (O(T) memory, O(T) work, respects 2D mask & empty rows!)
                    dev_c = hidden_states.device
                    work_dt_c = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
                    g_rep_c = num_heads // num_kv_heads
                    inv_d_c = 1.0 / math.sqrt(float(head_dim))
                    c_dot_c, _, tiny_c = _rounding_consts(work_dt_c, head_dim)
                    q_s = q_bhtd.to(dtype=work_dt_c).view(bsz, num_kv_heads, g_rep_c, 1, head_dim)
                    m_c = torch.full((bsz, num_kv_heads, g_rep_c, 1, 1), float("-inf"), device=dev_c, dtype=work_dt_c)
                    z_c = torch.zeros((bsz, num_kv_heads, g_rep_c, 1, 1), device=dev_c, dtype=work_dt_c)
                    o_c = torch.zeros((bsz, num_kv_heads, g_rep_c, 1, head_dim), device=dev_c, dtype=work_dt_c)
                    br_c = torch.full((bsz, num_kv_heads, g_rep_c, 1), float("-inf"), device=dev_c, dtype=work_dt_c)
                    r_bad = ~torch.isfinite(q_s).all(dim=-1)
                    k_step = 4096
                    for k0 in range(0, kv_len_cur, k_step):
                        k1 = min(kv_len_cur, k0 + k_step)
                        kc_blk = k_sdpa[:, :, k0:k1, :].to(dtype=work_dt_c).unsqueeze(2).unsqueeze(3).expand(-1, -1, g_rep_c, 1, -1, -1)
                        vc_blk = v_sdpa[:, :, k0:k1, :].to(dtype=work_dt_c).unsqueeze(2).unsqueeze(3).expand(-1, -1, g_rep_c, 1, -1, -1)
                        if kv_mask_eff is not None:
                            v_blk = kv_mask_eff[:, k0:k1].view(bsz, 1, 1, 1, k1 - k0).expand(bsz, num_kv_heads, g_rep_c, 1, k1 - k0)
                        else:
                            v_blk = torch.ones((bsz, num_kv_heads, g_rep_c, 1, k1 - k0), device=dev_c, dtype=torch.bool)
                        raw_b, raw_lb_b, kb = _exact_dot_and_lb(q_s, kc_blk, v_blk, c_dot_c, tiny_c)
                        vb = (v_blk & (~torch.isfinite(vc_blk).all(dim=-1))).any(dim=-1)
                        r_bad = r_bad | kb | vb
                        br_c = torch.maximum(br_c, raw_lb_b.amax(dim=-1))
                        m_c, z_c, o_c = _online_softmax_merge(m_c, z_c, o_c, raw_b * inv_d_c, vc_blk, v_blk)
                    ow = o_c / z_c.clamp_min(1e-38)
                    oc = ow.to(dtype=hidden_states.dtype)
                    r_bad = r_bad | (~torch.isfinite(z_c.squeeze(-1))) | (z_c.squeeze(-1) <= 0.0) | (~torch.isfinite(ow).all(dim=-1)) | (~torch.isfinite(oc).all(dim=-1))
                    attn_out = oc.reshape(bsz, num_heads, 1, head_dim).transpose(1, 2).contiguous()
                    r_bad_h = r_bad.reshape(bsz, num_heads, 1)
                    br_h = torch.where(r_bad_h, torch.full_like(br_c.reshape(bsz, num_heads, 1), float("nan")), br_c.reshape(bsz, num_heads, 1))
                    zf = torch.zeros((bsz, num_heads, 1), device=dev_c, dtype=work_dt_c)
                    zi = torch.zeros((bsz, num_heads, 1), device=dev_c, dtype=torch.int64)
                    hist = torch.zeros((self.cfg.extra_page_budget + 1,), device=dev_c, dtype=torch.int64)
                    hist[0] = bsz * num_heads
                    cert = (~r_bad_h) & torch.isfinite(br_h) if self.cfg.compute_certificates else torch.zeros_like(r_bad_h)
                    unres = ~cert
                    st = AdaptiveAttentionStatsV80(
                        argmax_certified=cert,
                        row_unresolved=unres,
                        best_exact_raw=br_h,
                        max_closed_u=torch.full_like(br_h, float("-inf") if self.cfg.compute_certificates else float("inf")),
                        eta_ub=torch.where(unres, torch.ones_like(zf), zf),
                        max_closed_spread=torch.where(unres, torch.full_like(zf, float("inf")), zf),
                        tv_bound=torch.where(unres, torch.ones_like(zf), zf),
                        kl_bound=torch.where(unres, torch.full_like(zf, float("inf")), zf),
                        opened_pages=zi,
                        opened_histogram=hist,
                        histogram_overflow=torch.zeros((), device=dev_c, dtype=torch.int64),
                        total_splits=torch.zeros((), device=dev_c, dtype=torch.int64),
                        total_envelope_evals=torch.zeros((), device=dev_c, dtype=torch.int64),
                    )
                else:
                    seg_s_c = torch.zeros((bsz, q_len), device=hidden_states.device, dtype=torch.int64)
                    attn_out, st = _dense_causal_attention_tiled_v80(
                        q_in, k_in, v_in, seg_s_c, tiled_cfg, key_valid_mask=kv_mask_eff
                    )
            if prefix_changed_b is not None:
                st = _invalidate_stats_for_prefix_mismatch(st, prefix_changed_b)
            if is_prefill_step or not use_cache:
                self.prefill_stats.append(st)
            else:
                self.decode_stats.append(st)
        elif use_cache:
            start_fresh, existing_cache = self._resolve_hf_cache_state(q_len, bsz, hf_cache)
            if start_fresh:
                kv_mask = _extract_key_valid_mask_from_attn_mask(attention_mask, bsz, q_len)
                new_cache = AdaptiveDyadicDecodeCacheV80(
                    bsz,
                    self.max_seqlen,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    head_dim,
                    self.cfg,
                    device=hidden_states.device,
                    dtype=hidden_states.dtype,
                )
                attn_out, st = new_cache.prefill_init(q_in, k_in, v_in, key_valid_mask=kv_mask)
                self._bind_private_cache(hf_cache, new_cache)
                self.prefill_stats.append(st)
            else:
                assert existing_cache is not None
                self._cache = existing_cache
                t_idx = existing_cache.cur_len
                kv_all = _extract_key_valid_mask_from_attn_mask(attention_mask, bsz, t_idx + 1)
                prefix_changed_b = None
                if kv_all is not None and t_idx > 0:
                    stored_pfx = (
                        existing_cache.key_valid_cache[:, :t_idx]
                        if existing_cache.has_key_mask
                        else torch.ones((bsz, t_idx), device=hidden_states.device, dtype=torch.bool)
                    )
                    prefix_changed_b = (kv_all[:, :t_idx] != stored_pfx).any(dim=-1)
                    if not hidden_states.is_cuda and bool(prefix_changed_b.any().item()):
                        raise ValueError(
                            f"Historical key_valid_mask prefix mutated during cached decode at step {t_idx} "
                            "(immutable-prefix mask contract `R4-04`)."
                        )
                kv_new = kv_all[:, -1] if kv_all is not None else None
                attn_out, st = existing_cache.decode_step(q_in, k_in, v_in, key_valid=kv_new)
                if prefix_changed_b is not None:
                    st = _invalidate_stats_for_prefix_mismatch(st, prefix_changed_b)
                self.decode_stats.append(st)
            self._sync_hf_cache_length(hf_cache, q_len, bsz, hidden_states.device, hidden_states.dtype)
        else:
            kv_mask = _extract_key_valid_mask_from_attn_mask(attention_mask, bsz, q_len)
            attn_out, st = adaptive_dyadic_attention_v80(q_in, k_in, v_in, self.cfg, key_valid_mask=kv_mask)
            self.prefill_stats.append(st)

        self.last_stats = st
        out_flat = attn_out.reshape(bsz, q_len, num_heads * head_dim)
        if gate is not None:
            out_flat = out_flat * torch.sigmoid(gate)
        proj = orig.o_proj(out_flat)
        return proj, None


def _get_hf_text_model(model: nn.Module) -> nn.Module:
    """Resolve inner text model owning `layers` for Qwen2, Qwen3.5 LM, AND Qwen3.5 VLM (`B18`, `R3-08`)."""
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        lm = model.language_model
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm.model
        if hasattr(lm, "layers"):
            return lm
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    if hasattr(model, "layers"):
        return model
    raise ValueError(f"Unsupported HF model structure: {type(model).__name__}")


def _get_hf_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Resolve decoder layers for Qwen2, Qwen3.5 LM, AND Qwen3.5 VLM (`Qwen3_5ForConditionalGeneration`, `B18`)."""
    return _get_hf_text_model(model).layers


def _create_device_safe_hf_cache(config: Any, device: torch.device) -> Any:
    """Create HF `DynamicCache` with device-native linear-attention counters (ZERO CPU `aten.lift_fresh` `R4-06`, `#666`)."""
    from transformers import DynamicCache
    from transformers.cache_utils import (
        DYNAMIC_LAYER_TYPE_MAPPING,
        LinearAttentionCacheLayerMixin,
        get_layer_types_and_kwargs,
    )

    decoder_config = config.get_text_config(decoder=True)
    layer_types, per_layer_kwargs = get_layer_types_and_kwargs(decoder_config)
    layers: list[Any] = []
    for lt, lkw in zip(layer_types, per_layer_kwargs):
        cls = DYNAMIC_LAYER_TYPE_MAPPING[lt]
        if issubclass(cls, LinearAttentionCacheLayerMixin):
            obj = object.__new__(cls)
            num_s = int(lkw.get("number_of_states", 1))
            obj.number_of_states = num_s
            obj.conv_states = dict.fromkeys(range(num_s))
            obj.recurrent_states = dict.fromkeys(range(num_s))
            obj.is_conv_states_initialized = dict.fromkeys(range(num_s), False)
            obj.is_recurrent_states_initialized = dict.fromkeys(range(num_s), False)
            obj.has_previous_state = dict.fromkeys(range(num_s), False)
            obj.conv_kernel_size = dict.fromkeys(range(num_s))
            obj.cumulative_length_linear = torch.zeros((), device=device, dtype=torch.int64)
            obj.device = None
            obj.dtype = None
            obj.record_past = False
            layers.append(obj)
        else:
            layers.append(cls(**lkw))
    cache_obj = DynamicCache.__new__(DynamicCache)
    super(DynamicCache, cache_obj).__init__(layers=layers)
    return cache_obj


class _Qwen35PureLinearAttnWrapperV80(nn.Module):
    """Thin reversible wrapper routing fallback `Qwen3_5GatedDeltaNet` chunk solves to pure-GPU matmul substitution (`R4-06`, `#666`)."""

    def __init__(self, orig_linear_attn: nn.Module) -> None:
        super().__init__()
        self.orig_linear_attn = orig_linear_attn

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        mod = sys.modules.get(type(self.orig_linear_attn).__module__)
        if mod is not None and hasattr(mod, "is_torchdynamo_exporting"):
            orig_fn = getattr(mod, "is_torchdynamo_exporting")
            setattr(mod, "is_torchdynamo_exporting", lambda: True)
            try:
                return self.orig_linear_attn(*args, **kwargs)
            finally:
                setattr(mod, "is_torchdynamo_exporting", orig_fn)
        return self.orig_linear_attn(*args, **kwargs)


def _chord_v80_compact_mask_pre_hook(
    mod: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """Bypass HF's quadratic `[B, 1, T, T]` `create_causal_mask` AND init device-safe hybrid caches (`R3-08`, `R4-06`, `#786`, `#666`)."""
    layer_types = getattr(getattr(mod, "config", None), "layer_types", None)
    if not layer_types:
        return None
    inp_ids = kwargs.get("input_ids", args[0] if len(args) >= 1 else None)
    inp_emb = kwargs.get("inputs_embeds", None)
    q_len: int | None = None
    target_dev: torch.device | None = None
    if isinstance(inp_ids, Tensor) and inp_ids.ndim >= 2:
        q_len = int(inp_ids.size(1))
        target_dev = inp_ids.device
    elif isinstance(inp_emb, Tensor) and inp_emb.ndim >= 2:
        q_len = int(inp_emb.size(1))
        target_dev = inp_emb.device

    new_kwargs = dict(kwargs)
    modified = False

    # R4-06: Device-safe recurrent-cache initialization for hybrid linear+full attention models (ZERO CPU lift_fresh!)
    if target_dev is not None and "linear_attention" in layer_types:
        use_cache_eff = new_kwargs.get("use_cache")
        if use_cache_eff is None:
            use_cache_eff = bool(getattr(getattr(mod, "config", None), "use_cache", False))
        cur_cache = new_kwargs.get("cache")
        if cur_cache is None and "past_key_values" in new_kwargs:
            cur_cache = new_kwargs.get("past_key_values")
        if cur_cache is None and len(args) >= 4:
            cur_cache = args[3]
        if use_cache_eff and cur_cache is None:
            new_kwargs["cache"] = _create_device_safe_hf_cache(mod.config, target_dev)
            if "past_key_values" in new_kwargs and new_kwargs["past_key_values"] is None:
                new_kwargs.pop("past_key_values", None)
            modified = True
        elif cur_cache is not None and hasattr(cur_cache, "layers"):
            for lyr in cur_cache.layers:
                if (
                    hasattr(lyr, "cumulative_length_linear")
                    and getattr(lyr, "device", None) is None
                    and not any(getattr(lyr, "is_conv_states_initialized", {}).values())
                ):
                    cll = lyr.cumulative_length_linear
                    if isinstance(cll, Tensor) and cll.device != target_dev:
                        lyr.cumulative_length_linear = torch.zeros((), device=target_dev, dtype=torch.int64)

    has_kw_am = "attention_mask" in new_kwargs
    am = new_kwargs["attention_mask"] if has_kw_am else (args[1] if len(args) >= 2 else None)
    if isinstance(am, dict):
        return (args, new_kwargs) if modified else None
    if am is not None:
        if not isinstance(am, Tensor) or am.ndim != 2:
            raise ValueError(
                f"Unsupported attention_mask ({type(am).__name__}, ndim={getattr(am, 'ndim', None)}): "
                "only None or compact 2D [B, K] causal-plus-key-padding masks are supported (`R3-05`, `R3-08`, `#786`)."
            )
    linear_mask = None if (am is None or q_len is None or q_len <= 1) else am[:, -q_len:].contiguous()
    mapping = {lt: (linear_mask if lt == "linear_attention" else am) for lt in set(layer_types)}
    if has_kw_am or len(args) < 2:
        new_kwargs["attention_mask"] = mapping
        return args, new_kwargs
    new_args = args[:1] + (mapping,) + args[2:]
    return new_args, new_kwargs


def _remove_compact_mask_hook(text_model: nn.Module) -> None:
    """Remove any installed `R3-08` compact-mask hook or 4.x `_update_causal_mask` wrapper cleanly."""
    handle = getattr(text_model, "_chord_v80_mask_hook_handle", None)
    if handle is not None:
        try:
            handle.remove()
        except Exception:
            pass
        delattr(text_model, "_chord_v80_mask_hook_handle")
    if hasattr(text_model, "_chord_v80_orig_update_causal_mask"):
        orig_fn = getattr(text_model, "_chord_v80_orig_update_causal_mask")
        if orig_fn is None:
            if hasattr(text_model, "_update_causal_mask"):
                delattr(text_model, "_update_causal_mask")
        else:
            text_model._update_causal_mask = orig_fn
        delattr(text_model, "_chord_v80_orig_update_causal_mask")


def patch_hf_model_adaptive_dyadic_v80(
    model: nn.Module,
    cfg: AdaptiveDyadicConfigV80,
    *,
    max_seqlen: int,
) -> list[AdaptiveDyadicHFAttentionWrapperV80]:
    """Transactionally patch full-attention layers + compact 2D mask bypass + pure linear-attn wrapper (`B20`, `R3-08`, `R4-06`)."""
    text_model = _get_hf_text_model(model)
    layers = text_model.layers
    installed: list[tuple[nn.Module, nn.Module]] = []
    installed_linear: list[tuple[nn.Module, nn.Module]] = []
    wrappers: list[AdaptiveDyadicHFAttentionWrapperV80] = []
    hook_installed = False
    try:
        for idx, layer in enumerate(layers):
            if hasattr(layer, "self_attn") and isinstance(layer.self_attn, nn.Module):
                orig = layer.self_attn
                if isinstance(orig, AdaptiveDyadicHFAttentionWrapperV80):
                    orig = orig.orig_attn
                w = AdaptiveDyadicHFAttentionWrapperV80(orig, idx, cfg, max_seqlen)
                layer.self_attn = w
                installed.append((layer, orig))
                wrappers.append(w)
            if hasattr(layer, "linear_attn") and isinstance(layer.linear_attn, nn.Module):
                orig_lin = layer.linear_attn
                if isinstance(orig_lin, _Qwen35PureLinearAttnWrapperV80):
                    orig_lin = orig_lin.orig_linear_attn
                if type(orig_lin).__name__ == "Qwen3_5GatedDeltaNet":
                    layer.linear_attn = _Qwen35PureLinearAttnWrapperV80(orig_lin)
                    installed_linear.append((layer, orig_lin))
        if not wrappers:
            raise ValueError("No `self_attn` full-attention modules found to patch!")
        # Install compact-mask + device-safe hybrid cache bypass (`R3-08`, `R4-06`, `#786`, `#666`)!
        _remove_compact_mask_hook(text_model)
        if getattr(getattr(text_model, "config", None), "layer_types", None):
            text_model._chord_v80_mask_hook_handle = text_model.register_forward_pre_hook(
                _chord_v80_compact_mask_pre_hook, with_kwargs=True
            )
            hook_installed = True
        elif hasattr(text_model, "_update_causal_mask"):
            text_model._chord_v80_orig_update_causal_mask = text_model._update_causal_mask

            def _compact_update_causal_mask(attention_mask: Tensor | None, *a: Any, **kw: Any) -> Tensor | None:
                if attention_mask is not None and (not isinstance(attention_mask, Tensor) or attention_mask.ndim != 2):
                    raise ValueError(
                        "Unsupported non-2D attention_mask: only None or compact 2D [B, K] masks are supported (`R3-05`, `R3-08`)."
                    )
                return attention_mask

            text_model._update_causal_mask = _compact_update_causal_mask
            hook_installed = True
        return wrappers
    except Exception:
        if hook_installed:
            _remove_compact_mask_hook(text_model)
        for layer, orig in installed:
            layer.self_attn = orig
        for layer, orig_lin in installed_linear:
            layer.linear_attn = orig_lin
        raise


def unpatch_hf_model_v80(model: nn.Module) -> None:
    """Restore original `self_attn`/`linear_attn` modules and remove compact-mask hooks cleanly (`R3-08`, `R4-06`)."""
    text_model = _get_hf_text_model(model)
    _remove_compact_mask_hook(text_model)
    for layer in text_model.layers:
        if hasattr(layer, "self_attn") and isinstance(layer.self_attn, AdaptiveDyadicHFAttentionWrapperV80):
            layer.self_attn = layer.self_attn.orig_attn
        if hasattr(layer, "linear_attn") and isinstance(layer.linear_attn, _Qwen35PureLinearAttnWrapperV80):
            layer.linear_attn = layer.linear_attn.orig_linear_attn


def _summarize_stats_host(stats_list: Sequence[AdaptiveAttentionStatsV80], b_open: int) -> dict[str, Any]:
    """Fail-closed host-boundary aggregation returning strict RFC-8259 JSON-safe fields (`B12`, `B15`)."""
    b_i = _validate_int_strict(b_open, "b_open", min_val=0)
    if not stats_list:
        return {
            "rows": 0,
            "mean_extra_pages": 0.0,
            "p95_extra_pages": 0.0,
            "max_extra_pages": 0,
            "argmax_certified_pct": 0.0,
            "unresolved_rows": 0,
            "mean_tv_bound": 0.0,
            "mean_kl_bound": 0.0,
            "kl_bound_status": "empty",
            "total_splits": 0,
            "total_envelope_evals": 0,
        }
    total_rows = 0
    total_opens = 0
    max_opens = 0
    cert_rows = 0
    unres_rows = 0
    tv_sum = 0.0
    kl_sum = 0.0
    kl_all_finite = True
    tv_all_finite = True
    splits_sum = 0
    evals_sum = 0
    hist_tot = torch.zeros((b_i + 1,), dtype=torch.int64)
    int_dtypes = (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
    for st in stats_list:
        h_cpu = st.opened_histogram.detach().to(device="cpu")
        if h_cpu.ndim != 1 or int(h_cpu.numel()) != b_i + 1:
            raise ValueError(
                f"Histogram length mismatch in _summarize_stats_host: got {tuple(h_cpu.shape)}, expected ({b_i + 1},) (`B12`)"
            )
        if h_cpu.dtype not in int_dtypes:
            raise ValueError(f"Histogram must have integer dtype, got {h_cpu.dtype} (`B12`)")
        ovf_cpu = st.histogram_overflow.detach().to(device="cpu")
        if ovf_cpu.dtype not in int_dtypes:
            raise ValueError(f"histogram_overflow must have integer dtype, got {ovf_cpu.dtype} (`R2-08`)")
        ovf_val = int(ovf_cpu.item())
        if ovf_val != 0:
            raise ValueError(f"Invalid histogram_overflow={ovf_val} (must be 0; `B12`, `R2-08`)!")
        if bool((h_cpu < 0).any().item()):
            raise ValueError("Negative histogram count detected (`B12`)!")

        op_cpu = st.opened_pages.detach().to(device="cpu")
        if op_cpu.dtype not in int_dtypes:
            raise ValueError(f"opened_pages must have integer dtype, got {op_cpu.dtype} (`R2-08`)")
        n_r = int(op_cpu.numel())
        if int(h_cpu.sum().item()) != n_r:
            raise ValueError(
                f"Histogram total ({int(h_cpu.sum().item())}) != opened_pages row count ({n_r}) (`R2-08`)!"
            )
        if n_r > 0:
            op_min = int(op_cpu.amin().item())
            op_max = int(op_cpu.amax().item())
            if op_min < 0 or op_max > b_i:
                raise ValueError(
                    f"opened_pages range [{op_min}, {op_max}] outside [0, {b_i}] (`R2-08`)!"
                )
            expected_h = torch.bincount(op_cpu.reshape(-1).to(dtype=torch.int64), minlength=b_i + 1)
            if not torch.equal(h_cpu.to(dtype=torch.int64), expected_h):
                raise ValueError("Histogram distribution does not match opened_pages counts (`R2-08`)!")
            max_opens = max(max_opens, op_max)
        hist_tot += h_cpu.to(dtype=torch.int64)

        total_rows += n_r
        total_opens += int(op_cpu.sum().item())
        if n_r > 0:
            cert_rows += int(st.argmax_certified.sum().item())
            unres_rows += int(st.row_unresolved.sum().item())
            tv_t = st.tv_bound.to(dtype=torch.float64)
            kl_t = st.kl_bound.to(dtype=torch.float64)
            if bool(torch.isfinite(tv_t).all().item()):
                tv_sum += float(tv_t.sum().item())
            else:
                tv_all_finite = False
            if bool(torch.isfinite(kl_t).all().item()):
                kl_sum += float(kl_t.sum().item())
            else:
                kl_all_finite = False
        splits_sum += int(st.total_splits.item())
        evals_sum += int(st.total_envelope_evals.item())

    return {
        "rows": total_rows,
        "mean_extra_pages": float(total_opens) / float(max(1, total_rows)),
        "p95_extra_pages": compute_exact_p95_from_histogram_v80(hist_tot),
        "max_extra_pages": max_opens,
        "argmax_certified_pct": 100.0 * float(cert_rows) / float(max(1, total_rows)),
        "unresolved_rows": unres_rows,
        "mean_tv_bound": (tv_sum / float(max(1, total_rows))) if tv_all_finite else None,
        "mean_kl_bound": (kl_sum / float(max(1, total_rows))) if kl_all_finite else None,
        "kl_bound_status": "bounded" if kl_all_finite else "unbounded_or_uncomputed",
        "total_splits": splits_sum,
        "total_envelope_evals": evals_sum,
    }


def _hf_cache_kwarg_name(model: nn.Module) -> str:
    """Return `'cache'` on Transformers >=5.x when accepted by `model.forward`, else `'past_key_values'`."""
    import inspect

    try:
        params = inspect.signature(model.forward).parameters
        if "cache" in params:
            return "cache"
    except Exception:
        pass
    return "past_key_values"


def _forward_last_logit_only(model: nn.Module, **call_kw: Any) -> tuple[Tensor, Any]:
    """Compute ONLY the last token's logits (`logits_to_keep=1`, preventing 60.63 GiB 128K OOM `B21`!)."""
    # Map legacy `past_key_values` kwarg to `cache` on Transformers 5.x to avoid deprecation warnings.
    kw = dict(call_kw)
    if "past_key_values" in kw and _hf_cache_kwarg_name(model) == "cache":
        kw["cache"] = kw.pop("past_key_values")
    try:
        out = model(**kw, logits_to_keep=1)
        pkv = getattr(out, "past_key_values", None)
        if pkv is None:
            pkv = getattr(out, "cache", None)
        return out.logits[:, -1:, :], pkv
    except TypeError:
        # Fallback for older Transformers: run base backbone and project ONLY final hidden state!
        base = getattr(model, "model", None)
        head = getattr(model, "lm_head", None)
        if base is not None and head is not None:
            out = base(**kw)
            h_last = out.last_hidden_state[:, -1:, :]
            pkv = getattr(out, "past_key_values", None)
            if pkv is None:
                pkv = getattr(out, "cache", None)
            return head(h_last), pkv
        out = model(**kw)
        pkv = getattr(out, "past_key_values", None)
        if pkv is None:
            pkv = getattr(out, "cache", None)
        return out.logits[:, -1:, :], pkv


def run_live_hf_same_config_shootout_v80(
    model_name: str,
    *,
    context_lengths: Sequence[int] = (2048, 8192, 16384, 32768, 65536, 131072),
    depths: Sequence[float] = (0.05, 0.25, 0.50, 0.75, 0.95),
    decoy_counts: Sequence[int] = (0, 8, 64),
    trials_per_cell: int = 2,
    extra_page_budget: int = 8,
    beam_width: int = 2,
    page_size: int = 16,
    window_size: int = 256,
    sink_tokens: int = 4,
    max_new_tokens: int = 12,
    seed: int = 20261219,
    arms: Sequence[str] = _VALID_ARMS,
    allow_extrapolation: bool = False,
) -> dict[str, Any]:
    """Live GPU same-configuration 5-arm retrieval + speed shootout (`B14`–`B25` hardened)."""
    if not torch.cuda.is_available():
        raise RuntimeError("Live HF shootout requires CUDA GPU (strict #666 hard rule — refusing CPU model eval!)")

    seed_i = _validate_seed_strict(seed, "seed")
    mnt = _validate_int_strict(max_new_tokens, "max_new_tokens", min_val=1, max_val=2048)
    _validate_bool_strict(allow_extrapolation, "allow_extrapolation")
    if len(arms) == 0:
        raise ValueError("arms must be nonempty (`B14`)")
    for a_name in arms:
        if a_name not in _VALID_ARMS:
            raise ValueError(f"Unknown arm {a_name!r}; expected subset of {_VALID_ARMS}")

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    eval73 = _import_eval_suite_v73()
    dev = torch.device("cuda:0")
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    run_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    gpu_name = torch.cuda.get_device_name(0)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    hf_cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=False)
    archs = list(getattr(hf_cfg, "architectures", []) or [])
    load_kw: dict[str, Any] = {
        "torch_dtype": run_dtype,
        "device_map": {"": 0},
        "trust_remote_code": False,
        "attn_implementation": "sdpa",  # Enforce non-quadratic SDPA/FA2 mask backend (`B21`)!
    }
    if any("ConditionalGeneration" in a for a in archs):
        try:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(model_name, **load_kw)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(model_name, **load_kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kw)
    model.eval()

    txt_cfg = getattr(model.config, "text_config", model.config)
    head_dim = int(getattr(txt_cfg, "head_dim", int(txt_cfg.hidden_size) // int(txt_cfg.num_attention_heads)))
    rotary_dim = _detect_rotary_dim_from_config(model.config, head_dim)
    native_max_pos = int(getattr(txt_cfg, "max_position_embeddings", 32768))
    if not allow_extrapolation and max(context_lengths) + mnt > native_max_pos:
        raise ValueError(
            f"Requested max context {max(context_lengths)} + {mnt} > model native max_position_embeddings={native_max_pos}; "
            f"pass allow_extrapolation=True explicitly to mark extrapolation runs (`B14`/`B22`)."
        )

    is_partial_rope = rotary_dim < head_dim
    num_dir_inv = 4 if is_partial_rope else 0
    num_dir_full = 4 if is_partial_rope else 8

    # Token-exact symmetric-decoy probes (ZERO truncation of Question:` `B22`!)
    probes = generate_multidepth_distractor_probes_v80(
        context_lengths=context_lengths,
        depths=depths,
        decoy_counts=decoy_counts,
        trials_per_cell=trials_per_cell,
        seed=seed_i,
        tokenizer=tokenizer,
        page_size=page_size,
    )

    runtime_id_base = {
        "model_name": model_name,
        "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "dtype": str(run_dtype),
        "gpu_name": gpu_name,
        "cc": f"{cc_major}.{cc_minor}",
        "max_new_tokens": mnt,
        "rotary_dim": rotary_dim,
        "head_dim": head_dim,
        "seed": seed_i,
    }

    arm_configs: dict[str, AdaptiveDyadicConfigV80] = {}
    for arm_name in arms:
        arm_configs[arm_name] = AdaptiveDyadicConfigV80(
            sink_tokens=sink_tokens,
            window_size=window_size,
            page_size=page_size,
            beam_width=beam_width,
            extra_page_budget=extra_page_budget if arm_name == "adaptive_envelope" else 0,
            envelope_mode="box_ball_pair",
            rotary_dim=rotary_dim,
            rope_layout="split_half",
            routing_mode=arm_name,  # type: ignore[arg-type]
            num_dir_inv=num_dir_inv,
            num_dir_full=num_dir_full,
        )

    records: list[dict[str, Any]] = []
    max_ctx = max(context_lengths) + mnt + 64
    arm_order = list(arm_configs.items())
    # Deterministic seeded arm-order randomization (`B25`)
    random.Random(seed_i).shuffle(arm_order)
    total_prompt_tokens_all = sum(len(p.prompt_token_ids or ()) for p in probes)

    with torch.no_grad():
        for arm_name, arm_cfg in arm_order:
            wrappers = patch_hf_model_adaptive_dyadic_v80(model, arm_cfg, max_seqlen=max_ctx)
            try:
                # Warmup pass outside timed loop (`B25`)
                warm_ids = torch.ones((1, 64), device=dev, dtype=torch.int64)
                warm_pos = torch.arange(64, device=dev, dtype=torch.int64).unsqueeze(0)
                _wl, _wp = _forward_last_logit_only(model, input_ids=warm_ids, position_ids=warm_pos, use_cache=True)
                torch.cuda.synchronize()

                for probe in probes:
                    for w in wrappers:
                        w.reset_cache()
                    assert probe.prompt_token_ids is not None
                    input_ids = torch.tensor([list(probe.prompt_token_ids)], device=dev, dtype=torch.int64)
                    prompt_tokens = int(input_ids.size(1))
                    exp_ans_ids = tokenizer(f"{probe.expected_answer}.", add_special_tokens=False)["input_ids"]
                    exp_first_id = int(exp_ans_ids[0]) if exp_ans_ids else None

                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(dev)
                    ev_p0 = torch.cuda.Event(enable_timing=True)
                    ev_p1 = torch.cuda.Event(enable_timing=True)
                    pos_pre = torch.arange(prompt_tokens, device=dev, dtype=torch.int64).unsqueeze(0)
                    ev_p0.record()
                    last_lg, past_kv = _forward_last_logit_only(
                        model, input_ids=input_ids, position_ids=pos_pre, use_cache=True
                    )
                    ev_p1.record()

                    next_tok = last_lg.argmax(dim=-1)
                    first_tid = int(next_tok[0, 0].item())
                    gen_ids = [first_tid]
                    cur_pos = prompt_tokens

                    ev_d0 = torch.cuda.Event(enable_timing=True)
                    ev_d1 = torch.cuda.Event(enable_timing=True)
                    ev_d0.record()
                    # Check EOS on step 0 as well (`B23`)!
                    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None
                    if not (eos_id is not None and first_tid == eos_id):
                        for _ in range(mnt - 1):
                            pos_dec = torch.full((1, 1), cur_pos, device=dev, dtype=torch.int64)
                            cpos_dec = torch.full((1,), cur_pos, device=dev, dtype=torch.int64)
                            call_kw: dict[str, Any] = {
                                "input_ids": next_tok,
                                "position_ids": pos_dec,
                                "use_cache": True,
                            }
                            if past_kv is not None:
                                call_kw["past_key_values"] = past_kv
                                call_kw["cache_position"] = cpos_dec
                            dec_lg, past_kv = _forward_last_logit_only(model, **call_kw)
                            cur_pos += 1
                            next_tok = dec_lg.argmax(dim=-1)
                            tid = int(next_tok[0, 0].item())
                            gen_ids.append(tid)
                            if eos_id is not None and tid == eos_id:
                                break
                    ev_d1.record()
                    torch.cuda.synchronize()

                    prefill_ms = float(ev_p0.elapsed_time(ev_p1))
                    dec_steps = max(1, len(gen_ids) - 1)
                    dec_ms_tok = float(ev_d0.elapsed_time(ev_d1)) / float(dec_steps)
                    peak_bytes = int(torch.cuda.max_memory_allocated(dev))

                    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    complete_ok, first_ok = score_complete_answer_v80(
                        gen_text,
                        probe.expected_answer,
                        generated_token_ids=gen_ids,
                        expected_first_token_id=exp_first_id,
                        require_period_delimiter=True,
                    )

                    pf_all = [st for w in wrappers for st in w.prefill_stats]
                    dc_all = [st for w in wrappers for st in w.decode_stats]
                    pf_sum = _summarize_stats_host(pf_all, arm_cfg.extra_page_budget)
                    dc_sum = _summarize_stats_host(dc_all, arm_cfg.extra_page_budget)

                    pol_hash = arm_cfg.policy_hash(runtime_id_base)
                    run_hash = hashlib.sha256(
                        f"{pol_hash}:{probe.probe_id}:{probe.prompt_sha256}".encode("utf-8")
                    ).hexdigest()

                    records.append(
                        {
                            "policy_hash": pol_hash,
                            "run_hash": run_hash,
                            "pair_key": probe.probe_id,
                            "model_name": model_name,
                            "backend_actual": wrappers[0].backend_actual,
                            "gpu_name": gpu_name,
                            "dtype": str(run_dtype),
                            "arm": arm_name,
                            "context_length_target": probe.context_length,
                            "prompt_tokens": prompt_tokens,
                            "total_positions": prompt_tokens + len(gen_ids),
                            "extrapolation_beyond_native": (prompt_tokens + len(gen_ids)) > native_max_pos,
                            "depth_target": probe.depth_target,
                            "depth_actual": probe.depth_actual,
                            "needle_token_span": list(probe.needle_token_span) if probe.needle_token_span else None,
                            "page_crossing": probe.page_crossing,
                            "decoys": probe.num_decoys,
                            "decoys_before_target": probe.decoys_before_target,
                            "decoys_after_target": probe.decoys_after_target,
                            "seed": probe.seed,
                            "complete_exact": complete_ok,
                            "first_token_exact": first_ok,
                            "generated_token_ids": gen_ids,
                            "generated_preview": gen_text[:40],
                            "expected_answer": probe.expected_answer,
                            "B_open": arm_cfg.extra_page_budget,
                            "prefill_ms": prefill_ms,
                            "decode_ms_per_token": dec_ms_tok,
                            "peak_bytes": peak_bytes,
                            "prefill_stats": pf_sum,
                            "decode_stats": dc_sum,
                        }
                    )
            finally:
                unpatch_hf_model_v80(model)

    # Strict eval_suite_v73 provenance (`B16`) + RFC-8259 check (`B15`)!
    ds_desc = {
        "name": "chord_v80_token_exact_multidepth_distractor_niah",
        "split": "eval",
        "domain": "retrieval_passkey",
        "token_count": int(total_prompt_tokens_all),
        "n_docs": int(len(probes)),
    }
    provenance = eval73.build_provenance_metadata(
        device=str(dev),
        datasets=[ds_desc],
        teacher_config={
            "model_name": model_name,
            "native_max_pos": native_max_pos,
            "rotary_dim": rotary_dim,
            "head_dim": head_dim,
        },
        student_config={
            "arms": list(arms),
            "extra_page_budget": extra_page_budget,
            "beam_width": beam_width,
            "page_size": page_size,
            "dtype": str(run_dtype),
        },
        seeds={"main": seed_i},
        notes={
            "dtype": str(run_dtype),
            "gpu_name": gpu_name,
            "compute_capability": f"{cc_major}.{cc_minor}",
        },
    )

    out_obj = {
        "schema_version": "chord_v80_adaptive_dyadic_live_shootout_v2",
        "synthetic_verification_only": False,
        "provenance": provenance,
        "model_name": model_name,
        "gpu_name": gpu_name,
        "compute_capability": f"{cc_major}.{cc_minor}",
        "dtype": str(run_dtype),
        "rotary_dim": rotary_dim,
        "head_dim": head_dim,
        "native_max_position_embeddings": native_max_pos,
        "records": records,
    }
    eval73.assert_strict_rfc8259_json(out_obj)
    return out_obj


# ============================================================================
# SECTION 8: Hardened 4-Dtype FakeCUDA Purity Spy, Comprehensive Self-Test & CLI
# ============================================================================


class _HardenedAdaptiveFakeCudaSpyV80(torch.utils._python_dispatch.TorchDispatchMode):
    """Hardened `#666`/`#786` FakeTensorMode CUDA purity spy inspecting BOTH inputs and outputs."""

    FORBIDDEN_OP_SUBSTRS: tuple[str, ...] = (
        "lift_fresh",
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
        quad_seq_len: int | None = None,
        rem_mask_pages: int | None = None,
    ) -> None:
        super().__init__()
        self.expected_device = torch.device(expected_device)
        self.quad_seq_len = quad_seq_len
        self.rem_mask_pages = rem_mask_pages
        self.op_count: int = 0
        self.violations: list[str] = []

    def _check_tensor(self, t: Tensor, op_name: str, role: str) -> None:
        if t.device != self.expected_device:
            self.violations.append(f"{op_name}({role}): wrong device {t.device} != {self.expected_device}")
        if self.quad_seq_len is not None and t.ndim >= 2:
            if int(t.shape[-1]) == self.quad_seq_len and int(t.shape[-2]) == self.quad_seq_len:
                self.violations.append(
                    f"{op_name}({role}): quadratic attention tensor shape={tuple(t.shape)} (T={self.quad_seq_len})"
                )
        if self.quad_seq_len is not None and self.rem_mask_pages is not None and t.ndim >= 2:
            if int(t.shape[-2]) == self.quad_seq_len and int(t.shape[-1]) == self.rem_mask_pages:
                self.violations.append(
                    f"{op_name}({role}): quadratic remote mask shape={tuple(t.shape)} (T={self.quad_seq_len}, Np={self.rem_mask_pages})"
                )

    def _visit(self, obj: Any, op_name: str, role: str) -> None:
        if isinstance(obj, Tensor):
            self._check_tensor(obj, op_name, role)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                self._visit(item, op_name, role)
        elif isinstance(obj, dict):
            for item in obj.values():
                self._visit(item, op_name, role)

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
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
        self._visit(args, op_name, "in")
        self._visit(kw, op_name, "kw_in")
        out = func(*args, **kw)
        self._visit(out, op_name, "out")
        return out


def _run_hardened_fake_cuda_purity_audit_v80() -> dict[str, Any]:
    """Run hardened 4-dtype (`FP32`/`BF16`/`FP16`/`FP64`) FakeCUDA purity audit across ALL 4 compressed arms."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    cuda0 = torch.device("cuda:0")
    pos_controls: dict[str, bool] = {}

    with FakeTensorMode(allow_non_fake_inputs=False):
        def _probe(name: str, fn: Callable[[], Any], **spy_kw: Any) -> None:
            s = _HardenedAdaptiveFakeCudaSpyV80(expected_device="cuda:0", **spy_kw)
            with s:
                try:
                    fn()
                except Exception:
                    pass
            pos_controls[name] = len(s.violations) > 0

        _probe("lift_fresh_trapped", lambda: torch.tensor([1, 2, 3], device=cuda0))
        _probe("nonzero_trapped", lambda: torch.ones((4,), device=cuda0).nonzero())
        _probe("bool_index_trapped", lambda: (lambda x: x[x > 0])(torch.ones((4,), device=cuda0)))
        _probe("bincount_trapped", lambda: torch.bincount(torch.zeros((4,), dtype=torch.long, device=cuda0), minlength=4))
        _probe("linalg_qr_trapped", lambda: torch.linalg.qr(torch.eye(4, device=cuda0)))
        _probe("linalg_svd_trapped", lambda: torch.linalg.svd(torch.eye(4, device=cuda0)))
        _probe("cpu_factory_trapped", lambda: torch.zeros((4,), device="cpu"))
        _probe("quad_attn_trapped", lambda: torch.zeros((1, 2, 384, 384), device=cuda0), quad_seq_len=384)
        _probe(
            "rem_mask_trapped",
            lambda: torch.zeros((1, 384, 19), device=cuda0),
            quad_seq_len=384,
            rem_mask_pages=19,
        )

    if not all(pos_controls.values()):
        raise AssertionError(f"FakeCUDA spy positive control failed: {pos_controls}")

    t_len = 384
    cfg_adapt = AdaptiveDyadicConfigV80(
        sink_tokens=4, window_size=64, page_size=16, beam_width=2, extra_page_budget=4,
        envelope_mode="box_ball_pair", rotary_dim=16, query_chunk_size=32, routing_mode="adaptive_envelope",
    )
    cfg_prune = AdaptiveDyadicConfigV80(
        sink_tokens=4, window_size=64, page_size=16, beam_width=2, extra_page_budget=4,
        envelope_mode="box_ball_pair", rotary_dim=16, rope_layout="interleaved",
        query_chunk_size=32, use_safe_threshold_prune=True, routing_mode="adaptive_envelope",
    )
    cfg_k1 = AdaptiveDyadicConfigV80(
        sink_tokens=4, window_size=64, page_size=16, beam_width=0, extra_page_budget=0,
        rotary_dim=16, query_chunk_size=32, routing_mode="fixed_dyadic_k1",
    )
    cfg_k9 = AdaptiveDyadicConfigV80(
        sink_tokens=4, window_size=64, page_size=16, beam_width=0, extra_page_budget=0,
        rotary_dim=16, query_chunk_size=32, routing_mode="fixed_dyadic_k9", num_dir_inv=4, num_dir_full=4,
    )
    cfg_beam = AdaptiveDyadicConfigV80(
        sink_tokens=4, window_size=64, page_size=16, beam_width=2, extra_page_budget=0,
        rotary_dim=16, query_chunk_size=32, routing_mode="beam_mean_k9", num_dir_inv=4, num_dir_full=4,
    )
    n_pages_cfg = (t_len - cfg_adapt.window_size - cfg_adapt.sink_tokens) // cfg_adapt.page_size  # 19

    per_dtype_ops: dict[str, int] = {}
    total_ops = 0
    for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp64", torch.float64)):
        with FakeTensorMode(allow_non_fake_inputs=False):
            spy = _HardenedAdaptiveFakeCudaSpyV80(
                expected_device="cuda:0",
                quad_seq_len=t_len,
                rem_mask_pages=n_pages_cfg,
            )
            with spy:
                q = torch.randn((1, t_len, 4, 32), device=cuda0, dtype=dt)
                k = torch.randn((1, t_len, 2, 32), device=cuda0, dtype=dt)
                v = torch.randn((1, t_len, 2, 32), device=cuda0, dtype=dt)
                doc = torch.zeros((1, t_len), device=cuda0, dtype=torch.int64)
                _ = adaptive_dyadic_attention_v80(q, k, v, cfg_adapt, doc_ids=doc)
                _ = adaptive_dyadic_attention_v80(q, k, v, cfg_prune, doc_ids=doc)
                _ = adaptive_dyadic_attention_v80(q, k, v, cfg_k1, doc_ids=doc)
                _ = adaptive_dyadic_attention_v80(q, k, v, cfg_k9, doc_ids=doc)
                _ = adaptive_dyadic_attention_v80(q, k, v, cfg_beam, doc_ids=doc)
                # Adaptive AND Beam incremental decode across carry boundary
                q1 = torch.randn((1, 1, 4, 32), device=cuda0, dtype=dt)
                k1 = torch.randn((1, 1, 2, 32), device=cuda0, dtype=dt)
                v1 = torch.randn((1, 1, 2, 32), device=cuda0, dtype=dt)
                for c_arm in (cfg_adapt, cfg_beam):
                    cache = AdaptiveDyadicDecodeCacheV80(1, t_len + 16, 4, 2, 32, 32, c_arm, device=cuda0, dtype=dt)
                    _ = cache.prefill_init(q, k, v, doc_ids=doc)
                    for _ in range(16):
                        _ = cache.decode_step(q1, k1, v1)

        if spy.violations:
            raise AssertionError(
                f"#666 FakeCUDA purity violation on dtype={dt_name}: {spy.violations[:10]} (total {len(spy.violations)})"
            )
        per_dtype_ops[dt_name] = spy.op_count
        total_ops += spy.op_count

    return {
        "positive_controls": pos_controls,
        "positive_controls_passed": f"{sum(pos_controls.values())}/{len(pos_controls)}",
        "per_dtype_ops": per_dtype_ops,
        "total_ops": total_ops,
        "fake_cuda_purity_traps": 0,
        "checked_n_pages_quad_guard": n_pages_cfg,
    }


def run_self_test_v80() -> dict[str, Any]:
    """Comprehensive synthetic mathematical, R1-blocker regression, & 4-dtype FakeCUDA purity suite.

    Explicitly tagged `synthetic_verification_only: true`.
    """
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    torch.manual_seed(20261219)

    # --- TEST 1: Lean §1 Failure-Mode Witness vs Adaptive Envelope 100% Recovery ---
    t1, d1 = 512, 32
    q_w = torch.zeros((1, t1, 2, d1), dtype=torch.float64, device=dev)
    k_w = torch.zeros((1, t1, 1, d1), dtype=torch.float64, device=dev)
    v_w = torch.zeros((1, t1, 1, d1), dtype=torch.float64, device=dev)
    a_amp, c_dist = 100.0, 0.25
    q_w[0, -1, :, 0] = 1.0
    k_w[0, 4:448, 0, 0] = c_dist * a_amp
    k_w[0, 100:116, 0, :] = 0.0
    for j in range(15):
        k_w[0, 100 + j, 0, 1 + j] = 2.5 * a_amp
    k_w[0, 115, 0, 0] = a_amp
    v_w[0, 115, 0, 0] = 1.0

    base_kw = dict(sink_tokens=4, window_size=64, page_size=16, beam_width=2, rotary_dim=8, query_chunk_size=64)
    o_dense, _ = adaptive_dyadic_attention_v80(q_w, k_w, v_w, AdaptiveDyadicConfigV80(**base_kw, routing_mode="dense_exact"))
    o_k1, _ = adaptive_dyadic_attention_v80(q_w, k_w, v_w, AdaptiveDyadicConfigV80(**base_kw, routing_mode="fixed_dyadic_k1"))
    o_k9, _ = adaptive_dyadic_attention_v80(q_w, k_w, v_w, AdaptiveDyadicConfigV80(**base_kw, routing_mode="fixed_dyadic_k9"))
    o_beam, _ = adaptive_dyadic_attention_v80(q_w, k_w, v_w, AdaptiveDyadicConfigV80(**base_kw, routing_mode="beam_mean_k9"))
    o_adp, st_adp = adaptive_dyadic_attention_v80(
        q_w, k_w, v_w, AdaptiveDyadicConfigV80(**base_kw, extra_page_budget=2, routing_mode="adaptive_envelope")
    )
    dense_val, adp_val = float(o_dense[0, -1, 0, 0].item()), float(o_adp[0, -1, 0, 0].item())
    k1_val, k9_val, beam_val = float(o_k1[0, -1, 0, 0].item()), float(o_k9[0, -1, 0, 0].item()), float(o_beam[0, -1, 0, 0].item())
    adp_cert = bool(st_adp.argmax_certified[0, 0, -1].item())
    if not (dense_val > 0.99 and adp_val > 0.99 and adp_cert and k1_val < 0.05 and k9_val < 0.05 and beam_val < 0.05):
        raise AssertionError(f"Test 1 failed: dense={dense_val}, adp={adp_val}, cert={adp_cert}, k1={k1_val}, k9={k9_val}, beam={beam_val}")

    # --- TEST 2: B02/B03/B04/B05/B06/B07 Regression Suite (ALL 4 dtypes!) ---
    # B02: Tied maximizers (1,1) in BF16/FP16/FP32 and (1,6) in FP64 MUST NOT falsely certify!
    cfg_b02 = AdaptiveDyadicConfigV80(sink_tokens=4, window_size=256, page_size=16, beam_width=2, extra_page_budget=8, rotary_dim=64)
    for dt, pair_vals in ((torch.bfloat16, (1.0, 1.0)), (torch.float16, (1.0, 1.0)), (torch.float32, (1.0, 1.0)), (torch.float64, (1.0, 6.0))):
        qt = torch.zeros((1, 404, 1, 64), dtype=dt, device=dev)
        kt = torch.zeros((1, 404, 1, 64), dtype=dt, device=dev)
        vt = torch.ones((1, 404, 1, 64), dtype=dt, device=dev)
        qt[0, :, 0, 0], qt[0, :, 0, 32] = pair_vals
        kt[0, :, 0, 0], kt[0, :, 0, 32] = pair_vals
        _, st_b02 = adaptive_dyadic_attention_v80(qt, kt, vt, cfg_b02)
        if bool(st_b02.argmax_certified[0, 0, -1].item()):
            raise AssertionError(f"B02 regression: tied maximizer falsely certified on dtype={dt}!")

    # B03: Cancellation witness MUST NOT prune remote superior key!
    q_b03 = torch.tensor([[[[1.0, 1.0, 1.0, 1.0]]] * 3], dtype=torch.float32, device=dev)
    k_b03 = torch.tensor([[[[67108864.0, 1.0, -67108864.0, 0.0]], [[67108864.0, 1.0, -67108864.0, 0.0]], [[0.0, 0.5, 0.0, 0.0]]]], dtype=torch.float32, device=dev)
    v_b03 = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]], dtype=torch.float32, device=dev)
    cfg_b03 = AdaptiveDyadicConfigV80(sink_tokens=0, window_size=1, page_size=2, beam_width=1, extra_page_budget=1, rotary_dim=0, use_safe_threshold_prune=True)
    _, st_b03 = adaptive_dyadic_attention_v80(q_b03, k_b03, v_b03, cfg_b03)
    if int(st_b03.opened_pages[0, 0, 2].item()) != 1:
        raise AssertionError(f"B03 regression: cancellation witness pruned superior remote page! opened={st_b03.opened_pages[0,0,2].item()}")

    # B04: Disabled certificates NEVER report argmax_certified=True!
    cfg_b04 = AdaptiveDyadicConfigV80(sink_tokens=0, window_size=1, page_size=2, beam_width=1, extra_page_budget=0, rotary_dim=0, compute_certificates=False)
    _, st_b04 = adaptive_dyadic_attention_v80(q_b03, k_b03, v_b03, cfg_b04)
    if bool(st_b04.argmax_certified.any().item()) or not bool(st_b04.row_unresolved.all().item()):
        raise AssertionError("B04 regression: compute_certificates=False fabricated certified success!")

    # B05: NaN in sink / local / opened-page V MUST set row_unresolved=True and argmax_certified=False!
    for v_pos in (0, 2, 1):
        v_bad = torch.ones((1, 4, 1, 4), dtype=torch.float64, device=dev)
        v_bad[0, v_pos, 0, 0] = float("nan")
        q_ok = torch.ones((1, 4, 1, 4), dtype=torch.float64, device=dev)
        k_ok = torch.ones((1, 4, 1, 4), dtype=torch.float64, device=dev)
        cfg_b05 = AdaptiveDyadicConfigV80(sink_tokens=1, window_size=1, page_size=2, beam_width=1, extra_page_budget=1, rotary_dim=0)
        _, st_b05 = adaptive_dyadic_attention_v80(q_ok, k_ok, v_bad, cfg_b05)
        if bool(st_b05.argmax_certified[0, 0, -1].item()) or not bool(st_b05.row_unresolved[0, 0, -1].item()):
            raise AssertionError(f"B05 regression: V-NaN at pos {v_pos} left certified!")

    # B06: Post-max-shift multiplicity preserved at huge equal logits (`2/3` exact, NOT `0.5`!)
    q_b06 = torch.tensor([[[[1e12, 0.0]]] * 3], dtype=torch.float32, device=dev)
    k_b06 = torch.tensor([[[[1e6, 0.0]], [[1e6, 0.0]], [[1e6, 0.0]]]], dtype=torch.float32, device=dev)
    v_b06 = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 0.0]]]], dtype=torch.float32, device=dev)
    cfg_b06 = AdaptiveDyadicConfigV80(sink_tokens=0, window_size=1, page_size=2, beam_width=1, extra_page_budget=0, rotary_dim=0)
    o_b06, _ = adaptive_dyadic_attention_v80(q_b06, k_b06, v_b06, cfg_b06)
    if abs(float(o_b06[0, 2, 0, 0].item()) - (2.0 / 3.0)) > 1e-6:
        raise AssertionError(f"B06 regression: multiplicity vanished at huge equal logits! got {o_b06[0, 2, 0, 0].item()}")

    # B07: Best-first oracle handles remote NaN & tracks rejected child upper bounds!
    k_nan_bf = torch.ones((40, 8), dtype=torch.float64, device=dev)
    k_nan_bf[6, 0] = float("nan")
    bf_nan = adaptive_best_first_diagnostic_oracle_v80(
        torch.ones((8,), dtype=torch.float64, device=dev),
        k_nan_bf,
        torch.ones((40, 8), dtype=torch.float64, device=dev),
        AdaptiveDyadicConfigV80(sink_tokens=4, window_size=16, page_size=4, rotary_dim=0),
    )
    if bf_nan["strict_certified"] or bf_nan["exact_argmax_recovered"]:
        raise AssertionError(f"B07 regression: best-first oracle certified NaN key: {bf_nan}")

    # --- TEST 3: Exact Dense Parity (`B_open >= N_pages`) + B08 External Tree Validation ---
    t2, d2 = 224, 32
    q2 = torch.randn((1, t2, 4, d2), dtype=torch.float64, device=dev)
    k2 = torch.randn((1, t2, 2, d2), dtype=torch.float64, device=dev)
    v2 = torch.randn((1, t2, 2, d2), dtype=torch.float64, device=dev)
    n_pg2 = (t2 - 32 - 4) // 16
    cfg_full = AdaptiveDyadicConfigV80(sink_tokens=4, window_size=32, page_size=16, beam_width=2, extra_page_budget=n_pg2, rotary_dim=16, query_chunk_size=32)
    cfg_d2 = AdaptiveDyadicConfigV80(sink_tokens=4, window_size=32, page_size=16, rotary_dim=16, query_chunk_size=32, routing_mode="dense_exact")
    o_f2, st_f2 = adaptive_dyadic_attention_v80(q2, k2, v2, cfg_full)
    o_d2, _ = adaptive_dyadic_attention_v80(q2, k2, v2, cfg_d2)
    full_open_max_err = float((o_f2 - o_d2).abs().amax().item())
    if full_open_max_err > 1e-12 or not bool(st_f2.argmax_certified.all().item()):
        raise AssertionError(f"Test 3 full-open parity failed: max_err={full_open_max_err}")

    # B08: Stale / mismatched external tree MUST raise ValueError!
    s2, e2 = compute_doc_runs_device_v80(1, t2, dev, None)
    tr2 = build_adaptive_envelope_tree_v80(k2, v2, s2, e2, cfg_full)
    k2_mut = k2.clone()
    tr2_mut = build_adaptive_envelope_tree_v80(k2_mut, v2, s2, e2, cfg_full)
    k2_mut[0, 10, 0, 0] += 1.0
    for desc, bad_call in (
        ("mutated_k", lambda: adaptive_dyadic_attention_v80(q2, k2_mut, v2, cfg_full, tree=tr2_mut)),
        ("wrong_doc_ids", lambda: adaptive_dyadic_attention_v80(q2, k2, v2, cfg_full, doc_ids=torch.arange(t2, device=dev).unsqueeze(0), tree=tr2)),
        ("wrong_budget", lambda: adaptive_dyadic_attention_v80(q2, k2, v2, AdaptiveDyadicConfigV80(sink_tokens=4, window_size=32, page_size=16, beam_width=2, extra_page_budget=0, rotary_dim=16, query_chunk_size=32), tree=tr2)),
    ):
        try:
            bad_call()
            raise AssertionError(f"B08 regression: external tree mismatch ({desc}) was NOT rejected!")
        except ValueError:
            pass

    # --- TEST 4: Multi-Document Packed-Run Incremental Decode (`B09`) + Fixed/Beam Incremental Decode (`B10`) ---
    run_lens = (39, 26, 36, 41, 43)
    run_ids = (0, 1, 0, 2, 1)
    doc_packed = torch.cat([torch.full((1, ln), rid, dtype=torch.int64, device=dev) for ln, rid in zip(run_lens, run_ids)], dim=1)
    t_pk = int(doc_packed.size(1))
    qp = torch.randn((1, t_pk, 4, 16), dtype=torch.float64, device=dev)
    kp = torch.randn((1, t_pk, 2, 16), dtype=torch.float64, device=dev)
    vp = torch.randn((1, t_pk, 2, 16), dtype=torch.float64, device=dev)
    cfg_pk = AdaptiveDyadicConfigV80(sink_tokens=2, window_size=8, page_size=4, beam_width=2, extra_page_budget=2, rotary_dim=8, query_chunk_size=16)
    o_pk_pre, _ = adaptive_dyadic_attention_v80(qp, kp, vp, cfg_pk, doc_ids=doc_packed)
    cache_pk = AdaptiveDyadicDecodeCacheV80(1, t_pk + 8, 4, 2, 16, 16, cfg_pk, device=dev, dtype=torch.float64)
    o_pk0, _ = cache_pk.prefill_init(qp[:, :30], kp[:, :30], vp[:, :30], doc_ids=doc_packed[:, :30])
    pk_outs = [o_pk0]
    for step_i in range(30, t_pk):
        od_i, _ = cache_pk.decode_step(qp[:, step_i : step_i + 1], kp[:, step_i : step_i + 1], vp[:, step_i : step_i + 1], doc_id=doc_packed[:, step_i])
        pk_outs.append(od_i)
    packed_decode_err = float((o_pk_pre - torch.cat(pk_outs, dim=1)).abs().amax().item())
    if packed_decode_err > 1e-12:
        raise AssertionError(f"B09 regression: multi-document packed decode mismatch={packed_decode_err}!")

    # B10: Beam-2 K9 incremental decode emits strictly `B*H_q` histogram entries (NOT full-prefix!) and matches prefill!
    cfg_bm10 = AdaptiveDyadicConfigV80(sink_tokens=2, window_size=8, page_size=16, beam_width=2, extra_page_budget=0, rotary_dim=8, routing_mode="beam_mean_k9")
    o_bm_pre, _ = adaptive_dyadic_attention_v80(qp, kp, vp, cfg_bm10, doc_ids=doc_packed)
    c_bm10 = AdaptiveDyadicDecodeCacheV80(1, t_pk + 8, 4, 2, 16, 16, cfg_bm10, device=dev, dtype=torch.float64)
    o_bm0, _ = c_bm10.prefill_init(qp[:, :t_pk - 5], kp[:, :t_pk - 5], vp[:, :t_pk - 5], doc_ids=doc_packed[:, :t_pk - 5])
    bm_outs = [o_bm0]
    for step_i in range(t_pk - 5, t_pk):
        ob_i, sb_i = c_bm10.decode_step(qp[:, step_i : step_i + 1], kp[:, step_i : step_i + 1], vp[:, step_i : step_i + 1], doc_id=doc_packed[:, step_i])
        if int(sb_i.opened_histogram.sum().item()) != 4:
            raise AssertionError(f"B10 regression: beam decode histogram sum={sb_i.opened_histogram.sum().item()} != 4!")
        bm_outs.append(ob_i)
    beam_decode_err = float((o_bm_pre - torch.cat(bm_outs, dim=1)).abs().amax().item())
    if beam_decode_err > 1e-12:
        raise AssertionError(f"B10 regression: beam incremental decode mismatch={beam_decode_err}!")

    # --- TEST 5: B12 Histogram Validation, B15 JSON-Safe Summary, B23 Strict Delimiter Scorer ---
    try:
        compute_exact_p95_from_histogram_v80(torch.tensor([1, -1], dtype=torch.int64))
        raise AssertionError("B12 regression: negative histogram accepted!")
    except ValueError:
        pass
    _, st_k1_b15 = adaptive_dyadic_attention_v80(
        qp, kp, vp, AdaptiveDyadicConfigV80(sink_tokens=2, window_size=8, page_size=16, extra_page_budget=0, routing_mode="fixed_dyadic_k1")
    )
    summ_b15 = _summarize_stats_host([st_k1_b15], 0)
    json.dumps(summ_b15, allow_nan=False)  # MUST NOT raise ValueError on fixed/beam baseline (`B15`)!

    if not score_complete_answer_v80("  004821.", "004821")[0]:
        raise AssertionError("B23: valid delimited answer rejected!")
    for bad_txt in ("004821", "004821. WRONG", "004821 888888", "004821/777", "0048210."):
        if score_complete_answer_v80(bad_txt, "004821")[0]:
            raise AssertionError(f"B23 regression: malformed answer {bad_txt!r} accepted!")

    # --- TEST 6: RoPE Pairwise Circular Tightening + Lean `valueBound` ---
    t4, d4 = 256, 32
    pos4 = torch.arange(t4, dtype=torch.float64, device=dev)
    k4 = torch.randn((1, t4, 1, d4), dtype=torch.float64, device=dev) * 0.25
    for p_i in range(8):
        ang = pos4 * (0.4 / (1.5 ** p_i))
        k4[0, :, 0, p_i] = torch.cos(ang) * 1.5
        k4[0, :, 0, 8 + p_i] = torch.sin(ang) * 1.5
    q4 = torch.randn((1, t4, 2, d4), dtype=torch.float64, device=dev) * 0.5
    v4 = torch.randn((1, t4, 1, d4), dtype=torch.float64, device=dev)
    cfg_bb = AdaptiveDyadicConfigV80(sink_tokens=4, window_size=32, page_size=16, beam_width=2, extra_page_budget=2, envelope_mode="box_ball", rotary_dim=16, query_chunk_size=32)
    cfg_bbp = AdaptiveDyadicConfigV80(sink_tokens=4, window_size=32, page_size=16, beam_width=2, extra_page_budget=2, envelope_mode="box_ball_pair", rotary_dim=16, query_chunk_size=32)
    _, st_bb = adaptive_dyadic_attention_v80(q4, k4, v4, cfg_bb)
    o_bbp, st_bbp = adaptive_dyadic_attention_v80(q4, k4, v4, cfg_bbp)
    o_ref4, _ = adaptive_dyadic_attention_v80(q4, k4, v4, AdaptiveDyadicConfigV80(sink_tokens=4, window_size=32, page_size=16, routing_mode="dense_exact"))
    m_v_inf = float(v4.abs().amax().item())
    if not bool(((o_bbp - o_ref4).abs().amax(dim=-1).transpose(1, 2) <= 2.0 * m_v_inf * st_bbp.tv_bound + 1e-12).all().item()):
        raise AssertionError("Test 6: Lean valueBound violated!")
    sp_bb, sp_bbp = float(st_bb.max_closed_spread.mean().item()), float(st_bbp.max_closed_spread.mean().item())
    if sp_bbp > sp_bb + 1e-12:
        raise AssertionError(f"Test 6: box_ball_pair spread ({sp_bbp}) > box_ball ({sp_bb})")

    # --- TEST 7: Hardened 4-Dtype FakeCUDA Purity Audit (`0` traps, 9/9 positive controls!) ---
    purity = _run_hardened_fake_cuda_purity_audit_v80()

    # --- TEST 8: Round-2 Audit Regression Suite (`R2-01`–`R2-08`!) ---
    # R2-01: Transposed K view & zero-level layout MUST be rejected fail-closed!
    k_r1 = torch.zeros((1, 4, 1, 4), dtype=torch.float32, device=dev)
    k_r1[0, 1, 0, 0] = 10.0
    k_r1[0, 2, 0, 0] = 1.0
    v_r1 = torch.ones((1, 4, 1, 4), dtype=torch.float32, device=dev)
    q_r1 = torch.ones((1, 4, 1, 4), dtype=torch.float32, device=dev)
    cfg_r1 = AdaptiveDyadicConfigV80(sink_tokens=0, window_size=1, page_size=2, beam_width=1, extra_page_budget=1, rotary_dim=0)
    ss_r1, se_r1 = compute_doc_runs_device_v80(1, 4, dev, None)
    tr_r1 = build_adaptive_envelope_tree_v80(k_r1, v_r1, ss_r1, se_r1, cfg_r1)
    k_r1_T = k_r1.transpose(1, 3)  # same shape/data_ptr/version, different stride!
    try:
        adaptive_dyadic_attention_v80(q_r1, k_r1_T, v_r1, cfg_r1, tree=tr_r1)
        raise AssertionError("R2-01 regression: transposed K view accepted!")
    except ValueError:
        pass
    try:
        zero_lay = compute_adaptive_tree_layout_v80(1, cfg_r1)
        build_adaptive_envelope_tree_v80(torch.ones((1, 5, 1, 4)), torch.ones((1, 5, 1, 4)), *compute_doc_runs_device_v80(1, 5, dev, None), cfg_r1, zero_lay)
        raise AssertionError("R2-01 regression: zero-level layout accepted for 5 tokens!")
    except ValueError:
        pass

    # R2-02: BF16 autocast MUST NOT defeat Higham guard!
    q_r2 = torch.ones((1, 3, 1, 4), dtype=torch.float32, device=dev)
    k_r2 = torch.tensor([[[[1.0, 6.0 / 1024.0, 0.0, 0.0]], [[1.0, 6.0 / 1024.0, 0.0, 0.0]], [[1.0, 5.0 / 1024.0, 0.0, 0.0]]]], dtype=torch.float32, device=dev)
    v_r2 = torch.ones((1, 3, 1, 4), dtype=torch.float32, device=dev)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        _, st_r2 = adaptive_dyadic_attention_v80(q_r2, k_r2, v_r2, cfg_r1)
    if int(st_r2.opened_pages[0, 0, 2].item()) != 1:
        raise AssertionError(f"R2-02 regression: BF16 autocast pruned superior key! opened={st_r2.opened_pages[0,0,2].item()}")

    # R2-03: Uncertified row -> row_unresolved=True, tiny spread expm1 > 0, oracle FP64 cancellation!
    cfg_r3 = AdaptiveDyadicConfigV80(sink_tokens=0, window_size=1, page_size=2, beam_width=1, extra_page_budget=0, rotary_dim=0)
    q_r3 = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]] * 3], dtype=torch.float32, device=dev)
    k_r3 = torch.tensor([[[[2.0e-8, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]], dtype=torch.float32, device=dev)
    v_r3 = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]], [[-1.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]], dtype=torch.float32, device=dev)
    _, st_r3 = adaptive_dyadic_attention_v80(q_r3, k_r3, v_r3, cfg_r3)
    if bool(st_r3.argmax_certified[0, 0, 2].item()) or not bool(st_r3.row_unresolved[0, 0, 2].item()):
        raise AssertionError("R2-03 regression: uncertified row was not marked row_unresolved=True!")
    if float(st_r3.tv_bound[0, 0, 2].item()) <= 0.0 or float(st_r3.kl_bound[0, 0, 2].item()) <= 0.0:
        raise AssertionError(f"R2-03 regression: expm1 cancellation zeroed TV/KL bounds: tv={st_r3.tv_bound[0,0,2].item()}")
    big54 = float(2**54)
    bf_r3 = adaptive_best_first_diagnostic_oracle_v80(
        torch.ones((4,), dtype=torch.float64, device=dev),
        torch.tensor([[big54, -big54, 1.0, 0.0], [big54, -big54, 1.0, 0.0], [0.5, 0.0, 0.0, 0.0]], dtype=torch.float64, device=dev),
        torch.ones((3, 4), dtype=torch.float64, device=dev),
        cfg_r1,
    )
    if bf_r3["strict_certified"]:
        raise AssertionError(f"R2-03 regression: oracle certified FP64 cancellation witness: {bf_r3}")

    # R2-04: Invoke REAL eval_suite_v73.build_provenance_metadata without argument mocks!
    eval73 = _import_eval_suite_v73()
    prov_r4 = eval73.build_provenance_metadata(
        device="cpu",
        datasets=[{"name": "selftest_r204", "split": "eval", "domain": "retrieval_passkey", "token_count": 16, "n_docs": 1}],
        teacher_config={"model_name": "synthetic_selftest"},
        student_config={"arms": ["adaptive_envelope"], "dtype": "torch.float32"},
        seeds={"main": 20261219},
        notes={"synthetic_verification_only": True},
    )
    eval73.assert_strict_rfc8259_json(prov_r4)

    # R2-08: total_closures increments & inference-mode prefill_init works cleanly!
    with torch.inference_mode():
        c_inf = AdaptiveDyadicDecodeCacheV80(1, 32, 2, 1, 8, 8, cfg_r1, device=dev, dtype=torch.float32)
        qi = torch.randn((1, 4, 2, 8), device=dev)
        ki = torch.randn((1, 4, 1, 8), device=dev)
        vi = torch.randn((1, 4, 1, 8), device=dev)
        c_inf.prefill_init(qi, ki, vi)
        for _ in range(4):
            c_inf.decode_step(qi[:, :1], ki[:, :1], vi[:, :1])
        if c_inf.total_closures <= 0:
            raise AssertionError(f"R2-08 regression: total_closures did not increment ({c_inf.total_closures})!")

    # --- TEST 9: Round-3 Audit Regression Suite (`R3-01`–`R3-09`!) ---
    # R3-01: Overlapping `level_offsets=(0, 0)` MUST be rejected fail-closed!
    cfg_r31 = AdaptiveDyadicConfigV80(sink_tokens=0, window_size=1, page_size=2, rotary_dim=4, extra_page_budget=1, use_safe_threshold_prune=True)
    lay_r31 = compute_adaptive_tree_layout_v80(9, cfg_r31)
    bad_lay_r31 = _dc_replace(lay_r31, level_offsets=(0, 0))
    try:
        build_adaptive_envelope_tree_v80(
            torch.zeros((1, 9, 1, 4), device=dev),
            torch.zeros((1, 9, 1, 4), device=dev),
            *compute_doc_runs_device_v80(1, 9, dev, None),
            cfg_r31,
            bad_lay_r31,
        )
        raise AssertionError("R3-01 regression: overlapping level_offsets accepted!")
    except ValueError:
        pass

    # R3-02: Public external-tree reuse under `torch.inference_mode()` MUST be rejected fail-closed!
    with torch.inference_mode():
        q_i32 = torch.ones((1, 3, 1, 4), device=dev)
        k_i32 = torch.zeros((1, 3, 1, 4), device=dev)
        k_i32[0, 2, 0, 0] = 1.0
        v_i32 = torch.ones((1, 3, 1, 4), device=dev)
        tr_i32 = build_adaptive_envelope_tree_v80(k_i32, v_i32, *compute_doc_runs_device_v80(1, 3, dev, None), cfg_r1)
        try:
            adaptive_dyadic_attention_v80(q_i32, k_i32, v_i32, cfg_r1, tree=tr_i32)
            raise AssertionError("R3-02 regression: unversioned inference_mode external tree accepted!")
        except ValueError:
            pass

    # R3-03: Reversed FP64 cancellation witness in diagnostic oracle MUST NOT certify wrong winner!
    bf_r33 = adaptive_best_first_diagnostic_oracle_v80(
        torch.ones((4,), dtype=torch.float64, device=dev),
        torch.tensor([[big54, -big54, -1.0, 0.0], [-2.0, 0.0, 0.0, 0.0], [-0.5, 0.0, 0.0, 0.0]], dtype=torch.float64, device=dev),
        torch.ones((3, 4), dtype=torch.float64, device=dev),
        cfg_r1,
    )
    if bf_r33["strict_certified"] or bf_r33["exact_argmax_recovered"]:
        raise AssertionError(f"R3-03 regression: reversed cancellation oracle witness certified wrong winner: {bf_r33}")

    # R3-04: Masked interior token MUST NOT dilute Fixed K1 / Fixed K9 / Beam-2 K9 below 1.0 (both prefill & decode)!
    q_r34 = torch.zeros((1, 17, 1, 4), dtype=torch.float64, device=dev)
    k_r34 = torch.zeros((1, 17, 1, 4), dtype=torch.float64, device=dev)
    v_r34 = torch.ones((1, 17, 1, 4), dtype=torch.float64, device=dev)
    km_r34 = torch.ones((1, 17), dtype=torch.bool, device=dev)
    km_r34[0, 5] = False
    for rm_r34 in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
        cfg_m34 = AdaptiveDyadicConfigV80(sink_tokens=0, window_size=1, page_size=16, extra_page_budget=0, rotary_dim=0, routing_mode=rm_r34)
        o_m34, _ = adaptive_dyadic_attention_v80(q_r34, k_r34, v_r34, cfg_m34, key_valid_mask=km_r34)
        val_m34 = float(o_m34[0, 16, 0, 0].item())
        if abs(val_m34 - 1.0) > 1e-12:
            raise AssertionError(f"R3-04 regression ({rm_r34} prefill): masked mass leaked! got {val_m34} != 1.0")
        c_m34 = AdaptiveDyadicDecodeCacheV80(1, 32, 1, 1, 4, 4, cfg_m34, device=dev, dtype=torch.float64)
        c_m34.prefill_init(q_r34[:, :16], k_r34[:, :16], v_r34[:, :16], key_valid_mask=km_r34[:, :16])
        o_d34, _ = c_m34.decode_step(q_r34[:, 16:17], k_r34[:, 16:17], v_r34[:, 16:17], key_valid=km_r34[:, 16])
        val_d34 = float(o_d34[0, 0, 0, 0].item())
        if abs(val_d34 - 1.0) > 1e-12:
            raise AssertionError(f"R3-04 regression ({rm_r34} decode): masked mass leaked! got {val_d34} != 1.0")

    # R3-05: 4D attention_mask MUST be rejected fail-closed!
    try:
        _extract_key_valid_mask_from_attn_mask(torch.ones((1, 1, 5, 5), dtype=torch.bool, device=dev), 1, 5)
        raise AssertionError("R3-05 regression: 4D attention_mask accepted!")
    except ValueError:
        pass

    # R3-07: Public external-tree validation MUST invoke ZERO `torch.equal` host syncs!
    _orig_eq = torch.equal
    _eq_calls = 0

    def _spy_eq(*a: Any, **kw: Any) -> bool:
        nonlocal _eq_calls
        _eq_calls += 1
        return _orig_eq(*a, **kw)

    torch.equal = _spy_eq  # type: ignore[assignment]
    try:
        adaptive_dyadic_attention_v80(q2, k2, v2, cfg_full, tree=tr2)
        if _eq_calls != 0:
            raise AssertionError(f"R3-07 regression: public external-tree validation called torch.equal {_eq_calls} times!")
    finally:
        torch.equal = _orig_eq  # type: ignore[assignment]

    # R3-09: 8-decoy extreme depths [0.05, 0.95] MUST preserve two-sided distractors (`1 <= n_before <= 7`)!
    probes_r39 = generate_multidepth_distractor_probes_v80(
        context_lengths=(512,), depths=(0.05, 0.50, 0.95), decoy_counts=(8,), trials_per_cell=1, seed=42
    )
    for pr39 in probes_r39:
        if pr39.decoys_before_target < 1 or pr39.decoys_after_target < 1:
            raise AssertionError(
                f"R3-09 regression: one-sided decoys at depth={pr39.depth_target}: {pr39.decoys_before_target}/{pr39.decoys_after_target}"
            )

    # --- TEST 10: Round-4 Audit Regression Suite (`R4-01`–`R4-06` + Histogram Distribution Check!) ---
    # R4-01: Shortened `node_pair_rho` on external tree MUST be rejected fail-closed!
    k_41 = torch.zeros((1, 9, 1, 4), dtype=torch.float32, device=dev)
    k_41[0, 2, 0, 0] = 26.0
    k_41[0, 8, 0, 0] = 1.0
    v_41 = torch.ones((1, 9, 1, 4), dtype=torch.float32, device=dev)
    q_41 = torch.ones((1, 9, 1, 4), dtype=torch.float32, device=dev)
    tr_41 = build_adaptive_envelope_tree_v80(k_41, v_41, *compute_doc_runs_device_v80(1, 9, dev, None), cfg_r31)
    assert tr_41.node_pair_rho is not None
    bad_tr_41 = _dc_replace(tr_41, node_pair_rho=tr_41.node_pair_rho[:, :, 1:, :])
    try:
        adaptive_dyadic_attention_v80(q_41, k_41, v_41, cfg_r31, tree=bad_tr_41)
        raise AssertionError("R4-01 regression: shortened node_pair_rho external tree accepted!")
    except ValueError:
        pass

    # R4-02: Inference-mode mutated `seg_start`/`seg_end` MUST NOT establish reusable external-tree provenance!
    k_42 = torch.zeros((1, 3, 1, 4), dtype=torch.float32, device=dev)
    k_42[0, 0, 0, 0] = 26.0
    k_42[0, 2, 0, 0] = 1.0
    v_42 = torch.ones((1, 3, 1, 4), dtype=torch.float32, device=dev)
    q_42 = torch.ones((1, 3, 1, 4), dtype=torch.float32, device=dev)
    with torch.inference_mode():
        s_42, e_42 = compute_doc_runs_device_v80(1, 3, dev, None)
        s_42[:, 1:] = 1
        e_42[:, 0] = 1
        tr_42 = build_adaptive_envelope_tree_v80(k_42, v_42, s_42, e_42, cfg_r1)
    try:
        adaptive_dyadic_attention_v80(q_42, k_42, v_42, cfg_r1, tree=tr_42)
        raise AssertionError("R4-02 regression: inference-mode segmentation external tree accepted!")
    except ValueError:
        pass

    # R4-03: Masked NaN/+Inf/-Inf in K & V MUST NOT contaminate Fixed K1/K9/Beam-2 K9 (prefill & decode)!
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        k_43 = torch.zeros((1, 17, 1, 4), dtype=torch.float64, device=dev)
        v_43 = torch.ones((1, 17, 1, 4), dtype=torch.float64, device=dev)
        k_43[0, 5, 0, :] = bad_val
        v_43[0, 5, 0, :] = bad_val
        km_43 = torch.ones((1, 17), dtype=torch.bool, device=dev)
        km_43[0, 5] = False
        for rm_43 in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
            cfg_43 = AdaptiveDyadicConfigV80(sink_tokens=0, window_size=1, page_size=16, extra_page_budget=0, rotary_dim=0, routing_mode=rm_43)
            o_43, _ = adaptive_dyadic_attention_v80(q_r34, k_43, v_43, cfg_43, key_valid_mask=km_43)
            if abs(float(o_43[0, 16, 0, 0].item()) - 1.0) > 1e-12:
                raise AssertionError(f"R4-03 regression ({rm_43} prefill, bad={bad_val}): got {o_43[0, 16, 0, 0].item()}")
            c_43 = AdaptiveDyadicDecodeCacheV80(1, 32, 1, 1, 4, 4, cfg_43, device=dev, dtype=torch.float64)
            c_43.prefill_init(q_r34[:, :16], k_43[:, :16], v_43[:, :16], key_valid_mask=km_43[:, :16])
            od_43, _ = c_43.decode_step(q_r34[:, 16:17], k_43[:, 16:17], v_43[:, 16:17], key_valid=km_43[:, 16])
            if abs(float(od_43[0, 0, 0, 0].item()) - 1.0) > 1e-12:
                raise AssertionError(f"R4-03 regression ({rm_43} decode, bad={bad_val}): got {od_43[0, 0, 0, 0].item()}")

    # Non-blocking L362 hardening: fabricated histogram distribution MUST be rejected!
    fake_hist = st_f2.opened_histogram.clone()
    if int(fake_hist.numel()) >= 2:
        fake_hist[0] = int(st_f2.opened_pages.numel())
        fake_hist[1:] = 0
        if not torch.equal(fake_hist, st_f2.opened_histogram):
            try:
                _summarize_stats_host([_dc_replace(st_f2, opened_histogram=fake_hist)], cfg_full.extra_page_budget)
                raise AssertionError("Histogram distribution mismatch was not rejected!")
            except ValueError:
                pass

    return {
        "schema_version": "chord_v80_adaptive_dyadic_selftest_v5",
        "synthetic_verification_only": True,
        "all_passed": True,
        "wall_s": round(time.perf_counter() - t0, 3),
        "test1_dilution_witness": {
            "dense_val": dense_val,
            "fixed_k1_val": k1_val,
            "fixed_k9_val": k9_val,
            "beam2_k9_val": beam_val,
            "adaptive_val": adp_val,
            "adaptive_certified": adp_cert,
        },
        "test2_r1_soundness_closures_b02_to_b07": True,
        "test3_full_open_max_err": full_open_max_err,
        "test4_packed_multidoc_decode_err": packed_decode_err,
        "test4_beam_incremental_decode_err": beam_decode_err,
        "test5_json_safe_and_strict_scorer": True,
        "test6_rope_pair_tightening": {"box_ball_mean_spread": sp_bb, "box_ball_pair_mean_spread": sp_bbp},
        "test7_fake_cuda_purity": purity,
        "test8_r2_closures_r201_to_r208": True,
        "test9_r3_closures_r301_to_r309": True,
        "test10_r4_closures_r401_to_r406": True,
    }


def run_synthetic_smoke_v80() -> dict[str, Any]:
    """Miniature synthetic 5-arm same-config smoke benchmark (explicitly labeled synthetic!)."""
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    torch.manual_seed(42)

    t_len, h_q, h_kv, d_k = 512, 4, 2, 32
    depths = (0.10, 0.35, 0.60, 0.85)
    arm_results: dict[str, Any] = {}

    trials: list[tuple[Tensor, Tensor, Tensor, int]] = []
    for dep in depths:
        q = torch.randn((1, t_len, h_q, d_k), dtype=torch.float32, device=dev) * 0.05
        k = torch.randn((1, t_len, h_kv, d_k), dtype=torch.float32, device=dev) * 0.15
        v = torch.zeros((1, t_len, h_kv, d_k), dtype=torch.float32, device=dev)
        k[0, 4:440, :, 0] = 16.0
        n_pos = max(4, min(420, int(round(dep * 440))))
        pg_start = 4 + ((n_pos - 4) // 16) * 16
        k[0, pg_start : pg_start + 16, :, 0] = 0.0
        for j in range(16):
            p_abs = pg_start + j
            if p_abs != n_pos:
                k[0, p_abs, :, 1 + (j % (d_k - 1))] = 200.0
        k[0, n_pos, :, 0] = 80.0
        v[0, n_pos, :, 0] = 1.0
        q[0, -1, :, :] = 0.0
        q[0, -1, :, 0] = 1.0
        trials.append((q, k, v, n_pos))

    for arm in _VALID_ARMS:
        cfg = AdaptiveDyadicConfigV80(
            sink_tokens=4,
            window_size=64,
            page_size=16,
            beam_width=2,
            extra_page_budget=4 if arm == "adaptive_envelope" else 0,
            envelope_mode="box_ball_pair",
            rotary_dim=8,
            query_chunk_size=64,
            routing_mode=arm,  # type: ignore[arg-type]
        )
        hits = 0
        st_list: list[AdaptiveAttentionStatsV80] = []
        t_a0 = time.perf_counter()
        for q, k, v, _n_pos in trials:
            o, st = adaptive_dyadic_attention_v80(q, k, v, cfg)
            st_list.append(st)
            if float(o[0, -1, :, 0].mean().item()) > 0.90:
                hits += 1
        elapsed_ms = (time.perf_counter() - t_a0) * 1000.0
        summ = _summarize_stats_host(st_list, cfg.extra_page_budget)
        arm_results[arm] = {
            "policy_hash": cfg.policy_hash(),
            "synthetic_needle_recall_pct": 100.0 * float(hits) / float(len(trials)),
            "hits": hits,
            "trials": len(trials),
            "elapsed_ms_cpu_synthetic": round(elapsed_ms, 2),
            "mean_extra_pages": round(summ["mean_extra_pages"], 4),
            "p95_extra_pages": summ["p95_extra_pages"],
            "max_extra_pages": summ["max_extra_pages"],
            "argmax_certified_pct": round(summ["argmax_certified_pct"], 2),
            "kl_bound_status": summ["kl_bound_status"],
        }

    probes = generate_multidepth_distractor_probes_v80(
        context_lengths=(512,), depths=(0.25, 0.75), decoy_counts=(0, 8), trials_per_cell=1
    )
    return {
        "schema_version": "chord_v80_adaptive_dyadic_smoke_v2",
        "synthetic_verification_only": True,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "wall_s": round(time.perf_counter() - t0, 3),
        "probe_generator_count": len(probes),
        "arm_results": arm_results,
    }


_LIVE_ONLY_FLAGS: tuple[str, ...] = (
    "lengths",
    "depths",
    "decoys",
    "trials",
    "extra_pages",
    "beam_width",
    "page_size",
    "window_size",
    "sink_tokens",
    "max_new_tokens",
    "seed",
    "allow_extrapolation",
)


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Chord v8.0 GPU-Native Adaptive Query-Dependent Dyadic Retrieval & Same-Config Benchmark"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run synthetic mathematical, R1-regression & 4-dtype FakeCUDA purity audit")
    mode.add_argument("--smoke", action="store_true", help="Run miniature synthetic 5-arm smoke verification")
    mode.add_argument("--live-hf", type=str, default=None, help="Run live GPU same-config 5-arm shootout on HF checkpoint")
    p.add_argument("--lengths", type=str, default=None, help="[live-hf only] Comma-separated context lengths")
    p.add_argument("--depths", type=str, default=None, help="[live-hf only] Comma-separated needle depths")
    p.add_argument("--decoys", type=str, default=None, help="[live-hf only] Comma-separated distractor counts")
    p.add_argument("--trials", type=int, default=None, help="[live-hf only] Trials per (length, depth, decoy) cell")
    p.add_argument("--extra-pages", type=int, default=None, help="[live-hf only] Extra raw page budget B_open")
    p.add_argument("--beam-width", type=int, default=None, help="[live-hf only] Base internal beam width b")
    p.add_argument("--page-size", type=int, default=None, help="[live-hf only] Base page width P")
    p.add_argument("--window-size", type=int, default=None, help="[live-hf only] Exact local window W")
    p.add_argument("--sink-tokens", type=int, default=None, help="[live-hf only] Direct per-document sink count S")
    p.add_argument("--max-new-tokens", type=int, default=None, help="[live-hf only] Greedy generation budget")
    p.add_argument("--seed", type=int, default=None, help="[live-hf only] Deterministic RNG seed")
    p.add_argument("--allow-extrapolation", action="store_true", default=None, help="[live-hf only] Explicitly allow lengths > native max_position_embeddings")
    p.add_argument("--out", type=str, default=None, help="Optional output path for strict RFC-8259 JSON")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)
    if args.self_test or args.smoke:
        # Strict B13 rejection: live-only flags MUST NOT be silently ignored in synthetic modes!
        bad_flags = [f"--{name.replace('_', '-')}" for name in _LIVE_ONLY_FLAGS if getattr(args, name) is not None]
        if bad_flags:
            parser.error(f"Live-only flag(s) {bad_flags} are not permitted with --self-test / --smoke (`B13`)")
        res = run_self_test_v80() if args.self_test else run_synthetic_smoke_v80()
    else:
        lengths_s = args.lengths if args.lengths is not None else "2048,8192,16384,32768,65536,131072"
        depths_s = args.depths if args.depths is not None else "0.05,0.25,0.50,0.75,0.95"
        decoys_s = args.decoys if args.decoys is not None else "0,8,64"
        lengths = tuple(int(x.strip()) for x in lengths_s.split(",") if x.strip())
        depths = tuple(float(x.strip()) for x in depths_s.split(",") if x.strip())
        decoys = tuple(int(x.strip()) for x in decoys_s.split(",") if x.strip())
        res = run_live_hf_same_config_shootout_v80(
            args.live_hf,
            context_lengths=lengths,
            depths=depths,
            decoy_counts=decoys,
            trials_per_cell=args.trials if args.trials is not None else 2,
            extra_page_budget=args.extra_pages if args.extra_pages is not None else 8,
            beam_width=args.beam_width if args.beam_width is not None else 2,
            page_size=args.page_size if args.page_size is not None else 16,
            window_size=args.window_size if args.window_size is not None else 256,
            sink_tokens=args.sink_tokens if args.sink_tokens is not None else 4,
            max_new_tokens=args.max_new_tokens if args.max_new_tokens is not None else 12,
            seed=args.seed if args.seed is not None else 20261219,
            allow_extrapolation=bool(args.allow_extrapolation),
        )
    text = json.dumps(res, indent=2, sort_keys=True, allow_nan=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
