# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 — Pure-GPU Dense-to-Hybrid Root-Cause Diagnostic & Optimal Transpile Recipe.

Clean, standalone pure-GPU implementation of the Stage 1 Dense-to-Hybrid Monograph
(`astra_v80_dense_to_hybrid_recipe.md`, companion Lean Module #44 `Chord.V80.DenseToHybridRecipe`)
addressing the live `Qwen/Qwen2.5-0.5B` Dense-to-Hybrid conversion gap (`#1191`, `#1194`, `#1199`):

  - **Exact Trainable Parameter & Streaming Cache Ledgers (§0.9–§0.10):**
    Bit-exact integer ledgers matching Lean `parameters`, `windows`, `cache8`, `cache128`:
    `494,032,768` dense, `73,170,944` 4-tier vocab, `411,457,408` (`57` FFN cuts), `394,942,336`
    (`105` FFN cuts), `B_D(W) = 34,320 + 512*(W+4)`, `B_Y(8192) = 272,944`, `hybrid(8192, 18) =
    2,577,984 B` (`39.05x`), `hybrid(8192, 16) = 3,018,368 B` (`33.35x`), `hybrid(8192, 12) =
    3,899,136 B` (`25.82x`), explicit separation of `"static_frontier"` (`O(log T)`),
    `"adaptive_full"` (`O(T)`, `38,679,264 B` = `2.60x` for 12 retained + 36 `W=64` Design-D),
    and `"adaptive_bounded"` (`O(1)` cap-1024 archive, `3,068,064 B` = `32.81x` at 8K).
  - **3 Fast Pure-GPU Diagnostic Probes (§2.3–§2.5, 0 `[B,H,T,T]` / 0 `[N,V]` allocs):**
    1. Probe 1: Streaming tiled attention anatomy per `(layer, kv_group, head)` over
       `W in {16, 32, 64, 128, 256}`, `S=4` with future-NaN isolation.
    2. Probe 2: Exact single-layer (`24`) and single-KV-group (`48`) streamed terminal-KL +
       protected retrieval sweep (including frozen-mixer counterfactuals: exact vs static Dyadic
       vs Adaptive Dyadic `#41`).
    3. Probe 3: Exact signed pairwise interaction matrix `I_ij = K(S_ij) - K(S_i) - K(S_j) + K(S_0)`
       plus exact 4-arm `M00/M10/M01/M11` vocabulary/FFN Shapley decomposition (`phi_V, phi_F`).
  - **Exact Rank-`P` (`P in {1, 2, 3}`) WY-Fused Design-D Operator & Intra-Layer KV-Group Split
    (§0.3, §1.3, §1.9–§1.10, §2.6):**
    - Preserves incumbent rank-1 Design-D bit-for-bit via identity-paddable physical corrections
      (`gamma_p = 0 -> exact rank-1`, `Theorem 8`) and exact closed-form WY fusion (`P=1,2,3`).
    - Explicit empty-local `W=0` pure-recurrent ablation branch.
    - `IntraLayerSplitAttentionV80` enables per-KV-group routing (`exact`, `static_dyadic`,
      `adaptive_full`, `adaptive_bounded`, `design_d`), directly supporting the matched-byte
      `2,577,984 B` equal-resource mixed-layer split experiment (`strict_split`).
  - **Joint Layer/KV-Group Bellman DP with Outward-Rounded Optimality Certificate (§2.7–§2.8):**
    Pure-device static-shape DP with deterministic action tie-breaking, exact GCD resource units,
    explicit feasibility masks, optional top-risk pairwise interaction frontier, and primal/dual
    potential certificate `(eps_slack, delta_slack, certified_gap)`.
  - **Post-Conversion Solvers & 14B Out-of-Core Residency Planner (§1.14–§1.16, §2.10–§2.13):**
    Implements standalone pure-GPU building blocks — scale-preserving suffix-Fisher FFN scoring (`F4`),
    held-out sequential `eta`-adaptive drift-absorbing ridge with scale-invariant orthonormal protected
    nullspace projection (`FT34`) & deployment-dtype replay, strict coupled rollback gate (`FT36`/`FT65`),
    streamed deployment-dtype-verified terminal RMSNorm Newton–CG, and exact `Qwen2.5-14B` 2-slot
    out-of-core residency planning (full FFN/vocab pruning hooks remain in `oneshot_kld_tuner_v73.py`
    and `minimax_vocab_coverage_v80.py`). Zero `linalg_*` / `lift_fresh` / host-sync traps across all
    4 dtypes (`BF16`/`FP16`/`FP32`/`FP64`), strict RFC-8259 JSON provenance, and explicit
    `synthetic_verification_only` labeling for local self-test/smoke runs (`--live-hf` fails closed
    unless CUDA is available). Note: Design-D and bounded-archive recurrences are zero-sync pure-device
    reference loops (§2.6), distinct from fused Triton/CUDA scan kernels.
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
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace as _dc_replace
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ============================================================================
# SECTION 1: Strict Input Validators, Constants & Exact Ledgers (§0.9–§0.10)
# ============================================================================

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
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

        return any(isinstance(m, FakeTensorMode) for m in _get_current_dispatch_mode_stack())
    except Exception:
        return False


def _no_autocast_ctx(device: torch.device) -> Any:
    dev_t = device.type if device.type in ("cuda", "cpu", "xpu", "mps") else "cpu"
    return torch.amp.autocast(device_type=dev_t, enabled=False)


def _validate_int_strict(
    val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer (not bool/float), got {type(val).__name__}: {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name}={val} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name}={val} must be <= {max_val}")
    return int(val)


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
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be bool, got {type(val).__name__}: {val!r}")
    return val


def _validate_seed_strict(seed: Any, name: str = "seed") -> int:
    return _validate_int_strict(seed, name, min_val=0, max_val=_MAX_SEED_INT)


def _import_sibling_module(module_name: str) -> Any:
    """Import sibling module in `benchmarks/v7_0_transport` cleanly whether imported as package or script."""
    here = Path(__file__).resolve().parent
    try:
        return importlib.import_module(f"benchmarks.v7_0_transport.{module_name}")
    except Exception:
        pass
    try:
        return importlib.import_module(module_name)
    except Exception:
        pass
    mod_path = here / f"{module_name}.py"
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
    """Recursively reject non-`str` JSON object keys (parity with `eval_suite_v73.assert_strict_rfc8259_json`, `B13`)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"JSON object key at {path} must be str, got {type(k).__name__}: {k!r}")
            _assert_json_str_keys_v80(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_json_str_keys_v80(v, f"{path}[{i}]")


def assert_strict_rfc8259_json_v80(obj: Any) -> str:
    """Validate and return strict RFC-8259 JSON (str keys only, `allow_nan=False`, round-trip finite check)."""
    _assert_json_str_keys_v80(obj)
    s = json.dumps(obj, allow_nan=False, sort_keys=True)

    def _reject_const(c: str) -> Any:
        raise ValueError(f"Non-RFC-8259 JSON constant: {c}")

    def _check_finite_float(tok: str) -> float:
        v = float(tok)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite JSON float: {tok}")
        return v

    json.loads(s, parse_constant=_reject_const, parse_float=_check_finite_float)
    return s


# --- Exact Parameter & Streaming Cache Ledgers (§0.9–§0.10, Lean `parameters`/`windows`/`cache8`/`cache128`) ---

QWEN25_0P5B_VOCAB_SIZE: int = 151_936
QWEN25_0P5B_HIDDEN_DIM: int = 896
QWEN25_0P5B_NUM_LAYERS: int = 24
QWEN25_0P5B_NUM_Q_HEADS: int = 14
QWEN25_0P5B_NUM_KV_HEADS: int = 2
QWEN25_0P5B_HEAD_DIM: int = 64
QWEN25_0P5B_FFN_DIM: int = 4_864
QWEN25_0P5B_FFN_GROUP_SIZE: int = 128

QWEN25_14B_PARAMS_EXACT: int = 14_770_033_664
QWEN25_14B_HIDDEN_DIM: int = 5_120


def qwen25_dense_params_exact_v80(
    *,
    vocab_size: int = QWEN25_0P5B_VOCAB_SIZE,
    d_model: int = QWEN25_0P5B_HIDDEN_DIM,
    n_layers: int = QWEN25_0P5B_NUM_LAYERS,
    n_q_heads: int = QWEN25_0P5B_NUM_Q_HEADS,
    n_kv_heads: int = QWEN25_0P5B_NUM_KV_HEADS,
    ffn_dim: int = QWEN25_0P5B_FFN_DIM,
) -> dict[str, int]:
    """Exact Qwen2.5 tied dense parameter breakdown (§0.9, Lean `parameters`: `494,032,768`)."""
    v = _validate_int_strict(vocab_size, "vocab_size", min_val=1)
    d = _validate_int_strict(d_model, "d_model", min_val=1)
    L = _validate_int_strict(n_layers, "n_layers", min_val=1)
    q = _validate_int_strict(n_q_heads, "n_q_heads", min_val=1)
    g = _validate_int_strict(n_kv_heads, "n_kv_heads", min_val=1)
    f = _validate_int_strict(ffn_dim, "ffn_dim", min_val=1)
    if d % q != 0:
        raise ValueError(f"d_model={d} must be divisible by n_q_heads={q}")
    d_h = d // q
    k_dim = g * d_h
    vocab_p = v * d
    attn_p = L * (2 * d * (d + k_dim) + d + 2 * k_dim)
    ffn_p = 3 * L * d * f
    norm_p = (2 * L + 1) * d
    return {
        "tied_vocab_params": vocab_p,
        "attention_params": attn_p,
        "swiglu_params": ffn_p,
        "rmsnorm_params": norm_p,
        "total_params": vocab_p + attn_p + ffn_p + norm_p,
    }


def qwen25_four_tier_vocab_params_exact_v80(
    *,
    d_model: int = QWEN25_0P5B_HIDDEN_DIM,
    head_size: int = 19_264,
    tier_counts: tuple[int, int, int, int] = (16_736, 32_768, 49_152, 34_016),
    tier_ranks: tuple[int, int, int, int] = (640, 512, 384, 256),
) -> int:
    """Exact Qwen2.5 4-tier shared-basis tied vocab parameter count (§0.9: `73,170,944`)."""
    d = _validate_int_strict(d_model, "d_model", min_val=1)
    h = _validate_int_strict(head_size, "head_size", min_val=0)
    n_tot_tail = sum(_validate_int_strict(x, "tier_count", min_val=0) for x in tier_counts)
    r_list = [_validate_int_strict(r, "tier_rank", min_val=1, max_val=d) for r in tier_ranks]
    if len(tier_counts) != len(r_list) or len(r_list) == 0:
        raise ValueError("tier_counts and tier_ranks must have identical nonempty lengths")
    r_max = max(r_list)
    return h * d + d * r_max + sum(n * r for n, r in zip(tier_counts, r_list)) + 2 * n_tot_tail + d


def qwen25_0p5b_parameter_ledger_v80() -> dict[str, int]:
    """Exact Qwen2.5-0.5B trainable parameter ledger matching Lean `Chord.V80.DenseToHybridRecipe.parameters`."""
    dense = qwen25_dense_params_exact_v80()
    p_dense = dense["total_params"]
    p_v = qwen25_four_tier_vocab_params_exact_v80()
    g_cost = 3 * QWEN25_0P5B_HIDDEN_DIM * QWEN25_0P5B_FFN_GROUP_SIZE  # 344,064
    vocab_saving = dense["tied_vocab_params"] - p_v  # 62,963,712 = 183 * 344,064
    p_57 = p_dense - vocab_saving - 57 * g_cost  # 411,457,408
    p_104 = p_dense - vocab_saving - 104 * g_cost  # 395,286,400
    p_105 = p_dense - vocab_saving - 105 * g_cost  # 394,942,336
    return {
        "dense_total_params": p_dense,
        "tied_vocab_dense_params": dense["tied_vocab_params"],
        "four_tier_vocab_params": p_v,
        "vocab_saving_params": vocab_saving,
        "ffn_group_params": g_cost,
        "vocab_saving_in_ffn_groups": vocab_saving // g_cost,
        "student_57_params": p_57,
        "student_57_ffn_width": QWEN25_0P5B_NUM_LAYERS * QWEN25_0P5B_FFN_DIM - 57 * QWEN25_0P5B_FFN_GROUP_SIZE,
        "student_104_params": p_104,
        "student_105_params": p_105,
        "student_105_ffn_width": QWEN25_0P5B_NUM_LAYERS * QWEN25_0P5B_FFN_DIM - 105 * QWEN25_0P5B_FFN_GROUP_SIZE,
    }


def dyadic_frontier_live_nodes_v80(
    seqlen: int, *, window_size: int = 256, sink_tokens: int = 4, page_size: int = 16
) -> int:
    """Exact live carry-chain frontier node count `N(T)` (§0.10: `N(8192)=19`, `N(131072)=31`)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=0)
    w = _validate_int_strict(window_size, "window_size", min_val=0)
    s = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    p = _validate_int_strict(page_size, "page_size", min_val=1)
    n_cur = max(0, t - w - s) // p
    total = 0
    while n_cur > 0:
        n_next = max(0, n_cur - 2) // 2
        total += n_cur - 2 * n_next
        n_cur = n_next
    return total


def adaptive_tree_slots_v80(seqlen: int, n_levels: int, *, page_size: int = 16) -> int:
    """Exact geometric tree slot count `M(T, L)` (§0.10: `slots(8192,8)=1020`, `slots(131072,12)=16380`)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=0)
    L = _validate_int_strict(n_levels, "n_levels", min_val=0)
    p = _validate_int_strict(page_size, "page_size", min_val=1)
    total = 0
    cur_t = t
    for _ in range(L):
        total += cur_t // p
        cur_t //= 2
    return total


def adaptive_tree_levels_v80(
    seqlen: int, *, window_size: int = 256, sink_tokens: int = 4, page_size: int = 16
) -> int:
    """Exact active dyadic tree level count for `seqlen` (`8` at 8192, `12` at 131072 for default W=32/S=4/P=16)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=0)
    w = _validate_int_strict(window_size, "window_size", min_val=0)
    s = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    p = _validate_int_strict(page_size, "page_size", min_val=1)
    n_cur = max(0, t - w - s) // p
    lvls = 0
    while n_cur > 0:
        lvls += 1
        n_cur = max(0, n_cur - 2) // 2
    return lvls


def design_d_group_bytes_v80(
    window_size: int,
    *,
    sink_tokens: int = 4,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    kv_elem_bytes: int = 2,
    state_elem_bytes: int = 4,
) -> int:
    """Exact persistent cache bytes for ONE Design-D KV group (`B_D_group(W) = 17,160 + 256*(W+4)` for `d_h=64`)."""
    w = _validate_int_strict(window_size, "window_size", min_val=0)
    s = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    d = _validate_int_strict(head_dim, "head_dim", min_val=1)
    kb = _validate_int_strict(kv_elem_bytes, "kv_elem_bytes", min_val=1)
    sb = _validate_int_strict(state_elem_bytes, "state_elem_bytes", min_val=1)
    # Recurrent state per KV group: B in R^{(d+1) x d}, U in R^{d+1}, J in R^{d+1} -> (d+1)*(d+2) FP32 elements
    state_bytes = sb * (d + 1) * (d + 2)
    ring_bytes = 2 * d * kb * (w + s)
    return state_bytes + ring_bytes


def static_dyadic_group_bytes_v80(
    seqlen: int,
    *,
    window_size: int = 256,
    sink_tokens: int = 4,
    page_size: int = 16,
    k_promoted: int = 9,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    kv_elem_bytes: int = 2,
) -> int:
    """Exact persistent live-frontier bytes for ONE Static Dyadic KV group (§0.10: `136,472` at 8K, `178,040` at 128K)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=0)
    w = _validate_int_strict(window_size, "window_size", min_val=0)
    s = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    p = _validate_int_strict(page_size, "page_size", min_val=1)
    kp = _validate_int_strict(k_promoted, "k_promoted", min_val=1)
    d = _validate_int_strict(head_dim, "head_dim", min_val=1)
    kb = _validate_int_strict(kv_elem_bytes, "kv_elem_bytes", min_val=1)
    raw_ring = (w + p + s) * (2 * d * kb)
    n_nodes = dyadic_frontier_live_nodes_v80(t, window_size=w, sink_tokens=s, page_size=p)
    # Per-group node payload: kp FP16 K/V pairs + 2 FP32 residual sums + kp*kp/2 FP64 priority matrix share
    # Exact match to Lean `groupY t := 276*256 + nodes 16 (pages t) * (9*256 + 512 + 9*9*8)` = 70,656 + N * 3,464!
    per_node = kp * (2 * d * kb) + 2 * d * 4 + kp * kp * 8
    return raw_ring + n_nodes * per_node


def adaptive_full_bytes_v80(
    seqlen: int,
    n_groups: int,
    *,
    n_levels: int | None = None,
    page_size: int = 16,
    window_size: int = 32,
    sink_tokens: int = 4,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
) -> int:
    """Exact Module #41 `AdaptiveDyadicDecodeCacheV80` bytes (§0.10, Lean `adaptive(t, n, g)`, `B01` geometry-aware)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=0)
    g = _validate_int_strict(n_groups, "n_groups", min_val=1)
    d = _validate_int_strict(head_dim, "head_dim", min_val=1)
    lvls = (
        adaptive_tree_levels_v80(t, window_size=window_size, sink_tokens=sink_tokens, page_size=page_size)
        if n_levels is None
        else _validate_int_strict(n_levels, "n_levels", min_val=0)
    )
    m_slots = adaptive_tree_slots_v80(t, lvls, page_size=page_size)
    # Canonical `d = 64`: `4*d = 256`, `14*d + 5 = 901` -> exact match to Lean `(256*g + 9)*t + (29 + 901*g)*m_slots + 88`!
    return (4 * d * g + 9) * t + (29 + (14 * d + 5) * g) * m_slots + 88


def adaptive_bounded_group_bytes_v80(
    archive_capacity: int = 1024,
    *,
    n_levels: int | None = None,
    page_size: int = 16,
    window_size: int = 32,
    sink_tokens: int = 4,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
) -> int:
    """Exact fixed-capacity `adaptive_bounded` archive bytes for ONE KV group (§2.13: `386,768 B` at cap=1024, `d=64`)."""
    cap = _validate_int_strict(archive_capacity, "archive_capacity", min_val=1)
    lvls = (
        adaptive_tree_levels_v80(cap, window_size=window_size, sink_tokens=sink_tokens, page_size=page_size)
        if n_levels is None
        else _validate_int_strict(n_levels, "n_levels", min_val=0)
    )
    return adaptive_full_bytes_v80(
        cap, 1, n_levels=lvls, page_size=page_size, window_size=window_size, sink_tokens=sink_tokens, head_dim=head_dim
    )


def exact_streaming_cache_ledger_v80(seqlen: int = 8192) -> dict[str, Any]:
    """Exact Qwen2.5-0.5B streaming cache ledger matching Lean `windows`/`cache8`/`cache128` (strict RFC-8259 str keys, `B13`)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=1)
    dense_total = QWEN25_0P5B_NUM_LAYERS * 512 * t
    gy = static_dyadic_group_bytes_v80(t)
    gd_map = {w: design_d_group_bytes_v80(w) for w in (16, 26, 32, 64, 128, 256)}

    def _hybrid(m: int) -> int:
        n_w26 = min(m, 3)
        n_w32 = max(0, m - 3)
        return 2 * (n_w26 * gd_map[26] + n_w32 * gd_map[32] + (QWEN25_0P5B_NUM_LAYERS - m) * gy)

    d18 = _hybrid(18)
    d16 = _hybrid(16)
    d12 = _hybrid(12)
    lvls = adaptive_tree_levels_v80(t, window_size=32, sink_tokens=4, page_size=16)
    ad_1g = adaptive_full_bytes_v80(t, 1, n_levels=lvls)
    ad_2g = adaptive_full_bytes_v80(t, 2, n_levels=lvls)
    # Representative R2 unrestricted adaptive layout: 12 retained adaptive groups + 36 W=64 Design-D groups
    r2_adaptive_full = 12 * ad_1g + 36 * gd_map[64]
    # Bounded cap-1024 high-compression track: 4 bounded adaptive groups + 44 W=64 Design-D groups
    bnd_1g = adaptive_bounded_group_bytes_v80(1024)
    bounded_high_comp = 4 * bnd_1g + 44 * gd_map[64]
    # Equal-byte D18 split: 12 static Dyadic groups + 6 W=26 Design-D + 30 W=32 Design-D
    d18_split_equal = 12 * gy + 6 * gd_map[26] + 30 * gd_map[32]

    return {
        "seqlen": t,
        "dense_bytes": dense_total,
        "static_dyadic_nodes": dyadic_frontier_live_nodes_v80(t),
        "static_dyadic_group_bytes": gy,
        "static_dyadic_layer_bytes": 2 * gy,
        "design_d_group_bytes": {str(w): b for w, b in gd_map.items()},
        "design_d_layer_bytes": {str(w): 2 * b for w, b in gd_map.items()},
        "d18_bytes": d18,
        "d18_ratio": dense_total / float(d18),
        "d16_bytes": d16,
        "d16_ratio": dense_total / float(d16),
        "d12_bytes": d12,
        "d12_ratio": dense_total / float(d12),
        "d18_split_equal_bytes": d18_split_equal,
        "adaptive_levels": lvls,
        "adaptive_slots": adaptive_tree_slots_v80(t, lvls),
        "adaptive_1group_bytes": ad_1g,
        "adaptive_2group_bytes": ad_2g,
        "r2_unrestricted_adaptive_12g_36w64_bytes": r2_adaptive_full,
        "r2_unrestricted_adaptive_ratio": dense_total / float(r2_adaptive_full),
        "bounded_cap1024_1group_bytes": bnd_1g,
        "bounded_4g_44w64_bytes": bounded_high_comp,
        "bounded_4g_44w64_ratio": dense_total / float(bounded_high_comp),
        "high_compression_30x_cap_bytes": dense_total // 30,
    }


def compute_group_storage_bytes_v80(
    op_mode: GroupOperatorModeV80,
    seqlen: int,
    *,
    window_size: int = 32,
    sink_tokens: int = 4,
    page_size: int = 16,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    archive_capacity: int = 1024,
) -> int:
    """Exact geometry-faithful persistent storage bytes for one KV group under `op_mode` (`storage` / `splitCost`, `B01`)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=0)
    d = _validate_int_strict(head_dim, "head_dim", min_val=1)
    if op_mode == "exact":
        return 2 * d * 2 * t
    if op_mode == "static_dyadic":
        return static_dyadic_group_bytes_v80(
            t, window_size=window_size, sink_tokens=sink_tokens, page_size=page_size, head_dim=d
        )
    if op_mode == "adaptive_full":
        return adaptive_full_bytes_v80(
            t, 1, page_size=page_size, window_size=window_size, sink_tokens=sink_tokens, head_dim=d
        )
    if op_mode == "adaptive_bounded":
        return adaptive_bounded_group_bytes_v80(
            archive_capacity, page_size=page_size, window_size=window_size, sink_tokens=sink_tokens, head_dim=d
        )
    if op_mode == "design_d":
        return design_d_group_bytes_v80(window_size, sink_tokens=sink_tokens, head_dim=d)
    raise ValueError(f"Unknown group operator mode: {op_mode!r}")


# ============================================================================
# SECTION 2: Pure-GPU Configuration Dataclasses & Document Run Helpers
# ============================================================================


@dataclass(frozen=True)
class DenseToHybridRecipeConfigV80:
    """Immutable configuration for the Dense-to-Hybrid diagnostic & transpile compiler (§2.1)."""

    deployment_regime: DeploymentRegimeV80 = "static_frontier"
    anatomy_windows: tuple[int, ...] = _DEFAULT_ANATOMY_WINDOWS
    candidate_windows: tuple[int, ...] = _DEFAULT_CANDIDATE_WINDOWS
    candidate_ranks: tuple[int, ...] = (1, 2, 3)
    sink_tokens: int = 4
    page_size: int = 16
    adaptive_window: int = 256
    adaptive_extra_page_budget: int = 8
    bounded_archive_capacity: int = 1024
    query_tile: int = 64
    key_tile: int = 128
    vocab_chunk_size: int = 8192
    wy_chunk_size: int = 16
    key_norm_eps: float = 1e-6
    lambda_min: float = 2.0**-14
    lambda_max: float = math.log(2.0)
    beta_max: float = 1.5
    beta_grid: tuple[float, ...] = _DEFAULT_BETA_GRID
    eta_grid: tuple[float, ...] = _DEFAULT_ETA_GRID
    mu_grid: tuple[float, ...] = _DEFAULT_MU_GRID
    price_kl: float = 1.0
    price_retrieval: float = 4.0
    price_bytes: float = 1e-9
    top_risk_sites: int = 8
    seed: int = 20261219

    def __post_init__(self) -> None:
        if self.deployment_regime not in _VALID_DEPLOYMENT_REGIMES:
            raise ValueError(f"Invalid deployment_regime={self.deployment_regime!r}")
        _validate_int_strict(self.sink_tokens, "sink_tokens", min_val=0, max_val=256)
        _validate_int_strict(self.page_size, "page_size", min_val=2, max_val=1024)
        _validate_int_strict(self.adaptive_window, "adaptive_window", min_val=1, max_val=_MAX_SAFE_INT)
        _validate_int_strict(self.adaptive_extra_page_budget, "adaptive_extra_page_budget", min_val=0, max_val=1024)
        _validate_int_strict(self.bounded_archive_capacity, "bounded_archive_capacity", min_val=64, max_val=_MAX_SAFE_INT)
        _validate_int_strict(self.query_tile, "query_tile", min_val=1, max_val=4096)
        _validate_int_strict(self.key_tile, "key_tile", min_val=1, max_val=4096)
        _validate_int_strict(self.vocab_chunk_size, "vocab_chunk_size", min_val=1, max_val=1_000_000)
        _validate_int_strict(self.wy_chunk_size, "wy_chunk_size", min_val=1, max_val=64)
        _validate_float_strict(self.key_norm_eps, "key_norm_eps", min_val=1e-12, max_val=1e-1)
        _validate_float_strict(self.lambda_min, "lambda_min", min_val=1e-12)
        _validate_float_strict(self.lambda_max, "lambda_max", min_val=self.lambda_min)
        _validate_float_strict(self.beta_max, "beta_max", min_val=0.0, max_val=2.0)
        _validate_float_strict(self.price_kl, "price_kl", min_val=1e-12)
        _validate_float_strict(self.price_retrieval, "price_retrieval", min_val=1e-12)
        _validate_float_strict(self.price_bytes, "price_bytes", min_val=1e-15)
        _validate_int_strict(self.top_risk_sites, "top_risk_sites", min_val=1, max_val=16)
        _validate_seed_strict(self.seed, "seed")
        if not self.anatomy_windows:
            raise ValueError("anatomy_windows must be nonempty")
        for w in self.anatomy_windows:
            _validate_int_strict(w, "anatomy_window", min_val=1, max_val=_MAX_SAFE_INT)
        if not self.candidate_windows:
            raise ValueError("candidate_windows must be nonempty")
        for w in self.candidate_windows:
            _validate_int_strict(w, "candidate_window", min_val=0, max_val=_MAX_SAFE_INT)
        if not self.candidate_ranks:
            raise ValueError("candidate_ranks must be nonempty")
        for p in self.candidate_ranks:
            _validate_int_strict(p, "candidate_rank", min_val=1, max_val=3)

    def config_hash(self) -> str:
        return hashlib.sha256(assert_strict_rfc8259_json_v80(asdict(self)).encode("utf-8")).hexdigest()


def compute_doc_starts_device_v80(
    bsz: int, seqlen: int, device: torch.device, doc_ids: Tensor | None = None
) -> Tensor:
    """Pure-device `O(T)` contiguous document-start indices `seg_start [B, T]` (`#666` pure)."""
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


# ============================================================================
# SECTION 3: Pure-GPU Linear Solvers (ZERO `linalg_*` / ZERO Host Syncs `#666`)
# ============================================================================


def _pure_spd_cholesky_solve_device_f64(
    a_mat: Tensor,  # [..., N, N] SPD in FP64 (or FP32)
    b_rhs: Tensor,  # [..., N, M]
    *,
    min_diag: float = 1e-12,
) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch batched SPD Cholesky solve `A X = B` with ZERO `linalg_*` ops and ZERO host syncs (`#666` pure).

    Computes `L L^T = A` via masked column Cholesky + forward/backward substitution. Returns
    `(X, ok_flag)` where `ok_flag [...]` is `True` iff all pivots stayed strictly positive & finite.
    """
    dev = a_mat.device
    work_dt = torch.float64 if a_mat.dtype == torch.float64 else torch.float32
    a_w = a_mat.to(dtype=work_dt)
    b_w = b_rhs.to(dtype=work_dt)
    lead = a_w.shape[:-2]
    n = int(a_w.size(-1))
    m = int(b_w.size(-1))
    if int(a_w.size(-2)) != n or int(b_w.size(-2)) != n:
        raise ValueError(f"Incompatible shapes for SPD solve: A={tuple(a_w.shape)}, B={tuple(b_w.shape)}")
    if n == 0:
        return torch.zeros((*lead, 0, m), device=dev, dtype=work_dt), torch.ones(lead, device=dev, dtype=torch.bool)

    with _no_autocast_ctx(dev):
        # Symmetrize explicitly
        a_sym = 0.5 * (a_w + a_w.transpose(-1, -2))
        ok = torch.isfinite(a_sym).all(dim=-1).all(dim=-1) & torch.isfinite(b_w).all(dim=-1).all(dim=-1)
        a_safe = torch.where(torch.isfinite(a_sym), a_sym, torch.zeros_like(a_sym))
        b_safe = torch.where(torch.isfinite(b_w), b_w, torch.zeros_like(b_w))

        l_cols: list[Tensor] = []
        l_mat = torch.zeros((*lead, n, n), device=dev, dtype=work_dt)
        for j in range(n):
            if j == 0:
                diag_v = a_safe[..., j, j]
            else:
                prev_row = l_mat[..., j, :j]
                diag_v = a_safe[..., j, j] - (prev_row * prev_row).sum(dim=-1)
            piv_ok = torch.isfinite(diag_v) & (diag_v > min_diag)
            ok = ok & piv_ok
            l_jj = torch.sqrt(torch.where(piv_ok, diag_v, torch.ones_like(diag_v)))
            l_mat[..., j, j] = l_jj
            if j + 1 < n:
                if j == 0:
                    num = a_safe[..., j + 1 :, j]
                else:
                    num = a_safe[..., j + 1 :, j] - torch.einsum("...ik,...k->...i", l_mat[..., j + 1 :, :j], l_mat[..., j, :j])
                l_mat[..., j + 1 :, j] = num / l_jj.unsqueeze(-1)
            l_cols.append(l_jj)

        # Forward substitution: L Y = B
        y_mat = torch.zeros((*lead, n, m), device=dev, dtype=work_dt)
        for i in range(n):
            if i == 0:
                rhs = b_safe[..., i, :]
            else:
                rhs = b_safe[..., i, :] - torch.einsum("...k,...km->...m", l_mat[..., i, :i], y_mat[..., :i, :])
            y_mat[..., i, :] = rhs / l_mat[..., i, i].unsqueeze(-1)

        # Backward substitution: L^T X = Y
        x_mat = torch.zeros((*lead, n, m), device=dev, dtype=work_dt)
        for i in range(n - 1, -1, -1):
            if i == n - 1:
                rhs = y_mat[..., i, :]
            else:
                rhs = y_mat[..., i, :] - torch.einsum("...k,...km->...m", l_mat[..., i + 1 :, i], x_mat[..., i + 1 :, :])
            x_mat[..., i, :] = rhs / l_mat[..., i, i].unsqueeze(-1)

        ok = ok & torch.isfinite(x_mat).all(dim=-1).all(dim=-1)
        x_out = torch.where(ok.unsqueeze(-1).unsqueeze(-1), x_mat, torch.zeros_like(x_mat))
        return x_out, ok


def _pure_spd_cg_solve_device_f64(
    matvec_fn: Callable[[Tensor], Tensor],
    b_rhs: Tensor,  # [..., N, M]
    *,
    diag_precond: Tensor | None = None,  # [..., N, 1] positive diagonal preconditioner
    max_iters: int = 64,
    tol: float = 1e-10,
) -> tuple[Tensor, Tensor]:
    """Pure-GPU batched Preconditioned Conjugate Gradient for SPD systems (ZERO `linalg_*`, ZERO host syncs `#666`).

    Fixed iteration count `max_iters` with device-side zero-step freeze when converged (`r_norm^2 <= tol^2`),
    guaranteeing static shapes and zero GPU->CPU synchronization!
    """
    dev = b_rhs.device
    work_dt = torch.float64 if b_rhs.dtype == torch.float64 else torch.float32
    b_w = b_rhs.to(dtype=work_dt)
    with _no_autocast_ctx(dev):
        fin_b = torch.isfinite(b_w).all(dim=-2, keepdim=True)  # [..., 1, M]
        b_safe = torch.where(torch.isfinite(b_w), b_w, torch.zeros_like(b_w))
        x = torch.zeros_like(b_safe)
        r = b_safe.clone()
        if diag_precond is not None:
            dp = diag_precond.to(device=dev, dtype=work_dt)
            inv_d = torch.where(torch.isfinite(dp) & (dp > 1e-12), 1.0 / dp.clamp_min(1e-12), torch.ones_like(dp))
        else:
            inv_d = torch.ones_like(b_safe[..., :1])
        z = r * inv_d
        p = z.clone()
        rz = (r * z).sum(dim=-2, keepdim=True)  # [..., 1, M]
        b_norm2 = (b_safe * b_safe).sum(dim=-2, keepdim=True).clamp_min(1.0)
        tol2 = (tol * tol) * b_norm2
        ok = fin_b.clone()

        for _ in range(max_iters):
            ap = matvec_fn(p).to(dtype=work_dt)
            ap_fin = torch.isfinite(ap).all(dim=-2, keepdim=True)
            ap_safe = torch.where(torch.isfinite(ap), ap, torch.zeros_like(ap))
            pap = (p * ap_safe).sum(dim=-2, keepdim=True)
            active = ok & ap_fin & (rz > tol2) & (pap > 1e-30)
            alpha = torch.where(active, rz / torch.where(active, pap, torch.ones_like(pap)), torch.zeros_like(rz))
            x = x + alpha * p
            r = r - alpha * ap_safe
            z = r * inv_d
            rz_new = (r * z).sum(dim=-2, keepdim=True)
            beta = torch.where(active & (rz > 1e-30), rz_new / torch.where(active & (rz > 1e-30), rz, torch.ones_like(rz)), torch.zeros_like(rz))
            p = torch.where(active, z + beta * p, torch.zeros_like(p))
            rz = torch.where(active, rz_new, rz)
            ok = ok & ap_fin & torch.isfinite(x).all(dim=-2, keepdim=True)

        x_out = torch.where(ok, x, torch.zeros_like(x))
        return x_out, ok.squeeze(-2)


# ============================================================================
# SECTION 4: Diagnostic Probe 1 — Streaming Pure-GPU Attention Anatomy (§2.3)
# ============================================================================


@dataclass
class AttentionAnatomyReportV80:
    """Per-(layer/group/head) streaming attention anatomy tensors (`[B, H_kv, G_rep, ...]` on device)."""

    windows: tuple[int, ...]
    sink_tokens: int
    local_mass: Tensor          # [H_kv, G_rep, n_win] FP64
    sink_mass: Tensor           # [H_kv, G_rep, n_win] FP64
    remote_mass: Tensor         # [H_kv, G_rep, n_win] FP64
    entropy: Tensor             # [H_kv, G_rep] FP64
    normalized_entropy: Tensor  # [H_kv, G_rep] FP64
    remote_copy_mass: Tensor    # [H_kv, G_rep] FP64
    remote_copy_score: Tensor   # [H_kv, G_rep] FP64
    induction_score: Tensor     # [H_kv, G_rep] FP64
    remote_logit_range: Tensor  # [H_kv, G_rep] FP64
    answer_source_margin: Tensor  # [H_kv, G_rep] FP64
    group_max_remote_copy: Tensor  # [H_kv] FP64 (max over G_rep query heads)
    group_max_remote_mass: Tensor  # [H_kv, n_win] FP64
    layer_max_remote_copy: Tensor  # [] FP64 (max over H_kv groups)


def gpu_attention_anatomy_probe_v80(
    q: Tensor,  # [B, T, H_q, D]
    k: Tensor,  # [B, T, H_kv, D]
    *,
    windows: Sequence[int] = _DEFAULT_ANATOMY_WINDOWS,
    sink_tokens: int = 4,
    doc_ids: Tensor | None = None,
    answer_source_mask: Tensor | None = None,        # [B, T] bool (target answer key positions C_t)
    distractor_mask: Tensor | None = None,           # [B, T] bool (matched distractor key positions)
    induction_mask: Tensor | None = None,            # [B, T] bool (induction source key positions I_t)
    induction_control_mask: Tensor | None = None,    # [B, T] bool (shuffled control I_t^shuffled, §1.4)
    query_mask: Tensor | None = None,                # [B, T] bool (optional query subset e.g. answer queries)
    query_tile: int = 64,
    key_tile: int = 128,
) -> AttentionAnatomyReportV80:
    """Exact streaming tiled attention anatomy probe (§1.4, §2.3: ZERO `[B, H, T, T]` alloc, future-NaN isolated, `#666` pure).

    Computes exact §1.4 definitions on device without ever materializing an `O(T^2)` matrix:
    - `remote_copy_mass = E_t[sum_{j in C_t ∩ R_t} p_{tj}]` (strictly excluding sinks and local window!)
    - `remote_copy_score = E_t[sum_{j in C_t ∩ R_t} p_{tj} - (|C_t ∩ R_t| / |R_t|) * sum_{j in R_t} p_{tj}]`
    - `induction_score = E_t[sum_{j in I_t} p_{tj} - sum_{j in I_t^shuffled} p_{tj}]` (using explicit
      `induction_control_mask` or exact uniform matched-count baseline when omitted)
    - `remote_logit_range` uses the exact same reference remote set `R_t` (`w_ref = win_tup[0]`).
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"Expected 4D [B, T, H, D] q and k, got {tuple(q.shape)}, {tuple(k.shape)}")
    bsz, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv = int(k.size(2))
    if int(k.size(0)) != bsz or int(k.size(1)) != t_len or int(k.size(3)) != d_k or h_q % h_kv != 0:
        raise ValueError("Incompatible q/k geometry for anatomy probe")
    if q.device != k.device:
        raise ValueError(f"Device mismatch q={q.device} vs k={k.device}")
    win_tup = tuple(_validate_int_strict(w, "window", min_val=1) for w in windows)
    s_tok = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    # B16: unconditionally enforce strict `< T` tile widths (when T > 1) so `[B, H, T, T]` is NEVER materialized!
    q_chk_raw = _validate_int_strict(query_tile, "query_tile", min_val=1)
    k_chk_raw = _validate_int_strict(key_tile, "key_tile", min_val=1)
    q_chk = min(q_chk_raw, max(1, t_len - 1)) if t_len > 1 else 1
    k_chk = min(k_chk_raw, max(1, t_len - 1)) if t_len > 1 else 1
    n_win = len(win_tup)
    g_rep = h_q // h_kv
    dev = q.device
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))

    with _no_autocast_ctx(dev):
        seg_start = compute_doc_starts_device_v80(bsz, t_len, dev, doc_ids)
        q_w = q.transpose(1, 2).contiguous().to(dtype=torch.float64).view(bsz, h_kv, g_rep, t_len, d_k)
        k_w = k.transpose(1, 2).contiguous().to(dtype=torch.float64)
        # Sanitize nonfinite keys/queries before tile matmul so future-NaN values NEVER leak into causal positions!
        q_fin = torch.isfinite(q_w).all(dim=-1)  # [B, H_kv, G, T]
        k_fin = torch.isfinite(k_w).all(dim=-1)  # [B, H_kv, T]
        q_safe = torch.where(torch.isfinite(q_w), q_w, torch.zeros_like(q_w))
        k_safe = torch.where(torch.isfinite(k_w), k_w, torch.zeros_like(k_w))

        if answer_source_mask is not None:
            if tuple(answer_source_mask.shape) != (bsz, t_len) or answer_source_mask.device != dev:
                raise ValueError("answer_source_mask shape/device mismatch")
            ans_m = answer_source_mask.to(dtype=torch.bool)
        else:
            ans_m = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
        if distractor_mask is not None:
            if tuple(distractor_mask.shape) != (bsz, t_len) or distractor_mask.device != dev:
                raise ValueError("distractor_mask shape/device mismatch")
            dist_m = distractor_mask.to(dtype=torch.bool)
        else:
            dist_m = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
        if induction_mask is not None:
            if tuple(induction_mask.shape) != (bsz, t_len) or induction_mask.device != dev:
                raise ValueError("induction_mask shape/device mismatch")
            ind_m = induction_mask.to(dtype=torch.bool)
        else:
            ind_m = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
        has_ind_ctrl = induction_control_mask is not None
        if induction_control_mask is not None:
            if tuple(induction_control_mask.shape) != (bsz, t_len) or induction_control_mask.device != dev:
                raise ValueError("induction_control_mask shape/device mismatch")
            ind_ctrl_m = induction_control_mask.to(dtype=torch.bool)
        else:
            ind_ctrl_m = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
        if query_mask is not None:
            if tuple(query_mask.shape) != (bsz, t_len) or query_mask.device != dev:
                raise ValueError("query_mask shape/device mismatch")
            q_sel_all = query_mask.to(dtype=torch.bool)
        else:
            q_sel_all = torch.ones((bsz, t_len), device=dev, dtype=torch.bool)

        # Accumulators over selected queries `[H_kv, G_rep, ...]`
        acc_local = torch.zeros((h_kv, g_rep, n_win), device=dev, dtype=torch.float64)
        acc_sink = torch.zeros((h_kv, g_rep, n_win), device=dev, dtype=torch.float64)
        acc_remote = torch.zeros((h_kv, g_rep, n_win), device=dev, dtype=torch.float64)
        acc_ent = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_nent = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_rcopy_m = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_rcopy_s = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_ind = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_rrange = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_margin = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_qcnt = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_mcnt = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)

        # B03: Unified reference remote window `ref_w = win_tup[0]` across ALL remote copy/range metrics!
        ref_w = win_tup[0]

        for q0 in range(0, t_len, q_chk):
            q1 = min(t_len, q0 + q_chk)
            ql = q1 - q0
            q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).view(1, 1, 1, ql, 1)
            ss_q = seg_start[:, q0:q1].view(bsz, 1, 1, ql, 1)
            q_sub = q_safe[:, :, :, q0:q1, :]
            q_ok = q_fin[:, :, :, q0:q1] & q_sel_all[:, q0:q1].view(bsz, 1, 1, ql)

            m_cur = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=torch.float64)
            z_cur = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=torch.float64)
            j_cur = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=torch.float64)
            m_loc = [torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64) for _ in range(n_win)]
            m_snk = [torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64) for _ in range(n_win)]
            m_rem = [torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64) for _ in range(n_win)]
            m_rcopy = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            m_rem_ref = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            cnt_ans_rem = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            cnt_rem_ref = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            m_ind = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            m_ind_ctrl = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            cnt_ind = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            rem_smax = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=torch.float64)
            rem_smin = torch.full((bsz, h_kv, g_rep, ql), float("inf"), device=dev, dtype=torch.float64)
            ans_smax = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=torch.float64)
            dist_smax = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=torch.float64)
            vis_cnt = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)

            for k0 in range(0, q1, k_chk):
                k1 = min(q1, k0 + k_chk)
                kl = k1 - k0
                k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64).view(1, 1, 1, 1, kl)
                k_sub = k_safe[:, :, k0:k1, :].unsqueeze(2)  # [B, H_kv, 1, K, D]
                kf_sub = k_fin[:, :, k0:k1].view(bsz, h_kv, 1, 1, kl)
                valid = (k_pos >= ss_q) & (k_pos <= q_pos) & kf_sub  # [B, H_kv, 1, Q, K]
                valid_g = valid.expand(bsz, h_kv, g_rep, ql, kl)

                scores = torch.einsum("bhgqd,bhgkd->bhgqk", q_sub, k_sub.expand(-1, -1, g_rep, -1, -1)) * inv_sqrt_d
                s_valid = valid_g & torch.isfinite(scores)
                s_neg = torch.where(s_valid, scores, torch.full_like(scores, float("-inf")))
                has_any = s_valid.any(dim=-1, keepdim=True)
                m_blk = s_neg.amax(dim=-1, keepdim=True)
                has_cur = z_cur > 0.0
                m_new = torch.where(has_cur & has_any, torch.maximum(m_cur, m_blk), torch.where(has_any, m_blk, m_cur))
                m_new_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
                a_scale = torch.where(has_cur, torch.exp(m_cur - m_new_safe), torch.zeros_like(m_cur))
                w_blk = torch.where(s_valid, torch.exp(s_neg - m_new_safe), torch.zeros_like(scores))
                s_zero = torch.where(s_valid, scores, torch.zeros_like(scores))

                z_cur = a_scale * z_cur + w_blk.sum(dim=-1, keepdim=True)
                j_cur = a_scale * j_cur + (w_blk * s_zero).sum(dim=-1, keepdim=True)
                m_cur = m_new_safe
                a_sq = a_scale.squeeze(-1)

                lag = q_pos - k_pos
                is_sink_raw = (k_pos >= ss_q) & (k_pos < (ss_q + s_tok)) & (k_pos <= q_pos)
                for wi, w_val in enumerate(win_tup):
                    is_loc = s_valid & (lag < w_val)
                    is_snk = s_valid & (~is_loc) & is_sink_raw
                    is_rem = s_valid & (~is_loc) & (~is_snk)
                    m_loc[wi] = a_sq * m_loc[wi] + torch.where(is_loc, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)
                    m_snk[wi] = a_sq * m_snk[wi] + torch.where(is_snk, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)
                    m_rem[wi] = a_sq * m_rem[wi] + torch.where(is_rem, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)

                # B03: Strict remote set R_t = causal & (lag >= ref_w) & (~is_sink_raw) — excludes sinks AND local!
                is_rem_ref = s_valid & (lag >= ref_w) & (~is_sink_raw)
                ans_k = ans_m[:, k0:k1].view(bsz, 1, 1, 1, kl)
                dist_k = dist_m[:, k0:k1].view(bsz, 1, 1, 1, kl)
                ind_k = ind_m[:, k0:k1].view(bsz, 1, 1, 1, kl)
                ind_ctrl_k = ind_ctrl_m[:, k0:k1].view(bsz, 1, 1, 1, kl)
                is_ans_rem = is_rem_ref & ans_k
                is_ind_v = s_valid & ind_k
                is_ind_cv = s_valid & ind_ctrl_k

                m_rcopy = a_sq * m_rcopy + torch.where(is_ans_rem, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)
                m_rem_ref = a_sq * m_rem_ref + torch.where(is_rem_ref, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)
                cnt_ans_rem = cnt_ans_rem + is_ans_rem.to(dtype=torch.float64).sum(dim=-1)
                cnt_rem_ref = cnt_rem_ref + is_rem_ref.to(dtype=torch.float64).sum(dim=-1)
                m_ind = a_sq * m_ind + torch.where(is_ind_v, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)
                m_ind_ctrl = a_sq * m_ind_ctrl + torch.where(is_ind_cv, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)
                cnt_ind = cnt_ind + is_ind_v.to(dtype=torch.float64).sum(dim=-1)

                rem_smax = torch.maximum(rem_smax, torch.where(is_rem_ref, scores, torch.full_like(scores, float("-inf"))).amax(dim=-1))
                rem_smin = torch.minimum(rem_smin, torch.where(is_rem_ref, scores, torch.full_like(scores, float("inf"))).amin(dim=-1))
                ans_smax = torch.maximum(ans_smax, torch.where(s_valid & ans_k, scores, torch.full_like(scores, float("-inf"))).amax(dim=-1))
                dist_smax = torch.maximum(dist_smax, torch.where(s_valid & dist_k, scores, torch.full_like(scores, float("-inf"))).amax(dim=-1))
                vis_cnt = vis_cnt + s_valid.to(dtype=torch.float64).sum(dim=-1)

            z_sq = z_cur.squeeze(-1)
            j_sq = j_cur.squeeze(-1)
            m_sq = m_cur.squeeze(-1)
            row_ok = q_ok & (z_sq > 0.0) & torch.isfinite(z_sq)
            z_safe = torch.where(row_ok, z_sq, torch.ones_like(z_sq))
            rf = row_ok.to(dtype=torch.float64)

            ent_q = torch.where(row_ok, (m_sq + torch.log(z_safe) - j_sq / z_safe).clamp_min(0.0), torch.zeros_like(z_sq))
            log_v = torch.log(vis_cnt.clamp_min(2.0))
            nent_q = torch.where(row_ok & (vis_cnt > 1.0), ent_q / log_v, torch.zeros_like(ent_q))
            rcopy_q = torch.where(row_ok, m_rcopy / z_safe, torch.zeros_like(z_sq))
            # Exact §1.4 remote_copy_score = sum_{C_t ∩ R_t} p - (|C_t ∩ R_t| / |R_t|) * sum_{R_t} p
            bg_copy_q = torch.where(
                row_ok & (cnt_rem_ref > 0.0),
                (cnt_ans_rem / cnt_rem_ref.clamp_min(1.0)) * (m_rem_ref / z_safe),
                torch.zeros_like(z_sq),
            )
            rcopy_score_q = torch.where(row_ok, rcopy_q - bg_copy_q, torch.zeros_like(z_sq))
            # Exact §1.4 induction_score = sum_{I_t} p - sum_{I_t^shuffled} p (or uniform matched-count control if omitted)
            if has_ind_ctrl:
                ind_q = torch.where(row_ok, (m_ind - m_ind_ctrl) / z_safe, torch.zeros_like(z_sq))
            else:
                ind_q = torch.where(
                    row_ok & (vis_cnt > 0.0),
                    (m_ind / z_safe) - (cnt_ind / vis_cnt.clamp_min(1.0)),
                    torch.zeros_like(z_sq),
                )
            has_rem_r = row_ok & torch.isfinite(rem_smax) & torch.isfinite(rem_smin)
            rrange_q = torch.where(has_rem_r, (rem_smax - rem_smin).clamp_min(0.0), torch.zeros_like(z_sq))

            has_m = row_ok & torch.isfinite(ans_smax) & torch.isfinite(dist_smax)
            margin_q = torch.where(has_m, ans_smax - dist_smax, torch.zeros_like(z_sq))

            for wi in range(n_win):
                acc_local[:, :, wi] += torch.where(row_ok, m_loc[wi] / z_safe, torch.zeros_like(z_sq)).sum(dim=(0, 3))
                acc_sink[:, :, wi] += torch.where(row_ok, m_snk[wi] / z_safe, torch.zeros_like(z_sq)).sum(dim=(0, 3))
                acc_remote[:, :, wi] += torch.where(row_ok, m_rem[wi] / z_safe, torch.zeros_like(z_sq)).sum(dim=(0, 3))

            acc_ent += ent_q.sum(dim=(0, 3))
            acc_nent += nent_q.sum(dim=(0, 3))
            acc_rcopy_m += rcopy_q.sum(dim=(0, 3))
            acc_rcopy_s += rcopy_score_q.sum(dim=(0, 3))
            acc_ind += ind_q.sum(dim=(0, 3))
            acc_rrange += rrange_q.sum(dim=(0, 3))
            acc_margin += margin_q.sum(dim=(0, 3))
            acc_qcnt += rf.sum(dim=(0, 3))
            acc_mcnt += has_m.to(dtype=torch.float64).sum(dim=(0, 3))

        q_den = acc_qcnt.clamp_min(1.0)
        m_den = acc_mcnt.clamp_min(1.0)
        loc_out = acc_local / q_den.unsqueeze(-1)
        snk_out = acc_sink / q_den.unsqueeze(-1)
        rem_out = acc_remote / q_den.unsqueeze(-1)
        ent_out = acc_ent / q_den
        nent_out = acc_nent / q_den
        rcm_out = acc_rcopy_m / q_den
        rcs_out = acc_rcopy_s / q_den
        ind_out = acc_ind / q_den
        rrg_out = acc_rrange / q_den
        mrg_out = acc_margin / m_den
        grp_rc = rcs_out.amax(dim=1)
        grp_rm = rem_out.amax(dim=1)
        lyr_rc = grp_rc.amax()

        return AttentionAnatomyReportV80(
            windows=win_tup,
            sink_tokens=s_tok,
            local_mass=loc_out,
            sink_mass=snk_out,
            remote_mass=rem_out,
            entropy=ent_out,
            normalized_entropy=nent_out,
            remote_copy_mass=rcm_out,
            remote_copy_score=rcs_out,
            induction_score=ind_out,
            remote_logit_range=rrg_out,
            answer_source_margin=mrg_out,
            group_max_remote_copy=grp_rc,
            group_max_remote_mass=grp_rm,
            layer_max_remote_copy=lyr_rc,
        )


# ============================================================================
# SECTION 5: Exact Rank-P WY-Fused Design-D, Bounded Archive & Intra-Layer Split
# ============================================================================


def _fixed_rank_direction_transform(k: Tensor, p_idx: int) -> Tensor:
    """Parity-preserving zero-parameter orthogonal direction transform `R_p(k)` for rank-`P` Design-D (§2.6).

    - `p_idx == 0`: identity `R_0 = I`.
    - `p_idx == 1`: fixed signed adjacent-pair permutation `R_1` (`[-k_1, k_0, -k_3, k_2, ...]`).
    - `p_idx == 2`: fixed orthogonal 45-degree split-half rotary-pair mixing transform `R_2`.
    """
    if p_idx == 0:
        return k
    d = int(k.size(-1))
    if p_idx == 1:
        if d < 2:
            return -k
        even_d = (d // 2) * 2
        kp = k[..., :even_d].reshape(*k.shape[:-1], even_d // 2, 2)
        rot = torch.stack((-kp[..., 1], kp[..., 0]), dim=-1).reshape(*k.shape[:-1], even_d)
        if even_d < d:
            return torch.cat((rot, -k[..., even_d:]), dim=-1)
        return rot
    if p_idx == 2:
        if d < 2:
            return k
        half = d // 2
        inv_s2 = 1.0 / math.sqrt(2.0)
        a = k[..., :half]
        b = k[..., half : 2 * half]
        m0 = (a + b) * inv_s2
        m1 = (-a + b) * inv_s2
        if 2 * half < d:
            return torch.cat((m0, m1, k[..., 2 * half :]), dim=-1)
        return torch.cat((m0, m1), dim=-1)
    raise ValueError(f"Unsupported rank transform index p_idx={p_idx}; expected 0, 1, or 2")


def wy_fused_physical_delta_step_v80(
    state_x: Tensor,   # [..., M_val, D] incoming decayed state X
    k_sub: Tensor,     # [..., P, D] subwrite keys (P in {1, 2, 3})
    v_sub: Tensor,     # [..., P, M_val] subwrite target values
    beta_sub: Tensor,  # [..., P] subwrite step sizes (beta=0 -> exact identity!)
) -> Tensor:
    """Exact closed-form register-level Rank-`P` (`P in {1,2,3}`) WY-fused delta update (§1.10, `Fusion`, `#666` pure).

    Computes `S_P = X + sum_{p=0}^{P-1} w_p k_p^T` solving `(I + G) W = U` in closed form with
    ZERO `linalg_*` calls, matching sequential `S_i = S_{i-1} + beta_i (v_i - S_{i-1} k_i) k_i^T`
    algebraically identically! Setting `beta_p = 0` produces an exact identity write (`Theorem 8`).
    """
    p_rank = int(k_sub.size(-2))
    if p_rank not in (1, 2, 3):
        raise ValueError(f"wy_fused_physical_delta_step_v80 supports P in (1, 2, 3), got P={p_rank}")
    with _no_autocast_ctx(state_x.device):
        work_dt = torch.float64 if state_x.dtype == torch.float64 else torch.float32
        x_w = state_x.to(dtype=work_dt)
        k_w = k_sub.to(dtype=work_dt)
        v_w = v_sub.to(dtype=work_dt)
        b_w = beta_sub.to(dtype=work_dt)

        k0 = k_w[..., 0, :]
        b0 = b_w[..., 0:1]
        u0 = b0 * (v_w[..., 0, :] - torch.einsum("...md,...d->...m", x_w, k0))
        w0 = u0
        if p_rank == 1:
            return (x_w + torch.einsum("...m,...d->...md", w0, k0)).to(dtype=state_x.dtype)

        k1 = k_w[..., 1, :]
        b1 = b_w[..., 1:2]
        u1 = b1 * (v_w[..., 1, :] - torch.einsum("...md,...d->...m", x_w, k1))
        g10 = b1 * (k1 * k0).sum(dim=-1, keepdim=True)
        w1 = u1 - g10 * u0
        if p_rank == 2:
            out = x_w + torch.einsum("...m,...d->...md", w0, k0) + torch.einsum("...m,...d->...md", w1, k1)
            return out.to(dtype=state_x.dtype)

        k2 = k_w[..., 2, :]
        b2 = b_w[..., 2:3]
        u2 = b2 * (v_w[..., 2, :] - torch.einsum("...md,...d->...m", x_w, k2))
        g20 = b2 * (k2 * k0).sum(dim=-1, keepdim=True)
        g21 = b2 * (k2 * k1).sum(dim=-1, keepdim=True)
        w2 = u2 - g20 * u0 - g21 * w1
        out = (
            x_w
            + torch.einsum("...m,...d->...md", w0, k0)
            + torch.einsum("...m,...d->...md", w1, k1)
            + torch.einsum("...m,...d->...md", w2, k2)
        )
        return out.to(dtype=state_x.dtype)


@dataclass
class DesignDRankPParamsV80:
    """Calibrated per-KV-group / per-query-head parameters for Rank-`P` Design-D (§0.3, §2.6)."""

    window_size: int          # W >= 0 (W=0 is explicit pure-recurrent ablation `pure_delta`!)
    sink_tokens: int          # S >= 0
    write_rank: int           # P in {1, 2, 3}
    decay_lambda: Tensor      # [H_kv] FP32/FP64 (> 0)
    beta0: Tensor             # [H_kv] FP32/FP64 (incumbent Design-D rank-1 beta)
    gamma_extra: Tensor       # [H_kv, 2] FP32/FP64 (identity-paddable physical corrections p=1,2; 0 -> exact rank-1!)
    target_scale_extra: Tensor  # [H_kv, 2] FP32/FP64 (default 1.0)
    s_y: Tensor               # [H_kv, G_rep] output slope in [0, 2]
    s_z: Tensor               # [H_kv, G_rep] partition slope in [0, 2]
    b_z: Tensor               # [H_kv, G_rep] partition bias in [-8, 8]
    key_norm_eps: float = 1e-6


def make_default_design_d_params_v80(
    h_kv: int,
    g_rep: int,
    *,
    window_size: int = 32,
    sink_tokens: int = 4,
    write_rank: int = 1,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    key_norm_eps: float = 1e-6,
) -> DesignDRankPParamsV80:
    """Construct canonical identity-padded Design-D parameters on `device` (ZERO CPU tensors `#666`)."""
    _validate_int_strict(window_size, "window_size", min_val=0)
    _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    _validate_int_strict(write_rank, "write_rank", min_val=1, max_val=3)
    work_dt = torch.float64 if dtype == torch.float64 else torch.float32
    lam_init = math.sqrt((2.0**-14) * math.log(2.0))
    return DesignDRankPParamsV80(
        window_size=window_size,
        sink_tokens=sink_tokens,
        write_rank=write_rank,
        decay_lambda=torch.full((h_kv,), lam_init, device=device, dtype=work_dt),
        beta0=torch.zeros((h_kv,), device=device, dtype=work_dt),
        gamma_extra=torch.zeros((h_kv, 2), device=device, dtype=work_dt),
        target_scale_extra=torch.ones((h_kv, 2), device=device, dtype=work_dt),
        s_y=torch.ones((h_kv, g_rep), device=device, dtype=work_dt),
        s_z=torch.ones((h_kv, g_rep), device=device, dtype=work_dt),
        b_z=torch.zeros((h_kv, g_rep), device=device, dtype=work_dt),
        key_norm_eps=key_norm_eps,
    )


def design_d_rank_p_attention_v80(
    q: Tensor,  # [B, T, H_q, D]
    k: Tensor,  # [B, T, H_kv, D]
    v: Tensor,  # [B, T, H_kv, D]
    params: DesignDRankPParamsV80,
    *,
    doc_ids: Tensor | None = None,
    key_valid_mask: Tensor | None = None,  # [B, T] optional bool valid-key mask
    init_state_b: Tensor | None = None,  # [B, H_kv, D+1, D] optional arbitrary incoming state
    init_state_u: Tensor | None = None,  # [B, H_kv, D+1]
    init_state_j: Tensor | None = None,  # [B, H_kv, D+1]
    query_tile: int = 64,
    key_tile: int = 128,
) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor]]:
    """Exact pure-GPU Rank-`P` (`P in {1,2,3}`) WY-fused Design-D attention (§0.3, §1.10, §2.6, `#666` pure).

    - Preserves incumbent rank-1 Design-D bit-for-bit when `gamma_extra == 0` (`Theorem 8`).
    - Supports explicit empty-local `W=0` pure-recurrent ablation (`pure_delta`) without passing invalid `W=0`
      into legacy code (§2.4).
    - Isolates document boundaries (`doc_ids`) and nonfinite future keys cleanly on device.
    - Returns `(output [B, T, H_q, D], final_state (B_state, U_state, J_state))`.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected 4D [B, T, H, D] q, k, v tensors")
    bsz, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv, d_v = int(k.size(2)), int(v.size(3))
    if int(k.size(0)) != bsz or int(k.size(1)) != t_len or int(v.size(0)) != bsz or int(v.size(1)) != t_len:
        raise ValueError("Shape mismatch across q, k, v")
    if int(k.size(3)) != d_k or int(v.size(2)) != h_kv or d_v != d_k or h_q % h_kv != 0:
        raise ValueError("Head geometry mismatch for Design-D attention (requires d_v == d_k and H_q % H_kv == 0)")
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    g_rep = h_q // h_kv
    w_sz = _validate_int_strict(params.window_size, "window_size", min_val=0)
    s_tok = _validate_int_strict(params.sink_tokens, "sink_tokens", min_val=0)
    p_rank = _validate_int_strict(params.write_rank, "write_rank", min_val=1, max_val=3)
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))

    if t_len == 0:
        b0 = torch.zeros((bsz, h_kv, d_k + 1, d_k), device=dev, dtype=work_dt) if init_state_b is None else init_state_b.to(dtype=work_dt)
        u0 = torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=work_dt) if init_state_u is None else init_state_u.to(dtype=work_dt)
        j0 = torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=work_dt) if init_state_j is None else init_state_j.to(dtype=work_dt)
        return torch.empty((bsz, 0, h_q, d_k), device=dev, dtype=orig_dt), (b0, u0, j0)

    with _no_autocast_ctx(dev):
        seg_start = compute_doc_starts_device_v80(bsz, t_len, dev, doc_ids)
        q_w = q.transpose(1, 2).contiguous().to(dtype=work_dt).view(bsz, h_kv, g_rep, t_len, d_k)
        k_w = k.transpose(1, 2).contiguous().to(dtype=work_dt)  # [B, H_kv, T, D]
        v_w = v.transpose(1, 2).contiguous().to(dtype=work_dt)  # [B, H_kv, T, D]

        lam = params.decay_lambda.to(device=dev, dtype=work_dt).view(1, h_kv)
        alpha = torch.exp(-lam)  # [1, H_kv]
        beta0 = params.beta0.to(device=dev, dtype=work_dt).view(1, h_kv)
        gamma_ex = params.gamma_extra.to(device=dev, dtype=work_dt).view(1, h_kv, 2)
        tscale_ex = params.target_scale_extra.to(device=dev, dtype=work_dt).view(1, h_kv, 2)
        s_y = params.s_y.to(device=dev, dtype=work_dt).view(1, h_kv, g_rep, 1, 1)
        s_z = params.s_z.to(device=dev, dtype=work_dt).view(1, h_kv, g_rep, 1)
        b_z = params.b_z.to(device=dev, dtype=work_dt).view(1, h_kv, g_rep, 1)

        # Pre-sanitize nonfinite/padded keys & values so future NaNs NEVER leak into earlier causal steps!
        q_safe = torch.where(torch.isfinite(q_w), q_w, torch.zeros_like(q_w))
        k_fin = torch.isfinite(k_w).all(dim=-1) & torch.isfinite(v_w).all(dim=-1)
        if key_valid_mask is not None:
            if tuple(key_valid_mask.shape) != (bsz, t_len) or key_valid_mask.device != dev:
                raise ValueError(f"key_valid_mask shape/device mismatch: {tuple(key_valid_mask.shape)} vs ({bsz}, {t_len})")
            k_fin = k_fin & key_valid_mask.to(dtype=torch.bool).unsqueeze(1)
        k_safe = torch.where(k_fin.unsqueeze(-1), k_w, torch.zeros_like(k_w))
        v_safe = torch.where(k_fin.unsqueeze(-1), v_w, torch.zeros_like(v_w))

        # ---- Branch 1: Exact local window + disjoint sinks (tiled O(T*(W+S)), 0 [B,H,T,T] alloc `B16`!) ----
        q_tile_eff = min(_validate_int_strict(query_tile, "query_tile", min_val=1), max(1, t_len - 1)) if t_len > 1 else 1
        has_exact_branch = (w_sz > 0) or (s_tok > 0)
        y_exact = torch.zeros((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=work_dt)
        log_ze = torch.full((bsz, h_kv, g_rep, t_len), float("-inf"), device=dev, dtype=work_dt)
        has_ze = torch.zeros((bsz, h_kv, g_rep, t_len), device=dev, dtype=torch.bool)

        if has_exact_branch:
            for q0 in range(0, t_len, q_tile_eff):
                q1 = min(t_len, q0 + q_tile_eff)
                ql = q1 - q0
                q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).view(1, 1, 1, ql, 1)
                ss_q = seg_start[:, q0:q1].view(bsz, 1, 1, ql, 1)
                q_sub = q_safe[:, :, :, q0:q1, :]

                m_c = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=work_dt)
                z_c = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=work_dt)
                o_c = torch.zeros((bsz, h_kv, g_rep, ql, d_k), device=dev, dtype=work_dt)

                # Local window positions [t - W + 1 .. t]
                if w_sz > 0:
                    w_ar = torch.arange(w_sz, device=dev, dtype=torch.int64).view(1, 1, 1, 1, w_sz)
                    loc_pos = q_pos - (w_sz - 1) + w_ar  # [1, 1, 1, ql, W]
                    loc_vis = (loc_pos >= ss_q) & (loc_pos <= q_pos)  # [B, 1, 1, ql, W]
                    loc_safe = loc_pos.clamp(min=0, max=t_len - 1).expand(bsz, 1, 1, ql, w_sz)
                    l_flat = loc_safe.reshape(bsz, 1, ql * w_sz, 1)
                    kl = k_safe.gather(2, l_flat.expand(bsz, h_kv, ql * w_sz, d_k)).view(bsz, h_kv, 1, ql, w_sz, d_k)
                    vl = v_safe.gather(2, l_flat.expand(bsz, h_kv, ql * w_sz, d_k)).view(bsz, h_kv, 1, ql, w_sz, d_k)
                    kf_l = k_fin.gather(2, loc_safe.reshape(bsz, 1, ql * w_sz).expand(bsz, h_kv, ql * w_sz)).view(bsz, h_kv, 1, ql, w_sz)
                    lv_g = (loc_vis & kf_l).expand(bsz, h_kv, g_rep, ql, w_sz)
                    sc_l = torch.einsum("bhgqd,bhgqwd->bhgqw", q_sub, kl.expand(-1, -1, g_rep, -1, -1, -1)) * inv_sqrt_d
                    sc_l_ok = lv_g & torch.isfinite(sc_l)
                    sc_l_neg = torch.where(sc_l_ok, sc_l, torch.full_like(sc_l, float("-inf")))
                    ha = sc_l_ok.any(dim=-1, keepdim=True)
                    mb = sc_l_neg.amax(dim=-1, keepdim=True)
                    mb_s = torch.where(ha & torch.isfinite(mb), mb, torch.zeros_like(mb))
                    wl = torch.where(sc_l_ok, torch.exp(sc_l_neg - mb_s), torch.zeros_like(sc_l))
                    m_c = torch.where(ha, mb_s, m_c)
                    z_c = torch.where(ha, wl.sum(dim=-1, keepdim=True), z_c)
                    o_c = torch.where(ha, torch.einsum("bhgqw,bhgqwd->bhgqd", wl, vl.expand(-1, -1, g_rep, -1, -1, -1)), o_c)

                # Disjoint sinks [ss_q .. ss_q + S - 1] excluding local window
                if s_tok > 0:
                    s_ar = torch.arange(s_tok, device=dev, dtype=torch.int64).view(1, 1, 1, 1, s_tok)
                    snk_pos = ss_q + s_ar  # [B, 1, 1, ql, S]
                    snk_vis = (snk_pos <= q_pos) & ((q_pos - snk_pos) >= w_sz)
                    snk_safe = snk_pos.clamp(min=0, max=t_len - 1)
                    s_flat = snk_safe.reshape(bsz, 1, ql * s_tok, 1)
                    ks = k_safe.gather(2, s_flat.expand(bsz, h_kv, ql * s_tok, d_k)).view(bsz, h_kv, 1, ql, s_tok, d_k)
                    vs = v_safe.gather(2, s_flat.expand(bsz, h_kv, ql * s_tok, d_k)).view(bsz, h_kv, 1, ql, s_tok, d_k)
                    kf_s = k_fin.gather(2, snk_safe.reshape(bsz, 1, ql * s_tok).expand(bsz, h_kv, ql * s_tok)).view(bsz, h_kv, 1, ql, s_tok)
                    sv_g = (snk_vis & kf_s).expand(bsz, h_kv, g_rep, ql, s_tok)
                    sc_s = torch.einsum("bhgqd,bhgqsd->bhgqs", q_sub, ks.expand(-1, -1, g_rep, -1, -1, -1)) * inv_sqrt_d
                    sc_s_ok = sv_g & torch.isfinite(sc_s)
                    sc_s_neg = torch.where(sc_s_ok, sc_s, torch.full_like(sc_s, float("-inf")))
                    ha_s = sc_s_ok.any(dim=-1, keepdim=True)
                    mb_s = sc_s_neg.amax(dim=-1, keepdim=True)
                    has_cur = z_c > 0.0
                    m_new = torch.where(has_cur & ha_s, torch.maximum(m_c, mb_s), torch.where(ha_s, mb_s, m_c))
                    m_new_s = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
                    ac = torch.where(has_cur, torch.exp(m_c - m_new_s), torch.zeros_like(m_c))
                    ws = torch.where(sc_s_ok, torch.exp(sc_s_neg - m_new_s), torch.zeros_like(sc_s))
                    z_c = ac * z_c + ws.sum(dim=-1, keepdim=True)
                    o_c = ac * o_c + torch.einsum("bhgqs,bhgqsd->bhgqd", ws, vs.expand(-1, -1, g_rep, -1, -1, -1))
                    m_c = m_new_s

                z_sq = z_c.squeeze(-1)
                hz = z_sq > 0.0
                y_exact[:, :, :, q0:q1, :] = torch.where(
                    hz.unsqueeze(-1), o_c / z_c.clamp_min(1e-38), torch.zeros_like(o_c)
                )
                log_ze[:, :, :, q0:q1] = torch.where(hz, m_c.squeeze(-1) + torch.log(z_sq.clamp_min(1e-38)), torch.full_like(z_sq, float("-inf")))
                has_ze[:, :, :, q0:q1] = hz

        # ---- Branch 2: Exact Rank-P WY-Fused Design-D Recurrent State ----
        b_st = (
            torch.zeros((bsz, h_kv, d_k + 1, d_k), device=dev, dtype=work_dt)
            if init_state_b is None
            else init_state_b.to(device=dev, dtype=work_dt).clone()
        )
        u_st = (
            torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=work_dt)
            if init_state_u is None
            else init_state_u.to(device=dev, dtype=work_dt).clone()
        )
        j_st = (
            torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=work_dt)
            if init_state_j is None
            else init_state_j.to(device=dev, dtype=work_dt).clone()
        )

        # Precompute document-start reset mask `[B, T]` (reset state at new doc start t > 0)
        is_new_doc = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
        if doc_ids is not None and t_len > 1:
            is_new_doc[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]

        ones_col = torch.ones((bsz, h_kv, 1), device=dev, dtype=work_dt)
        r_hat_all = torch.zeros((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=work_dt)
        l_rem_all = torch.full((bsz, h_kv, g_rep, t_len), float("-inf"), device=dev, dtype=work_dt)
        has_rem_all = torch.zeros((bsz, h_kv, 1, t_len), device=dev, dtype=torch.bool)

        a_b = alpha.unsqueeze(-1).unsqueeze(-1)  # [1, H_kv, 1, 1]
        a_u = alpha.unsqueeze(-1)                # [1, H_kv, 1]
        b0_u = beta0.unsqueeze(-1)               # [1, H_kv, 1]
        lam_u = lam.unsqueeze(-1).unsqueeze(-1)  # [1, H_kv, 1, 1]

        for t in range(t_len):
            # Document-boundary state reset (`is_new_doc[:, t]`)
            rst = is_new_doc[:, t].view(bsz, 1, 1)
            rst_b = rst.unsqueeze(-1)
            b_st = torch.where(rst_b, torch.zeros_like(b_st), b_st)
            u_st = torch.where(rst, torch.zeros_like(u_st), u_st)
            j_st = torch.where(rst, torch.zeros_like(j_st), j_st)

            # Evict token `j_ev = t - W` into remote state iff `j_ev >= seg_start[b, t] + S` and valid/finite!
            j_ev = t - w_sz
            if j_ev >= 0:
                do_ev = (j_ev >= (seg_start[:, t] + s_tok)).view(bsz, 1) & k_fin[:, :, j_ev]  # [B, H_kv] bool
                do_u = do_ev.unsqueeze(-1)
                do_b = do_u.unsqueeze(-1)

                kj = k_safe[:, :, j_ev, :]  # [B, H_kv, D]
                vj = v_safe[:, :, j_ev, :]  # [B, H_kv, D]
                vbar = torch.cat((vj, ones_col), dim=-1)  # [B, H_kv, D+1]
                d_norm = torch.sqrt((kj * kj).sum(dim=-1, keepdim=True) + params.key_norm_eps)
                u0_vec = kj / d_norm  # [B, H_kv, D]

                # Incumbent Rank-1 Design-D update (`B_0 = alpha * B (I - beta_0 u_0 u_0^T) + D_0 v_bar u_0^T`)
                u_new = a_u * u_st + vbar
                j_new = a_u * (j_st + u_st)
                bu0 = torch.einsum("bhmd,bhd->bhm", b_st, u0_vec)  # [B, H_kv, D+1]
                b_step0 = a_b * (b_st - b0_u.unsqueeze(-1) * torch.einsum("bhm,bhd->bhmd", bu0, u0_vec)) + torch.einsum(
                    "bhm,bhd->bhmd", vbar, kj
                )

                # Identity-paddable physical Rank-2 / Rank-3 corrections via exact closed-form WY fusion (`Theorem 8`, `Fusion`)!
                if p_rank >= 2:
                    k1_raw = _fixed_rank_direction_transform(kj, 1)
                    u1_vec = k1_raw / torch.sqrt((k1_raw * k1_raw).sum(dim=-1, keepdim=True) + params.key_norm_eps)
                    v1_tgt = vbar * tscale_ex[:, :, 0:1]
                    if p_rank == 2:
                        b_step_p = wy_fused_physical_delta_step_v80(
                            b_step0,
                            u1_vec.unsqueeze(-2),
                            v1_tgt.unsqueeze(-2),
                            gamma_ex[:, :, 0:1],
                        )
                    else:
                        k2_raw = _fixed_rank_direction_transform(kj, 2)
                        u2_vec = k2_raw / torch.sqrt((k2_raw * k2_raw).sum(dim=-1, keepdim=True) + params.key_norm_eps)
                        v2_tgt = vbar * tscale_ex[:, :, 1:2]
                        b_step_p = wy_fused_physical_delta_step_v80(
                            b_step0,
                            torch.stack((u1_vec, u2_vec), dim=-2),
                            torch.stack((v1_tgt, v2_tgt), dim=-2),
                            gamma_ex[:, :, 0:2],
                        )
                else:
                    b_step_p = b_step0

                b_st = torch.where(do_b, b_step_p, b_st)
                u_st = torch.where(do_u, u_new, u_st)
                j_st = torch.where(do_u, j_new, j_st)

            # Readout at position `t` for all `G_rep` query heads sharing each KV group
            c_cnt = u_st[:, :, -1:]  # [B, H_kv, 1]
            has_r = c_cnt > 1e-12    # [B, H_kv, 1]
            c_safe = c_cnt.clamp_min(1e-12)
            mu = u_st[:, :, :-1] / c_safe  # [B, H_kv, D]
            qt = q_safe[:, :, :, t, :] * inv_sqrt_d  # [B, H_kv, G_rep, D] (B02: sanitized consistent with Branch 1!)
            bq = torch.einsum("bhmd,bhgd->bhgm", b_st, qt)  # [B, H_kv, G_rep, D+1]
            g_vec = (bq + lam_u * j_st.unsqueeze(2)) / c_safe.unsqueeze(2)
            g_v = g_vec[:, :, :, :-1]
            g_1 = g_vec[:, :, :, -1:]
            mu_e = mu.unsqueeze(2)
            r_hat = mu_e + s_y.squeeze(3) * (g_v - mu_e * g_1)  # [B, H_kv, G_rep, D]
            l_rem = torch.log(c_safe).unsqueeze(2).squeeze(-1) + b_z.squeeze(-1) + s_z.squeeze(-1) * g_1.squeeze(-1)
            r_hat_all[:, :, :, t, :] = torch.where(has_r.unsqueeze(2), r_hat, torch.zeros_like(r_hat))
            l_rem_all[:, :, :, t] = torch.where(has_r, l_rem, torch.full_like(l_rem, float("-inf")))
            has_rem_all[:, :, :, t] = has_r

        # Combine exact branch and remote recurrent branch via stable sigmoid gate
        hr_g = has_rem_all.expand(bsz, h_kv, g_rep, t_len)
        if has_exact_branch:
            both = has_ze & hr_g
            rho_hat = torch.where(both, torch.sigmoid(l_rem_all - log_ze), torch.where(hr_g, torch.ones_like(l_rem_all), torch.zeros_like(l_rem_all)))
            y_comb = (1.0 - rho_hat.unsqueeze(-1)) * y_exact + rho_hat.unsqueeze(-1) * r_hat_all
        else:
            # Explicit W=0, S=0 pure-recurrent ablation (`pure_delta` §2.4!)
            y_comb = torch.where(hr_g.unsqueeze(-1), r_hat_all, torch.zeros_like(r_hat_all))

        out = y_comb.reshape(bsz, h_q, t_len, d_k).transpose(1, 2).contiguous().to(dtype=orig_dt)
        return out, (b_st, u_st, j_st)


@torch.no_grad()
def calibrate_design_d_rank_p_group_v80(
    q: Tensor,  # [B, T, H_q, D]
    k: Tensor,  # [B, T, H_kv, D]
    v: Tensor,  # [B, T, H_kv, D]
    *,
    window_size: int = 32,
    sink_tokens: int = 4,
    write_rank: int = 1,
    decay_grid: Sequence[float] = (0.0, 1e-3, 1e-2),
    beta0_grid: Sequence[float] = (0.0, 0.25, 0.5),
    gamma_extra_grid: Sequence[float] = (0.0, 0.25),
    key_norm_eps: float = 1e-6,
    doc_ids: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    query_tile: int = 64,
    key_tile: int = 128,
) -> tuple[DesignDRankPParamsV80, Tensor]:
    """Pure-GPU Rank-`P` Design-D candidate calibration (`§0.4`, `§2.6`, `#666` pure, ZERO `linalg_*`).

    Fits `(decay_lambda, beta0, gamma_extra, s_y, s_z, b_z)` per KV group directly against exact tiled
    dense remote softmax moments `(r_true, log_z_rem_true)` on device. Always evaluates `gamma_extra = 0.0`
    first so calibrated Rank-`P` (`P in {2, 3}`) loss is provably `<=` calibrated Rank-1 loss (`Theorem 8`).
    Returns `(calibrated_params, best_group_loss [H_kv])`.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected 4D [B, T, H, D] q, k, v tensors")
    bsz, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv = int(k.size(2))
    if h_q % h_kv != 0 or int(v.size(2)) != h_kv or int(k.size(3)) != d_k or int(v.size(3)) != d_k:
        raise ValueError("Head geometry mismatch for calibrate_design_d_rank_p_group_v80")
    g_rep = h_q // h_kv
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    w_sz = _validate_int_strict(window_size, "window_size", min_val=0)
    s_tok = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    p_rank = _validate_int_strict(write_rank, "write_rank", min_val=1, max_val=3)
    kn_eps = _validate_float_strict(key_norm_eps, "key_norm_eps", min_val=1e-18)
    q_chk_raw = _validate_int_strict(query_tile, "query_tile", min_val=1)
    k_chk_raw = _validate_int_strict(key_tile, "key_tile", min_val=1)
    q_chk = min(q_chk_raw, max(1, t_len - 1)) if t_len > 1 else 1
    k_chk = min(k_chk_raw, max(1, t_len - 1)) if t_len > 1 else 1
    d_grid = tuple(_validate_float_strict(x, "decay_grid", min_val=0.0) for x in decay_grid)
    b_grid = tuple(_validate_float_strict(x, "beta0_grid", min_val=0.0, max_val=2.0) for x in beta0_grid)
    g_raw = tuple(_validate_float_strict(x, "gamma_extra_grid", min_val=0.0, max_val=2.0) for x in gamma_extra_grid)
    if not d_grid or not b_grid:
        raise ValueError("decay_grid and beta0_grid must be nonempty")
    # Guarantee Theorem 8 monotone inclusion: `0.0` is ALWAYS first in the extra-rank grid!
    g_grid: tuple[float, ...] = (0.0,) if p_rank == 1 else ((0.0,) + tuple(x for x in g_raw if x > 0.0))

    if t_len == 0:
        return (
            make_default_design_d_params_v80(
                h_kv, g_rep, window_size=w_sz, sink_tokens=s_tok, write_rank=p_rank, device=dev, dtype=orig_dt
            ),
            torch.zeros((h_kv,), device=dev, dtype=torch.float64),
        )

    with _no_autocast_ctx(dev):
        seg_start = compute_doc_starts_device_v80(bsz, t_len, dev, doc_ids)
        q_w = q.transpose(1, 2).contiguous().to(dtype=work_dt).view(bsz, h_kv, g_rep, t_len, d_k)
        k_w = k.transpose(1, 2).contiguous().to(dtype=work_dt)
        v_w = v.transpose(1, 2).contiguous().to(dtype=work_dt)
        q_safe = torch.where(torch.isfinite(q_w), q_w, torch.zeros_like(q_w))
        k_fin = torch.isfinite(k_w).all(dim=-1) & torch.isfinite(v_w).all(dim=-1)
        if key_valid_mask is not None:
            if tuple(key_valid_mask.shape) != (bsz, t_len) or key_valid_mask.device != dev:
                raise ValueError("key_valid_mask shape/device mismatch")
            k_fin = k_fin & key_valid_mask.to(dtype=torch.bool).unsqueeze(1)
        k_safe = torch.where(k_fin.unsqueeze(-1), k_w, torch.zeros_like(k_w))
        v_safe = torch.where(k_fin.unsqueeze(-1), v_w, torch.zeros_like(v_w))

        # Track per-group input finiteness so all-NaN calibration inputs propagate NaN loss instead of 0.0 (`B02`)!
        any_k_nonfin = (~(torch.isfinite(k_w).all(dim=-1) & torch.isfinite(v_w).all(dim=-1))).any(dim=(0, 2))  # [H_kv]

        # Step 1: Compute exact dense remote target moments `(r_true, log_z_rem_true, has_rem_true)` via tiled online softmax
        r_true = torch.zeros((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=work_dt)
        log_z_true = torch.zeros((bsz, h_kv, g_rep, t_len), device=dev, dtype=work_dt)
        has_true = torch.zeros((bsz, h_kv, g_rep, t_len), device=dev, dtype=torch.bool)

        for q0 in range(0, t_len, q_chk):
            q1 = min(t_len, q0 + q_chk)
            ql = q1 - q0
            q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).view(1, 1, 1, ql, 1)
            ss_q = seg_start[:, q0:q1].view(bsz, 1, 1, ql, 1)
            q_sub = q_safe[:, :, :, q0:q1, :]

            m_c = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=work_dt)
            z_c = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=work_dt)
            o_c = torch.zeros((bsz, h_kv, g_rep, ql, d_k), device=dev, dtype=work_dt)

            for k0 in range(0, q1, k_chk):
                k1 = min(q1, k0 + k_chk)
                kl_len = k1 - k0
                k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64).view(1, 1, 1, 1, kl_len)
                rem_vis = (k_pos >= (ss_q + s_tok)) & (k_pos <= (q_pos - w_sz))
                kf_b = k_fin[:, :, k0:k1].view(bsz, h_kv, 1, 1, kl_len)
                k_sub = k_safe[:, :, k0:k1, :]
                v_sub = v_safe[:, :, k0:k1, :]
                sc = torch.einsum("bhgqd,bhkd->bhgqk", q_sub, k_sub) * inv_sqrt_d
                vis_g = (rem_vis & kf_b).expand(bsz, h_kv, g_rep, ql, kl_len) & torch.isfinite(sc)
                sc_n = torch.where(vis_g, sc, torch.full_like(sc, float("-inf")))
                ha = vis_g.any(dim=-1, keepdim=True)
                mb = sc_n.amax(dim=-1, keepdim=True)
                hc = z_c > 0.0
                mn = torch.where(hc & ha, torch.maximum(m_c, mb), torch.where(ha, mb, m_c))
                mn_s = torch.where(torch.isfinite(mn), mn, torch.zeros_like(mn))
                ac = torch.where(hc, torch.exp(m_c - mn_s), torch.zeros_like(m_c))
                wt = torch.where(vis_g, torch.exp(sc_n - mn_s), torch.zeros_like(sc))
                z_c = ac * z_c + wt.sum(dim=-1, keepdim=True)
                o_c = ac * o_c + torch.einsum("bhgqk,bhkd->bhgqd", wt, v_sub)
                m_c = mn_s

            z_sq = z_c.squeeze(-1)
            hz = z_sq > 0.0
            r_true[:, :, :, q0:q1, :] = torch.where(hz.unsqueeze(-1), o_c / z_c.clamp_min(1e-38), torch.zeros_like(o_c))
            log_z_true[:, :, :, q0:q1] = torch.where(hz, m_c.squeeze(-1) + torch.log(z_sq.clamp_min(1e-38)), torch.zeros_like(z_sq))
            has_true[:, :, :, q0:q1] = hz

        # Precompute doc resets & unit-norm write directions once across grid!
        is_new_doc = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
        if doc_ids is not None and t_len > 1:
            is_new_doc[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
        ones_col = torch.ones((bsz, h_kv, 1), device=dev, dtype=work_dt)

        best_loss = torch.full((h_kv,), float("inf"), device=dev, dtype=torch.float64)
        best_lam = torch.full((h_kv,), d_grid[0], device=dev, dtype=work_dt)
        best_b0 = torch.full((h_kv,), b_grid[0], device=dev, dtype=work_dt)
        best_gex = torch.zeros((h_kv, 2), device=dev, dtype=work_dt)
        best_sy = torch.ones((h_kv, g_rep), device=dev, dtype=work_dt)
        best_sz = torch.ones((h_kv, g_rep), device=dev, dtype=work_dt)
        best_bz = torch.zeros((h_kv, g_rep), device=dev, dtype=work_dt)

        # Step 2: Evaluate candidate grid `(lam, b0, g_ex)` on GPU with closed-form `(s_y, s_z, b_z)` fitting!
        for lam_val in d_grid:
            alpha_s = math.exp(-lam_val)
            for b0_val in b_grid:
                for gex_val in g_grid:
                    b_st = torch.zeros((bsz, h_kv, d_k + 1, d_k), device=dev, dtype=work_dt)
                    u_st = torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=work_dt)
                    j_st = torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=work_dt)
                    mu_all = torch.zeros((bsz, h_kv, 1, t_len, d_k), device=dev, dtype=work_dt)
                    gv_all = torch.zeros((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=work_dt)
                    g1_all = torch.zeros((bsz, h_kv, g_rep, t_len), device=dev, dtype=work_dt)
                    logc_all = torch.zeros((bsz, h_kv, 1, t_len), device=dev, dtype=work_dt)
                    has_r_all = torch.zeros((bsz, h_kv, 1, t_len), device=dev, dtype=torch.bool)
                    gex_t = torch.full((1, h_kv, 2), gex_val, device=dev, dtype=work_dt)

                    for t in range(t_len):
                        rst = is_new_doc[:, t].view(bsz, 1, 1)
                        b_st = torch.where(rst.unsqueeze(-1), torch.zeros_like(b_st), b_st)
                        u_st = torch.where(rst, torch.zeros_like(u_st), u_st)
                        j_st = torch.where(rst, torch.zeros_like(j_st), j_st)

                        j_ev = t - w_sz
                        if j_ev >= 0:
                            do_ev = (j_ev >= (seg_start[:, t] + s_tok)).view(bsz, 1) & k_fin[:, :, j_ev]
                            do_u = do_ev.unsqueeze(-1)
                            kj = k_safe[:, :, j_ev, :]
                            vj = v_safe[:, :, j_ev, :]
                            vbar = torch.cat((vj, ones_col), dim=-1)
                            u0_v = kj / torch.sqrt((kj * kj).sum(dim=-1, keepdim=True) + kn_eps)
                            u_new = alpha_s * u_st + vbar
                            j_new = alpha_s * (j_st + u_st)
                            bu0 = torch.einsum("bhmd,bhd->bhm", b_st, u0_v)
                            b_step0 = alpha_s * (b_st - b0_val * torch.einsum("bhm,bhd->bhmd", bu0, u0_v)) + torch.einsum(
                                "bhm,bhd->bhmd", vbar, kj
                            )
                            if p_rank >= 2 and gex_val > 0.0:
                                k1_r = _fixed_rank_direction_transform(kj, 1)
                                u1_v = k1_r / torch.sqrt((k1_r * k1_r).sum(dim=-1, keepdim=True) + kn_eps)
                                if p_rank == 2:
                                    b_step_p = wy_fused_physical_delta_step_v80(
                                        b_step0, u1_v.unsqueeze(-2), vbar.unsqueeze(-2), gex_t[:, :, 0:1]
                                    )
                                else:
                                    k2_r = _fixed_rank_direction_transform(kj, 2)
                                    u2_v = k2_r / torch.sqrt((k2_r * k2_r).sum(dim=-1, keepdim=True) + kn_eps)
                                    b_step_p = wy_fused_physical_delta_step_v80(
                                        b_step0,
                                        torch.stack((u1_v, u2_v), dim=-2),
                                        torch.stack((vbar, vbar), dim=-2),
                                        gex_t[:, :, 0:2],
                                    )
                            else:
                                b_step_p = b_step0
                            b_st = torch.where(do_u.unsqueeze(-1), b_step_p, b_st)
                            u_st = torch.where(do_u, u_new, u_st)
                            j_st = torch.where(do_u, j_new, j_st)

                        c_cnt = u_st[:, :, -1:]
                        has_r = c_cnt > 1e-12
                        c_safe = c_cnt.clamp_min(1e-12)
                        mu = u_st[:, :, :-1] / c_safe
                        qt = q_safe[:, :, :, t, :] * inv_sqrt_d
                        bq = torch.einsum("bhmd,bhgd->bhgm", b_st, qt)
                        g_vec = (bq + lam_val * j_st.unsqueeze(2)) / c_safe.unsqueeze(2)
                        mu_all[:, :, 0, t, :] = mu
                        gv_all[:, :, :, t, :] = g_vec[:, :, :, :-1]
                        g1_all[:, :, :, t] = g_vec[:, :, :, -1]
                        logc_all[:, :, 0, t] = torch.log(c_safe.squeeze(-1))
                        has_r_all[:, :, 0, t] = has_r.squeeze(-1)

                    # Closed-form per-(H_kv, G_rep) least-squares fit for `(s_y, s_z, b_z)` (ZERO linalg_*!)
                    valid = has_true & has_r_all.expand(bsz, h_kv, g_rep, t_len)
                    vw = valid.to(dtype=torch.float64)
                    v_cnt = vw.sum(dim=(0, 3)).clamp_min(1.0)  # [H_kv, G_rep]

                    dg = (gv_all - mu_all * g1_all.unsqueeze(-1)).to(dtype=torch.float64)
                    dr = (r_true - mu_all).to(dtype=torch.float64)
                    sy_num = (vw.unsqueeze(-1) * dg * dr).sum(dim=(0, 3, 4))
                    sy_den = (vw.unsqueeze(-1) * dg * dg).sum(dim=(0, 3, 4)) + 1e-8
                    sy_fit = (sy_num / sy_den).clamp(min=-4.0, max=4.0)  # [H_kv, G_rep]

                    x_z = g1_all.to(dtype=torch.float64)
                    y_z = (log_z_true - logc_all).to(dtype=torch.float64)
                    mx = (vw * x_z).sum(dim=(0, 3)) / v_cnt
                    my = (vw * y_z).sum(dim=(0, 3)) / v_cnt
                    dx = x_z - mx.view(1, h_kv, g_rep, 1)
                    dy = y_z - my.view(1, h_kv, g_rep, 1)
                    sz_fit = ((vw * dx * dy).sum(dim=(0, 3)) / ((vw * dx * dx).sum(dim=(0, 3)) + 1e-8)).clamp(min=-4.0, max=4.0)
                    bz_fit = (my - sz_fit * mx).clamp(min=-20.0, max=20.0)

                    # B02: Evaluate candidate losses using EXACT `work_dt`-rounded calibration coefficients
                    # (and preserve coefficients in `work_dt` FP32/FP64 per §2.2 -> ZERO BF16 rank reversals!)
                    sy_dep = sy_fit.to(dtype=work_dt).to(dtype=torch.float64)
                    sz_dep = sz_fit.to(dtype=work_dt).to(dtype=torch.float64)
                    bz_dep = bz_fit.to(dtype=work_dt).to(dtype=torch.float64)
                    r_pred = mu_all.to(dtype=torch.float64) + sy_dep.view(1, h_kv, g_rep, 1, 1) * dg
                    v_err = (vw.unsqueeze(-1) * (r_pred - r_true.to(dtype=torch.float64)).square()).sum(dim=(0, 2, 3, 4))
                    z_pred = bz_dep.view(1, h_kv, g_rep, 1) + sz_dep.view(1, h_kv, g_rep, 1) * x_z
                    z_err = (vw * (z_pred - y_z).square()).sum(dim=(0, 2, 3))
                    g_raw_cnt = vw.sum(dim=(0, 2, 3))
                    g_cnt = g_raw_cnt.clamp_min(1.0)
                    cand_loss = (v_err / (g_cnt * float(d_k))) + 0.05 * (z_err / g_cnt)  # [H_kv]
                    # B02: If a group has zero valid remote pairs BECAUSE inputs were nonfinite, propagate NaN!
                    no_valid_due_to_nan = (g_raw_cnt <= 0.0) & any_k_nonfin
                    cand_loss = torch.where(no_valid_due_to_nan, torch.full_like(cand_loss, float("nan")), cand_loss)

                    imp = torch.isfinite(cand_loss) & (cand_loss < best_loss)
                    best_loss = torch.where(imp, cand_loss, best_loss)
                    best_lam = torch.where(imp, torch.full_like(best_lam, lam_val), best_lam)
                    best_b0 = torch.where(imp, torch.full_like(best_b0, b0_val), best_b0)
                    best_gex = torch.where(imp.unsqueeze(-1), torch.full_like(best_gex, gex_val), best_gex)
                    best_sy = torch.where(imp.unsqueeze(-1), sy_fit.to(dtype=work_dt), best_sy)
                    best_sz = torch.where(imp.unsqueeze(-1), sz_fit.to(dtype=work_dt), best_sz)
                    best_bz = torch.where(imp.unsqueeze(-1), bz_fit.to(dtype=work_dt), best_bz)

        # Propagate NaN loss for groups where NO finite candidate succeeded due to nonfinite inputs (`B02`)
        best_loss = torch.where((~torch.isfinite(best_loss)) & any_k_nonfin, torch.full_like(best_loss, float("nan")), best_loss)
        # B02 (§2.2): Keep compact per-head calibration scalars in `work_dt` (FP32/FP64) so BF16/FP16 never truncates them!
        cal_params = DesignDRankPParamsV80(
            window_size=w_sz,
            sink_tokens=s_tok,
            write_rank=p_rank,
            decay_lambda=best_lam.to(dtype=work_dt),
            beta0=best_b0.to(dtype=work_dt),
            gamma_extra=best_gex.to(dtype=work_dt),
            target_scale_extra=torch.ones((h_kv, 2), device=dev, dtype=work_dt),
            s_y=best_sy.to(dtype=work_dt),
            s_z=best_sz.to(dtype=work_dt),
            b_z=best_bz.to(dtype=work_dt),
            key_norm_eps=kn_eps,
        )
        return cal_params, best_loss


def adaptive_bounded_archive_attention_v80(
    q: Tensor,  # [B, T, H_q, D]
    k: Tensor,  # [B, T, H_kv, D]
    v: Tensor,  # [B, T, H_kv, D]
    *,
    archive_capacity: int = 1024,
    window_size: int = 256,
    sink_tokens: int = 4,
    doc_ids: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    query_tile: int = 64,
) -> Tensor:
    """Strictly causal bounded `O(1)`-cache retrieval archive (`adaptive_bounded` §2.1, §2.13, `#666` pure).

    Maintains a strictly causal streaming archive of fixed capacity `archive_capacity` per KV group:
    `w_eff = min(window_size, cap)` recent exact tokens, `s_eff = min(sink_tokens, cap - w_eff)` exact
    document sinks, and `rem_cap = max(0, cap - w_eff - s_eff)` causal evicted-remote archive slots.
    At each step `t`, only token `j_ev = t - w_eff` (once outside sinks) may enter the archive, replacing
    the lowest-salience occupied slot (empty slots fill first). Future keys (`t' > t`) NEVER affect past
    archive state or outputs! Explicitly separate from unrestricted `O(T)` `adaptive_full`.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected 4D [B, T, H, D] q, k, v tensors")
    bsz, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv = int(k.size(2))
    if h_q % h_kv != 0 or int(v.size(2)) != h_kv or int(k.size(3)) != d_k or int(v.size(3)) != d_k:
        raise ValueError("Head geometry mismatch for adaptive_bounded_archive_attention_v80")
    g_rep = h_q // h_kv
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    cap = _validate_int_strict(archive_capacity, "archive_capacity", min_val=1)
    w_sz = _validate_int_strict(window_size, "window_size", min_val=0)
    s_tok = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    w_eff = min(w_sz, cap)
    s_eff = min(s_tok, max(0, cap - w_eff))
    rem_cap = max(0, cap - w_eff - s_eff)

    if t_len == 0:
        return torch.empty((bsz, 0, h_q, d_k), device=dev, dtype=orig_dt)

    with _no_autocast_ctx(dev):
        seg_start = compute_doc_starts_device_v80(bsz, t_len, dev, doc_ids)
        q_w = q.transpose(1, 2).contiguous().to(dtype=work_dt).view(bsz, h_kv, g_rep, t_len, d_k)
        k_w = k.transpose(1, 2).contiguous().to(dtype=work_dt)
        v_w = v.transpose(1, 2).contiguous().to(dtype=work_dt)

        q_safe = torch.where(torch.isfinite(q_w), q_w, torch.zeros_like(q_w))
        k_fin = torch.isfinite(k_w).all(dim=-1) & torch.isfinite(v_w).all(dim=-1)
        if key_valid_mask is not None:
            if tuple(key_valid_mask.shape) != (bsz, t_len) or key_valid_mask.device != dev:
                raise ValueError(f"key_valid_mask shape/device mismatch: {tuple(key_valid_mask.shape)} vs ({bsz}, {t_len})")
            k_fin = k_fin & key_valid_mask.to(dtype=torch.bool).unsqueeze(1)
        k_safe = torch.where(k_fin.unsqueeze(-1), k_w, torch.zeros_like(k_w))
        v_safe = torch.where(k_fin.unsqueeze(-1), v_w, torch.zeros_like(v_w))
        k_sal = torch.where(
            k_fin, (k_safe * k_safe).sum(dim=-1), torch.full((bsz, h_kv, t_len), float("-inf"), device=dev, dtype=work_dt)
        )

        is_new_doc = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
        if doc_ids is not None and t_len > 1:
            is_new_doc[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]

        # Fixed-size O(rem_cap) causal streaming archive (zero future visibility!)
        arc_k = torch.zeros((bsz, h_kv, rem_cap, d_k), device=dev, dtype=work_dt)
        arc_v = torch.zeros((bsz, h_kv, rem_cap, d_k), device=dev, dtype=work_dt)
        arc_sal = torch.full((bsz, h_kv, rem_cap), float("-inf"), device=dev, dtype=work_dt)
        arc_valid = torch.zeros((bsz, h_kv, rem_cap), device=dev, dtype=torch.bool)
        slot_idx = torch.arange(rem_cap, device=dev, dtype=torch.int64).view(1, 1, rem_cap)
        w_ar = torch.arange(w_eff, device=dev, dtype=torch.int64).view(1, 1, w_eff)
        s_ar = torch.arange(s_eff, device=dev, dtype=torch.int64).view(1, 1, s_eff)

        out = torch.zeros((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=work_dt)

        for t in range(t_len):
            # 1. Reset causal archive at document boundary
            if rem_cap > 0:
                rst = is_new_doc[:, t].view(bsz, 1, 1)
                rst_d = rst.unsqueeze(-1)
                arc_k = torch.where(rst_d, torch.zeros_like(arc_k), arc_k)
                arc_v = torch.where(rst_d, torch.zeros_like(arc_v), arc_v)
                arc_sal = torch.where(rst, torch.full_like(arc_sal, float("-inf")), arc_sal)
                arc_valid = torch.where(rst, torch.zeros_like(arc_valid), arc_valid)

                # 2. Causal eviction of `j_ev = t - w_eff` into fixed-capacity archive
                j_ev = t - w_eff
                if j_ev >= 0:
                    do_ev = (j_ev >= (seg_start[:, t] + s_eff)).view(bsz, 1) & k_fin[:, :, j_ev]  # [B, H_kv]
                    sal_j = k_sal[:, :, j_ev]  # [B, H_kv]
                    min_idx = arc_sal.argmin(dim=-1)  # [B, H_kv], empty (-inf) slots picked first deterministically
                    min_sal = arc_sal.gather(2, min_idx.unsqueeze(-1)).squeeze(-1)
                    min_occ = arc_valid.gather(2, min_idx.unsqueeze(-1)).squeeze(-1)
                    do_rep = do_ev & ((~min_occ) | (sal_j > min_sal))
                    slot_m = (slot_idx == min_idx.unsqueeze(-1)) & do_rep.unsqueeze(-1)  # [B, H_kv, rem_cap]
                    arc_k = torch.where(slot_m.unsqueeze(-1), k_safe[:, :, j_ev : j_ev + 1, :], arc_k)
                    arc_v = torch.where(slot_m.unsqueeze(-1), v_safe[:, :, j_ev : j_ev + 1, :], arc_v)
                    arc_sal = torch.where(slot_m, sal_j.unsqueeze(-1), arc_sal)
                    arc_valid = arc_valid | slot_m

            # 3. Causal attention for query `t`: local window U disjoint sinks U causal archive
            qt = q_safe[:, :, :, t, :]  # [B, H_kv, G_rep, D]
            ss_t = seg_start[:, t].view(bsz, 1, 1)  # [B, 1, 1]
            m_c = torch.full((bsz, h_kv, g_rep, 1), float("-inf"), device=dev, dtype=work_dt)
            z_c = torch.zeros((bsz, h_kv, g_rep, 1), device=dev, dtype=work_dt)
            o_c = torch.zeros((bsz, h_kv, g_rep, d_k), device=dev, dtype=work_dt)

            if w_eff > 0:
                lp = (t - w_eff + 1) + w_ar  # [1, 1, w_eff]
                lv = (lp >= ss_t) & (lp <= t)  # [B, 1, w_eff]
                ls = lp.clamp(min=0, max=t_len - 1).expand(bsz, h_kv, w_eff)
                kl = k_safe.gather(2, ls.unsqueeze(-1).expand(bsz, h_kv, w_eff, d_k))  # [B, H_kv, w_eff, D]
                vl = v_safe.gather(2, ls.unsqueeze(-1).expand(bsz, h_kv, w_eff, d_k))
                kfl = k_fin.gather(2, ls)
                lv_g = (lv & kfl).unsqueeze(2).expand(bsz, h_kv, g_rep, w_eff)
                sc = torch.einsum("bhgd,bhwd->bhgw", qt, kl) * inv_sqrt_d
                lv_g = lv_g & torch.isfinite(sc)
                sc_n = torch.where(lv_g, sc, torch.full_like(sc, float("-inf")))
                ha = lv_g.any(dim=-1, keepdim=True)
                mb = sc_n.amax(dim=-1, keepdim=True)
                mb_s = torch.where(ha & torch.isfinite(mb), mb, torch.zeros_like(mb))
                wt = torch.where(lv_g, torch.exp(sc_n - mb_s), torch.zeros_like(sc))
                m_c = torch.where(ha, mb_s, m_c)
                z_c = torch.where(ha, wt.sum(dim=-1, keepdim=True), z_c)
                o_c = torch.where(ha, torch.einsum("bhgw,bhwd->bhgd", wt, vl), o_c)

            if s_eff > 0:
                sp = ss_t + s_ar  # [B, 1, s_eff]
                sv = (sp <= t) & ((t - sp) >= w_eff)
                ss_i = sp.clamp(min=0, max=t_len - 1).expand(bsz, h_kv, s_eff)
                ks = k_safe.gather(2, ss_i.unsqueeze(-1).expand(bsz, h_kv, s_eff, d_k))
                vs = v_safe.gather(2, ss_i.unsqueeze(-1).expand(bsz, h_kv, s_eff, d_k))
                kfs = k_fin.gather(2, ss_i)
                sv_g = (sv & kfs).unsqueeze(2).expand(bsz, h_kv, g_rep, s_eff)
                sc = torch.einsum("bhgd,bhsd->bhgs", qt, ks) * inv_sqrt_d
                sv_g = sv_g & torch.isfinite(sc)
                sc_n = torch.where(sv_g, sc, torch.full_like(sc, float("-inf")))
                ha = sv_g.any(dim=-1, keepdim=True)
                mb = sc_n.amax(dim=-1, keepdim=True)
                hc = z_c > 0.0
                mn = torch.where(hc & ha, torch.maximum(m_c, mb), torch.where(ha, mb, m_c))
                mn_s = torch.where(torch.isfinite(mn), mn, torch.zeros_like(mn))
                ac = torch.where(hc, torch.exp(m_c - mn_s), torch.zeros_like(m_c))
                wt = torch.where(sv_g, torch.exp(sc_n - mn_s), torch.zeros_like(sc))
                z_c = ac * z_c + wt.sum(dim=-1, keepdim=True)
                o_c = ac * o_c + torch.einsum("bhgs,bhsd->bhgd", wt, vs)
                m_c = mn_s

            if rem_cap > 0:
                av_g = arc_valid.unsqueeze(2).expand(bsz, h_kv, g_rep, rem_cap)
                sc = torch.einsum("bhgd,bhcd->bhgc", qt, arc_k) * inv_sqrt_d
                av_g = av_g & torch.isfinite(sc)
                sc_n = torch.where(av_g, sc, torch.full_like(sc, float("-inf")))
                ha = av_g.any(dim=-1, keepdim=True)
                mb = sc_n.amax(dim=-1, keepdim=True)
                hc = z_c > 0.0
                mn = torch.where(hc & ha, torch.maximum(m_c, mb), torch.where(ha, mb, m_c))
                mn_s = torch.where(torch.isfinite(mn), mn, torch.zeros_like(mn))
                ac = torch.where(hc, torch.exp(m_c - mn_s), torch.zeros_like(m_c))
                wt = torch.where(av_g, torch.exp(sc_n - mn_s), torch.zeros_like(sc))
                z_c = ac * z_c + wt.sum(dim=-1, keepdim=True)
                o_c = ac * o_c + torch.einsum("bhgc,bhcd->bhgd", wt, arc_v)
                m_c = mn_s

            out[:, :, :, t, :] = torch.where(z_c > 0.0, o_c / z_c.clamp_min(1e-38), torch.zeros_like(o_c))

        return out.reshape(bsz, h_q, t_len, d_k).transpose(1, 2).contiguous().to(dtype=orig_dt)


@dataclass(frozen=True)
class GroupRoutingSpecV80:
    """Single source of truth for ONE KV group's operator, window, write rank, & archive policy (fixes `F2`!)."""

    op_mode: GroupOperatorModeV80
    window_size: int = 32
    sink_tokens: int = 4
    write_rank: int = 1
    page_size: int = 16
    extra_page_budget: int = 8
    archive_capacity: int = 1024
    rotary_dim: int = 64

    def __post_init__(self) -> None:
        if self.op_mode not in _VALID_GROUP_OPS:
            raise ValueError(f"Invalid op_mode={self.op_mode!r}")
        _validate_int_strict(self.window_size, "window_size", min_val=0)
        _validate_int_strict(self.sink_tokens, "sink_tokens", min_val=0)
        _validate_int_strict(self.write_rank, "write_rank", min_val=1, max_val=3)
        _validate_int_strict(self.page_size, "page_size", min_val=2)
        if self.op_mode == "static_dyadic" and self.page_size <= 9:
            raise ValueError(f"static_dyadic (K=9) requires page_size >= 10 (got {self.page_size})")
        _validate_int_strict(self.extra_page_budget, "extra_page_budget", min_val=0)
        _validate_int_strict(self.archive_capacity, "archive_capacity", min_val=1)
        _validate_int_strict(self.rotary_dim, "rotary_dim", min_val=0)


def intra_layer_group_split_attention_v80(
    q: Tensor,  # [B, T, H_q, D]
    k: Tensor,  # [B, T, H_kv, D]
    v: Tensor,  # [B, T, H_kv, D]
    group_specs: Sequence[GroupRoutingSpecV80],
    *,
    design_d_params_per_group: Sequence[DesignDRankPParamsV80 | None] | None = None,
    doc_ids: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    query_tile: int = 64,
) -> Tensor:
    """Exact intra-layer KV-group split attention (`sum_head_split`, `strict_split`, §1.3 & §2.13, `#666` pure).

    Each KV group `g in [0, H_kv)` executes its own exact operator (`exact`, `static_dyadic`,
    `adaptive_full`, `adaptive_bounded`, or `design_d` at its exact `(W_g, S_g, P_g)`), so retrieval
    groups and converted Design-D groups coexist cleanly inside the same transformer layer!
    """
    bsz, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv = int(k.size(2))
    if len(group_specs) != h_kv or h_q % h_kv != 0:
        raise ValueError(f"Expected {h_kv} group_specs (H_q={h_q}, H_kv={h_kv}), got {len(group_specs)}")
    g_rep = h_q // h_kv
    dev = q.device
    # B16: unconditionally enforce strict `< T` query chunk when T > 1 so `[B, H, T, T]` is NEVER materialized!
    q_tile_eff = min(_validate_int_strict(query_tile, "query_tile", min_val=1), max(1, t_len - 1)) if t_len > 1 else 1
    ad_mod: Any | None = None
    group_outs: list[Tensor] = []

    for g_idx, spec in enumerate(group_specs):
        qg = q[:, :, g_idx * g_rep : (g_idx + 1) * g_rep, :].contiguous()
        kg = k[:, :, g_idx : g_idx + 1, :].contiguous()
        vg = v[:, :, g_idx : g_idx + 1, :].contiguous()
        if spec.op_mode == "exact":
            if ad_mod is None:
                ad_mod = _import_sibling_module("adaptive_dyadic_retrieval_v80")
            cfg_e = ad_mod.AdaptiveDyadicConfigV80(
                sink_tokens=spec.sink_tokens,
                window_size=max(1, spec.window_size),
                page_size=spec.page_size,
                extra_page_budget=0,
                rotary_dim=min(spec.rotary_dim, d_k),
                query_chunk_size=q_tile_eff,
                routing_mode="dense_exact",
                compute_certificates=False,
            )
            og, _ = ad_mod.adaptive_dyadic_attention_v80(qg, kg, vg, cfg_e, doc_ids=doc_ids, key_valid_mask=key_valid_mask)
        elif spec.op_mode == "static_dyadic":
            if ad_mod is None:
                ad_mod = _import_sibling_module("adaptive_dyadic_retrieval_v80")
            cfg_s = ad_mod.AdaptiveDyadicConfigV80(
                sink_tokens=spec.sink_tokens,
                window_size=max(1, spec.window_size),
                page_size=spec.page_size,
                extra_page_budget=0,
                rotary_dim=min(spec.rotary_dim, d_k),
                query_chunk_size=q_tile_eff,
                routing_mode="fixed_dyadic_k9",
                compute_certificates=False,
            )
            og, _ = ad_mod.adaptive_dyadic_attention_v80(qg, kg, vg, cfg_s, doc_ids=doc_ids, key_valid_mask=key_valid_mask)
        elif spec.op_mode == "adaptive_full":
            if ad_mod is None:
                ad_mod = _import_sibling_module("adaptive_dyadic_retrieval_v80")
            cfg_a = ad_mod.AdaptiveDyadicConfigV80(
                sink_tokens=spec.sink_tokens,
                window_size=max(1, spec.window_size),
                page_size=spec.page_size,
                extra_page_budget=spec.extra_page_budget,
                rotary_dim=min(spec.rotary_dim, d_k),
                query_chunk_size=q_tile_eff,
                routing_mode="adaptive_envelope",
                compute_certificates=False,
            )
            og, _ = ad_mod.adaptive_dyadic_attention_v80(qg, kg, vg, cfg_a, doc_ids=doc_ids, key_valid_mask=key_valid_mask)
        elif spec.op_mode == "adaptive_bounded":
            og = adaptive_bounded_archive_attention_v80(
                qg,
                kg,
                vg,
                archive_capacity=spec.archive_capacity,
                window_size=spec.window_size,
                sink_tokens=spec.sink_tokens,
                doc_ids=doc_ids,
                key_valid_mask=key_valid_mask,
                query_tile=q_tile_eff,
            )
        elif spec.op_mode == "design_d":
            p_g = None if design_d_params_per_group is None else design_d_params_per_group[g_idx]
            if p_g is None:
                p_g = make_default_design_d_params_v80(
                    1,
                    g_rep,
                    window_size=spec.window_size,
                    sink_tokens=spec.sink_tokens,
                    write_rank=spec.write_rank,
                    device=dev,
                    dtype=torch.float64 if q.dtype == torch.float64 else torch.float32,
                )
            elif (
                p_g.window_size != spec.window_size
                or p_g.sink_tokens != spec.sink_tokens
                or p_g.write_rank != spec.write_rank
            ):
                # B06: Fail closed if supplied calibrated params disagree with certified GroupRoutingSpecV80!
                raise ValueError(
                    f"Group {g_idx} Design-D param mismatch vs routing spec (`B06`): "
                    f"params(W={p_g.window_size}, S={p_g.sink_tokens}, P={p_g.write_rank}) != "
                    f"spec(W={spec.window_size}, S={spec.sink_tokens}, P={spec.write_rank})"
                )
            og, _ = design_d_rank_p_attention_v80(
                qg, kg, vg, p_g, doc_ids=doc_ids, key_valid_mask=key_valid_mask, query_tile=q_tile_eff
            )
        else:
            raise ValueError(f"Unknown op_mode={spec.op_mode!r}")
        group_outs.append(og)

    return torch.cat(group_outs, dim=2).contiguous()


# ============================================================================
# SECTION 6: Streamed Terminal KL, Probe 2 & Probe 3 (Signed Interactions + 4-Arm)
# ============================================================================


def streamed_terminal_kl_from_hidden_v80(
    teacher_hidden: Tensor,   # [N, D]
    student_hidden: Tensor,   # [N, D]
    teacher_head_w: Tensor,   # [V, D]
    student_head_w: Tensor | None = None,  # [V, D] (defaults to teacher_head_w)
    *,
    teacher_bias: Tensor | None = None,    # [V]
    student_bias: Tensor | None = None,    # [V]
    vocab_chunk_size: int = 8192,
    token_weights: Tensor | None = None,   # [N] optional nonnegative weights (e.g. answer span mask!)
) -> tuple[Tensor, Tensor]:
    """Exact streamed chunked-vocabulary forward KL `D_KL(p_T || p_S)` (ZERO `[N, V]` alloc, `#666` pure).

    Uses two-pass online log-sum-exp + centered expectation reduction in FP64 so `[N, V]` is NEVER
    materialized and arbitrarily shifted logits remain cancellation-free.
    Returns `(mean_kl_scalar, per_token_kl [N])`.
    """
    if teacher_hidden.ndim != 2 or student_hidden.ndim != 2:
        raise ValueError("Expected 2D [N, D] hidden states")
    n_tok, d_m = int(teacher_hidden.size(0)), int(teacher_hidden.size(1))
    if tuple(student_hidden.shape) != (n_tok, d_m):
        raise ValueError("teacher_hidden and student_hidden shape mismatch")
    dev = teacher_hidden.device
    v_size = int(teacher_head_w.size(0))
    if int(teacher_head_w.size(1)) != d_m:
        raise ValueError("teacher_head_w hidden dim mismatch")
    s_head = teacher_head_w if student_head_w is None else student_head_w
    if tuple(s_head.shape) != (v_size, d_m):
        raise ValueError("student_head_w shape mismatch")
    # B16: unconditionally enforce strict `< V` vocab chunk (when V > 1) so `[N, V]` is NEVER materialized!
    v_chk_raw = _validate_int_strict(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    v_chk = min(v_chk_raw, max(1, v_size - 1)) if v_size > 1 else 1
    if n_tok == 0:
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        return z0, torch.empty((0,), device=dev, dtype=torch.float64)

    with _no_autocast_ctx(dev):
        th = teacher_hidden.to(dtype=torch.float64)
        sh = student_hidden.to(dtype=torch.float64)

        # Pass 1: exact online log-sum-exp for teacher & student
        mt = torch.full((n_tok,), float("-inf"), device=dev, dtype=torch.float64)
        zt = torch.zeros((n_tok,), device=dev, dtype=torch.float64)
        ms = torch.full((n_tok,), float("-inf"), device=dev, dtype=torch.float64)
        zs = torch.zeros((n_tok,), device=dev, dtype=torch.float64)

        for v0 in range(0, v_size, v_chk):
            v1 = min(v_size, v0 + v_chk)
            wt = teacher_head_w[v0:v1].to(dtype=torch.float64)
            ws = s_head[v0:v1].to(dtype=torch.float64)
            zt_blk = th @ wt.t()
            zs_blk = sh @ ws.t()
            if teacher_bias is not None:
                zt_blk = zt_blk + teacher_bias[v0:v1].to(dtype=torch.float64)
            if student_bias is not None:
                zs_blk = zs_blk + student_bias[v0:v1].to(dtype=torch.float64)

            mt_b = zt_blk.amax(dim=-1)
            mt_n = torch.maximum(mt, mt_b)
            zt = zt * torch.where(zt > 0.0, torch.exp(mt - mt_n), torch.zeros_like(mt_n)) + torch.exp(zt_blk - mt_n.unsqueeze(-1)).sum(dim=-1)
            mt = mt_n

            ms_b = zs_blk.amax(dim=-1)
            ms_n = torch.maximum(ms, ms_b)
            zs = zs * torch.where(zs > 0.0, torch.exp(ms - ms_n), torch.zeros_like(ms_n)) + torch.exp(zs_blk - ms_n.unsqueeze(-1)).sum(dim=-1)
            ms = ms_n

        log_zt = torch.log(zt.clamp_min(1e-300))
        log_zs = torch.log(zs.clamp_min(1e-300))

        # Pass 2: exact centered KL sum_v p_T(v) * (((z_T(v) - m_T) - log(Z_T)) - ((z_S(v) - m_S) - log(Z_S)))
        # Subtracting m_T/m_S BEFORE log_zt/log_zs avoids absorbing log(Z) into huge shifts!
        kl_tok = torch.zeros((n_tok,), device=dev, dtype=torch.float64)
        for v0 in range(0, v_size, v_chk):
            v1 = min(v_size, v0 + v_chk)
            wt = teacher_head_w[v0:v1].to(dtype=torch.float64)
            ws = s_head[v0:v1].to(dtype=torch.float64)
            zt_blk = th @ wt.t()
            zs_blk = sh @ ws.t()
            if teacher_bias is not None:
                zt_blk = zt_blk + teacher_bias[v0:v1].to(dtype=torch.float64)
            if student_bias is not None:
                zs_blk = zs_blk + student_bias[v0:v1].to(dtype=torch.float64)
            log_pt = (zt_blk - mt.unsqueeze(-1)) - log_zt.unsqueeze(-1)
            log_ps = (zs_blk - ms.unsqueeze(-1)) - log_zs.unsqueeze(-1)
            pt = torch.exp(log_pt)
            kl_tok = kl_tok + (pt * (log_pt - log_ps)).sum(dim=-1)

        # Clamp tiny negative FP rounding to 0.0 ONLY for finite tokens — preserve NaN fail-closed!
        kl_tok = torch.where(torch.isfinite(kl_tok), kl_tok.clamp_min(0.0), kl_tok)
        if token_weights is not None:
            tw = token_weights.to(device=dev, dtype=torch.float64).clamp_min(0.0)
            mean_kl = (kl_tok * tw).sum() / tw.sum().clamp_min(1e-30)
        else:
            mean_kl = kl_tok.mean()
        return mean_kl, kl_tok


def compute_signed_pairwise_interaction_matrix_v80(
    k_base: Tensor,    # [] scalar K(S_0)
    k_single: Tensor,  # [R] single-site K(S_i)
    k_pair: Tensor,    # [R, R] symmetric pair K(S_ij)
) -> Tensor:
    """Exact discrete mixed difference `I_ij = K(S_ij) - K(S_i) - K(S_j) + K(S_0)` with zero diagonal (§2.5, `#666` pure)."""
    r = int(k_single.size(0))
    if tuple(k_pair.shape) != (r, r):
        raise ValueError(f"Expected k_pair ({r}, {r}), got {tuple(k_pair.shape)}")
    with _no_autocast_ctx(k_single.device):
        kb = k_base.to(dtype=torch.float64)
        ks = k_single.to(dtype=torch.float64)
        kp = 0.5 * (k_pair.to(dtype=torch.float64) + k_pair.to(dtype=torch.float64).t())
        inter = kp - ks.unsqueeze(1) - ks.unsqueeze(0) + kb
        diag_m = torch.eye(r, device=k_single.device, dtype=torch.bool)
        return torch.where(diag_m, torch.zeros_like(inter), inter)


def compute_control_a_four_arm_shapley_v80(
    k_00: float,
    k_10: float,
    k_01: float,
    k_11: float,
) -> dict[str, float]:
    """Exact 4-arm `M00/M10/M01/M11` vocabulary-vs-FFN Shapley decomposition (§2.5, `FT70`)."""
    v00 = _validate_float_strict(k_00, "k_00")
    v10 = _validate_float_strict(k_10, "k_10")
    v01 = _validate_float_strict(k_01, "k_01")
    v11 = _validate_float_strict(k_11, "k_11")
    delta_v = v10 - v00
    delta_f = v01 - v00
    i_vf = v11 - v10 - v01 + v00
    phi_v = delta_v + 0.5 * i_vf
    phi_f = delta_f + 0.5 * i_vf
    total_excess = v11 - v00
    identity_residual = abs((phi_v + phi_f) - total_excess)
    return {
        "k_00": v00,
        "k_10_vocab_only": v10,
        "k_01_ffn_only": v01,
        "k_11_full": v11,
        "delta_v": delta_v,
        "delta_f": delta_f,
        "interaction_ivf": i_vf,
        "shapley_vocab_phi_v": phi_v,
        "shapley_ffn_phi_f": phi_f,
        "total_excess": total_excess,
        "identity_residual": identity_residual,
    }


# ============================================================================
# SECTION 7: Joint Layer/KV-Group Bellman DP + Certified Optimality Witness (§2.7–§2.8)
# ============================================================================


@dataclass
class BellmanCertificateV80:
    """Primal path + dual potential Bellman optimality witness (§2.8, Lean `bellman`, `#666` pure)."""

    feasible: Tensor            # [] bool (True iff at least one feasible path exists)
    selected_actions: Tensor    # [N_stages] int64
    selected_bins: Tensor       # [N_stages + 1] int64 (cumulative resource bin along path)
    selected_scalar_cost: Tensor  # [] FP64
    selected_kl: Tensor         # [] FP64
    selected_retrieval: Tensor  # [] FP64
    selected_bytes: Tensor      # [] int64
    dual_potential_p: Tensor    # [] FP64 (`V_n(y) - V_0(y) = p`)
    eps_slack: Tensor           # [] FP64 (`max_{feasible} [V_{i+1} - V_i - c_i]_+`, outward-rounded)
    delta_slack: Tensor         # [] FP64 (`max_{selected} [c_i - (V_{i+1} - V_i)]_+`, outward-rounded)
    certified_gap: Tensor       # [] FP64 (`N_stages * (eps_slack + delta_slack)`)
    discretization_exact: bool
    unit_bytes: int
    max_bin_rounding_bytes: int
    budget_bins: int


def compute_exact_gcd_byte_bins_v80(
    stage_bytes: Sequence[Sequence[int]],
    max_bytes: int,
    *,
    max_dp_bins: int = 32768,
) -> tuple[list[list[int]], int, int, bool, int]:
    """Compute exact baseline-reduced GCD integer byte bins (or outward-rounded conservative bins, §2.7)."""
    mb = _validate_int_strict(max_bytes, "max_bytes", min_val=0)
    cap_bins = _validate_int_strict(max_dp_bins, "max_dp_bins", min_val=1)
    if not stage_bytes or not stage_bytes[0]:
        raise ValueError("stage_bytes must be a nonempty 2D integer table")
    n_act = len(stage_bytes[0])
    clean: list[list[int]] = []
    min_sum = 0
    deltas: list[list[int]] = []
    for row in stage_bytes:
        if len(row) != n_act:
            raise ValueError("stage_bytes rows must have equal action count")
        c_row = [_validate_int_strict(b, "action_bytes", min_val=0) for b in row]
        clean.append(c_row)
        r_min = min(c_row)
        min_sum += r_min
        deltas.append([b - r_min for b in c_row])

    rem_mb = mb - min_sum
    if rem_mb < 0:
        # Mathematically infeasible even if every stage selects its cheapest action.
        return [[1 for _ in range(n_act)] for _ in clean], 0, 1, True, 0

    all_deltas: list[int] = [rem_mb]
    for d_row in deltas:
        for d in d_row:
            if d > 0:
                all_deltas.append(d)

    g = 0
    for v in all_deltas:
        g = math.gcd(g, v)
    unit = max(1, g)
    budget_bins = rem_mb // unit
    if budget_bins <= cap_bins:
        bins = [[d // unit for d in d_row] for d_row in deltas]
        return bins, budget_bins, unit, True, 0

    # Conservative outward rounding: action deltas round UP, remaining budget rounds DOWN -> every DP-feasible path obeys exact `max_bytes`!
    step = (rem_mb + cap_bins - 1) // cap_bins
    step = max(1, step)
    budget_bins = rem_mb // step
    bins = [[(d + step - 1) // step for d in d_row] for d_row in deltas]
    return bins, budget_bins, step, False, step - 1


def gpu_joint_bellman_dp_certified_v80(
    stage_kl: Tensor,        # [N_stages, A] FP64/FP32
    stage_ret: Tensor,       # [N_stages, A] FP64/FP32
    stage_bytes: Tensor,     # [N_stages, A] int64 exact byte costs
    stage_byte_bins: Tensor, # [N_stages, A] int64 nonnegative resource bins
    stage_valid: Tensor,     # [N_stages, A] bool explicit feasibility mask
    budget_bins: int,
    *,
    price_kl: float = 1.0,
    price_ret: float = 4.0,
    price_bytes: float = 1e-9,
    unit_bytes: int = 1,
    discretization_exact: bool = True,
    max_bin_rounding_bytes: int = 0,
    exact_budget_bin: bool = False,
) -> BellmanCertificateV80:
    """Pure-GPU static-shape joint layer/group Bellman DP with exact primal/dual optimality certificate (§2.7–§2.8, `#666` pure).

    - Positive scalarization prices `(price_kl, price_ret, price_bytes) > 0` ensure Pareto nondominance
      whenever `eps_slack + delta_slack == 0` (Lean `Chord.V80.DenseToHybridRecipe.bellman`).
    - Deterministic lowest-action-index tie-breaking at every stage and lowest-bin terminal tie-breaking.
    - Checks EVERY feasible edge `(i, s, a)` purely on device (ZERO host syncs!) to emit conservative
      outward-rounded `(eps_slack, delta_slack, certified_gap)`.
    """
    if stage_kl.ndim != 2 or stage_ret.ndim != 2 or stage_bytes.ndim != 2 or stage_byte_bins.ndim != 2 or stage_valid.ndim != 2:
        raise ValueError("All Bellman stage inputs must be 2D [N_stages, A]")
    n_stages, n_act = int(stage_kl.size(0)), int(stage_kl.size(1))
    if (
        tuple(stage_ret.shape) != (n_stages, n_act)
        or tuple(stage_bytes.shape) != (n_stages, n_act)
        or tuple(stage_byte_bins.shape) != (n_stages, n_act)
        or tuple(stage_valid.shape) != (n_stages, n_act)
    ):
        raise ValueError("Shape mismatch among Bellman DP stage tensors")
    if n_stages == 0 or n_act == 0:
        raise ValueError("Bellman DP requires N_stages >= 1 and A >= 1")
    b_max = _validate_int_strict(budget_bins, "budget_bins", min_val=0)
    pk = _validate_float_strict(price_kl, "price_kl", min_val=1e-15)
    pr = _validate_float_strict(price_ret, "price_ret", min_val=1e-15)
    pb = _validate_float_strict(price_bytes, "price_bytes", min_val=1e-18)
    b_cap = b_max + 1
    dev = stage_kl.device
    eps_f64 = float(torch.finfo(torch.float64).eps)

    with _no_autocast_ctx(dev):
        kl_w = stage_kl.to(dtype=torch.float64)
        ret_w = stage_ret.to(dtype=torch.float64)
        byt_i = stage_bytes.to(dtype=torch.int64)
        bin_i = stage_byte_bins.to(dtype=torch.int64)
        val_b = stage_valid.to(dtype=torch.bool) & torch.isfinite(kl_w) & torch.isfinite(ret_w) & (bin_i >= 0) & (byt_i >= 0)

        byt_f = byt_i.to(dtype=torch.float64)
        edge_cost = pk * kl_w + pr * ret_w + pb * byt_f
        # B05: conservative per-edge scalarization rounding envelope covering multiplications & additions in FP64!
        edge_scalar_err = 4.0 * eps_f64 * (abs(pk) * kl_w.abs() + abs(pr) * ret_w.abs() + abs(pb) * byt_f.abs())
        pos_inf = torch.full((), float("inf"), device=dev, dtype=torch.float64)
        edge_cost_safe = torch.where(val_b & torch.isfinite(edge_cost), edge_cost, pos_inf)
        edge_scalar_err_safe = torch.where(val_b & torch.isfinite(edge_cost), edge_scalar_err, torch.zeros_like(edge_scalar_err))
        val_b = val_b & torch.isfinite(edge_cost_safe)

        dp_val = torch.full((n_stages + 1, b_cap), float("inf"), device=dev, dtype=torch.float64)
        dp_ok = torch.zeros((n_stages + 1, b_cap), device=dev, dtype=torch.bool)
        dp_val[0, 0] = 0.0
        dp_ok[0, 0] = True

        back_act = torch.zeros((n_stages, b_cap), device=dev, dtype=torch.int64)
        back_src = torch.zeros((n_stages, b_cap), device=dev, dtype=torch.int64)
        b_ar = torch.arange(b_cap, device=dev, dtype=torch.int64).unsqueeze(0).expand(n_act, b_cap)
        a_ar = torch.arange(n_act, device=dev, dtype=torch.int64).unsqueeze(1).expand(n_act, b_cap)
        inf_grid = torch.full((n_act, b_cap), float("inf"), device=dev, dtype=torch.float64)
        big_a = torch.full((n_act, b_cap), n_act, device=dev, dtype=torch.int64)

        for i in range(n_stages):
            cost_i = bin_i[i].unsqueeze(1)  # [A, 1]
            src_b = b_ar - cost_i           # [A, B_cap]
            in_rng = (src_b >= 0) & (src_b < b_cap) & val_b[i].unsqueeze(1)
            src_safe = src_b.clamp(min=0, max=b_cap - 1)
            prev_v = dp_val[i].gather(0, src_safe.reshape(-1)).view(n_act, b_cap)
            prev_ok = dp_ok[i].gather(0, src_safe.reshape(-1)).view(n_act, b_cap)
            e_ok = in_rng & prev_ok
            prop = torch.where(e_ok, prev_v + edge_cost_safe[i].unsqueeze(1), inf_grid)

            best_v = prop.amin(dim=0)  # [B_cap]
            has_any = e_ok.any(dim=0)
            is_min = e_ok & (prop == best_v.unsqueeze(0))
            best_a = torch.where(is_min, a_ar, big_a).amin(dim=0).clamp(max=n_act - 1)
            best_s = (torch.arange(b_cap, device=dev, dtype=torch.int64) - bin_i[i].gather(0, best_a)).clamp(min=0, max=b_cap - 1)

            dp_val[i + 1] = torch.where(has_any, best_v, torch.full_like(best_v, float("inf")))
            dp_ok[i + 1] = has_any
            back_act[i] = best_a
            back_src[i] = best_s

        # Terminal selection: minimum scalarized cost among reachable terminal bins, lowest bin on tie
        b_idx_ar = torch.arange(b_cap, device=dev, dtype=torch.int64)
        term_mask = (b_idx_ar == b_max) if exact_budget_bin else torch.ones((b_cap,), device=dev, dtype=torch.bool)
        term_ok = dp_ok[n_stages] & term_mask
        feasible = term_ok.any()
        term_vals = torch.where(term_ok, dp_val[n_stages], torch.full((b_cap,), float("inf"), device=dev, dtype=torch.float64))
        p_opt = term_vals.amin()
        is_t_min = term_ok & (term_vals == p_opt)
        end_bin = torch.where(is_t_min, b_idx_ar, torch.full_like(b_idx_ar, b_cap)).amin().clamp(max=b_cap - 1)

        # Pure-device traceback (ZERO host syncs!)
        sel_acts = torch.zeros((n_stages,), device=dev, dtype=torch.int64)
        sel_bins = torch.zeros((n_stages + 1,), device=dev, dtype=torch.int64)
        cur_b = end_bin
        sel_bins[n_stages] = cur_b
        for i in range(n_stages - 1, -1, -1):
            a_i = back_act[i].gather(0, cur_b.unsqueeze(0)).squeeze(0)
            s_i = back_src[i].gather(0, cur_b.unsqueeze(0)).squeeze(0)
            sel_acts[i] = a_i
            sel_bins[i] = s_i
            cur_b = s_i

        # Aggregate selected path exact objectives
        stage_ar = torch.arange(n_stages, device=dev, dtype=torch.int64)
        sel_kl = kl_w[stage_ar, sel_acts].sum()
        sel_ret = ret_w[stage_ar, sel_acts].sum()
        sel_byt = byt_i[stage_ar, sel_acts].sum()
        sel_cost = edge_cost_safe[stage_ar, sel_acts].sum()

        # Dual potential verification across ALL feasible transitions (outward-rounded conservative slacks `§2.8`!)
        # Potential V_i(b) = dp_val[i, b] for i < n_stages, and V_{n_stages}(b) = p_opt for all reachable terminal bins.
        eps_max = torch.zeros((), device=dev, dtype=torch.float64)
        zero_f = torch.zeros((), device=dev, dtype=torch.float64)
        for i in range(n_stages):
            cost_i = bin_i[i].unsqueeze(1)
            src_b = b_ar - cost_i
            in_rng = (src_b >= 0) & (src_b < b_cap) & val_b[i].unsqueeze(1)
            src_safe = src_b.clamp(min=0, max=b_cap - 1)
            v_src = dp_val[i].gather(0, src_safe.reshape(-1)).view(n_act, b_cap)
            src_ok = dp_ok[i].gather(0, src_safe.reshape(-1)).view(n_act, b_cap)
            if i + 1 < n_stages:
                v_dst = dp_val[i + 1].unsqueeze(0).expand(n_act, b_cap)
                dst_ok = dp_ok[i + 1].unsqueeze(0).expand(n_act, b_cap)
            else:
                v_dst = p_opt.view(1, 1).expand(n_act, b_cap)
                dst_ok = term_ok.unsqueeze(0).expand(n_act, b_cap)
            e_ok = in_rng & src_ok & dst_ok & feasible
            v_src_s = torch.where(e_ok, v_src, torch.zeros_like(v_src))
            v_dst_s = torch.where(e_ok, v_dst, torch.zeros_like(v_dst))
            c_s = torch.where(e_ok, edge_cost_safe[i].unsqueeze(1), torch.zeros_like(v_src))
            sc_err_s = torch.where(e_ok, edge_scalar_err_safe[i].unsqueeze(1), torch.zeros_like(v_src))
            mag = v_dst_s.abs() + v_src_s.abs() + c_s.abs()
            viol = torch.where(e_ok, ((v_dst_s - v_src_s) - c_s + 4.0 * eps_f64 * mag + sc_err_s).clamp_min(0.0), torch.zeros_like(v_src))
            eps_max = torch.maximum(eps_max, viol.amax())

        # Selected path tightness slack `delta_slack` (including scalarization rounding envelope `B05`!)
        delta_max = torch.zeros((), device=dev, dtype=torch.float64)
        for i in range(n_stages):
            s_i = sel_bins[i].unsqueeze(0)
            d_i = sel_bins[i + 1].unsqueeze(0)
            v_s = dp_val[i].gather(0, s_i).squeeze(0)
            v_d = dp_val[i + 1].gather(0, d_i).squeeze(0) if i + 1 < n_stages else p_opt
            c_i = edge_cost_safe[i].gather(0, sel_acts[i].unsqueeze(0)).squeeze(0)
            sc_err_i = edge_scalar_err_safe[i].gather(0, sel_acts[i].unsqueeze(0)).squeeze(0)
            ok_i = feasible & torch.isfinite(v_s) & torch.isfinite(v_d) & torch.isfinite(c_i)
            v_s_s = torch.where(ok_i, v_s, zero_f)
            v_d_s = torch.where(ok_i, v_d, zero_f)
            c_i_s = torch.where(ok_i, c_i, zero_f)
            mag_i = v_d_s.abs() + v_s_s.abs() + c_i_s.abs()
            d_viol = torch.where(ok_i, (c_i_s - (v_d_s - v_s_s) + 4.0 * eps_f64 * mag_i + sc_err_i).clamp_min(0.0), zero_f)
            delta_max = torch.maximum(delta_max, d_viol)

        cert_gap = torch.where(feasible, float(n_stages) * (eps_max + delta_max), torch.full((), float("inf"), device=dev, dtype=torch.float64))
        return BellmanCertificateV80(
            feasible=feasible,
            selected_actions=sel_acts,
            selected_bins=sel_bins,
            selected_scalar_cost=torch.where(feasible, sel_cost, torch.full((), float("inf"), device=dev, dtype=torch.float64)),
            selected_kl=torch.where(feasible, sel_kl, torch.full((), float("inf"), device=dev, dtype=torch.float64)),
            selected_retrieval=torch.where(feasible, sel_ret, torch.full((), float("inf"), device=dev, dtype=torch.float64)),
            selected_bytes=torch.where(feasible, sel_byt, torch.zeros((), device=dev, dtype=torch.int64)),
            dual_potential_p=torch.where(feasible, p_opt, torch.full((), float("inf"), device=dev, dtype=torch.float64)),
            eps_slack=torch.where(feasible, eps_max, torch.full((), float("inf"), device=dev, dtype=torch.float64)),
            delta_slack=torch.where(feasible, delta_max, torch.full((), float("inf"), device=dev, dtype=torch.float64)),
            certified_gap=cert_gap,
            discretization_exact=discretization_exact,
            unit_bytes=unit_bytes,
            max_bin_rounding_bytes=max_bin_rounding_bytes,
            budget_bins=b_max,
        )


def gpu_pairwise_interaction_bellman_dp_v80(
    stage_cost: Tensor,          # [N_stages, 2] FP64/FP32 (action 0 = convert, action 1 = retain)
    stage_bins: Tensor,          # [N_stages, 2] int64 nonnegative resource bins
    stage_valid: Tensor,         # [N_stages, 2] bool
    budget_bins: int,
    risk_site_indices: Sequence[int],  # <= 8 distinct stage indices participating in pairwise interactions
    interaction_matrix: Tensor,  # [w, w] FP64/FP32 symmetric signed pairwise interactions `I_ij` (`I_ii = 0`)
    *,
    exact_budget_bin: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact pure-GPU `2^w` (`w <= 8`) pairwise-interaction-aware Bellman DP (§2.7, `#666` pure).

    Minimizes `sum_i stage_cost[i, a_i] + sum_{r' < r} I[r', r] * 1[a_{idx(r')}=0] * 1[a_{idx(r)}=0]`
    subject to `sum_i stage_bins[i, a_i] <= budget_bins` (or `== budget_bins` when `exact_budget_bin=True`).
    Returns `(feasible [], selected_actions [N_stages], optimal_cost [])`.
    """
    if stage_cost.ndim != 2 or int(stage_cost.size(1)) != 2:
        raise ValueError("stage_cost must have shape [N_stages, 2]")
    n_stages = int(stage_cost.size(0))
    b_max = _validate_int_strict(budget_bins, "budget_bins", min_val=0)
    b_cap = b_max + 1
    w = len(risk_site_indices)
    if w > 8:
        raise ValueError(f"Exact pairwise interaction DP supports w <= 8 risk sites (got {w})")
    risk_list = [_validate_int_strict(idx, "risk_site_index", min_val=0, max_val=n_stages - 1) for idx in risk_site_indices]
    if len(set(risk_list)) != w:
        raise ValueError("risk_site_indices must contain distinct stage indices")
    if tuple(interaction_matrix.shape) != (w, w):
        raise ValueError(f"Expected interaction_matrix ({w}, {w}), got {tuple(interaction_matrix.shape)}")

    # Map each stage index to its bit position in [0, w) (or -1 if non-risk)
    stage_to_bit = {st: bit for bit, st in enumerate(risk_list)}
    n_masks = 1 << w
    dev = stage_cost.device

    with _no_autocast_ctx(dev):
        cost_w = stage_cost.to(dtype=torch.float64)
        bin_i = stage_bins.to(dtype=torch.int64)
        # B07: fail closed on ANY negative bin entry or nonfinite interaction entry (pure-device, 0 host syncs!)
        no_neg_bins = (bin_i >= 0).all()
        val_b = stage_valid.to(dtype=torch.bool) & torch.isfinite(cost_w) & (bin_i >= 0)
        cost_safe = torch.where(val_b, cost_w, torch.zeros_like(cost_w))
        i_raw = interaction_matrix.to(dtype=torch.float64)
        i_fin = torch.isfinite(i_raw).all()
        i_sym = 0.5 * (i_raw + i_raw.t())
        i_sym = torch.where(torch.isfinite(i_sym), i_sym, torch.zeros_like(i_sym))
        if w > 0:
            i_sym = torch.where(torch.eye(w, device=dev, dtype=torch.bool), torch.zeros_like(i_sym), i_sym)

        # Precompute bit table `[n_masks, w]` on device (ZERO lift_fresh!)
        m_ar = torch.arange(n_masks, device=dev, dtype=torch.int64)
        bit_ar = torch.arange(w, device=dev, dtype=torch.int64)
        bit_mat = ((m_ar.unsqueeze(1) >> bit_ar.unsqueeze(0)) & 1).to(dtype=torch.float64) if w > 0 else torch.zeros((1, 0), device=dev, dtype=torch.float64)

        dp_val = torch.full((n_stages + 1, n_masks, b_cap), float("inf"), device=dev, dtype=torch.float64)
        dp_ok = torch.zeros((n_stages + 1, n_masks, b_cap), device=dev, dtype=torch.bool)
        dp_val[0, 0, 0] = 0.0
        dp_ok[0, 0, 0] = True

        back_act = torch.zeros((n_stages, n_masks, b_cap), device=dev, dtype=torch.int64)
        back_pmask = torch.zeros((n_stages, n_masks, b_cap), device=dev, dtype=torch.int64)
        back_pbin = torch.zeros((n_stages, n_masks, b_cap), device=dev, dtype=torch.int64)

        b_ar = torch.arange(b_cap, device=dev, dtype=torch.int64)
        inf_mb = torch.full((n_masks, b_cap), float("inf"), device=dev, dtype=torch.float64)

        for i in range(n_stages):
            bit = stage_to_bit.get(i, -1)
            # Action 0 (convert) vs Action 1 (retain)
            b0_cost = bin_i[i, 0]
            b1_cost = bin_i[i, 1]
            c0_cost = cost_safe[i, 0]
            c1_cost = cost_safe[i, 1]
            v0_ok = val_b[i, 0]
            v1_ok = val_b[i, 1]

            src_b0 = b_ar - b0_cost
            in_b0 = (src_b0 >= 0) & (src_b0 < b_cap) & v0_ok
            s0_safe = src_b0.clamp(min=0, max=b_cap - 1)

            src_b1 = b_ar - b1_cost
            in_b1 = (src_b1 >= 0) & (src_b1 < b_cap) & v1_ok
            s1_safe = src_b1.clamp(min=0, max=b_cap - 1)

            if bit < 0:
                # Non-risk site: mask unchanged for both actions
                prev0_v = dp_val[i].index_select(1, s0_safe)
                prev0_ok = dp_ok[i].index_select(1, s0_safe) & in_b0.unsqueeze(0)
                cand0 = torch.where(prev0_ok, prev0_v + c0_cost, inf_mb)

                prev1_v = dp_val[i].index_select(1, s1_safe)
                prev1_ok = dp_ok[i].index_select(1, s1_safe) & in_b1.unsqueeze(0)
                cand1 = torch.where(prev1_ok, prev1_v + c1_cost, inf_mb)

                pmask0 = m_ar.unsqueeze(1).expand(n_masks, b_cap)
                pmask1 = pmask0
            else:
                bit_flag = 1 << bit
                has_bit = ((m_ar & bit_flag) != 0)  # [n_masks]
                prev_m_unset = m_ar & (~bit_flag)   # [n_masks]
                # Action 0 sets bit `bit` (only lands in masks with `has_bit == True`, coming from `prev_m_unset`!)
                # Add interaction sum with ALL earlier-processed risk bits already set in `prev_m_unset`!
                # Since each risk bit is only set when its stage is visited, all set bits in `prev_m_unset` are strictly earlier!
                inter_row = i_sym[bit]  # [w]
                inter_delta = (bit_mat[prev_m_unset] * inter_row.unsqueeze(0)).sum(dim=-1)  # [n_masks]
                prev0_v = dp_val[i].index_select(0, prev_m_unset).index_select(1, s0_safe)
                prev0_ok = dp_ok[i].index_select(0, prev_m_unset).index_select(1, s0_safe) & has_bit.unsqueeze(1) & in_b0.unsqueeze(0)
                cand0 = torch.where(prev0_ok, prev0_v + c0_cost + inter_delta.unsqueeze(1), inf_mb)
                pmask0 = prev_m_unset.unsqueeze(1).expand(n_masks, b_cap)

                # Action 1 leaves bit `bit` unset (only lands in masks with `has_bit == False`, coming from `m_ar`!)
                prev1_v = dp_val[i].index_select(1, s1_safe)
                prev1_ok = dp_ok[i].index_select(1, s1_safe) & (~has_bit).unsqueeze(1) & in_b1.unsqueeze(0)
                cand1 = torch.where(prev1_ok, prev1_v + c1_cost, inf_mb)
                pmask1 = m_ar.unsqueeze(1).expand(n_masks, b_cap)

            # Deterministic tie-break: action 0 wins if `prev0_ok & ((~prev1_ok) | (cand0 <= cand1))`
            choose0 = prev0_ok & ((~prev1_ok) | (cand0 <= cand1))
            any_ok = prev0_ok | prev1_ok
            dp_val[i + 1] = torch.where(any_ok, torch.where(choose0, cand0, cand1), inf_mb)
            dp_ok[i + 1] = any_ok
            back_act[i] = torch.where(choose0, torch.zeros_like(pmask0), torch.ones_like(pmask0))
            back_pmask[i] = torch.where(choose0, pmask0, pmask1)
            back_pbin[i] = torch.where(choose0, s0_safe.unsqueeze(0).expand(n_masks, b_cap), s1_safe.unsqueeze(0).expand(n_masks, b_cap))

        # Terminal selection across all `(mask, bin)` states (B07: fail closed on negative bins or nonfinite interactions!)
        term_bmask = (b_ar == b_max) if exact_budget_bin else torch.ones((b_cap,), device=dev, dtype=torch.bool)
        term_ok = dp_ok[n_stages] & term_bmask.unsqueeze(0)
        flat_ok = term_ok.reshape(-1)
        flat_v = torch.where(flat_ok, dp_val[n_stages].reshape(-1), torch.full((n_masks * b_cap,), float("inf"), device=dev, dtype=torch.float64))
        opt_cost = flat_v.amin()
        feasible = term_ok.any() & no_neg_bins & i_fin & torch.isfinite(opt_cost)
        flat_ar = torch.arange(n_masks * b_cap, device=dev, dtype=torch.int64)
        best_flat = torch.where(flat_ok & (flat_v == opt_cost), flat_ar, torch.full_like(flat_ar, n_masks * b_cap)).amin().clamp(max=n_masks * b_cap - 1)
        cur_m = best_flat // b_cap
        cur_b = best_flat % b_cap

        sel_acts = torch.zeros((n_stages,), device=dev, dtype=torch.int64)
        for i in range(n_stages - 1, -1, -1):
            idx = (cur_m * b_cap + cur_b).unsqueeze(0)
            a_i = back_act[i].reshape(-1).gather(0, idx).squeeze(0)
            pm_i = back_pmask[i].reshape(-1).gather(0, idx).squeeze(0)
            pb_i = back_pbin[i].reshape(-1).gather(0, idx).squeeze(0)
            sel_acts[i] = a_i
            cur_m = pm_i
            cur_b = pb_i

        return feasible, sel_acts, torch.where(feasible, opt_cost, torch.full((), float("inf"), device=dev, dtype=torch.float64))


# ============================================================================
# SECTION 8: Scale-Preserving Suffix-Fisher FFN DP, Protected Drift Ridge,
#            Terminal RMSNorm Newton-CG & Out-of-Core 14B Planner (§1.14–§2.12)
# ============================================================================


def scale_preserving_suffix_ffn_scores_v80(
    local_ffn_energy: Tensor,    # [L, K_groups] unnormalized per-layer, per-group SwiGLU energy ||delta h_lg||^2
    suffix_jacobian_sq: Tensor,  # [L] EXACT unnormalized downstream amplification c_l^2 = ||J_{L<-l}||_F^2 (NO Frobenius norm erasure!)
    *,
    protected_answer_energy: Tensor | None = None,  # [L, K_groups] optional answer-span sensitivity
    answer_weight: float = 0.0,
) -> Tensor:
    """Scale-preserving suffix-Fisher FFN removal distortion score (§1.14, F4 fix, `#666` pure).

    Strictly preserves inter-layer depth amplification `c_l^2` (scaling layer `l`'s downstream
    Jacobian by `10x` multiplies `suffix_jacobian_sq[l]` and the FFN score by EXACTLY `100x` —
    fixing the Frobenius-normalization scale-erasure bug `F4` / `FT66` / `FT71`!).
    """
    if local_ffn_energy.ndim != 2 or suffix_jacobian_sq.ndim != 1:
        raise ValueError("Expected local_ffn_energy [L, K] and suffix_jacobian_sq [L]")
    if int(local_ffn_energy.size(0)) != int(suffix_jacobian_sq.size(0)):
        raise ValueError("Layer count mismatch between local_ffn_energy and suffix_jacobian_sq")
    aw = _validate_float_strict(answer_weight, "answer_weight", min_val=0.0)
    with _no_autocast_ctx(local_ffn_energy.device):
        e_loc = local_ffn_energy.to(dtype=torch.float64).clamp_min(0.0)
        c2 = suffix_jacobian_sq.to(device=local_ffn_energy.device, dtype=torch.float64).clamp_min(0.0).unsqueeze(1)
        score = c2 * e_loc
        if protected_answer_energy is not None and aw > 0.0:
            if tuple(protected_answer_energy.shape) != tuple(local_ffn_energy.shape):
                raise ValueError("protected_answer_energy shape mismatch")
            score = score + aw * c2 * protected_answer_energy.to(device=local_ffn_energy.device, dtype=torch.float64).clamp_min(0.0)
        return score


def sequential_eta_adaptive_protected_ridge_v80(
    x_act: Tensor,            # [N, A] student layer inputs (pre-o_proj or pre-W_down)
    w_orig: Tensor,           # [D_out, A] original linear projection weight
    e_local_err: Tensor,      # [N, D_out] local operator error (y_T - X W_orig^T)
    d_incoming_drift: Tensor, # [N, D_out] incoming residual drift (h_T - h_S)
    *,
    eta_grid: Sequence[float] = _DEFAULT_ETA_GRID,
    mu_grid: Sequence[float] = _DEFAULT_MU_GRID,
    protected_b: Tensor | None = None,   # [K_prot, D_out] protected answer-subspace constraints (B * delta_W = 0, FT34!)
    protected_nu: float = 1e-6,          # Retained for API compatibility; exact MGS projector is scale-invariant (`B08`)!
    protected_leak_tol: float = 1e-6,    # B08: Max allowed orthonormal protected-nullspace leak AFTER deployment cast!
    use_dual: bool | None = None,        # Automatically uses Woodbury dual when A > N (§2.12!)
    x_val: Tensor | None = None,         # [N_val, A] optional held-out validation inputs (`B15`)
    e_val: Tensor | None = None,         # [N_val, D_out] optional held-out local error
    d_val: Tensor | None = None,         # [N_val, D_out] optional held-out incoming drift
    protected_x_val: Tensor | None = None,  # [N_p, A] optional protected validation inputs (`B09`)
    protected_e_val: Tensor | None = None,  # [N_p, D_out] optional protected validation local error
    protected_d_val: Tensor | None = None,  # [N_p, D_out] optional protected validation drift
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Pure-GPU sequential `eta`-adaptive drift-absorbing ridge with scale-invariant protected projection & deploy-dtype replay (`B08`/`B09`/`B15`, `#666` pure).

    - Solves `Delta W^T = (X^T X + mu I)^{-1} X^T (E + eta D)` (or exact dual `X^T (X X^T + mu I)^{-1} (E + eta D)`
      when `A > N`) purely on device (ZERO `linalg_*`).
    - Builds an exact scale-invariant orthonormal basis of `rowspan(B)` via 2-pass re-orthogonalized Modified
      Gram-Schmidt so `B @ P == 0` holds regardless of row scaling (`0.001x`), duplicate/singular rows, and
      fails closed (keeps incumbent, accepts nothing) on nonfinite `protected_b` (`B08`).
    - Casts EVERY candidate `(w_orig + dw)` to `w_orig.dtype` BEFORE evaluating validation loss and protected
      constraints (`B09`), guaranteeing ZERO post-cast BF16/FP16 regressions!
    - Selects `(eta*, mu*)` on held-out `(x_val, e_val, d_val)` when supplied (`B15`).
    Returns `(w_new [D_out, A], best_eta [], best_mu [], before_frob_sq [], after_frob_sq [])`.
    """
    if x_act.ndim != 2 or w_orig.ndim != 2 or e_local_err.ndim != 2 or d_incoming_drift.ndim != 2:
        raise ValueError("Expected 2D matrices for ridge solve")
    n_tok, a_dim = int(x_act.size(0)), int(x_act.size(1))
    d_out = int(w_orig.size(0))
    if int(w_orig.size(1)) != a_dim or tuple(e_local_err.shape) != (n_tok, d_out) or tuple(d_incoming_drift.shape) != (n_tok, d_out):
        raise ValueError("Incompatible shapes for sequential_eta_adaptive_protected_ridge_v80")
    if (x_val is None) != (e_val is None) or (x_val is None) != (d_val is None):
        raise ValueError("x_val, e_val, d_val must either all be provided or all be None")
    if (protected_x_val is None) != (protected_e_val is None) or (protected_x_val is None) != (protected_d_val is None):
        raise ValueError("protected_x_val, protected_e_val, protected_d_val must either all be provided or all be None")
    dev = x_act.device
    orig_dt = w_orig.dtype
    etas = tuple(_validate_float_strict(e, "eta") for e in eta_grid)
    mus = tuple(_validate_float_strict(m, "mu", min_val=1e-12) for m in mu_grid)
    _validate_float_strict(protected_nu, "protected_nu", min_val=0.0)
    prot_leak_tol = _validate_float_strict(protected_leak_tol, "protected_leak_tol", min_val=0.0)
    if not etas or not mus:
        raise ValueError("eta_grid and mu_grid must be nonempty")

    dual_mode = (a_dim > n_tok) if use_dual is None else bool(use_dual)

    with _no_autocast_ctx(dev):
        x_w = x_act.to(dtype=torch.float64)
        w_w = w_orig.to(dtype=torch.float64)
        e_w = e_local_err.to(dtype=torch.float64)
        d_w = d_incoming_drift.to(dtype=torch.float64)

        if x_val is not None and e_val is not None and d_val is not None:
            xv_w = x_val.to(device=dev, dtype=torch.float64)
            ev_w = e_val.to(device=dev, dtype=torch.float64)
            dv_w = d_val.to(device=dev, dtype=torch.float64)
            if xv_w.ndim != 2 or int(xv_w.size(1)) != a_dim or tuple(ev_w.shape) != (int(xv_w.size(0)), d_out) or tuple(dv_w.shape) != (int(xv_w.size(0)), d_out):
                raise ValueError("Incompatible held-out validation shapes")
        else:
            xv_w, ev_w, dv_w = x_w, e_w, d_w

        has_prot_val = protected_x_val is not None and protected_e_val is not None and protected_d_val is not None
        if has_prot_val:
            px_w = protected_x_val.to(device=dev, dtype=torch.float64)  # type: ignore[union-attr]
            pe_w = protected_e_val.to(device=dev, dtype=torch.float64)  # type: ignore[union-attr]
            pd_w = protected_d_val.to(device=dev, dtype=torch.float64)  # type: ignore[union-attr]
            if px_w.ndim != 2 or int(px_w.size(1)) != a_dim or tuple(pe_w.shape) != (int(px_w.size(0)), d_out) or tuple(pd_w.shape) != (int(px_w.size(0)), d_out):
                raise ValueError("Incompatible protected validation shapes")
            prot_val_tgt = pe_w + pd_w
            prot_val_before = (prot_val_tgt * prot_val_tgt).sum()
        else:
            px_w = x_w
            prot_val_tgt = e_w
            prot_val_before = torch.zeros((), device=dev, dtype=torch.float64)

        # B08: Scale-invariant 2-pass Modified Gram-Schmidt orthonormal projector P = I - Q^T Q (`FT34`, ZERO linalg_*!)
        # Scaling B by 0.001x or duplicating rows yields EXACTLY the same ker(B) projector; nonfinite B fails closed!
        proj_p: Tensor | None = None
        q_prot_mat: Tensor | None = None
        proj_ok = torch.ones((), device=dev, dtype=torch.bool)
        if protected_b is not None and int(protected_b.size(0)) > 0:
            if protected_b.ndim != 2 or int(protected_b.size(1)) != d_out:
                raise ValueError(f"protected_b must have shape [K, {d_out}], got {tuple(protected_b.shape)}")
            b_m = protected_b.to(device=dev, dtype=torch.float64)
            b_fin = torch.isfinite(b_m).all()
            b_safe = torch.where(torch.isfinite(b_m), b_m, torch.zeros_like(b_m))
            k_p = int(b_safe.size(0))
            eye_d = torch.eye(d_out, device=dev, dtype=torch.float64)
            q_rows: list[Tensor] = []
            for ri in range(k_p):
                v_row = b_safe[ri]
                r_norm0 = torch.sqrt((v_row * v_row).sum())
                # Normalize row FIRST so scaling any constraint row by 1e-6 or 1e6 leaves nullspace invariant!
                v_unit = torch.where(r_norm0 > 0.0, v_row / r_norm0.clamp_min(1e-300), torch.zeros_like(v_row))
                for _ in range(2):
                    for q_prev in q_rows:
                        v_unit = v_unit - (v_unit * q_prev).sum() * q_prev
                nv = torch.sqrt((v_unit * v_unit).sum())
                q_cur = torch.where(nv > 1e-12, v_unit / nv.clamp_min(1e-300), torch.zeros_like(v_unit))
                q_rows.append(q_cur)
            q_prot_mat = torch.stack(q_rows, dim=0)  # [K_p, D_out]
            proj_p = eye_d - q_prot_mat.t() @ q_prot_mat
            proj_ok = b_fin & torch.isfinite(proj_p).all()

        # Precompute Gram matrix ONCE on training inputs
        inputs_ok = torch.isfinite(x_w).all() & torch.isfinite(w_w).all() & torch.isfinite(e_w).all() & torch.isfinite(d_w).all()
        if dual_mode:
            gram = x_w @ x_w.t()  # [N, N]
            eye_g = torch.eye(n_tok, device=dev, dtype=torch.float64)
        else:
            gram = x_w.t() @ x_w  # [A, A]
            eye_g = torch.eye(a_dim, device=dev, dtype=torch.float64)
            xte = x_w.t() @ e_w   # [A, D_out]
            xtd = x_w.t() @ d_w   # [A, D_out]

        # Evaluate target = E + D on held-out validation split (`ridge_outgoing_drift_contraction`)
        val_tgt = ev_w + dv_w
        before_sq = (val_tgt * val_tgt).sum()
        best_loss = before_sq
        w_best_deploy = w_orig.detach().clone()
        best_eta = torch.zeros((), device=dev, dtype=torch.float64)
        best_mu = torch.full((), mus[0], device=dev, dtype=torch.float64)

        for mu_val in mus:
            a_sys = gram + mu_val * eye_g
            if dual_mode:
                rhs_ed = torch.cat((e_w, d_w), dim=1)  # [N, 2*D_out]
                sol_ed, ok_s = _pure_spd_cholesky_solve_device_f64(a_sys, rhs_ed)
                dw_e_t = x_w.t() @ sol_ed[:, :d_out]   # [A, D_out]
                dw_d_t = x_w.t() @ sol_ed[:, d_out:]   # [A, D_out]
            else:
                rhs_ed = torch.cat((xte, xtd), dim=1)  # [A, 2*D_out]
                sol_ed, ok_s = _pure_spd_cholesky_solve_device_f64(a_sys, rhs_ed)
                dw_e_t = sol_ed[:, :d_out]
                dw_d_t = sol_ed[:, d_out:]

            for eta_val in etas:
                dw_cand = (dw_e_t + eta_val * dw_d_t).t()  # [D_out, A]
                if proj_p is not None:
                    dw_cand = proj_p @ dw_cand
                # B09: Cast to ACTUAL deployment dtype BEFORE scoring acceptance (0 post-cast regressions!)
                w_cand_deploy = (w_w + dw_cand).to(dtype=orig_dt)
                dw_deploy_f64 = w_cand_deploy.to(dtype=torch.float64) - w_w
                # B08: Verify protected linear constraint `Q_prot @ dw_deploy == 0` AFTER casting to orig_dt!
                if q_prot_mat is not None:
                    leak_deploy = (q_prot_mat @ dw_deploy_f64).abs().amax()
                    b_leak_ok = torch.isfinite(leak_deploy) & (leak_deploy <= prot_leak_tol)
                else:
                    b_leak_ok = torch.ones((), device=dev, dtype=torch.bool)
                res_val = val_tgt - xv_w @ dw_deploy_f64.t()
                cand_loss = (res_val * res_val).sum()
                if has_prot_val:
                    res_p = prot_val_tgt - px_w @ dw_deploy_f64.t()
                    p_loss = (res_p * res_p).sum()
                    p_ok = torch.isfinite(p_loss) & (p_loss <= prot_val_before)
                else:
                    p_ok = torch.ones((), device=dev, dtype=torch.bool)
                better = inputs_ok & ok_s & proj_ok & b_leak_ok & p_ok & torch.isfinite(cand_loss) & (cand_loss < best_loss)
                best_loss = torch.where(better, cand_loss, best_loss)
                w_best_deploy = torch.where(better, w_cand_deploy, w_best_deploy)
                best_eta = torch.where(better, torch.full((), eta_val, device=dev, dtype=torch.float64), best_eta)
                best_mu = torch.where(better, torch.full((), mu_val, device=dev, dtype=torch.float64), best_mu)

        return w_best_deploy, best_eta, best_mu, before_sq, best_loss


def coupled_protected_rollback_gate_v80(
    kl_old: float,
    kl_new: float,
    protected_old: float,
    protected_new: float,
    *,
    protected_tol: float = 0.0,
) -> tuple[bool, float, float]:
    """Strict coupled rollback gate (`FT36`/`FT65`, F5 fix): accept ONLY if `kl_new < kl_old` AND `protected_new <= protected_old + tol`."""
    ko = _validate_float_strict(kl_old, "kl_old")
    kn = _validate_float_strict(kl_new, "kl_new")
    po = _validate_float_strict(protected_old, "protected_old")
    pn = _validate_float_strict(protected_new, "protected_new")
    pt = _validate_float_strict(protected_tol, "protected_tol", min_val=0.0)
    accept = (kn < ko) and (pn <= po + pt)
    return (accept, kn if accept else ko, pn if accept else po)


def streamed_terminal_rmsnorm_newton_cg_v80(
    teacher_hidden_normed: Tensor,  # [N, D] teacher post-final-RMSNorm hidden states
    student_hidden_pre: Tensor,     # [N, D] student pre-final-RMSNorm hidden states
    gamma_init: Tensor,             # [D] initial RMSNorm gain
    teacher_head_w: Tensor,         # [V, D]
    student_head_w: Tensor | None = None,
    *,
    rmsnorm_eps: float = 1e-6,
    mu: float = 1e-2,
    newton_steps: int = 3,
    cg_iters: int = 16,
    vocab_chunk_size: int = 8192,
    protected_token_mask: Tensor | None = None,  # [N] optional answer-span protection mask
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pure-GPU streamed terminal RMSNorm Newton-CG optimizer (§2.11, ZERO `[N, V]` alloc, ZERO `linalg_*`, `#666` pure).

    Computes exact streamed gradient `g = mean(u_t * W^T (q_t - p_t)) + mu (gamma - gamma_0)` and
    exact Gauss-Newton Hessian-vector product `H v = mean(u_t * W^T [q_t * (a_t - E_{q_t}[a_t])]) + mu v`,
    solving each Newton step with pure-GPU CG and applying strict coupled acceptance on `(overall_kl, protected_kl)`!
    Returns `(gamma_best [D], kl_before [], kl_after [], accepted [] bool)`.
    """
    n_tok, d_m = int(student_hidden_pre.size(0)), int(student_hidden_pre.size(1))
    dev = student_hidden_pre.device
    orig_dt = gamma_init.dtype
    s_head = teacher_head_w if student_head_w is None else student_head_w
    v_size = int(teacher_head_w.size(0))
    # B16: unconditionally enforce strict `< V` vocab chunk (when V > 1) so `[N, V]` is NEVER materialized!
    v_chk_raw = _validate_int_strict(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    v_chk = min(v_chk_raw, max(1, v_size - 1)) if v_size > 1 else 1
    n_steps = _validate_int_strict(newton_steps, "newton_steps", min_val=1, max_val=32)
    c_iters = _validate_int_strict(cg_iters, "cg_iters", min_val=1, max_val=64)
    mu_f = _validate_float_strict(mu, "mu", min_val=1e-12)

    with _no_autocast_ctx(dev):
        th = teacher_hidden_normed.to(dtype=torch.float64)
        sh_pre = student_hidden_pre.to(dtype=torch.float64)
        rms = torch.sqrt((sh_pre * sh_pre).mean(dim=-1, keepdim=True) + rmsnorm_eps)
        u_mat = sh_pre / rms  # [N, D]
        g_best_deploy = gamma_init.detach().clone()
        g0 = g_best_deploy.to(dtype=torch.float64)
        g_cur = g0.clone()

        kl_before, kl_tok_0 = streamed_terminal_kl_from_hidden_v80(
            th, u_mat * g_cur.unsqueeze(0), teacher_head_w, s_head, vocab_chunk_size=v_chk
        )
        if protected_token_mask is not None:
            pm = protected_token_mask.to(device=dev, dtype=torch.float64).clamp_min(0.0)
            pm_sum = pm.sum().clamp_min(1e-30)
            prot_best = (kl_tok_0 * pm).sum() / pm_sum
        else:
            pm = None
            pm_sum = torch.ones((), device=dev, dtype=torch.float64)
            prot_best = torch.zeros((), device=dev, dtype=torch.float64)

        kl_best = kl_before
        accepted_any = torch.zeros((), device=dev, dtype=torch.bool)

        # Precompute teacher online LSE once
        mt = torch.full((n_tok,), float("-inf"), device=dev, dtype=torch.float64)
        zt = torch.zeros((n_tok,), device=dev, dtype=torch.float64)
        for v0 in range(0, v_size, v_chk):
            v1 = min(v_size, v0 + v_chk)
            zt_b = th @ teacher_head_w[v0:v1].to(dtype=torch.float64).t()
            mb = zt_b.amax(dim=-1)
            mn = torch.maximum(mt, mb)
            zt = zt * torch.where(zt > 0.0, torch.exp(mt - mn), torch.zeros_like(mn)) + torch.exp(zt_b - mn.unsqueeze(-1)).sum(dim=-1)
            mt = mn
        lse_t = mt + torch.log(zt.clamp_min(1e-300))

        inv_n = 1.0 / float(max(1, n_tok))
        for _ in range(n_steps):
            h_cur = u_mat * g_cur.unsqueeze(0)
            ms = torch.full((n_tok,), float("-inf"), device=dev, dtype=torch.float64)
            zs = torch.zeros((n_tok,), device=dev, dtype=torch.float64)
            for v0 in range(0, v_size, v_chk):
                v1 = min(v_size, v0 + v_chk)
                zs_b = h_cur @ s_head[v0:v1].to(dtype=torch.float64).t()
                mb = zs_b.amax(dim=-1)
                mn = torch.maximum(ms, mb)
                zs = zs * torch.where(zs > 0.0, torch.exp(ms - mn), torch.zeros_like(mn)) + torch.exp(zs_b - mn.unsqueeze(-1)).sum(dim=-1)
                ms = mn
            lse_s = ms + torch.log(zs.clamp_min(1e-300))

            # Streamed gradient: mean(u_t * W^T (q_t - p_t)) + mu * (g_cur - g0)
            grad = mu_f * (g_cur - g0)
            for v0 in range(0, v_size, v_chk):
                v1 = min(v_size, v0 + v_chk)
                wt = teacher_head_w[v0:v1].to(dtype=torch.float64)
                ws = s_head[v0:v1].to(dtype=torch.float64)
                pt = torch.exp(th @ wt.t() - lse_t.unsqueeze(-1))
                qt = torch.exp(h_cur @ ws.t() - lse_s.unsqueeze(-1))
                diff_h = (qt - pt) @ ws  # [N, D]
                grad = grad + inv_n * (u_mat * diff_h).sum(dim=0)

            def _hvp(v_col: Tensor) -> Tensor:
                # v_col: [D, 1]
                v_vec = v_col.squeeze(-1)
                uv = u_mat * v_vec.unsqueeze(0)  # [N, D]
                ea = torch.zeros((n_tok,), device=dev, dtype=torch.float64)
                for v0 in range(0, v_size, v_chk):
                    v1 = min(v_size, v0 + v_chk)
                    ws = s_head[v0:v1].to(dtype=torch.float64)
                    qt = torch.exp(h_cur @ ws.t() - lse_s.unsqueeze(-1))
                    a_blk = uv @ ws.t()
                    ea = ea + (qt * a_blk).sum(dim=-1)
                out_v = mu_f * v_vec
                for v0 in range(0, v_size, v_chk):
                    v1 = min(v_size, v0 + v_chk)
                    ws = s_head[v0:v1].to(dtype=torch.float64)
                    qt = torch.exp(h_cur @ ws.t() - lse_s.unsqueeze(-1))
                    a_blk = uv @ ws.t()
                    q_cent = qt * (a_blk - ea.unsqueeze(-1))
                    out_v = out_v + inv_n * (u_mat * (q_cent @ ws)).sum(dim=0)
                return out_v.unsqueeze(-1)

            step_col, cg_ok = _pure_spd_cg_solve_device_f64(_hvp, (-grad).unsqueeze(-1), max_iters=c_iters, tol=1e-8)
            step_vec = step_col.squeeze(-1)

            # B09: Backtracking line search replays ACTUAL deployment-dtype cast gain BEFORE accepting (0 post-cast regressions!)
            for alpha_ls in (1.0, 0.5, 0.25):
                g_try_deploy = (g_cur + alpha_ls * step_vec).to(dtype=orig_dt)
                g_try_f64 = g_try_deploy.to(dtype=torch.float64)
                kl_try, kl_tok_try = streamed_terminal_kl_from_hidden_v80(
                    th, u_mat * g_try_f64.unsqueeze(0), teacher_head_w, s_head, vocab_chunk_size=v_chk
                )
                if pm is not None:
                    prot_try = (kl_tok_try * pm).sum() / pm_sum
                    prot_ok = torch.isfinite(prot_try) & (prot_try <= prot_best)
                else:
                    prot_try = prot_best
                    prot_ok = torch.ones((), device=dev, dtype=torch.bool)
                ok_try = cg_ok.squeeze() & torch.isfinite(kl_try) & (kl_try < kl_best) & prot_ok
                kl_best = torch.where(ok_try, kl_try, kl_best)
                prot_best = torch.where(ok_try, prot_try, prot_best)
                g_best_deploy = torch.where(ok_try, g_try_deploy, g_best_deploy)
                accepted_any = accepted_any | ok_try
            g_cur = g_best_deploy.to(dtype=torch.float64)

        return g_best_deploy, kl_before, kl_best, accepted_any


def plan_out_of_core_14b_residency_v80(
    *,
    model_params: int = QWEN25_14B_PARAMS_EXACT,
    d_model: int = QWEN25_14B_HIDDEN_DIM,
    n_layers: int = 48,
    n_cal_tokens: int = 4096,
    gpu_budget_bytes: int = 20 * (1024**3),
    weight_elem_bytes: int = 2,
    act_elem_bytes: int = 2,
    vocab_tile_bytes: int = 512 * (1024**2),
    scratch_bytes: int = 2 * (1024**3),
) -> dict[str, Any]:
    """Exact 2-slot Out-of-Core GPU residency & candidate-batching planner for Qwen2.5-14B (§2.12, `#39`)."""
    p_tot = _validate_int_strict(model_params, "model_params", min_val=1)
    d = _validate_int_strict(d_model, "d_model", min_val=1)
    L = _validate_int_strict(n_layers, "n_layers", min_val=1)
    n_cal = _validate_int_strict(n_cal_tokens, "n_cal_tokens", min_val=1)
    b_gpu = _validate_int_strict(gpu_budget_bytes, "gpu_budget_bytes", min_val=1024**2)
    wb = _validate_int_strict(weight_elem_bytes, "weight_elem_bytes", min_val=1)
    ab = _validate_int_strict(act_elem_bytes, "act_elem_bytes", min_val=1)

    total_weight_bytes = p_tot * wb  # 29,540,067,328 B for Qwen2.5-14B BF16!
    per_layer_weight_bytes = total_weight_bytes // L
    # Double-buffered 2-input + 2-output layer weight slots (OOC61–OOC65!)
    weight_slots_bytes = 4 * per_layer_weight_bytes
    frame_bytes = n_cal * d * ab  # 41,943,040 B at N=4096, d=5120, BF16!
    act_frames_bytes = 4 * frame_bytes  # teacher + student double buffer
    gram_bytes = n_cal * n_cal * 8  # Dual [N, N] FP64 Gram when a >> N!
    fixed_bytes = weight_slots_bytes + act_frames_bytes + gram_bytes + vocab_tile_bytes + scratch_bytes
    headroom = max(0, b_gpu - fixed_bytes)
    per_cand_ws = max(1, 2 * frame_bytes)
    max_active_candidates = headroom // per_cand_ws
    return {
        "model_params": p_tot,
        "total_weight_bytes": total_weight_bytes,
        "exceeds_gpu_budget_resident": total_weight_bytes > b_gpu,
        "per_layer_weight_bytes": per_layer_weight_bytes,
        "weight_slots_4slot_bytes": weight_slots_bytes,
        "frame_bytes": frame_bytes,
        "dual_gram_fp64_bytes": gram_bytes,
        "fixed_residency_bytes": fixed_bytes,
        "gpu_budget_bytes": b_gpu,
        "fits_2slot_out_of_core": fixed_bytes <= b_gpu,
        "max_active_candidates": max_active_candidates,
        "use_dual_ridge_when_ffn_gt_n_cal": True,
    }


# ============================================================================
# SECTION 9: HF Intra-Layer Split Wrapper, 3-Probe Diagnostic Suite,
#            R0->R4 Hillclimber, 4-Dtype FakeCUDA Purity Audit & CLI
# ============================================================================


def _extract_key_valid_mask_2d_v80(attention_mask: Any, bsz: int, q_len: int) -> Tensor | None:
    """Validate and convert compact 2D `[B, K]` HF `attention_mask` into bool `[B, K]` (fail-closed on 4D/quadratic)."""
    if attention_mask is None:
        return None
    if not isinstance(attention_mask, Tensor):
        raise ValueError(f"attention_mask must be None or a 2D Tensor, got {type(attention_mask).__name__}")
    if attention_mask.ndim != 2:
        raise ValueError(
            f"Unsupported {attention_mask.ndim}D attention_mask (shape {tuple(attention_mask.shape)}): "
            "only None or compact 2D [B, K] masks are supported (quadratic [B, 1, T, T] masks rejected fail-closed)."
        )
    if tuple(attention_mask.shape) != (bsz, q_len):
        raise ValueError(f"2D attention_mask shape {tuple(attention_mask.shape)} != expected ({bsz}, {q_len})")
    return attention_mask if attention_mask.dtype == torch.bool else (attention_mask != 0)


def _compact_mask_pre_hook_v80(
    mod: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """Bypass HF's quadratic `[B, 1, T, T]` `create_causal_mask` by forwarding compact 2D masks in a layer-type dict."""
    layer_types = getattr(getattr(mod, "config", None), "layer_types", None)
    if not layer_types:
        return None
    new_kwargs = dict(kwargs)
    has_kw_am = "attention_mask" in new_kwargs
    am = new_kwargs["attention_mask"] if has_kw_am else (args[1] if len(args) >= 2 else None)
    if isinstance(am, dict):
        return None
    if am is not None and (not isinstance(am, Tensor) or am.ndim != 2):
        raise ValueError(
            f"Unsupported attention_mask ({type(am).__name__}, ndim={getattr(am, 'ndim', None)}): "
            "only None or compact 2D [B, K] masks are supported."
        )
    mapping = {lt: am for lt in set(layer_types)}
    if has_kw_am or len(args) < 2:
        new_kwargs["attention_mask"] = mapping
        return args, new_kwargs
    return args[:1] + (mapping,) + args[2:], new_kwargs


def _remove_compact_mask_hook_v80(text_mod: nn.Module) -> None:
    handle = getattr(text_mod, "_chord_d2h_v80_mask_hook", None)
    if handle is not None:
        try:
            handle.remove()
        except Exception:
            pass
        delattr(text_mod, "_chord_d2h_v80_mask_hook")


def _validate_hf_full_attn_layer_v80(
    text_mod: nn.Module,
    layer: nn.Module,
    layer_idx: int,
    group_specs: Sequence[GroupRoutingSpecV80],
) -> tuple[nn.Module, int, int, int]:
    """Validate exact ungated full-attention geometry BEFORE installing wrapper (`B11` fail-closed)."""
    cfg = getattr(text_mod, "config", None)
    layer_types = getattr(cfg, "layer_types", None)
    if layer_types is not None and layer_idx < len(layer_types):
        lt = str(layer_types[layer_idx])
        if lt != "full_attention":
            raise ValueError(
                f"Layer {layer_idx}: unsupported attention layer_type={lt!r} "
                "(only standard ungated 'full_attention' layers are supported; sliding/linear attention rejected fail-closed)"
            )
    layer_attn_type = getattr(layer, "attention_type", None)
    if layer_attn_type is not None and str(layer_attn_type) != "full_attention":
        raise ValueError(f"Layer {layer_idx}: unsupported layer.attention_type={layer_attn_type!r}")
    if not hasattr(layer, "self_attn") or layer.self_attn is None:
        raise ValueError(f"Layer {layer_idx}: missing self_attn module (hybrid/linear layer unsupported)")
    orig = layer.self_attn
    if isinstance(orig, IntraLayerSplitHFAttentionWrapperV80):
        orig = orig.orig_attn
    if getattr(orig, "sliding_window", None) is not None:
        raise ValueError(f"Layer {layer_idx}: sliding_window attention ({orig.sliding_window}) is unsupported")
    for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if not hasattr(orig, proj_name) or getattr(orig, proj_name) is None:
            raise ValueError(f"Layer {layer_idx}: self_attn missing required projection {proj_name!r}")
    q_out = int(orig.q_proj.out_features)
    k_out = int(orig.k_proj.out_features)
    v_out = int(orig.v_proj.out_features)
    o_in = int(orig.o_proj.in_features)
    if q_out != o_in:
        raise ValueError(
            f"Layer {layer_idx}: gated/mismatched q_proj.out_features ({q_out}) != o_proj.in_features ({o_in}) "
            "(gated full-attention architectures like Qwen3.5 full-attn require dedicated gated wrapper)"
        )
    if k_out != v_out:
        raise ValueError(f"Layer {layer_idx}: k_proj.out_features ({k_out}) != v_proj.out_features ({v_out})")
    head_dim = int(getattr(orig, "head_dim", 0))
    if head_dim <= 0:
        n_h_attr = int(getattr(orig, "num_heads", getattr(cfg, "num_attention_heads", 0)))
        if n_h_attr <= 0 or q_out % n_h_attr != 0:
            raise ValueError(f"Layer {layer_idx}: cannot determine valid head_dim (q_out={q_out}, num_heads={n_h_attr})")
        head_dim = q_out // n_h_attr
    if q_out % head_dim != 0 or k_out % head_dim != 0:
        raise ValueError(f"Layer {layer_idx}: projection dims ({q_out}, {k_out}) not divisible by head_dim={head_dim}")
    num_heads = q_out // head_dim
    num_kv_heads = k_out // head_dim
    if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise ValueError(f"Layer {layer_idx}: invalid GQA ratio num_heads={num_heads}, num_kv_heads={num_kv_heads}")
    if len(group_specs) != num_kv_heads:
        raise ValueError(f"Layer {layer_idx}: expected {num_kv_heads} group_specs, got {len(group_specs)}")
    orig_scaling = getattr(orig, "scaling", None)
    if orig_scaling is not None and abs(float(orig_scaling) - (1.0 / math.sqrt(float(head_dim)))) > 1e-6:
        raise ValueError(f"Layer {layer_idx}: unsupported attention scaling={orig_scaling} (expected 1/sqrt({head_dim}))")
    return orig, head_dim, num_heads, num_kv_heads


class IntraLayerSplitHFAttentionWrapperV80(nn.Module):
    """Non-invasive HF self-attention wrapper applying exact per-KV-group routing specs (`F2` single source of truth!)."""

    def __init__(
        self,
        orig_attn: nn.Module,
        layer_idx: int,
        group_specs: Sequence[GroupRoutingSpecV80],
        *,
        design_d_params: Sequence[DesignDRankPParamsV80 | None] | None = None,
        query_tile: int = 64,
    ) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_idx = layer_idx
        self.group_specs = tuple(group_specs)
        self.design_d_params = None if design_d_params is None else tuple(design_d_params)
        self.query_tile = _validate_int_strict(query_tile, "query_tile", min_val=1)
        # B06: Fail closed upfront if any supplied DesignDRankPParamsV80 mismatches its GroupRoutingSpecV80!
        if self.design_d_params is not None:
            if len(self.design_d_params) != len(self.group_specs):
                raise ValueError(
                    f"Layer {layer_idx}: design_d_params len ({len(self.design_d_params)}) != group_specs len ({len(self.group_specs)})"
                )
            for g_i, (spec, p_g) in enumerate(zip(self.group_specs, self.design_d_params)):
                if spec.op_mode == "design_d" and p_g is not None:
                    if (
                        p_g.window_size != spec.window_size
                        or p_g.sink_tokens != spec.sink_tokens
                        or p_g.write_rank != spec.write_rank
                    ):
                        raise ValueError(
                            f"Layer {layer_idx} group {g_i}: Design-D param mismatch vs routing spec (`B06`): "
                            f"params(W={p_g.window_size}, S={p_g.sink_tokens}, P={p_g.write_rank}) != "
                            f"spec(W={spec.window_size}, S={spec.sink_tokens}, P={spec.write_rank})"
                        )

    @staticmethod
    def _apply_rotary_pos_emb(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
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

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        attention_mask: Tensor | None = None,
        past_key_values: Any = None,
        past_key_value: Any = None,
        cache: Any = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, None]:
        orig = self.orig_attn
        bsz, q_len, _ = hidden_states.shape
        head_dim = int(getattr(orig, "head_dim", int(orig.q_proj.out_features) // int(getattr(orig, "num_heads", 1))))
        num_heads = int(orig.q_proj.out_features) // head_dim
        num_kv_heads = int(orig.k_proj.out_features) // head_dim
        if len(self.group_specs) != num_kv_heads:
            raise ValueError(
                f"Layer {self.layer_idx}: expected {num_kv_heads} group_specs, got {len(self.group_specs)}"
            )
        # B11: Fail closed on non-standard attention scaling OR ANY cache/use_cache=True call!
        orig_scaling = getattr(orig, "scaling", None)
        if orig_scaling is not None and abs(float(orig_scaling) - (1.0 / math.sqrt(float(head_dim)))) > 1e-6:
            raise ValueError(f"Unsupported attention scaling={orig_scaling} (expected 1/sqrt({head_dim}))")
        hf_cache = cache if cache is not None else (past_key_values if past_key_values is not None else past_key_value)
        if hf_cache is not None or bool(use_cache):
            raise ValueError("IntraLayerSplitHFAttentionWrapperV80 requires use_cache=False and cache=None (prefill/diagnostic path)")
        kv_mask = _extract_key_valid_mask_2d_v80(attention_mask, bsz, q_len)

        q = orig.q_proj(hidden_states).view(bsz, q_len, num_heads, head_dim)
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

        attn_out = intra_layer_group_split_attention_v80(
            q_in,
            k_in,
            v_in,
            self.group_specs,
            design_d_params_per_group=self.design_d_params,
            key_valid_mask=kv_mask,
            query_tile=self.query_tile,
        )
        proj = orig.o_proj(attn_out.reshape(bsz, q_len, num_heads * head_dim))
        return proj, None


def _resolve_hf_layers_v80(model: nn.Module) -> tuple[nn.Module, nn.ModuleList]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model, model.model.layers
    if hasattr(model, "layers"):
        return model, model.layers
    raise ValueError(f"Unsupported HF model structure: {type(model).__name__}")


def patch_hf_model_dense_to_hybrid_v80(
    model: nn.Module,
    layer_group_specs: Sequence[Sequence[GroupRoutingSpecV80]],
    *,
    layer_design_d_params: Sequence[Sequence[DesignDRankPParamsV80 | None] | None] | None = None,
    query_tile: int = 64,
) -> list[IntraLayerSplitHFAttentionWrapperV80]:
    """Transactionally validate and install per-KV-group split wrappers + compact 2D mask hook (`B10`/`B11`, `F2` single source of truth!)."""
    text_mod, layers = _resolve_hf_layers_v80(model)
    if len(layer_group_specs) != len(layers):
        raise ValueError(f"Expected {len(layers)} layer_group_specs, got {len(layer_group_specs)}")
    if layer_design_d_params is not None and len(layer_design_d_params) != len(layers):
        raise ValueError(f"Expected {len(layers)} layer_design_d_params, got {len(layer_design_d_params)}")

    # B10: Snapshot complete pre-call wrapper & hook state so ANY exception restores exact prior state!
    prev_attns: list[tuple[nn.Module, Any]] = [(layer, getattr(layer, "self_attn", None)) for layer in layers]
    had_prev_hook = getattr(text_mod, "_chord_d2h_v80_mask_hook", None) is not None

    # B11: Validate ALL layers & construct ALL wrappers upfront BEFORE mutating any layer or hook!
    wrappers: list[IntraLayerSplitHFAttentionWrapperV80] = []
    for idx, layer in enumerate(layers):
        orig, _, _, _ = _validate_hf_full_attn_layer_v80(text_mod, layer, idx, layer_group_specs[idx])
        dd_p = None if layer_design_d_params is None else layer_design_d_params[idx]
        wrappers.append(
            IntraLayerSplitHFAttentionWrapperV80(
                orig, idx, layer_group_specs[idx], design_d_params=dd_p, query_tile=query_tile
            )
        )

    hook_swapped = False
    try:
        for layer, w in zip(layers, wrappers):
            layer.self_attn = w
        if not had_prev_hook:
            setattr(
                text_mod,
                "_chord_d2h_v80_mask_hook",
                text_mod.register_forward_pre_hook(_compact_mask_pre_hook_v80, with_kwargs=True),
            )
            hook_swapped = True
        return wrappers
    except Exception:
        for layer, prev_a in prev_attns:
            if prev_a is not None:
                layer.self_attn = prev_a
        if hook_swapped:
            _remove_compact_mask_hook_v80(text_mod)
        raise


def unpatch_hf_model_dense_to_hybrid_v80(model: nn.Module) -> None:
    """Restore original HF `self_attn` layers and remove compact-mask pre-hook cleanly."""
    text_mod, layers = _resolve_hf_layers_v80(model)
    _remove_compact_mask_hook_v80(text_mod)
    for layer in layers:
        if hasattr(layer, "self_attn") and isinstance(layer.self_attn, IntraLayerSplitHFAttentionWrapperV80):
            layer.self_attn = layer.self_attn.orig_attn


def select_design_d_params_for_grid_v80(
    routing_grid: Sequence[Sequence[GroupRoutingSpecV80]],
    calibrated_by_window: dict[int, list[list[DesignDRankPParamsV80 | None]]] | None,
) -> list[list[DesignDRankPParamsV80 | None]] | None:
    """Select exact per-(layer, group, window) calibrated Design-D params matching `routing_grid` (`B06`)."""
    if calibrated_by_window is None:
        return None
    out_params: list[list[DesignDRankPParamsV80 | None]] = []
    for l_idx, row in enumerate(routing_grid):
        row_p: list[DesignDRankPParamsV80 | None] = []
        for g_idx, spec in enumerate(row):
            if spec.op_mode == "design_d":
                win_table = calibrated_by_window.get(spec.window_size)
                cand = None if win_table is None else win_table[l_idx][g_idx]
                if cand is not None and (
                    cand.window_size != spec.window_size
                    or cand.sink_tokens != spec.sink_tokens
                    or cand.write_rank != spec.write_rank
                ):
                    cand = None
                row_p.append(cand)
            else:
                row_p.append(None)
        out_params.append(row_p)
    return out_params


def _shift_target_mask_to_pred_positions_v80(target_mask: Tensor) -> Tensor:
    """Shift target-token mask `[B, T]` (position `t`) to causal prediction positions `t - 1` (`B14`, `#666` pure)."""
    if target_mask.ndim != 2:
        raise ValueError(f"Expected 2D [B, T] target_mask, got {tuple(target_mask.shape)}")
    t_len = int(target_mask.size(1))
    pred = torch.zeros_like(target_mask, dtype=torch.bool)
    if t_len > 1:
        pred[:, :-1] = target_mask[:, 1:].to(dtype=torch.bool)
    return pred


@torch.no_grad()
def _extract_model_final_hidden_v80(
    model: nn.Module,
    input_ids: Tensor,
    *,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Run inner text model returning final normalized hidden states `[B*T, D]` without `[N, V]` logits alloc."""
    text_mod, _ = _resolve_hf_layers_v80(model)
    out = text_mod(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    h = out.last_hidden_state
    return h.reshape(-1, int(h.size(-1))).contiguous()


@torch.no_grad()
def _extract_model_pre_and_post_norm_hidden_v80(
    model: nn.Module,
    input_ids: Tensor,
    *,
    attention_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Capture TRUE pre-final-RMSNorm residual `[B*T, D]` alongside post-norm `[B*T, D]` (`B15`, ZERO `[N, V]` alloc)."""
    text_mod, _ = _resolve_hf_layers_v80(model)
    norm_mod = getattr(text_mod, "norm", None)
    if norm_mod is None:
        raise ValueError(f"Model text backbone {type(text_mod).__name__} has no `.norm` module for pre-RMSNorm capture")
    captured: list[Tensor] = []

    def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
        if args and isinstance(args[0], Tensor):
            captured.append(args[0].detach())

    handle = norm_mod.register_forward_pre_hook(_pre_hook)
    try:
        out = text_mod(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError("Failed to capture pre-final-RMSNorm hidden states from `model.model.norm`")
    h_pre = captured[-1].reshape(-1, int(captured[-1].size(-1))).contiguous()
    h_post = out.last_hidden_state.reshape(-1, int(out.last_hidden_state.size(-1))).contiguous()
    return h_pre, h_post


@torch.no_grad()
def run_three_probe_diagnostic_gpu_v80(
    model: nn.Module,
    val_ids: Tensor,  # [B, T]
    cfg: DenseToHybridRecipeConfigV80,
    *,
    answer_source_mask: Tensor | None = None,
    distractor_mask: Tensor | None = None,
    induction_mask: Tensor | None = None,
    induction_control_mask: Tensor | None = None,
    protected_token_mask: Tensor | None = None,
    max_probe_layers: int | None = None,
    probe_w26: bool = True,
    calibrate_design_d: bool = False,
    pair_sites: Sequence[tuple[int, int]] | None = None,
    h_teacher_override: Tensor | None = None,
) -> dict[str, Any]:
    """100% pure-device Probes 1, 2, and 3 (`B04`/`B06`/`B14`/`B16`/`B17`: ZERO `[B,H,T,T]`, ZERO `[N,V]`, ZERO mid-loop host sync!).

    - Routes BOTH teacher replay and Probe 1 QKV capture through the compact-mask tiled `base_all_exact`
      wrapper (`B16`: 0 full `[B,H,T,T]` allocations across all 4 dtypes under FakeCUDA!).
    - Calibrates Design-D parameters separately per window action (`W=32` and `W=26`, `B06`)!
    - Shifts `protected_token_mask` to prediction positions `t - 1` (`B14`) for BOTH Probe 1 answer queries
      and Probe 2 protected KL!
    - When `pair_sites` is supplied OR `n_sites <= max(8, cfg.top_risk_sites)`, evaluates pairs statically
      and extracts the top-`R` interaction submatrix purely on device (`B17`: ZERO host syncs under unmodified
      4-dtype `FakeTensorMode(device="cuda:0")`!).
    """
    text_mod, layers = _resolve_hf_layers_v80(model)
    n_layers = len(layers)
    n_probe = n_layers if max_probe_layers is None else min(n_layers, _validate_int_strict(max_probe_layers, "max_probe_layers", min_val=1))
    lm_head_w = model.get_output_embeddings().weight.detach()
    dev = val_ids.device

    # Extract geometry from layer 0
    a0 = layers[0].self_attn
    if isinstance(a0, IntraLayerSplitHFAttentionWrapperV80):
        a0 = a0.orig_attn
    head_dim = int(getattr(a0, "head_dim", int(a0.q_proj.out_features) // int(getattr(a0, "num_heads", 1))))
    n_q_heads = int(a0.q_proj.out_features) // head_dim
    n_kv_heads = int(a0.k_proj.out_features) // head_dim
    rot_dim = head_dim

    exact_spec = GroupRoutingSpecV80(op_mode="exact", window_size=cfg.adaptive_window, sink_tokens=cfg.sink_tokens, page_size=cfg.page_size, rotary_dim=rot_dim)
    dd32_spec = GroupRoutingSpecV80(op_mode="design_d", window_size=32, sink_tokens=cfg.sink_tokens, write_rank=1, page_size=cfg.page_size, rotary_dim=rot_dim)
    dd26_spec = GroupRoutingSpecV80(op_mode="design_d", window_size=26, sink_tokens=cfg.sink_tokens, write_rank=1, page_size=cfg.page_size, rotary_dim=rot_dim)
    base_all_exact = [[exact_spec for _ in range(n_kv_heads)] for _ in range(n_layers)]

    # B14: Shift target answer mask (at t) -> causal prediction positions (at t - 1)!
    pred_prot_mask = _shift_target_mask_to_pred_positions_v80(protected_token_mask) if protected_token_mask is not None else None
    pm_flat = pred_prot_mask.reshape(-1).to(device=dev, dtype=torch.float64) if pred_prot_mask is not None else None
    pm_sum = pm_flat.sum().clamp_min(1e-30) if pm_flat is not None else torch.ones((), device=dev, dtype=torch.float64)

    # ---- B16: Memory-safe tiled all-exact teacher replay + Probe 1 QKV capture in a SINGLE patched pass! ----
    anatomy_reps: list[AttentionAnatomyReportV80] = []
    cal_w32: list[list[DesignDRankPParamsV80 | None]] = [[None for _ in range(n_kv_heads)] for _ in range(n_layers)]
    cal_w26: list[list[DesignDRankPParamsV80 | None]] = [[None for _ in range(n_kv_heads)] for _ in range(n_layers)]
    captured_qkv: dict[int, tuple[Tensor, Tensor, Tensor]] = {}
    hooks: list[Any] = []

    def _make_qkv_hook(l_idx: int) -> Callable[..., Any]:
        def _hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hs = kwargs.get("hidden_states", args[0] if args else None)
            pos_emb = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            if not isinstance(hs, Tensor):
                return
            orig_m = mod.orig_attn if isinstance(mod, IntraLayerSplitHFAttentionWrapperV80) else mod
            bsz_l, t_l, _ = hs.shape
            q_l = orig_m.q_proj(hs).view(bsz_l, t_l, n_q_heads, head_dim)
            k_l = orig_m.k_proj(hs).view(bsz_l, t_l, n_kv_heads, head_dim)
            v_l = orig_m.v_proj(hs).view(bsz_l, t_l, n_kv_heads, head_dim)
            if pos_emb is not None:
                cos_l, sin_l = pos_emb
                qb, kb = IntraLayerSplitHFAttentionWrapperV80._apply_rotary_pos_emb(
                    q_l.transpose(1, 2), k_l.transpose(1, 2), cos_l, sin_l
                )
                q_l = qb.transpose(1, 2).contiguous()
                k_l = kb.transpose(1, 2).contiguous()
            captured_qkv[l_idx] = (q_l.detach(), k_l.detach(), v_l.detach())

        return _hook

    patch_hf_model_dense_to_hybrid_v80(model, base_all_exact, query_tile=cfg.query_tile)
    try:
        for l_idx in range(n_probe):
            hooks.append(layers[l_idx].self_attn.register_forward_pre_hook(_make_qkv_hook(l_idx), with_kwargs=True))
        try:
            h_base_exact = _extract_model_final_hidden_v80(model, val_ids)
        finally:
            for h in hooks:
                h.remove()
    finally:
        unpatch_hf_model_dense_to_hybrid_v80(model)

    # Use memory-safe exact tiled teacher by default (`B16`); if caller supplies external `h_teacher_override`,
    # `k_base_t` STILL measures actual patched-exact baseline drift cleanly (`B04`)!
    h_teacher = h_base_exact if h_teacher_override is None else h_teacher_override
    k_base_t, _ = streamed_terminal_kl_from_hidden_v80(h_teacher, h_base_exact, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size)

    for l_idx in range(n_probe):
        q_l, k_l, v_l = captured_qkv[l_idx]
        rep = gpu_attention_anatomy_probe_v80(
            q_l,
            k_l,
            windows=cfg.anatomy_windows,
            sink_tokens=cfg.sink_tokens,
            answer_source_mask=answer_source_mask,
            distractor_mask=distractor_mask,
            induction_mask=induction_mask,
            induction_control_mask=induction_control_mask,
            query_mask=pred_prot_mask,
            query_tile=cfg.query_tile,
            key_tile=cfg.key_tile,
        )
        anatomy_reps.append(rep)
        if calibrate_design_d:
            g_rep_l = n_q_heads // n_kv_heads
            for g_idx in range(n_kv_heads):
                qg = q_l[:, :, g_idx * g_rep_l : (g_idx + 1) * g_rep_l, :].contiguous()
                kg = k_l[:, :, g_idx : g_idx + 1, :].contiguous()
                vg = v_l[:, :, g_idx : g_idx + 1, :].contiguous()
                p32, _ = calibrate_design_d_rank_p_group_v80(
                    qg, kg, vg, window_size=32, sink_tokens=cfg.sink_tokens, write_rank=1,
                    decay_grid=(0.0, 1e-2), beta0_grid=(0.0, 0.25), query_tile=cfg.query_tile, key_tile=cfg.key_tile,
                )
                cal_w32[l_idx][g_idx] = p32
                if probe_w26:
                    p26, _ = calibrate_design_d_rank_p_group_v80(
                        qg, kg, vg, window_size=26, sink_tokens=cfg.sink_tokens, write_rank=1,
                        decay_grid=(0.0, 1e-2), beta0_grid=(0.0, 0.25), query_tile=cfg.query_tile, key_tile=cfg.key_tile,
                    )
                    cal_w26[l_idx][g_idx] = p26
    captured_qkv.clear()
    cal_by_win: dict[int, list[list[DesignDRankPParamsV80 | None]]] | None = (
        {32: cal_w32, 26: cal_w26} if calibrate_design_d else None
    )

    # ---- PROBE 2: Single-Layer & Single-KV-Group Interventions (action-matched calibrated params `B06`!) ----
    single_layer_kl_t = torch.zeros((n_probe,), device=dev, dtype=torch.float64)
    single_group_kl_t = torch.zeros((n_probe, n_kv_heads), device=dev, dtype=torch.float64)
    single_group_prot_kl_t = torch.zeros((n_probe, n_kv_heads), device=dev, dtype=torch.float64)
    single_group_kl_w26_t = torch.zeros((n_probe, n_kv_heads), device=dev, dtype=torch.float64)
    single_group_prot_kl_w26_t = torch.zeros((n_probe, n_kv_heads), device=dev, dtype=torch.float64)

    for l_idx in range(n_probe):
        specs_l = [list(r) for r in base_all_exact]
        specs_l[l_idx] = [dd32_spec for _ in range(n_kv_heads)]
        patch_hf_model_dense_to_hybrid_v80(
            model, specs_l, layer_design_d_params=select_design_d_params_for_grid_v80(specs_l, cal_by_win), query_tile=cfg.query_tile
        )
        try:
            h_s = _extract_model_final_hidden_v80(model, val_ids)
            kl_l, _ = streamed_terminal_kl_from_hidden_v80(h_teacher, h_s, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size)
            single_layer_kl_t[l_idx] = kl_l
        finally:
            unpatch_hf_model_dense_to_hybrid_v80(model)

        for g_idx in range(n_kv_heads):
            specs_g = [list(r) for r in base_all_exact]
            specs_g[l_idx][g_idx] = dd32_spec
            patch_hf_model_dense_to_hybrid_v80(
                model, specs_g, layer_design_d_params=select_design_d_params_for_grid_v80(specs_g, cal_by_win), query_tile=cfg.query_tile
            )
            try:
                h_s = _extract_model_final_hidden_v80(model, val_ids)
                kl_g, kl_tok = streamed_terminal_kl_from_hidden_v80(h_teacher, h_s, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size)
                single_group_kl_t[l_idx, g_idx] = kl_g
                single_group_prot_kl_t[l_idx, g_idx] = ((kl_tok * pm_flat).sum() / pm_sum) if pm_flat is not None else kl_g
            finally:
                unpatch_hf_model_dense_to_hybrid_v80(model)

            if probe_w26:
                specs_g26 = [list(r) for r in base_all_exact]
                specs_g26[l_idx][g_idx] = dd26_spec
                patch_hf_model_dense_to_hybrid_v80(
                    model, specs_g26, layer_design_d_params=select_design_d_params_for_grid_v80(specs_g26, cal_by_win), query_tile=cfg.query_tile
                )
                try:
                    h_s26 = _extract_model_final_hidden_v80(model, val_ids)
                    kl_g26, kl_tok26 = streamed_terminal_kl_from_hidden_v80(h_teacher, h_s26, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size)
                    single_group_kl_w26_t[l_idx, g_idx] = kl_g26
                    single_group_prot_kl_w26_t[l_idx, g_idx] = ((kl_tok26 * pm_flat).sum() / pm_sum) if pm_flat is not None else kl_g26
                finally:
                    unpatch_hf_model_dense_to_hybrid_v80(model)
            else:
                single_group_kl_w26_t[l_idx, g_idx] = single_group_kl_t[l_idx, g_idx]
                single_group_prot_kl_w26_t[l_idx, g_idx] = single_group_prot_kl_t[l_idx, g_idx]

    # ---- PROBE 3: Signed Pairwise Interaction Matrix `I_ij` (ZERO mid-loop host sync `B17`!) ----
    flat_kl = single_group_kl_t.reshape(-1)
    n_sites = int(flat_kl.numel())
    r_top = min(cfg.top_risk_sites, n_sites)

    def _eval_pair_kl(li: int, gi: int, lj: int, gj: int) -> Tensor:
        specs_p = [list(r) for r in base_all_exact]
        specs_p[li][gi] = dd32_spec
        specs_p[lj][gj] = dd32_spec
        patch_hf_model_dense_to_hybrid_v80(
            model, specs_p, layer_design_d_params=select_design_d_params_for_grid_v80(specs_p, cal_by_win), query_tile=cfg.query_tile
        )
        try:
            h_s = _extract_model_final_hidden_v80(model, val_ids)
            kl_p, _ = streamed_terminal_kl_from_hidden_v80(h_teacher, h_s, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size)
            return kl_p
        finally:
            unpatch_hf_model_dense_to_hybrid_v80(model)

    static_risk_coords: list[tuple[int, int]] | None = None
    if pair_sites is not None:
        # Caller-specified static risk sites: 0 host syncs!
        static_risk_coords = [(int(l_i), int(g_i)) for l_i, g_i in pair_sites]
        r_eff = len(static_risk_coords)
        k_single_sel = torch.stack([single_group_kl_t[li, gi] for li, gi in static_risk_coords], dim=0)
        k_pair_t = torch.zeros((r_eff, r_eff), device=dev, dtype=torch.float64)
        for ri in range(r_eff):
            li, gi = static_risk_coords[ri]
            for rj in range(ri + 1, r_eff):
                lj, gj = static_risk_coords[rj]
                kl_p = _eval_pair_kl(li, gi, lj, gj)
                k_pair_t[ri, rj] = kl_p
                k_pair_t[rj, ri] = kl_p
        i_mat = compute_signed_pairwise_interaction_matrix_v80(k_base_t, k_single_sel, k_pair_t)
        top_vals = k_single_sel
        top_idx = torch.cat([torch.full((1,), li * n_kv_heads + gi, device=dev, dtype=torch.int64) for li, gi in static_risk_coords], dim=0)
    elif n_sites <= max(8, cfg.top_risk_sites):
        # B17: Pure-device static all-pair evaluation + pure-device `topk` + `index_select` (ZERO host syncs under FakeCUDA!)
        k_pair_all = torch.zeros((n_sites, n_sites), device=dev, dtype=torch.float64)
        for si in range(n_sites):
            li, gi = si // n_kv_heads, si % n_kv_heads
            for sj in range(si + 1, n_sites):
                lj, gj = sj // n_kv_heads, sj % n_kv_heads
                kl_p = _eval_pair_kl(li, gi, lj, gj)
                k_pair_all[si, sj] = kl_p
                k_pair_all[sj, si] = kl_p
        i_all = compute_signed_pairwise_interaction_matrix_v80(k_base_t, flat_kl, k_pair_all)
        top_vals, top_idx = torch.topk(flat_kl, k=r_top, largest=True, sorted=True)
        i_mat = i_all.index_select(0, top_idx).index_select(1, top_idx)
    else:
        # Large physical-CUDA model (`n_sites > max(8, top_risk_sites)`, e.g. 48 sites on Qwen2.5-0.5B)
        top_vals, top_idx = torch.topk(flat_kl, k=r_top, largest=True, sorted=True)
        top_idx_list = [int(x) for x in top_idx.detach().cpu().tolist()]
        static_risk_coords = [(idx // n_kv_heads, idx % n_kv_heads) for idx in top_idx_list]
        k_pair_t = torch.zeros((r_top, r_top), device=dev, dtype=torch.float64)
        for ri in range(r_top):
            li, gi = static_risk_coords[ri]
            for rj in range(ri + 1, r_top):
                lj, gj = static_risk_coords[rj]
                kl_p = _eval_pair_kl(li, gi, lj, gj)
                k_pair_t[ri, rj] = kl_p
                k_pair_t[rj, ri] = kl_p
        i_mat = compute_signed_pairwise_interaction_matrix_v80(k_base_t, top_vals, k_pair_t)

    return {
        "n_layers_probed": n_probe,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "h_teacher": h_teacher,
        "k_base_t": k_base_t,
        "anatomy_reps": anatomy_reps,
        "single_layer_kl_t": single_layer_kl_t,
        "single_group_kl_t": single_group_kl_t,
        "single_group_prot_kl_t": single_group_prot_kl_t,
        "single_group_kl_w26_t": single_group_kl_w26_t,
        "single_group_prot_kl_w26_t": single_group_prot_kl_w26_t,
        "top_vals_t": top_vals,
        "top_idx_t": top_idx,
        "static_risk_coords": static_risk_coords,
        "i_mat_t": i_mat,
        "calibrated_design_d_params_by_window": cal_by_win,
    }


@torch.no_grad()
def run_three_probe_diagnostic_suite_v80(
    model: nn.Module,
    val_ids: Tensor,  # [B, T]
    cfg: DenseToHybridRecipeConfigV80,
    *,
    answer_source_mask: Tensor | None = None,
    distractor_mask: Tensor | None = None,
    induction_mask: Tensor | None = None,
    induction_control_mask: Tensor | None = None,
    protected_token_mask: Tensor | None = None,
    max_probe_layers: int | None = None,
    probe_w26: bool = True,
    calibrate_design_d: bool = False,
    pair_sites: Sequence[tuple[int, int]] | None = None,
    h_teacher_override: Tensor | None = None,
) -> dict[str, Any]:
    """Run pure-GPU Probes 1, 2, 3 via `run_three_probe_diagnostic_gpu_v80` and export a single host report (`B04`/`B06`/`B14`/`B16`/`B17`)."""
    t0 = time.perf_counter()
    g = run_three_probe_diagnostic_gpu_v80(
        model,
        val_ids,
        cfg,
        answer_source_mask=answer_source_mask,
        distractor_mask=distractor_mask,
        induction_mask=induction_mask,
        induction_control_mask=induction_control_mask,
        protected_token_mask=protected_token_mask,
        max_probe_layers=max_probe_layers,
        probe_w26=probe_w26,
        calibrate_design_d=calibrate_design_d,
        pair_sites=pair_sites,
        h_teacher_override=h_teacher_override,
    )
    n_kv_heads = int(g["n_kv_heads"])
    anatomy_rows: list[dict[str, Any]] = []
    for l_idx, rep in enumerate(g["anatomy_reps"]):
        anatomy_rows.append(
            {
                "layer_idx": l_idx,
                "layer_max_remote_copy": float(rep.layer_max_remote_copy.item()),
                "group_max_remote_copy": [float(x) for x in rep.group_max_remote_copy.detach().cpu().tolist()],
                "group_max_remote_mass": [[float(y) for y in row] for row in rep.group_max_remote_mass.detach().cpu().tolist()],
                "mean_entropy": float(rep.entropy.mean().item()),
                "mean_normalized_entropy": float(rep.normalized_entropy.mean().item()),
                "max_induction_score": float(rep.induction_score.amax().item()),
            }
        )
    top_vals_list = [float(x) for x in g["top_vals_t"].detach().cpu().tolist()]
    if g["static_risk_coords"] is not None:
        risk_coords = g["static_risk_coords"]
    else:
        top_idx_list = [int(x) for x in g["top_idx_t"].detach().cpu().tolist()]
        risk_coords = [(idx // n_kv_heads, idx % n_kv_heads) for idx in top_idx_list]

    return {
        "n_layers_probed": int(g["n_layers_probed"]),
        "n_kv_heads": n_kv_heads,
        "head_dim": int(g["head_dim"]),
        "probe2_base_exact_kl": float(g["k_base_t"].item()),
        "probe1_anatomy": anatomy_rows,
        "probe2_single_layer_kl": [float(x) for x in g["single_layer_kl_t"].detach().cpu().tolist()],
        "probe2_single_group_kl": [[float(x) for x in row] for row in g["single_group_kl_t"].detach().cpu().tolist()],
        "probe2_single_group_protected_kl": [[float(x) for x in row] for row in g["single_group_prot_kl_t"].detach().cpu().tolist()],
        "probe2_single_group_kl_w26": [[float(x) for x in row] for row in g["single_group_kl_w26_t"].detach().cpu().tolist()],
        "probe2_single_group_protected_kl_w26": [[float(x) for x in row] for row in g["single_group_prot_kl_w26_t"].detach().cpu().tolist()],
        "probe3_top_risk_sites": [
            {"layer": li, "group": gi, "site_index": li * n_kv_heads + gi, "single_kl": kl}
            for (li, gi), kl in zip(risk_coords, top_vals_list)
        ],
        "probe3_signed_interaction_matrix": [[float(x) for x in row] for row in g["i_mat_t"].detach().cpu().tolist()],
        "calibrated_design_d_params_by_window": g["calibrated_design_d_params_by_window"],
        "_device_bundle": g,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def build_matched_byte_split_plan_gpu_v80(
    single_group_kl: Tensor,       # [L, G] FP64/FP32 W=converted_window losses
    single_group_ret: Tensor,      # [L, G] FP64/FP32 W=converted_window protected losses
    *,
    single_group_kl_w26: Tensor | None = None,   # [L, G] optional W=26 losses (defaults to single_group_kl)
    single_group_ret_w26: Tensor | None = None,  # [L, G] optional W=26 protected losses
    n_retained_groups: int = 12,
    retained_mode: GroupOperatorModeV80 = "static_dyadic",
    seqlen: int = 8192,
    converted_window: int = 32,
    n_w26_groups: int = 6,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    cfg: DenseToHybridRecipeConfigV80 | None = None,
    exact_count: bool = True,
) -> tuple[BellmanCertificateV80, int, int, int, bool]:
    """100% pure-device equal-byte intra-layer Bellman DP (`B06`/`B17`: ZERO `lift_fresh`, ZERO host syncs!).

    When `n_w26_groups > 0`, encodes exact `(n_retained, n_w26)` in radix `R = n_sites + 1` (impossible to
    carry over across `n_sites` stages!) so the Bellman DP certifies the EXACT 3-action table
    `{0: design_d(W=converted_window), 1: design_d(W=26), 2: retained_mode}` that will be materialized —
    eliminating ALL post-hoc action mutations (`B06`)!
    Returns `(cert, b_dd, b_dd26, b_ret, uses_three_actions)`.
    """
    if single_group_kl.ndim != 2 or single_group_ret.ndim != 2 or tuple(single_group_kl.shape) != tuple(single_group_ret.shape):
        raise ValueError("single_group_kl and single_group_ret must be matching 2D [L, G] tensors")
    r_cfg = DenseToHybridRecipeConfigV80() if cfg is None else cfg
    exact_c = _validate_bool_strict(exact_count, "exact_count")
    n_layers, n_kv = int(single_group_kl.size(0)), int(single_group_kl.size(1))
    n_sites = n_layers * n_kv
    n_ret = _validate_int_strict(n_retained_groups, "n_retained_groups", min_val=0, max_val=n_sites)
    n_w26 = _validate_int_strict(n_w26_groups, "n_w26_groups", min_val=0, max_val=n_sites)
    dev = single_group_kl.device

    b_ret = compute_group_storage_bytes_v80(
        retained_mode,
        seqlen,
        window_size=r_cfg.adaptive_window,
        sink_tokens=r_cfg.sink_tokens,
        page_size=r_cfg.page_size,
        head_dim=head_dim,
        archive_capacity=r_cfg.bounded_archive_capacity,
    )
    b_dd = compute_group_storage_bytes_v80(
        "design_d",
        seqlen,
        window_size=converted_window,
        sink_tokens=r_cfg.sink_tokens,
        page_size=r_cfg.page_size,
        head_dim=head_dim,
    )
    b_dd26 = compute_group_storage_bytes_v80(
        "design_d",
        seqlen,
        window_size=26,
        sink_tokens=r_cfg.sink_tokens,
        page_size=r_cfg.page_size,
        head_dim=head_dim,
    )

    with _no_autocast_ctx(dev):
        kl32_f = single_group_kl.reshape(n_sites).to(dtype=torch.float64)
        ret32_f = single_group_ret.reshape(n_sites).to(dtype=torch.float64)
        z_col = torch.zeros((n_sites,), device=dev, dtype=torch.float64)

        if n_w26 > 0 and converted_window != 26:
            kl26_f = (
                kl32_f
                if single_group_kl_w26 is None
                else single_group_kl_w26.to(device=dev, dtype=torch.float64).reshape(n_sites)
            )
            ret26_f = (
                ret32_f
                if single_group_ret_w26 is None
                else single_group_ret_w26.to(device=dev, dtype=torch.float64).reshape(n_sites)
            )
            # Exact carry-free 2-count radix encoding: `bin = r_retained * (n_sites + 1) + k_w26`!
            # Action 0: W=converted_window (bin=0), Action 1: W=26 (bin=1), Action 2: retained (bin=radix).
            radix = n_sites + 1
            kl_mat = torch.stack((kl32_f, kl26_f, z_col), dim=1)
            ret_mat = torch.stack((ret32_f, ret26_f, z_col), dim=1)
            byt_mat = torch.stack(
                (
                    torch.full((n_sites,), b_dd, device=dev, dtype=torch.int64),
                    torch.full((n_sites,), b_dd26, device=dev, dtype=torch.int64),
                    torch.full((n_sites,), b_ret, device=dev, dtype=torch.int64),
                ),
                dim=1,
            )
            bin_mat = torch.stack(
                (
                    torch.zeros((n_sites,), device=dev, dtype=torch.int64),
                    torch.ones((n_sites,), device=dev, dtype=torch.int64),
                    torch.full((n_sites,), radix, device=dev, dtype=torch.int64),
                ),
                dim=1,
            )
            target_bin = n_ret * radix + n_w26
            val_mat = torch.ones((n_sites, 3), device=dev, dtype=torch.bool)
            # If n_ret + n_w26 > n_sites, target_bin is unreachable -> Bellman DP returns feasible=False cleanly!
            cert = gpu_joint_bellman_dp_certified_v80(
                kl_mat,
                ret_mat,
                byt_mat,
                bin_mat,
                val_mat,
                target_bin,
                price_kl=r_cfg.price_kl,
                price_ret=r_cfg.price_retrieval,
                price_bytes=r_cfg.price_bytes,
                unit_bytes=1,
                discretization_exact=True,
                max_bin_rounding_bytes=0,
                exact_budget_bin=True,
            )
            return cert, b_dd, b_dd26, b_ret, True

        # 2-action table: Action 0: design_d(W=converted_window), Action 1: retained_mode
        kl_mat = torch.stack((kl32_f, z_col), dim=1)
        ret_mat = torch.stack((ret32_f, z_col), dim=1)
        byt_mat = torch.stack(
            (
                torch.full((n_sites,), b_dd, device=dev, dtype=torch.int64),
                torch.full((n_sites,), b_ret, device=dev, dtype=torch.int64),
            ),
            dim=1,
        )
        bin_mat = torch.stack(
            (
                torch.zeros((n_sites,), device=dev, dtype=torch.int64),
                torch.ones((n_sites,), device=dev, dtype=torch.int64),
            ),
            dim=1,
        )
        cert = gpu_joint_bellman_dp_certified_v80(
            kl_mat,
            ret_mat,
            byt_mat,
            bin_mat,
            torch.ones((n_sites, 2), device=dev, dtype=torch.bool),
            n_ret,
            price_kl=r_cfg.price_kl,
            price_ret=r_cfg.price_retrieval,
            price_bytes=r_cfg.price_bytes,
            unit_bytes=max(1, abs(b_ret - b_dd)),
            discretization_exact=True,
            max_bin_rounding_bytes=0,
            exact_budget_bin=exact_c,
        )
        return cert, b_dd, b_dd26, b_ret, False


def build_matched_byte_split_plan_v80(
    single_group_kl: Sequence[Sequence[float]] | Tensor,
    single_group_ret: Sequence[Sequence[float]] | Tensor,
    *,
    single_group_kl_w26: Sequence[Sequence[float]] | Tensor | None = None,
    single_group_ret_w26: Sequence[Sequence[float]] | Tensor | None = None,
    n_retained_groups: int = 12,
    retained_mode: GroupOperatorModeV80 = "static_dyadic",
    seqlen: int = 8192,
    converted_window: int = 32,
    n_w26_groups: int = 6,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    cfg: DenseToHybridRecipeConfigV80 | None = None,
    exact_count: bool = True,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Construct exact certified equal-byte intra-layer KV-group split plan (`B06`/`B07`/`B17`, §2.7, §2.13).

    Accepts device tensors directly (ZERO `lift_fresh` round-trip!) or 2D Python tables. Certifies the
    EXACT `{W=converted_window, W=26, retained_mode}` action table materialized (`B06`) and fails closed
    with strict RFC-8259 JSON (`None` instead of `inf`, `routing_grid=None`) when infeasible (`B07`)!
    """
    r_cfg = DenseToHybridRecipeConfigV80() if cfg is None else cfg
    if isinstance(single_group_kl, Tensor):
        if single_group_kl.ndim != 2 or int(single_group_kl.size(0)) == 0 or int(single_group_kl.size(1)) == 0:
            raise ValueError("single_group_kl must be a nonempty 2D tensor")
        n_layers, n_kv = int(single_group_kl.size(0)), int(single_group_kl.size(1))
        dev = single_group_kl.device if device is None else device
        kl_t = single_group_kl.to(device=dev, dtype=torch.float64)
    else:
        n_layers = len(single_group_kl)
        if n_layers == 0 or len(single_group_kl[0]) == 0:
            raise ValueError("single_group_kl must be a nonempty 2D table")
        n_kv = len(single_group_kl[0])
        dev = device if device is not None else (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        kl_t = torch.tensor([[float(x) for x in row] for row in single_group_kl], dtype=torch.float64, device=dev)

    ret_t = (
        single_group_ret.to(device=dev, dtype=torch.float64)
        if isinstance(single_group_ret, Tensor)
        else torch.tensor([[float(x) for x in row] for row in single_group_ret], dtype=torch.float64, device=dev)
    )
    kl26_t = (
        None
        if single_group_kl_w26 is None
        else (
            single_group_kl_w26.to(device=dev, dtype=torch.float64)
            if isinstance(single_group_kl_w26, Tensor)
            else torch.tensor([[float(x) for x in row] for row in single_group_kl_w26], dtype=torch.float64, device=dev)
        )
    )
    ret26_t = (
        None
        if single_group_ret_w26 is None
        else (
            single_group_ret_w26.to(device=dev, dtype=torch.float64)
            if isinstance(single_group_ret_w26, Tensor)
            else torch.tensor([[float(x) for x in row] for row in single_group_ret_w26], dtype=torch.float64, device=dev)
        )
    )

    cert, b_dd, b_dd26, b_ret, uses_three = build_matched_byte_split_plan_gpu_v80(
        kl_t,
        ret_t,
        single_group_kl_w26=kl26_t,
        single_group_ret_w26=ret26_t,
        n_retained_groups=n_retained_groups,
        retained_mode=retained_mode,
        seqlen=seqlen,
        converted_window=converted_window,
        n_w26_groups=n_w26_groups,
        head_dim=head_dim,
        cfg=r_cfg,
        exact_count=exact_count,
    )
    is_feasible = bool(cert.feasible.item())
    if not is_feasible:
        # B07: Fail closed with strict RFC-8259 JSON fields (NO `inf`/`NaN`, NO bogus traceback routing grid!)
        return {
            "routing_grid": None,
            "retained_mask": None,
            "n_retained_groups": 0,
            "n_mixed_layers": 0,
            "total_exact_bytes": None,
            "bellman_selected_bytes": None,
            "bellman_feasible": False,
            "bellman_eps_slack": None,
            "bellman_delta_slack": None,
            "bellman_certified_gap": None,
        }

    acts = [int(x) for x in cert.selected_actions.detach().cpu().tolist()]
    ret_act = 2 if uses_three else 1
    routing_grid: list[list[GroupRoutingSpecV80]] = []
    total_exact_bytes = 0
    mixed_layers = 0
    for l_idx in range(n_layers):
        row_specs: list[GroupRoutingSpecV80] = []
        n_ret_l = 0
        for g_idx in range(n_kv):
            a = acts[l_idx * n_kv + g_idx]
            if a == ret_act:
                n_ret_l += 1
                row_specs.append(
                    GroupRoutingSpecV80(
                        op_mode=retained_mode,
                        window_size=r_cfg.adaptive_window,
                        sink_tokens=r_cfg.sink_tokens,
                        page_size=r_cfg.page_size,
                        extra_page_budget=r_cfg.adaptive_extra_page_budget,
                        archive_capacity=r_cfg.bounded_archive_capacity,
                        rotary_dim=head_dim,
                    )
                )
                total_exact_bytes += b_ret
            elif uses_three and a == 1:
                row_specs.append(
                    GroupRoutingSpecV80(
                        op_mode="design_d",
                        window_size=26,
                        sink_tokens=r_cfg.sink_tokens,
                        write_rank=1,
                        page_size=r_cfg.page_size,
                        rotary_dim=head_dim,
                    )
                )
                total_exact_bytes += b_dd26
            else:
                row_specs.append(
                    GroupRoutingSpecV80(
                        op_mode="design_d",
                        window_size=converted_window,
                        sink_tokens=r_cfg.sink_tokens,
                        write_rank=1,
                        page_size=r_cfg.page_size,
                        rotary_dim=head_dim,
                    )
                )
                total_exact_bytes += b_dd
        if 0 < n_ret_l < n_kv:
            mixed_layers += 1
        routing_grid.append(row_specs)

    cert_bytes = int(cert.selected_bytes.item())
    if total_exact_bytes != cert_bytes:
        raise AssertionError(f"Certified vs materialized byte mismatch: {cert_bytes} != {total_exact_bytes}")
    eps_s = float(cert.eps_slack.item())
    del_s = float(cert.delta_slack.item())
    gap_s = float(cert.certified_gap.item())
    return {
        "routing_grid": routing_grid,
        "retained_mask": [[acts[l_i * n_kv + g_i] == ret_act for g_i in range(n_kv)] for l_i in range(n_layers)],
        "n_retained_groups": sum(1 for a in acts if a == ret_act),
        "n_mixed_layers": mixed_layers,
        "total_exact_bytes": total_exact_bytes,
        "bellman_selected_bytes": cert_bytes,
        "bellman_feasible": True,
        "bellman_eps_slack": eps_s if math.isfinite(eps_s) else None,
        "bellman_delta_slack": del_s if math.isfinite(del_s) else None,
        "bellman_certified_gap": gap_s if math.isfinite(gap_s) else None,
    }


@torch.no_grad()
def run_frozen_mixer_counterfactuals_v80(
    model: nn.Module,
    val_ids: Tensor,
    retained_mask: Sequence[Sequence[bool]],
    cfg: DenseToHybridRecipeConfigV80,
    *,
    base_routing_grid: Sequence[Sequence[GroupRoutingSpecV80]] | None = None,
    layer_design_d_params: Sequence[Sequence[DesignDRankPParamsV80 | None] | None] | None = None,
    h_teacher: Tensor | None = None,
    converted_window: int = 32,
    head_dim: int | None = None,
    target_cache_seqlen: int = 8192,
) -> dict[str, dict[str, Any]]:
    """Run exact §2.13 `R1` frozen-mixer counterfactuals across all 4 retained policies (`B01`/`B06`/`B17`).

    When `base_routing_grid` is supplied, preserves EVERY converted group's EXACT `(window_size, write_rank,
    sink_tokens, design_d_params)` and swaps ONLY the retained groups across `("exact", "static_dyadic",
    "adaptive_full", "adaptive_bounded")`, guaranteeing bit-exact byte parity with the materialized plan (`B06`)!
    """
    _, layers = _resolve_hf_layers_v80(model)
    a0 = layers[0].self_attn
    if isinstance(a0, IntraLayerSplitHFAttentionWrapperV80):
        a0 = a0.orig_attn
    hd = (
        int(getattr(a0, "head_dim", int(a0.q_proj.out_features) // int(getattr(a0, "num_heads", 1))))
        if head_dim is None
        else _validate_int_strict(head_dim, "head_dim", min_val=2)
    )
    h_t = _extract_model_final_hidden_v80(model, val_ids) if h_teacher is None else h_teacher
    lm_head_w = model.get_output_embeddings().weight.detach()
    dev = val_ids.device

    arm_modes: tuple[GroupOperatorModeV80, ...] = ("exact", "static_dyadic", "adaptive_full", "adaptive_bounded")
    arm_kls_t = torch.zeros((len(arm_modes),), device=dev, dtype=torch.float64)
    arm_bytes: list[int] = []

    for ai, arm_mode in enumerate(arm_modes):
        grid: list[list[GroupRoutingSpecV80]] = []
        tot_bytes = 0
        for l_idx, row in enumerate(retained_mask):
            r_specs: list[GroupRoutingSpecV80] = []
            for g_idx, keep in enumerate(row):
                if keep:
                    spec_r = GroupRoutingSpecV80(
                        op_mode=arm_mode,
                        window_size=cfg.adaptive_window,
                        sink_tokens=cfg.sink_tokens,
                        page_size=cfg.page_size,
                        extra_page_budget=cfg.adaptive_extra_page_budget,
                        archive_capacity=cfg.bounded_archive_capacity,
                        rotary_dim=hd,
                    )
                    r_specs.append(spec_r)
                    tot_bytes += compute_group_storage_bytes_v80(
                        arm_mode,
                        target_cache_seqlen,
                        window_size=spec_r.window_size,
                        sink_tokens=spec_r.sink_tokens,
                        page_size=spec_r.page_size,
                        head_dim=hd,
                        archive_capacity=spec_r.archive_capacity,
                    )
                else:
                    # B06: Preserve exact materialized converted spec (e.g. W=26 vs W=32) when base_routing_grid is supplied!
                    if base_routing_grid is not None:
                        spec_c = base_routing_grid[l_idx][g_idx]
                    else:
                        spec_c = GroupRoutingSpecV80(
                            op_mode="design_d",
                            window_size=converted_window,
                            sink_tokens=cfg.sink_tokens,
                            write_rank=1,
                            page_size=cfg.page_size,
                            rotary_dim=hd,
                        )
                    r_specs.append(spec_c)
                    tot_bytes += compute_group_storage_bytes_v80(
                        spec_c.op_mode,
                        target_cache_seqlen,
                        window_size=spec_c.window_size,
                        sink_tokens=spec_c.sink_tokens,
                        page_size=spec_c.page_size,
                        head_dim=hd,
                        archive_capacity=spec_c.archive_capacity,
                    )
            grid.append(r_specs)
        arm_bytes.append(tot_bytes)
        patch_hf_model_dense_to_hybrid_v80(
            model, grid, layer_design_d_params=layer_design_d_params, query_tile=cfg.query_tile
        )
        try:
            h_s = _extract_model_final_hidden_v80(model, val_ids)
            kl_s, _ = streamed_terminal_kl_from_hidden_v80(h_t, h_s, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size)
            arm_kls_t[ai] = kl_s
        finally:
            unpatch_hf_model_dense_to_hybrid_v80(model)

    # Single boundary export (ZERO inner-loop `.item()` syncs `B17`!)
    arm_kls_list = [float(x) for x in arm_kls_t.detach().cpu().tolist()]
    return {
        arm_mode: {
            "streamed_kl": arm_kls_list[ai],
            "total_exact_bytes": arm_bytes[ai],
        }
        for ai, arm_mode in enumerate(arm_modes)
    }


def build_multi_depth_retrieval_probe_batch_v80(
    tokenizer: Any,
    *,
    seqlen_diag: int = 512,
    seed: int = 20261219,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Build validated multi-depth NIAH + distractor + genuine shuffled-successor induction batch (`B14`).

    Compact templates fit cleanly even at `seqlen_diag=64` with byte-level tokenizers AND fail closed
    if any row loses its needle, distractor, induction successor, shuffled-successor control, or answer
    prediction positions after tokenization! Returns both target `protected_token_mask` (position `t`)
    and shifted `protected_pred_mask` (position `t - 1`).
    """
    seq_i = _validate_int_strict(seqlen_diag, "seqlen_diag", min_val=64)
    seed_i = _validate_seed_strict(seed, "seed")
    dev = torch.device(device)

    # Compact multi-depth tuples: (key, val, distractor_key, distractor_val, ind_trigger, ind_true_succ, ind_shuf_succ)
    cases = [
        ("K0", "73", "D0", "48", "P0", "Q0", "X0"),
        ("K1", "59", "D1", "20", "P1", "Q1", "X1"),
        ("K2", "84", "D2", "13", "P2", "Q2", "X2"),
    ]
    filler_text = " log ok."
    filler_ids = tokenizer.encode(filler_text, add_special_tokens=False)
    if not filler_ids:
        filler_ids = [1, 2, 3, 4]

    rows_ids: list[list[int]] = []
    rows_ans_src: list[list[bool]] = []
    rows_dist: list[list[bool]] = []
    rows_ind: list[list[bool]] = []
    rows_ind_ctrl: list[list[bool]] = []
    rows_prot: list[list[bool]] = []
    target_spans: list[tuple[int, int]] = []

    for ci, (k_key, k_val, d_key, d_val, ind_a, ind_b, ind_shuf) in enumerate(cases):
        n_ids = tokenizer.encode(f" {k_key}={k_val}.", add_special_tokens=False)
        d_ids = tokenizer.encode(f" {d_key}={d_val}.", add_special_tokens=False)
        # Genuine matched induction pair (trigger + true successor) vs shuffled-successor control (trigger + shuffled successor)!
        ia_ids = tokenizer.encode(f" {ind_a}", add_special_tokens=False)
        ib_ids = tokenizer.encode(f":{ind_b}.", add_special_tokens=False)
        ic_ids = tokenizer.encode(f":{ind_shuf}.", add_special_tokens=False)
        q_pre_ids = tokenizer.encode(f" {ind_a}:{ind_b} {k_key}=", add_special_tokens=False)
        q_ans_ids = tokenizer.encode(f"{k_val}", add_special_tokens=False)
        if not n_ids or not d_ids or not ia_ids or not ib_ids or not ic_ids or not q_pre_ids or not q_ans_ids:
            raise ValueError("Tokenizer produced empty segment for retrieval probe template (`B14`)")

        core_len = len(n_ids) + len(d_ids) + len(ia_ids) + len(ib_ids) + len(ia_ids) + len(ic_ids) + len(q_pre_ids) + len(q_ans_ids)
        if core_len + 6 > seq_i:
            raise ValueError(
                f"seqlen_diag={seq_i} too short to retain intact needle/distractor/induction/answer spans "
                f"(core tokenized length={core_len} + 6 min filler > {seq_i}, `B14`)."
            )
        budget_fill = seq_i - core_len
        depth_frac = (0.15, 0.45, 0.70)[ci]
        pre_n = max(2, min(budget_fill - 4, int(budget_fill * depth_frac)))
        mid_n = max(2, (budget_fill - pre_n) // 2)
        post_n = budget_fill - pre_n - mid_n

        def _tile_fill(n_tok: int, offset: int) -> list[int]:
            return [filler_ids[(offset + j) % len(filler_ids)] for j in range(n_tok)]

        seq: list[int] = []
        ans_m: list[bool] = []
        dist_m: list[bool] = []
        ind_m: list[bool] = []
        ind_cm: list[bool] = []
        prot_m: list[bool] = []

        def _append_seg(toks: list[int], is_ans: bool = False, is_dist: bool = False, is_ind: bool = False, is_ic: bool = False, is_prot: bool = False) -> None:
            seq.extend(toks)
            ans_m.extend([is_ans] * len(toks))
            dist_m.extend([is_dist] * len(toks))
            ind_m.extend([is_ind] * len(toks))
            ind_cm.extend([is_ic] * len(toks))
            prot_m.extend([is_prot] * len(toks))

        # Exact-length assembly (NO silent truncation of needles, distractors, induction controls, or answers!)
        _append_seg(_tile_fill(pre_n, seed_i + ci * 13))
        _append_seg(n_ids, is_ans=True)
        # Shuffled-successor induction control: trigger `ind_a` followed by shuffled successor `ind_shuf`
        _append_seg(ia_ids)
        _append_seg(ic_ids, is_ic=True)
        _append_seg(_tile_fill(mid_n, seed_i + ci * 31))
        _append_seg(d_ids, is_dist=True)
        # True induction pair: trigger `ind_a` followed by true successor `ind_b`
        _append_seg(ia_ids)
        _append_seg(ib_ids, is_ind=True)
        _append_seg(_tile_fill(post_n, seed_i + ci * 43))
        ans_start = len(seq) + len(q_pre_ids)
        _append_seg(q_pre_ids, is_prot=False)
        _append_seg(q_ans_ids, is_prot=True)

        if len(seq) != seq_i or not (any(ans_m) and any(dist_m) and any(ind_m) and any(ind_cm) and any(prot_m) and ans_start >= 1):
            raise ValueError(f"Row {ci}: failed post-tokenization retrieval mask validation (`B14`)")

        rows_ids.append(seq)
        rows_ans_src.append(ans_m)
        rows_dist.append(dist_m)
        rows_ind.append(ind_m)
        rows_ind_ctrl.append(ind_cm)
        rows_prot.append(prot_m)
        target_spans.append((ans_start, seq_i))

    prot_t = torch.tensor(rows_prot, dtype=torch.bool, device=dev)
    return {
        "input_ids": torch.tensor(rows_ids, dtype=torch.int64, device=dev),
        "answer_source_mask": torch.tensor(rows_ans_src, dtype=torch.bool, device=dev),
        "distractor_mask": torch.tensor(rows_dist, dtype=torch.bool, device=dev),
        "induction_mask": torch.tensor(rows_ind, dtype=torch.bool, device=dev),
        "induction_control_mask": torch.tensor(rows_ind_ctrl, dtype=torch.bool, device=dev),
        "protected_token_mask": prot_t,
        "protected_pred_mask": _shift_target_mask_to_pred_positions_v80(prot_t),
        "target_spans": target_spans,
    }


@torch.no_grad()
def evaluate_protected_retrieval_em_v80(
    model: nn.Module,
    input_ids: Tensor,             # [B, T]
    protected_token_mask: Tensor,  # [B, T] bool (answer tokens at t, predicted from hidden state at t-1!)
    *,
    h_teacher: Tensor | None = None,
    vocab_chunk_size: int = 8192,
) -> dict[str, float]:
    """Compute exact chunked-vocab next-token EM, first-miss rate, target logit margin & protected answer KL (`B14`/`B16`)."""
    bsz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
    dev = input_ids.device
    lm_head_w = model.get_output_embeddings().weight.detach()
    v_size = int(lm_head_w.size(0))
    v_chk = min(_validate_int_strict(vocab_chunk_size, "vocab_chunk_size", min_val=1), max(1, v_size - 1)) if v_size > 1 else 1

    h_s = _extract_model_final_hidden_v80(model, input_ids).view(bsz, t_len, -1)
    # Predict token `input_ids[:, 1:]` from hidden states `h_s[:, :-1]` where `protected_token_mask[:, 1:]` is True!
    h_pred = h_s[:, :-1, :].reshape(-1, int(h_s.size(-1)))
    tgt_ids = input_ids[:, 1:].reshape(-1)
    p_mask = protected_token_mask[:, 1:].to(device=dev, dtype=torch.bool).reshape(-1)

    # Chunked argmax + exact target vs best-rival logit margin (ZERO `[N, V]` alloc!)
    n_pred = int(h_pred.size(0))
    best_val = torch.full((n_pred,), float("-inf"), device=dev, dtype=torch.float64)
    best_tok = torch.zeros((n_pred,), device=dev, dtype=torch.int64)
    tgt_logit = torch.full((n_pred,), float("-inf"), device=dev, dtype=torch.float64)
    rival_logit = torch.full((n_pred,), float("-inf"), device=dev, dtype=torch.float64)
    h_f64 = h_pred.to(dtype=torch.float64)
    for v0 in range(0, v_size, v_chk):
        v1 = min(v_size, v0 + v_chk)
        logits_b = h_f64 @ lm_head_w[v0:v1].to(dtype=torch.float64).t()
        blk_max, blk_arg = logits_b.max(dim=-1)
        upd = blk_max > best_val
        best_val = torch.where(upd, blk_max, best_val)
        best_tok = torch.where(upd, blk_arg + v0, best_tok)
        v_ids = torch.arange(v0, v1, device=dev, dtype=torch.int64).unsqueeze(0)
        is_tgt = v_ids == tgt_ids.unsqueeze(1)
        t_blk = torch.where(is_tgt, logits_b, torch.full_like(logits_b, float("-inf"))).amax(dim=-1)
        r_blk = torch.where(~is_tgt, logits_b, torch.full_like(logits_b, float("-inf"))).amax(dim=-1)
        tgt_logit = torch.maximum(tgt_logit, t_blk)
        rival_logit = torch.maximum(rival_logit, r_blk)

    # Exact-match across each batch item's protected span + token accuracy + margin + first-miss (§2.4)
    tok_hit = (best_tok == tgt_ids) & p_mask
    p_cnt = p_mask.to(dtype=torch.float64).sum().clamp_min(1.0)
    tok_em = float((tok_hit.to(dtype=torch.float64).sum() / p_cnt).item())
    span_hit_b = ((best_tok == tgt_ids) | (~p_mask)).view(bsz, t_len - 1).all(dim=-1)
    has_span_b = p_mask.view(bsz, t_len - 1).any(dim=-1)
    exact_span_em = float(
        ((span_hit_b & has_span_b).to(dtype=torch.float64).sum() / has_span_b.to(dtype=torch.float64).sum().clamp_min(1.0)).item()
    )
    margin_vec = torch.where(p_mask & torch.isfinite(tgt_logit) & torch.isfinite(rival_logit), tgt_logit - rival_logit, torch.zeros_like(tgt_logit))
    mean_margin = float((margin_vec.sum() / p_cnt).item())

    out_d: dict[str, float] = {
        "protected_token_em": tok_em,
        "protected_span_em": exact_span_em,
        "protected_first_miss_rate": 1.0 - exact_span_em,
        "protected_mean_logit_margin": mean_margin,
    }
    if h_teacher is not None:
        h_t_pred = h_teacher.view(bsz, t_len, -1)[:, :-1, :].reshape(-1, int(h_s.size(-1)))
        kl_p, _ = streamed_terminal_kl_from_hidden_v80(
            h_t_pred, h_pred, lm_head_w, vocab_chunk_size=v_chk, token_weights=p_mask.to(dtype=torch.float64)
        )
        out_d["protected_answer_kl"] = float(kl_p.item())
    return out_d


# ============================================================================
# SECTION 10: Hardened 4-Dtype FakeCUDA Purity Audit (`#666`, `#786`)
# ============================================================================


def _run_hardened_fake_cuda_purity_audit_v80() -> dict[str, Any]:
    """Hardened 4-dtype (`BF16`/`FP16`/`FP32`/`FP64`) FakeCUDA dispatch spy with 8/8 positive controls (`#666`)."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    forbidden_substrings = (
        "_local_scalar_dense",
        "lift_fresh",
        "nonzero",
        "bincount",
        "aten.equal",
        "linalg_",
    )

    class _HardenedPuritySpy(TorchDispatchMode):
        def __init__(self, quad_t: int, quad_v: int) -> None:
            self.ops = 0
            self.quad_t = quad_t
            self.quad_v = quad_v
            self.violations: list[str] = []

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            kwargs = kwargs or {}
            self.ops += 1
            name = str(func)
            for bad in forbidden_substrings:
                if bad in name:
                    self.violations.append(f"forbidden_op:{name}")
            if "aten.index.Tensor" in name:
                # Reject boolean-mask indexing (dynamic output shape -> CUDA host sync!)
                for a in args:
                    if isinstance(a, (list, tuple)):
                        for sub in a:
                            if isinstance(sub, Tensor) and sub.dtype == torch.bool:
                                self.violations.append(f"bool_index:{name}")
            out = func(*args, **kwargs)
            outs = out if isinstance(out, (tuple, list)) else (out,)
            for t in outs:
                if isinstance(t, Tensor):
                    if t.device.type != "cuda":
                        self.violations.append(f"non_cuda:{name}:{t.device}")
                    # B16: Unconditional quadratic/full-vocab trapping (NO size thresholds hiding small fixtures!)
                    if t.ndim >= 2 and self.quad_t > 1 and t.shape[-1] == self.quad_t and t.shape[-2] == self.quad_t:
                        self.violations.append(f"quad_attn:{name}:{tuple(t.shape)}")
                    if t.ndim == 2 and self.quad_v > 1 and t.shape[-1] == self.quad_v and t.shape[0] > 1:
                        self.violations.append(f"full_vocab_logits:{name}:{tuple(t.shape)}")
            return out

    # 8/8 Positive Controls proving the spy genuinely catches every forbidden class!
    pos_controls: dict[str, bool] = {}
    with FakeTensorMode():
        x_c = torch.zeros((4, 4), device="cuda", dtype=torch.float32)

        def _check_trap(label: str, fn: Callable[[], Any]) -> None:
            with _HardenedPuritySpy(64, 256) as sp:
                try:
                    fn()
                except Exception:
                    pass
            pos_controls[label] = len(sp.violations) > 0

        _check_trap("cpu_factory_trapped", lambda: torch.zeros((2,), device="cpu"))
        _check_trap("lift_fresh_trapped", lambda: torch.tensor([1, 2], device="cuda"))
        _check_trap("nonzero_trapped", lambda: (x_c > 0).nonzero())
        _check_trap("bincount_trapped", lambda: torch.bincount(torch.zeros((4,), device="cuda", dtype=torch.int64)))
        _check_trap("bool_index_trapped", lambda: x_c[x_c > 0])
        _check_trap("linalg_trapped", lambda: torch.linalg.solve_triangular(torch.eye(4, device="cuda"), x_c, upper=False))
        _check_trap("quad_attn_trapped", lambda: torch.zeros((1, 2, 64, 64), device="cuda"))
        _check_trap("full_vocab_trapped", lambda: torch.zeros((32, 256), device="cuda"))

    if not all(pos_controls.values()):
        raise AssertionError(f"FakeCUDA positive control failed: {pos_controls}")

    # 4-Dtype Full Kernel Purity Sweep (`BF16`, `FP16`, `FP32`, `FP64`)
    per_dtype_ops: dict[str, int] = {}
    total_traps = 0
    for dt_name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32), ("fp64", torch.float64)):
        with FakeTensorMode():
            dev = torch.device("cuda:0")
            bsz, t_l, h_q, h_kv, d_k = 1, 96, 4, 2, 16
            q = torch.zeros((bsz, t_l, h_q, d_k), device=dev, dtype=dt)
            k = torch.zeros((bsz, t_l, h_kv, d_k), device=dev, dtype=dt)
            v = torch.zeros((bsz, t_l, h_kv, d_k), device=dev, dtype=dt)
            ans_m = torch.zeros((bsz, t_l), device=dev, dtype=torch.bool)
            h_t = torch.zeros((32, 16), device=dev, dtype=dt)
            h_s = torch.zeros((32, 16), device=dev, dtype=dt)
            w_lm = torch.zeros((256, 16), device=dev, dtype=dt)
            g_rms = torch.ones((16,), device=dev, dtype=dt)

            with _HardenedPuritySpy(t_l, 256) as sp:
                # 1. Probe 1 streaming attention anatomy
                _ = gpu_attention_anatomy_probe_v80(
                    q, k, windows=(16, 32), sink_tokens=4, answer_source_mask=ans_m, query_tile=32, key_tile=32
                )
                # 2. Rank-3 WY-fused Design-D + W=0 pure_delta ablation
                p3 = make_default_design_d_params_v80(h_kv, h_q // h_kv, window_size=16, sink_tokens=4, write_rank=3, device=dev, dtype=dt)
                _ = design_d_rank_p_attention_v80(q, k, v, p3, query_tile=32)
                p0 = make_default_design_d_params_v80(h_kv, h_q // h_kv, window_size=0, sink_tokens=0, write_rank=1, device=dev, dtype=dt)
                _ = design_d_rank_p_attention_v80(q, k, v, p0, query_tile=32)
                # 2b. Pure-GPU Rank-2 Design-D candidate calibration (ZERO linalg_*, ZERO host sync!)
                _ = calibrate_design_d_rank_p_group_v80(
                    q[:, :24], k[:, :24], v[:, :24], window_size=8, sink_tokens=2, write_rank=2,
                    decay_grid=(0.0, 1e-2), beta0_grid=(0.0, 0.25), gamma_extra_grid=(0.0, 0.25),
                    query_tile=12, key_tile=12,
                )
                # 3. Strictly causal bounded O(1) retrieval archive
                _ = adaptive_bounded_archive_attention_v80(q, k, v, archive_capacity=64, window_size=16, sink_tokens=4, query_tile=32)
                # 4. Intra-layer KV-group split (group 0 = adaptive_bounded, group 1 = design_d rank-2)
                _ = intra_layer_group_split_attention_v80(
                    q,
                    k,
                    v,
                    [
                        GroupRoutingSpecV80(op_mode="adaptive_bounded", window_size=16, sink_tokens=4, archive_capacity=64, rotary_dim=8),
                        GroupRoutingSpecV80(op_mode="design_d", window_size=16, sink_tokens=4, write_rank=2, rotary_dim=8),
                    ],
                    query_tile=32,
                )
                # 5. Streamed chunked-vocab KL (chunk=64 < V=256 -> ZERO [32, 256] alloc!)
                _ = streamed_terminal_kl_from_hidden_v80(h_t, h_s, w_lm, vocab_chunk_size=64)
                # 6. Signed pairwise interactions
                _ = compute_signed_pairwise_interaction_matrix_v80(
                    torch.zeros((), device=dev, dtype=torch.float64),
                    torch.zeros((4,), device=dev, dtype=torch.float64),
                    torch.zeros((4, 4), device=dev, dtype=torch.float64),
                )
                # 7. Joint Bellman DP + optimality certificate + exact 2^w pairwise-interaction DP
                _ = gpu_joint_bellman_dp_certified_v80(
                    torch.zeros((6, 2), device=dev, dtype=torch.float64),
                    torch.zeros((6, 2), device=dev, dtype=torch.float64),
                    torch.ones((6, 2), device=dev, dtype=torch.int64),
                    torch.zeros((6, 2), device=dev, dtype=torch.int64),
                    torch.ones((6, 2), device=dev, dtype=torch.bool),
                    4,
                )
                _ = gpu_pairwise_interaction_bellman_dp_v80(
                    torch.zeros((6, 2), device=dev, dtype=torch.float64),
                    torch.ones((6, 2), device=dev, dtype=torch.int64),
                    torch.ones((6, 2), device=dev, dtype=torch.bool),
                    6,
                    (0, 2, 4),
                    torch.zeros((3, 3), device=dev, dtype=torch.float64),
                )
                # 7b. Pure-GPU equal-byte split planner (`B17`: 0 lift_fresh, 0 host syncs!)
                _ = build_matched_byte_split_plan_gpu_v80(
                    torch.zeros((4, 2), device=dev, dtype=torch.float64),
                    torch.zeros((4, 2), device=dev, dtype=torch.float64),
                    n_retained_groups=2,
                    retained_mode="static_dyadic",
                    seqlen=8192,
                    converted_window=32,
                    n_w26_groups=2,
                    head_dim=8,
                )
                # 8. Scale-preserving FFN scores + sequential eta-adaptive protected ridge (primal & dual)
                _ = scale_preserving_suffix_ffn_scores_v80(
                    torch.ones((4, 4), device=dev, dtype=dt),
                    torch.ones((4,), device=dev, dtype=dt),
                )
                _ = sequential_eta_adaptive_protected_ridge_v80(
                    torch.zeros((16, 8), device=dev, dtype=dt),
                    torch.zeros((8, 8), device=dev, dtype=dt),
                    torch.zeros((16, 8), device=dev, dtype=dt),
                    torch.zeros((16, 8), device=dev, dtype=dt),
                    eta_grid=(0.0, 0.5),
                    mu_grid=(1e-2,),
                    protected_b=torch.ones((2, 8), device=dev, dtype=dt),
                    use_dual=False,
                )
                _ = sequential_eta_adaptive_protected_ridge_v80(
                    torch.zeros((8, 16), device=dev, dtype=dt),
                    torch.zeros((8, 16), device=dev, dtype=dt),
                    torch.zeros((8, 8), device=dev, dtype=dt),
                    torch.zeros((8, 8), device=dev, dtype=dt),
                    eta_grid=(0.0, 1.0),
                    mu_grid=(1e-2,),
                    use_dual=True,
                )
                # 9. Streamed terminal RMSNorm Newton-CG (default vocab_chunk_size=8192 clamped strictly < V=256 `B16`!)
                _ = streamed_terminal_rmsnorm_newton_cg_v80(
                    h_t, h_s, g_rms, w_lm, newton_steps=1, cg_iters=4
                )
            per_dtype_ops[dt_name] = sp.ops
            total_traps += len(sp.violations)
            if sp.violations:
                raise AssertionError(f"FakeCUDA purity violation in {dt_name}: {sp.violations[:10]}")

            # B16: Verify Astra's exact miniature default-tile fixtures (T=64, T=11, V=257, V=103) produce ZERO full allocations!
            with _HardenedPuritySpy(64, 257) as sp_b16a:
                _ = gpu_attention_anatomy_probe_v80(
                    torch.zeros((1, 64, 4, 16), device=dev, dtype=dt),
                    torch.zeros((1, 64, 2, 16), device=dev, dtype=dt),
                    windows=(16, 32),
                    sink_tokens=4,
                )
                _ = streamed_terminal_kl_from_hidden_v80(
                    torch.zeros((33, 16), device=dev, dtype=dt),
                    torch.zeros((33, 16), device=dev, dtype=dt),
                    torch.zeros((257, 16), device=dev, dtype=dt),
                )
            if sp_b16a.violations:
                raise AssertionError(f"B16 default-tile violation (64/257) in {dt_name}: {sp_b16a.violations[:10]}")
            with _HardenedPuritySpy(11, 103) as sp_b16b:
                _ = calibrate_design_d_rank_p_group_v80(
                    torch.zeros((1, 11, 4, 8), device=dev, dtype=dt),
                    torch.zeros((1, 11, 2, 8), device=dev, dtype=dt),
                    torch.zeros((1, 11, 2, 8), device=dev, dtype=dt),
                    window_size=4,
                    sink_tokens=2,
                    write_rank=1,
                    decay_grid=(0.0,),
                    beta0_grid=(0.0,),
                )
                _ = streamed_terminal_rmsnorm_newton_cg_v80(
                    torch.zeros((11, 8), device=dev, dtype=dt),
                    torch.zeros((11, 8), device=dev, dtype=dt),
                    torch.ones((8,), device=dev, dtype=dt),
                    torch.zeros((103, 8), device=dev, dtype=dt),
                    newton_steps=1,
                    cg_iters=2,
                )
            if sp_b16b.violations:
                raise AssertionError(f"B16 default-tile violation (11/103) in {dt_name}: {sp_b16b.violations[:10]}")
            with _HardenedPuritySpy(32, 257) as sp_b16c:
                # B16: Direct Design-D with T=W=32 and default query_tile=64 must NEVER materialize [*, 32, 32]!
                p_w32 = make_default_design_d_params_v80(2, 2, window_size=32, sink_tokens=4, write_rank=1, device=dev, dtype=dt)
                _ = design_d_rank_p_attention_v80(
                    torch.zeros((1, 32, 4, 8), device=dev, dtype=dt),
                    torch.zeros((1, 32, 2, 8), device=dev, dtype=dt),
                    torch.zeros((1, 32, 2, 8), device=dev, dtype=dt),
                    p_w32,
                )
            if sp_b16c.violations:
                raise AssertionError(f"B16 direct Design-D T=W=32 violation in {dt_name}: {sp_b16c.violations[:10]}")
            per_dtype_ops[dt_name] += sp_b16a.ops + sp_b16b.ops + sp_b16c.ops

    # Full-model Qwen2ForCausalLM FakeTensorMode(device="cuda:0") masked prefill + UNMODIFIED diagnostic purity (`B16`/`B17`!)
    from transformers import Qwen2Config, Qwen2ForCausalLM

    qcfg_fk = Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    with FakeTensorMode():
        dev = torch.device("cuda:0")
        with torch.device(dev):
            m_fk = Qwen2ForCausalLM(qcfg_fk).eval()
        split_fk = [
            [
                GroupRoutingSpecV80(op_mode="adaptive_bounded", window_size=16, sink_tokens=4, archive_capacity=48, rotary_dim=8),
                GroupRoutingSpecV80(op_mode="design_d", window_size=16, sink_tokens=4, write_rank=2, rotary_dim=8),
            ]
            for _ in range(2)
        ]
        patch_hf_model_dense_to_hybrid_v80(m_fk, split_fk, query_tile=32)
        ids_fk = torch.zeros((1, 96), device=dev, dtype=torch.int64)
        mask_fk = torch.ones((1, 96), device=dev, dtype=torch.int64)
        with _HardenedPuritySpy(96, 256) as sp_hf:
            _ = _extract_model_final_hidden_v80(m_fk, ids_fk, attention_mask=mask_fk)
        unpatch_hf_model_dense_to_hybrid_v80(m_fk)
        if sp_hf.violations:
            raise AssertionError(f"Full-model Qwen2 FakeCUDA masked prefill violation: {sp_hf.violations[:10]}")
        # B16: Patched exact Qwen2 with T=37 and default query_tile=64 must NEVER materialize [*, 37, 37]!
        exact_fk = [
            [GroupRoutingSpecV80(op_mode="exact", window_size=16, sink_tokens=4, page_size=16, rotary_dim=8) for _ in range(2)]
            for _ in range(2)
        ]
        patch_hf_model_dense_to_hybrid_v80(m_fk, exact_fk)
        with _HardenedPuritySpy(37, 256) as sp_hf37:
            _ = _extract_model_final_hidden_v80(m_fk, torch.zeros((1, 37), device=dev, dtype=torch.int64))
        unpatch_hf_model_dense_to_hybrid_v80(m_fk)
        if sp_hf37.violations:
            raise AssertionError(f"B16 Qwen2 T=37 default-tile violation: {sp_hf37.violations[:10]}")
        # B16/B17: Unmodified pure-device diagnostic (`run_three_probe_diagnostic_gpu_v80`) on T=37 must have
        # ZERO full-attention [*,37,37] allocs AND ZERO host syncs (`_local_scalar_dense` / `lift_fresh`)!
        cfg_fk_diag = DenseToHybridRecipeConfigV80(
            anatomy_windows=(8, 16), sink_tokens=2, page_size=16, adaptive_window=16, query_tile=16, key_tile=16, vocab_chunk_size=64, top_risk_sites=4
        )
        with _HardenedPuritySpy(37, 256) as sp_diag37:
            _ = run_three_probe_diagnostic_gpu_v80(
                m_fk, torch.zeros((1, 37), device=dev, dtype=torch.int64), cfg_fk_diag, probe_w26=False, calibrate_design_d=False
            )
        if sp_diag37.violations:
            raise AssertionError(f"B16/B17 unmodified FakeCUDA diagnostic violation: {sp_diag37.violations[:10]}")
        hf_fake_ops = sp_hf.ops + sp_hf37.ops + sp_diag37.ops

    return {
        "positive_controls": pos_controls,
        "positive_controls_passed": f"{sum(pos_controls.values())}/{len(pos_controls)}",
        "per_dtype_ops": per_dtype_ops,
        "full_model_qwen2_masked_ops": hf_fake_ops,
        "total_ops": sum(per_dtype_ops.values()) + hf_fake_ops,
        "fake_cuda_purity_traps": total_traps,
    }


# ============================================================================
# SECTION 11: Comprehensive Self-Test, Synthetic Smoke & Live GPU Entry Point
# ============================================================================


def _require_v80(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def run_self_test_v80() -> dict[str, Any]:
    """Comprehensive synthetic verification suite covering all Lean #44 ledgers, operators, DP, & 4-dtype FakeCUDA."""
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    torch.manual_seed(20261219)

    # --- TEST 1: Exact Parameter & Streaming Cache Ledgers (Lean `parameters`/`windows`/`cache8`/`cache128`) ---
    p_led = qwen25_0p5b_parameter_ledger_v80()
    _require_v80(p_led["dense_total_params"] == 494_032_768, "dense_total_params mismatch")
    _require_v80(p_led["four_tier_vocab_params"] == 73_170_944, "four_tier_vocab_params mismatch")
    _require_v80(p_led["vocab_saving_params"] == 62_963_712, "vocab_saving_params mismatch")
    _require_v80(p_led["vocab_saving_in_ffn_groups"] == 183, "vocab_saving_in_ffn_groups mismatch")
    _require_v80(p_led["student_57_params"] == 411_457_408, "student_57_params mismatch")
    _require_v80(p_led["student_104_params"] == 395_286_400, "student_104_params mismatch")
    _require_v80(p_led["student_105_params"] == 394_942_336, "student_105_params mismatch")
    _require_v80(
        5 * p_led["student_105_params"] <= 4 * p_led["dense_total_params"] < 5 * p_led["student_104_params"],
        "20% threshold witness mismatch",
    )

    c8 = exact_streaming_cache_ledger_v80(8192)
    c128 = exact_streaming_cache_ledger_v80(131072)
    _require_v80(c8["dense_bytes"] == 100_663_296 and c8["static_dyadic_nodes"] == 19, "8K dense/dyadic mismatch")
    _require_v80(
        c8["design_d_layer_bytes"] == {"16": 44_560, "26": 49_680, "32": 52_752, "64": 69_136, "128": 101_904, "256": 167_440},
        "design_d_layer_bytes mismatch",
    )
    # B01: Noncanonical storage geometry checks (static AND adaptive full/bounded exact geometry forwarding!)
    _require_v80(
        compute_group_storage_bytes_v80("static_dyadic", 8192, window_size=16, sink_tokens=2, head_dim=8) == 17_088,
        "B01 noncanonical static_dyadic storage mismatch",
    )
    _require_v80(
        compute_group_storage_bytes_v80("adaptive_full", 96, window_size=16, sink_tokens=2, page_size=16, head_dim=8) == 5_338,
        "B01 adaptive_full T=96,d=8,W=16,S=2 storage mismatch",
    )
    _require_v80(
        compute_group_storage_bytes_v80("adaptive_full", 128, window_size=256, sink_tokens=4, page_size=16, head_dim=64) == 34_008,
        "B01 adaptive_full T=128,d=64,W=256,S=4 storage mismatch",
    )
    _require_v80(
        compute_group_storage_bytes_v80("adaptive_full", 512, window_size=256, sink_tokens=4, page_size=16, head_dim=64) == 187_848,
        "B01 adaptive_full T=512,d=64,W=256,S=4 storage mismatch",
    )
    _require_v80(
        compute_group_storage_bytes_v80("adaptive_bounded", 8192, archive_capacity=96, window_size=16, sink_tokens=2, page_size=16, head_dim=8) == 5_338,
        "B01 adaptive_bounded geometry forwarding mismatch",
    )
    # B13: Verify cache ledger passes authoritative eval_suite_v73.assert_strict_rfc8259_json (str keys only!)
    eval73_st = _import_sibling_module("eval_suite_v73")
    eval73_st.assert_strict_rfc8259_json(c8)
    eval73_st.assert_strict_rfc8259_json(c128)
    _require_v80(
        c8["d18_bytes"] == 2_577_984 and c8["d16_bytes"] == 3_018_368 and c8["d12_bytes"] == 3_899_136,
        "8K D18/D16/D12 bytes mismatch",
    )
    _require_v80(c8["d18_split_equal_bytes"] == 2_577_984, "D18 equal-byte split mismatch")
    _require_v80(
        c8["adaptive_slots"] == 1020 and c8["adaptive_1group_bytes"] == 3_119_568 and c8["adaptive_2group_bytes"] == 6_135_740,
        "8K adaptive_full ledger mismatch",
    )
    _require_v80(c8["r2_unrestricted_adaptive_12g_36w64_bytes"] == 38_679_264, "R2 unrestricted adaptive mismatch")
    _require_v80(
        c8["bounded_cap1024_1group_bytes"] == 386_768 and c8["bounded_4g_44w64_bytes"] == 3_068_064,
        "8K bounded archive ledger mismatch",
    )
    _require_v80(c128["dense_bytes"] == 1_610_612_736 and c128["static_dyadic_nodes"] == 31, "128K dense/dyadic mismatch")
    _require_v80(
        c128["d18_bytes"] == 3_076_800 and c128["d16_bytes"] == 3_683_456 and c128["d12_bytes"] == 4_896_768,
        "128K D18/D16/D12 mismatch",
    )
    _require_v80(c128["adaptive_slots"] == 16_380 and c128["adaptive_2group_bytes"] == 98_280_380, "128K adaptive_full mismatch")
    ooc14 = plan_out_of_core_14b_residency_v80()
    _require_v80(
        ooc14["total_weight_bytes"] == 29_540_067_328 and ooc14["frame_bytes"] == 41_943_040 and ooc14["fits_2slot_out_of_core"],
        "14B OOC residency ledger mismatch",
    )

    # --- TEST 2: Exact Rank-P WY Fusion vs Sequential FP64 Across All 7 Required Edge Cases (§2.6) ---
    max_wy_err = 0.0
    for case_name, init_nonzero, zero_beta, collinear in (
        ("zero_state", False, False, False),
        ("nonzero_state", True, False, False),
        ("zero_beta_identity", True, True, False),
        ("near_collinear_keys", True, False, True),
    ):
        x_s = torch.randn((2, 2, 9, 8), dtype=torch.float64, device=dev) if init_nonzero else torch.zeros((2, 2, 9, 8), dtype=torch.float64, device=dev)
        ks = torch.randn((2, 2, 3, 8), dtype=torch.float64, device=dev)
        if collinear:
            ks[:, :, 1, :] = ks[:, :, 0, :] + 1e-6 * torch.randn_like(ks[:, :, 0, :])
            ks[:, :, 2, :] = ks[:, :, 0, :] - 1e-6 * torch.randn_like(ks[:, :, 0, :])
        ks = ks / ks.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        vs = torch.randn((2, 2, 3, 9), dtype=torch.float64, device=dev)
        bs = torch.zeros((2, 2, 3), dtype=torch.float64, device=dev) if zero_beta else torch.tensor([[[0.3, 0.7, 0.5]]], dtype=torch.float64, device=dev).expand(2, 2, 3)
        s_wy = wy_fused_physical_delta_step_v80(x_s, ks, vs, bs)
        s_seq = x_s.clone()
        for pi in range(3):
            kp = ks[..., pi, :]
            vp = vs[..., pi, :]
            bp = bs[..., pi : pi + 1]
            s_seq = s_seq + torch.einsum("...m,...d->...md", bp * (vp - torch.einsum("...md,...d->...m", s_seq, kp)), kp)
        err = float((s_wy - s_seq).abs().amax().item())
        max_wy_err = max(max_wy_err, err)
        if err > 1e-13:
            raise AssertionError(f"WY fusion parity failed on {case_name}: err={err}")
        if zero_beta and float((s_wy - x_s).abs().amax().item()) > 0.0:
            raise AssertionError("Theorem 8 violation: beta=0 write was not exact identity!")

    # Verify Design-D Rank-3 with gamma_extra=0 matches Rank-1 BIT-FOR-BIT across doc boundaries & empty remote prefixes!
    q_d = torch.randn((2, 28, 4, 8), dtype=torch.float64, device=dev)
    k_d = torch.randn((2, 28, 2, 8), dtype=torch.float64, device=dev)
    v_d = torch.randn((2, 28, 2, 8), dtype=torch.float64, device=dev)
    docs_d = torch.cat([torch.zeros((2, 14), dtype=torch.int64, device=dev), torch.ones((2, 14), dtype=torch.int64, device=dev)], dim=1)
    p1_d = make_default_design_d_params_v80(2, 2, window_size=4, sink_tokens=2, write_rank=1, device=dev, dtype=torch.float64)
    p3_pad = _dc_replace(p1_d, write_rank=3)
    o_r1, st_r1 = design_d_rank_p_attention_v80(q_d, k_d, v_d, p1_d, doc_ids=docs_d)
    o_r3, st_r3 = design_d_rank_p_attention_v80(q_d, k_d, v_d, p3_pad, doc_ids=docs_d)
    pad_err = float((o_r1 - o_r3).abs().amax().item())
    if pad_err > 1e-14:
        raise AssertionError(f"Theorem 8 rank-padding inclusion failed: pad_err={pad_err}")

    # Verify explicit W=0, S=0 pure-recurrent ablation (`pure_delta`) runs cleanly + future-NaN isolation!
    p0_d = make_default_design_d_params_v80(2, 2, window_size=0, sink_tokens=0, write_rank=1, device=dev, dtype=torch.float64)
    o_pure, _ = design_d_rank_p_attention_v80(q_d, k_d, v_d, p0_d, doc_ids=docs_d)
    if not bool(torch.isfinite(o_pure).all().item()):
        raise AssertionError("W=0 pure_delta ablation produced non-finite outputs!")
    k_nan_dd = k_d.clone()
    k_nan_dd[:, -1, :, :] = float("nan")
    o_r1_nan, _ = design_d_rank_p_attention_v80(q_d, k_nan_dd, v_d, p1_d, doc_ids=docs_d)
    if float((o_r1[:, :-1] - o_r1_nan[:, :-1]).abs().amax().item()) > 1e-14:
        raise AssertionError("Design-D future-NaN isolation violated!")

    # B02: Verify Rank-2 calibration monotone inclusion AND exact replay parity (unified key_norm_eps + NaN loss propagation!)
    p_cal1, loss_cal1 = calibrate_design_d_rank_p_group_v80(
        q_d, k_d, v_d, window_size=4, sink_tokens=2, write_rank=1,
        decay_grid=(0.0, 1e-2), beta0_grid=(0.0, 0.25), doc_ids=docs_d, query_tile=14, key_tile=14,
    )
    p_cal2, loss_cal2 = calibrate_design_d_rank_p_group_v80(
        q_d, k_d, v_d, window_size=4, sink_tokens=2, write_rank=2,
        decay_grid=(0.0, 1e-2), beta0_grid=(0.0, 0.25), gamma_extra_grid=(0.0, 0.25), doc_ids=docs_d, query_tile=14, key_tile=14,
    )
    _require_v80(p_cal1.key_norm_eps == 1e-6 and p_cal2.key_norm_eps == 1e-6, "B02 calibration/deploy key_norm_eps mismatch")
    if float((loss_cal2 - loss_cal1).amax().item()) > 1e-12:
        raise AssertionError(f"Theorem 8 monotone calibration violated: rank2={loss_cal2} > rank1={loss_cal1}")
    # B02: BF16 calibration must preserve FP32 scalars (no BF16 truncation reversing Rank-2 vs Rank-1!)
    p_bf1, l_bf1 = calibrate_design_d_rank_p_group_v80(
        q_d.to(dtype=torch.bfloat16), k_d.to(dtype=torch.bfloat16), v_d.to(dtype=torch.bfloat16),
        window_size=4, sink_tokens=2, write_rank=1, decay_grid=(0.0, 1e-2), beta0_grid=(0.0, 0.25),
    )
    p_bf2, l_bf2 = calibrate_design_d_rank_p_group_v80(
        q_d.to(dtype=torch.bfloat16), k_d.to(dtype=torch.bfloat16), v_d.to(dtype=torch.bfloat16),
        window_size=4, sink_tokens=2, write_rank=2, decay_grid=(0.0, 1e-2), beta0_grid=(0.0, 0.25), gamma_extra_grid=(0.0, 0.25),
    )
    _require_v80(p_bf1.s_y.dtype == torch.float32 and p_bf2.s_y.dtype == torch.float32, "B02 BF16 cal params must stay FP32 per §2.2")
    _require_v80(float((l_bf2 - l_bf1).amax().item()) <= 1e-12, "B02 BF16 calibration Rank-2 > Rank-1")
    _, loss_all_nan = calibrate_design_d_rank_p_group_v80(
        q_d, torch.full_like(k_d, float("nan")), v_d, window_size=4, sink_tokens=2, write_rank=1, decay_grid=(0.0,), beta0_grid=(0.0,)
    )
    _require_v80(bool(torch.isnan(loss_all_nan).all().item()), "B02 all-NaN calibration keys must return NaN loss")

    # Verify strictly causal bounded O(1) archive (`adaptive_bounded`):
    # (a) future mutation k[:, -1] = 1e6 must change t < T - 1 by EXACTLY 0.0!
    # (b) future NaN at t = T - 1 must NOT contaminate t < T - 1!
    o_bnd_clean = adaptive_bounded_archive_attention_v80(q_d, k_d, v_d, archive_capacity=10, window_size=4, sink_tokens=2, doc_ids=docs_d)
    k_fut_mut = k_d.clone()
    k_fut_mut[:, -1, :, :] = 1e6
    o_bnd_mut = adaptive_bounded_archive_attention_v80(q_d, k_fut_mut, v_d, archive_capacity=10, window_size=4, sink_tokens=2, doc_ids=docs_d)
    bnd_causality_err = float((o_bnd_clean[:, :-1] - o_bnd_mut[:, :-1]).abs().amax().item())
    if bnd_causality_err > 0.0:
        raise AssertionError(f"adaptive_bounded causality leak detected: err={bnd_causality_err}")
    o_bnd_nan = adaptive_bounded_archive_attention_v80(q_d, k_nan_dd, v_d, archive_capacity=10, window_size=4, sink_tokens=2, doc_ids=docs_d)
    if float((o_bnd_clean[:, :-1] - o_bnd_nan[:, :-1]).abs().amax().item()) > 1e-14:
        raise AssertionError("adaptive_bounded future-NaN isolation violated!")

    # --- TEST 3: Probe 1 Streaming Anatomy Exactness + Future-NaN Isolation (§2.3) ---
    k_nan = k_d.clone()
    k_nan[:, -1, :, :] = float("nan")  # Future NaN at final position must NOT contaminate earlier causal queries!
    q_m = torch.ones((2, 28), dtype=torch.bool, device=dev)
    q_m[:, -1] = False
    rep_clean = gpu_attention_anatomy_probe_v80(q_d, k_d, windows=(4, 8), sink_tokens=2, doc_ids=docs_d, query_mask=q_m, query_tile=8, key_tile=8)
    rep_nan = gpu_attention_anatomy_probe_v80(q_d, k_nan, windows=(4, 8), sink_tokens=2, doc_ids=docs_d, query_mask=q_m, query_tile=8, key_tile=8)
    if float((rep_clean.local_mass - rep_nan.local_mass).abs().amax().item()) > 1e-14:
        raise AssertionError("Probe 1 future-NaN isolation violated!")
    # Partition of unity: local_mass + sink_mass + remote_mass == 1.0!
    mass_sum = rep_clean.local_mass + rep_clean.sink_mass + rep_clean.remote_mass
    if float((mass_sum - 1.0).abs().amax().item()) > 1e-12:
        raise AssertionError(f"Probe 1 mass partition violated: {mass_sum}")
    # B03: Uniform 6-token §1.4 exactness check (remote_copy_score=0, induction_score=0, sink answer source mass=0!)
    q_u6 = torch.zeros((1, 6, 2, 4), dtype=torch.float64, device=dev)
    k_u6 = torch.zeros((1, 6, 1, 4), dtype=torch.float64, device=dev)
    ans_u6 = torch.tensor([[False, False, True, False, False, False]], device=dev)
    ans_snk6 = torch.tensor([[True, False, False, False, False, False]], device=dev)
    ind_u6 = torch.tensor([[False, False, True, False, False, False]], device=dev)
    ind_c6 = torch.tensor([[False, False, False, True, False, False]], device=dev)
    qm_u6 = torch.tensor([[False, False, False, False, False, True]], device=dev)
    rep_u6 = gpu_attention_anatomy_probe_v80(
        q_u6, k_u6, windows=(2, 4), sink_tokens=1, answer_source_mask=ans_u6,
        induction_mask=ind_u6, induction_control_mask=ind_c6, query_mask=qm_u6,
    )
    rep_snk6 = gpu_attention_anatomy_probe_v80(
        q_u6, k_u6, windows=(2, 4), sink_tokens=1, answer_source_mask=ans_snk6, query_mask=qm_u6,
    )
    _require_v80(float(rep_u6.remote_copy_score.abs().amax().item()) <= 1e-14, "B03 uniform remote_copy_score != 0")
    _require_v80(float(rep_u6.induction_score.abs().amax().item()) <= 1e-14, "B03 uniform induction_score != 0")
    _require_v80(float(rep_snk6.remote_copy_mass.abs().amax().item()) <= 1e-14, "B03 sink source leaked into remote_copy_mass")

    # --- TEST 4: Bellman DP Exact Optimality + Dual Certificate vs Exhaustive Enumeration (§2.7–§2.8) ---
    n_st, n_ac = 6, 3
    kl_dp = torch.rand((n_st, n_ac), dtype=torch.float64, device=dev) * 0.5
    ret_dp = torch.rand((n_st, n_ac), dtype=torch.float64, device=dev) * 0.2
    byt_list = [[26376, 34568, 136472] for _ in range(n_st)]
    max_b_dp = 2 * 136472 + 4 * 34568
    bins_list, b_bins, u_b, is_ex, r_b = compute_exact_gcd_byte_bins_v80(byt_list, max_b_dp)
    _require_v80(is_ex and r_b == 0, "Expected exact GCD discretization for test 4")
    cert_dp = gpu_joint_bellman_dp_certified_v80(
        kl_dp,
        ret_dp,
        torch.tensor(byt_list, dtype=torch.int64, device=dev),
        torch.tensor(bins_list, dtype=torch.int64, device=dev),
        torch.ones((n_st, n_ac), dtype=torch.bool, device=dev),
        b_bins,
        price_kl=1.0,
        price_ret=4.0,
        price_bytes=1e-9,
        unit_bytes=u_b,
        discretization_exact=is_ex,
        max_bin_rounding_bytes=r_b,
    )
    _require_v80(bool(cert_dp.feasible.item()), "Bellman DP test 4 unexpectedly infeasible")
    # Brute-force enumerate all 3^6 = 729 paths!
    best_bf = float("inf")
    import itertools as _it

    for combo in _it.product(range(n_ac), repeat=n_st):
        tb = sum(byt_list[i][combo[i]] for i in range(n_st))
        if tb <= max_b_dp:
            sc = sum(1.0 * float(kl_dp[i, combo[i]]) + 4.0 * float(ret_dp[i, combo[i]]) + 1e-9 * byt_list[i][combo[i]] for i in range(n_st))
            if sc < best_bf:
                best_bf = sc
    dp_cost = float(cert_dp.selected_scalar_cost.item())
    dp_gap = float(cert_dp.certified_gap.item())
    if abs(dp_cost - best_bf) > 1e-12 or dp_gap > 1e-10:
        raise AssertionError(f"Bellman DP optimality mismatch: dp={dp_cost}, bf={best_bf}, gap={dp_gap}")

    # Verify exact 2^w Pairwise-Interaction Bellman DP vs brute-force enumeration (`§2.7`)!
    pi_cost = torch.rand((8, 2), dtype=torch.float64, device=dev) * 0.5
    pi_bins = torch.tensor([[0, 1] for _ in range(8)], dtype=torch.int64, device=dev)
    pi_risk = (0, 2, 4, 6)
    i_raw = (torch.rand((4, 4), dtype=torch.float64, device=dev) - 0.5) * 0.4
    i_sym = 0.5 * (i_raw + i_raw.t())
    i_sym.fill_diagonal_(0.0)
    pi_feas, pi_acts, pi_opt = gpu_pairwise_interaction_bellman_dp_v80(
        pi_cost, pi_bins, torch.ones((8, 2), dtype=torch.bool, device=dev), 3, pi_risk, i_sym, exact_budget_bin=True
    )
    _require_v80(bool(pi_feas.item()), "Pairwise-interaction DP unexpectedly infeasible")
    best_pi_bf = float("inf")
    for combo in _it.product((0, 1), repeat=8):
        if sum(combo) == 3:
            c_tot = sum(float(pi_cost[i, combo[i]]) for i in range(8))
            for ra in range(4):
                for rb in range(ra + 1, 4):
                    if combo[pi_risk[ra]] == 0 and combo[pi_risk[rb]] == 0:
                        c_tot += float(i_sym[ra, rb])
            if c_tot < best_pi_bf:
                best_pi_bf = c_tot
    if abs(float(pi_opt.item()) - best_pi_bf) > 1e-12:
        raise AssertionError(f"Pairwise-interaction DP mismatch: dp={pi_opt.item()}, bf={best_pi_bf}")

    # B05: Outward-rounded scalarization rounding envelope (Astra exact rational counterexample: NEVER false 0.0!)
    b05_byt = torch.tensor([[24840, 26376]], dtype=torch.int64, device=dev)
    b05_ret = -b05_byt.to(dtype=torch.float64) * 1e-9 / 4.0
    cert_b05 = gpu_joint_bellman_dp_certified_v80(
        torch.zeros((1, 2), dtype=torch.float64, device=dev),
        b05_ret,
        b05_byt,
        torch.zeros((1, 2), dtype=torch.int64, device=dev),
        torch.ones((1, 2), dtype=torch.bool, device=dev),
        0,
    )
    _require_v80(float(cert_b05.certified_gap.item()) > 1e-21, f"B05 false zero scalarization cert: {cert_b05.certified_gap.item()}")

    # B07: Infeasible plan & NaN/negative pairwise DP fail closed with strict RFC-8259 JSON!
    inf_plan = build_matched_byte_split_plan_v80([[float("nan"), float("nan")]], [[0.0, 0.0]], n_retained_groups=0, n_w26_groups=0)
    _require_v80(
        (not inf_plan["bellman_feasible"]) and inf_plan["routing_grid"] is None and inf_plan["bellman_certified_gap"] is None,
        "B07 infeasible split plan did not fail closed",
    )
    assert_strict_rfc8259_json_v80(inf_plan)
    i_nan = i_sym.clone()
    i_nan[0, 1] = float("nan")
    pi_feas_nan, _, _ = gpu_pairwise_interaction_bellman_dp_v80(
        pi_cost, pi_bins, torch.ones((8, 2), dtype=torch.bool, device=dev), 3, pi_risk, i_nan
    )
    _require_v80(not bool(pi_feas_nan.item()), "B07 pairwise DP accepted NaN interaction matrix")
    neg_bins = pi_bins.clone()
    neg_bins[0, 0] = -1
    pi_feas_neg, _, _ = gpu_pairwise_interaction_bellman_dp_v80(
        pi_cost, neg_bins, torch.ones((8, 2), dtype=torch.bool, device=dev), 3, pi_risk, i_sym
    )
    _require_v80(not bool(pi_feas_neg.item()), "B07 pairwise DP accepted negative resource bins")

    # --- TEST 5: Exact Strict Mixed-Layer Split Witness (`strict_split` at matched 2,577,984 B, certified == materialized `B06`!) ---
    # 24 layers x 2 groups: layers 0..11 each have 1 costly group (0.10) and 1 cheap group (0.001)!
    sg_kl = [[0.10, 0.001] if i < 12 else [0.001, 0.001] for i in range(24)]
    sg_ret = [[0.05, 0.0] if i < 12 else [0.0, 0.0] for i in range(24)]
    split_plan = build_matched_byte_split_plan_v80(sg_kl, sg_ret, n_retained_groups=12, retained_mode="static_dyadic", seqlen=8192)
    _require_v80(split_plan["total_exact_bytes"] == 2_577_984, "Equal-byte split total bytes != 2,577,984")
    _require_v80(split_plan["bellman_selected_bytes"] == 2_577_984, "B06 certified bytes != materialized bytes")
    _require_v80(split_plan["n_retained_groups"] == 12, "Equal-byte split retained groups != 12")
    _require_v80(split_plan["n_mixed_layers"] == 12, "Equal-byte split mixed layers != 12")

    # --- TEST 6: Scale-Preserving Suffix FFN (F4), Protected Drift Ridge (FT34/FT36), & Streamed Newton-CG ---
    e_loc = torch.tensor([[1.0, 2.0], [1.0, 2.0]], dtype=torch.float64)
    c2_a = torch.tensor([1.0, 1.0], dtype=torch.float64)
    c2_b = torch.tensor([100.0, 1.0], dtype=torch.float64)  # 10x Jacobian -> 100x score!
    s_a = scale_preserving_suffix_ffn_scores_v80(e_loc, c2_a)
    s_b = scale_preserving_suffix_ffn_scores_v80(e_loc, c2_b)
    if abs(float((s_b[0] / s_a[0]).mean().item()) - 100.0) > 1e-12:
        raise AssertionError("F4 regression: scale-preserving FFN score failed 100x scaling!")

    x_r = torch.randn((32, 12), dtype=torch.float64, device=dev)
    w_r = torch.randn((8, 12), dtype=torch.float64, device=dev)
    e_r = torch.randn((32, 8), dtype=torch.float64, device=dev) * 0.3
    d_r = torch.randn((32, 8), dtype=torch.float64, device=dev) * 0.2
    b_prot = torch.randn((2, 8), dtype=torch.float64, device=dev)
    w_new, _, _, sq_bef, sq_aft = sequential_eta_adaptive_protected_ridge_v80(
        x_r, w_r, e_r, d_r, protected_b=b_prot, protected_nu=1e-12, use_dual=False
    )
    prot_leak = float((b_prot @ (w_new - w_r)).abs().amax().item())
    if float(sq_aft.item()) >= float(sq_bef.item()) or prot_leak > 1e-12:
        raise AssertionError(f"Protected ridge failed: bef={sq_bef.item()}, aft={sq_aft.item()}, leak={prot_leak}")
    # B08: Scale-invariance (0.001x row scaling), duplicate/singular rows, and NaN protected matrix fail-closed!
    b_scaled = b_prot * 1e-3
    b_dup = torch.cat((b_prot[0:1], b_prot[0:1]), dim=0)
    w_sc, _, _, _, _ = sequential_eta_adaptive_protected_ridge_v80(x_r, w_r, e_r, d_r, protected_b=b_scaled, use_dual=False)
    w_dp, _, _, _, _ = sequential_eta_adaptive_protected_ridge_v80(x_r, w_r, e_r, d_r, protected_b=b_dup, use_dual=False)
    _require_v80(float((b_prot @ (w_sc - w_r)).abs().amax().item()) <= 1e-12, "B08 scaled protected constraint leaked")
    _require_v80(float((b_prot[0:1] @ (w_dp - w_r)).abs().amax().item()) <= 1e-12, "B08 duplicate protected constraint leaked")
    b_nan = b_prot.clone()
    b_nan[0, 0] = float("nan")
    w_bnan, _, _, _, _ = sequential_eta_adaptive_protected_ridge_v80(x_r, w_r, e_r, d_r, protected_b=b_nan, use_dual=False)
    _require_v80(float((w_bnan - w_r).abs().amax().item()) == 0.0, "B08 NaN protected matrix did not fail closed")
    # B08: Exact BF16 post-cast nullspace violation fixture (`X=[[1]], W=[[1],[4]], E=[[0.005,-0.005]], B=[[1,1]]`)!
    w_bf_b08 = torch.tensor([[1.0], [4.0]], dtype=torch.bfloat16, device=dev)
    w_bf_out, _, _, _, _ = sequential_eta_adaptive_protected_ridge_v80(
        torch.tensor([[1.0]], dtype=torch.bfloat16, device=dev),
        w_bf_b08,
        torch.tensor([[0.005, -0.005]], dtype=torch.bfloat16, device=dev),
        torch.zeros((1, 2), dtype=torch.bfloat16, device=dev),
        eta_grid=(0.0,),
        mu_grid=(1e-5,),
        protected_b=torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16, device=dev),
        use_dual=False,
    )
    b08_bf_leak = float((torch.tensor([[1.0, 1.0]], dtype=torch.float64) @ (w_bf_out.to(torch.float64) - w_bf_b08.to(torch.float64))).abs().amax().item())
    _require_v80(b08_bf_leak <= 1e-6, f"B08 BF16 post-cast protected nullspace leaked: {b08_bf_leak}")
    # Primal vs Dual equivalence check (A > N)
    w_pr, _, _, _, sq_pr = sequential_eta_adaptive_protected_ridge_v80(x_r[:6], w_r, e_r[:6], d_r[:6], eta_grid=(1.0,), mu_grid=(1e-2,), use_dual=False)
    w_du, _, _, _, sq_du = sequential_eta_adaptive_protected_ridge_v80(x_r[:6], w_r, e_r[:6], d_r[:6], eta_grid=(1.0,), mu_grid=(1e-2,), use_dual=True)
    if float((w_pr - w_du).abs().amax().item()) > 1e-10:
        raise AssertionError("Primal vs Dual ridge mismatch!")
    _require_v80(not coupled_protected_rollback_gate_v80(0.30, 0.25, 0.10, 0.12)[0], "Rollback gate failed to reject protected regression")
    _require_v80(coupled_protected_rollback_gate_v80(0.30, 0.25, 0.10, 0.09)[0], "Rollback gate rejected valid improvement")

    # Streamed KL vs dense reference + Terminal RMSNorm Newton-CG improvement
    ht_k = torch.randn((24, 16), dtype=torch.float64, device=dev)
    hs_k = ht_k + 0.15 * torch.randn((24, 16), dtype=torch.float64, device=dev)
    wh_k = torch.randn((128, 16), dtype=torch.float64, device=dev)
    kl_str, _ = streamed_terminal_kl_from_hidden_v80(ht_k, hs_k, wh_k, vocab_chunk_size=32)
    pt_ref = F.softmax(ht_k @ wh_k.t(), dim=-1)
    kl_ref = (pt_ref * (F.log_softmax(ht_k @ wh_k.t(), dim=-1) - F.log_softmax(hs_k @ wh_k.t(), dim=-1))).sum(dim=-1).mean()
    if abs(float(kl_str.item()) - float(kl_ref.item())) > 1e-12:
        raise AssertionError(f"Streamed KL mismatch: {kl_str.item()} vs {kl_ref.item()}")
    # Verify shift invariance (+1e6 bias — overflows exp() without centering!) & NaN fail-closed propagation in streamed KL!
    big_bias = torch.full((128,), 1e6, dtype=torch.float64, device=dev)
    kl_shift, _ = streamed_terminal_kl_from_hidden_v80(ht_k, hs_k, wh_k, teacher_bias=big_bias, student_bias=big_bias, vocab_chunk_size=32)
    if abs(float(kl_shift.item()) - float(kl_ref.item())) > 1e-9:
        raise AssertionError(f"Streamed KL shift-invariance failed: {kl_shift.item()} vs {kl_ref.item()}")
    hs_nan = hs_k.clone()
    hs_nan[0, 0] = float("nan")
    kl_nan_m, kl_nan_t = streamed_terminal_kl_from_hidden_v80(ht_k, hs_nan, wh_k, vocab_chunk_size=32)
    if not bool(torch.isnan(kl_nan_t[0]).item()) or not bool(torch.isnan(kl_nan_m).item()):
        raise AssertionError("Streamed KL silently hid NaN input instead of propagating NaN fail-closed!")
    _, kl_n0, kl_n1, acc_n = streamed_terminal_rmsnorm_newton_cg_v80(
        ht_k, hs_k, torch.ones((16,), dtype=torch.float64, device=dev), wh_k, vocab_chunk_size=32, newton_steps=2, cg_iters=8
    )
    if float(kl_n1.item()) > float(kl_n0.item()) + 1e-12:
        raise AssertionError(f"Newton-CG regressed KL: {kl_n0.item()} -> {kl_n1.item()}")
    # B09: BF16 Newton-CG deployment-dtype replay across 16 small-update fixtures must have 0 post-cast regressions!
    pm_bf = torch.zeros((24,), dtype=torch.bool, device=dev)
    pm_bf[:4] = True
    for bf_trial in range(16):
        hs_bf_t = (ht_k + 0.002 * torch.randn_like(ht_k)).to(dtype=torch.bfloat16)
        g0_bf = torch.ones((16,), dtype=torch.bfloat16, device=dev)
        ht_bf = ht_k.to(dtype=torch.bfloat16)
        wh_bf = wh_k.to(dtype=torch.bfloat16)
        g_bf, kl_b0, kl_b1, acc_bf = streamed_terminal_rmsnorm_newton_cg_v80(
            ht_bf, hs_bf_t, g0_bf, wh_bf, vocab_chunk_size=32, newton_steps=2, cg_iters=8, protected_token_mask=pm_bf
        )
        # Re-evaluate ACTUAL returned BF16 gain independently on overall AND protected tokens!
        sh_f64 = hs_bf_t.to(dtype=torch.float64)
        u_bf = sh_f64 / torch.sqrt((sh_f64 * sh_f64).mean(dim=-1, keepdim=True) + 1e-6)
        kl_chk0, klt_chk0 = streamed_terminal_kl_from_hidden_v80(ht_bf.to(dtype=torch.float64), u_bf * g0_bf.to(dtype=torch.float64), wh_bf, vocab_chunk_size=32)
        kl_chk1, klt_chk1 = streamed_terminal_kl_from_hidden_v80(ht_bf.to(dtype=torch.float64), u_bf * g_bf.to(dtype=torch.float64), wh_bf, vocab_chunk_size=32)
        prot0 = float(klt_chk0[pm_bf].mean().item())
        prot1 = float(klt_chk1[pm_bf].mean().item())
        if bool(acc_bf.item()):
            _require_v80(float(kl_chk1.item()) < float(kl_chk0.item()), f"B09 BF16 trial {bf_trial} regressed overall KL after cast")
            _require_v80(prot1 <= prot0 + 1e-15, f"B09 BF16 trial {bf_trial} regressed protected KL after cast: {prot0} -> {prot1}")

    # --- TEST 7: 4-Arm Shapley & Signed Pairwise Interaction Identities ---
    shap = compute_control_a_four_arm_shapley_v80(0.0, 0.10414, 0.160, 0.26410)
    _require_v80(shap["identity_residual"] <= 1e-14, f"Shapley residual too large: {shap['identity_residual']}")

    # --- TEST 7b: Transactional Repatch Rollback (`B10`) + Unsupported Geometry / `use_cache=True` Rejection (`B11`) ---
    from transformers import Qwen2Config, Qwen2ForCausalLM

    m_t = Qwen2ForCausalLM(
        Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64)
    ).eval()
    ex_t = [[GroupRoutingSpecV80(op_mode="exact", window_size=8, sink_tokens=2, page_size=16, rotary_dim=8)] for _ in range(2)]
    w_init = patch_hf_model_dense_to_hybrid_v80(m_t, ex_t)
    # B10: Inject failure on layer 1 repatch (wrong group_specs count -> 2 != 1) and verify layer 0 wrapper & hook survive!
    repatch_failed = False
    try:
        patch_hf_model_dense_to_hybrid_v80(m_t, [ex_t[0], [ex_t[0][0], ex_t[0][0]]])
    except ValueError:
        repatch_failed = True
    _require_v80(repatch_failed, "B10 invalid repatch did not raise ValueError")
    _require_v80(m_t.model.layers[0].self_attn is w_init[0] and m_t.model.layers[1].self_attn is w_init[1], "B10 repatch rollback lost prior wrappers")
    _require_v80(getattr(m_t.model, "_chord_d2h_v80_mask_hook", None) is not None, "B10 repatch rollback lost compact-mask hook")
    # B11: Direct wrapper `use_cache=True` with `cache=None` must fail closed!
    uc_failed = False
    try:
        m_t.model.layers[0].self_attn(torch.zeros((1, 4, 16)), use_cache=True)
    except ValueError:
        uc_failed = True
    _require_v80(uc_failed, "B11 direct wrapper accepted use_cache=True")
    unpatch_hf_model_dense_to_hybrid_v80(m_t)
    # B11: Sliding-window Qwen2 must be rejected upfront!
    m_sw = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
            use_sliding_window=True, sliding_window=8, max_window_layers=1,
        )
    ).eval()
    sw_failed = False
    try:
        patch_hf_model_dense_to_hybrid_v80(m_sw, ex_t)
    except ValueError:
        sw_failed = True
    _require_v80(sw_failed, "B11 sliding-window Qwen2 was not rejected upfront")

    # B06: Verify mismatched Design-D params vs routing spec (W32 params for W26 spec) fail closed upfront!
    dd26_spec_t = [[GroupRoutingSpecV80(op_mode="design_d", window_size=26, sink_tokens=2, write_rank=1, page_size=16, rotary_dim=8)] for _ in range(2)]
    p32_bad = [[make_default_design_d_params_v80(1, 2, window_size=32, sink_tokens=2, write_rank=1, device=dev)] for _ in range(2)]
    b06_rejected = False
    try:
        patch_hf_model_dense_to_hybrid_v80(m_t, dd26_spec_t, layer_design_d_params=p32_bad)
    except ValueError:
        b06_rejected = True
    _require_v80(b06_rejected, "B06 mismatched W32 params for W26 spec were not rejected upfront")

    # --- TEST 8: Hardened 4-Dtype FakeCUDA Purity Audit (`0` traps, 8/8 positive controls, B16/B17!) ---
    purity = _run_hardened_fake_cuda_purity_audit_v80()

    res = {
        "schema_version": "chord_v80_dense_to_hybrid_selftest_v1",
        "synthetic_verification_only": True,
        "all_passed": True,
        "wall_s": round(time.perf_counter() - t0, 3),
        "test1_ledgers_exact": True,
        "test2_wy_fusion_max_err": max_wy_err,
        "test2_rank_padding_err": pad_err,
        "test2_bounded_causality_err": bnd_causality_err,
        "test3_anatomy_future_nan_isolated": True,
        "test4_bellman_dp_gap": dp_gap,
        "test4_pairwise_dp_exact": True,
        "test5_equal_byte_split_bytes": split_plan["total_exact_bytes"],
        "test5_equal_byte_mixed_layers": split_plan["n_mixed_layers"],
        "test6_protected_ridge_leak": prot_leak,
        "test6_newton_cg_accepted": bool(acc_n.item()),
        "test7_shapley_identity_residual": shap["identity_residual"],
        "test8_fake_cuda_purity": purity,
    }
    assert_strict_rfc8259_json_v80(res)
    return res


def run_synthetic_smoke_v80() -> dict[str, Any]:
    """Miniature synthetic offline Qwen2 3-probe + equal-byte split smoke test (explicitly labeled synthetic!)."""
    t0 = time.perf_counter()
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    qcfg = Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = Qwen2ForCausalLM(qcfg).eval()
    val_ids = torch.randint(0, 256, (1, 48))
    cfg = DenseToHybridRecipeConfigV80(
        anatomy_windows=(8, 16),
        sink_tokens=2,
        page_size=16,
        adaptive_window=16,
        query_tile=16,
        key_tile=16,
        vocab_chunk_size=64,
        top_risk_sites=4,
    )
    diag = run_three_probe_diagnostic_suite_v80(model, val_ids, cfg)
    split = build_matched_byte_split_plan_v80(
        diag["probe2_single_group_kl"],
        diag["probe2_single_group_protected_kl"],
        single_group_kl_w26=diag["probe2_single_group_kl_w26"],
        single_group_ret_w26=diag["probe2_single_group_protected_kl_w26"],
        n_retained_groups=2,
        retained_mode="static_dyadic",
        seqlen=8192,
        converted_window=32,
        n_w26_groups=2,
        head_dim=diag["head_dim"],
        cfg=cfg,
    )
    # Verify exact patching & unpatching round-trip on miniature Qwen2!
    h_ref = _extract_model_final_hidden_v80(model, val_ids)
    exact_grid = [[GroupRoutingSpecV80(op_mode="exact", window_size=16, sink_tokens=2, page_size=16, rotary_dim=8) for _ in range(2)] for _ in range(4)]
    patch_hf_model_dense_to_hybrid_v80(model, exact_grid, query_tile=16)
    try:
        h_ex = _extract_model_final_hidden_v80(model, val_ids)
        exact_err = float((h_ref - h_ex).abs().amax().item())
    finally:
        unpatch_hf_model_dense_to_hybrid_v80(model)
    if exact_err > 1e-5:
        raise AssertionError(f"Smoke exact-grid parity failed: err={exact_err}")
    if split["n_retained_groups"] != 2:
        raise AssertionError(f"Smoke equal-byte split failed exact count: {split['n_retained_groups']} != 2")
    cf_arms = run_frozen_mixer_counterfactuals_v80(
        model,
        val_ids,
        split["retained_mask"],
        cfg,
        base_routing_grid=split["routing_grid"],
        h_teacher=h_ref,
        converted_window=32,
        head_dim=diag["head_dim"],
        target_cache_seqlen=8192,
    )
    # B06: Static counterfactual byte count must match certified/materialized plan byte-for-byte!
    if cf_arms["static_dyadic"]["total_exact_bytes"] != split["total_exact_bytes"]:
        raise AssertionError(
            f"B06 byte mismatch: static counterfactual {cf_arms['static_dyadic']['total_exact_bytes']} != split {split['total_exact_bytes']}"
        )

    # B12/B13/B14/B15: Exercise the COMPLETE live-report pipeline end-to-end on a miniature offline Qwen2
    # (including eval_suite_v73.build_provenance_metadata + eval_suite_v73.assert_strict_rfc8259_json + protected EM + TRUE pre-norm Newton-CG!)
    class _MiniByteTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [(b % 250) + 1 for b in text.encode("utf-8")]

    m_pipe = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
        )
    ).eval()
    pipe_rep = _run_hf_dense_to_hybrid_pipeline_v80(
        m_pipe,
        _MiniByteTok(),
        model_name="synthetic/mini-qwen2",
        dev=torch.device("cpu"),
        run_dtype=torch.float32,
        gpu_name="cpu-synthetic-smoke",
        cc_str="0.0",
        deployment_regime="static_frontier",
        n_retained_groups=2,
        seqlen_diag=64,
        target_cache_seqlen=8192,
        seed=42,
        synthetic_verification_only=True,
    )
    _require_v80(pipe_rep["equal_byte_split"]["bellman_feasible"], "Smoke full pipeline plan infeasible")
    _require_v80(
        pipe_rep["equal_byte_split"]["total_exact_bytes"] == pipe_rep["frozen_mixer_counterfactuals"]["static_dyadic"]["total_exact_bytes"],
        "Smoke full pipeline B06 byte parity mismatch",
    )

    res = {
        "schema_version": "chord_v80_dense_to_hybrid_smoke_v1",
        "synthetic_verification_only": True,
        "all_passed": True,
        "wall_s": round(time.perf_counter() - t0, 3),
        "exact_grid_max_hidden_err": exact_err,
        "full_live_pipeline_report_verified": True,
        "full_live_pipeline_protected_em": pipe_rep["protected_retrieval_eval"],
        "full_live_pipeline_pairwise_dp": pipe_rep["pairwise_interaction_dp"],
        "full_live_pipeline_newton_cg": pipe_rep["post_conversion_rmsnorm_newton_cg"],
        "frozen_mixer_counterfactuals": cf_arms,
        "probe_summary": {
            "n_layers_probed": diag["n_layers_probed"],
            "n_kv_heads": diag["n_kv_heads"],
            "single_layer_kl": diag["probe2_single_layer_kl"],
            "top_risk_sites": diag["probe3_top_risk_sites"],
        },
        "equal_byte_split": {
            "n_retained_groups": split["n_retained_groups"],
            "n_mixed_layers": split["n_mixed_layers"],
            "total_exact_bytes": split["total_exact_bytes"],
            "bellman_feasible": split["bellman_feasible"],
            "bellman_certified_gap": split["bellman_certified_gap"],
        },
        "qwen25_0p5b_parameter_ledger": qwen25_0p5b_parameter_ledger_v80(),
        "qwen25_0p5b_cache_8k": exact_streaming_cache_ledger_v80(8192),
        "qwen25_14b_ooc_plan": plan_out_of_core_14b_residency_v80(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
    }
    assert_strict_rfc8259_json_v80(res)
    return res


@torch.no_grad()
def _run_hf_dense_to_hybrid_pipeline_v80(
    model: nn.Module,
    tokenizer: Any,
    *,
    model_name: str,
    dev: torch.device,
    run_dtype: torch.dtype,
    gpu_name: str,
    cc_str: str,
    deployment_regime: DeploymentRegimeV80 = "static_frontier",
    n_retained_groups: int = 12,
    seqlen_diag: int = 512,
    target_cache_seqlen: int = 8192,
    seed: int = 20261219,
    synthetic_verification_only: bool = False,
) -> dict[str, Any]:
    """Full end-to-end Dense-to-Hybrid diagnostic + calibrated split + pairwise DP + protected EM + Newton-CG pipeline (`B12`–`B15`)."""
    eval73 = _import_sibling_module("eval_suite_v73")
    seed_i = _validate_seed_strict(seed, "seed")
    cfg = DenseToHybridRecipeConfigV80(deployment_regime=deployment_regime, seed=seed_i)

    # B14: Multi-depth NIAH + distractor + induction batch with exact token-aligned masks!
    probe_batch = build_multi_depth_retrieval_probe_batch_v80(
        tokenizer, seqlen_diag=seqlen_diag, seed=seed_i, device=dev
    )
    val_ids = probe_batch["input_ids"]
    ans_src_m = probe_batch["answer_source_mask"]
    dist_m = probe_batch["distractor_mask"]
    ind_m = probe_batch["induction_mask"]
    ind_ctrl_m = probe_batch["induction_control_mask"]
    prot_m = probe_batch["protected_token_mask"]
    prot_pred_m = probe_batch["protected_pred_mask"]

    diag = run_three_probe_diagnostic_suite_v80(
        model,
        val_ids,
        cfg,
        answer_source_mask=ans_src_m,
        distractor_mask=dist_m,
        induction_mask=ind_m,
        induction_control_mask=ind_ctrl_m,
        protected_token_mask=prot_m,
        probe_w26=True,
        calibrate_design_d=True,
    )
    dev_bundle = diag["_device_bundle"]
    actual_head_dim = int(diag["head_dim"])
    n_layers_m = int(diag["n_layers_probed"])
    n_kv_m = int(diag["n_kv_heads"])
    n_sites_m = n_layers_m * n_kv_m
    n_ret_eff = min(n_retained_groups, n_sites_m)
    n_w26_eff = min(6, max(0, n_sites_m - n_ret_eff))

    retained_mode: GroupOperatorModeV80 = (
        "static_dyadic"
        if deployment_regime == "static_frontier"
        else ("adaptive_full" if deployment_regime == "adaptive_full" else "adaptive_bounded")
    )
    # B01/B06/B17: Certify the EXACT `{W=26, W=32, retained}` table straight from device tensors (ZERO lift_fresh)!
    split = build_matched_byte_split_plan_v80(
        dev_bundle["single_group_kl_t"],
        dev_bundle["single_group_prot_kl_t"],
        single_group_kl_w26=dev_bundle["single_group_kl_w26_t"],
        single_group_ret_w26=dev_bundle["single_group_prot_kl_w26_t"],
        n_retained_groups=n_ret_eff,
        retained_mode=retained_mode,
        seqlen=target_cache_seqlen,
        converted_window=32,
        n_w26_groups=n_w26_eff,
        head_dim=actual_head_dim,
        cfg=cfg,
        device=dev,
    )
    if not split["bellman_feasible"] or split["routing_grid"] is None:
        raise RuntimeError("Certified equal-byte split plan was infeasible — failing closed before patching (`B07`).")

    # B15/B17: Solve exact 2^w pairwise-interaction DP directly on device tensors from Probe 3!
    risk_sites = diag["probe3_top_risk_sites"]
    w_pi = min(8, len(risk_sites))
    risk_idx_tup = tuple(int(r["site_index"]) for r in risk_sites[:w_pi])
    i_mat_sub = dev_bundle["i_mat_t"][:w_pi, :w_pi]
    pi_site_cost = (
        cfg.price_kl * dev_bundle["single_group_kl_t"].reshape(n_sites_m)
        + cfg.price_retrieval * dev_bundle["single_group_prot_kl_t"].reshape(n_sites_m)
    )
    pi_cost_t = torch.stack((pi_site_cost, torch.zeros((n_sites_m,), device=dev, dtype=torch.float64)), dim=1)
    pi_bins_t = torch.stack(
        (torch.zeros((n_sites_m,), device=dev, dtype=torch.int64), torch.ones((n_sites_m,), device=dev, dtype=torch.int64)), dim=1
    )
    pi_feas, pi_acts, pi_opt = gpu_pairwise_interaction_bellman_dp_v80(
        pi_cost_t,
        pi_bins_t,
        torch.ones((n_sites_m, 2), dtype=torch.bool, device=dev),
        n_ret_eff,
        risk_idx_tup,
        i_mat_sub,
        exact_budget_bin=True,
    )

    # Evaluate teacher + materialized action-matched calibrated equal-byte split model (`B06`/`B14`/`B15`/`B16`!)
    h_teacher = dev_bundle["h_teacher"]
    lm_head_w = model.get_output_embeddings().weight.detach()
    exact_grid_all = [
        [GroupRoutingSpecV80(op_mode="exact", window_size=cfg.adaptive_window, sink_tokens=cfg.sink_tokens, page_size=cfg.page_size, rotary_dim=actual_head_dim) for _ in range(n_kv_m)]
        for _ in range(n_layers_m)
    ]
    patch_hf_model_dense_to_hybrid_v80(model, exact_grid_all, query_tile=cfg.query_tile)
    try:
        teacher_em = evaluate_protected_retrieval_em_v80(model, val_ids, prot_m, h_teacher=h_teacher, vocab_chunk_size=cfg.vocab_chunk_size)
    finally:
        unpatch_hf_model_dense_to_hybrid_v80(model)

    cal_by_win = diag.get("calibrated_design_d_params_by_window")
    cal_for_split = select_design_d_params_for_grid_v80(split["routing_grid"], cal_by_win)
    patch_hf_model_dense_to_hybrid_v80(model, split["routing_grid"], layer_design_d_params=cal_for_split, query_tile=cfg.query_tile)
    try:
        # B15: Capture TRUE pre-final-RMSNorm residual `h_pre_split` alongside post-norm `h_split`!
        h_pre_split, h_split = _extract_model_pre_and_post_norm_hidden_v80(model, val_ids)
        kl_split, _ = streamed_terminal_kl_from_hidden_v80(h_teacher, h_split, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size)
        split_kl_val = float(kl_split.item())
        split_em = evaluate_protected_retrieval_em_v80(model, val_ids, prot_m, h_teacher=h_teacher, vocab_chunk_size=cfg.vocab_chunk_size)

        # B09/B14/B15: Optimize TRUE pre-RMSNorm residual with shifted prediction mask `prot_pred_m`,
        # then REPLAY through actual `norm_mod` with `g_opt` installed before reporting acceptance!
        text_mod, _ = _resolve_hf_layers_v80(model)
        norm_mod = getattr(text_mod, "norm", None)
        newton_summary: dict[str, Any] = {"executed": False}
        if norm_mod is not None and hasattr(norm_mod, "weight"):
            g_orig = norm_mod.weight.detach().clone()
            pred_w_flat = prot_pred_m.reshape(-1).to(device=dev, dtype=torch.float64)
            g_opt, _, _, acc_solver = streamed_terminal_rmsnorm_newton_cg_v80(
                h_teacher,
                h_pre_split,
                g_orig,
                lm_head_w,
                rmsnorm_eps=float(getattr(norm_mod, "variance_epsilon", 1e-6)),
                newton_steps=2,
                cg_iters=8,
                vocab_chunk_size=cfg.vocab_chunk_size,
                protected_token_mask=pred_w_flat,
            )
            # Independent deployed-operator replay through ACTUAL `norm_mod`!
            h_dep_before = norm_mod(h_pre_split.view(int(val_ids.size(0)), int(val_ids.size(1)), -1)).reshape(-1, int(h_pre_split.size(-1)))
            kl_dep_b, klt_dep_b = streamed_terminal_kl_from_hidden_v80(h_teacher, h_dep_before, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size)
            prot_dep_b = float(((klt_dep_b * pred_w_flat).sum() / pred_w_flat.sum().clamp_min(1e-30)).item())
            try:
                norm_mod.weight.data.copy_(g_opt)
                h_dep_after = norm_mod(h_pre_split.view(int(val_ids.size(0)), int(val_ids.size(1)), -1)).reshape(-1, int(h_pre_split.size(-1)))
                kl_dep_a, klt_dep_a = streamed_terminal_kl_from_hidden_v80(h_teacher, h_dep_after, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size)
                prot_dep_a = float(((klt_dep_a * pred_w_flat).sum() / pred_w_flat.sum().clamp_min(1e-30)).item())
            finally:
                # Always restore model weights cleanly after diagnostic evaluation!
                norm_mod.weight.data.copy_(g_orig)
            kl_b_f, kl_a_f = float(kl_dep_b.item()), float(kl_dep_a.item())
            dep_accepted = bool(acc_solver.item()) and math.isfinite(kl_a_f) and (kl_a_f < kl_b_f) and math.isfinite(prot_dep_a) and (prot_dep_a <= prot_dep_b)
            newton_summary = {
                "executed": True,
                "kl_before": kl_b_f,
                "kl_after": kl_a_f if dep_accepted else kl_b_f,
                "protected_kl_before": prot_dep_b,
                "protected_kl_after": prot_dep_a if dep_accepted else prot_dep_b,
                "accepted": dep_accepted,
            }
    finally:
        unpatch_hf_model_dense_to_hybrid_v80(model)

    cf_arms = run_frozen_mixer_counterfactuals_v80(
        model,
        val_ids,
        split["retained_mask"],
        cfg,
        base_routing_grid=split["routing_grid"],
        layer_design_d_params=cal_for_split,
        h_teacher=h_teacher,
        head_dim=actual_head_dim,
        target_cache_seqlen=target_cache_seqlen,
    )

    # B12: Pass clean valid torch device string `str(dev)` (GPU name & cc in `notes`!)
    prov = eval73.build_provenance_metadata(
        device=str(dev),
        datasets=[
            {
                "name": "multi_depth_niah_distractor_induction_probe",
                "split": "eval",
                "domain": "retrieval",
                "token_count": int(val_ids.numel()),
                "n_docs": int(val_ids.size(0)),
            }
        ],
        teacher_config={"model_name": model_name, "dtype": str(run_dtype)},
        student_config={"deployment_regime": deployment_regime, "n_retained_groups": n_ret_eff, "config_hash": cfg.config_hash()},
        seeds={"main": seed_i},
        notes={"live_gpu_run": not synthetic_verification_only, "gpu_name": gpu_name, "compute_capability": cc_str},
    )
    diag_export = {
        k: v for k, v in diag.items() if k not in ("calibrated_design_d_params_by_window", "_device_bundle")
    }
    report = {
        "schema_version": "chord_v80_dense_to_hybrid_live_v1",
        "synthetic_verification_only": synthetic_verification_only,
        "provenance": prov,
        "config": asdict(cfg),
        "diagnostics": diag_export,
        "equal_byte_split": {
            "retained_mode": retained_mode,
            "retained_mask": split["retained_mask"],
            "n_retained_groups": split["n_retained_groups"],
            "n_mixed_layers": split["n_mixed_layers"],
            "total_exact_bytes": split["total_exact_bytes"],
            "bellman_selected_bytes": split["bellman_selected_bytes"],
            "materialized_split_kl": split_kl_val,
            "bellman_feasible": split["bellman_feasible"],
            "bellman_certified_gap": split["bellman_certified_gap"],
        },
        "pairwise_interaction_dp": {
            "feasible": bool(pi_feas.item()),
            "optimal_scalar_cost": float(pi_opt.item()) if bool(pi_feas.item()) and math.isfinite(float(pi_opt.item())) else None,
            "n_retained_groups": int(pi_acts.sum().item()) if bool(pi_feas.item()) else 0,
            "risk_sites_count": w_pi,
        },
        "protected_retrieval_eval": {
            "teacher": teacher_em,
            "equal_byte_split": split_em,
        },
        "post_conversion_rmsnorm_newton_cg": newton_summary,
        "frozen_mixer_counterfactuals": cf_arms,
        "parameter_ledger": qwen25_0p5b_parameter_ledger_v80(),
        "cache_ledger": exact_streaming_cache_ledger_v80(target_cache_seqlen),
    }
    # B13: Strictly validated by BOTH local & authoritative eval_suite_v73 RFC-8259 validators!
    assert_strict_rfc8259_json_v80(report)
    eval73.assert_strict_rfc8259_json(report)
    return report


@torch.no_grad()
def run_live_hf_dense_to_hybrid_v80(
    *,
    model_name: str = "Qwen/Qwen2.5-0.5B",
    deployment_regime: DeploymentRegimeV80 = "static_frontier",
    n_retained_groups: int = 12,
    seqlen_diag: int = 512,
    target_cache_seqlen: int = 8192,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Live CUDA GPU Dense-to-Hybrid 3-Probe Diagnostic + Equal-Byte Split Shootout (`#666` fails closed without CUDA!)."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a nonempty string")
    if deployment_regime not in _VALID_DEPLOYMENT_REGIMES:
        raise ValueError(f"deployment_regime must be in {_VALID_DEPLOYMENT_REGIMES}, got {deployment_regime!r}")
    n_ret_i = _validate_int_strict(n_retained_groups, "n_retained_groups", min_val=0)
    seq_diag_i = _validate_int_strict(seqlen_diag, "seqlen_diag", min_val=64)
    tgt_seq_i = _validate_int_strict(target_cache_seqlen, "target_cache_seqlen", min_val=64)
    seed_i = _validate_seed_strict(seed, "seed")
    if not torch.cuda.is_available():
        raise RuntimeError("Live HF Dense-to-Hybrid recipe requires CUDA GPU (strict #666 hard rule — refusing CPU model eval!)")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda:0")
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    run_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    gpu_name = torch.cuda.get_device_name(0)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    # B13: Avoid requiring optional `accelerate` `device_map`; move directly to CUDA device cleanly!
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=run_dtype, trust_remote_code=False, attn_implementation="sdpa"
    ).to(device=dev).eval()

    return _run_hf_dense_to_hybrid_pipeline_v80(
        model,
        tokenizer,
        model_name=model_name,
        dev=dev,
        run_dtype=run_dtype,
        gpu_name=gpu_name,
        cc_str=f"{cc_major}.{cc_minor}",
        deployment_regime=deployment_regime,
        n_retained_groups=n_ret_i,
        seqlen_diag=seq_diag_i,
        target_cache_seqlen=tgt_seq_i,
        seed=seed_i,
        synthetic_verification_only=False,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chord v8.0 Dense-to-Hybrid Root-Cause Diagnostic & Optimal Transpile Recipe")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run full synthetic self-test + 4-dtype FakeCUDA purity audit")
    mode.add_argument("--smoke", action="store_true", help="Run miniature offline Qwen2 3-probe + split smoke test (synthetic only)")
    mode.add_argument("--live-hf", action="store_true", help="Run live GPU diagnostic + split shootout on real HF checkpoint (requires CUDA)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--regime", type=str, default="static_frontier", choices=_VALID_DEPLOYMENT_REGIMES)
    parser.add_argument("--n-retained-groups", type=int, default=12)
    parser.add_argument("--seqlen-diag", type=int, default=512)
    parser.add_argument("--target-cache-seqlen", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--output-json", type=str, default="")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        res = run_self_test_v80()
    elif args.smoke:
        res = run_synthetic_smoke_v80()
    else:
        res = run_live_hf_dense_to_hybrid_v80(
            model_name=args.model,
            deployment_regime=args.regime,
            n_retained_groups=args.n_retained_groups,
            seqlen_diag=args.seqlen_diag,
            target_cache_seqlen=args.target_cache_seqlen,
            seed=args.seed,
        )

    out_s = assert_strict_rfc8259_json_v80(res)
    if args.output_json:
        Path(args.output_json).write_text(out_s + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
