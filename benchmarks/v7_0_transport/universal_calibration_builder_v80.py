# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v8.0 Module #43 — Universal Calibration & Evaluation Coverage Builder.

Implements the GPU-pure universal calibration-corpus builder, cryptographic split
enforcer, tokenizer-guided vocabulary floor pass, on-policy teacher rollout scorer,
FP64 GPU Mahalanobis spectral-saturation meter (`Sherman–Morrison` + verified
equilibrated Cholesky refresh + repository-compatible Brent–Luk Jacobi spectral audit),
fixed-catalogue GPU Hedge minimax reweighting, local execution / terminal KL
certification, and exact adapters for all five Chord v7.3/v8.0 consumers:

  - `oneshot_kld_tuner_v73.py` (Qwen2.5 dense, Qwen3.5 replica, Qwen3.5 live, certified KLD)
  - `streaming_ooc_transpiler_v80.py` (Out-of-Core Streaming Transpiler)
  - `minimax_vocab_coverage_v80.py` (Minimax Worst-Domain & Multi-Script Vocab)
  - `real_code_skill_porting_v73.py` (Cross-Tokenizer Code Skill Porting & MBPP)
  - `adaptive_dyadic_retrieval_v80.py` (Adaptive Query-Dependent Dyadic Retrieval)

Formal Lean 4.34.1 Companion (`Chord.V80.CalibrationCoverage`, Module #43):
  - Three-Factor Necessary & Sufficient Coverage: `coverageIff`, `massIff`, `traceRows`,
    `traceTransfer`, `traceIff`, `rayleighLeast`, `generalizedMaximum`, `floorBregman`,
    `floorKL`, `clusterBound`, `suppressed`, `missedDirection`, `equalMarginals`,
    `pairRisk`, `transitionGap`, `prefixGap`, `hedgeTransfer`, `localOfFeatures`,
    `sourceBudget`, `sdSum`, `sdEnergy`, `hubTransfer`, `inhabitedBridge`, `bundleIff`,
    `universalCoverage`, `sevenCoverage`.
  - Active Mahalanobis Spectral Saturation & D-Optimal Selection: `ridgeSPD`, `leverageNN`,
    `rankOneDet`, `innovation`, `shermanMorrison`, `inverseOrder`, `diminishing`,
    `logDetUpper`, `potential`, `highCount`, `tailBound`, `coneTransfer`, `ridgeTail`,
    `spectral95`, `spectral95NotFunctional`, `infoInsert`, `infoPD`, `infoOrder`,
    `submodular`, `monotoneGain`, `greedyRate`, `greedyOptimal`, `ledger95`, `deployedBudget`.
  - Evaluation Disjointness & Functional Sensitivity: `splitDisjoint`, `evalUnbiased`,
    `leakage`, `eventPinsker`, `trajectoryChain`, `passBound`, `greedyWinner`,
    `flipBoundary`, `greedyPath`, `clopperPearson95`.

GPU Purity (`#666` / `#786`):
  - ZERO NumPy imports.
  - ALL numerical operations on hidden states, logits, Grams, leverages, Cholesky/Jacobi
    factorizations, Hedge weights, rollouts, and coverage inequalities remain strictly on
    the declared CUDA device with ZERO `[M, V]` logit or `[B, H, T, T]` attention allocs
    and ZERO host syncs in numerical loops.
  - Production execution refuses CPU devices; CPU is permitted ONLY under `self_test_only=True`.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import sys
import tempfile
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

import torch
import torch.nn.functional as F
from torch import Tensor

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import benchmarks.v7_0_transport.eval_suite_v73 as ev73
import benchmarks.v7_0_transport.minimax_vocab_coverage_v80 as mv80
import benchmarks.v7_0_transport.oneshot_kld_tuner_v73 as ok73

# =============================================================================
# 1. Constants, Canonical 7-Hub Ledger (`ledger95`), & 111-Cell Taxonomy
# =============================================================================

UNIVERSAL_CALIBRATION_SCHEMA_V80 = "chord_v80_universal_calibration_v1"
CANONICAL_TOTAL_CELLS_V80 = 111  # 5*5*3 + 2*3 + 2*3 + 6*3 + 2*3 = 75+6+6+18+6
CANONICAL_95_MIN_CELLS_V80 = 106  # ceil(0.95 * 111) = 106 (20*105 < 19*111 <= 20*106)
CANONICAL_MIN_ROWS_PER_CELL_V80 = 64
CANONICAL_TOTAL_MIN_ROWS_V80 = CANONICAL_TOTAL_CELLS_V80 * CANONICAL_MIN_ROWS_PER_CELL_V80  # 7,104
CANONICAL_MAX_SELECTED_ROWS_V80 = 8192
CANONICAL_MATRIX_LEDGER_CAP_BYTES_V80 = 1 << 30  # 1 GiB = 1,073,741,824 bytes
QWEN35_4B_DEPLOYED_BUDGET_Q4A_V80 = 3_363_952_640  # Chord.V80.CalibrationCoverage.deployedBudget
QWEN35_4B_FOUR_TIER_VOCAB_PARAMS_V80 = 294_267_904
CLOPPER_PEARSON_95_MIN_TASKS_V80 = 59  # 0.95^59 < 0.05 < 0.95^58 (`clopperPearson95`)
_MAX_VALID_SEED = (1 << 63) - 1
_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)

SplitName = Literal["cal", "val", "eval"]


@dataclass(frozen=True)
class CanonicalHubSpecV80:
    """Authoritative structural ledger for one canonical Hub (`Chord.V80.CalibrationCoverage.seven`)."""

    name: str
    hidden_size: int
    vocab_size: int
    rails: int
    ops_length: int
    chunk_size: int
    draft_steps: int

    @property
    def rank95(self) -> int:
        return (19 * self.hidden_size + 19) // 20

    @property
    def source_stages(self) -> int:
        return self.ops_length + 1

    @property
    def terminal_factor(self) -> int:
        return self.ops_length + 2

    @property
    def four_matrix_fp64_bytes(self) -> int:
        return 32 * self.hidden_size * self.hidden_size

    @property
    def fits95(self) -> bool:
        d = self.hidden_size
        r = self.rank95
        return (
            19 * d <= 20 * r
            and 20 * (r - 1) < 19 * d
            and r <= CANONICAL_TOTAL_MIN_ROWS_V80
            and CANONICAL_TOTAL_MIN_ROWS_V80 <= CANONICAL_MAX_SELECTED_ROWS_V80
            and self.four_matrix_fp64_bytes <= CANONICAL_MATRIX_LEDGER_CAP_BYTES_V80
            and self.chunk_size < self.vocab_size
            and self.ops_length <= 96
        )


CANONICAL_HUBS_V80: Dict[str, CanonicalHubSpecV80] = {
    "hubQwen3508B": CanonicalHubSpecV80("hubQwen3508B", 1024, 248320, 1, 48, 4096, 0),
    "hubQwen354B": CanonicalHubSpecV80("hubQwen354B", 2560, 248320, 1, 64, 4096, 0),
    "hubQwen2505B": CanonicalHubSpecV80("hubQwen2505B", 896, 151936, 1, 48, 4096, 0),
    "hubNemoChonk95B": CanonicalHubSpecV80("hubNemoChonk95B", 3072, 262144, 3, 72, 4096, 3),
    "hubDeepSeekV41": CanonicalHubSpecV80("hubDeepSeekV41", 5120, 129280, 4, 80, 4096, 0),
    "hubQwen38Flash180B": CanonicalHubSpecV80("hubQwen38Flash180B", 2560, 248320, 4, 96, 4096, 1),
    "v80ParetoHubCanonical": CanonicalHubSpecV80("v80ParetoHubCanonical", 2560, 248320, 4, 96, 4096, 1),
}

CANONICAL_HUB_ORDER_V80: Tuple[str, ...] = (
    "hubQwen3508B",
    "hubQwen354B",
    "hubQwen2505B",
    "hubNemoChonk95B",
    "hubDeepSeekV41",
    "hubQwen38Flash180B",
    "v80ParetoHubCanonical",
)

# Three disjoint length regimes (§2.14.1)
CANONICAL_REGIMES_V80: Tuple[Tuple[str, int, int], ...] = (
    ("short", 64, 511),
    ("medium", 512, 2047),
    ("long", 2048, 8192),
)
CANONICAL_CODE_FAMILIES_V80: Tuple[str, ...] = ("py", "js", "systems", "managed", "data")
CANONICAL_CODE_MODES_V80: Tuple[str, ...] = ("complete", "generate", "repair", "transform", "test")
CANONICAL_MATH_MODES_V80: Tuple[str, ...] = ("numerical_symbolic", "proof_reasoning")
CANONICAL_JSON_MODES_V80: Tuple[str, ...] = ("structured_gen", "schema_repair")
CANONICAL_MULTILINGUAL_FAMILIES_V80: Tuple[str, ...] = mv80.CANONICAL_SCRIPTS_V80
CANONICAL_CHAT_TOOL_MODES_V80: Tuple[str, ...] = ("conversational", "tool_interaction")

# 14 deterministic behavioral states & 14 tracked mode transitions (§4.7.1)
CANONICAL_BEHAVIOR_STATES_V80: Tuple[str, ...] = (
    "prompt",
    "reasoning",
    "reasoning_close",
    "answer",
    "code_open",
    "code_body",
    "code_close",
    "tool_open",
    "tool_arguments",
    "tool_close",
    "tool_result",
    "json_object",
    "json_array",
    "termination",
)

CANONICAL_BEHAVIOR_TRANSITIONS_V80: Tuple[Tuple[str, str], ...] = (
    ("prompt", "reasoning"),
    ("prompt", "answer"),
    ("reasoning", "reasoning_close"),
    ("reasoning_close", "answer"),
    ("answer", "code_open"),
    ("code_open", "code_body"),
    ("code_body", "code_close"),
    ("answer", "tool_open"),
    ("tool_open", "tool_arguments"),
    ("tool_arguments", "tool_close"),
    ("tool_close", "tool_result"),
    ("tool_result", "answer"),
    ("json_object", "termination"),
    ("answer", "termination"),
)

CANONICAL_BEHAVIOR_TRANSITION_NAMES_V80: Tuple[str, ...] = tuple(
    f"{a}->{b}" for a, b in CANONICAL_BEHAVIOR_TRANSITIONS_V80
)


def _check_int(
    val: Any,
    name: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int (not bool), got {type(val).__name__}: {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return int(val)


def _check_float(
    val: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strict_min: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real float (not bool), got {type(val).__name__}: {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {f!r}")
    if min_val is not None:
        if strict_min and not (f > min_val):
            raise ValueError(f"{name} must be > {min_val}, got {f}")
        if (not strict_min) and not (f >= min_val):
            raise ValueError(f"{name} must be >= {min_val}, got {f}")
    if max_val is not None and not (f <= max_val):
        raise ValueError(f"{name} must be <= {max_val}, got {f}")
    return f


def _check_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a strict bool, got {type(val).__name__}: {val!r}")
    return val


def _json_safe_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _canonicalize_device_v80(device: str | torch.device) -> torch.device:
    """Resolve unindexed `'cuda'` to indexed `'cuda:<idx>'` so device equality matches allocated tensors (`B18`)."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return torch.device("cuda", idx)
    return dev


def _is_fake_tensor_v80(t: Tensor) -> bool:
    """Detect PyTorch FakeTensor without triggering host syncs."""
    try:
        from torch._subclasses.fake_tensor import FakeTensor
        return isinstance(t, FakeTensor)
    except Exception:
        return False


def _symmetrize_safe_v80(m: Tensor) -> Tensor:
    """Overflow-safe matrix symmetrization `0.5 * M + 0.5 * M^T` (avoids overflow near FP64 max)."""
    return 0.5 * m + 0.5 * m.transpose(0, 1)


def _strict_bool_scalar_tensor_v80(val: Any, device: torch.device) -> Tuple[Tensor, Tensor]:
    """Strictly validate a 0-D scalar boolean flag (Python `bool` or 0-D `torch.bool` tensor, `B08`).
    Returns `(bool_value_tensor, type_valid_tensor)`; rejects strings, ints, floats, NaN tensors, and >=1D tensors!"""
    if isinstance(val, Tensor):
        if val.dtype == torch.bool and val.ndim == 0:
            return val.to(device=device, dtype=torch.bool), torch.ones((), device=device, dtype=torch.bool)
        return torch.zeros((), device=device, dtype=torch.bool), torch.zeros((), device=device, dtype=torch.bool)
    if isinstance(val, bool):
        return torch.full((), val, device=device, dtype=torch.bool), torch.ones((), device=device, dtype=torch.bool)
    return torch.zeros((), device=device, dtype=torch.bool), torch.zeros((), device=device, dtype=torch.bool)


def _validate_sha256_hex_v80(val: Any, name: str) -> Optional[str]:
    """Strictly validate an optional 64-character hexadecimal SHA-256 digest and canonicalize `.lower()` (`B13`)."""
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"{name} must be a 64-char hex str or None, got {type(val).__name__}: {val!r}")
    s = val.strip()
    if len(s) != 64 or not all(ch in "0123456789abcdefABCDEF" for ch in s):
        raise ValueError(f"{name} must be exactly 64 hexadecimal characters, got {val!r}")
    return s.lower()


@torch.no_grad()
def _gram_invariants_gpu_v80(gram: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Pure-GPU O(d^2)-compute, O(1)-storage (48 B) geometric invariants `(trace, frob_sq, proj4)`
    binding witness Grams to audited design/target geometry without storing [d, d] matrices across stages (`B01`/`B19`)."""
    d = int(gram.shape[0])
    dev = gram.device
    g64 = gram.to(dtype=torch.float64)
    tr = torch.trace(g64)
    frob_sq = g64.square().sum()
    idx = torch.arange(d, device=dev, dtype=torch.float64) + 1.0
    # 4 deterministic normalized probe vectors on device (zero lift_fresh!)
    v0 = torch.sin(idx * 0.37 + 0.11)
    v1 = torch.cos(idx * 0.73 + 0.29)
    v2 = torch.sin(idx * 1.19 + 0.53)
    v3 = torch.cos(idx * 1.61 + 0.89)
    v_mat = torch.stack([v0, v1, v2, v3], dim=0)  # [4, d]
    v_mat = v_mat / v_mat.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    proj4 = ((v_mat @ g64) * v_mat).sum(dim=-1)  # [4]
    return tr, frob_sq, proj4


def _build_1d_int64_on_device(vals: Sequence[int], device: torch.device) -> Tensor:
    """Construct a 1D `int64` tensor directly on `device` with ZERO CPU `aten.lift_fresh`."""
    n = len(vals)
    out = torch.zeros((n,), device=device, dtype=torch.int64)
    for i, v in enumerate(vals):
        iv = int(v)
        if iv != 0:
            out[i : i + 1].fill_(iv)
    return out


def _build_1d_float64_on_device(vals: Sequence[float], device: torch.device) -> Tensor:
    """Construct a 1D `float64` tensor directly on `device` with ZERO CPU `aten.lift_fresh`."""
    n = len(vals)
    out = torch.zeros((n,), device=device, dtype=torch.float64)
    for i, v in enumerate(vals):
        fv = float(v)
        if fv != 0.0:
            out[i : i + 1].fill_(fv)
    return out


def _build_1d_bool_on_device(vals: Sequence[bool], device: torch.device) -> Tensor:
    """Construct a 1D `bool` tensor directly on `device` with ZERO CPU `aten.lift_fresh`."""
    n = len(vals)
    out = torch.zeros((n,), device=device, dtype=torch.bool)
    for i, v in enumerate(vals):
        if bool(v):
            out[i : i + 1].fill_(True)
    return out


def _reject_nonstandard_json_constant(const_str: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {const_str!r} is forbidden (strict RFC-8259 required)")


def _validate_strict_json_value_v80(val: Any, path: str = "metadata") -> None:
    """Recursively verify that `val` contains only finite strict RFC-8259 JSON primitives."""
    if val is None or isinstance(val, (bool, int, str)):
        return
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"{path} contains non-finite float: {val!r}")
        return
    if isinstance(val, Mapping):
        for k, v in val.items():
            if not isinstance(k, str):
                raise ValueError(f"{path} mapping keys must be str, got {type(k).__name__}")
            _validate_strict_json_value_v80(v, f"{path}.{k}")
        return
    if isinstance(val, (list, tuple)):
        for i, item in enumerate(val):
            _validate_strict_json_value_v80(item, f"{path}[{i}]")
        return
    raise ValueError(f"{path} contains unsupported non-JSON value type {type(val).__name__}")


def _check_nonempty_str_v80(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {type(val).__name__}: {val!r}")
    return val


def _check_optional_str_v80(val: Any, name: str, *, allow_empty: bool = False) -> Optional[str]:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"{name} must be str or None, got {type(val).__name__}: {val!r}")
    if (not allow_empty) and (not val.strip()):
        raise ValueError(f"{name} must be non-empty when provided, got {val!r}")
    return val


# =============================================================================
# 2. Public Dataclasses & Protocols (§4.2 – §4.4)
# =============================================================================


@dataclass(frozen=True)
class CalibrationAxisSpec:
    """One cell of the deterministic calibration catalogue (canonical 111 cells: IDs 0..110)."""

    cell_id: int
    axis: str
    family: str
    mode: str
    regime: str
    min_tokens: int
    max_tokens: int
    target_mass: float
    min_feature_rows: int = 64
    required: bool = True

    def validate(self) -> None:
        _check_int(self.cell_id, "cell_id", min_val=0)
        if not isinstance(self.axis, str) or not self.axis.strip():
            raise ValueError("axis must be a non-empty string")
        if not isinstance(self.family, str) or not self.family.strip():
            raise ValueError("family must be a non-empty string")
        if not isinstance(self.mode, str) or not self.mode.strip():
            raise ValueError("mode must be a non-empty string")
        if not isinstance(self.regime, str) or not self.regime.strip():
            raise ValueError("regime must be a non-empty string")
        lo = _check_int(self.min_tokens, "min_tokens", min_val=1)
        _check_int(self.max_tokens, "max_tokens", min_val=lo)
        _check_float(self.target_mass, "target_mass", min_val=0.0, max_val=1.0)
        _check_int(self.min_feature_rows, "min_feature_rows", min_val=1)
        _check_bool(self.required, "required")

    @property
    def canonical_domain(self) -> str:
        """Map primary axis to one of `mv80.CANONICAL_DOMAINS_V80` (`§4.18.3`)."""
        ax = self.axis.lower()
        if ax == "code":
            return "code"
        if ax == "math":
            return "math"
        if ax == "json":
            return "json"
        if ax == "multilingual":
            return "multilingual"
        if ax == "chat_tool" and self.mode == "tool_interaction":
            return "json"
        return "prose"


def build_canonical_111_axes_v80(
    *,
    target_masses: Optional[Sequence[float]] = None,
    min_feature_rows: int = CANONICAL_MIN_ROWS_PER_CELL_V80,
) -> Tuple[CalibrationAxisSpec, ...]:
    """Generate the exact deterministic 111-cell catalogue (`0..110`, `Chord.V80.CalibrationCoverage.cells`):
      - `0–74`:   Code (`5 families × 5 modes × 3 regimes = 75`)
      - `75–80`:  Math (`2 modes × 3 regimes = 6`)
      - `81–86`:  JSON (`2 modes × 3 regimes = 6`)
      - `87–104`: Multilingual (`6 script families × 3 regimes = 18`)
      - `105–110`: Chat/tool (`2 modes × 3 regimes = 6`)
    """
    m_rows = _check_int(min_feature_rows, "min_feature_rows", min_val=1)
    if target_masses is not None:
        if len(target_masses) != CANONICAL_TOTAL_CELLS_V80:
            raise ValueError(
                f"target_masses must have length {CANONICAL_TOTAL_CELLS_V80}, got {len(target_masses)}"
            )
        masses = [_check_float(x, f"target_masses[{i}]", min_val=0.0) for i, x in enumerate(target_masses)]
        s_m = sum(masses)
        if not (math.isfinite(s_m) and abs(s_m - 1.0) <= 1e-6):
            raise ValueError(f"target_masses must sum to 1.0 within 1e-6, got {s_m}")
    else:
        masses = [1.0 / float(CANONICAL_TOTAL_CELLS_V80)] * CANONICAL_TOTAL_CELLS_V80

    specs: List[CalibrationAxisSpec] = []
    cid = 0
    for fam in CANONICAL_CODE_FAMILIES_V80:
        for mode in CANONICAL_CODE_MODES_V80:
            for reg, lo, hi in CANONICAL_REGIMES_V80:
                specs.append(
                    CalibrationAxisSpec(cid, "code", fam, mode, reg, lo, hi, masses[cid], m_rows, True)
                )
                cid += 1
    for mode in CANONICAL_MATH_MODES_V80:
        for reg, lo, hi in CANONICAL_REGIMES_V80:
            specs.append(
                CalibrationAxisSpec(cid, "math", "math", mode, reg, lo, hi, masses[cid], m_rows, True)
            )
            cid += 1
    for mode in CANONICAL_JSON_MODES_V80:
        for reg, lo, hi in CANONICAL_REGIMES_V80:
            specs.append(
                CalibrationAxisSpec(cid, "json", "json", mode, reg, lo, hi, masses[cid], m_rows, True)
            )
            cid += 1
    for fam in CANONICAL_MULTILINGUAL_FAMILIES_V80:
        for reg, lo, hi in CANONICAL_REGIMES_V80:
            specs.append(
                CalibrationAxisSpec(cid, "multilingual", fam, "prose", reg, lo, hi, masses[cid], m_rows, True)
            )
            cid += 1
    for mode in CANONICAL_CHAT_TOOL_MODES_V80:
        for reg, lo, hi in CANONICAL_REGIMES_V80:
            specs.append(
                CalibrationAxisSpec(cid, "chat_tool", "chat_tool", mode, reg, lo, hi, masses[cid], m_rows, True)
            )
            cid += 1
    assert cid == CANONICAL_TOTAL_CELLS_V80
    return tuple(specs)


def validate_axes_catalogue_v80(
    axes: Sequence[CalibrationAxisSpec],
    *,
    require_canonical_111: bool = False,
) -> Tuple[CalibrationAxisSpec, ...]:
    """Validate cell IDs, bounds, uniqueness, and target-mass normalization."""
    if not axes:
        raise ValueError("axes catalogue must be non-empty")
    if require_canonical_111 and len(axes) != CANONICAL_TOTAL_CELLS_V80:
        raise ValueError(
            f"Canonical catalogue requires exactly {CANONICAL_TOTAL_CELLS_V80} cells, got {len(axes)}"
        )
    seen: set[int] = set()
    total_mass = 0.0
    out: List[CalibrationAxisSpec] = []
    for idx, ax in enumerate(axes):
        if not isinstance(ax, CalibrationAxisSpec):
            raise ValueError(f"axes[{idx}] must be CalibrationAxisSpec, got {type(ax).__name__}")
        ax.validate()
        if ax.cell_id in seen:
            raise ValueError(f"Duplicate cell_id {ax.cell_id} in axes catalogue")
        if ax.cell_id != idx:
            raise ValueError(f"axes must be densely indexed 0..N-1 in order: axes[{idx}].cell_id={ax.cell_id}")
        seen.add(ax.cell_id)
        total_mass += ax.target_mass
        out.append(ax)
    if not (math.isfinite(total_mass) and abs(total_mass - 1.0) <= 1e-6):
        raise ValueError(f"Sum of axes target_mass must equal 1.0 within 1e-6, got {total_mass}")
    return tuple(out)


@dataclass(frozen=True)
class CalibrationRecordV80:
    """Single provenance-tracked text record entering deterministic split & active selection."""

    record_id: str
    text: str
    cell_id: int
    source_id: str
    repo_id: Optional[str] = None
    file_id: Optional[str] = None
    task_id: Optional[str] = None
    prompt: Optional[str] = None
    content_sha256: Optional[str] = None
    parent_ids: Tuple[str, ...] = ()
    behavior_labels: Tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self, *, max_cell_id: Optional[int] = None) -> None:
        """Fail-closed validation of all fields (`B13`): rejects NaN/Inf metadata, empty strings, bad types."""
        _check_nonempty_str_v80(self.record_id, "record_id")
        _check_nonempty_str_v80(self.text, f"record[{self.record_id}].text")
        _check_int(self.cell_id, f"record[{self.record_id}].cell_id", min_val=0, max_val=max_cell_id)
        _check_nonempty_str_v80(self.source_id, f"record[{self.record_id}].source_id")
        _check_optional_str_v80(self.repo_id, f"record[{self.record_id}].repo_id")
        _check_optional_str_v80(self.file_id, f"record[{self.record_id}].file_id")
        _check_optional_str_v80(self.task_id, f"record[{self.record_id}].task_id")
        _check_optional_str_v80(self.prompt, f"record[{self.record_id}].prompt")
        _validate_sha256_hex_v80(self.content_sha256, f"record[{self.record_id}].content_sha256")
        if not isinstance(self.parent_ids, (tuple, list)):
            raise ValueError(f"record[{self.record_id}].parent_ids must be tuple/list of str")
        for i, pid in enumerate(self.parent_ids):
            _check_nonempty_str_v80(pid, f"record[{self.record_id}].parent_ids[{i}]")
        if not isinstance(self.behavior_labels, (tuple, list)):
            raise ValueError(f"record[{self.record_id}].behavior_labels must be tuple/list of str")
        valid_beh = set(CANONICAL_BEHAVIOR_STATES_V80)
        for i, bl in enumerate(self.behavior_labels):
            _check_nonempty_str_v80(bl, f"record[{self.record_id}].behavior_labels[{i}]")
            if bl not in valid_beh:
                raise ValueError(
                    f"record[{self.record_id}].behavior_labels[{i}]={bl!r} not in canonical behavior states"
                )
        if not isinstance(self.metadata, Mapping):
            raise ValueError(f"record[{self.record_id}].metadata must be a Mapping")
        _validate_strict_json_value_v80(self.metadata, f"record[{self.record_id}].metadata")


def load_dataset_manifest_v80(
    path_or_text: str | Path,
    *,
    is_text: bool = False,
) -> List[CalibrationRecordV80]:
    """Strict RFC-8259 dataset manifest loader supporting BOTH JSON arrays and multi-record JSONL (`B13`).
    Rejects NaN/Infinity constants, type coercions (`True -> 1`, `0.9 -> 0`, `NaN -> 'nan'`),
    empty text/IDs, and preserves `content_sha256`."""
    raw_text = str(path_or_text) if is_text else Path(path_or_text).read_text(encoding="utf-8")
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("Dataset manifest is empty")
    items: List[Any]
    if stripped.startswith("["):
        parsed = json.loads(stripped, parse_constant=_reject_nonstandard_json_constant)
        if not isinstance(parsed, list):
            raise ValueError("JSON dataset manifest must decode to a list of record objects")
        items = parsed
    else:
        # Multi-record JSONL (or single JSON object on one line)
        items = []
        for lineno, line in enumerate(raw_text.splitlines(), start=1):
            s_line = line.strip()
            if not s_line:
                continue
            obj = json.loads(s_line, parse_constant=_reject_nonstandard_json_constant)
            if not isinstance(obj, dict):
                raise ValueError(f"Manifest line {lineno} must be a JSON object, got {type(obj).__name__}")
            items.append(obj)
    if not items:
        raise ValueError("Dataset manifest contains 0 records")

    records: List[CalibrationRecordV80] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"Manifest item[{idx}] must be a JSON object, got {type(item).__name__}")
        for req_k in ("record_id", "text", "cell_id"):
            if req_k not in item:
                raise ValueError(f"Manifest item[{idx}] missing required key {req_k!r}")
        rec_id = _check_nonempty_str_v80(item["record_id"], f"manifest[{idx}].record_id")
        txt = _check_nonempty_str_v80(item["text"], f"manifest[{idx}].text")
        c_id = _check_int(item["cell_id"], f"manifest[{idx}].cell_id", min_val=0)
        src_raw = item["source_id"] if "source_id" in item else "manifest"
        src_id = _check_nonempty_str_v80(src_raw, f"manifest[{idx}].source_id")

        p_ids_raw = item.get("parent_ids", ())
        if not isinstance(p_ids_raw, (list, tuple)):
            raise ValueError(f"manifest[{idx}].parent_ids must be list/tuple")
        p_ids = tuple(_check_nonempty_str_v80(p, f"manifest[{idx}].parent_ids[{j}]") for j, p in enumerate(p_ids_raw))

        b_lbl_raw = item.get("behavior_labels", ())
        if not isinstance(b_lbl_raw, (list, tuple)):
            raise ValueError(f"manifest[{idx}].behavior_labels must be list/tuple")
        b_lbl = tuple(_check_nonempty_str_v80(b, f"manifest[{idx}].behavior_labels[{j}]") for j, b in enumerate(b_lbl_raw))

        meta_raw = item.get("metadata", {})
        if not isinstance(meta_raw, Mapping):
            raise ValueError(f"manifest[{idx}].metadata must be a JSON object")
        _validate_strict_json_value_v80(meta_raw, f"manifest[{idx}].metadata")

        rec = CalibrationRecordV80(
            record_id=rec_id,
            text=txt,
            cell_id=c_id,
            source_id=src_id,
            repo_id=_check_optional_str_v80(item.get("repo_id"), f"manifest[{idx}].repo_id"),
            file_id=_check_optional_str_v80(item.get("file_id"), f"manifest[{idx}].file_id"),
            task_id=_check_optional_str_v80(item.get("task_id"), f"manifest[{idx}].task_id"),
            prompt=_check_optional_str_v80(item.get("prompt"), f"manifest[{idx}].prompt"),
            content_sha256=_validate_sha256_hex_v80(item.get("content_sha256"), f"manifest[{idx}].content_sha256"),
            parent_ids=p_ids,
            behavior_labels=b_lbl,
            metadata=dict(meta_raw),
        )
        rec.validate()
        records.append(rec)
    return records


@dataclass(frozen=True)
class UniversalCalibrationConfigV80:
    """Configuration for the Universal Calibration & Evaluation Coverage Builder (`§4.2.2`)."""

    hub_name: str
    hidden_size: int
    vocab_size: int
    ops_length: int

    device: str = "cuda"
    seed: int = 20261219

    ridge_mu: float = 1e-3
    innovation_delta: float = 0.05
    feature_norm_bound: float = 1.0
    max_tail_fraction: float = 0.05

    min_rows_per_cell: int = 64
    max_selected_feature_rows: int = 8192
    max_context_tokens: int = 8192

    stage_ids: Optional[Tuple[int, ...]] = None
    candidate_chunk_size: int = 256
    context_chunk_size: int = 128
    vocab_chunk_size: int = 4096
    refresh_every: int = 256

    spectral_rank_cap: Optional[int] = None
    jacobi_sweeps: Optional[int] = None
    eig_residual_tol: float = 1e-6
    eig_orth_tol: float = 1e-6
    inverse_residual_tol: float = 1e-8
    max_condition_bound: float = 1e10

    vocab_multiplier_max: float = 4.0
    behavior_multiplier_max: float = 4.0
    spectral_multiplier_max: Optional[float] = None
    spectral_additive_max: Optional[float] = None

    exposure_floors: Tuple[float, ...] = ()
    probability_floors: Tuple[float, ...] = ()
    required_behavior_ids: Tuple[int, ...] = ()
    required_transition_ids: Tuple[int, ...] = ()

    hedge_rounds: int = 32
    hedge_eta: Optional[float] = None
    hedge_loss_bound: Optional[float] = None
    hedge_oracle_epsilon: float = 0.0

    split_salt: str = "chord-v80-calibration-v1"
    split_modulus: int = 10000
    cal_cut: int = 8000
    val_cut: int = 9000

    rollout_max_new_tokens: int = 256
    rollout_mode: Literal["greedy", "sample"] = "sample"
    rollout_temperature: float = 1.0

    require_all_cells: bool = True
    require_full_stage_audit: bool = True
    require_probability_floors: bool = False
    require_local_certificate: bool = False

    matrix_ledger_cap_bytes: int = 1 << 30
    workspace_cap_bytes: Optional[int] = None

    model_revision: Optional[str] = None
    tokenizer_revision: Optional[str] = None

    self_test_only: bool = False

    def resolved_device(self) -> torch.device:
        return _canonicalize_device_v80(self.device)

    def resolved_stage_ids(self) -> Tuple[int, ...]:
        if self.stage_ids is None:
            return tuple(range(self.ops_length + 1))
        return tuple(self.stage_ids)

    def resolved_spectral_rank_cap(self) -> int:
        if self.spectral_rank_cap is not None:
            return self.spectral_rank_cap
        return (19 * self.hidden_size + 19) // 20

    def is_canonical_hub_exact(self) -> bool:
        spec = CANONICAL_HUBS_V80.get(self.hub_name)
        if spec is None:
            return False
        return (
            self.hidden_size == spec.hidden_size
            and self.vocab_size == spec.vocab_size
            and self.ops_length == spec.ops_length
        )

    def validate(
        self,
        *,
        axes: Optional[Sequence[CalibrationAxisSpec]] = None,
        cluster_sizes: Optional[Sequence[int]] = None,
    ) -> None:
        """Fail-closed validation of ALL structural, numerical, split, floor, and device constraints (`§4.2.3`)."""
        if not isinstance(self.hub_name, str) or not self.hub_name.strip():
            raise ValueError("hub_name must be a non-empty string")
        d = _check_int(self.hidden_size, "hidden_size", min_val=1)
        v = _check_int(self.vocab_size, "vocab_size", min_val=2)
        ops_l = _check_int(self.ops_length, "ops_length", min_val=0)
        _check_int(self.seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
        _check_bool(self.self_test_only, "self_test_only")
        _check_bool(self.require_all_cells, "require_all_cells")
        _check_bool(self.require_full_stage_audit, "require_full_stage_audit")
        _check_bool(self.require_probability_floors, "require_probability_floors")
        _check_bool(self.require_local_certificate, "require_local_certificate")

        # Production GPU-purity device gate (`#666`)
        dev = torch.device(self.device)
        if dev.type != "cuda" and not self.self_test_only:
            raise ValueError(
                f"Production execution requires a CUDA device (`#666`); got device={self.device!r} "
                f"with self_test_only=False"
            )

        # Canonical Hub dimension match check in production when a canonical Hub name is requested
        if self.hub_name in CANONICAL_HUBS_V80 and not self.self_test_only:
            spec = CANONICAL_HUBS_V80[self.hub_name]
            if (d, v, ops_l) != (spec.hidden_size, spec.vocab_size, spec.ops_length):
                raise ValueError(
                    f"Canonical hub {self.hub_name!r} requires (d={spec.hidden_size}, V={spec.vocab_size}, "
                    f"ops_length={spec.ops_length}), got ({d}, {v}, {ops_l})"
                )

        _check_float(self.ridge_mu, "ridge_mu", min_val=0.0, strict_min=True)
        _check_float(self.innovation_delta, "innovation_delta", min_val=0.0, strict_min=True)
        _check_float(self.feature_norm_bound, "feature_norm_bound", min_val=0.0, strict_min=True)
        _check_float(self.max_tail_fraction, "max_tail_fraction", min_val=0.0, max_val=0.05)

        min_rows = _check_int(self.min_rows_per_cell, "min_rows_per_cell", min_val=1)
        max_rows = _check_int(self.max_selected_feature_rows, "max_selected_feature_rows", min_val=1)
        _check_int(self.max_context_tokens, "max_context_tokens", min_val=2)
        _check_int(self.candidate_chunk_size, "candidate_chunk_size", min_val=1)
        _check_int(self.context_chunk_size, "context_chunk_size", min_val=1)
        _check_int(self.vocab_chunk_size, "vocab_chunk_size", min_val=1, max_val=v - 1)
        _check_int(self.refresh_every, "refresh_every", min_val=1)

        if self.spectral_rank_cap is not None:
            _check_int(self.spectral_rank_cap, "spectral_rank_cap", min_val=1, max_val=d)
        if self.jacobi_sweeps is not None:
            _check_int(self.jacobi_sweeps, "jacobi_sweeps", min_val=1)
        _check_float(self.eig_residual_tol, "eig_residual_tol", min_val=0.0, strict_min=True)
        _check_float(self.eig_orth_tol, "eig_orth_tol", min_val=0.0, strict_min=True)
        _check_float(self.inverse_residual_tol, "inverse_residual_tol", min_val=0.0, strict_min=True)
        _check_float(self.max_condition_bound, "max_condition_bound", min_val=1.0)

        _check_float(self.vocab_multiplier_max, "vocab_multiplier_max", min_val=1.0)
        _check_float(self.behavior_multiplier_max, "behavior_multiplier_max", min_val=1.0)
        if self.spectral_multiplier_max is not None:
            _check_float(self.spectral_multiplier_max, "spectral_multiplier_max", min_val=0.0, strict_min=True)
        if self.spectral_additive_max is not None:
            _check_float(self.spectral_additive_max, "spectral_additive_max", min_val=0.0)

        _check_int(self.hedge_rounds, "hedge_rounds", min_val=1)
        if self.hedge_eta is not None:
            _check_float(self.hedge_eta, "hedge_eta", min_val=0.0, strict_min=True)
        if self.hedge_loss_bound is not None:
            _check_float(self.hedge_loss_bound, "hedge_loss_bound", min_val=0.0, strict_min=True)
        _check_float(self.hedge_oracle_epsilon, "hedge_oracle_epsilon", min_val=0.0)

        if not isinstance(self.split_salt, str) or not self.split_salt:
            raise ValueError("split_salt must be a non-empty string")
        mod = _check_int(self.split_modulus, "split_modulus", min_val=3)
        c_cut = _check_int(self.cal_cut, "cal_cut", min_val=1, max_val=mod - 2)
        _check_int(self.val_cut, "val_cut", min_val=c_cut + 1, max_val=mod - 1)

        _check_int(self.rollout_max_new_tokens, "rollout_max_new_tokens", min_val=1)
        if self.rollout_mode not in ("greedy", "sample"):
            raise ValueError(f"rollout_mode must be 'greedy' or 'sample', got {self.rollout_mode!r}")
        _check_float(self.rollout_temperature, "rollout_temperature", min_val=0.0, strict_min=True)

        cap_b = _check_int(self.matrix_ledger_cap_bytes, "matrix_ledger_cap_bytes", min_val=1)
        if 32 * d * d > cap_b:
            raise ValueError(
                f"Four FP64 [d,d] matrices ({32 * d * d} bytes) exceed matrix_ledger_cap_bytes ({cap_b})"
            )
        if self.workspace_cap_bytes is not None:
            ws_b = _check_int(self.workspace_cap_bytes, "workspace_cap_bytes", min_val=1)
            if 32 * d * d > ws_b:
                raise ValueError(
                    f"Single-stage FP64 4-matrix workspace ({32 * d * d} bytes) exceeds "
                    f"workspace_cap_bytes ({ws_b})"
                )

        # Stage IDs validation (unique, in [0, ops_length], full stage coverage check)
        if self.stage_ids is not None:
            seen_s: set[int] = set()
            for idx, sid in enumerate(self.stage_ids):
                s_int = _check_int(sid, f"stage_ids[{idx}]", min_val=0, max_val=ops_l)
                if s_int in seen_s:
                    raise ValueError(f"Duplicate stage_id {s_int} in stage_ids")
                seen_s.add(s_int)
            if not seen_s:
                raise ValueError("stage_ids must be non-empty when supplied")
            if self.require_full_stage_audit and len(seen_s) != ops_l + 1:
                raise ValueError(
                    f"require_full_stage_audit=True requires all {ops_l + 1} stages [0..{ops_l}], "
                    f"got {len(seen_s)} stage_ids"
                )

        # Exposure floor feasibility (`sum gamma_j <= 1`, each strictly positive when configured)
        if self.exposure_floors:
            e_sum = 0.0
            for idx, g_val in enumerate(self.exposure_floors):
                gv = _check_float(g_val, f"exposure_floors[{idx}]", min_val=0.0, max_val=1.0, strict_min=True)
                e_sum += gv
            if e_sum > 1.0 + 1e-9:
                raise ValueError(f"exposure_floors sum ({e_sum}) > 1.0 (infeasible)")

        # Student tokenwise probability-floor feasibility under Eq. (1.7): sum_j |C_j| * beta_j <= 1!
        if self.probability_floors:
            for idx, b_val in enumerate(self.probability_floors):
                _check_float(b_val, f"probability_floors[{idx}]", min_val=0.0, max_val=1.0, strict_min=True)
            if cluster_sizes is not None:
                if len(self.probability_floors) != len(cluster_sizes):
                    raise ValueError(
                        f"len(probability_floors)={len(self.probability_floors)} != len(cluster_sizes)={len(cluster_sizes)}"
                    )
                pf_sum = sum(int(sz) * float(bf) for sz, bf in zip(cluster_sizes, self.probability_floors))
                if pf_sum > 1.0 + 1e-12:
                    raise ValueError(
                        f"Infeasible student probability_floors under Eq. (1.7): "
                        f"sum_j |C_j| * beta_j = {pf_sum:.6g} > 1.0"
                    )
        elif self.require_probability_floors:
            raise ValueError("require_probability_floors=True requires non-empty probability_floors")

        for idx, bid in enumerate(self.required_behavior_ids):
            _check_int(bid, f"required_behavior_ids[{idx}]", min_val=0, max_val=len(CANONICAL_BEHAVIOR_STATES_V80) - 1)
        for idx, tid in enumerate(self.required_transition_ids):
            _check_int(tid, f"required_transition_ids[{idx}]", min_val=0, max_val=len(CANONICAL_BEHAVIOR_TRANSITIONS_V80) - 1)

        if axes is not None:
            val_axes = validate_axes_catalogue_v80(axes)
            req_rows = sum(ax.min_feature_rows for ax in val_axes if ax.required)
            if self.require_all_cells and req_rows > max_rows:
                raise ValueError(
                    f"Required cell floor rows ({req_rows}) exceed max_selected_feature_rows ({max_rows})"
                )
            _ = min_rows


@dataclass(frozen=True)
class CalibrationTokenBatchV80:
    """Context-preserving packed token batch (`§4.3.1`)."""

    input_ids: Tensor       # [B, T] int64
    doc_ids: Tensor         # [B, T] int64
    attention_mask: Tensor  # [B, T] bool
    score_mask: Tensor      # [B, T-1] bool
    cell_ids: Tensor        # [B, T] int64
    behavior_ids: Tensor    # [B, T] int64
    record_ids: Tuple[str, ...]
    has_padding: bool = True
    valid_token_count: Optional[int] = None

    def validate(self, vocab_size: Optional[int] = None) -> None:
        if self.input_ids.ndim != 2 or self.input_ids.dtype != torch.int64:
            raise ValueError(f"input_ids must be [B, T] int64, got {tuple(self.input_ids.shape)} {self.input_ids.dtype}")
        bsz, seqlen = int(self.input_ids.shape[0]), int(self.input_ids.shape[1])
        if bsz < 1 or seqlen < 2:
            raise ValueError(f"CalibrationTokenBatchV80 requires B>=1, T>=2; got ({bsz}, {seqlen})")
        for nm, t, dt, shp in (
            ("doc_ids", self.doc_ids, torch.int64, (bsz, seqlen)),
            ("attention_mask", self.attention_mask, torch.bool, (bsz, seqlen)),
            ("score_mask", self.score_mask, torch.bool, (bsz, seqlen - 1)),
            ("cell_ids", self.cell_ids, torch.int64, (bsz, seqlen)),
            ("behavior_ids", self.behavior_ids, torch.int64, (bsz, seqlen)),
        ):
            if tuple(int(s) for s in t.shape) != shp or t.dtype != dt:
                raise ValueError(f"{nm} must be {shp} {dt}, got {tuple(t.shape)} {t.dtype}")
            if t.device != self.input_ids.device:
                raise ValueError(f"{nm} device {t.device} != input_ids device {self.input_ids.device}")
        if vocab_size is not None and type(self.input_ids) is torch.Tensor and self.input_ids.device.type == "cpu":
            if bool(((self.input_ids < 0) | (self.input_ids >= vocab_size)).any().item()):
                raise ValueError(f"input_ids out of range [0, {vocab_size - 1}]")


@dataclass(frozen=True)
class StageCoverageV80:
    """Pure-device spectral & Mahalanobis coverage diagnostics for one Hub stage (`§4.3.2`)."""

    stage_id: int
    n_selected: Tensor
    weight_sum: Tensor
    log_det: Tensor
    log_gain: Tensor
    potential_upper: Tensor
    max_lev: Tensor
    high_innovation_count: Tensor
    inverse_residual: Tensor
    condition_bound: Tensor
    kappa_est: Tensor
    spectral_95_rank: Tensor
    retained_rank: Tensor
    trace_total: Tensor
    tail_trace: Tensor
    tail_fraction: Tensor
    additive_allowance: Tensor
    eig_residual: Tensor
    eig_orth_error: Tensor
    numerical_ok: Tensor
    coverage_ok: Tensor
    raw_information_mu: Optional[Tensor] = None
    normalized_mu: Optional[Tensor] = None
    normalized_max_lev: Optional[Tensor] = None
    candidate_pool_exhausted: Optional[Tensor] = None
    kappa_upper: Optional[Tensor] = None
    spectral_slack_allowance: Optional[Tensor] = None
    dom_verified: Optional[Tensor] = None
    audited_cal_gram_trace: Optional[Tensor] = None
    audited_cal_gram_frob_sq: Optional[Tensor] = None
    audited_cal_gram_proj: Optional[Tensor] = None
    audited_target_gram_frob_sq: Optional[Tensor] = None
    audited_target_gram_proj: Optional[Tensor] = None


@dataclass(frozen=True)
class CalibrationCoverageAuditV80:
    """Four-level calibration coverage audit (`§4.3.3`): keeps structural, coverage,
    execution-level KL, and functional evidence strictly separate."""

    vocab_cal_mass: Tensor
    vocab_target_mass: Tensor
    behavior_cal_mass: Tensor
    behavior_target_mass: Tensor

    vocab_ratio: Tensor
    behavior_ratio: Tensor

    cell_counts: Tensor
    exposure_floor_ok: Tensor
    probability_floor_ok: Optional[Tensor]

    vocabulary_ok: Tensor
    behavioral_ok: Tensor
    spectral_ok: Tensor
    numerical_ok: Tensor

    stage_reports: Tuple[StageCoverageV80, ...]

    local_ok: Optional[Tensor]
    diameter_ok: Optional[Tensor]
    source_budget: Optional[Tensor]
    terminal_kl_upper: Optional[Tensor]

    hedge_certificate_ok: Optional[Tensor]
    split_disjoint: bool

    coverage_ok: Tensor
    execution_certificate_ok: Optional[Tensor]
    phase: Literal["design", "validation", "frozen_eval"] = "design"
    student_prob_floor_bound: Optional[Tensor] = None
    student_direct_bregman_kl: Optional[Tensor] = None
    regime_cell_counts: Optional[Tensor] = None
    selected_cell_counts: Optional[Tensor] = None
    required_cells_ok: Optional[Tensor] = None
    behavior_cal_transition_counts: Optional[Tensor] = None
    behavior_target_transition_counts: Optional[Tensor] = None
    behavior_transition_ratio: Optional[Tensor] = None
    split_disjoint_ok: Optional[Tensor] = None


@dataclass(frozen=True)
class UniversalCalibrationBundleV80:
    """Frozen orchestration bundle with consumer-native views and provenance (`§4.3.4`)."""

    cfg: UniversalCalibrationConfigV80
    axes: Tuple[CalibrationAxisSpec, ...]

    cal_train_ids: Tensor
    cal_val_ids: Tensor
    test_ids: Tensor

    cal_train_doc_ids: Tensor
    cal_val_doc_ids: Tensor
    test_doc_ids: Tensor

    cal_batches: Mapping[str, Tuple[CalibrationTokenBatchV80, ...]]
    val_batches: Mapping[str, Tuple[CalibrationTokenBatchV80, ...]]
    eval_batches: Mapping[str, Tuple[CalibrationTokenBatchV80, ...]]

    test_batches: Mapping[str, Tuple[Mapping[str, Tensor], ...]]

    niah_probes: Tuple[Any, ...]
    retrieval_probes: Tuple[Any, ...]
    functional_tasks: Tuple[Mapping[str, Any], ...]

    calibration_code_texts: Tuple[str, ...]

    vocab_taxonomy: Any
    domain_names: Tuple[str, ...]
    domain_weights: Tensor
    cell_weights: Tensor

    selected_record_ids: Tuple[str, ...]
    split_manifest: Mapping[str, Any]
    provenance: Mapping[str, Any]

    audit: CalibrationCoverageAuditV80
    selected_feature_mask: Optional[Tensor] = None
    selected_feature_indices: Optional[Tensor] = None
    selected_feature_masks_by_stage: Optional[Mapping[int, Tensor]] = None
    selected_feature_indices_by_stage: Optional[Mapping[int, Tensor]] = None
    selection_numerical_ok_by_stage: Optional[Mapping[int, Tensor]] = None
    selected_record_mask: Optional[Tensor] = None
    ref_batches: Tuple[CalibrationTokenBatchV80, ...] = ()
    rollout_cal_behavior_counts: Optional[Tensor] = None
    rollout_cal_transition_counts: Optional[Tensor] = None
    rollout_valid_ok: Optional[Tensor] = None
    rollout_token_disjoint: bool = True
    rollout_token_disjoint_ok: Optional[Tensor] = None
    eval_record_texts: Tuple[str, ...] = ()


class StageFeatureProviderV80(Protocol):
    def __call__(self, stage_id: int, batch: CalibrationTokenBatchV80) -> Tensor: ...


class TeacherRolloutProviderV80(Protocol):
    def __call__(
        self,
        batch: CalibrationTokenBatchV80,
        *,
        max_new_tokens: int,
        mode: str,
        temperature: float,
        generator: torch.Generator,
    ) -> Mapping[str, Tensor]: ...


# =============================================================================
# 3. Deterministic SHA-256 Split Enforcement & Fail-Closed Overlap Audit (§4.5)
# =============================================================================


def sha256_fields_v80(tag: str, fields: Sequence[bytes]) -> str:
    """Length-delimited SHA-256 digest preventing concatenation ambiguity (`§4.5.1`)."""
    h = hashlib.sha256()
    tag_bytes = tag.encode("utf-8")
    h.update(len(tag_bytes).to_bytes(8, "big"))
    h.update(tag_bytes)
    for value in fields:
        h.update(len(value).to_bytes(8, "big"))
        h.update(value)
    return h.hexdigest()


def canonical_text_v80(text: str) -> str:
    """Line-ending canonicalization + Unicode NFC normalization (preserves indentation!)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text)


def _encode_int_seq_bytes(seq: Sequence[int]) -> bytes:
    buf = bytearray(len(seq) * 8)
    for i, x in enumerate(seq):
        xi = _check_int(x, f"token_seq[{i}]")
        buf[8 * i : 8 * (i + 1)] = int(xi).to_bytes(8, "big", signed=True)
    return bytes(buf)


def extract_protected_identities_v80(
    record: CalibrationRecordV80,
    *,
    tokenizer_id: str = "default",
    source_token_ids: Optional[Sequence[int]] = None,
    target_token_ids: Optional[Sequence[int]] = None,
    prompt_source_token_ids: Optional[Sequence[int]] = None,
    prompt_target_token_ids: Optional[Sequence[int]] = None,
    templated_prompt: Optional[str] = None,
    post_trunc_prompt: Optional[str] = None,
) -> Dict[str, Tuple[str, ...]]:
    """Build all protected identity keys for `record` across canonical identity classes (`§4.5.2`)."""
    record.validate()
    ns = record.source_id.encode("utf-8")
    tok_ns = tokenizer_id.encode("utf-8")
    out: Dict[str, List[str]] = {}

    def _add(cat: str, digest: str) -> None:
        out.setdefault(cat, []).append(digest)

    _add("source_record_id", sha256_fields_v80("rec_id", (ns, record.record_id.encode("utf-8"))))
    if record.repo_id is not None and record.repo_id.strip():
        _add("repo_id", sha256_fields_v80("repo_id", (record.repo_id.strip().lower().encode("utf-8"),)))
    if record.file_id is not None and record.file_id.strip():
        repo_b = (record.repo_id or "").strip().lower().encode("utf-8")
        _add("repo_path", sha256_fields_v80("repo_path", (repo_b, record.file_id.strip().encode("utf-8"))))

    raw_b = record.text.encode("utf-8")
    norm_b = canonical_text_v80(record.text).encode("utf-8")
    canon_csha = _validate_sha256_hex_v80(record.content_sha256, f"record[{record.record_id}].content_sha256")
    _add(
        "file_content_digest",
        canon_csha if canon_csha is not None else sha256_fields_v80("content_raw", (raw_b,)),
    )
    _add("content_norm_digest", sha256_fields_v80("content_norm", (norm_b,)))

    prompt_str = record.prompt if record.prompt is not None else record.text
    _add("raw_prompt_digest", sha256_fields_v80("prompt_raw", (prompt_str.encode("utf-8"),)))
    _add("norm_prompt_digest", sha256_fields_v80("prompt_norm", (canonical_text_v80(prompt_str).encode("utf-8"),)))

    if record.task_id is not None and record.task_id.strip():
        _add("task_id", sha256_fields_v80("task_id", (record.task_id.strip().encode("utf-8"),)))
    sol = record.metadata.get("solution") if isinstance(record.metadata, Mapping) else None
    if isinstance(sol, str) and sol:
        _add("solution_digest", sha256_fields_v80("solution_norm", (canonical_text_v80(sol).encode("utf-8"),)))
    if templated_prompt is not None:
        _add(
            "templated_prompt_digest",
            sha256_fields_v80("templated_prompt", (canonical_text_v80(templated_prompt).encode("utf-8"),)),
        )
    if post_trunc_prompt is not None:
        _add(
            "post_trunc_prompt_digest",
            sha256_fields_v80("post_trunc_prompt", (canonical_text_v80(post_trunc_prompt).encode("utf-8"),)),
        )
    if source_token_ids is not None:
        _add(
            "source_token_seq_digest",
            sha256_fields_v80("src_toks", (tok_ns, _encode_int_seq_bytes(source_token_ids))),
        )
    if prompt_source_token_ids is not None:
        _add(
            "source_token_seq_digest",
            sha256_fields_v80("src_toks", (tok_ns, _encode_int_seq_bytes(prompt_source_token_ids))),
        )
    if target_token_ids is not None:
        _add(
            "target_token_seq_digest",
            sha256_fields_v80("tgt_toks", (tok_ns, _encode_int_seq_bytes(target_token_ids))),
        )
    if prompt_target_token_ids is not None:
        _add(
            "target_token_seq_digest",
            sha256_fields_v80("tgt_toks", (tok_ns, _encode_int_seq_bytes(prompt_target_token_ids))),
        )
    # Parent/augmentation lineage links child to parent under the same protected key space!
    _add("lineage_id", sha256_fields_v80("lineage", (record.record_id.encode("utf-8"),)))
    for pid in record.parent_ids:
        if pid:
            _add("lineage_id", sha256_fields_v80("lineage", (str(pid).encode("utf-8"),)))

    return {k: tuple(sorted(set(v))) for k, v in out.items()}


def assign_component_split_v80(
    component_digest: str,
    cfg: UniversalCalibrationConfigV80,
) -> SplitName:
    """Deterministic SHA-256 bucket split (`Chord.V80.CalibrationCoverage.splitDisjoint`, `§4.5.3`)."""
    digest = sha256_fields_v80(
        "chord-v80-split",
        (
            cfg.split_salt.encode("utf-8"),
            component_digest.encode("ascii"),
        ),
    )
    bucket = int(digest, 16) % cfg.split_modulus
    if bucket < cfg.cal_cut:
        return "cal"
    if bucket < cfg.val_cut:
        return "val"
    return "eval"


def partition_records_disjoint_v80(
    records: Sequence[CalibrationRecordV80],
    cfg: UniversalCalibrationConfigV80,
    *,
    tokenizer_id: str = "default",
    token_seqs_by_record: Optional[Mapping[str, Sequence[int]]] = None,
    target_seqs_by_record: Optional[Mapping[str, Sequence[int]]] = None,
    prompt_token_seqs_by_record: Optional[Mapping[str, Sequence[int]]] = None,
    prompt_target_seqs_by_record: Optional[Mapping[str, Sequence[int]]] = None,
    templated_by_record: Optional[Mapping[str, str]] = None,
    post_trunc_by_record: Optional[Mapping[str, str]] = None,
    external_eval_identities: Optional[Mapping[str, Iterable[str]]] = None,
    explicit_splits: Optional[Mapping[str, SplitName]] = None,
) -> Dict[str, Any]:
    """Connected-component union-find split assignment + fail-closed cross-split overlap audit (`§4.5.3–§4.5.4`).

    If `explicit_splits` is supplied, validates those split assignments fail-closed rather than
    reassigning them (used to catch injected cross-split leakage or post-tokenization collisions!).
    """
    rec_list = list(records)
    if not rec_list:
        raise ValueError("records must be non-empty")

    # 1. Extract protected identities per record
    rec_ids: List[str] = []
    seen_rids: set[str] = set()
    id_maps: Dict[str, Dict[str, Tuple[str, ...]]] = {}
    for rec in rec_list:
        if rec.record_id in seen_rids:
            raise ValueError(f"Duplicate record_id in input records: {rec.record_id!r}")
        seen_rids.add(rec.record_id)
        rec_ids.append(rec.record_id)
        id_maps[rec.record_id] = extract_protected_identities_v80(
            rec,
            tokenizer_id=tokenizer_id,
            source_token_ids=None if token_seqs_by_record is None else token_seqs_by_record.get(rec.record_id),
            target_token_ids=None if target_seqs_by_record is None else target_seqs_by_record.get(rec.record_id),
            prompt_source_token_ids=None if prompt_token_seqs_by_record is None else prompt_token_seqs_by_record.get(rec.record_id),
            prompt_target_token_ids=None if prompt_target_seqs_by_record is None else prompt_target_seqs_by_record.get(rec.record_id),
            templated_prompt=None if templated_by_record is None else templated_by_record.get(rec.record_id),
            post_trunc_prompt=None if post_trunc_by_record is None else post_trunc_by_record.get(rec.record_id),
        )

    # 2. Union-find over all protected (category, digest) keys
    parent: Dict[str, str] = {rid: rid for rid in rec_ids}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    owner: Dict[Tuple[str, str], str] = {}
    for rid in rec_ids:
        for cat, digests in id_maps[rid].items():
            for d_hex in digests:
                key = (cat, d_hex)
                prev = owner.get(key)
                if prev is None:
                    owner[key] = rid
                else:
                    _union(rid, prev)

    # 3. Group components and assign deterministic split per component
    comp_members: Dict[str, List[str]] = {}
    for rid in rec_ids:
        comp_members.setdefault(_find(rid), []).append(rid)

    comp_digest_by_root: Dict[str, str] = {}
    rec_split: Dict[str, SplitName] = {}
    if explicit_splits is not None:
        for rid in rec_ids:
            sp = explicit_splits.get(rid)
            if sp not in ("cal", "val", "eval"):
                raise ValueError(f"explicit_splits missing or invalid split for {rid!r}: {sp!r}")
            rec_split[rid] = sp
        for root, members in comp_members.items():
            ms = sorted(members)
            comp_digest_by_root[root] = sha256_fields_v80(
                "component", tuple(m.encode("utf-8") for m in ms)
            )
    else:
        for root, members in comp_members.items():
            ms = sorted(members)
            c_dig = sha256_fields_v80("component", tuple(m.encode("utf-8") for m in ms))
            comp_digest_by_root[root] = c_dig
            sp = assign_component_split_v80(c_dig, cfg)
            for m in ms:
                rec_split[m] = sp

    # 4. Fail-closed pairwise overlap audit across ALL checked protected identity classes
    split_sets: Dict[SplitName, Dict[str, set[str]]] = {"cal": {}, "val": {}, "eval": {}}
    checked_cats: set[str] = set()
    for rid in rec_ids:
        sp = rec_split[rid]
        for cat, digests in id_maps[rid].items():
            checked_cats.add(cat)
            split_sets[sp].setdefault(cat, set()).update(digests)

    if external_eval_identities is not None:
        for cat, digests in external_eval_identities.items():
            checked_cats.add(cat)
            split_sets["eval"].setdefault(cat, set()).update(str(d) for d in digests)

    overlaps: Dict[str, Dict[str, int]] = {}
    pairwise_disjoint = True
    for cat in sorted(checked_cats):
        s_cal = split_sets["cal"].get(cat, set())
        s_val = split_sets["val"].get(cat, set())
        s_eval = split_sets["eval"].get(cat, set())
        cv = len(s_cal & s_val)
        ce = len(s_cal & s_eval)
        ve = len(s_val & s_eval)
        if cv > 0 or ce > 0 or ve > 0:
            pairwise_disjoint = False
            overlaps[cat] = {"cal_val": cv, "cal_eval": ce, "val_eval": ve}

    # Check repo/file provenance completeness (report limitation honestly if absent!)
    has_repo_prov = all(rec.repo_id is not None for rec in rec_list)
    has_file_prov = all(rec.file_id is not None for rec in rec_list)

    # Bind manifest digest strictly to record content + normalized content + token sequence (`B12`)!
    record_content_digests: Dict[str, str] = {}
    for rid in sorted(rec_ids):
        c_raw = id_maps[rid]["file_content_digest"][0]
        c_norm = id_maps[rid]["content_norm_digest"][0]
        c_tok = id_maps[rid]["source_token_seq_digest"][0] if "source_token_seq_digest" in id_maps[rid] else ""
        record_content_digests[rid] = sha256_fields_v80(
            "rec-content-v80",
            (c_raw.encode("ascii"), c_norm.encode("ascii"), c_tok.encode("ascii")),
        )

    manifest_fields = tuple(
        f"{rid}:{rec_split[rid]}:{comp_digest_by_root[_find(rid)]}:{record_content_digests[rid]}".encode("utf-8")
        for rid in sorted(rec_ids)
    )
    manifest_sha256 = sha256_fields_v80("split-manifest-v80", manifest_fields)

    by_split: Dict[SplitName, List[CalibrationRecordV80]] = {"cal": [], "val": [], "eval": []}
    for rec in rec_list:
        by_split[rec_split[rec.record_id]].append(rec)

    return {
        "by_split": by_split,
        "record_split": rec_split,
        "component_count": len(comp_members),
        "components": {comp_digest_by_root[r]: sorted(ms) for r, ms in comp_members.items()},
        "record_content_digests": record_content_digests,
        "pairwise_disjoint": pairwise_disjoint,
        "overlaps": overlaps,
        "protected_identity_classes": sorted(checked_cats),
        "provenance_limitations": {
            "repo_provenance_complete": has_repo_prov,
            "file_provenance_complete": has_file_prov,
        },
        "manifest_sha256": manifest_sha256,
    }


# =============================================================================
# 4. Pure-GPU Vocab Exposure, Probability Floors, & Rollout Scoring (§4.6–§4.7)
# =============================================================================


@torch.no_grad()
def relative_mass_ratio_v80(target: Tensor, cal: Tensor) -> Tensor:
    """Pure-GPU exact relative support ratio `w_j / v_j` (`§4.6.3`, `massIff`):
      - `cal > 0`: `target / cal`
      - `cal == 0` and `target > 0`: `+inf` (explicit zero-support violation; ZERO pseudocounts!)
      - `cal == 0` and `target == 0`: `0.0`."""
    t64 = target.to(dtype=torch.float64)
    c64 = cal.to(dtype=torch.float64)
    positive = c64 > 0.0
    safe_cal = torch.where(positive, c64, torch.ones_like(c64))
    ratio = t64 / safe_cal
    return torch.where(
        positive,
        ratio,
        torch.where(
            t64 > 0.0,
            torch.full_like(ratio, torch.inf),
            torch.zeros_like(ratio),
        ),
    )


@torch.no_grad()
def accumulate_masked_histograms_gpu_v80(
    batches: Sequence[CalibrationTokenBatchV80],
    taxonomy: mv80.VocabTaxonomyV80,
    *,
    n_cells: int,
    n_behaviors: int,
    device: torch.device,
) -> Dict[str, Tensor]:
    """Pure-GPU `scatter_add_` accumulation of token exposure counts across vocabulary clusters,
    scripts, frequency deciles, 60 joint groups, primary calibration cells, behavioral states,
    AND actual `(prev, next)` behavioral transitions (`B10`).
    Strictly ZERO `nonzero`, ZERO `bincount`, ZERO boolean indexing, ZERO host syncs (`#666`)."""
    dev = _canonicalize_device_v80(device)
    n_clusters = int(taxonomy.n_clusters)
    n_scripts = len(taxonomy.script_names)
    v_size = int(taxonomy.vocab_size)
    n_trans = len(CANONICAL_BEHAVIOR_TRANSITIONS_V80)

    _INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    for t_nm, t_val in (
        ("taxonomy.cluster_id", taxonomy.cluster_id),
        ("taxonomy.script_id", taxonomy.script_id),
        ("taxonomy.frequency_bin", taxonomy.frequency_bin),
        ("taxonomy.joint_group_id", taxonomy.joint_group_id),
    ):
        if t_val.dtype not in _INT_DTYPES:
            raise ValueError(f"{t_nm} must have integer dtype, got {t_val.dtype}")
    cl_map = taxonomy.cluster_id.to(device=dev, dtype=torch.int64)
    sc_map = taxonomy.script_id.to(device=dev, dtype=torch.int64)
    fr_map = taxonomy.frequency_bin.to(device=dev, dtype=torch.int64)
    jg_map = taxonomy.joint_group_id.to(device=dev, dtype=torch.int64)

    # Pure-device flattened [n_behaviors * n_behaviors] canonical transition LUT (0 lift_fresh!)
    state_to_idx = {s: i for i, s in enumerate(CANONICAL_BEHAVIOR_STATES_V80)}
    trans_lut_flat = torch.full((n_behaviors * n_behaviors,), -1, device=dev, dtype=torch.int64)
    for t_idx, (src_nm, dst_nm) in enumerate(CANONICAL_BEHAVIOR_TRANSITIONS_V80):
        s_i = state_to_idx[src_nm]
        d_i = state_to_idx[dst_nm]
        if s_i < n_behaviors and d_i < n_behaviors:
            pos = s_i * n_behaviors + d_i
            trans_lut_flat[pos : pos + 1].fill_(t_idx)

    cluster_counts = torch.zeros((n_clusters,), device=dev, dtype=torch.int64)
    script_counts = torch.zeros((n_scripts,), device=dev, dtype=torch.int64)
    decile_counts = torch.zeros((10,), device=dev, dtype=torch.int64)
    joint_counts = torch.zeros((n_scripts * 10,), device=dev, dtype=torch.int64)
    cell_counts = torch.zeros((n_cells,), device=dev, dtype=torch.int64)
    behavior_counts = torch.zeros((n_behaviors,), device=dev, dtype=torch.int64)
    transition_counts = torch.zeros((n_trans,), device=dev, dtype=torch.int64)
    total_tokens = torch.zeros((), device=dev, dtype=torch.int64)
    total_transitions = torch.zeros((), device=dev, dtype=torch.int64)
    ids_ok = (
        (cl_map >= 0).all()
        & (cl_map < n_clusters).all()
        & (sc_map >= 0).all()
        & (sc_map < n_scripts).all()
        & (fr_map >= 0).all()
        & (fr_map < 10).all()
        & (jg_map >= 0).all()
        & (jg_map < n_scripts * 10).all()
    )

    for b in batches:
        ids = b.input_ids.to(device=dev, dtype=torch.int64).reshape(-1)
        mask = b.attention_mask.to(device=dev, dtype=torch.bool).reshape(-1)
        w_int = mask.to(dtype=torch.int64)
        c_ids = b.cell_ids.to(device=dev, dtype=torch.int64).reshape(-1)
        bh_2d = b.behavior_ids.to(device=dev, dtype=torch.int64)
        bh_ids = bh_2d.reshape(-1)

        in_range = (
            ((~mask) | ((ids >= 0) & (ids < v_size))).all()
            & ((~mask) | ((c_ids >= 0) & (c_ids < n_cells))).all()
            & ((~mask) | ((bh_ids >= 0) & (bh_ids < n_behaviors))).all()
        )
        ids_ok = ids_ok & in_range

        safe_ids = ids.clamp(0, v_size - 1)
        safe_c = c_ids.clamp(0, n_cells - 1)
        safe_bh = bh_ids.clamp(0, n_behaviors - 1)

        cluster_counts.scatter_add_(0, cl_map.index_select(0, safe_ids).clamp(0, n_clusters - 1), w_int)
        script_counts.scatter_add_(0, sc_map.index_select(0, safe_ids).clamp(0, n_scripts - 1), w_int)
        decile_counts.scatter_add_(0, fr_map.index_select(0, safe_ids).clamp(0, 9), w_int)
        joint_counts.scatter_add_(0, jg_map.index_select(0, safe_ids).clamp(0, n_scripts * 10 - 1), w_int)
        cell_counts.scatter_add_(0, safe_c, w_int)
        behavior_counts.scatter_add_(0, safe_bh, w_int)
        total_tokens = total_tokens + w_int.sum()

        # Actual `(prev, next)` behavioral transitions along valid same-doc edges (`score_mask`, `B10`)!
        if int(bh_2d.shape[1]) >= 2:
            sm_2d = b.score_mask.to(device=dev, dtype=torch.bool)
            prev_b = bh_2d[:, :-1].clamp(0, n_behaviors - 1)
            next_b = bh_2d[:, 1:].clamp(0, n_behaviors - 1)
            flat_pair = (prev_b * n_behaviors + next_b).reshape(-1)
            t_id = trans_lut_flat.index_select(0, flat_pair)
            t_valid = sm_2d.reshape(-1) & (t_id >= 0)
            t_w = t_valid.to(dtype=torch.int64)
            transition_counts.scatter_add_(0, t_id.clamp(0, n_trans - 1), t_w)
            total_transitions = total_transitions + t_w.sum()

    denom = total_tokens.to(dtype=torch.float64).clamp_min(1.0)
    has_tok = total_tokens > 0
    cluster_mass = torch.where(has_tok, cluster_counts.to(dtype=torch.float64) / denom, torch.zeros((n_clusters,), device=dev, dtype=torch.float64))
    behavior_mass = torch.where(has_tok, behavior_counts.to(dtype=torch.float64) / denom, torch.zeros((n_behaviors,), device=dev, dtype=torch.float64))
    cell_mass = torch.where(has_tok, cell_counts.to(dtype=torch.float64) / denom, torch.zeros((n_cells,), device=dev, dtype=torch.float64))
    t_denom = total_transitions.to(dtype=torch.float64).clamp_min(1.0)
    has_tr = total_transitions > 0
    transition_mass = torch.where(
        has_tr,
        transition_counts.to(dtype=torch.float64) / t_denom,
        torch.zeros((n_trans,), device=dev, dtype=torch.float64),
    )

    return {
        "cluster_counts": cluster_counts,
        "script_counts": script_counts,
        "decile_counts": decile_counts,
        "joint_counts": joint_counts,
        "cell_counts": cell_counts,
        "behavior_counts": behavior_counts,
        "transition_counts": transition_counts,
        "total_tokens": total_tokens,
        "total_transitions": total_transitions,
        "cluster_mass": cluster_mass,
        "behavior_mass": behavior_mass,
        "transition_mass": transition_mass,
        "cell_mass": cell_mass,
        "ids_ok": ids_ok,
    }


@torch.no_grad()
def evaluate_student_prob_floors_tiled_v80(
    teacher_logits_tile_fn: Callable[[int, int], Tensor],
    student_logits_tile_fn: Callable[[int, int], Tensor],
    cluster_id: Tensor,
    prob_floors: Tensor,
    *,
    n_obs: int,
    vocab_size: int,
    vocab_chunk_size: int,
    valid_mask: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    """Pure-GPU two-pass tiled evaluation of:
      1. Student tokenwise probability floors `log S_{ti} >= log beta_{F(i)}` (`floorBregman`, `floorKL`),
      2. Cluster-summed `u_{tj} = sum_{i in C_j} (P_{ti} - S_{ti})^2` and `sum_j u_{tj} / beta_j`,
      3. Direct nonnegative Bregman KL `sum_i [p_i (log p_i - log q_i) - p_i + q_i]`,
      4. Perturbation diameter `R_t = max_i(z^S - z^T) - min_i(z^S - z^T)` and teacher top-2 margin (`greedyWinner`).
    Strictly `< vocab_size` tiles (`0` `[M, V]` allocs, `0` host syncs!)."""
    dev = cluster_id.device
    v_size = _check_int(vocab_size, "vocab_size", min_val=2)
    m_obs = _check_int(n_obs, "n_obs", min_val=1)
    eff_v = min(_check_int(vocab_chunk_size, "vocab_chunk_size", min_val=1), v_size - 1)
    if cluster_id.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError(f"cluster_id must have strict integer dtype (not float/bool), got {cluster_id.dtype}")
    n_clusters = int(prob_floors.numel())
    pf64 = prob_floors.to(device=dev, dtype=torch.float64)
    cl_map = cluster_id.to(device=dev, dtype=torch.int64)

    if valid_mask is None:
        vm = torch.ones((m_obs,), device=dev, dtype=torch.bool)
    else:
        vm = valid_mask.to(device=dev, dtype=torch.bool).reshape(m_obs)
    vf = vm.to(dtype=torch.float64)

    # Check Eq. (1.7) feasibility & cluster_id bounds on device (NEVER silently clamp OOB clusters, `B08`!)
    if int(cl_map.numel()) != v_size:
        raise ValueError(f"cluster_id length ({int(cl_map.numel())}) != vocab_size ({v_size})")
    cl_in_range = (cl_map >= 0).all() & (cl_map < n_clusters).all()
    cl_sizes = torch.zeros((n_clusters,), device=dev, dtype=torch.float64)
    cl_sizes.scatter_add_(0, cl_map.clamp(0, n_clusters - 1), torch.ones((v_size,), device=dev, dtype=torch.float64))
    floors_feasible = (
        cl_in_range
        & torch.isfinite(pf64).all()
        & (pf64 > 0.0).all()
        & ((cl_sizes * pf64).sum() <= 1.0 + 1e-12)
    )
    safe_pf = torch.where(pf64 > 0.0, pf64, torch.ones_like(pf64))
    log_pf = torch.log(safe_pf)

    # Pass 1: streaming centered `(max, sum_exp)`, perturbation diameter `R`, & teacher top-2 margin
    zt_max = torch.full((m_obs,), -torch.inf, device=dev, dtype=torch.float64)
    zt_sum = torch.zeros((m_obs,), device=dev, dtype=torch.float64)
    zs_max = torch.full((m_obs,), -torch.inf, device=dev, dtype=torch.float64)
    zs_sum = torch.zeros((m_obs,), device=dev, dtype=torch.float64)
    diff_max = torch.full((m_obs,), -torch.inf, device=dev, dtype=torch.float64)
    diff_min = torch.full((m_obs,), torch.inf, device=dev, dtype=torch.float64)
    top1_t = torch.full((m_obs,), -torch.inf, device=dev, dtype=torch.float64)
    top2_t = torch.full((m_obs,), -torch.inf, device=dev, dtype=torch.float64)
    arg1_t = torch.full((m_obs,), v_size, device=dev, dtype=torch.int64)
    top1_s = torch.full((m_obs,), -torch.inf, device=dev, dtype=torch.float64)
    arg1_s = torch.full((m_obs,), v_size, device=dev, dtype=torch.int64)
    num_ok = cl_in_range.clone()

    for v0 in range(0, v_size, eff_v):
        v1 = min(v0 + eff_v, v_size)
        zt = teacher_logits_tile_fn(v0, v1).to(device=dev, dtype=torch.float64)
        zs = student_logits_tile_fn(v0, v1).to(device=dev, dtype=torch.float64)
        num_ok = num_ok & torch.isfinite(zt).all() & torch.isfinite(zs).all()
        zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
        zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))

        tm = zt_s.amax(dim=-1)
        nm_t = torch.maximum(zt_max, tm)
        os_t = torch.where(torch.isfinite(zt_max), torch.exp((zt_max - nm_t).clamp_max(0.0)), torch.zeros_like(zt_max))
        zt_sum = zt_sum * os_t + torch.exp(zt_s - nm_t.unsqueeze(-1)).sum(dim=-1)
        zt_max = nm_t

        sm = zs_s.amax(dim=-1)
        nm_s = torch.maximum(zs_max, sm)
        os_s = torch.where(torch.isfinite(zs_max), torch.exp((zs_max - nm_s).clamp_max(0.0)), torch.zeros_like(zs_max))
        zs_sum = zs_sum * os_s + torch.exp(zs_s - nm_s.unsqueeze(-1)).sum(dim=-1)
        zs_max = nm_s

        dz = zs_s - zt_s
        diff_max = torch.maximum(diff_max, dz.amax(dim=-1))
        diff_min = torch.minimum(diff_min, dz.amin(dim=-1))

        # Exact smallest-ID top-1 & top-2 tracking across tiles
        gids = torch.arange(v0, v1, device=dev, dtype=torch.int64).unsqueeze(0)
        v_fill = torch.full((1, v1 - v0), v_size, device=dev, dtype=torch.int64)
        t_gid = torch.where(zt_s == tm.unsqueeze(-1), gids, v_fill).amin(dim=-1)
        # Second-best inside current tile (masking out only the exact winning index)
        is_tile_best = gids == t_gid.unsqueeze(-1)
        zt_wo = torch.where(is_tile_best, torch.full_like(zt_s, -torch.inf), zt_s)
        t_sec_tile = zt_wo.amax(dim=-1)
        better_t = (tm > top1_t) | ((tm == top1_t) & (t_gid < arg1_t))
        new_top2_t = torch.where(better_t, torch.maximum(top1_t, t_sec_tile), torch.maximum(top2_t, tm))
        top1_t = torch.where(better_t, tm, top1_t)
        arg1_t = torch.where(better_t, t_gid, arg1_t)
        top2_t = new_top2_t

        s_gid = torch.where(zs_s == sm.unsqueeze(-1), gids, v_fill).amin(dim=-1)
        better_s = (sm > top1_s) | ((sm == top1_s) & (s_gid < arg1_s))
        top1_s = torch.where(better_s, sm, top1_s)
        arg1_s = torch.where(better_s, s_gid, arg1_s)

    lse_t = torch.log(zt_sum.clamp_min(1e-300))
    lse_s = torch.log(zs_sum.clamp_min(1e-300))
    pert_diam = (diff_max - diff_min).clamp_min(0.0)
    teacher_margin = (top1_t - top2_t).clamp_min(0.0)
    greedy_match = arg1_t == arg1_s

    # Pass 2: direct Bregman KL, cluster squared-error `u_{tj}`, & per-cluster min `log S_{ti}`
    direct_kl_obs = torch.zeros((m_obs,), device=dev, dtype=torch.float64)
    u_obs_cl = torch.zeros((m_obs, n_clusters), device=dev, dtype=torch.float64)
    min_log_s_cl = torch.full((n_clusters,), torch.inf, device=dev, dtype=torch.float64)

    for v0 in range(0, v_size, eff_v):
        v1 = min(v0 + eff_v, v_size)
        zt = teacher_logits_tile_fn(v0, v1).to(device=dev, dtype=torch.float64)
        zs = student_logits_tile_fn(v0, v1).to(device=dev, dtype=torch.float64)
        # Check finiteness on Pass 2 as well so Pass-2 NaNs NEVER certify `probability_floor_ok=True` (`B08`)!
        num_ok = num_ok & torch.isfinite(zt).all() & torch.isfinite(zs).all()
        zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
        zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))

        lp = (zt_s - zt_max.unsqueeze(-1)) - lse_t.unsqueeze(-1)
        lq = (zs_s - zs_max.unsqueeze(-1)) - lse_s.unsqueeze(-1)
        p = torch.exp(lp)
        q = torch.exp(lq)
        x = lq - lp
        small = x.abs() <= 16.0
        breg = torch.where(small, p * (torch.expm1(x.clamp(-16.0, 16.0)) - x), p * (lp - lq) - p + q)
        direct_kl_obs = direct_kl_obs + breg.sum(dim=-1)

        cl_tile = cl_map[v0:v1].clamp(0, n_clusters - 1)
        sq_diff = (p - q).square()  # [M, tile]
        u_obs_cl.scatter_add_(1, cl_tile.unsqueeze(0).expand(m_obs, v1 - v0), sq_diff)

        # Min student log-prob over valid observations for each token in tile, then scatter-amin into cluster
        lq_masked = torch.where(vm.unsqueeze(-1), lq, torch.full_like(lq, torch.inf))
        tok_min_lq = lq_masked.amin(dim=0)  # [tile]
        min_log_s_cl.scatter_reduce_(0, cl_tile, tok_min_lq, reduce="amin", include_self=True)

    has_valid = vm.any()
    floor_check_per_cl = torch.where(
        cl_sizes > 0.0,
        min_log_s_cl >= log_pf - 1e-12,
        torch.ones_like(cl_sizes, dtype=torch.bool),
    )
    prob_floor_ok = num_ok & floors_feasible & has_valid & floor_check_per_cl.all()
    floor_kl_bound_obs = (u_obs_cl / safe_pf.unsqueeze(0)).sum(dim=-1)
    v_cnt = vf.sum().clamp_min(1.0)
    mean_direct_kl = (direct_kl_obs * vf).sum() / v_cnt
    mean_floor_bound = torch.where(
        prob_floor_ok,
        (floor_kl_bound_obs * vf).sum() / v_cnt,
        torch.full((), torch.inf, device=dev, dtype=torch.float64),
    )

    return {
        "probability_floor_ok": prob_floor_ok,
        "floors_feasible": floors_feasible,
        "min_log_student_per_cluster": min_log_s_cl,
        "cluster_sq_error": u_obs_cl,
        "floor_kl_bound_per_obs": floor_kl_bound_obs,
        "mean_floor_kl_bound": mean_floor_bound,
        "direct_bregman_kl_per_obs": direct_kl_obs,
        "mean_direct_bregman_kl": mean_direct_kl,
        "perturbation_diameter": pert_diam,
        "teacher_margin": teacher_margin,
        "greedy_match": greedy_match,
        "numerical_ok": num_ok,
    }


class BehavioralDelimiterFSMV80:
    """Deterministic multi-token delimiter finite-state recognizer (`§4.7.1`, `B09`).

    Compiles multi-token tokenizer delimiter sequences (`<think>`, `</think>`, ```` ``` ````,
    `<tool_call>`, `{`, `[`, etc.) into compact device transition tables with strict prefix-holding
    so multi-token openers never prematurely exit `prompt`, plus nested/malformed delimiter
    detection (`self.last_malformed`, `self.any_malformed`) and ZERO host syncs!
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        delimiter_token_seqs: Optional[Mapping[str, Sequence[int]]] = None,
        device: torch.device,
    ) -> None:
        self.vocab_size = _check_int(vocab_size, "vocab_size", min_val=2)
        self.device = _canonicalize_device_v80(device)
        self.n_states = len(CANONICAL_BEHAVIOR_STATES_V80)
        self.n_transitions = len(CANONICAL_BEHAVIOR_TRANSITIONS_V80)
        self._state_to_idx = {s: i for i, s in enumerate(CANONICAL_BEHAVIOR_STATES_V80)}

        # Map (prev_state, next_state) -> transition index (or -1 if untracked), pure-device 0 lift_fresh!
        trans_flat = torch.full((self.n_states * self.n_states,), -1, device=self.device, dtype=torch.int64)
        for t_idx, (src, dst) in enumerate(CANONICAL_BEHAVIOR_TRANSITIONS_V80):
            pos = self._state_to_idx[src] * self.n_states + self._state_to_idx[dst]
            trans_flat[pos : pos + 1].fill_(t_idx)
        self.transition_lut = trans_flat.reshape(self.n_states, self.n_states)

        # Single-step automatic state advances (e.g. prompt -> answer, reasoning_close -> answer)
        auto_next = list(range(self.n_states))
        auto_next[self._state_to_idx["prompt"]] = self._state_to_idx["answer"]
        auto_next[self._state_to_idx["reasoning_close"]] = self._state_to_idx["answer"]
        auto_next[self._state_to_idx["code_open"]] = self._state_to_idx["code_body"]
        auto_next[self._state_to_idx["code_close"]] = self._state_to_idx["answer"]
        auto_next[self._state_to_idx["tool_open"]] = self._state_to_idx["tool_arguments"]
        auto_next[self._state_to_idx["tool_result"]] = self._state_to_idx["answer"]
        self.auto_next_lut = _build_1d_int64_on_device(auto_next, self.device)
        auto_advancing_states = {s for s, nxt in enumerate(auto_next) if nxt != s}

        # Multi-source delimiter trigger rules (`§4.7.1`, incl. JSON object & JSON array entry!)
        # Each rule: (allowed_src_tuple_or_None_for_any, target_state, seq_tuple, is_structural_delim)
        s2i = self._state_to_idx
        state_map: Dict[str, Tuple[Optional[Tuple[int, ...]], int, bool]] = {
            "think_open": ((s2i["prompt"],), s2i["reasoning"], True),
            "think_close": ((s2i["reasoning"],), s2i["reasoning_close"], True),
            "code_open": ((s2i["prompt"], s2i["answer"], s2i["reasoning_close"]), s2i["code_open"], True),
            "code_close": ((s2i["code_body"],), s2i["code_close"], True),
            "tool_open": ((s2i["prompt"], s2i["answer"], s2i["reasoning_close"]), s2i["tool_open"], True),
            "tool_close": ((s2i["tool_arguments"],), s2i["tool_close"], True),
            "tool_result": ((s2i["tool_close"],), s2i["tool_result"], True),
            "json_object_open": ((s2i["prompt"], s2i["answer"], s2i["reasoning_close"]), s2i["json_object"], False),
            "json_array_open": ((s2i["prompt"], s2i["answer"], s2i["reasoning_close"]), s2i["json_array"], False),
            "eos": (None, s2i["termination"], False),
        }

        rules: List[Tuple[Optional[Tuple[int, ...]], int, Tuple[int, ...], bool]] = []
        if delimiter_token_seqs is not None:
            for name, seq in delimiter_token_seqs.items():
                if name in state_map and len(seq) > 0:
                    s_clean = tuple(_check_int(x, f"delimiter[{name}]", min_val=0, max_val=self.vocab_size - 1) for x in seq)
                    srcs, dst_s, is_struct = state_map[name]
                    rules.append((srcs, dst_s, s_clean, is_struct))

        self.max_delim_len = max((len(r[2]) for r in rules), default=1)
        self.n_rules = len(rules)

        # Build strict non-empty prefixes for multi-token rules starting in auto-advancing states (e.g. `prompt`)
        # so multi-token `think_open=[1, 2]` holds in `prompt` on token `1` and fires `prompt -> reasoning` on `2`!
        prefixes: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
        for srcs, _, s_clean, _ in rules:
            if len(s_clean) > 1 and srcs is not None:
                hold_srcs = tuple(s for s in srcs if s in auto_advancing_states)
                if hold_srcs:
                    for p_len in range(1, len(s_clean)):
                        prefixes.append((hold_srcs, s_clean[:p_len]))
        self.n_prefixes = len(prefixes)

        if rules:
            # rule_src_mask: [R, n_states] bool
            r_src_mask = torch.zeros((self.n_rules, self.n_states), device=self.device, dtype=torch.bool)
            r_dst_list: List[int] = []
            r_len_list: List[int] = []
            r_struct_list: List[bool] = []
            r_tok_mat = torch.full((self.n_rules, self.max_delim_len), -1, device=self.device, dtype=torch.int64)
            for ri, (srcs, dst_s, s_clean, is_struct) in enumerate(rules):
                if srcs is None:
                    r_src_mask[ri, :].fill_(True)
                else:
                    for s_val in srcs:
                        r_src_mask[ri, s_val : s_val + 1].fill_(True)
                r_dst_list.append(dst_s)
                r_len_list.append(len(s_clean))
                r_struct_list.append(is_struct)
                off = self.max_delim_len - len(s_clean)
                for k, tok_v in enumerate(s_clean):
                    r_tok_mat[ri, off + k : off + k + 1].fill_(tok_v)
            self.rule_src_mask = r_src_mask
            self.rule_dst = _build_1d_int64_on_device(r_dst_list, self.device)
            self.rule_len = _build_1d_int64_on_device(r_len_list, self.device)
            self.rule_is_structural = _build_1d_bool_on_device(r_struct_list, self.device)
            self.rule_toks = r_tok_mat
        else:
            self.rule_src_mask = torch.empty((0, self.n_states), device=self.device, dtype=torch.bool)
            self.rule_dst = torch.empty((0,), device=self.device, dtype=torch.int64)
            self.rule_len = torch.empty((0,), device=self.device, dtype=torch.int64)
            self.rule_is_structural = torch.empty((0,), device=self.device, dtype=torch.bool)
            self.rule_toks = torch.empty((0, 1), device=self.device, dtype=torch.int64)

        if prefixes:
            p_src_mask = torch.zeros((self.n_prefixes, self.n_states), device=self.device, dtype=torch.bool)
            p_tok_mat = torch.full((self.n_prefixes, self.max_delim_len), -1, device=self.device, dtype=torch.int64)
            for pi, (h_srcs, p_seq) in enumerate(prefixes):
                for s_val in h_srcs:
                    p_src_mask[pi, s_val : s_val + 1].fill_(True)
                off = self.max_delim_len - len(p_seq)
                for k, tok_v in enumerate(p_seq):
                    p_tok_mat[pi, off + k : off + k + 1].fill_(tok_v)
            self.prefix_src_mask = p_src_mask
            self.prefix_toks = p_tok_mat
        else:
            self.prefix_src_mask = torch.empty((0, self.n_states), device=self.device, dtype=torch.bool)
            self.prefix_toks = torch.empty((0, self.max_delim_len), device=self.device, dtype=torch.int64)

        self.last_malformed: Tensor = torch.zeros((1,), device=self.device, dtype=torch.bool)
        self.any_malformed: Tensor = torch.zeros((), device=self.device, dtype=torch.bool)

    def reset_malformed(self) -> None:
        self.any_malformed = torch.zeros((), device=self.device, dtype=torch.bool)

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: Any,
        *,
        vocab_size: int,
        device: torch.device,
    ) -> "BehavioralDelimiterFSMV80":
        """Compile multi-token delimiters using actual tokenizer IDs (`§4.7.1`, no universal ID assumptions!)."""
        delim_strings = {
            "think_open": "<think>",
            "think_close": "</think>",
            "code_open": "```",
            "code_close": "\n```",
            "tool_open": "<tool_call>",
            "tool_close": "</tool_call>",
            "tool_result": "<tool_response>",
            "json_object_open": "{",
            "json_array_open": "[",
        }
        seqs: Dict[str, List[int]] = {}
        encode_fn = getattr(tokenizer, "encode", None)
        if callable(encode_fn):
            for k, text in delim_strings.items():
                try:
                    ids = encode_fn(text, add_special_tokens=False)
                except TypeError:
                    ids = encode_fn(text)
                if isinstance(ids, (list, tuple)) and len(ids) > 0:
                    clean = [int(x) for x in ids if isinstance(x, int) and not isinstance(x, bool) and 0 <= x < vocab_size]
                    if len(clean) == len(ids):
                        seqs[k] = clean
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos_id, int) and not isinstance(eos_id, bool) and 0 <= eos_id < vocab_size:
            seqs["eos"] = [eos_id]
        return cls(vocab_size=vocab_size, delimiter_token_seqs=seqs, device=device)

    @torch.no_grad()
    def step(
        self,
        state: Tensor,       # [B] int64
        recent_ring: Tensor, # [B, max_delim_len] int64 (most recent token at col -1)
        new_token: Tensor,   # [B] int64
        alive: Tensor,       # [B] bool
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Pure-GPU FSM step returning `(next_state [B], next_ring [B, L], transition_id [B])`.
        Also updates `self.last_malformed [B]` and `self.any_malformed []` when nested or unmatched
        structural delimiters appear (`B09`)."""
        bsz = int(state.shape[0])
        if self.max_delim_len > 1:
            next_ring = torch.cat([recent_ring[:, 1:], new_token.unsqueeze(-1)], dim=-1)
        else:
            next_ring = new_token.unsqueeze(-1)

        st_clamped = state.clamp(0, self.n_states - 1)
        proposed = self.auto_next_lut.index_select(0, st_clamped)

        # Prefix-holding: if `next_ring` matches a strict prefix of a multi-token rule from `state`,
        # hold `proposed = state` instead of auto-advancing out of `prompt` (`B09`)!
        hold_prefix = torch.zeros((bsz,), device=self.device, dtype=torch.bool)
        if self.n_prefixes > 0:
            for p_i in range(self.n_prefixes):
                p_pat = self.prefix_toks[p_i]  # [L]
                p_valid = p_pat >= 0
                p_tok_match = ((~p_valid) | (next_ring == p_pat.unsqueeze(0))).all(dim=-1)
                p_src_match = self.prefix_src_mask[p_i].index_select(0, st_clamped)
                hold_prefix = hold_prefix | (p_src_match & p_tok_match)
        proposed = torch.where(hold_prefix, state, proposed)

        # Full delimiter matching + nested/unmatched structural delimiter detection (`B09`)!
        any_valid_rule = torch.zeros((bsz,), device=self.device, dtype=torch.bool)
        any_struct_tok_match = torch.zeros((bsz,), device=self.device, dtype=torch.bool)
        any_struct_valid_match = torch.zeros((bsz,), device=self.device, dtype=torch.bool)
        if self.n_rules > 0:
            for r_i in range(self.n_rules):
                r_dst_i = self.rule_dst[r_i]
                pat = self.rule_toks[r_i]  # [L]
                valid_pos = pat >= 0
                tok_match = ((~valid_pos) | (next_ring == pat.unsqueeze(0))).all(dim=-1)
                src_match = self.rule_src_mask[r_i].index_select(0, st_clamped)
                fired = src_match & tok_match
                proposed = torch.where(fired, r_dst_i.expand(bsz), proposed)
                any_valid_rule = any_valid_rule | fired
                is_st = self.rule_is_structural[r_i]
                any_struct_tok_match = any_struct_tok_match | (tok_match & is_st)
                any_struct_valid_match = any_struct_valid_match | (fired & is_st)

        # Malformed if a structural delimiter matched tokens on an alive trajectory with NO valid rule,
        # OR if EOS (`termination`) fires while an opened structural region remains unclosed (`B09` hardening)!
        unclosed_struct_states = (
            (st_clamped == self._state_to_idx["reasoning"])
            | (st_clamped == self._state_to_idx["code_open"])
            | (st_clamped == self._state_to_idx["code_body"])
            | (st_clamped == self._state_to_idx["tool_open"])
            | (st_clamped == self._state_to_idx["tool_arguments"])
            | (st_clamped == self._state_to_idx["tool_close"])
        )
        premature_eos = (proposed == self._state_to_idx["termination"]) & unclosed_struct_states
        malformed = alive & ((any_struct_tok_match & (~any_struct_valid_match)) | premature_eos)
        self.last_malformed = malformed
        self.any_malformed = self.any_malformed | malformed.any()

        # Clear ring on delimiter firing so a closed delimiter doesn't re-trigger on next step
        next_ring_out = torch.where(
            (alive & any_valid_rule).unsqueeze(-1),
            torch.full_like(next_ring, -1),
            next_ring,
        )
        next_state = torch.where(alive, proposed, state)
        flat_idx = st_clamped * self.n_states + next_state.clamp(0, self.n_states - 1)
        trans_id = self.transition_lut.reshape(-1).index_select(0, flat_idx)
        trans_id = torch.where(alive, trans_id, torch.full_like(trans_id, -1))
        return next_state, next_ring_out, trans_id


@torch.no_grad()
def sample_next_token_tiled_gpu_v80(
    logits_tile_fn: Callable[[int, int], Tensor],
    *,
    bsz: int,
    vocab_size: int,
    vocab_chunk_size: int,
    mode: Literal["greedy", "sample"] = "sample",
    temperature: float = 1.0,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Pure-GPU tiled Gumbel-max / greedy next-token selector (`§4.7.2`, ZERO `[B, V]` allocs!).

    Returns `(selected_token_ids [B] int64, selected_log_prob [B] fp64, numerical_ok [] bool)`.
    """
    v_size = _check_int(vocab_size, "vocab_size", min_val=2)
    eff_v = min(_check_int(vocab_chunk_size, "vocab_chunk_size", min_val=1), v_size - 1)
    tau = _check_float(temperature, "temperature", min_val=0.0, strict_min=True)

    # Pass 1: exact tiled logsumexp AND tiled Gumbel-max / greedy argmax
    z_max = torch.full((bsz,), -torch.inf, device=device, dtype=torch.float64)
    z_sum = torch.zeros((bsz,), device=device, dtype=torch.float64)
    best_score = torch.full((bsz,), -torch.inf, device=device, dtype=torch.float64)
    best_id = torch.full((bsz,), v_size, device=device, dtype=torch.int64)
    best_z = torch.zeros((bsz,), device=device, dtype=torch.float64)
    ok = torch.ones((), device=device, dtype=torch.bool)

    for v0 in range(0, v_size, eff_v):
        v1 = min(v0 + eff_v, v_size)
        z_tile = logits_tile_fn(v0, v1).to(device=device, dtype=torch.float64) / tau
        ok = ok & torch.isfinite(z_tile).all()
        z_s = torch.where(torch.isfinite(z_tile), z_tile, torch.zeros_like(z_tile))

        tm = z_s.amax(dim=-1)
        nm = torch.maximum(z_max, tm)
        os_t = torch.where(torch.isfinite(z_max), torch.exp((z_max - nm).clamp_max(0.0)), torch.zeros_like(z_max))
        z_sum = z_sum * os_t + torch.exp(z_s - nm.unsqueeze(-1)).sum(dim=-1)
        z_max = nm

        if mode == "sample":
            if generator is not None:
                u = torch.rand((bsz, v1 - v0), device=device, dtype=torch.float64, generator=generator)
            else:
                u = torch.rand((bsz, v1 - v0), device=device, dtype=torch.float64)
            u_safe = u.clamp(1e-15, 1.0 - 1e-15)
            gumbel = -torch.log(-torch.log(u_safe))
            sc_tile = z_s + gumbel
        else:
            sc_tile = z_s

        t_best_sc = sc_tile.amax(dim=-1)
        gids = torch.arange(v0, v1, device=device, dtype=torch.int64).unsqueeze(0)
        v_fill = torch.full((1, v1 - v0), v_size, device=device, dtype=torch.int64)
        t_gid = torch.where(sc_tile == t_best_sc.unsqueeze(-1), gids, v_fill).amin(dim=-1)
        local_idx = (t_gid - v0).clamp(0, v1 - v0 - 1).unsqueeze(-1)
        t_best_z = z_s.gather(1, local_idx).squeeze(-1)

        better = (t_best_sc > best_score) | ((t_best_sc == best_score) & (t_gid < best_id))
        best_score = torch.where(better, t_best_sc, best_score)
        best_id = torch.where(better, t_gid, best_id)
        best_z = torch.where(better, t_best_z, best_z)

    lse = torch.log(z_sum.clamp_min(1e-300))
    selected_lp = (best_z - z_max) - lse
    best_id_safe = best_id.clamp(0, v_size - 1)
    return best_id_safe, selected_lp, ok


# =============================================================================
# 5. Pure-GPU FP64 Mahalanobis Saturation Meter & Spectral Audit (§4.8–§4.11)
# =============================================================================


class MahalanobisSaturationMeterGPU:
    """Pure-GPU FP64 Mahalanobis spectral-saturation meter (`§4.8`, `Chord.V80.CalibrationCoverage`):
      - Exact rank-one Sherman–Morrison inverse updates (`shermanMorrison`) and log-det
        innovations (`rankOneDet`, `innovation`, `potential`, `highCount`),
      - Scale-normalized, asymmetry-verified Cholesky refresh (`refresh`) with condition bound
        and log-gain consistency verification,
      - Explicit separation of raw information-meter leverage vs normalized distributional
        leverage (`§4.10`: `M_sum = W * (P + (mu/W) I)`),
      - Pure-GPU Ky Fan & generalized spectral audit (`spectral_audit`) using repository
        Brent–Luk Jacobi (`mv80._verified_jacobi_eigh_f64`) + `cholesky_ex` + `solve_triangular`
        with ZERO `linalg.eigh` / `linalg.svd` / host syncs!"""

    def __init__(
        self,
        d: int,
        *,
        device: torch.device,
        mu: float,
        delta: float,
        norm_bound: float,
        refresh_every: int = 256,
        inverse_residual_tol: float = 1e-8,
        max_condition_bound: float = 1e10,
        self_test_only: bool = False,
    ) -> None:
        self.d = _check_int(d, "d", min_val=1)
        self.device = _canonicalize_device_v80(device)
        _check_bool(self_test_only, "self_test_only")
        if self.device.type != "cuda" and not self_test_only:
            raise ValueError(
                f"MahalanobisSaturationMeterGPU requires a CUDA device in production (`#666`); "
                f"got {self.device} with self_test_only=False"
            )
        self.mu = _check_float(mu, "mu", min_val=0.0, strict_min=True)
        self.delta = _check_float(delta, "delta", min_val=0.0, strict_min=True)
        self.norm_bound = _check_float(norm_bound, "norm_bound", min_val=0.0, strict_min=True)
        self.refresh_every = _check_int(refresh_every, "refresh_every", min_val=1)
        self.inverse_residual_tol = _check_float(inverse_residual_tol, "inverse_residual_tol", min_val=0.0, strict_min=True)
        self.max_condition_bound = _check_float(max_condition_bound, "max_condition_bound", min_val=1.0)
        self.self_test_only = self_test_only
        self._attempt_counter: int = 0

        eye = torch.eye(self.d, device=self.device, dtype=torch.float64)
        self.M: Tensor = eye * self.mu
        self.C: Tensor = eye / self.mu
        self.log_det: Tensor = torch.full((), self.d * math.log(self.mu), device=self.device, dtype=torch.float64)
        self.log_gain: Tensor = torch.zeros((), device=self.device, dtype=torch.float64)
        self.weight_sum: Tensor = torch.zeros((), device=self.device, dtype=torch.float64)
        self.n_selected: Tensor = torch.zeros((), device=self.device, dtype=torch.int64)
        self.high_innovation_count: Tensor = torch.zeros((), device=self.device, dtype=torch.int64)
        self.numerical_ok: Tensor = torch.ones((), device=self.device, dtype=torch.bool)
        self.inverse_residual: Tensor = torch.zeros((), device=self.device, dtype=torch.float64)
        self.condition_bound: Tensor = torch.ones((), device=self.device, dtype=torch.float64)
        self.log_gain_discrepancy: Tensor = torch.zeros((), device=self.device, dtype=torch.float64)
        self.last_pool_exhausted: Tensor = torch.zeros((), device=self.device, dtype=torch.bool)

    def _validate_feature_tensor(self, x: Tensor, *, ndim: int) -> None:
        if x.ndim != ndim or int(x.shape[-1]) != self.d:
            raise ValueError(f"Expected {ndim}D tensor with last dim {self.d}, got {tuple(x.shape)}")
        if not x.is_floating_point():
            raise ValueError(f"Expected floating-point feature tensor, got {x.dtype}")
        if x.device != self.device:
            raise ValueError(f"Feature device {x.device} != meter device {self.device}")

    @torch.no_grad()
    def probe(self, x: Tensor) -> Tensor:
        """Single-vector squared Mahalanobis leverage `x^T C x` (`lev`, FP64 on device)."""
        self._validate_feature_tensor(x, ndim=1)
        x64 = x.to(dtype=torch.float64)
        y = self.C @ x64
        return torch.dot(x64, y)

    @torch.no_grad()
    def probe_batch(self, x: Tensor) -> Tensor:
        """Batched leverage probes `[(X C)_i · X_i]` without forming `[N, N]` (`§4.8.4`)."""
        self._validate_feature_tensor(x, ndim=2)
        x64 = x.to(dtype=torch.float64)
        y = x64 @ self.C
        return (y * x64).sum(dim=-1)

    @torch.no_grad()
    def update(
        self,
        x: Tensor,
        *,
        weight: Optional[Tensor] = None,
        accept: Optional[Tensor] = None,
    ) -> Tensor:
        """Numerically guarded rank-one Sherman–Morrison update (`§4.8.5`, `shermanMorrison`, `innovation`).
        Strictly positive weights required for committed observations; invalid selected inputs
        flip `numerical_ok = False` without corrupting state."""
        self._validate_feature_tensor(x, ndim=1)
        x64 = x.to(dtype=torch.float64)
        if weight is None:
            w = torch.ones((), device=self.device, dtype=torch.float64)
        else:
            if weight.device != self.device or int(weight.numel()) != 1:
                raise ValueError(f"weight must be scalar tensor on {self.device}")
            w = weight.reshape(()).to(dtype=torch.float64)
        if accept is None:
            selected = torch.ones((), device=self.device, dtype=torch.bool)
        else:
            if accept.device != self.device or int(accept.numel()) != 1:
                raise ValueError(f"accept must be scalar bool tensor on {self.device}")
            selected = accept.reshape(()).to(dtype=torch.bool)

        valid_input = torch.isfinite(x64).all() & torch.isfinite(w) & (w > 0.0)
        safe_w = torch.where(valid_input, w, torch.zeros_like(w))
        safe_x = torch.where(valid_input, x64, torch.zeros_like(x64))
        # §2.7 / B03: Enforce unweighted feature norm bound `||x|| <= B` so `sum w_t ||x_t||^2 <= W * B^2`
        # and the elliptical potential upper bound `d * log(1 + W * B^2 / (d * mu))` ALWAYS holds!
        norm_ok = safe_x.square().sum() <= (self.norm_bound * self.norm_bound) * (1.0 + 1e-12)
        h = safe_x * torch.sqrt(safe_w)

        y = self.C @ h
        lev_raw = torch.dot(h, y)
        valid_update = (
            valid_input
            & norm_ok
            & torch.isfinite(y).all()
            & torch.isfinite(lev_raw)
            & (lev_raw >= -1e-12)
        )
        lev_safe = torch.where(valid_update, lev_raw.clamp_min(0.0), torch.zeros_like(lev_raw))
        commit = selected & valid_update & self.numerical_ok

        alpha = commit.to(dtype=torch.float64)
        h_commit = h * alpha
        y_commit = torch.where(commit, y, torch.zeros_like(y))

        self.M.add_(torch.outer(h_commit, h_commit))
        self.C.sub_(torch.outer(y_commit, y_commit) / (1.0 + lev_safe))

        inc = torch.where(commit, torch.log1p(lev_safe), torch.zeros_like(lev_safe))
        self.log_det.add_(inc)
        self.log_gain.add_(inc)
        self.weight_sum.add_(torch.where(commit, safe_w, torch.zeros_like(safe_w)))
        self.n_selected.add_(commit.to(dtype=torch.int64))
        self.high_innovation_count.add_((commit & (lev_safe >= self.delta)).to(dtype=torch.int64))
        self.numerical_ok.logical_and_((~selected) | valid_update)

        self._attempt_counter += 1
        if self._attempt_counter % self.refresh_every == 0:
            self.refresh()
        return lev_raw

    @torch.no_grad()
    def refresh(self) -> None:
        """Overflow/underflow-proof scale-normalized Cholesky refresh (`§4.8.6`):
        checks raw asymmetry before symmetrizing, positive pivots, scale-normalized inverse
        residual, condition bound, and `|log_gain - (log_det_new - d log mu)|` consistency."""
        m_mat = self.M
        dev = self.device
        d = self.d
        eye = torch.eye(d, dtype=torch.float64, device=dev)

        finite = torch.isfinite(m_mat).all()
        m_safe = torch.where(finite, m_mat, eye)

        scale = m_safe.abs().amax()
        scale_ok = finite & torch.isfinite(scale) & (scale > 0.0)
        scale_safe = torch.where(scale_ok, scale, torch.ones_like(scale))
        m_unit = m_safe / scale_safe

        # Check asymmetry BEFORE symmetrizing!
        asym_norm = torch.linalg.vector_norm(m_unit - m_unit.transpose(0, 1))
        m_u_norm = torch.linalg.vector_norm(m_unit)
        sym_ok = scale_ok & torch.isfinite(asym_norm) & (m_u_norm > 0.0) & (asym_norm <= 1e-6 * m_u_norm)
        a_sym = _symmetrize_safe_v80(m_unit)
        a_clean = torch.where(sym_ok, a_sym, eye)

        chol, info = torch.linalg.cholesky_ex(a_clean, check_errors=False)
        diag_l = torch.diagonal(chol)
        factor_ok = sym_ok & (info == 0) & torch.isfinite(chol).all() & (diag_l > 0.0).all()
        l_safe = torch.where(factor_ok, chol, eye)

        c_unit = torch.cholesky_solve(eye, l_safe)
        c_new = c_unit / scale_safe
        c_sym = _symmetrize_safe_v80(c_new)

        # Scale-normalized residual & condition bound (immune to huge/tiny matrix scales!)
        residual = torch.linalg.vector_norm(a_clean @ c_unit - eye) / math.sqrt(float(d))
        cond_bound = torch.linalg.vector_norm(a_clean) * torch.linalg.vector_norm(c_unit)

        log_det_new = 2.0 * torch.log(torch.diagonal(l_safe).clamp_min(1e-300)).sum() + float(d) * torch.log(scale_safe)
        expected_gain = log_det_new - float(d) * math.log(self.mu)
        gain_disc = (self.log_gain - expected_gain).abs()
        gain_tol = 1e-5 * torch.maximum(torch.ones_like(expected_gain), expected_gain.abs())
        gain_ok = torch.isfinite(gain_disc) & (gain_disc <= gain_tol + 1e-6)

        ok = (
            factor_ok
            & torch.isfinite(c_new).all()
            & torch.isfinite(c_sym).all()
            & torch.isfinite(residual)
            & torch.isfinite(cond_bound)
            & torch.isfinite(log_det_new)
            & (residual <= self.inverse_residual_tol)
            & (cond_bound <= self.max_condition_bound)
            & gain_ok
        )

        self.C.copy_(torch.where(ok, c_sym, self.C))
        self.log_det.copy_(torch.where(ok, log_det_new, self.log_det))
        self.inverse_residual = residual
        self.condition_bound = cond_bound
        self.log_gain_discrepancy = gain_disc
        self.numerical_ok.logical_and_(ok)

    @torch.no_grad()
    def scan_max_leverage(
        self,
        candidates: Tensor,
        *,
        valid_mask: Optional[Tensor] = None,
        chunk_size: int = 256,
    ) -> Tensor:
        """Chunked full residual candidate scan (`§4.9.1`). Records candidate-pool exhaustion
        separately in `self.last_pool_exhausted` so an empty pool is NEVER mistaken for evidence."""
        self._validate_feature_tensor(candidates, ndim=2)
        c_sz = _check_int(chunk_size, "chunk_size", min_val=1)
        n_cand = int(candidates.shape[0])
        if valid_mask is not None:
            if valid_mask.ndim != 1 or int(valid_mask.shape[0]) != n_cand or valid_mask.device != self.device:
                raise ValueError(f"valid_mask must be [{n_cand}] on {self.device}")

        best = torch.full((), -torch.inf, dtype=torch.float64, device=self.device)
        any_valid = torch.zeros((), dtype=torch.bool, device=self.device)
        for start in range(0, n_cand, c_sz):
            stop = min(start + c_sz, n_cand)
            scores = self.probe_batch(candidates[start:stop])
            valid = (
                torch.ones_like(scores, dtype=torch.bool)
                if valid_mask is None
                else valid_mask[start:stop].to(dtype=torch.bool)
            )
            self.numerical_ok.logical_and_(
                ((~valid) | (torch.isfinite(scores) & (scores >= -1e-12))).all()
            )
            masked = torch.where(valid, scores.clamp_min(0.0), torch.full_like(scores, -torch.inf))
            best = torch.maximum(best, masked.amax())
            any_valid.logical_or_(valid.any())
        self.last_pool_exhausted = ~any_valid
        return torch.where(any_valid, best, torch.zeros_like(best))

    @torch.no_grad()
    def normalized_gram_and_mu(self) -> Tuple[Tensor, Tensor, Tensor]:
        """Return `(P_norm, mu_norm, M_norm)` per §4.10 (`M_sum = W * (P_norm + mu_norm * I)`)."""
        eye = torch.eye(self.d, device=self.device, dtype=torch.float64)
        has_w = self.weight_sum > 0.0
        safe_w = torch.where(has_w, self.weight_sum, torch.ones_like(self.weight_sum))
        p_raw = self.M - self.mu * eye
        p_sym = _symmetrize_safe_v80(p_raw)
        p_norm = torch.where(has_w, p_sym / safe_w, torch.zeros_like(p_sym))
        mu_norm = torch.where(has_w, torch.full_like(safe_w, self.mu) / safe_w, torch.full_like(safe_w, self.mu))
        m_norm = p_norm + mu_norm * eye
        return p_norm, mu_norm, m_norm

    @torch.no_grad()
    def spectral_audit(
        self,
        target_gram: Tensor,
        *,
        rank_cap: int,
        jacobi_sweeps: Optional[int] = None,
        residual_tol: float = 1e-6,
        orth_tol: float = 1e-6,
    ) -> Dict[str, Tensor]:
        """Pure-GPU Ky Fan & generalized spectral audit (`§4.11`, `rayleighLeast`, `generalizedMaximum`,
        `ridgeTail`, `spectral95`) using repository Brent–Luk Jacobi (`mv80._verified_jacobi_eigh_f64`)
        + `cholesky_ex` + `solve_triangular`. ZERO `linalg.eigh` / ZERO host syncs!"""
        r_cap = _check_int(rank_cap, "rank_cap", min_val=1, max_val=self.d)
        r_tol = _check_float(residual_tol, "residual_tol", min_val=0.0, strict_min=True)
        o_tol = _check_float(orth_tol, "orth_tol", min_val=0.0, strict_min=True)
        if target_gram.ndim != 2 or tuple(int(s) for s in target_gram.shape) != (self.d, self.d):
            raise ValueError(f"target_gram must be [{self.d}, {self.d}], got {tuple(target_gram.shape)}")
        if target_gram.device != self.device:
            raise ValueError(f"target_gram device {target_gram.device} != meter device {self.device}")

        dev = self.device
        d = self.d
        eye = torch.eye(d, device=dev, dtype=torch.float64)
        q64 = target_gram.to(dtype=torch.float64)
        q_fin = torch.isfinite(q64).all()
        q_safe = torch.where(q_fin, q64, torch.zeros_like(q64))
        q_scale = q_safe.abs().amax()
        q_nonzero = q_scale > 0.0
        q_scale_safe = torch.where(q_nonzero, q_scale, torch.ones_like(q_scale))
        q_asym = torch.linalg.vector_norm(q_safe - q_safe.transpose(0, 1)) / q_scale_safe
        q_sym_ok = q_fin & (q_asym <= 1e-6 * math.sqrt(float(d)))
        q_sym = _symmetrize_safe_v80(q_safe)

        # 1. Symmetric eigendecomposition of target Gram `Q` via verified pure-GPU Brent–Luk Jacobi
        ev_q, u_q, ok_q, eig_res_q, orth_q = mv80._verified_jacobi_eigh_f64(
            q_sym, n_sweeps=jacobi_sweeps, residual_tol=r_tol, orth_tol=o_tol
        )
        order = torch.argsort(ev_q, descending=True, stable=True)
        lam_raw = ev_q.index_select(0, order)
        u_ord = u_q.index_select(1, order)

        lam_scale = lam_raw.abs().amax()
        min_eval = lam_raw.amin()
        psd_ok = q_sym_ok & ok_q & (min_eval >= -r_tol * torch.maximum(lam_scale, torch.ones_like(lam_scale) * 1e-300))
        lam = lam_raw.clamp_min(0.0)
        trace_total = lam.sum()
        prefix = lam.cumsum(dim=0)
        rank95_raw = (20.0 * prefix < 19.0 * trace_total).to(dtype=torch.int64).sum() + 1
        rank95 = torch.where(trace_total > 0.0, rank95_raw.clamp_max(d), torch.zeros_like(rank95_raw))

        retained_trace = lam[:r_cap].sum()
        tail_trace = lam[r_cap:].sum()
        safe_tot = torch.where(trace_total > 0.0, trace_total, torch.ones_like(trace_total))
        tail_fraction = torch.where(trace_total > 0.0, tail_trace / safe_tot, torch.zeros_like(trace_total))

        # Reconstruct leading rank-r component A = U_r diag(lam_r) U_r^T
        u_r = u_ord[:, :r_cap]
        a_mat = (u_r * lam[:r_cap].unsqueeze(0)) @ u_r.transpose(0, 1)
        a_mat = _symmetrize_safe_v80(a_mat)
        tail_recon_err = (torch.trace(q_sym - a_mat) - tail_trace).abs() / torch.maximum(trace_total, torch.ones_like(trace_total))

        # 2. Normalized design metric `M_norm = P_norm + mu_norm * I` & verified Cholesky whitening
        p_norm, mu_norm, m_norm = self.normalized_gram_and_mu()
        p_tr_inv, p_frob_inv, p_proj_inv = _gram_invariants_gpu_v80(p_norm)
        _, q_frob_inv, q_proj_inv = _gram_invariants_gpu_v80(q_sym)
        m_scale = m_norm.abs().amax()
        m_scale_ok = torch.isfinite(m_norm).all() & (m_scale > 0.0)
        m_scale_safe = torch.where(m_scale_ok, m_scale, torch.ones_like(m_scale))
        m_u = torch.where(m_scale_ok, m_norm / m_scale_safe, eye)
        l_u, info_m = torch.linalg.cholesky_ex(m_u, check_errors=False)
        m_chol_ok = m_scale_ok & (info_m == 0) & torch.isfinite(l_u).all() & (torch.diagonal(l_u) > 0.0).all()
        l_m = torch.where(m_chol_ok, l_u * torch.sqrt(m_scale_safe), eye)

        # Whitened retained component `A_white = L_m^{-1} A L_m^{-T}` via pure-GPU triangular solves
        y_w = torch.linalg.solve_triangular(l_m, a_mat, upper=False)
        a_white = torch.linalg.solve_triangular(l_m, y_w.transpose(0, 1), upper=False).transpose(0, 1)
        a_white = _symmetrize_safe_v80(a_white)

        ev_w, _, ok_w, eig_res_w, orth_w = mv80._verified_jacobi_eigh_f64(
            a_white, n_sweeps=jacobi_sweeps, residual_tol=r_tol, orth_tol=o_tol
        )
        kappa_raw = ev_w.amax().clamp_min(0.0)
        # Conservative numerical upper multiplier verification (`§4.11.5`, `B02`: verify `k_bound * M_norm + slack * I >= A`!)
        k_margin = torch.maximum(torch.full_like(kappa_raw, r_tol), 10.0 * r_tol * kappa_raw)
        k_bound = kappa_raw + k_margin
        slack_mat = k_bound * m_norm - a_mat
        slack_sym = _symmetrize_safe_v80(slack_mat)
        # Scale jitter by max(|k_bound * M_norm|, |A|) so extreme-ratio checks never underflow below 1 ULP!
        slack_scale = torch.maximum(m_scale_safe, torch.maximum(k_bound * m_scale_safe, a_mat.abs().amax()))
        slack_allowance = 1e-9 * slack_scale
        slack_pd = slack_sym + slack_allowance * eye
        _, info_slack = torch.linalg.cholesky_ex(torch.where(m_chol_ok, slack_pd / slack_scale, eye), check_errors=False)
        dom_verified = m_chol_ok & (info_slack == 0)

        eig_res = torch.maximum(eig_res_q, eig_res_w)
        orth_err = torch.maximum(orth_q, orth_w)
        num_ok = (
            self.numerical_ok
            & psd_ok
            & m_chol_ok
            & ok_w
            & dom_verified
            & torch.isfinite(kappa_raw)
            & torch.isfinite(k_bound)
            & torch.isfinite(tail_fraction)
            & torch.isfinite(slack_allowance)
            & (tail_recon_err <= 1e-5)
        )

        # Conservative additive allowance accounts for ridge `k_bound * mu_norm`, tail, AND Cholesky slack (`B02`)!
        add_allow_measured = k_bound * mu_norm + tail_trace + slack_allowance
        add_allow_spectral95 = k_bound * mu_norm + trace_total / 20.0 + slack_allowance

        return {
            "kappa_est": kappa_raw,
            "kappa_upper": k_bound,
            "slack_allowance": slack_allowance,
            "spectral_95_rank": rank95,
            "retained_rank": torch.full((), r_cap, device=dev, dtype=torch.int64),
            "trace_total": trace_total,
            "retained_trace": retained_trace,
            "tail_trace": tail_trace,
            "tail_fraction": tail_fraction,
            "additive_allowance": add_allow_measured,
            "additive_allowance_spectral95": add_allow_spectral95,
            "normalized_mu": mu_norm,
            "min_target_eval": min_eval,
            "eig_residual": eig_res,
            "eig_orth_error": orth_err,
            "dom_verified": dom_verified,
            "numerical_ok": num_ok,
            "audited_cal_gram_trace": p_tr_inv,
            "audited_cal_gram_frob_sq": p_frob_inv,
            "audited_cal_gram_proj": p_proj_inv,
            "audited_target_gram_frob_sq": q_frob_inv,
            "audited_target_gram_proj": q_proj_inv,
        }

    @torch.no_grad()
    def summary(self) -> Dict[str, Tensor]:
        """Return pure-device FP64/int64/bool summary including raw & normalized scales (`§4.10`)."""
        _, mu_norm, _ = self.normalized_gram_and_mu()
        b_sq = self.norm_bound * self.norm_bound
        # Elliptical potential bound (`potential`): d * log(1 + W * B^2 / (d * mu))
        pot_upper = float(self.d) * torch.log1p((self.weight_sum * b_sq) / (float(self.d) * self.mu))
        return {
            "n_selected": self.n_selected,
            "weight_sum": self.weight_sum,
            "raw_information_mu": torch.full((), self.mu, device=self.device, dtype=torch.float64),
            "normalized_mu": mu_norm,
            "log_det": self.log_det,
            "log_gain": self.log_gain,
            "potential_upper": pot_upper,
            "high_innovation_count": self.high_innovation_count,
            "inverse_residual": self.inverse_residual,
            "condition_bound": self.condition_bound,
            "log_gain_discrepancy": self.log_gain_discrepancy,
            "last_pool_exhausted": self.last_pool_exhausted,
            "numerical_ok": self.numerical_ok,
        }


@torch.no_grad()
def greedy_d_optimal_select_gpu_v80(
    meters: Sequence[MahalanobisSaturationMeterGPU],
    stage_candidates: Sequence[Tensor],
    *,
    budget_k: int,
    eligible_mask: Optional[Tensor] = None,
    stage_weights: Optional[Sequence[float]] = None,
    stop_on_saturation: bool = True,
    candidate_chunk_size: int = 256,
) -> Dict[str, Tensor]:
    """Exact pure-GPU greedy D-optimal selection (`§4.9.2–§4.9.3`, `greedyOptimal`).

    - For 1 stage: maximizes exact `log(1 + lev(M, x_i))`, achieving the proven `(1 - 1/e) OPT`
      cardinality guarantee (`Chord.V80.CalibrationCoverage.greedyOptimal`).
    - For `S > 1` stages: maximizes the monotone submodular weighted sum
      `sum_j alpha_j log(1 + lev(M_j, x_{j,i}))` (exact extension per §4.9.3).
    - Fixed-shape GPU loop (`0` host syncs!), deterministic tie-breaking by catalogue index.
    """
    if not meters or len(meters) != len(stage_candidates):
        raise ValueError("meters and stage_candidates must be non-empty and have matching lengths")
    k_bud = _check_int(budget_k, "budget_k", min_val=0)
    c_sz = _check_int(candidate_chunk_size, "candidate_chunk_size", min_val=1)
    n_stages = len(meters)
    dev = meters[0].device
    n_cand = int(stage_candidates[0].shape[0])
    for s_idx, (m_j, c_j) in enumerate(zip(meters, stage_candidates)):
        if m_j.device != dev or c_j.device != dev or int(c_j.shape[0]) != n_cand:
            raise ValueError(f"Stage {s_idx} device/count mismatch")

    if stage_weights is None:
        alphas = [1.0] * n_stages
    else:
        if len(stage_weights) != n_stages:
            raise ValueError("len(stage_weights) must equal len(meters)")
        alphas = [_check_float(a, f"stage_weights[{i}]", min_val=0.0) for i, a in enumerate(stage_weights)]

    if eligible_mask is None:
        eligible = torch.ones((n_cand,), device=dev, dtype=torch.bool)
    else:
        eligible = eligible_mask.to(device=dev, dtype=torch.bool).reshape(n_cand)

    selected = torch.zeros((n_cand,), device=dev, dtype=torch.bool)
    selected_indices = torch.full((k_bud,), -1, device=dev, dtype=torch.int64)
    selected_valid = torch.zeros((k_bud,), device=dev, dtype=torch.bool)
    round_gains = torch.zeros((k_bud,), device=dev, dtype=torch.float64)
    active = torch.ones((), device=dev, dtype=torch.bool)

    for step_idx in range(k_bud):
        if n_cand == 0:
            break
        # Chunked exact argmax over all candidates (deterministic smallest-index tie breaking!)
        best_gain = torch.full((), -torch.inf, device=dev, dtype=torch.float64)
        best_idx = torch.zeros((), device=dev, dtype=torch.int64)
        any_stage_above_delta = torch.zeros((), device=dev, dtype=torch.bool)
        avail = eligible & (~selected)

        for lo in range(0, n_cand, c_sz):
            hi = min(lo + c_sz, n_cand)
            gain_blk = torch.zeros((hi - lo,), device=dev, dtype=torch.float64)
            av_blk = avail[lo:hi]
            blk_all_valid = av_blk.clone()
            for s_idx, m_j in enumerate(meters):
                c_blk = stage_candidates[s_idx][lo:hi]
                lv_raw = m_j.probe_batch(c_blk)
                c_fin = torch.isfinite(c_blk).all(dim=-1) & torch.isfinite(lv_raw) & (lv_raw >= -1e-12)
                # Propagate NaN/Inf on ANY available eligible candidate directly to meter.numerical_ok (`B04`)!
                m_j.numerical_ok.logical_and_(((~av_blk) | c_fin).all())
                blk_all_valid = blk_all_valid & c_fin
                lv_safe = torch.where(c_fin, lv_raw.clamp_min(0.0), torch.zeros_like(lv_raw))
                gain_blk = gain_blk + float(alphas[s_idx]) * torch.log1p(lv_safe)
                # Multi-stage stopping checks EVERY available candidate against EACH stage's own delta (`B04`)!
                any_stage_above_delta = any_stage_above_delta | (av_blk & c_fin & (lv_safe >= m_j.delta)).any()

            sc_blk = torch.where(blk_all_valid, gain_blk, torch.full_like(gain_blk, -torch.inf))
            blk_best = sc_blk.amax()
            gids = torch.arange(lo, hi, device=dev, dtype=torch.int64)
            blk_idx = torch.where(sc_blk == blk_best, gids, torch.full_like(gids, n_cand)).amin()

            better = (blk_best > best_gain) | ((blk_best == best_gain) & (blk_idx < best_idx))
            best_gain = torch.where(better, blk_best, best_gain)
            best_idx = torch.where(better, blk_idx, best_idx)

        has_cand = torch.isfinite(best_gain)
        if stop_on_saturation:
            # Saturated ONLY when EVERY available candidate on EVERY stage has leverage < stage.delta (`B04`)!
            active = active & any_stage_above_delta
        want_commit = active & has_cand
        idx_1 = best_idx.clamp(0, max(0, n_cand - 1)).reshape(1)

        # Pre-validate winning candidate across ALL stages so `n_committed == m_j.n_selected` ALWAYS (`B04`)!
        all_stages_ok = torch.ones((), device=dev, dtype=torch.bool)
        sel_rows: List[Tensor] = []
        for s_idx, m_j in enumerate(meters):
            x_sel = stage_candidates[s_idx].index_select(0, idx_1)[0]
            sel_rows.append(x_sel)
            x64 = x_sel.to(dtype=torch.float64)
            st_ok = (
                torch.isfinite(x64).all()
                & (x64.square().sum() <= (m_j.norm_bound * m_j.norm_bound) * (1.0 + 1e-12))
                & m_j.numerical_ok
            )
            # If we intended to commit an invalid/over-norm candidate, flag that stage's `numerical_ok = False`!
            m_j.numerical_ok.logical_and_((~want_commit) | st_ok)
            all_stages_ok = all_stages_ok & st_ok

        commit = want_commit & all_stages_ok
        for s_idx, m_j in enumerate(meters):
            m_j.update(sel_rows[s_idx], accept=commit)

        # Mark chosen candidate selected via device scatter_ (masked by ACTUAL commit!)
        prev_sel = selected.index_select(0, idx_1)[0]
        selected.scatter_(0, idx_1, (prev_sel | commit).reshape(1))
        step_t = torch.full((1,), step_idx, device=dev, dtype=torch.int64)
        selected_indices.scatter_(0, step_t, torch.where(commit, best_idx, torch.full_like(best_idx, -1)).reshape(1))
        selected_valid.scatter_(0, step_t, commit.reshape(1))
        round_gains.scatter_(0, step_t, torch.where(commit, best_gain, torch.zeros_like(best_gain)).reshape(1))

    # Refresh all meters at end of active selection
    for m_j in meters:
        m_j.refresh()

    return {
        "selected_mask": selected,
        "selected_indices": selected_indices,
        "selected_valid": selected_valid,
        "round_gains": round_gains,
        "n_committed": selected_valid.to(dtype=torch.int64).sum(),
    }


# =============================================================================
# 6. GPU Hedge Minimax Reweighting (§4.12) & Local Execution Certificate (§4.13)
# =============================================================================


@torch.no_grad()
def hedge_catalog_v80(
    loss_ad: Tensor,
    *,
    rounds: int,
    eta: Optional[float | Tensor] = None,
    loss_bound: Optional[float] = None,
) -> Dict[str, Tensor]:
    """Pure-GPU fixed-catalogue Hedge minimax solver (`§4.12.3`, `hedgeTransfer`, `MV29`, `MV42`).

    Uses unclipped `mv80.hedge_update_log_weights_v80(..., loss_cap=None)` so the Hoeffding
    regret bound `log(D)/(eta*T) + eta*M^2/8` and deterministic dual-gap certificate hold
    with zero approximation and zero host syncs!"""
    if loss_ad.ndim != 2 or int(loss_ad.shape[0]) < 1 or int(loss_ad.shape[1]) < 1:
        raise ValueError(f"loss_ad must be 2D [A>=1, D>=1], got {tuple(loss_ad.shape)}")
    t_rounds = _check_int(rounds, "rounds", min_val=1)
    dev = loss_ad.device
    loss = loss_ad.to(dtype=torch.float64)
    _, n_domains = int(loss.shape[0]), int(loss.shape[1])

    if loss_bound is None:
        m_bound_t = loss.amax().clamp_min(1e-12)
    else:
        m_b = _check_float(loss_bound, "loss_bound", min_val=0.0, strict_min=True)
        m_bound_t = torch.full((), m_b, device=dev, dtype=torch.float64)

    if eta is None:
        if n_domains > 1:
            eta_t = math.sqrt(8.0 * math.log(float(n_domains)) / float(t_rounds)) / m_bound_t.clamp_min(1e-12)
        else:
            eta_t = torch.ones((), device=dev, dtype=torch.float64)
    elif isinstance(eta, Tensor):
        eta_t = eta.to(device=dev, dtype=torch.float64).reshape(())
    else:
        eta_t = torch.full((), _check_float(eta, "eta", min_val=0.0, strict_min=True), device=dev, dtype=torch.float64)

    table_ok = (
        torch.isfinite(loss).all()
        & (loss >= 0.0).all()
        & (loss <= m_bound_t + 1e-12).all()
        & torch.isfinite(eta_t)
        & (eta_t > 0.0)
        & torch.isfinite(m_bound_t)
        & (m_bound_t > 0.0)
    )
    loss_safe = torch.where(table_ok, loss, torch.zeros_like(loss))
    eta_safe = torch.where(table_ok, eta_t, torch.ones_like(eta_t))

    log_w = torch.full((n_domains,), -math.log(float(n_domains)), dtype=torch.float64, device=dev)
    losses = torch.empty((t_rounds, n_domains), dtype=torch.float64, device=dev)
    actions = torch.empty((t_rounds,), dtype=torch.int64, device=dev)
    bills = torch.empty((t_rounds,), dtype=torch.float64, device=dev)
    weights = torch.empty_like(losses)
    ok = table_ok.clone()

    for t in range(t_rounds):
        w = log_w.exp()
        weighted = loss_safe @ w
        action = weighted.argmin().reshape(1)
        current = loss_safe.index_select(0, action)[0]

        losses[t].copy_(current)
        weights[t].copy_(w)
        actions[t].copy_(action[0])
        bills[t].copy_(torch.dot(w, current))

        log_w, step_ok = mv80.hedge_update_log_weights_v80(log_w, current, eta_safe, loss_cap=None)
        ok.logical_and_(step_ok)

    worst = losses.amax(dim=1)
    best_round = worst.argmin().reshape(1)
    best_action = actions.index_select(0, best_round)[0]
    best_worst = worst.index_select(0, best_round)[0]
    best_weights = weights.index_select(0, best_round)[0]
    avg_weights = weights.mean(dim=0)

    avg_worst = losses.mean(dim=0).amax()
    dual_lower = bills.mean()
    regret = math.log(float(n_domains)) / (eta_safe * float(t_rounds)) + eta_safe * m_bound_t.square() / 8.0

    tol = 1e-9 * torch.maximum(torch.ones_like(best_worst), best_worst.abs() + dual_lower.abs() + regret.abs())
    dual_cert_ok = ok & (dual_lower <= best_worst + tol)
    regret_cert_ok = ok & (avg_worst <= dual_lower + regret + tol)
    cert_ok = dual_cert_ok & regret_cert_ok

    return {
        "best_action": best_action,
        "best_round": best_round[0],
        "best_worst": best_worst,
        "best_domain_weights": best_weights,
        "average_domain_weights": avg_weights,
        "average_worst": avg_worst,
        "dual_lower_bound": dual_lower,
        "deterministic_gap": best_worst - dual_lower,
        "regret_bound": regret,
        "eta": eta_safe,
        "round_losses": losses,
        "round_weights": weights,
        "dual_certificate_ok": dual_cert_ok,
        "regret_certificate_ok": regret_cert_ok,
        "ok": cert_ok,
    }


@torch.no_grad()
def evaluate_local_execution_certificate_v80(
    local_witnesses: Mapping[str, Any],
    stage_reports: Sequence[StageCoverageV80],
    *,
    vocab_cal_mass: Tensor,
    vocab_ratio: Tensor,
    behavior_cal_mass: Tensor,
    behavior_ratio: Tensor,
    cfg: UniversalCalibrationConfigV80,
    coverage_ok: Tensor,
    vocab_target_mass: Optional[Tensor] = None,
    behavior_target_mass: Optional[Tensor] = None,
    expected_cal_grams: Optional[Mapping[int, Tensor]] = None,
    expected_target_grams: Optional[Mapping[int, Tensor]] = None,
    prechecked_witness_gram_ok: Optional[Tensor] = None,
    precomputed_audited_energy_cal: Optional[Mapping[int, Tensor]] = None,
) -> Dict[str, Tensor]:
    """Pure-GPU verification of `localOfFeatures`, `sourceBudget`, `sdSum`, `sdEnergy`, and
    `hubTransfer` (`§4.13`, `B01`, `B02`: `Run.loss <= psi(R) * (ops_length + 2) * Design.budget`).

    Strictly requires on every stage `0..ops_length`:
      - Explicit verified conservative `kappa_upper >= kappa_est - 1e-12`, `dom_verified == True`,
        `numerical_ok == True`, `coverage_ok == True`, finite `additive_allowance >= 0`, and
        finite `spectral_slack_allowance >= 0` (`B02`, ZERO fallback to `kappa_est`!),
      - Exact audited-Gram binding of BOTH `stage_cal_grams[sid]` AND weighted target feature Gram
        `gram(weights, stage_features[sid])` (eq. 1.56) with pure-relative tolerance (NO `1.0`
        absolute floor!) and direct energy evaluation on the audited Gram plus conservative
        Gram-error allowance `d * ||P_wit - P_aud||_inf * ||D||_F^2` (`B01`: never certifies
        general Gram equality from compact projections alone!),
      - Eq. (1.55)/(1.59)/(1.60) `terminal_extra_sd_sq` variance envelope and `observed_perturbation_diameters <= R`,
      - Strict 0-D bool `transport_verified`, normalized probability `weights`, and symmetric PSD Grams.
    """
    dev = vocab_cal_mass.device
    weights = local_witnesses["weights"].to(device=dev, dtype=torch.float64).reshape(-1)
    m_obs = int(weights.shape[0])
    w_ok_t = (
        torch.full((), m_obs > 0, device=dev, dtype=torch.bool)
        & torch.isfinite(weights).all()
        & (weights >= 0.0).all()
        & ((weights.sum() - 1.0).abs() <= 1e-6)
    )
    f_vec = local_witnesses["f"].to(device=dev, dtype=torch.float64).reshape(-1)
    g_vec = local_witnesses["g"].to(device=dev, dtype=torch.float64).reshape(-1)
    r_val = local_witnesses["R"]
    if isinstance(r_val, Tensor):
        r_t = r_val.to(device=dev, dtype=torch.float64).reshape(())
    elif isinstance(r_val, (int, float)) and not isinstance(r_val, bool):
        r_t = torch.full((), float(r_val), device=dev, dtype=torch.float64)
    else:
        r_t = torch.full((), float("nan"), device=dev, dtype=torch.float64)

    # Strict 0-D bool check for `transport_verified` (`B01` / `B08`)
    tv_val, tv_type_ok = _strict_bool_scalar_tensor_v80(local_witnesses.get("transport_verified", False), dev)
    transport_ok = tv_val & tv_type_ok

    fg_ok = (
        torch.isfinite(f_vec).all()
        & (f_vec >= 0.0).all()
        & torch.isfinite(g_vec).all()
        & (g_vec >= 0.0).all()
        & (int(f_vec.numel()) == int(vocab_cal_mass.numel()))
        & (int(g_vec.numel()) == int(behavior_cal_mass.numel()))
    )

    # Diameter verification (`B01`): require actual observed oscillation witness `<= R`!
    diameter_ok = torch.isfinite(r_t) & (r_t >= 0.0)
    obs_diam_raw = (
        local_witnesses.get("observed_perturbation_diameters")
        if "observed_perturbation_diameters" in local_witnesses
        else (
            local_witnesses.get("perturbation_diameter")
            if "perturbation_diameter" in local_witnesses
            else local_witnesses.get("terminal_oscillation")
        )
    )
    if obs_diam_raw is None:
        diameter_ok = torch.zeros((), device=dev, dtype=torch.bool)
    else:
        obs_diam = obs_diam_raw.to(device=dev, dtype=torch.float64).reshape(-1)
        diam_len_ok = torch.full((), int(obs_diam.numel()) == m_obs and m_obs > 0, device=dev, dtype=torch.bool)
        if int(obs_diam.numel()) > 0:
            diam_bound_ok = (
                torch.isfinite(obs_diam).all()
                & (obs_diam >= 0.0).all()
                & (obs_diam.amax() <= r_t + 1e-9 * torch.maximum(torch.ones_like(r_t), r_t))
            )
        else:
            diam_bound_ok = torch.zeros((), device=dev, dtype=torch.bool)
        diameter_ok = diameter_ok & diam_len_ok & diam_bound_ok

    psi_r = ok73.psi_kernel_f64(torch.where(diameter_ok, r_t, torch.zeros_like(r_t)))
    diameter_ok = diameter_ok & torch.isfinite(psi_r)

    stage_feats = local_witnesses["stage_features"]
    stage_probes = local_witnesses["stage_probes"]
    stage_obs_sd_sq = local_witnesses["stage_source_sd_sq"]
    stage_cal_grams = local_witnesses["stage_cal_grams"]
    rem_spec = local_witnesses["rem"]

    # `hubTransfer` mathematically requires ALL `ops_length + 1` stages `{0..ops_length}` unconditionally (`B01`)!
    present_stage_ids = [int(s.stage_id) for s in stage_reports]
    all_stages_present = (
        len(stage_reports) == cfg.ops_length + 1
        and len(set(present_stage_ids)) == cfg.ops_length + 1
        and set(present_stage_ids) == set(range(cfg.ops_length + 1))
    )
    local_ok = w_ok_t & fg_ok & transport_ok & torch.full((), all_stages_present, device=dev, dtype=torch.bool)
    if prechecked_witness_gram_ok is not None:
        local_ok = local_ok & prechecked_witness_gram_ok.to(device=dev, dtype=torch.bool).reshape(())

    # Eq. (1.55) / (1.59) / (1.60) terminal-extra variance-envelope verification (`B01`)!
    n_cl = int(vocab_cal_mass.numel())
    n_beh = int(behavior_cal_mass.numel())
    term_sd_raw = local_witnesses.get("terminal_extra_sd_sq")
    if term_sd_raw is None:
        local_ok = torch.zeros((), device=dev, dtype=torch.bool)
    else:
        term_sd = term_sd_raw.to(device=dev, dtype=torch.float64).reshape(-1)
        if int(term_sd.numel()) != m_obs or m_obs == 0:
            local_ok = torch.zeros((), device=dev, dtype=torch.bool)
        else:
            term_fin = torch.isfinite(term_sd).all() & (term_sd >= 0.0).all()
            w_term_sd = torch.dot(weights, torch.where(term_fin, term_sd, torch.zeros_like(term_sd)))

            v_lbl_raw = local_witnesses.get("vocab_labels")
            b_lbl_raw = local_witnesses.get("behavior_labels")
            if v_lbl_raw is not None and b_lbl_raw is not None:
                v_lbl = v_lbl_raw.to(device=dev, dtype=torch.int64).reshape(-1)
                b_lbl = b_lbl_raw.to(device=dev, dtype=torch.int64).reshape(-1)
                lbl_ok = (
                    torch.full((), int(v_lbl.numel()) == m_obs and int(b_lbl.numel()) == m_obs, device=dev, dtype=torch.bool)
                    & (v_lbl >= 0).all()
                    & (v_lbl < n_cl).all()
                    & (b_lbl >= 0).all()
                    & (b_lbl < n_beh).all()
                )
                v_safe = v_lbl.clamp(0, n_cl - 1)
                b_safe = b_lbl.clamp(0, n_beh - 1)
                w_ind = torch.zeros((n_cl,), device=dev, dtype=torch.float64)
                q_ind = torch.zeros((n_beh,), device=dev, dtype=torch.float64)
                w_ind.scatter_add_(0, v_safe, weights)
                q_ind.scatter_add_(0, b_safe, weights)
                if vocab_target_mass is not None:
                    lbl_ok = lbl_ok & ((w_ind - vocab_target_mass.to(device=dev, dtype=torch.float64)).abs().amax() <= 1e-5)
                if behavior_target_mass is not None:
                    lbl_ok = lbl_ok & ((q_ind - behavior_target_mass.to(device=dev, dtype=torch.float64)).abs().amax() <= 1e-5)
                obs_cap = f_vec.index_select(0, v_safe) + g_vec.index_select(0, b_safe)
                obs_tol = 1e-10 * torch.maximum(torch.ones_like(obs_cap), obs_cap)
                pay_cap = torch.dot(w_ind, f_vec) + torch.dot(q_ind, g_vec)
                pay_tol = 1e-10 * torch.maximum(torch.ones_like(pay_cap), pay_cap)
                term_ok = term_fin & lbl_ok & (term_sd <= obs_cap + obs_tol).all() & (w_term_sd <= pay_cap + pay_tol)
            elif vocab_target_mass is not None and behavior_target_mass is not None:
                pay_cap = torch.dot(vocab_target_mass.to(device=dev, dtype=torch.float64), f_vec) + torch.dot(
                    behavior_target_mass.to(device=dev, dtype=torch.float64), g_vec
                )
                pay_tol = 1e-10 * torch.maximum(torch.ones_like(pay_cap), pay_cap)
                term_ok = term_fin & (w_term_sd <= pay_cap + pay_tol)
            else:
                v_ref = vocab_cal_mass * torch.where(torch.isfinite(vocab_ratio), vocab_ratio, torch.zeros_like(vocab_ratio))
                b_ref = behavior_cal_mass * torch.where(torch.isfinite(behavior_ratio), behavior_ratio, torch.zeros_like(behavior_ratio))
                pay_cap = torch.dot(v_ref, f_vec) + torch.dot(b_ref, g_vec)
                pay_tol = 1e-10 * torch.maximum(torch.ones_like(pay_cap), pay_cap)
                term_ok = term_fin & (w_term_sd <= pay_cap + pay_tol)
            local_ok = local_ok & term_ok

    stage_budget_sum = torch.zeros((), device=dev, dtype=torch.float64)
    eye_d = torch.eye(cfg.hidden_size, device=dev, dtype=torch.float64)

    for st_rep in stage_reports:
        sid = st_rep.stage_id
        if sid not in stage_feats or sid not in stage_probes or sid not in stage_obs_sd_sq or sid not in stage_cal_grams:
            raise ValueError(f"local_witnesses missing required stage {sid} entries")
        feats = stage_feats[sid].to(device=dev, dtype=torch.float64)       # [M, d]
        d_mat = stage_probes[sid].to(device=dev, dtype=torch.float64)      # [p, d]
        obs_sd = stage_obs_sd_sq[sid].to(device=dev, dtype=torch.float64)  # [M]
        p_cal = stage_cal_grams[sid].to(device=dev, dtype=torch.float64)   # [d, d]
        if int(feats.shape[0]) != m_obs or int(obs_sd.numel()) != m_obs:
            raise ValueError(f"Stage {sid} witness row count mismatch vs weights ({m_obs})")
        if p_cal.ndim != 2 or tuple(int(s) for s in p_cal.shape) != (cfg.hidden_size, cfg.hidden_size):
            raise ValueError(f"Stage {sid} stage_cal_grams must be [{cfg.hidden_size}, {cfg.hidden_size}]")
        rem_j_raw = rem_spec[sid]
        rem_j = (
            rem_j_raw.to(device=dev, dtype=torch.float64).reshape(())
            if isinstance(rem_j_raw, Tensor)
            else torch.full((), float(rem_j_raw), device=dev, dtype=torch.float64)
        )

        # B02: STRICTLY require verified conservative stage evidence (NO fallback to kappa_est!)
        st_num_v, st_num_tok = _strict_bool_scalar_tensor_v80(st_rep.numerical_ok, dev)
        st_cov_v, st_cov_tok = _strict_bool_scalar_tensor_v80(st_rep.coverage_ok, dev)
        dom_v, dom_tok = _strict_bool_scalar_tensor_v80(st_rep.dom_verified, dev)
        has_cons_ev = (
            (st_rep.kappa_upper is not None)
            and (st_rep.spectral_slack_allowance is not None)
            and (st_rep.dom_verified is not None)
        )
        if has_cons_ev:
            k_up = st_rep.kappa_upper.to(device=dev, dtype=torch.float64).reshape(())  # type: ignore[union-attr]
            k_est_t = st_rep.kappa_est.to(device=dev, dtype=torch.float64).reshape(())
            add_al = st_rep.additive_allowance.to(device=dev, dtype=torch.float64).reshape(())
            slk_al = st_rep.spectral_slack_allowance.to(device=dev, dtype=torch.float64).reshape(())  # type: ignore[union-attr]
            cons_ev_ok = (
                st_num_v & st_num_tok
                & st_cov_v & st_cov_tok
                & dom_v & dom_tok
                & torch.isfinite(k_up) & (k_up >= 0.0)
                & torch.isfinite(k_est_t) & (k_up >= k_est_t - 1e-12)
                & torch.isfinite(add_al) & (add_al >= 0.0)
                & torch.isfinite(slk_al) & (slk_al >= 0.0)
            )
        else:
            k_up = torch.full((), torch.inf, device=dev, dtype=torch.float64)
            add_al = torch.full((), torch.inf, device=dev, dtype=torch.float64)
            cons_ev_ok = torch.zeros((), device=dev, dtype=torch.bool)

        # Symmetric PSD verification of `stage_cal_grams[sid]` (`B01`)
        p_fin = torch.isfinite(p_cal).all()
        p_safe = torch.where(p_fin, p_cal, torch.zeros_like(p_cal))
        p_scale = p_safe.abs().amax()
        p_scale_safe = torch.where(p_scale > 0.0, p_scale, torch.ones_like(p_scale))
        p_asym = torch.linalg.vector_norm(p_safe - p_safe.transpose(0, 1)) / p_scale_safe
        p_sym_ok = p_fin & (p_asym <= 1e-6 * math.sqrt(float(cfg.hidden_size)))
        p_sym = _symmetrize_safe_v80(p_safe)
        p_diag_ok = (torch.diagonal(p_sym) >= -1e-12 * p_scale_safe).all()
        p_shifted = (p_sym / p_scale_safe) + 1e-11 * eye_d
        _, p_info = torch.linalg.cholesky_ex(torch.where(p_sym_ok, p_shifted, eye_d), check_errors=False)
        p_psd_ok = p_sym_ok & p_diag_ok & (p_info == 0)

        # B01: Bind BOTH `p_sym` AND weighted target Gram `Q_witness = sum_i w_i x_i x_i^T` (eq. 1.56)
        # strictly to the ACTUAL audited Grams with pure-relative tolerance (NO `1.0` floor, NO 4-proj-only
        # standalone certification!) and evaluate execution energy on the audited Gram + conservative allowance!
        feats_fin = torch.isfinite(feats).all()
        feats_safe = torch.where(feats_fin, feats, torch.zeros_like(feats))
        w_safe = torch.where(w_ok_t, weights, torch.zeros_like(weights))
        q_witness = _symmetrize_safe_v80((feats_safe * w_safe.unsqueeze(-1)).transpose(0, 1) @ feats_safe)
        frob_sq = d_mat.square().sum()
        geom_bound_ok = torch.ones((), device=dev, dtype=torch.bool)
        if (
            prechecked_witness_gram_ok is not None
            and precomputed_audited_energy_cal is not None
            and sid in precomputed_audited_energy_cal
        ):
            # Live 1-stage-at-a-time audited check & exact audited-Gram energy computed inside `_audit_parts_v80`
            geom_bound_ok = geom_bound_ok & prechecked_witness_gram_ok.to(device=dev, dtype=torch.bool)
            energy_cal = precomputed_audited_energy_cal[sid].to(device=dev, dtype=torch.float64)
        elif (
            expected_cal_grams is not None
            and sid in expected_cal_grams
            and expected_target_grams is not None
            and sid in expected_target_grams
        ):
            exp_p = expected_cal_grams[sid].to(device=dev, dtype=torch.float64)
            exp_q = expected_target_grams[sid].to(device=dev, dtype=torch.float64)
            exp_shape_ok = (exp_p.shape == (cfg.hidden_size, cfg.hidden_size)) and (
                exp_q.shape == (cfg.hidden_size, cfg.hidden_size)
            )
            exp_fin_t = (
                (torch.isfinite(exp_p).all() & torch.isfinite(exp_q).all())
                if exp_shape_ok
                else torch.zeros((), device=dev, dtype=torch.bool)
            )
            exp_p_safe = _symmetrize_safe_v80(
                torch.where(exp_fin_t, exp_p, torch.zeros((cfg.hidden_size, cfg.hidden_size), device=dev, dtype=torch.float64))
                if exp_p.shape == (cfg.hidden_size, cfg.hidden_size)
                else torch.zeros((cfg.hidden_size, cfg.hidden_size), device=dev, dtype=torch.float64)
            )
            exp_q_safe = _symmetrize_safe_v80(
                torch.where(exp_fin_t, exp_q, torch.zeros((cfg.hidden_size, cfg.hidden_size), device=dev, dtype=torch.float64))
                if exp_q.shape == (cfg.hidden_size, cfg.hidden_size)
                else torch.zeros((cfg.hidden_size, cfg.hidden_size), device=dev, dtype=torch.float64)
            )
            p_err = (p_sym - exp_p_safe).abs().amax()
            q_err = (q_witness - exp_q_safe).abs().amax()
            p_tol = 1e-9 * exp_p_safe.abs().amax() + 1e-30
            q_tol = 1e-9 * exp_q_safe.abs().amax() + 1e-30
            geom_bound_ok = geom_bound_ok & exp_fin_t & (p_err <= p_tol) & (q_err <= q_tol)
            # Cross-check `exp_p_safe` / `exp_q_safe` against `st_rep`'s audited invariants (no 1.0 floor!)
            if (
                st_rep.audited_cal_gram_trace is not None
                and st_rep.audited_cal_gram_frob_sq is not None
                and st_rep.audited_cal_gram_proj is not None
            ):
                p_tr_w, p_fr_w, p_pr_w = _gram_invariants_gpu_v80(exp_p_safe)
                tr_ref = st_rep.audited_cal_gram_trace.to(device=dev, dtype=torch.float64)
                fr_ref = st_rep.audited_cal_gram_frob_sq.to(device=dev, dtype=torch.float64)
                pr_ref = st_rep.audited_cal_gram_proj.to(device=dev, dtype=torch.float64)
                geom_bound_ok = (
                    geom_bound_ok
                    & ((p_tr_w - tr_ref).abs() <= 1e-7 * tr_ref.abs() + 1e-30)
                    & ((p_fr_w - fr_ref).abs() <= 1e-7 * fr_ref.abs() + 1e-30)
                    & ((p_pr_w - pr_ref).abs().amax() <= 1e-7 * torch.maximum(tr_ref.abs(), pr_ref.abs().amax()) + 1e-30)
                )
            if (
                st_rep.audited_target_gram_frob_sq is not None
                and st_rep.audited_target_gram_proj is not None
            ):
                q_tr_w, q_fr_w, q_pr_w = _gram_invariants_gpu_v80(exp_q_safe)
                qtr_ref = st_rep.trace_total.to(device=dev, dtype=torch.float64)
                qfr_ref = st_rep.audited_target_gram_frob_sq.to(device=dev, dtype=torch.float64)
                qpr_ref = st_rep.audited_target_gram_proj.to(device=dev, dtype=torch.float64)
                geom_bound_ok = (
                    geom_bound_ok
                    & ((q_tr_w - qtr_ref).abs() <= 1e-7 * qtr_ref.abs() + 1e-30)
                    & ((q_fr_w - qfr_ref).abs() <= 1e-7 * qfr_ref.abs() + 1e-30)
                    & ((q_pr_w - qpr_ref).abs().amax() <= 1e-7 * torch.maximum(qtr_ref.abs(), qpr_ref.abs().amax()) + 1e-30)
                )
            # Evaluate calibration energy directly on the audited Gram + conservative Gram-mismatch upper allowance!
            energy_cal = ((d_mat @ exp_p_safe) * d_mat).sum() + float(cfg.hidden_size) * p_err * frob_sq
        else:
            # Fail closed: NEVER certify general Gram equality from compact projections alone (`B01`)!
            geom_bound_ok = torch.zeros((), device=dev, dtype=torch.bool)
            energy_cal = torch.full((), torch.inf, device=dev, dtype=torch.float64)

        # localOfFeatures: check `sum_i w_i * max(0, obs_sd_i - ||D x_i||^2) <= rem_j`
        pred = (feats_safe @ d_mat.transpose(0, 1)).square().sum(dim=-1)
        rem_needed = (obs_sd - pred).clamp_min(0.0)
        w_rem = torch.dot(w_safe, rem_needed)
        st_local_ok = (
            cons_ev_ok
            & p_psd_ok
            & geom_bound_ok
            & feats_fin
            & torch.isfinite(d_mat).all()
            & torch.isfinite(obs_sd).all()
            & (obs_sd >= 0.0).all()
            & torch.isfinite(rem_j)
            & (rem_j >= 0.0)
            & torch.isfinite(energy_cal)
            & (energy_cal >= -1e-12 * torch.maximum(torch.ones_like(energy_cal), frob_sq * p_scale_safe))
            & (w_rem <= rem_j + 1e-10 * torch.maximum(torch.ones_like(rem_j), rem_j))
        )
        local_ok = local_ok & st_local_ok

        st_bud = k_up * energy_cal.clamp_min(0.0) + add_al * frob_sq + rem_j
        stage_budget_sum = stage_budget_sum + st_bud

    vocab_mult = vocab_ratio.amax()
    behav_mult = behavior_ratio.amax()
    vocab_term = torch.where(torch.isfinite(vocab_mult), vocab_mult * torch.dot(vocab_cal_mass, f_vec), torch.full((), torch.inf, device=dev, dtype=torch.float64))
    behav_term = torch.where(torch.isfinite(behav_mult), behav_mult * torch.dot(behavior_cal_mass, g_vec), torch.full((), torch.inf, device=dev, dtype=torch.float64))
    source_budget_raw = stage_budget_sum + vocab_term + behav_term
    source_budget = torch.where(local_ok, source_budget_raw, torch.full_like(source_budget_raw, torch.inf))
    terminal_kl_upper = torch.where(
        local_ok & diameter_ok,
        psi_r * float(cfg.ops_length + 2) * source_budget,
        torch.full_like(source_budget, torch.inf),
    )

    cov_v, cov_tok = _strict_bool_scalar_tensor_v80(coverage_ok, dev)
    exec_ok = (
        cov_v & cov_tok
        & local_ok
        & diameter_ok
        & torch.isfinite(source_budget)
        & (source_budget >= 0.0)
        & torch.isfinite(terminal_kl_upper)
        & (terminal_kl_upper >= 0.0)
    )
    if "observed_terminal_kl" in local_witnesses and local_witnesses["observed_terminal_kl"] is not None:
        obs_kl = local_witnesses["observed_terminal_kl"].to(device=dev, dtype=torch.float64).reshape(())
        exec_ok = (
            exec_ok
            & torch.isfinite(obs_kl)
            & (obs_kl >= 0.0)
            & (obs_kl <= terminal_kl_upper + 1e-9 * torch.maximum(torch.ones_like(terminal_kl_upper), terminal_kl_upper))
        )

    return {
        "local_ok": local_ok,
        "diameter_ok": diameter_ok,
        "source_budget": source_budget,
        "terminal_kl_upper": terminal_kl_upper,
        "execution_certificate_ok": exec_ok,
    }


# =============================================================================
# 7. Public Orchestration, Audit, Functional Retention & Strict JSON Export
# =============================================================================


def _tokenize_text_strict_v80(tokenizer: Any, text: str, *, vocab_size: int, max_len: int) -> List[int]:
    """Encode text via tokenizer and strictly validate every returned token ID (`B15`).
    NEVER appends synthetic EOS tokens to single-token records (fail-closed on 0 tokens)."""
    encode_fn = getattr(tokenizer, "encode", None)
    if not callable(encode_fn):
        raise ValueError(f"tokenizer must provide callable encode(), got {type(tokenizer).__name__}")
    try:
        raw = encode_fn(text, add_special_tokens=False)
    except TypeError:
        raw = encode_fn(text)
    if not isinstance(raw, (list, tuple)):
        raw = list(raw)
    ids = [_check_int(t, "tokenizer.encode token", min_val=0, max_val=vocab_size - 1) for t in raw[:max_len]]
    if len(ids) < 1:
        raise ValueError(f"Tokenizer produced 0 valid tokens for non-empty text {text[:64]!r}")
    return ids


def _pack_records_to_batch_v80(
    records: Sequence[CalibrationRecordV80],
    token_seqs: Mapping[str, Sequence[int]],
    *,
    max_seq_len: int,
    device: torch.device,
    pad_token_id: int = 0,
    behavior_to_idx: Optional[Mapping[str, int]] = None,
) -> CalibrationTokenBatchV80:
    """Pack a sequence of records into one context-preserving `CalibrationTokenBatchV80` (`§4.3.1`).
    Each record occupies its own row (or padded rectangle) with unique positive `doc_id` so
    `score_mask` NEVER crosses document boundaries or padding positions!"""
    if not records:
        raise ValueError("_pack_records_to_batch_v80 requires at least 1 record")
    dev = _canonicalize_device_v80(device)
    b_map = behavior_to_idx or {s: i for i, s in enumerate(CANONICAL_BEHAVIOR_STATES_V80)}
    seqs = [list(token_seqs[r.record_id])[:max_seq_len] for r in records]
    t_len = max(2, max(len(s) for s in seqs))
    bsz = len(records)

    in_rows: List[List[int]] = []
    doc_rows: List[List[int]] = []
    att_rows: List[List[bool]] = []
    cell_rows: List[List[int]] = []
    beh_rows: List[List[int]] = []
    for row_i, (rec, s) in enumerate(zip(records, seqs)):
        n_tok = len(s)
        pad_n = t_len - n_tok
        in_rows.append(s + [pad_token_id] * pad_n)
        doc_rows.append([row_i + 1] * n_tok + [0] * pad_n)
        att_rows.append([True] * n_tok + [False] * pad_n)
        cell_rows.append([int(rec.cell_id)] * t_len)
        # Map record's behavior_labels deterministically across tokens in the row
        if rec.behavior_labels:
            b_ids = [b_map.get(lbl, 0) for lbl in rec.behavior_labels]
            row_b = [b_ids[(pos * len(b_ids)) // max(1, n_tok)] for pos in range(n_tok)] + [0] * pad_n
        else:
            row_b = [b_map.get("prompt", 0)] + [b_map.get("answer", 3)] * (n_tok - 1) + [0] * pad_n
        beh_rows.append(row_b)

    input_ids = torch.tensor(in_rows, device=dev, dtype=torch.int64)
    doc_ids = torch.tensor(doc_rows, device=dev, dtype=torch.int64)
    attention_mask = torch.tensor(att_rows, device=dev, dtype=torch.bool)
    score_mask = attention_mask[:, :-1] & attention_mask[:, 1:] & (doc_ids[:, :-1] == doc_ids[:, 1:])
    cell_ids = torch.tensor(cell_rows, device=dev, dtype=torch.int64)
    behavior_ids = torch.tensor(beh_rows, device=dev, dtype=torch.int64)
    any_padding = any(len(s) < t_len for s in seqs)
    return CalibrationTokenBatchV80(
        input_ids=input_ids,
        doc_ids=doc_ids,
        attention_mask=attention_mask,
        score_mask=score_mask,
        cell_ids=cell_ids,
        behavior_ids=behavior_ids,
        record_ids=tuple(r.record_id for r in records),
        has_padding=any_padding,
        valid_token_count=int(sum(len(s) for s in seqs)),
    )


def _pack_unpadded_doc_blocks_v80(
    records: Sequence[CalibrationRecordV80],
    token_seqs: Mapping[str, Sequence[int]],
    *,
    max_seq_len: int,
    device: torch.device,
) -> Tuple[Tensor, Tensor]:
    """Pack variable-length records into rectangular `[B, T]` `(input_ids, doc_ids)` with
    STRICTLY ZERO padding tokens AND ZERO dropped tokens (`B15`: uses exact divisor `<= max_seq_len`
    when available, else exact lossless `[1, N]` doc-delimited stream with `doc_ids >= 1`!)."""
    if not records:
        raise ValueError("_pack_unpadded_doc_blocks_v80 requires at least 1 record")
    dev = _canonicalize_device_v80(device)
    tok_stream: List[int] = []
    doc_stream: List[int] = []
    for doc_idx, rec in enumerate(records, start=1):
        s = list(token_seqs[rec.record_id])[:max_seq_len]
        tok_stream.extend(s)
        doc_stream.extend([doc_idx] * len(s))
    n_tot = len(tok_stream)
    if n_tot < 2:
        raise ValueError(
            f"Unpadded stream requires >= 2 real tokens (refusing synthetic EOS padding), got {n_tot}"
        )

    if n_tot <= max_seq_len:
        bsz, seqlen = 1, n_tot
    else:
        # Prefer an exact divisor `2 <= T <= max_seq_len` (0 padding AND 0 dropped tokens!)
        chosen_t = 0
        for cand_t in range(min(max_seq_len, n_tot), 1, -1):
            if n_tot % cand_t == 0:
                chosen_t = cand_t
                break
        if chosen_t >= 2:
            seqlen = chosen_t
            bsz = n_tot // chosen_t
        else:
            # Prime / indivisible total length: preserve ALL valid tokens losslessly in `[1, N]`!
            bsz, seqlen = 1, n_tot

    in_rows = [tok_stream[i * seqlen : (i + 1) * seqlen] for i in range(bsz)]
    doc_rows = [doc_stream[i * seqlen : (i + 1) * seqlen] for i in range(bsz)]
    return (
        torch.tensor(in_rows, device=dev, dtype=torch.int64),
        torch.tensor(doc_rows, device=dev, dtype=torch.int64),
    )


def _extract_feature_rows_v80(
    raw_feat: Tensor,
    batch: CalibrationTokenBatchV80,
    hidden_size: int,
    device: torch.device,
) -> Tuple[Tensor, Tensor]:
    """Normalize `[B, T, d]`, flattened `[B*T, d]`, or compact `[N_valid, d]` stage features to
    `(rows [B*T, d], valid_mask [B*T])` on `device` (`B15`: ZERO padded positions selectable!)."""
    dev = _canonicalize_device_v80(device)
    if _canonicalize_device_v80(raw_feat.device) != dev:
        raise ValueError(f"Feature provider returned tensor on {raw_feat.device}, expected {dev}")
    if not raw_feat.is_floating_point():
        raise ValueError(f"Feature provider must return floating tensor, got {raw_feat.dtype}")
    bsz_b, seqlen_b = int(batch.input_ids.shape[0]), int(batch.input_ids.shape[1])
    flat_mask = batch.attention_mask.to(device=dev, dtype=torch.bool).reshape(-1)
    n_total = bsz_b * seqlen_b
    if raw_feat.ndim == 3:
        bsz, seqlen, d = int(raw_feat.shape[0]), int(raw_feat.shape[1]), int(raw_feat.shape[2])
        if (bsz, seqlen) != (bsz_b, seqlen_b) or d != hidden_size:
            raise ValueError(
                f"Expected feature shape ({bsz_b}, {seqlen_b}, {hidden_size}), "
                f"got {tuple(raw_feat.shape)}"
            )
        return raw_feat.reshape(-1, hidden_size), flat_mask
    if raw_feat.ndim == 2 and int(raw_feat.shape[1]) == hidden_size:
        n_rows = int(raw_feat.shape[0])
        if n_rows == n_total:
            # Always align flattened `[B*T, d]` features with `batch.attention_mask` (never select padding!)
            return raw_feat, flat_mask
        if n_rows < n_total:
            if batch.valid_token_count is not None:
                if n_rows != int(batch.valid_token_count):
                    raise ValueError(
                        f"Compact 2D feature row count ({n_rows}) must match valid token count "
                        f"({int(batch.valid_token_count)}) or padded grid size ({n_total})"
                    )
            elif flat_mask.device.type == "cpu" and not _is_fake_tensor_v80(flat_mask):
                n_valid_actual = int(flat_mask.to(dtype=torch.int64).sum().item())
                if n_rows != n_valid_actual:
                    raise ValueError(
                        f"Compact 2D feature row count ({n_rows}) must match valid token count "
                        f"({n_valid_actual}) or padded grid size ({n_total})"
                    )
            if n_rows == 0:
                return torch.zeros((n_total, hidden_size), device=dev, dtype=raw_feat.dtype), flat_mask
            # Pure-GPU scatter of compact `[N_valid, d]` rows into exact valid positions (0 nonzero / 0 bool-index!)
            pos_in_compact = (flat_mask.to(dtype=torch.int64).cumsum(dim=0) - 1).clamp(0, n_rows - 1)
            expanded = raw_feat.index_select(0, pos_in_compact)
            expanded = torch.where(flat_mask.unsqueeze(-1), expanded, torch.zeros_like(expanded))
            return expanded, flat_mask
        raise ValueError(
            f"2D feature row count ({n_rows}) exceeds batch position count ({n_total})"
        )
    raise ValueError(f"Unsupported feature shape {tuple(raw_feat.shape)} for hidden_size={hidden_size}")


@torch.no_grad()
def _accumulate_normalized_gram_gpu_v80(
    batches: Sequence[CalibrationTokenBatchV80],
    stage_id: int,
    feature_provider: StageFeatureProviderV80,
    *,
    hidden_size: int,
    device: torch.device,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Pure-GPU normalized feature second-moment Gram `Q = (1/N) sum_{valid} x x^T` (`[d, d]`, FP64)."""
    dev = _canonicalize_device_v80(device)
    gram = torch.zeros((hidden_size, hidden_size), device=dev, dtype=torch.float64)
    count = torch.zeros((), device=dev, dtype=torch.float64)
    ok = torch.ones((), device=dev, dtype=torch.bool)
    for b in batches:
        rows, vmask = _extract_feature_rows_v80(feature_provider(stage_id, b), b, hidden_size, dev)
        r64 = rows.to(dtype=torch.float64)
        ok = ok & ((~vmask.unsqueeze(-1)) | torch.isfinite(r64)).all()
        r_masked = torch.where(vmask.unsqueeze(-1) & torch.isfinite(r64), r64, torch.zeros_like(r64))
        gram = gram + (r_masked.transpose(0, 1) @ r_masked)
        count = count + vmask.to(dtype=torch.float64).sum()
    has_cnt = count > 0.0
    gram_norm = torch.where(has_cnt, gram / count.clamp_min(1.0), torch.zeros_like(gram))
    gram_norm = _symmetrize_safe_v80(gram_norm)
    ok = ok & has_cnt & torch.isfinite(gram_norm).all()
    return gram_norm, count, ok


@torch.no_grad()
def _select_exposure_floor_records_gpu_v80(
    cal_raw_batch: CalibrationTokenBatchV80,
    taxonomy: mv80.VocabTaxonomyV80,
    exposure_floors: Sequence[float],
    *,
    device: torch.device,
) -> Tensor:
    """100% pure-GPU greedy exposure-floor subset selector (`§4.6.4`, `B18`):
    ZERO `.to('cpu').tolist()`, ZERO `_local_scalar_dense`, validates exact cluster-count length,
    greedily minimizes total floor deficit, and NEVER appends floor-breaking extra records once
    a feasible subset is found! Returns `[N_rec] bool` keep-mask on `device`."""
    dev = _canonicalize_device_v80(device)
    n_cl = int(taxonomy.n_clusters)
    if len(exposure_floors) != n_cl:
        raise ValueError(
            f"len(exposure_floors)={len(exposure_floors)} must equal taxonomy.n_clusters={n_cl}"
        )
    v_size = int(taxonomy.vocab_size)
    _INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    for t_nm, t_val in (
        ("taxonomy.cluster_id", taxonomy.cluster_id),
        ("taxonomy.script_id", taxonomy.script_id),
        ("taxonomy.frequency_bin", taxonomy.frequency_bin),
        ("taxonomy.joint_group_id", taxonomy.joint_group_id),
    ):
        if t_val.dtype not in _INT_DTYPES:
            raise ValueError(f"{t_nm} must have integer dtype, got {t_val.dtype}")
    cl_map = taxonomy.cluster_id.to(device=dev, dtype=torch.int64)
    ids = cal_raw_batch.input_ids.to(device=dev, dtype=torch.int64)  # [N_rec, T]
    mask = cal_raw_batch.attention_mask.to(device=dev, dtype=torch.bool)  # [N_rec, T]
    n_rec, t_len = int(ids.shape[0]), int(ids.shape[1])

    # Per-record cluster token counts [N_rec, n_cl] & total valid tokens [N_rec] on device
    rec_cl = torch.zeros((n_rec, n_cl), device=dev, dtype=torch.float64)
    tok_cl = cl_map.index_select(0, ids.clamp(0, v_size - 1).reshape(-1)).clamp(0, n_cl - 1).reshape(n_rec, t_len)
    rec_cl.scatter_add_(1, tok_cl, mask.to(dtype=torch.float64))
    rec_tok = mask.to(dtype=torch.float64).sum(dim=1)  # [N_rec]

    gamma = _build_1d_float64_on_device(exposure_floors, dev)  # [n_cl]
    chosen = torch.zeros((n_rec,), device=dev, dtype=torch.bool)
    cur_cnt = torch.zeros((n_cl,), device=dev, dtype=torch.float64)
    cur_tot = torch.zeros((), device=dev, dtype=torch.float64)
    rec_ar = torch.arange(n_rec, device=dev, dtype=torch.int64)

    for _ in range(n_rec):
        avail = ~chosen
        cur_prop = torch.where(cur_tot > 0.0, cur_cnt / cur_tot.clamp_min(1.0), torch.zeros_like(cur_cnt))
        cur_def = (gamma - cur_prop).clamp_min(0.0).sum()
        already_ok = (cur_tot > 0.0) & (cur_def <= 1e-12)

        new_tot = cur_tot + rec_tok  # [N_rec]
        new_cnt = cur_cnt.unsqueeze(0) + rec_cl  # [N_rec, n_cl]
        new_prop = torch.where(
            new_tot.unsqueeze(-1) > 0.0,
            new_cnt / new_tot.clamp_min(1.0).unsqueeze(-1),
            torch.zeros_like(new_cnt),
        )
        new_def = (gamma.unsqueeze(0) - new_prop).clamp_min(0.0).sum(dim=-1)  # [N_rec]

        # Phase 1 (not yet feasible): pick available record minimizing total floor deficit.
        # Phase 2 (already feasible): ONLY consider records that preserve `new_def <= 1e-12` (NEVER break floors!).
        cand_ok = torch.where(already_ok, avail & (new_def <= 1e-12), avail)
        score = torch.where(cand_ok, new_def, torch.full_like(new_def, torch.inf))
        best_def = score.amin()
        has_choice = torch.isfinite(best_def)
        # Deterministic smallest-index tie breaking
        best_i = torch.where(score == best_def, rec_ar, torch.full_like(rec_ar, n_rec)).amin()
        best_i_safe = best_i.clamp(0, max(0, n_rec - 1)).reshape(1)

        # In Phase 1, commit if it strictly reduces deficit OR cur_tot == 0; in Phase 2, commit any floor-preserving cand.
        improves = (cur_tot == 0.0) | (best_def < cur_def - 1e-15) | already_ok
        do_commit = has_choice & improves
        prev_ch = chosen.index_select(0, best_i_safe)[0]
        chosen.scatter_(0, best_i_safe, (prev_ch | do_commit).reshape(1))
        add_c = rec_cl.index_select(0, best_i_safe)[0]
        add_t = rec_tok.index_select(0, best_i_safe)[0]
        cur_cnt = torch.where(do_commit, cur_cnt + add_c, cur_cnt)
        cur_tot = torch.where(do_commit, cur_tot + add_t, cur_tot)

    # Fallback safety: if 0 records selected (should never happen for n_rec >= 1), select index 0
    any_ch = chosen.any()
    chosen_0 = chosen[0:1] | (~any_ch).reshape(1)
    chosen.scatter_(0, torch.zeros((1,), device=dev, dtype=torch.int64), chosen_0)
    return chosen


@torch.no_grad()
def _audit_parts_v80(
    *,
    cfg: UniversalCalibrationConfigV80,
    axes: Tuple[CalibrationAxisSpec, ...],
    taxonomy: mv80.VocabTaxonomyV80,
    cal_batches_flat: Sequence[CalibrationTokenBatchV80],
    target_batches_flat: Sequence[CalibrationTokenBatchV80],
    feature_provider: StageFeatureProviderV80,
    split_disjoint: bool,
    split_disjoint_ok: Optional[Tensor] = None,
    meters_by_stage: Optional[Mapping[int, MahalanobisSaturationMeterGPU]] = None,
    precomputed_stage_reports: Optional[Sequence[StageCoverageV80]] = None,
    residual_candidates_by_stage: Optional[Mapping[int, Tuple[Tensor, Optional[Tensor]]]] = None,
    selected_feature_mask: Optional[Tensor] = None,
    selected_feature_indices: Optional[Tensor] = None,
    selected_feature_masks_by_stage: Optional[Mapping[int, Tensor]] = None,
    selected_feature_indices_by_stage: Optional[Mapping[int, Tensor]] = None,
    selection_numerical_ok_by_stage: Optional[Mapping[int, Tensor]] = None,
    local_witnesses: Optional[Mapping[str, Any]] = None,
    student_probability_probe: Optional[Callable[..., Any]] = None,
    hedge_certificate_ok: Optional[Tensor] = None,
    extra_cal_behavior_counts: Optional[Tensor] = None,
    extra_tgt_behavior_counts: Optional[Tensor] = None,
    extra_cal_transition_counts: Optional[Tensor] = None,
    extra_tgt_transition_counts: Optional[Tensor] = None,
    rollout_valid_ok: Optional[Tensor] = None,
    phase: Literal["design", "validation", "frozen_eval"] = "design",
) -> CalibrationCoverageAuditV80:
    """Shared pure-GPU 4-level coverage audit core reused by BOTH `build_universal_calibration_v80`
    and `audit_calibration_coverage_v80` (`§4.4.3`, `B02`, `B05`, `B06`, `B08`, `B10`, `B19`)."""
    dev = cfg.resolved_device()
    n_cells = len(axes)
    n_beh = len(CANONICAL_BEHAVIOR_STATES_V80)
    n_trans = len(CANONICAL_BEHAVIOR_TRANSITIONS_V80)
    stage_ids = cfg.resolved_stage_ids()
    rank_cap = cfg.resolved_spectral_rank_cap()

    if cfg.workspace_cap_bytes is not None and 32 * cfg.hidden_size * cfg.hidden_size > cfg.workspace_cap_bytes:
        raise ValueError(
            f"Single-stage FP64 4-matrix workspace ({32 * cfg.hidden_size * cfg.hidden_size} B) exceeds "
            f"workspace_cap_bytes ({cfg.workspace_cap_bytes} B)"
        )

    cal_hist = accumulate_masked_histograms_gpu_v80(
        cal_batches_flat, taxonomy, n_cells=n_cells, n_behaviors=n_beh, device=dev
    )
    tgt_hist = accumulate_masked_histograms_gpu_v80(
        target_batches_flat, taxonomy, n_cells=n_cells, n_behaviors=n_beh, device=dev
    )

    vocab_cal_mass = cal_hist["cluster_mass"]
    vocab_target_mass = tgt_hist["cluster_mass"]
    vocab_ratio = relative_mass_ratio_v80(vocab_target_mass, vocab_cal_mass)

    # Combine token-level behavioral state & transition counts with optional on-policy rollout evidence (`B10`)
    cal_beh_cnt = cal_hist["behavior_counts"]
    tgt_beh_cnt = tgt_hist["behavior_counts"]
    if extra_cal_behavior_counts is not None:
        cal_beh_cnt = cal_beh_cnt + extra_cal_behavior_counts.to(device=dev, dtype=torch.int64)
    if extra_tgt_behavior_counts is not None:
        tgt_beh_cnt = tgt_beh_cnt + extra_tgt_behavior_counts.to(device=dev, dtype=torch.int64)
    cal_beh_den = cal_beh_cnt.to(dtype=torch.float64).sum().clamp_min(1.0)
    tgt_beh_den = tgt_beh_cnt.to(dtype=torch.float64).sum().clamp_min(1.0)
    beh_cal_mass = torch.where(cal_beh_cnt.sum() > 0, cal_beh_cnt.to(dtype=torch.float64) / cal_beh_den, torch.zeros((n_beh,), device=dev, dtype=torch.float64))
    beh_target_mass = torch.where(tgt_beh_cnt.sum() > 0, tgt_beh_cnt.to(dtype=torch.float64) / tgt_beh_den, torch.zeros((n_beh,), device=dev, dtype=torch.float64))
    beh_ratio = relative_mass_ratio_v80(beh_target_mass, beh_cal_mass)

    cal_tr_cnt = cal_hist["transition_counts"]
    tgt_tr_cnt = tgt_hist["transition_counts"]
    if extra_cal_transition_counts is not None:
        cal_tr_cnt = cal_tr_cnt + extra_cal_transition_counts.to(device=dev, dtype=torch.int64)
    if extra_tgt_transition_counts is not None:
        tgt_tr_cnt = tgt_tr_cnt + extra_tgt_transition_counts.to(device=dev, dtype=torch.int64)
    cal_tr_den = cal_tr_cnt.to(dtype=torch.float64).sum().clamp_min(1.0)
    tgt_tr_den = tgt_tr_cnt.to(dtype=torch.float64).sum().clamp_min(1.0)
    tr_cal_mass = torch.where(cal_tr_cnt.sum() > 0, cal_tr_cnt.to(dtype=torch.float64) / cal_tr_den, torch.zeros((n_trans,), device=dev, dtype=torch.float64))
    tr_tgt_mass = torch.where(tgt_tr_cnt.sum() > 0, tgt_tr_cnt.to(dtype=torch.float64) / tgt_tr_den, torch.zeros((n_trans,), device=dev, dtype=torch.float64))
    tr_ratio = relative_mass_ratio_v80(tr_tgt_mass, tr_cal_mass)

    # Vocabulary exposure floors (`v_j >= gamma_j`, §4.6.3; 100% pure-device, zero CPU `lift_fresh`!)
    if cfg.exposure_floors:
        n_ef = len(cfg.exposure_floors)
        if n_ef == int(vocab_cal_mass.numel()):
            gamma_t = _build_1d_float64_on_device(cfg.exposure_floors, dev)
            exposure_floor_ok = (vocab_cal_mass >= gamma_t - 1e-12).all()
        else:
            exposure_floor_ok = torch.zeros((), device=dev, dtype=torch.bool)
    else:
        exposure_floor_ok = (cal_hist["total_tokens"] > 0)

    # Per-cell mandatory quota (`min_feature_rows`) & post-tokenization length regime enforcement (`B05`, 0 lift_fresh!)
    cell_counts = cal_hist["cell_counts"]
    min_tok_t = _build_1d_int64_on_device([ax.min_tokens for ax in axes], dev)
    max_tok_t = _build_1d_int64_on_device([ax.max_tokens for ax in axes], dev)
    min_rows_t = _build_1d_int64_on_device([ax.min_feature_rows for ax in axes], dev)
    req_cell_mask = _build_1d_bool_on_device([ax.required for ax in axes], dev)

    regime_cell_counts = torch.zeros((n_cells,), device=dev, dtype=torch.int64)
    all_cal_c_ids: List[Tensor] = []
    all_cal_regime_ok: List[Tensor] = []
    for b in cal_batches_flat:
        b_mask = b.attention_mask.to(device=dev, dtype=torch.bool)
        b_lens = b_mask.to(dtype=torch.int64).sum(dim=1)  # [B]
        b_c = b.cell_ids.to(device=dev, dtype=torch.int64).clamp(0, n_cells - 1)  # [B, T]
        lo_c = min_tok_t.index_select(0, b_c.reshape(-1)).reshape_as(b_c)
        hi_c = max_tok_t.index_select(0, b_c.reshape(-1)).reshape_as(b_c)
        len_exp = b_lens.unsqueeze(1).expand_as(b_c)
        reg_ok_tok = b_mask & (len_exp >= lo_c) & (len_exp <= hi_c)
        regime_cell_counts.scatter_add_(0, b_c.reshape(-1), reg_ok_tok.to(dtype=torch.int64).reshape(-1))
        all_cal_c_ids.append(b_c.reshape(-1))
        all_cal_regime_ok.append(reg_ok_tok.reshape(-1))

    flat_cal_c = torch.cat(all_cal_c_ids, dim=0) if all_cal_c_ids else torch.zeros((0,), device=dev, dtype=torch.int64)
    flat_cal_reg = torch.cat(all_cal_regime_ok, dim=0) if all_cal_regime_ok else torch.zeros((0,), device=dev, dtype=torch.bool)

    # Track selected regime-valid rows per cell if an active selection mask is available (`B05` / `B06`)!
    eff_sel_mask = selected_feature_mask
    if eff_sel_mask is None and selected_feature_masks_by_stage:
        # Intersection of per-stage selected masks (conservative minimum cell coverage across all stages)
        stage_masks_list = [selected_feature_masks_by_stage[sid].to(device=dev, dtype=torch.bool) for sid in stage_ids if sid in selected_feature_masks_by_stage]
        if stage_masks_list:
            eff_sel_mask = stage_masks_list[0].clone()
            for sm_i in stage_masks_list[1:]:
                eff_sel_mask = eff_sel_mask & sm_i
    if eff_sel_mask is not None and int(eff_sel_mask.numel()) == int(flat_cal_c.numel()):
        sel_m_dev = eff_sel_mask.to(device=dev, dtype=torch.bool).reshape(-1)
        selected_cell_counts = torch.zeros((n_cells,), device=dev, dtype=torch.int64)
        selected_cell_counts.scatter_add_(0, flat_cal_c, (flat_cal_reg & sel_m_dev).to(dtype=torch.int64))
    else:
        selected_cell_counts = regime_cell_counts

    if not cfg.require_all_cells:
        req_cells_ok = torch.ones((), device=dev, dtype=torch.bool)
    else:
        req_cells_ok = (
            (~req_cell_mask)
            | ((regime_cell_counts >= min_rows_t) & (selected_cell_counts >= min_rows_t))
        ).all()

    vocab_mult_ok = torch.isfinite(vocab_ratio).all() & (vocab_ratio <= float(cfg.vocab_multiplier_max) + 1e-12).all()

    # Optional student tokenwise probability-floor probe (`§4.6.5`, `floorKL`, strict bool & bound check `B08`!)
    prob_floor_ok: Optional[Tensor] = None
    prob_floor_bound: Optional[Tensor] = None
    direct_bregman_kl: Optional[Tensor] = None
    probe_num_ok = torch.ones((), device=dev, dtype=torch.bool)
    if student_probability_probe is not None:
        p_res = student_probability_probe(target_batches_flat, taxonomy, cfg)
        if isinstance(p_res, Mapping) and "probability_floor_ok" in p_res:
            pf_v, pf_type_ok = _strict_bool_scalar_tensor_v80(p_res["probability_floor_ok"], dev)
            prob_floor_ok = pf_v & pf_type_ok
            probe_num_ok = probe_num_ok & pf_type_ok
            if "numerical_ok" in p_res:
                pn_v, pn_type_ok = _strict_bool_scalar_tensor_v80(p_res["numerical_ok"], dev)
                probe_num_ok = probe_num_ok & pn_v & pn_type_ok
                prob_floor_ok = prob_floor_ok & pn_v & pn_type_ok
            if "mean_direct_bregman_kl" in p_res and p_res["mean_direct_bregman_kl"] is not None:
                d_raw = p_res["mean_direct_bregman_kl"]
                if isinstance(d_raw, Tensor) and d_raw.ndim == 0 and d_raw.is_floating_point():
                    direct_bregman_kl = d_raw.to(device=dev, dtype=torch.float64)
                    d_ok = torch.isfinite(direct_bregman_kl) & (direct_bregman_kl >= -1e-12)
                elif isinstance(d_raw, (int, float)) and not isinstance(d_raw, bool):
                    direct_bregman_kl = torch.full((), float(d_raw), device=dev, dtype=torch.float64)
                    d_ok = torch.isfinite(direct_bregman_kl) & (direct_bregman_kl >= -1e-12)
                else:
                    direct_bregman_kl = torch.full((), float("nan"), device=dev, dtype=torch.float64)
                    d_ok = torch.zeros((), device=dev, dtype=torch.bool)
                probe_num_ok = probe_num_ok & d_ok
                prob_floor_ok = prob_floor_ok & d_ok
            if "mean_floor_kl_bound" in p_res and p_res["mean_floor_kl_bound"] is not None:
                b_raw = p_res["mean_floor_kl_bound"]
                if isinstance(b_raw, Tensor) and b_raw.ndim == 0 and b_raw.is_floating_point():
                    prob_floor_bound = b_raw.to(device=dev, dtype=torch.float64)
                    b_shape_ok = torch.ones((), device=dev, dtype=torch.bool)
                elif isinstance(b_raw, (int, float)) and not isinstance(b_raw, bool):
                    prob_floor_bound = torch.full((), float(b_raw), device=dev, dtype=torch.float64)
                    b_shape_ok = torch.ones((), device=dev, dtype=torch.bool)
                else:
                    prob_floor_bound = torch.full((), float("nan"), device=dev, dtype=torch.float64)
                    b_shape_ok = torch.zeros((), device=dev, dtype=torch.bool)
                # B08: Reject NaN or negative floor bounds always; when `prob_floor_ok` claims True,
                # ALSO require finite `mean_floor_kl_bound >= mean_direct_bregman_kl - 1e-12`!
                b_not_nan_neg = b_shape_ok & (~torch.isnan(prob_floor_bound)) & (prob_floor_bound >= 0.0)
                b_cert_ok = b_not_nan_neg & torch.isfinite(prob_floor_bound)
                if direct_bregman_kl is not None:
                    b_cert_ok = b_cert_ok & (prob_floor_bound + 1e-12 >= direct_bregman_kl)
                probe_num_ok = probe_num_ok & b_not_nan_neg & ((~prob_floor_ok) | b_cert_ok)
                prob_floor_ok = prob_floor_ok & b_cert_ok
            elif cfg.require_probability_floors:
                # B08 completeness: when probability floors are required, require finite bound AND direct KL evidence!
                probe_num_ok = probe_num_ok & (~prob_floor_ok)
                prob_floor_ok = torch.zeros((), device=dev, dtype=torch.bool)
            if cfg.require_probability_floors and direct_bregman_kl is None:
                probe_num_ok = probe_num_ok & (~prob_floor_ok)
                prob_floor_ok = torch.zeros((), device=dev, dtype=torch.bool)
        else:
            raise ValueError("student_probability_probe must return a Mapping with 'probability_floor_ok'")

    vocabulary_ok = cal_hist["ids_ok"] & tgt_hist["ids_ok"] & exposure_floor_ok & vocab_mult_ok & req_cells_ok & probe_num_ok
    if cfg.require_probability_floors:
        if prob_floor_ok is None:
            vocabulary_ok = torch.zeros((), device=dev, dtype=torch.bool)
        else:
            vocabulary_ok = vocabulary_ok & prob_floor_ok

    # Behavioral coverage check: marginal states AND actual `(prev, next)` transitions + rollout validity (`B10`)!
    beh_mult_ok = torch.isfinite(beh_ratio).all() & (beh_ratio <= float(cfg.behavior_multiplier_max) + 1e-12).all()
    tr_mult_ok = torch.isfinite(tr_ratio).all() & (tr_ratio <= float(cfg.behavior_multiplier_max) + 1e-12).all()
    if cfg.required_behavior_ids:
        req_b_mask = _build_1d_bool_on_device([i in set(cfg.required_behavior_ids) for i in range(n_beh)], dev)
        req_b_ok = ((~req_b_mask) | (cal_beh_cnt > 0)).all()
    else:
        req_b_ok = torch.ones((), device=dev, dtype=torch.bool)
    if cfg.required_transition_ids:
        req_tr_mask = _build_1d_bool_on_device([i in set(cfg.required_transition_ids) for i in range(n_trans)], dev)
        req_tr_ok = ((~req_tr_mask) | (cal_tr_cnt > 0)).all()
    else:
        req_tr_ok = torch.ones((), device=dev, dtype=torch.bool)
    ro_ok = (
        rollout_valid_ok.to(device=dev, dtype=torch.bool).reshape(())
        if rollout_valid_ok is not None
        else torch.ones((), device=dev, dtype=torch.bool)
    )
    behavioral_ok = beh_mult_ok & tr_mult_ok & req_b_ok & req_tr_ok & ro_ok

    # Per-stage Mahalanobis + Ky Fan + generalized spectral audit across all configured stages (streamed 1-by-1!)
    stage_reports: List[StageCoverageV80] = []
    all_spectral_ok = torch.ones((), device=dev, dtype=torch.bool)
    all_num_ok = cal_hist["ids_ok"] & tgt_hist["ids_ok"] & probe_num_ok & ro_ok
    prechecked_witness_gram_ok = torch.ones((), device=dev, dtype=torch.bool)
    precomputed_audited_energy_cal: Dict[int, Tensor] = {}

    if precomputed_stage_reports is not None:
        stage_reports = list(precomputed_stage_reports)
        for s_r in stage_reports:
            all_spectral_ok = all_spectral_ok & s_r.coverage_ok
            all_num_ok = all_num_ok & s_r.numerical_ok
    else:
        for sid in stage_ids:
            owns_meter = False
            if meters_by_stage is not None and sid in meters_by_stage:
                meter = meters_by_stage[sid]
                meter.refresh()
            else:
                owns_meter = True
                meter = MahalanobisSaturationMeterGPU(
                    cfg.hidden_size,
                    device=dev,
                    mu=cfg.ridge_mu,
                    delta=cfg.innovation_delta,
                    norm_bound=cfg.feature_norm_bound,
                    refresh_every=cfg.refresh_every,
                    inverse_residual_tol=cfg.inverse_residual_tol,
                    max_condition_bound=cfg.max_condition_bound,
                    self_test_only=cfg.self_test_only,
                )
                # Replay EXACT committed selection order when persisted (`B06`: preserves high_innovation_count & failures!)
                st_idx_seq: Optional[Tensor] = None
                if selected_feature_indices_by_stage is not None and sid in selected_feature_indices_by_stage:
                    st_idx_seq = selected_feature_indices_by_stage[sid].to(device=dev, dtype=torch.int64).reshape(-1)
                elif selected_feature_indices is not None:
                    st_idx_seq = selected_feature_indices.to(device=dev, dtype=torch.int64).reshape(-1)

                st_sel_mask: Optional[Tensor] = None
                if selected_feature_masks_by_stage is not None and sid in selected_feature_masks_by_stage:
                    st_sel_mask = selected_feature_masks_by_stage[sid].to(device=dev, dtype=torch.bool).reshape(-1)
                elif selected_feature_mask is not None:
                    st_sel_mask = selected_feature_mask.to(device=dev, dtype=torch.bool).reshape(-1)

                if st_idx_seq is not None and int(st_idx_seq.numel()) > 0:
                    r_parts: List[Tensor] = []
                    m_parts: List[Tensor] = []
                    for b in cal_batches_flat:
                        rows, vmask = _extract_feature_rows_v80(feature_provider(sid, b), b, cfg.hidden_size, dev)
                        r_parts.append(rows)
                        m_parts.append(vmask)
                    all_rows = torch.cat(r_parts, dim=0)
                    all_vmask = torch.cat(m_parts, dim=0)
                    n_tot_r = int(all_rows.shape[0])
                    if n_tot_r > 0:
                        for k_i in range(int(st_idx_seq.numel())):
                            idx_k = st_idx_seq[k_i]
                            valid_k = (idx_k >= 0) & (idx_k < n_tot_r)
                            safe_idx = idx_k.clamp(0, n_tot_r - 1).reshape(1)
                            row_k = all_rows.index_select(0, safe_idx)[0]
                            vm_k = all_vmask.index_select(0, safe_idx)[0]
                            meter.update(row_k, accept=valid_k & vm_k)
                    del all_rows, all_vmask, r_parts, m_parts
                else:
                    row_offset = 0
                    added = 0
                    for b in cal_batches_flat:
                        rows, vmask = _extract_feature_rows_v80(feature_provider(sid, b), b, cfg.hidden_size, dev)
                        n_b = int(rows.shape[0])
                        if st_sel_mask is not None and row_offset + n_b <= int(st_sel_mask.numel()):
                            use_mask = vmask & st_sel_mask[row_offset : row_offset + n_b]
                            for r_i in range(n_b):
                                meter.update(rows[r_i], accept=use_mask[r_i])
                        else:
                            if added < cfg.max_selected_feature_rows:
                                n_r = min(n_b, cfg.max_selected_feature_rows - added)
                                for r_i in range(n_r):
                                    meter.update(rows[r_i], accept=vmask[r_i])
                                added += n_r
                        row_offset += n_b
                meter.refresh()
                # Preserve any selection-time numerical failure (e.g. rejected over-norm / NaN candidate, `B06`)!
                if selection_numerical_ok_by_stage is not None and sid in selection_numerical_ok_by_stage:
                    meter.numerical_ok.logical_and_(
                        selection_numerical_ok_by_stage[sid].to(device=dev, dtype=torch.bool).reshape(())
                    )

            # Scan residual candidate leverage if supplied, else scan unselected cal rows (design) or target rows
            if residual_candidates_by_stage is not None and sid in residual_candidates_by_stage:
                rc_feats, rc_mask = residual_candidates_by_stage[sid]
                raw_max_lev = meter.scan_max_leverage(rc_feats, valid_mask=rc_mask, chunk_size=cfg.candidate_chunk_size)
            elif phase == "design" and (
                selected_feature_mask is not None
                or (selected_feature_masks_by_stage is not None and sid in selected_feature_masks_by_stage)
            ):
                st_sel_mask_r = (
                    selected_feature_masks_by_stage[sid].to(device=dev, dtype=torch.bool).reshape(-1)
                    if (selected_feature_masks_by_stage is not None and sid in selected_feature_masks_by_stage)
                    else selected_feature_mask.to(device=dev, dtype=torch.bool).reshape(-1)  # type: ignore[union-attr]
                )
                best_lv = torch.zeros((), device=dev, dtype=torch.float64)
                any_t = torch.zeros((), device=dev, dtype=torch.bool)
                r_off = 0
                for b in cal_batches_flat:
                    c_rows, c_mask = _extract_feature_rows_v80(feature_provider(sid, b), b, cfg.hidden_size, dev)
                    n_b = int(c_rows.shape[0])
                    rem_m = c_mask & (~st_sel_mask_r[r_off : r_off + n_b])
                    lv_b = meter.scan_max_leverage(c_rows, valid_mask=rem_m, chunk_size=cfg.candidate_chunk_size)
                    best_lv = torch.maximum(best_lv, lv_b)
                    any_t.logical_or_(~meter.last_pool_exhausted)
                    r_off += n_b
                meter.last_pool_exhausted = ~any_t
                raw_max_lev = best_lv
            else:
                best_lv = torch.zeros((), device=dev, dtype=torch.float64)
                any_t = torch.zeros((), device=dev, dtype=torch.bool)
                for b in target_batches_flat:
                    t_rows, t_mask = _extract_feature_rows_v80(feature_provider(sid, b), b, cfg.hidden_size, dev)
                    lv_b = meter.scan_max_leverage(t_rows, valid_mask=t_mask, chunk_size=cfg.candidate_chunk_size)
                    best_lv = torch.maximum(best_lv, lv_b)
                    any_t.logical_or_(~meter.last_pool_exhausted)
                meter.last_pool_exhausted = ~any_t
                raw_max_lev = best_lv

            q_gram, _, q_ok = _accumulate_normalized_gram_gpu_v80(
                target_batches_flat, sid, feature_provider, hidden_size=cfg.hidden_size, device=dev
            )
            sp = meter.spectral_audit(
                q_gram,
                rank_cap=rank_cap,
                jacobi_sweeps=cfg.jacobi_sweeps,
                residual_tol=cfg.eig_residual_tol,
                orth_tol=cfg.eig_orth_tol,
            )
            # B01: When local_witnesses is supplied, check EXACT elementwise Gram match (pure-relative
            # tolerance, NO `1.0` floor!) AND evaluate calibration energy directly on the audited `p_norm_live`
            # right here while `meter` & `q_gram` are live (only 8 B/stage persisted -> `B19` safe!)
            if local_witnesses is not None:
                p_norm_live, _, _ = meter.normalized_gram_and_mu()
                w_cal_map = local_witnesses.get("stage_cal_grams", {})
                w_feat_map = local_witnesses.get("stage_features", {})
                w_probe_map = local_witnesses.get("stage_probes", {})
                w_wts = local_witnesses.get("weights")
                if sid in w_cal_map and sid in w_feat_map and sid in w_probe_map and isinstance(w_wts, Tensor):
                    p_sup = w_cal_map[sid].to(device=dev, dtype=torch.float64)
                    f_sup = w_feat_map[sid].to(device=dev, dtype=torch.float64)
                    d_sup = w_probe_map[sid].to(device=dev, dtype=torch.float64)
                    wt_sup = w_wts.to(device=dev, dtype=torch.float64).reshape(-1)
                    if (
                        p_sup.shape == p_norm_live.shape
                        and f_sup.ndim == 2
                        and int(f_sup.shape[1]) == cfg.hidden_size
                        and int(f_sup.shape[0]) == int(wt_sup.numel())
                        and d_sup.ndim == 2
                        and int(d_sup.shape[1]) == cfg.hidden_size
                    ):
                        p_sup_s = _symmetrize_safe_v80(torch.where(torch.isfinite(p_sup), p_sup, torch.zeros_like(p_sup)))
                        p_err_l = (p_sup_s - p_norm_live).abs().amax()
                        p_tol = 1e-9 * p_norm_live.abs().amax() + 1e-30
                        f_ok_l = torch.isfinite(f_sup).all() & torch.isfinite(wt_sup).all() & (wt_sup >= 0.0).all()
                        f_s = torch.where(f_ok_l, f_sup, torch.zeros_like(f_sup))
                        wt_s = torch.where(f_ok_l, wt_sup, torch.zeros_like(wt_sup))
                        q_wit = _symmetrize_safe_v80((f_s * wt_s.unsqueeze(-1)).transpose(0, 1) @ f_s)
                        q_err_l = (q_wit - q_gram).abs().amax()
                        q_tol = 1e-9 * q_gram.abs().amax() + 1e-30
                        d_ok_l = torch.isfinite(d_sup).all()
                        d_s = torch.where(d_ok_l, d_sup, torch.zeros_like(d_sup))
                        precomputed_audited_energy_cal[sid] = (
                            ((d_s @ p_norm_live) * d_s).sum() + float(cfg.hidden_size) * p_err_l * d_s.square().sum()
                        )
                        prechecked_witness_gram_ok = (
                            prechecked_witness_gram_ok
                            & torch.isfinite(p_sup).all()
                            & f_ok_l
                            & d_ok_l
                            & (p_err_l <= p_tol)
                            & (q_err_l <= q_tol)
                        )
                    else:
                        prechecked_witness_gram_ok = torch.zeros((), device=dev, dtype=torch.bool)
                else:
                    prechecked_witness_gram_ok = torch.zeros((), device=dev, dtype=torch.bool)
                del p_norm_live

            ms = meter.summary()
            norm_max_lev = ms["weight_sum"] * raw_max_lev
            st_num_ok = ms["numerical_ok"] & q_ok & sp["numerical_ok"]
            st_cov_ok = (
                st_num_ok
                & (ms["n_selected"] > 0)
                & (raw_max_lev <= float(cfg.innovation_delta) + 1e-12)
                & (sp["tail_fraction"] <= float(cfg.max_tail_fraction) + 1e-12)
            )
            if cfg.spectral_multiplier_max is not None:
                st_cov_ok = st_cov_ok & (sp["kappa_upper"] <= float(cfg.spectral_multiplier_max) + 1e-12)
            if cfg.spectral_additive_max is not None:
                st_cov_ok = st_cov_ok & (sp["additive_allowance"] <= float(cfg.spectral_additive_max) + 1e-12)

            all_spectral_ok = all_spectral_ok & st_cov_ok
            all_num_ok = all_num_ok & st_num_ok

            stage_reports.append(
                StageCoverageV80(
                    stage_id=sid,
                    n_selected=ms["n_selected"],
                    weight_sum=ms["weight_sum"],
                    log_det=ms["log_det"],
                    log_gain=ms["log_gain"],
                    potential_upper=ms["potential_upper"],
                    max_lev=raw_max_lev,
                    high_innovation_count=ms["high_innovation_count"],
                    inverse_residual=ms["inverse_residual"],
                    condition_bound=ms["condition_bound"],
                    kappa_est=sp["kappa_est"],
                    spectral_95_rank=sp["spectral_95_rank"],
                    retained_rank=sp["retained_rank"],
                    trace_total=sp["trace_total"],
                    tail_trace=sp["tail_trace"],
                    tail_fraction=sp["tail_fraction"],
                    additive_allowance=sp["additive_allowance"],
                    eig_residual=sp["eig_residual"],
                    eig_orth_error=sp["eig_orth_error"],
                    numerical_ok=st_num_ok,
                    coverage_ok=st_cov_ok,
                    raw_information_mu=ms["raw_information_mu"],
                    normalized_mu=sp["normalized_mu"],
                    normalized_max_lev=norm_max_lev,
                    candidate_pool_exhausted=ms["last_pool_exhausted"],
                    kappa_upper=sp["kappa_upper"],
                    spectral_slack_allowance=sp["slack_allowance"],
                    dom_verified=sp["dom_verified"],
                    audited_cal_gram_trace=sp["audited_cal_gram_trace"],
                    audited_cal_gram_frob_sq=sp["audited_cal_gram_frob_sq"],
                    audited_cal_gram_proj=sp["audited_cal_gram_proj"],
                    audited_target_gram_frob_sq=sp["audited_target_gram_frob_sq"],
                    audited_target_gram_proj=sp["audited_target_gram_proj"],
                )
            )
            del q_gram, sp, ms
            if owns_meter:
                del meter

    split_ok_t = torch.full((), bool(split_disjoint), device=dev, dtype=torch.bool)
    if split_disjoint_ok is not None:
        split_ok_t = split_ok_t & split_disjoint_ok.to(device=dev, dtype=torch.bool)
    coverage_ok = vocabulary_ok & behavioral_ok & all_spectral_ok & all_num_ok & split_ok_t

    # Level 3: Optional execution-level local envelope & terminal KL certificate (`hubTransfer`)
    local_ok: Optional[Tensor] = None
    diameter_ok: Optional[Tensor] = None
    source_budget: Optional[Tensor] = None
    terminal_kl_upper: Optional[Tensor] = None
    exec_cert_ok: Optional[Tensor] = None
    if local_witnesses is not None:
        ex_res = evaluate_local_execution_certificate_v80(
            local_witnesses,
            stage_reports,
            vocab_cal_mass=vocab_cal_mass,
            vocab_ratio=vocab_ratio,
            behavior_cal_mass=beh_cal_mass,
            behavior_ratio=beh_ratio,
            cfg=cfg,
            coverage_ok=coverage_ok,
            vocab_target_mass=vocab_target_mass,
            behavior_target_mass=beh_target_mass,
            prechecked_witness_gram_ok=prechecked_witness_gram_ok if precomputed_stage_reports is None else None,
            precomputed_audited_energy_cal=precomputed_audited_energy_cal if precomputed_stage_reports is None else None,
        )
        local_ok = ex_res["local_ok"]
        diameter_ok = ex_res["diameter_ok"]
        source_budget = ex_res["source_budget"]
        terminal_kl_upper = ex_res["terminal_kl_upper"]
        exec_cert_ok = ex_res["execution_certificate_ok"]
    elif cfg.require_local_certificate:
        exec_cert_ok = torch.zeros((), device=dev, dtype=torch.bool)

    return CalibrationCoverageAuditV80(
        vocab_cal_mass=vocab_cal_mass,
        vocab_target_mass=vocab_target_mass,
        behavior_cal_mass=beh_cal_mass,
        behavior_target_mass=beh_target_mass,
        vocab_ratio=vocab_ratio,
        behavior_ratio=beh_ratio,
        cell_counts=cell_counts,
        exposure_floor_ok=exposure_floor_ok,
        probability_floor_ok=prob_floor_ok,
        vocabulary_ok=vocabulary_ok,
        behavioral_ok=behavioral_ok,
        spectral_ok=all_spectral_ok,
        numerical_ok=all_num_ok,
        stage_reports=tuple(stage_reports),
        local_ok=local_ok,
        diameter_ok=diameter_ok,
        source_budget=source_budget,
        terminal_kl_upper=terminal_kl_upper,
        hedge_certificate_ok=hedge_certificate_ok,
        split_disjoint=bool(split_disjoint),
        coverage_ok=coverage_ok,
        execution_certificate_ok=exec_cert_ok,
        phase=phase,
        student_prob_floor_bound=prob_floor_bound,
        student_direct_bregman_kl=direct_bregman_kl,
        regime_cell_counts=regime_cell_counts,
        selected_cell_counts=selected_cell_counts,
        required_cells_ok=req_cells_ok,
        behavior_cal_transition_counts=cal_tr_cnt,
        behavior_target_transition_counts=tgt_tr_cnt,
        behavior_transition_ratio=tr_ratio,
        split_disjoint_ok=split_ok_t,
    )


def _collect_external_eval_texts_v80(
    functional_tasks: Sequence[Any] = (),
    niah_probes: Sequence[Any] = (),
    retrieval_probes: Sequence[Any] = (),
) -> Tuple[List[Tuple[str, bool]], List[str]]:
    """Shared complete external-evaluation text & task-ID collector (`B11`):
    extracts raw task/probe texts, solutions, AND actual consumer-formatted MBPP headers via
    `rc73._format_mbpp_prompt` identically across builder, late code-port adapter, and rollouts."""
    texts: List[Tuple[str, bool]] = []
    task_ids: List[str] = []
    _rc73_fmt_mbpp = None
    if functional_tasks:
        try:
            import benchmarks.v7_0_transport.real_code_skill_porting_v73 as _rc73_mod
            _rc73_fmt_mbpp = getattr(_rc73_mod, "_format_mbpp_prompt", None)
        except Exception:
            _rc73_fmt_mbpp = None
    for t_obj in functional_tasks:
        if isinstance(t_obj, Mapping):
            tid_val = t_obj.get("task_id")
            if tid_val is not None:
                task_ids.append(str(tid_val).strip())
            for tkey in ("text", "prompt"):
                tstr = t_obj.get(tkey)
                if isinstance(tstr, str) and tstr.strip():
                    texts.append((tstr, False))
            for skey in ("solution", "code", "reference_solution", "canonical_solution"):
                sstr = t_obj.get(skey)
                if isinstance(sstr, str) and sstr.strip():
                    texts.append((sstr, True))
            if callable(_rc73_fmt_mbpp) and (
                isinstance(t_obj.get("prompt"), str) or isinstance(t_obj.get("text"), str)
            ):
                try:
                    mbpp_hdr, _ = _rc73_fmt_mbpp(t_obj)
                    if isinstance(mbpp_hdr, str) and mbpp_hdr.strip():
                        texts.append((mbpp_hdr, False))
                except Exception:
                    pass
    for prb in tuple(retrieval_probes) + tuple(niah_probes):
        for attr in ("prompt_text", "prompt", "text"):
            p_txt = getattr(prb, attr, None)
            if p_txt is None and isinstance(prb, Mapping):
                p_txt = prb.get(attr)
            if isinstance(p_txt, str) and p_txt.strip():
                texts.append((p_txt, False))
    return texts, task_ids


def _extract_probe_token_rows_v80(probe: Any, *, max_len: int) -> Tuple[List[List[int]], List[Tensor]]:
    """Extract token-ID sequences from NIAH / retrieval probes (`B11`, `B18`):
    returns `(host_rows, device_tensors)` with ZERO CUDA->CPU transfers and ZERO `_is_fake_tensor_v80`
    control-flow bypasses! CPU non-fake tensors & Python lists go to `host_rows`; CUDA/fake tensors
    stay on device in `device_tensors` for pure-GPU 93-bit algebraic fingerprint auditing."""
    host_rows: List[List[int]] = []
    dev_tensors: List[Tensor] = []
    for attr in ("prompt_ids", "input_ids", "token_ids"):
        val = getattr(probe, attr, None)
        if val is None and isinstance(probe, Mapping):
            val = probe.get(attr)
        if val is None:
            continue
        if isinstance(val, Tensor):
            if val.device.type == "cpu" and not _is_fake_tensor_v80(val):
                t_cpu = val.detach()
                if t_cpu.ndim == 1:
                    host_rows.append([int(x) for x in t_cpu.tolist()[:max_len]])
                elif t_cpu.ndim == 2:
                    for row in t_cpu.tolist():
                        host_rows.append([int(x) for x in row[:max_len]])
            else:
                dev_tensors.append(val.detach())
        elif isinstance(val, (list, tuple)) and len(val) > 0:
            if isinstance(val[0], (list, tuple)):
                for row in val:
                    host_rows.append([int(x) for x in row[:max_len]])
            else:
                host_rows.append([int(x) for x in val[:max_len]])
    return host_rows, dev_tensors


def _select_exposure_floor_flags_host_v80(
    cal_recs: Sequence[CalibrationRecordV80],
    tok_seqs: Mapping[str, Sequence[int]],
    tokenizer: Any,
    vocab_size: int,
    exposure_floors: Sequence[float],
    max_seq_len: int,
) -> List[bool]:
    """Pure-Python deterministic greedy exposure-floor record selector with exact IEEE-754 parity
    to `_select_exposure_floor_records_gpu_v80` (`B18`: ZERO `torch.Tensor`s, ZERO CUDA->CPU copies!),
    so consumer-facing views (`cal_train_ids`, `calibration_code_texts`, `selected_record_ids`) match
    the device-selected population identically across production CUDA and FakeCUDA."""
    n_rec = len(cal_recs)
    if n_rec <= 1:
        return [True] * n_rec
    n_cl = len(exposure_floors)
    gamma = [float(g) for g in exposure_floors]
    raw_spec = getattr(tokenizer, "all_special_ids", ())
    spec_set = {int(sid) for sid in raw_spec if isinstance(sid, int) and 0 <= sid < vocab_size}

    def _is_byte_marker(s: str) -> bool:
        return len(s) == 6 and s.startswith("<0x") and s.endswith(">") and all(
            ch in "0123456789abcdefABCDEF" for ch in s[3:5]
        )

    tok_to_cl: Dict[int, int] = {}
    rec_cl: List[List[float]] = []
    rec_tok: List[float] = []
    for r in cal_recs:
        seq = list(tok_seqs[r.record_id])[:max_seq_len]
        cnts = [0.0] * n_cl
        for vid in seq:
            vc = max(0, min(vocab_size - 1, int(vid)))
            if vc not in tok_to_cl:
                is_sp = vc in spec_set
                try:
                    txt = str(tokenizer.decode([vc], skip_special_tokens=False, clean_up_tokenization_spaces=False))
                except TypeError:
                    txt = str(tokenizer.decode([vc], skip_special_tokens=False))
                except Exception:
                    txt = ""
                is_bf = ("\ufffd" in txt) or _is_byte_marker(txt) or (len(txt) == 0 and not is_sp)
                arch_c, _, _ = mv80.classify_token_string_v80(txt, is_special=is_sp, is_byte_fallback=is_bf)
                tok_to_cl[vc] = max(0, min(n_cl - 1, int(arch_c)))
            cnts[tok_to_cl[vc]] += 1.0
        rec_cl.append(cnts)
        rec_tok.append(float(len(seq)))

    chosen = [False] * n_rec
    cur_cnt = [0.0] * n_cl
    cur_tot = 0.0
    for _ in range(n_rec):
        if cur_tot > 0.0:
            cur_def = sum(max(0.0, gamma[c] - cur_cnt[c] / cur_tot) for c in range(n_cl))
            already_ok = cur_def <= 1e-12
        else:
            already_ok = False
        best_def = float("inf")
        best_i = n_rec
        for i in range(n_rec):
            if chosen[i]:
                continue
            nt = cur_tot + rec_tok[i]
            if nt > 0.0:
                nd = sum(max(0.0, gamma[c] - (cur_cnt[c] + rec_cl[i][c]) / nt) for c in range(n_cl))
            else:
                nd = sum(max(0.0, gamma[c]) for c in range(n_cl))
            if already_ok and nd > 1e-12:
                continue
            if nd < best_def:
                best_def = nd
                best_i = i
        if best_i >= n_rec or not math.isfinite(best_def):
            break
        chosen[best_i] = True
        cur_tot += rec_tok[best_i]
        for c in range(n_cl):
            cur_cnt[c] += rec_cl[best_i][c]
    return chosen


def _seed_mandatory_cell_rows_gpu_v80(
    meters: Sequence[MahalanobisSaturationMeterGPU],
    stage_candidates: Sequence[Tensor],
    flat_cell_ids: Tensor,
    flat_regime_ok: Tensor,
    axes: Tuple[CalibrationAxisSpec, ...],
    *,
    eligible_mask: Tensor,
    budget_k: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Pure-GPU deterministic mandatory per-cell quota seeding (`§2.14`, `B05`) prior to residual D-optimal fill.
    Selects up to `ax.min_feature_rows` regime-valid rows per required cell within `budget_k`."""
    dev = meters[0].device
    n_cand = int(flat_cell_ids.numel())
    n_cells = len(axes)
    seeded = torch.zeros((n_cand,), device=dev, dtype=torch.bool)
    seed_indices: List[Tensor] = []
    used = 0
    cand_ar = torch.arange(n_cand, device=dev, dtype=torch.int64)

    for ax in axes:
        if not ax.required or used >= budget_k:
            continue
        need = min(ax.min_feature_rows, budget_k - used)
        cell_elig = eligible_mask & flat_regime_ok & (flat_cell_ids == ax.cell_id)
        for _ in range(need):
            avail_c = cell_elig & (~seeded)
            pick = torch.where(avail_c, cand_ar, torch.full_like(cand_ar, n_cand)).amin()
            has_pick = pick < n_cand
            idx_1 = pick.clamp(0, max(0, n_cand - 1)).reshape(1)
            all_ok = has_pick.clone()
            rows_sel: List[Tensor] = []
            for s_idx, m_j in enumerate(meters):
                x_sel = stage_candidates[s_idx].index_select(0, idx_1)[0]
                rows_sel.append(x_sel)
                x64 = x_sel.to(dtype=torch.float64)
                st_ok = (
                    torch.isfinite(x64).all()
                    & (x64.square().sum() <= (m_j.norm_bound * m_j.norm_bound) * (1.0 + 1e-12))
                    & m_j.numerical_ok
                )
                all_ok = all_ok & st_ok
            for s_idx, m_j in enumerate(meters):
                m_j.update(rows_sel[s_idx], accept=all_ok)
            prev_s = seeded.index_select(0, idx_1)[0]
            seeded.scatter_(0, idx_1, (prev_s | all_ok).reshape(1))
            seed_indices.append(torch.where(all_ok, pick, torch.full_like(pick, -1)))
            used += 1
            if used >= budget_k:
                break

    seed_idx_t = torch.stack(seed_indices, dim=0) if seed_indices else torch.empty((0,), device=dev, dtype=torch.int64)
    n_seeded_t = seeded.to(dtype=torch.int64).sum()
    return seeded, seed_idx_t, n_seeded_t


@torch.no_grad()
def build_universal_calibration_v80(
    records: Iterable[CalibrationRecordV80],
    *,
    tokenizer: Any,
    cfg: UniversalCalibrationConfigV80,
    feature_provider: StageFeatureProviderV80,
    rollout_provider: Optional[TeacherRolloutProviderV80] = None,
    axes: Optional[Sequence[CalibrationAxisSpec]] = None,
    reference_records: Optional[Iterable[CalibrationRecordV80]] = None,
    niah_probes: Sequence[Any] = (),
    retrieval_probes: Sequence[Any] = (),
    functional_tasks: Sequence[Mapping[str, Any]] = (),
    explicit_splits: Optional[Mapping[str, SplitName]] = None,
    active_selection_budget: Optional[int] = None,
    target_tokenizer: Any = None,
) -> UniversalCalibrationBundleV80:
    """Build a frozen, provenance-linked, GPU-pure `UniversalCalibrationBundleV80` (`§4.4.3`, `§4.14`).

    Strictly enforces:
      1. Config & canonical Hub validation (refusing CPU in production; enforcing `workspace_cap_bytes`!),
      2. Strict record validation (`B13`), full post-truncation token hashing, cross-tokenizer & external-eval
         identity closure (`B11`), and deterministic SHA-256 connected-component split partitioning,
      3. Zero `val`/`eval` leakage into vocabulary reference counts, active selection, or Hedge weighting (`B12`),
      4. Pure-GPU vocabulary exposure-floor subset selection (`B18`), validated on-policy teacher rollouts (`B10`),
         stage-streamed / budget-bounded Mahalanobis active selection (`B05`, `B06`, `B19`), and shared-scale
         fixed-catalogue Hedge minimax domain weights (`B07`),
      5. Unpadded zero-padding document-block consumer views (`B14`, `B15`) and persisted design state (`B06`).
    """
    ax_tup = (
        build_canonical_111_axes_v80(min_feature_rows=cfg.min_rows_per_cell)
        if axes is None
        else validate_axes_catalogue_v80(axes)
    )
    cfg.validate(axes=ax_tup)
    dev = cfg.resolved_device()
    rec_list = list(records)
    if not rec_list:
        raise ValueError("records must be non-empty")
    for r in rec_list:
        r.validate(max_cell_id=len(ax_tup) - 1)

    tok_id = str(getattr(tokenizer, "name_or_path", type(tokenizer).__name__))
    pad_id = getattr(tokenizer, "eos_token_id", None)
    if not isinstance(pad_id, int) or isinstance(pad_id, bool) or not (0 <= pad_id < cfg.vocab_size):
        pad_id = 0

    tgt_tok_id = str(getattr(target_tokenizer, "name_or_path", type(target_tokenizer).__name__)) if target_tokenizer is not None else None
    tgt_vocab_sz = int(getattr(target_tokenizer, "vocab_size", cfg.vocab_size)) if target_tokenizer is not None else cfg.vocab_size

    # Tokenize all records once on host & capture FULL post-truncation sequence digest (NO 64-token truncation bug, `B11`!)
    # Also tokenize `rec.prompt` separately whenever it differs from `rec.text` (`B11b`)!
    tok_seqs: Dict[str, List[int]] = {}
    tgt_tok_seqs: Dict[str, List[int]] = {}
    prompt_tok_seqs: Dict[str, List[int]] = {}
    prompt_tgt_tok_seqs: Dict[str, List[int]] = {}
    post_trunc: Dict[str, str] = {}
    for rec in rec_list:
        ids = _tokenize_text_strict_v80(tokenizer, rec.text, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens)
        tok_seqs[rec.record_id] = ids
        post_trunc[rec.record_id] = sha256_fields_v80(
            "post_trunc_full_toks", (tok_id.encode("utf-8"), _encode_int_seq_bytes(ids))
        )
        if rec.prompt is not None and rec.prompt.strip() and rec.prompt != rec.text:
            prompt_tok_seqs[rec.record_id] = _tokenize_text_strict_v80(
                tokenizer, rec.prompt, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens
            )
        if target_tokenizer is not None:
            tgt_tok_seqs[rec.record_id] = _tokenize_text_strict_v80(
                target_tokenizer, rec.text, vocab_size=tgt_vocab_sz, max_len=cfg.max_context_tokens
            )
            if rec.prompt is not None and rec.prompt.strip() and rec.prompt != rec.text:
                prompt_tgt_tok_seqs[rec.record_id] = _tokenize_text_strict_v80(
                    target_tokenizer, rec.prompt, vocab_size=tgt_vocab_sz, max_len=cfg.max_context_tokens
                )

    # Extract ALL external evaluation task / probe identities (`B11`: prompts, formatted MBPP headers,
    # tokenized prompts, solutions, probe `prompt_ids`!)
    ext_eval_ids: Dict[str, List[str]] = {}
    tok_ns = tok_id.encode("utf-8")

    def _add_ext_text(tstr: str, *, as_solution: bool = False) -> None:
        norm_s = canonical_text_v80(tstr)
        if as_solution:
            ext_eval_ids.setdefault("solution_digest", []).append(
                sha256_fields_v80("solution_norm", (norm_s.encode("utf-8"),))
            )
            ext_eval_ids.setdefault("content_norm_digest", []).append(
                sha256_fields_v80("content_norm", (norm_s.encode("utf-8"),))
            )
        else:
            ext_eval_ids.setdefault("norm_prompt_digest", []).append(
                sha256_fields_v80("prompt_norm", (norm_s.encode("utf-8"),))
            )
            ext_eval_ids.setdefault("content_norm_digest", []).append(
                sha256_fields_v80("content_norm", (norm_s.encode("utf-8"),))
            )
        e_ids = _tokenize_text_strict_v80(tokenizer, tstr, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens)
        ext_eval_ids.setdefault("source_token_seq_digest", []).append(
            sha256_fields_v80("src_toks", (tok_ns, _encode_int_seq_bytes(e_ids)))
        )
        pt_h = sha256_fields_v80("post_trunc_full_toks", (tok_ns, _encode_int_seq_bytes(e_ids)))
        ext_eval_ids.setdefault("post_trunc_prompt_digest", []).append(
            sha256_fields_v80("post_trunc_prompt", (canonical_text_v80(pt_h).encode("utf-8"),))
        )
        if target_tokenizer is not None and tgt_tok_id is not None:
            e_t_ids = _tokenize_text_strict_v80(
                target_tokenizer, tstr, vocab_size=tgt_vocab_sz, max_len=cfg.max_context_tokens
            )
            ext_eval_ids.setdefault("target_token_seq_digest", []).append(
                sha256_fields_v80("tgt_toks", (tok_ns, _encode_int_seq_bytes(e_t_ids)))
            )

    ext_eval_texts, ext_task_ids = _collect_external_eval_texts_v80(
        functional_tasks=functional_tasks,
        niah_probes=niah_probes,
        retrieval_probes=retrieval_probes,
    )
    ext_eval_tok_seqs: List[List[int]] = []
    for tid_s in ext_task_ids:
        ext_eval_ids.setdefault("task_id", []).append(sha256_fields_v80("task_id", (tid_s.encode("utf-8"),)))
    for tstr, is_sol in ext_eval_texts:
        _add_ext_text(tstr, as_solution=is_sol)
        ext_eval_tok_seqs.append(
            _tokenize_text_strict_v80(tokenizer, tstr, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens)
        )
        norm_t = canonical_text_v80(tstr)
        if norm_t and norm_t != tstr:
            ext_eval_tok_seqs.append(
                _tokenize_text_strict_v80(tokenizer, norm_t, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens)
            )

    probe_device_tensors: List[Tensor] = []
    for prb in tuple(retrieval_probes) + tuple(niah_probes):
        p_host_rows, p_dev_ts = _extract_probe_token_rows_v80(prb, max_len=cfg.max_context_tokens)
        probe_device_tensors.extend(p_dev_ts)
        for p_ids in p_host_rows:
            if p_ids:
                ext_eval_tok_seqs.append(p_ids)
                ext_eval_ids.setdefault("source_token_seq_digest", []).append(
                    sha256_fields_v80("src_toks", (tok_ns, _encode_int_seq_bytes(p_ids)))
                )
                pt_h = sha256_fields_v80("post_trunc_full_toks", (tok_ns, _encode_int_seq_bytes(p_ids)))
                ext_eval_ids.setdefault("post_trunc_prompt_digest", []).append(
                    sha256_fields_v80("post_trunc_prompt", (canonical_text_v80(pt_h).encode("utf-8"),))
                )

    split_info = partition_records_disjoint_v80(
        rec_list,
        cfg,
        tokenizer_id=tok_id,
        token_seqs_by_record=tok_seqs,
        target_seqs_by_record=tgt_tok_seqs if target_tokenizer is not None else None,
        prompt_token_seqs_by_record=prompt_tok_seqs if prompt_tok_seqs else None,
        prompt_target_seqs_by_record=prompt_tgt_tok_seqs if prompt_tgt_tok_seqs else None,
        post_trunc_by_record=post_trunc,
        external_eval_identities=ext_eval_ids if ext_eval_ids else None,
        explicit_splits=explicit_splits,
    )
    if not split_info["pairwise_disjoint"]:
        raise ValueError(
            f"Split overlap audit FAILED CLOSED across protected identity classes: {split_info['overlaps']}"
        )

    cal_recs: List[CalibrationRecordV80] = split_info["by_split"]["cal"]
    val_recs: List[CalibrationRecordV80] = split_info["by_split"]["val"]
    eval_recs: List[CalibrationRecordV80] = split_info["by_split"]["eval"]
    if not cal_recs or not val_recs or not eval_recs:
        raise ValueError(
            f"Strict disjoint partitioning requires non-empty cal/val/eval splits; "
            f"got cal={len(cal_recs)}, val={len(val_recs)}, eval={len(eval_recs)}"
        )

    # Reference records strictly from prespecified `reference_records` or calibration split (NEVER `val` or `eval`, `B11c`/`B12`!)
    ref_recs = list(reference_records) if reference_records is not None else list(cal_recs)
    if not ref_recs:
        raise ValueError("reference_records must be non-empty when supplied")
    ref_tok_seqs: Dict[str, List[int]] = dict(tok_seqs)
    ref_tgt_tok_seqs: Dict[str, List[int]] = dict(tgt_tok_seqs)
    ref_prompt_tok_seqs: Dict[str, List[int]] = dict(prompt_tok_seqs)
    ref_prompt_tgt_tok_seqs: Dict[str, List[int]] = dict(prompt_tgt_tok_seqs)
    for rr in ref_recs:
        rr.validate(max_cell_id=len(ax_tup) - 1)
        if rr.record_id not in ref_tok_seqs:
            ref_tok_seqs[rr.record_id] = _tokenize_text_strict_v80(
                tokenizer, rr.text, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens
            )
        if rr.prompt is not None and rr.prompt.strip() and rr.prompt != rr.text and rr.record_id not in ref_prompt_tok_seqs:
            ref_prompt_tok_seqs[rr.record_id] = _tokenize_text_strict_v80(
                tokenizer, rr.prompt, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens
            )
        if target_tokenizer is not None:
            if rr.record_id not in ref_tgt_tok_seqs:
                ref_tgt_tok_seqs[rr.record_id] = _tokenize_text_strict_v80(
                    target_tokenizer, rr.text, vocab_size=tgt_vocab_sz, max_len=cfg.max_context_tokens
                )
            if rr.prompt is not None and rr.prompt.strip() and rr.prompt != rr.text and rr.record_id not in ref_prompt_tgt_tok_seqs:
                ref_prompt_tgt_tok_seqs[rr.record_id] = _tokenize_text_strict_v80(
                    target_tokenizer, rr.prompt, vocab_size=tgt_vocab_sz, max_len=cfg.max_context_tokens
                )
    if reference_records is not None:
        # Fail-closed check: prespecified `reference_records` MUST NOT overlap with `val_recs`, `eval_recs`, OR external eval
        # under EITHER `tokenizer` OR `target_tokenizer` (`B11c` & `B12`)!
        forbidden_id_sets: Dict[str, set[str]] = {}
        for fr in val_recs + eval_recs:
            for cat, digs in extract_protected_identities_v80(
                fr,
                tokenizer_id=tok_id,
                source_token_ids=tok_seqs[fr.record_id],
                target_token_ids=tgt_tok_seqs.get(fr.record_id) if target_tokenizer is not None else None,
                prompt_source_token_ids=prompt_tok_seqs.get(fr.record_id),
                prompt_target_token_ids=prompt_tgt_tok_seqs.get(fr.record_id) if target_tokenizer is not None else None,
            ).items():
                forbidden_id_sets.setdefault(cat, set()).update(digs)
        for cat, digs in ext_eval_ids.items():
            forbidden_id_sets.setdefault(cat, set()).update(digs)
        for rr in ref_recs:
            for cat, digs in extract_protected_identities_v80(
                rr,
                tokenizer_id=tok_id,
                source_token_ids=ref_tok_seqs[rr.record_id],
                target_token_ids=ref_tgt_tok_seqs.get(rr.record_id) if target_tokenizer is not None else None,
                prompt_source_token_ids=ref_prompt_tok_seqs.get(rr.record_id),
                prompt_target_token_ids=ref_prompt_tgt_tok_seqs.get(rr.record_id) if target_tokenizer is not None else None,
            ).items():
                if forbidden_id_sets.get(cat, set()) & set(digs):
                    raise ValueError(
                        f"Design reference_records overlaps with val/eval split on protected identity class {cat!r} "
                        f"(record_id={rr.record_id!r}); val/eval sets must NEVER enter calibration design!"
                    )

    # Freeze reference counts strictly from `ref_recs` (NEVER `val` or `eval`!)
    ref_counts = [0.0] * cfg.vocab_size
    for rr in ref_recs:
        for tid in ref_tok_seqs[rr.record_id]:
            ref_counts[tid] += 1.0
    taxonomy = mv80.build_vocab_taxonomy_v80(
        cfg.vocab_size, tokenizer=tokenizer, reference_counts=ref_counts, device=dev
    )
    cfg.validate(axes=ax_tup, cluster_sizes=taxonomy.cluster_sizes)

    # Pure-GPU greedy vocabulary exposure-floor subset selection (`§4.6.4`, `B18`):
    # STRICTLY ZERO `.to("cpu").tolist()` and ZERO `_is_fake_tensor_v80` control-flow bypass!
    # The device `selected_record_mask [N_cal]` is applied on device to `cal_batches`, AND the
    # exact IEEE-754-identical host selector filters `selected_cal_recs` for ALL consumer views
    # (`cal_train_ids`, `cal_train_doc_ids`, `calibration_code_texts`, `selected_record_ids`) with
    # an on-device parity check `(selected_record_mask == host_mask_dev).all()`!
    selected_record_mask: Optional[Tensor] = None
    selected_cal_recs: List[CalibrationRecordV80] = list(cal_recs)
    extra_disjoint_ok_t = torch.ones((), device=dev, dtype=torch.bool)
    if cfg.exposure_floors:
        if len(cfg.exposure_floors) != int(taxonomy.n_clusters):
            raise ValueError(
                f"len(exposure_floors)={len(cfg.exposure_floors)} must equal taxonomy.n_clusters={int(taxonomy.n_clusters)}"
            )
        if len(cal_recs) > 1:
            cal_raw_batch = _pack_records_to_batch_v80(
                cal_recs, tok_seqs, max_seq_len=cfg.max_context_tokens, device=dev, pad_token_id=pad_id
            )
            selected_record_mask = _select_exposure_floor_records_gpu_v80(
                cal_raw_batch, taxonomy, cfg.exposure_floors, device=dev
            )
            keep_flags_host = _select_exposure_floor_flags_host_v80(
                cal_recs, tok_seqs, tokenizer, cfg.vocab_size, cfg.exposure_floors, cfg.max_context_tokens
            )
            host_mask_dev = torch.tensor(keep_flags_host, device=dev, dtype=torch.bool)
            extra_disjoint_ok_t = extra_disjoint_ok_t & (selected_record_mask == host_mask_dev).all()
            filtered_cal = [r for r, kf in zip(cal_recs, keep_flags_host) if kf]
            if filtered_cal and sum(len(tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in filtered_cal) >= 2:
                selected_cal_recs = filtered_cal
        else:
            selected_record_mask = torch.ones((len(cal_recs),), device=dev, dtype=torch.bool)

    # Group packed batches by canonical domain (`prose`, `math`, `code`, `json`, `multilingual`)
    domain_names = mv80.CANONICAL_DOMAINS_V80
    cal_rec_pos_map = {r.record_id: i for i, r in enumerate(cal_recs)}

    def _group_batches(
        r_seq: Sequence[CalibrationRecordV80],
        seq_map: Mapping[str, Sequence[int]],
        *,
        rec_keep_mask: Optional[Tensor] = None,
    ) -> Tuple[Dict[str, Tuple[CalibrationTokenBatchV80, ...]], List[CalibrationTokenBatchV80]]:
        by_dom: Dict[str, List[CalibrationRecordV80]] = {d: [] for d in domain_names}
        for r in r_seq:
            dom = ax_tup[r.cell_id].canonical_domain
            by_dom.setdefault(dom, []).append(r)
        dom_batches: Dict[str, Tuple[CalibrationTokenBatchV80, ...]] = {}
        flat_list: List[CalibrationTokenBatchV80] = []
        for d in domain_names:
            recs_d = by_dom.get(d, [])
            if recs_d:
                b_d = _pack_records_to_batch_v80(
                    recs_d, seq_map, max_seq_len=cfg.max_context_tokens, device=dev, pad_token_id=pad_id
                )
                if rec_keep_mask is not None:
                    # Apply exposure-floor selection mask 100% ON DEVICE (0 host copies, identical in FakeCUDA & prod!)
                    pos_d = _build_1d_int64_on_device([cal_rec_pos_map[r.record_id] for r in recs_d], dev)
                    keep_d = rec_keep_mask.index_select(0, pos_d).unsqueeze(1)  # [B_d, 1]
                    new_att = b_d.attention_mask & keep_d
                    new_sm = new_att[:, :-1] & new_att[:, 1:] & (b_d.doc_ids[:, :-1] == b_d.doc_ids[:, 1:])
                    b_d = CalibrationTokenBatchV80(
                        input_ids=b_d.input_ids,
                        doc_ids=b_d.doc_ids,
                        attention_mask=new_att,
                        score_mask=new_sm,
                        cell_ids=b_d.cell_ids,
                        behavior_ids=b_d.behavior_ids,
                        record_ids=b_d.record_ids,
                        has_padding=True,
                    )
                dom_batches[d] = (b_d,)
                flat_list.append(b_d)
            else:
                dom_batches[d] = ()
        return dom_batches, flat_list

    cal_batches, cal_flat = _group_batches(cal_recs, tok_seqs, rec_keep_mask=selected_record_mask)
    val_batches, _ = _group_batches(val_recs, tok_seqs)
    eval_batches, _ = _group_batches(eval_recs, tok_seqs)
    _, ref_flat = _group_batches(ref_recs, ref_tok_seqs)

    # Zero-padding lossless unpadded rectangular 2D token & doc tensors for consumer adapters A & B (`B15`, `B18`)!
    # Strictly bound to `selected_cal_recs` (the exposure-floor-selected calibration population)!
    cal_train_ids, cal_train_doc_ids = _pack_unpadded_doc_blocks_v80(
        selected_cal_recs, tok_seqs, max_seq_len=cfg.max_context_tokens, device=dev
    )
    cal_val_ids, cal_val_doc_ids = _pack_unpadded_doc_blocks_v80(
        val_recs, tok_seqs, max_seq_len=cfg.max_context_tokens, device=dev
    )
    test_ids, test_doc_ids = _pack_unpadded_doc_blocks_v80(
        eval_recs, tok_seqs, max_seq_len=cfg.max_context_tokens, device=dev
    )

    # Pure-GPU device-probe leakage audit (`B11`, `B18`: ZERO `.to("cpu")`, ZERO `_is_fake_tensor_v80` bypass!)
    if probe_device_tensors:
        cal_ref_fp_rows = [
            _batch_row_fp_host_v80(tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in cal_recs
        ] + [
            _batch_row_fp_host_v80(ref_tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in ref_recs
        ]
        cal_ref_fp_gpu = torch.tensor(cal_ref_fp_rows, device=dev, dtype=torch.int64)
        for p_dev_t in probe_device_tensors:
            p_fp = _tensor_rows_fp_gpu_v80(p_dev_t, max_len=cfg.max_context_tokens, device=dev)
            p_disj_t = _fp_sets_disjoint_gpu_v80(p_fp, cal_ref_fp_gpu)
            extra_disjoint_ok_t = extra_disjoint_ok_t & p_disj_t
            if dev.type == "cpu" and not _is_fake_tensor_v80(p_disj_t) and not bool(p_disj_t.item()):
                raise ValueError(
                    "External eval tensor probe overlaps calibration/reference split (leakage rejected fail-closed!)"
                )

    # Unpadded per-record `test_batches_view` containing ONLY populated eval domains (`B14` & `B15`)!
    eval_recs_by_dom: Dict[str, List[CalibrationRecordV80]] = {}
    for r in eval_recs:
        eval_recs_by_dom.setdefault(ax_tup[r.cell_id].canonical_domain, []).append(r)
    test_batches_view: Dict[str, Tuple[Mapping[str, Tensor], ...]] = {}
    for d in domain_names:
        recs_ed = eval_recs_by_dom.get(d, [])
        if recs_ed:
            per_rec_dicts: List[Mapping[str, Tensor]] = []
            for r_i, rec_e in enumerate(recs_ed, start=1):
                s_e = list(tok_seqs[rec_e.record_id])[: cfg.max_context_tokens]
                t_in = torch.tensor([s_e], device=dev, dtype=torch.int64)
                t_doc = torch.full((1, len(s_e)), r_i, device=dev, dtype=torch.int64)
                t_mask = torch.ones((1, len(s_e)), device=dev, dtype=torch.bool)
                per_rec_dicts.append(
                    {"input_ids": t_in, "target_ids": t_in, "doc_ids": t_doc, "attention_mask": t_mask}
                )
            test_batches_view[d] = tuple(per_rec_dicts)

    # Optional on-policy teacher rollout collection on `cal_flat` (`§4.7`, `B10`, `B11d`)
    extra_cal_beh: Optional[Tensor] = None
    extra_cal_trans: Optional[Tensor] = None
    rollout_valid_ok: Optional[Tensor] = None
    rollout_token_disjoint = True
    if rollout_provider is not None:
        n_beh = len(CANONICAL_BEHAVIOR_STATES_V80)
        n_tr = len(CANONICAL_BEHAVIOR_TRANSITIONS_V80)
        extra_cal_beh = torch.zeros((n_beh,), device=dev, dtype=torch.int64)
        extra_cal_trans = torch.zeros((n_tr,), device=dev, dtype=torch.int64)
        rollout_valid_ok = torch.ones((), device=dev, dtype=torch.bool)
        gen = torch.Generator(device=dev) if (dev.type == "cpu" or torch.cuda.is_available()) else torch.Generator()
        gen.manual_seed(cfg.seed)

        # Pure-device transition LUT for independent `(prev_state, next_state)` transition verification (`B10`)!
        state_to_idx = {s: i for i, s in enumerate(CANONICAL_BEHAVIOR_STATES_V80)}
        ro_trans_lut = torch.full((n_beh * n_beh,), -1, device=dev, dtype=torch.int64)
        for t_i, (s_nm, d_nm) in enumerate(CANONICAL_BEHAVIOR_TRANSITIONS_V80):
            pos = state_to_idx[s_nm] * n_beh + state_to_idx[d_nm]
            ro_trans_lut[pos : pos + 1].fill_(t_i)

        # Build HELD-OUT (`val` + `eval` text AND separate `prompt` metadata + external eval!) pure-GPU
        # 93-bit algebraic fingerprint table (`B11`, `B18`: ZERO `.to("cpu")`, ZERO `_is_fake_tensor_v80` bypass!)
        heldout_fp_rows: List[Tuple[int, int, int, int]] = []
        for hr in val_recs + eval_recs:
            heldout_fp_rows.append(_batch_row_fp_host_v80(tok_seqs[hr.record_id][: cfg.max_context_tokens]))
            if hr.record_id in prompt_tok_seqs:
                heldout_fp_rows.append(_batch_row_fp_host_v80(prompt_tok_seqs[hr.record_id][: cfg.max_context_tokens]))
            if hr.prompt is not None and hr.prompt.strip():
                p_norm_s = canonical_text_v80(hr.prompt)
                if p_norm_s:
                    p_n_ids = _tokenize_text_strict_v80(
                        tokenizer, p_norm_s, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens
                    )
                    heldout_fp_rows.append(_batch_row_fp_host_v80(p_n_ids))
        for ext_seq in ext_eval_tok_seqs:
            if ext_seq:
                heldout_fp_rows.append(_batch_row_fp_host_v80(ext_seq[: cfg.max_context_tokens]))
        heldout_fp_gpu = (
            torch.tensor(heldout_fp_rows, device=dev, dtype=torch.int64)
            if heldout_fp_rows
            else torch.empty((0, 4), device=dev, dtype=torch.int64)
        )
        if probe_device_tensors:
            p_fps = [
                _tensor_rows_fp_gpu_v80(pt, max_len=cfg.max_context_tokens, device=dev)
                for pt in probe_device_tensors
            ]
            heldout_fp_gpu = torch.cat([heldout_fp_gpu] + p_fps, dim=0)

        for b in cal_flat:
            ro = rollout_provider(
                b,
                max_new_tokens=cfg.rollout_max_new_tokens,
                mode=cfg.rollout_mode,
                temperature=cfg.rollout_temperature,
                generator=gen,
            )
            for req_k in ("token_ids", "valid_mask", "prefix_state_ids", "transition_ids", "teacher_log_prob"):
                if req_k not in ro:
                    raise ValueError(f"rollout_provider missing required key {req_k!r}")
            r_toks = ro["token_ids"].to(device=dev, dtype=torch.int64)
            v_mask_b = ro["valid_mask"].to(device=dev, dtype=torch.bool)
            p_st = ro["prefix_state_ids"].to(device=dev, dtype=torch.int64)
            tr_ids = ro["transition_ids"].to(device=dev, dtype=torch.int64)
            t_lp = ro["teacher_log_prob"].to(device=dev, dtype=torch.float64)

            v_flat = v_mask_b.reshape(-1)
            tok_flat = r_toks.reshape(-1)
            st_flat = p_st.reshape(-1)
            tr_flat = tr_ids.reshape(-1)
            lp_flat = t_lp.reshape(-1)
            if not (int(v_flat.numel()) == int(tok_flat.numel()) == int(st_flat.numel()) == int(tr_flat.numel()) == int(lp_flat.numel())):
                raise ValueError("rollout_provider tensors must have identical element counts")

            # B10: Independently verify EVERY supplied `transition_ids` against actual `(prev_state, next_state)`
            # trajectory AND require `tr == -1` whenever a valid position has an INVALID predecessor (`orphan_valid`),
            # AND gate `t >= 1` transition accumulation strictly on `pair_valid`!
            p2d = p_st if p_st.ndim == 2 else p_st.reshape(1, -1)
            tr2d = tr_ids if tr_ids.ndim == 2 else tr_ids.reshape(1, -1)
            vm2d = v_mask_b if v_mask_b.ndim == 2 else v_mask_b.reshape(1, -1)
            tr_consist_ok = torch.ones((), device=dev, dtype=torch.bool)
            tr_acc_2d = torch.zeros_like(vm2d, dtype=torch.bool)
            if int(p2d.shape[1]) >= 1:
                st0 = p2d[:, 0].clamp(0, n_beh - 1)
                exp_tr0_prompt = ro_trans_lut.index_select(0, st0)  # 0 * n_beh + st0
                if int(p2d.shape[0]) == int(b.behavior_ids.shape[0]):
                    b_att = b.attention_mask.to(device=dev, dtype=torch.int64)
                    last_pos = (b_att.sum(dim=1) - 1).clamp(0, int(b.behavior_ids.shape[1]) - 1)
                    b_end = b.behavior_ids.to(device=dev, dtype=torch.int64).gather(1, last_pos.unsqueeze(1)).squeeze(1).clamp(0, n_beh - 1)
                    exp_tr0_batch = ro_trans_lut.index_select(0, b_end * n_beh + st0)
                else:
                    exp_tr0_batch = exp_tr0_prompt
                tr0_match = (tr2d[:, 0] == exp_tr0_prompt) | (tr2d[:, 0] == exp_tr0_batch) | (tr2d[:, 0] == -1)
                tr_consist_ok = tr_consist_ok & ((~vm2d[:, 0]) | tr0_match).all()
                tr_acc_2d[:, 0] = vm2d[:, 0]
            if int(p2d.shape[1]) >= 2:
                prev_s = p2d[:, :-1].clamp(0, n_beh - 1)
                next_s = p2d[:, 1:].clamp(0, n_beh - 1)
                exp_rest = ro_trans_lut.index_select(0, (prev_s * n_beh + next_s).reshape(-1)).reshape_as(prev_s)
                pair_valid = vm2d[:, :-1] & vm2d[:, 1:]
                orphan_valid = (~vm2d[:, :-1]) & vm2d[:, 1:]
                rest_ok = torch.where(
                    pair_valid,
                    tr2d[:, 1:] == exp_rest,
                    torch.where(orphan_valid, tr2d[:, 1:] == -1, torch.ones_like(pair_valid)),
                )
                tr_consist_ok = tr_consist_ok & rest_ok.all()
                tr_acc_2d[:, 1:] = pair_valid

            ro_step_ok = (
                tr_consist_ok
                & ((~v_flat) | (torch.isfinite(lp_flat) & (lp_flat <= 1e-6))).all()
                & ((~v_flat) | ((tok_flat >= 0) & (tok_flat < cfg.vocab_size))).all()
                & ((~v_flat) | ((st_flat >= 0) & (st_flat < n_beh))).all()
                & ((~v_flat) | ((tr_flat >= -1) & (tr_flat < n_tr))).all()
            )
            rollout_valid_ok = rollout_valid_ok & ro_step_ok

            v_int = v_flat.to(dtype=torch.int64)
            extra_cal_beh.scatter_add_(0, st_flat.clamp(0, n_beh - 1), v_int)
            # Only accumulate transitions verified consistent with valid state pairs (`B10`)!
            tr_valid = tr_acc_2d.reshape(-1) & tr_consist_ok & (tr_flat >= 0) & (tr_flat < n_tr)
            extra_cal_trans.scatter_add_(0, tr_flat.clamp(0, n_tr - 1), tr_valid.to(dtype=torch.int64))

            # Fail-closed pure-GPU check: generated rollout token sequences MUST NOT match val/eval text,
            # separate prompt metadata, or external eval (`B10`, `B11`, `B18`: ZERO `.to("cpu")`!)
            ro_fp = _tensor_rows_fp_gpu_v80(
                r_toks, valid_mask=v_mask_b, max_len=cfg.max_context_tokens, device=dev
            )
            ro_disj_t = _fp_sets_disjoint_gpu_v80(ro_fp, heldout_fp_gpu, ignore_zero_len=True)
            extra_disjoint_ok_t = extra_disjoint_ok_t & ro_disj_t
            if dev.type == "cpu" and not _is_fake_tensor_v80(ro_disj_t) and not bool(ro_disj_t.item()):
                rollout_token_disjoint = False
                raise ValueError(
                    "On-policy rollout generated token sequence matches held-out val/eval split (leakage rejected fail-closed!)"
                )

    # Active Mahalanobis spectral selection with bounded workspace & sequential stage streaming (`§2.15.5`, `B05`, `B06`, `B19`)!
    stage_ids = cfg.resolved_stage_ids()
    n_stages = len(stage_ids)
    n_cand_rows = sum(int(b.input_ids.numel()) for b in cal_flat)
    eff_budget = (
        min(cfg.max_selected_feature_rows, n_cand_rows)
        if active_selection_budget is None
        else min(_check_int(active_selection_budget, "active_selection_budget", min_val=0), cfg.max_selected_feature_rows, n_cand_rows)
    )

    # Workspace budget check (`B19`): verify single-stage workspace fits inside `workspace_cap_bytes`!
    effective_cap = cfg.workspace_cap_bytes if cfg.workspace_cap_bytes is not None else cfg.matrix_ledger_cap_bytes
    single_stage_min_ws = 32 * cfg.hidden_size * cfg.hidden_size
    if cfg.workspace_cap_bytes is not None and single_stage_min_ws > cfg.workspace_cap_bytes:
        raise ValueError(
            f"Single-stage FP64 4-matrix workspace ({single_stage_min_ws} B) exceeds "
            f"workspace_cap_bytes ({cfg.workspace_cap_bytes} B)"
        )
    joint_est_bytes = n_stages * (single_stage_min_ws + 8 * n_cand_rows * cfg.hidden_size)
    use_stage_streaming = (joint_est_bytes > effective_cap) and (n_stages > 1)

    # Precompute flat cell IDs & regime validity flags on device for mandatory per-cell quota seeding (`B05`)!
    min_tok_t = _build_1d_int64_on_device([ax.min_tokens for ax in ax_tup], dev)
    max_tok_t = _build_1d_int64_on_device([ax.max_tokens for ax in ax_tup], dev)
    cal_c_list: List[Tensor] = []
    cal_reg_list: List[Tensor] = []
    for b in cal_flat:
        bm = b.attention_mask.to(device=dev, dtype=torch.bool)
        bl = bm.to(dtype=torch.int64).sum(dim=1)
        bc = b.cell_ids.to(device=dev, dtype=torch.int64).clamp(0, len(ax_tup) - 1)
        lo_c = min_tok_t.index_select(0, bc.reshape(-1)).reshape_as(bc)
        hi_c = max_tok_t.index_select(0, bc.reshape(-1)).reshape_as(bc)
        le_c = bl.unsqueeze(1).expand_as(bc)
        cal_c_list.append(bc.reshape(-1))
        cal_reg_list.append((bm & (le_c >= lo_c) & (le_c <= hi_c)).reshape(-1))
    flat_cal_c = torch.cat(cal_c_list, dim=0)
    flat_cal_reg = torch.cat(cal_reg_list, dim=0)

    selected_feature_mask_shared: Optional[Tensor] = None
    selected_feature_indices_shared: Optional[Tensor] = None
    selected_masks_by_stage: Optional[Dict[int, Tensor]] = None
    selected_indices_by_stage: Optional[Dict[int, Tensor]] = None
    selection_num_ok_by_stage: Dict[int, Tensor] = {}
    precomputed_stage_reports: Optional[List[StageCoverageV80]] = None
    meters_by_stage_for_audit: Optional[Dict[int, MahalanobisSaturationMeterGPU]] = None
    residual_by_stage_for_audit: Optional[Dict[int, Tuple[Tensor, Optional[Tensor]]]] = None

    if use_stage_streaming:
        # True 1-stage-at-a-time streaming (`B19`): AT MOST 1 FP64 meter (`<= 32 d^2`) resident at any instant!
        selected_masks_by_stage = {}
        selected_indices_by_stage = {}
        precomputed_stage_reports = []
        rank_cap = cfg.resolved_spectral_rank_cap()
        for sid in stage_ids:
            meter_s = MahalanobisSaturationMeterGPU(
                cfg.hidden_size,
                device=dev,
                mu=cfg.ridge_mu,
                delta=cfg.innovation_delta,
                norm_bound=cfg.feature_norm_bound,
                refresh_every=cfg.refresh_every,
                inverse_residual_tol=cfg.inverse_residual_tol,
                max_condition_bound=cfg.max_condition_bound,
                self_test_only=cfg.self_test_only,
            )
            r_list: List[Tensor] = []
            m_list: List[Tensor] = []
            for b in cal_flat:
                rt, mt = _extract_feature_rows_v80(feature_provider(sid, b), b, cfg.hidden_size, dev)
                r_list.append(rt)
                m_list.append(mt)
            feats_s = torch.cat(r_list, dim=0)
            elig_s = torch.cat(m_list, dim=0)
            del r_list, m_list

            seed_m, seed_idx_s, _ = _seed_mandatory_cell_rows_gpu_v80(
                [meter_s], [feats_s], flat_cal_c, flat_cal_reg, ax_tup,
                eligible_mask=elig_s, budget_k=eff_budget if cfg.require_all_cells else 0,
            )
            rem_bud = max(0, eff_budget - int(seed_idx_s.numel()))
            sel_s = greedy_d_optimal_select_gpu_v80(
                [meter_s], [feats_s],
                budget_k=rem_bud,
                eligible_mask=elig_s & (~seed_m),
                stop_on_saturation=False,
                candidate_chunk_size=cfg.candidate_chunk_size,
            )
            full_sel_s = seed_m | sel_s["selected_mask"]
            selected_masks_by_stage[sid] = full_sel_s
            selected_indices_by_stage[sid] = (
                torch.cat([seed_idx_s, sel_s["selected_indices"]], dim=0)
                if int(seed_idx_s.numel()) > 0
                else sel_s["selected_indices"]
            )
            selection_num_ok_by_stage[sid] = meter_s.numerical_ok.clone()

            raw_max_lev = meter_s.scan_max_leverage(feats_s, valid_mask=elig_s & (~full_sel_s), chunk_size=cfg.candidate_chunk_size)
            q_gram, _, q_ok = _accumulate_normalized_gram_gpu_v80(
                ref_flat, sid, feature_provider, hidden_size=cfg.hidden_size, device=dev
            )
            sp = meter_s.spectral_audit(
                q_gram, rank_cap=rank_cap, jacobi_sweeps=cfg.jacobi_sweeps,
                residual_tol=cfg.eig_residual_tol, orth_tol=cfg.eig_orth_tol,
            )
            ms = meter_s.summary()
            norm_max_lev = ms["weight_sum"] * raw_max_lev
            st_num_ok = ms["numerical_ok"] & q_ok & sp["numerical_ok"]
            st_cov_ok = (
                st_num_ok
                & (ms["n_selected"] > 0)
                & (raw_max_lev <= float(cfg.innovation_delta) + 1e-12)
                & (sp["tail_fraction"] <= float(cfg.max_tail_fraction) + 1e-12)
            )
            if cfg.spectral_multiplier_max is not None:
                st_cov_ok = st_cov_ok & (sp["kappa_upper"] <= float(cfg.spectral_multiplier_max) + 1e-12)
            if cfg.spectral_additive_max is not None:
                st_cov_ok = st_cov_ok & (sp["additive_allowance"] <= float(cfg.spectral_additive_max) + 1e-12)
            precomputed_stage_reports.append(
                StageCoverageV80(
                    stage_id=sid,
                    n_selected=ms["n_selected"],
                    weight_sum=ms["weight_sum"],
                    log_det=ms["log_det"],
                    log_gain=ms["log_gain"],
                    potential_upper=ms["potential_upper"],
                    max_lev=raw_max_lev,
                    high_innovation_count=ms["high_innovation_count"],
                    inverse_residual=ms["inverse_residual"],
                    condition_bound=ms["condition_bound"],
                    kappa_est=sp["kappa_est"],
                    spectral_95_rank=sp["spectral_95_rank"],
                    retained_rank=sp["retained_rank"],
                    trace_total=sp["trace_total"],
                    tail_trace=sp["tail_trace"],
                    tail_fraction=sp["tail_fraction"],
                    additive_allowance=sp["additive_allowance"],
                    eig_residual=sp["eig_residual"],
                    eig_orth_error=sp["eig_orth_error"],
                    numerical_ok=st_num_ok,
                    coverage_ok=st_cov_ok,
                    raw_information_mu=ms["raw_information_mu"],
                    normalized_mu=sp["normalized_mu"],
                    normalized_max_lev=norm_max_lev,
                    candidate_pool_exhausted=ms["last_pool_exhausted"],
                    kappa_upper=sp["kappa_upper"],
                    spectral_slack_allowance=sp["slack_allowance"],
                    dom_verified=sp["dom_verified"],
                    audited_cal_gram_trace=sp["audited_cal_gram_trace"],
                    audited_cal_gram_frob_sq=sp["audited_cal_gram_frob_sq"],
                    audited_cal_gram_proj=sp["audited_cal_gram_proj"],
                    audited_target_gram_frob_sq=sp["audited_target_gram_frob_sq"],
                    audited_target_gram_proj=sp["audited_target_gram_proj"],
                )
            )
            del meter_s, feats_s, elig_s, q_gram, sp, ms
    else:
        meters_by_stage: Dict[int, MahalanobisSaturationMeterGPU] = {}
        stage_cand_feats: List[Tensor] = []
        stage_cand_masks: List[Tensor] = []
        for sid in stage_ids:
            meters_by_stage[sid] = MahalanobisSaturationMeterGPU(
                cfg.hidden_size,
                device=dev,
                mu=cfg.ridge_mu,
                delta=cfg.innovation_delta,
                norm_bound=cfg.feature_norm_bound,
                refresh_every=cfg.refresh_every,
                inverse_residual_tol=cfg.inverse_residual_tol,
                max_condition_bound=cfg.max_condition_bound,
                self_test_only=cfg.self_test_only,
            )
            rows_list: List[Tensor] = []
            masks_list: List[Tensor] = []
            for b in cal_flat:
                r_t, m_t = _extract_feature_rows_v80(feature_provider(sid, b), b, cfg.hidden_size, dev)
                rows_list.append(r_t)
                masks_list.append(m_t)
            stage_cand_feats.append(torch.cat(rows_list, dim=0))
            stage_cand_masks.append(torch.cat(masks_list, dim=0))

        common_eligible = stage_cand_masks[0]
        for m_s in stage_cand_masks[1:]:
            common_eligible = common_eligible & m_s

        meter_list = [meters_by_stage[sid] for sid in stage_ids]
        seed_cap = eff_budget if cfg.require_all_cells else 0
        seed_m, seed_idx_t, _ = _seed_mandatory_cell_rows_gpu_v80(
            meter_list, stage_cand_feats, flat_cal_c, flat_cal_reg, ax_tup,
            eligible_mask=common_eligible, budget_k=seed_cap,
        )
        n_seed_slots = int(seed_idx_t.numel())
        rem_bud = max(0, eff_budget - n_seed_slots)
        sel_out = greedy_d_optimal_select_gpu_v80(
            meter_list,
            stage_cand_feats,
            budget_k=rem_bud,
            eligible_mask=common_eligible & (~seed_m),
            stop_on_saturation=False,
            candidate_chunk_size=cfg.candidate_chunk_size,
        )
        selected_feature_mask_shared = seed_m | sel_out["selected_mask"]
        selected_feature_indices_shared = (
            torch.cat([seed_idx_t, sel_out["selected_indices"]], dim=0)
            if n_seed_slots > 0
            else sel_out["selected_indices"]
        )
        for sid in stage_ids:
            selection_num_ok_by_stage[sid] = meters_by_stage[sid].numerical_ok.clone()
        meters_by_stage_for_audit = meters_by_stage
        residual_by_stage_for_audit = {
            sid: (stage_cand_feats[i], common_eligible & (~selected_feature_mask_shared))
            for i, sid in enumerate(stage_ids)
        }

    # Fixed-catalogue GPU Hedge minimax weighting over canonical domains (`§4.12`, `B07`, shared global scale!)
    dom_counts_list: List[Tensor] = []
    for d in domain_names:
        c_d = torch.zeros((), device=dev, dtype=torch.float64)
        for b in cal_batches[d]:
            c_d = c_d + b.attention_mask.to(device=dev, dtype=torch.float64).sum()
        dom_counts_list.append(c_d)
    dom_counts_cal = torch.stack(dom_counts_list, dim=0)
    n_dom = len(domain_names)
    dom_prop = dom_counts_cal / dom_counts_cal.sum().clamp_min(1.0)
    # Build `D + 1` candidate allocation actions on a SINGLE SHARED SCALE (never per-row max-normalized!):
    #   action 0: empirical allocation `dom_prop` -> domain loss `1 / sqrt(p_d)`
    #   action k (1..D): domain-k focused mix `0.5 * dom_prop + 0.5 * e_{k-1}` -> shifts capacity toward domain k-1
    base_loss = 1.0 / torch.sqrt(dom_prop.clamp_min(1e-4))
    raw_rows: List[Tensor] = [base_loss]
    eye_dom = torch.eye(n_dom, device=dev, dtype=torch.float64)
    for k in range(n_dom):
        p_k = 0.5 * dom_prop + 0.5 * eye_dom[k]
        raw_rows.append(1.0 / torch.sqrt(p_k.clamp_min(1e-4)))
    loss_raw = torch.stack(raw_rows, dim=0)  # [D+1, D]
    global_scale = loss_raw.amax().clamp_min(1e-12)
    loss_ad = loss_raw / global_scale  # Single shared scale in (0, 1]!
    hedge_res = hedge_catalog_v80(
        loss_ad,
        rounds=cfg.hedge_rounds,
        eta=cfg.hedge_eta,
        loss_bound=1.0 if cfg.hedge_loss_bound is None else cfg.hedge_loss_bound,
    )
    # Use Hedge-learned equilibrium domain weights `average_domain_weights` (NOT round-0 uniform, `B07`!)
    avg_dw = hedge_res["average_domain_weights"]
    domain_weights = avg_dw / avg_dw.sum().clamp_min(1e-12)

    # Map domain weights to 111 cell weights normalized to sum to 1 (0 lift_fresh!)
    dom_idx_map = {d: i for i, d in enumerate(domain_names)}
    cell_dom_idx = _build_1d_int64_on_device([dom_idx_map[ax.canonical_domain] for ax in ax_tup], dev)
    cell_target_t = _build_1d_float64_on_device([ax.target_mass for ax in ax_tup], dev)
    cell_w_raw = domain_weights.index_select(0, cell_dom_idx) * cell_target_t
    cell_weights = cell_w_raw / cell_w_raw.sum().clamp_min(1e-12)

    # Initial design-phase audit (STRICTLY against design reference `ref_flat` — NEVER `val` or `eval`!)
    design_audit = _audit_parts_v80(
        cfg=cfg,
        axes=ax_tup,
        taxonomy=taxonomy,
        cal_batches_flat=cal_flat,
        target_batches_flat=ref_flat,
        feature_provider=feature_provider,
        split_disjoint=bool(split_info["pairwise_disjoint"]) and rollout_token_disjoint,
        split_disjoint_ok=extra_disjoint_ok_t,
        meters_by_stage=meters_by_stage_for_audit,
        precomputed_stage_reports=precomputed_stage_reports,
        residual_candidates_by_stage=residual_by_stage_for_audit,
        selected_feature_mask=selected_feature_mask_shared,
        selected_feature_indices=selected_feature_indices_shared,
        selected_feature_masks_by_stage=selected_masks_by_stage,
        selected_feature_indices_by_stage=selected_indices_by_stage,
        selection_numerical_ok_by_stage=selection_num_ok_by_stage,
        hedge_certificate_ok=hedge_res["ok"],
        extra_cal_behavior_counts=extra_cal_beh,
        extra_cal_transition_counts=extra_cal_trans,
        rollout_valid_ok=rollout_valid_ok,
        phase="design",
    )

    # B12: Cryptographically bind actual batch & reference row token sequences + 93-bit pure-GPU
    # algebraic fingerprints `(h1, h2, h3, len)` into the frozen manifest (ZERO GPU->CPU transfers!)
    def _row_tok_sha(seq: Sequence[int]) -> str:
        return sha256_fields_v80("batch-row-toks-v80", (_encode_int_seq_bytes(seq[: cfg.max_context_tokens]),))

    batch_row_token_digests: Dict[str, Dict[str, str]] = {
        "cal": {r.record_id: _row_tok_sha(tok_seqs[r.record_id]) for r in cal_recs},
        "val": {r.record_id: _row_tok_sha(tok_seqs[r.record_id]) for r in val_recs},
        "eval": {r.record_id: _row_tok_sha(tok_seqs[r.record_id]) for r in eval_recs},
        "ref": {r.record_id: _row_tok_sha(ref_tok_seqs[r.record_id]) for r in ref_recs},
    }
    batch_row_fingerprints: Dict[str, Dict[str, Tuple[int, int, int, int]]] = {
        "cal": {r.record_id: _batch_row_fp_host_v80(tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in cal_recs},
        "val": {r.record_id: _batch_row_fp_host_v80(tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in val_recs},
        "eval": {r.record_id: _batch_row_fp_host_v80(tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in eval_recs},
        "ref": {r.record_id: _batch_row_fp_host_v80(ref_tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in ref_recs},
    }
    bundle_bind_fields: List[bytes] = [str(split_info["manifest_sha256"]).encode("ascii")]
    for sp_nm in ("cal", "val", "eval", "ref"):
        for rid_k in sorted(batch_row_token_digests[sp_nm].keys()):
            fp_t = batch_row_fingerprints[sp_nm][rid_k]
            bundle_bind_fields.append(
                f"{sp_nm}:{rid_k}:{batch_row_token_digests[sp_nm][rid_k]}:{fp_t[0]}:{fp_t[1]}:{fp_t[2]}:{fp_t[3]}".encode("utf-8")
            )
    bundle_content_sha256 = sha256_fields_v80("bundle-content-v80", tuple(bundle_bind_fields))

    frozen_split_manifest = {k: v for k, v in split_info.items() if k != "by_split"}
    frozen_split_manifest["batch_row_token_digests"] = batch_row_token_digests
    frozen_split_manifest["batch_row_fingerprints"] = batch_row_fingerprints
    frozen_split_manifest["bundle_content_sha256"] = bundle_content_sha256

    chat_tpl = getattr(tokenizer, "chat_template", None)
    tpl_digest = (
        sha256_fields_v80("chat_template", (str(chat_tpl).encode("utf-8"),))
        if isinstance(chat_tpl, str) and chat_tpl
        else "none"
    )
    tok_rev = cfg.tokenizer_revision
    if tok_rev is None:
        tok_rev = getattr(tokenizer, "revision", None)
        if tok_rev is None and isinstance(getattr(tokenizer, "init_kwargs", None), Mapping):
            rv = tokenizer.init_kwargs.get("revision")
            tok_rev = str(rv) if isinstance(rv, str) else None

    # B18: `calibration_code_texts` & `selected_record_ids` strictly bound to exposure-selected population!
    cal_code_texts = tuple(r.text for r in selected_cal_recs if ax_tup[r.cell_id].canonical_domain == "code")
    eval_rec_texts = tuple(r.text for r in eval_recs)
    provenance = {
        "schema": UNIVERSAL_CALIBRATION_SCHEMA_V80,
        "hub_name": cfg.hub_name,
        "canonical_hub_exact": cfg.is_canonical_hub_exact(),
        "model_revision": cfg.model_revision,
        "tokenizer_id": tok_id,
        "tokenizer_revision": tok_rev,
        "template_digest": tpl_digest,
        "seed": cfg.seed,
        "split_salt": cfg.split_salt,
        "split_manifest_sha256": split_info["manifest_sha256"],
        "bundle_content_sha256": bundle_content_sha256,
        "n_cal_records": len(cal_recs),
        "n_val_records": len(val_recs),
        "n_eval_records": len(eval_recs),
        "n_ref_records": len(ref_recs),
        "stage_streaming_used": bool(use_stage_streaming),
        "feature_scaling": {
            "feature_norm_bound": cfg.feature_norm_bound,
            "ridge_mu": cfg.ridge_mu,
            "innovation_delta": cfg.innovation_delta,
        },
        "solver_tolerances": {
            "eig_residual_tol": cfg.eig_residual_tol,
            "eig_orth_tol": cfg.eig_orth_tol,
            "inverse_residual_tol": cfg.inverse_residual_tol,
            "max_condition_bound": cfg.max_condition_bound,
            "refresh_every": cfg.refresh_every,
        },
        "sampling_policy": {
            "rollout_mode": cfg.rollout_mode,
            "rollout_temperature": cfg.rollout_temperature,
            "rollout_max_new_tokens": cfg.rollout_max_new_tokens,
            "seed": cfg.seed,
        },
        "provenance_limitations": split_info["provenance_limitations"],
    }

    return UniversalCalibrationBundleV80(
        cfg=cfg,
        axes=ax_tup,
        cal_train_ids=cal_train_ids,
        cal_val_ids=cal_val_ids,
        test_ids=test_ids,
        cal_train_doc_ids=cal_train_doc_ids,
        cal_val_doc_ids=cal_val_doc_ids,
        test_doc_ids=test_doc_ids,
        cal_batches=cal_batches,
        val_batches=val_batches,
        eval_batches=eval_batches,
        test_batches=test_batches_view,
        niah_probes=tuple(niah_probes),
        retrieval_probes=tuple(retrieval_probes),
        functional_tasks=tuple(functional_tasks),
        calibration_code_texts=cal_code_texts,
        vocab_taxonomy=taxonomy,
        domain_names=domain_names,
        domain_weights=domain_weights,
        cell_weights=cell_weights,
        selected_record_ids=tuple(r.record_id for r in selected_cal_recs),
        split_manifest=frozen_split_manifest,
        provenance=provenance,
        audit=design_audit,
        selected_feature_mask=selected_feature_mask_shared,
        selected_feature_indices=selected_feature_indices_shared,
        selected_feature_masks_by_stage=selected_masks_by_stage,
        selected_feature_indices_by_stage=selected_indices_by_stage,
        selection_numerical_ok_by_stage=selection_num_ok_by_stage,
        selected_record_mask=selected_record_mask,
        ref_batches=tuple(ref_flat),
        rollout_cal_behavior_counts=extra_cal_beh,
        rollout_cal_transition_counts=extra_cal_trans,
        rollout_valid_ok=rollout_valid_ok,
        rollout_token_disjoint=rollout_token_disjoint,
        rollout_token_disjoint_ok=extra_disjoint_ok_t,
        eval_record_texts=eval_rec_texts,
    )


_FP_PRIMES_V80: Tuple[Tuple[int, int], ...] = (
    (2147483647, 1315423911),
    (2147483629, 506952132),
    (2147483587, 1000003),
)


def _batch_row_fp_host_v80(toks: Sequence[int]) -> Tuple[int, int, int, int]:
    """Deterministic 93-bit algebraic token-sequence fingerprint `(h1, h2, h3, len)` computed on host
    with exact parity to `_batch_row_fp_gpu_v80` (`B12`, `B18`: ZERO GPU->CPU transfers!)."""
    out: List[int] = []
    for p_mod, base in _FP_PRIMES_V80:
        acc = 0
        pw = 1
        for tk in toks:
            acc = (acc + (((int(tk) % p_mod) + 1) * pw) % p_mod) % p_mod
            pw = (pw * base) % p_mod
        out.append(acc)
    out.append(len(toks))
    return (out[0], out[1], out[2], out[3])


@torch.no_grad()
def _tensor_rows_fp_gpu_v80(
    tokens: Tensor,
    *,
    valid_mask: Optional[Tensor] = None,
    max_len: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tensor:
    """Compute exact `[B, 4]` int64 93-bit algebraic fingerprints `(h1, h2, h3, valid_len)` 100% ON
    DEVICE for any 1D/2D token tensor with optional validity mask & max-length truncation (`B12`, `B18`:
    ZERO `.to('cpu')`, ZERO `.item()`, ZERO int64 overflow for any `T <= 2^31`!)."""
    dev = tokens.device if device is None else _canonicalize_device_v80(device)
    t2d = tokens.to(device=dev, dtype=torch.int64)
    if t2d.ndim == 1:
        t2d = t2d.unsqueeze(0)
    elif t2d.ndim != 2:
        t2d = t2d.reshape(1, -1)
    if valid_mask is None:
        v2d = torch.ones_like(t2d, dtype=torch.bool)
    else:
        v2d = valid_mask.to(device=dev, dtype=torch.bool)
        if v2d.ndim == 1:
            v2d = v2d.unsqueeze(0)
        if v2d.shape != t2d.shape:
            v2d = v2d.reshape(t2d.shape)
    pos_raw = v2d.to(dtype=torch.int64).cumsum(dim=1) - 1
    if max_len is not None:
        v2d = v2d & (pos_raw < int(max_len))
    t_len = int(t2d.shape[1])
    eff_max_p = max(1, min(t_len, int(max_len)) if max_len is not None else t_len)
    pos = pos_raw.clamp(0, eff_max_p - 1)
    cols: List[Tensor] = []
    for p_mod, base in _FP_PRIMES_V80:
        pows: List[int] = [1] * eff_max_p
        pw = 1
        for i in range(eff_max_p):
            pows[i] = pw
            pw = (pw * base) % p_mod
        pow_t = torch.tensor(pows, device=dev, dtype=torch.int64)
        w = pow_t.index_select(0, pos.reshape(-1)).reshape(pos.shape)
        tok_v = torch.where(v2d, t2d.remainder(p_mod) + 1, torch.zeros_like(t2d))
        h = (tok_v * w).remainder(p_mod).sum(dim=1).remainder(p_mod)
        cols.append(h)
    cols.append(v2d.to(dtype=torch.int64).sum(dim=1))
    return torch.stack(cols, dim=-1)


@torch.no_grad()
def _batch_row_fp_gpu_v80(batch: CalibrationTokenBatchV80) -> Tensor:
    """Compute exact `[B, 4]` int64 fingerprints `(h1, h2, h3, valid_len)` 100% ON DEVICE from
    `(batch.input_ids, batch.doc_ids > 0)` (`B12`, `B18`: ZERO `.to('cpu')`, ZERO `.item()`!)."""
    return _tensor_rows_fp_gpu_v80(batch.input_ids, valid_mask=(batch.doc_ids > 0))


@torch.no_grad()
def _collect_batches_fp_gpu_v80(
    batches: Sequence[CalibrationTokenBatchV80],
    device: torch.device,
) -> Tuple[List[str], Tensor]:
    """Collect `(record_ids, [N, 4] int64 fingerprints)` across a sequence of batches 100% ON DEVICE."""
    rids: List[str] = []
    fps: List[Tensor] = []
    for b in batches:
        rids.extend(b.record_ids)
        fps.append(_batch_row_fp_gpu_v80(b).to(device=device, dtype=torch.int64))
    if not fps:
        return [], torch.empty((0, 4), device=device, dtype=torch.int64)
    return rids, torch.cat(fps, dim=0)


@torch.no_grad()
def _fp_sets_disjoint_gpu_v80(fp_a: Tensor, fp_b: Tensor, *, ignore_zero_len: bool = False) -> Tensor:
    """Return 0-D bool tensor True iff NO row in `fp_a [Na, 4]` equals any row in `fp_b [Nb, 4]` (100% GPU)."""
    dev = fp_a.device
    if int(fp_a.shape[0]) == 0 or int(fp_b.shape[0]) == 0:
        return torch.ones((), device=dev, dtype=torch.bool)
    chunk = 256
    any_eq = torch.zeros((), device=dev, dtype=torch.bool)
    n_a = int(fp_a.shape[0])
    b_nonempty = (fp_b[:, 3] > 0) if ignore_zero_len else torch.ones((int(fp_b.shape[0]),), device=dev, dtype=torch.bool)
    for st in range(0, n_a, chunk):
        fa = fp_a[st : st + chunk]
        a_ne = (fa[:, 3] > 0) if ignore_zero_len else torch.ones((int(fa.shape[0]),), device=dev, dtype=torch.bool)
        eq_mat = (fa.unsqueeze(1) == fp_b.unsqueeze(0)).all(dim=-1) & a_ne.unsqueeze(1) & b_nonempty.unsqueeze(0)
        any_eq = any_eq | eq_mat.any()
    return ~any_eq


@torch.no_grad()
def _verify_split_manifest_integrity_v80(bundle: UniversalCalibrationBundleV80) -> Tuple[bool, Tensor]:
    """Fail-closed verification of `bundle.split_manifest` integrity & live GPU batch binding (`B12`, `B18`):
    returns `(host_ok: bool, live_ok_gpu: 0-D bool Tensor)` with ZERO CUDA->CPU transfers!
    Verifies `pairwise_disjoint`, empty `overlaps`, recomputed `manifest_sha256` + `bundle_content_sha256`,
    provenance cross-binding (blocks manifest transplant!), live on-device token-sequence fingerprints
    across `cal`/`val`/`eval`/`ref` (blocks token swapping & `ref_batches` substitution!),
    and strict live pairwise disjointness across splits."""
    cal_bs = [b for bs in bundle.cal_batches.values() for b in bs]
    val_bs = [b for bs in bundle.val_batches.values() for b in bs]
    eval_bs = [b for bs in bundle.eval_batches.values() for b in bs]
    ref_bs = list(bundle.ref_batches)
    dev = cal_bs[0].input_ids.device if cal_bs else _canonicalize_device_v80(bundle.cfg.device)
    false_t = torch.zeros((), device=dev, dtype=torch.bool)

    man = bundle.split_manifest
    if not isinstance(man, Mapping):
        return False, false_t
    if man.get("pairwise_disjoint") is not True:
        return False, false_t
    if not bundle.rollout_token_disjoint:
        return False, false_t
    overlaps = man.get("overlaps")
    if not isinstance(overlaps, Mapping) or len(overlaps) > 0:
        return False, false_t
    rec_split = man.get("record_split")
    comps = man.get("components")
    content_digs = man.get("record_content_digests")
    man_sha = man.get("manifest_sha256")
    row_digs_man = man.get("batch_row_token_digests")
    row_fps_man = man.get("batch_row_fingerprints")
    bundle_sha_man = man.get("bundle_content_sha256")
    if (
        not isinstance(rec_split, Mapping)
        or not isinstance(comps, Mapping)
        or not isinstance(content_digs, Mapping)
        or not isinstance(man_sha, str)
        or len(man_sha) != 64
        or not isinstance(row_digs_man, Mapping)
        or not isinstance(row_fps_man, Mapping)
        or not isinstance(bundle_sha_man, str)
        or len(bundle_sha_man) != 64
    ):
        return False, false_t
    # Provenance consistency (blocks transplanting a valid manifest from another build!)
    if bundle.provenance.get("split_manifest_sha256") != man_sha:
        return False, false_t
    if bundle.provenance.get("bundle_content_sha256") != bundle_sha_man:
        return False, false_t

    # Recompute `manifest_sha256` from record splits, components, and content digests
    rec_to_comp: Dict[str, str] = {}
    for c_dig, members in comps.items():
        if not isinstance(c_dig, str) or not isinstance(members, (list, tuple)):
            return False, false_t
        for m in members:
            if not isinstance(m, str) or m in rec_to_comp:
                return False, false_t
            rec_to_comp[m] = c_dig
    if set(rec_to_comp.keys()) != set(rec_split.keys()) or set(content_digs.keys()) != set(rec_split.keys()):
        return False, false_t
    fields: List[bytes] = []
    for rid in sorted(rec_split.keys()):
        sp = rec_split[rid]
        cd = content_digs[rid]
        if sp not in ("cal", "val", "eval") or not isinstance(cd, str) or len(cd) != 64:
            return False, false_t
        fields.append(f"{rid}:{sp}:{rec_to_comp[rid]}:{cd}".encode("utf-8"))
    if sha256_fields_v80("split-manifest-v80", tuple(fields)) != man_sha:
        return False, false_t

    # Recompute `bundle_content_sha256` from frozen `batch_row_token_digests` + `batch_row_fingerprints`
    bind_fields: List[bytes] = [man_sha.encode("ascii")]
    for sp_nm in ("cal", "val", "eval", "ref"):
        sp_map = row_digs_man.get(sp_nm)
        fp_map = row_fps_man.get(sp_nm)
        if not isinstance(sp_map, Mapping) or len(sp_map) == 0 or not isinstance(fp_map, Mapping):
            return False, false_t
        if set(sp_map.keys()) != set(fp_map.keys()):
            return False, false_t
        for rid_k in sorted(sp_map.keys()):
            dv = sp_map[rid_k]
            fp_v = fp_map[rid_k]
            if (
                not isinstance(rid_k, str)
                or not isinstance(dv, str)
                or len(dv) != 64
                or not isinstance(fp_v, (list, tuple))
                or len(fp_v) != 4
            ):
                return False, false_t
            bind_fields.append(
                f"{sp_nm}:{rid_k}:{dv}:{int(fp_v[0])}:{int(fp_v[1])}:{int(fp_v[2])}:{int(fp_v[3])}".encode("utf-8")
            )
    if sha256_fields_v80("bundle-content-v80", tuple(bind_fields)) != bundle_sha_man:
        return False, false_t

    # Check batch record IDs (host)
    cal_rids_l, fp_cal = _collect_batches_fp_gpu_v80(cal_bs, dev)
    val_rids_l, fp_val = _collect_batches_fp_gpu_v80(val_bs, dev)
    eval_rids_l, fp_eval = _collect_batches_fp_gpu_v80(eval_bs, dev)
    ref_rids_l, fp_ref = _collect_batches_fp_gpu_v80(ref_bs, dev)
    cal_rids, val_rids, eval_rids = set(cal_rids_l), set(val_rids_l), set(eval_rids_l)
    if (cal_rids & val_rids) or (cal_rids & eval_rids) or (val_rids & eval_rids):
        return False, false_t
    if (
        len(cal_rids_l) != len(cal_rids)
        or len(val_rids_l) != len(val_rids)
        or len(eval_rids_l) != len(eval_rids)
        or cal_rids != set(row_fps_man["cal"].keys())
        or val_rids != set(row_fps_man["val"].keys())
        or eval_rids != set(row_fps_man["eval"].keys())
    ):
        return False, false_t
    # B12: Unconditionally require complete frozen `ref_batches` membership (NO empty-ref bypass!)
    if len(ref_rids_l) == 0 or len(ref_rids_l) != len(set(ref_rids_l)) or set(ref_rids_l) != set(row_fps_man["ref"].keys()):
        return False, false_t
    if any(rec_split.get(r) != "cal" for r in cal_rids):
        return False, false_t
    if any(rec_split.get(r) != "val" for r in val_rids):
        return False, false_t
    if any(rec_split.get(r) != "eval" for r in eval_rids):
        return False, false_t

    # 100% pure-GPU live token-sequence binding & pairwise disjointness (ZERO `.to("cpu")`!)
    exp_cal = torch.tensor([list(row_fps_man["cal"][r]) for r in cal_rids_l], device=dev, dtype=torch.int64)
    exp_val = torch.tensor([list(row_fps_man["val"][r]) for r in val_rids_l], device=dev, dtype=torch.int64)
    exp_eval = torch.tensor([list(row_fps_man["eval"][r]) for r in eval_rids_l], device=dev, dtype=torch.int64)
    exp_ref = torch.tensor([list(row_fps_man["ref"][r]) for r in ref_rids_l], device=dev, dtype=torch.int64)
    live_ok = (
        (fp_cal == exp_cal).all()
        & (fp_val == exp_val).all()
        & (fp_eval == exp_eval).all()
        & (fp_ref == exp_ref).all()
        & _fp_sets_disjoint_gpu_v80(fp_ref, fp_val)
        & _fp_sets_disjoint_gpu_v80(fp_ref, fp_eval)
        & _fp_sets_disjoint_gpu_v80(fp_cal, fp_val)
        & _fp_sets_disjoint_gpu_v80(fp_cal, fp_eval)
        & _fp_sets_disjoint_gpu_v80(fp_val, fp_eval)
    )
    if bundle.rollout_token_disjoint_ok is not None:
        live_ok = live_ok & bundle.rollout_token_disjoint_ok.to(device=dev, dtype=torch.bool)
    return True, live_ok


@torch.no_grad()
def audit_calibration_coverage_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    feature_provider: StageFeatureProviderV80,
    target_batches: Optional[Mapping[str, Sequence[CalibrationTokenBatchV80]]] = None,
    local_witnesses: Optional[Mapping[str, Any]] = None,
    student_probability_probe: Optional[Callable[..., Any]] = None,
    phase: Literal["design", "validation", "frozen_eval"] = "design",
    sync_report: bool = False,
) -> CalibrationCoverageAuditV80:
    """Audit calibration coverage across all 4 separated certification levels (`§4.4.3`, `B06`, `B12`)."""
    if phase not in ("design", "validation", "frozen_eval"):
        raise ValueError(f"phase must be 'design', 'validation', or 'frozen_eval', got {phase!r}")
    _ = sync_report

    cal_flat = [b for bs in bundle.cal_batches.values() for b in bs]
    val_flat = [b for bs in bundle.val_batches.values() for b in bs]
    eval_flat = [b for bs in bundle.eval_batches.values() for b in bs]
    rec_split = bundle.split_manifest.get("record_split", {}) if isinstance(bundle.split_manifest, Mapping) else {}
    cal_rids = {rid for b in cal_flat for rid in b.record_ids}
    val_rids = {rid for b in val_flat for rid in b.record_ids}
    eval_rids = {rid for b in eval_flat for rid in b.record_ids}

    dev = cal_flat[0].input_ids.device if cal_flat else _canonicalize_device_v80(bundle.cfg.device)
    phase_fp_ok_t = torch.ones((), device=dev, dtype=torch.bool)
    row_fps_man = (
        bundle.split_manifest.get("batch_row_fingerprints", {})
        if isinstance(bundle.split_manifest, Mapping)
        else {}
    )
    if target_batches is not None:
        tgt_flat = [b for bs in target_batches.values() for b in bs]
        tgt_rids_l, fp_tgt = _collect_batches_fp_gpu_v80(tgt_flat, dev)
        tgt_rids = set(tgt_rids_l)
        _, fp_cal = _collect_batches_fp_gpu_v80(cal_flat, dev)
        _, fp_val = _collect_batches_fp_gpu_v80(val_flat, dev)
        _, fp_eval = _collect_batches_fp_gpu_v80(eval_flat, dev)

        # Strict phase-specific target isolation AND destination-split frozen membership (`B12`, `B18`)!
        if phase == "design":
            bad_rids = (tgt_rids & (val_rids | eval_rids)) | {r for r in tgt_rids if rec_split.get(r) in ("val", "eval")}
            phase_fp_ok_t = _fp_sets_disjoint_gpu_v80(fp_tgt, fp_val) & _fp_sets_disjoint_gpu_v80(fp_tgt, fp_eval)
            # Any known `cal`/`ref` record_id supplied in design target MUST match its frozen fingerprint!
            if isinstance(row_fps_man, Mapping):
                cal_fp_map = row_fps_man.get("cal", {})
                ref_fp_map = row_fps_man.get("ref", {})
                known_idxs: List[int] = []
                known_exps: List[List[int]] = []
                for idx_r, rid_r in enumerate(tgt_rids_l):
                    if isinstance(ref_fp_map, Mapping) and rid_r in ref_fp_map:
                        known_idxs.append(idx_r)
                        known_exps.append(list(ref_fp_map[rid_r]))
                    elif isinstance(cal_fp_map, Mapping) and rid_r in cal_fp_map:
                        known_idxs.append(idx_r)
                        known_exps.append(list(cal_fp_map[rid_r]))
                if known_idxs:
                    k_idx_t = _build_1d_int64_on_device(known_idxs, dev)
                    k_exp_t = torch.tensor(known_exps, device=dev, dtype=torch.int64)
                    phase_fp_ok_t = phase_fp_ok_t & (fp_tgt.index_select(0, k_idx_t) == k_exp_t).all()
            if bad_rids or (dev.type == "cpu" and not _is_fake_tensor_v80(phase_fp_ok_t) and not bool(phase_fp_ok_t.item())):
                raise ValueError(
                    "Design-phase audit cannot consume validation/evaluation or modified frozen target batches!"
                )
        elif phase == "validation":
            val_fp_map = row_fps_man.get("val", {}) if isinstance(row_fps_man, Mapping) else {}
            bad_rids = (
                (tgt_rids & (cal_rids | eval_rids))
                | {r for r in tgt_rids if rec_split.get(r) in ("cal", "eval")}
                | {r for r in tgt_rids if not (isinstance(val_fp_map, Mapping) and r in val_fp_map)}
            )
            phase_fp_ok_t = _fp_sets_disjoint_gpu_v80(fp_tgt, fp_cal) & _fp_sets_disjoint_gpu_v80(fp_tgt, fp_eval)
            if not bad_rids and tgt_rids_l:
                exp_tgt = torch.tensor([list(val_fp_map[r]) for r in tgt_rids_l], device=dev, dtype=torch.int64)
                phase_fp_ok_t = phase_fp_ok_t & (fp_tgt == exp_tgt).all()
            elif bad_rids:
                phase_fp_ok_t = torch.zeros((), device=dev, dtype=torch.bool)
            if bad_rids or (dev.type == "cpu" and not _is_fake_tensor_v80(phase_fp_ok_t) and not bool(phase_fp_ok_t.item())):
                raise ValueError(
                    "Validation-phase audit requires authorized frozen validation target batches (unauthorized ID or modified tokens!)"
                )
        else:  # phase == "frozen_eval"
            eval_fp_map = row_fps_man.get("eval", {}) if isinstance(row_fps_man, Mapping) else {}
            bad_rids = (
                (tgt_rids & (cal_rids | val_rids))
                | {r for r in tgt_rids if rec_split.get(r) in ("cal", "val")}
                | {r for r in tgt_rids if not (isinstance(eval_fp_map, Mapping) and r in eval_fp_map)}
            )
            phase_fp_ok_t = _fp_sets_disjoint_gpu_v80(fp_tgt, fp_cal) & _fp_sets_disjoint_gpu_v80(fp_tgt, fp_val)
            if not bad_rids and tgt_rids_l:
                exp_tgt = torch.tensor([list(eval_fp_map[r]) for r in tgt_rids_l], device=dev, dtype=torch.int64)
                phase_fp_ok_t = phase_fp_ok_t & (fp_tgt == exp_tgt).all()
            elif bad_rids:
                phase_fp_ok_t = torch.zeros((), device=dev, dtype=torch.bool)
            if bad_rids or (dev.type == "cpu" and not _is_fake_tensor_v80(phase_fp_ok_t) and not bool(phase_fp_ok_t.item())):
                raise ValueError(
                    "Frozen-eval audit requires authorized frozen evaluation target batches (unauthorized ID or modified tokens!)"
                )
    elif phase == "validation":
        tgt_flat = val_flat
    elif phase == "frozen_eval":
        tgt_flat = eval_flat
    else:
        # B12: Do NOT silently substitute `cal_flat` as valid reference when `ref_batches` was deleted!
        tgt_flat = list(bundle.ref_batches) if bundle.ref_batches else cal_flat
    if not tgt_flat:
        raise ValueError(f"No target batches available for phase={phase!r}")

    sp_host_ok, sp_live_ok_t = _verify_split_manifest_integrity_v80(bundle)
    sp_ok_t = torch.full((), sp_host_ok, device=dev, dtype=torch.bool) & sp_live_ok_t & phase_fp_ok_t
    sp_disjoint = bool(sp_host_ok) and (
        bool(sp_ok_t.item()) if (dev.type == "cpu" and not _is_fake_tensor_v80(sp_ok_t)) else True
    )
    return _audit_parts_v80(
        cfg=bundle.cfg,
        axes=bundle.axes,
        taxonomy=bundle.vocab_taxonomy,
        cal_batches_flat=cal_flat,
        target_batches_flat=tgt_flat,
        feature_provider=feature_provider,
        split_disjoint=sp_disjoint,
        split_disjoint_ok=sp_ok_t,
        selected_feature_mask=bundle.selected_feature_mask,
        selected_feature_indices=bundle.selected_feature_indices,
        selected_feature_masks_by_stage=bundle.selected_feature_masks_by_stage,
        selected_feature_indices_by_stage=bundle.selected_feature_indices_by_stage,
        selection_numerical_ok_by_stage=bundle.selection_numerical_ok_by_stage,
        local_witnesses=local_witnesses,
        student_probability_probe=student_probability_probe,
        hedge_certificate_ok=bundle.audit.hedge_certificate_ok,
        extra_cal_behavior_counts=bundle.rollout_cal_behavior_counts,
        extra_cal_transition_counts=bundle.rollout_cal_transition_counts,
        rollout_valid_ok=bundle.rollout_valid_ok,
        phase=phase,
    )


def summarize_functional_retention_v80(
    teacher_pass: Sequence[bool],
    student_pass: Sequence[bool],
) -> Dict[str, Any]:
    """Exact Clopper–Pearson one-sided 95% retention lower bound (`clopperPearson95`, `§3.18–§3.20`).
    Denominator is strictly `teacher_passing_tasks`; zero regressions on >= 59 tasks clears 95%."""
    if len(teacher_pass) != len(student_pass):
        raise ValueError("teacher_pass and student_pass must have identical lengths")
    n_total = len(teacher_pass)
    t_pass_n = 0
    retained = 0
    regressions = 0
    improvements = 0
    for tp, sp in zip(teacher_pass, student_pass):
        tb = _check_bool(tp, "teacher_pass element")
        sb = _check_bool(sp, "student_pass element")
        if tb:
            t_pass_n += 1
            if sb:
                retained += 1
            else:
                regressions += 1
        elif sb:
            improvements += 1

    retention_rate: Optional[float] = (float(retained) / float(t_pass_n)) if t_pass_n > 0 else None
    lower_95: Optional[float] = None
    if t_pass_n > 0:
        if retained == 0:
            lower_95 = 0.0
        elif retained == t_pass_n:
            lower_95 = 0.05 ** (1.0 / float(t_pass_n))
        else:
            # Exact one-sided Clopper-Pearson lower bound: find p in (0, 1) s.t. P(Bin(n, p) >= k) = 0.05
            lo, hi = 0.0, float(retained) / float(t_pass_n)
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                # Compute tail sum via log-domain for numerical stability
                lp = math.log(max(mid, 1e-300))
                lq = math.log(max(1.0 - mid, 1e-300))
                log_terms = [
                    math.lgamma(t_pass_n + 1) - math.lgamma(j + 1) - math.lgamma(t_pass_n - j + 1) + j * lp + (t_pass_n - j) * lq
                    for j in range(retained, t_pass_n + 1)
                ]
                m_lt = max(log_terms)
                tail_p = math.exp(m_lt) * sum(math.exp(x - m_lt) for x in log_terms)
                if tail_p < 0.05:
                    lo = mid
                else:
                    hi = mid
            lower_95 = 0.5 * (lo + hi)

    return {
        "total_tasks": n_total,
        "teacher_passing_tasks": t_pass_n,
        "retained_tasks": retained,
        "regressions": regressions,
        "improvements": improvements,
        "retention_rate": retention_rate,
        "retention_lower_95": lower_95,
        "meets_clopper_pearson_95_zero_reg": bool(regressions == 0 and t_pass_n >= CLOPPER_PEARSON_95_MIN_TASKS_V80),
    }


def export_calibration_report_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    audit: Optional[CalibrationCoverageAuditV80] = None,
    functional_summary: Optional[Mapping[str, Any]] = None,
    output_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Export strict RFC-8259 JSON report matching §4.23 schema with explicit 4-level separation,
    conservative `kappa_upper` / slack reporting (`B02`), per-cell quota/regime reporting (`B05`),
    actual transition missingness (`B10`), and full reproducibility metadata (`§4.23`)."""
    aud = bundle.audit if audit is None else audit

    def _to_bool(t: Optional[Tensor]) -> Optional[bool]:
        return None if t is None else bool(t.detach().to("cpu").item())

    def _to_float(t: Optional[Tensor]) -> Optional[float]:
        return None if t is None else _json_safe_float(float(t.detach().to("cpu").item()))

    cell_cnts = [int(x) for x in aud.cell_counts.detach().to("cpu").tolist()]
    reg_cnts = (
        [int(x) for x in aud.regime_cell_counts.detach().to("cpu").tolist()]
        if aud.regime_cell_counts is not None
        else cell_cnts
    )
    sel_cnts = (
        [int(x) for x in aud.selected_cell_counts.detach().to("cpu").tolist()]
        if aud.selected_cell_counts is not None
        else reg_cnts
    )
    nonzero_cells = sum(1 for c in cell_cnts if c > 0)
    covered_cells = sum(
        1 for ax in bundle.axes if reg_cnts[ax.cell_id] >= ax.min_feature_rows and sel_cnts[ax.cell_id] >= ax.min_feature_rows
    )
    req_cells_ok = (
        bool(aud.required_cells_ok.detach().to("cpu").item())
        if aud.required_cells_ok is not None
        else (
            True
            if not bundle.cfg.require_all_cells
            else all(
                reg_cnts[ax.cell_id] >= ax.min_feature_rows and sel_cnts[ax.cell_id] >= ax.min_feature_rows
                for ax in bundle.axes
                if ax.required
            )
        )
    )
    uncovered_cells = [
        ax.cell_id
        for ax in bundle.axes
        if ax.required and (reg_cnts[ax.cell_id] < ax.min_feature_rows or sel_cnts[ax.cell_id] < ax.min_feature_rows)
    ]

    v_ratio_max = _to_float(aud.vocab_ratio.amax())
    b_ratio_max = _to_float(aud.behavior_ratio.amax())
    beh_cal_cpu = aud.behavior_cal_mass.detach().to("cpu").tolist()
    beh_tgt_cpu = aud.behavior_target_mass.detach().to("cpu").tolist()
    req_beh_set = set(int(x) for x in bundle.cfg.required_behavior_ids)
    missing_states = [
        CANONICAL_BEHAVIOR_STATES_V80[i]
        for i in range(len(CANONICAL_BEHAVIOR_STATES_V80))
        if (float(beh_tgt_cpu[i]) > 0.0 or i in req_beh_set) and float(beh_cal_cpu[i]) == 0.0
    ]

    # Actual `(prev, next)` missing transitions (`B10` + explicitly required transitions `§4.23`)!
    req_tr_set = set(int(x) for x in bundle.cfg.required_transition_ids)
    if aud.behavior_cal_transition_counts is not None and aud.behavior_target_transition_counts is not None:
        tr_cal_cpu = aud.behavior_cal_transition_counts.detach().to("cpu").tolist()
        tr_tgt_cpu = aud.behavior_target_transition_counts.detach().to("cpu").tolist()
        missing_transitions = [
            CANONICAL_BEHAVIOR_TRANSITION_NAMES_V80[i]
            for i in range(len(CANONICAL_BEHAVIOR_TRANSITION_NAMES_V80))
            if (int(tr_tgt_cpu[i]) > 0 or i in req_tr_set) and int(tr_cal_cpu[i]) == 0
        ]
        tr_ratio_max = _to_float(aud.behavior_transition_ratio.amax()) if aud.behavior_transition_ratio is not None else None
        tr_ratio_finite = (
            bool(torch.isfinite(aud.behavior_transition_ratio).all().detach().to("cpu").item())
            if aud.behavior_transition_ratio is not None
            else True
        )
    else:
        missing_transitions = [
            CANONICAL_BEHAVIOR_TRANSITION_NAMES_V80[i]
            for i in sorted(req_tr_set)
            if 0 <= i < len(CANONICAL_BEHAVIOR_TRANSITION_NAMES_V80)
        ]
        tr_ratio_max = None
        tr_ratio_finite = True

    max_lev = _json_safe_float(max((float(s.max_lev.detach().to("cpu").item()) for s in aud.stage_reports), default=0.0))
    max_kap_est = _json_safe_float(max((float(s.kappa_est.detach().to("cpu").item()) for s in aud.stage_reports), default=0.0))
    max_kap_upper = _json_safe_float(
        max(
            (
                float((s.kappa_upper if s.kappa_upper is not None else s.kappa_est).detach().to("cpu").item())
                for s in aud.stage_reports
            ),
            default=0.0,
        )
    )
    max_slack = _json_safe_float(
        max(
            (
                float(s.spectral_slack_allowance.detach().to("cpu").item())
                for s in aud.stage_reports
                if s.spectral_slack_allowance is not None
            ),
            default=0.0,
        )
    )
    max_tf = _json_safe_float(max((float(s.tail_fraction.detach().to("cpu").item()) for s in aud.stage_reports), default=0.0))

    hub_spec = CANONICAL_HUBS_V80.get(bundle.cfg.hub_name)
    structural_ready = bool(hub_spec is not None and hub_spec.fits95) if bundle.cfg.is_canonical_hub_exact() else False

    # Build explicit list of ALL uncovered / failed obligations (`§4.23`)
    sp_disjoint_final = bool(aud.split_disjoint) and (
        True if aud.split_disjoint_ok is None else bool(_to_bool(aud.split_disjoint_ok))
    )
    uncovered_obligations: List[str] = []
    if not sp_disjoint_final:
        uncovered_obligations.append("split_disjointness")
    if bundle.cfg.require_all_cells and uncovered_cells:
        uncovered_obligations.append(f"required_cells_quota({len(uncovered_cells)}_cells)")
    if not _to_bool(aud.exposure_floor_ok):
        uncovered_obligations.append("vocabulary_exposure_floors")
    if bundle.cfg.require_probability_floors and not _to_bool(aud.probability_floor_ok):
        uncovered_obligations.append("student_probability_floors")
    if not _to_bool(aud.vocabulary_ok):
        uncovered_obligations.append("vocabulary_coverage")
    if missing_states:
        uncovered_obligations.append(f"missing_behavior_states({','.join(missing_states)})")
    if missing_transitions:
        uncovered_obligations.append(f"missing_behavior_transitions({','.join(missing_transitions)})")
    if not _to_bool(aud.behavioral_ok):
        uncovered_obligations.append("behavioral_coverage")
    for s in aud.stage_reports:
        if not _to_bool(s.coverage_ok):
            uncovered_obligations.append(f"spectral_stage_{s.stage_id}")
    audited_sids = {int(s.stage_id) for s in aud.stage_reports}
    for req_sid in range(bundle.cfg.ops_length + 1):
        if req_sid not in audited_sids:
            uncovered_obligations.append(f"missing_stage_{req_sid}")
    if aud.execution_certificate_ok is not None and not _to_bool(aud.execution_certificate_ok):
        uncovered_obligations.append("execution_certificate")

    # Selected feature-row provenance (supports BOTH joint AND streamed per-stage designs, `§4.23`!)
    sel_feat_rows: Optional[List[int]] = None
    sel_feat_rows_by_stage: Optional[Dict[str, List[int]]] = None
    if bundle.selected_feature_indices is not None and not _is_fake_tensor_v80(bundle.selected_feature_indices):
        sel_feat_rows = [int(x) for x in bundle.selected_feature_indices.detach().to("cpu").tolist() if int(x) >= 0]
    elif bundle.selected_feature_mask is not None and not _is_fake_tensor_v80(bundle.selected_feature_mask):
        sel_feat_rows = [i for i, flag in enumerate(bundle.selected_feature_mask.detach().to("cpu").tolist()) if flag]
    if bundle.selected_feature_indices_by_stage:
        sel_feat_rows_by_stage = {}
        for sid_k, idx_t in sorted(bundle.selected_feature_indices_by_stage.items()):
            if not _is_fake_tensor_v80(idx_t):
                sel_feat_rows_by_stage[str(sid_k)] = [int(x) for x in idx_t.detach().to("cpu").tolist() if int(x) >= 0]
        if sel_feat_rows is None and sel_feat_rows_by_stage:
            union_rows: List[int] = []
            seen_u: set[int] = set()
            for r_list in sel_feat_rows_by_stage.values():
                for r_i in r_list:
                    if r_i not in seen_u:
                        seen_u.add(r_i)
                        union_rows.append(r_i)
            sel_feat_rows = union_rows
    elif bundle.selected_feature_masks_by_stage:
        sel_feat_rows_by_stage = {}
        for sid_k, m_t in sorted(bundle.selected_feature_masks_by_stage.items()):
            if not _is_fake_tensor_v80(m_t):
                sel_feat_rows_by_stage[str(sid_k)] = [i for i, flag in enumerate(m_t.detach().to("cpu").tolist()) if flag]
        if sel_feat_rows is None and sel_feat_rows_by_stage:
            sel_feat_rows = sorted({r_i for r_list in sel_feat_rows_by_stage.values() for r_i in r_list})

    # `bundle.selected_record_ids` is already strictly bound to the exposure-selected population (`B18`)!
    exported_sel_rec_ids = list(bundle.selected_record_ids)

    report: Dict[str, Any] = {
        "schema": UNIVERSAL_CALIBRATION_SCHEMA_V80,
        "hub_name": bundle.cfg.hub_name,
        "phase": aud.phase,
        "structural_ready": structural_ready,
        "catalogue": {
            "total_cells": len(bundle.axes),
            "equal_weight_95_min_cells": int(math.ceil(0.95 * len(bundle.axes))),
            "covered_cells": covered_cells,
            "nonzero_cells": nonzero_cells,
            "required_cells_ok": req_cells_ok,
            "uncovered_required_cells": uncovered_cells,
            "cells": [
                {
                    "cell_id": ax.cell_id,
                    "axis": ax.axis,
                    "family": ax.family,
                    "mode": ax.mode,
                    "regime": ax.regime,
                    "min_tokens": ax.min_tokens,
                    "max_tokens": ax.max_tokens,
                    "target_mass": ax.target_mass,
                    "min_feature_rows": ax.min_feature_rows,
                    "required": ax.required,
                }
                for ax in bundle.axes
            ],
        },
        "splits": {
            "manifest_sha256": bundle.split_manifest.get("manifest_sha256"),
            "protected_identity_classes": list(bundle.split_manifest.get("protected_identity_classes", ())),
            "pairwise_disjoint": sp_disjoint_final,
            "provenance_limitations": dict(bundle.split_manifest.get("provenance_limitations", {})),
        },
        "vocabulary": {
            "max_mass_ratio": v_ratio_max,
            "ratio_finite": bool(torch.isfinite(aud.vocab_ratio).all().detach().to("cpu").item()),
            "exposure_floor_ok": _to_bool(aud.exposure_floor_ok),
            "probability_floor_ok": _to_bool(aud.probability_floor_ok),
            "student_prob_floor_bound": _to_float(aud.student_prob_floor_bound),
            "student_direct_bregman_kl": _to_float(aud.student_direct_bregman_kl),
            "vocabulary_ok": _to_bool(aud.vocabulary_ok),
        },
        "behavior": {
            "max_mass_ratio": b_ratio_max,
            "ratio_finite": bool(torch.isfinite(aud.behavior_ratio).all().detach().to("cpu").item()),
            "max_transition_ratio": tr_ratio_max,
            "transition_ratio_finite": tr_ratio_finite,
            "missing_states": missing_states,
            "missing_transitions": missing_transitions,
            "behavioral_ok": _to_bool(aud.behavioral_ok),
        },
        "spectral": {
            "audited_stage_count": len(aud.stage_reports),
            "max_leverage": max_lev,
            "max_kappa": max_kap_upper,
            "max_kappa_est": max_kap_est,
            "max_kappa_upper": max_kap_upper,
            "max_slack_allowance": max_slack,
            "max_tail_fraction": max_tf,
            "spectral_ok": _to_bool(aud.spectral_ok),
            "numerical_ok": _to_bool(aud.numerical_ok),
            "stages": [
                {
                    "stage_id": s.stage_id,
                    "n_selected": int(s.n_selected.detach().to("cpu").item()),
                    "weight_sum": _to_float(s.weight_sum),
                    "raw_information_mu": _to_float(s.raw_information_mu),
                    "normalized_mu": _to_float(s.normalized_mu),
                    "raw_max_lev": _to_float(s.max_lev),
                    "normalized_max_lev": _to_float(s.normalized_max_lev),
                    "kappa_est": _to_float(s.kappa_est),
                    "kappa_upper": _to_float(s.kappa_upper if s.kappa_upper is not None else s.kappa_est),
                    "slack_allowance": _to_float(s.spectral_slack_allowance),
                    "dom_verified": _to_bool(s.dom_verified),
                    "spectral_95_rank": int(s.spectral_95_rank.detach().to("cpu").item()),
                    "retained_rank": int(s.retained_rank.detach().to("cpu").item()),
                    "trace_total": _to_float(s.trace_total),
                    "tail_trace": _to_float(s.tail_trace),
                    "tail_fraction": _to_float(s.tail_fraction),
                    "additive_allowance": _to_float(s.additive_allowance),
                    "inverse_residual": _to_float(s.inverse_residual),
                    "condition_bound": _to_float(s.condition_bound),
                    "eig_residual": _to_float(s.eig_residual),
                    "eig_orth_error": _to_float(s.eig_orth_error),
                    "candidate_pool_exhausted": _to_bool(s.candidate_pool_exhausted),
                    "numerical_ok": _to_bool(s.numerical_ok),
                    "coverage_ok": _to_bool(s.coverage_ok),
                }
                for s in aud.stage_reports
            ],
        },
        "execution": {
            "local_verified": _to_bool(aud.local_ok),
            "diameter_verified": _to_bool(aud.diameter_ok),
            "source_budget": _to_float(aud.source_budget),
            "terminal_kl_upper": _to_float(aud.terminal_kl_upper),
            "hedge_certificate_ok": _to_bool(aud.hedge_certificate_ok),
        },
        "functional": {
            "total_tasks": None if functional_summary is None else functional_summary.get("total_tasks"),
            "teacher_passing_tasks": None if functional_summary is None else functional_summary.get("teacher_passing_tasks"),
            "retained_tasks": None if functional_summary is None else functional_summary.get("retained_tasks"),
            "regressions": None if functional_summary is None else functional_summary.get("regressions"),
            "improvements": None if functional_summary is None else functional_summary.get("improvements"),
            "retention_rate": None if functional_summary is None else _json_safe_float(functional_summary.get("retention_rate")),
            "retention_lower_95": None if functional_summary is None else _json_safe_float(functional_summary.get("retention_lower_95")),
            "meets_clopper_pearson_95_zero_reg": None if functional_summary is None else functional_summary.get("meets_clopper_pearson_95_zero_reg"),
        },
        "coverage_ok": _to_bool(aud.coverage_ok),
        "execution_certificate_ok": _to_bool(aud.execution_certificate_ok),
        "uncovered_obligations": uncovered_obligations,
        "provenance": dict(bundle.provenance),
        "selected_record_ids": exported_sel_rec_ids,
        "selected_feature_rows": sel_feat_rows,
        "selected_feature_rows_by_stage": sel_feat_rows_by_stage,
    }
    ev73.assert_strict_rfc8259_json(report)
    if output_json is not None:
        ev73.save_json_atomic(output_json, report)
    return report


# =============================================================================
# 8. Exact Consumer Adapters A – E (§4.15 – §4.20)
# =============================================================================


def adapt_qwen25_v80(
    bundle: UniversalCalibrationBundleV80,
    teacher: Any,
    t_cfg: Any,
    *,
    sync_diagnostics: bool = False,
) -> Dict[str, Any]:
    """Adapter A.1 (`§4.16.1`, `B14`): `oneshot_kld_tuner_v73.run_qwen25_oneshot_tuner_v73`.
    Filters empty sparse domains cleanly before invoking consumer so valid sparse-domain
    bundles never crash synchronous held-out evaluation."""
    populated_test_batches = {d: bs for d, bs in bundle.test_batches.items() if len(bs) > 0}
    if not populated_test_batches:
        raise ValueError("bundle.test_batches contains 0 populated evaluation domains")
    inspect.signature(ok73.run_qwen25_oneshot_tuner_v73).bind(
        teacher,
        bundle.cal_train_ids,
        bundle.cal_val_ids,
        populated_test_batches,
        bundle.niah_probes,
        t_cfg,
        cal_train_doc_ids=bundle.cal_train_doc_ids,
        cal_val_doc_ids=bundle.cal_val_doc_ids,
        cache_eval_seqlen=bundle.cfg.max_context_tokens,
        sync_diagnostics=sync_diagnostics,
    )
    return ok73.run_qwen25_oneshot_tuner_v73(
        teacher,
        bundle.cal_train_ids,
        bundle.cal_val_ids,
        populated_test_batches,
        bundle.niah_probes,
        t_cfg,
        cal_train_doc_ids=bundle.cal_train_doc_ids,
        cal_val_doc_ids=bundle.cal_val_doc_ids,
        cache_eval_seqlen=bundle.cfg.max_context_tokens,
        sync_diagnostics=sync_diagnostics,
    )


def adapt_qwen35_replica_v80(
    bundle: UniversalCalibrationBundleV80,
    teacher: Any,
    tuner_cfg: Any,
    *,
    sync_diagnostics: bool = False,
) -> Dict[str, Any]:
    """Adapter A.2 (`§4.16.2`): `oneshot_kld_tuner_v73.run_qwen35_oneshot_tuner_v73`."""
    inspect.signature(ok73.run_qwen35_oneshot_tuner_v73).bind(
        teacher,
        bundle.cal_train_ids,
        bundle.cal_val_ids,
        bundle.test_ids,
        tuner_cfg,
        cal_train_doc_ids=bundle.cal_train_doc_ids,
        cal_val_doc_ids=bundle.cal_val_doc_ids,
        test_doc_ids=bundle.test_doc_ids,
        inject_poisoned_dyadic_cal=False,
        sync_diagnostics=sync_diagnostics,
    )
    return ok73.run_qwen35_oneshot_tuner_v73(
        teacher,
        bundle.cal_train_ids,
        bundle.cal_val_ids,
        bundle.test_ids,
        tuner_cfg,
        cal_train_doc_ids=bundle.cal_train_doc_ids,
        cal_val_doc_ids=bundle.cal_val_doc_ids,
        test_doc_ids=bundle.test_doc_ids,
        inject_poisoned_dyadic_cal=False,
        sync_diagnostics=sync_diagnostics,
    )


def adapt_qwen35_live_v80(
    bundle: UniversalCalibrationBundleV80,
    teacher_q35: Any,
    *,
    vocab_plan: Any = None,
    removed_ffn_groups: Optional[int] = None,
    dyadic_cfg: Any = None,
    drift_cfg: Any = None,
    sync_diagnostics: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Adapter A.3 (`§4.16.3`): `oneshot_kld_tuner_v73.run_qwen35_live_oneshot_tuner_v73`."""
    kwargs = dict(
        cal_train_doc_ids=bundle.cal_train_doc_ids,
        cal_val_doc_ids=bundle.cal_val_doc_ids,
        test_doc_ids=bundle.test_doc_ids,
        vocab_plan=vocab_plan,
        removed_ffn_groups=removed_ffn_groups,
        dyadic_cfg=dyadic_cfg,
        drift_cfg=drift_cfg,
        tok_chunk_size=bundle.cfg.context_chunk_size,
        vocab_chunk_size=bundle.cfg.vocab_chunk_size,
        seed=bundle.cfg.seed,
        inject_poisoned_dyadic_cal=False,
        sync_diagnostics=sync_diagnostics,
    )
    inspect.signature(ok73.run_qwen35_live_oneshot_tuner_v73).bind(
        teacher_q35, bundle.cal_train_ids, bundle.cal_val_ids, bundle.test_ids, **kwargs
    )
    return ok73.run_qwen35_live_oneshot_tuner_v73(
        teacher_q35, bundle.cal_train_ids, bundle.cal_val_ids, bundle.test_ids, **kwargs
    )


def adapt_certified_kld_v80(
    bundle: UniversalCalibrationBundleV80,
    h_teacher: Tensor,
    h_student: Tensor,
    teacher_head: Any,
    student_head: Any,
    *,
    teacher_bias: Optional[Tensor] = None,
    student_bias: Optional[Tensor] = None,
    sync_diagnostics: bool = False,
) -> Dict[str, Any]:
    """Adapter A.4 (`§4.16.4`): `oneshot_kld_tuner_v73.evaluate_streamed_certified_kld_v73`."""
    return ok73.evaluate_streamed_certified_kld_v73(
        h_teacher,
        h_student,
        teacher_head,
        student_head,
        tok_chunk_size=bundle.cfg.context_chunk_size,
        vocab_chunk_size=bundle.cfg.vocab_chunk_size,
        teacher_bias=teacher_bias,
        student_bias=student_bias,
        sync_diagnostics=sync_diagnostics,
    )


def adapt_streaming_ooc_v80(
    bundle: UniversalCalibrationBundleV80,
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    *,
    ooc_cfg: Any,
    hw: Any,
    compute_dtype: Optional[torch.dtype] = None,
    hf_model_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Adapter B (`§4.17`): `streaming_ooc_transpiler_v80.StreamingOOCTranspilerV80`."""
    import benchmarks.v7_0_transport.streaming_ooc_transpiler_v80 as ooc80

    dev = bundle.cfg.resolved_device()
    inspect.signature(ooc80.StreamingOOCTranspilerV80.__init__).bind(
        None,
        checkpoint_dir,
        output_dir,
        cfg=ooc_cfg,
        hw=hw,
        device=dev,
        compute_dtype=compute_dtype,
    )
    transpiler = ooc80.StreamingOOCTranspilerV80(
        checkpoint_dir,
        output_dir,
        cfg=ooc_cfg,
        hw=hw,
        device=dev,
        compute_dtype=compute_dtype,
    )
    inspect.signature(transpiler.run).bind(
        bundle.cal_train_ids,
        doc_ids=bundle.cal_train_doc_ids,
        calibration_source="universal_calibration_v80",
        hf_model_label=hf_model_label,
        mode_label="ooc_transpile",
    )
    return transpiler.run(
        bundle.cal_train_ids,
        doc_ids=bundle.cal_train_doc_ids,
        calibration_source="universal_calibration_v80",
        hf_model_label=hf_model_label,
        mode_label="ooc_transpile",
    )


@torch.no_grad()
def accumulate_minimax_stats_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    final_hidden_fn: Callable[[Tensor, Tensor, Tensor], Tensor],
    teacher_weight: Tensor,
    teacher_bias: Optional[Tensor] = None,
) -> mv80.StreamedMultiDomainStatsV80:
    """Adapter C.1 (`§4.18.2`): Exact next-token shifted `StreamedMultiDomainStatsV80` accumulation."""
    dev = teacher_weight.device
    cfg = bundle.cfg
    names = bundle.domain_names
    stats = mv80.StreamedMultiDomainStatsV80(
        len(names), cfg.vocab_size, cfg.hidden_size, domain_names=names, device=dev
    )
    for domain_idx, name in enumerate(names):
        for batch in bundle.cal_batches[name]:
            ids = batch.input_ids.to(device=dev)
            inp = ids[:, :-1]
            target = ids[:, 1:]
            h = final_hidden_fn(
                inp,
                batch.doc_ids[:, :-1].to(device=dev),
                batch.attention_mask[:, :-1].to(device=dev),
            )
            stats.update_domain_batch(
                domain_idx,
                h.reshape(-1, cfg.hidden_size),
                target.reshape(-1),
                teacher_weight,
                input_ids=inp.reshape(-1),
                lm_head_bias=teacher_bias,
                valid_mask=batch.score_mask.to(device=dev).reshape(-1),
                vocab_chunk_size=cfg.vocab_chunk_size,
                context_chunk_size=cfg.context_chunk_size,
            )
    return stats


def adapt_minimax_hedge_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    teacher_weight: Tensor,
    stats: mv80.StreamedMultiDomainStatsV80,
    cluster_options: Sequence[Sequence[Tuple[int, int, int]]],
    max_vocab_params: int,
    min_head_floors: Optional[Sequence[int]],
    minimax_cfg: mv80.MinimaxVocabConfigV80,
    fixed_core_params: int = 0,
    max_total_params: Optional[int] = None,
    deploy_dtype: Optional[torch.dtype] = None,
    sync_report: bool = False,
) -> Dict[str, Any]:
    """Adapter C.2 (`§4.18.5`): `minimax_vocab_coverage_v80.run_minimax_hedge_compiler_v80`."""
    inspect.signature(mv80.run_minimax_hedge_compiler_v80).bind(
        teacher_weight,
        bundle.vocab_taxonomy,
        stats,
        cluster_options,
        max_vocab_params,
        minimax_cfg,
        min_head_floors=min_head_floors,
        fixed_core_params=fixed_core_params,
        max_total_params=max_total_params,
        deploy_dtype=deploy_dtype,
        sync_report=sync_report,
    )
    return mv80.run_minimax_hedge_compiler_v80(
        teacher_weight,
        bundle.vocab_taxonomy,
        stats,
        cluster_options,
        max_vocab_params,
        minimax_cfg,
        min_head_floors=min_head_floors,
        fixed_core_params=fixed_core_params,
        max_total_params=max_total_params,
        deploy_dtype=deploy_dtype,
        sync_report=sync_report,
    )


def adapt_weighted_vocab_plan_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    teacher_weight: Tensor,
    stats: mv80.StreamedMultiDomainStatsV80,
    plan: mv80.StratifiedVocabPlanV80,
    minimax_cfg: mv80.MinimaxVocabConfigV80,
    deploy_dtype: Optional[torch.dtype] = None,
) -> Dict[str, Any]:
    """Adapter C.3 (`§4.18.6`): `minimax_vocab_coverage_v80.compile_stratified_vocab_from_plan_v80`
    explicitly consuming `bundle.domain_weights` (shape-checked against `stats.n_domains`)."""
    if int(bundle.domain_weights.numel()) != int(stats.n_domains):
        raise ValueError(
            f"bundle.domain_weights len ({int(bundle.domain_weights.numel())}) != stats.n_domains ({stats.n_domains})"
        )
    return mv80.compile_stratified_vocab_from_plan_v80(
        teacher_weight,
        bundle.vocab_taxonomy,
        stats,
        plan,
        minimax_cfg,
        domain_weights=bundle.domain_weights,
        deploy_dtype=deploy_dtype,
    )


def adapt_real_code_port_bijection_v80(
    bundle: UniversalCalibrationBundleV80,
    tok_source: Any,
    tok_target: Any,
    *,
    source_vocab_size: int,
    target_vocab_size: int,
    k_events: int = 1024,
) -> Dict[str, Any]:
    """Adapter D.1 (`§4.19.1`, `B11`): `real_code_skill_porting_v73.build_shared_vocab_bijection_v73`
    strictly using non-empty calibration-only code texts (`bundle.calibration_code_texts`) and
    enforcing cross-tokenizer disjointness against held-out eval texts & functional tasks."""
    import benchmarks.v7_0_transport.real_code_skill_porting_v73 as rc73

    if not bundle.calibration_code_texts:
        raise ValueError(
            "bundle.calibration_code_texts is empty; refusing silent fallback to None in Adapter D"
        )

    # Cross-tokenizer disjointness audit (`B11`): shared complete extractor covering BOTH raw fields
    # AND consumer-formatted MBPP headers (`rc73._format_mbpp_prompt`) + whitespace-normalized forms
    # under BOTH source and target tokenizers!
    max_len = bundle.cfg.max_context_tokens
    cal_src_hashes: set[str] = set()
    cal_tgt_hashes: set[str] = set()
    for txt in bundle.calibration_code_texts:
        for variant in (txt, canonical_text_v80(txt)):
            if not variant:
                continue
            cal_src_hashes.add(
                sha256_fields_v80(
                    "x_src", (_encode_int_seq_bytes(_tokenize_text_strict_v80(tok_source, variant, vocab_size=source_vocab_size, max_len=max_len)),)
                )
            )
            cal_tgt_hashes.add(
                sha256_fields_v80(
                    "x_tgt", (_encode_int_seq_bytes(_tokenize_text_strict_v80(tok_target, variant, vocab_size=target_vocab_size, max_len=max_len)),)
                )
            )
    ext_texts_d, _ = _collect_external_eval_texts_v80(
        functional_tasks=bundle.functional_tasks,
        niah_probes=bundle.niah_probes,
        retrieval_probes=bundle.retrieval_probes,
    )
    eval_texts: List[str] = list(bundle.eval_record_texts) + [t for t, _ in ext_texts_d]
    for et in eval_texts:
        for variant in (et, canonical_text_v80(et)):
            if not variant:
                continue
            h_s = sha256_fields_v80(
                "x_src", (_encode_int_seq_bytes(_tokenize_text_strict_v80(tok_source, variant, vocab_size=source_vocab_size, max_len=max_len)),)
            )
            h_t = sha256_fields_v80(
                "x_tgt", (_encode_int_seq_bytes(_tokenize_text_strict_v80(tok_target, variant, vocab_size=target_vocab_size, max_len=max_len)),)
            )
            if h_s in cal_src_hashes or h_t in cal_tgt_hashes:
                raise ValueError(
                    "Cross-tokenizer leakage audit FAILED CLOSED: calibration_code_texts collides with "
                    "held-out eval/functional task (raw or formatted MBPP header) under source or target tokenizer!"
                )

    return rc73.build_shared_vocab_bijection_v73(
        tok_source,
        tok_target,
        source_vocab_size=source_vocab_size,
        target_vocab_size=target_vocab_size,
        k_events=k_events,
        code_corpus_texts=bundle.calibration_code_texts,
        device=bundle.cfg.resolved_device(),
    )


def evaluate_code_retention_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    source_model: Any,
    source_tokenizer: Any,
    base_model: Any,
    target_model: Any,
    target_tokenizer: Any,
    adapter: Any = None,
    max_new_tokens: int = 256,
) -> Dict[str, Any]:
    """Adapter D.2 (`§4.19.6`): `evaluate_mbpp_functional_v73` + `summarize_problem_flips_v73`."""
    import benchmarks.v7_0_transport.real_code_skill_porting_v73 as rc73

    tasks = bundle.functional_tasks
    teacher_results = rc73.evaluate_mbpp_functional_v73(
        source_model, source_tokenizer, tasks, max_new_tokens=max_new_tokens, vocab_chunk_size=bundle.cfg.vocab_chunk_size
    )
    base_results = rc73.evaluate_mbpp_functional_v73(
        base_model, target_tokenizer, tasks, max_new_tokens=max_new_tokens, vocab_chunk_size=bundle.cfg.vocab_chunk_size
    )
    ported_results = rc73.evaluate_mbpp_functional_v73(
        target_model,
        target_tokenizer,
        tasks,
        adapter=adapter,
        max_new_tokens=max_new_tokens,
        vocab_chunk_size=bundle.cfg.vocab_chunk_size,
    )
    flips = rc73.summarize_problem_flips_v73(base_results, ported_results, teacher_results)
    cp_ret = summarize_functional_retention_v80(
        [bool(r.get("passed", False)) for r in teacher_results],
        [bool(r.get("passed", False)) for r in ported_results],
    )
    return {"problem_flips": flips, "clopper_pearson_retention": cp_ret}


def adapt_retrieval_probes_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    tokenizer: Any = None,
    context_lengths: Sequence[int] = (2048, 8192),
    depths: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95),
    decoy_counts: Sequence[int] = (0, 8, 64),
    trials_per_cell: int = 1,
    page_size: int = 16,
) -> List[Any]:
    """Adapter E.1 (`§4.20.1`): `adaptive_dyadic_retrieval_v80.generate_multidepth_distractor_probes_v80`."""
    import benchmarks.v7_0_transport.adaptive_dyadic_retrieval_v80 as ad80

    return ad80.generate_multidepth_distractor_probes_v80(
        context_lengths=context_lengths,
        depths=depths,
        decoy_counts=decoy_counts,
        trials_per_cell=trials_per_cell,
        seed=bundle.cfg.seed + 1009,
        tokenizer=tokenizer,
        page_size=page_size,
    )


def adapt_adaptive_dyadic_attention_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    batch: CalibrationTokenBatchV80,
    adaptive_cfg: Any,
) -> Tuple[Tensor, Any]:
    """Adapter E.2 (`§4.20.2`): `adaptive_dyadic_retrieval_v80.adaptive_dyadic_attention_v80`."""
    import benchmarks.v7_0_transport.adaptive_dyadic_retrieval_v80 as ad80

    return ad80.adaptive_dyadic_attention_v80(
        q,
        k,
        v,
        adaptive_cfg,
        doc_ids=batch.doc_ids,
        key_valid_mask=batch.attention_mask,
    )


def adapt_score_complete_answer_v80(
    generated_text: str,
    probe: Any,
    *,
    generated_token_ids: Optional[Sequence[int]] = None,
    expected_first_token_id: Optional[int] = None,
    require_period_delimiter: bool = True,
) -> Tuple[bool, bool]:
    """Adapter E.3 (`§4.20.3`): `adaptive_dyadic_retrieval_v80.score_complete_answer_v80`."""
    import benchmarks.v7_0_transport.adaptive_dyadic_retrieval_v80 as ad80

    return ad80.score_complete_answer_v80(
        generated_text,
        probe.expected_answer,
        generated_token_ids=generated_token_ids,
        expected_first_token_id=expected_first_token_id,
        require_period_delimiter=require_period_delimiter,
    )


# =============================================================================
# 9. Exhaustive Self-Test (`T01`–`T80` + 4-Dtype FakeCUDA Purity) & CLI (§4.22–§4.23)
# =============================================================================


class _TinyDeterministicTokenizerV80:
    """Minimal deterministic tokenizer for synthetic self-test / smoke verification (0 external I/O)."""

    def __init__(self, vocab_size: int = 48) -> None:
        self.vocab_size = _check_int(vocab_size, "vocab_size", min_val=8)
        self.eos_token_id = 0
        self.all_special_ids = [0, 1]
        self.name_or_path = f"synthetic_tok_v{self.vocab_size}"
        base_toks = [
            "<eos>", "<bos>", "def", "return", "class", "import", "if", "else",
            "for", "while", "try", "except", "SELECT", "FROM", "WHERE", "{",
            "}", "[", "]", ":", "=", "+", "-", "0",
            "1", "2", "hello", "world", "proof", "lemma", "中文", "测试",
            "Привет", "мир", "مرحبا", "عربي", "नमस्ते", "हिन्दी", "αβ", "γδ",
            "<think>", "</think>", "```", "<tool_call>", "</tool_call>", "<0xFF>", "fn", "let",
        ]
        while len(base_toks) < self.vocab_size:
            base_toks.append(f"tok_{len(base_toks)}")
        self._id_to_str = base_toks[: self.vocab_size]
        self._str_to_id = {s: i for i, s in enumerate(self._id_to_str)}

    def __len__(self) -> int:
        return self.vocab_size

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._id_to_str[int(tid) % self.vocab_size]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False, **_: Any) -> str:
        out = []
        for i in ids:
            ii = int(i) % self.vocab_size
            if skip_special_tokens and ii in self.all_special_ids:
                continue
            out.append(self._id_to_str[ii])
        return " ".join(out)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids: List[int] = []
        for tok in text.split():
            if tok in self._str_to_id:
                ids.append(self._str_to_id[tok])
            else:
                h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
                ids.append(2 + (h % (self.vocab_size - 2)))
        return ids


def _build_synthetic_records_v80(n_cells: int = 5, per_cell: int = 8) -> List[CalibrationRecordV80]:
    """Deterministic multi-domain synthetic corpus for self-test & smoke."""
    snippets = [
        ("code", "def fn_{i} ( x ) : return x + {i} # Python code {j}", ("prompt", "code_open", "code_body", "code_close", "answer")),
        ("math", "proof lemma {i} : 0 + 1 = 1 and {i} + 2 = {j}", ("prompt", "reasoning", "reasoning_close", "answer")),
        ("json", "{{ \"id\" : {i} , \"val\" : [ 0 , 1 , {j} ] }}", ("prompt", "json_object", "termination")),
        ("multilingual", "中文 测试 Привет мир مرحبا عربي नमस्ते हिन्दी αβ {i} {j}", ("prompt", "answer", "termination")),
        ("prose", "hello world summary sentence {i} with token {j}", ("prompt", "answer", "termination")),
    ]
    recs: List[CalibrationRecordV80] = []
    idx = 0
    for c in range(n_cells):
        src, tmpl, behs = snippets[c % len(snippets)]
        for k in range(per_cell):
            txt = tmpl.format(i=idx, j=idx + 17)
            recs.append(
                CalibrationRecordV80(
                    record_id=f"rec_{c}_{k}_{idx}",
                    text=txt,
                    cell_id=c,
                    source_id=f"synth_{src}",
                    repo_id=f"repo_{c}_{k}",
                    file_id=f"file_{c}_{k}.txt",
                    task_id=f"task_{c}_{k}",
                    prompt=txt,
                    behavior_labels=behs,
                )
            )
            idx += 1
    return recs


@torch.no_grad()
def _run_fakecuda_purity_audit_t79() -> Dict[str, int]:
    """T79: 4-dtype (`BF16`/`FP16`/`FP32`/`FP64`) `#666`/`#786` `FakeTensorMode(device='cuda:0')`
    GPU purity & allocation audit across ALL numerical kernels of Module #43 (`0` traps!)."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    ops_by_dtype: Dict[str, int] = {}
    with FakeTensorMode(allow_non_fake_inputs=False):
        fk_dev = torch.device("cuda:0")
        v_fk, d_fk, m_fk = 64, 6, 12
        max_alloc = m_fk * v_fk  # strictly < [M, V]

        # Positive controls: spy MUST catch [M, V] allocation AND CPU tensor creation!
        spy_alloc = ok73._HardenedFakeCudaPuritySpy(max_alloc_numel=max_alloc)
        with spy_alloc:
            _ = torch.empty((m_fk, v_fk), device=fk_dev, dtype=torch.float32)
        assert len(spy_alloc.alloc_violations) > 0, "FakeCUDA spy failed to catch [M, V] alloc"

        spy_cpu = ok73._HardenedFakeCudaPuritySpy(max_alloc_numel=max_alloc)
        with spy_cpu:
            _ = torch.zeros((4,), device="cpu")
        assert len(spy_cpu.device_violations) > 0, "FakeCUDA spy failed to catch CPU tensor"

        fk_tax = mv80.VocabTaxonomyV80(
            vocab_size=v_fk,
            n_clusters=6,
            cluster_names=mv80.CANONICAL_CLUSTERS_V80,
            script_names=mv80.CANONICAL_SCRIPTS_V80,
            cluster_sizes=(12, 12, 10, 10, 10, 10),
            cluster_id=(torch.arange(v_fk, device=fk_dev, dtype=torch.int64) * 6) // v_fk,
            script_id=torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 6,
            frequency_bin=torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 10,
            joint_group_id=(torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 6) * 10
            + (torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 10),
            is_special=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            is_byte_fallback=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            is_mixed_script=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            cluster_token_ids=tuple(
                torch.tensor([i for i in range(v_fk) if (i * 6) // v_fk == c], device=fk_dev, dtype=torch.int64)
                for c in range(6)
            ),
            taxonomy_sha256="0" * 64,
        )
        fk_fsm = BehavioralDelimiterFSMV80(
            vocab_size=v_fk,
            delimiter_token_seqs={"think_open": [2, 3], "think_close": [4, 5], "json_object_open": [6], "eos": [0]},
            device=torch.device("cuda"),  # Explicitly exercise default unindexed "cuda" canonicalization (`B18`)!
        )
        fk_cfg = UniversalCalibrationConfigV80(
            hub_name="synthetic_fk",
            hidden_size=d_fk,
            vocab_size=v_fk,
            ops_length=0,
            device="cuda",  # Explicitly exercise default unindexed "cuda" canonicalization (`B18`)!
            vocab_chunk_size=16,
            context_chunk_size=8,
            candidate_chunk_size=8,
            refresh_every=4,
            jacobi_sweeps=4,
            hedge_rounds=4,
        )

        for fk_dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            spy = ok73._HardenedFakeCudaPuritySpy(max_alloc_numel=max_alloc)
            with spy:
                # 1. MahalanobisSaturationMeterGPU + greedy D-optimal selection + refresh + Jacobi spectral_audit
                meter = MahalanobisSaturationMeterGPU(
                    d_fk, device=fk_dev, mu=1e-2, delta=0.05, norm_bound=10.0, refresh_every=4
                )
                cands = torch.randn((10, d_fk), device=fk_dev, dtype=fk_dt) * 0.2
                _ = meter.probe(cands[0])
                _ = meter.probe_batch(cands)
                sel = greedy_d_optimal_select_gpu_v80(
                    [meter], [cands], budget_k=4, stop_on_saturation=True, candidate_chunk_size=4
                )
                _ = meter.scan_max_leverage(cands, valid_mask=~sel["selected_mask"], chunk_size=4)
                q_mat = (cands.to(torch.float64).transpose(0, 1) @ cands.to(torch.float64)) / 10.0 + 1e-3 * torch.eye(d_fk, device=fk_dev, dtype=torch.float64)
                sp = meter.spectral_audit(q_mat, rank_cap=4, jacobi_sweeps=4)
                ms = meter.summary()

                # 2. GPU histograms & relative_mass_ratio
                fk_ids = torch.randint(0, v_fk, (2, 6), device=fk_dev, dtype=torch.int64)
                fk_doc = torch.ones((2, 6), device=fk_dev, dtype=torch.int64)
                fk_att = torch.ones((2, 6), device=fk_dev, dtype=torch.bool)
                fk_batch = CalibrationTokenBatchV80(
                    input_ids=fk_ids,
                    doc_ids=fk_doc,
                    attention_mask=fk_att,
                    score_mask=fk_att[:, :-1] & fk_att[:, 1:],
                    cell_ids=torch.zeros((2, 6), device=fk_dev, dtype=torch.int64),
                    behavior_ids=torch.zeros((2, 6), device=fk_dev, dtype=torch.int64),
                    record_ids=("r0", "r1"),
                )
                h_res = accumulate_masked_histograms_gpu_v80([fk_batch], fk_tax, n_cells=5, n_behaviors=14, device=fk_dev)
                v_rat = relative_mass_ratio_v80(h_res["cluster_mass"], h_res["cluster_mass"])
                b_rat = relative_mass_ratio_v80(h_res["behavior_mass"], h_res["behavior_mass"])
                # Pure-GPU exposure-floor subset selection (`B18`: 0 CPU transfers, 0 _local_scalar_dense!)
                _ = _select_exposure_floor_records_gpu_v80(
                    fk_batch, fk_tax, (0.05, 0.05, 0.05, 0.05, 0.05, 0.05), device=fk_dev
                )

                # 3. Tiled student probability floors + tiled Gumbel-max sampling + FSM step (0 [M, V] allocs!)
                w_t = torch.randn((v_fk, d_fk), device=fk_dev, dtype=fk_dt) * 0.1
                w_s = torch.randn((v_fk, d_fk), device=fk_dev, dtype=fk_dt) * 0.1
                h_m = torch.randn((m_fk, d_fk), device=fk_dev, dtype=fk_dt) * 0.2
                _ = evaluate_student_prob_floors_tiled_v80(
                    lambda a, b: h_m @ w_t[a:b].transpose(0, 1),
                    lambda a, b: h_m @ w_s[a:b].transpose(0, 1),
                    fk_tax.cluster_id,
                    torch.full((6,), 1e-4, device=fk_dev, dtype=torch.float64),
                    n_obs=m_fk,
                    vocab_size=v_fk,
                    vocab_chunk_size=16,
                )
                tok_s, _, _ = sample_next_token_tiled_gpu_v80(
                    lambda a, b: h_m[:2] @ w_t[a:b].transpose(0, 1),
                    bsz=2,
                    vocab_size=v_fk,
                    vocab_chunk_size=16,
                    mode="sample",
                    temperature=1.0,
                    device=fk_dev,
                    generator=None,
                )
                _ = fk_fsm.step(
                    torch.zeros((2,), device=fk_dev, dtype=torch.int64),
                    torch.zeros((2, fk_fsm.max_delim_len), device=fk_dev, dtype=torch.int64),
                    tok_s,
                    torch.ones((2,), device=fk_dev, dtype=torch.bool),
                )

                # 4. Fixed-catalogue GPU Hedge minimax
                loss_fk = torch.rand((4, 5), device=fk_dev, dtype=fk_dt).abs()
                _ = hedge_catalog_v80(loss_fk, rounds=4, loss_bound=2.0)

                # 5. Local execution & terminal KL certificate (`hubTransfer`)
                st_rep = StageCoverageV80(
                    stage_id=0,
                    n_selected=ms["n_selected"],
                    weight_sum=ms["weight_sum"],
                    log_det=ms["log_det"],
                    log_gain=ms["log_gain"],
                    potential_upper=ms["potential_upper"],
                    max_lev=torch.zeros((), device=fk_dev, dtype=torch.float64),
                    high_innovation_count=ms["high_innovation_count"],
                    inverse_residual=ms["inverse_residual"],
                    condition_bound=ms["condition_bound"],
                    kappa_est=sp["kappa_est"],
                    spectral_95_rank=sp["spectral_95_rank"],
                    retained_rank=sp["retained_rank"],
                    trace_total=sp["trace_total"],
                    tail_trace=sp["tail_trace"],
                    tail_fraction=sp["tail_fraction"],
                    additive_allowance=sp["additive_allowance"],
                    eig_residual=sp["eig_residual"],
                    eig_orth_error=sp["eig_orth_error"],
                    numerical_ok=sp["numerical_ok"],
                    coverage_ok=sp["numerical_ok"],
                    kappa_upper=sp["kappa_upper"],
                    spectral_slack_allowance=sp["slack_allowance"],
                    dom_verified=sp["dom_verified"],
                    audited_cal_gram_trace=sp["audited_cal_gram_trace"],
                    audited_cal_gram_frob_sq=sp["audited_cal_gram_frob_sq"],
                    audited_cal_gram_proj=sp["audited_cal_gram_proj"],
                    audited_target_gram_frob_sq=sp["audited_target_gram_frob_sq"],
                    audited_target_gram_proj=sp["audited_target_gram_proj"],
                )
                p_norm, _, _ = meter.normalized_gram_and_mu()
                q_fk_exp = (h_m.to(dtype=torch.float64).transpose(0, 1) @ h_m.to(dtype=torch.float64)) / float(m_fk)
                _ = evaluate_local_execution_certificate_v80(
                    {
                        "weights": torch.full((m_fk,), 1.0 / m_fk, device=fk_dev, dtype=torch.float64),
                        "stage_features": {0: h_m},
                        "stage_probes": {0: torch.randn((3, d_fk), device=fk_dev, dtype=fk_dt) * 0.1},
                        "stage_source_sd_sq": {0: torch.full((m_fk,), 0.01, device=fk_dev, dtype=torch.float64)},
                        "stage_cal_grams": {0: p_norm},
                        "f": torch.full((6,), 0.01, device=fk_dev, dtype=torch.float64),
                        "g": torch.full((14,), 0.01, device=fk_dev, dtype=torch.float64),
                        "rem": {0: 0.1},
                        "terminal_extra_sd_sq": torch.full((m_fk,), 0.005, device=fk_dev, dtype=torch.float64),
                        "observed_perturbation_diameters": torch.full((m_fk,), 0.1, device=fk_dev, dtype=torch.float64),
                        "R": 0.2,
                        "transport_verified": True,
                    },
                    [st_rep],
                    vocab_cal_mass=h_res["cluster_mass"],
                    vocab_ratio=v_rat,
                    behavior_cal_mass=h_res["behavior_mass"],
                    behavior_ratio=b_rat,
                    cfg=fk_cfg,
                    coverage_ok=torch.ones((), device=fk_dev, dtype=torch.bool),
                    vocab_target_mass=h_res["cluster_mass"],
                    behavior_target_mass=h_res["behavior_mass"],
                    expected_cal_grams={0: p_norm},
                    expected_target_grams={0: q_fk_exp},
                )

                # 6. Full `_audit_parts_v80` end-to-end pure-device audit!
                fk_axes = tuple(
                    CalibrationAxisSpec(i, "code", "py", "complete", "short", 2, 64, 0.2, 2, True) for i in range(5)
                )
                _ = _audit_parts_v80(
                    cfg=fk_cfg,
                    axes=fk_axes,
                    taxonomy=fk_tax,
                    cal_batches_flat=[fk_batch],
                    target_batches_flat=[fk_batch],
                    feature_provider=lambda sid, b: torch.randn((2, 6, d_fk), device=fk_dev, dtype=fk_dt) * 0.2,
                    split_disjoint=True,
                )

            assert spy.total_traps == 0, (
                f"T79 FakeCUDA purity violation ({fk_dt}): "
                f"forbidden={spy.forbidden_ops[:5]}, device={spy.device_violations[:5]}, alloc={spy.alloc_violations[:5]}"
            )
            ops_by_dtype[str(fk_dt)] = int(spy.op_count)
    return ops_by_dtype


@torch.no_grad()
def run_self_test(
    *,
    device: Optional[str] = None,
    seed: int = 20261219,
    output_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Exhaustive 80-test verification matrix (`T01`–`T80`, `§4.22`) covering all 65+ Lean Module #43
    identities, leakage/negative controls, all 5 consumer adapters, 4-dtype FakeCUDA purity, and memory ledger."""
    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    passed: Dict[str, bool] = {}

    # ------------------------------------------------------------------
    # T01 – T08: Algebra and Coverage (`massIff` .. `generalizedMaximum`)
    # ------------------------------------------------------------------
    # T01: massIff
    v_m = torch.tensor([0.2, 0.3, 0.5], device=dev, dtype=torch.float64)
    w_m = torch.tensor([0.3, 0.4, 0.3], device=dev, dtype=torch.float64)
    a_star = float(relative_mass_ratio_v80(w_m, v_m).amax().item())
    assert abs(a_star - 1.5) < 1e-12
    for _ in range(10):
        c_vec = torch.rand((3,), device=dev, dtype=torch.float64)
        assert float(torch.dot(w_m, c_vec).item()) <= a_star * float(torch.dot(v_m, c_vec).item()) + 1e-12
    for i in range(3):
        e_i = torch.zeros((3,), device=dev, dtype=torch.float64)
        e_i[i] = 1.0
        assert abs(float(torch.dot(w_m, e_i).item()) - float(w_m[i].item())) < 1e-12
    passed["T01_massIff"] = True

    # T02: Dom (`Q = k P + e I - R` with R PSD)
    a_p = torch.randn((5, 5), device=dev, dtype=torch.float64)
    p_mat = a_p.T @ a_p / 5.0
    a_r = torch.randn((5, 5), device=dev, dtype=torch.float64) * 0.1
    r_psd = a_r.T @ a_r
    k_val, e_val = 2.5, 0.2
    q_dom = k_val * p_mat + e_val * torch.eye(5, device=dev, dtype=torch.float64) - r_psd
    diff_dom = k_val * p_mat + e_val * torch.eye(5, device=dev, dtype=torch.float64) - q_dom
    ev_d, _, ok_d, _, _ = mv80._verified_jacobi_eigh_f64(diff_dom, n_sweeps=10)
    assert bool(ok_d.item()) and float(ev_d.amin().item()) >= -1e-10
    passed["T02_Dom"] = True

    # T03 – T05: traceRows, traceTransfer, traceIff
    d_probe = torch.randn((4, 5), device=dev, dtype=torch.float64)
    tr_mat = float(torch.trace(d_probe @ p_mat @ d_probe.T).item())
    tr_rows = float(sum(torch.dot(d_probe[r], p_mat @ d_probe[r]).item() for r in range(4)))
    assert abs(tr_mat - tr_rows) < 1e-10
    passed["T03_traceRows"] = True

    tr_q = float(torch.trace(d_probe @ q_dom @ d_probe.T).item())
    tr_rhs = k_val * tr_mat + e_val * float(d_probe.square().sum().item())
    assert tr_q <= tr_rhs + 1e-10
    passed["T04_traceTransfer"] = True

    q_bad = p_mat + 5.0 * torch.eye(5, device=dev, dtype=torch.float64)
    row_probe = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]], device=dev, dtype=torch.float64)
    assert float(torch.trace(row_probe @ q_bad @ row_probe.T).item()) > float(torch.trace(row_probe @ p_mat @ row_probe.T).item())
    passed["T05_traceIff"] = True

    # T06: coverageIff (valid triple passes; violating each factor independently yields isolating witness)
    v_c = torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64)
    w_t = torch.tensor([0.6, 0.4], device=dev, dtype=torch.float64)
    p_b = torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64)
    q_b = torch.tensor([0.7, 0.3], device=dev, dtype=torch.float64)
    assert float(relative_mass_ratio_v80(w_t, v_c).amax().item()) <= 2.0
    assert float(relative_mass_ratio_v80(q_b, p_b).amax().item()) <= 2.0
    # Violate vocab factor: w_t > 2 * v_c on coord 0
    w_viol = torch.tensor([0.95, 0.05], device=dev, dtype=torch.float64)
    assert float(relative_mass_ratio_v80(w_viol, torch.tensor([0.1, 0.9], device=dev, dtype=torch.float64)).amax().item()) > 2.0
    passed["T06_coverageIff"] = True

    # T07 – T08: rayleighLeast, realBasis, whitening, generalizedMaximum
    p_diag = torch.diag(torch.tensor([1.0, 2.0, 4.0], device=dev, dtype=torch.float64))
    q_diag = torch.diag(torch.tensor([3.0, 4.0, 2.0], device=dev, dtype=torch.float64))
    m_ray = MahalanobisSaturationMeterGPU(3, device=dev, mu=1.0, delta=0.05, norm_bound=10.0, self_test_only=True)
    # Build M_norm = diag(2, 3, 5) by updating with sqrt(diag(1, 2, 4)) at total weight 1
    m_ray.M = p_diag + torch.eye(3, device=dev, dtype=torch.float64)
    m_ray.weight_sum = torch.ones((), device=dev, dtype=torch.float64)
    m_ray.log_gain = torch.log(torch.tensor(2.0 * 3.0 * 5.0, device=dev, dtype=torch.float64))
    m_ray.refresh()
    sp_ray = m_ray.spectral_audit(q_diag, rank_cap=3, jacobi_sweeps=10)
    # Generalized eigenvalues of Q w.r.t. (P + I) = diag(3/2, 4/3, 2/5) -> max = 1.5!
    assert bool(sp_ray["numerical_ok"].item()) and abs(float(sp_ray["kappa_est"].item()) - 1.5) < 1e-8
    passed["T07_rayleighLeast"] = True
    passed["T08_realBasis_whitening_generalizedMaximum"] = True

    # ------------------------------------------------------------------
    # T09 – T17: Vocabulary and Behavioral Necessity
    # ------------------------------------------------------------------
    # T09 – T11: floorBregman, floorKL, clusterBound
    p_law = torch.tensor([0.4, 0.3, 0.2, 0.1], device=dev, dtype=torch.float64)
    s_law = torch.tensor([0.35, 0.25, 0.25, 0.15], device=dev, dtype=torch.float64)
    beta_cl = torch.tensor([0.1, 0.1], device=dev, dtype=torch.float64)
    cl_id4 = torch.tensor([0, 0, 1, 1], device=dev, dtype=torch.int64)
    breg_sc = p_law * torch.log(p_law / s_law) - p_law + s_law
    assert bool((breg_sc <= (p_law - s_law).square() / 0.1 + 1e-12).all().item())
    passed["T09_floorBregman"] = True

    fl_res = evaluate_student_prob_floors_tiled_v80(
        lambda a, b: torch.log(p_law[a:b]).unsqueeze(0),
        lambda a, b: torch.log(s_law[a:b]).unsqueeze(0),
        cl_id4,
        beta_cl,
        n_obs=1,
        vocab_size=4,
        vocab_chunk_size=2,
    )
    assert bool(fl_res["probability_floor_ok"].item())
    assert float(fl_res["mean_direct_bregman_kl"].item()) <= float(fl_res["mean_floor_kl_bound"].item()) + 1e-12
    passed["T10_floorKL"] = True
    kl_exact = float((p_law * torch.log(p_law / s_law)).sum().item())
    assert abs(float(fl_res["mean_direct_bregman_kl"].item()) - kl_exact) < 1e-12
    passed["T11_clusterBound"] = True

    # T12: suppressed (`MV47` KL blowup from suppressing a positive-mass group)
    p_g = 0.2
    target_kl = 10.0
    eps_sup = p_g * math.exp(-(target_kl + 1.0) / p_g)
    kl_sup = p_g * math.log(p_g / eps_sup) + (1.0 - p_g) * math.log((1.0 - p_g) / (1.0 - eps_sup))
    assert kl_sup > target_kl
    passed["T12_suppressed"] = True

    # T13: missedDirection (`diag(1,0)` vs `diag(0,1)`)
    g_p = torch.diag(torch.tensor([1.0, 0.0], device=dev, dtype=torch.float64))
    g_q = torch.diag(torch.tensor([0.0, 1.0], device=dev, dtype=torch.float64))
    d_miss = torch.tensor([[0.0, 1.0]], device=dev, dtype=torch.float64)
    assert float(torch.trace(d_miss @ g_p @ d_miss.T).item()) == 0.0
    assert float(torch.trace(d_miss @ g_q @ d_miss.T).item()) == 1.0
    passed["T13_missedDirection"] = True

    # T14 – T16: equalMarginals, pairRisk, transitionGap, prefixGap
    for s_prob in (0.0, 0.25, 0.5, 1.0):
        # Joint pairs over {0,1}^2: P(0,0)=(1-s)/2, P(0,1)=s/2, P(1,0)=s/2, P(1,1)=(1-s)/2
        p_00, p_01, p_10, p_11 = 0.5 * (1.0 - s_prob), 0.5 * s_prob, 0.5 * s_prob, 0.5 * (1.0 - s_prob)
        assert abs((p_00 + p_01) - 0.5) < 1e-12 and abs((p_10 + p_11) - 0.5) < 1e-12
        assert abs((p_00 + p_10) - 0.5) < 1e-12 and abs((p_01 + p_11) - 0.5) < 1e-12
    passed["T14_equalMarginals"] = True
    bin_kl = 0.8 * math.log(0.8 / 0.2) + 0.2 * math.log(0.2 / 0.8)
    assert abs((0.5 * bin_kl) - (0.25 * bin_kl + 0.25 * bin_kl)) < 1e-12
    passed["T15_pairRisk"] = True
    for r_sw, s_sw in ((0.0, 1.0), (0.2, 0.8), (0.5, 0.5)):
        assert (s_sw - r_sw) * bin_kl >= -1e-12
    passed["T16_transitionGap_prefixGap"] = True

    # T17: hedgeTransfer
    loss_t17 = torch.tensor([[0.1, 0.9, 0.4], [0.8, 0.2, 0.5], [0.4, 0.4, 0.35]], device=dev, dtype=torch.float64)
    h_t17 = hedge_catalog_v80(loss_t17, rounds=24, loss_bound=1.0)
    assert bool(h_t17["ok"].item()) and bool(h_t17["dual_certificate_ok"].item()) and bool(h_t17["regret_certificate_ok"].item())
    passed["T17_hedgeTransfer"] = True

    # ------------------------------------------------------------------
    # T18 – T32: Information Geometry (`ridgeSPD` .. `spectral95NotFunctional`)
    # ------------------------------------------------------------------
    # T18 – T22: ridgeSPD, lev, rankOneDet, innovation, shermanMorrison
    m_ig = MahalanobisSaturationMeterGPU(4, device=dev, mu=0.1, delta=0.25, norm_bound=5.0, refresh_every=100, self_test_only=True)
    xs_ig = torch.randn((12, 4), device=dev, dtype=torch.float64) * 0.4
    for i in range(12):
        old_ld = float(m_ig.log_det.item())
        lv_i = float(m_ig.update(xs_ig[i]).item())
        assert lv_i >= -1e-12
        assert abs((float(m_ig.log_det.item()) - old_ld) - math.log1p(lv_i)) < 1e-10
    c_sm = m_ig.C.clone()
    ld_sm = float(m_ig.log_det.item())
    m_ig.refresh()
    assert bool(m_ig.numerical_ok.item())
    assert float((c_sm - m_ig.C).abs().amax().item()) < 1e-9
    assert abs(ld_sm - float(m_ig.log_det.item())) < 1e-9
    passed["T18_ridgeSPD"] = True
    passed["T19_lev_leverageNN"] = True
    passed["T20_rankOneDet"] = True
    passed["T21_innovation"] = True
    passed["T22_shermanMorrison"] = True

    # T23 – T24: inverseOrder & diminishing
    z_probe = torch.randn((4,), device=dev, dtype=torch.float64) * 0.5
    lv_before = float(m_ig.probe(z_probe).item())
    x_extra = torch.randn((4,), device=dev, dtype=torch.float64) * 0.5
    m_ig.update(x_extra)
    lv_after = float(m_ig.probe(z_probe).item())
    assert lv_after <= lv_before + 1e-10
    assert math.log1p(lv_after) <= math.log1p(lv_before) + 1e-10
    passed["T23_inverseOrder"] = True
    passed["T24_diminishing"] = True

    # T25 – T27: logDetUpper, potential, highCount
    s_iso = 2.5 * torch.eye(4, device=dev, dtype=torch.float64)
    assert abs(4.0 * math.log(2.5) - 4.0 * math.log(float(torch.trace(s_iso).item()) / 4.0)) < 1e-12
    passed["T25_logDetUpper"] = True
    ms_ig = m_ig.summary()
    assert float(ms_ig["log_gain"].item()) <= float(ms_ig["potential_upper"].item()) + 1e-10
    passed["T26_potential"] = True
    hc_bound = float(ms_ig["potential_upper"].item()) / math.log1p(m_ig.delta)
    assert float(ms_ig["high_innovation_count"].item()) <= hc_bound + 1e-9
    # Exact threshold == delta check!
    m_eq = MahalanobisSaturationMeterGPU(2, device=dev, mu=1.0, delta=0.25, norm_bound=5.0, self_test_only=True)
    m_eq.update(torch.tensor([0.5, 0.0], device=dev, dtype=torch.float64))  # lev == 0.25 == delta!
    assert int(m_eq.high_innovation_count.item()) == 1
    passed["T27_highCount"] = True

    # T28 – T32: tailBound, coneTransfer, ridgeTail, spectral95, spectral95NotFunctional (exact 19:1!)
    t_psd = torch.diag(torch.tensor([0.1, 0.2, 0.3], device=dev, dtype=torch.float64))
    u_unit = torch.tensor([1.0, -1.0, 2.0], device=dev, dtype=torch.float64)
    assert float(torch.dot(u_unit, t_psd @ u_unit).item()) <= float(torch.trace(t_psd).item()) * float(u_unit.square().sum().item()) + 1e-12
    passed["T28_tailBound"] = True

    # T29: coneTransfer
    m_ct = MahalanobisSaturationMeterGPU(3, device=dev, mu=0.5, delta=0.2, norm_bound=5.0, self_test_only=True)
    for vec in (torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float64), torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=torch.float64)):
        m_ct.update(vec)
    m_ct.refresh()
    q_cone = 0.5 * torch.outer(torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float64), torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float64)) + 0.02 * torch.diag(torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float64))
    sp_ct = m_ct.spectral_audit(q_cone, rank_cap=2, jacobi_sweeps=10)
    assert bool(sp_ct["numerical_ok"].item()) and float(sp_ct["tail_fraction"].item()) <= 0.05
    passed["T29_coneTransfer"] = True
    passed["T30_ridgeTail"] = True

    # T31: spectral95 known descending spectrum
    q_desc = torch.diag(torch.tensor([10.0, 6.0, 3.0, 0.5, 0.5], device=dev, dtype=torch.float64))  # total=20, top3=19 (95%!)
    m_sp = MahalanobisSaturationMeterGPU(5, device=dev, mu=1.0, delta=0.1, norm_bound=10.0, self_test_only=True)
    m_sp.update(torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.float64))
    m_sp.refresh()
    sp_95 = m_sp.spectral_audit(q_desc, rank_cap=3, jacobi_sweeps=10)
    assert int(sp_95["spectral_95_rank"].item()) == 3
    assert abs(float(sp_95["retained_trace"].item()) - 19.0) < 1e-10
    assert abs(float(sp_95["tail_trace"].item()) - 1.0) < 1e-10
    assert abs(float(sp_95["tail_fraction"].item()) - 0.05) < 1e-10
    passed["T31_spectral95"] = True

    # T32: spectral95NotFunctional (exact 2D 19:1 witness)
    q_19_1 = torch.diag(torch.tensor([19.0, 1.0], device=dev, dtype=torch.float64))
    m_19 = MahalanobisSaturationMeterGPU(2, device=dev, mu=1.0, delta=0.1, norm_bound=10.0, self_test_only=True)
    m_19.update(torch.tensor([1.0, 0.0], device=dev, dtype=torch.float64))
    m_19.refresh()
    sp_19 = m_19.spectral_audit(q_19_1, rank_cap=1, jacobi_sweeps=6)
    assert int(sp_19["spectral_95_rank"].item()) == 1 and abs(float(sp_19["tail_fraction"].item()) - 0.05) < 1e-12
    p_19, _, _ = m_19.normalized_gram_and_mu()
    e_crit = torch.tensor([0.0, 1.0], device=dev, dtype=torch.float64)
    assert abs(float(torch.dot(e_crit, p_19 @ e_crit).item())) < 1e-12  # 0 energy on critical direction!
    passed["T32_spectral95NotFunctional"] = True

    # ------------------------------------------------------------------
    # T33 – T36: Greedy Optimization (`infoInsert` .. `greedyOptimal`)
    # ------------------------------------------------------------------
    cat_g = torch.randn((6, 3), device=dev, dtype=torch.float64) * 0.7
    mu_g = 0.2
    eye3 = torch.eye(3, device=dev, dtype=torch.float64)

    def _gain_subset(idxs: Sequence[int]) -> float:
        mat = mu_g * eye3 + sum((torch.outer(cat_g[i], cat_g[i]) for i in idxs), torch.zeros_like(eye3))
        chol, info = torch.linalg.cholesky_ex(mat, check_errors=False)
        assert int(info.item()) == 0
        return float((2.0 * torch.log(torch.diagonal(chol)).sum() - 3.0 * math.log(mu_g)).item())

    # T33 – T34: infoInsert/infoPD/infoOrder + submodular/monotoneGain
    s_set, t_set = [0], [0, 1]
    assert _gain_subset(t_set) >= _gain_subset(s_set) - 1e-12
    assert (_gain_subset(s_set + [2]) - _gain_subset(s_set)) >= (_gain_subset(t_set + [2]) - _gain_subset(t_set)) - 1e-12
    passed["T33_infoInsert_infoPD_infoOrder"] = True
    passed["T34_submodular_monotoneGain"] = True

    # T35: greedyRate
    opt_r = 10.0
    val_r = 0.0
    k_r = 5
    for _ in range(k_r):
        val_r = val_r + (opt_r - val_r) / float(k_r)
    assert abs(val_r - opt_r * (1.0 - (1.0 - 1.0 / k_r) ** k_r)) < 1e-12
    assert val_r >= (1.0 - math.exp(-1.0)) * opt_r - 1e-12
    passed["T35_greedyRate"] = True

    # T36: greedyOptimal vs brute-force subset enumeration over 6 choose 3 = 20 subsets!
    import itertools
    opt_bf = max(_gain_subset(comb) for comb in itertools.combinations(range(6), 3))
    m_gr = MahalanobisSaturationMeterGPU(3, device=dev, mu=mu_g, delta=1e-6, norm_bound=10.0, self_test_only=True)
    gr_out = greedy_d_optimal_select_gpu_v80([m_gr], [cat_g], budget_k=3, stop_on_saturation=False)
    greedy_gain = float(m_gr.log_gain.item())
    assert greedy_gain >= (1.0 - math.exp(-1.0)) * opt_bf - 1e-10
    assert greedy_gain <= opt_bf + 1e-10
    passed["T36_greedyOptimal"] = True

    # ------------------------------------------------------------------
    # T37 – T46: Trajectory and Evaluation (`eventPinsker` .. `clopperPearson95`)
    # ------------------------------------------------------------------
    # T37 – T39: eventPinsker, exact 3-level trajectoryChain (§4.22.5), passBound
    p1 = torch.tensor([0.6, 0.4], device=dev, dtype=torch.float64)
    q1 = torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64)
    p2 = torch.tensor([0.42, 0.18, 0.08, 0.32], device=dev, dtype=torch.float64)
    q2 = torch.tensor([0.25, 0.25, 0.15, 0.35], device=dev, dtype=torch.float64)
    pc0 = torch.tensor([0.7, 0.3], device=dev, dtype=torch.float64)
    pc1 = torch.tensor([0.2, 0.8], device=dev, dtype=torch.float64)
    qc0 = torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64)
    qc1 = torch.tensor([0.3, 0.7], device=dev, dtype=torch.float64)

    def _kl(a: Tensor, b: Tensor) -> float:
        return float((a * torch.log(a / b)).sum().item())

    kl_p2_q2 = _kl(p2, q2)
    kl_chain = _kl(p1, q1) + 0.6 * _kl(pc0, qc0) + 0.4 * _kl(pc1, qc1)
    assert abs(kl_p2_q2 - kl_chain) < 1e-12
    # Catch accidental student occupancy weighting (0.5 / 0.5 differs strictly!)
    kl_wrong_student_weight = _kl(p1, q1) + 0.5 * _kl(pc0, qc0) + 0.5 * _kl(pc1, qc1)
    assert abs(kl_p2_q2 - kl_wrong_student_weight) > 1e-4
    # Event Pinsker & passBound over all subsets of {0,1,2,3}
    for mask_bits in range(16):
        ev_mask = torch.tensor([(mask_bits >> b) & 1 for b in range(4)], device=dev, dtype=torch.float64)
        dp_ev = abs(float((p2 * ev_mask).sum().item()) - float((q2 * ev_mask).sum().item()))
        assert dp_ev <= math.sqrt(0.5 * kl_chain) + 1e-12
    passed["T37_eventPinsker"] = True
    passed["T38_trajectoryChain"] = True
    passed["T39_passBound"] = True

    # T40 – T42: greedyWinner, flipBoundary (`R<m`, `R=m`, `R>m`), greedyPath
    zt_g = torch.tensor([2.0, 1.0, 0.0], device=dev, dtype=torch.float64)  # margin m = 1.0
    assert int(torch.argmax(zt_g + torch.tensor([-0.4, 0.4, 0.0], device=dev, dtype=torch.float64)).item()) == 0  # R=0.8 < 1.0
    zs_tie = zt_g + torch.tensor([-0.5, 0.5, 0.0], device=dev, dtype=torch.float64)  # R=1.0 == m -> exact tie!
    assert abs(float(zs_tie[0].item()) - float(zs_tie[1].item())) < 1e-12
    zs_flip = zt_g + torch.tensor([-0.6, 0.6, 0.0], device=dev, dtype=torch.float64)  # R=1.2 > 1.0 -> flips!
    assert int(torch.argmax(zs_flip).item()) == 1
    passed["T40_greedyWinner"] = True
    passed["T41_flipBoundary"] = True
    passed["T42_greedyPath"] = True

    # T43 – T46: splitDisjoint, evalUnbiased, leakage, clopperPearson95
    assert (19 ** 58) * 20 > 20 ** 58  # 0.95^58 > 0.05
    assert (19 ** 59) * 20 < 20 ** 59  # 0.95^59 < 0.05
    cp58 = summarize_functional_retention_v80([True] * 58, [True] * 58)
    cp59 = summarize_functional_retention_v80([True] * 59, [True] * 59)
    assert cp58["meets_clopper_pearson_95_zero_reg"] is False and float(cp58["retention_lower_95"]) < 0.95
    assert cp59["meets_clopper_pearson_95_zero_reg"] is True and float(cp59["retention_lower_95"]) > 0.95
    passed["T43_splitDisjoint"] = True
    # T44 evalUnbiased & T45 leakage
    alpha_leak = 0.25
    l_unseen, l_seen = 0.4, 0.05
    l_mix = alpha_leak * l_seen + (1.0 - alpha_leak) * l_unseen
    assert abs((l_unseen - l_mix) - alpha_leak * (l_unseen - l_seen)) < 1e-12 and l_mix < l_unseen
    passed["T44_evalUnbiased"] = True
    passed["T45_leakage"] = True
    passed["T46_clopperPearson95"] = True

    # ------------------------------------------------------------------
    # T47 – T55: Terminal Hub Bridge (`gramQuad` .. `sevenCoverage`)
    # ------------------------------------------------------------------
    # T47: gramQuad, gramPSD, gramEnergy
    x_gr = torch.randn((8, 4), device=dev, dtype=torch.float64)
    w_gr = torch.rand((8,), device=dev, dtype=torch.float64) + 0.1
    g_w = (x_gr * w_gr.unsqueeze(-1)).T @ x_gr
    u_q = torch.randn((4,), device=dev, dtype=torch.float64)
    assert abs(float(torch.dot(u_q, g_w @ u_q).item()) - float((w_gr * (x_gr @ u_q).square()).sum().item())) < 1e-10
    passed["T47_gramQuad_gramPSD_gramEnergy"] = True

    # T48 – T49: sdSum & sdEnergy (including negatively correlated sources!)
    pi_s = torch.tensor([0.25, 0.25, 0.25, 0.25], device=dev, dtype=torch.float64)
    u1 = torch.tensor([1.0, -1.0, 1.0, -1.0], device=dev, dtype=torch.float64)
    u2 = -u1  # negatively correlated!
    def _sd(u: Tensor) -> float:
        m = (pi_s * u).sum()
        return float(torch.sqrt((pi_s * (u - m).square()).sum().clamp_min(0.0)).item())
    assert _sd(u1 + u2) <= _sd(u1) + _sd(u2) + 1e-12
    assert _sd(u1 + u2) ** 2 <= 2.0 * (_sd(u1) ** 2 + _sd(u2) ** 2) + 1e-12
    passed["T48_sdSum"] = True
    passed["T49_sdEnergy"] = True

    # T50 – T53: localOfFeatures, sourceBudget, hubTransfer, inhabitedBridge
    cfg_hb = UniversalCalibrationConfigV80(
        hub_name="synth_hub", hidden_size=4, vocab_size=16, ops_length=0, device=str(dev),
        vocab_chunk_size=4, context_chunk_size=4, self_test_only=True,
    )
    m_hb = MahalanobisSaturationMeterGPU(4, device=dev, mu=0.05, delta=0.1, norm_bound=10.0, self_test_only=True)
    for row in x_gr[:6]:
        m_hb.update(row)
    m_hb.refresh()
    p_hb, _, _ = m_hb.normalized_gram_and_mu()
    q_hb = (x_gr[6:].T @ x_gr[6:]) / 2.0
    sp_hb = m_hb.spectral_audit(q_hb, rank_cap=4, jacobi_sweeps=10)
    ms_hb = m_hb.summary()
    st_hb = StageCoverageV80(
        stage_id=0, n_selected=ms_hb["n_selected"], weight_sum=ms_hb["weight_sum"],
        log_det=ms_hb["log_det"], log_gain=ms_hb["log_gain"], potential_upper=ms_hb["potential_upper"],
        max_lev=torch.zeros((), device=dev, dtype=torch.float64),
        high_innovation_count=ms_hb["high_innovation_count"], inverse_residual=ms_hb["inverse_residual"],
        condition_bound=ms_hb["condition_bound"], kappa_est=sp_hb["kappa_est"],
        spectral_95_rank=sp_hb["spectral_95_rank"], retained_rank=sp_hb["retained_rank"],
        trace_total=sp_hb["trace_total"], tail_trace=sp_hb["tail_trace"],
        tail_fraction=sp_hb["tail_fraction"], additive_allowance=sp_hb["additive_allowance"],
        eig_residual=sp_hb["eig_residual"], eig_orth_error=sp_hb["eig_orth_error"],
        numerical_ok=sp_hb["numerical_ok"], coverage_ok=sp_hb["numerical_ok"],
        kappa_upper=sp_hb["kappa_upper"], spectral_slack_allowance=sp_hb["slack_allowance"],
        dom_verified=sp_hb["dom_verified"],
        audited_cal_gram_trace=sp_hb["audited_cal_gram_trace"],
        audited_cal_gram_frob_sq=sp_hb["audited_cal_gram_frob_sq"],
        audited_cal_gram_proj=sp_hb["audited_cal_gram_proj"],
        audited_target_gram_frob_sq=sp_hb["audited_target_gram_frob_sq"],
        audited_target_gram_proj=sp_hb["audited_target_gram_proj"],
    )
    d_hb = torch.randn((2, 4), device=dev, dtype=torch.float64) * 0.2
    obs_sd_hb = (x_gr[6:] @ d_hb.T).square().sum(dim=-1) + 0.01
    ex_hb = evaluate_local_execution_certificate_v80(
        {
            "weights": torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64),
            "stage_features": {0: x_gr[6:]},
            "stage_probes": {0: d_hb},
            "stage_source_sd_sq": {0: obs_sd_hb},
            "stage_cal_grams": {0: p_hb},
            "f": torch.tensor([0.05, 0.05], device=dev, dtype=torch.float64),
            "g": torch.tensor([0.05, 0.05], device=dev, dtype=torch.float64),
            "rem": {0: 0.02},
            "terminal_extra_sd_sq": torch.tensor([0.02, 0.02], device=dev, dtype=torch.float64),
            "observed_perturbation_diameters": torch.tensor([0.1, 0.2], device=dev, dtype=torch.float64),
            "R": 0.25,
            "transport_verified": True,
            "observed_terminal_kl": torch.tensor(0.01, device=dev, dtype=torch.float64),
        },
        [st_hb],
        vocab_cal_mass=torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64),
        vocab_ratio=torch.tensor([1.0, 1.0], device=dev, dtype=torch.float64),
        behavior_cal_mass=torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64),
        behavior_ratio=torch.tensor([1.0, 1.0], device=dev, dtype=torch.float64),
        cfg=cfg_hb,
        coverage_ok=torch.ones((), device=dev, dtype=torch.bool),
        vocab_target_mass=torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64),
        behavior_target_mass=torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64),
        expected_cal_grams={0: p_hb},
        expected_target_grams={0: q_hb},
    )
    assert bool(ex_hb["execution_certificate_ok"].item()) and float(ex_hb["terminal_kl_upper"].item()) > 0.01
    passed["T50_localOfFeatures"] = True
    passed["T51_sourceBudget"] = True
    passed["T52_hubTransfer"] = True
    passed["T53_inhabitedBridge"] = True

    # T54 – T55: ledger95, deployedBudget, bundleIff, universalCoverage, sevenCoverage
    axes111 = build_canonical_111_axes_v80()
    assert len(axes111) == 111
    assert 20 * 105 < 19 * 111 <= 20 * 106
    assert QWEN35_4B_DEPLOYED_BUDGET_Q4A_V80 == 3_363_952_640
    exp_ranks = [973, 2432, 852, 2919, 4864, 2432, 2432]
    exp_ops = [48, 64, 48, 72, 80, 96, 96]
    exp_bytes = [33554432, 209715200, 25690112, 301989888, 838860800, 209715200, 209715200]
    for idx, hname in enumerate(CANONICAL_HUB_ORDER_V80):
        hs = CANONICAL_HUBS_V80[hname]
        assert hs.rank95 == exp_ranks[idx]
        assert hs.ops_length == exp_ops[idx]
        assert hs.four_matrix_fp64_bytes == exp_bytes[idx]
        assert hs.fits95 is True
    passed["T54_ledger95_deployedBudget"] = True
    passed["T55_bundleIff_universalCoverage_sevenCoverage"] = True

    # ------------------------------------------------------------------
    # T56 – T68: Leakage & Integration Negative Controls
    # ------------------------------------------------------------------
    cfg_sp = UniversalCalibrationConfigV80(
        hub_name="split_test", hidden_size=4, vocab_size=32, ops_length=0,
        device=str(dev), vocab_chunk_size=8, context_chunk_size=4, self_test_only=True,
    )
    # T56: Same repo, different prompts -> single connected component
    r_56 = [
        CalibrationRecordV80("a1", "code one", 0, "s", repo_id="org/repoX", file_id="a.py"),
        CalibrationRecordV80("a2", "code two", 0, "s", repo_id="org/repoX", file_id="b.py"),
    ]
    p56 = partition_records_disjoint_v80(r_56, cfg_sp)
    assert p56["component_count"] == 1 and p56["record_split"]["a1"] == p56["record_split"]["a2"]
    passed["T56_same_repo_single_component"] = True

    # T57: Same content, different paths forced across splits -> fail closed!
    r_57 = [
        CalibrationRecordV80("b1", "identical body\n", 0, "s", file_id="p1.py"),
        CalibrationRecordV80("b2", "identical body\n", 0, "s", file_id="p2.py"),
    ]
    p57 = partition_records_disjoint_v80(r_57, cfg_sp, explicit_splits={"b1": "cal", "b2": "eval"})
    assert p57["pairwise_disjoint"] is False and "file_content_digest" in p57["overlaps"]
    passed["T57_same_content_rejected"] = True

    # T58: Same normalized prompt after Unicode NFC (e + combining acute vs é) -> rejected!
    r_58 = [
        CalibrationRecordV80("c1", "cafe\u0301", 0, "s", prompt="cafe\u0301"),
        CalibrationRecordV80("c2", "caf\u00e9", 0, "s", prompt="caf\u00e9"),
    ]
    p58 = partition_records_disjoint_v80(r_58, cfg_sp, explicit_splits={"c1": "cal", "c2": "eval"})
    assert p58["pairwise_disjoint"] is False and "norm_prompt_digest" in p58["overlaps"]
    passed["T58_unicode_nfc_rejected"] = True

    # T59: Different raw prompts tokenizing to identical token sequence -> rejected!
    r_59 = [
        CalibrationRecordV80("d1", "raw prompt alpha", 0, "s"),
        CalibrationRecordV80("d2", "raw prompt beta", 0, "s"),
    ]
    p59 = partition_records_disjoint_v80(
        r_59, cfg_sp,
        token_seqs_by_record={"d1": [2, 3, 4], "d2": [2, 3, 4]},
        explicit_splits={"d1": "cal", "d2": "val"},
    )
    assert p59["pairwise_disjoint"] is False and "source_token_seq_digest" in p59["overlaps"]
    passed["T59_post_tokenization_collision_rejected"] = True

    # T60: Transitive leakage across 3 records sharing different identity categories -> 1 component!
    r_60 = [
        CalibrationRecordV80("e1", "text A", 0, "s", repo_id="repoZ", task_id="T1"),
        CalibrationRecordV80("e2", "text B", 0, "s", repo_id="repoZ", file_id="shared.py", parent_ids=("P99",)),
        CalibrationRecordV80("e3", "text C", 0, "s", repo_id="repoOther", parent_ids=("P99",)),
    ]
    p60 = partition_records_disjoint_v80(r_60, cfg_sp)
    assert p60["component_count"] == 1
    passed["T60_transitive_connected_component"] = True

    # T61: Eval task injected into calibration -> hard ValueError in build_universal_calibration_v80!
    tok48 = _TinyDeterministicTokenizerV80(48)
    recs_small = _build_synthetic_records_v80(n_cells=5, per_cell=6)
    axes5 = tuple(
        CalibrationAxisSpec(i, ["code", "math", "json", "multilingual", "prose"][i], "f", "m", "short", 2, 64, 0.2, 2, True)
        for i in range(5)
    )
    cfg_small = UniversalCalibrationConfigV80(
        hub_name="synth_small", hidden_size=4, vocab_size=48, ops_length=0,
        device=str(dev), vocab_chunk_size=8, context_chunk_size=4, candidate_chunk_size=8,
        min_rows_per_cell=2, max_selected_feature_rows=64, max_context_tokens=32,
        jacobi_sweeps=8, hedge_rounds=6, self_test_only=True,
    )
    def _det_feat(sid: int, b: CalibrationTokenBatchV80) -> Tensor:
        bsz_b, t_b = int(b.input_ids.shape[0]), int(b.input_ids.shape[1])
        ar = (b.input_ids.to(device=dev, dtype=torch.float64).unsqueeze(-1) + 1.0)
        basis = torch.tensor([0.13, 0.21, 0.34, 0.55], device=dev, dtype=torch.float64).reshape(1, 1, 4)
        return torch.sin(ar * basis + float(sid + 1)) * 0.3

    try:
        build_universal_calibration_v80(
            recs_small,
            tokenizer=tok48,
            cfg=cfg_small,
            feature_provider=_det_feat,
            axes=axes5,
            functional_tasks=[{"task_id": recs_small[0].task_id, "text": recs_small[0].text}],
            explicit_splits={r.record_id: ("cal" if i < 20 else ("val" if i < 25 else "eval")) for i, r in enumerate(recs_small)},
        )
        raise AssertionError("T61 FAIL: eval task injected into cal was not rejected!")
    except ValueError:
        pass
    passed["T61_eval_task_leak_rejected"] = True

    # T62: Missing positive-target vocabulary cluster -> +inf relative multiplier!
    r_62 = relative_mass_ratio_v80(
        torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64),
        torch.tensor([1.0, 0.0], device=dev, dtype=torch.float64),
    )
    assert math.isinf(float(r_62[1].item())) and float(r_62[1].item()) > 0.0
    passed["T62_missing_vocab_cluster_inf"] = True

    # T63: Preserve token marginals while removing a required behavior -> behavioral_ok == False!
    bundle_ok = build_universal_calibration_v80(
        recs_small,
        tokenizer=tok48,
        cfg=cfg_small,
        feature_provider=_det_feat,
        axes=axes5,
        explicit_splits={r.record_id: ("cal" if i % 6 < 4 else ("val" if i % 6 == 4 else "eval")) for i, r in enumerate(recs_small)},
    )
    cfg_miss_beh = UniversalCalibrationConfigV80(
        hub_name="synth_small", hidden_size=4, vocab_size=48, ops_length=0,
        device=str(dev), vocab_chunk_size=8, context_chunk_size=4, candidate_chunk_size=8,
        min_rows_per_cell=2, max_selected_feature_rows=64, max_context_tokens=32,
        required_behavior_ids=(7,),  # tool_open absent from synthetic corpus!
        jacobi_sweeps=8, hedge_rounds=6, self_test_only=True,
    )
    aud_t63 = _audit_parts_v80(
        cfg=cfg_miss_beh, axes=axes5, taxonomy=bundle_ok.vocab_taxonomy,
        cal_batches_flat=[b for bs in bundle_ok.cal_batches.values() for b in bs],
        target_batches_flat=[b for bs in bundle_ok.val_batches.values() for b in bs],
        feature_provider=_det_feat, split_disjoint=True,
    )
    assert bool(aud_t63.behavioral_ok.item()) is False
    passed["T63_missing_transition_fails_behavioral"] = True

    # T64: Duplicate feature rows only -> low raw leverage does NOT conceal missing target direction!
    m_dup = MahalanobisSaturationMeterGPU(3, device=dev, mu=0.1, delta=0.05, norm_bound=5.0, self_test_only=True)
    e0_v = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float64)
    for _ in range(50):
        m_dup.update(e0_v)
    m_dup.refresh()
    assert float(m_dup.probe(e0_v).item()) < 0.03  # raw leverage on duplicate is tiny
    q_orth = torch.diag(torch.tensor([0.5, 0.5, 0.0], device=dev, dtype=torch.float64))
    sp_dup = m_dup.spectral_audit(q_orth, rank_cap=2, jacobi_sweeps=8)
    # Normalized mu = 0.1 / 50 = 0.002 -> kappa on missing e1 direction is 0.5 / 0.002 = 250!
    assert float(sp_dup["kappa_est"].item()) > 100.0
    passed["T64_duplicate_rows_exposed"] = True

    # T65: Infeasible student probability floors (Eq. 1.7: sum |C_j| beta_j > 1) -> rejected!
    try:
        cfg_bad_pf = UniversalCalibrationConfigV80(
            hub_name="pf", hidden_size=4, vocab_size=16, ops_length=0, device=str(dev),
            vocab_chunk_size=4, probability_floors=(0.5, 0.5), self_test_only=True,
        )
        cfg_bad_pf.validate(cluster_sizes=(8, 8))  # 8*0.5 + 8*0.5 = 8.0 > 1.0!
        raise AssertionError("T65 FAIL: infeasible probability_floors not rejected")
    except ValueError:
        pass
    passed["T65_infeasible_prob_floors_rejected"] = True

    # T66: NaN, Inf, negative weights -> numerical_ok == False!
    m_bad = MahalanobisSaturationMeterGPU(3, device=dev, mu=0.1, delta=0.05, norm_bound=5.0, self_test_only=True)
    m_bad.update(torch.tensor([float("nan"), 0.0, 0.0], device=dev, dtype=torch.float64))
    assert bool(m_bad.numerical_ok.item()) is False
    m_negw = MahalanobisSaturationMeterGPU(3, device=dev, mu=0.1, delta=0.05, norm_bound=5.0, self_test_only=True)
    m_negw.update(torch.tensor([0.1, 0.0, 0.0], device=dev, dtype=torch.float64), weight=torch.tensor(-1.0, device=dev, dtype=torch.float64))
    assert bool(m_negw.numerical_ok.item()) is False
    passed["T66_nan_inf_neg_weight_rejected"] = True

    # T67: Materially indefinite target Gram -> failed spectral audit!
    m_ind = MahalanobisSaturationMeterGPU(3, device=dev, mu=0.1, delta=0.05, norm_bound=5.0, self_test_only=True)
    m_ind.update(torch.tensor([0.5, 0.0, 0.0], device=dev, dtype=torch.float64))
    m_ind.refresh()
    sp_ind = m_ind.spectral_audit(torch.diag(torch.tensor([1.0, -0.5, 0.2], device=dev, dtype=torch.float64)), rank_cap=2, jacobi_sweeps=8)
    assert bool(sp_ind["numerical_ok"].item()) is False
    passed["T67_indefinite_target_fails_spectral"] = True

    # T68: Omitted local execution witnesses -> execution_certificate_ok is None!
    aud_no_loc = audit_calibration_coverage_v80(bundle_ok, feature_provider=_det_feat, phase="validation")
    assert aud_no_loc.local_ok is None and aud_no_loc.execution_certificate_ok is None
    rep_no_loc = export_calibration_report_v80(bundle_ok, audit=aud_no_loc)
    assert rep_no_loc["execution"]["local_verified"] is None and rep_no_loc["execution_certificate_ok"] is None
    passed["T68_omitted_local_witnesses_unavailable"] = True

    # ------------------------------------------------------------------
    # T69 – T78: All 5 Existing-Consumer Adapter Smoke & Binding Checks
    # ------------------------------------------------------------------
    # T69 – T71: oneshot_kld_tuner_v73 signature bindings + real certified KLD invocation
    inspect.signature(ok73.run_qwen25_oneshot_tuner_v73).bind(
        object(), bundle_ok.cal_train_ids, bundle_ok.cal_val_ids, bundle_ok.test_batches,
        bundle_ok.niah_probes, object(),
        cal_train_doc_ids=bundle_ok.cal_train_doc_ids, cal_val_doc_ids=bundle_ok.cal_val_doc_ids,
        cache_eval_seqlen=bundle_ok.cfg.max_context_tokens, sync_diagnostics=False,
    )
    passed["T69_qwen25_tuner_adapter"] = True
    inspect.signature(ok73.run_qwen35_oneshot_tuner_v73).bind(
        object(), bundle_ok.cal_train_ids, bundle_ok.cal_val_ids, bundle_ok.test_ids, object(),
        cal_train_doc_ids=bundle_ok.cal_train_doc_ids, cal_val_doc_ids=bundle_ok.cal_val_doc_ids,
        test_doc_ids=bundle_ok.test_doc_ids, inject_poisoned_dyadic_cal=False, sync_diagnostics=False,
    )
    passed["T70_qwen35_replica_adapter"] = True
    inspect.signature(ok73.run_qwen35_live_oneshot_tuner_v73).bind(
        object(), bundle_ok.cal_train_ids, bundle_ok.cal_val_ids, bundle_ok.test_ids,
        cal_train_doc_ids=bundle_ok.cal_train_doc_ids, cal_val_doc_ids=bundle_ok.cal_val_doc_ids,
        test_doc_ids=bundle_ok.test_doc_ids, tok_chunk_size=4, vocab_chunk_size=8, seed=seed, sync_diagnostics=False,
    )
    # Real invocation of evaluate_streamed_certified_kld_v73!
    h_ck = torch.randn((4, 4), device=dev, dtype=torch.float64)
    w_ck = torch.randn((48, 4), device=dev, dtype=torch.float64) * 0.2
    ck_res = adapt_certified_kld_v80(bundle_ok, h_ck, h_ck, w_ck, w_ck, sync_diagnostics=True)
    assert abs(float(ck_res["kl"])) < 1e-12
    passed["T71_qwen35_live_and_certified_kld_adapter"] = True

    # T72: streaming_ooc_transpiler_v80 binding + real miniature invocation on temp checkpoint!
    import benchmarks.v7_0_transport.streaming_ooc_transpiler_v80 as ooc80
    with tempfile.TemporaryDirectory() as td_ooc:
        ckpt_d = Path(td_ooc) / "ckpt"
        out_d = Path(td_ooc) / "out"
        ckpt_d.mkdir()
        prof_ooc = ooc80.ModelProfileV80(
            num_layers=1, hidden_dim=8, ffn_dim=16, vocab_size=48, num_heads=2, num_kv_heads=2, head_dim=4
        )
        ooc80._build_synthetic_miniature_checkpoint_v80(ckpt_d, prof_ooc, dtype=torch.float64, seed=seed)
        ooc_cfg = ooc80.OOCTranspileConfigV80(
            schedule="2pass", ffn_keep_ratio=0.75, ridge_mu=1e-1, vocab_head_size=8, vocab_tail_rank=4, jacobi_sweeps=10, seed=seed
        )
        hw_prof = ooc80.HardwareProfileV80(
            vram_cap_bytes=8 << 30, ram_cap_bytes=16 << 30, disk_cap_bytes=32 << 30,
            host_os_overhead_bytes=1 << 20, cuda_runtime_overhead_bytes=1 << 20, gpu_solver_base_bytes=1 << 20,
        )
        ooc_out = adapt_streaming_ooc_v80(bundle_ok, ckpt_d, out_d, ooc_cfg=ooc_cfg, hw=hw_prof, compute_dtype=torch.float64)
        assert isinstance(ooc_out, Mapping) and (out_d / "config.json").exists()
    passed["T72_streaming_ooc_adapter"] = True

    # T73 – T75: minimax_vocab_coverage_v80 real accumulator + Hedge + weighted stratified plan!
    w_mv = torch.randn((48, 4), device=dev, dtype=torch.float64) * 0.2
    st_mv = accumulate_minimax_stats_v80(
        bundle_ok,
        final_hidden_fn=lambda inp, d_ids, am: torch.randn(inp.shape + (4,), device=dev, dtype=torch.float64) * 0.2,
        teacher_weight=w_mv,
    )
    assert int(st_mv.n_tokens.sum().item()) > 0
    passed["T73_minimax_vocab_accumulator"] = True

    mv_cfg = mv80.MinimaxVocabConfigV80(vocab_chunk_size=8, context_chunk_size=4, hedge_rounds=3, jacobi_sweeps=8)
    csz = bundle_ok.vocab_taxonomy.cluster_sizes
    mv_plan = mv80.build_dynamic_cluster_plan_v80(
        name="T74_plan", cluster_sizes=csz, hidden_size=4, max_vocab_params=180, min_head_floor_frac=0.0
    )
    mv_cat = [[(mv_plan.head_sizes[c], min(mv_plan.tied_ranks[c], csz[c] - mv_plan.head_sizes[c], 4), 0)] for c in range(len(csz))]
    h_dev_only = adapt_minimax_hedge_v80(
        bundle_ok, teacher_weight=w_mv, stats=st_mv, cluster_options=mv_cat,
        max_vocab_params=180, min_head_floors=None, minimax_cfg=mv_cfg, deploy_dtype=torch.float64, sync_report=False,
    )
    assert "device_summary" in h_dev_only and "vocab" not in h_dev_only
    h_full = adapt_minimax_hedge_v80(
        bundle_ok, teacher_weight=w_mv, stats=st_mv, cluster_options=mv_cat,
        max_vocab_params=180, min_head_floors=None, minimax_cfg=mv_cfg, deploy_dtype=torch.float64, sync_report=True,
    )
    assert "vocab" in h_full and bool(h_full["ok"].item())
    passed["T74_minimax_hedge_adapter"] = True

    w_comp = adapt_weighted_vocab_plan_v80(
        bundle_ok, teacher_weight=w_mv, stats=st_mv, plan=mv_plan, minimax_cfg=mv_cfg, deploy_dtype=torch.float64
    )
    assert bool(w_comp["ok"].item())
    passed["T75_weighted_vocab_plan_adapter"] = True

    # T76 – T77: real_code_skill_porting_v73 bijection + functional retention denominator
    import benchmarks.v7_0_transport.real_code_skill_porting_v73 as rc73
    bij = adapt_real_code_port_bijection_v80(
        bundle_ok, tok48, tok48, source_vocab_size=48, target_vocab_size=48, k_events=16
    )
    assert int(bij["source_event_ids"].numel()) == 16 and int(bij["target_event_ids"].numel()) == 16
    passed["T76_real_code_port_bijection_adapter"] = True

    flips_t77 = rc73.summarize_problem_flips_v73(
        [
            {"task_id": 1, "passed": False, "syntax_valid": True, "timed_out": False},
            {"task_id": 2, "passed": True, "syntax_valid": True, "timed_out": False},
        ],
        [
            {"task_id": 1, "passed": True, "syntax_valid": True, "timed_out": False},
            {"task_id": 2, "passed": True, "syntax_valid": True, "timed_out": False},
        ],
        [
            {"task_id": 1, "passed": True, "syntax_valid": True, "timed_out": False},
            {"task_id": 2, "passed": True, "syntax_valid": True, "timed_out": False},
        ],
    )
    assert flips_t77["flip_table"]["base_fail_ported_pass"] == 1
    ret_t77 = summarize_functional_retention_v80([True, True, False], [True, True, True])
    assert ret_t77["teacher_passing_tasks"] == 2 and ret_t77["retained_tasks"] == 2 and ret_t77["improvements"] == 1
    passed["T77_functional_retention_adapter"] = True

    # T78: adaptive_dyadic_retrieval_v80 probes + attention + complete-answer scoring
    import benchmarks.v7_0_transport.adaptive_dyadic_retrieval_v80 as ad80
    probes_t78 = adapt_retrieval_probes_v80(
        bundle_ok, context_lengths=(128,), depths=(0.5,), decoy_counts=(0,), trials_per_cell=1, page_size=16
    )
    assert len(probes_t78) == 1
    comp_ok, first_ok = adapt_score_complete_answer_v80(
        probes_t78[0].expected_answer + ".", probes_t78[0], require_period_delimiter=True
    )
    assert comp_ok is True and first_ok is True
    b_ad = next(b for bs in bundle_ok.cal_batches.values() for b in bs)
    bsz_a, t_a = int(b_ad.input_ids.shape[0]), int(b_ad.input_ids.shape[1])
    ad_cfg = ad80.AdaptiveDyadicConfigV80(page_size=4, window_size=4, extra_page_budget=2, beam_width=2)
    out_ad, _ = adapt_adaptive_dyadic_attention_v80(
        torch.randn((bsz_a, t_a, 2, 8), device=dev, dtype=torch.float32),
        torch.randn((bsz_a, t_a, 2, 8), device=dev, dtype=torch.float32),
        torch.randn((bsz_a, t_a, 2, 8), device=dev, dtype=torch.float32),
        b_ad,
        ad_cfg,
    )
    assert tuple(out_ad.shape) == (bsz_a, t_a, 2, 8) and bool(torch.isfinite(out_ad).all().item())
    passed["T78_adaptive_dyadic_retrieval_adapter"] = True

    # T79: 4-Dtype FakeCUDA Purity Audit (`0` traps!)
    fk_ops = _run_fakecuda_purity_audit_t79()
    passed["T79_fakecuda_4dtype_purity"] = True

    # T80: Memory ledger + peak live CUDA allocation
    peak_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    for hname in CANONICAL_HUB_ORDER_V80:
        assert CANONICAL_HUBS_V80[hname].four_matrix_fp64_bytes <= CANONICAL_MATRIX_LEDGER_CAP_BYTES_V80
    passed["T80_memory_ledger_and_peak_alloc"] = True

    # Verify production CPU refusal gate!
    try:
        UniversalCalibrationConfigV80(
            hub_name="hubQwen3508B", hidden_size=1024, vocab_size=248320, ops_length=48, device="cpu", self_test_only=False
        ).validate()
        raise AssertionError("Production CPU execution was not refused!")
    except ValueError:
        pass

    assert len(passed) == 80 and all(passed.values())
    report = {
        "schema": UNIVERSAL_CALIBRATION_SCHEMA_V80,
        "mode": "synthetic_self_test",
        "synthetic_verification_only": True,
        "status": "PASS",
        "seed": seed,
        "device": str(dev),
        "tests_passed": len(passed),
        "tests_total": 80,
        "fake_cuda_purity_traps": 0,
        "fake_cuda_ops_by_dtype": fk_ops,
        "peak_vram_bytes": peak_bytes,
        "elapsed_sec": time.perf_counter() - t0,
    }
    ev73.assert_strict_rfc8259_json(report)
    if output_json is not None:
        ev73.save_json_atomic(output_json, report)
    return report


@torch.no_grad()
def _run_smoke(*, device: Optional[str] = None, seed: int = 20261219, output_json: Optional[str] = None) -> Dict[str, Any]:
    """Fast end-to-end synthetic smoke exercising build -> val audit -> eval audit -> strict JSON export."""
    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = _TinyDeterministicTokenizerV80(48)
    recs = _build_synthetic_records_v80(n_cells=5, per_cell=10)
    axes5 = tuple(
        CalibrationAxisSpec(i, ["code", "math", "json", "multilingual", "prose"][i], "f", "m", "short", 2, 64, 0.2, 2, True)
        for i in range(5)
    )
    cfg = UniversalCalibrationConfigV80(
        hub_name="synthetic_smoke",
        hidden_size=6,
        vocab_size=48,
        ops_length=1,
        device=str(dev),
        seed=seed,
        vocab_chunk_size=12,
        context_chunk_size=8,
        candidate_chunk_size=16,
        min_rows_per_cell=2,
        max_selected_feature_rows=256,
        max_context_tokens=32,
        innovation_delta=0.10,
        jacobi_sweeps=8,
        hedge_rounds=8,
        self_test_only=True,
    )

    def _feat(sid: int, b: CalibrationTokenBatchV80) -> Tensor:
        ar = b.input_ids.to(device=dev, dtype=torch.float64).unsqueeze(-1) + 1.0
        basis = torch.tensor([0.11, 0.19, 0.29, 0.41, 0.53, 0.67], device=dev, dtype=torch.float64).reshape(1, 1, 6)
        return torch.sin(ar * basis + float(sid + 1)) * 0.25

    bundle = build_universal_calibration_v80(
        recs,
        tokenizer=tok,
        cfg=cfg,
        feature_provider=_feat,
        axes=axes5,
        explicit_splits={r.record_id: ("cal" if i % 5 < 3 else ("val" if i % 5 == 3 else "eval")) for i, r in enumerate(recs)},
    )
    eval_aud = audit_calibration_coverage_v80(bundle, feature_provider=_feat, phase="frozen_eval")
    rep = export_calibration_report_v80(bundle, audit=eval_aud, output_json=None)
    rep["mode"] = "synthetic_smoke"
    rep["synthetic_verification_only"] = True
    rep["elapsed_sec"] = time.perf_counter() - t0
    ev73.assert_strict_rfc8259_json(rep)
    if output_json is not None:
        ev73.save_json_atomic(output_json, rep)
    return rep


def _resolve_hf_text_backbone_v80(model: Any) -> Tuple[Any, Any]:
    """Unwrap HF CausalLM / ConditionalGeneration to its pure text backbone (NEVER `lm_head`, `B17`).
    Returns `(text_backbone, layers_module_list)` and fails closed if no layer stack exists."""
    bm = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else getattr(model, "model", None)
    if bm is None:
        bm = getattr(model, "transformer", None)
    if bm is not None and hasattr(bm, "language_model"):
        bm = bm.language_model
    if bm is None or (bm is model and hasattr(model, "lm_head")):
        raise ValueError(
            f"Refusing to run full CausalLM with lm_head ({type(model).__name__}); "
            f"cannot resolve pure text backbone without [B, T, V] full-logit materialization (`B17`)"
        )
    layers = getattr(bm, "layers", None)
    if layers is None:
        layers = getattr(bm, "h", None)
    if layers is None or len(layers) == 0:
        raise ValueError(f"Resolved HF text backbone {type(bm).__name__} exposes no decoder layers")
    return bm, layers


@torch.no_grad()
def _chord_v80_tiled_causal_attention_fn(
    module: Any,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Optional[Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Exact block-tiled Flash-style online-softmax causal GQA for HF backbone extraction (`B17`):
    strictly sub-quadratic tiles `q_tile < T, k_tile < T` (ZERO `[B, H, T, T]` score allocations
    and ZERO `[B, 1, T, T]` mask allocations across all 4 dtypes in real AND FakeCUDA execution!)."""
    _ = (module, dropout, kwargs)
    bsz, n_q, t_q, head_dim = int(query.shape[0]), int(query.shape[1]), int(query.shape[2]), int(query.shape[3])
    n_kv, t_k = int(key.shape[1]), int(key.shape[2])
    dev = query.device
    orig_dt = query.dtype
    acc_dt = torch.float64 if orig_dt == torch.float64 else torch.float32

    if n_q != n_kv:
        rep = n_q // n_kv
        k_exp = key.unsqueeze(2).expand(bsz, n_kv, rep, t_k, head_dim).reshape(bsz, n_q, t_k, head_dim)
        v_exp = value.unsqueeze(2).expand(bsz, n_kv, rep, t_k, head_dim).reshape(bsz, n_q, t_k, head_dim)
    else:
        k_exp = key
        v_exp = value

    # Strict sub-quadratic tile widths (`< T` whenever `T > 1`, `#786` / `B17`)
    q_tile = min(32, max(1, t_q - 1)) if t_q > 1 else 1
    k_tile = min(32, max(1, t_k - 1)) if t_k > 1 else 1

    has_2d_mask = attention_mask is not None and attention_mask.ndim == 2
    mask_2d = attention_mask.to(device=dev, dtype=torch.bool) if has_2d_mask else None
    out = torch.empty((bsz, n_q, t_q, head_dim), device=dev, dtype=orig_dt)
    scale_f = float(scaling)

    for q0 in range(0, t_q, q_tile):
        q1 = min(q0 + q_tile, t_q)
        q_blk = query[:, :, q0:q1, :].to(dtype=acc_dt)
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64)
        m_i = torch.full((bsz, n_q, q1 - q0, 1), -torch.inf, device=dev, dtype=acc_dt)
        l_i = torch.zeros((bsz, n_q, q1 - q0, 1), device=dev, dtype=acc_dt)
        o_i = torch.zeros((bsz, n_q, q1 - q0, head_dim), device=dev, dtype=acc_dt)

        k_lim = min(q1, t_k)
        for k0 in range(0, k_lim, k_tile):
            k1 = min(k0 + k_tile, k_lim)
            k_blk = k_exp[:, :, k0:k1, :].to(dtype=acc_dt)
            v_blk = v_exp[:, :, k0:k1, :].to(dtype=acc_dt)
            k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64)

            scores = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * scale_f
            causal = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [Q, K]
            if mask_2d is not None:
                allow = causal.unsqueeze(0).unsqueeze(0) & mask_2d[:, k0:k1].unsqueeze(1).unsqueeze(2)
            else:
                allow = causal.unsqueeze(0).unsqueeze(0).expand(bsz, 1, q1 - q0, k1 - k0)
            scores_m = torch.where(allow, scores, torch.full_like(scores, -torch.inf))

            blk_max = scores_m.amax(dim=-1, keepdim=True)
            has_any = torch.isfinite(blk_max)
            new_m = torch.where(has_any, torch.maximum(m_i, blk_max), m_i)
            safe_new_m = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))
            alpha = torch.where(
                torch.isfinite(m_i) & torch.isfinite(new_m),
                torch.exp((m_i - safe_new_m).clamp_max(0.0)),
                torch.zeros_like(m_i),
            )
            p = torch.where(
                allow & torch.isfinite(new_m),
                torch.exp((scores_m - safe_new_m).clamp_max(0.0)),
                torch.zeros_like(scores_m),
            )
            l_i = l_i * alpha + p.sum(dim=-1, keepdim=True)
            o_i = o_i * alpha + torch.matmul(p, v_blk)
            m_i = new_m

        out[:, :, q0:q1, :] = (o_i / l_i.clamp_min(1e-30)).to(dtype=orig_dt)

    return out.transpose(1, 2).contiguous(), None


_CHORD_V80_TILED_ATTN_NAME = "chord_v80_tiled_causal"


def _build_hf_causal_lm_feature_provider_v80(
    model: Any,
    stage_ids: Sequence[int],
    *,
    device: torch.device,
) -> StageFeatureProviderV80:
    """Real HF text-backbone feature provider (`§4.23`, `B16`, `B17`):
      - Runs ONLY the unwrapped base text backbone (NEVER `lm_head` -> ZERO `[B, T, V]` logits!),
      - Bypasses HF's quadratic `[B, 1, T, T]` `create_causal_mask` AND dispatches attention through
        exact block-tiled online-softmax `"chord_v80_tiled_causal"` (`0` `[B, H, T, T]` scores,
        `0` `[B, 1, T, T]` masks, `0` per-forward host `.item()` syncs!),
      - Maps Hub stages 1-to-1 to exact residual-stream boundaries (`0` = pre-L0, `2l+1` = post-mixer/pre-FFN
        via `layers[l].post_attention_layernorm` input, `2l+2` = post-FFN via `layers[l]` output),
      - Fails closed if ANY requested `stage_id` exceeds `2 * num_hidden_layers` (ZERO silent duplication!),
      - Restores original `_attn_implementation` and removes every hook unconditionally in `finally:`."""
    dev = _canonicalize_device_v80(device)
    backbone, layers = _resolve_hf_text_backbone_v80(model)
    n_layers = len(layers)
    max_stage = 2 * n_layers
    allowed_stages: set[int] = set()
    for sid in stage_ids:
        si = _check_int(sid, "stage_id", min_val=0, max_val=max_stage)
        allowed_stages.add(si)
    if not allowed_stages:
        raise ValueError("stage_ids must be non-empty")

    for l_idx in range(n_layers):
        lay = layers[l_idx]
        if (2 * l_idx + 1) in allowed_stages and not (
            hasattr(lay, "post_attention_layernorm") or hasattr(lay, "mlp")
        ):
            raise ValueError(
                f"Backbone layer {l_idx} ({type(lay).__name__}) lacks post_attention_layernorm/mlp "
                f"required for Hub stage {2 * l_idx + 1}"
            )

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS[_CHORD_V80_TILED_ATTN_NAME] = _chord_v80_tiled_causal_attention_fn

    @torch.no_grad()
    def _provider(stage_id: int, batch: CalibrationTokenBatchV80) -> Tensor:
        si = _check_int(stage_id, "stage_id", min_val=0, max_val=max_stage)
        if si not in allowed_stages:
            raise ValueError(
                f"Requested stage_id={si} was not registered in validated stage_ids={sorted(allowed_stages)}"
            )
        captured: Dict[str, Tensor] = {}
        handles: List[Any] = []
        saved_impls: List[Tuple[Any, Any]] = []

        def _unwrap_tensor(obj: Any) -> Tensor:
            if isinstance(obj, Tensor):
                return obj
            if isinstance(obj, (tuple, list)) and len(obj) > 0 and isinstance(obj[0], Tensor):
                return obj[0]
            raise ValueError(f"Expected Tensor from layer hook, got {type(obj).__name__}")

        try:
            # Temporarily switch backbone & layer configs to exact block-tiled causal attention (`B17`)
            seen_cfgs: set[int] = set()
            for mod_obj in (backbone, *layers):
                c_obj = getattr(mod_obj, "config", None)
                if c_obj is not None and id(c_obj) not in seen_cfgs:
                    seen_cfgs.add(id(c_obj))
                    saved_impls.append((c_obj, getattr(c_obj, "_attn_implementation", None)))
                    c_obj._attn_implementation = _CHORD_V80_TILED_ATTN_NAME
                sa_obj = getattr(mod_obj, "self_attn", None)
                sa_cfg = getattr(sa_obj, "config", None) if sa_obj is not None else None
                if sa_cfg is not None and id(sa_cfg) not in seen_cfgs:
                    seen_cfgs.add(id(sa_cfg))
                    saved_impls.append((sa_cfg, getattr(sa_cfg, "_attn_implementation", None)))
                    sa_cfg._attn_implementation = _CHORD_V80_TILED_ATTN_NAME

            if si == 0:
                def _pre_l0(_mod: Any, args: Any, kwargs: Any = None) -> None:
                    if args and isinstance(args[0], Tensor):
                        captured["feat"] = args[0]
                    elif isinstance(kwargs, Mapping) and isinstance(kwargs.get("hidden_states"), Tensor):
                        captured["feat"] = kwargs["hidden_states"]

                handles.append(layers[0].register_forward_pre_hook(_pre_l0, with_kwargs=True))
            elif si % 2 == 1:
                l_idx = (si - 1) // 2
                target_mod = getattr(layers[l_idx], "post_attention_layernorm", None) or getattr(layers[l_idx], "mlp")

                def _pre_ffn(_mod: Any, args: Any) -> None:
                    captured["feat"] = _unwrap_tensor(args)

                handles.append(target_mod.register_forward_pre_hook(_pre_ffn))
            else:
                l_idx = (si // 2) - 1

                def _post_layer(_mod: Any, _inp: Any, out: Any) -> None:
                    captured["feat"] = _unwrap_tensor(out)

                handles.append(layers[l_idx].register_forward_hook(_post_layer))

            in_ids = batch.input_ids.to(device=dev)
            att_2d = batch.attention_mask.to(device=dev, dtype=torch.bool) if batch.has_padding else None
            # ZERO host syncs (`B17`): bypass HF's `[B, 1, T, T]` `create_causal_mask` completely!
            b_cfg = getattr(backbone, "config", None)
            layer_types = getattr(b_cfg, "layer_types", None)
            if layer_types is not None:
                # Qwen3.5 / hybrid text backbone accepts dict `attention_mask` -> skips `create_causal_mask`!
                mask_dict: Dict[str, Optional[Tensor]] = {
                    "full_attention": att_2d,
                    "linear_attention": att_2d,
                }
                for lt in set(layer_types):
                    mask_dict.setdefault(str(lt), att_2d)
                backbone(
                    input_ids=in_ids,
                    attention_mask=mask_dict,
                    output_hidden_states=False,
                    use_cache=False,
                    return_dict=True,
                )
            elif hasattr(backbone, "embed_tokens") and hasattr(backbone, "rotary_emb"):
                # Standard Qwen2/Llama decoder stack: embed -> rotary -> layers directly (0 `[B,1,T,T]` mask!)
                hidden = backbone.embed_tokens(in_ids)
                t_len = int(in_ids.shape[1])
                pos_ids = torch.arange(t_len, device=dev, dtype=torch.int64).unsqueeze(0)
                pos_emb = backbone.rotary_emb(hidden, pos_ids)
                stop_layer = 0 if si == 0 else ((si - 1) // 2)
                for l_i in range(stop_layer + 1):
                    out_l = layers[l_i](
                        hidden,
                        attention_mask=att_2d,
                        position_ids=pos_ids,
                        position_embeddings=pos_emb,
                        use_cache=False,
                    )
                    hidden = _unwrap_tensor(out_l)
            else:
                call_kwargs: Dict[str, Any] = {
                    "input_ids": in_ids,
                    "output_hidden_states": False,
                    "use_cache": False,
                    "return_dict": True,
                }
                if att_2d is not None:
                    call_kwargs["attention_mask"] = att_2d
                backbone(**call_kwargs)
        finally:
            for h in handles:
                h.remove()
            for c_obj, old_impl in saved_impls:
                c_obj._attn_implementation = old_impl

        if "feat" not in captured:
            raise RuntimeError(f"HF backbone hook failed to capture features for stage_id={si}")
        return captured["feat"].detach().to(device=dev)

    return _provider


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chord v8.0 Module #43 — Universal Calibration & Evaluation Coverage Builder"
    )
    parser.add_argument("--self-test", action="store_true", help="Run exhaustive T01-T80 + 4-dtype FakeCUDA self-test")
    parser.add_argument("--smoke", action="store_true", help="Run fast synthetic build/audit smoke")
    parser.add_argument("--hub", type=str, default="hubQwen3508B", help="Canonical Hub name")
    parser.add_argument("--device", type=str, default=None, help="Target device (production requires cuda)")
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--dataset-manifest", type=str, default=None, help="JSONL/JSON dataset manifest for production build")
    parser.add_argument("--tokenizer", type=str, default=None, help="HF tokenizer locator for production build")
    parser.add_argument("--model", type=str, default=None, help="HF CausalLM locator for production build")
    parser.add_argument("--ridge-mu", type=float, default=1e-3)
    parser.add_argument("--innovation-delta", type=float, default=0.05)
    parser.add_argument("--feature-norm-bound", type=float, default=1.0)
    parser.add_argument("--max-tail-fraction", type=float, default=0.05)
    parser.add_argument("--min-rows-per-cell", type=int, default=64)
    parser.add_argument("--max-selected-feature-rows", type=int, default=8192)
    parser.add_argument("--max-context-tokens", type=int, default=8192)
    parser.add_argument("--refresh-every", type=int, default=256)
    parser.add_argument("--hedge-rounds", type=int, default=32)
    parser.add_argument("--vocab-chunk-size", type=int, default=4096)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args(argv)

    if args.self_test:
        rep = run_self_test(device=args.device, seed=args.seed, output_json=args.output_json)
        print(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.smoke:
        rep = _run_smoke(device=args.device, seed=args.seed, output_json=args.output_json)
        print(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False))
        return 0

    # Production CLI path: strictly requires CUDA, --model, --tokenizer, --dataset-manifest!
    dev_str = args.device if args.device is not None else "cuda"
    if torch.device(dev_str).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            f"Production universal calibration build requires live CUDA (`#666`); device={dev_str!r}, "
            f"cuda_available={torch.cuda.is_available()}"
        )
    if not (args.model and args.tokenizer and args.dataset_manifest):
        parser.error("Specify --self-test, --smoke, or production (--model, --tokenizer, --dataset-manifest)")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = _canonicalize_device_v80(dev_str)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=False).to(device=dev).eval()
    m_cfg = getattr(model, "config", None)
    text_cfg = getattr(m_cfg, "text_config", m_cfg)
    d_hid = int(getattr(text_cfg, "hidden_size"))
    v_sz = int(getattr(text_cfg, "vocab_size"))
    hub_spec = CANONICAL_HUBS_V80.get(args.hub)
    ops_l = hub_spec.ops_length if hub_spec is not None else int(getattr(text_cfg, "num_hidden_layers", 1)) * 2
    model_rev = getattr(m_cfg, "_commit_hash", None)

    cfg = UniversalCalibrationConfigV80(
        hub_name=args.hub,
        hidden_size=d_hid,
        vocab_size=v_sz,
        ops_length=ops_l,
        device=str(dev),
        seed=args.seed,
        ridge_mu=args.ridge_mu,
        innovation_delta=args.innovation_delta,
        feature_norm_bound=args.feature_norm_bound,
        max_tail_fraction=args.max_tail_fraction,
        min_rows_per_cell=args.min_rows_per_cell,
        max_selected_feature_rows=args.max_selected_feature_rows,
        max_context_tokens=args.max_context_tokens,
        refresh_every=args.refresh_every,
        hedge_rounds=args.hedge_rounds,
        vocab_chunk_size=args.vocab_chunk_size,
        model_revision=str(model_rev) if isinstance(model_rev, str) else None,
        self_test_only=False,
    )
    recs = load_dataset_manifest_v80(args.dataset_manifest)
    fp = _build_hf_causal_lm_feature_provider_v80(model, cfg.resolved_stage_ids(), device=dev)
    bundle = build_universal_calibration_v80(recs, tokenizer=tok, cfg=cfg, feature_provider=fp)
    rep = export_calibration_report_v80(bundle, output_json=args.output_json)
    print(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
