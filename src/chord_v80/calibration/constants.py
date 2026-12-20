# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Constants, canonical 7-Hub ledger, and strict validation/device helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import benchmarks.v7_0_transport.minimax_vocab_coverage_v80 as mv80
import torch
from torch import Tensor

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


CANONICAL_HUBS_V80: dict[str, CanonicalHubSpecV80] = {
    "hubQwen3508B": CanonicalHubSpecV80("hubQwen3508B", 1024, 248320, 1, 48, 4096, 0),
    "hubQwen354B": CanonicalHubSpecV80("hubQwen354B", 2560, 248320, 1, 64, 4096, 0),
    "hubQwen2505B": CanonicalHubSpecV80("hubQwen2505B", 896, 151936, 1, 48, 4096, 0),
    "hubNemoChonk95B": CanonicalHubSpecV80("hubNemoChonk95B", 3072, 262144, 3, 72, 4096, 3),
    "hubDeepSeekV41": CanonicalHubSpecV80("hubDeepSeekV41", 5120, 129280, 4, 80, 4096, 0),
    "hubQwen38Flash180B": CanonicalHubSpecV80("hubQwen38Flash180B", 2560, 248320, 4, 96, 4096, 1),
    "v80ParetoHubCanonical": CanonicalHubSpecV80("v80ParetoHubCanonical", 2560, 248320, 4, 96, 4096, 1),
}

CANONICAL_HUB_ORDER_V80: tuple[str, ...] = (
    "hubQwen3508B",
    "hubQwen354B",
    "hubQwen2505B",
    "hubNemoChonk95B",
    "hubDeepSeekV41",
    "hubQwen38Flash180B",
    "v80ParetoHubCanonical",
)

# Three disjoint length regimes (§2.14.1)
CANONICAL_REGIMES_V80: tuple[tuple[str, int, int], ...] = (
    ("short", 64, 511),
    ("medium", 512, 2047),
    ("long", 2048, 8192),
)
CANONICAL_CODE_FAMILIES_V80: tuple[str, ...] = ("py", "js", "systems", "managed", "data")
CANONICAL_CODE_MODES_V80: tuple[str, ...] = ("complete", "generate", "repair", "transform", "test")
CANONICAL_MATH_MODES_V80: tuple[str, ...] = ("numerical_symbolic", "proof_reasoning")
CANONICAL_JSON_MODES_V80: tuple[str, ...] = ("structured_gen", "schema_repair")
CANONICAL_MULTILINGUAL_FAMILIES_V80: tuple[str, ...] = mv80.CANONICAL_SCRIPTS_V80
CANONICAL_CHAT_TOOL_MODES_V80: tuple[str, ...] = ("conversational", "tool_interaction")

# 14 deterministic behavioral states & 14 tracked mode transitions (§4.7.1)
CANONICAL_BEHAVIOR_STATES_V80: tuple[str, ...] = (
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

CANONICAL_BEHAVIOR_TRANSITIONS_V80: tuple[tuple[str, str], ...] = (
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

CANONICAL_BEHAVIOR_TRANSITION_NAMES_V80: tuple[str, ...] = tuple(
    f"{a}->{b}" for a, b in CANONICAL_BEHAVIOR_TRANSITIONS_V80
)


def _check_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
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
    min_val: float | None = None,
    max_val: float | None = None,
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


def _json_safe_float(val: Any) -> float | None:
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


def _strict_bool_scalar_tensor_v80(val: Any, device: torch.device) -> tuple[Tensor, Tensor]:
    """Strictly validate a 0-D scalar boolean flag (Python `bool` or 0-D `torch.bool` tensor, `B08`).
    Returns `(bool_value_tensor, type_valid_tensor)`; rejects strings, ints, floats, NaN tensors, and >=1D tensors!"""
    if isinstance(val, Tensor):
        if val.dtype == torch.bool and val.ndim == 0:
            return val.to(device=device, dtype=torch.bool), torch.ones((), device=device, dtype=torch.bool)
        return torch.zeros((), device=device, dtype=torch.bool), torch.zeros((), device=device, dtype=torch.bool)
    if isinstance(val, bool):
        return torch.full((), val, device=device, dtype=torch.bool), torch.ones((), device=device, dtype=torch.bool)
    return torch.zeros((), device=device, dtype=torch.bool), torch.zeros((), device=device, dtype=torch.bool)


def _validate_sha256_hex_v80(val: Any, name: str) -> str | None:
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
def _gram_invariants_gpu_v80(gram: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-GPU O(d^2)-compute, O(1)-storage (48 B) geometric invariants `(trace, frob_sq, proj4)`
    binding witness Grams to audited design/target geometry without storing [d, d] matrices (`B01`/`B19`)."""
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


def _check_optional_str_v80(val: Any, name: str, *, allow_empty: bool = False) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"{name} must be str or None, got {type(val).__name__}: {val!r}")
    if (not allow_empty) and (not val.strip()):
        raise ValueError(f"{name} must be non-empty when provided, got {val!r}")
    return val


_FP_PRIMES_V80: tuple[tuple[int, int], ...] = (
    (2147483647, 1315423911),
    (2147483629, 506952132),
    (2147483587, 1000003),
)
