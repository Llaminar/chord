# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Constants, strict scalar validators, runtime dtype selection, and configuration for Minimax Vocab v8.0."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259

MINIMAX_VOCAB_COVERAGE_SCHEMA_V80 = "chord_v80_minimax_vocab_coverage_v1"

CANONICAL_DOMAINS_V80: tuple[str, ...] = ("prose", "math", "code", "json", "multilingual")
CANONICAL_SCRIPTS_V80: tuple[str, ...] = ("latin", "cjk", "cyrillic", "arabic", "devanagari", "other")
CANONICAL_CLUSTERS_V80: tuple[str, ...] = (
    "latin_prose",
    "code_math_json",
    "cjk",
    "cyrillic_greek_ext_latin",
    "arabic_hebrew_indic",
    "other_rare_byte",
)
NUM_FREQ_DECILES_V80 = 10
NUM_JOINT_GROUPS_V80 = len(CANONICAL_SCRIPTS_V80) * NUM_FREQ_DECILES_V80  # 60

# Exact Qwen3.5-0.8B integer parameter ledger constants (Module #40 MV44-MV46)
QWEN35_0P8B_VOCAB_SIZE = 248_320
QWEN35_0P8B_HIDDEN_SIZE = 1_024
QWEN35_0P8B_TEACHER_TOTAL_PARAMS = 752_393_024
QWEN35_0P8B_TEACHER_VOCAB_PARAMS = 254_279_680  # 248_320 * 1_024
QWEN35_0P8B_TEACHER_CORE_PARAMS = 498_113_344   # 752_393_024 - 254_279_680
QWEN35_0P8B_FFN_GROUP_PARAMS = 393_216          # 3 * 1_024 * 128
QWEN35_0P8B_CAND_A_REMOVED_FFN_GROUPS = 34
QWEN35_0P8B_CAND_A_CORE_PARAMS = 484_744_000    # 498_113_344 - 34 * 393_216
QWEN35_0P8B_CAND_A_VOCAB_PARAMS = 116_982_784
QWEN35_0P8B_CAND_A_TOTAL_PARAMS = 601_726_784
QWEN35_0P8B_M1_CLUSTER_SIZES: tuple[int, ...] = (104_448, 28_672, 57_344, 24_576, 20_480, 12_800)
QWEN35_0P8B_M1_HEAD_SIZES: tuple[int, ...] = (12_288, 6_144, 6_144, 3_072, 3_072, 2_048)
QWEN35_0P8B_M1_TIED_RANKS: tuple[int, ...] = (384, 352, 400, 352, 352, 320)
QWEN35_0P8B_M2_TIED_RANKS: tuple[int, ...] = (368, 336, 384, 336, 336, 304)
QWEN35_0P8B_M2_RESIDUAL_RANKS: tuple[int, ...] = (16, 16, 16, 16, 16, 16)
QWEN35_0P8B_M1_VOCAB_PARAMS = 116_918_784
QWEN35_0P8B_M1_TOTAL_PARAMS = 601_662_784
QWEN35_0P8B_M2_RESIDUAL_PARAMS = 3_547_136

_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
_MAX_VALID_SEED = (1 << 63) - 1


def _check_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer (not bool), got {type(val).__name__}: {val!r}")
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
        raise ValueError(f"{name} must be a bool, got {type(val).__name__}: {val!r}")
    return val


def _select_live_cuda_dtype(dev: torch.device) -> torch.dtype:
    """Hardware-native live deployment dtype: BF16 strictly on sm_80+ with non-emulated BF16,
    FP16 on Turing T4 (cc 7.5); fails closed on non-CUDA devices (AGENTS.md Rule 1)."""
    if dev.type != "cuda":
        raise RuntimeError(
            f"AGENTS.md Rule 1 fail-closed: live HF benchmark requires a CUDA device, got {dev!r}"
        )
    cap_fn = getattr(torch.cuda, "get_device_capability", None)
    if not callable(cap_fn):
        return torch.float16
    try:
        major, _ = cap_fn(dev)
    except Exception:
        return torch.float16
    if int(major) < 8:
        return torch.float16
    bf16_check = getattr(torch.cuda, "is_bf16_supported", None)
    if callable(bf16_check):
        try:
            if bool(bf16_check(including_emulation=False)):
                return torch.bfloat16
        except TypeError:
            if bool(bf16_check()):
                return torch.bfloat16
    return torch.float16


def _effective_vocab_chunk(vocab_chunk_size: int, vocab_size: int) -> int:
    """Guarantee strict ``< vocab_size`` chunking whenever ``vocab_size > 1`` (zero ``[M, V]`` allocs)."""
    vc = _check_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    vs = _check_int(vocab_size, "vocab_size", min_val=1)
    if vs <= 1:
        return 1
    return min(vc, vs - 1)


def _assert_strict_rfc8259_json(obj: Any) -> str:
    """Validate and serialize ``obj`` strictly per RFC-8259 (rejecting NaN/Inf)."""
    return dumps_strict_rfc8259(obj, indent=None, sort_keys=True)


def _save_json_atomic(path: str | Path, obj: Any) -> None:
    """Atomically write strict RFC-8259 JSON to ``path``."""
    text = dumps_strict_rfc8259(obj, indent=2, sort_keys=True) + "\n"
    atomic_write_text(Path(path), text)


@dataclass(frozen=True)
class MinimaxVocabConfigV80:
    """Configuration for the v8.0 Minimax Multi-Domain / Multi-Script Vocabulary Compiler."""

    vocab_chunk_size: int = 4096
    context_chunk_size: int = 256
    lambda_out: float = 1.0
    lambda_in: float = 0.05
    lambda_prior: float = 1e-6
    output_fisher_mode: str = "upper"  # "upper" (P/N_d) or "diag" ((P-Q)/N_d)
    hidden_metric_reg: float = 1e-6
    jacobi_sweeps: int | None = None
    eig_residual_tol: float = 1e-6
    eig_orth_tol: float = 1e-6
    hedge_rounds: int = 16
    hedge_eta: float | None = None
    hedge_loss_scale_cap: float = 10.0
    exact_dp_max_bins: int = 65536
    fit_tail_bias: bool = True
    tail_bias_prior_eps: float = 1e-12
    tail_bias_clip: float = 8.0
    decomp_abs_tol: float = 1e-9
    decomp_rel_tol: float = 1e-7

    def validate(self, *, vocab_size: int | None = None) -> None:
        _check_int(self.vocab_chunk_size, "vocab_chunk_size", min_val=1)
        _check_int(self.context_chunk_size, "context_chunk_size", min_val=1)
        _check_float(self.lambda_out, "lambda_out", min_val=0.0)
        _check_float(self.lambda_in, "lambda_in", min_val=0.0)
        _check_float(self.lambda_prior, "lambda_prior", min_val=0.0, strict_min=True)
        if self.output_fisher_mode not in ("upper", "diag"):
            raise ValueError(f"output_fisher_mode must be 'upper' or 'diag', got {self.output_fisher_mode!r}")
        _check_float(self.hidden_metric_reg, "hidden_metric_reg", min_val=0.0, strict_min=True)
        if self.jacobi_sweeps is not None:
            _check_int(self.jacobi_sweeps, "jacobi_sweeps", min_val=1, max_val=256)
        _check_float(self.eig_residual_tol, "eig_residual_tol", min_val=0.0, strict_min=True)
        _check_float(self.eig_orth_tol, "eig_orth_tol", min_val=0.0, strict_min=True)
        _check_int(self.hedge_rounds, "hedge_rounds", min_val=1, max_val=1024)
        if self.hedge_eta is not None:
            _check_float(self.hedge_eta, "hedge_eta", min_val=0.0, strict_min=True)
        _check_float(self.hedge_loss_scale_cap, "hedge_loss_scale_cap", min_val=1e-6, strict_min=True)
        _check_int(self.exact_dp_max_bins, "exact_dp_max_bins", min_val=1, max_val=1_000_000)
        _check_bool(self.fit_tail_bias, "fit_tail_bias")
        _check_float(self.tail_bias_prior_eps, "tail_bias_prior_eps", min_val=0.0, strict_min=True)
        _check_float(self.tail_bias_clip, "tail_bias_clip", min_val=0.0, strict_min=True)
        _check_float(self.decomp_abs_tol, "decomp_abs_tol", min_val=0.0, strict_min=True)
        _check_float(self.decomp_rel_tol, "decomp_rel_tol", min_val=0.0, strict_min=True)
        if vocab_size is not None:
            _check_int(vocab_size, "vocab_size", min_val=2)
