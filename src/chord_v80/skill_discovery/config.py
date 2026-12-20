# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Configuration, validation, and single-L4 priority-shedding budget for Stage 1 skill discovery."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Any

SKILL_DISCOVERY_SCHEMA_V80 = "chord.v8_0.skill_discovery.v1"
DEV_MANIFEST_SCHEMA_V80 = "chord.v8_0.mbpp_dev_manifest.v1"
MAX_DISCOVERY_SEED_V80 = (1 << 31) - 1

PRIMARY_DISCOVERY_ARMS_V80: tuple[str, ...] = ("R", "T", "N", "G", "C", "W", "J")
DEFAULT_NULL_SEEDS_V80: tuple[int, ...] = (101, 202, 303)


def verify_ozaki_fp64_env_v80(*, strict_import_order: bool = True) -> dict[str, Any]:
    """Verify AGENTS.md Rule 5 Ozaki FP64 env vars AND pre-PyTorch initialization ordering (B26)."""
    emul = os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION")
    strat = os.environ.get("CUBLAS_EMULATION_STRATEGY")
    pkg = sys.modules.get("chord_v80.skill_discovery")
    torch_before = bool(getattr(pkg, "_TORCH_IMPORTED_BEFORE_OZAKI_V80", False)) if pkg is not None else False
    env_ok = (emul == "1") and (strat == "performant")
    order_ok = (not strict_import_order) or (not torch_before)
    return {
        "ok": bool(env_ok and order_ok),
        "env_ok": bool(env_ok),
        "torch_imported_before_ozaki": bool(torch_before),
        "cublas_emulate_double_precision": emul,
        "cublas_emulation_strategy": strat,
    }


def derive_eval_checkpoints_v80(n_train_steps: int) -> tuple[int, ...]:
    """Derive valid monotone evaluation checkpoints including 0 and ``n_train_steps`` (N06)."""
    n = _check_int_range(n_train_steps, "n_train_steps", min_val=1, max_val=2000)
    raw = sorted({0, max(1, n // 4), max(1, n // 2), n})
    return tuple(x for x in raw if x <= n)

ARCHIVED_MBPP_DEV_SPLIT_HASHES_V80: dict[str, str] = {
    "cal_train": "38017763d14a821d75cd55c16743a936e6a383f70b9da35881c824c9da9ef597",
    "donor_screen_val": "1fae542f5fdfe4bc50a7a2a9f2bb1b69bba917d374f84bab71e66b810ac78e30",
    "functional_val": "b0edce270b231778c92591da6dfae79b830d8a3e352a2e7425b357c7c3670ca6",
    "internal_val": "043c313b66e50f07674103450f8898172b788dd51fe5f01979420967c42263e6",
}


def _check_int_range(val: Any, name: str, *, min_val: int, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int, got {val!r}")
    if val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return int(val)


def _check_finite_float(val: Any, name: str, *, min_val: float | None = None, strict_pos: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if strict_pos and fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fval}")
    if min_val is not None and fval < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {fval}")
    return fval


@dataclass(frozen=True)
class DiscoveryConfigV80:
    """Preregistered Stage 1 cross-architecture skill-transfer discovery configuration."""

    rank: int = 16
    input_subspace_dim: int = 128
    obstruction_ranks: tuple[int, ...] = (4, 8, 16, 32, 64)
    n_train_steps: int = 48
    train_batch_size: int = 8
    eval_checkpoints: tuple[int, ...] = (0, 12, 24, 48)
    n_donor_traj_tasks: int = 64
    max_new_tokens: int = 256
    vocab_chunk_size: int = 16384
    injection_alphas: tuple[float, ...] = (0.0625, 0.25, 1.0)
    tangent_alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    ridge_lambda_prose: float = 1.0
    ridge_rho: float = 1e-2
    learning_rate: float = 2e-4
    gkd_beta: float = 0.5
    gkd_steps: int = 4
    null_rms_tol: float = 0.05
    max_newly_invalid_syntax: int = 0
    max_prose_kl: float = 0.01
    max_prose_ppl_ratio: float = 1.02
    max_code_ppl_ratio: float = 1.02
    min_discovery_pass_gain: int = 2
    max_wall_sec: float = 5400.0
    max_vram_gib: float = 19.0
    low_gpu_util_threshold_pct: float = 20.0
    seed: int = 20260901
    strict_dev_hash_check: bool = True
    enable_gkd_extension: bool = True
    enable_dense_control: bool = True

    def validate(self) -> None:
        """Fail-closed validation of all preregistered discovery parameters."""
        _check_int_range(self.rank, "rank", min_val=1, max_val=512)
        _check_int_range(self.input_subspace_dim, "input_subspace_dim", min_val=1, max_val=4096)
        _check_int_range(self.n_train_steps, "n_train_steps", min_val=1, max_val=2000)
        _check_int_range(self.train_batch_size, "train_batch_size", min_val=1, max_val=128)
        _check_int_range(self.n_donor_traj_tasks, "n_donor_traj_tasks", min_val=1, max_val=512)
        _check_int_range(self.max_new_tokens, "max_new_tokens", min_val=1, max_val=2048)
        _check_int_range(self.vocab_chunk_size, "vocab_chunk_size", min_val=1, max_val=131072)
        _check_int_range(self.gkd_steps, "gkd_steps", min_val=0, max_val=128)
        _check_int_range(self.max_newly_invalid_syntax, "max_newly_invalid_syntax", min_val=0, max_val=100)
        _check_int_range(self.min_discovery_pass_gain, "min_discovery_pass_gain", min_val=1, max_val=42)
        _check_int_range(self.seed, "seed", min_val=0, max_val=MAX_DISCOVERY_SEED_V80)

        if not self.obstruction_ranks:
            raise ValueError("obstruction_ranks must be non-empty")
        for r_val in self.obstruction_ranks:
            _check_int_range(r_val, "obstruction_ranks element", min_val=1, max_val=4096)
        ckpts = self.eval_checkpoints
        if not ckpts or 0 not in ckpts or self.n_train_steps not in ckpts:
            raise ValueError("eval_checkpoints must include both 0 and n_train_steps")
        for ck in self.eval_checkpoints:
            _check_int_range(ck, "eval_checkpoints element", min_val=0, max_val=self.n_train_steps)
        if not self.injection_alphas:
            raise ValueError("injection_alphas must be non-empty")
        for a_val in self.injection_alphas:
            _check_finite_float(a_val, "injection_alpha", strict_pos=True)
        if len(self.tangent_alphas) < 2 or 0.0 not in self.tangent_alphas or 1.0 not in self.tangent_alphas:
            raise ValueError("tangent_alphas must include both 0.0 and 1.0")
        for ta in self.tangent_alphas:
            val = _check_finite_float(ta, "tangent_alpha", min_val=0.0)
            if val > 1.0:
                raise ValueError(f"tangent_alpha must be <= 1.0, got {val}")

        _check_finite_float(self.ridge_lambda_prose, "ridge_lambda_prose", min_val=0.0)
        _check_finite_float(self.ridge_rho, "ridge_rho", strict_pos=True)
        _check_finite_float(self.learning_rate, "learning_rate", strict_pos=True)
        gkd_b = _check_finite_float(self.gkd_beta, "gkd_beta", min_val=0.0)
        if gkd_b > 1.0:
            raise ValueError(f"gkd_beta must be in [0, 1], got {gkd_b}")
        _check_finite_float(self.null_rms_tol, "null_rms_tol", strict_pos=True)
        _check_finite_float(self.max_prose_kl, "max_prose_kl", min_val=0.0)
        _check_finite_float(self.max_prose_ppl_ratio, "max_prose_ppl_ratio", min_val=1.0)
        _check_finite_float(self.max_code_ppl_ratio, "max_code_ppl_ratio", min_val=1.0)
        _check_finite_float(self.max_wall_sec, "max_wall_sec", strict_pos=True)
        _check_finite_float(self.max_vram_gib, "max_vram_gib", strict_pos=True)
        _check_finite_float(self.low_gpu_util_threshold_pct, "low_gpu_util_threshold_pct", min_val=0.0)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to strict JSON-safe dictionary."""
        return {
            "rank": int(self.rank),
            "input_subspace_dim": int(self.input_subspace_dim),
            "obstruction_ranks": [int(x) for x in self.obstruction_ranks],
            "n_train_steps": int(self.n_train_steps),
            "train_batch_size": int(self.train_batch_size),
            "eval_checkpoints": [int(x) for x in self.eval_checkpoints],
            "n_donor_traj_tasks": int(self.n_donor_traj_tasks),
            "max_new_tokens": int(self.max_new_tokens),
            "vocab_chunk_size": int(self.vocab_chunk_size),
            "injection_alphas": [float(x) for x in self.injection_alphas],
            "tangent_alphas": [float(x) for x in self.tangent_alphas],
            "ridge_lambda_prose": float(self.ridge_lambda_prose),
            "ridge_rho": float(self.ridge_rho),
            "learning_rate": float(self.learning_rate),
            "gkd_beta": float(self.gkd_beta),
            "gkd_steps": int(self.gkd_steps),
            "null_rms_tol": float(self.null_rms_tol),
            "max_newly_invalid_syntax": int(self.max_newly_invalid_syntax),
            "max_prose_kl": float(self.max_prose_kl),
            "max_prose_ppl_ratio": float(self.max_prose_ppl_ratio),
            "max_code_ppl_ratio": float(self.max_code_ppl_ratio),
            "min_discovery_pass_gain": int(self.min_discovery_pass_gain),
            "max_wall_sec": float(self.max_wall_sec),
            "max_vram_gib": float(self.max_vram_gib),
            "low_gpu_util_threshold_pct": float(self.low_gpu_util_threshold_pct),
            "seed": int(self.seed),
            "strict_dev_hash_check": bool(self.strict_dev_hash_check),
            "enable_gkd_extension": bool(self.enable_gkd_extension),
            "enable_dense_control": bool(self.enable_dense_control),
        }


def select_priority_shedding_plan_v80(
    projected_core_sec: float,
    *,
    projected_gkd_sec: float,
    projected_dense_sec: float,
    projected_exploratory_sec: float,
    max_wall_sec: float = 5400.0,
) -> dict[str, Any]:
    """Deterministic 5-step priority-shedding schedule preserving the 7 primary arms and gates.

    Never shortens functional generation budgets or weakens acceptance gates. If the 7 primary arms
    alone exceed ``max_wall_sec``, returns ``admitted=False`` so callers report the timing pilot
    and defer the full run cleanly.
    """
    core = _check_finite_float(projected_core_sec, "projected_core_sec", min_val=0.0)
    gkd = _check_finite_float(projected_gkd_sec, "projected_gkd_sec", min_val=0.0)
    dense = _check_finite_float(projected_dense_sec, "projected_dense_sec", min_val=0.0)
    expl = _check_finite_float(projected_exploratory_sec, "projected_exploratory_sec", min_val=0.0)
    cap = _check_finite_float(max_wall_sec, "max_wall_sec", strict_pos=True)

    run_gkd = True
    run_dense = True
    run_exploratory = True
    dropped: list[str] = []

    def _total() -> float:
        return core + (gkd if run_gkd else 0.0) + (dense if run_dense else 0.0) + (expl if run_exploratory else 0.0)

    if _total() > cap:
        run_gkd = False
        dropped.append("extended_gkd_comparison")
    if _total() > cap:
        run_dense = False
        dropped.append("secondary_dense_control_extras")
    if _total() > cap:
        run_exploratory = False
        dropped.append("exploratory_alignment_variants")

    admitted = _total() <= cap
    return {
        "admitted": admitted,
        "projected_total_sec": float(_total()),
        "max_wall_sec": float(cap),
        "preserve_seven_primary_arms": True,
        "preserve_generation_length_and_gates": True,
        "run_gkd_extension": run_gkd and admitted,
        "run_dense_control_extras": run_dense and admitted,
        "run_exploratory_alignments": run_exploratory and admitted,
        "dropped_optional_stages": dropped,
        "action": "execute" if admitted else "report_pilot_and_defer",
    }
