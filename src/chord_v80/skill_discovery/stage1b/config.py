# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1B configuration, pinned revisions, digest verification & measured L4 admission policy."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from chord_v80.skill_discovery.config import MAX_DISCOVERY_SEED_V80
from chord_v80.skill_discovery.triton_byte_gkd_src import TRITON_BYTE_GKD_KERNEL_SRC

STAGE1B_SCHEMA_V80 = "chord.v8_0.skill_discovery_stage1b.v1"
LOCKED_DEV_MANIFEST_SHA256_V80 = "70eec9cdf9908ffb1cd481d2a91fb3cce8357942b58dcfcbb44c0999f092d435"
PINNED_QWEN35_TOKENIZER_SHA256_V80 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
TRITON_BYTE_GKD_PINNED_SHA256_V80 = "c39fa38bfbaf8c5a6af87c95bf2d9ee3c2c8e35a07b860c8780e7f54fa8515ac"

PINNED_REVISIONS_STAGE1B_V80: dict[str, str] = {
    "base": "8faed761d45a263340a0528343f099c05c9a4323",
    "recipient": "2fc06364715b967f1860aea9cf38778875588b17",
    "d4": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "d7": "c03e6d358207e414f1eca0bb1891e29f1db0e242",
}

REGIME1_ARMS_V80: tuple[str, ...] = ("R", "G_all", "G_L", "C_L", "T", "N", "W", "J")
REGIME2_ARMS_V80: tuple[str, ...] = (
    "R", "G_all", "G4", "C4_sft", "G7", "C7_sft", "K4", "K4_byte", "K4_frozen", "K7_byte", "C4_no_anchor"
)
VALID_STAGE1B_REGIMES_V80: tuple[str, ...] = ("full", "regime1", "regime2")
DEFAULT_SOURCE_FFN_LAYERS_V80: tuple[int, ...] = (12, 18, 21, 27)
DEFAULT_RECIP_FFN_LAYERS_V80: tuple[int, ...] = (10, 15, 18, 23)
DEFAULT_DOSE_GRID_V80: tuple[float, ...] = (0.001, 0.003, 0.01, 0.03)
DEFAULT_TANGENT_ALPHAS_V80: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
MAX_SAFE_GRAM_DIM_LIMIT_V80: int = 4096


def verify_triton_byte_gkd_digest_v80() -> dict[str, Any]:
    """Verify locked ``TRITON_BYTE_GKD_KERNEL_SRC`` literal matches the live-L4 B24-qualified digest."""
    actual = hashlib.sha256(TRITON_BYTE_GKD_KERNEL_SRC.encode("utf-8")).hexdigest()
    return {
        "ok": actual == TRITON_BYTE_GKD_PINNED_SHA256_V80,
        "actual_sha256": actual,
        "pinned_sha256": TRITON_BYTE_GKD_PINNED_SHA256_V80,
    }


def _chk_int(val: Any, name: str, *, lo: int, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be int, got {val!r}")
    if val < lo or (hi is not None and val > hi):
        raise ValueError(f"{name} out of bounds [{lo}, {hi}], got {val}")
    return int(val)


def _chk_flt(val: Any, name: str, *, lo: float | None = None, hi: float | None = None, pos: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be finite float, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if pos and fv <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fv}")
    if lo is not None and fv < lo:
        raise ValueError(f"{name} must be >= {lo}, got {fv}")
    if hi is not None and fv > hi:
        raise ValueError(f"{name} must be <= {hi}, got {fv}")
    return fv


@dataclass(frozen=True)
class Stage1BConfigV80:
    """Preregistered Stage 1B two-regime empirical discovery configuration."""

    regime: str = "full"
    rank: int = 8
    tc_rank_pad: int = 16
    source_ffn_layers: tuple[int, ...] = DEFAULT_SOURCE_FFN_LAYERS_V80
    recip_ffn_layers: tuple[int, ...] = DEFAULT_RECIP_FFN_LAYERS_V80
    n_train_steps: int = 24
    code_tasks_per_step: int = 12
    prose_docs_per_step: int = 8
    eval_checkpoints: tuple[int, ...] = (0, 12, 24)
    learning_rate: float = 5e-5
    min_lr: float = 5e-6
    warmup_steps: int = 3
    grad_clip_norm: float = 1.0
    source_n_train_steps: int = 32
    source_batch_size: int = 8
    source_lr: float = 1e-4
    source_warmup_steps: int = 4
    source_train_n: int = 128
    source_sel_n: int = 16
    prose_train_n: int = 192
    prose_kl_train_target: float = 0.004
    prose_kl_sel_cap: float = 0.006
    prose_kl_val_cap: float = 0.01
    prose_ppl_train_cap: float = 1.01
    prose_ppl_sel_cap: float = 1.012
    prose_ppl_val_cap: float = 1.02
    code_ppl_val_cap: float = 1.02
    prose_dual_init: float = 4.0
    prose_dual_max: float = 64.0
    prose_dual_step: float = 0.5
    syntax_anchor_weight: float = 0.1
    syntax_margin_cap: float = 0.25
    rollout_horizon: int = 96
    max_new_tokens: int = 256
    max_prompt_tokens: int = 384
    max_scored_train_pos: int = 32
    row_tile_size: int = 128
    vocab_tile_size: int = 4096
    exact_gram_dim_limit: int = MAX_SAFE_GRAM_DIM_LIMIT_V80
    max_census_gram_dim: int = 2048
    ridge_lambda_prose: float = 1.0
    ridge_rho: float = 1e-2
    gkd_jsd_beta: float = 0.9
    dose_grid: tuple[float, ...] = DEFAULT_DOSE_GRID_V80
    tangent_alphas: tuple[float, ...] = DEFAULT_TANGENT_ALPHAS_V80
    null_rms_tol: float = 0.05
    min_discovery_pass_gain: int = 2
    max_newly_invalid_syntax: int = 0
    source_max_rel_disp: float = 0.02
    source_max_eff_rank: float = 8.0
    source_max_barrier: float = 0.01
    source_max_tangent_err: float = 0.15
    source_max_deriv_disagree: float = 0.05
    source_mcnemar_alpha: float = 0.05
    teacher_mcnemar_alpha: float = 1e-4
    teacher_min_verified_yield: float = 0.70
    teacher_min_syntax_yield: float = 0.95
    max_wall_sec: float = 3600.0
    max_vram_gib: float = 19.0
    contingency_factor: float = 1.15
    low_gpu_util_threshold_pct: float = 20.0
    seed: int = 20260902
    strict_dev_hash_check: bool = True
    enable_mixer_controls: bool = True
    enable_k7_byte: bool = True
    enable_short_ablations: bool = True
    enable_exploratory_alignments: bool = True

    def validate(self) -> None:
        """Fail-closed validation of all preregistered Stage 1B parameters."""
        if self.regime not in VALID_STAGE1B_REGIMES_V80:
            raise ValueError(f"regime must be in {VALID_STAGE1B_REGIMES_V80}, got {self.regime!r}")
        rk = _chk_int(self.rank, "rank", lo=1, hi=256)
        _chk_int(self.tc_rank_pad, "tc_rank_pad", lo=rk, hi=256)
        if not self.source_ffn_layers or len(self.source_ffn_layers) != len(self.recip_ffn_layers):
            raise ValueError("source_ffn_layers and recip_ffn_layers must be non-empty with equal length")
        for idx in self.source_ffn_layers:
            _chk_int(idx, "source_ffn_layer", lo=0, hi=256)
        for idx in self.recip_ffn_layers:
            _chk_int(idx, "recip_ffn_layer", lo=0, hi=256)
        n_tr = _chk_int(self.n_train_steps, "n_train_steps", lo=1, hi=512)
        _chk_int(self.code_tasks_per_step, "code_tasks_per_step", lo=1, hi=128)
        _chk_int(self.prose_docs_per_step, "prose_docs_per_step", lo=1, hi=128)
        if not self.eval_checkpoints or 0 not in self.eval_checkpoints or n_tr not in self.eval_checkpoints:
            raise ValueError("eval_checkpoints must include both 0 and n_train_steps")
        for ck in self.eval_checkpoints:
            _chk_int(ck, "eval_checkpoint", lo=0, hi=n_tr)
        lr = _chk_flt(self.learning_rate, "learning_rate", pos=True)
        min_lr = _chk_flt(self.min_lr, "min_lr", lo=0.0)
        if min_lr > lr:
            raise ValueError(f"min_lr ({min_lr}) must be <= learning_rate ({lr})")
        _chk_int(self.warmup_steps, "warmup_steps", lo=0, hi=n_tr)
        _chk_flt(self.grad_clip_norm, "grad_clip_norm", pos=True)
        s_steps = _chk_int(self.source_n_train_steps, "source_n_train_steps", lo=1, hi=512)
        _chk_int(self.source_batch_size, "source_batch_size", lo=1, hi=128)
        _chk_flt(self.source_lr, "source_lr", pos=True)
        _chk_int(self.source_warmup_steps, "source_warmup_steps", lo=0, hi=s_steps)
        _chk_int(self.source_train_n, "source_train_n", lo=1, hi=1000)
        _chk_int(self.source_sel_n, "source_sel_n", lo=1, hi=1000)
        _chk_int(self.prose_train_n, "prose_train_n", lo=1, hi=1000)
        _chk_flt(self.prose_kl_train_target, "prose_kl_train_target", pos=True)
        _chk_flt(self.prose_kl_sel_cap, "prose_kl_sel_cap", pos=True)
        _chk_flt(self.prose_kl_val_cap, "prose_kl_val_cap", pos=True)
        _chk_flt(self.prose_ppl_train_cap, "prose_ppl_train_cap", lo=1.0)
        _chk_flt(self.prose_ppl_sel_cap, "prose_ppl_sel_cap", lo=1.0)
        _chk_flt(self.prose_ppl_val_cap, "prose_ppl_val_cap", lo=1.0)
        _chk_flt(self.code_ppl_val_cap, "code_ppl_val_cap", lo=1.0)
        _chk_flt(self.prose_dual_init, "prose_dual_init", lo=0.0)
        _chk_flt(self.prose_dual_max, "prose_dual_max", pos=True)
        _chk_flt(self.prose_dual_step, "prose_dual_step", pos=True)
        _chk_flt(self.syntax_anchor_weight, "syntax_anchor_weight", lo=0.0)
        _chk_flt(self.syntax_margin_cap, "syntax_margin_cap", pos=True)
        _chk_int(self.rollout_horizon, "rollout_horizon", lo=1, hi=512)
        _chk_int(self.max_new_tokens, "max_new_tokens", lo=1, hi=1024)
        _chk_int(self.max_prompt_tokens, "max_prompt_tokens", lo=1, hi=2048)
        _chk_int(self.max_scored_train_pos, "max_scored_train_pos", lo=1, hi=1024)
        _chk_int(self.row_tile_size, "row_tile_size", lo=1, hi=4096)
        _chk_int(self.vocab_tile_size, "vocab_tile_size", lo=1, hi=131072)
        _chk_int(self.exact_gram_dim_limit, "exact_gram_dim_limit", lo=1, hi=MAX_SAFE_GRAM_DIM_LIMIT_V80)
        _chk_int(self.max_census_gram_dim, "max_census_gram_dim", lo=1, hi=MAX_SAFE_GRAM_DIM_LIMIT_V80)
        _chk_flt(self.ridge_lambda_prose, "ridge_lambda_prose", lo=0.0)
        _chk_flt(self.ridge_rho, "ridge_rho", pos=True)
        _chk_flt(self.gkd_jsd_beta, "gkd_jsd_beta", lo=0.0, hi=1.0)
        if not self.dose_grid:
            raise ValueError("dose_grid must be non-empty")
        for d_val in self.dose_grid:
            _chk_flt(d_val, "dose", pos=True)
        if len(self.tangent_alphas) < 2 or 0.0 not in self.tangent_alphas or 1.0 not in self.tangent_alphas:
            raise ValueError("tangent_alphas must include both 0.0 and 1.0")
        for a_val in self.tangent_alphas:
            _chk_flt(a_val, "tangent_alpha", lo=0.0, hi=1.0)
        _chk_flt(self.null_rms_tol, "null_rms_tol", pos=True)
        _chk_int(self.min_discovery_pass_gain, "min_discovery_pass_gain", lo=1, hi=42)
        _chk_int(self.max_newly_invalid_syntax, "max_newly_invalid_syntax", lo=0, hi=100)
        _chk_flt(self.source_max_rel_disp, "source_max_rel_disp", pos=True)
        _chk_flt(self.source_max_eff_rank, "source_max_eff_rank", pos=True)
        _chk_flt(self.source_max_barrier, "source_max_barrier", lo=0.0)
        _chk_flt(self.source_max_tangent_err, "source_max_tangent_err", pos=True)
        _chk_flt(self.source_max_deriv_disagree, "source_max_deriv_disagree", pos=True)
        _chk_flt(self.source_mcnemar_alpha, "source_mcnemar_alpha", pos=True, hi=1.0)
        _chk_flt(self.teacher_mcnemar_alpha, "teacher_mcnemar_alpha", pos=True, hi=1.0)
        _chk_flt(self.teacher_min_verified_yield, "teacher_min_verified_yield", lo=0.0, hi=1.0)
        _chk_flt(self.teacher_min_syntax_yield, "teacher_min_syntax_yield", lo=0.0, hi=1.0)
        _chk_flt(self.max_wall_sec, "max_wall_sec", pos=True)
        _chk_flt(self.max_vram_gib, "max_vram_gib", pos=True)
        _chk_flt(self.contingency_factor, "contingency_factor", lo=1.0)
        _chk_flt(self.low_gpu_util_threshold_pct, "low_gpu_util_threshold_pct", lo=0.0)
        _chk_int(self.seed, "seed", lo=0, hi=MAX_DISCOVERY_SEED_V80)

    def effective_gram_dim_limit(self) -> int:
        """Exact dual-Gram limit incorporating #1563 floor (3072) and safe L4 cap (<= 4096)."""
        return min(
            MAX_SAFE_GRAM_DIM_LIMIT_V80, max(3072, int(self.exact_gram_dim_limit), int(self.max_census_gram_dim))
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize Stage 1B configuration to strict RFC-8259 JSON-safe dictionary."""
        return {
            "regime": self.regime,
            "rank": int(self.rank),
            "tc_rank_pad": int(self.tc_rank_pad),
            "source_ffn_layers": [int(x) for x in self.source_ffn_layers],
            "recip_ffn_layers": [int(x) for x in self.recip_ffn_layers],
            "n_train_steps": int(self.n_train_steps),
            "code_tasks_per_step": int(self.code_tasks_per_step),
            "prose_docs_per_step": int(self.prose_docs_per_step),
            "eval_checkpoints": [int(x) for x in self.eval_checkpoints],
            "learning_rate": float(self.learning_rate),
            "min_lr": float(self.min_lr),
            "warmup_steps": int(self.warmup_steps),
            "grad_clip_norm": float(self.grad_clip_norm),
            "source_n_train_steps": int(self.source_n_train_steps),
            "source_batch_size": int(self.source_batch_size),
            "source_lr": float(self.source_lr),
            "source_warmup_steps": int(self.source_warmup_steps),
            "prose_kl_train_target": float(self.prose_kl_train_target),
            "prose_kl_sel_cap": float(self.prose_kl_sel_cap),
            "prose_kl_val_cap": float(self.prose_kl_val_cap),
            "prose_ppl_val_cap": float(self.prose_ppl_val_cap),
            "code_ppl_val_cap": float(self.code_ppl_val_cap),
            "syntax_anchor_weight": float(self.syntax_anchor_weight),
            "rollout_horizon": int(self.rollout_horizon),
            "max_new_tokens": int(self.max_new_tokens),
            "max_prompt_tokens": int(self.max_prompt_tokens),
            "row_tile_size": int(self.row_tile_size),
            "vocab_tile_size": int(self.vocab_tile_size),
            "exact_gram_dim_limit": int(self.effective_gram_dim_limit()),
            "max_census_gram_dim": int(self.max_census_gram_dim),
            "gkd_jsd_beta": float(self.gkd_jsd_beta),
            "dose_grid": [float(x) for x in self.dose_grid],
            "min_discovery_pass_gain": int(self.min_discovery_pass_gain),
            "max_wall_sec": float(self.max_wall_sec),
            "max_vram_gib": float(self.max_vram_gib),
            "contingency_factor": float(self.contingency_factor),
            "low_gpu_util_threshold_pct": float(self.low_gpu_util_threshold_pct),
            "seed": int(self.seed),
            "strict_dev_hash_check": bool(self.strict_dev_hash_check),
        }


def select_stage1b_admission_plan_v80(
    *,
    t_fixed_sec: float,
    stage_unit_costs_sec: Mapping[str, tuple[int, float]],
    t_sandbox_sec: float,
    t_report_sec: float,
    optional_stage_costs_sec: Mapping[str, float],
    measured_peak_vram_gib: float,
    k7_coresident_vram_gib: float | None = None,
    cfg: Stage1BConfigV80 | None = None,
) -> dict[str, Any]:
    """Measured pilot admission extrapolation with precommitted 4-step shedding order (Astra §12.3)."""
    c = cfg if cfg is not None else Stage1BConfigV80()
    c.validate()
    core_var = sum(
        _chk_int(cnt, f"stage_count[{k}]", lo=0) * _chk_flt(unit, f"stage_unit[{k}]", lo=0.0)
        for k, (cnt, unit) in stage_unit_costs_sec.items()
    )
    core_raw = (
        _chk_flt(t_fixed_sec, "t_fixed_sec", lo=0.0)
        + core_var
        + _chk_flt(t_sandbox_sec, "t_sandbox_sec", lo=0.0)
        + _chk_flt(t_report_sec, "t_report_sec", lo=0.0)
    )
    peak_vram = _chk_flt(measured_peak_vram_gib, "measured_peak_vram_gib", lo=0.0)
    shed_order = ("mixer_controls", "k7_byte", "short_ablations", "exploratory_alignments")
    active: dict[str, bool] = {
        "mixer_controls": bool(c.enable_mixer_controls),
        "k7_byte": bool(c.enable_k7_byte),
        "short_ablations": bool(c.enable_short_ablations),
        "exploratory_alignments": bool(c.enable_exploratory_alignments),
    }
    opt_costs = {k: _chk_flt(optional_stage_costs_sec.get(k, 0.0), f"opt_cost[{k}]", lo=0.0) for k in shed_order}
    dropped: list[str] = []

    if active["k7_byte"] and k7_coresident_vram_gib is not None:
        if _chk_flt(k7_coresident_vram_gib, "k7_coresident_vram_gib", lo=0.0) > float(c.max_vram_gib):
            active["k7_byte"] = False
            dropped.append("k7_byte_vram_exceeded")

    def _proj_sec() -> float:
        extra = sum(opt_costs[k] for k in shed_order if active[k])
        return (core_raw + extra) * float(c.contingency_factor)

    for key in shed_order:
        if _proj_sec() > float(c.max_wall_sec) and active[key]:
            active[key] = False
            dropped.append(key)

    wall_ok = _proj_sec() <= float(c.max_wall_sec)
    vram_ok = peak_vram <= float(c.max_vram_gib)
    admitted = wall_ok and vram_ok
    untestable: list[str] = []
    if not wall_ok:
        untestable.append(f"mandatory_core_exceeds_wall_budget({_proj_sec():.1f}s>{c.max_wall_sec:.1f}s)")
    if not vram_ok:
        untestable.append(f"measured_peak_vram_exceeds_cap({peak_vram:.2f}GiB>{c.max_vram_gib:.2f}GiB)")

    return {
        "admitted": bool(admitted),
        "projected_total_sec": float(_proj_sec()),
        "core_raw_sec": float(core_raw),
        "contingency_factor": float(c.contingency_factor),
        "max_wall_sec": float(c.max_wall_sec),
        "measured_peak_vram_gib": float(peak_vram),
        "max_vram_gib": float(c.max_vram_gib),
        "run_mixer_controls": bool(active["mixer_controls"] and admitted),
        "run_k7_byte": bool(active["k7_byte"] and admitted),
        "run_short_ablations": bool(active["short_ablations"] and admitted),
        "run_exploratory_alignments": bool(active["exploratory_alignments"] and admitted),
        "dropped_optional_stages": dropped,
        "untestable_hypotheses": untestable,
        "preserves_primary_contrasts_and_full_panels": True,
        "action": "execute" if admitted else "fail_closed_feasibility_report",
    }
