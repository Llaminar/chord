# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Canonical 21-category Module #51 CycleLedger, exact rational crossover, and MTP accounting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from chord_v80.hub.citations import lean_theorem
from chord_v80.hub.json_strict import validate_int

__all__ = [
    "CycleLedgerV80",
    "SelfSpecDecodeConfigV80",
    "_build_executed_and_per_cycle_ledgers_v80",
    "active_fraction_threshold_v80",
    "cap_extra_opt_v80",
    "crossover_iff_v80",
    "default_expected_emitted_fraction_v80",
    "default_expected_emitted_v80",
    "mtp_param_accounting_ok_v80",
    "resolve_default_mtp_dims_v80",
]


def resolve_default_mtp_dims_v80(
    d_model: int,
    rank_r: int | None = None,
    feat_dim_n: int | None = None,
) -> tuple[int, int]:
    """Single source of truth for default ``(rank_r, feat_dim_n)`` shared by Stage 0 and Stage 2."""
    validate_int(d_model, "d_model", min_val=1)
    r_val = min(d_model, 32) if rank_r is None else int(rank_r)
    n_val = min(d_model, 16) if feat_dim_n is None else int(feat_dim_n)
    validate_int(r_val, "rank_r", min_val=1, max_val=d_model)
    validate_int(n_val, "feat_dim_n", min_val=1, max_val=d_model)
    return r_val, n_val


def default_expected_emitted_fraction_v80(gamma: int, alpha: int | float | Fraction = Fraction(9, 10)) -> Fraction:
    """Exact rational geometric expected tokens/cycle ``sum_{k=0..gamma} alpha^k <= gamma + 1`` (zero float drift!)."""
    validate_int(gamma, "gamma", min_val=1)
    if isinstance(alpha, bool):
        raise ValueError("alpha must be in [0, 1], got bool")
    if isinstance(alpha, Fraction):
        a_frac = alpha
    elif isinstance(alpha, int):
        a_frac = Fraction(alpha, 1)
    elif isinstance(alpha, float):
        if not math.isfinite(alpha):
            raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
        a_frac = Fraction(str(alpha))
    else:
        raise ValueError(f"alpha must be numeric in [0, 1], got {alpha!r}")
    if a_frac < 0 or a_frac > 1:
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
    if a_frac == 1:
        return Fraction(gamma + 1, 1)
    total = Fraction(0, 1)
    term = Fraction(1, 1)
    for _ in range(gamma + 1):
        total += term
        term *= a_frac
    return total


def default_expected_emitted_v80(gamma: int, alpha: float = 0.9) -> float:
    """Floating-point display value of exact ``default_expected_emitted_fraction_v80``."""
    return float(default_expected_emitted_fraction_v80(gamma, alpha=alpha))


def _to_positive_fraction(val: int | float | Fraction, name: str) -> Fraction:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a positive finite number, got bool")
    if isinstance(val, Fraction):
        frac = val
    elif isinstance(val, int):
        frac = Fraction(val, 1)
    elif isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite > 0, got {val!r}")
        frac = Fraction(str(val))
    else:
        raise ValueError(f"{name} must be numeric, got {val!r}")
    if frac <= 0:
        raise ValueError(f"{name} must be > 0, got {val!r}")
    return frac


@dataclass(frozen=True)
class SelfSpecDecodeConfigV80:
    """Configuration for Module #51 lossless self-verifying speculative decoding."""

    max_new_tokens: int = 16
    gamma: int = 4
    vocab_cap: int = 64
    init_vocab_cap: int | None = None
    temperature: float = 0.0
    seed: int = 12345
    target_speedup: float = 2.7
    eos_token_id: int | None = None
    pad_token_id: int | None = None
    slice_prefill_logits: bool = True

    def __post_init__(self) -> None:
        validate_int(self.max_new_tokens, "max_new_tokens", min_val=1)
        validate_int(self.gamma, "gamma", min_val=1)
        validate_int(self.vocab_cap, "vocab_cap", min_val=1)
        if self.init_vocab_cap is not None:
            validate_int(self.init_vocab_cap, "init_vocab_cap", min_val=1)
            if self.init_vocab_cap > self.vocab_cap:
                raise ValueError(f"init_vocab_cap ({self.init_vocab_cap}) must be <= vocab_cap ({self.vocab_cap})")
        validate_int(self.seed, "seed", min_val=0)
        if self.eos_token_id is not None:
            validate_int(self.eos_token_id, "eos_token_id", min_val=0)
        if self.pad_token_id is not None:
            validate_int(self.pad_token_id, "pad_token_id", min_val=0)
        if (
            isinstance(self.temperature, bool)
            or not math.isfinite(float(self.temperature))
            or float(self.temperature) < 0.0
        ):
            raise ValueError(f"temperature must be finite >= 0, got {self.temperature!r}")
        if (
            isinstance(self.target_speedup, bool)
            or not math.isfinite(float(self.target_speedup))
            or float(self.target_speedup) <= 0.0
        ):
            raise ValueError(f"target_speedup must be finite > 0, got {self.target_speedup!r}")


@dataclass(frozen=True)
class CycleLedgerV80:
    """Exact canonical 21-category per-cycle HBM ledger matching ``Chord.V80.PromptSubcircuitAndMTP.CycleLedger``."""

    draft_backbone: int = 0
    draft_mtp: int = 0
    draft_input: int = 0
    draft_output: int = 0
    draft_kv_read: int = 0
    draft_kv_write: int = 0
    draft_state_read: int = 0
    draft_state_write: int = 0
    verify_backbone: int = 0
    verify_input: int = 0
    verify_output: int = 0
    verify_kv_read: int = 0
    verify_kv_write: int = 0
    verify_state_read: int = 0
    verify_state_write: int = 0
    tree_maintenance: int = 0
    support_traffic: int = 0
    activation_traffic: int = 0
    sampling_traffic: int = 0
    rollback_traffic: int = 0
    other_traffic: int = 0

    def __post_init__(self) -> None:
        for fname in (
            "draft_backbone", "draft_mtp", "draft_input", "draft_output",
            "draft_kv_read", "draft_kv_write", "draft_state_read", "draft_state_write",
            "verify_backbone", "verify_input", "verify_output", "verify_kv_read",
            "verify_kv_write", "verify_state_read", "verify_state_write",
            "tree_maintenance", "support_traffic", "activation_traffic",
            "sampling_traffic", "rollback_traffic", "other_traffic",
        ):
            validate_int(getattr(self, fname), fname, min_val=0)

    @property
    def draft_traffic(self) -> int:
        return (
            self.draft_backbone + self.draft_mtp + self.draft_input + self.draft_output
            + self.draft_kv_read + self.draft_kv_write + self.draft_state_read + self.draft_state_write
        )

    @property
    def verify_traffic(self) -> int:
        return (
            self.verify_backbone + self.verify_input + self.verify_output + self.verify_kv_read
            + self.verify_kv_write + self.verify_state_read + self.verify_state_write
        )

    @property
    def primary_traffic(self) -> int:
        return self.draft_traffic + self.verify_traffic

    @property
    def aux_traffic(self) -> int:
        return (
            self.tree_maintenance + self.support_traffic + self.activation_traffic
            + self.sampling_traffic + self.rollback_traffic + self.other_traffic
        )

    @property
    def total_traffic(self) -> int:
        return self.primary_traffic + self.aux_traffic

    def valid_cycle_trace(self, d: int, v: int, r: int, n: int, cap: int) -> bool:
        """Exact mirror of Module #51 4-proposal ``ValidCycleTrace`` (L2504–2507)."""
        return self.valid_cycle_trace_gamma(d, v, r, n, cap, gamma=4)

    def valid_cycle_trace_gamma(self, d: int, v: int, r: int, n: int, cap: int, *, gamma: int) -> bool:
        """Generalized ``gamma``-proposal structural pricing check (equals Lean ``ValidCycleTrace`` at ``gamma=4``)."""
        validate_int(d, "d", min_val=1)
        validate_int(v, "v", min_val=1)
        validate_int(r, "r", min_val=1)
        validate_int(n, "n", min_val=1)
        validate_int(cap, "cap", min_val=1)
        validate_int(gamma, "gamma", min_val=1)
        return (
            self.draft_backbone > 0
            and self.draft_mtp >= gamma * (2 * (d * r + gamma * r * n))
            and self.draft_input >= gamma * (2 * d)
            and self.draft_output >= gamma * (2 * cap * d)
            and self.verify_backbone > 0
            and self.verify_input >= 2 * (gamma + 1) * d
            and self.verify_output >= 2 * v * d
        )

    def valid_self_draft_executed_trace(
        self,
        d: int,
        v: int,
        r: int,
        n: int,
        cap: int,
        *,
        total_drafted: int,
        total_verify_cycles: int,
        total_verify_tokens: int,
        mtp_elem_bytes: int = 2,
        lm_elem_bytes: int = 2,
        emb_elem_bytes: int = 2,
    ) -> bool:
        """Structural trace check for zero-draft-backbone self-drafting MTP (distinct from auxiliary-draft #51)."""
        validate_int(d, "d", min_val=1)
        validate_int(v, "v", min_val=1)
        validate_int(r, "r", min_val=1)
        validate_int(n, "n", min_val=1)
        validate_int(cap, "cap", min_val=1)
        validate_int(total_drafted, "total_drafted", min_val=1)
        validate_int(total_verify_cycles, "total_verify_cycles", min_val=1)
        validate_int(total_verify_tokens, "total_verify_tokens", min_val=1)
        validate_int(mtp_elem_bytes, "mtp_elem_bytes", min_val=1)
        validate_int(lm_elem_bytes, "lm_elem_bytes", min_val=1)
        validate_int(emb_elem_bytes, "emb_elem_bytes", min_val=1)
        return (
            self.draft_backbone == 0
            and self.draft_input == 0
            and self.draft_mtp >= total_drafted * mtp_elem_bytes * (d * r + r * n)
            and self.draft_output >= total_drafted * lm_elem_bytes * cap * d
            and self.verify_backbone >= total_verify_cycles
            and self.verify_input >= total_verify_tokens * emb_elem_bytes * d
            and self.verify_output >= total_verify_cycles * lm_elem_bytes * v * d
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "draft_backbone": self.draft_backbone,
            "draft_mtp": self.draft_mtp,
            "draft_input": self.draft_input,
            "draft_output": self.draft_output,
            "draft_kv_read": self.draft_kv_read,
            "draft_kv_write": self.draft_kv_write,
            "draft_state_read": self.draft_state_read,
            "draft_state_write": self.draft_state_write,
            "verify_backbone": self.verify_backbone,
            "verify_input": self.verify_input,
            "verify_output": self.verify_output,
            "verify_kv_read": self.verify_kv_read,
            "verify_kv_write": self.verify_kv_write,
            "verify_state_read": self.verify_state_read,
            "verify_state_write": self.verify_state_write,
            "tree_maintenance": self.tree_maintenance,
            "support_traffic": self.support_traffic,
            "activation_traffic": self.activation_traffic,
            "sampling_traffic": self.sampling_traffic,
            "rollback_traffic": self.rollback_traffic,
            "other_traffic": self.other_traffic,
            "draft_traffic": self.draft_traffic,
            "verify_traffic": self.verify_traffic,
            "primary_traffic": self.primary_traffic,
            "aux_traffic": self.aux_traffic,
            "total_traffic": self.total_traffic,
        }


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.mtpParamAccounting")
def mtp_param_accounting_ok_v80(d: int, r: int, gamma: int, n: int) -> tuple[bool, int, int]:
    """Check Module #51 ``mtpParamAccounting`` (`2*(d*r + gamma*r*n) <= 2*(4*d*d)`)."""
    validate_int(d, "d", min_val=1)
    validate_int(r, "r", min_val=1)
    validate_int(gamma, "gamma", min_val=1)
    validate_int(n, "n", min_val=1)
    used_bytes = 2 * (d * r + gamma * r * n)
    cap_bytes = 2 * (4 * d * d)
    return used_bytes <= cap_bytes, used_bytes, cap_bytes


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.crossoverIff")
def crossover_iff_v80(
    baseline_bytes: int,
    cycle_bytes: int,
    expected_emitted: int | float | Fraction,
    target_speedup: int | float | Fraction,
) -> dict[str, Any]:
    """Exact rational/integer Module #51 ``crossoverIff`` gate (immune to float rounding at boundaries)."""
    validate_int(baseline_bytes, "baseline_bytes", min_val=1)
    validate_int(cycle_bytes, "cycle_bytes", min_val=1)
    e_frac = _to_positive_fraction(expected_emitted, "expected_emitted")
    tau_frac = _to_positive_fraction(target_speedup, "target_speedup")

    lhs_int = e_frac.numerator * baseline_bytes * tau_frac.denominator
    rhs_int = cycle_bytes * e_frac.denominator * tau_frac.numerator
    passes = lhs_int > rhs_int

    thresh_frac = (Fraction(baseline_bytes, 1) * e_frac) / tau_frac
    speed_frac = (e_frac * Fraction(baseline_bytes, 1)) / Fraction(cycle_bytes, 1)
    headroom_frac = thresh_frac - Fraction(cycle_bytes, 1)

    def _safe_float(fr: Fraction, label: str) -> float:
        try:
            v = float(fr)
        except OverflowError as exc:
            raise ValueError(f"Derived telemetry {label} overflowed IEEE-754 float64") from exc
        if not math.isfinite(v):
            raise ValueError(f"Derived telemetry {label} is non-finite")
        return v

    return {
        "passes": passes,
        "realized_speedup": _safe_float(speed_frac, "realized_speedup"),
        "target_speedup": _safe_float(tau_frac, "target_speedup"),
        "threshold_bytes": _safe_float(thresh_frac, "threshold_bytes"),
        "cycle_bytes": cycle_bytes,
        "headroom_bytes": _safe_float(headroom_frac, "headroom_bytes"),
    }


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.capExtraOptSpec")
def cap_extra_opt_v80(
    baseline_bytes: int,
    primary_cycle_bytes: int,
    emission_num: int,
    emission_den: int,
    speed_num: int,
    speed_den: int,
) -> int | None:
    """Exact integer mirror of Module #51 ``capExtraOpt`` (returns ``None`` when ``speed_num == 0`` or infeasible)."""
    validate_int(baseline_bytes, "baseline_bytes", min_val=1)
    validate_int(primary_cycle_bytes, "primary_cycle_bytes", min_val=1)
    validate_int(emission_num, "emission_num", min_val=1)
    validate_int(emission_den, "emission_den", min_val=1)
    validate_int(speed_num, "speed_num", min_val=0)
    validate_int(speed_den, "speed_den", min_val=1)
    if speed_num == 0:
        return None
    lhs = baseline_bytes * emission_num * speed_den
    rhs = primary_cycle_bytes * emission_den * speed_num
    if lhs <= rhs:
        return None
    denom = emission_den * speed_num
    return (lhs - rhs - 1) // denom


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.activeFractionThreshold")
def active_fraction_threshold_v80(
    full_backbone_bytes: int,
    baseline_bytes: int,
    non_draft_cycle_bytes: int,
    expected_emitted: int | float | Fraction,
    target_speedup: int | float | Fraction,
    gamma: int = 4,
) -> float:
    """Exact Module #51 ``activeFractionThreshold`` max active FFN/backbone draft fraction ``f_max``."""
    validate_int(full_backbone_bytes, "full_backbone_bytes", min_val=1)
    validate_int(baseline_bytes, "baseline_bytes", min_val=1)
    validate_int(non_draft_cycle_bytes, "non_draft_cycle_bytes", min_val=0)
    validate_int(gamma, "gamma", min_val=1)
    e_frac = _to_positive_fraction(expected_emitted, "expected_emitted")
    tau_frac = _to_positive_fraction(target_speedup, "target_speedup")
    thresh = (Fraction(baseline_bytes, 1) * e_frac) / tau_frac
    f_frac = (thresh - Fraction(non_draft_cycle_bytes, 1)) / Fraction(gamma * full_backbone_bytes, 1)
    return float(f_frac)


def _build_executed_and_per_cycle_ledgers_v80(
    *,
    tot_rows: int = 1,
    tot_prompt_tokens: int = 0,
    prompt_index_cast_bytes: int = 0,
    tot_cycles: int,
    tot_drafted: int,
    tot_verify_tokens: int,
    tot_kv_read_tokens: int = 0,
    tot_kv_cat_extra_write_tokens: int = 0,
    tot_rb_fwds: int,
    tot_rb_tokens: int,
    tot_rb_kv_read_tokens: int = 0,
    tot_rb_lm_scans: int,
    tot_refreshes: int,
    tot_bonus: int,
    tot_tree_write_bytes: int,
    tot_rb_clear_bytes: int,
    d_model: int,
    v_size: int,
    eff_cap: int,
    mtp_rank_r: int,
    mtp_feat_n: int,
    verify_backbone_bytes: int,
    verify_kv_read_bytes: int | None,
    verify_kv_write_per_tok_bytes: int,
    stochastic: bool,
    mtp_elem_bytes: int = 2,
    lm_elem_bytes: int = 2,
    emb_elem_bytes: int = 2,
    hidden_elem_bytes: int | None = None,
    mtp_casts_hidden: bool = False,
    lm_casts_hidden: bool = False,
    lm_has_bias: bool = False,
    traced_verify_backbone_bytes: int | None = None,
    traced_rollback_backbone_bytes: int | None = None,
    traced_verify_kv_read_bytes: int | None = None,
    traced_rollback_kv_read_bytes: int | None = None,
    traced_verify_lm_read_bytes: int | None = None,
    traced_verify_emb_read_bytes: int | None = None,
    traced_rollback_emb_read_bytes: int | None = None,
    traced_cast_bytes: int = 0,
) -> tuple[CycleLedgerV80, CycleLedgerV80]:
    """Accumulate exact runtime-dtype logical-operand byte totals across cycles, then conservative per-cycle ledger."""
    init_sup = tot_rows * ((lm_elem_bytes + 110) * v_size + 26 * eff_cap + 64) + tot_prompt_tokens * (
        40 + prompt_index_cast_bytes
    )
    if tot_cycles <= 0:
        return CycleLedgerV80(support_traffic=init_sup), CycleLedgerV80()

    per_prop_mtp = mtp_elem_bytes * (d_model * mtp_rank_r + mtp_rank_r * mtp_feat_n)
    tot_draft_mtp = tot_drafted * per_prop_mtp
    lm_bias_sub = (lm_elem_bytes * eff_cap) if lm_has_bias else 0
    lm_bias_full = (lm_elem_bytes * v_size) if lm_has_bias else 0
    tot_draft_out = tot_drafted * (lm_elem_bytes * eff_cap * d_model + lm_bias_sub)
    h_eb = lm_elem_bytes if hidden_elem_bytes is None else int(hidden_elem_bytes)
    act_eb = max(lm_elem_bytes, mtp_elem_bytes, h_eb)
    cast_per_prop = (
        ((mtp_feat_n + d_model) * (h_eb + mtp_elem_bytes) if mtp_casts_hidden else 0)
        + (eff_cap * d_model * (lm_elem_bytes + h_eb) if lm_casts_hidden else 0)
        + (eff_cap * (lm_elem_bytes + h_eb) if (lm_has_bias and lm_casts_hidden) else 0)
    )
    mtp_act_per_prop = (
        2 * act_eb * eff_cap * d_model
        + (2 * act_eb * eff_cap if lm_has_bias else 0)
        + 8 * eff_cap
        + (mtp_feat_n + 2 * mtp_rank_r) * mtp_elem_bytes
        + (5 * d_model + eff_cap) * act_eb
        + cast_per_prop
    )
    ver_act = d_model * (h_eb + lm_elem_bytes) + v_size * lm_elem_bytes + lm_bias_full + (
        d_model * (h_eb + lm_elem_bytes) if lm_casts_hidden else 0
    )
    tot_act = tot_drafted * mtp_act_per_prop + tot_verify_tokens * ver_act + traced_cast_bytes
    tot_ver_bb = (
        traced_verify_backbone_bytes if traced_verify_backbone_bytes is not None else tot_cycles * verify_backbone_bytes
    )
    tot_rb_bb = (
        traced_rollback_backbone_bytes
        if traced_rollback_backbone_bytes is not None
        else tot_rb_fwds * verify_backbone_bytes
    )
    tot_ver_in = max(
        tot_verify_tokens * (emb_elem_bytes * d_model),
        0 if traced_verify_emb_read_bytes is None else traced_verify_emb_read_bytes,
    )
    tot_rb_in = max(
        tot_rb_tokens * (emb_elem_bytes * d_model),
        0 if traced_rollback_emb_read_bytes is None else traced_rollback_emb_read_bytes,
    )
    tot_ver_out = max(
        tot_cycles * (lm_elem_bytes * v_size * d_model + lm_bias_full),
        0 if traced_verify_lm_read_bytes is None else traced_verify_lm_read_bytes,
    )
    if verify_kv_read_bytes is not None:
        tot_ver_kvr = tot_cycles * verify_kv_read_bytes
        tot_rb_kvr = tot_rb_fwds * verify_kv_read_bytes
    else:
        tot_ver_kvr = max(
            tot_kv_read_tokens * verify_kv_write_per_tok_bytes,
            0 if traced_verify_kv_read_bytes is None else traced_verify_kv_read_bytes,
        )
        tot_rb_kvr = max(
            tot_rb_kv_read_tokens * verify_kv_write_per_tok_bytes,
            0 if traced_rollback_kv_read_bytes is None else traced_rollback_kv_read_bytes,
        )
    tot_ver_kvw = (tot_verify_tokens + tot_kv_cat_extra_write_tokens) * verify_kv_write_per_tok_bytes
    tot_tree = tot_tree_write_bytes
    tot_rb = (
        tot_rb_bb
        + tot_rb_kvr
        + tot_rb_in
        + tot_rb_tokens * verify_kv_write_per_tok_bytes
        + tot_rb_lm_scans * (lm_elem_bytes * v_size * d_model + lm_bias_full)
        + tot_rb_clear_bytes
    )
    tot_sup = init_sup + tot_cycles * (17 * v_size + 25 * eff_cap) + tot_refreshes * (32 * v_size + 80)
    proj_per_prop = (lm_elem_bytes + 248) * eff_cap + 160
    if stochastic:
        tot_samp = (
            tot_cycles * 64
            + tot_drafted * (proj_per_prop + (lm_elem_bytes + 128) * v_size + 320)
            + tot_refreshes * (160 * v_size + 256)
            + tot_bonus * ((lm_elem_bytes + 96) * v_size + 64)
        )
    else:
        tot_samp = (
            tot_cycles * 48
            + tot_drafted * (proj_per_prop + lm_elem_bytes * v_size + 64)
            + tot_bonus * (lm_elem_bytes * v_size + 32)
        )

    executed = CycleLedgerV80(
        draft_backbone=0,
        draft_mtp=tot_draft_mtp,
        draft_input=0,
        draft_output=tot_draft_out,
        verify_backbone=tot_ver_bb,
        verify_input=tot_ver_in,
        verify_output=tot_ver_out,
        verify_kv_read=tot_ver_kvr,
        verify_kv_write=tot_ver_kvw,
        tree_maintenance=tot_tree,
        support_traffic=tot_sup,
        activation_traffic=tot_act,
        sampling_traffic=tot_samp,
        rollback_traffic=tot_rb,
    )

    def _ceil_div(num: int) -> int:
        return (num + tot_cycles - 1) // tot_cycles if num > 0 else 0

    per_cycle = CycleLedgerV80(
        draft_backbone=0,
        draft_mtp=_ceil_div(tot_draft_mtp),
        draft_input=0,
        draft_output=_ceil_div(tot_draft_out),
        verify_backbone=_ceil_div(tot_ver_bb),
        verify_input=_ceil_div(tot_ver_in),
        verify_output=_ceil_div(tot_ver_out),
        verify_kv_read=_ceil_div(tot_ver_kvr),
        verify_kv_write=_ceil_div(tot_ver_kvw),
        tree_maintenance=_ceil_div(tot_tree),
        support_traffic=_ceil_div(tot_sup),
        activation_traffic=_ceil_div(tot_act),
        sampling_traffic=_ceil_div(tot_samp),
        rollback_traffic=_ceil_div(tot_rb),
    )
    return executed, per_cycle
