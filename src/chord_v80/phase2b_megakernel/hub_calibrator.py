# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lean #69 Universal Hub Per-Model UCB-KKT Calibrator for Phase 2B <= 2-Launch Megakernel."""

from __future__ import annotations

import dataclasses
import hashlib
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.hub import DEFAULT_SPECS_PATH, load_lean_certified_specs
from chord_v80.phase2b_megakernel import megakernel_ops as _mops
from chord_v80.phase2b_megakernel.m67_m68_cert import (
    allocate_kkt_head_b_open_v80,
    classify_rope_three_bands_v80,
    compute_rope_frequencies_v80,
)
from chord_v80.phase2b_megakernel.observatory_probe import calibrate_kv_anchor_and_basis_v80

__all__ = [
    "CALIBRATION_POLICY_NAME_V80", "AttentionHubProfileV80", "M69CalibrationPolicyV80",
    "M69CalibrationReportV80", "M69IsoPayloadMaskV80", "M69ScheduleBandCheckV80",
    "M69UcbKktAllocationV80", "allocate_m69_ucb_kkt_v80", "calibrate_hub_heads_m69",
    "calibrate_kv_anchor_and_basis_v80", "extract_attention_hub_profile",
    "load_m69_calibration_policy_v80", "select_m69_iso_payload_key_mask_v80", "verify_schedule_band_69_v80",
]

CALIBRATION_POLICY_NAME_V80 = "lean_m69_ucb_kkt"
_EXPECTED_POLICY_LEDGER_69: tuple[int, ...] = (8, 2, 8, 2, 16, 8, 4, 0)


@dataclass(frozen=True)
class M69CalibrationPolicyV80:
    """Exact Lean `#69` `policyLedger69` constants loaded directly from `_lean_certified_specs.json`."""

    certified_family_count: int
    hoeffding_two_sided_factor: int
    hoeffding_mgf_denom: int
    hoeffding_exp_rate_and_regret_factor: int
    prec_hi_bits: int
    prec_mid_bits: int
    prec_lo_bits: int
    wide_cell_constant_slack_cap: int
    specs_path: str
    specs_sha256: str
    master_theorem: str

    def as_tuple(self) -> tuple[int, ...]:
        return (
            self.certified_family_count, self.hoeffding_two_sided_factor, self.hoeffding_mgf_denom,
            self.hoeffding_exp_rate_and_regret_factor, self.prec_hi_bits, self.prec_mid_bits,
            self.prec_lo_bits, self.wide_cell_constant_slack_cap,
        )


def load_m69_calibration_policy_v80(specs_path: str | Path | None = None) -> M69CalibrationPolicyV80:
    """Load and assert sealed Lean `#69` `policyLedger69 = (8, 2, 8, 2, 16, 8, 4, 0)` (zero magic numbers)."""
    path = Path(specs_path) if specs_path is not None else Path(DEFAULT_SPECS_PATH)
    specs = load_lean_certified_specs(path)
    ledgers = specs.get("attention_accuracy_scaling_law_ledgers")
    if not isinstance(ledgers, Mapping) or not isinstance(ledgers.get("universal_hub_calibration_m69_spec"), Mapping):
        raise ValueError(f"Missing universal_hub_calibration_m69_spec in {path}")
    raw = ledgers["universal_hub_calibration_m69_spec"]
    if raw.get("all_m69_core_theorems_verified") is not True:
        raise ValueError("Lean #69 spec is not marked all_m69_core_theorems_verified=true")
    policy = M69CalibrationPolicyV80(
        certified_family_count=int(raw["certified_family_count"]),
        hoeffding_two_sided_factor=int(raw["hoeffding_two_sided_factor"]),
        hoeffding_mgf_denom=int(raw["hoeffding_mgf_denom"]),
        hoeffding_exp_rate_and_regret_factor=int(raw["hoeffding_exp_rate_and_regret_factor"]),
        prec_hi_bits=int(raw["prec_hi_bits"]),
        prec_mid_bits=int(raw["prec_mid_bits"]),
        prec_lo_bits=int(raw["prec_lo_bits"]),
        wide_cell_constant_slack_cap=int(raw["wide_cell_constant_slack_cap"]),
        specs_path=str(path),
        specs_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        master_theorem=str(raw["master_theorem"]),
    )
    if policy.as_tuple() != _EXPECTED_POLICY_LEDGER_69:
        raise ValueError(
            f"Lean #69 policyLedger69 mismatch: got {policy.as_tuple()}, expected {_EXPECTED_POLICY_LEDGER_69}"
        )
    return policy


@dataclass(frozen=True)
class AttentionHubProfileV80:
    """Model-agnostic Python mirror of Lean `#68/#69` `AttentionHubProfile H` + `HeadIdx H P` (strict Rule 7)."""

    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_pairs: int
    q_proj_dim: int
    hidden_size: int
    vocab_size: int
    max_position_embeddings: int
    rope_theta: float
    partial_rotary_factor: float
    rope_scaling_factor: float

    @property
    def total_heads(self) -> int:
        return self.num_hidden_layers * self.num_attention_heads

    @property
    def total_kv_heads(self) -> int:
        return self.num_hidden_layers * self.num_key_value_heads

    @property
    def gqa_group_size(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    def rope_frequencies(self, *, device: torch.device | str = "cpu") -> Tensor:
        return compute_rope_frequencies_v80(
            self.head_dim, rope_theta=self.rope_theta, partial_rotary_factor=self.partial_rotary_factor,
            rope_scaling_factor=self.rope_scaling_factor, device=device, dtype=torch.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            **dataclasses.asdict(self),
            "total_heads": self.total_heads,
            "total_kv_heads": self.total_kv_heads,
            "gqa_group_size": self.gqa_group_size,
        }


def extract_attention_hub_profile(config: Any) -> AttentionHubProfileV80:
    """Dynamically extract `#68/#69` `AttentionHubProfile` from any HF config (ZERO model-name conditionals)."""
    n_layers, n_q = int(getattr(config, "num_hidden_layers", 0)), int(getattr(config, "num_attention_heads", 0))
    n_kv = int(getattr(config, "num_key_value_heads", n_q))
    hidden, vocab = int(getattr(config, "hidden_size", 0)), int(getattr(config, "vocab_size", 0))
    raw_hd = getattr(config, "head_dim", None)
    head_dim = int(raw_hd) if raw_hd is not None else (hidden // n_q if n_q > 0 else 0)
    max_pos = int(getattr(config, "max_position_embeddings", 0))
    if n_layers <= 0 or n_q <= 0 or n_kv <= 0 or head_dim <= 0 or (head_dim % 2) != 0:
        raise ValueError(
            f"Invalid AttentionHubProfile geometry: L={n_layers}, H_q={n_q}, H_kv={n_kv}, head_dim={head_dim}"
        )
    if (n_q % n_kv) != 0:
        raise ValueError(f"GQA divisibility violated: n_kv={n_kv} does not divide n_q={n_q}")
    if vocab <= 0:
        raise ValueError(f"AttentionHubProfile requires vocab_size > 0, got {vocab}")
    partial = float(getattr(config, "partial_rotary_factor", 1.0))
    if not math.isfinite(partial) or not (0.0 <= partial <= 1.0):
        raise ValueError(f"partial_rotary_factor must be in [0, 1], got {partial}")
    rot_pairs = max(0, min(head_dim // 2, int(round((head_dim // 2) * partial))))
    rp_map = raw if isinstance((raw := getattr(config, "rope_parameters", None)), Mapping) else {}
    rs_map = raw if isinstance((raw := getattr(config, "rope_scaling", None)), Mapping) else {}
    raw_theta = rp_map.get("rope_theta", getattr(config, "rope_theta", None))
    rope_theta = float(raw_theta) if raw_theta is not None else 10_000.0
    sc_map = rp_map if ("factor" in rp_map) else rs_map
    raw_sfac = sc_map.get("factor", 1.0)
    rope_sfac = float(raw_sfac) if raw_sfac is not None else 1.0
    if not math.isfinite(rope_theta) or rope_theta <= 1.0:
        raise ValueError(f"rope_theta must be finite and > 1, got {rope_theta}")
    if not math.isfinite(rope_sfac) or rope_sfac <= 0.0:
        raise ValueError(f"rope_scaling_factor must be finite and > 0, got {rope_sfac}")
    return AttentionHubProfileV80(
        num_hidden_layers=n_layers, num_attention_heads=n_q, num_key_value_heads=n_kv, head_dim=head_dim,
        rotary_pairs=rot_pairs, q_proj_dim=n_q * head_dim, hidden_size=(hidden if hidden > 0 else n_q * head_dim),
        vocab_size=vocab, max_position_embeddings=max_pos, rope_theta=rope_theta,
        partial_rotary_factor=partial, rope_scaling_factor=rope_sfac,
    )


@dataclass(frozen=True)
class M69ScheduleBandCheckV80:
    """Exact `#69` `ScheduleBand69` per-head & summed slow-band slot conservation witness."""

    half_span: float
    slow_plane_count: int
    total_planes: int
    has_mixed_slow_band: bool
    sum_mid: int
    sum_low: int
    sum_rest: int
    total_budget: int
    expected_low_slots: int
    conservation_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def verify_schedule_band_69_v80(
    profile: AttentionHubProfileV80,
    budgets_flat: Sequence[int],
    *,
    half_span: float = 512.0,
    slow_cut: float = math.pi / 3.0,
) -> M69ScheduleBandCheckV80:
    """Verify Lean `#69` `scheduleBand69`: `mid_i + low_i + rest_i == z_i` and exact summed slot conservation."""
    if len(budgets_flat) != profile.total_heads:
        raise ValueError(f"Expected {profile.total_heads} head budgets, got {len(budgets_flat)}")
    omega = profile.rope_frequencies(device="cpu")
    bands = classify_rope_three_bands_v80(omega, float(half_span), slow_cut=float(slow_cut))
    m_planes = int(omega.numel())
    slow_cnt = int((bands == 0).sum().item())
    all_zero_omega = bool((omega.abs() == 0.0).all().item())
    has_mixed_slow = (not all_zero_omega) and (0 < slow_cnt < m_planes)
    sum_mid = sum_low = sum_rest = tot = ge2_cnt = 0
    ok = True
    for z_raw in budgets_flat:
        z = int(z_raw)
        if z < 0:
            raise ValueError(f"Negative head budget forbidden: {z}")
        mid = (z + 1) // 2
        low = 1 if (has_mixed_slow and z >= 2) else 0
        rest = z - mid - low
        ok = ok and (low <= (z - mid)) and (rest >= 0) and ((mid + low + rest) == z)
        sum_mid += mid
        sum_low += low
        sum_rest += rest
        tot += z
        ge2_cnt += int(z >= 2)
    expected_low = ge2_cnt if has_mixed_slow else 0
    conservation_ok = ok and (sum_mid + sum_low + sum_rest == tot) and (sum_low == expected_low)
    return M69ScheduleBandCheckV80(
        half_span=float(half_span), slow_plane_count=slow_cnt, total_planes=m_planes,
        has_mixed_slow_band=has_mixed_slow, sum_mid=sum_mid, sum_low=sum_low, sum_rest=sum_rest,
        total_budget=tot, expected_low_slots=expected_low, conservation_ok=conservation_ok,
    )


@dataclass(frozen=True)
class M69UcbKktAllocationV80:
    """Certified `#69` Hoeffding multi-head UCB-KKT integer budget allocation over `HeadIdx H P`."""

    budgets_2d: tuple[tuple[int, ...], ...]
    s_hat_2d: tuple[tuple[float, ...], ...]
    s_ucb_2d: tuple[tuple[float, ...], ...]
    n_cal: int
    delta: float
    r_ucb: float
    b_min: int
    b_max: int
    target_mean_b_open: int
    total_budget: int
    exponent_p: float
    ucb_regret_at_z: float
    ucb_regret_uniform_bound: float
    ucb_regret_box_bound: float
    schedule_band_check: M69ScheduleBandCheckV80


def allocate_m69_ucb_kkt_v80(
    profile: AttentionHubProfileV80,
    s_hat: Sequence[float] | Sequence[Sequence[float]] | Tensor,
    *,
    n_cal: int,
    delta: float = 0.05,
    target_mean_b_open: int = 32,
    b_min: int = 4,
    b_max: int = 96,
    exponent_p: float = 1.0,
    sens_range: float = 1.0,
    band_half_span: float = 512.0,
    policy: M69CalibrationPolicyV80 | None = None,
    var_hat: Sequence[float] | Sequence[Sequence[float]] | Tensor | None = None,
) -> M69UcbKktAllocationV80:
    """Exact `#69/#71` multi-head UCB-KKT allocator (Hoeffding + opt-in `#71` Empirical-Bernstein)."""
    pol = load_m69_calibration_policy_v80() if policy is None else policy
    if int(n_cal) < 1:
        raise ValueError(f"n_cal must be >= 1, got {n_cal}")
    if not math.isfinite(delta) or not (0.0 < float(delta) < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if not math.isfinite(sens_range) or float(sens_range) <= 0.0:
        raise ValueError(f"sens_range must be > 0, got {sens_range}")
    def _flatten_vals(src: Sequence[float] | Sequence[Sequence[float]] | Tensor) -> list[float]:
        if isinstance(src, Tensor):
            return [float(x) for x in src.detach().to("cpu").reshape(-1).tolist()]
        if len(src) > 0 and isinstance(src[0], Sequence) and not isinstance(src[0], (str, bytes)):
            return [float(x) for row in src for x in row]  # type: ignore[union-attr]
        return [float(x) for x in src]  # type: ignore[arg-type]

    flat_hat = _flatten_vals(s_hat)
    n_heads = profile.total_heads
    if len(flat_hat) != n_heads:
        raise ValueError(f"Expected {n_heads} sensitivities for profile (L*H), got {len(flat_hat)}")
    clean_hat = [min(float(sens_range), max(0.0, v)) if math.isfinite(v) else 0.0 for v in flat_hat]

    two_sided, exp_rate = float(pol.hoeffding_two_sided_factor), float(pol.hoeffding_exp_rate_and_regret_factor)
    log_t = math.log(two_sided * float(n_heads) / float(delta))
    r_ucb = float(sens_range) * math.sqrt(log_t / (exp_rate * float(n_cal)))
    if var_hat is not None:
        flat_var = _flatten_vals(var_hat)
        if len(flat_var) != n_heads:
            raise ValueError(f"Expected {n_heads} variances for profile (L*H), got {len(flat_var)}")
        lin_eb = (2.0 * float(sens_range) * log_t) / (3.0 * float(n_cal))
        flat_ucb = [
            clean_hat[i] + min(r_ucb, math.sqrt(2.0 * max(0.0, flat_var[i]) * log_t / float(n_cal)) + lin_eb)
            for i in range(n_heads)
        ]
    else:
        flat_ucb = [v + r_ucb for v in clean_hat]

    alloc_flat = allocate_kkt_head_b_open_v80(
        flat_ucb, target_mean_b_open=int(target_mean_b_open), b_min=int(b_min),
        b_max=int(b_max), exponent_p=float(exponent_p),
    )
    expected_total = max(n_heads * int(b_min), min(n_heads * int(b_max), n_heads * int(target_mean_b_open)))
    total_budget = sum(alloc_flat)
    band_chk = verify_schedule_band_69_v80(profile, alloc_flat, half_span=float(band_half_span))
    if total_budget != expected_total or not band_chk.conservation_ok:
        raise RuntimeError(f"Lean #69 conservation violated: total={total_budget}!={expected_total}, band={band_chk}")

    p_exp = float(exponent_p)
    sum_g_z = sum(float(b) ** (-p_exp) for b in alloc_flat)
    mean_b = float(total_budget) / float(n_heads)
    reg_fac = float(pol.hoeffding_exp_rate_and_regret_factor)
    hq, n_l = profile.num_attention_heads, profile.num_hidden_layers
    return M69UcbKktAllocationV80(
        budgets_2d=tuple(tuple(alloc_flat[i * hq : (i + 1) * hq]) for i in range(n_l)),
        s_hat_2d=tuple(tuple(clean_hat[i * hq : (i + 1) * hq]) for i in range(n_l)),
        s_ucb_2d=tuple(tuple(flat_ucb[i * hq : (i + 1) * hq]) for i in range(n_l)),
        n_cal=int(n_cal), delta=float(delta), r_ucb=r_ucb, b_min=int(b_min), b_max=int(b_max),
        target_mean_b_open=int(target_mean_b_open), total_budget=total_budget, exponent_p=p_exp,
        ucb_regret_at_z=(reg_fac * r_ucb * sum_g_z),
        ucb_regret_uniform_bound=(reg_fac * r_ucb * float(n_heads) * (mean_b ** (-p_exp))),
        ucb_regret_box_bound=(reg_fac * r_ucb * float(n_heads) * (float(b_min) ** (-p_exp))),
        schedule_band_check=band_chk,
    )


@dataclass(frozen=True)
class M69IsoPayloadMaskV80:
    """Certified `#68/#69` selective top-`k` `16+4+4` iso-payload key precision mask (`calibratedQuantTailTV69`)."""

    hi_mask_2d: tuple[tuple[bool, ...], ...]
    bits_2d: tuple[tuple[int, ...], ...]
    kv_hi_mask_2d: tuple[tuple[bool, ...], ...]
    k_hi: int
    n_heads: int
    total_bits: int
    uniform_mid_bits: int
    iso_payload_ok: bool
    topk_regret_upper_bound: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "k_hi": self.k_hi, "n_heads": self.n_heads, "total_bits": self.total_bits,
            "uniform_mid_bits": self.uniform_mid_bits, "iso_payload_ok": self.iso_payload_ok,
            "topk_regret_upper_bound": self.topk_regret_upper_bound,
            "kv_hi_head_count": sum(int(flag) for row in self.kv_hi_mask_2d for flag in row),
            "kv_total_heads": sum(len(row) for row in self.kv_hi_mask_2d),
        }


def select_m69_iso_payload_key_mask_v80(
    profile: AttentionHubProfileV80,
    s_ucb_2d: Sequence[Sequence[float]],
    *,
    r_ucb: float,
    policy: M69CalibrationPolicyV80 | None = None,
) -> M69IsoPayloadMaskV80:
    """Select top-`k` BF16 (`16`-bit) heads with remainder INT4 (`4`-bit) at strict iso-payload `<= 8`-bit/head."""
    pol = load_m69_calibration_policy_v80() if policy is None else policy
    if float(r_ucb) < 0.0 or not math.isfinite(float(r_ucb)):
        raise ValueError(f"r_ucb must be finite and >= 0, got {r_ucb}")
    flat_scores = [float(x) for row in s_ucb_2d for x in row]
    n_heads = profile.total_heads
    if len(flat_scores) != n_heads:
        raise ValueError(f"Expected {n_heads} head scores, got {len(flat_scores)}")
    k_hi = (n_heads * (pol.prec_mid_bits - pol.prec_lo_bits)) // (pol.prec_hi_bits - pol.prec_lo_bits)
    hi_set = set(sorted(range(n_heads), key=lambda idx: (-flat_scores[idx], idx))[:k_hi])
    hq, n_l = profile.num_attention_heads, profile.num_hidden_layers
    hi_mask_2d = tuple(tuple((i * hq + j) in hi_set for j in range(hq)) for i in range(n_l))
    bits_2d = tuple(
        tuple(pol.prec_hi_bits if hi_mask_2d[i][j] else pol.prec_lo_bits for j in range(hq)) for i in range(n_l)
    )
    total_bits = k_hi * pol.prec_hi_bits + (n_heads - k_hi) * pol.prec_lo_bits
    uniform_mid_bits = n_heads * pol.prec_mid_bits
    g_rep, n_kv_tot = profile.gqa_group_size, profile.total_kv_heads
    kv_scores = [
        max(flat_scores[li * hq + kvi * g_rep + g] for g in range(g_rep))
        for li in range(n_l) for kvi in range(profile.num_key_value_heads)
    ]
    k_kv_hi = (n_kv_tot * (pol.prec_mid_bits - pol.prec_lo_bits)) // (pol.prec_hi_bits - pol.prec_lo_bits)
    kv_hi_set = set(sorted(range(n_kv_tot), key=lambda idx: (-kv_scores[idx], idx))[:k_kv_hi])
    kv_hi_mask_2d = tuple(
        tuple((li * profile.num_key_value_heads + kvi) in kv_hi_set for kvi in range(profile.num_key_value_heads))
        for li in range(n_l)
    )
    return M69IsoPayloadMaskV80(
        hi_mask_2d=hi_mask_2d, bits_2d=bits_2d, kv_hi_mask_2d=kv_hi_mask_2d, k_hi=k_hi, n_heads=n_heads,
        total_bits=total_bits, uniform_mid_bits=uniform_mid_bits, iso_payload_ok=(total_bits <= uniform_mid_bits),
        topk_regret_upper_bound=(float(pol.hoeffding_exp_rate_and_regret_factor) * float(k_hi) * float(r_ucb)),
    )


def _build_calibration_probes_v80(
    tokenizer: Any, *, n_cal: int, cal_context_len: int, seed: int
) -> list[tuple[list[int], tuple[tuple[int, int], ...]]]:
    """Build deterministic short/medium multi-needle probes (100% self-contained, zero external datasets)."""
    filler_ids = list(
        tokenizer.encode(
            " The archival telemetry ledger records quarterly thermal, hydraulic, and acoustic baseline measurements.",
            add_special_tokens=False,
        )
    ) or [10, 11, 12, 13, 14, 15, 16, 17]
    probes: list[tuple[list[int], tuple[tuple[int, int], ...]]] = []
    t_goal, m_fill = max(96, int(cal_context_len)), len(filler_ids)
    for i in range(int(n_cal)):
        code_a = 100_000 + ((seed * 37 + i * 7_919) % 899_999)
        code_b = 100_000 + ((seed * 53 + i * 10_472 + 137) % 899_999)
        tag = f"KEY_{i:02d}"
        n_a = list(tokenizer.encode(f" Record {tag}_A passkey is {code_a}.", add_special_tokens=False))
        n_b = list(tokenizer.encode(f" Record {tag}_B passkey is {code_b}.", add_special_tokens=False))
        q_tail = list(
            tokenizer.encode(f"\nQuestion: Repeat {tag}_A and {tag}_B passkeys.\nAnswer:", add_special_tokens=False)
        )
        prefix = list(tokenizer.encode("Archive log:", add_special_tokens=True))
        pad_tot = max(16, t_goal - (len(prefix) + len(n_a) + len(n_b) + len(q_tail)))
        d_a = 0.12 + 0.30 * (float((i * 5) % max(1, int(n_cal))) / float(max(1, int(n_cal))))
        d_b = 0.50 + 0.32 * (float((i * 7 + 3) % max(1, int(n_cal))) / float(max(1, int(n_cal))))
        p1 = max(4, min(pad_tot - 8, int(round(pad_tot * d_a))))
        p2 = max(4, min(pad_tot - p1 - 4, int(round(pad_tot * (d_b - d_a)))))
        p3 = max(0, pad_tot - p1 - p2)
        s1 = [filler_ids[(i * 13 + k) % m_fill] for k in range(p1)]
        s2 = [filler_ids[(i * 29 + p1 + k) % m_fill] for k in range(p2)]
        s3 = [filler_ids[(i * 41 + p1 + p2 + k) % m_fill] for k in range(p3)]
        pos_a = len(prefix) + len(s1)
        pos_b = pos_a + len(n_a) + len(s2)
        spans = ((pos_a, pos_a + len(n_a)), (pos_b, pos_b + len(n_b)))
        probes.append((prefix + s1 + n_a + s2 + n_b + s3 + q_tail, spans))
    return probes


@torch.no_grad()
def _compute_layer_needle_mass_gpu_v80(q_sc: Tensor, k_h: Tensor, needle_mask: Tensor, g_rep: int) -> Tensor:
    """Pure-GPU exact softmax needle-mass sensitivity in `[0, 1]` (0 CPU math, 0 FakeCUDA traps)."""
    k_rep = k_h if g_rep == 1 else k_h.repeat_interleave(g_rep, dim=0)
    probs = torch.softmax(torch.einsum("hd,htd->ht", q_sc.to(torch.float32), k_rep.to(torch.float32)), dim=-1)
    return (probs * needle_mask.to(dtype=torch.float32).unsqueeze(0)).sum(dim=-1).clamp(0.0, 1.0)


@torch.no_grad()
def _measure_probe_head_sensitivities_v80(
    runner: Any,
    input_ids: Tensor,
    needle_token_spans: Sequence[tuple[int, int]],
    *,
    prefill_chunk_size: int | None = None,
) -> Tensor:
    """Measure `[L, H_q]` bounded `[0, 1]` needle attention mass on GPU with zero gradients."""
    ids = input_ids.to(device=runner.device, dtype=torch.int64)
    t_len = int(ids.size(1))
    if t_len < 2:
        raise ValueError(f"Calibration probe requires T >= 2, got {t_len}")
    cfg = runner.config
    ex_cfg = dataclasses.replace(cfg, t_cross=cfg.max_seq_len + 1, force_sparse=False, use_cuda_graph=False)
    runner.reset()
    try:
        runner.config = ex_cfg
        _ = runner.prefill(ids[:, :-1], chunk_size=prefill_chunk_size)
    finally:
        runner.config = cfg
    needle_mask = torch.zeros((t_len,), device=runner.device, dtype=torch.bool)
    for lo, hi in needle_token_spans:
        needle_mask[max(0, int(lo)) : min(t_len, int(hi))] = True
    x_cur = runner.embed_tokens(ids[:, -1:])
    cos_h, sin_h = runner.compute_rope_half(
        x_cur, torch.full((1, 1), t_len - 1, device=runner.device, dtype=torch.int64)
    )
    sens = torch.empty((runner.n_layers, runner.num_q_heads), device=runner.device, dtype=torch.float32)
    for li, (lay, st) in enumerate(zip(runner.layer_weights, runner.states, strict=True)):
        x_in = x_cur
        x_cur = _mops.run_phase2b_layer_v80(x_in, lay, st, cos_h, sin_h, ex_cfg)
        xn = _mops._rmsnorm_f32_v80(x_in, lay.rms_attn_w, ex_cfg.rms_eps)
        q_raw = torch.nn.functional.linear(xn, lay.w_qkv, lay.b_qkv)[:, :, : lay.q_dim]
        q_rot = _mops._apply_rope_half_v80(
            q_raw.reshape(1, 1, lay.num_q_heads, lay.head_dim).transpose(1, 2), cos_h, sin_h
        )
        q_sc = (q_rot.float() * (1.0 / math.sqrt(float(lay.head_dim))))[0, :, 0, :]
        k_full, _ = st.read_kv_slice(0, t_len, dtype=torch.float32)
        sens[li] = _compute_layer_needle_mass_gpu_v80(q_sc, k_full[0], needle_mask, lay.num_q_heads // lay.num_kv_heads)
    return sens


@dataclass(frozen=True)
class M69CalibrationReportV80:
    """Complete `#69/#71` Universal Hub calibration artifact with provenance & certified regret bounds."""

    policy: M69CalibrationPolicyV80
    profile: AttentionHubProfileV80
    allocation: M69UcbKktAllocationV80
    iso_payload_mask: M69IsoPayloadMaskV80
    cal_context_len: int
    seed: int
    elapsed_sec: float
    anchor_basis_summary: dict[str, Any] | None = None

    def to_provenance_dict(self) -> dict[str, Any]:
        flat_b = [b for row in self.allocation.budgets_2d for b in row]
        mean_b = float(sum(flat_b)) / float(max(1, len(flat_b)))
        var_b = sum((float(b) - mean_b) ** 2 for b in flat_b) / float(max(1, len(flat_b)))
        ranked = sorted(
            (
                (self.allocation.s_hat_2d[li][hi], self.allocation.budgets_2d[li][hi], li, hi)
                for li in range(self.profile.num_hidden_layers)
                for hi in range(self.profile.num_attention_heads)
            ),
            reverse=True,
        )[:12]
        out: dict[str, Any] = {
            "calibration_policy": CALIBRATION_POLICY_NAME_V80, "lean_master_theorem": self.policy.master_theorem,
            "lean_specs_path": self.policy.specs_path, "lean_specs_sha256": self.policy.specs_sha256,
            "policy_ledger_69": list(self.policy.as_tuple()), "hub_profile": self.profile.to_dict(),
            "n_cal": self.allocation.n_cal, "cal_context_len": self.cal_context_len, "delta": self.allocation.delta,
            "r_ucb": self.allocation.r_ucb, "b_min": self.allocation.b_min, "b_max": self.allocation.b_max,
            "target_mean_b_open": self.allocation.target_mean_b_open, "total_budget": self.allocation.total_budget,
            "exponent_p": self.allocation.exponent_p, "ucb_regret_at_z": self.allocation.ucb_regret_at_z,
            "ucb_regret_uniform_bound": self.allocation.ucb_regret_uniform_bound,
            "ucb_regret_box_bound": self.allocation.ucb_regret_box_bound,
            "schedule_band_69": self.allocation.schedule_band_check.to_dict(),
            "iso_payload_key_mask": self.iso_payload_mask.to_dict(),
            "head_b_open_summary": {
                "min": min(flat_b), "max": max(flat_b), "mean": mean_b, "std": math.sqrt(var_b),
                "top_heads": [
                    {"layer": li, "head": hi, "s_hat": float(sh), "b_open": int(bo)} for sh, bo, li, hi in ranked
                ],
            },
            "seed": self.seed, "elapsed_sec": self.elapsed_sec,
        }
        if self.anchor_basis_summary is not None:
            out["m71_anchor_basis"] = self.anchor_basis_summary
        return out


@torch.no_grad()
def calibrate_hub_heads_m69(
    runner: Any,
    tokenizer: Any,
    *,
    n_cal: int = 16,
    cal_context_len: int = 1024,
    delta: float = 0.05,
    b_min: int = 4,
    b_max: int = 96,
    exponent_p: float = 1.0,
    seed: int = 20260919,
    apply_to_runner: bool = True,
    prefill_chunk_size: int | None = None,
    policy: M69CalibrationPolicyV80 | None = None,
    calibrate_anchor_basis: bool = True,
    anchor_cal_tokens: int = 512,
) -> M69CalibrationReportV80:
    """Fast zero-backprop `#69/#71` Universal Hub calibration (`k_kv_anchor + W_k` + Empirical-Bernstein UCB-KKT)."""
    t0 = time.perf_counter()
    pol = load_m69_calibration_policy_v80() if policy is None else policy
    profile = extract_attention_hub_profile(runner.model.config)
    anc_sum: dict[str, Any] | None = None
    if calibrate_anchor_basis:
        anc_res = calibrate_kv_anchor_and_basis_v80(
            runner, tokenizer, cal_tokens=int(anchor_cal_tokens), apply_to_runner=apply_to_runner
        )
        anc_sum = {
            k: anc_res[k] for k in ("cal_tokens", "key_rank_r", "mean_anchor_norm", "mean_v_anchor_norm", "elapsed_sec")
        }
    eff_ctx = min(int(cal_context_len), max(96, int(runner.config.max_seq_len) - 16))
    probes = _build_calibration_probes_v80(tokenizer, n_cal=int(n_cal), cal_context_len=eff_ctx, seed=int(seed))
    accum = torch.zeros((runner.n_layers, runner.num_q_heads), device=runner.device, dtype=torch.float32)
    accum_sq = torch.zeros_like(accum)
    for token_ids, spans in probes:
        ids_t = torch.tensor([token_ids], device=runner.device, dtype=torch.int64)
        s_i = _measure_probe_head_sensitivities_v80(runner, ids_t, spans, prefill_chunk_size=prefill_chunk_size)
        accum, accum_sq = accum + s_i, accum_sq + (s_i * s_i)
    n_p = float(len(probes))
    s_hat_gpu = (accum / n_p).clamp(0.0, 1.0)
    var_hat_gpu = ((accum_sq - (accum * accum) / n_p) / float(max(1, len(probes) - 1))).clamp_min(0.0)
    alloc = allocate_m69_ucb_kkt_v80(
        profile, s_hat_gpu, n_cal=len(probes), delta=float(delta), target_mean_b_open=int(runner.config.b_open),
        b_min=int(b_min), b_max=int(b_max), exponent_p=float(exponent_p),
        band_half_span=0.5 * float(max(1, eff_ctx - 1)), policy=pol, var_hat=var_hat_gpu,
    )
    iso_mask = select_m69_iso_payload_key_mask_v80(profile, alloc.s_ucb_2d, r_ucb=alloc.r_ucb, policy=pol)
    if apply_to_runner:
        runner.set_all_head_b_open([list(row) for row in alloc.budgets_2d])
    runner.reset()
    return M69CalibrationReportV80(
        policy=pol, profile=profile, allocation=alloc, iso_payload_mask=iso_mask,
        cal_context_len=eff_ctx, seed=int(seed), elapsed_sec=float(time.perf_counter() - t0),
        anchor_basis_summary=anc_sum,
    )
