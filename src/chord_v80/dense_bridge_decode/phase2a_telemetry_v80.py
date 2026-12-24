# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Module #61 Per-Head Optimal Budget Allocation, Zero-Sync Shootout Telemetry & Stochastic Parity Helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_bridge.adaptive_frontier import AdaptiveFrontierV80
from chord_v80.dense_bridge.minimax_math import minimax_alpha_and_gap_v80
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "BUDGET_POLICY_OPTIMAL_V80",
    "BUDGET_POLICY_UNIFORM_V80",
    "FrontierTelemetryV80",
    "compute_optimal_head_budgets_v80",
    "dual_priority_select_per_head_v80",
    "evaluate_stochastic_parity_v80",
    "validate_budget_policy_v80",
]

BUDGET_POLICY_OPTIMAL_V80: str = "lean_m61_sensitivity_optimal"
BUDGET_POLICY_UNIFORM_V80: str = "uniform_uncalibrated_fallback"
_VALID_BUDGET_POLICIES: tuple[str, str] = (BUDGET_POLICY_OPTIMAL_V80, BUDGET_POLICY_UNIFORM_V80)
_I32_MAX: int = (1 << 31) - 1


def _require_int_v80(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int (not {type(val).__name__}), got {val!r}")
    return val


def validate_budget_policy_v80(
    budget_policy: str,
    head_budgets: Tensor | None,
    *,
    num_layers: int | None = None,
    num_heads: int | None = None,
    max_open_cap: int | None = None,
    require_calibrated: bool = False,
) -> None:
    """Enforce Rule 6 budget policy & ``int32[L, H]`` head budget schedule invariants (rejects wrap/negative)."""
    if budget_policy not in _VALID_BUDGET_POLICIES:
        raise ValueError(f"Unknown budget_policy={budget_policy!r}; expected one of {_VALID_BUDGET_POLICIES}")
    if require_calibrated and budget_policy != BUDGET_POLICY_OPTIMAL_V80:
        raise ValueError(
            f"Locked long-context/production certification requires budget_policy={BUDGET_POLICY_OPTIMAL_V80!r}, "
            f"got {budget_policy!r}"
        )
    if budget_policy == BUDGET_POLICY_OPTIMAL_V80 and head_budgets is None:
        raise ValueError(f"budget_policy={BUDGET_POLICY_OPTIMAL_V80!r} requires an explicit int32[L, H] head_budgets")
    cap_i = _require_int_v80(max_open_cap, "max_open_cap") if max_open_cap is not None else None
    if cap_i is not None and (cap_i < 0 or cap_i > _I32_MAX):
        raise ValueError(f"max_open_cap must be in [0, {_I32_MAX}], got {max_open_cap}")
    nl_i = _require_int_v80(num_layers, "num_layers") if num_layers is not None else None
    nh_i = _require_int_v80(num_heads, "num_heads") if num_heads is not None else None
    if head_budgets is not None:
        if head_budgets.dtype not in (torch.int32, torch.int64) or head_budgets.ndim not in (1, 2):
            raise ValueError(f"head_budgets must be 1D/2D int32/int64, got {head_budgets.dtype}")
        if nl_i is not None and head_budgets.ndim == 2 and int(head_budgets.size(0)) != nl_i:
            raise ValueError(f"head_budgets layers {int(head_budgets.size(0))} != {nl_i}")
        if nh_i is not None and int(head_budgets.size(-1)) != nh_i:
            raise ValueError(f"head_budgets heads {int(head_budgets.size(-1))} != {nh_i}")
        if not _is_fake_mode_active() and head_budgets.numel() > 0:
            hb64 = head_budgets.to(torch.int64)
            hi_lim = _I32_MAX if cap_i is None else min(_I32_MAX, cap_i)
            if bool(((hb64 < 0) | (hb64 > hi_lim)).any().item()):
                raise ValueError(f"head_budgets entries must lie in [0, {hi_lim}] (no negative or int32 overflow)")


_LN2_HI: float = 0.6931471805599453
_LN2_LO: float = 2.3190468138462996e-17
_SPLIT_F64: float = 134217729.0  # 2^27 + 1 (Veltkamp exact FP64 split)


def _two_sum_f64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _two_prod_f64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    p = a * b
    ca = _SPLIT_F64 * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _SPLIT_F64 * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _dd_add_f64(ah: Tensor, al: Tensor, bh: Tensor, bl: Tensor) -> tuple[Tensor, Tensor]:
    sh, se = _two_sum_f64(ah, bh)
    th, te = _two_sum_f64(al, bl)
    c = se + th
    vh, vl = _two_sum_f64(sh, c)
    return _two_sum_f64(vh, vl + te)


def _dd_log_sens_f64(s_pos: Tensor) -> tuple[Tensor, Tensor]:
    """106-bit strictly monotonic log(s) via exact frexp (distinguishes adjacent FP64 even at s=1e300, P1-1!)."""
    m_s, e_s = torch.frexp(s_pos)
    ef = e_s.to(torch.float64)
    eh, el = _two_prod_f64(ef, torch.full_like(ef, _LN2_HI))
    el = el + ef * _LN2_LO
    lm = torch.log1p(m_s - 1.0)
    return _dd_add_f64(eh, el, lm, torch.zeros_like(lm))


def _dd_log_marginal_gain_f64(
    ls_hi: Tensor, ls_lo: Tensor, b_int: Tensor, p: float, log_p: float
) -> tuple[Tensor, Tensor]:
    """Double-Double log marginal reduction ``log(s * (b^-p - (b+1)^-p))`` preserving adjacent-FP64 ordering (P1-1!)."""
    bf = b_int.to(torch.float64)
    l1p = torch.log1p(1.0 / bf)
    y = p * l1p
    small = y < 1.0e-4
    y_sm = torch.where(small, y, torch.zeros_like(y))
    y_lg = torch.where(small, torch.ones_like(y), y)
    # Small y: log(-expm1(-y)) = log(p) + log(log1p(1/b)) + log1p(-y/2 + y^2/6 - y^3/24).
    log_fac_sm = log_p + torch.log(l1p) + torch.log1p(-0.5 * y_sm + (y_sm * y_sm) / 6.0 - (y_sm * y_sm * y_sm) / 24.0)
    log_fac_lg = torch.log(-torch.expm1(-y_lg))
    lf_hi, lf_lo = _two_sum_f64(-p * torch.log(bf), torch.where(small, log_fac_sm, log_fac_lg))
    return _dd_add_f64(ls_hi, ls_lo, lf_hi, lf_lo)


@torch.no_grad()
def compute_optimal_head_budgets_v80(
    sensitivities: Tensor,
    total_budget: int,
    *,
    exponent_p: float = 2.0,
    min_open: int = 0,
    max_open: int = 16,
    validate_values: bool = True,
) -> Tensor:
    """Globally discretely optimal integer allocator for ``min sum_i s_i / B_i^p`` (Lean Module #61).

    Solves the separable convex integer resource-allocation problem exactly in 106-bit Double-Double log-marginal
    space via pure-tensor Lagrange dual bisection (4-dtype FakeCUDA pure). Pass ``validate_values=False`` for
    strictly 0-sync device-only execution; default ``validate_values=True`` validates finite ``>= 0`` eagerly.
    """
    if sensitivities.ndim not in (1, 2):
        raise ValueError(f"sensitivities must be 1D [H] or 2D [L, H], got {tuple(sensitivities.shape)}")
    p_val = float(exponent_p)
    if not math.isfinite(p_val) or p_val <= 0.0:
        raise ValueError(f"exponent_p must be finite > 0, got {exponent_p!r}")
    lo_b = _require_int_v80(min_open, "min_open")
    hi_b = _require_int_v80(max_open, "max_open")
    if lo_b < 0 or hi_b < lo_b or hi_b > _I32_MAX:
        raise ValueError(f"Invalid bounds min_open={lo_b}, max_open={hi_b} (must satisfy 0 <= lo <= hi <= {_I32_MAX})")
    tot_b = _require_int_v80(total_budget, "total_budget")
    if tot_b < 0:
        raise ValueError(f"total_budget must be >= 0, got {tot_b}")

    orig_shape = sensitivities.shape
    dev = sensitivities.device
    flat = sensitivities.reshape(-1).to(torch.float64)
    n_heads = int(flat.numel())
    if n_heads == 0:
        return torch.empty(orig_shape, device=dev, dtype=torch.int32)
    if validate_values and not _is_fake_mode_active():
        if bool((~(torch.isfinite(flat) & (flat >= 0.0))).any().item()):
            raise ValueError("sensitivities must be finite and nonnegative")

    tgt = max(n_heads * lo_b, min(n_heads * hi_b, tot_b))
    alloc = torch.full((n_heads,), lo_b, device=dev, dtype=torch.int64)
    if hi_b == lo_b or tgt == n_heads * lo_b:
        return alloc.to(torch.int32).reshape(orig_shape)

    ar = torch.arange(n_heads, device=dev, dtype=torch.int64)
    if lo_b == 0:
        pos0 = flat > 0.0
        ord0 = torch.argsort(torch.where(pos0, flat, torch.full_like(flat, -1.0)), descending=True, stable=True)
        rank0 = torch.empty_like(ord0)
        rank0.scatter_(0, ord0, ar)
        alloc = alloc + (pos0 & (rank0 < tgt)).to(torch.int64)

    pos_act = (flat > 0.0) & (alloc >= 1)
    ls_hi, ls_lo = _dd_log_sens_f64(torch.where(pos_act, flat, torch.ones_like(flat)))
    log_p = math.log(p_val)
    n_b_steps = max(1, (hi_b - lo_b).bit_length())
    hi_t = torch.full_like(alloc, hi_b)
    z_f64 = torch.zeros((), device=dev, dtype=torch.float64)

    def _invert_dd_lam(lam_h: Tensor, lam_l: Tensor) -> Tensor:
        lo_v = alloc
        hi_v = torch.where(pos_act, hi_t, alloc)
        for _ in range(n_b_steps):
            mid_v = (lo_v + hi_v + 1) >> 1
            step_b = (mid_v - 1).clamp_min(1)
            gh, gl = _dd_log_marginal_gain_f64(ls_hi, ls_lo, step_b, p_val, log_p)
            gt = (gh > lam_h) | ((gh == lam_h) & (gl > lam_l))
            take = pos_act & (mid_v > lo_v) & gt
            lo_v = torch.where(take, mid_v, lo_v)
            hi_v = torch.where(take, hi_v, torch.where(mid_v > lo_v, mid_v - 1, hi_v))
        return lo_v

    pos_can = pos_act & (alloc < hi_b)
    has_pos_can = pos_can.any()
    ninf_f64 = torch.full_like(flat, -float("inf"))
    pinf_f64 = torch.full_like(flat, float("inf"))
    gt_h, _ = _dd_log_marginal_gain_f64(ls_hi, ls_lo, alloc.clamp_min(1), p_val, log_p)
    gb_h, _ = _dd_log_marginal_gain_f64(ls_hi, ls_lo, torch.full_like(alloc, max(1, hi_b - 1)), p_val, log_p)
    log_hi = torch.where(has_pos_can, torch.where(pos_can, gt_h, ninf_f64).amax() + 1.0, z_f64)
    log_lo = torch.where(
        has_pos_can,
        torch.where(pos_can, gb_h, pinf_f64).amin() - 1.0,
        torch.full((), -1.0, device=dev, dtype=torch.float64),
    )
    tgt_t = torch.full((), tgt, device=dev, dtype=torch.int64)
    # Stage 1 (60 steps): pin FP64 high word of dual multiplier.
    for _ in range(60):
        mid_l = 0.5 * (log_lo + log_hi)
        over = _invert_dd_lam(mid_l, z_f64).sum() > tgt_t
        log_lo = torch.where(over, mid_l, log_lo)
        log_hi = torch.where(over, log_hi, mid_l)
    # Stage 2 (56 steps): pin low word around log_hi to resolve adjacent-FP64 sensitivity ties (P1-1!).
    ulp_h = (torch.nextafter(log_hi, torch.full_like(log_hi, float("inf"))) - log_hi).clamp_min(1.0e-300)
    lo_l = -2.0 * ulp_h
    hi_l = 2.0 * ulp_h
    for _ in range(56):
        mid_lo = 0.5 * (lo_l + hi_l)
        over_l = _invert_dd_lam(log_hi, mid_lo).sum() > tgt_t
        lo_l = torch.where(over_l, mid_lo, lo_l)
        hi_l = torch.where(over_l, hi_l, mid_lo)
    alloc = _invert_dd_lam(log_hi, hi_l)

    # Exact Double-Double boundary tie-break (sorts descending by (g_hi, g_lo, flat) with stable index tie-break).
    rem1 = (tgt_t - alloc.sum()).clamp_min(0)
    room1 = pos_act & (alloc < hi_b)
    gn_h, gn_l = _dd_log_marginal_gain_f64(ls_hi, ls_lo, alloc.clamp_min(1), p_val, log_p)
    gn_h = torch.where(room1, gn_h, ninf_f64)
    gn_l = torch.where(room1, gn_l, ninf_f64)
    ord_s = torch.argsort(torch.where(room1, flat, torch.full_like(flat, -1.0)), descending=True, stable=True)
    ord_lo = ord_s.gather(0, torch.argsort(gn_l.gather(0, ord_s), descending=True, stable=True))
    ord1 = ord_lo.gather(0, torch.argsort(gn_h.gather(0, ord_lo), descending=True, stable=True))
    rank1 = torch.empty_like(ord1)
    rank1.scatter_(0, ord1, ar)
    alloc = alloc + (room1 & (rank1 < rem1)).to(torch.int64)

    # Deterministic water-fill for any leftover budget (e.g., s_i == 0 heads once all s_i > 0 hit max_open).
    lvl_lo = torch.full((), lo_b, device=dev, dtype=torch.int64)
    lvl_hi = torch.full((), hi_b, device=dev, dtype=torch.int64)
    for _ in range(n_b_steps):
        lvl_m = (lvl_lo + lvl_hi + 1) >> 1
        fits = torch.maximum(alloc, lvl_m).sum() <= tgt_t
        lvl_lo = torch.where(fits, lvl_m, lvl_lo)
        lvl_hi = torch.where(fits, lvl_hi, lvl_m - 1)
    alloc = torch.maximum(alloc, lvl_lo)
    rem2 = (tgt_t - alloc.sum()).clamp_min(0)
    room2 = alloc < hi_b
    ord2 = torch.argsort(room2.to(torch.int64), descending=True, stable=True)
    rank2 = torch.empty_like(ord2)
    rank2.scatter_(0, ord2, ar)
    alloc = alloc + (room2 & (rank2 < rem2)).to(torch.int64)
    return alloc.to(torch.int32).reshape(orig_shape)


@dataclass
class FrontierTelemetryV80:
    """Zero-sync device telemetry tracking Module #61 empirical observables across a sequence."""

    num_layers: int
    num_heads: int
    device: torch.device
    step_count: Tensor
    max_closed_width: Tensor
    sum_closed_count: Tensor
    sum_opened_count: Tensor
    max_certified_residual_mass: Tensor
    alarm_count: Tensor

    @classmethod
    def create(cls, num_layers: int, num_heads: int, device: torch.device | str) -> FrontierTelemetryV80:
        dev = torch.device(device)
        nl, nh = int(num_layers), int(num_heads)
        if nl < 1 or nh < 1:
            raise ValueError(f"num_layers and num_heads must be >= 1, got {(nl, nh)}")
        return cls(
            num_layers=nl,
            num_heads=nh,
            device=dev,
            step_count=torch.zeros((nl,), device=dev, dtype=torch.int64),
            max_closed_width=torch.zeros((nl, nh), device=dev, dtype=torch.float32),
            sum_closed_count=torch.zeros((nl, nh), device=dev, dtype=torch.int64),
            sum_opened_count=torch.zeros((nl, nh), device=dev, dtype=torch.int64),
            max_certified_residual_mass=torch.zeros((nl, nh), device=dev, dtype=torch.float32),
            alarm_count=torch.zeros((nl, nh), device=dev, dtype=torch.int64),
        )

    @torch.no_grad()
    def reset(self) -> None:
        self.step_count.zero_()
        self.max_closed_width.zero_()
        self.sum_closed_count.zero_()
        self.sum_opened_count.zero_()
        self.max_certified_residual_mass.zero_()
        self.alarm_count.zero_()

    def tensors_tuple(self) -> tuple[Tensor, ...]:
        """Return persistent device tensors for CUDA Graph pointer binding & lifetime ownership (P0-4)."""
        return (
            self.step_count, self.max_closed_width, self.sum_closed_count,
            self.sum_opened_count, self.max_certified_residual_mass, self.alarm_count,
        )

    @torch.no_grad()
    def snapshot_device(self) -> tuple[Tensor, ...]:
        """Clone device telemetry counters before CUDA Graph warmup so warmup never double-counts (P1-10)."""
        return tuple(t.clone() for t in self.tensors_tuple())

    @torch.no_grad()
    def restore_device(self, snap: tuple[Tensor, ...]) -> None:
        """Restore device telemetry counters from ``snapshot_device`` after CUDA Graph warmup."""
        for dst, src in zip(self.tensors_tuple(), snap, strict=True):
            dst.copy_(src)

    @torch.no_grad()
    def record_frontier(self, layer_idx: int, frontier: AdaptiveFrontierV80) -> None:
        """Pure-device zero-sync update from ``AdaptiveFrontierV80`` (conservative upward bound, nonfinite-safe)."""
        li = int(layer_idx)
        if li < 0 or li >= self.num_layers:
            raise ValueError(f"layer_idx={li} out of [0, {self.num_layers})")
        cv = frontier.closed_valid
        ov = frontier.open_valid
        cw64 = frontier.closed_width.to(torch.float64)
        b_q = int(cv.size(0)) * int(cv.size(2))
        self.step_count[li].add_(b_q)
        if int(cv.size(-1)) > 0:
            z64 = torch.zeros_like(cw64)
            z_f32 = torch.zeros(cw64.shape, device=cw64.device, dtype=torch.float32)
            has_nan_h = (cv & torch.isnan(cw64)).any(dim=(0, 2, 3))
            has_inf_h = (cv & torch.isinf(cw64)).any(dim=(0, 2, 3))
            fin_cv = cv & torch.isfinite(cw64)
            cw64_fin = torch.where(fin_cv, cw64.clamp_min(0.0), z64)
            w64_fin_max = cw64_fin.amax(dim=(0, 2, 3))
            w_f32_max = w64_fin_max.to(torch.float32)
            nan_h = torch.full_like(w_f32_max, float("nan"))
            inf_h = torch.full_like(w_f32_max, float("inf"))
            w_f32_up = torch.where(
                w_f32_max.to(torch.float64) < w64_fin_max, torch.nextafter(w_f32_max, inf_h), w_f32_max
            )
            w_max_h = torch.where(has_nan_h, nan_h, torch.where(has_inf_h, inf_h, w_f32_up))
            self.max_closed_width[li].copy_(torch.maximum(self.max_closed_width[li], w_max_h))
            self.sum_closed_count[li].add_(cv.to(torch.int64).sum(dim=(0, 2, 3)))

            # Certified upward-rounded upper bound on 1 - exp(-G(w)) directly from FP64 width -> upward FP32 (P1-2).
            _, gap64 = minimax_alpha_and_gap_v80(cw64_fin)
            res64 = -torch.expm1(-gap64.clamp_min(0.0))
            res_f32 = res64.to(torch.float32)
            one_f32 = torch.ones_like(res_f32)
            pos_w = fin_cv & (cw64 > 0.0)
            res_step = torch.where(res_f32 > 0.0, torch.nextafter(res_f32, one_f32), torch.nextafter(z_f32, one_f32))
            res_up = torch.where(pos_w, res_step, z_f32).clamp(0.0, 1.0)
            res_fin_max = torch.where(fin_cv, res_up, z_f32).amax(dim=(0, 2, 3))
            res_max_h = torch.where(has_nan_h, nan_h, torch.where(has_inf_h, torch.ones_like(w_f32_max), res_fin_max))
            self.max_certified_residual_mass[li].copy_(
                torch.maximum(self.max_certified_residual_mass[li], res_max_h)
            )
        if int(ov.size(-1)) > 0:
            self.sum_opened_count[li].add_(ov.to(torch.int64).sum(dim=(0, 2, 3)))
        self.alarm_count[li].add_(frontier.alarm_mask.to(torch.int64).sum(dim=(0, 2)))

    @torch.no_grad()
    def snapshot_cpu(self) -> dict[str, Any]:
        """Single end-of-sequence host readout of all Module #61 telemetry tensors."""
        steps = self.step_count.detach().to("cpu").tolist()
        sc = self.sum_closed_count.detach().to("cpu").tolist()
        so = self.sum_opened_count.detach().to("cpu").tolist()
        mean_closed = [
            [float(c) / float(max(1, s)) for c in row] for s, row in zip(steps, sc, strict=True)
        ]
        mean_opened = [
            [float(o) / float(max(1, s)) for o in row] for s, row in zip(steps, so, strict=True)
        ]
        return {
            "step_count": steps,
            "max_closed_width": self.max_closed_width.detach().to("cpu").tolist(),
            "mean_closed_competitors": mean_closed,
            "mean_opened_pages": mean_opened,
            "max_certified_residual_mass": self.max_certified_residual_mass.detach().to("cpu").tolist(),
            "alarm_count": self.alarm_count.detach().to("cpu").tolist(),
        }


@torch.no_grad()
def evaluate_stochastic_parity_v80(
    p_chord: Tensor,
    p_dense: Tensor,
    *,
    pass_k: tuple[int, ...] = (1, 4, 8),
    maj_n: tuple[int, ...] = (3, 7),
) -> dict[str, Any]:
    """Module #61 stochastic decoding parity diagnostics (TV, forward KL, pass@k modulus, maj@N transfer)."""
    if tuple(p_chord.shape) != tuple(p_dense.shape) or p_chord.numel() == 0:
        raise ValueError(f"Shape mismatch or empty distributions: {tuple(p_chord.shape)} vs {tuple(p_dense.shape)}")
    pc_raw = p_chord.to(torch.float64)
    pd_raw = p_dense.to(torch.float64)
    if bool((~torch.isfinite(pc_raw)).any().item()) or bool((~torch.isfinite(pd_raw)).any().item()):
        raise ValueError("Probability distributions must be finite (no NaN/Inf)")
    if bool((pc_raw < 0.0).any().item()) or bool((pd_raw < 0.0).any().item()):
        raise ValueError("Probability distributions must be nonnegative")
    mc = pc_raw.amax(dim=-1, keepdim=True)
    md = pd_raw.amax(dim=-1, keepdim=True)
    if bool((mc <= 0.0).any().item()) or bool((md <= 0.0).any().item()):
        raise ValueError("Probability rows must have strictly positive total mass")
    # Exact power-of-2 prescaling via frexp/ldexp (0 rounding!) + Double-Double residual-preserving TV & KL (P1-2!).
    _, ec = torch.frexp(mc)
    _, ed = torch.frexp(md)
    ac = torch.ldexp(pc_raw, -ec)
    ad = torch.ldexp(pd_raw, -ed)
    ac_max = torch.ldexp(mc, -ec)
    ad_max = torch.ldexp(md, -ed)
    idx_c = pc_raw.argmax(dim=-1, keepdim=True)
    idx_d = pd_raw.argmax(dim=-1, keepdim=True)
    k_ar = torch.arange(int(pc_raw.size(-1)), device=pc_raw.device, dtype=torch.int64)
    is_mc = k_ar == idx_c
    is_md = k_ar == idx_d
    # Exact Double-Double row sums Sc = ac_max + tail_c, Sd = ad_max + tail_d (preserves 1e-20 & 1-ULP tails!).
    tc_raw = torch.where(is_mc, torch.zeros_like(ac), ac).sum(dim=-1, keepdim=True)
    td_raw = torch.where(is_md, torch.zeros_like(ad), ad).sum(dim=-1, keepdim=True)
    sc_h, sc_l = _two_sum_f64(ac_max, tc_raw)
    sd_h, sd_l = _two_sum_f64(ad_max, td_raw)
    # Cross-product numerator ac * Sd - ad * Sc in 106-bit Double-Double (exact on [1, 7] vs [1, nextafter(7, inf)]!).
    p1_h, p1_l = _two_prod_f64(ac, sd_h)
    p1_h, p1_l = _dd_add_f64(p1_h, p1_l, ac * sd_l, torch.zeros_like(ac))
    p2_h, p2_l = _two_prod_f64(ad, sc_h)
    p2_h, p2_l = _dd_add_f64(p2_h, p2_l, ad * sc_l, torch.zeros_like(ad))
    df_h, df_l = _dd_add_f64(p1_h, p1_l, -p2_h, -p2_l)
    diff_p = (df_h + df_l) / (sc_h * sd_h)
    tv_per = torch.maximum(diff_p.clamp_min(0.0).sum(dim=-1), (-diff_p).clamp_min(0.0).sum(dim=-1))
    supp_diff = ((pc_raw > 0.0) != (pd_raw > 0.0)).any(dim=-1)
    tiny_f64 = math.nextafter(0.0, 1.0)
    tv_per = torch.where((tv_per == 0.0) & supp_diff, torch.full_like(tv_per, tiny_f64), tv_per)
    raw_max_tv = min(1.0, max(0.0, float(tv_per.max().item())))
    max_tv = min(1.0, math.nextafter(raw_max_tv, 1.0)) if raw_max_tv > 0.0 else 0.0
    mean_tv = min(1.0, max(0.0, float(tv_per.mean().item())))

    # Cancellation-free log1p-tail forward KL D_KL(p_dense || p_chord) (exact on [1, 1e-20] vs [1, 0] & 1e308!).
    supp_miss = bool(((pd_raw > 0.0) & (pc_raw <= 0.0)).any().item())
    if supp_miss:
        max_kl = float("inf")
    else:
        pc_tail_s = torch.where(is_mc, torch.zeros_like(pc_raw), pc_raw / mc).sum(dim=-1, keepdim=True)
        pd_tail_s = torch.where(is_md, torch.zeros_like(pd_raw), pd_raw / md).sum(dim=-1, keepdim=True)
        pd = ad / sd_h
        log_pc = (
            torch.log(torch.where(pc_raw > 0.0, pc_raw, torch.ones_like(pc_raw)))
            - torch.log(mc) - torch.log1p(pc_tail_s)
        )
        log_pd = (
            torch.log(torch.where(pd_raw > 0.0, pd_raw, torch.ones_like(pd_raw)))
            - torch.log(md) - torch.log1p(pd_tail_s)
        )
        # Use exact log1p(-diff / (ad * Sc)) when close to eliminate cancellation on near-identical laws!
        den_kl = ad * sc_h
        den_safe = torch.where(den_kl > 0.0, den_kl, torch.ones_like(den_kl))
        ratio_kl = torch.where(den_kl > 0.0, (df_h + df_l) / den_safe, 0.0)
        close_kl = (pd_raw > 0.0) & (pc_raw > 0.0) & (den_kl > 0.0) & (ratio_kl.abs() < 0.25)
        lr_close = -torch.log1p(torch.where(close_kl, ratio_kl, torch.zeros_like(ratio_kl)))
        lr_gen = log_pd - log_pc
        kl_terms = torch.where(pd > 0.0, pd * torch.where(close_kl, lr_close, lr_gen), torch.zeros_like(pd))
        kl_per = kl_terms.sum(dim=-1).clamp_min(0.0)
        max_kl = float(kl_per.max().item())
    # Lean #61 passModulus: cancellation-free 1 - (1 - TV)^k = -expm1(k * log1p(-TV)) with conservative +1 ULP step.
    pass_k_bounds: dict[int, float] = {}
    for k in pass_k:
        ki = int(k)
        if ki >= 1:
            if max_tv >= 1.0:
                b_k = 1.0
            elif max_tv == 0.0:
                b_k = 0.0
            else:
                b_raw = min(1.0, max(0.0, -math.expm1(float(ki) * math.log1p(-max_tv))))
                b_k = min(1.0, math.nextafter(b_raw, 1.0))
            pass_k_bounds[ki] = float(b_k)
    # Lean #61 voteTransfer Hoeffding/TV Lipschitz envelope for maj@N
    maj_n_bounds = {int(n): float(min(1.0, int(n) * max_tv)) for n in maj_n if int(n) >= 1}
    return {
        "max_tv": max_tv,
        "mean_tv": mean_tv,
        "max_forward_kl": max_kl,
        "support_mismatch": supp_miss,
        "pass_k_tv_bounds": pass_k_bounds,
        "maj_n_tv_bounds": maj_n_bounds,
    }


@torch.no_grad()
def dual_priority_select_per_head_v80(
    pri_smooth: Tensor,
    pri_retr: Tensor,
    eligible: Tensor,
    node_starts: Tensor,
    budget_cap: int,
    head_k: Tensor,
    *,
    pri_slow: Tensor | None = None,
    slow_active: Tensor | None = None,
    additive_slow: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Static-shape per-head Lean #64 tri-priority selection matching K1's ``HEAD_BOPEN_ptr`` ABI (0 GPU sync!)."""
    f_cnt = int(eligible.size(-1))
    b_cap = min(max(0, int(budget_cap)), f_cnt)
    dev = eligible.device
    base_shape = eligible.shape[:-1]
    if b_cap == 0:
        return (
            torch.zeros_like(eligible),
            torch.zeros((*base_shape, 0), device=dev, dtype=torch.int64),
            torch.zeros((*base_shape, 0), device=dev, dtype=torch.bool),
        )
    ninf = -float("inf")
    big_start = 1 << 60
    kh = head_k.to(device=dev, dtype=torch.int64).clamp(0, b_cap).reshape(1, -1, 1, 1)
    k_retr_h = (kh + 1) >> 1
    if pri_slow is not None:
        sl_act = (
            slow_active.to(device=dev, dtype=torch.bool).reshape(1, 1, 1, 1)
            if slow_active is not None
            else torch.ones((1, 1, 1, 1), device=dev, dtype=torch.bool)
        )
        k_low_h = torch.where((kh >= 2) & sl_act, torch.ones_like(kh), torch.zeros_like(kh))
    else:
        k_low_h = torch.zeros_like(kh)
    # Lean #66 quota66: additive k_low at internal levels (never steals k_sm!), exact b_cap at lvl==0!
    k_sm_h = (kh - k_retr_h) if additive_slow else (kh - k_retr_h - k_low_h)
    k_retr_max = (b_cap + 1) // 2
    k_sm_alloc = b_cap - k_retr_max
    k_low_max = 1 if (pri_slow is not None and b_cap >= 2) else 0
    out_cap = min(b_cap + k_low_max, f_cnt) if additive_slow else b_cap

    key0 = torch.where(eligible, node_starts, torch.full_like(node_starts, big_start))
    order0 = torch.argsort(key0, dim=-1, descending=False, stable=True)
    elig_o = torch.gather(eligible, -1, order0)
    pr64 = torch.gather(pri_retr.to(torch.float64), -1, order0)
    s_retr_o = torch.where(elig_o, torch.where(torch.isfinite(pr64), pr64, torch.full_like(pr64, -1.0e300)), ninf)
    ord_r = torch.argsort(s_retr_o, dim=-1, descending=True, stable=True)[..., :k_retr_max]
    idx_r = torch.gather(order0, -1, ord_r)
    ok_r = torch.gather(elig_o, -1, ord_r) & (torch.arange(k_retr_max, device=dev, dtype=torch.int64) < k_retr_h)

    sel_mask = torch.zeros_like(eligible)
    sel_mask.scatter_(-1, idx_r, ok_r)
    idx_parts: list[Tensor] = [idx_r]
    ok_parts: list[Tensor] = [ok_r]
    if k_low_max > 0 and pri_slow is not None:
        rem_l_o = torch.gather(eligible & (~sel_mask), -1, order0)
        pl64 = torch.gather(pri_slow.to(torch.float64), -1, order0)
        s_lo_o = torch.where(rem_l_o, torch.where(torch.isfinite(pl64), pl64, torch.full_like(pl64, -1.0e300)), ninf)
        ord_l = torch.argsort(s_lo_o, dim=-1, descending=True, stable=True)[..., :k_low_max]
        idx_l = torch.gather(order0, -1, ord_l)
        ok_l = torch.gather(rem_l_o, -1, ord_l) & (torch.arange(k_low_max, device=dev, dtype=torch.int64) < k_low_h)
        sel_l = torch.zeros_like(eligible)
        sel_l.scatter_(-1, idx_l, ok_l)
        sel_mask = sel_mask | sel_l
        idx_parts.append(idx_l)
        ok_parts.append(ok_l)
    if k_sm_alloc > 0:
        rem_elig_o = torch.gather(eligible & (~sel_mask), -1, order0)
        ps64 = torch.gather(pri_smooth.to(torch.float64), -1, order0)
        s_sm_o = torch.where(
            rem_elig_o, torch.where(torch.isfinite(ps64), ps64, torch.full_like(ps64, -1.0e300)), ninf
        )
        ord_s = torch.argsort(s_sm_o, dim=-1, descending=True, stable=True)[..., :k_sm_alloc]
        idx_s = torch.gather(order0, -1, ord_s)
        ok_s = torch.gather(rem_elig_o, -1, ord_s) & (torch.arange(k_sm_alloc, device=dev, dtype=torch.int64) < k_sm_h)
        sel_s = torch.zeros_like(eligible)
        sel_s.scatter_(-1, idx_s, ok_s)
        sel_mask = sel_mask | sel_s
        idx_parts.append(idx_s)
        ok_parts.append(ok_s)
    if len(idx_parts) == 1:
        return sel_mask, idx_r, ok_r
    idx_all = torch.cat(idx_parts, dim=-1)
    ok_all = torch.cat(ok_parts, dim=-1)
    if int(idx_all.size(-1)) > out_cap:
        # Compact valid selections into exact out_cap width (0 GPU sync, static shape!)
        ord_v = torch.argsort(ok_all.to(torch.int64), dim=-1, descending=True, stable=True)[..., :out_cap]
        idx_all = torch.gather(idx_all, -1, ord_v)
        ok_all = torch.gather(ok_all, -1, ord_v)
    return sel_mask, idx_all, ok_all
