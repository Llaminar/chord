# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact integer-budget GCD reduction, shared Bellman DP & Hedge re-exports, and simplex/finiteness helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from chord_v80.minimax_vocab.config import _check_bool, _check_int
from chord_v80.numerics.bellman_dp import solve_exact_bellman_dp_device_v80
from chord_v80.numerics.hedge import hedge_update_log_weights_v80

__all__ = [
    "ExactIntegerBudgetReductionV80",
    "_check_deployed_tail_embed_finite_v80",
    "_normalize_domain_weights_f64",
    "hedge_update_log_weights_v80",
    "reduce_exact_integer_budget_v80",
    "solve_exact_bellman_dp_device_v80",
]


@dataclass(frozen=True)
class ExactIntegerBudgetReductionV80:
    """Exact static GCD-reduced integer budget problem (zero approximate quantization)."""

    n_clusters: int
    max_options: int
    budget_cap: int
    min_cluster_costs: tuple[int, ...]
    shifted_budget: int
    gcd_quantum: int
    cap_bins: int
    option_raw_costs: tuple[tuple[int, ...], ...]
    option_bin_costs: tuple[tuple[int, ...], ...]
    option_valid: tuple[tuple[bool, ...], ...]


def reduce_exact_integer_budget_v80(
    option_costs: Sequence[Sequence[int]],
    option_valid: Sequence[Sequence[bool]],
    budget_cap: int,
    *,
    max_bins: int = 16384,
) -> ExactIntegerBudgetReductionV80:
    """Exact integer cost reduction: subtracts minimums, divides by exact GCD, refuses ceiling quantization."""
    b_cap = _check_int(budget_cap, "budget_cap", min_val=0)
    lim = _check_int(max_bins, "max_bins", min_val=1)
    c_cnt = len(option_costs)
    if c_cnt < 1 or len(option_valid) != c_cnt:
        raise ValueError("option_costs and option_valid must be non-empty and match in length")
    k_max = max(len(row) for row in option_costs)
    if k_max < 1:
        raise ValueError("Each cluster must have at least 1 option")

    padded_costs: list[tuple[int, ...]] = []
    padded_valid: list[tuple[bool, ...]] = []
    min_costs: list[int] = []
    for c in range(c_cnt):
        row_c = option_costs[c]
        row_v = option_valid[c]
        if len(row_c) != len(row_v) or len(row_c) < 1:
            raise ValueError(f"Cluster {c} option_costs/option_valid mismatch or empty")
        c_vals: list[int] = []
        v_vals: list[bool] = []
        valid_c_costs: list[int] = []
        for j in range(k_max):
            if j < len(row_c):
                cj = _check_int(row_c[j], f"option_costs[{c}][{j}]", min_val=0)
                vj = _check_bool(row_v[j], f"option_valid[{c}][{j}]")
            else:
                cj = 0
                vj = False
            c_vals.append(cj)
            v_vals.append(vj)
            if vj:
                valid_c_costs.append(cj)
        if len(valid_c_costs) == 0:
            raise ValueError(f"Cluster {c} has zero valid options")
        min_costs.append(min(valid_c_costs))
        padded_costs.append(tuple(c_vals))
        padded_valid.append(tuple(v_vals))

    shifted_b = b_cap - sum(min_costs)
    if shifted_b < 0:
        raise ValueError(
            f"Infeasible budget_cap={b_cap}: minimum mandatory spend across {c_cnt} clusters is {sum(min_costs)}"
        )

    q = 0
    for c in range(c_cnt):
        m_min = min_costs[c]
        for j in range(k_max):
            if padded_valid[c][j]:
                delta = padded_costs[c][j] - m_min
                if delta > 0:
                    q = delta if q == 0 else math.gcd(q, delta)
    if q == 0:
        q = 1
    cap_bins = shifted_b // q
    if cap_bins > lim:
        raise ValueError(
            f"Exact GCD-reduced Bellman table requires cap_bins={cap_bins} (q={q}, B'={shifted_b}) "
            f"> exact_dp_max_bins={lim}; silent approximate ceiling quantization is forbidden."
        )

    bin_costs: list[tuple[int, ...]] = []
    for c in range(c_cnt):
        m_min = min_costs[c]
        b_row: list[int] = []
        for j in range(k_max):
            if padded_valid[c][j]:
                delta = padded_costs[c][j] - m_min
                b_row.append(delta // q)
            else:
                b_row.append(cap_bins + 1)
        bin_costs.append(tuple(b_row))

    return ExactIntegerBudgetReductionV80(
        n_clusters=c_cnt,
        max_options=k_max,
        budget_cap=b_cap,
        min_cluster_costs=tuple(min_costs),
        shifted_budget=shifted_b,
        gcd_quantum=q,
        cap_bins=cap_bins,
        option_raw_costs=tuple(padded_costs),
        option_bin_costs=tuple(bin_costs),
        option_valid=tuple(padded_valid),
    )


@torch.no_grad()
def _normalize_domain_weights_f64(
    domain_weights: torch.Tensor | None,
    n_domains: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale-invariant pure-device simplex normalization (handles ``1e308`` and ``1e-310``, fails closed on invalid)."""
    unif = torch.full((n_domains,), 1.0 / float(n_domains), device=device, dtype=torch.float64)
    if domain_weights is None:
        return unif, torch.ones((), device=device, dtype=torch.bool)
    w_raw = domain_weights.to(device=device, dtype=torch.float64).reshape(-1)
    if int(w_raw.numel()) != n_domains:
        raise ValueError(f"domain_weights length {int(w_raw.numel())} != n_domains {n_domains}")
    w_fin = torch.isfinite(w_raw).all()
    w_nn = (w_raw >= 0.0).all()
    w_safe = torch.where(torch.isfinite(w_raw), w_raw.clamp_min(0.0), torch.zeros_like(w_raw))
    w_max = w_safe.amax()
    has_pos = w_max > 0.0
    safe_max = torch.where(has_pos, w_max, torch.ones_like(w_max))
    w_scaled = torch.where(has_pos, w_safe / safe_max, torch.zeros_like(w_safe))
    w_sum = w_scaled.sum()
    safe_sum = torch.where(w_sum > 0.0, w_sum, torch.ones_like(w_sum))
    w_norm = torch.where(has_pos & (w_sum > 0.0), w_scaled / safe_sum, unif)
    w_ok = (
        w_fin
        & w_nn
        & has_pos
        & torch.isfinite(w_scaled).all()
        & torch.isfinite(w_norm).all()
        & (w_norm >= 0.0).all()
        & ((w_norm.sum() - 1.0).abs() <= 1e-12)
    )
    return torch.where(w_ok, w_norm, unif), w_ok


@torch.no_grad()
def _check_deployed_tail_embed_finite_v80(
    u_dep: torch.Tensor,
    b_dep: torch.Tensor,
    row_tile_size: int,
) -> torch.Tensor:
    """Verify tiled reconstructed input embeddings ``u_dep[lo:hi] @ b_dep.T`` in ``deploy_dtype`` are finite."""
    t_rows = int(u_dep.shape[0])
    r_c = int(u_dep.shape[1])
    ok = torch.isfinite(u_dep).all() & torch.isfinite(b_dep).all()
    if t_rows == 0 or r_c == 0:
        return ok
    bt = b_dep.transpose(0, 1)
    tile = max(1, int(row_tile_size))
    for lo in range(0, t_rows, tile):
        hi = min(lo + tile, t_rows)
        rec_tile = u_dep[lo:hi] @ bt
        ok = ok & torch.isfinite(rec_tile).all()
    return ok
