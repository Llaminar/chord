# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device exact finite-budget integer-bin Bellman DP (``Chord.V80.MinimaxVocab.MV36``)."""

from __future__ import annotations

import torch
from torch import Tensor

_INT_DTYPES = (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)


@torch.no_grad()
def solve_exact_bellman_dp_device_v80(
    option_losses: Tensor,
    option_bin_costs: Tensor,
    option_valid: Tensor,
    cap_bins: int,
) -> dict[str, Tensor]:
    """100% pure-device exact discrete Bellman DP (zero host syncs, zero ``nonzero``, zero boolean indexing).

    Args:
      option_losses: ``[C, K]`` floating-point losses (may be negative).
      option_bin_costs: ``[C, K]`` nonnegative integer bin costs.
      option_valid: ``[C, K]`` boolean feasibility mask.
      cap_bins: nonnegative integer bin capacity.

    Returns:
      Dict with ``opt_loss``, ``chosen_idx`` (``[C]``), ``chosen_bin_cost``, ``bellman_slack``, ``ok``.
    """
    if (
        option_losses.ndim != 2
        or option_bin_costs.shape != option_losses.shape
        or option_valid.shape != option_losses.shape
    ):
        raise ValueError("option_losses, option_bin_costs, and option_valid must be 2D with identical shapes")
    if option_bin_costs.dtype not in _INT_DTYPES:
        raise ValueError(f"option_bin_costs must have integer dtype, got {option_bin_costs.dtype}")
    if option_valid.dtype != torch.bool:
        raise ValueError(f"option_valid must have bool dtype, got {option_valid.dtype}")
    if isinstance(cap_bins, bool) or not isinstance(cap_bins, int) or cap_bins < 0:
        raise ValueError(f"cap_bins must be int >= 0, got {cap_bins!r}")

    c_cnt, k_cnt = int(option_losses.shape[0]), int(option_losses.shape[1])
    dev = option_losses.device
    if c_cnt == 0:
        return {
            "opt_loss": torch.zeros((), device=dev, dtype=torch.float64),
            "chosen_idx": torch.empty((0,), device=dev, dtype=torch.int64),
            "chosen_bin_cost": torch.zeros((), device=dev, dtype=torch.int64),
            "bellman_slack": torch.zeros((), device=dev, dtype=torch.float64),
            "ok": torch.ones((), device=dev, dtype=torch.bool),
        }
    if k_cnt == 0:
        return {
            "opt_loss": torch.full((), torch.inf, device=dev, dtype=torch.float64),
            "chosen_idx": torch.zeros((c_cnt,), device=dev, dtype=torch.int64),
            "chosen_bin_cost": torch.zeros((), device=dev, dtype=torch.int64),
            "bellman_slack": torch.full((), torch.inf, device=dev, dtype=torch.float64),
            "ok": torch.zeros((), device=dev, dtype=torch.bool),
        }

    f_all = option_losses.to(device=dev, dtype=torch.float64)
    m_all = option_bin_costs.to(device=dev, dtype=torch.int64)
    v_all = option_valid.to(device=dev, dtype=torch.bool)

    valid_fin = ((~v_all) | torch.isfinite(f_all)).all()
    valid_nonneg_m = ((~v_all) | (m_all >= 0)).all()

    grid = torch.arange(cap_bins + 1, device=dev, dtype=torch.int64)
    dp = torch.zeros((cap_bins + 1,), device=dev, dtype=torch.float64)
    inf_val = torch.full((), torch.inf, device=dev, dtype=torch.float64)
    traces: list[Tensor] = []

    for c in range(c_cnt):
        f_c, m_c, v_c = f_all[c], m_all[c], v_all[c]
        f_safe = torch.where(v_c & torch.isfinite(f_c), f_c, torch.zeros_like(f_c))
        m_safe = torch.where(v_c & (m_c >= 0), m_c, torch.full_like(m_c, cap_bins + 1))

        j = grid.unsqueeze(0) - m_safe.unsqueeze(1)
        feas = (j >= 0) & v_c.unsqueeze(1) & torch.isfinite(f_c).unsqueeze(1)
        prev_vals = dp.index_select(0, j.clamp(0, cap_bins).reshape(-1)).reshape(k_cnt, cap_bins + 1)
        cand = torch.where(feas, prev_vals + f_safe.unsqueeze(1), inf_val)
        dp, best_k = cand.min(dim=0)
        traces.append(best_k)

    b = grid[-1:]
    chosen_rev: list[Tensor] = []
    for c in range(c_cnt - 1, -1, -1):
        k_c = traces[c].gather(0, b.clamp(0, cap_bins))
        chosen_rev.append(k_c)
        b = (b - m_all[c].gather(0, k_c)).clamp(0, cap_bins)
    chosen = torch.cat(chosen_rev[::-1], dim=0)

    c_arange = torch.arange(c_cnt, device=dev, dtype=torch.int64)
    sel_losses = f_all[c_arange, chosen]
    sel_costs = m_all[c_arange, chosen]
    sel_valid = v_all[c_arange, chosen]
    opt_loss = dp[-1]
    path_loss = sel_losses.sum()
    path_bin_cost = sel_costs.sum()
    bellman_slack = torch.abs(opt_loss - path_loss)
    ok = (
        valid_fin
        & valid_nonneg_m
        & sel_valid.all()
        & torch.isfinite(opt_loss)
        & torch.isfinite(path_loss)
        & (path_bin_cost <= cap_bins)
        & (bellman_slack <= 1e-10 * opt_loss.abs().clamp_min(1.0))
    )
    return {
        "opt_loss": opt_loss,
        "chosen_idx": chosen,
        "chosen_bin_cost": path_bin_cost,
        "bellman_slack": bellman_slack,
        "ok": ok,
    }
